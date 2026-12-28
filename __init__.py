"""PsychoScript plugin for Hermes Agent.

Exposes three tools backed by a confined JavaScript bytecode VM:
- ``psychoscript_execute``: compile & run a JS script against session-scoped Hermes tools
- ``psychoscript_resume``: resume a build-pinned PsychoScript snapshot
- ``psychoscript_search``: field-weighted BM25 search over the session-scoped tool catalog

Nested tool discovery and calls use Hermes's scoped tool-call path
(``PluginContext.call_tool`` -> ``tools.calls.call_nested_tool``) so they stay
within the live call's enabled tools/toolsets/whitelist, caller context,
approval/veto hooks, middleware and effect fences. If that scoped path is
unavailable, nested calls and searches decline rather than falling back to the
global registry.

Inside scripts, ``tools.<name>(...)``, ``tools.<namespace>.<name>(...)``,
``tools.shell.exec(...)`` / ``tools.terminal(...)``, ``search(query, limit)``,
and ``tools.search(query, limit)`` are available for tools in the scoped
catalog, with JSON tool outputs automatically parsed into native JS
objects/arrays.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import shlex
import sys
from typing import Any, Optional

from .search import ToolSearchIndex
from .vm import HostFn, Limits, Runtime

logger = logging.getLogger(__name__)

_BLOCKED_SELF_TOOLS = frozenset({
    "psychoscript_execute",
    "psychoscript_resume",
    "psychoscript_search",
})
_MAX_SEARCH_QUERY_CHARS = 512
_MIN_SEARCH_LIMIT = 1
_MAX_SEARCH_LIMIT = 50
_TIMEOUT_MIN_MS = 100
_TIMEOUT_MAX_MS = 600_000
_DEFAULT_TIMEOUT_MS = 30_000
_SCOPED_UNAVAILABLE_MSG = (
    "Nested tool calls are unavailable: this Hermes build does not provide "
    "PluginContext.call_tool (requires Hermes >= 1.1.0); refusing global registry fallback"
)

# Captured PluginContext passed to register(ctx); used for scoped nested calls/discovery.
_plugin_ctx: Any = None

_SHELL_EXEC_CATALOG_ENTRY: dict[str, Any] = {
    "name": "shell_exec",
    "namespace": "shell",
    "description": (
        "Run a shell command or argv process via Hermes's terminal backend "
        "(maps cwd -> workdir and timeout_ms -> timeout seconds)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command string to execute."},
            "argv": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Argument array shell-quoted into a command string.",
            },
            "cwd": {"type": "string", "description": "Working directory (alias for workdir)."},
            "workdir": {"type": "string", "description": "Working directory for the command."},
            "timeout_ms": {"type": "integer", "description": "Timeout in milliseconds."},
            "timeout": {"type": "integer", "description": "Timeout in seconds."},
            "background": {"type": "boolean", "description": "Run command in background."},
        },
    },
}


def _get_registry():
    """Return Hermes's live tool registry when running inside Hermes, else None."""
    try:
        from tools.registry import registry  # type: ignore[import-not-found]
        return registry
    except Exception:
        return None


def _definitions_to_catalog(defs: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in defs or []:
        fn = item.get("function", item) if isinstance(item, dict) else {}
        if isinstance(fn, dict) and fn.get("name"):
            out.append({
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
            })
    return out


def _scoped_grant() -> tuple[Any, Optional[str]]:
    """Read the active ``tools.calls._grant`` ContextVar without a static private import."""
    calls_mod = sys.modules.get("tools.calls")
    if calls_mod is None:
        return None, (
            "Scoped tool discovery is unavailable: tools.calls is not loaded "
            "(requires Hermes >= 1.1.0)"
        )
    grant_var = getattr(calls_mod, "_grant", None)
    if grant_var is None or not hasattr(grant_var, "get"):
        return None, "Scoped tool discovery is unavailable: active call grant is not exposed"
    try:
        grant = grant_var.get()
    except Exception as exc:
        return None, f"Scoped tool discovery is unavailable: {exc}"
    if grant is None:
        return None, "Scoped tool discovery is unavailable: no active tool call grant"
    if not callable(getattr(grant, "permits", None)):
        return None, "Scoped tool discovery is unavailable: active grant does not implement permits()"
    return grant, None


def _catalog_with_error(ctx: Any = None) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Return (catalog, error) filtered to tools permitted by the live call grant."""
    if ctx is None:
        ctx = _plugin_ctx
    if ctx is None or not callable(getattr(ctx, "call_tool", None)):
        return [], _SCOPED_UNAVAILABLE_MSG
    grant, grant_error = _scoped_grant()
    if grant_error is not None:
        return [], grant_error
    reg = _get_registry()
    if (reg is None or not hasattr(reg, "get_definitions")
            or not hasattr(reg, "get_all_tool_names")):
        return [], "Scoped tool discovery is unavailable: Hermes tool registry is unavailable"
    try:
        candidates = list(reg.get_all_tool_names())
    except Exception as exc:
        return [], f"Scoped tool discovery is unavailable: could not enumerate tools ({exc})"

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name in candidates:
        if (not isinstance(name, str) or not name
                or name in _BLOCKED_SELF_TOOLS or name in seen):
            continue
        try:
            if not bool(grant.permits(name)):
                continue
        except Exception:
            continue
        try:
            defs = reg.get_definitions({name}, quiet=True)
        except Exception:
            continue
        if not defs:
            continue
        for entry in _definitions_to_catalog(defs):
            ename = entry["name"]
            if ename in seen or ename in _BLOCKED_SELF_TOOLS:
                continue
            seen.add(ename)
            out.append(entry)

    if "terminal" in seen and "shell_exec" not in seen:
        out.append(_SHELL_EXEC_CATALOG_ENTRY)
    return out, None


def _list_catalog(ctx: Any = None) -> list[dict[str, Any]]:
    catalog, _error = _catalog_with_error(ctx)
    return catalog


def _normalize_shell_exec_args(args: dict[str, Any]) -> dict[str, Any]:
    """Translate Code Mode shell.exec({ command|argv, cwd, timeout_ms }) to Hermes terminal args."""
    mapped: dict[str, Any] = {}
    argv = args.get("argv")
    if argv is not None:
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
            raise ValueError("argv must be a non-empty array of strings")
        mapped["command"] = shlex.join(argv)
    else:
        cmd = str(args.get("command") or "").strip()
        if not cmd:
            raise ValueError("command or argv is required")
        mapped["command"] = cmd

    workdir = args.get("workdir") or args.get("cwd")
    if workdir:
        mapped["workdir"] = str(workdir)

    if args.get("timeout") is not None:
        timeout = args["timeout"]
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout must be a positive number of seconds")
        mapped["timeout"] = max(1, int(math.ceil(timeout)))
    elif args.get("timeout_ms") is not None:
        timeout_ms = args["timeout_ms"]
        if (isinstance(timeout_ms, bool) or not isinstance(timeout_ms, (int, float))
                or not math.isfinite(timeout_ms) or timeout_ms < 0):
            raise ValueError("timeout_ms must be a non-negative number of milliseconds")
        mapped["timeout"] = max(1, int(math.ceil(timeout_ms / 1000.0)))

    for key in ("background", "pty", "notify", "heartbeat", "persist_on_release"):
        if key in args and args[key] is not None:
            mapped[key] = args[key]
    return mapped


def _call_hermes_tool(
    tool_name: str,
    args: dict[str, Any],
    ctx: Any = None,
) -> Any:
    if tool_name in _BLOCKED_SELF_TOOLS:
        raise RuntimeError(f"Recursive call to {tool_name} is not allowed inside PsychoScript")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise RuntimeError("Tool name must be a non-empty string")
    effective_name = tool_name
    effective_args = dict(args or {}) if isinstance(args, dict) else {}
    if tool_name in {"shell_exec", "shell.exec"}:
        effective_name = "terminal"
        effective_args = _normalize_shell_exec_args(effective_args)

    if ctx is None:
        ctx = _plugin_ctx
    call_tool = getattr(ctx, "call_tool", None)
    if not callable(call_tool):
        raise RuntimeError(_SCOPED_UNAVAILABLE_MSG)
    raw = call_tool(effective_name, effective_args)
    if isinstance(raw, str):
        s = raw.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return raw
    return raw


def _clamp_query(query: Any) -> str:
    text = query if isinstance(query, str) else str(query)
    return text[:_MAX_SEARCH_QUERY_CHARS]


def _clamp_limit(value: Any, default: int = 10) -> int:
    if value is None:
        limit = default
    elif isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            limit = int(value)
        else:
            raise ValueError("limit must be an integer")
    else:
        limit = value
    if limit < 0:
        raise ValueError("limit must be non-negative")
    return max(_MIN_SEARCH_LIMIT, min(limit, _MAX_SEARCH_LIMIT))


def _build_runtime(
    timeout_ms: int = _DEFAULT_TIMEOUT_MS,
    max_output_bytes: int = 256_000,
    ctx: Any = None,
) -> Runtime:
    if ctx is None:
        ctx = _plugin_ctx
    catalog, catalog_error = _catalog_with_error(ctx)
    index = ToolSearchIndex(catalog)

    def _search(query: str, limit: int = 10) -> list[dict[str, Any]]:
        if catalog_error is not None:
            raise RuntimeError(catalog_error)
        return index.search(_clamp_query(query), limit=_clamp_limit(limit))

    tools_ns: dict[str, Any] = {
        "search": HostFn(fn=_search, name="tools.search", idempotent=True),
        "call": HostFn(
            fn=lambda name, args=None: _call_hermes_tool(
                str(name), args if isinstance(args, dict) else {}, ctx
            ),
            name="tools.call",
        ),
    }

    for entry in catalog:
        tname = entry["name"]
        if tname in _BLOCKED_SELF_TOOLS:
            continue

        def _make_wrapper(bound_name: str):
            def _wrapper(args: Any = None) -> Any:
                return _call_hermes_tool(bound_name, args if isinstance(args, dict) else {}, ctx)
            return HostFn(fn=_wrapper, name=f"tools.{bound_name}")

        wrapper = _make_wrapper(tname)
        tools_ns[tname] = wrapper

        if tname == "shell_exec":
            bucket = tools_ns.setdefault("shell", {})
            if isinstance(bucket, dict):
                bucket["exec"] = wrapper

        # Also expose dotted namespace aliases for mcp__server__tool or server_tool.
        if "__" in tname:
            parts = tname.split("__")
            ns = parts[1] if parts[0] == "mcp" and len(parts) >= 3 else parts[0]
            leaf = "__".join(parts[2:]) if parts[0] == "mcp" and len(parts) >= 3 else "__".join(parts[1:])
            if ns and leaf:
                bucket = tools_ns.setdefault(ns, {})
                if isinstance(bucket, dict):
                    bucket[leaf] = wrapper

    return Runtime(
        globals_map={
            "search": HostFn(fn=_search, name="search", idempotent=True),
            "tools": tools_ns,
        },
        limits=Limits(
            timeout_ms=max(_TIMEOUT_MIN_MS, min(int(timeout_ms), _TIMEOUT_MAX_MS)),
            max_output_bytes=max_output_bytes,
        ),
    )


def _structured_error(kind: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"kind": kind, "message": message}}


def _json_result(payload: Any) -> str:
    try:
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        msg = f"Failed to serialize result: {exc}"
        try:
            return json.dumps(
                _structured_error("SerializationError", msg),
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except Exception:
            return '{"ok":false,"error":{"kind":"SerializationError","message":"Failed to serialize result"}}'


def _validate_timeout_ms(value: Any) -> int:
    if value is None:
        return _DEFAULT_TIMEOUT_MS
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("timeout_ms must be an integer")
    if value < 0:
        raise ValueError("timeout_ms must be non-negative")
    return max(_TIMEOUT_MIN_MS, min(value, _TIMEOUT_MAX_MS))


def _handle_execute(args: dict[str, Any], **kwargs: Any) -> str:
    try:
        if not isinstance(args, dict):
            return _json_result(_structured_error("ValueError", "arguments must be an object"))
        code = args.get("code")
        if not isinstance(code, str) or not code.strip():
            return _json_result(_structured_error("ValueError", "code must be a non-empty string"))
        max_source = Limits().max_source_bytes
        try:
            code_bytes = len(code.encode("utf-8"))
        except UnicodeEncodeError as exc:
            return _json_result(_structured_error("ValueError", f"code is not valid UTF-8: {exc}"))
        if code_bytes > max_source:
            return _json_result(_structured_error(
                "RangeError", f"code exceeds max_source_bytes ({max_source})"
            ))
        try:
            timeout_ms = _validate_timeout_ms(args.get("timeout_ms"))
        except ValueError as exc:
            return _json_result(_structured_error("ValueError", str(exc)))
        runtime = _build_runtime(timeout_ms=timeout_ms)
        try:
            result = runtime.execute(code)
        except Exception as exc:
            result = _structured_error(type(exc).__name__, str(exc))
        return _json_result(result)
    except Exception as exc:
        return _json_result(_structured_error(type(exc).__name__, str(exc)))


def _handle_resume(args: dict[str, Any], **kwargs: Any) -> str:
    try:
        if not isinstance(args, dict):
            return _json_result(_structured_error("ValueError", "arguments must be an object"))
        snapshot = args.get("snapshot")
        if not isinstance(snapshot, str) or not snapshot.strip():
            return _json_result(_structured_error("ValueError", "snapshot must be a non-empty base64 string"))
        try:
            timeout_ms = _validate_timeout_ms(args.get("timeout_ms"))
        except ValueError as exc:
            return _json_result(_structured_error("ValueError", str(exc)))
        max_snapshot = Limits().max_snapshot_bytes
        max_b64_len = 4 * ((max_snapshot + 2) // 3)
        text = snapshot.strip()
        if len(text) > max_b64_len:
            return _json_result(_structured_error(
                "SnapshotError",
                f"snapshot exceeds maximum encoded size for max_snapshot_bytes ({max_snapshot})",
            ))
        try:
            raw = base64.b64decode(text.encode("ascii"), validate=True)
        except Exception as exc:
            return _json_result(_structured_error("SnapshotError", f"Invalid base64 snapshot: {exc}"))
        runtime = _build_runtime(timeout_ms=timeout_ms)
        try:
            result = runtime.resume(raw).run()
        except Exception as exc:
            result = _structured_error(type(exc).__name__, str(exc))
        return _json_result(result)
    except Exception as exc:
        return _json_result(_structured_error(type(exc).__name__, str(exc)))


def _handle_search(args: dict[str, Any], **_kwargs: Any) -> str:
    try:
        if not isinstance(args, dict):
            return _json_result(_structured_error("ValueError", "arguments must be an object"))
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return _json_result(_structured_error("ValueError", "query must be a non-empty string"))
        query = _clamp_query(query)
        try:
            limit = _clamp_limit(args.get("limit"), default=10)
        except ValueError as exc:
            return _json_result(_structured_error("ValueError", str(exc)))
        catalog, catalog_error = _catalog_with_error(_plugin_ctx)
        if catalog_error is not None:
            return _json_result({
                "ok": False,
                "query": query,
                "results": [],
                "error": {"kind": "RuntimeError", "message": catalog_error},
            })
        index = ToolSearchIndex(catalog)
        return _json_result({"query": query, "results": index.search(query, limit=limit)})
    except Exception as exc:
        return _json_result(_structured_error(type(exc).__name__, str(exc)))


def register(ctx: Any) -> None:
    """Register PsychoScript tools with Hermes Agent."""
    global _plugin_ctx
    _plugin_ctx = ctx
    ctx.register_tool(
        name="psychoscript_execute",
        toolset="psychoscript",
        schema={
            "name": "psychoscript_execute",
            "description": (
                "Execute a strict-mode JavaScript program inside a confined PsychoScript bytecode "
                "VM (no installed Hermes tool or this plugin raises SuspendSignal, so this tool "
                "runs to completion, error, timeout, or a limit and never suspends). Nested tool "
                "calls and discovery stay within the current session's enabled tools, caller "
                "context, and approval/veto checks (requires Hermes >= 1.1.0; nested calls decline "
                "when the scoped path is unavailable). Run shell commands via "
                "tools.terminal({ command, workdir }) or tools.shell.exec({ command, cwd, timeout_ms }), "
                "call permitted session tools via tools.<name>({...}) or "
                "tools.<namespace>.<name>({...}), and discover permitted tools lazily with "
                "search(query). Execution is bounded by timeout, step, frame, host-call, and "
                "output-size limits."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "JavaScript program to compile to bytecode and execute.",
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "description": "Execution timeout in milliseconds (default 30000, clamped 100..600000).",
                        "default": 30000,
                    },
                },
                "required": ["code"],
            },
        },
        handler=_handle_execute,
    )
    ctx.register_tool(
        name="psychoscript_resume",
        toolset="psychoscript",
        schema={
            "name": "psychoscript_resume",
            "description": (
                "Resume a build-pinned PsychoScript snapshot produced by a compatible PsychoScript "
                "VM build/host path. Snapshots are validation- and size-bounded and rejected on "
                "format/build mismatch. No tool installed by Hermes or exposed by this plugin "
                "raises SuspendSignal, so psychoscript_execute never suspends or produces "
                "snapshots; only custom embedders/host functions can suspend a run."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "snapshot": {
                        "type": "string",
                        "description": (
                            "Base64-encoded snapshot from a compatible PsychoScript build/host path "
                            "(not produced by any tool installed by Hermes or this plugin)."
                        ),
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "description": "Execution timeout in milliseconds (default 30000, clamped 100..600000).",
                        "default": 30000,
                    },
                },
                "required": ["snapshot"],
            },
        },
        handler=_handle_resume,
    )
    ctx.register_tool(
        name="psychoscript_search",
        toolset="psychoscript",
        schema={
            "name": "psychoscript_search",
            "description": (
                "Field-weighted BM25 search over Hermes tools enabled for the current session "
                "(scoped by the active tool-call grant). Declines when scoped tool discovery is "
                "unavailable."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query (verbs, tool names, domains; max 512 chars)."},
                    "limit": {"type": "integer", "description": "Maximum results to return (1..50).", "default": 10},
                },
                "required": ["query"],
            },
        },
        handler=_handle_search,
    )
