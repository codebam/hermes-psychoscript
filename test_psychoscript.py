"""Unit tests for the PsychoScript Hermes plugin."""

from __future__ import annotations

import base64
import contextlib
import contextvars
import copy
import importlib.util
import json
import sys
import types
import unittest
import zlib
from pathlib import Path
from unittest import mock

PLUGIN_DIR = Path(__file__).resolve().parent
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))
if str(PLUGIN_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR.parent))

from search import ToolSearchIndex  # noqa: E402
from vm import (  # noqa: E402
    BUILD_HASH,
    SNAPSHOT_FORMAT,
    HostFn,
    Limits,
    Runtime,
    SnapshotError,
    SuspendSignal,
    from_bytes,
    to_bytes,
)


class _FakeHermesRegistry:
    """Mimics Hermes ToolRegistry's real get_all_tool_names / get_definitions / dispatch API."""

    def __init__(self, defs: dict | None = None) -> None:
        self.dispatch_calls: list[tuple[str, dict, dict]] = []
        self.get_definitions_calls: list[tuple[set[str], bool]] = []
        self._defs = defs if defs is not None else {
            "terminal": {
                "type": "function",
                "function": {
                    "name": "terminal",
                    "description": "Run a shell command in the configured terminal backend.",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                },
            },
            "mcp__xerj__xerj_search": {
                "type": "function",
                "function": {
                    "name": "mcp__xerj__xerj_search",
                    "description": "Search indexed files.",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                },
            },
        }

    def get_all_tool_names(self) -> list[str]:
        return sorted(self._defs)

    def get_definitions(self, tool_names: set[str], quiet: bool = False) -> list[dict]:
        self.get_definitions_calls.append((set(tool_names), quiet))
        return [self._defs[n] for n in sorted(tool_names) if n in self._defs]

    def dispatch(self, name: str, args: dict, **kwargs):
        self.dispatch_calls.append((name, dict(args), dict(kwargs)))
        raise AssertionError("registry.dispatch must never be called by the plugin")

    def call(self, name: str, args: dict):
        self.dispatch_calls.append((name, dict(args), {}))
        raise AssertionError("registry.call must never be called by the plugin")


class _RecordingCtx:
    def __init__(self) -> None:
        self.registered: list[str] = []

    def register_tool(self, name=None, **kwargs) -> None:
        self.registered.append(name or kwargs.get("name"))


class _NoCallToolCtx(_RecordingCtx):
    pass


class _ScopedCtx(_RecordingCtx):
    def __init__(self, call_tool_impl=None) -> None:
        super().__init__()
        self.calls: list[tuple[str, dict]] = []
        self._impl = call_tool_impl

    def call_tool(self, name: str, args: dict):
        self.calls.append((name, dict(args)))
        if self._impl is not None:
            return self._impl(name, dict(args))
        if name == "terminal":
            return {
                "exit_code": 0,
                "output": f"ran:{args.get('command')}",
                "workdir": args.get("workdir"),
            }
        return {"ok": True, "tool": name}


class _FakeGrant:
    def __init__(self, permitted: set[str]) -> None:
        self.permitted = set(permitted)
        self.checked: list[str] = []

    def permits(self, name: str) -> bool:
        self.checked.append(name)
        return name in self.permitted


@contextlib.contextmanager
def _active_grant(grant):
    module = types.ModuleType("tools.calls")
    module._grant = contextvars.ContextVar("nested_tool_grant", default=grant)
    previous = sys.modules.get("tools.calls")
    sys.modules["tools.calls"] = module
    try:
        yield module
    finally:
        if previous is None:
            sys.modules.pop("tools.calls", None)
        else:
            sys.modules["tools.calls"] = previous


def _load_plugin():
    spec = importlib.util.spec_from_file_location(
        "_test_hermes_psychoscript",
        str(PLUGIN_DIR / "__init__.py"),
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    assert spec is not None and spec.loader is not None
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def _fresh_state(code: str = "let x = 1; x + 2") -> dict:
    return Runtime().program(code).snapshot()


def _encode_envelope(
    state,
    *,
    fmt: str | None = None,
    build: str | None = None,
    extra: dict | None = None,
    drop: str | None = None,
    allow_nan: bool = False,
) -> bytes:
    envelope = {
        "format": SNAPSHOT_FORMAT if fmt is None else fmt,
        "build": BUILD_HASH if build is None else build,
        "state": state,
    }
    if extra:
        envelope.update(extra)
    if drop:
        envelope.pop(drop, None)
    raw = json.dumps(envelope, separators=(",", ":"), allow_nan=allow_nan).encode("utf-8")
    return zlib.compress(raw)


class TestPsychoScriptVM(unittest.TestCase):
    def test_arithmetic_and_trailing_expr(self) -> None:
        rt = Runtime()
        res = rt.execute("let x = 20; let y = 22; x + y")
        self.assertTrue(res["ok"])
        self.assertEqual(res["value"], 42)

    def test_closures_and_array_methods(self) -> None:
        rt = Runtime()
        res = rt.execute("""
            const makeAdder = (n) => (x) => x + n;
            const add10 = makeAdder(10);
            return [1, 2, 3].map(add10).filter((v) => v > 11).reduce((a, b) => a + b, 0);
        """)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["value"], 25)

    def test_template_literals_and_console(self) -> None:
        rt = Runtime()
        res = rt.execute("""
            const name = "hermes";
            console.log(`hello ${name}!`);
            return `hi ${name.toUpperCase()}`;
        """)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["value"], "hi HERMES")
        self.assertEqual(res["logs"], [{"level": "log", "message": "hello hermes!"}])

    def test_try_catch_and_throw(self) -> None:
        rt = Runtime()
        res = rt.execute("""
            let caught = null;
            try {
                throw "boom";
            } catch (e) {
                caught = e;
            }
            return caught;
        """)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["value"], "boom")

    def test_for_of_and_objects(self) -> None:
        rt = Runtime()
        res = rt.execute("""
            const items = [{ a: 1 }, { a: 2 }, { a: 3 }];
            let total = 0;
            for (const item of items) {
                total += item.a;
            }
            return { total, count: items.length };
        """)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["value"], {"total": 6, "count": 3})

    def test_host_namespace_and_await(self) -> None:
        def fake_echo(args):
            return {"echo": args.get("text", "").upper()}

        rt = Runtime(globals_map={"tools": {"echo": HostFn(fn=fake_echo)}})
        res = rt.execute("""
            const out = await tools.echo({ text: "codemode" });
            return out.echo;
        """)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["value"], "CODEMODE")

    def test_host_exception_returns_structured_error(self) -> None:
        def boom(_args):
            raise PermissionError("blocked")

        rt = Runtime(globals_map={"tools": {"boom": HostFn(fn=boom)}})
        res = rt.execute('console.log("before"); return tools.boom({});')
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], {"kind": "PermissionError", "message": "blocked"})
        self.assertEqual(res["logs"], [{"level": "log", "message": "before"}])

    def test_suspend_and_resume_roundtrip(self) -> None:
        calls = {"n": 0}

        def fetch_num(n):
            calls["n"] += 1
            if n == 2 and calls["n"] == 2:
                raise SuspendSignal("waiting on external call")
            return n * 10

        code = """
            let total = 0;
            for (const n of [1, 2, 3]) {
                total += await fetchNumber(n);
            }
            return total;
        """
        rt1 = Runtime(globals_map={"fetchNumber": HostFn(fn=fetch_num, idempotent=True)})
        res1 = rt1.execute(code)
        self.assertFalse(res1["ok"])
        self.assertTrue(res1.get("suspended"))
        raw_bytes = base64.b64decode(res1["snapshot"].encode("ascii"))

        # Resume in a brand new Runtime instance.
        rt2 = Runtime(globals_map={"fetchNumber": HostFn(fn=lambda n: n * 10, idempotent=True)})
        res2 = rt2.resume(raw_bytes).run()
        self.assertTrue(res2["ok"], res2)
        self.assertEqual(res2["value"], 60)

    def test_from_bytes_roundtrip_valid_state(self) -> None:
        state = _fresh_state()
        self.assertEqual(from_bytes(_encode_envelope(state)), state)

    def test_snapshot_rejects_tampered_bytes(self) -> None:
        with self.assertRaises(SnapshotError):
            from_bytes(b"not-a-valid-snapshot")

    def test_from_bytes_rejects_oversized_input_and_bomb_and_bad_zlib(self) -> None:
        state = _fresh_state()
        valid = _encode_envelope(state)
        with self.assertRaises(SnapshotError):
            from_bytes(b"x" * 100_000)
        bomb_raw = b'{"format":"psychoscript-py-v2","build":"x","pad":"' + b"A" * 600_000 + b'"}'
        bomb = zlib.compress(bomb_raw)
        self.assertLess(len(bomb), 64_000)
        with self.assertRaises(SnapshotError):
            from_bytes(bomb)
        with self.assertRaises(SnapshotError):
            from_bytes(valid + b"trailing-garbage")
        with self.assertRaises(SnapshotError):
            from_bytes(valid[:-2])
        with self.assertRaises(SnapshotError):
            from_bytes(b"")

    def test_from_bytes_rejects_non_finite_json(self) -> None:
        state = _fresh_state()
        raw_nan = (
            '{"format":"' + SNAPSHOT_FORMAT + '","build":"' + BUILD_HASH
            + '","state":{"value":NaN}}'
        ).encode("utf-8")
        with self.assertRaises(SnapshotError):
            from_bytes(zlib.compress(raw_nan))
        raw_inf = (
            '{"format":"' + SNAPSHOT_FORMAT + '","build":"' + BUILD_HASH
            + '","state":{"value":Infinity}}'
        ).encode("utf-8")
        with self.assertRaises(SnapshotError):
            from_bytes(zlib.compress(raw_inf))
        # Also reject state-level non-finite numbers encoded via allow_nan.
        bad_state = copy.deepcopy(state)
        bad_state["stack"] = [float("nan")]
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_state, allow_nan=True))

    def test_from_bytes_rejects_envelope_format_build_errors(self) -> None:
        state = _fresh_state()
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(state, fmt="psychoscript-py-v1"))
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(state, build="deadbeefdeadbeef"))
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(state, extra={"extra": True}))
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(state, drop="build"))
        self.assertEqual(SNAPSHOT_FORMAT, "psychoscript-py-v2")

    def test_from_bytes_rejects_bad_state_structure(self) -> None:
        state = _fresh_state()

        bad_opcode = copy.deepcopy(state)
        bad_opcode["code"][0] = ["NOT_AN_OPCODE", None]
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_opcode))

        bad_arg = copy.deepcopy(state)
        bad_arg["code"][0] = ["LOAD", 123]
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_arg))

        bad_frame_env = copy.deepcopy(state)
        bad_frame_env["frames"][0]["env"] = "99"
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_frame_env))

        bad_frame_pc = copy.deepcopy(state)
        bad_frame_pc["frames"][0]["pc"] = 9999
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_frame_pc))

        bad_handler = copy.deepcopy(state)
        bad_handler["frames"][0]["handlers"] = [{"catch_pc": 0, "stack_len": 5}]
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_handler))

        bad_parent = copy.deepcopy(state)
        bad_parent["envs"]["0"]["parent"] = "1"
        bad_parent["envs"]["1"] = {"parent": "0", "vars": {}}
        bad_parent["next_env_id"] = 2
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_parent))

        cycle = copy.deepcopy(state)
        cycle["envs"]["1"] = {"parent": "2", "vars": {}}
        cycle["envs"]["2"] = {"parent": "1", "vars": {}}
        cycle["next_env_id"] = 3
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(cycle))

        bad_iter = copy.deepcopy(state)
        bad_iter["iterators"] = {"1": {"items": [1], "idx": 2}}
        bad_iter["next_iter_id"] = 2
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_iter))

        bad_next_env = copy.deepcopy(state)
        bad_next_env["next_env_id"] = 99
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_next_env))

        bad_next_iter = copy.deepcopy(state)
        bad_next_iter["next_iter_id"] = 99
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_next_iter))

        bad_steps = copy.deepcopy(state)
        bad_steps["steps"] = -1
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_steps))

    def test_from_bytes_rejects_oversize_counts_and_values(self) -> None:
        state = _fresh_state()
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(state), limits=Limits(max_envs=0))

        too_long = copy.deepcopy(state)
        too_long["stack"] = ["abcdef"]
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(too_long), limits=Limits(max_string_chars=3))

        too_wide = copy.deepcopy(state)
        too_wide["stack"] = [[1, 2, 3]]
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(too_wide), limits=Limits(max_collection_items=2))

        too_deep = copy.deepcopy(state)
        too_deep["stack"] = [[[[1]]]]
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(too_deep), limits=Limits(max_value_depth=2))

        too_many_logs = copy.deepcopy(state)
        too_many_logs["logs"] = [
            {"level": "log", "message": "a"},
            {"level": "log", "message": "b"},
            {"level": "log", "message": "c"},
        ]
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(too_many_logs), limits=Limits(max_log_entries=2))

        bad_log_level = copy.deepcopy(state)
        bad_log_level["logs"] = [{"level": "bogus", "message": "a"}]
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_log_level))

        bad_log_msg = copy.deepcopy(state)
        bad_log_msg["logs"] = [{"level": "log", "message": "x" * 50}]
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_log_msg), limits=Limits(max_log_message_bytes=10))

        bad_value_shape = copy.deepcopy(state)
        bad_value_shape["stack"] = [{"__ps_host__": 123}]
        with self.assertRaises(SnapshotError):
            from_bytes(_encode_envelope(bad_value_shape))

        dict_with_tuple = copy.deepcopy(state)
        dict_with_tuple["stack"] = [(1, 2)]
        with self.assertRaises(SnapshotError):
            Runtime().resume(dict_with_tuple)

    def test_to_bytes_max_snapshot_bytes_and_run_snapshot_error(self) -> None:
        state = _fresh_state()
        with self.assertRaises(SnapshotError):
            to_bytes(state, max_snapshot_bytes=10)

        def suspend(_args=None):
            raise SuspendSignal("pause")

        rt = Runtime(
            globals_map={"suspend": HostFn(fn=suspend, idempotent=True)},
            limits=Limits(max_snapshot_bytes=1),
        )
        res = rt.execute("return suspend();")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["kind"], "SnapshotError")

    def test_runtime_resume_rejects_invalid_inputs_and_unknown_hosts(self) -> None:
        rt = Runtime()
        with self.assertRaises(SnapshotError):
            rt.resume({"bad": "state"})
        with self.assertRaises(SnapshotError):
            rt.resume("not-valid-base64!!!")
        with self.assertRaises(SnapshotError):
            rt.resume("")
        with self.assertRaises(SnapshotError):
            rt.resume(12345)  # type: ignore[arg-type]

        def suspend(_args=None):
            raise SuspendSignal("pause")

        rt1 = Runtime(globals_map={"fetchNumber": HostFn(fn=suspend, idempotent=True)})
        res1 = rt1.execute("return await fetchNumber(1);")
        self.assertTrue(res1.get("suspended"), res1)
        raw = base64.b64decode(res1["snapshot"].encode("ascii"))
        # Snapshot references fetchNumber, which is not in this runtime's host table.
        with self.assertRaises(SnapshotError):
            Runtime().resume(raw)
        with self.assertRaises(SnapshotError):
            Runtime().resume(base64.b64decode(res1["snapshot"].encode("ascii")).decode("latin1"))

    def test_max_steps_limit(self) -> None:
        rt = Runtime(limits=Limits(max_steps=100))
        res = rt.execute("while (true) {}")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["kind"], "RangeError")

    def test_max_frames_recursion_is_range_error(self) -> None:
        rt = Runtime(limits=Limits(max_frames=16))
        res = rt.execute("function f() { return f(); } return f();")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["kind"], "RangeError")
        self.assertIn("max_frames", res["error"]["message"])

    def test_max_host_calls_enforced(self) -> None:
        calls = {"n": 0}

        def ping(_args=None):
            calls["n"] += 1
            return calls["n"]

        rt = Runtime(
            globals_map={"ping": HostFn(fn=ping, idempotent=True)},
            limits=Limits(max_host_calls=2, max_steps=10_000),
        )
        res = rt.execute("let total = 0; for (let i = 0; i < 5; i++) { total += await ping(); } return total;")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["kind"], "RangeError")
        self.assertIn("max_host_calls", res["error"]["message"])
        self.assertEqual(calls["n"], 2)

    def test_log_and_message_budgets_truncate_with_marker(self) -> None:
        rt = Runtime(limits=Limits(max_log_entries=2))
        res = rt.execute('console.log("one"); console.log("two"); console.log("three");')
        self.assertTrue(res["ok"], res)
        self.assertLessEqual(len(res["logs"]), 2)
        self.assertTrue(any("truncated" in entry["message"] for entry in res["logs"]), res["logs"])

        rt2 = Runtime(limits=Limits(max_log_message_bytes=50))
        res2 = rt2.execute('console.log("x".repeat(500));')
        self.assertTrue(res2["ok"], res2)
        self.assertEqual(len(res2["logs"]), 1)
        msg = res2["logs"][0]["message"]
        self.assertLessEqual(len(msg.encode("utf-8")), 50)
        self.assertIn("truncated", msg)

        rt3 = Runtime(limits=Limits(max_log_bytes=200, max_log_message_bytes=80))
        res3 = rt3.execute(
            'for (let i = 0; i < 10; i++) { console.log("m".repeat(70)); }'
        )
        self.assertTrue(res3["ok"], res3)
        total = sum(len(json.dumps(entry, separators=(",", ":"))) for entry in res3["logs"])
        self.assertLessEqual(total, 200)
        self.assertTrue(any("truncated" in entry["message"] for entry in res3["logs"]), res3["logs"])

    def test_growth_ops_are_bounded(self) -> None:
        rt = Runtime(limits=Limits(max_string_chars=100, max_collection_items=5, max_steps=10_000))
        res = rt.execute('return "a".repeat(1000);')
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["kind"], "RangeError")

        res2 = rt.execute('let a = "x".repeat(60); return a + a + a;')
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["error"]["kind"], "RangeError")

        res3 = rt.execute("const a = []; for (let i = 0; i < 10; i++) { a.push(1); } return a;")
        self.assertFalse(res3["ok"])
        self.assertEqual(res3["error"]["kind"], "RangeError")

        res4 = rt.execute("return 2 ** 100000;")
        self.assertFalse(res4["ok"])
        self.assertEqual(res4["error"]["kind"], "RangeError")

    def test_output_budget_returns_structured_range_error_with_trimmed_logs(self) -> None:
        rt = Runtime(limits=Limits(max_output_bytes=300, max_log_entries=50))
        res = rt.execute(
            'for (let i = 0; i < 20; i++) { console.log("log-" + i + "-" + "x".repeat(40)); } '
            'return "y".repeat(500);'
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["kind"], "RangeError")
        self.assertLessEqual(len(json.dumps(res, separators=(",", ":"))), 300)
        self.assertTrue(any("truncated" in entry["message"] for entry in res["logs"]) or len(res["logs"]) < 20)

        # Oversized error payload is still bounded.
        res2 = Runtime(limits=Limits(max_output_bytes=300)).execute('throw "e".repeat(2000);')
        self.assertFalse(res2["ok"])
        self.assertLessEqual(len(json.dumps(res2, separators=(",", ":"))), 300)

    def test_bm25_search(self) -> None:
        idx = ToolSearchIndex([
            {"name": "slack_post_message", "description": "Post a message to a Slack channel"},
            {"name": "github_list_prs", "description": "List pull requests in a repository"},
            {"name": "terminal", "description": "Run a shell command"},
        ])
        hits = idx.search("post slack")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["name"], "slack_post_message")

    def test_hermes_scoped_nested_calls_and_discovery(self) -> None:
        pkg = _load_plugin()
        fake_reg = _FakeHermesRegistry(defs={
            **dict(_FakeHermesRegistry()._defs),
            "psychoscript_execute": {
                "type": "function",
                "function": {"name": "psychoscript_execute", "description": "self"},
            },
        })
        ctx = _ScopedCtx()
        pkg.register(ctx)
        self.assertEqual(
            ctx.registered,
            ["psychoscript_execute", "psychoscript_resume", "psychoscript_search"],
        )
        grant = _FakeGrant({"terminal"})
        with _active_grant(grant), mock.patch.object(pkg, "_get_registry", return_value=fake_reg):
            names = [item["name"] for item in pkg._list_catalog()]
            self.assertEqual(names, ["terminal", "shell_exec"])
            self.assertTrue(all(len(call[0]) == 1 and call[1] is True for call in fake_reg.get_definitions_calls))
            self.assertIn("mcp__xerj__xerj_search", grant.checked)
            self.assertNotIn("mcp__xerj__xerj_search", names)

            search_res = json.loads(pkg._handle_search({"query": "xerj", "limit": 5}))
            self.assertEqual(search_res["results"], [])
            search_res2 = json.loads(pkg._handle_search({"query": "shell exec", "limit": 5}))
            self.assertIn("shell_exec", [r["name"] for r in search_res2["results"]])

            exec_res = json.loads(
                pkg._handle_execute(
                    {
                        "code": """
                            const a = await tools.terminal({ command: "echo hi", workdir: "/tmp" });
                            const b = await tools.shell.exec({ command: "git status", cwd: "/repo", timeout_ms: 4500 });
                            const c = await tools.shell.exec({ argv: ["echo", "hello world"], cwd: "/repo" });
                            return { a, b, c };
                        """
                    },
                    task_id="task-42",
                    session_id="sess-9",
                )
            )
            self.assertTrue(exec_res["ok"], exec_res)
            self.assertEqual(exec_res["value"]["a"]["output"], "ran:echo hi")
            self.assertEqual(exec_res["value"]["b"]["workdir"], "/repo")
            self.assertEqual(exec_res["value"]["c"]["output"], "ran:echo 'hello world'")

            self.assertEqual(fake_reg.dispatch_calls, [])
            self.assertEqual(len(ctx.calls), 3)
            self.assertEqual(
                ctx.calls[0], ("terminal", {"command": "echo hi", "workdir": "/tmp"})
            )
            self.assertEqual(
                ctx.calls[1], ("terminal", {"command": "git status", "workdir": "/repo", "timeout": 5})
            )
            self.assertEqual(
                ctx.calls[2], ("terminal", {"command": "echo 'hello world'", "workdir": "/repo"})
            )

    def test_discovery_and_search_decline_without_scoped_grant_or_ctx(self) -> None:
        pkg = _load_plugin()
        fake_reg = _FakeHermesRegistry()
        ctx = _ScopedCtx()
        pkg.register(ctx)
        with mock.patch.object(pkg, "_get_registry", return_value=fake_reg):
            # No tools.calls module / no active grant.
            with mock.patch.dict(sys.modules, {"tools.calls": None}):
                res = json.loads(pkg._handle_search({"query": "shell"}))
                self.assertFalse(res.get("ok", True))
                self.assertIn("unavailable", res["error"]["message"])
                exec_res = json.loads(pkg._handle_execute({"code": "return await search('shell');"}))
                self.assertFalse(exec_res["ok"])
                self.assertEqual(exec_res["error"]["kind"], "RuntimeError")

            with _active_grant(None):
                res2 = json.loads(pkg._handle_search({"query": "shell"}))
                self.assertFalse(res2.get("ok", True))
                self.assertIn("grant", res2["error"]["message"])

            with _active_grant(_FakeGrant({"terminal"})):
                res3 = json.loads(pkg._handle_search({"query": "shell"}))
                self.assertTrue(res3["results"])
                self.assertTrue(res3["results"][0]["name"] in {"terminal", "shell_exec"})

        # Missing ctx.call_tool declines nested calls.
        pkg2 = _load_plugin()
        no_ctx = _NoCallToolCtx()
        pkg2.register(no_ctx)
        res4 = json.loads(
            pkg2._handle_execute({"code": 'return await tools.call("terminal", { command: "echo hi" });'})
        )
        self.assertFalse(res4["ok"])
        self.assertEqual(res4["error"]["kind"], "RuntimeError")
        self.assertIn("call_tool", res4["error"]["message"])
        res5 = json.loads(pkg2._handle_search({"query": "terminal"}))
        self.assertFalse(res5.get("ok", True))
        with self.assertRaises(RuntimeError):
            pkg2._call_hermes_tool("terminal", {"command": "echo hi"})

    def test_handler_arg_validation_and_timeout_clamping(self) -> None:
        pkg = _load_plugin()
        ctx = _ScopedCtx()
        pkg.register(ctx)
        for bad in (
            {},
            {"code": ""},
            {"code": "   "},
            {"code": 123},
            {"code": "return 1;", "timeout_ms": True},
            {"code": "return 1;", "timeout_ms": 12.5},
            {"code": "return 1;", "timeout_ms": float("nan")},
            {"code": "return 1;", "timeout_ms": "1000"},
            {"code": "return 1;", "timeout_ms": -1},
        ):
            res = json.loads(pkg._handle_execute(bad))
            self.assertFalse(res["ok"], bad)
            self.assertEqual(res["error"]["kind"], "ValueError", bad)
        self.assertEqual(pkg._validate_timeout_ms(1), 100)
        self.assertEqual(pkg._validate_timeout_ms(10**9), 600_000)
        self.assertEqual(pkg._validate_timeout_ms(None), 30_000)
        ok = json.loads(pkg._handle_execute({"code": "return 1 + 1;", "timeout_ms": 50}))
        self.assertTrue(ok["ok"], ok)
        self.assertEqual(ok["value"], 2)

        self.assertFalse(json.loads(pkg._handle_search({"query": ""}))["ok"])
        self.assertFalse(json.loads(pkg._handle_search({"query": "x", "limit": -1}))["ok"])
        self.assertFalse(json.loads(pkg._handle_search({"query": "x", "limit": True}))["ok"])
        self.assertFalse(json.loads(pkg._handle_resume({"snapshot": ""}))["ok"])
        self.assertFalse(json.loads(pkg._handle_resume({"snapshot": 123}))["ok"])
        bad_b64 = json.loads(pkg._handle_resume({"snapshot": "!!!!"}))
        self.assertFalse(bad_b64["ok"])
        self.assertEqual(bad_b64["error"]["kind"], "SnapshotError")
        too_long = json.loads(pkg._handle_resume({"snapshot": "A" * 100_000}))
        self.assertFalse(too_long["ok"])
        self.assertEqual(too_long["error"]["kind"], "SnapshotError")

        state = _fresh_state()
        ok_resume = json.loads(
            pkg._handle_resume({"snapshot": base64.b64encode(_encode_envelope(state)).decode("ascii")})
        )
        self.assertTrue(ok_resume["ok"], ok_resume)
        self.assertEqual(ok_resume["value"], 3)

    def test_handler_search_clamps_query_and_limit(self) -> None:
        pkg = _load_plugin()
        ctx = _ScopedCtx()
        pkg.register(ctx)
        fake_reg = _FakeHermesRegistry()
        with _active_grant(_FakeGrant({"terminal"})), mock.patch.object(
            pkg, "_get_registry", return_value=fake_reg
        ):
            res = json.loads(pkg._handle_search({"query": "x" * 2000, "limit": 1000}))
            self.assertEqual(len(res["query"]), 512)
            self.assertLessEqual(len(res["results"]), 50)


if __name__ == "__main__":
    unittest.main()
