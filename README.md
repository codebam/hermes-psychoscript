# PsychoScript for Hermes Agent

A confined JavaScript bytecode VM (PsychoScript) plugin for Hermes Agent Code Mode, with build-pinned snapshot resume for custom embedders/host functions, inspired by https://anoma.ly/notes/codemode/ and https://github.com/anomalyco/psychoscript.

Pure Python, zero external dependencies. Requires Hermes `>=1.1.0` for scoped nested tool calls (`PluginContext.call_tool` / `tools.calls.call_nested_tool`).

## Tools

- `psychoscript_execute(code, timeout_ms=30000)` — Compiles a strict-mode JavaScript subset to bytecode and executes it on a confined stack VM. Nested tool calls and discovery are scoped to the current session's enabled tools, caller context, and ordinary approval/veto checks via Hermes's `PluginContext.call_tool` path: `tools.terminal({ command, workdir })`, `tools.shell.exec({ command, cwd, timeout_ms })` (mapped to `terminal`), `tools.<name>({...})`, `tools.<namespace>.<name>({...})`, `tools.call(name, args)`, and lazy discovery via `search(query)` / `tools.search(query)`. Only tools permitted by the live call's grant appear in the scoped catalog (plus `shell_exec` when `terminal` is permitted). If the scoped call path or active grant is unavailable, nested calls and searches decline with a structured error; there is no global-registry fallback. `timeout_ms` is validated and clamped to `100..600000`.
- `psychoscript_resume(snapshot, timeout_ms=30000)` — Resumes a snapshot produced by a **compatible PsychoScript build/host path**. Snapshots are pinned to the VM build (snapshot format/schema, opcode set, VM build version and `vm.py` source hash); wrong format/build, malformed or oversized data, invalid state, unknown host references, and missing/invalid base64 are rejected with a structured error. **No tool installed by Hermes or exposed by this plugin raises `SuspendSignal` today**, so `psychoscript_execute` never suspends and does not produce snapshots; only custom embedders or host functions that raise `SuspendSignal` can produce snapshots for `Runtime.resume` / `psychoscript_resume`.
- `psychoscript_search(query, limit=10)` — Field-weighted BM25 search over the current session's scoped tool catalog (filtered by the active call grant via Hermes's scoped path). Query length is clamped to 512 chars and `limit` to `1..50`; declines with a structured error when scoped discovery is unavailable.

## Features

- Lexer, recursive-descent parser, and bytecode compiler for strict-mode JS (`let`/`const`/`var`, functions & arrow functions, closures, `if`/`else`, `while`, `for`, `for..of`, `for..in`, `break`/`continue`, `try`/`catch`/`finally`, `throw`, template literals, spread, optional chaining `?.`, nullish coalescing `??`, `await`, `console.log`/`warn`/`error`, `Math`, `JSON`, `Object`, `Array`, `String`, `Number`).
- Resumable stack VM core with flat serialized environments and `SuspendSignal` support for custom embedders/host functions. Snapshots (`to_bytes` / `from_bytes`) are build-pinned to `SNAPSHOT_FORMAT` (`psychoscript-py-v2`), a snapshot schema version, `OPCODES`, and a `vm.py` source hash (with an explicit `VM_BUILD_VERSION` fallback when source bytes are unavailable). `from_bytes` caps compressed and decompressed size, rejects truncated/trailing zlib data, rejects non-finite JSON numbers, validates the envelope and complete VM state (opcodes/args, frames, environments, iterators, value shapes/depth/nodes/string sizes, logs, steps/metadata), and `Runtime.resume` additionally checks that referenced host functions exist in the runtime's host table.
- Bounded execution and output: timeouts, `max_steps`, `max_frames` (clean `RangeError` on recursion depth instead of Python `RecursionError`), `max_envs`, `max_iterators`, `max_host_calls`, `max_source_bytes`, string/collection/value caps, bounded string/array/object growth (`repeat`, `concat`, `push`, `spread`, `ADD`, safe `POW`), console log count/message/total-byte caps with explicit truncation markers, `max_snapshot_bytes`, `max_metadata_bytes`, and `max_output_bytes` bounding for success/error/suspend results with trimmed logs.
- Auto-parses JSON string tool outputs into native objects/arrays inside scripts.
- Scoped field-weighted BM25 tool search (name > namespace > description > params).
- Static display previews (`tool_display.py`): extracts shell commands (and, when none, other tool calls) from a program so Hermes tool rows read e.g. `nix flake prefetch ...` instead of `Psychoscript Execute`. Pure text analysis; it never executes the program.

## Disclosure

- **Ambient access:** None. The VM exposes no `fs`, `process`, timers, `eval`, or network access. The only outside access is through explicitly injected host functions (`tools.*` and `search`), and nested tool calls are subject to the current session's tool grant and Hermes approval/veto hooks.
- **Credentials & network:** This plugin reads no credentials and makes no network requests of its own; any permitted tool invoked from inside a script runs with the same permissions and behavior as calling that Hermes tool directly.
- **Stored data:** None. Snapshots are returned inline to custom embedders/callers.
- **Background threads:** None.
