"""Unit tests for PsychoScript tool display previews."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

PLUGIN_DIR = Path(os.environ.get("PS_PLUGIN_DIR") or Path(__file__).resolve().parent)
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from tool_display import (  # noqa: E402
    extract_shell_commands,
    extract_tool_calls,
    preview_for_args,
    summarize_code,
)


class TestExtractCommands(unittest.TestCase):
    def test_literal_command(self) -> None:
        code = (
            'const r = await tools.shell.exec({ command: "nix flake prefetch '
            '--json github:0xShugo/audio.cpp/49f 2>&1 | tail -5", timeout_ms: 30000 }); '
            'return r;'
        )
        self.assertEqual(
            extract_shell_commands(code),
            ["nix flake prefetch --json github:0xShugo/audio.cpp/49f 2>&1 | tail -5"],
        )
        summary = summarize_code(code)
        self.assertIsNotNone(summary)
        self.assertIn("nix flake prefetch", summary)
        self.assertNotIn("tools.shell.exec", summary)

    def test_loop_over_command_array(self) -> None:
        code = '''
const cmds = [
  "git status --short",
  "git log --oneline -5"
];
const out = [];
for (const c of cmds) {
  out.push((await tools.shell.exec({ command: c })).output);
}
return out.join("---");
'''
        self.assertEqual(
            extract_shell_commands(code),
            ["git status --short", "git log --oneline -5"],
        )
        summary = summarize_code(code)
        self.assertIsNotNone(summary)
        self.assertIn("git status --short", summary)
        self.assertIn("git log --oneline -5", summary)

    def test_variable_and_template_interpolation(self) -> None:
        tick = chr(96)
        code = (
            'const dir = "/tmp/demo";'
            'const r = await tools.shell.exec({ command: ' + tick +
            'cd $' + '{dir} && ls' + tick + ', timeout_ms: 5000 });'
            'return r;'
        )
        self.assertEqual(extract_shell_commands(code), ["cd /tmp/demo && ls"])

    def test_escaped_string_content(self) -> None:
        bs = chr(92)
        code = 'const r = await tools.shell.exec({ command: "printf ' + bs + '"a b' + bs + '" | wc -c" })'
        self.assertEqual(extract_shell_commands(code), ['printf "a b" | wc -c'])

    def test_concatenated_command(self) -> None:
        code = 'const r = await tools.shell.exec({ command: "git " + "status" })'
        self.assertEqual(extract_shell_commands(code), ["git status"])

    def test_multiple_commands_and_truncation(self) -> None:
        code = '''
const r = await tools.shell.exec({ command: "ls -la" });
const s = await tools.terminal({ command: "pwd" });
return r.output + s.output;
'''
        self.assertEqual(extract_shell_commands(code), ["ls -la", "pwd"])
        summary = summarize_code(code, max_len=8)
        self.assertIsNotNone(summary)
        self.assertLessEqual(len(summary), 8)
        self.assertTrue(summary.endswith("..."))

    def test_non_shell_tool_calls(self) -> None:
        code = '''
const f = await tools.read_file({ path: "/abs/file.py" });
await tools.patch({ path: "/abs/file.py", old_string: "a", new_string: "b" });
return f;
'''
        self.assertEqual(
            extract_tool_calls(code),
            ["read_file /abs/file.py", "patch /abs/file.py"],
        )
        summary = summarize_code(code)
        self.assertIsNotNone(summary)
        self.assertIn("read_file /abs/file.py", summary)
        self.assertIn("patch /abs/file.py", summary)

    def test_fallback_preview(self) -> None:
        self.assertEqual(summarize_code("let x = 1; return x;"), "let x = 1; return x;")
        self.assertIsNone(summarize_code("   "))


class TestPreviewHook(unittest.TestCase):
    def test_preview_for_args_extracts_command(self) -> None:
        code = 'const r = await tools.shell.exec({ command: "git status" }); return r;'
        self.assertIn("git status", preview_for_args({"code": code}))
        self.assertIn("git status", preview_for_args({"code": code}, max_len=80))
        self.assertIsNone(preview_for_args({"timeout_ms": 1000}))

    def test_preview_uses_host_command_summarizer(self) -> None:
        seen = []

        def summarize(command: str) -> str:
            seen.append(command)
            return "custom"

        code = 'const r = await tools.shell.exec({ command: "git status 2>&1 | tail -5" }); return r;'
        self.assertEqual(preview_for_args({"code": code}, summarize_command=summarize), "custom")
        self.assertEqual(seen, ["git status 2>&1 | tail -5"])


if __name__ == "__main__":
    unittest.main()
