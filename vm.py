"""Confined, resumable JavaScript bytecode VM (PsychoScript) for Hermes Agent.

Pure Python, zero external dependencies. Compiles a strict-mode subset of
JavaScript to bytecode and executes it on a stack VM with no ambient I/O.
Snapshots serialize the full VM state (frames, stack, lexical environments,
logs, metadata) to build-pinned bytes via JSON + zlib.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

# ---------------------------------------------------------------------------
# Sentinels & Errors
# ---------------------------------------------------------------------------

_UNDEFINED = {"__ps_undef__": True}
_IS_UNDEF = lambda v: isinstance(v, dict) and v.get("__ps_undef__") is True  # noqa: E731

OPCODES = [
    "CONST",
    "UNDEF",
    "LOAD",
    "DECL",
    "STORE",
    "POP",
    "DUP",
    "SWAP",
    "GET_PROP",
    "SET_PROP",
    "GET_IDX",
    "SET_IDX",
    "BUILD_ARR",
    "BUILD_OBJ",
    "SPREAD_ARR",
    "SPREAD_OBJ",
    "ADD",
    "SUB",
    "MUL",
    "DIV",
    "MOD",
    "POW",
    "EQ",
    "NEQ",
    "STRICT_EQ",
    "STRICT_NEQ",
    "LT",
    "LTE",
    "GT",
    "GTE",
    "NEG",
    "POS",
    "NOT",
    "TYPEOF",
    "IN",
    "JUMP",
    "JUMP_IF_FALSE",
    "JUMP_IF_TRUE",
    "JUMP_IF_NULLISH",
    "CALL",
    "CALL_METHOD",
    "MAKE_FN",
    "RETURN",
    "THROW",
    "SETUP_TRY",
    "POP_TRY",
    "AWAIT",
    "ITER_NEW",
    "ITER_NEXT",
    "KEYS",
    "NEW",
]

SNAPSHOT_FORMAT = "psychoscript-py-v2"
SNAPSHOT_SCHEMA_VERSION = 2
VM_BUILD_VERSION = "psychoscript-vm-0.3.0"
MAX_SNAPSHOT_COMPRESSED_BYTES = 64_000
MAX_SNAPSHOT_DECOMPRESSED_BYTES = 512_000
_MAX_NUMBER_BITS = 1024


def _vm_source_hash() -> str:
    """Fingerprint the VM implementation (fallback to an explicit build version)."""
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except OSError:
        return hashlib.sha256(VM_BUILD_VERSION.encode("utf-8")).hexdigest()


BUILD_HASH = hashlib.sha256(
    ":".join((
        SNAPSHOT_FORMAT,
        f"schema={SNAPSHOT_SCHEMA_VERSION}",
        f"vm={VM_BUILD_VERSION}",
        f"source={_vm_source_hash()}",
        "opcodes=" + ",".join(OPCODES),
    )).encode("utf-8")
).hexdigest()[:16]


class PsychoScriptError(Exception):
    """Base error raised by the PsychoScript compiler/VM."""

    def __init__(self, message: str, kind: str = "Error", line: int = 0, col: int = 0) -> None:
        super().__init__(message)
        self.kind = kind
        self.line = line
        self.col = col


class SyntaxErrorPS(PsychoScriptError):
    def __init__(self, message: str, line: int = 0, col: int = 0) -> None:
        super().__init__(message, kind="SyntaxError", line=line, col=col)


class SnapshotError(PsychoScriptError):
    def __init__(self, message: str) -> None:
        super().__init__(message, kind="SnapshotError")


class SuspendSignal(Exception):
    """Raised internally or by a host function to suspend the VM mid-run."""

    def __init__(self, reason: str = "suspended") -> None:
        super().__init__(reason)
        self.reason = reason


class _ThrowSignal(Exception):
    def __init__(self, value: Any) -> None:
        super().__init__(str(value))
        self.value = value


# ---------------------------------------------------------------------------
# Host Function Wrapper
# ---------------------------------------------------------------------------

@dataclass
class HostFn:
    """Explicit host function exposed to PsychoScript programs."""

    fn: Callable[..., Any]
    name: str = ""
    mode: str = "sync"  # "sync" | "async"
    idempotent: bool = False


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

@dataclass
class Token:
    kind: str
    value: Any
    line: int
    col: int


_KEYWORDS = {
    "let", "const", "var", "function", "async", "await", "return",
    "if", "else", "while", "for", "of", "in", "break", "continue",
    "try", "catch", "finally", "throw", "true", "false", "null",
    "undefined", "typeof", "new", "void", "class",
}

_TWO_CHAR = {
    "==", "!=", "<=", ">=", "&&", "||", "??", "=>", "**", "++", "--",
    "+=", "-=", "*=", "/=", "%=", "?.",
}
_THREE_CHAR = {"===", "!==", "..."}


def tokenize(src: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    n = len(src)
    line = 1
    col = 1

    def adv(count: int = 1) -> str:
        nonlocal i, line, col
        chunk = src[i : i + count]
        for ch in chunk:
            if ch == "\n":
                line += 1
                col = 1
            else:
                col += 1
        i += count
        return chunk

    def read_string(quote: str) -> str:
        start_line, start_col = line, col
        adv(1)
        out: list[str] = []
        while i < n:
            ch = src[i]
            if ch == quote:
                adv(1)
                return "".join(out)
            if ch == "\\":
                adv(1)
                if i >= n:
                    break
                esc = adv(1)
                mapping = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", "'": "'", '"': '"', "`": "`", "0": "\0"}
                out.append(mapping.get(esc, esc))
            else:
                out.append(adv(1))
        raise SyntaxErrorPS("Unterminated string literal", start_line, start_col)

    def read_template() -> list[tuple[str, Any]]:
        """Read a template literal into segments of ('str', s) or ('expr', tokens)."""
        start_line, start_col = line, col
        adv(1)  # opening `
        parts: list[tuple[str, Any]] = []
        buf: list[str] = []
        while i < n:
            ch = src[i]
            if ch == "`":
                adv(1)
                if buf:
                    parts.append(("str", "".join(buf)))
                return parts
            if ch == "\\":
                adv(1)
                if i < n:
                    esc = adv(1)
                    mapping = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", "`": "`", "$": "$"}
                    buf.append(mapping.get(esc, esc))
                continue
            if ch == "$" and i + 1 < n and src[i + 1] == "{":
                if buf:
                    parts.append(("str", "".join(buf)))
                    buf = []
                adv(2)
                depth = 1
                expr_start = i
                expr_line, expr_col = line, col
                while i < n and depth > 0:
                    c = src[i]
                    if c == "{":
                        depth += 1
                        adv(1)
                    elif c == "}":
                        depth -= 1
                        if depth == 0:
                            expr_src = src[expr_start:i]
                            adv(1)
                            parts.append(("expr", tokenize(expr_src)))
                            break
                        adv(1)
                    elif c in ("'", '"'):
                        read_string(c)
                    else:
                        adv(1)
                if depth != 0:
                    raise SyntaxErrorPS("Unterminated template expression", expr_line, expr_col)
                continue
            buf.append(adv(1))
        raise SyntaxErrorPS("Unterminated template literal", start_line, start_col)

    while i < n:
        ch = src[i]
        if ch in " \t\r\n":
            adv(1)
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                adv(1)
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            adv(2)
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                adv(1)
            if i + 1 < n:
                adv(2)
            continue

        tl, tc = line, col
        if ch in ("'", '"'):
            tokens.append(Token("STR", read_string(ch), tl, tc))
            continue
        if ch == "`":
            tokens.append(Token("TPL", read_template(), tl, tc))
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            start = i
            if ch == "0" and i + 1 < n and src[i + 1] in "xX":
                adv(2)
                while i < n and src[i] in "0123456789abcdefABCDEF_":
                    adv(1)
                tokens.append(Token("NUM", int(src[start:i].replace("_", ""), 16), tl, tc))
                continue
            has_dot = False
            while i < n and (src[i].isdigit() or src[i] == "_" or (src[i] == "." and not has_dot)):
                if src[i] == ".":
                    has_dot = True
                adv(1)
            if i < n and src[i] in "eE":
                has_dot = True
                adv(1)
                if i < n and src[i] in "+-":
                    adv(1)
                while i < n and src[i].isdigit():
                    adv(1)
            raw = src[start:i].replace("_", "")
            tokens.append(Token("NUM", float(raw) if has_dot else int(raw), tl, tc))
            continue

        if ch.isalpha() or ch in "_$":
            start = i
            while i < n and (src[i].isalnum() or src[i] in "_$"):
                adv(1)
            word = src[start:i]
            if word in _KEYWORDS:
                tokens.append(Token("KW", word, tl, tc))
            else:
                tokens.append(Token("ID", word, tl, tc))
            continue

        if i + 3 <= n and src[i : i + 3] in _THREE_CHAR:
            tokens.append(Token("OP", adv(3), tl, tc))
            continue
        if i + 2 <= n and src[i : i + 2] in _TWO_CHAR:
            tokens.append(Token("OP", adv(2), tl, tc))
            continue
        if ch in "(){}[],.;:+-*/%<>!=?&|~^":
            tokens.append(Token("OP", adv(1), tl, tc))
            continue

        raise SyntaxErrorPS(f"Unexpected character: {ch!r}", tl, tc)

    tokens.append(Token("EOF", None, line, col))
    return tokens


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------

class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def match(self, kind: str, value: Any = None) -> Optional[Token]:
        tok = self.peek()
        if tok.kind == kind and (value is None or tok.value == value):
            self.pos += 1
            return tok
        return None

    def expect(self, kind: str, value: Any = None) -> Token:
        tok = self.peek()
        if tok.kind == kind and (value is None or tok.value == value):
            self.pos += 1
            return tok
        want = f"{kind}({value!r})" if value is not None else kind
        raise SyntaxErrorPS(f"Expected {want}, got {tok.kind}({tok.value!r})", tok.line, tok.col)

    def eat_semi(self) -> None:
        self.match("OP", ";")

    def parse_program(self) -> dict[str, Any]:
        stmts: list[dict[str, Any]] = []
        while self.peek().kind != "EOF":
            stmts.append(self.parse_stmt())
        return {"t": "program", "body": stmts}

    def parse_block(self) -> list[dict[str, Any]]:
        self.expect("OP", "{")
        stmts: list[dict[str, Any]] = []
        while not self.match("OP", "}"):
            if self.peek().kind == "EOF":
                tok = self.peek()
                raise SyntaxErrorPS("Unclosed block '{'", tok.line, tok.col)
            stmts.append(self.parse_stmt())
        return stmts

    def parse_stmt(self) -> dict[str, Any]:
        tok = self.peek()
        if tok.kind == "OP" and tok.value == ";":
            self.pos += 1
            return {"t": "empty"}
        if tok.kind == "OP" and tok.value == "{":
            return {"t": "block", "body": self.parse_block()}
        if tok.kind == "KW":
            kw = tok.value
            if kw in ("let", "const", "var"):
                return self.parse_var_decl()
            if kw == "function" or (kw == "async" and self.peek(1).kind == "KW" and self.peek(1).value == "function"):
                return self.parse_fn_decl()
            if kw == "return":
                self.pos += 1
                if self.peek().kind in ("EOF",) or (self.peek().kind == "OP" and self.peek().value in (";", "}")):
                    self.eat_semi()
                    return {"t": "return", "value": None}
                val = self.parse_expr()
                self.eat_semi()
                return {"t": "return", "value": val}
            if kw == "if":
                return self.parse_if()
            if kw == "while":
                return self.parse_while()
            if kw == "for":
                return self.parse_for()
            if kw == "break":
                self.pos += 1
                self.eat_semi()
                return {"t": "break"}
            if kw == "continue":
                self.pos += 1
                self.eat_semi()
                return {"t": "continue"}
            if kw == "throw":
                self.pos += 1
                val = self.parse_expr()
                self.eat_semi()
                return {"t": "throw", "value": val}
            if kw == "try":
                return self.parse_try()
        expr = self.parse_expr()
        self.eat_semi()
        return {"t": "expr", "expr": expr}

    def parse_var_decl(self) -> dict[str, Any]:
        kind = self.expect("KW").value
        decls: list[dict[str, Any]] = []
        while True:
            name = self.expect("ID").value
            init = None
            if self.match("OP", "="):
                init = self.parse_assign()
            decls.append({"name": name, "init": init})
            if not self.match("OP", ","):
                break
        self.eat_semi()
        return {"t": "var", "kind": kind, "decls": decls}

    def parse_params(self) -> list[tuple[str, Optional[dict[str, Any]]]]:
        self.expect("OP", "(")
        params: list[tuple[str, Optional[dict[str, Any]]]] = []
        if not self.match("OP", ")"):
            while True:
                name = self.expect("ID").value
                default = None
                if self.match("OP", "="):
                    default = self.parse_assign()
                params.append((name, default))
                if not self.match("OP", ","):
                    break
            self.expect("OP", ")")
        return params

    def parse_fn_decl(self) -> dict[str, Any]:
        is_async = bool(self.match("KW", "async"))
        self.expect("KW", "function")
        name = self.expect("ID").value
        params = self.parse_params()
        body = self.parse_block()
        return {"t": "fn_decl", "name": name, "params": params, "body": body, "async": is_async}

    def parse_if(self) -> dict[str, Any]:
        self.expect("KW", "if")
        self.expect("OP", "(")
        test = self.parse_expr()
        self.expect("OP", ")")
        cons = self.parse_stmt()
        alt = None
        if self.match("KW", "else"):
            alt = self.parse_stmt()
        return {"t": "if", "test": test, "cons": cons, "alt": alt}

    def parse_while(self) -> dict[str, Any]:
        self.expect("KW", "while")
        self.expect("OP", "(")
        test = self.parse_expr()
        self.expect("OP", ")")
        body = self.parse_stmt()
        return {"t": "while", "test": test, "body": body}

    def parse_for(self) -> dict[str, Any]:
        self.expect("KW", "for")
        self.expect("OP", "(")
        # for (let x of/in iterable)
        if self.peek().kind == "KW" and self.peek().value in ("let", "const", "var"):
            saved = self.pos
            kind = self.expect("KW").value
            if self.peek().kind == "ID" and self.peek(1).kind == "KW" and self.peek(1).value in ("of", "in"):
                var_name = self.expect("ID").value
                loop_kw = self.expect("KW").value
                iterable = self.parse_expr()
                self.expect("OP", ")")
                body = self.parse_stmt()
                return {
                    "t": "for_of" if loop_kw == "of" else "for_in",
                    "kind": kind,
                    "name": var_name,
                    "iter": iterable,
                    "body": body,
                }
            self.pos = saved
            init = self.parse_var_decl()
        elif self.match("OP", ";"):
            init = None
        else:
            init = {"t": "expr", "expr": self.parse_expr()}
            self.expect("OP", ";")

        test = None
        if not self.match("OP", ";"):
            test = self.parse_expr()
            self.expect("OP", ";")
        update = None
        if not self.match("OP", ")"):
            update = self.parse_expr()
            self.expect("OP", ")")
        body = self.parse_stmt()
        return {"t": "for", "init": init, "test": test, "update": update, "body": body}

    def parse_try(self) -> dict[str, Any]:
        self.expect("KW", "try")
        body = self.parse_block()
        catch_param = None
        catch_body = None
        if self.match("KW", "catch"):
            if self.match("OP", "("):
                catch_param = self.expect("ID").value
                self.expect("OP", ")")
            catch_body = self.parse_block()
        finally_body = None
        if self.match("KW", "finally"):
            finally_body = self.parse_block()
        return {
            "t": "try",
            "body": body,
            "catch_param": catch_param,
            "catch_body": catch_body,
            "finally_body": finally_body,
        }

    # --- Expressions ---

    def parse_expr(self) -> dict[str, Any]:
        return self.parse_assign()

    def parse_assign(self) -> dict[str, Any]:
        # Arrow function check: x => ... or (a, b) => ...
        arrow = self._try_parse_arrow()
        if arrow is not None:
            return arrow

        expr = self.parse_ternary()
        tok = self.peek()
        if tok.kind == "OP" and tok.value in ("=", "+=", "-=", "*=", "/=", "%="):
            op = self.expect("OP").value
            val = self.parse_assign()
            return {"t": "assign", "op": op, "target": expr, "value": val}
        return expr

    def _try_parse_arrow(self) -> Optional[dict[str, Any]]:
        saved = self.pos
        is_async = bool(self.match("KW", "async"))
        params: list[tuple[str, Optional[dict[str, Any]]]] = []
        if self.peek().kind == "ID" and self.peek(1).kind == "OP" and self.peek(1).value == "=>":
            params.append((self.expect("ID").value, None))
            self.expect("OP", "=>")
        elif self.peek().kind == "OP" and self.peek().value == "(":
            try:
                params = self.parse_params()
            except SyntaxErrorPS:
                self.pos = saved
                return None
            if not self.match("OP", "=>"):
                self.pos = saved
                return None
        else:
            self.pos = saved
            return None

        if self.peek().kind == "OP" and self.peek().value == "{":
            body = self.parse_block()
        else:
            body = [{"t": "return", "value": self.parse_assign()}]
        return {"t": "fn_expr", "name": "", "params": params, "body": body, "async": is_async}

    def parse_ternary(self) -> dict[str, Any]:
        expr = self.parse_nullish()
        if self.match("OP", "?"):
            cons = self.parse_assign()
            self.expect("OP", ":")
            alt = self.parse_assign()
            return {"t": "ternary", "test": expr, "cons": cons, "alt": alt}
        return expr

    def parse_nullish(self) -> dict[str, Any]:
        expr = self.parse_or()
        while self.match("OP", "??"):
            expr = {"t": "bin", "op": "??", "left": expr, "right": self.parse_or()}
        return expr

    def parse_or(self) -> dict[str, Any]:
        expr = self.parse_and()
        while self.match("OP", "||"):
            expr = {"t": "bin", "op": "||", "left": expr, "right": self.parse_and()}
        return expr

    def parse_and(self) -> dict[str, Any]:
        expr = self.parse_eq()
        while self.match("OP", "&&"):
            expr = {"t": "bin", "op": "&&", "left": expr, "right": self.parse_eq()}
        return expr

    def parse_eq(self) -> dict[str, Any]:
        expr = self.parse_rel()
        while self.peek().kind == "OP" and self.peek().value in ("===", "!==", "==", "!="):
            op = self.expect("OP").value
            expr = {"t": "bin", "op": op, "left": expr, "right": self.parse_rel()}
        return expr

    def parse_rel(self) -> dict[str, Any]:
        expr = self.parse_add()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value in ("<", "<=", ">", ">="):
                op = self.expect("OP").value
                expr = {"t": "bin", "op": op, "left": expr, "right": self.parse_add()}
            elif tok.kind == "KW" and tok.value == "in":
                self.pos += 1
                expr = {"t": "bin", "op": "in", "left": expr, "right": self.parse_add()}
            else:
                break
        return expr

    def parse_add(self) -> dict[str, Any]:
        expr = self.parse_mul()
        while self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            op = self.expect("OP").value
            expr = {"t": "bin", "op": op, "left": expr, "right": self.parse_mul()}
        return expr

    def parse_mul(self) -> dict[str, Any]:
        expr = self.parse_pow()
        while self.peek().kind == "OP" and self.peek().value in ("*", "/", "%"):
            op = self.expect("OP").value
            expr = {"t": "bin", "op": op, "left": expr, "right": self.parse_pow()}
        return expr

    def parse_pow(self) -> dict[str, Any]:
        expr = self.parse_unary()
        if self.match("OP", "**"):
            expr = {"t": "bin", "op": "**", "left": expr, "right": self.parse_pow()}
        return expr

    def parse_unary(self) -> dict[str, Any]:
        tok = self.peek()
        if tok.kind == "OP" and tok.value in ("!", "-", "+"):
            op = self.expect("OP").value
            return {"t": "unary", "op": op, "arg": self.parse_unary()}
        if tok.kind == "OP" and tok.value in ("++", "--"):
            op = self.expect("OP").value
            return {"t": "update", "op": op, "prefix": True, "arg": self.parse_unary()}
        if tok.kind == "KW" and tok.value == "typeof":
            self.pos += 1
            return {"t": "unary", "op": "typeof", "arg": self.parse_unary()}
        if tok.kind == "KW" and tok.value == "await":
            self.pos += 1
            return {"t": "await", "arg": self.parse_unary()}
        if tok.kind == "KW" and tok.value == "void":
            self.pos += 1
            return {"t": "unary", "op": "void", "arg": self.parse_unary()}
        if tok.kind == "KW" and tok.value == "new":
            self.pos += 1
            callee = self.parse_member()
            args: list[dict[str, Any]] = []
            if self.peek().kind == "OP" and self.peek().value == "(":
                args = self.parse_args()
            return {"t": "new", "callee": callee, "args": args}
        return self.parse_postfix()

    def parse_args(self) -> list[dict[str, Any]]:
        self.expect("OP", "(")
        args: list[dict[str, Any]] = []
        if not self.match("OP", ")"):
            while True:
                if self.match("OP", "..."):
                    args.append({"t": "spread", "arg": self.parse_assign()})
                else:
                    args.append(self.parse_assign())
                if not self.match("OP", ","):
                    break
            self.expect("OP", ")")
        return args

    def parse_member(self) -> dict[str, Any]:
        expr = self.parse_primary()
        while True:
            if self.match("OP", "."):
                prop = self.expect("ID").value if self.peek().kind == "ID" else self.expect("KW").value
                expr = {"t": "prop", "obj": expr, "prop": prop, "opt": False}
            elif self.match("OP", "?."):
                if self.peek().kind == "OP" and self.peek().value == "[":
                    self.pos += 1
                    idx = self.parse_expr()
                    self.expect("OP", "]")
                    expr = {"t": "idx", "obj": expr, "idx": idx, "opt": True}
                else:
                    prop = self.expect("ID").value if self.peek().kind == "ID" else self.expect("KW").value
                    expr = {"t": "prop", "obj": expr, "prop": prop, "opt": True}
            elif self.match("OP", "["):
                idx = self.parse_expr()
                self.expect("OP", "]")
                expr = {"t": "idx", "obj": expr, "idx": idx, "opt": False}
            else:
                break
        return expr

    def parse_postfix(self) -> dict[str, Any]:
        expr = self.parse_primary()
        while True:
            if self.match("OP", "."):
                prop = self.expect("ID").value if self.peek().kind == "ID" else self.expect("KW").value
                expr = {"t": "prop", "obj": expr, "prop": prop, "opt": False}
            elif self.match("OP", "?."):
                if self.peek().kind == "OP" and self.peek().value == "[":
                    self.pos += 1
                    idx = self.parse_expr()
                    self.expect("OP", "]")
                    expr = {"t": "idx", "obj": expr, "idx": idx, "opt": True}
                else:
                    prop = self.expect("ID").value if self.peek().kind == "ID" else self.expect("KW").value
                    expr = {"t": "prop", "obj": expr, "prop": prop, "opt": True}
            elif self.match("OP", "["):
                idx = self.parse_expr()
                self.expect("OP", "]")
                expr = {"t": "idx", "obj": expr, "idx": idx, "opt": False}
            elif self.peek().kind == "OP" and self.peek().value == "(":
                args = self.parse_args()
                expr = {"t": "call", "callee": expr, "args": args}
            elif self.peek().kind == "OP" and self.peek().value in ("++", "--"):
                op = self.expect("OP").value
                expr = {"t": "update", "op": op, "prefix": False, "arg": expr}
            else:
                break
        return expr

    def parse_primary(self) -> dict[str, Any]:
        tok = self.peek()
        if tok.kind == "NUM":
            self.pos += 1
            return {"t": "lit", "v": tok.value}
        if tok.kind == "STR":
            self.pos += 1
            return {"t": "lit", "v": tok.value}
        if tok.kind == "TPL":
            self.pos += 1
            parts: list[dict[str, Any]] = []
            for kind, val in tok.value:
                if kind == "str":
                    parts.append({"t": "lit", "v": val})
                else:
                    parts.append(Parser(val).parse_expr())
            if not parts:
                return {"t": "lit", "v": ""}
            expr = parts[0]
            for p in parts[1:]:
                expr = {"t": "bin", "op": "+", "left": expr, "right": p}
            return expr
        if tok.kind == "KW":
            if tok.value == "true":
                self.pos += 1
                return {"t": "lit", "v": True}
            if tok.value == "false":
                self.pos += 1
                return {"t": "lit", "v": False}
            if tok.value == "null":
                self.pos += 1
                return {"t": "lit", "v": None}
            if tok.value == "undefined":
                self.pos += 1
                return {"t": "undef"}
            if tok.value == "function" or (tok.value == "async" and self.peek(1).kind == "KW" and self.peek(1).value == "function"):
                is_async = bool(self.match("KW", "async"))
                self.expect("KW", "function")
                name = self.expect("ID").value if self.peek().kind == "ID" else ""
                params = self.parse_params()
                body = self.parse_block()
                return {"t": "fn_expr", "name": name, "params": params, "body": body, "async": is_async}
        if tok.kind == "ID":
            self.pos += 1
            return {"t": "id", "name": tok.value}
        if tok.kind == "OP" and tok.value == "(":
            self.pos += 1
            expr = self.parse_expr()
            self.expect("OP", ")")
            return expr
        if tok.kind == "OP" and tok.value == "[":
            self.pos += 1
            items: list[dict[str, Any]] = []
            if not self.match("OP", "]"):
                while True:
                    if self.match("OP", "..."):
                        items.append({"t": "spread", "arg": self.parse_assign()})
                    else:
                        items.append(self.parse_assign())
                    if not self.match("OP", ","):
                        break
                    if self.peek().kind == "OP" and self.peek().value == "]":
                        break
                self.expect("OP", "]")
            return {"t": "arr", "items": items}
        if tok.kind == "OP" and tok.value == "{":
            self.pos += 1
            entries: list[tuple[Optional[str], dict[str, Any], bool]] = []
            if not self.match("OP", "}"):
                while True:
                    if self.match("OP", "..."):
                        entries.append((None, self.parse_assign(), True))
                    else:
                        k_tok = self.peek()
                        if k_tok.kind in ("ID", "KW"):
                            self.pos += 1
                            key = k_tok.value
                            if self.match("OP", ":"):
                                val = self.parse_assign()
                            else:
                                val = {"t": "id", "name": key}
                        elif k_tok.kind in ("STR", "NUM"):
                            self.pos += 1
                            key = str(k_tok.value)
                            self.expect("OP", ":")
                            val = self.parse_assign()
                        else:
                            raise SyntaxErrorPS(f"Invalid object key: {k_tok.value!r}", k_tok.line, k_tok.col)
                        entries.append((key, val, False))
                    if not self.match("OP", ","):
                        break
                    if self.peek().kind == "OP" and self.peek().value == "}":
                        break
                self.expect("OP", "}")
            return {"t": "obj", "entries": entries}

        raise SyntaxErrorPS(f"Unexpected token: {tok.kind}({tok.value!r})", tok.line, tok.col)


# ---------------------------------------------------------------------------
# Bytecode Compiler
# ---------------------------------------------------------------------------

class Compiler:
    def __init__(self) -> None:
        self.code: list[list[Any]] = []
        self.loops: list[tuple[list[int], list[int]]] = []  # (breaks, continues)

    def emit(self, op: str, arg: Any = None) -> int:
        idx = len(self.code)
        self.code.append([op, arg])
        return idx

    def patch(self, idx: int, target: Optional[int] = None) -> None:
        self.code[idx][1] = len(self.code) if target is None else target

    def compile_program(self, ast: dict[str, Any]) -> list[list[Any]]:
        body = ast["body"]
        for i, stmt in enumerate(body):
            is_last = i == len(body) - 1
            if is_last and stmt["t"] == "expr":
                self.compile_expr(stmt["expr"])
                self.emit("RETURN")
                return self.code
            self.compile_stmt(stmt)
        self.emit("UNDEF")
        self.emit("RETURN")
        return self.code

    def compile_stmt(self, stmt: dict[str, Any]) -> None:
        t = stmt["t"]
        if t == "empty":
            return
        if t == "block":
            for s in stmt["body"]:
                self.compile_stmt(s)
            return
        if t == "expr":
            self.compile_expr(stmt["expr"])
            self.emit("POP")
            return
        if t == "var":
            for d in stmt["decls"]:
                if d["init"] is not None:
                    self.compile_expr(d["init"])
                else:
                    self.emit("UNDEF")
                self.emit("DECL", d["name"])
            return
        if t == "fn_decl":
            sub = Compiler()
            fn_code = sub.compile_program({"body": stmt["body"]})
            self.emit("MAKE_FN", {
                "name": stmt["name"],
                "params": stmt["params"],
                "code": fn_code,
                "async": stmt.get("async", False),
            })
            self.emit("DECL", stmt["name"])
            return
        if t == "return":
            if stmt["value"] is None:
                self.emit("UNDEF")
            else:
                self.compile_expr(stmt["value"])
            self.emit("RETURN")
            return
        if t == "if":
            self.compile_expr(stmt["test"])
            j_false = self.emit("JUMP_IF_FALSE", 0)
            self.compile_stmt(stmt["cons"])
            if stmt["alt"] is not None:
                j_end = self.emit("JUMP", 0)
                self.patch(j_false)
                self.compile_stmt(stmt["alt"])
                self.patch(j_end)
            else:
                self.patch(j_false)
            return
        if t == "while":
            start = len(self.code)
            breaks: list[int] = []
            conts: list[int] = []
            self.loops.append((breaks, conts))
            self.compile_expr(stmt["test"])
            j_exit = self.emit("JUMP_IF_FALSE", 0)
            self.compile_stmt(stmt["body"])
            for c in conts:
                self.patch(c, start)
            self.emit("JUMP", start)
            self.patch(j_exit)
            for b in breaks:
                self.patch(b)
            self.loops.pop()
            return
        if t == "for":
            if stmt["init"] is not None:
                self.compile_stmt(stmt["init"])
            start = len(self.code)
            breaks = []
            conts = []
            self.loops.append((breaks, conts))
            j_exit = None
            if stmt["test"] is not None:
                self.compile_expr(stmt["test"])
                j_exit = self.emit("JUMP_IF_FALSE", 0)
            self.compile_stmt(stmt["body"])
            upd_pc = len(self.code)
            for c in conts:
                self.patch(c, upd_pc)
            if stmt["update"] is not None:
                self.compile_expr(stmt["update"])
                self.emit("POP")
            self.emit("JUMP", start)
            if j_exit is not None:
                self.patch(j_exit)
            for b in breaks:
                self.patch(b)
            self.loops.pop()
            return
        if t in ("for_of", "for_in"):
            self.compile_expr(stmt["iter"])
            if t == "for_in":
                self.emit("KEYS")
            self.emit("ITER_NEW")
            start = len(self.code)
            breaks = []
            conts = []
            self.loops.append((breaks, conts))
            j_done = self.emit("ITER_NEXT", 0)
            self.emit("DECL", stmt["name"])
            self.compile_stmt(stmt["body"])
            for c in conts:
                self.patch(c, start)
            self.emit("JUMP", start)
            self.patch(j_done)
            self.emit("POP")  # pop iterator
            for b in breaks:
                self.patch(b)
            self.loops.pop()
            return
        if t == "break":
            if not self.loops:
                raise SyntaxErrorPS("break outside loop")
            self.loops[-1][0].append(self.emit("JUMP", 0))
            return
        if t == "continue":
            if not self.loops:
                raise SyntaxErrorPS("continue outside loop")
            self.loops[-1][1].append(self.emit("JUMP", 0))
            return
        if t == "throw":
            self.compile_expr(stmt["value"])
            self.emit("THROW")
            return
        if t == "try":
            setup = self.emit("SETUP_TRY", 0)
            for s in stmt["body"]:
                self.compile_stmt(s)
            self.emit("POP_TRY")
            j_end = self.emit("JUMP", 0)
            self.patch(setup)
            if stmt["catch_body"] is not None:
                if stmt["catch_param"]:
                    self.emit("DECL", stmt["catch_param"])
                else:
                    self.emit("POP")
                for s in stmt["catch_body"]:
                    self.compile_stmt(s)
            else:
                self.emit("POP")
            self.patch(j_end)
            if stmt["finally_body"] is not None:
                for s in stmt["finally_body"]:
                    self.compile_stmt(s)
            return

    def compile_expr(self, expr: dict[str, Any]) -> None:
        t = expr["t"]
        if t == "lit":
            self.emit("CONST", expr["v"])
            return
        if t == "undef":
            self.emit("UNDEF")
            return
        if t == "id":
            self.emit("LOAD", expr["name"])
            return
        if t == "await":
            self.compile_expr(expr["arg"])
            self.emit("AWAIT")
            return
        if t == "arr":
            self.emit("BUILD_ARR", 0)
            for item in expr["items"]:
                if item["t"] == "spread":
                    self.compile_expr(item["arg"])
                    self.emit("SPREAD_ARR")
                else:
                    self.compile_expr(item)
                    self.emit("BUILD_ARR", -1)  # append to top array
            return
        if t == "obj":
            self.emit("BUILD_OBJ", 0)
            for key, val, is_spread in expr["entries"]:
                if is_spread:
                    self.compile_expr(val)
                    self.emit("SPREAD_OBJ")
                else:
                    self.emit("CONST", key)
                    self.compile_expr(val)
                    self.emit("BUILD_OBJ", -1)  # set key/val on top obj
            return
        if t == "prop":
            self.compile_expr(expr["obj"])
            self.emit("GET_PROP", [expr["prop"], expr.get("opt", False)])
            return
        if t == "idx":
            self.compile_expr(expr["obj"])
            self.compile_expr(expr["idx"])
            self.emit("GET_IDX", expr.get("opt", False))
            return
        if t == "fn_expr":
            sub = Compiler()
            fn_code = sub.compile_program({"body": expr["body"]})
            self.emit("MAKE_FN", {
                "name": expr.get("name", ""),
                "params": expr["params"],
                "code": fn_code,
                "async": expr.get("async", False),
            })
            return
        if t == "unary":
            op = expr["op"]
            if op == "void":
                self.compile_expr(expr["arg"])
                self.emit("POP")
                self.emit("UNDEF")
                return
            self.compile_expr(expr["arg"])
            op_map = {"!": "NOT", "-": "NEG", "+": "POS", "typeof": "TYPEOF"}
            self.emit(op_map[op])
            return
        if t == "bin":
            op = expr["op"]
            if op == "&&":
                self.compile_expr(expr["left"])
                self.emit("DUP")
                j = self.emit("JUMP_IF_FALSE", 0)
                self.emit("POP")
                self.compile_expr(expr["right"])
                self.patch(j)
                return
            if op == "||":
                self.compile_expr(expr["left"])
                self.emit("DUP")
                j = self.emit("JUMP_IF_TRUE", 0)
                self.emit("POP")
                self.compile_expr(expr["right"])
                self.patch(j)
                return
            if op == "??":
                self.compile_expr(expr["left"])
                self.emit("DUP")
                j = self.emit("JUMP_IF_NULLISH", 0)
                j_end = self.emit("JUMP", 0)
                self.patch(j)
                self.emit("POP")
                self.compile_expr(expr["right"])
                self.patch(j_end)
                return
            self.compile_expr(expr["left"])
            self.compile_expr(expr["right"])
            op_map = {
                "+": "ADD", "-": "SUB", "*": "MUL", "/": "DIV", "%": "MOD", "**": "POW",
                "==": "EQ", "!=": "NEQ", "===": "STRICT_EQ", "!==": "STRICT_NEQ",
                "<": "LT", "<=": "LTE", ">": "GT", ">=": "GTE", "in": "IN",
            }
            self.emit(op_map[op])
            return
        if t == "ternary":
            self.compile_expr(expr["test"])
            j_false = self.emit("JUMP_IF_FALSE", 0)
            self.compile_expr(expr["cons"])
            j_end = self.emit("JUMP", 0)
            self.patch(j_false)
            self.compile_expr(expr["alt"])
            self.patch(j_end)
            return
        if t == "assign":
            target = expr["target"]
            op = expr["op"]
            if target["t"] == "id":
                if op == "=":
                    self.compile_expr(expr["value"])
                else:
                    self.emit("LOAD", target["name"])
                    self.compile_expr(expr["value"])
                    self.emit({"": "", "+=": "ADD", "-=": "SUB", "*=": "MUL", "/=": "DIV", "%=": "MOD"}[op])
                self.emit("DUP")
                self.emit("STORE", target["name"])
                return
            if target["t"] == "prop":
                self.compile_expr(target["obj"])
                if op == "=":
                    self.compile_expr(expr["value"])
                else:
                    self.emit("DUP")
                    self.emit("GET_PROP", [target["prop"], False])
                    self.compile_expr(expr["value"])
                    self.emit({"+=": "ADD", "-=": "SUB", "*=": "MUL", "/=": "DIV", "%=": "MOD"}[op])
                self.emit("SET_PROP", target["prop"])
                return
            if target["t"] == "idx":
                self.compile_expr(target["obj"])
                self.compile_expr(target["idx"])
                if op == "=":
                    self.compile_expr(expr["value"])
                else:
                    self.compile_expr(target["obj"])
                    self.compile_expr(target["idx"])
                    self.emit("GET_IDX", False)
                    self.compile_expr(expr["value"])
                    self.emit({"+=": "ADD", "-=": "SUB", "*=": "MUL", "/=": "DIV", "%=": "MOD"}[op])
                self.emit("SET_IDX")
                return
            raise SyntaxErrorPS(f"Invalid assignment target: {target['t']}")
        if t == "update":
            target = expr["arg"]
            bin_op = "ADD" if expr["op"] == "++" else "SUB"
            if target["t"] != "id":
                raise SyntaxErrorPS("Only identifier update supported")
            self.emit("LOAD", target["name"])
            if not expr["prefix"]:
                self.emit("DUP")
            self.emit("CONST", 1)
            self.emit(bin_op)
            if expr["prefix"]:
                self.emit("DUP")
            self.emit("STORE", target["name"])
            return
        if t == "call":
            callee = expr["callee"]
            argc = len(expr["args"])
            if callee["t"] == "prop":
                self.compile_expr(callee["obj"])
                for a in expr["args"]:
                    self.compile_expr(a["arg"] if a["t"] == "spread" else a)
                self.emit("CALL_METHOD", [callee["prop"], argc, callee.get("opt", False)])
            else:
                self.compile_expr(callee)
                for a in expr["args"]:
                    self.compile_expr(a["arg"] if a["t"] == "spread" else a)
                self.emit("CALL", argc)
            return
        if t == "new":
            self.compile_expr(expr["callee"])
            for a in expr["args"]:
                self.compile_expr(a)
            self.emit("NEW", len(expr["args"]))
            return
        raise SyntaxErrorPS(f"Unsupported expression node: {t}")


def compile_source(source: str) -> list[list[Any]]:
    tokens = tokenize(source)
    ast = Parser(tokens).parse_program()
    return Compiler().compile_program(ast)


# ---------------------------------------------------------------------------
# Snapshot Encoding & Validation
# ---------------------------------------------------------------------------

_LOG_LEVELS = frozenset({"log", "warn", "error", "debug", "info"})
_BUILTIN_NAMESPACES = frozenset({"console", "Math", "JSON", "Object", "Array", "String", "Number"})
_NO_ARG_OPS = frozenset({
    "UNDEF", "POP", "DUP", "SWAP", "SET_IDX", "SPREAD_ARR", "SPREAD_OBJ",
    "ADD", "SUB", "MUL", "DIV", "MOD", "POW", "EQ", "NEQ", "STRICT_EQ", "STRICT_NEQ",
    "LT", "LTE", "GT", "GTE", "NEG", "POS", "NOT", "TYPEOF", "IN", "RETURN", "THROW",
    "POP_TRY", "AWAIT", "ITER_NEW", "KEYS",
})
_STATE_KEYS = frozenset({
    "code", "stack", "frames", "envs", "next_env_id", "logs", "metadata",
    "steps", "iterators", "next_iter_id",
})
_TRUNCATION_MARKER = "... [truncated]"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _canonical_id_keys(mapping: dict[str, Any], *, allow_zero: bool, max_count: int, label: str) -> None:
    if len(mapping) > max_count:
        raise SnapshotError(f"Snapshot {label} count exceeds maximum ({max_count})")
    start = 0 if allow_zero else 1
    ids: list[int] = []
    for key in mapping:
        if not isinstance(key, str) or not key.isdigit() or str(int(key)) != key:
            raise SnapshotError(f"Snapshot {label} contains an invalid identifier")
        ids.append(int(key))
    if sorted(ids) != list(range(start, start + len(mapping))):
        raise SnapshotError(f"Snapshot {label} identifiers are not contiguous")


def _json_loads_strict(raw: str) -> Any:
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant not allowed: {token}")

    def _finite_float(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("Non-finite JSON number not allowed")
        return value

    return json.loads(raw, parse_constant=_reject_constant, parse_float=_finite_float)


class _StateValidator:
    """Validate untrusted snapshot state before it reaches ProgramRun."""

    def __init__(self, limits: "Limits", allowed_hosts: Optional[set[str]] = None) -> None:
        self.limits = limits
        self.allowed_hosts = allowed_hosts
        self.nodes = 0
        self.env_ids: set[str] = set()

    def _fail(self, message: str) -> Any:
        raise SnapshotError(message)

    def _tick(self) -> None:
        self.nodes += 1
        if self.nodes > self.limits.max_value_nodes:
            self._fail(f"Snapshot exceeds maximum value nodes ({self.limits.max_value_nodes})")

    def validate_instructions(self, code: Any, depth: int, label: str = "code") -> None:
        lim = self.limits
        if not isinstance(code, (list, tuple)):
            self._fail(f"Snapshot {label} must be a list of instructions")
        if len(code) > lim.max_instructions:
            self._fail(f"Snapshot {label} exceeds max_instructions ({lim.max_instructions})")
        if depth > lim.max_value_depth:
            self._fail("Snapshot code nesting exceeds maximum depth")
        for idx, instr in enumerate(code):
            self._tick()
            if not isinstance(instr, (list, tuple)) or len(instr) != 2:
                self._fail(f"Snapshot {label}[{idx}] must be [op, arg]")
            op, arg = instr
            if not isinstance(op, str) or op not in OPCODES:
                self._fail(f"Unknown opcode in snapshot: {op!r}")
            self.validate_op_arg(op, arg, len(code), depth + 1, f"{label}[{idx}]")

    def validate_op_arg(self, op: str, arg: Any, code_len: int, depth: int, label: str) -> None:
        lim = self.limits
        if op in _NO_ARG_OPS:
            if arg is not None:
                self._fail(f"Snapshot {label} opcode {op} expects no argument")
            return
        if op == "CONST":
            self.validate_value(arg, depth)
            return
        if op in {"LOAD", "DECL", "STORE", "SET_PROP"}:
            if not isinstance(arg, str) or not arg or len(arg) > lim.max_string_chars:
                self._fail(f"Snapshot {label} opcode {op} requires a bounded identifier")
            return
        if op == "GET_PROP":
            if not isinstance(arg, (list, tuple)) or len(arg) != 2:
                self._fail(f"Snapshot {label} GET_PROP argument must be [prop, opt]")
            prop, opt = arg
            if not isinstance(prop, str) or len(prop) > lim.max_string_chars or not isinstance(opt, bool):
                self._fail(f"Snapshot {label} GET_PROP argument is invalid")
            return
        if op == "GET_IDX":
            if not isinstance(arg, bool):
                self._fail(f"Snapshot {label} GET_IDX argument must be a boolean")
            return
        if op in {"BUILD_ARR", "BUILD_OBJ"}:
            if not _is_int(arg) or arg not in (0, -1):
                self._fail(f"Snapshot {label} {op} argument must be 0 or -1")
            return
        if op in {"CALL", "NEW"}:
            if not _is_int(arg) or not (0 <= arg <= lim.max_collection_items):
                self._fail(f"Snapshot {label} {op} argument count is out of range")
            return
        if op == "CALL_METHOD":
            if not isinstance(arg, (list, tuple)) or len(arg) != 3:
                self._fail(f"Snapshot {label} CALL_METHOD argument must be [method, argc, opt]")
            method, argc, opt = arg
            if (not isinstance(method, str) or len(method) > lim.max_string_chars
                    or not _is_int(argc) or not (0 <= argc <= lim.max_collection_items)
                    or not isinstance(opt, bool)):
                self._fail(f"Snapshot {label} CALL_METHOD argument is invalid")
            return
        if op in {"JUMP", "JUMP_IF_FALSE", "JUMP_IF_TRUE", "JUMP_IF_NULLISH", "SETUP_TRY", "ITER_NEXT"}:
            if not _is_int(arg) or not (0 <= arg <= code_len):
                self._fail(f"Snapshot {label} {op} jump target is out of range")
            return
        if op == "MAKE_FN":
            if not isinstance(arg, dict) or set(arg.keys()) != {"name", "params", "code", "async"}:
                self._fail(f"Snapshot {label} MAKE_FN argument shape is invalid")
            name, params, fn_code, is_async = arg["name"], arg["params"], arg["code"], arg["async"]
            if not isinstance(name, str) or len(name) > lim.max_string_chars or not isinstance(is_async, bool):
                self._fail(f"Snapshot {label} MAKE_FN metadata is invalid")
            if not isinstance(params, (list, tuple)) or len(params) > lim.max_collection_items:
                self._fail(f"Snapshot {label} MAKE_FN params are invalid")
            for param in params:
                if not isinstance(param, (list, tuple)) or len(param) != 2:
                    self._fail(f"Snapshot {label} MAKE_FN parameter is invalid")
                pname, default = param
                if not isinstance(pname, str) or not pname or len(pname) > lim.max_string_chars:
                    self._fail(f"Snapshot {label} MAKE_FN parameter name is invalid")
                if default is not None:
                    self.validate_value(default, depth + 1)
            self.validate_instructions(fn_code, depth, f"{label}.MAKE_FN.code")
            return
        self._fail(f"Unsupported opcode argument in snapshot: {op}")

    def _validate_fn_ref(self, fn: Any, depth: int) -> None:
        lim = self.limits
        if not isinstance(fn, dict) or set(fn.keys()) != {"name", "params", "code", "async", "env"}:
            self._fail("Snapshot function reference has an invalid shape")
        name, params, fn_code, is_async, env = (
            fn["name"], fn["params"], fn["code"], fn["async"], fn["env"]
        )
        if (not isinstance(name, str) or len(name) > lim.max_string_chars
                or not isinstance(is_async, bool)
                or not isinstance(env, str) or env not in self.env_ids):
            self._fail("Snapshot function reference metadata is invalid")
        if not isinstance(params, (list, tuple)) or len(params) > lim.max_collection_items:
            self._fail("Snapshot function reference params are invalid")
        for param in params:
            if not isinstance(param, (list, tuple)) or len(param) != 2:
                self._fail("Snapshot function reference parameter is invalid")
            pname, default = param
            if not isinstance(pname, str) or not pname or len(pname) > lim.max_string_chars:
                self._fail("Snapshot function reference parameter name is invalid")
            if default is not None:
                self.validate_value(default, depth + 1)
        self.validate_instructions(fn_code, depth, "function code")

    def validate_value(self, value: Any, depth: int = 0, *, vm_shapes: bool = True) -> None:
        lim = self.limits
        if depth > lim.max_value_depth:
            self._fail("Snapshot value tree exceeds maximum depth")
        self._tick()
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, int):
            if value.bit_length() > _MAX_NUMBER_BITS:
                self._fail("Snapshot number exceeds maximum integer size")
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                self._fail("Snapshot contains a non-finite number")
            return
        if isinstance(value, str):
            if len(value) > lim.max_string_chars:
                self._fail(f"Snapshot string exceeds max_string_chars ({lim.max_string_chars})")
            return
        if isinstance(value, list):
            if len(value) > lim.max_collection_items:
                self._fail(f"Snapshot collection exceeds max_collection_items ({lim.max_collection_items})")
            for item in value:
                self.validate_value(item, depth + 1, vm_shapes=vm_shapes)
            return
        if isinstance(value, dict):
            if len(value) > lim.max_collection_items:
                self._fail(f"Snapshot object exceeds max_collection_items ({lim.max_collection_items})")
            for key in value:
                if not isinstance(key, str):
                    self._fail("Snapshot object keys must be strings")
                if len(key) > lim.max_string_chars:
                    self._fail("Snapshot object key exceeds max_string_chars")
                self._tick()
            if vm_shapes:
                if "__ps_undef__" in value:
                    if value != {"__ps_undef__": True}:
                        self._fail("Malformed undefined marker in snapshot")
                    return
                if "__ps_host__" in value:
                    if set(value.keys()) != {"__ps_host__"}:
                        self._fail("Malformed host reference in snapshot")
                    hname = value["__ps_host__"]
                    if not isinstance(hname, str) or not hname or len(hname) > lim.max_string_chars:
                        self._fail("Malformed host reference in snapshot")
                    if self.allowed_hosts is not None and hname not in self.allowed_hosts:
                        self._fail(f"Snapshot references unknown host function: {hname!r}")
                    return
                if "__ps_builtin__" in value:
                    if (set(value.keys()) != {"__ps_builtin__"}
                            or value["__ps_builtin__"] not in _BUILTIN_NAMESPACES):
                        self._fail("Malformed builtin reference in snapshot")
                    return
                if "__ps_fn__" in value:
                    if set(value.keys()) != {"__ps_fn__"}:
                        self._fail("Malformed function reference in snapshot")
                    self._validate_fn_ref(value["__ps_fn__"], depth + 1)
                    return
            for item in value.values():
                self.validate_value(item, depth + 1, vm_shapes=vm_shapes)
            return
        self._fail(f"Snapshot contains unsupported value type: {type(value).__name__}")

    def validate(self, state: Any) -> dict[str, Any]:
        lim = self.limits
        if not isinstance(state, dict):
            self._fail("Snapshot state must be an object")
        if set(state.keys()) != _STATE_KEYS:
            missing = sorted(_STATE_KEYS - set(state.keys()))
            extra = sorted(set(state.keys()) - _STATE_KEYS)
            self._fail(f"Snapshot state keys are invalid (missing={missing}, extra={extra})")

        code = state["code"]
        stack = state["stack"]
        frames = state["frames"]
        envs = state["envs"]
        logs = state["logs"]
        metadata = state["metadata"]
        steps = state["steps"]
        iterators = state["iterators"]

        if not isinstance(stack, list) or len(stack) > lim.max_collection_items:
            self._fail("Snapshot stack must be a bounded list")
        stack_len = len(stack)

        if not isinstance(envs, dict) or not envs or len(envs) > lim.max_envs:
            self._fail("Snapshot envs must be a bounded non-empty object")
        _canonical_id_keys(envs, allow_zero=True, max_count=lim.max_envs, label="envs")
        if "0" not in envs:
            self._fail("Snapshot envs is missing root environment '0'")
        self.env_ids = set(envs.keys())
        for eid, env in envs.items():
            if not isinstance(env, dict) or set(env.keys()) != {"parent", "vars"}:
                self._fail("Snapshot environment has an invalid shape")
            parent, variables = env["parent"], env["vars"]
            if eid == "0":
                if parent is not None:
                    self._fail("Snapshot root environment must not have a parent")
            elif not isinstance(parent, str) or parent not in envs:
                self._fail(f"Snapshot environment {eid!r} has a missing parent")
            if not isinstance(variables, dict) or len(variables) > lim.max_collection_items:
                self._fail("Snapshot environment variables must be a bounded object")
        for eid in envs:
            seen: set[str] = set()
            cur: Optional[str] = eid
            while cur is not None:
                if cur in seen:
                    self._fail("Snapshot environment parent cycle detected")
                seen.add(cur)
                cur = envs[cur]["parent"]
        next_env_id = state["next_env_id"]
        if not _is_int(next_env_id) or next_env_id != len(envs):
            self._fail("Snapshot next_env_id is out of range")

        self.validate_instructions(code, 0)
        if not isinstance(frames, (list, tuple)) or not (1 <= len(frames) <= lim.max_frames):
            self._fail("Snapshot frames must be a bounded non-empty list")
        for idx, frame in enumerate(frames):
            if not isinstance(frame, dict) or set(frame.keys()) != {"code", "pc", "env", "handlers", "base_stack"}:
                self._fail(f"Snapshot frame[{idx}] has an invalid shape")
            fcode, pc, env_id, handlers, base_stack = (
                frame["code"], frame["pc"], frame["env"], frame["handlers"], frame["base_stack"]
            )
            self.validate_instructions(fcode, 1, f"frame[{idx}].code")
            if not _is_int(pc) or not (0 <= pc <= len(fcode)):
                self._fail(f"Snapshot frame[{idx}].pc is out of range")
            if not isinstance(env_id, str) or env_id not in envs:
                self._fail(f"Snapshot frame[{idx}].env references a missing environment")
            if not isinstance(handlers, list) or len(handlers) > lim.max_collection_items:
                self._fail(f"Snapshot frame[{idx}].handlers must be a bounded list")
            for hidx, handler in enumerate(handlers):
                if not isinstance(handler, dict) or set(handler.keys()) != {"catch_pc", "stack_len"}:
                    self._fail(f"Snapshot frame[{idx}].handlers[{hidx}] has an invalid shape")
                catch_pc, stack_idx = handler["catch_pc"], handler["stack_len"]
                if not _is_int(catch_pc) or not (0 <= catch_pc <= len(fcode)):
                    self._fail(f"Snapshot frame[{idx}].handlers[{hidx}].catch_pc is out of range")
                if not _is_int(stack_idx) or not (0 <= stack_idx <= stack_len):
                    self._fail(f"Snapshot frame[{idx}].handlers[{hidx}].stack_len is out of range")
            if not _is_int(base_stack) or not (0 <= base_stack <= stack_len):
                self._fail(f"Snapshot frame[{idx}].base_stack is out of range")
            if idx == 0 and base_stack != 0:
                self._fail("Snapshot root frame must have base_stack 0")
        if frames[0]["code"] != code:
            self._fail("Snapshot top-level code does not match frame[0].code")

        for env in envs.values():
            for name, value in env["vars"].items():
                if not isinstance(name, str) or not name or len(name) > lim.max_string_chars:
                    self._fail("Snapshot variable name is invalid")
                self.validate_value(value)
        for value in stack:
            self.validate_value(value)

        if not isinstance(logs, list) or len(logs) > lim.max_log_entries:
            self._fail("Snapshot logs exceed max_log_entries")
        total_log_bytes = 0
        for entry in logs:
            if not isinstance(entry, dict) or set(entry.keys()) != {"level", "message"}:
                self._fail("Snapshot log entry has an invalid shape")
            level, message = entry["level"], entry["message"]
            if not isinstance(level, str) or level not in _LOG_LEVELS:
                self._fail("Snapshot log level is invalid")
            if not isinstance(message, str):
                self._fail("Snapshot log message must be a string")
            if len(message.encode("utf-8")) > lim.max_log_message_bytes:
                self._fail("Snapshot log message exceeds max_log_message_bytes")
            total_log_bytes += _log_entry_bytes(entry)
            if total_log_bytes > lim.max_log_bytes:
                self._fail("Snapshot logs exceed max_log_bytes")
        if metadata is not None:
            if not isinstance(metadata, dict):
                self._fail("Snapshot metadata must be an object or null")
            self.validate_value(metadata, vm_shapes=False)
            try:
                metadata_bytes = len(json.dumps(
                    metadata, separators=(",", ":"), ensure_ascii=False, allow_nan=False
                ).encode("utf-8"))
            except Exception as exc:
                self._fail(f"Snapshot metadata is not JSON-serializable: {exc}")
            if metadata_bytes > lim.max_metadata_bytes:
                self._fail(f"Snapshot metadata exceeds max_metadata_bytes ({lim.max_metadata_bytes})")

        if not _is_int(steps) or not (0 <= steps <= lim.max_steps):
            self._fail("Snapshot steps is out of range")

        if not isinstance(iterators, dict) or len(iterators) > lim.max_iterators:
            self._fail("Snapshot iterators must be a bounded object")
        _canonical_id_keys(iterators, allow_zero=False, max_count=lim.max_iterators, label="iterators")
        for iid, iterator in iterators.items():
            if not isinstance(iterator, dict) or set(iterator.keys()) != {"items", "idx"}:
                self._fail("Snapshot iterator has an invalid shape")
            items, index = iterator["items"], iterator["idx"]
            if not isinstance(items, list) or len(items) > lim.max_collection_items:
                self._fail("Snapshot iterator items must be a bounded list")
            if not _is_int(index) or not (0 <= index <= len(items)):
                self._fail(f"Snapshot iterator {iid!r} index is out of range")
            for item in items:
                self.validate_value(item)
        next_iter_id = state["next_iter_id"]
        if not _is_int(next_iter_id) or next_iter_id != len(iterators) + 1:
            self._fail("Snapshot next_iter_id is out of range")
        return state


def _validate_state(
    state: Any,
    *,
    limits: Optional["Limits"] = None,
    allowed_hosts: Optional[set[str]] = None,
) -> dict[str, Any]:
    return _StateValidator(limits or Limits(), allowed_hosts).validate(state)


def to_bytes(state: dict[str, Any], max_snapshot_bytes: Optional[int] = None) -> bytes:
    """Serialize a suspended VM state into build-pinned compressed bytes."""
    if max_snapshot_bytes is None:
        max_snapshot_bytes = MAX_SNAPSHOT_COMPRESSED_BYTES
    if not _is_int(max_snapshot_bytes) or max_snapshot_bytes <= 0:
        raise SnapshotError("max_snapshot_bytes must be a positive integer")
    envelope = {
        "format": SNAPSHOT_FORMAT,
        "build": BUILD_HASH,
        "state": state,
    }
    try:
        raw = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SnapshotError(f"Snapshot state is not JSON-serializable: {exc}") from exc
    if len(raw) > MAX_SNAPSHOT_DECOMPRESSED_BYTES:
        raise SnapshotError(
            f"Snapshot exceeds maximum decompressed size ({MAX_SNAPSHOT_DECOMPRESSED_BYTES} bytes)"
        )
    compressed = zlib.compress(raw, level=6)
    if len(compressed) > max_snapshot_bytes:
        raise SnapshotError(
            f"Snapshot exceeds max_snapshot_bytes ({max_snapshot_bytes} bytes, got {len(compressed)})"
        )
    return compressed


def from_bytes(
    data: bytes,
    *,
    limits: Optional["Limits"] = None,
    allowed_hosts: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Deserialize and validate a PsychoScript snapshot."""
    lim = limits or Limits()
    if not isinstance(data, (bytes, bytearray)):
        raise SnapshotError("Snapshot data must be bytes")
    data = bytes(data)
    if not data:
        raise SnapshotError("Snapshot data is empty")
    if len(data) > lim.max_snapshot_bytes:
        raise SnapshotError(
            f"Compressed snapshot exceeds max_snapshot_bytes ({lim.max_snapshot_bytes} bytes)"
        )
    try:
        decompressor = zlib.decompressobj()
        raw_bytes = decompressor.decompress(data, lim.max_snapshot_raw_bytes + 1)
        if len(raw_bytes) > lim.max_snapshot_raw_bytes or decompressor.unconsumed_tail:
            raise SnapshotError(
                f"Decompressed snapshot exceeds maximum size ({lim.max_snapshot_raw_bytes} bytes)"
            )
        remaining = lim.max_snapshot_raw_bytes + 1 - len(raw_bytes)
        raw_bytes += decompressor.flush(remaining)
        if len(raw_bytes) > lim.max_snapshot_raw_bytes:
            raise SnapshotError(
                f"Decompressed snapshot exceeds maximum size ({lim.max_snapshot_raw_bytes} bytes)"
            )
        if not decompressor.eof:
            raise SnapshotError("Truncated zlib snapshot stream")
        if decompressor.unused_data:
            raise SnapshotError("Trailing data after zlib snapshot stream")
    except SnapshotError:
        raise
    except zlib.error as exc:
        raise SnapshotError(f"Malformed compressed snapshot: {exc}") from exc
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SnapshotError(f"Snapshot is not valid UTF-8: {exc}") from exc
    try:
        envelope = _json_loads_strict(raw)
    except Exception as exc:
        raise SnapshotError(f"Malformed snapshot JSON: {exc}") from exc
    if not isinstance(envelope, dict):
        raise SnapshotError("Snapshot envelope must be an object")
    if set(envelope.keys()) != {"format", "build", "state"}:
        raise SnapshotError("Snapshot envelope keys must be exactly format, build, state")
    if envelope.get("format") != SNAPSHOT_FORMAT:
        raise SnapshotError(f"Unsupported snapshot format: {envelope.get('format')!r}")
    if envelope.get("build") != BUILD_HASH:
        raise SnapshotError(
            f"Snapshot build mismatch: expected {BUILD_HASH}, got {envelope.get('build')!r}"
        )
    return _validate_state(envelope.get("state"), limits=lim, allowed_hosts=allowed_hosts)


# ---------------------------------------------------------------------------
# Truthiness & Value Helpers
# ---------------------------------------------------------------------------

def _is_truthy(v: Any) -> bool:
    if v is None or _IS_UNDEF(v) or v is False:
        return False
    if isinstance(v, (int, float)):
        return v != 0 and not (isinstance(v, float) and math.isnan(v))
    if isinstance(v, str):
        return len(v) > 0
    return True


def _js_str(v: Any) -> str:
    if _IS_UNDEF(v):
        return "undefined"
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, (dict, list)):
        try:
            return json.dumps(v)
        except Exception:
            return str(v)
    return str(v)


def _js_num(v: Any) -> float | int:
    if v is None or v is False:
        return 0
    if v is True:
        return 1
    if _IS_UNDEF(v):
        return float("nan")
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return 0
        try:
            return int(s)
        except ValueError:
            try:
                return float(s)
            except ValueError:
                return float("nan")
    return float("nan")


def _js_typeof(v: Any) -> str:
    if _IS_UNDEF(v):
        return "undefined"
    if v is None:
        return "object"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, dict) and ("__ps_fn__" in v or "__ps_host__" in v):
        return "function"
    return "object"


# ---------------------------------------------------------------------------
# Resumable Stack VM
# ---------------------------------------------------------------------------

@dataclass
class Limits:
    timeout_ms: int = 30_000
    max_output_bytes: int = 128_000
    max_steps: int = 500_000
    max_frames: int = 64
    max_envs: int = 1_024
    max_host_calls: int = 100
    max_source_bytes: int = 64_000
    max_log_entries: int = 200
    max_log_bytes: int = 16_000
    max_log_message_bytes: int = 2_000
    max_snapshot_bytes: int = MAX_SNAPSHOT_COMPRESSED_BYTES
    max_snapshot_raw_bytes: int = MAX_SNAPSHOT_DECOMPRESSED_BYTES
    max_string_chars: int = 32_000
    max_collection_items: int = 10_000
    max_instructions: int = 100_000
    max_iterators: int = 4_096
    max_value_depth: int = 32
    max_value_nodes: int = 100_000
    max_metadata_bytes: int = 4_096


def _log_entry_bytes(entry: dict[str, Any]) -> int:
    return len(json.dumps(entry, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _json_byte_len(obj: Any) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8"))


def _truncate_utf8(text: str, max_bytes: int, marker: str = _TRUNCATION_MARKER) -> str:
    if max_bytes <= 0:
        return ""
    data = text.encode("utf-8")
    if len(data) <= max_bytes:
        return text
    marker_bytes = marker.encode("utf-8")
    if len(marker_bytes) >= max_bytes:
        return marker_bytes[:max_bytes].decode("utf-8", "ignore")
    return data[: max_bytes - len(marker_bytes)].decode("utf-8", "ignore") + marker


def _bounded_string(value: str, limits: Limits, what: str = "String result") -> str:
    if len(value) > limits.max_string_chars:
        raise PsychoScriptError(f"{what} exceeds max_string_chars ({limits.max_string_chars})", "RangeError")
    return value


def _check_number_result(value: Any, what: str = "Numeric result") -> Any:
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > _MAX_NUMBER_BITS:
        raise PsychoScriptError(f"{what} exceeds maximum integer size", "RangeError")
    return value


def _coerce_js_int(value: Any) -> int:
    num = _js_num(value)
    if isinstance(num, bool):
        return int(num)
    if isinstance(num, int):
        return num
    if isinstance(num, float):
        if not math.isfinite(num):
            raise PsychoScriptError("Integer argument is not finite", "RangeError")
        return int(num)
    return 0


def _safe_pow(a: Any, b: Any) -> Any:
    base = _js_num(a)
    exp = _js_num(b)
    if isinstance(base, int) and isinstance(exp, int):
        if exp >= 0:
            if abs(base) > 1 and exp > 0 and base.bit_length() * exp > _MAX_NUMBER_BITS:
                raise PsychoScriptError("Exponentiation result exceeds maximum integer size", "RangeError")
            result = base ** exp
            return _check_number_result(result, "Exponentiation result")
        try:
            result = float(base) ** float(exp)
        except (OverflowError, ZeroDivisionError, ValueError) as exc:
            raise PsychoScriptError("Exponentiation result is not representable", "RangeError") from exc
    else:
        try:
            result = float(base) ** float(exp)
        except (OverflowError, ZeroDivisionError, ValueError) as exc:
            raise PsychoScriptError("Exponentiation result is not representable", "RangeError") from exc
    if isinstance(result, complex):
        raise PsychoScriptError("Exponentiation result is not a real number", "RangeError")
    return result


def _sanitize_output_value(
    value: Any,
    limits: Limits,
    depth: int = 0,
    budget: Optional[list[int]] = None,
) -> Any:
    if budget is None:
        budget = [0]
    depth += 1
    budget[0] += 1
    if depth > max(64, limits.max_value_depth):
        raise PsychoScriptError("Output value exceeds maximum nesting depth", "RangeError")
    if budget[0] > max(limits.max_value_nodes, limits.max_collection_items * 4):
        raise PsychoScriptError("Output value exceeds maximum size", "RangeError")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_sanitize_output_value(item, limits, depth, budget) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _sanitize_output_value(item, limits, depth, budget)
            for key, item in value.items()
        }
    return str(value)


def _bound_metadata(metadata: Any, limits: Limits) -> Any:
    if metadata is None:
        return None
    try:
        sanitized = _sanitize_output_value(metadata, limits)
        raw = json.dumps(
            sanitized, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    except Exception:
        return {"truncated": True, "reason": "metadata is not JSON-serializable"}
    if len(raw) <= limits.max_metadata_bytes:
        return sanitized
    return {"truncated": True, "original_bytes": len(raw)}


def _fit_logs_for_budget(logs: list[dict[str, Any]], budget_bytes: int) -> list[dict[str, Any]]:
    if not logs or budget_bytes <= 2:
        return []
    selected: list[dict[str, Any]] = []
    used = 2
    for entry in logs:
        size = _log_entry_bytes(entry)
        extra = size + (1 if selected else 0)
        if used + extra <= budget_bytes:
            selected.append(entry)
            used += extra
        else:
            break
    if len(selected) < len(logs):
        marker = {"level": "warn", "message": "[logs truncated]"}
        marker_size = _log_entry_bytes(marker)
        while selected and used + marker_size + (1 if selected else 0) > budget_bytes:
            removed = selected.pop()
            used -= _log_entry_bytes(removed) + (1 if selected else 0)
        if used + marker_size + (1 if selected else 0) <= budget_bytes:
            selected.append(marker)
    return selected


def _error_result(
    kind: str,
    message: str,
    logs: Any,
    metadata: Any,
    limits: Limits,
) -> dict[str, Any]:
    limit = limits.max_output_bytes
    result: dict[str, Any] = {
        "ok": False,
        "error": {"kind": kind, "message": message},
        "logs": [],
        "metadata": metadata,
    }
    try:
        while result["metadata"] is not None and _json_byte_len(result) > limit:
            result["metadata"] = None
        if _json_byte_len(result) > limit:
            result["error"]["message"] = "Output exceeds max_output_bytes"
        if _json_byte_len(result) > limit:
            result["error"]["message"] = "output too large"
        base_len = _json_byte_len(result)
    except Exception:
        return {
            "ok": False,
            "error": {"kind": "RangeError", "message": "output too large"},
            "logs": [],
            "metadata": None,
        }
    log_list = [entry for entry in (logs or []) if isinstance(entry, dict)]
    budget_for_list = max(0, limit - (base_len - 2))
    fitted = _fit_logs_for_budget(log_list, budget_for_list)
    result["logs"] = fitted
    try:
        while result["logs"] and _json_byte_len(result) > limit:
            result["logs"].pop()
        if result["metadata"] is not None and _json_byte_len(result) > limit:
            result["metadata"] = None
    except Exception:
        pass
    try:
        if _json_byte_len(result) > limit:
            return {
                "ok": False,
                "error": {"kind": "RangeError", "message": "output too large"},
                "logs": [],
                "metadata": None,
            }
    except Exception:
        pass
    return result


def _bound_result(result: dict[str, Any], limits: Limits) -> dict[str, Any]:
    if not isinstance(result, dict):
        return _error_result("Error", "Invalid VM result", [], None, limits)
    out = dict(result)
    logs = out.get("logs")
    out["logs"] = [
        entry for entry in logs
        if isinstance(entry, dict)
        and isinstance(entry.get("level"), str)
        and isinstance(entry.get("message"), str)
    ] if isinstance(logs, list) else []
    out["metadata"] = _bound_metadata(out.get("metadata"), limits)
    if out.get("ok") is True and "value" in out:
        try:
            out["value"] = _sanitize_output_value(out["value"], limits)
        except PsychoScriptError as exc:
            return _error_result("RangeError", str(exc), out["logs"], out["metadata"], limits)
    if isinstance(out.get("reason"), str):
        cap = max(0, limits.max_output_bytes // 4)
        out["reason"] = _truncate_utf8(out["reason"], cap, _TRUNCATION_MARKER)
    if isinstance(out.get("error"), dict) and isinstance(out["error"].get("message"), str):
        err = dict(out["error"])
        cap = max(0, limits.max_output_bytes // 4)
        err["message"] = _truncate_utf8(err["message"], cap, _TRUNCATION_MARKER)
        out["error"] = err
    try:
        encoded_len = _json_byte_len(out)
    except Exception as exc:
        return _error_result(
            "SerializationError", f"Result serialization failed: {exc}", out["logs"], out["metadata"], limits
        )
    if encoded_len <= limits.max_output_bytes:
        return out
    return _error_result(
        "RangeError",
        f"Output exceeded max_output_bytes ({limits.max_output_bytes})",
        out["logs"],
        out["metadata"],
        limits,
    )


class ProgramRun:
    """A compiled, resumable PsychoScript execution."""

    def __init__(
        self,
        runtime: Runtime,
        code: list[list[Any]],
        *,
        state: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.runtime = runtime
        if state is not None:
            self.code = state["code"]
            self.stack: list[Any] = state["stack"]
            self.frames: list[dict[str, Any]] = state["frames"]
            self.envs: dict[str, dict[str, Any]] = state["envs"]
            self.next_env_id: int = state["next_env_id"]
            self.logs: list[dict[str, Any]] = state["logs"]
            self.metadata: Optional[dict[str, Any]] = state.get("metadata")
            self.steps: int = state.get("steps", 0)
            self.iterators: dict[str, dict[str, Any]] = state.get("iterators", {})
            self.next_iter_id: int = state.get("next_iter_id", 1)
        else:
            self.code = code
            self.stack = []
            self.envs = {"0": {"parent": None, "vars": {}}}
            self.next_env_id = 1
            self.frames = [{"code": code, "pc": 0, "env": "0", "handlers": [], "base_stack": 0}]
            self.logs = []
            self.metadata = metadata
            self.steps = 0
            self.iterators = {}
            self.next_iter_id = 1
        self.host_calls = 0
        self._log_bytes = sum(_log_entry_bytes(entry) for entry in self.logs)
        self._logs_truncated = False

    def snapshot(self) -> dict[str, Any]:
        """Capture the complete VM state as a JSON-serializable dict."""
        return {
            "code": self.code,
            "stack": self.stack,
            "frames": self.frames,
            "envs": self.envs,
            "next_env_id": self.next_env_id,
            "logs": self.logs,
            "metadata": self.metadata,
            "steps": self.steps,
            "iterators": self.iterators,
            "next_iter_id": self.next_iter_id,
        }

    def snapshot_bytes(self, max_snapshot_bytes: Optional[int] = None) -> bytes:
        return to_bytes(
            self.snapshot(),
            max_snapshot_bytes=(
                self.runtime.limits.max_snapshot_bytes
                if max_snapshot_bytes is None else max_snapshot_bytes
            ),
        )

    def _new_env(self, parent: str) -> str:
        lim = self.runtime.limits
        if len(self.envs) >= lim.max_envs:
            raise PsychoScriptError(f"Execution exceeded max_envs ({lim.max_envs})", "RangeError")
        eid = str(self.next_env_id)
        self.next_env_id += 1
        self.envs[eid] = {"parent": parent, "vars": {}}
        return eid

    def _lookup(self, env_id: str, name: str) -> Any:
        cur: Optional[str] = env_id
        while cur is not None:
            env = self.envs[cur]
            if name in env["vars"]:
                return env["vars"][name]
            cur = env["parent"]
        if name in self.runtime._host_table:
            return {"__ps_host__": name}
        if name in self.runtime._global_objects:
            return self.runtime._global_objects[name]
        if name == "console":
            return {"__ps_builtin__": "console"}
        if name == "Math":
            return {"__ps_builtin__": "Math"}
        if name == "JSON":
            return {"__ps_builtin__": "JSON"}
        if name == "Object":
            return {"__ps_builtin__": "Object"}
        if name == "Array":
            return {"__ps_builtin__": "Array"}
        if name == "String":
            return {"__ps_builtin__": "String"}
        if name == "Number":
            return {"__ps_builtin__": "Number"}
        raise _ThrowSignal(f"ReferenceError: {name} is not defined")

    def _store(self, env_id: str, name: str, val: Any) -> None:
        cur: Optional[str] = env_id
        while cur is not None:
            env = self.envs[cur]
            if name in env["vars"]:
                env["vars"][name] = val
                return
            cur = env["parent"]
        self.envs[env_id]["vars"][name] = val

    def _call_closure(self, fn_obj: dict[str, Any], args: list[Any]) -> Any:
        """Run a JS closure synchronously using a nested frame boundary."""
        lim = self.runtime.limits
        if len(self.frames) >= lim.max_frames:
            raise PsychoScriptError(
                f"Execution exceeded max_frames ({lim.max_frames})", "RangeError"
            )
        sub_env = self._new_env(fn_obj["env"])
        for idx, (pname, _default) in enumerate(fn_obj["params"]):
            self.envs[sub_env]["vars"][pname] = args[idx] if idx < len(args) else _UNDEFINED
        target_depth = len(self.frames)
        self.frames.append({
            "code": fn_obj["code"],
            "pc": 0,
            "env": sub_env,
            "handlers": [],
            "base_stack": len(self.stack),
        })
        while len(self.frames) > target_depth:
            res = self._step()
            if res is not _NO_RETURN:
                return res
        return _UNDEFINED

    def _invoke(self, callee: Any, args: list[Any]) -> Any:
        if isinstance(callee, dict):
            if "__ps_host__" in callee:
                hname = callee["__ps_host__"]
                hfn = self.runtime._host_table.get(hname)
                if hfn is None:
                    raise _ThrowSignal(f"Host function not found: {hname}")
                lim = self.runtime.limits
                if self.host_calls >= lim.max_host_calls:
                    raise PsychoScriptError(
                        f"Execution exceeded max_host_calls ({lim.max_host_calls})", "RangeError"
                    )
                self.host_calls += 1
                return hfn.fn(*args)
            if "__ps_fn__" in callee:
                return self._call_closure(callee["__ps_fn__"], args)
        raise _ThrowSignal(f"TypeError: value is not callable ({_js_typeof(callee)})")

    def _append_log(self, level: str, message: str) -> None:
        lim = self.runtime.limits
        if self._logs_truncated:
            return
        lvl = level if level in _LOG_LEVELS else "log"
        msg = _truncate_utf8(str(message), lim.max_log_message_bytes, _TRUNCATION_MARKER)
        entry = {"level": lvl, "message": msg}
        if len(self.logs) >= lim.max_log_entries:
            self._replace_with_log_marker("[logs truncated]")
            self._logs_truncated = True
            return
        if self._log_bytes + _log_entry_bytes(entry) > lim.max_log_bytes:
            marker = {"level": "warn", "message": "[logs truncated]"}
            marker_size = _log_entry_bytes(marker)
            if marker_size > lim.max_log_bytes:
                self.logs = []
                self._log_bytes = 0
            elif self._log_bytes + marker_size <= lim.max_log_bytes and len(self.logs) < lim.max_log_entries:
                self.logs.append(marker)
                self._log_bytes += marker_size
            else:
                self._replace_with_log_marker("[logs truncated]")
            self._logs_truncated = True
            return
        self.logs.append(entry)
        self._log_bytes += _log_entry_bytes(entry)

    def _replace_with_log_marker(self, text: str) -> None:
        lim = self.runtime.limits
        marker = {"level": "warn", "message": text}
        marker_size = _log_entry_bytes(marker)
        if marker_size > lim.max_log_bytes:
            self.logs = []
            self._log_bytes = 0
            return
        if self.logs:
            self._log_bytes -= _log_entry_bytes(self.logs[-1])
            self.logs[-1] = marker
            self._log_bytes += marker_size
        elif lim.max_log_entries > 0:
            self.logs.append(marker)
            self._log_bytes += marker_size

    def _call_method(self, obj: Any, method: str, args: list[Any]) -> Any:
        # Host namespace object (dict of host function refs)
        if isinstance(obj, dict) and "__ps_builtin__" not in obj and method in obj:
            member = obj[method]
            if isinstance(member, dict) and ("__ps_host__" in member or "__ps_fn__" in member):
                return self._invoke(member, args)

        # Built-in namespaces
        if isinstance(obj, dict) and "__ps_builtin__" in obj:
            ns = obj["__ps_builtin__"]
            if ns == "console":
                if method not in _LOG_LEVELS:
                    raise _ThrowSignal(f"TypeError: console.{method} is not a function")
                lim = self.runtime.limits
                cap = max(1, lim.max_log_message_bytes + len(_TRUNCATION_MARKER))
                parts: list[str] = []
                total = 0
                for arg in args:
                    piece = _js_str(arg)
                    remaining = cap - total
                    if remaining <= 0:
                        break
                    if len(piece) > remaining:
                        piece = piece[:remaining]
                    parts.append(piece)
                    total += len(piece) + 1
                self._append_log(method, " ".join(parts))
                return _UNDEFINED
            if ns == "Math":
                math_fns = {
                    "abs": abs, "floor": math.floor, "ceil": math.ceil, "round": round,
                    "sqrt": math.sqrt, "min": min, "max": max,
                    "sin": math.sin, "cos": math.cos, "tan": math.tan, "log": math.log,
                }
                if method == "pow":
                    return _safe_pow(args[0] if args else 0, args[1] if len(args) > 1 else 0)
                if method in math_fns:
                    return math_fns[method](*[_js_num(a) for a in args])
            if ns == "JSON":
                if method == "stringify":
                    try:
                        text = json.dumps(args[0] if args else None, allow_nan=False)
                    except (TypeError, ValueError) as exc:
                        raise _ThrowSignal(f"TypeError: JSON.stringify failed: {exc}") from exc
                    return _bounded_string(text, self.runtime.limits, "JSON.stringify result")
                if method == "parse":
                    raw = str(args[0]) if args else ""
                    _bounded_string(raw, self.runtime.limits, "JSON.parse input")
                    try:
                        parsed = _json_loads_strict(raw)
                    except Exception as exc:
                        raise _ThrowSignal(f"SyntaxError: JSON.parse failed: {exc}") from exc
                    return parsed
            if ns == "Object":
                target = args[0] if args else {}
                if method == "keys":
                    return list(target.keys()) if isinstance(target, dict) else []
                if method == "values":
                    return list(target.values()) if isinstance(target, dict) else []
                if method == "entries":
                    return [[k, v] for k, v in target.items()] if isinstance(target, dict) else []
            if ns == "Array":
                if method == "isArray":
                    return isinstance(args[0] if args else None, list)
            if ns == "Number":
                if method == "isNaN":
                    v = args[0] if args else None
                    return isinstance(v, float) and math.isnan(v)
                if method == "isInteger":
                    v = args[0] if args else None
                    return isinstance(v, int) or (isinstance(v, float) and v.is_integer())
            raise _ThrowSignal(f"TypeError: {ns}.{method} is not a function")

        # Array methods
        if isinstance(obj, list):
            lim = self.runtime.limits
            if method == "push":
                if len(obj) + len(args) > lim.max_collection_items:
                    raise PsychoScriptError(
                        f"Array exceeds max_collection_items ({lim.max_collection_items})", "RangeError"
                    )
                obj.extend(args)
                return len(obj)
            if method == "pop":
                return obj.pop() if obj else _UNDEFINED
            if method == "shift":
                return obj.pop(0) if obj else _UNDEFINED
            if method == "unshift":
                if len(obj) + len(args) > lim.max_collection_items:
                    raise PsychoScriptError(
                        f"Array exceeds max_collection_items ({lim.max_collection_items})", "RangeError"
                    )
                for i, a in enumerate(args):
                    obj.insert(i, a)
                return len(obj)
            if method == "join":
                sep = _js_str(args[0]) if args else ","
                sep_total = len(sep) * max(0, len(obj) - 1)
                parts: list[str] = []
                total = sep_total
                if total > lim.max_string_chars:
                    raise PsychoScriptError(
                        f"Array.join result exceeds max_string_chars ({lim.max_string_chars})", "RangeError"
                    )
                for item in obj:
                    piece = _js_str(item)
                    total += len(piece)
                    if total > lim.max_string_chars:
                        raise PsychoScriptError(
                            f"Array.join result exceeds max_string_chars ({lim.max_string_chars})", "RangeError"
                        )
                    parts.append(piece)
                return sep.join(parts)
            if method == "includes":
                return (args[0] if args else _UNDEFINED) in obj
            if method == "indexOf":
                target = args[0] if args else _UNDEFINED
                try:
                    return obj.index(target)
                except ValueError:
                    return -1
            if method == "slice":
                start = _coerce_js_int(args[0]) if len(args) > 0 and args[0] is not None else None
                end = _coerce_js_int(args[1]) if len(args) > 1 and args[1] is not None else None
                return obj[start:end]
            if method == "reverse":
                obj.reverse()
                return obj
            if method == "concat":
                extra = sum(len(a) if isinstance(a, list) else 1 for a in args)
                if len(obj) + extra > lim.max_collection_items:
                    raise PsychoScriptError(
                        f"Array.concat result exceeds max_collection_items ({lim.max_collection_items})", "RangeError"
                    )
                res = list(obj)
                for a in args:
                    res.extend(a if isinstance(a, list) else [a])
                return res
            if method == "map":
                cb = args[0]
                return [self._invoke(cb, [item, idx, obj]) for idx, item in enumerate(obj)]
            if method == "filter":
                cb = args[0]
                return [item for idx, item in enumerate(obj) if _is_truthy(self._invoke(cb, [item, idx, obj]))]
            if method == "forEach":
                cb = args[0]
                for idx, item in enumerate(obj):
                    self._invoke(cb, [item, idx, obj])
                return _UNDEFINED
            if method == "find":
                cb = args[0]
                for idx, item in enumerate(obj):
                    if _is_truthy(self._invoke(cb, [item, idx, obj])):
                        return item
                return _UNDEFINED
            if method == "some":
                cb = args[0]
                return any(_is_truthy(self._invoke(cb, [item, idx, obj])) for idx, item in enumerate(obj))
            if method == "every":
                cb = args[0]
                return all(_is_truthy(self._invoke(cb, [item, idx, obj])) for idx, item in enumerate(obj))
            if method == "reduce":
                cb = args[0]
                if len(args) >= 2:
                    acc = args[1]
                    start_i = 0
                else:
                    if not obj:
                        raise _ThrowSignal("TypeError: Reduce of empty array with no initial value")
                    acc = obj[0]
                    start_i = 1
                for idx in range(start_i, len(obj)):
                    acc = self._invoke(cb, [acc, obj[idx], idx, obj])
                return acc
            if method == "sort":
                if args and isinstance(args[0], dict) and ("__ps_fn__" in args[0] or "__ps_host__" in args[0]):
                    from functools import cmp_to_key
                    cb = args[0]
                    obj.sort(key=cmp_to_key(lambda a, b: int(_js_num(self._invoke(cb, [a, b])))))
                else:
                    obj.sort(key=_js_str)
                return obj
            raise _ThrowSignal(f"TypeError: array.{method} is not a function")

        # String methods
        if isinstance(obj, str):
            lim = self.runtime.limits
            if method == "trim":
                return obj.strip()
            if method == "toLowerCase":
                return _bounded_string(obj.lower(), lim, "String.toLowerCase result")
            if method == "toUpperCase":
                return _bounded_string(obj.upper(), lim, "String.toUpperCase result")
            if method == "split":
                sep = _js_str(args[0]) if args else None
                if sep == "":
                    if len(obj) > lim.max_collection_items:
                        raise PsychoScriptError(
                            f"String.split result exceeds max_collection_items ({lim.max_collection_items})",
                            "RangeError",
                        )
                    return list(obj)
                result = obj.split(sep) if sep is not None else [obj]
                if len(result) > lim.max_collection_items:
                    raise PsychoScriptError(
                        f"String.split result exceeds max_collection_items ({lim.max_collection_items})",
                        "RangeError",
                    )
                return result
            if method == "includes":
                return (_js_str(args[0]) if args else "") in obj
            if method == "startsWith":
                return obj.startswith(_js_str(args[0]) if args else "")
            if method == "endsWith":
                return obj.endswith(_js_str(args[0]) if args else "")
            if method in {"replace", "replaceAll"}:
                old = _js_str(args[0]) if args else ""
                new = _js_str(args[1]) if len(args) > 1 else ""
                replace_all = method == "replaceAll"
                if old == "":
                    occurrences = len(obj) + 1 if replace_all else 1
                else:
                    occurrences = obj.count(old) if replace_all else (1 if old in obj else 0)
                projected = len(obj) + occurrences * (len(new) - len(old))
                if projected > lim.max_string_chars:
                    raise PsychoScriptError(
                        f"String.{method} result exceeds max_string_chars ({lim.max_string_chars})",
                        "RangeError",
                    )
                result = obj.replace(old, new) if replace_all else obj.replace(old, new, 1)
                return _bounded_string(result, lim, f"String.{method} result")
            if method == "slice":
                start = _coerce_js_int(args[0]) if len(args) > 0 else None
                end = _coerce_js_int(args[1]) if len(args) > 1 else None
                return obj[start:end]
            if method == "indexOf":
                return obj.find(_js_str(args[0]) if args else "")
            if method == "repeat":
                count = _coerce_js_int(args[0] if args else 0)
                if count <= 0 or not obj:
                    return ""
                if len(obj) * count > lim.max_string_chars:
                    raise PsychoScriptError(
                        f"String.repeat result exceeds max_string_chars ({lim.max_string_chars})", "RangeError"
                    )
                return _bounded_string(obj * count, lim, "String.repeat result")
            raise _ThrowSignal(f"TypeError: string.{method} is not a function")

        # Number methods
        if isinstance(obj, (int, float)):
            if method == "toFixed":
                digits = _coerce_js_int(args[0] if args else 0)
                if digits < 0 or digits > 100:
                    raise _ThrowSignal("RangeError: toFixed() digits argument must be between 0 and 100")
                return _bounded_string(f"{obj:.{digits}f}", self.runtime.limits, "Number.toFixed result")
            if method == "toString":
                return _js_str(obj)

        raise _ThrowSignal(f"TypeError: cannot call method '{method}' on {_js_typeof(obj)}")

    def _get_prop(self, obj: Any, prop: str, opt: bool = False) -> Any:
        if obj is None or _IS_UNDEF(obj):
            if opt:
                return _UNDEFINED
            raise _ThrowSignal(f"TypeError: Cannot read properties of {_js_str(obj)} (reading '{prop}')")
        if isinstance(obj, dict) and "__ps_builtin__" in obj:
            ns = obj["__ps_builtin__"]
            if ns == "Math":
                consts = {"PI": math.pi, "E": math.e, "SQRT2": math.sqrt(2)}
                if prop in consts:
                    return consts[prop]
            return obj
        if isinstance(obj, dict):
            return obj.get(prop, _UNDEFINED)
        if isinstance(obj, (list, str)) and prop == "length":
            return len(obj)
        return _UNDEFINED

    def _step(self) -> Any:
        frame = self.frames[-1]
        code = frame["code"]
        pc = frame["pc"]
        if pc >= len(code):
            self.frames.pop()
            return _UNDEFINED
        op, arg = code[pc]
        frame["pc"] = pc + 1
        self.steps += 1
        if self.steps > self.runtime.limits.max_steps:
            raise PsychoScriptError(f"Execution exceeded max_steps ({self.runtime.limits.max_steps})", "RangeError")

        st = self.stack
        lim = self.runtime.limits
        if op == "CONST":
            if isinstance(arg, str) and len(arg) > lim.max_string_chars:
                raise PsychoScriptError(
                    f"String literal exceeds max_string_chars ({lim.max_string_chars})", "RangeError"
                )
            st.append(arg)
        elif op == "UNDEF":
            st.append(_UNDEFINED)
        elif op == "POP":
            if st:
                st.pop()
        elif op == "DUP":
            st.append(st[-1])
        elif op == "LOAD":
            st.append(self._lookup(frame["env"], arg))
        elif op == "DECL":
            self.envs[frame["env"]]["vars"][arg] = st.pop()
        elif op == "STORE":
            self._store(frame["env"], arg, st.pop())
        elif op == "GET_PROP":
            prop, opt = arg
            st.append(self._get_prop(st.pop(), prop, opt))
        elif op == "SET_PROP":
            val = st.pop()
            obj = st.pop()
            if not isinstance(obj, dict):
                raise _ThrowSignal("TypeError: Cannot set property on non-object")
            if len(arg) > lim.max_string_chars:
                raise PsychoScriptError(
                    f"Object key exceeds max_string_chars ({lim.max_string_chars})", "RangeError"
                )
            if arg not in obj and len(obj) >= lim.max_collection_items:
                raise PsychoScriptError(
                    f"Object exceeds max_collection_items ({lim.max_collection_items})", "RangeError"
                )
            obj[arg] = val
            st.append(val)
        elif op == "GET_IDX":
            idx = st.pop()
            obj = st.pop()
            if obj is None or _IS_UNDEF(obj):
                if arg:
                    st.append(_UNDEFINED)
                else:
                    raise _ThrowSignal(f"TypeError: Cannot read index of {_js_str(obj)}")
            elif isinstance(obj, (list, str)):
                i = _coerce_js_int(idx)
                st.append(obj[i] if 0 <= i < len(obj) else _UNDEFINED)
            elif isinstance(obj, dict):
                st.append(obj.get(_js_str(idx), _UNDEFINED))
            else:
                st.append(_UNDEFINED)
        elif op == "SET_IDX":
            val = st.pop()
            idx = st.pop()
            obj = st.pop()
            if isinstance(obj, list):
                i = _coerce_js_int(idx)
                if 0 <= i < len(obj):
                    obj[i] = val
                elif i == len(obj):
                    if len(obj) >= lim.max_collection_items:
                        raise PsychoScriptError(
                            f"Array exceeds max_collection_items ({lim.max_collection_items})", "RangeError"
                        )
                    obj.append(val)
            elif isinstance(obj, dict):
                key = _js_str(idx)
                if len(key) > lim.max_string_chars:
                    raise PsychoScriptError(
                        f"Object key exceeds max_string_chars ({lim.max_string_chars})", "RangeError"
                    )
                if key not in obj and len(obj) >= lim.max_collection_items:
                    raise PsychoScriptError(
                        f"Object exceeds max_collection_items ({lim.max_collection_items})", "RangeError"
                    )
                obj[key] = val
            else:
                raise _ThrowSignal("TypeError: Cannot set index on value")
            st.append(val)
        elif op == "BUILD_ARR":
            if arg == 0:
                st.append([])
            else:
                val = st.pop()
                if len(st[-1]) >= lim.max_collection_items:
                    raise PsychoScriptError(
                        f"Array exceeds max_collection_items ({lim.max_collection_items})", "RangeError"
                    )
                st[-1].append(val)
        elif op == "SPREAD_ARR":
            val = st.pop()
            if isinstance(val, list):
                if len(st[-1]) + len(val) > lim.max_collection_items:
                    raise PsychoScriptError(
                        f"Array spread exceeds max_collection_items ({lim.max_collection_items})", "RangeError"
                    )
                st[-1].extend(val)
        elif op == "BUILD_OBJ":
            if arg == 0:
                st.append({})
            else:
                val = st.pop()
                key = st.pop()
                if not isinstance(key, str) or len(key) > lim.max_string_chars:
                    raise PsychoScriptError(
                        f"Object key exceeds max_string_chars ({lim.max_string_chars})", "RangeError"
                    )
                if key not in st[-1] and len(st[-1]) >= lim.max_collection_items:
                    raise PsychoScriptError(
                        f"Object exceeds max_collection_items ({lim.max_collection_items})", "RangeError"
                    )
                st[-1][key] = val
        elif op == "SPREAD_OBJ":
            val = st.pop()
            if isinstance(val, dict):
                target = st[-1]
                additions = sum(1 for key in val if key not in target)
                if len(target) + additions > lim.max_collection_items:
                    raise PsychoScriptError(
                        f"Object spread exceeds max_collection_items ({lim.max_collection_items})", "RangeError"
                    )
                for key in val:
                    if not isinstance(key, str) or len(key) > lim.max_string_chars:
                        raise PsychoScriptError(
                            f"Object key exceeds max_string_chars ({lim.max_string_chars})", "RangeError"
                        )
                target.update(val)
        elif op == "ADD":
            b, a = st.pop(), st.pop()
            if isinstance(a, str) or isinstance(b, str):
                sa, sb = _js_str(a), _js_str(b)
                if len(sa) + len(sb) > lim.max_string_chars:
                    raise PsychoScriptError(
                        f"String concatenation exceeds max_string_chars ({lim.max_string_chars})", "RangeError"
                    )
                st.append(sa + sb)
            else:
                result = _js_num(a) + _js_num(b)
                st.append(_check_number_result(result, "Addition result"))
        elif op == "SUB":
            b, a = st.pop(), st.pop()
            st.append(_check_number_result(_js_num(a) - _js_num(b), "Subtraction result"))
        elif op == "MUL":
            b, a = st.pop(), st.pop()
            st.append(_check_number_result(_js_num(a) * _js_num(b), "Multiplication result"))
        elif op == "DIV":
            b, a = st.pop(), st.pop()
            bn = _js_num(b)
            st.append(float("inf") if bn == 0 else _js_num(a) / bn)
        elif op == "MOD":
            b, a = st.pop(), st.pop()
            st.append(_check_number_result(_js_num(a) % _js_num(b), "Modulo result"))
        elif op == "POW":
            b, a = st.pop(), st.pop()
            st.append(_safe_pow(a, b))
        elif op == "EQ" or op == "STRICT_EQ":
            b, a = st.pop(), st.pop()
            st.append(a == b and type(a) is type(b) if op == "STRICT_EQ" else a == b)
        elif op == "NEQ" or op == "STRICT_NEQ":
            b, a = st.pop(), st.pop()
            st.append(not (a == b and type(a) is type(b)) if op == "STRICT_NEQ" else a != b)
        elif op == "LT":
            b, a = st.pop(), st.pop()
            st.append(a < b)
        elif op == "LTE":
            b, a = st.pop(), st.pop()
            st.append(a <= b)
        elif op == "GT":
            b, a = st.pop(), st.pop()
            st.append(a > b)
        elif op == "GTE":
            b, a = st.pop(), st.pop()
            st.append(a >= b)
        elif op == "IN":
            b, a = st.pop(), st.pop()
            st.append(_js_str(a) in b if isinstance(b, dict) else a in b if isinstance(b, list) else False)
        elif op == "NEG":
            st.append(-_js_num(st.pop()))
        elif op == "POS":
            st.append(+_js_num(st.pop()))
        elif op == "NOT":
            st.append(not _is_truthy(st.pop()))
        elif op == "TYPEOF":
            st.append(_js_typeof(st.pop()))
        elif op == "JUMP":
            frame["pc"] = arg
        elif op == "JUMP_IF_FALSE":
            if not _is_truthy(st.pop()):
                frame["pc"] = arg
        elif op == "JUMP_IF_TRUE":
            if _is_truthy(st.pop()):
                frame["pc"] = arg
        elif op == "JUMP_IF_NULLISH":
            v = st.pop()
            if v is None or _IS_UNDEF(v):
                frame["pc"] = arg
        elif op == "MAKE_FN":
            st.append({"__ps_fn__": {**arg, "env": frame["env"]}})
        elif op == "CALL":
            saved_pc = pc
            saved_stack = list(st)
            args = [st.pop() for _ in range(arg)][::-1]
            callee = st.pop()
            try:
                st.append(self._invoke(callee, args))
            except SuspendSignal:
                frame["pc"] = saved_pc
                self.stack = saved_stack
                raise
        elif op == "CALL_METHOD":
            method, argc, opt = arg
            saved_pc = pc
            saved_stack = list(st)
            args = [st.pop() for _ in range(argc)][::-1]
            obj = st.pop()
            if (obj is None or _IS_UNDEF(obj)) and opt:
                st.append(_UNDEFINED)
            else:
                try:
                    st.append(self._call_method(obj, method, args))
                except SuspendSignal:
                    frame["pc"] = saved_pc
                    self.stack = saved_stack
                    raise
        elif op == "AWAIT":
            # Host calls already resolve or raise SuspendSignal; pass through cleanly.
            pass
        elif op == "NEW":
            args = [st.pop() for _ in range(arg)][::-1]
            callee = st.pop()
            if isinstance(callee, dict) and callee.get("__ps_builtin__") == "Object":
                st.append({})
            elif isinstance(callee, dict) and callee.get("__ps_builtin__") == "Array":
                st.append(list(args))
            else:
                st.append(self._invoke(callee, args))
        elif op == "KEYS":
            obj = st.pop()
            st.append(list(obj.keys()) if isinstance(obj, dict) else [])
        elif op == "ITER_NEW":
            seq = st.pop()
            items = list(seq) if isinstance(seq, (list, str)) else list(seq.keys()) if isinstance(seq, dict) else []
            if len(items) > lim.max_collection_items:
                raise PsychoScriptError(
                    f"Iterator items exceed max_collection_items ({lim.max_collection_items})", "RangeError"
                )
            if len(self.iterators) >= lim.max_iterators:
                raise PsychoScriptError(
                    f"Execution exceeded max_iterators ({lim.max_iterators})", "RangeError"
                )
            iid = str(self.next_iter_id)
            self.next_iter_id += 1
            self.iterators[iid] = {"items": items, "idx": 0}
            st.append(iid)
        elif op == "ITER_NEXT":
            iid = st[-1]
            it = self.iterators[iid]
            if it["idx"] >= len(it["items"]):
                frame["pc"] = arg
            else:
                val = it["items"][it["idx"]]
                it["idx"] += 1
                st.append(val)
        elif op == "SETUP_TRY":
            if len(frame["handlers"]) >= lim.max_collection_items:
                raise PsychoScriptError("Too many nested try handlers", "RangeError")
            frame["handlers"].append({"catch_pc": arg, "stack_len": len(st)})
        elif op == "POP_TRY":
            if frame["handlers"]:
                frame["handlers"].pop()
        elif op == "THROW":
            raise _ThrowSignal(st.pop())
        elif op == "RETURN":
            val = st.pop() if st else _UNDEFINED
            self.frames.pop()
            return val
        else:
            raise PsychoScriptError(f"Unknown opcode: {op}", "InternalError")
        return _NO_RETURN

    def _run_impl(self) -> dict[str, Any]:
        deadline = time.monotonic() + (self.runtime.limits.timeout_ms / 1000.0)
        try:
            while self.frames:
                if time.monotonic() > deadline:
                    return {
                        "ok": False,
                        "error": {"kind": "TimeoutError", "message": f"Exceeded {self.runtime.limits.timeout_ms}ms"},
                        "logs": self.logs,
                        "metadata": self.metadata,
                    }
                try:
                    res = self._step()
                    if res is not _NO_RETURN and not self.frames:
                        out_val = None if _IS_UNDEF(res) else res
                        return {
                            "ok": True,
                            "value": out_val,
                            "logs": self.logs,
                            "metadata": self.metadata,
                        }
                except _ThrowSignal as sig:
                    handled = False
                    while self.frames:
                        f = self.frames[-1]
                        if f["handlers"]:
                            h = f["handlers"].pop()
                            del self.stack[h["stack_len"]:]
                            self.stack.append(sig.value)
                            f["pc"] = h["catch_pc"]
                            handled = True
                            break
                        self.frames.pop()
                    if not handled:
                        return {
                            "ok": False,
                            "error": {"kind": "Error", "message": _js_str(sig.value)},
                            "logs": self.logs,
                            "metadata": self.metadata,
                        }
            return {"ok": True, "value": None, "logs": self.logs, "metadata": self.metadata}
        except SuspendSignal as sig:
            try:
                snap_bytes = self.snapshot_bytes()
            except SnapshotError as exc:
                return {
                    "ok": False,
                    "error": {"kind": "SnapshotError", "message": str(exc)},
                    "logs": self.logs,
                    "metadata": self.metadata,
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "error": {
                        "kind": "SnapshotError",
                        "message": f"Failed to serialize suspension snapshot: {exc}",
                    },
                    "logs": self.logs,
                    "metadata": self.metadata,
                }
            return {
                "ok": False,
                "suspended": True,
                "reason": sig.reason,
                "snapshot": base64.b64encode(snap_bytes).decode("ascii"),
                "snapshot_bytes": len(snap_bytes),
                "logs": self.logs,
                "metadata": self.metadata,
            }
        except PsychoScriptError as exc:
            return {
                "ok": False,
                "error": {"kind": exc.kind, "message": str(exc)},
                "logs": self.logs,
                "metadata": self.metadata,
            }
        except RecursionError:
            return {
                "ok": False,
                "error": {"kind": "RangeError", "message": "Maximum call stack depth exceeded"},
                "logs": self.logs,
                "metadata": self.metadata,
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": {"kind": type(exc).__name__, "message": str(exc)},
                "logs": self.logs,
                "metadata": self.metadata,
            }

    def run(self) -> dict[str, Any]:
        """Run the VM until completion, error, timeout, or SuspendSignal."""
        return _bound_result(self._run_impl(), self.runtime.limits)


_NO_RETURN = object()


class Runtime:
    """Confined PsychoScript runtime that binds host functions and runs/resumes programs."""

    def __init__(
        self,
        globals_map: Optional[dict[str, Any]] = None,
        limits: Optional[Limits] = None,
    ) -> None:
        self.limits = limits or Limits()
        self._host_table: dict[str, HostFn] = {}
        self._global_objects: dict[str, Any] = {}
        if globals_map:
            self._register_globals(globals_map)

    def _register_globals(self, globals_map: dict[str, Any], prefix: str = "") -> None:
        for key, val in globals_map.items():
            full = f"{prefix}.{key}" if prefix else key
            if isinstance(val, HostFn):
                self._host_table[full] = val
                if not prefix:
                    self._global_objects[key] = {"__ps_host__": full}
            elif callable(val):
                self._host_table[full] = HostFn(fn=val, name=full)
                if not prefix:
                    self._global_objects[key] = {"__ps_host__": full}
            elif isinstance(val, dict):
                self._register_globals(val, prefix=full)
                if not prefix:
                    self._global_objects[key] = self._build_namespace_proxy(val, prefix=full)
            else:
                if not prefix:
                    self._global_objects[key] = val

    def _build_namespace_proxy(self, mapping: dict[str, Any], prefix: str) -> dict[str, Any]:
        proxy: dict[str, Any] = {}
        for k, v in mapping.items():
            full = f"{prefix}.{k}"
            if isinstance(v, HostFn) or callable(v):
                proxy[k] = {"__ps_host__": full}
            elif isinstance(v, dict):
                proxy[k] = self._build_namespace_proxy(v, prefix=full)
            else:
                proxy[k] = v
        return proxy

    def program(self, code: str, *, metadata: Optional[dict[str, Any]] = None) -> ProgramRun:
        if not isinstance(code, str):
            raise PsychoScriptError("Source code must be a string", "TypeError")
        if len(code.encode("utf-8")) > self.limits.max_source_bytes:
            raise PsychoScriptError(
                f"Source exceeds max_source_bytes ({self.limits.max_source_bytes})", "RangeError"
            )
        bytecode = compile_source(code)
        return ProgramRun(self, bytecode, metadata=metadata)

    def execute(self, code: str, *, metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        try:
            run = self.program(code, metadata=metadata)
        except PsychoScriptError as exc:
            return _bound_result({
                "ok": False,
                "error": {"kind": exc.kind, "message": str(exc)},
                "logs": [],
                "metadata": metadata,
            }, self.limits)
        return run.run()

    def resume(self, snapshot: bytes | str | dict[str, Any]) -> ProgramRun:
        allowed_hosts = set(self._host_table)
        if isinstance(snapshot, str):
            text = snapshot.strip()
            if not text:
                raise SnapshotError("Snapshot is empty")
            max_b64_len = 4 * ((self.limits.max_snapshot_bytes + 2) // 3)
            if len(text) > max_b64_len:
                raise SnapshotError(
                    f"Snapshot base64 exceeds max_snapshot_bytes ({self.limits.max_snapshot_bytes} bytes)"
                )
            try:
                raw = base64.b64decode(text.encode("ascii"), validate=True)
            except Exception as exc:
                raise SnapshotError(f"Invalid base64 snapshot: {exc}") from exc
            state = from_bytes(raw, limits=self.limits, allowed_hosts=allowed_hosts)
        elif isinstance(snapshot, (bytes, bytearray)):
            state = from_bytes(bytes(snapshot), limits=self.limits, allowed_hosts=allowed_hosts)
        elif isinstance(snapshot, dict):
            state = _validate_state(snapshot, limits=self.limits, allowed_hosts=allowed_hosts)
        else:
            raise SnapshotError(f"Unsupported snapshot type: {type(snapshot).__name__}")
        return ProgramRun(self, [], state=state)
