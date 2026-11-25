#!/usr/bin/env python3
"""Check that the simulator's timing constants agree with the RTL packages.

The C++ timing model (`sim/`) and the SystemVerilog SM (`rtl/core/`) carry
the same latency offsets, depths and geometry, each typed by hand. This tool
reads both sides and compares them pair by pair, so a value edited on one
side and not the other fails a check instead of drifting silently.

Usage:
    python3 tools/check_sim_rtl_constants.py          # check every pair
    python3 tools/check_sim_rtl_constants.py --list   # print the pair table

Output is one line per pair: `ok`, `MISMATCH` (both values and both
locations) or `MISSING` (a constant, symbol or source snippet that can no
longer be found). The exit status is 1 if any line is not `ok`, and 2 if
there is no C++ compiler to build the probe with.

How each side is read:

  * RTL. `SvReader` parses `localparam` / `parameter` declarations and
    `typedef enum` bodies in the `.sv` files under `rtl/core/`, addressed as
    `<package or module>::<NAME>`. Declarations inside a `function` or
    `task` are local to it and are not read. Values are integer constant
    expressions evaluated by `eval_sv_expr`: decimal and sized literals,
    references to constants in the same scope or another (`pkg::NAME`),
    `+ - * / % **`, shifts, comparisons, bitwise and logical operators, the
    conditional operator, parentheses and `$clog2`. Anything else raises
    `EvalError`; nothing is guessed.
  * Simulator. Each pair names a C++ expression. All of them are compiled
    into one probe program against `sim/include` with `--cxx` (else `$CXX`,
    else `c++`) and run; the probe prints every value, so the compiler, not
    a parser, decides what each constant is. `cfg` in an
    expression is a default-constructed `SimConfig`; the probe links
    `sim/src/config.cpp` for the environment-seeded defaults (plus the
    sources its validators call, `PROBE_LINK_SOURCES`) and runs with
    every `GPU_SIM_*` variable removed, so it sees the shipped defaults.
    Values that live in a `.cpp` file (the tensor schedule functions, the
    scratchpad-load reservation offsets, the address-generation beat count
    the LDST spacing comes from) are cut out of their source file by name
    and compiled inside a small stand-in that binds the same `SimConfig`
    fields the timing model passes to the owning unit.
  * Locations. Both sides are located by name in comment-stripped text,
    never by line number. A pair whose name, symbol or snippet is gone is
    reported `MISSING`.

Relations. A pair holds when `sim == rtl + offset`; the offset is 0 except
where the two sides anchor the same quantity at different cycles, and every
non-zero offset carries its reason in the table.

Not checked here, because the RTL has no named constant for them (the
hardware is structural there): the twelve `L1_*` delays in
`sim/include/gpu_sim/timing/cache.h`, the `LSU_*` pipeline constants,
`kFormatterPrimeCycles`, `kTmemrdExecuteLookahead`, and the `hbm_f2` clock
periods and crossing latency in `sim/include/gpu_sim/timing/hbm_f2.h`. The
`TensorUnit` constructor's default arguments are not read either: the timing
model passes every one of them from `SimConfig`, whose defaults are checked.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import comment_strip  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class EvalError(Exception):
    """An expression the evaluator does not support or cannot reduce."""


class MissingConstant(LookupError):
    """A constant, symbol or snippet that is not where the table says."""


def strip_comments(text, lang):
    """`text` with comments removed, one output line per input line."""
    code_lines, _ = comment_strip.split(text, lang)
    return "\n".join(code_lines)


def _line_of(text, offset):
    return text.count("\n", 0, offset) + 1


def _rel(path, repo):
    try:
        return os.path.relpath(path, repo)
    except ValueError:
        return path


# ---------------------------------------------------------------------------
# SystemVerilog constant expressions
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"""
    (?P<ws>\s+)
  | (?P<based>(?:\d[\d_]*)?\s*'[sS]?[dDhHbBoO]\s*[0-9a-fA-F_xXzZ?]+)
  | (?P<unbased>'[01xXzZ])
  | (?P<dec>\d[\d_]*)
  | (?P<sys>\$[A-Za-z_]\w*)
  | (?P<ident>[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)?)
  | (?P<op><<<|>>>|<<|>>|<=|>=|==|!=|&&|\|\||\*\*|[-+*/%()?:<>&|^~!,])
""", re.VERBOSE)

_BASES = {"d": 10, "h": 16, "b": 2, "o": 8}


def _parse_based(text):
    m = re.fullmatch(r"(?:\d[\d_]*)?\s*'[sS]?([dDhHbBoO])\s*([0-9a-fA-F_xXzZ?]+)", text)
    digits = m.group(2).replace("_", "")
    if re.search(r"[xXzZ?]", digits):
        raise EvalError(f"literal {text!r} has x/z digits")
    try:
        return int(digits, _BASES[m.group(1).lower()])
    except ValueError as exc:
        raise EvalError(f"bad literal {text!r}") from exc


def tokenize_sv(expr):
    tokens = []
    pos = 0
    while pos < len(expr):
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            raise EvalError(f"cannot tokenize {expr[pos:pos + 20]!r} in {expr!r}")
        pos = m.end()
        kind = m.lastgroup
        if kind == "ws":
            continue
        text = m.group(kind)
        if kind == "based":
            tokens.append(("num", _parse_based(text)))
        elif kind == "unbased":
            if text == "'0":
                tokens.append(("num", 0))
            else:
                raise EvalError(f"unsized literal {text!r} has no fixed integer value")
        elif kind == "dec":
            tokens.append(("num", int(text.replace("_", ""))))
        elif kind == "ident":
            tokens.append(("ident", re.sub(r"\s+", "", text)))
        else:
            tokens.append((kind, text))
    return tokens


def _trunc_div(a, b):
    if b == 0:
        raise EvalError("division by zero")
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def _trunc_mod(a, b):
    return a - b * _trunc_div(a, b)


def clog2(n):
    """SystemVerilog `$clog2`: ceil(log2(n)), and 0 for n <= 1."""
    return 0 if n <= 1 else (n - 1).bit_length()


_BINARY = [
    ("||",), ("&&",), ("|",), ("^",), ("&",), ("==", "!="),
    ("<", "<=", ">", ">="), ("<<", ">>", "<<<", ">>>"), ("+", "-"),
    ("*", "/", "%"), ("**",),
]


def _apply(op, a, b):
    if op == "||":
        return int(bool(a) or bool(b))
    if op == "&&":
        return int(bool(a) and bool(b))
    if op == "|":
        return a | b
    if op == "^":
        return a ^ b
    if op == "&":
        return a & b
    if op == "==":
        return int(a == b)
    if op == "!=":
        return int(a != b)
    if op == "<":
        return int(a < b)
    if op == "<=":
        return int(a <= b)
    if op == ">":
        return int(a > b)
    if op == ">=":
        return int(a >= b)
    if op in ("<<", "<<<"):
        return a << b
    if op in (">>", ">>>"):
        return a >> b
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return _trunc_div(a, b)
    if op == "%":
        return _trunc_mod(a, b)
    if op == "**":
        if b < 0:
            raise EvalError("negative exponent")
        return a ** b
    raise EvalError(f"operator {op!r}")


class _ExprParser:
    def __init__(self, tokens, resolve, text):
        self.tokens = tokens
        self.pos = 0
        self.resolve = resolve
        self.text = text

    def _peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else (None, None)

    def _take(self, text=None):
        tok = self._peek()
        if tok[0] is None or (text is not None and tok[1] != text):
            raise EvalError(f"expected {text or 'a term'} in {self.text!r}")
        self.pos += 1
        return tok

    def parse(self):
        value = self._ternary()
        if self.pos != len(self.tokens):
            raise EvalError(f"unexpected {self._peek()[1]!r} in {self.text!r}")
        return value

    def _ternary(self):
        cond = self._binary(0)
        if self._peek()[1] == "?":
            self._take("?")
            then = self._ternary()
            self._take(":")
            other = self._ternary()
            return then if cond else other
        return cond

    def _binary(self, level):
        if level == len(_BINARY):
            return self._unary()
        left = self._binary(level + 1)
        while self._peek()[0] == "op" and self._peek()[1] in _BINARY[level]:
            op = self._take()[1]
            # `**` is right-associative; everything else here is left.
            right = self._binary(level if op == "**" else level + 1)
            left = _apply(op, left, right)
        return left

    def _unary(self):
        kind, text = self._peek()
        if kind == "op" and text in ("+", "-", "~", "!"):
            self._take()
            value = self._unary()
            return {"+": value, "-": -value, "~": ~value, "!": int(not value)}[text]
        return self._primary()

    def _primary(self):
        kind, text = self._take()
        if kind == "num":
            return text
        if kind == "op" and text == "(":
            value = self._ternary()
            self._take(")")
            return value
        if kind == "sys":
            if text != "$clog2":
                raise EvalError(f"system function {text} is not supported")
            self._take("(")
            value = self._ternary()
            self._take(")")
            return clog2(value)
        if kind == "ident":
            if self._peek()[1] in ("(", "["):
                raise EvalError(f"{text}{self._peek()[1]}...) is a call or select, "
                                f"not a constant, in {self.text!r}")
            return self.resolve(text)
        raise EvalError(f"unexpected {text!r} in {self.text!r}")


def eval_sv_expr(expr, resolve):
    """Evaluate an integer constant expression; `resolve(name)` returns the
    value of an identifier as written (`NAME` or `pkg::NAME`)."""
    return _ExprParser(tokenize_sv(expr), resolve, expr.strip()).parse()


# ---------------------------------------------------------------------------
# SystemVerilog declaration reader
# ---------------------------------------------------------------------------

@dataclass
class SvConstant:
    scope: str
    name: str
    expr: str
    path: str
    line: int


_SCOPE_RE = re.compile(r"\b(package|module|interface)\s+(?:automatic\s+|static\s+)?([A-Za-z_]\w*)")
_END_RE = re.compile(r"\b(endpackage|endmodule|endinterface)\b")
_DECL_RE = re.compile(r"\b(localparam|parameter)\b([^=;]*?)=(?!=)")
_CONT_RE = re.compile(r"\s*([A-Za-z_]\w*)\s*=(?!=)")
_ENUM_RE = re.compile(r"\btypedef\s+enum\b[^{;]*\{([^}]*)\}\s*([A-Za-z_]\w*)\s*;")
_SUBROUTINE_RE = re.compile(r"\b(function|task)\b.*?\b(endfunction|endtask)\b", re.S)


def _blank(match):
    return re.sub(r"[^\n]", " ", match.group(0))


def _scan_expr(text, start):
    """Return (expr, end, terminator) for the expression starting at `start`:
    it runs to a `;`, or to a `,` / `)` at bracket depth 0."""
    depth = 0
    i = start
    while i < len(text):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                return text[start:i], i, c
            depth -= 1
        elif c == ";" or (c == "," and depth == 0):
            return text[start:i], i, c
        i += 1
    return text[start:], len(text), ""


class SvReader:
    """Reads constants from the `.sv` files in `search_dirs`, addressed as
    `scope::NAME` where the scope is a package, module or interface name."""

    def __init__(self, search_dirs, repo=REPO):
        self.search_dirs = list(search_dirs)
        self.repo = repo
        self._scope_files = None
        self._parsed = {}
        self._values = {}
        self._enums = {}

    def _index(self):
        if self._scope_files is None:
            self._scope_files = {}
            for d in self.search_dirs:
                for name in sorted(os.listdir(d)):
                    if not name.endswith(".sv"):
                        continue
                    path = os.path.join(d, name)
                    with open(path, encoding="utf-8") as f:
                        code = strip_comments(f.read(), "sv")
                    for m in _SCOPE_RE.finditer(code):
                        self._scope_files.setdefault(m.group(2), path)
        return self._scope_files

    def _parse(self, path):
        if path in self._parsed:
            return self._parsed[path]
        with open(path, encoding="utf-8") as f:
            code = strip_comments(f.read(), "sv")
        code = _SUBROUTINE_RE.sub(_blank, code)
        consts = {}
        enums = {}
        spans = []
        for m in _SCOPE_RE.finditer(code):
            end = _END_RE.search(code, m.end())
            spans.append((m.start(), end.end() if end else len(code), m.group(2)))

        def scope_at(offset):
            for lo, hi, name in spans:
                if lo <= offset < hi:
                    return name
            return None

        def record(scope, name, expr, offset):
            if scope is None:
                return
            key = (scope, name)
            entry = SvConstant(scope, name, expr.strip(), path, _line_of(code, offset))
            if key in consts and consts[key] is not None and consts[key].expr != entry.expr:
                consts[key] = None  # declared twice with different values
            elif key not in consts:
                consts[key] = entry

        for m in _DECL_RE.finditer(code):
            decl = m.group(2)
            if re.search(r"\btype\b", decl):
                continue
            names = re.findall(r"[A-Za-z_]\w*", decl)
            if not names:
                continue
            name = names[-1]
            scope = scope_at(m.start())
            name_off = m.start(2) + decl.rfind(name)
            expr, end, term = _scan_expr(code, m.end())
            record(scope, name, expr, name_off)
            while term == ",":
                cont = _CONT_RE.match(code, end + 1)
                if not cont:
                    break
                expr, end, term = _scan_expr(code, cont.end())
                record(scope, cont.group(1), expr, cont.start(1))

        for m in _ENUM_RE.finditer(code):
            scope = scope_at(m.start())
            items = []
            pos = m.start(1)
            for raw in m.group(1).split(","):
                item = raw.strip()
                if item:
                    im = re.match(r"([A-Za-z_]\w*)\s*(?:=\s*(.*))?$", item, re.S)
                    if not im:
                        raise EvalError(f"cannot read enum item {item!r} in {path}")
                    off = code.index(im.group(1), pos)
                    items.append((im.group(1), im.group(2), _line_of(code, off)))
                pos += len(raw) + 1
            enums[(scope, m.group(2))] = items

        self._parsed[path] = (consts, enums)
        return self._parsed[path]

    def _split(self, qualified):
        if "::" not in qualified:
            raise MissingConstant(f"{qualified!r} is not of the form scope::NAME")
        scope, name = qualified.split("::", 1)
        path = self._index().get(scope)
        if path is None:
            raise MissingConstant(f"no package or module named {scope!r} under "
                                  + ", ".join(_rel(d, self.repo) for d in self.search_dirs))
        return scope, name, path

    def constant(self, qualified):
        """The `SvConstant` for `scope::NAME`."""
        scope, name, path = self._split(qualified)
        consts, _ = self._parse(path)
        if (scope, name) not in consts:
            raise MissingConstant(f"{qualified} is not declared in {_rel(path, self.repo)}")
        entry = consts[(scope, name)]
        if entry is None:
            raise EvalError(f"{qualified} is declared more than once with different values")
        return entry

    def value(self, qualified, _active=None):
        """The integer value of `scope::NAME`."""
        if qualified in self._values:
            return self._values[qualified]
        active = _active if _active is not None else []
        if qualified in active:
            raise EvalError("circular definition: " + " -> ".join(active + [qualified]))
        entry = self.constant(qualified)
        scope = entry.scope

        def resolve(name):
            target = name if "::" in name else f"{scope}::{name}"
            return self.value(target, active + [qualified])

        try:
            result = eval_sv_expr(entry.expr, resolve)
        except EvalError as exc:
            raise EvalError(f"{qualified} = {entry.expr!r} "
                            f"({_rel(entry.path, self.repo)}:{entry.line}): {exc}") from None
        self._values[qualified] = result
        return result

    def enum(self, qualified):
        """[(name, value, line)] for the enum type `scope::TYPE`, plus its path."""
        scope, name, path = self._split(qualified)
        _, enums = self._parse(path)
        if (scope, name) not in enums:
            raise MissingConstant(f"enum {qualified} is not declared in {_rel(path, self.repo)}")
        out = []
        prev = -1
        for item, expr, line in enums[(scope, name)]:
            if expr is None:
                value = prev + 1
            else:
                value = eval_sv_expr(expr, lambda n: self.value(n if "::" in n else f"{scope}::{n}"))
            out.append((item, value, line))
            prev = value
        return out, path


# ---------------------------------------------------------------------------
# Simulator side: source snippets and the probe program
# ---------------------------------------------------------------------------

def _read_code(repo, rel):
    path = os.path.join(repo, rel)
    if not os.path.exists(path):
        raise MissingConstant(f"{rel} does not exist")
    with open(path, encoding="utf-8") as f:
        return strip_comments(f.read(), "cpp")


def _match_brace(text, open_pos, open_ch="{", close_ch="}"):
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise MissingConstant(f"unbalanced {open_ch} in snippet")


def _function_body(code, signature_re, where):
    m = re.search(signature_re, code)
    if not m:
        raise MissingConstant(f"{where}: no match for /{signature_re}/")
    brace = code.index("{", m.end() - 1)
    return code[brace + 1:_match_brace(code, brace)].strip()


def _snippet_tensor_schedule(repo):
    rel = "sim/src/timing/tensor_unit.cpp"
    code = _read_code(repo, rel)
    lat = _function_body(code, r"\buint64_t\s+TensorUnit::array_latency\s*\(\s*\)\s*const\s*\{", rel)
    tmma = _function_body(
        code, r"\buint64_t\s+TensorUnit::tmma_completion_offset\s*\(\s*\)\s*const\s*\{", rel)
    # The member names are TensorUnit's own; the timing model constructs the
    # unit from exactly these SimConfig fields.
    return f"""
struct TensorSchedule {{
    uint64_t array_dim_;
    uint64_t mac_pipeline_depth_;
    uint64_t array_input_stage_depth_;
    uint64_t sum_pipeline_depth_;
    uint64_t rmw_pipeline_depth_;
    uint64_t array_latency() const {{ {lat} }}
    uint64_t tmma_completion_offset() const {{ {tmma} }}
}};
inline TensorSchedule tensor_schedule(const SimConfig& c) {{
    TensorSchedule t{{}};
    t.array_dim_ = c.tensor_array_dim;
    t.mac_pipeline_depth_ = c.tensor_mac_pipeline_depth;
    t.array_input_stage_depth_ = c.tensor_array_input_stage_depth;
    t.sum_pipeline_depth_ = c.tensor_sum_pipeline_depth;
    t.rmw_pipeline_depth_ = c.tmem_rmw_pipeline_depth;
    return t;
}}
"""


def _snippet_tensor_move(repo):
    rel = "sim/src/timing/tensor_unit.cpp"
    move = re.search(r"\bconstexpr\s+[\w:]+\s+kMoveCompletionOffset\s*=[^;]*;",
                     _read_code(repo, rel))
    if not move:
        raise MissingConstant(f"{rel}: kMoveCompletionOffset definition not found")
    return "\n" + move.group(0) + "\n"


def _snippet_ldst_agen(repo):
    rel = "sim/include/gpu_sim/timing/ldst_unit.h"
    code = _read_code(repo, rel)
    beats = _function_body(code, r"\buint32_t\s+current_addr_gen_beats\s*\(\s*\)\s*const\s*\{", rel)
    latency = _function_body(
        code, r"\buint32_t\s+current_addr_gen_latency\s*\(\s*\)\s*const\s*\{", rel)
    # LdStUnit's own member name; the timing model constructs the unit with
    # SimConfig::num_ldst_units.
    return f"""
struct LdstAgen {{
    uint32_t num_ldst_units_;
    uint32_t current_addr_gen_beats() const {{ {beats} }}
    uint32_t current_addr_gen_latency() const {{ {latency} }}
}};
inline LdstAgen ldst_agen(const SimConfig& c) {{
    LdstAgen u{{}};
    u.num_ldst_units_ = c.num_ldst_units;
    return u;
}}
"""


def _snippet_smem_offsets(repo):
    rel = "sim/src/timing/timing_model.cpp"
    code = _read_code(repo, rel)
    start = re.search(r"\bconst\s+uint32_t\s+agen_beats\s*=", code)
    if not start:
        raise MissingConstant(f"{rel}: `const uint32_t agen_beats =` not found")
    call = re.compile(r"\bscheduler_->set_smem_wb_offset\s*\(").search(code, start.end())
    if not call:
        raise MissingConstant(f"{rel}: scheduler_->set_smem_wb_offset( not found")
    close = _match_brace(code, call.end() - 1, "(", ")")
    semi = code.index(";", close)
    block = code[start.start():semi + 1]
    # The block is pasted as written; `config`, `ldst_` and `scheduler_` are
    # bound to stand-ins carrying only what it reads and writes.
    return _snippet_ldst_agen(repo) + f"""
struct SmemOffsets {{
    uint32_t wb = 0;
    uint32_t pop = 0;
    void set_smem_wb_offset(uint32_t w, uint32_t p) {{ wb = w; pop = p; }}
}};
inline SmemOffsets smem_offsets(const SimConfig& config) {{
    const LdstAgen ldst_unit = ldst_agen(config);
    const LdstAgen* ldst_ = &ldst_unit;
    SmemOffsets offsets;
    SmemOffsets* scheduler_ = &offsets;
    {block}
    return offsets;
}}
"""


SNIPPETS = {
    "tensor_schedule": _snippet_tensor_schedule,
    "tensor_move": _snippet_tensor_move,
    "ldst_agen": _snippet_ldst_agen,
    "smem_offsets": _snippet_smem_offsets,
}

# Snippets that define the same names cannot appear in one probe together;
# `smem_offsets` carries `ldst_agen` inside it.
_SNIPPET_SUBSUMES = {"smem_offsets": {"ldst_agen"}}


H_CONFIG = "gpu_sim/config.h"
H_TYPES = "gpu_sim/types.h"
H_EXEC = "gpu_sim/timing/execution_unit.h"
H_SCHED = "gpu_sim/timing/warp_scheduler.h"
H_SCOREBOARD = "gpu_sim/timing/scoreboard.h"
H_SFU = "gpu_sim/sfu_descriptor.h"

F_CONFIG = "sim/include/gpu_sim/config.h"
F_TYPES = "sim/include/gpu_sim/types.h"
F_EXEC = "sim/include/gpu_sim/timing/execution_unit.h"
F_SCHED = "sim/include/gpu_sim/timing/warp_scheduler.h"
F_SCOREBOARD = "sim/include/gpu_sim/timing/scoreboard.h"
F_SFU = "sim/include/gpu_sim/sfu_descriptor.h"
F_LDST = "sim/include/gpu_sim/timing/ldst_unit.h"
F_TENSOR_CPP = "sim/src/timing/tensor_unit.cpp"
F_TIMING_CPP = "sim/src/timing/timing_model.cpp"


@dataclass
class Pair:
    """`sim` is a C++ expression (inside `namespace gpu_sim`, with `cfg` a
    default `SimConfig` and snippet helpers under `probe::`); `sim_at` is the
    file and regex that locate its definition; `rtl` is `scope::NAME`. The
    pair holds when sim == rtl + offset."""
    name: str
    sim: str
    sim_at: tuple
    rtl: str
    offset: int = 0
    note: str = ""
    headers: tuple = (H_CONFIG,)
    snippets: tuple = ()


@dataclass
class EnumPair:
    """Every enumerator of the RTL enum `rtl` (named `rtl_prefix` + X) pairs
    with `sim_enum::X`, value for value, and each side must name the same
    enumerators."""
    name: str
    sim_enum: str
    sim_at: tuple
    rtl: str
    rtl_prefix: str
    headers: tuple = ()
    note: str = ""


def _wb_live(unit):
    return (f"compute_issue_to_writeback_offset(ExecUnit::{unit}, cfg.multiply_pipeline_stages, "
            f"cfg.num_multiply_lanes, cfg.num_sfu_lanes)")


def _cfg(field_name, rtl, name=None, note=""):
    return Pair(name or f"cfg.{field_name}", f"cfg.{field_name}",
                (F_CONFIG, rf"\b{field_name}\s*=(?!=)"), rtl, note=note)


_OUTSTANDING = ("std::numeric_limits<std::remove_cv_t<std::remove_reference_t<"
                "decltype(ScoreboardBits{{}}.{0}[0])>>>::digits")

PAIRS = [
    # Writeback offsets, as the live scheduler computes them from SimConfig.
    Pair("wb_off_alu", _wb_live("ALU"), (F_EXEC, r"case\s+ExecUnit::ALU\s*:"),
         "issue_pkg::WB_OFF_ALU", headers=(H_CONFIG, H_EXEC)),
    Pair("wb_off_multiply", _wb_live("MULTIPLY"), (F_EXEC, r"case\s+ExecUnit::MULTIPLY\s*:"),
         "issue_pkg::WB_OFF_MULTIPLY", headers=(H_CONFIG, H_EXEC)),
    Pair("wb_off_sfu", _wb_live("SFU"), (F_EXEC, r"case\s+ExecUnit::SFU\s*:"),
         "issue_pkg::WB_OFF_SFU", headers=(H_CONFIG, H_EXEC)),
    Pair("wb_off_divide", _wb_live("DIVIDE"), (F_EXEC, r"case\s+ExecUnit::DIVIDE\s*:"),
         "issue_pkg::WB_OFF_DIVIDE", headers=(H_CONFIG, H_EXEC)),
    # The compile-time default table the tests bind.
    Pair("wb_off_alu_default_table", "kIssueToWritebackOffset[exec_unit_index(ExecUnit::ALU)]",
         (F_EXEC, r"\bkIssueToWritebackOffset\s*=(?!=)"), "issue_pkg::WB_OFF_ALU",
         headers=(H_EXEC,)),
    Pair("wb_off_multiply_default_table",
         "kIssueToWritebackOffset[exec_unit_index(ExecUnit::MULTIPLY)]",
         (F_EXEC, r"\bkIssueToWritebackOffset\s*=(?!=)"), "issue_pkg::WB_OFF_MULTIPLY",
         headers=(H_EXEC,)),
    Pair("wb_off_sfu_default_table", "kIssueToWritebackOffset[exec_unit_index(ExecUnit::SFU)]",
         (F_EXEC, r"\bkIssueToWritebackOffset\s*=(?!=)"), "issue_pkg::WB_OFF_SFU",
         headers=(H_EXEC,)),
    Pair("wb_off_divide_default_table",
         "kIssueToWritebackOffset[exec_unit_index(ExecUnit::DIVIDE)]",
         (F_EXEC, r"\bkIssueToWritebackOffset\s*=(?!=)"), "issue_pkg::WB_OFF_DIVIDE",
         headers=(H_EXEC,)),
    Pair("bitmap_len",
         "compute_writeback_bitmap_len(cfg.multiply_pipeline_stages, cfg.num_multiply_lanes, "
         "cfg.num_sfu_lanes)",
         (F_EXEC, r"\bcompute_writeback_bitmap_len\s*\("), "issue_pkg::BITMAP_LEN",
         headers=(H_CONFIG, H_EXEC)),
    Pair("bitmap_len_default", "kWritebackBitmapLen",
         (F_EXEC, r"\bkWritebackBitmapLen\s*=(?!=)"), "issue_pkg::BITMAP_LEN",
         headers=(H_EXEC,)),
    # Scratchpad-load reservation.
    Pair("shld_wb_offset", "probe::smem_offsets(cfg).wb",
         (F_TIMING_CPP, r"\bset_smem_wb_offset\s*\("), "issue_pkg::WB_OFF_SHLD",
         snippets=("smem_offsets",)),
    Pair("shld_pop_offset", "probe::smem_offsets(cfg).pop",
         (F_TIMING_CPP, r"\bsmem_pop_offset\s*=(?!=)"), "issue_pkg::POP_OFF_SHLD",
         snippets=("smem_offsets",)),
    # Issue spacing.
    Pair("spacing_multiply", "compute_multiply_drain_groups(cfg.num_multiply_lanes)",
         (F_EXEC, r"\bcompute_multiply_drain_groups\s*\("), "issue_pkg::SPACING_MULTIPLY",
         headers=(H_CONFIG, H_EXEC)),
    Pair("spacing_sfu", "compute_sfu_occupancy(cfg.num_sfu_lanes)",
         (F_EXEC, r"\bcompute_sfu_occupancy\s*\("), "issue_pkg::SPACING_SFU",
         headers=(H_CONFIG, H_EXEC)),
    Pair("spacing_ldst", "probe::ldst_agen(cfg).current_addr_gen_latency()",
         (F_LDST, r"\bcurrent_addr_gen_latency\s*\("), "issue_pkg::SPACING_LDST",
         snippets=("ldst_agen",)),
    Pair("div_travel_window", "WarpScheduler::kDivideTravelWindow",
         (F_SCHED, r"\bkDivideTravelWindow\s*=(?!=)"), "issue_pkg::DIV_TRAVEL_WINDOW",
         headers=(H_SCHED,)),
    # Outstanding-counter width.
    Pair("outstanding_tensor_width", _OUTSTANDING.format("outstanding_tensor"),
         (F_SCOREBOARD, r"\boutstanding_tensor\s*\["), "issue_pkg::OUTSTANDING_W",
         headers=(H_SCOREBOARD,)),
    Pair("outstanding_copy_width", _OUTSTANDING.format("outstanding_copy"),
         (F_SCOREBOARD, r"\boutstanding_copy\s*\["), "issue_pkg::OUTSTANDING_W",
         headers=(H_SCOREBOARD,)),
    Pair("outstanding_lsu_width", _OUTSTANDING.format("outstanding_lsu"),
         (F_SCOREBOARD, r"\boutstanding_lsu\s*\["), "issue_pkg::OUTSTANDING_W",
         headers=(H_SCOREBOARD,)),
    # Divide unit.
    Pair("div_lanes", "kNumDivideLanes", (F_EXEC, r"\bkNumDivideLanes\s*=(?!=)"),
         "dispatch_pkg::DIV_LANES", headers=(H_EXEC,)),
    Pair("div_groups", "kDivideLaneGroups", (F_EXEC, r"\bkDivideLaneGroups\s*=(?!=)"),
         "dispatch_pkg::DIV_GROUPS", headers=(H_EXEC,)),
    Pair("div_max_iter", "kDivideLatency", (F_EXEC, r"\bkDivideLatency\s*=(?!=)"),
         "dispatch_pkg::DIV_MAX_ITER", headers=(H_EXEC,)),
    Pair("div_worst_compute", "kDivideWorstCompute",
         (F_EXEC, r"\bkDivideWorstCompute\s*=(?!=)"), "dispatch_pkg::DIV_WC_COMPUTE",
         headers=(H_EXEC,)),
    # SFU.
    _cfg("num_sfu_lanes", "dispatch_pkg::SFU_LANES"),
    Pair("sfu_lanes_default", "kNumSfuLanes", (F_EXEC, r"\bkNumSfuLanes\s*=(?!=)"),
         "dispatch_pkg::SFU_LANES", headers=(H_EXEC,)),
    Pair("sfu_pipe_depth", "sfu::SFU_PIPE_DEPTH", (F_SFU, r"\bSFU_PIPE_DEPTH\s*=(?!=)"),
         "dispatch_pkg::SFU_PIPE_DEPTH", headers=(H_SFU,)),
    Pair("sfu_groups", "compute_sfu_drain_groups(cfg.num_sfu_lanes)",
         (F_EXEC, r"\bcompute_sfu_drain_groups\s*\("), "dispatch_pkg::SFU_GROUPS",
         headers=(H_CONFIG, H_EXEC)),
    Pair("sfu_occupancy", "compute_sfu_occupancy(cfg.num_sfu_lanes)",
         (F_EXEC, r"\bcompute_sfu_occupancy\s*\("), "dispatch_pkg::SFU_OCCUPANCY",
         headers=(H_CONFIG, H_EXEC)),
    # Warp geometry.
    Pair("max_warps_issue", "MAX_WARPS", (F_TYPES, r"\bMAX_WARPS\s*=(?!=)"),
         "issue_pkg::NUM_WARPS", headers=(H_TYPES,)),
    Pair("max_warps_dispatch", "MAX_WARPS", (F_TYPES, r"\bMAX_WARPS\s*=(?!=)"),
         "dispatch_pkg::NUM_WARPS", headers=(H_TYPES,)),
    Pair("max_warps_tensor", "MAX_WARPS", (F_TYPES, r"\bMAX_WARPS\s*=(?!=)"),
         "tensor_pkg::MAX_WARPS", headers=(H_TYPES,)),
    Pair("max_warps_lsu", "MAX_WARPS", (F_TYPES, r"\bMAX_WARPS\s*=(?!=)"),
         "lsu_pkg::NUM_WARPS", headers=(H_TYPES,)),
    Pair("warp_size_dispatch", "WARP_SIZE", (F_TYPES, r"\bWARP_SIZE\s*=(?!=)"),
         "dispatch_pkg::LANES", headers=(H_TYPES,)),
    Pair("warp_size_smem", "WARP_SIZE", (F_TYPES, r"\bWARP_SIZE\s*=(?!=)"),
         "smem_pkg::LANES", headers=(H_TYPES,)),
    Pair("warp_size_lsu", "WARP_SIZE", (F_TYPES, r"\bWARP_SIZE\s*=(?!=)"),
         "lsu_pkg::LANES", headers=(H_TYPES,)),
    Pair("num_regs_issue", "NUM_REGS", (F_TYPES, r"\bNUM_REGS\s*=(?!=)"),
         "issue_pkg::NUM_REGS", headers=(H_TYPES,)),
    Pair("num_regs_dispatch", "NUM_REGS", (F_TYPES, r"\bNUM_REGS\s*=(?!=)"),
         "dispatch_pkg::NUM_REGS", headers=(H_TYPES,)),
    # Tensor core.
    _cfg("tensor_array_dim", "tensor_pkg::TENSOR_ARRAY_DIM"),
    Pair("tensor_array_dim_types", "TENSOR_ARRAY_DIM", (F_TYPES, r"\bTENSOR_ARRAY_DIM\s*=(?!=)"),
         "tensor_pkg::TENSOR_ARRAY_DIM", headers=(H_TYPES,)),
    _cfg("tensor_mac_pipeline_depth", "tensor_pkg::TENSOR_MAC_PIPE"),
    _cfg("tensor_array_input_stage_depth", "tensor_pkg::TENSOR_ARRAY_IN_STAGE"),
    _cfg("tensor_sum_pipeline_depth", "tensor_pkg::TENSOR_SUM_PIPE"),
    _cfg("tmem_rmw_pipeline_depth", "tensor_pkg::TMEM_RMW_PIPE"),
    Pair("tensor_array_latency", "probe::tensor_schedule(cfg).array_latency()",
         (F_TENSOR_CPP, r"\bTensorUnit::array_latency\s*\("), "tensor_pkg::TENSOR_ARRAY_LAT",
         snippets=("tensor_schedule",)),
    Pair("tmma_completion", "probe::tensor_schedule(cfg).tmma_completion_offset()",
         (F_TENSOR_CPP, r"\bTensorUnit::tmma_completion_offset\s*\("),
         "tensor_pkg::TENSOR_TMMA_LAT", snippets=("tensor_schedule",)),
    Pair("move_latency", "probe::kMoveCompletionOffset",
         (F_TENSOR_CPP, r"\bkMoveCompletionOffset\s*=(?!=)"), "tensor_pkg::TENSOR_MOVE_LAT",
         offset=1, snippets=("tensor_move",),
         note="different anchors: TENSOR_MOVE_LAT is a single-cycle move's chain point "
              "(S+1); kMoveCompletionOffset is its completion (S+2), one cycle later"),
    _cfg("tensor_stage_readout_depth", "tensor_pkg::TENSOR_RD_LEAD"),
    _cfg("tensor_stage_pair_slots", "tensor_pkg::TENSOR_STAGE_PAIR_SLOTS"),
    _cfg("tensor_fifo_depth", "tensor_pkg::TENSOR_FIFO_DEPTH"),
    _cfg("tmem_rows", "tensor_pkg::TMEM_ROWS"),
    Pair("tmem_cols", "TMEM_BANKS", (F_TYPES, r"\bTMEM_BANKS\s*=(?!=)"),
         "tensor_pkg::TMEM_COLS", headers=(H_TYPES,)),
    # Scratchpad.
    _cfg("shared_mem_banks", "smem_pkg::BANKS"),
    _cfg("shared_mem_banks", "tensor_pkg::SMEM_BANKS", name="cfg.shared_mem_banks (tensor_pkg)"),
    _cfg("shared_mem_size_words", "smem_pkg::SIZE_WORDS"),
    _cfg("shared_mem_size_words", "tensor_pkg::SMEM_SIZE_WORDS",
         name="cfg.shared_mem_size_words (tensor_pkg)"),
    _cfg("shared_mem_fifo_depth", "smem_pkg::FIFO_DEPTH"),
    # The scheduler's occupancy caps, restated in issue_pkg beside their producers.
    _cfg("addr_gen_fifo_depth", "issue_pkg::LDST_FIFO_ENTRIES"),
    _cfg("shared_mem_fifo_depth", "issue_pkg::SMEM_FIFO_DEPTH",
         name="cfg.shared_mem_fifo_depth (issue_pkg)"),
    _cfg("tensor_fifo_depth", "issue_pkg::TENSOR_FIFO_DEPTH",
         name="cfg.tensor_fifo_depth (issue_pkg)"),
    _cfg("copy_fifo_depth", "issue_pkg::COPY_FIFO_DEPTH"),
    # Memory system.
    _cfg("cache_line_size_bytes", "lsu_pkg::LINE_BYTES"),
    _cfg("num_mshrs", "lsu_pkg::NUM_MSHRS"),
    _cfg("copy_engine_max_inflight", "lsu_pkg::COPY_MAX_INFLIGHT"),
    _cfg("write_buffer_depth", "lsu_pkg::WRITE_Q_DEPTH"),
    Pair("line_beats", "cfg.cache_line_size_bytes / cfg.dramsim3_bytes_per_burst",
         (F_CONFIG, r"\bdramsim3_bytes_per_burst\s*=(?!=)"), "lsu_pkg::LINE_BEATS"),
    Pair("mem_read_id_bits", "SimConfig::kMemReadIdBits",
         (F_CONFIG, r"\bkMemReadIdBits\s*=(?!=)"), "lsu_pkg::MEM_ID_W"),
    # Per-SM memory link.
    _cfg("soc_link_stages", "soc_top::LINK_STAGES"),
    _cfg("soc_link_fifo_depth", "soc_top::LINK_FIFO_DEPTH"),
    _cfg("soc_link_stop_at", "soc_top::LINK_STOP_AT"),
]

ENUM_PAIRS = [
    EnumPair("issue_outcome", "SchedulerIssueOutcome",
             (F_SCHED, r"\benum\s+class\s+SchedulerIssueOutcome\b"),
             "issue_pkg::issue_outcome_e", "ISO_", headers=(H_SCHED,)),
]


def _locate(repo, at):
    rel, pattern = at
    code = _read_code(repo, rel)
    m = re.search(pattern, code)
    if not m:
        raise MissingConstant(f"/{pattern}/ not found in {rel}")
    # A pattern with a group locates the group (an enumerator inside its
    # enum body); otherwise the whole match.
    return f"{rel}:{_line_of(code, m.start(1) if m.re.groups else m.start())}"


def sim_enum_members(repo, at, enum_name):
    rel, _ = at
    code = _read_code(repo, rel)
    m = re.search(rf"\benum\s+class\s+{enum_name}\b[^{{;]*\{{", code)
    if not m:
        raise MissingConstant(f"enum class {enum_name} not found in {rel}")
    close = _match_brace(code, m.end() - 1)
    members = []
    pos = m.end()
    for raw in code[m.end():close].split(","):
        item = raw.strip()
        if item:
            name = re.match(r"[A-Za-z_]\w*", item).group(0)
            off = code.index(name, pos)
            members.append((name, f"{rel}:{_line_of(code, off)}"))
        pos += len(raw) + 1
    return members


def expand_enum_pairs(enum_pairs, reader, repo):
    """Expand each `EnumPair` into one `Pair` per enumerator. Returns
    (pairs, problems) where a problem is (name, message) for an enumerator
    one side names and the other does not, or an enum that is missing."""
    pairs = []
    problems = []
    for ep in enum_pairs:
        try:
            rtl_items, _ = reader.enum(ep.rtl)
            sim_items = sim_enum_members(repo, ep.sim_at, ep.sim_enum)
        except (MissingConstant, EvalError) as exc:
            problems.append((ep.name, str(exc)))
            continue
        sim_names = {n for n, _ in sim_items}
        rtl_names = set()
        rtl_scope, rtl_type = ep.rtl.split("::", 1)
        for item, _, _ in rtl_items:
            if not item.startswith(ep.rtl_prefix):
                problems.append((f"{ep.name}.{item}",
                                 f"{ep.rtl} enumerator {item} lacks the prefix {ep.rtl_prefix}"))
                continue
            member = item[len(ep.rtl_prefix):]
            rtl_names.add(member)
            if member not in sim_names:
                problems.append((f"{ep.name}.{member}",
                                 f"{ep.rtl}::{item} has no {ep.sim_enum}::{member}"))
                continue
            pairs.append(Pair(
                f"{ep.name}.{member}",
                f"static_cast<long long>({ep.sim_enum}::{member})",
                (ep.sim_at[0], rf"\benum\s+class\s+{ep.sim_enum}\b[^{{;]*\{{[^}}]*?\b({member})\b"),
                f"{rtl_scope}::{item}", headers=ep.headers))
        for member, loc in sim_items:
            if member not in rtl_names:
                problems.append((f"{ep.name}.{member}",
                                 f"{ep.sim_enum}::{member} ({loc}) has no "
                                 f"{ep.rtl_prefix}{member} in {ep.rtl}"))
    return pairs, problems


class EnumAwareReader(SvReader):
    """An `SvReader` that also resolves `scope::ENUMERATOR` for the enum
    items of every enum in that scope (what `expand_enum_pairs` emits)."""

    def constant(self, qualified):
        try:
            return super().constant(qualified)
        except MissingConstant:
            scope, name, path = self._split(qualified)
            _, enums = self._parse(path)
            for (escope, etype), items in enums.items():
                if escope != scope:
                    continue
                for item, _, line in items:
                    if item == name:
                        values, _ = self.enum(f"{scope}::{etype}")
                        value = dict((n, v) for n, v, _ in values)[name]
                        return SvConstant(scope, name, str(value), path, line)
            raise


def _probe_source(pairs, repo):
    headers = []
    snippet_ids = []
    for p in pairs:
        for h in p.headers:
            if h not in headers:
                headers.append(h)
        for s in p.snippets:
            if s not in snippet_ids:
                snippet_ids.append(s)
    if H_CONFIG not in headers:
        headers.insert(0, H_CONFIG)
    covered = set()
    for s in snippet_ids:
        covered |= _SNIPPET_SUBSUMES.get(s, set())
    snippet_text = "".join(SNIPPETS[s](repo) for s in snippet_ids if s not in covered)
    lines = ["#include <cstdio>", "#include <limits>", "#include <type_traits>"]
    lines += [f'#include "{h}"' for h in headers]
    lines += ["namespace gpu_sim {", "namespace probe {", snippet_text, "}  // namespace probe",
              "inline void print_values() {", "    const SimConfig cfg{};", "    (void)cfg;"]
    for i, p in enumerate(pairs):
        lines.append(f'    std::printf("%d=%lld\\n", {i}, static_cast<long long>({p.sim}));')
    lines += ["}", "}  // namespace gpu_sim", "int main() { gpu_sim::print_values(); return 0; }"]
    return "\n".join(lines) + "\n"


class ProbeBuildError(RuntimeError):
    pass


# config.cpp's field table holds the validators, which call into these two
# units; section GC keeps only the functions those validators reach.
PROBE_LINK_SOURCES = (
    "sim/src/config.cpp",
    "sim/src/timing/mem_port_link.cpp",
    "sim/src/timing/hbm_f2.cpp",
)


def _compile_and_run(pairs, repo, work_dir, cxx, tag):
    src = os.path.join(work_dir, f"probe_{tag}.cpp")
    exe = os.path.join(work_dir, f"probe_{tag}")
    with open(src, "w", encoding="utf-8") as f:
        f.write(_probe_source(pairs, repo))
    cmd = [cxx, "-std=c++17", "-O0", "-w", "-ffunction-sections", "-fdata-sections",
           "-Wl,--gc-sections", "-I", os.path.join(repo, "sim", "include"), src]
    cmd += [os.path.join(repo, rel) for rel in PROBE_LINK_SOURCES]
    cmd += ["-o", exe]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise ProbeBuildError(proc.stderr)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPU_SIM_")}
    run = subprocess.run([exe], capture_output=True, text=True, timeout=60, env=env)
    if run.returncode != 0:
        raise ProbeBuildError(f"probe exited {run.returncode}: {run.stderr}")
    values = {}
    for line in run.stdout.splitlines():
        idx, val = line.split("=", 1)
        values[pairs[int(idx)].name] = int(val)
    return values


def _first_error(stderr):
    for line in stderr.splitlines():
        if "error" in line:
            return line.strip()
    return stderr.strip().splitlines()[0] if stderr.strip() else "compile failed"


# Probe builds allowed in all: isolating one broken pair among 84 takes at
# most 15, so a broken tree costs a bounded number of compiles.
MAX_PROBE_BUILDS = 24


def sim_values(pairs, repo=REPO, work_dir=None, cxx=None):
    """Return ({pair name: value}, {pair name: problem}) from the probe.

    One probe holds every pair. If it does not build, the pairs are halved
    until each failing build is one pair, so the ones that fail are named (a
    renamed symbol or a snippet that no longer matches) and the rest still
    report their values. At most MAX_PROBE_BUILDS probes are built; a pair
    left unisolated then is reported as not built."""
    cxx = cxx or os.environ.get("CXX") or "c++"
    if shutil.which(cxx) is None:
        raise ProbeBuildError(f"no C++ compiler: {cxx!r} is not on PATH")
    own_dir = work_dir is None
    work_dir = work_dir or tempfile.mkdtemp(prefix="sim_rtl_constants_")
    os.makedirs(work_dir, exist_ok=True)
    problems = {}
    try:
        ready = []
        for p in pairs:
            try:
                for s in p.snippets:
                    SNIPPETS[s](repo)
                ready.append(p)
            except MissingConstant as exc:
                problems[p.name] = str(exc)
        try:
            return _compile_and_run(ready, repo, work_dir, cxx, "all"), problems
        except ProbeBuildError as exc:
            first_error = _first_error(str(exc))
        values = {}
        builds = [1]

        def isolate(group, known_error):
            """Build `group`, halving it on failure. `known_error` is set when
            a build of exactly this group is known to fail with it. Returns
            True when the group built."""
            error = known_error
            if error is None:
                if builds[0] >= MAX_PROBE_BUILDS:
                    for p in group:
                        problems[p.name] = (f"not built: {MAX_PROBE_BUILDS} probes did not "
                                            f"isolate it; first error: {first_error}")
                    return False
                builds[0] += 1
                try:
                    values.update(_compile_and_run(group, repo, work_dir, cxx, f"b{builds[0]}"))
                    return True
                except ProbeBuildError as exc:
                    error = str(exc)
            if len(group) == 1:
                problems[group[0].name] = (f"`{group[0].sim}` does not compile: "
                                           f"{_first_error(error)}")
                return False
            mid = len(group) // 2
            # The whole group failed: if its first half builds, the second
            # half fails with the same error and needs no build of its own.
            left_built = isolate(group[:mid], None)
            isolate(group[mid:], error if left_built else None)
            return False

        isolate(ready, first_error)
        return values, problems
    finally:
        if own_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Comparison and report
# ---------------------------------------------------------------------------

@dataclass
class Result:
    status: str  # "ok", "MISMATCH" or "MISSING"
    name: str
    text: str


def compare(pairs, reader, values, sim_problems, repo=REPO, extra_problems=()):
    """Compare each pair; `values` / `sim_problems` are what `sim_values`
    returned. Returns a list of `Result`."""
    results = []
    for p in pairs:
        problems = []
        sim_loc = rtl_loc = None
        rtl_value = None
        try:
            sim_loc = _locate(repo, p.sim_at)
        except MissingConstant as exc:
            problems.append(f"sim: {exc}")
        if p.name in sim_problems:
            problems.append(f"sim: {sim_problems[p.name]}")
        elif p.name not in values:
            problems.append("sim: no value")
        try:
            entry = reader.constant(p.rtl)
            rtl_loc = f"{_rel(entry.path, repo)}:{entry.line}"
            rtl_value = reader.value(p.rtl)
        except (MissingConstant, EvalError) as exc:
            problems.append(f"rtl: {exc}")
        if problems:
            results.append(Result("MISSING", p.name, "; ".join(problems)))
            continue
        sim_value = values[p.name]
        relation = "" if p.offset == 0 else f" (expected sim == rtl {p.offset:+d})"
        status = "ok" if sim_value == rtl_value + p.offset else "MISMATCH"
        results.append(Result(status, p.name,
                              f"sim {p.sim} = {sim_value} [{sim_loc}]; "
                              f"rtl {p.rtl} = {rtl_value} [{rtl_loc}]{relation}"))
    for name, msg in extra_problems:
        results.append(Result("MISSING", name, msg))
    return results


def format_results(results):
    lines = [f"{r.status:<8} {r.name}: {r.text}" for r in results]
    bad = sum(r.status != "ok" for r in results)
    lines.append(f"\n{len(results) - bad}/{len(results)} pairs ok")
    return "\n".join(lines)


def format_table(pairs, enum_pairs):
    lines = []
    for p in pairs:
        rel = "sim == rtl" if p.offset == 0 else f"sim == rtl {p.offset:+d}"
        line = f"{p.name}\n    sim:      {p.sim}   ({p.sim_at[0]})\n    rtl:      {p.rtl}\n" \
               f"    relation: {rel}"
        if p.note:
            line += f"\n    note:     {p.note}"
        lines.append(line)
    for ep in enum_pairs:
        lines.append(f"{ep.name}\n    sim:      {ep.sim_enum}::X   ({ep.sim_at[0]})\n"
                     f"    rtl:      {ep.rtl} {ep.rtl_prefix}X\n"
                     f"    relation: every enumerator, value for value, same set on both sides")
    return "\n".join(lines)


def run_check(repo=REPO, work_dir=None, cxx=None, pairs=None, enum_pairs=None):
    pairs = list(PAIRS if pairs is None else pairs)
    enum_pairs = ENUM_PAIRS if enum_pairs is None else enum_pairs
    reader = EnumAwareReader([os.path.join(repo, "rtl", "core")], repo)
    enum_expanded, enum_problems = expand_enum_pairs(enum_pairs, reader, repo)
    pairs += enum_expanded
    values, sim_problems = sim_values(pairs, repo, work_dir, cxx)
    return compare(pairs, reader, values, sim_problems, repo, enum_problems)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the pair table and exit")
    ap.add_argument("--repo", default=REPO, help="repository root (default: this checkout)")
    ap.add_argument("--work-dir", help="directory for the probe program (default: a temp dir)")
    ap.add_argument("--cxx", help="C++ compiler (default: $CXX, else c++)")
    args = ap.parse_args(argv)
    if args.list:
        print(format_table(PAIRS, ENUM_PAIRS))
        return 0
    try:
        results = run_check(args.repo, args.work_dir, args.cxx)
    except ProbeBuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_results(results))
    return 1 if any(r.status != "ok" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
