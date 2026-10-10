#!/usr/bin/env python3
"""Spill-interleave pass over RISC-V gcc `-S` output (kernel_cc kernels).

This is a textual, stdlib-only pass over the assembly gcc emits for kernel_cc
kernels (gcc 13.2, `-march=rv32im_zicsr -mabi=ilp32`, the `AddGpuKernel.cmake`
flag set plus `-fno-jump-tables -fno-optimize-sibling-calls`). It runs BETWEEN
the compile and the divergence pass:

    compile -S  ->  spill_interleave_pass.py  ->  divergence_pass.py  ->  as/ld

Problem it solves
-----------------
kernel_cc kernels get a per-lane stack 1 KB apart (`crt0.S`). Every
compiler-emitted stack access (`sw/lw reg, off(sp)`) executed by a 32-lane
warp touches 32 cache lines 1 KB apart, and stores write-allocate each line.
One residual spill on a hot path costs more DRAM traffic than an entire
staging pass.

Idea
----
Reinterpret each warp's existing 32 KB stack block as an INTERLEAVED arena:
virtual stack word `k` of lane `l` (warp `w`) lives at

    phys(w, k, l) = T_w - w*1024 - (k+1)*128 + l*4    T_w = __stack_top - w*32768

All 32 lanes' copies of the same slot form ONE 128-byte line, so a uniform
spill becomes a 1-line coalesced access instead of a 32-line scatter. The
extra -w*1024 is a per-warp set-skew: the 32768 B warp stride is congruent to
0 mod the direct-mapped L1 set span, so without it every warp's copy of slot k
aliases to the same set; the 1024 B skew moves each warp's frame to disjoint
sets. `w` is the SM-global warp index (sm_id*num_warps + warp_id) for both the
block and the skew, so the skew is monotone across SM boundaries and no two
arenas overlap. It is applied by crt0's tp init; the tp-relative rewrite rules
below are unaffected.

`sp` remains a *virtual* stack pointer (dead reckoning only, never
dereferenced after the rewrite). A reserved register `tp` carries the
physical address of the word at virtual `sp` for this lane; `gp` is a
permanent scratch. Both are RISC-V fixed registers gcc never allocates, and
this freestanding target uses neither (crt0 sets neither; the linker defines
no `__global_pointer$`, so gp-relaxation is inert).

Rewrite rules (invariant: `tp` = phys address of the word at current `sp`)
-------------------------------------------------------------------------
For an access `OP r, off(sp)` (off >= 0), let `N = (off>>2)*128 + (off&3)`:
  * N <= 2047:  `OP r, N(tp)`
  * else:       `li gp, N` ; `add gp, gp, tp` ; `OP r, 0(gp)`
  (always `gp` as scratch -- never the load's own rd; that breaks for rd=x0
  and buys nothing.)
For `addi sp, sp, IMM` (sp,sp form only): keep it, then append the tp mirror
`Δtp = IMM*32` (moving sp down IMM bytes moves the physical cursor down
(IMM/4)*128 = IMM*32):
  * IMM*32 fits imm12:  `addi tp, tp, IMM*32`
  * else:               `li gp, IMM*32` ; `add tp, tp, gp`

crt0 initialises `tp = __stack_top - gwarp*32768 - gwarp*1024 - 128 +
lane_id*4` unconditionally (harmless if the pass bails; see `crt0.S`).

The mapping is a pure function of the virtual address, so cross-function
relationships survive transparently (stack-passed args, callee-saved saves):
both sides swizzle identically through the shared tp bookkeeping. No call-site
special-casing is needed.

Safety -- bail conditions (ALL-OR-NOTHING per translation unit)
--------------------------------------------------------------
The rewrite is sound only for frame slots whose address is never TAKEN (a raw
pointer into an interleaved frame would step into a neighbouring lane's
words). If ANY function fails, the ENTIRE file is left byte-identical with a
prominent stderr warning (mixed swizzled/raw addressing over the same block
would alias). Bail on any of:

  * `sp` used anywhere other than a memory-access base `off(sp)` in
    {lw,sw,lh,lhu,lb,lbu,sh,sb} or `addi sp, sp, imm`. This catches
    `addi rd, sp, imm` (address taken / frame pointer), `mv rd, sp`,
    `sub sp, sp, rN` (dynamic frame), sp as an ALU source, `sw sp, ...`
    (frame-pointer spill), `lw sp, ...` (sp reloaded from memory), etc.
  * a stack access with a negative offset, or an `(sp)`-based op outside the
    listed set (any atomic/float -- shouldn't exist on rv32im).
  * any parse ambiguity: when unsure, bail. Correctness over coverage.

Additional HARD ERROR (not a bail -- today this is silent corruption):
statically bound the worst-case virtual stack depth and error if it exceeds
STACK_PER_LANE (1024 B). The call graph is built from direct `call`/`jal`
targets; the bound is the max-chain sum of frame sizes (each function's
prologue `addi sp,sp,-N`). An indirect call (`jalr` used as a call) falls
back to the sum of all frames; detected recursion skips the check with a
warning.

CLI
---
  * default: bail-to-unchanged with a warning on stderr.
  * `--require`: exit non-zero on bail instead of copying through (for
    kernels where interleaving is load-bearing).

Notes
-----
  * rv32im (`-march=rv32im`) emits no compressed instructions and no FP.
  * `.cfi_*` directives referencing sp are unwind metadata (no unwinder
    exists); none are emitted under this flag set.
  * The rewrite adds straight-line instructions only; it never alters the CFG,
    so the downstream divergence pass sees plain ALU/mem ops.
  * Divergence-mask semantics are unchanged: an inactive lane neither wrote
    nor reads its interleaved copy, exactly as with the contiguous stack.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ── Rewrite parameters ─────────────────────────────────────────────────
LANE_STRIDE = 4            # bytes between adjacent lanes' copies of a slot
WORD_LINE_STRIDE = 128     # bytes between adjacent virtual words (one line)
FRAME_TP_SCALE = 32        # Δtp per byte of sp adjustment (= 128/4)
STACK_PER_LANE = 1024      # virtual bytes per lane (matches crt0 / .ld)
IMM12_MIN, IMM12_MAX = -2048, 2047

# Memory-access mnemonics whose base may legitimately be sp (the rewrite set).
ACCESS_OPS = frozenset({"lw", "sw", "lh", "lhu", "lb", "lbu", "sh", "sb"})

# ── Line lexing (mirrors divergence_pass.py conventions) ───────────────
LABEL_RE = re.compile(r"^\s*([.$\w]+):\s*(.*)$")
TYPE_FUNC_RE = re.compile(r"^\s*\.type\s+([.$\w]+)\s*,\s*@function\b")
SIZE_RE = re.compile(r"^\s*\.size\s+([.$\w]+)\s*,")
# A constant sp-relative memory operand: `off(sp)`, `(sp)`. Only the ABI name
# `sp` is matched -- gcc under -mabi=ilp32 always emits ABI names, so the hex
# literals in `.insn` operands (e.g. the `0x2` in `.insn i 0x0b, 0x2, ...`)
# never masquerade as x2/sp.
SP_MEM_RE = re.compile(r"^(-?\d+)?\(sp\)$")
# Word-boundary `sp` register token (for the disallowed-use bail scan).
SP_TOKEN_RE = re.compile(r"\bsp\b")


class PassError(Exception):
    """A hard static-check failure (non-zero exit with a message)."""


class BailOut(Exception):
    """A per-file bail: the whole translation unit is left unchanged."""


# ── Line helpers ───────────────────────────────────────────────────────


def _mnemonic(text: str) -> str:
    """Leading mnemonic of a body line, or '' for a directive/comment/blank.
    `.insn` and other `.`-directives are opaque (return '')."""
    s = text.strip()
    if not s or s.startswith("#") or s.startswith("."):
        return ""
    return s.split()[0]


def _operands(text: str) -> list[str]:
    """Comma-separated operands following the mnemonic."""
    s = text.strip()
    parts = s.split(None, 1)
    if len(parts) < 2:
        return []
    return [op.strip() for op in parts[1].split(",")]


def _is_insn_directive(text: str) -> bool:
    return text.strip().startswith(".insn")


def _sp_mem_offset(operand: str) -> int | None:
    """Return the byte offset for a constant `off(sp)` memory operand, or None
    if the operand is not sp-based."""
    m = SP_MEM_RE.match(operand.strip())
    if not m:
        return None
    return int(m.group(1)) if m.group(1) else 0


def _fits_imm12(value: int) -> bool:
    return IMM12_MIN <= value <= IMM12_MAX


# ── Per-line rewrite ───────────────────────────────────────────────────


def _rewrite_access(mn: str, reg: str, offset: int) -> list[str]:
    """Emit the tp-relative form of `OP reg, offset(sp)`."""
    if offset < 0:
        raise BailOut(f"negative stack offset {offset} in {mn} access")
    n = (offset >> 2) * WORD_LINE_STRIDE + (offset & 3)
    if n <= IMM12_MAX:
        return [f"\t{mn}\t{reg},{n}(tp)"]
    return [
        f"\tli\tgp,{n}",
        f"\tadd\tgp,gp,tp",
        f"\t{mn}\t{reg},0(gp)",
    ]


def _rewrite_frame_adjust(imm: int) -> list[str]:
    """Emit the kept `addi sp,sp,imm` plus its tp mirror."""
    out = [f"\taddi\tsp,sp,{imm}"]
    delta = imm * FRAME_TP_SCALE
    if _fits_imm12(delta):
        out.append(f"\taddi\ttp,tp,{delta}")
    else:
        out.append(f"\tli\tgp,{delta}")
        out.append(f"\tadd\ttp,tp,gp")
    return out


def _transform_line(line: str) -> list[str]:
    """Return the rewritten lines for one source line (possibly identical).

    Raises BailOut on any disallowed use of sp.
    """
    mn = _mnemonic(line)
    if not mn:
        # Directive / comment / blank / `.insn`. Only an `.insn` naming sp is
        # disallowed (a tensor op with an sp base would step across lanes).
        if _is_insn_directive(line) and SP_TOKEN_RE.search(line):
            raise BailOut(f".insn references sp: {line.strip()!r}")
        return [line]

    ops = _operands(line)

    if mn in ACCESS_OPS:
        # `OP reg, mem`. The base may be sp (rewrite) or anything else
        # (passthrough). sp appearing anywhere but as the base -> bail.
        if len(ops) >= 2:
            offset = _sp_mem_offset(ops[1])
            if offset is not None:
                # sp is the base. It must not also be the data register
                # (`sw sp, off(sp)` spills the frame pointer -> escape).
                if SP_TOKEN_RE.search(ops[0]):
                    raise BailOut(f"sp used as data register: {line.strip()!r}")
                return _rewrite_access(mn, ops[0].strip(), offset)
        # Base is not sp; sp must not appear elsewhere (e.g. `lw sp, 0(a0)`
        # reloads sp from memory).
        if SP_TOKEN_RE.search(line):
            raise BailOut(f"sp used in non-sp-based memory op: {line.strip()!r}")
        return [line]

    if mn == "addi" and len(ops) == 3 and ops[0] == "sp" and ops[1] == "sp":
        # Frame adjust. The immediate must be a plain integer.
        try:
            imm = int(ops[2], 0)
        except ValueError:
            raise BailOut(f"non-immediate sp adjust: {line.strip()!r}")
        return _rewrite_frame_adjust(imm)

    # Any other instruction: sp must not appear at all.
    if SP_TOKEN_RE.search(line):
        raise BailOut(f"disallowed sp use: {line.strip()!r}")
    return [line]


# ── Static depth check (call-graph frame-sum bound) ────────────────────


@dataclass
class FuncInfo:
    name: str
    frame: int = 0
    calls: list[str] = field(default_factory=list)
    indirect_call: bool = False


def _collect_functions(source: str) -> list[FuncInfo]:
    """Parse per-function frame sizes and direct call targets for the depth
    bound. A function body runs from its `@function` label to its `.size`."""
    lines = source.split("\n")
    func_names: set[str] = set()
    for line in lines:
        m = TYPE_FUNC_RE.match(line)
        if m:
            func_names.add(m.group(1))

    funcs: list[FuncInfo] = []
    i, n = 0, len(lines)
    while i < n:
        m = LABEL_RE.match(lines[i])
        if m and m.group(1) in func_names and not m.group(2).strip():
            info = FuncInfo(m.group(1))
            i += 1
            frame_set = False
            while i < n:
                sm = SIZE_RE.match(lines[i])
                if sm and sm.group(1) == info.name:
                    break
                body = lines[i]
                mn = _mnemonic(body)
                ops = _operands(body)
                if (not frame_set and mn == "addi" and len(ops) == 3
                        and ops[0] == "sp" and ops[1] == "sp"):
                    try:
                        imm = int(ops[2], 0)
                    except ValueError:
                        imm = 0
                    if imm < 0:
                        info.frame = -imm
                        frame_set = True
                elif mn == "call":
                    if ops:
                        info.calls.append(ops[-1].strip())
                elif mn == "jal":
                    # `jal rd, sym` or `jal sym`; the symbol is the last op.
                    if ops:
                        info.calls.append(ops[-1].strip())
                elif mn == "jalr":
                    info.indirect_call = True
                i += 1
            funcs.append(info)
            continue
        i += 1
    return funcs


def _check_stack_depth(funcs: list[FuncInfo], warnings: list[str]) -> None:
    """Bound the worst-case virtual stack depth; raise on > STACK_PER_LANE."""
    by_name = {f.name: f for f in funcs}
    any_indirect = any(f.indirect_call for f in funcs)
    if any_indirect:
        total = sum(f.frame for f in funcs)
        if total > STACK_PER_LANE:
            raise PassError(
                f"worst-case stack depth (sum of all frames, indirect call "
                f"present) is {total} B, exceeding STACK_PER_LANE "
                f"{STACK_PER_LANE} B. Reduce frame sizes.")
        return

    # Longest weighted chain through the direct-call DAG. Detect recursion.
    memo: dict[str, int] = {}
    IN_PROGRESS = -1

    def chain(name: str) -> int:
        if name not in by_name:
            return 0  # external/unknown callee: no visible frame
        st = memo.get(name)
        if st == IN_PROGRESS:
            raise RecursionError(name)
        if st is not None:
            return st
        memo[name] = IN_PROGRESS
        f = by_name[name]
        best_child = 0
        for callee in f.calls:
            best_child = max(best_child, chain(callee))
        total = f.frame + best_child
        memo[name] = total
        return total

    worst = 0
    try:
        for f in funcs:
            worst = max(worst, chain(f.name))
    except RecursionError as exc:
        warnings.append(
            f"recursion detected via {exc.args[0]!r}; static stack-depth "
            f"check skipped (worst-case depth is unbounded by this pass).")
        return
    if worst > STACK_PER_LANE:
        raise PassError(
            f"worst-case stack depth (max call chain) is {worst} B, "
            f"exceeding STACK_PER_LANE {STACK_PER_LANE} B. Reduce frame "
            f"sizes or nesting.")


# ── Driver ─────────────────────────────────────────────────────────────


class SpillInterleaver:
    """Runs the pass over the whole file, producing interleaved text."""

    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.bailed = False
        self.bail_reason: str | None = None
        # Reporting counters.
        self.rewritten_accesses = 0
        self.rewritten_frame_adjusts = 0

    def run(self, source: str) -> str:
        # Depth check is a HARD ERROR (not a bail): it fires regardless of
        # whether interleaving is active, since the 1 KB per-lane bound holds
        # for the contiguous layout too.
        funcs = _collect_functions(source)
        _check_stack_depth(funcs, self.warnings)

        lines = source.split("\n")
        trailing_newline = source.endswith("\n")
        if trailing_newline and lines and lines[-1] == "":
            lines = lines[:-1]

        out: list[str] = []
        try:
            for line in lines:
                new = _transform_line(line)
                if new != [line]:
                    mn = _mnemonic(line)
                    if mn in ACCESS_OPS:
                        self.rewritten_accesses += 1
                    elif mn == "addi":
                        self.rewritten_frame_adjusts += 1
                out.extend(new)
        except BailOut as exc:
            # ALL-OR-NOTHING: leave the entire file byte-identical.
            self.bailed = True
            self.bail_reason = str(exc)
            return source

        text = "\n".join(out)
        if trailing_newline:
            text += "\n"
        return text


# ── CLI ────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Spill-interleave assembly pass (per-lane stack -> "
                    "interleaved arena, sp-relative accesses -> tp-relative).")
    ap.add_argument("input", help="input .s file (gcc -S output)")
    ap.add_argument("-o", "--output", default="-",
                    help="output .s file ('-' for stdout, the default)")
    ap.add_argument("--require", action="store_true",
                    help="exit non-zero on bail instead of copying the file "
                         "through unchanged (for kernels where interleaving "
                         "is load-bearing)")
    args = ap.parse_args(argv)

    source = Path(args.input).read_text()
    inter = SpillInterleaver()
    try:
        result = inter.run(source)
    except PassError as exc:
        print(f"spill_interleave_pass: error: {exc}", file=sys.stderr)
        return 1

    for w in inter.warnings:
        print(f"spill_interleave_pass: warning: {w}", file=sys.stderr)

    if inter.bailed:
        msg = (f"spill_interleave_pass: {args.input}: left unchanged -- "
               f"{inter.bail_reason}")
        if args.require:
            print(f"spill_interleave_pass: error: {msg} (--require set)",
                  file=sys.stderr)
            return 1
        print(f"spill_interleave_pass: warning: {msg}", file=sys.stderr)

    if args.output and args.output != "-":
        Path(args.output).write_text(result)
    else:
        sys.stdout.write(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
