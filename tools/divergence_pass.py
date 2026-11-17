#!/usr/bin/env python3
"""Warp-divergence instrumentation pass over RISC-V gcc `-S` output.

It is a textual, stdlib-only pass over the assembly gcc emits for kernel_cc
kernels (gcc 13.2, `-march=rv32im_zicsr -mabi=ilp32`, the
`AddGpuKernel.cmake` flag set plus `-fno-jump-tables
-fno-optimize-sibling-calls`). It inserts the explicit
reconvergence instructions the hardware divergence stack consumes:

    SETRPC L   ->  .insn b 0x0b, 0x5, x0, x0, L    (B-type, funct3 0x5)
    JOIN       ->  .insn i 0x0b, 0x6, x0, x0, 0     (I-type, funct3 0x6)

emitted as raw `.insn` lines exactly like every tensor op, so the stock
assembler recomputes all fixups and offsets (no assembler support needed).

Algorithm:

  1. Parse the `.s` into functions. A function body runs from its entry
     label to its `.size` directive. Everything else (data, directives,
     other functions) passes through untouched. Inside a function, split
     into basic blocks at labels and after control transfers. Non-control
     lines -- including existing `.insn` tensor ops, `#APP`/`#NO_APP`
     fences and comments -- are opaque body lines.

  2. Ret unification. gcc's `-O2` duplicates epilogues, so a function can
     have several `ret` / `jr ra` exit sites. When more than one exists,
     every return is rewritten to `j .Ldiv_ret_<fn>` and a single
     `.Ldiv_ret_<fn>:` block holding the reconvergence JOIN(s) and one
     `ret` is appended. This gives the CFG exactly one exit predecessor so
     a branch whose two sides both return reconverges at the unified
     block instead of escaping to the virtual exit (where crt0's ECALL
     would trip the full-mask assert on a partial mask).

  3. CFG + immediate post-dominators. A virtual EXIT sink is added; every
     return edge and any fall-off-the-end edge targets it. Post-dominator
     sets are computed by the standard iterative dataflow fixpoint on the
     reverse CFG; IPDOM(n) is the nearest strict post-dominator (the
     largest post-dominator set among the candidates, since the sets are
     totally ordered along the post-dominator tree).

  4. Uniform-branch pruning (`--prune-uniform`, ON by default; disable with
     `--no-prune-uniform`). A conservative per-function forward register
     taint analysis (fixpoint over basic blocks) proves which conditional
     branches are WARP-UNIFORM -- identical across every lane -- so they
     need no SETRPC/JOIN. Lane-varying (taint) sources: `csrr rd, 0xC01`
     (lane id); every memory load (`lw/lh/lhu/lb/lbu`, including per-lane
     stack reloads); and `sp` itself (per-lane stack pointer, so any
     sp-derived value is tainted). Uniform sources: `csrr 0xC00`/`0xC02`/
     `0xC03`/`0xC04` (warp id / num warps / sm id / num SMs), immediates /
     `lui` / `auipc`, and the a0-a5
     kernel-ABI launch args at function entry. Propagation: a destination is
     tainted iff any source register is; `call` conservatively taints all
     caller-saved registers (a0-a7, t0-t6, ra) AND every tracked stack
     slot; the CFG merge is the union of taints; iterate to a fixpoint.
     Control dependence: every register or stack slot written inside the
     open region of a lane-varying branch (the blocks between the branch
     and its IPDOM) is tainted at that IPDOM, whatever value was written --
     only the lanes active in the region took the write, so the value
     differs across the warp once the other lanes rejoin. Inside the region
     the written value stays uniform among the lanes still active there.
     When in doubt, taint. A branch is pruned iff every register
     its condition reads is untainted at the branch; the depth (5) and span
     (5) static checks run AFTER pruning, over the surviving branches only,
     so a pruned uniform compare chain no longer inflates either.

     STACK-SLOT SOUNDNESS (hardened per the final audit). Slot tracking
     holds only while constant sp-relative offsets reliably name frame
     slots and only direct sp-relative stores can write them. Three
     escape hatches enforce that: (1) a `call` taints every tracked slot
     (a callee may store lane-varying data through any escaped frame
     pointer, e.g. `foo(&local)`); (2) once a frame address is
     materialized into a register (`addi rd, sp, imm`, `mv rd, sp`,
     `add rd, sp, x`, `sw sp, ...`, or an `.insn` operand naming sp), any
     store through a non-sp base may alias the frame and taints every
     slot; (3) any rewrite of sp other than the prologue/epilogue
     `addi sp, sp, imm` form (e.g. `lw sp, ...`, alloca-style
     adjustment) disables slot tracking for the whole function. Incoming
     pointer arguments cannot alias the frame (it did not exist at the
     call site). Register-level taint needs no such hatches -- every def
     is visible in the instruction stream.

     DEFENCE IN DEPTH. The pruning is an optimisation, not a correctness
     dependency: even a WRONGLY pruned divergent branch fails LOUDLY at
     runtime -- the functional model panics with cause 0x6 ("divergent
     branch with no armed SETRPC", spec §2.6/§4.8.3) the instant a pruned
     branch actually diverges -- it can never silently corrupt a warp's
     mask. So the analysis is free to be aggressive within the rules
     above; the runtime is the backstop for the residual assumptions
     (e.g. exotic codegen this textual scan misclassifies).

  4b. Insertion. For every SURVIVING (non-pruned) conditional branch (all
     RV32IM forms plus the pseudo-branches) a `SETRPC .Ldiv_join_<k>` is
     inserted immediately before it, and a `.Ldiv_join_<k>: JOIN` is placed
     at the top of the branch's IPDOM block (after that block's existing
     labels, before its first real instruction).

     JOIN ORDERING RULE at a shared reconvergence point. When several
     branches share one IPDOM block, each still gets its own JOIN, and the
     JOINs are emitted INNER-FIRST -- the branch reached later on the
     fall-through (whose SETRPC is pushed last onto the LIFO divergence
     stack) gets its JOIN closest to the top of the IPDOM block, so it is
     popped first. "Later on the fall-through" is measured by reverse
     post-order (RPO) index of the branch's block: the JOINs at a shared
     IPDOM are ordered by DESCENDING RPO index of the owning branch block.
     This keeps the stack strictly LIFO-balanced for properly nested
     regions. (See "Limitations" below for the mutually-exclusive /
     compare-chain case, whose runtime balance is the simulator's
     responsibility.)

  5. Static checks (hard errors, non-zero exit with a clear message):
       * any indirect jump other than a return (`jr <non-ra>` / `jalr`) --
         a jump table, which must not appear under -fno-jump-tables;
       * `tail` to another function (cross-function sibling call);
       * worst-case divergence-stack nesting depth exceeding --max-depth
         (default 32). Under the armed-rpc v3 scheme (spec §2.6) a SETRPC
         only arms a per-warp rpc register and ONLY a genuinely divergent
         branch pushes, one entry per divergent region -- so the worst
         case is 1 stack entry per nested region (uniform branches never
         touch the stack);
       * a SETRPC->JOIN span exceeding the B-type +-4094-byte reach. The
         estimate sums MACHINE WORDS (`_instruction_words`): 4 bytes for an
         instruction or `.insn`, 8 for the two-word pseudo-instructions
         (`call`, `la`, and the spill arena's `li gp, <big>`), over every
         line between the SETRPC and its JOIN label. It omits only
         assembler padding. THIS IS THE ONLY GUARD -- GAS does not reject
         an out-of-range `.insn b`; it silently relaxes it into an
         inverted-funct3 instruction plus a `j`, which assembles cleanly
         and mis-executes (see B_IMM_MAX_BYTES).

  6. `--verify` mode. Re-parses an already-instrumented file and checks
     the structural invariants: every conditional branch is immediately
     preceded by a SETRPC; SETRPC labels and JOIN labels are in 1:1
     correspondence; each SETRPC's JOIN block post-dominates the SETRPC
     (the JOIN is always reached after the branch). Usable from CTest.

  7. `call` instructions are allowed (per-function instrumentation is
     self-balanced across a call), but a WARNING is emitted to stderr for
     any call reachable from inside a divergent region (between a SETRPC
     and its JOIN), since callee nesting adds unknown runtime stack depth.

Limitations a later auditor / the functional/timing-model maintainer should
scrutinize:

  * Mutually-exclusive branches sharing an IPDOM. gcc's `switch(warp)`
    lowers (under -fno-jump-tables) to a sequential compare chain whose
    branches all post-dominate to the single function exit. Along one
    path a variable number of those branches actually execute, so the
    per-path counts at the shared IPDOM are not equal even though every
    branch is statically paired 1:1 with a JOIN. Under armed-rpc v3 this
    is harmless: a uniform branch (the whole `switch(warp)` chain is
    warp-uniform) never pushes, so its JOIN reconverges trivially against
    the armed rpc register; only genuinely divergent branches push, and a
    JOIN drains by rpc match (LIFO), so the inner-first ordering below is
    what keeps nested divergent regions balanced. Whether a given branch
    diverges is a runtime property, so the `--verify` balance check is
    STRUCTURAL (1:1 label correspondence + JOIN post-dominance), not a
    per-path stack simulation. Runtime correctness is the divergence-stack
    functional/timing model's responsibility.

  * Loop back-edges are instrumented like any other conditional branch;
    the per-iteration push/pop discipline is again a runtime concern.

  * Numeric local labels (`1:` referenced as `1f`/`1b`) are not modelled;
    a branch to one fails the "non-local label" check loudly rather than
    miscompiling. gcc's rv32 output for kernel_cc kernels uses only `.L*`
    labels, so this does not arise today.

Both are called out here so the seam is visible; this pass deliberately
instruments every conditional branch and leaves runtime stack semantics to
the model.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ── Locked encodings ────────────────────────────────────────────────────
# SETRPC: B-type in OP_TENSOR (0x0b), funct3 0x5, rs1=rs2=x0, the B-imm is
# the assembler-computed pc-relative byte offset to the reconvergence
# label. JOIN: I-type in OP_TENSOR, funct3 0x6, no operands.
SETRPC_TEMPLATE = "\t.insn b 0x0b, 0x5, x0, x0, {label}"
JOIN_INSN = "\t.insn i 0x0b, 0x6, x0, x0, 0"
# Single source of truth for matching what the templates emit: derive the
# regexes from the emission strings so the encoding can never drift between
# emitter, span checker, and verifier.
SETRPC_RE = re.compile(
    re.escape(SETRPC_TEMPLATE.strip().format(label="\x00")).replace("\x00", r"(\S+)"))
JOIN_RE = re.compile(re.escape(JOIN_INSN.strip()))

# ── Control-transfer vocabulary ────────────────────────────────────────
# Conditional branches: the base RV32IM forms plus every GAS pseudo-branch
# the compiler may emit. Every one takes its target label as the LAST
# comma-separated operand.
CONDITIONAL_BRANCHES = frozenset({
    "beq", "bne", "blt", "bge", "bltu", "bgeu",
    "beqz", "bnez", "blez", "bgez", "bltz", "bgtz",
    "ble", "bgt", "bleu", "bgtu",
})

# The register names GAS accepts for the return address (ABI `ra` == `x1`).
RETURN_ADDRESS_REGS = frozenset({"ra", "x1"})

# Span limit. The SETRPC B-imm is a 13-bit signed even offset reaching
# -4096..+4094 bytes; +4094 bounds a forward SETRPC->JOIN span. The check
# sums the MACHINE WORDS each line occupies (`_instruction_words`): 4 bytes
# for a real instruction or a `.insn` directive, 8 for the multi-word
# pseudo-instructions GCC and the spill-interleave pass emit (`call`,
# `la`/`lla`, and `li` with an immediate outside the 12-bit signed range --
# the spill arena's `li gp, <big>` form appears on every interleaved spill,
# so ignoring it under-counts a real kernel badly). Only assembler padding
# (`.align`) is omitted. This matches the PRE-linker-relaxation layout the
# assembler itself uses when it decides whether a branch fits, which is the
# decision this check has to predict; the linker may later shrink `call`s to
# `jal` and leave the final encoded offset a few percent smaller (measured
# 3,568 estimated vs 3,456 encoded on the MM_SIMT_STAGE shadow build).
#
# THIS CHECK IS THE ONLY GUARD -- the assembler is NOT a backstop. GAS does
# not reject an out-of-range `.insn b`: it silently applies ordinary branch
# relaxation, INVERTING the funct3 (0x5 SETRPC -> 0x4, which decodes as
# `TWAIT 0` in this ISA) and appending a `j` to the far target. The result
# assembles cleanly and mis-executes -- the armed region is skipped outright.
# Confirmed on the MM_SHADOW_EPILOG + MM_SIMT_STAGE matmul build, whose
# whole-walk region crosses 4 KiB. Keep the estimate conservative; a false
# build failure is a clear message, a missed one is a silent miscompile.
BYTES_PER_INSTRUCTION = 4
B_IMM_MAX_BYTES = 4094

# Pseudo-instructions that always expand to two machine words.
TWO_WORD_MNEMONICS = frozenset({"call", "tail", "la", "lla", "lga"})

# Per the "armed-rpc" v3 reconvergence scheme (spec §2.6): SETRPC only arms
# a per-warp rpc register; ONLY a genuinely divergent branch pushes, and a
# divergent region costs exactly ONE stack entry (uniform branches never
# touch the stack). Worst-case static accounting is therefore 1 entry per
# nested region. Default stack depth matches divergence_stack_depth = 32.
STACK_ENTRIES_PER_REGION = 1
DEFAULT_MAX_DEPTH = 32

# A label definition: `name:` optionally followed by more code on the line.
LABEL_RE = re.compile(r"^\s*([.$\w]+):\s*(.*)$")
# `.type NAME, @function` marks a function symbol.
TYPE_FUNC_RE = re.compile(r"^\s*\.type\s+([.$\w]+)\s*,\s*@function\b")
# `.size NAME, .-NAME` closes a function body.
SIZE_RE = re.compile(r"^\s*\.size\s+([.$\w]+)\s*,")


class PassError(Exception):
    """A hard static-check failure. Carries a human-readable message."""


# ── Parsed-line helpers ────────────────────────────────────────────────


def _is_comment_or_fence(text: str) -> bool:
    """True for gcc inline-asm fences / comment lines (`#APP`, `# 12 ...`)."""
    s = text.lstrip()
    return s.startswith("#") or s == ""


def _mnemonic(text: str) -> str:
    """Return the leading mnemonic of a body line, or '' for a directive,
    comment, or blank line. `.insn` and other `.`-directives are opaque."""
    s = text.strip()
    if not s or s.startswith("#") or s.startswith("."):
        return ""
    return s.split()[0]


def _operands(text: str) -> list[str]:
    """Return the comma-separated operands following the mnemonic."""
    s = text.strip()
    parts = s.split(None, 1)
    if len(parts) < 2:
        return []
    return [op.strip() for op in parts[1].split(",")]


def _is_instruction_line(text: str) -> bool:
    """True for a line that occupies instruction memory (a real insn or a
    `.insn` directive). Used for the conservative span byte estimate."""
    s = text.strip()
    if not s or s.startswith("#"):
        return False
    if s.startswith("."):
        return s.startswith(".insn")
    return True


def _instruction_words(text: str) -> int:
    """Machine words a line occupies, for the SETRPC->JOIN span estimate.

    1 for an ordinary instruction or a `.insn` directive, 2 for the
    multi-word pseudo-instructions this toolchain emits (`call`/`tail`/`la`,
    and `li rd, imm` outside the 12-bit signed range, which GAS expands to
    `lui`+`addi`). A symbol-operand load/store (`lw rd, sym`, no `(base)`)
    is also two words. Unrecognised forms count as 1. Known latent gaps,
    both currently inert (verified against every generated .s in the repo:
    only `call` appears multi-word today): the 3-operand store pseudo
    `sw rs2, sym, rt` is not recognised, and data directives (.zero/.word/
    .string) would count as 0 if they ever appeared inside .text.
    TODO: extend if either form ever shows up in a span check."""
    s = text.strip()
    if not _is_instruction_line(s):
        return 0
    if s.startswith("."):
        return 1
    mnemonic = s.split(None, 1)[0].lower()
    if mnemonic in TWO_WORD_MNEMONICS:
        return 2
    operands = _operands(s)
    if mnemonic == "li" and len(operands) == 2:
        try:
            value = int(operands[1], 0)
        except ValueError:
            return 2
        return 1 if -2048 <= value <= 2047 else 2
    if (mnemonic in LOAD_MNEMONICS or mnemonic in STORE_MNEMONICS) and \
            len(operands) == 2 and "(" not in operands[1]:
        return 2  # `lw rd, symbol` -> lui + lw
    return 1


# Terminator classification kinds.
COND = "cond"          # conditional branch: target + fall-through
JUMP = "jump"          # unconditional `j label`: target only
RETURN = "return"      # `ret` / `jr ra`: edge to virtual exit
CALL = "call"          # `call`/`jal sym`: fall-through (returns)
TAIL = "tail"          # `tail sym`: cross-function -> static error
INDIRECT = "indirect"  # `jr <non-ra>` / `jalr`: jump table -> static error


@dataclass
class Terminator:
    kind: str
    target: str | None   # label for COND / JUMP (local), symbol for CALL/TAIL
    text: str            # the raw source line


def _classify_terminator(text: str) -> Terminator | None:
    """Classify a body line as a control transfer, or None if it is not one."""
    mn = _mnemonic(text)
    if not mn:
        return None
    ops = _operands(text)
    if mn in CONDITIONAL_BRANCHES:
        target = ops[-1] if ops else None
        return Terminator(COND, target, text)
    if mn == "j":
        return Terminator(JUMP, ops[0] if ops else None, text)
    if mn == "ret":
        return Terminator(RETURN, None, text)
    if mn == "jr":
        if ops and ops[0] in RETURN_ADDRESS_REGS:
            return Terminator(RETURN, None, text)
        return Terminator(INDIRECT, None, text)
    if mn == "jalr":
        return Terminator(INDIRECT, None, text)
    if mn == "tail":
        return Terminator(TAIL, ops[0] if ops else None, text)
    if mn in ("call", "jal"):
        # `jal rd, sym` or `jal sym`; `call sym`. Either way control returns
        # to the fall-through. The callee symbol is the last operand.
        return Terminator(CALL, ops[-1] if ops else None, text)
    return None


# ── Basic block + CFG model ────────────────────────────────────────────


@dataclass
class Block:
    index: int
    labels: list[str] = field(default_factory=list)
    # Body lines EXCLUDING the terminator (kept separately for rewriting).
    body: list[str] = field(default_factory=list)
    terminator: Terminator | None = None
    succ: list[int] = field(default_factory=list)   # successor block ids
    # Populated during instrumentation: JOIN label ids to emit at this
    # block's head, already ordered inner-first.
    join_labels: list[str] = field(default_factory=list)


@dataclass
class BranchSite:
    block: int          # block whose terminator is the conditional branch
    join_id: int        # global JOIN/SETRPC pairing id
    join_label: str     # `.Ldiv_join_<id>`
    ipdom: int          # IPDOM block id where the JOIN lands


class Function:
    """One `@function` body: its blocks, CFG, and instrumentation plan."""

    def __init__(self, name: str, body_lines: list[str]):
        self.name = name
        self.blocks: list[Block] = []
        self.label_to_block: dict[str, int] = {}
        self.exit_id = -1
        self.branch_sites: list[BranchSite] = []
        self.ret_label = f".Ldiv_ret_{name}"
        self.unified = False
        self._build_blocks(body_lines)

    # -- block construction --------------------------------------------

    def _build_blocks(self, body_lines: list[str]) -> None:
        blocks: list[Block] = []
        cur = Block(index=0)

        def has_content(b: Block) -> bool:
            return bool(b.body or b.terminator is not None)

        def flush() -> None:
            nonlocal cur
            blocks.append(cur)
            cur = Block(index=len(blocks))

        for raw in body_lines:
            m = LABEL_RE.match(raw)
            if m:
                label = m.group(1)
                trailing = m.group(2).strip()
                if has_content(cur):
                    flush()
                cur.labels.append(label)
                if trailing:
                    # Code shared the label's line; treat it as a body line.
                    self._consume_body_line(cur, trailing, flush)
                continue
            self._consume_body_line(cur, raw, flush)

        if has_content(cur) or cur.labels:
            blocks.append(cur)

        self.blocks = blocks
        for b in blocks:
            for lbl in b.labels:
                self.label_to_block[lbl] = b.index

    def _consume_body_line(self, cur: Block, raw: str, flush) -> None:
        term = _classify_terminator(raw)
        if term is None:
            cur.body.append(raw)
            return
        cur.terminator = term
        flush()

    # -- CFG edges + virtual exit --------------------------------------

    def build_cfg(self) -> None:
        self.exit_id = len(self.blocks)
        n = len(self.blocks)
        for b in self.blocks:
            b.succ = []
            term = b.terminator
            fallthrough = b.index + 1 if b.index + 1 < n else self.exit_id
            if term is None:
                b.succ.append(fallthrough)
            elif term.kind == COND:
                b.succ.append(self._resolve(term.target))
                b.succ.append(fallthrough)
            elif term.kind == JUMP:
                b.succ.append(self._resolve(term.target))
            elif term.kind == RETURN:
                b.succ.append(self.exit_id)
            elif term.kind == CALL:
                b.succ.append(fallthrough)
            elif term.kind == TAIL:
                b.succ.append(self.exit_id)
            elif term.kind == INDIRECT:
                b.succ.append(self.exit_id)
            # de-dup while preserving order
            seen: set[int] = set()
            b.succ = [s for s in b.succ if not (s in seen or seen.add(s))]

    def _resolve(self, label: str | None) -> int:
        if label is None:
            raise PassError(
                f"{self.name}: control transfer with no target operand")
        idx = self.label_to_block.get(label)
        if idx is None:
            raise PassError(
                f"{self.name}: branch/jump to non-local label {label!r} "
                f"(cross-function control flow is not supported; expected "
                f"-fno-optimize-sibling-calls to prevent it)")
        return idx

    # -- return-terminator inventory -----------------------------------

    def return_blocks(self) -> list[int]:
        return [b.index for b in self.blocks if b.terminator
                and b.terminator.kind == RETURN]


# ── Post-dominators + IPDOM ────────────────────────────────────────────


def _compute_pdom(fn: Function) -> dict[int, int]:
    """Return the post-dominator set (as a bitmask) for every node.

    Standard iterative fixpoint on the reverse CFG: pdom(exit) = {exit};
    pdom(n) = {n} ∪ (intersection over successors s of pdom(s)). Bit i of
    the returned mask is set iff node i post-dominates the key node.
    """
    n = len(fn.blocks)
    exit_id = fn.exit_id
    node_ids = list(range(n)) + [exit_id]
    full = 0
    for i in node_ids:
        full |= (1 << i)

    pdom: dict[int, int] = {exit_id: (1 << exit_id)}
    for i in range(n):
        pdom[i] = full

    succ = {b.index: b.succ for b in fn.blocks}
    succ[exit_id] = []

    changed = True
    while changed:
        changed = False
        # Process real blocks in reverse index order (rough reverse-CFG
        # order) for faster convergence; correctness is order-independent.
        for i in reversed(range(n)):
            ss = succ[i]
            if ss:
                acc = full
                for s in ss:
                    acc &= pdom[s]
            else:
                acc = 0
            new = (1 << i) | acc
            if new != pdom[i]:
                pdom[i] = new
                changed = True
    return pdom


def _compute_ipdom(fn: Function) -> dict[int, int]:
    """Return IPDOM(block) for every real block from the post-dominator sets.

    IPDOM(n) is the nearest strict post-dominator = the candidate with the
    largest pdom set (the sets on the path n->exit are totally ordered by
    inclusion, so "largest set" == "closest to n").
    """
    n = len(fn.blocks)
    pdom = _compute_pdom(fn)
    ipdom: dict[int, int] = {}
    for i in range(n):
        candidates = pdom[i] & ~(1 << i)
        best = -1
        best_size = -1
        j = 0
        bits = candidates
        while bits:
            if bits & 1:
                size = bin(pdom[j]).count("1")
                if size > best_size:
                    best_size = size
                    best = j
            bits >>= 1
            j += 1
        ipdom[i] = best  # may be exit_id
    return ipdom


def _reverse_postorder(fn: Function) -> dict[int, int]:
    """Return {block index -> RPO position} over the CFG from block 0.

    Used to order JOINs inner-first at a shared IPDOM: a branch reached
    later on the fall-through has a larger RPO position and its JOIN is
    emitted earlier (closer to the top of the IPDOM block).
    """
    order: list[int] = []
    visited: set[int] = set()

    def dfs(u: int) -> None:
        visited.add(u)
        for s in fn.blocks[u].succ if u < len(fn.blocks) else []:
            if s not in visited and s < len(fn.blocks):
                dfs(s)
        order.append(u)

    if fn.blocks:
        dfs(0)
    order.reverse()
    pos = {blk: i for i, blk in enumerate(order)}
    # Unreachable blocks (shouldn't occur in gcc output) get a stable
    # trailing position so they never crash the sort.
    for b in fn.blocks:
        pos.setdefault(b.index, len(order) + b.index)
    return pos


# ── Register taint analysis (--prune-uniform) ──────────────────────────
# A conservative per-function forward dataflow that proves a conditional
# branch WARP-UNIFORM (identical across all lanes of the warp) so it needs
# no SETRPC/JOIN. Lane-varying data taints; a branch is pruned only when
# every register its condition reads is provably untainted. The analysis is
# conservative BY CONSTRUCTION -- "when in doubt, taint" -- and DEFENCE IN
# DEPTH backs it: even a wrongly-pruned divergent branch fails LOUDLY at
# runtime (panic cause 0x6, "divergent branch with no armed SETRPC", spec
# §2.6/§4.8.3), never silently. See the module docstring.

# Canonical ABI register names, indexed by x-number, so every `x<n>` and
# ABI alias collapses to one name and taint tracks a single physical reg.
_ABI_ORDER = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2",
    "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
    "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7",
    "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
]
REG_ALIASES: dict[str, str] = {}
for _i, _name in enumerate(_ABI_ORDER):
    REG_ALIASES[_name] = _name
    REG_ALIASES[f"x{_i}"] = _name
REG_ALIASES["fp"] = "s0"  # frame-pointer alias for x8/s0
ALL_REGS = frozenset(_ABI_ORDER)

# CSR numbers (gpu.h identity CSRs). 0xC01 is the per-lane id (lane-varying);
# 0xC00 (warp id), 0xC02 (num warps), 0xC03 (sm id) and 0xC04 (num SMs) are
# warp-uniform -- the last two are per-SM straps, constant for the launch
# (spec sec 6.4), so a per-SM partition bound must not taint the loop that
# uses it. Compared case-insensitively.
UNIFORM_CSRS = frozenset({"0xc00", "0xc02", "0xc03", "0xc04"})
# Memory loads: every form is a per-lane taint SOURCE. Under a divergent
# mask each active lane loads its own address (spec §2.6 masked lane loop),
# so a value read from memory -- including a per-lane stack reload -- must be
# treated as lane-varying regardless of how uniform its address looks.
LOAD_MNEMONICS = frozenset({"lw", "lh", "lhu", "lb", "lbu"})
# Stores define NO register (their first operand is a source, not a dest).
# They get dedicated handling (stack-slot taint tracking) in `_apply_insn`.
STORE_MNEMONICS = frozenset({"sw", "sh", "sb", "fsw", "fsd", "fsh"})
# Uniform-defining ops: the result comes from an immediate or the PC, never
# from a lane-varying register.
UNIFORM_DEF_MNEMONICS = frozenset({"lui", "auipc", "li", "la", "lla"})
# Instructions with no destination register and no stack-slot effect.
NO_DEF_MNEMONICS = frozenset({
    "nop", "fence", "fence.i", "ecall", "ebreak", "unimp",
})
# Caller-saved registers a `call` clobbers -- conservatively tainted after
# any call (the callee may return lane-varying data in any of them).
CALLER_SAVED = frozenset({
    "ra", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
    "t0", "t1", "t2", "t3", "t4", "t5", "t6",
})
# Kernel-ABI uniform arguments: a0-a5 hold warp-uniform launch args at entry.
UNIFORM_ENTRY_ARGS = frozenset({"a0", "a1", "a2", "a3", "a4", "a5"})

_REG_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9]*")
# A constant sp-relative memory operand `off(sp)` / `off(x2)` / `(sp)`. gcc
# addresses every spill slot this way with sp held frame-constant across the
# body, so the offset alone names a slot. A load from such a slot inherits
# the taint the matching store left; a load from any OTHER base is a
# lane-varying source (conservative).
_SP_SLOT_RE = re.compile(r"^(-?\d+)?\((?:sp|x2)\)$")


def _sp_slot(operand: str) -> str | None:
    """Return a canonical slot key ('@<off>') for a constant sp-relative
    memory operand, or None if the operand is not one."""
    m = _SP_SLOT_RE.match(operand.strip())
    if not m:
        return None
    return f"@{m.group(1) or '0'}"


def _registers_in(text: str) -> list[str]:
    """Every canonical register named anywhere in a text fragment (handles
    `off(reg)` memory operands and bare register tokens alike)."""
    out: list[str] = []
    for tok in _REG_TOKEN_RE.findall(text):
        r = REG_ALIASES.get(tok)
        if r is not None:
            out.append(r)
    return out


def _first_reg(ops: list[str]) -> str | None:
    """Canonical register of the first operand, or None if it is not a
    plain register (e.g. a memory operand or a CSR literal)."""
    if not ops:
        return None
    return REG_ALIASES.get(ops[0].strip())


class _SlotCtx:
    """Per-function stack-slot tracking policy (audit finding 2 hardening).

    `all_slots`: every `@<off>` slot key the function references.
    `frame_escaped`: a frame address was materialized into a register
        (`addi rd, sp, imm` / `mv rd, sp` / `add rd, sp, x` / `sw sp, ...`
        / an `.insn` naming sp). After an escape, a store through ANY
        non-sp base may alias the frame, so such stores taint every slot;
        likewise a `call` may store lane-varying data through the escaped
        pointer, so calls taint every slot (see `_taint_out`).
    `slots_disabled`: `sp` is rewritten by something other than the
        prologue/epilogue `addi sp, sp, imm` form, so offset keys are
        unreliable; slot tracking is disabled outright (reloads always
        taint, stores never clear).
    """

    def __init__(self, all_slots: frozenset[str] = frozenset(),
                 frame_escaped: bool = False,
                 slots_disabled: bool = False) -> None:
        self.all_slots = all_slots
        self.frame_escaped = frame_escaped
        self.slots_disabled = slots_disabled


_PERMISSIVE_CTX = _SlotCtx()


def _apply_insn(tainted: set[str], line: str,
                ctx: _SlotCtx = _PERMISSIVE_CTX) -> None:
    """Update `tainted` in place with one body line's def/use effect.

    `sp` and `zero` are pinned by the caller (sp always tainted -- it is
    per-lane data; zero never tainted) so this need not special-case them.
    """
    mn = _mnemonic(line)
    if not mn:
        # Directives / comments / `.insn`. A tensor `.insn` may write a GPR
        # (e.g. TMEMRD rd); we cannot cheaply parse which operand is the
        # destination, so conservatively taint every register it names.
        if line.strip().startswith(".insn"):
            for r in _registers_in(line):
                tainted.add(r)
        return
    ops = _operands(line)
    if mn in LOAD_MNEMONICS:
        rd = _first_reg(ops)
        if rd is None:
            return
        slot = _sp_slot(ops[1]) if len(ops) > 1 else None
        if slot is not None and not ctx.slots_disabled:
            # Stack reload: uniform iff the slot's last store was uniform
            # (each lane reloads its own copy of a value all lanes stored
            # identically). Unknown/tainted slot -> tainted.
            if slot in tainted:
                tainted.add(rd)
            else:
                tainted.discard(rd)
        else:
            # Load from arbitrary memory (non-sp base), or slot tracking
            # disabled: lane-varying source.
            tainted.add(rd)
        return
    if mn in STORE_MNEMONICS:
        # A store defines no register but updates a stack slot's taint: an
        # sp-relative store of an untainted value marks the slot uniform;
        # storing a tainted value taints it. With slot tracking disabled,
        # stores never clear. A non-sp-base store normally cannot touch the
        # frame (no register holds a frame address before an escape, and an
        # incoming pointer cannot alias a frame that did not exist at the
        # call), but AFTER a frame-address escape it may alias any slot, so
        # it taints them all.
        slot = _sp_slot(ops[1]) if len(ops) > 1 else None
        if slot is not None:
            if ctx.slots_disabled:
                return
            rs = _first_reg(ops)
            if rs is not None and rs in tainted:
                tainted.add(slot)
            else:
                tainted.discard(slot)
        elif ctx.frame_escaped:
            tainted |= ctx.all_slots
        return
    if mn == "csrr":
        rd = _first_reg(ops)
        csr = ops[1].strip().lower() if len(ops) > 1 else ""
        if rd is not None:
            if csr in UNIFORM_CSRS:
                tainted.discard(rd)
            else:
                # 0xC01 (lane id) or any unrecognised CSR: taint (conservative).
                tainted.add(rd)
        return
    if mn in UNIFORM_DEF_MNEMONICS:
        rd = _first_reg(ops)
        if rd is not None:
            tainted.discard(rd)
        return
    if mn in NO_DEF_MNEMONICS:
        return
    # Generic ALU / move / shift / mul-div: dest = first operand, sources =
    # every register named in the remaining operands. Tainted iff any is.
    rd = _first_reg(ops)
    if rd is None:
        return
    srcs: list[str] = []
    for op in ops[1:]:
        srcs.extend(_registers_in(op))
    if any(r in tainted for r in srcs):
        tainted.add(rd)
    else:
        tainted.discard(rd)


def _call_clobbers(ctx: _SlotCtx = _PERMISSIVE_CTX) -> set[str]:
    """Every taint key a `call` may write: the caller-saved registers (the
    callee may return lane-varying data in any of them) and every tracked
    stack slot (a callee can store lane-varying data through any escaped
    frame pointer, e.g. `foo(&local)`, so slots cannot be trusted across a
    call)."""
    return set(CALLER_SAVED) | ctx.all_slots


def _defined_keys(line: str, ctx: _SlotCtx = _PERMISSIVE_CTX) -> set[str]:
    """Every taint key (register or stack slot) one body line may write,
    whatever value it writes -- the def half of `_apply_insn`, mirroring its
    case analysis. Over-reporting is safe (the caller only ever taints these
    keys); under-reporting is not."""
    mn = _mnemonic(line)
    if not mn:
        if line.strip().startswith(".insn"):
            return set(_registers_in(line))
        return set()
    ops = _operands(line)
    if mn in STORE_MNEMONICS:
        slot = _sp_slot(ops[1]) if len(ops) > 1 else None
        if slot is not None:
            return {slot}
        return set(ctx.all_slots) if ctx.frame_escaped else set()
    if mn in NO_DEF_MNEMONICS:
        return set()
    rd = _first_reg(ops)
    return {rd} if rd is not None else set()


def _region_defined_keys(fn: Function, region: set[int],
                         ctx: _SlotCtx = _PERMISSIVE_CTX) -> set[str]:
    """Every taint key some instruction in the region's blocks may write."""
    defs: set[str] = set()
    for idx in region:
        blk = fn.blocks[idx]
        for line in blk.body:
            defs |= _defined_keys(line, ctx)
        if blk.terminator and blk.terminator.kind == CALL:
            defs |= _call_clobbers(ctx)
    return defs


def _pin(s: set[str]) -> set[str]:
    """Enforce the pinned taints: sp always tainted, zero never."""
    s.discard("zero")
    s.add("sp")
    return s


def _taint_before_terminator(block: Block, in_set: set[str],
                             ctx: _SlotCtx = _PERMISSIVE_CTX) -> set[str]:
    """Taint state just before the block's terminator (body applied)."""
    s = set(in_set)
    for line in block.body:
        _apply_insn(s, line, ctx)
    return _pin(s)


def _taint_out(block: Block, in_set: set[str],
               ctx: _SlotCtx = _PERMISSIVE_CTX) -> set[str]:
    """Taint state leaving the block (body + terminator's clobber effect)."""
    s = _taint_before_terminator(block, in_set, ctx)
    if block.terminator and block.terminator.kind == CALL:
        s |= _call_clobbers(ctx)
    return _pin(s)


def _compute_uniform_branches(fn: Function,
                              ipdom: dict[int, int]) -> set[int]:
    """Return the block indices whose conditional-branch condition is proven
    warp-uniform (and so may be left uninstrumented).

    "Uniform" means identical across the lanes ACTIVE at that point, which
    is exactly what the hardware tests when it decides whether a branch
    diverges (spec §2.6).

    Standard forward dataflow to a least fixed point: entry taints every
    register EXCEPT the a0-a5 uniform args and zero (sp stays tainted);
    IN(block) = union of predecessors' OUT (CFG-merge = union of taints);
    the per-instruction transfer generates taint (loads, lane-id CSR),
    kills it (immediate/uniform-CSR defs), or propagates it (any tainted
    source taints the dest).

    CONTROL DEPENDENCE rides on the same fixed point. Inside the open region
    of a lane-varying branch only some lanes are active, so a register or
    stack slot written there -- even with a constant -- holds the new value
    on those lanes and the old one on the rest. Among the lanes that stay
    active inside the region the value is still uniform, so the transfer
    above is right there; it stops being right where the masked-off lanes
    come back, which is the branch's IPDOM (where its JOIN lands). So every
    key written anywhere in the region of a lane-varying branch is tainted at
    IN(IPDOM), whatever the dataflow says about the value. Without this, `n`
    in `if (lane_varying) n = 8; for (i = 0; i < n; ...)` would reach the
    loop's back-edge as "defined by an immediate on every path" and the
    back-edge would be pruned while its trip count differs per lane.

    Both halves are monotone over a finite lattice, so the iteration
    converges. A branch is pruned iff EVERY register its condition reads is
    untainted at the branch.
    """
    n = len(fn.blocks)
    preds: dict[int, list[int]] = {i: [] for i in range(n)}
    for b in fn.blocks:
        for s in b.succ:
            if 0 <= s < n:
                preds[s].append(b.index)

    # Non-argument registers are indeterminate at entry -> tainted. Every
    # stack slot referenced anywhere in the function is likewise tainted at
    # entry: a slot is only proven uniform by a dominating uniform store, so
    # a never-written (or incoming) slot must default to lane-varying. Union
    # merge then keeps a slot uniform only where every path cleared it.
    all_slots: set[str] = set()
    frame_escaped = False
    slots_disabled = False
    for b in fn.blocks:
        for line in b.body:
            for op in _operands(line):
                slot = _sp_slot(op)
                if slot is not None:
                    all_slots.add(slot)
            mn = _mnemonic(line)
            ops = _operands(line)
            if not mn:
                # An `.insn` naming sp: treat as a frame-address escape
                # (cheap and conservative). NB: cannot use _registers_in on
                # a raw `.insn` line — its opcode/funct3 hex literals (e.g.
                # the `0x2` in `.insn i 0x0b, 0x2, ...`) lex as x-register
                # tokens (`x2` == sp). Only exact non-hex operand tokens
                # count as register names here.
                if line.strip().startswith(".insn"):
                    for tok in line.strip().split(",")[1:]:
                        tok = tok.strip().split("(")[-1].rstrip(")").strip()
                        if not tok.lower().startswith("0x") and \
                                REG_ALIASES.get(tok) == "sp":
                            frame_escaped = True
                continue
            if mn in STORE_MNEMONICS:
                # `sw sp, ...` spills the frame pointer itself -> escape.
                if _first_reg(ops) == "sp":
                    frame_escaped = True
                continue
            if mn in LOAD_MNEMONICS:
                # `lw sp, ...` rewrites sp from memory -> offset keys are
                # unreliable for the whole function.
                if _first_reg(ops) == "sp":
                    slots_disabled = True
                continue
            rd = _first_reg(ops)
            srcs = [r for op_ in ops[1:] for r in _registers_in(op_)]
            if rd == "sp":
                # Only the prologue/epilogue `addi sp, sp, imm` form keeps
                # constant offsets meaningful; anything else disables slot
                # tracking (audit finding 2: unchecked frame-constant-sp
                # assumption).
                if not (mn == "addi" and srcs == ["sp"]):
                    slots_disabled = True
            elif "sp" in srcs:
                # A frame address materialized into a register
                # (`addi rd, sp, imm` / `mv rd, sp` / `add rd, sp, x`).
                frame_escaped = True
    ctx = _SlotCtx(frozenset(all_slots), frame_escaped, slots_disabled)
    entry_taint = _pin(set(ALL_REGS - UNIFORM_ENTRY_ARGS - {"zero"}))
    entry_taint |= all_slots

    # Control-dependence taint injected at each block's entry: the keys
    # written inside the region of every lane-varying branch whose IPDOM is
    # that block. Grows as the fixed point finds more lane-varying branches.
    ctl_taint: dict[int, set[str]] = {i: set() for i in range(n)}

    def block_in(i: int, out: dict[int, set[str]]) -> set[str]:
        # Entry, and any unreachable block, start fully tainted
        # (conservative): only proven-uniform values may be pruned. The
        # entry block still merges its predecessors -- a function whose
        # first block is a loop header re-enters it with whatever the loop
        # body tainted.
        merged: set[str] = \
            set(entry_taint) if (i == 0 or not preds[i]) else set()
        for p in preds[i]:
            merged |= out[p]
        merged |= ctl_taint[i]
        return _pin(merged)

    def condition_tainted(b: Block) -> bool:
        before = _taint_before_terminator(b, inn[b.index], ctx)
        return any(r in before for r in _registers_in(b.terminator.text))

    cond_blocks = [b for b in fn.blocks
                   if b.terminator and b.terminator.kind == COND]

    inn: dict[int, set[str]] = {}
    out: dict[int, set[str]] = {}
    for i in range(n):
        inn[i] = set(entry_taint) if (i == 0 or not preds[i]) else set()
        out[i] = _taint_out(fn.blocks[i], inn[i], ctx)

    lane_varying: set[int] = set()
    changed = True
    while changed:
        changed = False
        for i in range(n):
            new_in = block_in(i, out)
            new_out = _taint_out(fn.blocks[i], new_in, ctx)
            if new_in != inn[i] or new_out != out[i]:
                inn[i] = new_in
                out[i] = new_out
                changed = True
        for b in cond_blocks:
            if b.index in lane_varying or not condition_tainted(b):
                continue
            lane_varying.add(b.index)
            ip = ipdom.get(b.index, -1)
            if not 0 <= ip < n:
                # No reconvergence block inside the function: instrumenting
                # this branch is a hard error at the call site, so there is
                # nowhere for the masked-off lanes to rejoin.
                continue
            written = _region_defined_keys(
                fn, _region_blocks(fn, b.index, ip), ctx)
            if not written <= ctl_taint[ip]:
                ctl_taint[ip] |= written
                changed = True

    # Taint only grows, and the last sweep changed nothing, so every
    # conditional branch outside `lane_varying` tested clean against the
    # final state.
    return {b.index for b in cond_blocks} - lane_varying


# ── Region coverage (nesting depth + call warnings) ────────────────────


def _region_blocks(fn: Function, branch: int, ipdom: int) -> set[int]:
    """Blocks strictly between `branch` and its `ipdom` (the open region)."""
    seen: set[int] = set()
    stack = [s for s in fn.blocks[branch].succ
             if s != ipdom and s != fn.exit_id]
    while stack:
        x = stack.pop()
        if x in seen or x == ipdom or x == fn.exit_id or x >= len(fn.blocks):
            continue
        seen.add(x)
        for s in fn.blocks[x].succ:
            if s not in seen and s != ipdom and s != fn.exit_id:
                stack.append(s)
    return seen


# ── Ret unification ────────────────────────────────────────────────────


def _unify_returns(fn: Function) -> None:
    """Rewrite every return to `j .Ldiv_ret_<fn>` and append one unified
    `.Ldiv_ret_<fn>: ret` block, when the function has >1 return site."""
    rets = fn.return_blocks()
    if len(rets) <= 1:
        return
    fn.unified = True
    for idx in rets:
        term = fn.blocks[idx].terminator
        assert term is not None
        term.kind = JUMP
        term.target = fn.ret_label
        term.text = f"\tj {fn.ret_label}"
    unified = Block(index=len(fn.blocks))
    unified.labels.append(fn.ret_label)
    unified.terminator = Terminator(RETURN, None, "\tret")
    fn.blocks.append(unified)
    fn.label_to_block[fn.ret_label] = unified.index


# ── Instrumentation ────────────────────────────────────────────────────


class Instrumenter:
    """Runs the full pass over the whole file, producing instrumented text."""

    def __init__(self, max_depth: int = DEFAULT_MAX_DEPTH,
                 prune_uniform: bool = True):
        self.max_depth = max_depth
        self.prune_uniform = prune_uniform
        self.join_counter = 0
        self.warnings: list[str] = []
        # Reporting counters over the whole file.
        self.kept_branches = 0
        self.pruned_branches = 0

    def run(self, source: str) -> str:
        out: list[str] = []
        for seg_kind, payload in _segment_file(source):
            if seg_kind == "passthrough":
                out.extend(payload)
            else:
                name, body = payload
                out.extend(self._instrument_function(name, body))
        return "\n".join(out) + "\n"

    def _instrument_function(self, name: str, body: list[str]) -> list[str]:
        fn = Function(name, body)
        fn.build_cfg()

        # Static check: reject indirect jumps and tail calls up front.
        for b in fn.blocks:
            term = b.terminator
            if term is None:
                continue
            if term.kind == INDIRECT:
                raise PassError(
                    f"{name}: indirect jump {term.text.strip()!r} "
                    f"(jump table / computed goto) -- not permitted; "
                    f"build with -fno-jump-tables and avoid function "
                    f"pointers on lane-varying data")
            if term.kind == TAIL:
                raise PassError(
                    f"{name}: tail call {term.text.strip()!r} to another "
                    f"function -- cross-function sibling calls are not "
                    f"supported; build with -fno-optimize-sibling-calls")

        _unify_returns(fn)
        fn.build_cfg()

        ipdom = _compute_ipdom(fn)
        rpo = _reverse_postorder(fn)

        # Prove which conditional branches are warp-uniform (no instrumentation
        # needed). Conservative by construction; a wrongly-pruned divergent
        # branch still panics loudly at runtime (cause 0x6, spec §2.6/§4.8.3).
        uniform = (_compute_uniform_branches(fn, ipdom)
                   if self.prune_uniform else set())

        # Assign a JOIN to every DIVERGENT (non-pruned) conditional branch.
        for b in fn.blocks:
            if b.terminator and b.terminator.kind == COND:
                if b.index in uniform:
                    self.pruned_branches += 1
                    continue
                self.kept_branches += 1
                jid = self.join_counter
                self.join_counter += 1
                label = f".Ldiv_join_{jid}"
                ip = ipdom[b.index]
                if ip == fn.exit_id or ip < 0:
                    raise PassError(
                        f"{name}: conditional branch in block {b.index} "
                        f"post-dominates only the virtual exit -- no "
                        f"reconvergence point exists even after ret "
                        f"unification (a diverged path would escape the "
                        f"function on a partial mask)")
                fn.branch_sites.append(
                    BranchSite(b.index, jid, label, ip))

        # Order JOINs inner-first at each shared IPDOM (descending RPO of
        # the owning branch block).
        by_ipdom: dict[int, list[BranchSite]] = {}
        for site in fn.branch_sites:
            by_ipdom.setdefault(site.ipdom, []).append(site)
        for ip, sites in by_ipdom.items():
            sites.sort(key=lambda s: rpo.get(s.block, 0), reverse=True)
            fn.blocks[ip].join_labels = [s.join_label for s in sites]

        self._check_nesting_depth(fn)
        self._warn_calls_in_regions(fn)

        lines = self._emit(fn)
        self._check_spans(fn, lines)
        return lines

    # -- emission -------------------------------------------------------

    def _emit(self, fn: Function) -> list[str]:
        site_by_block = {s.block: s for s in fn.branch_sites}
        out: list[str] = []
        for b in fn.blocks:
            for lbl in b.labels:
                out.append(f"{lbl}:")
            for jlabel in b.join_labels:
                out.append(f"{jlabel}:")
                out.append(JOIN_INSN)
            out.extend(b.body)
            if b.terminator is not None:
                if b.index in site_by_block:
                    site = site_by_block[b.index]
                    out.append(SETRPC_TEMPLATE.format(label=site.join_label))
                out.append(b.terminator.text)
        return out

    # -- static checks --------------------------------------------------

    def _check_nesting_depth(self, fn: Function) -> None:
        depth_at: dict[int, int] = {}
        for site in fn.branch_sites:
            for blk in _region_blocks(fn, site.block, site.ipdom):
                depth_at[blk] = depth_at.get(blk, 0) + 1
        max_regions = max(depth_at.values(), default=0)
        # v3 armed-rpc: one stack entry per divergent region (uniform
        # branches never push). Worst case assumes every nested region
        # diverges simultaneously.
        entries = max_regions * STACK_ENTRIES_PER_REGION
        if entries > self.max_depth:
            raise PassError(
                f"{fn.name}: worst-case divergence-stack nesting is "
                f"{max_regions} region(s) = {entries} entries (1 per "
                f"divergent region), exceeding --max-depth {self.max_depth}. "
                f"Reduce nesting or raise divergence_stack_depth / "
                f"--max-depth.")

    def _warn_calls_in_regions(self, fn: Function) -> None:
        covered: set[int] = set()
        for site in fn.branch_sites:
            covered |= _region_blocks(fn, site.block, site.ipdom)
        for b in fn.blocks:
            if b.index in covered and b.terminator \
                    and b.terminator.kind == CALL:
                self.warnings.append(
                    f"{fn.name}: call {b.terminator.text.strip()!r} is "
                    f"reachable from inside a divergent region; callee "
                    f"SETRPC nesting adds unknown runtime stack depth. Keep "
                    f"callees always_inline or prove the region uniform.")

    def _check_spans(self, fn: Function, lines: list[str]) -> None:
        # Map each SETRPC (by join label) and JOIN label to an instruction
        # index in the emitted stream, then bound the distance.
        setrpc_at: dict[str, int] = {}
        join_at: dict[str, int] = {}
        word_index = 0
        setrpc_re = SETRPC_RE  # derived from SETRPC_TEMPLATE (single source of truth)
        for line in lines:
            m = setrpc_re.search(line)
            if m:
                setrpc_at[m.group(1)] = word_index
            lm = LABEL_RE.match(line)
            if lm and lm.group(1).startswith(".Ldiv_join_"):
                join_at[lm.group(1)] = word_index
            word_index += _instruction_words(line)
        for label, s_idx in setrpc_at.items():
            j_idx = join_at.get(label)
            if j_idx is None:
                continue
            # Byte distance from the SETRPC instruction to its JOIN label =
            # (machine words between them, inclusive of the inserted
            # SETRPC/JOIN lines) * 4 bytes. Omits only assembler padding.
            span_bytes = abs(j_idx - s_idx) * BYTES_PER_INSTRUCTION
            if span_bytes > B_IMM_MAX_BYTES:
                raise PassError(
                    f"{fn.name}: SETRPC->{label} span is {span_bytes} bytes, "
                    f"over the B-type +-{B_IMM_MAX_BYTES} B reach. Split the "
                    f"region or shorten the function (out-line straight-line "
                    f"blocks, or make the arming branch provably uniform so it "
                    f"is pruned). The assembler will NOT catch this: it "
                    f"silently relaxes the SETRPC into a different "
                    f"instruction plus a jump.")


# ── File segmentation ──────────────────────────────────────────────────


def _segment_file(source: str):
    """Yield ('passthrough', [lines]) and ('function', (name, body)) tuples.

    A function body runs from its entry label line to (but excluding) its
    `.size` directive. Everything else passes through verbatim so the pass
    is a faithful identity on non-function text.
    """
    lines = source.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]  # drop the trailing newline's empty split

    func_names: set[str] = set()
    for line in lines:
        m = TYPE_FUNC_RE.match(line)
        if m:
            func_names.add(m.group(1))

    i = 0
    n = len(lines)
    passthrough: list[str] = []
    while i < n:
        line = lines[i]
        m = LABEL_RE.match(line)
        if m and m.group(1) in func_names and not m.group(2).strip():
            name = m.group(1)
            # Function body: this label line through the line before `.size`.
            body: list[str] = [line]
            i += 1
            while i < n:
                sm = SIZE_RE.match(lines[i])
                if sm and sm.group(1) == name:
                    break
                body.append(lines[i])
                i += 1
            if passthrough:
                yield ("passthrough", passthrough)
                passthrough = []
            yield ("function", (name, body))
            continue
        passthrough.append(line)
        i += 1
    if passthrough:
        yield ("passthrough", passthrough)


# ── Verifier ───────────────────────────────────────────────────────────


class Verifier:
    """Checks an already-instrumented file for the structural invariants."""

    def __init__(self):
        self.errors: list[str] = []

    def verify(self, source: str) -> bool:
        ok = True
        for seg_kind, payload in _segment_file(source):
            if seg_kind != "function":
                continue
            name, body = payload
            if not self._verify_function(name, body):
                ok = False
        return ok

    _SETRPC_RE = SETRPC_RE  # derived from SETRPC_TEMPLATE
    _JOIN_RE = JOIN_RE  # derived from JOIN_INSN

    def _verify_function(self, name: str, body: list[str]) -> bool:
        ok = True
        # Build the CFG of the instrumented body. SETRPC/JOIN `.insn` lines
        # are opaque body lines; `.Ldiv_join_*` labels start their blocks.
        try:
            fn = Function(name, body)
            fn.build_cfg()
        except PassError as exc:
            self.errors.append(f"{name}: {exc}")
            return False
        pdom = _compute_pdom(fn)

        setrpc_labels: list[str] = []
        join_labels: list[str] = []

        # 1. Every conditional branch is immediately preceded by a SETRPC,
        # and 3. its JOIN block post-dominates the branch block. A block's
        # SETRPC (if any) is the last SETRPC in its body before the COND
        # terminator.
        for b in fn.blocks:
            for lbl in b.labels:
                if lbl.startswith(".Ldiv_join_"):
                    join_labels.append(lbl)
            block_setrpc = None
            for line in b.body:
                m = self._SETRPC_RE.search(line)
                if m:
                    block_setrpc = m.group(1)
                    setrpc_labels.append(m.group(1))
            if b.terminator and b.terminator.kind == COND:
                if block_setrpc is None:
                    # A branch with no SETRPC was pruned as warp-uniform
                    # (--prune-uniform). That is legitimate: the structural
                    # invariant is only that a SETRPC that IS present is
                    # well-formed and its JOIN post-dominates. A wrongly
                    # pruned divergent branch is caught at runtime, not here
                    # (panic cause 0x6, spec §2.6/§4.8.3).
                    continue
                if not self._immediately_precedes(b, self._SETRPC_RE):
                    self.errors.append(
                        f"{name}: conditional branch "
                        f"{b.terminator.text.strip()!r} has a SETRPC in its "
                        f"block but not immediately preceding the branch")
                    ok = False
                    continue
                jblk = fn.label_to_block.get(block_setrpc)
                if jblk is None:
                    self.errors.append(
                        f"{name}: SETRPC references undefined JOIN label "
                        f"{block_setrpc}")
                    ok = False
                elif not (pdom[b.index] & (1 << jblk)):
                    self.errors.append(
                        f"{name}: JOIN block {block_setrpc} does not "
                        f"post-dominate its branch (block {b.index})")
                    ok = False

        # 2. SETRPC labels and JOIN labels are in 1:1 correspondence.
        if sorted(setrpc_labels) != sorted(join_labels):
            self.errors.append(
                f"{name}: SETRPC/JOIN labels not in 1:1 correspondence "
                f"({len(setrpc_labels)} SETRPC vs {len(join_labels)} JOIN)")
            ok = False

        return ok

    @staticmethod
    def _immediately_precedes(block: Block, setrpc_re) -> bool:
        """True iff the last non-trivial body line before the terminator is
        a SETRPC (no other instruction intervenes)."""
        for line in reversed(block.body):
            if _is_comment_or_fence(line):
                continue
            return bool(setrpc_re.search(line))
        return False


# ── CLI ────────────────────────────────────────────────────────────────


def _run_instrument(args) -> int:
    source = Path(args.input).read_text()
    inst = Instrumenter(max_depth=args.max_depth,
                        prune_uniform=args.prune_uniform)
    try:
        result = inst.run(source)
    except PassError as exc:
        print(f"divergence_pass: error: {exc}", file=sys.stderr)
        return 1
    for w in inst.warnings:
        print(f"divergence_pass: warning: {w}", file=sys.stderr)
    if args.output and args.output != "-":
        Path(args.output).write_text(result)
    else:
        sys.stdout.write(result)
    return 0


def _run_verify(args) -> int:
    source = Path(args.input).read_text()
    ver = Verifier()
    ok = ver.verify(source)
    if not ok:
        for e in ver.errors:
            print(f"divergence_pass: verify: {e}", file=sys.stderr)
        return 1
    print(f"divergence_pass: verify OK ({args.input})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Warp-divergence assembly instrumentation pass "
                    "(SETRPC/JOIN insertion over gcc -S output).")
    ap.add_argument("input", help="input .s file (gcc -S output)")
    ap.add_argument("-o", "--output", default="-",
                    help="output .s file ('-' for stdout, the default)")
    ap.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH,
                    help=f"max divergence-stack depth in entries "
                         f"(default {DEFAULT_MAX_DEPTH}); the pass rejects "
                         f"any function whose worst-case nesting exceeds it")
    ap.add_argument("--prune-uniform", dest="prune_uniform",
                    action="store_true", default=True,
                    help="prove warp-uniform branches (conservative register "
                         "taint analysis) and leave them uninstrumented "
                         "(default on)")
    ap.add_argument("--no-prune-uniform", dest="prune_uniform",
                    action="store_false",
                    help="instrument every conditional branch, even provably "
                         "warp-uniform ones (disables --prune-uniform)")
    ap.add_argument("--verify", action="store_true",
                    help="verify an already-instrumented file instead of "
                         "instrumenting; exit non-zero on any violation")
    args = ap.parse_args(argv)

    if args.verify:
        return _run_verify(args)
    return _run_instrument(args)


if __name__ == "__main__":
    raise SystemExit(main())
