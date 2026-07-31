# Spill-Interleave Pass — Implementation Plan

## Problem

kernel_cc kernels get a per-lane stack: `sp = __stack_top - flat_lane*1024`
(`flat_lane = warp_id*32 + lane_id`, `crt0.S`). Lane stacks are 1 KB apart, so
every compiler-emitted stack access (`sw/lw reg, off(sp)`) executed by a
32-lane warp touches **32 cache lines 1 KB apart** — and stores write-allocate
each line. One residual spill on a hot path costs more DRAM traffic than an
entire staging pass. This is the dominant residual gap of the C matmul port
(commit 353bdf5): ~1,112 32-line scattered accesses per prefill run ≈ 100% of
its remaining excess DRAM traffic vs the hand-written assembly.

Real GPUs solve this by *interleaving* thread-local memory so that same-slot
accesses across a warp coalesce. This pass retrofits that layout at the
assembly level.

## Idea

Reinterpret the existing per-warp stack block (32 KB per warp: warp w owns
`[__stack_top - (w+1)*32768, __stack_top - w*32768)`, identical extent to
today's 32 contiguous lane stacks) as an **interleaved arena**: virtual stack
word `k` (k-th word below the lane's stack top) of lane `l` lives at

```
phys(w, k, l) = T_w - (k+1)*128 + l*4        where T_w = __stack_top - w*32768
```

All 32 lanes' copies of the same slot form ONE 128-byte line. A uniform spill
becomes a 1-line coalesced access instead of a 32-line scatter.

`sp` remains untouched as a *virtual* stack pointer (dead reckoning only —
never dereferenced after the rewrite). A reserved register **`tp`** carries the
swizzled image of `sp` (the physical address of the word at virtual `sp` for
this lane). **`gp`** is a permanent scratch. Both are RISC-V fixed registers:
GCC never allocates them, and this freestanding target uses neither (verify:
`crt0.S` sets neither; `gpu_kernel.ld.in` defines no `__global_pointer$`, so
linker gp-relaxation is inert — confirm and add `-mno-relax` only if needed).

### Invariant and rewrite rules

Let `tp` = physical address of the word at current `sp`. Then for an access at
`off(sp)` (off ≥ 0, off word index `off>>2`, byte-in-word `off&3`):

```
phys = tp + (off>>2)*128 + (off&3)
```

1. **Stack access** `OP r, off(sp)` where OP ∈ {lw, sw, lh, lhu, lb, lbu, sh,
   sb} and base is `sp`: let `N = (off>>2)*128 + (off&3)`.
   - If `N <= 2047`: rewrite to `OP r, N(tp)`.
   - Else: rewrite to `li gp, N` ; `add gp, gp, tp` ; `OP r, 0(gp)`.
   (Always use `gp` as scratch — do NOT use the load's own `rd`; that breaks
   for `rd = x0` and buys nothing.)
2. **Frame adjust** `addi sp, sp, IMM` (only sp,sp form): keep it, and append
   the tp mirror. `Δtp = IMM*32` (moving sp down by IMM bytes moves the
   physical cursor down by (IMM/4)*128 = IMM*32).
   - If `IMM*32` fits imm12: `addi tp, tp, IMM*32`.
   - Else: `li gp, IMM*32` ; `add tp, tp, gp`.
3. **`tp` initialization** (in `crt0.S`, right after sp setup, ~4 instrs,
   unconditional — harmless if the pass bails):
   `tp = __stack_top - warp_id*32768 - 128 + lane_id*4`
   (the `-128` accounts for the "(k+1)" in the mapping: at depth 0, tp points
   at the phys word for a hypothetical slot at sp itself; the first frame's
   `addi sp,sp,-N` mirror moves it to the frame's slot 0 block. The top 128 B
   of each warp block go unused — acceptable.)

The mapping is a pure function of virtual address, so **cross-function
relationships survive transparently** — including stack-passed outgoing
arguments (caller stores at its `off(sp)`, callee reads the same virtual
address via its own sp + frame offset; both sides swizzle identically through
the shared tp bookkeeping). No special-casing of call sites is needed.

## Safety analysis — bail conditions (ALL-OR-NOTHING per translation unit)

The rewrite is only sound for frame slots whose address is never *taken* (a
raw pointer into an interleaved frame would step into a neighboring lane's
words). Spill slots and named locals kept in sw/lw-only form qualify;
address-taken locals do not. Detection is textual, per function, and if ANY
function fails, the ENTIRE kernel is left unrewritten (mixed layouts would
alias: swizzled and raw addressing reuse the same memory block).

Bail (leave whole file unchanged, emit a prominent warning) on any of:

- `sp` used anywhere other than: memory-access base (`off(sp)`) in the listed
  OP set, or `addi sp, sp, imm`. This catches `addi rd, sp, imm` (address
  taken / frame pointer setup), `mv rd, sp`, `sub sp, sp, rN` (large or
  dynamic frames), sp as an ALU source, etc.
- A stack access with negative offset, or an OP outside the listed set with an
  `(sp)` base (e.g. any atomic/float — shouldn't exist on rv32im).
- Any parse ambiguity: when unsure, bail. Correctness over coverage.

Additional **hard error** (not bail — today this is silent corruption):
statically bound the worst-case virtual stack depth and error if it exceeds
`STACK_PER_LANE` (1024 B). Build the call graph from direct `call`/`jal`
targets; max-chain sum of frame sizes (from each function's prologue
`addi sp,sp,-N`). If an indirect call (`jalr` to a non-`ra` target used as a
call) exists, fall back to sum-of-all-frames as the bound; if recursion is
detected, skip the check with a warning.

Notes:

- rv32im with `-march=rv32im` emits no compressed instructions, no FP. The
  existing flags `-fno-jump-tables -fno-optimize-sibling-calls` already
  forbid the constructs that would complicate CFG reasoning.
- `.cfi_*` directives referencing sp are unwind metadata — ignore them (no
  unwinder exists; optionally strip).
- The rewrite adds straight-line instructions only; it never alters the CFG.
- Divergence-mask semantics are unchanged: an inactive lane neither wrote nor
  reads its interleaved copy, exactly as with the contiguous stack.
- `tp`/`gp` are lane-varying values; that is fine — they are only ever memory
  operands, never branch inputs. The divergence pass's taint analysis already
  treats `sp` (lane-varying today) the same way.

## Pipeline position

`add_gpu_kernel()` builds: compile `-S` → `divergence_pass.py` → assemble/link.
Insert the spill pass **between compile and the divergence pass**:

```
compile -S  →  spill_interleave_pass.py  →  divergence_pass.py  →  as/ld
```

Rationale: the divergence pass runs its CFG/IPDOM analysis and its static span
checks on the final instruction stream; inserting instructions after it could
invalidate its span/depth checks. The spill pass's inserted `li/add`
instructions are plain ALU ops the divergence pass handles natively.

## Deliverables

1. **`tools/spill_interleave_pass.py`** — the pass. Mirror
   `tools/divergence_pass.py` conventions: stdin/file-in→file-out CLI, textual
   line-based rewriting, clear diagnostics. Options:
   - `--require` : exit non-zero on bail instead of copying through
     (for kernels where interleaving is load-bearing).
   - default: bail-to-unchanged with a warning on stderr.
2. **`kernel_cc/runtime/crt0.S`** — add the unconditional 4-instruction tp
   init after sp setup (warp_id/lane_id are already in registers there).
   Verify crt0 itself never touches the stack (it must not; if it does, that
   is a bug to surface, not paper over).
3. **`kernel_cc/cmake/AddGpuKernel.cmake`** — insert the pass stage; add
   `add_gpu_kernel()` options `NO_SPILL_INTERLEAVE` (skip the stage) and
   `REQUIRE_SPILL_INTERLEAVE` (pass `--require`). Default: stage enabled.
   Set `REQUIRE_SPILL_INTERLEAVE` on `matmul_shared_cc_kernel` so a future
   source change that triggers a bail fails the build loudly rather than
   silently regressing to scattered spills.
4. **`kernel_cc/runtime/gpu_kernel.ld.in`** — ensure `__stack_top` is
   `ALIGN(128)` (so interleaved 128 B blocks are line-aligned; if it is only
   16-aligned today, every "coalesced" access would straddle two lines).
5. **Tests** — mirror the divergence-pass harness
   (`tools/test_divergence_pass.py` + `tests/divergence_pass/` fixtures,
   CTest-registered):
   - `tools/test_spill_interleave_pass.py` + `tests/spill_interleave_pass/`
     fixtures with expected-output snapshots:
     a. small function with word spills, small frame (imm12 path);
     b. frame large enough to force the `li gp` path;
     c. sub-word (`lb/sh`) accesses;
     d. multi-function file incl. callee-saved saves and a call;
     e. bail fixture: `addi rd, sp, imm` (address-taken) → output identical
        to input, warning emitted;
     f. hard-error fixture: call-chain frame depth > 1024.
   - Register in CTest next to `divergence_pass`.
6. **Docs** (same commit):
   - `AGENTS.md` Project Structure: add the two new tools/ entries and the
     fixture directory.
   - `resources/kernel_cc_programming_model.md`: update §3 ("spills are 32×
     costly") — with the pass active, a uniform spill is a single coalesced
     line; keep the old cost description for the bail case; document the two
     `add_gpu_kernel` options and the bail conditions (the "residual
     contract" now includes "don't take addresses of locals if you need
     interleaved spills").
   - `README.md`: one-line mention alongside the existing divergence-pass
     build-stage description.

## Acceptance gates (run all; report actual numbers)

1. Full build clean; `ctest` green including the new test target
   (62+ tests, was 61).
2. All kernel_cc benches verify on the fixed backend:
   `gemv_cc`, `matmul_shared_cc`, `softmax_cc`, `rmsnorm_cc`,
   `gemv_ragged_cc` (divergent kernel — exercises masked-spill semantics).
3. `matmul_shared_cc_bench --json` (DRAMSim3, DDR3_4Gb_x16_800.ini):
   - default shape: `unique_lines_histogram[31] == 0` (the kernel has no
     legitimate 32-line access; today it shows ~332).
   - default shape: total_cycles strictly < 124291 (current C baseline).
   - `--m=128 --n=768 --k=768`: total_cycles strictly < 792475 (current C
     baseline; expectation ≈ 600–650K, ratio to asm ~1.1×; asm reference is
     554482 — do not expect to beat it).
4. The .S benches are untouched and unchanged in output:
   `run_workload_benchmarks.sh` RESULT lines for `matmul`/`matmul_shared`
   identical to before.
5. Snapshot tests pass; the bail fixture produces byte-identical output.

## Out of scope

- No simulator (C++) changes. No spec changes (this is a software ABI/tooling
  change; the architectural spec is unaffected).
- No changes to `divergence_pass.py`.
- No attempt to rewrite hand-written `.S` kernels (they don't spill).
- `-fcall-saved-*` experiments (separate follow-up).

## Baseline numbers for reference (DRAMSim3)

| Bench | Shape | Cycles | scatter32 |
|---|---|---|---|
| matmul_shared_cc (C) | 128×128×128 | 124291 | 332 |
| matmul_shared_cc (C) | 128×768×768 | 792475 | 1112 |
| matmul_shared (.S) | 128×128×128 | 20314 | 0 |
| matmul_shared (.S) | 128×768×768 | 554482 | 0 |
