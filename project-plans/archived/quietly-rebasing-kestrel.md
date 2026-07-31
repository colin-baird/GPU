# Plan: Per-Warp TMEM Base Register — Collapsing the `warp_id` Code Duplication

> **SUPERSEDED (2026-07-21)** by [`boldly-rebasing-heron.md`](boldly-rebasing-heron.md),
> which absorbs this plan as its Stage 1 (with fixes: the partial-mask panic site and
> test, the wrap-once-then-clamp row-sweep rule, the trace-field decision, and
> re-baselined gates) and re-sequences it *ahead* of the sizing/re-tile work.
> Do not implement from this file.

## Problem

TMEM rows are **immediate-only**, and this is forced, not arbitrary. `TMMA` is I-type with
both register fields already spent: `rs1` carries the activation SMEM base, and the `rd`
field carries the *weight* SMEM base (read as a source via a field mux, `has_rd = false`).
The register file has 2 read ports per bank (§7) and both are consumed. There is no field
left to name a TMEM row and no port left to read one with, so the row is always the literal
`imm12` (spec §2.2).

`gpu.h` propagates this to the frontend as an `"i"` asm constraint — the row must be a
compile-time literal at every call site. But warp `w` owns rows `16w … 16w+15` and `warp_id`
is a runtime CSR read, so `gpu_tmemz(16*warp_id + i)` cannot be a literal. The only way to
produce one is to **branch on `warp_id` into a path where the row is baked in**.

That duplication does not stop at the TMEM instruction. Because the `TMMA`s live inside the
K-strip round loop, the *entire enclosing loop body* is duplicated 8× — staging cursors, the
`MM_A_PASS` chain, `b_stage_units` calls, `TWAIT`, `__syncthreads()`, loop control. The
kernel comments record a second bind reinforcing the first: the arms are deliberately kept
**call-free**, because a call clobbers every caller-saved register and anything the allocator
then parks in a stack slot costs a 32-line scattered access per touch. Duplication is
required for correctness *and* wanted for performance.

**Measured cost** (`build/tests/matmul_shared_cc/matmul_shared_cc_kernel.elf`, commit 78d9137):

```
.text = 7,636 B of the 8,192 B IMEM — 93.2% full, 556 B (139 instructions) free
```

| Region | Range | Bytes | % |
|---|---|---|---|
| `_start` (crt0) | `0x000–0x0a8` | 168 | 2.2% |
| `mm_tmemz_for_warp` (8 arms × 16 `TMEMZ`) | `0x0a8–0x304` | 604 | 7.9% |
| `mm_epilog_for_warp` (8 arms × 16 `TMEMRD`+`SW`) | `0x304–0x940` | 1,596 | 20.9% |
| `kernel_main` | `0x940–0x1dd4` | 5,268 | 69.0% |
| ↳ *of which the 8 `MM_KB_LOOP` arms* | | *~4,400* | *~58%* |

Tensor-instruction census (decoded from the opcode/`funct3` fields of the ELF):
`TMEMZ` 128 (8×16), `TMEMRD` 128 (8×16), `TMMA.LO/HI` 32/32 (8×8), `TWAIT` 16,
`SETRPC`/`JOIN` 4/4. The tensor instructions themselves are 336 instructions = 1,344 B
(18% of `.text`). **The duplication they force is ~5,800 B — about 76% of `.text`.**

Consequences already being paid:
- The residual C-vs-`.S` performance gap cannot be closed: inlining the remaining cold
  helpers would close most of it and there are 556 bytes left.
- Phase 2 of `brightly-tiling-heron.md` (TMEM 128 → 256 rows) doubles rows-per-warp to 32
  and projects to **~9,970 B** — an overflow that forces an IMEM 8 → 16 KB bump (+8 M10K)
  as a prerequisite.

---

## Idea

Add **one 12-bit architectural register per warp**, `tmem_base[warp]`, and make every TMEM
row reference relative to it:

```
effective_row = (tmem_base[warp] + imm12) mod 4096
```

Every warp then runs the *same* code with `imm12 = 0…15`; the base supplies the warp's
region. A single small `warp_id` switch sets the base once at kernel start, and all three
duplicated blocks collapse to one copy each.

```c
switch (gpu_warp_id()) {              /* ~8 arms × 2 instructions = ~64 B, once */
    case 0: gpu_set_tmem_base(0);   break;
    ...
    case 7: gpu_set_tmem_base(112); break;
}
...
MM_TMEMZ_ALL16(0);                    /* one copy, shared by all warps */
MM_TMMA8(a_buf, cur, 0);              /* one copy */
MM_EPILOG_ALL16(0, c_ptr, stride);    /* one copy */
```

### Design decisions

**1. A custom instruction, not a CSR.** The user framing was "TMEM base CSR" and the
*concept* is right, but the mechanism should not be Zicsr. §6.4 supports exactly one CSR
encoding — `CSRRS rd, csr, x0` — for three read-only identity CSRs. Adding `CSRRW` means a
general CSR write path, a writable-vs-read-only CSR policy, and decode surface for encodings
the machine otherwise rejects. A single custom-opcode instruction with no operands is
strictly less hardware and reuses an existing, tested pipeline path. **Overturnable** — if a
CSR is wanted for toolchain reasons (stock compilers emitting `csrw`), say so and the plan
changes shape.

**2. Encoding: `custom-2` (`0b1011011`), `funct3 = 0x1`.** *Not* `custom-0 funct3 = 0x7`,
which is the last free slot in the tensor opcode and is the funct space §10 reserves for the
resident-weights flag. `custom-2` already hosts `TMEMLD` (a tensor op), has `0x1`, `0x4`–`0x7`
free, and its `funct3 = 0x0` occupant `BARRIER` is the exact structural sibling: I-type, no
operands, no writeback, consumed at issue.

```
TMEMBASE imm12   →   .insn i 0x5b, 0x1, x0, x0, imm
    rs1, rd ignored.  imm12 = the warp's TMEM base row.
    Effect: tmem_base[issuing warp] ← imm12
```

**3. Immediate-only base, consumed at issue.** No operands means no operand collection, no
execution unit, no writeback slot — and, critically, **no hazard**. A register-operand variant
(`TMEMBASE rs1`, letting software write `gpu_set_tmem_base(warp_id * 16)` with no switch at
all) would need operand collection, which puts multiple cycles between the write and its
visibility, which needs a per-warp "base pending" bit gating tensor-op issue. That is a
strictly larger machine for ~64 bytes of code. Recommend against for v1; record as future
work.

**4. No hazard, and here is the proof.** The functional model executes at issue in program
order (spec §2.2: *"the functional model computes each tile's full result at issue"*), and
`TMEMBASE` is likewise applied at issue. Therefore every `TMMA`/`TMEMZ`/`TMEMRD`/`TMEMLD`
resolves its effective row at issue using the base in effect at that point in program order.
A later `TMEMBASE` cannot retroactively alter an already-issued op, and an earlier one is
always visible. **No scoreboard bit, no issue gate, no new `WarpRestReason`.** This is the
single largest reason to prefer the immediate form.

**5. Wrap, then the existing clamp.** The add is a 12-bit adder and wraps modulo 4096
(matching the `imm12` range and `tmem_rows ≤ 4096` validator). The resulting row then meets
the *existing* §7.1 clamp-tolerant rule unchanged: out-of-range → silently dropped for
writes, all-zero for `TMEMRD`. No new fault path.

**6. Backward compatible by construction.** `tmem_base[]` resets to 0 on `CTRL.RESET` /
kernel launch (§6.6), so every existing kernel — all of which use absolute rows — is
**bit-identical**, including cycle counts. This is the primary regression gate.

**7. Warp-scoped, full active mask.** Like `BARRIER` and the tensor ops, `TMEMBASE` requires
a full active mask (§2.6). It joins the warp-scoped-op list in the divergence contract.

### Expected outcome

| | today | with `TMEMBASE` |
|---|---|---|
| `_start` | 168 | 168 |
| `mm_tmemz` | 604 | ~80 |
| `mm_epilog` | 1,596 | ~200 |
| `kernel_main` (1 arm + outer + base switch) | 5,268 | ~1,330 |
| **`.text`** | **7,636 (93% of IMEM)** | **~1,780 (22%)** |

A ~4.3× reduction, leaving ~6.4 KB free. **This retires the +8 M10K IMEM prerequisite from
`brightly-tiling-heron.md` Phase 2**, turning that phase into a pure `SimConfig` change
(0 additional blocks), and reopens the cold-helper inlining that would close most of the
residual C-vs-`.S` gap.

**Performance is expected to be neutral**, not improved. The switches run once per `(m,n)`
tile (~24 times on the prefill), not in the hot loop, and instruction fetch is from an IMEM
BRAM with no cache. Predicting otherwise would be wishful; the gate below asserts neutrality.

---

## Deliverables

Surfaces mirror `TWAIT`'s (`sim/src/decoder.cpp:298`, `warp_scheduler.cpp:257,472`,
`functional_model.cpp:160,338`), except that `TMEMBASE` needs **no issue gate** — it follows
`BARRIER`'s unconditional issue-consumed path, not `TWAIT`'s gated one.

1. **`sim/include/gpu_sim/isa.h`** — `FUNCT3_TMEMBASE = 0x1` in the `custom-2` group.
2. **`sim/include/gpu_sim/types.h`** — `InstructionType::TMEMBASE`.
3. **`sim/src/decoder.cpp`** — decode in the `custom-2` switch alongside `BARRIER` (`0x0`),
   `SHLD` (`0x2`), `TMEMLD` (`0x3`); `target_unit = SYSTEM`, `has_rd = false`, no sources.
   The remaining `custom-2` `funct3` values stay illegal.
4. **`sim/src/functional/functional_model.cpp`** — add `tmem_base_[MAX_WARPS]`; set it on
   `TMEMBASE`; apply `(base + imm12) & 0xFFF` at the four TMEM-touching sites
   (`TMMA.LO`, `TMMA.HI`, `TMEMZ`, `TMEMRD`, `TMEMLD`); clear in `reset()`.
5. **`sim/src/timing/warp_scheduler.cpp`** — consume at issue on the `BARRIER` path: advance
   PC, pop the instruction buffer, engage no unit, reserve no writeback-bitmap slot, add no
   `unit_busy_` countdown.
6. **`kernel_cc/include/gpu.h`** — `gpu_set_tmem_base(int base)` emitting
   `.insn i 0x5b, 0x1, x0, x0, %0` with an `"i"` constraint and a `"memory"` clobber
   (it must not be reordered across tensor ops). **Rewrite hardware-truth 4**: rows are now
   *base-relative* literals, and the per-warp switch idiom it documents is replaced by the
   set-once idiom.
7. **`kernel_cc/examples/matmul_shared_kernel.c`** — collapse `mm_tmemz_for_warp`,
   `mm_epilog_for_warp`, and the `MM_KB_LOOP` dispatch to single bodies; add the set-once
   base switch. Preserve the register-pinning discipline (`register ... asm("sN")`, the
   `__asm__("" : "+r"(G), "+r"(D))` cursor ties) — with the arms gone the allocator's job
   changes and register pressure must be re-verified, not assumed. Keep
   `REQUIRE_SPILL_INTERLEAVE`.
8. **No change** to `tools/divergence_pass.py` or `tools/spill_interleave_pass.py`: both
   treat `.insn` lines as opaque (`divergence_pass.py:244,261`). Confirm with their snapshot
   suites rather than by inspection.
9. **Tests** (test-author, adversarially against the spec):
   - decode: `custom-2 funct3 = 0x1` → `TMEMBASE`; `0x4`–`0x7` still illegal.
   - base applies to all five TMEM-touching ops, independently per warp (8 warps, 8 distinct
     bases, no cross-talk).
   - `(base + imm12)` wraps mod 4096; the wrapped row then hits the §7.1 out-of-range drop
     (write) / zero-return (`TMEMRD`).
   - `reset()` clears every warp's base.
   - **Ordering:** `TMMA(row=0)` → `TMEMBASE(64)` → `TMEMRD(row=0)` reads row 64, and the
     `TMMA` wrote row 0. This is the no-hazard claim; it must be a test, not a comment.
   - issue-consumed: reserves no writeback slot, sets no `unit_busy_`, never produces a
     `WarpRestReason`.
   - backward compat: a kernel that never issues `TMEMBASE` is bit-identical.
10. **Documentation sync** (trigger table):
    - `gpu_architectural_spec.md` — §2.2 (rewrite the "Immediate-only TMEM addressing"
      paragraph), §2.2.1, §2.4 (`custom-2` `funct3` map), §2.5 (issue-consumed instruction
      family), §3 (new per-warp architectural state), §6.6 (reset behavior), §7.1
      (effective-row definition), §9.1 (the split-K / per-warp-region idiom simplifies),
      §10 (note that `custom-0 0x7` remains reserved for the resident-weights flag).
    - `resources/perf_sim_arch.md` — decoder, functional model, warp scheduler.
    - `resources/kernel_cc_programming_model.md` — hardware-truth 4 and the tiling idiom.
    - `README.md` — the ISA summary lists the tensor instruction set.
    - `UNTESTED.md` — any behavior landed without targeted coverage.
    - `project-plans/archived/brightly-tiling-heron.md` — amend Phase 2 to drop the IMEM prerequisite
      and its +8 M10K, once this lands.

---

## Acceptance gates (run all; report actual numbers)

**Hard gate — regression.** `cmake -B build && cmake --build build -j8 && ctest --test-dir build`
green, including `divergence_pass`, `spill_interleave_pass`, `timing_naming_lint`,
`signal_diagram_ast_snapshot`.

**Backward-compatibility gate (run before touching the kernel).** Land deliverables 1–6 and
9 alone, leaving every kernel unmodified. Every workload benchmark must be **cycle-identical**
to baseline — not "within noise", identical. A nonzero delta means the decode or issue path
perturbed something and must be understood before proceeding.

**Code-size gate** (after deliverable 7):

| Metric | Baseline | Target | Fail if |
|---|---|---|---|
| `.text` | 7,636 B | **≤ 2,200 B** | > 3,000 B |
| `TMEMZ` count | 128 | **16** | ≠ 16 |
| `TMEMRD` count | 128 | **16** | ≠ 16 |
| `TMMA` count | 64 | **8** | ≠ 8 |
| Spill-interleave bails | 0 | **0** | any |
| `unique_lines_histogram` scatter | 0 | **0** | any |

Measure with `riscv64-unknown-elf-size -A` and an opcode/`funct3` census over
`riscv64-unknown-elf-objdump -d`, the same method that produced the Problem numbers.

**Performance-neutrality gate.** `matmul_shared_cc` prefill 128×768×768 within **±1%** of
554,482 cycles. A *regression* beyond that means the collapsed body changed register
allocation for the worse (deliverable 7's stated risk) — investigate spill counts before
accepting. A large *improvement* is equally suspicious and should be explained, not banked.

**A/B.** `python3 tools/bench_compare.py --baseline <pre-change ref>` across the suite.
**Delete `tools/.bench_history.db` first** — stale rows from an uncommitted tree produce
phantom deltas.

---

## Out of scope

- **Register-operand `TMEMBASE`** (`TMEMBASE rs1`) — would remove the last switch entirely,
  but needs operand collection plus a per-warp base-pending issue gate. Revisit only if a
  kernel appears that genuinely needs a runtime-computed base (dynamic tile scheduling, a
  persistent kernel). Not motivated by anything on the current roadmap.
- **`CSRRW` / general Zicsr write support** — see design decision 1.
- **Register-operand `TMMA` row** (a third operand read) — the expensive form of this fix;
  this plan exists precisely to avoid it.
- **`TWAIT imm>0` (`wait_group`)** — the largest remaining performance item, independent of
  this change. Separate plan.
- **The sizing migration itself** — `brightly-tiling-heron.md`. This plan is a *dependency
  reducer* for that plan's Phase 2, not a substitute for its Phase 1.

## Sequencing note

`brightly-tiling-heron.md` Phase 1 (the 32×128 transpose) is **independent** of this work —
it keeps 16 rows per warp and 8 arms, so IMEM is unaffected either way. Phase 1 is also the
higher-yield change (AI 9.7 → ~20, predicted 1.7× on the prefill) and should ship first
regardless. This plan is worth doing *before* Phase 2 and only if Phase 1's measurement
shows Phase 2 is warranted at all; if Phase 1 leaves the kernel compute-bound, the IMEM
pressure this plan relieves stops being on any critical path and the justification narrows to
the C-vs-`.S` gap alone.
