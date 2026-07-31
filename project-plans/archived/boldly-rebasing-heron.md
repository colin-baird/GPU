# Plan: TMEMBASE + Wishlist Sizing — Unified Matmul Capacity Migration

## STATUS (2026-07-21): Stages 1a/1b/2 landed; Stage 3 superseded by a measured, narrower follow-up

- **Stage 1a** (commit 52cb4b3): TMEMBASE landed exactly as specified; cycle-identical gate
  passed (all 15 workload benches and the DRAMSim3 prefill bit-for-bit at 567,900 cycles —
  the re-measured baseline for this tree; the plan's 554,482 was the stale figure).
- **Stage 1b** (commit f2e5913): `.text` 7,636 → 1,564 B (better than the ≤2,200 target),
  census exactly 16/16/8, spills 50 → 7, prefill −0.81% (within the ±1% window; explained:
  removed per-tile dispatch switches, issued instructions −14%).
- **Stage 2** (commit follows this note): capacity defaults + the 64×128 re-tile landed with
  one accepted deviation (line-aligned B fetch — required to realize `w_B=1`; the plan's
  "b_stage_units-style" sketch would have kept `w_B≈4`) and two fix-loop iterations on
  kernel-body overhead. **Final gate vs targets (as-committed tree): cycles 443,045 (PASS ≤450k),
  MAC/cyc 170.41 (PASS ≥170, at the line and layout-sensitive), DRAM 4.41 MB (miss 4.2),
  AI 17.1 (miss 18).** Versus pre-plan baseline:
  cycles −21.6%, DRAM −45%, MAC/cyc +27%, zero collateral on the other 14 benches, 67/67
  regression. Accepted by user decision with the misses recorded.
- **Recorded outcome per the Stage-2 gate note:** the run is no longer drain-bound
  (`twait_stall` 188,798 → 1,843; `mshr_stall` 225k → 53k; array duty 68% with
  `tensor_tile_cycles` ≈ the 294,912 floor). **The final-pass audit corrected the in-flight
  diagnosis of the remaining DRAM excess:** the A stream is exactly the modeled `w_A=2`;
  the ~56 excess lines/round are **per-warp spill-arena reloads** — 7 tp-relative loads of
  hoisted round-invariants per warp per round, missing ~always under the 128-line staging
  sweep of the 32-set L1. (The session's first diagnosis — A half-line re-fetch — was a
  confounded isolation: nw=8→4 halves A passes and warp count together. Recorded in
  `evenly-lining-egret.md`.)
- **Stage 3 as written below is superseded** by `project-plans/archived/evenly-lining-egret.md`:
  first eliminate the arena reloads (recompute lane-swizzle invariants from CSRs — the
  fix-loop's hoist-to-memory was a pessimization at a ~100% miss rate), then full-line A
  staging (`w_A→1`) at the existing 32 KB SMEM. Predicted after both: DRAM ≈ 2.8 MB,
  AI ≈ 27. The `TWAIT wait_group` item stays parked behind it.

**Supersedes** `brightly-tiling-heron.md` (TMEM/SMEM/IMEM sizing + re-tiling) and
`quietly-rebasing-kestrel.md` (per-warp TMEM base register). Both source plans were
reviewed against the code and spec (all citations verified, session of 2026-07-21); this
document merges them, inverts their sequencing, and collapses heron's Phase-1/Phase-2
geometry ladder into a single re-tile. Read this file only; the source plans carry
supersession banners.

## What changed in synthesis, and why

1. **TMEMBASE ships first** (was: heron Phase 1 first, kestrel "before Phase 2 if
   warranted"). Three reasons:
   - IMEM is 93.2% full (7,636 of 8,192 B, 556 B free). Any re-tile of the current
     8-arm kernel operates against that cliff: heron's own "staging instruction count
     within 5%" tolerance is ~380 B — most of the remaining headroom. TMEMBASE frees
     ~6.4 KB before the re-tile starts.
   - Collapsing the 8 duplicated `warp_id` arms *before* re-tiling means the re-tile
     edits one loop body, not eight. The re-tile is the riskiest kernel work in either
     plan (new swizzles, new staging partition, register pressure at the RV32 budget);
     doing it on the collapsed kernel roughly quarters the surface.
   - TMEMBASE is performance-neutral by design, so its gates (cycle-identical, then
     ±1% after the collapse) are only clean against an *unchanged* tiling. Land the
     ISA change while the baseline still exists.

2. **One re-tile, straight to 64×128** (was: 32×128 in Phase 1, then 64×128 in a
   usually-declined Phase 2). Heron staged the shapes because the 64×128 tile carried
   an IMEM prerequisite (+8 M10K for 32 rows/warp of duplicated arms). TMEMBASE
   retires that prerequisite: TMEM 128 → 256 rows is **zero additional M10K blocks**
   (native ×32 depth is 256 words; banks currently half-used) and, on the collapsed
   kernel, 32 rows/warp is a constant change, not a code-size event. Keeping the
   intermediate shape would cost a second full kernel rewrite + register-pressure
   round + validation cycle for a geometry we would immediately abandon. Both shapes
   require the identical SMEM 16 → 32 KB bump (see derivation), so the intermediate
   saves nothing anywhere.

3. **Heron Phase 3 stays gated and expected-declined**, but the recommendation flips
   from "grow SMEM to 64 KB for K_s=128" being one of two equal options to being the
   *preferred* option over TMEM-512/128×128 — equal AI and equal +32 blocks, but the
   K_s route also halves the number of K-strip rounds, and the full-drain `TWAIT`
   serialization (~45% of array idle) is a per-round cost. Same blocks, same AI,
   strictly fewer drains.

---

## Problem (carried from heron, numbers verified)

matmul sits at **53% of the 256 MAC/cyc array peak** (prefill 128×768×768: 554,482
cycles, 136 MAC/cyc, ~7.76 MB DRAM at ~14 B/cyc, commit 78d9137). For an SM-wide output
tile `M_t × N_t` accumulated over full K, with line-waste factors `w_A = 128/K_s`,
`w_B = max(1, 128/N_t)` (both operands row-major, stride ≫ tile edge):

```
AI_eff = (M_t · N_t) / (M_t·w_A + N_t·w_B)        [K cancels]
```

Today `128×32, K_s=64` → `4096 / (128·2 + 32·4) = 10.7`, → 9.7 with C write-through —
matches the measurement (14 B/cyc × 9.7 = 136 MAC/cyc). Saturating the array needs
AI ≥ 12 at the DDR3-800 wall (21.3 B/cyc), ≥ 18 at the 14 B/cyc actually sustained.
At AI 9.7 the ceiling is 207 MAC/cyc even with infinite MSHRs — the current tiling
cannot reach peak on this memory system at any latency.

A second, independent cost: TMEM rows are immediate-only (`TMMA` is I-type with both
register fields spent on SMEM bases — spec §2.2), so warp `w`'s rows `16w…16w+15`
force an 8-way `warp_id` switch whose arms duplicate the *entire* K-strip loop body.
Measured: the 336 tensor instructions occupy 1,344 B, but the duplication they force
is ~5,800 B — 76% of `.text`, leaving 556 B of IMEM.

## Target geometry — derivation

TMEM at 256 rows holds 8,192 INT32 accumulators (32 banks × 256 × 32b = 32 KB, still
one M10K per bank). Fixing area `M_t·N_t = 8192` and minimizing waste-weighted
perimeter `M_t·w_A + N_t·w_B` with `w_A = 2` (K_s=64), `w_B = 1` (N_t ≥ 128) gives
`N_t = 2·M_t` → **64×128, AI_eff = 8192/256 = 32** (≈29 with C write-through).
Rejected candidates, same accumulator budget:

| Shape | Perimeter cost | AI_eff | Why not |
|---|---|---|---|
| **64×128** | 64·2 + 128·1 = 256 | **32.0** | — (optimum) |
| 128×64 | 128·2 + 64·2 = 384 | 21.3 | w_B doubles below N=128 |
| 32×256 | 32·2 + 256·1 = 320 | 25.6 | N>128 buys no w_B, starves M |
| 128×128 | 256·2… needs 16,384 acc | 42.7 | needs 512-row TMEM: +32 M10K → Stage 3 territory |

Under the *current* 4,096-accumulator TMEM the optimum is 32×128 (AI 21.3) — heron's
Phase 1. That is the shape this plan skips: it needs the same 32 KB SMEM
(`2·K_s·(M_t+N_t) = 2·64·160 = 20,480 B > 16 KB`; the 64×128 tile needs
`2·64·192 = 24,576 B ≤ 32 KB`), delivers 21 instead of 32, and buys only a
measurement we no longer need to make (its gating question was whether to pay Phase
2's IMEM cost, which is now zero).

Bandwidth required for 100% array utilization at 64×128: per round of K_s=64, DRAM =
A 64 lines + B 64 lines = 16,384 B for 524,288 MACs = 2,048 cyc at peak → **8 B/cyc**,
against a 21.3 wall and 14 sustained. Deep margin; the run should exit the
memory-bound regime entirely.

Predicted totals for the 128×768×768 prefill: 12 tiles × 12 rounds × 16,384 B =
2.36 MB + 0.39 MB C write-through ≈ **2.75 MB** (+~0.3 MB residuals) vs 7.76 MB today.

---

## Stage 1 — `TMEMBASE`: per-warp TMEM base register

One 12-bit architectural register per warp; every TMEM row reference becomes

```
effective_row = (tmem_base[warp] + imm12) & 0xFFF
```

computed **once per instruction at issue**. The multi-row sweeps (`TMMA`'s 16-row
accumulate, `TMEMLD`) then index `effective_row + i` exactly as they index
`imm12 + i` today — the sweep does **not** re-wrap; rows past the last hit the
existing §7.1 clamp (out-of-range writes dropped, reads zero), identical to today's
behavior for large literals. This wrap-once-then-clamp rule goes in the spec verbatim.

Design decisions (carried from kestrel, all verified against code):

- **Custom instruction, not a CSR.** §6.4 supports exactly one CSR encoding
  (`CSRRS rd, csr, x0`, spec line 937); a writable CSR means a general CSR write path
  for one register. Overturnable if a toolchain reason appears.
- **Encoding: `custom-2` (0x5b), funct3 0x1** — verified free (`isa.h`: BARRIER 0x0,
  SHW 0x2, TMEMLD 0x3). Leaves `custom-0` funct3 0x7 reserved for the resident-weights
  flag (§10). `TMEMBASE imm12` = `.insn i 0x5b, 0x1, x0, x0, imm`; rs1/rd ignored.
- **Immediate-only, issue-consumed, no hazard.** No operands → no operand collection,
  no execution unit, no writeback slot. The functional model executes at issue in
  program order and `TMEMBASE` applies at issue, so every later TMEM op sees it and no
  earlier op can: no scoreboard bit, no issue gate, no `WarpRestReason`. Verified: the
  timing model copies `decoded.tmem_row` into `TensorOp` (`tensor_unit.cpp:20`) but
  never consumes it behaviorally — the functional model is the only row-resolving
  site, so the base applies in exactly one place.
- **Warp-scoped, full-mask.** Joins the partial-mask fatal-panic switch at
  `functional_model.cpp:156` (TMMA/TMEM_LOAD/TMEM_ZERO/TWAIT/BARRIER →
  `PANIC_PARTIAL_MASK_OP`). This is a code site and a test, not just a contract line.
- **Reset to 0** on construction, `reset()`, and the per-launch TMEM clear
  (`functional_model.cpp:36–46`, spec §6.6) — existing kernels are bit-identical.
- Register-operand `TMEMBASE rs1` is out of scope (needs operand collection + a
  base-pending issue gate); bases used here are literals ≤ 224, well inside imm12.

### Stage 1a deliverables — sim + intrinsic, kernels untouched

1. `sim/include/gpu_sim/isa.h` — `FUNCT3_TMEMBASE = 0x1` in the custom-2 group.
2. `sim/include/gpu_sim/types.h` — `InstructionType::TMEMBASE`.
3. `sim/src/decoder.cpp` — decode in the custom-2 switch beside BARRIER/SHLD/TMEMLD;
   `target_unit = SYSTEM`, `has_rd = false`, no sources; store `imm & 0xFFF`;
   funct3 0x4–0x7 stay illegal.
4. `sim/src/functional/functional_model.cpp` — `tmem_base_[GPU_MAX_WARPS]`; set on
   TMEMBASE; apply `(tmem_base_[warp] + d.tmem_row) & 0xFFF` at the four TMEM sites
   (lines 303 TMMA, 319 TMEMLD, 328 TMEMRD, 334 TMEMZ); add TMEMBASE to the
   partial-mask panic switch (line 156); clear at construction / `reset()` / launch.
5. `sim/src/timing/warp_scheduler.cpp` — issue-consumed on the BARRIER-style path
   (advance PC, pop buffer, no unit, no writeback reservation, no park; unlike TWAIT,
   no scan-time gate).
6. `kernel_cc/include/gpu.h` — `gpu_set_tmem_base(base)` emitting
   `.insn i 0x5b, 0x1, x0, x0, %0` with `"i"` constraint and `"memory"` clobber (must
   not reorder across tensor ops). Rewrite hardware-truth 4: rows are base-relative
   literals; per-warp switch idiom → set-once idiom.
7. **Trace:** `TraceEvent.tmem_row` reports the **effective** row. Check whether
   `trace_and_perf_counters.md` documents the field; update if so.
8. No change to `tools/divergence_pass.py` / `tools/spill_interleave_pass.py`
   (`.insn` lines are opaque, verified at `divergence_pass.py:240–264`); confirm via
   their snapshot suites, not inspection.
9. **Tests** (test-author, adversarial):
   - decode: custom-2 funct3 0x1 → TMEMBASE; 0x4–0x7 illegal.
   - base applies to all four TMEM-touching op sites, independently per warp
     (8 warps, 8 distinct bases, no cross-talk).
   - wrap-once-then-clamp: base near 4095 + TMMA's 16-row sweep → wrapped effective
     row, sweep overflow clamped per §7.1 (write dropped / TMEMRD zero).
   - **partial-mask TMEMBASE → `PANIC_PARTIAL_MASK_OP`.**
   - ordering (the no-hazard claim as a test): `TMMA(row=0)` → `TMEMBASE(64)` →
     `TMEMRD(row=0)` reads row 64; the TMMA wrote row 0.
   - issue-consumed: no writeback slot, no `unit_busy_`, no `WarpRestReason`.
   - `reset()` clears every warp's base.

**Gate 1a (run before touching any kernel):** full regression green
(`divergence_pass`, `spill_interleave_pass`, `timing_naming_lint`,
`signal_diagram_ast_snapshot` included) **and every workload benchmark
cycle-identical** — not "within noise", identical. Any delta means the decode/issue
path perturbed something; understand it before proceeding.

### Stage 1b deliverables — collapse the kernel, tiling unchanged

10. `kernel_cc/examples/matmul_shared_kernel.c` — keep today's 128×32 tiling exactly;
    collapse `mm_tmemz_for_warp`, `mm_epilog_for_warp`, and the 8 `MM_KB_LOOP` arms to
    single bodies with rows 0…15; add the set-once base switch
    (`case w: gpu_set_tmem_base(16*w)`). Preserve the register-pinning discipline
    (`register … asm("sN")`, the `__asm__("" : "+r"(G),"+r"(D))` cursor ties,
    `GPU_NOINLINE` where still needed); keep `REQUIRE_SPILL_INTERLEAVE`. With the arms
    gone the allocator's job changes — re-verify pressure, don't assume it.

**Gate 1b** (measure baseline on the current tree first — the numbers below are from
commit 78d9137 and must be re-measured if anything has landed since):

| Metric | Baseline | Target | Fail if |
|---|---|---|---|
| `.text` | 7,636 B | ≤ 2,200 B | > 3,000 B |
| TMEMZ / TMEMRD / TMMA count | 128 / 128 / 64 | **16 / 16 / 8** | ≠ |
| prefill cycles | 554,482 | within **±1%** | outside |
| Spill-interleave bails / `unique_lines_histogram` scatter | 0 / 0 | 0 / 0 | any |

Bit-exact output at all bench shapes. Method: `riscv64-unknown-elf-size -A` +
opcode/funct3 census over `objdump -d`. A regression beyond ±1% means the collapsed
body worsened allocation — investigate spills before accepting; a large *improvement*
is equally suspicious and must be explained, not banked.

---

## Stage 2 — capacity + the one re-tile (64×128)

### Deliverables

11. `sim/include/gpu_sim/config.h` — `shared_mem_size_words` 4096 → **8192**;
    `tmem_rows` 128 → **256**. Verified: no validator change needed
    (`config.cpp:76,92` admit both); no unit test hardcodes either default (clamp
    tests construct explicit small instances). **No IMEM change — the 8 → 16 KB bump
    and its +8 M10K are retired entirely** (post-collapse `.text` ≈ 2 KB; the re-tile
    adds ~1 KB).
12. `kernel_cc/examples/matmul_shared_kernel.c` — re-tile:
    - SM tile **64×128**, `K_s = 64`. Warp grid **2×4**: warp `w` owns
      `(m_band, n_block) = (w >> 2, w & 3)`, sub-tile 32(M)×32(N) = 1,024
      accumulators = TMEM rows `32w … 32w+31` via `gpu_set_tmem_base(32*w)`.
    - SMEM map per parity: A 2 strips × 2,048 B (one per m_band, shared by 4 warps)
      + B 4 strips × 2,048 B (one per n_block, shared by 2 warps) = 12,288 B; parity
      stride 12,288 B; double-buffered 24,576 B ≤ 32 KB.
    - Staging: 96 line-passes/round (A 32 + B 64) partitioned across warps
      (`b_stage_units` generalizes); vs 80 today for 2× the MACs/round.
    - Outer loop: `m_row += 64`, `n_col += 128`.
    - Register-pressure discipline as in 1b; `REQUIRE_SPILL_INTERLEAVE` stays.
13. **`num_warps` generalization** (replaces heron's underspecified option (a)):
    `n_blocks = min(num_warps, 4)`; `m_bands = num_warps / n_blocks`; **accept only
    `num_warps % n_blocks == 0`** — i.e. {1, 2, 3, 4, 8}; reject 5–7 in bench
    validation with a clear message. Warp sub-tile stays 32×32;
    `M_t = 32·m_bands`, `N_t = 32·n_blocks`.
14. `tests/matmul_shared_cc/matmul_shared_cc_bench.cpp` — shape validation becomes
    `M % M_t == 0`, `N % N_t == 0`, `K % 64 == 0` (at the default 8 warps: M % 64,
    N % 128). Audit every suite shape against the new constraints before landing
    (prefill 128×768×768 passes: 128 = 2·64, 768 = 6·128).
15. **`resources/fpga_resource_budget.md`** (new) — the M10K audit (GPRF 64, L1 32,
    SMEM 32, TMEM 32, IMEM 8, SFU 8, misc ~12 ≈ 188 of 557 on the Cyclone V SE
    5CSEBA6), the block-geometry rules that make both doublings free, DSP budget,
    headroom. Add to `AGENTS.md` Key References. Caveat prominently: these are
    geometry-rule estimates, not a Quartus fit; GPRF and L1 carry the estimation
    risk (worst case ~284 blocks / 51%) — back with a real synthesis run before the
    numbers are quoted anywhere load-bearing.

### Gates (report actual numbers, not verdicts)

Hard gate: full regression green. Correctness: bit-exact vs host reference at
existing shapes plus one exercising `M % 64` at the boundary (M=64) and one at
N=128 exactly. Then, prefill 128×768×768 on DRAMSim3:

| Metric | Baseline | Target | Fail if |
|---|---|---|---|
| DRAM bytes | 7.76 MB | **≤ 3.3 MB** | > 4.2 MB |
| AI (MAC/DRAM byte) | 9.7 | **≥ 24** | < 18 |
| Cycles | 554,482 | **≤ 340,000** | > 450,000 |
| MAC/cyc | 136 | **≥ 220** | < 170 |
| Staging instructions / MAC | — | ≤ baseline | regressed swizzle |
| Spill bails / line scatter | 0 | 0 | any |

If DRAM bytes hit target but cycles do not fall proportionally, the kernel has become
pipeline-bound — that is **success**, and it promotes `TWAIT imm>0` (`wait_group`) to
the top of the queue. Record which outcome occurred.

A/B: `python3 tools/bench_compare.py --baseline <pre-stage-2 ref>` across the full
suite to catch collateral damage on non-matmul benches. **Delete
`tools/.bench_history.db` first** — stale rows from an uncommitted tree produce
phantom deltas.

---

## Stage 3 — gated, expected declined

Proceed only if Stage 2 lands and the run is still demonstrably memory-bound (DRAM
duty > 70%, `mshr_stall` a material fraction of cycles). If Stage 2 leaves the kernel
compute/pipeline-bound — the predicted outcome at an 8 B/cyc requirement — **stop and
close this plan.**

If warranted: **SMEM 32 → 64 KB (+32 M10K), `K_s = 128`** → `w_A = 1`,
AI = 8192/192 = **42.7**. Preferred over the equal-AI, equal-cost alternative
(TMEM 512 rows, 128×128 tile) because halving the round count halves the per-round
`TWAIT` full-drain serializations (~45% of array idle) and leaves the per-warp row
count and epilog untouched. Decide by measurement, not by this document.

## Non-goal, expected to be retired: MSHRs 4 → 16

Little's law puts 4 MSHRs at ≈22 B/cyc — right at the wall — and today's 26 B/cyc
demand oversubscribes them (mean occupancy 4.7/4), which is why only 14 B/cyc is
delivered. Stage 2 drops demand to ~8 B/cyc → ~1.5 of 4 occupied. Re-measure after
Stage 2; expect this to close without being worked.

## Out of scope (merged)

- **`TWAIT imm>0` / `wait_group(N)`** — the largest remaining item after this plan
  (full-drain serialization); separate plan, sized by Stage 2's measurement.
- **Register-operand `TMEMBASE rs1`**, **`CSRRW`/Zicsr write path**, **register-operand
  `TMMA` row** — see Stage 1 design decisions.
- **Variable-N `TMMA`**, weight-reuse flag — spec §10 exclusions.
- **GEMV / small-M decode** — the cooperative kernel still degenerates at small M;
  separate split-K work. (Stage 2 *tightens* M to %64 at 8 warps; the small-M path
  was already degenerate and is explicitly not served here.)
- **RTL.** Everything is decoder/functional/scheduler + `SimConfig` + kernel + docs.
  The one cross-stage-relevant addition (TMEMBASE) is issue-consumed with no new
  cross-stage signal; SMEM/TMEM banks are already depth-parameterized.

## Documentation sync (trigger table, merged; same commits as the code)

- `gpu_architectural_spec.md` — §2.2 rewrite "Immediate-only TMEM addressing"
  (base-relative; wrap-once-then-clamp rule), §2.2.1, §2.4 custom-2 funct3 map, §2.5
  issue-consumed family, §2.6 warp-scoped-op list, §3 parameter table + new per-warp
  architectural state, §5.7 scratchpad size, §6.6 reset, §7.1 effective-row
  definition + TMEM geometry, §9.1 tiling guidance (2×4 grid, set-once base idiom),
  §10 (custom-0 0x7 still reserved; **also update the resolved-exclusion line ~1095**,
  which restates the immediate-only idiom).
- `resources/kernel_cc_programming_model.md` — hardware-truth 4, SMEM map, tiling
  guidance, new shape constraints.
- `resources/perf_sim_arch.md` — decoder/functional-model/warp-scheduler entries;
  the verbatim host-side shape constraints (~line 1023).
- `resources/trace_and_perf_counters.md` — only if `tmem_row` is documented (Stage 1
  deliverable 7).
- `README.md` — ISA summary (tensor instruction list) and line 24's
  "128 rows = 16 KB by default" / scratchpad size.
- `AGENTS.md` — Key References gains `fpga_resource_budget.md`.
- `UNTESTED.md` — anything landed without targeted coverage.
- `resources/onboarding.md` — no change expected (no build-time knob changes; IMEM
  bump retired).

## Baseline for reference (DRAMSim3, DE-10 Nano DDR3-800, commit 78d9137)

```
matmul_shared_cc, prefill 128×768×768, 8 warps
  cycles 554,482 · MACs 75,497,472 · 136.2 MAC/cyc (53.2%)
  DRAM ~7.76 MB · ~14.0 B/cyc (wall 21.3) · AI 9.73
  SMEM 12/16 KB · TMEM 128/128 rows · IMEM 7,636/8,192 B (.text 93.2%)
Traffic model (validates to 4%): A 4.72 + B 2.36 + C 0.39 = 7.47 MB
```
