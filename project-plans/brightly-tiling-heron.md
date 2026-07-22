# Plan: Migrate to Wishlist Sizing — TMEM / SMEM / IMEM Capacity and the Re-tiling That Uses It

> **SUPERSEDED (2026-07-21)** by [`boldly-rebasing-heron.md`](boldly-rebasing-heron.md),
> which merges this plan with `quietly-rebasing-kestrel.md`, sequences TMEMBASE first,
> and collapses the Phase-1 (32×128) / Phase-2 (64×128) ladder into a single re-tile at
> 64×128 — the IMEM prerequisite that motivated the split is retired by TMEMBASE.
> Do not implement from this file.

## Problem

The matmul benches sit at **53% of the 256 MAC/cyc array peak** (prefill 128×768×768:
554,482 cycles, 136 MAC/cyc, ~7.76 MB DRAM traffic at ~14 B/cyc). The roofline decomposition
says this is a *tile shape* problem, not a bandwidth problem, and the fix is capacity that
the current BRAM allocation already pays for but does not address.

**Roofline, from first principles.** For an SM-wide output tile `M_t × N_t` accumulated over
the full K reduction, DRAM traffic is `K(M_t + N_t)` and MACs are `M_t·N_t·K`, so

```
AI = (M_t · N_t) / (M_t + N_t)          [area / perimeter — K cancels]
```

with per-operand line-waste factors `w_A = 128/K_s` and `w_B = 128/N_t` (both operands are
row-major with a stride far larger than a tile edge, so a strip narrower than the 128 B line
wastes the line):

```
AI_eff = (M_t · N_t) / (M_t·w_A + N_t·w_B)
```

Today's kernel is `M_t=128, N_t=32, K_s=64` → `w_A=2, w_B=4`:

```
AI_eff = 4096 / (128·2 + 32·4) = 10.7   → 9.7 including C write-through
14 B/cyc × 9.7 MAC/B = 136 MAC/cyc = 53%     ✓ matches the measurement
```

Saturating the array needs `AI ≥ 256/21.3 = 12` at the DDR3-800 wall, or `≥ 18` at the
14 B/cyc currently sustained. **We are below both.** Worse, at AI 9.7 the ceiling is
`21.3 × 9.7 = 207 MAC/cyc = 81%` even with infinite MSHRs — the current tiling cannot reach
peak on this memory system at any latency.

**Why capacity is the lever.** `AI_eff` is maximized subject to `M_t·N_t ≤ TMEM_accumulators`
and `2·K_s·(M_t + N_t) ≤ SMEM` (double-buffered staging). At today's 4096 accumulators and
16 KB SMEM, every double-bufferable shape lands on **AI ≈ 16** — a flat plateau, because the
line-waste saved on one operand is paid on the other when the perimeter is fixed by the area.
Growing SMEM alone breaks the plateau; growing TMEM raises the ceiling above it.

**Why it is nearly free.** BRAM audit of the current design (estimates from M10K geometry
rules, not a Quartus fit — see Deliverable 5):

| Structure | Geometry | Logical | M10K | Block util |
|---|---|---|---|---|
| GPRF | 32 banks × 256 words × 32b, 2R1W (2 replicas) | 32 KB | 64 | 100% |
| L1 data | 32 lines × 128 B, 1024-bit extract width | 4 KB | 32 | **12%** |
| SMEM | 32 banks × 128 words × 32b | 16 KB | 32 | **50%** |
| TMEM | 32 banks × 128 rows × 32b | 16 KB | 32 | **50%** |
| IMEM | 2048 × 32b | 8 KB | 8 | 100% |
| SFU table | 1040 × 32b, 2 lanes | 4 KB | 8 | 50% |
| Reconvergence stack, FIFOs, MSHRs | — | ~36 Kb | ~12 | — |
| **Total** | | | **≈188** | |

**188 of ≈557 M10K blocks (34%)** on the DE-10 Nano's Cyclone V SE 5CSEBA6 (5,570 Kbit ≈
5.5 **Mbit**, not MByte). The M10K native ×32 config is 256 words × 32 bits = 8,192 usable
bits, and SMEM/TMEM banks currently hold 128 words = 4,096 bits each. **Doubling either to
256 words/bank costs zero additional blocks.**

---

## Idea

Three gated phases, ordered so the cheapest and highest-yield change ships first and each
later phase is justified by the previous phase's measurement rather than by this document.

| Phase | TMEM | SMEM | IMEM | Tile `M_t×N_t` | `K_s` | rows/warp | AI_eff | ΔM10K |
|---|---|---|---|---|---|---|---|---|
| **0** today | 16 KB | 16 KB | 8 KB | 128×32 | 64 | 16 | **9.7** (measured) | — |
| **1** | 16 KB | **32 KB** | 8 KB | **32×128** | 64 | 16 | **~19–21** | **0** |
| **2** | **32 KB** | 32 KB | **16 KB** | **64×128** | 64 | 32 | ~29–32 | +8 |
| **3** | 32 KB | **64 KB** | 16 KB | 64×128 | **128** | 32 | ~40–43 | +40 |

Required DRAM bandwidth for 100% array utilization at each step: **26 → 12 → 8 → 6 B/cyc**
against a 21.3 B/cyc wall and 14 B/cyc currently sustained.

**Phase 1 is the whole plan.** It drops the bandwidth requirement from 26 B/cyc (above the
wall — structurally unreachable) to ~12 B/cyc (below what is already measured), which should
move the kernel from memory-bound to compute/pipeline-bound in one step, for zero BRAM
blocks and zero ISA change. Phases 2 and 3 buy progressively less and are expected to be
declined; they are specified so the decision is a measurement rather than a guess.

### Phase 1 in detail — the transpose that costs nothing

The tile is *transposed*, not enlarged: 128×32 → 32×128, same 4096 accumulators, same 128
TMEM rows, same 16 rows per warp, same 8-way `warp_id` immediate switch. Warps move from an
8×1 M-strip to a **2×4 grid**:

```
warp w  owns  (m_band, n_block) = (w >> 2, w & 3),  TMEM rows 16w .. 16w+15   [UNCHANGED]
  A strip for m_band b  — shared by 4 warps (was: private per warp)
  B strip for n_block j — shared by 2 warps (was: shared by 8)
```

Per K-strip round (`K_s = 64`), the SMEM fill and the instruction count are **identical** to
today; only the DRAM line efficiency changes:

| | today (128×32) | Phase 1 (32×128) |
|---|---|---|
| SMEM staged / round | A 8192 + B 2048 = **10240 B** | A 2048 + B 8192 = **10240 B** |
| Staging passes / round | 64 + 16 = **80** | 16 + 64 = **80** |
| TMMA / warp / round | **8** | **8** |
| **DRAM read / round** | A 128 lines + B 64 lines = **24576 B** | A 32 lines + B 64 lines = **12288 B** |

Same work, **exactly half the DRAM traffic**. That 2× is the entire Phase 1 thesis and is the
primary acceptance gate.

SMEM map (per parity, ×2 for the ping-pong): 2 A strips × 1024 B + 4 B strips × 2048 B =
10240 B → **20480 B double-buffered**, which is why SMEM must go to 32 KB. It does not fit in
16 KB; this is the one hard dependency in Phase 1.

### Phase 2 in detail — and why IMEM is not optional there

Phase 2 doubles TMEM to 256 rows so the tile can grow to 64×128 (8192 accumulators, 16
sub-tiles of 16×32). With 8 warps that is **2 sub-tiles per warp = 32 TMEM rows per warp**,
which doubles the `TMEMZ`/`TMEMRD` literal-baked switch arms. The current 8 arms already
consume 6.7 KB of the 8 KB IMEM. **IMEM 8 → 16 KB is a prerequisite of Phase 2, not a
separate wish** — that is what makes Phase 2 cost +8 blocks rather than 0.

### Non-goal, retired by Phase 1: MSHRs 4 → 16

The prior bottleneck ranking put "more MSHRs" second, on the grounds that Little's law
(`4 × 128 B / 23 cyc ≈ 22 B/cyc`) caps staging concurrency right at the DDR3 wall and that
mean MSHR occupancy at today's 26 B/cyc demand is 4.7 of 4 — oversubscribed, which is *why*
only 14 B/cyc is delivered. Phase 1 drops demand to ~12 B/cyc → **2.2 of 4 MSHRs occupied
(54%)**, comfortably out of the queueing regime. Re-measure after Phase 1; expect this item
to close without being worked.

---

## Deliverables

1. **`sim/include/gpu_sim/config.h`** — `shared_mem_size_words` 4096 → **8192** (Phase 1);
   `tmem_rows` 128 → **256** and `GPU_INSTR_MEM_BYTES` 8192 → **16384** (Phase 2 only).
   No validator changes needed: `tmem_rows ≤ 4096` and `shared_mem_size_words ≥ 1` already
   admit the new values (`sim/src/config.cpp:76,92`).

2. **`kernel_cc/examples/matmul_shared_kernel.c`** — re-tile to the 2×4 warp grid.
   - `warp_id → (m_band, n_block)` decomposition replaces the pure-M assignment.
   - `a_lane_dest_remat` / `b_lane_dest_remat` swizzles and the SMEM parity map re-derived
     for the new strip geometry (A 2×1024 B, B 4×2048 B, parity stride 10240 B).
   - `b_stage_units` generalizes to partitioning 64 B-passes + 16 A-passes across warps.
   - Outer loop: `m_row += 32`, `n_col += 128` (was `+= num_warps*16`, `+= 32`).
   - **Register-pressure discipline is a hard constraint here**, not a nicety: the kernel sits
     at the RV32 allocatable budget today and every added live value spills. Preserve the
     `register ... asm("sN")` pinning, the `GPU_NOINLINE` switch arms, and the
     `__asm__("" : "+r"(G), "+r"(D))` cursor ties. Build keeps `REQUIRE_SPILL_INTERLEAVE` so
     a spill-interleave bail fails loudly.

3. **`tests/matmul_shared_cc/matmul_shared_cc_bench.cpp`** — host-side shape validation
   changes from `N % 32 == 0, K % 64 == 0, M % (num_warps*16) == 0` to
   **`N % 128 == 0, K % 64 == 0, M % 32 == 0`**. Note this *loosens* M (32 vs 128) and
   *tightens* N (128 vs 32). Audit every bench shape in the suite against the new constraint
   before landing; the 128×768×768 prefill passes (768 = 6×128).

4. **`num_warps` coupling.** The 2×4 grid assumes 8 warps. `SimConfig::num_warps` defaults to
   4, but `matmul_shared_cc_bench` overrides it to `MAX_WARPS` (= 8) by default
   (`matmul_shared_cc_bench.cpp:72`) — so the benchmarked path is 8 and the headline numbers
   are unaffected. The bench does, however, accept `--num-warps` down to 1
   (`matmul_shared_cc_bench.cpp:172`), and the current kernel handles any count via
   `gpu_num_warps()`. A fixed 2×4 grid would silently miscompute on that path. Pick one:
   - **(a) generalize the grid** to `(num_warps/4) × 4` for `num_warps ≥ 4`, falling back to
     `1 × num_warps` below (4 warps → 1×4, `M_t=16, N_t=128`, AI ≈ 12.8 — still better than
     today's 9.7). Preferred: keeps the CLI honest.
   - **(b) reject `num_warps != 8`** in the bench's validation with a clear message.
     Cheaper, but narrows an existing capability.

5. **`resources/fpga_resource_budget.md`** (new) — the M10K audit table above, the
   block-granularity rules that make the doubling free, the DSP budget, and the standing
   headroom figure. There is no existing artifact for device-resource accounting and this
   plan's central claim depends on one. Add to `AGENTS.md` Key References.

6. **Documentation sync** (trigger table):
   - `gpu_architectural_spec.md` — §3 parameter table (`tmem_rows`, `shared_mem_size_words`,
     IMEM), §5.7 scratchpad size, §7.1 TMEM geometry, §9.1 tiling guidance (the split-K
     framing should gain the 2×4 grid as the recommended shape).
   - `resources/kernel_cc_programming_model.md` — SMEM map, tiling guidance, the new shape
     constraints.
   - `README.md` — line 24 quotes "TMEM ... 128 rows = 16 KB by default" and the scratchpad
     size; both go stale.
   - `resources/perf_sim_arch.md` — the host-side shape constraints are quoted verbatim
     (~line 1023).
   - `resources/onboarding.md` — only if the build-time IMEM knob changes in Phase 2.
   - `UNTESTED.md` — entry for anything landed without targeted coverage.

---

## Acceptance gates (run all; report actual numbers, not verdicts)

**Hard gate — regression.** `cmake -B build && cmake --build build -j8 && ctest --test-dir build`
green, including `divergence_pass`, `spill_interleave_pass`, `timing_naming_lint`, and
`signal_diagram_ast_snapshot`.

**Correctness.** `matmul_shared_cc_bench` output matches its host reference bit-exactly at
the existing shapes plus at least one shape exercising the new `M % 32` looseness (e.g.
M=32) and one at `N = 128` exactly.

**Phase 1 primary gate — the 2× DRAM claim.** On the 128×768×768 prefill under the DRAMSim3
backend:

| Metric | Baseline | Phase 1 target | Fail if |
|---|---|---|---|
| DRAM bytes | 7.76 MB | **≤ 4.2 MB** | > 5.0 MB (the 2× did not materialize) |
| AI (MAC / DRAM byte) | 9.7 | **≥ 18** | < 15 |
| Cycles | 554,482 | **≤ 340,000** | > 450,000 |
| MAC/cyc | 136 | **≥ 220** | < 170 |
| Staging instruction count | — | **within 5% of baseline** | > 10% (regressed the swizzle) |
| Spill-interleave bails | 0 | **0** | any |
| `unique_lines_histogram` scatter | 0 | **0** | any |

If DRAM bytes halve but cycles do not fall proportionally, the kernel has become
pipeline-bound — that is **success**, and it promotes the `TWAIT imm>0` (`wait_group`) work
to the top of the queue rather than indicating a Phase 1 failure. Record which it is.

**A/B.** `python3 tools/bench_compare.py --baseline <pre-phase-1 ref>` across the full suite,
to catch collateral damage on the non-matmul benches. **Delete `tools/.bench_history.db`
first** — stale rows from an uncommitted tree produce phantom deltas.

**Phase 2/3 gating decision.** Proceed to Phase 2 only if Phase 1 lands and the run is still
demonstrably memory-bound (DRAM duty > 70%, `mshr_stall` a material fraction of cycles).
If Phase 1 leaves the kernel compute- or pipeline-bound, **stop here and close this plan** —
Phases 2 and 3 buy AI that the memory system no longer needs.

---

## Out of scope

- **`TWAIT imm>0` / `wait_group(N)`** — the largest remaining item after this plan (~45% of
  array idle time is the full-drain serialization), but it is an ISA/decoder change, not
  sizing. Separate plan. This plan is deliberately sequenced first because it is cheaper and
  because it changes the measurement that would size the `wait_group` work.
- **MSHR count** — see the non-goal above; expected to be retired by Phase 1, not worked.
- **Variable-`N` `TMMA`**, weight-reuse flag, register-operand TMEM rows — spec §10
  exclusions, unrelated to capacity.
- **RTL.** Everything here is `SimConfig` + kernel + docs. No timing-model structural change
  is implied: the SMEM and TMEM banks are already parameterized by depth, and no cross-stage
  signal changes shape.
- **GEMV / batch-16 decode.** The cooperative kernel still degenerates at small M; the
  split-K kernel for that case is separate work (the `M % 32` loosening helps but does not
  solve it).

---

## Baseline numbers for reference (DRAMSim3, DE-10 Nano DDR3-800)

```
matmul_shared_cc, prefill 128×768×768, 8 warps, commit 78d9137
  cycles                554,482
  MACs                   75,497,472
  MAC/cyc                    136.2   (53.2% of 256 peak)
  DRAM bytes               ~7.76 MB
  DRAM B/cyc                 ~14.0   (wall: 21.3 = 3.2 GB/s ÷ 150 MHz)
  AI                          9.73 MAC/B
  SMEM used                 12 KB of 16 KB   (A 8 KB + B 2×2 KB)
  TMEM used                128 rows of 128
  IMEM used                6.7 KB of 8 KB
```

Traffic model that reproduces the above (validated to within 4% — the residual is stack and
instruction-adjacent traffic):

```
A: 24 n-blocks × 128 rows × 768 B × 2 (line waste)  = 4.72 MB
B: 24 n-blocks × 768 k-rows × 128 B line            = 2.36 MB
C: 128 × 768 × 4 B write-through                    = 0.39 MB
                                                      -------
                                                      7.47 MB   (measured 7.76 MB)
```

**Caveat on the BRAM numbers.** The M10K counts in Problem are derived from block-geometry
rules (10,240 bits raw, 8,192 usable at ×32, ×16 max width in true-dual-port, one block
minimum per bank), not from a Quartus fitter report. The two lines carrying the most
estimation risk are GPRF (64) and L1 (32), both port/width-driven — if either needs
true-dual-port at ×16, it doubles, putting the total at ~284 blocks (51%). That does not
change any decision in this plan, but **Deliverable 5 should be backed by a real synthesis
run** before the numbers are quoted anywhere load-bearing.
