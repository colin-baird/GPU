# Plan: Arena Set-Skew, Then Full-Line A Staging — Closing the Stage-2 Gate Misses

## STATUS — IMPLEMENTED 2026-07-22 (both fixes; all gates PASS)

- **Fix 1 (arena set-skew): committed `af9f595`.** Prefill 437,204 → 425,881 cycles,
  DRAM 3.98 → 3.50 MB, MAC/cyc 177.3, slope 124 — every gate met, reproducing the
  scratch experiment exactly. Cross-bench: softmax_cc −2.8%, fused −2.7%, gemv −1.1%;
  the three flat C benches shift only by the 3 added crt0 startup instructions
  (verified zero tp accesses); `.S` benches byte-identical.
- **Fix 2 (full-line A staging + ragged tail): committed with this STATUS update.**
  Final prefill: **417,806 cycles / 2.86 MB / AI 26.4 / MAC-cyc 180.7 / slope 103.3**
  — all six gates PASS (targets 420k / 3.0 / 24 / 178 / 105). Census invariants hold
  (TMEMZ 32 / TMEMRD 32 / TMEMBASE 8 / TMMA 16); zero collateral on the other 14
  benches; 67/67 regression; bit-exact at K ∈ {64…768} incl. K%128==64, nw {1,2,3,4,8}.
  `.text` 3,100 → 3,592 B (tail path).
- **Fable audit: all six soundness claims VERIFIED**, with corrections of record:
  (a) the ec95a62-baseline census was SETRPC/JOIN **3/3**, not 2/2 — the new build's
  2/2 is a *correct pruning* of a formerly taint-instrumented uniform branch, not
  "unchanged"; (b) the executed hot path retains **~2 arena reloads/round average**
  (`384(tp)` every round, `256/512(tp)` on even rounds) — L1 hits post-skew, matching
  the ~1k residual misses; (c) skew "disjoint sets" holds for ≤8-line frames only —
  re-derive before deepening frames; (d) ld ASSERT guards script-placed sections
  only (orphan caveat now in the .ld comment); (e) spec §5.7 gained an explicit RTL
  note: barrier release must wait for SHST drain (simulator gets this for free).

**Follow-up to** `boldly-rebasing-heron.md` (see its STATUS block). Scoped replacement for
that plan's Stage 3. **Rewritten twice:** (1) 2026-07-21 after the final-pass audit refuted
the original "A half-line re-fetch" diagnosis; (2) 2026-07-22 after a directed experiment
refuted the *second* diagnosis too — the arena reloads are not evicted by streaming data,
they evict **each other across warps**. Both misdiagnosis histories are kept below as a
caution. The L1 4→32 KB migration (`4e45d2f`) landed between rewrites and is the baseline.

## Problem — the twice-corrected mechanism (experiment-verified 2026-07-22)

Committed-tree prefill (128×768×768, DRAMSim3, 32 KB L1): **437,204 cycles / 172.7 MAC/cyc
/ 3.98 MB DRAM / AI 19.0**; K-sweep slope 164.5 lines/round vs the 128-line staging model.
The excess is the 7 tp-relative spill-arena reloads per warp per round (~8,064 misses at
4 KB; ~4,700 still missing at 32 KB).

**Why they miss — cross-warp set aliasing, not streaming eviction.** crt0 places warp `w`'s
interleaved arena at `T_w = __stack_top − w·32768`. The 32,768-B warp stride is ≡ 0 mod the
direct-mapped cache's set span at **both** 4 KB and 32 KB, so all 8 warps' copies of spill
slot `k` map to the *same set* and round-robin execution thrashes it at ~100% miss — at any
capacity ≤ the stride.

Proof by experiment (scratch builds, reverted):
- **Streaming-no-allocate alone** (streaming-region load fills bypass installation): arena
  hits collapsed to 147 and DRAM returned to 4.41 MB — streaming was never the evictor,
  and banning it forfeits ~3.3k genuine streaming re-reference hits that 32 KB had
  recovered.
- **Per-warp arena skew alone** (`tp −= warp_id·1024` in crt0): **425,881 cycles /
  3.50 MB / AI 21.5 / MAC/cyc 177.3**, slope **128.5** — the exact staging model. ~88% of
  arena reloads become hits.
- **Skew + streaming-no-allocate**: 419,884 cycles / 3.49 MB — DRAM adds nothing (−140
  lines); the −6k cycles come from de-serializing the ~1k residual round-entry misses.
  Not worth the hardware (region CSR / load-hint bit) now; if the fill path is ever
  touched, store-no-allocate for write-once outputs is the better-motivated variant.

**Misdiagnosis history (kept deliberately):** v1 blamed A-stream half-line re-fetch — a
confounded nw=8→4 sweep (A passes and warp count halve together). v2 blamed the staging
working set sweeping the L1 — plausible at 4 KB, refuted at 32 KB by the no-allocate
experiment. Lesson: the decisive experiments were *interventions* (ban a mechanism, then
see what still misses), not observational sweeps.

## Fix 1 (primary): per-warp arena set-skew — SUPERSEDES "recompute from CSRs"

Skew each warp's arena base down by `warp_id·1024` (≥ the 8-line hot-frame span, so all
8 warps' frames occupy disjoint sets):

- `kernel_cc/runtime/crt0.S`: after the existing tp setup, `csrr/slli 10/sub` — tp −=
  warp_id·1024. Update the tp-formula comments here and in
  `tools/spill_interleave_pass.py`'s header (mapping becomes
  `phys(w,k,l) = T_w − w·1024 − (k+1)·128 + l·4`).
- **No per-warp depth-budget change**: the skew is monotone in `w`, so inter-warp gaps
  *grow* (warp `w` may even use 1024 B more before touching warp `w+1`'s window). The one
  new edge: warp `nw−1`'s arena extends up to `(nw−1)·1024 ≤ 7 KB` below the stack
  region's bottom (0x03FC0000) into the top of the kernel-data DMEM. Add a linker-script
  ASSERT in `gpu_kernel.ld.in` that `__bss_end` (and any other top data symbol) stays
  ≥ 7 KB clear of 0x03FC0000.
- Generic win: **every** multi-warp kernel_cc kernel that spills pays this aliasing tax
  today; the skew removes it for all of them. Watch for (expected favorable/neutral)
  movement on the other spilling benches in the A/B.
- Docs: `resources/kernel_cc_programming_model.md` per-lane-stack/ABI section.

Why this supersedes recompute-from-CSRs: same DRAM outcome, no kernel change, no register
pressure interaction, two instructions, and it generalizes beyond matmul.

### Fix-1 gates (measured in the scratch experiment; must reproduce)

| Metric | Target | Fail if |
|---|---|---|
| Cycles | ≤ 426,500 (measured 425,881) | > 430,000 |
| DRAM bytes | ≤ 3.55 MB (measured 3.50) | > 3.7 MB |
| K-sweep slope (one tile, K=384…768) | ≤ 130 lines/round (measured 128.5) | > 140 |
| MAC/cyc | ≥ 176 (measured 177.3) | < 174 |
| Other benches (bench_compare vs 4e45d2f) | neutral or improved | any regression > 1% |

## Fix 2 (secondary): full-line A staging, `w_A → 1`, with ragged K-tail

Stage A in full 128-B lines (K_s=128 of A per staging step) once per *two* compute rounds;
B keeps per-round cadence. Removes the modeled A half-line waste: −32 lines/round.

**K-shape decision (user, 2026-07-22): ragged tail round.** Full-line A staging for
`floor(K/128)` super-strips plus one half-line (K_s=64) tail round when `K % 128 == 64`.
The `K % 64 == 0` bench/kernel contract is preserved; only the epilogue differs — no full
dual staging path.

Constraints carried from Stage 2:

1. **SMEM becomes exactly full** (A 8,192 + B 8,192 per parity, ×2 = 32,768 B): zero
   slack. (Forecloses spill-to-SMEM ideas — moot now that Fix 1 is the skew.)
2. **Decoupled parities**: A flips per 128-col super-strip, B per round; the single
   `cur = stride − cur` ping-pong dies. No second barrier per round.
3. **Allocator equilibrium**: the cadence change must not add live state to the round
   loop (watch spill count; `REQUIRE_SPILL_INTERLEAVE` stays).
4. **Do not disturb**: line-wide B fetch, 2×4 grid / 32×32 sub-tiles / TMEMBASE bases,
   census invariants (TMEMZ 32 / TMEMRD 32 / TMEMBASE 8 / TMMA 16).
5. **Tail correctness**: bit-exact at `K % 128 == 64` shapes (e.g., K=192, 448) as well
   as the K%128==0 shapes.

### Fix-2 gates (baseline = post-Fix-1: 425,881 cyc / 3.50 MB / AI 21.5 / 177.3)

| Metric | Target | Fail if |
|---|---|---|
| DRAM bytes | **≤ 3.0 MB** | > 3.2 MB |
| AI | **≥ 24** | < 23 |
| Cycles | **≤ 420,000** | > 430,000 |
| MAC/cyc | **≥ 178** | < 175 |
| K-sweep slope (K%128==0 points) | **≤ 105** (model ≈ 96) | > 115 |
| Census / spill bails / scatter | invariants, 0, 0 | any |

Plus, at each step: 67/67 regression, bit-exact at all supported shapes including
K%128==64, cycle-identical or improved on the other 14 benches, A/B via
`bench_compare.py` (delete `tools/.bench_history.db` first on a dirty tree).

## Out of scope

- Streaming/store-no-allocate hardware — revisit only with a fresh motivation
  (store-no-allocate first; ~1.4% cycles was the measured ceiling for load-side at 32 KB).
- SMEM 64 KB / TMEM 512 rows — only if still memory-bound after both fixes (predicted: no).
- `TWAIT imm>0` (`wait_group`) — next after this; re-measure array idle first.
- MSHRs 4 → 16 — expected to stay retired.
