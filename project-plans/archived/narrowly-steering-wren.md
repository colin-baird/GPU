# Warp-specialized narrow matmul + overlapped operand staging (`narrowly-steering-wren`)

**Supersedes the "proposed change" half of `deeply-staging-avocet.md`.** That
doc's § Diagnosis remains established fact and is incorporated here by
reference: the DDR3 batch-1 decode matmul (`MM_MT16`, 87.5% of the step) is
fetcher-starvation-bound — 41% of cycles with zero copies in flight against a
probe's 5% — and the reachable target is a 100%-busy fetcher at **~8.82 M
cycles (1.54×)** for the decode-step matmul class, within 1.2% of the
fixed-latency schedule. Access pattern, store mix, outstanding-read depth, and
tile geometry are all exonerated there; do not revisit them.

What this plan changes relative to avocet: the pipeline-depth increase is
built on a **warp-specialized narrow-M execution shape** rather than on the
barriered data-parallel loop, and the kernel file is split first so the new
shape is a file, not a sixth preprocessor axis.

## Why warp specialization, not the barriered loop

In the data-parallel form the two collective barriers serialize every warp's
[wait → vis → issue → twait → drain → enqueue] steps into one total order, and
the ordering constraints form a cycle: with two SMEM parities you can keep the
array continuously fed or the copy engine continuously fed, but not both. The
best barriered restructure therefore buys engine continuity with a per-round
full `TWAIT` (array drains each round) — acceptable, but strictly worse than
necessary.

With a single steering warp both completion facts are per-warp counter facts
and the cycle collapses to a single residual cost. Steady-state steering
round loop (per round r):

```
gpu_twait()              -- FULL drain: batch r-1 retired. The array empties
                            here; see below for why that idle is the
                            arithmetically required residual, not a cost.
enqueue staging r+1      -- overwrites the parity batch r-1 read: WAR-safe by
                            the full twait above, and the engine is still
                            fetching staging r, so its queue never empties
gpu_cp_wait_group(D)     -- staging r landed (only r+1's D descriptors remain;
                            in-order descriptor completion makes the
                            threshold exact)
issue batch r            -- reads round r's parity; array restarts
```

- **WAR:** staging r+1 writes the B parity last read by batch r-1 (B flips
  per round). A threshold-form `twait_group` CANNOT prove r-1 retired at this
  point — batch r is not issued until the bottom of the iteration, so r-1 is
  the newest outstanding batch and a nonzero threshold leaves it in flight.
  (This is the same off-by-one that sank the barriered sketch in avocet; the
  first draft of this doc repeated it.) The only sufficient wait is the full
  `gpu_twait()`. The A parity (flips per 2 rounds) needs batch r-1 retired at
  its staging point too — same wait covers it.
- **RAW:** the warp's own `gpu_cp_wait_group` proves staging r landed before
  any batch-r TMMA is issued. No barrier promotion is needed anywhere in the
  round loop: one issuer, so per-warp facts are global facts.
- **Engine continuity:** at the enqueue of staging r+1 the engine is still
  working on staging r (the fetch is the bottleneck: 19.54 B/cyc demanded vs
  17.1 supplied), so its descriptor queue never drains. Engine ~100% busy,
  two parities, zero round-loop barriers.
- **The per-round array drain is the required residual, not a regression.**
  Fetch per round exceeds array time per round (ratio = the 87.5% occupancy
  ceiling), so the array must idle that margin somewhere regardless of loop
  shape. In steady state batch r-1 retires BEFORE staging r lands (array time
  < fetch time), so the `gpu_twait()` releases early and the bubble is the
  fetch/array margin plus the steering warp's short serial window (stage
  enqueue + issue), not an extra serialization. The user has explicitly
  accepted per-round array drain for this shape. What two parities can NEVER
  support — with or without barriers — is two rounds of staging in flight
  beyond the executing round (staging r+2 targets the parity batch r is
  reading); depth beyond this loop requires a third parity and is out of
  scope.
- **`gpu_cp_wait_group` thresholds:** single issuer ⇒ D is the whole round's
  descriptor count — a compile-time literal per round flavor (B-only round:
  4; B+A super-strip round: 4 + m_bands = 5 at the 16-row tile), satisfying
  the intrinsic's `"i"` constraint with no per-warp arithmetic.

Verdict hygiene: `AD_WSPEC` (measured negative) was decode *attention* — FIFO
already full 17%, 768 TMEM rows > 512 physical. Neither reason applies to the
decode matmul; that verdict is not a precedent here.

## Target workload parameters (what the shape must serve)

Decode step (batch-1 and B=16, identical launches): `MM_MT16` today, 4 warps,
M padded to 16, SM tile 16×128, per layer qkv 16×2304×768, proj 16×768×768,
fc1 16×3072×768, fc2 16×768×3072, plus lm_head 16×50304×768. Prefill's
last-token lm_head uses the same build/launch. All target shapes have
N % 128 == 0 and K % 128 == 0; the K % 128 == 64 half-strip path exists only
in the micro-bench matrix and must keep working (reuse `mm_stage_a_auto`).

## Phase 1 — split the kernel file (pure code motion)

`kernel_cc/examples/matmul_shared_kernel.c` (~1,900 lines, five preprocessor
axes) becomes:

- **`kernel_cc/examples/mm_common.h`** — the SMEM map + parity/continuity
  algebra, staging descriptor builders (`mm_stage_a*`, `mm_stage_b`,
  shape-word macros), TMEM base-switch machinery, epilog bodies (raw + fused),
  and the SIMT-staging walk. The header essays that describe shared contracts
  (SMEM map, descriptor forms, swizzle) move here.
- **`kernel_cc/examples/matmul_gemm.c`** — the warp-specialized matrix-matrix
  kernel. Wspec is unconditional (no `#if MM_WARP_SPEC`); `MM_FUSE` 0/1/2/3
  remains the only knob. Builds the four `*_wspec_cc_kernel` targets. The
  steering/fleet derivations move here.
- **`kernel_cc/examples/matmul_legacy.c`** — the barriered data-parallel loop
  with its existing matrix (`MM_MT16` × `MM_SHADOW_EPILOG` × `MM_SIMT_STAGE`
  × `MM_FUSE`). Builds every non-wspec target. **Frozen:** oracle and
  sub-8-warp fallback only; no new development. The round-loop invariant
  essays move here.

Rules and gates:

- Pure code motion: **every existing kernel ELF target builds with
  byte-identical `.text`** (objcopy compare, all ~13 targets, both before and
  after). Full regression green. This gate replaces — and terminally retires —
  the `MM_WARP_SPEC=0` CI cross-diff, which is no longer expressible across
  files; record the retirement here, not as silent disappearance.
- CMake target names stay stable; only `SOURCES` lines move.
- Follow `resources/refactor_workflow.md` (regression-as-contract,
  consolidation review, no test-authoring round).

## Phase 2 — the wspec-narrow shape (`matmul_narrow.c`, today's staging depth)

New file, new execution shape, **no behavior change to staging depth yet** —
this phase isolates "wspec structure" from "pipeline depth" so a Phase 3 miss
is attributable.

- 4 resident warps: warp 0 steers (all staging descriptors, all TMEMZ, all
  TMMAs, A-tile-major issue order), warps 1–3 are the drain fleet. 8-warp
  launches may SKIP (host gate, same pattern as `wspec_warp_gate`).
- SM tile 16×128; SMEM map and staging geometry are the MT16 ones from
  `mm_common.h`, unchanged (two A parities, two B parities, 32 KB exactly).
- TMEM: 16×128 int32 accumulators = 64 rows per parity; ping-pong two
  parities per tile (128 of 512 rows) with the per-tile barrier structure of
  the gemm wspec form: steering computes tile k+1 into parity (k+1)&1 while
  the fleet drains parity k&1 via TMEMRD; one `__syncthreads` per tile, same
  barrier-count invariant, full `gpu_twait()` at the tile boundary (nothing
  newer is in flight there — same argument as the gemm form).
- Epilog: raw int32 stores only (both consumers are unfused). No `MM_FUSE`
  axis in this file. Fleet split of the 16×128 tile: 4 column sub-tiles of
  16×32 over 3 warps (warp 1 takes two) — mirror of the gemm form's 8-over-7
  asymmetry. Role blending (steering joins the drain) was measured-rejected
  in the gemm shape; do not re-add without a measurement.
- Round loop: today's ordering with the steering warp's own full
  `gpu_cp_wait()` (the =1-issuer form already sketched in the legacy header's
  round-internal-visibility note).
- Validation: bit-exact vs the dp-MT16 oracle across the `matmul_shared_cc`
  shape/warp matrix (new bench arm + CTest registrations), then the GPT-2
  chain gates. Measure the decode-step matmul class on DDR3 as the
  structure-only baseline (expect some of the 11 M warp-cycles of BARRIER
  stall back, plus A-reuse ordering effects).
- Also re-pin the gemm wspec-vs-dp prefill delta (post A-reuse-retirement
  "due a re-measure" tag) — one flag A/B, cheap, closes a standing caveat.

## Phase 3 — depth-2 staging pipeline (the actual fix)

In `matmul_narrow.c`'s steering loop only: hoist the staging enqueue above the
copy wait, per the steady-state loop at the top of this doc.
`gpu_cp_wait()` → `gpu_cp_wait_group(D)` with the literal-D per round flavor.

- Peels: round 0 (prologue staging already in flight), the last round (no
  r+1 to stage — the cross-tile slot takes its place, unchanged in role), and
  small-R shapes (K=64 ⇒ R=1: every round is a last round; K=128 ⇒ R=2).
  The cross-tile continuity-phase argument must be re-derived for the new
  enqueue point and written into the file header where the old derivation
  lives.
- Gates: the full bit-exact suite again (`matmul_shared_cc_bench` all shapes,
  `gpt2_prefill_cc`, `gpt2_decode_step_real`, `gpt2_decode_batch_real_a/_b`).
  A parity-algebra error is a wrong answer, not a slowdown.
- **Decisive measurement** (from avocet, unchanged): `GPU_SIM_MIX_DUMP=1` on
  `gpt2_decode_step_cc_bench --memory-backend=dramsim3`;
  `copy_inflight_histogram` bin 0 falls 41% → toward ~5% on the matmul
  launches; matmul class approaches 8.82 M cycles; `cpwait_stall_cycles` and
  `warp_stall_barrier` both fall sharply.

## Phase 4 — flip the launch sites + closeout

- `matmul_elfs()` / decode `do_matmul` / the prefill lm_head slot select the
  narrow wspec ELF; the dp-MT16 ELF stays reachable behind an oracle flag
  (the `--no-wspec-matmul` pattern).
- Re-measure: decode step batch-1 and B=16 on DDR3 (B=16 expectation is
  proportionally smaller — matmul is 50.7% of that step, and re-measure
  rather than assume), prefill unchanged-check.
- Closeout: `project_status.md` rewrite in place (numbers, bottleneck
  ranking, verdict register: barriered depth-2 restructure recorded as
  superseded-by-wspec with the dependency-cycle rationale); archive
  `deeply-staging-avocet.md`; README Repository Layout for the new file
  names; `kernel_cc_programming_model.md` if it names the old file;
  `UNTESTED.md` for anything shipped without targeted coverage.

## Standing cautions

- `tools/.bench_history.db` must be cleared before any A/B on uncommitted
  trees (recorded dirty-cache collision).
- Every reported number is DDR3 (`--memory-backend=dramsim3`) unless said
  otherwise; the fixed-latency backend is the schedule reference, not the
  target.
- Multi-warp interleaving against the L1 miss stream was never characterized
  in the 17.1 B/cyc supply figure; if Phase 3 lands short of 8.82 M with
  bin 0 at ~5%, suspect that figure before suspecting the loop.

## Outcome (closeout 2026-08-03)

All four phases shipped (`557317e`, `839fe73`, `160e075`, plus the flip
commit). Bit-exact throughout; every regression gate green at every phase.

- Phase 1: byte-identical 16/16 ELF split; the `MM_WARP_SPEC=0` cross-diff
  retired with the gate as its terminal use.
- Phase 2: structure alone bought −3.5…−6.4% on the decode shapes (DDR3).
- Phase 3: the staging hoist killed the wait-side mechanism (`cpwait` 15.2M →
  7K warp-stalls; 90,081 → 19 on the qkv micro-bench) but bought only a
  further −2.7…−3.5%.
- Phase 4: DRAMSim3-only default (fixed backend keeps dp-MT16 — narrow is
  −36% there; the merits invert with memory latency). Decode step DDR3
  15.51M → 14.34M (−7.5%); matmul class 13.57M → 12.41M (−8.6%); B=16 step
  −5.1%.

**The 8.82M target was refuted, not missed:** with descriptors always queued,
`copy_inflight_histogram` bin 0 fell only 41% → 37% — the engine idles on the
round period, not on queue emptiness. Per round: fetch ≈ 546 < array ≈ 569
cycles (the 19.54 > 17.1 premise does not hold per-round in this shape), plus
a ~270-cycle steering-warp serial window exposed by the parked fleet. The
revised residual ranking (steering serial window; `tensor_stream_smem_blocked`
~38% of the run, backend-invariant, never previously on the suspect list; a
third B parity, blocked on scratchpad) lives in
`resources/project_status.md`, which is the current-state authority.
