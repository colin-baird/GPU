# Warp-specialized matmul: one steering warp, an epilog fleet

**Thesis.** Restructure `matmul_shared` into a warp-specialized three-stage
pipeline — the copy engine stages tile N+1's operands into SMEM, **one compute
warp** issues all of tile N's TMMAs into one TMEM parity, and the **remaining
warps drain tile N−1's epilog** from the other parity — so the fused epilog
runs inside the array's compute window instead of between tiles. Target: the
measured **~875k cycles/layer of array-idle epilog window (~10.5M, ~22% of the
48.11M-cycle prefill)** that the same-warp shadowed epilog
(`deftly-shadowing-egret` Phase 3) proved unreachable from within a single
warp's program order.

**Why this shape.** Every ingredient was measured in the egret/osprey efforts:

- The array is 95–97% of peak *during compute windows*; the whole-launch
  occupancy is ~70–75% — the gap is the epilog windows, bracketed by all-warp
  staging barriers that park the entire round machinery until every warp
  finishes its epilog.
- Staging needs ~no warp bandwidth post-copy-engine: warps issue only CPASYNC
  descriptors (≈8/round). The engine IS pipeline stage 1.
- Issue accounting closes: compute windows run at IPC ≈ 0.42 (≈58% issue
  slack); per layer the epilog stream is ~790k instructions vs ~1.05M free
  slots inside the 1.81M-cycle array window. ~25% margin.
- A single enqueuer sidesteps the shadow experiment's failure mode by
  construction: the A-tile reuse collapse (58% → 35%) came from eight warps'
  TMMA batches interleaving in the shared FIFO; one compute warp's program
  order keeps LO/HI pairs adjacent. Phase 0 verifies this cheaply.
- The egret contract is exactly the required semantics: relaxed TMEMRD +
  TWAIT wait-group ordering, cross-warp readback via TMEMBASE under the
  TWAIT→BARRIER idiom, per-warp fatal hazard checker as the safety net,
  512-row TMEM (one 256-row SM-tile parity accumulating, one draining).

## Locked decisions (user, 2026-07-26)

1. **Warp-parallel software pipelining is the chosen route** to the epilog
   window; per-warp same-warp overlap (MM_SHADOW_EPILOG) is measured-dead at
   8 warps and stays default-off.
2. **No streamer A-tile buffer work.** The single-enqueuer adjacency argument
   (verified in Phase 0) replaces it; if Phase-2 measurement contradicts the
   argument, that is a pause point, not a license to add hardware.
3. **Staging warps: as few as saturate staging — which is zero.** Descriptor
   issue folds into the compute warp.
4. **Grouped/masked BARRIER hardware is a CONTINGENCY only** (needed only if
   the single-compute-warp form fails and a 2-compute-warp split with shared
   B staging is required). The primary design uses the existing all-warp
   BARRIER, one per tile.

## The structure (MM_WARP_SPEC=1, primary form)

Roles by warp id (warp-uniform branch, divergence-pass-prunable):
- **Warp 0 — the steering warp.** Owns the whole 64×128 SM tile: all CPASYNC
  descriptors (A and B, both SMEM parities), all TMEMZ/TMMA into the current
  TMEM parity (256 rows), all CPWAITs and wait-groups. TMEMBASE re-latches
  per sub-tile via the literal-switch pattern (16 arms per parity).
- **Warps 1..nw−1 — the epilog fleet.** After the tile barrier, each drains
  its share of the *previous* parity: TMEMRD (cross-warp rows via TMEMBASE),
  requant/GELU/resid chain, C stores. Row shares are warp-id-derived and
  warp-uniform.

Synchronization — **one all-warp BARRIER per tile**, no new hardware:
- Steering warp: finish tile N's rounds → `gpu_twait_group(0)`-equivalent
  drain of its tile-N writes (threshold = tile-N+1 ops already enqueued, the
  egret RAW argument) → arrive.
- Epilog fleet: finish draining parity(N−1) → arrive.
- On release: fleet turns to parity(N), steering warp starts tile N+1 into
  the parity the fleet just freed (WAR: the fleet's reads completed before it
  arrived; the steering warp's TMEMZ of that parity is enqueued after).
- **Barrier-count invariant** (stated in the kernel header, load-bearing for
  §4.9): both role bodies execute exactly one BARRIER per tile iteration plus
  identical prologue/tail counts.
- Round-internal staging visibility needs NO barrier: every descriptor and
  every consuming TMMA is issued by the same warp — its own CPWAIT is the
  whole ordering story (§2.7/§5.7).

Steady-state dataflow: SMEM parity staging (engine, tile N+1) ∥ TMEM
parity-A accumulate (steering, tile N) ∥ TMEM parity-B drain (fleet,
tile N−1). Prologue: tile 0 has no N−1 (fleet idles one tile); tail: last
tile's epilog runs unshadowed (the classic path).

## Known budget constraints (audited up front, Phase 0)

- **`outstanding_tensor` is uint8 (255).** The steering warp concentrates
  every tile op on one counter. Naive tile-start zeroing (256 TMEMZ) plus
  in-flight TMMAs overflows it. Design rule: TMEMZ is enqueued LAZILY,
  per sub-tile, immediately before that sub-tile's first-round TMMAs (same
  program order, same FIFO ordering guarantee); wait-group thresholds keep
  ≤2 rounds in flight (~128 TMMAs + ~32 TMEMZ ≪ 255). Phase 0 writes the
  exact per-shape budget table; widening the counter to uint16 (TWAIT imm
  already spans 4095) is the recorded fallback, a small §8/impl change.
- **FIFO keep-alive**: `tensor_fifo_depth` = 128 — two-plus tiles of ops fit,
  so the steering warp's stall windows (CPWAIT, barrier) ride on FIFO
  backlog. Phase 1 measures FIFO occupancy floor; if the array ever starves
  with a nonempty backlog that is a bug, not a tuning knob.
- **IMEM**: both role bodies in one image; fused shadow ELFs already sit at
  5.2–6.3 KB of 8 KB. Phase 1 reports .text per variant; the divergence-pass
  word-count span check (egret fix) now fails loudly rather than miscompiling
  if the SIMT-composed variants outgrow SETRPC reach.
- **Engine demand rate** rises ~25–30% with epilog gaps closed. All prior
  measurements show the engine demand-limited (lm_head: busy 20% of stage);
  Phase 2 confirms with `copy_mem_wait_cycles` / fifo-full counters.
- **Host contract**: MM_WARP_SPEC requires num_warps == 8 initially (1
  steering + 7 fleet). {4}-warp support (1+3) is a stretch goal, not a gate.

## Phases

### Phase 0 — evidence + budgets (no behavior change)
1. **Adjacency evidence, free:** run the existing `matmul_shared` bench at
   `num_warps=1` (single enqueuer today) vs 8 across the four projection
   shapes; record A-reuse %, `tensor_stage_fetch_cycles`. Expectation: nw=1
   reuse ≥ nw=8's 58%. This is locked-decision 2's supporting measurement.
2. **Counter/FIFO budget table** per shape (TMEMZ schedule, wait-group
   thresholds, peak outstanding, FIFO occupancy) proving the uint8/128-deep
   budgets hold with the lazy-zeroing rule.
3. Baseline captures (workloads + real prefill at HEAD).
- **Gate:** documents only; benches untouched. If (1) contradicts the
  adjacency argument, STOP and revisit locked decision 2 with the user.

**Phase 0 result (2026-07-26): GATE TRIGGERED — disposition PROCEED, design
corrected.** Measured (fixed backend): nw=1 A-reuse is **50.0%** on every
projection shape — BELOW nw=8's 57.8/57.7/57.9/60.7%, contradicting the
adjacency prediction as stated. Corrected mechanism: reuse today = LO/HI
pairs sharing an A tile (4 hits per 8-op batch = the exact 50% floor) plus
FINE same-M-band cross-warp interleaving landing identical A sequences
adjacent (the extra ~8%); the shadow's 35% collapse was that interleaving
splitting pairs. Disposition rationale: (a) a single tensor-issuing warp
makes the 50% floor STRUCTURAL — no other warp exists to split a pair; the
worst-case tax vs today is ~4–6k fetch cycles/launch (~1%), inside the
pre-accepted envelope, and the shadow's collapse mode is impossible; (b) the
single enqueuer unlocks **A-TILE-MAJOR issue order** — all 4 N-blocks of a
band consume the same A tile, unownable by any one warp today — giving 8
consecutive same-A ops (~87.5% reuse, ABOVE today's 57.8%, ~4× less
stage-fetch). A-major order is now a Phase-1 design REQUIREMENT, with the
reuse counter as its gate. Budget table (steering warp, 64×128 SM tile):
64 TMMAs/round; lazy per-sub-tile TMEMZ (32 rows) immediately before that
sub-tile's first TMMAs; wait-group threshold ≤128 ⇒ peak outstanding ~224
< 255 (uint8 holds); round 0 needs one intra-round wait (else 320-op burst);
FIFO-128 absorbs a 64-op round burst, round-0 excess rides the issue-gate
backpressure. Baselines: workloads capture = egret Phase-5 file (code
unchanged); real prefill standing number 48,115,198 (shadow=0 arm of the
egret Phase-3 measurement).

### Phase 1 — MM_WARP_SPEC, classic epilog (MM_FUSE=0)
The kernel restructure at its simplest: role branch, steering-warp round
loop (lazy TMEMZ, wait-groups, per-tile barrier), fleet drain of raw int32 C.
Builds on the egret parity addressing (negative-row-literal idiom for
nothing — parities here are per-SM-tile, base-latched, not per-warp; the
16-arm literal-switch pattern extends to the two 256-row parities).
`MM_WARP_SPEC=0` builds byte-identical (the egret discipline; CI-diffed).
CTests: nw=8, default + workload + ragged-K shapes, self-validated
bit-exact; hazard counters zero (fatal mode enforces).
- **Gate:** full ctest; `=0` byte-identity; bit-exact everywhere; FIFO
  occupancy floor > 0 through epilog windows (the keep-alive proof);
  REQUIRE_SPILL_INTERLEAVE clean; .text sizes reported.

**Phase 1 result (2026-07-26): COMPLETE — all structural gates green;
classic-epilog cycles regress as the boundary cost, fused verdict deferred
to Phase 2 by design.** MM_WARP_SPEC landed (steering warp + 7-warp fleet,
one BARRIER/tile, both per-round barriers compiled out — single-issuer
CPWAIT/TWAIT facts are already global). Gates: ctest 145/145 (5 new wspec
CTests incl. an odd-tile-count barrier-invariant canary); `=0` .text
byte-identical ×6; bit-exact everywhere; hazard counters 0; spill-interleave
clean; wspec .text 3,148 B of 8,192; role branch fully pruned (zero
SETRPC in kernel_main). **A-tile-major delivered exactly the structural
87.5% on all four shapes** (fc1 57.9% → 87.5%, stage-fetch −20.8%) — the
Phase-0 correction is validated. **uint8-overflow premise VOID**: the §4.3
FIFO-occupancy issue gate hard-bounds a single issuer's counter at
tensor_fifo_depth = 128 (new observation-only `tensor_outstanding_peak`
counter confirms; plan's 64-TMMA/round arithmetic corrected to 128). Lazy
zeroing retained on measurement (+16k on fc1 if zeroed up front). New spec
commitment flagged and accepted: §7.1 cross-warp WAR RTL obligation
(fleet TMEMRDs issued pre-barrier vs steering writes post-release).
Perf, classic epilog (no window to recover — launch already 97.3%
array-bound): +2.16% (qkv) to +7.58% (workload shape), isolated to ~1,600
array-idle cycles per SM-tile boundary (the TWAIT-0 + barrier + fleet
turnaround). Two forward-looking measurements: issued instructions nearly
HALVED (fc1 312,746 → 159,826 — the issue slack Phase 2's fused epilogs
consume), and at --memory-latency=64 wspec already WINS (−1.6%) — the
single issuer's deep backlog absorbs latency eight shallow backlogs
cannot. Phase 2 must beat the ~1,600/tile boundary cost with the fused
window; the pause-point arithmetic accounts for it.

### Phase 2 — fused modes + the perf verdict (pause point lives here)
MM_FUSE 1–3 fleet epilogs; split-ratio knob measured (7 fleet default);
perf on the four projection shapes + standalone default shape, spec=1 vs
default, reporting total / tile-cycles / twait / A-reuse / fifo-full /
engine counters / mul+sfu busy.
- **Gate:** bit-exact all modes. **Pause point:** if spec=1 recovers <30% of
  the per-shape epilog window, or A-reuse degrades below the nw=8 baseline
  (contradicting Phase 0), STOP and write up — the recorded next levers are
  packed-SIMD (shrinks the fleet's stream) and the 2-compute-warp +
  grouped-barrier contingency. No silent tuning.

### Phase 3 — prefill integration + flip decision
`--warp-spec` ELF selection through the prefill chain (the
`--shadow-matmul` plumbing pattern); real 12-layer prefill bit-exact both
ways; perf capture fixed + dramsim3; per-layer and stage-class tables.
Flip the prefill default iff every bench holds or improves AND real-mode
bit-exactness is untouched.
- **Gate:** ctest full; 23/23 workloads (cycle-identical if default not
  flipped; bench_compare-clean if flipped); real prefill argmax 262,
  0 logit mismatches.

### Phase 4 — consolidation + closeout
Consolidation review over the range; decide with the user whether
MM_SHADOW_EPILOG variants retire (superseded) or stay as the A/B ablation;
record the decode-side follow-on (decode's M64 projections are 95% of the
step and inherit this structure for free once flipped); docs walked
(spec §9.1 execution-shape bullet, programming model §2b successor,
README/CLAUDE.md numbers); plan result sections; memory updates.

## Measured expectations (report, don't promise)

Ceiling ~875k/layer; the issue-accounting margin is ~25%, so the honest
range is **prefill 48.1M → ~40–42M (~230–240 tok/s)** if the pipeline
balances, less whatever the prologue/tail bubbles and fleet latency-hiding
losses cost. The fleet runs the same instruction stream the epilogs run
today — this plan moves it, it does not shrink it; packed-SIMD remains the
multiplicative companion, not a competitor.

## Risks

1. **Fleet latency hiding**: 7 warps interleave the MUL-12/SFU-23 chains
   today spread across 8; per-row independent-column ILP covers most of it;
   split-ratio knob is the mitigation. (Phase 2 measures.)
2. **Steering-warp serialization**: one warp's CPWAIT/barrier stalls must
   ride FIFO backlog; Phase 1's occupancy-floor gate is the detector.
3. **Register pressure ×2 roles**: REQUIRE_SPILL_INTERLEAVE bails loudly;
   the epilog fleet body reuses the existing fused-epilog macros unchanged.
4. **Barrier-count mismatch deadlock** (role bodies must arrive equally):
   stated invariant + a targeted CTest with a deliberately ragged tile count.
5. **uint8 counter overflow** under a mis-scheduled TMEMZ burst: the hazard
   checker won't see it (it's a counter saturation, not a row hazard) —
   Phase 0's budget table plus a sim assertion on counter saturation
   (cheap, observation-only, mirrors the egret checker pattern).

## Non-goals

- **Packed-SIMD ISA work** (separate, composes multiplicatively).
- **Grouped/masked BARRIER hardware** (contingency only, locked decision 4).
- **Streamer A-tile buffer depth** (locked decision 2).
- **Decode conversion, MT16/lm_head, attention restructure** (follow-ons;
  decode inherits on flip, attention is its own effort).
- **Any change to the copy engine, TMEM geometry, or the egret contract.**
