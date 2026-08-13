# promptly-unwedging-plover — LSU post-realignment recovery set (sim experiment → RTL plausibility)

**Status:** CLOSED 2026-08-12 — ADOPTED. All four changes were implemented in RTL and the
timing model was realigned to the as-built shapes under the successor plan
`surely-shadowing-snipe.md` (which carries the fit gates, the §5.4 conformance fixes the
campaign surfaced, and the adoption deltas: change 1 landed as a counter-form gate with
registered clears and no same-`rd` term; change 2 landed at store recurrence 6, not 5 — the
last cycle is the client face's outcome-at-grant divergence D-B, and moving it was refused on
a payload-corruption argument; change 4 routes by entry id in the opaque tag, not
`(warp, dest_reg)`). The env-gated variant described below no longer exists: the adopted
machine is the default and the env vars are deleted. This document is the design-history
record of the experiment that motivated the adoption; the measured A/B/C table below is
against the pre-adoption schedules and is superseded by the snipe closeout's re-measure.

## Context

The one-time LSU sim realignment (`b1ba2d1`, footnote ⁹ in `resources/project_status.md`) repriced the machine: decode-class work +22–36%, prefill +8.3% (DDR3, vs `145b893`). A follow-up investigation decomposed the regression:

- The dominant single mechanism is **head-of-line blocking at the addr-FIFO head**: the coalescer's start gate tests only the FIFO head (`sim/src/timing/coalescing_unit.cpp`, start gate), and a same-warp successor blocked on §5.2 per-warp blocking / the gather hazard wedges every other warp's entries behind it, idling the L1 client face.
- Dynamic load→use distances (measured with a scratch functional-model analyzer): decode flagship median **2 instructions** to first use, 43% of loads issued back-to-back with another LS op, ~23% of LS runs are clusters of ≥2. gemv/FLA/rmsnorm are 100% distance-0 chains (no shadow work at all).
- Single-lever knockouts showed the load-side face cadence 6 costs ~zero; latency, AGEN occupancy, store cadence, and the HOL interaction carry the regression.

## The change set (all four modeled together = arm C)

1. **Issue-block at the scheduler.** A warp may not issue a global-memory op while it has an entry anywhere in the LSU front end (AGU walk / push slot / global addr FIFO / coalescer slot), and may not issue a global **load** while its gather-entry set has no free entry or an entry with the same `rd` outstanding. The successor waits in its ibuffer (blocking only itself) instead of at the shared FIFO head (blocking everyone). The coalescer head gate becomes unreachable, not removed.
2. **Store client-face recurrence 10 → 5** (face hold trail 6 → 1; the G+N+4 compose-record schedule itself unchanged).
3. **Intra-entry line-to-line recurrence = L1 client recurrence (6 port / 5 alloc).** The retired successor's ELECT/MATCH runs in the shadow of the predecessor's attempt; the next group stands elected on the outcome edge and presents at OUTCOME+1 (was +3, giving group cadence 8/7). The RTL outcome-edge comment already notes it "pre-encodes the next leader".
4. **Gather file: 4 entries per resident warp** (was 1). Sim routes writes by `(warp, dest_reg)` — unique because the scoreboard's WAW gate forbids a second in-flight write to the same `rd` (asserted on every gather write; never fired). RTL would carry an entry index in MSHR/act metadata instead.

## Measured A/B/C (A = pre-realignment `145b893`, B = RTL-true `b1ba2d1`, C = B + change set; DDR3, bit-exact gates green on all arms; A reproduces every recorded footnote-⁹ delta exactly)

| Bench | B vs A | C vs A | C vs B |
|---|---|---|---|
| gpt2_prefill T=64 | +8.3% | **+0.8%** | −6.9% |
| gpt2_decode_gen (6 steps) | +22.5% | **+5.2%** | −14.1% |
| gpt2_decode_batch (2×2) total | +12.9% | +1.4% | −10.2% |
| — decode steps | +36.2% | **+4.2%** | −23.5% |
| requant_epilog | +63.1% | −10.5% | −45.2% |
| embedding_gather | +104.4% | +37.8% | −32.6% |
| softmax_row / layernorm_lite | +40.6 / +26.1% | +9.1 / +12.2% | −22.4 / −11.1% |
| gemv / fused_linear_activation | +34.5 / +30.9% | unchanged | ~0% |

Batch step classes (C vs A): matmul +1.3%, attention +5.5%, LN +3.6%, epilog +12.9%, resid −3.8%. Two entries land **below** A because A shared the HOL block and 1-entry gather that C removes.

Attribution: issue-block alone was measured at −13.4% on the batch step (it is a pure scheduling policy); the other three levers roughly double that. The untouched residual (gemv/FLA, most of decode-gen's +5.2%) is distance-0 dependent-chain latency — a kernel/software-pipelining or hit-latency lever, not addressed by this set.

## Where the experiment lives

In the main sim tree, env-gated: `GPU_SIM_COMBO=1` enables all four changes at once; `GPU_SIM_ISSUE_BLOCK=1` enables change 1 alone. Both default off, and the default path is verified bit-identical to B (and the full regression suite green). The touched code: ~200 lines across `warp_scheduler.{h,cpp}` (gate + probe), `ldst_unit.h` / `coalescing_unit.{h,cpp}` (probes, shadow election, dest through `stage_command`), `cache.{h,cpp}` (dest_reg plumbed through `LoadCommand`/`ClientAct`/`LinePortApply`/MSHR alloc; store trail), `load_gather_buffer.{h,cpp}` (×4 entries, `(warp,dest)` routing keyed on the scoreboard's WAW uniqueness, flat-index writeback pick, and a warp-keyed `try_write` compatibility form asserted legal only at one outstanding entry), `timing_model.cpp` (probe wiring). The schedule-pinning tests (`test_memory_path_composed_timing`, `test_coalescer_two_slot`, `test_l1_client_face`) pin B and run with the flags unset; the variant itself has no targeted tests (logged in `UNTESTED.md`) pending the plausibility verdict. The load→use distance instrument (`GPU_SIM_LOADUSE=1`, functional model) stayed scratch-only and is reproducible from this plan's description.

## Next phase: RTL plausibility, per change

1. **Issue-block:** per-warp LSU-outstanding state at the scheduler — set at issue; cleared by load writeback (existing path) and a new store-entry-retire wire from the coalescer; generalizes to `outstanding < N_gather_entries`. Expected cheap; confirm no new issue-stage timing pressure.
2. **Store recurrence 5:** requires freeing the client face before the compose-record path drains (today's hold 10 = record path + free + rank). Find what actually forces the trail — is an early regrant safe against the write-record structural hazard, or does it need a second record slot?
3. **Shadow election:** the P25 rounds priced the duplicated per-slot election cones at 4.54/5.55 ns of the 6.667 ns period — pre-computing the *next* group during the attempt must not lengthen that cone; likely needs the next-leader encode registered off the residual update. Check against the two-slot fit (P25 closed at +0.123).
4. **Gather ×4:** storage is byte-enabled RAM rows ×4 (M10K/MLAB ledger check owed), plus an entry-index tag through MSHR/act metadata, a wider writeback pick (32 candidates), and the §5.2.1 claim protocol carrying an entry id. Interaction with the per-warp §5.2 ordering wording needs a spec rewrite (entry-level ordering retained; writebacks may complete out of order across a warp's entries — scoreboard-sound, distinct `rd`).

Adoption checklist when/if plausible: config knobs (not env vars), spec §4.9/§5.2/§5.2.1/§5.3 amendments, schedule-pin test retargets, divergence-register entries, and an RTL counterpart plan with fit gates.
