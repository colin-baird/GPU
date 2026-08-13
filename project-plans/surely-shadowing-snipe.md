# surely-shadowing-snipe — RTL adoption of the plover recovery set, fit-gated

**Status:** OPEN — phases 1–2 (implementation) COMPLETE 2026-08-12, tier-1 green; phase 3
(fit gates) round 1 harvested (P22 pass; P25/P26 timing red; P27 resources pass with one
forbidden family) → schedule-free remediation committed (`a0a60a6`) → round 2 in flight;
**phase 4 (sim realignment + default flip) COMPLETE 2026-08-12** — 638/638 green, schedule
pins retargeted with RTL-header derivations, plover closed as ADOPTED. Realignment findings:
the D-J "sim needs no counterpart" register was REFUTED (the old store cadence, not the
screen, ordered the store→read pair — `record_blinds_read` added); the RTL's `ser_valid_q`
pulse is store-only and would leak a scheduler counter slot per fully-inactive LOAD entry
(RTL obligation logged in UNTESTED + spec §5.2 RTL note; widen at the next coalescer touch);
merge-fell and pin-clear-window are modeled as mechanism divergences (live-tail re-read /
one-cycle refusal). Remaining: the round-2 fit verdicts, the A/B re-measure, closeout. **The campaign additionally surfaced and fixed two pre-existing §5.4
same-line ordering defects in `lsu_l1`** (residency-only hit disposition; the transport
screen's blind spot to cache-side records) — records in the verdict register and the
Test-Yield Log; the timing model still carries both plus the four adopted schedules
(divergences D-I/D-J, store cadence, K3, gather routing key) until phase 4. Phase-1 outcome
notes: change 2 achieved store recurrence **6, not 5** — the last cycle is the client face's
outcome-at-grant (D-B), and moving the outcome earlier was analyzed and REFUSED (the payload
walk's seat binding would corrupt a refused-then-granted store's beat 0; a client-face
payload-contract change, deliberately not taken). Change 3's shadow seed runs one cycle
later than first sketched (registered operands, first group of an entry only; promoted
groups present at OUTCOME+1 as planned). Change 4 routes by entry id in the opaque tag —
no MSHR/lsu_l1 change — and chose decoded per-row fill enables (no schedule move; the
completion→writeback +3 stands).
**Parent:** `promptly-unwedging-plover.md` (the sim experiment, arm C). This plan is the
"RTL counterpart plan with fit gates" its adoption checklist calls for. The sim variant
does not become the default until every change below clears its fit gate and the one-time
sim realignment lands (phase 4).

## Scope

The four plover levers, implemented in the shipped RTL and accepted only on harvested
Quartus refits:

1. **Issue-block at the scheduler** (RTL half now: the coalescer's store-entry-retire
   pulse `ser_*`; the per-warp outstanding counters land with the scheduler itself, which
   does not exist yet). The same-`rd` load condition is subsumed by the scoreboard's WAW
   gate; the scheduler-side gate reduces to `outstanding < N_gather_entries`. The RTL
   clear path is registered, so warp re-eligibility lags the sim's same-tick probe by 1–2
   cycles — the sim gate is respecified to a registered clear at realignment (not a
   divergence entry).
2. **Store recurrence toward 5** — second write-through record slot in `lsu_l1`
   (divergence D-D's own named remedy), tap runs double-buffered, in-order hand-off to an
   unchanged transport face; the both-full case backstops exactly where `wthru_free`
   gates today. Store outcome timing moved earlier than the grant only if the rank-held
   no-stale argument survives scrutiny.
3. **Intra-entry shadow election** in `lsu_coalescer` — successor group elected in the
   attempt's shadow, presented at OUTCOME+1; intra-entry cadence 8/7 → 6/5. Construction
   constraint: the committed ELECT (4.54 ns) and MATCH (5.55 ns, binding) cones gain zero
   levels — shadow reuses the seed encode and the idle ELECT cone, and duplicates only
   the MATCH compare bank per slot.
4. **Gather file ×4 entries per warp** — RAM 8→32 rows (zero M10K delta expected: the
   byte-enabled ×32 packing rule prices width, not depth), control state ×4, entry index
   carried in the existing opaque client tag (no new MSHR field), claim face gains an
   entry id, pick widened to 32 candidates, and the pre-named fill-select remedy
   (register the fill select off the tag / per-warp decoded fill enables) applied — the
   32:1 select makes it mandatory.

## Execution order

- **Phase 1 (parallel):** change 2 (`lsu_l1`) ∥ changes 3+1 (`lsu_coalescer`). Disjoint
  files; spec edits partitioned (§5.3.2 vs §5.2/§4.3).
- **Phase 2:** change 4 (`lsu_gather_file` + coalescer claim/tag side), serialized after
  the shadow-election reshape — both touch the coalescer.
- **Phase 3:** fit gates (below). Acceptance is per-change; a red gate is fix-or-revert.
- **Phase 4:** one-time sim realignment — env vars → config knobs, default flipped to the
  adopted schedules, schedule-pin tests retargeted, divergence register and
  `project_status.md` rewritten, `bench_compare` re-measure vs `b1ba2d1`. Then plan
  closeout and the (already-owed, still-owed) ladder rebuild.

## Fit gates (the acceptance criteria)

All on the remote worker per `quartus_synthesis_worker.md`; P27 on its recorded
raised-effort config. Baselines are the 2026-08-10 post-bus-narrowing harvest.

| Probe | Baseline | Hard gates | Watch items |
|---|---|---|---|
| P25 `lsu_coalescer` | 1,942 ALM / 3,320 regs / 13 MLAB / 0 M10K / 0 DSP, +0.437 | 150 MHz closed standalone; 0 M10K / 0 DSP; MLAB count unchanged | ALM growth = shadow compare bank + ~60 flops/slot (fit prices it); NO new levels on ELECT/MATCH cone paths — a worst path through the committed MATCH compares that lengthens vs baseline fails the gate |
| lsu_l1 / `l1_cluster` probe | P22/P23 basis rows in `expected.json` | resources exact per basis; standalone closure holds | second record accumulator storage form (flops vs MLAB) priced; the pre-named `pay_idx_q` MLAB-write family must not grow |
| P26 `lsu_gather_file` | 913 ALM / 1,706 regs / 32 M10K, +0.144 | **32 M10K EXACT** (depth ×4 must be free); 150 MHz closed standalone | control ×4 ALM/reg growth; the widened pick and 32:1 metadata mux each keep their own cycle; fill-select remedy verified in the netlist |
| P27 `lsu_cluster` composed | 12,285 ALM / 14,542 regs / 85 M10K / 164 MLAB / 0 DSP, informational −1.167 | **85 M10K EXACT / 0 DSP**; fitter Successful on the raised-effort config; ALM within a pre-registered band (set at submission from the standalone deltas) | timing informational per the standing posture, but the forbidden-family rules bind: zero `lsu_agen`/`lsu_l1`-originated launches, no coalescer MATCH-half family, no gather metadata-mux family, nothing launching off an outcome pin |

## Standing rules that apply

- Exploration window REOPENS for `lsu_coalescer`, `lsu_l1`, `lsu_gather_file`: mechanical
  gates only, no new authored collateral, `UNTESTED.md` entries (with `SYNTH-PENDING`
  until each fit harvests). Schedule-pinned TB expectations that the change intentionally
  moves are retargeted to the new documented schedule — that retarget is documentation,
  not test authoring. The ladder rebuild is owed at close, now against the final shapes.
- Orchestrator commits; one commit per change, docs bundled.
- Any client-face protocol contract change (the two-clock shape) or spec ambiguity stops
  the line for user sign-off.
