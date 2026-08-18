# Warp scheduler + scoreboard RTL bring-up: the issue stage lands and the spine closes its loop (`shrewdly-scheduling-shrike`)

**Status: ROUND 9 COMPLETE AND VARIANT 9B ADOPTED 2026-08-17 (user decision) —
the campaign shape is now ROUND-8 BASE + THE SELECT PICK|RECORD SPLIT, installed
at `rtl/core/warp_scheduler.sv`, and the campaign is NOT closed: P43 measures
−4.405 (slow −40C) / −4.736 (slow 100C) against the 6.667 ns period, the best
of the walk by 1.183 ns over round 5 but STILL RED at the 150 MHz gate.
Resources 0/0/0 EXACT (M10K/MLAB/DSP), ALM 3,462, registers 7,240, fitter
Successful. The split is SCHEDULE-NEUTRAL AND PROVEN, not merely argued: the
raw winner one-hot registers straight off the reverse barrel, the record's
narrow half becomes nine per-warp live-verdict planes with no cross-warp mux on
their input cone, and the record's facts are derived the following cycle as one
8:1 AND-OR at the head of the ACT rank that consumes them — no rank added, no
§4.7 anchor moved (ALU 8 / MUL 15 / SFU 28 / DIVIDE 279 / SHLD 14, BITMAP_LEN
280, travel window 5, POP_OFF_SHLD 9), ACT still at pick+1, pop still at the
pick edge, port list byte-identical (P44 not resubmitted). Variant 9A (the same
split on the round-5 base) passed BOTH TBs completely unchanged in both X modes,
which is the empirical proof of cycle-identity; 9B's TB census is bit-identical
to round 8's, so the split contributes no divergence of its own on either base.
WHAT THE ADOPTION BUYS AND WHAT IT COSTS: it inherits round 8's ONE-ENTRY
CONSERVATIVE OCCUPANCY MARGIN — the campaign's only behavioral divergence,
user-approved, registered as L8 below and now documented in spec §4.3. THE
STANDING STRUCTURAL VERDICT IS NOW FOUR-POINT: the decision recurrence measures
~13 ns whenever the winner record is COLLECTED INSIDE the pick cycle
(reconcile-as-prefix −5.588 / resolve-as-suffix −6.314 / reconciliation-deleted
−6.655) and ~10.4 ns when it is NOT (9B, −4.405); 9A's −7.243 records the
refuted composition — the split composes with the base that deletes
reconciliation and not with the one that reconciles exactly, because the latter
reads the record as a serial prefix of the pick. 9B's residual, itemized and
UNSPENT: §4.9 release tail 2.44 (now the tail binder, and the one segment with a
proven cheaper form already in the tree), derived-record AND-OR head 1.92,
countdown guard 1.34, conjunction 1.08, pick core 3.33 (irreducible without a
fourth rank), 0.27 entry — 59.8% interconnect, so physical clustering / raised
effort, never tried on this unit, is the honest next physical lever; the
NUM_WARPS=4 width datapoint remains priced and unspent. Previously: rounds 7 and
8 both measured negative and were reverted; PAUSED 2026-08-16 (user direction) mid-Phase 3, at the round-5 best
shape (P43 −5.588, resources 0/0/0 exact; P44 all hard gates pass, informational
−5.736). Both pre-authorized stage insertions spent; round 6 measured negative
and reverted; the endgame authority rescinded before polish/third-rank were
exercised. Resumption = a user scheming session on the closure approach.
Original ratification: RATIFIED 2026-08-15 — D1–D6 all resolved (user, same day): D1 suppress-at-issue, D2 counters un-frozen (sim realigns), D3/D4/D5 deferrals accepted, D6 travel window 3, P44 timing informational. Execution not yet started.**

> Terminology. "The scheduler" is the §4.3 issue stage: the RR scan, the issue
> bookkeeping (unit countdowns, the binding writeback bitmap, the FIFO-occupancy
> gates), the branch shadow, the barrier park/release, and the issue-consumed
> instruction arms. "The scoreboard" is the §8 state block: the per-(warp,reg)
> pending bits and the three per-warp outstanding-counter families
> (tensor/copy/LSU). "The spine" is the landed grebe cluster
> (`opcol` + `gprf_file` + `wb_arbiter`). Divergence candidates are lettered C*;
> decision points are D*. Probe numbers: P43 (scheduler+scoreboard standalone),
> P44 (composed issue cluster). Job dirs `rtl-warp-scheduler`, `rtl-issue-cluster`.

## Thesis

1. **It is the highest-leverage remaining unit.** Every execution unit, the
   spine, the LSU, the scratchpad, and the copy engine are timing-closed with
   TB-driven faces waiting on exactly this producer: the spine's issue face
   (`opcol.sv:36-40`), the four exec-unit dispatch faces, the copy engine's
   descriptor-accept/occupancy/completion trio, `lsu_cluster`'s occupancy and
   `eret_*` observables, `smem_unit`'s `fifo_size_q` and
   `store_path_quiescent_q`, and `tensor_cmd_fe`'s `pushes_q`/`comp_*`. The
   grebe plan explicitly carved this campaign out
   (`gladly-granting-grebe.md:252`): "Scheduler + scoreboard are their own
   campaign."
2. **It converts the tree's one unenforceable contract into a checkable one.**
   The wb_arbiter's central input contract — at most one due writeback presents
   on any cycle (`wb_arbiter.sv:9-16`) — is a TB-legality obligation today;
   `UNTESTED.md` notes no mechanical gate can see a scheduler-bitmap violation
   until the scheduler exists. P44's closed-loop composition makes it a live
   assertion for the first time.
3. **It is the gating unit for the first fetch-to-writeback cluster.**
   `rtl/CLAUDE.md` names "issue + scoreboard + operand collect as one DUT" as
   the next cluster rung. Fetch/decode/IMEM and the host interface both sit
   behind this unit, not beside it.

**Structural directive (from the standing decisions this plan inherits):** the
RTL mirrors the sim edge-for-edge on the issue path (issue N → face N+1 →
dispatch N+2), the §4.7 offset set is ALU 6 / MUL 13 / SFU 26 / DIVIDE 277
with bitmap length 278, and warp state is flops — no RAM structure anywhere in
this unit pair (the instruction buffers, the one candidate storage body, are
explicitly out of scope per D4).

## Boundary contracts

### Downstream — exists, closed

- **Issue face (the one we finally drive):** `is_valid_q` + `is_bundle_q`
  (128-b `dispatch_pkg::dispatch_bundle_t`), REGISTERED forward, held frozen
  through a `wb_stall` cycle (`opcol.sv:36-40`).
- **`wb_stall`** COMBINATIONAL backward from `wb_arbiter` (row 16): top-of-cycle
  early-return, all bookkeeping frozen in lockstep, output register retained.
- **`cmt_*` clear face** from `wb_arbiter` (REGISTERED forward, never frozen):
  `cmt_valid_q && cmt_dest_q != 0` clears `(cmt_warp_q, cmt_dest_q)` pending,
  visible +1 = §8's clear timing. Note `cmt_valid_q` pulses for x0 winners; the
  scoreboard does its own `dest != 0` test (sim parity:
  `writeback_arbiter.cpp:167`).
- **`divide_unit.busy_q`** REGISTERED backward — the one surviving unit-busy
  poll (row 4), OR'd with the travel-window countdown (D6 pins the window).
- **`tensor_cmd_fe`**: `size_q`/`pushes_q` (REGISTERED, `pushes_q` WRAPS —
  modular in-flight arithmetic) for the occupancy gate; `comp_valid/comp_warp`
  COMBINATIONAL backward for the outstanding-tensor decrement (row 22).
- **`copy_engine`**: `fifo_size_q`/`fifo_pushes_q` (wraps, modular) for the
  occupancy gate; `comp_valid_q/comp_warp_q` REGISTERED for the
  outstanding-copy decrement (row 26 — but see D2); `acc_*` descriptor-accept
  is ours to drive at integration (not composed in this campaign).
- **`lsu_cluster`**: `st_fifo_count_q` exists; the push counter the sim's
  occupancy gate subtracts against is **sunk internally**
  (`lsu_addr_fifo.sv:304-305`) — Phase 0 exports it. `eret_valid_q/eret_warp_q`
  is the entry-retire decrement (row 29); the gather file's release is row 28.
- **`smem_unit`**: `fifo_size_q` (occupancy), `store_path_quiescent_q` (the
  §5.7 AND into barrier release — the AND belongs to the scheduler); the SHLD
  reserved-writeback gate additionally needs a completions-total export that
  does not exist yet (row 30a) — Phase 0 adds it.

### Upstream / sideways — provisional, TB-driven this campaign

- **Instruction-buffer head face** (per warp): head-valid + head entry
  (decoded fields + pc + prediction) + pop. The buffers themselves belong to
  fetch/decode (D4); the TB stands in for decode.
- **Active mask per warp**: rides the head face as TB-supplied state (D3 defers
  mask/RPC-stack storage).
- **Redirect/flush**: fetch owns the PC and applies redirects; the TB stands in
  for the redirect-applied shadow clear (`note_redirect_applied`'s RTL twin is
  a fetch obligation; the ALU's `bs_clear` correct-resolve pulse is real and
  consumed in P44).
- **ECALL deactivation**: the sim wire runs opcol→warp-active between evaluate
  phases (row 18). opcol has no such RTL face yet; P44 adds a one-pulse
  `deact_valid_q/deact_warp_q` output to opcol (a small, spec'd addition — §6.5's
  "marked inactive at dispatch").
- **Panic**: `panic_issue_inhibit` input pin + a flush port, TB-driven;
  the full panic controller and the travel-window counter compensation are
  out of scope (D5).
- **TMEMRD parity gate**: the orchestrator's published 2-ahead drain-parity is
  a TB-driven input pin this campaign.

## The units

Schedule contract — every forward edge REGISTERED, mirroring the sim: the
eligibility scan and selection happen in cycle N from committed state; the
issue face presents at N+1; all bookkeeping mutations land at N's commit;
`wb_stall` freezes everything in lockstep (single early-return posture, the
sim's exact shape).

1. **`rtl/core/issue_pkg.sv`** — issue-side types: the buffer-head entry
   struct (decoded fields ⊇ the bundle's, + prediction), the
   per-warp-outcome diagnostic enum (the sim's 20-value
   `SchedulerIssueOutcome`, exported for TB observability), geometry
   (bitmap length 278, travel-window constant per D6). Bundle/offset
   constants stay in `dispatch_pkg` — no duplication.
2. **`rtl/core/scoreboard.sv`** — the §8 state block as one registered unit:
   256 pending bits ({warp,reg}, x0 hard-excluded on set/read/clear), three
   8-bit counter files × 8 warps, set port (from the scheduler, at issue),
   clear port (from `cmt_*`), the three decrement faces (tensor comb-backward,
   copy registered, LSU ×2 registered), same-cycle inc+dec composing in the
   staged next value, D1's inactive-load resolution, D2's freeze posture.
   Query port: combinational read of committed pending state for the
   scheduler's RAW/WAW conjunction (registered-state read, not a wire race).
3. **`rtl/core/warp_scheduler.sv`** — the §4.3 stage: per-warp `active_` +
   `barrier_arrived_` + branch-shadow bits; `rr_pointer_` (+1 per non-frozen
   cycle, unconditional); the loose-RR first-eligible scan with the gate order
   exactly as the sim (`warp_scheduler.cpp:347-723`): active → barrier →
   head-valid → shadow → scoreboard RAW/WAW → TWAIT → CPWAIT → per-unit
   structural gate → TMEMRD parity; `unit_busy_` countdowns (ALU none, MUL 8,
   SFU 24, LDST agen spacing, DIVIDE travel-window∨`busy_q`); the 278-slot
   binding writeback bitmap + head (armed only when `has_rd && rd != 0`;
   SHLD reserved at 12 with the one-cycle hold margin and the
   deferral/unreserved fallback per §4.3); the four occupancy gates with
   modular in-flight arithmetic; issue-consumed arms (BARRIER park/atomic
   release with the `store_path_quiescent_q` AND, TWAIT/CPWAIT threshold
   holds, TMEMBASE/CPSHAPE side-state writes per D-scope, EBREAK/INVALID
   panic-registration stubs behind the inhibit pin); the registered issue
   output driving `is_valid_q`/`is_bundle_q`; per-warp TMEM-base and
   copy-shape registers with the CPASYNC snapshot sideband (in scope —
   they are issue-stage state, §2.5/§2.7.1).

## Composition

**`rtl/core/issue_cluster.sv` (P44)** — scheduler + scoreboard + the spine
(`opcol`, `gprf_file`, `wb_arbiter`) + `alu_unit` + `divide_unit`, wires only.
The first closed-loop DUT: instructions issue, collect operands, execute,
arbitrate, write back, and clear their own pending bits; the branch shadow
closes through the ALU's real `bs_clear`; the divide exercises the 277 slot,
`busy_q`, `dv_due_q`, and the `wb_stall`-adjacent due path; the ≤1-due
invariant runs as a live TB assertion every cycle. MUL/SFU/LDST/SMEM/tensor/
copy faces stay TB-driven at the cluster edge (their occupancy/completion pins
driven with legal traffic). ECALL deactivation wires opcol→scheduler.

## Resource and timing posture

- **M10K: 0 exact. MLAB: 0 exact. DSP: 0 exact** (hard rule for non-tensor
  units) at P43. P44 = the spine's 64 M10K exactly, nothing more.
- **ALM: measured, no bracket** (standing lesson; the tree is already ~48.4 K
  composed + ~22 K standalone exec units against 41,910 — every ALM is
  deficit; the budget doc has no scheduler row to confirm or refute).
  Predicted flop envelope for honesty, not a gate: ~256 pending + ~192
  counters + ~278 bitmap + ~200 warp/shadow/barrier/pointer/side-state +
  128 output ≈ 1.1–1.3 K regs.
- **Timing: P43 150 MHz hard** (leaf policy, standard effort). **P44
  resources = hard gate, timing = informational at cluster scale** (P23/P27/P34
  precedent) unless the user re-rules.
- Watch classes, pre-registered for `expected.json`: (W1) the 8-warp
  gate-conjunction scan feeding the 128-b bundle mux — the widest cone;
  (W2) the scoreboard RAW/WAW indexed reads (per-warp head rs1/rs2/rd into a
  256-b committed plane); (W3) the occupancy modular subtracts; (W4) the
  bitmap-slot index add + refuse conjunction at offsets {6,13,26,277,12};
  (W5) the barrier release popcount-equality.
- Ordered remedies, schedule-free first: (1) per-warp pre-decoded head
  constants at buffer-push time (the SFU descriptor-pre-decode lever — decode
  work moves to the TB/decode side of the face); (2) `dont_merge` banded
  control replication (P30/P39 idiom); (3) work-upstream pre-computation of
  per-warp gate partials from committed state where the sim already reads
  committed state (occupancy gates, counters — cycle-neutral by construction);
  (4) algebraic cuts at flagged endpoints. **Then, user-decision only:** any
  remedy that adds a cycle to the issue path (a decide/act split of the scan,
  C3) — that rewrites the §4.7 anchor and is never a silent landing.

## Registered-divergence candidates (small-divergence policy)

- **C1 — pre-registered eligibility partials.** Safe only for gates the sim
  itself reads from committed state (all occupancy/counter/busy gates);
  cycle-neutral there, so not a divergence at all. Forbidden shape: staleness
  on the scoreboard/shadow/barrier terms, which would reorder issue decisions —
  a reordering divergence is NOT the small-divergence class and needs the user.
- **C2 — head pre-decode at push.** Moves decode-class logic across the buffer
  face; cycle-neutral, no ledger entry, but it shifts work into the future
  decode stage — record the contract in `issue_pkg` so fetch/decode inherits it.
- **C3 — pipelined issue (decide/act). ADOPTED (user, 2026-08-16) at the P43
  round-1 verdict** (−19.521: the single-cycle scan-act cone is ~2× the
  period even after the ~9.3 ns cycle-neutral diets). Fully pipelined — 1
  issue/cycle sustained, a single-entry bypass in the decide rank covers the
  in-flight act-rank record (RAW/WAW, bitmap slot, countdown/occupancy,
  shadow/barrier terms). +1 cycle of issue-path latency only. New anchors:
  §4.7 offsets ALU 7 / MUL 14 / SFU 27 / DIV 278 / SHLD 13, BITMAP_LEN 279,
  divide travel window 4. RTL + RTL TBs move now (window open); sim + spec +
  reference traces realign at Phase 4 with flagship A/B. **The user
  additionally pre-authorized a SECOND stage insertion if the fit demands it
  ("I don't expect this latency to be critical") — standing schedule budget,
  spent only if a post-split round stays red.**
  **SECOND STAGE SPENT (user, 2026-08-16, at the round-4 verdict −9.994 with
  the schedule-free well dry): the three-rank ELIG → SELECT → ACT path,
  legal at full 1-issue/cycle same-warp throughput ONLY together with a
  2-DEEP instruction-buffer head face (D4 REVISED: the head face exposes
  two entries per warp; fetch/decode inherits the two-entry contract,
  recorded in issue_pkg; round 3's refusal proved the 1-deep face forces a
  2-cycle same-warp interval, measured at a ~10% upper-bound flagship cost
  and rejected). Anchors move +1 again — §4.7 ALU 8 / MUL 15 / SFU 28 /
  DIVIDE 279 / SHLD 14, BITMAP_LEN 280, travel window 5 — and the Phase 4
  realignment models the composed machine as the single-cycle stage plus
  TWO output registers. Bypass depth 2; eligibility computed per head
  entry pair.**

## Execution ledger (amendments + registered divergences, updated as phases land)

**Amendments (orchestrator, flagged for veto):**
- **A1 (Phase 0)** — D1 scoped to global-path loads (see D1's RESOLVED text).
- **A2 (Phase 1)** — the per-warp copy-shape file and CPASYNC's S/L/R/mode
  snapshot move to the DISPATCH side (spec §2.7.1 amended): S/{L,R,mode} are
  register *values*, unobtainable at issue; the in-order single-slot opcol
  makes dispatch-point application observationally identical to issue-point
  (per-warp state, single issue) — including the same-warp back-to-back
  CPSHAPE→CPASYNC case a scheduler-resident file would get wrong. Physical
  home lands with the Phase 2 composition; the scheduler keeps cinc + the
  occupancy gate. The sim stays at issue via its oracle — no divergence.

**Registered divergences / open items (Phase 4 dispositions unless noted):**
- **L1** — global LDST occupancy gate is up to ONE ENTRY more conservative
  than the sim mid-walk (`st_fifo_count_q` opens at first beat,
  `st_fifo_pushes_q` counts at meta push). Overflow-safe; cycle-visible only
  under full-FIFO pressure.
- **L2** — per-path issued/occupancy accounting (global vs shared split;
  shared in-transit measured from `completions_q`) vs the sim's single
  combined `ldst_issued_total_`. Producers publish per-path totals; a
  combined RTL counter would diverge unboundedly.
- **L3** — the §5.7 barrier-release AND (`store_path_quiescent_q`) has no
  sim counterpart; an RTL release can land later than the sim's whenever the
  store path is non-quiescent. Spec-mandated RTL obligation.
- **L4** — timing row 30b's consumer is missing: `smem_unit` ships no
  deadline-hold face, so a reserved SHLD presents at completion rather than
  at its reserved slot (a one-late cascade risk at the arbiter). The
  reservation side is implemented in full issue-side; the hold face is owed
  to `smem_unit` at integration (out of this plan's scope; tracked here so
  it cannot silently drop).
- **L5** — `fl_flush` deliberately does NOT clear the four issued-total
  counters (no RTL producer has a flush port; clearing one side corrupts
  every modular difference). Post-panic restart is `rst_n`; drain semantics
  belong to the host-interface campaign (D5).
- **L6** — `pf_cause_q` for EBREAK is a placeholder 0x0 (the §4.8.2 r31 read
  needs a GPRF port this stage lacks) — panic-campaign item (D5).
- **L7 (NEW at round 5, the three-rank rebuild) — PRODUCER-FREED GATES ARE
  HONORED ONE CYCLE LATE.** Registering eligibility a rank early makes every
  gate a PRODUCER releases one cycle stale. The stage's OWN effects stay exact
  (that is what the depth-2 bypass buys) and every stale term is in the
  CONSERVATIVE direction — the stage refuses an issue it could have made and
  never makes one it should have refused — but the cycle counts move:
  a `cmt_*` pending clear (so **a RAW/WAW dependent re-issues one cycle later
  than a single-cycle stage would — the term with real throughput
  consequence, since it lengthens every §8 dependency stall by a cycle**),
  outstanding-counter decrements (TWAIT/CPWAIT release), occupancy takes (a
  full FIFO reopening), a `dv_busy_q` fall, and a buffer going empty →
  non-empty (its first instruction becomes selectable one cycle later).
  `par_conflict` is the ONE producer term that moves in BOTH directions, so it
  is read LIVE in the SELECT rank — registering it early would be a
  correctness bug rather than a latency one; `active_q`, the barrier arrival
  plane and `shadow_q` are live for the same free → blocked reason.
  **CONSEQUENCE FOR PHASE 4: the realignment model "the single-cycle stage
  plus TWO output registers" is exact only in steady state.** The flagship
  A/B will therefore not come back 0.00%, and the sim realignment must carry
  this staleness explicitly or sim and RTL will disagree on every dependency
  stall. Flagged rather than silently landed; the disposition — model it in
  the sim, or buy RAW exactness back by reading the pending plane live in the
  SELECT rank at a measured timing cost — is a USER DECISION.
  **DISPOSITION (user, 2026-08-16): the sim ADOPTS the RTL's per-term
  staleness semantics — but the realignment starts ONLY after the timing
  effort finishes AND the user signs off on the final RTL shape; Phase 4 is
  gated on that explicit sign-off.** Ratified the same day, the P43 ENDGAME:
  the ~4 ns schedule-free items (the committed-plane release equality —
  itself an L-class rare-event conservative divergence when adopted — plus
  record-B decode and freeze-broadcast banding) with two polish rounds, and
  **a THIRD rank pre-authorized and spent without further consultation if
  polish leaves the gate red** — with the proviso that if the third rank's
  same-warp-throughput analysis demands a head face deeper than 2, that
  requirement is FLAGGED before implementation rather than assumed.
- **L8 (NEW at the round-9B adoption) — THE FOUR OCCUPANCY GATES CARRY A
  ONE-ENTRY CONSERVATIVE MARGIN.** The gates on the LDST addr-gen FIFO, the
  shared FIFO, the tensor orchestrator FIFO and the copy command FIFO are
  evaluated a rank early off committed state, so the decision taken CONCURRENTLY
  with that evaluation is invisible to it by construction — no rank can read a
  winner that has not been picked, and reconciling it at the SELECT is precisely
  the serial prefix the three-way bracket priced at ~13 ns. The blindness is
  covered by a pessimistic margin of ONE ENTRY: where the exact gate admits at
  `in_flight + 1 <= cap`, this stage admits at `in_flight_eff + 2 <= cap`, with
  every adder still reading committed state and every cap compare still exact
  (the modular in-transit arithmetic did not change — the THRESHOLD did). The
  spacing countdowns and the SHLD path predicate are NOT margined — each
  reconciles the concurrent decision EXACTLY from its registered class facts
  (the countdown against the unit class that decision armed, the SHLD
  predicate forced false when it claimed the shared path), so the divergence
  is confined to the four occupancy thresholds. **THE GLOBAL ADDR-GEN GATE IS
  THE ONE TWO-ENTRY CASE, and this entry DISCHARGES a deferred obligation:**
  `lsu_cluster`'s `st_fifo_count_q` opens an entry at its FIRST BEAT while the
  `st_fifo_pushes_q` counter the in-transit difference subtracts against
  advances at the META push, so a mid-walk entry is counted by both terms and
  that gate composes to up to TWO entries of conservatism — one from this
  margin, one from the straddle. `UNTESTED.md` carried that straddle as
  "resolved (or ledgered) at scheduler bring-up"; bring-up is this landing, and
  the disposition is LEDGERED, NOT COMPENSATED — compensating would require
  guessing where in its walk the entry sits. It is conservative in the same
  direction, and `warp_scheduler.sv` carries the contract note in place. The one
  knowable case stays EXACT: when the concurrent winner is the same warp, both instructions
  are entries of one face and the intra-face precompute folds hd0's own path
  class into hd1's verdict. **CONSERVATIVE-ONLY, and the argument is short:**
  within one op of a cap an issue may be REFUSED, or a different warp selected,
  on a cycle the exact machine would have admitted it — nothing issues early,
  nothing issues that the exact machine would refuse, no per-warp ordering
  moves, and the writeback-bitmap collision windows are closed EXACTLY (by
  registered-class guards against constant class-pair masks), so the bitmap is
  not part of this divergence. **NO DEADLOCK:** the FIFO whose occupancy is
  margined drains independently of the warp waiting on it, so committed state
  always catches up and the refusal is a delay of cycles, never a hold. TB
  census: the cluster corpus is cycle-identical; the pair TB's five failing arms
  are all this margin class (FIFO-at-cap−1 refusals), with zero early issues,
  zero wrong-path issues and zero ≤1-due violations. **FLAGGED AND
  USER-APPROVED** at the round-9B adoption — a sanctioned landing, not a silent
  one — and recorded in spec §4.3 as documented RTL behavior. **DISPOSITION:
  mirrors L7 — the timing model keeps the EXACT thresholds and adopts the
  hardware's semantics at the same realignment, which starts only after the
  timing effort finishes AND the user signs off on the final RTL shape.**

## Phases and staffing

Per the standing staffing rule: **Opus sub-agents implement**; the orchestrator
reviews each unit against this plan and the spec before it advances; mechanical
gates verify; consolidation review before the closing commits; test authoring
beyond smoke is deferred (settle-first) with the window tracked in
`UNTESTED.md` and every pass logged in the Test-Yield Log.

0. **Spec + decision closure, export gaps, doc hygiene** (orchestrator +
   implement/opus for the mechanical edits). Ratify D1–D6; edit the spec in
   place: the D1 clear rule into §8/§5.2, the D2 freeze posture into
   §4.6.2/§8 + `timing_discipline.md` rows 22/26/28/29, fix §4.7's stale
   "issue + 37" (:805 — the table's 277 is authoritative), pin the divide
   travel window (D6), delete the vestigial `opcoll_cooldown_cycles_` row,
   and fix the known drift (probe README's missing P40 row + Flow lines,
   `opcol.sv:16` "offset 3" comment, budget headroom ≈263-vs-≈279
   inconsistency). Export the two missing pins: `lsu_cluster` push-count,
   `smem_unit` completions-total (2-line REGISTERED exports; L0 + existing
   TBs green). Sim-side changes only if D1/D2 adjudicate against the sim.
   *Gate: sim regression green; decisions recorded in this doc as RESOLVED.*
1. **Unit RTL — exploration window OPENS** (implement/opus ×2, scoreboard and
   scheduler in parallel after `issue_pkg` lands). Three files + `.f` lists +
   `add_rtl_unit` L0 registrations + smoke TBs (both `--x-assign` modes;
   reference models hand-derived from the spec, never from the sim or DUT;
   the scheduler smoke drives every gate class at least once, including
   wb_stall freeze × barrier and wb_stall × counter-decrement — the two
   interactions no sim test covers). `UNTESTED.md` window entry with
   `SYNTH-PENDING`; Test-Yield Log rows. *Gate: L0 tree-wide; smokes green in
   both modes.*
2. **Composition** (implement/opus). `issue_cluster.sv` + the opcol
   deactivation face + the closed-loop TB: retire `tb_opcol_wb_cluster`'s
   internal scheduler model in favor of the real DUT pair, port its scenarios,
   add the ≤1-due-per-cycle live assertion, divide-vs-ALU bitmap contention,
   barrier-across-freeze, and a RAW-latency ping-pong (issue→WB→clear→re-issue
   = the §8 minimum-1-cycle contract). *Gate: full RTL suite green in both
   modes.*
3. **Fit gates** (validate/opus, submit-and-poll per the worker convention;
   never block on the VM). Jobs `rtl-warp-scheduler` (P43),
   `rtl-issue-cluster` (P44); probe README rows + Flow lines; budget doc gains
   a fit-confirmed scheduler/scoreboard row; `SYNTH-PENDING` cleared per
   harvest. Timing rounds fix-or-revert against the ordered remedies only;
   two failed fixes on one cone = escalate with the path reports. *Gate: all
   harvests ACCEPTED.*
4. **One-time sim realignment — window CLOSES** (orchestrator + implement).
   Disposition the divergence ledger (target: empty, the grebe NIL precedent —
   the sim is already the edge-for-edge reference); any C3-class adoption
   realigns sim + spec + reference traces in one pass; A/B flagships for the
   record (expected 0.00% if the ledger is empty). *Gate: ledger dispositioned;
   window CLOSED at convergence.*
5. **Closeout** (orchestrator). Both trigger tables: spec RTL notes,
   `rtl_arch.md` entries (+ probes table), `fpga_resource_budget.md`,
   `project_status.md` rewrite (Open paragraph shrinks to fetch/decode/IMEM +
   host interface; probe rows; Test-Yield entries), `UNTESTED.md` convergence
   entry with the ladder rebuild owed (L1/SVA on the enumerated contract
   points — the ≤1-due invariant first, per its UNTESTED flag — recaptured L2
   via an extended §4.8 stream carrying the scheduler's decision cycle +
   diagnostics + op/imm, L3 lockstep vs `WarpScheduler`/`Scoreboard`).
   Consolidation review over the full range; commit; this plan → `archived/`.

## Decision points

- **D1 — fully-inactive non-x0 load pending bit (SPEC HOLE). RESOLVED (user
  2026-08-15): suppress the pending set at issue when `active_mask == 0`.
  AMENDED at Phase 0 (orchestrator, flagged for veto): the suppression is
  scoped to GLOBAL-PATH LOADS only.** The general form opens a WAW
  early-clear hole — a fully inactive fixed-path op still presents its
  writeback (only `x0` suppresses presentation, §4.7), so with its set
  suppressed, its `cmt_*` clear would release a *later* same-`rd` writer's
  pending bit early. Global loads are the one case whose completion
  (entry-retire) carries no destination — exactly the ratified wedge. A
  fully inactive **shared** access is outside the scratchpad path's
  contract altogether (the FIFO entry requires a live lane; the sim asserts
  it) and is recorded as an open corner of the divergence rules, owned by
  the front-end campaign, not resolved here.
  §8 clears pending only via the arbiter's `cmt_*`; a fully-inactive load's
  only completion is the coalescer entry-retire, which carries no dest — the
  bit would never clear and the warp wedges. Issue-local, no new plumbing;
  the outstanding-LSU counter still counts the op; mirrored in the sim with a
  targeted test. Rejected alternatives: widening `eret_*` with dest/has_rd
  (touches the closed coalescer contract); a synthetic gather completion.
- **D2 — are the outstanding counters inside or outside the wb_stall freeze
  (SPEC CONTRADICTION). RESOLVED (user 2026-08-15): counters UN-frozen.**
  The counters live in the scoreboard and the scoreboard commit goes un-gated
  (the arbiter/`cmt_*` precedent — it already commits through stalls); the
  shipped un-gated `copy_engine` completion pulse is already correct; the sim
  realigns its tensor/copy/LSU decrement gating (rows 22/26/28/29) to match.
  Cycle-visible on stall cycles — realignment + flagship A/B in Phase 4, spec
  §4.6.2/§8 + `timing_discipline.md` edits in Phase 0.
- **D3 — divergence mask + RPC stack storage: deferred. RESOLVED (user
  2026-08-15): deferral accepted.** Assigned to the
  front end at the ALU close; the ALU's `dv_push*`/resolve faces stay
  TB-observed and the mask rides the TB-driven head face. Re-pricing if
  reversed: a per-warp 32-entry stack file + mask registers + the JOIN
  multi-merge hold handshake — a unit's worth of work with no spec
  microarchitecture yet.
- **D4 — instruction buffers: deferred to fetch/decode. RESOLVED (user
  2026-08-15): deferral accepted.** The scheduler
  consumes a per-warp head face; buffer storage, occupancy back-pressure, and
  flush live with their fetch-side producers. Re-pricing: buffer storage +
  flush semantics join this campaign (~the killdeer FIFO class).
- **D5 — panic scope: inhibit pin + flush port only. RESOLVED (user
  2026-08-15): deferral accepted.** Registration idiom for
  EBREAK/INVALID lands (issue-consumed arms), but the panic controller, drain,
  and travel-window counter compensation wait for the host-interface campaign.
  Re-pricing: §4.8.1's full cascade joins now.
- **D6 — pin `kDivideTravelWindow`. RESOLVED: 3** (the sim's constant; "~3
  registered edges" made exact), written into §4.3 and `issue_pkg`. The RTL
  gate is `countdown ∨ busy_q`; the exact value is the only thing preventing
  a double-DIV issue. Also ratified with the plan: **P44 timing posture =
  informational** (resources hard: 64 M10K exact / 0 DSP), the P23/P27/P34
  precedent; 150 MHz cluster closure re-opens at full-SM floorplanning.

## Non-goals

Fetch, decode, IMEM, PC/redirect plumbing, the instruction buffers (D4);
divergence stack/mask storage (D3); the panic controller and host interface
(§6 — CSR/DMA/STATUS.DONE aggregation, D5); composing the copy-engine /
tensor / LSU / SMEM faces (their pins are TB-driven at P44's edge; full-SM
integration composes them); any exec-unit or spine change beyond the opcol
deactivation face and the two Phase-0 pin exports; the ladder rebuild
(logged as owed, per settle-first).

## Risks

- **The scan cone (W1) fails 150 MHz and every schedule-free remedy is
  exhausted** → C3 is a user decision that moves every §4.7 anchor; priced
  as the campaign's worst case.
- **D2 adjudicates against the shipped copy engine** → `copy_engine.sv`'s
  completion face gains a gate (small, but re-opens a closed unit's contract
  header + its smoke).
- **Worker unavailable at Phase 3** → `SYNTH-PENDING` per the tier-2 rules;
  never block.
- **The ≤1-due assertion fires in P44** → that is the campaign doing its job;
  fix-or-revert in the offsets/bitmap, never by weakening the assertion.
- **ALM lands large** → no bracket was committed; the number feeds the
  reduction campaign's sizing either way. A measured surprise is a report,
  not a gate failure.
