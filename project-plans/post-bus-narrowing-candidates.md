# Post-Bus Narrowing Candidates: Record Rows to MLAB, Beat-Serialized Gather Writeback

**Status: BOTH CANDIDATES LANDED 2026-08-10 as one combined array-reshape round —
RTL, spec, TB retimes and the joint fit pre-registration shipped; fits SYNTH-PENDING
(P18/P23/P26/P27, folded with the still-owed payload-bus refits).** The elaboration
review verified every cycle claim below against the RTL before implementation; the
decisions it fixed and the deltas from this draft:

- **Candidate A shipped PAYLOAD-ONLY.** The 4 × 312 offset ride-along was rejected on
  an arrival-shape asymmetry the draft did not name: the payload arrives row-serial
  (the pin contract — perfectly matched to the MLAB's one write port) while the
  offsets arrive grant-parallel with the command pins not held past G, so serializing
  them needs a ~168-bit staging rank that cancels the offset-flop deletion. The
  presence-matrix half of that question was already moot — `pres_q` latches at grant
  from the presented command. Shipped: a 4 × 256 `prim_ram_mlab` (13 blocks), the
  select mux's payload leg becoming the read address, a `BEATS == 1` flop-fallback
  generate arm (the wrapper's DEPTH ≥ 2 guard), and the RDW discharge restated in the
  unit header against the wrapper's WHOLE-CYCLE same-address clause (Ambiguity 1) in
  strict-inequality form — the draft's "write-edge-then-read" phrasing was the wrong
  shape for that clause, though the discharge itself holds. Zero test edits: all six
  `tb_l1_data_array` builds passed verbatim.
- **Candidate B shipped with the control face literally unchanged.** `out_valid_q` /
  `out_op_q` / `out_mask_q` / `out_tag_q` keep their exact shape and cycle; only
  `out_data_q` is deleted, replaced by the ~286-bit `wbb_*` beat rank (valid
  gather-qualified at the source, 256 b data, 8-b serve mask, **the phase one-hot in
  band** — the draft's ~280-bit accounting omitted it, and the serve mask alone
  cannot place byte enables in the 32-lane row — `last`, and the tag on EVERY beat,
  intermediate beats preceding the control pulse). The gather file's completion
  machinery needed NO restructuring: the last-beat control pulse is exactly the old
  `wb_valid_q` event, so slot accumulation, the completion equality and the x0 drop
  are untouched — "no mask accumulator" verified against the live `complete_q` shape.
  `lsu_l1` needed no edit. The four composed pins (21/28/56/28) passed verbatim, and
  `wbb_last_q` is retained despite having no consumer today (the in-band run
  delimiter is the face's contract, the tap-rank idiom; this consumer keys on the
  coincident control pulse and sinks it, stated in both headers).
- **Composed verification:** the two candidates merged cleanly (disjoint regions of
  `l1_data_array.sv`) and the composed tree passes the full `check` target 635/635 in
  both X modes, with lint, the naming/plan-ref lints and the signal-diagram snapshot
  green. No sim change, no divergence-ledger entry — the completion cycle is
  unchanged and the timing model is data-free, as pre-argued.
- **Joint pre-registration** lives on the probes' `expected.json` rows: P18 `mlab`
  0 → 13 (now a hard gate naming `payload_q` by design), P23 138 → 151, P27
  151 → 164, P26's 32 M10K held (the ×32 byte-enabled slicing is untouched); the
  register arithmetic (−1,024 payload, −738 result-rank-to-beat-rank at the array
  entity) and the named slack cones are pre-registered there. One submission per
  node measures this round together with the still-pending payload-bus refits.

The original draft follows, unchanged, as the round's design-history record.

---

**Status at drafting: DRAFT — descriptions only, to be elaborated into pre-registered
rounds by a later session.** Neither candidate is approved for implementation yet. Both were
identified in the LSU area assessment of 2026-08-10, immediately after the
beat-serialized store payload bus closed (*neatly-narrowing-knot*,
`project-plans/beat-payload-bus.md`), and both apply that campaign's proven pattern —
the §5.3 fixed phased walk as a just-in-time schedule, MLAB as the storage — to the
last two 1,024-bit structures in the load/store unit. The third candidate from the
same assessment (the write-through-record accumulator via byte-enabled MLAB writes)
was investigated and **declined** the same day; see the verdict register in
`resources/project_status.md` for the measured grounds (byte-enabled LUTRAM inference
refused; ×16 slicing rule; net ≈ −150..−350 ALM not worth a new two-text wrapper).

**Context at drafting.** The LSU composed at 12,797 ALM (P29-era basis; ~30% of the
device) with `l1_data_array` its largest entity at 4,042 ALM / 3,940 regs — and
~2,048 of those registers are exactly the two structures below. Baselines to measure
against: P18 standalone and P23/P27 composed, all on their recorded configurations.

---

## Candidate A — the operand record's payload rows move to MLAB

**What.** The beat-payload-bus campaign left `l1_data_array`'s operand record holding
its 1,024-bit payload in flops, filled by rows at the edges into G+1..G+4 (brief D4
kept it as the rate/double buffer). But the select stage reads exactly ONE row per
cycle — the BEATS:1 payload mux over the record — so the record's payload is the
canonical MLAB shape: a 4 × 256 `prim_ram_mlab` (13 blocks), written one row per
cycle by the existing burst walker, read at the select stage's phase index. The
select's 256-bit 4:1 payload mux *becomes* the MLAB read address.

**Why it is free.** Zero cycle change (a pure storage move — the walk, the grant
rule, FABRIC-A/B, the tap, and every pin are untouched), and every RDW window is
closed by the walk itself, by construction:

- Row `p` is written at the edge into G+1+`p` and read no earlier than cycle
  G+1+`p` (phase `p`'s earliest select) — write-edge-then-read, defined.
- The early-regrant corner (successor's row-0 write at the edge into G′+1, G′ ≥ G+N,
  vs the retiring operation's last select during G+N) can never collide: all four
  phases are always visited (no population early exit), so the retiring operation's
  last select is always row 3, never row 0.

**Expected shape of the result** (no bracket committed — the standing lesson):
delete ~1,024 record flops and the payload half of the select mux (~512 ALUT) for
+13 MLABs / +130 memory ALM; direction −400..−600 ALM at the entity. Local to
`l1_data_array.sv` plus its probe collateral.

**What elaboration owes.**
- Whether the record's 224-bit offset half rides along (a 4 × 312 MLAB, 16 blocks):
  offsets are read by the same select schedule, but the presence matrix needs the
  quarter bits ([6:5] of each offset) at grant width — either keep those 64 bits in
  flops beside the MLAB or latch presence at grant as today. Decide, don't drift.
- The wrapper contract check: same-address RDW is prohibited by `prim_ram_mlab`'s
  input contract; the JIT argument above discharges it, but the elaboration must
  restate the discharge against the wrapper's exact clause and put it in the unit
  header (rule 2's semantics class).
- Fit round: P18 standalone + P23/P27 composed refits with `mlab` equalities bumped
  (+13 at all three nodes: P18 0 → 13, P23 138 → 151, P27 151 → 164) and
  `alm_memory` scaled; M10K equalities unchanged. Note P18/P22/P23 already owe
  refits from the payload-bus round — fold, don't double-submit.
- TB: the smoke retime is trivial (no pin moves); the walk-schedule cases in
  `tb_l1_data_array` already pin the select timing and must pass verbatim.

## Candidate B — beat-serialize the gather writeback

**What.** `out_data_q` (the array's 1,024-bit result rank) exists only to assemble
32 lanes across the walk so the gather file can consume them in a single wide write —
but the gather file's `prim_ram_sdp_be` takes per-lane byte enables natively, and
FABRIC-B already produces exactly 8 finished lanes per beat. Replace the result rank
with a ~280-bit **wb beat rank** (256 data + serve mask 8 + last + tag) at the
array's boundary — the registered forward edge, the same pattern as the store side's
tap rank — and write the gather RAM per beat (row = warp, the beat's serve mask as
byte enables). Completion evaluates on the last beat using the op's full lane mask
off the mid-rank's result metadata (no mask accumulator). The 1,024-bit writeback
bus across the array → cluster → gather-file boundaries narrows to ~280 bits.

**Why it is latency-neutral** (the edges were worked at drafting; an earlier ±1–2
cycle worry was wrong): beat `g` registers into the wb beat rank at the edge into
G+4+`g`, presents its byte-enabled write during G+4+`g`, lands at the edge into
G+5+`g`. The last beat (`g` = N−1) therefore presents during G+N+3 and lands at the
edge into **G+N+4 — the same edge today's monolithic write lands** (`out_valid_q`
pulses G+N+3; the single write lands into G+N+4). Completion still evaluates during
G+N+3 → `complete_q` at the edge into G+N+4, identical. Earlier beats land sooner
but are invisible (reads gate on `complete_q`). Write-port occupancy: op k's last
write during G+N+3, op k+1's earliest first write during G+N+4 under the port's own
regrant — no overlap. The drain-replay (miss) path rides the same face unchanged.
**All four composed end-to-end latency pins (21/28/56/28) must pass verbatim; a
moved pin is a finding, not a repin.** No divergence-ledger entry, no sim
realignment (the timing model is data-free).

**The one refused shortcut, recorded so it is not rediscovered:** evaluating
completion during the last FABRIC-B cycle (G+N+2) would save one cycle but requires
FABRIC-B's cone to run combinationally across three module boundaries into the
gather RAM's write setup — exactly the cross-boundary spend the tap rank's rationale
forbids. The wb beat rank is the discipline-compliant shape; one cycle is not worth
reopening that.

**Expected shape of the result** (no bracket): array side ~−750 flops net
(1,024-flop rank → ~280-bit beat rank) plus the narrowed cross-boundary bus and its
routing; gather-file side, the byte-enable compose narrows 4× (32 lanes → 8 per
write). Direction −500..−800 ALM composed. Touches `l1_data_array` (out rank →
beat rank), the cluster wiring, and `lsu_gather_file` (per-beat fill face,
completion-at-last-beat) — plus spec §5.2.1/§5.3 writeback-face language.

**What elaboration owes.**
- The exact wb-face contract (a per-beat REGISTERED forward record with `last` in
  band, the tap-rank idiom), stated in both unit headers and the spec; sketch the
  backward wire question explicitly (none is expected — the gather RAM's write port
  is always available at the walk's cadence — but design principle 6 requires the
  sketch, not the assumption).
- The gather file's completion rework: per-beat accumulation vs
  evaluate-on-last-with-full-mask (drafting says the latter needs no accumulator —
  verify against `lsu_gather_file.sv`'s current `complete_q` shape, which was
  round-2 collateral of P26 with a zero-margin timing history; the `complete_q`
  cone's −0.144-class margin is the timing watch item for this change).
- x0-drop and claim-face interactions: the drop rule executes at the gather file on
  completion — confirm per-beat fills change nothing about the drop's
  pointer-neutrality (they should not; the drop keys on completion, which is still
  one event).
- Fit rounds: P18 (the array sheds the rank), P26 (the gather file's new write
  face — its 32 M10K equality must hold; watch the BE compose narrowing), P27
  composed. TB retime: `tb_l1_data_array` result-rank checks become beat-rank
  checks; `tb_lsu_gather_file` gains per-beat fill cases; `tb_l1_cluster` /
  `tb_lsu_cluster` end-to-end data correctness and the four pins unchanged.
- Ordering with Candidate A: independent structures (record payload vs result
  rank), combinable in one array reshape round or sequenced A-then-B; the later
  session decides against worker-queue and review-bandwidth constraints. If
  combined, the P18 `mlab` equality moves once (+13) and the register delta is the
  sum — pre-register them jointly or the harvest cannot attribute.

---

**Standing constraints that bind both candidates.** The exploration window for these
units is OPEN (`UNTESTED.md`): smoke-scope TB collateral only until settle, every
pass logged in the Test-Yield Log. The P18/P22/P23 refits owed from the payload-bus
round are still SYNTH-PENDING — any elaboration must either ride those submissions
or supersede them explicitly. All ALM directions above are estimates in the tree
whose estimate-vs-fit record is 2-for-5; only a fit prices them.
