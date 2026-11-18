# warp_scheduler

Design note for `rtl/core/warp_scheduler.sv`, the §4.3 issue stage: the arguments behind the
source header's invariants. Quoted test cases are in `rtl/tb/warp_scheduler/tb_warp_scheduler.cpp`.

## Contract

**Head face, from `instr_buffer`.** Two entries per warp. The buffer owes:

- After `hd_pop` for a warp at cycle N, its `hd1` of N is its `hd0` of N+1, absent a same-cycle
  redirect flush of that warp. One instruction is presented as `hd0` with `hd1` invalid.
- Unused source fields read x0. The RAW test reads both source pending bits unconditionally, as
  `opcol` drives both GPRF read ports (§4.4). Bit 0 of every pending word is constant zero and
  both scoreboard faces discard register 0, so an x0 field never blocks; any other value would
  false-block (§4.8.3's operand rule for illegal words).
- A `UNIT_SYSTEM` op has `has_rd = 0` (§4.7 gives it no offset); TWAIT/CPWAIT immediates are
  zero-extended into `imm[11:0]` (§2.5, §2.7.3).
- `hd*_pend_q` during cycle E is `pending(E-1) & ~clr(E-1)`. The set that landed on the E-1 to E
  edge is this module's `set_prev_*_q`, and their OR is `pending(E)`: §8 commits clear-then-set,
  so set wins, which an OR reproduces.

**Panic control, from `soc_csr`.** An inhibited cycle evaluates, decides and acts on nothing;
the logical clock and the residency deactivation still advance, matching the sim, whose early
return comes after its clock increment. The issue register holds. In the sim the held output is
discarded by the flush the controller drives in the same cycle (§4.8.1 steps 2 and 3 are one
cycle), and that flush also clears both in-flight records. A controller that asserts the inhibit
without a same-cycle `fl_flush` lets the held instruction present again; `soc_csr` drives the
inhibit through QUIESCE and PANICKED and ties `fl_flush` low. This module closes the other half
itself: a flush cycle decides and acts on nothing, so a flush without the inhibit cannot pop a
buffer entry whose record the same edge clears.

**`fl_flush`** clears the scheduling state: shadow, redirect void, both arrival planes and any held
grid grant, record validity and `wsel_q`, issue face and sidebands, fault face, diagnostics, bitmap,
countdowns, pointer, logical clock, SHLD predictor, verdict pair and pop history. It leaves
`active_q` and `ecall_ret_q` (residency; §4.8.1 step 6 is the controller's), `tmem_base_q` (reset
and launch, §6.6), the captured face (read only under a record the flush clears), the release
equalities, `set_prev_*`, `gbar_all_arrived_q` and the four in-flight counts: no producer total
(`lsu_addr_fifo`'s `meta_pushes_q`, `tensor_cmd_fe`'s `pushes_q`, `copy_engine`'s `fifo_pushes_q`,
`smem_unit`'s `completions_q`) has a flush port, so clearing one side would corrupt the difference;
restart after a panic is `rst_n`. §4.8.1 step 3's counter compensation is not applied here.

**Freeze, `wb_stall_q`** (§4.3, §4.9, `timing_discipline.md` row 16). On a frozen cycle no rank
evaluates, decides or acts: the bitmap does not shift, no countdown decrements, the logical clock
holds, neither barrier plane takes an arrival or a release, and the issue register holds its
instruction (clearing it would lose the issue). The ACT faces (`sb_set_oh` and the three
increments) are gated too, so a record's effects land exactly once however long the stall runs.
Writes that still land on a frozen cycle: the inbound shadow clears (the sim's
`BranchShadowTracker` commits ungated and the ALU resolves on frozen cycles; gating them would cost
a just-cleared warp its first post-stall issue), the `rdz_void_q` set (fetch and decode do not
stop for a writeback stall), the held grid grant, the in-flight decrements and producer-total
copies (a FIFO keeps consuming), and the idempotent TMEMBASE write. The scoreboard is not frozen
and this module never gates it (§8, row 8); its increments cannot occur on a frozen cycle.

**TMEMRD parity, `par_conflict`.** Read live in SELECT. A TMEMRD selected there presents its row
query three registered edges later (SELECT, ACT, `opcol`, the ALU's dispatch face where `tm_req`
stands), so the pair standing at cycle T must describe the accumulate read of T+3. A two-ahead
publication answers for the wrong cycle and, with the parity alternating every drain cycle,
inverts the verdict on every conflicting cycle.

**Reserved-SHLD deadline.** The reservation (slot, deferral, predictor) is complete because it is
issue-side and binding. Nothing consumes `swb_*` (`smem_unit` has no deadline-hold face), so a
reserved SHLD's result is presented when it completes. A modular clock passes through zero, so the
sim's "deadline 0 means unreserved" sentinel is replaced by a valid bit.

## Schedule

For a candidate whose ELIG cycle is N:

| Cycle | Rank | Work |
|---|---|---|
| N | ELIG | Both entries of every warp evaluated from committed state plus the depth-2 bypass, giving the verdict pair, the blocking plane `pk_d` and the class bits. All wide arithmetic lives here. |
| N+1 | SELECT | Per warp, one AND-OR of `wsel_q` against the fold of verdict pair and plane, ANDed with the live terms; `prio_lowest_oh` picks; `hd_pop` pulses. The raw one-hot, `wsel_q`, the planes `lvr_*_q` and the captured face register. |
| N+2 | ACT | `rec_*` derived from the one-hot and planes; bundle mux, scoreboard faces, bitmap reservation, countdown arming, in-flight increments, SHLD stamp. |
| N+3 | | `is_valid_q`/`is_bundle_q` stand for `opcol`. |

- `bitmap_q[i]` means a writeback is promised i cycles from now; the array shifts toward bit 0
  each run cycle, and a reservation sets bit `WB_OFF_<unit> - 3` (two ranks plus one shift).
- Countdowns arm with `SPACING_<unit> - 2` (DIVIDE: `DIV_TRAVEL_WINDOW - 2`), the bypass covering
  the two cycles to arming. The sim decrements before its gates read (armed to S at N, it refuses
  N+1..N+S-1); the RTL gate `busy > 1` is that predicate one step earlier.
- The SHLD predictor arms with `WB_OFF_SHLD - 1` and passes while `pred_cd_q <= POP_OFF_SHLD + 1`.
  `SHLD_WB_STAMP = WB_OFF_SHLD - 1` is added at ACT, when the clock reads ELIG + 2, so the deadline
  names cycle ELIG + `WB_OFF_SHLD` by the clock's value at its end ("a shared load on an empty
  path reserves its slot and stamps a deadline").
- Diagnostics: the outcome SELECT decides at N+1 lands in `diag_q` at N+2's edge.
- `active_q` falls three cycles after an ECALL's issue (ACT issue face, `opcol`'s deact face, this
  plane). `ecall_ret_q` is set at the ECALL's ACT edge; the earliest successor acts a cycle later
  and reads it, and nothing before the ECALL can.

**Equivalence.** In steady state the machine is cycle-identical to a single-cycle issue stage
with two extra output registers for every gate this stage owns, except the occupancy margin
(invariant 6). A gate a producer frees is honoured one cycle late, always conservatively: a
`pending` clear (every §8 dependency stall lengthens: the real throughput cost), TWAIT/CPWAIT
counter decrements, occupancy takes, the `dv_busy_q` fall and an empty buffer's `hd*_valid_q` rise.

## Invariants

1. **The freeze is total** (Contract). Checked: "a frozen cycle stops issue and holds the face",
   "a freeze holds barrier arrival, park and release", "counter decrements land on frozen cycles
   and release their gates", "the ECALL carve-out survives a writeback-stall freeze".
2. **Each record acts once:** `act = run && wr_valid_q && !fl_flush`, and the record holds
   through a freeze. Checked: "a frozen cycle stops issue and holds the face", "the flush clears
   the shadow and the barrier state" (no set face on a frozen or flush cycle).
3. **The winner is the live head.** A warp selected at N+1 passed its live verdict, and its live
   entry then is `hd0_entry_q` (the buffer advanced at N's edge if popped), so SELECT captures
   `hd0_entry_q` whole; `pop_prev_q` picks which verdict of the pair is live. A one-deep face
   would let a warp issue only every other cycle. Checked: "ONE warp sustains one issue per cycle
   out of its two-deep face", "the SELECT rank picks hd1's verdict after a pop and hd0's otherwise".
4. **Live terms.** A term that can go free to blocked without this stage acting is read where it
   governs: `active_q`, both arrival planes, `shadow_q`, `rdz_void_q`, and `par_conflict`, which
   the orchestrator can claim for a slice already judged free (registering it early would be a
   correctness bug). Checked: "the parity verdict is read LIVE in the selecting cycle", "fetch's
   redirect-applied clear arrives WITH the flush".
5. **Depth-2 bypass.** At ELIG cycle E, record A (ELIG E-2) is in ACT and record B (ELIG E-1) in
   SELECT. ELIG reads A from registers (warp-local terms as `wr_sel_oh_q[w] && lvr_*_q[w]`); B is
   applied in SELECT a cycle later, precomputed at E for every outcome of B's pick (`pk_d` on the
   decision recurrence; `pc_d`, `ps_d`, `pm_d` off it). Scoreboard: A's `rd` against rs1/rs2/rd;
   B conflicts only within its own warp, as hd0 against the candidate hd1 of one face, so it is
   precomputed intra-face (`sw_*`). Counters: A's increment at the final OR; B intra-face.
   Countdowns: A's arming; B through `pk_q`. Bitmap: A at OFF+2 and B at OFF+1 through the
   constant masks (at the shipped offsets only a MULTIPLY against a SHLD candidate collides).
   SHLD predictor: A overrides it; any shared op of B blocks the reservation. TMEM base parity:
   A's TMEMBASE off the captured face, B's as hd0's immediate. Shadow set, arrivals, pop and
   pointer are SELECT writes read by SELECT. Checked by the bypass-depth and in-flight-record
   cases ("a unit countdown blocks at both bypass depths", "an in-flight MULTIPLY refuses a SHLD
   one cycle behind it", "the in-flight decision is visible to the very next scan", "a TMEMRD
   behind its own warp's TMEMBASE resolves against the NEW base", and their siblings).
6. **Occupancy margin and the in-transit bound.** B's increment cannot be read at ELIG, so hd0's
   verdict demands room for the candidate plus one unseen concurrent take: within one op of a cap
   an issue may be refused, or another warp selected, where the exact gate would admit. hd1's
   verdict, used only when B popped this warp, folds in hd0's class and is exact. At ELIG hd0 needs
   `published + in_transit <= cap - 2 - a_inc`, hd1 `<= cap - 1 - a_inc - (hd0 on its path)`;
   A, B and the op act by its commit: `in_transit <= cap` (`ift_hi` reads full past it). Unchecked.
7. **`wsel_q` is one-hot:** warp columns equal `pop_prev_q`, the no-decision bit `!wr_valid_q`,
   and the warp columns equal `wr_sel_oh_q` except between a reset or flush and the next pick. So
   `|(wsel_q & el_w)` is `k ? ev_ok_q[1] && !pk_q[1][w] : ev_ok_q[0] && !(wr_valid_q ?
   pk_q[0][B] : pk_q[0][PK_NONE])`; after a flush `ev_ok_q` is clear and both are false. Unchecked.
8. **Record-B corrections need no rank qualifier.** The one-hot is written every pick cycle and is
   all-zero with no decision, so `cb_cd`, `cb_shld`, `cb_smem` are zero exactly when a validity
   qualifier would mask them; the plane's no-decision case is column `PK_NONE`. Nothing consumes
   eligibility on a frozen or flush cycle: pop, one-hot and validity are `pick_en`-gated;
   arrivals, shadow set and diagnostics are `run`-gated and flush-cleared; flush-cleared
   `ev_ok_q`/`ev_valid_q` report BUFFER_EMPTY ahead of every correction. A plane bank written on
   a flush cycle reaches a consumer only through `v_reservable` (held false by `smem_ok_a_q`) or
   `elig_w` (held false by `ev_ok_q`) until a pick refreshes it. Unchecked.
9. **Diagnostics agree with eligibility:** ISO_READY_NOT_SELECTED exactly when `elig_w` is set;
   the four intra-face terms stay separate so each reports its own gate, as the sim's
   `current_diagnostics()` does. Checked: "the diagnostics plane names each warp's own blocking
   gate", "an intra-face hold names its own gate in the diagnostics".
10. **§5.7 shared-store RAW gate.** A TMMA/TMEMLD evaluated at E acts at E+2. `ift_q[PC_SMEM]`
    at E covers every shared op that acted by E-1 (it rises at the ACT edge, falls only on a
    completion); `!a_inc[PC_SMEM]` covers A (ACT at E); `pk_q`'s §5.7 term covers B (ACT at E+1,
    possibly this warp's own staging store): every program-order predecessor. The quiescence pin
    covers what no count sees, an op `smem_unit` counted complete whose bank write is still in
    `wr_pipe_q`. Read at E for use at E+1 it is stale only conservatively: quiescent at E and busy
    at E+1 needs a store that acted by E, which the counts refused. No directed test.
11. **Barrier release.** Counts, not a subset test, so a warp deactivated while parked leaves
    both. Both equalities register a cycle ahead; the winner's arrival is at most one bit and
    disjoint from the parked set (the gate refuses a parked warp), so the release fires when a
    direct computation would. The sampled pin: a store in the served or write-pipe tail on
    release cycle E was at the FIFO head, served or in the pipe on E-1, so the sample reads busy;
    a store entering the FIFO on E issued before E, and the in-order FIFO queues every load a
    released warp issues from E+1 behind it. Cost: at most one cycle. Checked: "arrivals park
    their warps and the last one releases all", "the release waits for the scratchpad store path
    to drain", "a retired warp drops out of the release count".
12. **Grid barrier.** Besides `fl_flush`, the only clear is the sync node's grant, held across a
    freeze in `gbar_rel_pend_q`. Ready comes from committed state (the node is a register away;
    §4.9.1 leaves the release latency unspecified) and is forced low the cycle after a take, so
    back-to-back GBARRIERs with one resident warp still give the node a one-cycle low through its
    ungated flops. Ready is not flush-cleared, so for a cycle after a flush it can read the
    pre-flush plane. Checked: `tests/rtl_e2e` `multi_sm_gbar` and `multi_sm6_gbar`.
13. **ECALL carve-out** (§4.8.3 and its RTL note). Checked: "padding behind a terminating ECALL
    issues and raises no fault", "an EBREAK behind a terminating ECALL still panics".

## Why this shape

- **Three ranks.** The select recurrence holds only the pick: each warp's eligibility is one
  AND-OR of `wsel_q` against two flop bits per column (`ev_ok_q`, `pk_q`), conjoined with the
  live terms, into `prio_lowest_oh`. Wide arithmetic is a rank earlier, record collection later.
- **Pending bits ride with the entry**, removing three 32:1 muxes per face entry (forty-eight in
  the unit) from the scan's widest cone without changing behaviour.
- **State instead of per-cycle arithmetic:** in-transit running counters (only deltas of the
  producers' totals are read, so the totals may wrap), the predictor as a countdown, the release
  equality a cycle ahead. None moves a §4.7 offset.
- **Shifting bitmap:** constant taps, no head pointer or modular slot arithmetic. The divide's
  refuse test reads the top position and is structurally vacuous, but stays as the §4.7 rule.
- **Scan without rotation:** two first-set-bit encodes over `elig & rr_mask_q` and `elig`, valid
  at any NUM_WARPS. The pointer is the common `rr_ptr` instance `u_rr`; the unit keeps only
  `rr_mask_q`, committed from the pointer's next value.
- **Kept copies:** per-capture copies of the pick and of "anything eligible", pair planes reduced
  beside the one-hot, validity replicated per warp. Timing-driven; undoing any needs a fit.
- **Copy shape on the dispatch side** (§2.7.1). CPSHAPE writes `{S, R, L, mode}` from operand
  values, which first exist at dispatch (§4.4); the single-slot in-order operand collector keeps
  program order, so a CPSHAPE selected at N (dispatching at N+3) is seen by a same-warp CPASYNC
  selected at N+1 (dispatching at N+4), which an issue-stage snapshot would get wrong.
- **Flops only:** every structure is read associatively, all warps into one conjunction per cycle.
- **Parallel evaluation matches the sim's loop**, which mutates only diagnostics and books after
  the loop, so every warp in a scan reads identical state. Gate order (`WarpScheduler::evaluate()`):
  inactive, barrier, grid barrier, head-empty, branch shadow, scoreboard, TWAIT, CPWAIT, per-unit
  structural, TMEMRD row parity, §5.7 shared-store RAW (SMEM_STORE_DRAIN), which the sim tests
  inside the tensor structural gate; no op meets both it and the parity gate.
