// warp_scheduler — the §4.3 ISSUE STAGE as one module: the loose round-robin
// scan, the whole of §4.3's issue bookkeeping (the per-unit spacing
// countdowns, the binding writeback-slot bitmap, the four FIFO-occupancy
// gates, the SHLD reserved-writeback gate), the §4.3 branch shadow, the §4.9
// barrier park/release, §4.9.1's grid-barrier park and externally granted
// release, the §4.8.1 fault-registration arms, and the §2.5
// per-warp TMEM base. It produces the issue face `opcol` consumes (§4.4) and
// the set/increment faces `scoreboard` consumes (§8). Sim mirror:
// `WarpScheduler` (sim timing/warp_scheduler.cpp); the gate ORDER and the
// issue-consumed/dispatched split below are that object's, edge for edge.
//
// NO STORAGE WRAPPER IS INSTANTIATED: 0 M10K, 0 MLAB, 0 DSP by construction.
// Every structure here is flops — the per-warp bits, the shifting bitmap, the
// countdowns, the counters — because every one of them is read associatively
// (eight warps' worth of state feeding one conjunction per cycle), which is
// the shape a RAM cannot serve.
//
// ---------------------------------------------------------------------
// THE CYCLE — THREE RANKS, ELIG then SELECT then ACT (rows 6/7/16)
//
//   during N    ELIG. Every warp's eligibility is evaluated for BOTH of its
//               head-face entries, from COMMITTED state plus the in-flight
//               bypass, producing a VERDICT PAIR per warp. All the wide
//               arithmetic lives here: the four occupancy sums and their cap
//               compares, the counter threshold compares, the bitmap refuse
//               tests. The §8 RAW/WAW read is NOT among them — see below.
//               Beside the pair, a BLOCKING PLANE with a column per pick
//               outcome: "if the pick names x, entry e is blocked next
//               cycle by that decision".
//   at N's edge the verdict pairs and the blocking plane land, with the
//               per-entry class bits and narrow record fields the later
//               ranks need.
//   during N+1  SELECT. Each warp's eligibility is ONE AND-OR — the
//               registered decision, one-hot over the pick's outcomes
//               (`wsel_q`), against the fold of that warp's verdict pair and
//               plane row (three flop bits per column) — conjoined with the
//               four LIVE terms, resolved by `prio_lowest_oh` in warp
//               order. The buffer pop pulses here. NOTHING BUT THE PICK
//               ITSELF SITS PAST THAT REDUCTION: what registers at this edge
//               is the RAW winner one-hot and its column-vector twin, the
//               per-warp live-verdict PLANES (whose inputs never pass through
//               this cycle's pick) and the captured head face — the winner's
//               narrow record is NOT collected here.
//   at N+1's edge the one-hot, the column vector, the planes and the captured
//               face land.
//   during N+2  ACT. The record's facts are DERIVED at this rank's head —
//               one AND-OR of the registered one-hot against the registered
//               planes — and drive the bundle mux, the scoreboard
//               set/increment faces, the bitmap reservation, the countdown
//               arming, the issued totals and the SHLD deadline stamp.
//   at N+2's edge the ACT-rank state lands, including the issue face.
//   during N+3  the issue face stands: `is_valid_q` + `is_bundle_q`, which
//               `opcol` reads (opcol.sv:36-40) and holds frozen through a
//               stall.
//
// THE §8 PENDING READ RIDES WITH THE ENTRY. This stage does NOT index the
// scoreboard's pending plane. The instruction buffer keeps three bits beside
// every entry it holds — the §8 PENDING bit of that entry's `rs1`, `rs2` and
// `rd` — maintained incrementally from the scoreboard's single set port and
// single clear port, and presents them on `hd*_pend_q` beside the entry
// itself (`instr_buffer`'s header carries the contract and its induction).
// What arrives is `pending(E-1) & ~clr(E-1)`; the set that landed on that same
// edge is held HERE, per warp, in `set_prev_*_q`, and the OR of the two is
// `pending(E)` exactly — §8's clear-then-set order is set-wins, which is what
// an OR reproduces. The retiming is behaviour-free and buys the scan its
// widest read back: three 32:1 muxes per face entry, forty-eight in the unit,
// on the cone that is this stage's critical path.
//
// THE HEAD FACE IS TWO ENTRIES DEEP, AND THAT IS WHAT MAKES THIS LEGAL.
// A rank boundary between reading an entry and selecting it means eligibility
// computed at N describes an entry a selection at N+1 pops. With a ONE-deep
// face the next cycle would have to skip that warp and ONE WARP COULD ISSUE
// ONLY EVERY OTHER CYCLE — a throughput divergence, and the reason a
// register-eligibility-before-select variant was refused at round 3. With two
// entries the ELIG rank evaluates both, and the SELECT rank picks whichever
// the pop left live. Sustained one-issue-per-cycle from a single warp is
// recovered exactly; `hd_pop` advances the pair by one, so the producer
// presents cycle N's `hd1` as cycle N+1's `hd0`.
//
// THE WINNER IS ALWAYS THE LIVE HEAD, which is what keeps the ACT rank's
// capture unchanged: a warp selected at N+1 is selected because its live
// verdict passed, and the live entry at N+1 IS `hd0_entry_q` at N+1 (the
// buffer advanced at N's edge if it was popped). The SELECT rank therefore
// captures `hd0_entry_q` wholesale, exactly as the two-rank stage captured its
// single face, and the ACT rank muxes that capture by the registered one-hot.
//
// ---------------------------------------------------------------------
// THE EQUIVALENCE, STATED HONESTLY (read this before trusting a cycle count)
//
// In STEADY STATE the three-rank machine is cycle-identical to a single-cycle
// issue stage with TWO extra output registers: it selects the same warp on the
// same cycle, and every consequence lands two cycles later. That is exact for
// every gate this stage OWNS except the occupancy margin stated below,
// because the depth-2 bypass covers both in-flight records.
//
// It is NOT exact for gates a PRODUCER frees, and the reason is structural
// rather than a defect of this implementation: eligibility is registered one
// cycle before it is used, so a gate that a producer releases during that
// cycle is honored one cycle late. Every such term is enumerated here, and
// every one is in the CONSERVATIVE direction — the stage refuses an issue it
// could have made, and never makes one it should have refused:
//
//   `pending_q` clear (`cmt_*`)   a RAW/WAW dependent re-issues ONE CYCLE
//                                 LATER than the un-split stage. This is the
//                                 one with real throughput consequence: it
//                                 lengthens every §8 dependency stall by a
//                                 cycle.
//   outstanding-counter decrements TWAIT / CPWAIT release one cycle late.
//   occupancy takes                a full FIFO reopens one cycle late.
//   `dv_busy_q` fall               the divide re-issues one cycle late.
//   `hd*_valid_q` rise             a buffer going empty -> non-empty makes its
//                                 first instruction selectable one cycle
//                                 later.
//
// AND THE STAGE CARRIES ONE DELIBERATE CONSERVATIVE MARGIN OF ITS OWN, on
// the four FIFO-occupancy gates. Their verdicts are resolved a rank early,
// and the decision made CONCURRENTLY with that evaluation is invisible to it
// by definition — no rank can read a winner that has not been picked, and
// reconciling it at the select was a measured serial prefix of the pick. The
// gate therefore demands room for the candidate PLUS ONE unseen concurrent
// take: within one op of a cap, an issue may be REFUSED — or a different
// warp selected — on a cycle the exact gate would admit. The one exception
// is exact: when the concurrent winner is this same warp, the intra-face
// precompute knows both instructions' path classes and the hd1 verdict
// carries the exact answer. The margin only ever delays; nothing issues
// earlier than the exact machine, nothing issues that it would refuse, and
// every other gate (scoreboard, countdowns, bitmap, counters, SHLD path)
// stays exact through the registered-class guards.
//
// `par_conflict` is the ONE producer term that moves in BOTH directions — the
// orchestrator's published drain parity can claim a slice this stage already
// judged free — so registering it early would be a correctness bug,
// not a latency one. It is therefore evaluated LIVE in the SELECT rank, on a
// parity bit the ELIG rank precomputed. `active_q`, the two arrival planes
// and `shadow_q` are live in the SELECT rank too: each is one bit per warp,
// each can go free -> blocked (an ECALL deactivation, an arrival, a shadow
// set), and each is cheap enough to read at the point of use.
//
// ---------------------------------------------------------------------
// THE DEPTH-2 BYPASS (correctness-critical; the whole list)
//
// A candidate evaluated at ELIG cycle E is selected at E+1, acts at E+2 and
// commits at E+2's edge. So when it is evaluated, TWO records are in flight
// and neither is in committed state:
//
//   RECORD A, whose ELIG was E-2. During cycle E it is the record the ACT
//             rank is acting on: its REGISTERED form is the raw one-hot
//             `wr_sel_oh_q` plus the per-warp live planes `lvr_*_q`, and its
//             facts (`rec_*`) are one AND-OR of the two — derived once,
//             beside the ACT rank that consumes them, and read by the ELIG
//             rank the same cycle. Warp-LOCAL terms need no AND-OR at all:
//             "A targets warp w" is `wr_sel_oh_q[w]`, and under that bit A's
//             own fact IS `lvr_*_q[w]`, a plain flop read. Every term below
//             marked (A) is an ELIG-rank bypass.
//   RECORD B, whose ELIG was E-1. During cycle E it is still COMBINATIONAL in
//             the SELECT rank, so the ELIG rank cannot read it without
//             chaining the two cones together. It is corrected one cycle
//             later instead: during cycle E+1 the same `rec_*` facts describe
//             record B, and the SELECT rank applies its correction there.
//             Every term below marked (B) is a SELECT-rank correction.
//             THE CORRECTIONS THAT SIT ON THE DECISION RECURRENCE DO NOT WAIT
//             FOR B'S IDENTITY TO BE KNOWN: they are evaluated at E against
//             EVERY OUTCOME B's pick can have, one column apiece, and
//             registered beside the committed verdict pair. E+1 then spends
//             one AND-OR folding the two under the column B turned out to be
//             — no broadcast winner ANDed against a candidate's class, and no
//             pair select, at the head of the loop.
//
// Both ranks read the SAME derived facts, one cycle apart. Term by term:
//
//   SCOREBOARD RAW/WAW  (A) the ELIG conjunction ORs in "A targets this warp
//                       and its `rd` matches this candidate's rs1, rs2 or (for
//                       a writer) rd", off the same per-warp plane bits the
//                       ACT rank's derived set-arm fires the set with.
//                       (B) B can only conflict with a candidate of its OWN
//                       warp, and when B pops warp w the candidate is w's
//                       hd1 while B itself is w's hd0 — BOTH ENTRIES OF THE
//                       SAME FACE AT THE SAME ELIG CYCLE. The comparison is
//                       therefore precomputed intra-face at ELIG
//                       (`sw_blk_q`) and applied at SELECT under `pop_prev_q`,
//                       which costs one AND rather than a register compare.
//   TWAIT / CPWAIT /    (A) the threshold compare adds A's increment when A
//   LSU BUDGET          names this warp. (B) same intra-face precompute — the
//                       hd1 threshold is evaluated against the counter plus
//                       hd0's own increment.
//   UNIT COUNTDOWNS     (A) the gate ORs "A targets this unit". (B) the SELECT
//                       rank ORs the candidate's registered unit one-hot
//                       against B's arming bits. The arming value absorbs the
//                       rest: each countdown is armed with its spacing MINUS
//                       TWO, because the two cycles the bypass covers are two
//                       of the spacing's.
//   OCCUPANCY (x4)      COMMITTED ADDERS, SELECT LATE — and a MARGIN for B.
//                       Every adder reads committed state only; each path's
//                       cap compare is evaluated at three thresholds and A's
//                       increment — read PER ENTRY off the per-warp plane,
//                       never the collected record — picks between them
//                       AFTER the compares, so no record bit feeds a carry
//                       chain.
//                       B's increment cannot be read at all (it is decided
//                       beside the SELECT that consumes the verdict), so
//                       hd0's verdict demands one op of HEADROOM in its
//                       place — the module-header margin — while hd1's,
//                       consumed only when B popped this warp, folds hd0's
//                       own path class in and is EXACT. Per-entry verdicts
//                       register; the SELECT rank reads ONE FLOP.
//   BITMAP              A candidate at §4.7 offset OFF collides with an
//                       in-flight record at offset OFF+2 (A, one ELIG cycle
//                       further along) or OFF+1 (B). Both tests are one
//                       AND-OR of the record's registered class one-hot
//                       against a CONSTANT class-pair mask generated from
//                       the offset table at elaboration (P1M_*/P2M_*) — no
//                       record-offset decode and no comparator anywhere.
//                       Written generically so a geometry change cannot
//                       silently drop a pair; at the shipped offset set
//                       {8, 14, 15, 28, 279} the only colliding pair is an
//                       in-flight MULTIPLY (15) against a candidate SHLD (14)
//                       at +1, and no pair differs by two at all.
//   SHLD PREDICTOR      (A) the committed predictor is overridden from A's
//                       derived facts. (B) B's effect collapses to a single
//                       term: any shared op B issues makes the path non-empty
//                       AND invalidates the prediction, so `smem_path_ok` is
//                       forced false by one mux on the derived SMEM bit.
//   TMEM BASE (parity)  (A) a TMEMBASE that A consumed lands in `tmem_base_q`
//                       one cycle after A's pick (the write is an ACT-cycle
//                       effect like every other record effect), so hd0's
//                       parity bit reads a per-warp 2:1 off the same enable
//                       that drives the write — the captured face holds A's
//                       immediate. (B) a TMEMBASE that B consumes is likewise
//                       unseen when hd1's row parity is formed, so the hd1
//                       parity bit is precomputed against hd0's own immediate
//                       whenever hd0 is a TMEMBASE, falling back to the
//                       A-corrected bit otherwise.
//
// Branch shadow, both barrier arrivals, the pop and the round-robin pointer
// are all SELECT-rank writes read by the SELECT rank itself, so they need no
// bypass term at all.
//
// ---------------------------------------------------------------------
// WHAT IS PRECOMPUTED, AND WHY IT COSTS NO CYCLE
//
// Three things the scan would otherwise compute from scratch every cycle are
// carried as state instead. None of them delays a decision: each is a function
// of committed state that this stage can maintain incrementally, so the §4.7
// offsets are untouched by all three.
//
//   THE OCCUPANCY IN-TRANSIT TERMS are running counters, not differences of
//   two free-running totals. Each rises when this stage issues to that path
//   and falls when the producer takes one, the take detected as a CHANGE in
//   the producer's own total (each admits at most one per cycle, so the delta
//   is 0 or 1 and an inequality is the whole detector). Exact, and immune to
//   the totals' wrap because only deltas are ever read.
//
//   THE SHLD PREDICTOR is a countdown, not an absolute deadline. §4.3's
//   predicate `lc_now + POP_OFF >= pred_free` becomes a compare against a
//   constant on a counter no wider than the reserved distance, with no wide
//   modular arithmetic anywhere near the scan. The absolute deadline survives
//   only where it is genuinely needed: the ACT rank's `swb_deadline_q` stamp.
//
//   THE §4.9 RELEASE EQUALITY is computed one cycle ahead, in both
//   polarities. The only next-state term a register cannot supply is the
//   winner's own possible arrival — at most one bit, provably DISJOINT from
//   the parked set (an arriving warp cannot already be parked, or the
//   barrier gate would have refused it) — so both popcount equalities are
//   closed early off committed-plane terms and that one late bit picks
//   between them. Only §5.7's quiescence pin stays live, ANDed at the point
//   of use. The release fires on exactly the cycle it always did.
//
// ---------------------------------------------------------------------
// THE SHIFTING BITMAP (§4.3's binding writeback schedule)
//
// `bitmap_q[i]` means "a writeback is already promised i cycles from now",
// and the whole array shifts one place toward bit 0 on every non-frozen
// cycle — which retires bit 0 exactly as its cycle arrives. Every position
// this module touches is therefore a COMPILE-TIME CONSTANT: the refuse test
// for a unit is the single bit at its own §4.7 offset, and the reservation is
// a bit-set at `offset - 3` (the ACT rank writes the next-state array, which
// stands one shift and two ranks past the evaluation). No head pointer, no
// modular slot arithmetic, no wide indexed read — the structure is a shift
// register with five constant taps.
//
// The divide's own refuse test reads the top bit and is therefore
// STRUCTURALLY VACUOUS: nothing reserves further out than the divide itself,
// so no bit can already stand at the furthest position. The test is written
// out anyway because it is the §4.7 rule, and it costs one constant.
//
// FREEZE (§4.3's writeback-stall bullet, §4.9's last bullet, row 16).
// `wb_stall_q` — the arbiter's REGISTERED stall, high on the frozen cycle
// itself — is the single freeze and it is TOTAL: on a frozen cycle nothing
// in this module mutates — no rank evaluates, decides or acts, the bitmap does
// not shift, no countdown decrements, no logical-cycle increment, no barrier
// arrival or release on either plane, no side-state write — and the issue
// register HOLDS the
// instruction already presented (clearing it would lose the issue, which is
// exactly why the stall is global). The ACT rank's combinational faces
// (`sb_set_oh`, the three increments) are gated by the same freeze, so the
// winner record's effects land EXACTLY ONCE however long the stall runs.
//
// THE SCOREBOARD IS NOT FROZEN and this module never gates it: it is a
// separate block whose commit is un-gated by design (§8, row 8), and the only
// faces this module drives into it are increments, which by construction
// cannot occur on a frozen cycle because issue is what the freeze holds.
//
// The TWO EXCEPTIONS to the freeze, both inbound clears of the branch shadow,
// are the sim's: `bs_clear` (the ALU's correct-resolve) and `rdz_clear`
// (fetch's redirect-applied) land on the cycle they are asserted, stalled or
// not, because the sim's `BranchShadowTracker` commits un-gated
// (timing_model.cpp's ungated `branch_tracker_.commit()`) and the ALU's
// resolve block runs on frozen cycles. Gating them here would cost a
// just-cleared warp its first post-stall issue slot. Shadow SETS are frozen
// with everything else — they happen at selection.
//
// PANIC INHIBIT (§4.8.1 step 2, row 23). `panic_issue_inhibit` is a
// COMBINATIONAL backward top-of-cycle input. An inhibited cycle evaluates
// nothing, decides nothing and acts on nothing, and mutates nothing EXCEPT the
// logical-cycle counter — the sim's ordering, whose early return sits after
// that increment. The issue register is HELD (not cleared), again mirroring
// the sim, whose held output is discarded by the flush the controller drives
// at the same commit (§4.8.1 steps 2 and 3 are one cycle); the flush also
// clears both in-flight records, so a decision taken in the boundary window
// never acts. CONTRACT: a controller that asserted the inhibit WITHOUT the
// same-cycle `fl_flush` would let the held instruction present once more. The
// other half of that contract this module closes itself: a FLUSH cycle decides
// nothing and acts on nothing, so a flush arriving without the inhibit cannot
// pop a buffer entry whose record the same edge clears — which would lose the
// instruction rather than discard it. The panic controller is out of scope
// (D5-deferred to the host-interface campaign), so this is a TB-legality
// obligation today.
//
// FLUSH (§4.8.1 step 3, the D5 subset). `fl_flush` clears the SCHEDULING
// state: shadow, both barrier arrival planes (and any held grid-release
// grant), the issue face and its sidebands, the
// fault face, the diagnostics, the bitmap, the countdowns, the round-robin
// pointer, the logical clock, the SHLD predictor, the registered verdict
// pairs and the pop history. It deliberately does NOT clear:
//   - `active_q` — warp residency is not scheduling state; §4.8.1 step 6
//     marks warps inactive after the DRAIN, and that is the controller's.
//   - `tmem_base_q` — architectural per-warp state cleared by `rst_n` and
//     by the launch face (§6.6), not by a pipeline flush.
//   - the captured head face, which is refreshed every cycle and read only
//     under a valid winner record (the flush clears the record).
//   - THE FOUR IN-FLIGHT COUNTS. The sim's flush is a full reset and clears
//     the totals they replace in lockstep with `LdStUnit::reset()`'s push
//     counter. No RTL producer has a flush port: `lsu_cluster`'s
//     `st_fifo_pushes_q`, `tensor_cmd_fe`'s `pushes_q`, `copy_engine`'s
//     `fifo_pushes_q` and `smem_unit`'s `completions_q` are free-running.
//     Clearing our half alone would corrupt every modular difference
//     permanently, so both sides are left alone and post-panic restart is
//     `rst_n`; drain semantics belong to the host-interface campaign (D5).
//     The travel-window counter compensation for ops caught in the
//     issue->accept window is likewise out of scope (D5).
//
// ---------------------------------------------------------------------
// THE SCAN (the sim's gate order, WarpScheduler::evaluate())
//
//   inactive -> barrier-parked -> grid-barrier-parked -> head-empty ->
//   branch shadow -> scoreboard
//   RAW/WAW -> TWAIT hold -> CPWAIT hold -> the per-unit structural gate ->
//   TMEMRD row-parity -> the §5.7 shared-store RAW gate
//
// The last of those sits last on both machines (the sim reports it as
// SMEM_STORE_DRAIN, past every other gate), so no other refusal changes its
// reported outcome. See `tsmem_ok_a_d` for the gate and its soundness
// argument.
//
// and the first eligible warp in round-robin order wins. All eight warps'
// conjunctions are evaluated in PARALLEL here where the sim walks them in a
// loop; the two are exactly equivalent because the sim's loop mutates nothing
// but its diagnostics — every bookkeeping write happens AFTER the loop, so
// every warp in one scan reads identical state. The order survives the rank
// split: the live terms sit at the positions their gates occupy, and the
// registered verdict carries the rest in the same priority.
//
// The round-robin pointer advances by one on every non-frozen cycle
// unconditionally — idle cycles, issue-consumed cycles and dispatched cycles
// alike (§4.3: "the RR pointer always advances").
//
// COUNTDOWN READS ARE POST-DECREMENT. The sim decrements every countdown at
// the top of evaluate() and the gates read the decremented value, so a
// countdown armed to S at cycle N refuses issue on N+1..N+S-1 and passes on
// N+S. Here the register is not pre-decremented, so the gate is written
// `busy_q > 1` — the identical predicate one step earlier — and the register
// takes its decrement in the same edge that would have applied it.
//
// ---------------------------------------------------------------------
// ISSUE-CONSUMED vs DISPATCHED (§2.5, §2.7.3, §4.8.1, §4.9)
//
// An ISSUE-CONSUMED instruction occupies the cycle's single issue slot, pops
// its buffer, and produces NO dispatch output, no bitmap reservation, no
// countdown arming and no operand collection: BARRIER (parks the warp on the
// §4.9 plane), GBARRIER (parks it on §4.9.1's independent grid plane),
// TWAIT and CPWAIT (once past their counter holds), TMEMBASE (latches the
// per-warp base from imm12) and the two fault arms EBREAK / INVALID. `ECALL`
// is NOT issue-consumed — it dispatches as a SYSTEM op and its warp
// deactivation returns on the `deact_*` face (§6.5). `CPSHAPE` is not
// issue-consumed either: it dispatches to the ALU as a no-rd op, and its
// architectural effect lands on the dispatch side (§2.7.1) — see below.
//
// ---------------------------------------------------------------------
// TWO PRODUCER EVENTS VOID A DECISION THE RANKS WOULD OTHERWISE HONOR
//
// The rank split registers verdicts a cycle (or two) before they are consumed,
// so an event OUTSIDE the warp that invalidates a verdict has to be carried
// forward as its own bit rather than read as a live gate term. There are
// exactly two, and they are siblings:
//
//   `rdz_void_q`   §4.2's REDIRECT emptied the warp's whole instruction
//                  buffer after the ELIG rank read its head face. The stale
//                  verdict is voided so the pair does not open on entries that
//                  no longer exist.
//   `ecall_ret_q`  §6.5's ECALL retired the warp architecturally at ITS OWN
//                  ISSUE, while `active_q` — the residency plane, which §6.5
//                  writes at the ECALL's DISPATCH — stands for three more
//                  cycles. §4.8.3's carve-out is stated against the earlier
//                  event, so the fetch-ahead padding that issues in the gap
//                  registers no illegal-instruction panic.
//
// Neither approximates the live term it stands in for: each names one exact
// producer event, and each retires against exactly the thing that makes the
// live state agree again (the flushed face's re-evaluation; the launch that
// makes a warp live once more). Both declarations carry the full argument.
//
// ---------------------------------------------------------------------
// THE COPY SHAPE IS NOT ISSUE-STAGE STATE (§2.7.1)
//
// `CPSHAPE` writes `{S, R, L, mode}` from two GPR operand VALUES and
// `CPASYNC` snapshots them, so both effects live on the DISPATCH side, where
// operand values first exist (§4.4) — the per-warp shape file sits beside the
// copy dispatch path, written at a CPSHAPE's dispatch and read at a
// CPASYNC's. The single-slot IN-ORDER operand collector is what makes that
// exact: it preserves program order, so a same-warp CPSHAPE selected at N
// (dispatching at N+3) is seen by a CPASYNC selected at N+1 (dispatching at
// N+4), which is §2.7.1's program-order requirement and precisely the case an
// issue-stage snapshot would get wrong.
//
// What stays here is the part that IS issue-stage state: the
// outstanding-copy increment (`cinc_*`, §8) and the copy-FIFO occupancy gate
// (§4.3).
//
// ---------------------------------------------------------------------
// THE PROVISIONAL PRODUCERS THIS MODULE STANDS ALONE WITHOUT
//
// The panic controller (D5) does not exist. Fetch/decode (the instruction
// buffers, D4 as revised for the two-deep face) and the reconvergence unit
// (`reconv_stack` — the active masks, D3; also the consumer of this module's
// `ar_*` arm face and the producer of `rc_hold`/`rc_clear`) DO exist but are
// not composed with this module yet, so for all three the faces are real ports
// here, driven by the TB, and each is tagged PROVISIONAL in the port list. Four contracts the future decode side
// inherits, all relied on by the gates below and none checkable here:
//   - THE FACE IS TWO DEEP AND ADVANCES BY ONE PER POP. `hd1_*` of cycle N
//     must be `hd0_*` of cycle N+1 whenever `hd_pop` pulses at N. A buffer
//     holding one instruction presents it as hd0 with hd1 invalid.
//   - UNUSED SOURCE FIELDS READ x0. The scoreboard RAW test reads the `rs1`
//     and `rs2` pending bits unconditionally, exactly as `opcol` drives both
//     GPRF read ports unconditionally (§4.4). Bit 0 of every warp's pending
//     word is a constant zero and both scoreboard faces discard a register-0
//     name, so an unused field set to x0 tracks zero forever and reads
//     harmlessly — one set to anything else would false-block.
//   - A SYSTEM-UNIT OP CARRIES has_rd = 0. Nothing here reserves a bitmap
//     slot for UNIT_SYSTEM; §4.7 gives it no offset because it writes no
//     register.
//   - TWAIT/CPWAIT IMMEDIATES ARE ZERO-EXTENDED into `imm[11:0]` (§2.5,
//     §2.7.3: the threshold is unsigned).
module warp_scheduler #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,

    // Per-warp LSU budget: the gather file's per-warp entry count (§5.2.1,
    // `SimConfig::gather_entries`). 0 disables the gate (the sim's unit-test
    // default).
    parameter int unsigned GATHER_ENTRIES = 4,

    // The four occupancy caps the §4.3 gates refuse at. Each mirrors its
    // producer's own depth parameter and MUST track it at composition:
    // `lsu_cluster.FIFO_ENTRIES`, `smem_pkg::FIFO_DEPTH`,
    // `tensor_pkg::TENSOR_FIFO_DEPTH`, `copy_engine.FIFO_DEPTH`. They are
    // parameters rather than package references so this module elaborates
    // against `dispatch_pkg` + `issue_pkg` alone (its file list is those two,
    // `common/prio_lowest_oh` and this file); a mismatch shows up as a
    // port-width warning at the instantiation, and the copy engine's own
    // `cp_full_q` is additionally ORed into its gate as producer-authoritative
    // belt and braces.
    parameter int unsigned LDST_FIFO_ENTRIES = 4,
    parameter int unsigned SMEM_FIFO_DEPTH   = 4,
    parameter int unsigned TENSOR_FIFO_DEPTH = 128,
    parameter int unsigned COPY_FIFO_DEPTH   = 16,

    // Width of the logical (non-frozen) cycle counter — the §4.3/§4.7 clock
    // every reserved-SHLD deadline is stamped in. The counter is MODULAR: the
    // sim's 64-bit free-running value has no RTL analog, and every comparison
    // it feeds is a bounded difference (the reservation distance is 14 and
    // the predictor's lookahead 9), so any width comfortably above those is
    // exact under a signed-difference test. 16 leaves ~32,000 logical cycles
    // of margin on a bound of tens.
    parameter int unsigned LC_W = 16
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // ---- per-warp instruction-buffer head face in (REGISTERED forward) ----
    // PROVISIONAL: the buffers belong to fetch/decode (D4 as revised) and do
    // not exist; the TB stands in for decode. TWO entries per warp — `hd0` is
    // the head, `hd1` the one behind it, and the ELIG rank evaluates both so
    // the SELECT rank can pick whichever the pop left live. Each face is
    // carried FLAT and unpacked internally (a packed array OF a packed struct
    // is outside the frontend-intersection subset; a flat vector sliced into
    // an `ib_entry_t` is not).
    input  logic [NUM_WARPS-1:0]                   hd0_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    input  logic [NUM_WARPS-1:0]                   hd1_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,
    // The §8 PENDING bits of each entry's three register fields, maintained
    // by the buffer beside the entry itself (`instr_buffer`'s header carries
    // the contract and its induction) and flattened warp-major on the same
    // footing as the entry vectors. What stands here during cycle E is
    // `pending(E-1) & ~clr(E-1)`; the set that landed at that same edge is
    // supplied by this module's own `set_prev_*_q` bank, so the OR of the two
    // IS `pending(E)` — the plane read this face replaces.
    input  logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0] hd0_pend_q,
    input  logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0] hd1_pend_q,

    // Per-warp ACTIVE MASK in (REGISTERED forward). Its producer is
    // `reconv_stack` (§2.6), which owns the mask, the armed rpc and the
    // parked-group stack; PROVISIONAL here only in the sense that the two are
    // not composed yet, so the mask arrives TB-supplied at this boundary. It
    // is warp divergence state, not per-instruction state, so one mask serves
    // both face entries. Read for exactly two things: the issued bundle's
    // `active_mask`, and §8's fully-inactive-global-load pending suppression.
    input  logic [NUM_WARPS-1:0][dispatch_pkg::LANES-1:0] mask_q,

    // Buffer pop out (COMBINATIONAL backward): a one-cycle pulse on the
    // selected warp, issue-consumed arms included, advancing that warp's pair
    // by one. Nothing pops on a frozen or inhibited cycle.
    output logic [NUM_WARPS-1:0]                   hd_pop,

    // ---- warp residency in (REGISTERED forward) ---------------------------
    // ECALL's whole-warp retirement (§6.5: "marked inactive at dispatch").
    // PROVISIONAL: `opcol` has no such face yet; it is added at composition.
    // Honored through a panic inhibit — its producer is not inhibited — and
    // frozen by `wb_stall_q`, which freezes that producer too.
    input  logic                                   deact_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           deact_warp_q,

    // ---- branch-shadow clears in (COMBINATIONAL backward) -----------------
    // `bs_clear` is `alu_unit`'s correct-resolve pulse (§4.2/§4.3, row 5) —
    // a real pin at composition. `rdz_clear` is fetch's redirect-applied
    // clear — `fetch_unit` pulses it combinationally off the resolve, so the
    // VISIBLE clear lands one edge after the mispredict and the scheduler
    // keeps seeing the shadow through the redirect cycle (§4.3). It also sets
    // `rdz_void_q`, voiding the ELIG verdict the same flush invalidated. Both
    // clears are exempt from the freeze (see the header).
    input  logic [NUM_WARPS-1:0]                   bs_clear,
    input  logic [NUM_WARPS-1:0]                   rdz_clear,

    // `rc_hold` is `reconv_stack`'s VETO on those clears (§2.6): the warp's
    // JOIN has not finished draining its parked-group stack, so its shadow
    // must stand however the ALU resolved. It exists because `alu_unit`'s
    // drain counter falls back to a one-cycle resolve when a second
    // multi-merge collides with one in flight — harmless in the timing model,
    // which has no stack to pop, and an architectural hole here. Qualifying
    // the CLEAR costs no term in the §4.3 eligibility scan.
    input  logic [NUM_WARPS-1:0]                   rc_hold,
    // `rc_clear` is the matching LATE clear: the cycle that warp's drain
    // actually finishes. Without it, a vetoed clear on `alu_unit`'s drain-busy
    // fallback would be the only clear that warp ever got, and the veto would
    // hang it (`reconv_stack`'s port comment carries the argument).
    input  logic [NUM_WARPS-1:0]                   rc_clear,

    // ---- reconvergence arm face out (§2.6) --------------------------------
    // One pulse per ISSUED instruction, off the ACT rank — which is the only
    // complete, program-ordered view of the instruction stream, because the
    // issue-consumed ops (BARRIER, TMEMBASE) never reach the dispatch face and
    // they clear the arm too. `ar_setrpc` arms `reconv_stack` with the
    // reconvergence address; anything else clears it, EXCEPT `ar_hold` — a
    // conditional branch, which consumes the arm three cycles later at its own
    // EX3 resolve and must not lose it at issue.
    //
    // The address travels as its two ADDENDS rather than as a sum: both are
    // already flopped into the bundle register on this rank, so exporting them
    // costs fan-out, while `pc + imm` would put a 32-bit adder on a stage this
    // campaign has no slack to spend. `reconv_stack` adds it into its own arm
    // register, a full cycle away.
    output logic                                   ar_valid,
    output logic [issue_pkg::WARP_W-1:0]           ar_warp,
    output logic                                   ar_setrpc,
    output logic                                   ar_hold,
    output logic [31:0]                            ar_pc,
    output logic [31:0]                            ar_imm,

    // ---- launch face in (§6.2) --------------------------------------------
    // The host launch pulse: loads the residency plane with the launched warp
    // set, so a configured warp count below NUM_WARPS leaves the rest inactive
    // and out of the §4.9 barrier-release count (§6.5), and clears every
    // warp's TMEM base (§6.6). Asserted only from machine-idle — the §6.2
    // sequencing contract — so it never races a deactivation, an in-flight
    // barrier or a TMEMBASE. The all-active reset value remains as the
    // stand-in for standalone harnesses that never pulse this face.
    input  logic                                   lch_valid,
    input  logic [NUM_WARPS-1:0]                   lch_warps,

    // ---- §4.9.1 grid-barrier plane: ready out, release in -----------------
    // The SECOND arrived plane's two external faces. `gbar_all_arrived_q` is
    // this SM's half of the §4.9.1 ready condition — every RESIDENT warp
    // parked on the grid plane — as a REGISTERED forward output; the drain
    // half is `sm_top`'s, which ANDs it with the §6.5 predicates. `gbar_release`
    // is the sync node's REGISTERED forward grant, which clears the whole plane
    // in one atomic step.
    //
    // WHY THE READY IS COMPUTED FROM COMMITTED STATE AND NOT FROM §4.9's
    // ONE-CYCLE-AHEAD PAIR. The barrier's `eq_arr_q`/`eq_noarr_q` precompute
    // exists because ITS release is consumed in the same cycle it is computed,
    // so the equality cannot sit behind the pick's tail. This one is exported
    // through a register to a node a cycle away and the release latency is an
    // unspecified small constant (§4.9.1), so the equality is taken off the
    // COMMITTED plane and the COMMITTED residency — two popcounts hanging on
    // flops, touching neither the pick cone nor the release recurrence.
    //
    // THE ONE FORCED LOW. A release consumed at edge E drives this output low
    // for cycle E+1 unconditionally, whatever the plane refills to. Without
    // it a warp whose next instruction is another `GBARRIER` (the back-to-back
    // grid sync, reachable with a single resident warp) would re-arm the plane
    // at the very edge the release cleared it, ready would never fall, and the
    // sync node — which re-arms on seeing ready drop — would never fire again.
    // The forced low is one cycle wide and every rank between here and the
    // node is an ungated flop, so the node sees a low of exactly the same
    // width.
    output logic                                   gbar_all_arrived_q,
    input  logic                                   gbar_release,

    // ---- panic control in -------------------------------------------------
    // `panic_issue_inhibit` COMBINATIONAL backward, top-of-cycle (row 23);
    // `fl_flush` REGISTERED forward, the §4.8.1 step-3 cascade pulse. Both
    // PROVISIONAL: the panic controller is D5-deferred.
    input  logic                                   panic_issue_inhibit,
    input  logic                                   fl_flush,

    // ---- unit occupancy in (all REGISTERED committed state, §4.3) ---------
    // The scheduler POLLS NOTHING it could predict; these are the exceptions
    // §4.3/§4.5 name. `dv_busy_q` is `divide_unit`'s full-occupancy busy
    // (row 4) — the divide's occupancy is data-dependent, so its gate is
    // `busy_q OR the travel-window countdown`.
    input  logic                                   dv_busy_q,

    // `tensor_cmd_fe`: committed FIFO depth + its free-running WRAPPING push
    // total (the in-transit population is a running count maintained against
    // that total — §4.3, and the same construction for all four gates).
    input  logic [$clog2(TENSOR_FIFO_DEPTH+1)-1:0] ten_size_q,
    input  logic [$clog2(TENSOR_FIFO_DEPTH+1):0]   ten_pushes_q,

    // `copy_engine`: the same pair, plus the producer's own full flag.
    input  logic [$clog2(COPY_FIFO_DEPTH+1)-1:0]   cp_size_q,
    input  logic [$clog2(COPY_FIFO_DEPTH+1):0]     cp_pushes_q,
    input  logic                                   cp_full_q,

    // `lsu_cluster`: the GLOBAL addr-gen FIFO's entry occupancy and its
    // entry-grain wrapping push total.
    input  logic [$clog2(LDST_FIFO_ENTRIES+1)-1:0] st_fifo_count_q,
    input  logic [$clog2(LDST_FIFO_ENTRIES+1):0]   st_fifo_pushes_q,

    // `smem_unit`: the scratchpad FIFO's occupancy, its free-running
    // COMPLETION total (row 30a — a consumed SHLD writeback, an x0 drop, a
    // finished SHST) and the §5.7 store-drain quiescence, which has TWO
    // consumers here: the §4.9 barrier release ANDs against it, and §5.7's RAW
    // gate holds a TMMA/TMEMLD out of issue until it stands. It is
    // `smem_unit`'s committed-state answer for the current cycle — a zero-logic
    // function of that unit's own registers, with no combinational path from
    // its inputs — so both consumers read it LIVE.
    input  logic [$clog2(SMEM_FIFO_DEPTH+1)-1:0]   sm_fifo_size_q,
    input  logic [$clog2(SMEM_FIFO_DEPTH+1):0]     sm_completions_q,
    input  logic                                   sm_store_path_quiescent_q,

    // ---- TMEM row-parity verdict in (REGISTERED forward) ------------------
    // The tensor orchestrator's published drain-read parity (§4.3's TMEMRD
    // gate, §7.1): bit 0 = the EVEN row slice is claimed at the candidate's
    // execute cycle, bit 1 = the ODD slice. The scheduler indexes it with the
    // candidate's own resolved row parity — the sim's
    // `current_tmemrd_port_conflict(row & 1, ...)` reduced to the predicate
    // itself.
    //
    // INPUT CONTRACT — THE LOOKAHEAD IS THREE. This pair is read LIVE in the
    // SELECT rank, and a TMEMRD selected there presents its row query three
    // registered edges later (SELECT -> ACT -> operand collect -> the ALU's
    // dispatch face, where `tm_req` stands), so what stands here during cycle
    // T must describe the accumulate read of cycle T+3. `tensor_drain`
    // publishes exactly that lookahead; a two-ahead publication read here
    // answers for the wrong cycle and, with the parity alternating every drain
    // cycle, INVERTS the verdict on every conflicting cycle.
    //
    // THE ONE PRODUCER TERM READ LIVE IN THE SELECT RANK: it is the only
    // inbound gate that can go free -> blocked without this stage acting, so
    // registering it a rank early would be a correctness bug rather than a
    // latency one (module header). Producer: `tensor_drain`'s published
    // `drain_parity_valid_q`/`drain_parity_q` pair (via `tensor_core_cluster`),
    // folded to the two slice bits by the composition — bit 0 = valid && even,
    // bit 1 = valid && odd; TB-driven in standalone builds.
    input  logic [1:0]                             par_conflict,

    // ---- scoreboard query in (REGISTERED forward, §8) ---------------------
    // Committed planes. Every read below is a combinational index INTO
    // registered state, never a wire race with the producer. THE PENDING
    // PLANE IS NOT HERE: §4.3's RAW/WAW read is served by the buffer's
    // per-entry `hd*_pend_q` face instead, and the plane itself goes to the
    // buffer, which is the only unit that still indexes it.
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_tensor_q,
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_copy_q,
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_lsu_q,

    // ---- scoreboard write faces out (REGISTERED-forward style, §8) --------
    // Presented during the ACT cycle, latched by `scoreboard` at that cycle's
    // edge. EVERY FACE IS PER WARP AND ONE-HOT OR ZERO: the winner record
    // already holds the warp as a one-hot, so each face is that one-hot ANDed
    // with the winner's own registered verdict plane, and no encode of the
    // warp id happens on any of them. `sb_set_reg_w[w]` is warp w's captured
    // destination register, meaningful only where `sb_set_oh[w]` is set.
    //
    // `sb_set_oh` carries §8's whole arming rule EXCEPT the x0 term (which is
    // the scoreboard's): `has_rd && rd != 0`, minus the
    // fully-inactive-GLOBAL-LOAD suppression, which is THIS module's one
    // home. `linc_oh` counts GLOBAL memory ops only — a shared op reaches
    // neither the coalescer nor the gather file — and is NOT suppressed by
    // the mask: the op really occupies a coalescer entry and entry-retire
    // really releases it.
    output logic [NUM_WARPS-1:0]                   sb_set_oh,
    output logic [NUM_WARPS-1:0][dispatch_pkg::DEST_W-1:0] sb_set_reg_w,
    output logic [NUM_WARPS-1:0]                   tinc_oh,
    output logic [NUM_WARPS-1:0]                   cinc_oh,
    output logic [NUM_WARPS-1:0]                   linc_oh,

    // ---- the previous cycle's set face out (REGISTERED forward, §8) -------
    // `sb_set_*` above, registered once. Its consumer is `instr_buffer`,
    // which needs the set the scoreboard applied at the LAST edge to complete
    // the pending bits it maintains (that module's header). It is the same
    // registered fact this module's own per-warp `set_prev_*_q` bank holds,
    // collected rather than warp-local because the buffer's compare is
    // against a pushed entry whose warp is not known per-instance.
    output logic                                   set_prev_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           set_prev_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        set_prev_reg_q,

    // ---- the issue face out (REGISTERED forward, §4.3/§4.4) ---------------
    // `opcol`'s input face, held frozen through a stall by this module's own
    // freeze (opcol.sv:36-40 states the contract from the consumer side).
    output logic                                   is_valid_q,
    output dispatch_pkg::dispatch_bundle_t         is_bundle_q,

    // ---- issue sidebands out (REGISTERED forward, all PROVISIONAL) --------
    // Each rides BESIDE the issue face for one op and must reach its consumer
    // aligned with the DISPATCH face — two edges after the ACT cycle that
    // computed it, exactly as the bundle travels (act -> the issue register
    // here, issue -> `opcol`'s dispatch register). The sideband's own output
    // register below is the FIRST of those edges, so the composition owes
    // exactly ONE more rank (the shims' `pipe_delay #(.DEPTH(1))`), and that
    // rank is the composition's, not this module's.
    //
    // `tmrow_q` — the §2.2/§7.1 effective TMEM row, (tmem_base + imm12)
    // wrapped to 12 bits ONCE. It rides EVERY dispatched bundle, because §2.5
    // resolves the base against all four TMEM row references and they do not
    // share a consumer: the three WRITERS (`TMMA`/`TMEMLD`/`TMEMZ`) reach
    // `tensor_cmd_fe`'s effective_row through the tensor dispatch shim, while
    // the READER (`TMEMRD`) is a §4.5 ALU special-class op and reaches TMEM
    // through `alu_unit`'s `tm_req_row` side file. Loading the register on the
    // dispatched bundle rather than on a writer-only qualifier is what covers
    // both; the value is don't-care on any other op's slot, and every consumer
    // qualifies it with its own op decode.
    output logic [11:0]                            tmrow_q,
    // `cps_valid_q` — the §2.7.1 CPSHAPE marker: this issue slot's bundle is
    // a CPSHAPE, which dispatches to the ALU as an ordinary no-rd op and is
    // otherwise indistinguishable on the dispatch face (issue_pkg's `op`
    // note). Consumer: the copy dispatch shim's per-warp shape file, which
    // latches {S, packed shape} off the operand vectors at the dispatch edge
    // — §2.7.1's dispatch-point realization.
    output logic                                   cps_valid_q,
    // The reserved-SHLD writeback DEADLINE (§4.3/§4.7/§5.7, row 30b) and the
    // logical clock it is stamped in. NO CONSUMER EXISTS: `smem_unit` ships
    // without a deadline-hold face at all, so a reserved SHLD's result is
    // presented as soon as it completes rather than withheld to its slot.
    // The reservation itself (the bitmap slot, the deferral, the predictor)
    // is implemented in full because it is issue-side and binding; only the
    // hold is missing. Note the sim's "deadline == 0 means unreserved"
    // sentinel does NOT transplant — a modular clock passes through zero — so
    // the valid bit is explicit.
    output logic                                   swb_valid_q,
    output logic [LC_W-1:0]                        swb_deadline_q,
    output logic [LC_W-1:0]                        logical_cycle_q,

    // ---- fault face out (REGISTERED forward, §4.8.1/§4.8.3) ---------------
    // PROVISIONAL, TB-observed: the panic controller is D5-deferred. A
    // one-cycle pulse at the issue of the faulting instruction — §4.8.1's
    // step-1 registration point, which is at ISSUE precisely so a fault can
    // never be registered for a wrong-path instruction (the branch-shadow
    // gate sits in front of it). `pf_cause_q` carries the §4.8.3 HARDWARE
    // cause code: 0x2 for INVALID. For EBREAK it is 0x0, which is NOT the
    // architectural cause — §4.8.2 has the controller read `r31` lane 0 from
    // the register file for that, a GPRF port this stage does not have (0x0
    // is also the spec's "software did not set r31" value, so the field reads
    // correctly for the un-set case and is a placeholder otherwise).
    output logic                                   pf_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           pf_warp_q,
    output logic [3:0]                             pf_cause_q,

    // ---- per-warp issue diagnostics out (REGISTERED forward) --------------
    // `issue_pkg::issue_outcome_e` per warp: why each warp did or did not
    // issue. OBSERVABILITY ONLY — no gate reads it — and directly comparable
    // with the sim's `current_diagnostics()` at L2 replay and L3 lockstep,
    // ONE CYCLE LATER: the scan's raw verdicts register first and the code is
    // derived from flops the cycle after, so a decision taken on cycle N is
    // reported at edge N+2 (the decision's own effects land at N+1). The
    // diagnostic is kept out of the select recurrence on purpose — it was
    // its tail binder when derived in the pick cycle.
    output logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] diag_q,

    // ---- backward control in (REGISTERED backward: `wb_arbiter`, §4.7) ----
    // The arbiter's registered stall; asserted = blocking ("this cycle is
    // frozen"). The single freeze; see the header.
    input  logic                                   wb_stall_q
);

    // Verilation-only: keep this module its own Verilated class. Flattened
    // into a composed parent, this module's combinational shape tickles a
    // code-generation defect in the pinned Verilator build (DFG regularize
    // temp names collide across the parent's graphs and the C++ does not
    // compile). Metacomments are invisible to synthesis, so this has no
    // physical effect; it costs only a little simulation speed.
    /*verilator no_inline_module*/

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int unsigned WARP_W   = issue_pkg::WARP_W;
    localparam int unsigned DEST_W   = dispatch_pkg::DEST_W;
    localparam int unsigned LANES    = dispatch_pkg::LANES;
    localparam int unsigned ENT_W    = issue_pkg::IB_ENTRY_W;
    localparam int unsigned PEND_W   = issue_pkg::IB_PEND_W;
    localparam int unsigned P_RS1    = issue_pkg::IB_PEND_RS1;
    localparam int unsigned P_RS2    = issue_pkg::IB_PEND_RS2;
    localparam int unsigned P_RD     = issue_pkg::IB_PEND_RD;
    localparam int unsigned CNT_W    = issue_pkg::OUTSTANDING_W;
    localparam int unsigned BM_LEN   = issue_pkg::BITMAP_LEN;      // 280
    localparam int unsigned BUNDLE_W = dispatch_pkg::BUNDLE_W;     // 128

    // The face depth. Two entries per warp is the D4-revised contract; the
    // verdict pair, the live select and the intra-face same-warp bypass all
    // key on it, so it is named rather than spelled 2 throughout.
    localparam int unsigned FACE_D = 2;

    // The blocking plane's width: one column per outcome of the pick, and the
    // pick has NUM_WARPS + 1 of them — a winner, or no decision at all. See
    // `pk_d`'s declaration for what each column holds.
    localparam int unsigned PK_NONE = NUM_WARPS;      // the no-decision column
    localparam int unsigned PK_N    = NUM_WARPS + 1;

    // §4.7 offsets as plain integers — every bitmap position below is one of
    // these, used as a CONSTANT index into the shifting array.
    localparam int unsigned OI_ALU  = issue_pkg::WB_OFF_ALU;       // 8
    localparam int unsigned OI_MUL  = issue_pkg::WB_OFF_MULTIPLY;  // 15
    localparam int unsigned OI_SFU  = issue_pkg::WB_OFF_SFU;       // 28
    localparam int unsigned OI_DIV  = issue_pkg::WB_OFF_DIVIDE;    // 279
    localparam int unsigned OI_SHLD = issue_pkg::WB_OFF_SHLD;      // 14

    // The five reservation classes, as one-hot bit positions in the winner
    // record. A record reserves at most one. The first four are known from the
    // entry alone and are registered by the ELIG rank; SHLD's depends on the
    // predictor and is resolved in the SELECT rank.
    localparam int unsigned RC_ALU  = 0;
    localparam int unsigned RC_MUL  = 1;
    localparam int unsigned RC_SFU  = 2;
    localparam int unsigned RC_DIV  = 3;
    localparam int unsigned RC_SHLD = 4;
    localparam int unsigned RC_N    = 5;
    localparam int unsigned RC4_N   = 4;   // the ELIG-resolvable subset

    // The four countdown/arming classes, one-hot, in one order everywhere.
    localparam int unsigned UC_MUL = 0;
    localparam int unsigned UC_SFU = 1;
    localparam int unsigned UC_LST = 2;
    localparam int unsigned UC_DIV = 3;
    localparam int unsigned UC_N   = 4;

    // The four occupancy paths, one-hot, in one order everywhere.
    localparam int unsigned PC_LDST = 0;
    localparam int unsigned PC_SMEM = 1;
    localparam int unsigned PC_TEN  = 2;
    localparam int unsigned PC_CPY  = 3;
    localparam int unsigned PC_N    = 4;

    // Countdown widths, each sized to hold its own arming value exactly.
    localparam int unsigned CD_MUL_W = $clog2(issue_pkg::SPACING_MULTIPLY + 1);
    localparam int unsigned CD_SFU_W = $clog2(issue_pkg::SPACING_SFU + 1);
    localparam int unsigned CD_LST_W = $clog2(issue_pkg::SPACING_LDST + 1);
    localparam int unsigned CD_DIV_W = $clog2(issue_pkg::DIV_TRAVEL_WINDOW + 1);

    // Occupancy-counter widths.
    localparam int unsigned LST_SZ_W  = $clog2(LDST_FIFO_ENTRIES + 1);
    localparam int unsigned TEN_SZ_W  = $clog2(TENSOR_FIFO_DEPTH + 1);
    localparam int unsigned CPY_SZ_W  = $clog2(COPY_FIFO_DEPTH + 1);

    // The in-flight counters' width: one bit above the largest cap they can
    // legally reach, since each is bounded by the gate that reads it. The
    // extra headroom also covers the two in-flight records the gate adds on
    // top of the committed count.
    localparam int unsigned IFT_W = $clog2(TENSOR_FIFO_DEPTH + 4) + 1;
    localparam logic [IFT_W-1:0] IFT_ONE = 1;

    // ---- per-path occupancy geometry --------------------------------------
    // Each gate compares one path's POPULATION — the producer's published
    // depth plus this stage's own in-transit count — against that path's own
    // cap, so each is sized to the population IT can hold instead of to one
    // width shared with the 128-deep tensor FIFO.
    //
    // THE IN-TRANSIT COUNT IS BOUNDED BY THE GATE THAT READS IT — the same
    // argument `IFT_W` is sized on, stated per path. An op is admitted only
    // when the verdict read at its ELIG cycle is false, which is
    // `published + in_transit <= cap - 2 - a_inc`; between that cycle and the
    // op's own commit exactly three records can act — record A (counted by
    // `a_inc`), the concurrent decision (covered by the margin verdict, or
    // exactly by hd1's intra-face fold) and the op itself — so
    // `in_transit <= cap` holds at every cycle on every path. The published
    // depth is bounded by the producer's own depth parameter, which the cap
    // mirrors. Two units of slack are carried on the in-transit term so the
    // width does not sit on the proof's edge, and the truncation is guarded
    // structurally besides (`ift_hi` at the gates).
    localparam int unsigned OCC_CAP_LDST = LDST_FIFO_ENTRIES;
    localparam int unsigned OCC_CAP_SMEM = SMEM_FIFO_DEPTH;
    localparam int unsigned OCC_CAP_TEN  = TENSOR_FIFO_DEPTH;
    localparam int unsigned OCC_CAP_CPY  = COPY_FIFO_DEPTH;

    // What each producer publishes into the sum. `smem_unit` publishes a
    // COMPLETION total rather than a depth, so the shared path's entire
    // population lives in its in-transit count and it contributes nothing.
    localparam int unsigned OCC_PUB_LDST = LDST_FIFO_ENTRIES;
    localparam int unsigned OCC_PUB_SMEM = 0;
    localparam int unsigned OCC_PUB_TEN  = TENSOR_FIFO_DEPTH;
    localparam int unsigned OCC_PUB_CPY  = COPY_FIFO_DEPTH;

    localparam int unsigned OCW_LDST = $clog2(OCC_PUB_LDST + OCC_CAP_LDST + 3);
    localparam int unsigned OCW_SMEM = $clog2(OCC_PUB_SMEM + OCC_CAP_SMEM + 3);
    localparam int unsigned OCW_TEN  = $clog2(OCC_PUB_TEN  + OCC_CAP_TEN  + 3);
    localparam int unsigned OCW_CPY  = $clog2(OCC_PUB_CPY  + OCC_CAP_CPY  + 3);

    // The widest of the four, and the width both operands of `ge_const` are
    // carried at: a narrower path zero-extends into it, and the extra
    // positions cost nothing because the constant is zero there.
    localparam int unsigned OCW_A = (OCW_LDST > OCW_SMEM) ? OCW_LDST : OCW_SMEM;
    localparam int unsigned OCW_B = (OCW_TEN  > OCW_CPY)  ? OCW_TEN  : OCW_CPY;
    localparam int unsigned GE_W  = (OCW_A > OCW_B) ? OCW_A : OCW_B;

    // ---- width-explicit constants (no size casts outside them) ------------
    localparam logic [BM_LEN-1:0]    BM_ONE   = {{(BM_LEN-1){1'b0}}, 1'b1};
    localparam logic [WARP_W:0]      WCNT_ONE = 1;
    localparam logic [NUM_WARPS-1:0] WARP_BIT = {{(NUM_WARPS-1){1'b0}}, 1'b1};
    localparam logic [WARP_W:0]      NW_X     = (WARP_W+1)'(NUM_WARPS);
    localparam logic [WARP_W-1:0]    NW_S     = WARP_W'(NUM_WARPS);

    // The bitmap's five RESERVATION positions. The ACT rank writes the
    // next-state array, which stands one shift and TWO ranks past the
    // evaluation, so a §4.7 offset OFF is reserved at bit OFF - 3.
    localparam logic [BM_LEN-1:0] BM_RES_ALU  = BM_ONE << (OI_ALU  - 3);
    localparam logic [BM_LEN-1:0] BM_RES_MUL  = BM_ONE << (OI_MUL  - 3);
    localparam logic [BM_LEN-1:0] BM_RES_SFU  = BM_ONE << (OI_SFU  - 3);
    localparam logic [BM_LEN-1:0] BM_RES_DIV  = BM_ONE << (OI_DIV  - 3);
    localparam logic [BM_LEN-1:0] BM_RES_SHLD = BM_ONE << (OI_SHLD - 3);

    // The bitmap collision masks, one per CANDIDATE reservation class: bit
    // rc of P1M_cc is set iff a record of class rc reserves the slot ONE
    // §4.7 cycle beyond a class-cc candidate's own — the collision window of
    // the record decided CONCURRENTLY with the candidate's evaluation (B) —
    // and P2M_cc is the same test at TWO cycles, the window of the record
    // already registered at the evaluation (A). Pure elaboration constants
    // of the offset table: the record's offset is never decoded anywhere. At
    // the shipped set {8, 14, 15, 28, 279} the ONLY nonzero bit is
    // P1M_SHLD[RC_MUL] (15 == 14 + 1) and every P2M mask is zero, but a
    // geometry change regrows the terms without a code change. Bit order in
    // each mask: {SHLD, DIV, SFU, MUL, ALU}.
    localparam logic [RC_N-1:0] P1M_ALU =
        {OI_SHLD == OI_ALU + 1,  OI_DIV == OI_ALU + 1,  OI_SFU == OI_ALU + 1,
         OI_MUL  == OI_ALU + 1,  OI_ALU == OI_ALU + 1};
    localparam logic [RC_N-1:0] P1M_MUL =
        {OI_SHLD == OI_MUL + 1,  OI_DIV == OI_MUL + 1,  OI_SFU == OI_MUL + 1,
         OI_MUL  == OI_MUL + 1,  OI_ALU == OI_MUL + 1};
    localparam logic [RC_N-1:0] P1M_SFU =
        {OI_SHLD == OI_SFU + 1,  OI_DIV == OI_SFU + 1,  OI_SFU == OI_SFU + 1,
         OI_MUL  == OI_SFU + 1,  OI_ALU == OI_SFU + 1};
    localparam logic [RC_N-1:0] P1M_DIV =
        {OI_SHLD == OI_DIV + 1,  OI_DIV == OI_DIV + 1,  OI_SFU == OI_DIV + 1,
         OI_MUL  == OI_DIV + 1,  OI_ALU == OI_DIV + 1};
    localparam logic [RC_N-1:0] P1M_SHLD =
        {OI_SHLD == OI_SHLD + 1, OI_DIV == OI_SHLD + 1, OI_SFU == OI_SHLD + 1,
         OI_MUL  == OI_SHLD + 1, OI_ALU == OI_SHLD + 1};
    localparam logic [RC_N-1:0] P2M_ALU =
        {OI_SHLD == OI_ALU + 2,  OI_DIV == OI_ALU + 2,  OI_SFU == OI_ALU + 2,
         OI_MUL  == OI_ALU + 2,  OI_ALU == OI_ALU + 2};
    localparam logic [RC_N-1:0] P2M_MUL =
        {OI_SHLD == OI_MUL + 2,  OI_DIV == OI_MUL + 2,  OI_SFU == OI_MUL + 2,
         OI_MUL  == OI_MUL + 2,  OI_ALU == OI_MUL + 2};
    localparam logic [RC_N-1:0] P2M_SFU =
        {OI_SHLD == OI_SFU + 2,  OI_DIV == OI_SFU + 2,  OI_SFU == OI_SFU + 2,
         OI_MUL  == OI_SFU + 2,  OI_ALU == OI_SFU + 2};
    localparam logic [RC_N-1:0] P2M_DIV =
        {OI_SHLD == OI_DIV + 2,  OI_DIV == OI_DIV + 2,  OI_SFU == OI_DIV + 2,
         OI_MUL  == OI_DIV + 2,  OI_ALU == OI_DIV + 2};
    localparam logic [RC_N-1:0] P2M_SHLD =
        {OI_SHLD == OI_SHLD + 2, OI_DIV == OI_SHLD + 2, OI_SFU == OI_SHLD + 2,
         OI_MUL  == OI_SHLD + 2, OI_ALU == OI_SHLD + 2};

    // Countdown arming values: the spacing MINUS TWO, because the ACT rank
    // arms two cycles after the evaluation and both intervening cycles are
    // covered by the depth-2 bypass instead (issue_pkg's arming note).
    localparam logic [CD_MUL_W-1:0] CD_MUL_ARM = CD_MUL_W'(issue_pkg::SPACING_MULTIPLY - 2);
    localparam logic [CD_SFU_W-1:0] CD_SFU_ARM = CD_SFU_W'(issue_pkg::SPACING_SFU - 2);
    localparam logic [CD_LST_W-1:0] CD_LST_ARM = CD_LST_W'(issue_pkg::SPACING_LDST - 2);
    localparam logic [CD_DIV_W-1:0] CD_DIV_ARM = CD_DIV_W'(issue_pkg::DIV_TRAVEL_WINDOW - 2);
    localparam logic [CD_MUL_W-1:0] CD_MUL_ONE = 1;
    localparam logic [CD_SFU_W-1:0] CD_SFU_ONE = 1;
    localparam logic [CD_LST_W-1:0] CD_LST_ONE = 1;
    localparam logic [CD_DIV_W-1:0] CD_DIV_ONE = 1;

    // The predictor countdown: cycles until the newest reserved SHLD's
    // writeback frees the scratchpad unit. Armed with the reserved distance
    // MINUS ONE, which absorbs the extra rank of arming delay the third rank
    // adds — so the predicate below stays the two-rank machine's, term for
    // term, and the predictor's behaviour does not shift with the split.
    localparam int unsigned PRED_CD_W = $clog2(issue_pkg::WB_OFF_SHLD + 1);
    localparam logic [PRED_CD_W-1:0] PRED_CD_ARM = PRED_CD_W'(issue_pkg::WB_OFF_SHLD - 1);
    localparam logic [PRED_CD_W-1:0] PRED_CD_ONE = 1;
    localparam logic [PRED_CD_W-1:0] PRED_CD_POP = PRED_CD_W'(issue_pkg::POP_OFF_SHLD + 1);

    // ---- the counter threshold tests, as compares -------------------------
    // Every §2.5 / §2.7.3 / §5.2.1 hold is `counter + inc RELATION threshold`,
    // where `inc` is record A's increment and is the LATEST thing the ELIG
    // rank reads (it carries this cycle's `run` through `if_warp_oh`). Each
    // test is therefore split so `inc` never enters a carry chain: the wide
    // part is a magnitude compare of the COMMITTED counter against the
    // threshold — both early — and `inc` joins at the final OR. The
    // immediate-borne thresholds are 12 bits wide and the counter is
    // strictly narrower (`OUTSTANDING_W` is 8), which is what makes the
    // immediate's high slice a plain zero test; a counter as wide as the
    // immediate would make that slice illegal, which is the intended
    // elaboration failure.
    //
    // The §5.2.1 budget's threshold is the `GATHER_ENTRIES` CONSTANT, so its
    // whole case analysis is an elaboration decision: a threshold at or below
    // zero makes the compare constantly true, one above the counter's
    // maximum constantly false, and an equality outside the counter's range
    // never fires. hd0 tests `count + inc >= G`, hd1 the same at `G - 1`
    // (its own +1 folded in).
    localparam int GTH_G   = int'(GATHER_ENTRIES);
    localparam int GTH_G1  = GTH_G - 1;
    localparam int GTH_G2  = GTH_G - 2;
    localparam int CNT_MAX = (1 << CNT_W) - 1;
    localparam logic [CNT_W-1:0] GC_G  = CNT_W'(GTH_G  & CNT_MAX);
    localparam logic [CNT_W-1:0] GC_G1 = CNT_W'(GTH_G1 & CNT_MAX);
    localparam logic [CNT_W-1:0] GC_G2 = CNT_W'(GTH_G2 & CNT_MAX);
    localparam logic LB0_TRUE = (GTH_G  <= 0);
    localparam logic LB0_GE   = (GTH_G  >  0) && (GTH_G  <= CNT_MAX);
    localparam logic LB0_EQ   = (GTH_G  >= 1) && (GTH_G1 <= CNT_MAX);
    localparam logic LB1_TRUE = (GTH_G1 <= 0);
    localparam logic LB1_GE   = (GTH_G1 >  0) && (GTH_G1 <= CNT_MAX);
    localparam logic LB1_EQ   = (GTH_G1 >= 1) && (GTH_G2 <= CNT_MAX);

    localparam logic [LC_W-1:0]  LC_ONE   = 1;

    // The §4.3 reserved-WRITEBACK offset in the logical clock's width, stamped
    // from the ACT rank and therefore carrying THE SAME RANK COMPENSATION
    // `PRED_CD_ARM` carries. The slot the bitmap reserves is ELIG + WB_OFF_SHLD;
    // the stamp is taken two ranks later, when the logical clock already reads
    // ELIG + 2, so the constant added there must be the offset MINUS ONE for
    // the stamp to name the reserved cycle on the two-rank stage's convention
    // (the deadline counts its own cycle). Getting this wrong is invisible in
    // the machine today — `smem_unit` ships no deadline-hold face, so nothing
    // consumes the stamp — which is exactly why it is pinned by an authored arm.
    localparam logic [LC_W-1:0] SHLD_WB_STAMP =
        LC_W'(issue_pkg::WB_OFF_SHLD - 1);

    // =========================================================================
    // Freeze / run control
    // =========================================================================

    // `adv`: the cycle is not frozen by the registered writeback stall.
    // `run`: all three ranks execute — the scan evaluates, the select
    // decides, the record acts.
    // Their gap is exactly the logical-cycle counter, which advances through a
    // panic inhibit (the sim's ordering) but not through a stall.
    logic adv;
    logic run;
    assign adv = !wb_stall_q;
    assign run = adv && !panic_issue_inhibit;

    // =========================================================================
    // Registered state
    // =========================================================================

    // ---- select-rank state -------------------------------------------------
    logic [NUM_WARPS-1:0]       active_q;
    logic [NUM_WARPS-1:0]       barrier_arrived_q;
    // §4.9.1's SECOND arrived plane, independent of the one above: a warp
    // arrived at `BARRIER` is not arrived at `GBARRIER`, and neither release
    // condition observes the other's bits. Set at a `GBARRIER`'s issue exactly
    // as `barrier_arrived_q` is set at a `BARRIER`'s; cleared ONLY by the
    // external release grant (and by `fl_flush`, with the plane beside it).
    logic [NUM_WARPS-1:0]       gbar_arrived_q;
    // THE RELEASE GRANT, HELD ACROSS A FREEZE. The plane rides the `run` gate
    // (§4.9.1's writeback-stall-freeze bullet), so a grant that lands on a
    // frozen or panic-inhibited cycle must not be dropped: it latches here —
    // a flop OUTSIDE the freeze — and is consumed on the first cycle `run`
    // stands. The node's grant is one cycle wide, so nothing else holds it.
    logic                       gbar_rel_pend_q;
    logic [NUM_WARPS-1:0]       shadow_q;
    // A REDIRECT VOIDED THIS WARP'S REGISTERED VERDICT. §4.2's redirect empties
    // the named warp's whole instruction buffer at the same edge it clears that
    // warp's branch shadow, so the ELIG rank's `ev_valid_q` — captured from the
    // head face DURING the resolve cycle, before the flush landed — describes
    // entries that no longer exist, while every live term the SELECT rank reads
    // has just gone free. Without this bit the pair opens together and the warp
    // issues its own pre-flush head entry: a duplicate on a fall-through
    // redirect, a wrong-path instruction on any other.
    //
    // §4.3 evaluates the head-empty gate AT ISSUE, so voiding the stale verdict
    // restores the spec's answer rather than approximating it, and it is exact
    // rather than conservative in both directions: the cycle it suppresses is
    // one whose buffer really is empty, and the next ELIG rank reads the
    // flushed face directly. The module header's rule for which terms must be
    // LIVE — "each can go free -> blocked" — is what `ev_valid` violates here,
    // and this is that rule applied to the one producer outside the warp that
    // can empty its buffer.
    logic [NUM_WARPS-1:0]       rdz_void_q;

    // THIS WARP'S TERMINATING `ECALL` HAS ISSUED — §4.8.3's fetch-ahead
    // carve-out, and `rdz_void_q`'s sibling: a producer-side event invalidates
    // a decision the later ranks would otherwise honor. §6.5 marks residency
    // inactive at the ECALL's DISPATCH, so `active_q` falls THREE cycles after
    // the issue that retired the warp — the ACT rank's issue face (+1),
    // `opcol`'s deact face (+2), this plane's own edge (+3) — while fetch runs
    // through the whole window and the buffer keeps presenting whatever
    // follows the ECALL. For a terminating program that is the zeroed padding
    // past the last word, which decodes to INVALID, and §4.8.3 puts it OFF THE
    // COMMITTED PATH: "the one INVALID that does not panic is fetch-ahead
    // padding past a terminating ECALL ... the scheduler retires it silently
    // rather than executing it", its warp having been marked inactive AT THE
    // ECALL'S ISSUE. `active_q` cannot express that — it is still set for the
    // whole window — so the architectural retirement registers here instead,
    // at the ECALL's own ACT rank. That edge is exactly early enough: the
    // earliest successor a single issue slot allows is selected the cycle
    // after the ECALL and acts the cycle after that, by which time this plane
    // is set — and nothing BEFORE the ECALL can read it, so the retirement
    // cannot reach back over an instruction the program really executed.
    //
    // It gates ONLY the cause-0x2 arm of the fault registration, and only in
    // the direction the carve-out names. The padding still ISSUES and still
    // pops its entry (issue-consumed exactly as before, which is what keeps
    // the cycle count the timing model's); an EBREAK still panics, its cause
    // being architectural rather than a decode verdict; and an INVALID on any
    // warp that has not ECALLed still registers cause 0x2. Cleared by the
    // launch face together with the residency plane it shadows — a relaunched
    // warp is live again — and, like `active_q`, untouched by `fl_flush`:
    // warp residency is not scheduling state.
    logic [NUM_WARPS-1:0]       ecall_ret_q;

    logic                       eq_noarr_q; // the §4.9 equality, one cycle ahead...
    logic                       eq_arr_q;   // ...with the winner's possible arrival
    logic [NUM_WARPS-1:0]       arr_oh_q;   // ...and which warp, if any, arrived
    logic [NUM_WARPS-1:0][11:0] tmem_base_q;
    logic [WARP_W-1:0]          rr_ptr_q;
    logic [NUM_WARPS-1:0]       rr_mask_q;  // warp w is at or past the pointer

    // WHICH WARP THE PREVIOUS SELECTION POPPED. This is the whole of the
    // verdict-pair select: a warp popped last cycle has advanced its face, so
    // the entry its live verdict describes is the one the ELIG rank evaluated
    // as `hd1`. Registered from the pop pulse itself so gate and effect read
    // one definition, and held (not cleared) through a freeze, which is what
    // keeps the verdict pair and the pop history in step.
    logic [NUM_WARPS-1:0]       pop_prev_q;

    // ---- the captured head face (the ACT rank's mux source) ----------------
    // A copy of the LIVE head entry and mask faces as they stood on the SELECT
    // cycle. The ACT rank cannot read the live faces: the winner's buffer
    // popped at its own select edge, so by the act cycle that warp's head is
    // the NEXT instruction. Only `hd0` is captured, because the winner is
    // always the live head (module header) — the pair exists for the ELIG
    // rank's lookahead, not for the payload.
    logic [NUM_WARPS*ENT_W-1:0]        hd_ent_r;
    logic [NUM_WARPS-1:0][LANES-1:0]   mask_r;

    // ---- the winner record (select -> act) ---------------------------------
    // THE SELECTION IS THE ONLY POST-PICK FACT THAT REGISTERS: the raw winner
    // one-hot, straight off the reverse barrel, plus the validity bit. The
    // narrow control half of the decision is NOT collected behind the pick —
    // instead the per-warp LIVE-VERDICT PLANES (`lvr_*_q` below) register
    // beside the one-hot, and the record's facts are DERIVED on the following
    // cycle as one AND-OR of the two, at the head of the rank that consumes
    // them. Nothing on the planes' input cone passes through this cycle's
    // pick, so the pick cycle ends at the reverse barrel and the collection
    // network runs in the comfortable ACT cycle instead.
    //
    // THE BYPASS STILL READS REGISTERS — the one-hot and the planes are all
    // flops, and the warp-LOCAL bypass terms are plain per-warp flop reads
    // (`wr_sel_oh_q[w] && lvr_*_q[w]`, no AND-OR at all). What was MEASURED
    // and REFUTED — re-deriving the record from the captured entry, which put
    // the wide 8:1 capture mux at the front of the bypass chain — is still
    // avoided: no bypass term reads the captured face through a mux. The
    // capture serves only the ACT rank's payload and the per-warp TMEMBASE
    // effect, exactly as before.
    logic                 wr_valid_q;      // a warp was selected
    // One copy of the validity per warp, sharing `wr_valid_q`'s D-input, so
    // each warp's `act_w[gw]` reads a flop of its own instead of one
    // act-class node fanning to every warp (measured ~1.6 ns of wire on a
    // fanout-108 net). `act_w` serves every per-warp ACT-rank effect —
    // `if_warp_oh`, `ecall_ret_set`, and the four scoreboard write enables —
    // and nothing else: the SELECT rank's plane corrections read the one-hot
    // and `wr_valid_q` unqualified (the
    // argument is at the record-B corrections). dont_merge is LOAD-BEARING:
    // the copies are identical by construction and would otherwise be merged
    // back.
    (* dont_merge, dont_touch = "yes" *) logic [NUM_WARPS-1:0] wr_valid_x_q;
    logic [NUM_WARPS-1:0] act_w;            // `act`, per warp
    logic [NUM_WARPS-1:0] wr_sel_oh_q;     // which one (the ACT rank's select)

    // THE SELECT RANK'S OWN VIEW OF THE SAME DECISION, one-hot over the pick's
    // NUM_WARPS + 1 OUTCOMES: bit w is "the pick named warp w", bit `PK_NONE`
    // is "the pick named nobody". It is `wr_valid_q` and `wr_sel_oh_q` in one
    // vector -- `wsel_q[PK_NONE]` is `!wr_valid_q` and `wsel_q[NUM_WARPS-1:0]`
    // is `wr_sel_oh_q` on every cycle, both by construction of their writes --
    // and it exists because the select loop's head reads the decision as a
    // COLUMN SELECTOR into the blocking plane and the verdict pair (`el_w`),
    // which wants the no-decision outcome as a column like any other rather
    // than as a separate validity bit steering a 2:1 above the reduction. One
    // AND-OR of this vector against that fold is the whole head of the
    // decision recurrence.
    logic [PK_N-1:0]      wsel_q;

    // The per-warp live-verdict planes, registered at the pick edge. Each is
    // the SELECT rank's pop-selected view of the ELIG verdict pair (plus, for
    // the reservation class, the cycle's SHLD path verdict) — a shallow 2:1
    // off registered state, never a function of this cycle's pick.
    // no-reset: consumed only under `wr_valid_q` (reset) via the derived
    // record facts.
    logic [NUM_WARPS-1:0][RC_N-1:0]   lvr_res_cls_q;
    logic [NUM_WARPS-1:0][DEST_W-1:0] lvr_rd_q;
    logic [NUM_WARPS-1:0][UC_N-1:0]   lvr_arm_q;
    logic [NUM_WARPS-1:0][PC_N-1:0]   lvr_inc_q;
    logic [NUM_WARPS-1:0]             lvr_dispatch_q;
    logic [NUM_WARPS-1:0]             lvr_set_arm_q;
    logic [NUM_WARPS-1:0]             lvr_linc_q;
    logic [NUM_WARPS-1:0]             lvr_fault_q;
    logic [NUM_WARPS-1:0]             lvr_fault_inv_q;

    // ---- the previous cycle's scoreboard set, held PER WARP ----------------
    // The half of the §4.3 RAW/WAW read the buffer's per-entry pending bits
    // deliberately leave out: the set that landed at the last edge. Held here
    // rather than read back off the plane because the compare it feeds is
    // WARP-LOCAL — warp w's candidate can only collide with a set naming warp
    // w — so `set_prev_oh_q[gw]` is a plain flop read and the register
    // compare is one 5-bit equality against a per-warp field, with nothing
    // broadcast across the eight cones.
    //
    // The pair is provably the ACT rank's `sb_set_*` face, registered: that
    // face is `act && rec_set_arm` / `a_warp` / `rec_rd`, and `rec_x` is
    // `|(wr_sel_oh_q & lvr_x_q)` over a one-hot, so under `wr_sel_oh_q[w]`
    // `rec_x == lvr_x_q[w]` and `a_warp == w`, while with no bit set the face
    // is disarmed and every bit here is zero. `act_w[w]` is `act` (the
    // validity replicas share one D-input).
    logic [NUM_WARPS-1:0]             set_prev_oh_q;
    logic [NUM_WARPS-1:0][DEST_W-1:0] set_prev_rd_q;

    // ---- act-rank state ----------------------------------------------------
    logic [BM_LEN-1:0]    bitmap_q;
    logic [CD_MUL_W-1:0]  busy_mul_q;
    logic [CD_SFU_W-1:0]  busy_sfu_q;
    logic [CD_LST_W-1:0]  busy_lst_q;
    logic [CD_DIV_W-1:0]  busy_div_q;
    logic [PRED_CD_W-1:0] pred_cd_q;
    logic                 pred_valid_q;

    // ---- the in-flight accounting (§4.3's occupancy gates) -----------------
    // One running count per path — issued by this stage, not yet taken by its
    // producer — and a registered copy of each producer's free-running total,
    // whose CHANGE is that producer's take. See the occupancy gates below.
    logic [PC_N-1:0][IFT_W-1:0] ift_q;
    logic [$clog2(LDST_FIFO_ENTRIES+1):0] st_pushes_r;
    logic [$clog2(SMEM_FIFO_DEPTH+1):0]   sm_compl_r;
    logic [$clog2(TENSOR_FIFO_DEPTH+1):0] ten_pushes_r;
    logic [$clog2(COPY_FIFO_DEPTH+1):0]   cp_pushes_r;

    // ---- the ACT rank's enable, declared here -------------------------------
    // `act` is declared beside the record because BOTH earlier ranks read it:
    // the ELIG rank as its record-A bypass and the SELECT rank as its record-B
    // correction, one cycle apart on the same register. One definition, so a
    // gate and the effect it stands in for cannot disagree.
    logic              act;
    logic [WARP_W-1:0] a_warp;

    // genvar declared outside the loop header, inside an explicit generate
    // region (rtl_coding_standard.md § The subset is pinned empirically).
    genvar gw;
    genvar gk;
    genvar gr;

    // =========================================================================
    // The head face, as a two-deep array
    // =========================================================================

    // THE HEAD ENTRIES ARE NEVER AN ARRAY OF STRUCTS at the point of member
    // access. Each entry is sliced out of its flat face into a packed-array
    // element here, and assigned WHOLE to a SCALAR `ib_entry_t` inside its own
    // generate block below. Both forms take a struct-member select on a scalar
    // variable, which every frontend resolves; a member select of an ARRAY
    // ELEMENT is outside the frontend-intersection subset — the yosys default
    // frontend does not resolve it, and silently invents an implicitly-declared
    // net instead of failing.
    logic [NUM_WARPS-1:0][FACE_D-1:0][ENT_W-1:0] ent_face;
    logic [NUM_WARPS-1:0][FACE_D-1:0]            ent_valid;
    logic [NUM_WARPS-1:0][FACE_D-1:0][PEND_W-1:0] ent_pend;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_face
        assign ent_face[gw][0]  = hd0_entry_q[gw*ENT_W +: ENT_W];
        assign ent_face[gw][1]  = hd1_entry_q[gw*ENT_W +: ENT_W];
        assign ent_valid[gw][0] = hd0_valid_q[gw];
        assign ent_valid[gw][1] = hd1_valid_q[gw];
        assign ent_pend[gw][0]  = hd0_pend_q[gw*PEND_W +: PEND_W];
        assign ent_pend[gw][1]  = hd1_pend_q[gw*PEND_W +: PEND_W];
    end
    endgenerate

    logic [NUM_WARPS-1:0][FACE_D-1:0] unused_ent_bits;
    logic                             unused_sink;
    // `sm_fifo_size_q` is a face pin with no reader: the shared path's
    // in-flight count spans the WHOLE path — the FIFO's entries and the op the
    // unit is serving alike — so the FIFO's own committed depth is already
    // inside it and adding it would double-count. The pin stays on the face
    // because it is the producer's published occupancy and the composition
    // wires it; sunk here rather than dropped from the contract.
    assign unused_sink = (^unused_ent_bits) ^ (^sm_fifo_size_q);

    // =========================================================================
    // THE RECORD'S FACTS, derived from the one-hot and the per-warp planes
    // =========================================================================

    // The record's narrow control facts, formed ONCE as an AND-OR of the
    // registered winner one-hot against the registered per-warp planes — the
    // collection network the pick cycle no longer holds. Expressed here,
    // beside the ranks that read them: the ACT rank as its own effects, the
    // ELIG rank as its record-A bypass, the SELECT rank as its record-B
    // guards — so a gate and the effect it stands in for cannot disagree.
    // Depth is one AND-OR of flops at the head of a rank that previously
    // started from a flop read; each consumer keeps the mux-after-compare
    // discipline (no derived fact feeds a carry chain).
    logic [RC_N-1:0]   rec_res_cls;
    logic [UC_N-1:0]   rec_arm;
    logic [PC_N-1:0]   rec_inc;
    logic rec_dispatch, rec_fault, rec_fault_inv;
    always_comb begin
        rec_res_cls   = {RC_N{1'b0}};
        rec_arm       = {UC_N{1'b0}};
        rec_inc       = {PC_N{1'b0}};
        rec_dispatch  = 1'b0;
        rec_fault     = 1'b0;
        rec_fault_inv = 1'b0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (wr_sel_oh_q[w]) begin
                rec_res_cls   = lvr_res_cls_q[w];
                rec_arm       = lvr_arm_q[w];
                rec_inc       = lvr_inc_q[w];
                rec_dispatch  = lvr_dispatch_q[w];
                rec_fault     = lvr_fault_q[w];
                rec_fault_inv = lvr_fault_inv_q[w];
            end
        end
    end

    // The record's TMEMBASE effect, per warp off the CAPTURED face — the one
    // record effect that is naturally per-warp rather than global, so it
    // reads no AND-OR at all: warp w's captured entry IS the winner's entry
    // whenever the one-hot names w (the winner is always the live head, and
    // the capture is that head as it stood on the pick cycle). One enable
    // wire drives both the `tmem_base_q` write and the ELIG parity bypass,
    // so gate and effect cannot disagree. The write is an ACT-CYCLE effect
    // like every other record effect, but deliberately UNGATED by the freeze
    // and the flush: the un-split machine landed the base at the pick edge,
    // so a decision made the cycle before a stall or a §4.8.1 flush has
    // already committed its base — the ungated write reproduces exactly that
    // (it is idempotent across a stall, since the record and the capture both
    // hold).
    //
    // The §4.8.3 retirement set rides the same per-warp read:
    // `ecall_ret_set[w]` is the ECALL's own ACT cycle, formed off the
    // identical capture and one-hot and gated by `act` (so a record the flush
    // discards retires nothing).
    // `is_ecall` is exactly the flag `opcol` turns into the §6.5 deact face
    // three cycles later — it is the only SYSTEM member that dispatches at all
    // (`dispatch_pkg`, § the UNIT_SYSTEM routing set) — so the two faces name
    // the same instruction by construction.
    logic [NUM_WARPS-1:0]       tb_wr_en;
    logic [NUM_WARPS-1:0][11:0] tb_imm;
    logic [NUM_WARPS-1:0]       tb_base_bit;
    logic [NUM_WARPS-1:0]       ecall_ret_set;
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_tb_rec
        issue_pkg::ib_entry_t ce;
        assign ce = hd_ent_r[gw*ENT_W +: ENT_W];
        assign ecall_ret_set[gw] = act_w[gw] && wr_sel_oh_q[gw] && ce.is_ecall;
        assign tb_wr_en[gw]    = wr_valid_q && wr_sel_oh_q[gw]
                              && ce.is_tmembase;
        assign tb_imm[gw]      = ce.imm[11:0];
        assign tb_base_bit[gw] = tb_wr_en[gw] ? ce.imm[0]
                                              : tmem_base_q[gw][0];
        // Only the TMEMBASE flag, the immediate and the ECALL flag are read
        // per warp; every other field of the capture is consumed through the
        // ACT rank's own 8:1 mux. Sunk rather than waived.
        logic unused_ce_sink;
        assign unused_ce_sink = ^{ce.pc, ce.unit, ce.op, ce.has_rd, ce.rd,
                                  ce.rs1, ce.rs2, ce.imm[31:12],
                                  ce.predicted_taken, ce.is_barrier,
                                  ce.is_gbarrier,
                                  ce.is_twait, ce.is_cpwait, ce.is_ebreak,
                                  ce.is_invalid,
                                  ce.shadow_setting, ce.is_tensor_writer,
                                  ce.is_cpasync, ce.is_cpshape, ce.is_setrpc,
                                  ce.is_tmemrd,
                                  ce.is_load, ce.is_store, ce.is_shared};
    end
    endgenerate

    // The record's reservation class, validity-gated. Read TWICE, one cycle
    // apart, off the same derived fact: by the ELIG rank (where the record is
    // A) and by the SELECT rank's guards (where the same fact describes B).
    logic [RC_N-1:0] if_res;
    assign if_res = act ? rec_res_cls : {RC_N{1'b0}};

    // The five bitmap refuse tests for the ELIG rank: the committed bit at
    // this unit's own offset — a flop output at a compile-time constant index
    // — ORed with record A's collision term, one AND-OR against the constant
    // P2M_* class-pair masks (a candidate evaluated now collides with a
    // record evaluated TWO cycles ago exactly when that record's offset is
    // two larger). At the shipped offsets every P2M mask is zero and the
    // terms vanish at elaboration.
    logic bm_alu, bm_mul, bm_sfu, bm_div, bm_shld;
    assign bm_alu  = bitmap_q[OI_ALU]  || (|(if_res & P2M_ALU));
    assign bm_mul  = bitmap_q[OI_MUL]  || (|(if_res & P2M_MUL));
    assign bm_sfu  = bitmap_q[OI_SFU]  || (|(if_res & P2M_SFU));
    assign bm_div  = bitmap_q[OI_DIV]  || (|(if_res & P2M_DIV));
    assign bm_shld = bitmap_q[OI_SHLD] || (|(if_res & P2M_SHLD));

    // The four countdown gates for the ELIG rank. `> 1` is the post-decrement
    // predicate, and the depth-2 bypass covers the two cycles between an
    // evaluation and its arming.
    logic [UC_N-1:0] cd_a;
    assign cd_a[UC_MUL] = (busy_mul_q > CD_MUL_ONE) || (act && rec_arm[UC_MUL]);
    assign cd_a[UC_SFU] = (busy_sfu_q > CD_SFU_ONE) || (act && rec_arm[UC_SFU]);
    assign cd_a[UC_LST] = (busy_lst_q > CD_LST_ONE) || (act && rec_arm[UC_LST]);
    assign cd_a[UC_DIV] = (busy_div_q > CD_DIV_ONE) || (act && rec_arm[UC_DIV]);

    // Which warp record A names, as a one-hot: the record already holds it
    // that way, so the per-warp bypass terms are an AND, not a compare.
    logic [NUM_WARPS-1:0] if_warp_oh;
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_if_warp
        assign if_warp_oh[gw] = act_w[gw] && wr_sel_oh_q[gw];
    end
    endgenerate

    // =========================================================================
    // The four occupancy gates (§4.3) — ELIG rank, COMMITTED ADDERS ONLY
    // =========================================================================

    // future occupancy = the FIFO's committed depth + everything issued to it
    // that has not reached it yet, and the gate refuses the op that would
    // overflow the cap.
    //
    // THE IN-TRANSIT TERM IS A RUNNING COUNTER, NOT A SUBTRACTION. The sim
    // takes the modular difference of two free-running totals every cycle;
    // doing that here put three cascaded adds and a cap compare at the HEAD of
    // the scan. The same quantity is maintained incrementally instead: it
    // rises when this stage issues to that path and falls when the producer
    // takes one, and the producer's take is detected as a CHANGE in its
    // free-running total (each of these producers admits at most one per
    // cycle, so the delta is 0 or 1 and an inequality is the whole detector).
    //
    // EVERY ADDER READS COMMITTED STATE ONLY, AND EVERY RECORD BIT SELECTS
    // AFTER A COMPARE. Record A's increment is known here as a flop, but
    // feeding it into the in-flight sum serializes a carry chain behind a
    // record decode — so each cap compare is evaluated at three thresholds
    // in parallel and A's bit muxes between them. Record B's increment
    // cannot be known at all (it is decided beside the SELECT that consumes
    // this verdict): the per-entry verdicts below cover it with the
    // module-header margin on hd0 and the exact intra-face fold on hd1, and
    // the SELECT rank reads ONE FLOP — no occupancy selection survives in
    // the pick cone.
    logic [PC_N-1:0] ift_take;
    assign ift_take[PC_LDST] = (st_fifo_pushes_q != st_pushes_r);
    assign ift_take[PC_SMEM] = (sm_completions_q != sm_compl_r);
    assign ift_take[PC_TEN]  = (ten_pushes_q     != ten_pushes_r);
    assign ift_take[PC_CPY]  = (cp_pushes_q      != cp_pushes_r);

    // Record A's derived increment, per path, for the shared-path emptiness
    // test below — a select bit, never an adder input. THE OCCUPANCY VERDICTS
    // DO NOT READ IT: each entry takes record A off the per-warp plane
    // directly (`g_warp`'s verdict block), so the collected record's AND-OR
    // sits on no verdict cone.
    logic [PC_N-1:0] a_inc;
    generate
    for (gk = 0; gk < int'(PC_N); gk++) begin : g_a_inc
        assign a_inc[gk] = act && rec_inc[gk];
    end
    endgenerate

    // KNOWN CONTRACT NOTE, GLOBAL PATH (ledgered, do not compensate here):
    // `st_fifo_count_q` opens an entry at its FIRST BEAT push while
    // `st_fifo_pushes_q` counts at the META push, so a mid-walk entry is
    // counted by both terms and the composed gate is up to ONE ENTRY more
    // conservative than the sim's mid-walk.
    //
    // The shared path's shape differs for a structural reason: `smem_unit`
    // publishes a COMPLETION total, not a push total, so its in-transit term
    // spans the whole path — FIFO entries and the op the unit is serving alike
    // — and the committed depth is already inside it.

    // `value >= c` for a COMPILE-TIME constant `c`, expanded into pure LUT
    // logic instead of a comparator: walking the constant from the top, a bit
    // the constant clears admits everything above it (one OR term against the
    // running equal-prefix AND), and a bit the constant sets extends that
    // AND. No carry propagates, so the verdicts sit one or two levels past
    // the sum rather than on two more chained carries behind it. Both
    // operands are carried at `GE_W`; a narrower path zero-extends, and those
    // positions vanish because the constant is zero there. `c == 0` is
    // constantly true, which is how a cap smaller than the threshold's offset
    // keeps giving the "always full" verdict.
    function automatic logic ge_const(input logic [GE_W-1:0] value,
                                      input logic [GE_W-1:0] c);
        logic eq;
        logic hit;
        begin
            eq  = 1'b1;
            hit = 1'b0;
            for (int unsigned i = GE_W; i > 0; i--) begin
                if (c[i-1]) begin
                    eq = eq && value[i-1];
                end else begin
                    hit = hit || (eq && value[i-1]);
                end
            end
            ge_const = hit || eq;
        end
    endfunction

    // The cap compares, at three thresholds — "the path is full for a
    // candidate on top of k more in-flight ops" for k = 0, 1, 2 — all three
    // reading the committed terms in parallel. ONE SUM PER PATH, at that
    // path's own width, and the three verdicts are CONSTANT COMPARES on it:
    // `base + k + 1 > cap` is `base >= cap - k`, so no threshold offset ever
    // becomes a second carry chain behind the first. `cp_full_q` is the
    // producer's own verdict, ORed in as belt and braces: implied by the
    // arithmetic at a matched COPY_FIFO_DEPTH, and still correct if the
    // parameter ever drifts.
    //
    // occ_full_k, k = 1..3: "full for a candidate on top of k - 1 more
    // in-flight ops" (base + k > cap) — COMMITTED verdicts, nothing of either
    // in-flight record in them. Record A's take selects between them PER
    // ENTRY in `g_warp`'s verdict block: the entry's own path class is early,
    // so "A takes this entry's class" is one AND-OR of the record's warp
    // one-hot against a warp-local plane bit, and that single late bit picks
    // between two ready verdicts. The module-header margin is one threshold
    // up; hd1 folds hd0's own class in the same way and stays exact.
    logic [PC_N-1:0] occ_full_1;
    logic [PC_N-1:0] occ_full_2;
    logic [PC_N-1:0] occ_full_3;
    generate
    for (gk = 0; gk < int'(PC_N); gk++) begin : g_occ
        localparam int CAPK = (gk == int'(PC_LDST)) ? int'(OCC_CAP_LDST)
                            : (gk == int'(PC_SMEM)) ? int'(OCC_CAP_SMEM)
                            : (gk == int'(PC_TEN))  ? int'(OCC_CAP_TEN)
                                                    : int'(OCC_CAP_CPY);
        localparam int unsigned OCWK = (gk == int'(PC_LDST)) ? OCW_LDST
                                     : (gk == int'(PC_SMEM)) ? OCW_SMEM
                                     : (gk == int'(PC_TEN))  ? OCW_TEN
                                                             : OCW_CPY;
        // cap - k, clamped at zero: a cap smaller than the offset makes the
        // verdict constantly true.
        localparam logic [GE_W-1:0] TC1 = (CAPK     <= 0) ? {GE_W{1'b0}} : GE_W'(CAPK);
        localparam logic [GE_W-1:0] TC2 = (CAPK - 1 <= 0) ? {GE_W{1'b0}} : GE_W'(CAPK - 1);
        localparam logic [GE_W-1:0] TC3 = (CAPK - 2 <= 0) ? {GE_W{1'b0}} : GE_W'(CAPK - 2);

        // What the producer publishes, at this path's width.
        logic [OCWK-1:0] pub;
        if (gk == int'(PC_LDST)) begin : g_pub_ldst
            assign pub = {{(OCWK-LST_SZ_W){1'b0}}, st_fifo_count_q};
        end else if (gk == int'(PC_TEN)) begin : g_pub_ten
            assign pub = {{(OCWK-TEN_SZ_W){1'b0}}, ten_size_q};
        end else if (gk == int'(PC_CPY)) begin : g_pub_cpy
            assign pub = {{(OCWK-CPY_SZ_W){1'b0}}, cp_size_q};
        end else begin : g_pub_smem
            assign pub = '0;
        end

        // In-transit weight above this path's width is unreachable (the bound
        // at `OCC_CAP_*`). Folding it in costs one OR of flop bits and makes
        // the narrowing self-guarding: were the bound ever broken, the gate
        // reports FULL, which is the safe direction.
        logic ift_hi;
        if (OCWK < IFT_W) begin : g_ift_hi
            assign ift_hi = |ift_q[gk][IFT_W-1:OCWK];
        end else begin : g_ift_flat
            assign ift_hi = 1'b0;
        end

        logic [OCWK-1:0] pop;
        logic [GE_W-1:0] pop_x;
        assign pop = pub + ift_q[gk][OCWK-1:0];
        always_comb begin
            pop_x            = '0;
            pop_x[OCWK-1:0]  = pop;
        end

        logic extra;
        logic gt1, gt2, gt3;
        assign extra = ift_hi || ((gk == int'(PC_CPY)) ? cp_full_q : 1'b0);
        assign gt1 = ge_const(pop_x, TC1);
        assign gt2 = ge_const(pop_x, TC2);
        assign gt3 = ge_const(pop_x, TC3);
        assign occ_full_1[gk] = extra || gt1;
        assign occ_full_2[gk] = extra || gt2;
        assign occ_full_3[gk] = extra || gt3;
    end
    endgenerate

    // The shared path is empty iff nothing this stage issued to it is still
    // in flight — the same running counter the occupancy gate reads, with
    // record A's increment applied as an AND after the zero test rather than
    // inside an adder (a count plus one is never zero, so "empty with A
    // folded in" is exactly "committed-empty and A did not take the path").
    logic smem_path_empty_a;
    assign smem_path_empty_a = (ift_q[PC_SMEM] == '0) && !a_inc[PC_SMEM];

    // =========================================================================
    // The SHLD reserved-writeback predicate (§4.3, §4.7) — ELIG rank
    // =========================================================================

    // THE PREDICTOR IS A COUNTDOWN, NOT AN ABSOLUTE DEADLINE COMPARE. §4.3's
    // predicate `this load's pop lands no earlier than the predecessor's
    // writeback frees the unit` was a 16-bit add and a 16-bit modular subtract
    // at the head of the scan. Carried as CYCLES REMAINING instead —
    // decremented once per non-frozen cycle, saturating at zero — the same
    // predicate is a compare against a constant on a counter no wider than the
    // reservation distance. The absolute deadline survives only where it is
    // genuinely needed: the ACT rank's `swb_deadline_q` stamp.
    logic pred_ok;
    assign pred_ok = pred_valid_q && (pred_cd_q <= PRED_CD_POP);

    // Record A's effect on the predictor: a reservation it takes arms the
    // predictor at this cycle's edge, an unreserved shared op invalidates it.
    // Both are the ACT rank's own decisions, read here.
    logic if_shld_res;
    logic if_shared_unres;
    assign if_shld_res     = act && rec_res_cls[RC_SHLD];
    assign if_shared_unres = act && rec_inc[PC_SMEM] && !rec_res_cls[RC_SHLD];

    // A reservation taken at this cycle's edge sets the countdown to the full
    // reserved distance, which is strictly greater than the predicate's
    // constant, so the bypassed predicate is FALSE — the successor cannot ride
    // a prediction made this same cycle. An in-flight unreserved shared op
    // likewise invalidates.
    logic pred_ok_a;
    assign pred_ok_a = (if_shld_res || if_shared_unres) ? 1'b0 : pred_ok;

    logic smem_path_ok_a_d;
    assign smem_path_ok_a_d = smem_path_empty_a || pred_ok_a;

    // =========================================================================
    // The §5.7 shared-store RAW predicate (§4.3, §5.7) — ELIG rank
    // =========================================================================
    //
    // §5.7 GRANTS that a warp's staging `SHST`s are visible to its own later
    // `TMMA`/`TMEMLD` operand fetch, and names the synthesized scheduler as the
    // place that guarantees it. This is that guarantee: a candidate of the
    // scratchpad-reading tensor class is ineligible until the shared-memory
    // store path is EMPTY and nothing this stage issued to that path is still
    // in transit toward it.
    //
    // TWO TERMS, AND NEITHER ALONE IS SOUND.
    //   `sm_store_path_quiescent_q` is `smem_unit`'s committed-state answer for
    //   THIS cycle (a zero-logic function of its own registers — no
    //   combinational path from its inputs, so reading it live is not a wire
    //   race). It covers the tail nothing else can see: an op the unit has
    //   already counted complete whose bank write is still walking `wr_pipe_q`.
    //   What it CANNOT see is an op that has issued but not yet reached it —
    //   an `SHST` needs the dispatch face, the AGU walk and the FIFO push
    //   before it is anywhere in this pin's view, and during that window the
    //   pin reads QUIESCENT while the store is still on its way. That window is
    //   the whole hazard, and a gate on the pin alone would be
    //   stale-PERMISSIVE across it.
    //
    //   `ift_q[PC_SMEM]` closes exactly that window. It is this stage's own
    //   running count of shared ops issued and not yet completed at
    //   `smem_unit`, so it rises at the ACT edge — before the op has moved
    //   anywhere — and falls only on a change in the unit's completion total.
    //   Nothing can enter the store path that this stage did not put there, so
    //   "the count is zero" is exactly "nothing is on its way".
    //
    // WHY THE PAIR IS COMPLETE OVER THE PREDECESSOR SET. A candidate evaluated
    // at ELIG cycle E acts at E+2. `ift_q` read at E covers every shared op
    // whose ACT was at or before E-1; `!a_inc[PC_SMEM]` covers record A, whose
    // ACT is E; and the SELECT-rank correction below covers record B, whose ACT
    // is E+1 — and one warp CAN issue on consecutive cycles, so B may be this
    // warp's own last staging store. Together they span every op that acts
    // strictly before the candidate, which is every program-order predecessor
    // the candidate has.
    //
    // WHY THE ONE CYCLE OF STALENESS IS CONSERVATIVE. The quiescence pin is
    // read HERE, at E, for a verdict consumed at E+1. Read late it can only be
    // wrong in one direction: a path that is quiescent at E and non-quiescent
    // at E+1 requires a store to have entered it between the two, and that
    // store's op must have acted at or before E — which the `ift_q`/`a_inc`
    // terms have already refused. The other direction (non-quiescent at E,
    // quiescent at E+1) costs the candidate one issue slot and nothing else.
    //
    // The predicate is SM-GLOBAL and therefore stricter than §5.7 demands: it
    // waits on every warp's shared traffic, not just the candidate's own. That
    // is conservative in the safe direction, and it is the same wire the §4.9
    // barrier release reads (through a one-cycle sample of its own, argued at
    // the release), so the obligation costs no new producer face.
    logic tsmem_ok_a_d;
    assign tsmem_ok_a_d = smem_path_empty_a && sm_store_path_quiescent_q;

    // =========================================================================
    // Per-warp, per-entry eligibility — THE ELIG RANK
    // =========================================================================

    // Everything below is evaluated for BOTH face entries of every warp. The
    // four LIVE terms (active, barrier, shadow, TMEMRD parity) are deliberately
    // NOT here — they belong to the SELECT rank, where they are read at the
    // cycle they govern (module header).
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_blk_d;      // blocked, registered set
    logic [NUM_WARPS-1:0][FACE_D-1:0][issue_pkg::OUTCOME_W-1:0] ev_outc_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0][RC4_N-1:0] ev_res4_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0][UC_N-1:0]  ev_unit_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0][PC_N-1:0]  ev_path_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_occ_d;      // occupancy-refused
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_sld_d;      // reservable-shape SHLD
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_tmemrd_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_tsmem_d;    // TMMA/TMEMLD (§5.7 gate)
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_par_d;      // its resolved row parity
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_dispatch_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_set_arm_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0][DEST_W-1:0] ev_rd_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_linc_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_fault_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_fault_inv_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_barrier_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_gbarrier_d;  // the §4.9.1 twin
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_shadow_set_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_valid_d;

    // THE COMMITTED-ELIGIBLE BIT: every per-entry pass condition the SELECT
    // rank's conjunction asks of COMMITTED state, ANDed here where each term
    // is already resolved — validity, the structural verdict, the occupancy
    // verdict, the §5.7 gate's record-B-independent half, and (entry 1 only)
    // the four intra-face bypass refusals, which apply exactly when the live
    // entry is hd1. The SELECT rank then reads ONE flop per warp where it
    // read six, and its conjunction is the live plane terms, this bit and one
    // record-B correction.
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_ok_d;

    // The intra-face same-warp bypass: hd1 evaluated against hd0's own
    // effects. When record B pops warp w, B IS w's hd0 and the candidate IS
    // w's hd1 — both entries of the same face at the same ELIG cycle — so the
    // comparison that would otherwise need B's register is a purely local one.
    //
    // THE FOUR TERMS ARE CARRIED SEPARATELY, NOT MERGED. They stand at four
    // different positions in §4.3's gate order and each has its own diagnostic
    // code; folding them into one bit made every one of them report
    // ISO_SCOREBOARD, which is a false divergence against the sim's
    // `current_diagnostics()` at L2 replay and L3 lockstep even though the
    // hold itself is correct. Observability is a contract here, not a comment.
    logic [NUM_WARPS-1:0] sw_raw_d;
    logic [NUM_WARPS-1:0] sw_twait_d;
    logic [NUM_WARPS-1:0] sw_cpwait_d;
    logic [NUM_WARPS-1:0] sw_lsu_d;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_warp
        // ---- the per-warp counters and record A's increment ----------------
        // Warp-LOCAL record-A terms read the per-warp PLANE, not the derived
        // AND-OR: under `if_warp_oh[gw]` the record's fact for this warp IS
        // `lvr_*_q[gw]` — the same three-flop AND the pre-split record read.
        // The increment is NEVER pre-added, and it never enters a carry chain
        // either: every threshold test below compares the COMMITTED counter
        // against its threshold and applies `inc_*` at the closing OR. Both
        // compare operands are early — a flop and an instruction-buffer face
        // field — while `inc_*` carries this cycle's `run` through
        // `if_warp_oh`, so a chain behind it would be a chain behind the
        // whole record decode.
        logic inc_ten;
        logic inc_cpy;
        logic inc_lsu;
        assign inc_ten = if_warp_oh[gw] && lvr_inc_q[gw][PC_TEN];
        assign inc_cpy = if_warp_oh[gw] && lvr_inc_q[gw][PC_CPY];
        assign inc_lsu = if_warp_oh[gw] && lvr_linc_q[gw];
        logic [CNT_W-1:0] cnt_ten;
        logic [CNT_W-1:0] cnt_cpy;
        logic [CNT_W-1:0] cnt_lsu;
        assign cnt_ten = outstanding_tensor_q[gw];
        assign cnt_cpy = outstanding_copy_q[gw];
        assign cnt_lsu = outstanding_lsu_q[gw];

        // hd0's own contributions, needed by hd1's intra-face bypass.
        logic          h0_set_arm;
        logic [DEST_W-1:0] h0_rd;
        logic          h0_inc_ten;
        logic          h0_inc_cpy;
        logic          h0_linc;
        logic          h0_tmembase;
        // Only the LOW BIT of hd0's immediate can reach hd1, and only through
        // the row-parity term: a TMEMBASE's base value matters to hd1 solely
        // as the parity of the row it will resolve.
        logic          h0_tbimm0;

        for (gk = 0; gk < int'(FACE_D); gk++) begin : g_ent
            // This entry, as a scalar struct.
            issue_pkg::ib_entry_t e;
            assign e = ent_face[gw][gk];

            // Fields no gate reads on the ELIG side. `predicted_taken`
            // reconstructs the §4.2 prediction at RESOLVE (the ALU's, out of
            // `op[7]`); `is_ecall` gates nothing because ECALL dispatches like
            // any SYSTEM op and retires on the `deact_*` face; `is_cpshape`
            // gates nothing because CPSHAPE dispatches to the ALU and its
            // shape write is dispatch-side (§2.7.1; module header);
            // `is_setrpc` is read on the ACT rank alone, where the §2.6 arm
            // face is driven, and gates nothing here — SETRPC is an ordinary
            // ALU op that never enters the branch shadow. `pc`,
            // `op`, `rs1`, `rs2` and `imm`'s upper bits ride the bundle out of
            // the CAPTURED copy in the ACT rank, never from here.
            assign unused_ent_bits[gw][gk] = e.predicted_taken ^ e.is_ecall
                                           ^ e.is_cpshape ^ e.is_setrpc
                                           ^ (^e.pc) ^ (^e.op)
                                           ^ (^e.imm[31:12]);

            // §4.7's x0 rule: an op with no rd, or rd == x0, writes nothing,
            // reserves no bitmap slot and marks no pending bit.
            logic wb;
            assign wb = e.has_rd && (e.rd != {DEST_W{1'b0}});

            // §2.4/§5.2: direction and path are separate decoded facts, so a
            // GLOBAL op is exactly "a memory op that is not shared".
            logic glob;
            assign glob = (e.is_load || e.is_store) && !e.is_shared;

            // The issue-consumed set (§2.5, §2.7.3, §4.8.1, §4.9). Gating the
            // structural block on this is equivalent to the un-split machine's
            // dispatch-unit dispatch — its SYSTEM ops pass every structural
            // gate vacuously and INVALID names no unit — and is additionally
            // robust to whatever `unit` decode puts on an INVALID.
            logic consumed;
            logic dispatch;
            assign consumed = e.is_barrier || e.is_gbarrier
                           || e.is_twait
                           || e.is_cpwait  || e.is_tmembase
                           || e.is_ebreak  || e.is_invalid;
            assign dispatch = !consumed;

            // §8's fully-inactive-GLOBAL-LOAD pending suppression — decided
            // HERE, fired by the ACT rank, and read by the RAW/WAW bypass from
            // the same bit, so gate and effect cannot disagree. Such a load's
            // only completion is the coalescer's entry-retire (§5.2), which
            // names a warp and carries no destination, so a bit set for it
            // would never clear and the warp would wedge on its own next
            // RAW/WAW read. The scope is not generalized: every other unit
            // presents its writeback regardless of the mask, so suppressing
            // there would let the inactive op's own `cmt_*` clear release a
            // LATER same-rd writer's bit early.
            logic inactive_gload;
            assign inactive_gload = e.is_load && !e.is_shared
                                 && (mask_q[gw] == {LANES{1'b0}});

            assign ev_valid_d[gw][gk]      = ent_valid[gw][gk];
            assign ev_dispatch_d[gw][gk]   = dispatch;
            assign ev_rd_d[gw][gk]         = e.rd;
            assign ev_set_arm_d[gw][gk]    = dispatch && wb && !inactive_gload;
            assign ev_barrier_d[gw][gk]    = e.is_barrier;
            assign ev_gbarrier_d[gw][gk]   = e.is_gbarrier;
            assign ev_shadow_set_d[gw][gk] = dispatch && e.shadow_setting;
            assign ev_fault_d[gw][gk]      = e.is_ebreak || e.is_invalid;
            assign ev_fault_inv_d[gw][gk]  = e.is_invalid;
            assign ev_tmemrd_d[gw][gk]     = e.is_tmemrd;
            // §5.7's RAW gate class: the two tensor ops that STREAM THEIR
            // OPERANDS OUT OF THE SCRATCHPAD. `is_tensor_writer` is the
            // three-op FIFO class, and TMEMZ is the member that reads no
            // shared memory at all (it writes a zero row), so it is excluded
            // here — gating it would cost issue slots for no ordering.
            // TMEMRD is not in the class either: it reads TMEM, never SMEM.
            assign ev_tsmem_d[gw][gk]      = e.is_tensor_writer
                                  && (e.op[1:0] != dispatch_pkg::TN_OP_TMEMZ);

            // Act-rank arming / accounting classes.
            logic is_ldst;
            assign is_ldst = dispatch && (e.unit == dispatch_pkg::UNIT_LDST);
            assign ev_path_d[gw][gk][PC_LDST] = is_ldst && !e.is_shared;
            assign ev_path_d[gw][gk][PC_SMEM] = is_ldst && e.is_shared;
            assign ev_path_d[gw][gk][PC_TEN]  = dispatch && e.is_tensor_writer;
            assign ev_path_d[gw][gk][PC_CPY]  = dispatch && e.is_cpasync;
            assign ev_linc_d[gw][gk]          = is_ldst && glob;
            assign ev_unit_d[gw][gk][UC_LST]  = is_ldst;
            assign ev_unit_d[gw][gk][UC_MUL]  = dispatch
                                     && (e.unit == dispatch_pkg::UNIT_MULTIPLY);
            assign ev_unit_d[gw][gk][UC_SFU]  = dispatch
                                     && (e.unit == dispatch_pkg::UNIT_SFU);
            assign ev_unit_d[gw][gk][UC_DIV]  = dispatch
                                     && (e.unit == dispatch_pkg::UNIT_DIVIDE);

            // The four ELIG-resolvable reservation classes: this candidate's
            // §4.7 slot when it writes back. Global LDST loads/stores, tensor
            // writers, CPASYNC, the issue-consumed arms and every x0/no-rd op
            // reserve nothing; SHLD's class is the SELECT rank's, because it
            // depends on the predictor.
            always_comb begin
                ev_res4_d[gw][gk] = {RC4_N{1'b0}};
                if (dispatch && wb) begin
                    case (e.unit)
                        dispatch_pkg::UNIT_ALU:      ev_res4_d[gw][gk][RC_ALU] = 1'b1;
                        dispatch_pkg::UNIT_MULTIPLY: ev_res4_d[gw][gk][RC_MUL] = 1'b1;
                        dispatch_pkg::UNIT_SFU:      ev_res4_d[gw][gk][RC_SFU] = 1'b1;
                        dispatch_pkg::UNIT_DIVIDE:   ev_res4_d[gw][gk][RC_DIV] = 1'b1;
                        default:                     ev_res4_d[gw][gk] = {RC4_N{1'b0}};
                    endcase
                end
            end

            // A shared LOAD that writes back has the RESERVABLE SHAPE; whether
            // it may actually reserve additionally needs the path predicate,
            // which record B can flip, so that conjunction is the SELECT
            // rank's. Stores and x0 loads occupy the unit but never reserve.
            assign ev_sld_d[gw][gk] = e.is_shared && e.is_load && wb;

            // §2.2/§7.1 resolves a TMEM row as (base + imm) wrapped ONCE to 12
            // bits, but the only thing the scan wants of it is the row's
            // PARITY — and the low bit of a sum is the XOR of its operands'
            // low bits, so the scan needs no adder at all. The ACT rank forms
            // the full row for the sideband, where it is one adder rather than
            // sixteen. hd1's base is hd0's immediate whenever hd0 is the
            // TMEMBASE that precedes it in program order (the depth-2 bypass's
            // TMEM-base term).
            // `tb_base_bit` is the A-corrected view of this warp's base low
            // bit: the record's TMEMBASE, still an ACT-cycle write away from
            // `tmem_base_q`, is bypassed in per warp off the captured face.
            logic base_bit;
            if (gk == 0) begin : g_par0
                assign base_bit = tb_base_bit[gw];
            end else begin : g_par1
                assign base_bit = h0_tmembase ? h0_tbimm0 : tb_base_bit[gw];
            end
            assign ev_par_d[gw][gk] = base_bit ^ e.imm[0];

            // ---- the registered gate terms, in scan order ------------------
            // RAW on both source fields plus WAW on the destination (§4.3,
            // §8), with record A's set bypassed in. Both source fields are
            // read unconditionally — decode's x0 contract (module header) is
            // what makes that safe, and bit 0 of every pending word is a
            // constant zero. TMMA's rd-as-source already rides `rs2` (a
            // decode-side field mux, §4.4), so it needs no special case here.
            //
            // THE COMMITTED HALF IS A FLOP READ, NOT A PLANE INDEX. `pd`
            // stands for `pending(E-1) & ~clr(E-1)` at each of the three
            // fields — the buffer maintained it beside the entry — and
            // `set_prev_*_q` is the set the scoreboard applied at the E-1 -> E
            // edge. Their OR is exactly `pending(E)[field]`: §8 commits
            // CLEAR-THEN-SET, so a bit set and cleared on one edge ends SET,
            // and an OR of "cleared committed value" with "the set" reproduces
            // that resolution term for term. The record-A bypass below is
            // unchanged and still supplies set(E) for the E+1 view.
            logic [PEND_W-1:0] pd;
            logic sp_w;
            logic hit_rs1;
            logic hit_rs2;
            logic hit_rd;
            assign pd   = ent_pend[gw][gk];
            assign sp_w = set_prev_oh_q[gw];
            assign hit_rs1 = pd[P_RS1]
                          || (sp_w && (set_prev_rd_q[gw] == e.rs1));
            assign hit_rs2 = pd[P_RS2]
                          || (sp_w && (set_prev_rd_q[gw] == e.rs2));
            assign hit_rd  = pd[P_RD]
                          || (sp_w && (set_prev_rd_q[gw] == e.rd));
            logic g_sb;
            assign g_sb = hit_rs1
                       || hit_rs2
                       || (wb && hit_rd)
                       || (if_warp_oh[gw] && lvr_set_arm_q[gw]
                           && ((lvr_rd_q[gw] == e.rs1) || (lvr_rd_q[gw] == e.rs2)
                               || (wb && (lvr_rd_q[gw] == e.rd))));

            // §2.5/§2.7.3: held while the warp's own counter is STRICTLY
            // greater than the unsigned 12-bit threshold; imm == 0 is the full
            // drain. `count + inc > imm` is `(count > imm) || (inc && count ==
            // imm)`, which puts one magnitude compare of the counter against
            // the immediate ahead of the increment instead of a chain behind
            // it. The counter is narrower than the immediate, so the compare
            // is the counter's width under a zero test on the immediate's
            // high bits; at imm == 0 the pair reduces to `count != 0 || inc`,
            // the full drain.
            logic imm_hi_z;
            logic [CNT_W-1:0] imm_lo;
            assign imm_hi_z = (e.imm[11:CNT_W] == '0);
            assign imm_lo   = e.imm[CNT_W-1:0];
            logic th_ten_gt;
            logic th_ten_eq;
            logic th_cpy_gt;
            logic th_cpy_eq;
            assign th_ten_gt = imm_hi_z && (cnt_ten > imm_lo);
            assign th_ten_eq = imm_hi_z && (cnt_ten == imm_lo);
            assign th_cpy_gt = imm_hi_z && (cnt_cpy > imm_lo);
            assign th_cpy_eq = imm_hi_z && (cnt_cpy == imm_lo);
            logic g_twait;
            logic g_cpwait;
            assign g_twait  = e.is_twait
                           && (th_ten_gt || (inc_ten && th_ten_eq));
            assign g_cpwait = e.is_cpwait
                           && (th_cpy_gt || (inc_cpy && th_cpy_eq));

            // §5.2.1's per-warp budget, `count + inc >= GATHER_ENTRIES`, is
            // the same shape against a constant: `count >= G`, or `count ==
            // G - 1` with the increment. Both compares collapse at
            // elaboration where the threshold leaves the counter's range.
            logic th_lsu;
            assign th_lsu = LB0_TRUE
                         || (LB0_GE && (cnt_lsu >= GC_G))
                         || (inc_lsu && LB0_EQ && (cnt_lsu == GC_G1));

            // The per-unit structural gate, MINUS the terms record B can flip
            // (the countdowns, the four occupancy verdicts and the SHLD
            // deferral) — those are re-applied in the SELECT rank from
            // registered class bits, which is what keeps their arithmetic
            // here and their correction there.
            logic g_struct;
            logic [issue_pkg::OUTCOME_W-1:0] o_struct;
            always_comb begin
                g_struct = 1'b0;
                o_struct = issue_pkg::ISO_UNIT_BUSY_ALU;
                if (!consumed) begin
                    case (e.unit)
                        dispatch_pkg::UNIT_LDST: begin
                            o_struct = issue_pkg::ISO_UNIT_BUSY_LDST;
                            if (cd_a[UC_LST]) begin
                                // (1) The addr-gen slot holds one op of EITHER
                                // path and `accept()` overwrites it, so the
                                // cadence is shared by global and shared ops.
                                g_struct = 1'b1;
                            end else if (glob && (GATHER_ENTRIES != 0)
                                         && th_lsu) begin
                                // (1b) The warp's own §5.2.1 memory budget,
                                // not the unit: held here so the successor
                                // blocks only its own warp.
                                g_struct = 1'b1;
                                o_struct = issue_pkg::ISO_LSU_OUTSTANDING;
                            end
                        end
                        dispatch_pkg::UNIT_DIVIDE: begin
                            o_struct = issue_pkg::ISO_UNIT_BUSY_DIVIDE;
                            // The data-dependent occupancy is polled
                            // (`dv_busy_q`); the travel window covers the
                            // cycles before that poll is observable. Then the
                            // worst-case reserved slot.
                            if (dv_busy_q || cd_a[UC_DIV]) begin
                                g_struct = 1'b1;
                            end else if (wb && bm_div) begin
                                g_struct = 1'b1;
                            end
                        end
                        dispatch_pkg::UNIT_TENSOR: begin
                            // Off-arbiter (§4.6.1/§4.7): no countdown, no slot
                            // — occupancy is the whole backpressure, and it is
                            // the SELECT rank's.
                            o_struct = issue_pkg::ISO_UNIT_BUSY_TENSOR;
                        end
                        dispatch_pkg::UNIT_COPY: begin
                            // Off-arbiter (§4.6.2/§4.7), same shape.
                            o_struct = issue_pkg::ISO_UNIT_BUSY_COPY;
                        end
                        dispatch_pkg::UNIT_MULTIPLY: begin
                            o_struct = issue_pkg::ISO_UNIT_BUSY_MULTIPLY;
                            if (cd_a[UC_MUL]) begin
                                g_struct = 1'b1;
                            end else if (wb && bm_mul) begin
                                g_struct = 1'b1;
                            end
                        end
                        dispatch_pkg::UNIT_SFU: begin
                            o_struct = issue_pkg::ISO_UNIT_BUSY_SFU;
                            if (cd_a[UC_SFU]) begin
                                g_struct = 1'b1;
                            end else if (wb && bm_sfu) begin
                                g_struct = 1'b1;
                            end
                        end
                        dispatch_pkg::UNIT_ALU: begin
                            // Fully pipelined: no input-side structural gate
                            // at all (§4.3), only the writeback bitmap.
                            o_struct = issue_pkg::ISO_UNIT_BUSY_ALU;
                            g_struct = wb && bm_alu;
                        end
                        default: begin
                            // UNIT_SYSTEM — the dispatched ECALL. No countdown
                            // and no §4.7 offset; decode's has_rd = 0 contract
                            // is what makes the absent reservation correct.
                            g_struct = 1'b0;
                        end
                    endcase
                end
            end

            // The registered half of the conjunction, first blocking gate
            // wins. The live half (active / barrier / shadow / parity) and the
            // record-B corrections are applied in the SELECT rank at the
            // positions their gates occupy in the sim's order.
            always_comb begin
                ev_blk_d[gw][gk] = 1'b1;
                if (g_sb) begin
                    ev_outc_d[gw][gk] = issue_pkg::ISO_SCOREBOARD;
                end else if (g_twait) begin
                    ev_outc_d[gw][gk] = issue_pkg::ISO_AT_TWAIT;
                end else if (g_cpwait) begin
                    ev_outc_d[gw][gk] = issue_pkg::ISO_AT_CPWAIT;
                end else if (g_struct) begin
                    ev_outc_d[gw][gk] = o_struct;
                end else begin
                    ev_outc_d[gw][gk] = o_struct;
                    ev_blk_d[gw][gk]  = 1'b0;
                end
            end

            // hd0's contributions, exported to hd1's intra-face bypass.
            if (gk == 0) begin : g_h0
                assign h0_set_arm  = ev_set_arm_d[gw][0];
                assign h0_rd       = e.rd;
                assign h0_inc_ten  = ev_path_d[gw][0][PC_TEN];
                assign h0_inc_cpy  = ev_path_d[gw][0][PC_CPY];
                assign h0_linc     = ev_linc_d[gw][0];
                assign h0_tmembase = e.is_tmembase;
                assign h0_tbimm0   = e.imm[0];
            end
        end

        // ---- the per-entry occupancy verdicts (§4.3) -----------------------
        // Each verdict is "base + (the takes this entry cannot see) + 1 > cap"
        // at the entry's own path class. hd0's verdict is consumed only when
        // the concurrent decision named ANOTHER warp (or none): record A's
        // take plus one op of HEADROOM for the unseen concurrent take — the
        // module-header margin. hd1's is consumed only when that decision
        // popped THIS warp — the concurrent winner then IS hd0, whose path
        // class is right here — so hd1 counts hd0's take exactly when hd0
        // claims the same path, and is exact.
        //
        // RECORD A'S TAKE IS A PER-ENTRY SELECT, ONE AND-OR DEEP. `oc_p{2,3}`
        // are this entry's class against the three committed thresholds
        // (early: entry flags and flops). `oc_inc` — "A takes this entry's
        // class" — is the record's warp one-hot against the warp-local plane
        // bit `|(class & lvr_inc_q[w])` (early too); the collected `rec_inc`
        // never enters this cone. The one late bit picks between two ready
        // verdicts. The path-class vector is one-hot or zero (one unit per
        // entry), which is what makes the select exact. Registered, so the
        // SELECT rank reads one flop per warp.
        logic              oc_p1_h1;   // hd1 only: hd0 never reads k = 1
        logic [FACE_D-1:0] oc_p2;
        logic [FACE_D-1:0] oc_p3;
        logic [FACE_D-1:0] oc_inc;
        always_comb begin
            oc_p1_h1 = |(ev_path_d[gw][1] & occ_full_1);
            for (int unsigned e = 0; e < FACE_D; e++) begin
                oc_p2[e]  = |(ev_path_d[gw][e] & occ_full_2);
                oc_p3[e]  = |(ev_path_d[gw][e] & occ_full_3);
                oc_inc[e] = 1'b0;
                for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                    oc_inc[e] = oc_inc[e]
                             || (if_warp_oh[w]
                                 && (|(ev_path_d[gw][e] & lvr_inc_q[w])));
                end
            end
        end
        // hd1 with hd0's own take folded in: same class, one threshold up.
        logic oc_same;
        logic oc_hi1;
        logic oc_lo1;
        assign oc_same = |(ev_path_d[gw][0] & ev_path_d[gw][1]);
        assign oc_hi1  = oc_same ? oc_p3[1] : oc_p2[1];
        assign oc_lo1  = oc_same ? oc_p2[1] : oc_p1_h1;
        assign ev_occ_d[gw][0] = oc_inc[0] ? oc_p3[0] : oc_p2[0];
        assign ev_occ_d[gw][1] = oc_inc[1] ? oc_hi1   : oc_lo1;

        // ---- the intra-face same-warp bypass (record B) --------------------
        // hd1 read against hd0's own effects: hd0 is exactly the instruction
        // record B carries whenever B popped this warp, so this is the
        // depth-2 bypass's same-warp half, resolved a rank early and for one
        // AND at the point of use.
        issue_pkg::ib_entry_t e1;
        assign e1 = ent_face[gw][1];
        // This view of hd1 exists ONLY for the intra-face bypass, which reads
        // the source fields, the destination, the two counter classes and the
        // memory classification; every other field of hd1 is read by its own
        // `g_ent[1]` instance above. Sunk rather than waived.
        logic unused_e1_sink;
        assign unused_e1_sink = ^{e1.pc, e1.op, e1.unit, e1.predicted_taken,
                                  e1.is_barrier, e1.is_gbarrier,
                                  e1.is_cpwait, e1.is_tmembase,
                                  e1.is_ebreak, e1.is_invalid, e1.is_ecall,
                                  e1.shadow_setting, e1.is_tensor_writer,
                                  e1.is_cpasync, e1.is_cpshape, e1.is_setrpc,
                                  e1.is_tmemrd,
                                  e1.imm[31:12]};
        logic h1_wb;
        assign h1_wb = e1.has_rd && (e1.rd != {DEST_W{1'b0}});
        logic h1_glob;
        assign h1_glob = (e1.is_load || e1.is_store) && !e1.is_shared
                      && (e1.unit == dispatch_pkg::UNIT_LDST);

        logic sw_raw;
        assign sw_raw = h0_set_arm
                     && ((h0_rd == e1.rs1) || (h0_rd == e1.rs2)
                         || (h1_wb && (h0_rd == e1.rd)));

        // hd0's own +1 folded into the threshold, still with nothing late in
        // a chain: `count + inc + 1 > imm` is `count + inc >= imm`, which is
        // `(count >= imm) || (inc && count == imm - 1)`. `imm - 1` is
        // arithmetic on the entry field alone, so it is as early as the
        // immediate itself, and it is exact at imm == 0 — the 12-bit
        // decrement wraps to all-ones, whose high bits are nonzero, so the
        // equality term never fires and `count >= 0` carries the
        // constantly-true edge the full drain needs.
        logic [11:0] h1_imm;
        logic [11:0] h1_imm_m1;
        assign h1_imm    = e1.imm[11:0];
        assign h1_imm_m1 = h1_imm - 12'd1;
        logic h1_hi_z;
        logic h1_m1_hi_z;
        assign h1_hi_z    = (h1_imm[11:CNT_W]    == '0);
        assign h1_m1_hi_z = (h1_imm_m1[11:CNT_W] == '0);
        logic t1_ten_ge;
        logic t1_ten_em1;
        logic t1_cpy_ge;
        logic t1_cpy_em1;
        assign t1_ten_ge  = h1_hi_z    && (cnt_ten >= h1_imm[CNT_W-1:0]);
        assign t1_ten_em1 = h1_m1_hi_z && (cnt_ten == h1_imm_m1[CNT_W-1:0]);
        assign t1_cpy_ge  = h1_hi_z    && (cnt_cpy >= h1_imm[CNT_W-1:0]);
        assign t1_cpy_em1 = h1_m1_hi_z && (cnt_cpy == h1_imm_m1[CNT_W-1:0]);
        logic sw_twait;
        logic sw_cpwait;
        logic sw_lsu;
        assign sw_twait  = e1.is_twait  && h0_inc_ten
                        && (t1_ten_ge || (inc_ten && t1_ten_em1));
        assign sw_cpwait = e1.is_cpwait && h0_inc_cpy
                        && (t1_cpy_ge || (inc_cpy && t1_cpy_em1));
        assign sw_lsu    = h1_glob && h0_linc && (GATHER_ENTRIES != 0)
                        && (LB1_TRUE
                            || (LB1_GE && (cnt_lsu >= GC_G1))
                            || (inc_lsu && LB1_EQ && (cnt_lsu == GC_G2)));

        assign sw_raw_d[gw]    = sw_raw;
        assign sw_twait_d[gw]  = sw_twait;
        assign sw_cpwait_d[gw] = sw_cpwait;
        assign sw_lsu_d[gw]    = sw_lsu;

        // ---- the committed-eligible bit, per entry -------------------------
        // The §5.7 term carried here is the half no record B can flip: a
        // candidate of the scratchpad-reading tensor class whose path is not
        // already quiescent is refused whatever the pick does. B's half — B
        // itself taking the shared path — is a column of the blocking plane.
        // The SHLD deferral has NO such half: B's own shared op makes the
        // candidate unreservable, and an unreservable SHLD is not deferred, so
        // that term lives entirely in the plane (its declaration).
        assign ev_ok_d[gw][0] = ev_valid_d[gw][0]
                             && !ev_blk_d[gw][0]
                             && !ev_occ_d[gw][0]
                             && !(ev_tsmem_d[gw][0] && !tsmem_ok_a_d);
        assign ev_ok_d[gw][1] = ev_valid_d[gw][1]
                             && !ev_blk_d[gw][1]
                             && !ev_occ_d[gw][1]
                             && !(ev_tsmem_d[gw][1] && !tsmem_ok_a_d)
                             && !sw_raw && !sw_twait && !sw_cpwait && !sw_lsu;
    end
    endgenerate

    // =========================================================================
    // The ELIG rank's registers
    // =========================================================================

    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_blk_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0][issue_pkg::OUTCOME_W-1:0] ev_outc_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0][RC4_N-1:0] ev_res4_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0][UC_N-1:0]  ev_unit_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0][PC_N-1:0]  ev_path_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_occ_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_sld_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_tmemrd_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_tsmem_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_par_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_dispatch_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_set_arm_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0][DEST_W-1:0] ev_rd_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_linc_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_fault_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_fault_inv_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_barrier_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_gbarrier_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_shadow_set_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_valid_q;
    // THE COMMITTED-ELIGIBLE BIT, registered per entry, and the blocking plane
    // beside it. The select rank folds the two with its registered decision
    // vector in ONE AND-OR (`el_w`, beside `elig_w`); nothing of that fold is
    // computed here, so the ELIG cone ends at these flops.
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_ok_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0][PK_N-1:0] pk_q;
    logic [NUM_WARPS-1:0]             sw_raw_q;
    logic [NUM_WARPS-1:0]             sw_twait_q;
    logic [NUM_WARPS-1:0]             sw_cpwait_q;
    logic [NUM_WARPS-1:0]             sw_lsu_q;
    logic                             smem_ok_a_q;
    logic                             tsmem_ok_a_q;
    logic                             bm_shld_q;

    // The verdict pair is cleared by the flush (an un-cleared verdict would
    // let the first post-flush cycle select from a discarded face) and holds
    // through a freeze in lockstep with the pop history, which is what keeps
    // the pair and `pop_prev_q` describing the same face. `ev_ok_q` is
    // cleared with it: a flush-cleared verdict is false in every column of the
    // select rank's fold, and the conjunction reports BUFFER_EMPTY ahead of
    // every correction in the gate order until a post-flush ELIG rank has
    // refreshed it. `pk_q` is no-reset like the pair planes beside it: it is
    // consumed only through that fold, under the cleared verdict.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            ev_blk_q      <= {(NUM_WARPS*FACE_D){1'b1}};
            ev_valid_q    <= '0;
            ev_ok_q       <= '0;
            sw_raw_q      <= '0;
            sw_twait_q    <= '0;
            sw_cpwait_q   <= '0;
            sw_lsu_q      <= '0;
            ev_occ_q      <= {(NUM_WARPS*FACE_D){1'b1}};
            smem_ok_a_q   <= 1'b0;
            tsmem_ok_a_q  <= 1'b0;
            bm_shld_q     <= 1'b0;
        end else if (run) begin
            ev_blk_q      <= ev_blk_d;
            ev_valid_q    <= ev_valid_d;
            ev_ok_q       <= ev_ok_d;
            pk_q <= pk_d;
            sw_raw_q      <= sw_raw_d;
            sw_twait_q    <= sw_twait_d;
            sw_cpwait_q   <= sw_cpwait_d;
            sw_lsu_q      <= sw_lsu_d;
            ev_occ_q      <= ev_occ_d;
            smem_ok_a_q   <= smem_path_ok_a_d;
            tsmem_ok_a_q  <= tsmem_ok_a_d;
            bm_shld_q     <= bm_shld;
        end
    end

    // no-reset: every field is consumed only under a verdict that is not
    // blocked, and `ev_blk_q` resets blocked.
    always_ff @(posedge clk) begin
        if (run) begin
            ev_outc_q       <= ev_outc_d;
            ev_res4_q       <= ev_res4_d;
            ev_unit_q       <= ev_unit_d;
            ev_path_q       <= ev_path_d;
            ev_sld_q        <= ev_sld_d;
            ev_tmemrd_q     <= ev_tmemrd_d;
            ev_tsmem_q      <= ev_tsmem_d;
            ev_par_q        <= ev_par_d;
            ev_dispatch_q   <= ev_dispatch_d;
            ev_set_arm_q    <= ev_set_arm_d;
            ev_rd_q         <= ev_rd_d;
            ev_linc_q       <= ev_linc_d;
            ev_fault_q      <= ev_fault_d;
            ev_fault_inv_q  <= ev_fault_inv_d;
            ev_barrier_q    <= ev_barrier_d;
            ev_gbarrier_q   <= ev_gbarrier_d;
            ev_shadow_set_q <= ev_shadow_set_d;
        end
    end

    // =========================================================================
    // RECORD B, applied by the SELECT rank — registered-class guards only
    // =========================================================================

    // Everything the SELECT rank asks of record B is one AND of registered
    // record bits: no offset decode, no arithmetic, no verdict selection.
    // The occupancy question is deliberately ABSENT here — it is resolved a
    // rank early with the module-header margin (the per-entry `ev_occ_q`
    // verdicts), because selecting an occupancy verdict at the pick by B's
    // increment was a measured serial prefix of the whole select cone.

    // Which ELIG-resolvable candidate reservation classes record B's own
    // reservation blocks: a candidate at offset OFF collides with B at OFF+1
    // — one AND-OR of B's class one-hot against the constant P1M_* masks. At
    // the shipped offsets every one of these four masks is zero, so the
    // vector elaborates away; the SHLD class — the one whose mask survives
    // (its MULTIPLY-record bit) — is the pair plane `ps_q` in the select loop.
    logic [RC4_N-1:0] b_blocks;
    assign b_blocks[RC_ALU]  = |(if_res & P1M_ALU);
    assign b_blocks[RC_MUL]  = |(if_res & P1M_MUL);
    assign b_blocks[RC_SFU]  = |(if_res & P1M_SFU);
    assign b_blocks[RC_DIV]  = |(if_res & P1M_DIV);

    // B's effect on the shared-path predicate and on the §5.7 RAW predicate
    // collapses to one term each: ANY shared op B issues makes the path
    // non-empty and invalidates both ELIG-rank verdicts (B acts one cycle
    // before the candidate does, and its store is nowhere the quiescence pin
    // can see yet). That term is read from the pair plane `pm_q` in the
    // select loop below, folded with the candidate's own class bit.

    // B's claim on the SHLD slot and B's countdown arming against each
    // candidate's own class are NOT derived here: both are read from the
    // pair planes (`ps_q`, `pc_q`) in the select loop below, so each is one
    // AND-OR of the winner one-hot against flops LOCAL to the candidate — no
    // collected record, no broadcast node fanning to every warp's gate.

    // Which warp record B popped. Every selection pops, so this is exactly
    // "B named this warp" — and it is the same bit the verdict-pair select
    // uses, one definition for both.
    logic [NUM_WARPS-1:0] b_pop_oh;
    assign b_pop_oh = pop_prev_q;

    // =========================================================================
    // Barrier release broadcast (§4.9, §5.7) — SELECT rank
    // =========================================================================

    // Computed at the top of the cycle from COMMITTED state, so the release is
    // a clean registered broadcast and a just-released warp cannot be
    // miscounted into the wave it left. Counts rather than a subset test:
    // `active_count > 0 && arrived_count == active_count`, which differs from
    // `arrived ⊇ active` if a warp is ever deactivated while parked.
    //
    // THE §5.7 AND IS SPEC-MANDATED, AND BOTH MACHINES CARRY IT. §5.7's
    // synchronization note makes it an obligation on the scheduler that a
    // barrier not release while an arrived warp's SHSTs are still draining
    // toward the banks — the arrived bitmask does not provide that by itself.
    // The timing model ANDs the same committed quiescence
    // (`SharedMemoryUnit::current_store_path_quiescent()`) into its
    // all-arrived condition.
    //
    // THE POPCOUNT EQUALITY IS PRECOMPUTED ONE CYCLE AHEAD, IN BOTH
    // POLARITIES. The only next-state term a register cannot supply is the
    // winner's own possible arrival, so both equalities (with and without
    // that one disjoint bit) close off committed-plane terms while the pick
    // is still resolving, and BOTH register beside the winner's arrival bit —
    // two 8-way popcounts and their compares run OFF the pick's tail WITHOUT
    // moving when the release fires, and the pick's tail carries no OR and
    // no select at all: the one-bit choice between the two polarities is a
    // 2:1 of three flops at the head of the cycle they describe (the same
    // value the select-then-register form produced, moved across the
    // register so the release is no endpoint of the select recurrence). The
    // §5.7 quiescence term is a producer's pin and not ours to predict, so
    // it is SAMPLED: the release reads the pin's value from the PREVIOUS
    // cycle, one AND at the point of use off a flop of this stage's own.
    //
    // WHY ONE CYCLE OF STALENESS IS SOUND HERE. The pin exists for the
    // served-and-write-pipe tail: a store the scratchpad has popped whose
    // bank write is still walking `wr_pipe_q`. Any store in that tail on the
    // release cycle E was head-valid, or being served, or in the pipe on
    // E-1 — a store cannot enter the tail without first standing at the
    // FIFO's head — so the sampled pin reads NON-quiescent for it and the
    // release waits: the sample can be stale only in the safe direction
    // for everything the pin covers. What the sample can miss is a store
    // that ENTERS the FIFO on E itself, and that store is covered by the
    // shared path's in-order FIFO, not by the pin: it issued before E, so
    // every load a released warp issues from E+1 queues behind it and
    // cannot read the banks ahead of its write. The cost is at most one
    // cycle, only when the path goes quiescent on the very cycle the last
    // warp's arrival completes the count.
    logic sq_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sq_q <= 1'b0;
        end else begin
            sq_q <= sm_store_path_quiescent_q;
        end
    end

    logic rel_eq;
    logic barrier_release;
    assign rel_eq          = (|arr_oh_q) ? eq_arr_q : eq_noarr_q;
    assign barrier_release = rel_eq && sq_q;

    logic [NUM_WARPS-1:0] barrier_scan;
    assign barrier_scan = barrier_release ? {NUM_WARPS{1'b0}} : barrier_arrived_q;

    // =========================================================================
    // Grid-barrier release consumption (§4.9.1) — SELECT rank
    // =========================================================================
    //
    // NO LOCAL RELEASE EXISTS. The §4.9 block above computes its own release
    // from this SM's counts; this plane has no such equation at all. Its only
    // clear is the sync node's grant, and the whole of the machinery here is
    // "hold the grant until a cycle the stage is running, then clear the plane
    // in one atomic step" — the same single-atomic-clear that makes §4.9's
    // barrier re-arm correctly for barriers in a loop.
    //
    // THE HOLD IS OUTSIDE THE FREEZE, THE CONSUMPTION IS INSIDE IT. §4.9.1
    // rides the plane on the same gated commit as §4.9's, so on a frozen (or
    // panic-inhibited) cycle it must neither mutate nor latch — but the grant
    // is a one-cycle pulse from a node that cannot see this SM's freeze, so
    // dropping it would park the whole grid forever. `gbar_rel_pend_q` is that
    // flop: written on every cycle, `run` or not, and cleared by the take.
    logic gbar_rel_take;
    assign gbar_rel_take = (gbar_rel_pend_q || gbar_release) && run;

    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            // §4.8.1's flush clears the plane; a grant held across it would
            // clear an empty plane on the far side, so it goes with it.
            gbar_rel_pend_q <= 1'b0;
        end else begin
            gbar_rel_pend_q <= (gbar_rel_pend_q || gbar_release) && !gbar_rel_take;
        end
    end

    logic [NUM_WARPS-1:0] gbar_scan;
    assign gbar_scan = gbar_rel_take ? {NUM_WARPS{1'b0}} : gbar_arrived_q;

    // =========================================================================
    // THE SELECT RANK
    // =========================================================================

    logic [NUM_WARPS-1:0] elig;
    logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] outc;

    // The winner's narrow properties, per warp, already reduced to the LIVE
    // entry. Selecting the pair down to one entry here — a 2:1 on registered
    // values, off the critical path until the round-robin encode consumes it —
    // is what lets the winner mux below stay the two-rank stage's narrow
    // AND-OR.
    logic [NUM_WARPS-1:0][RC_N-1:0]  lv_res_cls;
    logic [NUM_WARPS-1:0][DEST_W-1:0] lv_rd;
    logic [NUM_WARPS-1:0][UC_N-1:0]  lv_arm;
    logic [NUM_WARPS-1:0][PC_N-1:0]  lv_inc;
    logic [NUM_WARPS-1:0] lv_dispatch;
    logic [NUM_WARPS-1:0] lv_set_arm;
    logic [NUM_WARPS-1:0] lv_linc;
    logic [NUM_WARPS-1:0] lv_fault;
    logic [NUM_WARPS-1:0] lv_fault_inv;
    logic [NUM_WARPS-1:0] lv_barrier;
    logic [NUM_WARPS-1:0] lv_gbarrier;
    logic [NUM_WARPS-1:0] lv_shadow_set;
    logic [NUM_WARPS-1:0] lv_blk_shld;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_sel
        // THE VERDICT-PAIR SELECT. A warp popped last cycle has advanced its
        // face by one, so the entry now at its head is the one the ELIG rank
        // evaluated as hd1; otherwise it is still hd0. One bit of history and
        // one 2:1 mux is the whole of it.
        logic k;
        assign k = b_pop_oh[gw];

        logic v_blk;
        logic v_valid;
        logic [issue_pkg::OUTCOME_W-1:0] v_outc;
        logic [RC4_N-1:0] v_res4;
        logic [UC_N-1:0]  v_unit;
        logic [PC_N-1:0]  v_path;
        logic v_sld;
        logic v_tmemrd;
        logic v_tsmem;
        logic v_par;
        assign v_blk   = k ? ev_blk_q[gw][1]     : ev_blk_q[gw][0];
        assign v_valid = k ? ev_valid_q[gw][1]   : ev_valid_q[gw][0];
        assign v_outc  = k ? ev_outc_q[gw][1]    : ev_outc_q[gw][0];
        assign v_res4  = k ? ev_res4_q[gw][1]    : ev_res4_q[gw][0];
        assign v_unit  = k ? ev_unit_q[gw][1]    : ev_unit_q[gw][0];
        assign v_path  = k ? ev_path_q[gw][1]    : ev_path_q[gw][0];
        assign v_sld   = k ? ev_sld_q[gw][1]     : ev_sld_q[gw][0];
        assign v_tmemrd = k ? ev_tmemrd_q[gw][1] : ev_tmemrd_q[gw][0];
        assign v_tsmem = k ? ev_tsmem_q[gw][1]   : ev_tsmem_q[gw][0];
        assign v_par   = k ? ev_par_q[gw][1]     : ev_par_q[gw][0];

        assign lv_rd[gw]         = k ? ev_rd_q[gw][1]         : ev_rd_q[gw][0];
        assign lv_arm[gw]        = v_unit;
        assign lv_inc[gw]        = v_path;
        assign lv_dispatch[gw]   = k ? ev_dispatch_q[gw][1]   : ev_dispatch_q[gw][0];
        assign lv_set_arm[gw]    = k ? ev_set_arm_q[gw][1]    : ev_set_arm_q[gw][0];
        assign lv_linc[gw]       = k ? ev_linc_q[gw][1]       : ev_linc_q[gw][0];
        assign lv_fault[gw]      = k ? ev_fault_q[gw][1]      : ev_fault_q[gw][0];
        assign lv_fault_inv[gw]  = k ? ev_fault_inv_q[gw][1]  : ev_fault_inv_q[gw][0];
        assign lv_barrier[gw]    = k ? ev_barrier_q[gw][1]    : ev_barrier_q[gw][0];
        assign lv_gbarrier[gw]   = k ? ev_gbarrier_q[gw][1]   : ev_gbarrier_q[gw][0];
        assign lv_shadow_set[gw] = k ? ev_shadow_set_q[gw][1] : ev_shadow_set_q[gw][0];

        // ---- the record-B corrections, all from registered class bits ------
        // EVERY PLANE CORRECTION IS UNQUALIFIED BY THE RANK GATE: no
        // `act_w[gw]` in front of it, so the decision recurrence's head is a
        // reduced plane bit straight into this cone's conjunction LUT. The
        // qualifier is redundant term by term. Its VALIDITY half: the one-hot
        // is written on EVERY pick cycle and is all-zero when the pick decided
        // nothing, so `cb_cd` / `cb_shld` / `cb_smem` are already zero on
        // exactly the cycles the validity bit masked; the
        // blocking plane, the one correction whose no-decision case is NOT
        // zero, carries that case in a column of its own, and `wsel_q`
        // selects it exactly as it selects a winner's. Its RANK half
        // (`run && !fl_flush`):
        // nothing consumes eligibility on a frozen or a flush cycle -- the
        // pop, the one-hot register and the validity are `pick_en`-gated; the
        // arrival (`arr_oh_q`, `dg_arr_q`), the shadow set, the barrier plane
        // (`arrived_d`) and the diagnostics are `run`-gated and flush-cleared;
        // and the committed-eligible bit the conjunction reads (`ev_ok_q`,
        // and the `ev_valid_q` inside it) is itself flush-cleared, so the
        // post-flush cycles report BUFFER_EMPTY ahead of every correction in
        // the gate order. The select-rank registers that DO take a write on a
        // flush cycle -- `lvr_res_cls_q` and the plane bank, which is
        // `run`-gated rather than `pick_en`-gated -- carry no difference out
        // of it: the unfolded planes reach a consumer only through
        // `v_reservable`, which flush-cleared `smem_ok_a_q` holds false until
        // a pick cycle has refreshed the bank, and the blocking plane reaches
        // one only through `elig_w`, which flush-cleared `ev_ok_q` holds
        // false for the same span. A FREEZE immediately after a decision
        // keeps the old semantics exactly -- the one-hot, the validity and the planes
        // hold through it (no write without `run`) and the correction applies
        // on the first run cycle after, which is what the rank-gated qualifier
        // used to say. `act_w` remains on the per-warp effects that
        // genuinely need the rank gate: `if_warp_oh`, `ecall_ret_set` and the
        // scoreboard write faces.
        //
        // The same-warp half, resolved intra-face a rank ago: each term
        // applies exactly when B popped this warp, because that is when the
        // live entry is the hd1 the precompute compared against hd0. Kept as
        // four terms so each reports at its own position in the gate order.
        logic c_raw;
        logic c_twait;
        logic c_cpwait;
        logic c_lsu;
        assign c_raw    = k && sw_raw_q[gw];
        assign c_twait  = k && sw_twait_q[gw];
        assign c_cpwait = k && sw_cpwait_q[gw];
        assign c_lsu    = k && sw_lsu_q[gw];

        // The countdown half: B armed a unit this candidate wants. Read from
        // the PAIR PLANE: `pc_q[gw][e][w']` says "entry e of this warp wants
        // the unit warp w' would arm", reduced a cycle ago from the entry's
        // class and w''s live arm class (both known then), so B's identity
        // enters as a plain AND-OR of the one-hot against flops — never as a
        // collected record ANDed against the candidate's class afterwards.
        // Identity, term for term: `v_unit` IS `ev_unit_q[gw][k]`, which IS
        // last cycle's `ev_unit_d[gw][k]`, and `rec_arm` under `wr_sel_oh_q[w']`
        // IS last cycle's `lv_arm[w']`. The AND-OR itself is not here: it is
        // evaluated for both entries beside the one-hot register (`cb_cd`),
        // so this cone receives two fanout-1 bits and k-selects between them.
        logic c_cd;
        assign c_cd = k ? cb_cd[gw][1] : cb_cd[gw][0];

        // The bitmap half: B's reservation stands one §4.7 cycle beyond this
        // candidate's own slot.
        logic c_bm;
        assign c_bm = |(v_res4 & b_blocks);

        // The occupancy half: resolved a rank early (margin on hd0, exact
        // intra-face fold on hd1) — one registered bit, k-selected like
        // every other pair verdict.
        logic c_occ;
        assign c_occ = k ? ev_occ_q[gw][1] : ev_occ_q[gw][0];

        // A reservable SHLD may reserve only if the path predicate holds; one
        // whose slot is already taken is DEFERRED a cycle rather than issued
        // unreserved — one warp loses one issue slot instead of the machine
        // losing a whole cycle (§4.3).
        // B's claim on the slot, from the pair plane: `ps_q[gw][e][w']` is
        // "entry e of this warp is a reservable SHLD AND warp w' — if it won
        // last cycle — reserved into the slot", so the term folds the
        // candidate's own class and needs no broadcast `bm_shld_any` node
        // between the AND-OR and this warp's gate. `bm_shld_q` (the slot as
        // the ELIG rank saw it) joins in the same LUT. As with `c_cd`, the
        // AND-OR is evaluated at the one-hot (`cb_shld`) and only the two
        // reduced bits reach this cone.
        logic c_shld_b;
        assign c_shld_b = k ? cb_shld[gw][1] : cb_shld[gw][0];

        logic v_reservable;
        logic v_shld_res;
        logic c_shld_defer;
        // B's shared-path correction, from the pair plane: `pm_q[gw][e][w']`
        // is "entry e of this warp is a reservable SHLD or a §5.7-gated
        // tensor op AND warp w' — if it won last cycle — issued a shared op",
        // so under `v_sld` the term IS "B issued a shared op" and under
        // `v_tsmem` likewise; each consumer ANDs its own class bit, which is
        // what lets one plane serve both. The AND-OR is evaluated at the
        // one-hot (`cb_smem`); this cone k-selects two reduced bits.
        logic c_smem_b;
        assign c_smem_b = k ? cb_smem[gw][1] : cb_smem[gw][0];

        assign v_reservable = v_sld && smem_ok_a_q && !c_smem_b;
        assign v_shld_res   = v_reservable && !bm_shld_q && !c_shld_b;
        assign c_shld_defer = v_reservable && (bm_shld_q || c_shld_b);

        assign lv_res_cls[gw]  = {v_shld_res, v_res4};
        // Would this warp's reservation, if it wins, claim the SHLD slot —
        // the operand the pair plane below pairs every candidate against.
        assign lv_blk_shld[gw] = |(lv_res_cls[gw] & P1M_SHLD);

        // The TMEMRD row-parity gate, the one LIVE producer term (§4.3, §7.1):
        // a TMEMRD whose resolved row parity equals the parity the
        // orchestrator's drain reads at this candidate's execute cycle is
        // ineligible for this cycle only.
        logic c_par;
        assign c_par = v_tmemrd && par_conflict[v_par];

        // §5.7's RAW gate (§4.3): a TMMA/TMEMLD stays out of issue until every
        // shared store this stage has issued has reached the scratchpad banks,
        // which is what makes a warp's staging SHSTs visible to its own operand
        // fetch. Soundness argument at `tsmem_ok_a_d`.
        logic c_tsq;
        assign c_tsq = v_tsmem && (!tsmem_ok_a_q || c_smem_b);

        // ---- the conjunction, two views of ONE gate order -------------------
        // `elig_w` is the flat AND, and it is the only view on the select
        // loop: four live per-warp bits, one plane reduction and two
        // registered structural terms, all reads of flops, one AND. `outc_w`
        // is the same gate
        // order written as a priority chain, because the diagnostic must name
        // the FIRST gate that refuses (§4.3's order) — it is registered before
        // anything derives from it, so its chain is off the loop. THE TWO MUST
        // AGREE: `outc_w` reports ISO_READY_NOT_SELECTED exactly when `elig_w`
        // is set, and the testbenches read the codes at every refusal site.
        //
        // The live terms sit at the positions their gates occupy; the
        // registered verdict carries the rest in the same priority, and the
        // record-B corrections are structural refusals, so they report the
        // structural outcome the registered verdict would have reported.
        // THE HEAD OF THE SELECT LOOP IS ONE AND-OR. `el_w[x]`: if the
        // previous decision named outcome x, this warp's LIVE entry passes
        // every gate the ELIG rank resolved AND is not blocked by that
        // decision -- the committed verdict and the blocking plane, read
        // straight from their flops, in the column the decision selects.
        // The verdict-pair select is absorbed into the choice of column: the
        // live entry is hd1 exactly when this warp itself won, which is
        // exactly its own diagonal column, and B's block on it is the hd1
        // plane's diagonal; every other column (another warp's win, or none)
        // reads hd0 and the hd0 plane. Each term is three flop bits ANDed,
        // so the whole fold is one reduction level deeper than the plane
        // read alone, and nothing of it sits in the ELIG cycle.
        //
        // Identity with the pair form: `wsel_q[NUM_WARPS-1:0]` is
        // `pop_prev_q` and `wsel_q[PK_NONE]` is `!wr_valid_q` on every cycle
        // (the three registers take the same pick under the same enable, and
        // flush drives all three to the no-decision posture), so this
        // reduction is `k ? ev_ok_q[gw][1] && !pk_q[gw][1][gw]
        //              : ev_ok_q[gw][0] && !(wr_valid_q ? pk_q[gw][0][B]
        //                                              : pk_q[gw][0][PK_NONE])`
        // term for term; on the post-flush span `ev_ok_q` is cleared and both
        // forms are false.
        logic [PK_N-1:0] el_w;
        always_comb begin
            for (int unsigned x = 0; x < NUM_WARPS; x++) begin
                el_w[x] = ev_ok_q[gw][0] && !pk_q[gw][0][x];
            end
            el_w[gw]      = ev_ok_q[gw][1] && !pk_q[gw][1][gw];
            el_w[PK_NONE] = ev_ok_q[gw][0] && !pk_q[gw][0][PK_NONE];
        end

        logic elig_w;
        logic [issue_pkg::OUTCOME_W-1:0] outc_w;

        assign elig_w = active_q[gw]
                     && !barrier_scan[gw]
                     && !gbar_scan[gw]
                     && !rdz_void_q[gw]
                     && !shadow_q[gw]
                     && |(wsel_q & el_w)
                     && !c_bm
                     && !c_par;

        always_comb begin
            if (!active_q[gw]) begin
                outc_w = issue_pkg::ISO_INACTIVE;
            end else if (barrier_scan[gw]) begin
                outc_w = issue_pkg::ISO_AT_BARRIER;
            end else if (gbar_scan[gw]) begin
                // §4.9.1's park, at the position the sim's scan gives it:
                // immediately behind the intra-SM barrier and ahead of every
                // downstream gate, so a parked warp never touches them.
                outc_w = issue_pkg::ISO_AT_GBARRIER;
            end else if (!v_valid || rdz_void_q[gw]) begin
                // A voided verdict reports BUFFER_EMPTY because that is what
                // the flush made true (see `rdz_void_q`'s declaration).
                outc_w = issue_pkg::ISO_BUFFER_EMPTY;
            end else if (shadow_q[gw]) begin
                outc_w = issue_pkg::ISO_BRANCH_SHADOW;
            end else if (v_blk) begin
                outc_w = v_outc;
            end else if (c_raw) begin
                outc_w = issue_pkg::ISO_SCOREBOARD;
            end else if (c_twait) begin
                outc_w = issue_pkg::ISO_AT_TWAIT;
            end else if (c_cpwait) begin
                outc_w = issue_pkg::ISO_AT_CPWAIT;
            end else if (c_cd) begin
                // The per-unit countdown, at the structural gate's position:
                // `v_outc` carries this candidate's own unit-busy code.
                outc_w = v_outc;
            end else if (c_lsu) begin
                outc_w = issue_pkg::ISO_LSU_OUTSTANDING;
            end else if (c_occ || c_bm || c_shld_defer) begin
                outc_w = v_outc;
            end else if (c_par) begin
                outc_w = issue_pkg::ISO_TMEM_PORT_PARITY;
            end else if (c_tsq) begin
                outc_w = issue_pkg::ISO_SMEM_STORE_DRAIN;
            end else begin
                outc_w = issue_pkg::ISO_READY_NOT_SELECTED;
            end
        end

        assign elig[gw] = elig_w;
        assign outc[gw] = outc_w;
    end
    endgenerate

    // =========================================================================
    // The class-conflict pair plane (SELECT rank, for the next SELECT rank)
    // =========================================================================
    //
    // `pc_d[gw][e][w']`: the entry the ELIG rank is evaluating NOW as this
    // warp's hd`e` wants a countdown unit that warp w' — if it wins THIS
    // cycle's pick — would arm. Both operands are known early in the cycle:
    // the entry's class comes off the head face, w''s arm class is its live
    // verdict (`lv_arm`, a 2:1 of flops). Registered under the same rank gate
    // as the verdict planes it pairs with, the plane lets next cycle's
    // countdown correction be one AND-OR of the winner one-hot against flops.
    // no-reset, like `ev_unit_q`: consumed only under `act`.
    //
    // `ps_d[gw][e][w']`, the same shape for the SHLD slot: this warp's hd`e`
    // is a reservable SHLD candidate AND warp w' — if it wins this cycle —
    // reserves into the slot (`lv_blk_shld`, its live reservation class
    // against P1M_SHLD).
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] pc_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] pc_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] ps_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] ps_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] pm_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] pm_q;

    // `pk_d[gw][e][x]`: if the pick names warp x THIS cycle, entry e of this
    // warp is BLOCKED next cycle by that decision. It is the countdown
    // collision, the SHLD deferral and the §5.7 gate's record-B half folded
    // into ONE plane, so next cycle's conjunction reads one reduced bit
    // where it read three — and the combination levels above those three (the
    // reservable/defer chain and the §5.7 OR) leave the select loop entirely.
    // Every operand is known here: the entry's own classes off the head face,
    // the candidate winner's live increment and reservation class, and the
    // two path predicates and the SHLD slot bit as the ELIG rank resolves
    // them this cycle. The three planes above stay, unfolded, for the
    // diagnostic code and the reservation class, both of which need the terms
    // apart and neither of which is on the loop.
    //
    // THE PICK HAS NUM_WARPS + 1 OUTCOMES AND THE PLANE HAS A COLUMN FOR
    // EACH. Column `PK_NONE` is the no-decision outcome. The countdown and
    // §5.7 halves vanish there, but the SHLD deferral does not: it is the one
    // term a record B can only REMOVE — B taking the shared path makes the
    // candidate unreservable, and an unreservable SHLD issues rather than
    // defers — so "the slot is already taken" blocks exactly when no warp
    // won, and this column is where that lives. Carrying it as a committed
    // per-entry bit instead would defer a SHLD whose reservation B has
    // already invalidated.
    //
    // THE PLANE REGISTERS AS IT IS (`pk_q`, beside the verdict pair) and the
    // select rank folds it with the pair under its decision vector (`el_w`):
    // nothing is ANDed onto `ev_ok_d` in this cycle, so the ELIG cone ends at
    // the verdict flop and the fold costs the select rank no level beyond the
    // plane read itself.
    logic [NUM_WARPS-1:0][FACE_D-1:0][PK_N-1:0] pk_d;
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_pc_w
        for (gk = 0; gk < int'(FACE_D); gk++) begin : g_pc_e
            always_comb begin
                for (int unsigned x = 0; x < NUM_WARPS; x++) begin
                    pc_d[gw][gk][x] = |(ev_unit_d[gw][gk] & lv_arm[x]);
                    ps_d[gw][gk][x] = ev_sld_d[gw][gk] && lv_blk_shld[x];
                    pm_d[gw][gk][x] = (ev_sld_d[gw][gk] || ev_tsmem_d[gw][gk])
                                   && lv_inc[x][PC_SMEM];
                    // Term for term, under the candidate's own class: the
                    // countdown collision is `pc_d` itself; the deferral is
                    // "reservable with x's shared op folded in, and the slot
                    // taken by the ELIG rank's view or by x's own
                    // reservation"; the §5.7 refusal is "x takes the shared
                    // path", the half the committed-eligible bit cannot hold.
                    pk_d[gw][gk][x] = pc_d[gw][gk][x]
                                   || (ev_sld_d[gw][gk] && smem_path_ok_a_d
                                       && !lv_inc[x][PC_SMEM]
                                       && (bm_shld || lv_blk_shld[x]))
                                   || (ev_tsmem_d[gw][gk] && lv_inc[x][PC_SMEM]);
                end
                pk_d[gw][gk][PK_NONE] = ev_sld_d[gw][gk] && smem_path_ok_a_d
                                     && bm_shld;
            end
        end
    end
    endgenerate
    always_ff @(posedge clk) begin
        if (run) begin
            pc_q <= pc_d;
            ps_q <= ps_d;
            pm_q <= pm_d;
        end
    end


    // ---- the pair planes, reduced AT the one-hot ---------------------------
    //
    // THE AND-ORs LIVE WHERE THE ONE-HOT LIVES. Every record-B correction is
    // the winner one-hot ANDed against one row of a pair plane and
    // OR-reduced. Reducing inside each warp's SELECT cone would send the
    // 8-bit one-hot to eight cones spread across the unit, four planes each:
    // one register driving ~64 loads, and the crossing is a wire hop on that
    // net no matter which side of the register it is taken from. So the
    // reduction is done ONCE here, for BOTH entries of every warp, against
    // the single central `wr_sel_oh_q` — placed beside the plane registers
    // and the one-hot register it reads, which leaves the one-hot with only
    // two consumer blocks: these reductions and the ACT rank.
    //
    // What crosses to a cone is then that cone's own two reduced bits, at
    // fanout 1 each, and the k-select between them folds into the conjunction
    // LUT that consumes the term. Computing both entries before the k-select
    // rather than after is what makes the transpose free: it is the same set
    // of AND-ORs, evaluated in the same cycle off the same flops.
    //
    // ALL THREE ARE OFF THE DECISION RECURRENCE: `cb_cd` and `cb_shld` reach
    // only the diagnostic priority chain, and `cb_smem` reaches it and the
    // reservation class, neither of which the pick reads. The eligibility term
    // is not among them -- it is one AND-OR of `wsel_q` against the fold of
    // the verdict pair and `pk_q`, whose no-decision outcome is a column of
    // its own and so needs neither this bank's validity select nor its
    // k-select.
    logic [NUM_WARPS-1:0][FACE_D-1:0] cb_cd;
    logic [NUM_WARPS-1:0][FACE_D-1:0] cb_shld;
    logic [NUM_WARPS-1:0][FACE_D-1:0] cb_smem;
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_cb_w
        for (gk = 0; gk < int'(FACE_D); gk++) begin : g_cb_e
            assign cb_cd[gw][gk]   = |(wr_sel_oh_q & pc_q[gw][gk]);
            assign cb_shld[gw][gk] = |(wr_sel_oh_q & ps_q[gw][gk]);
            assign cb_smem[gw][gk] = |(wr_sel_oh_q & pm_q[gw][gk]);
        end
    end
    endgenerate

    // =========================================================================
    // Loose round-robin selection — the end of the SELECT rank
    // =========================================================================

    // THE SCAN IS TWO FIRST-SET-BIT ENCODES AND A SELECT, IN WARP ORDER. Scan
    // position i inspects warp (rr_ptr + i) mod NUM_WARPS: the first eligible
    // warp at or past the pointer wins, else the first eligible warp from
    // zero. The registered mask `rr_mask_q` IS "at or past the pointer" (it is
    // committed beside the pointer, a cycle ahead, because the pointer
    // advances unconditionally), so the two encodes run side by side over
    // `elig & rr_mask_q` and over `elig`, and the winner is the first unless
    // it is empty. Neither the eligibility vector nor the winner is ever
    // rotated: the network is two encodes deep plus one AND-OR, and the
    // winner one-hot is already in warp order for every consumer below. (A
    // barrel rotate before the encode and its inverse after it —
    // log2(NUM_WARPS) mux ranks each way, each rank steered by a pointer bit
    // fanning to every position — is the same function at more than twice
    // the depth; it measured 3.7–3.9 ns of the select recurrence on this device
    // against ~2.0 for this form, and it needed a power-of-two warp count. This
    // form counts correctly at any NUM_WARPS.) Same idiom as `fetch_unit`'s
    // scan.
    //
    // The common encoder's zero-in/zero-out clause is paired with its own
    // reduction, as its contract requires: `any_hi` selects between the two
    // encodes, and the eligibility OR qualifies the decision.
    logic [NUM_WARPS-1:0] elig_hi;    // eligible at or past the pointer
    logic [NUM_WARPS-1:0] pick_hi;
    logic [NUM_WARPS-1:0] pick_lo;
    logic                 any_hi;

    assign elig_hi = elig & rr_mask_q;
    assign any_hi  = |elig_hi;

    prio_lowest_oh #(
        .WIDTH (NUM_WARPS)
    ) u_pick_hi (
        .in_vec (elig_hi),
        .out_oh (pick_hi)
    );

    prio_lowest_oh #(
        .WIDTH (NUM_WARPS)
    ) u_pick_lo (
        .in_vec (elig),
        .out_oh (pick_lo)
    );

    // The cycle decides at all. A FLUSH cycle decides nothing: the §4.8.1
    // cascade is discarding the pipeline, and a decision taken on it would pop
    // a buffer entry whose record is cleared at the same edge — the
    // instruction would be lost rather than discarded. The panic controller
    // drives the inhibit and the flush together (steps 2 and 3 are one cycle),
    // so this term is belt and braces for the half of that contract the
    // inhibit does not cover.
    logic pick_en;
    assign pick_en = run && !fl_flush;

    // THE PICK ONE-HOT — `pick_hi | (!any_hi & pick_lo)`, one-hot or all-zero
    // since `pick_hi` is all-zero exactly when `any_hi` is clear — IS NEVER A
    // SHARED NODE. Every consumer is a capture flop (or the pop port), and
    // each takes its OWN copy of the pick ANDed with its own qualifier as ONE
    // kept node: a final LUT with a single fanout is packed into its flop's
    // ALM by the fitter (a zero-length hop), while a final LUT shared between
    // two captures is packed into one of them and routed to the other — a
    // 0.6-1.0 ns hop on every shared capture of the select recurrence, more
    // than the recurrence's whole deficit at 150 MHz. `keep` holds the copies
    // apart through synthesis, whose duplicate-logic removal would otherwise
    // fold them back into one shared node. The qualifiers are early (a
    // registered live plane bit, `run`, the flush), so each copy is one
    // 3-to-5-input LUT and the pick is exactly one level deeper than the
    // encoders at every capture.
    //
    // NO WINNER-FIELD COLLECTION HAPPENS HERE. The one-hot registers RAW, the
    // per-warp `lv_*` planes register beside it, and the AND-OR that reduces
    // them to the record's facts runs on the following cycle (`rec_*`), off
    // the pick's tail entirely. The consumers are the pop, the one-hot /
    // decision-vector / pop-history registers, the barrier arrival and the
    // shadow set (single ANDs), the release's per-warp late arrival and the
    // diagnostic's arrival capture — each one gate level.
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_pop_k;   // -> `hd_pop`
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_wr_k;    // -> `wr_sel_oh_q`
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_ws_k;    // -> `wsel_q`
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_pp_k;    // -> `pop_prev_q`
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_arr_k;   // -> `arr_oh_q`
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_bar_k;   // -> the arrival plane
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_dga_k;   // -> `dg_arr_q`
    // The §4.9.1 twins of the two barrier captures: the grid plane's arrival
    // and its diagnostic. Separate kept copies for the same reason every other
    // capture takes its own — a shared final LUT is a routed hop on the select
    // recurrence, a fanout-1 one is packed into its flop.
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_gbr_k;   // -> the grid plane
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_dgg_k;   // -> `dg_garr_q`
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_shd_k;   // -> the shadow set
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            sel_pop_k[w] = pick_en && (pick_hi[w] || (!any_hi && pick_lo[w]));
            sel_wr_k[w]  = pick_hi[w] || (!any_hi && pick_lo[w]);
            sel_ws_k[w]  = pick_hi[w] || (!any_hi && pick_lo[w]);
            sel_pp_k[w]  = pick_hi[w] || (!any_hi && pick_lo[w]);
            sel_arr_k[w] = pick_en && lv_barrier[w]
                        && (pick_hi[w] || (!any_hi && pick_lo[w]));
            sel_bar_k[w] = pick_en && lv_barrier[w]
                        && (pick_hi[w] || (!any_hi && pick_lo[w]));
            sel_dga_k[w] = lv_barrier[w]
                        && (pick_hi[w] || (!any_hi && pick_lo[w]));
            sel_gbr_k[w] = pick_en && lv_gbarrier[w]
                        && (pick_hi[w] || (!any_hi && pick_lo[w]));
            sel_dgg_k[w] = lv_gbarrier[w]
                        && (pick_hi[w] || (!any_hi && pick_lo[w]));
            sel_shd_k[w] = run && lv_shadow_set[w]
                        && (pick_hi[w] || (!any_hi && pick_lo[w]));
        end
    end

    // "Anything eligible", likewise one kept copy per capture: the
    // validity replica bank, the record's validity and (inverted, so the
    // flop's LUT absorbs the NOT) the decision vector's no-decision column.
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] any_x_k;     // -> `wr_valid_x_q`
    (* keep = 1, dont_touch = "yes" *) logic                 any_wv_k;    // -> `wr_valid_q`
    (* keep = 1, dont_touch = "yes" *) logic                 none_ws_k;   // -> `wsel_q[PK_NONE]`
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            any_x_k[w] = |elig;
        end
        any_wv_k  = |elig;
        none_ws_k = !(|elig);
    end

    // The buffer pop is a SELECT-rank pulse: the winner's buffer must advance
    // its pair before the next selection, which is what lets one warp issue on
    // consecutive cycles. Qualified by `pick_en` alone: the pick is all-zero
    // when nothing is eligible, so an "anything eligible" OR would add a level
    // and a broadcast (measured fanout 122 with 1.1 ns of wire on the hop into
    // the pop) in the pick's tail for nothing.
    assign hd_pop = sel_pop_k;

    // =========================================================================
    // Select-rank state updates
    // =========================================================================

    logic [NUM_WARPS-1:0] active_d;
    logic [NUM_WARPS-1:0] arrived_d;
    logic [NUM_WARPS-1:0] deact_oh;
    assign deact_oh  = (adv && deact_valid_q) ? (WARP_BIT << deact_warp_q)
                                              : {NUM_WARPS{1'b0}};
    assign active_d  = lch_valid ? lch_warps : (active_q & ~deact_oh);
    assign arrived_d = fl_flush ? {NUM_WARPS{1'b0}}
                     : run     ? (barrier_scan | sel_bar_k)
                               : barrier_arrived_q;

    // The §4.9.1 plane's next state, the same shape: release first, then this
    // cycle's arrival, so a warp arriving on a release cycle stays parked for
    // the next epoch. `run` is the freeze gate — on a frozen cycle the plane
    // holds, and the grant that would have cleared it is held by
    // `gbar_rel_pend_q` instead of being lost.
    logic [NUM_WARPS-1:0] gbar_arrived_d;
    assign gbar_arrived_d = fl_flush ? {NUM_WARPS{1'b0}}
                          : run     ? (gbar_scan | sel_gbr_k)
                                    : gbar_arrived_q;

    // The §4.9 release equality, both polarities early. `arr_base` is
    // `arrived_d` minus the winner's possible arrival — every term of it is a
    // register or a pin — and that arrival is at most one bit DISJOINT from
    // it (an arriving warp cannot already be parked: the barrier gate would
    // have refused it), so popcount(arrived_d) is `arr_cnt` plus the late
    // arrival bit and both equalities close before the winner lands.
    logic [NUM_WARPS-1:0] arr_base;
    assign arr_base = fl_flush ? {NUM_WARPS{1'b0}}
                    : run      ? barrier_scan
                               : barrier_arrived_q;

    logic [WARP_W:0] active_cnt;
    logic [WARP_W:0] arr_cnt;
    always_comb begin
        active_cnt = '0;
        arr_cnt    = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (active_d[w]) active_cnt = active_cnt + WCNT_ONE;
            if (arr_base[w]) arr_cnt    = arr_cnt    + WCNT_ONE;
        end
    end

    logic eq_noarr;
    logic eq_arr;
    assign eq_noarr = (active_cnt != '0) && (arr_cnt == active_cnt);
    assign eq_arr   = (active_cnt != '0)
                   && ((arr_cnt + WCNT_ONE) == active_cnt);

    // The one late term: did the winner arrive at a barrier this cycle? Kept
    // PER WARP — one AND inside the pick's own capture LUT per bit, no 8-way
    // OR in the pick's tail — and reduced where the release reads it. A
    // one-hot winner means at most one bit is set, and the pick is all-zero
    // when nothing is eligible, so `pick_en` is the whole qualifier.

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            eq_noarr_q <= 1'b0;
            eq_arr_q   <= 1'b0;
            arr_oh_q   <= '0;
        end else begin
            eq_noarr_q <= eq_noarr;
            eq_arr_q   <= eq_arr;
            arr_oh_q   <= sel_arr_k;
        end
    end

    // Warp residency (§6.5). The launch face loads the plane through
    // `active_d` so the same-cycle §4.9 release count already sees the
    // launched set; reset stays ALL-ACTIVE as the stand-in for standalone
    // harnesses that never pulse the launch face, and `fl_flush` deliberately
    // does not touch it (§4.8.1 step 6 is the controller's, after the drain).
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            active_q <= {NUM_WARPS{1'b1}};
        end else begin
            active_q <= active_d;
        end
    end

    // The §4.8.3 retirement plane (see the declaration). Set at the ECALL's
    // ACT rank, cleared with the residency plane by the launch face, and
    // deliberately not cleared by `fl_flush` for the same reason `active_q`
    // is not: the ECALL that set it has already issued.
    always_ff @(posedge clk) begin
        if (!rst_n || lch_valid) begin
            ecall_ret_q <= '0;
        end else begin
            ecall_ret_q <= ecall_ret_q | ecall_ret_set;
        end
    end

    // Barrier arrivals (§4.9). Release first, then this cycle's arrival, so a
    // warp arriving on a release cycle stays parked for the next wave. The
    // arrival needs no mux at all — the pick is one-hot and `lv_barrier` is
    // the per-warp live predicate — which is what lets it stay a select-rank
    // write and keeps the barrier out of the bypass list entirely.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            barrier_arrived_q <= '0;
        end else begin
            barrier_arrived_q <= arrived_d;
        end
    end

    // The §4.9.1 grid plane, beside it and independent of it.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gbar_arrived_q <= '0;
        end else begin
            gbar_arrived_q <= gbar_arrived_d;
        end
    end

    // THE SM-LOCAL ALL-ARRIVED PREDICATE (§4.9.1's first ready term). A pure
    // function of two COMMITTED planes — the grid arrivals and the residency —
    // registered once on its way out. Two 8-way popcounts and a compare
    // hanging on flops: nothing of it reaches the pick cone, the select
    // recurrence, or the §4.9 release equation.
    //
    // The comparison is `active_cnt > 0 && arrived == active`, not a subset
    // test, for the reason §4.9's is: a warp deactivated while parked must
    // leave both counts. The zero-active case is DELIBERATELY false here — a
    // fully retired SM has left the grid join rather than reached it, and the
    // composition supplies that arm from its own `all_inactive` plane
    // (§4.9.1's ready-or-retired).
    //
    // `gbar_rel_take` forces it low for the cycle after a release: see the
    // port declaration for why the sync node's re-arm depends on that low
    // existing even when the plane refills at the same edge it cleared.
    logic [WARP_W:0] gbar_arr_cnt;
    logic [WARP_W:0] gbar_active_cnt;
    always_comb begin
        gbar_arr_cnt    = '0;
        gbar_active_cnt = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (gbar_arrived_q[w]) gbar_arr_cnt    = gbar_arr_cnt    + WCNT_ONE;
            if (active_q[w])       gbar_active_cnt = gbar_active_cnt + WCNT_ONE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gbar_all_arrived_q <= 1'b0;
        end else begin
            gbar_all_arrived_q <= !gbar_rel_take
                               && (gbar_active_cnt != '0)
                               && (gbar_arr_cnt == gbar_active_cnt);
        end
    end

    // gbar_all_arrived_q is cleared by rst_n but not by fl_flush: for the one
    // cycle after a flush it can read the pre-flush plane. Tolerated — a flush
    // outside reset accompanies a machine halt, and no release can be granted
    // from a halted composition.

    // Branch shadow (§4.3, row 5). The inbound clears are un-gated (see the
    // header); the set is a select-rank write, likewise mux-free.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            shadow_q <= '0;
        end else begin
            shadow_q <= (shadow_q
                         & ~(((bs_clear | rdz_clear) & ~rc_hold) | rc_clear))
                      | sel_shd_k;
        end
    end

    // The redirect's void of the registered verdict (see the declaration). The
    // set is un-gated by the freeze because the flush it tracks is: fetch and
    // decode do not stop for a writeback stall. The clear is gated on `run`,
    // the same gate the ELIG rank's own registers carry, so the bit spans a
    // freeze and retires against exactly the one re-evaluation that replaces
    // the voided verdict.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            rdz_void_q <= '0;
        end else begin
            rdz_void_q <= (rdz_void_q & ~{NUM_WARPS{run}}) | rdz_clear;
        end
    end

    // The pop history the verdict-pair select reads: the pop pulse itself,
    // registered (a flush cycle pops nothing, and the flush clears the
    // history, so `run` and the pick's own copy are the whole of it). A
    // frozen cycle (which pops nothing and re-evaluates nothing) leaves the
    // pair and the history describing the same face.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            pop_prev_q <= '0;
        end else if (run) begin
            pop_prev_q <= sel_pp_k;
        end
    end

    // Per-warp TMEM base (§2.5). Immediate-only, issue-consumed, applied in
    // program order at exactly the point the scheduler consumes the
    // instruction — which is why it needs no scoreboard bit and no gate. Each
    // warp's register takes its OWN captured immediate, so this too is
    // mux-free. The write is a record effect off the captured face — enable
    // and data are `tb_wr_en`/`tb_imm`, the same wires the ELIG parity bypass
    // reads, and the enable is deliberately ungated (idempotent; see the
    // record-facts block).
    // §6.6 clears every warp's base on reset AND on every kernel launch, so a
    // kernel that never issues TMEMBASE resolves rows as the bare literal
    // even when the previous launch left a base behind: the launch face
    // clears it beside the residency plane. The launch is legal only from
    // machine-idle (§6.2), so it never meets a TMEMBASE record effect; the
    // clear takes priority regardless.
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_tmembase
        always_ff @(posedge clk) begin
            if (!rst_n || lch_valid) begin
                tmem_base_q[gw] <= '0;
            end else if (tb_wr_en[gw]) begin
                tmem_base_q[gw] <= tb_imm[gw];
            end
        end
    end
    endgenerate

    // The round-robin pointer, unconditionally +1 per non-frozen cycle (§4.3):
    // idle cycles and issue-consumed cycles advance it too, which is what
    // makes the scan's starting point rotate uniformly.
    // The "at or past the pointer" mask is committed beside the pointer from
    // the same next value, so the scan reads it as a flop: next cycle's scan
    // order is a function of committed state alone. A pointer of zero (reset,
    // flush) is a mask of all ones.
    logic [WARP_W:0]      rr_sum;
    logic [WARP_W-1:0]    rr_wrap;
    logic [WARP_W-1:0]    rr_ptr_d;
    logic [NUM_WARPS-1:0] rr_mask_d;
    assign rr_sum   = {1'b0, rr_ptr_q} + WCNT_ONE;
    assign rr_wrap  = rr_sum[WARP_W-1:0] - NW_S;
    assign rr_ptr_d = (rr_sum >= NW_X) ? rr_wrap : rr_sum[WARP_W-1:0];
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            rr_mask_d[w] = (WARP_W'(w) >= rr_ptr_d);
        end
    end
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            rr_ptr_q  <= '0;
            rr_mask_q <= {NUM_WARPS{1'b1}};
        end else if (run) begin
            rr_ptr_q  <= rr_ptr_d;
            rr_mask_q <= rr_mask_d;
        end
    end

    // Per-warp diagnostics, in two ranks. The selected warp's outcome
    // overrides its scan outcome: ISSUED, except a BARRIER arrival, which is
    // recorded as AT_BARRIER (the warp both issued and parked — the sim's
    // label for that cycle too). The raw inputs register in the pick cycle —
    // every warp's scan outcome and the arrival per warp (the pick ANDed
    // with `lv_barrier`, captured directly because the §4.9 release can clear
    // `barrier_q` at the very edge the last arriver sets it) — and the code
    // is one LUT of flops the cycle after. "Selected THIS cycle" is read from
    // the decision vector's warp columns: `wsel_q[NUM_WARPS-1:0]` takes the
    // pick under the same gate a dedicated register would, and a flush
    // clears it the same way, so it IS that register.
    // Both ranks advance under `run` only, so the freeze holds both and the
    // report lags the decision by exactly one run cycle; a flush clears both.
    logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] dg_outc_q;
    logic [NUM_WARPS-1:0]                           dg_arr_q;
    logic [NUM_WARPS-1:0]                           dg_garr_q;
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            dg_outc_q <= '0;
            dg_arr_q  <= '0;
            dg_garr_q <= '0;
            diag_q    <= '0;
        end else if (run) begin
            dg_outc_q <= outc;
            dg_arr_q  <= sel_dga_k;
            dg_garr_q <= sel_dgg_k;
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (wsel_q[w]) begin
                    // A grid arrival reports AT_GBARRIER for the same reason a
                    // barrier arrival reports AT_BARRIER: the warp both issued
                    // and parked, and that is the sim's label for the cycle.
                    // The two arrival bits are disjoint — one instruction wins
                    // the slot — so the priority between them is a tie-break
                    // that never happens.
                    if (dg_arr_q[w]) begin
                        diag_q[w] <= issue_pkg::ISO_AT_BARRIER;
                    end else if (dg_garr_q[w]) begin
                        diag_q[w] <= issue_pkg::ISO_AT_GBARRIER;
                    end else begin
                        diag_q[w] <= issue_pkg::ISO_ISSUED;
                    end
                end else begin
                    diag_q[w] <= dg_outc_q[w];
                end
            end
        end
    end

    // The captured head face. It moves in LOCKSTEP WITH THE SELECT RANK — the
    // same `run` gate, not merely the stall's — so the ACT rank always reads
    // the face as it stood on its own decision's cycle. Refreshing it on a
    // cycle the select rank skipped (a panic-inhibited one) would slide the
    // face out from under a record still waiting to act, and the ACT rank
    // would mux a different instruction's fields into the bundle.
    // no-reset: read only under a valid winner record, which is reset.
    always_ff @(posedge clk) begin
        if (run) begin
            hd_ent_r <= hd0_entry_q;
            mask_r   <= mask_q;
        end
    end

    // The winner record's validity: "anything was eligible" on a pick cycle
    // (a flush cycle clears it, so `run` and the eligibility OR are the whole
    // of the decision), each flop off its own kept copy of the OR.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            wr_valid_q   <= 1'b0;
            wr_valid_x_q <= '0;
        end else if (run) begin
            wr_valid_q   <= any_wv_k;
            wr_valid_x_q <= any_x_k;
        end
    end

    // no-reset: the ACT-rank consumers read it only under `wr_valid_q`
    // (reset), and the SELECT rank's unqualified plane reductions cannot
    // observe a power-up value -- driving one through the diagnostic chain or
    // the reservation needs `ev_valid_q` or `smem_ok_a_q` set, both of which
    // reset clear and can only be set by a pick cycle, which is the same cycle
    // that defines this register. The RAW one-hot is the whole of the
    // post-pick registered state the ACT rank needs.
    always_ff @(posedge clk) begin
        // Written on every pick cycle, decision or not (all-zero when none):
        // the ACT-rank consumers are qualified by `wr_valid_q` / `act`, and
        // the SELECT rank's plane reductions read it unqualified precisely
        // BECAUSE it is all-zero when the pick decided nothing -- either way
        // the value held across non-pick cycles is never observed, and the
        // enable needs no 8-way OR of the eligibility vector in the pick's
        // tail.
        if (pick_en) begin
            wr_sel_oh_q <= sel_wr_k;
        end
    end

    // The same decision as a column selector into the verdict-pair/plane
    // fold (see the declaration). RESET AND FLUSH LAND ON THE NO-DECISION
    // COLUMN, which is what `wr_valid_q` clearing means in the unfolded form,
    // and the write enable is the one-hot's so the two stay the same fact:
    // the pick is all-zero exactly when nothing was eligible, so "nothing
    // eligible" sets the no-decision bit on exactly those cycles and the
    // vector is one-hot on every cycle.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            wsel_q <= {1'b1, {NUM_WARPS{1'b0}}};
        end else if (pick_en) begin
            wsel_q <= {none_ws_k, sel_ws_k};
        end
    end

    // The per-warp live-verdict planes, registered beside the one-hot under
    // the same rank gate as the capture — so the derived record facts always
    // pair a one-hot with the planes of its own pick cycle. Nothing on these
    // nets passes through this cycle's pick.
    // no-reset: consumed only under `wr_valid_q` (reset) via `rec_*`.
    always_ff @(posedge clk) begin
        if (run) begin
            lvr_res_cls_q   <= lv_res_cls;
            lvr_rd_q        <= lv_rd;
            lvr_arm_q       <= lv_arm;
            lvr_inc_q       <= lv_inc;
            lvr_dispatch_q  <= lv_dispatch;
            lvr_set_arm_q   <= lv_set_arm;
            lvr_linc_q      <= lv_linc;
            lvr_fault_q     <= lv_fault;
            lvr_fault_inv_q <= lv_fault_inv;
        end
    end

    // =========================================================================
    // The ACT rank
    // =========================================================================

    // The ACT rank fires exactly once per record, on the first non-frozen
    // cycle after the decision — the freeze holds the record rather than
    // replaying it. A FLUSH cycle acts on nothing: the record is cleared at
    // that cycle's edge, and suppressing the rank during the cycle is what
    // makes "a decision taken in the §4.8.1 boundary window never acts" true
    // of the combinational faces and the un-flushed in-flight counts as well
    // as of the flushed state.
    logic act_dispatch;
    assign act          = run && wr_valid_q && !fl_flush;
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_act_w
        assign act_w[gw] = run && wr_valid_x_q[gw] && !fl_flush;
    end
    endgenerate
    assign act_dispatch = act && rec_dispatch;

    // The winner's entry, out of the CAPTURED face. One 8:1 select over a
    // registered array, driven by a registered one-hot: the ACT rank's only
    // wide network, and it lands directly in the bundle register.
    logic [ENT_W-1:0]  ae_flat;
    logic [LANES-1:0]  ae_mask;
    always_comb begin
        ae_flat = '0;
        ae_mask = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (wr_sel_oh_q[w]) begin
                ae_flat = hd_ent_r[w*ENT_W +: ENT_W];
                ae_mask = mask_r[w];
            end
        end
    end
    issue_pkg::ib_entry_t ae;
    assign ae = ae_flat;

    // The winner's warp id, encoded from the one-hot the record carries (the
    // select rank has no spare depth for an encode, this rank does).
    always_comb begin
        a_warp = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (wr_sel_oh_q[w]) a_warp = WARP_W'(w);
        end
    end

    // The ACT rank carries the bundle and the TMEM row; every pre-decoded
    // class flag was consumed by the ELIG rank and rides the winner record as
    // a single bit instead. Sunk explicitly rather than waived.
    logic unused_ae_sink;
    assign unused_ae_sink = ^{ae.predicted_taken, ae.is_barrier,
                              ae.is_gbarrier, ae.is_twait,
                              ae.is_cpwait, ae.is_tmembase, ae.is_ebreak,
                              ae.is_invalid, ae.is_ecall, ae.shadow_setting,
                              ae.is_tensor_writer, ae.is_cpasync,
                              ae.is_tmemrd, ae.is_load,
                              ae.is_store, ae.is_shared};

    // ---- the §2.6 arm face (header) ----------------------------------------
    // Pure export off this rank: the issue pulse, the winner's warp, the one
    // pre-decoded flag `reconv_stack` needs, the conditional-branch test, and
    // the two addends of the reconvergence address.
    assign ar_valid  = act;
    assign ar_warp   = a_warp;
    assign ar_setrpc = ae.is_setrpc;
    assign ar_hold   = (ae.unit == dispatch_pkg::UNIT_ALU)
                    && (ae.op[9:8] == dispatch_pkg::ALU_CLS_BRANCH);
    assign ar_pc     = ae.pc;
    assign ar_imm    = ae.imm;

    // The issue face's payload, packed in `dispatch_bundle_t`'s field
    // declaration order (MSB first). Packing rather than per-field assignment
    // keeps the enum-typed `unit` field free of a type cast.
    logic [BUNDLE_W-1:0] bundle_d;
    assign bundle_d = {a_warp, ae.pc, ae.unit, ae.op, ae.has_rd,
                       ae.rd, ae.rs1, ae.rs2, ae.imm, ae_mask};

    // The §2.2/§7.1 effective TMEM row of a TMEM row reference — the three
    // writers and `TMEMRD` alike. The base cannot have moved under it: only
    // one op is selected per cycle, so a TMEMBASE could not have been selected
    // on the same cycle as this op, and every earlier one has landed by now.
    logic [11:0] act_tmrow;
    logic [11:0] act_base;
    always_comb begin
        act_base = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (wr_sel_oh_q[w]) act_base = tmem_base_q[w];
        end
    end
    assign act_tmrow = act_base + ae.imm[11:0];

    // ---- the scoreboard faces (§8) -----------------------------------------
    // Presented during the act cycle, latched by `scoreboard` at that cycle's
    // edge. Every one is gated by `run`, so a stall defers the effect rather
    // than repeating it.
    //
    // PER WARP, AND NEVER ENCODED. Each face is the winner one-hot ANDed with
    // that warp's OWN registered verdict bit, so the record's warp identity
    // reaches the scoreboard as the one-hot it already is and each row of the
    // scoreboard sees a warp-local wire. The equivalence with a collected
    // record is exact rather than approximate: the collected fact is
    // `rec_x = |(wr_sel_oh_q & lvr_x_q)`, the rank gate is
    // `act = run && wr_valid_q && !fl_flush`, and `act_w[w]` is the same
    // expression over `wr_valid_x_q[w]` — a dont_merge replica sharing
    // `wr_valid_q`'s D-input, so `act_w[w] == act` bit for bit. On the one
    // cycle `wr_sel_oh_q[w]` is set, `act && rec_x` therefore equals
    // `act_w[w] && lvr_x_q[w]`, and the encoded warp id `a_warp` equals w; on
    // every other warp's bit, and on a cycle the one-hot is all-zero, both
    // forms are zero. The register field rides beside the one-hot per warp
    // for the same reason, so no 8:1 collection of `rd` survives.
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_sb_face
        assign sb_set_oh[gw]    = act_w[gw] && wr_sel_oh_q[gw]
                               && lvr_set_arm_q[gw];
        assign sb_set_reg_w[gw] = lvr_rd_q[gw];
        assign tinc_oh[gw]      = act_w[gw] && wr_sel_oh_q[gw]
                               && lvr_inc_q[gw][PC_TEN];
        assign cinc_oh[gw]      = act_w[gw] && wr_sel_oh_q[gw]
                               && lvr_inc_q[gw][PC_CPY];
        // The outstanding-LSU counter counts GLOBAL ops only and is NOT
        // suppressed by an all-zero mask: the op really occupies a coalescer
        // entry and entry-retire really releases it (§4.3, §8).
        assign linc_oh[gw]      = act_w[gw] && wr_sel_oh_q[gw]
                               && lvr_linc_q[gw];
    end
    endgenerate

    // The previous cycle's set, kept two ways: per warp for this rank's own
    // RAW/WAW compare (warp-local, no broadcast), and collected once for the
    // instruction buffer's maintenance port. The collected form is registered
    // off the per-warp faces (an OR and one 8:1 select into flops, off every
    // critical path); it describes the same set the scoreboard commits at
    // this edge.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            set_prev_oh_q    <= '0;
            set_prev_valid_q <= 1'b0;
        end else begin
            set_prev_oh_q    <= sb_set_oh;
            set_prev_valid_q <= |sb_set_oh;
        end
    end

    // no-reset: `set_prev_rd_q[w]` is read only under `set_prev_oh_q[w]`
    // (reset), and the exported pair only under `set_prev_valid_q` (reset).
    always_ff @(posedge clk) begin
        set_prev_rd_q    <= lvr_rd_q;
        set_prev_warp_q  <= a_warp;
        set_prev_reg_q   <= lvr_rd_q[a_warp];
    end

    // ---- the binding writeback bitmap --------------------------------------
    // Shift toward bit 0 (retiring the cycle that has arrived), then set this
    // record's reservation at its constant position.
    logic [BM_LEN-1:0] bitmap_shift;
    logic [BM_LEN-1:0] bitmap_res;
    assign bitmap_shift = {1'b0, bitmap_q[BM_LEN-1:1]};
    assign bitmap_res = act
        ? (({BM_LEN{rec_res_cls[RC_ALU]}}  & BM_RES_ALU)
         | ({BM_LEN{rec_res_cls[RC_MUL]}}  & BM_RES_MUL)
         | ({BM_LEN{rec_res_cls[RC_SFU]}}  & BM_RES_SFU)
         | ({BM_LEN{rec_res_cls[RC_DIV]}}  & BM_RES_DIV)
         | ({BM_LEN{rec_res_cls[RC_SHLD]}} & BM_RES_SHLD))
        : {BM_LEN{1'b0}};

    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            bitmap_q <= '0;
        end else if (run) begin
            bitmap_q <= bitmap_shift | bitmap_res;
        end
    end

    // ---- the per-unit spacing countdowns (§4.3) ----------------------------
    // Decrement-or-arm in one expression, arming with the spacing MINUS TWO
    // (the two cycles between evaluation and arming are the bypass's). ALU has
    // no countdown at all — it is fully pipelined and bounded only by the
    // bitmap.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            busy_mul_q <= '0;
            busy_sfu_q <= '0;
            busy_lst_q <= '0;
            busy_div_q <= '0;
        end else if (run) begin
            busy_mul_q <= (act && rec_arm[UC_MUL]) ? CD_MUL_ARM
                        : (busy_mul_q != '0) ? (busy_mul_q - CD_MUL_ONE) : '0;
            busy_sfu_q <= (act && rec_arm[UC_SFU]) ? CD_SFU_ARM
                        : (busy_sfu_q != '0) ? (busy_sfu_q - CD_SFU_ONE) : '0;
            busy_lst_q <= (act && rec_arm[UC_LST]) ? CD_LST_ARM
                        : (busy_lst_q != '0) ? (busy_lst_q - CD_LST_ONE) : '0;
            // DIVIDE's slot is the elig->accept TRAVEL WINDOW, not an
            // occupancy: after it elapses the gate hands off to `dv_busy_q`.
            busy_div_q <= (act && rec_arm[UC_DIV]) ? CD_DIV_ARM
                        : (busy_div_q != '0) ? (busy_div_q - CD_DIV_ONE) : '0;
        end
    end

    // ---- the in-flight accounting ------------------------------------------
    // Each count rises when this stage issues to that path and falls when the
    // producer takes one. Both edges are UNGATED by the freeze: the increment
    // rides `act`, which is already frozen with the rest of the stage, and the
    // decrement must land whenever the producer really took an op — a stall
    // does not stop the FIFO consuming what it already holds. The guard on the
    // decrement is a floor, not a clamp on legal traffic: nothing can leave a
    // producer that this stage did not put there.
    //
    // Deliberately NOT cleared by `fl_flush` (module header).
    generate
    for (gr = 0; gr < int'(PC_N); gr++) begin : g_ift
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                ift_q[gr] <= '0;
            end else begin
                ift_q[gr] <= ift_q[gr]
                           + ((act && rec_inc[gr]) ? IFT_ONE : '0)
                           - ((ift_take[gr] && (ift_q[gr] != '0)) ? IFT_ONE : '0);
            end
        end
    end
    endgenerate

    // The producers' free-running totals, one cycle back, so a CHANGE is that
    // producer's take. Ungated for the same reason the decrement is.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            st_pushes_r  <= '0;
            sm_compl_r   <= '0;
            ten_pushes_r <= '0;
            cp_pushes_r  <= '0;
        end else begin
            st_pushes_r  <= st_fifo_pushes_q;
            sm_compl_r   <= sm_completions_q;
            ten_pushes_r <= ten_pushes_q;
            cp_pushes_r  <= cp_pushes_q;
        end
    end

    // ---- the logical (non-frozen) cycle counter ----------------------------
    // The one clock authority for every reserved-SHLD deadline (§4.7's
    // single-clock-authority note). It advances on every non-frozen cycle
    // INCLUDING a panic-inhibited one, which is the sim's ordering.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            logical_cycle_q <= '0;
        end else if (adv) begin
            logical_cycle_q <= logical_cycle_q + LC_ONE;
        end
    end

    // ---- the pipelined-reservation predictor -------------------------------
    // Valid only while every op in the shared path is a reserved load on
    // schedule; any unreserved shared op invalidates it until the path drains
    // and the next reservation re-arms it. A reservation taken off a stale
    // prediction simply completes late and falls back — the predictor affects
    // whether a reservation is attempted, never correctness.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            pred_valid_q <= 1'b0;
            pred_cd_q    <= '0;
        end else if (run) begin
            if (if_shld_res) begin
                pred_valid_q <= 1'b1;
                pred_cd_q    <= PRED_CD_ARM;
            end else begin
                if (if_shared_unres) pred_valid_q <= 1'b0;
                if (pred_cd_q != '0) pred_cd_q    <= pred_cd_q - PRED_CD_ONE;
            end
        end
    end

    // =========================================================================
    // The issue face, its sidebands, the fault face
    // =========================================================================

    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            is_valid_q <= 1'b0;
        end else if (run) begin
            is_valid_q <= act_dispatch;
        end
    end

    // no-reset: the bundle is consumed only when `is_valid_q` (reset) is set.
    always_ff @(posedge clk) begin
        if (act_dispatch) begin
            is_bundle_q <= bundle_d;
        end
    end

    // no-reset: `tmrow_q` is consumed only alongside a TMEM-referencing
    // bundle. The enable is the bundle's own (`act_dispatch`), not a
    // writer-only qualifier: `TMEMRD` resolves against the same base (§2.5)
    // and dispatches to the ALU, so a writer-only load would leave its slot
    // carrying an unrelated op's row (port comment).
    always_ff @(posedge clk) begin
        if (act_dispatch) begin
            tmrow_q <= act_tmrow;
        end
    end

    // The CPSHAPE marker rides the issue face's own timing: set exactly when
    // the dispatched bundle is a CPSHAPE, clear otherwise, frozen with the
    // stage (§2.7.1).
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            cps_valid_q <= 1'b0;
        end else if (run) begin
            cps_valid_q <= act_dispatch && ae.is_cpshape;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            swb_valid_q <= 1'b0;
        end else if (run) begin
            swb_valid_q <= if_shld_res;
        end
    end

    // no-reset: consumed only when `swb_valid_q` (reset) is set. Stamped from
    // the same clock read the predictor takes.
    always_ff @(posedge clk) begin
        if (if_shld_res) begin
            swb_deadline_q <= logical_cycle_q + SHLD_WB_STAMP;
        end
    end

    // The §4.8.1 step-1 fault registration, minus §4.8.3's one carve-out.
    // `rec_ecall_ret` is the acting warp's retirement bit — one AND-OR of two
    // registered planes at the head of this rank, the same shape every other
    // record fact takes — and it suppresses the CAUSE-0x2 ARM ALONE: an
    // INVALID that reached issue behind its own warp's terminating ECALL is
    // fetch-ahead padding off the committed path, and the scheduler retires it
    // silently. The record still acted, so the entry is still issue-consumed
    // and the cycle still spent; only the panic is withheld. EBREAK is
    // untouched (its cause is `r31`, not a decode verdict), and so is every
    // INVALID whose warp has not ECALLed.
    logic rec_ecall_ret;
    logic pf_fire;
    assign rec_ecall_ret = |(wr_sel_oh_q & ecall_ret_q);
    assign pf_fire       = act && rec_fault
                        && !(rec_fault_inv && rec_ecall_ret);

    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            pf_valid_q <= 1'b0;
        end else if (run) begin
            pf_valid_q <= pf_fire;
        end
    end

    // no-reset: consumed only when `pf_valid_q` (reset) is set.
    always_ff @(posedge clk) begin
        if (pf_fire) begin
            pf_warp_q  <= a_warp;
            // §4.8.3: 0x2 = illegal / unrecognized instruction. EBREAK's
            // architectural cause is `r31` lane 0, which only the controller
            // can read (see the port group).
            pf_cause_q <= rec_fault_inv ? 4'h2 : 4'h0;
        end
    end

endmodule
