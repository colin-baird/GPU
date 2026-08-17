// warp_scheduler — the §4.3 ISSUE STAGE as one module: the loose round-robin
// scan, the whole of §4.3's issue bookkeeping (the per-unit spacing
// countdowns, the binding writeback-slot bitmap, the four FIFO-occupancy
// gates, the SHLD reserved-writeback gate), the §4.3 branch shadow, the §4.9
// barrier park/release, the §4.8.1 fault-registration arms, and the §2.5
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
// THE CYCLE — SPECULATIVE ELIGIBILITY, LATE RESOLVE (rows 6/7/16)
//
// The decision recurrence — who issues at N determines who is eligible at
// N+1 — is this stage's irreducible loop, and any shape that reconciles the
// previous decision as a serial PREFIX of the next pick puts the whole
// reconciliation in front of the scan. The loop is inverted instead: each
// warp's NEXT-cycle eligibility is computed under EVERY possible
// current-cycle outcome, in parallel with the pick (the hypotheses need no
// winner), and the winner one-hot resolves the hypotheses at the tail of
// the cycle through narrow AND-OR selects. The in-loop serial content is
// pick -> late-select -> register, and nothing else.
//
//   during N    THE PICK selects the first eligible warp in round-robin
//               order from the REGISTERED per-warp ready verdicts (resolved
//               during N-1) conjoined with the LIVE terms — one narrow gate
//               level, then the rotate/encode/rotate-back core. The winner
//               pops its buffer, and its narrow record registers at N's
//               edge together with the captured head face.
//               In parallel, THE RESOLVE evaluates every warp's eligibility
//               for cycle N+1 from COMMITTED state plus the in-flight
//               record: BOTH head-face entries of every warp (the per-warp
//               hypothesis pair) and BOTH polarities of every
//               shared-resource verdict. All the wide arithmetic lives
//               here — the scoreboard's indexed reads, the occupancy sums
//               and cap compares, the counter threshold compares, the
//               bitmap refuse tests — and none of it waits on the pick.
//               When the pick lands, the LATE SELECTS collapse the
//               hypothesis space: per warp, the pop bit picks which entry
//               is live next cycle; per shared resource, the winner's
//               registered class picks which precomputed polarity binds.
//               The resolved verdicts register at N's edge as the ready
//               state the next pick reads.
//   during N+1  ACT. The record drives the bundle mux, the scoreboard
//               set/increment faces, the bitmap reservation, the countdown
//               arming, the issued totals and the SHLD deadline stamp.
//   at N+1's edge the ACT-rank state lands, including the issue face.
//   during N+2  the issue face stands: `is_valid_q` + `is_bundle_q`, which
//               `opcol` reads (opcol.sv:36-40) and holds frozen through a
//               stall.
//
// THE SCHEDULE IS THE THREE-RANK MACHINE'S, CYCLE FOR CYCLE. A candidate
// resolved during cycle E is decided at E+1 and acts at E+2 — exactly the
// ELIG -> SELECT -> ACT walk the §4.7 offsets are anchored to — so every
// offset constant, arming value, reservation position and deadline stamp
// below is unchanged (issue_pkg: ALU 8 / MUL 15 / SFU 28 / DIVIDE 279 /
// SHLD 14, BITMAP_LEN 280, travel window 5). What changed is only WHERE the
// reconciliation of the in-flight decision happens: at the tail of the
// resolve cycle, keyed by the pick's own one-hot, instead of at the head of
// the following cycle's scan.
//
// THE HYPOTHESIS SPACE FACTORIZES, AND THAT IS WHAT MAKES IT CHEAP.
//
//   PER-WARP-LOCAL terms — RAW/WAW against the warp's own pending row, its
//   own counter thresholds, its own head classes — depend on the decision
//   only through WHETHER THIS WARP ITSELF WON. Two hypotheses per warp:
//   won (judge the entry behind the head, `hd1`) and lost (judge the head,
//   `hd0`) — which IS the two-deep head face's verdict pair. The winner's
//   instruction under the won hypothesis is the warp's OWN `hd0`, so its
//   effects are precomputed intra-face and folded into the hd1 verdict.
//
//   SHARED-RESOURCE terms — the four FIFO occupancies, the unit spacing
//   countdowns, the bitmap slots, the SHLD path predicate — depend only on
//   the WINNER'S CLASS, not on which warp won. Each verdict is precomputed
//   in both polarities against committed state ("as-is" and "the winner
//   targets my resource"), and the late select keys on an AND-OR of the
//   winner one-hot against the eight registered head classes — a couple of
//   gate levels, no record decode.
//
// THE HEAD FACE IS TWO ENTRIES DEEP, AND THAT IS WHAT MAKES THIS LEGAL.
// Eligibility is computed one cycle before it is used, so a warp's verdict
// must describe the entry a same-cycle win leaves at its head. With a
// ONE-deep face that is unimplementable at full throughput — the winner's
// next entry would be unknown and ONE WARP COULD ISSUE ONLY EVERY OTHER
// CYCLE. With two entries the resolve evaluates both and the pop bit
// selects; sustained one-issue-per-cycle from a single warp is exact.
// `hd_pop` advances the pair by one, so the producer presents cycle N's
// `hd1` as cycle N+1's `hd0`.
//
// THE WINNER IS ALWAYS THE LIVE HEAD, which is what keeps the ACT rank's
// capture unchanged: a warp selected at N is selected because its resolved
// verdict passed, and the entry that verdict describes IS `hd0_entry_q` at
// N (the buffer advanced at N-1's edge if it was popped). The pick cycle
// therefore captures `hd0_entry_q` wholesale, and the ACT rank muxes that
// capture by the registered one-hot.
//
// ---------------------------------------------------------------------
// THE EQUIVALENCE, STATED HONESTLY (read this before trusting a cycle count)
//
// In STEADY STATE this machine is cycle-identical to a single-cycle issue
// stage with TWO extra output registers: it selects the same warp on the
// same cycle, and every consequence lands two cycles later. That is exact for
// every gate this stage OWNS, because the in-flight resolve below covers both
// in-flight records.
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
// `par_conflict` is the ONE producer term that moves in BOTH directions — the
// orchestrator's published two-ahead drain parity can claim a slice this stage
// already judged free — so registering it early would be a correctness bug,
// not a latency one. It is therefore evaluated LIVE at the pick, on a parity
// bit the resolve precomputed. `active_q`, the barrier arrival plane and
// `shadow_q` are live at the pick too: each is one bit per warp, each can go
// free -> blocked (an ECALL deactivation, an arrival, a shadow set), and each
// is cheap enough to read at the point of use.
//
// ---------------------------------------------------------------------
// THE IN-FLIGHT RESOLVE (correctness-critical; the whole list)
//
// A candidate resolved at cycle E is decided at E+1, acts at E+2 and commits
// at E+2's edge. So when it is resolved, TWO decisions are unaccounted in
// committed state:
//
//   RECORD A, decided at E-1. It is in `wr_*_q` DURING cycle E (it is the
//             record the ACT rank is acting on), so the resolve reads it
//             directly. Every term below marked (A) is a plain register
//             read at the head of the resolve.
//   RECORD B, decided DURING E — by the very pick this resolve runs beside.
//             It is resolved at the tail of E by the pick's own one-hot,
//             through the hypothesis machinery above. Every term below
//             marked (B) is a late select; NO next-cycle correction of a
//             stale verdict exists anywhere in this module.
//
// Term by term:
//
//   SCOREBOARD RAW/WAW  (A) the resolve conjunction ORs in "A targets this
//                       warp and its `rd` matches this candidate's rs1, rs2
//                       or (for a writer) rd", off the same `wr_set_arm_q`
//                       the ACT rank fires the set with.
//                       (B) PER-WARP-LOCAL: B can only conflict with a
//                       candidate of its OWN warp, and when B pops warp w
//                       the candidate is w's hd1 while B itself is w's hd0
//                       — both entries of one face at one resolve cycle.
//                       The comparison is precomputed intra-face
//                       (`sw_raw_pre`) and folded into the won-hypothesis
//                       verdict, selected by the warp's own pop bit.
//   TWAIT / CPWAIT /    (A) the threshold compare adds A's increment when A
//   LSU BUDGET          names this warp. (B) same intra-face precompute — the
//                       hd1 threshold is evaluated against the counter plus
//                       hd0's own increment, selected by the pop bit.
//   UNIT COUNTDOWNS     (A) the gate ORs "A targets this unit". (B) the late
//                       select ORs the candidate's unit one-hot against the
//                       winner's arming classes, read from the ready planes
//                       by the winner one-hot. The arming value absorbs the
//                       rest: each countdown is armed with its spacing MINUS
//                       TWO, because the two cycles between a resolve and
//                       its arming are covered by records A and B instead.
//   OCCUPANCY (x4)      COMPUTE BOTH, SELECT LATE. Each path's cap compare
//                       is evaluated TWICE — once for the committed count
//                       plus A, once for that plus one more — and the late
//                       select picks by the winner's own increment bit, then
//                       ORs the candidate's path one-hot against the four
//                       picked verdicts. All the arithmetic runs beside the
//                       pick; after it, a mux and an OR.
//   BITMAP              A candidate at §4.7 offset OFF collides with an
//                       in-flight record at offset OFF+2 (A) or OFF+1 (B).
//                       (A) is a compare against A's class; (B) is a
//                       constant class-pair mask applied to the winner's
//                       reservation class. Both are written generically from
//                       the offset table so a geometry change cannot
//                       silently drop a pair; at the shipped offset set
//                       {8, 14, 15, 28, 279} the only colliding pair is an
//                       in-flight MULTIPLY (15) against a candidate SHLD
//                       (14), and no pair differs by two at all.
//   SHLD PREDICTOR      (A) the committed predictor is overridden from A's
//                       record. (B) B's effect collapses to a single term:
//                       any shared op the winner issues makes the path
//                       non-empty AND invalidates the prediction, so the
//                       path predicate is forced false by one mux on the
//                       winner's shared-increment bit; the slot itself rides
//                       the class-pair mask above.
//   TMEM BASE (parity)  (B) a TMEMBASE the winner consumes has not reached
//                       `tmem_base_q` when hd1's row parity is formed, so the
//                       hd1 parity bit is precomputed against hd0's own
//                       immediate whenever hd0 is a TMEMBASE (intra-face,
//                       selected by the pop bit like every same-warp term).
//
// Branch shadow, barrier arrival, the pop and the round-robin pointer are all
// pick-cycle writes read live at the pick itself, so they need no resolve
// term at all.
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
//   THE §4.9 RELEASE EQUALITY is computed one cycle ahead, in the same
//   compute-both-select-late shape as everything else here. Its operands are
//   this stage's own next-state vectors, and the ONLY late contribution is
//   the winner's possible barrier arrival — at most one bit — so both
//   popcount equalities (with and without that arrival) are formed early
//   from committed state and the winner one-hot selects between them at the
//   tail of the cycle. Only §5.7's quiescence pin stays live, ANDed at the
//   point of use. The release fires on exactly the cycle it always did.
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
// `wb_stall` is the single freeze and it is TOTAL: on a stalled cycle nothing
// in this module mutates — no rank evaluates, decides or acts, the bitmap does
// not shift, no countdown decrements, no logical-cycle increment, no barrier
// arrival or release, no side-state write — and the issue register HOLDS the
// instruction already presented (clearing it would lose the issue, which is
// exactly why the stall is global). The ACT rank's combinational faces
// (`sb_set_en`, the three increments) are gated by the same freeze, so the
// winner record's effects land EXACTLY ONCE however long the stall runs.
//
// THE SCOREBOARD IS NOT FROZEN and this module never gates it: it is a
// separate block whose commit is un-gated by design (§8, row 8), and the only
// faces this module drives into it are increments, which by construction
// cannot occur on a stalled cycle because issue is what the stall freezes.
//
// The TWO EXCEPTIONS to the freeze, both inbound clears of the branch shadow,
// are the sim's: `bs_clear` (the ALU's correct-resolve) and `rdz_clear`
// (fetch's redirect-applied) land on the cycle they are asserted, stalled or
// not, because the sim's `BranchShadowTracker` commits un-gated
// (timing_model.cpp's ungated `branch_tracker_.commit()`) and the ALU's
// resolve block runs on stalled cycles. Gating them here would cost a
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
// state: shadow, barrier arrivals, the issue face and its sidebands, the
// fault face, the diagnostics, the bitmap, the countdowns, the round-robin
// pointer, the logical clock, the SHLD predictor and the resolved ready
// verdicts. It deliberately does NOT clear:
//   - `active_q` — warp residency is not scheduling state; §4.8.1 step 6
//     marks warps inactive after the DRAIN, and that is the controller's.
//   - `tmem_base_q` — architectural per-warp state cleared at CTRL.RESET /
//     kernel launch (§6.6), not by a pipeline flush.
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
// THE SCAN (the sim's gate order, warp_scheduler.cpp:347-723)
//
//   inactive -> barrier-parked -> head-empty -> branch shadow -> scoreboard
//   RAW/WAW -> TWAIT hold -> CPWAIT hold -> the per-unit structural gate ->
//   TMEMRD row-parity
//
// and the first eligible warp in round-robin order wins. All eight warps'
// conjunctions are evaluated in PARALLEL here where the sim walks them in a
// loop; the two are exactly equivalent because the sim's loop mutates nothing
// but its diagnostics — every bookkeeping write happens AFTER the loop, so
// every warp in one scan reads identical state. The order survives the
// resolve split: the live terms sit at the positions their gates occupy, and
// the registered ready verdict carries the rest in the same priority.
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
// countdown arming and no operand collection: BARRIER (parks the warp),
// TWAIT and CPWAIT (once past their counter holds), TMEMBASE (latches the
// per-warp base from imm12) and the two fault arms EBREAK / INVALID. `ECALL`
// is NOT issue-consumed — it dispatches as a SYSTEM op and its warp
// deactivation returns on the `deact_*` face (§6.5). `CPSHAPE` is not
// issue-consumed either: it dispatches to the ALU as a no-rd op, and its
// architectural effect lands on the dispatch side (§2.7.1) — see below.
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
// Fetch/decode (the instruction buffers, D4 as revised for the two-deep face),
// the reconvergence unit (the active masks, D3) and the panic controller (D5)
// do not exist. Their faces are real ports here, driven by the TB, and each is
// tagged PROVISIONAL in the port list. Four contracts the future decode side
// inherits, all relied on by the gates below and none checkable here:
//   - THE FACE IS TWO DEEP AND ADVANCES BY ONE PER POP. `hd1_*` of cycle N
//     must be `hd0_*` of cycle N+1 whenever `hd_pop` pulses at N. A buffer
//     holding one instruction presents it as hd0 with hd1 invalid.
//   - UNUSED SOURCE FIELDS READ x0. The scoreboard RAW test indexes
//     `pending_q[w]` with `rs1` and `rs2` unconditionally, exactly as `opcol`
//     drives both GPRF read ports unconditionally (§4.4). Bit 0 of every
//     warp's pending word is a constant zero, so an unused field set to x0
//     reads harmlessly — and one set to anything else would false-block.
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
    // the head, `hd1` the one behind it, and the resolve evaluates both so
    // the late select can keep whichever the pop left live. Each face is
    // carried FLAT and unpacked internally (a packed array OF a packed struct
    // is outside the frontend-intersection subset; a flat vector sliced into
    // an `ib_entry_t` is not).
    input  logic [NUM_WARPS-1:0]                   hd0_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    input  logic [NUM_WARPS-1:0]                   hd1_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,

    // Per-warp ACTIVE MASK in (REGISTERED forward). PROVISIONAL: divergence
    // mask + RPC stack storage is deferred to the front end (D3), so the mask
    // rides beside the head face as TB-supplied PER-WARP state — it is warp
    // divergence state, not per-instruction state, so one mask serves both
    // face entries. Read for exactly two things: the issued bundle's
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
    // frozen by `wb_stall`, which freezes that producer too.
    input  logic                                   deact_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           deact_warp_q,

    // ---- branch-shadow clears in (COMBINATIONAL backward) -----------------
    // `bs_clear` is `alu_unit`'s correct-resolve pulse (§4.2/§4.3, row 5) —
    // a real pin at composition. `rdz_clear` is fetch's redirect-applied
    // clear, deferred one cycle from a mispredict so the scheduler keeps
    // seeing the shadow through the redirect (§4.3) — PROVISIONAL, fetch does
    // not exist. Both are exempt from the freeze (see the header).
    input  logic [NUM_WARPS-1:0]                   bs_clear,
    input  logic [NUM_WARPS-1:0]                   rdz_clear,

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
    // finished SHST) and the §5.7 store-drain quiescence the barrier release
    // ANDs against.
    input  logic [$clog2(SMEM_FIFO_DEPTH+1)-1:0]   sm_fifo_size_q,
    input  logic [$clog2(SMEM_FIFO_DEPTH+1):0]     sm_completions_q,
    input  logic                                   sm_store_path_quiescent_q,

    // ---- TMEM row-parity verdict in (REGISTERED forward) ------------------
    // The tensor orchestrator's published two-cycles-ahead drain-read parity
    // (§4.3's TMEMRD gate, §7.1): bit 0 = the EVEN row slice is claimed at
    // the candidate's execute cycle, bit 1 = the ODD slice. The scheduler
    // indexes it with the candidate's own resolved row parity — the sim's
    // `current_tmemrd_port_conflict(row & 1, 2)` reduced to the predicate
    // itself. THE ONE PRODUCER TERM READ LIVE AT THE PICK: it is the
    // only inbound gate that can go free -> blocked without this stage acting,
    // so registering it a rank early would be a correctness bug rather than a
    // latency one (module header). PROVISIONAL: the lookahead pin does not
    // exist on `tensor_cmd_fe` yet, so the TB drives the verdict.
    input  logic [1:0]                             par_conflict,

    // ---- scoreboard query in (REGISTERED forward, §8) ---------------------
    // Committed planes. Every read below is a combinational index INTO
    // registered state, never a wire race with the producer.
    input  logic [NUM_WARPS-1:0][dispatch_pkg::NUM_REGS-1:0] pending_q,
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_tensor_q,
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_copy_q,
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_lsu_q,

    // ---- scoreboard write faces out (REGISTERED-forward style, §8) --------
    // Presented during the ACT cycle, latched by `scoreboard` at that cycle's
    // edge. `sb_set_en` carries §8's whole arming rule EXCEPT the x0
    // term (which is the scoreboard's): `has_rd && rd != 0`, minus the
    // fully-inactive-GLOBAL-LOAD suppression, which is THIS module's one
    // home. `linc_en` counts GLOBAL memory ops only — a shared op reaches
    // neither the coalescer nor the gather file — and is NOT suppressed by
    // the mask: the op really occupies a coalescer entry and entry-retire
    // really releases it.
    output logic                                   sb_set_en,
    output logic [issue_pkg::WARP_W-1:0]           sb_set_warp,
    output logic [dispatch_pkg::DEST_W-1:0]        sb_set_reg,
    output logic                                   tinc_en,
    output logic [issue_pkg::WARP_W-1:0]           tinc_warp,
    output logic                                   cinc_en,
    output logic [issue_pkg::WARP_W-1:0]           cinc_warp,
    output logic                                   linc_en,
    output logic [issue_pkg::WARP_W-1:0]           linc_warp,

    // ---- the issue face out (REGISTERED forward, §4.3/§4.4) ---------------
    // `opcol`'s input face, held frozen through a stall by this module's own
    // freeze (opcol.sv:36-40 states the contract from the consumer side).
    output logic                                   is_valid_q,
    output dispatch_pkg::dispatch_bundle_t         is_bundle_q,

    // ---- issue sidebands out (REGISTERED forward, all PROVISIONAL) --------
    // Each rides BESIDE the issue face for one op and needs the same two-edge
    // delay through operand collect that the bundle takes before its consumer
    // sees it; that delay is the composition's, not this module's.
    //
    // `tmrow_q` — the §2.2/§7.1 effective TMEM row of a tensor writer,
    // (tmem_base + imm12) wrapped to 12 bits ONCE. Consumer:
    // `tensor_cmd_fe`'s effective_row.
    output logic [11:0]                            tmrow_q,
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
    // with the sim's `current_diagnostics()` at L2 replay and L3 lockstep.
    output logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] diag_q,

    // ---- backward control in (COMBINATIONAL: `wb_arbiter`, §4.7) ----------
    // Asserted = blocking. The single freeze; see the header.
    input  logic                                   wb_stall
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int unsigned WARP_W   = issue_pkg::WARP_W;
    localparam int unsigned DEST_W   = dispatch_pkg::DEST_W;
    localparam int unsigned LANES    = dispatch_pkg::LANES;
    localparam int unsigned ENT_W    = issue_pkg::IB_ENTRY_W;
    localparam int unsigned CNT_W    = issue_pkg::OUTSTANDING_W;
    localparam int unsigned BM_LEN   = issue_pkg::BITMAP_LEN;      // 280
    localparam int unsigned BUNDLE_W = dispatch_pkg::BUNDLE_W;     // 128

    // The face depth. Two entries per warp is the D4-revised contract; the
    // verdict pair, the live select and the intra-face same-warp bypass all
    // key on it, so it is named rather than spelled 2 throughout.
    localparam int unsigned FACE_D = 2;

    // §4.7 offsets as plain integers — every bitmap position below is one of
    // these, used as a CONSTANT index into the shifting array.
    localparam int unsigned OI_ALU  = issue_pkg::WB_OFF_ALU;       // 8
    localparam int unsigned OI_MUL  = issue_pkg::WB_OFF_MULTIPLY;  // 15
    localparam int unsigned OI_SFU  = issue_pkg::WB_OFF_SFU;       // 28
    localparam int unsigned OI_DIV  = issue_pkg::WB_OFF_DIVIDE;    // 279
    localparam int unsigned OI_SHLD = issue_pkg::WB_OFF_SHLD;      // 14

    // The five reservation classes, as one-hot bit positions in the winner
    // record. A record reserves at most one. The first four are known from
    // the entry alone; SHLD's depends on the predictor and the winner, so it
    // is settled in the late resolve.
    localparam int unsigned RC_ALU  = 0;
    localparam int unsigned RC_MUL  = 1;
    localparam int unsigned RC_SFU  = 2;
    localparam int unsigned RC_DIV  = 3;
    localparam int unsigned RC_SHLD = 4;
    localparam int unsigned RC_N    = 5;
    localparam int unsigned RC4_N   = 4;   // the entry-resolvable subset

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

    // Offset width, wide enough for the largest offset plus two (the bypass
    // compares against `offset + 1` and `offset + 2`).
    localparam int unsigned OFF_W = $clog2(issue_pkg::WB_OFF_DIVIDE + 3);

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

    // ONE width for all four "committed depth + in-transit + 1 > cap"
    // comparisons: two bits above the widest term either side can present, so
    // no sum can alias and the four gates read identically.
    localparam int unsigned OCC_W = ((TEN_SZ_W > IFT_W) ? TEN_SZ_W : IFT_W) + 2;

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

    // The five offsets in record A's compare width, plus the "+2" forms its
    // depth tests against.
    localparam logic [OFF_W-1:0] OFF_ALU_S   = OFF_W'(OI_ALU);
    localparam logic [OFF_W-1:0] OFF_MUL_S   = OFF_W'(OI_MUL);
    localparam logic [OFF_W-1:0] OFF_SFU_S   = OFF_W'(OI_SFU);
    localparam logic [OFF_W-1:0] OFF_DIV_S   = OFF_W'(OI_DIV);
    localparam logic [OFF_W-1:0] OFF_SHLD_S  = OFF_W'(OI_SHLD);
    localparam logic [OFF_W-1:0] OFF_ALU_P2  = OFF_W'(OI_ALU  + 2);
    localparam logic [OFF_W-1:0] OFF_MUL_P2  = OFF_W'(OI_MUL  + 2);
    localparam logic [OFF_W-1:0] OFF_SFU_P2  = OFF_W'(OI_SFU  + 2);
    localparam logic [OFF_W-1:0] OFF_DIV_P2  = OFF_W'(OI_DIV  + 2);
    localparam logic [OFF_W-1:0] OFF_SHLD_P2 = OFF_W'(OI_SHLD + 2);

    // Record B's bitmap collisions as CONSTANT class-pair masks: a winner of
    // class c blocks a candidate of class c' exactly when OFF(c) equals
    // OFF(c') + 1 (the winner's resolve is one cycle ahead). Generated from
    // the offset table itself — each mask is {SHLD, DIV, SFU, MUL, ALU} in
    // RC_* bit order — so a geometry change cannot silently drop a pair. At
    // the shipped set only BLKS_OF_MUL[RC_SHLD] is 1 (15 == 14 + 1); the
    // rest reduce to constant zeros.
    localparam logic [RC_N-1:0] BLKS_OF_ALU  = {(OI_ALU  == OI_SHLD + 1),
                                                (OI_ALU  == OI_DIV  + 1),
                                                (OI_ALU  == OI_SFU  + 1),
                                                (OI_ALU  == OI_MUL  + 1),
                                                (OI_ALU  == OI_ALU  + 1)};
    localparam logic [RC_N-1:0] BLKS_OF_MUL  = {(OI_MUL  == OI_SHLD + 1),
                                                (OI_MUL  == OI_DIV  + 1),
                                                (OI_MUL  == OI_SFU  + 1),
                                                (OI_MUL  == OI_MUL  + 1),
                                                (OI_MUL  == OI_ALU  + 1)};
    localparam logic [RC_N-1:0] BLKS_OF_SFU  = {(OI_SFU  == OI_SHLD + 1),
                                                (OI_SFU  == OI_DIV  + 1),
                                                (OI_SFU  == OI_SFU  + 1),
                                                (OI_SFU  == OI_MUL  + 1),
                                                (OI_SFU  == OI_ALU  + 1)};
    localparam logic [RC_N-1:0] BLKS_OF_DIV  = {(OI_DIV  == OI_SHLD + 1),
                                                (OI_DIV  == OI_DIV  + 1),
                                                (OI_DIV  == OI_SFU  + 1),
                                                (OI_DIV  == OI_MUL  + 1),
                                                (OI_DIV  == OI_ALU  + 1)};
    localparam logic [RC_N-1:0] BLKS_OF_SHLD = {(OI_SHLD == OI_SHLD + 1),
                                                (OI_SHLD == OI_DIV  + 1),
                                                (OI_SHLD == OI_SFU  + 1),
                                                (OI_SHLD == OI_MUL  + 1),
                                                (OI_SHLD == OI_ALU  + 1)};

    // Countdown arming values: the spacing MINUS TWO, because the ACT rank
    // arms two cycles after the resolve and both intervening cycles are
    // covered by records A and B instead (issue_pkg's arming note).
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

    localparam logic [OCC_W-1:0] OCC_ONE = 1;
    localparam logic [OCC_W-1:0] LST_CAP = OCC_W'(LDST_FIFO_ENTRIES);
    localparam logic [OCC_W-1:0] SMM_CAP = OCC_W'(SMEM_FIFO_DEPTH);
    localparam logic [OCC_W-1:0] TEN_CAP = OCC_W'(TENSOR_FIFO_DEPTH);
    localparam logic [OCC_W-1:0] CPY_CAP = OCC_W'(COPY_FIFO_DEPTH);
    localparam logic [CNT_W-1:0] CNT_ONE  = 1;
    localparam logic [CNT_W-1:0] GATHER_X = CNT_W'(GATHER_ENTRIES);
    localparam logic [LC_W-1:0]  LC_ONE   = 1;

    // The §4.3 reserved-WRITEBACK offset in the logical clock's width, stamped
    // from the ACT rank and therefore carrying THE SAME RANK COMPENSATION
    // `PRED_CD_ARM` carries. The slot the bitmap reserves is the §4.7 anchor
    // cycle (the resolve, issue_pkg's ELIG) + WB_OFF_SHLD; the stamp is taken
    // two cycles later, when the logical clock already reads anchor + 2, so
    // the constant added there must be the offset MINUS ONE for
    // the stamp to name the reserved cycle on the two-rank stage's convention
    // (the deadline counts its own cycle). Getting this wrong is invisible in
    // the machine today — `smem_unit` ships no deadline-hold face, so nothing
    // consumes the stamp — which is exactly why it is pinned by an authored arm.
    localparam logic [LC_W-1:0] SHLD_WB_STAMP =
        LC_W'(issue_pkg::WB_OFF_SHLD - 1);

    // =========================================================================
    // Freeze / run control
    // =========================================================================

    // `adv`: the cycle is not frozen by the writeback stall. `run`: all three
    // ranks execute — the scan evaluates, the select decides, the record acts.
    // Their gap is exactly the logical-cycle counter, which advances through a
    // panic inhibit (the sim's ordering) but not through a stall.
    logic adv;
    logic run;
    assign adv = !wb_stall;
    assign run = adv && !panic_issue_inhibit;

    // =========================================================================
    // Registered state
    // =========================================================================

    // ---- select-rank state -------------------------------------------------
    logic [NUM_WARPS-1:0]       active_q;
    logic [NUM_WARPS-1:0]       barrier_arrived_q;
    logic [NUM_WARPS-1:0]       shadow_q;
    logic                       rel_eq_q;   // the §4.9 release, one cycle ahead
    logic [NUM_WARPS-1:0][11:0] tmem_base_q;
    logic [WARP_W-1:0]          rr_ptr_q;

    // ---- the resolved per-warp ready state (resolve -> pick) ---------------
    // The output of cycle N's late resolve, read by cycle N+1's pick: for
    // each warp, the verdict on the entry that will be live at its head, with
    // every in-flight effect already folded in. `rdy_blk_q`/`rdy_outc_q`
    // carry the non-live half of the §4.3 conjunction (everything except
    // active / barrier / shadow / TMEMRD parity, which are read live); the
    // narrow class fields both feed the winner record when this warp is
    // picked AND serve as the registered head-class planes the NEXT late
    // resolve keys its winner AND-ORs on.
    logic [NUM_WARPS-1:0] rdy_valid_q;
    logic [NUM_WARPS-1:0] rdy_blk_q;
    logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] rdy_outc_q;
    logic [NUM_WARPS-1:0][RC_N-1:0]  rdy_res_cls_q;
    logic [NUM_WARPS-1:0][DEST_W-1:0] rdy_rd_q;
    logic [NUM_WARPS-1:0][UC_N-1:0]  rdy_arm_q;
    logic [NUM_WARPS-1:0][PC_N-1:0]  rdy_inc_q;
    logic [NUM_WARPS-1:0] rdy_dispatch_q;
    logic [NUM_WARPS-1:0] rdy_set_arm_q;
    logic [NUM_WARPS-1:0] rdy_linc_q;
    logic [NUM_WARPS-1:0] rdy_fault_q;
    logic [NUM_WARPS-1:0] rdy_fault_inv_q;
    logic [NUM_WARPS-1:0] rdy_barrier_q;
    logic [NUM_WARPS-1:0] rdy_tmembase_q;
    logic [NUM_WARPS-1:0] rdy_shadow_set_q;
    logic [NUM_WARPS-1:0][11:0] rdy_tbimm_q;
    logic [NUM_WARPS-1:0] rdy_tmemrd_q;
    logic [NUM_WARPS-1:0] rdy_par_q;

    // ---- the captured head face (the ACT rank's mux source) ----------------
    // A copy of the LIVE head entry and mask faces as they stood on the
    // decision cycle. The ACT rank cannot read the live faces: the winner's
    // buffer popped at its own decision edge, so by the act cycle that warp's
    // head is the NEXT instruction. Only `hd0` is captured, because the
    // winner is always the live head (module header) — the pair exists for
    // the resolve's lookahead, not for the payload.
    logic [NUM_WARPS*ENT_W-1:0]        hd_ent_r;
    logic [NUM_WARPS-1:0][LANES-1:0]   mask_r;

    // ---- the winner record (select -> act) ---------------------------------
    // The selection plus the NARROW control half of the decision. Every field
    // here is either read by the next two cycles' bypass or used by the ACT
    // rank without a mux; the WIDE payload comes from the captured face above.
    //
    // THE BYPASS READS REGISTERS, AND THAT IS THE POINT. Re-deriving these
    // from the captured entry instead — muxing them in the ACT rank, which
    // already muxes that entry for the bundle — was MEASURED and REFUTED: it
    // put the wide capture mux at the front of the bypass chain, which feeds
    // the occupancy arithmetic and hence the whole scan, trading ~2.6 ns at
    // the tail for ~5.2 at the head. The record carries them.
    logic                 wr_valid_q;      // a warp was selected
    logic [NUM_WARPS-1:0] wr_sel_oh_q;     // which one (the ACT rank's select)
    logic                 wr_dispatch_q;   // not issue-consumed: engages opcol
    logic [DEST_W-1:0]    wr_rd_q;
    logic                 wr_set_arm_q;    // §8's set fires (D1 already applied)
    logic [RC_N-1:0]      wr_res_cls_q;    // reservation class, one-hot
    logic [UC_N-1:0]      wr_arm_q;        // countdown arming class, one-hot
    logic [PC_N-1:0]      wr_inc_q;        // occupancy path, one-hot
    logic                 wr_linc_q;       // global LDST  -> outstanding-LSU
    logic                 wr_fault_q;      // EBREAK / INVALID registration
    logic                 wr_fault_inv_q;  // ... which of the two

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
    // `act` is declared beside the record because the resolve reads it too —
    // every record-A term below is qualified by it. One definition, so a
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

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_face
        assign ent_face[gw][0]  = hd0_entry_q[gw*ENT_W +: ENT_W];
        assign ent_face[gw][1]  = hd1_entry_q[gw*ENT_W +: ENT_W];
        assign ent_valid[gw][0] = hd0_valid_q[gw];
        assign ent_valid[gw][1] = hd1_valid_q[gw];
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
    // RECORD A, decoded for the resolve (module header: the (A) terms)
    // =========================================================================

    // The ACT rank's own effects are expressed ONCE, in the ACT rank, and read
    // here — so a gate and the effect it stands in for cannot disagree.
    logic if_res_en;
    assign if_res_en = act && (wr_res_cls_q != {RC_N{1'b0}});

    // Record A's §4.7 offset, reconstructed from its class.
    logic [OFF_W-1:0] if_res_off;
    assign if_res_off = ({OFF_W{wr_res_cls_q[RC_ALU]}}  & OFF_ALU_S)
                      | ({OFF_W{wr_res_cls_q[RC_MUL]}}  & OFF_MUL_S)
                      | ({OFF_W{wr_res_cls_q[RC_SFU]}}  & OFF_SFU_S)
                      | ({OFF_W{wr_res_cls_q[RC_DIV]}}  & OFF_DIV_S)
                      | ({OFF_W{wr_res_cls_q[RC_SHLD]}} & OFF_SHLD_S);

    // The five bitmap refuse tests' early half: the committed bit at this
    // unit's own offset — a flop output at a compile-time constant index —
    // ORed with record A's compare. A candidate resolved now collides with a
    // record resolved TWO cycles ago exactly when that record's offset is
    // two larger.
    logic bm_alu, bm_mul, bm_sfu, bm_div, bm_shld;
    assign bm_alu  = bitmap_q[OI_ALU]
                  || (if_res_en && (if_res_off == OFF_ALU_P2));
    assign bm_mul  = bitmap_q[OI_MUL]
                  || (if_res_en && (if_res_off == OFF_MUL_P2));
    assign bm_sfu  = bitmap_q[OI_SFU]
                  || (if_res_en && (if_res_off == OFF_SFU_P2));
    assign bm_div  = bitmap_q[OI_DIV]
                  || (if_res_en && (if_res_off == OFF_DIV_P2));
    assign bm_shld = bitmap_q[OI_SHLD]
                  || (if_res_en && (if_res_off == OFF_SHLD_P2));

    // The four countdown gates' early half. `> 1` is the post-decrement
    // predicate, and records A and B cover the two cycles between a resolve
    // and its arming.
    logic [UC_N-1:0] cd_a;
    assign cd_a[UC_MUL] = (busy_mul_q > CD_MUL_ONE) || (act && wr_arm_q[UC_MUL]);
    assign cd_a[UC_SFU] = (busy_sfu_q > CD_SFU_ONE) || (act && wr_arm_q[UC_SFU]);
    assign cd_a[UC_LST] = (busy_lst_q > CD_LST_ONE) || (act && wr_arm_q[UC_LST]);
    assign cd_a[UC_DIV] = (busy_div_q > CD_DIV_ONE) || (act && wr_arm_q[UC_DIV]);

    // Which warp record A names, as a one-hot: the record already holds it
    // that way, so the per-warp bypass terms are an AND, not a compare.
    logic [NUM_WARPS-1:0] if_warp_oh;
    assign if_warp_oh = act ? wr_sel_oh_q : {NUM_WARPS{1'b0}};

    // =========================================================================
    // The four occupancy gates (§4.3) — COMPUTE BOTH, SELECT LATE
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
    // EACH GATE IS EVALUATED TWICE, and that is what keeps the arithmetic off
    // the pick's tail entirely. Record A's increment is known at the head of
    // the cycle; the winner's is not (the pick is still running), so both
    // answers are computed beside it and the late select picks between them
    // with one mux on the winner's own increment bit. Compute-both-select-
    // late is the only shape that resolves a same-cycle decision without
    // either stalling or chaining the adders behind the encode.
    logic [PC_N-1:0] ift_take;
    assign ift_take[PC_LDST] = (st_fifo_pushes_q != st_pushes_r);
    assign ift_take[PC_SMEM] = (sm_completions_q != sm_compl_r);
    assign ift_take[PC_TEN]  = (ten_pushes_q     != ten_pushes_r);
    assign ift_take[PC_CPY]  = (cp_pushes_q      != cp_pushes_r);

    // The in-flight count a candidate must respect BEFORE record B: the
    // committed count plus record A's own increment, which lands at this
    // cycle's edge.
    logic [PC_N-1:0][IFT_W-1:0] ift_a;
    generate
    for (gk = 0; gk < int'(PC_N); gk++) begin : g_ift_a
        assign ift_a[gk] = ift_q[gk] + ((act && wr_inc_q[gk]) ? IFT_ONE : '0);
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
    logic [PC_N-1:0][OCC_W-1:0] occ_base;
    assign occ_base[PC_LDST] = {{(OCC_W-LST_SZ_W){1'b0}}, st_fifo_count_q}
                             + {{(OCC_W-IFT_W){1'b0}}, ift_a[PC_LDST]};
    assign occ_base[PC_SMEM] = {{(OCC_W-IFT_W){1'b0}}, ift_a[PC_SMEM]};
    assign occ_base[PC_TEN]  = {{(OCC_W-TEN_SZ_W){1'b0}}, ten_size_q}
                             + {{(OCC_W-IFT_W){1'b0}}, ift_a[PC_TEN]};
    assign occ_base[PC_CPY]  = {{(OCC_W-CPY_SZ_W){1'b0}}, cp_size_q}
                             + {{(OCC_W-IFT_W){1'b0}}, ift_a[PC_CPY]};

    logic [PC_N-1:0][OCC_W-1:0] occ_cap;
    assign occ_cap[PC_LDST] = LST_CAP;
    assign occ_cap[PC_SMEM] = SMM_CAP;
    assign occ_cap[PC_TEN]  = TEN_CAP;
    assign occ_cap[PC_CPY]  = CPY_CAP;

    // Verdict without the winner's increment (`_c`: the candidate's own +1)
    // and with it (`_cw`: candidate + winner). `cp_full_q` is the producer's
    // own verdict, ORed in as belt and braces: implied by the arithmetic at a
    // matched COPY_FIFO_DEPTH, and still correct if the parameter ever drifts.
    logic [PC_N-1:0] occ_full_c;
    logic [PC_N-1:0] occ_full_cw;
    generate
    for (gk = 0; gk < int'(PC_N); gk++) begin : g_occ
        logic extra;
        assign extra = (gk == int'(PC_CPY)) ? cp_full_q : 1'b0;
        assign occ_full_c[gk]  = extra
                              || ((occ_base[gk] + OCC_ONE) > occ_cap[gk]);
        assign occ_full_cw[gk] = extra
                              || ((occ_base[gk] + OCC_ONE + OCC_ONE) > occ_cap[gk]);
    end
    endgenerate

    // The shared path is empty iff nothing this stage issued to it is still in
    // flight — the same running counter the occupancy gate reads.
    logic smem_path_empty_a;
    assign smem_path_empty_a = (ift_a[PC_SMEM] == '0);

    // =========================================================================
    // The SHLD reserved-writeback predicate (§4.3, §4.7) — early half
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
    assign if_shld_res     = act && wr_res_cls_q[RC_SHLD];
    assign if_shared_unres = act && wr_inc_q[PC_SMEM] && !wr_res_cls_q[RC_SHLD];

    // A reservation taken at this cycle's edge sets the countdown to the full
    // reserved distance, which is strictly greater than the predicate's
    // constant, so the bypassed predicate is FALSE — the successor cannot ride
    // a prediction made this same cycle. An in-flight unreserved shared op
    // likewise invalidates.
    logic pred_ok_a;
    assign pred_ok_a = (if_shld_res || if_shared_unres) ? 1'b0 : pred_ok;

    logic smem_path_ok_a;
    assign smem_path_ok_a = smem_path_empty_a || pred_ok_a;

    // =========================================================================
    // Per-warp, per-entry eligibility — THE HYPOTHESIS EVALUATION
    // =========================================================================

    // Everything below is evaluated for BOTH face entries of every warp,
    // combinationally, beside the pick — the two entries ARE the per-warp
    // hypothesis pair (won -> hd1 is live next cycle, lost -> hd0 is), and
    // the late resolve below selects between them by the pop bit. The four
    // LIVE terms (active, barrier, shadow, TMEMRD parity) are deliberately
    // NOT here — they belong to the pick, where they are read at the cycle
    // they govern (module header).
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_blk;        // blocked, early terms
    logic [NUM_WARPS-1:0][FACE_D-1:0][issue_pkg::OUTCOME_W-1:0] ev_outc;
    logic [NUM_WARPS-1:0][FACE_D-1:0][RC4_N-1:0] ev_res4;
    logic [NUM_WARPS-1:0][FACE_D-1:0][UC_N-1:0]  ev_unit;
    logic [NUM_WARPS-1:0][FACE_D-1:0][PC_N-1:0]  ev_path;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_sld;        // reservable-shape SHLD
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_tmemrd;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_par;        // its resolved row parity
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_dispatch;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_set_arm;
    logic [NUM_WARPS-1:0][FACE_D-1:0][DEST_W-1:0] ev_rd;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_linc;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_fault;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_fault_inv;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_barrier;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_tmembase;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_shadow_set;
    logic [NUM_WARPS-1:0][FACE_D-1:0][11:0] ev_tbimm;
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_valid;

    // The intra-face same-warp precompute: hd1 evaluated against hd0's own
    // effects. Under the won hypothesis the winner IS w's hd0 and the
    // candidate IS w's hd1 — both entries of the same face at the same
    // resolve cycle — so the comparison that would otherwise need the
    // winner's identity is a purely local one, applied under the pop bit.
    //
    // THE FOUR TERMS ARE CARRIED SEPARATELY, NOT MERGED. They stand at four
    // different positions in §4.3's gate order and each has its own diagnostic
    // code; folding them into one bit made every one of them report
    // ISO_SCOREBOARD, which is a false divergence against the sim's
    // `current_diagnostics()` at L2 replay and L3 lockstep even though the
    // hold itself is correct. Observability is a contract here, not a comment.
    logic [NUM_WARPS-1:0] sw_raw_pre;
    logic [NUM_WARPS-1:0] sw_twait_pre;
    logic [NUM_WARPS-1:0] sw_cpwait_pre;
    logic [NUM_WARPS-1:0] sw_lsu_pre;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_warp
        // ---- the per-warp counters, with record A's increment folded in ----
        logic [CNT_W-1:0] ten_cnt_a;
        logic [CNT_W-1:0] cpy_cnt_a;
        logic [CNT_W-1:0] lsu_cnt_a;
        assign ten_cnt_a = outstanding_tensor_q[gw]
                         + ((if_warp_oh[gw] && wr_inc_q[PC_TEN]) ? CNT_ONE : '0);
        assign cpy_cnt_a = outstanding_copy_q[gw]
                         + ((if_warp_oh[gw] && wr_inc_q[PC_CPY]) ? CNT_ONE : '0);
        assign lsu_cnt_a = outstanding_lsu_q[gw]
                         + ((if_warp_oh[gw] && wr_linc_q) ? CNT_ONE : '0);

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

            // Fields no gate reads on the evaluation side. `predicted_taken`
            // reconstructs the §4.2 prediction at RESOLVE (the ALU's, out of
            // `op[7]`); `is_ecall` gates nothing because ECALL dispatches like
            // any SYSTEM op and retires on the `deact_*` face; `is_cpshape`
            // gates nothing because CPSHAPE dispatches to the ALU and its
            // shape write is dispatch-side (§2.7.1; module header). `pc`,
            // `op`, `rs1`, `rs2` and `imm`'s upper bits ride the bundle out of
            // the CAPTURED copy in the ACT rank, never from here.
            assign unused_ent_bits[gw][gk] = e.predicted_taken ^ e.is_ecall
                                           ^ e.is_cpshape ^ (^e.pc) ^ (^e.op)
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
            assign consumed = e.is_barrier || e.is_twait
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

            assign ev_valid[gw][gk]      = ent_valid[gw][gk];
            assign ev_dispatch[gw][gk]   = dispatch;
            assign ev_rd[gw][gk]         = e.rd;
            assign ev_set_arm[gw][gk]    = dispatch && wb && !inactive_gload;
            assign ev_barrier[gw][gk]    = e.is_barrier;
            assign ev_tmembase[gw][gk]   = e.is_tmembase;
            assign ev_shadow_set[gw][gk] = dispatch && e.shadow_setting;
            assign ev_fault[gw][gk]      = e.is_ebreak || e.is_invalid;
            assign ev_fault_inv[gw][gk]  = e.is_invalid;
            assign ev_tbimm[gw][gk]      = e.imm[11:0];
            assign ev_tmemrd[gw][gk]     = e.is_tmemrd;

            // Act-rank arming / accounting classes.
            logic is_ldst;
            assign is_ldst = dispatch && (e.unit == dispatch_pkg::UNIT_LDST);
            assign ev_path[gw][gk][PC_LDST] = is_ldst && !e.is_shared;
            assign ev_path[gw][gk][PC_SMEM] = is_ldst && e.is_shared;
            assign ev_path[gw][gk][PC_TEN]  = dispatch && e.is_tensor_writer;
            assign ev_path[gw][gk][PC_CPY]  = dispatch && e.is_cpasync;
            assign ev_linc[gw][gk]          = is_ldst && glob;
            assign ev_unit[gw][gk][UC_LST]  = is_ldst;
            assign ev_unit[gw][gk][UC_MUL]  = dispatch
                                     && (e.unit == dispatch_pkg::UNIT_MULTIPLY);
            assign ev_unit[gw][gk][UC_SFU]  = dispatch
                                     && (e.unit == dispatch_pkg::UNIT_SFU);
            assign ev_unit[gw][gk][UC_DIV]  = dispatch
                                     && (e.unit == dispatch_pkg::UNIT_DIVIDE);

            // The four entry-resolvable reservation classes: this candidate's
            // §4.7 slot when it writes back. Global LDST loads/stores, tensor
            // writers, CPASYNC, the issue-consumed arms and every x0/no-rd op
            // reserve nothing; SHLD's class is the late resolve's, because it
            // depends on the predictor and the winner.
            always_comb begin
                ev_res4[gw][gk] = {RC4_N{1'b0}};
                if (dispatch && wb) begin
                    case (e.unit)
                        dispatch_pkg::UNIT_ALU:      ev_res4[gw][gk][RC_ALU] = 1'b1;
                        dispatch_pkg::UNIT_MULTIPLY: ev_res4[gw][gk][RC_MUL] = 1'b1;
                        dispatch_pkg::UNIT_SFU:      ev_res4[gw][gk][RC_SFU] = 1'b1;
                        dispatch_pkg::UNIT_DIVIDE:   ev_res4[gw][gk][RC_DIV] = 1'b1;
                        default:                     ev_res4[gw][gk] = {RC4_N{1'b0}};
                    endcase
                end
            end

            // A shared LOAD that writes back has the RESERVABLE SHAPE; whether
            // it may actually reserve additionally needs the path predicate,
            // which the winner can flip, so that conjunction is the late
            // resolve's. Stores and x0 loads occupy the unit but never
            // reserve.
            assign ev_sld[gw][gk] = e.is_shared && e.is_load && wb;

            // §2.2/§7.1 resolves a TMEM row as (base + imm) wrapped ONCE to 12
            // bits, but the only thing the scan wants of it is the row's
            // PARITY — and the low bit of a sum is the XOR of its operands'
            // low bits, so the scan needs no adder at all. The ACT rank forms
            // the full row for the sideband, where it is one adder rather than
            // sixteen. hd1's base is hd0's immediate whenever hd0 is the
            // TMEMBASE that precedes it in program order (the in-flight
            // resolve's TMEM-base term).
            logic base_bit;
            if (gk == 0) begin : g_par0
                assign base_bit = tmem_base_q[gw][0];
            end else begin : g_par1
                assign base_bit = h0_tmembase ? h0_tbimm0 : tmem_base_q[gw][0];
            end
            assign ev_par[gw][gk] = base_bit ^ e.imm[0];

            // ---- the registered gate terms, in scan order ------------------
            // RAW on both source fields plus WAW on the destination (§4.3,
            // §8), with record A's set bypassed in. Both source fields are
            // read unconditionally — decode's x0 contract (module header) is
            // what makes that safe, and bit 0 of every pending word is a
            // constant zero. TMMA's rd-as-source already rides `rs2` (a
            // decode-side field mux, §4.4), so it needs no special case here.
            logic g_sb;
            assign g_sb = pending_q[gw][e.rs1]
                       || pending_q[gw][e.rs2]
                       || (wb && pending_q[gw][e.rd])
                       || (act && wr_set_arm_q && if_warp_oh[gw]
                           && ((wr_rd_q == e.rs1) || (wr_rd_q == e.rs2)
                               || (wb && (wr_rd_q == e.rd))));

            // §2.5/§2.7.3: held while the warp's own counter is STRICTLY
            // greater than the unsigned 12-bit threshold; imm == 0 is the full
            // drain. The counter is zero-extended to the immediate's width
            // (OUTSTANDING_W is 8; a counter wider than 12 would make the
            // replication illegal, which is the intended elaboration failure).
            logic g_twait;
            logic g_cpwait;
            assign g_twait  = e.is_twait
                           && ({{(12-CNT_W){1'b0}}, ten_cnt_a} > e.imm[11:0]);
            assign g_cpwait = e.is_cpwait
                           && ({{(12-CNT_W){1'b0}}, cpy_cnt_a} > e.imm[11:0]);

            // The per-unit structural gate, MINUS the terms the winner can
            // flip (the countdowns, the four occupancy verdicts and the SHLD
            // deferral) — those are re-applied in the late resolve from the
            // winner's class, which is what keeps their arithmetic here and
            // their resolution at the cycle's tail.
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
                                         && (lsu_cnt_a >= GATHER_X)) begin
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
                            // the late resolve's.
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

            // The early half of the per-entry chain, first blocking gate
            // wins. The live terms (active / barrier / shadow / parity) are
            // applied at the pick, and the winner-class terms in the late
            // resolve, each at the positions their gates occupy in the sim's
            // order. The else arm keeps `o_struct` so a winner-class refusal
            // can report the candidate's own unit-busy code.
            always_comb begin
                ev_blk[gw][gk] = 1'b1;
                if (g_sb) begin
                    ev_outc[gw][gk] = issue_pkg::ISO_SCOREBOARD;
                end else if (g_twait) begin
                    ev_outc[gw][gk] = issue_pkg::ISO_AT_TWAIT;
                end else if (g_cpwait) begin
                    ev_outc[gw][gk] = issue_pkg::ISO_AT_CPWAIT;
                end else if (g_struct) begin
                    ev_outc[gw][gk] = o_struct;
                end else begin
                    ev_outc[gw][gk] = o_struct;
                    ev_blk[gw][gk]  = 1'b0;
                end
            end

            // hd0's contributions, exported to hd1's intra-face bypass.
            if (gk == 0) begin : g_h0
                assign h0_set_arm  = ev_set_arm[gw][0];
                assign h0_rd       = e.rd;
                assign h0_inc_ten  = ev_path[gw][0][PC_TEN];
                assign h0_inc_cpy  = ev_path[gw][0][PC_CPY];
                assign h0_linc     = ev_linc[gw][0];
                assign h0_tmembase = e.is_tmembase;
                assign h0_tbimm0   = e.imm[0];
            end
        end

        // ---- the intra-face same-warp precompute (record B, won branch) ----
        // hd1 read against hd0's own effects: hd0 is exactly the winner
        // whenever the pick pops this warp, so this is the resolve's
        // same-warp half, closed before the pick lands and applied for one
        // AND on the pop bit.
        issue_pkg::ib_entry_t e1;
        assign e1 = ent_face[gw][1];
        // This view of hd1 exists ONLY for the intra-face bypass, which reads
        // the source fields, the destination, the two counter classes and the
        // memory classification; every other field of hd1 is read by its own
        // `g_ent[1]` instance above. Sunk rather than waived.
        logic unused_e1_sink;
        assign unused_e1_sink = ^{e1.pc, e1.op, e1.unit, e1.predicted_taken,
                                  e1.is_barrier, e1.is_cpwait, e1.is_tmembase,
                                  e1.is_ebreak, e1.is_invalid, e1.is_ecall,
                                  e1.shadow_setting, e1.is_tensor_writer,
                                  e1.is_cpasync, e1.is_cpshape, e1.is_tmemrd,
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

        logic sw_twait;
        logic sw_cpwait;
        logic sw_lsu;
        assign sw_twait = e1.is_twait && h0_inc_ten
                       && ({{(12-CNT_W){1'b0}}, (ten_cnt_a + CNT_ONE)} > e1.imm[11:0]);
        assign sw_cpwait = e1.is_cpwait && h0_inc_cpy
                        && ({{(12-CNT_W){1'b0}}, (cpy_cnt_a + CNT_ONE)} > e1.imm[11:0]);
        assign sw_lsu = h1_glob && h0_linc && (GATHER_ENTRIES != 0)
                     && ((lsu_cnt_a + CNT_ONE) >= GATHER_X);

        assign sw_raw_pre[gw]    = sw_raw;
        assign sw_twait_pre[gw]  = sw_twait;
        assign sw_cpwait_pre[gw] = sw_cpwait;
        assign sw_lsu_pre[gw]    = sw_lsu;
    end
    endgenerate

    // =========================================================================
    // Barrier release broadcast (§4.9, §5.7)
    // =========================================================================

    // Computed at the top of the cycle from COMMITTED state, so the release is
    // a clean registered broadcast and a just-released warp cannot be
    // miscounted into the wave it left. Counts rather than a subset test:
    // `active_count > 0 && arrived_count == active_count`, which differs from
    // `arrived ⊇ active` if a warp is ever deactivated while parked.
    //
    // THE §5.7 AND IS AN RTL-ONLY TERM AND IS SPEC-MANDATED. §5.7's
    // synchronization note makes it an obligation on the synthesized scheduler
    // that a barrier not release while an arrived warp's SHSTs are still
    // draining toward the banks — the arrived bitmask does not provide that by
    // itself. The simulator satisfies the guarantee trivially (its functional
    // model applies stores at issue) and carries no such term.
    //
    // THE POPCOUNT EQUALITY IS PRECOMPUTED ONE CYCLE AHEAD, IN BOTH
    // POLARITIES. Both operands are this stage's OWN next-state vectors — the
    // arrivals it is about to write and the residency it is about to update —
    // so the equality that governs the next cycle is exactly knowable at this
    // one. The only late contribution is the winner's possible barrier
    // arrival, at most ONE disjoint bit (an arriving warp cannot already be
    // parked — the barrier gate would have refused it), so both equalities
    // are formed EARLY off the committed planes and the winner one-hot picks
    // between them at the tail of the cycle (the compute-both-select-late
    // shape everything else here uses). Registering the result keeps two
    // 8-way popcounts and their compare off the pick's tail WITHOUT moving
    // when the release fires: `rel_eq_q` is consumed on the very cycle its
    // inputs describe. Only the §5.7 quiescence term stays live, because it
    // is a producer's pin and not ours to predict — one AND at the point of
    // use.
    logic barrier_release;
    assign barrier_release = rel_eq_q && sm_store_path_quiescent_q;

    logic [NUM_WARPS-1:0] barrier_scan;
    assign barrier_scan = barrier_release ? {NUM_WARPS{1'b0}} : barrier_arrived_q;

    // =========================================================================
    // THE PICK — the registered ready verdict under the live terms
    // =========================================================================

    logic [NUM_WARPS-1:0] elig;
    logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] outc;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_pick
        // The TMEMRD row-parity gate, the one LIVE producer term (§4.3, §7.1):
        // a TMEMRD whose resolved row parity equals the parity the
        // orchestrator's drain reads at this candidate's execute cycle is
        // ineligible for this cycle only.
        logic c_par;
        assign c_par = rdy_tmemrd_q[gw] && par_conflict[rdy_par_q[gw]];

        // ---- the conjunction, in the sim's gate order ----------------------
        // The live terms sit at the positions their gates occupy; the
        // registered ready verdict carries every non-live gate — with all
        // in-flight effects already resolved into it — in the same priority.
        // One narrow gate level in front of the rotate.
        logic elig_w;
        logic [issue_pkg::OUTCOME_W-1:0] outc_w;
        always_comb begin
            elig_w = 1'b0;
            if (!active_q[gw]) begin
                outc_w = issue_pkg::ISO_INACTIVE;
            end else if (barrier_scan[gw]) begin
                outc_w = issue_pkg::ISO_AT_BARRIER;
            end else if (!rdy_valid_q[gw]) begin
                outc_w = issue_pkg::ISO_BUFFER_EMPTY;
            end else if (shadow_q[gw]) begin
                outc_w = issue_pkg::ISO_BRANCH_SHADOW;
            end else if (rdy_blk_q[gw]) begin
                outc_w = rdy_outc_q[gw];
            end else if (c_par) begin
                outc_w = issue_pkg::ISO_TMEM_PORT_PARITY;
            end else begin
                outc_w = issue_pkg::ISO_READY_NOT_SELECTED;
                elig_w = 1'b1;
            end
        end

        assign elig[gw] = elig_w;
        assign outc[gw] = outc_w;
    end
    endgenerate

    // =========================================================================
    // Loose round-robin selection — the pick's core
    // =========================================================================

    // THE SCAN IS A BARREL ROTATE, AT BOTH ENDS. Scan position i inspects warp
    // (rr_ptr + i) mod NUM_WARPS, so the eligibility vector is rotated RIGHT by
    // the pointer before the first-eligible encode and the winner is rotated
    // LEFT by the same amount after it. Computing each position's index
    // separately — an add and a conditional subtract per position, then an
    // 8:1 select per position — put the whole rotation in the select cone
    // twice over; a barrel network is log2(NUM_WARPS) ranks of 2:1 mux and it
    // is THE SAME NETWORK read backwards on the way out, which is why the
    // winner one-hot needs no index arithmetic and no decoder at all.
    //
    // The barrel form requires a power-of-two warp count; the guard below
    // fails elaboration rather than silently mis-rotating.
    localparam int unsigned NW_POW2_BAD = (NUM_WARPS & (NUM_WARPS - 1)) != 0 ? 1 : 0;
    generate
    if (NW_POW2_BAD != 0) begin : g_nw_guard
        warp_scheduler_num_warps_must_be_a_power_of_two u_static_assert ();
    end
    endgenerate

    logic [NUM_WARPS-1:0] rot_elig;
    logic [WARP_W:0][NUM_WARPS-1:0] rot_stage;
    assign rot_stage[0] = elig;
    generate
    for (gr = 0; gr < int'(WARP_W); gr++) begin : g_rot_fwd
        localparam int unsigned SH = 1 << gr;
        // Rotate right by SH: bit i takes bit (i + SH) mod NUM_WARPS.
        assign rot_stage[gr+1] = rr_ptr_q[gr]
            ? {rot_stage[gr][SH-1:0], rot_stage[gr][NUM_WARPS-1:SH]}
            : rot_stage[gr];
    end
    endgenerate
    assign rot_elig = rot_stage[WARP_W];

    // First eligible in scan order. The common encoder's zero-in/zero-out
    // clause is paired with its own reduction, as its contract requires.
    logic [NUM_WARPS-1:0] pick_oh;
    prio_lowest_oh #(
        .WIDTH (NUM_WARPS)
    ) u_pick (
        .in_vec (rot_elig),
        .out_oh (pick_oh)
    );

    logic issue_any;
    assign issue_any = |rot_elig;

    // The winner, back in warp order: the same barrel network the other way.
    logic [WARP_W:0][NUM_WARPS-1:0] unrot_stage;
    assign unrot_stage[0] = pick_oh;
    generate
    for (gr = 0; gr < int'(WARP_W); gr++) begin : g_rot_rev
        localparam int unsigned SH = 1 << gr;
        // Rotate left by SH: bit i takes bit (i - SH) mod NUM_WARPS.
        assign unrot_stage[gr+1] = rr_ptr_q[gr]
            ? {unrot_stage[gr][NUM_WARPS-1-SH:0], unrot_stage[gr][NUM_WARPS-1:NUM_WARPS-SH]}
            : unrot_stage[gr];
    end
    endgenerate

    logic [NUM_WARPS-1:0] sel_oh;
    assign sel_oh = unrot_stage[WARP_W];

    // The cycle decides at all. A FLUSH cycle decides nothing: the §4.8.1
    // cascade is discarding the pipeline, and a decision taken on it would pop
    // a buffer entry whose record is cleared at the same edge — the
    // instruction would be lost rather than discarded. The panic controller
    // drives the inhibit and the flush together (steps 2 and 3 are one cycle),
    // so this term is belt and braces for the half of that contract the
    // inhibit does not cover.
    logic do_decide;
    assign do_decide = run && issue_any && !fl_flush;

    // The buffer pop is a pick-cycle pulse: the winner's buffer must advance
    // its pair before the next pick, which is what lets one warp issue on
    // consecutive cycles. It is also the late resolve's per-warp hypothesis
    // select — one definition for the gate and the effect.
    assign hd_pop = do_decide ? sel_oh : {NUM_WARPS{1'b0}};

    // The winner's narrow fields, by AND-OR over the one-hot, read straight
    // from the ready planes. Every one is at most DEST_W wide — the WIDE
    // payload never passes through this network, and (measured) neither does
    // the in-flight read-back: record A's terms read these values from the
    // `wr_*_q` registers a cycle later, which is what keeps the capture mux
    // out of the scan. The same outputs are the late resolve's winner-class
    // selects.
    logic [RC_N-1:0]   sel_res_cls;
    logic [DEST_W-1:0] sel_rd;
    logic [UC_N-1:0]   sel_arm;
    logic [PC_N-1:0]   sel_inc;
    logic sel_dispatch, sel_set_arm, sel_fault, sel_fault_inv, sel_linc;
    always_comb begin
        sel_res_cls   = {RC_N{1'b0}};
        sel_rd        = '0;
        sel_arm       = {UC_N{1'b0}};
        sel_inc       = {PC_N{1'b0}};
        sel_dispatch  = 1'b0;
        sel_set_arm   = 1'b0;
        sel_fault     = 1'b0;
        sel_fault_inv = 1'b0;
        sel_linc      = 1'b0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (sel_oh[w]) begin
                sel_res_cls   = rdy_res_cls_q[w];
                sel_rd        = rdy_rd_q[w];
                sel_arm       = rdy_arm_q[w];
                sel_inc       = rdy_inc_q[w];
                sel_dispatch  = rdy_dispatch_q[w];
                sel_set_arm   = rdy_set_arm_q[w];
                sel_fault     = rdy_fault_q[w];
                sel_fault_inv = rdy_fault_inv_q[w];
                sel_linc      = rdy_linc_q[w];
            end
        end
    end

    // =========================================================================
    // THE LATE RESOLVE — the winner collapses the hypothesis space
    // =========================================================================

    // The winner's classes, read from the registered ready planes by the pick
    // one-hot and gated by the decision itself — record B in the module
    // header's term list. A frozen, inhibited or flushed cycle decides
    // nothing, so it contributes nothing (and its resolve does not commit
    // anyway).
    logic [UC_N-1:0] w_arm;
    logic [PC_N-1:0] w_inc;
    logic [RC_N-1:0] w_res;
    assign w_arm = do_decide ? sel_arm     : {UC_N{1'b0}};
    assign w_inc = do_decide ? sel_inc     : {PC_N{1'b0}};
    assign w_res = do_decide ? sel_res_cls : {RC_N{1'b0}};

    // Which candidate reservation classes the winner's own reservation
    // blocks, through the constant class-pair masks (a candidate at offset
    // OFF collides with the winner at OFF+1).
    logic [RC_N-1:0] b_blocks;
    assign b_blocks = ({RC_N{w_res[RC_ALU]}}  & BLKS_OF_ALU)
                    | ({RC_N{w_res[RC_MUL]}}  & BLKS_OF_MUL)
                    | ({RC_N{w_res[RC_SFU]}}  & BLKS_OF_SFU)
                    | ({RC_N{w_res[RC_DIV]}}  & BLKS_OF_DIV)
                    | ({RC_N{w_res[RC_SHLD]}} & BLKS_OF_SHLD);

    // The occupancy verdicts, picked by the winner's own increment: one mux
    // per path, shared by all sixteen candidates.
    logic [PC_N-1:0] occ_ver;
    generate
    for (gr = 0; gr < int'(PC_N); gr++) begin : g_occ_ver
        assign occ_ver[gr] = w_inc[gr] ? occ_full_cw[gr] : occ_full_c[gr];
    end
    endgenerate

    // The winner's effect on the shared-path predicate collapses to one term:
    // ANY shared op it issues makes the path non-empty and invalidates the
    // prediction, so the predicate is simply forced false.
    logic smem_path_ok;
    assign smem_path_ok = w_inc[PC_SMEM] ? 1'b0 : smem_path_ok_a;

    // The SHLD slot, including the winner's claim on it.
    logic bm_shld_any;
    assign bm_shld_any = bm_shld || b_blocks[RC_SHLD];

    // Per warp: the pop bit selects the live hypothesis, the winner-class
    // terms are applied to its class bits, and the resolved verdict registers
    // as the ready state the next pick reads. The priority chain is §4.3's
    // gate order continued past the early per-entry chain — same order, same
    // outcome codes, as the un-split machine's single conjunction.
    logic [NUM_WARPS-1:0] rdy_valid_d;
    logic [NUM_WARPS-1:0] rdy_blk_d;
    logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] rdy_outc_d;
    logic [NUM_WARPS-1:0][RC_N-1:0]  rdy_res_cls_d;
    logic [NUM_WARPS-1:0][DEST_W-1:0] rdy_rd_d;
    logic [NUM_WARPS-1:0][UC_N-1:0]  rdy_arm_d;
    logic [NUM_WARPS-1:0][PC_N-1:0]  rdy_inc_d;
    logic [NUM_WARPS-1:0] rdy_dispatch_d;
    logic [NUM_WARPS-1:0] rdy_set_arm_d;
    logic [NUM_WARPS-1:0] rdy_linc_d;
    logic [NUM_WARPS-1:0] rdy_fault_d;
    logic [NUM_WARPS-1:0] rdy_fault_inv_d;
    logic [NUM_WARPS-1:0] rdy_barrier_d;
    logic [NUM_WARPS-1:0] rdy_tmembase_d;
    logic [NUM_WARPS-1:0] rdy_shadow_set_d;
    logic [NUM_WARPS-1:0][11:0] rdy_tbimm_d;
    logic [NUM_WARPS-1:0] rdy_tmemrd_d;
    logic [NUM_WARPS-1:0] rdy_par_d;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_res
        // THE HYPOTHESIS SELECT. A warp the pick pops has advanced its face
        // by one, so the entry live next cycle is the one evaluated as hd1;
        // otherwise it is still hd0. The warp's own pop bit is the whole of
        // the per-warp-local resolve.
        logic k;
        assign k = hd_pop[gw];

        logic e_blk;
        logic e_valid;
        logic [issue_pkg::OUTCOME_W-1:0] e_outc;
        logic [RC4_N-1:0] e_res4;
        logic [UC_N-1:0]  e_unit;
        logic [PC_N-1:0]  e_path;
        logic e_sld;
        assign e_blk   = k ? ev_blk[gw][1]   : ev_blk[gw][0];
        assign e_valid = k ? ev_valid[gw][1] : ev_valid[gw][0];
        assign e_outc  = k ? ev_outc[gw][1]  : ev_outc[gw][0];
        assign e_res4  = k ? ev_res4[gw][1]  : ev_res4[gw][0];
        assign e_unit  = k ? ev_unit[gw][1]  : ev_unit[gw][0];
        assign e_path  = k ? ev_path[gw][1]  : ev_path[gw][0];
        assign e_sld   = k ? ev_sld[gw][1]   : ev_sld[gw][0];

        // The intra-face same-warp terms apply exactly under the won
        // hypothesis — the winner is then this warp's own hd0, which is the
        // instruction the precompute compared hd1 against. Kept as four
        // terms so each reports at its own position in the gate order.
        logic s_raw;
        logic s_twait;
        logic s_cpwait;
        logic s_lsu;
        assign s_raw    = k && sw_raw_pre[gw];
        assign s_twait  = k && sw_twait_pre[gw];
        assign s_cpwait = k && sw_cpwait_pre[gw];
        assign s_lsu    = k && sw_lsu_pre[gw];

        // The countdown half: the winner arms a unit this candidate wants.
        logic c_cd;
        assign c_cd = |(e_unit & w_arm);

        // The bitmap half: the winner's reservation stands one §4.7 cycle
        // beyond this candidate's own slot.
        logic c_bm;
        assign c_bm = |(e_res4 & b_blocks[RC4_N-1:0]);

        // The occupancy half, from the pre-computed polarity pair.
        logic c_occ;
        assign c_occ = |(e_path & occ_ver);

        // A reservable SHLD may reserve only if the path predicate holds; one
        // whose slot is already taken is DEFERRED a cycle rather than issued
        // unreserved — one warp loses one issue slot instead of the machine
        // losing a whole cycle (§4.3).
        logic e_reservable;
        logic e_shld_res;
        logic c_shld_defer;
        assign e_reservable = e_sld && smem_path_ok;
        assign e_shld_res   = e_reservable && !bm_shld_any;
        assign c_shld_defer = e_reservable && bm_shld_any;

        assign rdy_blk_d[gw] = e_blk | s_raw | s_twait | s_cpwait | c_cd
                             | s_lsu | c_occ | c_bm | c_shld_defer;

        // The outcome, first blocking gate wins. The winner-class refusals
        // are structural, so they report the structural outcome the early
        // chain left in `e_outc` (its else arm keeps the candidate's own
        // unit-busy code); the final else also covers the unblocked case,
        // whose outcome is never read (the pick reports READY_NOT_SELECTED
        // itself).
        always_comb begin
            if (e_blk) begin
                rdy_outc_d[gw] = e_outc;
            end else if (s_raw) begin
                rdy_outc_d[gw] = issue_pkg::ISO_SCOREBOARD;
            end else if (s_twait) begin
                rdy_outc_d[gw] = issue_pkg::ISO_AT_TWAIT;
            end else if (s_cpwait) begin
                rdy_outc_d[gw] = issue_pkg::ISO_AT_CPWAIT;
            end else if (c_cd) begin
                rdy_outc_d[gw] = e_outc;
            end else if (s_lsu) begin
                rdy_outc_d[gw] = issue_pkg::ISO_LSU_OUTSTANDING;
            end else begin
                rdy_outc_d[gw] = e_outc;
            end
        end

        assign rdy_valid_d[gw]   = e_valid;
        assign rdy_res_cls_d[gw] = {e_shld_res, e_res4};
        assign rdy_arm_d[gw]     = e_unit;
        assign rdy_inc_d[gw]     = e_path;
        assign rdy_rd_d[gw]         = k ? ev_rd[gw][1]         : ev_rd[gw][0];
        assign rdy_dispatch_d[gw]   = k ? ev_dispatch[gw][1]   : ev_dispatch[gw][0];
        assign rdy_set_arm_d[gw]    = k ? ev_set_arm[gw][1]    : ev_set_arm[gw][0];
        assign rdy_linc_d[gw]       = k ? ev_linc[gw][1]       : ev_linc[gw][0];
        assign rdy_fault_d[gw]      = k ? ev_fault[gw][1]      : ev_fault[gw][0];
        assign rdy_fault_inv_d[gw]  = k ? ev_fault_inv[gw][1]  : ev_fault_inv[gw][0];
        assign rdy_barrier_d[gw]    = k ? ev_barrier[gw][1]    : ev_barrier[gw][0];
        assign rdy_tmembase_d[gw]   = k ? ev_tmembase[gw][1]   : ev_tmembase[gw][0];
        assign rdy_shadow_set_d[gw] = k ? ev_shadow_set[gw][1] : ev_shadow_set[gw][0];
        assign rdy_tbimm_d[gw]      = k ? ev_tbimm[gw][1]      : ev_tbimm[gw][0];
        assign rdy_tmemrd_d[gw]     = k ? ev_tmemrd[gw][1]     : ev_tmemrd[gw][0];
        assign rdy_par_d[gw]        = k ? ev_par[gw][1]        : ev_par[gw][0];
    end
    endgenerate

    // The resolved verdicts are cleared by the flush (an un-cleared verdict
    // would let the first post-flush cycle select from a discarded face) and
    // hold through a freeze — the pick they were resolved for has not
    // happened yet, and its inputs are frozen with them.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            rdy_blk_q   <= {NUM_WARPS{1'b1}};
            rdy_valid_q <= '0;
        end else if (run) begin
            rdy_blk_q   <= rdy_blk_d;
            rdy_valid_q <= rdy_valid_d;
        end
    end

    // no-reset: every field is consumed only under a verdict that is valid
    // and not blocked (`rdy_valid_q` resets invalid, `rdy_blk_q` blocked),
    // or under the winner one-hot, which requires the same.
    always_ff @(posedge clk) begin
        if (run) begin
            rdy_outc_q       <= rdy_outc_d;
            rdy_res_cls_q    <= rdy_res_cls_d;
            rdy_rd_q         <= rdy_rd_d;
            rdy_arm_q        <= rdy_arm_d;
            rdy_inc_q        <= rdy_inc_d;
            rdy_dispatch_q   <= rdy_dispatch_d;
            rdy_set_arm_q    <= rdy_set_arm_d;
            rdy_linc_q       <= rdy_linc_d;
            rdy_fault_q      <= rdy_fault_d;
            rdy_fault_inv_q  <= rdy_fault_inv_d;
            rdy_barrier_q    <= rdy_barrier_d;
            rdy_tmembase_q   <= rdy_tmembase_d;
            rdy_shadow_set_q <= rdy_shadow_set_d;
            rdy_tbimm_q      <= rdy_tbimm_d;
            rdy_tmemrd_q     <= rdy_tmemrd_d;
            rdy_par_q        <= rdy_par_d;
        end
    end

    // =========================================================================
    // Pick-cycle state updates
    // =========================================================================

    logic [NUM_WARPS-1:0] active_d;
    logic [NUM_WARPS-1:0] arrived_d;
    logic [NUM_WARPS-1:0] deact_oh;
    assign deact_oh  = (adv && deact_valid_q) ? (WARP_BIT << deact_warp_q)
                                              : {NUM_WARPS{1'b0}};
    assign active_d  = active_q & ~deact_oh;
    assign arrived_d = fl_flush ? {NUM_WARPS{1'b0}}
                     : run     ? (barrier_scan | (sel_oh & rdy_barrier_q))
                               : barrier_arrived_q;

    // The §4.9 release equality, both polarities early. `arr_base` is
    // `arrived_d` minus the winner's possible arrival — every term of it is a
    // register or a pin — and that arrival is at most one bit DISJOINT from
    // it (an arriving warp cannot already be parked: the barrier gate would
    // have refused it), so popcount(arrived_d) is `arr_cnt` plus the late
    // `win_arr` bit and both equalities can be closed before the pick lands.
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

    // The one late term: did the winner arrive at a barrier this cycle?
    logic win_arr;
    assign win_arr = do_decide && (|(sel_oh & rdy_barrier_q));

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rel_eq_q <= 1'b0;
        end else begin
            rel_eq_q <= win_arr ? eq_arr : eq_noarr;
        end
    end

    // Warp residency (§6.5). Reset ALL-ACTIVE: kernel-launch residency — a
    // configured warp count below NUM_WARPS, and the launch-time activation
    // itself — belongs to the host interface (§6.2), which does not exist;
    // all-active at reset is the stand-in, and `fl_flush` deliberately does
    // not touch it (§4.8.1 step 6 is the controller's, after the drain).
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            active_q <= {NUM_WARPS{1'b1}};
        end else begin
            active_q <= active_d;
        end
    end

    // Barrier arrivals (§4.9). Release first, then this cycle's arrival, so a
    // warp arriving on a release cycle stays parked for the next wave. The
    // arrival needs no mux at all — `sel_oh` is one-hot and `rdy_barrier_q`
    // is the per-warp resolved predicate — which is what lets it stay a
    // pick-cycle write and keeps the barrier out of the resolve list
    // entirely.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            barrier_arrived_q <= '0;
        end else begin
            barrier_arrived_q <= arrived_d;
        end
    end

    // Branch shadow (§4.3, row 5). The inbound clears are un-gated (see the
    // header); the set is a pick-cycle write, likewise mux-free.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            shadow_q <= '0;
        end else begin
            shadow_q <= (shadow_q & ~(bs_clear | rdz_clear))
                      | (run ? (sel_oh & rdy_shadow_set_q) : {NUM_WARPS{1'b0}});
        end
    end

    // Per-warp TMEM base (§2.5). Immediate-only, issue-consumed, applied in
    // program order at exactly the point the scheduler consumes the
    // instruction — which is why it needs no scoreboard bit and no gate. Each
    // warp's register takes its OWN live immediate, so this too is mux-free.
    // no-reset: read only through the per-warp row resolution, whose consumers
    // (the TMEMRD parity gate and the tensor-writer sideband) are qualified by
    // a head entry that the kernel's own TMEMBASE precedes; §6.6's launch
    // clear is the host interface's.
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_tmembase
        always_ff @(posedge clk) begin
            if (do_decide && sel_oh[gw] && rdy_tmembase_q[gw]) begin
                tmem_base_q[gw] <= rdy_tbimm_q[gw];
            end
        end
    end
    endgenerate

    // The round-robin pointer, unconditionally +1 per non-frozen cycle (§4.3):
    // idle cycles and issue-consumed cycles advance it too, which is what
    // makes the scan's starting point rotate uniformly.
    logic [WARP_W:0]   rr_sum;
    logic [WARP_W-1:0] rr_wrap;
    assign rr_sum  = {1'b0, rr_ptr_q} + WCNT_ONE;
    assign rr_wrap = rr_sum[WARP_W-1:0] - NW_S;
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            rr_ptr_q <= '0;
        end else if (run) begin
            rr_ptr_q <= (rr_sum >= NW_X) ? rr_wrap : rr_sum[WARP_W-1:0];
        end
    end

    // Per-warp diagnostics. The selected warp's outcome overrides its scan
    // outcome: ISSUED, except a BARRIER arrival, which is recorded as
    // AT_BARRIER (the warp both issued and parked).
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            diag_q <= '0;
        end else if (run) begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (sel_oh[w]) begin
                    diag_q[w] <= rdy_barrier_q[w] ? issue_pkg::ISO_AT_BARRIER
                                                  : issue_pkg::ISO_ISSUED;
                end else begin
                    diag_q[w] <= outc[w];
                end
            end
        end
    end

    // The captured head face. It moves in LOCKSTEP WITH THE PICK — the same
    // `run` gate, not merely the stall's — so the ACT rank always reads the
    // face as it stood on its own decision's cycle. Refreshing it on a cycle
    // the pick skipped (a panic-inhibited one) would slide the face out from
    // under a record still waiting to act, and the ACT rank would mux a
    // different instruction's fields into the bundle.
    // no-reset: read only under a valid winner record, which is reset.
    always_ff @(posedge clk) begin
        if (run) begin
            hd_ent_r <= hd0_entry_q;
            mask_r   <= mask_q;
        end
    end

    // The winner record.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            wr_valid_q <= 1'b0;
        end else if (run) begin
            wr_valid_q <= do_decide;
        end
    end

    // no-reset: every field is consumed only under `wr_valid_q` (reset).
    always_ff @(posedge clk) begin
        if (do_decide) begin
            wr_sel_oh_q    <= sel_oh;
            wr_dispatch_q  <= sel_dispatch;
            wr_rd_q        <= sel_rd;
            wr_set_arm_q   <= sel_set_arm;
            wr_res_cls_q   <= sel_res_cls;
            wr_arm_q       <= sel_arm;
            wr_inc_q       <= sel_inc;
            wr_linc_q      <= sel_linc;
            wr_fault_q     <= sel_fault;
            wr_fault_inv_q <= sel_fault_inv;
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
    assign act_dispatch = act && wr_dispatch_q;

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
    // pick cycle has no spare depth for an encode, this rank does).
    always_comb begin
        a_warp = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (wr_sel_oh_q[w]) a_warp = WARP_W'(w);
        end
    end

    // The ACT rank carries the bundle and the TMEM row; every pre-decoded
    // class flag was consumed by the hypothesis evaluation and rides the
    // winner record as a single bit instead. Sunk explicitly rather than
    // waived.
    logic unused_ae_sink;
    assign unused_ae_sink = ^{ae.predicted_taken, ae.is_barrier, ae.is_twait,
                              ae.is_cpwait, ae.is_tmembase, ae.is_ebreak,
                              ae.is_invalid, ae.is_ecall, ae.shadow_setting,
                              ae.is_tensor_writer, ae.is_cpasync,
                              ae.is_cpshape, ae.is_tmemrd, ae.is_load,
                              ae.is_store, ae.is_shared};

    // The issue face's payload, packed in `dispatch_bundle_t`'s field
    // declaration order (MSB first). Packing rather than per-field assignment
    // keeps the enum-typed `unit` field free of a type cast.
    logic [BUNDLE_W-1:0] bundle_d;
    assign bundle_d = {a_warp, ae.pc, ae.unit, ae.op, ae.has_rd,
                       ae.rd, ae.rs1, ae.rs2, ae.imm, ae_mask};

    // The §2.2/§7.1 effective TMEM row of a tensor writer. The base cannot
    // have moved under it: only one op is selected per cycle, so a TMEMBASE
    // could not have been selected on the same cycle as this writer, and every
    // earlier one has landed by now.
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
    assign sb_set_en   = act && wr_set_arm_q;
    assign sb_set_warp = a_warp;
    assign sb_set_reg  = wr_rd_q;

    assign tinc_en   = act && wr_inc_q[PC_TEN];
    assign tinc_warp = a_warp;
    assign cinc_en   = act && wr_inc_q[PC_CPY];
    assign cinc_warp = a_warp;
    // The outstanding-LSU counter counts GLOBAL ops only and is NOT suppressed
    // by an all-zero mask: the op really occupies a coalescer entry and
    // entry-retire really releases it (§4.3, §8).
    assign linc_en   = act && wr_linc_q;
    assign linc_warp = a_warp;

    // ---- the binding writeback bitmap --------------------------------------
    // Shift toward bit 0 (retiring the cycle that has arrived), then set this
    // record's reservation at its constant position.
    logic [BM_LEN-1:0] bitmap_shift;
    logic [BM_LEN-1:0] bitmap_res;
    assign bitmap_shift = {1'b0, bitmap_q[BM_LEN-1:1]};
    assign bitmap_res = act
        ? (({BM_LEN{wr_res_cls_q[RC_ALU]}}  & BM_RES_ALU)
         | ({BM_LEN{wr_res_cls_q[RC_MUL]}}  & BM_RES_MUL)
         | ({BM_LEN{wr_res_cls_q[RC_SFU]}}  & BM_RES_SFU)
         | ({BM_LEN{wr_res_cls_q[RC_DIV]}}  & BM_RES_DIV)
         | ({BM_LEN{wr_res_cls_q[RC_SHLD]}} & BM_RES_SHLD))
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
            busy_mul_q <= (act && wr_arm_q[UC_MUL]) ? CD_MUL_ARM
                        : (busy_mul_q != '0) ? (busy_mul_q - CD_MUL_ONE) : '0;
            busy_sfu_q <= (act && wr_arm_q[UC_SFU]) ? CD_SFU_ARM
                        : (busy_sfu_q != '0) ? (busy_sfu_q - CD_SFU_ONE) : '0;
            busy_lst_q <= (act && wr_arm_q[UC_LST]) ? CD_LST_ARM
                        : (busy_lst_q != '0) ? (busy_lst_q - CD_LST_ONE) : '0;
            // DIVIDE's slot is the elig->accept TRAVEL WINDOW, not an
            // occupancy: after it elapses the gate hands off to `dv_busy_q`.
            busy_div_q <= (act && wr_arm_q[UC_DIV]) ? CD_DIV_ARM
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
                           + ((act && wr_inc_q[gr]) ? IFT_ONE : '0)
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

    // no-reset: `tmrow_q` is consumed only alongside a tensor-writer bundle.
    always_ff @(posedge clk) begin
        if (act && wr_inc_q[PC_TEN]) begin
            tmrow_q <= act_tmrow;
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

    // The §4.8.1 step-1 fault registration.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            pf_valid_q <= 1'b0;
        end else if (run) begin
            pf_valid_q <= act && wr_fault_q;
        end
    end

    // no-reset: consumed only when `pf_valid_q` (reset) is set.
    always_ff @(posedge clk) begin
        if (act && wr_fault_q) begin
            pf_warp_q  <= a_warp;
            // §4.8.3: 0x2 = illegal / unrecognized instruction. EBREAK's
            // architectural cause is `r31` lane 0, which only the controller
            // can read (see the port group).
            pf_cause_q <= wr_fault_inv_q ? 4'h2 : 4'h0;
        end
    end

endmodule
