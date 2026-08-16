// warp_scheduler — the §4.3 ISSUE STAGE as one module: the loose round-robin
// scan, the whole of §4.3's issue bookkeeping (the per-unit spacing
// countdowns, the binding writeback-slot bitmap, the four FIFO-occupancy
// gates, the SHLD reserved-writeback gate), the §4.3 branch shadow, the §4.9
// barrier park/release, the §4.8.1 fault-registration arms, and the §2.5
// per-warp TMEM base. It produces the issue face `opcol` consumes (§4.4) and
// the set/increment faces `scoreboard` consumes (§8). Sim mirror: `WarpScheduler` (sim timing/warp_scheduler.cpp);
// the gate ORDER and the issue-consumed/dispatched split below are that
// object's, edge for edge.
//
// NO STORAGE WRAPPER IS INSTANTIATED: 0 M10K, 0 MLAB, 0 DSP by construction.
// Every structure here is flops — the per-warp bits, the 278-slot bitmap, the
// countdowns, the counters — because every one of them is read associatively
// (eight warps' worth of state feeding one conjunction per cycle), which is
// the shape a RAM cannot serve.
//
// ---------------------------------------------------------------------
// THE CYCLE (the sim's, exactly; timing_discipline rows 6/7/16)
//
//   during N    the eligibility scan and the selection run from COMMITTED
//               state: the committed scoreboard planes, the committed warp
//               bits, the committed occupancy pins. Nothing this module reads
//               is a same-cycle forward wire.
//   at N's edge every bookkeeping mutation lands: the pop pulse is taken, the
//               bitmap slot is reserved, the countdowns are armed, the issued
//               totals advance, the shadow/barrier/side-state bits update.
//   during N+1  the issue face stands: `is_valid_q` + `is_bundle_q`, which
//               `opcol` reads (opcol.sv:36-40) and holds frozen through a
//               stall.
//
// FREEZE (§4.3's writeback-stall bullet, §4.9's last bullet, row 16).
// `wb_stall` is the single freeze and it is TOTAL: on a stalled cycle nothing
// in this module mutates — no issue, no round-robin advance, no bitmap-head
// advance, no countdown decrement, no logical-cycle increment, no barrier
// arrival or release, no side-state write — and the issue register HOLDS the
// instruction already presented (clearing it would lose the issue, which is
// exactly why the stall is global). That is the sim's single early-return
// posture. THE SCOREBOARD IS NOT FROZEN and this module never gates it: it is
// a separate block whose commit is un-gated by design (§8, row 8), and the
// only faces this module drives into it are increments, which by construction
// cannot occur on a stalled cycle because issue is what the stall freezes.
//
// The TWO EXCEPTIONS to the freeze, both inbound clears of the branch shadow,
// are the sim's: `bs_clear` (the ALU's correct-resolve) and `rdz_clear`
// (fetch's redirect-applied) land on the cycle they are asserted, stalled or
// not, because the sim's `BranchShadowTracker` commits un-gated
// (timing_model.cpp's ungated `branch_tracker_.commit()`) and the ALU's
// resolve block runs on stalled cycles. Gating them here would cost a
// just-cleared warp its first post-stall issue slot. Shadow SETS are frozen
// with everything else — they happen at issue.
//
// PANIC INHIBIT (§4.8.1 step 2, row 23). `panic_issue_inhibit` is a
// COMBINATIONAL backward top-of-cycle input. An inhibited cycle issues
// nothing and mutates nothing EXCEPT the logical-cycle counter — the sim's
// ordering, whose early return sits after that increment. The issue register
// is HELD (not cleared) on an inhibited cycle, again mirroring the sim, whose
// held output is discarded by the flush the controller drives at the same
// commit (§4.8.1 steps 2 and 3 are one cycle). CONTRACT: a controller that
// asserted the inhibit WITHOUT the same-cycle `fl_flush` would let the held
// instruction present once more. The panic controller is out of scope
// (D5-deferred to the host-interface campaign), so this is a TB-legality
// obligation today.
//
// FLUSH (§4.8.1 step 3, the D5 subset). `fl_flush` clears the SCHEDULING
// state: shadow, barrier arrivals, the issue face and its sidebands, the
// fault face, the diagnostics, the bitmap and its head, the countdowns, the
// round-robin pointer, the logical clock and the SHLD predictor. It
// deliberately does NOT clear:
//   - `active_q` — warp residency is not scheduling state; §4.8.1 step 6
//     marks warps inactive after the DRAIN, and that is the controller's.
//   - `tmem_base_q` — architectural per-warp state cleared at CTRL.RESET /
//     kernel launch (§6.6), not by a pipeline flush.
//   - THE FOUR ISSUED TOTALS. The sim's flush is a full reset and clears
//     them in lockstep with `LdStUnit::reset()`'s push counter. No RTL
//     producer has a flush port: `lsu_cluster`'s `st_fifo_pushes_q`,
//     `tensor_cmd_fe`'s `pushes_q`, `copy_engine`'s `fifo_pushes_q` and
//     `smem_unit`'s `completions_q` are free-running. Clearing our half
//     alone would corrupt every modular difference permanently, so both
//     halves survive the flush and only `rst_n` restarts the pair. §4.8.4's
//     counter compensation for ops caught in the issue->accept window is
//     likewise out of scope (D5).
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
// but its diagnostics — every bookkeeping write (the bitmap reservation, the
// issued totals, the countdown arming, the scoreboard set) happens AFTER the
// loop, so every warp in one scan reads identical state.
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
// exact: it preserves program order, so a same-warp CPSHAPE issued at N
// (dispatching at N+2) is seen by a CPASYNC issued at N+1 (dispatching at
// N+3), which is §2.7.1's program-order requirement and precisely the case an
// issue-stage snapshot would get wrong.
//
// What stays here is the part that IS issue-stage state: the
// outstanding-copy increment (`cinc_*`, §8) and the copy-FIFO occupancy gate
// (§4.3).
//
// ---------------------------------------------------------------------
// THE PROVISIONAL PRODUCERS THIS MODULE STANDS ALONE WITHOUT
//
// Fetch/decode (the instruction buffers, D4), the reconvergence unit (the
// active masks, D3) and the panic controller (D5) do not exist. Their faces
// are real ports here, driven by the TB, and each is tagged PROVISIONAL in
// the port list. Three contracts the future decode side inherits, all relied
// on by the gates below and none checkable here:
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
    // it feeds is a bounded difference (the reservation distance is 12 and
    // the predictor's lookahead 7), so any width comfortably above those is
    // exact under a signed-difference test. 16 leaves ~32,000 logical cycles
    // of margin on a bound of tens.
    parameter int unsigned LC_W = 16
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // ---- per-warp instruction-buffer head face in (REGISTERED forward) ----
    // PROVISIONAL: the buffers belong to fetch/decode (D4) and do not exist;
    // the TB stands in for decode. One head entry per warp — the single
    // candidate the scan evaluates for that warp — carried FLAT and unpacked
    // internally (a packed array OF a packed struct is outside the
    // frontend-intersection subset; a flat vector sliced into an
    // `ib_entry_t` is not).
    input  logic [NUM_WARPS-1:0]                   hd_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd_entry_q,

    // Per-warp ACTIVE MASK in (REGISTERED forward). PROVISIONAL: divergence
    // mask + RPC stack storage is deferred to the front end (D3), so the mask
    // rides beside the head face as TB-supplied state. Read for exactly two
    // things: the issued bundle's `active_mask`, and §8's
    // fully-inactive-global-load pending suppression.
    input  logic [NUM_WARPS-1:0][dispatch_pkg::LANES-1:0] mask_q,

    // Buffer pop out (COMBINATIONAL backward): a one-cycle pulse on the
    // selected warp, issue-consumed arms included. Nothing pops on a frozen
    // or inhibited cycle.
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
    // total (the in-transit population is the MODULAR difference against our
    // own issued total — §4.3, and the same construction for all four gates).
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
    // itself. PROVISIONAL: the lookahead pin does not exist on
    // `tensor_cmd_fe` yet, so the TB drives the verdict.
    input  logic [1:0]                             par_conflict,

    // ---- scoreboard query in (REGISTERED forward, §8) ---------------------
    // Committed planes. Every read below is a combinational index INTO
    // registered state, never a wire race with the producer.
    input  logic [NUM_WARPS-1:0][dispatch_pkg::NUM_REGS-1:0] pending_q,
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_tensor_q,
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_copy_q,
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_lsu_q,

    // ---- scoreboard write faces out (REGISTERED-forward style, §8) --------
    // Presented during the issue cycle, latched by `scoreboard` at that
    // cycle's edge. `sb_set_en` carries §8's whole arming rule EXCEPT the x0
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
    localparam int unsigned BM_LEN   = issue_pkg::BITMAP_LEN;      // 278
    localparam int unsigned SLOT_W   = issue_pkg::BITMAP_IDX_W;    // 9
    localparam int unsigned BUNDLE_W = dispatch_pkg::BUNDLE_W;     // 128

    // Countdown widths, each sized to hold its own arming value exactly.
    localparam int unsigned CD_MUL_W = $clog2(issue_pkg::SPACING_MULTIPLY + 1);
    localparam int unsigned CD_SFU_W = $clog2(issue_pkg::SPACING_SFU + 1);
    localparam int unsigned CD_LST_W = $clog2(issue_pkg::SPACING_LDST + 1);
    localparam int unsigned CD_DIV_W = $clog2(issue_pkg::DIV_TRAVEL_WINDOW + 1);

    // Occupancy-counter widths: each issued total is EXACTLY as wide as the
    // push/completion total it is subtracted from, which is what makes the
    // modular difference recover the true in-transit population. The true
    // difference is bounded by the FIFO depth (this gate is what bounds it)
    // and every width below is >= log2(depth+1)+1, so 2^W is more than twice
    // the bound and the wrap is exact (§4.3's modular-arithmetic bullet).
    localparam int unsigned LST_SZ_W  = $clog2(LDST_FIFO_ENTRIES + 1);
    localparam int unsigned SMM_SZ_W  = $clog2(SMEM_FIFO_DEPTH + 1);
    localparam int unsigned TEN_SZ_W  = $clog2(TENSOR_FIFO_DEPTH + 1);
    localparam int unsigned CPY_SZ_W  = $clog2(COPY_FIFO_DEPTH + 1);
    localparam int unsigned LST_CNT_W = LST_SZ_W + 1;
    localparam int unsigned SMM_CNT_W = SMM_SZ_W + 1;
    localparam int unsigned TEN_CNT_W = TEN_SZ_W + 1;
    localparam int unsigned CPY_CNT_W = CPY_SZ_W + 1;

    // Sum widths for the "size + in-transit + 1 > depth" comparisons: two bits
    // above the widest term so the sum cannot alias.
    localparam int unsigned LST_SUM_W = LST_CNT_W + 2;
    localparam int unsigned SMM_SUM_W = SMM_CNT_W + 2;
    localparam int unsigned TEN_SUM_W = TEN_CNT_W + 2;
    localparam int unsigned CPY_SUM_W = CPY_CNT_W + 2;

    // ---- width-explicit constants (no size casts anywhere below) ----------
    localparam logic [NUM_WARPS-1:0] WARP_ONE = {{(NUM_WARPS-1){1'b0}}, 1'b1};
    localparam logic [BM_LEN-1:0]    BM_ONE   = {{(BM_LEN-1){1'b0}}, 1'b1};
    localparam logic [WARP_W:0]      WCNT_ONE = 1;
    localparam logic [WARP_W:0]      NW_X     = (WARP_W+1)'(NUM_WARPS);
    localparam logic [SLOT_W:0]      SLOT_ONE = 1;
    localparam logic [SLOT_W:0]      BM_LEN_X = (SLOT_W+1)'(BM_LEN);
    localparam logic [SLOT_W-1:0]    BM_LEN_S = SLOT_W'(BM_LEN);
    localparam logic [WARP_W-1:0]    NW_S     = WARP_W'(NUM_WARPS);
    localparam logic [SLOT_W:0]      OFF_ALU  = (SLOT_W+1)'(issue_pkg::WB_OFF_ALU);
    localparam logic [SLOT_W:0]      OFF_MUL  = (SLOT_W+1)'(issue_pkg::WB_OFF_MULTIPLY);
    localparam logic [SLOT_W:0]      OFF_SFU  = (SLOT_W+1)'(issue_pkg::WB_OFF_SFU);
    localparam logic [SLOT_W:0]      OFF_DIV  = (SLOT_W+1)'(issue_pkg::WB_OFF_DIVIDE);
    localparam logic [SLOT_W:0]      OFF_SHLD = (SLOT_W+1)'(issue_pkg::WB_OFF_SHLD);
    localparam logic [CD_MUL_W-1:0]  CD_MUL_ARM = CD_MUL_W'(issue_pkg::SPACING_MULTIPLY);
    localparam logic [CD_SFU_W-1:0]  CD_SFU_ARM = CD_SFU_W'(issue_pkg::SPACING_SFU);
    localparam logic [CD_LST_W-1:0]  CD_LST_ARM = CD_LST_W'(issue_pkg::SPACING_LDST);
    localparam logic [CD_DIV_W-1:0]  CD_DIV_ARM = CD_DIV_W'(issue_pkg::DIV_TRAVEL_WINDOW);
    localparam logic [CD_MUL_W-1:0]  CD_MUL_ONE = 1;
    localparam logic [CD_SFU_W-1:0]  CD_SFU_ONE = 1;
    localparam logic [CD_LST_W-1:0]  CD_LST_ONE = 1;
    localparam logic [CD_DIV_W-1:0]  CD_DIV_ONE = 1;
    localparam logic [LST_CNT_W-1:0] LST_INC  = 1;
    localparam logic [SMM_CNT_W-1:0] SMM_INC  = 1;
    localparam logic [TEN_CNT_W-1:0] TEN_INC  = 1;
    localparam logic [CPY_CNT_W-1:0] CPY_INC  = 1;
    localparam logic [LST_SUM_W-1:0] LST_ONE  = 1;
    localparam logic [SMM_SUM_W-1:0] SMM_ONE  = 1;
    localparam logic [TEN_SUM_W-1:0] TEN_ONE  = 1;
    localparam logic [CPY_SUM_W-1:0] CPY_ONE  = 1;
    localparam logic [LST_SUM_W-1:0] LST_CAP  = LST_SUM_W'(LDST_FIFO_ENTRIES);
    localparam logic [SMM_SUM_W-1:0] SMM_CAP  = SMM_SUM_W'(SMEM_FIFO_DEPTH);
    localparam logic [TEN_SUM_W-1:0] TEN_CAP  = TEN_SUM_W'(TENSOR_FIFO_DEPTH);
    localparam logic [CPY_SUM_W-1:0] CPY_CAP  = CPY_SUM_W'(COPY_FIFO_DEPTH);
    localparam logic [CNT_W-1:0]     GATHER_X = CNT_W'(GATHER_ENTRIES);
    localparam logic [LC_W-1:0]      LC_ONE   = 1;

    // The two §4.3 SHLD distances in the logical clock's width, both
    // `issue_pkg`'s: the reserved-WRITEBACK offset the bitmap slot is claimed
    // at, and the fast-path POP distance the pipelined-reservation predicate
    // looks ahead by.
    localparam logic [LC_W-1:0] SHLD_POP_OFF = LC_W'(issue_pkg::POP_OFF_SHLD);
    localparam logic [LC_W-1:0] SHLD_WB_OFF  = LC_W'(issue_pkg::WB_OFF_SHLD);

    // =========================================================================
    // Freeze / run control
    // =========================================================================

    // `adv`: the cycle is not frozen by the writeback stall. `run`: the scan,
    // the issue and every piece of issue bookkeeping execute. Their gap is
    // exactly the logical-cycle counter, which the sim advances between its
    // two early returns.
    logic adv;
    logic run;
    assign adv = !wb_stall;
    assign run = adv && !panic_issue_inhibit;

    // =========================================================================
    // Registered state
    // =========================================================================

    // Per-warp scheduling bits.
    logic [NUM_WARPS-1:0] active_q;
    logic [NUM_WARPS-1:0] barrier_arrived_q;
    logic [NUM_WARPS-1:0] shadow_q;

    // Per-warp side state: the §2.5 TMEM base. The copy shape is NOT here —
    // it is dispatch-side state (§2.7.1; module header).
    logic [NUM_WARPS-1:0][11:0] tmem_base_q;

    // Global issue bookkeeping.
    logic [WARP_W-1:0]    rr_ptr_q;
    logic [CD_MUL_W-1:0]  busy_mul_q;
    logic [CD_SFU_W-1:0]  busy_sfu_q;
    logic [CD_LST_W-1:0]  busy_lst_q;
    logic [CD_DIV_W-1:0]  busy_div_q;
    logic [BM_LEN-1:0]    bitmap_q;
    logic [SLOT_W-1:0]    head_q;
    logic [LST_CNT_W-1:0] ldst_issued_q;
    logic [SMM_CNT_W-1:0] smem_issued_q;
    logic [TEN_CNT_W-1:0] tensor_issued_q;
    logic [CPY_CNT_W-1:0] copy_issued_q;
    logic [LC_W-1:0]      pred_free_q;
    logic                 pred_valid_q;

    // =========================================================================
    // Head-face unpack
    // =========================================================================

    // THE HEAD ENTRIES ARE NEVER AN ARRAY OF STRUCTS. Each warp's entry is
    // sliced out of the flat face into a SCALAR `ib_entry_t` inside its own
    // generate block, and the selected entry is sliced out of the same face
    // by the selection mux. Both forms take a struct-member select on a
    // scalar variable, which every frontend resolves; a member select of an
    // ARRAY ELEMENT (`ent[w].field`, packed or unpacked) is outside the
    // frontend-intersection subset — the yosys default frontend does not
    // resolve it, and silently invents an implicitly-declared net instead of
    // failing (rtl_coding_standard.md § The subset is pinned empirically).
    //
    // Per-warp derived predicates therefore live in plain packed arrays
    // below, computed inside each warp's block from its own scalar entry.
    logic [NUM_WARPS-1:0] unused_ent_bits;
    logic                 unused_sink;
    assign unused_sink = ^unused_ent_bits;

    // genvar declared outside the loop header, inside an explicit generate
    // region (rtl_coding_standard.md § The subset is pinned empirically).
    genvar gw;

    // =========================================================================
    // Barrier release broadcast (§4.9, §5.7)
    // =========================================================================

    // Computed at the top of the cycle from COMMITTED state, so the release is
    // a clean registered broadcast and a just-released warp cannot be
    // miscounted into the wave it left. Counts rather than a subset test,
    // mirroring the sim exactly: `active_count > 0 && arrived_count ==
    // active_count`, which differs from `arrived ⊇ active` if a warp is ever
    // deactivated while parked.
    //
    // THE §5.7 AND IS AN RTL-ONLY TERM AND IS SPEC-MANDATED. §5.7's
    // synchronization note makes it an obligation on the synthesized
    // scheduler that a barrier not release while an arrived warp's SHSTs are
    // still draining toward the banks — the arrived bitmask does not provide
    // that by itself. The simulator satisfies the guarantee trivially (its
    // functional model applies stores at issue) and therefore carries no such
    // term, so a release here can land LATER than the sim's whenever the
    // store path is non-quiescent at the release cycle.
    logic [WARP_W:0] active_count;
    logic [WARP_W:0] arrived_count;
    always_comb begin
        active_count  = '0;
        arrived_count = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (active_q[w])          active_count  = active_count  + WCNT_ONE;
            if (barrier_arrived_q[w]) arrived_count = arrived_count + WCNT_ONE;
        end
    end

    logic barrier_release;
    assign barrier_release = (active_count != '0)
                          && (arrived_count == active_count)
                          && sm_store_path_quiescent_q;

    // What the scan sees: the release clears every arrived bit before this
    // cycle's scan reads them, so released warps are candidates immediately
    // (they issue from the FOLLOWING cycle — §4.9's one-cycle broadcast
    // latency falls out of the registered arrival, not of a delay here).
    logic [NUM_WARPS-1:0] barrier_scan;
    assign barrier_scan = barrier_release ? {NUM_WARPS{1'b0}} : barrier_arrived_q;

    // =========================================================================
    // Writeback bitmap: the elapsed slot, the head advance, the five queries
    // =========================================================================

    // The slot the head points at retires THIS cycle, before any reservation
    // is placed. The order is load-bearing at the divide's offset: 277 is
    // BM_LEN - 1, so the divide's slot is (head + 1 + 277) mod 278 == head —
    // the very slot being freed. Clearing first is what lets a divide reserve
    // it, exactly as the sim's evaluate() does.
    logic [BM_LEN-1:0] bitmap_cleared;
    assign bitmap_cleared = bitmap_q & ~(BM_ONE << head_q);

    logic [SLOT_W:0]   head_sum;
    logic [SLOT_W-1:0] head_wrap;
    logic [SLOT_W-1:0] head_next;
    assign head_sum  = {1'b0, head_q} + SLOT_ONE;
    assign head_wrap = head_sum[SLOT_W-1:0] - BM_LEN_S;
    assign head_next = (head_sum >= BM_LEN_X) ? head_wrap
                                              : head_sum[SLOT_W-1:0];

    // Slot index for a given issue->writeback offset: (head + 1 + offset) mod
    // BM_LEN. BM_LEN is NOT a power of two, so the wrap is a conditional
    // subtract; a truncating add would alias slots 278..511 onto 0..233 and
    // silently double-book. One conditional subtract suffices because the
    // largest sum is 277 + 1 + 277 = 555 < 2*278.
    //
    // Only five offsets exist (§4.7's table), so the five queries are shared
    // across all eight warps rather than recomputed per warp — the
    // work-upstream form of the §4.3 conjunction.
    logic [SLOT_W:0]   sum_alu, sum_mul, sum_sfu, sum_div, sum_shld;
    logic [SLOT_W-1:0] wrp_alu, wrp_mul, wrp_sfu, wrp_div, wrp_shld;
    logic [SLOT_W-1:0] slot_alu, slot_mul, slot_sfu, slot_div, slot_shld;
    assign sum_alu  = head_sum + OFF_ALU;
    assign sum_mul  = head_sum + OFF_MUL;
    assign sum_sfu  = head_sum + OFF_SFU;
    assign sum_div  = head_sum + OFF_DIV;
    assign sum_shld = head_sum + OFF_SHLD;
    assign wrp_alu  = sum_alu[SLOT_W-1:0]  - BM_LEN_S;
    assign wrp_mul  = sum_mul[SLOT_W-1:0]  - BM_LEN_S;
    assign wrp_sfu  = sum_sfu[SLOT_W-1:0]  - BM_LEN_S;
    assign wrp_div  = sum_div[SLOT_W-1:0]  - BM_LEN_S;
    assign wrp_shld = sum_shld[SLOT_W-1:0] - BM_LEN_S;
    assign slot_alu  = (sum_alu  >= BM_LEN_X) ? wrp_alu  : sum_alu[SLOT_W-1:0];
    assign slot_mul  = (sum_mul  >= BM_LEN_X) ? wrp_mul  : sum_mul[SLOT_W-1:0];
    assign slot_sfu  = (sum_sfu  >= BM_LEN_X) ? wrp_sfu  : sum_sfu[SLOT_W-1:0];
    assign slot_div  = (sum_div  >= BM_LEN_X) ? wrp_div  : sum_div[SLOT_W-1:0];
    assign slot_shld = (sum_shld >= BM_LEN_X) ? wrp_shld : sum_shld[SLOT_W-1:0];

    logic busy_slot_alu, busy_slot_mul, busy_slot_sfu, busy_slot_div, busy_slot_shld;
    assign busy_slot_alu  = bitmap_cleared[slot_alu];
    assign busy_slot_mul  = bitmap_cleared[slot_mul];
    assign busy_slot_sfu  = bitmap_cleared[slot_sfu];
    assign busy_slot_div  = bitmap_cleared[slot_div];
    assign busy_slot_shld = bitmap_cleared[slot_shld];

    // =========================================================================
    // The four occupancy gates (§4.3), all one construction
    // =========================================================================

    // future occupancy = the FIFO's committed depth + everything issued to it
    // that has not reached it yet, and the gate refuses the op that would
    // overflow the cap. Both totals are free-running wrapping counters and the
    // in-transit term is their MODULAR difference — exact, because the true
    // difference is bounded by the depth this very gate enforces.
    //
    // KNOWN CONTRACT NOTE, GLOBAL PATH (ledgered, do not compensate here):
    // `st_fifo_count_q` opens an entry at its FIRST BEAT push while
    // `st_fifo_pushes_q` counts at the META push, so a mid-walk entry is
    // counted by both terms and the composed gate is up to ONE ENTRY more
    // conservative than the sim's mid-walk. The composition is implemented as
    // specified; the divergence is the plan's to dispose of.
    logic [LST_SUM_W-1:0] lst_size_x;
    logic [LST_SUM_W-1:0] lst_flight_x;
    logic                 ldst_occ_full;
    assign lst_size_x   = {{(LST_SUM_W-LST_SZ_W){1'b0}}, st_fifo_count_q};
    assign lst_flight_x = {{(LST_SUM_W-LST_CNT_W){1'b0}},
                           (ldst_issued_q - st_fifo_pushes_q)};
    assign ldst_occ_full = (lst_size_x + lst_flight_x + LST_ONE) > LST_CAP;

    // The shared path's split differs from the global one for a structural
    // reason: `smem_unit` publishes a COMPLETION total, not a push total, so
    // the in-transit term is measured from completions and the sum collapses
    // to (issued - completions) + 1 > depth. Written in the sim's shape
    // anyway, because the shape is what makes the mirror legible: the term
    // added here is "issued but not yet in the FIFO", which for this path
    // also covers the op the unit has already popped and is still serving.
    // CONSEQUENCE: the shared gate is up to one entry MORE CONSERVATIVE than
    // the sim's, whose in-transit term counts only the addr-gen walk.
    // Ledgered with the global-path note above.
    logic [SMM_SUM_W-1:0] smm_size_x;
    logic [SMM_SUM_W-1:0] smm_pop_x;
    logic [SMM_SUM_W-1:0] smm_flight_x;
    logic                 smem_occ_full;
    assign smm_size_x   = {{(SMM_SUM_W-SMM_SZ_W){1'b0}}, sm_fifo_size_q};
    assign smm_pop_x    = {{(SMM_SUM_W-SMM_CNT_W){1'b0}},
                           (smem_issued_q - sm_completions_q)};
    assign smm_flight_x = smm_pop_x - smm_size_x;
    assign smem_occ_full = (smm_size_x + smm_flight_x + SMM_ONE) > SMM_CAP;

    logic [TEN_SUM_W-1:0] ten_size_x;
    logic [TEN_SUM_W-1:0] ten_flight_x;
    logic                 ten_occ_full;
    assign ten_size_x   = {{(TEN_SUM_W-TEN_SZ_W){1'b0}}, ten_size_q};
    assign ten_flight_x = {{(TEN_SUM_W-TEN_CNT_W){1'b0}},
                           (tensor_issued_q - ten_pushes_q)};
    assign ten_occ_full = (ten_size_x + ten_flight_x + TEN_ONE) > TEN_CAP;

    logic [CPY_SUM_W-1:0] cpy_size_x;
    logic [CPY_SUM_W-1:0] cpy_flight_x;
    logic                 cpy_occ_full;
    assign cpy_size_x   = {{(CPY_SUM_W-CPY_SZ_W){1'b0}}, cp_size_q};
    assign cpy_flight_x = {{(CPY_SUM_W-CPY_CNT_W){1'b0}},
                           (copy_issued_q - cp_pushes_q)};
    // `cp_full_q` is the producer's own verdict and is ORed in as belt and
    // braces: it is implied by the arithmetic at a matched COPY_FIFO_DEPTH,
    // and it is what still refuses correctly if the parameter ever drifts
    // from the engine's.
    assign cpy_occ_full = cp_full_q
                       || ((cpy_size_x + cpy_flight_x + CPY_ONE) > CPY_CAP);

    // =========================================================================
    // The SHLD reserved-writeback predicate (§4.3, §4.7)
    // =========================================================================

    // The logical clock's value DURING this cycle — the sim increments it at
    // the top of evaluate() and every reservation read sees the incremented
    // value.
    logic [LC_W-1:0] lc_now;
    assign lc_now = logical_cycle_q + LC_ONE;

    // The shared path is empty iff every op issued to it has completed.
    logic smem_path_empty;
    assign smem_path_empty = (smem_issued_q == sm_completions_q);

    // The pipelined case: every op in flight is a reserved load running on
    // schedule (`pred_valid_q`), and the newest reservation frees the
    // single-in-flight unit no later than the cycle before this load's pop
    // wants it. The compare is a MODULAR >= — a signed difference test, exact
    // because the operands are within a handful of logical cycles of each
    // other and LC_W is far wider than that.
    logic [LC_W-1:0] pred_diff;
    logic            pred_ok;
    assign pred_diff = (lc_now + SHLD_POP_OFF) - pred_free_q;
    assign pred_ok   = pred_valid_q && !pred_diff[LC_W-1];

    // Path-level half of the reservability predicate; the per-warp half (this
    // candidate is a writing-back shared LOAD) joins it in the scan.
    logic smem_path_ok;
    assign smem_path_ok = smem_path_empty || pred_ok;

    // =========================================================================
    // Per-warp eligibility scan (the sim's gate order, :347-723)
    // =========================================================================

    logic [NUM_WARPS-1:0] elig;
    logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] outc;

    // Per-warp derived predicates, kept as arrays so the selected warp's
    // copies can be reused verbatim by the issue bookkeeping below (one
    // definition, two readers — the gate and the effect can never disagree).
    logic [NUM_WARPS-1:0] w_writes_back;
    logic [NUM_WARPS-1:0] w_global;
    logic [NUM_WARPS-1:0] w_consumed;
    logic [NUM_WARPS-1:0] w_reservable;
    logic [NUM_WARPS-1:0][11:0] w_tmrow;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_scan
        // This warp's head candidate, as a scalar struct (see the note above
        // the genvar declaration).
        issue_pkg::ib_entry_t e;
        assign e = hd_entry_q[gw*ENT_W +: ENT_W];

        // Fields THIS warp's gates do not read, sunk explicitly rather than
        // waived so the set stays visible. Two groups:
        //   - never read anywhere: `predicted_taken` reconstructs the §4.2
        //     prediction at RESOLVE (the ALU's, out of `op[7]`); `is_ecall`
        //     gates nothing because ECALL dispatches like any SYSTEM op and
        //     retires on the `deact_*` face; `is_cpshape` gates nothing
        //     because CPSHAPE dispatches to the ALU and its shape write is
        //     dispatch-side (§2.7.1; module header).
        //   - read only on the SELECTED copy, at issue: `pc` and `op` ride
        //     the bundle, and the three issue-effect flags arm the shadow,
        //     the tensor counter and the copy counter.
        assign unused_ent_bits[gw] = e.predicted_taken ^ e.is_ecall
                                   ^ e.is_cpshape ^ e.shadow_setting
                                   ^ e.is_tensor_writer ^ e.is_cpasync
                                   ^ (^e.pc) ^ (^e.op);

        // §4.7's x0 rule: an op with no rd, or rd == x0, writes nothing,
        // reserves no bitmap slot and marks no pending bit.
        assign w_writes_back[gw] = e.has_rd && (e.rd != {DEST_W{1'b0}});

        // §2.4/§5.2: direction and path are separate decoded facts, so a
        // GLOBAL op is exactly "a memory op that is not shared".
        assign w_global[gw] = (e.is_load || e.is_store)
                           && !e.is_shared;

        // The issue-consumed set (§2.5, §2.7.3, §4.8.1, §4.9). Gating the
        // whole structural block on this is equivalent to the sim's
        // dispatch-unit dispatch — its SYSTEM ops pass every structural gate
        // vacuously and its INVALID (target NONE) skips them — and is
        // additionally robust to whatever `unit` decode puts on an INVALID.
        assign w_consumed[gw] = e.is_barrier || e.is_twait
                             || e.is_cpwait  || e.is_tmembase
                             || e.is_ebreak  || e.is_invalid;

        // §2.2/§7.1: base-relative row resolution wraps ONCE to 12 bits.
        assign w_tmrow[gw] = tmem_base_q[gw] + e.imm[11:0];

        // A shared LOAD that writes back is reservable when the path's timing
        // is predictable (§4.3). Stores and x0 loads occupy the unit but never
        // reserve.
        assign w_reservable[gw] = e.is_shared && e.is_load
                               && w_writes_back[gw] && smem_path_ok;

        // ---- the gate terms, in scan order --------------------------------
        logic g_sb;
        logic g_twait;
        logic g_cpwait;
        logic g_parity;
        logic g_struct;
        logic elig_w;
        logic [issue_pkg::OUTCOME_W-1:0] o_struct;
        logic [issue_pkg::OUTCOME_W-1:0] outc_w;

        // RAW on both source fields plus WAW on the destination (§4.3, §8).
        // Both source fields are read unconditionally — decode's x0 contract
        // (module header) is what makes that safe, and bit 0 of every pending
        // word is a constant zero. TMMA's rd-as-source already rides `rs2`
        // (a decode-side field mux, §4.4), so it needs no special case here.
        assign g_sb = pending_q[gw][e.rs1]
                   || pending_q[gw][e.rs2]
                   || (w_writes_back[gw] && pending_q[gw][e.rd]);

        // §2.5/§2.7.3: held while the warp's own counter is STRICTLY greater
        // than the unsigned 12-bit threshold; imm == 0 is the full drain. The
        // counter is zero-extended to the immediate's width (OUTSTANDING_W is
        // 8; a counter wider than 12 would make the replication illegal, which
        // is the intended elaboration failure).
        assign g_twait = e.is_twait
                      && ({{(12-CNT_W){1'b0}}, outstanding_tensor_q[gw]}
                          > e.imm[11:0]);
        assign g_cpwait = e.is_cpwait
                       && ({{(12-CNT_W){1'b0}}, outstanding_copy_q[gw]}
                           > e.imm[11:0]);

        // §4.3's structural port gate: a TMEMRD whose resolved row parity
        // equals the parity the orchestrator's drain reads at this
        // candidate's execute cycle is ineligible for this cycle only.
        assign g_parity = e.is_tmemrd && par_conflict[w_tmrow[gw][0]];

        // The per-unit structural gate. Every arm reads only committed state
        // plus the shared per-cycle terms above.
        always_comb begin
            g_struct = 1'b0;
            o_struct = issue_pkg::ISO_UNIT_BUSY_ALU;
            if (!w_consumed[gw]) begin
                case (e.unit)
                    dispatch_pkg::UNIT_LDST: begin
                        o_struct = issue_pkg::ISO_UNIT_BUSY_LDST;
                        if (busy_lst_q > CD_LST_ONE) begin
                            // (1) The addr-gen slot holds one op of EITHER
                            // path and `accept()` overwrites it, so the
                            // cadence is shared by global and shared ops.
                            g_struct = 1'b1;
                        end else if (w_global[gw] && (GATHER_ENTRIES != 0)
                                     && (outstanding_lsu_q[gw] >= GATHER_X)) begin
                            // (1b) The warp's own §5.2.1 memory budget, not
                            // the unit: held here so the successor blocks
                            // only its own warp.
                            g_struct = 1'b1;
                            o_struct = issue_pkg::ISO_LSU_OUTSTANDING;
                        end else if (e.is_shared ? smem_occ_full
                                                       : ldst_occ_full) begin
                            // (2) FIFO occupancy, path-selected.
                            g_struct = 1'b1;
                        end else if (w_reservable[gw] && busy_slot_shld) begin
                            // (3) A reservable SHLD whose slot is taken is
                            // DEFERRED one cycle rather than issued
                            // unreserved: one warp loses one issue slot
                            // instead of the machine losing a whole cycle.
                            g_struct = 1'b1;
                        end
                    end
                    dispatch_pkg::UNIT_DIVIDE: begin
                        o_struct = issue_pkg::ISO_UNIT_BUSY_DIVIDE;
                        // The data-dependent occupancy is polled
                        // (`dv_busy_q`); the travel window covers the cycles
                        // before that poll is observable. Then the worst-case
                        // reserved slot at offset 277.
                        if (dv_busy_q || (busy_div_q > CD_DIV_ONE)) begin
                            g_struct = 1'b1;
                        end else if (w_writes_back[gw] && busy_slot_div) begin
                            g_struct = 1'b1;
                        end
                    end
                    dispatch_pkg::UNIT_TENSOR: begin
                        // Off-arbiter (§4.6.1/§4.7): no countdown, no slot —
                        // occupancy is the whole backpressure.
                        o_struct = issue_pkg::ISO_UNIT_BUSY_TENSOR;
                        g_struct = ten_occ_full;
                    end
                    dispatch_pkg::UNIT_COPY: begin
                        // Off-arbiter (§4.6.2/§4.7), same shape.
                        o_struct = issue_pkg::ISO_UNIT_BUSY_COPY;
                        g_struct = cpy_occ_full;
                    end
                    dispatch_pkg::UNIT_MULTIPLY: begin
                        o_struct = issue_pkg::ISO_UNIT_BUSY_MULTIPLY;
                        if (busy_mul_q > CD_MUL_ONE) begin
                            g_struct = 1'b1;
                        end else if (w_writes_back[gw] && busy_slot_mul) begin
                            g_struct = 1'b1;
                        end
                    end
                    dispatch_pkg::UNIT_SFU: begin
                        o_struct = issue_pkg::ISO_UNIT_BUSY_SFU;
                        if (busy_sfu_q > CD_SFU_ONE) begin
                            g_struct = 1'b1;
                        end else if (w_writes_back[gw] && busy_slot_sfu) begin
                            g_struct = 1'b1;
                        end
                    end
                    dispatch_pkg::UNIT_ALU: begin
                        // Fully pipelined: no input-side structural gate at
                        // all (§4.3), only the writeback bitmap.
                        o_struct = issue_pkg::ISO_UNIT_BUSY_ALU;
                        g_struct = w_writes_back[gw] && busy_slot_alu;
                    end
                    default: begin
                        // UNIT_SYSTEM — the dispatched ECALL. No countdown
                        // and no §4.7 offset; decode's has_rd = 0 contract is
                        // what makes the absent reservation correct.
                        g_struct = 1'b0;
                    end
                endcase
            end
        end

        // The conjunction, first blocking gate wins.
        always_comb begin
            elig_w = 1'b0;
            if (!active_q[gw]) begin
                outc_w = issue_pkg::ISO_INACTIVE;
            end else if (barrier_scan[gw]) begin
                outc_w = issue_pkg::ISO_AT_BARRIER;
            end else if (!hd_valid_q[gw]) begin
                outc_w = issue_pkg::ISO_BUFFER_EMPTY;
            end else if (shadow_q[gw]) begin
                outc_w = issue_pkg::ISO_BRANCH_SHADOW;
            end else if (g_sb) begin
                outc_w = issue_pkg::ISO_SCOREBOARD;
            end else if (g_twait) begin
                outc_w = issue_pkg::ISO_AT_TWAIT;
            end else if (g_cpwait) begin
                outc_w = issue_pkg::ISO_AT_CPWAIT;
            end else if (g_struct) begin
                outc_w = o_struct;
            end else if (g_parity) begin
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
    // Loose round-robin selection
    // =========================================================================

    // Scan position i inspects warp (rr_ptr + i) mod NUM_WARPS. The modulo is
    // a conditional subtract so a non-power-of-two warp count stays legal.
    logic [NUM_WARPS-1:0][WARP_W-1:0] rot_idx;
    logic [NUM_WARPS-1:0] rot_elig;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_rotate
        localparam logic [WARP_W-1:0] GW_C = WARP_W'(gw);
        logic [WARP_W:0] rot_sum;
        logic [WARP_W-1:0] rot_wrap;
        assign rot_sum  = {1'b0, rr_ptr_q} + {1'b0, GW_C};
        assign rot_wrap = rot_sum[WARP_W-1:0] - NW_S;
        assign rot_idx[gw] = (rot_sum >= NW_X) ? rot_wrap
                                               : rot_sum[WARP_W-1:0];
        assign rot_elig[gw] = elig[rot_idx[gw]];
    end
    endgenerate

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

    logic [WARP_W-1:0] sel_warp;
    always_comb begin
        sel_warp = '0;
        for (int unsigned i = 0; i < NUM_WARPS; i++) begin
            if (pick_oh[i]) sel_warp = rot_idx[i];
        end
    end

    logic [NUM_WARPS-1:0] sel_oh;
    assign sel_oh = issue_any ? (WARP_ONE << sel_warp) : {NUM_WARPS{1'b0}};

    // The selected candidate and its per-warp predicates, by AND-OR over the
    // one-hot (the same select network the bundle mux is — plan watch class
    // W1).
    issue_pkg::ib_entry_t se;
    logic [ENT_W-1:0]     se_flat;
    logic [LANES-1:0]     se_mask;
    logic [11:0]          se_tmrow;
    logic                 se_writes_back;
    logic                 se_global;
    logic                 se_consumed;
    logic                 se_reservable;
    always_comb begin
        se_flat        = '0;
        se_mask        = '0;
        se_tmrow       = '0;
        se_writes_back = 1'b0;
        se_global      = 1'b0;
        se_consumed    = 1'b0;
        se_reservable  = 1'b0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (sel_oh[w]) begin
                se_flat        = hd_entry_q[w*ENT_W +: ENT_W];
                se_mask        = mask_q[w];
                se_tmrow       = w_tmrow[w];
                se_writes_back = w_writes_back[w];
                se_global      = w_global[w];
                se_consumed    = w_consumed[w];
                se_reservable  = w_reservable[w];
            end
        end
    end
    assign se = se_flat;

    // The same three fields on the SELECTED entry, plus the four class flags
    // whose per-warp precomputation (`w_global` / `w_consumed`) is what the
    // issue effects read instead of the selected struct.
    logic unused_se_sink;
    assign unused_se_sink = ^{se.predicted_taken, se.is_twait, se.is_cpwait,
                              se.is_ecall, se.is_cpshape, se.is_tmemrd,
                              se.is_store};

    // =========================================================================
    // Issue-time effects
    // =========================================================================

    // The cycle issues at all.
    logic do_issue;
    assign do_issue = run && issue_any;

    // A DISPATCHED issue engages the operand collector; an issue-consumed one
    // occupies the slot and produces nothing (§4.9, §2.5, §2.7.3, §4.8.1).
    logic do_dispatch;
    assign do_dispatch = do_issue && !se_consumed;

    assign hd_pop = do_issue ? sel_oh : {NUM_WARPS{1'b0}};

    // The SHLD reservation is taken when the candidate is reservable and its
    // slot is free — the same two staged reads the scan gate used, so the
    // gate and the effect cannot disagree.
    logic take_shld_reserve;
    assign take_shld_reserve = do_dispatch && se_reservable && !busy_slot_shld;

    // Any shared op that is NOT reserved makes the path's timing
    // unpredictable until it fully drains.
    logic shared_unreserved;
    assign shared_unreserved = do_dispatch && se.is_shared && !take_shld_reserve;

    // The reserved bitmap slot for this issue, and whether one is taken at
    // all. Global loads/stores, tensor writers, CPASYNC, the issue-consumed
    // arms and every x0/no-rd op reserve nothing (§4.7).
    logic              reserve_en;
    logic [SLOT_W-1:0] reserve_slot;
    always_comb begin
        reserve_en   = 1'b0;
        reserve_slot = slot_alu;
        if (take_shld_reserve) begin
            reserve_en   = 1'b1;
            reserve_slot = slot_shld;
        end else if (do_dispatch && se_writes_back) begin
            case (se.unit)
                dispatch_pkg::UNIT_ALU: begin
                    reserve_en   = 1'b1;
                    reserve_slot = slot_alu;
                end
                dispatch_pkg::UNIT_MULTIPLY: begin
                    reserve_en   = 1'b1;
                    reserve_slot = slot_mul;
                end
                dispatch_pkg::UNIT_SFU: begin
                    reserve_en   = 1'b1;
                    reserve_slot = slot_sfu;
                end
                dispatch_pkg::UNIT_DIVIDE: begin
                    reserve_en   = 1'b1;
                    reserve_slot = slot_div;
                end
                default: begin
                    reserve_en = 1'b0;
                end
            endcase
        end
    end

    // Per-unit arming of the issue-spacing countdowns.
    logic arm_mul;
    logic arm_sfu;
    logic arm_lst;
    logic arm_div;
    assign arm_mul = do_dispatch && (se.unit == dispatch_pkg::UNIT_MULTIPLY);
    assign arm_sfu = do_dispatch && (se.unit == dispatch_pkg::UNIT_SFU);
    assign arm_lst = do_dispatch && (se.unit == dispatch_pkg::UNIT_LDST);
    assign arm_div = do_dispatch && (se.unit == dispatch_pkg::UNIT_DIVIDE);

    // The occupancy totals advance per path. The RTL splits the sim's single
    // `ldst_issued_total_` into a GLOBAL and a SHARED counter because the two
    // RTL producers publish per-path totals (`lsu_cluster`'s entry-grain push
    // count; `smem_unit`'s completion count) where the sim has one combined
    // push counter. The split is exact per path; the sim's combined form is
    // strictly coarser (it charges a global op in the addr-gen walk against
    // the shared FIFO's gate and vice versa).
    logic inc_ldst;
    logic inc_smem;
    logic inc_ten;
    logic inc_cpy;
    assign inc_ldst = do_dispatch && (se.unit == dispatch_pkg::UNIT_LDST)
                                  && !se.is_shared;
    assign inc_smem = do_dispatch && (se.unit == dispatch_pkg::UNIT_LDST)
                                  && se.is_shared;
    assign inc_ten  = do_dispatch && se.is_tensor_writer;
    assign inc_cpy  = do_dispatch && se.is_cpasync;

    // §8's fully-inactive-GLOBAL-LOAD pending suppression — THIS module's one
    // home for it, and scoped exactly. Such a load's only completion is the
    // coalescer's entry-retire (§5.2), which names a warp and carries no
    // destination, so a bit set for it would never clear and the warp would
    // wedge on its own next RAW/WAW read. The scope is not generalized: every
    // other unit presents its writeback regardless of the mask, so suppressing
    // there would let the inactive op's own `cmt_*` clear release a LATER
    // same-rd writer's bit early. A fully inactive global STORE is covered
    // vacuously (no rd, so no set is armed in the first place).
    logic inactive_global_load;
    assign inactive_global_load = se.is_load && !se.is_shared
                               && (se_mask == {LANES{1'b0}});

    assign sb_set_en   = do_dispatch && se_writes_back && !inactive_global_load;
    assign sb_set_warp = sel_warp;
    assign sb_set_reg  = se.rd;

    assign tinc_en   = inc_ten;
    assign tinc_warp = sel_warp;
    assign cinc_en   = inc_cpy;
    assign cinc_warp = sel_warp;
    // The outstanding-LSU counter counts GLOBAL ops only and is NOT
    // suppressed by an all-zero mask: the op really occupies a coalescer
    // entry and entry-retire really releases it (§4.3, §8).
    assign linc_en   = do_dispatch && (se.unit == dispatch_pkg::UNIT_LDST)
                                   && se_global;
    assign linc_warp = sel_warp;

    // The issue-consumed arms.
    logic arm_barrier;
    logic arm_tmembase;
    logic arm_fault;
    assign arm_barrier  = do_issue && se.is_barrier;
    assign arm_tmembase = do_issue && se.is_tmembase;
    assign arm_fault    = do_issue && (se.is_ebreak || se.is_invalid);

    // The issue face's payload, packed in `dispatch_bundle_t`'s field
    // declaration order (MSB first). Packing rather than per-field assignment
    // keeps the enum-typed `unit` field free of a type cast.
    logic [BUNDLE_W-1:0] bundle_d;
    assign bundle_d = {sel_warp, se.pc, se.unit, se.op, se.has_rd,
                       se.rd, se.rs1, se.rs2, se.imm, se_mask};

    // =========================================================================
    // Registered state updates
    // =========================================================================

    // Warp residency (§6.5). Reset ALL-ACTIVE: kernel-launch residency — a
    // configured warp count below NUM_WARPS, and the launch-time activation
    // itself — belongs to the host interface (§6.2), which does not exist;
    // all-active at reset is the stand-in, and `fl_flush` deliberately does
    // not touch it (§4.8.1 step 6 is the controller's, after the drain).
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            active_q <= {NUM_WARPS{1'b1}};
        end else if (adv && deact_valid_q) begin
            active_q[deact_warp_q] <= 1'b0;
        end
    end

    // Barrier arrivals (§4.9). Release first, then this cycle's arrival, so a
    // warp arriving on a release cycle stays parked for the next wave.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            barrier_arrived_q <= '0;
        end else if (run) begin
            barrier_arrived_q <= barrier_scan
                               | (arm_barrier ? sel_oh : {NUM_WARPS{1'b0}});
        end
    end

    // Branch shadow (§4.3, row 5). Clears are un-gated (see the header);
    // the set is an issue effect and freezes with issue.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            shadow_q <= '0;
        end else begin
            shadow_q <= (shadow_q & ~(bs_clear | rdz_clear))
                      | ((do_dispatch && se.shadow_setting) ? sel_oh
                                                            : {NUM_WARPS{1'b0}});
        end
    end

    // Per-warp TMEM base (§2.5). Immediate-only, issue-consumed, applied in
    // program order at exactly the point the scheduler consumes the
    // instruction — which is why it needs no scoreboard bit and no gate.
    // no-reset: read only through `w_tmrow`, whose two consumers (the TMEMRD
    // parity gate and the tensor-writer sideband) are qualified by a head
    // entry that the kernel's own TMEMBASE precedes; §6.6's launch clear is
    // the host interface's.
    always_ff @(posedge clk) begin
        if (arm_tmembase) begin
            tmem_base_q[sel_warp] <= se.imm[11:0];
        end
    end

    // The round-robin pointer, unconditionally +1 per non-frozen cycle
    // (§4.3): idle cycles and issue-consumed cycles advance it too, which is
    // what makes the scan's starting point rotate uniformly.
    logic [WARP_W:0] rr_sum;
    logic [WARP_W-1:0] rr_wrap;
    assign rr_sum  = {1'b0, rr_ptr_q} + WCNT_ONE;
    assign rr_wrap = rr_sum[WARP_W-1:0] - NW_S;
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            rr_ptr_q <= '0;
        end else if (run) begin
            rr_ptr_q <= (rr_sum >= NW_X) ? rr_wrap
                                         : rr_sum[WARP_W-1:0];
        end
    end

    // The per-unit spacing countdowns (§4.3). Decrement-or-arm in one
    // expression: arming wins, exactly as the sim's top-of-evaluate decrement
    // followed by a bottom-of-evaluate write does. ALU has no countdown at
    // all — it is fully pipelined and bounded only by the bitmap.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            busy_mul_q <= '0;
            busy_sfu_q <= '0;
            busy_lst_q <= '0;
            busy_div_q <= '0;
        end else if (run) begin
            busy_mul_q <= arm_mul ? CD_MUL_ARM
                        : (busy_mul_q != '0) ? (busy_mul_q - CD_MUL_ONE) : '0;
            busy_sfu_q <= arm_sfu ? CD_SFU_ARM
                        : (busy_sfu_q != '0) ? (busy_sfu_q - CD_SFU_ONE) : '0;
            busy_lst_q <= arm_lst ? CD_LST_ARM
                        : (busy_lst_q != '0) ? (busy_lst_q - CD_LST_ONE) : '0;
            // DIVIDE's slot is the issue->accept TRAVEL WINDOW, not an
            // occupancy: after it elapses the gate hands off to `dv_busy_q`.
            busy_div_q <= arm_div ? CD_DIV_ARM
                        : (busy_div_q != '0) ? (busy_div_q - CD_DIV_ONE) : '0;
        end
    end

    // The binding writeback bitmap and its head.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            bitmap_q <= '0;
            head_q   <= '0;
        end else if (run) begin
            bitmap_q <= bitmap_cleared
                      | (reserve_en ? (BM_ONE << reserve_slot) : {BM_LEN{1'b0}});
            head_q   <= head_next;
        end
    end

    // The four issued totals. Free-running and WRAPPING, and deliberately
    // untouched by `fl_flush` (see the header): their partner counters have
    // no flush port, so clearing one half alone would corrupt the modular
    // difference for the rest of the run.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ldst_issued_q   <= '0;
            smem_issued_q   <= '0;
            tensor_issued_q <= '0;
            copy_issued_q   <= '0;
        end else if (run) begin
            if (inc_ldst) ldst_issued_q   <= ldst_issued_q   + LST_INC;
            if (inc_smem) smem_issued_q   <= smem_issued_q   + SMM_INC;
            if (inc_ten)  tensor_issued_q <= tensor_issued_q + TEN_INC;
            if (inc_cpy)  copy_issued_q   <= copy_issued_q   + CPY_INC;
        end
    end

    // The logical (non-frozen) cycle counter — the one clock authority for
    // every reserved-SHLD deadline (§4.7's single-clock-authority note). It
    // advances on every non-frozen cycle INCLUDING a panic-inhibited one,
    // which is the sim's ordering.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            logical_cycle_q <= '0;
        end else if (adv) begin
            logical_cycle_q <= logical_cycle_q + LC_ONE;
        end
    end

    // The pipelined-reservation predictor. Valid only while every op in the
    // shared path is a reserved load on schedule; any unreserved shared op
    // invalidates it until the path drains and the next reservation re-arms
    // it. A reservation taken off a stale prediction simply completes late
    // and falls back — the predictor affects whether a reservation is
    // attempted, never correctness.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            pred_valid_q <= 1'b0;
            pred_free_q  <= '0;
        end else if (run) begin
            if (take_shld_reserve) begin
                pred_valid_q <= 1'b1;
                pred_free_q  <= lc_now + SHLD_WB_OFF;
            end else if (shared_unreserved) begin
                pred_valid_q <= 1'b0;
            end
        end
    end

    // =========================================================================
    // The issue face, its sidebands, the fault face, the diagnostics
    // =========================================================================

    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            is_valid_q <= 1'b0;
        end else if (run) begin
            is_valid_q <= do_dispatch;
        end
    end

    // no-reset: the bundle is consumed only when `is_valid_q` (reset) is set.
    always_ff @(posedge clk) begin
        if (do_dispatch) begin
            is_bundle_q <= bundle_d;
        end
    end

    // no-reset: `tmrow_q` is consumed only alongside a tensor-writer bundle.
    always_ff @(posedge clk) begin
        if (inc_ten) begin
            tmrow_q <= se_tmrow;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            swb_valid_q <= 1'b0;
        end else if (run) begin
            swb_valid_q <= take_shld_reserve;
        end
    end

    // no-reset: consumed only when `swb_valid_q` (reset) is set.
    always_ff @(posedge clk) begin
        if (take_shld_reserve) begin
            swb_deadline_q <= lc_now + SHLD_WB_OFF;
        end
    end

    // The §4.8.1 step-1 fault registration.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            pf_valid_q <= 1'b0;
        end else if (run) begin
            pf_valid_q <= arm_fault;
        end
    end

    // no-reset: consumed only when `pf_valid_q` (reset) is set.
    always_ff @(posedge clk) begin
        if (arm_fault) begin
            pf_warp_q  <= sel_warp;
            // §4.8.3: 0x2 = illegal / unrecognized instruction. EBREAK's
            // architectural cause is `r31` lane 0, which only the controller
            // can read (see the port group).
            pf_cause_q <= se.is_invalid ? 4'h2 : 4'h0;
        end
    end

    // Per-warp diagnostics. The selected warp's outcome overrides its scan
    // outcome: ISSUED, except a BARRIER arrival, which the sim records as
    // AT_BARRIER (the warp both issued and parked).
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            diag_q <= '0;
        end else if (run) begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (sel_oh[w]) begin
                    diag_q[w] <= se.is_barrier ? issue_pkg::ISO_AT_BARRIER
                                               : issue_pkg::ISO_ISSUED;
                end else begin
                    diag_q[w] <= outc[w];
                end
            end
        end
    end

endmodule
