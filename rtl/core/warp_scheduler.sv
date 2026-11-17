// warp_scheduler: the §4.3 issue stage. Per-warp eligibility, loose round-robin selection and
// the issue bookkeeping, as three registered ranks: ELIG (cycle N), SELECT (N+1), ACT (N+2).
//
// Spec: §4.3 (scan, spacing countdowns, occupancy gates, SHLD reservation, branch shadow),
// §4.7 (writeback bitmap), §4.9 and §4.9.1 (barrier and grid-barrier planes), §4.8.1 and
// §4.8.3 (fault registration), §2.5 and §2.7.3 (TWAIT, TMEMBASE, CPWAIT), §5.2.1 (LSU
// budget), §5.7 (shared-store RAW gate), §6.5 and §6.6 (residency, TMEM base), §8.
// Sim mirror: `WarpScheduler` (sim/src/timing/warp_scheduler.cpp); the gate order and the
// issue-consumed / dispatched split are that class's.
//
// Ports:
//   hd0_*, hd1_*, hd*_pend_q, mask_q   REGISTERED fwd from instr_buffer and reconv_stack;
//                                      hd_pop COMBINATIONAL back (that warp's pair advances one).
//   deact_*, lch_*                     REGISTERED fwd: opcol's ECALL retirement, the launch face.
//   bs_clear, rdz_clear, rc_*          COMBINATIONAL back; applied on frozen cycles too.
//   occupancy, counters, dv_busy_q,    REGISTERED committed state; par_conflict and the
//   par_conflict, sm_store_path_*      quiescence pin are read live.
//   sb_set_*, tinc/cinc/linc_oh        ACT-rank faces, latched by scoreboard at the ACT edge.
//   set_prev_*_q                       REGISTERED fwd to instr_buffer.
//   is_valid_q, is_bundle_q            REGISTERED fwd to opcol; held through a freeze.
//   tmrow_q, cps_valid_q               REGISTERED sidebands; the composition owes one more rank.
//   swb_*, logical_cycle_q             REGISTERED; no consumer (sm_top sinks them).
//   ar_*                               ACT-rank arm face to reconv_stack (§2.6).
//   pf_*                               REGISTERED fault face to soc_csr's panic plane.
//   diag_q                             REGISTERED, observability only.
//   gbar_all_arrived_q, gbar_release   REGISTERED out, REGISTERED in (§4.9.1 sync node).
//   panic_issue_inhibit, fl_flush      COMBINATIONAL back, REGISTERED fwd; owed together.
//   wb_stall_q                         REGISTERED back from wb_arbiter: the freeze.
//
// Parameter limits: NUM_WARPS <= 2**issue_pkg::WARP_W (WARP_W is not derived). Each of the
// four occupancy caps must equal its producer's depth, and TENSOR_FIFO_DEPTH must be the
// largest (IFT_W is sized from it). issue_pkg::OUTSTANDING_W must stay below 12.
//
// Invariants:
//   1. On a frozen cycle no rank evaluates, decides or acts, and the issue face holds.
//   2. Each winner record acts exactly once, on the first run cycle after its decision. A flush
//      cycle decides nothing and acts on nothing.
//   3. The winner is always its warp's live head: after a pop, hd1 of cycle N is hd0 of N+1.
//   4. A registered verdict is exact or conservative; a term that can turn blocking is live.
//   5. The depth-2 bypass covers both in-flight records for every gate this stage owns.
//   6. Each path's in-transit count never exceeds that path's cap.
//   7. `wsel_q` is one-hot on every cycle.
//   8. Record-B corrections need no rank qualifier: the one-hot is all-zero when nothing was
//      decided.
//   9. `outc` reads ISO_READY_NOT_SELECTED exactly when `elig` is set.
//   10. The §5.7 gate covers every program-order predecessor of a TMMA/TMEMLD.
//   11. The §4.9 release fires when a direct count would, gated on the store path draining.
//   12. The grid plane clears only on the sync node's grant, held across a freeze.
//   13. An INVALID behind its own warp's terminating ECALL raises no fault (§4.8.3).
//
// Design note: resources/rtl_units/warp_scheduler.md
module warp_scheduler #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,

    // Per-warp LSU budget (§5.2.1): the gather file's per-warp entry count
    // (`SimConfig::gather_entries`). 0 disables the gate.
    parameter int unsigned GATHER_ENTRIES = 4,

    // The four §4.3 occupancy caps. Each must equal its producer's depth:
    // `lsu_cluster.FIFO_ENTRIES`, `smem_pkg::FIFO_DEPTH`, `tensor_pkg::TENSOR_FIFO_DEPTH`,
    // `copy_engine.FIFO_DEPTH`. Parameters rather than package references so the file list stays
    // `dispatch_pkg`, `issue_pkg` and `prio_lowest_oh`; a mismatch shows as a port-width warning.
    parameter int unsigned LDST_FIFO_ENTRIES = 4,
    parameter int unsigned SMEM_FIFO_DEPTH   = 4,
    parameter int unsigned TENSOR_FIFO_DEPTH = 128,
    parameter int unsigned COPY_FIFO_DEPTH   = 16,

    // Width of the logical (non-frozen) cycle counter that reserved-SHLD deadlines are stamped in.
    // Modular: a deadline is meaningful only as a signed difference from the clock of at most
    // issue_pkg::WB_OFF_SHLD cycles, so any width well above that is exact.
    parameter int unsigned LC_W = 16
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // ---- per-warp instruction-buffer head face in (REGISTERED forward, instr_buffer) ----
    // Two entries per warp: `hd0` is the head, `hd1` the one behind it. Carried flat and unpacked
    // internally: a packed array of a packed struct is outside the frontend-intersection subset.
    input  logic [NUM_WARPS-1:0]                   hd0_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    input  logic [NUM_WARPS-1:0]                   hd1_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,
    // The §8 pending bits of each entry's rs1/rs2/rd, kept by the buffer (`instr_buffer.sv`
    // `hd0_pend_q`). During cycle E they read pending(E-1) & ~clr(E-1); ORed with this module's
    // `set_prev_*_q` they are pending(E).
    input  logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0] hd0_pend_q,
    input  logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0] hd1_pend_q,

    // Per-warp active mask from `reconv_stack` (§2.6), one per warp for both entries. Read for the
    // bundle's `active_mask` and for §8's fully-inactive global-load pending suppression.
    input  logic [NUM_WARPS-1:0][dispatch_pkg::LANES-1:0] mask_q,

    // Buffer pop (COMBINATIONAL backward): a one-cycle pulse on the selected warp, issue-consumed
    // ops included. Nothing pops on a frozen, inhibited or flush cycle.
    output logic [NUM_WARPS-1:0]                   hd_pop,

    // ---- warp residency in (REGISTERED forward, opcol) ----------------------------------
    // ECALL's retirement (§6.5: marked inactive at dispatch). Applied through a panic inhibit,
    // ignored on a frozen cycle; `opcol` holds the pulse through the same freeze.
    input  logic                                   deact_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           deact_warp_q,

    // ---- branch-shadow clears in (COMBINATIONAL backward) -------------------------------
    // `bs_clear`: `alu_unit`'s correct-resolve pulse (§4.2, §4.3). `rdz_clear`: `fetch_unit`'s
    // redirect-applied clear, visible one edge after the mispredict so the shadow covers the
    // redirect cycle; it also sets `rdz_void_q`. Both apply on frozen cycles.
    input  logic [NUM_WARPS-1:0]                   bs_clear,
    input  logic [NUM_WARPS-1:0]                   rdz_clear,

    // `reconv_stack`'s veto on both clears (§2.6): the warp's JOIN is still draining its
    // parked-group stack, so its shadow stands however the ALU resolved.
    input  logic [NUM_WARPS-1:0]                   rc_hold,
    // The late clear, on the cycle that warp's drain finishes, so a vetoed clear is never the
    // warp's last (`reconv_stack.sv` `rc_clear`).
    input  logic [NUM_WARPS-1:0]                   rc_clear,

    // ---- reconvergence arm face out (§2.6, off the ACT rank) ----------------------------
    // One pulse per issued instruction, issue-consumed ops included (they clear the arm too).
    // `ar_setrpc` arms `reconv_stack`; any other op clears the arm except `ar_hold`, a conditional
    // branch, which consumes it at its own resolve. The reconvergence address goes out as its two
    // addends; `reconv_stack` adds them.
    output logic                                   ar_valid,
    output logic [issue_pkg::WARP_W-1:0]           ar_warp,
    output logic                                   ar_setrpc,
    output logic                                   ar_hold,
    output logic [31:0]                            ar_pc,
    output logic [31:0]                            ar_imm,

    // ---- launch face in (§6.2) ----------------------------------------------------------
    // Loads the residency plane with the launched warps (§6.5) and clears every TMEM base (§6.6)
    // and `ecall_ret_q`. Asserted only from machine idle (§6.2). Reset leaves every warp active
    // for harnesses that never pulse it.
    input  logic                                   lch_valid,
    input  logic [NUM_WARPS-1:0]                   lch_warps,

    // ---- §4.9.1 grid-barrier plane: ready out, release in -------------------------------
    // `gbar_all_arrived_q`: every resident warp is parked on the grid plane, from committed state;
    // `sm_top` ANDs the drain half. `gbar_release`: the sync node's grant, which clears the plane
    // in one step. Ready is forced low the cycle after a release is taken, so the node, which
    // re-arms on seeing ready fall, sees the fall even when a back-to-back GBARRIER refills the
    // plane at the same edge.
    output logic                                   gbar_all_arrived_q,
    input  logic                                   gbar_release,

    // ---- panic control in (soc_csr) -----------------------------------------------------
    // `panic_issue_inhibit` COMBINATIONAL backward, top of cycle (§4.8.1 step 2); `fl_flush`
    // REGISTERED forward (§4.8.1 step 3). An inhibit without a same-cycle `fl_flush` lets the held
    // issue face present again; `soc_csr` ties `fl_flush` low.
    input  logic                                   panic_issue_inhibit,
    input  logic                                   fl_flush,

    // ---- unit occupancy in (REGISTERED committed state, §4.3) ---------------------------
    // `dv_busy_q`: `divide_unit`'s data-dependent busy; the divide gate is busy OR the
    // travel-window countdown.
    input  logic                                   dv_busy_q,

    // `tensor_cmd_fe`: committed FIFO depth and its wrapping push total.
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

    // `smem_unit`: FIFO occupancy (unread), its wrapping completion total (a consumed SHLD
    // writeback, an x0 drop, a finished SHST) and the §5.7 store-path quiescence, a function of
    // that unit's registers alone: read live by the §5.7 RAW gate, sampled by the §4.9 release.
    input  logic [$clog2(SMEM_FIFO_DEPTH+1)-1:0]   sm_fifo_size_q,
    input  logic [$clog2(SMEM_FIFO_DEPTH+1):0]     sm_completions_q,
    input  logic                                   sm_store_path_quiescent_q,

    // ---- TMEM row-parity verdict in (REGISTERED forward, §4.3 TMEMRD gate, §7.1) --------
    // Bit 0: the even row slice is claimed at the candidate's execute cycle; bit 1: the odd slice
    // (the sim's `current_tmemrd_port_conflict()`). Read live in SELECT, so it must describe the
    // drain read three cycles ahead (SELECT, ACT, `opcol`, then the ALU's `tm_req`); `sm_top`
    // folds `tensor_drain`'s `drain_parity_valid_q`/`drain_parity_q`, published at that lookahead.
    input  logic [1:0]                             par_conflict,

    // ---- scoreboard counters in (REGISTERED forward, §8) --------------------------------
    // The pending plane is not read here; the RAW/WAW read uses `hd*_pend_q`.
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_tensor_q,
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_copy_q,
    input  logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_lsu_q,

    // ---- scoreboard write faces out (ACT rank, latched by scoreboard, §8) ---------------
    // Each is per warp, one-hot or zero. `sb_set_reg_w[w]` is meaningful only where `sb_set_oh[w]`
    // is set. `sb_set_oh` is §8's arming rule minus the x0 term (the scoreboard's) and minus
    // fully-inactive global loads (suppressed only here). `linc_oh` counts global memory ops and
    // is not mask-suppressed: the op still occupies a coalescer entry.
    output logic [NUM_WARPS-1:0]                   sb_set_oh,
    output logic [NUM_WARPS-1:0][dispatch_pkg::DEST_W-1:0] sb_set_reg_w,
    output logic [NUM_WARPS-1:0]                   tinc_oh,
    output logic [NUM_WARPS-1:0]                   cinc_oh,
    output logic [NUM_WARPS-1:0]                   linc_oh,

    // ---- previous cycle's set face out (REGISTERED forward, instr_buffer, §8) -----------
    // `sb_set_*` registered once and collected to one warp id: the same fact as the per-warp
    // `set_prev_*_q` bank.
    output logic                                   set_prev_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           set_prev_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        set_prev_reg_q,

    // ---- issue face out (REGISTERED forward to opcol, §4.3, §4.4) -----------------------
    // Held through a stall by this module's freeze.
    output logic                                   is_valid_q,
    output dispatch_pkg::dispatch_bundle_t         is_bundle_q,

    // ---- issue sidebands out (REGISTERED forward) ----------------------------------------
    // Each must reach its consumer with the dispatch face, two edges after ACT; this register is
    // the first edge and the composition owes the second, a one-rank `pipe_delay`.
    // `tmrow_q`: the §2.2/§7.1 effective TMEM row, (tmem_base + imm12) mod 4096, on every
    // dispatched bundle; the tensor writers and TMEMRD both consume it.
    output logic [11:0]                            tmrow_q,
    // `cps_valid_q`: this slot's bundle is a CPSHAPE, otherwise indistinguishable on the dispatch
    // face; the copy dispatch shim latches the shape at dispatch (§2.7.1).
    output logic                                   cps_valid_q,
    // The reserved-SHLD writeback deadline (§4.3, §4.7, §5.7) and the logical clock it is stamped
    // in. No consumer: `smem_unit` has no deadline-hold face. The valid bit is explicit because
    // the modular clock passes through zero.
    output logic                                   swb_valid_q,
    output logic [LC_W-1:0]                        swb_deadline_q,
    output logic [LC_W-1:0]                        logical_cycle_q,

    // ---- fault face out (REGISTERED forward to soc_csr, §4.8.1, §4.8.3) -----------------
    // A one-cycle pulse at the faulting instruction's issue (§4.8.1 step 1). `pf_cause_q` is 0x2
    // for INVALID and 0x0 for EBREAK, whose architectural cause is `r31` lane 0 (§4.8.2), which
    // this stage cannot read.
    output logic                                   pf_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           pf_warp_q,
    output logic [3:0]                             pf_cause_q,

    // ---- per-warp issue diagnostics out (REGISTERED forward) -----------------------------
    // `issue_pkg::issue_outcome_e` per warp, observability only. Matches the sim's
    // `current_diagnostics()` one cycle later: a decision taken on cycle N is reported at edge
    // N+2.
    output logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] diag_q,

    // ---- writeback stall in (REGISTERED backward, wb_arbiter, §4.7) ----------------------
    // The single freeze: high means this cycle is frozen.
    input  logic                                   wb_stall_q
);

    // Kept as its own Verilated class: flattened into a parent, the pinned Verilator build emits
    // colliding DFG temp names. No effect on the netlist.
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
    localparam int unsigned BM_LEN   = issue_pkg::BITMAP_LEN;
    localparam int unsigned BUNDLE_W = dispatch_pkg::BUNDLE_W;

    // Head-face depth: entries per warp evaluated by the ELIG rank.
    localparam int unsigned FACE_D = 2;

    // The blocking plane's columns: one per pick outcome, NUM_WARPS winners plus no decision
    // (`pk_d`).
    localparam int unsigned PK_NONE = NUM_WARPS;      // the no-decision column
    localparam int unsigned PK_N    = NUM_WARPS + 1;

    // §4.7 writeback offsets, used as constant indices into the shifting bitmap.
    localparam int unsigned OI_ALU  = issue_pkg::WB_OFF_ALU;
    localparam int unsigned OI_MUL  = issue_pkg::WB_OFF_MULTIPLY;
    localparam int unsigned OI_SFU  = issue_pkg::WB_OFF_SFU;
    localparam int unsigned OI_DIV  = issue_pkg::WB_OFF_DIVIDE;
    localparam int unsigned OI_SHLD = issue_pkg::WB_OFF_SHLD;

    // The five reservation classes, one-hot in the winner record; a record reserves at most one.
    // ELIG resolves the first four; SHLD's depends on the predictor and is resolved in SELECT.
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

    // In-flight counter width, sized from the tensor cap (assumed the largest of the four) with
    // headroom for the in-flight records the gate adds.
    localparam int unsigned IFT_W = $clog2(TENSOR_FIFO_DEPTH + 4) + 1;
    localparam logic [IFT_W-1:0] IFT_ONE = 1;

    // ---- per-path occupancy geometry ------------------------------------------------------
    // Each gate compares one path's population (the producer's published depth plus this stage's
    // in-transit count) against that path's own cap, at that path's own width. The in-transit
    // count never exceeds the cap (invariant 6); `ift_hi` reports FULL if it ever did.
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

    // Bitmap reservation positions: the ACT rank writes the next-state array, one shift and two
    // ranks past evaluation, so §4.7 offset OFF is reserved at bit OFF - 3.
    localparam logic [BM_LEN-1:0] BM_RES_ALU  = BM_ONE << (OI_ALU  - 3);
    localparam logic [BM_LEN-1:0] BM_RES_MUL  = BM_ONE << (OI_MUL  - 3);
    localparam logic [BM_LEN-1:0] BM_RES_SFU  = BM_ONE << (OI_SFU  - 3);
    localparam logic [BM_LEN-1:0] BM_RES_DIV  = BM_ONE << (OI_DIV  - 3);
    localparam logic [BM_LEN-1:0] BM_RES_SHLD = BM_ONE << (OI_SHLD - 3);

    // Bitmap collision masks per candidate class: bit rc of P1M_cc is set iff a class-rc record
    // reserves one §4.7 cycle beyond a class-cc candidate (record B's window); P2M_cc is the same
    // at two cycles (record A's). At the shipped offsets only P1M_SHLD[RC_MUL] is set
    // (WB_OFF_MULTIPLY == WB_OFF_SHLD + 1). Bit order {SHLD, DIV, SFU, MUL, ALU}.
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

    // Countdown arming values: the spacing minus two, because the ACT rank arms two cycles after
    // evaluation and the depth-2 bypass covers those cycles (`issue_pkg.sv`, the arming note at
    // `DIV_TRAVEL_WINDOW`).
    localparam logic [CD_MUL_W-1:0] CD_MUL_ARM = CD_MUL_W'(issue_pkg::SPACING_MULTIPLY - 2);
    localparam logic [CD_SFU_W-1:0] CD_SFU_ARM = CD_SFU_W'(issue_pkg::SPACING_SFU - 2);
    localparam logic [CD_LST_W-1:0] CD_LST_ARM = CD_LST_W'(issue_pkg::SPACING_LDST - 2);
    localparam logic [CD_DIV_W-1:0] CD_DIV_ARM = CD_DIV_W'(issue_pkg::DIV_TRAVEL_WINDOW - 2);
    localparam logic [CD_MUL_W-1:0] CD_MUL_ONE = 1;
    localparam logic [CD_SFU_W-1:0] CD_SFU_ONE = 1;
    localparam logic [CD_LST_W-1:0] CD_LST_ONE = 1;
    localparam logic [CD_DIV_W-1:0] CD_DIV_ONE = 1;

    // SHLD predictor countdown: cycles until the newest reserved SHLD's writeback frees the
    // scratchpad unit. Armed with WB_OFF_SHLD - 1: the same rank compensation as `SHLD_WB_STAMP`.
    localparam int unsigned PRED_CD_W = $clog2(issue_pkg::WB_OFF_SHLD + 1);
    localparam logic [PRED_CD_W-1:0] PRED_CD_ARM = PRED_CD_W'(issue_pkg::WB_OFF_SHLD - 1);
    localparam logic [PRED_CD_W-1:0] PRED_CD_ONE = 1;
    localparam logic [PRED_CD_W-1:0] PRED_CD_POP = PRED_CD_W'(issue_pkg::POP_OFF_SHLD + 1);

    // ---- counter threshold tests ------------------------------------------------------------
    // Each §2.5/§2.7.3/§5.2.1 hold is `counter + inc RELATION threshold`, `inc` being record A's
    // increment: the committed counter is compared against the threshold and `inc` joins at the
    // final OR, outside any carry chain. OUTSTANDING_W < 12 makes the immediate's high slice a
    // zero test. The §5.2.1 threshold is the constant GATHER_ENTRIES (hd1 tests G - 1), so its
    // cases are elaborated.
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

    // Reserved-SHLD stamp offset. The deadline names the reserved cycle (ELIG + WB_OFF_SHLD) by
    // the logical clock's value at that cycle's end; the stamp is taken at ACT, two cycles after
    // ELIG, hence WB_OFF_SHLD - 1. Checked by tb_warp_scheduler.
    localparam logic [LC_W-1:0] SHLD_WB_STAMP =
        LC_W'(issue_pkg::WB_OFF_SHLD - 1);

    // ==== Freeze / run control ===================================================================

    // `adv`: not frozen by the writeback stall. `run`: all three ranks execute. They differ during
    // a panic inhibit, which stops the ranks but not the logical clock or the residency
    // deactivation.
    logic adv;
    logic run;
    assign adv = !wb_stall_q;
    assign run = adv && !panic_issue_inhibit;

    // ==== Registered state =======================================================================

    // ---- select-rank state -------------------------------------------------
    logic [NUM_WARPS-1:0]       active_q;
    logic [NUM_WARPS-1:0]       barrier_arrived_q;
    // §4.9.1's grid arrival plane, independent of `barrier_arrived_q`: set at a GBARRIER's issue,
    // cleared only by the release grant and `fl_flush`.
    logic [NUM_WARPS-1:0]       gbar_arrived_q;
    // A release grant held until the first `run` cycle takes it, so a grant on a frozen or
    // inhibited cycle is not lost (the node's grant is one cycle wide).
    logic                       gbar_rel_pend_q;
    logic [NUM_WARPS-1:0]       shadow_q;
    // The redirect that cleared this warp's shadow also emptied its buffer (§4.2) after the ELIG
    // rank read the face, so the registered verdict describes entries the redirect removed. Voids
    // it until the next ELIG rank reads the flushed face; without it the warp reissues its
    // pre-flush head. Exact: §4.3 evaluates head-empty at issue.
    logic [NUM_WARPS-1:0]       rdz_void_q;

    // This warp's terminating ECALL has issued: §4.8.3's fetch-ahead carve-out (see the spec's RTL
    // note there). Set at the ECALL's ACT rank, before any successor acts; gates only the
    // cause-0x2 fault arm. Cleared by the launch face, not by `fl_flush`.
    logic [NUM_WARPS-1:0]       ecall_ret_q;

    logic                       eq_noarr_q; // the §4.9 equality, one cycle ahead...
    logic                       eq_arr_q;   // ...with the winner's possible arrival
    logic [NUM_WARPS-1:0]       arr_oh_q;   // ...and which warp, if any, arrived
    logic [NUM_WARPS-1:0][11:0] tmem_base_q;
    logic [WARP_W-1:0]          rr_ptr_q;
    logic [NUM_WARPS-1:0]       rr_mask_q;  // warp w is at or past the pointer

    // The warp the previous selection popped: its live entry is the one the ELIG rank evaluated as
    // hd1. Holds through a freeze, in step with the verdict pair.
    logic [NUM_WARPS-1:0]       pop_prev_q;

    // ---- the captured head face (the ACT rank's mux source) -------------------------------------
    // The live hd0 entries and masks as they stood on the SELECT cycle; by the ACT cycle the
    // winner's buffer has popped. Only hd0 is captured: the winner is the live head (invariant 3).
    logic [NUM_WARPS*ENT_W-1:0]        hd_ent_r;
    logic [NUM_WARPS-1:0][LANES-1:0]   mask_r;

    // ---- the winner record (select -> act) ------------------------------------------------
    // Only the raw winner one-hot and its validity register after the pick. The per-warp
    // live-verdict planes `lvr_*_q` register beside it, and the record's facts (`rec_*`) are
    // derived next cycle as one AND-OR of the two. No bypass term reads the captured face.
    logic                 wr_valid_q;      // a warp was selected
    // Per-warp replicas of `wr_valid_q` (same D input) so each warp's `act_w` reads its own flop;
    // they serve `if_warp_oh`, `ecall_ret_set` and the scoreboard write faces only. Timing-driven
    // replication; the attributes keep the copies from merging.
    (* dont_merge, dont_touch = "yes" *) logic [NUM_WARPS-1:0] wr_valid_x_q;
    logic [NUM_WARPS-1:0] act_w;            // `act`, per warp
    logic [NUM_WARPS-1:0] wr_sel_oh_q;     // which one (the ACT rank's select)

    // The same decision, one-hot over the pick's NUM_WARPS + 1 outcomes (bit PK_NONE: no
    // decision): the column selector into the blocking plane and verdict pair (`el_w`). Equals
    // {!wr_valid_q, wr_sel_oh_q}, except that after reset or flush its warp columns are zero while
    // `wr_sel_oh_q` is stale.
    logic [PK_N-1:0]      wsel_q;

    // Per-warp live-verdict planes: SELECT's pop-selected view of the ELIG verdict pair (plus the
    // SHLD reservation verdict), registered at the pick edge.
    // no-reset: consumed only under `wr_valid_q` (reset) via the derived record facts.
    logic [NUM_WARPS-1:0][RC_N-1:0]   lvr_res_cls_q;
    logic [NUM_WARPS-1:0][DEST_W-1:0] lvr_rd_q;
    logic [NUM_WARPS-1:0][UC_N-1:0]   lvr_arm_q;
    logic [NUM_WARPS-1:0][PC_N-1:0]   lvr_inc_q;
    logic [NUM_WARPS-1:0]             lvr_dispatch_q;
    logic [NUM_WARPS-1:0]             lvr_set_arm_q;
    logic [NUM_WARPS-1:0]             lvr_linc_q;
    logic [NUM_WARPS-1:0]             lvr_fault_q;
    logic [NUM_WARPS-1:0]             lvr_fault_inv_q;

    // ---- the previous cycle's scoreboard set, per warp ------------------------------------
    // The set that landed at the last edge, which `hd*_pend_q` leaves out. Per warp, so warp w's
    // RAW/WAW compare is a local flop read. Equal to the ACT rank's `sb_set_*` face, registered.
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

    // ---- in-flight accounting (§4.3 occupancy gates) ---------------------------------------
    // Per path: ops issued here and not yet taken by the producer, and a registered copy of each
    // producer's free-running total, whose change is a take.
    logic [PC_N-1:0][IFT_W-1:0] ift_q;
    logic [$clog2(LDST_FIFO_ENTRIES+1):0] st_pushes_r;
    logic [$clog2(SMEM_FIFO_DEPTH+1):0]   sm_compl_r;
    logic [$clog2(TENSOR_FIFO_DEPTH+1):0] ten_pushes_r;
    logic [$clog2(COPY_FIFO_DEPTH+1):0]   cp_pushes_r;

    // ---- the ACT rank enable ----------------------------------------------------------------
    // Read by ELIG as its record-A bypass and by SELECT as its record-B correction: one definition
    // for gate and effect.
    logic              act;
    logic [WARP_W-1:0] a_warp;

    // genvar declared outside the loop header, inside an explicit generate
    // region (rtl_coding_standard.md § The subset is pinned empirically).
    genvar gw;
    genvar gk;
    genvar gr;

    // ==== The head face, as a two-deep array =====================================================

    // Each entry is sliced into a packed-array element, then assigned whole to a scalar
    // `ib_entry_t` before any member access: a member select of an array element is outside the
    // frontend-intersection subset (the yosys frontend silently invents a net).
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
    // `sm_fifo_size_q` has no reader: the shared path's in-flight count already covers the FIFO's
    // entries. Sunk so the producer's published face stays wired.
    assign unused_sink = (^unused_ent_bits) ^ (^sm_fifo_size_q);

    // ==== The record's facts, from the one-hot and the per-warp planes ===========================

    // The record's narrow control facts: one AND-OR of the registered winner one-hot against the
    // per-warp planes. ACT reads them as its effects, ELIG as its record-A bypass, SELECT as its
    // record-B guards, so gate and effect cannot disagree.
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

    // The record's TMEMBASE write and ECALL retirement, per warp off the captured face: warp w's
    // capture is the winner's entry whenever the one-hot names w. One enable drives the
    // `tmem_base_q` write and the ELIG parity bypass. The write ignores the freeze and the flush,
    // as if the base landed at the pick edge; it is idempotent across a stall. `ecall_ret_set` is
    // gated by `act`; `is_ecall` is the flag `opcol` turns into §6.5's deact face.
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
        // Only the TMEMBASE flag, the immediate and the ECALL flag are read per warp; the rest of
        // the capture goes through the ACT rank's mux.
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

    // Record A's reservation class, validity-gated. ELIG reads it as record A; SELECT reads the
    // same fact a cycle later as record B.
    logic [RC_N-1:0] if_res;
    assign if_res = act ? rec_res_cls : {RC_N{1'b0}};

    // ELIG bitmap refuse tests: the committed bit at the unit's own offset, ORed with record A's
    // collision (P2M_*). The P2M terms are zero at the shipped offsets.
    logic bm_alu, bm_mul, bm_sfu, bm_div, bm_shld;
    assign bm_alu  = bitmap_q[OI_ALU]  || (|(if_res & P2M_ALU));
    assign bm_mul  = bitmap_q[OI_MUL]  || (|(if_res & P2M_MUL));
    assign bm_sfu  = bitmap_q[OI_SFU]  || (|(if_res & P2M_SFU));
    assign bm_div  = bitmap_q[OI_DIV]  || (|(if_res & P2M_DIV));
    assign bm_shld = bitmap_q[OI_SHLD] || (|(if_res & P2M_SHLD));

    // ELIG countdown gates. `> 1` is the post-decrement predicate (the sim decrements before its
    // gates read); record A's arming is bypassed in.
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

    // ==== The four occupancy gates (§4.3): ELIG rank, committed adders only ======================

    // Population = the FIFO's committed depth + this stage's in-transit count; the gate refuses an
    // op that would overflow the cap. The in-transit count is a running counter: up on issue, down
    // when the producer's free-running total changes (each producer takes at most one per cycle).
    // Adders read committed state only; record A's take selects among compares at three
    // thresholds, and record B is covered by the per-entry verdicts (design note).
    logic [PC_N-1:0] ift_take;
    assign ift_take[PC_LDST] = (st_fifo_pushes_q != st_pushes_r);
    assign ift_take[PC_SMEM] = (sm_completions_q != sm_compl_r);
    assign ift_take[PC_TEN]  = (ten_pushes_q     != ten_pushes_r);
    assign ift_take[PC_CPY]  = (cp_pushes_q      != cp_pushes_r);

    // Record A's increment per path, for the shared-path emptiness test; the occupancy verdicts
    // read record A off the per-warp plane instead.
    logic [PC_N-1:0] a_inc;
    generate
    for (gk = 0; gk < int'(PC_N); gk++) begin : g_a_inc
        assign a_inc[gk] = act && rec_inc[gk];
    end
    endgenerate

    // Global path: `st_fifo_count_q` opens an entry at its first beat push while
    // `st_fifo_pushes_q` counts it at the meta push, so a mid-walk entry counts twice and the gate
    // is up to one entry more conservative than the sim (`lsu_addr_fifo.sv` `meta_pushes_q`). Not
    // compensated here.

    // `value >= c` for an elaboration constant `c`, without a carry chain: from the MSB down, a
    // clear bit of `c` admits a set bit of `value` under the equal prefix, and a set bit extends
    // the prefix. Both operands at GE_W. `c == 0` is constantly true, so a cap below the threshold
    // offset reads full.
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

    // Per path, one sum and three constant compares:
    // `occ_full_k` (k = 1..3) is `pop + k > cap`, from committed state only. `g_warp`'s
    // per-entry verdicts select among them by record A's take. `cp_full_q`, the producer's own
    // verdict, is ORed in; the arithmetic implies it when COPY_FIFO_DEPTH matches.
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

        // In-transit weight above this path's width is unreachable (invariant 6); folding it in
        // reports FULL if that ever breaks.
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

    // The shared path is empty iff nothing issued to it is in flight; record A's increment is
    // applied after the zero test.
    logic smem_path_empty_a;
    assign smem_path_empty_a = (ift_q[PC_SMEM] == '0) && !a_inc[PC_SMEM];

    // ==== The SHLD reserved-writeback predicate (§4.3, §4.7): ELIG rank ==========================

    // §4.3's predicate (this load's pop lands no earlier than the predecessor's writeback frees
    // the unit) as a countdown of cycles remaining, decremented each run cycle and saturating at
    // zero, compared against a constant.
    logic pred_ok;
    assign pred_ok = pred_valid_q && (pred_cd_q <= PRED_CD_POP);

    // Record A's effect on the predictor: a reservation it takes arms the
    // predictor at this cycle's edge, an unreserved shared op invalidates it.
    // Both are the ACT rank's own decisions, read here.
    logic if_shld_res;
    logic if_shared_unres;
    assign if_shld_res     = act && rec_res_cls[RC_SHLD];
    assign if_shared_unres = act && rec_inc[PC_SMEM] && !rec_res_cls[RC_SHLD];

    // A reservation record A takes re-arms the countdown above the predicate's constant, and an
    // unreserved shared op invalidates, so either forces the bypassed predicate false.
    logic pred_ok_a;
    assign pred_ok_a = (if_shld_res || if_shared_unres) ? 1'b0 : pred_ok;

    logic smem_path_ok_a_d;
    assign smem_path_ok_a_d = smem_path_empty_a || pred_ok_a;

    // ==== The §5.7 shared-store RAW predicate (§4.3): ELIG rank ================================
    // A TMMA/TMEMLD waits until the store path is quiescent (`sm_store_path_quiescent_q`, covering
    // ops already at `smem_unit`) and nothing this stage issued to it is in transit
    // (`ift_q[PC_SMEM]`, record A through `a_inc`, record B through the blocking plane).
    // SM-global, so stricter than §5.7 requires. The completeness and staleness argument is in the
    // design note.
    logic tsmem_ok_a_d;
    assign tsmem_ok_a_d = smem_path_empty_a && sm_store_path_quiescent_q;

    // ==== Per-warp, per-entry eligibility: THE ELIG RANK =========================================

    // Evaluated for both entries of every warp. The live terms (active, both barrier planes,
    // shadow, redirect void, TMEMRD parity) are applied in SELECT.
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

    // Committed-eligible: every per-entry pass condition on committed state (validity, structural,
    // occupancy, the §5.7 committed half and, for entry 1, the four intra-face refusals), so
    // SELECT reads one flop per entry for all of them.
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_ok_d;

    // The intra-face same-warp bypass: when record B pops warp w, B is w's hd0 and the candidate
    // is w's hd1, so the comparison is local to one face. Four separate terms, so each reports its
    // own §4.3 diagnostic, as `current_diagnostics()` does.
    logic [NUM_WARPS-1:0] sw_raw_d;
    logic [NUM_WARPS-1:0] sw_twait_d;
    logic [NUM_WARPS-1:0] sw_cpwait_d;
    logic [NUM_WARPS-1:0] sw_lsu_d;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_warp
        // Warp-local record-A terms read the per-warp plane: under `if_warp_oh[gw]` the record's
        // fact is `lvr_*_q[gw]`. `inc_*` joins each threshold test at the closing OR, never a
        // carry chain.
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
        // Only hd0's immediate low bit reaches hd1, through the row parity.
        logic          h0_tbimm0;

        for (gk = 0; gk < int'(FACE_D); gk++) begin : g_ent
            // This entry, as a scalar struct.
            issue_pkg::ib_entry_t e;
            assign e = ent_face[gw][gk];

            // Fields the ELIG rank does not read: `predicted_taken` (the ALU's, at resolve),
            // `is_ecall` (retirement is the deact face), `is_cpshape` (dispatch-side, §2.7.1),
            // `is_setrpc` (ACT-rank arm face only). `pc`, `op` (but for `op[1:0]`) and
            // `imm[31:12]` reach the bundle from the captured copy.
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

            // The issue-consumed set (§2.5, §2.7.3, §4.8.1, §4.9): no dispatch, so no structural
            // gate, whatever `unit` decode gives an INVALID.
            logic consumed;
            logic dispatch;
            assign consumed = e.is_barrier || e.is_gbarrier
                           || e.is_twait
                           || e.is_cpwait  || e.is_tmembase
                           || e.is_ebreak  || e.is_invalid;
            assign dispatch = !consumed;

            // §8's fully-inactive global-load pending suppression, decided here and read from the
            // same bit by the RAW/WAW bypass and the ACT rank. Such a load completes only by the
            // coalescer's entry-retire (§5.2), which carries no destination, so a set bit would
            // never clear. Global loads only: every other unit writes back regardless of the mask.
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
            // §5.7 RAW gate class: TMMA and TMEMLD, the tensor writers that read operands from the
            // scratchpad (TMEMZ reads none; TMEMRD reads TMEM).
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

            // The four ELIG-resolvable reservation classes (§4.7). Global LDST, tensor writers,
            // CPASYNC, issue-consumed and x0/no-rd ops reserve nothing; SHLD's class is SELECT's,
            // since it depends on the predictor.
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

            // A shared load that writes back has the reservable shape; whether it may reserve also
            // needs the path predicate, which record B can flip, so that conjunction is SELECT's.
            // Stores and x0 loads never reserve.
            assign ev_sld_d[gw][gk] = e.is_shared && e.is_load && wb;

            // A TMEM row is (base + imm) mod 4096 (§2.2, §7.1); the scan needs only its parity,
            // the XOR of the operands' low bits. `tb_base_bit` is the base's low bit with record
            // A's TMEMBASE bypassed in; hd1 takes hd0's immediate when hd0 is a TMEMBASE.
            logic base_bit;
            if (gk == 0) begin : g_par0
                assign base_bit = tb_base_bit[gw];
            end else begin : g_par1
                assign base_bit = h0_tmembase ? h0_tbimm0 : tb_base_bit[gw];
            end
            assign ev_par_d[gw][gk] = base_bit ^ e.imm[0];

            // ---- registered gate terms, in scan order ----------------------------------
            // RAW on rs1/rs2 and WAW on rd (§4.3, §8), with record A's set bypassed in. Both
            // sources are read unconditionally: an unused field carries x0, whose pending bit is
            // constant zero, and TMMA's rd-as-source rides `rs2`. `pd | set_prev` is pending(E):
            // §8 commits clear-then-set, so set wins, as an OR does.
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

            // §2.5/§2.7.3: held while the counter is strictly greater than the unsigned 12-bit
            // threshold (imm == 0 is the full drain). `count + inc > imm` is `(count > imm) ||
            // (inc && count == imm)`, at the counter's width under a zero test of the high bits.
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

            // §5.2.1's per-warp budget, `count + inc >= GATHER_ENTRIES`, in the same shape against
            // a constant; both compares collapse at elaboration outside the counter's range.
            logic th_lsu;
            assign th_lsu = LB0_TRUE
                         || (LB0_GE && (cnt_lsu >= GC_G))
                         || (inc_lsu && LB0_EQ && (cnt_lsu == GC_G1));

            // The per-unit structural gate minus the terms record B can flip (countdowns,
            // occupancy, SHLD deferral), which SELECT re-applies from registered class bits.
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
                                // The addr-gen slot holds one op of either path, so the cadence is
                                // shared.
                                g_struct = 1'b1;
                            end else if (glob && (GATHER_ENTRIES != 0)
                                         && th_lsu) begin
                                // The warp's own §5.2.1 budget: blocks only its own warp.
                                g_struct = 1'b1;
                                o_struct = issue_pkg::ISO_LSU_OUTSTANDING;
                            end
                        end
                        dispatch_pkg::UNIT_DIVIDE: begin
                            o_struct = issue_pkg::ISO_UNIT_BUSY_DIVIDE;
                            // Data-dependent occupancy is polled (`dv_busy_q`); the travel window
                            // covers the cycles before the poll can see the op. Then the reserved
                            // slot.
                            if (dv_busy_q || cd_a[UC_DIV]) begin
                                g_struct = 1'b1;
                            end else if (wb && bm_div) begin
                                g_struct = 1'b1;
                            end
                        end
                        dispatch_pkg::UNIT_TENSOR: begin
                            // Off-arbiter (§4.6.1, §4.7): no countdown and no slot; occupancy,
                            // checked in SELECT, is the whole backpressure.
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
                            // UNIT_SYSTEM, the dispatched ECALL: no countdown and no §4.7 offset;
                            // decode's has_rd = 0 makes the absent reservation correct.
                            g_struct = 1'b0;
                        end
                    endcase
                end
            end

            // The registered half of the conjunction, first blocking gate wins; the live half and
            // the record-B corrections are applied in SELECT at their §4.3 positions.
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

        // ---- per-entry occupancy verdicts (§4.3) -------------------------------------
        // `pop + (takes this entry cannot see) + 1 > cap` at the entry's path class. hd0 (another
        // warp or none won concurrently) counts record A's take plus one op of headroom for the
        // unseen concurrent take; hd1 (this warp won, so the winner was hd0) counts hd0's take
        // exactly. Record A's take (`oc_inc`) selects between two ready verdicts.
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

        // ---- intra-face same-warp bypass (record B) ----------------------------------
        // hd1 against hd0's own effects; applied when B popped this warp.
        issue_pkg::ib_entry_t e1;
        assign e1 = ent_face[gw][1];
        // This view of hd1 serves only the intra-face bypass; the rest of hd1 is read by
        // `g_ent[1]`.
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

        // hd0's +1 folded in: `count + inc + 1 > imm` is
        // `(count >= imm) || (inc && count == imm - 1)`. At imm == 0 the decrement wraps to nonzero
        // high bits, so only `count >= 0` fires: the full drain.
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

        // ---- committed-eligible bit, per entry ---------------------------------------
        // Carries the §5.7 half no record B can flip; B's half (B taking the shared path) and the
        // whole SHLD deferral are blocking-plane columns.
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

    // ==== The ELIG rank's registers ==============================================================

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
    // Committed-eligible bit and blocking plane, folded by SELECT under the decision vector
    // (`el_w`).
    logic [NUM_WARPS-1:0][FACE_D-1:0] ev_ok_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0][PK_N-1:0] pk_q;
    logic [NUM_WARPS-1:0]             sw_raw_q;
    logic [NUM_WARPS-1:0]             sw_twait_q;
    logic [NUM_WARPS-1:0]             sw_cpwait_q;
    logic [NUM_WARPS-1:0]             sw_lsu_q;
    logic                             smem_ok_a_q;
    logic                             tsmem_ok_a_q;
    logic                             bm_shld_q;

    // The verdict pair is flush-cleared (blocked, invalid, not committed-eligible), so post-flush
    // cycles report BUFFER_EMPTY until a fresh ELIG rank; it holds through a freeze in step with
    // `pop_prev_q`. `pk_q` is not reset: it is read only through the fold, under the cleared
    // verdict.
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

    // ==== Record B, applied by the SELECT rank: registered-class guards only =====================

    // Everything SELECT asks of record B is one AND of registered bits. Occupancy is not here: the
    // per-entry `ev_occ_q` verdicts resolve it a rank early.

    // ELIG-resolvable candidate classes record B's reservation blocks (B at OFF+1, P1M_*). All
    // four masks are zero at the shipped offsets; the SHLD class, whose mask is not, goes through
    // `ps_q`.
    logic [RC4_N-1:0] b_blocks;
    assign b_blocks[RC_ALU]  = |(if_res & P1M_ALU);
    assign b_blocks[RC_MUL]  = |(if_res & P1M_MUL);
    assign b_blocks[RC_SFU]  = |(if_res & P1M_SFU);
    assign b_blocks[RC_DIV]  = |(if_res & P1M_DIV);

    // B's shared-path effect (`pm_q`), SHLD-slot claim (`ps_q`) and countdown arming (`pc_q`) come
    // from the pair planes in the select loop, each one AND-OR of the one-hot against flops local
    // to the candidate.

    // Which warp record B popped. Every selection pops, so this is B's warp, and the verdict-pair
    // select reads the same bit.
    logic [NUM_WARPS-1:0] b_pop_oh;
    assign b_pop_oh = pop_prev_q;

    // ==== Barrier release broadcast (§4.9, §5.7): SELECT rank ====================================

    // Release when `active_count > 0 && arrived_count == active_count` (counts, not a subset test,
    // so a warp deactivated while parked leaves both) and the scratchpad store path is quiescent
    // (§4.9, §5.7). Both popcount equalities register a cycle ahead (`eq_noarr_q`, `eq_arr_q`) and
    // the winner's arrival picks one. The quiescence pin is sampled a cycle late (`sq_q`); the
    // staleness argument is in the design note.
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

    // ==== Grid-barrier release consumption (§4.9.1): SELECT rank ===============================
    // No local release: the plane clears only on the sync node's grant. `gbar_rel_pend_q` holds a
    // grant outside the freeze; the take is inside it, on the first `run` cycle.
    logic gbar_rel_take;
    assign gbar_rel_take = (gbar_rel_pend_q || gbar_release) && run;

    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            // The flush clears the plane, so a grant held across it goes too.
            gbar_rel_pend_q <= 1'b0;
        end else begin
            gbar_rel_pend_q <= (gbar_rel_pend_q || gbar_release) && !gbar_rel_take;
        end
    end

    logic [NUM_WARPS-1:0] gbar_scan;
    assign gbar_scan = gbar_rel_take ? {NUM_WARPS{1'b0}} : gbar_arrived_q;

    // ==== THE SELECT RANK ========================================================================

    logic [NUM_WARPS-1:0] elig;
    logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] outc;

    // Each warp's narrow properties, reduced to its live entry by the pop-history select.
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
        // The verdict-pair select: after a pop the live entry is the one ELIG evaluated as hd1.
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

        // ---- record-B corrections, from registered class bits -----------------------
        // Not qualified by `act_w`: the one-hot is all-zero when the pick decided nothing, the
        // blocking plane's no-decision case is its own column, and nothing consumes eligibility on
        // a frozen or flush cycle (design note).
        // The same-warp half, precomputed intra-face, applies exactly when B popped this warp;
        // four terms so each reports at its own gate position.
        logic c_raw;
        logic c_twait;
        logic c_cpwait;
        logic c_lsu;
        assign c_raw    = k && sw_raw_q[gw];
        assign c_twait  = k && sw_twait_q[gw];
        assign c_cpwait = k && sw_cpwait_q[gw];
        assign c_lsu    = k && sw_lsu_q[gw];

        // Countdown half: B armed a unit this candidate wants. `pc_q[gw][e][w']` (entry e wants
        // the unit warp w' would arm) is reduced against the one-hot in `cb_cd`; this cone selects
        // between the two entries' bits.
        logic c_cd;
        assign c_cd = k ? cb_cd[gw][1] : cb_cd[gw][0];

        // Bitmap half: B's reservation stands one §4.7 cycle beyond this candidate's slot.
        logic c_bm;
        assign c_bm = |(v_res4 & b_blocks);

        // Occupancy half: resolved a rank early, one registered bit per entry.
        logic c_occ;
        assign c_occ = k ? ev_occ_q[gw][1] : ev_occ_q[gw][0];

        // A reservable SHLD reserves only while the path predicate holds; if its slot is taken
        // (ELIG's view `bm_shld_q`, or B's claim through `ps_q`/`cb_shld`) it is deferred a cycle
        // rather than issued unreserved (§4.3).
        logic c_shld_b;
        assign c_shld_b = k ? cb_shld[gw][1] : cb_shld[gw][0];

        logic v_reservable;
        logic v_shld_res;
        logic c_shld_defer;
        // B's shared-path correction (`pm_q` through `cb_smem`): entry e is a reservable SHLD or a
        // §5.7-gated op and the winner issued a shared op. Each consumer ANDs its own class bit.
        logic c_smem_b;
        assign c_smem_b = k ? cb_smem[gw][1] : cb_smem[gw][0];

        assign v_reservable = v_sld && smem_ok_a_q && !c_smem_b;
        assign v_shld_res   = v_reservable && !bm_shld_q && !c_shld_b;
        assign c_shld_defer = v_reservable && (bm_shld_q || c_shld_b);

        assign lv_res_cls[gw]  = {v_shld_res, v_res4};
        // Whether this warp's reservation, if it wins, claims the SHLD slot.
        assign lv_blk_shld[gw] = |(lv_res_cls[gw] & P1M_SHLD);

        // The TMEMRD row-parity gate (§4.3, §7.1), read live: a TMEMRD whose row parity matches
        // the slice the drain reads at its execute cycle waits this cycle.
        logic c_par;
        assign c_par = v_tmemrd && par_conflict[v_par];

        // §5.7's RAW gate (§4.3): a TMMA/TMEMLD waits until every shared store issued here has
        // reached the banks.
        logic c_tsq;
        assign c_tsq = v_tsmem && (!tsmem_ok_a_q || c_smem_b);

        // ---- the conjunction: two views of one gate order --------------------------
        // `elig_w` is the flat AND on the select loop; `outc_w` is the same order as a priority
        // chain naming the first refusing gate (§4.3), off the loop. They agree (invariant 9).
        // `el_w[x]`: the live entry passes every ELIG-resolved gate and is not blocked, given
        // previous decision x; column gw reads hd1, the others hd0.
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
                // §4.9.1's park, behind the intra-SM barrier and ahead of every downstream gate,
                // as in the sim's scan.
                outc_w = issue_pkg::ISO_AT_GBARRIER;
            end else if (!v_valid || rdz_void_q[gw]) begin
                // A voided verdict reports BUFFER_EMPTY: the flush made that true.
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
                // The per-unit countdown, at the structural gate's position.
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

    // ==== The class-conflict pair planes (SELECT rank, for the next SELECT rank) ===============
    // For this cycle's entry e of warp gw and a candidate winner w': `pc_d`, the entry wants a
    // countdown unit w' would arm; `ps_d`, the entry is a reservable SHLD and w' would reserve
    // into its slot; `pm_d`, the entry is a reservable SHLD or a §5.7-gated op and w' would issue
    // a shared op. Registered under `run`; not reset, read only through the one-hot.
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] pc_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] pc_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] ps_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] ps_q;
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] pm_d;
    logic [NUM_WARPS-1:0][FACE_D-1:0][NUM_WARPS-1:0] pm_q;

    // `pk_d[gw][e][x]`: if the pick names outcome x this cycle, entry e is blocked next cycle by
    // that decision (the countdown collision, the SHLD deferral, the §5.7 record-B half). Column
    // PK_NONE holds the deferral alone. The deferral is not a committed per-entry bit, because a
    // winner's shared op makes the SHLD unreservable and so cancels it; only that winner's column
    // can express this. Registered as `pk_q` beside the verdict pair; SELECT folds it in `el_w`.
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
                    // Under the candidate's own class: the countdown collision is `pc_d`; the
                    // deferral is reservable with x's shared op folded in and the slot taken; the
                    // §5.7 refusal is x taking the shared path.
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

    // ---- pair planes reduced against the one-hot ---------------------------------------------
    // Reduced once, for both entries of every warp, beside `wr_sel_oh_q`, so the one-hot feeds
    // only these and the ACT rank and each SELECT cone receives two fanout-1 bits. Off the
    // decision recurrence: they reach the diagnostic chain and (`cb_smem`) the reservation class.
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

    // ==== Loose round-robin selection: the end of the SELECT rank ================================

    // Two first-set-bit encodes and a select, in warp order: the first eligible warp at or past
    // the pointer (`rr_mask_q`), else the first eligible from zero. No rotation, so the winner
    // one-hot is in warp order and NUM_WARPS need not be a power of two. `any_hi` selects between
    // the encodes (`prio_lowest_oh` is zero-in, zero-out).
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

    // The cycle decides at all. A flush cycle decides nothing: a decision on it would pop an entry
    // whose record the same edge clears, losing the instruction.
    logic pick_en;
    assign pick_en = run && !fl_flush;

    // The pick one-hot is never a shared node: each capture flop and the pop port take their own
    // copy ANDed with their own early qualifier. Timing-driven: a fanout-1 final LUT packs with
    // its flop; the attributes keep the copies from merging. No winner-field collection happens
    // here (`rec_*`, next cycle).
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_pop_k;   // -> `hd_pop`
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_wr_k;    // -> `wr_sel_oh_q`
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_ws_k;    // -> `wsel_q`
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_pp_k;    // -> `pop_prev_q`
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_arr_k;   // -> `arr_oh_q`
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_bar_k;   // -> the arrival plane
    (* keep = 1, dont_touch = "yes" *) logic [NUM_WARPS-1:0] sel_dga_k;   // -> `dg_arr_q`
    // The §4.9.1 twins of the two barrier captures, separate copies likewise.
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

    // "Anything eligible", one kept copy per capture: the validity replicas, the record's validity
    // and (inverted) the no-decision column.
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

    // The pop is a SELECT-rank pulse, so one warp can issue on consecutive cycles. Qualified by
    // `pick_en` alone: the pick is all-zero when nothing is eligible.
    assign hd_pop = sel_pop_k;

    // ==== Select-rank state updates ==============================================================

    logic [NUM_WARPS-1:0] active_d;
    logic [NUM_WARPS-1:0] arrived_d;
    logic [NUM_WARPS-1:0] deact_oh;
    assign deact_oh  = (adv && deact_valid_q) ? (WARP_BIT << deact_warp_q)
                                              : {NUM_WARPS{1'b0}};
    assign active_d  = lch_valid ? lch_warps : (active_q & ~deact_oh);
    assign arrived_d = fl_flush ? {NUM_WARPS{1'b0}}
                     : run     ? (barrier_scan | sel_bar_k)
                               : barrier_arrived_q;

    // §4.9.1 plane next state: release first, then this cycle's arrival, so an arrival on a
    // release cycle parks for the next epoch. Holds when not `run`; `gbar_rel_pend_q` keeps the
    // grant.
    logic [NUM_WARPS-1:0] gbar_arrived_d;
    assign gbar_arrived_d = fl_flush ? {NUM_WARPS{1'b0}}
                          : run     ? (gbar_scan | sel_gbr_k)
                                    : gbar_arrived_q;

    // §4.9 release equality, both polarities early. `arr_base` is `arrived_d` without the winner's
    // arrival, which is at most one bit and disjoint from it (an arriving warp cannot already be
    // parked), so popcount(arrived_d) is `arr_cnt` plus that bit.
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

    // The winner's arrival, kept per warp in `arr_oh_q` and reduced where the release reads it.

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

    // Warp residency (§6.5). The launch face loads it through `active_d`, so the same-cycle
    // release count sees the launched set. Reset is all-active; `fl_flush` leaves it alone (§4.8.1
    // step 6 is the controller's).
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            active_q <= {NUM_WARPS{1'b1}};
        end else begin
            active_q <= active_d;
        end
    end

    // §4.8.3 retirement plane: set at the ECALL's ACT rank, cleared by the launch face, untouched
    // by `fl_flush`.
    always_ff @(posedge clk) begin
        if (!rst_n || lch_valid) begin
            ecall_ret_q <= '0;
        end else begin
            ecall_ret_q <= ecall_ret_q | ecall_ret_set;
        end
    end

    // Barrier arrivals (§4.9): release first, then this cycle's arrival, so a warp arriving on a
    // release cycle parks for the next wave.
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

    // §4.9.1's SM-local all-arrived term, from the committed grid plane and residency. Counts, not
    // a subset test, for §4.9's reason. False with no resident warp: the composition supplies the
    // retired arm from `all_inactive`. Forced low the cycle after a release is taken (see the
    // `gbar_all_arrived_q` port).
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

    // Not cleared by `fl_flush`, so for one cycle after a flush it can read the pre-flush plane: a
    // flush accompanies a halt, and a halted composition grants no release.

    // Branch shadow (§4.3). The inbound clears land stalled or not, as the sim's
    // `BranchShadowTracker` commits ungated (`TimingModel`'s `branch_tracker_.commit()`);
    // `rc_hold` vetoes them and `rc_clear` clears late. The set is a select-rank write.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            shadow_q <= '0;
        end else begin
            shadow_q <= (shadow_q
                         & ~(((bs_clear | rdz_clear) & ~rc_hold) | rc_clear))
                      | sel_shd_k;
        end
    end

    // Redirect void: set regardless of the freeze (fetch and decode do not stop for a writeback
    // stall), cleared on `run`, so it retires against the one ELIG re-evaluation that replaces the
    // voided verdict.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            rdz_void_q <= '0;
        end else begin
            rdz_void_q <= (rdz_void_q & ~{NUM_WARPS{run}}) | rdz_clear;
        end
    end

    // Pop history: the pop pulse, registered under `run`; the flush clears it. A frozen cycle
    // leaves pair and history describing the same face.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            pop_prev_q <= '0;
        end else if (run) begin
            pop_prev_q <= sel_pp_k;
        end
    end

    // Per-warp TMEM base (§2.5): applied in program order where the scheduler consumes TMEMBASE,
    // so it needs no scoreboard bit. Written off the captured face (`tb_wr_en`, `tb_imm`). Cleared
    // on reset and every launch (§6.6); the launch is legal only from machine idle (§6.2) and
    // takes priority.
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

    // Round-robin pointer: +1 every run cycle, idle and issue-consumed cycles included (§4.3).
    // `rr_mask_q` (warps at or past the pointer) is committed beside it from the same next value;
    // pointer zero is mask all-ones.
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

    // Per-warp diagnostics in two ranks. The scan outcome and per-warp arrivals register in the
    // pick cycle; the next cycle overrides the selected warp's outcome with ISSUED, or AT_BARRIER
    // / AT_GBARRIER for an arrival (the sim's label). Arrivals are captured because the release
    // can clear the plane at the arrival's edge. `wsel_q`'s warp columns mark the selected warp.
    // Both ranks advance under `run`; a flush clears both.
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
                    // The two arrival bits are disjoint: one instruction wins the slot.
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

    // The captured face moves with the SELECT rank (the same `run` gate), so ACT reads the face of
    // its own decision's cycle; refreshing it on an inhibited cycle would slide it under a waiting
    // record.
    // no-reset: read only under a valid winner record, which is reset.
    always_ff @(posedge clk) begin
        if (run) begin
            hd_ent_r <= hd0_entry_q;
            mask_r   <= mask_q;
        end
    end

    // Record validity: anything eligible on a pick cycle, each flop off its own kept copy.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            wr_valid_q   <= 1'b0;
            wr_valid_x_q <= '0;
        end else if (run) begin
            wr_valid_q   <= any_wv_k;
            wr_valid_x_q <= any_x_k;
        end
    end

    // no-reset: ACT consumers read it under `wr_valid_q` (reset); the SELECT reductions
    // need `ev_valid_q` or `smem_ok_a_q`, both reset and set only on a pick cycle, which
    // also writes this register.
    always_ff @(posedge clk) begin
        // Written every pick cycle, all-zero when nothing was eligible; the SELECT reductions rely
        // on that zero.
        if (pick_en) begin
            wr_sel_oh_q <= sel_wr_k;
        end
    end

    // The decision as a column selector (see the declaration). Reset and flush land on the
    // no-decision column; same enable as the one-hot.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            wsel_q <= {1'b1, {NUM_WARPS{1'b0}}};
        end else if (pick_en) begin
            wsel_q <= {none_ws_k, sel_ws_k};
        end
    end

    // Live-verdict planes, registered under `run` beside the one-hot, so `rec_*` pairs a one-hot
    // with its own pick cycle's planes.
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

    // ==== The ACT rank ===========================================================================

    // The ACT rank fires once per record, on the first run cycle after the decision; a freeze
    // holds the record. A flush cycle acts on nothing, so a decision in the §4.8.1 boundary window
    // never acts, through the combinational faces and the in-flight counts included.
    logic act_dispatch;
    assign act          = run && wr_valid_q && !fl_flush;
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_act_w
        assign act_w[gw] = run && wr_valid_x_q[gw] && !fl_flush;
    end
    endgenerate
    assign act_dispatch = act && rec_dispatch;

    // The winner's entry out of the captured face: one NUM_WARPS:1 select by the registered
    // one-hot, landing in the bundle register.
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

    // The winner's warp id, encoded from the record's one-hot.
    always_comb begin
        a_warp = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (wr_sel_oh_q[w]) a_warp = WARP_W'(w);
        end
    end

    // Class flags the ELIG rank consumed are not read here. Sunk explicitly.
    logic unused_ae_sink;
    assign unused_ae_sink = ^{ae.predicted_taken, ae.is_barrier,
                              ae.is_gbarrier, ae.is_twait,
                              ae.is_cpwait, ae.is_tmembase, ae.is_ebreak,
                              ae.is_invalid, ae.is_ecall, ae.shadow_setting,
                              ae.is_tensor_writer, ae.is_cpasync,
                              ae.is_tmemrd, ae.is_load,
                              ae.is_store, ae.is_shared};

    // ---- the §2.6 arm face (port group) ---------------------------------------------------
    assign ar_valid  = act;
    assign ar_warp   = a_warp;
    assign ar_setrpc = ae.is_setrpc;
    assign ar_hold   = (ae.unit == dispatch_pkg::UNIT_ALU)
                    && (ae.op[9:8] == dispatch_pkg::ALU_CLS_BRANCH);
    assign ar_pc     = ae.pc;
    assign ar_imm    = ae.imm;

    // The issue payload, packed in `dispatch_bundle_t`'s field order (MSB first); packing keeps
    // the enum-typed `unit` field free of a cast.
    logic [BUNDLE_W-1:0] bundle_d;
    assign bundle_d = {a_warp, ae.pc, ae.unit, ae.op, ae.has_rd,
                       ae.rd, ae.rs1, ae.rs2, ae.imm, ae_mask};

    // The §2.2/§7.1 effective row of a TMEM row reference. The base cannot change under it: one op
    // issues per cycle, so every earlier TMEMBASE has landed.
    logic [11:0] act_tmrow;
    logic [11:0] act_base;
    always_comb begin
        act_base = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (wr_sel_oh_q[w]) act_base = tmem_base_q[w];
        end
    end
    assign act_tmrow = act_base + ae.imm[11:0];

    // ---- scoreboard faces (§8) ---------------------------------------------------------------
    // Presented in the ACT cycle, latched at its edge. Per warp, never encoded:
    // `act_w[w] && wr_sel_oh_q[w] && lvr_x_q[w]` equals `act && rec_x` on the winner's bit (the
    // replicas share `wr_valid_q`'s D input) and is zero elsewhere.
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_sb_face
        assign sb_set_oh[gw]    = act_w[gw] && wr_sel_oh_q[gw]
                               && lvr_set_arm_q[gw];
        assign sb_set_reg_w[gw] = lvr_rd_q[gw];
        assign tinc_oh[gw]      = act_w[gw] && wr_sel_oh_q[gw]
                               && lvr_inc_q[gw][PC_TEN];
        assign cinc_oh[gw]      = act_w[gw] && wr_sel_oh_q[gw]
                               && lvr_inc_q[gw][PC_CPY];
        // Global ops only, and not mask-suppressed: the op occupies a coalescer entry that
        // entry-retire releases (§4.3, §8).
        assign linc_oh[gw]      = act_w[gw] && wr_sel_oh_q[gw]
                               && lvr_linc_q[gw];
    end
    endgenerate

    // The previous cycle's set: per warp for the RAW/WAW compare, and collected once for
    // `instr_buffer`'s maintenance port.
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

    // ---- per-unit spacing countdowns (§4.3) ----------------------------------------------
    // Decrement or arm, arming with the spacing minus two. ALU has none: fully pipelined, bounded
    // only by the bitmap.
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
            // DIVIDE's countdown is the issue-to-accept travel window, not an occupancy; after it
            // the gate hands off to `dv_busy_q`.
            busy_div_q <= (act && rec_arm[UC_DIV]) ? CD_DIV_ARM
                        : (busy_div_q != '0) ? (busy_div_q - CD_DIV_ONE) : '0;
        end
    end

    // ---- in-flight accounting -------------------------------------------------------------
    // Up on issue (rides `act`, so frozen with the stage), down whenever the producer takes one,
    // frozen or not; the decrement guard is a floor. Not cleared by `fl_flush`: no producer total
    // has a flush port, so clearing this side alone would corrupt the difference permanently.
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

    // The producers' totals one cycle back, so a change is a take. Ungated like the decrement.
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

    // ---- logical (non-frozen) cycle counter -----------------------------------------------
    // The clock for reserved-SHLD deadlines (§4.7); it advances through a panic inhibit, the sim's
    // order.
    always_ff @(posedge clk) begin
        if (!rst_n || fl_flush) begin
            logical_cycle_q <= '0;
        end else if (adv) begin
            logical_cycle_q <= logical_cycle_q + LC_ONE;
        end
    end

    // ---- pipelined-reservation predictor --------------------------------------------------
    // Valid only while every op in the shared path is a reserved load on schedule; an unreserved
    // shared op invalidates it until the next reservation re-arms it. It decides whether a
    // reservation is attempted, never correctness.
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

    // ==== The issue face, its sidebands, the fault face ==========================================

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

    // no-reset: consumed only with a TMEM-referencing bundle. Enabled with the bundle rather
    // than a writer-only qualifier, because TMEMRD (an ALU op) resolves the same base (§2.5).
    always_ff @(posedge clk) begin
        if (act_dispatch) begin
            tmrow_q <= act_tmrow;
        end
    end

    // The CPSHAPE marker, on the issue face's own timing (§2.7.1).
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

    // no-reset: consumed only when `swb_valid_q` (reset) is set.
    always_ff @(posedge clk) begin
        if (if_shld_res) begin
            swb_deadline_q <= logical_cycle_q + SHLD_WB_STAMP;
        end
    end

    // §4.8.1 step-1 fault registration minus §4.8.3's carve-out: `rec_ecall_ret` suppresses only
    // the cause-0x2 arm, for an INVALID behind its own warp's terminating ECALL. The entry is
    // still issue-consumed; EBREAK, and an INVALID on a warp that has not ECALLed, still register.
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
            // §4.8.3: 0x2 = illegal instruction. EBREAK's cause is `r31` lane 0, which this stage
            // cannot read.
            pf_cause_q <= rec_fault_inv ? 4'h2 : 4'h0;
        end
    end

endmodule
