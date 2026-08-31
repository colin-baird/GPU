// ws_sb_pair — TESTBENCH-ONLY wiring node for the P43 issue pair: one
// `warp_scheduler` and one `scoreboard`, connected exactly as the composed
// machine connects them, with every remaining face brought out to the TB.
//
// NOT SYNTHESIZABLE COLLATERAL and not part of any `.f` design list: it lives
// under rtl/tb/ because Verilator needs a single top and the pair has two
// modules. The synthesizable node that carries this wiring for real is
// `rtl/core/issue_cluster.sv`, which composes the pair with the spine.
//
// The four faces between the two units are the whole of their contract
// (spec §8, §4.3): the scheduler's set/increment faces forward — each one per
// warp and one-hot-or-zero — and the scoreboard's committed planes back. The
// (enable, warp, register) view the checks read is derived in the observation
// shim below, so the encode is the testbench's and neither unit's.
//
// Everything else — the arbiter's `cmt_*`
// clear, the three completion families, the head face, the occupancy pins,
// the panic pins — is TB-driven, which is what lets one scenario drive an
// increment and a completion on the same cycle.
module ws_sb_pair #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned GATHER_ENTRIES = 4,
    parameter int unsigned LDST_FIFO_ENTRIES = 4,
    parameter int unsigned SMEM_FIFO_DEPTH   = 4,
    parameter int unsigned TENSOR_FIFO_DEPTH = 128,
    parameter int unsigned COPY_FIFO_DEPTH   = 16,
    parameter int unsigned LC_W = 16
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // ---- scheduler upstream faces (TB-driven) -----------------------------
    input  logic [NUM_WARPS-1:0]                   hd0_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    input  logic [NUM_WARPS-1:0]                   hd1_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,
    // The §8 pending bits riding beside each head entry. Their producer is
    // `instr_buffer`, which is not composed here, so the TB stands in for it:
    // it mirrors the scoreboard and presents exactly the contract value —
    // `pending(N-1) & ~clr(N-1)` at each entry's three register fields.
    input  logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0] hd0_pend_q,
    input  logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0] hd1_pend_q,
    input  logic [NUM_WARPS-1:0][dispatch_pkg::LANES-1:0] mask_q,
    output logic [NUM_WARPS-1:0]                   hd_pop,
    input  logic                                   deact_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           deact_warp_q,
    input  logic [NUM_WARPS-1:0]                   bs_clear,
    input  logic [NUM_WARPS-1:0]                   rdz_clear,
    // reconv_stack's §2.6 shadow-clear veto, and the arm face it consumes.
    input  logic [NUM_WARPS-1:0]                   rc_hold,
    input  logic [NUM_WARPS-1:0]                   rc_clear,
    output logic                                   ar_valid,
    output logic [issue_pkg::WARP_W-1:0]           ar_warp,
    output logic                                   ar_setrpc,
    output logic                                   ar_hold,
    output logic [31:0]                            ar_pc,
    output logic [31:0]                            ar_imm,
    input  logic                                   lch_valid,
    input  logic [NUM_WARPS-1:0]                   lch_warps,
    // §4.9.1's grid-barrier faces, exported as this node's own so the TB can
    // drive the release and read the SM-local all-arrived predicate.
    output logic                                   gbar_all_arrived_q,
    input  logic                                   gbar_release,
    input  logic                                   panic_issue_inhibit,
    input  logic                                   fl_flush,

    // ---- occupancy / verdict pins (TB-driven) -----------------------------
    input  logic                                   dv_busy_q,
    input  logic [$clog2(TENSOR_FIFO_DEPTH+1)-1:0] ten_size_q,
    input  logic [$clog2(TENSOR_FIFO_DEPTH+1):0]   ten_pushes_q,
    input  logic [$clog2(COPY_FIFO_DEPTH+1)-1:0]   cp_size_q,
    input  logic [$clog2(COPY_FIFO_DEPTH+1):0]     cp_pushes_q,
    input  logic                                   cp_full_q,
    input  logic [$clog2(LDST_FIFO_ENTRIES+1)-1:0] st_fifo_count_q,
    input  logic [$clog2(LDST_FIFO_ENTRIES+1):0]   st_fifo_pushes_q,
    input  logic [$clog2(SMEM_FIFO_DEPTH+1)-1:0]   sm_fifo_size_q,
    input  logic [$clog2(SMEM_FIFO_DEPTH+1):0]     sm_completions_q,
    input  logic                                   sm_store_path_quiescent_q,
    input  logic [1:0]                             par_conflict,
    input  logic                                   wb_stall_q,

    // ---- scoreboard TB-driven faces ---------------------------------------
    input  logic                                   cmt_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           cmt_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        cmt_dest_q,
    input  logic                                   tcomp_valid,
    input  logic [issue_pkg::WARP_W-1:0]           tcomp_warp,
    input  logic                                   ccomp_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           ccomp_warp_q,
    input  logic                                   gdec_valid,
    input  logic [issue_pkg::WARP_W-1:0]           gdec_warp,
    input  logic                                   gxd_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           gxd_warp_q,
    input  logic                                   eret_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           eret_warp_q,

    // ---- scheduler observables --------------------------------------------
    output logic                                   is_valid_q,
    output dispatch_pkg::dispatch_bundle_t         is_bundle_q,
    output logic [11:0]                            tmrow_q,
    output logic                                   cps_valid_q,
    output logic                                   swb_valid_q,
    output logic [LC_W-1:0]                        swb_deadline_q,
    output logic [LC_W-1:0]                        logical_cycle_q,
    output logic                                   pf_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           pf_warp_q,
    output logic [3:0]                             pf_cause_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] diag_q,

    // ---- pair-internal faces, also observed --------------------------------
    output logic                                   sb_set_en,
    output logic [issue_pkg::WARP_W-1:0]           sb_set_warp,
    output logic [dispatch_pkg::DEST_W-1:0]        sb_set_reg,
    // The same face one cycle later — `instr_buffer`'s input in the machine,
    // brought out here so the TB can see exactly what the buffer would.
    output logic                                   set_prev_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           set_prev_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        set_prev_reg_q,
    output logic                                   tinc_en,
    output logic                                   cinc_en,
    output logic                                   linc_en,
    output logic [issue_pkg::WARP_W-1:0]           linc_warp,

    // ---- scoreboard committed planes ---------------------------------------
    output logic [NUM_WARPS-1:0][dispatch_pkg::NUM_REGS-1:0] pending_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_tensor_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_copy_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_lsu_q
);

    // The pair's internal §8 write faces, per warp and one-hot-or-zero.
    logic [NUM_WARPS-1:0]                          sb_set_oh;
    logic [NUM_WARPS-1:0][dispatch_pkg::DEST_W-1:0] sb_set_reg_w;
    logic [NUM_WARPS-1:0]                          tinc_oh;
    logic [NUM_WARPS-1:0]                          cinc_oh;
    logic [NUM_WARPS-1:0]                          linc_oh;

    // ---- observation shim (TB only) ----------------------------------------
    // The testbench watches the write faces in (enable, warp, register) form.
    // The units exchange them per warp, so the encode lives here, in the
    // wrapper, rather than in either unit's logic.
    always_comb begin
        sb_set_en   = 1'b0;
        sb_set_warp = '0;
        sb_set_reg  = '0;
        tinc_en     = 1'b0;
        cinc_en     = 1'b0;
        linc_en     = 1'b0;
        linc_warp   = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (sb_set_oh[w]) begin
                sb_set_en   = 1'b1;
                sb_set_warp = issue_pkg::WARP_W'(w);
                sb_set_reg  = sb_set_reg_w[w];
            end
            if (tinc_oh[w]) tinc_en = 1'b1;
            if (cinc_oh[w]) cinc_en = 1'b1;
            if (linc_oh[w]) begin
                linc_en   = 1'b1;
                linc_warp = issue_pkg::WARP_W'(w);
            end
        end
    end

    warp_scheduler #(
        .NUM_WARPS         (NUM_WARPS),
        .GATHER_ENTRIES    (GATHER_ENTRIES),
        .LDST_FIFO_ENTRIES (LDST_FIFO_ENTRIES),
        .SMEM_FIFO_DEPTH   (SMEM_FIFO_DEPTH),
        .TENSOR_FIFO_DEPTH (TENSOR_FIFO_DEPTH),
        .COPY_FIFO_DEPTH   (COPY_FIFO_DEPTH),
        .LC_W              (LC_W)
    ) u_sched (
        .clk                       (clk),
        .rst_n                     (rst_n),
        .hd0_valid_q               (hd0_valid_q),
        .hd0_entry_q               (hd0_entry_q),
        .hd1_valid_q               (hd1_valid_q),
        .hd1_entry_q               (hd1_entry_q),
        .hd0_pend_q                (hd0_pend_q),
        .hd1_pend_q                (hd1_pend_q),
        .mask_q                    (mask_q),
        .hd_pop                    (hd_pop),
        .deact_valid_q             (deact_valid_q),
        .deact_warp_q              (deact_warp_q),
        .bs_clear                  (bs_clear),
        .rdz_clear                 (rdz_clear),
        .rc_hold                   (rc_hold),
        .rc_clear                  (rc_clear),
        .ar_valid                  (ar_valid),
        .ar_warp                   (ar_warp),
        .ar_setrpc                 (ar_setrpc),
        .ar_hold                   (ar_hold),
        .ar_pc                     (ar_pc),
        .ar_imm                    (ar_imm),
        .lch_valid                 (lch_valid),
        .lch_warps                 (lch_warps),
        .gbar_all_arrived_q        (gbar_all_arrived_q),
        .gbar_release              (gbar_release),
        .panic_issue_inhibit       (panic_issue_inhibit),
        .fl_flush                  (fl_flush),
        .dv_busy_q                 (dv_busy_q),
        .ten_size_q                (ten_size_q),
        .ten_pushes_q              (ten_pushes_q),
        .cp_size_q                 (cp_size_q),
        .cp_pushes_q               (cp_pushes_q),
        .cp_full_q                 (cp_full_q),
        .st_fifo_count_q           (st_fifo_count_q),
        .st_fifo_pushes_q          (st_fifo_pushes_q),
        .sm_fifo_size_q            (sm_fifo_size_q),
        .sm_completions_q          (sm_completions_q),
        .sm_store_path_quiescent_q (sm_store_path_quiescent_q),
        .par_conflict              (par_conflict),
        .outstanding_tensor_q      (outstanding_tensor_q),
        .outstanding_copy_q        (outstanding_copy_q),
        .outstanding_lsu_q         (outstanding_lsu_q),
        .sb_set_oh                 (sb_set_oh),
        .sb_set_reg_w              (sb_set_reg_w),
        .tinc_oh                   (tinc_oh),
        .cinc_oh                   (cinc_oh),
        .linc_oh                   (linc_oh),
        .set_prev_valid_q          (set_prev_valid_q),
        .set_prev_warp_q           (set_prev_warp_q),
        .set_prev_reg_q            (set_prev_reg_q),
        .is_valid_q                (is_valid_q),
        .is_bundle_q               (is_bundle_q),
        .tmrow_q                   (tmrow_q),
        .cps_valid_q               (cps_valid_q),
        .swb_valid_q               (swb_valid_q),
        .swb_deadline_q            (swb_deadline_q),
        .logical_cycle_q           (logical_cycle_q),
        .pf_valid_q                (pf_valid_q),
        .pf_warp_q                 (pf_warp_q),
        .pf_cause_q                (pf_cause_q),
        .diag_q                    (diag_q),
        .wb_stall_q                (wb_stall_q)
    );

    scoreboard #(
        .NUM_WARPS (NUM_WARPS)
    ) u_sb (
        .clk                  (clk),
        .rst_n                (rst_n),
        .sb_set_oh            (sb_set_oh),
        .sb_set_reg_w         (sb_set_reg_w),
        .cmt_valid_q          (cmt_valid_q),
        .cmt_warp_q           (cmt_warp_q),
        .cmt_dest_q           (cmt_dest_q),
        .tinc_oh              (tinc_oh),
        .tcomp_valid          (tcomp_valid),
        .tcomp_warp           (tcomp_warp),
        .cinc_oh              (cinc_oh),
        .ccomp_valid_q        (ccomp_valid_q),
        .ccomp_warp_q         (ccomp_warp_q),
        .linc_oh              (linc_oh),
        .gdec_valid           (gdec_valid),
        .gdec_warp            (gdec_warp),
        .gxd_valid_q          (gxd_valid_q),
        .gxd_warp_q           (gxd_warp_q),
        .eret_valid_q         (eret_valid_q),
        .eret_warp_q          (eret_warp_q),
        .pending_q            (pending_q),
        .outstanding_tensor_q (outstanding_tensor_q),
        .outstanding_copy_q   (outstanding_copy_q),
        .outstanding_lsu_q    (outstanding_lsu_q)
    );

endmodule
