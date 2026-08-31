// sm_top_synth — the WHOLE-SM fit probe's synthesis top (P48): `sm_top` with
// its observability-only outputs left unconnected, so the fitter sees the
// functional boundary alone.
//
// WHY THIS WRAPPER EXISTS. Every `sm_top` output that has no consumer in the
// design (its "Observability out" group: the 2 x 1,024-b dispatch operand
// face, the dispatch bundle, the arbiter/redirect/head observables) is a
// virtual pin in the probe, and Quartus implements each virtual pin as a real
// logic cell placed beside its driver — 3,881 such cells, ~1,940 ALMs, all in
// the GPRF write-port neighbourhood the router quits on. They are trace
// collateral for the Verilated harness, not hardware. This top keeps the
// launch/load/Avalon/status/panic faces (the control plane's real boundary)
// and drops the rest; `sm_top` itself and every cycle are untouched.
//
// Probe-only: never a member of any .f list under rtl/, never simulated.
module sm_top_synth (
    input  logic                                   clk,
    input  logic                                   rst_n,

    input  logic                                   lch_valid,
    input  logic [31:0]                            lch_pc,
    input  logic [issue_pkg::NUM_WARPS-1:0]        lch_warps,

    input  logic                                   im_we,
    input  logic [10:0]                            im_waddr,
    input  logic [31:0]                            im_wdata,

    input  logic                                   pl_we,
    input  logic [dispatch_pkg::WARP_W-1:0]        pl_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]        pl_reg,
    input  logic [dispatch_pkg::WORD_W-1:0]        pl_data,

    input  logic                                   tl_wen,
    input  logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr,
    input  logic [dispatch_pkg::WORD_W-1:0]        tl_data,

    input  logic                                   zero_start,
    input  logic                                   panic_issue_inhibit,
    input  logic                                   fl_flush,

    // §4.9.1's two grid-barrier faces. They are CONTROL-PLANE boundary, not
    // observability: the ready is what the sync node reduces and the release
    // is what clears the arrival plane and the L1 valid vector, so both stay
    // real pins here — trimming either would delete the plane behind it.
    output logic                                   gbar_ready_q,
    output logic                                   gbar_drained_q,
    input  logic                                   gbar_release,

    output logic                                   avl_read,
    output logic                                   avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]             avl_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0]       avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]         avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]           avl_byteenable,
    input  logic                                   avl_waitrequest,
    input  logic                                   avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]         avl_readdata,

    output logic [issue_pkg::NUM_WARPS-1:0]        active_q,
    output logic                                   all_inactive,
    output logic                                   lsu_idle,
    output logic                                   mem_transport_idle,
    output logic                                   lsu_busy_q,
    output logic                                   smem_store_quiescent_q,
    output logic                                   copy_busy_q,
    output logic                                   tensor_empty,
    output logic                                   tmem_zero_busy_q,
    output logic                                   any_outstanding_tensor,
    output logic                                   any_outstanding_copy,
    output logic                                   any_outstanding_lsu,
    output logic [issue_pkg::NUM_WARPS-1:0][dispatch_pkg::NUM_REGS-1:0]     pending_q,
    output logic [issue_pkg::NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0]   outstanding_tensor_q,
    output logic [issue_pkg::NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0]   outstanding_copy_q,
    output logic [issue_pkg::NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0]   outstanding_lsu_q,

    output logic                                   pf_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           pf_warp_q,
    output logic [3:0]                             pf_cause_q,
    output logic                                   pn_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        pn_warp,
    output logic [31:0]                            pn_pc,
    output logic [3:0]                             pn_cause
);

    /* verilator lint_off PINCONNECTEMPTY */
    sm_top #(
        .IMEM_WORDS (2048)
    ) u_sm (
        .clk                       (clk),
        .rst_n                     (rst_n),
        .lch_valid                 (lch_valid),
        .lch_pc                    (lch_pc),
        .lch_warps                 (lch_warps),
        .sm_id                     (8'd0),
        .num_sms                   (8'd1),
        .im_we                     (im_we),
        .im_waddr                  (im_waddr),
        .im_wdata                  (im_wdata),
        .pl_we                     (pl_we),
        .pl_warp                   (pl_warp),
        .pl_reg                    (pl_reg),
        .pl_data                   (pl_data),
        .tl_wen                    (tl_wen),
        .tl_addr                   (tl_addr),
        .tl_data                   (tl_data),
        .zero_start                (zero_start),
        .panic_issue_inhibit       (panic_issue_inhibit),
        .fl_flush                  (fl_flush),
        .avl_read                  (avl_read),
        .avl_write                 (avl_write),
        .avl_address               (avl_address),
        .avl_burstcount            (avl_burstcount),
        .avl_writedata             (avl_writedata),
        .avl_byteenable            (avl_byteenable),
        .avl_waitrequest           (avl_waitrequest),
        .avl_readdatavalid         (avl_readdatavalid),
        .avl_readdata              (avl_readdata),
        .active_q                  (active_q),
        .all_inactive              (all_inactive),
        .lsu_idle                  (lsu_idle),
        .mem_transport_idle        (mem_transport_idle),
        .lsu_busy_q                (lsu_busy_q),
        .smem_store_quiescent_q    (smem_store_quiescent_q),
        .copy_busy_q               (copy_busy_q),
        .tensor_empty              (tensor_empty),
        .tmem_zero_busy_q          (tmem_zero_busy_q),
        .any_outstanding_tensor    (any_outstanding_tensor),
        .any_outstanding_copy      (any_outstanding_copy),
        .any_outstanding_lsu       (any_outstanding_lsu),
        .gbar_ready_q              (gbar_ready_q),
        .gbar_drained_q            (gbar_drained_q),
        .gbar_release              (gbar_release),
        .pending_q                 (pending_q),
        .outstanding_tensor_q      (outstanding_tensor_q),
        .outstanding_copy_q        (outstanding_copy_q),
        .outstanding_lsu_q         (outstanding_lsu_q),
        .pf_valid_q                (pf_valid_q),
        .pf_warp_q                 (pf_warp_q),
        .pf_cause_q                (pf_cause_q),
        .pn_valid                  (pn_valid),
        .pn_warp                   (pn_warp),
        .pn_pc                     (pn_pc),
        .pn_cause                  (pn_cause),
        // Observability out — no consumer in the design, none here either.
        .dp_valid_q                (),
        .dp_bundle_q               (),
        .dp_op_a_q                 (),
        .dp_op_b_q                 (),
        .hd0_valid_q               (),
        .hd1_valid_q               (),
        .hd_pop                    (),
        .ib_full_q                 (),
        .diag_q                    (),
        .mask_q                    (),
        .rdr_valid                 (),
        .rdr_warp                  (),
        .rdr_target                (),
        .rdr_alu_valid             (),
        .rdr_walk_valid            (),
        .fx_valid                  (),
        .fx_take                   (),
        .dv_valid_q                (),
        .dv_due_q                  (),
        .dv_take                   (),
        .dv_busy_q                 (),
        .gwb_valid_q               (),
        .gwb_accept                (),
        .swb_valid_q               (),
        .swb_take                  (),
        .cmt_valid_q               (),
        .cmt_warp_q                (),
        .cmt_dest_q                (),
        .cmt_mask_q                (),
        .wb_stall_q                (),
        .obs_tmemrd_stall          (),
        .obs_tmemrd_data_valid_q   (),
        .obs_strm_req              ()
    );
    /* verilator lint_on PINCONNECTEMPTY */

endmodule
