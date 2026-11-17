// opcol_wb_cluster -- the issue-to-writeback spine, opcol + gprf_file + wb_arbiter, wires only;
// a test composition: no design module instantiates it (issue_cluster composes the same three
// units in the SM); tb_opcol_wb_cluster and the shelved Quartus probe
// rtl/synth/probes/opcol_wb_cluster drive it.
//
// Spec: §4.4, §4.7, §7. No sim counterpart.
//
// Ports: every client face and the issue face are exported. The dispatch face is the pair of
// opcol's registered sideband (dp_valid_q, dp_bundle_q) and gprf_file's read-data registers
// (dp_op_a_q, dp_op_b_q), valid the same cycle. The fixed-unit fx_* faces are the units'
// selected faces (§4.7 skid rank at the fixed faces). Port classifications are the owning unit's.
//
// Invariants:
//   1. opcol is the only freeze-domain member here and takes wb_stall_q[0].
module opcol_wb_cluster #(
    // Stall-flop replicas (§4.7); identical behaviour for any value >= 1.
    parameter int unsigned STALL_REPL = 1
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // ---- issue face in (REGISTERED forward; §4.3)
    input  logic                                   is_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         is_bundle_q,

    // ---- dispatch face out (REGISTERED forward; §4.4/§4.5)
    output logic                                   dp_valid_q,
    output dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_a_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_b_q,

    // ---- warp-deactivation face out (REGISTERED forward; §6.5)
    output logic                                   deact_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        deact_warp_q,

    // ---- writeback client faces in (§4.7)
    input  logic                                   wbr_valid_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        wbr_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        wbr_dest_q,
    input  logic [dispatch_pkg::LANES-1:0]         wbr_mask_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     wbr_data_q,
    input  logic                                   swb_valid_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        swb_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        swb_dest_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     swb_data_q,
    // Fixed units' selected faces (COMBINATIONAL forward), packed client-major.
    input  logic [dispatch_pkg::NUM_FIXED-1:0]     fx_valid,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::WARP_W-1:0]    fx_warp,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::DEST_W-1:0]    fx_dest,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::LANES-1:0]     fx_mask,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::OPERAND_W-1:0] fx_data,
    input  logic                                   dv_valid_q,
    input  logic                                   dv_due_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        dv_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        dv_dest_q,
    input  logic [dispatch_pkg::LANES-1:0]         dv_mask_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dv_data_q,

    // ---- committed writeback and stall history out (REGISTERED)
    output logic                                   cmt_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        cmt_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        cmt_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         cmt_mask_q,
    // The previous edge was frozen.
    output logic                                   was_frozen_q,

    // ---- freeze replica bank out (REGISTERED backward; §4.7); replica 0 feeds opcol
    output logic [STALL_REPL-1:0]                  wb_stall_q,

    // ---- client grants out (COMBINATIONAL backward; §4.7)
    output logic                                   wbr_accept,
    output logic                                   swb_take,
    output logic [dispatch_pkg::NUM_FIXED-1:0]     fx_take,
    output logic                                   dv_take
);

    // opcol → gprf read drive.
    logic                              gr_en_a;
    logic [dispatch_pkg::WARP_W-1:0]   gr_warp_a;
    logic [dispatch_pkg::DEST_W-1:0]   gr_reg_a;
    logic                              gr_en_b;
    logic [dispatch_pkg::WARP_W-1:0]   gr_warp_b;
    logic [dispatch_pkg::DEST_W-1:0]   gr_reg_b;

    // arbiter → gprf write drive.
    logic                              gw_en;
    logic [dispatch_pkg::WARP_W-1:0]   gw_warp;
    logic [dispatch_pkg::DEST_W-1:0]   gw_reg;
    logic [dispatch_pkg::LANES-1:0]    gw_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] gw_data;

    opcol u_opcol (
        .clk         (clk),
        .rst_n       (rst_n),
        .is_valid_q  (is_valid_q),
        .is_bundle_q (is_bundle_q),
        .gr_en_a     (gr_en_a),
        .gr_warp_a   (gr_warp_a),
        .gr_reg_a    (gr_reg_a),
        .gr_en_b     (gr_en_b),
        .gr_warp_b   (gr_warp_b),
        .gr_reg_b    (gr_reg_b),
        .dp_valid_q    (dp_valid_q),
        .dp_bundle_q   (dp_bundle_q),
        .deact_valid_q (deact_valid_q),
        .deact_warp_q  (deact_warp_q),
        .wb_stall_q    (wb_stall_q[0])
    );

    gprf_file #(
        .NUM_WARPS (dispatch_pkg::NUM_WARPS),
        .LANES     (dispatch_pkg::LANES),
        .WORD_W    (dispatch_pkg::WORD_W)
    ) u_gprf (
        .clk         (clk),
        .rd_en_a     (gr_en_a),
        .rd_warp_a   (gr_warp_a),
        .rd_reg_a    (gr_reg_a),
        .rd_data_a_q (dp_op_a_q),
        .rd_en_b     (gr_en_b),
        .rd_warp_b   (gr_warp_b),
        .rd_reg_b    (gr_reg_b),
        .rd_data_b_q (dp_op_b_q),
        .wr_en       (gw_en),
        .wr_warp     (gw_warp),
        .wr_reg      (gw_reg),
        .wr_mask     (gw_mask),
        .wr_data     (gw_data)
    );

    wb_arbiter #(
        .STALL_REPL (STALL_REPL)
    ) u_wb_arbiter (
        .clk           (clk),
        .rst_n         (rst_n),
        .wbr_valid_q   (wbr_valid_q),
        .wbr_warp_q    (wbr_warp_q),
        .wbr_dest_q    (wbr_dest_q),
        .wbr_mask_q    (wbr_mask_q),
        .wbr_data_q    (wbr_data_q),
        .swb_valid_q   (swb_valid_q),
        .swb_warp_q    (swb_warp_q),
        .swb_dest_q    (swb_dest_q),
        .swb_data_q    (swb_data_q),
        .fx_valid      (fx_valid),
        .fx_warp       (fx_warp),
        .fx_dest       (fx_dest),
        .fx_mask       (fx_mask),
        .fx_data       (fx_data),
        .dv_valid_q    (dv_valid_q),
        .dv_due_q      (dv_due_q),
        .dv_warp_q     (dv_warp_q),
        .dv_dest_q     (dv_dest_q),
        .dv_mask_q     (dv_mask_q),
        .dv_data_q     (dv_data_q),
        .gw_en         (gw_en),
        .gw_warp       (gw_warp),
        .gw_reg        (gw_reg),
        .gw_mask       (gw_mask),
        .gw_data       (gw_data),
        .cmt_valid_q   (cmt_valid_q),
        .cmt_warp_q    (cmt_warp_q),
        .cmt_dest_q    (cmt_dest_q),
        .cmt_mask_q    (cmt_mask_q),
        .was_frozen_q  (was_frozen_q),
        .wb_stall_q    (wb_stall_q),
        .wbr_accept    (wbr_accept),
        .swb_take      (swb_take),
        .fx_take       (fx_take),
        .dv_take       (dv_take)
    );

endmodule
