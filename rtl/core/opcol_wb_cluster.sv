// opcol_wb_cluster — the composed issue→writeback spine (spec §4.4/§4.7/§7):
// opcol + gprf_file + wb_arbiter, wires only. The GPRF is the shared
// resource — opcol owns its two read faces, the arbiter's winner mux owns
// its write face — and the cluster's dispatch face is the PAIR of opcol's
// registered sideband and gprf_file's read-data registers, valid the same
// cycle (opcol header).
//
// Spine-only composition by campaign decision D2: every client face and the
// issue face are exported to the TB; the two pin-for-pin real producers
// (lsu_gather_file's wbr_*, smem_unit's wb_*) compose at integration as
// wiring. The freeze bank is exported too — at bring-up the TB is the
// scheduler and the units, and they self-gate on it exactly as the sim's do
// (§4.7).
//
// THE FREEZE IS REGISTERED (§4.7). The arbiter emits `wb_stall_q`, a bank of
// identical one-rank replicas of the stall equation, and every domain member
// holds its state at the edge ending the cycle it reads one of them high.
// The only member here is `opcol`, which takes replica 0 — the same index
// the arbiter's own selected-face mux and this node's export use. The three
// fixed units' SKID ranks (`fxs_*`) are TB-driven at this boundary beside
// their result ranks, packed identically; the arbiter selects between the
// two by the registered stall.
module opcol_wb_cluster #(
    // Stall-flop replicas (§4.7). One per freeze-domain consumer; this
    // spine has exactly one (`opcol`). Behaviourally identical for any
    // value — the replicas always carry the same bit.
    parameter int unsigned STALL_REPL = 1
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // ---- issue face in (REGISTERED forward; PROVISIONAL — §4.3) -----------
    input  logic                                   is_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         is_bundle_q,

    // ---- dispatch face out (REGISTERED forward; §4.4/§4.5) ----------------
    output logic                                   dp_valid_q,
    output dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_a_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_b_q,

    // ---- warp-deactivation face out (REGISTERED forward; §6.5) ------------
    // opcol's ECALL retirement pulse, exported for the TB; its real consumer
    // is the warp scheduler, which composes in `issue_cluster`.
    output logic                                   deact_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        deact_warp_q,

    // ---- writeback client faces in (REGISTERED forward; §4.7) -------------
    input  logic                                   wbr_valid_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        wbr_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        wbr_dest_q,
    input  logic [dispatch_pkg::LANES-1:0]         wbr_mask_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     wbr_data_q,
    input  logic                                   swb_valid_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        swb_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        swb_dest_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     swb_data_q,
    input  logic [dispatch_pkg::NUM_FIXED-1:0]     fx_valid_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::WARP_W-1:0]    fx_warp_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::DEST_W-1:0]    fx_dest_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::LANES-1:0]     fx_mask_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::OPERAND_W-1:0] fx_data_q,
    // The same three units' SKID ranks — the previous contents of the result
    // ranks, packed identically. The arbiter presents these while the domain
    // is frozen and the result ranks otherwise (`wb_arbiter` header).
    input  logic [dispatch_pkg::NUM_FIXED-1:0]     fxs_valid_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::WARP_W-1:0]    fxs_warp_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::DEST_W-1:0]    fxs_dest_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::LANES-1:0]     fxs_mask_q,
    input  logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::OPERAND_W-1:0] fxs_data_q,
    input  logic                                   dv_valid_q,
    input  logic                                   dv_due_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        dv_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        dv_dest_q,
    input  logic [dispatch_pkg::LANES-1:0]         dv_mask_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dv_data_q,

    // ---- committed writeback / stall history out (REGISTERED) -------------
    output logic                                   cmt_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        cmt_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        cmt_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         cmt_mask_q,
    // REGISTERED backward, second rank: "the previous edge was frozen".
    output logic                                   was_frozen_q,

    // ---- backward control out (REGISTERED backward; §4.7) -----------------
    // The freeze replica bank, asserted = blocking ("this cycle is frozen").
    // Replica 0 feeds `opcol` and is the TB's observable.
    output logic [STALL_REPL-1:0]                  wb_stall_q,

    // ---- backward control out (COMBINATIONAL client grants; §4.7) ---------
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
        .fx_valid_q    (fx_valid_q),
        .fx_warp_q     (fx_warp_q),
        .fx_dest_q     (fx_dest_q),
        .fx_mask_q     (fx_mask_q),
        .fx_data_q     (fx_data_q),
        .fxs_valid_q   (fxs_valid_q),
        .fxs_warp_q    (fxs_warp_q),
        .fxs_dest_q    (fxs_dest_q),
        .fxs_mask_q    (fxs_mask_q),
        .fxs_data_q    (fxs_data_q),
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
