// synth_probe_wb_arbiter — standalone fit probe (P33) for the writeback
// arbiter (spec sec 4.7): the single-winner priority lattice over the
// result-rank and skid-rank fixed faces, the one-hot AND-OR winner mux
// (~9 sources x 1,024 b into the GPRF write drive — THE watch cone), the
// REGISTERED writeback stall and its replica bank, and the registered
// cmt_*/was_frozen_q rank.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE RESOURCES, as design rules: **M10K == 0, MLAB == 0, DSP == 0** —
//      the unit is pure logic plus a 42-bit registered rank and the narrow
//      stall/history flops. Any storage block appearing is behind-the-back
//      inference.
//
//   2. THE ALM COST OF THE WINNER MUX, measured not bracketed (the standing
//      select-network lesson: only a fit prices width). The expected shape
//      is ~9 x 1,024 one-hot AND-OR into the write-port capture — six
//      sources plus the three skid-rank arms the registered stall brings —
//      plus the narrow field muxes; the register count is dominated by the
//      HARNESS (the stimulus-chain flops that keep every client face an
//      independent registered source — see expected.json), and the DUT's
//      own rank is 42 bits plus the stall replica bank and its history bit.
//
//   3. THE TIMING, as a gate — worst_setup_slack_ns >= 0 at 150 MHz
//      (leaf-unit policy). Exposed cones: registered client valids -> the
//      lattice -> the grant wires into the fold capture and -> the stall
//      equation into the replica bank (the stall cone now ENDS at that
//      bank; what leaves the unit is a flop output, not a wire), and
//      registered client data -> the winner mux -> the write-drive capture
//      (the fold flops stand where the GPRF banks' write pins stand).
//      Pre-sketched schedule-free remedies if red: banded select replication
//      (the LOAD_REPL idiom), never a mux rank — a rank moves the sec 4.7
//      offset table and is a user decision.
//
// HARNESS SHAPE — the standing probe rules. Every client face is a bare
// slice of a shift register; the DATA faces slice one long chain at
// disjoint offsets, so every bit is its own flop and no two faces share a
// source (sharing would let the fitter collapse the AND-OR the probe exists
// to price). The skid faces are driven exactly like the result faces, off
// their own chain, so all nine winner-mux arms are real and independently
// placeable. STALL_REPL stays at its default of 1 here: this is the leaf,
// and the replica count is a composition choice measured where the
// consumers are. Outputs fold through a two-stage XOR tree, the whole stall
// vector included, so no replica can be pruned.
module synth_probe_wb_arbiter (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned OPERAND_W = dispatch_pkg::OPERAND_W;   // 1024
    localparam int unsigned WARP_W    = dispatch_pkg::WARP_W;
    localparam int unsigned DEST_W    = dispatch_pkg::DEST_W;
    localparam int unsigned LANES     = dispatch_pkg::LANES;
    localparam int unsigned NFIX      = dispatch_pkg::NUM_FIXED;   // 3
    // The leaf replica count (header): one flop, no bank. The composition's
    // value is measured where its consumers are, at P44/P48.
    localparam int unsigned STALL_REPL = 1;

    // ---- narrow stimulus: valids + field controls --------------------------
    localparam int unsigned F_WBR_WARP = 0;
    localparam int unsigned F_WBR_DEST = F_WBR_WARP + WARP_W;
    localparam int unsigned F_WBR_MASK = F_WBR_DEST + DEST_W;
    localparam int unsigned F_SWB_WARP = F_WBR_MASK + LANES;
    localparam int unsigned F_SWB_DEST = F_SWB_WARP + WARP_W;
    localparam int unsigned F_FX_V     = F_SWB_DEST + DEST_W;
    localparam int unsigned F_FX_WARP  = F_FX_V + NFIX;
    localparam int unsigned F_FX_DEST  = F_FX_WARP + NFIX * WARP_W;
    localparam int unsigned F_FX_MASK  = F_FX_DEST + NFIX * DEST_W;
    localparam int unsigned F_FXS_V    = F_FX_MASK + NFIX * LANES;
    localparam int unsigned F_FXS_WARP = F_FXS_V + NFIX;
    localparam int unsigned F_FXS_DEST = F_FXS_WARP + NFIX * WARP_W;
    localparam int unsigned F_FXS_MASK = F_FXS_DEST + NFIX * DEST_W;
    localparam int unsigned F_DV_WARP  = F_FXS_MASK + NFIX * LANES;
    localparam int unsigned F_DV_DEST  = F_DV_WARP + WARP_W;
    localparam int unsigned F_DV_MASK  = F_DV_DEST + DEST_W;
    localparam int unsigned CTRL_W     = F_DV_MASK + LANES;

    logic [CTRL_W-1:0] ctrl_q;
    logic wbr_v_q;
    logic swb_v_q;
    logic dv_v_q;
    logic dv_due_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q   <= '0;
            wbr_v_q  <= 1'b0;
            swb_v_q  <= 1'b0;
            dv_v_q   <= 1'b0;
            dv_due_q <= 1'b0;
        end else begin
            ctrl_q   <= {ctrl_q[CTRL_W-2:0], din};
            wbr_v_q  <= ctrl_q[1] ^ din;
            swb_v_q  <= ctrl_q[5] ^ din;
            dv_v_q   <= ctrl_q[7] ^ din;
            dv_due_q <= ctrl_q[9] ^ din;
        end
    end

    // ---- wide stimulus: disjoint slices per data face ----------------------
    // TWO chains, seeded from different control taps: the result-rank set
    // (and the two LDST faces) on one, the skid ranks on the other. Every
    // bit is still its own flop and no two faces share a source; the split
    // keeps each shift register under the lint replication limit.
    localparam int unsigned D_WBR   = 0;
    localparam int unsigned D_SWB   = D_WBR + OPERAND_W;
    localparam int unsigned D_FX    = D_SWB + OPERAND_W;
    localparam int unsigned D_DV    = D_FX + NFIX * OPERAND_W;
    localparam int unsigned DATA_W  = D_DV + OPERAND_W;            // 6144
    localparam int unsigned SDATA_W = NFIX * OPERAND_W;            // 3072

    logic [DATA_W-1:0]  data_q;
    logic [SDATA_W-1:0] sdata_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q  <= '0;
            sdata_q <= '0;
        end else begin
            data_q  <= {data_q[DATA_W-2:0], ctrl_q[13]};
            sdata_q <= {sdata_q[SDATA_W-2:0], ctrl_q[19]};
        end
    end

    // ---- DUT ---------------------------------------------------------------
    logic                 gw_en;
    logic [WARP_W-1:0]    gw_warp;
    logic [DEST_W-1:0]    gw_reg;
    logic [LANES-1:0]     gw_mask;
    logic [OPERAND_W-1:0] gw_data;
    logic                 cmt_valid_q;
    logic [WARP_W-1:0]    cmt_warp_q;
    logic [DEST_W-1:0]    cmt_dest_q;
    logic [LANES-1:0]     cmt_mask_q;
    logic                  was_frozen_q;
    logic [STALL_REPL-1:0] wb_stall_q;
    logic                 wbr_accept;
    logic                 swb_take;
    logic [NFIX-1:0]      fx_take;
    logic                 dv_take;

    wb_arbiter #(
        .STALL_REPL (STALL_REPL)
    ) u_arb (
        .clk           (clk),
        .rst_n         (rst_n),
        .wbr_valid_q   (wbr_v_q),
        .wbr_warp_q    (ctrl_q[F_WBR_WARP +: WARP_W]),
        .wbr_dest_q    (ctrl_q[F_WBR_DEST +: DEST_W]),
        .wbr_mask_q    (ctrl_q[F_WBR_MASK +: LANES]),
        .wbr_data_q    (data_q[D_WBR +: OPERAND_W]),
        .swb_valid_q   (swb_v_q),
        .swb_warp_q    (ctrl_q[F_SWB_WARP +: WARP_W]),
        .swb_dest_q    (ctrl_q[F_SWB_DEST +: DEST_W]),
        .swb_data_q    (data_q[D_SWB +: OPERAND_W]),
        .fx_valid_q    (ctrl_q[F_FX_V +: NFIX]),
        .fx_warp_q     (ctrl_q[F_FX_WARP +: NFIX*WARP_W]),
        .fx_dest_q     (ctrl_q[F_FX_DEST +: NFIX*DEST_W]),
        .fx_mask_q     (ctrl_q[F_FX_MASK +: NFIX*LANES]),
        .fx_data_q     (data_q[D_FX +: NFIX*OPERAND_W]),
        .fxs_valid_q   (ctrl_q[F_FXS_V +: NFIX]),
        .fxs_warp_q    (ctrl_q[F_FXS_WARP +: NFIX*WARP_W]),
        .fxs_dest_q    (ctrl_q[F_FXS_DEST +: NFIX*DEST_W]),
        .fxs_mask_q    (ctrl_q[F_FXS_MASK +: NFIX*LANES]),
        .fxs_data_q    (sdata_q),
        .dv_valid_q    (dv_v_q),
        .dv_due_q      (dv_due_q),
        .dv_warp_q     (ctrl_q[F_DV_WARP +: WARP_W]),
        .dv_dest_q     (ctrl_q[F_DV_DEST +: DEST_W]),
        .dv_mask_q     (ctrl_q[F_DV_MASK +: LANES]),
        .dv_data_q     (data_q[D_DV +: OPERAND_W]),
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

    // ---- output capture rank -----------------------------------------------
    // Every DUT output captures DIRECTLY into a register rank, zero logic
    // levels off the pins: the write-drive capture stands exactly where the
    // GPRF banks' write pins stand (a synchronous RAM data input is a flop
    // capture), so the measured mux path is the real one — a reduction tree
    // hung straight on the outputs would add XOR levels no real consumer
    // pays. The fold below reduces the RANK a cycle later.
    localparam int unsigned CAP_W = 1 + WARP_W + DEST_W + LANES + OPERAND_W
                                    + 1 + WARP_W + DEST_W + LANES
                                    + 1 + STALL_REPL + 1 + 1 + NFIX + 1;
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {gw_en, gw_warp, gw_reg, gw_mask, gw_data,
                          cmt_valid_q, cmt_warp_q, cmt_dest_q, cmt_mask_q,
                          was_frozen_q, wb_stall_q,
                          wbr_accept, swb_take, fx_take, dv_take};
        end
    end

    // ---- output fold -------------------------------------------------------
    localparam int unsigned FOLD_SRC_W = CAP_W;
    localparam int unsigned FOLD_PARTS  = 8;
    localparam int unsigned FOLD_PART_W = (FOLD_SRC_W + FOLD_PARTS - 1)
                                          / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - FOLD_SRC_W){1'b0}}, out_cap_q};

    logic [FOLD_PARTS-1:0] fold_p_q;
    logic                  fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fold_p_q <= '0;
            fold_q   <= 1'b0;
        end else begin
            for (int unsigned k = 0; k < FOLD_PARTS; k++) begin
                fold_p_q[k] <= ^fold_src[k*FOLD_PART_W +: FOLD_PART_W];
            end
            fold_q <= ^fold_p_q;
        end
    end

    assign dout = fold_q;

endmodule
