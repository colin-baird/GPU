// synth_probe_opcol_wb_cluster — composed fit probe (P34) for the
// issue->writeback spine: `opcol_wb_cluster` (opcol + gprf_file + wb_arbiter,
// wires only) with every exported face driven from harness registers. The
// first fit at which the arbiter's winner mux drives the REAL GPRF write
// port and the freeze reaches its REAL consumer (opcol's rank and read-enable
// gates) — the two cross-unit cones the standalone probes could only
// approximate with harness flops. The freeze is REGISTERED backward: the
// arbiter's stall equation ends at its replica bank, and what crosses into
// opcol is that bank's output.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE RESOURCES, as exact member sums: **M10K == 64** (the GPRF, P32's
//      count — the arbiter and opcol contribute zero blocks), **MLAB == 0**,
//      **DSP == 0**. Any deviation from the standalone counts is a
//      composition finding.
//
//   2. THE COMPOSED ALM, measured: the spine's whole fabric cost in one
//      number (opcol's rank + the arbiter's lattice/mux + the x0 write gate),
//      against the sum of the standalone fits.
//
//   3. THE TIMING, as a gate — worst_setup_slack_ns >= 0 at 150 MHz. This
//      cluster is small (three units, no permutation network), so the
//      composed-informational posture of the large cluster probes is NOT
//      claimed up front: 150 MHz is the hard gate, and any signed floor is a
//      user decision. Exposed cross-unit cones: the winner mux into the
//      banks' write pins (real, not a fold stand-in), the stall equation
//      from the arbiter's registered client valids into the replica bank
//      (the cone ends there — the wire into opcol's enables launches from a
//      flop), and the issue-face address broadcast.
//
// HARNESS SHAPE — the standing probe rules; the stimulus is the union of
// P32's (issue face + a write-side chain is NOT needed here — the real
// arbiter drives the write port) and P33's (every client face, result ranks
// and skid ranks alike, at disjoint offsets of the two data chains — the
// skid arms must be real sources or the winner mux prices six arms instead
// of nine).
module synth_probe_opcol_wb_cluster (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned BUNDLE_W  = dispatch_pkg::BUNDLE_W;    // 128
    localparam int unsigned OPERAND_W = dispatch_pkg::OPERAND_W;   // 1024
    localparam int unsigned WARP_W    = dispatch_pkg::WARP_W;
    localparam int unsigned DEST_W    = dispatch_pkg::DEST_W;
    localparam int unsigned LANES     = dispatch_pkg::LANES;
    localparam int unsigned NFIX      = dispatch_pkg::NUM_FIXED;
    // The cluster's own default replica count: this composition has one
    // in-cluster consumer (opcol), so one flop, no bank. The whole-SM value
    // is measured where its consumers are, at P44/P48.
    localparam int unsigned STALL_REPL = 1;

    // ---- narrow stimulus ---------------------------------------------------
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

    logic [CTRL_W-1:0]   ctrl_q;
    logic [BUNDLE_W-1:0] bundle_q;
    logic                is_v_q;
    logic                wbr_v_q;
    logic                swb_v_q;
    logic                dv_v_q;
    logic                dv_due_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q   <= '0;
            bundle_q <= '0;
            is_v_q   <= 1'b0;
            wbr_v_q  <= 1'b0;
            swb_v_q  <= 1'b0;
            dv_v_q   <= 1'b0;
            dv_due_q <= 1'b0;
        end else begin
            ctrl_q   <= {ctrl_q[CTRL_W-2:0], din};
            bundle_q <= {bundle_q[BUNDLE_W-2:0], ctrl_q[7]};
            is_v_q   <= ctrl_q[3] ^ din;
            wbr_v_q  <= ctrl_q[1] ^ din;
            swb_v_q  <= ctrl_q[5] ^ din;
            dv_v_q   <= ctrl_q[11] ^ din;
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
            sdata_q <= {sdata_q[SDATA_W-2:0], ctrl_q[15]};
        end
    end

    // ---- DUT ---------------------------------------------------------------
    logic                 dp_valid_q;
    dispatch_pkg::dispatch_bundle_t dp_bundle_q;
    logic [OPERAND_W-1:0] dp_op_a_q;
    logic [OPERAND_W-1:0] dp_op_b_q;
    // The sec 6.5 retirement face rides the dispatch rank; it joins the
    // capture rank below so the probe prices the real unit, not a pruned one.
    logic                 deact_valid_q;
    logic [WARP_W-1:0]    deact_warp_q;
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

    opcol_wb_cluster #(
        .STALL_REPL (STALL_REPL)
    ) u_cluster (
        .clk           (clk),
        .rst_n         (rst_n),
        .is_valid_q    (is_v_q),
        .is_bundle_q   (dispatch_pkg::dispatch_bundle_t'(bundle_q)),
        .dp_valid_q    (dp_valid_q),
        .dp_bundle_q   (dp_bundle_q),
        .dp_op_a_q     (dp_op_a_q),
        .dp_op_b_q     (dp_op_b_q),
        .deact_valid_q (deact_valid_q),
        .deact_warp_q  (deact_warp_q),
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
    // EVERY DUT output captures DIRECTLY into a register rank, zero logic
    // levels off the pins: the operand vectors' capture stands where an
    // execution unit's accept register stands (sec 4.5), and the grant/stall
    // wires' capture stands where the frozen units' enable gates stand — a
    // reduction tree hung straight on any of them would add XOR levels no
    // real consumer pays (the P32/P33 round-history lesson, applied
    // uniformly). The fold below reduces the RANK a cycle later.
    localparam int unsigned CAP_W = 1 + BUNDLE_W + 2 * OPERAND_W
                                    + 1 + WARP_W
                                    + 1 + WARP_W + DEST_W + LANES
                                    + 1 + STALL_REPL + 1 + 1 + NFIX + 1;
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {dp_valid_q, BUNDLE_W'(dp_bundle_q),
                          dp_op_a_q, dp_op_b_q,
                          deact_valid_q, deact_warp_q,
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
