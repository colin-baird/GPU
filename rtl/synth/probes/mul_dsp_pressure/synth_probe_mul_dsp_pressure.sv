// synth_probe_mul_dsp_pressure — the composed DSP-pressure fit probe: the
// shipped tensor_array (256 prim_mult8_s_p2 lanes, fit-alone at 112/112
// variable-precision DSP blocks) and the multiply_unit (4 prim_mult33_s_p3
// lanes) side by side on one device.
//
// WHAT THIS PROBE EXISTS TO ANSWER — the budget's standing headroom
// question (fpga_resource_budget.md § DSP budget, recorded at the tensor
// packing verdict): the array alone consumed every DSP block, but the
// pe_pack bisection showed the fitter packs 8x8 multipliers denser only
// under DSP pressure (the standalone 256-mult probe reached 86-per-112
// 3-packing under a forced bound). The multiply unit is the first real
// added pressure. Either:
//   - the fitter re-packs the array's 8x8s denser and BOTH units' multiplies
//     land in <= 112 blocks (dsp le 112, fitter Successful) — the SFU's +2
//     lanes then have a measured precedent; or
//   - the fit fails to place / spills multiplies into fabric (fitter not
//     Successful, or an ALM jump with dsp == 112) — a geometry decision
//     (fewer multiply DSP lanes, fabric multiply, or array changes) goes to
//     the user with this report as evidence.
// TIMING IS INFORMATIONAL HERE (the composed-probe posture): the packing
// answer, not Fmax under artificial placement pressure, is the deliverable.
// The two units share no wires in the real SM (dispatch face vs the tensor
// staging path), so none are composed here.
//
// The freeze is REGISTERED backward: `wb_stall_q` arrives from the arbiter's
// flop bank, so the multiply unit's stall pin is a plain registered input
// here and its skid rank (`fxs_*`) is captured beside the result rank, so
// neither is swept out of the ALM number.
//
// HARNESS SHAPE — the standing probe rules: shift-chain stimulus, a
// dont_merge input re-rank, direct output capture ranks, a two-level fold.
module synth_probe_mul_dsp_pressure (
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
    localparam int unsigned ROW_W     = tensor_pkg::TENSOR_ROW_BITS;
    localparam int unsigned OUT_ROW_W = tensor_pkg::TENSOR_ARRAY_OUT_ROW_BITS;

    // ---- narrow stimulus: valid + stall taps --------------------------------
    localparam int unsigned CTRL_W = 24;
    logic [CTRL_W-1:0]   ctrl_q;
    logic [BUNDLE_W-1:0] bundle_q;
    logic                dp_v_q;
    logic                stall_q;
    logic                w_v_q;
    logic                a_v_q;
    // tensor_array takes the §4.7 freeze as one replica per PE row. The bank
    // is replicated here too, and kept unmerged, so the array's clock-enable
    // structure under this probe is the one the SM builds.
    localparam int T_STALL_REPL = tensor_pkg::TENSOR_ARRAY_DIM;
    (* dont_merge *) logic [T_STALL_REPL-1:0] t_stall_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q    <= '0;
            bundle_q  <= '0;
            dp_v_q    <= 1'b0;
            stall_q   <= 1'b0;
            w_v_q     <= 1'b0;
            a_v_q     <= 1'b0;
            t_stall_q <= '0;
        end else begin
            ctrl_q    <= {ctrl_q[CTRL_W-2:0], din};
            bundle_q  <= {bundle_q[BUNDLE_W-2:0], ctrl_q[7]};
            dp_v_q    <= ctrl_q[3] ^ din;
            stall_q   <= ctrl_q[11] ^ din;
            w_v_q     <= ctrl_q[13] ^ din;
            a_v_q     <= ctrl_q[17] ^ din;
            t_stall_q <= {T_STALL_REPL{ctrl_q[19] ^ din}};
        end
    end

    // ---- wide stimulus: one chain, disjoint slices per data face ------------
    localparam int unsigned D_RS1  = 0;
    localparam int unsigned D_RS2  = D_RS1 + OPERAND_W;
    localparam int unsigned D_WROW = D_RS2 + OPERAND_W;
    localparam int unsigned D_AROW = D_WROW + ROW_W;
    localparam int unsigned DATA_W = D_AROW + ROW_W;
    logic [DATA_W-1:0] data_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
        end else begin
            data_q <= {data_q[DATA_W-2:0], ctrl_q[23]};
        end
    end

    // ---- the input re-rank (the P25/P35 harness class) ----------------------
    (* dont_merge *) logic [BUNDLE_W-1:0] bundle_r_q;
    (* dont_merge *) logic [DATA_W-1:0]   data_r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            bundle_r_q <= '0;
            data_r_q   <= '0;
        end else begin
            bundle_r_q <= bundle_q;
            data_r_q   <= data_q;
        end
    end

    // ---- DUT 1: the multiply unit ------------------------------------------
    logic                 fx_valid_q;
    logic [WARP_W-1:0]    fx_warp_q;
    logic [DEST_W-1:0]    fx_dest_q;
    logic [LANES-1:0]     fx_mask_q;
    logic [OPERAND_W-1:0] fx_data_q;
    logic                 fxs_valid_q;
    logic [WARP_W-1:0]    fxs_warp_q;
    logic [DEST_W-1:0]    fxs_dest_q;
    logic [LANES-1:0]     fxs_mask_q;
    logic [OPERAND_W-1:0] fxs_data_q;

    multiply_unit u_mul (
        .clk         (clk),
        .rst_n       (rst_n),
        .dp_valid_q  (dp_v_q),
        .dp_bundle_q (dispatch_pkg::dispatch_bundle_t'(bundle_r_q)),
        .dp_rs1_q    (data_r_q[D_RS1 +: OPERAND_W]),
        .dp_rs2_q    (data_r_q[D_RS2 +: OPERAND_W]),
        .fx_valid_q  (fx_valid_q),
        .fx_warp_q   (fx_warp_q),
        .fx_dest_q   (fx_dest_q),
        .fx_mask_q   (fx_mask_q),
        .fx_data_q   (fx_data_q),
        .fxs_valid_q (fxs_valid_q),
        .fxs_warp_q  (fxs_warp_q),
        .fxs_dest_q  (fxs_dest_q),
        .fxs_mask_q  (fxs_mask_q),
        .fxs_data_q  (fxs_data_q),
        .wb_stall_q  (stall_q)
    );

    // ---- DUT 2: the tensor array -------------------------------------------
    logic                 out_row_valid_q;
    logic [3:0]           out_row_idx_q;
    logic                 out_row_last_q;
    logic [OUT_ROW_W-1:0] out_row_data_q;

    tensor_array u_array (
        .clk             (clk),
        .rst_n           (rst_n),
        .w_row_valid_q   (w_v_q),
        .w_row_data_q    (data_r_q[D_WROW +: ROW_W]),
        .a_row_valid_q   (a_v_q),
        .a_row_data_q    (data_r_q[D_AROW +: ROW_W]),
        .out_row_valid_q (out_row_valid_q),
        .out_row_idx_q   (out_row_idx_q),
        .out_row_last_q  (out_row_last_q),
        .out_row_data_q  (out_row_data_q),
        .stall           (t_stall_q)
    );

    // ---- output capture rank + fold ----------------------------------------
    localparam int unsigned CAP_W = 2 * (1 + WARP_W + DEST_W + LANES
                                         + OPERAND_W)
                                  + 1 + 4 + 1 + OUT_ROW_W;
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {fx_valid_q, fx_warp_q, fx_dest_q, fx_mask_q,
                          fx_data_q,
                          fxs_valid_q, fxs_warp_q, fxs_dest_q, fxs_mask_q,
                          fxs_data_q,
                          out_row_valid_q, out_row_idx_q, out_row_last_q,
                          out_row_data_q};
        end
    end

    localparam int unsigned FOLD_PARTS  = 8;
    localparam int unsigned FOLD_PART_W = (CAP_W + FOLD_PARTS - 1)
                                          / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - CAP_W){1'b0}}, out_cap_q};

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
