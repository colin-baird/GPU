// synth_probe_multiply_unit — standalone fit probe for the scalar multiply
// unit + local dispatch controller (spec §4.5/§4.6): the 4-lane 33x33
// group-drain datapath (FEED/MULT/COLLECT) off the dispatch face into the
// §4.7 FIXED_MUL single-entry buffer.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE PER-LANE DSP COST OF A 33x33, measured not bracketed: round 1
//      measured 3 variable-precision blocks per lane (mult_ll + one
//      sum-of-two add_lh_hl + mult_hh — 12 for the 4-lane unit), with the
//      partial combine in fabric. Anything above the "le" bound means the
//      decomposition spilled partial products into fabric multiplies (a
//      rule-2 concern) — read the RAM/DSP summary.
//
//   2. THE RESOURCES, as design rules: M10K == 0, MLAB == 0 — the unit is
//      the two 1,024-bit capture vectors, the 1,065-bit result rank and
//      its equally wide skid rank, the cursor/shadow state and the lane
//      extension/select fabric. Any storage block appearing is
//      behind-the-back inference.
//
//   3. THE TIMING, as a gate — worst_setup_slack_ns >= 0 at 150 MHz
//      (leaf-unit policy, standard effort). Round 1's single violator
//      family (the DSP partial registers -> fabric 3-partial combine +
//      select -> fx rank) is what the wrapper's third stage exists to
//      clear; the residual watch classes are the s_q -> select -> fx
//      routing and the drain AND-OR off the 2,048-bit capture rank into
//      the operand registers.
//
// The freeze is REGISTERED backward: wb_stall_q arrives from the arbiter's
// flop bank, so it is a plain registered input here and the stimulus flop
// driving it stands where a replica stands.
//
// HARNESS SHAPE — the standing probe rules (the P35 idiom): shift-chain
// stimulus, a dont_merge input re-rank (parallel, freely placeable
// launches — the real face is opcol's rank and the GPRF's M10K read
// registers), a direct output capture rank (zero logic off the pins — the
// fx and fxs captures stand where the arbiter's winner mux loads them),
// and a two-level fold.
module synth_probe_multiply_unit (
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

    // ---- narrow stimulus: valid + stall taps --------------------------------
    localparam int unsigned CTRL_W = 24;
    logic [CTRL_W-1:0]   ctrl_q;
    logic [BUNDLE_W-1:0] bundle_q;
    logic                dp_v_q;
    logic                stall_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q   <= '0;
            bundle_q <= '0;
            dp_v_q   <= 1'b0;
            stall_q  <= 1'b0;
        end else begin
            ctrl_q   <= {ctrl_q[CTRL_W-2:0], din};
            bundle_q <= {bundle_q[BUNDLE_W-2:0], ctrl_q[7]};
            dp_v_q   <= ctrl_q[3] ^ din;
            stall_q  <= ctrl_q[11] ^ din;
        end
    end

    // ---- wide stimulus: one chain, disjoint slices per operand face ---------
    localparam int unsigned D_RS1  = 0;
    localparam int unsigned D_RS2  = D_RS1 + OPERAND_W;
    localparam int unsigned DATA_W = D_RS2 + OPERAND_W;            // 2048
    logic [DATA_W-1:0] data_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
        end else begin
            data_q <= {data_q[DATA_W-2:0], ctrl_q[23]};
        end
    end

    // ---- the input re-rank: parallel, freely placeable ----------------------
    // dont_merge is LOAD-BEARING: rank bit i and chain bit i+1 share the
    // same D-input, so without it the fitter merges the rank back into the
    // chain and the DUT launches from mid-chain flops (the P25/P35 harness
    // class).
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

    // ---- DUT ---------------------------------------------------------------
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

    // ---- output capture rank + fold ----------------------------------------
    localparam int unsigned CAP_W = 2 * (1 + WARP_W + DEST_W + LANES
                                         + OPERAND_W);
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {fx_valid_q, fx_warp_q, fx_dest_q, fx_mask_q,
                          fx_data_q,
                          fxs_valid_q, fxs_warp_q, fxs_dest_q, fxs_mask_q,
                          fxs_data_q};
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
