// synth_probe_gprf_opcol — standalone fit probe (P32) for the GPRF + operand
// collector PAIR: `gprf_file` (32 lanes x 2 read-port replicas of
// prim_ram_sdp 256x32, OUTPUT_REG 0) wired under `opcol` (the sec 4.4
// single-slot 1-cycle gather) exactly as `opcol_wb_cluster` wires them. Fit
// as a pair because the read-path loop — registered issue face -> combinational
// address drive -> the banks' registered read -> the dispatch face's
// consumer load — is their one cross-unit cone; the write port is driven
// from harness registers here (its real driver is `wb_arbiter`'s winner mux,
// measured at P33 and composed at P34).
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE STORAGE, as the budget row: **M10K == 64 EXACT** — 32 lanes x 2
//      replicas x one block at the fit-confirmed P5 256x32 shape, 100%
//      filled. The count is a hard equality: BELOW 64 means the fitter
//      packed across replicas or lanes (the P6 same-control packing class —
//      possible for the two replicas of one lane, which share every write
//      control; a finding to bring back, not to absorb, since it would
//      change the budget row and the port-doubling risk note); ABOVE 64
//      means behind-the-back inference outside the wrapper. `mlab == 0` and
//      `dsp == 0` are design rules — nothing in the pair may be LUTRAM or
//      arithmetic.
//
//   2. THE OPERAND PLANE MUST NOT BE IN FABRIC. The pair's only flops are
//      opcol's 129-bit sideband rank (valid + bundle) and the harness's own
//      stimulus/fold registers: the two 1,024-bit operand vectors are the
//      M10Ks' read-data registers. A register count far above the
//      harness+sideband composition (see expected.json) says the operand
//      plane leaked into fabric.
//
//   3. THE TIMING, as a gate — worst_setup_slack_ns >= 0 at the shared
//      150 MHz constraint (leaf-unit policy). Exposed cones: the issue-face
//      -> address broadcast into 3 x 32 bank address ports (1 write + 2 read
//      port trees), the banks' Tco into the fold capture (the real
//      consumer-accept shape), and the sideband rank's passthrough.
//
// HARNESS SHAPE — the standing probe rules. Every DUT input is a bare slice
// of a shift register with zero logic between flop and pin; outputs fold
// through a two-stage XOR tree into `dout` so nothing is optimized away.
// `wb_stall_q` is driven from a harness flop here, which is exactly its real
// shape: the freeze is REGISTERED backward, so the pin's real driver is one
// replica of `wb_arbiter`'s stall flop bank. P34 measures it in place.
module synth_probe_gprf_opcol (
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

    // ---- narrow stimulus: the issue face, the write controls, the stall ----
    localparam int unsigned F_WWARP = 0;
    localparam int unsigned F_WREG  = F_WWARP + WARP_W;   // 3
    localparam int unsigned F_WMASK = F_WREG + DEST_W;    // 8
    localparam int unsigned CTRL_W  = F_WMASK + LANES;    // 40

    logic [CTRL_W-1:0]   ctrl_q;
    logic [BUNDLE_W-1:0] bundle_q;
    logic                is_v_q;
    logic                stall_q;
    logic                wr_en_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q   <= '0;
            bundle_q <= '0;
            is_v_q   <= 1'b0;
            stall_q  <= 1'b0;
            wr_en_q  <= 1'b0;
        end else begin
            ctrl_q   <= {ctrl_q[CTRL_W-2:0], din};
            bundle_q <= {bundle_q[BUNDLE_W-2:0], ctrl_q[7]};
            is_v_q   <= ctrl_q[3] ^ din;
            stall_q  <= ctrl_q[11] ^ din;
            wr_en_q  <= ctrl_q[13] ^ din;
        end
    end

    // ---- wide stimulus: the write-port data plane --------------------------
    logic [OPERAND_W-1:0] wdata_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wdata_q <= '0;
        end else begin
            wdata_q <= {wdata_q[OPERAND_W-2:0], ctrl_q[17]};
        end
    end

    // ---- DUT pair, wired as in opcol_wb_cluster ----------------------------
    logic                 gr_en_a;
    logic [WARP_W-1:0]    gr_warp_a;
    logic [DEST_W-1:0]    gr_reg_a;
    logic                 gr_en_b;
    logic [WARP_W-1:0]    gr_warp_b;
    logic [DEST_W-1:0]    gr_reg_b;
    logic                 dp_valid_q;
    dispatch_pkg::dispatch_bundle_t dp_bundle_q;
    logic [OPERAND_W-1:0] dp_op_a_q;
    logic [OPERAND_W-1:0] dp_op_b_q;
    // The sec 6.5 retirement face rides the dispatch rank; it joins the fold
    // below so the probe prices the real unit rather than a pruned one.
    logic                 deact_valid_q;
    logic [WARP_W-1:0]    deact_warp_q;

    opcol u_opcol (
        .clk         (clk),
        .rst_n       (rst_n),
        .is_valid_q  (is_v_q),
        .is_bundle_q (dispatch_pkg::dispatch_bundle_t'(bundle_q)),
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
        .wb_stall_q    (stall_q)
    );

    gprf_file #(
        .NUM_WARPS (dispatch_pkg::NUM_WARPS),
        .LANES     (LANES),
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
        .wr_en       (wr_en_q),
        .wr_warp     (ctrl_q[F_WWARP +: WARP_W]),
        .wr_reg      (ctrl_q[F_WREG +: DEST_W]),
        .wr_mask     (ctrl_q[F_WMASK +: LANES]),
        .wr_data     (wdata_q)
    );

    // ---- operand capture rank ----------------------------------------------
    // The operand vectors capture DIRECTLY into a register rank, zero logic
    // levels off the blocks — standing exactly where an execution unit's
    // accept register stands (sec 4.5: the dispatch face's real consumer).
    // The known cost on this path is the bypassed output register's Tco plus
    // the adverse block->fabric clock skew (the P18 family on this wrapper);
    // a reduction tree hung straight on the block outputs would add ~2 ns of
    // XOR gather no real consumer pays, so the fold below reduces the RANK.
    logic [2*OPERAND_W-1:0] op_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            op_cap_q <= '0;
        end else begin
            op_cap_q <= {dp_op_a_q, dp_op_b_q};
        end
    end

    // ---- output fold -------------------------------------------------------
    localparam int unsigned FOLD_SRC_W  = 1 + BUNDLE_W + 2 * OPERAND_W
                                          + 1 + WARP_W;
    localparam int unsigned FOLD_PARTS  = 8;
    localparam int unsigned FOLD_PART_W = (FOLD_SRC_W + FOLD_PARTS - 1)
                                          / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - FOLD_SRC_W){1'b0}},
                       dp_valid_q, BUNDLE_W'(dp_bundle_q),
                       deact_valid_q, deact_warp_q,
                       op_cap_q};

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
