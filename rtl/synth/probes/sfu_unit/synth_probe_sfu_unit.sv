// synth_probe_sfu_unit — standalone fit probe for the special-function unit
// + local dispatch controller (spec §2.3/§4.5/§4.6): the 2-lane PWL
// evaluator (DSEL face, group drain, eight lane stages) off the dispatch
// face into the §4.7 FIXED_SFU single-entry buffer.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE STORAGE MAPPING, as a design rule: M10K == 8 (each lane owns a
//      private 1024x32 segment-table copy, and a 1024-deep M10K is x8/x10
//      wide, so one copy stitches four blocks), MLAB == 0 (the 16
//      descriptors are a flop file by design — any LUTRAM means the fitter
//      inferred a memory out of them or out of the capture/result/skid
//      ranks behind the design's back, a rule-2 concern), DSP == 2 (one
//      prim_mult18x2_s_p2 per lane; a higher count means the sum-of-two
//      decomposed into separate multiplies and a fabric add).
//
//   2. THE TIMING, as a gate — worst_setup_slack_ns >= 0 at 150 MHz
//      (leaf-unit policy, standard effort). The pre-registered watch
//      classes are in expected.json; the two structurally new cone families
//      in this tree are the S1 normalize funnel (a 64-bit variable shift
//      feeding masks, the table-base add and the raw mux, all inside one
//      cycle) and the unregistered M10K read path (OUTPUT_REG = 0, which
//      the freeze discipline requires) across a four-block width stitch.
//
//   3. THE FABRIC PRICE of trading a family-per-datapath evaluator for one
//      unified funnel plus one shared adder — measured, not bracketed.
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
// and a two-level fold. The tl_* load pins are fed from chain slices and NOT tied
// off: a table RAM with no write port is a ROM with no contents, and the
// fitter sweeps it — the M10K gate would read zero for the wrong reason.
module synth_probe_sfu_unit (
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
    localparam int unsigned WORD_W    = dispatch_pkg::WORD_W;
    localparam int unsigned LD_ADDR_W = dispatch_pkg::SFU_LD_ADDR_W;  // 11

    // ---- narrow stimulus: valid + stall + load-enable taps -----------------
    localparam int unsigned CTRL_W = 24;
    logic [CTRL_W-1:0]   ctrl_q;
    logic [BUNDLE_W-1:0] bundle_q;
    logic                dp_v_q;
    logic                stall_q;
    logic                tl_wen_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q   <= '0;
            bundle_q <= '0;
            dp_v_q   <= 1'b0;
            stall_q  <= 1'b0;
            tl_wen_q <= 1'b0;
        end else begin
            ctrl_q   <= {ctrl_q[CTRL_W-2:0], din};
            bundle_q <= {bundle_q[BUNDLE_W-2:0], ctrl_q[7]};
            dp_v_q   <= ctrl_q[3] ^ din;
            stall_q  <= ctrl_q[11] ^ din;
            tl_wen_q <= ctrl_q[17] ^ din;
        end
    end

    // ---- wide stimulus: one chain, disjoint slices per face -----------------
    localparam int unsigned D_RS1  = 0;
    localparam int unsigned D_RS2  = D_RS1 + OPERAND_W;
    localparam int unsigned D_TLA  = D_RS2 + OPERAND_W;
    localparam int unsigned D_TLD  = D_TLA + LD_ADDR_W;
    localparam int unsigned DATA_W = D_TLD + WORD_W;               // 2091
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

    sfu_unit u_sfu (
        .clk         (clk),
        .rst_n       (rst_n),
        .dp_valid_q  (dp_v_q),
        .dp_bundle_q (dispatch_pkg::dispatch_bundle_t'(bundle_r_q)),
        .dp_rs1_q    (data_r_q[D_RS1 +: OPERAND_W]),
        .dp_rs2_q    (data_r_q[D_RS2 +: OPERAND_W]),
        .tl_wen      (tl_wen_q),
        .tl_addr     (data_r_q[D_TLA +: LD_ADDR_W]),
        .tl_data     (data_r_q[D_TLD +: WORD_W]),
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
