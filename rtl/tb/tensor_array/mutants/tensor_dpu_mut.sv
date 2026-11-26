// tensor_dpu_mut — DELIBERATELY BROKEN copies of rtl/core/tensor_dpu.sv, instantiated by
// tensor_array_mut (same directory) under MUT_DPU. TB-only: never in a synthesis or lint
// file list. Outside the mutation points the body is the unit's, character for character
// (rtl/tb/mutant_drift_guard.py), so no MUT_ define leaves it behaviorally the unit.
//
// Each arm models one plausible bug; the scenario that kills it is named in the gate's
// registration in rtl/cmake/tensor_smem.cmake.
//
//   MUT_TAP_EN_ON_COMMIT
//                      The commit forces the taps' clock enable, so a frozen commit cycle
//                      advances the multipliers out of step with the adder tree.
//   MUT_TAP_W_REVERSED Tap k takes weight byte DIM-1-k.
//   MUT_LVL1_ZERO_EXT  The first adder level zero-extends its products.
//   MUT_LVL4_ZERO_EXT  The last adder level zero-extends its partial sums.
//   MUT_RANK_NO_FREEZE The registered adder rank is not freeze-gated.
//   MUT_OUT_NO_FREEZE  The output register is not freeze-gated.
module tensor_dpu_mut (
    input  logic                                              clk,

    input  logic                                              tick_en,
    input  logic                                              w_commit,

    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]            a_row,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]            w_col,

    output logic signed [tensor_pkg::TENSOR_ARRAY_PSUM_W-1:0] sum_q
);

    localparam int DIM    = tensor_pkg::TENSOR_ARRAY_DIM;
    localparam int ACT_W  = tensor_pkg::TENSOR_ACT_W;
    localparam int PSUM_W = tensor_pkg::TENSOR_ARRAY_PSUM_W;
    localparam int RANKS  = tensor_pkg::TENSOR_SUM_PIPE;
    localparam int PROD_W = 2 * ACT_W;
    localparam int W1     = PROD_W + 1;
    localparam int W2     = PROD_W + 2;
    localparam int W3     = PROD_W + 3;

    // Elaboration guard: the limits above.
    localparam int BAD_SHAPE = (DIM != 16 || PSUM_W != PROD_W + 4 || RANKS < 1 || RANKS > 4)
                             ? 1 : 0;
    generate
    if (BAD_SHAPE != 0) begin : g_shape_guard
        tensor_dpu_needs_dim_16_and_sum_pipe_1_to_4 u_static_assert ();
    end
    endgenerate

    // Registered adder levels (the rule above).
    localparam int RANK_L1 = ((1 * RANKS) / 4 > (0 * RANKS) / 4) ? 1 : 0;
    localparam int RANK_L2 = ((2 * RANKS) / 4 > (1 * RANKS) / 4) ? 1 : 0;
    localparam int RANK_L3 = ((3 * RANKS) / 4 > (2 * RANKS) / 4) ? 1 : 0;

    // ---- taps ---------------------------------------------------------------
    genvar gk;
    logic [DIM*PROD_W-1:0] prod;
    generate
    for (gk = 0; gk < DIM; gk++) begin : g_tap
        prim_mult8_s_p3 u_mult (
            .clk (clk),
`ifdef MUT_TAP_EN_ON_COMMIT
            .en  (tick_en || w_commit),
`else
            .en  (tick_en),
`endif
            .b_en(w_commit),
            .a   (a_row[gk*ACT_W +: ACT_W]),
`ifdef MUT_TAP_W_REVERSED
            .b   (w_col[(DIM-1-gk)*ACT_W +: ACT_W]),
`else
            .b   (w_col[gk*ACT_W +: ACT_W]),
`endif
            .p   (prod[gk*PROD_W +: PROD_W])
        );
    end
    endgenerate

    // ---- adder levels: DIM >> l sums of PROD_W + l bits, flat --------------------
    genvar gn;
    logic [8*W1-1:0]          lvl1;
    logic [4*W2-1:0]          lvl2;
    logic [2*W3-1:0]          lvl3;
    logic [8*W1-1:0]          sum1;
    logic [4*W2-1:0]          sum2;
    logic [2*W3-1:0]          sum3;
    logic signed [PSUM_W-1:0] sum4;

    generate
    for (gn = 0; gn < 8; gn++) begin : g_add1
`ifdef MUT_LVL1_ZERO_EXT
        assign sum1[gn*W1 +: W1] = {1'b0, prod[2*gn*PROD_W +: PROD_W]}
                                 + {1'b0, prod[(2*gn+1)*PROD_W +: PROD_W]};
`else
        assign sum1[gn*W1 +: W1] = {prod[(2*gn+1)*PROD_W-1], prod[2*gn*PROD_W +: PROD_W]}
                                 + {prod[(2*gn+2)*PROD_W-1], prod[(2*gn+1)*PROD_W +: PROD_W]};
`endif
    end
    for (gn = 0; gn < 4; gn++) begin : g_add2
        assign sum2[gn*W2 +: W2] = {lvl1[(2*gn+1)*W1-1], lvl1[2*gn*W1 +: W1]}
                                 + {lvl1[(2*gn+2)*W1-1], lvl1[(2*gn+1)*W1 +: W1]};
    end
    for (gn = 0; gn < 2; gn++) begin : g_add3
        assign sum3[gn*W3 +: W3] = {lvl2[(2*gn+1)*W2-1], lvl2[2*gn*W2 +: W2]}
                                 + {lvl2[(2*gn+2)*W2-1], lvl2[(2*gn+1)*W2 +: W2]};
    end
    endgenerate
`ifdef MUT_LVL4_ZERO_EXT
    assign sum4 = {1'b0, lvl3[0 +: W3]} + {1'b0, lvl3[W3 +: W3]};
`else
    assign sum4 = {lvl3[W3-1], lvl3[0 +: W3]} + {lvl3[2*W3-1], lvl3[W3 +: W3]};
`endif

    generate
    if (RANK_L1 != 0) begin : g_rank1
        // no-reset: qualified by tensor_array's vld_pipe_q.
        logic [8*W1-1:0] lvl1_q;
        always_ff @(posedge clk) begin
            if (tick_en) begin
                lvl1_q <= sum1;
            end
        end
        assign lvl1 = lvl1_q;
    end else begin : g_wire1
        assign lvl1 = sum1;
    end

    if (RANK_L2 != 0) begin : g_rank2
        // no-reset: qualified by tensor_array's vld_pipe_q.
        logic [4*W2-1:0] lvl2_q;
        always_ff @(posedge clk) begin
`ifdef MUT_RANK_NO_FREEZE
            if (1'b1) begin
                lvl2_q <= sum2;
`else
            if (tick_en) begin
                lvl2_q <= sum2;
`endif
            end
        end
        assign lvl2 = lvl2_q;
    end else begin : g_wire2
        assign lvl2 = sum2;
    end

    if (RANK_L3 != 0) begin : g_rank3
        // no-reset: qualified by tensor_array's vld_pipe_q.
        logic [2*W3-1:0] lvl3_q;
        always_ff @(posedge clk) begin
            if (tick_en) begin
                lvl3_q <= sum3;
            end
        end
        assign lvl3 = lvl3_q;
    end else begin : g_wire3
        assign lvl3 = sum3;
    end
    endgenerate

    // no-reset: the output register, qualified by tensor_array's vld_pipe_q.
    always_ff @(posedge clk) begin
`ifdef MUT_OUT_NO_FREEZE
        if (1'b1) begin
            sum_q <= sum4;
`else
        if (tick_en) begin
            sum_q <= sum4;
`endif
        end
    end

endmodule
