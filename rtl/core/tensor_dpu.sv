// tensor_dpu — one dot-product unit: DIM multipliers on a broadcast activation row and a
// stationary weight column, summed by a pipelined adder tree.
//
// Spec: §2.2, §4.6.1. No sim counterpart: tensor_array.sv is the unit top.
// Ports:
//   tick_en, w_commit  freeze replica (every register) and weight capture (tap k takes byte k
//                      of w_col on a tick_en edge).
//   a_row  from the parent's input-stage flops; w_col  combinational, B[k][j] in byte k.
//   sum_q  REGISTERED: the dot product, MAC_PIPE + SUM_PIPE edges after a_row.
// Limits: DIM = 16; 1 <= TENSOR_SUM_PIPE <= 4. A rank closes adder level l (1..4) when
// floor(l * SUM_PIPE / 4) > floor((l - 1) * SUM_PIPE / 4), so level 4 always does.
// Invariants:
//   1. Level l is 2*ACT_W + l signed bits, the bound of a sum of 2^l INT8 products.
//   2. Every tap has the same depth, so one row's products meet in one tree pass.
module tensor_dpu (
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
            .en  (tick_en),
            .b_en(w_commit),
            .a   (a_row[gk*ACT_W +: ACT_W]),
            .b   (w_col[gk*ACT_W +: ACT_W]),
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
        assign sum1[gn*W1 +: W1] = {prod[(2*gn+1)*PROD_W-1], prod[2*gn*PROD_W +: PROD_W]}
                                 + {prod[(2*gn+2)*PROD_W-1], prod[(2*gn+1)*PROD_W +: PROD_W]};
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
    assign sum4 = {lvl3[W3-1], lvl3[0 +: W3]} + {lvl3[2*W3-1], lvl3[W3 +: W3]};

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
            if (tick_en) begin
                lvl2_q <= sum2;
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
        if (tick_en) begin
            sum_q <= sum4;
        end
    end

endmodule
