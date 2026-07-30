// synth_probe_tensor_array_pipe — EXPERIMENT copy of tensor_array with the
// 3-stage-pipelined MAC PE (synth_probe_tensor_pe_pipe / prim_mult8_s_p2 +
// fabric product re-register), for the 150 MHz timing-recovery fit probe.
// Synthesis-only; NOT a shipped unit — if the probe closes timing, the
// pipeline folds into tensor_pe/tensor_array under the user-owned
// S+48/S+33 renegotiation -- COMPLETED 2026-07-30, sim and spec now pin
// S+51 (tensor_array.sv timing note) -- and this copy
// is deleted.
//
// Identical to tensor_array except: the PE instance, and LAT = 2*DIM + 3
// (the three extra MAC pipe stages; entry -> commit 32 -> 35, tile
// completion S+48 -> S+51; 16-cycle cadence and bubble-free back-to-back
// unchanged).
module synth_probe_tensor_array_pipe (
    input  logic                                       clk,
    input  logic                                       rst_n,

    input  logic                                       w_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]     w_row_data_q,

    input  logic                                       a_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]     a_row_data_q,

    output logic                                       out_row_valid_q,
    output logic [3:0]                                 out_row_idx_q,
    output logic                                       out_row_last_q,
    output logic [tensor_pkg::TENSOR_OUT_ROW_BITS-1:0] out_row_data_q,

    input  logic                                       stall
);

    localparam int DIM   = tensor_pkg::TENSOR_ARRAY_DIM;
    localparam int ACT_W = tensor_pkg::TENSOR_ACT_W;
    localparam int ACC_W = tensor_pkg::TENSOR_ACC_W;
    localparam int LAT   = 2 * DIM + 3;  // activation entry -> commit

    logic tick_en;
    assign tick_en = !stall;

    // ---- stream sequencing ------------------------------------------------
    logic [3:0] w_cnt_q;
    logic       wr_sel_q;
    logic [3:0] a_cnt_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w_cnt_q  <= '0;
            wr_sel_q <= 1'b0;
            a_cnt_q  <= '0;
        end else if (tick_en) begin
            if (w_row_valid_q) begin
                w_cnt_q <= w_cnt_q + 4'd1;
                if (w_cnt_q == 4'd15) begin
                    wr_sel_q <= !wr_sel_q;
                end
            end
            if (a_row_valid_q) begin
                a_cnt_q <= a_cnt_q + 4'd1;
            end
        end
    end

    logic [DIM-1:0] w_row_en;
    always_comb begin
        w_row_en = '0;
        if (w_row_valid_q) begin
            w_row_en[w_cnt_q] = 1'b1;
        end
    end

    logic tok_inject;
    assign tok_inject = a_row_valid_q && (a_cnt_q == 4'd0);

    // ---- PE grid fabric ---------------------------------------------------
    genvar gk;
    genvar gj;
    logic signed [ACT_W-1:0] act_grid  [DIM][DIM+1];
    logic                    tok_grid  [DIM][DIM+1];
    logic signed [ACC_W-1:0] psum_grid [DIM+1][DIM];

    generate
    for (gk = 0; gk < DIM; gk++) begin : g_skew
        logic [ACT_W:0] skew_in;
        logic [ACT_W:0] skew_out;
        assign skew_in = {tok_inject, a_row_data_q[gk*ACT_W +: ACT_W]};
        pipe_delay #(
            .WIDTH(ACT_W + 1),
            .DEPTH(gk)
        ) u_skew (
            .clk(clk),
            .en (tick_en),
            .d  (skew_in),
            .q  (skew_out)
        );
        assign act_grid[gk][0] = skew_out[ACT_W-1:0];
        assign tok_grid[gk][0] = skew_out[ACT_W];
    end
    endgenerate

    generate
    for (gj = 0; gj < DIM; gj++) begin : g_north
        assign psum_grid[0][gj] = '0;
    end
    endgenerate

    logic signed [ACT_W-1:0] w_byte [DIM];
    generate
    for (gj = 0; gj < DIM; gj++) begin : g_wbyte
        assign w_byte[gj] = w_row_data_q[gj*ACT_W +: ACT_W];
    end
    endgenerate

    generate
    for (gk = 0; gk < DIM; gk++) begin : g_row
        for (gj = 0; gj < DIM; gj++) begin : g_col
            synth_probe_tensor_pe_pipe u_pe (
                .clk     (clk),
                .rst_n   (rst_n),
                .tick_en (tick_en),
                .w_en    (w_row_en[gk]),
                .w_wr_sel(wr_sel_q),
                .w_data  (w_byte[gj]),
                .act_in  (act_grid[gk][gj]),
                .tok_in  (tok_grid[gk][gj]),
                .psum_in (psum_grid[gk][gj]),
                .act_q   (act_grid[gk][gj + 1]),
                .tok_q   (tok_grid[gk][gj + 1]),
                .psum_q  (psum_grid[gk + 1][gj])
            );
        end
    end
    endgenerate

    // ---- output de-skew + commit stage -----------------------------------
    logic [tensor_pkg::TENSOR_OUT_ROW_BITS-1:0] out_row_data_d;
    generate
    for (gj = 0; gj < DIM; gj++) begin : g_deskew
        logic [ACC_W-1:0] deskew_out;
        pipe_delay #(
            .WIDTH(ACC_W),
            .DEPTH(DIM - 1 - gj)
        ) u_deskew (
            .clk(clk),
            .en (tick_en),
            .d  (psum_grid[DIM][gj]),
            .q  (deskew_out)
        );
        assign out_row_data_d[gj*ACC_W +: ACC_W] = deskew_out;
    end
    endgenerate

    // no-reset: committed data is qualified by out_row_valid_q below.
    always_ff @(posedge clk) begin
        if (tick_en) begin
            out_row_data_q <= out_row_data_d;
        end
    end

    logic [LAT-1:0] vld_pipe_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            vld_pipe_q <= '0;
        end else if (tick_en) begin
            vld_pipe_q <= {vld_pipe_q[LAT-2:0], a_row_valid_q};
        end
    end
    assign out_row_valid_q = vld_pipe_q[LAT-1];

    logic [4:0] meta_out;
    pipe_delay #(
        .WIDTH(5),
        .DEPTH(LAT)
    ) u_meta (
        .clk(clk),
        .en (tick_en),
        .d  ({(a_cnt_q == 4'd15), a_cnt_q}),
        .q  (meta_out)
    );
    assign out_row_idx_q  = meta_out[3:0];
    assign out_row_last_q = meta_out[4];

    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_east;
    /* verilator lint_on UNUSEDSIGNAL */
    always_comb begin
        unused_east = 1'b0;
        for (int k = 0; k < DIM; k++) begin
            unused_east ^= tok_grid[k][DIM] ^ (^act_grid[k][DIM]);
        end
    end

endmodule
