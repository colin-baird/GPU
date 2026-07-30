// tensor_array — the 16x16 weight-stationary systolic array datapath
// (spec §2.2 / §4.6.1), standard column-to-column dataflow: activations hop
// PE-to-PE across columns, partial sums hop down rows, nearest-neighbor
// links only.
//
// TIMING (renegotiated 2026-07-30, adopted 2026-07-30 — sim and spec MATCH
// this unit; the former S+48-vs-S+33 DIVERGENCE note is retired): the
// standard systolic traversal costs 2*DIM = 32 cycles of hop registers, plus
// the fit-proven 3-stage MAC pipeline in every tensor_pe (prim_mult8_s_p2 +
// a fabric product re-register — a rigid +3 feed-forward shift, not a
// per-row compounding one; see tensor_pe.sv). Activation-row entry to
// output-row commit is therefore LAT = 2*DIM + 3 = 35 cycles, and a tile
// completes at S + DIM + LAT = S+51 (S = weight stream start) — exactly the
// architectural numbers pinned in spec §4.6.1 and modelled by the sim's
// TensorUnit::compute_completion().
// Steady-state throughput is unaffected: 16-cycle tile cadence, bubble-free
// back-to-back via the double-buffered weights.
//
// Boundary contract (the future tensor orchestrator drives this):
//   - Weight beats: runs of exactly DIM consecutive valid cycles, rows
//     0..15 of B in order; byte j of beat k is B[k][j]. Consecutive tiles'
//     weight runs may abut (16-cycle cadence) but never overlap.
//   - Activation beats: runs of exactly DIM, rows 0..15 of A in order,
//     starting exactly 1 cycle after the paired weight run's first beat;
//     byte k of beat i is A[i][k].
//   - Output rows: out_row_valid_q with idx i and C[i][j] at
//     out_row_data_q[32*j +: 32], exactly 2*DIM cycles after row i's
//     activation beat. This is the RAW product tile (C = A·B, no
//     accumulation) — accumulating into TMEM is the downstream unit's job,
//     matching the sim oracle execute_tmma_tile().
//   - stall: combinational backward freeze (the orchestrator's global
//     writeback-stall); every register CE-gates on it, and the producer
//     freezes its streams the same cycle.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement in any form survives the
// yosys default frontend (rtl_coding_standard.md § Imports, pinned
// empirically 2026-07-29).
module tensor_array (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // Weight stream in (REGISTERED forward from the future staging buffer).
    input  logic                                       w_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]     w_row_data_q,

    // Activation stream in (REGISTERED forward).
    input  logic                                       a_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]     a_row_data_q,

    // Output rows (REGISTERED forward): one INT32x16 row per cycle.
    output logic                                       out_row_valid_q,
    output logic [3:0]                                 out_row_idx_q,
    output logic                                       out_row_last_q,
    output logic [tensor_pkg::TENSOR_OUT_ROW_BITS-1:0] out_row_data_q,

    // Backward control (COMBINATIONAL: producer = the future orchestrator's
    // writeback-stall freeze; consumer = every register in this unit).
    input  logic                                       stall
);

    localparam int DIM      = tensor_pkg::TENSOR_ARRAY_DIM;
    localparam int ACT_W    = tensor_pkg::TENSOR_ACT_W;
    localparam int ACC_W    = tensor_pkg::TENSOR_ACC_W;
    // tensor_pe's 3-stage MAC pipeline (prim_mult8_s_p2 + fabric product
    // re-register); see the module header timing note.
    localparam int MAC_PIPE = 3;
    localparam int LAT      = 2 * DIM + MAC_PIPE;  // activation entry -> commit

    logic tick_en;
    assign tick_en = !stall;

    // ---- stream sequencing ------------------------------------------------
    // 4-bit counters are sized by DIM == 16 (fixed in v1 by the sim config).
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

    // One-hot-or-none per-row weight latch enables — the spec's shared
    // weight bus with per-row enables, decoded from the beat counter.
    logic [DIM-1:0] w_row_en;
    always_comb begin
        w_row_en = '0;
        if (w_row_valid_q) begin
            w_row_en[w_cnt_q] = 1'b1;
        end
    end

    // Tile-boundary token: marks each tile's activation row 0 and rides the
    // skew + hop path, flipping each PE's read slot as it passes.
    logic tok_inject;
    assign tok_inject = a_row_valid_q && (a_cnt_q == 4'd0);

    // ---- PE grid fabric ---------------------------------------------------
    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gk;
    genvar gj;
    logic signed [ACT_W-1:0] act_grid  [DIM][DIM+1];
    logic                    tok_grid  [DIM][DIM+1];
    logic signed [ACC_W-1:0] psum_grid [DIM+1][DIM];

    // Input skew triangle: row k's {token, activation byte k} delayed k
    // cycles, entering PE(k, 0) at (beat cycle) + k.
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

    // North edge: the array emits the raw product tile, so row 0 seeds zero.
    generate
    for (gj = 0; gj < DIM; gj++) begin : g_north
        assign psum_grid[0][gj] = '0;
    end
    endgenerate

    // Weight bus byte per column.
    logic signed [ACT_W-1:0] w_byte [DIM];
    generate
    for (gj = 0; gj < DIM; gj++) begin : g_wbyte
        assign w_byte[gj] = w_row_data_q[gj*ACT_W +: ACT_W];
    end
    endgenerate

    generate
    for (gk = 0; gk < DIM; gk++) begin : g_row
        for (gj = 0; gj < DIM; gj++) begin : g_col
            tensor_pe u_pe (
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
    // Column j finishes 15 - j cycles before column 15; the de-skew
    // triangle re-aligns all 16 columns into one committed row.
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

    // Reset-qualified valid pipeline — THE qualifier for every no-reset
    // datapath register in this unit (and in pipe_delay / tensor_pe).
    logic [LAT-1:0] vld_pipe_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            vld_pipe_q <= '0;
        end else if (tick_en) begin
            vld_pipe_q <= {vld_pipe_q[LAT-2:0], a_row_valid_q};
        end
    end
    assign out_row_valid_q = vld_pipe_q[LAT-1];

    // Row index / last flag ride a matching pipe (no-reset: qualified by
    // out_row_valid_q).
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

    // East-edge terminations: the last column's forwarded activation/token
    // hops have no consumer by design (Quartus trims them); the reduction
    // exists only so the unused-signal lint stays precise about intent.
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
