// tensor_array — the DIM x DIM weight-stationary systolic array datapath: activations hop
// east across columns, partial sums hop south down rows, nearest-neighbour links only.
//
// Spec: §2.2, §4.6.1, §4.7.
// Sim mirror: functional execute_tmma_tile() (sim/src/functional/alu.cpp) for the values;
// TensorUnit::array_latency() (sim/src/timing/tensor_unit.cpp) for the latency, where the
// tensor_array_input_stage_depth knob is the IN_STAGE term.
//
// Latency: tensor_pkg::TENSOR_ARRAY_LAT = 2*DIM (traversal) + TENSOR_MAC_PIPE (tensor_pe's
// MAC pipeline) + TENSOR_ARRAY_IN_STAGE (the beat-bus input register below). A TMMA's last
// write is presented at S + tensor_pkg::TENSOR_TMMA_LAT (S = weight-run start). None of the
// terms changes the DIM-cycle tile cadence.
//
// Ports:
//   w_row_*, a_row_*  REGISTERED forward from tensor_seq (tensor_stage's read-out flops).
//     Weight beats: runs of exactly DIM consecutive cycles, rows 0..DIM-1 of B in order,
//     byte j of beat k = B[k][j]; consecutive runs may abut, never overlap. Activation
//     beats: runs of exactly DIM, rows of A in order, starting exactly one cycle after the
//     paired weight run's first beat; byte k of beat i = A[i][k].
//   out_row_*  REGISTERED forward to tensor_mem's accumulate port: row i of the raw product
//     C = A·B (no accumulation; TMEM does the +=), lane j a signed PSUM_W-bit value at
//     out_row_data_q[PSUM_W*j +: PSUM_W], TENSOR_ARRAY_LAT cycles after row i's activation
//     beat is presented. Held high across a frozen cycle.
//   stall  REGISTERED backward global writeback-stall freeze (§4.7), high on the frozen
//     cycle; DIM identical replicas. Bit k gates PE row k; bit 0 also gates every other
//     register in this unit. The producer freezes its streams on the same cycle.
//
// Invariants:
//   1. Every grid value fits TENSOR_ARRAY_PSUM_W = 2*ACT_W + $clog2(DIM) signed bits: a sum
//      is a dot product of at most DIM INT8 products, |sum| <= DIM * 2^14 = 2^18 for DIM=16.
//   2. The INT32 TMEM contract is a lossless per-lane sign-extension in tensor_core_cluster.
//   3. The input stage is uniform on both buses, so the +1 weight-to-activation offset and
//      the boundary contract above hold unchanged at the ports.
//   4. All no-reset datapath registers here, in pipe_delay and in tensor_pe are qualified by
//      vld_pipe_q.
//   5. DIM is a power of two: the stream counters are $clog2(DIM) bits and wrap at DIM.
//
// Package references are fully qualified in the port list and aliased via localparam in the
// body; no import form survives the yosys default frontend (rtl_coding_standard.md § Imports).
module tensor_array (
    input  logic                                             clk,
    input  logic                                             rst_n,

    // Weight stream in (REGISTERED forward from tensor_seq).
    input  logic                                             w_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]           w_row_data_q,

    // Activation stream in (REGISTERED forward from tensor_seq).
    input  logic                                             a_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]           a_row_data_q,

    // Output rows (REGISTERED forward): one row of DIM signed PSUM_W-bit lanes per cycle.
    output logic                                             out_row_valid_q,
    output logic [$clog2(tensor_pkg::TENSOR_ARRAY_DIM)-1:0]  out_row_idx_q,
    output logic                                             out_row_last_q,
    output logic [tensor_pkg::TENSOR_ARRAY_OUT_ROW_BITS-1:0] out_row_data_q,

    // Global freeze (REGISTERED backward), high on the frozen cycle; one replica per PE row.
    input  logic [tensor_pkg::TENSOR_ARRAY_DIM-1:0]          stall
);

    localparam int DIM      = tensor_pkg::TENSOR_ARRAY_DIM;
    localparam int ACT_W    = tensor_pkg::TENSOR_ACT_W;
    localparam int PSUM_W   = tensor_pkg::TENSOR_ARRAY_PSUM_W;
    localparam int IN_STAGE = tensor_pkg::TENSOR_ARRAY_IN_STAGE;
    // Port-to-commit latency, and CORE_LAT, the part behind the input register that sizes
    // every internal pipe.
    localparam int LAT      = tensor_pkg::TENSOR_ARRAY_LAT;
    localparam int CORE_LAT = LAT - IN_STAGE;      // 2 * DIM + TENSOR_MAC_PIPE

    // The array's own ranks take replica 0; PE row k takes replica k.
    logic tick_en;
    assign tick_en = !stall[0];

    logic [DIM-1:0] tick_en_row;
    assign tick_en_row = ~stall;

    // ---- beat-bus input registers (TENSOR_ARRAY_IN_STAGE) --------------------
    // Timing-driven: the cross-module hop ends at the array's edge, so the DIM-wide
    // weight-enable decode and skew triangle start from flops placed with the array.
    logic                                   w_in_valid_q;
    logic [tensor_pkg::TENSOR_ROW_BITS-1:0] w_in_data_q;
    logic                                   a_in_valid_q;
    logic [tensor_pkg::TENSOR_ROW_BITS-1:0] a_in_data_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w_in_valid_q <= 1'b0;
            a_in_valid_q <= 1'b0;
        end else if (tick_en) begin
            w_in_valid_q <= w_row_valid_q;
            a_in_valid_q <= a_row_valid_q;
        end
    end

    // no-reset: each bus's payload is only consumed under its own valid
    // (w_in_valid_q / a_in_valid_q, both reset above).
    always_ff @(posedge clk) begin
        if (tick_en) begin
            if (w_row_valid_q) begin
                w_in_data_q <= w_row_data_q;
            end
            if (a_row_valid_q) begin
                a_in_data_q <= a_row_data_q;
            end
        end
    end

    // ---- stream sequencing ------------------------------------------------
    localparam int               CNT_W    = $clog2(DIM);
    localparam logic [CNT_W-1:0] CNT_ONE  = CNT_W'(1);
    localparam logic [CNT_W-1:0] CNT_LAST = CNT_W'(DIM - 1);

    // Elaboration guard: the counters wrap at DIM.
    localparam int BAD_DIM = (DIM < 2 || (1 << CNT_W) != DIM) ? 1 : 0;
    generate
    if (BAD_DIM != 0) begin : g_dim_guard
        tensor_array_dim_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    endgenerate

    logic [CNT_W-1:0] w_cnt_q;
    logic             wr_sel_q;
    logic [CNT_W-1:0] a_cnt_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w_cnt_q  <= '0;
            wr_sel_q <= 1'b0;
            a_cnt_q  <= '0;
        end else if (tick_en) begin
            if (w_in_valid_q) begin
                w_cnt_q <= w_cnt_q + CNT_ONE;
                if (w_cnt_q == CNT_LAST) begin
                    wr_sel_q <= !wr_sel_q;
                end
            end
            if (a_in_valid_q) begin
                a_cnt_q <= a_cnt_q + CNT_ONE;
            end
        end
    end

    // One-hot-or-none per-row weight latch enables — the spec's shared
    // weight bus with per-row enables, decoded from the beat counter.
    logic [DIM-1:0] w_row_en;
    always_comb begin
        w_row_en = '0;
        if (w_in_valid_q) begin
            w_row_en[w_cnt_q] = 1'b1;
        end
    end

    // Tile-boundary token: marks each tile's activation row 0 and rides the
    // skew + hop path, flipping each PE's read slot as it passes.
    logic tok_inject;
    assign tok_inject = a_in_valid_q && (a_cnt_q == '0);

    // ---- PE grid fabric ---------------------------------------------------
    // genvars declared outside the loop headers (rtl_coding_standard.md, frontend subset).
    genvar gk;
    genvar gj;
    logic signed [ACT_W-1:0]  act_grid  [DIM][DIM+1];
    logic                     tok_grid  [DIM][DIM+1];
    logic signed [PSUM_W-1:0] psum_grid [DIM+1][DIM];

    // Input skew triangle: row k's {token, activation byte k} delayed k
    // cycles, entering PE(k, 0) at (beat cycle) + k.
    generate
    for (gk = 0; gk < DIM; gk++) begin : g_skew
        logic [ACT_W:0] skew_in;
        logic [ACT_W:0] skew_out;
        assign skew_in = {tok_inject, a_in_data_q[gk*ACT_W +: ACT_W]};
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
        assign w_byte[gj] = w_in_data_q[gj*ACT_W +: ACT_W];
    end
    endgenerate

    generate
    for (gk = 0; gk < DIM; gk++) begin : g_row
        for (gj = 0; gj < DIM; gj++) begin : g_col
            tensor_pe u_pe (
                .clk     (clk),
                .rst_n   (rst_n),
                .tick_en (tick_en_row[gk]),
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
    // Column j finishes DIM-1-j cycles before the last column; the de-skew triangle
    // re-aligns all DIM columns into one committed row.
    logic [tensor_pkg::TENSOR_ARRAY_OUT_ROW_BITS-1:0] out_row_data_d;
    generate
    for (gj = 0; gj < DIM; gj++) begin : g_deskew
        logic [PSUM_W-1:0] deskew_out;
        pipe_delay #(
            .WIDTH(PSUM_W),
            .DEPTH(DIM - 1 - gj)
        ) u_deskew (
            .clk(clk),
            .en (tick_en),
            .d  (psum_grid[DIM][gj]),
            .q  (deskew_out)
        );
        assign out_row_data_d[gj*PSUM_W +: PSUM_W] = deskew_out;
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
    logic [CORE_LAT-1:0] vld_pipe_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            vld_pipe_q <= '0;
        end else if (tick_en) begin
            vld_pipe_q <= {vld_pipe_q[CORE_LAT-2:0], a_in_valid_q};
        end
    end
    assign out_row_valid_q = vld_pipe_q[CORE_LAT-1];

    // Row index / last flag ride a matching pipe (no-reset: qualified by
    // out_row_valid_q).
    logic [CNT_W:0] meta_out;
    pipe_delay #(
        .WIDTH(CNT_W + 1),
        .DEPTH(CORE_LAT)
    ) u_meta (
        .clk(clk),
        .en (tick_en),
        .d  ({(a_cnt_q == CNT_LAST), a_cnt_q}),
        .q  (meta_out)
    );
    assign out_row_idx_q  = meta_out[CNT_W-1:0];
    assign out_row_last_q = meta_out[CNT_W];

    // East-edge terminations: the last column's forwarded activation/token hops have no
    // consumer by design (trimmed in synthesis); the reduction keeps the unused-signal
    // lint precise about intent.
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
