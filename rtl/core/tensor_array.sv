// tensor_array — the 16x16 weight-stationary systolic array datapath
// (spec §2.2 / §4.6.1), standard column-to-column dataflow: activations hop
// PE-to-PE across columns, partial sums hop down rows, nearest-neighbor
// links only.
//
// TIMING — PROVENANCE OF LAT. Port-to-commit latency is the sum of three
// independent terms, each with its own cause:
//
//   2*DIM = 32   systolic traversal: an activation hops across DIM columns
//                while its partial sum hops down DIM rows (hop registers).
//   MAC_PIPE = 3 the 3-stage MAC pipeline in every tensor_pe
//                (prim_mult8_s_p2 + a fabric product re-register) — a rigid
//                feed-forward shift, not a per-row compounding one
//                (tensor_pe.sv).
//   IN_STAGE = 1 the BEAT-BUS INPUT REGISTER at this module's edge (below).
//
// LAT = 2*DIM + MAC_PIPE + IN_STAGE = 36, and a tile completes at
// S + DIM + LAT + TMEM_RMW_PIPE = S+55 (S = weight stream start). All three
// terms live in tensor_pkg; nothing in the cluster carries a literal.
// Steady-state throughput is unaffected by any of them: 16-cycle tile
// cadence, bubble-free back-to-back via the double-buffered weights.
//
// ---------------------------------------------------------------------
// THE DATAPATH IS 20 BITS WIDE, THE EXIT IS INT32
//
// Because the array emits the RAW tile product (C = A·B; the cross-tile `+=`
// is TMEM's read-modify-write), every partial sum on the grid is a dot
// product of at most DIM signed INT8 products and is bounded by
// DIM * 16384 = 2^18 — reached exactly by an all-(-128)x(-128) column.
// TENSOR_ARRAY_PSUM_W = 2*ACT_W + $clog2(DIM) = 20 signed bits holds that
// (signed 19 misses the corner by one count), so the north injection, all 256
// PE psum registers, the de-skew triangle and the output row capture are all
// 20 bits wide, and out_row_data_q carries DIM 20-bit lanes.
//
// The widening to the INT32 TMEM contract is a lossless per-lane
// sign-extension done as pure wiring at the array->tensor_mem edge in
// tensor_core_cluster.sv — no register in this unit is wider than the values
// it can hold, and no tile value is representable in INT32 but not here.
//
// ---------------------------------------------------------------------
// THE BEAT-BUS INPUT REGISTER (THE IN_STAGE TERM OF TENSOR_ARRAY_LAT)
//
// One register stage on each beat bus at this module's edge. It is the
// TENSOR_ARRAY_IN_STAGE term of TENSOR_ARRAY_LAT, so every TMMA completes at
// S+55; the timing model carries the same stage
// (tensor_array_input_stage_depth, default 1) and computes the same cycle.
//
// The stage exists for a placement reason, not a logical one. The operand
// beats arrive from tensor_stage's read-out flops — fabric registers placed
// with an 8 Kb buffer — and fan out DIM-wide to PEs that the fitter pins to
// the DSP columns. Standalone, that register-to-PE hop closes with margin
// (probe P4: +0.338 ns); in the cluster the two endpoints are pulled apart
// by everything else competing for placement, and the hop was measured at
// -1.497 ns (probe P10). Quartus Lite offers no floorplan control, so the
// remedy is structural: with the edge flop here, the cross-module hop
// terminates at the array's own boundary and the DIM-wide broadcast runs
// entirely inside the array's placement domain — exactly the topology P4
// measures.
//
// The term composes cleanly because it is UNIFORM and SCHEDULE-SHAPE-
// PRESERVING. Both buses take the same one stage, so their +1 relative
// offset is untouched and the array's boundary contract below is unchanged
// when read at the port. Everything that chains on a COMPLETION carries the
// term exactly once (a move after a TMMA, a TMMA after a move, the
// TMEMZ/TMEMLD interleave bubbles); everything that chains on the CADENCE
// never sees it (the DIM-cycle back-to-back tile rate, both beat-run
// lengths, the read-out lead, the descriptor cycle's offset from S). It is
// one additive term shared by every TMMA, so no two events swap order and no
// window narrows.
//
// Boundary contract (the tensor orchestrator drives this; unchanged by the
// input stage, because it is stated at the PORT):
//   - Weight beats: runs of exactly DIM consecutive valid cycles, rows
//     0..15 of B in order; byte j of beat k is B[k][j]. Consecutive tiles'
//     weight runs may abut (16-cycle cadence) but never overlap.
//   - Activation beats: runs of exactly DIM, rows 0..15 of A in order,
//     starting exactly 1 cycle after the paired weight run's first beat;
//     byte k of beat i is A[i][k].
//   - Output rows: out_row_valid_q with idx i and C[i][j] as a signed 20-bit
//     value at out_row_data_q[TENSOR_ARRAY_PSUM_W*j +: TENSOR_ARRAY_PSUM_W],
//     exactly TENSOR_ARRAY_LAT cycles after row i's activation beat is
//     presented. This is the RAW product tile (C = A·B, no accumulation) —
//     accumulating into TMEM is the downstream unit's job, matching the sim
//     oracle execute_tmma_tile().
//   - stall: REGISTERED backward freeze (the arbiter's registered
//     writeback-stall, routed through the orchestrator, high on the frozen
//     cycle itself); every register CE-gates on it, and the producer freezes
//     its streams the same cycle. It arrives as DIM identical replicas, one
//     per PE row: the grid is the largest clock-enable load in the design, and
//     a row's worth of PEs is the size class the fabric routes from a single
//     driver. Every replica carries the same bit on every cycle, so the split
//     is physical only — bit k gates row k's PEs and bit 0 gates the array's
//     own ranks (the beat-bus input registers, the skew and de-skew triangles,
//     the valid pipeline, the metadata pipe and the commit rank).
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement in any form survives the
// yosys default frontend (rtl_coding_standard.md § Imports, pinned
// empirically 2026-07-29).
module tensor_array (
    input  logic                                             clk,
    input  logic                                             rst_n,

    // Weight stream in (REGISTERED forward from the future staging buffer).
    input  logic                                             w_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]           w_row_data_q,

    // Activation stream in (REGISTERED forward).
    input  logic                                             a_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]           a_row_data_q,

    // Output rows (REGISTERED forward): one row of DIM signed 20-bit lanes
    // per cycle (see the header's width note).
    output logic                                             out_row_valid_q,
    output logic [3:0]                                       out_row_idx_q,
    output logic                                             out_row_last_q,
    output logic [tensor_pkg::TENSOR_ARRAY_OUT_ROW_BITS-1:0] out_row_data_q,

    // Backward control (REGISTERED backward: producer = the writeback
    // arbiter's registered stall, routed through the orchestrator; asserted
    // = "this cycle is frozen", consumer = every register in this unit). One
    // replica per PE row, all carrying the same bit (header).
    input  logic [tensor_pkg::TENSOR_ARRAY_DIM-1:0]          stall
);

    localparam int DIM      = tensor_pkg::TENSOR_ARRAY_DIM;
    localparam int ACT_W    = tensor_pkg::TENSOR_ACT_W;
    localparam int PSUM_W   = tensor_pkg::TENSOR_ARRAY_PSUM_W;
    // tensor_pe's 3-stage MAC pipeline (prim_mult8_s_p2 + fabric product
    // re-register); see the module header timing note.
    // MAC_PIPE is no longer aliased here: it is one of LAT's provenance terms
    // (see the header) but the array now takes LAT itself from the package
    // rather than re-deriving it, so nothing in this body reads it.
    localparam int IN_STAGE = tensor_pkg::TENSOR_ARRAY_IN_STAGE;
    // Port-to-commit latency, and the part of it that lies BEHIND the input
    // register. Every internal pipe below is sized in CORE_LAT; the input
    // stage supplies the remaining term.
    localparam int LAT      = tensor_pkg::TENSOR_ARRAY_LAT;
    localparam int CORE_LAT = LAT - IN_STAGE;      // 2 * DIM + MAC_PIPE

    // The array's own ranks take replica 0; the PE grid takes one replica per
    // row (header).
    logic tick_en;
    assign tick_en = !stall[0];

    logic [DIM-1:0] tick_en_row;
    assign tick_en_row = ~stall;

    // ---- beat-bus input registers -----------------------------------------
    // The array's edge register on both operand buses (see the header's
    // input-register note). Everything below reads the REGISTERED beats, so
    // the DIM-wide weight-enable decode and the skew triangle are driven from
    // flops that the fitter places with the array rather than from the
    // staging buffer's.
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
            if (w_in_valid_q) begin
                w_cnt_q <= w_cnt_q + 4'd1;
                if (w_cnt_q == 4'd15) begin
                    wr_sel_q <= !wr_sel_q;
                end
            end
            if (a_in_valid_q) begin
                a_cnt_q <= a_cnt_q + 4'd1;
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
    assign tok_inject = a_in_valid_q && (a_cnt_q == 4'd0);

    // ---- PE grid fabric ---------------------------------------------------
    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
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
    // Column j finishes 15 - j cycles before column 15; the de-skew
    // triangle re-aligns all 16 columns into one committed row.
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
    logic [4:0] meta_out;
    pipe_delay #(
        .WIDTH(5),
        .DEPTH(CORE_LAT)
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
