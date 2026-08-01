// tensor_pe — one weight-stationary MAC processing element of the 16x16
// systolic array (spec §2.2 / §4.6.1; unit top: tensor_array.sv, which
// carries the unit-level timing note).
//
// PE(k,j) holds B[k][j] in two slots (the spec's double-buffered weights).
// It consumes the west-edge activation, forwards it east one hop per cycle,
// adds its product into the north partial sum, and forwards the sum south.
// The tile-boundary token travels with the activation wavefront; the PE
// toggles its read slot as the token passes (the spec's "diagonal wavefront"
// flip), with the token's own cycle already reading the new slot.
//
// THE PARTIAL SUM IS 20 BITS, NOT 32. The array emits the raw tile product
// (no cross-tile accumulation — that is TMEM's read-modify-write), so every
// sum on the grid is a dot product of at most TENSOR_ARRAY_DIM signed INT8
// products and is bounded by DIM * 16384 = 2^18. Signed 20 bits
// (TENSOR_ARRAY_PSUM_W = 2*ACT_W + $clog2(DIM), derived in tensor_pkg) holds
// that with a bit to spare, including the all-(-128)x(-128) corner that
// signed 19 misses by one count. The 16-bit product is sign-extended to
// PSUM_W into the adder; the array's exit sign-extends to INT32.
//
// The multiply is a 3-stage pipeline (spec §4.6.1's `tensor_mac_pipeline_depth
// = 3`; fit assertion in rtl/synth/probes/tensor_array/): prim_mult8_s_p2's
// DSP input/output registers plus a fabric product re-register (prod_r_q)
// placed next to the adder. A 2-stage form alone misses the slow-corner SDC
// by -0.243 ns (DSP out-reg -> ~2.7 ns route to a far-placed adder LAB +
// ~1.0 ns DSP-vs-LAB clock skew + the psum carry chain, all in one cycle);
// the third stage splits the route+skew penalty from the carry chain and
// closes all four corners at +0.338 ns. Per-PE product latency act_in ->
// psum_q is 4 cycles (1 cycle for the unpipelined multiply-add plus 3 pipe
// stages). Row alignment is automatic: every PE carries the same pipe
// depth, so row k+1's product is ready exactly when row k's psum_q commits
// (both shift by the same depth) — no re-skew, no psum delay registers.
// Relative to a 2-stage multiply, the extra stage moves tile completion
// one cycle later. The absolute number is not stated here: it is a sum of
// terms tensor_array.sv owns (see its LAT provenance), and restating it
// would be a second place to keep in step.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement in any form survives the
// yosys default frontend (rtl_coding_standard.md § Imports, pinned
// empirically 2026-07-29).
module tensor_pe (
    input  logic                                              clk,
    input  logic                                              rst_n,

    // Global freeze (spec §4.6.1 frozen-unit contract): CE on every register.
    input  logic                                              tick_en,

    // Weight load (shared row-broadcast bus): latch w_data into slot
    // w_wr_sel when this PE's row enable fires.
    input  logic                                              w_en,
    input  logic                                              w_wr_sel,
    input  logic signed [tensor_pkg::TENSOR_ACT_W-1:0]        w_data,

    // West-edge activation + tile-boundary token (from skew or neighbor).
    input  logic signed [tensor_pkg::TENSOR_ACT_W-1:0]        act_in,
    input  logic                                              tok_in,

    // North-edge partial sum.
    input  logic signed [tensor_pkg::TENSOR_ARRAY_PSUM_W-1:0] psum_in,

    // East / south hop registers.
    output logic signed [tensor_pkg::TENSOR_ACT_W-1:0]        act_q,
    output logic                                              tok_q,
    output logic signed [tensor_pkg::TENSOR_ARRAY_PSUM_W-1:0] psum_q
);

    localparam int ACT_W  = tensor_pkg::TENSOR_ACT_W;
    localparam int PSUM_W = tensor_pkg::TENSOR_ARRAY_PSUM_W;

    // Read-slot select. Reset to 1 so the first tile's token flips it to
    // slot 0 (tensor_array resets wr_sel_q to 0, so tile n occupies slot
    // n % 2). Control state, so it is reset — unlike the datapath below.
    logic rd_sel_q;
    logic rd_sel;
    assign rd_sel = rd_sel_q ^ tok_in;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_sel_q <= 1'b1;
            tok_q    <= 1'b0;
        end else if (tick_en) begin
            rd_sel_q <= rd_sel;
            tok_q    <= tok_in;
        end
    end

    // no-reset: weight slots are datapath — their products are only
    // architecturally consumed under tensor_array's reset-qualified
    // out_row_valid_q pipeline.
    logic signed [ACT_W-1:0] w_slot_q [2];
    always_ff @(posedge clk) begin
        if (tick_en && w_en) begin
            w_slot_q[w_wr_sel] <= w_data;
        end
    end

    // 2-stage pipelined multiply: mux -> operand regs -> mult -> product reg
    // (prim_mult8_s_p2's DSP input/output register banks).
    logic signed [2*ACT_W-1:0] prod;
    prim_mult8_s_p2 u_mult (
        .clk(clk),
        .en (tick_en),
        .a  (act_in),
        .b  (w_slot_q[rd_sel]),
        .p  (prod)
    );

    // Stage 3: fabric product re-register between the DSP output register
    // and the adder (isolates the DSP-to-LAB route + clock skew from the
    // psum carry chain — see the module header for the measured why).
    // no-reset: datapath, qualified by the same valid pipe as the hop
    // registers below.
    logic signed [2*ACT_W-1:0] prod_r_q;
    always_ff @(posedge clk) begin
        if (tick_en) begin
            prod_r_q <= prod;
        end
    end

    // Sign-extension of the 16-bit product into the PSUM_W adder, via
    // replication + $signed(): the portable spelling — apostrophe size casts
    // are not in the verified multi-frontend subset (Quartus Lite is a
    // consumer).
    logic signed [PSUM_W-1:0] prod_ext;
    assign prod_ext = $signed({{(PSUM_W - 2*ACT_W){prod_r_q[2*ACT_W-1]}}, prod_r_q});

    // no-reset: hop registers are datapath qualified by the same valid pipe.
    // The add is a plain fabric adder (the prim rule covers only multiplies
    // >= 8x8); two's complement, and it cannot overflow PSUM_W (header).
    always_ff @(posedge clk) begin
        if (tick_en) begin
            act_q  <= act_in;
            psum_q <= psum_in + prod_ext;
        end
    end

endmodule
