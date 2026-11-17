// tensor_pe — one weight-stationary MAC processing element of the systolic array.
//
// Spec: §2.2, §4.6.1. No sim counterpart: the sim models the array by its latency
// (tensor_pkg::TENSOR_ARRAY_LAT); tensor_array.sv is the unit top.
// Ports:
//   weight load  w_en / w_wr_sel / w_data, broadcast per row: latch w_data into slot w_wr_sel.
//   west edge    act_in, tok_in from the skew or the west neighbour; act_q / tok_q hop east.
//   north edge   psum_in from the north neighbour; psum_q hops south.
//   tick_en      the global freeze: clock enable on every register.
// Invariants:
//   1. PE(k,j) holds B[k][j] in two slots (spec double-buffered weights); the read slot
//      toggles as the tile-boundary token passes, and the token's own cycle reads the new slot.
//   2. act_in -> psum_q is tensor_pkg::TENSOR_MAC_PIPE + 1 cycles in every PE, so row k+1's
//      product is ready exactly when row k's psum_q commits and no re-skew register exists.
//   3. psum never overflows TENSOR_ARRAY_PSUM_W (tensor_pkg derives the bound).
module tensor_pe (
    input  logic                                              clk,
    input  logic                                              rst_n,

    // Global freeze (spec §4.6.1): clock enable on every register.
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

    // Read-slot select. Resets to 1 so the first tile's token flips it to slot 0, matching
    // tensor_array's wr_sel_q reset (tile n occupies slot n % 2).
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

    // Stages 1-2: prim_mult8_s_p2's operand and product registers.
    logic signed [2*ACT_W-1:0] prod;
    prim_mult8_s_p2 u_mult (
        .clk(clk),
        .en (tick_en),
        .a  (act_in),
        .b  (w_slot_q[rd_sel]),
        .p  (prod)
    );

    // Stage 3: product re-register beside the adder; timing-driven split of the multiplier
    // route from the psum carry chain.
    // no-reset: datapath, qualified by the same valid pipe as the hop
    // registers below.
    logic signed [2*ACT_W-1:0] prod_r_q;
    always_ff @(posedge clk) begin
        if (tick_en) begin
            prod_r_q <= prod;
        end
    end

    // Sign-extend the product to PSUM_W by replication: apostrophe size casts are outside
    // the multi-frontend subset.
    logic signed [PSUM_W-1:0] prod_ext;
    assign prod_ext = $signed({{(PSUM_W - 2*ACT_W){prod_r_q[2*ACT_W-1]}}, prod_r_q});

    // no-reset: hop registers are datapath qualified by the same valid pipe.
    // A plain fabric adder: the wrapper rule covers multiplies only.
    always_ff @(posedge clk) begin
        if (tick_en) begin
            act_q  <= act_in;
            psum_q <= psum_in + prod_ext;
        end
    end

endmodule
