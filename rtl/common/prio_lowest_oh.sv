// prio_lowest_oh: the lowest set bit of a vector, as a one-hot; combinational, no state.
// No governing spec section; no sim counterpart.
//
//     out_oh[i] = in_vec[i] && (in_vec[i-1:0] == 0)
//
// Ports: in_vec and out_oh are COMBINATIONAL forward, same cycle.
// Parameters: WIDTH >= 1 (elaboration-guarded). Depth grows with WIDTH, so widening an instance
// is a timing decision.
//
// Invariants:
// 1. A zero input yields a zero output; callers test "anything set" with their own reduction.
// 2. Each output is its bit ANDed with a zero-test of the bits below: a tree, not a carry chain.
// 3. Callers keep one instance per mask rather than one behind a select, which would add the
//    select's delay in series ahead of the encode.
module prio_lowest_oh #(
    // Bits in the vector. Any width >= 1.
    parameter int unsigned WIDTH = 32
) (
    // The candidate vector (COMBINATIONAL forward).
    input  logic [WIDTH-1:0] in_vec,

    // Its lowest set bit, one-hot; all zero when `in_vec` is (COMBINATIONAL
    // forward, same cycle).
    output logic [WIDTH-1:0] out_oh
);

    // Static assert: WIDTH >= 1; a violation fails elaboration on the missing module's name.
    localparam int BAD_WIDTH = (WIDTH < 1) ? 1 : 0;
    generate
    if (BAD_WIDTH != 0) begin : g_width_guard
        prio_lowest_oh_width_must_be_at_least_one u_static_assert ();
    end
    endgenerate

    // genvar outside the loop header, in an explicit generate region:
    // rtl_coding_standard.md § The subset is pinned empirically.
    genvar gi;

    generate
    for (gi = 0; gi < WIDTH; gi++) begin : g_bit
        if (gi == 0) begin : g_first
            assign out_oh[gi] = in_vec[0];
        end else begin : g_rest
            assign out_oh[gi] = in_vec[gi] && (in_vec[gi-1:0] == '0);
        end
    end
    endgenerate

endmodule
