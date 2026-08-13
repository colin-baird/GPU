// prio_lowest_oh — the LOWEST SET BIT of a vector, as a one-hot. Pure
// combinational, no storage, no project vocabulary: it speaks in a width and a
// bit vector only, which is what puts it in rtl/common/
// (rtl_coding_standard.md § The rtl/common/ reuse rule).
//
//     out_oh[i] = in_vec[i] && (in_vec[i-1:0] == 0)
//
// so exactly one output bit is set when the input is non-zero, at the lowest
// set input position, and an ALL-ZERO input yields an ALL-ZERO output. That
// zero-in/zero-out clause is part of the contract, not an accident of the
// formula: every caller pairs the encode with its own "is there anything at
// all" reduction rather than reading a defaulted index out of this module.
//
// THE FORM IS A PREFIX-ZERO NETWORK, AND THE FORM IS THE POINT. Each output
// bit is its own input bit ANDed with a zero-test over the bits below it, so
// the network is a rank of AND-reductions that a synthesizer trees rather than
// a serial carry chain. The tree's callers pick the WIDTH they encode at
// deliberately — the LSU's gather pick bands 32 rows into four groups of eight
// precisely because a 32-wide encode measured too deep, so widening an
// instance is a timing decision and never a convenience.
//
// INSTANCES ARE NOT SHARED, AND THAT IS DELIBERATE. Several callers hold
// SEVERAL instances of this module over different masks in the same cycle
// where one instance behind a select would do. That duplication is the
// tree's standing area-for-depth trade: a select rank in front of a
// prefix-zero network puts its own delay — and whatever deep control term
// steers it — in series ahead of the whole network, where the same select
// taken AFTER the encodes lands on a flop's D input instead. `lsu_coalescer`'s
// TIMING POSTURE section carries the measurement that settled it. Anyone
// tempted to fold N instances of this module into one behind a mux is undoing
// a fit-confirmed remedy.
//
// No clock, no reset: the module holds no state.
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

    // Elaboration guard, in the house static-assert idiom: an instance of a
    // module that does not exist, so a violation fails elaboration under the
    // assertion's NAME (Verilator MODMISSING, Quartus error 12006) and costs
    // nothing when it holds.
    localparam int BAD_WIDTH = (WIDTH < 1) ? 1 : 0;
    generate
    if (BAD_WIDTH != 0) begin : g_width_guard
        prio_lowest_oh_width_must_be_at_least_one u_static_assert ();
    end
    endgenerate

    // genvar declared outside the loop header, inside an explicit generate
    // region: Quartus Lite rejects both inline forms (rtl_coding_standard.md
    // § The subset is pinned empirically).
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
