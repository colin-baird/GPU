// prim_mult8_s — signed 8x8 -> 16 multiplier primitive wrapper.
//
// Wrapper artifacts (rtl/CLAUDE.md rule 2):
//   1. Behavioral model: this file — the inference template below IS the
//      behavioral model, so artifacts 1 and 2 cannot diverge.
//   2. Quartus mapping: the same inference template, steered to a DSP block
//      by the multstyle attribute. Target mode: Cyclone V variable-precision
//      DSP, 9x9 packing (three independent multipliers per block — the
//      fpga_resource_budget.md assumption under test).
//   3. Fit assertion: rtl/synth/probes/mult_pack/ (P1: N=3 -> 1 DSP,
//      P2: N=48 -> 16, P3: N=256 -> 86) pins the packing ratio; the
//      tensor_array probe (P4) pins the in-context cost.
//   4. Semantics: p = a * b, exact two's-complement product. Purely
//      combinational — no registers, no power-up state, no rounding, no
//      saturation. Combinational is load-bearing: the systolic PE consumes
//      operands and registers the psum in the same cycle (spec 4.6.1 cadence).
//
// Verified behaviorally by the exhaustive 65536-product TB
// (rtl/tb/prim_mult8_s/).
module prim_mult8_s (
    input  logic signed [7:0]  a,
    input  logic signed [7:0]  b,
    output logic signed [15:0] p
);

    // Attribute sits on the declaration, not the assign: the yosys frontend
    // rejects statement attributes (multi-frontend subset rule).
    (* multstyle = "dsp" *)
    logic signed [15:0] p_dsp;
    assign p_dsp = a * b;
    assign p = p_dsp;

endmodule
