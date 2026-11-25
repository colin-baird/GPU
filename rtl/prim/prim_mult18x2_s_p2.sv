// prim_mult18x2_s_p2 — signed sum-of-two-products primitive wrapper
// (p = a0*b0 + a1*b1, all operands 18-bit signed), 2-stage pipelined
// (operand registers + product-sum register).
//
// The SFU's per-lane interpolation multiply (spec §2.3.3 / §4.6 SFU): one
// segment-table entry contributes slope * fraction plus a base term, and
// the piecewise-linear evaluation wants both in the same cycle with the
// rounding constant folded in — exactly the shape a Cyclone V
// variable-precision DSP block computes internally, since the block owns
// the adder that sums its two 18x18 partial products. The wide (>= 8x8)
// multiply lives here per rtl/CLAUDE.md rule 2.
//
// WHY TWO STAGES, not the 33x33 wrapper's three. prim_mult33_s_p3 needs a
// third (fabric) stage because a 33x33 decomposes across three blocks and
// leaves a partial combine outside the DSP. A native sum-of-two-18x18 has
// no fabric combine at all: both products and their sum are internal to one
// block, so the operand bank maps into the DSP input registers and the
// product-sum bank into the DSP output register bank, at zero ALM cost.
// That claim is the fit probe's whole question — see artifact 3.
//
// Wrapper artifacts (rtl/CLAUDE.md rule 2):
//   1. Behavioral model: this file — the inference template below IS the
//      behavioral model, so artifacts 1 and 2 cannot diverge.
//   2. Quartus mapping: the documented single-block sum-of-two-18x18
//      inference template — two signed 18-bit products summed into one
//      registered 37-bit result, steered to a DSP block by the multstyle
//      attribute. No `keep` barrier: the sum is what the block computes,
//      and a barrier between the multipliers and the adder would force the
//      add into fabric — the opposite of what this wrapper sells.
//      Xilinx mapping (Vivado, rtl/CLAUDE.md rule 7): the same text,
//      steered to DSP48E2 blocks by `use_dsp`; whether the sum of two
//      18x18 products cascades into one block pair or lands its adder in
//      fabric is the Vivado probe's to measure.
//   3. Fit assertion: rtl/synth/probes/mult18x2/ (P41) pins the
//      per-instance cost at exactly 1 DSP block (0 M10K, 0 MLAB) and the
//      150 MHz closure with both register banks absorbed by the block.
//      KNOWN RISK the probe exists to settle: the fitter may instead
//      decompose the sum into two blocks with a fabric adder, or retime
//      p_q into the DSP as partial registers and leave the final add in
//      the consumer's cycle (the measured 33x33 behaviour at the wider
//      width). Either shows up as dsp != 1 or as a red path through the
//      consumer; the pre-named remedy is a third, fabric register bank —
//      prim_mult33_s_p3's s_q pattern — which is a +1-latency change to
//      this wrapper and therefore a schedule change for its parents.
//   4. Semantics: p(t) = a0(t-2)*b0(t-2) + a1(t-2)*b1(t-2) over cycles
//      where en was high (en gates both stages together — the parent's
//      global freeze; en low freezes the operand bank and the output bank
//      exactly, so a frozen result and the operands behind it are held
//      bit-for-bit). Exact two's-complement integer arithmetic: no
//      rounding, no saturation, full 37-bit result. Each product is exact
//      in 36 bits (|a*b| <= 2^34) and their sum is exact in 37 (|p| <=
//      2^35), so no operand pair can overflow the output.
//      No reset; power-up contents undefined (X) — parents must qualify
//      consumption exactly as for prim_mult8_s_p3 (reset-qualified valid
//      pipeline). DSP register banks power up to 0 on real silicon, a
//      strictly safer value than the model's X.
//
// Verified behaviorally by the randomized + corner-vector TB
// (rtl/tb/prim_mult18x2_s_p2/), including en-gating and the 2-cycle
// latency.
module prim_mult18x2_s_p2 (
    input  logic               clk,
    input  logic               en,
    input  logic signed [17:0] a0,
    input  logic signed [17:0] b0,
    input  logic signed [17:0] a1,
    input  logic signed [17:0] b1,
    output logic signed [36:0] p
);

    // no-reset: datapath — see artifact 4 above.
    logic signed [17:0] a0_q;
    logic signed [17:0] b0_q;
    logic signed [17:0] a1_q;
    logic signed [17:0] b1_q;
    always_ff @(posedge clk) begin
        if (en) begin
            a0_q <= a0;
            b0_q <= b0;
            a1_q <= a1;
            b1_q <= b1;
        end
    end

    // The two products at their exact width. Both operands are signed, so
    // the 36-bit assignment context makes each multiply exact (no operand
    // pair reaches 2^35).
    logic signed [35:0] prod0;
    logic signed [35:0] prod1;
    assign prod0 = a0_q * b0_q;
    assign prod1 = a1_q * b1_q;

    // Attribute sits on the declaration, not the assign: the yosys frontend
    // rejects statement attributes (multi-frontend subset rule).
    // no-reset: datapath — see artifact 4 above.
    (* multstyle = "dsp", use_dsp = "yes" *)
    logic signed [36:0] p_q;
    always_ff @(posedge clk) begin
        if (en) begin
            p_q <= 37'(prod0) + 37'(prod1);
        end
    end
    assign p = p_q;

endmodule
