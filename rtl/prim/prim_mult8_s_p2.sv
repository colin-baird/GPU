// prim_mult8_s_p2 — signed 8x8 -> 16 multiplier primitive wrapper,
// 2-stage pipelined (operand registers + product register).
//
// The pipelined counterpart of prim_mult8_s for the 150 MHz MAC timing
// recovery (2026-07-30 tensor_array path report: the single-cycle
// mux -> shared-DSP multiply -> 32-bit add path needs ~11.3 ns at the slow
// -40C corner). Both register stages are intended to map INTO the DSP
// block's own input/output register banks (zero ALM cost); the operand mux
// and the 32-bit accumulate then each get their own cycle in the parent.
//
// Wrapper artifacts (rtl/CLAUDE.md rule 2):
//   1. Behavioral model: this file — the inference template below IS the
//      behavioral model, so artifacts 1 and 2 cannot diverge.
//   2. Quartus mapping: registered-input/registered-output multiply steered
//      to a DSP block by the multstyle attribute. Target mode: Cyclone V
//      variable-precision DSP, 9x9 packing (three independent multipliers
//      per block). Xilinx mapping (Vivado, rtl/CLAUDE.md rule 7): the same
//      text, steered to a DSP48E2 by `use_dsp`; the operand and product
//      registers map into the block's A/B and P register banks.
//      NO "keep" barrier here, deliberately: prim_mult8_s needs
//      it to stop a downstream add from fusing into the (combinational)
//      DSP cell, but in this wrapper the product REGISTER is the fusion
//      barrier — a keep LUT between the multiplier and p_q would instead
//      block p_q from packing into the DSP output register bank.
//   3. Fit assertion: rtl/synth/probes/tensor_array/ (P4, the shipped
//      tensor_array — this wrapper is adopted mainline as of 2026-07-30)
//      pins packing (<= 112 DSP, 0 M10K) and the 150 MHz closure this
//      wrapper exists for.
//   4. Semantics: p(t) = a(t-2) * b(t-2) over cycles where en was high
//      (en gates both stages together — the parent's global freeze).
//      Exact two's-complement product, no rounding, no saturation.
//      No reset; power-up contents undefined (X) — parents must qualify
//      consumption exactly as for prim_mult8_s (reset-qualified valid
//      pipeline). DSP register banks power up to 0 on real silicon, a
//      strictly safer value than the model's X.
//
// Verified behaviorally by the exhaustive 65536-product TB
// (rtl/tb/prim_mult8_s_p2/), including en-gating and the 2-cycle latency.
module prim_mult8_s_p2 (
    input  logic               clk,
    input  logic               en,
    input  logic signed [7:0]  a,
    input  logic signed [7:0]  b,
    output logic signed [15:0] p
);

    // no-reset: datapath — see artifact 4 above.
    logic signed [7:0] a_q;
    logic signed [7:0] b_q;
    always_ff @(posedge clk) begin
        if (en) begin
            a_q <= a;
            b_q <= b;
        end
    end

    // Attribute sits on the declaration, not the assign: the yosys frontend
    // rejects statement attributes (multi-frontend subset rule).
    // no-reset: datapath — see artifact 4 above.
    (* multstyle = "dsp", use_dsp = "yes" *)
    logic signed [15:0] p_q;
    always_ff @(posedge clk) begin
        if (en) begin
            p_q <= a_q * b_q;
        end
    end
    assign p = p_q;

endmodule
