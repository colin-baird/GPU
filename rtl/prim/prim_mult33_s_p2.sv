// prim_mult33_s_p2 — signed 33x33 -> 66 multiplier primitive wrapper,
// 2-stage pipelined (operand registers + product register).
//
// The scalar multiply unit's lane multiplier (spec §4.6 Multiply): one
// 33-bit signed multiply covers all four RV32M products — the parent
// sign- or zero-extends each 32-bit operand into bit 32 per the op variant
// (MUL/MULH both signed, MULHSU rs1 signed x rs2 unsigned, MULHU both
// unsigned) and slices the high or low product word. The wide (>= 8x8)
// multiply lives here per rtl/CLAUDE.md rule 2.
//
// Wrapper artifacts (rtl/CLAUDE.md rule 2):
//   1. Behavioral model: this file — the inference template below IS the
//      behavioral model, so artifacts 1 and 2 cannot diverge.
//   2. Quartus mapping: registered-input/registered-output multiply steered
//      to DSP blocks by the multstyle attribute. Measured mapping (P36): the
//      fitter decomposes the 33x33 as mult_ll + one sum-of-two add_lh_hl
//      block + mult_hh — THREE variable-precision blocks — retiming the
//      product register into the DSP pipeline banks as PARTIAL registers
//      and leaving the partial combine in the parent's consuming cycle. The
//      operand registers map into the input banks as intended.
//   3. Fit assertion: rtl/synth/probes/multiply_unit/ (P36) pins the
//      per-instance DSP cost in context (4 instances at the default
//      multiply-unit shape) and the 150 MHz closure; the composed
//      DSP-pressure probe (P37, rtl/synth/probes/mul_dsp_pressure/) checks
//      the device-level packing question beside the 112/112 tensor array.
//   4. Semantics: p(t) = a(t-2) * b(t-2) over cycles where en was high
//      (en gates both stages together — the parent's global freeze).
//      Exact two's-complement 66-bit product, no rounding, no saturation.
//      No reset; power-up contents undefined (X) — parents must qualify
//      consumption exactly as for prim_mult8_s_p2 (reset-qualified valid
//      pipeline). DSP register banks power up to 0 on real silicon, a
//      strictly safer value than the model's X.
//
// Verified behaviorally by the randomized + corner-vector TB
// (rtl/tb/prim_mult33_s_p2/), including en-gating and the 2-cycle latency.
module prim_mult33_s_p2 (
    input  logic               clk,
    input  logic               en,
    input  logic signed [32:0] a,
    input  logic signed [32:0] b,
    output logic signed [65:0] p
);

    // no-reset: datapath — see artifact 4 above.
    logic signed [32:0] a_q;
    logic signed [32:0] b_q;
    always_ff @(posedge clk) begin
        if (en) begin
            a_q <= a;
            b_q <= b;
        end
    end

    // Attribute sits on the declaration, not the assign: the yosys frontend
    // rejects statement attributes (multi-frontend subset rule).
    // no-reset: datapath — see artifact 4 above.
    (* multstyle = "dsp" *)
    logic signed [65:0] p_q;
    always_ff @(posedge clk) begin
        if (en) begin
            p_q <= a_q * b_q;
        end
    end
    assign p = p_q;

endmodule
