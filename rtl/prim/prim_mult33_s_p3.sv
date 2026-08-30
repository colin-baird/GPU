// prim_mult33_s_p3 — signed 33x33 -> 66 multiplier primitive wrapper,
// 3-stage pipelined (operand registers + partial-product registers +
// combined-product register).
//
// The scalar multiply unit's lane multiplier (spec §4.6 Multiply): one
// 33-bit signed multiply covers all four RV32M products — the parent
// sign- or zero-extends each 32-bit operand into bit 32 per the op variant
// (MUL/MULH both signed, MULHSU rs1 signed x rs2 unsigned, MULHU both
// unsigned) and slices the high or low product word. The wide (>= 8x8)
// multiply lives here per rtl/CLAUDE.md rule 2.
//
// WHY THREE STAGES. The P36 round-1 fit measured the 2-stage form red at
// 150 MHz: the fitter decomposes a 33x33 as mult_ll + one sum-of-two
// add_lh_hl block + mult_hh (3 variable-precision blocks) and retimes the
// single product register INTO the DSP pipeline banks as PARTIAL
// registers, which leaves the 64-bit fabric partial-combine in the
// consumer's cycle (~6.9 ns with the consumer's own select and routing).
// The s_q stage gives that combine its own cycle — the same fabric
// post-register the 8x8 MAC path needed (tensor_pe's third stage), at the
// wider width.
//
// Wrapper artifacts (rtl/CLAUDE.md rule 2):
//   1. Behavioral model: this file — the inference template below IS the
//      behavioral model, so artifacts 1 and 2 cannot diverge.
//   2. Quartus mapping: registered-input multiply steered to DSP blocks by
//      the multstyle attribute. Measured decomposition (P36): mult_ll +
//      add_lh_hl + mult_hh, three blocks; the operand registers map into
//      the DSP input banks, p_q into the DSP pipeline banks as the partial
//      registers, and s_q is the fabric register the partial combine
//      closes into. Xilinx mapping (Vivado, rtl/CLAUDE.md rule 7): the
//      same text, steered to DSP48E2 blocks by `use_dsp` (a 33x33 signed
//      product decomposes over 27x18 blocks; the count is the Vivado
//      probe's to measure, not this header's to assert).
//   3. Fit assertion: rtl/synth/probes/multiply_unit/ (P36) pins the
//      per-instance DSP cost in context (4 instances at the default
//      multiply-unit shape) and the 150 MHz closure; the composed
//      DSP-pressure probe (P37, rtl/synth/probes/mul_dsp_pressure/) checks
//      the device-level packing question beside the tensor array.
//   4. Semantics: p(t) = a(t-3) * b(t-3) over cycles where en was high
//      (en gates all three stages together — the parent's global freeze).
//      Exact two's-complement 66-bit product, no rounding, no saturation.
//      No reset; power-up contents undefined (X) — parents must qualify
//      consumption exactly as for prim_mult8_s_p2 (reset-qualified valid
//      pipeline). DSP register banks power up to 0 on real silicon, a
//      strictly safer value than the model's X.
//
// Verified behaviorally by the randomized + corner-vector TB
// (rtl/tb/prim_mult33_s_p3/), including en-gating and the 3-cycle latency.
module prim_mult33_s_p3 (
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
    (* multstyle = "dsp", use_dsp = "yes" *)
    logic signed [65:0] p_q;
    always_ff @(posedge clk) begin
        if (en) begin
            p_q <= a_q * b_q;
        end
    end

    // The fabric combined-product register (header note: the partial
    // combine's own cycle).
    // no-reset: datapath — see artifact 4 above.
    logic signed [65:0] s_q;
    always_ff @(posedge clk) begin
        if (en) begin
            s_q <= p_q;
        end
    end
    assign p = s_q;

endmodule
