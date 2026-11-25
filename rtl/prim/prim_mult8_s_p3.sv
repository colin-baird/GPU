// prim_mult8_s_p3 — signed 8x8 -> 16 multiplier wrapper, three register stages, with a
// separate capture enable on the b operand register.
//
// Artifacts (rtl/CLAUDE.md rule 2):
//   1. Behavioral model: this file; the inference template below is the model.
//   2. Vivado mapping: use_dsp steers each instance into one DSP48E2 holding all three
//      register ranks, none in fabric; the tool picks which A/B, M and P registers carry
//      them (standalone: A/B, M, P; array: two A/B ranks plus M or P). Each has
//      its own clock enable (UG579 Table 3-4): en drives every rank but the b capture
//      register, on en && b_en (one fabric AND per instance).
//   3. Fit assertion: rtl/synth/vivado/mult8_s_p3/expected.json (dsp == 1).
//   4. Semantics, counting en-high cycles only: p(t) = a(t-3) * w(t-3), where
//      w(t) = b(t) on a cycle with b_en high and w(t) = w(t-1) otherwise. a is captured on
//      every en cycle; b only when en && b_en. Exact two's-complement product. No reset;
//      power-up contents are X in the model and must be qualified by the parent's
//      reset-qualified valid pipeline.
module prim_mult8_s_p3 (
    input  logic               clk,
    input  logic               en,
    input  logic               b_en,
    input  logic signed [7:0]  a,
    input  logic signed [7:0]  b,
    output logic signed [15:0] p
);

    // no-reset: datapath, see artifact 4.
    logic signed [7:0] a_q;
    logic signed [7:0] b_q;
    always_ff @(posedge clk) begin
        if (en) begin
            a_q <= a;
            if (b_en) begin
                b_q <= b;
            end
        end
    end

    // Attributes sit on declarations: the yosys frontend rejects statement attributes.
    // no-reset: datapath, see artifact 4.
    (* use_dsp = "yes" *) logic signed [15:0] m_q;
    logic signed [15:0] p_q;
    always_ff @(posedge clk) begin
        if (en) begin
            m_q <= a_q * b_q;
            p_q <= m_q;
        end
    end
    assign p = p_q;

endmodule
