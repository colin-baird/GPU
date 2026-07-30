// synth_probe_mult_pack — standalone fit-assertion top for prim_mult8_s
// DSP packing (fpga_resource_budget.md: "3 packed INT8 multipliers per
// variable-precision block", UNVERIFIED).
//
// N_MULT independent signed 8x8 multipliers fed from two serial shift
// registers with rotated operand taps (defeats operand sharing and logic
// trimming), products XOR-folded into one output register (defeats output
// trimming, keeps I/O at 3 pins under VIRTUAL_PIN). Registered on both
// sides of every multiplier so STA sees real reg->reg paths through the DSP.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions
// live in expected_n*.json, checked by ../common/parse_fit.py. Written to
// the conservative multi-frontend subset (explicit generate regions, no
// apostrophe casts): Quartus Lite is one of the consumers.
module synth_probe_mult_pack #(
    parameter int N_MULT = 3
) (
    input  logic clk,
    input  logic din,
    output logic dout
);

    localparam int W = 8;

    // no-reset: probe-only scaffolding; contents are never architecturally
    // consumed (dout is a pin-count sink, not a functional output).
    logic [N_MULT*W-1:0] a_sr_q;
    logic [N_MULT*W-1:0] b_sr_q;
    always_ff @(posedge clk) begin
        a_sr_q <= {a_sr_q[N_MULT*W-2:0], din};
        b_sr_q <= {b_sr_q[N_MULT*W-2:0], a_sr_q[N_MULT*W-1]};
    end

    logic signed [15:0] p [N_MULT];
    // genvar declared outside the loop header: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gi;
    generate
    for (gi = 0; gi < N_MULT; gi++) begin : g_mult
        // Rotated b tap so no two multipliers share an operand pair.
        localparam int BIDX = (gi * 7 + 3) % N_MULT;
        logic signed [W-1:0] a_op;
        logic signed [W-1:0] b_op;
        assign a_op = a_sr_q[gi*W +: W];
        assign b_op = b_sr_q[BIDX*W +: W];
        prim_mult8_s u_mult (
            .a(a_op),
            .b(b_op),
            .p(p[gi])
        );
    end
    endgenerate

    logic [15:0] fold;
    always_comb begin
        fold = '0;
        for (int i = 0; i < N_MULT; i++) begin
            fold = fold ^ $unsigned(p[i]);
        end
    end

    // no-reset: probe-only scaffolding (see above).
    logic [15:0] fold_q;
    always_ff @(posedge clk) begin
        fold_q <= fold;
    end
    assign dout = ^fold_q;

endmodule
