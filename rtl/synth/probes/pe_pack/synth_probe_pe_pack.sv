// synth_probe_pe_pack — DSP packing bisection probe: N_MULT multipliers in
// the tensor_pe OPERAND STRUCTURE (2:1-mux weight slot select on b,
// register-fed a, 32-bit accumulate after the product), flat in one module
// like synth_probe_mult_pack (which fits 112/112 at N=256 while the real
// array does not). MUX_B / ADD_OUT parameters turn each structural element
// off so the blocking one can be isolated:
//   MUX_B=1 ADD_OUT=1  full PE structure
//   MUX_B=0 ADD_OUT=1  direct b operand
//   MUX_B=1 ADD_OUT=0  plain product register
// Synthesis-only; conservative multi-frontend subset.
module synth_probe_pe_pack #(
    parameter int N_MULT = 256,
    parameter int MUX_B = 1,
    parameter int ADD_OUT = 1
) (
    input  logic clk,
    input  logic din,
    output logic dout
);

    localparam int W = 8;

    // no-reset: probe-only scaffolding, never architecturally consumed.
    logic [N_MULT*W-1:0] a_sr_q;
    logic [N_MULT*W-1:0] b0_sr_q;
    logic [N_MULT*W-1:0] b1_sr_q;
    logic [N_MULT-1:0]   sel_sr_q;
    always_ff @(posedge clk) begin
        a_sr_q   <= {a_sr_q[N_MULT*W-2:0], din};
        b0_sr_q  <= {b0_sr_q[N_MULT*W-2:0], a_sr_q[N_MULT*W-1]};
        b1_sr_q  <= {b1_sr_q[N_MULT*W-2:0], b0_sr_q[N_MULT*W-1]};
        sel_sr_q <= {sel_sr_q[N_MULT-2:0], b1_sr_q[N_MULT*W-1]};
    end

    logic [N_MULT-1:0] tap;

    genvar gi;
    generate
    for (gi = 0; gi < N_MULT; gi++) begin : g_pe
        logic signed [W-1:0] a_op;
        logic signed [W-1:0] b_op;
        assign a_op = a_sr_q[gi*W +: W];
        if (MUX_B != 0) begin : g_mux
            // The PE's weight-slot select mux.
            assign b_op = sel_sr_q[gi] ? b1_sr_q[gi*W +: W]
                                       : b0_sr_q[gi*W +: W];
        end else begin : g_direct
            assign b_op = b0_sr_q[gi*W +: W];
        end

        logic signed [15:0] p;
        prim_mult8_s u_mult (
            .a(a_op),
            .b(b_op),
            .p(p)
        );
        logic signed [31:0] p_ext;
        assign p_ext = $signed({{16{p[15]}}, p});

        if (ADD_OUT != 0) begin : g_acc
            // The PE's product -> 32-bit add -> register path.
            // no-reset: probe-only scaffolding.
            logic signed [31:0] acc_q;
            always_ff @(posedge clk) begin
                acc_q <= acc_q + p_ext;
            end
            assign tap[gi] = acc_q[31];
        end else begin : g_reg
            // no-reset: probe-only scaffolding.
            logic signed [31:0] p_q;
            always_ff @(posedge clk) begin
                p_q <= p_ext;
            end
            assign tap[gi] = p_q[31];
        end
    end
    endgenerate

    // no-reset: probe-only scaffolding.
    logic fold_q;
    always_ff @(posedge clk) begin
        fold_q <= ^tap;
    end
    assign dout = fold_q;

endmodule
