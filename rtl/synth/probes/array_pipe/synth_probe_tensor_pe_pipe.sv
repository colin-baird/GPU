// synth_probe_tensor_pe_pipe — EXPERIMENT copy of tensor_pe with a 3-stage
// MAC pipeline (prim_mult8_s_p2: DSP input + output registers; plus a
// fabric product re-register before the adder), for the 150 MHz
// timing-recovery fit probe (rtl/synth/probes/array_pipe/).
// Synthesis-only; NOT a shipped unit.
//
// Structure vs tensor_pe: the weight-slot mux output and the incoming
// activation feed the pipelined multiplier's operand registers (intended
// to pack into the DSP input register bank); the product is registered in
// the DSP output register bank, re-registered once in fabric next to the
// adder (see the stage-3 comment below for the measured why), and the
// 32-bit psum accumulate then has its own cycle. Per-PE product latency
// act_in -> psum_q goes 1 -> 4 cycles. Row alignment is automatic: with
// every PE carrying the same pipe depth, row k+1's product is ready
// exactly when row k's psum_q commits (both shift by the same P), so no
// re-skew and no psum delay registers — the only architectural constant
// that moves is tile completion, S+48 -> S+48+P (S+51 at P=3).
// If this probe closes timing, this structure folds into tensor_pe under
// the S+48/S+33 renegotiation, COMPLETED 2026-07-30: spec sec 4.6.1 and the
// sim's TensorUnit::compute_completion() now pin S+51, so adoption of this
// pipelined form into the shipped array is UNBLOCKED (not yet performed).
module synth_probe_tensor_pe_pipe (
    input  logic                                       clk,
    input  logic                                       rst_n,

    input  logic                                       tick_en,

    input  logic                                       w_en,
    input  logic                                       w_wr_sel,
    input  logic signed [tensor_pkg::TENSOR_ACT_W-1:0] w_data,

    input  logic signed [tensor_pkg::TENSOR_ACT_W-1:0] act_in,
    input  logic                                       tok_in,

    input  logic signed [tensor_pkg::TENSOR_ACC_W-1:0] psum_in,

    output logic signed [tensor_pkg::TENSOR_ACT_W-1:0] act_q,
    output logic                                       tok_q,
    output logic signed [tensor_pkg::TENSOR_ACC_W-1:0] psum_q
);

    localparam int ACT_W = tensor_pkg::TENSOR_ACT_W;
    localparam int ACC_W = tensor_pkg::TENSOR_ACC_W;

    logic rd_sel_q;
    logic rd_sel;
    assign rd_sel = rd_sel_q ^ tok_in;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_sel_q <= 1'b1;
            tok_q    <= 1'b0;
        end else if (tick_en) begin
            rd_sel_q <= rd_sel;
            tok_q    <= tok_in;
        end
    end

    // no-reset: weight slots are datapath (as in tensor_pe).
    logic signed [ACT_W-1:0] w_slot_q [2];
    always_ff @(posedge clk) begin
        if (tick_en && w_en) begin
            w_slot_q[w_wr_sel] <= w_data;
        end
    end

    // 2-stage pipelined multiply: mux -> operand regs -> mult -> product reg.
    logic signed [2*ACT_W-1:0] prod;
    prim_mult8_s_p2 u_mult (
        .clk(clk),
        .en (tick_en),
        .a  (act_in),
        .b  (w_slot_q[rd_sel]),
        .p  (prod)
    );

    // Stage 3: fabric product re-register between the DSP output register
    // and the adder. The 2-stage variant measured -0.243 ns (worst path:
    // DSP out-reg -> 2.7 ns route to a far-placed adder LAB + ~1.0 ns
    // DSP-vs-LAB clock skew + the 32-bit carry chain in one cycle); this
    // register placed next to the adder splits route+skew from the carry
    // chain. 16 bits per PE; sign-extension after it is free wiring.
    // no-reset: datapath (as in tensor_pe).
    logic signed [2*ACT_W-1:0] prod_r_q;
    always_ff @(posedge clk) begin
        if (tick_en) begin
            prod_r_q <= prod;
        end
    end
    logic signed [ACC_W-1:0] prod_ext;
    assign prod_ext = $signed({{(ACC_W - 2*ACT_W){prod_r_q[2*ACT_W-1]}}, prod_r_q});

    // no-reset: hop registers are datapath (as in tensor_pe).
    always_ff @(posedge clk) begin
        if (tick_en) begin
            act_q  <= act_in;
            psum_q <= psum_in + prod_ext;
        end
    end

endmodule
