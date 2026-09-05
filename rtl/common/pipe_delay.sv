// pipe_delay — generic enable-gated delay line: q reproduces d after DEPTH
// accepted (en-high) cycles. DEPTH == 0 is legal and purely combinational
// (q = d). No reset: delay-line contents are datapath.
//
// no-reset: contents are only architecturally consumed when the parent's
// reset-qualified valid pipeline marks the corresponding slot live; parents
// must gate consumption on such a qualifier. A chain that must carry CONTROL
// (pulses, levels, a reset) with every rank a defined zero out of reset is
// `ctrl_pipe`, not this module.
module pipe_delay #(
    parameter int WIDTH = 8,
    parameter int DEPTH = 1
) (
    input  logic             clk,
    input  logic             en,
    input  logic [WIDTH-1:0] d,
    output logic [WIDTH-1:0] q
);

    generate
    if (DEPTH == 0) begin : g_pass
        assign q = d;
        // DEPTH==0 is purely combinational; clk/en are structurally unused
        // in this branch. The reduction consumes them so the lint stays
        // precise about intent.
        /* verilator lint_off UNUSEDSIGNAL */
        logic unused_clk_en;
        /* verilator lint_on UNUSEDSIGNAL */
        always_comb unused_clk_en = clk ^ en;
    end else begin : g_pipe
        // Pin the delay line to fabric FFs (fit-verified 2026-07-30):
        // Quartus's auto shift-register replacement otherwise converts the
        // deeper instances into altshift_taps/altsyncram RAM — inferred RAM
        // outside rtl/prim/, a contract rule-2 violation (the tensor_array
        // fit measured 15 M10K of it). Verilator/yosys ignore the vendor
        // attribute.
        (* altera_attribute = "-name AUTO_SHIFT_REGISTER_RECOGNITION OFF" *)
        logic [WIDTH-1:0] stage_q [DEPTH];
        always_ff @(posedge clk) begin
            if (en) begin
                stage_q[0] <= d;
                for (int i = 1; i < DEPTH; i++) begin
                    stage_q[i] <= stage_q[i-1];
                end
            end
        end
        assign q = stage_q[DEPTH-1];
    end
    endgenerate

endmodule
