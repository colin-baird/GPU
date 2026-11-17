// pipe_delay: an enable-gated, reset-less delay line; q reproduces d after DEPTH en-high cycles.
// No governing spec section; no sim counterpart.
// Ports: d is captured on en-high cycles; q is REGISTERED forward (q = d at DEPTH = 0).
// Parameters: DEPTH >= 0; DEPTH = 0 is purely combinational.
// Control that must be a defined zero out of reset belongs in ctrl_pipe, not here.
//
// no-reset: contents are consumed only where the parent's reset-qualified valid pipeline
// marks the slot live; parents must gate consumption on such a qualifier.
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
        // clk and en are unused at DEPTH = 0; this reduction consumes them for the lint.
        /* verilator lint_off UNUSEDSIGNAL */
        logic unused_clk_en;
        /* verilator lint_on UNUSEDSIGNAL */
        always_comb unused_clk_en = clk ^ en;
    end else begin : g_pipe
        // Shelved-flow attribute only; Vivado reads none here and may map deep instances to SRLs.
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
