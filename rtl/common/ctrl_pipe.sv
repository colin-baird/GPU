// ctrl_pipe — a DEPTH-rank register chain with a synchronous active-low reset
// on every rank: `q` reproduces `d` after DEPTH cycles, and reads all-zero
// while `rst_n` is low and for DEPTH cycles after it rises. The building
// block for a control plane that must cross a die boundary: pulses, levels,
// addresses and a reset all pass through unchanged in shape, each delayed by
// the same DEPTH, so ordering among everything carried by one chain is
// preserved exactly.
//
// Distinct from `pipe_delay` on purpose: that one is an enable-gated
// reset-less datapath delay (its contents are architecturally dead until a
// parent's valid qualifies them). Here every bit IS control — a launch
// pulse, a write enable, a busy level, the SM's own reset — and must be a
// defined zero out of reset, never X.
//
// PLACEMENT. The ranks carry no logic between them, so every net inside the
// chain is flop-to-flop: a chain spanning die boundaries can have one rank
// per boundary placed at the boundary's register columns. A parent that
// needs one rank pinned to a die instantiates a DEPTH = 1 chain for it and
// leaves the rest free. The chain is pinned to fabric flops by attribute in
// both toolchains (the `pipe_delay` precedent: Quartus was measured folding
// a deeper delay line into altshift_taps / RAM, and a Vivado SRL would
// collapse the one-rank-per-boundary placement and has no reset).
//
// POWER-UP. Like every flop in the tree the ranks have no value before the
// first clock edge; a parent that carries a reset through the chain sees
// that reset as undefined for that one pre-edge evaluation and as asserted
// from the first edge on, since the chain's own reset is asserted then.
// Nothing downstream may depend on the pre-edge value (the tree's X rule),
// and the two Verilator X modes are run to prove nothing does.
module ctrl_pipe #(
    parameter int unsigned WIDTH = 8,
    parameter int unsigned DEPTH = 1   // >= 1
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic [WIDTH-1:0] d,
    output logic [WIDTH-1:0] q
);
    localparam int BAD_DEPTH = (DEPTH < 1) ? 1 : 0;
    if (BAD_DEPTH != 0) begin : g_depth_guard
        $error("ctrl_pipe: DEPTH must be >= 1");
    end

    // Element 0 of the chain is the input; elements 1..DEPTH are the ranks.
    (* altera_attribute = "-name AUTO_SHIFT_REGISTER_RECOGNITION OFF",
       shreg_extract = "no", srl_style = "register" *)
    logic [DEPTH:0][WIDTH-1:0] chain;
    assign chain[0] = d;

    generate
    for (genvar gd = 1; gd <= DEPTH; gd++) begin : g_rank
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                chain[gd] <= '0;
            end else begin
                chain[gd] <= chain[gd-1];
            end
        end
    end
    endgenerate

    assign q = chain[DEPTH];

endmodule
