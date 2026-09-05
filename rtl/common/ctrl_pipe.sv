// ctrl_pipe — a DEPTH-rank register chain with a synchronous active-low reset
// on every rank, the reset itself carried down the chain on a ladder of
// reset-less flops so that every rank's reset pin is driven by a flop that
// sits beside it. `q` reproduces `d` after DEPTH cycles; pulses, levels,
// addresses and a reset all pass through unchanged in shape, each delayed by
// the same DEPTH, so ordering among everything carried by one chain is
// preserved exactly. The building block for a control plane that must cross
// a die boundary.
//
// Distinct from `pipe_delay` on purpose: that one is an enable-gated
// reset-less datapath delay (its contents are architecturally dead until a
// parent's valid qualifies them). Here every bit IS control — a launch
// pulse, a write enable, a busy level, the SM's own reset — and must be a
// defined zero out of reset, never X.
//
// THE RESET IS IN-BAND. Rank k resets from `rst_n` delayed k cycles
// (ladder element k, a reset-less flop fed by element k-1). The observable
// contract is therefore exact and simple: q at cycle c is d(c - DEPTH) if
// rst_n was HIGH during cycle c - DEPTH - 1, and zero otherwise. A reset
// asserted for R cycles blanks exactly R consecutive input samples, the
// ones presented in the R cycles after it fell; values presented before the
// reset are still delivered, values presented after it rose are delivered
// again from the second cycle on. After a reset held for at least DEPTH + 1
// cycles every rank and every ladder element is zero. A parent that needs
// its reset to reach the far side in order with the loads and launches that
// follow it carries the reset AS A BIT OF `d` (soc_top does), which this
// chain delays like every other bit; `rst_n` here is the always-on reset of
// the die the ranks sit on, whose only job is X-cleanliness.
//
// WHY THE LADDER. A chain that spans die boundaries has ranks on three dies,
// and a reset net driven from one flop into every rank's reset pin is a
// single net with thousands of loads crossing every boundary at once. With
// the ladder each rank's reset pin is one flop away, the ladder flop's only
// other load is the next ladder flop, and the placer spreads the ladder with
// the data ranks. The price is the DEPTH + 1 power-up window below.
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
// POWER-UP. Like every flop in the tree the ranks and the ladder have no
// value before the first clock edge; because the ladder is reset-less, rank
// k's reset is undefined for the first k cycles after power-up and the
// chain's contents are undefined for the first DEPTH + 1 cycles of the
// power-on reset. Nothing downstream may depend on q during that window
// (the tree's X rule), a parent must hold `rst_n` low for at least DEPTH + 1
// cycles at power-up, and the two Verilator X modes are run to prove nothing
// does depend on it. (A fabric flop's power-up value would make the window
// shorter; the design does not rely on it.)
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

    // Element 0 of each chain is the input; elements 1..DEPTH are the ranks.
    (* altera_attribute = "-name AUTO_SHIFT_REGISTER_RECOGNITION OFF",
       shreg_extract = "no", srl_style = "register" *)
    logic [DEPTH:0][WIDTH-1:0] chain;
    assign chain[0] = d;

    // The reset ladder: reset-less on purpose (a reset for the reset would
    // re-create the fan-out it removes), power-up covered above.
    (* altera_attribute = "-name AUTO_SHIFT_REGISTER_RECOGNITION OFF",
       shreg_extract = "no", srl_style = "register" *)
    logic [DEPTH:0] rst_lad;
    assign rst_lad[0] = rst_n;

    generate
    for (genvar gd = 1; gd <= DEPTH; gd++) begin : g_rank
        // no-reset: the ladder element that resets this rank.
        always_ff @(posedge clk) begin
            rst_lad[gd] <= rst_lad[gd-1];
        end

        always_ff @(posedge clk) begin
            if (!rst_lad[gd]) begin
                chain[gd] <= '0;
            end else begin
                chain[gd] <= chain[gd-1];
            end
        end
    end
    endgenerate

    assign q = chain[DEPTH];

endmodule
