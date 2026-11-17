// ctrl_pipe: a DEPTH-rank register chain for control that crosses die boundaries, with a
// synchronous active-low reset on every rank, each rank's reset driven by a beside-it flop of a
// reset-less ladder that carries rst_n down the chain.
// No governing spec section (generic block); no sim counterpart. For a reset-less datapath
// delay use pipe_delay.
//
// Contract: q at cycle c is d(c - DEPTH) if rst_n was high during cycle c - DEPTH - 1, else zero.
// A reset held R cycles therefore blanks exactly the R samples presented in the R cycles after
// it fell; earlier samples are still delivered. Every bit is delayed by the same DEPTH, so
// pulses, levels and data keep their shape and relative order.
// rst_n is the always-on reset of the die the ranks sit on, for X-cleanliness only; a parent
// whose reset must arrive in order with what follows it carries it as a bit of d (soc_top does).
// Power-up: rank k's reset is undefined for the first k cycles, so the parent holds rst_n low
// for at least DEPTH + 1 cycles; after that every rank and ladder flop is zero.
//
// Ports: d is captured every cycle; q is REGISTERED forward, DEPTH cycles behind d.
// Parameters: DEPTH >= 1 (elaboration-guarded).
//
// Invariants:
// 1. No logic between ranks: every net in the chain is flop-to-flop, so any rank can sit at a
//    die boundary; a parent pins one rank by instantiating a DEPTH = 1 chain for it.
// 2. Each rank's reset pin is driven by one ladder flop whose only other load is the next one.
// 3. Ranks and ladder are fabric flops, never shift-register LUTs or RAM.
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
    // Fabric flops: an SRL would collapse the per-boundary rank placement and has no reset.
    (* altera_attribute = "-name AUTO_SHIFT_REGISTER_RECOGNITION OFF",
       shreg_extract = "no", srl_style = "register" *)
    logic [DEPTH:0][WIDTH-1:0] chain;
    assign chain[0] = d;

    // The reset ladder: reset-less, since a reset for the reset would recreate the
    // fan-out it removes (power-up window in the header).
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
