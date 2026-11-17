// sync_2ff: a two-flop synchronizer into the destination clock domain; every crossing in the
// tree goes through it or fifo_async (rtl_coding_standard.md § Clocking and reset distribution).
// No governing spec section; no sim counterpart.
//
// Ports: clk, rst_n and q2_q are destination domain; q2_q is REGISTERED forward, at most two
// destination edges stale. d is sourced in another clock domain.
// Input legality: each bit of d settles to its old or new value independently, so a multi-bit
// d is legal only if every transition changes at most one bit (a Gray pointer) or the consumer
// reads it only while it is quasi-static (e.g. a CSR written while the machine is idle). A
// binary counter through this module is a design defect it cannot repair.
//
// Invariants:
// 1. Reset (destination domain) clears both stages: the post-reset view is zero whatever the
//    source holds, which is why the Gray pointers this tree crosses also reset to zero.
module sync_2ff #(
    parameter int unsigned WIDTH = 1
) (
    input  logic             clk,    // destination domain
    input  logic             rst_n,  // destination domain

    // Async in: sourced in another clock domain (see the header's input legality).
    input  logic [WIDTH-1:0] d,

    // Synchronized out (REGISTERED forward, destination domain).
    output logic [WIDTH-1:0] q2_q
);

    // First stage only: dont_touch keeps the flop, ASYNC_REG marks it a synchronizer register.
    (* dont_touch = "yes", ASYNC_REG = "TRUE", dont_merge *)
    logic [WIDTH-1:0] meta_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            meta_q <= '0;
            q2_q   <= '0;
        end else begin
            meta_q <= d;
            q2_q   <= meta_q;
        end
    end

endmodule
