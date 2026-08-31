// sync_2ff — the tree's clock-domain-crossing synchronizer: two register
// stages in the destination domain (rtl_coding_standard.md § Clocking: every
// crossing goes through a synchronizer/async-FIFO module from rtl/common/,
// never an ad-hoc two-flop inline).
//
// INPUT LEGALITY (the whole contract). `d` is sourced in another clock
// domain, so per-bit resolution of a change is a metastability event whose
// settled value is either the old or the new bit — nothing stronger exists.
// A multi-bit `d` is therefore legal ONLY when every observable transition
// changes AT MOST ONE bit (a Gray-coded pointer), or when the consumer
// treats the word as quasi-static (changed only while the consumer is
// provably not looking, e.g. a CSR written while the machine is idle). A
// binary counter or a mutating record through this module is a design
// defect this module cannot repair.
//
// The output is the destination-domain view, two destination-clock edges
// stale in the worst case. Reset (destination domain) clears both stages,
// so the consumer's post-reset view is zero regardless of the source
// domain's state — which is why the producers this tree crosses (gray
// pointers) also reset to zero.
//
// The stage registers carry the CDC-preservation attributes of
// rtl/CLAUDE.md rule 7's spelling table: `dont_touch` keeps the chain under
// BOTH tools (a Vivado net-only keep would let an equivalent copy merge),
// `ASYNC_REG` additionally tells Vivado these are synchronizer flops (packs
// the pair into one slice and exempts the first stage from recovery
// analysis); Quartus identifies the chain structurally and `dont_merge`
// keeps replica synchronizers of one source apart.
module sync_2ff #(
    parameter int unsigned WIDTH = 1
) (
    input  logic             clk,    // destination domain
    input  logic             rst_n,  // destination domain

    // Async in: sourced in another clock domain (see INPUT LEGALITY).
    input  logic [WIDTH-1:0] d,

    // Synchronized out (REGISTERED forward, destination domain).
    output logic [WIDTH-1:0] q2_q
);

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
