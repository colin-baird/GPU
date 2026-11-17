// gbar_sync_node — the §4.9.1 grid-barrier join: the AND over every SM's ready-or-retired
// plane and the registered release broadcast; the only cross-SM logic in `soc_top`.
//
// Spec: §4.9.1 (join, retired arm, release), §6.8 (composition), §6.6 (reset).
// Sim mirror: `GbarSyncNode` (sim/src/timing/gbar_sync_node.cpp).
//
// Ports:
//   sm_ready_q, sm_drained_q, sm_inactive   per-SM planes in; each is registered once here
//                                          (§4.9.1: cross-SM signalling is registered both ways).
//   release_q                              REGISTERED forward out: one-cycle pulse to every SM.
//
// fire = armed && (|ready) && &(ready | (inactive & drained))
//
// Invariants:
//   1. No fire unless at least one SM is ready: an all-retired machine has no epoch to cross.
//   2. `ready` and `inactive` are disjoint: the SM's ready predicate is false at zero resident
//      warps (warp_scheduler `gbar_all_arrived_q`).
//   3. A retired SM holds the grid until drained: the retired arm is inact_q & drn_q.
//   4. One fire per epoch: after a fire the node re-arms only once every SM's ready has been
//      observed low at least once since the fire.
//   5. Requires: every rank between the node and each SM is an ungated flop, so the SM's
//      one-cycle ready low reaches rdy_q intact.
//   6. Reset clears every flop and leaves the node armed with no release standing (§6.6).
//
// Design note: resources/rtl_units/gbar_sync_node.md
module gbar_sync_node #(
    // SMs in the join. One is legal and degenerate: the node then fires
    // whenever that SM is ready, which is the num_sms == 1 self-release.
    parameter int unsigned NUM_SMS = 2
) (
    input  logic                clk,
    input  logic                rst_n,

    // ---- per-SM ready-or-retired in ---------------------------------------
    // `sm_ready_q`: the SM's §4.9.1 ready (all resident warps parked AND drained).
    // `sm_inactive`: its `all_inactive` plane (§6.5), combinational at `sm_top`.
    // `sm_drained_q`: its §6.5 drain conjunction. `soc_top` ANDs its port-seam
    // idle into ready and drained before they arrive here. The retired arm is
    // inactive AND drained: §4.9.1's drop-out is an SM that is DONE.
    input  logic [NUM_SMS-1:0]  sm_ready_q,
    input  logic [NUM_SMS-1:0]  sm_inactive,
    input  logic [NUM_SMS-1:0]  sm_drained_q,

    // ---- release broadcast out (REGISTERED forward, one cycle wide) --------
    // Sent to every SM, retired ones included: a grant to an SM with an empty
    // plane clears nothing.
    output logic                release_q
);

    // 0 SMs is no machine at all; the join has nothing to reduce.
    localparam int BAD_NUM_SMS = (NUM_SMS < 1) ? 1 : 0;
    if (BAD_NUM_SMS != 0) begin : g_num_sms_guard
        $error("gbar_sync_node: NUM_SMS must be at least 1");
    end

    // ---- input ranks -------------------------------------------------------
    logic [NUM_SMS-1:0] rdy_q;
    logic [NUM_SMS-1:0] inact_q;
    logic [NUM_SMS-1:0] drn_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rdy_q   <= '0;
            inact_q <= '0;
            drn_q   <= '0;
        end else begin
            rdy_q   <= sm_ready_q;
            inact_q <= sm_inactive;
            drn_q   <= sm_drained_q;
        end
    end

    // ---- the join ----------------------------------------------------------
    // armed_q: no fire since the last re-arm. cleared_q: SMs whose ready has
    // been observed low since the last fire; valid while !armed_q.
    logic armed_q;
    logic [NUM_SMS-1:0] cleared_q;

    logic fire;
    // §4.9.1's retired arm: residency AND drain.
    logic [NUM_SMS-1:0] done_q;
    assign done_q = inact_q & drn_q;

    assign fire = armed_q && (|rdy_q) && (&(rdy_q | done_q));

    // The sticky record plus this cycle's view; one expression feeds both the
    // record update and the re-arm test, so the two cannot disagree.
    logic [NUM_SMS-1:0] cleared_now;
    assign cleared_now = cleared_q | ~rdy_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            armed_q   <= 1'b1;
            cleared_q <= '0;
            release_q <= 1'b0;
        end else begin
            release_q <= fire;
            if (fire) begin
                // Seed the record from this cycle's view: an SM already
                // not-ready (a retired one) is cleared at once.
                armed_q   <= 1'b0;
                cleared_q <= ~rdy_q;
            end else if (!armed_q) begin
                cleared_q <= cleared_now;
                if (&cleared_now) armed_q <= 1'b1;
            end
        end
    end

endmodule
