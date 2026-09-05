// gbar_sync_node — the §4.9.1 grid-barrier join for a multi-SM composition:
// the AND over every SM's ready-or-retired signal and the registered release
// broadcast. It is the WHOLE of the cross-SM logic in `soc_top` (§6.8), it
// carries no memory traffic, and it has no datapath — three flops per SM plus
// a two-state handshake.
//
// ---------------------------------------------------------------------
// THE FIRE CONDITION (§4.9.1's "every SM ready or retired")
//
//   fire = armed && (|ready) && &(ready | inactive)
//
// The second term is not redundant with the third. `&(ready | inactive)` alone
// is satisfied by a machine in which EVERY SM has retired — nobody is waiting
// and there is no epoch boundary to cross — and pulsing there would clear
// planes that are already empty and invalidate caches nobody is going to read.
// `|ready` is the requirement that at least one SM is genuinely parked at a
// `GBARRIER`.
//
// `inactive` is the composition's `all_inactive` plane: §4.9.1's drop-out, an
// SM whose warps have all retired and which has therefore LEFT the grid join
// rather than reached it. A retired SM never presents `ready` (the SM-local
// predicate is false at zero resident warps, by construction in
// `warp_scheduler`), so the two planes name disjoint states and the OR is a
// genuine either-or.
//
// ---------------------------------------------------------------------
// SINGLE FIRE: WHY A LEVEL-AND ALONE WOULD DOUBLE-PULSE, AND WHY THE
// HANDSHAKE IS SAFE (the ordering, with the registered delays counted)
//
// Every ready in this design is a REGISTERED level, and it takes several
// cycles for a release to reach an SM, clear its plane, and travel back out as
// a fallen ready. A bare `assign release = fire;` would therefore fire again
// on each of those cycles, and each extra grant would clear a plane the
// released warps had already begun to refill — losing arrivals. So the node
// arms once per epoch:
//
//   FIRE   -> `armed_q` clears, and `cleared_q` starts recording which SMs
//             have since been observed NOT ready.
//   RE-ARM -> when every SM has been observed not-ready at least once
//             (`cleared_q` full), `armed_q` sets again.
//
// The record is PER SM and STICKY rather than one `!(|ready)` test, because
// two SMs' not-ready windows need not overlap: a fast SM can be parked at the
// NEXT grid barrier before a slow sibling has even consumed this release. The
// sticky form asks only that each SM's ready fell at some point after the
// fire, which is exactly the fact that says "this SM's ready is now describing
// a new epoch."
//
// THE ORDERING THAT MAKES IT SOUND. Count the ranks between a fire at node
// cycle F and the SM ready it must not mistake for a new one. `rel_q` sets at
// edge F; the grant then crosses `soc_top`'s inbound control pipe — D
// ungated ranks, the same D for every SM (D = LINK_STAGES + 1 in the soc
// composition; D = 0 where a harness wires the node straight) — and stands
// at the `sm_top`'s pin during F+1+D =: R. At R the scheduler consumes the
// grant and clears its plane at edge R — and `warp_scheduler`'s ready
// predicate is forced LOW for R+1 whatever the plane refills to, which is
// the one guarantee this handshake rests on (see that module's
// `gbar_all_arrived_q`). `sm_top` registers ready once, so its output is low
// for R+2; the outbound control pipe carries it D more ranks, and this node
// registers it once more, so `rdy_q` is low for R+3+D. `cleared_q` records it
// there. Every rank on that path is an UNGATED flop (the control pipes are
// built that way on purpose), so the one-cycle low keeps its width end to
// end, and it cannot be swallowed by a writeback stall.
//
// The converse — an SM raising ready for the NEXT epoch before the node has
// seen the low — cannot happen for the same reason in the other direction: a
// warp can only re-arrive after its SM's plane cleared, the plane cleared at
// edge R, and the forced low already occupies R+1. A ready observed at the
// node from R+4+D onward therefore describes a plane filled after the
// release, which is precisely the next epoch. The record is sticky and
// per SM, so D may differ from what is counted here without changing the
// argument: only the ORDER low-then-high on each SM's wire matters.
//
// A frozen SM changes none of this: it delays the consumption (`run` gates the
// take, and the grant is held by the scheduler's own pending flop meanwhile),
// which delays that SM's low and therefore the re-arm. Delay is all it is —
// §4.9.1 makes the release latency an unspecified small constant, so no
// architectural behaviour depends on when the node fires.
//
// ---------------------------------------------------------------------
// RESET (§6.6)
//
// Reset clears every flop here — the input ranks, the release, the handshake —
// and leaves the node ARMED, so no SM comes out of reset presenting a stale
// ready or holding a stale release.
//
// NO STORAGE WRAPPER IS INSTANTIATED: 0 M10K, 0 MLAB, 0 DSP by construction.
module gbar_sync_node #(
    // SMs in the join. One is legal and degenerate: the node then fires
    // whenever that SM is ready, which is the num_sms == 1 self-release.
    parameter int unsigned NUM_SMS = 2
) (
    input  logic                clk,
    input  logic                rst_n,

    // ---- per-SM ready-or-retired in (REGISTERED forward) ------------------
    // `sm_ready_q` is each `sm_top`'s §4.9.1 ready output (all resident warps
    // parked on the grid plane AND the SM drained). `sm_inactive` is its
    // `all_inactive` plane — §6.5's warp-residency fold — and `sm_drained_q`
    // its §6.5 drain conjunction; the retired arm is the AND of the two,
    // because §4.9.1's drop-out is an SM that is DONE, not merely empty of
    // warps (header). `sm_inactive` is combinational at its producer, which is
    // why every input is re-registered here: §4.9.1 requires the cross-SM
    // signalling to be registered in BOTH directions.
    input  logic [NUM_SMS-1:0]  sm_ready_q,
    input  logic [NUM_SMS-1:0]  sm_inactive,
    input  logic [NUM_SMS-1:0]  sm_drained_q,

    // ---- release broadcast out (REGISTERED forward, one cycle wide) --------
    // One pulse to every SM, retired ones included: a grant to an SM with an
    // empty plane clears nothing and invalidates a cache nobody will read, so
    // the broadcast costs a per-SM decode it would otherwise need and buys
    // nothing.
    output logic                release_q
);

    // 0 SMs is no machine at all; the join has nothing to reduce.
    localparam int BAD_NUM_SMS = (NUM_SMS < 1) ? 1 : 0;
    if (BAD_NUM_SMS != 0) begin : g_num_sms_guard
        $error("gbar_sync_node: NUM_SMS must be at least 1");
    end

    // ---- the registered input ranks ----------------------------------------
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
    logic armed_q;
    logic [NUM_SMS-1:0] cleared_q;

    logic fire;
    // §4.9.1's ready-or-DONE: the retired arm is residency AND drain (header).
    logic [NUM_SMS-1:0] done_q;
    assign done_q = inact_q & drn_q;

    assign fire = armed_q && (|rdy_q) && (&(rdy_q | done_q));

    // Which SMs have been observed not-ready, counting this cycle's view: the
    // sticky record plus the live plane. Used both to update the record and to
    // decide the re-arm from the same expression, so gate and effect cannot
    // disagree.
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
                // Start the epoch's re-arm record from this cycle's view: an
                // SM already not-ready (a retired one) is cleared at once and
                // never has to be waited for.
                armed_q   <= 1'b0;
                cleared_q <= ~rdy_q;
            end else if (!armed_q) begin
                cleared_q <= cleared_now;
                if (&cleared_now) armed_q <= 1'b1;
            end
        end
    end

endmodule
