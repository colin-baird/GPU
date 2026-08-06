// l1_pin_file — the L1 data cache's per-set PIN ledger (spec §5.3.1 *Line
// pinning*, §5.3.2 *Write-through pinning and the outstanding-write cap*,
// §5.3.3's unconditional write-ack drain). One chain-pin bit per set, one
// enqueued-but-unacked write-through count per set, the global
// `max_outstanding_writes` cap that bounds their sum, and two independent
// query ports.
//
// It answers exactly one question — "is this set un-evictable right now?" —
// and owns exactly the state §5.3.1 defines as the two pin reasons. It knows
// nothing about MSHRs, chains, tags, lines or the transport's queues: the
// chain pin arrives as a set/clear command from the cache controller (which is
// what knows a fill is installing and what `l1_mshr`'s `erd_chained_q` /
// `drain_last_q` said about the chain), and the write-ack pin arrives as an
// enqueue notification and a transport ack. That is deliberate — the pin is
// per-SET state over LINES sets, while everything that causes it is per-LINE
// state over a handful of entries.
//
// Sim mirror: `CacheTag::pinned` (the chain pin), `L1Cache::outstanding_writes_`
// and `outstanding_writes_total_` (the write-ack pin and the cap),
// `L1Cache::is_pinned()` / `outstanding_writes_at_cap()`, the counter bumps in
// `queue_write_through()`, and the ack-consumption block at the top of
// `handle_responses()` (sim/src/timing/cache.cpp). The sim spreads these
// across the tag array and the cache object; RTL gathers them here because
// they are one ledger with one index domain.
//
// ---------------------------------------------------------------------
// THE TWO PINS HAVE INDEPENDENT LIFECYCLES, AND THE HANDOFF IS THE POINT
//
// §5.3.1: a set is pinned for either of two reasons and the effective pin is
// their OR.
//
//   CHAIN PIN — set when a primary fill installs a line whose dependent chain
//     is non-empty; cleared when the last secondary of that chain retires. Its
//     lifetime is the chain's.
//   WRITE-ACK PIN — a per-set count of write-throughs that have been enqueued
//     but whose external ack has not returned. Non-zero from the enqueue until
//     the ack. Its lifetime is the store's durability window (§5.4's
//     same-address store→load guarantee is what rests on it).
//
// THE HANDOFF IS WHY THEY MUST NOT SHARE STATE. A write-allocate store miss
// (§5.3, *Write miss*) does BOTH on one cycle: its fill install starts a chain
// AND queues a write-through for the same set. If the two reasons were one
// counter or one bit, the transition between them would be a moment to get
// wrong; as two independent terms ORed at the query, the set is pinned by the
// chain from the install and by the count from the same enqueue, and there is
// no cycle in between for either to be low. The same holds in the other
// direction — the last secondary's drain clears the chain pin while the
// write-ack count is still non-zero, and the set stays pinned until the ack.
// A directed TB case walks exactly that continuity, cycle by cycle.
//
// ---------------------------------------------------------------------
// THE ACK DRAIN IS UNCONDITIONAL, AND THAT IS THE DEADLOCK ARGUMENT
//
//     assign wr_ack_pop = wr_ack_valid_q;
//
// One ack is consumed every cycle one is presented, gated by NOTHING — not by
// the cap, not by an enqueue, not by a query, and (structurally, because this
// module has no such concept) not by anything the cache is doing with a fill.
//
// §5.3.3 requires precisely this, and the reason is a dependency cycle that
// would otherwise close. A fill whose target set is pinned is DEFERRED and
// retried each cycle; if the pin is a write-ack pin, the only thing that can
// release it is the ack for that set. So if the ack drain sat behind the
// deferred fill — if the cache consumed acks only on cycles it was not holding
// a deferred fill — the fill would wait for the ack, the ack would wait for
// the fill, and neither would move. The drain must therefore run AHEAD of, and
// independently of, every fill decision. The C++ model spends a comment and an
// ordering rule making that true inside one function; here it is true because
// the module that drains acks cannot observe a fill at all.
//
// The one-per-cycle rate is the real write-response channel's (Avalon
// `writeresponse` / AXI B), and `max_outstanding_writes` is what bounds the
// channel's depth. `lsu_mem_if` sizes its ack queue on the same contract and
// notes that occupancy never exceeds one while the client honors it.
//
// ---------------------------------------------------------------------
// THE COUNTERS: WIDTH, OVERFLOW, UNDERFLOW
//
// A per-set count needs to hold as many write-throughs as can be outstanding
// to ONE set, and the only structural bound on that is the GLOBAL cap: every
// outstanding write belongs to exactly one set, so a per-set count can reach
// `MAX_OUTSTANDING_WRITES` and no more. `CNT_W = $clog2(MAX+1)` is therefore
// exact — 6 bits at the shipped cap of 32.
//
// OVERFLOW IS STRUCTURALLY IMPOSSIBLE, and not because of the per-set width:
// the GLOBAL counter refuses the enqueue first. `wq_cap_stall` asserts at the
// cap and the controller must not present an enqueue while it is high, so the
// global total never exceeds MAX; the per-set counts sum to the global total,
// so none of them can either. The per-set width is then a consequence of that
// argument rather than an independent guard — which is the honest way round,
// since a per-set cap is not something §5.3.2 defines and this unit does not
// invent one.
//
// UNDERFLOW IS IMPOSSIBLE BY CONTRACT: every ack retires a write-through that
// was enqueued for that set, and the transport pairs acks with issued write
// addresses IN ORDER (`lsu_mem_if`'s issued-write-address queue). The sim
// asserts both directions; here they are unguarded input contracts, checked by
// the TB and by the future SVA rather than by logic that would cost area to
// enforce something that cannot happen.
//
// ---------------------------------------------------------------------
// WHY THE STORAGE IS A FLAT PACKED VECTOR AND NOT A RAM
//
// A 256 x 6 counter array is exactly the shape that gets inferred into block
// RAM behind the design's back — the P13 verdict-sidecar failure class, whose
// fix was this same flat-packed-vector-with-decoded-enables form. Three
// independent reasons it must stay in fabric, any one sufficient:
//
//   - RESET. The whole ledger clears in ONE cycle. Block RAM has no reset
//     (`prim_ram_sdp`'s all-zero state is a POWER-UP property, artifact 4), so
//     a RAM-resident ledger could not be cleared at all without a LINES-cycle
//     sweep — the same argument that keeps `l1_tag_array`'s valid bits out of
//     its RAM word.
//   - CONCURRENCY. One cycle can carry an enqueue for one set AND an ack for
//     another: two independent read-modify-writes. A single-port RAM cannot
//     serve them, and a wrapper that could would be two blocks and a hazard
//     argument for a structure that fits in flops.
//   - QUERIES. Two query ports read the ledger every cycle alongside those two
//     RMWs. That is four accesses per cycle to one structure.
//
// The `wpin_q` mirror is what keeps the query ports cheap: the queries need
// only "is the count non-zero", so a one-bit-per-set derived vector is
// maintained beside the counters and the query muxes are LINES:1 over TWO bits
// instead of over CNT_W + 1. It is derived state and therefore a drift risk,
// which the TB closes by checking the queried pin against an independently
// modelled count on every cycle.
//
// ---------------------------------------------------------------------
// THE QUERY PORTS: WHY TWO, AND WHY THEY PUBLISH AT N+2
//
// TWO PORTS because two §5.3 paths consult the ledger independently and must
// not serialize: the MISS path (§5.3.1 — "a miss that would install a
// different tag into a pinned set stalls `LINE_PINNED`"), whose set comes from
// the command under lookup, and the FILL-DEFER path (§5.3.3 — "a fill that
// would evict a pinned line is deferred"), whose set comes from the line being
// installed. They are different sets on the same cycle in the ordinary case,
// and sharing one port would make the fill path wait on the command path in
// exactly the family of cycles §5.3.3's deadlock argument is about. The price
// is one more LINES:1 mux of two bits.
//
// AT N+2 because that is when `l1_tag_array` publishes its verdict, and the
// pin decision is a conjunction of the two: "the set is valid AND holds a
// different tag AND is pinned" needs all three terms on ONE cycle. Both units
// resolve against the state at the START of the presentation cycle N — the
// sim's `is_pinned(set)` reads committed state in the tick that processes the
// command, exactly as its tag read does — so aligning the DELIVERY costs the
// controller nothing and saves it a rank. Stage 1 is the LINES:1 read muxes;
// stage 2 is the OR that combines the two reasons, and publishing the chain
// term separately is what lets the controller attribute the stall the way the
// sim does (chain-pin > write-ack-pin, two different counters).
//
// A command or fill presented at N sees pin state that does NOT include a
// set/clear/enqueue/ack presented at N — those commit at the edge ending N and
// are visible from N+1, which is the same schedule as a tag install. That is
// what makes the handoff continuity above hold at the query: the install cycle
// that sets the chain pin is the cycle the enqueue is presented too, so the
// two terms rise together one cycle later.
//
// ---------------------------------------------------------------------
// INPUT CONTRACTS (unguarded — the producer owns them)
//
//   - `wq_valid_q` is presented only on a cycle `wq_cap_stall` is low.
//   - Every `wr_ack_valid_q` head names a set with a non-zero count.
//   - `cpin_set_valid_q` and `cpin_clr_valid_q` never name the SAME set on one
//     cycle. They can both assert on one cycle for DIFFERENT sets (a fill
//     installing into one set while the last secondary of another chain
//     drains — the sim does both in one tick), which is why there are two
//     ports; same-set is unreachable, because a set holding a draining chain
//     is pinned and a fill that would install a different tag into it is
//     deferred. Should it ever happen, SET WINS: losing a pin permits an
//     eviction, while a spurious pin costs only a stall.
//   - Every input group is a flop output and is low during reset.
module l1_pin_file #(
    // Direct-mapped sets, matching `l1_tag_array`'s LINES.
    parameter int unsigned LINES                  = 256,
    // Spec §5.3.2's global ceiling on enqueued-but-unacked write-throughs.
    parameter int unsigned MAX_OUTSTANDING_WRITES = lsu_pkg::MAX_OUTSTANDING_WRITES
) (
    input  logic                          clk,
    input  logic                          rst_n,

    // Chain-pin set in (REGISTERED forward: the cache controller's flop
    // outputs). Asserted on the cycle a primary fill INSTALLS a line whose
    // dependent chain is non-empty (§5.3.1).
    input  logic                          cpin_set_valid_q,
    input  logic [$clog2(LINES)-1:0]      cpin_set_set_q,

    // Chain-pin clear in (REGISTERED forward). Asserted on the cycle the LAST
    // secondary of a chain retires.
    input  logic                          cpin_clr_valid_q,
    input  logic [$clog2(LINES)-1:0]      cpin_clr_set_q,

    // Write-through enqueue in (REGISTERED forward). Asserted on the cycle the
    // controller stages a composed write-through line into the transport's
    // write queue — the write buffer and this notification are the same event
    // (§5.3.2's RTL note: the write buffer IS the transport's write queue, and
    // what stays cache-side is this accounting).
    input  logic                          wq_valid_q,
    input  logic [$clog2(LINES)-1:0]      wq_set_q,

    // Write-ack in (REGISTERED forward from `lsu_mem_if`, show-ahead head).
    // The SET the retiring line maps to. The transport's ack payload is the
    // line's byte address; the split into a set index is the controller's, as
    // it is for `l1_tag_array`'s lookup and install ports — this unit is
    // set-indexed throughout and never sees an address.
    input  logic                          wr_ack_valid_q,
    input  logic [$clog2(LINES)-1:0]      wr_ack_set_q,

    // Backward control (COMBINATIONAL: driven by this unit, consumed by the
    // transport the same cycle). THE UNCONDITIONAL DRAIN of §5.3.3 — one ack
    // per cycle whenever one is presented, gated by nothing. Illegal to assert
    // while `!wr_ack_valid_q`, which this equality makes structural.
    output logic                          wr_ack_pop,

    // Pin query, MISS path in (REGISTERED forward). The set of the command
    // under tag lookup.
    input  logic                          lu_q_valid_q,
    input  logic [$clog2(LINES)-1:0]      lu_q_set_q,

    // Pin query, MISS path out (REGISTERED forward). Valid for one cycle, TWO
    // cycles after the presentation cycle — aligned with `l1_tag_array`'s
    // verdict for the same cycle's set.
    output logic                          lu_pin_valid_q,
    // The effective pin: chain pin OR non-zero write-ack count (§5.3.1).
    output logic                          lu_pinned_q,
    // The chain term alone, for stall attribution (chain-pin > write-ack-pin).
    output logic                          lu_chain_pinned_q,

    // Pin query, FILL-DEFER path in (REGISTERED forward). The set of the line
    // a fill would install.
    input  logic                          fl_q_valid_q,
    input  logic [$clog2(LINES)-1:0]      fl_q_set_q,

    // Pin query, FILL-DEFER path out (REGISTERED forward). Same schedule and
    // meaning as the miss path's.
    output logic                          fl_pin_valid_q,
    output logic                          fl_pinned_q,
    output logic                          fl_chain_pinned_q,

    // Backward control (COMBINATIONAL: driven by this unit, read by the cache
    // controller the same cycle). Asserted = the global outstanding-write cap
    // is reached = blocking (§5.3.2, reported as `WRITE_BUFFER_FULL`). Not
    // qualified by `wq_valid_q`, so it can be interrogated for a hypothetical
    // enqueue.
    output logic                          wq_cap_stall,

    // Status out (REGISTERED forward): the global outstanding-write total. Zero
    // is one of the terms of the cache's idle condition — a write that has left
    // the write queue but is not yet acked keeps the cache busy.
    output logic [$clog2(MAX_OUTSTANDING_WRITES+1)-1:0] wr_outstanding_q
);

    localparam int unsigned SET_W = $clog2(LINES);
    localparam int unsigned CNT_W = $clog2(MAX_OUTSTANDING_WRITES + 1);

    // Elaboration guards, in the house static-assert idiom.
    localparam int BAD_LINE_COUNT = ((1 << SET_W) != LINES) ? 1 : 0;
    localparam int BAD_CAP        = (MAX_OUTSTANDING_WRITES < 1) ? 1 : 0;
    generate
    if (BAD_LINE_COUNT != 0) begin : g_line_count_guard
        l1_pin_file_lines_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_CAP != 0) begin : g_cap_guard
        l1_pin_file_outstanding_write_cap_must_be_at_least_one u_static_assert ();
    end
    endgenerate

    localparam logic [CNT_W-1:0] CNT_ONE = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0] CNT_CAP = MAX_OUTSTANDING_WRITES[CNT_W-1:0];

    // ---- the ledger ---------------------------------------------------------
    // Flat packed vectors with variable part-select access. Whole-vector
    // synchronous reset is what makes RAM inference impossible and gives the
    // one-cycle clear (see WHY THE STORAGE IS A FLAT PACKED VECTOR).
    logic [LINES-1:0]         cpin_q;
    logic [LINES-1:0]         wpin_q;
    logic [LINES*CNT_W-1:0]   wcnt_q;

    // ---- the unconditional ack drain (§5.3.3) -------------------------------
    assign wr_ack_pop = wr_ack_valid_q;

    // ---- the write-ack pin: two independent read-modify-writes --------------
    // An enqueue and an ack can name the same set on one cycle, in which case
    // the count is unchanged and NEITHER arm writes — two part-select writes
    // to the same bits in one block would otherwise resolve by source order
    // rather than by arithmetic.
    logic             enq_same_set;
    logic             enq_apply;
    logic             ack_apply;
    logic [CNT_W-1:0] enq_cur;
    logic [CNT_W-1:0] ack_cur;

    assign enq_same_set = wq_valid_q && wr_ack_valid_q && (wq_set_q == wr_ack_set_q);
    assign enq_apply    = wq_valid_q     && !enq_same_set;
    assign ack_apply    = wr_ack_valid_q && !enq_same_set;
    assign enq_cur      = wcnt_q[wq_set_q*CNT_W +: CNT_W];
    assign ack_cur      = wcnt_q[wr_ack_set_q*CNT_W +: CNT_W];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wcnt_q <= '0;
            wpin_q <= '0;
        end else begin
            if (enq_apply) begin
                wcnt_q[wq_set_q*CNT_W +: CNT_W] <= enq_cur + CNT_ONE;
                wpin_q[wq_set_q]                <= 1'b1;
            end
            if (ack_apply) begin
                wcnt_q[wr_ack_set_q*CNT_W +: CNT_W] <= ack_cur - CNT_ONE;
                // The pin drops exactly when this ack retires the last
                // outstanding write for the set.
                wpin_q[wr_ack_set_q]                <= (ack_cur != CNT_ONE);
            end
        end
    end

    // ---- the global cap (§5.3.2) --------------------------------------------
    // The total moves only when exactly one of {enqueue, ack} happens: a
    // same-cycle pair is net zero whatever sets they name.
    assign wq_cap_stall = (wr_outstanding_q == CNT_CAP);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wr_outstanding_q <= '0;
        end else if (wq_valid_q && !wr_ack_valid_q) begin
            wr_outstanding_q <= wr_outstanding_q + CNT_ONE;
        end else if (wr_ack_valid_q && !wq_valid_q) begin
            wr_outstanding_q <= wr_outstanding_q - CNT_ONE;
        end
    end

    // ---- the chain pin ------------------------------------------------------
    // Set wins over clear (the same-set case is unreachable — see the input
    // contracts — and losing a pin is the unsafe direction).
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cpin_q <= '0;
        end else begin
            if (cpin_clr_valid_q) begin
                cpin_q[cpin_clr_set_q] <= 1'b0;
            end
            if (cpin_set_valid_q) begin
                cpin_q[cpin_set_set_q] <= 1'b1;
            end
        end
    end

    // ---- the two query pipelines --------------------------------------------
    // Stage 1 is the LINES:1 read muxes over the two pin vectors, sampled at
    // the presentation cycle so the answer is the state at the START of that
    // cycle. Stage 2 combines the reasons and re-registers, which is what puts
    // the answer on `l1_tag_array`'s N+2 schedule.
    logic lu_s1_valid_q;
    logic lu_s1_cpin_q;
    logic lu_s1_wpin_q;
    logic fl_s1_valid_q;
    logic fl_s1_cpin_q;
    logic fl_s1_wpin_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lu_s1_valid_q <= 1'b0;
            fl_s1_valid_q <= 1'b0;
        end else begin
            lu_s1_valid_q <= lu_q_valid_q;
            fl_s1_valid_q <= fl_q_valid_q;
        end
    end

    // no-reset: each stage-1 pin pair is read only while its own
    // *_s1_valid_q (reset) is set, and is loaded in full by every presented
    // query.
    always_ff @(posedge clk) begin
        if (lu_q_valid_q) begin
            lu_s1_cpin_q <= cpin_q[lu_q_set_q];
            lu_s1_wpin_q <= wpin_q[lu_q_set_q];
        end
        if (fl_q_valid_q) begin
            fl_s1_cpin_q <= cpin_q[fl_q_set_q];
            fl_s1_wpin_q <= wpin_q[fl_q_set_q];
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lu_pin_valid_q <= 1'b0;
            fl_pin_valid_q <= 1'b0;
        end else begin
            lu_pin_valid_q <= lu_s1_valid_q;
            fl_pin_valid_q <= fl_s1_valid_q;
        end
    end

    // no-reset: each result pair is read only while its own *_pin_valid_q
    // (reset) is set.
    always_ff @(posedge clk) begin
        if (lu_s1_valid_q) begin
            lu_pinned_q       <= lu_s1_cpin_q || lu_s1_wpin_q;
            lu_chain_pinned_q <= lu_s1_cpin_q;
        end
        if (fl_s1_valid_q) begin
            fl_pinned_q       <= fl_s1_cpin_q || fl_s1_wpin_q;
            fl_chain_pinned_q <= fl_s1_cpin_q;
        end
    end

endmodule
