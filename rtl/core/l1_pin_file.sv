// l1_pin_file — the L1 data cache's per-set PIN ledger (spec §5.3.1 *Line
// pinning*, §5.3.2 *Write-through pinning and the outstanding-write cap*,
// §5.3.3's unconditional write-ack drain). One chain-pin bit per set, one
// write-ack pin bit per set backed by the queue of enqueued-but-unacked
// write-throughs, the global `max_outstanding_writes` cap that bounds that
// queue, and two independent query ports.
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
// they are one ledger with one index domain. The sim keeps a literal per-set
// COUNT; RTL derives the only thing the pin needs from a queue instead (see
// THE OUTSTANDING-WRITE QUEUE) — the two are externally indistinguishable, and
// the TB's reference model deliberately keeps the counter form so that
// equivalence is what is being checked.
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
//   WRITE-ACK PIN — set while any write-through enqueued for that set has not
//     yet been acked. Non-zero from the enqueue until the ack. Its lifetime is
//     the store's durability window (§5.4's same-address store→load guarantee
//     is what rests on it).
//
// THE HANDOFF IS WHY THEY MUST NOT SHARE STATE. A write-allocate store miss
// (§5.3, *Write miss*) does BOTH on one cycle: its fill install starts a chain
// AND queues a write-through for the same set. If the two reasons were one
// counter or one bit, the transition between them would be a moment to get
// wrong; as two independent terms ORed at the query, the set is pinned by the
// chain from the install and by the write queue from the same enqueue, and
// there is no cycle in between for either to be low. The same holds in the
// other direction — the last secondary's drain clears the chain pin while the
// write is still unacked, and the set stays pinned until the ack. A directed
// TB case walks exactly that continuity, cycle by cycle.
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
// THE OUTSTANDING-WRITE QUEUE: WHY A FIFO OF SET INDICES *IS* A PER-SET COUNT
//
// §5.3.2 defines the write-ack pin as a per-set COUNT of enqueued-but-unacked
// write-throughs. The pin, however, never reads the count — it reads only
// "non-zero". That gap is what this representation exploits.
//
// THE ACKS ARE STRICTLY IN ORDER. The bus wrapper synthesizes one ack per
// write-through at the write burst's final-beat acceptance, in command order
// (§5.6.1), and `lsu_mem_if` pairs the retiring line address through its
// in-order issued-write-address queue; §5.6.1's same-port ordering is the root
// of both. The cache's enqueue order is the transport's issue order (the
// write-request queue between them is itself FIFO), so the set of
// enqueued-but-unacked write-throughs is a strict FIFO: entries join at the
// enqueue and leave, oldest first, at the ack.
//
// THEREFORE THE COUNT IS DERIVABLE. A set's count is the number of queue
// entries naming it, and "count non-zero" — the only thing §5.3.1 asks — is
// "some entry names it". So the ledger keeps the QUEUE plus the derived
// `wpin_q` bit vector, and no per-set arithmetic exists anywhere:
//
//   ENQUEUE — push `wq_set_q`; set `wpin_q[wq_set_q]`. A 1-of-LINES single-BIT
//     write with constant data. Nothing is read to produce it.
//   ACK — pop the head; clear `wpin_q[wr_ack_set_q]` iff NO REMAINING entry
//     names that set. "Remaining" excludes the head being popped and INCLUDES
//     an entry pushed on this same cycle, so the whole enqueue-and-ack-of-the-
//     same-set case is not a case at all: the push term matches and the pin
//     simply stays up. There is no cancellation rule to state, and no pair of
//     arms that could write one field in the wrong order — the push term is
//     what makes the set arm and the clear arm disjoint, so the write ordering
//     between them resolves nothing (it is a tiebreak for an unreachable case,
//     kept in the safe direction). Both express one rule; either alone would
//     hold, which is why only removing BOTH is observable.
//   CAP — `wq_cap_stall` is the queue's full flag; `wr_outstanding_q` is its
//     occupancy. The queue IS the cap, so the "overflow" that a per-set width
//     used to have to argue about cannot be expressed: an entry that does not
//     fit is an enqueue the contract already forbids.
//
// SCHEDULE-INVARIANT. The pin is set at the enqueue edge and cleared at the
// ack edge, exactly as before, and neither query pipeline is touched. Nothing
// externally observable moves by a cycle; this is a re-representation of the
// same ledger, and the TB pins that by keeping a COUNTER-based reference model
// and comparing every output every cycle. (The representation exists because a
// per-set count array under a variable-index read-modify-write — index → a
// LINES:1 read mux over the whole count vector → an add → a 1-of-LINES write
// decode back into that same vector — is several times the cycle budget at
// 150 MHz, while a match over a 32-entry queue is one equality and an OR.)
//
// WHICH SIGNAL DECIDES THE CLEAR. `wr_ack_set_q` — the port — decides, and the
// head is the cross-check, not the authority. Two reasons. §5.3.2/§5.6 define
// the ack's identity as the line address the transport pairs with it, so the
// port is the architecturally designated name of the set being retired and the
// queue is an RTL representation choice underneath it. And the failure
// directions are not symmetric: if head and port ever disagreed, deciding from
// the port leaves the popped head's entry unmatched and its pin standing (a
// spurious pin, which costs a stall), while deciding from the head would clear
// a pin the port says is still live (a lost pin, which permits an eviction
// with a write in flight and breaks §5.4). That is the same asymmetry the
// chain pin's "set wins over clear" rule is built on. The equality
// `wq_ent_q[0] == wr_ack_set_q` on every ack is an INVARIANT of the in-order
// contract; the TB asserts it directly, and it becomes an SVA property when
// the unit settles.
//
// UNDERFLOW IS IMPOSSIBLE BY CONTRACT: every ack retires a write-through that
// was enqueued for that set. The sim asserts both directions; here they are
// unguarded input contracts, checked by the TB and by the future SVA rather
// than by logic that would cost area to enforce something that cannot happen.
//
// ---------------------------------------------------------------------
// WHY THE QUEUE IS BUILT HERE AND NOT INSTANTIATED FROM `rtl/common/`
//
// The reuse rule (rtl_coding_standard.md) asks for `fifo_reg` before any
// private queue, and `fifo_reg` genuinely does not fit — the justification the
// rule requires:
//
//   - WHAT THIS NEEDS IS NOT A FIFO READ. Every ack compares the acked set
//     against EVERY entry at once. `fifo_reg` publishes only its head; its
//     entry array is internal by design and no port exposes it, because the
//     one operation this unit performs is not a queue operation at all.
//   - EXPOSING THE ENTRIES WOULD BREAK A DOCUMENTED CONTRACT. `fifo_reg` and
//     `fifo_ram` are specified as PORT-IDENTICAL so a queue can be re-pointed
//     between them by changing the module name (the `fifo_equiv` TB is what
//     holds that), and an entries port is un-implementable in the RAM-backed
//     sibling — its entries are inside a `prim_ram_sdp` block with one read
//     port. Adding it to one of the pair would either fork the contract or
//     require a fiction in the other.
//   - THE BLAST RADIUS IS ALL OF THEM. A new output port means every existing
//     `fifo_reg` instance in the tree needs an explicit empty connection to
//     stay Verilator `PINMISSING`-clean, i.e. edits to unrelated units to
//     serve one client.
//
// So the entries live here, in the same head-compacted shape `fifo_reg`
// documents (slot 0 is the head; a pop shifts every slot down; a push writes
// the lowest free slot), which keeps the valid mask a thermometer and the
// match a flat AND-OR. If a second unit ever wants the same outstanding-set
// match, this is the structure to hoist into `rtl/common/`; one client is not
// enough to justify a generic module and its ladder.
//
// ---------------------------------------------------------------------
// WHY THE STORAGE IS FABRIC AND NOT A RAM
//
// The two pin vectors are flat packed vectors with decoded single-bit enables;
// the write queue is a small unpacked array of set indices. Nothing here may
// be inferred into block RAM — the P13 verdict-sidecar failure class, whose
// fix was this same flat-vector-with-decoded-enables form. Three independent
// reasons, any one sufficient:
//
//   - RESET. The whole pin ledger clears in ONE cycle. Block RAM has no reset
//     (`prim_ram_sdp`'s all-zero state is a POWER-UP property, artifact 4), so
//     a RAM-resident ledger could not be cleared at all without a LINES-cycle
//     sweep — the same argument that keeps `l1_tag_array`'s valid bits out of
//     its RAM word.
//   - CONCURRENCY. One cycle can carry an enqueue for one set AND an ack for
//     another: two single-bit writes to the same vector. A single-port RAM
//     cannot serve them, and a wrapper that could would be two blocks and a
//     hazard argument for a structure that fits in flops.
//   - QUERIES. Two query ports read the pin vectors every cycle alongside
//     those writes. That is four accesses per cycle to one structure.
//
// The write queue is additionally un-inferrable by shape: every entry is read
// in parallel on every ack and every entry shifts on every pop, so there is no
// addressed read port to map at all.
//
// The `wpin_q` vector is what keeps the query ports cheap: the queries need
// only "does any outstanding write name this set", so a one-bit-per-set
// derived vector is maintained beside the queue and the query muxes are
// LINES:1 over TWO bits. It is derived state and therefore a drift risk, which
// the TB closes by checking the queried pin against an independently modelled
// count on every cycle.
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
//   - `wr_ack_valid_q` is presented only while a write-through is outstanding,
//     and `wr_ack_set_q` names the set of the OLDEST one (the in-order ack
//     contract, §5.6.1 — the queue head is the same set).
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
    // set-indexed throughout and never sees an address. This port, not the
    // queue head, decides which pin the ack may clear (see WHICH SIGNAL
    // DECIDES THE CLEAR).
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
    // The effective pin: chain pin OR an outstanding write-through (§5.3.1).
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

    // Status out (REGISTERED forward): the global outstanding-write total —
    // the queue's occupancy. Zero is one of the terms of the cache's idle
    // condition; a write that has left the write queue but is not yet acked
    // keeps the cache busy.
    output logic [$clog2(MAX_OUTSTANDING_WRITES+1)-1:0] wr_outstanding_q
);

    localparam int unsigned SET_W = $clog2(LINES);
    localparam int unsigned CNT_W = $clog2(MAX_OUTSTANDING_WRITES + 1);
    localparam int unsigned WQ_D  = MAX_OUTSTANDING_WRITES;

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

    // ---- the pin vectors ----------------------------------------------------
    // Flat packed vectors with variable part-select access. Whole-vector
    // synchronous reset is what makes RAM inference impossible and gives the
    // one-cycle clear (see WHY THE STORAGE IS FABRIC AND NOT A RAM).
    logic [LINES-1:0] cpin_q;
    logic [LINES-1:0] wpin_q;

    // ---- the outstanding-write queue ----------------------------------------
    // Head-compacted: slot 0 is the oldest entry, a pop shifts every slot down
    // one, a push writes the lowest free slot. `wq_vld_q` is therefore a
    // thermometer, which makes the match mask a bare register bit.
    logic [SET_W-1:0] wq_ent_q [WQ_D];
    logic [WQ_D-1:0]  wq_vld_q;

    // ---- the unconditional ack drain (§5.3.3) -------------------------------
    assign wr_ack_pop = wr_ack_valid_q;

    logic ack_pop;
    assign ack_pop = wr_ack_valid_q;

    // ---- queue control ------------------------------------------------------
    // `wq_occ` is the validity thermometer after this cycle's pop; the pushed
    // entry lands in its lowest clear bit.
    logic [WQ_D-1:0]  wq_vld_shift;
    logic [WQ_D-1:0]  wq_occ;
    logic [WQ_D-1:0]  wq_ins_oh;
    logic [SET_W-1:0] wq_ent_shift [WQ_D];

    always_comb begin
        wq_vld_shift = '0;
        for (int unsigned i = 0; i + 1 < WQ_D; i++) begin
            wq_vld_shift[i] = wq_vld_q[i+1];
        end

        wq_occ = ack_pop ? wq_vld_shift : wq_vld_q;

        wq_ins_oh    = '0;
        wq_ins_oh[0] = wq_valid_q && !wq_occ[0];
        for (int unsigned i = 1; i < WQ_D; i++) begin
            wq_ins_oh[i] = wq_valid_q && !wq_occ[i] && wq_occ[i-1];
        end
    end

    always_comb begin
        // Default: every slot holds. The tail slot has no successor, so it is
        // the only one the shift leaves alone.
        for (int unsigned i = 0; i < WQ_D; i++) begin
            wq_ent_shift[i] = wq_ent_q[i];
        end
        for (int unsigned i = 0; i + 1 < WQ_D; i++) begin
            wq_ent_shift[i] = wq_ent_q[i+1];
        end
    end

    // no-reset: wq_ent_q[i] is consulted only while wq_vld_q[i] (reset) is set,
    // and every slot is loaded in full by the push that validates it.
    always_ff @(posedge clk) begin
        for (int unsigned i = 0; i < WQ_D; i++) begin
            if (wq_ins_oh[i]) begin
                wq_ent_q[i] <= wq_set_q;
            end else if (ack_pop) begin
                wq_ent_q[i] <= wq_ent_shift[i];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wq_vld_q         <= '0;
            wr_outstanding_q <= '0;
        end else begin
            wq_vld_q <= wq_occ | wq_ins_oh;
            // The total moves only when exactly one of {enqueue, ack} happens:
            // a same-cycle pair is net zero whatever sets they name. This is
            // the same push/pop pair that advances the thermometer beside it.
            if (wq_valid_q && !ack_pop) begin
                wr_outstanding_q <= wr_outstanding_q + CNT_ONE;
            end else if (ack_pop && !wq_valid_q) begin
                wr_outstanding_q <= wr_outstanding_q - CNT_ONE;
            end
        end
    end

    // ---- the global cap (§5.3.2): the queue IS the cap -----------------------
    assign wq_cap_stall = wq_vld_q[WQ_D-1];

    // ---- the write-ack pin --------------------------------------------------
    // The ack clears the pin only if NO write-through for that set survives
    // this cycle: every valid entry except the head being popped, plus the
    // entry pushed on this same cycle. The same-set enqueue-and-ack case falls
    // out of that push term rather than being a rule of its own.
    logic ack_match;
    logic ack_clear;

    always_comb begin
        ack_match = wq_valid_q && (wq_set_q == wr_ack_set_q);
        for (int unsigned i = 1; i < WQ_D; i++) begin
            if (wq_vld_q[i] && (wq_ent_q[i] == wr_ack_set_q)) begin
                ack_match = 1'b1;
            end
        end
    end

    assign ack_clear = wr_ack_valid_q && !ack_match;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wpin_q <= '0;
        end else begin
            // The two arms are already disjoint: the only way they name one
            // set is `wq_set_q == wr_ack_set_q`, and the match's push term
            // makes `ack_clear` low exactly then. Clear-first/set-second is the
            // tiebreak for a case that cannot arise, chosen in the safe
            // direction for the same reason the chain pin's is — a spurious pin
            // costs a stall, a lost one permits an eviction.
            if (ack_clear) begin
                wpin_q[wr_ack_set_q] <= 1'b0;
            end
            if (wq_valid_q) begin
                wpin_q[wq_set_q] <= 1'b1;
            end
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
