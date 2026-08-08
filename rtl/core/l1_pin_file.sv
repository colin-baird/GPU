// l1_pin_file — the L1 data cache's per-set PIN ledger (spec §5.3.1 *Line
// pinning*). One chain-pin bit per set and two independent query ports.
//
// It answers exactly one question — "is this set un-evictable right now?" —
// and owns exactly the state §5.3.1 defines as the pin. It knows nothing about
// MSHRs, chains, tags, lines or the transport's queues: the chain pin arrives
// as a set/clear command from the cache controller (which is what knows a fill
// is installing and what `l1_mshr`'s `erd_chained_q` / `drain_last_q` said
// about the chain). That is deliberate — the pin is per-SET state over LINES
// sets, while everything that causes it is per-LINE state over a handful of
// entries.
//
// Sim mirror: `CacheTag::pinned` and `L1Cache::is_pinned()`
// (sim/src/timing/cache.cpp). The sim carries the bit inside its tag array;
// RTL keeps it here because it is updated on cycles that have nothing to do
// with a tag lookup and read by nothing that a tag lookup reads.
//
// ---------------------------------------------------------------------
// ONE PIN REASON, AND WHY QUEUING A WRITE PINS NOTHING
//
// §5.3.1: a set is pinned for exactly one reason, the CHAIN PIN — set by EVERY
// primary fill install, cleared when that primary and its whole dependent
// chain have drained (the primary is the first member of its own chain). Its
// lifetime is the chain's, and its whole purpose is to keep the line the chain
// is draining against resident for the length of the drain — which, since the
// install and the drains are separate operations on the array's port, includes
// the primary's own drain. The pin is therefore load-bearing for DATA
// CORRECTNESS and not only for ordering: nothing else holds an
// installed-but-not-yet-read line against a competing install into its set.
//
// A write-through pins nothing. Under write-around (§5.3, *Write miss*) the
// written line is usually not resident at all, and the §5.4 store→load
// ordering a residency lock would buy is provided at the external port
// instead: the read-ordering screen holds a read behind any buffered write to
// its line (§5.3.2), and the f2h_sdram port executes overlapping requests in
// the order it receives them (§5.6.1). So this ledger has no write side, no
// outstanding-write accounting and no ack channel.
//
// ---------------------------------------------------------------------
// WHY THE STORAGE IS FABRIC AND NOT A RAM
//
// The pin vector is a flat packed vector with decoded single-bit enables.
// Nothing here may be inferred into block RAM — the P13 verdict-sidecar
// failure class, whose fix was this same flat-vector-with-decoded-enables
// form. Three independent reasons, any one sufficient:
//
//   - RESET. The whole ledger clears in ONE cycle. Block RAM has no reset
//     (`prim_ram_sdp`'s all-zero state is a POWER-UP property, artifact 4), so
//     a RAM-resident ledger could not be cleared at all without a LINES-cycle
//     sweep — the same argument that keeps `l1_tag_array`'s valid bits out of
//     its RAM word.
//   - CONCURRENCY. One cycle can carry a set for one set AND a clear for
//     another: two single-bit writes to the same vector. A single-port RAM
//     cannot serve them, and a wrapper that could would be two blocks and a
//     hazard argument for a structure that fits in flops.
//   - QUERIES. Two query ports read the vector every cycle alongside those
//     writes. That is four accesses per cycle to one structure.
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
// is one more LINES:1 mux of one bit.
//
// AT N+2 because that is when `l1_tag_array` publishes its verdict, and the
// stall decision is a conjunction of the two: "the set is valid AND holds a
// different tag AND is pinned" needs all three terms on ONE cycle. Both units
// resolve against the state at the START of the presentation cycle N — the
// sim's `is_pinned(set)` reads committed state in the tick that processes the
// command, exactly as its tag read does — so aligning the DELIVERY costs the
// controller nothing and saves it a rank. Stage 1 is the LINES:1 read mux;
// stage 2 re-registers it, which is what puts the answer on the tag array's
// schedule. With one pin reason there is nothing to attribute, so each port
// publishes one bit.
//
// A command or fill presented at N sees pin state that does NOT include a
// set or clear presented at N — those commit at the edge ending N and are
// visible from N+1, which is the same schedule as a tag install.
//
// ---------------------------------------------------------------------
// INPUT CONTRACTS (unguarded — the producer owns them)
//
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
    parameter int unsigned LINES = 256
) (
    input  logic                     clk,
    input  logic                     rst_n,

    // Chain-pin set in (REGISTERED forward: the cache controller's flop
    // outputs). Asserted on the cycle a primary fill INSTALLS — every install,
    // chained or not (§5.3.1).
    input  logic                     cpin_set_valid_q,
    input  logic [$clog2(LINES)-1:0] cpin_set_set_q,

    // Chain-pin clear in (REGISTERED forward). Asserted on the cycle the LAST
    // member of a chain drains — the last secondary, or the primary itself if
    // its chain is empty.
    input  logic                     cpin_clr_valid_q,
    input  logic [$clog2(LINES)-1:0] cpin_clr_set_q,

    // Pin query, MISS path in (REGISTERED forward). The set of the command
    // under tag lookup.
    input  logic                     lu_q_valid_q,
    input  logic [$clog2(LINES)-1:0] lu_q_set_q,

    // Pin query, MISS path out (REGISTERED forward). Valid for one cycle, TWO
    // cycles after the presentation cycle — aligned with `l1_tag_array`'s
    // verdict for the same cycle's set.
    output logic                     lu_pin_valid_q,
    output logic                     lu_pinned_q,

    // Pin query, FILL-DEFER path in (REGISTERED forward). The set of the line
    // a fill would install.
    input  logic                     fl_q_valid_q,
    input  logic [$clog2(LINES)-1:0] fl_q_set_q,

    // Pin query, FILL-DEFER path out (REGISTERED forward). Same schedule and
    // meaning as the miss path's.
    output logic                     fl_pin_valid_q,
    output logic                     fl_pinned_q
);

    localparam int unsigned SET_W = $clog2(LINES);

    // Elaboration guard, in the house static-assert idiom.
    localparam int BAD_LINE_COUNT = ((1 << SET_W) != LINES) ? 1 : 0;
    generate
    if (BAD_LINE_COUNT != 0) begin : g_line_count_guard
        l1_pin_file_lines_must_be_a_power_of_two u_static_assert ();
    end
    endgenerate

    // ---- the pin vector -----------------------------------------------------
    // A flat packed vector with variable part-select access. Whole-vector
    // synchronous reset is what makes RAM inference impossible and gives the
    // one-cycle clear (see WHY THE STORAGE IS FABRIC AND NOT A RAM).
    logic [LINES-1:0] cpin_q;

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
    // Stage 1 is the LINES:1 read mux, sampled at the presentation cycle so the
    // answer is the state at the START of that cycle. Stage 2 re-registers,
    // which is what puts the answer on `l1_tag_array`'s N+2 schedule.
    logic lu_s1_valid_q;
    logic lu_s1_cpin_q;
    logic fl_s1_valid_q;
    logic fl_s1_cpin_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lu_s1_valid_q <= 1'b0;
            fl_s1_valid_q <= 1'b0;
        end else begin
            lu_s1_valid_q <= lu_q_valid_q;
            fl_s1_valid_q <= fl_q_valid_q;
        end
    end

    // no-reset: each stage-1 pin bit is read only while its own
    // *_s1_valid_q (reset) is set, and is loaded by every presented query.
    always_ff @(posedge clk) begin
        if (lu_q_valid_q) begin
            lu_s1_cpin_q <= cpin_q[lu_q_set_q];
        end
        if (fl_q_valid_q) begin
            fl_s1_cpin_q <= cpin_q[fl_q_set_q];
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

    // no-reset: each result is read only while its own *_pin_valid_q (reset)
    // is set.
    always_ff @(posedge clk) begin
        if (lu_s1_valid_q) begin
            lu_pinned_q <= lu_s1_cpin_q;
        end
        if (fl_s1_valid_q) begin
            fl_pinned_q <= fl_s1_cpin_q;
        end
    end

endmodule
