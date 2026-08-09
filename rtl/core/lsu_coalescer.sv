// lsu_coalescer — the COALESCING UNIT (spec §5.2, §5.2.1's claim gate,
// §5.3.3's coalescing↔cache boundary). It stands between the address-generation
// FIFO and the L1 data cache and answers one question per cycle it is working:
// "which 128-byte line does this warp touch next, and which of its lanes ride
// that line?"
//
// It owns three things and nothing else:
//
//   THE WORKING REGISTER   one warp's 32 addresses and 32 store words, unloaded
//                          from the FIFO eight lanes per beat over four beats.
//                          This is the sim's `current_entry_`, and it is the
//                          ONLY copy of the warp's operand vectors in this
//                          unit.
//   THE RESIDUAL MASK      the lanes of that warp not yet serviced, seeded from
//                          the entry's ACTIVE mask (§2.6) at unload and cleared
//                          per retired line request.
//   THE PRESENTATION       the registered command slot §5.3.3 requires on the
//                          cache's client face. These flops ARE the slot; the
//                          cache keeps no copy of it.
//
// Sim mirror: `CoalescingUnit` (sim/src/timing/coalescing_unit.cpp). Its
// `leader_match_mask()` is the single source of truth for the GROUPING this
// unit must reproduce — one election here is one iteration of that function.
// The sim resolves an entry pull, a claim and a line request inside one tick;
// here each is a cycle with a published schedule, and the divergences that
// follow from that are enumerated below rather than absorbed.
//
// ---------------------------------------------------------------------
// THE ELECTION, AND WHY THE WIDE PINS DO NOT MOVE WITH IT
//
// §5.2's minimum-line-request rule, as three steps over the working register
// and the residual, cut into TWO CYCLES at the leader's line address:
//
//   SEED EDGE (the edge that ENTERS elect, not a cycle of its own)
//   1. LEADER      the lowest set residual lane — a priority encode over the
//                  residual mask alone, so lowest-index leadership is a
//                  property of the formula rather than of a sweep direction.
//                  It is REGISTERED in `leader_oh_q`, and the encode reads
//                  `residual_d` — the residual's own next value — at the very
//                  edge that loads the residual. The unload's last beat and a
//                  retire's outcome are the ONLY two edges that move the
//                  residual and are EXACTLY the two edges that enter ELECT, so
//                  `leader_oh_q == priority_encode(residual_q)` holds for the
//                  whole ELECT cycle by construction, at the cost of 32 flops
//                  and no cycle at all.
//   ELECT CYCLE
//   2. LEADER LINE the leader's line address (`addr[ADDR_W-1:OFF_W]`), selected
//                  by AND-ORing the address columns against the REGISTERED
//                  one-hot: LINE_ADDR_W one-bit reductions, not a 25-bit 32:1
//                  mux. REGISTERED, into `cmd_line_addr_q` — the presentation's
//                  own line pin serves as the leader-line register, so this
//                  half of the split costs no wide flop.
//   MATCH CYCLE
//   3. MATCH       every residual lane whose line address EQUALS the REGISTERED
//                  leader line — 32 parallel equality compares, a 1-to-N
//                  broadcast, never associative matching (§5.2 says so
//                  outright) — ANDed with the residual into `cmd_mask_q`.
//
// The residual the election reads is SETTLED: it moves only at the unload's
// seeding edge and at a retire's outcome edge, never inside the ELECT/MATCH
// pair, so no outcome pin appears anywhere in the election cone. The leader
// one-hot is settled for the same reason and over the same window.
//
// Only `{line_addr, mask, valid}` change between one warp's line requests. The
// PER-LANE BYTE OFFSETS and the PER-LANE STORE WORDS are driven for ALL 32
// lanes straight out of the working register and are WARP-CONSTANT for the
// whole entry: the cache reads only the lanes named by `cmd_mask_q`, so the
// lanes belonging to some other group of the same warp are ignored rather than
// wrong. That is what keeps the second copy of a warp's operand vectors — the
// ~2 K flops a per-request packing register would cost — out of this design
// entirely. The two pins are pure bit-slices of flops, which is why they keep
// their `_q` classification with no logic behind them.
//
// ---------------------------------------------------------------------
// THE CLIENT-FACE PROTOCOL, AS A REGISTERED PRODUCER CAN ACTUALLY DRIVE IT
//
// `lsu_l1`'s client face has two distinct events and the producer must separate
// them, because they are three or more cycles apart:
//
//   ACCEPTANCE   `cmd_valid_q && !cmd_stall`. This is exactly the cache's
//                internal `lu_accept` (`cmd_stall = busy_q || tg_cmd_stall`,
//                `lu_accept = cmd_valid_q && !busy_q && !tg_cmd_stall`), so the
//                producer can read it same-cycle and it cannot disagree.
//   OUTCOME      `cmd_done_q`, one registered pulse, with `cmd_retry_q`
//                distinguishing "re-present the SAME command" (LINE_PINNED /
//                TAG_STALE) from "retired".
//
// VALID FALLS AT ACCEPTANCE + 1; THE FIELDS DO NOT. `cmd_stall` is asserted for
// the whole attempt window and falls again on the OUTCOME cycle — and on that
// cycle the cache's `busy_q` has already cleared, so a `cmd_valid_q` still
// standing there would be accepted a SECOND time. A registered producer learns
// of the outcome on the cycle it happens and can only change pins for the cycle
// after, so holding valid through the window is not an option it has: this unit
// drops `cmd_valid_q` the cycle after acceptance and holds every DATA field
// unchanged until the outcome is known. That is safe against everything the
// cache reads from the slot after acceptance — the tag lookup at N, the MSHR's
// allocate meta, and the array command rank's load all read the FIELDS, while
// `cmd_valid_q` itself is masked by the cache's own `busy_q` for the entire
// window. This section is the CANONICAL producer-side statement of the
// two-clock protocol; `lsu_l1`'s THE CLIENT FACE IS MEMORYLESS states the
// consumer's side of the same shape.
//
// Neither outcome presents ON the outcome cycle, and the two then diverge:
// a RETRY re-raises valid at OUTCOME+1 with the presentation registers
// deliberately untouched — nothing is re-elected, which is why the retry path
// is the cheap one — while a RETIRE walks the ELECT/MATCH pair for the lanes
// that are left and re-presents at OUTCOME+3. Both delays sit inside the
// cache's own ~6-cycle acceptance cadence for a port-consuming command; this
// loop is not the bottleneck and was not shaped as though it were.
//
// WHAT THE CACHE SNAPSHOTS, AND WHEN. Holding the fields to the outcome is not
// belt and braces: `lsu_l1` copies the whole wide record into the MSHR at its
// ALLOCATE and into the array's operand record at its GRANT, both strictly
// inside the attempt window, and replays those copies cycles later. A producer
// that moved its pins before the outcome would corrupt a drain that has not
// happened yet.
//
// ---------------------------------------------------------------------
// THE FLOW, PER FIFO ENTRY
//
//   IDLE     A visible meta head (`mh_valid_q`) starts an entry — UNLESS it is
//            a LOAD whose warp's gather buffer is busy. §5.2.1's structural
//            hazard is tested HERE, before the entry is touched, which is what
//            keeps a blocked load OCCUPYING THE FIFO exactly as the sim's
//            claim-before-pop does: `CoalescingUnit::evaluate` returns without
//            popping while `gather_file_.current_busy(warp)`, counting the
//            cycle as `gather_buffer_stall_cycles`, and the addr-FIFO
//            occupancy a scheduler issue gate reads is the same on both sides
//            as a result. A fully inactive LOAD waits on the gate too even
//            though it will never claim — again the sim's behavior, which
//            tests the direction before it knows the mask.
//   UNLOAD   BEATS cycles, one `bh_pop` each, filling the working register
//            eight lanes at a time; `mh_pop` rides the last beat, which is also
//            where the meta is latched, the residual is seeded from
//            `mh_mask_q`, and a LOAD's gather claim is armed — stores claim
//            nothing, and an `x0`-destination load STILL claims, because
//            §5.2.1's drop rule executes at the gather file, on completion, not
//            here. The last beat is the one event that happens exactly once per
//            entry, which is why the claim hangs off it rather than off an
//            election cycle. A FULLY INACTIVE entry (seed == 0, a divergent op
//            with no live lane) completes right here: no line request, no
//            gather claim, next entry. §5.2's residual seed is what makes that
//            fall out rather than needing a special case downstream.
//   ELECT    AND-OR the leader's line address out of the working register,
//            against the one-hot registered on the edge that entered this
//            cycle, and register the result. The working register is complete
//            only at the unload's closing edge, so the first election cannot
//            start before this cycle; every later one is entered from a retire.
//            `gcl_valid_q` stands here on the first.
//   MATCH    Compare all 32 lanes against the registered leader line, register
//            the group mask, raise valid for the cycle after.
//   PRESENT  The slot stands until acceptance.
//   WAIT     The slot's valid is down, its fields held, until the outcome.
//            Retire clears the matched lanes from the residual and re-enters
//            ELECT for what remains; retry re-presents the identical group with
//            no election at all. An empty residual ends the entry.
//
// BLOCKING PER WARP (§5.2) is structural here rather than enforced: there is
// one working register and one residual, so the next entry cannot start until
// this one's last line request has retired.
//
// THE CLAIM HAZARD IS TESTED IN EXACTLY ONE PLACE, and a second test at the
// pulse would be dead logic rather than insurance. This unit is the ONLY
// claimer of a gather buffer, so `gb_busy_q[w]` can rise only as a consequence
// of its own pulse; and between the IDLE gate and that pulse the unit is never
// back at IDLE (it is unloading the whole way), so no second entry can slip in
// and claim the buffer in the window. The registered
// lag on `gb_busy_q` only ever holds the bit HIGH a cycle longer, which delays
// a start rather than admitting one.
//
// ---------------------------------------------------------------------
// TIMING POSTURE OF THE ELECTION CONE
//
// The election is cut into three cones, at two places, and each cut was made
// against a measurement rather than an estimate (probe P25; the round-by-round
// record lives in `rtl/synth/probes/README.md` and its `expected.json`).
//
// The ONE-CYCLE form — retire fold -> priority encode -> AND-OR line select ->
// 32 equality compares -> the presentation registers — is 10.64 ns of data
// delay against a 6.667 ns period, with its worst launch on the OUTCOME pin
// itself. Cutting it once, at the leader's line address, leaves 6.62 ns in the
// half that runs encode -> select. Cutting it a second time, at the leader
// ONE-HOT, is what the shipped shape does, and the three cones are:
//
//   SEED   `residual_q` & ~`cmd_mask_q` (or `mh_mask_q`) -> priority encode ->
//          `leader_oh_q`. The fold is one AND-NOT between two flops, absorbed
//          into the encode's first LUT rank. No outcome pin launches into it —
//          `cmd_done_q` reaches only the register's enable.
//   ELECT  `leader_oh_q` + `lane_addr_q` -> 25 one-bit AND-OR column
//          reductions -> `cmd_line_addr_q`. Four levels, and the widest of the
//          three: measured at 4.54 ns of the one-cut form's 6.62.
//   MATCH  `cmd_line_addr_q` + `lane_addr_q` -> 32 x LINE_ADDR_W compares ->
//          mask AND -> `cmd_mask_q`. Three levels off a 25-bit broadcast,
//          measured at 5.55 ns — the binding cone of the shipped shape.
//
// WHY THE COLUMN SELECT STAYED IN ELECT. The other way to shorten the one-cut
// ELECT half is to register `leader_oh` at the ELECT edge and run the AND-OR
// in the MATCH cycle instead. That is refused by the MATCH measurement above:
// the compares would have to source the leader line COMBINATIONALLY from the
// same AND-OR, putting 4.5 ns of column reduction in series with 5.5 ns of
// compare — ~10 ns, back where the one-cycle form started. The only form that
// keeps select and compare genuinely parallel is a per-lane compare of every
// lane's line against every other lane's, picked by `leader_oh` — a 32 x 32
// pairwise comparator matrix, which is both a thousand 25-bit comparators and
// exactly the associative matching §5.2 forbids. Registering the one-hot one
// edge EARLIER instead leaves the select and the compare in the separate
// cycles they were already in, for the same 32 flops and no cycle at all.
//
// The first cut cost one cycle before the first line request and two between
// consecutive ones (the retire no longer elects on the outcome edge), all of it
// inside the cache's own acceptance cadence — see divergence K1/K3 below. The
// second cut is SCHEDULE-FREE: it moves an encode onto an edge the residual was
// already taking, so ELECT and MATCH stay one cycle each.
//
// ---------------------------------------------------------------------
// THE TAG CONVENTION
//
// `cmd_tag_q` carries the CLAIMING WARP'S ID in its low WARP_W bits, zero
// above. The cache treats the tag as opaque and echoes it on the gather
// writeback (`wb_tag_q`), where the gather file decodes the same low bits to
// pick the buffer. Everything else the writeback needs — destination register,
// expected mask — is latched at the CLAIM instead of riding the tag, which is
// what keeps the tag this narrow.
//
// ---------------------------------------------------------------------
// REGISTERED DIVERGENCES FROM THE TIMING MODEL (small-divergence policy)
//
//   K1  WARP PULL -> FIRST LINE REQUEST. Sim: the entry is pulled and its first
//       command staged in one tick. Here the pull spans the unload — BEATS
//       cycles, the meta pop riding the last — and the first command stands
//       THREE cycles after the meta pop (ELECT, MATCH, the registered rise):
//       BEATS+2 cycles measured from the unload's first cycle, which is the
//       form the composed pins use. The GATHER-BUSY WAIT IS NOT PART OF THIS
//       NUMBER on either side: both implementations hold the entry in the FIFO
//       until the buffer frees and only then pull, so the divergence is the
//       fixed BEATS+2, not a hazard-dependent one. Hidden under the cache's
//       acceptance cadence for every warp after the first.
//   K2  LINE-REQUEST CADENCE. Sim: one accepted request per cycle. Here: the
//       cache's own client cadence, which is already a registered divergence of
//       that unit and is not re-litigated here.
//   K3  ELECTION PIPELINING (landed at the P24 round-2 timing remedy). A
//       RETIRED line request's successor stands at OUTCOME+3 rather than
//       OUTCOME+1: the retire commits the residual on the outcome edge and the
//       ELECT/MATCH pair follows. A RETRIED one is unaffected at OUTCOME+1 —
//       it re-presents registers that were never disturbed. Both are inside the
//       ~6-cycle cadence the cache imposes on the same client face, so neither
//       is observable in throughput.
//
// NOT A DIVERGENCE: FIFO OCCUPANCY UNDER THE CLAIM HAZARD. The gate sits at
// IDLE, before the entry is touched, so a load blocked on a busy gather buffer
// leaves its entry queued exactly as the sim's claim-before-pop does and the
// addr-FIFO occupancy a scheduler issue gate reads matches tick for tick.
//
// ---------------------------------------------------------------------
// CHANNEL CONTRACTS (timing_discipline.md classification, per port group)
//
//   - mh_*_q / bh_*_q: REGISTERED forward, show-ahead FIFO heads.
//   - bh_pop / mh_pop: COMBINATIONAL backward (producer = this unit, consumer =
//     the addr FIFO). Each is illegal while its head is invalid.
//   - gcl_*_q: REGISTERED forward, a one-cycle valid pulse.
//   - gb_busy_q: REGISTERED forward from the gather file (asserted = blocking).
//   - cmd_*_q: REGISTERED forward — this unit's flops ARE §5.3.3's command
//     slot. cmd_stall: COMBINATIONAL backward from the cache.
//   - cmd_done_q / cmd_retry_q / cmd_reason_q: REGISTERED forward, the outcome.
//
// INPUT CONTRACTS (the producer owns them)
//
//   - A VISIBLE META HEAD IMPLIES ITS BEATS ARE QUEUED. `lsu_agen` pushes an
//     entry's meta record on the same cycle as its LAST beat, so `mh_valid_q`
//     cannot rise before all BEATS beats are in the FIFO ahead of any later
//     entry's. The unload's BEATS-cycle occupancy — and therefore K1 — rests on
//     that. The beat advance is still qualified by `bh_valid_q`, so a violation
//     stalls the unload instead of latching a phantom beat into the working
//     register; that qualification cannot change behavior under a conforming
//     producer, and silent operand corruption is the one failure mode worth
//     spending a gate to exclude.
//   - The meta head does not retract: `mh_valid_q` stays asserted from the
//     cycle this unit observes it until its `mh_pop`.
//   - Every active lane's address is naturally aligned for `mh_size_q` and
//     therefore lies wholly inside one line (§5.1); inactive lanes are
//     don't-care and are excluded by the residual seed before they can be read.
//   - `gb_busy_q` reflects a claim by the cycle after `gcl_valid_q`. Nothing
//     here re-tests it inside an entry, and the next entry's gate is at least
//     BEATS+1 cycles later, so the registered lag is never raced.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module lsu_coalescer #(
    // Lanes per warp (spec WARP_SIZE).
    parameter int unsigned LANES        = 32,
    // Lanes carried per addr-FIFO beat record — the standing AGEN cadence.
    // BEATS = LANES / BEAT_LANES.
    parameter int unsigned BEAT_LANES   = 8,
    // Per-lane address and store-word width.
    parameter int unsigned WORD_W       = 32,
    parameter int unsigned ADDR_W       = lsu_pkg::ADDR_W,
    parameter int unsigned LINE_BYTES   = lsu_pkg::LINE_BYTES,
    // Resident warps = gather buffers (§5.2.1, one per warp slot).
    parameter int unsigned NUM_WARPS    = lsu_pkg::NUM_WARPS,
    parameter int unsigned WARP_W       = lsu_pkg::WARP_W,
    // Opaque per-command tag on the cache's client face.
    parameter int unsigned CLIENT_TAG_W = 16
) (
    input  logic                                 clk,
    input  logic                                 rst_n,

    // -----------------------------------------------------------------
    // Address-FIFO face — the two heads in (REGISTERED forward, show-ahead)
    // -----------------------------------------------------------------
    // The meta head describes the entry; the beat head carries its operand
    // vectors, BEAT_LANES lanes at a time: addresses in the low half (lane j of
    // the beat at [j*ADDR_W +: ADDR_W]), store words in the high half.
    input  logic                                 mh_valid_q,
    input  logic [WARP_W-1:0]                    mh_warp_q,
    input  logic [4:0]                           mh_dest_q,
    input  logic                                 mh_is_store_q,
    input  logic [1:0]                           mh_size_q,
    input  logic                                 mh_signed_q,
    input  logic [LANES-1:0]                     mh_mask_q,
    input  logic                                 bh_valid_q,
    input  logic [BEAT_LANES*(ADDR_W+WORD_W)-1:0] bh_data_q,

    // Address-FIFO face — the pops (COMBINATIONAL backward: producer = this
    // unit, consumer = the FIFO). Each is illegal while its head is invalid.
    output logic                                 bh_pop,
    output logic                                 mh_pop,

    // -----------------------------------------------------------------
    // Gather-file face — the claim (§5.2.1)
    // -----------------------------------------------------------------
    // REGISTERED forward, one cycle per load entry. The expected mask IS the
    // residual seed: the load completes when exactly these lanes have landed.
    output logic                                 gcl_valid_q,
    output logic [WARP_W-1:0]                    gcl_warp_q,
    output logic [4:0]                           gcl_dest_q,
    output logic [LANES-1:0]                     gcl_mask_q,

    // REGISTERED forward from the gather file (asserted = blocking): the
    // warp's buffer is claimed by an in-flight load.
    input  logic [NUM_WARPS-1:0]                 gb_busy_q,

    // -----------------------------------------------------------------
    // L1 client face — the command slot out (§5.3.3's registered forward edge)
    // -----------------------------------------------------------------
    // These flops ARE the slot. `cmd_off_q` and `cmd_data_q` are warp-constant
    // bit-slices of the working register and do not change between one warp's
    // line requests.
    output logic                                 cmd_valid_q,
    output logic                                 cmd_is_store_q,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_q,
    output logic [1:0]                           cmd_size_q,
    output logic                                 cmd_signed_q,
    output logic [LANES-1:0]                     cmd_mask_q,
    output logic [LANES*$clog2(LINE_BYTES)-1:0]  cmd_off_q,
    output logic [LANES*WORD_W-1:0]              cmd_data_q,
    output logic [CLIENT_TAG_W-1:0]              cmd_tag_q,

    // COMBINATIONAL backward from the cache (asserted = blocking). Acceptance
    // is `cmd_valid_q && !cmd_stall`.
    input  logic                                 cmd_stall,

    // -----------------------------------------------------------------
    // L1 client face — the attempt outcome in (REGISTERED forward)
    // -----------------------------------------------------------------
    input  logic                                 cmd_done_q,
    input  logic                                 cmd_retry_q,
    input  logic [1:0]                           cmd_reason_q,

    // -----------------------------------------------------------------
    // Status out (REGISTERED forward, observability)
    // -----------------------------------------------------------------
    // No entry held, nothing presented, no attempt outstanding — the
    // coalescer's half of a quiescence check.
    output logic                                 idle_q
);

    localparam int unsigned OFF_W       = $clog2(LINE_BYTES);
    localparam int unsigned LINE_ADDR_W = ADDR_W - OFF_W;
    localparam int unsigned BEATS       = LANES / BEAT_LANES;
    localparam int unsigned BCNT_W      = (BEATS > 1) ? $clog2(BEATS) : 1;

    // The beat counter's increment, part-selected rather than cast (apostrophe
    // casts are outside the frontend-intersection subset).
    localparam logic [BCNT_W-1:0] BCNT_ONE = {{(BCNT_W-1){1'b0}}, 1'b1};

    // Elaboration guards, in the house static-assert idiom (an instance of a
    // module that does not exist, so a violation fails elaboration under the
    // assertion's NAME and costs nothing when it holds).
    localparam int BAD_BEATS     = ((BEATS * BEAT_LANES != LANES)
                                    || ((1 << BCNT_W) != BEATS)
                                    || (BEATS < 2)) ? 1 : 0;
    localparam int BAD_LINE      = (((1 << OFF_W) != LINE_BYTES)
                                    || (ADDR_W <= OFF_W)) ? 1 : 0;
    localparam int BAD_WARPS     = ((1 << WARP_W) != NUM_WARPS) ? 1 : 0;
    localparam int BAD_TAG_WIDTH = (CLIENT_TAG_W < WARP_W) ? 1 : 0;
    // The beat record packs addresses and store words symmetrically, so the
    // unpack (and the offset slices behind the wide pins) only line up when
    // the two widths agree — the same clause `lsu_agen` and `lsu_addr_fifo`
    // guard on their side of the record.
    localparam int BAD_WORD_W    = (WORD_W != ADDR_W) ? 1 : 0;
    generate
    if (BAD_BEATS != 0) begin : g_beats_guard
        lsu_coalescer_lanes_must_split_into_a_power_of_two_beats u_static_assert ();
    end
    if (BAD_LINE != 0) begin : g_line_guard
        lsu_coalescer_line_bytes_must_be_a_power_of_two_inside_the_address u_static_assert ();
    end
    if (BAD_WARPS != 0) begin : g_warps_guard
        lsu_coalescer_num_warps_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_TAG_WIDTH != 0) begin : g_tag_guard
        lsu_coalescer_client_tag_must_hold_a_warp_id u_static_assert ();
    end
    if (BAD_WORD_W != 0) begin : g_word_w_guard
        lsu_coalescer_word_width_must_be_the_address_width u_static_assert ();
    end
    endgenerate

    // ---- state --------------------------------------------------------------
    typedef enum logic [2:0] {
        CO_IDLE    = 3'd0,
        CO_UNLOAD  = 3'd1,
        CO_ELECT   = 3'd2,
        CO_MATCH   = 3'd3,
        CO_PRESENT = 3'd4,
        CO_WAIT    = 3'd5
    } coal_state_e;

    coal_state_e            state_q;
    coal_state_e            state_d;
    logic [BCNT_W-1:0]      beat_cnt_q;
    logic [LANES-1:0]       residual_q;

    // The elected leader, one-hot over the residual. Registered on the same
    // edge as `residual_q` and from the same value, so it is settled for the
    // whole ELECT cycle — see THE ELECTION below.
    logic [LANES-1:0]       leader_oh_q;

    // THE WORKING REGISTER — the sim's `current_entry_`, and the only copy of
    // this warp's operand vectors anywhere in the unit.
    logic [ADDR_W-1:0]      lane_addr_q [LANES];
    logic [WORD_W-1:0]      lane_data_q [LANES];

    // ---- the start gate (§5.2.1's structural hazard) --------------------------
    // Tested on the meta head BEFORE the entry is pulled, which is what holds a
    // blocked load in the FIFO the way the sim's claim-before-pop does. The
    // qualification by `mh_valid_q` also keeps an invalid head's warp field out
    // of the busy-vector index.
    logic start_block;

    assign start_block = mh_valid_q && !mh_is_store_q && gb_busy_q[mh_warp_q];

    // ---- the unload -----------------------------------------------------------
    logic unload_beat;
    logic unload_last;
    logic seed_empty;

    assign unload_beat = (state_q == CO_UNLOAD) && bh_valid_q;
    // BEATS is a power of two (guarded), so "every counter bit set" IS the last
    // beat and no width-matched comparison constant is needed.
    assign unload_last = unload_beat && (&beat_cnt_q);
    // A divergent op with no live lane: nothing to request, nothing to claim.
    assign seed_empty  = (mh_mask_q == '0);

    assign bh_pop = unload_beat;
    assign mh_pop = unload_last;

    // ---- the election (§5.2), cut into three cones -----------------------------
    // §5.2's rule is cut twice — at the leader's ONE-HOT and at the leader's
    // LINE ADDRESS — into two cycles and one register load:
    //
    //   SEED   priority-encodes the residual's NEXT value into `leader_oh_q`,
    //          on the edge that loads the residual. Not a cycle: the unload's
    //          last beat and a retire's outcome are the only edges that move
    //          the residual and are exactly the edges that enter ELECT.
    //   ELECT  selects the leader's line address by AND-OR over the address
    //          columns, against the REGISTERED one-hot, and registers it in
    //          `cmd_line_addr_q` — the presentation's own line pin, so the
    //          leader line costs no second register.
    //   MATCH  compares every lane's line address against that REGISTERED line,
    //          ANDs the residual in, and registers `cmd_mask_q`.
    //
    // The header's TIMING POSTURE section carries the measurements behind both
    // cuts, and the reason the column select stayed in ELECT rather than moving
    // behind the registered one-hot into MATCH.
    logic                   retire_now;
    logic                   retry_now;
    logic [LANES-1:0]       next_residual;
    logic [LANES-1:0]       residual_d;
    logic [LANES-1:0]       leader_oh_d;
    logic [LINE_ADDR_W-1:0] leader_line;
    logic [LANES-1:0]       match;

    assign retire_now = (state_q == CO_WAIT) && cmd_done_q && !cmd_retry_q;
    assign retry_now  = (state_q == CO_WAIT) && cmd_done_q && cmd_retry_q;
    // The lanes still owed once the retiring group is subtracted. One AND-NOT
    // off two registers, taken on the outcome cycle and nowhere else.
    assign next_residual = residual_q & ~cmd_mask_q;
    // The residual's next value, and the only mask the leader encode reads.
    // The two arms are mutually exclusive by state (`unload_last` is CO_UNLOAD,
    // `retire_now` is CO_WAIT), so the select is a formality that keeps one
    // expression feeding both registers.
    assign residual_d = unload_last ? mh_mask_q : next_residual;

    // genvars declared outside the loop headers, and every loop inside an
    // explicit generate region: Quartus Lite rejects both inline forms
    // (rtl_coding_standard.md § The subset is pinned empirically).
    genvar gi;
    genvar gb;

    generate
    for (gi = 0; gi < LANES; gi++) begin : g_leader
        if (gi == 0) begin : g_first
            assign leader_oh_d[gi] = residual_d[0];
        end else begin : g_rest
            assign leader_oh_d[gi] = residual_d[gi] && (residual_d[gi-1:0] == '0);
        end
    end
    endgenerate

    generate
    for (gb = 0; gb < LINE_ADDR_W; gb++) begin : g_leader_line
        logic [LANES-1:0] line_col;
        for (gi = 0; gi < LANES; gi++) begin : g_col
            assign line_col[gi] = lane_addr_q[gi][OFF_W + gb];
        end
        assign leader_line[gb] = |(leader_oh_q & line_col);
    end
    endgenerate

    generate
    for (gi = 0; gi < LANES; gi++) begin : g_match
        assign match[gi] = residual_q[gi]
                        && (lane_addr_q[gi][ADDR_W-1:OFF_W] == cmd_line_addr_q);
    end
    endgenerate

    // ---- the client-face handshake -------------------------------------------
    // Acceptance is the cache's own `lu_accept` seen from this side; see the
    // header's protocol section for why valid falls one cycle later and the
    // data fields do not.
    logic cmd_accept;

    assign cmd_accept = cmd_valid_q && !cmd_stall;

    // ---- control --------------------------------------------------------------
    always_comb begin
        state_d = state_q;
        case (state_q)
            CO_IDLE: begin
                if (mh_valid_q && !start_block) begin
                    state_d = CO_UNLOAD;
                end
            end
            CO_UNLOAD: begin
                if (unload_last) begin
                    state_d = seed_empty ? CO_IDLE : CO_ELECT;
                end
            end
            CO_ELECT: begin
                state_d = CO_MATCH;
            end
            CO_MATCH: begin
                state_d = CO_PRESENT;
            end
            CO_PRESENT: begin
                if (cmd_accept) begin
                    state_d = CO_WAIT;
                end
            end
            CO_WAIT: begin
                // A RETRY re-presents the group that is already in the
                // presentation registers: no re-election, nothing reloaded.
                // A RETIRE walks the election again for the lanes that are
                // left, or ends the entry.
                if (retry_now) begin
                    state_d = CO_PRESENT;
                end else if (retire_now) begin
                    state_d = (next_residual != '0) ? CO_ELECT : CO_IDLE;
                end
            end
            default: state_d = CO_IDLE;
        endcase
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q     <= CO_IDLE;
            beat_cnt_q  <= '0;
            residual_q  <= '0;
            leader_oh_q <= '0;
            cmd_valid_q <= 1'b0;
            gcl_valid_q <= 1'b0;
            idle_q      <= 1'b1;
        end else begin
            state_q <= state_d;
            idle_q  <= (state_d == CO_IDLE);

            // The unload walks the beats and, on the last one, seeds the
            // residual from §5.2's active mask. Otherwise the residual moves
            // only on a retire — the election reads a mask that is settled for
            // the whole ELECT/MATCH pair.
            //
            // The leader one-hot rides the SAME edge, encoded from the SAME
            // value: those two edges are exactly the ones that enter ELECT, so
            // registering the encode here rather than in the ELECT cycle is
            // free of schedule and leaves ELECT with the column select alone.
            if (unload_beat) begin
                beat_cnt_q <= beat_cnt_q + BCNT_ONE;
            end
            if (unload_last || retire_now) begin
                residual_q  <= residual_d;
                leader_oh_q <= leader_oh_d;
            end

            // The claim (§5.2.1), armed by the unload's last beat rather than
            // by the ELECT cycle: ELECT is now entered once per LINE REQUEST,
            // and a load claims once per ENTRY. The last unload beat is the one
            // event that happens exactly once per entry and already carries the
            // whole condition — the meta head's direction and its active mask —
            // and the buffer is known free from the IDLE gate.
            gcl_valid_q <= unload_last && !seed_empty && !mh_is_store_q;

            // Valid rises with the group MATCH just registered, or with a
            // re-presentation of the group already in the registers, and falls
            // the cycle after the cache took the command.
            if ((state_q == CO_MATCH) || retry_now) begin
                cmd_valid_q <= 1'b1;
            end else if (cmd_accept) begin
                cmd_valid_q <= 1'b0;
            end
        end
    end

    // ---- the working register -------------------------------------------------
    // no-reset: lane_addr_q / lane_data_q are read only through the election
    // (gated by residual_q, reset) and through the warp-constant pins (gated by
    // cmd_valid_q, reset), neither of which can be set before a full unload.
    always_ff @(posedge clk) begin
        if (unload_beat) begin
            for (int unsigned j = 0; j < BEAT_LANES; j++) begin
                lane_addr_q[beat_cnt_q * BEAT_LANES + j] <=
                    bh_data_q[j * ADDR_W +: ADDR_W];
                lane_data_q[beat_cnt_q * BEAT_LANES + j] <=
                    bh_data_q[BEAT_LANES * ADDR_W + j * WORD_W +: WORD_W];
            end
        end
    end

    // ---- the latched meta -----------------------------------------------------
    // The size/signedness/direction pins ARE the latched meta — there is no
    // second copy behind them, and `cmd_is_store_q` doubles as the claim's
    // whole condition at ELECT.
    // no-reset: read at the cache's pins under cmd_valid_q (reset), and by the
    // claim under state_q (reset); ELECT is unreachable before an unload has
    // latched them.
    always_ff @(posedge clk) begin
        if (unload_last) begin
            cmd_is_store_q <= mh_is_store_q;
            cmd_size_q     <= mh_size_q;
            cmd_signed_q   <= mh_signed_q;
        end
    end

    // Reset rather than qualified: `gcl_warp_q` is also the low bits of
    // `cmd_tag_q`, a pin the cache echoes onto the writeback path, and a
    // routing tag is the one place an X costs more than the flops save.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gcl_warp_q <= '0;
            gcl_dest_q <= '0;
        end else if (unload_last) begin
            gcl_warp_q <= mh_warp_q;
            gcl_dest_q <= mh_dest_q;
        end
    end

    // ---- the presentation registers -------------------------------------------
    // Loaded a half at a time, one per election cycle: the line at ELECT (where
    // it doubles as the registered leader LINE the MATCH cycle compares
    // against — `leader_oh_q` is the registered leader LANE, one cut earlier),
    // the mask at MATCH. Both are stable from the MATCH edge through the outcome,
    // which is the window §5.3.3 requires — the cache reads the fields, never
    // `cmd_valid_q`, and it snapshots them into the MSHR and the array record
    // inside the attempt.
    //
    // no-reset: cmd_line_addr_q / cmd_mask_q are read at the cache's pins under
    // cmd_valid_q (reset), and cmd_mask_q additionally by the retire's residual
    // update under state_q (reset) — both unreachable before an election has
    // loaded them. A RETRY loads NEITHER: re-presenting the same group is
    // exactly leaving them alone, and CO_WAIT -> CO_PRESENT touches no election
    // cycle on the way.
    always_ff @(posedge clk) begin
        if (state_q == CO_ELECT) begin
            cmd_line_addr_q <= leader_line;
        end
        if (state_q == CO_MATCH) begin
            cmd_mask_q <= match;
        end
    end

    // ---- the warp-constant pins -----------------------------------------------
    // Pure bit-slices of the working register: no logic, so they keep their
    // REGISTERED-forward classification, and they hold still across every line
    // request of one warp.
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_wide_pins
        assign cmd_off_q[gi*OFF_W +: OFF_W]    = lane_addr_q[gi][OFF_W-1:0];
        assign cmd_data_q[gi*WORD_W +: WORD_W] = lane_data_q[gi];
    end
    endgenerate

    // The expected mask IS the residual seed, and the claim pulse precedes the
    // first accepted line request, so no lane has been cleared yet — one copy
    // of the seed rather than two.
    assign gcl_mask_q = residual_q;

    assign cmd_tag_q  = {{(CLIENT_TAG_W-WARP_W){1'b0}}, gcl_warp_q};

    // ---- the outcome field this unit does not steer on ------------------------
    // §5.3.3's retry causes (LINE_PINNED / TAG_STALE) call for the same action —
    // re-present the identical command — so the reason is observability for the
    // cache's own counters, not control here. Sunk rather than left dangling so
    // the lint gate keeps its teeth everywhere else (the `l1_fill_skid` idiom).
    logic unused_reason_sink;
    assign unused_reason_sink = |cmd_reason_q;

endmodule
