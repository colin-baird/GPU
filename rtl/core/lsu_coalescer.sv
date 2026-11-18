// lsu_coalescer: the coalescing unit. Turns each address-FIFO entry into §5.2's minimum set
// of 128-byte line requests on the L1 client face, issued in FIFO entry order.
//
// Spec: §5.2 (slots, start gate, shadow election, entry-retire), §5.2.1 (gather claim),
// §5.3 (payload beat walk), §5.3.3 (client-face command slot and outcome).
// Sim mirror: CoalescingUnit (sim/src/timing/coalescing_unit.cpp). One slot here is one
// CoalSlot there; one ELECT/MATCH pair is one leader_match_mask() call.
//
// Two symmetric entry slots. The SENIOR (older entry, named by senior_sel_q) alone owns the
// cache face; the JUNIOR unloads the next entry, runs its first election, and parks in
// SL_READY until the senior's final retire hands over the seat.
//
// Ports:
//   mh_*_q, bh_*_q     REGISTERED forward, show-ahead FIFO heads. lsu_agen owes: a meta
//                      head appears only once all BEATS of its beats are queued, and does
//                      not retract before its mh_pop.
//   bh_pop, mh_pop     COMBINATIONAL backward to the FIFO; each illegal while its head is
//                      invalid.
//   gcl_*_q            REGISTERED forward, one-cycle claim per live-lane load entry.
//   gb_busy_q          REGISTERED forward from lsu_gather_file, bit w*ENTRIES+e; shows a
//                      claim from the cycle after gcl_valid_q.
//   cmd_*_q            REGISTERED forward §5.3.3 command slot: a valid flop and slot registers,
//                      most seat-steered. Valid falls at acceptance+1; fields hold to the outcome.
//   cmd_wbeat_q        REGISTERED forward: async LUTRAM read at a registered address.
//   cmd_stall          COMBINATIONAL backward from lsu_l1; acceptance = valid && !stall.
//   cmd_dtake          COMBINATIONAL backward from lsu_l1; lsu_l1 owes at most one per
//                      store attempt and none while a payload walk runs.
//   cmd_done/retry/reason_q  REGISTERED forward outcome; only the senior (in SL_WAIT) acts.
//   eret_*_q           REGISTERED forward, one pulse per entry with no gather observable;
//                      consumed by scoreboard.sv's per-warp LSU-outstanding counter.
//   idle_q             REGISTERED status: both slots empty.
//
// Parameters: BEATS = LANES / BEAT_LANES is a power of two >= 2; ENTRIES is a power of two
// >= 2 and equals lsu_gather_file's; WORD_W == ADDR_W; CLIENT_TAG_W >= WARP_W + ENTRY_W.
//
// Invariants:
//   1. Line requests issue in FIFO entry order; only the senior slot presents.
//   2. A warp occupies at most one slot (§5.2 per-warp blocking), stores included.
//   3. A slot's residual_q moves only at its last unload beat and at its retire outcome.
//   4. residual_q & ~mask_q is fixed from the slot's MATCH edge to that group's outcome.
//   5. last_group_q[s] == ((residual_q[s] & ~mask_q[s]) == 0) whenever a retire reads it.
//   6. The senior's line, mask and meta registers hold from its MATCH edge to its outcome.
//   7. cmd_tag_q is {zeros, entry, warp}, the layout lsu_gather_file.sv's header
//      ("Rows and the tag") unpacks.
//   8. Every store and every seed-empty load pulses eret exactly once; no other entry does.
//
// Design note: resources/rtl_units/lsu_coalescer.md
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
    // Resident warps (§5.2.1).
    parameter int unsigned NUM_WARPS    = lsu_pkg::NUM_WARPS,
    parameter int unsigned WARP_W       = lsu_pkg::WARP_W,
    // Gather buffers PER RESIDENT WARP (§5.2.1) — the entry set this unit
    // claims out of. Power of two, at least two, matching the gather file's.
    parameter int unsigned ENTRIES      = 4,
    // Opaque per-command tag on the cache's client face; its low
    // WARP_W + ENTRY_W bits carry header invariant 7.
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
    // REGISTERED forward, one cycle per live-lane load entry. `gcl_mask_q` is the
    // residual seed (the lanes the load waits for); `gcl_entry_q` is the lowest
    // free entry of the warp's set at the last unload beat.
    output logic                                 gcl_valid_q,
    output logic [WARP_W-1:0]                    gcl_warp_q,
    output logic [$clog2(ENTRIES)-1:0]           gcl_entry_q,
    output logic [4:0]                           gcl_dest_q,
    output logic [LANES-1:0]                     gcl_mask_q,

    // REGISTERED forward from the gather file (asserted = blocking): the
    // (warp, entry) buffer is claimed by an in-flight load. Packed
    // {warp, entry} — bit `w*ENTRIES + e`.
    input  logic [NUM_WARPS*ENTRIES-1:0]         gb_busy_q,

    // -----------------------------------------------------------------
    // L1 client face — the command slot out (§5.3.3's registered forward edge)
    // -----------------------------------------------------------------
    // The command slot: cmd_valid_q, and the senior slot's registers selected by
    // the seat. `cmd_off_q` is constant across one entry's line requests.
    output logic                                 cmd_valid_q,
    output logic                                 cmd_is_store_q,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_q,
    // Both slots' lines and the seat, unmuxed: cmd_line_addr_q == (cmd_line_sel_q
    // ? cmd_line_addr_hi_q : cmd_line_addr_lo_q) every cycle. lsu_l1's write-record
    // alias check and the MSHR merge scan compare against both and select the
    // verdict, keeping the seat's 2:1 behind the compare.
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_lo_q,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_hi_q,
    output logic                                 cmd_line_sel_q,
    output logic [1:0]                           cmd_size_q,
    output logic                                 cmd_signed_q,
    output logic [LANES-1:0]                     cmd_mask_q,
    output logic [LANES*$clog2(LINE_BYTES)-1:0]  cmd_off_q,
    output logic [CLIENT_TAG_W-1:0]              cmd_tag_q,

    // The store payload, one BEAT_LANES-lane beat per cycle. Beat 0 stands while
    // the command is presented; `cmd_dtake` starts the walk that puts beat p on
    // the pin during dtake+p.
    output logic [BEAT_LANES*WORD_W-1:0]         cmd_wbeat_q,

    // COMBINATIONAL backward from the cache (asserted = blocking). Acceptance
    // is `cmd_valid_q && !cmd_stall`.
    input  logic                                 cmd_stall,

    // COMBINATIONAL backward from the cache: the presented STORE's payload is
    // being consumed from this cycle on. At most one pulse per attempt, stores
    // only, never inside an active walk.
    input  logic                                 cmd_dtake,

    // -----------------------------------------------------------------
    // L1 client face — the attempt outcome in (REGISTERED forward)
    // -----------------------------------------------------------------
    input  logic                                 cmd_done_q,
    input  logic                                 cmd_retry_q,
    input  logic [1:0]                           cmd_reason_q,

    // -----------------------------------------------------------------
    // Entry-retire event out (REGISTERED forward)
    // -----------------------------------------------------------------
    // One cycle per completed entry that has no gather-file observable (every
    // store, and a seed-empty load), naming its warp. An EVENT: each such entry
    // pulses exactly once, and §4.3's per-warp LSU-outstanding count
    // (scoreboard.sv) decrements on it. A live-lane load pulses nothing here.
    output logic                                 eret_valid_q,
    output logic [WARP_W-1:0]                    eret_warp_q,

    // -----------------------------------------------------------------
    // Status out (REGISTERED forward, observability)
    // -----------------------------------------------------------------
    // Both slots empty: the coalescer's half of a quiescence check.
    output logic                                 idle_q
);

    localparam int unsigned OFF_W       = $clog2(LINE_BYTES);
    localparam int unsigned LINE_ADDR_W = ADDR_W - OFF_W;
    localparam int unsigned BEATS       = LANES / BEAT_LANES;
    localparam int unsigned BCNT_W      = (BEATS > 1) ? $clog2(BEATS) : 1;
    // The gather file's entry index, and the tag field that carries it.
    localparam int unsigned ENTRY_W     = $clog2(ENTRIES);

    // Two entry slots. Structural, not a knob: one SENIOR and one JUNIOR, and
    // every slot pointer below is a single bit.
    localparam int unsigned SLOTS = 2;

    // The store-word bank: one row per {slot, beat}, BEAT_LANES words wide.
    localparam int unsigned WBEAT_W   = BEAT_LANES * WORD_W;
    localparam int unsigned SW_DEPTH  = SLOTS * BEATS;
    localparam int unsigned SW_ADDR_W = 1 + BCNT_W;

    // The beat counter's increment, part-selected rather than cast (apostrophe
    // casts are outside the frontend-intersection subset).
    localparam logic [BCNT_W-1:0] BCNT_ONE = {{(BCNT_W-1){1'b0}}, 1'b1};

    // Elaboration guards (house static-assert idiom: a violation instantiates a
    // module that does not exist).
    localparam int BAD_BEATS     = ((BEATS * BEAT_LANES != LANES)
                                    || ((1 << BCNT_W) != BEATS)
                                    || (BEATS < 2)) ? 1 : 0;
    localparam int BAD_LINE      = (((1 << OFF_W) != LINE_BYTES)
                                    || (ADDR_W <= OFF_W)) ? 1 : 0;
    localparam int BAD_WARPS     = ((1 << WARP_W) != NUM_WARPS) ? 1 : 0;
    localparam int BAD_ENTRIES   = (((1 << ENTRY_W) != ENTRIES)
                                    || (ENTRIES < 2)) ? 1 : 0;
    localparam int BAD_TAG_WIDTH = (CLIENT_TAG_W < (WARP_W + ENTRY_W)) ? 1 : 0;
    // The beat record packs addresses and store words symmetrically; `lsu_agen`
    // and `lsu_addr_fifo` guard the same clause on their side.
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
    if (BAD_ENTRIES != 0) begin : g_entries_guard
        lsu_coalescer_entries_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    if (BAD_TAG_WIDTH != 0) begin : g_tag_guard
        lsu_coalescer_client_tag_must_hold_a_warp_and_entry_id u_static_assert ();
    end
    if (BAD_WORD_W != 0) begin : g_word_w_guard
        lsu_coalescer_word_width_must_be_the_address_width u_static_assert ();
    end
    endgenerate

    // ---- per-slot state -------------------------------------------------------
    typedef enum logic [2:0] {
        SL_EMPTY   = 3'd0,
        SL_UNLOAD  = 3'd1,
        SL_ELECT   = 3'd2,
        SL_MATCH   = 3'd3,
        SL_READY   = 3'd4,
        SL_PRESENT = 3'd5,
        SL_WAIT    = 3'd6
    } slot_state_e;

    slot_state_e            slot_state_q [SLOTS];
    slot_state_e            slot_state_d [SLOTS];
    // Lanes of the slot's entry not yet serviced (header invariant 3).
    logic [LANES-1:0]       residual_q   [SLOTS];

    // The leader one-hot for the next ELECT the slot runs: encode(residual_q) for
    // a committed election, encode(residual_q & ~mask_q) for a shadow one. Dead
    // for the committed election after the MATCH edge, so the shadow reuses it.
    logic [LANES-1:0]       leader_oh_q  [SLOTS];

    // The shadow election (§5.2 "Within one entry"): elects the next group under
    // the slot's attempt so a retire with lanes left only promotes the pair.
    typedef enum logic [2:0] {
        SH_IDLE  = 3'd0,
        SH_SEED  = 3'd1,
        SH_ELECT = 3'd2,
        SH_MATCH = 3'd3,
        SH_VALID = 3'd4
    } shadow_state_e;

    shadow_state_e          sh_state_q   [SLOTS];
    shadow_state_e          sh_state_d   [SLOTS];
    logic [LINE_ADDR_W-1:0] shadow_line_q [SLOTS];
    logic [LANES-1:0]       shadow_mask_q [SLOTS];

    // Set when retiring the group in mask_q empties the residual (header
    // invariant 5); written at SH_SEED and on a promote.
    logic [SLOTS-1:0]       last_group_q;

    // The working registers: each slot's LANES addresses (the sim's
    // CoalSlot::entry addresses), the only copy in the unit. Store words live in
    // u_store_words.
    logic [ADDR_W-1:0]      lane_addr_q  [SLOTS][LANES];

    // The per-slot presentation halves the cache face selects between (header
    // invariant 6).
    logic [LINE_ADDR_W-1:0] line_addr_q  [SLOTS];
    logic [LANES-1:0]       mask_q       [SLOTS];

    // The per-slot latched meta, written at the last unload beat. Warp, entry and
    // destination feed both the claim face (claim_sel_q) and the cache face
    // (senior_sel_q). `meta_entry_q` is the gather entry the load claims; the
    // claim and every command tag of the entry carry this one register.
    logic [SLOTS-1:0]       meta_is_store_q;
    logic [SLOTS-1:0]       meta_signed_q;
    logic [1:0]             meta_size_q  [SLOTS];
    logic [WARP_W-1:0]      meta_warp_q  [SLOTS];
    logic [ENTRY_W-1:0]     meta_entry_q [SLOTS];
    logic [4:0]             meta_dest_q  [SLOTS];

    // The beat counter is SHARED: only one slot unloads at a time, and each
    // unload runs exactly BEATS beats, so the counter is always aligned with
    // whichever slot is filling.
    logic [BCNT_W-1:0]      beat_cnt_q;

    //   fill_sel_q   the slot the next admission goes to; toggles per admission.
    //   senior_sel_q the seat: names an occupied slot whenever one is occupied,
    //                and the older one when both are.
    //   claim_sel_q  the slot whose fields the gather claim face shows.
    logic                   fill_sel_q;
    logic                   senior_sel_q;
    logic                   claim_sel_q;

    // The payload walk. `dptr_q` names the row on the pin, `dburst_q` is high
    // while a walk runs, and `dsel_q` is the seat captured at the dtake edge,
    // held across the final retire's mid-walk seat handover.
    logic                   dsel_q;
    logic [BCNT_W-1:0]      dptr_q;
    logic                   dburst_q;

    // ---- per-slot combinational -----------------------------------------------
    logic [SLOTS-1:0]       unload_beat_s;
    logic [SLOTS-1:0]       unload_last_s;
    logic [SLOTS-1:0]       retire_now_s;
    logic [SLOTS-1:0]       retry_now_s;
    logic [SLOTS-1:0]       retire_free;     // final retire: the residual emptied
    logic [SLOTS-1:0]       seed_free;       // a fully inactive entry, at unload
    logic [SLOTS-1:0]       slot_frees;      // goes EMPTY at this edge
    logic [SLOTS-1:0]       slot_vacant;     // EMPTY now, or freeing at this edge
    logic [SLOTS-1:0]       slot_open;       // the START GATE's vacancy (below)
    logic [SLOTS-1:0]       admit_oh;        // takes the meta head at this edge
    logic [SLOTS-1:0]       raise_oh;        // raises cmd_valid_q at this edge
    logic [SLOTS-1:0]       promote;         // retire takes the shadow pair
    logic [SLOTS-1:0]       sh_seed_now;     // the shadow's leader encode edge
    logic [SLOTS-1:0]       senior_oh_q;
    logic [SLOTS-1:0]       senior_hand_oh;
    logic [LANES-1:0]       next_residual   [SLOTS];
    logic [LANES-1:0]       shadow_residual [SLOTS];
    logic [LANES-1:0]       residual_d      [SLOTS];
    logic [LANES-1:0]       leader_oh_d     [SLOTS];
    logic [LANES-1:0]       head_oh;                    // encode(mh_mask_q)
    logic [LANES-1:0]       next_oh         [SLOTS];    // encode(next_residual)
    logic [LANES-1:0]       shadow_oh       [SLOTS];    // encode(shadow_residual)
    logic [LINE_ADDR_W-1:0] leader_line     [SLOTS];
    logic [LANES-1:0]       match           [SLOTS];
    logic [LANES-1:0]       shadow_match    [SLOTS];

    // ---- the unload -----------------------------------------------------------
    // The FIFO heads are one resource, so the start gate stays closed for the
    // whole of a slot's UNLOAD — including its last beat, where the meta head
    // still belongs to the entry being filled and would be misread by a gate.
    logic unload_idle;
    logic seed_empty;

    assign unload_idle = (slot_state_q[0] != SL_UNLOAD) && (slot_state_q[1] != SL_UNLOAD);
    // A divergent op with no live lane: nothing to request, nothing to claim.
    assign seed_empty  = (mh_mask_q == '0);

    assign bh_pop = |unload_beat_s;
    assign mh_pop = |unload_last_s;

    // ---- the client-face handshake -------------------------------------------
    // Equal to lsu_l1's `lu_accept`, so the two sides cannot disagree.
    logic cmd_accept;

    assign cmd_accept = cmd_valid_q && !cmd_stall;

    // ---- the seat -------------------------------------------------------------
    // `senior_hand_oh` is the seat AFTER this cycle's handover and is what the
    // presentation protocol keys on. `senior_sel_d` additionally re-points the
    // seat at an admitted sole occupant; that correction can only ever elect a
    // slot entering UNLOAD, so it never changes who may raise valid.
    logic senior_frees;
    logic senior_hand_sel;
    logic senior_sel_d;
    logic fill_slot_open;
    logic other_slot_open;
    logic start_fire;

    assign senior_oh_q     = {senior_sel_q, ~senior_sel_q};
    assign senior_frees    = |(senior_oh_q & slot_frees);
    assign senior_hand_sel = senior_frees ? ~senior_sel_q : senior_sel_q;
    assign senior_hand_oh  = {senior_hand_sel, ~senior_hand_sel};

    assign fill_slot_open  = fill_sel_q ? slot_open[1] : slot_open[0];
    assign other_slot_open = fill_sel_q ? slot_open[0] : slot_open[1];

    assign senior_sel_d = (start_fire && other_slot_open) ? fill_sel_q : senior_hand_sel;

    // ---- the start gate -------------------------------------------------------
    // §5.2's start rule, tested on the meta head before the entry is pulled, so
    // a blocked load stays in the FIFO. The same-warp term is §5.2's per-warp
    // blocking and also closes gb_busy_q's one-cycle claim lag (design note,
    // invariant 3). A slot freeing on this cycle's final retire is not occupied.
    logic gather_block;
    logic warp_conflict;

    // The meta head's warp's ENTRIES-bit busy slice. `{warp, 0}` is
    // warp * ENTRIES because ENTRIES is a power of two (guarded).
    logic [ENTRIES-1:0] mh_entry_busy;
    logic [ENTRIES-1:0] mh_entry_free;
    logic [ENTRIES-1:0] free_oh;
    logic [ENTRY_W-1:0] free_entry;

    assign mh_entry_busy = gb_busy_q[{mh_warp_q, {ENTRY_W{1'b0}}} +: ENTRIES];
    assign mh_entry_free = ~mh_entry_busy;

    // §5.2.1's structural hazard: a load waits only when the warp's whole entry
    // set is claimed. Belt and braces under §4.3's per-warp LSU-outstanding gate.
    assign gather_block  = mh_valid_q && !mh_is_store_q && (&mh_entry_busy);
    assign warp_conflict = (!slot_open[0] && (meta_warp_q[0] == mh_warp_q))
                        || (!slot_open[1] && (meta_warp_q[1] == mh_warp_q));
    assign start_fire    = mh_valid_q && !gather_block && !warp_conflict
                        && unload_idle && fill_slot_open;

    assign admit_oh = start_fire ? {fill_sel_q, ~fill_sel_q} : {SLOTS{1'b0}};

    // ---- the free-entry choice (§5.2.1's allocation) --------------------------
    // The lowest free entry of the head warp's set, latched at the last unload
    // beat. An all-busy slice encodes to zero and folds to entry 0, which no
    // load can reach (the start gate refused it) and no store reads.
    prio_lowest_oh #(
        .WIDTH  (ENTRIES)
    ) u_free_entry_oh (
        .in_vec (mh_entry_free),
        .out_oh (free_oh)
    );

    always_comb begin
        free_entry = '0;
        for (int unsigned b = 0; b < ENTRY_W; b++) begin
            for (int unsigned k = 0; k < ENTRIES; k++) begin
                if (((k >> b) & 32'd1) != 32'd0) begin
                    free_entry[b] = free_entry[b] | free_oh[k];
                end
            end
        end
    end

    // ---- the election (§5.2), one copy per slot -------------------------------
    //   SEED   encode of the residual's next value into leader_oh_q, on the edge
    //          that loads the residual (no cycle of its own).
    //   ELECT  AND-OR of the address columns against leader_oh_q -> line_addr_q.
    //   MATCH  per-lane compares against line_addr_q, ANDed with residual -> mask_q.

    // genvars declared outside the loop headers, loops inside an explicit
    // generate region (rtl_coding_standard.md § The subset is pinned empirically).
    genvar gs;
    genvar gi;
    genvar gb;

    // The unload arm of the seed select, shared by both slots: only one slot
    // unloads at a time, and an entry's seed is the head's active mask.
    prio_lowest_oh #(
        .WIDTH  (LANES)
    ) u_head_oh (
        .in_vec (mh_mask_q),
        .out_oh (head_oh)
    );

    generate
    for (gs = 0; gs < SLOTS; gs++) begin : g_slot
        assign unload_beat_s[gs] = (slot_state_q[gs] == SL_UNLOAD) && bh_valid_q;
        // BEATS is a power of two (guarded), so all counter bits set is the
        // last beat.
        assign unload_last_s[gs] = unload_beat_s[gs] && (&beat_cnt_q);

        // Only the senior can be in SL_WAIT, so the outcome reaches only it.
        assign retire_now_s[gs] = (slot_state_q[gs] == SL_WAIT) && cmd_done_q && !cmd_retry_q;
        assign retry_now_s[gs]  = (slot_state_q[gs] == SL_WAIT) && cmd_done_q && cmd_retry_q;

        // Lanes still owed once the standing group retires; fixed from the
        // slot's MATCH edge to that group's outcome (header invariant 4).
        assign next_residual[gs] = residual_q[gs] & ~mask_q[gs];
        // Lanes still owed once the shadow group also retires: the mask the
        // group after a promoted one is elected from.
        assign shadow_residual[gs] = next_residual[gs] & ~shadow_mask_q[gs];
        // The residual's next value; the arms are exclusive by state (SL_UNLOAD
        // vs SL_WAIT).
        assign residual_d[gs] = unload_last_s[gs] ? mh_mask_q : next_residual[gs];

        // A final retire reads the registered last-group bit rather than
        // reducing next_residual, keeping the reduction off the retire's fanout.
        assign retire_free[gs] = retire_now_s[gs] && last_group_q[gs];
        assign seed_free[gs]   = unload_last_s[gs] && seed_empty;
        assign slot_frees[gs]  = seed_free[gs] || retire_free[gs];
        assign slot_vacant[gs] = (slot_state_q[gs] == SL_EMPTY) || slot_frees[gs];
        // The start gate's vacancy omits the seed-free arm. Exact: seed_free
        // holds only in SL_UNLOAD, where unload_idle already closes every
        // consumer of slot_open; it keeps seed_empty out of the gate's cone.
        assign slot_open[gs]   = (slot_state_q[gs] == SL_EMPTY) || retire_free[gs];

        // A retire with lanes left takes the shadow pair when it stands;
        // otherwise it falls back to the committed ELECT/MATCH pair.
        assign promote[gs]     = retire_now_s[gs] && !retire_free[gs]
                              && (sh_state_q[gs] == SH_VALID);
        assign sh_seed_now[gs] = (sh_state_q[gs] == SH_SEED);

        // A slot raises valid when it holds the seat next cycle and its group is
        // registered. Only a junior parks in SL_READY.
        assign raise_oh[gs] = senior_hand_oh[gs]
                           && ((slot_state_q[gs] == SL_MATCH)
                               || (slot_state_q[gs] == SL_READY));

        // The seed arms are encoded in parallel (u_head_oh, u_next_oh,
        // u_shadow_oh) and selected after encoding. Timing-driven split;
        // undoing it needs a fit (design note).
        prio_lowest_oh #(
            .WIDTH  (LANES)
        ) u_next_oh (
            .in_vec (next_residual[gs]),
            .out_oh (next_oh[gs])
        );

        prio_lowest_oh #(
            .WIDTH  (LANES)
        ) u_shadow_oh (
            .in_vec (shadow_residual[gs]),
            .out_oh (shadow_oh[gs])
        );

        // The three edges are mutually exclusive by state (SL_UNLOAD, SL_WAIT
        // with a standing shadow pair, and everything else — a shadow seed or a
        // retire falling back to a committed election, both of which elect from
        // the plain residual).
        assign leader_oh_d[gs] = unload_last_s[gs] ? head_oh
                               : (promote[gs] ? shadow_oh[gs] : next_oh[gs]);

        for (gb = 0; gb < LINE_ADDR_W; gb++) begin : g_leader_line
            logic [LANES-1:0] line_col;
            for (gi = 0; gi < LANES; gi++) begin : g_col
                assign line_col[gi] = lane_addr_q[gs][gi][OFF_W + gb];
            end
            assign leader_line[gs][gb] = |(leader_oh_q[gs] & line_col);
        end

        for (gi = 0; gi < LANES; gi++) begin : g_match
            assign match[gs][gi] = residual_q[gs][gi]
                                && (lane_addr_q[gs][gi][ADDR_W-1:OFF_W] == line_addr_q[gs]);
        end

        // The shadow compare bank, separate from the committed one so the
        // committed line broadcast carries no select (design note).
        for (gi = 0; gi < LANES; gi++) begin : g_shadow_match
            assign shadow_match[gs][gi] = next_residual[gs][gi]
                                       && (lane_addr_q[gs][gi][ADDR_W-1:OFF_W]
                                           == shadow_line_q[gs]);
        end
    end
    endgenerate

    // ---- control --------------------------------------------------------------
    always_comb begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            slot_state_d[s] = slot_state_q[s];
            case (slot_state_q[s])
                SL_EMPTY: begin
                    slot_state_d[s] = SL_EMPTY;
                end
                SL_UNLOAD: begin
                    if (unload_last_s[s]) begin
                        slot_state_d[s] = seed_empty ? SL_EMPTY : SL_ELECT;
                    end
                end
                SL_ELECT: begin
                    slot_state_d[s] = SL_MATCH;
                end
                SL_MATCH: begin
                    slot_state_d[s] = raise_oh[s] ? SL_PRESENT : SL_READY;
                end
                SL_READY: begin
                    if (raise_oh[s]) begin
                        slot_state_d[s] = SL_PRESENT;
                    end
                end
                SL_PRESENT: begin
                    if (cmd_accept) begin
                        slot_state_d[s] = SL_WAIT;
                    end
                end
                SL_WAIT: begin
                    // Retry: re-present the registers as they stand. Retire
                    // with lanes left: promote the shadow pair, or fall back to
                    // ELECT. Retire with none left: free the slot, which the
                    // admission below may refill on the same cycle.
                    if (retry_now_s[s]) begin
                        slot_state_d[s] = SL_PRESENT;
                    end else if (retire_now_s[s]) begin
                        if (promote[s]) begin
                            slot_state_d[s] = SL_PRESENT;
                        end else if (!retire_free[s]) begin
                            slot_state_d[s] = SL_ELECT;
                        end else begin
                            slot_state_d[s] = SL_EMPTY;
                        end
                    end
                end
                default: slot_state_d[s] = SL_EMPTY;
            endcase

            // Applied after the case: an admission needs slot_open[s], where
            // the case lands SL_EMPTY. Timing-driven placement (design note).
            if (admit_oh[s]) begin
                slot_state_d[s] = SL_UNLOAD;
            end
        end
    end

    // ---- the shadow election's walk -------------------------------------------
    // Armed on the slot's MATCH edge, restarted at SH_ELECT on a promote (that
    // outcome edge is the next pair's seed edge), cleared by a last unload beat
    // or a non-promoting retire. A retry leaves the walk and the pair alone.
    always_comb begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            case (sh_state_q[s])
                SH_SEED:  sh_state_d[s] = SH_ELECT;
                SH_ELECT: sh_state_d[s] = SH_MATCH;
                SH_MATCH: sh_state_d[s] = SH_VALID;
                default:  sh_state_d[s] = sh_state_q[s];
            endcase

            if (unload_last_s[s] || (retire_now_s[s] && !promote[s])) begin
                sh_state_d[s] = SH_IDLE;
            end else if (promote[s]) begin
                sh_state_d[s] = SH_ELECT;
            end else if (slot_state_q[s] == SL_MATCH) begin
                sh_state_d[s] = SH_SEED;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                slot_state_q[s] <= SL_EMPTY;
                sh_state_q[s]   <= SH_IDLE;
                residual_q[s]   <= '0;
                leader_oh_q[s]  <= '0;
                last_group_q[s] <= 1'b0;
            end
            beat_cnt_q   <= '0;
            fill_sel_q   <= 1'b0;
            senior_sel_q <= 1'b0;
            claim_sel_q  <= 1'b0;
            cmd_valid_q  <= 1'b0;
            gcl_valid_q  <= 1'b0;
            idle_q       <= 1'b1;
        end else begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                slot_state_q[s] <= slot_state_d[s];
                sh_state_q[s]   <= sh_state_d[s];

                // Seeded from §5.2's active mask at the last unload beat;
                // otherwise moved only by the slot's own retire.
                if (unload_last_s[s] || retire_now_s[s]) begin
                    residual_q[s] <= residual_d[s];
                end

                // The residual's two edges plus the shadow seed (the cycle after
                // MATCH); exclusive by state (SL_UNLOAD, SL_WAIT, SH_SEED).
                if (unload_last_s[s] || retire_now_s[s] || sh_seed_now[s]) begin
                    leader_oh_q[s] <= leader_oh_d[s];
                end

                // Written at SH_SEED from the settled pair, and on a promote for
                // the pair it installs, which leaves shadow_residual behind.
                if (sh_seed_now[s]) begin
                    last_group_q[s] <= (next_residual[s] == '0);
                end else if (promote[s]) begin
                    last_group_q[s] <= (shadow_residual[s] == '0);
                end
            end

            // Both slots EMPTY next cycle: both vacant now and no admission.
            // Equivalent to decoding slot_state_d, one rank shallower.
            idle_q <= slot_vacant[0] && slot_vacant[1] && !start_fire;

            if (|unload_beat_s) begin
                beat_cnt_q <= beat_cnt_q + BCNT_ONE;
            end
            if (start_fire) begin
                fill_sel_q <= ~fill_sel_q;
            end
            senior_sel_q <= senior_sel_d;

            // The claim (§5.2.1) is armed by the last unload beat, the one event
            // that happens once per entry; an x0-destination load still claims.
            // claim_sel_q points the claim face at the filling slot.
            gcl_valid_q <= (|unload_last_s) && !seed_empty && !mh_is_store_q;
            if (|unload_last_s) begin
                claim_sel_q <= unload_last_s[1];
            end

            // Rises on a seat-holder's MATCH or READY, a retry, or a promote;
            // falls the cycle after acceptance.
            if ((|raise_oh) || (|retry_now_s) || (|promote)) begin
                cmd_valid_q <= 1'b1;
            end else if (cmd_accept) begin
                cmd_valid_q <= 1'b0;
            end
        end
    end

    // ---- the working registers ------------------------------------------------
    // no-reset: lane_addr_q is read only through its own slot's election (gated
    // by that slot's residual_q, reset) and through the warp-constant offset pin
    // (gated by cmd_valid_q, reset), neither of which can be set before that
    // slot has taken a full unload.
    always_ff @(posedge clk) begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            if (unload_beat_s[s]) begin
                for (int unsigned j = 0; j < BEAT_LANES; j++) begin
                    lane_addr_q[s][beat_cnt_q * BEAT_LANES + j] <=
                        bh_data_q[j * ADDR_W +: ADDR_W];
                end
            end
        end
    end

    // ---- the store-word bank and its beat pin ---------------------------------
    // One {slot, beat} row per BEAT_LANES store words; each unload beat writes a
    // row and the pin reads one (design note, Contract).
    logic [SW_ADDR_W-1:0] sw_waddr;
    logic [SW_ADDR_W-1:0] sw_raddr;
    logic                 wbeat_sel;

    // unload_beat_s is one-hot (one slot unloads at a time), so its bit 1 is the
    // filling slot's index.
    assign sw_waddr  = {unload_beat_s[1], beat_cnt_q};
    // The seat while no walk runs (beat 0 of the presented command), else the
    // walk's captured slot.
    assign wbeat_sel = dburst_q ? dsel_q : senior_sel_q;
    assign sw_raddr  = {wbeat_sel, dptr_q};

    prim_ram_mlab #(
        .WIDTH (WBEAT_W),
        .DEPTH (SW_DEPTH)
    ) u_store_words (
        .clk   (clk),
        .wen   (|unload_beat_s),
        .waddr (sw_waddr),
        .wdata (bh_data_q[BEAT_LANES*ADDR_W +: WBEAT_W]),
        .raddr (sw_raddr),
        .rdata (cmd_wbeat_q)
    );

    // The walk: a dtake arms it and the pointer returns to 0 after the last row
    // (all bits set; BEATS is a power of two), so a command with no dtake leaves
    // beat 0 standing.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dsel_q   <= 1'b0;
            dptr_q   <= '0;
            dburst_q <= 1'b0;
        end else if (cmd_dtake) begin
            dsel_q   <= senior_sel_q;
            dptr_q   <= BCNT_ONE;
            dburst_q <= 1'b1;
        end else if (dburst_q) begin
            if (&dptr_q) begin
                dptr_q   <= '0;
                dburst_q <= 1'b0;
            end else begin
                dptr_q <= dptr_q + BCNT_ONE;
            end
        end
    end

    // ---- the latched meta -----------------------------------------------------
    // no-reset: read at the cache's pins under cmd_valid_q (reset) and by the
    // entry-retire pulse under retire_free (reset state); neither can be set before
    // the slot's unload latches them. The claim reads the meta head's direction.
    always_ff @(posedge clk) begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            if (unload_last_s[s]) begin
                meta_is_store_q[s] <= mh_is_store_q;
                meta_size_q[s]     <= mh_size_q;
                meta_signed_q[s]   <= mh_signed_q;
            end
        end
    end

    // Reset: these form the claim fields and the routing tag the cache echoes on
    // the writeback, and the start gate's same-warp term reads meta_warp_q under
    // occupancy rather than a per-slot valid.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                meta_warp_q[s]  <= '0;
                meta_entry_q[s] <= '0;
                meta_dest_q[s]  <= '0;
            end
        end else begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                if (unload_last_s[s]) begin
                    meta_warp_q[s]  <= mh_warp_q;
                    meta_entry_q[s] <= free_entry;
                    meta_dest_q[s]  <= mh_dest_q;
                end
            end
        end
    end

    // ---- the presentation registers -------------------------------------------
    // Line at ELECT (the leader line MATCH compares against), mask at MATCH, both
    // on a promote; a retry loads nothing (header invariant 6).
    // no-reset: read at the cache's pins under cmd_valid_q (reset), and mask_q by
    // the retire's residual update under slot_state_q (reset); neither is
    // reachable before an election loads them.
    always_ff @(posedge clk) begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            if (promote[s]) begin
                line_addr_q[s] <= shadow_line_q[s];
                mask_q[s]      <= shadow_mask_q[s];
            end else begin
                if (slot_state_q[s] == SL_ELECT) begin
                    line_addr_q[s] <= leader_line[s];
                end
                if (slot_state_q[s] == SL_MATCH) begin
                    mask_q[s] <= match[s];
                end
            end
        end
    end

    // ---- the shadow pair ------------------------------------------------------
    // leader_line captured at SH_ELECT, the shadow mask at SH_MATCH; never on an
    // SL_ELECT cycle, since both events that enter SL_ELECT force SH_IDLE.
    // no-reset: shadow_line_q is read at SH_MATCH (always after SH_ELECT) and both
    // by a promote, which needs SH_VALID, reached only after both are written;
    // sh_state_q carries the reset.
    always_ff @(posedge clk) begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            if (sh_state_q[s] == SH_ELECT) begin
                shadow_line_q[s] <= leader_line[s];
            end
            if (sh_state_q[s] == SH_MATCH) begin
                shadow_mask_q[s] <= shadow_match[s];
            end
        end
    end

    // ---- the cache face, selected by the seat ---------------------------------
    // A 2:1 of registers steered by a register: stable all cycle, so REGISTERED.
    assign cmd_is_store_q  = senior_sel_q ? meta_is_store_q[1] : meta_is_store_q[0];
    assign cmd_size_q      = senior_sel_q ? meta_size_q[1]     : meta_size_q[0];
    assign cmd_signed_q    = senior_sel_q ? meta_signed_q[1]   : meta_signed_q[0];
    assign cmd_line_addr_q = senior_sel_q ? line_addr_q[1]     : line_addr_q[0];
    assign cmd_line_addr_lo_q = line_addr_q[0];
    assign cmd_line_addr_hi_q = line_addr_q[1];
    assign cmd_line_sel_q     = senior_sel_q;
    assign cmd_mask_q      = senior_sel_q ? mask_q[1]          : mask_q[0];
    // {zeros, entry, warp} (header invariant 7).
    assign cmd_tag_q       = {{(CLIENT_TAG_W-WARP_W-ENTRY_W){1'b0}},
                              senior_sel_q ? meta_entry_q[1] : meta_entry_q[0],
                              senior_sel_q ? meta_warp_q[1]  : meta_warp_q[0]};

    // Per-lane byte offsets for all lanes, constant for the whole entry; the
    // cache reads only the lanes in cmd_mask_q.
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_wide_pins
        assign cmd_off_q[gi*OFF_W +: OFF_W] = senior_sel_q
                                            ? lane_addr_q[1][gi][OFF_W-1:0]
                                            : lane_addr_q[0][gi][OFF_W-1:0];
    end
    endgenerate

    // ---- the gather-claim face, selected by the filling slot -------------------
    // gcl_mask_q is the residual: at the pulse it still holds the seed, since the
    // entry's first line request has not been accepted.
    assign gcl_warp_q  = claim_sel_q ? meta_warp_q[1]  : meta_warp_q[0];
    assign gcl_entry_q = claim_sel_q ? meta_entry_q[1] : meta_entry_q[0];
    assign gcl_dest_q  = claim_sel_q ? meta_dest_q[1]  : meta_dest_q[0];
    assign gcl_mask_q  = claim_sel_q ? residual_q[1]   : residual_q[0];

    // ---- the entry-retire event -----------------------------------------------
    // §5.2's entry-retire event (header invariant 8). A store's final retire
    // names its latched warp; a seed-empty unload names the meta head's warp,
    // either direction. When both land on one cycle the seed half waits one
    // cycle in eret_pend_q, which cannot be overrun (design note, invariant 10).
    logic              eret_retire_hit;
    logic              eret_seed_hit;
    logic [WARP_W-1:0] eret_retire_warp;
    logic              eret_pend_q;
    logic [WARP_W-1:0] eret_pend_warp_q;

    assign eret_retire_hit  = |(retire_free & meta_is_store_q);
    assign eret_seed_hit    = |seed_free;
    assign eret_retire_warp = retire_free[1] ? meta_warp_q[1] : meta_warp_q[0];

    // Reset: the warp id routes a scoreboard counter decrement.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            eret_valid_q     <= 1'b0;
            eret_warp_q      <= '0;
            eret_pend_q      <= 1'b0;
            eret_pend_warp_q <= '0;
        end else if (eret_retire_hit) begin
            eret_valid_q     <= 1'b1;
            eret_warp_q      <= eret_retire_warp;
            eret_pend_q      <= eret_seed_hit;
            eret_pend_warp_q <= mh_warp_q;
        end else if (eret_seed_hit) begin
            eret_valid_q     <= 1'b1;
            eret_warp_q      <= mh_warp_q;
            eret_pend_q      <= 1'b0;
        end else if (eret_pend_q) begin
            eret_valid_q     <= 1'b1;
            eret_warp_q      <= eret_pend_warp_q;
            eret_pend_q      <= 1'b0;
        end else begin
            eret_valid_q     <= 1'b0;
        end
    end

    // ---- the outcome field this unit does not steer on ------------------------
    // Both §5.3.3 retry causes call for the same re-presentation, so the reason
    // is not steered on here; sunk to keep the unused-signal lint clean.
    logic unused_reason_sink;
    assign unused_reason_sink = |cmd_reason_q;

endmodule
