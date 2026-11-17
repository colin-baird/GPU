// lsu_gather_file — the load gather buffer file (spec §5.2.1): one buffer per (warp, entry)
// collects a load's per-lane values beat by beat and emits one writeback packet once all of
// the load's active lanes are present.
//
// Spec: §5.2.1 (buffers, completion, x0 drop, release order), §5.2 (claim, tag), §5.3 (the
// phased beat walk), §4.3 / §8 (LSU-outstanding counter), §4.7 (writeback).
// Sim mirror: `LoadGatherBufferFile` (sim/include/gpu_sim/timing/load_gather_buffer.h).
//
// Ports (timing_discipline.md classification):
//   gcl_*_q     REGISTERED forward from `lsu_coalescer`: guaranteed-accept claim pulse.
//   gb_busy_q   REGISTERED forward to the coalescer, one bit per row, bit w*ENTRIES + e.
//   wb_*_q      REGISTERED forward from `l1_cluster`, guaranteed-accept: one completion pulse
//               per extraction, carrying its whole lane mask.
//   wbb_*_q     REGISTERED forward from `l1_cluster`, guaranteed-accept: per-beat values, at
//               most one beat per cycle machine-wide (§5.2.1's single extraction port).
//   wbr_*_q     REGISTERED forward to `wb_arbiter`, held until accepted.
//   wbr_accept  COMBINATIONAL backward from `wb_arbiter`; illegal while !wbr_valid_q.
//   gxd_*_q     REGISTERED forward to `scoreboard`: one-cycle pulse per x0 drop,
//               guaranteed-accept and freeze-exempt (this unit takes no stall input).
//
// Rows and the tag. Every per-buffer structure is indexed by row = {warp, entry}; nothing
// routes by dest_reg. The L1 echoes the client tag untouched; `lsu_coalescer` builds it as
//     tag[WARP_W-1:0]                      the claiming warp
//     tag[WARP_W +: ENTRY_W]               the claimed entry
//     tag[CLIENT_TAG_W-1:WARP_W+ENTRY_W]   zero; read by neither unit
// Both fill faces carry it: the beats write the row ahead of the completion pulse.
//
// Schedule: a completion visible in cand_q at T is picked at T, read at T+1 and presented on
// wbr_*_q at T+3 (`LSU_GATHER_WB_REQUEST_CYCLES`); an x0 drop pulses gxd_*_q at T. A claim
// shows on gb_busy_q the cycle after gcl_valid_q.
//
// Input contracts (unguarded; the producers own them):
//   - At most one claim per cycle, never to a busy row, and gcl_mask_q is non-empty.
//   - A fill targets a busy row's claimed load, its mask is a subset of that load's expected
//     mask, no lane is filled twice, and no fill reaches a complete buffer.
//   - A fill's beats carry its pulse's tag, run at most one per cycle, end on the pulse's cycle
//     with wbb_last_q set, serve exactly wb_mask_q's lanes once each, and never interleave
//     with another fill's beats.
//   - Every REGISTERED input is a flop output and is low during reset.
//
// Invariants:
//   1. At most one of cand_q[r] / drop_q[r] is set, and either implies gb_busy_q[r].
//   2. missing_q[r] == expected_q[r] & ~slot_valid[r]: completion is missing_q emptying.
//   3. A row is read only while complete, so no beat writes the row being read.
//   4. rr_ptr_q advances only on a real writeback's accept, to the winner + 1.
//   5. At most one row drops per cycle, so gxd_*_q names one warp.
//   6. wbr_data_q is the RAM's output register and holds because no read issues before accept.
//
// Design note: resources/rtl_units/lsu_gather_file.md
module lsu_gather_file #(
    // Lanes per warp (spec WARP_SIZE) and the per-lane value width.
    parameter int unsigned LANES        = 32,
    parameter int unsigned WORD_W       = 32,
    // Lanes carried per fill beat — §5.3's `line_port_beat_lanes`, the width of
    // the L1's lane<->line datapath. Must divide LANES; LANES / BEAT_LANES is
    // the phase count the beat face's one-hot names.
    parameter int unsigned BEAT_LANES   = 8,
    // Resident warps (§5.2.1). Power of two.
    parameter int unsigned NUM_WARPS    = lsu_pkg::NUM_WARPS,
    parameter int unsigned WARP_W       = lsu_pkg::WARP_W,
    // Gather buffers PER RESIDENT WARP (§5.2.1). Power of two, at least two —
    // a one-entry file has no entry field for the tag to carry, which is a
    // different unit rather than a corner of this one.
    parameter int unsigned ENTRIES      = 4,
    // The L1's opaque client tag; its low ROW_W bits name the buffer (header).
    parameter int unsigned CLIENT_TAG_W = 16
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // Claim face (§5.2.1 *Allocation*): a one-cycle pulse naming the row, the warp and the
    // entry the coalescer picked from that warp's free set.
    input  logic                        gcl_valid_q,
    input  logic [WARP_W-1:0]           gcl_warp_q,
    input  logic [$clog2(ENTRIES)-1:0]  gcl_entry_q,
    input  logic [4:0]                  gcl_dest_q,
    // The load's active mask (§2.6), latched as expected_mask and never
    // re-sampled.
    input  logic [LANES-1:0]            gcl_mask_q,

    // The coalescer's structural-hazard gate (REGISTERED forward), one bit per
    // row, packed {warp, entry} — bit `w*ENTRIES + e`.
    output logic [NUM_WARPS*ENTRIES-1:0] gb_busy_q,

    // Fill face, control half (§5.2.1 *Write port*): one pulse on the extraction's last
    // beat, carrying every lane it populated.
    input  logic                    wb_valid_q,
    input  logic [LANES-1:0]        wb_mask_q,
    input  logic [CLIENT_TAG_W-1:0] wb_tag_q,

    // Fill face, data half (§5.3's phased walk): one byte-enabled RAM write per beat.
    input  logic                         wbb_valid_q,
    // The beat's BEAT_LANES finished lane words, slot l being lane
    // phase*BEAT_LANES + l of the warp.
    input  logic [BEAT_LANES*WORD_W-1:0] wbb_data_q,
    // Which of those slots are live. Clear throughout on an empty beat, which
    // writes nothing.
    input  logic [BEAT_LANES-1:0]        wbb_srv_q,
    // The beat's phase, one-hot: where its slots sit in the LANES-lane row.
    input  logic [LANES/BEAT_LANES-1:0]  wbb_ph_oh_q,
    // The run's end marker, coincident with `wb_valid_q`. The data face's own
    // delimiter; the completion this unit acts on is the control pulse.
    input  logic                         wbb_last_q,
    input  logic [CLIENT_TAG_W-1:0]      wbb_tag_q,

    // Writeback request (§4.7), held until `wbr_accept`.
    output logic                    wbr_valid_q,
    output logic [WARP_W-1:0]       wbr_warp_q,
    output logic [4:0]              wbr_dest_q,
    output logic [LANES-1:0]        wbr_mask_q,
    output logic [LANES*WORD_W-1:0] wbr_data_q,

    // Backward control in (COMBINATIONAL: producer = the writeback arbiter,
    // consumer = this unit). Illegal while `!wbr_valid_q`.
    input  logic                    wbr_accept,

    // x0-drop completion (§5.2.1's drop, §4.3/§8's counter): one pulse per dropped buffer,
    // naming its warp. It ends a live-lane load's entry that never reaches wbr_*.
    output logic                    gxd_valid_q,
    output logic [WARP_W-1:0]       gxd_warp_q
);

    localparam int unsigned WORD_BYTES = WORD_W / 8;
    localparam int unsigned RAM_W      = LANES * WORD_W;
    localparam int unsigned RAM_BE_W   = RAM_W / 8;
    // The beat face's phase count: how many times a beat's data replicates
    // across the row, and how many placements its one-hot chooses between.
    localparam int unsigned BEATS      = LANES / BEAT_LANES;

    // The flat buffer space: row = {warp, entry}, so a warp's entries occupy
    // one contiguous ENTRIES-bit slice of every per-row vector.
    localparam int unsigned ENTRY_W = $clog2(ENTRIES);
    localparam int unsigned ROWS    = NUM_WARPS * ENTRIES;
    localparam int unsigned ROW_W   = WARP_W + ENTRY_W;

    // The pick's band split: four bands once ROWS >= 16, two below, so both index fields
    // stay at least one bit wide.
    localparam int unsigned PGROUPS    = (ROWS >= 16) ? 4 : 2;
    localparam int unsigned GROUP_ROWS = ROWS / PGROUPS;
    localparam int unsigned GIDX_W     = $clog2(PGROUPS);
    localparam int unsigned WIDX_W     = $clog2(GROUP_ROWS);

    // Increment constants, written as replication-concat literals so no
    // integer-width comparison or apostrophe cast appears (both are outside
    // the frontend-intersection subset — rtl_coding_standard.md).
    localparam logic [ROWS-1:0]   ONE_OH  = {{(ROWS-1){1'b0}}, 1'b1};
    localparam logic [ROWS-1:0]   ALL_OH  = {ROWS{1'b1}};
    localparam logic [ROW_W-1:0]  ONE_PTR = {{(ROW_W-1){1'b0}}, 1'b1};

    // Elaboration guards; each fails as an instance of a module named for its rule.
    localparam int BAD_WARP_COUNT = (((1 << WARP_W) != NUM_WARPS)
                                     || (NUM_WARPS < 2)) ? 1 : 0;
    localparam int BAD_ENTRY_COUNT = (((1 << ENTRY_W) != ENTRIES)
                                      || (ENTRIES < 2)) ? 1 : 0;
    localparam int BAD_WORD_WIDTH = ((WORD_W % 8 != 0)
                                     || (RAM_W % 8 != 0)) ? 1 : 0;
    localparam int BAD_TAG_WIDTH  = (CLIENT_TAG_W < ROW_W) ? 1 : 0;
    localparam int BAD_BEAT_SPLIT = ((BEAT_LANES == 0)
                                     || ((LANES % BEAT_LANES) != 0)) ? 1 : 0;
    // {band, within-band} must be the row index, or the banded pick is not lowest-set-bit order.
    localparam int BAD_BAND_SPLIT = (((GROUP_ROWS * PGROUPS) != ROWS)
                                     || ((1 << WIDX_W) != GROUP_ROWS)
                                     || ((1 << GIDX_W) != PGROUPS)
                                     || ((GIDX_W + WIDX_W) != ROW_W)) ? 1 : 0;
    generate
    if (BAD_WARP_COUNT != 0) begin : g_warp_count_guard
        lsu_gather_file_warp_count_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    if (BAD_ENTRY_COUNT != 0) begin : g_entry_count_guard
        lsu_gather_file_entries_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    if (BAD_WORD_WIDTH != 0) begin : g_word_width_guard
        lsu_gather_file_value_width_must_be_a_whole_number_of_bytes u_static_assert ();
    end
    if (BAD_TAG_WIDTH != 0) begin : g_tag_width_guard
        lsu_gather_file_client_tag_must_carry_the_warp_and_entry_index u_static_assert ();
    end
    if (BAD_BEAT_SPLIT != 0) begin : g_beat_split_guard
        lsu_gather_file_beat_lanes_must_divide_lanes u_static_assert ();
    end
    if (BAD_BAND_SPLIT != 0) begin : g_band_split_guard
        lsu_gather_file_pick_bands_must_tile_the_row_index u_static_assert ();
    end
    endgenerate

    // ---- per-buffer control state (§5.2.1), one set per row ---------------
    // `values` is the RAM below; completion is missing_q emptying, so no filled_count.
    logic [4:0]       dest_q       [ROWS];
    logic [LANES-1:0] expected_q   [ROWS];
    // The lanes still owed (invariant 2). Holding the complement keeps expected_q out of the
    // completion test, so expected_q's only reader is the presentation latch.
    logic [LANES-1:0] missing_q    [ROWS];

    // ---- the presentation sequencer ----------------------------------------
    // GB_IDLE   nothing presenting; a completion may be picked.
    // GB_PICK   the winner is registered; the RAM read is issued from it.
    // GB_READ   the read is in flight (OUTPUT_REG=1, so one cycle here).
    // GB_PRESENT the request is up and held until `wbr_accept`.
    typedef enum logic [1:0] {
        GB_IDLE    = 2'd0,
        GB_PICK    = 2'd1,
        GB_READ    = 2'd2,
        GB_PRESENT = 2'd3
    } gb_state_e;

    gb_state_e        state_q;
    gb_state_e        state_d;
    // The pick register: the winning ROW. `wbr_warp_q` is its warp half.
    logic [ROW_W-1:0] wbr_row_q;
    logic [ROW_W-1:0] rr_ptr_q;
    logic             pick_go;
    logic             rd_go;
    logic             accept_fire;

    // ---- completion dispositions (§5.2.1), one pair per row --------------
    // Written by the fill that completes the buffer, split by dest_q (settled since the
    // claim). Registering the split keeps the completion and dest tests out of the pick
    // (timing-driven; undoing it needs a fit). Invariant 1 holds because only a fill sets
    // a bit and the claim, release and drop clear both.
    logic [ROWS-1:0] cand_q;     // completed, real destination: presents
    logic [ROWS-1:0] drop_q;     // completed, x0 destination: released

    // Every row tests whether this fill empties its outstanding set; the fill's decoded
    // one-hot is only the capture enable, so no ROWS:1 select precedes the test.
    logic [ROW_W-1:0] fill_row;
    logic [ROWS-1:0]  row_completes;

    // ---- the round-robin pick (§5.2.1 release order) ---------------------
    // The lowest candidate at or after rr_ptr_q, else (the scan wrapped) the lowest candidate
    // overall. No adder and no data shift: `ALL_OH << rr_ptr_q` shifts a constant. GB_PICK
    // registers the winner into wbr_row_q so the metadata mux reads a settled index
    // (timing-driven; undoing it needs a fit).
    logic [ROWS-1:0]  at_or_above;   // rows at or after the pointer
    logic [ROWS-1:0]  above;         // candidates among them
    logic             any_above;
    logic [ROW_W-1:0] pick_row;
    logic             pick_valid;

    // Bit k is set for k >= rr_ptr_q. Shifting a constant all-ones vector is
    // the pointer decode written in the file's established `ONE_OH << idx`
    // idiom; no ordinal is ever compared against a signal.
    assign at_or_above = ALL_OH << rr_ptr_q;
    assign above       = cand_q & at_or_above;
    assign pick_valid  = |cand_q;

    // Each leg splits into PGROUPS bands of GROUP_ROWS rows. The lowest set bit lies in the
    // lowest non-empty band, and since GROUP_ROWS is a power of two the row is {band index,
    // within-band index}, so no separate encode follows the prefix chains.
    logic [GROUP_ROWS-1:0] abv_loh    [PGROUPS];
    logic [GROUP_ROWS-1:0] cnd_loh    [PGROUPS];
    logic [PGROUPS-1:0]    abv_gnz;
    logic [PGROUPS-1:0]    cnd_gnz;
    logic [PGROUPS-1:0]    abv_goh;
    logic [PGROUPS-1:0]    cnd_goh;
    logic [WIDX_W-1:0]     abv_widx_g [PGROUPS];
    logic [WIDX_W-1:0]     cnd_widx_g [PGROUPS];
    logic [GIDX_W-1:0]     abv_gidx;
    logic [GIDX_W-1:0]     cnd_gidx;
    logic [ROW_W-1:0]      abv_row;
    logic [ROW_W-1:0]      cnd_row;

    assign any_above = |abv_gnz;

    // genvars declared outside the loop headers, inside a generate region
    // (rtl_coding_standard.md § The subset is pinned empirically).
    genvar gk;
    genvar gg;

    generate
    for (gk = 0; gk < ROWS; gk++) begin : g_row
        // Invariant 2's completion test, unconditional, captured only under the fill's enable.
        assign row_completes[gk] = ((missing_q[gk] & ~wb_mask_q) == '0);
    end

    for (gg = 0; gg < PGROUPS; gg++) begin : g_band
        logic [GROUP_ROWS-1:0] abv_g;
        logic [GROUP_ROWS-1:0] cnd_g;

        assign abv_g = above[gg*GROUP_ROWS +: GROUP_ROWS];
        assign cnd_g = cand_q[gg*GROUP_ROWS +: GROUP_ROWS];

        assign abv_gnz[gg] = |abv_g;
        assign cnd_gnz[gg] = |cnd_g;

        // The band's lowest set bit, one encoder per band per leg, all in parallel.
        prio_lowest_oh #(
            .WIDTH  (GROUP_ROWS)
        ) u_abv_loh (
            .in_vec (abv_g),
            .out_oh (abv_loh[gg])
        );

        prio_lowest_oh #(
            .WIDTH  (GROUP_ROWS)
        ) u_cnd_loh (
            .in_vec (cnd_g),
            .out_oh (cnd_loh[gg])
        );
    end
    endgenerate

    // The band-level prefix that names the lowest occupied band — the same
    // encoder over the PGROUPS occupancy bits, run in parallel with the
    // band-wide chains above rather than behind them.
    prio_lowest_oh #(
        .WIDTH  (PGROUPS)
    ) u_abv_goh (
        .in_vec (abv_gnz),
        .out_oh (abv_goh)
    );

    prio_lowest_oh #(
        .WIDTH  (PGROUPS)
    ) u_cnd_goh (
        .in_vec (cnd_gnz),
        .out_oh (cnd_goh)
    );

    // One-hot to binary, twice per leg: within a band, and over the bands. Bit
    // b of an index is the OR of every one-hot position whose ordinal has that
    // bit set; the ordinal test folds at elaboration, so no width-mixed
    // comparison appears. The within-band indices are computed for EVERY band
    // in parallel and the band index selects between them, which is what keeps
    // the band prefix and the band contents off each other's path.
    always_comb begin
        for (int unsigned g = 0; g < PGROUPS; g++) begin
            abv_widx_g[g] = '0;
            cnd_widx_g[g] = '0;
            for (int unsigned b = 0; b < WIDX_W; b++) begin
                for (int unsigned k = 0; k < GROUP_ROWS; k++) begin
                    if (((k >> b) & 32'd1) != 32'd0) begin
                        abv_widx_g[g][b] = abv_widx_g[g][b] | abv_loh[g][k];
                        cnd_widx_g[g][b] = cnd_widx_g[g][b] | cnd_loh[g][k];
                    end
                end
            end
        end

        abv_gidx = '0;
        cnd_gidx = '0;
        for (int unsigned b = 0; b < GIDX_W; b++) begin
            for (int unsigned g = 0; g < PGROUPS; g++) begin
                if (((g >> b) & 32'd1) != 32'd0) begin
                    abv_gidx[b] = abv_gidx[b] | abv_goh[g];
                    cnd_gidx[b] = cnd_gidx[b] | cnd_goh[g];
                end
            end
        end

        abv_row = {abv_gidx, abv_widx_g[abv_gidx]};
        cnd_row = {cnd_gidx, cnd_widx_g[cnd_gidx]};
    end

    // The wrap leg is reached only when no candidate sits at or after the pointer, so the
    // legs never both contribute and the select is a plain 2:1. An all-zero vector encodes
    // to row 0 on either leg; `pick_valid` keeps it uncaptured.
    assign pick_row = any_above ? abv_row : cnd_row;

    always_comb begin
        state_d = state_q;
        pick_go = 1'b0;
        rd_go   = 1'b0;
        case (state_q)
            GB_IDLE: begin
                if (pick_valid) begin
                    pick_go = 1'b1;
                    state_d = GB_PICK;
                end
            end
            GB_PICK: begin
                rd_go   = 1'b1;
                state_d = GB_READ;
            end
            GB_READ: begin
                state_d = GB_PRESENT;
            end
            GB_PRESENT: begin
                if (wbr_accept) begin
                    state_d = GB_IDLE;
                end
            end
            default: begin
                state_d = GB_IDLE;
            end
        endcase
    end

    // Qualifying the accept with the state costs nothing and keeps an
    // out-of-contract pulse (illegal while `!wbr_valid_q`) from releasing a
    // buffer that is not presenting.
    assign accept_fire = (state_q == GB_PRESENT) && wbr_accept;

    // ---- the three per-buffer events ---------------------------------------
    // Decoded to one-hot so the per-row update never compares a loop ordinal against a
    // signal. The claim's row is built from its two fields, the fill's from the tag.
    logic [ROW_W-1:0] claim_row;
    logic [ROWS-1:0]  claim_oh;
    logic [ROWS-1:0]  fill_oh;
    logic [ROWS-1:0]  release_oh;

    assign claim_row  = {gcl_warp_q, gcl_entry_q};
    assign fill_row   = {wb_tag_q[WARP_W-1:0], wb_tag_q[WARP_W +: ENTRY_W]};
    assign claim_oh   = (ONE_OH << claim_row) & {ROWS{gcl_valid_q}};
    assign fill_oh    = (ONE_OH << fill_row)  & {ROWS{wb_valid_q}};
    assign release_oh = (ONE_OH << wbr_row_q) & {ROWS{accept_fire}};

    // Claim, release/drop and fill are mutually exclusive per row by the input contracts;
    // the priority is only a deterministic tie-break. A completing fill steers
    // row_completes into cand_q or drop_q by dest_q (the enable, never the D input).
    // gxd_valid_q rides the drop_q arm, so the two coincide by construction, and fill_oh
    // is one-hot, so at most one row raises it (invariant 5).
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gb_busy_q   <= '0;
            cand_q      <= '0;
            drop_q      <= '0;
            gxd_valid_q <= 1'b0;
        end else begin
            gxd_valid_q <= 1'b0;
            for (int unsigned r = 0; r < ROWS; r++) begin
                if (claim_oh[r]) begin
                    gb_busy_q[r] <= 1'b1;
                    cand_q[r]    <= 1'b0;
                    drop_q[r]    <= 1'b0;
                end else if (release_oh[r] || drop_q[r]) begin
                    gb_busy_q[r] <= 1'b0;
                    cand_q[r]    <= 1'b0;
                    drop_q[r]    <= 1'b0;
                end else if (fill_oh[r]) begin
                    if (dest_q[r] != 5'd0) begin
                        cand_q[r] <= row_completes[r];
                    end else begin
                        drop_q[r]   <= row_completes[r];
                        gxd_valid_q <= row_completes[r];
                    end
                end
            end
        end
    end

    // no-reset: gxd_warp_q is read only while gxd_valid_q (reset) is set, and the fill that
    // raises that pulse loads it. It is the fill row's warp field.
    always_ff @(posedge clk) begin
        if (wb_valid_q) begin
            gxd_warp_q <= fill_row[ROW_W-1:ENTRY_W];
        end
    end

    // no-reset: dest_q / expected_q / missing_q are read only through the
    // fill's completion test, the fill's disposition split and the presentation
    // latch, all gated by `cand_q` / `drop_q` or by a fill's own valid (all
    // reset), and every claim writes all three before its buffer becomes
    // readable.
    always_ff @(posedge clk) begin
        for (int unsigned r = 0; r < ROWS; r++) begin
            if (claim_oh[r]) begin
                dest_q[r]     <= gcl_dest_q;
                expected_q[r] <= gcl_mask_q;
                missing_q[r]  <= gcl_mask_q;
            end else if (release_oh[r] || drop_q[r]) begin
                missing_q[r]  <= '0;
            end else if (fill_oh[r]) begin
                missing_q[r]  <= missing_q[r] & ~wb_mask_q;
            end
        end
    end

    // ---- the sequencer's own state ------------------------------------------
    // `wbr_valid_q` is a flop rather than a decode of `state_q` (the two are
    // provably identical) so the request face is a true flop output, as the
    // REGISTERED-forward classification promises.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q     <= GB_IDLE;
            wbr_valid_q <= 1'b0;
            rr_ptr_q    <= '0;
        end else begin
            state_q     <= state_d;
            wbr_valid_q <= (state_d == GB_PRESENT);
            // §5.2.1: the pointer advances on a real writeback's accept, and
            // on nothing else — an x0 drop must not perturb the ordering.
            if (accept_fire) begin
                rr_ptr_q <= wbr_row_q + ONE_PTR;
            end
        end
    end

    // wbr_row_q is the pick register: RAM read address and metadata mux index. Nothing moves
    // the picked buffer's state while it presents (no claim to a busy row, no fill to a
    // complete one, no release before the accept). wbr_warp_q is its warp field.
    // no-reset: wbr_row_q / wbr_dest_q / wbr_mask_q are read only while wbr_valid_q (reset)
    // is set, plus wbr_row_q as the read address under rd_go one cycle after its load, and in
    // release_oh only through accept_fire, which the presenting state qualifies.
    always_ff @(posedge clk) begin
        if (pick_go) begin
            wbr_row_q <= pick_row;
        end
        if (rd_go) begin
            wbr_dest_q <= dest_q[wbr_row_q];
            wbr_mask_q <= expected_q[wbr_row_q];
        end
    end

    assign wbr_warp_q = wbr_row_q[ROW_W-1:ENTRY_W];

    // ---- the values: one byte-enabled write per fill beat -------------------
    // The beat's data replicates across all BEATS placements of the row and its byte enables
    // are set only in the placement its phase one-hot names. An empty beat writes nothing:
    // `prim_ram_sdp_be` defines wen with wben == '0 as a no-op.
    logic [RAM_BE_W-1:0] ram_wben;
    logic [RAM_W-1:0]    ram_wdata;

    assign ram_wdata = {BEATS{wbb_data_q}};

    always_comb begin
        ram_wben = '0;
        for (int unsigned p = 0; p < BEATS; p++) begin
            if (wbb_ph_oh_q[p]) begin
                for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                    ram_wben[(p*BEAT_LANES + l)*WORD_BYTES +: WORD_BYTES] =
                        {WORD_BYTES{wbb_srv_q[l]}};
                end
            end
        end
    end

    // The beat's target row, unpacked from the tag like the control face's.
    logic [ROW_W-1:0] beat_row;
    assign beat_row = {wbb_tag_q[WARP_W-1:0], wbb_tag_q[WARP_W +: ENTRY_W]};

    // Invariant 6: `rdata_q` holds while ren is low, and no read issues until the present
    // request is accepted.
    prim_ram_sdp_be #(
        .WIDTH      (RAM_W),
        .DEPTH      (ROWS),
        .OUTPUT_REG (1)
    ) u_values (
        .clk    (clk),
        .wen    (wbb_valid_q),
        .wben   (ram_wben),
        .waddr  (beat_row),
        .wdata  (ram_wdata),
        .ren    (rd_go),
        .raddr  (wbr_row_q),
        .rdata_q(wbr_data_q)
    );

    // Fill-face bits this unit does not read, sunk for the lint gate: the tag bits above the
    // row fields, and wbb_last_q (completion comes from the coincident wb_valid_q pulse,
    // which carries the whole lane mask).
    logic unused_fill_sink;
    generate
    if (CLIENT_TAG_W > ROW_W) begin : g_tag_sink
        assign unused_fill_sink = wbb_last_q
                                  | (|wb_tag_q[CLIENT_TAG_W-1:ROW_W])
                                  | (|wbb_tag_q[CLIENT_TAG_W-1:ROW_W]);
    end else begin : g_no_tag_sink
        assign unused_fill_sink = wbb_last_q;
    end
    endgenerate

endmodule
