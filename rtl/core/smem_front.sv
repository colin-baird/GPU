// smem_front — the shared-memory front end (spec §2.4, §5.1, §5.7): assembles
// lsu_cluster's shared-memory push face (BEATS beat records and one meta record) into one
// smem_pkg::smem_fifo_entry_t on smem_unit's SIMT queue push face.
// Sim mirror: LdStUnit's shared-path push (sim/src/timing/ldst_unit.cpp, the
// target_is_shared selection into TimingModel's shared_mem_fifo_), which pushes one whole
// entry in one cycle; this module pushes on the meta cycle, so the beats add no latency.
//
// Ports:
//   s_beat_*, s_meta_*      REGISTERED in, guaranteed-accept; s_meta_push_q shares its
//                           cycle with the entry's final s_beat_push_q (lsu_agen; the
//                           spec §5.1 RTL note).
//   s_entry_free_q          REGISTERED out: room for one more entry; lsu_agen reads it once
//                           per operation, before its walk.
//   fifo_push, fifo_entry   out to smem_unit. fifo_push while fifo_full_q is illegal;
//                           s_entry_free_q and §4.3's issue-side gate prevent it.
//   fifo_size_q             REGISTERED in: smem_unit's committed queue size.
//   No writeback-stall pin: lsu_cluster has no freeze port and smem_unit is exempt from
//   the stall (§4.7), so one meta push is one entry.
//
// Parameter limits: BEAT_LANES splits LANES into at least two beats; FIFO_DEPTH equals
// smem_unit's queue depth; META_W and BEAT_REC_W equal their derivations (guards below).
//
// Meta record, the layout lsu_agen and lsu_addr_fifo also define (a change to one is a
// change to all three; the META_*_LSB localparams are this copy):
//   [31:0] mask -> active_mask    [32] signed, [34:33] size -> dropped (§2.4 word-only)
//   [35] is_store -> !is_load     [40:36] dest -> dest    [43:41] warp -> warp
// Beat record: lane j's address at [j*WORD_W +: WORD_W], its store word BEAT_LANES*WORD_W
// above that.
//
// Invariants:
//   1. On the meta cycle each beat of the entry is in the shift chain or live on
//      s_beat_data_q, so the whole entry is available combinationally.
//   2. The chain advances only on s_beat_push_q, so global-path beats never disturb it.
//   3. An entry counts against the queue from its first beat push, not from its meta:
//      the AGU accepts its next operation on the cycle its previous meta lands.
//   4. A concurrent pop is invisible to the gate, so it is conservative by at most one
//      cycle when the queue is full: the AGU waits and re-reads, deferring a walk but
//      never losing one.
module smem_front #(
    // Lanes per warp (spec WARP_SIZE) and the machine word.
    parameter int unsigned LANES      = smem_pkg::LANES,
    parameter int unsigned WORD_W     = smem_pkg::WORD_W,
    // §5.1's address-generation cadence: lanes per AGU beat record.
    parameter int unsigned BEAT_LANES = 8,
    // Warp tag and architectural rd widths (§3, §2.1).
    parameter int unsigned WARP_W     = smem_pkg::WARP_W,
    parameter int unsigned DEST_W     = smem_pkg::DEST_W,
    // §5.7's `shared_mem_fifo_depth`; must equal smem_unit's queue depth.
    parameter int unsigned FIFO_DEPTH = smem_pkg::FIFO_DEPTH,
    // Derived record widths, as `lsu_cluster` declares them; guards pin them below.
    parameter int unsigned BEAT_REC_W = 2 * BEAT_LANES * WORD_W,
    parameter int unsigned META_W     = LANES + 1 + 2 + 1 + DEST_W + WARP_W
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // ---- AGU shared push face in (`lsu_cluster`'s `s_*`, pin for pin) -----
    // REGISTERED forward, guaranteed-accept.
    input  logic                            s_beat_push_q,
    input  logic [BEAT_REC_W-1:0]           s_beat_data_q,
    input  logic                            s_meta_push_q,
    input  logic [META_W-1:0]               s_meta_data_q,
    // REGISTERED: the shared face's half of the AGU's entry gate.
    output logic                            s_entry_free_q,

    // ---- scratchpad queue push face out (`smem_unit`'s, pin for pin) ------
    // Driven straight from the REGISTERED meta face.
    output logic                            fifo_push,
    output smem_pkg::smem_fifo_entry_t      fifo_entry,
    // REGISTERED occupancy in: `smem_unit`'s committed queue size.
    input  logic [$clog2(FIFO_DEPTH+1)-1:0] fifo_size_q
);

    // Geometry aliases (no import statements: rtl_coding_standard.md § Imports).
    localparam int unsigned BEATS     = LANES / BEAT_LANES;
    localparam int unsigned BEAT_BITS = BEAT_LANES * WORD_W;
    localparam int unsigned VEC_W     = LANES * WORD_W;
    localparam int unsigned SIZE_W    = $clog2(FIFO_DEPTH + 1);
    // One bit above the queue's own count so the two in-assembly terms fit.
    localparam int unsigned OCC_W     = SIZE_W + 1;

    // Constant-context size casts (permitted only in localparam initializers,
    // rtl_coding_standard.md § The subset is pinned empirically).
    localparam logic [OCC_W-1:0] OCC_ONE   = OCC_W'(1);
    localparam logic [OCC_W-1:0] OCC_DEPTH = OCC_W'(FIFO_DEPTH);

    // The meta record's field positions (header table).
    localparam int unsigned META_MASK_LSB   = 0;
    localparam int unsigned META_SIGNED_LSB = META_MASK_LSB + LANES;
    localparam int unsigned META_SIZE_LSB   = META_SIGNED_LSB + 1;
    localparam int unsigned META_STORE_LSB  = META_SIZE_LSB + 2;
    localparam int unsigned META_DEST_LSB   = META_STORE_LSB + 1;
    localparam int unsigned META_WARP_LSB   = META_DEST_LSB + DEST_W;
    localparam int unsigned META_TOTAL_W    = META_WARP_LSB + WARP_W;

    // ---- elaboration guards ------------------------------------------------
    localparam int BAD_BEAT_LANES = ((BEAT_LANES == 0)
                                     || ((LANES % BEAT_LANES) != 0)
                                     || (BEATS < 2)) ? 1 : 0;
    localparam int BAD_META_W     = (META_W != META_TOTAL_W) ? 1 : 0;
    localparam int BAD_BEAT_REC_W = (BEAT_REC_W != (2 * BEAT_BITS)) ? 1 : 0;
    localparam int BAD_ENTRY_W    = (smem_pkg::FIFO_ENTRY_W
                                     != (WARP_W + DEST_W + 1 + LANES
                                         + 2 * VEC_W)) ? 1 : 0;
    generate
    if (BAD_BEAT_LANES != 0) begin : g_beat_lanes_guard
        smem_front_beat_lanes_must_divide_lanes_into_at_least_two_beats u_static_assert ();
    end
    if (BAD_META_W != 0) begin : g_meta_w_guard
        smem_front_meta_width_must_equal_the_sum_of_its_fields u_static_assert ();
    end
    if (BAD_BEAT_REC_W != 0) begin : g_beat_rec_w_guard
        smem_front_beat_record_must_be_an_address_half_and_a_store_half u_static_assert ();
    end
    if (BAD_ENTRY_W != 0) begin : g_entry_w_guard
        smem_front_entry_geometry_must_match_the_scratchpad_package u_static_assert ();
    end
    endgenerate

    // ==== The beat shift chain (rtl/common pipe_delay) ====
    // Tap i at [i*BEAT_REC_W +: BEAT_REC_W] holds the record pushed i+1 beat pushes
    // ago. No reset (pipe_delay): taps are read only on a meta cycle, after all BEATS
    // beats of that entry were pushed.
    logic [(BEATS-1)*BEAT_REC_W-1:0] beat_tap;

    genvar gb;
    generate
    for (gb = 0; gb < BEATS - 1; gb++) begin : g_beat_chain
        if (gb == 0) begin : g_head
            pipe_delay #(
                .WIDTH (BEAT_REC_W),
                .DEPTH (1)
            ) u_stage (
                .clk (clk),
                .en  (s_beat_push_q),
                .d   (s_beat_data_q),
                .q   (beat_tap[0 +: BEAT_REC_W])
            );
        end else begin : g_link
            pipe_delay #(
                .WIDTH (BEAT_REC_W),
                .DEPTH (1)
            ) u_stage (
                .clk (clk),
                .en  (s_beat_push_q),
                .d   (beat_tap[(gb-1)*BEAT_REC_W +: BEAT_REC_W]),
                .q   (beat_tap[gb*BEAT_REC_W +: BEAT_REC_W])
            );
        end
    end
    endgenerate

    // ---- the entry's lane groups, oldest first -----------------------------
    // Group b (lanes b*BEAT_LANES .. b*BEAT_LANES+BEAT_LANES-1) is the record
    // pushed BEATS-1-b pushes ago; the last group is live on the face. Held as
    // one FLAT vector so every downstream reference is a plain part-select.
    logic [BEATS*BEAT_REC_W-1:0] group_flat;

    genvar gg;
    generate
    for (gg = 0; gg < BEATS; gg++) begin : g_groups
        if (gg == BEATS - 1) begin : g_live
            assign group_flat[gg*BEAT_REC_W +: BEAT_REC_W] = s_beat_data_q;
        end else begin : g_held
            assign group_flat[gg*BEAT_REC_W +: BEAT_REC_W]
                 = beat_tap[(BEATS - 2 - gg)*BEAT_REC_W +: BEAT_REC_W];
        end
    end
    endgenerate

    // ---- the assembled lane vectors ----------------------------------------
    logic [VEC_W-1:0] entry_addr;
    logic [VEC_W-1:0] entry_data;

    always_comb begin
        entry_addr = '0;
        entry_data = '0;
        for (int unsigned c = 0; c < BEATS; c++) begin
            for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                entry_addr[(c*BEAT_LANES + l)*WORD_W +: WORD_W]
                    = group_flat[c*BEAT_REC_W + l*WORD_W +: WORD_W];
                entry_data[(c*BEAT_LANES + l)*WORD_W +: WORD_W]
                    = group_flat[c*BEAT_REC_W + BEAT_BITS + l*WORD_W +: WORD_W];
            end
        end
    end

    // Packed in smem_fifo_entry_t's field declaration order, MSB first.
    logic [smem_pkg::FIFO_ENTRY_W-1:0] entry_d;
    assign entry_d = {s_meta_data_q[META_WARP_LSB +: WARP_W],
                      s_meta_data_q[META_DEST_LSB +: DEST_W],
                      !s_meta_data_q[META_STORE_LSB],
                      s_meta_data_q[META_MASK_LSB +: LANES],
                      entry_addr,
                      entry_data};

    assign fifo_entry = entry_d;
    assign fifo_push  = s_meta_push_q;

    // ==== The entry gate (header invariants 3-4) ====
    logic in_entry_q;
    logic in_entry_d;

    always_comb begin
        in_entry_d = in_entry_q;
        if (s_meta_push_q) begin
            in_entry_d = 1'b0;      // the meta closes the entry its beat shares
        end else if (s_beat_push_q) begin
            in_entry_d = 1'b1;      // the first beat after a meta opens the next
        end
    end

    logic [OCC_W-1:0] occ_d;
    always_comb begin
        occ_d = {1'b0, fifo_size_q};
        if (s_meta_push_q) begin
            occ_d = occ_d + OCC_ONE;
        end
        if (in_entry_d) begin
            occ_d = occ_d + OCC_ONE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            in_entry_q     <= 1'b0;
            s_entry_free_q <= 1'b1;
        end else begin
            in_entry_q     <= in_entry_d;
            s_entry_free_q <= (occ_d < OCC_DEPTH);
        end
    end

    // The meta's size and signedness fields: §2.4's SHLD/SHST are word-only.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_meta;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_meta = ^{s_meta_data_q[META_SIGNED_LSB],
                           s_meta_data_q[META_SIZE_LSB +: 2]};

endmodule
