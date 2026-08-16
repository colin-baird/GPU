// lsu_addr_fifo — the LOAD/STORE DECOUPLING FIFO (spec §5.1), beat-shaped. The
// queue that lets address generation fill an entry and move on while the cache
// side consumes entries asynchronously: ENTRIES entries deep (§5.1's
// architectural 4), each entry one warp's 32 addresses, 32 store words and one
// meta record.
//
// Sim mirror: TimingModel's `RegFifo<AddrGenFIFOEntry>` — the cross-stage FIFO
// between `LdStUnit` and `CoalescingUnit`. Depth is identical; the SHAPE is
// not, for the reason below.
//
// ---------------------------------------------------------------------
// WHY THE PAYLOAD IS BEATS IN BLOCK RAM, NOT ENTRIES IN FLOPS
//
// The sim's entry is a whole warp: 32 addresses + 32 store words = 2,048 bits,
// times 4 entries = ~8.2 K flops. That is most of what the write-around
// campaign just deleted from the cache, spent back on a queue, and it is spent
// against the binding constraint (the ALM ledger) rather than the slack one
// (M10K).
//
// So the payload is stored AS THE PRODUCER GENERATES IT: one BEAT RECORD per
// cycle — BEAT_LANES addresses and their store words — into a `fifo_ram` of
// ENTRIES*BEATS rows. The FIFO's write port is then exactly the width of
// `lsu_agen`'s adder bank, no serializer stands between them, and the whole
// entry never exists at full width on either side. Only the meta sideband,
// ~44 bits x ENTRIES, is worth flopping (`fifo_reg`).
//
// The consumer pays for the shape by unloading an entry over BEATS cycles
// instead of reading it flat — hidden under the L1's acceptance cadence.
//
// ---------------------------------------------------------------------
// THE LOAD-BEARING INVARIANT: A META HEAD IMPLIES ITS BEATS
//
// `lsu_agen` pushes an entry's meta record on the SAME CYCLE as that entry's
// FINAL beat. Both queues have the same one-cycle show-ahead push latency, so
// the cycle a meta record becomes the meta head is a cycle on which ALL BEATS
// of its entry are already resident in the beat queue, ahead of any later
// entry's beats (both queues are strictly FIFO and the producer is serial).
//
// Therefore: ONCE `mh_valid_q` IS SET, THE CONSUMER MAY POP `BEATS` BEATS
// UNCONDITIONALLY. No per-beat valid check, no possibility of interleaving two
// entries' beats, no partial entry ever visible. That is the entire reason the
// meta record travels last and on a separate queue, and every other property
// here is subordinate to it.
//
// ---------------------------------------------------------------------
// ENTRY ACCOUNTING AND THE `entry_free_q` GATE
//
// `entry_count_q` counts OUTSTANDING ENTRIES: an entry becomes outstanding on
// its FIRST beat push and stops on its META POP. Counting from the first beat
// rather than from the meta push is what makes the gate sound for a producer
// that accepts its next operation on the same cycle its previous meta lands —
// which `lsu_agen` does, at its BEATS+1-cycle accept cadence. Counting on the
// meta would leave that in-flight entry invisible for a whole walk and admit
// one entry too many.
//
// The first beat of an entry is identified without a beat counter, and so
// without any assumption about BEATS: `in_entry_q` is set by a beat push and
// cleared by a meta push, so the first beat after a meta (or after reset) opens
// the next entry. The accounting re-synchronizes on every meta.
//
// `entry_free_q` is that count against the depth, REGISTERED from the
// next-cycle value so it is exact on the cycle the producer reads it. The
// producer checks it once, before starting a walk (`lsu_agen`'s entry gate),
// which is what makes the push face guaranteed-accept.
//
// FREEING ON THE META POP BOUNDS THE BEAT QUEUE. A counted entry — one whose
// meta has not popped — contributes at most BEATS resident beat rows, and an
// uncounted one contributes none, provided a meta pop never PRECEDES its
// entry's last beat pop (the input contract below). `lsu_coalescer` rides its
// `mh_pop` on the last unload beat, the tightest a conforming consumer may be.
// Resident rows are therefore bounded by ENTRIES*BEATS — the beat queue's
// depth — and `fifo_ram` can never go full. Both queues' own `full_q` /
// `size_q` are consequently unread here and sunk (the `l1_fill_skid` idiom),
// as is the beat queue's `pushes_q`; the META queue's `pushes_q` is the one
// sub-queue observable that leaves the unit, as `meta_pushes_q` (see the port
// list — it is the entry-grain push total §4.3's issue gate subtracts against).
//
// ---------------------------------------------------------------------
// CHANNEL CONTRACTS (timing_discipline.md classification in the port list)
//
//   - beat_*_q / meta_*_q: REGISTERED forward from `lsu_agen`'s `g_` (or `s_`)
//     push face, taken verbatim. GUARANTEED-ACCEPT — no backward wire.
//   - entry_free_q / entry_count_q / meta_pushes_q: REGISTERED occupancy out.
//     `entry_free_q` is the producer's gate; `entry_count_q` is the §5.1 FIFO
//     occupancy and `meta_pushes_q` the entry-grain committed push total that
//     the warp scheduler's issue gate reads together (§4.3), neither of which
//     has an RTL consumer yet.
//   - mh_*_q / bh_*_q: REGISTERED forward, show-ahead (both FIFOs' contract).
//   - bh_pop / mh_pop: COMBINATIONAL backward (producer = the coalescer,
//     consumer = this unit). Each is ILLEGAL while its head is invalid.
//
// INPUT CONTRACTS (unguarded — the two ends own them)
//   - Beat pushes arrive in entry-sized groups and each group's LAST beat push
//     shares its cycle with that entry's meta push. A group split by a meta, or
//     a meta with no beats, desynchronizes the entry accounting.
//   - The producer never starts an entry while `!entry_free_q`.
//   - The consumer pops exactly BEATS beats per meta pop, and never pops the
//     meta BEFORE the last of them. Popping a meta without its beats would
//     leak beat-queue rows the entry accounting has already released, and the
//     depth bound above rests on that ordering.
//
// META RECORD PACKING: the layout is `lsu_agen`'s, restated below field for
// field (see that module's header for the table and for why the two copies
// exist). A change to one is a change to both.
module lsu_addr_fifo #(
    // Lanes per warp (spec WARP_SIZE) and lanes per beat record — the shape
    // `lsu_agen` generates in. BEATS = LANES / BEAT_LANES rows per entry.
    parameter int unsigned LANES      = 32,
    parameter int unsigned BEAT_LANES = 8,
    parameter int unsigned WORD_W     = 32,
    parameter int unsigned WARP_W     = lsu_pkg::WARP_W,
    // Architectural rd width (RV32, spec §2.1) — see lsu_agen's parameter note.
    parameter int unsigned DEST_W     = 5,
    // Entries. Spec §5.1's decoupling-FIFO depth; mirrors the sim's
    // `addr_gen_fifo_depth` (default 4).
    parameter int unsigned ENTRIES    = 4,
    // Derived record widths — parameters because the port list needs them,
    // pinned to their derivations by the elaboration guards below.
    parameter int unsigned BEAT_REC_W = 2 * BEAT_LANES * WORD_W,
    parameter int unsigned META_W     = LANES + 1 + 2 + 1 + DEST_W + WARP_W
) (
    input  logic                          clk,
    input  logic                          rst_n,

    // ---- push face in (REGISTERED forward from lsu_agen, guaranteed-accept)
    // `meta_push_q` shares its cycle with the entry's final `beat_push_q`.
    input  logic                          beat_push_q,
    input  logic [BEAT_REC_W-1:0]         beat_data_q,
    input  logic                          meta_push_q,
    input  logic [META_W-1:0]             meta_data_q,

    // ---- occupancy out (REGISTERED forward) --------------------------------
    // `entry_free_q`: at least one whole entry slot is free — the producer's
    // pre-walk gate. `entry_count_q`: outstanding entries, for the scheduler's
    // §4.3 issue gate (no RTL consumer yet).
    //
    // `meta_pushes_q`: the meta queue's free-running COMMITTED push count, one
    // count per ENTRY — that is, one per accepted SIMT operation, the grain the
    // sim counts in (`LdStUnit::current_fifo_total_pushes()`, one increment per
    // whole-entry push). It WRAPS: a producer computing
    // in-flight = (its own issued total - this) must use modular arithmetic,
    // which is exact while the true in-flight population stays inside the
    // counter's range — one bit above the occupancy width, so twice ENTRIES+1.
    //
    // GRAIN NOTE for the §4.3 gate, which pairs this with `entry_count_q`: the
    // two count at DIFFERENT EVENTS. `entry_count_q` opens an entry on its
    // FIRST beat push (the accounting above); `meta_pushes_q` counts that entry
    // one walk later, at its META push. A gate forming
    // (issued - meta_pushes_q) + entry_count_q therefore counts a MID-WALK
    // entry twice — an over-count of at most ONE entry, since the producer is
    // serial and only one walk is ever open. It is never an under-count, so the
    // gate cannot admit an entry the queue has no room for; it is simply one
    // entry more conservative than the sim's during a walk. Making the pair
    // exact instead would take a second counter incremented on `entry_start`.
    output logic                          entry_free_q,
    output logic [$clog2(ENTRIES+1)-1:0]  entry_count_q,
    output logic [$clog2(ENTRIES+1):0]    meta_pushes_q,

    // ---- meta head out (REGISTERED forward, show-ahead) --------------------
    // The record unpacked into its fields. Qualified by `mh_valid_q`.
    output logic                          mh_valid_q,
    output logic [WARP_W-1:0]             mh_warp_q,
    output logic [DEST_W-1:0]             mh_dest_q,
    output logic                          mh_is_store_q,
    output logic [1:0]                    mh_size_q,
    output logic                          mh_signed_q,
    output logic [LANES-1:0]              mh_mask_q,

    // ---- beat head out (REGISTERED forward, show-ahead) --------------------
    output logic                          bh_valid_q,
    output logic [BEAT_REC_W-1:0]         bh_data_q,

    // ---- backward control in (COMBINATIONAL: producer = the coalescer,
    // consumer = this unit). Each is ILLEGAL while its head is invalid.
    input  logic                          bh_pop,
    input  logic                          mh_pop
);

    localparam int unsigned BEATS      = LANES / BEAT_LANES;
    localparam int unsigned BEAT_DEPTH = ENTRIES * BEATS;
    localparam int unsigned ECNT_W     = $clog2(ENTRIES + 1);

    localparam logic [ECNT_W-1:0] ECNT_ONE  = {{(ECNT_W-1){1'b0}}, 1'b1};
    localparam logic [ECNT_W-1:0] ECNT_FULL = ENTRIES[ECNT_W-1:0];

    // Meta field positions — `lsu_agen`'s layout, restated.
    localparam int unsigned META_MASK_LSB   = 0;
    localparam int unsigned META_SIGNED_LSB = META_MASK_LSB + LANES;
    localparam int unsigned META_SIZE_LSB   = META_SIGNED_LSB + 1;
    localparam int unsigned META_STORE_LSB  = META_SIZE_LSB + 2;
    localparam int unsigned META_DEST_LSB   = META_STORE_LSB + 1;
    localparam int unsigned META_WARP_LSB   = META_DEST_LSB + DEST_W;
    localparam int unsigned META_TOTAL_W    = META_WARP_LSB + WARP_W;

    // Elaboration guards, in the house static-assert idiom (an instance of a
    // module that does not exist, so a violation fails elaboration under the
    // assertion's NAME and costs nothing when it holds).
    localparam int BAD_BEAT_LANES = ((BEAT_LANES == 0)
                                     || ((LANES % BEAT_LANES) != 0)) ? 1 : 0;
    localparam int BAD_ENTRIES    = (ENTRIES < 2) ? 1 : 0;
    localparam int BAD_DEPTH      = (BEAT_DEPTH < 4) ? 1 : 0;
    localparam int BAD_WORD_W     = (WORD_W != lsu_pkg::ADDR_W) ? 1 : 0;
    localparam int BAD_META_W     = (META_W != META_TOTAL_W) ? 1 : 0;
    localparam int BAD_BEAT_REC_W = (BEAT_REC_W != (2 * BEAT_LANES * WORD_W)) ? 1 : 0;
    generate
    if (BAD_BEAT_LANES != 0) begin : g_beat_lanes_guard
        lsu_addr_fifo_beat_lanes_must_divide_lanes u_static_assert ();
    end
    if (BAD_ENTRIES != 0) begin : g_entries_guard
        lsu_addr_fifo_entries_must_be_at_least_two u_static_assert ();
    end
    if (BAD_DEPTH != 0) begin : g_depth_guard
        lsu_addr_fifo_beat_depth_must_be_at_least_the_fifo_output_path u_static_assert ();
    end
    if (BAD_WORD_W != 0) begin : g_word_w_guard
        lsu_addr_fifo_word_width_must_be_the_transport_address_width u_static_assert ();
    end
    if (BAD_META_W != 0) begin : g_meta_w_guard
        lsu_addr_fifo_meta_width_must_equal_the_sum_of_its_fields u_static_assert ();
    end
    if (BAD_BEAT_REC_W != 0) begin : g_beat_rec_w_guard
        lsu_addr_fifo_beat_record_must_be_an_address_half_and_a_store_half u_static_assert ();
    end
    endgenerate

    // ---- the beat queue -------------------------------------------------------
    // `fifo_ram`, so the bulk lands in a `prim_ram_sdp` instance (the only legal
    // home for storage inference, contract rule 2) rather than in ~8 K flops.
    // `stall` is tied low: no global writeback freeze is wired at this level
    // yet, the `l1_fill_skid` posture.
    logic                            beat_full_q;
    logic [$clog2(BEAT_DEPTH+1)-1:0] beat_size_q;
    logic [$clog2(BEAT_DEPTH+1):0]   beat_pushes_q;

    fifo_ram #(
        .WIDTH (BEAT_REC_W),
        .DEPTH (BEAT_DEPTH)
    ) u_beats (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (beat_push_q),
        .push_data    (beat_data_q),
        .head_valid_q (bh_valid_q),
        .head_data_q  (bh_data_q),
        .full_q       (beat_full_q),
        .size_q       (beat_size_q),
        .pushes_q     (beat_pushes_q),
        .pop          (bh_pop),
        .stall        (1'b0)
    );

    // ---- the meta sideband ----------------------------------------------------
    // `fifo_reg`: ENTRIES x META_W is ~176 bits, comfortably flops, and a block
    // RAM at this depth would be an MLAB inferred behind the design's back.
    logic              meta_full_q;
    logic [ECNT_W-1:0] meta_size_q;
    logic [META_W-1:0] meta_head;

    fifo_reg #(
        .WIDTH (META_W),
        .DEPTH (ENTRIES)
    ) u_meta (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (meta_push_q),
        .push_data    (meta_data_q),
        .head_valid_q (mh_valid_q),
        .head_data_q  (meta_head),
        .full_q       (meta_full_q),
        .size_q       (meta_size_q),
        .pushes_q     (meta_pushes_q),
        .pop          (mh_pop),
        .stall        (1'b0)
    );

    // The head fields, unpacked. Pure wiring off a registered head, so the
    // ports keep their `_q` classification.
    assign mh_mask_q     = meta_head[META_MASK_LSB  +: LANES];
    assign mh_signed_q   = meta_head[META_SIGNED_LSB];
    assign mh_size_q     = meta_head[META_SIZE_LSB  +: 2];
    assign mh_is_store_q = meta_head[META_STORE_LSB];
    assign mh_dest_q     = meta_head[META_DEST_LSB  +: DEST_W];
    assign mh_warp_q     = meta_head[META_WARP_LSB  +: WARP_W];

    // ---- entry accounting -----------------------------------------------------
    logic in_entry_q;
    logic entry_start;

    assign entry_start = beat_push_q && !in_entry_q;

    logic [ECNT_W-1:0] entry_count_d;
    always_comb begin
        entry_count_d = entry_count_q;
        if (entry_start && !mh_pop) begin
            entry_count_d = entry_count_q + ECNT_ONE;
        end else if (mh_pop && !entry_start) begin
            entry_count_d = entry_count_q - ECNT_ONE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            in_entry_q    <= 1'b0;
            entry_count_q <= '0;
            entry_free_q  <= 1'b1;
        end else begin
            // A meta closes the entry its beat shares a cycle with, so the
            // next beat push opens the next one.
            if (meta_push_q) begin
                in_entry_q <= 1'b0;
            end else if (beat_push_q) begin
                in_entry_q <= 1'b1;
            end

            entry_count_q <= entry_count_d;
            entry_free_q  <= (entry_count_d != ECNT_FULL);
        end
    end

    // ---- occupancy outputs the sub-queues expose and this unit does not read --
    // The entry accounting above is the depth of record, and it bounds both
    // queues strictly inside their capacity (see the header), so neither
    // `full_q` can be reached and nothing steers on either `size_q`. They are
    // sunk rather than left dangling so the lint gate keeps its teeth
    // everywhere else — the `l1_fill_skid` idiom. The meta queue's `pushes_q`
    // has left this list: it is `meta_pushes_q`, a real output now.
    logic unused_occupancy_sink;
    assign unused_occupancy_sink = beat_full_q && (|beat_size_q) && (|beat_pushes_q)
                                   && meta_full_q && (|meta_size_q);

endmodule
