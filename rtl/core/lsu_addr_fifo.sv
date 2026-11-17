// lsu_addr_fifo — the load/store decoupling FIFO: ENTRIES warp entries, each held as BEATS
// beat records in a block-RAM queue plus one meta record in a flopped sideband queue.
//
// Spec: §5.1 (the decoupling FIFO and its RTL note), §4.3 (the issue gate's FIFO terms).
// Sim mirror: TimingModel's RegFifo<AddrGenFIFOEntry> between LdStUnit and CoalescingUnit;
//   same depth, but the sim holds an entry whole and this unit holds it as BEATS beat rows.
//
// Ports:
//   beat_*_q / meta_*_q  in, REGISTERED forward from lsu_agen's g_ face; guaranteed-accept.
//   entry_free_q         out, REGISTERED: a whole entry slot is free (lsu_agen's pre-walk gate).
//   entry_count_q        out, REGISTERED: outstanding entries, first beat push to meta pop (§5.1).
//   meta_pushes_q        out, REGISTERED: wrapping meta-push count, one per entry (§4.3).
//   mh_*_q / bh_*_q      out, REGISTERED forward, show-ahead heads.
//   bh_pop / mh_pop      in, COMBINATIONAL backward from lsu_coalescer; illegal on an invalid head.
//
// Input contracts (unguarded; the two ends own them):
//   - Beats arrive in groups of BEATS; a group's last beat push shares its cycle with its meta.
//   - The producer never starts an entry while !entry_free_q.
//   - The consumer pops BEATS beats per meta pop and never pops a meta before its last beat.
//
// Parameters: BEAT_LANES divides LANES; ENTRIES >= 2; WORD_W == lsu_pkg::ADDR_W; BEAT_REC_W and
// META_W are pinned to their derivations (elaboration guards below).
//
// Invariants:
//   1. A valid meta head implies its entry's BEATS beats are resident, ahead of later entries'.
//   2. An entry is counted from its first beat push, not its meta push.
//   3. Resident beat rows never exceed ENTRIES*BEATS, so neither sub-queue reaches full.
//
// Meta record layout: lsu_agen's META_*_LSB localparams, restated below.
// Design note: resources/rtl_units/lsu_addr_fifo.md
module lsu_addr_fifo #(
    // Lanes per warp (spec WARP_SIZE) and lanes per beat record, as lsu_agen generates them.
    parameter int unsigned LANES      = 32,
    parameter int unsigned BEAT_LANES = 8,
    parameter int unsigned WORD_W     = 32,
    parameter int unsigned WARP_W     = lsu_pkg::WARP_W,
    // Architectural rd width (RV32, spec §2.1).
    parameter int unsigned DEST_W     = 5,
    // §5.1's decoupling-FIFO depth; mirrors SimConfig::addr_gen_fifo_depth.
    parameter int unsigned ENTRIES    = 4,
    // Derived record widths: parameters because the port list needs them.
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
    // `entry_free_q`: at least one whole entry slot is free. `entry_count_q`: outstanding
    // entries. `meta_pushes_q`: the meta queue's committed push count, one per entry (the grain
    // of LdStUnit::current_fifo_total_pushes()); it wraps, so a consumer subtracts it modularly.
    // §4.3's gate pairs it with `entry_count_q`, which counts an entry one walk earlier.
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

    // Elaboration guards: an instance of a nonexistent module fails elaboration under its name.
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
    // Block-RAM storage through `fifo_ram` (rtl/CLAUDE.md rule 2). `stall` is tied low: the
    // LSU takes no writeback stall (§4.7; lsu_dispatch deduplicates its input instead).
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
    // `fifo_reg`: ENTRIES x META_W is small enough for flops.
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
    // `in_entry_q`: a beat has been pushed since the last meta push. The first beat push with
    // it clear opens an entry (`entry_start`), so no beat counter is needed.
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

    // `entry_free_q` is registered from `entry_count_d`, so it is exact on the cycle it is read.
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

    // ---- sub-queue occupancy this unit does not read --------------------------
    // The entry accounting bounds both queues inside their capacity (invariant 3), so neither
    // `full_q` is reachable and nothing steers on `size_q`. Sunk so the lint gate keeps its
    // unused-signal check everywhere else.
    logic unused_occupancy_sink;
    assign unused_occupancy_sink = beat_full_q && (|beat_size_q) && (|beat_pushes_q)
                                   && meta_full_q && (|meta_size_q);

endmodule
