// smem_front — the shared-memory front end (spec §2.4/§5.1/§5.7): the adapter
// between `lsu_cluster`'s SHARED-MEMORY PUSH face (the AGU's second push face,
// a beat/meta record pair) and `smem_unit`'s SIMT queue push face (one whole
// `smem_pkg::smem_fifo_entry_t`). It is the piece `copy_mem_smem_cluster`'s
// header names as "the absent shared-memory front end": the two shapes differ,
// so §2.4's routing of SHLD/SHST off the shared AGU into the scratchpad's own
// queue needs a named node rather than a wire.
//
// Sim mirror: `LdStUnit`'s shared-path push (`sim/src/timing/ldst_unit.cpp` —
// the `target_is_shared` selection, which pushes the completed
// `AddrGenFIFOEntry` into `TimingModel`'s `shared_mem_fifo_`). The sim's
// boundary is ENTRY-GRANULAR: it pushes one whole entry on one cycle, with no
// beat structure at all. That is what this module reproduces, and it is why
// the beat accumulation below costs no latency — the entry lands on the cycle
// the AGU's meta record is visible, which is the same observable cycle.
//
// -----------------------------------------------------------------------
// WHY THE META CYCLE IS THE PUSH CYCLE
//
// `lsu_agen`'s ordering invariant is that the META RECORD is presented on the
// SAME CYCLE as the entry's FINAL beat push, precisely so that "a visible meta
// head IMPLIES its beats are already queued" (its header; the same claim is
// the RTL note in spec §5.1). Put the other way round: on the meta cycle,
// every one of the entry's beats either has already been captured here or is
// standing on `s_beat_data_q` right now. So the whole entry is available
// combinationally on that cycle, and pushing it then adds nothing to the sim's
// schedule.
//
// The accumulation is a shift chain of `BEATS-1` `pipe_delay` stages clocked
// by `s_beat_push_q` (rtl/common's delay line — the reuse rule; a private
// shift register here would be a review-blocking duplicate). Tap `i` holds the
// record pushed `i+1` beat-pushes ago, so on the meta cycle the entry's lane
// group `b` comes from tap `BEATS-2-b` for `b < BEATS-1`, and group `BEATS-1`
// comes from the LIVE `s_beat_data_q`. The chain advances only on
// `s_beat_push_q`, so intervening GLOBAL-path beats — which fire the AGU's
// other face — never disturb it.
//
// NO WRITEBACK-STALL ROLE. This shim never touches the dispatch face: its
// input is `lsu_cluster`'s push face, which the `lsu_dispatch` shim has
// already deduplicated against §4.7's freeze, and `lsu_cluster` itself has no
// freeze port. `smem_unit` is structurally exempt from the stall (§4.7's
// exemption bullet). So there is no `wb_stall_q` pin here and no dedup
// obligation: one meta push is one entry, by the AGU's own construction.
//
// -----------------------------------------------------------------------
// THE BEAT AND META RECORD LAYOUTS
//
// The BEAT record is positional (`lsu_agen`): lane j of the beat occupies
// [32j +: 32] of the ADDRESS half, and the STORE half repeats the same lane
// order one BEAT_LANES*WORD_W offset up.
//
// The META record's packing is restated here from `lsu_agen` (also restated in
// `lsu_addr_fifo`) because the package layer is a forest and `lsu_pkg` cannot
// grow a type that references those modules' parameters
// (rtl_coding_standard.md § Packages). A change to one is a change to all
// three; the field localparams below are this copy's merge point.
//
//   bits            field         entry field it feeds
//   [31:0]          mask          active_mask
//   [32]            signed        -- dropped (see below)
//   [34:33]         size          -- dropped
//   [35]            is_store      is_load = !is_store
//   [40:36]         dest          dest
//   [43:41]         warp          warp
//
// SIZE AND SIGNEDNESS ARE DROPPED, and `smem_fifo_entry_t` has no field for
// them: §2.4 defines SHLD/SHST as WORD-ONLY, with no narrow or sign-extending
// scratchpad access, so the AGU's meta carries the two fields for the global
// path's benefit and the scratchpad has nothing to do with them. §5.7's
// low-two-bits masking is a USE-time rule inside `smem_unit`, not a
// representation choice here.
//
// -----------------------------------------------------------------------
// THE ENTRY GATE (`s_entry_free_q`)
//
// `lsu_agen` reads this pin ONCE per operation, BEFORE starting a walk, which
// is what makes its push face guaranteed-accept. The accounting it needs is
// the one `lsu_addr_fifo` implements on the global side, and it is NOT
// `!fifo_full_q`: an entry must be counted from its FIRST BEAT PUSH, because
// the AGU accepts its next operation on the same cycle its previous meta lands
// and `smem_unit`'s occupancy only grows at the meta. Counting on the meta
// alone would leave an in-flight entry invisible for a whole walk and admit
// one entry too many — an illegal push into a full queue.
//
// So the effective occupancy is `smem_unit`'s committed size, plus the entry
// this cycle's meta is pushing, plus the entry currently being assembled; the
// pin is REGISTERED from that next-cycle value so it is exact on the cycle the
// producer reads it. A concurrent POP is not visible here, so the gate is
// CONSERVATIVE by at most one cycle in the queue-full corner: the AGU parks in
// WAIT and re-reads. That can only defer a walk, never lose one, and it sits
// inside the AGU's already-registered A1 divergence (the sim stalls AFTER the
// walk, this path before it).
module smem_front #(
    // Lanes per warp (spec WARP_SIZE) and the machine word.
    parameter int unsigned LANES      = smem_pkg::LANES,
    parameter int unsigned WORD_W     = smem_pkg::WORD_W,
    // §5.1's address-generation cadence: lanes per AGU beat record.
    parameter int unsigned BEAT_LANES = 8,
    // Warp tag and architectural rd widths (§3, §2.1).
    parameter int unsigned WARP_W     = smem_pkg::WARP_W,
    parameter int unsigned DEST_W     = smem_pkg::DEST_W,
    // §5.7's `shared_mem_fifo_depth` — must equal the depth `smem_unit` was
    // built with, since the gate below counts against it.
    parameter int unsigned FIFO_DEPTH = smem_pkg::FIFO_DEPTH,
    // Derived record widths, as `lsu_cluster` declares them (the port list
    // needs them; the guards below pin them to their derivations).
    parameter int unsigned BEAT_REC_W = 2 * BEAT_LANES * WORD_W,
    parameter int unsigned META_W     = LANES + 1 + 2 + 1 + DEST_W + WARP_W
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // ---- AGU shared push face in (`lsu_cluster`'s `s_*`, pin for pin) -----
    // REGISTERED forward, GUARANTEED-ACCEPT; `s_meta_push_q` shares its cycle
    // with the entry's FINAL `s_beat_push_q` (header).
    input  logic                            s_beat_push_q,
    input  logic [BEAT_REC_W-1:0]           s_beat_data_q,
    input  logic                            s_meta_push_q,
    input  logic [META_W-1:0]               s_meta_data_q,
    // REGISTERED occupancy out, the shared face's half of the AGU's entry
    // gate (header).
    output logic                            s_entry_free_q,

    // ---- scratchpad queue push face out (`smem_unit`'s, pin for pin) ------
    // REGISTERED forward. `fifo_push` while `fifo_full_q` is ILLEGAL; the
    // entry gate above plus §4.3's issue-side occupancy gate are what make it
    // structurally impossible.
    output logic                            fifo_push,
    output smem_pkg::smem_fifo_entry_t      fifo_entry,
    // REGISTERED occupancy in: `smem_unit`'s committed queue size.
    input  logic [$clog2(FIFO_DEPTH+1)-1:0] fifo_size_q
);

    // Geometry aliases (no import — the frontend-intersection subset).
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

    // =========================================================================
    // The beat shift chain (rtl/common's delay line — the reuse rule)
    // =========================================================================
    // Tap i occupies [i*BEAT_REC_W +: BEAT_REC_W] and holds the record pushed
    // i+1 beat-pushes ago. No reset by construction (`pipe_delay`'s contract):
    // the taps are datapath, consumed only on a meta cycle, which the AGU
    // produces only after pushing all BEATS beats of that entry.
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

    // Packed in `smem_fifo_entry_t`'s field declaration order (MSB first), the
    // `warp_scheduler` convention: packing rather than per-field assignment
    // keeps the assembly one concatenation with no member writes.
    logic [smem_pkg::FIFO_ENTRY_W-1:0] entry_d;
    assign entry_d = {s_meta_data_q[META_WARP_LSB +: WARP_W],
                      s_meta_data_q[META_DEST_LSB +: DEST_W],
                      !s_meta_data_q[META_STORE_LSB],
                      s_meta_data_q[META_MASK_LSB +: LANES],
                      entry_addr,
                      entry_data};

    assign fifo_entry = entry_d;
    assign fifo_push  = s_meta_push_q;

    // =========================================================================
    // The entry gate (header)
    // =========================================================================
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

    // The meta's size and signedness fields have no scratchpad meaning
    // (header): §2.4's scratchpad pair is word-only.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_meta;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_meta = ^{s_meta_data_q[META_SIGNED_LSB],
                           s_meta_data_q[META_SIZE_LSB +: 2]};

endmodule
