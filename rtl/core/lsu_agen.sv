// lsu_agen — LOAD/STORE ADDRESS GENERATION (spec §5.1). The bank of 32-bit
// adders that turns one warp's operand vectors into the per-lane effective
// addresses the coalescer groups by line, walked BEAT_LANES lanes at a time and
// pushed straight into a decoupling FIFO (`lsu_addr_fifo`).
//
// Sim mirror: `LdStUnit`'s address-generation phase (sim
// src/timing/ldst_unit.cpp) — `accept()` latches the operation and
// `cycles_remaining_` counts ceil(LANES / units) cycles before the entry
// reaches the FIFO. This unit is that countdown made structural: the count IS
// the beat walk, and the entry reaches the FIFO a beat at a time instead of
// whole. Occupancy is BEATS + 1 cycles — ceil(LANES / units) select cycles
// plus the one drain cycle the select→add pipeline below costs, which the sim
// charges as `LSU_AGEN_DRAIN_CYCLES` (see THE TWO-STAGE WALK).
//
// ---------------------------------------------------------------------
// WHAT THIS UNIT OWNS, AND WHAT IT DELIBERATELY DOES NOT
//
// It owns a sequencer (which beat is next), the adder bank, and the two push
// faces. It owns NO copy of the operand vectors and NO copy of the result:
//
//   - THE OPERANDS STAY UPSTREAM. `op_base_q` / `op_stdata_q` are 1,024 bits
//     each; latching them here would be 2 K flops spent duplicating registers
//     the operand collector already holds. Instead the producer HOLDS THEM
//     STABLE while `busy_q` (an input contract, below), and each beat reads
//     the slice it needs on the cycle it needs it. What IS latched is one
//     BEAT_LANES-wide SLICE of each vector — 2 x 256 bits, not 2 x 1,024 — and
//     only for the one cycle between its select and its add.
//   - THE RESULT GOES STRAIGHT OUT. A beat is computed and registered onto the
//     push face; nothing accumulates here. The whole warp's 32 addresses never
//     exist at once anywhere in this unit.
//
// ---------------------------------------------------------------------
// THE TWO-STAGE WALK, AND WHY THE META RECORD IS LAST
//
// A walk generates BEATS beats, one per cycle, through TWO RANKS:
//
//   SELECT   beat k's lane slice is chosen out of the operand vectors by the
//            beat one-hot and registered into `sel_base_q` / `sel_data_q`.
//   ADD      the registered slice meets the BEAT_LANES adders; the sum and the
//            registered store words become the BEAT RECORD one cycle later.
//
// The rank exists because the two halves do not fit one 150 MHz cycle together:
// a 4:1 select over two 1,024-bit vectors, in series with 32-bit carry chains
// and a 512-bit record load, measured 6.22 ns of data delay against a 6.667 ns
// period (P24 round 1, `beat_oh_q -> beat_data_q` at -0.292). Split at the
// natural seam, each rank is a select OR an add, never both.
//
// The select runs ONE BEAT AHEAD of the add, so throughput is unchanged: still
// one beat per cycle, and still BEATS beat records per operation. What the rank
// costs is ONE CYCLE OF OCCUPANCY — the walk's last select is followed by a
// drain cycle in which the add rank finishes alone — so an operation occupies
// the AGU for BEATS + 1 cycles counted from its accepting cycle. `busy_q`
// covers every one of them EXCEPT the accepting cycle itself (it rises the
// following edge).
//
// THE DRAIN CYCLE IS SHARED, and that is what makes the staging below
// load-bearing. The state graph returns to AGEN_IDLE for the drain, so a
// waiting successor is ACCEPTED on it: the back-to-back accept cadence is
// BEATS, the two walks overlap by one cycle, and every `op_*` pin has moved to
// the successor while this operation's final beat and meta record are still
// being formed. The big operand vectors are safe — a beat's slice is already
// registered at its select — but every op-scoped SCALAR the add rank needs
// (the immediate, the face, the meta fields) has to be staged onto the select
// edge for the same reason. Read straight off the pins there, they name the
// SUCCESSOR: an entry tagged with the next operation's warp makes §5.2's
// entry-retire pulse decrement a warp that never issued it.
//
// Beat k's select rides cycle A+k (A = the accepting cycle) and its record is
// pushed on cycle A+2+k. The META RECORD (warp, dest, is_store, size, signed,
// active mask) is presented on the SAME CYCLE as the FINAL beat's push.
//
// That ordering is the consumer's unload invariant, and it is the reason the
// meta record travels on its own sideband rather than in beat 0: a visible meta
// head IMPLIES its entry's BEATS beat records are already queued, ahead of any
// later entry's. The coalescer may therefore pop BEATS beats unconditionally
// the moment it sees a meta head, with no per-beat valid check and no way to
// interleave two entries' beats. Put the meta first and that implication runs
// backwards — the consumer would see a header for beats that have not been
// generated yet.
//
// ---------------------------------------------------------------------
// TWO PUSH FACES, ONE DATAPATH (spec §2.4 pipeline routing, §5.7)
//
// The AGU is shared between global LD/ST and shared-memory SHLD/SHST — the same
// rs1+imm math — and the two route to different FIFOs (§2.4: the global path's
// decoupling FIFO here in §5.1, the scratchpad's own queue in §5.7). The sim
// selects the target FIFO by trace flag at the end of address generation.
//
// So this unit emits the identical push face TWICE, `g_` (global) and `s_`
// (shared), and `op_is_shared_q` selects WHICH FACE'S VALIDS FIRE. The record
// wires are SHARED between the faces — one set of data flops driving both
// ports, qualified by each face's own valid — because the two faces are never
// active in the same cycle: a single walk is in flight at a time, so the cost
// of the fork is a mux on the valid, not a second 512-bit register.
//
// The shared face is TB-terminated today; the SMEM cluster takes it at
// integration.
//
// ---------------------------------------------------------------------
// THE ENTRY GATE (why the walk defers rather than the push stalling)
//
// A walk, once started, runs to completion with no backpressure — the push
// faces are GUARANTEED-ACCEPT. That is bought by checking the target face's
// `*_entry_free_q` BEFORE the walk starts: an operation presented while the
// target FIFO has no free entry is HELD (busy_q rises, the walk is deferred)
// until a slot frees. `busy_q` covers both waiting and walking, so from the
// producer's side the two are indistinguishable.
//
// The alternative — starting the walk and stalling mid-beat — would make the
// push face a ready/stall boundary, put the operand-hold contract on a variable
// window, and hand the FIFO a partial entry to account for. The gate is one
// registered bit read once per operation.
//
// THE TWO SCHEDULE POINTS THE TIMING MODEL SHARES (`LdStUnit`)
//
//   A1  WHERE THE STALL LANDS. An operation presented while the target FIFO
//       has no free entry is held BEFORE the walk starts — never mid-beat,
//       never after a finished walk. `LdStUnit` holds the same way: its walk
//       is armed only once its admission gate passes. Unbackpressured
//       behavior is a plain BEATS-beat walk; under backpressure the operation
//       waits unstarted, and nothing is lost.
//   A2  OCCUPANCY IS BEATS + 1, NOT BEATS. ceil(LANES / units) = BEATS select
//       cycles plus the select→add pipeline's one drain cycle (see THE
//       TWO-STAGE WALK; the sim's `LSU_AGEN_DRAIN_CYCLES`), so an operation
//       occupies the AGU for BEATS + 1 cycles and `busy_q` spans BEATS of
//       them. The back-to-back accept CADENCE is BEATS — successive walks
//       share the drain cycle — so the extra cycle is pure latency, and it is
//       what bought the 150 MHz closure the one-rank form did not reach.
//
// ---------------------------------------------------------------------
// CHANNEL CONTRACTS (timing_discipline.md classification in the port list)
//
//   - op_*_q: REGISTERED forward from dispatch / operand collect —
//     `lsu_dispatch` owns that boundary (TB-driven in standalone builds), and
//     this port list is the sim's `accept(DispatchInput)` shape as wires.
//   - busy_q: REGISTERED backward-ish status. It is not a stall wire: the
//     producer does not present and get refused, it spaces its presentations
//     (the scheduler's `unit_busy_[LDST]` countdown, §5.1).
//   - g_*/s_* push faces: REGISTERED forward, GUARANTEED-ACCEPT under the entry
//     gate. No backward wire exists on them and none is needed.
//   - g_entry_free_q / s_entry_free_q: REGISTERED occupancy from each FIFO.
//
// INPUT CONTRACTS (unguarded — the producer owns them)
//   - `op_valid_q` is a ONE-CYCLE presentation, made on any cycle the state
//     graph is in AGEN_IDLE — which includes the previous operation's drain
//     cycle, so a presentation may legally land while `busy_q` is still high.
//     The producer spaces by issue rules (§5.1), not by reading `busy_q` in the
//     same cycle.
//   - EVERY `op_*` field is stable from the presentation cycle through the
//     operation's LAST SELECT cycle. This unit reads `op_base_q` /
//     `op_stdata_q` lanes 8..31 on cycles the presentation is long past, and
//     reads `op_imm_q`, the meta fields and `op_is_shared_q` on select cycles
//     too. Nothing is read on the add rank's drain cycle: a back-to-back
//     successor is ACCEPTED on that cycle, so the pins name the successor
//     there, and every op-scoped field the add rank needs is staged onto the
//     select edge instead (`sel_imm_q` / `sel_shared_q`, and the meta record's
//     own capture). The hold window is therefore the one the producer can
//     actually honor while the walks abut.
//   - Every lane's access is NATURALLY ALIGNED and lies within one 128-byte
//     line (§5.1, §2.1). Misalignment is excluded upstream — the functional
//     model faults at issue — so nothing here checks it.
//   - `op_stdata_q` is STALE (never X) for a load: it is passed through
//     untouched and the consumer ignores it.
//
// ---------------------------------------------------------------------
// THE META RECORD PACKING — THE SHARED LAYOUT
//
// This table is restated verbatim in `lsu_addr_fifo`, which unpacks it (the
// package layer is a forest and `lsu_pkg` cannot grow a type that references
// this module's parameters — rtl_coding_standard.md § Packages; when an
// SM-level package lands, both copies move there). A change to one is a change
// to both, and the field localparams below are the merge point.
//
//   bits            field         source
//   [31:0]          mask          op_mask_q      (LANES)
//   [32]            signed        op_signed_q
//   [34:33]         size          op_size_q
//   [35]            is_store      op_is_store_q
//   [40:36]         dest          op_dest_q      (DEST_W)
//   [43:41]         warp          op_warp_q      (WARP_W)
//                                                META_W = 44 at the defaults
//
// The BEAT RECORD packing is positional and needs no table: lane j of the beat
// occupies [32j +: 32] of the address half, and the store half repeats the same
// lane order one BEAT_LANES*WORD_W offset up.
module lsu_agen #(
    // Lanes per warp (spec WARP_SIZE).
    parameter int unsigned LANES      = 32,
    // Lanes whose addresses are generated per cycle — the adder count.
    // Must divide LANES; BEATS = LANES / BEAT_LANES beat records are generated
    // one per cycle, and the operation's occupancy is BEATS + 1 cycles (the
    // select→add rank's drain). Mirrors the sim's `num_ldst_units`.
    parameter int unsigned BEAT_LANES = 8,
    // Register / address word width. Guarded equal to lsu_pkg::ADDR_W: the
    // consumer slices the line tag and the within-line offset out of these
    // words.
    parameter int unsigned WORD_W     = 32,
    parameter int unsigned WARP_W     = lsu_pkg::WARP_W,
    // Architectural rd width (RV32, spec §2.1). A parameter only so the meta
    // packing below carries no magic number; smem_pkg::DEST_W is the same
    // constant in the scratchpad's home.
    parameter int unsigned DEST_W     = 5,
    // Derived record widths. They are parameters rather than body localparams
    // because the port list needs them; the elaboration guards below pin them
    // to their derivations, so an override is caught at elaboration.
    parameter int unsigned BEAT_REC_W = 2 * BEAT_LANES * WORD_W,
    parameter int unsigned META_W     = LANES + 1 + 2 + 1 + DEST_W + WARP_W
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // ---- operation in (REGISTERED forward, PROVISIONAL dispatch / operand
    // collect boundary — see the header). One-cycle `op_valid_q`; every field
    // held stable while `busy_q`.
    input  logic                    op_valid_q,
    input  logic [WARP_W-1:0]       op_warp_q,
    input  logic [DEST_W-1:0]       op_dest_q,
    input  logic                    op_is_store_q,
    input  logic                    op_is_shared_q,
    input  logic [1:0]              op_size_q,
    input  logic                    op_signed_q,
    input  logic [LANES-1:0]        op_mask_q,
    input  logic [WORD_W-1:0]       op_imm_q,
    input  logic [LANES*WORD_W-1:0] op_base_q,
    input  logic [LANES*WORD_W-1:0] op_stdata_q,

    // Status out (REGISTERED). High from the cycle after a presentation
    // through the add rank's drain cycle — waiting for an entry included, and
    // BEATS cycles long once the walk starts (the accepting cycle is the
    // occupancy's uncovered first cycle; the producer's presentation contract
    // owns it).
    output logic                    busy_q,

    // ---- global push face (REGISTERED forward, guaranteed-accept) ----------
    // `g_meta_push_q` fires on the SAME cycle as the final beat's push.
    output logic                    g_beat_push_q,
    output logic [BEAT_REC_W-1:0]   g_beat_data_q,
    output logic                    g_meta_push_q,
    output logic [META_W-1:0]       g_meta_data_q,
    // Occupancy in (REGISTERED: producer = the global addr FIFO). A whole
    // entry slot is free.
    input  logic                    g_entry_free_q,

    // ---- shared-memory push face (REGISTERED forward, guaranteed-accept) ---
    // Identical in shape and semantics to the global face; selected by
    // `op_is_shared_q`. TB-terminated until the SMEM cluster takes it.
    output logic                    s_beat_push_q,
    output logic [BEAT_REC_W-1:0]   s_beat_data_q,
    output logic                    s_meta_push_q,
    output logic [META_W-1:0]       s_meta_data_q,
    input  logic                    s_entry_free_q
);

    localparam int unsigned BEATS     = LANES / BEAT_LANES;
    localparam int unsigned BEAT_BITS = BEAT_LANES * WORD_W;

    // Meta field positions — the header's table, as arithmetic. Each field's
    // LSB is the previous field's LSB plus its width, so the layout and the
    // total cannot drift apart.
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
    //
    // BEATS >= 2 is load-bearing twice over. The sequencer SELECTS beat 0 on
    // the ACCEPTING cycle and the rest in WALK, so a one-beat walk would have no
    // WALK cycle at all and would need a different state graph. And the
    // consumer's entry accounting needs an operation's first beat push to be
    // counted before the next operation can be accepted, which holds with a
    // cycle to spare: the accept cadence is BEATS + 1 >= 3 cycles and the first
    // push lands two cycles after the accept (`lsu_addr_fifo`'s entry-gate
    // note).
    localparam int BAD_BEAT_LANES = ((BEAT_LANES == 0)
                                     || ((LANES % BEAT_LANES) != 0)
                                     || (BEATS < 2)) ? 1 : 0;
    localparam int BAD_WORD_W     = (WORD_W != lsu_pkg::ADDR_W) ? 1 : 0;
    localparam int BAD_META_W     = (META_W != META_TOTAL_W) ? 1 : 0;
    localparam int BAD_BEAT_REC_W = (BEAT_REC_W != (2 * BEAT_BITS)) ? 1 : 0;
    localparam int BAD_WARP_W     = (WARP_W < 1) ? 1 : 0;
    generate
    if (BAD_BEAT_LANES != 0) begin : g_beat_lanes_guard
        lsu_agen_beat_lanes_must_divide_lanes_into_at_least_two_beats u_static_assert ();
    end
    if (BAD_WORD_W != 0) begin : g_word_w_guard
        lsu_agen_word_width_must_be_the_transport_address_width u_static_assert ();
    end
    if (BAD_META_W != 0) begin : g_meta_w_guard
        lsu_agen_meta_width_must_equal_the_sum_of_its_fields u_static_assert ();
    end
    if (BAD_BEAT_REC_W != 0) begin : g_beat_rec_w_guard
        lsu_agen_beat_record_must_be_an_address_half_and_a_store_half u_static_assert ();
    end
    if (BAD_WARP_W != 0) begin : g_warp_w_guard
        lsu_agen_warp_width_must_be_at_least_one_bit u_static_assert ();
    end
    endgenerate

    // ---- the sequencer -------------------------------------------------------
    // IDLE   — nothing held. A presentation either starts a walk this cycle or
    //          parks in WAIT.
    // WAIT   — an operation is held, waiting for its target FIFO to free an
    //          entry. The operand vectors are the producer's; nothing is
    //          latched here but the fact that we are waiting.
    // WALK   — beats 1..BEATS-1. Beat 0 is SELECTED on the ACCEPTING cycle
    //          (IDLE or WAIT), so the state graph spans exactly BEATS select
    //          cycles; the add rank's drain cycle sits one beyond it and is
    //          covered by `busy_q` rather than by a state.
    typedef enum logic [1:0] {
        AGEN_IDLE = 2'd0,
        AGEN_WAIT = 2'd1,
        AGEN_WALK = 2'd2
    } agen_state_e;

    agen_state_e state_q;
    agen_state_e state_d;

    // The beat under generation, one-hot (the l1_data_array beat-select idiom:
    // a one-hot select needs no width-matched compare against a counter).
    // Written as shifts of the first-beat constant rather than as sized
    // replications: a replication count of BEATS-2 underflows before the
    // BEATS >= 2 guard above can report, and a guard that crashes the
    // elaborator instead of naming itself is not a guard.
    localparam logic [BEATS-1:0] BEAT_OH_FIRST  = {{(BEATS-1){1'b0}}, 1'b1};
    localparam logic [BEATS-1:0] BEAT_OH_SECOND = BEAT_OH_FIRST << 1;

    logic [BEATS-1:0] beat_oh_q;
    logic [BEATS-1:0] cur_oh;

    logic have_op;
    logic face_free;
    logic start_now;
    logic sel_fire;
    logic sel_last;

    // An operation is held whenever we are in WAIT; in IDLE the presentation
    // itself is the operation.
    assign have_op   = (state_q == AGEN_IDLE) ? op_valid_q : (state_q == AGEN_WAIT);
    assign face_free = op_is_shared_q ? s_entry_free_q : g_entry_free_q;
    assign start_now = have_op && face_free;

    // Beat 0's SELECT rides the accepting cycle; the rest ride WALK.
    assign cur_oh   = (state_q == AGEN_WALK) ? beat_oh_q : BEAT_OH_FIRST;
    assign sel_fire = start_now || (state_q == AGEN_WALK);
    assign sel_last = sel_fire && cur_oh[BEATS-1];

    always_comb begin
        state_d = state_q;
        case (state_q)
            AGEN_IDLE: begin
                if (op_valid_q) begin
                    state_d = start_now ? AGEN_WALK : AGEN_WAIT;
                end
            end
            AGEN_WAIT: begin
                if (start_now) begin
                    state_d = AGEN_WALK;
                end
            end
            AGEN_WALK: begin
                if (beat_oh_q[BEATS-1]) begin
                    state_d = AGEN_IDLE;
                end
            end
            default: begin
                state_d = AGEN_IDLE;
            end
        endcase
    end

    // ---- the SELECT rank -----------------------------------------------------
    // One BEAT_LANES-wide slice of each operand vector, chosen by the live beat
    // one-hot and REGISTERED. This is the whole of the select rank: no
    // arithmetic stands behind it, so the cone is a single 4:1 level from a flop
    // to a flop.
    logic [BEAT_BITS-1:0] base_beat;
    logic [BEAT_BITS-1:0] std_beat;

    always_comb begin
        base_beat = '0;
        std_beat  = '0;
        for (int unsigned b = 0; b < BEATS; b++) begin
            if (cur_oh[b]) begin
                base_beat = op_base_q  [b*BEAT_BITS +: BEAT_BITS];
                std_beat  = op_stdata_q[b*BEAT_BITS +: BEAT_BITS];
            end
        end
    end

    // The op-scoped fields the ADD rank needs travel WITH the slice, captured on
    // the same select edge. The add rank runs one cycle behind the select, and a
    // back-to-back operation is accepted ON that drain cycle — so the `op_*` pins
    // already name the SUCCESSOR by the time the add rank runs. Reading them
    // there tags a completing entry with the next operation's warp, immediate and
    // face; staging them here makes every add-rank consumer read the operation
    // whose beat it is actually adding, whatever the producer's spacing.
    //
    // no-reset: read only under `add_fire_q` / `add_last_q`, both of which are
    // reset below and neither of which can be set before a select has loaded
    // the group.
    logic [BEAT_BITS-1:0] sel_base_q;
    logic [BEAT_BITS-1:0] sel_data_q;
    logic [WORD_W-1:0]    sel_imm_q;
    logic                 sel_shared_q;

    always_ff @(posedge clk) begin
        if (sel_fire) begin
            sel_base_q   <= base_beat;
            sel_data_q   <= std_beat;
            sel_imm_q    <= op_imm_q;
            sel_shared_q <= op_is_shared_q;
        end
    end

    // ---- the ADD rank --------------------------------------------------------
    // BEAT_LANES parallel 32-bit adds off the REGISTERED slice. The address
    // wraps modulo 2^32 exactly as the ISA's base+offset does; no carry leaves
    // the word.
    logic [BEAT_BITS-1:0] addr_beat;

    always_comb begin
        addr_beat = '0;
        for (int unsigned l = 0; l < BEAT_LANES; l++) begin
            addr_beat[l*WORD_W +: WORD_W] = sel_base_q[l*WORD_W +: WORD_W]
                                          + sel_imm_q;
        end
    end

    logic [BEAT_REC_W-1:0] beat_rec;
    assign beat_rec = {sel_data_q, addr_beat};

    // ---- the meta record -----------------------------------------------------
    logic [META_W-1:0] meta_rec;

    always_comb begin
        meta_rec                           = '0;
        meta_rec[META_MASK_LSB  +: LANES]  = op_mask_q;
        meta_rec[META_SIGNED_LSB]          = op_signed_q;
        meta_rec[META_SIZE_LSB  +: 2]      = op_size_q;
        meta_rec[META_STORE_LSB]           = op_is_store_q;
        meta_rec[META_DEST_LSB  +: DEST_W] = op_dest_q;
        meta_rec[META_WARP_LSB  +: WARP_W] = op_warp_q;
    end

    // ---- state and the push valids -------------------------------------------
    // `add_fire_q` / `add_last_q` are the select rank's fire signals delayed one
    // cycle: they mark the cycle the ADD rank is working, so the record and the
    // push valid they produce land together one cycle after that.
    //
    // `busy_q` is its own flop rather than a decode of `state_q` so the status
    // port is REGISTERED in the port-list sense — no logic between a flop and
    // the pin (rtl_coding_standard.md § Cross-module interfaces). It is
    // `state_d` OR the select that is firing now, because the add rank outlives
    // the state graph by exactly the drain cycle and the producer's
    // operand-hold contract has to span it.
    logic add_fire_q;
    logic add_last_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q       <= AGEN_IDLE;
            beat_oh_q     <= '0;
            busy_q        <= 1'b0;
            add_fire_q    <= 1'b0;
            add_last_q    <= 1'b0;
            g_beat_push_q <= 1'b0;
            g_meta_push_q <= 1'b0;
            s_beat_push_q <= 1'b0;
            s_meta_push_q <= 1'b0;
        end else begin
            state_q <= state_d;
            busy_q  <= (state_d != AGEN_IDLE) || sel_fire;

            if (start_now) begin
                beat_oh_q <= BEAT_OH_SECOND;
            end else if (state_q == AGEN_WALK) begin
                beat_oh_q <= beat_oh_q << 1;
            end

            add_fire_q <= sel_fire;
            add_last_q <= sel_last;

            // `sel_shared_q` rather than the pin: during an add-rank cycle it
            // holds the face of the operation whose beat is being added, which
            // a back-to-back acceptance has already moved the pin off.
            g_beat_push_q <= add_fire_q && !sel_shared_q;
            g_meta_push_q <= add_last_q && !sel_shared_q;
            s_beat_push_q <= add_fire_q &&  sel_shared_q;
            s_meta_push_q <= add_last_q &&  sel_shared_q;
        end
    end

    // ---- the record datapath -------------------------------------------------
    // ONE set of record flops feeds BOTH faces (see the header): the faces are
    // never simultaneously valid, and each face's consumer reads its data pins
    // only under that face's own push valid.
    //
    // no-reset: beat_data_q is consumed only under g_beat_push_q / s_beat_push_q
    // and meta_data_q only under g_meta_push_q / s_meta_push_q — all four reset
    // above.
    logic [BEAT_REC_W-1:0] beat_data_q;
    logic [META_W-1:0]     meta_data_q;

    always_ff @(posedge clk) begin
        if (add_fire_q) begin
            beat_data_q <= beat_rec;
        end
        // Captured on the operation's OWN last select, not on the add rank's
        // drain cycle: the drain cycle is where a back-to-back successor is
        // accepted, so the `op_*` pins read there name the successor. The record
        // still stands a full cycle before `*_meta_push_q` rises.
        if (sel_last) begin
            meta_data_q <= meta_rec;
        end
    end

    assign g_beat_data_q = beat_data_q;
    assign s_beat_data_q = beat_data_q;
    assign g_meta_data_q = meta_data_q;
    assign s_meta_data_q = meta_data_q;

endmodule
