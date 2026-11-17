// lsu_agen — load/store address generation: a BEAT_LANES-wide adder bank that walks one warp's
// operand vectors a beat at a time onto the global or the shared-memory push face.
//
// Spec: §5.1 (address generation and its RTL note), §2.4 (SHLD/SHST routing), §5.7.
// Sim mirror: LdStUnit (sim/src/timing/ldst_unit.cpp); `pending_entry_` is the select rank and
//   `drain_slot_` the add rank's drain cycle (LSU_AGEN_DRAIN_CYCLES).
//
// Schedule (A = the accepting cycle, BEATS = LANES / BEAT_LANES):
//   A+k        beat k's slice selected into sel_*_q (k = 0..BEATS-1; beat 0 on the accept)
//   A+1+k      add rank forms beat k's record
//   A+2+k      beat k's record on the push face; the meta push shares the final beat's cycle
//   A+BEATS    drain cycle: AGEN_IDLE, so a back-to-back successor may be accepted here
//   Occupancy is BEATS+1 cycles, the accept cadence BEATS, busy_q high on A+1..A+BEATS.
//
// Ports:
//   op_*_q          in, REGISTERED forward from lsu_dispatch. op_valid_q is a one-cycle
//                   presentation on any AGEN_IDLE cycle, the predecessor's drain cycle included.
//   busy_q          out, REGISTERED status, not a stall: the producer spaces presentations by
//                   the scheduler's LDST spacing (§4.3), not by reading busy_q.
//   g_* / s_* faces out, REGISTERED forward, guaranteed-accept under the entry gate: g_ to
//                   lsu_addr_fifo, s_ to smem_front; op_is_shared_q picks which face's valids fire.
//   *_entry_free_q  in, REGISTERED occupancy from each face's FIFO, read before a walk starts.
//
// Input contracts (unguarded; the producer owns them):
//   - Every op_* field is stable from the presentation through the operation's last select.
//   - Every lane's access is naturally aligned within one 128-byte line (§5.1, §2.1); the
//     functional model faults misalignment at issue.
//   - op_stdata_q is stale but never X for a load; it passes through and the consumer ignores it.
//
// Parameters: BEAT_LANES divides LANES into BEATS >= 2; WORD_W == lsu_pkg::ADDR_W; BEAT_REC_W
// and META_W are pinned to their derivations (elaboration guards below).
//
// Invariants:
//   1. A started walk never stalls; an op whose target FIFO has no free entry waits unstarted.
//   2. The meta record pushes on the cycle of its entry's final beat push.
//   3. The add rank and the meta capture never read an op_* pin after the op's last select.
//   4. The g_ and s_ faces are never valid in the same cycle; one set of record flops feeds both.
//
// Meta record layout: the META_*_LSB localparams below, restated in lsu_addr_fifo; a change
// to one is a change to both. Beat record: lane j's address at [WORD_W*j +: WORD_W], the store
// words in the same lane order BEAT_LANES*WORD_W bits up.
module lsu_agen #(
    // Lanes per warp (spec WARP_SIZE).
    parameter int unsigned LANES      = 32,
    // Lanes whose addresses are generated per cycle — the adder count. Mirrors
    // SimConfig::num_ldst_units.
    parameter int unsigned BEAT_LANES = 8,
    // Register / address word width; the consumer slices line tag and offset out of it.
    parameter int unsigned WORD_W     = 32,
    parameter int unsigned WARP_W     = lsu_pkg::WARP_W,
    // Architectural rd width (RV32, spec §2.1); smem_pkg::DEST_W is the same constant.
    parameter int unsigned DEST_W     = 5,
    // Derived record widths: parameters because the port list needs them.
    parameter int unsigned BEAT_REC_W = 2 * BEAT_LANES * WORD_W,
    parameter int unsigned META_W     = LANES + 1 + 2 + 1 + DEST_W + WARP_W
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // ---- operation in (REGISTERED forward from lsu_dispatch) ---------------
    // One-cycle `op_valid_q`; every field held through the operation's last select.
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

    // Status out (REGISTERED). High from the cycle after a presentation through the drain
    // cycle, waiting for an entry included.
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
    // `op_is_shared_q`. Consumed by smem_front.
    output logic                    s_beat_push_q,
    output logic [BEAT_REC_W-1:0]   s_beat_data_q,
    output logic                    s_meta_push_q,
    output logic [META_W-1:0]       s_meta_data_q,
    input  logic                    s_entry_free_q
);

    localparam int unsigned BEATS     = LANES / BEAT_LANES;
    localparam int unsigned BEAT_BITS = BEAT_LANES * WORD_W;

    // Meta field positions: each LSB is the previous field's LSB plus its width.
    localparam int unsigned META_MASK_LSB   = 0;
    localparam int unsigned META_SIGNED_LSB = META_MASK_LSB + LANES;
    localparam int unsigned META_SIZE_LSB   = META_SIGNED_LSB + 1;
    localparam int unsigned META_STORE_LSB  = META_SIZE_LSB + 2;
    localparam int unsigned META_DEST_LSB   = META_STORE_LSB + 1;
    localparam int unsigned META_WARP_LSB   = META_DEST_LSB + DEST_W;
    localparam int unsigned META_TOTAL_W    = META_WARP_LSB + WARP_W;

    // Elaboration guards: an instance of a nonexistent module fails elaboration under its name.
    // BEATS >= 2 because beat 0 is selected on the accepting cycle and the rest in AGEN_WALK; a
    // one-beat walk would need a different state graph.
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
    // IDLE   nothing held; a presentation starts a walk this cycle or parks in WAIT.
    // WAIT   an operation is held until its target FIFO frees an entry; the producer holds the
    //        operands, so only the waiting state is latched here.
    // WALK   beats 1..BEATS-1. Beat 0 is selected on the accepting cycle (IDLE or WAIT); the
    //        add rank's drain cycle is covered by busy_q, not by a state.
    typedef enum logic [1:0] {
        AGEN_IDLE = 2'd0,
        AGEN_WAIT = 2'd1,
        AGEN_WALK = 2'd2
    } agen_state_e;

    agen_state_e state_q;
    agen_state_e state_d;

    // The beat being selected, one-hot. Built by shifting the first-beat constant: a sized
    // replication of BEATS-2 would underflow before the BEATS >= 2 guard could report.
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

    // ---- SELECT rank (A+k) ---------------------------------------------------
    // Timing-driven split from the add rank; removing it changes the schedule (§5.1).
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

    // The op-scoped fields the add rank needs are staged with the slice: on the drain cycle the
    // op_* pins already name a back-to-back successor (invariant 3).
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

    // ---- ADD rank (A+1+k) ----------------------------------------------------
    // BEAT_LANES 32-bit adds; the address wraps modulo 2^32 as the ISA's base+offset does.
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
    // `add_fire_q` / `add_last_q`: the select fire signals one cycle later, marking add-rank
    // cycles. `busy_q` is its own flop so the port is REGISTERED; it includes the select firing
    // now because the add rank outlives the state graph by the drain cycle.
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

            // The face comes from `sel_shared_q`, not the pin (invariant 3).
            g_beat_push_q <= add_fire_q && !sel_shared_q;
            g_meta_push_q <= add_last_q && !sel_shared_q;
            s_beat_push_q <= add_fire_q &&  sel_shared_q;
            s_meta_push_q <= add_last_q &&  sel_shared_q;
        end
    end

    // ---- the record datapath (A+2+k on the face) -----------------------------
    // One set of record flops feeds both faces (invariant 4); each consumer reads its data pins
    // only under its own face's push valid.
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
        // Captured on the operation's own last select (A+BEATS-1), before the drain cycle's
        // pins can name a successor (invariant 3); it stands a cycle before the meta push.
        if (sel_last) begin
            meta_data_q <= meta_rec;
        end
    end

    assign g_beat_data_q = beat_data_q;
    assign s_beat_data_q = beat_data_q;
    assign g_meta_data_q = meta_data_q;
    assign s_meta_data_q = meta_data_q;

endmodule
