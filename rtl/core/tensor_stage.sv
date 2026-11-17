// tensor_stage: the tensor orchestrator's operand staging buffer and SMEM streamer, which admits
// ops in arrival order, fills tile-pair slots, runs TMEMLD bursts, holds the scratchpad read-port
// grant and serves the array's weight and activation read-out ports.
//
// Spec: §2.2 (intra-tile row swizzle), §2.2.1 (TMEMLD), §4.6.1 (operand staging buffer, fill
// order, decide/act split, read-out depth, move timing), §4.7 (freeze), §5.7 (ownership).
//
// Sim mirror: TensorUnit (sim/src/timing/tensor_unit.cpp), decide/act split included.
//   fill_startable  <- compute_stage_fill_startable()   fill_addr    <- fill_read_at()
//   slot_busy_q     <- compute_stage_slots_in_use()     slot_ready_q <- FillEntry::ready_cycle
//   needs_smem      <- compute_needs_smem_request()     seq_take     <- a push onto filled_
//   FILL_READS      <- compute_stage_fetch_cycles()     xbar_chunk   <- tensor_tile_row_addr()
//
// Ports:
//   seq_* in            REGISTERED fwd: tensor_cmd_fe's arrival head. seq_take: COMBINATIONAL
//                       backward pop, asserted on the cycle an op is admitted.
//   str_* out           the oldest admitted, unstarted op, show-ahead from flops (admit-queue head
//                       or same-cycle head bypass). str_take, start_gap: COMBINATIONAL backward in
//                       from tensor_seq.
//   {w,a}_rd_* in       COMBINATIONAL index, captured on arrival; {w,a}_rd_data_q REGISTERED out,
//                       TENSOR_RD_LEAD cycles after the index.
//   smem_rd_en/_addr    COMBINATIONAL out of registered fill/burst state, and of str_take for a
//                       TMEMLD's beat 0; smem_rd_data_q REGISTERED in, one cycle after its address.
//   smem_req/_owned_q/_port_busy_q/_acquire   the §5.7 ownership handshake,
//                       timing_discipline.md row 21(a).
//   burst_hold_q, burst_data_valid_q   REGISTERED: a TMEMLD row's held beats and its chain point.
//   stall               REGISTERED backward freeze level (§4.7), TS_STALL_REPL equal replicas.
//
// Parameters: SLOTS >= 2. DIM = 16 only: the fill crossbar's split of the §2.2 key assumes a
// 4-bit row index and a 3-bit key. ADMIT_DEPTH >= FILL_READS + 2, or a fill can start later than
// the model's. TS_STALL_REPL = 2*SLOTS + 1, fixed by the replica map (guarded).
//
// Invariants:
//   1. Every fill is FILL_READS aligned bank-row reads, weight tile then activation tile, on the
//      cycles after its decide cycle (spec §4.6.1).
//   2. A fill read and a TMEMLD burst read never share a cycle; smem_rd_en has no arbiter.
//   3. No operand row is muxed while it is only on smem_rd_data_q; the read-out has no bypass.
//   4. The buffer holds tile rows in logical order; the §2.2 key is used only on the fill write.
//   5. smem_rd_en is asserted only under the committed grant smem_owned_q.
//   6. A frozen cycle asserts no seq_take, smem_rd_en or smem_acquire and changes no register.
//   7. A slot is held from its fill's decide cycle until its operand stream ends at S + DIM.
//
// Design note: resources/rtl_units/tensor_stage.md
//
// Package references are fully qualified in the port list and aliased via localparam in the body
// (rtl_coding_standard.md § Imports).
module tensor_stage #(
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2.
    parameter int unsigned SLOTS       = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Systolic array dimension: spec §4.6.1's tensor_array_dim.
    parameter int unsigned DIM         = tensor_pkg::TENSOR_ARRAY_DIM,
    // Scratchpad banks: spec §5.7's shared_mem_banks.
    parameter int unsigned BANKS       = tensor_pkg::SMEM_BANKS,
    // Admitted-but-not-started capacity. Must be >= FILL_READS + 2.
    parameter int unsigned ADMIT_DEPTH = 12,
    // Freeze replicas on `stall` (§4.7): fixed at 2*SLOTS + 1 by the map in the body (guarded); a
    // parameter only so the composition can name the same width.
    parameter int unsigned TS_STALL_REPL = 2 * SLOTS + 1
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Command view in (REGISTERED forward, show-ahead: tensor_cmd_fe's
    // arrival head — the oldest op not yet taken).
    input  logic                                    seq_valid_q,
    input  tensor_pkg::tensor_cmd_t                 seq_cmd_q,
    input  logic                                    inflight_full_q,

    // Admitted-op view out (show-ahead from flops: the admit-queue head, or an op admitted into
    // an empty queue this cycle). str_ready is the start gate; str_ready_next3 is the same gate
    // TENSOR_RD_LEAD cycles early, which the sequencer's start decision leads on.
    output logic                                    str_valid,
    // The admit queue's head-valid flop alone, without the head bypass; tensor_seq's start_gap
    // reads it so the SMEM request stays a function of committed state.
    output logic                                    str_queued,
    output tensor_pkg::tensor_cmd_t                 str_cmd,
    output logic [$clog2(SLOTS)-1:0]                str_w_slot,
    output logic [$clog2(SLOTS)-1:0]                str_a_slot,
    output logic                                    str_uses_slot,
    output logic                                    str_ready,
    output logic                                    str_ready_next3,

    // Array-facing read-out index in (COMBINATIONAL: captured into the INDEX CAPTURE registers at
    // the end of this cycle and read by nothing else).
    input  logic                                    w_rd_en,
    input  logic [$clog2(SLOTS)-1:0]                w_rd_slot,
    input  logic [$clog2(DIM)-1:0]                  w_rd_row,
    input  logic                                    a_rd_en,
    input  logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    input  logic [$clog2(DIM)-1:0]                  a_rd_row,

    // Array-facing read-out data out (REGISTERED forward, TENSOR_RD_LEAD-cycle
    // read latency): the 128-bit LOGICAL tile row, §2.2 row swizzle undone.
    output logic                                    w_rd_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_rd_data_q,
    output logic                                    a_rd_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_rd_data_q,

    // Scratchpad read port out (COMBINATIONAL out of registered fill/burst state, plus str_take
    // on a TMEMLD's take cycle — the RAM address-port shape; the banks register them). One
    // aligned bank row per cycle, in the pinned fill order, or the consecutive
    // bank rows of a TMEMLD's full-bandwidth burst.
    output logic                                    smem_rd_en,
    output logic [tensor_pkg::SMEM_ADDR_W-1:0]      smem_rd_addr,

    // Scratchpad read data in (REGISTERED forward: the addressed bank row, one
    // cycle after its address). burst_data_valid_q qualifies it as a TMEMLD
    // burst's LAST row for the cluster to route to TMEM; a fill row is consumed
    // here.
    input  logic [BANKS*32-1:0]                     smem_rd_data_q,
    output logic                                    burst_data_valid_q,

    // TMEMLD assembly register out (REGISTERED forward): every burst beat but the last, beat k at
    // [k*BANKS*32 +: BANKS*32], valid on the burst_data_valid_q cycle, where the cluster's
    // overwrite mux composes it with the live last beat. For a single-read burst nothing is held
    // and the port is one unused bank row, since a zero-width port is not expressible.
    output logic [((tensor_pkg::TMEM_FULL_ROW_BITS > BANKS*32)
                   ? (tensor_pkg::TMEM_FULL_ROW_BITS - BANKS*32)
                   : (BANKS*32)) - 1:0]            burst_hold_q,

    // Scratchpad ownership handshake (spec §5.7, timing_discipline.md row
    // 21(a)). smem_req is the request level; smem_owned_q is the REGISTERED
    // grant; smem_port_busy_q is the committed read-port-busy status read back
    // before acquiring.
    output logic                                    smem_req,
    output logic                                    smem_owned_q,
    input  logic                                    smem_port_busy_q,

    // Backward control out (COMBINATIONAL: producer = this unit, consumer =
    // tensor_cmd_fe's arrival queue). Asserted on the cycle an op is admitted.
    output logic                                    seq_take,

    // Backward control out (COMBINATIONAL: producer = this unit, consumer = smem_unit's SHLD pop
    // gate). Asserted on the cycle the grant is staged, resolving a same-cycle acquisition tie in
    // the streamer's favor.
    output logic                                    smem_acquire,

    // Backward control in (COMBINATIONAL: producer = tensor_seq). Illegal while !str_valid. A
    // TMEMLD take also needs the committed grant, because the burst's first read rides the take
    // cycle (spec §5.7; a_tmemld_take_owns_port in rtl/formal/tensor_stage_sva.sv).
    input  logic                                    str_take,

    // Backward control in (COMBINATIONAL: producer = tensor_seq). High while a taken op has not
    // passed its start cycle (per class: rtl/core/tensor_seq.sv start_gap); while high, the
    // TMEMLD clause of the SMEM request (needs_smem) is off.
    input  logic                                    start_gap,

    // Backward control in (REGISTERED backward: the writeback arbiter's registered stall, high on
    // the frozen cycle). TS_STALL_REPL equal replicas; the map is TS_STALL_* below.
    input  logic [TS_STALL_REPL-1:0]                stall
);

    localparam int CMD_W       = tensor_pkg::TENSOR_CMD_W;
    localparam int ADDR_W      = tensor_pkg::SMEM_ADDR_W;
    localparam int ACT_W       = tensor_pkg::TENSOR_ACT_W;

    localparam int SLOTS_I     = SLOTS;
    localparam int DIM_I       = DIM;
    localparam int SLOT_W      = $clog2(SLOTS);
    localparam int ROW_W       = $clog2(DIM);
    localparam int CHUNK_W     = DIM * ACT_W;             // 128: one tile row
    localparam int FILL_W      = BANKS * 32;              // 512: one bank row
    localparam int ROW_BYTES   = BANKS * 4;               // 64
    localparam int ROW_SH      = $clog2(ROW_BYTES);       // 6
    localparam int ROWSEL_W    = ADDR_W - ROW_SH;         // 9
    localparam int CH_PER_FILL = ROW_BYTES / DIM;         // 4 tile rows/fetch
    localparam int SUB_W       = $clog2(CH_PER_FILL);     // 2
    localparam int FETCH_PER_TILE = (DIM * DIM) / ROW_BYTES;  // 4
    // Every fill fetches both tiles, so its length is a compile-time constant.
    localparam int FILL_READS  = 2 * FETCH_PER_TILE;      // 8
    localparam int HALF_W      = $clog2(FETCH_PER_TILE);  // 2
    localparam int IDX_W       = HALF_W + 1;              // 3: fill read index
    localparam int SWZ_W       = 3;                       // §2.2 key width
    localparam int SWZ_SH      = 8;                       // T = (base >> 8) & 7
    // The §2.2 key's GROUP REMAP slice: the key bits above the within-row XOR,
    // which relabel the logical group a landing bank row carries (empty, hence
    // no remap, at a geometry whose bank row spans the whole swizzle group).
    localparam int GRP_W       = SWZ_W - SUB_W;           // 1
    localparam int CNT_W       = $clog2(SLOTS + 1);
    localparam int STRM_W      = $clog2(DIM);
    localparam int ENTRY_W     = CMD_W + SLOT_W + 1;

    // TMEMLD burst geometry (spec §2.2.1): BURST_BEATS bank rows per TMEM row, of which HOLD_BEATS
    // wait in the assembly register. Derived from this instance's BANKS; it equals
    // tensor_pkg::TENSOR_TMEMLD_BURST at the package default. BCNT_W is one bit at
    // BURST_BEATS == 1.
    localparam int BURST_BEATS = tensor_pkg::TMEM_FULL_ROW_BITS / FILL_W;  // 2
    localparam int BCNT_W      = (BURST_BEATS > 1) ? $clog2(BURST_BEATS) : 1;
    localparam int HOLD_BEATS  = BURST_BEATS - 1;         // 1

    // Sized constants are formed through an int localparam and a part-select so no width is
    // truncated implicitly.
    localparam int SLOT_LAST_I  = SLOTS - 1;
    localparam int IDX_LAST_I   = FILL_READS - 1;
    localparam int STRM_LAST_I  = DIM - 1;
    localparam int BCNT_LAST_I  = BURST_BEATS - 1;

    // The lookahead index: from fill read LEAD_IDX on, the slot is resident within RD_LEAD cycles.
    // Clamped at 0 so the lookahead never asserts on the decide cycle (spec §4.6.1).
    localparam int RD_LEAD      = tensor_pkg::TENSOR_RD_LEAD;
    localparam int LEAD_IDX_I   = (FILL_READS > RD_LEAD)
                                ? (FILL_READS - RD_LEAD) : 0;

    localparam logic [SLOT_W-1:0] SLOT_ONE  = {{(SLOT_W-1){1'b0}}, 1'b1};
    localparam logic [SLOT_W-1:0] SLOT_LAST = SLOT_LAST_I[SLOT_W-1:0];
    localparam logic [CNT_W-1:0]  CNT_ONE   = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0]  CNT_SLOTS = SLOTS[CNT_W-1:0];
    localparam logic [IDX_W-1:0]  IDX_ONE   = {{(IDX_W-1){1'b0}}, 1'b1};
    localparam logic [IDX_W-1:0]  IDX_LAST  = IDX_LAST_I[IDX_W-1:0];
    localparam logic [IDX_W-1:0]  LEAD_IDX  = LEAD_IDX_I[IDX_W-1:0];
    localparam logic [STRM_W-1:0] STRM_ONE  = {{(STRM_W-1){1'b0}}, 1'b1};
    localparam logic [STRM_W-1:0] STRM_LAST = STRM_LAST_I[STRM_W-1:0];
    localparam logic [BCNT_W-1:0] BCNT_ONE  = {{(BCNT_W-1){1'b0}}, 1'b1};
    localparam logic [BCNT_W-1:0] BCNT_LAST = BCNT_LAST_I[BCNT_W-1:0];

    // ---- §4.7 freeze replica map -------------------------------------------
    // Absolute within `stall`: the weight stores take the low SLOTS bits, the activation stores
    // the next SLOTS, and the control state and every outgoing pulse the top bit.
    localparam int unsigned TS_STALL_WBUF = 0;
    localparam int unsigned TS_STALL_ABUF = SLOTS;
    localparam int unsigned TS_STALL_CTRL = 2 * SLOTS;

    // Elaboration guard: the map is absolute, so the width is fixed.
    localparam int BAD_TS_STALL_REPL =
        (TS_STALL_REPL != 2 * SLOTS + 1) ? 1 : 0;
    generate
    if (BAD_TS_STALL_REPL != 0) begin : g_ts_stall_repl_guard
        tensor_stage_stall_replica_count_is_fixed_by_the_map u_static_assert ();
    end
    endgenerate

    // The control state's enable, and one enable per tile store.
    logic tick_en;
    assign tick_en = !stall[TS_STALL_CTRL];

    logic [SLOTS-1:0] tick_en_w;
    logic [SLOTS-1:0] tick_en_a;
    assign tick_en_w = ~stall[TS_STALL_WBUF +: SLOTS];
    assign tick_en_a = ~stall[TS_STALL_ABUF +: SLOTS];

    // ---- storage -----------------------------------------------------------
    // Fabric registers indexed by LOGICAL tile row: the fill write crossbar undoes §2.2.
    logic [CHUNK_W-1:0] wbuf_q [SLOTS][DIM];
    logic [CHUNK_W-1:0] abuf_q [SLOTS][DIM];

    // The incoming bank row, split into the CH_PER_FILL tile rows it carries.
    // Byte i of a bank row is smem_rd_data_q[8*i +: 8], and byte j of tile row
    // c is byte c*DIM + j of the row — the same little-endian byte order the
    // array's w_row_data_q / a_row_data_q use.
    logic [CHUNK_W-1:0] fill_chunk [CH_PER_FILL];
    genvar gf;
    generate
    for (gf = 0; gf < CH_PER_FILL; gf++) begin : g_fill_chunk
        assign fill_chunk[gf] = smem_rd_data_q[gf*CHUNK_W +: CHUNK_W];
    end
    endgenerate

    // ---- slot state --------------------------------------------------------
    logic [SLOTS-1:0]  slot_busy_q;       // held: fill decide .. stream end
    logic [SLOTS-1:0]  slot_ready_q;      // operands resident (the start gate)
    logic [SLOTS-1:0]  slot_streaming_q;
    logic [STRM_W-1:0] stream_cnt_q [SLOTS];
    // One round-robin pointer for the whole tile PAIR: the weight store and the
    // activation store of a slot are always filled together.
    logic [SLOT_W-1:0] w_alloc_q;

    logic [CNT_W-1:0] slots_in_use;
    always_comb begin
        slots_in_use = '0;
        for (int unsigned i = 0; i < SLOTS_I; i++) begin
            if (slot_busy_q[i]) begin
                slots_in_use = slots_in_use + CNT_ONE;
            end
        end
    end

    logic is_tmma;
    logic is_tmemld;
    assign is_tmma   = (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMMA);
    assign is_tmemld = (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMEMLD);

    // ---- admit queue -------------------------------------------------------
    logic               aq_head_valid_q;
    logic [ENTRY_W-1:0] aq_head_data_q;
    logic               aq_full_q;

    tensor_pkg::tensor_cmd_t aq_cmd;
    logic [SLOT_W-1:0]       aq_slot;
    logic                    aq_uses_slot;
    assign aq_cmd       = aq_head_data_q[CMD_W-1:0];
    assign aq_slot      = aq_head_data_q[CMD_W +: SLOT_W];
    assign aq_uses_slot = aq_head_data_q[CMD_W+SLOT_W];

    // ---- fill state --------------------------------------------------------
    logic              fill_go_q;       // decided last cycle: the first read
    logic              fill_active_q;   // fill cycles after the first read
    logic [IDX_W-1:0]  fill_cnt_q;
    logic [SLOT_W-1:0] fill_slot_q;
    logic [ADDR_W-1:0] fill_a_base_q;
    logic [ADDR_W-1:0] fill_b_base_q;
    logic              tmemld_pending_q;

    // The fill engine's position, driven in the address generator section
    // below: whether it presents a read this cycle, and whether that read is
    // the fill's last. Declared here because the startability test reads them.
    logic fill_run;
    logic fill_last;

    // No already-decided read is owed next cycle: the engine is idle or on its last read.
    // Deciding here keeps back-to-back fills at one-cycle read spacing (spec §4.6.1).
    logic fill_free;
    assign fill_free = !fill_run || fill_last;

    // Startability, mirroring compute_stage_fill_startable(). The two capacity terms (aq_full_q,
    // inflight_full_q) have no model counterpart and never fire in a correctly sized cluster.
    logic fill_startable;
    assign fill_startable = seq_valid_q
                         && fill_free
                         && !tmemld_pending_q
                         && !aq_full_q
                         && !inflight_full_q
                         && (!is_tmma || (slots_in_use < CNT_SLOTS));

    // A TMMA's fill additionally needs the read-port grant COMMITTED; TMEMLD
    // and TMEMZ are admitted without it (TMEMLD acquires it for its burst
    // later, TMEMZ never touches the scratchpad).
    logic admit_ok;
    logic admit_fire;
    assign admit_ok   = fill_startable && (!is_tmma || smem_owned_q);
    assign admit_fire = admit_ok && tick_en;
    assign seq_take   = admit_fire;

    logic str_take_fire;
    assign str_take_fire = str_take && tick_en;

    // Head bypass: an op admitted into an empty queue is presented this cycle.
    logic admit_bypass;
    logic aq_push;
    logic aq_pop;
    assign admit_bypass = admit_fire && !aq_head_valid_q;
    assign aq_push      = admit_fire && !(admit_bypass && str_take_fire);
    assign aq_pop       = str_take_fire && aq_head_valid_q;

    assign str_valid     = aq_head_valid_q || admit_bypass;
    assign str_queued    = aq_head_valid_q;
    assign str_cmd       = aq_head_valid_q ? aq_cmd       : seq_cmd_q;
    assign str_w_slot    = aq_head_valid_q ? aq_slot      : w_alloc_q;
    // The pair slot addresses both stores; the port stays distinct because the
    // two read ports are independently addressed by the sequencer.
    assign str_a_slot    = str_w_slot;
    assign str_uses_slot = aq_head_valid_q ? aq_uses_slot : is_tmma;
    assign str_ready     = !str_uses_slot || slot_ready_q[str_w_slot];

    logic [ENTRY_W-1:0] aq_push_data;
    assign aq_push_data = {is_tmma, w_alloc_q, seq_cmd_q};

    // The queue's own occupancy outputs are unused: admission is gated on
    // full_q, and nothing downstream counts admitted ops.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [$clog2(ADMIT_DEPTH+1)-1:0] aq_size_q;
    logic [$clog2(ADMIT_DEPTH+1):0]   aq_pushes_q;
    /* verilator lint_on UNUSEDSIGNAL */

    fifo_reg #(
        .WIDTH(ENTRY_W),
        .DEPTH(ADMIT_DEPTH)
    ) u_admit (
        .clk         (clk),
        .rst_n       (rst_n),
        .push        (aq_push),
        .push_data   (aq_push_data),
        .head_valid_q(aq_head_valid_q),
        .head_data_q (aq_head_data_q),
        .full_q      (aq_full_q),
        .size_q      (aq_size_q),
        .pushes_q    (aq_pushes_q),
        .pop         (aq_pop),
        .stall       (stall[TS_STALL_CTRL])
    );

    // ---- fill address generator -------------------------------------------
    // Driven only from fill registers: the first read (fill_go_q, index 0, the weight tile's low
    // bank row) reads nothing from the arrival head or the admission cone.
    logic fill_decide;
    assign fill_decide = admit_fire && is_tmma;
    assign fill_run    = fill_go_q || fill_active_q;

    logic [IDX_W-1:0]  fill_idx;
    assign fill_idx      = fill_go_q ? '0 : fill_cnt_q;
    assign fill_last     = fill_run && (fill_idx == IDX_LAST);

    // Phase and half fall straight out of the read index: FETCH_PER_TILE is a
    // power of two, so index bit HALF_W selects the phase (0 = B, 1 = A) and
    // the low bits are the bank row within the tile.
    logic              fill_is_a;
    logic [HALF_W-1:0] fill_half;
    assign fill_is_a = fill_idx[IDX_W-1];
    assign fill_half = fill_idx[HALF_W-1:0];

    // The first covering bank row of the tile, then one row per elapsed cycle. The operand rule
    // makes every base a multiple of ROW_BYTES; the mask drops the within-row offset.
    // UNUSEDSIGNAL waiver: the low ROW_SH bits of fill_tile_base are that offset.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [ADDR_W-1:0]   fill_tile_base;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [ROWSEL_W-1:0] fill_row_sel;
    logic [ADDR_W-1:0]   fill_addr;
    assign fill_tile_base = fill_is_a ? fill_a_base_q : fill_b_base_q;
    assign fill_row_sel   = fill_tile_base[ADDR_W-1:ROW_SH]
                          + {{(ROWSEL_W-HALF_W){1'b0}}, fill_half};
    assign fill_addr      = {fill_row_sel, {ROW_SH{1'b0}}};

    // ---- TMEMLD burst ------------------------------------------------------
    // BURST_BEATS aligned bank-row reads on consecutive cycles from the take: beat 0 reads the
    // admitted head's own base (valid only on the take cycle), later beats walk off
    // burst_row_base_q. Bursts never overlap: moves are strictly ordered (spec §4.6.1).
    logic burst_fire;
    assign burst_fire = str_take_fire && str_valid &&
                        (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD);

    logic                burst_run_q;   // beats 1..BURST_BEATS-1
    logic [BCNT_W-1:0]   burst_idx_q;   // which beat burst_run_q presents
    logic [ROWSEL_W-1:0] burst_row_base_q;

    logic [BCNT_W-1:0] burst_beat;
    assign burst_beat = burst_run_q ? burst_idx_q : '0;

    logic burst_read;
    logic burst_last_read;
    assign burst_read      = burst_fire || burst_run_q;
    assign burst_last_read = burst_run_q ? (burst_idx_q == BCNT_LAST)
                                         : (burst_fire && (BURST_BEATS == 1));

    logic [ROWSEL_W-1:0] burst_row_sel;
    logic [ADDR_W-1:0]   burst_addr;
    assign burst_row_sel = burst_row_base_q
                         + {{(ROWSEL_W-BCNT_W){1'b0}}, burst_idx_q};
    assign burst_addr    = {burst_row_sel, {ROW_SH{1'b0}}};

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            burst_run_q <= 1'b0;
            burst_idx_q <= '0;
        end else if (tick_en) begin
            if (burst_fire) begin
                burst_run_q <= (BURST_BEATS > 1);
                burst_idx_q <= BCNT_ONE;
            end else if (burst_run_q) begin
                burst_idx_q <= burst_idx_q + BCNT_ONE;
                if (burst_idx_q == BCNT_LAST) begin
                    burst_run_q <= 1'b0;
                end
            end
        end
    end

    // no-reset: the row base is only consumed while burst_run_q (reset) is set,
    // and the take that sets it loads it in the same cycle.
    always_ff @(posedge clk) begin
        if (tick_en && burst_fire) begin
            burst_row_base_q <= str_cmd.a_base[ADDR_W-1:ROW_SH];
        end
    end

    // A fill and a burst never share a cycle (invariant 2), so this is a mux, not an arbiter.
    assign smem_rd_en   = tick_en && (fill_run || burst_read);
    assign smem_rd_addr = fill_run     ? fill_addr
                        : burst_run_q  ? burst_addr
                                       : str_cmd.a_base;

    // ---- TMEMLD assembly register ------------------------------------------
    // Each non-final beat is captured the cycle after its read. The last beat is not: the
    // cluster's overwrite mux takes it live off the bus on the burst_data_valid_q cycle, which
    // keeps the move's write at S+B+1 (spec §4.6.1). Each held beat has its own write enable, so
    // no indexed write names a slot the register lacks when HOLD_BEATS is not a power of two.
    genvar gb;
    generate
    if (HOLD_BEATS > 0) begin : g_burst_hold
        logic              burst_hold_en_q;   // a non-final beat is on the bus
        logic [BCNT_W-1:0] burst_hold_idx_q;  // which beat that is

        logic burst_read_early;
        assign burst_read_early = burst_read && !burst_last_read;

        always_ff @(posedge clk) begin
            if (!rst_n) begin
                burst_hold_en_q <= 1'b0;
            end else if (tick_en) begin
                burst_hold_en_q <= burst_read_early;
            end
        end

        // no-reset: the beat index is only consumed while burst_hold_en_q
        // (reset) is set, and the read that raises it loads the index in the
        // same cycle.
        always_ff @(posedge clk) begin
            if (tick_en && burst_read_early) begin
                burst_hold_idx_q <= burst_beat;
            end
        end

        // no-reset: a held beat is only read on the burst_data_valid_q cycle,
        // which only the burst that wrote it can raise.
        for (gb = 0; gb < HOLD_BEATS; gb++) begin : g_beat
            localparam int                BI   = gb;
            localparam logic [BCNT_W-1:0] BIDX = BI[BCNT_W-1:0];
            always_ff @(posedge clk) begin
                if (tick_en && burst_hold_en_q &&
                    (burst_hold_idx_q == BIDX)) begin
                    burst_hold_q[gb*FILL_W +: FILL_W] <= smem_rd_data_q;
                end
            end
        end
    end else begin : g_burst_hold_none
        // A single-read burst holds nothing; the port is a tie-off the
        // cluster's mux never selects.
        assign burst_hold_q = '0;
    end
    endgenerate

    // ---- ownership request / grant (spec §5.7) -----------------------------
    // (a) a TMEMLD that is next to start, through and including its FIRST burst
    //     cycle; (b) the remaining beats of a burst already running; (c) a fill
    //     staged or in progress; (d) a fill that could be decided this cycle
    //     but for the grant.
    logic                   nxt_valid;
    tensor_pkg::tensor_op_e nxt_op;
    assign nxt_valid = aq_head_valid_q || seq_valid_q;
    assign nxt_op    = aq_head_valid_q ? aq_cmd.op : seq_cmd_q.op;

    // Clause (a) excludes start_gap so "next to start" is tensor_seq's start cursor, not the admit
    // head, which runs ahead of it by the commit lead. Clause (b) carries the request from the
    // burst's second beat, after the head has advanced. Clause (c) reads fill_run so it covers
    // the first-read cycle.
    logic needs_smem;
    assign needs_smem = (nxt_valid && !start_gap &&
                         (nxt_op == tensor_pkg::TENSOR_OP_TMEMLD))
                     || burst_run_q
                     || fill_run
                     || (fill_startable && is_tmma);
    assign smem_req = needs_smem;

    logic grant_set;
    logic grant_clr;
    assign grant_set = !smem_owned_q && needs_smem && !smem_port_busy_q;
    assign grant_clr =  smem_owned_q && !needs_smem;
    assign smem_acquire = grant_set && tick_en;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            smem_owned_q <= 1'b0;
        end else if (tick_en) begin
            if (grant_set) begin
                smem_owned_q <= 1'b1;
            end else if (grant_clr) begin
                smem_owned_q <= 1'b0;
            end
        end
    end

    // ---- fill sequencing ---------------------------------------------------
    // fill_go_q is the decide/act flop: a decision made this cycle presents its
    // first read the next one, and the run counter picks up from there.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fill_go_q        <= 1'b0;
            fill_active_q    <= 1'b0;
            fill_cnt_q       <= '0;
            tmemld_pending_q <= 1'b0;
        end else if (tick_en) begin
            fill_go_q <= fill_decide;
            if (fill_go_q) begin
                fill_active_q <= (IDX_LAST != '0);
                fill_cnt_q    <= IDX_ONE;
            end else if (fill_active_q) begin
                fill_cnt_q <= fill_cnt_q + IDX_ONE;
                if (fill_last) begin
                    fill_active_q <= 1'b0;
                end
            end
            // At most one TMEMLD is outstanding: it blocks every admit until its burst's last
            // read, so the next fill is first decidable the cycle after (spec §4.6.1). The set
            // keys on admit_fire, not aq_push, because a TMEMLD taken through the head bypass
            // is never pushed. The clear wins so a one-read burst arms nothing.
            if (burst_last_read) begin
                tmemld_pending_q <= 1'b0;
            end else if (admit_fire && is_tmemld) begin
                tmemld_pending_q <= 1'b1;
            end
        end
    end

    // The fill descriptor, captured on the decide cycle: the only source the address generator
    // and the write pipeline use from the first read on.
    //
    // no-reset: the descriptor is only consumed while fill_go_q or
    // fill_active_q (both reset) is set.
    always_ff @(posedge clk) begin
        if (tick_en && fill_decide) begin
            fill_slot_q   <= w_alloc_q;
            fill_a_base_q <= seq_cmd_q.a_base;
            fill_b_base_q <= seq_cmd_q.b_base;
        end
    end

    // ---- fill write pipeline ----------------------------------------------
    // The bank row addressed on cycle k arrives on smem_rd_data_q during k+1,
    // so its destination travels one cycle behind the address generator.
    logic              fill_wr_valid_q;
    logic [SLOT_W-1:0] fill_wr_slot_q;
    logic              fill_wr_is_a_q;
    logic [HALF_W-1:0] fill_wr_half_q;

    // One copy of the §2.2 key per crossbar output chunk, kept distinct by attribute so each copy
    // drives one chunk mux and one set of group compares (timing-driven replication).
    (* altera_attribute = "-name DONT_MERGE_REGISTER ON", dont_touch = "yes" *)
    logic [SWZ_W-1:0]  fill_wr_key_x_q [CH_PER_FILL];

    logic [SWZ_W-1:0]  fill_wr_key_d;
    assign fill_wr_key_d = fill_is_a
                         ? fill_a_base_q[SWZ_SH+SWZ_W-1:SWZ_SH]
                         : fill_b_base_q[SWZ_SH+SWZ_W-1:SWZ_SH];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fill_wr_valid_q <= 1'b0;
        end else if (tick_en) begin
            fill_wr_valid_q <= fill_run;
        end
    end

    // no-reset: the write descriptor is only consumed while fill_wr_valid_q
    // (reset) is set.
    always_ff @(posedge clk) begin
        if (tick_en && fill_run) begin
            fill_wr_slot_q <= fill_slot_q;
            fill_wr_is_a_q <= fill_is_a;
            fill_wr_half_q <= fill_half;
            for (int unsigned i = 0; i < CH_PER_FILL; i++) begin
                fill_wr_key_x_q[i] <= fill_wr_key_d;
            end
        end
    end

    // ---- fill write crossbar: §2.2 normalization -------------------------
    // Logical row r = (group g, position k) at CH_PER_FILL granularity lands in physical bank row
    // g ^ key[SWZ_W-1:SUB_W] at sub-chunk k ^ key[SUB_W-1:0], so each landing row carries one
    // whole group. The sub-chunk XOR is undone here, the group remap in the write enables.
    logic [CHUNK_W-1:0] xbar_chunk [CH_PER_FILL];
    genvar gx;
    generate
    for (gx = 0; gx < CH_PER_FILL; gx++) begin : g_xbar
        localparam int               XI   = gx;
        localparam logic [SUB_W-1:0] XIDX = XI[SUB_W-1:0];
        assign xbar_chunk[gx] =
            fill_chunk[XIDX ^ fill_wr_key_x_q[gx][SUB_W-1:0]];
    end
    endgenerate

    genvar gs;
    genvar gc;
    generate
    for (gs = 0; gs < SLOTS_I; gs++) begin : g_slot
        localparam int                SI   = gs;
        localparam logic [SLOT_W-1:0] SIDX = SI[SLOT_W-1:0];

        for (gc = 0; gc < DIM_I; gc++) begin : g_chunk
            localparam int                CI    = gc;
            localparam int                CHALF = CI / CH_PER_FILL;
            localparam int                CSUB  = CI % CH_PER_FILL;
            localparam logic [HALF_W-1:0] CHALF_V = CHALF[HALF_W-1:0];

            // The landing row carries logical group fill_wr_half_q ^ key[SWZ_W-1:SUB_W], read
            // from the key copy this chunk's data already uses.
            logic [HALF_W-1:0] wr_group;
            assign wr_group = fill_wr_half_q
                            ^ {{(HALF_W-GRP_W){1'b0}},
                               fill_wr_key_x_q[CSUB][SWZ_W-1:SUB_W]};

            logic w_wr_en;
            logic a_wr_en;
            assign w_wr_en = fill_wr_valid_q && !fill_wr_is_a_q
                          && (fill_wr_slot_q == SIDX)
                          && (wr_group == CHALF_V);
            assign a_wr_en = fill_wr_valid_q &&  fill_wr_is_a_q
                          && (fill_wr_slot_q == SIDX)
                          && (wr_group == CHALF_V);

            // gc is the LOGICAL row: CHALF its group, CSUB its position within the group. Each
            // store is enabled by its own freeze replica, never the control one.
            //
            // no-reset: a tile row is only read out of a slot whose fill has
            // written it, which slot_ready_q (reset) gates.
            always_ff @(posedge clk) begin
                if (tick_en_w[gs] && w_wr_en) begin
                    wbuf_q[gs][gc] <= xbar_chunk[CSUB];
                end
            end
            always_ff @(posedge clk) begin
                if (tick_en_a[gs] && a_wr_en) begin
                    abuf_q[gs][gc] <= xbar_chunk[CSUB];
                end
            end
        end
    end
    endgenerate

    // ---- slot lifetime and allocation --------------------------------------
    // A slot is held from its fill's decide cycle until its operand stream ends at S + DIM
    // (spec §4.6.1); the countdown loads on the take, which is S. Claims and releases both run
    // in admission order, so w_alloc_q names a free slot whenever slots_in_use < SLOTS.
    //
    // no-reset: stream_cnt_q is only consumed while slot_streaming_q (reset) is
    // set, and the take that sets that bit loads it in the same cycle.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            slot_busy_q      <= '0;
            slot_ready_q     <= '0;
            slot_streaming_q <= '0;
            w_alloc_q        <= '0;
        end else if (tick_en) begin
            for (int unsigned i = 0; i < SLOTS_I; i++) begin
                if (slot_streaming_q[i]) begin
                    if (stream_cnt_q[i] == '0) begin
                        slot_streaming_q[i] <= 1'b0;
                        slot_busy_q[i]      <= 1'b0;
                        slot_ready_q[i]     <= 1'b0;
                    end else begin
                        stream_cnt_q[i] <= stream_cnt_q[i] - STRM_ONE;
                    end
                end
            end
            if (fill_decide) begin
                slot_busy_q[w_alloc_q]  <= 1'b1;
                slot_ready_q[w_alloc_q] <= 1'b0;
                w_alloc_q <= (w_alloc_q == SLOT_LAST) ? '0
                                                      : (w_alloc_q + SLOT_ONE);
            end
            // The last fill read retires this cycle, so the operands are
            // resident from the next one.
            if (fill_last) begin
                slot_ready_q[fill_slot_q] <= 1'b1;
            end
            if (str_take_fire && str_uses_slot) begin
                slot_streaming_q[str_w_slot] <= 1'b1;
                stream_cnt_q[str_w_slot]     <= STRM_LAST;
            end
        end
    end

    // str_ready TENSOR_RD_LEAD cycles early: from read LEAD_IDX on, the fill makes its slot
    // resident within RD_LEAD cycles.
    assign str_ready_next3 = str_ready
                          || (str_uses_slot && fill_run &&
                              (fill_slot_q == str_w_slot) &&
                              (fill_idx >= LEAD_IDX));

    // ---- read-out window guard (elaboration time) --------------------------
    // Fails elaboration if an operand row could be muxed while it is only on the SMEM return bus.
    // From a fill's decide cycle F, read g is in the buffer from F+g+GRD_FLOP_LAG and the
    // earliest start is S = F+GRD_S. Weight row 0 muxes at S-1, activation row 0 at S; group 0
    // is each tile's worst case, delayed up to GRD_SWZ reads by the §2.2 group remap.
    localparam int GRD_FLOP_LAG = 3;
    localparam int GRD_S        = 1 + LEAD_IDX_I + RD_LEAD;
    localparam int GRD_SWZ      = (1 << GRP_W) - 1;

    localparam int GRD_M_B     = GRD_S - 1 - GRD_FLOP_LAG - GRD_SWZ;
    localparam int GRD_M_A     = GRD_S - (GRD_FLOP_LAG + FETCH_PER_TILE
                                          + GRD_SWZ);

    localparam int GRD_MARGIN  = (GRD_M_B < GRD_M_A) ? GRD_M_B : GRD_M_A;

    // House static-assert idiom: a violated guard instantiates a module that does not exist.
    generate
    if (GRD_MARGIN < 0) begin : g_rdw_guard
        tensor_stage_read_out_window_requires_bypass u_static_assert ();
    end
    endgenerate

    // ---- read-out INDEX CAPTURE (cycle X) ----------------------------------
    // The port's address registers: w_rd_* / a_rd_* feed nothing else, so the leg from
    // tensor_seq ends in a flop.
    logic              w_rd_en0_q;
    logic              a_rd_en0_q;
    logic [SLOT_W-1:0] w_rd_slot_q;
    logic [ROW_W-1:0]  w_rd_row_q;
    logic [SLOT_W-1:0] a_rd_slot_q;
    logic [ROW_W-1:0]  a_rd_row_q;

    // no-reset: the captured index is only consumed while the matching
    // *_rd_en0_q (reset, below) is set, and that bit is set only by the cycle
    // that loaded it.
    always_ff @(posedge clk) begin
        if (tick_en && w_rd_en) begin
            w_rd_slot_q <= w_rd_slot;
            w_rd_row_q  <= w_rd_row;
        end
    end
    always_ff @(posedge clk) begin
        if (tick_en && a_rd_en) begin
            a_rd_slot_q <= a_rd_slot;
            a_rd_row_q  <= a_rd_row;
        end
    end

    // ---- read-out SELECT (cycle X+1) ---------------------------------------
    // One-hot decode of the two captured registers only: no key, no forwarding compare.
    logic [SLOTS*DIM-1:0]   w_rd_sel_q;
    logic [SLOTS*DIM-1:0]   a_rd_sel_q;
    logic                   w_rd_en1_q;
    logic                   a_rd_en1_q;

    logic [SLOTS*DIM-1:0]   w_sel_oh;
    logic [SLOTS*DIM-1:0]   a_sel_oh;
    always_comb begin
        w_sel_oh = '0;
        a_sel_oh = '0;
        w_sel_oh[{w_rd_slot_q, w_rd_row_q}] = 1'b1;
        a_sel_oh[{a_rd_slot_q, a_rd_row_q}] = 1'b1;
    end

    // The read-out's three enable stages: *_rd_en0_q qualifies the captured
    // index during SELECT, *_rd_en1_q qualifies the select vectors during MUX,
    // and *_rd_valid_q qualifies the data on the port.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w_rd_en0_q         <= 1'b0;
            a_rd_en0_q         <= 1'b0;
            w_rd_en1_q         <= 1'b0;
            a_rd_en1_q         <= 1'b0;
            w_rd_valid_q       <= 1'b0;
            a_rd_valid_q       <= 1'b0;
            burst_data_valid_q <= 1'b0;
        end else if (tick_en) begin
            w_rd_en0_q         <= w_rd_en;
            a_rd_en0_q         <= a_rd_en;
            w_rd_en1_q         <= w_rd_en0_q;
            a_rd_en1_q         <= a_rd_en0_q;
            w_rd_valid_q       <= w_rd_en1_q;
            a_rd_valid_q       <= a_rd_en1_q;
            // The burst's LAST bank row is on the return bus the cycle after
            // its read; every earlier beat is already in the assembly register
            // by then, so this one pulse marks the cycle the whole TMEM row
            // exists.
            burst_data_valid_q <= burst_last_read;
        end
    end

    // no-reset: the select vectors are only consumed while the matching
    // *_rd_en1_q (reset) is set, and that bit is set only by the cycle that
    // loaded them.
    always_ff @(posedge clk) begin
        if (tick_en && w_rd_en0_q) begin
            w_rd_sel_q <= w_sel_oh;
        end
    end
    always_ff @(posedge clk) begin
        if (tick_en && a_rd_en0_q) begin
            a_rd_sel_q <= a_sel_oh;
        end
    end

    // ---- read-out MUX (cycle X+2) ------------------------------------------
    // One-hot AND-OR over the buffer; the SMEM return bus is not a source (invariant 3).
    logic [CHUNK_W-1:0] w_rd_mux;
    logic [CHUNK_W-1:0] a_rd_mux;
    always_comb begin
        w_rd_mux = '0;
        a_rd_mux = '0;
        for (int unsigned s = 0; s < SLOTS_I; s++) begin
            for (int unsigned c = 0; c < DIM_I; c++) begin
                w_rd_mux = w_rd_mux |
                    ({CHUNK_W{w_rd_sel_q[s*DIM_I + c]}} & wbuf_q[s][c]);
                a_rd_mux = a_rd_mux |
                    ({CHUNK_W{a_rd_sel_q[s*DIM_I + c]}} & abuf_q[s][c]);
            end
        end
    end

    // no-reset: w_rd_data_q / a_rd_data_q are only consumed when the matching
    // *_rd_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (tick_en && w_rd_en1_q) begin
            w_rd_data_q <= w_rd_mux;
        end
    end
    always_ff @(posedge clk) begin
        if (tick_en && a_rd_en1_q) begin
            a_rd_data_q <= a_rd_mux;
        end
    end

endmodule
