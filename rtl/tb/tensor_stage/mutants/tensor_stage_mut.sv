// tensor_stage_mut — DELIBERATELY BROKEN copies of rtl/core/tensor_stage.sv,
// selected by a compile-time define. TB-only: this file is never in a synthesis
// or lint file list, and the module name differs from the real unit's so the
// two can never be confused for one another.
//
// WHY THIS EXISTS. A verification suite that passes proves nothing until a
// wrong implementation is shown to fail it. Each mutation below breaks exactly
// one clause of the unit's contract, and each is registered as an expect-fail
// CTest naming the scenario that must catch it. Without them, a suite that
// checked nothing would look exactly like a suite that checked everything.
//
// Outside the mutation points the body is the unit's, CHARACTER FOR CHARACTER,
// and with no define set it is behaviorally the unit — so a mutation arm
// differs from the real thing in one place only, and the scenario that fails
// names the clause that broke rather than "something about this file is
// different". The no-define build is registered as its own CTest for exactly
// that reason, and rtl/tb/mutant_drift_guard.py checks the character-for-
// character claim mechanically: it collapses every `ifdef MUT_* construct to
// its `else arm and diffs the result against the unit, so a campaign that
// edits the unit without regenerating this copy goes red instead of leaving
// vacuous gates behind.
//
// Each mutation is written as `ifdef MUT_NAME / <broken> / `else / <original,
// verbatim> / `endif, or as an `ifdef with no `else where it only ADDS code.
// The guard refuses any other shape.
//
//   MUT_FILL_A_FIRST     The pinned fill read order inverted: the activation
//                        tile's bank rows are fetched before the weight tile's.
//                        Every fill is still the right LENGTH and the start
//                        gate still opens on time, so only a check on WHICH
//                        address is on the bus each cycle can see it.
//   MUT_FILL_DESCENDING  The within-phase walk reversed: a tile's bank rows are
//                        fetched high-to-low instead of ascending. Same length,
//                        same phase order, same SET of addresses — a checker
//                        that counted reads, or collected them without order,
//                        would pass.
//   MUT_FIRST_READ_ON_DECIDE
//                        The decide/act split undone on the address port: the
//                        fill's first read is presented on the DECIDE cycle,
//                        off a descriptor that has not been captured yet. This
//                        is the shape of an implementer who added the staging
//                        flop but left the read enable on the decision, and it
//                        puts the whole admission cone back on the scratchpad
//                        address port.
//   MUT_DECIDE_ON_IDLE   The split's ADMISSION clause reverted to the
//                        pre-split test: a fill may only be decided while the
//                        engine is wholly idle, instead of on the cycle the
//                        fill in progress presents its LAST read. Every fill is
//                        still the right length and lands at the right slot;
//                        back-to-back fills simply gain a cycle, which is
//                        exactly the cycle the split was designed not to cost.
//   MUT_SWIZZLE_IDENTITY The fill-write un-permutation reduced to the key-0
//                        identity, which is CORRECT for a tile whose §2.2 key
//                        is 0 — so a test that placed all its tiles at one base
//                        would pass. Only sweeping the key catches it.
//   MUT_KEY_NOT_STAGED   The §2.2 key read off the fill read in progress
//                        instead of the copy that travels with the landing bank
//                        row. The two agree within a phase and disagree at the
//                        B-to-A boundary, so exactly one landing bank row's
//                        worth of logical rows is keyed with the other tile's
//                        key — and only when the two operands' keys differ.
//   MUT_READY_EARLY      The start gate opens one cycle before the fill's last
//                        read retires, so the array would be handed a tile row
//                        that is not in the buffer yet. The functional oracle
//                        upstream would still hand the array the right values,
//                        which is why the negative-space cycle check on
//                        str_ready — not a data comparison — is what catches it.
//   MUT_LOOKAHEAD_ONE    str_ready_next3 narrowed to a ONE-cycle lookahead (the
//                        shape a single-stage read-out would need). A sequencer
//                        leading on it would index beat 0 two cycles late and
//                        miss the pinned ready_cycle.
//   MUT_FILL_DURING_BURST
//                        The TMEMLD non-overlap rule dropped: a staging fill
//                        may start while a TMEMLD's burst is still owed, which
//                        would put two full-bandwidth readers on the same ports
//                        with nothing arbitrating between them.
//   MUT_NO_HEAD_BYPASS   The admit queue's head bypass removed, so an op
//                        admitted into an empty queue is presented one cycle
//                        late. It costs a TMEMZ its accept+2 path and nothing
//                        else, so only a check that pins the presentation to the
//                        admit cycle sees it.
//   MUT_ACQUIRE_NO_FREEZE
//                        The combinational acquire wire no longer folds the
//                        global freeze, so a frozen cycle claims the scratchpad
//                        read ports out from under a SharedMemoryUnit that is
//                        itself frozen.
//   MUT_REQ_START_GAP_INVERTED
//                        The start-cursor qualification on the ownership
//                        request's TMEMLD clause inverted, so the port is
//                        requested only DURING the sequencer's commit lead and
//                        never outside it. The clause is present and reads the
//                        right wire; only its sense is wrong, which is the
//                        defect a newly added qualifier is most likely to carry.
//   MUT_SELECT_ON_PORT_WIRES
//                        The INDEX CAPTURE stage skipped: the select decode
//                        takes the port wires live instead of the registers that
//                        captured them, so every beat returns the row belonging
//                        to the NEXT index. This is the two-stage read-out's
//                        decode wired into a three-stage enable chain — the
//                        exact residue a half-finished deepening leaves.
//   MUT_W_WRITE_NO_FREEZE
//                        The weight stores' write enable drops its freeze
//                        replica, so a fill write pending on a frozen cycle
//                        lands on the frozen edge. The data is the held bus, so
//                        the store ends up with the right rows; only a check
//                        that the plane does not MOVE on a frozen cycle sees it.
//   MUT_W_WRITE_PHYSICAL The weight store keeps the landing bank row in
//                        physical order (no group remap, no within-row XOR)
//                        while the activation store is normalized: the plane
//                        carries the swizzled tile, right for key 0 alone.
//   MUT_W_WRITE_BOTH_SLOTS
//                        A weight row also lands in the other slot's store. The
//                        filling slot is right; the slot beside it, possibly
//                        mid-stream, is overwritten.
//   MUT_W_WRITE_LATE     The weight writes ride one more register than the
//                        activation writes, so a row lands a cycle after the
//                        residency the read-out window guard assumes. The plane
//                        is still whole by the commit at the defaults' margin;
//                        only a cycle-exact landing check sees it.
//   MUT_RELEASE_EARLY    The stream countdown loads one short, so a slot is
//                        released at S + DIM - 1. A refill behind it re-acquires
//                        the read-port grant first, so it is still decided no
//                        earlier than S + DIM + 1: the defect shows as a request
//                        and an acquire one cycle early and a refill decided a
//                        cycle early against the schedule.
//   MUT_RELEASE_TWO_EARLY
//                        The countdown loads two short: the refill is decided
//                        at S + DIM, into a slot whose tile is still streaming.

module tensor_stage_mut #(
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2.
    parameter int unsigned SLOTS       = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Tensor array dimension: spec §4.6.1's tensor_array_dim.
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

    // Admitted-op view out (show-ahead: the admit-queue head flops, or the combinational head
    // bypass). str_slot is the op's pair slot; str_ready is the start gate; str_ready_next3 is
    // the same gate TENSOR_RD_LEAD cycles early, which the sequencer's start decision leads on.
    output logic                                    str_valid,
    // The admit queue's head-valid flop alone, without the head bypass; tensor_seq's start_gap
    // reads it so the SMEM request stays a function of committed state.
    output logic                                    str_queued,
    output tensor_pkg::tensor_cmd_t                 str_cmd,
    output logic [$clog2(SLOTS)-1:0]                str_slot,
    output logic                                    str_uses_slot,
    output logic                                    str_ready,
    output logic                                    str_ready_next3,

    // Activation read-out index in (COMBINATIONAL: captured into the INDEX CAPTURE registers at
    // the end of this cycle and read by nothing else).
    input  logic                                    a_rd_en,
    input  logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    input  logic [$clog2(DIM)-1:0]                  a_rd_row,

    // Activation read-out data out (REGISTERED forward, TENSOR_RD_LEAD-cycle read latency): the
    // 128-bit LOGICAL tile row, §2.2 row swizzle undone.
    output logic                                    a_rd_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_rd_data_q,

    // Weight planes out (REGISTERED forward, the weight stores' flops): plane s, logical row k at
    // [(s*DIM + k)*ROW +: ROW], ROW = DIM*TENSOR_ACT_W.
    output logic [SLOTS*DIM*DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_plane_q,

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
`ifdef MUT_LOOKAHEAD_ONE
    localparam int LEAD_IDX_I   = FILL_READS - 1;
`else
    localparam int LEAD_IDX_I   = (FILL_READS > RD_LEAD)
                                ? (FILL_READS - RD_LEAD) : 0;
`endif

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

    genvar gp;
    genvar gr;
    generate
    for (gp = 0; gp < SLOTS_I; gp++) begin : g_plane
        for (gr = 0; gr < DIM_I; gr++) begin : g_row
            assign w_plane_q[(gp*DIM_I + gr)*CHUNK_W +: CHUNK_W] = wbuf_q[gp][gr];
        end
    end
    endgenerate

    // The incoming bank row, split into the CH_PER_FILL tile rows it carries.
    // Byte i of a bank row is smem_rd_data_q[8*i +: 8], and byte j of tile row
    // c is byte c*DIM + j of the row — the same little-endian byte order the
    // array's a_row_data_q and w_plane_q rows use.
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
`ifdef MUT_DECIDE_ON_IDLE
    assign fill_free = !fill_run;
`else
    assign fill_free = !fill_run || fill_last;
`endif

    // Startability, mirroring compute_stage_fill_startable(). The two capacity terms (aq_full_q,
    // inflight_full_q) have no model counterpart and never fire in a correctly sized cluster.
    logic fill_startable;
`ifdef MUT_FILL_DURING_BURST
    assign fill_startable = seq_valid_q
                         && fill_free
                         && !aq_full_q
`else
    assign fill_startable = seq_valid_q
                         && fill_free
                         && !tmemld_pending_q
                         && !aq_full_q
`endif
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
`ifdef MUT_NO_HEAD_BYPASS
    assign admit_bypass = 1'b0;
`else
    assign admit_bypass = admit_fire && !aq_head_valid_q;
`endif
    assign aq_push      = admit_fire && !(admit_bypass && str_take_fire);
    assign aq_pop       = str_take_fire && aq_head_valid_q;

    assign str_valid     = aq_head_valid_q || admit_bypass;
    assign str_queued    = aq_head_valid_q;
    assign str_cmd       = aq_head_valid_q ? aq_cmd       : seq_cmd_q;
    assign str_slot      = aq_head_valid_q ? aq_slot      : w_alloc_q;
    assign str_uses_slot = aq_head_valid_q ? aq_uses_slot : is_tmma;
    assign str_ready     = !str_uses_slot || slot_ready_q[str_slot];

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
`ifdef MUT_FILL_A_FIRST
    assign fill_is_a = ~fill_idx[IDX_W-1];
`else
    assign fill_is_a = fill_idx[IDX_W-1];
`endif
`ifdef MUT_FILL_DESCENDING
    assign fill_half = ~fill_idx[HALF_W-1:0];
`else
    assign fill_half = fill_idx[HALF_W-1:0];
`endif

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
`ifdef MUT_FIRST_READ_ON_DECIDE
    assign smem_rd_en   = tick_en && (fill_decide || fill_run || burst_read);
`else
    assign smem_rd_en   = tick_en && (fill_run || burst_read);
`endif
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
`ifdef MUT_REQ_START_GAP_INVERTED
    assign needs_smem = (nxt_valid && start_gap &&
                         (nxt_op == tensor_pkg::TENSOR_OP_TMEMLD))
`else
    assign needs_smem = (nxt_valid && !start_gap &&
                         (nxt_op == tensor_pkg::TENSOR_OP_TMEMLD))
`endif
                     || burst_run_q
                     || fill_run
                     || (fill_startable && is_tmma);
    assign smem_req = needs_smem;

    logic grant_set;
    logic grant_clr;
    assign grant_set = !smem_owned_q && needs_smem && !smem_port_busy_q;
    assign grant_clr =  smem_owned_q && !needs_smem;
`ifdef MUT_ACQUIRE_NO_FREEZE
    assign smem_acquire = grant_set;
`else
    assign smem_acquire = grant_set && tick_en;
`endif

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
`ifdef MUT_SWIZZLE_IDENTITY
        assign xbar_chunk[gx] = fill_chunk[XIDX];
`elsif MUT_KEY_NOT_STAGED
        assign xbar_chunk[gx] =
            fill_chunk[XIDX ^ fill_wr_key_d[SUB_W-1:0]];
`else
        assign xbar_chunk[gx] =
            fill_chunk[XIDX ^ fill_wr_key_x_q[gx][SUB_W-1:0]];
`endif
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
`ifdef MUT_W_WRITE_PHYSICAL
            assign w_wr_en = fill_wr_valid_q && !fill_wr_is_a_q
                          && (fill_wr_slot_q == SIDX)
                          && (fill_wr_half_q == CHALF_V);
`elsif MUT_W_WRITE_BOTH_SLOTS
            assign w_wr_en = fill_wr_valid_q && !fill_wr_is_a_q
                          && ((fill_wr_slot_q == SIDX) ||
                              (fill_wr_slot_q == (SIDX ^ SLOT_ONE)))
                          && (wr_group == CHALF_V);
`else
            assign w_wr_en = fill_wr_valid_q && !fill_wr_is_a_q
                          && (fill_wr_slot_q == SIDX)
                          && (wr_group == CHALF_V);
`endif
            assign a_wr_en = fill_wr_valid_q &&  fill_wr_is_a_q
                          && (fill_wr_slot_q == SIDX)
                          && (wr_group == CHALF_V);

            // gc is the LOGICAL row: CHALF its group, CSUB its position within the group. Each
            // store is enabled by its own freeze replica, never the control one.
            //
            // no-reset: a tile row is only read out, or committed from the plane, for a tile
            // whose start slot_ready_q (reset) gated on its fill.
`ifdef MUT_W_WRITE_NO_FREEZE
            always_ff @(posedge clk) begin
                if (w_wr_en) begin
                    wbuf_q[gs][gc] <= xbar_chunk[CSUB];
                end
            end
`elsif MUT_W_WRITE_PHYSICAL
            always_ff @(posedge clk) begin
                if (tick_en_w[gs] && w_wr_en) begin
                    wbuf_q[gs][gc] <= fill_chunk[CSUB];
                end
            end
`elsif MUT_W_WRITE_LATE
            logic               w_wr_en_d_q;
            logic [CHUNK_W-1:0] w_wr_data_d_q;
            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    w_wr_en_d_q <= 1'b0;
                end else if (tick_en_w[gs]) begin
                    w_wr_en_d_q <= w_wr_en;
                end
            end
            always_ff @(posedge clk) begin
                if (tick_en_w[gs]) begin
                    w_wr_data_d_q <= xbar_chunk[CSUB];
                end
            end
            always_ff @(posedge clk) begin
                if (tick_en_w[gs] && w_wr_en_d_q) begin
                    wbuf_q[gs][gc] <= w_wr_data_d_q;
                end
            end
`else
            always_ff @(posedge clk) begin
                if (tick_en_w[gs] && w_wr_en) begin
                    wbuf_q[gs][gc] <= xbar_chunk[CSUB];
                end
            end
`endif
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
`ifdef MUT_READY_EARLY
            if (fill_run && (fill_idx == (IDX_LAST - IDX_ONE))) begin
                slot_ready_q[fill_slot_q] <= 1'b1;
            end
`else
            if (fill_last) begin
                slot_ready_q[fill_slot_q] <= 1'b1;
            end
`endif
            if (str_take_fire && str_uses_slot) begin
                slot_streaming_q[str_slot] <= 1'b1;
`ifdef MUT_RELEASE_EARLY
                stream_cnt_q[str_slot]     <= STRM_LAST - STRM_ONE;
`elsif MUT_RELEASE_TWO_EARLY
                stream_cnt_q[str_slot]     <= STRM_LAST - STRM_ONE - STRM_ONE;
`else
                stream_cnt_q[str_slot]     <= STRM_LAST;
`endif
            end
        end
    end

    // str_ready TENSOR_RD_LEAD cycles early: from read LEAD_IDX on, the fill makes its slot
    // resident within RD_LEAD cycles.
    assign str_ready_next3 = str_ready
                          || (str_uses_slot && fill_run &&
                              (fill_slot_q == str_slot) &&
                              (fill_idx >= LEAD_IDX));

    // ---- read-out window guard (elaboration time) --------------------------
    // The three margins of the design note's invariant 3. From decide cycle F, read g is in the
    // buffer from F+g+GRD_FLOP_LAG; the earliest start is S = F+GRD_S.
    localparam int GRD_FLOP_LAG = 3;
    localparam int GRD_S        = 1 + LEAD_IDX_I + RD_LEAD;
    localparam int GRD_SWZ      = (1 << GRP_W) - 1;
    localparam int GRD_IN_STAGE = tensor_pkg::TENSOR_ARRAY_IN_STAGE;

    localparam int GRD_M_W     = GRD_S + 1 + GRD_IN_STAGE
                               - (GRD_FLOP_LAG + FETCH_PER_TILE - 1);
    localparam int GRD_M_A     = GRD_S - (GRD_FLOP_LAG + FETCH_PER_TILE
                                          + GRD_SWZ);
    localparam int GRD_M_HOLD  = DIM_I - 1 - GRD_IN_STAGE;

    localparam int GRD_MARGIN  = (GRD_M_W < GRD_M_A) ? GRD_M_W : GRD_M_A;

    // House static-assert idiom: a violated guard instantiates a module that does not exist.
    generate
    if (GRD_MARGIN < 0 || GRD_M_HOLD < 0) begin : g_rdw_guard
        tensor_stage_read_out_window_requires_bypass u_static_assert ();
    end
    endgenerate

    // ---- read-out INDEX CAPTURE (cycle X) ----------------------------------
    // The port's address registers: the leg from tensor_seq ends in a flop.
    logic              a_rd_en0_q;
    logic [SLOT_W-1:0] a_rd_slot_q;
    logic [ROW_W-1:0]  a_rd_row_q;

    // no-reset: the captured index is only consumed while a_rd_en0_q (reset, below) is set, and
    // that bit is set only by the cycle that loaded it.
    always_ff @(posedge clk) begin
        if (tick_en && a_rd_en) begin
            a_rd_slot_q <= a_rd_slot;
            a_rd_row_q  <= a_rd_row;
        end
    end

    // ---- read-out SELECT (cycle X+1) ---------------------------------------
    // One-hot decode of the captured register only: no key, no forwarding compare.
    logic [SLOTS*DIM-1:0]   a_rd_sel_q;
    logic                   a_rd_en1_q;

    logic [SLOTS*DIM-1:0]   a_sel_oh;
`ifdef MUT_SELECT_ON_PORT_WIRES
    always_comb begin
        a_sel_oh = '0;
        a_sel_oh[{a_rd_slot, a_rd_row}] = 1'b1;
    end
`else
    always_comb begin
        a_sel_oh = '0;
        a_sel_oh[{a_rd_slot_q, a_rd_row_q}] = 1'b1;
    end
`endif

    // Three enable stages: a_rd_en0_q qualifies SELECT, a_rd_en1_q MUX, a_rd_valid_q the port.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            a_rd_en0_q         <= 1'b0;
            a_rd_en1_q         <= 1'b0;
            a_rd_valid_q       <= 1'b0;
            burst_data_valid_q <= 1'b0;
        end else if (tick_en) begin
            a_rd_en0_q         <= a_rd_en;
            a_rd_en1_q         <= a_rd_en0_q;
            a_rd_valid_q       <= a_rd_en1_q;
            // The burst's LAST bank row is on the return bus the cycle after
            // its read; every earlier beat is already in the assembly register
            // by then, so this one pulse marks the cycle the whole TMEM row
            // exists.
            burst_data_valid_q <= burst_last_read;
        end
    end

    // no-reset: the select vector is only consumed while a_rd_en1_q (reset) is set, and that bit
    // is set only by the cycle that loaded it.
    always_ff @(posedge clk) begin
        if (tick_en && a_rd_en0_q) begin
            a_rd_sel_q <= a_sel_oh;
        end
    end

    // ---- read-out MUX (cycle X+2) ------------------------------------------
    // One-hot AND-OR over the activation stores alone (invariant 3).
    logic [CHUNK_W-1:0] a_rd_mux;
    always_comb begin
        a_rd_mux = '0;
        for (int unsigned s = 0; s < SLOTS_I; s++) begin
            for (int unsigned c = 0; c < DIM_I; c++) begin
                a_rd_mux = a_rd_mux |
                    ({CHUNK_W{a_rd_sel_q[s*DIM_I + c]}} & abuf_q[s][c]);
            end
        end
    end

    // no-reset: a_rd_data_q is only consumed when a_rd_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (tick_en && a_rd_en1_q) begin
            a_rd_data_q <= a_rd_mux;
        end
    end

endmodule
