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

module tensor_stage_mut #(
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2.
    parameter int unsigned SLOTS       = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Systolic array dimension: spec §4.6.1's tensor_array_dim.
    parameter int unsigned DIM         = tensor_pkg::TENSOR_ARRAY_DIM,
    // Scratchpad banks: spec §5.7's shared_mem_banks.
    parameter int unsigned BANKS       = tensor_pkg::SMEM_BANKS,
    // Admitted-but-not-started capacity (see the header's sizing note).
    parameter int unsigned ADMIT_DEPTH = 12,
    // Freeze replicas on the `stall` port (§4.7). Fixed by the buffer's own
    // partition, not a knob: one per tile store — weight and activation, per
    // pair slot — plus one for everything else. The index map in FREEZE is
    // absolute and the guard in the body pins the value. It is a parameter
    // rather than a localparam only so the composition can name the same width
    // on its own side.
    parameter int unsigned TS_STALL_REPL = 2 * SLOTS + 1
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Command view in (REGISTERED forward, show-ahead: tensor_cmd_fe's
    // arrival head — the oldest op not yet taken).
    input  logic                                    seq_valid_q,
    input  tensor_pkg::tensor_cmd_t                 seq_cmd_q,
    input  logic                                    inflight_full_q,

    // Admitted-op view out (show-ahead over registered sources: the admit
    // queue's head, or an op admitted into an empty queue this cycle). The
    // oldest admitted, not-yet-started op — the stream sequencer's start
    // candidate. str_ready is the start gate; str_ready_next3 is it THREE
    // cycles early, for the read-index lead the three-cycle read-out requires.
    output logic                                    str_valid,
    // str_valid's QUEUED half — the admit queue's head-valid flop alone,
    // without the same-cycle head-bypass. The sequencer's start-gap report
    // reads it so that the SMEM request condition stays a function of
    // committed state (tensor_seq's header, the TMEMZ derivation).
    output logic                                    str_queued,
    output tensor_pkg::tensor_cmd_t                 str_cmd,
    output logic [$clog2(SLOTS)-1:0]                str_w_slot,
    output logic [$clog2(SLOTS)-1:0]                str_a_slot,
    output logic                                    str_uses_slot,
    output logic                                    str_ready,
    output logic                                    str_ready_next3,

    // Array-facing read-out address in (COMBINATIONAL forward: the
    // synchronous-RAM read-port shape, prim_ram_sdp's ren/raddr — the port
    // captures them into its INDEX CAPTURE registers at the end of this cycle
    // and nothing else reads these wires. See the header's read-out section).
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

    // Scratchpad read port out (address/enable combinational out of registered
    // fill state — the RAM address-port shape; the banks register them). One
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

    // TMEMLD assembly register out (REGISTERED forward: the burst beats that
    // returned BEFORE the last one, in TMEM column order — bits
    // [k*BANKS*32 +: BANKS*32] are beat k. Valid on the burst_data_valid_q
    // cycle, where the cluster's overwrite mux composes them with the live
    // last beat into one TMEM row. Its width is the burst minus its last beat;
    // at a geometry whose burst is a single read there is nothing to hold, and
    // the port degenerates to one unused bank row because a zero-width port is
    // not expressible).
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

    // Backward control out (COMBINATIONAL: producer = this unit, consumer =
    // the SharedMemoryUnit's load-pop gate). Asserted during the evaluate of
    // the cycle the grant is staged, resolving a same-cycle acquisition tie in
    // the streamer's favor.
    output logic                                    smem_acquire,

    // Backward control in (COMBINATIONAL: producer = the stream sequencer,
    // consumer = this unit). Illegal while !str_valid. For a TMEMLD, also
    // illegal without the committed grant (`smem_owned_q`): the burst drives
    // the scratchpad read port on the take cycle with no ownership check of
    // its own, so a graceless take would read outside the ownership window —
    // a spec 5.7 violation the sequencer must make structurally impossible
    // (SVA assumption a_tmemld_take_owns_port).
    input  logic                                    str_take,

    // Backward control in (COMBINATIONAL: producer = the stream sequencer,
    // consumer = this unit's SMEM request condition). High while an op the
    // sequencer has taken has not yet reached its start cycle — see the START
    // CURSOR note in the SMEM SIDE section below.
    input  logic                                    start_gap,

    // Backward control in (REGISTERED backward: producer = the writeback
    // arbiter's registered stall, asserted = "this cycle is frozen";
    // consumer = every register in this unit). One replica per tile store plus
    // one for the control state, all carrying the same bit (header).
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

    // TMEMLD burst geometry (spec §2.2.1): one TMEM row is BURST_BEATS bank
    // rows, read on consecutive cycles from the take, of which HOLD_BEATS wait
    // in the assembly register — every beat but the last, which the cluster's
    // overwrite mux takes live off the return bus. Both the register and the
    // beat counter fall back to one bank row / one bit at BURST_BEATS == 1,
    // where nothing is held and a zero-width declaration is not expressible.
    // Derived from this instance's own BANKS so a parameter override stays
    // self-consistent; tensor_pkg::TENSOR_TMEMLD_BURST is the same quantity at
    // the package default, for the units that carry no BANKS parameter.
    localparam int BURST_BEATS = tensor_pkg::TMEM_FULL_ROW_BITS / FILL_W;  // 2
    localparam int BCNT_W      = (BURST_BEATS > 1) ? $clog2(BURST_BEATS) : 1;
    localparam int HOLD_BEATS  = BURST_BEATS - 1;         // 1

    // Sized constants are formed through an int localparam and a part-select:
    // a bare `(SLOTS - 1)` is a 32-bit expression and truncating it silently is
    // exactly the width sloppiness the lint gate exists to catch.
    localparam int SLOT_LAST_I  = SLOTS - 1;
    localparam int IDX_LAST_I   = FILL_READS - 1;
    localparam int STRM_LAST_I  = DIM - 1;
    localparam int BCNT_LAST_I  = BURST_BEATS - 1;

    // The lookahead index: the fill read from which the slot is resident within
    // RD_LEAD cycles. A fill is resident at DECIDE + FILL_READS + 1 and its read
    // index k runs at DECIDE + 1 + k, so the condition is
    // k >= FILL_READS - RD_LEAD. It CLAMPS AT 0 rather than reaching further
    // back: index -1 names the DECIDE cycle, and asserting there would put the
    // admission cone back inside the sequencer's start decision (the header's
    // THE LOOKAHEAD BOTTOMS OUT AT THE FILL'S FIRST READ).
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

    // ---- the §4.7 freeze replica map (header: FREEZE) ----------------------
    // Absolute within this unit's `stall` port: the weight stores take the low
    // SLOTS bits, the activation stores the SLOTS above them, and the control
    // state the one above those.
    localparam int unsigned TS_STALL_WBUF = 0;
    localparam int unsigned TS_STALL_ABUF = SLOTS;
    localparam int unsigned TS_STALL_CTRL = 2 * SLOTS;

    // Elaboration guard, in the house static-assert idiom: the map above is
    // absolute, so the width is fixed rather than chosen.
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
    // SLOTS x 2 tiles x DIM rows x CHUNK_W bits of fabric registers (8 Kb at
    // the defaults).
    // Indexed by LOGICAL tile row: the §2.2 swizzle is undone by the fill
    // write crossbar, so the read side needs no key.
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
    logic [SLOTS-1:0]  slot_busy_q;       // held: fill start .. stream end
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

    // The engine will present no already-decided read NEXT cycle: it is idle,
    // or the fill it is running is on its last read this cycle. Deciding here
    // lands the next fill's first read on the cycle after that last read, which
    // is the same one-cycle spacing the undivided engine produced — and lands
    // the DECISION on the very cycle the undivided engine would have taken the
    // op, so nothing upstream of the split moves.
    logic fill_free;
`ifdef MUT_DECIDE_ON_IDLE
    assign fill_free = !fill_run;
`else
    assign fill_free = !fill_run || fill_last;
`endif

    // Startability, mirroring compute_stage_fill_startable(): an op waiting at
    // the arrival head, the previous fill's last read retiring, no TMEMLD burst
    // still owed on the same read ports, and — for an op that uses the buffer
    // — a free pair slot. The two capacity terms are RTL-only and never fire
    // in a correctly sized cluster (see the header's ADMIT_DEPTH note).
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
    // Every leg here is a fill REGISTER. The decision cycle captured the whole
    // descriptor, so the first read — which is fill_go_q's cycle, read index 0,
    // the weight tile's low bank row — needs nothing from the arrival head or
    // from the admission cone.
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

    // The first covering bank row of the tile, then one row per elapsed cycle.
    // Masking the low ROW_SH bits is the honest arithmetic; the operand rule
    // makes every base already a multiple of ROW_BYTES.
    // UNUSEDSIGNAL waiver: the low ROW_SH bits of fill_tile_base are the
    // within-bank-row offset, which the mask below deliberately discards.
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
    // BURST_BEATS aligned bank-row reads on consecutive cycles from the take:
    // beat 0's address is the admitted head's own base (the take cycle is the
    // only cycle it is legal to read), and beats 1..BURST_BEATS-1 walk one bank
    // row per cycle off the registered row base. A second burst can never
    // overlap one in progress — moves are strictly ordered and a TMEMLD commits
    // only at its order bound, which is this burst's chain point at the
    // earliest.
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

    // A fill and a burst are structurally exclusive (see the header), so no
    // arbitration exists here — only a mux.
`ifdef MUT_FIRST_READ_ON_DECIDE
    assign smem_rd_en   = tick_en && (fill_decide || fill_run || burst_read);
`else
    assign smem_rd_en   = tick_en && (fill_run || burst_read);
`endif
    assign smem_rd_addr = fill_run     ? fill_addr
                        : burst_run_q  ? burst_addr
                                       : str_cmd.a_base;

    // ---- TMEMLD assembly register ------------------------------------------
    // The row addressed on cycle k is on smem_rd_data_q during k+1, so every
    // beat but the last is captured here one cycle behind its own read. The
    // LAST beat is deliberately not captured: the cluster's overwrite mux
    // fronts this register and takes that beat live off the bus on the
    // burst_data_valid_q cycle, which is what keeps the move's write on the
    // spec's S+B+1 instead of a cycle behind it.
    //
    // Each held beat gets its own write enable rather than one variable
    // part-select write: the slot set is a compile-time constant of the burst
    // length, and an indexed write would name slots the register does not have
    // whenever HOLD_BEATS is not a power of two.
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

    // Clause (a) is qualified by start_gap so that "next to start" means the
    // sequencer's START cursor, not this unit's admit head — the two differ by
    // the commit lead (see the START CURSOR note in the header). Clauses (c)
    // and (d) read fill state, which has no lead, and are unqualified. Clause
    // (c) reads fill_run rather than fill_active_q so that it covers the staged
    // cycle — the fill's first read — which clause (d) no longer reaches.
    // Clause (b) is what carries the request past the take: the admitted head
    // advances on the take cycle, so from the burst's SECOND beat clause (a)
    // no longer names the TMEMLD and the running burst has to speak for itself.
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
            // At most one TMEMLD is ever outstanding here: admitting one blocks
            // every subsequent admit until its burst's LAST read is presented.
            // Clearing on that last read — not on the take — is what keeps a
            // fill from overlapping any beat of the burst: the next fill is
            // first decidable the cycle after it (spec §4.6.1).
            //
            // The set arm keys on admit_fire, NOT on the admit queue's push:
            // a TMEMLD admitted into an empty queue rides the head bypass and
            // is taken the same cycle, which suppresses aq_push while still
            // owing the whole burst. Keying on the push would leave the block
            // unarmed for exactly that op and let the fill behind it decide on
            // the burst's last-read cycle.
            //
            // The clear takes priority so a burst that is one read long — a
            // geometry whose bank row already carries a whole TMEM row —
            // presents its only read on the take cycle and arms nothing: set
            // and clear coincide there, and the block must end at S + 1. No
            // other coincidence exists, because a second TMEMLD cannot be
            // admitted while the block is up.
            if (burst_last_read) begin
                tmemld_pending_q <= 1'b0;
            end else if (admit_fire && is_tmemld) begin
                tmemld_pending_q <= 1'b1;
            end
        end
    end

    // The whole fill descriptor, captured on the DECISION cycle: it is the only
    // source the address generator and the write pipeline have from the first
    // read onward, which is what keeps the admission cone out of both.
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

    // One physical copy of the §2.2 key per crossbar output chunk. The key
    // selects all CH_PER_FILL 128-bit chunk muxes at once, so a single register
    // would drive CH_PER_FILL*CHUNK_W LUT select inputs and the fitter will not
    // duplicate a register it can share; the attribute keeps the copies apart
    // so each drives one mux. The write enables read the same copies for the
    // group remap, one copy per logical group position. There is no other
    // copy: the key has no consumer on the read side at all.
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
    // (reset) is set. The §2.2 key travels with it, so by the data-return cycle
    // it is a register — nothing on the write path reaches back into
    // tensor_cmd_fe.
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
    // The landing bank row is permuted into LOGICAL row order before it is
    // stored, so the buffer is logical-indexed and the read side needs no key.
    //
    // This is only possible because swz(r) = (r & 8) | ((r & 7) ^ T) ACTS
    // SEPARATELY ON THE TWO HALVES OF THE ROW INDEX at the CH_PER_FILL
    // boundary: writing a logical row as (g, k) — group g = r / CH_PER_FILL,
    // position k = r % CH_PER_FILL —
    //
    //     g sits in physical bank row  g ^ key[SWZ_W-1:SUB_W]
    //     k sits at sub-chunk          k ^ key[SUB_W-1:0]
    //
    // so one physical bank row still carries exactly one aligned group of
    // CH_PER_FILL logical rows, internally permuted and never spilling into
    // another group. The normalization is therefore a key-controlled
    // permutation WITHIN the landing row — no cross-row movement, no second
    // write port, no change to the fill's address walk — and the GROUP REMAP
    // is spent entirely on the write enables below.
    //
    // The within-row permutation is an involution, so one XOR-indexed select
    // does it. Each output chunk indexes its OWN copy of the key (see the
    // capture block) so the select fanout is one mux per register.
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

            // The landing bank row fill_wr_half_q carries logical group
            // fill_wr_half_q ^ key[SWZ_W-1:SUB_W] (the group remap above), so
            // the compare is against the REMAPPED group. The key slice is
            // narrower than the group index by exactly the bit the swizzle
            // preserves, hence the zero extension; it is read from the copy
            // this chunk's data already indexes, which spreads the comparators
            // across the replicas instead of stacking them on one.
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

            // gc is the LOGICAL row: CHALF is its group — matched against the
            // landing row's remapped group above — and CSUB its position
            // within that group, taken off the normalizing crossbar.
            //
            // no-reset: a tile row is only read out of a slot whose fill has
            // written it, which slot_ready_q (reset) gates.
            // Each store rides its OWN freeze replica (the header's map): the
            // whole point of the split is that no single driver carries the
            // buffer's clock-enable load, so a row must take the replica of
            // the store it belongs to and never the control one.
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
    // A slot is claimed on the cycle its fill is DECIDED and held until its
    // operand stream ends at S + DIM (the weight run is [S, S+DIM-1] and the
    // activation run
    // [S+1, S+DIM]; the in-array traversal holds no operand here). The stream
    // countdown is loaded on the sequencer's take, which IS S.
    //
    // no-reset: stream_cnt_q is the one register in this block without a reset
    // arm — it is only consumed while slot_streaming_q (reset) is set, and the
    // take that sets that bit loads it in the same cycle.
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
                slot_streaming_q[str_w_slot] <= 1'b1;
                stream_cnt_q[str_w_slot]     <= STRM_LAST;
            end
        end
    end

    // str_ready THREE cycles early: from LEAD_IDX onward the fill makes its slot
    // resident within RD_LEAD cycles. The three-cycle read-out obliges the
    // stream sequencer to drive the weight index three cycles ahead of the array
    // beat, so this — not str_ready — is what its start decision leads on. The
    // index is a compile-time constant of the fixed fill length, clamped at 0 so
    // a fill shorter than the lead would be announced from its very first read
    // and never from the decide cycle.
    assign str_ready_next3 = str_ready
                          || (str_uses_slot && fill_run &&
                              (fill_slot_q == str_w_slot) &&
                              (fill_idx >= LEAD_IDX));

    // ---- read-out window guard (elaboration time) --------------------------
    // The read-out has NO read-during-write forwarding path, and this block is
    // what makes that safe to rely on: it re-derives the window arithmetic from
    // the elaborated parameters and fails the build if any operand beat would
    // be muxed on a cycle its row is still on the SMEM return bus.
    //
    // Measuring everything from a fill's DECIDE cycle F: read g is presented at
    // F+1+g, its row is on smem_rd_data_q during F+2+g, and it is in the flop
    // array from F+3+g (GRD_FLOP_LAG). The earliest start is
    // S = F + 1 + LEAD_IDX + RD_LEAD, weight beat r muxes at S+r-1 and
    // activation beat i at S+i, and logical group h of a tile is first muxed by
    // its lowest row, r = h*CH_PER_FILL. A group's margin therefore grows by
    // CH_PER_FILL-1 per h, so h = 0 is the worst case in both phases and two
    // scalar checks cover the whole table.
    //
    // The one term that is not a fill-walk offset is GRD_SWZ: the §2.2 group
    // remap puts logical group h on the fill read carrying physical bank row
    // h ^ key[SWZ_W-1:SUB_W], which for h = 0 is up to 2^GRP_W - 1 reads LATER
    // than the walk's own index. The guard takes that worst case, so it holds
    // for every operand base rather than for the unpermuted one.
    //
    //   B g0   read at F+1+GRD_SWZ, muxed at S-1
    //                                      margin S - 1 - GRD_FLOP_LAG
    //                                             - GRD_SWZ
    //   A g0   read at F+1+FETCH_PER_TILE+GRD_SWZ, muxed at S
    //                                      margin S - (GRD_FLOP_LAG +
    //                                                  FETCH_PER_TILE +
    //                                                  GRD_SWZ)
    //
    // A negative minimum means some beat needs the bypass. Both are >= 0 at the
    // shipped geometry and the A group-0 margin is 1 — thin enough that this is
    // a guard and not a comment. Note it is the fill LENGTH that carries the
    // margin: with the lookahead clamp inactive, S = F + FILL_READS + 1 and the
    // A group-0 margin reduces to FETCH_PER_TILE - 2 - GRD_SWZ.
    localparam int GRD_FLOP_LAG = 3;
    localparam int GRD_S        = 1 + LEAD_IDX_I + RD_LEAD;
    localparam int GRD_SWZ      = (1 << GRP_W) - 1;

    localparam int GRD_M_B     = GRD_S - 1 - GRD_FLOP_LAG - GRD_SWZ;
    localparam int GRD_M_A     = GRD_S - (GRD_FLOP_LAG + FETCH_PER_TILE
                                          + GRD_SWZ);

    localparam int GRD_MARGIN  = (GRD_M_B < GRD_M_A) ? GRD_M_B : GRD_M_A;

    // The static assert is an instance of a module that does not exist, so a
    // violated guard fails elaboration with the assertion's NAME as the tool
    // diagnostic. The idiom is chosen empirically, the way the whole
    // synthesizable subset is (rtl_coding_standard.md § The subset is pinned
    // empirically): an elaboration $error is rejected as a SYNTAX error by
    // Quartus even when the guard holds, and every silent-arithmetic trick
    // (negative width, zero replication, division by zero) is accepted by at
    // least one frontend. A missing module is legal in all three when the
    // branch is not taken and fatal in both AUTHORITIES when it is — Verilator
    // MODMISSING, Quartus error 12006. The yosys smoke is a read_verilog PARSE
    // and does not resolve instances, so it is inert here, which is within its
    // stated role.
    generate
    if (GRD_MARGIN < 0) begin : g_rdw_guard
        tensor_stage_read_out_window_requires_bypass u_static_assert ();
    end
    endgenerate

    // ---- array-facing read-out: INDEX CAPTURE stage (cycle X) --------------
    // The port's own address registers. w_rd_* / a_rd_* arrive combinationally
    // — the synchronous-RAM ren/raddr shape — and are consumed by NOTHING ELSE
    // in this unit, so the cross-module leg out of tensor_seq's beat counters
    // and slot mux ends in a flop and the SELECT cone below starts from
    // registers on both of its sides. That is the whole point of the third
    // read-out stage; see the header.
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

    // ---- array-facing read-out: SELECT stage (cycle X+1) -------------------
    // Pure index decode off the captured address, and NOTHING ELSE. The buffer
    // holds tile rows in LOGICAL order (the §2.2 un-permutation happens on the
    // fill write path, above), so this stage carries no key, no XOR, no
    // forwarding compare and no dependence on anything outside its own two
    // registers. That is the whole cone that terminates in w_rd_sel_q, and
    // keeping it this thin is the point of both the capture stage ahead of it
    // and the empty read-during-write window proved in the header.
    logic [SLOTS*DIM-1:0]   w_rd_sel_q;
    logic [SLOTS*DIM-1:0]   a_rd_sel_q;
    logic                   w_rd_en1_q;
    logic                   a_rd_en1_q;

    logic [SLOTS*DIM-1:0]   w_sel_oh;
    logic [SLOTS*DIM-1:0]   a_sel_oh;
`ifdef MUT_SELECT_ON_PORT_WIRES
    always_comb begin
        w_sel_oh = '0;
        a_sel_oh = '0;
        w_sel_oh[{w_rd_slot, w_rd_row}] = 1'b1;
        a_sel_oh[{a_rd_slot, a_rd_row}] = 1'b1;
    end
`else
    always_comb begin
        w_sel_oh = '0;
        a_sel_oh = '0;
        w_sel_oh[{w_rd_slot_q, w_rd_row_q}] = 1'b1;
        a_sel_oh[{a_rd_slot_q, a_rd_row_q}] = 1'b1;
    end
`endif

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

    // ---- array-facing read-out: MUX stage (cycle X+2) ----------------------
    // Flat one-hot AND-OR straight off the select flops and the buffer, with
    // nothing folded in beside it: the SMEM return bus is not a source here,
    // because no operand beat is ever muxed on the cycle its row is still on
    // that bus (the header's window table). The §2.2 key does not appear on the
    // read side at all — it is spent entirely on the fill write crossbar.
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
