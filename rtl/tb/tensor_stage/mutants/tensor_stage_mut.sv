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
// Outside the mutation points the body follows the unit's, and with no define
// set it is behaviorally the unit — so a mutation arm differs from the real
// thing in one place only, and the scenario that fails names the clause that
// broke rather than "something about this file is different". The no-define
// build is registered as its own CTest for exactly that reason.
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
//   MUT_REUSE_FETCHES_A  An A-operand reuse hit still runs the activation
//                        phase. The DATA is right (it refetches the same tile),
//                        so nothing about the read-out can see it; only the
//                        fill's length, its address stream, and the cycle the
//                        start gate opens on can.
//   MUT_SWIZZLE_IDENTITY The read-out un-permutation reduced to the key-0
//                        identity, which is CORRECT for a tile whose section
//                        2.2 key is 0 — so a test that placed all its tiles at
//                        one base would pass. Only sweeping the key catches it.
//   MUT_NO_KEY_FORWARD   The swizzle-key forward on a fill-start cycle removed.
//                        It matters for exactly one index in the whole
//                        schedule: a reuse fill's weight beat 0, which is
//                        indexed on the fill's own start cycle, before the
//                        per-slot key register has been written.
//   MUT_READY_EARLY      The start gate opens one cycle before the fill's last
//                        read retires, so the array would be handed a tile row
//                        that is not in the buffer yet. The functional oracle
//                        upstream would still hand the array the right values,
//                        which is why the negative-space cycle check on
//                        str_ready — not a data comparison — is what catches
//                        it.
//   MUT_LOOKAHEAD_ONE    str_ready_next2 narrowed to a ONE-cycle lookahead (the
//                        shape a single-cycle read-out would need). A sequencer
//                        leading on it would index beat 0 one cycle late and
//                        miss the pinned ready_cycle on every reuse fill.
//   MUT_NO_BYPASS        The read-during-write forwarding path deleted. Only
//                        the reuse fill's first weight row has zero margin
//                        against it, so it is invisible on a cold fill.
//   MUT_FILL_DURING_BURST
//                        The TMEMLD non-overlap rule dropped: a staging fill
//                        may start while a TMEMLD's burst is still owed, which
//                        would put two full-bandwidth readers on the same
//                        ports with nothing arbitrating between them.
//   MUT_NO_HEAD_BYPASS   The admit queue's head bypass removed, so an op
//                        admitted into an empty queue is presented one cycle
//                        late. It costs a TMEMZ its accept+2 path and nothing
//                        else, so only a check that pins the presentation to
//                        the admit cycle sees it.
//   MUT_ACQUIRE_NO_FREEZE
//                        The combinational acquire wire no longer folds the
//                        global freeze, so a frozen cycle claims the
//                        scratchpad read ports out from under a
//                        SharedMemoryUnit that is itself frozen.
module tensor_stage_mut #(
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2.
    parameter int unsigned SLOTS       = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Systolic array dimension: spec §4.6.1's tensor_array_dim.
    parameter int unsigned DIM         = tensor_pkg::TENSOR_ARRAY_DIM,
    // Scratchpad banks: spec §5.7's shared_mem_banks.
    parameter int unsigned BANKS       = tensor_pkg::SMEM_BANKS,
    // Admitted-but-not-started capacity (see the header's sizing note).
    parameter int unsigned ADMIT_DEPTH = 8,
    // A-operand reuse: spec §4.6.1's tensor_stage_a_reuse. 0 disables the
    // compare, so every fill fetches both tiles.
    parameter int unsigned A_REUSE     = 1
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
    // candidate. str_ready is the start gate; str_ready_next2 is it TWO cycles
    // early, for the read-index lead the two-cycle read-out requires.
    output logic                                    str_valid,
    output tensor_pkg::tensor_cmd_t                 str_cmd,
    output logic [$clog2(SLOTS)-1:0]                str_w_slot,
    output logic [$clog2(SLOTS)-1:0]                str_a_slot,
    output logic                                    str_uses_slot,
    output logic                                    str_ready,
    output logic                                    str_ready_next2,

    // Array-facing read-out address in (COMBINATIONAL forward: the
    // synchronous-RAM read-port shape, prim_ram_sdp's ren/raddr — the port
    // registers them into its SELECT stage at the end of this cycle. See the
    // header for why this one edge is not registered upstream).
    input  logic                                    w_rd_en,
    input  logic [$clog2(SLOTS)-1:0]                w_rd_slot,
    input  logic [$clog2(DIM)-1:0]                  w_rd_row,
    input  logic                                    a_rd_en,
    input  logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    input  logic [$clog2(DIM)-1:0]                  a_rd_row,

    // Array-facing read-out data out (REGISTERED forward, TWO-cycle read
    // latency): the 128-bit LOGICAL tile row, §2.2 row swizzle undone.
    output logic                                    w_rd_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_rd_data_q,
    output logic                                    a_rd_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_rd_data_q,

    // Scratchpad read port out (address/enable combinational out of registered
    // fill state — the RAM address-port shape; the banks register them). One
    // aligned bank row per cycle, in the pinned fill order, or a TMEMLD's
    // single full-bandwidth burst.
    output logic                                    smem_rd_en,
    output logic [tensor_pkg::SMEM_ADDR_W-1:0]      smem_rd_addr,

    // Scratchpad read data in (REGISTERED forward: the addressed bank row, one
    // cycle after its address). burst_data_valid_q qualifies it as a TMEMLD
    // burst row for the cluster to route to TMEM; a fill row is consumed here.
    input  logic [BANKS*32-1:0]                     smem_rd_data_q,
    output logic                                    burst_data_valid_q,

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

    // Backward control in (COMBINATIONAL: producer = the global
    // writeback-stall freeze, consumer = every register in this unit).
    input  logic                                    stall
);

    localparam int CMD_W       = tensor_pkg::TENSOR_CMD_W;
    localparam int ADDR_W      = tensor_pkg::SMEM_ADDR_W;
    localparam int ACT_W       = tensor_pkg::TENSOR_ACT_W;

    localparam int SLOTS_I     = SLOTS;
    localparam int DIM_I       = DIM;
    localparam int SLOT_W      = $clog2(SLOTS);
    localparam int ROW_W       = $clog2(DIM);
    localparam int CHUNK_W     = DIM * ACT_W;             // 128: one tile row
    localparam int ROW_BYTES   = BANKS * 4;               // 128
    localparam int ROW_SH      = $clog2(ROW_BYTES);       // 7
    localparam int ROWSEL_W    = ADDR_W - ROW_SH;         // 8
    localparam int CH_PER_FILL = ROW_BYTES / DIM;         // 8 tile rows/fetch
    localparam int SUB_W       = $clog2(CH_PER_FILL);     // 3
    localparam int FETCH_PER_TILE = (DIM * DIM) / ROW_BYTES;  // 2
    localparam int HALF_W      = $clog2(FETCH_PER_TILE);  // 1
    localparam int IDX_W       = HALF_W + 1;              // 2: fill read index
    localparam int SWZ_W       = 3;                       // §2.2 key width
    localparam int SWZ_SH      = 8;                       // T = (base >> 8) & 7
    localparam int CNT_W       = $clog2(SLOTS + 1);
    localparam int STRM_W      = $clog2(DIM);
    localparam int ENTRY_W     = CMD_W + 2 * SLOT_W + 1;

    // Sized constants are formed through an int localparam and a part-select:
    // a bare `(SLOTS - 1)` is a 32-bit expression and truncating it silently is
    // exactly the width sloppiness the lint gate exists to catch.
    localparam int SLOT_LAST_I = SLOTS - 1;
    localparam int IDX_LAST_R_I = FETCH_PER_TILE - 1;
    localparam int IDX_LAST_F_I = 2 * FETCH_PER_TILE - 1;
    localparam int STRM_LAST_I  = DIM - 1;

    localparam logic [SLOT_W-1:0] SLOT_ONE  = {{(SLOT_W-1){1'b0}}, 1'b1};
    localparam logic [SLOT_W-1:0] SLOT_LAST = SLOT_LAST_I[SLOT_W-1:0];
    localparam logic [CNT_W-1:0]  CNT_ONE   = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0]  CNT_SLOTS = SLOTS[CNT_W-1:0];
    localparam logic [IDX_W-1:0]  IDX_ONE   = {{(IDX_W-1){1'b0}}, 1'b1};
    localparam logic [IDX_W-1:0]  IDX_LAST_REUSE = IDX_LAST_R_I[IDX_W-1:0];
    localparam logic [IDX_W-1:0]  IDX_LAST_FULL  = IDX_LAST_F_I[IDX_W-1:0];
    localparam logic [STRM_W-1:0] STRM_ONE  = {{(STRM_W-1){1'b0}}, 1'b1};
    localparam logic [STRM_W-1:0] STRM_LAST = STRM_LAST_I[STRM_W-1:0];

    logic tick_en;
    assign tick_en = !stall;

    // ---- storage -----------------------------------------------------------
    // SLOTS x 2 tiles x DIM rows x CHUNK_W bits of fabric registers (8 Kb at
    // the defaults). Indexed by PHYSICAL chunk, i.e. the order the tile sits in
    // scratchpad; the §2.2 swizzle is undone at read-out, off the fill path.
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
    logic [SWZ_W-1:0]  w_swz_q [SLOTS];
    logic [SWZ_W-1:0]  a_swz_q [SLOTS];
    logic [SLOT_W-1:0] w_alloc_q;
    logic [SLOT_W-1:0] a_alloc_q;

    logic [CNT_W-1:0] slots_in_use;
    always_comb begin
        slots_in_use = '0;
        for (int unsigned i = 0; i < SLOTS_I; i++) begin
            if (slot_busy_q[i]) begin
                slots_in_use = slots_in_use + CNT_ONE;
            end
        end
    end

    // ---- resident activation tile (the A-reuse compare) --------------------
    logic              a_res_valid_q;
    logic [ADDR_W-1:0] a_res_base_q;
    logic [SLOT_W-1:0] a_res_slot_q;

    logic is_tmma;
    logic is_tmemld;
    assign is_tmma   = (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMMA);
    assign is_tmemld = (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMEMLD);

    logic a_hit;
    assign a_hit = (A_REUSE != 0) && a_res_valid_q &&
                   (a_res_base_q == seq_cmd_q.a_base);

    logic [SLOT_W-1:0] new_a_slot;
    assign new_a_slot = a_hit ? a_res_slot_q : a_alloc_q;

    // ---- admit queue -------------------------------------------------------
    logic               aq_head_valid_q;
    logic [ENTRY_W-1:0] aq_head_data_q;
    logic               aq_full_q;

    tensor_pkg::tensor_cmd_t aq_cmd;
    logic [SLOT_W-1:0]       aq_w_slot;
    logic [SLOT_W-1:0]       aq_a_slot;
    logic                    aq_uses_slot;
    assign aq_cmd       = aq_head_data_q[CMD_W-1:0];
    assign aq_w_slot    = aq_head_data_q[CMD_W +: SLOT_W];
    assign aq_a_slot    = aq_head_data_q[CMD_W+SLOT_W +: SLOT_W];
    assign aq_uses_slot = aq_head_data_q[CMD_W+2*SLOT_W];

    // ---- fill state --------------------------------------------------------
    logic              fill_active_q;   // fill cycles after the first
    logic [IDX_W-1:0]  fill_cnt_q;
    logic [SLOT_W-1:0] fill_wslot_q;
    logic [SLOT_W-1:0] fill_aslot_q;
    logic              fill_reuse_q;
    logic [ADDR_W-1:0] fill_a_base_q;
    logic [ADDR_W-1:0] fill_b_base_q;
    logic              tmemld_pending_q;

    // Startability, mirroring compute_stage_fill_startable(): an op waiting at
    // the arrival head, the previous fill's last read retired, no TMEMLD burst
    // still owed on the same read ports, and — for an op that uses the buffer
    // — a free pair slot. The two capacity terms are RTL-only and never fire
    // in a correctly sized cluster (see the header's ADMIT_DEPTH note).
    logic fill_startable;
    assign fill_startable = seq_valid_q
                         && !fill_active_q
`ifndef MUT_FILL_DURING_BURST
                         && !tmemld_pending_q
`else
                         // Sink for the register this arm stops consuming, so
                         // the mutant fails lint for no reason but its defect.
                         && (tmemld_pending_q | 1'b1)
`endif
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
`ifdef MUT_NO_HEAD_BYPASS
    assign admit_bypass = 1'b0;
`else
    assign admit_bypass = admit_fire && !aq_head_valid_q;
`endif
    assign aq_push      = admit_fire && !(admit_bypass && str_take_fire);
    assign aq_pop       = str_take_fire && aq_head_valid_q;

    assign str_valid     = aq_head_valid_q || admit_bypass;
    assign str_cmd       = aq_head_valid_q ? aq_cmd       : seq_cmd_q;
    assign str_w_slot    = aq_head_valid_q ? aq_w_slot    : w_alloc_q;
    assign str_a_slot    = aq_head_valid_q ? aq_a_slot    : new_a_slot;
    assign str_uses_slot = aq_head_valid_q ? aq_uses_slot : is_tmma;
    assign str_ready     = !str_uses_slot || slot_ready_q[str_w_slot];

    logic [ENTRY_W-1:0] aq_push_data;
    assign aq_push_data = {is_tmma, new_a_slot, w_alloc_q, seq_cmd_q};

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
        .stall       (stall)
    );

    // ---- fill address generator -------------------------------------------
    logic fill_start;
    logic fill_run;
    assign fill_start = admit_fire && is_tmma;
    assign fill_run   = fill_start || fill_active_q;

    logic [IDX_W-1:0]  fill_idx;
    logic              fill_reuse_cur;
    logic [IDX_W-1:0]  fill_last_idx;
    logic              fill_last;
    assign fill_idx       = fill_start ? '0 : fill_cnt_q;
    assign fill_reuse_cur = fill_start ? a_hit : fill_reuse_q;
`ifdef MUT_REUSE_FETCHES_A
    // Sinks for the two things this arm stops consuming; without them the
    // mutant would fail lint for a reason unrelated to the defect it injects.
    /* verilator lint_off UNUSEDSIGNAL */
    logic mut_unused_reuse;
    assign mut_unused_reuse = fill_reuse_cur | (IDX_LAST_REUSE == '0);
    /* verilator lint_on UNUSEDSIGNAL */
    assign fill_last_idx  = IDX_LAST_FULL;
`else
    assign fill_last_idx  = fill_reuse_cur ? IDX_LAST_REUSE : IDX_LAST_FULL;
`endif
    assign fill_last      = fill_run && (fill_idx == fill_last_idx);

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

    logic [SLOT_W-1:0] fill_wslot_cur;
    logic [SLOT_W-1:0] fill_aslot_cur;
    logic [ADDR_W-1:0] fill_a_base_cur;
    logic [ADDR_W-1:0] fill_b_base_cur;
    assign fill_wslot_cur  = fill_start ? w_alloc_q       : fill_wslot_q;
    assign fill_aslot_cur  = fill_start ? new_a_slot      : fill_aslot_q;
    assign fill_a_base_cur = fill_start ? seq_cmd_q.a_base : fill_a_base_q;
    assign fill_b_base_cur = fill_start ? seq_cmd_q.b_base : fill_b_base_q;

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
    assign fill_tile_base = fill_is_a ? fill_a_base_cur : fill_b_base_cur;
    assign fill_row_sel   = fill_tile_base[ADDR_W-1:ROW_SH]
                          + {{(ROWSEL_W-HALF_W){1'b0}}, fill_half};
    assign fill_addr      = {fill_row_sel, {ROW_SH{1'b0}}};

    // ---- TMEMLD burst ------------------------------------------------------
    logic burst_fire;
    assign burst_fire = str_take_fire && str_valid &&
                        (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD);

    // A fill and a burst are structurally exclusive (see the header), so no
    // arbitration exists here — only a mux.
    assign smem_rd_en   = tick_en && (fill_run || burst_fire);
    assign smem_rd_addr = fill_run ? fill_addr : str_cmd.a_base;

    // ---- ownership request / grant (spec §5.7) -----------------------------
    // (a) a TMEMLD that is next to start, through and including its burst
    //     cycle; (b) a fill in progress; (c) a fill that could start this
    //     cycle but for the grant.
    logic                   nxt_valid;
    tensor_pkg::tensor_op_e nxt_op;
    assign nxt_valid = aq_head_valid_q || seq_valid_q;
    assign nxt_op    = aq_head_valid_q ? aq_cmd.op : seq_cmd_q.op;

    logic needs_smem;
    assign needs_smem = (nxt_valid &&
                         (nxt_op == tensor_pkg::TENSOR_OP_TMEMLD))
                     || fill_active_q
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
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fill_active_q    <= 1'b0;
            fill_cnt_q       <= '0;
            tmemld_pending_q <= 1'b0;
        end else if (tick_en) begin
            if (fill_start) begin
                fill_active_q <= (fill_last_idx != '0);
                fill_cnt_q    <= IDX_ONE;
            end else if (fill_active_q) begin
                fill_cnt_q <= fill_cnt_q + IDX_ONE;
                if (fill_last) begin
                    fill_active_q <= 1'b0;
                end
            end
            // At most one TMEMLD is ever outstanding here: admitting one blocks
            // every subsequent admit until its burst is taken, so the set and
            // clear arms below cannot both fire in one cycle.
            if (aq_push && is_tmemld) begin
                tmemld_pending_q <= 1'b1;
            end else if (burst_fire) begin
                tmemld_pending_q <= 1'b0;
            end
        end
    end

    // no-reset: the fill descriptor is only consumed while fill_active_q
    // (reset) is set, or on the fill's first cycle, where every field is taken
    // from seq_cmd_q instead.
    always_ff @(posedge clk) begin
        if (tick_en && fill_start) begin
            fill_wslot_q  <= w_alloc_q;
            fill_aslot_q  <= new_a_slot;
            fill_reuse_q  <= a_hit;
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
            fill_wr_slot_q <= fill_is_a ? fill_aslot_cur : fill_wslot_cur;
            fill_wr_is_a_q <= fill_is_a;
            fill_wr_half_q <= fill_half;
        end
    end

    genvar gs;
    genvar gc;
    generate
    for (gs = 0; gs < SLOTS_I; gs++) begin : g_slot
        localparam int                SI   = gs;
        localparam logic [SLOT_W-1:0] SIDX = SI[SLOT_W-1:0];

        // no-reset: w_swz_q[gs] / a_swz_q[gs] are only consumed through a read
        // port aimed at a slot the fill scheduler has loaded, which cannot
        // happen before the fill that writes them.
        always_ff @(posedge clk) begin
            if (tick_en && fill_start && (w_alloc_q == SIDX)) begin
                w_swz_q[gs] <= seq_cmd_q.b_base[SWZ_SH+SWZ_W-1:SWZ_SH];
            end
        end
        always_ff @(posedge clk) begin
            if (tick_en && fill_start && !a_hit && (a_alloc_q == SIDX)) begin
                a_swz_q[gs] <= seq_cmd_q.a_base[SWZ_SH+SWZ_W-1:SWZ_SH];
            end
        end

        for (gc = 0; gc < DIM_I; gc++) begin : g_chunk
            localparam int                CI    = gc;
            localparam int                CHALF = CI / CH_PER_FILL;
            localparam int                CSUB  = CI % CH_PER_FILL;
            localparam logic [HALF_W-1:0] CHALF_V = CHALF[HALF_W-1:0];

            logic w_wr_en;
            logic a_wr_en;
            assign w_wr_en = fill_wr_valid_q && !fill_wr_is_a_q
                          && (fill_wr_slot_q == SIDX)
                          && (fill_wr_half_q == CHALF_V);
            assign a_wr_en = fill_wr_valid_q &&  fill_wr_is_a_q
                          && (fill_wr_slot_q == SIDX)
                          && (fill_wr_half_q == CHALF_V);

            // no-reset: a tile row is only read out of a slot whose fill has
            // written it, which slot_ready_q (reset) gates.
            always_ff @(posedge clk) begin
                if (tick_en && w_wr_en) begin
                    wbuf_q[gs][gc] <= fill_chunk[CSUB];
                end
            end
            always_ff @(posedge clk) begin
                if (tick_en && a_wr_en) begin
                    abuf_q[gs][gc] <= fill_chunk[CSUB];
                end
            end
        end
    end
    endgenerate

    // ---- slot lifetime, allocation, A residency ---------------------------
    // A slot is held from the cycle its fill starts until its operand stream
    // ends at S + DIM (the weight run is [S, S+DIM-1] and the activation run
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
            a_alloc_q        <= '0;
            a_res_valid_q    <= 1'b0;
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
            if (fill_start) begin
                slot_busy_q[w_alloc_q]  <= 1'b1;
                slot_ready_q[w_alloc_q] <= 1'b0;
                w_alloc_q <= (w_alloc_q == SLOT_LAST) ? '0
                                                      : (w_alloc_q + SLOT_ONE);
                if (!a_hit) begin
                    a_alloc_q <= (a_alloc_q == SLOT_LAST) ? '0
                                                          : (a_alloc_q + SLOT_ONE);
                end
                a_res_valid_q <= 1'b1;
            end
            // The last fill read retires this cycle, so the operands are
            // resident from the next one — the sim's ready_cycle exactly.
`ifdef MUT_READY_EARLY
            if (fill_run && ((fill_idx + IDX_ONE) == fill_last_idx)) begin
                slot_ready_q[fill_wslot_cur] <= 1'b1;
            end
`else
            if (fill_last) begin
                slot_ready_q[fill_wslot_cur] <= 1'b1;
            end
`endif
            if (str_take_fire && str_uses_slot) begin
                slot_streaming_q[str_w_slot] <= 1'b1;
                stream_cnt_q[str_w_slot]     <= STRM_LAST;
            end
        end
    end

    // no-reset: a_res_base_q / a_res_slot_q are only consumed while
    // a_res_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (tick_en && fill_start) begin
            a_res_base_q <= seq_cmd_q.a_base;
            a_res_slot_q <= new_a_slot;
        end
    end

    // str_ready TWO cycles early: the fill on its PENULTIMATE read this cycle
    // makes its slot resident two cycles hence. The two-cycle read-out obliges
    // the stream sequencer to drive the weight index two cycles ahead of the
    // array beat, so this — not str_ready — is what its start decision leads
    // on. (fill_last is ORed in for the degenerate single-read fill, where the
    // penultimate index would underflow.)
    logic [IDX_W-1:0] fill_penult_idx;
    assign fill_penult_idx = fill_last_idx - IDX_ONE;
`ifdef MUT_LOOKAHEAD_ONE
    /* verilator lint_off UNUSEDSIGNAL */
    logic [IDX_W-1:0] mut_unused_penult;
    assign mut_unused_penult = fill_penult_idx;
    /* verilator lint_on UNUSEDSIGNAL */
    assign str_ready_next2 = str_ready
                          || (str_uses_slot && fill_last &&
                              (fill_wslot_cur == str_w_slot));
`else
    assign str_ready_next2 = str_ready
                          || (str_uses_slot && fill_run &&
                              (fill_wslot_cur == str_w_slot) &&
                              (fill_last || (fill_idx >= fill_penult_idx)));
`endif

    // ---- array-facing read-out: SELECT stage (cycle X) ---------------------
    // The §2.2 un-permutation, applied here and nowhere on the fill path:
    // logical tile row r of the tile at `base` occupies physical chunk
    //     (r & 8) | ((r & 7) ^ T),   T = (base >> 8) & 7
    // — isa.h's tensor_tile_row_addr(), which is the single authority.
    //
    // The key is latched per slot at fill start, i.e. at the END of cycle F —
    // which is the reuse fill's beat-0 index cycle, so the W port forwards it
    // straight off seq_cmd_q on a fill-start cycle aimed at the slot being
    // allocated. The A port never indexes earlier than S-1 and needs no
    // forward (see the header).
    logic [SWZ_W-1:0] w_key;
    logic [SWZ_W-1:0] a_key;
`ifdef MUT_NO_KEY_FORWARD
    assign w_key = w_swz_q[w_rd_slot];
`else
    assign w_key = (fill_start && (w_alloc_q == w_rd_slot))
                 ? seq_cmd_q.b_base[SWZ_SH+SWZ_W-1:SWZ_SH]
                 : w_swz_q[w_rd_slot];
`endif
    assign a_key = a_swz_q[a_rd_slot];

    logic [ROW_W-1:0] w_sel;
    logic [ROW_W-1:0] a_sel;
`ifdef MUT_SWIZZLE_IDENTITY
    /* verilator lint_off UNUSEDSIGNAL */
    logic [SWZ_W-1:0] mut_unused_key;
    assign mut_unused_key = w_key ^ a_key;
    /* verilator lint_on UNUSEDSIGNAL */
    assign w_sel = w_rd_row;
    assign a_sel = a_rd_row;
`else
    assign w_sel = {w_rd_row[ROW_W-1], w_rd_row[SWZ_W-1:0] ^ w_key};
    assign a_sel = {a_rd_row[ROW_W-1], a_rd_row[SWZ_W-1:0] ^ a_key};
`endif

    // Read-during-write forwarding, qualified HERE so the MUX cycle carries no
    // compare. The fill read presented this cycle is the bank row that will be
    // on smem_rd_data_q during the mux cycle, so the hit test runs against the
    // in-flight fill descriptor, not the registered one. Without this a reuse
    // fill's first weight row would miss its beat by one cycle (see the
    // header's timing table).
    logic [SLOT_W-1:0] fill_tgt_slot;
    assign fill_tgt_slot = fill_is_a ? fill_aslot_cur : fill_wslot_cur;

    logic w_byp;
    logic a_byp;
`ifdef MUT_NO_BYPASS
    /* verilator lint_off UNUSEDSIGNAL */
    logic [SLOT_W-1:0] mut_unused_tgt;
    assign mut_unused_tgt = fill_tgt_slot;
    /* verilator lint_on UNUSEDSIGNAL */
    assign w_byp = 1'b0;
    assign a_byp = 1'b0;
`else
    assign w_byp = fill_run && !fill_is_a
                && (fill_tgt_slot == w_rd_slot)
                && (fill_half == w_sel[ROW_W-1:SUB_W]);
    assign a_byp = fill_run &&  fill_is_a
                && (fill_tgt_slot == a_rd_slot)
                && (fill_half == a_sel[ROW_W-1:SUB_W]);
`endif

    // One-hot over {slot, physical chunk} for the buffer, and over the
    // incoming bank row's chunks for the bypass. Exactly one bit across the
    // two vectors is ever set, which is what makes the MUX cycle a flat AND-OR
    // with no decode in it.
    logic [SLOTS*DIM-1:0]     w_rd_sel_q;
    logic [SLOTS*DIM-1:0]     a_rd_sel_q;
    logic [CH_PER_FILL-1:0]   w_rd_byp_q;
    logic [CH_PER_FILL-1:0]   a_rd_byp_q;
    logic                     w_rd_en1_q;
    logic                     a_rd_en1_q;

    logic [SLOTS*DIM-1:0]   w_sel_oh;
    logic [SLOTS*DIM-1:0]   a_sel_oh;
    logic [CH_PER_FILL-1:0] w_byp_oh;
    logic [CH_PER_FILL-1:0] a_byp_oh;
    always_comb begin
        w_sel_oh = '0;
        a_sel_oh = '0;
        w_byp_oh = '0;
        a_byp_oh = '0;
        if (w_byp) begin
            w_byp_oh[w_sel[SUB_W-1:0]] = 1'b1;
        end else begin
            w_sel_oh[{w_rd_slot, w_sel}] = 1'b1;
        end
        if (a_byp) begin
            a_byp_oh[a_sel[SUB_W-1:0]] = 1'b1;
        end else begin
            a_sel_oh[{a_rd_slot, a_sel}] = 1'b1;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w_rd_en1_q         <= 1'b0;
            a_rd_en1_q         <= 1'b0;
            w_rd_valid_q       <= 1'b0;
            a_rd_valid_q       <= 1'b0;
            burst_data_valid_q <= 1'b0;
        end else if (tick_en) begin
            w_rd_en1_q         <= w_rd_en;
            a_rd_en1_q         <= a_rd_en;
            w_rd_valid_q       <= w_rd_en1_q;
            a_rd_valid_q       <= a_rd_en1_q;
            burst_data_valid_q <= burst_fire;
        end
    end

    // no-reset: the select vectors are only consumed while the matching
    // *_rd_en1_q (reset) is set, and that bit is set only by the cycle that
    // loaded them.
    always_ff @(posedge clk) begin
        if (tick_en && w_rd_en) begin
            w_rd_sel_q <= w_sel_oh;
            w_rd_byp_q <= w_byp_oh;
        end
    end
    always_ff @(posedge clk) begin
        if (tick_en && a_rd_en) begin
            a_rd_sel_q <= a_sel_oh;
            a_rd_byp_q <= a_byp_oh;
        end
    end

    // ---- array-facing read-out: MUX stage (cycle X+1) ----------------------
    // Flat one-hot AND-OR straight off the select flops: no decode, no
    // compare, no XOR on this path.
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
        for (int unsigned j = 0; j < CH_PER_FILL; j++) begin
            w_rd_mux = w_rd_mux | ({CHUNK_W{w_rd_byp_q[j]}} & fill_chunk[j]);
            a_rd_mux = a_rd_mux | ({CHUNK_W{a_rd_byp_q[j]}} & fill_chunk[j]);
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
