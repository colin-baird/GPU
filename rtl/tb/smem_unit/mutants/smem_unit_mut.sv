// smem_unit_mut — DELIBERATELY BROKEN copies of rtl/core/smem_unit.sv,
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
// its `else arm and diffs the result against the unit, so a campaign that edits
// the unit without regenerating this copy goes red instead of leaving vacuous
// gates behind.
//
// Each mutation is written as `ifdef MUT_NAME / <broken> / `else / <original,
// verbatim> / `endif, or as an `ifdef with no `else where it only ADDS code.
// The guard refuses any other shape.
//
//   MUT_POP_GATE_NO_STRM_ACQUIRE
//                        The load pop gate drops the COMBINATIONAL acquire term
//                        and reads the committed grant alone. Every steady-state
//                        window still behaves; only the one-cycle acquisition
//                        race spec §5.7 names is lost — on the cycle the
//                        streamer stages its grant, a SHLD pops into the read
//                        ports the streamer has just won.
//   MUT_POP_GATE_NO_ENG_ACQUIRE
//                        The mirror on the store side: the SHST pop gate reads
//                        the engine's committed grant without its acquire wire.
//   MUT_STRM_BUSY_DROPS_HELD
//                        strm_port_busy_q falls when the drain ends rather than
//                        when the arbiter takes the result, so the streamer may
//                        acquire the read ports while a drained SHLD result is
//                        still held — the "including a drained result still held
//                        for the arbiter" clause of the predicate, deleted.
//   MUT_PORT_BUSY_REGISTERED
//                        strm_port_busy_q is REGISTERED rather than the
//                        zero-logic function of committed state the header
//                        declares it to be. The predicate carries the right
//                        answer one cycle late, which is a cycle the sim's
//                        current_stream_port_busy() does not have — so a
//                        requester polls a free port during the first cycle of
//                        an occupancy and during the cycle after a take.
//   MUT_DRAIN_DONE_EARLY
//                        The access is declared done off the ELECTION rather
//                        than off its capture, one cycle early: the occupancy
//                        becomes d instead of shared_mem_bram_latency_cycles + d
//                        and every downstream edge slides with it.
//   MUT_X0_PRESENTS_WB   The x0 drop is deleted: a SHLD to x0 presents a
//                        writeback and holds the port until someone takes it,
//                        instead of completing the access silently.
//   MUT_OOB_NO_CLAMP     spec §5.7's clamp-tolerant no-fault path removed at
//                        both ends: the drain cell's per-bank range verdict is
//                        dropped from the bank-enable terms, so an out-of-range
//                        lane's bank access is no longer suppressed (its store
//                        lands on the word it aliases), and the capture stage
//                        stops forcing its result slot to zero (it reads that
//                        aliased word back). Both halves carry the same define
//                        because either alone leaves the other end of the path
//                        still masking, and the clause is one rule.
//   MUT_WB_CLEARS_WITHOUT_TAKE
//                        The loser-holds mechanic deleted: the result buffer
//                        clears after one cycle whether or not the arbiter took
//                        it, so a completion that loses to the gather buffer is
//                        dropped instead of re-presented.
//   MUT_QUIESCENT_IGNORES_DRAIN
//                        store_path_quiescent_q watches the queue alone, so a
//                        SHST already mid-drain reads as quiescent — precisely
//                        the window the §5.7 BARRIER-release obligation exists
//                        to cover.
//   MUT_RESIDUAL_ALL_ONES
//                        The residual is seeded all-ones instead of from the
//                        active mask, so inactive lanes (§2.6) carrying stale
//                        addresses are serviced: they inflate the conflict
//                        degree and their result slots stop reading zero.
//   MUT_STORE_DATA_LOWEST_LANE
//                        The crossbar's store-direction select — the hi_lane
//                        priority encode — sweeps descending, so each bank is
//                        steered to the LOWEST-indexed merged lane rather than
//                        the highest. Every merged lane addresses the same
//                        location, so the step count, the routing and the
//                        timing are all unchanged — only the value stored
//                        differs, and only against a functional model that
//                        applies a warp's stores in ascending lane order.
module smem_unit_mut (
    input  logic                                              clk,
    input  logic                                              rst_n,

    // ---- SIMT push edge (REGISTERED forward: the AGU's flop outputs) -------
    // fifo_push while fifo_full_q is ILLEGAL (the fifo_reg contract, carried
    // up unguarded). fifo_size_q is the scheduler's occupancy gate.
    input  logic                                              fifo_push,
    input  smem_pkg::smem_fifo_entry_t                        fifo_entry,
    output logic                                              fifo_full_q,
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1)-1:0]         fifo_size_q,

    // ---- writeback edge out (REGISTERED forward, loser-holds) --------------
    // A completed SHLD (dest != 0) presents here and HOLDS until wb_take. The
    // warp/dest/data lines are qualified by wb_valid_q.
    output logic                                              wb_valid_q,
    output logic [smem_pkg::WARP_W-1:0]                       wb_warp_q,
    output logic [smem_pkg::DEST_W-1:0]                       wb_dest_q,
    output logic [smem_pkg::LANES*smem_pkg::WORD_W-1:0]       wb_data_q,

    // Backward control in (COMBINATIONAL: producer = the writeback arbiter,
    // consumer = this unit). A pure-read consume, legal on any cycle including
    // a globally stalled one; illegal while !wb_valid_q.
    input  logic                                              wb_take,

    // ---- tensor-streamer read edge (spec §5.7, row 21(a)) -----------------
    // The exact flip of tensor_stage's scratchpad port group. rd_en/rd_addr are
    // the synchronous-RAM address-port shape (COMBINATIONAL forward, captured
    // by the banks at the end of the cycle); rd_data_q is the addressed bank
    // row one cycle later, straight off the bank array with no logic in between.
    // UNUSEDSIGNAL waiver: both external address ports name a whole bank ROW,
    // so their low ROW_LSB bits are the within-row offset the row decode
    // deliberately discards.
    input  logic                                              strm_rd_en,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [smem_pkg::ADDR_W-1:0]                       strm_rd_addr,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [smem_pkg::BANK_ROW_BITS-1:0]                strm_rd_data_q,

    // Grant in (REGISTERED forward: the streamer's committed grant register)
    // plus its COMBINATIONAL backward acquire wire; port-busy out (REGISTERED:
    // a zero-logic function of this unit's committed state — see the note
    // above the assignment).
    input  logic                                              strm_owned_q,
    input  logic                                              strm_acquire,
    output logic                                              strm_port_busy_q,

    // ---- copy-engine write edge (spec §5.7, row 25) -----------------------
    // eng_wr_addr is the byte base of one bank-row group; eng_wr_mask carries
    // the per-word valids and eng_wr_data the words, bank b at [b*32 +: 32].
    // Driving these outside the engine's committed grant is ILLEGAL (see the
    // header) — an input contract, not a gate.
    input  logic                                              eng_wr_en,
    // UNUSEDSIGNAL waiver: see strm_rd_addr above — a bank-row-group base.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [smem_pkg::ADDR_W-1:0]                       eng_wr_addr,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic [smem_pkg::BANKS-1:0]                        eng_wr_mask,
    input  logic [smem_pkg::BANK_ROW_BITS-1:0]                eng_wr_data,
    input  logic                                              eng_owned_q,
    input  logic                                              eng_acquire,
    output logic                                              eng_wr_port_busy_q,

    // ---- BARRIER-release visibility (spec §5.7 Synchronization) -----------
    // REGISTERED: no SIMT store is queued or draining toward the banks. The
    // §5.7 RTL note makes barrier release conditional on this; the AND into the
    // release belongs to the scheduler. Deliberately CONSERVATIVE — any queued
    // entry counts as not-quiescent, because the in-order FIFO can hide stores
    // behind a blocked load head.
    output logic                                              store_path_quiescent_q
);

    localparam int LANES      = smem_pkg::LANES;           // 32
    localparam int BANKS      = smem_pkg::BANKS;           // 32
    localparam int WORD_W     = smem_pkg::WORD_W;          // 32
    localparam int WIDX_W     = smem_pkg::WORD_IDX_W;      // 30
    localparam int ROW_W      = smem_pkg::BANK_ROW_W;      // 8
    localparam int SEL_W      = smem_pkg::BANK_SEL_W;      // 5
    localparam int ADDR_W     = smem_pkg::ADDR_W;          // 15
    localparam int WARP_W     = smem_pkg::WARP_W;          // 3
    localparam int DEST_W     = smem_pkg::DEST_W;          // 5
    localparam int FIFO_W     = smem_pkg::FIFO_ENTRY_W;    // 2089
    localparam int FIFO_D     = smem_pkg::FIFO_DEPTH;      // 4

    // Word-index split at the scratchpad boundary: a word is in range iff its
    // bits above WORD_IN_W are all zero (addr < OOB_BYTES).
    localparam int WORD_IN_W  = ADDR_W - 2;                // 13
    localparam int WORD_OOB_W = WIDX_W - WORD_IN_W;        // 17
    // Bank-row field of a scratchpad byte address: addr[ADDR_W-1 -: ROW_W].
    localparam int ROW_LSB    = ADDR_W - ROW_W;            // 7

    // =====================================================================
    // SIMT decoupling FIFO (spec §5.7's second AGU FIFO)
    // =====================================================================
    logic             fifo_pop;
    logic             fifo_head_valid_q;
    logic [FIFO_W-1:0] fifo_head_data_q;
    logic [FIFO_W-1:0] fifo_push_data;

    // UNUSEDSIGNAL waiver: fifo_reg's free-running push counter serves
    // producers that compute in-flight totals; this unit gates on size_q and
    // full_q alone.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [$clog2(FIFO_D+1):0] fifo_pushes_q;
    /* verilator lint_on UNUSEDSIGNAL */

    assign fifo_push_data = fifo_entry;

    fifo_reg #(
        .WIDTH(FIFO_W),
        .DEPTH(FIFO_D)
    ) u_simt_fifo (
        .clk         (clk),
        .rst_n       (rst_n),
        .push        (fifo_push),
        .push_data   (fifo_push_data),
        .head_valid_q(fifo_head_valid_q),
        .head_data_q (fifo_head_data_q),
        .full_q      (fifo_full_q),
        .size_q      (fifo_size_q),
        .pushes_q    (fifo_pushes_q),
        .pop         (fifo_pop),
        // The freeze exemption in one line: this unit has no tick enable, so
        // the queue it owns has none either.
        .stall       (1'b0)
    );

    // UNUSEDSIGNAL waiver: the low two bits of each lane address are the
    // sub-word offset spec §5.7 masks away — head_lane_word slices from bit 2.
    /* verilator lint_off UNUSEDSIGNAL */
    smem_pkg::smem_fifo_entry_t head_entry;
    /* verilator lint_on UNUSEDSIGNAL */
    assign head_entry = fifo_head_data_q;

    // Lane word indices of the head entry: addr[31:2], the masking made
    // structural.
    logic [LANES*WIDX_W-1:0] head_lane_word;

    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gl;
    genvar gb;
    generate
    for (gl = 0; gl < LANES; gl++) begin : g_head_word
        assign head_lane_word[gl*WIDX_W +: WIDX_W] =
            head_entry.lane_addr[gl*WORD_W + 2 +: WIDX_W];
    end
    endgenerate

    // =====================================================================
    // Pop gate (spec §5.7's two ownership windows)
    // =====================================================================
    logic busy_q;
    logic pop_allowed;

`ifdef MUT_POP_GATE_NO_STRM_ACQUIRE
    assign pop_allowed = head_entry.is_load ? !(strm_owned_q)
                                            : !(eng_owned_q  || eng_acquire);
`elsif MUT_POP_GATE_NO_ENG_ACQUIRE
    assign pop_allowed = head_entry.is_load ? !(strm_owned_q || strm_acquire)
                                            : !(eng_owned_q);
`else
    assign pop_allowed = head_entry.is_load ? !(strm_owned_q || strm_acquire)
                                            : !(eng_owned_q  || eng_acquire);
`endif
    assign fifo_pop    = fifo_head_valid_q && !busy_q && pop_allowed;

    // =====================================================================
    // Pending access (the single in-flight entry)
    // =====================================================================
    logic                    pend_is_load_q;
    logic [WARP_W-1:0]       pend_warp_q;
    logic [DEST_W-1:0]       pend_dest_q;
    logic [LANES*WIDX_W-1:0] pend_word_q;
    logic [LANES*WORD_W-1:0] pend_st_q;
    logic [LANES-1:0]        residual_q;

    // Per-lane views of the pending entry, stable for the whole access.
    logic [SEL_W-1:0] lane_bank [LANES];
    logic [LANES-1:0] lane_oob;

    generate
    for (gl = 0; gl < LANES; gl++) begin : g_lane_view
        assign lane_bank[gl] = pend_word_q[gl*WIDX_W +: SEL_W];
        assign lane_oob[gl]  =
            (pend_word_q[gl*WIDX_W + WORD_IN_W +: WORD_OOB_W] != '0);
    end
    endgenerate

    // =====================================================================
    // Drain step (one smem_conflict_drain evaluation per cycle)
    // =====================================================================
    logic [LANES-1:0]       serve;
    logic [BANKS-1:0]       bank_sel;
    logic [BANKS*ROW_W-1:0] drain_row;
    logic [BANKS-1:0]       drain_oob;

    smem_conflict_drain u_drain (
        .residual (residual_q),
        .lane_word(pend_word_q),
        .lane_oob (lane_oob),
        .serve    (serve),
        .bank_sel (bank_sel),
        .bank_row (drain_row),
        .bank_oob (drain_oob)
    );

    // An election runs on every cycle the residual is non-empty. residual_q is
    // non-zero only between the pop edge and the last step, so this needs no
    // busy_q qualifier: it is exactly the drain window t+1 .. t+d.
    logic elect_active;
    assign elect_active = (residual_q != '0);

    // A bank's elected word may be out of range; the bank access is suppressed
    // while the lane still retires (spec §5.7's no-fault path). Every lane
    // merged onto that bank shares the elected word, so the verdict is
    // per-bank, and the drain cell answers it directly off the same one-hot
    // that picks the row — no elected word crosses the boundary to be
    // re-checked here.
    logic [BANKS-1:0] drain_rd_en;
    logic [BANKS-1:0] drain_wr_en;
`ifdef MUT_OOB_NO_CLAMP
    assign drain_rd_en = (elect_active &&  pend_is_load_q)
                       ? bank_sel : '0;
    assign drain_wr_en = (elect_active && !pend_is_load_q)
                       ? bank_sel : '0;
`else
    assign drain_rd_en = (elect_active &&  pend_is_load_q)
                       ? (bank_sel & ~drain_oob) : '0;
    assign drain_wr_en = (elect_active && !pend_is_load_q)
                       ? (bank_sel & ~drain_oob) : '0;
`endif

    // =====================================================================
    // Bank array and its two port muxes
    // =====================================================================
    logic [BANKS-1:0]        bank_rd_en;
    logic [BANKS*ROW_W-1:0]  bank_rd_row;
    logic [BANKS*WORD_W-1:0] bank_rd_data_q;
    logic [BANKS-1:0]        bank_wr_en;
    logic [BANKS*ROW_W-1:0]  bank_wr_row;
    logic [BANKS*WORD_W-1:0] bank_wr_data;

    logic [ROW_W-1:0] strm_row;
    logic [ROW_W-1:0] eng_row;
    assign strm_row = strm_rd_addr[ROW_LSB +: ROW_W];
    assign eng_row  = eng_wr_addr[ROW_LSB +: ROW_W];

    // =====================================================================
    // The shared lane/bank crossbar (see ONE CROSSBAR, TWO DIRECTIONS above)
    // =====================================================================
    // Load direction, live on capture cycles: input k is bank k's registered
    // word, select k is lane k's own bank field, output k is lane k's result
    // slot. Store direction, live on election cycles: input k is lane k's store
    // data, select b is hi_lane[b], output b is bank b's write data.
    //
    // hi_lane[b] is the HIGHEST-indexed lane retiring on bank b this step.
    // Every lane retiring on a bank shares the elected word, so they all
    // address one location and only their data differs: the functional model
    // applies a warp's stores in ASCENDING lane order, so the last write
    // standing is the highest-indexed merged lane's. The ascending sweep below
    // names exactly that lane — a priority encode over 1-bit terms, not a data
    // mux. A bank with no retiring lane keeps hi_lane 0 and is never enabled
    // (drain_wr_en masks on bank_sel), so its crossbar output is unread.
    logic [SEL_W-1:0] hi_lane [BANKS];
    always_comb begin
        for (int b = 0; b < BANKS; b++) begin
            hi_lane[b] = '0;
`ifdef MUT_STORE_DATA_LOWEST_LANE
            for (int i = LANES - 1; i >= 0; i--) begin
`else
            for (int i = 0; i < LANES; i++) begin
`endif
                if (serve[i] && (lane_bank[i] == b[SEL_W-1:0])) begin
                    hi_lane[b] = i[SEL_W-1:0];
                end
            end
        end
    end

    // The crossbar is square, so a lane id and a bank id must be the same
    // thing. Static assert idiom: an instance of a module that does not exist,
    // so a violated guard fails elaboration under the assertion's NAME
    // (Verilator MODMISSING, Quartus error 12006) and costs nothing when it
    // holds.
    generate
    if (LANES != BANKS) begin : g_xbar_guard
        smem_unit_lanes_and_banks_must_be_equal u_static_assert ();
    end
    endgenerate

    logic [WORD_W-1:0] xbar_in  [BANKS];
    logic [SEL_W-1:0]  xbar_sel [BANKS];
    logic [WORD_W-1:0] xbar_out [BANKS];

    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_xbar
        assign xbar_in [gb] = pend_is_load_q
                            ? bank_rd_data_q[gb*WORD_W +: WORD_W]
                            : pend_st_q     [gb*WORD_W +: WORD_W];
        assign xbar_sel[gb] = pend_is_load_q ? lane_bank[gb] : hi_lane[gb];
        assign xbar_out[gb] = xbar_in[xbar_sel[gb]];
    end
    endgenerate

    // Store direction's landing point. Read only under drain_wr_en, which is
    // low for the whole of a load.
    logic [BANKS*WORD_W-1:0] drain_wr_data;
    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_wr_data
        assign drain_wr_data[gb*WORD_W +: WORD_W] = xbar_out[gb];
    end
    endgenerate

    // 2:1 selects, not arbiters: the two sources of each port are exclusive by
    // protocol (see the header). A streamer read spans all banks at one row.
    assign bank_rd_en  = strm_rd_en ? {BANKS{1'b1}}     : drain_rd_en;
    assign bank_rd_row = strm_rd_en ? {BANKS{strm_row}} : drain_row;

    assign bank_wr_en   = eng_wr_en ? eng_wr_mask       : drain_wr_en;
    assign bank_wr_row  = eng_wr_en ? {BANKS{eng_row}}  : drain_row;
    assign bank_wr_data = eng_wr_en ? eng_wr_data       : drain_wr_data;

    smem_bank_array u_banks (
        .clk      (clk),
        .rd_en    (bank_rd_en),
        .rd_row   (bank_rd_row),
        .rd_data_q(bank_rd_data_q),
        .wr_en    (bank_wr_en),
        .wr_row   (bank_wr_row),
        .wr_data  (bank_wr_data)
    );

    // The frozen 1-cycle streamer contract: the bank array's registered output
    // IS the port, with nothing in between.
    assign strm_rd_data_q = bank_rd_data_q;

    // =====================================================================
    // Capture stage — one cycle behind each election, and the access's
    // BRAM-latency cycle
    // =====================================================================
    logic             cap_valid_q;
    logic             cap_last_q;
    logic [LANES-1:0] cap_serve_q;

    // The whole access is done once the capture of the LAST election lands.
    logic drain_done;
`ifdef MUT_DRAIN_DONE_EARLY
    assign drain_done = elect_active && ((residual_q & ~serve) == '0);
`else
    assign drain_done = cap_valid_q && cap_last_q;
`endif

    // A SHLD to x0 completes the access and presents no writeback (the sim's
    // loads_dropped_x0 path); it frees the port exactly where a SHST does.
    logic wb_expected;
`ifdef MUT_X0_PRESENTS_WB
    assign wb_expected = pend_is_load_q;
`else
    assign wb_expected = pend_is_load_q && (pend_dest_q != '0);
`endif

    // =====================================================================
    // State
    // =====================================================================
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy_q      <= 1'b0;
            residual_q  <= '0;
            cap_valid_q <= 1'b0;
            cap_last_q  <= 1'b0;
            cap_serve_q <= '0;
            wb_valid_q  <= 1'b0;
        end else begin
            // Occupancy. fifo_pop implies !busy_q, so the arms cannot race.
            if (fifo_pop) begin
                busy_q <= 1'b1;
            end else if (drain_done && !wb_expected) begin
                busy_q <= 1'b0;
            end else if (wb_valid_q && wb_take) begin
                busy_q <= 1'b0;
            end

            // Residual mask: seeded from the active mask, one election's worth
            // retired per cycle.
`ifdef MUT_RESIDUAL_ALL_ONES
            if (fifo_pop) begin
                residual_q <= '1;
            end else if (elect_active) begin
`else
            if (fifo_pop) begin
                residual_q <= head_entry.active_mask;
            end else if (elect_active) begin
`endif
                residual_q <= residual_q & ~serve;
            end

            // Capture stage.
            cap_valid_q <= elect_active;
            if (elect_active) begin
                cap_last_q  <= ((residual_q & ~serve) == '0);
                cap_serve_q <= serve;
            end

            // Writeback buffer valid. drain_done cannot coincide with a take of
            // the same access's result — the take is strictly later.
`ifdef MUT_WB_CLEARS_WITHOUT_TAKE
            if (drain_done && wb_expected) begin
                wb_valid_q <= 1'b1;
            end else if (wb_valid_q) begin
                wb_valid_q <= 1'b0;
            end
`else
            if (drain_done && wb_expected) begin
                wb_valid_q <= 1'b1;
            end else if (wb_valid_q && wb_take) begin
                wb_valid_q <= 1'b0;
            end
`endif
        end
    end

    // no-reset: the pending entry is consumed only under busy_q / residual_q /
    // cap_valid_q, all of which reset.
    always_ff @(posedge clk) begin
        if (fifo_pop) begin
            pend_is_load_q <= head_entry.is_load;
            pend_warp_q    <= head_entry.warp;
            pend_dest_q    <= head_entry.dest;
            pend_word_q    <= head_lane_word;
            pend_st_q      <= head_entry.st_data;
        end
    end

    // Result gather. Each captured step writes only the lanes it retired, so
    // the 32 slots fill across the access and are complete at the last capture.
    // An out-of-range lane's bank was never read; its slot is forced to zero
    // (spec §5.7's out-of-range read returns 0).
    //
    // The pop clears all 32 slots so an INACTIVE lane (§2.6) reads zero rather
    // than the previous access's value: inactive lanes never enter the residual
    // and are therefore never captured, and zero is what the functional model
    // puts in their result slots. A pop cannot clobber a held result — it
    // requires !busy_q, and a held result keeps busy_q set.
    //
    // no-reset: res_data_q leaves the unit as wb_data_q, qualified by
    // wb_valid_q (reset).
    logic [LANES*WORD_W-1:0] res_data_q;
    always_ff @(posedge clk) begin
        if (fifo_pop) begin
            res_data_q <= '0;
        end else if (cap_valid_q && pend_is_load_q) begin
            for (int i = 0; i < LANES; i++) begin
                if (cap_serve_q[i]) begin
`ifdef MUT_OOB_NO_CLAMP
                    res_data_q[i*WORD_W +: WORD_W] <= xbar_out[i];
`else
                    res_data_q[i*WORD_W +: WORD_W] <=
                        lane_oob[i] ? '0 : xbar_out[i];
`endif
                end
            end
        end
    end

    // =====================================================================
    // Committed-state outputs
    // =====================================================================
    // These three carry the _q classification because they are what the sim's
    // current_*() accessors are: zero-logic functions of committed registers,
    // stable for the whole cycle, with no combinational path from any input.
    // Registering them would insert a cycle the sim does not have.
`ifdef MUT_STRM_BUSY_DROPS_HELD
    assign strm_port_busy_q       = busy_q &&  pend_is_load_q && !wb_valid_q;
`elsif MUT_PORT_BUSY_REGISTERED
    logic strm_busy_r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            strm_busy_r_q <= 1'b0;
        end else begin
            strm_busy_r_q <= busy_q && pend_is_load_q;
        end
    end
    assign strm_port_busy_q       = strm_busy_r_q;
`else
    assign strm_port_busy_q       = busy_q &&  pend_is_load_q;
`endif
    assign eng_wr_port_busy_q     = busy_q && !pend_is_load_q;
`ifdef MUT_QUIESCENT_IGNORES_DRAIN
    assign store_path_quiescent_q = !fifo_head_valid_q;
`else
    assign store_path_quiescent_q = !fifo_head_valid_q &&
                                    !(busy_q && !pend_is_load_q);
`endif

    assign wb_warp_q = pend_warp_q;
    assign wb_dest_q = pend_dest_q;
    assign wb_data_q = res_data_q;

endmodule
