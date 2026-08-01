// smem_unit — the SM-facing shared-memory scratchpad (spec §5.7). It owns the
// storage (one smem_bank_array), the SIMT decoupling FIFO (one rtl/common
// fifo_reg), the bank-conflict drain that turns one queued warp access into a
// sequence of bank cycles (one smem_conflict_drain step cell plus the state it
// iterates), and the two port-grant gates that hand the banks to the tensor
// streamer and the copy engine.
//
// Sim mirror: SharedMemoryUnit (sim timing/shared_memory_unit.{h,cpp}) together
// with the cross-stage shared_mem_fifo_ it pops from —
// timing_discipline.md rows 20 (the FIFO + writeback edge), 21(a) (the
// streamer's read-port ownership handshake) and 25 (the copy engine's
// write-port mirror). The cycle schedule below is that object's, derived from
// its evaluate()/commit() rather than restated from the spec, because the spec
// fixes the OCCUPANCY and the sim fixes where in the occupancy each observable
// edge lands.
//
// ---------------------------------------------------------------------
// THE ONE UNIT IN THE TREE WITH NO `stall` PORT
//
// The scratchpad is STRUCTURALLY EXEMPT from the global writeback-stall freeze
// every other unit honors (spec §4.7's exemption bullet and §5.7's writeback
// path; timing_discipline.md rows 16 and 20). The BRAM read pipeline is
// physically independent of the GPRF write port, so a stall asserted because
// the gather buffer preempted some other unit's writeback must not freeze this
// unit's drain, its FIFO pops, or its x0-drop accounting. Every one of this
// module's registers therefore ticks on every cycle, and the module deliberately
// has no tick_en.
//
// The unit's ONLY hold is loser-holds against the global gather buffer: while
// wb_valid_q is set and wb_take is low, the result buffer re-presents and the
// occupancy is held, so the access retires on the first cycle the arbiter picks
// it. wb_take is a pure-read consume and is legal on ANY cycle, including a
// globally stalled one.
//
// Freeze safety is a PRODUCER-side obligation on all three input edges, not a
// gate here: the AGU gates fifo_push, the streamer gates strm_rd_en /
// strm_acquire, and the copy engine gates eng_wr_en / eng_acquire, each on its
// own tick enable. A stall gate here would be a silent-entry-loss bug of the
// exact shape the sim's commit() comment names: the FIFO's commit is ungated,
// so a stall-gated consumer withdraws its own state update while the pop it
// staged still applies to the queue — the entry vanishes with no diagnostic.
// That asymmetry is the whole hazard; the exemption is not to be "fixed" by
// adding a stall port.
//
// ---------------------------------------------------------------------
// THE SCHEDULE (single in-flight; cycle-for-cycle equal to the sim)
//
// Let t be the cycle a pop fires and d the access's bank-conflict degree. The
// spec charges an occupancy of shared_mem_bram_latency_cycles + d; the default
// of 1 is STRUCTURAL here — the capture stage below IS that cycle, so a
// different BRAM latency needs another pipeline stage, not a parameter.
//
//   t        pop fires: fifo_head_valid_q && !busy_q && the head's grant gate
//            passes. The FIFO pop and the pending latch happen at this edge;
//            residual_q <= active_mask. busy_q is still LOW during t — which is
//            what leaves the same-cycle acquisition race for the two acquire
//            wires to close (see OWNERSHIP below).
//   t+1..t+d one election per cycle: smem_conflict_drain reads residual_q and
//            the latched lane words, names the lanes retiring this step, and
//            drives the selected banks' read (SHLD) or write (SHST) ports.
//            residual_q <= residual_q & ~serve empties it in exactly d steps —
//            the cell's cycle-equality guarantee, which is the definition of
//            spec §5.7's degree.
//   t+2..t+d+1 capture, one cycle behind each election: the banks present the
//            step's words on rd_data_q, and each retired lane's word is routed
//            into its result slot. A SHST has no capture work; the stage is its
//            BRAM-latency cycle all the same, which is what makes the store and
//            load occupancies identical.
//   t+d+1    the last capture. busy_q clears here for a SHST or an x0-destined
//            SHLD; for a SHLD with dest != 0 wb_valid_q sets here instead and
//            busy_q is held.
//   t+d+2    first cycle wb_valid_q reads high — exactly where the sim's
//            current_has_result() first reads true, and also the earliest a
//            SHST's or x0 SHLD's successor may pop. Derivation from the sim's
//            Reg semantics: the pop is staged at t through the ungated
//            cross-stage FIFO commit, so busy_ and the countdown (armed at
//            1 + d) are committed from t+1; the countdown is decremented once
//            per evaluate from t+1 onward, so the evaluate at t+1+d is the one
//            that reaches zero, and it populates the result buffer in that
//            same evaluate. Both commit on that edge, hence both are first
//            READ at t+d+2.
//
// A SHLD with dest != 0 holds busy_q (and therefore strm_port_busy_q) until the
// cycle wb_take fires; the successor pops the cycle after that.
//
// ---------------------------------------------------------------------
// OWNERSHIP (spec §5.7, absolute priority to the streamer and the engine)
//
// Both handshakes are the same shape with the roles swapped, and both live on
// the REQUESTER's side — this unit holds no grant register. What it exposes is
// the committed port-busy predicate the requester reads before acquiring, and
// what it consumes is the requester's committed grant ORed with its
// COMBINATIONAL acquire wire:
//
//   - A head SHLD does not pop while strm_owned_q || strm_acquire.
//   - A head SHST does not pop while eng_owned_q  || eng_acquire.
//   - strm_port_busy_q   = an in-flight LOAD, INCLUDING a drained result still
//                          held for the arbiter (busy_q outlives the drain).
//   - eng_wr_port_busy_q = an in-flight STORE mid-drain.
//
// The acquire wires exist because two committed-state reads alone leave a
// one-cycle race: on the cycle a requester observes the port free and stages
// its grant, this unit's committed read of that grant is still false and it
// could pop into the same port. ORing the acquire wire resolves the tie in the
// requester's favor. The FIFO is in-order with no bypass, so a blocked head
// holds back everything queued behind it, both ways.
//
// ---------------------------------------------------------------------
// ONE CROSSBAR, TWO DIRECTIONS
//
// A load routes 32 bank words out to 32 lanes; a store routes 32 lane words in
// to 32 banks. Both are the same 32-output 32:1 32-bit permutation network, and
// only ONE of them is ever live: the unit holds a single in-flight access, so
// the direction is fixed for the access's whole occupancy by pend_is_load_q.
// Two networks would therefore be two copies of the same silicon with one of
// them idle in every cycle, which is why there is one.
//
// WHY THE TWO USES CANNOT OVERLAP IN TIME. pend_is_load_q changes only on a pop
// edge, and fifo_pop requires !busy_q. busy_q covers the whole window from the
// pop that latched the access through its last capture, so no successor can pop
// — let alone reach an election or a capture — while this access still needs
// the crossbar. Concretely: a store's last election is at t+d, busy_q clears at
// t+d+1, the successor pops no earlier than t+d+2 and captures no earlier than
// t+d+4. The two uses are separated by idle cycles, not merely ordered.
//
// The banks are simple-dual-port, so the two grants are independent: a SHST
// drains on the write ports through a stream, a SHLD drains on the read ports
// through an engine row write. Only the single-port fallback
// (shared_mem_dual_port = false) would couple them, and it is out of RTL scope
// — there is no parameter for it here.
//
// WHY THE BANK PORT MUXES NEED NO ARBITRATION. Each is a 2:1 select on the
// external requester's enable, and the two sources are exclusive BY PROTOCOL,
// not by priority logic:
//   - Read: the streamer acquires only when !strm_port_busy_q, and a load pops
//     only when the grant is neither held nor being acquired — so a streamer
//     read cycle and a SHLD drain step cannot coexist. A SHST drain during a
//     stream is real and concurrent, but it touches only the write ports, which
//     is also what lets the streamer's frozen fill rely on rd_data_q holding
//     across a stall: nothing this unit does inside a stream window disturbs it.
//   - Write: symmetrically, the engine acquires only when !eng_wr_port_busy_q
//     and a store pops only outside the engine's grant window.
// Both are SVA obligations rather than hardware.
//
// eng_wr_en is NOT re-gated on eng_owned_q here. Spec §5.7 has the engine write
// only under its committed grant, and the engine's edge arrives already gated;
// re-gating would add a term to the write-enable path without changing any
// legal behavior. The requirement is an input contract for the driver's SVA
// assumption, not logic.
//
// ---------------------------------------------------------------------
// RANGE, MASKING AND THE NO-FAULT PATH (spec §5.7)
//
// SIMT lane addresses are full 32-bit byte addresses, so out-of-range is real
// on that path: an out-of-range lane ELECTS AND MERGES normally (which is what
// keeps d bit-exact against the sim, whose degree helper is defined on full
// word indices), but its bank access is suppressed — a load lane's result is
// forced to zero, a store lane is dropped. Low-two-bit masking is inherent: a
// lane's word index is its address bits [31:2], so a misaligned address maps to
// its containing word with no fault, exactly as the spec's carve-out requires.
//
// The streamer and engine address ports are ADDR_W wide, which spans the
// scratchpad exactly (2^15 bytes = SIZE_WORDS * 4). Out-of-range is therefore
// structurally impossible on those two edges and no range check exists for
// them — the width discharges the clamp rule rather than logic doing it.
//
// INPUT CONTRACTS, unguarded (each an SVA assumption on the driver):
//   - fifo_entry.active_mask is NON-ZERO (spec §2.6, which the functional model
//     guarantees for any executing instruction). A zero mask would leave the
//     residual empty, so no election would ever run and the occupancy would
//     never end — the same non-termination the sim asserts against.
//   - fifo_push while fifo_full_q, and wb_take while !wb_valid_q, are illegal.
//   - strm_acquire is asserted only when !strm_port_busy_q; eng_acquire only
//     when !eng_wr_port_busy_q; strm_rd_en only under the streamer's grant and
//     eng_wr_en only under the engine's grant. The two enable clauses are what
//     makes the port-mux exclusivity argument above sound: an enable outside
//     its grant window would silently preempt an in-flight drain step.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module smem_unit (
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

    assign pop_allowed = head_entry.is_load ? !(strm_owned_q || strm_acquire)
                                            : !(eng_owned_q  || eng_acquire);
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
    assign drain_rd_en = (elect_active &&  pend_is_load_q)
                       ? (bank_sel & ~drain_oob) : '0;
    assign drain_wr_en = (elect_active && !pend_is_load_q)
                       ? (bank_sel & ~drain_oob) : '0;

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
            for (int i = 0; i < LANES; i++) begin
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
    assign drain_done = cap_valid_q && cap_last_q;

    // A SHLD to x0 completes the access and presents no writeback (the sim's
    // loads_dropped_x0 path); it frees the port exactly where a SHST does.
    logic wb_expected;
    assign wb_expected = pend_is_load_q && (pend_dest_q != '0);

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
            if (fifo_pop) begin
                residual_q <= head_entry.active_mask;
            end else if (elect_active) begin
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
            if (drain_done && wb_expected) begin
                wb_valid_q <= 1'b1;
            end else if (wb_valid_q && wb_take) begin
                wb_valid_q <= 1'b0;
            end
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
                    res_data_q[i*WORD_W +: WORD_W] <=
                        lane_oob[i] ? '0 : xbar_out[i];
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
    assign strm_port_busy_q       = busy_q &&  pend_is_load_q;
    assign eng_wr_port_busy_q     = busy_q && !pend_is_load_q;
    assign store_path_quiescent_q = !fifo_head_valid_q &&
                                    !(busy_q && !pend_is_load_q);

    assign wb_warp_q = pend_warp_q;
    assign wb_dest_q = pend_dest_q;
    assign wb_data_q = res_data_q;

endmodule
