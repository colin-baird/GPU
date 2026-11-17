// smem_unit — the SM-facing shared-memory scratchpad (spec §5.7): the banks
// (smem_bank_array), the SIMT decoupling FIFO (fifo_mlab) with its routing-verdict sidecar,
// the routability detector, the read and write butterfly networks, the word-serial drain,
// and the gates that hand the banks to the tensor streamer and the copy engine.
// Sim mirror: SharedMemoryUnit (sim/src/timing/shared_memory_unit.cpp) and the
// shared_mem_fifo_ it pops from; timing_discipline.md rows 20, 21(a) and 25.
//
// Ports:
//   fifo_push, fifo_entry      REGISTERED in from the AGU; fifo_full_q, fifo_size_q out.
//   wb_*_q                     REGISTERED out, loser-holds until wb_take (COMBINATIONAL
//                              backward consume, legal on any cycle).
//   strm_rd_en, strm_rd_addr   COMBINATIONAL in, captured by the banks; strm_rd_data_q is
//                              the bank array's output one cycle later.
//   strm_owned_q, eng_owned_q  REGISTERED grants in; strm_acquire, eng_acquire are
//                              COMBINATIONAL backward acquire wires; *_port_busy_q out.
//   eng_cl_*, eng_wr_*         copy-engine write edge; ENG_WRITE_CLIENT selects which.
//   completions_q              REGISTERED free-running, wrapping completion count.
//   store_path_quiescent_q     REGISTERED: no SIMT store queued, draining or landing.
//   Producers gate fifo_push, strm_rd_en / strm_acquire and the engine's enables /
//   eng_acquire on their own tick enables; this unit has no stall port.
//
// Parameter limits: validated at PHASES == 2 (smem_pkg LANES / BANKS). The sequencer is
// written over PHASES (g_phase_single covers PHASES == 1), but no build target uses another
// value. shared_mem_bram_latency_cycles == 1 is structural (the capture stage is that
// cycle). The single-port fallback (shared_mem_dual_port = false) is not built.
//
// Service cycles n after a pop at t (W = distinct words): fast store PHASES, fast load
// PHASES + 1, slow store 2W + 2, slow load 2W + 3; occupancy is the BRAM latency + n.
// An entry pushed at p pops at p+2 at the earliest.
//
// Invariants:
//   1. No stall: the unit is exempt from the writeback-stall freeze (spec §4.7), and
//      every register ticks every cycle.
//   2. One access in flight: fifo_pop implies !busy_q.
//   3. Lane phases are served low phase first, so a cross-phase duplicate store keeps the
//      higher phase's datum (spec §5.7 duplicate-store rule).
//   4. A head SHLD does not pop while strm_owned_q || strm_acquire; a head SHST does not
//      pop while eng_owned_q || eng_acquire.
//   5. Every term on a bank enable or a network input is a flop, never the residual fold.
//   6. completions_q increments exactly where busy_q frees.
//   7. A presented store record lands on the bank ports WNET_LAT cycles later; wr_pipe_q
//      covers that flight for store_path_quiescent_q.
//
// Input contracts, unchecked: fifo_entry.active_mask is non-zero (§2.6); no fifo_push
// while fifo_full_q; no wb_take while !wb_valid_q; strm_acquire only while
// !strm_port_busy_q and eng_acquire only while !eng_wr_port_busy_q; strm_rd_en and the
// engine's write enables only under their grants.
//
// Design note: resources/rtl_units/smem_unit.md
module smem_unit #(
    // How the copy engine reaches the bank write ports (spec §5.7, §4.6.2).
    //   1: a client of the write network: its records and controls enter through a
    //      2:1 input mux, so every bank write is a delivered record.
    //   0: it drives the bank write ports through a 2:1 port mux; the write network
    //      stays SIMT-only.
    // Either way, exclusivity with a draining SHST is the grant protocol's.
    parameter bit ENG_WRITE_CLIENT = 1'b1
) (
    input  logic                                              clk,
    input  logic                                              rst_n,

    // ---- SIMT push edge (REGISTERED forward: the AGU's flop outputs) -------
    // fifo_size_q is the committed occupancy (smem_front's entry gate, the issue side).
    input  logic                                              fifo_push,
    input  smem_pkg::smem_fifo_entry_t                        fifo_entry,
    output logic                                              fifo_full_q,
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1)-1:0]         fifo_size_q,

    // ---- writeback edge out (REGISTERED forward, loser-holds) --------------
    // A completed SHLD with dest != 0 holds here until wb_take; warp, dest and data
    // are valid while wb_valid_q.
    output logic                                              wb_valid_q,
    output logic [smem_pkg::WARP_W-1:0]                       wb_warp_q,
    output logic [smem_pkg::DEST_W-1:0]                       wb_dest_q,
    output logic [smem_pkg::LANES*smem_pkg::WORD_W-1:0]       wb_data_q,

    // COMBINATIONAL backward from the writeback arbiter: a pure-read consume, legal on
    // any cycle including a stalled one.
    input  logic                                              wb_take,

    // ---- tensor-streamer read edge (spec §5.7, row 21(a)) -----------------
    // The flip of tensor_stage's scratchpad port group. UNUSEDSIGNAL waiver: the
    // address names a whole bank row, so its low ROW_LSB bits are discarded.
    input  logic                                              strm_rd_en,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [smem_pkg::ADDR_W-1:0]                       strm_rd_addr,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [smem_pkg::BANK_ROW_BITS-1:0]                strm_rd_data_q,

    // The streamer's committed grant, its acquire wire, and this unit's port-busy
    // (a zero-logic function of committed state).
    input  logic                                              strm_owned_q,
    input  logic                                              strm_acquire,
    output logic                                              strm_port_busy_q,

    // ---- copy-engine write edge (spec §5.7, row 25) -----------------------
    // Both groups exist in every build; ENG_WRITE_CLIENT selects the one wired.
    //
    // Client group: eng_cl_rec holds network input slot s at [s*WREC_W +: WREC_W], each
    // a smem_pkg write record; eng_cl_mode / eng_cl_value are the network controls. A
    // row presented here lands on the bank write ports WNET_LAT cycles later. Read in
    // both builds, so no waiver.
    input  logic                                              eng_cl_en,
    input  logic [smem_pkg::BANKS*smem_pkg::WREC_W-1:0]       eng_cl_rec,
    input  logic [smem_pkg::BANK_SEL_W-1:0]                   eng_cl_mode,
    input  logic [smem_pkg::BANK_SEL_W-1:0]                   eng_cl_value,
    // Dedicated group: eng_wr_addr is the byte base of one bank row; eng_wr_mask holds
    // the per-word valids and eng_wr_data the words, bank b at [b*32 +: 32].
    // UNUSEDSIGNAL waiver: the client build reads none of the four, and the dedicated
    // build discards eng_wr_addr's low ROW_LSB bits.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                                              eng_wr_en,
    input  logic [smem_pkg::ADDR_W-1:0]                       eng_wr_addr,
    input  logic [smem_pkg::BANKS-1:0]                        eng_wr_mask,
    input  logic [smem_pkg::BANK_ROW_BITS-1:0]                eng_wr_data,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic                                              eng_owned_q,
    input  logic                                              eng_acquire,
    output logic                                              eng_wr_port_busy_q,

    // ---- completion accounting out (REGISTERED forward) -------------------
    // Completed SIMT shared-memory operations, at the three sites
    // SharedMemoryUnit::completions_total_ counts. Wraps: §4.3's SHLD
    // reserved-writeback gate compares its issued total against it modularly.
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1):0]           completions_q,

    // ---- BARRIER-release visibility (spec §5.7 Synchronization) -----------
    // The scheduler ANDs this into barrier release. Any queued entry counts as
    // not quiescent: the in-order FIFO can hide a store behind a blocked load head.
    output logic                                              store_path_quiescent_q
);

    localparam int LANES      = smem_pkg::LANES;           // 32
    localparam int BANKS      = smem_pkg::BANKS;           // 16
    localparam int PHASES     = smem_pkg::PHASES;          // 2
    localparam int WORD_W     = smem_pkg::WORD_W;          // 32
    localparam int WIDX_W     = smem_pkg::WORD_IDX_W;      // 30
    localparam int ROW_W      = smem_pkg::BANK_ROW_W;      // 9
    localparam int SEL_W      = smem_pkg::BANK_SEL_W;      // 4
    localparam int LANE_W     = smem_pkg::LANE_W;          // 5
    localparam int ADDR_W     = smem_pkg::ADDR_W;          // 15
    localparam int WARP_W     = smem_pkg::WARP_W;          // 3
    localparam int DEST_W     = smem_pkg::DEST_W;          // 5
    localparam int ENTRY_W    = smem_pkg::FIFO_ENTRY_W;    // 2089
    localparam int FIFO_D     = smem_pkg::FIFO_DEPTH;      // 4
    localparam int STAGES     = smem_pkg::NET_STAGES;      // 4
    localparam int CTRL_W     = smem_pkg::ROUTE_CTRL_W;    // 29
    localparam int WREC_W     = smem_pkg::WREC_W;          // 42
    localparam int WREC_ROW   = smem_pkg::WREC_ROW_LSB;    // 32
    localparam int WREC_DATA  = smem_pkg::WREC_DATA_LSB;   // 0
    localparam int WREC_VALID = smem_pkg::WREC_VALID_BIT;  // 41

    // Word-index split at the scratchpad boundary (smem_pkg, beside OOB_BYTES).
    localparam int WORD_IN_W  = smem_pkg::WORD_IN_W;       // 13
    localparam int WORD_OOB_W = smem_pkg::WORD_OOB_W;      // 17
    // Bank-row field of a scratchpad byte address: addr[ADDR_W-1 -: ROW_W].
    localparam int ROW_LSB    = ADDR_W - ROW_W;            // 6

    // ---- the two networks' pipeline cuts ------------------------------------
    // INPUT_REG puts a register row before butterfly stage 0 and mask bit k one after
    // stage k; each network's latency derives from these, and the guards below pin it.
    // Cut positions are timing-driven; moving one needs a fit.
    localparam bit          WNET_INPUT_REG = 1'b1;
    localparam int unsigned WNET_PIPE_MASK = 32'b0100;
    localparam bit          RNET_INPUT_REG = 1'b0;
    localparam int unsigned RNET_PIPE_MASK = 32'b0010;

    // Population count as a constant function: not every synthesis frontend accepts
    // $countones in a constant context.
    function automatic int unsigned f_mask_ones(input logic [31:0] mask);
        f_mask_ones = 0;
        for (int i = 0; i < 32; i++) begin
            f_mask_ones += {31'b0, mask[i]};
        end
    endfunction

    localparam int WNET_LAT =
        int'(WNET_INPUT_REG) + int'(f_mask_ones(WNET_PIPE_MASK));  // 2
    localparam int RNET_LAT =
        int'(RNET_INPUT_REG) + int'(f_mask_ones(RNET_PIPE_MASK));  // 1

    // The sidecar's two mirror pointers wrap on their own width, so the queue
    // depth must be a power of two for a mirror to track the FIFO's slot
    // identities.
    localparam int SC_PTR_W = $clog2(FIFO_D);              // 2

    localparam logic [SC_PTR_W-1:0] SC_PTR_ONE =
        {{(SC_PTR_W-1){1'b0}}, 1'b1};

    // The completion counter's width: one bit above the FIFO's occupancy width, which
    // the in-flight population (the queue plus one access) stays inside.
    localparam int COMP_W = $clog2(FIFO_D + 1) + 1;         // 4

    localparam logic [COMP_W-1:0] COMP_ONE =
        {{(COMP_W-1){1'b0}}, 1'b1};

    // Elaboration guards (a missing module named for the violated rule): BANKS divides
    // LANES into phases; the networks' 2**STAGES positions equal BANKS; the read network
    // adds one cycle (one cap2_*_q rank); the write network's flight is two cycles (the
    // engine client's landing contract, the depth wr_pipe_q is built at).
    genvar gl;
    genvar gb;
    genvar gp;
    genvar gs;
    generate
    if ((LANES % BANKS) != 0) begin : g_phase_guard
        smem_unit_lanes_must_be_a_multiple_of_banks u_static_assert ();
    end
    if (BANKS != (1 << SEL_W)) begin : g_net_guard
        smem_unit_banks_must_be_a_power_of_two u_static_assert ();
    end
    if (RNET_LAT != 1) begin : g_rnet_guard
        smem_unit_read_net_must_have_exactly_one_cut u_static_assert ();
    end
    if (WNET_LAT != 2) begin : g_wnet_guard
        smem_unit_write_net_must_have_two_cycles_of_flight u_static_assert ();
    end
    if (FIFO_D != (1 << SC_PTR_W)) begin : g_depth_guard
        smem_unit_fifo_depth_must_be_a_power_of_two u_static_assert ();
    end
    endgenerate

    // ==== The routability detector, at the queue's input (push cycle) ====
    // Computed once per access at the push, so the bank-access path never waits on
    // it. Its folds end at the det_part_q rank, not in the queue ring; the verdict
    // combine runs on the sidecar's arm cycle.
    logic [LANES*WIDX_W-1:0] push_lane_word;

    generate
    for (gl = 0; gl < LANES; gl++) begin : g_push_word
        assign push_lane_word[gl*WIDX_W +: WIDX_W] =
            fifo_entry.lane_addr[gl*WORD_W + 2 +: WIDX_W];
    end
    endgenerate

    smem_pkg::smem_route_partial_t push_partial;

    smem_route_detect u_detect (
        .active   (fifo_entry.active_mask),
        .lane_word(push_lane_word),
        .partial  (push_partial)
    );

    // ==== SIMT decoupling FIFO (spec §5.7's second AGU FIFO) ====
    // The queue carries the bare entry; the verdict waits in the sidecar below. fifo_mlab
    // keeps the ring in LUTRAM and only the head in flops: a wide, shallow record.
    logic               fifo_pop;
    logic               fifo_head_valid_q;
    logic [ENTRY_W-1:0] fifo_head_data_q;

    // UNUSEDSIGNAL waiver: this unit gates on size_q and full_q alone. The push
    // counter's low SC_PTR_W bits equal sc_wr_ptr_q.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [$clog2(FIFO_D+1):0] fifo_pushes_q;
    /* verilator lint_on UNUSEDSIGNAL */

    // Head-capture replication bands (fifo_mlab EN_REPL; behaviourally invisible): each
    // band gets its own copy of the head's capture-enable and select nets.
    // Timing-driven; changing it needs a fit.
    localparam int FIFO_EN_REPL = 8;

    fifo_mlab #(
        .WIDTH  (ENTRY_W),
        .DEPTH  (FIFO_D),
        .EN_REPL(FIFO_EN_REPL)
    ) u_simt_fifo (
        .clk         (clk),
        .rst_n       (rst_n),
        .push        (fifo_push),
        .push_data   (fifo_entry),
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

    // ==== The verdict sidecar (arm cycle = push + 1) ====
    // One smem_route_ctrl_t per queue slot, combined from det_part_q and written on the
    // arm cycle (sc_arm_q), which also sets the slot's ready bit: admission is push + 2.
    // Mirror pointers address it: sc_wr_ptr_q advances per push, sc_rd_ptr_q per pop,
    // and the in-order queue keeps them naming the same slots (design note invariant 4).

    // A packed vector with per-slot write enables, not an unpacked array: a
    // variable-index unpacked write infers RAM (rtl/CLAUDE.md rule 2).
    logic [FIFO_D*CTRL_W-1:0] sc_ctrl_q;
    logic [FIFO_D-1:0]        sc_ready_q;
    logic [SC_PTR_W-1:0]      sc_wr_ptr_q;
    logic [SC_PTR_W-1:0]      sc_rd_ptr_q;
    logic                     sc_arm_q;
    logic [SC_PTR_W-1:0]      sc_arm_slot_q;

    // The detector's folds and the pushed entry's direction, read on the arm cycle.
    // The direction rides here because fifo_mlab exposes only its head.
    smem_pkg::smem_route_partial_t det_part_q;
    logic                          det_is_load_q;

    // The arm cycle's combine: the verdict, and the queued form of the
    // controls. Every term reads det_part_q alone.
    logic arm_routable;
    logic arm_row_uniform;
    logic arm_fast_load;
    logic arm_fast_store;

    assign arm_routable    = ((det_part_q.t_dis & det_part_q.bank_dis) == '0);
    // The raw per-phase row folds collapse here, on the arm side of the rank.
    assign arm_row_uniform = (det_part_q.hi_dis == '0);
    assign arm_fast_load   = arm_routable && arm_row_uniform;
    // A store's bijective arm: all-XOR, so no bit forces and colliding lanes
    // can only be cross-phase. Otherwise the load condition.
    assign arm_fast_store  = (det_part_q.t_dis == '0) || arm_fast_load;

    // The queued form: the entry's direction picks which verdict the drain
    // will read, and mode is the t disagreement mask verbatim (XOR is
    // preferred wherever both control families would work).
    smem_pkg::smem_route_ctrl_t arm_ctrl;
    always_comb begin
        arm_ctrl.fast       = det_is_load_q ? arm_fast_load : arm_fast_store;
        arm_ctrl.mode       = det_part_q.t_dis;
        arm_ctrl.value      = det_part_q.value;
        arm_ctrl.shared_row = det_part_q.shared_row;
        arm_ctrl.shared_oob = det_part_q.shared_oob;
    end

    logic [CTRL_W-1:0]          head_ctrl_bits;
    smem_pkg::smem_route_ctrl_t head_ctrl;
    assign head_ctrl = head_ctrl_bits;

    // The explicit read mux: slot 0 is the default arm, every other slot one
    // equality against the read pointer.
    always_comb begin
        head_ctrl_bits = sc_ctrl_q[0 +: CTRL_W];
        for (int s = 1; s < FIFO_D; s++) begin
            if (sc_rd_ptr_q == s[SC_PTR_W-1:0]) begin
                head_ctrl_bits = sc_ctrl_q[s*CTRL_W +: CTRL_W];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sc_ready_q  <= '0;
            sc_wr_ptr_q <= '0;
            sc_rd_ptr_q <= '0;
            sc_arm_q    <= 1'b0;
        end else begin
            sc_arm_q <= fifo_push;
            if (fifo_push) begin
                sc_wr_ptr_q <= sc_wr_ptr_q + SC_PTR_ONE;
            end
            if (fifo_pop) begin
                sc_rd_ptr_q <= sc_rd_ptr_q + SC_PTR_ONE;
            end
            // The set and the clear cannot name one slot: a slot is cleared
            // only by the pop that consumes it, and a pop requires the slot to
            // be ready already, which the slot being armed is not.
            if (sc_arm_q) begin
                sc_ready_q[sc_arm_slot_q] <= 1'b1;
            end
            if (fifo_pop) begin
                sc_ready_q[sc_rd_ptr_q] <= 1'b0;
            end
        end
    end

    // The per-slot decoded write, on the arm cycle's edge with the ready bit.
    // no-reset: slot s is consumed only while sc_ready_q[s] (reset) is set.
    generate
    for (gs = 0; gs < FIFO_D; gs++) begin : g_sc_slot
        localparam int unsigned SLOT = gs;
        always_ff @(posedge clk) begin
            if (sc_arm_q && (sc_arm_slot_q == SLOT[SC_PTR_W-1:0])) begin
                sc_ctrl_q[gs*CTRL_W +: CTRL_W] <= arm_ctrl;
            end
        end
    end
    endgenerate

    // The detector rank and the slot it is destined for, both written on the
    // push edge. no-reset: each is read only under sc_arm_q (reset).
    always_ff @(posedge clk) begin
        if (fifo_push) begin
            det_part_q    <= push_partial;
            det_is_load_q <= fifo_entry.is_load;
            sc_arm_slot_q <= sc_wr_ptr_q;
        end
    end

    // Lane word indices of the head entry: addr[31:2], the masking made
    // structural.
    logic [LANES*WIDX_W-1:0] head_lane_word;

    generate
    for (gl = 0; gl < LANES; gl++) begin : g_head_word
        assign head_lane_word[gl*WIDX_W +: WIDX_W] =
            head_entry.lane_addr[gl*WORD_W + 2 +: WIDX_W];
    end
    endgenerate

    // ==== Pop gate (spec §5.7's two ownership windows) ====
    logic busy_q;
    logic pop_allowed;

    assign pop_allowed = head_entry.is_load ? !(strm_owned_q || strm_acquire)
                                            : !(eng_owned_q  || eng_acquire);
    // The sidecar ready bit is the admission gate (push + 2).
    assign fifo_pop    = fifo_head_valid_q && sc_ready_q[sc_rd_ptr_q] &&
                         !busy_q && pop_allowed;

    // ==== Pending access (the single in-flight entry), loaded at the pop ====
    logic                       pend_is_load_q;
    logic [WARP_W-1:0]          pend_warp_q;
    logic [DEST_W-1:0]          pend_dest_q;
    logic [LANES*WIDX_W-1:0]    pend_word_q;
    logic [LANES*WORD_W-1:0]    pend_st_q;
    smem_pkg::smem_route_ctrl_t pend_ctrl_q;
    logic [LANES-1:0]           residual_q;

    // The fast bit ANDed with the direction, registered at the pop: with pop_phase_q
    // they name a fast access's PHASES service cycles out of flops alone.
    logic pend_fast_load_q;
    logic pend_fast_store_q;

    // ---- the lane-phase sequencer (t+1 .. t+PHASES) -------------------------
    // One-hot, launched by every pop: bit p is high p+1 cycles after it, phase p's
    // service cycle. Every consumer qualifies it with a pop-registered fast bit.
    logic [PHASES-1:0] pop_phase_q;
    logic [PHASES-1:0] pop_phase_d;

    generate
    if (PHASES == 1) begin : g_phase_single
        assign pop_phase_d = fifo_pop;
    end else begin : g_phase_shift
        assign pop_phase_d = {pop_phase_q[PHASES-2:0], fifo_pop};
    end
    endgenerate

    // High the cycle after a pop (phase 0's strobe); the result bank's clear.
    logic just_popped_q;
    assign just_popped_q = pop_phase_q[0];

    // Any phase strobe, and the last one.
    logic fast_any_issue;
    logic fast_last_phase;
    assign fast_any_issue  = (pop_phase_q != '0);
    assign fast_last_phase = pop_phase_q[PHASES-1];

    // One phase's lane slice as a 32-bit mask: the lanes phase p presents.
    logic [LANES-1:0] phase_lane_mask;
    always_comb begin
        for (int p = 0; p < PHASES; p++) begin
            phase_lane_mask[p*BANKS +: BANKS] = {BANKS{pop_phase_q[p]}};
        end
    end

    // Per-lane range verdict of the pending entry, stable for the whole access.
    logic [LANES-1:0] lane_oob;

    generate
    for (gl = 0; gl < LANES; gl++) begin : g_lane_view
        assign lane_oob[gl] =
            (pend_word_q[gl*WIDX_W + WORD_IN_W +: WORD_OOB_W] != '0);
    end
    endgenerate

    // ==== Service step ====
    // The residual is non-empty exactly while an access is still serving. It
    // sequences the elections; nothing reaching a bank or network input reads it.
    logic service_active;
    logic fast;
    assign service_active = (residual_q != '0);
    assign fast           = pend_ctrl_q.fast;

    // Any service cycle of a FAST access, out of flops alone: the PHASES cycles
    // after its pop.
    logic fast_service;
    assign fast_service = fast && fast_any_issue;

    // ---- the two-cycle election (E1 t+2k-1, E2 t+2k) -------------------------
    // E1 gathers and registers the leader word; E2 serves against it and updates the
    // residual. The next E1 reads that residual, so elections never overlap.
    logic              lw_valid_q;
    logic [WIDX_W-1:0] lw_word_q;
    logic              lw_oob_q;

    logic slow_active;
    logic elect_gather;
    logic elect_serve;
    assign slow_active  = service_active && !fast;
    assign elect_gather = slow_active && !lw_valid_q;
    assign elect_serve  = lw_valid_q;

    logic [WIDX_W-1:0] gather_word;
    logic              gather_oob;
    logic [LANES-1:0]  drain_serve;

    smem_serial_drain u_drain (
        .residual   (residual_q),
        .lane_word  (pend_word_q),
        .lane_oob   (lane_oob),
        .leader_word(gather_word),
        .leader_oob (gather_oob),
        .lw_word    (lw_word_q),
        .serve      (drain_serve)
    );

    // The elected word's bank and row: the low bits of the registered leader word.
    logic [SEL_W-1:0] lw_bank;
    logic [ROW_W-1:0] lw_row;
    assign lw_bank = lw_word_q[SEL_W-1:0];
    assign lw_row  = lw_word_q[SEL_W +: ROW_W];

    logic [BANKS-1:0] lw_bank_oh;
    always_comb begin
        lw_bank_oh          = '0;
        lw_bank_oh[lw_bank] = 1'b1;
    end

    // ---- the slow path's delivery ranks (rank 1 t+2k+1, rank 2 t+2k+2) ------
    // Rank 1 registers the election at the E2 edge; rank 2 registers the folds that
    // read rank 1 and is the bank-access cycle. An election is phase-agnostic: every
    // lane holding the elected word retires at once, whichever phase it sits in.
    logic             dlv_valid_q;
    logic [LANES-1:0] dlv_serve_q;
    logic [SEL_W-1:0] dlv_bank_q;
    logic [BANKS-1:0] dlv_bank_oh_q;
    logic [ROW_W-1:0] dlv_row_q;
    logic             dlv_oob_q;
    // The residual this election leaves behind.
    logic [LANES-1:0] dlv_rem_q;

    logic             dlv2_valid_q;
    logic             dlv2_last_q;
    logic [LANES-1:0] dlv2_serve_q;
    logic [SEL_W-1:0] dlv2_bank_q;
    logic [BANKS-1:0] dlv2_bank_oh_q;
    logic [ROW_W-1:0] dlv2_row_q;
    logic             dlv2_oob_q;
    // The duplicate-word winner, three ways: the all-XOR routing value that lands it on
    // the elected bank, its network-position one-hot (its record is the only valid
    // one), and its phase one-hot (which lane the record build reads).
    logic [SEL_W-1:0]  dlv2_wxor_q;
    logic [BANKS-1:0]  dlv2_win_pos_oh_q;
    logic [PHASES-1:0] dlv2_win_ph_oh_q;

    // ---- the duplicate-word store winner (rank 1 -> rank 2) ------------------
    // The highest-indexed served lane, the functional model's last write standing. It
    // spans all LANES lanes, so its index is LANE_W wide: narrowing it to SEL_W would
    // fold lanes 16..31 onto 0..15. A log-depth fold preferring the high child, off
    // rank 1's registered serve mask; timing-driven shape.
    localparam int WIN_NODES = 2*LANES - 1;
    logic [WIN_NODES-2:0]        win_any;   // the root's `any` has no reader
    logic [WIN_NODES*LANE_W-1:0] win_idx;

    genvar gv;
    genvar gn;
    generate
    for (gv = 0; gv <= LANE_W; gv++) begin : g_win
        // Level gv holds LANES >> gv nodes; the levels pack ascending into one
        // flat vector, so level gv starts at 2*LANES - (LANES >> (gv-1)).
        localparam int NODES = LANES >> gv;
        localparam int BASE  = (gv == 0) ? 0 : (2*LANES - (LANES >> (gv-1)));
        localparam int PREV  = (gv <= 1) ? 0 : (2*LANES - (LANES >> (gv-2)));

        for (gn = 0; gn < NODES; gn++) begin : g_node
            if (gv == 0) begin : g_leaf
                localparam int unsigned LEAF = gn;
                assign win_any[BASE+gn] = dlv_serve_q[gn];
                assign win_idx[(BASE+gn)*LANE_W +: LANE_W] = LEAF[LANE_W-1:0];
            end else begin : g_fold
                assign win_idx[(BASE+gn)*LANE_W +: LANE_W] =
                    win_any[PREV + 2*gn + 1]
                        ? win_idx[(PREV + 2*gn + 1)*LANE_W +: LANE_W]
                        : win_idx[(PREV + 2*gn)*LANE_W +: LANE_W];
                if (gv < LANE_W) begin : g_any
                    assign win_any[BASE+gn] = win_any[PREV + 2*gn + 1] |
                                              win_any[PREV + 2*gn];
                end
            end
        end
    end
    endgenerate

    logic [LANE_W-1:0] dlv_winner;
    logic [LANES-1:0]  dlv_win_oh;
    assign dlv_winner = win_idx[(WIN_NODES-1)*LANE_W +: LANE_W];

    always_comb begin
        dlv_win_oh             = '0;
        dlv_win_oh[dlv_winner] = 1'b1;
    end

    // The winner's lane one-hot, split into the two coordinates the datapath
    // actually uses. Both folds are exact because dlv_win_oh is one-hot: the
    // position is the winner's lane modulo BANKS, the phase its lane divided by
    // BANKS, and no other bit can contribute a one.
    logic [BANKS-1:0]  dlv_win_pos_oh;
    logic [PHASES-1:0] dlv_win_ph_oh;

    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_win_pos
        logic [PHASES-1:0] pos_col;
        for (gp = 0; gp < PHASES; gp++) begin : g_win_pos_ph
            assign pos_col[gp] = dlv_win_oh[gp*BANKS + gb];
        end
        assign dlv_win_pos_oh[gb] = |pos_col;
    end
    for (gp = 0; gp < PHASES; gp++) begin : g_win_ph
        assign dlv_win_ph_oh[gp] = |dlv_win_oh[gp*BANKS +: BANKS];
    end
    endgenerate

    // ==== Bank array and its two port muxes ====
    logic [BANKS-1:0]        bank_rd_en;
    logic [ROW_W-1:0]        bank_rd_row;
    logic [BANKS*WORD_W-1:0] bank_rd_data_q;
    logic [BANKS-1:0]        bank_wr_en;
    logic [BANKS*ROW_W-1:0]  bank_wr_row;
    logic [BANKS*WORD_W-1:0] bank_wr_data;

    logic [ROW_W-1:0] strm_row;
    assign strm_row = strm_rd_addr[ROW_LSB +: ROW_W];

    // ---- read side ---------------------------------------------------------
    // One shared row: a fast load reads its phase's row on every bank each service
    // cycle; a slow load reads the elected bank alone in delivery rank 2; an
    // out-of-range word enables nothing. A fast access never arms the delivery ranks,
    // so the two windows never overlap. Every term on the enable is a flop.
    logic             fast_load_issue;
    logic             slow_load_issue;
    logic [BANKS-1:0] simt_rd_en;
    logic [ROW_W-1:0] simt_rd_row;

    // The phase's row and range verdict, selected AND-OR style against the
    // one-hot phase strobe. Off a fast access's service window the selection is
    // don't-care: no enable is asserted and no capture strobe follows.
    logic [ROW_W-1:0] fast_rd_row;
    logic             fast_rd_oob;
    always_comb begin
        fast_rd_row = '0;
        fast_rd_oob = 1'b0;
        for (int p = 0; p < PHASES; p++) begin
            fast_rd_row |= {ROW_W{pop_phase_q[p]}} &
                           pend_ctrl_q.shared_row[p*ROW_W +: ROW_W];
            fast_rd_oob |= pop_phase_q[p] & pend_ctrl_q.shared_oob[p];
        end
    end

    assign fast_load_issue = pend_fast_load_q && fast_any_issue;
    assign slow_load_issue = dlv2_valid_q && pend_is_load_q;
    assign simt_rd_en =
        fast_load_issue ? {BANKS{!fast_rd_oob}}
      : slow_load_issue ? (dlv2_bank_oh_q & {BANKS{!dlv2_oob_q}})
                        : '0;
    assign simt_rd_row  = fast ? fast_rd_row : dlv2_row_q;

    // 2:1 selects, not arbiters: the sources are exclusive by the grant protocol
    // (header input contracts). A streamer read spans all banks at one row.
    assign bank_rd_en  = strm_rd_en ? {BANKS{1'b1}} : simt_rd_en;
    assign bank_rd_row = strm_rd_en ? strm_row      : simt_rd_row;

    // ---- the read network (fed on capture cycles) ---------------------------
    // A fast load uses the access's controls, delivering lane l's bank word to position
    // l & (BANKS-1); a slow load forces every stage, broadcasting the elected bank's
    // word to every position so every same-word lane captures it.
    logic [STAGES-1:0]       rnet_mode;
    logic [STAGES-1:0]       rnet_value;
    logic [BANKS*WORD_W-1:0] rnet_out;
    logic [SEL_W-1:0]        cap_bank_q;

    assign rnet_mode  = fast ? pend_ctrl_q.mode  : {STAGES{1'b1}};
    assign rnet_value = fast ? pend_ctrl_q.value : cap_bank_q;

    // One cut after stage 1 and no input rank (the input segment starts at the bank
    // registers); timing-driven. Controls travel with their payload. The routed word
    // arrives one cycle after the bank presented it; cap2_*_q is the matching rank.
    butterfly_net #(
        .WIDTH    (WORD_W),
        .STAGES   (STAGES),
        .MERGE    (1'b0),
        .VALID_BIT(0),
        .INPUT_REG(RNET_INPUT_REG),
        .PIPE_MASK(RNET_PIPE_MASK)
    ) u_read_net (
        .clk       (clk),
        .in_data   (bank_rd_data_q),
        .ctrl_mode (rnet_mode),
        .ctrl_value(rnet_value),
        .out_data  (rnet_out)
    );

    // ---- the write network -------------------------------------------------
    // Position s carries lane p*BANKS + s of the selected phase p (pop_phase_q on a fast
    // store, the winner's phase on a slow one). A fast store uses the access's controls
    // each service cycle; a slow store presents once, in rank 2, all-XOR with value
    // winner ^ bank, and only the winner's record is valid, so the delivered valid bit is
    // the whole bank write enable. A record is invalid for an inactive, unserved or
    // out-of-range lane; its valid bit is a per-position term over flops.
    logic                    fast_store_issue;
    logic                    slow_store_issue;
    logic [BANKS*WREC_W-1:0] simt_wrec;
    logic [STAGES-1:0]       wnet_mode;
    logic [STAGES-1:0]       wnet_value;
    logic [BANKS*WREC_W-1:0] wnet_in;
    logic [BANKS*WREC_W-1:0] wnet_out;
    logic                    eng_client;

    assign fast_store_issue = pend_fast_store_q && fast_any_issue;
    assign slow_store_issue = dlv2_valid_q && !pend_is_load_q;
    assign eng_client       = ENG_WRITE_CLIENT && eng_cl_en;

    // Which phase's lanes the records are built from, one-hot.
    logic [PHASES-1:0] wrec_ph_oh;
    assign wrec_ph_oh = fast ? pop_phase_q : dlv2_win_ph_oh_q;

    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_wrec
        logic [WORD_W-1:0] sel_data;
        logic [ROW_W-1:0]  sel_row;
        logic              sel_res;
        logic              sel_oob;

        always_comb begin
            sel_data = '0;
            sel_row  = '0;
            sel_res  = 1'b0;
            sel_oob  = 1'b0;
            for (int p = 0; p < PHASES; p++) begin
                sel_data |= {WORD_W{wrec_ph_oh[p]}} &
                            pend_st_q[(p*BANKS + gb)*WORD_W +: WORD_W];
                sel_row  |= {ROW_W{wrec_ph_oh[p]}} &
                            pend_word_q[(p*BANKS + gb)*WIDX_W + SEL_W +: ROW_W];
                sel_res  |= wrec_ph_oh[p] & residual_q[p*BANKS + gb];
                sel_oob  |= wrec_ph_oh[p] & lane_oob[p*BANKS + gb];
            end
        end

        assign simt_wrec[gb*WREC_W + WREC_DATA +: WORD_W] = sel_data;
        assign simt_wrec[gb*WREC_W + WREC_ROW  +: ROW_W]  = sel_row;
        assign simt_wrec[gb*WREC_W + WREC_VALID] =
            ((fast_store_issue && sel_res) ||
             (slow_store_issue && dlv2_win_pos_oh_q[gb])) && !sel_oob;
    end
    endgenerate

    // The engine's 2:1 input mux (ENG_WRITE_CLIENT = 1), a select by the grant
    // protocol, not re-gated on eng_owned_q (the engine's edge arrives gated). It sits
    // ahead of the input register, so an engine row lands WNET_LAT cycles after
    // presentation, like a SIMT record.
    assign wnet_in    = eng_client ? eng_cl_rec : simt_wrec;
    assign wnet_mode  = eng_client ? eng_cl_mode
                                   : (fast ? pend_ctrl_q.mode : {STAGES{1'b0}});
    assign wnet_value = eng_client ? eng_cl_value
                                   : (fast ? pend_ctrl_q.value : dlv2_wxor_q);

    // Register rows at the input and after stage 2: record build, stages 0-2, then
    // stage 3 and the bank fan-out; timing-driven. Controls travel with their payload.
    butterfly_net #(
        .WIDTH    (WREC_W),
        .STAGES   (STAGES),
        .MERGE    (1'b1),
        .VALID_BIT(WREC_VALID),
        .INPUT_REG(WNET_INPUT_REG),
        .PIPE_MASK(WNET_PIPE_MASK)
    ) u_write_net (
        .clk       (clk),
        .in_data   (wnet_in),
        .ctrl_mode (wnet_mode),
        .ctrl_value(wnet_value),
        .out_data  (wnet_out)
    );

    // What the network delivered, per bank: the record's row and data, and its valid
    // bit as the enable, for every client and every path.
    logic [BANKS-1:0]        net_wr_en;
    logic [BANKS*ROW_W-1:0]  net_wr_row;
    logic [BANKS*WORD_W-1:0] net_wr_data;

    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_net_wr
        assign net_wr_row[gb*ROW_W +: ROW_W] =
            wnet_out[gb*WREC_W + WREC_ROW +: ROW_W];
        assign net_wr_data[gb*WORD_W +: WORD_W] =
            wnet_out[gb*WREC_W + WREC_DATA +: WORD_W];
        assign net_wr_en[gb] = wnet_out[gb*WREC_W + WREC_VALID];
    end
    endgenerate

    generate
    if (ENG_WRITE_CLIENT) begin : g_eng_client
        // Every bank write is a delivered record, engine and SIMT alike.
        assign bank_wr_en   = net_wr_en;
        assign bank_wr_row  = net_wr_row;
        assign bank_wr_data = net_wr_data;
    end else begin : g_eng_dedicated
        // The engine drives the bank write ports directly; the write network
        // stays SIMT-only. Its address names a bank row, so one row goes
        // to every bank it enables.
        logic [ROW_W-1:0] eng_row;
        assign eng_row      = eng_wr_addr[ROW_LSB +: ROW_W];
        assign bank_wr_en   = eng_wr_en ? eng_wr_mask      : net_wr_en;
        assign bank_wr_row  = eng_wr_en ? {BANKS{eng_row}} : net_wr_row;
        assign bank_wr_data = eng_wr_en ? eng_wr_data      : net_wr_data;
    end
    endgenerate

    smem_bank_array u_banks (
        .clk      (clk),
        .rd_en    (bank_rd_en),
        .rd_row   (bank_rd_row),
        .rd_data_q(bank_rd_data_q),
        .wr_en    (bank_wr_en),
        .wr_row   (bank_wr_row),
        .wr_data  (bank_wr_data)
    );

    // The streamer's one-cycle read: the bank array's registered output is the port.
    assign strm_rd_data_q = bank_rd_data_q;

    // ==== Capture stage (bank access + 1, the BRAM-latency cycle) and cap2 (+2) ====
    // A store finishes at the capture stage. A load's words are still in the read
    // network's cut there, so its lane bookkeeping follows them one rank further.
    logic             cap_valid_q;
    logic             cap_last_q;
    logic [LANES-1:0] cap_serve_q;

    logic             cap2_valid_q;
    logic             cap2_last_q;
    logic [LANES-1:0] cap2_serve_q;

    // The whole access is done once its last step's work lands: for a store the
    // capture stage, for a load the routed words a cycle behind it.
    logic drain_done;
    assign drain_done = pend_is_load_q ? (cap2_valid_q && cap2_last_q)
                                       : (cap_valid_q  && cap_last_q);

    // A SHLD to x0 presents no writeback (the sim's loads_dropped_x0) and frees the
    // port where a SHST does.
    logic wb_expected;
    assign wb_expected = pend_is_load_q && (pend_dest_q != '0);

    // The only producer of completions_q: exactly the two conditions that free busy_q.
    // They are exclusive: a take is strictly later than its own access's drain.
    logic op_complete;
    assign op_complete = (drain_done && !wb_expected) || (wb_valid_q && wb_take);

    // ---- the store landing shadow ------------------------------------------
    // One bit per cycle of the write network's flight, pulsed on every presenting
    // cycle; quiescence reads it because a fast store's records land after busy_q
    // clears. The occupancy is not extended: a successor's first bank access comes
    // after the last landing (design note invariant 9).
    logic                simt_store_present;
    logic [WNET_LAT-1:0] wr_pipe_q;
    assign simt_store_present = fast_store_issue || slow_store_issue;

    // ==== State ====
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy_q         <= 1'b0;
            residual_q     <= '0;
            dlv_valid_q    <= 1'b0;
            dlv_serve_q    <= '0;
            dlv_bank_q     <= '0;
            dlv_bank_oh_q  <= '0;
            dlv_row_q      <= '0;
            dlv_oob_q      <= 1'b0;
            dlv_rem_q      <= '0;
            dlv2_valid_q   <= 1'b0;
            dlv2_last_q    <= 1'b0;
            dlv2_serve_q   <= '0;
            dlv2_bank_q    <= '0;
            dlv2_bank_oh_q <= '0;
            dlv2_row_q     <= '0;
            dlv2_oob_q     <= 1'b0;
            dlv2_wxor_q       <= '0;
            dlv2_win_pos_oh_q <= '0;
            dlv2_win_ph_oh_q  <= '0;
            cap_valid_q    <= 1'b0;
            cap_last_q     <= 1'b0;
            cap_serve_q    <= '0;
            cap_bank_q     <= '0;
            cap2_valid_q   <= 1'b0;
            cap2_last_q    <= 1'b0;
            cap2_serve_q   <= '0;
            lw_valid_q     <= 1'b0;
            pop_phase_q    <= '0;
            wr_pipe_q      <= '0;
            wb_valid_q     <= 1'b0;
            completions_q  <= '0;
        end else begin
            // Occupancy. fifo_pop implies !busy_q, so the arms cannot race.
            if (fifo_pop) begin
                busy_q <= 1'b1;
            end else if (drain_done && !wb_expected) begin
                busy_q <= 1'b0;
            end else if (wb_valid_q && wb_take) begin
                busy_q <= 1'b0;
            end

            // Completion accounting, off the same two conditions; wraps.
            if (op_complete) begin
                completions_q <= completions_q + COMP_ONE;
            end

            // The lane-phase sequencer.
            pop_phase_q <= pop_phase_d;

            // Residual: seeded at the pop, retired whole at a fast access's last
            // phase and one elected word at a time by a slow one's serve half.
            // Held across the phases so each phase's records read their own slice.
            if (fifo_pop) begin
                residual_q <= head_entry.active_mask;
            end else if (fast && fast_last_phase) begin
                residual_q <= '0;
            end else if (elect_serve) begin
                residual_q <= residual_q & ~drain_serve;
            end

            // E1 gathers while no leader is held; E2 serves against the held one.
            // A pop cannot interrupt an election: it requires !busy_q.
            lw_valid_q <= elect_gather;

            // Delivery rank 1: the election's result, at the E2 edge.
            dlv_valid_q <= elect_serve;
            if (elect_serve) begin
                dlv_serve_q   <= drain_serve;
                dlv_bank_q    <= lw_bank;
                dlv_bank_oh_q <= lw_bank_oh;
                dlv_row_q     <= lw_row;
                dlv_oob_q     <= lw_oob_q;
                dlv_rem_q     <= residual_q & ~drain_serve;
            end

            // Delivery rank 2, the bank-access cycle: the winner and last-step
            // verdict folded from rank 1, plus a pass-through of the rest.
            dlv2_valid_q <= dlv_valid_q;
            if (dlv_valid_q) begin
                dlv2_last_q    <= (dlv_rem_q == '0);
                dlv2_serve_q   <= dlv_serve_q;
                dlv2_bank_q    <= dlv_bank_q;
                dlv2_bank_oh_q <= dlv_bank_oh_q;
                dlv2_row_q     <= dlv_row_q;
                dlv2_oob_q     <= dlv_oob_q;
                // Truncation to the position width is exact:
                // (w & (BANKS-1)) ^ bank == (w ^ bank) & (BANKS-1); the phase rides
                // separately.
                dlv2_wxor_q       <= dlv_winner[SEL_W-1:0] ^ dlv_bank_q;
                dlv2_win_pos_oh_q <= dlv_win_pos_oh;
                dlv2_win_ph_oh_q  <= dlv_win_ph_oh;
            end

            // Capture stage: once per fast phase, naming that phase's lanes, or
            // from delivery rank 2. cap_bank_q steers the read network's
            // broadcast, which runs a cycle after the read.
            cap_valid_q <= fast_service || dlv2_valid_q;
            if (fast_service) begin
                cap_last_q  <= fast_last_phase;
                cap_serve_q <= residual_q & phase_lane_mask;
                cap_bank_q  <= '0;
            end else if (dlv2_valid_q) begin
                cap_last_q  <= dlv2_last_q;
                cap_serve_q <= dlv2_serve_q;
                cap_bank_q  <= dlv2_bank_q;
            end

            // The read network's alignment rank: the same bookkeeping one cycle
            // on, where the cut delivers the routed words.
            cap2_valid_q <= cap_valid_q;
            if (cap_valid_q) begin
                cap2_last_q  <= cap_last_q;
                cap2_serve_q <= cap_serve_q;
            end

            // The store landing shadow.
            wr_pipe_q <= {wr_pipe_q[WNET_LAT-2:0], simt_store_present};

            // Writeback buffer valid; a take is strictly later than its drain.
            if (drain_done && wb_expected) begin
                wb_valid_q <= 1'b1;
            end else if (wb_valid_q && wb_take) begin
                wb_valid_q <= 1'b0;
            end
        end
    end

    // no-reset: the pending entry is consumed only under busy_q / residual_q /
    // cap_valid_q, all of which reset, and the two pop-registered issue bits
    // only under just_popped_q (reset).
    always_ff @(posedge clk) begin
        if (fifo_pop) begin
            pend_is_load_q    <= head_entry.is_load;
            pend_warp_q       <= head_entry.warp;
            pend_dest_q       <= head_entry.dest;
            pend_word_q       <= head_lane_word;
            pend_st_q         <= head_entry.st_data;
            pend_ctrl_q       <= head_ctrl;
            pend_fast_load_q  <= head_ctrl.fast &&  head_entry.is_load;
            pend_fast_store_q <= head_ctrl.fast && !head_entry.is_load;
        end
    end

    // The election's GATHER rank. no-reset: the gathered leader is consumed
    // only under lw_valid_q (reset), which is what makes a cycle an E2.
    always_ff @(posedge clk) begin
        if (elect_gather) begin
            lw_word_q <= gather_word;
            lw_oob_q  <= gather_oob;
        end
    end

    // Result gather at the read network's output rank: each step writes the lanes it
    // retired; lane i reads position i & (BANKS-1) on either path, and an out-of-range
    // lane reads 0 (spec §5.7). Every slot clears on just_popped_q, a cycle after the
    // pop, so an inactive lane (§2.6) reads zero; the earliest capture write is t+3.
    //
    // no-reset: res_data_q leaves the unit as wb_data_q, qualified by
    // wb_valid_q (reset).
    logic [LANES*WORD_W-1:0] res_data_q;
    always_ff @(posedge clk) begin
        if (just_popped_q) begin
            res_data_q <= '0;
        end else if (cap2_valid_q && pend_is_load_q) begin
            for (int i = 0; i < LANES; i++) begin
                if (cap2_serve_q[i]) begin
                    res_data_q[i*WORD_W +: WORD_W] <=
                        lane_oob[i] ? '0
                                    : rnet_out[(i % BANKS)*WORD_W +: WORD_W];
                end
            end
        end
    end

    // ==== Committed-state outputs ====
    // Named _q because, like the sim's current_*() accessors, they are zero-logic
    // functions of committed registers; registering them would add a cycle the sim
    // lacks. Quiescence needs no sidecar term: an unarmed entry is already head-valid.
    assign strm_port_busy_q       = busy_q &&  pend_is_load_q;
    assign eng_wr_port_busy_q     = busy_q && !pend_is_load_q;
    assign store_path_quiescent_q = !fifo_head_valid_q &&
                                    !(busy_q && !pend_is_load_q) &&
                                    (wr_pipe_q == '0);

    assign wb_warp_q = pend_warp_q;
    assign wb_dest_q = pend_dest_q;
    assign wb_data_q = res_data_q;

endmodule
