// copy_engine — the asynchronous global->SMEM copy engine (the COPY unit): a command FIFO of
// CPASYNC descriptors drives a row walker that reads whole lines over the shared transport,
// buffers them, and writes each landed row into the scratchpad through the write network.
//
// Spec: §2.7, §2.7.2 (descriptor legality), §4.6.2 (walker, line buffers, row window, write
//   cadence, completion, freeze), §5.3.4 (id-range client), §5.7 (engine write client and
//   grant), §2.2 (TILE swizzle), §4.7 (registered writeback stall), §6.5 (drain).
// Sim mirror: `CopyEngine` (sim/src/timing/copy_engine.cpp); timing_discipline.md rows 7, 16,
//   24, 25, 26. Off-arbiter: presents nothing at the writeback arbiter and writes no GPRF.
//
// Ports:
//   stall               REGISTERED backward from the writeback arbiter; freezes the unit.
//   acc_*               REGISTERED forward: the dispatch face via `copy_dispatch` (no cycle).
//   fifo_*              REGISTERED forward to the scheduler's §4.3 copy-FIFO gate.
//   mem_rd_req_*        REGISTERED forward line-read request; acceptance is unconditional.
//   mem_rd_slot_staged  COMBINATIONAL backward: the cache claims the shared read slot.
//   mem_resp_*          REGISTERED forward show-ahead head in; COMBINATIONAL pop back.
//   fill_beat_*         REGISTERED forward, one presentation per beat, guaranteed accept.
//   eng_cl_*            COMBINATIONAL forward write-network client records (§5.7).
//   eng_owned_q         REGISTERED grant owned by this unit; eng_acquire COMBINATIONAL.
//   eng_wr_port_busy_q  REGISTERED backward from `smem_unit`; strm_owned_q from the streamer.
//   comp_*              REGISTERED forward completion pulse; delivery ignores `stall`.
//   busy_q              the §6.5 drain predicate over committed state.
//
// Parameters: FIFO_DEPTH >= 4 (`fifo_ram`). SINGLE_PORT selects §5.7's single-port ordering.
//
// Invariants:
//   1. Every staged action is gated by `!stall` except fill-beat capture (no backward wire).
//   2. A line buffer is freed only when its row's last group is presented (§4.6.2).
//   3. The formatter loads off the committed `row_ready_q`, so no buffer read meets the
//      write of the row's last beat.
//   4. Completions fire at a descriptor's last presentation, one per cycle, in FIFO order.
//   5. An out-of-scratchpad record is dropped and driven all-zero (§5.7).
//   6. No multiplier: every address step is a shift or an incremental add.
//   7. No line-residency check: rows that share a source line each re-fetch it (§4.6.2).
// Input contracts, unguarded: descriptors are legal by §2.7.2, including a row that fits the
//   line-buffer file; no push while `fifo_full_q`.
//
// Design note: resources/rtl_units/copy_engine.md
module copy_engine #(
    // Command-FIFO depth (spec §4.6.2's copy_fifo_depth). >= 4 (`fifo_ram`).
    parameter int unsigned FIFO_DEPTH = 16,
    // Single-port banks (spec §5.7's shared_mem_dual_port = false): ordered
    // streamer > engine > SIMT, so the engine may not acquire while the
    // streamer holds its grant. At dual-port banks `strm_owned_q` is not read.
    parameter bit SINGLE_PORT = 1'b0
) (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // ---- writeback-stall freeze (row 16) ---------------------------------
    // REGISTERED backward from the writeback arbiter; high = this cycle is
    // frozen. Gates the whole unit except fill-beat capture.
    input  logic                                       stall,

    // ---- descriptor accept (row 7) -----------------------------------------
    // REGISTERED forward: the dispatch face through `copy_dispatch`, which
    // adds no cycle. The descriptor is assembled at dispatch (spec §2.7.1).
    input  logic                                       acc_valid_q,
    input  logic [lsu_pkg::WARP_W-1:0]                 acc_warp_q,
    input  logic [31:0]                                acc_g_q,      // source base
    input  logic [31:0]                                acc_d_q,      // dest base
    input  logic [31:0]                                acc_s_q,      // row stride
    input  logic [15:0]                                acc_l_q,      // row bytes
    input  logic [11:0]                                acc_r_q,      // rows
    input  logic [3:0]                                 acc_mode_q,   // 0 LINEAR, 1 TILE

    // Occupancy out (REGISTERED forward): the scheduler's copy-FIFO gate
    // (row 25c). `fifo_pushes_q` is a committed push count that wraps, so
    // in-flight = issued total minus this is modular. No push while full.
    output logic                                       fifo_full_q,
    output logic [$clog2(FIFO_DEPTH+1)-1:0]            fifo_size_q,
    output logic [$clog2(FIFO_DEPTH+1):0]              fifo_pushes_q,

    // ---- external-memory transport client (row 24, spec §5.3.4) ----------
    // REGISTERED forward, a one-cycle presentation per line read; acceptance
    // is unconditional. The id is the full transport id: this unit owns its
    // id range in both directions, so the cluster mux does not know it.
    output logic                                       mem_rd_req_valid_q,
    output logic [lsu_pkg::ADDR_W-1:0]                 mem_rd_req_addr_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]               mem_rd_req_id_q,

    // COMBINATIONAL backward from the cluster's read-slot mux; high = the
    // cache stages a request this cycle, and this unit then stages none. Same
    // information as the sim's `next_read_request_staged()` peek.
    input  logic                                       mem_rd_slot_staged,

    // Response-metadata head in (REGISTERED forward, show-ahead) and its
    // COMBINATIONAL backward pop. The cache leaves copy-range heads un-popped
    // and this unit pops exactly those.
    input  logic                                       mem_resp_valid_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]               mem_resp_id_q,
    output logic                                       mem_resp_pop,

    // Fill beats in (REGISTERED forward, one presentation per beat,
    // guaranteed accept, no backward wire). Beats in this unit's id range are
    // captured, frozen cycle or not.
    input  logic                                       fill_beat_valid_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]               fill_beat_id_q,
    input  logic [$clog2(lsu_pkg::LINE_BEATS)-1:0]     fill_beat_idx_q,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]             fill_beat_data_q,

    // ---- scratchpad write edge (row 25, spec §5.7) -----------------------
    // `smem_unit`'s write-network client group (ENG_WRITE_CLIENT = 1).
    // `eng_cl_rec` is in source-slot order, slot s at [s*WREC_W +: WREC_W],
    // each record {valid, row, data}; COMBINATIONAL off the formatter's flops
    // into the network's input rank. Records reach the bank ports
    // `smem_unit`'s WNET_LAT cycles later. `eng_cl_en` only under the grant.
    output logic                                       eng_cl_en,
    output logic [smem_pkg::BANKS*smem_pkg::WREC_W-1:0] eng_cl_rec,
    output logic [smem_pkg::BANK_SEL_W-1:0]            eng_cl_mode,
    output logic [smem_pkg::BANK_SEL_W-1:0]            eng_cl_value,

    // Grant out (REGISTERED forward; the requester owns the grant register)
    // plus the COMBINATIONAL acquire wire, which closes the same-cycle tie
    // in the engine's favour (absolute priority over SHST).
    output logic                                       eng_owned_q,
    output logic                                       eng_acquire,

    // REGISTERED backward from `smem_unit`: a store is mid-drain on the write
    // ports. Acquire waits for it, so a draining SHST is never truncated.
    input  logic                                       eng_wr_port_busy_q,

    // REGISTERED backward from the tensor streamer: its grant. Read only under
    // SINGLE_PORT; unused at dual-port banks, kept so both share a port list.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                                       strm_owned_q,
    /* verilator lint_on UNUSEDSIGNAL */

    // ---- completion (row 26) ----------------------------------------------
    // REGISTERED forward, a one-cycle pulse per descriptor, the cycle after
    // its last group is presented; at most one per cycle, in FIFO arrival
    // order (spec §4.6.2's RTL obligation). The delivery register ignores
    // `stall` because the scoreboard commits un-gated (§4.6.2, §8); its
    // source `desc_done` is frozen, so no completion is generated frozen.
    output logic                                       comp_valid_q,
    output logic [lsu_pkg::WARP_W-1:0]                 comp_warp_q,

    // The drain predicate (spec §4.6.2 Drain / §6.5): a queued descriptor, a
    // started row, or a resident line. Combinational over committed state
    // only, so stable for the whole cycle.
    output logic                                       busy_q
);

    // ---- geometry, aliased once ------------------------------------------
    localparam int unsigned WARP_W     = lsu_pkg::WARP_W;
    localparam int unsigned ADDR_W     = lsu_pkg::ADDR_W;
    localparam int unsigned ID_W       = lsu_pkg::MEM_ID_W;
    localparam int unsigned NUM_MSHRS  = lsu_pkg::NUM_MSHRS;
    localparam int unsigned SLOTS      = lsu_pkg::COPY_MAX_INFLIGHT;
    localparam int unsigned LINE_BYTES = lsu_pkg::LINE_BYTES;
    localparam int unsigned BEATS      = lsu_pkg::LINE_BEATS;
    localparam int unsigned AVL_W      = lsu_pkg::AVL_DATA_W;

    localparam int unsigned BANKS      = smem_pkg::BANKS;
    localparam int unsigned WORD_W     = smem_pkg::WORD_W;
    localparam int unsigned WREC_W     = smem_pkg::WREC_W;
    localparam int unsigned SEL_W      = smem_pkg::BANK_SEL_W;
    localparam int unsigned ROW_W      = smem_pkg::BANK_ROW_W;
    localparam int unsigned SM_WORD_W  = smem_pkg::WORD_IN_W;

    // Every address in this unit is a word index: descriptor legality makes
    // every base and stride word-aligned (spec §2.7.2).
    localparam int unsigned WADDR_W    = 30;
    localparam int unsigned LINE_WORDS = LINE_BYTES / 4;
    localparam int unsigned LW_W       = $clog2(LINE_WORDS);
    localparam int unsigned LADR_W     = ADDR_W - $clog2(LINE_BYTES);
    localparam int unsigned BEAT_WORDS = AVL_W / WORD_W;
    localparam int unsigned BEAT_W     = $clog2(BEATS);
    localparam int unsigned HALF_SEL_W = $clog2(BANKS);

    // Line-buffer file: one entry per HALF LINE.
    localparam int unsigned ENT_DEPTH  = SLOTS * 2;
    localparam int unsigned ENT_AW     = $clog2(ENT_DEPTH);
    localparam int unsigned SLOT_W     = $clog2(SLOTS);
    localparam int unsigned SLOT_CNT_W = $clog2(SLOTS + 1);

    // Row window: COPY_MAX_INFLIGHT + 1 started-but-unwritten rows, one more
    // than the line budget so the buffers always bind first (spec §4.6.2).
    localparam int unsigned RWIN       = SLOTS + 1;
    localparam int unsigned RW_PTR_W   = $clog2(RWIN);
    localparam int unsigned RW_CNT_W   = $clog2(RWIN + 1);
    localparam int unsigned LN_W       = SLOT_CNT_W;

    // Descriptor field widths (spec §2.7.1's packed shape).
    localparam int unsigned L_W        = 16;
    localparam int unsigned R_W        = 12;
    localparam int unsigned MODE_W     = 4;
    localparam int unsigned WORDS_W    = L_W - 2;
    localparam int unsigned HALVES_W   = $clog2(2*SLOTS + 1);

    // Per-record destination arithmetic runs on a LO_W-bit low field and a
    // UP_W-bit upper field of the SM_WORD_W-bit scratchpad word index. LO_W
    // covers every per-record offset (up to TILE_OFF_HI) and both operands of
    // the §2.2 swizzle, which XORs word-address bits [8:6] onto [4:2].
    localparam int unsigned LO_W        = 9;
    localparam int unsigned UP_W        = SM_WORD_W - LO_W;
    localparam int unsigned TILE_OFF_HI = (((BANKS-1) >> 2) << 6) + 3; // 195

    // A source word index into {this entry, held entry}: rot + k, at most
    // 2*BANKS - 2, and the bit offset that selects it out of the pair.
    localparam int unsigned SRC_IDX_W = $clog2(2*BANKS);
    localparam int unsigned SRC_OFF_W = $clog2(2*BANKS*WORD_W);

    // Command-FIFO record, packed low to high.
    localparam int unsigned REC_WARP_LSB = 0;
    localparam int unsigned REC_G_LSB    = REC_WARP_LSB + WARP_W;
    localparam int unsigned REC_D_LSB    = REC_G_LSB + 32;
    localparam int unsigned REC_S_LSB    = REC_D_LSB + 32;
    localparam int unsigned REC_L_LSB    = REC_S_LSB + 32;
    localparam int unsigned REC_R_LSB    = REC_L_LSB + L_W;
    localparam int unsigned REC_MODE_LSB = REC_R_LSB + R_W;
    localparam int unsigned REC_W        = REC_MODE_LSB + MODE_W;

    // Constants in their port widths. RWIN_M1 exists because only a plain
    // identifier may be sliced (rtl_coding_standard.md § The subset).
    localparam int unsigned RWIN_M1 = RWIN - 1;

    localparam logic [ID_W-1:0]       ID_BASE      = NUM_MSHRS[ID_W-1:0];
    localparam logic [RW_PTR_W-1:0]   RW_PTR_LAST  = RWIN_M1[RW_PTR_W-1:0];
    localparam logic [RW_CNT_W-1:0]   RW_CNT_MAX   = RWIN[RW_CNT_W-1:0];
    localparam logic [SLOT_CNT_W-1:0] SLOT_CNT_MAX = SLOTS[SLOT_CNT_W-1:0];
    localparam logic [WORDS_W-1:0]    GROUP_WORDS  = BANKS[WORDS_W-1:0];

    // Elaboration guards: a violated guard instantiates a module that does not
    // exist, so elaboration fails under the guard's name.
    genvar gl;
    genvar gs;
    genvar gi;
    genvar gp;
    genvar gk;
    genvar gk2;
    genvar gb;
    genvar gj;
    genvar gr;
    generate
    if (LINE_WORDS != 2*BANKS) begin : g_line_guard
        copy_engine_line_must_be_two_bank_rows_wide u_static_assert ();
    end
    // The narrow arithmetic and swizzle are written at bank = word address
    // [3:0], row = [12:4], swizzle [8:6] onto [4:2].
    if ((SEL_W + ROW_W) != SM_WORD_W) begin : g_word_field_guard
        copy_engine_bank_and_row_must_partition_the_scratchpad_word_index
            u_static_assert ();
    end
    if ((SEL_W != 4) || (ROW_W != 9) || (LO_W != 9)) begin : g_swizzle_guard
        copy_engine_swizzle_bit_positions_are_written_at_bank_four_row_nine
            u_static_assert ();
    end
    if (TILE_OFF_HI >= (1 << LO_W)) begin : g_tile_off_guard
        copy_engine_tile_word_offsets_must_fit_the_narrow_low_field
            u_static_assert ();
    end
    if (2*BEAT_WORDS != BANKS) begin : g_beat_guard
        copy_engine_beat_must_be_half_a_bank_row u_static_assert ();
    end
    if (SLOTS != (1 << SLOT_W)) begin : g_slot_guard
        copy_engine_inflight_depth_must_be_a_power_of_two u_static_assert ();
    end
    // The id space (the L1's [0, NUM_MSHRS), this unit's
    // [NUM_MSHRS, NUM_MSHRS + SLOTS)) fits ID_W bits (spec §5.3.4); past it an
    // id would wrap onto an MSHR's. With g_slot_guard it makes ID_W > SLOT_W, which
    // the high-bit sinks of slot differences in `unused_sink` need.
    if ((NUM_MSHRS < 1) || ((NUM_MSHRS + SLOTS) > (1 << ID_W))) begin : g_id_space_guard
        copy_engine_read_id_space_must_fit_the_transport_id_field
            u_static_assert ();
    end
    if (FIFO_DEPTH < 4) begin : g_fifo_guard
        copy_engine_command_fifo_needs_at_least_four_entries u_static_assert ();
    end
    endgenerate

    // =====================================================================
    // Command FIFO (spec §4.6.2)
    // =====================================================================
    // `fifo_ram`: a wide, shallow queue with one push and one pop per
    // descriptor belongs in RAM rather than fabric.
    logic             fifo_pop;
    logic             fifo_head_valid_q;
    logic [REC_W-1:0] fifo_head_q;

    fifo_ram #(
        .WIDTH (REC_W),
        .DEPTH (FIFO_DEPTH)
    ) u_cmd_fifo (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (acc_valid_q),
        .push_data    ({acc_mode_q, acc_r_q, acc_l_q,
                        acc_s_q, acc_d_q, acc_g_q, acc_warp_q}),
        .head_valid_q (fifo_head_valid_q),
        .head_data_q  (fifo_head_q),
        .full_q       (fifo_full_q),
        .size_q       (fifo_size_q),
        .pushes_q     (fifo_pushes_q),
        .pop          (fifo_pop),
        .stall        (stall)
    );

    // The head descriptor: only its rows are in flight (spec §4.6.2).
    logic [WARP_W-1:0]  hd_warp;
    logic [31:0]        hd_g;
    logic [31:0]        hd_d;
    logic [31:0]        hd_s;
    logic [L_W-1:0]     hd_l;
    logic [R_W-1:0]     hd_r;
    logic [MODE_W-1:0]  hd_mode;
    logic               hd_tile;

    assign hd_warp = fifo_head_q[REC_WARP_LSB +: WARP_W];
    assign hd_g    = fifo_head_q[REC_G_LSB    +: 32];
    assign hd_d    = fifo_head_q[REC_D_LSB    +: 32];
    assign hd_s    = fifo_head_q[REC_S_LSB    +: 32];
    assign hd_l    = fifo_head_q[REC_L_LSB    +: L_W];
    assign hd_r    = fifo_head_q[REC_R_LSB    +: R_W];
    assign hd_mode = fifo_head_q[REC_MODE_LSB +: MODE_W];
    assign hd_tile = (hd_mode == 4'd1);

    // Word views of the descriptor; the low two bits are zero by legality.
    logic [WADDR_W-1:0] hd_gw;
    logic [WADDR_W-1:0] hd_dw;
    logic [WADDR_W-1:0] hd_sw;
    logic [WORDS_W-1:0] hd_words;

    assign hd_gw    = hd_g[31:2];
    assign hd_dw    = hd_d[31:2];
    assign hd_sw    = hd_s[31:2];
    assign hd_words = hd_l[L_W-1:2];

    // =====================================================================
    // Row window — the bounded circular list of started rows
    // =====================================================================
    // Per row: its line count, its outstanding line count, and whether it
    // ends the descriptor. Everything else is stepped incrementally in the
    // two walkers.
    logic [RWIN*LN_W-1:0] rw_nlines_q;
    logic [RWIN*LN_W-1:0] rw_out_q;
    logic [RWIN-1:0]      rw_last_q;
    logic [RW_PTR_W-1:0]  rw_head_q;
    logic [RW_PTR_W-1:0]  rw_tail_q;
    logic [RW_PTR_W-1:0]  rw_back_q;   // index of the newest entry
    logic [RW_CNT_W-1:0]  rw_cnt_q;

    // The window's next state, read by the registers and by the look-ahead
    // readiness predicate.
    logic [RWIN*LN_W-1:0] rw_out_d;
    logic [RW_PTR_W-1:0]  rw_head_d;
    logic [RW_CNT_W-1:0]  rw_cnt_d;

    // Threshold flags beside their counters, updated on the same edge: per
    // entry, outstanding count == 0 / == 1; per window, depth >= 1 / 2 / 3.
    logic [RWIN-1:0] rw_z0_q;
    logic [RWIN-1:0] rw_z1_q;
    logic            rw_cnt_ge1_q;
    logic            rw_cnt_ge2_q;
    logic            rw_cnt_ge3_q;

    logic [LN_W-1:0] front_nlines;
    logic            front_last;

    // The front entry's shape, read at the head pointer.
    always_comb begin
        front_nlines = rw_nlines_q[0 +: LN_W];
        front_last   = rw_last_q[0];
        for (int i = 1; i < RWIN; i++) begin
            if (rw_head_q == i[RW_PTR_W-1:0]) begin
                front_nlines = rw_nlines_q[i*LN_W +: LN_W];
                front_last   = rw_last_q[i];
            end
        end
    end

    // =====================================================================
    // (a) Response drain — one copy-range head per cycle (spec §5.3.4)
    // =====================================================================
    logic              resp_mine;
    logic              resp_fire;
    logic [SLOT_W-1:0] resp_slot;

    assign resp_mine = mem_resp_valid_q && (mem_resp_id_q >= ID_BASE);
    assign resp_fire = resp_mine && !stall;
    assign mem_resp_pop = resp_fire;

    // The slot is id - ID_BASE; a low-bit slice would alias when NUM_MSHRS
    // is not a multiple of SLOTS.
    logic [ID_W-1:0] resp_slot_full;
    assign resp_slot_full = mem_resp_id_q - ID_BASE;
    assign resp_slot      = resp_slot_full[SLOT_W-1:0];

    // Slot -> row-window index, written at the issue that claimed the slot.
    logic [SLOTS*RW_PTR_W-1:0] slot_row_q;
    logic [RW_PTR_W-1:0]       resp_row_idx;

    always_comb begin
        resp_row_idx = slot_row_q[0 +: RW_PTR_W];
        for (int s = 1; s < SLOTS; s++) begin
            if (resp_slot == s[SLOT_W-1:0]) begin
                resp_row_idx = slot_row_q[s*RW_PTR_W +: RW_PTR_W];
            end
        end
    end

    // =====================================================================
    // (c) Row walker — the AGU (spec §4.6.2)
    // =====================================================================
    logic [R_W-1:0]     iw_row_q;      // next row index to start
    logic [WADDR_W-1:0] iw_srcw_q;     // its source WORD base (steps by S)
    logic [LADR_W-1:0]  iw_line_q;     // next covering line of the newest row
    logic [LN_W-1:0]    iw_unissued_q; // its covering lines not yet requested
    logic               iw_un_z0_q;    // iw_unissued_q == 0
    logic               iw_un_z1_q;    // iw_unissued_q == 1

    // Row-counter flags: `iw_first_q` is `iw_row_q == 0`; `iw_more_q` is
    // `iw_row_q < hd_r` while `iw_row_q != 0`, and `iw_first_q` shorts it at
    // 0 because R >= 1 (spec §2.7.2). Exactness: the design note, invariant 8.
    logic               iw_first_q;
    logic               iw_more_q;
    logic               iw_last_start;   // the push starting the LAST row
    logic [WADDR_W-1:0] row_srcw;

    assign row_srcw      = iw_first_q ? hd_gw : iw_srcw_q;
    assign iw_last_start = (iw_row_q + {{(R_W-1){1'b0}}, 1'b1}) == hd_r;

    // Covering line reads for the row, ceil((offset_in_line + L) /
    // LINE_BYTES), in words. Carried at LN_W bits; the bits above are zero by
    // the row-fits-the-buffer-file contract and are sunk.
    logic [WORDS_W+LW_W:0] row_span;
    logic [WORDS_W:0]      row_nlines_full;
    logic [LN_W-1:0]       row_nlines;

    assign row_span = {{(WORDS_W){1'b0}}, row_srcw[LW_W-1:0]}
                    + {{(LW_W){1'b0}}, hd_words}
                    + {{(WORDS_W+LW_W-4){1'b0}}, 5'd31};
    assign row_nlines_full = row_span[WORDS_W+LW_W:LW_W];
    assign row_nlines      = row_nlines_full[LN_W-1:0];

    // Line-buffer slots are a ring: lines issue and retire in (row, line)
    // order, so a row's k-th line is at its first slot + k. The free pointer
    // advances by a row's line count when the row is written (spec §4.6.2).
    logic [SLOT_W-1:0]     slot_alloc_q;
    logic [SLOT_W-1:0]     slot_free_q;
    logic [SLOT_CNT_W-1:0] slot_cnt_q;

    logic have_line;
    logic can_start_row;
    logic row_start;
    logic line_issue;
    logic rw_push;

    assign have_line     = (rw_cnt_q != '0) && (iw_unissued_q != '0);
    assign can_start_row = (iw_unissued_q == '0) && (rw_cnt_q != RW_CNT_MAX)
                           && (iw_first_q || iw_more_q);
    assign row_start     = !have_line && can_start_row;

    assign line_issue = fifo_head_valid_q && !stall && !mem_rd_slot_staged
                        && (slot_cnt_q != SLOT_CNT_MAX)
                        && (have_line || can_start_row);
    assign rw_push    = line_issue && row_start;

    logic [LADR_W-1:0]   issue_line;
    logic [RW_PTR_W-1:0] issue_row_idx;

    assign issue_line    = row_start ? row_srcw[WADDR_W-1:LW_W] : iw_line_q;
    assign issue_row_idx = row_start ? rw_tail_q : rw_back_q;

    // =====================================================================
    // Line-buffer file — BANKS lanes of prim_ram_sdp, one per word position
    // =====================================================================
    // An entry is a half line, addressed {slot, half}; line word w is at lane
    // w mod BANKS of half w / BANKS. A beat fills one half's lower or upper
    // lanes, and one entry read yields a whole bank-row group.
    logic [ENT_AW-1:0]        ram_waddr;
    logic [BANKS-1:0]         ram_wen;
    logic [BANKS*WORD_W-1:0]  ram_wdata;
    logic                     ram_ren;
    logic [ENT_AW-1:0]        ram_raddr;
    logic [BANKS*WORD_W-1:0]  ram_rdata;

    logic              beat_mine;
    logic [ID_W-1:0]   beat_slot_full;
    logic [SLOT_W-1:0] beat_slot;

    assign beat_mine      = fill_beat_valid_q && (fill_beat_id_q >= ID_BASE);
    assign beat_slot_full = fill_beat_id_q - ID_BASE;
    assign beat_slot      = beat_slot_full[SLOT_W-1:0];
    assign ram_waddr      = {beat_slot, fill_beat_idx_q[BEAT_W-1]};

    // Must be 0: only then does a withheld `ren` hold `rdata_q` across a
    // freeze for the `hold_q` capture after it (design note, invariant 4).
    localparam int LB_OUTPUT_REG = 0;

    generate
    if (LB_OUTPUT_REG != 0) begin : g_line_buffer_output_reg_guard
        copy_engine_line_buffers_must_bypass_the_wrapper_output_register
            u_static_assert ();
    end
    for (gl = 0; gl < BANKS; gl++) begin : g_lane
        localparam int unsigned LANE_HI = (gl >= (BANKS/2)) ? 1 : 0;
        localparam int unsigned BEAT_LANE = gl % (BANKS/2);

        // Even beats carry the low half of a bank row, odd beats the high
        // half; lane l always reads beat word l mod (BANKS/2).
        assign ram_wen[gl] = beat_mine
                             && (fill_beat_idx_q[0] == LANE_HI[0]);
        assign ram_wdata[gl*WORD_W +: WORD_W] =
            fill_beat_data_q[BEAT_LANE*WORD_W +: WORD_W];

        prim_ram_sdp #(
            .WIDTH      (WORD_W),
            .DEPTH      (ENT_DEPTH),
            .OUTPUT_REG (LB_OUTPUT_REG)
        ) u_buf (
            .clk     (clk),
            .wen     (ram_wen[gl]),
            .waddr   (ram_waddr),
            .wdata   (ram_wdata[gl*WORD_W +: WORD_W]),
            .ren     (ram_ren),
            .raddr   (ram_raddr),
            .rdata_q (ram_rdata[gl*WORD_W +: WORD_W])
        );
    end
    endgenerate

    // =====================================================================
    // Front-row walker — the incremental state the formatter loads from
    // =====================================================================
    // The front row's source and destination bases, stepped as rows retire.
    // `slot_free_q` is the front row's first slot.
    logic [WADDR_W-1:0] fr_srcw_q;
    logic [WADDR_W-1:0] fr_dstw_q;
    logic [WADDR_W-1:0] fr_grpw_q;   // TILE: the 16-row band's base
    logic [R_W-1:0]     fr_row_q;

    // The descriptor's mode and row length, snapshotted at `fr_load` so no
    // formatter path reads the FIFO head. Never stale at `fmt_load`: the
    // design note, invariant 9.
    logic               fr_tile_q;
    logic [WORDS_W-1:0] fr_words_q;  // the descriptor's row length, in words

    // `fr_dstw_q`'s out-of-scratchpad verdicts: its bits above SM_WORD_W are
    // all zero / all one.
    logic               fr_hi_zero_q;
    logic               fr_hi_ones_q;

    // The next row's destination base. LINEAR packs rows contiguously; TILE
    // steps four words per row inside a band and rebases to the next band
    // every sixteenth row (spec §2.7.2). The band stride L*4 words is a shift.
    logic [WADDR_W-1:0] fr_grp_step;
    // Kept so the late `fr_load` / `row_pop` select follows the adders rather
    // than feeding them; timing-driven, undoing it needs a fit.
    (* keep = 1, dont_touch = "yes" *) logic [WADDR_W-1:0] fr_dstw_next;
    (* keep = 1, dont_touch = "yes" *) logic [WADDR_W-1:0] fr_grpw_next;

    assign fr_grp_step = fr_grpw_q + {{(WADDR_W-L_W-2){1'b0}}, hd_l, 2'b0};

    always_comb begin
        fr_grpw_next = fr_grpw_q;
        fr_dstw_next = fr_dstw_q + {{(WADDR_W-WORDS_W){1'b0}}, hd_words};
        if (hd_tile) begin
            if (fr_row_q[3:0] == 4'hF) begin
                fr_grpw_next = fr_grp_step;
                fr_dstw_next = fr_grp_step;
            end else begin
                fr_dstw_next = fr_dstw_q + {{(WADDR_W-3){1'b0}}, 3'd4};
            end
        end
    end

    logic [LN_W-1:0] iw_unissued_next;

    always_comb begin
        iw_unissued_next = iw_unissued_q;
        if (line_issue) begin
            iw_unissued_next = row_start ? (row_nlines - {{(LN_W-1){1'b0}}, 1'b1})
                                         : (iw_unissued_q - {{(LN_W-1){1'b0}}, 1'b1});
        end
    end

    // =====================================================================
    // Readiness — the front row has landed WHOLE (spec §4.6.2)
    // =====================================================================
    // "The window is non-empty, the front row has nothing outstanding, and
    // every line it needs has been issued." Only the newest row can have
    // unissued lines. `row_ready_q` is this predicate evaluated on the
    // window's next state and flopped, so at T it equals the predicate on the
    // committed state at T (design note, invariant 10).
    logic front_all_issued_d;
    logic row_ready_d;
    logic row_ready_q;
    logic front_zero_d;
    logic rw_cnt_nz_d;
    logic rw_cnt_gt1_d;
    logic iw_un_zero_d;
    logic row_pop;

    // The next-state head entry's zero test, from its carried flags: an
    // incremented entry is non-zero next cycle; any other is zero next cycle
    // when at 1 with a decrement landing or at 0 without one (design note,
    // invariant 11).
    logic front_z0_d;
    logic front_z1_d;
    logic sel_inc_head;
    logic sel_dec_head;

    always_comb begin
        front_z0_d = rw_z0_q[0];
        front_z1_d = rw_z1_q[0];
        for (int i = 1; i < RWIN; i++) begin
            if (rw_head_d == i[RW_PTR_W-1:0]) begin
                front_z0_d = rw_z0_q[i];
                front_z1_d = rw_z1_q[i];
            end
        end
    end

    assign sel_inc_head = line_issue && (issue_row_idx == rw_head_d);
    assign sel_dec_head = resp_fire  && (resp_row_idx  == rw_head_d);
    assign front_zero_d = !sel_inc_head
                          && (sel_dec_head ? front_z1_d : front_z0_d);

    // Next-state window depth >= 1 and > 1: a push or a pop moves the count by
    // one, so each is a choice among the registered thresholds.
    assign rw_cnt_nz_d  = (rw_push && !row_pop) ? 1'b1
                        : (row_pop && !rw_push) ? rw_cnt_ge2_q
                                                : rw_cnt_ge1_q;
    assign rw_cnt_gt1_d = (rw_push && !row_pop) ? rw_cnt_ge1_q
                        : (row_pop && !rw_push) ? rw_cnt_ge3_q
                                                : rw_cnt_ge2_q;

    // "Every line the front row needs has been issued": true outright when the
    // window is deeper than one, else the newest row's unissued count is zero.
    assign iw_un_zero_d = line_issue
                          ? (row_start ? (row_nlines == {{(LN_W-1){1'b0}}, 1'b1})
                                       : iw_un_z1_q)
                          : iw_un_z0_q;

    assign front_all_issued_d = rw_cnt_gt1_d || iw_un_zero_d;
    assign row_ready_d = rw_cnt_nz_d && front_zero_d && front_all_issued_d;

    // =====================================================================
    // The formatter — entry prefetch, field staging, record presentation
    // =====================================================================
    // Ranks: rank 1 (`st_*`) computes a group's per-record fields, rank 2
    // (`pl_*`) places them by destination bank, and the presentation selects
    // the line data. `fmt_dstw_q` / `fmt_words_q` lead the presented group by two.
    logic                    fmt_active_q;
    logic [1:0]              fmt_pre_q;     // 2 = primed
    logic [ENT_AW-1:0]       fmt_addr_q;    // next entry to read
    logic [HALVES_W-1:0]     fmt_halves_q;  // entries of this row still unread
    logic [SEL_W-1:0]        fmt_rot_q;     // per-ROW word rotate
    logic [WADDR_W-1:0]      fmt_dstw_q;    // the ENTERING group's dest base
    logic [WORDS_W-1:0]      fmt_words_q;   // source words left AT that group
    logic                    fmt_hi_zero_q; // its out-of-scratchpad verdicts
    logic                    fmt_hi_ones_q;
    logic [BANKS*WORD_W-1:0] hold_q;        // the previously read entry

    // RANK 1 — each source word's destination row and its destination bank as
    // a valid-ANDed one-hot, so rank 2's placement is a transpose.
    logic [BANKS*BANKS-1:0] st_oh_q;
    logic [BANKS*ROW_W-1:0] st_row_q;
    logic                   st_last_q;

    // RANK 2 — the fields placed at their destination bank, for the group
    // presented this cycle; `pl_src_q` is each position's composed word index.
    logic [BANKS-1:0]           pl_valid_q;
    logic [BANKS*ROW_W-1:0]     pl_row_q;
    logic [BANKS*SRC_IDX_W-1:0] pl_src_q;
    logic                       pl_last_q;

    // Loads off the committed `row_ready_q`, one cycle after the pop, so the
    // first read follows the last beat's write (design note, invariant 3).
    logic fmt_load;
    assign fmt_load = !fmt_active_q && row_ready_q && !stall;

    // Load values, read straight off the front-row walker.
    logic [ENT_AW-1:0]   fmt_addr0;
    logic [HALVES_W-1:0] fmt_halves0;

    assign fmt_addr0   = {slot_free_q, fr_srcw_q[HALF_SEL_W]};
    assign fmt_halves0 = {front_nlines, 1'b0}
                       - {{(HALVES_W-1){1'b0}}, fr_srcw_q[HALF_SEL_W]};

    logic fmt_primed;
    logic present;
    logic fmt_step;
    logic fmt_adv;
    logic fmt_pipe;
    logic pend_last;

    assign fmt_primed = fmt_active_q && (fmt_pre_q == 2'd2);
    assign present    = fmt_primed && eng_owned_q && !stall;

    // One entry read per priming cycle and per presented group, clamped to
    // the front row's own half-lines. The `!stall` term withholds `ren` so
    // `rdata_q` holds across a freeze for `hold_q` (design note, invariant 4).
    assign fmt_step = !stall
                      && (fmt_load
                          || (fmt_active_q
                              && ((fmt_pre_q != 2'd2) || present)));
    assign ram_ren   = fmt_load ? 1'b1 : (fmt_step && (fmt_halves_q != '0));
    assign ram_raddr = fmt_load ? fmt_addr0 : fmt_addr_q;

    // The group advance: the last priming cycle plus every presentation; the
    // cycle `hold_q` captures. Its consumers are all `!stall`-guarded.
    assign fmt_adv = fmt_active_q && ((fmt_pre_q == 2'd1) || present);

    // The field-pipeline shift: the group advance plus the load cycle, on
    // which the row's first group enters rank 1.
    assign fmt_pipe = fmt_load || fmt_adv;

    // The entry pair the presented group's words are selected out of.
    logic [2*BANKS*WORD_W-1:0] rot_src;
    assign rot_src = {ram_rdata, hold_q};

    // ---- rank 1's source: the group entering the pipeline -------------------
    // The front-row walker on the load cycle, the formatter's registers after;
    // those registers are this source stepped by one group.
    logic [WADDR_W-1:0] stg_dstw;
    logic [WADDR_W-1:0] fmt_dstw_d;
    logic [WORDS_W-1:0] stg_words;
    logic [SEL_W-1:0]   stg_rot;

    // Fan-out split of the rank-1 source select into LOAD_REPL bands of
    // records, each off its own kept copy of `fmt_load`; behaviour is identical
    // at any value. Timing-driven, undoing it needs a fit.
    localparam int unsigned LOAD_REPL = 4;
    localparam int unsigned BAND_RECS = BANKS / LOAD_REPL;

    (* keep = 1, dont_touch = "yes" *) logic [LOAD_REPL-1:0] fmt_load_x;

    // Band 0 also serves the non-per-record consumers: the register updates
    // and `pend_last`.
    assign stg_dstw  = fmt_load_x[0] ? fr_dstw_q : fmt_dstw_q;
    // One group on: what `fmt_dstw_q` takes, and what its verdicts are read off.
    assign fmt_dstw_d = stg_dstw
                      + (fr_tile_q ? {{(WADDR_W-9){1'b0}}, 9'd256}
                                   : {{(WADDR_W-5){1'b0}}, 5'd16});
    assign stg_words = fmt_load_x[0] ? fr_words_q : fmt_words_q;
    assign stg_rot   = fmt_load_x[0] ? fr_srcw_q[SEL_W-1:0] : fmt_rot_q;

    assign pend_last = (stg_words <= GROUP_WORDS);

    // ---- rank 1: the entering group's base, resolved once per band ----------
    // The low field the records step, the upper field and its increment, and
    // the two high-field tests the out-of-range verdict needs.
    logic [LOAD_REPL*LO_W-1:0]    pend_lo_x;
    logic [LOAD_REPL*UP_W-1:0]    pend_up_x;
    logic [LOAD_REPL*UP_W-1:0]    pend_up_p1_x;
    logic [LOAD_REPL-1:0]         pend_up_ones_x;
    logic [LOAD_REPL-1:0]         pend_hi_zero_x;
    logic [LOAD_REPL-1:0]         pend_hi_ones_x;
    logic [LOAD_REPL*WORDS_W-1:0] pend_words_x;

    generate
    for (gb = 0; gb < LOAD_REPL; gb++) begin : g_band
        // Only the scratchpad-index bits; the high field reaches a record only
        // through the two registered verdicts.
        logic [SM_WORD_W-1:0] band_dstw;

        assign fmt_load_x[gb] = fmt_load;
        assign band_dstw      = fmt_load_x[gb] ? fr_dstw_q[SM_WORD_W-1:0]
                                               : fmt_dstw_q[SM_WORD_W-1:0];

        assign pend_lo_x[gb*LO_W +: LO_W]    = band_dstw[LO_W-1:0];
        assign pend_up_x[gb*UP_W +: UP_W]    = band_dstw[SM_WORD_W-1:LO_W];
        assign pend_up_p1_x[gb*UP_W +: UP_W] = band_dstw[SM_WORD_W-1:LO_W]
                                             + {{(UP_W-1){1'b0}}, 1'b1};
        assign pend_up_ones_x[gb]            = &band_dstw[SM_WORD_W-1:LO_W];
        // Each arm carries its own registered high-field verdicts, so only a
        // 1-bit select follows the source select.
        assign pend_hi_zero_x[gb] = fmt_load_x[gb] ? fr_hi_zero_q : fmt_hi_zero_q;
        assign pend_hi_ones_x[gb] = fmt_load_x[gb] ? fr_hi_ones_q : fmt_hi_ones_q;

        assign pend_words_x[gb*WORDS_W +: WORDS_W] =
            fmt_load_x[gb] ? fr_words_q : fmt_words_q;
    end
    endgenerate

    // Per-word destination bank, row and validity. `k` is the word's index in
    // the group, so each offset is an elaboration constant added to the LO_W
    // low field. The bank leaves decoded as a one-hot.
    logic [BANKS*BANKS-1:0] st_oh_d;
    logic [BANKS*ROW_W-1:0] st_row_d;

    generate
    for (gk = 0; gk < BANKS; gk++) begin : g_word
        localparam int unsigned K       = gk;
        // LINEAR: consecutive destination words. TILE: word k is word k&3 of
        // 16-byte chunk k>>2, and successive chunks sit 64 words (one 256-byte
        // tile slot) apart (spec §2.7.2's grouped address).
        localparam int unsigned LIN_OFF  = K;
        localparam int unsigned TILE_OFF = ((K >> 2) << 6) + (K & 3);

        // The band whose select copy this record's inputs come off.
        localparam int unsigned BAND = K / BAND_RECS;

        logic [LO_W-1:0]  off;
        logic [LO_W:0]    lo_sum;
        logic [LO_W-1:0]  lo;
        logic [UP_W-1:0]  up;
        logic             up_carry;
        logic             oob;
        logic             rec_valid;
        logic             in_row;
        logic [SEL_W-1:0] rec_bank;
        logic [2:0]       swz;

        // The mode comes from the front-row walker's snapshot, not the head.
        assign off      = fr_tile_q ? TILE_OFF[LO_W-1:0] : LIN_OFF[LO_W-1:0];
        assign lo_sum   = {1'b0, pend_lo_x[BAND*LO_W +: LO_W]} + {1'b0, off};
        assign lo       = lo_sum[LO_W-1:0];
        assign up       = lo_sum[LO_W] ? pend_up_p1_x[BAND*UP_W +: UP_W]
                                       : pend_up_x[BAND*UP_W +: UP_W];
        assign up_carry = lo_sum[LO_W] && pend_up_ones_x[BAND];

        // Clamp-tolerant drop (spec §5.7); mandatory, since the ROW_W-bit row
        // field would alias an out-of-range address into a live row. With a
        // carry out of the upper field, the bits above are zero only if the
        // high field was all ones.
        assign oob      = up_carry ? !pend_hi_ones_x[BAND] : !pend_hi_zero_x[BAND];

        // The §2.2 swizzle (byte form d ^= (d >> 4) & 0x70) on the word address:
        // bits [4:2] XOR bits [8:6].
        assign swz = fr_tile_q ? lo[8:6] : 3'd0;

        assign rec_bank  = {lo[3] ^ swz[1], lo[2] ^ swz[0], lo[1:0]};
        // Word k is inside the row when the group's remaining word count
        // exceeds k.
        assign in_row    = pend_words_x[BAND*WORDS_W +: WORDS_W]
                           > K[WORDS_W-1:0];
        assign rec_valid = in_row && !oob;

        assign st_row_d[gk*ROW_W +: ROW_W] = {up, lo[8:5], lo[4] ^ swz[2]};

        // The valid-ANDed destination-bank one-hot; a dropped word is all zero.
        for (gj = 0; gj < BANKS; gj++) begin : g_oh
            localparam int unsigned J = gj;
            assign st_oh_d[gk*BANKS + gj] =
                rec_valid && (rec_bank == J[SEL_W-1:0]);
        end
    end
    endgenerate

    // ---- rank 2: placement, a pure select --------------------------------
    // Each word's fields move to the source slot equal to its destination
    // bank: a one-hot select per position over the transpose of `st_oh_q`.
    // A group's banks are distinct (spec §4.6.2), so the OR never merges.
    logic [BANKS-1:0]           pl_valid_d;
    logic [BANKS*ROW_W-1:0]     pl_row_d;
    logic [BANKS*SRC_IDX_W-1:0] pl_src_d;

    // The group's k-th word is `rot + k` words into {read bus, held entry};
    // `rot` is constant per row.
    logic [BANKS*SRC_IDX_W-1:0] rec_src;

    generate
    for (gk2 = 0; gk2 < BANKS; gk2++) begin : g_src
        localparam int unsigned K2 = gk2;
        assign rec_src[gk2*SRC_IDX_W +: SRC_IDX_W] =
            {1'b0, fmt_rot_q} + K2[SRC_IDX_W-1:0];
    end
    endgenerate

    generate
    for (gp = 0; gp < BANKS; gp++) begin : g_pos
        logic                     pos_valid;
        logic [ROW_W-1:0]         pos_row;
        logic [SRC_IDX_W-1:0]     pos_src;

        always_comb begin
            pos_valid = 1'b0;
            pos_row   = '0;
            pos_src   = '0;
            for (int k = 0; k < BANKS; k++) begin
                if (st_oh_q[k*BANKS + gp]) begin
                    pos_valid = 1'b1;
                    pos_row   = pos_row | st_row_q[k*ROW_W +: ROW_W];
                    pos_src   = pos_src | rec_src[k*SRC_IDX_W +: SRC_IDX_W];
                end
            end
        end

        assign pl_valid_d[gp]                      = pos_valid;
        assign pl_row_d[gp*ROW_W +: ROW_W]         = pos_row;
        assign pl_src_d[gp*SRC_IDX_W +: SRC_IDX_W] = pos_src;
    end
    endgenerate

    // ---- the presentation: one word select per position --------------------
    generate
    for (gr = 0; gr < BANKS; gr++) begin : g_rec
        logic [SRC_OFF_W-1:0] src_off;
        logic [WORD_W-1:0]    src_word;

        assign src_off  = {pl_src_q[gr*SRC_IDX_W +: SRC_IDX_W],
                           {($clog2(WORD_W)){1'b0}}};
        assign src_word = rot_src[src_off +: WORD_W];

        // An invalid record is all zero so the --x-assign modes agree; the
        // staged row is already zero there, so only the data is gated.
        assign eng_cl_rec[gr*WREC_W +: WREC_W] =
            {pl_valid_q[gr], pl_row_q[gr*ROW_W +: ROW_W],
             pl_valid_q[gr] ? src_word : {WORD_W{1'b0}}};
    end
    endgenerate

    // Identity network controls: the formatter does all the permutation.
    assign eng_cl_mode  = '0;
    assign eng_cl_value = '0;
    assign eng_cl_en    = present;

    // =====================================================================
    // (b) Write-port grant (spec §5.7) and completion (spec §4.6.2)
    // =====================================================================
    logic strm_blocks;
    assign strm_blocks = SINGLE_PORT && strm_owned_q;

    assign eng_acquire = !eng_owned_q && row_ready_q && !eng_wr_port_busy_q
                         && !strm_blocks && !stall;

    logic desc_done;

    assign row_pop   = present && pl_last_q;
    assign desc_done = row_pop && front_last;
    assign fifo_pop  = desc_done;

    assign busy_q = (fifo_size_q != '0) || (rw_cnt_q != '0)
                    || (slot_cnt_q != '0);

    // =====================================================================
    // Registered state
    // =====================================================================

    // ---- transport request slot -------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            mem_rd_req_valid_q <= 1'b0;
        end else begin
            mem_rd_req_valid_q <= line_issue;
        end
    end

    // no-reset: the request payload is only consumed while
    // mem_rd_req_valid_q (reset) is set, and every issue loads it in full.
    always_ff @(posedge clk) begin
        if (line_issue) begin
            mem_rd_req_addr_q <= {issue_line, {$clog2(LINE_BYTES){1'b0}}};
            mem_rd_req_id_q   <= ID_BASE + {{(ID_W-SLOT_W){1'b0}}, slot_alloc_q};
        end
    end

    // ---- the issue walker --------------------------------------------------
    // The unissued count and its two flags share `iw_unissued_next`.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            iw_row_q      <= '0;
            iw_srcw_q     <= '0;
            iw_unissued_q <= '0;
            iw_un_z0_q    <= 1'b1;
            iw_un_z1_q    <= 1'b0;
            iw_first_q    <= 1'b1;
            iw_more_q     <= 1'b1;
        end else if (!stall) begin
            iw_unissued_q <= iw_unissued_next;
            iw_un_z0_q    <= (iw_unissued_next == '0);
            iw_un_z1_q    <= (iw_unissued_next == {{(LN_W-1){1'b0}}, 1'b1});
            if (line_issue && row_start) begin
                iw_row_q   <= iw_row_q + {{(R_W-1){1'b0}}, 1'b1};
                iw_srcw_q  <= row_srcw + hd_sw;
                iw_first_q <= 1'b0;
                iw_more_q  <= !iw_last_start;
            end
            // The descriptor retires and the next head starts at row 0.
            // Written last so it wins over a same-cycle row start.
            if (desc_done) begin
                iw_row_q   <= '0;
                iw_first_q <= 1'b1;
            end
        end
    end

    // no-reset: iw_line_q is read only while iw_unissued_q (reset) is
    // non-zero, and the row start that makes it non-zero loads it.
    always_ff @(posedge clk) begin
        if (!stall && line_issue) begin
            iw_line_q <= issue_line + {{(LADR_W-1){1'b0}}, 1'b1};
        end
    end

    // ---- row-window control and the slot ring ------------------------------
    assign rw_head_d = row_pop ? ((rw_head_q == RW_PTR_LAST)
                                  ? {RW_PTR_W{1'b0}}
                                  : (rw_head_q + {{(RW_PTR_W-1){1'b0}}, 1'b1}))
                               : rw_head_q;
    assign rw_cnt_d  = rw_cnt_q
                     + (rw_push ? {{(RW_CNT_W-1){1'b0}}, 1'b1} : '0)
                     - (row_pop ? {{(RW_CNT_W-1){1'b0}}, 1'b1} : '0);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rw_head_q    <= '0;
            rw_tail_q    <= '0;
            rw_back_q    <= '0;
            rw_cnt_q     <= '0;
            rw_cnt_ge1_q <= 1'b0;
            rw_cnt_ge2_q <= 1'b0;
            rw_cnt_ge3_q <= 1'b0;
            slot_alloc_q <= '0;
            slot_free_q  <= '0;
            slot_cnt_q   <= '0;
        end else if (!stall) begin
            if (rw_push) begin
                rw_back_q <= rw_tail_q;
                rw_tail_q <= (rw_tail_q == RW_PTR_LAST)
                             ? {RW_PTR_W{1'b0}}
                             : (rw_tail_q + {{(RW_PTR_W-1){1'b0}}, 1'b1});
            end
            rw_head_q <= rw_head_d;
            if (row_pop) begin
                slot_free_q <= slot_free_q + front_nlines[SLOT_W-1:0];
            end
            rw_cnt_q     <= rw_cnt_d;
            rw_cnt_ge1_q <= (rw_cnt_d >= {{(RW_CNT_W-1){1'b0}}, 1'b1});
            rw_cnt_ge2_q <= (rw_cnt_d >= {{(RW_CNT_W-2){1'b0}}, 2'd2});
            rw_cnt_ge3_q <= (rw_cnt_d >= {{(RW_CNT_W-2){1'b0}}, 2'd3});
            if (line_issue) begin
                slot_alloc_q <= slot_alloc_q + {{(SLOT_W-1){1'b0}}, 1'b1};
            end
            // The late `line_issue` is the last select.
            slot_cnt_q <= line_issue
                ? (slot_cnt_q + {{(SLOT_CNT_W-1){1'b0}}, 1'b1}
                              - (row_pop ? front_nlines : '0))
                : (slot_cnt_q - (row_pop ? front_nlines : '0));
        end
    end

    // The look-ahead readiness flop, frozen with the window it summarises.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            row_ready_q <= 1'b0;
        end else if (!stall) begin
            row_ready_q <= row_ready_d;
        end
    end

    // ---- row-window entries ------------------------------------------------
    // An entry is created by the push that issues its row's first line,
    // incremented by each later line and decremented by each response. A push
    // and a decrement never name one entry; an increment and a decrement can.
    generate
    for (gi = 0; gi < RWIN; gi++) begin : g_rwin
        localparam int unsigned IDX = gi;
        logic sel_push;
        logic sel_dec;

        assign sel_push = rw_push    && (rw_tail_q     == IDX[RW_PTR_W-1:0]);
        assign sel_dec  = resp_fire  && (resp_row_idx  == IDX[RW_PTR_W-1:0]);

        // The entry's next outstanding count: `d_issue` if this cycle's line
        // issues, `d_hold` if not. `line_issue` carries the late yield wire,
        // so it is the last select for the count and both flags.
        logic [LN_W-1:0] d_issue;
        logic [LN_W-1:0] d_hold;
        logic            push_if_issue;
        logic            inc_if_issue;
        assign push_if_issue = row_start && (rw_tail_q == IDX[RW_PTR_W-1:0]);
        assign inc_if_issue  = (issue_row_idx == IDX[RW_PTR_W-1:0]);
        assign d_issue = (push_if_issue ? {LN_W{1'b0}} : rw_out_q[gi*LN_W +: LN_W])
                       + (inc_if_issue ? {{(LN_W-1){1'b0}}, 1'b1} : {LN_W{1'b0}})
                       - (sel_dec      ? {{(LN_W-1){1'b0}}, 1'b1} : {LN_W{1'b0}});
        assign d_hold  = rw_out_q[gi*LN_W +: LN_W]
                       - (sel_dec      ? {{(LN_W-1){1'b0}}, 1'b1} : {LN_W{1'b0}});
        assign rw_out_d[gi*LN_W +: LN_W] = line_issue ? d_issue : d_hold;

        always_ff @(posedge clk) begin
            if (!rst_n) begin
                rw_out_q[gi*LN_W +: LN_W] <= '0;
                rw_z0_q[gi]               <= 1'b1;
                rw_z1_q[gi]               <= 1'b0;
            end else if (!stall) begin
                rw_out_q[gi*LN_W +: LN_W] <= rw_out_d[gi*LN_W +: LN_W];
                rw_z0_q[gi] <= line_issue ? (d_issue == '0) : (d_hold == '0);
                rw_z1_q[gi] <= line_issue
                    ? (d_issue == {{(LN_W-1){1'b0}}, 1'b1})
                    : (d_hold  == {{(LN_W-1){1'b0}}, 1'b1});
            end
        end

        // no-reset: entry gi's shape is read only while it is inside the
        // window (rw_cnt_q, reset), and the push that admits it loads both.
        always_ff @(posedge clk) begin
            if (!stall && sel_push) begin
                rw_nlines_q[gi*LN_W +: LN_W] <= row_nlines;
                rw_last_q[gi] <= iw_last_start;
            end
        end
    end
    endgenerate

    // ---- slot -> row map ---------------------------------------------------
    // no-reset: slot gs's entry is read only under `resp_fire`, at the slot it
    // names, and every such response answers an issue that wrote the entry;
    // reset is whole-SM (spec §6.6), so no response outlives one.
    generate
    for (gs = 0; gs < SLOTS; gs++) begin : g_slot_row
        localparam int unsigned SID = gs;
        always_ff @(posedge clk) begin
            if (!stall && line_issue && (slot_alloc_q == SID[SLOT_W-1:0])) begin
                slot_row_q[gs*RW_PTR_W +: RW_PTR_W] <= issue_row_idx;
            end
        end
    end
    endgenerate

    // ---- the front-row walker ----------------------------------------------
    // Loaded from the descriptor at its first row's start and stepped as each
    // row retires.
    logic fr_load;
    assign fr_load = rw_push && iw_first_q;

    // The destination base's next state; its verdicts are computed from it.
    logic [WADDR_W-1:0] fr_dstw_d;
    assign fr_dstw_d = fr_load ? hd_dw
                               : (row_pop ? fr_dstw_next : fr_dstw_q);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fr_srcw_q    <= '0;
            fr_dstw_q    <= '0;
            fr_grpw_q    <= '0;
            fr_row_q     <= '0;
            fr_tile_q    <= 1'b0;
            fr_words_q   <= '0;
            fr_hi_zero_q <= 1'b1;
            fr_hi_ones_q <= 1'b0;
        end else if (!stall) begin
            fr_dstw_q    <= fr_dstw_d;
            fr_hi_zero_q <= ~(|fr_dstw_d[WADDR_W-1:SM_WORD_W]);
            fr_hi_ones_q <= &fr_dstw_d[WADDR_W-1:SM_WORD_W];
            if (fr_load) begin
                fr_srcw_q  <= hd_gw;
                fr_grpw_q  <= hd_dw;
                fr_row_q   <= '0;
                fr_tile_q  <= hd_tile;
                fr_words_q <= hd_words;
            end else if (row_pop) begin
                fr_srcw_q <= fr_srcw_q + hd_sw;
                fr_grpw_q <= fr_grpw_next;
                fr_row_q  <= fr_row_q + {{(R_W-1){1'b0}}, 1'b1};
            end
        end
    end

    // ---- the formatter -----------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fmt_active_q <= 1'b0;
            fmt_pre_q    <= 2'd0;
            fmt_halves_q <= '0;
        end else if (!stall) begin
            if (fmt_load) begin
                fmt_active_q <= 1'b1;
                fmt_pre_q    <= 2'd1;
                fmt_halves_q <= fmt_halves0 - {{(HALVES_W-1){1'b0}}, 1'b1};
            end else if (fmt_active_q) begin
                if (fmt_pre_q != 2'd2) begin
                    fmt_pre_q <= fmt_pre_q + 2'd1;
                end
                if (fmt_step && (fmt_halves_q != '0)) begin
                    fmt_halves_q <= fmt_halves_q - {{(HALVES_W-1){1'b0}}, 1'b1};
                end
                if (row_pop) begin
                    fmt_active_q <= 1'b0;
                    fmt_pre_q    <= 2'd0;
                end
            end
        end
    end

    // no-reset: the formatter's datapath registers are read only while
    // fmt_active_q (reset) is set, and the load writes every one of them.
    // `fmt_addr_q` follows `fmt_step`; the rest follow `fmt_pipe`.
    always_ff @(posedge clk) begin
        if (!stall) begin
            if (fmt_load) begin
                fmt_addr_q <= fmt_addr0 + {{(ENT_AW-1){1'b0}}, 1'b1};
            end else if (fmt_active_q && fmt_step) begin
                fmt_addr_q <= fmt_addr_q + {{(ENT_AW-1){1'b0}}, 1'b1};
            end
            if (fmt_pipe) begin
                fmt_rot_q     <= stg_rot;
                fmt_dstw_q    <= fmt_dstw_d;
                fmt_hi_zero_q <= ~(|fmt_dstw_d[WADDR_W-1:SM_WORD_W]);
                fmt_hi_ones_q <= &fmt_dstw_d[WADDR_W-1:SM_WORD_W];
                fmt_words_q   <= pend_last ? '0 : (stg_words - GROUP_WORDS);
            end
        end
    end

    // Written on the second priming cycle and on every presentation, so
    // {read bus, hold_q} names the two entries the next group needs.
    // no-reset: hold_q is read only under fmt_primed, whose enabling counter
    // is reset.
    always_ff @(posedge clk) begin
        if (!stall && fmt_adv) begin
            hold_q <= ram_rdata;
        end
    end

    // RANK 1 — the entering group's per-record fields.
    // no-reset: rank 1 is read only by rank 2, which is read only under
    // `present`, whose `fmt_pre_q` / `fmt_active_q` enabling state is reset;
    // the load cycle's pipeline beat writes every bit of it before then.
    always_ff @(posedge clk) begin
        if (!stall && fmt_pipe) begin
            st_oh_q   <= st_oh_d;
            st_row_q  <= st_row_d;
            st_last_q <= pend_last;
        end
    end

    // RANK 2 — rank 1's previous group, placed, for the next presentation.
    // no-reset: same argument as rank 1.
    always_ff @(posedge clk) begin
        if (!stall && fmt_pipe) begin
            pl_valid_q <= pl_valid_d;
            pl_row_q   <= pl_row_d;
            pl_src_q   <= pl_src_d;
            pl_last_q  <= st_last_q;
        end
    end

    // ---- the write-port grant ----------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            eng_owned_q <= 1'b0;
        end else if (!stall) begin
            if (eng_acquire) begin
                eng_owned_q <= 1'b1;
            end else if (eng_owned_q && !row_ready_q) begin
                eng_owned_q <= 1'b0;
            end
        end
    end

    // ---- completion --------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            comp_valid_q <= 1'b0;
        end else begin
            comp_valid_q <= desc_done;
        end
    end

    // no-reset: comp_warp_q is only consumed while comp_valid_q (reset) is
    // set, and the completion that sets it loads the warp.
    always_ff @(posedge clk) begin
        if (desc_done) begin
            comp_warp_q <= hd_warp;
        end
    end

    // =====================================================================
    // Signals the unit deliberately does not read
    // =====================================================================
    // Zero by contract: the descriptor's low bits (spec §2.7.2), the line
    // count above LN_W (a row fits the line-buffer file) and the slot
    // differences' high bits (ids are screened in range). Unneeded: the
    // span's sub-line bits.
    logic unused_sink;
    assign unused_sink = (|hd_g[1:0]) && (|hd_d[1:0]) && (|hd_s[1:0])
                      && (|hd_l[1:0])
                      && (|row_nlines_full[WORDS_W:LN_W])
                      && (|row_span[LW_W-1:0])
                      && (|resp_slot_full[ID_W-1:SLOT_W])
                      && (|beat_slot_full[ID_W-1:SLOT_W]);

endmodule
