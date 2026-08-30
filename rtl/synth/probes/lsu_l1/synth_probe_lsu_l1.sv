// synth_probe_lsu_l1 — standalone fit-assertion top for the L1 data cache
// CONTROLLER at its shipped shape: `lsu_l1` with LANES 32, BEAT_LANES 8 (so
// BEATS 4), 256 direct-mapped sets of 128 bytes, 4 MSHRs, and the 275-bit
// control record it packs for them (a store's words never enter the record —
// they cross on a 256-bit beat bus). The controller alone, with every sibling
// replaced by registered stimulus — the composed measurement is P23.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Two things.
//
//   1. THE STORAGE, as a rule-2 assertion. **M10K == 0** and **DSP == 0**.
//      EVERYTHING in this unit is deliberately fabric: it instantiates no
//      module at all. TWO wide single-entry registers are at risk, both of the
//      shallow-and-wide family that produced the P13 verdict-sidecar failure,
//      and in each case the assertion is the check rather than the argument:
//        - THE ARRAY COMMAND RANK, ~318 b under one load enable now that the
//          payload half is deleted. A block here would break it outright, not
//          merely cost budget: `l1_data_array`'s grant rule reads the rank
//          combinationally on every cycle it holds.
//        - THE WRITE-THROUGH RECORD, 1,024 b of line data + 128 b of enables
//          + a 32 b line-aligned address — the §5.3.2 record, merged in place
//          per byte from the array's compose tap and read the same cycle by
//          the transport's stall path.
//      The register composition tells them apart: a loss of ~318 names the
//      rank, ~1,185 the record.
//
//   2. THE TIMING, as a **gate** — `worst_setup_slack_ns >= 0` at the shared
//      150 MHz constraint. Nothing here is a datapath; the whole unit is
//      control. Round 1 measured +0.479 at the pass-through shape; the shipped
//      shape adds the ARRAY COMMAND RANK, which moves the widest cone's
//      TERMINUS from a sibling's pins into this unit's own flops. The candidate
//      cones are re-registered for that shape, in the order they are expected
//      to matter:
//
//        (a) THE RANK'S LOAD-ENABLE FAN-OUT — one enable driving the operand
//            record, the row, the controls and the drain bookkeeping, computed
//            from `rank_free` (the array's `cmd_stall`, the only backward term
//            in the cone) ANDed with the four-way priority. A fan-out and
//            routing shape, not a depth shape, so the remedy if it fires is
//            enable replication in bands (the `fifo_reg` `EN_REPL` precedent),
//            flop-neutral and schedule-invariant.
//        (b) THE OPERAND MUX INTO THE RANK. `ld_off` / `ld_mask` are a 3-way
//            select over the CONTROL columns (the client slot,
//            `ms_erd_meta_q`, `ms_drain_meta_q`) steered by the same priority.
//            It TERMINATES in this unit's rank instead of crossing into
//            `l1_data_array`'s command pins and its grant rule. A decoded
//            one-hot select is the remedy here too.
//        (b') THE PAYLOAD BEAT PATH, the cone this shape creates and the
//            widest thing left on the store side: `cmd_wbeat_q` (the
//            coalescer's asynchronous LUTRAM read) and `ms_pay_rd_data` (the
//            MSHR's, through its own 4:1 column select) meeting a 2:1 steered
//            by the rank's op source and the scatter burst counter, then
//            leaving on `ar_payload_beat_q` for the array's record row. Three
//            LUTRAM-fed module boundaries with no flop of this unit's own in
//            between, which is why this harness terminates that pin in a
//            zero-logic capture: the leg must be MEASURED, not folded away.
//        (b'') THE `cmd_dtake` BACKWARD CONE — the array's `cmd_stall` into
//            `grant_hit` into this unit's dtake pulse and on to the
//            coalescer's payload pointer enable. A narrow endpoint across
//            three boundaries; here only the middle segment is in the DUT, and
//            it is captured like every other combinational output.
//        (c) THE VERDICT CONJUNCTION into the disposition rank — the tag hit,
//            line-valid and pin bits ANDed with `ms_alloc_merge` (the MSHR's
//            same-line comparator bank, OUTSIDE this DUT and an input pin
//            here). This is where the store fork is now REGISTERED, so the
//            comparator bank reaches a flop one rank earlier than it used to
//            and no longer appears in (a) or (b) at all.
//        (d) THE WRITE-RECORD OR-ACCUMULATE. 1,152 bits of two-input OR into
//            the slot's own flops. One level, fan-out bound if anything.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the P9/P10/P14/P15/P18/P19/P20 lessons, applied from the
// start.
//
//   - THE STIMULUS DECODE IS REGISTERED. Every DUT input is a bare slice of a
//     shift register with ZERO logic between the flop and the DUT pin; the
//     level inputs come off separate taps so the groups assert independently.
//   - THE STIMULUS MUST BE DISTINCT BITS, and here that is load-bearing rather
//     than hygienic: the widest structures under measurement are MUXES over
//     several wide sources, so a shared or replicated source would collapse
//     exactly the cones (b) and (b') the probe exists to price. Three
//     independent wide registers therefore feed the operand sources; the drain
//     register carries the drain's PAYLOAD beat in a second window (control
//     and payload of the same entry, and distinct from the client's beat,
//     which is what keeps the payload 2:1 real); and the client register
//     additionally carries the compose tap, which reaches a different cone —
//     the write record — so sharing collapses nothing.
//   - THE STIMULUS REGISTERS CARRY `dont_merge`. All four shift the same input
//     at different delays, so their equivalent bits are one function and the
//     fitter is free to collapse a control tap onto a launch node placed for a
//     wide register's data fan-out. That is the P25 round-4 artifact exactly
//     (it cost that probe a spurious 15 ps miss), and it would land on this
//     probe's own gate: the `cmd_dtake` cone and the rank's load enable both
//     launch from control taps. Composed reality keeps the launches separate,
//     so suppressing the merge is what makes the probe faithful.
//   - THE WIDE COMBINATIONAL OUTPUTS GET ZERO-LOGIC CAPTURE FLOPS.
//     `ms_alloc_meta`, `ar_payload_beat_q` and the narrow control/backward
//     wires leave this unit combinationally and land in a sibling's flops in
//     the real design, so they are captured that way here — the fold hangs off
//     the CAPTURE, never off the path. The ARRAY COMMAND RANK and the MSHR
//     PAYLOAD WRITE GROUP are deliberately NOT captured: they are the DUT's
//     own registered outputs, so folding them directly is what keeps the
//     measured path the one that TERMINATES in them.
//   - THE OUTPUT FOLD IS PIPELINED, in two eight-partial groups plus one
//     combine. A single-stage XOR would BE the worst path (the P9 lesson,
//     re-learned at P20).
//   - THERE IS NO STALL STORM to build: the three backward inputs
//     (`tg_cmd_stall`, `ar_cmd_stall`, `mem_wr_req_stall`) are stimulus bits
//     and toggle with everything else.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_lsu_l1 (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned LANES        = 32;
    localparam int unsigned BEAT_LANES   = 8;
    localparam int unsigned LINES        = 256;
    localparam int unsigned LINE_WORDS   = 32;
    localparam int unsigned WORD_W       = 32;
    localparam int unsigned CLIENT_TAG_W = 16;

    localparam int unsigned ADDR_W     = lsu_pkg::ADDR_W;            // 32
    localparam int unsigned LINE_BYTES = lsu_pkg::LINE_BYTES;        // 128
    localparam int unsigned NUM_MSHRS  = lsu_pkg::NUM_MSHRS;         // 4
    localparam int unsigned MEM_ID_W   = lsu_pkg::MEM_ID_W;          // 4
    localparam int unsigned LINE_BEATS = lsu_pkg::LINE_BEATS;        // 4

    localparam int unsigned SET_W   = $clog2(LINES);                 // 8
    localparam int unsigned OFF_W   = $clog2(LINE_WORDS*WORD_W/8);   // 7
    localparam int unsigned BOFF_W  = $clog2(LINE_BYTES);            // 7
    localparam int unsigned LADR_W  = ADDR_W - BOFF_W;               // 25
    localparam int unsigned TAG_W   = LADR_W - SET_W;                // 17
    localparam int unsigned IDX_W   = $clog2(NUM_MSHRS);             // 2
    localparam int unsigned BEAT_W  = $clog2(LINE_BEATS);            // 2
    localparam int unsigned LINE_W  = LINE_WORDS * WORD_W;           // 1024
    localparam int unsigned LBE_W   = LINE_W / 8;                    // 128
    localparam int unsigned OFFV_W  = LANES * OFF_W;                 // 224
    localparam int unsigned WBEAT_W = BEAT_LANES * WORD_W;           // 256
    localparam int unsigned PCOL_W  = $clog2(LANES / BEAT_LANES);    // 2
    localparam int unsigned META_CTL_W = 2 + 1 + LANES + OFFV_W
                                         + CLIENT_TAG_W;             // 275

    // ---- narrow stimulus ----------------------------------------------------
    // Field placement. Every address, index and tag comes from its OWN window
    // so no comparator inside the DUT collapses to a constant and no two
    // decoders share a driver.
    localparam int unsigned F_LADR  = 0;
    localparam int unsigned F_SIZE  = F_LADR  + LADR_W;      // 25
    localparam int unsigned F_CTAG  = F_SIZE  + 2;           // 27
    localparam int unsigned F_MASK  = F_CTAG  + CLIENT_TAG_W;// 43
    localparam int unsigned F_RTAG  = F_MASK  + LANES;       // 75
    localparam int unsigned F_ELAD  = F_RTAG  + TAG_W;       // 92
    localparam int unsigned F_DLAD  = F_ELAD  + LADR_W;      // 117
    localparam int unsigned F_AIDX  = F_DLAD  + LADR_W;      // 142
    localparam int unsigned F_DIDX  = F_AIDX  + IDX_W;       // 144
    localparam int unsigned F_HIDX  = F_DIDX  + IDX_W;       // 146
    localparam int unsigned F_HBT   = F_HIDX  + IDX_W;       // 148
    localparam int unsigned F_FRDY  = F_HBT   + BEAT_W;      // 150
    localparam int unsigned F_ACTV  = F_FRDY  + NUM_MSHRS;   // 154
    localparam int unsigned F_ROID  = F_ACTV  + NUM_MSHRS;   // 158
    localparam int unsigned F_ROAD  = F_ROID  + MEM_ID_W;    // 162
    localparam int unsigned F_OUOP  = F_ROAD  + ADDR_W;      // 194
    localparam int unsigned F_ATIDX = F_OUOP  + 2;           // 196
    localparam int unsigned CTRL_W  = F_ATIDX + IDX_W;       // 198

    // dont_merge: see the harness header. The four stimulus registers are
    // delayed copies of one input, so without it the fitter may place a
    // control tap's launch for a wide register's data fan-out.
    (* dont_merge *) logic [CTRL_W-1:0] ctrl_q;

    // The level inputs, each off its own tap of the control register so the
    // groups assert independently of the fields they qualify.
    logic cmd_v_q;
    logic cmd_st_q;
    logic cmd_sg_q;
    logic lu_v_q;
    logic lu_hit_q;
    logic lu_lv_q;
    logic tg_stall_q;
    logic pin_luv_q;
    logic pin_lup_q;
    logic pin_flv_q;
    logic pin_flp_q;
    logic al_done_q;
    logic al_sec_q;
    logic erd_v_q;
    logic erd_st_q;
    logic erd_sec_q;
    logic erd_ch_q;
    logic dr_v_q;
    logic dr_st_q;
    logic dr_last_q;
    logic al_full_q;
    logic al_mrg_q;
    logic out_v_q;
    logic tap_v_q;
    logic tap_l_q;
    logic ar_stall_q;
    logic hd_v_q;
    logic ro_v_q;
    logic wr_stall_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q     <= '0;
            cmd_v_q    <= 1'b0;
            cmd_st_q   <= 1'b0;
            cmd_sg_q   <= 1'b0;
            lu_v_q     <= 1'b0;
            lu_hit_q   <= 1'b0;
            lu_lv_q    <= 1'b0;
            tg_stall_q <= 1'b0;
            pin_luv_q  <= 1'b0;
            pin_lup_q  <= 1'b0;
            pin_flv_q  <= 1'b0;
            pin_flp_q  <= 1'b0;
            al_done_q  <= 1'b0;
            al_sec_q   <= 1'b0;
            erd_v_q    <= 1'b0;
            erd_st_q   <= 1'b0;
            erd_sec_q  <= 1'b0;
            erd_ch_q   <= 1'b0;
            dr_v_q     <= 1'b0;
            dr_st_q    <= 1'b0;
            dr_last_q  <= 1'b0;
            al_full_q  <= 1'b0;
            al_mrg_q   <= 1'b0;
            out_v_q    <= 1'b0;
            tap_v_q    <= 1'b0;
            tap_l_q    <= 1'b0;
            ar_stall_q <= 1'b0;
            hd_v_q     <= 1'b0;
            ro_v_q     <= 1'b0;
            wr_stall_q <= 1'b0;
        end else begin
            ctrl_q     <= {ctrl_q[CTRL_W-2:0], din};
            cmd_v_q    <= ctrl_q[1]   ^ din;
            cmd_st_q   <= ctrl_q[3];
            cmd_sg_q   <= ctrl_q[5];
            lu_v_q     <= ctrl_q[7]   ^ din;
            lu_hit_q   <= ctrl_q[9];
            lu_lv_q    <= ctrl_q[11];
            tg_stall_q <= ctrl_q[13]  ^ din;
            pin_luv_q  <= ctrl_q[15]  ^ din;
            pin_lup_q  <= ctrl_q[17];
            pin_flv_q  <= ctrl_q[19]  ^ din;
            pin_flp_q  <= ctrl_q[21];
            al_done_q  <= ctrl_q[23]  ^ din;
            al_sec_q   <= ctrl_q[25];
            erd_v_q    <= ctrl_q[29]  ^ din;
            erd_st_q   <= ctrl_q[31];
            erd_sec_q  <= ctrl_q[33];
            erd_ch_q   <= ctrl_q[35];
            dr_v_q     <= ctrl_q[37]  ^ din;
            dr_st_q    <= ctrl_q[39];
            dr_last_q  <= ctrl_q[41];
            al_full_q  <= ctrl_q[45]  ^ din;
            al_mrg_q   <= ctrl_q[47]  ^ din;
            out_v_q    <= ctrl_q[49]  ^ din;
            tap_v_q    <= ctrl_q[51]  ^ din;
            tap_l_q    <= ctrl_q[43];
            ar_stall_q <= ctrl_q[53]  ^ din;
            hd_v_q     <= ctrl_q[55]  ^ din;
            ro_v_q     <= ctrl_q[57]  ^ din;
            wr_stall_q <= ctrl_q[59]  ^ din;
        end
    end

    // ---- wide stimulus ------------------------------------------------------
    // THREE independent registers, because the DUT's widest structures are
    // muxes over several wide sources (see the header): the two MSHR control
    // columns and the client's operand fields must come from distinct bits or
    // the operand select collapses, and the two payload beat sources must come
    // from distinct bits or the payload 2:1 does.
    //   WIDE_A: the entry-read control column.
    //   WIDE_B: the drain control column, plus the drain's PAYLOAD beat — same
    //           entry, second window, and distinct from the client's beat.
    //   WIDE_C: the client's payload beat and offsets, plus the compose tap,
    //           which feeds the write-record accumulate rather than either mux
    //           and so shares this register without collapsing anything.
    localparam int unsigned WB_META = 0;
    localparam int unsigned WB_PAY  = WB_META + META_CTL_W;  // 275
    localparam int unsigned WIDE_B_W = WB_PAY + WBEAT_W;     // 531

    localparam int unsigned WC_WBT  = 0;
    localparam int unsigned WC_OFF  = WC_WBT + WBEAT_W;      // 256
    localparam int unsigned WC_TAPD = WC_OFF + OFFV_W;       // 480
    localparam int unsigned WC_TAPB = WC_TAPD + LINE_W;      // 1504
    localparam int unsigned WIDE_C_W = WC_TAPB + LBE_W;      // 1632

    // dont_merge: the companions of the attribute on `ctrl_q` — any register
    // left mergeable lets the fitter re-create the shared launch node.
    (* dont_merge *) logic [META_CTL_W-1:0] wide_a_q;
    (* dont_merge *) logic [WIDE_B_W-1:0]   wide_b_q;
    (* dont_merge *) logic [WIDE_C_W-1:0]   wide_c_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wide_a_q <= '0;
            wide_b_q <= '0;
            wide_c_q <= '0;
        end else begin
            wide_a_q <= {wide_a_q[META_CTL_W-2:0], din};
            wide_b_q <= {wide_b_q[WIDE_B_W-2:0],   ctrl_q[2]};
            wide_c_q <= {wide_c_q[WIDE_C_W-2:0],   ctrl_q[4]};
        end
    end

    // ---- DUT ----------------------------------------------------------------
    logic                cmd_stall;
    logic                cmd_dtake;
    logic                cmd_done_q;
    logic                cmd_retry_q;
    logic [1:0]          cmd_reason_q;
    logic                gb_valid_q;
    logic                tg_cmd_valid;
    logic [SET_W-1:0]    tg_cmd_set;
    logic [TAG_W-1:0]    tg_cmd_tag;
    logic                tg_ins_valid;
    logic [SET_W-1:0]    tg_ins_set;
    logic [TAG_W-1:0]    tg_ins_tag;
    logic                pin_set_valid_q;
    logic [SET_W-1:0]    pin_set_set_q;
    logic                pin_clr_valid_q;
    logic [SET_W-1:0]    pin_clr_set_q;
    logic                pin_lu_q_valid;
    logic [SET_W-1:0]    pin_lu_q_set;
    logic                pin_fl_q_valid;
    logic [SET_W-1:0]    pin_fl_q_set;
    logic                ms_alloc_valid;
    logic [LADR_W-1:0]   ms_alloc_line_addr;
    logic [LADR_W-1:0]   ms_alloc_line_addr_lo;
    logic [LADR_W-1:0]   ms_alloc_line_addr_hi;
    logic                ms_alloc_line_sel;
    logic                ms_alloc_is_store;
    logic [META_CTL_W-1:0] ms_alloc_meta;
    logic                ms_pay_wr_valid_q;
    logic [PCOL_W-1:0]   ms_pay_wr_beat_q;
    logic [WBEAT_W-1:0]  ms_pay_wr_data_q;
    logic                ms_rel_valid_q;
    logic [IDX_W-1:0]    ms_rel_idx_q;
    logic                ms_erd_req_valid;
    logic [IDX_W-1:0]    ms_erd_req_idx;
    logic [IDX_W-1:0]    ms_pay_rd_idx;
    logic [PCOL_W-1:0]   ms_pay_rd_beat;
    logic                ar_valid_q;
    logic [1:0]          ar_op_q;
    logic                ar_compose_only_q;
    logic [1:0]          ar_size_q;
    logic                ar_signed_q;
    logic [LANES-1:0]    ar_mask_q;
    logic [SET_W-1:0]    ar_row_q;
    logic [OFFV_W-1:0]   ar_off_q;
    logic [WBEAT_W-1:0]  ar_payload_beat_q;
    logic [CLIENT_TAG_W-1:0] ar_tag_q;
    logic                mem_rd_resp_pop;
    logic                mem_wr_req_valid_q;
    logic [ADDR_W-1:0]   mem_wr_req_addr_q;
    logic [LINE_W-1:0]   mem_wr_req_data_q;
    logic [LBE_W-1:0]    mem_wr_req_be_q;
    logic                st_idle_q;
    logic [3:0]          st_stall_q;

    lsu_l1 #(
        .LANES       (LANES),
        .BEAT_LANES  (BEAT_LANES),
        .LINES       (LINES),
        .LINE_WORDS  (LINE_WORDS),
        .WORD_W      (WORD_W),
        .ADDR_W      (ADDR_W),
        .LINE_BYTES  (LINE_BYTES),
        .NUM_MSHRS   (NUM_MSHRS),
        .MEM_ID_W    (MEM_ID_W),
        .LINE_BEATS  (LINE_BEATS),
        .CLIENT_TAG_W(CLIENT_TAG_W)
    ) u_ctrl (
        .clk                 (clk),
        .rst_n               (rst_n),
        .cmd_valid_q         (cmd_v_q),
        .cmd_is_store_q      (cmd_st_q),
        .cmd_line_addr_q     (ctrl_q[F_LADR +: LADR_W]),
        // The unmuxed pair: slot 0 the line, slot 1 its complement (a distinct
        // comparator bank, as the composition has), the seat a stimulus bit.
        .cmd_line_addr_lo_q  (ctrl_q[F_LADR +: LADR_W]),
        .cmd_line_addr_hi_q  (~ctrl_q[F_LADR +: LADR_W]),
        .cmd_line_sel_q      (ctrl_q[F_LADR]),
        .cmd_size_q          (ctrl_q[F_SIZE +: 2]),
        .cmd_signed_q        (cmd_sg_q),
        .cmd_mask_q          (ctrl_q[F_MASK +: LANES]),
        .cmd_off_q           (wide_c_q[WC_OFF +: OFFV_W]),
        .cmd_tag_q           (ctrl_q[F_CTAG +: CLIENT_TAG_W]),
        .cmd_wbeat_q         (wide_c_q[WC_WBT +: WBEAT_W]),
        .cmd_stall           (cmd_stall),
        .cmd_dtake           (cmd_dtake),
        .cmd_done_q          (cmd_done_q),
        .cmd_retry_q         (cmd_retry_q),
        .cmd_reason_q        (cmd_reason_q),
        .gb_valid_q          (gb_valid_q),
        .tg_cmd_valid        (tg_cmd_valid),
        .tg_cmd_set          (tg_cmd_set),
        .tg_cmd_tag          (tg_cmd_tag),
        .tg_ins_valid        (tg_ins_valid),
        .tg_ins_set          (tg_ins_set),
        .tg_ins_tag          (tg_ins_tag),
        .tg_lu_valid_q       (lu_v_q),
        .tg_lu_hit_q         (lu_hit_q),
        .tg_lu_line_valid_q  (lu_lv_q),
        .tg_lu_rtag_q        (ctrl_q[F_RTAG +: TAG_W]),
        .tg_cmd_stall        (tg_stall_q),
        .pin_set_valid_q     (pin_set_valid_q),
        .pin_set_set_q       (pin_set_set_q),
        .pin_clr_valid_q     (pin_clr_valid_q),
        .pin_clr_set_q       (pin_clr_set_q),
        .pin_lu_q_valid      (pin_lu_q_valid),
        .pin_lu_q_set        (pin_lu_q_set),
        .pin_lu_valid_q      (pin_luv_q),
        .pin_lu_pinned_q     (pin_lup_q),
        .pin_fl_q_valid      (pin_fl_q_valid),
        .pin_fl_q_set        (pin_fl_q_set),
        .pin_fl_valid_q      (pin_flv_q),
        .pin_fl_pinned_q     (pin_flp_q),
        .ms_alloc_valid      (ms_alloc_valid),
        .ms_alloc_line_addr  (ms_alloc_line_addr),
        .ms_alloc_line_addr_lo (ms_alloc_line_addr_lo),
        .ms_alloc_line_addr_hi (ms_alloc_line_addr_hi),
        .ms_alloc_line_sel   (ms_alloc_line_sel),
        .ms_alloc_is_store   (ms_alloc_is_store),
        .ms_alloc_meta       (ms_alloc_meta),
        .ms_pay_wr_valid_q   (ms_pay_wr_valid_q),
        .ms_pay_wr_beat_q    (ms_pay_wr_beat_q),
        .ms_pay_wr_data_q    (ms_pay_wr_data_q),
        .ms_alloc_done_q     (al_done_q),
        .ms_alloc_idx_q      (ctrl_q[F_AIDX +: IDX_W]),
        .ms_alloc_secondary_q(al_sec_q),
        .ms_rel_valid_q      (ms_rel_valid_q),
        .ms_rel_idx_q        (ms_rel_idx_q),
        .ms_erd_req_valid    (ms_erd_req_valid),
        .ms_erd_req_idx      (ms_erd_req_idx),
        .ms_erd_valid_q      (erd_v_q),
        .ms_erd_line_addr_q  (ctrl_q[F_ELAD +: LADR_W]),
        .ms_erd_is_store_q   (erd_st_q),
        .ms_erd_secondary_q  (erd_sec_q),
        .ms_erd_chained_q    (erd_ch_q),
        .ms_erd_meta_q       (wide_a_q[0 +: META_CTL_W]),
        .ms_drain_valid_q    (dr_v_q),
        .ms_drain_idx_q      (ctrl_q[F_DIDX +: IDX_W]),
        .ms_drain_line_addr_q(ctrl_q[F_DLAD +: LADR_W]),
        .ms_drain_is_store_q (dr_st_q),
        .ms_drain_last_q     (dr_last_q),
        .ms_drain_meta_q     (wide_b_q[WB_META +: META_CTL_W]),
        .ms_pay_rd_idx       (ms_pay_rd_idx),
        .ms_pay_rd_beat      (ms_pay_rd_beat),
        .ms_pay_rd_data      (wide_b_q[WB_PAY +: WBEAT_W]),
        .ms_fill_ready_q     (ctrl_q[F_FRDY +: NUM_MSHRS]),
        .ms_active_q         (ctrl_q[F_ACTV +: NUM_MSHRS]),
        .ms_alloc_full       (al_full_q),
        .ms_alloc_merge      (al_mrg_q),
        .ms_alloc_tail_idx   (ctrl_q[F_ATIDX +: IDX_W]),
        .ar_valid_q            (ar_valid_q),
        .ar_op_q               (ar_op_q),
        .ar_compose_only_q     (ar_compose_only_q),
        .ar_size_q             (ar_size_q),
        .ar_signed_q           (ar_signed_q),
        .ar_mask_q             (ar_mask_q),
        .ar_row_q              (ar_row_q),
        .ar_off_q              (ar_off_q),
        .ar_tag_q              (ar_tag_q),
        .ar_payload_beat_q     (ar_payload_beat_q),
        .ar_out_valid_q      (out_v_q),
        .ar_out_op_q         (ctrl_q[F_OUOP +: 2]),
        .ar_tap_valid_q      (tap_v_q),
        .ar_tap_data_q       (wide_c_q[WC_TAPD +: LINE_W]),
        .ar_tap_be_q         (wide_c_q[WC_TAPB +: LBE_W]),
        .ar_tap_last_q       (tap_l_q),
        .ar_cmd_stall        (ar_stall_q),
        .sk_head_valid_q     (hd_v_q),
        .sk_head_idx_q       (ctrl_q[F_HIDX +: IDX_W]),
        .sk_head_beat_q      (ctrl_q[F_HBT +: BEAT_W]),
        .mem_rd_resp_valid_q (ro_v_q),
        .mem_rd_resp_id_q    (ctrl_q[F_ROID +: MEM_ID_W]),
        .mem_rd_resp_addr_q  (ctrl_q[F_ROAD +: ADDR_W]),
        .mem_rd_resp_pop     (mem_rd_resp_pop),
        .mem_wr_req_valid_q  (mem_wr_req_valid_q),
        .mem_wr_req_addr_q   (mem_wr_req_addr_q),
        .mem_wr_req_data_q   (mem_wr_req_data_q),
        .mem_wr_req_be_q     (mem_wr_req_be_q),
        .mem_wr_req_stall    (wr_stall_q),
        .st_idle_q           (st_idle_q),
        .st_stall_q          (st_stall_q)
    );

    // ---- output capture + fold ---------------------------------------------
    // Stage 1a: zero-logic capture of everything that leaves the DUT
    // COMBINATIONALLY — the MSHR allocate control column, the PAYLOAD BEAT the
    // array's record row latches, and the narrow backward/valid wires
    // (`cmd_dtake` and the payload read index among them). This is the real
    // consumer shape: each lands in a sibling's flops. THE ARRAY COMMAND RANK
    // and THE MSHR PAYLOAD WRITE GROUP ARE NOT HERE: they are the DUT's own
    // registered outputs, so they fold below and the probe measures the cones
    // that TERMINATE in them rather than ones that leave through them.
    localparam int unsigned ARFOLD_SRC_W = 1 + 2 + 1 + 2 + 1 + LANES + SET_W
                                           + OFFV_W + CLIENT_TAG_W;
    localparam int unsigned MPFOLD_SRC_W = 1 + PCOL_W + WBEAT_W;
    localparam int unsigned NBCAP_W = 1 + 1 + 1 + SET_W + TAG_W
                                      + 1 + SET_W + TAG_W
                                      + 1 + SET_W + 1 + SET_W
                                      + 1 + LADR_W + 1 + 1 + IDX_W + IDX_W + 1
                                      + 2 * LADR_W + 1;   // the unmuxed pair + seat

    logic [META_CTL_W-1:0] cap_meta_q;
    logic [WBEAT_W-1:0]    cap_pbeat_q;
    logic [NBCAP_W-1:0]    cap_nb_q;

    // Stage 1b: partial folds over the registered outputs (the write record,
    // the array command rank and the MSHR payload write group).
    localparam int unsigned WFOLD_SRC_W  = LINE_W + LBE_W + ADDR_W
                                           + ARFOLD_SRC_W + MPFOLD_SRC_W;
    localparam int unsigned WFOLD_PARTS  = 8;
    localparam int unsigned WFOLD_PART_W = (WFOLD_SRC_W + WFOLD_PARTS - 1)
                                           / WFOLD_PARTS;
    localparam int unsigned WFOLD_PAD_W  = WFOLD_PARTS * WFOLD_PART_W;

    logic [WFOLD_PAD_W-1:0] wfold_src;
    assign wfold_src = {{(WFOLD_PAD_W - WFOLD_SRC_W){1'b0}},
                        ar_valid_q, ar_op_q, ar_compose_only_q, ar_size_q,
                        ar_signed_q, ar_mask_q, ar_row_q, ar_off_q,
                        ar_tag_q,
                        ms_pay_wr_valid_q, ms_pay_wr_beat_q, ms_pay_wr_data_q,
                        mem_wr_req_addr_q, mem_wr_req_be_q, mem_wr_req_data_q};

    logic [WFOLD_PARTS-1:0] fold_wr_q;
    logic                   fold_narrow_q;

    // Stage 2: partial folds over the captures.
    localparam int unsigned CFOLD_SRC_W  = META_CTL_W + WBEAT_W + NBCAP_W;
    localparam int unsigned CFOLD_PARTS  = 8;
    localparam int unsigned CFOLD_PART_W = (CFOLD_SRC_W + CFOLD_PARTS - 1)
                                           / CFOLD_PARTS;
    localparam int unsigned CFOLD_PAD_W  = CFOLD_PARTS * CFOLD_PART_W;

    logic [CFOLD_PAD_W-1:0] cfold_src;
    assign cfold_src = {{(CFOLD_PAD_W - CFOLD_SRC_W){1'b0}},
                        cap_nb_q, cap_pbeat_q, cap_meta_q};

    logic [CFOLD_PARTS-1:0] fold_cap_q;

    // Stage 3: two combines and one output flop.
    logic fold_a_q;
    logic fold_b_q;
    logic fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cap_meta_q    <= '0;
            cap_pbeat_q   <= '0;
            cap_nb_q      <= '0;
            fold_wr_q     <= '0;
            fold_narrow_q <= 1'b0;
            fold_cap_q    <= '0;
            fold_a_q      <= 1'b0;
            fold_b_q      <= 1'b0;
            fold_q        <= 1'b0;
        end else begin
            cap_meta_q  <= ms_alloc_meta;
            cap_pbeat_q <= ar_payload_beat_q;
            cap_nb_q   <= {cmd_stall, cmd_dtake,
                           tg_cmd_valid, tg_cmd_set, tg_cmd_tag,
                           tg_ins_valid, tg_ins_set, tg_ins_tag,
                           pin_lu_q_valid, pin_lu_q_set,
                           pin_fl_q_valid, pin_fl_q_set,
                           ms_alloc_valid, ms_alloc_line_addr,
                           ms_alloc_line_addr_lo, ms_alloc_line_addr_hi,
                           ms_alloc_line_sel,
                           ms_alloc_is_store, ms_erd_req_valid, ms_erd_req_idx,
                           ms_pay_rd_idx,
                           mem_rd_resp_pop};
            for (int unsigned k = 0; k < WFOLD_PARTS; k++) begin
                fold_wr_q[k] <= ^wfold_src[k*WFOLD_PART_W +: WFOLD_PART_W];
            end
            fold_narrow_q <= ^{cmd_done_q, cmd_retry_q, cmd_reason_q,
                               gb_valid_q, pin_set_valid_q, pin_set_set_q,
                               pin_clr_valid_q, pin_clr_set_q,
                               ms_rel_valid_q, ms_rel_idx_q,
                               ms_pay_rd_beat,
                               mem_wr_req_valid_q, st_idle_q, st_stall_q};
            for (int unsigned k = 0; k < CFOLD_PARTS; k++) begin
                fold_cap_q[k] <= ^cfold_src[k*CFOLD_PART_W +: CFOLD_PART_W];
            end
            fold_a_q <= (^fold_wr_q) ^ fold_narrow_q;
            fold_b_q <= ^fold_cap_q;
            fold_q   <= fold_a_q ^ fold_b_q;
        end
    end

    assign dout = fold_q;

endmodule
