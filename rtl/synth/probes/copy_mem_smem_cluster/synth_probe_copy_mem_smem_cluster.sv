// synth_probe_copy_mem_smem_cluster — standalone fit-assertion top for the
// COPY PATH END TO END: `copy_mem_smem_cluster` = `copy_engine` +
// `lsu_cluster` (and its nine members, including the whole L1 and its
// transport) + `smem_unit` at ENG_WRITE_CLIENT = 1, at the shipped shape.
//
// WHAT ONLY THIS COMPOSITION CAN ANSWER. Every member is separately probed —
// P30 the copy engine standalone, P27 the composed LSU, P14 the scratchpad —
// and each of the two edges this node closes is measured on ONE side only in
// those runs: P30 drives the transport client and the write-network client
// from a harness, P27 drives the copy face from a shift register, P14 drives
// the engine's records from one. What NONE of them measures is the cones
// crossing those boundaries, and that is this probe's entire subject:
//
//   1. **M10K == 135, DSP == 0 — THE HARD GATE.** The composition's block
//      budget is the sum of its separately priced parts and nothing else:
//      **18** (`copy_engine` — 14 for the line-buffer file plus 4 for the
//      131-bit command `fifo_ram`. The file is 16 `prim_ram_sdp #(32, 16)`
//      word lanes but costs 14 blocks: P30 round 1 fit-measured the fitter
//      WIDTH-PACKING the same-control lanes — 0-7 into 7 blocks, 8-14 into 6,
//      lane 15 alone in 1 with its output register absorbed — the P6/P12
//      packing class, which the `fpga_resource_budget.md` copy-engine row now
//      carries as fit-measured rather than as the pre-fit 20)
//      + **85** (`lsu_cluster` — 40 `l1_cluster` + 13 `lsu_addr_fifo` beat
//      queue + 32 `lsu_gather_file` values, fit-confirmed at P23/P24/P26 and
//      re-confirmed at P27) + **32** (`smem_unit`'s 16 banks depth-cascaded
//      across two blocks each, fit-confirmed at P14) = **135**. ABOVE 135 is a
//      rule-2 inference in one of the all-fabric members (the P13
//      verdict-sidecar failure class); BELOW 135 is a cross-instance packing
//      finding worth recording rather than a failure (P6 and P12 both landed
//      there). **THE P30 PREREQUISITE IS DISCHARGED**: all three terms are
//      fit-measured, so a miss CAN be attributed to a member. What would still
//      move the engine's term legitimately is its packing REGROUPING under the
//      round-2 formatter — 19 or 20 from that member is a re-pin decision to
//      bring back, not a rule-2 call; above 20 is.
//
//   2. **THE TIMING, INFORMATIONAL.** No slack gate is asserted; the
//      composed-cluster posture established at P10/P12 and re-applied at
//      P23/P27. See expected.json for which violator families would make the
//      number a regression rather than noise.
//
//      Candidate cross-boundary cones, pre-registered in expected order:
//        (a) THE FORMATTER'S ROTATOR AND RECORD BUS INTO THE WRITE NETWORK'S
//            INPUT RANK — the cone this node exists to price. The engine's
//            per-row word rotate over 2 x 512 bits, its per-word destination
//            arithmetic and OOB drop, and the 672-bit AND-OR that places each
//            record at the slot equal to its destination bank, all leaving
//            `copy_engine` COMBINATIONALLY off its formatter flops and
//            terminating in `smem_unit`'s write-network input register. P30
//            measures the cone up to the pin; this is the first fit in which
//            it crosses a real module boundary, and the pre-sketched remedy if
//            it misses is the formatter's own output rank (a +1 engine-internal
//            cycle, invisible to the grant protocol — the plan's C4/D4
//            bookkeeping).
//        (b) THE RECORD-BUS ENABLE CONE — `eng_cl_en` gating 672 record bits
//            plus the network's controls, one enable across a module boundary.
//            The pre-named remedy is `fifo_reg`'s `EN_REPL` banding.
//        (c) THE §5.3.4 TWO-CLIENT READ SLOT — the 2:1 select between
//            `l1_mshr`'s registered request and the engine's, and the YIELD
//            wire (`ms_alloc_valid && !ms_alloc_merge`) leaving `l1_cluster`
//            and reaching the engine's line-issue gate. Both are inside P23's
//            cone (e) up to the cluster pin; here the yield's consumer is real,
//            so the same comparator bank now feeds the engine's walker.
//        (d) THE MEMBERS' OWN WORST FAMILIES, unchanged — `l1_data_array`'s
//            gather AND-OR band (P18) and the scratchpad's detector cone (P14).
//            If the composition lands here it costs nothing over its parts.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE (the P14/P23/P27 lessons, applied together)
//
//   - THE STIMULUS DECODE IS REGISTERED: every DUT input is a bare slice of
//     one shift register with zero logic between flop and pin. The exceptions
//     are single flop-to-flop gates, each a structural obligation a real
//     driver carries rather than a decode: `sm_fifo_push` qualified by
//     `!sm_fifo_full_q`, `sm_wb_take` by `sm_wb_valid_q`, `wbr_accept` by
//     `wbr_valid_q`, `cp_acc_valid_q` by `!cp_fifo_full_q`, `op_valid_q` by
//     `!lsu_busy_q`, and `sm_strm_acquire` by `!sm_strm_port_busy_q`.
//   - THE STIMULUS MUST BE DISTINCT BITS, and this node needs more of them
//     than any probe so far: the two 1,024-bit operand vectors ARE the AGU's
//     adder bank and its store half, and the 2,089-bit scratchpad entry IS the
//     routing decision. A replicated payload would collapse three of the four
//     structures this probe measures at once, so the three take
//     non-overlapping windows and only the Avalon read word is overlaid (the
//     P15/P23 idiom — it feeds the fill skid, a disjoint cone).
//   - `active_mask` IS FORCED NON-ZERO by ORing lane 0's bit to 1 (spec §2.6's
//     unguarded input contract; a zero mask never ends an occupancy).
//   - THE STREAMER'S GRANT IS A REAL REGISTER, not a tied input: tying it high
//     would starve the scratchpad's load pop gate and let the fitter fold half
//     the drain away, tying it low would remove the acquire race the pop gate
//     exists to resolve. The copy engine's grant is NOT a harness register —
//     it is the DUT's own, which is the whole point of this composition.
//   - THE COMBINATIONAL OUTPUTS GET ZERO-LOGIC CAPTURE FLOPS: `st_idle`,
//     `st_mem_transport_idle`, the two read-slot observables, the engine's
//     acquire and record enable, and the whole Avalon command group.
//   - THE OUTPUT FOLD IS PIPELINED in 128-bit partials over the five wide
//     buses (the P9 lesson: an unpipelined fold becomes the probe's own worst
//     path).
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_copy_mem_smem_cluster (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned LANES        = 32;
    localparam int unsigned WORD_W       = 32;
    localparam int unsigned WARP_W       = lsu_pkg::WARP_W;            // 3
    localparam int unsigned DEST_W       = 5;
    localparam int unsigned FIFO_ENTRIES = 4;

    localparam int unsigned ADDR_W  = lsu_pkg::ADDR_W;                 // 32
    localparam int unsigned AVL_W   = lsu_pkg::AVL_DATA_W;             // 256
    localparam int unsigned BE_W    = lsu_pkg::AVL_BE_W;               // 32
    localparam int unsigned BC_W    = lsu_pkg::BURSTCOUNT_W;           // 11
    localparam int unsigned MEM_ID_W = lsu_pkg::MEM_ID_W;              // 4
    localparam int unsigned VEC_W   = LANES * WORD_W;                  // 1024
    localparam int unsigned BREC_W  = 2 * 8 * WORD_W;                  // 512
    localparam int unsigned META_W  = LANES + 1 + 2 + 1 + DEST_W + WARP_W;  // 44
    localparam int unsigned FCNT_W  = $clog2(FIFO_ENTRIES + 1);        // 3

    localparam int unsigned CP_DEPTH = 16;
    localparam int unsigned CP_SZ_W  = $clog2(CP_DEPTH + 1);           // 5
    localparam int unsigned CP_PU_W  = $clog2(CP_DEPTH + 1) + 1;       // 6

    localparam int unsigned SM_ADDR_W = smem_pkg::ADDR_W;              // 15
    localparam int unsigned SM_ROW_B  = smem_pkg::BANK_ROW_BITS;       // 512
    localparam int unsigned SM_FIFO_W = smem_pkg::FIFO_ENTRY_W;        // 2089
    localparam int unsigned SM_SZ_W   = $clog2(smem_pkg::FIFO_DEPTH + 1);  // 3
    // Bit position of active_mask inside smem_fifo_entry_t: the two
    // LANES x WORD_W payload fields sit below it.
    localparam int unsigned SM_MASK_LSB = 2 * LANES * WORD_W;          // 2048

    // ---- stimulus -----------------------------------------------------------
    // The narrow fields first, then the descriptor's four wide words, then the
    // THREE payload windows that must not overlap (see the header). The Avalon
    // read word is the one overlay.
    localparam int unsigned F_WARP  = 0;
    localparam int unsigned F_DEST  = F_WARP + WARP_W;                 // 3
    localparam int unsigned F_SIZE  = F_DEST + DEST_W;                 // 8
    localparam int unsigned F_MASK  = F_SIZE + 2;                      // 10
    localparam int unsigned F_IMM   = F_MASK + LANES;                  // 42
    localparam int unsigned F_CTL   = F_IMM + WORD_W;                  // 74
    localparam int unsigned CTL_W   = 12;
    localparam int unsigned F_CG    = F_CTL + CTL_W;                   // 86
    localparam int unsigned F_CD    = F_CG + 32;                       // 118
    localparam int unsigned F_CS    = F_CD + 32;                       // 150
    localparam int unsigned F_CL    = F_CS + 32;                       // 182
    localparam int unsigned F_CR    = F_CL + 16;                       // 198
    localparam int unsigned F_CMODE = F_CR + 12;                       // 210
    localparam int unsigned F_CWARP = F_CMODE + 4;                     // 214
    localparam int unsigned F_SADDR = F_CWARP + WARP_W;                // 217
    localparam int unsigned F_BASE  = F_SADDR + SM_ADDR_W;             // 232
    localparam int unsigned F_STD   = F_BASE + VEC_W;                  // 1256
    localparam int unsigned F_ENT   = F_STD + VEC_W;                   // 2280
    localparam int unsigned STIM_W  = F_ENT + SM_FIFO_W;               // 4369
    localparam int unsigned F_RDAT  = 300;   // the overlaid second window

    logic [STIM_W-1:0] stim_q;


    // §4.9.1's L1 flash invalidate, on a tap of its own so the whole-vector
    // clear is exercised independently of the install (`l1_tag_array`'s valid
    // vector is the structure it prices).
    logic flash_inv_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stim_q      <= '0;
            flash_inv_q <= 1'b0;
        end else begin
            stim_q      <= {stim_q[STIM_W-2:0], din};
            flash_inv_q <= stim_q[STIM_W/4] ^ din;
        end
    end

    // The scratchpad entry, with lane 0's active bit forced high: one OR gate
    // on one bit of a flop output, discharging the non-zero-mask contract.
    logic [SM_FIFO_W-1:0] entry_bits;
    assign entry_bits =
        {stim_q[F_ENT + SM_FIFO_W - 1 : F_ENT + SM_MASK_LSB + LANES],
         stim_q[F_ENT + SM_MASK_LSB +: LANES] | {{(LANES-1){1'b0}}, 1'b1},
         stim_q[F_ENT + SM_MASK_LSB - 1 : F_ENT]};

    smem_pkg::smem_fifo_entry_t sm_fifo_entry;
    assign sm_fifo_entry = entry_bits;

    // ---- DUT ----------------------------------------------------------------
    logic                  cp_fifo_full_q;
    logic [CP_SZ_W-1:0]    cp_fifo_size_q;
    logic [CP_PU_W-1:0]    cp_fifo_pushes_q;
    logic                  cp_comp_valid_q;
    logic [WARP_W-1:0]     cp_comp_warp_q;
    logic                  cp_busy_q;
    logic                  lsu_busy_q;
    logic                  s_beat_push_q;
    logic [BREC_W-1:0]     s_beat_data_q;
    logic                  s_meta_push_q;
    logic [META_W-1:0]     s_meta_data_q;
    logic                  avl_read;
    logic                  avl_write;
    logic [ADDR_W-1:0]     avl_address;
    logic [BC_W-1:0]       avl_burstcount;
    logic [AVL_W-1:0]      avl_writedata;
    logic [BE_W-1:0]       avl_byteenable;
    logic                  wbr_valid_q;
    logic [WARP_W-1:0]     wbr_warp_q;
    logic [DEST_W-1:0]     wbr_dest_q;
    logic [LANES-1:0]      wbr_mask_q;
    logic [VEC_W-1:0]      wbr_data_q;
    logic                  st_idle;
    logic                  st_mem_transport_idle;
    logic [FCNT_W-1:0]     st_fifo_count_q;
    logic [FCNT_W:0]       st_fifo_pushes_q;
    logic [3:0]            st_l1_stall_q;
    logic                  eret_valid_q;
    logic [WARP_W-1:0]     eret_warp_q;
    logic                  gxd_valid_q;
    logic [WARP_W-1:0]     gxd_warp_q;
    logic                  mem_rd_slot_staged;
    logic                  obs_copy_rd_req_valid_q;
    logic [MEM_ID_W-1:0]   obs_copy_rd_req_id_q;
    logic                  obs_copy_rd_slot_staged;
    logic                  obs_l1_rd_req_valid_q;
    logic                  obs_copy_resp_valid_q;
    logic [MEM_ID_W-1:0]   obs_copy_resp_id_q;
    logic                  obs_copy_resp_pop;
    logic                  obs_eng_cl_en;
    logic                  obs_eng_owned_q;
    logic                  obs_eng_acquire;
    logic                  obs_eng_wr_port_busy_q;
    logic                  sm_fifo_full_q;
    logic [SM_SZ_W-1:0]    sm_fifo_size_q;
    logic [SM_SZ_W:0]      sm_completions_q;
    logic                  sm_wb_valid_q;
    logic [WARP_W-1:0]     sm_wb_warp_q;
    logic [DEST_W-1:0]     sm_wb_dest_q;
    logic [VEC_W-1:0]      sm_wb_data_q;
    logic [SM_ROW_B-1:0]   sm_strm_rd_data_q;
    logic                  sm_strm_port_busy_q;
    logic                  sm_store_path_quiescent_q;

    // The structural gates (see HARNESS SHAPE).
    logic sm_fifo_push;
    logic sm_wb_take;
    logic wbr_accept;
    logic cp_acc_valid;
    logic op_valid;
    logic sm_strm_acquire;
    logic sm_strm_rd_en;
    logic sm_strm_owned_q;

    assign sm_fifo_push    = stim_q[F_CTL]   && !sm_fifo_full_q;
    assign sm_wb_take      = stim_q[F_CTL+1] && sm_wb_valid_q;
    assign wbr_accept      = stim_q[F_CTL+2] && wbr_valid_q;
    assign cp_acc_valid    = stim_q[F_CTL+3] && !cp_fifo_full_q;
    assign op_valid        = stim_q[F_CTL+4] && !lsu_busy_q;
    assign sm_strm_acquire = stim_q[F_CTL+5] && !sm_strm_port_busy_q;
    assign sm_strm_rd_en   = stim_q[F_CTL+6] && sm_strm_owned_q;

    // The streamer's grant, held by the requester (spec §5.7) — a real
    // register here because the streamer itself is absent from this node.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sm_strm_owned_q <= 1'b0;
        end else if (sm_strm_acquire) begin
            sm_strm_owned_q <= 1'b1;
        end else if (stim_q[F_CTL+7]) begin
            sm_strm_owned_q <= 1'b0;
        end
    end

    copy_mem_smem_cluster u_dut (
        .clk                      (clk),
        .rst_n                    (rst_n),
        .flash_inv                (flash_inv_q),
        .cp_stall                 (stim_q[F_CTL+8]),
        .cp_acc_valid_q           (cp_acc_valid),
        .cp_acc_warp_q            (stim_q[F_CWARP +: WARP_W]),
        .cp_acc_g_q               (stim_q[F_CG +: 32]),
        .cp_acc_d_q               (stim_q[F_CD +: 32]),
        .cp_acc_s_q               (stim_q[F_CS +: 32]),
        .cp_acc_l_q               (stim_q[F_CL +: 16]),
        .cp_acc_r_q               (stim_q[F_CR +: 12]),
        .cp_acc_mode_q            (stim_q[F_CMODE +: 4]),
        .cp_fifo_full_q           (cp_fifo_full_q),
        .cp_fifo_size_q           (cp_fifo_size_q),
        .cp_fifo_pushes_q         (cp_fifo_pushes_q),
        .cp_comp_valid_q          (cp_comp_valid_q),
        .cp_comp_warp_q           (cp_comp_warp_q),
        .cp_busy_q                (cp_busy_q),
        .op_valid_q               (op_valid),
        .op_warp_q                (stim_q[F_WARP +: WARP_W]),
        .op_dest_q                (stim_q[F_DEST +: DEST_W]),
        .op_is_store_q            (stim_q[F_CTL+9]),
        .op_is_shared_q           (stim_q[F_CTL+10]),
        .op_size_q                (stim_q[F_SIZE +: 2]),
        .op_signed_q              (stim_q[F_CTL+11]),
        .op_mask_q                (stim_q[F_MASK +: LANES]),
        .op_imm_q                 (stim_q[F_IMM +: WORD_W]),
        .op_base_q                (stim_q[F_BASE +: VEC_W]),
        .op_stdata_q              (stim_q[F_STD +: VEC_W]),
        .lsu_busy_q               (lsu_busy_q),
        .s_beat_push_q            (s_beat_push_q),
        .s_beat_data_q            (s_beat_data_q),
        .s_meta_push_q            (s_meta_push_q),
        .s_meta_data_q            (s_meta_data_q),
        .s_entry_free_q           (stim_q[F_SIZE]),
        .avl_read                 (avl_read),
        .avl_write                (avl_write),
        .avl_address              (avl_address),
        .avl_burstcount           (avl_burstcount),
        .avl_writedata            (avl_writedata),
        .avl_byteenable           (avl_byteenable),
        .avl_waitrequest          (stim_q[F_SIZE+1]),
        .avl_readdatavalid        (stim_q[F_DEST]),
        .avl_readdata             (stim_q[F_RDAT +: AVL_W]),
        .wbr_valid_q              (wbr_valid_q),
        .wbr_warp_q               (wbr_warp_q),
        .wbr_dest_q               (wbr_dest_q),
        .wbr_mask_q               (wbr_mask_q),
        .wbr_data_q               (wbr_data_q),
        .wbr_accept               (wbr_accept),
        .st_idle                  (st_idle),
        .st_mem_transport_idle    (st_mem_transport_idle),
        .st_fifo_count_q          (st_fifo_count_q),
        .st_fifo_pushes_q         (st_fifo_pushes_q),
        .st_l1_stall_q            (st_l1_stall_q),
        .eret_valid_q             (eret_valid_q),
        .eret_warp_q              (eret_warp_q),
        .gxd_valid_q              (gxd_valid_q),
        .gxd_warp_q               (gxd_warp_q),
        .mem_rd_slot_staged       (mem_rd_slot_staged),
        .obs_copy_rd_req_valid_q  (obs_copy_rd_req_valid_q),
        .obs_copy_rd_req_id_q     (obs_copy_rd_req_id_q),
        .obs_copy_rd_slot_staged  (obs_copy_rd_slot_staged),
        .obs_l1_rd_req_valid_q    (obs_l1_rd_req_valid_q),
        .obs_copy_resp_valid_q    (obs_copy_resp_valid_q),
        .obs_copy_resp_id_q       (obs_copy_resp_id_q),
        .obs_copy_resp_pop        (obs_copy_resp_pop),
        .obs_eng_cl_en            (obs_eng_cl_en),
        .obs_eng_owned_q          (obs_eng_owned_q),
        .obs_eng_acquire          (obs_eng_acquire),
        .obs_eng_wr_port_busy_q   (obs_eng_wr_port_busy_q),
        .sm_fifo_push             (sm_fifo_push),
        .sm_fifo_entry            (sm_fifo_entry),
        .sm_fifo_full_q           (sm_fifo_full_q),
        .sm_fifo_size_q           (sm_fifo_size_q),
        .sm_completions_q         (sm_completions_q),
        .sm_wb_valid_q            (sm_wb_valid_q),
        .sm_wb_warp_q             (sm_wb_warp_q),
        .sm_wb_dest_q             (sm_wb_dest_q),
        .sm_wb_data_q             (sm_wb_data_q),
        .sm_wb_take               (sm_wb_take),
        .sm_strm_rd_en            (sm_strm_rd_en),
        .sm_strm_rd_addr          (stim_q[F_SADDR +: SM_ADDR_W]),
        .sm_strm_rd_data_q        (sm_strm_rd_data_q),
        .sm_strm_owned_q          (sm_strm_owned_q),
        .sm_strm_acquire          (sm_strm_acquire),
        .sm_strm_port_busy_q      (sm_strm_port_busy_q),
        .sm_store_path_quiescent_q(sm_store_path_quiescent_q)
    );

    // ---- output capture + fold ---------------------------------------------
    localparam int unsigned PART_W    = 128;
    localparam int unsigned WB_PARTS  = VEC_W / PART_W;                // 8
    localparam int unsigned SB_PARTS  = BREC_W / PART_W;               // 4
    localparam int unsigned WD_PARTS  = AVL_W / PART_W;                // 2
    localparam int unsigned SW_PARTS  = VEC_W / PART_W;                // 8
    localparam int unsigned SR_PARTS  = SM_ROW_B / PART_W;             // 4
    localparam int unsigned CMD_CAP_W = 2 + ADDR_W + BC_W + BE_W;      // 77

    // Stage 1a: zero-logic capture of the combinational outputs.
    logic [CMD_CAP_W-1:0] cap_cmd_q;
    logic [AVL_W-1:0]     cap_wdata_q;
    logic [6:0]           cap_bwd_q;

    // Stage 1b: partial folds over the registered outputs.
    logic [WB_PARTS-1:0] fold_wb_q;
    logic [SB_PARTS-1:0] fold_sb_q;
    logic [SW_PARTS-1:0] fold_sw_q;
    logic [SR_PARTS-1:0] fold_sr_q;
    logic                fold_narrow_q;

    // Stage 2: folds over the captures, then one combine flop.
    logic [WD_PARTS-1:0] fold_wdata_q;
    logic                fold_cmd_q;
    logic                fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cap_cmd_q     <= '0;
            cap_wdata_q   <= '0;
            cap_bwd_q     <= '0;
            fold_wb_q     <= '0;
            fold_sb_q     <= '0;
            fold_sw_q     <= '0;
            fold_sr_q     <= '0;
            fold_narrow_q <= 1'b0;
            fold_wdata_q  <= '0;
            fold_cmd_q    <= 1'b0;
            fold_q        <= 1'b0;
        end else begin
            cap_cmd_q   <= {avl_read, avl_write, avl_address, avl_burstcount,
                            avl_byteenable};
            cap_wdata_q <= avl_writedata;
            cap_bwd_q   <= {st_idle, st_mem_transport_idle,
                            mem_rd_slot_staged,
                            obs_copy_rd_slot_staged, obs_copy_resp_pop,
                            obs_eng_cl_en, obs_eng_acquire};
            for (int unsigned k = 0; k < WB_PARTS; k++) begin
                fold_wb_q[k] <= ^wbr_data_q[k*PART_W +: PART_W];
            end
            for (int unsigned k = 0; k < SB_PARTS; k++) begin
                fold_sb_q[k] <= ^s_beat_data_q[k*PART_W +: PART_W];
            end
            for (int unsigned k = 0; k < SW_PARTS; k++) begin
                fold_sw_q[k] <= ^sm_wb_data_q[k*PART_W +: PART_W];
            end
            for (int unsigned k = 0; k < SR_PARTS; k++) begin
                fold_sr_q[k] <= ^sm_strm_rd_data_q[k*PART_W +: PART_W];
            end
            fold_narrow_q <= ^{cp_fifo_full_q, cp_fifo_size_q,
                               cp_fifo_pushes_q, cp_comp_valid_q,
                               cp_comp_warp_q, cp_busy_q,
                               lsu_busy_q, s_beat_push_q, s_meta_push_q,
                               s_meta_data_q, wbr_valid_q, wbr_warp_q,
                               wbr_dest_q, wbr_mask_q, st_fifo_count_q,
                               st_fifo_pushes_q,
                               st_l1_stall_q, eret_valid_q, eret_warp_q,
                               gxd_valid_q, gxd_warp_q,
                               obs_copy_rd_req_valid_q, obs_copy_rd_req_id_q,
                               obs_copy_resp_valid_q, obs_copy_resp_id_q,
                               obs_eng_owned_q, obs_eng_wr_port_busy_q,
                               obs_l1_rd_req_valid_q,
                               sm_fifo_full_q, sm_fifo_size_q,
                               sm_completions_q, sm_wb_valid_q,
                               sm_wb_warp_q, sm_wb_dest_q,
                               sm_strm_port_busy_q, sm_store_path_quiescent_q};
            for (int unsigned k = 0; k < WD_PARTS; k++) begin
                fold_wdata_q[k] <= ^cap_wdata_q[k*PART_W +: PART_W];
            end
            fold_cmd_q <= ^cap_cmd_q;
            fold_q     <= (^fold_wb_q) ^ (^fold_sb_q) ^ (^fold_sw_q)
                          ^ (^fold_sr_q) ^ fold_narrow_q ^ (^fold_wdata_q)
                          ^ fold_cmd_q ^ (^cap_bwd_q);
        end
    end

    assign dout = fold_q;

endmodule
