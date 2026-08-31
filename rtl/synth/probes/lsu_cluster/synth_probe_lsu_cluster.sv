// synth_probe_lsu_cluster — standalone fit-assertion top for the WHOLE LOAD/
// STORE UNIT at its shipped shape: `lsu_cluster` = `lsu_agen` +
// `lsu_addr_fifo` + `lsu_coalescer` + `l1_cluster` (and its seven members) +
// `lsu_gather_file`, at LANES 32 / AGEN_BEAT_LANES 8 / BEAT_LANES 8 / 256 sets
// of 128 bytes / 4 MSHRs / 8 warps / a 16-bit client tag, driven from a
// registered dispatch face and terminating at the Avalon-MM pins and the
// writeback request.
//
// WHAT ONLY THIS COMPOSITION CAN ANSWER. Every member has its own probe — P23
// the whole L1 (40 M10K, informational slack), P24 the AGU and its decoupling
// FIFO (13 M10K), P25 the coalescer (0 M10K, 13 MLAB), P26 the gather file
// (32 M10K).
// What NONE of them measures is the cones reaching ACROSS the four front-end
// boundaries, and that is this probe's subject:
//
//   1. **M10K == 85, DSP == 0 — THE HARD GATE.** The composition's block budget
//      is the sum of its separately fit-confirmed parts and nothing else:
//      40 (`l1_cluster` — 32 data-array banks + 1 tag store + 7 fill-skid rows,
//      P23) + 13 (`lsu_addr_fifo`'s beat queue, one `fifo_ram` of 16 x 512
//      width-sliced at x40, P24) + 32 (`lsu_gather_file`'s value RAM, one
//      `prim_ram_sdp_be` of 8 x 1,024 sliced at the byte-enabled x32, P26)
//      + 0 (`lsu_agen` and `lsu_cluster` itself instantiate no storage at all;
//      `lsu_coalescer`'s store-word bank is LUTRAM, counted on the `mlab` row
//      and not here). ABOVE 85 is a rule-2 inference in one of the
//      all-fabric members, the P13 verdict-sidecar class: the candidates here
//      are the coalescer's 2,048-bit working register (a VARIABLE-INDEX write,
//      the exact failing pattern) and the AGU's select rank. BELOW 85 is a
//      cross-instance packing finding worth recording rather than a failure —
//      P6 (52 not 64) and P12 (85, the command queue packing to one block) both
//      landed there.
//
//   2. **THE TIMING, INFORMATIONAL.** No slack gate is asserted; see
//      expected.json for the reasoning and for which violator families would
//      make the number a regression rather than noise.
//
//      Candidate cross-boundary cones, pre-registered in expected order:
//        (a) THE ADDR FIFO'S BEAT HEAD INTO THE WORKING REGISTER — 512 bits off
//            `fifo_ram`'s show-ahead output path into the coalescer's
//            variable-index unload write, two module boundaries and the one
//            place a wide FIFO read meets a decoded 2,048-flop enable network.
//        (b) THE ELECTION CONE INTO THE CACHE'S CLIENT SLOT — measured
//            standalone at P25 as two registered halves, but `cmd_off_q`
//            (224 b) is a bit-slice of the coalescer's working register that
//            fans out into `l1_data_array`'s operand record across a hierarchy
//            boundary. Beside it runs the STORE PAYLOAD BEAT, the one cone
//            that exists ONLY in this composition: the coalescer's
//            asynchronous LUTRAM read, `lsu_l1`'s 2:1 against the MSHR's own
//            column read, and the array's record row, three module boundaries
//            with no intervening flop — with `cmd_dtake` running back the
//            other way, from the array's `cmd_stall` to the coalescer's
//            payload pointer enable.
//        (c) THE EXTRACTION PORT INTO THE GATHER RAM'S BYTE ENABLES — the
//            cache's per-beat serve mask placed at the beat's phase and widened
//            to 128 byte lanes, and the beat's 256 bits replicating across the
//            value RAM's 1,024-bit write port.
//        (d) THE ENTRY-GATE LOOP — `lsu_addr_fifo`'s `entry_free_q` into the
//            AGU's `face_free`/`start_now` decode, already measured inside P24
//            and unchanged by the composition, listed so its absence is
//            confirmed rather than assumed.
//        (e) THE §5.3.4 COPY-CLIENT FACE, new at the copy-engine composition
//            and PURE PASS-THROUGH at this level: the 2:1 read-slot select, the
//            response-pop OR and the yield AND all live inside `l1_cluster`
//            (P23 cone (e)), and this node adds only wires. Listed so the
//            re-fit confirms that rather than assuming it — a resource or
//            timing move here is a rule-3 inference finding, fix-or-revert.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE (the l1_cluster probe's, at this node's port list)
//
//   - THE STIMULUS DECODE IS REGISTERED, every DUT input a bare slice of one
//     shift register with zero logic between flop and pin.
//   - THE STIMULUS MUST BE DISTINCT BITS. `op_base_q` and `op_stdata_q` are
//     1,024 bits EACH and are exactly what the AGU's 4:1 beat select and its
//     adder bank are made of; a replicated or shared payload would collapse the
//     select rank's cone and the store half's at once, so the two take
//     non-overlapping windows. The Avalon read word takes a second window
//     overlapping the base vector (the P15/P23 idiom): it feeds the fill skid,
//     a cone disjoint from address generation.
//   - THE COMBINATIONAL OUTPUTS GET ZERO-LOGIC CAPTURE FLOPS: `st_idle`,
//     `st_mem_transport_idle`, `mem_rd_slot_staged` and the Avalon command
//     group.
//   - THE OUTPUT FOLD IS PIPELINED in 128-bit partials over the writeback
//     packet, the shared-memory beat record and the Avalon write word (the P9
//     lesson: an unpipelined fold becomes the probe's own worst path).
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_lsu_cluster (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned LANES           = 32;
    localparam int unsigned AGEN_BEAT_LANES = 8;
    localparam int unsigned BEAT_LANES      = 8;
    localparam int unsigned LINES           = 256;
    localparam int unsigned LINE_WORDS      = 32;
    localparam int unsigned WORD_W          = 32;
    localparam int unsigned NUM_MSHRS       = lsu_pkg::NUM_MSHRS;
    localparam int unsigned FIFO_ENTRIES    = 4;
    localparam int unsigned NUM_WARPS       = lsu_pkg::NUM_WARPS;
    localparam int unsigned WARP_W          = lsu_pkg::WARP_W;
    localparam int unsigned DEST_W          = 5;
    localparam int unsigned CLIENT_TAG_W    = 16;

    localparam int unsigned ADDR_W = lsu_pkg::ADDR_W;              // 32
    localparam int unsigned AVL_W  = lsu_pkg::AVL_DATA_W;          // 256
    localparam int unsigned BE_W   = lsu_pkg::AVL_BE_W;            // 32
    localparam int unsigned BC_W   = lsu_pkg::BURSTCOUNT_W;        // 11
    localparam int unsigned VEC_W  = LANES * WORD_W;               // 1024
    localparam int unsigned BREC_W = 2 * AGEN_BEAT_LANES * WORD_W; // 512
    localparam int unsigned META_W = LANES + 1 + 2 + 1 + DEST_W + WARP_W;  // 44
    localparam int unsigned FCNT_W = $clog2(FIFO_ENTRIES + 1);     // 3
    localparam int unsigned MEM_ID_W   = lsu_pkg::MEM_ID_W;        // 4
    localparam int unsigned BEAT_IDX_W = $clog2(lsu_pkg::LINE_BEATS);  // 2

    // ---- stimulus -----------------------------------------------------------
    // Field placement: the operation's narrow fields in the low window, then the
    // control bits, then the two 1,024-bit operand vectors as DISJOINT windows
    // (see the header), with the Avalon read word overlaid on the base vector.
    localparam int unsigned F_WARP = 0;
    localparam int unsigned F_DEST = F_WARP + WARP_W;              // 3
    localparam int unsigned F_SIZE = F_DEST + DEST_W;              // 8
    localparam int unsigned F_MASK = F_SIZE + 2;                   // 10
    localparam int unsigned F_IMM  = F_MASK + LANES;               // 42
    localparam int unsigned F_CTL  = F_IMM + WORD_W;               // 74
    localparam int unsigned CTL_W  = 10;
    localparam int unsigned F_BASE = F_CTL + CTL_W;                // 84
    localparam int unsigned F_STD  = F_BASE + VEC_W;               // 1108
    localparam int unsigned STIM_W = F_STD + VEC_W;                // 2132
    localparam int unsigned F_RDAT = 300;   // the overlaid second window
    // The §5.3.4 copy client's request, as two further overlaid windows (the
    // same idiom as the Avalon read word above): the slot mux and the read
    // queue's push are a cone disjoint from address generation.
    localparam int unsigned F_CADR = 700;
    localparam int unsigned F_CID  = 1300;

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

    // ---- DUT ----------------------------------------------------------------
    logic                busy_q;
    logic                s_beat_push_q;
    logic [BREC_W-1:0]   s_beat_data_q;
    logic                s_meta_push_q;
    logic [META_W-1:0]   s_meta_data_q;
    logic                avl_read;
    logic                avl_write;
    logic [ADDR_W-1:0]   avl_address;
    logic [BC_W-1:0]     avl_burstcount;
    logic [AVL_W-1:0]    avl_writedata;
    logic [BE_W-1:0]     avl_byteenable;
    logic                wbr_valid_q;
    logic [WARP_W-1:0]   wbr_warp_q;
    logic [DEST_W-1:0]   wbr_dest_q;
    logic [LANES-1:0]    wbr_mask_q;
    logic [VEC_W-1:0]    wbr_data_q;
    logic                st_idle;
    logic                st_mem_transport_idle;
    logic [FCNT_W-1:0]   st_fifo_count_q;
    logic [FCNT_W:0]     st_fifo_pushes_q;
    logic [3:0]          st_l1_stall_q;
    logic                eret_valid_q;
    logic [WARP_W-1:0]   eret_warp_q;
    logic                gxd_valid_q;
    logic [WARP_W-1:0]   gxd_warp_q;
    logic                mem_rd_slot_staged;
    logic                copy_rd_slot_staged;
    logic                cache_rd_req_valid_q;
    logic                copy_resp_valid_q;
    logic [MEM_ID_W-1:0] copy_resp_id_q;
    logic [ADDR_W-1:0]   copy_resp_addr_q;
    logic                copy_fill_beat_valid_q;
    logic [MEM_ID_W-1:0] copy_fill_beat_id_q;
    logic [BEAT_IDX_W-1:0] copy_fill_beat_idx_q;
    logic [AVL_W-1:0]    copy_fill_beat_data_q;

    lsu_cluster #(
        .LANES          (LANES),
        .AGEN_BEAT_LANES(AGEN_BEAT_LANES),
        .BEAT_LANES     (BEAT_LANES),
        .LINES          (LINES),
        .LINE_WORDS     (LINE_WORDS),
        .WORD_W         (WORD_W),
        .NUM_MSHRS      (NUM_MSHRS),
        .FIFO_ENTRIES   (FIFO_ENTRIES),
        .NUM_WARPS      (NUM_WARPS),
        .WARP_W         (WARP_W),
        .DEST_W         (DEST_W),
        .CLIENT_TAG_W   (CLIENT_TAG_W)
    ) u_lsu (
        .clk               (clk),
        .rst_n             (rst_n),
        .flash_inv         (flash_inv_q),
        .op_valid_q        (stim_q[F_CTL]),
        .op_warp_q         (stim_q[F_WARP +: WARP_W]),
        .op_dest_q         (stim_q[F_DEST +: DEST_W]),
        .op_is_store_q     (stim_q[F_CTL+1]),
        .op_is_shared_q    (stim_q[F_CTL+2]),
        .op_size_q         (stim_q[F_SIZE +: 2]),
        .op_signed_q       (stim_q[F_CTL+3]),
        .op_mask_q         (stim_q[F_MASK +: LANES]),
        .op_imm_q          (stim_q[F_IMM +: WORD_W]),
        .op_base_q         (stim_q[F_BASE +: VEC_W]),
        .op_stdata_q       (stim_q[F_STD +: VEC_W]),
        .busy_q            (busy_q),
        .s_beat_push_q     (s_beat_push_q),
        .s_beat_data_q     (s_beat_data_q),
        .s_meta_push_q     (s_meta_push_q),
        .s_meta_data_q     (s_meta_data_q),
        .s_entry_free_q    (stim_q[F_CTL+4]),
        .copy_rd_req_valid_q   (stim_q[F_CTL+8]),
        .copy_rd_req_addr_q    (stim_q[F_CADR +: ADDR_W]),
        .copy_rd_req_id_q      (stim_q[F_CID +: MEM_ID_W]),
        .copy_rd_slot_staged   (copy_rd_slot_staged),
        .cache_rd_req_valid_q  (cache_rd_req_valid_q),
        .copy_resp_valid_q     (copy_resp_valid_q),
        .copy_resp_id_q        (copy_resp_id_q),
        .copy_resp_addr_q      (copy_resp_addr_q),
        .copy_resp_pop         (stim_q[F_CTL+9]),
        .copy_fill_beat_valid_q(copy_fill_beat_valid_q),
        .copy_fill_beat_id_q   (copy_fill_beat_id_q),
        .copy_fill_beat_idx_q  (copy_fill_beat_idx_q),
        .copy_fill_beat_data_q (copy_fill_beat_data_q),
        .avl_read          (avl_read),
        .avl_write         (avl_write),
        .avl_address       (avl_address),
        .avl_burstcount    (avl_burstcount),
        .avl_writedata     (avl_writedata),
        .avl_byteenable    (avl_byteenable),
        .avl_waitrequest   (stim_q[F_CTL+5]),
        .avl_readdatavalid (stim_q[F_CTL+6]),
        .avl_readdata      (stim_q[F_RDAT +: AVL_W]),
        .wbr_valid_q       (wbr_valid_q),
        .wbr_warp_q        (wbr_warp_q),
        .wbr_dest_q        (wbr_dest_q),
        .wbr_mask_q        (wbr_mask_q),
        .wbr_data_q        (wbr_data_q),
        .wbr_accept        (stim_q[F_CTL+7]),
        .st_idle           (st_idle),
        .st_mem_transport_idle(st_mem_transport_idle),
        .st_fifo_count_q   (st_fifo_count_q),
        .st_fifo_pushes_q  (st_fifo_pushes_q),
        .st_l1_stall_q     (st_l1_stall_q),
        .eret_valid_q      (eret_valid_q),
        .eret_warp_q       (eret_warp_q),
        .gxd_valid_q       (gxd_valid_q),
        .gxd_warp_q        (gxd_warp_q),
        .mem_rd_slot_staged(mem_rd_slot_staged)
    );

    // ---- output capture + fold ---------------------------------------------
    localparam int unsigned PART_W    = 128;
    localparam int unsigned WB_PARTS  = VEC_W / PART_W;            // 8
    localparam int unsigned SB_PARTS  = BREC_W / PART_W;           // 4
    localparam int unsigned WD_PARTS  = AVL_W / PART_W;            // 2
    localparam int unsigned CMD_CAP_W = 2 + ADDR_W + BC_W + BE_W;  // 77

    // Stage 1a: zero-logic capture of the combinational outputs.
    logic [CMD_CAP_W-1:0] cap_cmd_q;
    logic [AVL_W-1:0]     cap_wdata_q;
    logic [3:0]           cap_bwd_q;

    // Stage 1b: partial folds over the registered outputs.
    logic [WB_PARTS-1:0] fold_wb_q;
    logic [SB_PARTS-1:0] fold_sb_q;
    logic [WD_PARTS-1:0] fold_fill_q;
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
            fold_fill_q   <= '0;
            fold_narrow_q <= 1'b0;
            fold_wdata_q  <= '0;
            fold_cmd_q    <= 1'b0;
            fold_q        <= 1'b0;
        end else begin
            cap_cmd_q   <= {avl_read, avl_write, avl_address, avl_burstcount,
                            avl_byteenable};
            cap_wdata_q <= avl_writedata;
            cap_bwd_q   <= {st_idle, st_mem_transport_idle,
                            mem_rd_slot_staged, copy_rd_slot_staged};
            for (int unsigned k = 0; k < WB_PARTS; k++) begin
                fold_wb_q[k] <= ^wbr_data_q[k*PART_W +: PART_W];
            end
            for (int unsigned k = 0; k < SB_PARTS; k++) begin
                fold_sb_q[k] <= ^s_beat_data_q[k*PART_W +: PART_W];
            end
            for (int unsigned k = 0; k < WD_PARTS; k++) begin
                fold_fill_q[k] <= ^copy_fill_beat_data_q[k*PART_W +: PART_W];
            end
            fold_narrow_q <= ^{busy_q, s_beat_push_q, s_meta_push_q,
                               s_meta_data_q, wbr_valid_q, wbr_warp_q,
                               wbr_dest_q, wbr_mask_q, st_fifo_count_q,
                               st_fifo_pushes_q,
                               st_l1_stall_q, eret_valid_q, eret_warp_q,
                               gxd_valid_q, gxd_warp_q,
                               copy_resp_valid_q, copy_resp_id_q,
                               copy_resp_addr_q, copy_fill_beat_valid_q,
                               copy_fill_beat_id_q, copy_fill_beat_idx_q,
                               cache_rd_req_valid_q};
            for (int unsigned k = 0; k < WD_PARTS; k++) begin
                fold_wdata_q[k] <= ^cap_wdata_q[k*PART_W +: PART_W];
            end
            fold_cmd_q <= ^cap_cmd_q;
            fold_q     <= (^fold_wb_q) ^ (^fold_sb_q) ^ (^fold_fill_q)
                          ^ fold_narrow_q ^ (^fold_wdata_q) ^ fold_cmd_q
                          ^ (^cap_bwd_q);
        end
    end

    assign dout = fold_q;

endmodule
