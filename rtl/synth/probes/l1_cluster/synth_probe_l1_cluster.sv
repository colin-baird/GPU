// synth_probe_l1_cluster — standalone fit-assertion top for the WHOLE L1 data
// cache at its shipped shape: `l1_cluster` = `lsu_l1` + `l1_tag_array` +
// `l1_pin_file` + `l1_mshr` + `l1_data_array` (+ `l1_bank_array`) +
// `l1_fill_skid` + `lsu_mem_cluster`, at LANES 32 / BEAT_LANES 8 / 256 sets of
// 128 bytes / 4 MSHRs, driven from a registered client face and terminating at
// the Avalon-MM pins.
//
// WHAT ONLY THE COMPOSITION CAN ANSWER. Every leaf has its own probe — P18 the
// data array (32 M10K, −1.712 ns at a user-signed −2.0 floor), P19 the tags
// (1 M10K, +1.176), P20 the MSHR file and pin ledger (0 M10K, +0.18), P21 the
// fill skid (7 M10K, +1.546), P17 the transport (0 M10K, +0.711). What NONE of
// them measures is the controller's cones reaching ACROSS those boundaries,
// and that is this probe's entire subject:
//
//   1. **M10K == 40, DSP == 0.** The composition's block budget is the sum of
//      its parts and nothing else: 32 (the data array's byte-enabled banks,
//      one per line word) + 1 (the tag store) + 7 (the fill skid's beat
//      queue). A count ABOVE 40 is a rule-2 inference somewhere in the two
//      all-fabric members (`lsu_l1`'s write record, the MSHR file, the pin
//      ledger, the transport's five `fifo_reg` queues) — the P13
//      verdict-sidecar failure class. A count BELOW 40 means the fitter packed
//      across an instance boundary, which is a finding worth having (P6 and
//      P12 both did exactly that) rather than a failure.
//
//   2. **THE TIMING, as a PROVISIONAL gate at `>= -2.0 ns`.** The floor is
//      INHERITED, not chosen: it is the user-signed floor the data array's
//      five-round P18 campaign settled on, and the array is the weakest member
//      of this composition by a wide margin. A cluster-level gate has not been
//      set, so this assertion is a placeholder that says "the composition did
//      not make its weakest member worse" — it is NOT a statement that the L1
//      closes at 150 MHz, and it must be replaced by a user-set cluster gate
//      before anything is concluded from a pass. This is also the THIN-MARGIN
//      RE-CHECK the P20 (+0.18), P19 (+1.176) and P21 (+1.546) harvests owe:
//      each closed standalone, and P20's margin in particular is inside the
//      fit-to-fit noise band this project has measured repeatedly, so the
//      composition is where those three are re-priced under real fan-out.
//
//      Candidate cones, pre-registered in expected order:
//        (a) THE CONTROLLER'S OPERAND MUX into `l1_data_array`'s command port
//            — a 3-way select over the control columns terminating in the
//            array's operand record, with the array's own `cmd_stall` (three
//            ROW_W comparators) qualifying the grant on the same cycle. This
//            is the one path that is longer in the composition than in either
//            half. Its store-payload half is now a separate and longer cone:
//            the client's LUTRAM read reaching `lsu_l1`'s 2:1 and on to the
//            array's record row, THREE module boundaries with no flop in
//            between, and the drain's column read taking the same 2:1 from the
//            MSHR side.
//        (b) THE ARRAY'S OWN WORST FAMILY, unchanged from P18 — the gather
//            AND-OR and the store merge. If the composition lands here, the
//            cluster is exactly as fast as the array and the controller costs
//            nothing.
//        (c) THE VERDICT CONJUNCTION — `l1_tag_array`'s registered verdict and
//            `l1_pin_file`'s registered pin bit meeting `l1_mshr`'s same-line
//            comparator bank (`alloc_merge`, combinational) in the
//            controller's disposition rank. Three units' outputs into one
//            flop; shallow, but it is the cone the N+2 alignment was built
//            for and it exists nowhere else.
//        (d) THE COMPOSE TAP into the transport's write slot — 1,152 bits of
//            two-input OR crossing two module boundaries into a register whose
//            enable is qualified by the transport's `wr_req_stall`.
//        (e) THE §5.3.4 TWO-CLIENT READ SLOT, new at the copy-engine
//            composition: a 2:1 select on {valid, 32-bit address, id} between
//            `l1_mshr`'s registered request and the copy client's, terminating
//            in the transport's read queue push; the OR of the two response
//            pops; and the YIELD wire, `ms_alloc_valid && !ms_alloc_merge`,
//            which taps the SAME comparator bank cone (c) already names and
//            takes it OUT of the node rather than into a flop. Expected to
//            cost nothing — it is one select, one OR and one AND — and the
//            RESOURCE assertion is unchanged (the face adds no storage).
//
// ---------------------------------------------------------------------
// HARNESS SHAPE
//
//   - THE STIMULUS DECODE IS REGISTERED, every DUT input a bare slice of one
//     shift register with zero logic between flop and pin.
//   - THE STIMULUS MUST BE DISTINCT BITS. The client payload beat (256 b) and
//     the per-lane byte offsets (224 b) are what the array's crossbar and the
//     controller's mux are made of; a replicated payload would collapse both
//     at once. The Avalon read word takes a second, differently-aligned window
//     (the P15 idiom) — it feeds the fill skid, a disjoint cone.
//   - THE TOP 1,024-BIT WINDOW IS A POOL, NOT A PIN. The client payload is one
//     256-bit beat now and takes the top slice of the line-sized window the
//     register always had. Every bit below it stays live because the register
//     is a shift chain, and freezing the harness geometry across the reshape
//     keeps the whole of this probe's register delta attributable to the DUT.
//   - THE COMBINATIONAL OUTPUTS GET ZERO-LOGIC CAPTURE FLOPS: `cmd_stall`,
//     `cmd_dtake` — the payload-consume pulse the coalescer's pointer enable
//     reads, so it must terminate in a flop rather than a fold — and the whole
//     Avalon command group.
//   - THE OUTPUT FOLD IS PIPELINED in 128-bit partials over the writeback line
//     and the Avalon write word (the P9 lesson).
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_l1_cluster (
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
    localparam int unsigned NUM_MSHRS    = lsu_pkg::NUM_MSHRS;
    localparam int unsigned CLIENT_TAG_W = 16;

    localparam int unsigned ADDR_W = lsu_pkg::ADDR_W;                 // 32
    localparam int unsigned AVL_W  = lsu_pkg::AVL_DATA_W;             // 256
    localparam int unsigned BE_W   = lsu_pkg::AVL_BE_W;               // 32
    localparam int unsigned BC_W   = lsu_pkg::BURSTCOUNT_W;           // 11
    localparam int unsigned BOFF_W = $clog2(lsu_pkg::LINE_BYTES);     // 7
    localparam int unsigned LADR_W = ADDR_W - BOFF_W;                 // 25
    localparam int unsigned OFF_W  = $clog2(LINE_WORDS*WORD_W/8);     // 7
    localparam int unsigned OFFV_W = LANES * OFF_W;                   // 224
    localparam int unsigned PAYV_W = LANES * WORD_W;                  // 1024
    localparam int unsigned WBEAT_W = BEAT_LANES * WORD_W;            // 256
    localparam int unsigned MEM_ID_W  = lsu_pkg::MEM_ID_W;            // 5
    localparam int unsigned BEAT_IDX_W = $clog2(lsu_pkg::LINE_BEATS); // 2

    // ---- stimulus -----------------------------------------------------------
    // Field placement: the command's narrow fields in the low window, the
    // per-lane offsets above them, a line-sized pool as the TOP window with the
    // 256-bit store payload beat taking its top slice, and the Avalon read word
    // as a second window overlapping neither cone the other two feed.
    localparam int unsigned F_LADR = 0;
    localparam int unsigned F_SIZE = F_LADR + LADR_W;                 // 25
    localparam int unsigned F_CTAG = F_SIZE + 2;                      // 27
    localparam int unsigned F_MASK = F_CTAG + CLIENT_TAG_W;           // 43
    localparam int unsigned F_OFF  = F_MASK + LANES;                  // 75
    localparam int unsigned F_CTL  = F_OFF  + OFFV_W;                 // 299
    localparam int unsigned CTL_W  = 8;
    localparam int unsigned STIM_W = F_CTL + CTL_W + PAYV_W;          // 1331
    localparam int unsigned F_RDAT = 211;   // the second window
    // The §5.3.4 copy client's request, as two further windows inside the
    // top pool. Overlapping windows are the P15/P23 idiom and are correct
    // here for the same reason the Avalon read word overlaps the offsets: the
    // slot mux and the read queue's push are a cone disjoint from the array's
    // crossbar and from the controller's operand mux.
    localparam int unsigned F_CADR = 600;
    localparam int unsigned F_CID  = 900;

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
    logic                    cmd_stall;
    logic                    cmd_dtake;
    logic                    cmd_done_q;
    logic                    cmd_retry_q;
    logic [1:0]              cmd_reason_q;
    logic                    wb_valid_q;
    logic [LANES-1:0]        wb_mask_q;
    logic [CLIENT_TAG_W-1:0] wb_tag_q;
    logic                    wbb_valid_q;
    logic [WBEAT_W-1:0]      wbb_data_q;
    logic [BEAT_LANES-1:0]   wbb_srv_q;
    logic [LANES/BEAT_LANES-1:0] wbb_ph_oh_q;
    logic                    wbb_last_q;
    logic [CLIENT_TAG_W-1:0] wbb_tag_q;
    logic                    avl_read;
    logic                    avl_write;
    logic [ADDR_W-1:0]       avl_address;
    logic [BC_W-1:0]         avl_burstcount;
    logic [AVL_W-1:0]        avl_writedata;
    logic [BE_W-1:0]         avl_byteenable;
    logic                    st_idle_q;
    logic [3:0]              st_stall_q;
    logic                    mem_transport_idle;
    logic                    mem_rd_slot_staged;
    logic                    copy_rd_slot_staged;
    logic                    cache_rd_req_valid_q;
    logic                    copy_resp_valid_q;
    logic [MEM_ID_W-1:0]     copy_resp_id_q;
    logic [ADDR_W-1:0]       copy_resp_addr_q;
    logic                    copy_fill_beat_valid_q;
    logic [MEM_ID_W-1:0]     copy_fill_beat_id_q;
    logic [BEAT_IDX_W-1:0]   copy_fill_beat_idx_q;
    logic [AVL_W-1:0]        copy_fill_beat_data_q;

    l1_cluster #(
        .LANES       (LANES),
        .BEAT_LANES  (BEAT_LANES),
        .LINES       (LINES),
        .LINE_WORDS  (LINE_WORDS),
        .WORD_W      (WORD_W),
        .NUM_MSHRS   (NUM_MSHRS),
        .CLIENT_TAG_W(CLIENT_TAG_W)
    ) u_l1 (
        .clk               (clk),
        .rst_n             (rst_n),
        .flash_inv         (flash_inv_q),
        .cmd_valid_q       (stim_q[F_CTL]),
        .cmd_is_store_q    (stim_q[F_CTL+1]),
        .cmd_line_addr_q   (stim_q[F_LADR +: LADR_W]),
        // The unmuxed pair: slot 0 the line, slot 1 its complement (a distinct
        // comparator bank, as the composition has), the seat a stimulus bit.
        .cmd_line_addr_lo_q(stim_q[F_LADR +: LADR_W]),
        .cmd_line_addr_hi_q(~stim_q[F_LADR +: LADR_W]),
        .cmd_line_sel_q    (stim_q[F_LADR]),
        .cmd_size_q        (stim_q[F_SIZE +: 2]),
        .cmd_signed_q      (stim_q[F_CTL+2]),
        .cmd_mask_q        (stim_q[F_MASK +: LANES]),
        .cmd_off_q         (stim_q[F_OFF +: OFFV_W]),
        .cmd_tag_q         (stim_q[F_CTAG +: CLIENT_TAG_W]),
        .cmd_wbeat_q       (stim_q[STIM_W-1 -: WBEAT_W]),
        .copy_rd_req_valid_q   (stim_q[F_CTL+5]),
        .copy_rd_req_addr_q    (stim_q[F_CADR +: ADDR_W]),
        .copy_rd_req_id_q      (stim_q[F_CID +: MEM_ID_W]),
        .copy_rd_slot_staged   (copy_rd_slot_staged),
        .cache_rd_req_valid_q  (cache_rd_req_valid_q),
        .copy_resp_valid_q     (copy_resp_valid_q),
        .copy_resp_id_q        (copy_resp_id_q),
        .copy_resp_addr_q      (copy_resp_addr_q),
        .copy_resp_pop         (stim_q[F_CTL+6]),
        .copy_fill_beat_valid_q(copy_fill_beat_valid_q),
        .copy_fill_beat_id_q   (copy_fill_beat_id_q),
        .copy_fill_beat_idx_q  (copy_fill_beat_idx_q),
        .copy_fill_beat_data_q (copy_fill_beat_data_q),
        .cmd_stall         (cmd_stall),
        .cmd_dtake         (cmd_dtake),
        .cmd_done_q        (cmd_done_q),
        .cmd_retry_q       (cmd_retry_q),
        .cmd_reason_q      (cmd_reason_q),
        .wb_valid_q        (wb_valid_q),
        .wb_mask_q         (wb_mask_q),
        .wb_tag_q          (wb_tag_q),
        .wbb_valid_q       (wbb_valid_q),
        .wbb_data_q        (wbb_data_q),
        .wbb_srv_q         (wbb_srv_q),
        .wbb_ph_oh_q       (wbb_ph_oh_q),
        .wbb_last_q        (wbb_last_q),
        .wbb_tag_q         (wbb_tag_q),
        .avl_read          (avl_read),
        .avl_write         (avl_write),
        .avl_address       (avl_address),
        .avl_burstcount    (avl_burstcount),
        .avl_writedata     (avl_writedata),
        .avl_byteenable    (avl_byteenable),
        .avl_waitrequest   (stim_q[F_CTL+3]),
        .avl_readdatavalid (stim_q[F_CTL+4]),
        .avl_readdata      (stim_q[F_RDAT +: AVL_W]),
        .st_idle_q         (st_idle_q),
        .st_stall_q        (st_stall_q),
        .mem_transport_idle(mem_transport_idle),
        .mem_rd_slot_staged(mem_rd_slot_staged)
    );

    // ---- output capture + fold ---------------------------------------------
    localparam int unsigned PART_W   = 128;
    localparam int unsigned WB_PARTS = WBEAT_W / PART_W;              // 2
    localparam int unsigned WD_PARTS = AVL_W / PART_W;                // 2
    localparam int unsigned CMD_CAP_W = 2 + ADDR_W + BC_W + BE_W;     // 77

    // Stage 1a: zero-logic capture of the combinational outputs.
    logic [CMD_CAP_W-1:0] cap_cmd_q;
    logic [AVL_W-1:0]     cap_wdata_q;
    logic [4:0]           cap_bwd_q;

    // Stage 1b: partial folds over the registered outputs.
    logic [WB_PARTS-1:0] fold_wb_q;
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
            fold_fill_q   <= '0;
            fold_narrow_q <= 1'b0;
            fold_wdata_q  <= '0;
            fold_cmd_q    <= 1'b0;
            fold_q        <= 1'b0;
        end else begin
            cap_cmd_q   <= {avl_read, avl_write, avl_address, avl_burstcount,
                            avl_byteenable};
            cap_wdata_q <= avl_writedata;
            cap_bwd_q   <= {cmd_stall, cmd_dtake, mem_rd_slot_staged,
                            copy_rd_slot_staged, mem_transport_idle};
            for (int unsigned k = 0; k < WB_PARTS; k++) begin
                fold_wb_q[k] <= ^wbb_data_q[k*PART_W +: PART_W];
            end
            for (int unsigned k = 0; k < WD_PARTS; k++) begin
                fold_fill_q[k] <= ^copy_fill_beat_data_q[k*PART_W +: PART_W];
            end
            fold_narrow_q <= ^{cmd_done_q, cmd_retry_q, cmd_reason_q,
                               wb_valid_q, wb_mask_q, wb_tag_q,
                               wbb_valid_q, wbb_srv_q, wbb_ph_oh_q,
                               wbb_last_q, wbb_tag_q,
                               st_idle_q, st_stall_q,
                               copy_resp_valid_q, copy_resp_id_q,
                               copy_resp_addr_q, copy_fill_beat_valid_q,
                               copy_fill_beat_id_q, copy_fill_beat_idx_q,
                               cache_rd_req_valid_q};
            for (int unsigned k = 0; k < WD_PARTS; k++) begin
                fold_wdata_q[k] <= ^cap_wdata_q[k*PART_W +: PART_W];
            end
            fold_cmd_q <= ^cap_cmd_q;
            fold_q     <= (^fold_wb_q) ^ (^fold_fill_q) ^ fold_narrow_q
                          ^ (^fold_wdata_q) ^ fold_cmd_q ^ (^cap_bwd_q);
        end
    end

    assign dout = fold_q;

endmodule
