// avl_axi3_bridge — one channel's Avalon-MM to AXI3 adapter with clock-domain crossing: the
// seam between a mem_port_splitter channel plane (clk) and one HBM pseudo-channel AXI3 port
// (axi_clk).
//
// Spec: §5.6.2 (contract points A-I1..A-I7, the slice map, error observability), §5.6.1 (the
// Avalon face), §6.8 (the splitter above), §6.6 (the reset quiesce).
// Sim mirror: HbmF2Channel (sim/src/timing/hbm_f2.cpp, memory_backend = hbm_f2).
//
// Ports:
//   avl_* in, avl_waitrequest out: Avalon slave, clk domain; avl_waitrequest is COMBINATIONAL
//     backward to the splitter's channel skid (high = command refused, hold it).
//   avl_readdatavalid/avl_readdata, wr_complete, idle, axi_err_q: REGISTERED forward, clk
//     domain; the splitter accepts every beat and pulse unconditionally.
//   slice_base: quasi-static; the CSR plane changes it only while idle with no command
//     presented, so it is read in the clk domain with no synchronizer.
//   axi_*: AXI3 master, axi_clk domain; driven only by async-FIFO heads and constants.
//
// Parameters: SLICE_REMAP = 1 drives {slice_base[avl_address[31]], avl_address[28:0]} and
// assumes the splitter selects the channel on avl_address[30:29] (cl_core CH_SEL_LSB; not
// guarded here); SLICE_REMAP = 0 zero-extends the address (the local harness build).
//
// Invariants:
//   1. A read whose line tag matches an outstanding write (admitted here, BRESP not yet
//      crossed back) is held at avl_waitrequest (A-I1).
//   2. One constant ID per direction, so R returns in AR order and B in AW order (A-I2).
//   3. One line burst is one AXI3 INCR burst of LINE_BEATS beats; byte enables map 1:1 onto
//      WSTRB (A-I3).
//   4. wr_complete pulses once per BRESP, crossed into the clk domain (A-I4).
//   5. RREADY and BREADY are tied high; neither response crossing can overflow (A-I5).
//   6. The axi_clk domain holds only FIFO port faces and AXI handshake wires (A-I6).
//   7. idle is the registered, one-clk-late view of: no read beat owed, no write un-BRESP'd,
//      no write burst mid-capture (A-I7).
//   8. Both domains reset together; a live reset waits for idle, and this module does not
//      defend against a one-sided or mid-flight reset.
//
// Assumed, not guarded: address and burstcount are held across a write burst, no command
// starts mid-burst, read and write are never asserted together, every burstcount is
// LINE_BEATS, at most MAX_READ_IDS reads are outstanding (§5.3.4), and the slave returns
// LINE_BEATS R beats per AR and one B per AW.
module avl_axi3_bridge #(
    // 34 covers the 16 GB HBM space.
    parameter int unsigned AXI_ADDR_W = 34,
    parameter int unsigned AXI_ID_W   = 6,

    // 1 = the §5.6.2 slice map; 0 = zero-extended passthrough.
    parameter int unsigned SLICE_REMAP = 1,

    // RAW-ring depth; this module's own write admission gate (wr_block) holds
    // outstanding writes, and so B-crossing entries, at or below it.
    parameter int unsigned MAX_OUTSTANDING_WR = 16,

    // Response-crossing capacity in lines (A-I5); guarded >= MAX_READ_IDS.
    parameter int unsigned RESP_FIFO_LINES = lsu_pkg::MAX_READ_IDS,

    // Command-crossing depths in entries; a full one backpressures through
    // avl_waitrequest.
    parameter int unsigned AR_FIFO_DEPTH = 4,
    parameter int unsigned AW_FIFO_DEPTH = 4,
    parameter int unsigned W_FIFO_DEPTH  = 8
) (
    input  logic                              clk,        // SM/Avalon domain
    input  logic                              rst_n,
    input  logic                              axi_clk,    // AXI port domain
    input  logic                              axi_rst_n,

    // Avalon-MM slave (§5.6.1): one mem_port_splitter channel plane.
    input  logic                              avl_read,
    input  logic                              avl_write,
    input  logic [lsu_pkg::ADDR_W-1:0]        avl_address,
    input  logic [lsu_pkg::BURSTCOUNT_W-1:0]  avl_burstcount,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]    avl_writedata,
    input  logic [lsu_pkg::AVL_BE_W-1:0]      avl_byteenable,

    // COMBINATIONAL backward: high = command refused, hold it.
    output logic                              avl_waitrequest,

    // REGISTERED forward; the upstream accepts every beat.
    output logic                              avl_readdatavalid,
    output logic [lsu_pkg::AVL_DATA_W-1:0]    avl_readdata,

    // REGISTERED forward: one pulse per BRESP (A-I4); the splitter's ch_wr_complete.
    output logic                              wr_complete,

    // REGISTERED level (A-I7); a flop because hbm_port_mux crosses it.
    output logic                              idle,

    // REGISTERED, clk domain: sticky, an RRESP or BRESP of SLVERR/DECERR seen.
    output logic                              axi_err_q,

    // Quasi-static: changes only while idle with no command presented.
    input  logic [1:0][AXI_ADDR_W-30:0]       slice_base,

    // AXI3 master, axi_clk domain (one constant ID, A-I2).
    output logic                              axi_arvalid,
    input  logic                              axi_arready,
    output logic [AXI_ADDR_W-1:0]             axi_araddr,
    output logic [3:0]                        axi_arlen,
    output logic [2:0]                        axi_arsize,
    output logic [1:0]                        axi_arburst,
    output logic [AXI_ID_W-1:0]               axi_arid,

    input  logic                              axi_rvalid,
    output logic                              axi_rready,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]    axi_rdata,
    input  logic [1:0]                        axi_rresp,
    input  logic                              axi_rlast,
    input  logic [AXI_ID_W-1:0]               axi_rid,

    output logic                              axi_awvalid,
    input  logic                              axi_awready,
    output logic [AXI_ADDR_W-1:0]             axi_awaddr,
    output logic [3:0]                        axi_awlen,
    output logic [2:0]                        axi_awsize,
    output logic [1:0]                        axi_awburst,
    output logic [AXI_ID_W-1:0]               axi_awid,

    output logic                              axi_wvalid,
    input  logic                              axi_wready,
    output logic [lsu_pkg::AVL_DATA_W-1:0]    axi_wdata,
    output logic [lsu_pkg::AVL_BE_W-1:0]      axi_wstrb,
    output logic                              axi_wlast,
    output logic [AXI_ID_W-1:0]               axi_wid,

    input  logic                              axi_bvalid,
    output logic                              axi_bready,
    input  logic [1:0]                        axi_bresp,
    input  logic [AXI_ID_W-1:0]               axi_bid
);

    localparam int unsigned ADDR_W = lsu_pkg::ADDR_W;
    localparam int unsigned DATA_W = lsu_pkg::AVL_DATA_W;
    localparam int unsigned BE_W   = lsu_pkg::AVL_BE_W;
    localparam int unsigned BEATS  = lsu_pkg::LINE_BEATS;
    localparam int unsigned BEAT_W = $clog2(BEATS);

    // Line tag: the address above the §5.3 line offset.
    localparam int unsigned LINE_SHIFT = $clog2(lsu_pkg::LINE_BYTES);
    localparam int unsigned TAG_W      = ADDR_W - LINE_SHIFT;

    // Slice map geometry: 512 MB slices; avl_address[31] selects the half.
    localparam int unsigned SLICE_PASS_W = 29;
    localparam int unsigned BASE_W       = AXI_ADDR_W - SLICE_PASS_W;

    // RAW ring geometry.
    localparam int unsigned OWR_PTR_W = (MAX_OUTSTANDING_WR > 1)
                                        ? $clog2(MAX_OUTSTANDING_WR) : 1;
    localparam int unsigned OWR_CNT_W = $clog2(MAX_OUTSTANDING_WR + 1);

    // fifo_async needs a power-of-two depth >= 4; rounding up only adds room.
    localparam int unsigned B_DEPTH_MIN  = (MAX_OUTSTANDING_WR < 4)
                                           ? 4 : MAX_OUTSTANDING_WR;
    localparam int unsigned B_FIFO_DEPTH = 2 ** $clog2(B_DEPTH_MIN);
    localparam int unsigned RESP_DEPTH   = 2 ** $clog2(RESP_FIFO_LINES * BEATS);

    // Outstanding read beats never exceed RESP_FIFO_LINES * BEATS (A-I5).
    localparam int unsigned RD_BEATS_W = $clog2(RESP_FIFO_LINES * BEATS + 1);

    // W-crossing record: {last, strb, data}.
    localparam int unsigned W_REC_W = 1 + BE_W + DATA_W;

    // Width-pinned constants.
    localparam int unsigned BEATS_M1  = BEATS - 1;
    localparam logic [BEAT_W-1:0]     BEAT_ONE  = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0]     BEAT_LAST = BEATS_M1[BEAT_W-1:0];
    localparam logic [OWR_CNT_W-1:0]  OWR_ONE   = {{(OWR_CNT_W-1){1'b0}}, 1'b1};
    localparam logic [OWR_CNT_W-1:0]  OWR_MAX   = MAX_OUTSTANDING_WR[OWR_CNT_W-1:0];
    localparam logic [OWR_PTR_W-1:0]  OWR_PTR_ONE = {{(OWR_PTR_W-1){1'b0}}, 1'b1};
    localparam int unsigned           OWR_LAST_I  = MAX_OUTSTANDING_WR - 1;
    localparam logic [OWR_PTR_W-1:0]  OWR_PTR_LAST = OWR_LAST_I[OWR_PTR_W-1:0];
    localparam logic [RD_BEATS_W-1:0] RDB_ONE   = {{(RD_BEATS_W-1){1'b0}}, 1'b1};
    localparam int unsigned BEATS_I = BEATS;
    localparam logic [RD_BEATS_W-1:0] RDB_LINE  = BEATS_I[RD_BEATS_W-1:0];

    // AXI constant fields (A-I2 / A-I3).
    localparam int unsigned AXSIZE_I = $clog2(BE_W);
    localparam logic [3:0]  AXLEN_C   = BEATS_M1[3:0];
    localparam logic [2:0]  AXSIZE_C  = AXSIZE_I[2:0];
    localparam logic [1:0]  AXBURST_C = 2'b01;   // INCR

    // Elaboration guards.
    localparam int BAD_RESP_LINES = (RESP_FIFO_LINES < lsu_pkg::MAX_READ_IDS)
                                    ? 1 : 0;
    localparam int BAD_OWR   = (MAX_OUTSTANDING_WR < 1) ? 1 : 0;
    localparam int BAD_REMAP = ((SLICE_REMAP != 0) &&
                                ((ADDR_W != 32) || (BASE_W < 1))) ? 1 : 0;
    localparam int BAD_PASS  = ((SLICE_REMAP == 0) && (AXI_ADDR_W < ADDR_W))
                               ? 1 : 0;
    localparam int BAD_BEATS = (BEATS > 16) ? 1 : 0;   // AXI3 burst cap

    generate
    if (BAD_RESP_LINES != 0) begin : g_resp_guard
        // The response crossing pushes unguarded (A-I5).
        $error("avl_axi3_bridge: RESP_FIFO_LINES must be >= MAX_READ_IDS");
    end
    if (BAD_OWR != 0) begin : g_owr_guard
        $error("avl_axi3_bridge: MAX_OUTSTANDING_WR must be >= 1");
    end
    if (BAD_REMAP != 0) begin : g_remap_guard
        $error("avl_axi3_bridge: SLICE_REMAP needs ADDR_W == 32 and AXI_ADDR_W > 29");
    end
    if (BAD_PASS != 0) begin : g_pass_guard
        $error("avl_axi3_bridge: passthrough needs AXI_ADDR_W >= ADDR_W");
    end
    if (BAD_BEATS != 0) begin : g_beats_guard
        $error("avl_axi3_bridge: LINE_BEATS exceeds the AXI3 16-beat burst cap");
    end
    endgenerate

    // Address extension (clk domain, at command acceptance).
    logic [AXI_ADDR_W-1:0] axi_cmd_addr;
    generate
    if (SLICE_REMAP != 0) begin : g_remap
        assign axi_cmd_addr = {slice_base[avl_address[ADDR_W-1]],
                               avl_address[SLICE_PASS_W-1:0]};
    end else begin : g_passthru
        always_comb begin
            axi_cmd_addr = '0;
            axi_cmd_addr[ADDR_W-1:0] = avl_address;
        end
        logic unused_slice;
        assign unused_slice = ^{slice_base};
    end
    endgenerate

    // RAW ring (A-I1): outstanding write line tags in AW order, popped at BRESP.
    logic [MAX_OUTSTANDING_WR-1:0]            owr_valid_q;
    logic [MAX_OUTSTANDING_WR-1:0][TAG_W-1:0] owr_tag_q;
    logic [OWR_PTR_W-1:0]                     owr_head_q;
    logic [OWR_PTR_W-1:0]                     owr_tail_q;
    logic [OWR_CNT_W-1:0]                     owr_cnt_q;

    logic [TAG_W-1:0] cmd_tag;
    assign cmd_tag = avl_address[ADDR_W-1:LINE_SHIFT];

    logic rd_raw_hold;
    always_comb begin
        rd_raw_hold = 1'b0;
        for (int unsigned i = 0; i < MAX_OUTSTANDING_WR; i++) begin
            if (owr_valid_q[i] && (owr_tag_q[i] == cmd_tag)) begin
                rd_raw_hold = 1'b1;
            end
        end
    end

    // Upstream admission (clk domain).
    logic ar_full_q;
    logic aw_full_q;
    logic w_full_q;

    logic [BEAT_W-1:0] wr_beat_q;

    logic wr_first;
    logic rd_block;
    logic wr_block;
    logic cmd_accept;
    logic rd_accept;
    logic wr_beat_accept;
    logic wr_admit;

    assign wr_first = (wr_beat_q == '0);
    assign rd_block = ar_full_q || rd_raw_hold;
    // Past beat 0 only W-crossing room blocks: the AW and ring slot were taken
    // at admission, and an Avalon burst cannot be abandoned.
    assign wr_block = w_full_q ||
                      (wr_first && (aw_full_q || (owr_cnt_q == OWR_MAX)));

    assign avl_waitrequest = (avl_read && rd_block) || (avl_write && wr_block);
    assign cmd_accept      = (avl_read || avl_write) && !avl_waitrequest;
    assign rd_accept       = cmd_accept && avl_read;
    assign wr_beat_accept  = cmd_accept && avl_write;
    assign wr_admit        = wr_beat_accept && wr_first;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wr_beat_q <= '0;
        end else if (wr_beat_accept) begin
            wr_beat_q <= (wr_beat_q == BEAT_LAST) ? '0 : wr_beat_q + BEAT_ONE;
        end
    end

    // Outstanding accounting (clk domain); b_pop (wr_complete) pops the ring.
    logic resp_pop;
    logic b_pop;

    logic [OWR_CNT_W-1:0] owr_cnt_d;
    always_comb begin
        owr_cnt_d = owr_cnt_q;
        if (wr_admit && !b_pop) begin
            owr_cnt_d = owr_cnt_q + OWR_ONE;
        end else if (b_pop && !wr_admit) begin
            owr_cnt_d = owr_cnt_q - OWR_ONE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            owr_valid_q <= '0;
            owr_head_q  <= '0;
            owr_tail_q  <= '0;
            owr_cnt_q   <= '0;
        end else begin
            if (wr_admit) begin
                owr_valid_q[owr_tail_q] <= 1'b1;
                owr_tail_q <= (owr_tail_q == OWR_PTR_LAST) ? '0
                                                          : owr_tail_q + OWR_PTR_ONE;
            end
            if (b_pop) begin
                owr_valid_q[owr_head_q] <= 1'b0;
                owr_head_q <= (owr_head_q == OWR_PTR_LAST) ? '0
                                                           : owr_head_q + OWR_PTR_ONE;
            end
            owr_cnt_q <= owr_cnt_d;
        end
    end

    // no-reset: a tag is compared only under its reset owr_valid_q bit, and
    // wr_admit writes only a free slot (wr_block refuses at OWR_MAX).
    always_ff @(posedge clk) begin
        if (wr_admit) begin
            owr_tag_q[owr_tail_q] <= cmd_tag;
        end
    end

    logic [RD_BEATS_W-1:0] rd_beats_q;
    logic [RD_BEATS_W-1:0] rd_beats_d;
    always_comb begin
        rd_beats_d = rd_beats_q;
        if (rd_accept) begin
            rd_beats_d = rd_beats_d + RDB_LINE;
        end
        if (resp_pop) begin
            rd_beats_d = rd_beats_d - RDB_ONE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_beats_q <= '0;
        end else begin
            rd_beats_q <= rd_beats_d;
        end
    end

    // The five crossings (fifo_async).

    // AR: clk -> axi_clk; entry = extended address.
    logic                  ar_head_valid_q;
    logic [AXI_ADDR_W-1:0] ar_head_data_q;
    fifo_async #(
        .WIDTH (AXI_ADDR_W),
        .DEPTH (AR_FIFO_DEPTH)
    ) u_ar (
        .wr_clk       (clk),
        .wr_rst_n     (rst_n),
        .push         (rd_accept),
        .push_data    (axi_cmd_addr),
        .full_q       (ar_full_q),
        .rd_clk       (axi_clk),
        .rd_rst_n     (axi_rst_n),
        .head_valid_q (ar_head_valid_q),
        .head_data_q  (ar_head_data_q),
        .pop          (axi_arvalid && axi_arready)
    );

    // AW: clk -> axi_clk; entry = extended address, one per burst at admission.
    logic                  aw_head_valid_q;
    logic [AXI_ADDR_W-1:0] aw_head_data_q;
    fifo_async #(
        .WIDTH (AXI_ADDR_W),
        .DEPTH (AW_FIFO_DEPTH)
    ) u_aw (
        .wr_clk       (clk),
        .wr_rst_n     (rst_n),
        .push         (wr_admit),
        .push_data    (axi_cmd_addr),
        .full_q       (aw_full_q),
        .rd_clk       (axi_clk),
        .rd_rst_n     (axi_rst_n),
        .head_valid_q (aw_head_valid_q),
        .head_data_q  (aw_head_data_q),
        .pop          (axi_awvalid && axi_awready)
    );

    // W: clk -> axi_clk; entry = {last, strb, data}, one per accepted beat.
    logic               w_head_valid_q;
    logic [W_REC_W-1:0] w_head_data_q;
    fifo_async #(
        .WIDTH (W_REC_W),
        .DEPTH (W_FIFO_DEPTH)
    ) u_w (
        .wr_clk       (clk),
        .wr_rst_n     (rst_n),
        .push         (wr_beat_accept),
        .push_data    ({(wr_beat_q == BEAT_LAST), avl_byteenable, avl_writedata}),
        .full_q       (w_full_q),
        .rd_clk       (axi_clk),
        .rd_rst_n     (axi_rst_n),
        .head_valid_q (w_head_valid_q),
        .head_data_q  (w_head_data_q),
        .pop          (axi_wvalid && axi_wready)
    );

    // R: axi_clk -> clk; one entry per beat, pushed unguarded (A-I5), drained
    // unconditionally.
    logic              resp_head_valid_q;
    logic [DATA_W-1:0] resp_head_data_q;
    logic              resp_full_unused;
    fifo_async #(
        .WIDTH (DATA_W),
        .DEPTH (RESP_DEPTH)
    ) u_resp (
        .wr_clk       (axi_clk),
        .wr_rst_n     (axi_rst_n),
        .push         (axi_rvalid),
        .push_data    (axi_rdata),
        .full_q       (resp_full_unused),
        .rd_clk       (clk),
        .rd_rst_n     (rst_n),
        .head_valid_q (resp_head_valid_q),
        .head_data_q  (resp_head_data_q),
        .pop          (resp_pop)
    );

    // B: axi_clk -> clk; one entry per BRESP, pushed unguarded and drained
    // unconditionally as wr_complete. Entries <= owr_cnt_q <= MAX_OUTSTANDING_WR.
    logic b_head_valid_q;
    logic b_head_data_unused;
    logic b_full_unused;
    fifo_async #(
        .WIDTH (1),
        .DEPTH (B_FIFO_DEPTH)
    ) u_b (
        .wr_clk       (axi_clk),
        .wr_rst_n     (axi_rst_n),
        .push         (axi_bvalid),
        .push_data    (1'b0),
        .full_q       (b_full_unused),
        .rd_clk       (clk),
        .rd_rst_n     (rst_n),
        .head_valid_q (b_head_valid_q),
        .head_data_q  (b_head_data_unused),
        .pop          (b_pop)
    );

    // Upstream response and completion faces (clk domain). The splitter accepts
    // every beat, so each head pops the cycle it is valid.
    assign resp_pop          = resp_head_valid_q;
    assign avl_readdatavalid = resp_head_valid_q;
    assign avl_readdata      = resp_head_data_q;

    assign b_pop       = b_head_valid_q;
    assign wr_complete = b_head_valid_q;

    // A-I7: rd_beats_q covers a read from acceptance to its last upstream beat,
    // owr_cnt_q a write from admission to its crossed BRESP, wr_beat_q a burst
    // mid-capture. Registered because hbm_port_mux samples it from axi_clk, where
    // a decode glitch could be caught; idle lags the counters by one clk cycle.
    logic idle_c;
    logic idle_q;
    assign idle_c = (rd_beats_q == '0) && (owr_cnt_q == '0) &&
                    (wr_beat_q == '0);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            idle_q <= 1'b1;
        end else begin
            idle_q <= idle_c;
        end
    end
    assign idle = idle_q;

    // AXI faces (axi_clk domain; FIFO heads and constants only, A-I6).
    assign axi_arvalid = ar_head_valid_q;
    assign axi_araddr  = ar_head_data_q;
    assign axi_arlen   = AXLEN_C;
    assign axi_arsize  = AXSIZE_C;
    assign axi_arburst = AXBURST_C;
    assign axi_arid    = '0;

    assign axi_awvalid = aw_head_valid_q;
    assign axi_awaddr  = aw_head_data_q;
    assign axi_awlen   = AXLEN_C;
    assign axi_awsize  = AXSIZE_C;
    assign axi_awburst = AXBURST_C;
    assign axi_awid    = '0;

    assign axi_wvalid = w_head_valid_q;
    assign axi_wdata  = w_head_data_q[DATA_W-1:0];
    assign axi_wstrb  = w_head_data_q[DATA_W +: BE_W];
    assign axi_wlast  = w_head_data_q[W_REC_W-1];
    assign axi_wid    = '0;

    assign axi_rready = 1'b1;
    assign axi_bready = 1'b1;

    // Sticky response-error flag (axi_clk domain).
    logic err_axi_q;
    always_ff @(posedge axi_clk) begin
        if (!axi_rst_n) begin
            err_axi_q <= 1'b0;
        end else if ((axi_rvalid && axi_rresp[1]) ||
                     (axi_bvalid && axi_bresp[1])) begin
            err_axi_q <= 1'b1;
        end
    end

    // A level that only rises is safe through a plain synchronizer.
    sync_2ff #(
        .WIDTH (1)
    ) u_err_cross (
        .clk   (clk),
        .rst_n (rst_n),
        .d     (err_axi_q),
        .q2_q  (axi_err_q)
    );

    // Unread inputs: burstcount is always LINE_BEATS; RLAST/RID/BID are
    // redundant under one ID with positional beat attribution; bit 1 alone
    // marks an error response.
    logic unused_sink;
    assign unused_sink = ^{avl_burstcount, axi_rlast, axi_rid, axi_bid,
                           axi_rresp[0], axi_bresp[0], b_head_data_unused,
                           resp_full_unused, b_full_unused};

endmodule
