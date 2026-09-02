// avl_axi3_bridge — the per-channel Avalon→AXI3 protocol adapter with clock
// domain crossing (spec §5.6.2): the seam between one downstream channel
// plane of `mem_port_splitter` (§6.8, the SM's clock domain) and one HBM
// pseudo-channel AXI3 slave port (the F2 target's hardened fabric interface,
// `resources/aws_f2_target.md`), in the AXI port's own clock domain.
//
// SIM COUNTERPART: the timing model's `HbmF2Channel` (`sim/src/timing/
// hbm_f2.cpp`, behind `memory_backend = hbm_f2`) mirrors this module's
// contract points — the crossing depths, the RAW ring released at BRESP, the
// slice map, and `fifo_async`'s destination-cycle arithmetic at the SM:AXI
// clock ratio — so the bridge's latency is a shared schedule, not a
// divergence. The module's reference remains the documented contract below,
// exercised by the tb/mem_common AXI3 slave model, which is written from the
// AXI3 ordering rules and never from observed DUT behavior; the composed
// RTL gates compare memory images, and the cycle comparison against the
// Verilated CL core runs the sim's `axi_fixed` fabric twin of that slave.
//
// ---------------------------------------------------------------------
// THE CONTRACT POINTS (spec §5.6.2)
//
//   A-I1 — SAME-ADDRESS READ-AFTER-WRITE HOLD (the load-bearing one).
//        §5.4's store→load guarantee rested on the f2h_sdram port's
//        within-port same-address ordering; AXI3 promises NOTHING between a
//        read and a prior write — an AR may pass an uncompleted AW/W. The
//        bridge therefore refuses (holds `avl_waitrequest` against) a read
//        command whose LINE address matches any outstanding write: admitted
//        at this face, BRESP not yet returned. The bookkeeping is an
//        in-order ring of line tags bounded by MAX_OUTSTANDING_WR — the
//        same shape as the DRAMSim3 backend's §5.6.1 read hold, and popped
//        strictly in order because BRESPs on one ID return in AW order.
//        The hold is ADDRESS-COMPARED, not any-outstanding-write: the
//        §5.3.2 screen upstream releases a same-line read the moment its
//        blocking write leaves the SM's write queue, so write-then-read of
//        one line arrives here back-to-back on every spill reload — the
//        common case, not the corner.
//   A-I2 — ONE CONSTANT ID PER PORT, both directions. All reads carry one
//        ARID and all writes one AWID, so the AXI same-ID rules make R
//        beats return in AR order and writes complete in AW order — which
//        is what the splitter's I1 (per-channel returns already in order)
//        and A-I1's in-order ring rest on. No ID-based reordering exists
//        anywhere above this seam.
//   A-I3 — BURST MAPPING. One §5.6.1 line burst is one AXI3 INCR burst of
//        LINE_BEATS beats at the port's data width (AxLEN = LINE_BEATS-1,
//        AxSIZE = $clog2(AVL_BE_W)); per-beat Avalon byte enables map 1:1
//        onto per-beat WSTRB, so every write stays a masked whole-line
//        burst (§5.3.2). The deployment target runs the HBM controller
//        with ECC OFF so DM masking keeps partial writes free of
//        read-modify-write — a board-level litmus at bring-up, with the
//        same fallback the Avalon attach pre-declared (per-touched-run
//        bursts, bridge-local).
//   A-I4 — `wr_complete` IS BRESP. The pulse the splitter's outstanding-
//        posted-write counter decrements on is a B-channel handshake,
//        crossed back into the SM domain — the "eventual pulse source"
//        §6.8's seam note names. Writes remain posted upstream.
//   A-I5 — GUARANTEED-ACCEPT RESPONSE PATH. RREADY is tied high: the
//        response crossing is sized to MAX_READ_IDS lines, the ceiling on
//        beats every outstanding read can produce (§5.3.4 makes read ids
//        unique while outstanding, and an id is held until its beats reach
//        the SM), so the FIFO can never overflow and no response
//        backpressure exists — the splitter's own sizing argument, carried
//        one seam further down.
//   A-I6 — THE FAST DOMAIN IS FIFO-TO-REGISTER ONLY. The AXI clock targets
//        450 MHz; everything in that domain is an async-FIFO port face and
//        the AXI handshake wires. The RAW ring, the admission gates, the
//        address remap and every counter live in the SM domain, upstream
//        of the crossings.
//   A-I7 — `idle` EXPORT. Nothing outstanding in either direction (read
//        beats owed, writes un-BRESP'd, a write burst mid-capture). Joins
//        the same three per-SM drain consumers the splitter's idle feeds
//        at the soc seam (§6.5 DONE, both §4.9.1 join arms), and it is the
//        quiesce predicate a control-plane reset must observe first: an
//        in-flight AXI read on real HBM cannot be abandoned, so reset
//        waits for the bridge, never the reverse (§6.6).
//
// ---------------------------------------------------------------------
// ADDRESS EXTENSION (spec §6.8's slice map — Track C of the F2 plan)
//
// The SM names 32-bit addresses; the HBM space is AXI_ADDR_W-bit (34 on the
// 16 GB target). With SLICE_REMAP = 1 the bridge extends each command:
//
//     axi_addr = { slice_base[avl_address[31]], avl_address[28:0] }
//
// — the two 512 MB halves this channel carries (the splitter routed
// avl_address[30:29]; avl_address[31] selects the half) each placed at a
// host-programmed PC-slice base. `slice_base` is QUASI-STATIC: it may
// change only while `idle` is high and no command is presented (the CSR
// plane's write gate owes this), so it crosses no domain and needs no
// synchronizer — it is consumed only in the SM domain, at command
// acceptance. With SLICE_REMAP = 0 the address is zero-extended unchanged —
// the local-harness build, where CH_SEL_LSB sits low and bits [30:29] vary
// within one channel.
//
// ---------------------------------------------------------------------
// BY-CONSTRUCTION LEGALITIES (unguarded; inherited from the upstream master
// through the splitter's channel face, checked in the TB):
//   - The upstream master holds address/burstcount constant across a write
//     burst, issues no command mid-burst on this channel, and never
//     asserts read and write together.
//   - Every command's burstcount is LINE_BEATS (the §5.6.1 line burst);
//     `avl_burstcount` is otherwise unread.
//   - At most MAX_READ_IDS reads are outstanding (§5.3.4), so the AR
//     crossing backpressures only transiently and the response crossing
//     never fills (A-I5).
//   - The AXI slave returns exactly LINE_BEATS R beats per AR, in order on
//     the one ID, and one B per AW (the AXI3 contract; the port's RLAST is
//     consumed by the TB monitor, not by logic here).
//
// RESET POSTURE. The two domains reset together at bring-up (the
// fifo_async contract). A LIVE reset must be gated on `idle` by the
// control plane (A-I7): this module does not defend against a one-sided
// or mid-flight reset, exactly as `mem_bus_wrapper` does not.
//
// ERROR OBSERVABILITY. RRESP/BRESP error codes are not part of any
// architectural contract (§5.6.2 treats a completed handshake as the
// completion); a nonzero response latches a sticky flag, synchronized into
// the SM domain as `axi_err_q`, for the CSR plane to expose at bring-up.
module avl_axi3_bridge #(
    // AXI address width. 34 covers the 16 GB HBM space; the passthrough
    // build zero-extends the SM's 32-bit address into it.
    parameter int unsigned AXI_ADDR_W = 34,
    parameter int unsigned AXI_ID_W   = 6,

    // 1 = the §6.8 slice remap (requires AXI_ADDR_W == 29 + BASE_W);
    // 0 = zero-extended passthrough (the local harness build).
    parameter int unsigned SLICE_REMAP = 1,

    // Must equal the upstream splitter's MAX_OUTSTANDING_WR: its admission
    // gate is what bounds the RAW ring and the B crossing here.
    parameter int unsigned MAX_OUTSTANDING_WR = 16,

    // Response-crossing capacity in LINES (A-I5's guaranteed-accept bound).
    parameter int unsigned RESP_FIFO_LINES = lsu_pkg::MAX_READ_IDS,

    // Command-crossing depths (entries). Shallow by design — each may
    // backpressure through avl_waitrequest; only the response side must be
    // guaranteed-accept.
    parameter int unsigned AR_FIFO_DEPTH = 4,
    parameter int unsigned AW_FIFO_DEPTH = 4,
    parameter int unsigned W_FIFO_DEPTH  = 8
) (
    input  logic                              clk,        // SM/Avalon domain
    input  logic                              rst_n,
    input  logic                              axi_clk,    // AXI port domain
    input  logic                              axi_rst_n,

    // =====================================================================
    // Upstream Avalon-MM SLAVE (§5.6.1) — the mirror of one
    // mem_port_splitter downstream channel plane.
    // =====================================================================
    input  logic                              avl_read,
    input  logic                              avl_write,
    input  logic [lsu_pkg::ADDR_W-1:0]        avl_address,
    input  logic [lsu_pkg::BURSTCOUNT_W-1:0]  avl_burstcount,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]    avl_writedata,
    input  logic [lsu_pkg::AVL_BE_W-1:0]      avl_byteenable,

    // Backward control out (COMBINATIONAL: producer = this module, consumer
    // = the splitter's channel skid; asserted = refused, hold the command).
    output logic                              avl_waitrequest,

    // Response out (REGISTERED forward, guaranteed-accept upstream).
    output logic                              avl_readdatavalid,
    output logic [lsu_pkg::AVL_DATA_W-1:0]    avl_readdata,

    // Write-completion sideband out (REGISTERED forward): one pulse per
    // BRESP'd write burst — the splitter's ch_wr_complete input (A-I4).
    output logic                              wr_complete,

    // Drain observable out (REGISTERED level, A-I7 — a flop, because one
    // consumer crosses it into the AXI domain; see the export site).
    output logic                              idle,

    // Sticky AXI error observable out (REGISTERED forward, SM domain).
    output logic                              axi_err_q,

    // Quasi-static slice map in (SM domain; legal to change only while
    // idle with no command presented — see ADDRESS EXTENSION).
    input  logic [1:0][AXI_ADDR_W-30:0]       slice_base,

    // =====================================================================
    // Downstream AXI3 MASTER (axi_clk domain; one constant ID, A-I2)
    // =====================================================================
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

    // Line tag: the address above the line offset (§5.3's 128-byte line).
    localparam int unsigned LINE_SHIFT = $clog2(lsu_pkg::LINE_BYTES);
    localparam int unsigned TAG_W      = ADDR_W - LINE_SHIFT;

    // The slice map's fixed geometry: 512 MB slices, avl_address[28:0]
    // passed through, avl_address[31] selecting the half (see header).
    localparam int unsigned SLICE_PASS_W = 29;
    localparam int unsigned BASE_W       = AXI_ADDR_W - SLICE_PASS_W;

    // RAW ring geometry.
    localparam int unsigned OWR_PTR_W = (MAX_OUTSTANDING_WR > 1)
                                        ? $clog2(MAX_OUTSTANDING_WR) : 1;
    localparam int unsigned OWR_CNT_W = $clog2(MAX_OUTSTANDING_WR + 1);

    // Crossing depths derived from the architectural bounds (fifo_async
    // requires powers of two >= 4; both roundings only add slack).
    localparam int unsigned B_DEPTH_MIN  = (MAX_OUTSTANDING_WR < 4)
                                           ? 4 : MAX_OUTSTANDING_WR;
    localparam int unsigned B_FIFO_DEPTH = 2 ** $clog2(B_DEPTH_MIN);
    localparam int unsigned RESP_DEPTH   = 2 ** $clog2(RESP_FIFO_LINES * BEATS);

    // Outstanding read beats: bounded by the response-crossing capacity's
    // own bound (A-I5), so the counter width is derived from it.
    localparam int unsigned RD_BEATS_W = $clog2(RESP_FIFO_LINES * BEATS + 1);

    // W-crossing record: {last, strb, data}.
    localparam int unsigned W_REC_W = 1 + BE_W + DATA_W;

    // Width-pinned constants (apostrophe casts stay in constant contexts).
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

    // ---------------------------------------------------------------------
    // Elaboration guards (the soc_top $error idiom)
    // ---------------------------------------------------------------------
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
        // A-I5: the response crossing pushes unguarded; an under-sized FIFO
        // silently overflows into misattributed fills.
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

    // ---------------------------------------------------------------------
    // Address extension (SM domain, at command acceptance)
    // ---------------------------------------------------------------------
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
        // The slice map is meaningless in a passthrough build.
        logic unused_slice;
        assign unused_slice = ^{slice_base};
    end
    endgenerate

    // ---------------------------------------------------------------------
    // The RAW ring (A-I1): outstanding write line tags, in AW order
    // ---------------------------------------------------------------------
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

    // ---------------------------------------------------------------------
    // Upstream admission (SM domain)
    // ---------------------------------------------------------------------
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
    // A burst already streaming is blocked only by W-crossing room: its AW
    // and its RAW-ring slot were taken at admission, and an Avalon burst
    // cannot be abandoned.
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

    // ---------------------------------------------------------------------
    // Outstanding accounting (SM domain): the RAW ring and the read-beat
    // counter. wr_complete (below) pops the ring; both compose same-cycle
    // increment and decrement in the staged value (the counter idiom).
    // ---------------------------------------------------------------------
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

    // no-reset: a ring tag is only compared under its owr_valid_q bit
    // (reset above); wr_admit can only fire into a free slot — the
    // owr_cnt_q gate refuses a burst at MAX_OUTSTANDING_WR.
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

    // ---------------------------------------------------------------------
    // The five crossings (fifo_async; A-I6 keeps the fast faces bare)
    // ---------------------------------------------------------------------

    // AR: SM -> AXI. Entry = extended address.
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

    // AW: SM -> AXI. Entry = extended address (one per burst, at admission).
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

    // W: SM -> AXI. Entry = {last, strb, data}, one per accepted beat.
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

    // R: AXI -> SM. Entry = one data beat; pushed unguarded (A-I5's bound),
    // drained unconditionally upstream.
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

    // B: AXI -> SM. Event-only (one entry per BRESP); pushed unguarded —
    // bounded by MAX_OUTSTANDING_WR outstanding AWs by the splitter's own
    // admission gate — and drained unconditionally as wr_complete.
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

    // ---------------------------------------------------------------------
    // Upstream response + completion faces (SM domain)
    // ---------------------------------------------------------------------
    // One beat per cycle, straight off the crossing's registered head — the
    // splitter's beat FIFOs accept unconditionally (its own guaranteed-
    // accept sizing), so the pop is the head's own valid.
    assign resp_pop          = resp_head_valid_q;
    assign avl_readdatavalid = resp_head_valid_q;
    assign avl_readdata      = resp_head_data_q;

    assign b_pop       = b_head_valid_q;
    assign wr_complete = b_head_valid_q;

    // A-I7. rd_beats_q covers a read from acceptance to its last upstream
    // beat; owr_cnt_q covers a write from admission to its BRESP (the AW/W
    // crossings and the B event drain strictly inside that window);
    // wr_beat_q covers a burst mid-capture.
    //
    // EXPORTED THROUGH A FLOP, deliberately. The level has two consumer
    // classes: soc_csr's same-domain quiesce fold, and — on the one port the
    // host data window shares — hbm_port_mux's sync_2ff crossing into the AXI
    // domain. A multi-term combinational decode can glitch between edges, and
    // an ASYNCHRONOUS sampling edge can land on the glitch (a hazard no
    // zero-delay simulation exhibits), so the exported level is a single
    // registered bit. The one-cycle report lag is conservative in the safe
    // direction at every consumer: idle is reported late, never early.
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

    // ---------------------------------------------------------------------
    // AXI faces (axi_clk domain — FIFO heads and constants only, A-I6)
    // ---------------------------------------------------------------------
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

    // Sticky response-error flag (fast domain), synchronized out (header).
    logic err_axi_q;
    always_ff @(posedge axi_clk) begin
        if (!axi_rst_n) begin
            err_axi_q <= 1'b0;
        end else if ((axi_rvalid && axi_rresp[1]) ||
                     (axi_bvalid && axi_bresp[1])) begin
            err_axi_q <= 1'b1;
        end
    end

    // A sticky level is quasi-static by construction (it only ever rises),
    // so a plain synchronizer carries it.
    sync_2ff #(
        .WIDTH (1)
    ) u_err_cross (
        .clk   (clk),
        .rst_n (rst_n),
        .d     (err_axi_q),
        .q2_q  (axi_err_q)
    );

    // ---------------------------------------------------------------------
    // Unread inputs, sunk by name (the splitter's unused_* idiom):
    // burstcount is LINE_BEATS by construction; RLAST/RID/BID are the TB
    // monitor's to check (A-I2 leaves one ID, and beat attribution upstream
    // is positional); RRESP[0]/BRESP[0] carry no information at this seam.
    // ---------------------------------------------------------------------
    logic unused_sink;
    assign unused_sink = ^{avl_burstcount, axi_rlast, axi_rid, axi_bid,
                           axi_rresp[0], axi_bresp[0], b_head_data_unused,
                           resp_full_unused, b_full_unused};

endmodule
