// host_data_bridge — the HBM data window (spec §6.7 as revised for the F2
// target, §6.8's shared address space): the path by which the host stages
// bytes into HBM before a launch and reads results back after one. Upstream
// face is an AXI4 512-bit write/read slave on the `load_router`'s data-window
// port, in the SM/shell clock domain; downstream face is an AXI3 256-bit
// master in the HBM port's clock domain, sharing one pseudo-channel port with
// SM 0 channel 0's `avl_axi3_bridge` through `hbm_port_mux`.
//
// NO SIM COUNTERPART (the §6 host-plane posture): the runner stages external
// memory by direct call. Reference = this contract, exercised by the cl_core
// TB and the CL-core harness's window methods against the `tb/mem_common`
// AXI3 slave model.
//
// ---------------------------------------------------------------------
// THE ADDRESS MAP
//
// The window carries RAW 34-bit physical HBM addresses — deliberately NOT put
// through §5.6.2's per-(SM, channel, half) slice map. The host programmed that
// map, so the host translates through it; a second translator here would be a
// second thing to keep in step. A command is legal only if its whole burst
// lies inside the 16 GB window: the address bits above the 34-bit map must
// equal the window tag, and the last byte of the burst must not carry out of
// bit 33.
//
// LEGALITY AT AW/AR (the `load_bridge` `aw_bad` idiom, one seam over). A
// command is refused when any of these fails:
//   - `host_allow` is low. The host owns HBM only while the machine is not
//     running (§6.7's "exclusive access before launch" rule at soc scope);
//     `soc_csr` derives the level from the same state decode STATUS.BUSY uses.
//   - AxSIZE is not 6 (64-byte dma beats — the window's only beat width).
//   - the burst is neither INCR nor a single-beat FIXED.
//   - the address is not 64-byte aligned.
//   - the burst leaves the window (above).
// AXI forbids refusing a burst mid-protocol, so an illegal command is
// CONSUMED AND DISCARDED: its W beats are taken and dropped, its B is SLVERR;
// an illegal read is answered with the right number of zero beats and SLVERR.
// Nothing reaches HBM.
//
// ---------------------------------------------------------------------
// THE BURST CHOPPER (fast domain)
//
// AXI3 caps AxLEN at 16 beats, so one dma command becomes a SEQUENCE of AXI3
// sub-bursts, each ending at the next 512-byte-aligned address. One rule buys
// three properties: 16 × 32-byte beats is exactly the AXI3 cap, 512 divides
// 4096 so the AXI 4 KB boundary rule is respected a fortiori, and — because
// every legal command starts 64-byte aligned — every sub-burst is an EVEN
// number of 256-bit beats, so the 512-bit reassembly on the slow side never
// straddles a sub-burst.
//
// ONE SUB-BURST OUTSTANDING AT A TIME: the next AW/AR waits for the previous
// sub-burst's BRESP or final R beat. This is simplicity over bandwidth, and
// the window's job is staging, not streaming. Note the fabric-side ceiling is
// not the limiter: the slow-side splitter takes a 512-bit beat every third
// cycle (take, push-low, push-high — `s_wready` waits for the previous beat
// to fully split), ~5.3 GB/s at 250 MHz, while the host side of dma_pcis on
// the deployment shell is a mapped BAR window (write-combined stores in, slow
// mapped reads out — no DMA engine; resources/aws_f2_target.md), an order
// below that. A skid on the splitter is the named lever if staging bandwidth
// ever matters; today every consumer is host-paced and burst-length-bound.
//
// The port carries a CONSTANT AXI ID distinct from the `avl_axi3_bridge`'s
// (which drives all-zero), so the shared port sees exactly one ID at a time
// and the AXI same-ID ordering rules still give in-order returns to whoever
// owns it. `hbm_port_mux` never hands the port over mid-transaction, so the
// two IDs are never in flight together.
//
// ---------------------------------------------------------------------
// THE CROSSINGS (`rtl/common/fifo_async`, the §5.6.2 pattern)
//
//   cmd  slow → fast   {is_read, hbm_addr, axi_beat_count}, one per command
//   W    slow → fast   {last, wstrb, wdata} — the bridge's 289-bit beat shape,
//                      one 512-bit dma beat split into two 256-bit AXI beats,
//                      LOW HALF FIRST
//   R    fast → slow   {rresp, rdata}, one per AXI beat
//   B    fast → slow   the write summary: one entry per command, carrying the
//                      worst BRESP across all its sub-bursts
//
// RREADY IS REAL BACKPRESSURE here, unlike §5.6.2's A-I5. The bridge's
// response crossing can be guaranteed-accept because the splitter above it
// drains unconditionally; this window's consumer is the HOST's R channel,
// which may stall for as long as it likes, so the fast side holds RREADY
// against the crossing's full flag instead of assuming room. The crossing is
// still sized well above one sub-burst (32 beats against 16) so the stall is
// the host's, not the design's.
//
// `idle` (both domains drained, no command in flight) is a SLOW-domain view
// and needs no crossing back: for a write the slow side stays busy until the
// B summary — pushed after the final BRESP — arrives, and for a read until
// the last beat has left the R crossing, so the fast side is provably done
// before the slow side reports idle. It is the mux's handover predicate and
// the §6.6 reset quiesce term: an in-flight host AXI operation on real HBM
// cannot be abandoned any more than an SM's can.
module host_data_bridge #(
    parameter int unsigned DATA_W     = 512,  // the dma_pcis data width
    parameter int unsigned ID_W       = 6,
    parameter int unsigned ADDR_W     = 64,   // the shell's dma_pcis address
    parameter int unsigned WIN_BIT    = 36,   // the data window's select bit
    parameter int unsigned HBM_ADDR_W = 34,   // the 16 GB physical map
    parameter int unsigned AXI_ID_W   = 6,
    // The constant ID this master drives. Distinct from avl_axi3_bridge's 0
    // so a port trace names its owner.
    parameter int unsigned AXI_ID     = 1,

    parameter int unsigned CMD_FIFO_DEPTH = 4,
    parameter int unsigned W_FIFO_DEPTH   = 16,
    parameter int unsigned R_FIFO_DEPTH   = 32,
    parameter int unsigned B_FIFO_DEPTH   = 4
) (
    input  logic                            clk,        // SM/shell domain
    input  logic                            rst_n,
    input  logic                            axi_clk,    // HBM port domain
    input  logic                            axi_rst_n,

    // =====================================================================
    // AXI4 slave: the data window's face on the dma_pcis decode
    // =====================================================================
    input  logic                            s_awvalid,
    output logic                            s_awready,
    input  logic [ADDR_W-1:0]               s_awaddr,
    input  logic [7:0]                      s_awlen,
    input  logic [2:0]                      s_awsize,
    input  logic [1:0]                      s_awburst,
    input  logic [ID_W-1:0]                 s_awid,

    input  logic                            s_wvalid,
    output logic                            s_wready,
    input  logic [DATA_W-1:0]               s_wdata,
    input  logic [DATA_W/8-1:0]             s_wstrb,
    input  logic                            s_wlast,

    output logic                            s_bvalid,
    input  logic                            s_bready,
    output logic [1:0]                      s_bresp,
    output logic [ID_W-1:0]                 s_bid,

    input  logic                            s_arvalid,
    output logic                            s_arready,
    input  logic [ADDR_W-1:0]               s_araddr,
    input  logic [7:0]                      s_arlen,
    input  logic [2:0]                      s_arsize,
    input  logic [1:0]                      s_arburst,
    input  logic [ID_W-1:0]                 s_arid,

    output logic                            s_rvalid,
    input  logic                            s_rready,
    output logic [DATA_W-1:0]               s_rdata,
    output logic [1:0]                      s_rresp,
    output logic                            s_rlast,
    output logic [ID_W-1:0]                 s_rid,

    // Grant level in (COMBINATIONAL: producer = soc_csr's host_allow — the
    // machine not running, in the §6.7 sense).
    input  logic                            host_allow,

    // Drain observable out (REGISTERED level): no command in flight in
    // EITHER direction, discard paths included — soc_csr's quiesce term.
    output logic                            idle,

    // Port-work observable out (REGISTERED level): an ADMITTED command is in
    // flight — i.e. the fast side has, or will have, AXI work. This is the
    // level `hbm_port_mux` keys its grant on, and it is deliberately NOT
    // `idle`: a refused command (SLVERR discard) drops `idle` for the length
    // of the discard while presenting NOTHING at the AXI face, and a grant
    // keyed on `idle` would hand the shared port to a master with nothing to
    // send — stalling SM 0 channel 0 for up to a whole discarded burst.
    // Both exported levels are flops, not decodes: the mux crosses them
    // through sync_2ff, and an asynchronous sampling edge can land on a
    // combinational decode's glitch.
    output logic                            port_idle,

    // =====================================================================
    // AXI3 master: the shared HBM pseudo-channel port (axi_clk domain)
    // =====================================================================
    output logic                            axi_arvalid,
    input  logic                            axi_arready,
    output logic [HBM_ADDR_W-1:0]           axi_araddr,
    output logic [3:0]                      axi_arlen,
    output logic [2:0]                      axi_arsize,
    output logic [1:0]                      axi_arburst,
    output logic [AXI_ID_W-1:0]             axi_arid,

    input  logic                            axi_rvalid,
    output logic                            axi_rready,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]  axi_rdata,
    input  logic [1:0]                      axi_rresp,
    input  logic                            axi_rlast,
    input  logic [AXI_ID_W-1:0]             axi_rid,

    output logic                            axi_awvalid,
    input  logic                            axi_awready,
    output logic [HBM_ADDR_W-1:0]           axi_awaddr,
    output logic [3:0]                      axi_awlen,
    output logic [2:0]                      axi_awsize,
    output logic [1:0]                      axi_awburst,
    output logic [AXI_ID_W-1:0]             axi_awid,

    output logic                            axi_wvalid,
    input  logic                            axi_wready,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  axi_wdata,
    output logic [lsu_pkg::AVL_BE_W-1:0]    axi_wstrb,
    output logic                            axi_wlast,
    output logic [AXI_ID_W-1:0]             axi_wid,

    input  logic                            axi_bvalid,
    output logic                            axi_bready,
    input  logic [1:0]                      axi_bresp,
    input  logic [AXI_ID_W-1:0]             axi_bid
);

    localparam int unsigned AXI_DATA_W = lsu_pkg::AVL_DATA_W;
    localparam int unsigned AXI_BE_W   = lsu_pkg::AVL_BE_W;

    // Geometry of the 512↔256 split.
    localparam int unsigned SPLIT      = DATA_W / AXI_DATA_W;
    localparam int unsigned HALF_W     = (SPLIT > 1) ? $clog2(SPLIT) : 1;
    localparam int unsigned DATA_SH_W  = $clog2(AXI_DATA_W);
    localparam int unsigned BE_SH_W    = $clog2(AXI_BE_W);

    localparam int unsigned BEAT_BYTES     = DATA_W / 8;
    localparam int unsigned BEAT_SHIFT     = $clog2(BEAT_BYTES);
    localparam int unsigned AXI_BEAT_BYTES = AXI_DATA_W / 8;
    localparam int unsigned AXI_BEAT_SHIFT = $clog2(AXI_BEAT_BYTES);

    // The AXI3 burst cap, and the byte span one capped sub-burst covers.
    localparam int unsigned SUB_MAX   = 16;
    localparam int unsigned SUB_W     = $clog2(SUB_MAX + 1);
    localparam int unsigned SUB_SHIFT = AXI_BEAT_SHIFT + 4;   // 512 bytes

    // Command bookkeeping widths: an AXI4 burst is at most 256 dma beats.
    localparam int unsigned LEN_W  = 8;
    localparam int unsigned DMA_W  = LEN_W + 1;            // 1..256
    localparam int unsigned CNT_W  = DMA_W + HALF_W;       // AXI beats
    localparam int unsigned SPAN_W = HBM_ADDR_W + 1;

    // Crossing record shapes.
    localparam int unsigned CMD_W  = 1 + HBM_ADDR_W + CNT_W;
    // {strb, data} only: the sibling bridge's W record carries a last flag,
    // but here WLAST is per SUB-BURST and comes from the chopper's own
    // counter, so a carried flag would be dead at birth.
    localparam int unsigned W_REC_W = AXI_BE_W + AXI_DATA_W;
    localparam int unsigned R_REC_W = 2 + AXI_DATA_W;

    // The window tag: the address bits above the 34-bit map that name this
    // window and nothing else.
    localparam int unsigned TAG_W     = ADDR_W - HBM_ADDR_W;
    localparam int unsigned WIN_TAG_I = 1 << (WIN_BIT - HBM_ADDR_W);
    localparam logic [TAG_W-1:0] WIN_TAG = WIN_TAG_I[TAG_W-1:0];

    localparam logic [2:0] AXSIZE_C   = BEAT_SHIFT[2:0];
    localparam logic [2:0] AXI_SIZE_C = AXI_BEAT_SHIFT[2:0];
    localparam logic [1:0] BURST_FIXED = 2'b00;
    localparam logic [1:0] BURST_INCR  = 2'b01;
    localparam logic [1:0] RESP_OKAY   = 2'b00;
    localparam logic [1:0] RESP_SLVERR = 2'b10;

    localparam logic [AXI_ID_W-1:0] AXI_ID_C = AXI_ID[AXI_ID_W-1:0];
    localparam logic [SUB_W-1:0]    SUB_MAX_C = SUB_MAX[SUB_W-1:0];
    localparam logic [SUB_W-1:0]    SUB_ONE   = {{(SUB_W-1){1'b0}}, 1'b1};
    localparam logic [DMA_W-1:0]    DMA_ONE   = {{(DMA_W-1){1'b0}}, 1'b1};
    localparam logic [SPAN_W-1:0]   SPAN_ONE  = {{(SPAN_W-1){1'b0}}, 1'b1};

    // ---------------------------------------------------------------------
    // Elaboration guards
    // ---------------------------------------------------------------------
    localparam int BAD_SPLIT = (SPLIT != 2) ? 1 : 0;
    localparam int BAD_TAG   = ((TAG_W < 1) || (TAG_W > 32) ||
                                (WIN_BIT <= HBM_ADDR_W) ||
                                (WIN_BIT >= ADDR_W)) ? 1 : 0;
    localparam int BAD_ID    = (AXI_ID >= (1 << AXI_ID_W)) ? 1 : 0;

    generate
    if (BAD_SPLIT != 0) begin : g_split_guard
        // The read pairing below assembles exactly two AXI beats per dma
        // beat; a different ratio needs a shift-in accumulator, not a
        // parameter change.
        $error("host_data_bridge: DATA_W must be exactly 2 x the AXI width");
    end
    if (BAD_TAG != 0) begin : g_tag_guard
        $error("host_data_bridge: WIN_BIT must sit above HBM_ADDR_W, inside ADDR_W");
    end
    if (BAD_ID != 0) begin : g_id_guard
        $error("host_data_bridge: AXI_ID does not fit AXI_ID_W");
    end
    endgenerate

    // =====================================================================
    // Slow domain: command legality
    // =====================================================================
    logic [DMA_W-1:0]  aw_dma_beats;
    logic [SPAN_W-1:0] aw_span;
    logic [SPAN_W-1:0] aw_last_byte;
    assign aw_dma_beats = {1'b0, s_awlen} + DMA_ONE;
    always_comb begin
        aw_span = '0;
        aw_span[BEAT_SHIFT +: DMA_W] = aw_dma_beats;
    end
    assign aw_last_byte = {1'b0, s_awaddr[HBM_ADDR_W-1:0]} + aw_span - SPAN_ONE;

    logic aw_bad;
    assign aw_bad = !host_allow ||
                    (s_awsize != AXSIZE_C) ||
                    !((s_awburst == BURST_INCR) ||
                      ((s_awburst == BURST_FIXED) && (s_awlen == 8'd0))) ||
                    (s_awaddr[BEAT_SHIFT-1:0] != '0) ||
                    (s_awaddr[ADDR_W-1:HBM_ADDR_W] != WIN_TAG) ||
                    aw_last_byte[SPAN_W-1];

    logic [DMA_W-1:0]  ar_dma_beats;
    logic [SPAN_W-1:0] ar_span;
    logic [SPAN_W-1:0] ar_last_byte;
    assign ar_dma_beats = {1'b0, s_arlen} + DMA_ONE;
    always_comb begin
        ar_span = '0;
        ar_span[BEAT_SHIFT +: DMA_W] = ar_dma_beats;
    end
    assign ar_last_byte = {1'b0, s_araddr[HBM_ADDR_W-1:0]} + ar_span - SPAN_ONE;

    logic ar_bad;
    assign ar_bad = !host_allow ||
                    (s_arsize != AXSIZE_C) ||
                    !((s_arburst == BURST_INCR) ||
                      ((s_arburst == BURST_FIXED) && (s_arlen == 8'd0))) ||
                    (s_araddr[BEAT_SHIFT-1:0] != '0) ||
                    (s_araddr[ADDR_W-1:HBM_ADDR_W] != WIN_TAG) ||
                    ar_last_byte[SPAN_W-1];

    // =====================================================================
    // Slow domain: the write path
    // =====================================================================
    typedef enum logic [1:0] {
        HW_IDLE,    // waiting for AW
        HW_BEATS,   // taking W beats (splitting, or discarding)
        HW_WAIT,    // beats away, waiting for the fast side's summary
        HW_RESP     // B presented
    } hd_wstate_e;

    hd_wstate_e        wstate_q;
    // no-reset (wid_q): written at every AW take, and its one consumer
    // (`s_bid`) is architecturally read only while `s_bvalid` — which
    // requires HW_RESP, reachable only through that take.
    logic [ID_W-1:0]   wid_q;
    logic              wdrop_q;
    logic              wlast_seen_q;
    logic              beat_have_q;
    // no-reset (beat_data_q/beat_strb_q): pure payload, written at every W
    // take and consumed only while `beat_have_q` — which resets, and is set
    // only by the take that filled them.
    logic [DATA_W-1:0] beat_data_q;
    logic [DATA_W/8-1:0] beat_strb_q;
    logic [HALF_W-1:0] half_q;
    logic [1:0]        wresp_q;

    logic cmd_full_q;
    logic w_full_q;

    logic aw_take;
    logic w_take;
    logic w_push;
    logic half_last;

    assign half_last = (half_q == {HALF_W{1'b1}});
    assign s_awready = (wstate_q == HW_IDLE) && !cmd_full_q;
    assign aw_take   = s_awvalid && s_awready;
    // A discarded burst takes beats as fast as they come; a live one takes a
    // beat only once the previous one is fully split into the crossing.
    assign s_wready  = (wstate_q == HW_BEATS) && (wdrop_q || !beat_have_q);
    assign w_take    = s_wvalid && s_wready;
    assign w_push    = (wstate_q == HW_BEATS) && beat_have_q && !wdrop_q &&
                       !w_full_q;

    // The half leaving the splitter this cycle (a variable shift, not a
    // per-half compare network — the load_bridge idiom).
    logic [DATA_W-1:0]   beat_data_shifted;
    logic [DATA_W/8-1:0] beat_strb_shifted;
    assign beat_data_shifted = beat_data_q >> {half_q, {DATA_SH_W{1'b0}}};
    assign beat_strb_shifted = beat_strb_q >> {half_q, {BE_SH_W{1'b0}}};

    logic b_head_valid_q;
    logic [1:0] b_head_data_q;
    logic b_pop;
    assign b_pop = (wstate_q == HW_WAIT) && b_head_valid_q;

    assign s_bvalid = (wstate_q == HW_RESP);
    assign s_bresp  = wdrop_q ? RESP_SLVERR : wresp_q;
    assign s_bid    = wid_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wstate_q     <= HW_IDLE;
            wdrop_q      <= 1'b0;
            wlast_seen_q <= 1'b0;
            beat_have_q  <= 1'b0;
            half_q       <= '0;
            wresp_q      <= RESP_OKAY;
        end else begin
            case (wstate_q)
                HW_IDLE: begin
                    if (aw_take) begin
                        wstate_q     <= HW_BEATS;
                        wid_q        <= s_awid;
                        wdrop_q      <= aw_bad;
                        wlast_seen_q <= 1'b0;
                        beat_have_q  <= 1'b0;
                        half_q       <= '0;
                        wresp_q      <= RESP_OKAY;
                    end
                end
                HW_BEATS: begin
                    if (w_take) begin
                        if (wdrop_q) begin
                            if (s_wlast) wstate_q <= HW_RESP;
                        end else begin
                            beat_have_q  <= 1'b1;
                            beat_data_q  <= s_wdata;
                            beat_strb_q  <= s_wstrb;
                            wlast_seen_q <= s_wlast;
                            half_q       <= '0;
                        end
                    end
                    if (w_push) begin
                        if (half_last) begin
                            beat_have_q <= 1'b0;
                            if (wlast_seen_q) wstate_q <= HW_WAIT;
                        end else begin
                            half_q <= half_q + {{(HALF_W-1){1'b0}}, 1'b1};
                        end
                    end
                end
                HW_WAIT: begin
                    if (b_head_valid_q) begin
                        wresp_q  <= b_head_data_q;
                        wstate_q <= HW_RESP;
                    end
                end
                HW_RESP: begin
                    if (s_bready) begin
                        wstate_q <= HW_IDLE;
                        wdrop_q  <= 1'b0;
                    end
                end
                default: wstate_q <= HW_IDLE;
            endcase
        end
    end

    // =====================================================================
    // Slow domain: the read path
    // =====================================================================
    typedef enum logic [1:0] {
        HR_IDLE,    // waiting for AR
        HR_BEATS,   // pairing AXI beats back into dma beats
        HR_ERR      // answering a refused read with zeros + SLVERR
    } hd_rstate_e;

    hd_rstate_e            rstate_q;
    // no-reset (rid_q): written at every AR take; its one consumer (`s_rid`)
    // is architecturally read only while `s_rvalid`, which requires HR_BEATS
    // or HR_ERR — both reachable only through that take.
    logic [ID_W-1:0]       rid_q;
    logic [LEN_W-1:0]      rleft_q;      // dma beats after the current one
    logic                  rlo_have_q;
    // no-reset (rlo_data_q/rlo_resp_q): pure payload, written at every
    // low-half capture and consumed only while `rlo_have_q` — which resets,
    // and is set only by the capture that filled them.
    logic [AXI_DATA_W-1:0] rlo_data_q;
    logic [1:0]            rlo_resp_q;

    logic                  r_head_valid_q;
    logic [R_REC_W-1:0]    r_head_data_q;
    logic [AXI_DATA_W-1:0] r_head_word;
    logic [1:0]            r_head_resp;
    assign r_head_word = r_head_data_q[AXI_DATA_W-1:0];
    assign r_head_resp = r_head_data_q[R_REC_W-1:AXI_DATA_W];

    logic ar_take;
    // A read is admitted only when no write command is being admitted this
    // cycle (the crossing has one push port) AND no write is in flight — the
    // second term makes the module enforce its own one-outstanding rule
    // rather than inherit it from `load_router`, since a standalone bench or
    // fit can drive this face directly. (The converse — an AW while a read
    // is in flight — remains the router's to prevent: `rstate_q` is declared
    // after the write section, and the crossing serializes the overlap
    // harmlessly in any case.)
    assign s_arready = (rstate_q == HR_IDLE) && (wstate_q == HW_IDLE) &&
                       !cmd_full_q && !aw_take;
    assign ar_take   = s_arvalid && s_arready;

    logic r_lo_cap;
    logic r_beat_take;
    logic resp_pop;
    assign r_lo_cap    = (rstate_q == HR_BEATS) && !rlo_have_q && r_head_valid_q;
    assign r_beat_take = s_rvalid && s_rready;
    assign resp_pop    = r_lo_cap ||
                         ((rstate_q == HR_BEATS) && r_beat_take);

    assign s_rvalid = ((rstate_q == HR_BEATS) && rlo_have_q && r_head_valid_q) ||
                      (rstate_q == HR_ERR);
    assign s_rdata  = (rstate_q == HR_BEATS) ? {r_head_word, rlo_data_q} : '0;
    assign s_rresp  = (rstate_q == HR_ERR) ? RESP_SLVERR
                                           : ((rlo_resp_q > r_head_resp)
                                              ? rlo_resp_q : r_head_resp);
    assign s_rlast  = (rleft_q == '0);
    assign s_rid    = rid_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rstate_q   <= HR_IDLE;
            rleft_q    <= '0;
            rlo_have_q <= 1'b0;
        end else begin
            case (rstate_q)
                HR_IDLE: begin
                    if (ar_take) begin
                        rstate_q   <= ar_bad ? HR_ERR : HR_BEATS;
                        rid_q      <= s_arid;
                        rleft_q    <= s_arlen;
                        rlo_have_q <= 1'b0;
                    end
                end
                HR_BEATS: begin
                    if (r_lo_cap) begin
                        rlo_have_q <= 1'b1;
                        rlo_data_q <= r_head_word;
                        rlo_resp_q <= r_head_resp;
                    end
                    if (r_beat_take) begin
                        rlo_have_q <= 1'b0;
                        if (rleft_q == '0) begin
                            rstate_q <= HR_IDLE;
                        end else begin
                            rleft_q <= rleft_q - {{(LEN_W-1){1'b0}}, 1'b1};
                        end
                    end
                end
                HR_ERR: begin
                    if (r_beat_take) begin
                        if (rleft_q == '0) begin
                            rstate_q <= HR_IDLE;
                        end else begin
                            rleft_q <= rleft_q - {{(LEN_W-1){1'b0}}, 1'b1};
                        end
                    end
                end
                default: rstate_q <= HR_IDLE;
            endcase
        end
    end

    // The two exported observables (their port comments state the split and
    // why both are flops). Both slow-domain FSMs cover the fast side's whole
    // window of activity (see the header), so neither needs a crossing back.
    // A write engages the port only when it was admitted (`!wdrop_q`); a
    // refused read never leaves HR_IDLE for the port (HR_ERR is the discard
    // state itself).
    logic idle_c;
    logic port_idle_c;
    logic idle_q;
    logic port_idle_q;
    assign idle_c      = (wstate_q == HW_IDLE) && (rstate_q == HR_IDLE);
    assign port_idle_c = ((wstate_q == HW_IDLE) || wdrop_q) &&
                         (rstate_q != HR_BEATS);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            idle_q      <= 1'b1;
            port_idle_q <= 1'b1;
        end else begin
            idle_q      <= idle_c;
            port_idle_q <= port_idle_c;
        end
    end
    assign idle      = idle_q;
    assign port_idle = port_idle_q;

    // =====================================================================
    // The four crossings
    // =====================================================================
    logic             cmd_push;
    logic [CMD_W-1:0] cmd_push_data;
    logic [CNT_W-1:0] cmd_beats;

    assign cmd_push  = (aw_take && !aw_bad) || (ar_take && !ar_bad);
    assign cmd_beats = ar_take ? {ar_dma_beats, {HALF_W{1'b0}}}
                               : {aw_dma_beats, {HALF_W{1'b0}}};
    assign cmd_push_data = {ar_take,
                            (ar_take ? s_araddr[HBM_ADDR_W-1:0]
                                     : s_awaddr[HBM_ADDR_W-1:0]),
                            cmd_beats};

    logic             cmd_head_valid_q;
    logic [CMD_W-1:0] cmd_head_data_q;
    logic             cmd_pop;

    fifo_async #(
        .WIDTH (CMD_W),
        .DEPTH (CMD_FIFO_DEPTH)
    ) u_cmd (
        .wr_clk       (clk),
        .wr_rst_n     (rst_n),
        .push         (cmd_push),
        .push_data    (cmd_push_data),
        .full_q       (cmd_full_q),
        .rd_clk       (axi_clk),
        .rd_rst_n     (axi_rst_n),
        .head_valid_q (cmd_head_valid_q),
        .head_data_q  (cmd_head_data_q),
        .pop          (cmd_pop)
    );

    logic               w_head_valid_q;
    logic [W_REC_W-1:0] w_head_data_q;
    logic               w_pop;

    fifo_async #(
        .WIDTH (W_REC_W),
        .DEPTH (W_FIFO_DEPTH)
    ) u_w (
        .wr_clk       (clk),
        .wr_rst_n     (rst_n),
        .push         (w_push),
        .push_data    ({beat_strb_shifted[AXI_BE_W-1:0],
                        beat_data_shifted[AXI_DATA_W-1:0]}),
        .full_q       (w_full_q),
        .rd_clk       (axi_clk),
        .rd_rst_n     (axi_rst_n),
        .head_valid_q (w_head_valid_q),
        .head_data_q  (w_head_data_q),
        .pop          (w_pop)
    );

    logic resp_push;
    logic resp_full_q;

    fifo_async #(
        .WIDTH (R_REC_W),
        .DEPTH (R_FIFO_DEPTH)
    ) u_resp (
        .wr_clk       (axi_clk),
        .wr_rst_n     (axi_rst_n),
        .push         (resp_push),
        .push_data    ({axi_rresp, axi_rdata}),
        .full_q       (resp_full_q),
        .rd_clk       (clk),
        .rd_rst_n     (rst_n),
        .head_valid_q (r_head_valid_q),
        .head_data_q  (r_head_data_q),
        .pop          (resp_pop)
    );

    // The write summary: one entry per command, so the crossing can never
    // fill with one command outstanding.
    logic       sum_push;
    logic [1:0] sum_data;
    logic       sum_full_unused;

    fifo_async #(
        .WIDTH (2),
        .DEPTH (B_FIFO_DEPTH)
    ) u_sum (
        .wr_clk       (axi_clk),
        .wr_rst_n     (axi_rst_n),
        .push         (sum_push),
        .push_data    (sum_data),
        .full_q       (sum_full_unused),
        .rd_clk       (clk),
        .rd_rst_n     (rst_n),
        .head_valid_q (b_head_valid_q),
        .head_data_q  (b_head_data_q),
        .pop          (b_pop)
    );

    // =====================================================================
    // Fast domain: the burst chopper
    // =====================================================================
    typedef enum logic [2:0] {
        HF_IDLE,   // waiting for a command
        HF_CMD,    // the sub-burst's AR/AW is presented
        HF_W,      // streaming the sub-burst's W beats
        HF_B,      // waiting for the sub-burst's BRESP
        HF_R       // taking the sub-burst's R beats
    } hd_fstate_e;

    hd_fstate_e             fstate_q;
    // no-reset (faddr_q): written at every command pop and at every sub-burst
    // retirement; consumed only in HF_CMD (the AxADDR presentation), which is
    // reachable only through a pop that wrote it.
    logic [HBM_ADDR_W-1:0]  faddr_q;
    logic [CNT_W-1:0]       frem_q;
    // no-reset (fsub_q): written in HF_CMD's entry (before any consumer
    // fires) and NOT pure payload — it feeds `sub_last_beat`/`cmd_last_sub`
    // and hence `axi_wlast`, which is driven combinationally in every state.
    // That is safe because every consumer's EFFECT is gated on `fstate_q`
    // (which resets): `axi_wvalid`/`axi_wlast` matter only in HF_W and
    // `sub_done` only in HF_B/HF_R, and none of those states is reachable
    // before the HF_CMD handshake that wrote `fsub_q`.
    logic [SUB_W-1:0]       fsub_q;
    logic [SUB_W-1:0]       fcnt_q;
    logic                   fis_rd_q;
    logic [1:0]             fresp_q;

    // Beats to the next 512-byte boundary (1..16), and the sub-burst this
    // command's remainder allows.
    logic [SUB_W-1:0] to_bound;
    logic [SUB_W-1:0] sub_len;
    logic [SUB_W-1:0] sub_len_m1;
    assign to_bound = SUB_MAX_C -
                      {{(SUB_W-4){1'b0}}, faddr_q[SUB_SHIFT-1:AXI_BEAT_SHIFT]};
    assign sub_len  = (frem_q < {{(CNT_W-SUB_W){1'b0}}, to_bound})
                      ? frem_q[SUB_W-1:0] : to_bound;
    assign sub_len_m1 = sub_len - SUB_ONE;

    logic [CNT_W-1:0]      fsub_ext;
    logic [HBM_ADDR_W-1:0] fsub_bytes;
    assign fsub_ext   = {{(CNT_W-SUB_W){1'b0}}, fsub_q};
    assign fsub_bytes = {{(HBM_ADDR_W-SUB_W-AXI_BEAT_SHIFT){1'b0}}, fsub_q,
                         {AXI_BEAT_SHIFT{1'b0}}};

    logic sub_last_beat;
    logic cmd_last_sub;
    assign sub_last_beat = (fcnt_q == (fsub_q - SUB_ONE));
    assign cmd_last_sub  = (frem_q == fsub_ext);

    logic [1:0] fresp_next;
    assign fresp_next = (fresp_q > axi_bresp) ? fresp_q : axi_bresp;

    assign cmd_pop = (fstate_q == HF_IDLE) && cmd_head_valid_q;
    assign w_pop   = axi_wvalid && axi_wready;

    assign axi_arvalid = (fstate_q == HF_CMD) && fis_rd_q;
    assign axi_awvalid = (fstate_q == HF_CMD) && !fis_rd_q;
    assign axi_araddr  = faddr_q;
    assign axi_awaddr  = faddr_q;
    assign axi_arlen   = sub_len_m1[3:0];
    assign axi_awlen   = sub_len_m1[3:0];
    assign axi_arsize  = AXI_SIZE_C;
    assign axi_awsize  = AXI_SIZE_C;
    assign axi_arburst = BURST_INCR;
    assign axi_awburst = BURST_INCR;
    assign axi_arid    = AXI_ID_C;
    assign axi_awid    = AXI_ID_C;
    assign axi_wid     = AXI_ID_C;

    assign axi_wvalid = (fstate_q == HF_W) && w_head_valid_q;
    assign axi_wdata  = w_head_data_q[AXI_DATA_W-1:0];
    assign axi_wstrb  = w_head_data_q[AXI_DATA_W +: AXI_BE_W];
    assign axi_wlast  = sub_last_beat;

    assign axi_bready = (fstate_q == HF_B);
    assign axi_rready = (fstate_q == HF_R) && !resp_full_q;
    assign resp_push  = axi_rvalid && axi_rready;

    assign sum_push = (fstate_q == HF_B) && axi_bvalid && cmd_last_sub;
    assign sum_data = fresp_next;

    logic sub_done;
    assign sub_done = ((fstate_q == HF_B) && axi_bvalid) ||
                      ((fstate_q == HF_R) && resp_push && sub_last_beat);

    always_ff @(posedge axi_clk) begin
        if (!axi_rst_n) begin
            fstate_q <= HF_IDLE;
            frem_q   <= '0;
            fcnt_q   <= '0;
            fis_rd_q <= 1'b0;
            fresp_q  <= RESP_OKAY;
        end else begin
            case (fstate_q)
                HF_IDLE: begin
                    if (cmd_head_valid_q) begin
                        fstate_q <= HF_CMD;
                        fis_rd_q <= cmd_head_data_q[CMD_W-1];
                        faddr_q  <= cmd_head_data_q[CNT_W +: HBM_ADDR_W];
                        frem_q   <= cmd_head_data_q[CNT_W-1:0];
                        fresp_q  <= RESP_OKAY;
                    end
                end
                HF_CMD: begin
                    if ((axi_arvalid && axi_arready) ||
                        (axi_awvalid && axi_awready)) begin
                        fsub_q   <= sub_len;
                        fcnt_q   <= '0;
                        fstate_q <= fis_rd_q ? HF_R : HF_W;
                    end
                end
                HF_W: begin
                    if (axi_wvalid && axi_wready) begin
                        if (sub_last_beat) begin
                            fstate_q <= HF_B;
                        end else begin
                            fcnt_q <= fcnt_q + SUB_ONE;
                        end
                    end
                end
                HF_B: begin
                    if (axi_bvalid) begin
                        fresp_q <= fresp_next;
                    end
                end
                HF_R: begin
                    if (resp_push && !sub_last_beat) begin
                        fcnt_q <= fcnt_q + SUB_ONE;
                    end
                end
                default: fstate_q <= HF_IDLE;
            endcase

            // Sub-burst retirement, shared by both directions: walk the
            // address and the remainder, then either chop again or finish.
            if (sub_done) begin
                faddr_q  <= faddr_q + fsub_bytes;
                frem_q   <= frem_q - fsub_ext;
                fstate_q <= cmd_last_sub ? HF_IDLE : HF_CMD;
            end
        end
    end

    // Unread inputs, sunk by name: RLAST and the response IDs (one ID is in
    // flight at a time by construction, and beat attribution is positional),
    // the summary crossing's full flag (one entry per command), and the
    // carry bit of the sub-burst length (1..16 beats, so AxLEN's four bits
    // carry all of it).
    logic unused_sink;
    assign unused_sink = ^{axi_rlast, axi_rid,
                           axi_bid, sum_full_unused, sub_len_m1[SUB_W-1],
                           beat_data_shifted[DATA_W-1:AXI_DATA_W],
                           beat_strb_shifted[DATA_W/8-1:AXI_BE_W]};

endmodule
