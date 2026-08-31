// load_bridge — the image-load window (spec §6.7 as revised for the F2
// target; the bring-up plan's Track B2): an AXI4 write slave on the shell's
// dma_pcis decode that turns wide host write bursts into the broadcast
// §6.2 load faces — `im_*` (the §4.1 instruction image) and `tl_*` (the
// §2.3.3 SFU table/descriptor image). It replaces the original §6.7
// DMA-from-external-memory engine: in the multi-SM composition a loader
// master would need its own memory port, while the host's DMA path already
// carries the bytes — so the images travel host→FPGA directly and never
// touch HBM.
//
// NO SIM COUNTERPART (the §6 posture): the runner loads images by direct
// call. Reference = this contract, exercised by the cl_core TB.
//
// THE ADDRESS MAP (window-local byte offsets, word-granular):
//   0x000000 + 4*w   →  instruction image word w   (im_* face)
//   0x100000 + 4*w   →  SFU image word w           (tl_* face; §2.3.3's
//                        1024 table words + 16 descriptor words)
// A word whose index exceeds the target image is DROPPED and pulses
// `load_err` (sticky in soc_csr's STATUS.LOAD_ERR). The map is what host
// software derives from the §6.1 geometry registers.
//
// THE UNPACK CADENCE. One beat carries DATA_W/32 words; the faces take one
// word per cycle, so the bridge holds `wready` low while it unpacks —
// bandwidth is one word per cycle, which loads the full 12 KB program+SFU
// pair in ~3K cycles. Only words whose FOUR strobe bits are all set are
// written (a host masking below word granularity has no face to express
// it); partially-strobed words are silently skipped, which is what lets a
// host land an image whose tail does not fill a beat.
//
// THE GATE. Writes are legal only while `wr_allowed` (soc_csr's
// cfg_allowed — the machine idle in the §6.2 sense). AXI does not permit
// refusing a burst mid-protocol, so a burst arriving while the gate is low
// is ACCEPTED AND DISCARDED: beats consumed, no face writes, SLVERR on B,
// one `load_err` pulse. The same discard-with-SLVERR applies to a burst
// with an unsupported shape (AxSIZE below the full data width, or a WRAP
// burst).
//
// READS are not part of the load path but must not hang the host
// interconnect: an AR is accepted and answered with the right number of
// zero beats and OKAY. One outstanding transaction per direction.
module load_bridge #(
    parameter int unsigned DATA_W     = 512,   // the dma_pcis width
    parameter int unsigned ID_W       = 6,
    parameter int unsigned IMEM_WORDS = 2048
) (
    input  logic                          clk,
    input  logic                          rst_n,

    // =====================================================================
    // AXI4 slave (the dma_pcis window face)
    // =====================================================================
    input  logic                          s_awvalid,
    output logic                          s_awready,
    input  logic [31:0]                   s_awaddr,   // window-local
    input  logic [7:0]                    s_awlen,
    input  logic [2:0]                    s_awsize,
    input  logic [1:0]                    s_awburst,
    input  logic [ID_W-1:0]               s_awid,

    input  logic                          s_wvalid,
    output logic                          s_wready,
    input  logic [DATA_W-1:0]             s_wdata,
    input  logic [DATA_W/8-1:0]           s_wstrb,
    input  logic                          s_wlast,

    output logic                          s_bvalid,
    input  logic                          s_bready,
    output logic [1:0]                    s_bresp,
    output logic [ID_W-1:0]               s_bid,

    input  logic                          s_arvalid,
    output logic                          s_arready,
    input  logic [31:0]                   s_araddr,
    input  logic [7:0]                    s_arlen,
    input  logic [2:0]                    s_arsize,
    input  logic [1:0]                    s_arburst,
    input  logic [ID_W-1:0]               s_arid,

    output logic                          s_rvalid,
    input  logic                          s_rready,
    output logic [DATA_W-1:0]             s_rdata,
    output logic [1:0]                    s_rresp,
    output logic                          s_rlast,
    output logic [ID_W-1:0]               s_rid,

    // =====================================================================
    // The broadcast §6.2 load faces out (REGISTERED forward)
    // =====================================================================
    output logic                                   im_we,
    output logic [$clog2(IMEM_WORDS)-1:0]          im_waddr,
    output logic [31:0]                            im_wdata,
    output logic                                   tl_wen,
    output logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr,
    output logic [31:0]                            tl_data,

    // Gate in (COMBINATIONAL: producer = soc_csr's cfg_allowed).
    input  logic                          wr_allowed,

    // Error out (REGISTERED forward pulse → soc_csr's sticky LOAD_ERR).
    output logic                          load_err_q
);

    localparam int unsigned BEAT_WORDS = DATA_W / 32;
    localparam int unsigned WSEL_W     = $clog2(BEAT_WORDS);
    localparam int unsigned BEAT_BYTES = DATA_W / 8;
    localparam int unsigned IM_AW      = $clog2(IMEM_WORDS);
    localparam int unsigned TL_AW      = dispatch_pkg::SFU_LD_ADDR_W;
    // §2.3.3's image length: 1024 table words + 16 descriptors.
    localparam int unsigned TL_WORDS   = dispatch_pkg::SFU_TABLE_WORDS +
                                         dispatch_pkg::SFU_NUM_DESC;

    localparam int unsigned AXSIZE_I   = $clog2(BEAT_BYTES);
    localparam logic [2:0]  AXSIZE_C   = AXSIZE_I[2:0];

    // The window split: bit 20 selects the SFU image.
    localparam int unsigned TL_SEL_BIT = 20;

    localparam int BAD_DATA_W = ((DATA_W < 64) ||
                                 ((DATA_W & (DATA_W - 1)) != 0)) ? 1 : 0;
    generate
    if (BAD_DATA_W != 0) begin : g_dw_guard
        $error("load_bridge: DATA_W must be a power of two >= 64");
    end
    endgenerate

    // ---------------------------------------------------------------------
    // Write path: one burst at a time, one word per cycle out
    // ---------------------------------------------------------------------
    typedef enum logic [1:0] {
        LB_W_IDLE,    // waiting for AW
        LB_W_BEATS,   // taking W beats / unpacking
        LB_W_RESP     // B presented
    } lb_wstate_e;

    lb_wstate_e wstate_q;

    logic [31:0]       waddr_q;      // running word-granular byte address
    logic [ID_W-1:0]   wid_q;
    logic              wdrop_q;      // discard this burst (gate/shape)
    logic              werr_q;       // any dropped word (→ SLVERR + load_err)
    logic              wlast_seen_q;

    // The beat being unpacked.
    logic                  beat_have_q;
    logic [DATA_W-1:0]     beat_data_q;
    logic [BEAT_BYTES-1:0] beat_strb_q;
    logic [WSEL_W-1:0]     beat_word_q;

    logic beat_last_word;
    assign beat_last_word = (beat_word_q == {WSEL_W{1'b1}});

    logic aw_take;
    logic w_take;
    // Gate and shape checks, decided at AW: a burst arriving while loads
    // are gated off, below the full data width, or WRAP-shaped cannot be
    // unpacked by this cadence — it is consumed and discarded with SLVERR.
    logic aw_bad;
    assign aw_bad = !wr_allowed || (s_awsize != AXSIZE_C) ||
                    (s_awburst == 2'b10);
    assign s_awready = (wstate_q == LB_W_IDLE);
    // A new beat is taken only when the previous one is fully unpacked.
    assign s_wready  = (wstate_q == LB_W_BEATS) && !beat_have_q;
    assign aw_take   = s_awvalid && s_awready;
    assign w_take    = s_wvalid && s_wready;

    assign s_bvalid = (wstate_q == LB_W_RESP);
    assign s_bresp  = werr_q ? 2'b10 : 2'b00;   // SLVERR : OKAY
    assign s_bid    = wid_q;

    // The word leaving the unpacker this cycle.
    logic              word_fire;
    logic [31:0]       word_data;
    logic [3:0]        word_strb;
    logic [31:0]       word_addr;
    assign word_fire = beat_have_q;
    assign word_addr = waddr_q;

    // Word select as a variable shift (no per-word compare network).
    logic [DATA_W-1:0]     beat_data_shifted;
    logic [BEAT_BYTES-1:0] beat_strb_shifted;
    assign beat_data_shifted = beat_data_q >> {beat_word_q, 5'b00000};
    assign beat_strb_shifted = beat_strb_q >> {beat_word_q, 2'b00};
    assign word_data = beat_data_shifted[31:0];
    assign word_strb = beat_strb_shifted[3:0];

    // The face decode for the word at word_addr.
    logic        tgt_is_tl;
    logic [31:0] word_idx;
    logic        idx_ok;
    assign tgt_is_tl = word_addr[TL_SEL_BIT];
    always_comb begin
        word_idx = '0;
        word_idx[TL_SEL_BIT-3:0] = word_addr[TL_SEL_BIT-1:2];
        if (tgt_is_tl) begin
            idx_ok = (word_idx < TL_WORDS[31:0]);
        end else begin
            idx_ok = (word_idx < IMEM_WORDS[31:0]);
        end
    end

    logic word_written;
    logic word_dropped;
    assign word_written = word_fire && !wdrop_q && (word_strb == 4'hF) &&
                          idx_ok;
    // A dropped word: fully-strobed but unwritable (gated burst or
    // out-of-range index). Partially-strobed words are a silent skip.
    assign word_dropped = word_fire && (word_strb == 4'hF) &&
                          (wdrop_q || !idx_ok);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wstate_q     <= LB_W_IDLE;
            wdrop_q      <= 1'b0;
            werr_q       <= 1'b0;
            wlast_seen_q <= 1'b0;
            beat_have_q  <= 1'b0;
            beat_word_q  <= '0;
            load_err_q   <= 1'b0;
        end else begin
            load_err_q <= 1'b0;

            case (wstate_q)
                LB_W_IDLE: begin
                    if (aw_take) begin
                        wstate_q     <= LB_W_BEATS;
                        waddr_q      <= {s_awaddr[31:2], 2'b00};
                        wid_q        <= s_awid;
                        wdrop_q      <= aw_bad;
                        werr_q       <= aw_bad;
                        wlast_seen_q <= 1'b0;
                        beat_word_q  <= '0;
                    end
                end
                LB_W_BEATS: begin
                    if (w_take) begin
                        beat_have_q  <= 1'b1;
                        beat_data_q  <= s_wdata;
                        beat_strb_q  <= s_wstrb;
                        beat_word_q  <= '0;
                        wlast_seen_q <= s_wlast;
                    end
                    if (word_fire) begin
                        waddr_q <= waddr_q + 32'd4;
                        if (beat_last_word) begin
                            beat_have_q <= 1'b0;
                            if (wlast_seen_q) begin
                                wstate_q <= LB_W_RESP;
                                // One error pulse per failed burst, at its
                                // end (the sticky bit needs no count).
                                load_err_q <= werr_q;
                            end
                        end else begin
                            beat_word_q <= beat_word_q + {{(WSEL_W-1){1'b0}}, 1'b1};
                        end
                    end
                    if (word_dropped) begin
                        werr_q <= 1'b1;
                    end
                end
                LB_W_RESP: begin
                    if (s_bready) begin
                        wstate_q <= LB_W_IDLE;
                        wdrop_q  <= 1'b0;
                        werr_q   <= 1'b0;
                    end
                end
                default: wstate_q <= LB_W_IDLE;
            endcase
        end
    end

    // ---------------------------------------------------------------------
    // The load faces (REGISTERED forward, one word per cycle)
    // ---------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            im_we  <= 1'b0;
            tl_wen <= 1'b0;
        end else begin
            im_we  <= word_written && !tgt_is_tl;
            tl_wen <= word_written && tgt_is_tl;
        end
    end

    // no-reset: the face payloads are only consumed under im_we / tl_wen
    // (reset above).
    always_ff @(posedge clk) begin
        if (word_written) begin
            im_waddr <= word_idx[IM_AW-1:0];
            im_wdata <= word_data;
            tl_addr  <= word_idx[TL_AW-1:0];
            tl_data  <= word_data;
        end
    end

    // ---------------------------------------------------------------------
    // Read path: zero beats, OKAY — never part of the load contract, only
    // there so a stray host read cannot hang the interconnect.
    // ---------------------------------------------------------------------
    logic       r_active_q;
    logic [7:0] r_left_q;
    logic [ID_W-1:0] r_id_q;

    assign s_arready = !r_active_q;
    assign s_rvalid  = r_active_q;
    assign s_rdata   = '0;
    assign s_rresp   = 2'b00;
    assign s_rlast   = r_active_q && (r_left_q == 8'd0);
    assign s_rid     = r_id_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            r_active_q <= 1'b0;
            r_left_q   <= '0;
        end else if (s_arvalid && s_arready) begin
            r_active_q <= 1'b1;
            r_left_q   <= s_arlen;
            r_id_q     <= s_arid;
        end else if (s_rvalid && s_rready) begin
            if (r_left_q == 8'd0) begin
                r_active_q <= 1'b0;
            end else begin
                r_left_q <= r_left_q - 8'd1;
            end
        end
    end

    // Unread inputs, sunk by name: the sub-word address bits (word-granular
    // map), the read shape (answered by length alone), the address bits
    // above the window split.
    logic unused_sink;
    assign unused_sink = ^{s_awaddr[1:0], s_awlen, s_araddr, s_arsize,
                           s_arburst, waddr_q[31:TL_SEL_BIT+1],
                           beat_data_shifted[DATA_W-1:32],
                           beat_strb_shifted[BEAT_BYTES-1:4]};

endmodule
