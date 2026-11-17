// load_bridge — the image-load window: an AXI4 write slave on load_router's image port that
// unpacks host write bursts onto the broadcast im_* (§4.1 instruction image) and tl_* (§2.3.3
// SFU table and descriptor image) load faces, so images never touch HBM.
//
// Spec: §6.7 (the image-load window), §6.2 (the load faces), §2.3.3, §4.1.
// No sim counterpart (the runner loads images by direct call); the cl_core TB exercises it.
//
// Ports:
//   s_*: AXI4 slave; window-local byte addresses, word-granular. Instruction word w is at
//     4*w, SFU image word w at 0x100000 + 4*w (address bit TL_SEL_BIT selects the image).
//   im_*, tl_*: REGISTERED forward, one word per cycle.
//   wr_allowed: COMBINATIONAL from soc_csr's cfg_allowed (the machine idle, §6.2).
//   load_err_q: REGISTERED pulse into soc_csr's sticky STATUS.LOAD_ERR.
//
// Invariants:
//   1. Only fully strobed words are written; a partially strobed word is skipped silently.
//   2. A burst taken while wr_allowed is low, with AxSIZE other than the full beat, or of
//      WRAP type is consumed and discarded: no face writes, SLVERR on B.
//   3. A discarded burst, or a fully strobed word past its image, answers SLVERR. load_err_q
//      pulses once at the burst's end from the error state before its final word, so a
//      drop on the final word alone gives SLVERR with no pulse.
//   4. wready stays low while a beat unpacks; one word leaves per cycle.
//   5. Reads return the requested number of zero beats with OKAY.
//   6. One transaction is in flight per direction.
module load_bridge #(
    parameter int unsigned DATA_W     = 512,   // the dma_pcis width
    parameter int unsigned ID_W       = 6,
    parameter int unsigned IMEM_WORDS = 8192
) (
    input  logic                          clk,
    input  logic                          rst_n,

    // AXI4 slave: the image window's face on the dma_pcis decode.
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

    // The broadcast §6.2 load faces (REGISTERED forward).
    output logic                                   im_we,
    output logic [$clog2(IMEM_WORDS)-1:0]          im_waddr,
    output logic [31:0]                            im_wdata,
    output logic                                   tl_wen,
    output logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr,
    output logic [31:0]                            tl_data,

    // COMBINATIONAL from soc_csr's cfg_allowed.
    input  logic                          wr_allowed,

    // REGISTERED pulse into soc_csr's sticky LOAD_ERR.
    output logic                          load_err_q
);

    localparam int unsigned BEAT_WORDS = DATA_W / 32;
    localparam int unsigned WSEL_W     = $clog2(BEAT_WORDS);
    localparam int unsigned BEAT_BYTES = DATA_W / 8;
    localparam int unsigned IM_AW      = $clog2(IMEM_WORDS);
    localparam int unsigned TL_AW      = dispatch_pkg::SFU_LD_ADDR_W;
    // The §2.3.3 SFU image length: table words plus descriptors.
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

    // Write path: one burst at a time, one word per cycle out.
    typedef enum logic [1:0] {
        LB_W_IDLE,    // waiting for AW
        LB_W_BEATS,   // taking W beats / unpacking
        LB_W_RESP     // B presented
    } lb_wstate_e;

    lb_wstate_e wstate_q;

    logic [31:0]       waddr_q;      // running word-granular byte address
    logic [ID_W-1:0]   wid_q;
    logic              wdrop_q;      // discard this burst (gate/shape)
    logic              werr_q;       // burst answers SLVERR (discarded or word dropped)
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
    // Gate and shape checks at AW (invariant 2).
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

    // Word select as a variable shift.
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
    // A dropped word: fully strobed but unwritable (discarded burst or
    // out-of-range index).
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
                                // At most one pulse per burst, from werr_q before this word
                                // (invariant 3).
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

    // The load faces.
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

    // Read path: zero beats with OKAY, so a stray host read cannot hang the
    // interconnect.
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

    // Unread: sub-word address bits, the read address and shape (answered by
    // length alone), address bits above the window split, shifted-out words.
    logic unused_sink;
    assign unused_sink = ^{s_awaddr[1:0], s_awlen, s_araddr, s_arsize,
                           s_arburst, waddr_q[31:TL_SEL_BIT+1],
                           beat_data_shifted[DATA_W-1:32],
                           beat_strb_shifted[BEAT_BYTES-1:4]};

endmodule
