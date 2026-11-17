// mem_port_splitter — the per-SM 1:NUM_CHANNELS external-memory port splitter at `soc_top`'s
// port seam: routes whole bursts by address across the channel planes and restores per-SM
// read-issue order on return, so everything above it sees the single-port §5.6.1 contract.
//
// Spec: §6.8 (the per-SM port splitter RTL note), §5.6.1 (both faces), §5.4 (ordering),
// §5.6.2 A-I4 (write completion), §4.7 (the registered-backward stop form).
// Sim mirror: `MemPortSplitter` (sim/src/timing/mem_port_splitter.cpp).
//
// Ports:
//   up_*            Avalon-MM slave, the mirror of `mem_bus_wrapper`'s master face.
//                   up_waitrequest REGISTERED backward ("the input skid holds a beat"); a beat
//                   presented while it is low is taken that cycle. up_readdata* REGISTERED
//                   forward, no backpressure.
//   ch_*            one Avalon-MM master plane per channel; outputs hold while ch_waitrequest.
//   ch_wr_complete  REGISTERED forward in: one pulse per completed write burst, per channel.
//   idle            COMBINATIONAL over registered occupancy; joins the per-SM drain terms.
//
// Schedule: a beat admitted in cycle T is on its channel face at T+1; a beat a channel returns
// in cycle T is presented upstream at T+2 at the earliest (beat-FIFO head, presentation rank).
//
// Parameters (elaboration-guarded): NUM_CHANNELS a power of two, 1 a registered pass-through;
// CH_SEL_LSB >= $clog2(LINE_BYTES); TICKET_DEPTH, RESP_FIFO_LINES >= MAX_READ_IDS;
// MAX_OUTSTANDING_WR >= NUM_CHANNELS.
//
// Invariants:
//   I1. Read beats go upstream in read-issue order, ascending beat index, at most one per cycle,
//       LINE_BEATS per read; only the presenter drives the response face.
//   I2. Same-line traffic shares a channel, and per-channel command order is a subsequence of
//       upstream arrival order, so §5.4's store->load guarantee holds per channel.
//   I3. Cross-channel reordering touches only different-line traffic, unordered by §5.4.
//   I4. `idle` covers every in-flight state `sm_top` cannot see, and the write counter makes
//       "every store of the epoch is in external memory" true across channels.
//   I5. All accounting (burst position, write gate, ticket push, write count) is made at
//       admission into a channel skid, in strict order: a parked beat before any live beat.
//   I6. wr_out_q stays within [0, MAX_OUTSTANDING_WR].
//
// By construction, unguarded (assumed by the TB and SVA): up_address is constant across a write
// burst; no command arrives mid-burst; at most MAX_READ_IDS reads are outstanding;
// ch_wr_complete[c] answers only a burst launched on channel c; a channel returns exactly
// LINE_BEATS beats per accepted read, in order.
//
// Reset abandons in-flight state: `soc_csr` asserts it only after a quiesce whose idle join
// includes this `idle` (§6.6).
//
// Design note: resources/rtl_units/mem_port_splitter.md
module mem_port_splitter #(
    // Downstream channels. Power of two; 1 is legal and degenerate (the decode
    // folds to a constant and the module becomes a registered pass-through
    // with a reorder core that never reorders).
    parameter int unsigned NUM_CHANNELS = 4,

    // Channel = address[CH_SEL_LSB +: $clog2(NUM_CHANNELS)]. The default
    // 29 is the 512 MB pseudo-channel slicing of the deployment target
    // (resources/aws_f2_target.md); test builds set it low enough that
    // ordinary kernels span channels.
    parameter int unsigned CH_SEL_LSB = 29,

    // Issue-order record depth: the architectural ceiling on simultaneously
    // outstanding reads.
    parameter int unsigned TICKET_DEPTH = lsu_pkg::MAX_READ_IDS,

    // Per-channel response storage, in lines.
    parameter int unsigned RESP_FIFO_LINES = lsu_pkg::MAX_READ_IDS,

    // Outstanding posted write bursts admitted at once.
    parameter int unsigned MAX_OUTSTANDING_WR = 16
) (
    input  logic                                             clk,
    input  logic                                             rst_n,

    // =====================================================================
    // Upstream Avalon-MM SLAVE (§5.6.1) — the exact mirror of
    // `mem_bus_wrapper`'s master face, so the SM sees no protocol change.
    // =====================================================================
    input  logic                                             up_read,
    input  logic                                             up_write,
    input  logic [lsu_pkg::ADDR_W-1:0]                       up_address,
    input  logic [lsu_pkg::BURSTCOUNT_W-1:0]                 up_burstcount,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]                   up_writedata,
    input  logic [lsu_pkg::AVL_BE_W-1:0]                     up_byteenable,

    // Backward control out (REGISTERED backward, to `mem_bus_wrapper` or the
    // link's far end): high = hold the presented beat; low = it is taken.
    output logic                                             up_waitrequest,

    // Response out (REGISTERED forward, guaranteed-accept: Avalon-MM has no
    // response-side backpressure). Driven from the presentation register.
    output logic                                             up_readdatavalid,
    output logic [lsu_pkg::AVL_DATA_W-1:0]                   up_readdata,

    // =====================================================================
    // Downstream Avalon-MM MASTER planes, one per channel (§5.6.1 each)
    // =====================================================================
    // Command outputs are functions of skid state that only advances on
    // acceptance, so every output holds stable across a stalled cycle as the
    // Avalon spec requires.
    output logic [NUM_CHANNELS-1:0]                          ch_read,
    output logic [NUM_CHANNELS-1:0]                          ch_write,
    output logic [NUM_CHANNELS-1:0][lsu_pkg::ADDR_W-1:0]     ch_address,
    output logic [NUM_CHANNELS-1:0][lsu_pkg::BURSTCOUNT_W-1:0] ch_burstcount,
    output logic [NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0] ch_writedata,
    output logic [NUM_CHANNELS-1:0][lsu_pkg::AVL_BE_W-1:0]   ch_byteenable,
    input  logic [NUM_CHANNELS-1:0]                          ch_waitrequest,
    input  logic [NUM_CHANNELS-1:0]                          ch_readdatavalid,
    input  logic [NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0] ch_readdata,

    // Per-channel write-completion pulse in (REGISTERED forward), one per
    // completed write burst: `avl_axi3_bridge` drives it from BRESP (§5.6.2
    // A-I4); the harness slave models pulse it at final-beat commit.
    input  logic [NUM_CHANNELS-1:0]                          ch_wr_complete,

    // =====================================================================
    // Drain observable out (COMBINATIONAL over registered occupancy, I4)
    // =====================================================================
    output logic                                             idle
);

    localparam int unsigned ADDR_W   = lsu_pkg::ADDR_W;
    localparam int unsigned DATA_W   = lsu_pkg::AVL_DATA_W;
    localparam int unsigned BE_W     = lsu_pkg::AVL_BE_W;
    localparam int unsigned BC_W     = lsu_pkg::BURSTCOUNT_W;
    localparam int unsigned BEATS    = lsu_pkg::LINE_BEATS;
    localparam int unsigned BEAT_W   = $clog2(BEATS);

    // Channel-index width. $clog2(1) is 0, which is not a legal vector width,
    // so the degenerate build carries a one-bit index that the decode below
    // ties to zero.
    localparam int unsigned SEL_BITS = $clog2(NUM_CHANNELS);
    localparam int unsigned CH_W     = (NUM_CHANNELS > 1) ? SEL_BITS : 1;

    localparam int unsigned BF_DEPTH = RESP_FIFO_LINES * BEATS;
    localparam int unsigned WR_CNT_W = $clog2(MAX_OUTSTANDING_WR + 1);

    // Width-pinned constants in the mem_bus_wrapper idiom: apostrophe casts
    // are outside the frontend-intersection subset outside constant contexts,
    // so parameters are part-selected.
    localparam int unsigned BEATS_M1 = BEATS - 1;
    localparam logic [BEAT_W-1:0]   BEAT_ONE  = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0]   BEAT_LAST = BEATS_M1[BEAT_W-1:0];
    localparam logic [WR_CNT_W-1:0] WR_ONE    = {{(WR_CNT_W-1){1'b0}}, 1'b1};
    localparam logic [WR_CNT_W-1:0] WR_MAX    = MAX_OUTSTANDING_WR[WR_CNT_W-1:0];

    // ---------------------------------------------------------------------
    // Elaboration guards (soc_top's $error idiom: a violated guard fails
    // elaboration under its own name and costs nothing when it holds)
    // ---------------------------------------------------------------------
    localparam int unsigned LINE_SEL_MIN = $clog2(lsu_pkg::LINE_BYTES);

    localparam int BAD_POW2 = ((NUM_CHANNELS < 1) ||
                               ((NUM_CHANNELS & (NUM_CHANNELS - 1)) != 0)) ? 1 : 0;
    localparam int BAD_SEL_LSB  = (CH_SEL_LSB < LINE_SEL_MIN) ? 1 : 0;
    localparam int BAD_SEL_TOP  = ((CH_SEL_LSB + SEL_BITS) > ADDR_W) ? 1 : 0;
    localparam int BAD_TICKETS  = (TICKET_DEPTH < lsu_pkg::MAX_READ_IDS) ? 1 : 0;
    localparam int BAD_BF_DEPTH = (RESP_FIFO_LINES < lsu_pkg::MAX_READ_IDS) ? 1 : 0;
    localparam int BAD_WR_MAX   = ((MAX_OUTSTANDING_WR < 1) ||
                                   (MAX_OUTSTANDING_WR < NUM_CHANNELS)) ? 1 : 0;

    generate
    if (BAD_POW2 != 0) begin : g_pow2_guard
        $error("mem_port_splitter: NUM_CHANNELS must be a power of two >= 1");
    end
    if (BAD_SEL_LSB != 0) begin : g_sel_lsb_guard
        // A burst must never straddle a channel boundary (I2).
        $error("mem_port_splitter: CH_SEL_LSB must be >= $clog2(LINE_BYTES)");
    end
    if (BAD_SEL_TOP != 0) begin : g_sel_top_guard
        $error("mem_port_splitter: CH_SEL_LSB + $clog2(NUM_CHANNELS) exceeds ADDR_W");
    end
    if (BAD_TICKETS != 0) begin : g_ticket_guard
        // Both FIFOs push unguarded: an under-sized ticket queue would overflow
        // into misattributed fills.
        $error("mem_port_splitter: TICKET_DEPTH must be >= MAX_READ_IDS");
    end
    if (BAD_BF_DEPTH != 0) begin : g_bf_depth_guard
        // The response path has no backpressure, so each channel's beat FIFO
        // must hold the full outstanding-read ceiling.
        $error("mem_port_splitter: RESP_FIFO_LINES must be >= MAX_READ_IDS");
    end
    if (BAD_WR_MAX != 0) begin : g_wr_max_guard
        // The decrement is a popcount over NUM_CHANNELS pulses and is computed
        // in the counter's own width.
        $error("mem_port_splitter: MAX_OUTSTANDING_WR must be >= NUM_CHANNELS and >= 1");
    end
    endgenerate

    genvar gc;

    // =====================================================================
    // Request path: the input skid, the beat at hand, address decode,
    // admission, the per-channel skids
    // =====================================================================

    // The one-entry input skid behind the registered stop. Holds the beat
    // taken from the face during the stop's one-cycle lag, and is the whole
    // of `up_waitrequest`.
    logic              in_valid_q;
    logic              in_write_q;
    logic [ADDR_W-1:0] in_addr_q;
    logic [BC_W-1:0]   in_bc_q;
    logic [DATA_W-1:0] in_data_q;
    logic [BE_W-1:0]   in_be_q;

    assign up_waitrequest = in_valid_q;

    // A beat on the live face while the stop is low IS taken this cycle: it
    // either admits straight through or parks in the input skid.
    logic up_cmd;
    logic up_accept;
    assign up_cmd    = up_read || up_write;
    assign up_accept = up_cmd && !in_valid_q;

    // The beat at hand: the parked beat while there is one (strict order),
    // else the live face.
    logic              bh_valid;
    logic              bh_write;
    logic [ADDR_W-1:0] bh_addr;
    logic [BC_W-1:0]   bh_bc;
    logic [DATA_W-1:0] bh_data;
    logic [BE_W-1:0]   bh_be;

    assign bh_valid = in_valid_q || up_cmd;
    assign bh_write = in_valid_q ? in_write_q : up_write;
    assign bh_addr  = in_valid_q ? in_addr_q  : up_address;
    assign bh_bc    = in_valid_q ? in_bc_q    : up_burstcount;
    assign bh_data  = in_valid_q ? in_data_q  : up_writedata;
    assign bh_be    = in_valid_q ? in_be_q    : up_byteenable;

    // The channel-select field of the beat at hand. At NUM_CHANNELS = 1 the
    // decode is a constant, which is what keeps the degenerate build's logic
    // identical in shape.
    logic [CH_W-1:0] bh_ch;
    generate
    if (NUM_CHANNELS > 1) begin : g_ch_decode
        assign bh_ch = bh_addr[CH_SEL_LSB +: CH_W];
    end else begin : g_ch_decode_single
        assign bh_ch = '0;
    end
    endgenerate

    // One-hot of the target channel. Everything downstream selects by masking
    // with this rather than by indexing, so the degenerate single-channel
    // build needs no special case anywhere else.
    logic [NUM_CHANNELS-1:0] bh_ch_oh;
    generate
    for (gc = 0; gc < NUM_CHANNELS; gc++) begin : g_ch_oh
        localparam int unsigned GC_I  = gc;
        localparam logic [CH_W-1:0] GC_ID = GC_I[CH_W-1:0];
        assign bh_ch_oh[gc] = (bh_ch == GC_ID);
    end
    endgenerate

    logic [NUM_CHANNELS-1:0]                sk_valid_q;
    logic [NUM_CHANNELS-1:0]                sk_write_q;
    logic [NUM_CHANNELS-1:0][ADDR_W-1:0]    sk_addr_q;
    logic [NUM_CHANNELS-1:0][BC_W-1:0]      sk_bc_q;
    logic [NUM_CHANNELS-1:0][DATA_W-1:0]    sk_data_q;
    logic [NUM_CHANNELS-1:0][BE_W-1:0]      sk_be_q;

    logic [NUM_CHANNELS-1:0]                sk_accept;
    logic [NUM_CHANNELS-1:0]                sk_load;

    // Write-burst position AT ADMISSION. Only the beat at position zero is a
    // NEW burst, which is what the admission gate tests: a burst already
    // streaming must be allowed to finish (an Avalon burst cannot be
    // abandoned). Because admission order is strict, the beat at hand —
    // parked or live — is always the beat at this position.
    logic [BEAT_W-1:0]   up_beat_q;
    logic [WR_CNT_W-1:0] wr_out_q;

    logic sk_room;
    logic wr_hold;
    logic bh_admit;
    logic in_load;

    // Room in the TARGET channel's skid: it is empty, or it unloads this
    // cycle. A beat bound elsewhere is unaffected by a stalled channel.
    assign sk_room  = |(bh_ch_oh & (~sk_valid_q | sk_accept));
    assign wr_hold  = bh_write && (up_beat_q == '0) && (wr_out_q == WR_MAX);

    assign bh_admit = bh_valid && sk_room && !wr_hold;
    assign sk_load  = {NUM_CHANNELS{bh_admit}} & bh_ch_oh;
    // A live beat taken but not admitted parks; a parked beat leaves on
    // admission. The two never coincide: while the skid is occupied the live
    // face is not taken.
    assign in_load  = up_accept && !bh_admit;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            in_valid_q <= 1'b0;
            in_write_q <= 1'b0;
        end else if (in_load) begin
            in_valid_q <= 1'b1;
            in_write_q <= up_write;
        end else if (bh_admit) begin
            in_valid_q <= 1'b0;
        end
    end

    // no-reset: the input-skid payload is only consumed while in_valid_q
    // (reset above) is set, and every capture loads it in full. A capture can
    // only fire while the slot is empty, so a held entry is never overwritten.
    always_ff @(posedge clk) begin
        if (in_load) begin
            in_addr_q <= up_address;
            in_bc_q   <= up_burstcount;
            in_data_q <= up_writedata;
            in_be_q   <= up_byteenable;
        end
    end

    generate
    for (gc = 0; gc < NUM_CHANNELS; gc++) begin : g_channel
        // Command outputs: pure functions of skid state that advances only on
        // acceptance. Outside a write the data lane parks at zero and the
        // enables at all ones, both constants, exactly as mem_bus_wrapper's
        // idle command face does.
        assign ch_read[gc]       = sk_valid_q[gc] && !sk_write_q[gc];
        assign ch_write[gc]      = sk_valid_q[gc] &&  sk_write_q[gc];
        assign ch_address[gc]    = sk_addr_q[gc];
        assign ch_burstcount[gc] = sk_bc_q[gc];
        assign ch_writedata[gc]  = sk_write_q[gc] ? sk_data_q[gc] : '0;
        assign ch_byteenable[gc] = sk_write_q[gc] ? sk_be_q[gc]   : '1;
        assign sk_accept[gc]     = sk_valid_q[gc] && !ch_waitrequest[gc];

        always_ff @(posedge clk) begin
            if (!rst_n) begin
                sk_valid_q[gc] <= 1'b0;
                sk_write_q[gc] <= 1'b0;
            end else if (sk_load[gc]) begin
                sk_valid_q[gc] <= 1'b1;
                sk_write_q[gc] <= bh_write;
            end else if (sk_accept[gc]) begin
                sk_valid_q[gc] <= 1'b0;
            end
        end

        // no-reset: the skid payload is only consumed while sk_valid_q[gc]
        // (reset above) is set, and every capture loads it in full. A load
        // can only fire when the slot is free or unloading this cycle, so a
        // held entry is never overwritten.
        always_ff @(posedge clk) begin
            if (sk_load[gc]) begin
                sk_addr_q[gc] <= bh_addr;
                sk_bc_q[gc]   <= bh_bc;
                sk_data_q[gc] <= bh_data;
                sk_be_q[gc]   <= bh_be;
            end
        end
    end
    endgenerate

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            up_beat_q <= '0;
        end else if (bh_admit && bh_write) begin
            up_beat_q <= (up_beat_q == BEAT_LAST) ? '0 : up_beat_q + BEAT_ONE;
        end
    end

    // =====================================================================
    // The issue-order record (I1)
    // =====================================================================
    logic rd_accept;
    assign rd_accept = bh_admit && !bh_write;

    logic            tk_head_valid_q;
    logic [CH_W-1:0] tk_head_data_q;
    logic            tk_full_q;
    logic            tk_pop;

    // Unread occupancy outputs; at most MAX_READ_IDS reads are outstanding, so
    // the queue never overflows.
    logic [$clog2(TICKET_DEPTH+1)-1:0] unused_tk_size_q;
    logic [$clog2(TICKET_DEPTH+1):0]   unused_tk_pushes_q;

    fifo_reg #(
        .WIDTH (CH_W),
        .DEPTH (TICKET_DEPTH)
    ) u_tickets (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (rd_accept),
        .push_data    (bh_ch),
        .head_valid_q (tk_head_valid_q),
        .head_data_q  (tk_head_data_q),
        .full_q       (tk_full_q),
        .size_q       (unused_tk_size_q),
        .pushes_q     (unused_tk_pushes_q),
        .pop          (tk_pop),
        .stall        (1'b0)
    );

    logic unused_tk_sink;
    assign unused_tk_sink = tk_full_q && (|unused_tk_size_q) && (|unused_tk_pushes_q);

    // =====================================================================
    // Per-channel beat FIFOs and the presenter
    // =====================================================================
    logic [NUM_CHANNELS-1:0]              bf_head_valid_q;
    logic [NUM_CHANNELS-1:0][DATA_W-1:0]  bf_head_data_q;
    logic [NUM_CHANNELS-1:0]              bf_pop;
    logic [NUM_CHANNELS-1:0]              hd_oh;

    generate
    for (gc = 0; gc < NUM_CHANNELS; gc++) begin : g_beats
        localparam int unsigned HC_I  = gc;
        localparam logic [CH_W-1:0] HC_ID = HC_I[CH_W-1:0];

        logic bf_full_q;
        logic [$clog2(BF_DEPTH+1)-1:0] unused_bf_size_q;
        logic [$clog2(BF_DEPTH+1):0]   unused_bf_pushes_q;

        fifo_ram #(
            .WIDTH (DATA_W),
            .DEPTH (BF_DEPTH)
        ) u_beats (
            .clk          (clk),
            .rst_n        (rst_n),
            .push         (ch_readdatavalid[gc]),
            .push_data    (ch_readdata[gc]),
            .head_valid_q (bf_head_valid_q[gc]),
            .head_data_q  (bf_head_data_q[gc]),
            .full_q       (bf_full_q),
            .size_q       (unused_bf_size_q),
            .pushes_q     (unused_bf_pushes_q),
            .pop          (bf_pop[gc]),
            .stall        (1'b0)
        );

        logic unused_bf_sink;
        assign unused_bf_sink = bf_full_q && (|unused_bf_size_q)
                                && (|unused_bf_pushes_q);

        assign hd_oh[gc] = (tk_head_data_q == HC_ID);
    end
    endgenerate

    // The presenter takes one beat per cycle from the head ticket's channel.
    // Upstream never refuses (Avalon has no response-side backpressure), so
    // there is no wait state and no cross-channel dependency: cut-through is
    // simply "the head channel has a beat".
    logic pres_take;
    assign bf_pop    = {NUM_CHANNELS{tk_head_valid_q}} & hd_oh & bf_head_valid_q;
    assign pres_take = |bf_pop;

    logic [DATA_W-1:0] pres_data;
    always_comb begin
        pres_data = '0;
        for (int unsigned i = 0; i < NUM_CHANNELS; i++) begin
            if (bf_pop[i]) begin
                pres_data = pres_data | bf_head_data_q[i];
            end
        end
    end

    logic              pres_valid_q;
    logic [DATA_W-1:0] pres_data_q;
    logic [BEAT_W-1:0] pres_beat_q;

    // The ticket retires with its read's last beat, which is also what makes
    // "ticket FIFO empty" imply "every returned beat has been presented".
    assign tk_pop = pres_take && (pres_beat_q == BEAT_LAST);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pres_valid_q <= 1'b0;
            pres_beat_q  <= '0;
        end else begin
            pres_valid_q <= pres_take;
            if (pres_take) begin
                pres_beat_q <= (pres_beat_q == BEAT_LAST) ? '0
                                                         : pres_beat_q + BEAT_ONE;
            end
        end
    end

    // no-reset: pres_data_q is only consumed when pres_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (pres_take) begin
            pres_data_q <= pres_data;
        end
    end

    assign up_readdatavalid = pres_valid_q;
    assign up_readdata      = pres_data_q;

    // =====================================================================
    // Outstanding posted writes
    // =====================================================================
    logic wr_admit;
    assign wr_admit = bh_admit && bh_write && (up_beat_q == '0);

    // Completion pulses may coincide across channels, so the decrement is a
    // popcount. The guard above keeps MAX_OUTSTANDING_WR >= NUM_CHANNELS, so
    // the sum is representable in the counter's own width.
    logic [WR_CNT_W-1:0] wr_dec;
    always_comb begin
        wr_dec = '0;
        for (int unsigned i = 0; i < NUM_CHANNELS; i++) begin
            if (ch_wr_complete[i]) begin
                wr_dec = wr_dec + WR_ONE;
            end
        end
    end

    // Same-cycle increment and decrement compose in the staged next value.
    // The true count never leaves [0, MAX_OUTSTANDING_WR] — the gate bounds it
    // above and the by-construction legality above bounds it below — so the
    // modular arithmetic is exact.
    logic [WR_CNT_W-1:0] wr_out_d;
    always_comb begin
        wr_out_d = wr_out_q - wr_dec;
        if (wr_admit) begin
            wr_out_d = wr_out_d + WR_ONE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wr_out_q <= '0;
        end else begin
            wr_out_q <= wr_out_d;
        end
    end

    // =====================================================================
    // The drain observable (I4) — combinational over registered state only
    // =====================================================================
    assign idle = !in_valid_q && (sk_valid_q == '0) && !tk_head_valid_q
                  && (wr_out_q == '0) && !pres_valid_q && (up_beat_q == '0);

endmodule
