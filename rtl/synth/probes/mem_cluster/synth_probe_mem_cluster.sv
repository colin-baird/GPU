// synth_probe_mem_cluster — standalone fit-assertion top for lsu_mem_cluster,
// the composed external-memory path: lsu_mem_if (the SM-side transport, spec
// §5.3.3 / §5.3.4 / §5.6) driving mem_bus_wrapper (the Avalon-MM protocol
// wrapper, §5.6.1). The composition is the probe unit because neither half is
// worth a fit alone — the wrapper is a 3-state FSM plus a 12x4 FIFO, the
// transport is queues and a mux — while together they carry the two structures
// that can actually cost something on this device.
//
// RESOURCES ARE A RULE-2 ASSERTION, not the question. **M10K == 0** and
// **DSP == 0**: every storage structure on this path is deliberately fabric
// flops — five `fifo_reg` queues (the widest being the write queue at
// 4 x 1,152 b, holding the masked store records) plus that queue's
// head-compacted line-address field and the two 256-bit beat registers of the
// read-return path. NOT ONE of them
// instantiates an `rtl/prim/` wrapper, so any M10K in this report is storage
// the fitter inferred behind the design's back — the P13 verdict-sidecar
// failure class, and here the shapes at risk are the `fifo_reg` entry arrays,
// whose one-hot-enabled shift is exactly what an MLAB/M10K inference likes to
// swallow at depth. If the write queue DOES want to be a block RAM, that is a
// finding worth having explicitly (it would mean re-pointing that one queue at
// `fifo_ram`), not something to discover implicitly.
//
// THE TIMING QUESTION — three candidate cones, in the order they are expected
// to matter:
//
//   1. THE WRITE-QUEUE SHIFT. `fifo_reg` compacts at the head: a pop shifts
//      every entry down one slot, which at WIDTH 1,056 and DEPTH 4 is ~4.2 K
//      2:1 muxes steered by one insertion one-hot and one pop enable. One logic
//      level, fan-out- and routing-dominated — the shape `fifo_reg`'s `EN_REPL`
//      knob exists for (it is left at 1 here deliberately: the point of the
//      first fit is to learn whether this instance needs it).
//   2. THE BEAT PRESENTER'S SOURCE MUX. `req_wdata_q` / `req_wbe_q` load a
//      4:1 select of {256 b data, 32 b enables} slices out of the 1,152-bit
//      write-queue head, indexed by the transport's beat counter, and the
//      wrapper drives the Avalon pins straight off those flops — so the mux is
//      a flop-to-flop path here and the pin path is zero-logic.
//   3. THE READ-ORDERING SCREEN. WRITE_Q_DEPTH line-address equalities of 25
//      bits each plus the write slot's, OR-reduced into the arbiter's two-term
//      priority and from there into the command register's enables. Shallow,
//      but it sits in the same cone as the arbitration it qualifies.
//
// If the period lands on (1), the remedy is `EN_REPL` at the write-queue
// instance (flop-neutral, schedule-invariant). If on (2), the remedy is a
// registered arbitration decision — a schedule change, and therefore a
// divergence to register against the sim before taking it.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the P9/P10/P14/P15 lessons.
//
//   - THE STIMULUS DECODE IS REGISTERED. Every DUT input is a bare slice of one
//     shift register, with ZERO logic between the flop and the DUT pin. The two
//     exceptions are the pop wires, each ANDed with its own queue's valid: that
//     is the `fifo_reg` pop legality (a pop while empty is undefined behavior)
//     and, more to the point, it is the real consumer's shape — a client's pop
//     term is always qualified by the head it is popping.
//   - THE STIMULUS MUST BE DISTINCT BITS. The 1,024-bit write payload is the
//     widest thing on the path; a replicated or constant payload would collapse
//     the write queue's shift, the command mux and the burst beat mux at once —
//     every structure this probe exists to measure. The register is therefore
//     sized to the address/id/control fields plus a full line, with the
//     payload taken as the TOP 1,024-bit window and the Avalon read-return
//     word as a second, differently-aligned window (the P15 idiom: the two feed
//     disjoint cones — the payload feeds the write path, the return feeds the
//     wrapper's assembly register — so a shared register collapses nothing).
//   - NO ID-UNIQUENESS MODEL. The transport's never-stall legality (§5.3.4:
//     at most MAX_READ_IDS reads live at once) is a property of the DATA the
//     client presents, not of the circuit, so the probe does not model it. A
//     violation would corrupt a simulation; it changes no gate here.
//   - THE COMBINATIONAL OUTPUTS GET ZERO-LOGIC CAPTURE FLOPS. `wr_req_stall`,
//     `rd_slot_staged`, `transport_idle` and the whole Avalon command group
//     terminate in registers with nothing in between, so STA sees them without
//     a fold tree hanging off the path being measured.
//   - THE OUTPUT FOLD IS PIPELINED, in 128-bit partials. A single 1,024-input
//     XOR is ~10 LUT levels of pure harness artifact — the failure mode that
//     cost P9 two fits.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_mem_cluster (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned ADDR_W = lsu_pkg::ADDR_W;      // 32
    localparam int unsigned ID_W   = lsu_pkg::MEM_ID_W;    // 4
    localparam int unsigned LINE_W = lsu_pkg::LINE_W;      // 1024
    localparam int unsigned AVL_W  = lsu_pkg::AVL_DATA_W;  // 256
    localparam int unsigned BE_W   = lsu_pkg::AVL_BE_W;    // 32
    localparam int unsigned BC_W   = lsu_pkg::BURSTCOUNT_W;  // 11
    localparam int unsigned BEAT_W = $clog2(lsu_pkg::LINE_BEATS);  // 2

    // Field placement inside the stimulus register. Addresses, id and the six
    // control bits occupy the low window; the write payload is the top
    // 1,024-bit window; the Avalon read word is a second window overlapping
    // both (see the header).
    localparam int unsigned RD_ADDR_LSB = 0;
    localparam int unsigned WR_ADDR_LSB = RD_ADDR_LSB + ADDR_W;   // 32
    localparam int unsigned ID_LSB      = WR_ADDR_LSB + ADDR_W;   // 64
    localparam int unsigned CTL_LSB     = ID_LSB + ID_W;          // 68
    localparam int unsigned CTL_W       = 4;
    localparam int unsigned BE_LINE_W   = LINE_W / 8;             // 128
    localparam int unsigned BE_LSB      = CTL_LSB + CTL_W;        // 72
    localparam int unsigned STIM_W      = BE_LSB + BE_LINE_W + LINE_W;  // 1224
    localparam int unsigned RDATA_LSB   = 137;  // the second window

    // Partial folds of 128 bits each over the wide buses.
    localparam int unsigned PART_W    = 128;
    localparam int unsigned FILL_PARTS = AVL_W / PART_W;   // 2
    localparam int unsigned WD_PARTS   = AVL_W / PART_W;   // 2
    // The captured Avalon command group: read, write, address, burstcount,
    // byteenable.
    localparam int unsigned CMD_CAP_W = 2 + ADDR_W + BC_W + BE_W;  // 77

    // ---- stimulus ---------------------------------------------------------
    logic [STIM_W-1:0] stim_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stim_q <= '0;
        end else begin
            stim_q <= {stim_q[STIM_W-2:0], din};
        end
    end

    // ---- DUT --------------------------------------------------------------
    logic                rd_slot_staged;
    logic                wr_req_stall;
    logic                rd_resp_valid_q;
    logic [ID_W-1:0]     rd_resp_id_q;
    logic [ADDR_W-1:0]   rd_resp_addr_q;
    logic                fill_beat_valid_q;
    logic [ID_W-1:0]     fill_beat_id_q;
    logic [BEAT_W-1:0]   fill_beat_idx_q;
    logic [AVL_W-1:0]    fill_beat_data_q;

    logic                avl_read;
    logic                avl_write;
    logic [ADDR_W-1:0]   avl_address;
    logic [BC_W-1:0]     avl_burstcount;
    logic [AVL_W-1:0]    avl_writedata;
    logic [BE_W-1:0]     avl_byteenable;
    logic                transport_idle;

    // The one legality gate, a single AND: a pop is qualified by its head.
    logic rd_resp_pop;
    assign rd_resp_pop = stim_q[CTL_LSB+2] && rd_resp_valid_q;

    lsu_mem_cluster u_cluster (
        .clk               (clk),
        .rst_n             (rst_n),
        .rd_req_valid_q    (stim_q[CTL_LSB]),
        .rd_req_addr_q     (stim_q[RD_ADDR_LSB +: ADDR_W]),
        .rd_req_id_q       (stim_q[ID_LSB +: ID_W]),
        .rd_slot_staged    (rd_slot_staged),
        .wr_req_valid_q    (stim_q[CTL_LSB+1]),
        .wr_req_addr_q     (stim_q[WR_ADDR_LSB +: ADDR_W]),
        .wr_req_data_q     (stim_q[STIM_W-1 -: LINE_W]),
        .wr_req_be_q       (stim_q[BE_LSB +: BE_LINE_W]),
        .wr_req_stall      (wr_req_stall),
        .rd_resp_valid_q   (rd_resp_valid_q),
        .rd_resp_id_q      (rd_resp_id_q),
        .rd_resp_addr_q    (rd_resp_addr_q),
        .rd_resp_pop       (rd_resp_pop),
        .fill_beat_valid_q (fill_beat_valid_q),
        .fill_beat_id_q    (fill_beat_id_q),
        .fill_beat_idx_q   (fill_beat_idx_q),
        .fill_beat_data_q  (fill_beat_data_q),
        .avl_read          (avl_read),
        .avl_write         (avl_write),
        .avl_address       (avl_address),
        .avl_burstcount    (avl_burstcount),
        .avl_writedata     (avl_writedata),
        .avl_byteenable    (avl_byteenable),
        .avl_waitrequest   (stim_q[CTL_LSB+2]),
        .avl_readdatavalid (stim_q[CTL_LSB+3]),
        .avl_readdata      (stim_q[RDATA_LSB +: AVL_W]),
        .transport_idle    (transport_idle)
    );

    // ---- output capture + fold --------------------------------------------
    // Stage 1a: zero-logic capture of everything that leaves the design
    // combinationally.
    logic [CMD_CAP_W-1:0] cap_cmd_q;
    logic [AVL_W-1:0]     cap_wdata_q;
    logic [2:0]           cap_bwd_q;

    // Stage 1b: partial folds over the registered outputs.
    logic [FILL_PARTS-1:0] fold_fill_q;
    logic                  fold_meta_q;

    // Stage 2: folds over the captures, then one combine flop.
    logic [WD_PARTS-1:0] fold_wdata_q;
    logic                fold_cmd_q;
    logic                fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cap_cmd_q    <= '0;
            cap_wdata_q  <= '0;
            cap_bwd_q    <= '0;
            fold_fill_q  <= '0;
            fold_meta_q  <= 1'b0;
            fold_wdata_q <= '0;
            fold_cmd_q   <= 1'b0;
            fold_q       <= 1'b0;
        end else begin
            cap_cmd_q   <= {avl_read, avl_write, avl_address, avl_burstcount,
                            avl_byteenable};
            cap_wdata_q <= avl_writedata;
            cap_bwd_q   <= {rd_slot_staged, wr_req_stall, transport_idle};
            for (int unsigned k = 0; k < FILL_PARTS; k++) begin
                fold_fill_q[k] <= ^fill_beat_data_q[k*PART_W +: PART_W];
            end
            fold_meta_q <= ^{rd_resp_valid_q, rd_resp_id_q, rd_resp_addr_q,
                             fill_beat_valid_q, fill_beat_id_q,
                             fill_beat_idx_q};
            for (int unsigned k = 0; k < WD_PARTS; k++) begin
                fold_wdata_q[k] <= ^cap_wdata_q[k*PART_W +: PART_W];
            end
            fold_cmd_q <= ^cap_cmd_q;
            fold_q     <= (^fold_fill_q) ^ fold_meta_q ^ (^fold_wdata_q)
                          ^ fold_cmd_q ^ (^cap_bwd_q);
        end
    end

    assign dout = fold_q;

endmodule
