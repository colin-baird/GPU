// mem_bus_wrapper_mut — DELIBERATELY BROKEN copies of
// rtl/core/mem_bus_wrapper.sv, selected by a compile-time define. TB-only: this
// file is never in a synthesis or lint file list, and the module name differs
// from the real unit's so the two can never be confused for one another.
//
// WHY THIS EXISTS. A verification suite that passes proves nothing until a
// wrong implementation is shown to fail it. Each mutation below breaks exactly
// one clause of the §5.6.1 contract, and each is registered as an expect-fail
// CTest naming the directed scenario that must catch it.
//
// Outside the mutation points the body is the unit's, CHARACTER FOR CHARACTER,
// and with no define set it is behaviorally the unit — which the no-define
// baseline CTest and rtl/tb/mutant_drift_guard.py both check.
//
// Each mutation is written as `ifdef MUT_NAME / <broken> / `else / <original,
// verbatim> / `endif. The guard refuses any other shape.
//
//   MUT_STALL_WRITE_ONLY  req_stall covers write bursts only, so a read command
//                         still on the bus reports the engine free and a second
//                         request is captured on top of it.
//   MUT_ACK_AT_FIRST_BEAT The ack is synthesized at the burst's FIRST accepted
//                         beat instead of its last, releasing the L1's
//                         write-through set pin three beats before the data has
//                         reached the port.
//   MUT_RESP_EVERY_BEAT   The response register fires on every readdatavalid
//                         beat rather than on the fourth, so a line is
//                         presented four times and three of them carry a
//                         partly-assembled payload.
//   MUT_RESP_LEAD_ONE     Reassembly completes one beat early: the response
//                         lands after the THIRD beat, with the fourth beat's
//                         data missing and the beat counter re-based.
//   MUT_ID_AT_ISSUE       The response echoes the most recently ISSUED id
//                         instead of the pending queue's head, which is
//                         indistinguishable from correct whenever at most one
//                         read is outstanding.
//   MUT_ADDR_LIVE         The Avalon address is driven from the live client
//                         input rather than the captured command, so a burst in
//                         flight follows whatever the client presents next.
//   MUT_BEAT_STATIC       Every write beat carries the line's FIRST 256-bit
//                         slice; the burst shape, the beat count and the ack
//                         timing are all untouched.

module mem_bus_wrapper_mut (
    input  logic                            clk,
    input  logic                            rst_n,

    // SM-side request in (REGISTERED forward: producer's flop outputs).
    input  logic                            req_valid_q,
    input  logic                            req_write_q,
    input  logic [lsu_pkg::ADDR_W-1:0]      req_addr_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]    req_id_q,     // reads only
    input  logic [lsu_pkg::LINE_W-1:0]      req_wdata_q,  // writes only

    // Backward control out (COMBINATIONAL: producer = this wrapper,
    // consumer = the SM-side transport; asserted = blocking).
    output logic                            req_stall,

    // SM-side read response out (REGISTERED forward, guaranteed-accept).
    output logic                            resp_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]    resp_id_q,
    output logic [lsu_pkg::LINE_W-1:0]      resp_data_q,

    // SM-side write ack out (REGISTERED forward, guaranteed-accept; one
    // single-cycle pulse per accepted write burst).
    output logic                            writeack_valid_q,

    // Avalon-MM master (the f2h_sdram bidirectional port, §5.6.1).
    output logic                            avl_read,
    output logic                            avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]      avl_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0] avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]    avl_byteenable,
    input  logic                            avl_waitrequest,
    input  logic                            avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]  avl_readdata
);

    localparam int unsigned LINE_W     = lsu_pkg::LINE_W;
    localparam int unsigned AVL_W      = lsu_pkg::AVL_DATA_W;
    localparam int unsigned BEATS      = lsu_pkg::LINE_BEATS;
    localparam int unsigned BEAT_W     = $clog2(BEATS);
    localparam int unsigned ID_W       = lsu_pkg::MEM_ID_W;
    localparam int unsigned MAX_READS  = lsu_pkg::MAX_READ_IDS;
    localparam int unsigned BC_W       = lsu_pkg::BURSTCOUNT_W;

    // Width-pinned constants in the fifo_reg idiom: apostrophe casts are
    // outside the frontend-intersection subset (rtl_coding_standard.md
    // § The subset is pinned empirically), so parameters are part-selected.
    localparam int unsigned BEATS_M1 = BEATS - 1;
    localparam logic [BEAT_W-1:0] BEAT_ONE  = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0] BEAT_LAST = BEATS_M1[BEAT_W-1:0];
    localparam logic [BC_W-1:0]   BC_BEATS  = BEATS[BC_W-1:0];

    typedef enum logic [1:0] {
        MBW_IDLE,
        MBW_READ,   // one burst-read command held until accepted
        MBW_WRITE   // BEATS write beats, each held until accepted
    } mbw_state_e;

    // -----------------------------------------------------------------
    // Request engine
    // -----------------------------------------------------------------
    mbw_state_e                 state_q;
    logic [BEAT_W-1:0]          wr_beat_q;

    logic                       cmd_accept;   // this cycle's command beat is taken
    logic                       rd_issued;    // read command accepted this cycle
    logic                       wr_last_beat; // final write beat accepted this cycle

`ifdef MUT_STALL_WRITE_ONLY
    assign req_stall    = (state_q == MBW_WRITE);
`else
    assign req_stall    = (state_q != MBW_IDLE);
`endif
    assign cmd_accept   = !avl_waitrequest;
    assign rd_issued    = (state_q == MBW_READ) && cmd_accept;
`ifdef MUT_ACK_AT_FIRST_BEAT
    assign wr_last_beat = (state_q == MBW_WRITE) && cmd_accept
                          && (wr_beat_q == '0);
`else
    assign wr_last_beat = (state_q == MBW_WRITE) && cmd_accept
                          && (wr_beat_q == BEAT_LAST);
`endif

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q   <= MBW_IDLE;
            wr_beat_q <= '0;
        end else begin
            case (state_q)
                MBW_IDLE: begin
                    wr_beat_q <= '0;
                    if (req_valid_q) begin
                        state_q <= req_write_q ? MBW_WRITE : MBW_READ;
                    end
                end
                MBW_READ: begin
                    if (cmd_accept) begin
                        state_q <= MBW_IDLE;
                    end
                end
                MBW_WRITE: begin
                    if (cmd_accept) begin
                        if (wr_beat_q == BEAT_LAST) begin
                            state_q <= MBW_IDLE;
                        end else begin
                            wr_beat_q <= wr_beat_q + BEAT_ONE;
                        end
                    end
                end
                default: state_q <= MBW_IDLE;
            endcase
        end
    end

    // The captured operand record. addr/write are consumed by the Avalon
    // command outputs; wdata by the beat mux; id by the pending queue push.
    // no-reset: cmd_addr_q / cmd_wdata_q / cmd_id_q are only consumed while
    // state_q (reset) is in MBW_READ / MBW_WRITE, which is only reachable
    // through the capturing accept.
    logic [lsu_pkg::ADDR_W-1:0] cmd_addr_q;
    logic [ID_W-1:0]            cmd_id_q;
    logic [LINE_W-1:0]          cmd_wdata_q;

    always_ff @(posedge clk) begin
        if ((state_q == MBW_IDLE) && req_valid_q) begin
            cmd_addr_q  <= req_addr_q;
            cmd_id_q    <= req_id_q;
            cmd_wdata_q <= req_wdata_q;
        end
    end

    // Avalon command outputs: pure functions of state that advances only on
    // !avl_waitrequest, satisfying the hold-while-stalled rule structurally.
    assign avl_read       = (state_q == MBW_READ);
    assign avl_write      = (state_q == MBW_WRITE);
`ifdef MUT_ADDR_LIVE
    assign avl_address    = req_addr_q;
`else
    assign avl_address    = cmd_addr_q;
`endif
    assign avl_burstcount = BC_BEATS;
    assign avl_byteenable = '1;
`ifdef MUT_BEAT_STATIC
    assign avl_writedata  = cmd_wdata_q[0 +: AVL_W];
`else
    assign avl_writedata  = cmd_wdata_q[wr_beat_q*AVL_W +: AVL_W];
`endif

    // -----------------------------------------------------------------
    // Write-ack synthesis (§5.6.1 adopted rule: final-beat acceptance)
    // -----------------------------------------------------------------
    // A single-cycle pulse per burst; pulses cannot pile up because a burst
    // takes at least BEATS+1 cycles end to end, so no counter or queue.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            writeack_valid_q <= 1'b0;
        end else begin
            writeack_valid_q <= wr_last_beat;
        end
    end

    // -----------------------------------------------------------------
    // Pending-read-id queue (in-order returns, §5.6.1)
    // -----------------------------------------------------------------
    logic             pend_head_valid_q;
    logic [ID_W-1:0]  pend_head_id_q;
    logic             pend_full_q;
    logic             rd_last_beat;

    // Unread occupancy outputs; the queue's legality is by construction
    // (header note: ids are unique, so occupancy <= MAX_READS).
    logic [$clog2(MAX_READS+1)-1:0] unused_pend_size_q;
    logic [$clog2(MAX_READS+1):0]   unused_pend_pushes_q;

    fifo_reg #(
        .WIDTH (ID_W),
        .DEPTH (MAX_READS)
    ) u_pend_ids (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (rd_issued),
        .push_data    (cmd_id_q),
        .head_valid_q (pend_head_valid_q),
        .head_data_q  (pend_head_id_q),
        .full_q       (pend_full_q),
        .size_q       (unused_pend_size_q),
        .pushes_q     (unused_pend_pushes_q),
        .pop          (rd_last_beat),
        .stall        (1'b0)
    );

    logic unused_pend_sink;
    assign unused_pend_sink = pend_full_q && pend_head_valid_q
                              && (|unused_pend_size_q) && (|unused_pend_pushes_q);

    // -----------------------------------------------------------------
    // Read-return reassembly
    // -----------------------------------------------------------------
    // Beats of the oldest outstanding line arrive in order (possibly with
    // gaps, possibly interleaved with an ongoing write burst — the return
    // path is independent of the request engine). Beats 0..BEATS-2
    // accumulate in rd_asm_q; the final beat completes the line combined
    // with the accumulator, so the response registers load once per line.
    logic [BEAT_W-1:0]          rd_beat_q;
    logic [LINE_W-AVL_W-1:0]    rd_asm_q;

`ifdef MUT_RESP_LEAD_ONE
    assign rd_last_beat = avl_readdatavalid && (rd_beat_q == BEAT_LAST - BEAT_ONE);
`else
    assign rd_last_beat = avl_readdatavalid && (rd_beat_q == BEAT_LAST);
`endif

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_beat_q    <= '0;
            resp_valid_q <= 1'b0;
        end else begin
`ifdef MUT_RESP_EVERY_BEAT
            resp_valid_q <= avl_readdatavalid;
`else
            resp_valid_q <= rd_last_beat;
`endif
            if (avl_readdatavalid) begin
                rd_beat_q <= rd_last_beat ? '0 : rd_beat_q + BEAT_ONE;
            end
        end
    end

    // no-reset: rd_asm_q is only consumed through resp_data_q, whose
    // consumer is gated by resp_valid_q (reset); a slice is always written
    // before the beat counter can pass it.
    always_ff @(posedge clk) begin
        if (avl_readdatavalid && !rd_last_beat) begin
            rd_asm_q[rd_beat_q*AVL_W +: AVL_W] <= avl_readdata;
        end
    end

    // no-reset: resp_data_q / resp_id_q are only consumed when resp_valid_q
    // (reset) is set.
    always_ff @(posedge clk) begin
        if (rd_last_beat) begin
            resp_data_q <= {avl_readdata, rd_asm_q};
`ifdef MUT_ID_AT_ISSUE
            resp_id_q   <= cmd_id_q;
`else
            resp_id_q   <= pend_head_id_q;
`endif
        end
    end

endmodule
