// mem_bus_wrapper — the SM-side ↔ Avalon-MM protocol wrapper for external
// memory (spec §5.6 signal table, §5.6.1 f2h_sdram attach contract). The one
// module that speaks the bus protocol: swapping it (e.g. to AXI4) leaves
// every SM-internal module untouched.
//
// NO SIM COUNTERPART. The C++ simulator's backends chunk lines internally
// (spec §5.6 "Simulator memory backends"); nothing in the timing model
// mirrors this module, so its L2/L3 reference is the documented §5.6.1
// contract itself, exercised by the TB's Avalon slave model — the same
// posture as an rtl/prim/ wrapper's artifact-4 semantics.
//
// WHAT IT DOES. One request engine, serialized (the Avalon-MM protocol on
// this port cannot post read and write transactions concurrently — TRM
// table 12-15 note): a write request plays as one LINE_BEATS-beat burst of
// AVL_DATA_W, full byte enables (the L1 write-through path is whole-line by
// construction, §5.3.2); a read request is one burst-read command whose id
// is pushed into an in-order pending queue. Read data returns on
// readdatavalid strictly in issue order (§5.6.1: the MPFE restores per-port
// order), so response reassembly is beat-counting against the queue's head —
// no tag matching. Write acks are synthesized at the burst's final-beat
// acceptance (§5.6.1 adopted rule): same-port overlapping-address ordering
// makes the ack safe for the L1's write-ack line pin the moment the command
// is accepted.
//
// CHANNEL CONTRACTS (timing_discipline.md classification in the port list):
//   - req_*: REGISTERED forward from the producer; combinational backward
//     req_stall (asserted = blocking, the standard polarity; the spec table's
//     mem_req_ready is its complement). A stalled producer holds the request.
//   - resp_* / writeack_valid_q: REGISTERED forward, GUARANTEED-ACCEPT — no
//     backward wire exists, matching the sim contract (responses land in
//     consumer-side queues sized to the architectural in-flight ceilings:
//     MAX_READ_IDS reads, and write acks are drained unconditionally at one
//     per cycle, §5.3.3). Generation rates make both safe at the source:
//     read responses complete at most one line per LINE_BEATS readdatavalid
//     cycles, and write acks fire at most once per LINE_BEATS+1-cycle burst,
//     so back-to-back pulses cannot collide with an undrained predecessor.
//   - avl_*: the f2h_sdram Avalon-MM port (§5.6.1). Command outputs are
//     functions of registered state that only advances on !avl_waitrequest,
//     so they hold stable across stalled cycles as the Avalon spec requires.
//
// POWER-OF-CONSTRUCTION LEGALITIES (unguarded, like fifo_reg's):
//   - req_addr_q is LINE_BYTES-aligned (low 7 bits zero) — the L1/transport
//     side only produces line addresses.
//   - At most MAX_READ_IDS reads outstanding (ids are unique by §5.3.4), so
//     the pending-id queue cannot overflow and readdatavalid never arrives
//     with an empty queue.
module mem_bus_wrapper (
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

    assign req_stall    = (state_q != MBW_IDLE);
    assign cmd_accept   = !avl_waitrequest;
    assign rd_issued    = (state_q == MBW_READ) && cmd_accept;
    assign wr_last_beat = (state_q == MBW_WRITE) && cmd_accept
                          && (wr_beat_q == BEAT_LAST);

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
    assign avl_address    = cmd_addr_q;
    assign avl_burstcount = BC_BEATS;
    assign avl_byteenable = '1;
    assign avl_writedata  = cmd_wdata_q[wr_beat_q*AVL_W +: AVL_W];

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

    assign rd_last_beat = avl_readdatavalid && (rd_beat_q == BEAT_LAST);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_beat_q    <= '0;
            resp_valid_q <= 1'b0;
        end else begin
            resp_valid_q <= rd_last_beat;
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
            resp_id_q   <= pend_head_id_q;
        end
    end

endmodule
