// mem_bus_wrapper — the SM's external-memory protocol wrapper: the transport's line requests in,
// the §5.6.1 Avalon-MM master out. The one module that speaks the bus protocol, so swapping the
// protocol replaces only this file.
//
// Spec: §5.6 (signal table), §5.6.1 (the attach contract and its RTL note: per-beat byte
// enables, in-order returns, posted writes, one port).
// No sim counterpart: the simulator's backends chunk lines themselves (§5.6 "Simulator memory
// backends"); the unit reference is the §5.6.1 contract, exercised by the TB's Avalon slave.
// On the multi-SM tree the master face feeds `mem_port_link` and `mem_port_splitter` (§6.8).
//
// Ports:
//   req_*          REGISTERED forward in. A write request carries one beat of its burst.
//   req_stall      COMBINATIONAL backward: no new request is captured this cycle.
//   wr_beat_taken  COMBINATIONAL backward: the presented write beat was accepted this cycle.
//   resp_*         REGISTERED forward, guaranteed-accept: one beat per presentation.
//   avl_*          the Avalon-MM master; every command output holds while avl_waitrequest.
//
// Invariants:
//   1. One request engine: avl_read and avl_write are never asserted together (§5.6.1).
//   2. Every write is a LINE_BEATS-beat burst, each beat carrying its own byte enables; an
//      untouched beat is fully masked (§5.6.1).
//   3. All of the SM's external traffic, reads and writes, leaves through this one port: §5.4's
//      same-address ordering rests on within-port ordering (§5.6.1).
//   4. Returns arrive in issue order (§5.6.1), so a beat is attributed by counting against the
//      pending-id queue's head; no tag matching.
//   5. No line is assembled here: each beat is presented on its own and the consumer (the L1
//      fill staging, §5.3.1) stores it.
//   6. Writes are posted: no write response is synthesized (§5.6.1).
//   7. Command outputs are functions of state that advances only on !avl_waitrequest.
//
// By construction, unguarded:
//   - req_addr_q is LINE_BYTES-aligned.
//   - A write producer holds req_valid_q, req_addr_q and the presented beat from the cycle the
//     burst is captured until its final beat is accepted.
//   - At most MAX_READ_IDS reads are outstanding (ids are unique, §5.3.4), so the pending-id
//     queue never overflows and readdatavalid never arrives with it empty.
module mem_bus_wrapper (
    input  logic                            clk,
    input  logic                            rst_n,

    // SM-side request in (REGISTERED forward: producer's flop outputs).
    // On a write, req_wdata_q / req_wbe_q carry ONE BEAT of the burst.
    input  logic                            req_valid_q,
    input  logic                            req_write_q,
    input  logic [lsu_pkg::ADDR_W-1:0]      req_addr_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]    req_id_q,     // reads only
    input  logic [lsu_pkg::AVL_DATA_W-1:0]  req_wdata_q,  // writes only
    input  logic [lsu_pkg::AVL_BE_W-1:0]    req_wbe_q,    // writes only

    // COMBINATIONAL backward to the transport: no new request is captured.
    output logic                            req_stall,

    // COMBINATIONAL backward to the transport: the presented write beat was
    // accepted on the bus this cycle, so the producer may advance.
    output logic                            wr_beat_taken,

    // SM-side read response out (REGISTERED forward, guaranteed-accept: the
    // consumer's storage holds MAX_READ_IDS reads of LINE_BEATS beats). One beat
    // per presentation; `resp_beat_idx_q` names its position, and a read's beats
    // come in ascending index order under one id.
    output logic                            resp_beat_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]    resp_id_q,
    output logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] resp_beat_idx_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  resp_data_q,

    // Avalon-MM master (§5.6.1).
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

    assign req_stall     = (state_q != MBW_IDLE);
    assign cmd_accept    = !avl_waitrequest;
    assign rd_issued     = (state_q == MBW_READ) && cmd_accept;
    assign wr_beat_taken = (state_q == MBW_WRITE) && cmd_accept;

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

    // The captured command header: addr drives the Avalon command, id the
    // pending-queue push. The write payload is not captured; the producer
    // holds the burst and presents one beat at a time.
    // no-reset: cmd_addr_q / cmd_id_q are only consumed while state_q (reset)
    // is in MBW_READ / MBW_WRITE, which is only reachable through the
    // capturing accept.
    logic [lsu_pkg::ADDR_W-1:0] cmd_addr_q;
    logic [ID_W-1:0]            cmd_id_q;

    always_ff @(posedge clk) begin
        if ((state_q == MBW_IDLE) && req_valid_q) begin
            cmd_addr_q <= req_addr_q;
            cmd_id_q   <= req_id_q;
        end
    end

    // Write data and enables come off the producer's beat register and are
    // qualified by MBW_WRITE: the producer may reload that register while a
    // held READ command sits on the bus, and an unqualified pass-through would
    // break the hold rule. Outside MBW_WRITE they park at zero / all-ones.
    assign avl_read       = (state_q == MBW_READ);
    assign avl_write      = (state_q == MBW_WRITE);
    assign avl_address    = cmd_addr_q;
    assign avl_burstcount = BC_BEATS;
    assign avl_writedata  = (state_q == MBW_WRITE) ? req_wdata_q : '0;
    assign avl_byteenable = (state_q == MBW_WRITE) ? req_wbe_q : '1;

    // -----------------------------------------------------------------
    // Pending-read-id queue (in-order returns, §5.6.1)
    // -----------------------------------------------------------------
    logic             pend_head_valid_q;
    logic [ID_W-1:0]  pend_head_id_q;
    logic             pend_full_q;
    logic             rd_last_beat;

    // Unread occupancy outputs; ids are unique, so occupancy <= MAX_READS by
    // construction.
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
    // Read-return beat presentation
    // -----------------------------------------------------------------
    // Beats of the oldest outstanding read arrive in order, possibly with gaps
    // and during a write burst (the return path is independent of the request
    // engine). The beat counter names each beat's position and, at BEAT_LAST,
    // retires the pending id.
    logic [BEAT_W-1:0]          rd_beat_q;

    assign rd_last_beat = avl_readdatavalid && (rd_beat_q == BEAT_LAST);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_beat_q         <= '0;
            resp_beat_valid_q <= 1'b0;
        end else begin
            resp_beat_valid_q <= avl_readdatavalid;
            if (avl_readdatavalid) begin
                rd_beat_q <= rd_last_beat ? '0 : rd_beat_q + BEAT_ONE;
            end
        end
    end

    // no-reset: the beat payload is only consumed when resp_beat_valid_q
    // (reset) is set, and every presented beat loads it in full. The id comes
    // off the pending queue's head, which is popped by the LAST beat and so
    // still names this line on every beat of it.
    always_ff @(posedge clk) begin
        if (avl_readdatavalid) begin
            resp_data_q     <= avl_readdata;
            resp_id_q       <= pend_head_id_q;
            resp_beat_idx_q <= rd_beat_q;
        end
    end

endmodule
