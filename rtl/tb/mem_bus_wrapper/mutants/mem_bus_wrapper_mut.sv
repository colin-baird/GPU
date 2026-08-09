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
//   MUT_ADDR_LIVE         The Avalon address is driven from the live client
//                         input rather than the captured command, so a command
//                         in flight follows whatever the client presents next.
//                         Shares a killing scenario with MUT_STALL_WRITE_ONLY:
//                         both defects are only observable on a cycle a SECOND
//                         request is presented while the first command is still
//                         on the bus, which is the one thing that scenario
//                         does.
//   MUT_WDATA_UNQUALIFIED The write data passes through unqualified by the
//                         engine's state, so the producer reloading its beat
//                         register — which it may do the cycle a write is taken
//                         — moves `avl_writedata` under a READ command the
//                         slave is still refusing, breaking the Avalon hold
//                         rule. The burst itself is untouched; only a cycle
//                         belonging to a different command is corrupted.
//   MUT_BE_ALL_ONES       Every write beat drives full byte enables instead of
//                         the presented record's own mask. The burst shape, the
//                         beat count, the addresses and the data are all
//                         untouched — a written-around store miss simply writes
//                         bytes its lanes never named, which is the §5.3 policy
//                         silently undone.
//   MUT_BEAT_TAKEN_IGNORES_STALL
//                         The combinational-backward beat wire drops its
//                         `!waitrequest` term, so it reports an acceptance on a
//                         cycle the slave REFUSED the beat. The producer above
//                         advances its beat pointer through the refusal and the
//                         beat is lost; on a quiescent bus the two forms are
//                         indistinguishable, which is why the storm scenario is
//                         its only killer.
//   MUT_RESP_LINE_ONLY    The response register fires only on a line's LAST
//                         beat rather than on every one, so three quarters of
//                         every fetched line are never presented at all.
//   MUT_RESP_LEAD_ONE     The line retires one beat early: the pending id is
//                         popped and the beat counter re-based at the THIRD
//                         beat, so beat indices run 0,1,2,0,... and every line
//                         after the first carries the wrong id.
//   MUT_ID_AT_ISSUE       The response echoes the most recently ISSUED id
//                         instead of the pending queue's head, which is
//                         indistinguishable from correct whenever at most one
//                         read is outstanding.
//
// RETIRED with the write-around adoption: MUT_ACK_AT_FIRST_BEAT (the wrapper
// synthesizes no write completion — Avalon-MM posts writes, §5.6.1, so the
// clause it broke no longer exists) and MUT_BEAT_STATIC, whose target clause —
// the write burst's beat-select mux — lives in `lsu_mem_if`'s head-hold
// presenter, and whose arm lives with it (tb/lsu_mem_if/mutants/).

module mem_bus_wrapper_mut (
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

    // Backward control out (COMBINATIONAL: producer = this wrapper,
    // consumer = the SM-side transport; asserted = blocking, i.e. no new
    // request may be captured this cycle).
    output logic                            req_stall,

    // Backward control out (COMBINATIONAL: producer = this wrapper,
    // consumer = the SM-side transport; asserted = the presented write beat
    // was accepted on the bus this cycle, so the producer may advance).
    output logic                            wr_beat_taken,

    // SM-side read response out (REGISTERED forward, guaranteed-accept). ONE
    // BEAT per presentation: `resp_beat_idx_q` names the beat's quarter of the
    // line, and the LINE_BEATS beats of one read are presented in ascending
    // index order under one id (§5.6.1 in-order returns).
    output logic                            resp_beat_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]    resp_id_q,
    output logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] resp_beat_idx_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  resp_data_q,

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

`ifdef MUT_STALL_WRITE_ONLY
    assign req_stall     = (state_q == MBW_WRITE);
`else
    assign req_stall     = (state_q != MBW_IDLE);
`endif
    assign cmd_accept    = !avl_waitrequest;
    assign rd_issued     = (state_q == MBW_READ) && cmd_accept;
`ifdef MUT_BEAT_TAKEN_IGNORES_STALL
    assign wr_beat_taken = (state_q == MBW_WRITE);
`else
    assign wr_beat_taken = (state_q == MBW_WRITE) && cmd_accept;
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

    // The captured command header. addr/write are consumed by the Avalon
    // command outputs; id by the pending queue push. THE WRITE PAYLOAD IS NOT
    // CAPTURED — the producer holds the burst and presents one beat at a time,
    // which is what keeps a whole line from being registered twice.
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

    // Avalon command outputs: pure functions of state that advances only on
    // !avl_waitrequest, satisfying the hold-while-stalled rule structurally.
    // The write beat and its enables come straight off the producer's beat
    // register, which advances on the same acceptance — and BOTH are
    // state-qualified: the producer may reload its beat register while a held
    // READ command sits on the bus (a write taken behind a stalled read), and
    // an unqualified pass-through would change `avl_writedata` under the hold
    // rule. Outside MBW_WRITE the data lane parks at zero and the enables at
    // all-ones, both constants.
    assign avl_read       = (state_q == MBW_READ);
    assign avl_write      = (state_q == MBW_WRITE);
`ifdef MUT_ADDR_LIVE
    assign avl_address    = req_addr_q;
`else
    assign avl_address    = cmd_addr_q;
`endif
    assign avl_burstcount = BC_BEATS;
`ifdef MUT_WDATA_UNQUALIFIED
    assign avl_writedata  = req_wdata_q;
`else
    assign avl_writedata  = (state_q == MBW_WRITE) ? req_wdata_q : '0;
`endif
`ifdef MUT_BE_ALL_ONES
    assign avl_byteenable = '1;
`else
    assign avl_byteenable = (state_q == MBW_WRITE) ? req_wbe_q : '1;
`endif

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
    // Read-return beat presentation
    // -----------------------------------------------------------------
    // Beats of the oldest outstanding line arrive in order (possibly with
    // gaps, possibly interleaved with an ongoing write burst — the return
    // path is independent of the request engine). The beat counter is the
    // whole attribution mechanism: it names the beat's quarter and, at
    // BEAT_LAST, retires the pending id. Nothing accumulates.
    logic [BEAT_W-1:0]          rd_beat_q;

`ifdef MUT_RESP_LEAD_ONE
    localparam int unsigned BEATS_M2 = BEATS - 2;
    localparam logic [BEAT_W-1:0] BEAT_EARLY = BEATS_M2[BEAT_W-1:0];
    assign rd_last_beat = avl_readdatavalid && (rd_beat_q == BEAT_EARLY);
`else
    assign rd_last_beat = avl_readdatavalid && (rd_beat_q == BEAT_LAST);
`endif

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_beat_q         <= '0;
            resp_beat_valid_q <= 1'b0;
        end else begin
`ifdef MUT_RESP_LINE_ONLY
            resp_beat_valid_q <= rd_last_beat;
`else
            resp_beat_valid_q <= avl_readdatavalid;
`endif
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
`ifdef MUT_ID_AT_ISSUE
            resp_id_q       <= cmd_id_q;
`else
            resp_id_q       <= pend_head_id_q;
`endif
            resp_beat_idx_q <= rd_beat_q;
        end
    end

endmodule
