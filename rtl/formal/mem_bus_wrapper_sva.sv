// mem_bus_wrapper_sva — bound-in checker for mem_bus_wrapper (rtl/formal: never
// synthesized; attached by mem_bus_wrapper_bind.sv, which is added only to the
// Verilated TB sources and to future SymbiYosys file lists).
//
// DIVISION OF LABOUR. WHICH CYCLE a completion lands on relative to the bus
// events that caused it is an equality, and the directed suite
// (tb/mem_bus_wrapper/) states it against absolute recorded cycles. What lives
// here is the family of claims that are INVARIANTS — true of EVERY cycle of
// every stimulus, including input spaces no directed scenario reaches:
//
//   * `req_stall` IS the engine presenting a command, combinationally: the
//     wrapper's `state_q != IDLE` restated at the ports as
//     `req_stall == (avl_read || avl_write)`, which is what makes a request
//     offered under stall refused rather than silently queued;
//   * the §5.6.1 command face: read and write never concurrent, burstcount and
//     byte enables fixed for every command beat, and every command output held
//     unchanged across a cycle `waitrequest` refused (the Avalon hold rule);
//   * a write burst is exactly LINE_BEATS ACCEPTED beats at ONE address and is
//     never abandoned part-way, and the ack is the final beat's acceptance
//     delayed by exactly one cycle — never the command, never an earlier beat;
//   * a read response is the FOURTH readdatavalid beat delayed by exactly one
//     cycle (beat counting, not a latency), carrying the id of the OLDEST
//     unreturned read command — the §5.6.1 in-order-return contract restated
//     as an independent shadow queue;
//   * both completion channels respect the rates that make them
//     guaranteed-accept: at most one line per LINE_BEATS cycles, at most one
//     ack per LINE_BEATS + 1.
//
// The checker reads no internal state. Its shadows — the captured command
// record, the write/read beat counters and the pending-id queue — are derived
// from the two port faces alone, so this is an independent statement of the
// contract rather than a transcription of the implementation.
//
// a_* are ASSUMPTIONS on the drivers (the interface legality the unit's header
// declares by construction and deliberately leaves unguarded); p_* are the
// unit's obligations; c_* are reachability covers, including ones that prove
// the stalled-command and full-queue corners were actually reached.
module mem_bus_wrapper_sva (
    input logic                             clk,
    input logic                             rst_n,

    input logic                             req_valid_q,
    input logic                             req_write_q,
    input logic [lsu_pkg::ADDR_W-1:0]       req_addr_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]     req_id_q,
    input logic                             req_stall,

    input logic                             resp_valid_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]     resp_id_q,
    input logic                             writeack_valid_q,

    input logic                             avl_read,
    input logic                             avl_write,
    input logic [lsu_pkg::ADDR_W-1:0]       avl_address,
    input logic [lsu_pkg::BURSTCOUNT_W-1:0] avl_burstcount,
    input logic [lsu_pkg::AVL_DATA_W-1:0]   avl_writedata,
    input logic [lsu_pkg::AVL_BE_W-1:0]     avl_byteenable,
    input logic                             avl_waitrequest,
    input logic                             avl_readdatavalid
);

    localparam int unsigned BEATS     = lsu_pkg::LINE_BEATS;
    localparam int unsigned BEAT_W    = $clog2(BEATS);
    localparam int unsigned ID_W      = lsu_pkg::MEM_ID_W;
    localparam int unsigned MAX_READS = lsu_pkg::MAX_READ_IDS;
    localparam int unsigned CNT_W     = $clog2(MAX_READS + 1);
    localparam int unsigned BC_W      = lsu_pkg::BURSTCOUNT_W;
    localparam int unsigned LINE_LSB  = $clog2(lsu_pkg::LINE_BYTES);

    localparam int unsigned BEATS_M1_I = BEATS - 1;
    localparam logic [BEAT_W-1:0] BEAT_ONE  = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0] BEAT_LAST = BEATS_M1_I[BEAT_W-1:0];
    localparam logic [BC_W-1:0]   BC_BEATS  = BEATS[BC_W-1:0];
    localparam logic [CNT_W-1:0]  CNT_ONE   = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0]  CNT_MAX   = MAX_READS[CNT_W-1:0];

    logic cmd_up;
    logic rd_accept;
    logic wr_accept;
    assign cmd_up     = avl_read || avl_write;
    assign rd_accept  = avl_read && !avl_waitrequest;
    assign wr_accept  = avl_write && !avl_waitrequest;

    // ---- shadow of the captured command ------------------------------------
    // The engine captures the client's record on the cycle it is offered while
    // idle; the checker reconstructs the same record from the client face, so
    // the address the burst must carry and the id the response must echo are
    // both known without reading a flop of the unit.
    logic                       sh_capture;
    logic [lsu_pkg::ADDR_W-1:0] sh_addr_q;
    logic [ID_W-1:0]            sh_id_q;
    assign sh_capture = req_valid_q && !req_stall;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_addr_q <= '0;
            sh_id_q   <= '0;
        end else if (sh_capture) begin
            sh_addr_q <= req_addr_q;
            sh_id_q   <= req_id_q;
        end
    end

    // ---- shadow write-burst walk -------------------------------------------
    logic [BEAT_W-1:0] sh_wbeat_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_wbeat_q <= '0;
        end else if (wr_accept) begin
            sh_wbeat_q <= (sh_wbeat_q == BEAT_LAST) ? '0
                                                    : sh_wbeat_q + BEAT_ONE;
        end
    end

    logic wr_last_accept;
    assign wr_last_accept = wr_accept && (sh_wbeat_q == BEAT_LAST);

    // ---- shadow read-return walk -------------------------------------------
    logic [BEAT_W-1:0] sh_rbeat_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_rbeat_q <= '0;
        end else if (avl_readdatavalid) begin
            sh_rbeat_q <= (sh_rbeat_q == BEAT_LAST) ? '0
                                                    : sh_rbeat_q + BEAT_ONE;
        end
    end

    logic rd_last_beat;
    assign rd_last_beat = avl_readdatavalid && (sh_rbeat_q == BEAT_LAST);

    // ---- shadow pending-id queue (the §5.6.1 in-order contract) -------------
    logic [ID_W-1:0] sh_ids_q [MAX_READS];
    logic [CNT_W-1:0] sh_cnt_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_cnt_q <= '0;
        end else begin
            case ({rd_accept, rd_last_beat})
                2'b10:   sh_cnt_q <= sh_cnt_q + CNT_ONE;
                2'b01:   sh_cnt_q <= sh_cnt_q - CNT_ONE;
                default: sh_cnt_q <= sh_cnt_q;
            endcase
        end
    end

    logic [CNT_W-1:0] sh_push_slot;
    assign sh_push_slot = rd_last_beat ? (sh_cnt_q - CNT_ONE) : sh_cnt_q;

    always_ff @(posedge clk) begin
        if (rd_last_beat) begin
            for (int i = 0; i < int'(MAX_READS) - 1; i++) begin
                sh_ids_q[i] <= sh_ids_q[i + 1];
            end
        end
        if (rd_accept && (sh_push_slot < CNT_MAX)) begin
            sh_ids_q[sh_push_slot] <= sh_id_q;
        end
    end

    // The id the response owed to the beat retiring THIS cycle must carry, and
    // the flag that says one is owed on the next cycle.
    logic            sh_resp_due_q;
    logic [ID_W-1:0] sh_resp_id_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_resp_due_q <= 1'b0;
            sh_resp_id_q  <= '0;
        end else begin
            sh_resp_due_q <= rd_last_beat;
            if (rd_last_beat) sh_resp_id_q <= sh_ids_q[0];
        end
    end

    // The ack owed on the next cycle.
    logic sh_ack_due_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_ack_due_q <= 1'b0;
        end else begin
            sh_ack_due_q <= wr_last_accept;
        end
    end

    // -----------------------------------------------------------------------
    // Assumptions on the drivers
    // -----------------------------------------------------------------------

    // The client offers whole-line addresses only (the header's
    // power-of-construction legality).
    a_req_line_aligned: assume property (@(posedge clk) disable iff (!rst_n)
        req_valid_q |-> (req_addr_q[LINE_LSB-1:0] == '0));

    // A refused request is HELD unchanged: this is the other half of the
    // REGISTERED-forward / COMBINATIONAL-backward contract, and without it a
    // wrapper that captured nothing would look identical to one that captured
    // the right thing.
    a_req_held_under_stall: assume property (@(posedge clk) disable iff (!rst_n)
        (req_valid_q && req_stall) |=>
            (req_valid_q && $stable(req_write_q) && $stable(req_addr_q) &&
             $stable(req_id_q)));

    // Returns belong to reads the wrapper issued (§5.6.1: the MPFE returns in
    // issue order, and never unbidden).
    a_return_owes_read: assume property (@(posedge clk) disable iff (!rst_n)
        avl_readdatavalid |-> (sh_cnt_q != '0));

    // §5.3.4's id uniqueness bounds the outstanding population at MAX_READ_IDS,
    // which is exactly the pending queue's depth.
    a_reads_bounded: assume property (@(posedge clk) disable iff (!rst_n)
        sh_cnt_q <= CNT_MAX);

    a_no_x_inputs: assume property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({req_valid_q, avl_waitrequest, avl_readdatavalid}));
    a_no_x_req: assume property (@(posedge clk) disable iff (!rst_n)
        req_valid_q |-> !$isunknown({req_write_q, req_addr_q, req_id_q}));

    // -----------------------------------------------------------------------
    // The unit's obligations
    // -----------------------------------------------------------------------

    // ---- the backward edge --------------------------------------------------
    // req_stall is (state != IDLE) and the command outputs are the two non-idle
    // states, so this equality is the combinational stall clause stated at the
    // ports — and it is what makes "refused, not lost" checkable at all.
    p_stall_is_command: assert property (@(posedge clk) disable iff (!rst_n)
        req_stall == cmd_up);

    // ---- the §5.6.1 command face -------------------------------------------
    p_rw_exclusive: assert property (@(posedge clk) disable iff (!rst_n)
        !(avl_read && avl_write));
    p_burst_shape: assert property (@(posedge clk) disable iff (!rst_n)
        cmd_up |-> ((avl_burstcount == BC_BEATS) && (avl_byteenable == '1)));
    // The Avalon hold rule: a refused command beat is re-presented identically.
    p_cmd_held_under_waitrequest: assert property (@(posedge clk)
        disable iff (!rst_n)
        (cmd_up && avl_waitrequest) |=>
            ($stable(avl_read) && $stable(avl_write) && $stable(avl_address) &&
             $stable(avl_burstcount) && $stable(avl_byteenable) &&
             $stable(avl_writedata)));

    // ---- the write burst ----------------------------------------------------
    // One address for the whole burst, and the address is the captured
    // command's rather than whatever the client is presenting now.
    p_write_addr_is_command: assert property (@(posedge clk)
        disable iff (!rst_n)
        avl_write |-> (avl_address == sh_addr_q));
    p_read_addr_is_command: assert property (@(posedge clk) disable iff (!rst_n)
        avl_read |-> (avl_address == sh_addr_q));
    // A burst past its first beat is never abandoned: the engine cannot idle,
    // cannot switch direction, and cannot start a second command mid-burst.
    p_burst_not_abandoned: assert property (@(posedge clk) disable iff (!rst_n)
        (sh_wbeat_q != '0) |-> avl_write);

    // ---- the write ack ------------------------------------------------------
    // The final beat's acceptance, delayed by exactly one cycle — an equality,
    // so an ack at the command, at an earlier beat, or a missing ack are all
    // the same property.
    p_ack_is_final_beat: assert property (@(posedge clk) disable iff (!rst_n)
        writeack_valid_q == sh_ack_due_q);
    // A burst takes at least LINE_BEATS + 1 cycles end to end, so acks cannot
    // pile up — the claim that lets the ack channel have no backward wire.
    p_ack_rate: assert property (@(posedge clk) disable iff (!rst_n)
        writeack_valid_q |=> !writeack_valid_q ##1 !writeack_valid_q
                             ##1 !writeack_valid_q ##1 !writeack_valid_q);

    // ---- the read response --------------------------------------------------
    // The fourth beat, delayed by exactly one cycle, and NOT a latency: the
    // antecedent is the beat count, so gaps between beats move the response
    // with them.
    p_resp_is_fourth_beat: assert property (@(posedge clk) disable iff (!rst_n)
        resp_valid_q == sh_resp_due_q);
    // In-order returns: the id is the oldest unreturned command's.
    p_resp_id_in_order: assert property (@(posedge clk) disable iff (!rst_n)
        resp_valid_q |-> (resp_id_q == sh_resp_id_q));
    // One line per LINE_BEATS readdatavalid cycles, which is what makes the
    // response channel guaranteed-accept at the source.
    p_resp_rate: assert property (@(posedge clk) disable iff (!rst_n)
        resp_valid_q |=> !resp_valid_q ##1 !resp_valid_q ##1 !resp_valid_q);

    // ---- X-discipline -------------------------------------------------------
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({req_stall, avl_read, avl_write, resp_valid_q,
                     writeack_valid_q}));
    p_cmd_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        cmd_up |-> !$isunknown({avl_address, avl_burstcount, avl_byteenable}));
    p_resp_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        resp_valid_q |-> !$isunknown(resp_id_q));

    // -----------------------------------------------------------------------
    // Reachability covers — what the stimulus that ran actually visited
    // -----------------------------------------------------------------------
    c_read_refused: cover property (@(posedge clk) disable iff (!rst_n)
        avl_read && avl_waitrequest);
    c_write_refused: cover property (@(posedge clk) disable iff (!rst_n)
        avl_write && avl_waitrequest);
    c_request_under_stall: cover property (@(posedge clk) disable iff (!rst_n)
        req_valid_q && req_stall);
    // The pending queue at its documented depth: MAX_READ_IDS reads live at
    // once, which is the boundary the queue is sized to exactly.
    c_pending_full: cover property (@(posedge clk) disable iff (!rst_n)
        sh_cnt_q == CNT_MAX);
    // A gap between beats of one line, so the beat-counting property above is
    // not the back-to-back case in disguise.
    c_beat_gap: cover property (@(posedge clk) disable iff (!rst_n)
        (avl_readdatavalid && (sh_rbeat_q != BEAT_LAST)) ##1
        (!avl_readdatavalid));
    // Both completion channels firing on one cycle.
    c_ack_and_resp: cover property (@(posedge clk) disable iff (!rst_n)
        writeack_valid_q && resp_valid_q);
    // The return channel at its ceiling: lines exactly LINE_BEATS apart.
    c_resp_back_to_back: cover property (@(posedge clk) disable iff (!rst_n)
        resp_valid_q ##1 !resp_valid_q ##1 !resp_valid_q ##1 !resp_valid_q
        ##1 resp_valid_q);

endmodule
