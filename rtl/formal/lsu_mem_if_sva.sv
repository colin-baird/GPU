// lsu_mem_if_sva — bound-in checker for lsu_mem_if (rtl/formal: never
// synthesized; attached by lsu_mem_if_bind.sv, which is added only to the
// Verilated TB sources and to future SymbiYosys file lists).
//
// DIVISION OF LABOUR. Absolute cycle counts — how many cycles a completion
// takes, what the port's sustained periods are — belong to the directed suite
// (tb/lsu_mem_if/) and to the L3 lockstep's calibration probes. What lives here
// is the family of claims that are INVARIANTS of every cycle of every
// stimulus:
//
//   * `wr_req_stall` IS the write queue at capacity, and a request refused by
//     it is neither taken nor lost — the occupancy is re-derived here from the
//     handshakes alone and compared against the wire;
//   * the wrapper-face command register is HELD while the wrapper stalls (no
//     preemption of a command in flight, which is also what makes the Avalon
//     hold rule satisfiable above it), and its reload obeys READS STRICTLY OVER
//     WRITES whenever both queues have a head;
//   * the read path never overflows the structures §5.3.4's id ceiling sizes it
//     to — the by-construction legality that justifies having no backward wire
//     on the read slot at all;
//   * the response metadata head is the OLDEST completion, carrying the id the
//     bus returned paired with the address that read was ISSUED with (two
//     independent shadow queues, so a transport that paired against the live
//     command register instead diverges as soon as two reads are in flight),
//     and an unpopped head is stable;
//   * the fill channel is a SINGLE-CYCLE presentation, exactly one per bus
//     response, so a client that captures on the presenting cycle can never see
//     a line twice or miss one;
//   * the write-ack head is the oldest un-acked issued write's line address.
//
// The checker reads no internal state: every shadow below is derived from the
// two port faces. a_* are ASSUMPTIONS on the drivers (the client contract and
// the §5.3.4 ceiling the unit's header declares by construction); p_* are the
// unit's obligations; c_* are reachability covers.
module lsu_mem_if_sva (
    input logic                          clk,
    input logic                          rst_n,

    input logic                          rd_req_valid_q,
    input logic [lsu_pkg::ADDR_W-1:0]    rd_req_addr_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]  rd_req_id_q,
    input logic                          rd_slot_staged,

    input logic                          wr_req_valid_q,
    input logic [lsu_pkg::ADDR_W-1:0]    wr_req_addr_q,
    input logic                          wr_req_stall,

    input logic                          rd_resp_valid_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]  rd_resp_id_q,
    input logic [lsu_pkg::ADDR_W-1:0]    rd_resp_addr_q,
    input logic                          rd_resp_pop,

    input logic                          fill_data_valid_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]  fill_data_id_q,

    input logic                          wr_ack_valid_q,
    input logic [lsu_pkg::ADDR_W-1:0]    wr_ack_addr_q,
    input logic                          wr_ack_pop,

    input logic                          req_valid_q,
    input logic                          req_write_q,
    input logic [lsu_pkg::ADDR_W-1:0]    req_addr_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]  req_id_q,
    input logic                          req_stall,

    input logic                          resp_valid_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]  resp_id_q,
    input logic                          writeack_valid_q
);

    localparam int unsigned ADDR_W    = lsu_pkg::ADDR_W;
    localparam int unsigned ID_W      = lsu_pkg::MEM_ID_W;
    localparam int unsigned MAX_READS = lsu_pkg::MAX_READ_IDS;
    localparam int unsigned WR_DEPTH  = lsu_pkg::WRITE_Q_DEPTH;
    localparam int unsigned RD_CNT_W  = $clog2(MAX_READS + 1);
    localparam int unsigned WR_CNT_W  = $clog2(WR_DEPTH + 1);
    localparam int unsigned LINE_LSB  = $clog2(lsu_pkg::LINE_BYTES);

    localparam logic [RD_CNT_W-1:0] RD_ONE = {{(RD_CNT_W-1){1'b0}}, 1'b1};
    localparam logic [WR_CNT_W-1:0] WR_ONE = {{(WR_CNT_W-1){1'b0}}, 1'b1};
    localparam logic [RD_CNT_W-1:0] RD_MAX = MAX_READS[RD_CNT_W-1:0];
    localparam logic [WR_CNT_W-1:0] WR_MAX = WR_DEPTH[WR_CNT_W-1:0];

    // Array-index widths: the occupancy counters are one bit wider than an
    // index (they count to the depth INCLUSIVE), so every array select takes
    // the low bits, which the slot arithmetic keeps in range.
    localparam int unsigned RD_IDX_W = $clog2(MAX_READS);
    localparam int unsigned WR_IDX_W = $clog2(WR_DEPTH);

    // ---- handshakes ---------------------------------------------------------
    logic cmd_taken;
    logic rd_taken;
    logic wr_taken;
    logic req_free;
    assign cmd_taken = req_valid_q && !req_stall;
    assign rd_taken  = cmd_taken && !req_write_q;
    assign wr_taken  = cmd_taken && req_write_q;
    // The command register is free to reload when it is empty or when the
    // wrapper is taking what it holds this cycle -- the arbiter's own window.
    assign req_free  = !req_valid_q || !req_stall;

    // ---- shadow request queues ---------------------------------------------
    // Occupancy as the queue HEADS see it: registered, so "a head is available
    // this cycle" is exactly "the shadow is non-empty this cycle" — the
    // show-ahead queues' own visibility rule.
    logic [ID_W-1:0]     sh_rdq_id_q   [MAX_READS];
    logic [ADDR_W-1:0]   sh_rdq_addr_q [MAX_READS];
    logic [ADDR_W-1:0]   sh_wrq_addr_q [WR_DEPTH];
    logic [RD_CNT_W-1:0] sh_rdq_q;
    logic [WR_CNT_W-1:0] sh_wrq_q;
    logic                wr_push;
    assign wr_push = wr_req_valid_q && !wr_req_stall;

    // The queues are popped by the ARBITER, not by the wrapper: a head leaves
    // when the command register reloads, one cycle before the wrapper can take
    // what it loaded.
    logic rd_avail;
    logic wr_avail;
    logic rd_take;
    logic wr_take;
    assign rd_avail = (sh_rdq_q != '0);
    assign wr_avail = (sh_wrq_q != '0);
    assign rd_take  = req_free && rd_avail;
    assign wr_take  = req_free && !rd_avail && wr_avail;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_rdq_q <= '0;
            sh_wrq_q <= '0;
        end else begin
            case ({rd_req_valid_q, rd_take})
                2'b10:   sh_rdq_q <= sh_rdq_q + RD_ONE;
                2'b01:   sh_rdq_q <= sh_rdq_q - RD_ONE;
                default: sh_rdq_q <= sh_rdq_q;
            endcase
            case ({wr_push, wr_take})
                2'b10:   sh_wrq_q <= sh_wrq_q + WR_ONE;
                2'b01:   sh_wrq_q <= sh_wrq_q - WR_ONE;
                default: sh_wrq_q <= sh_wrq_q;
            endcase
        end
    end

    logic [RD_CNT_W-1:0] sh_rdq_slot;
    logic [WR_CNT_W-1:0] sh_wrq_slot;
    assign sh_rdq_slot = rd_take ? (sh_rdq_q - RD_ONE) : sh_rdq_q;
    assign sh_wrq_slot = wr_take ? (sh_wrq_q - WR_ONE) : sh_wrq_q;

    always_ff @(posedge clk) begin
        if (rd_take) begin
            for (int i = 0; i < int'(MAX_READS) - 1; i++) begin
                sh_rdq_id_q[i]   <= sh_rdq_id_q[i + 1];
                sh_rdq_addr_q[i] <= sh_rdq_addr_q[i + 1];
            end
        end
        if (rd_req_valid_q && (sh_rdq_slot < RD_MAX)) begin
            sh_rdq_id_q[sh_rdq_slot[RD_IDX_W-1:0]]   <= rd_req_id_q;
            sh_rdq_addr_q[sh_rdq_slot[RD_IDX_W-1:0]] <= rd_req_addr_q;
        end
        if (wr_take) begin
            for (int i = 0; i < int'(WR_DEPTH) - 1; i++) begin
                sh_wrq_addr_q[i] <= sh_wrq_addr_q[i + 1];
            end
        end
        if (wr_push && (sh_wrq_slot < WR_MAX)) begin
            sh_wrq_addr_q[sh_wrq_slot[WR_IDX_W-1:0]] <= wr_req_addr_q;
        end
    end

    // What the command register must hold on the cycle after a take: the
    // payload of the queue head the arbiter chose.
    logic              sh_exp_rd_q;
    logic              sh_exp_wr_q;
    logic [ADDR_W-1:0] sh_exp_addr_q;
    logic [ID_W-1:0]   sh_exp_id_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_exp_rd_q <= 1'b0;
            sh_exp_wr_q <= 1'b0;
        end else begin
            sh_exp_rd_q <= rd_take;
            sh_exp_wr_q <= wr_take;
        end
    end

    always_ff @(posedge clk) begin
        if (rd_take) begin
            sh_exp_addr_q <= sh_rdq_addr_q[0];
            sh_exp_id_q   <= sh_rdq_id_q[0];
        end else if (wr_take) begin
            sh_exp_addr_q <= sh_wrq_addr_q[0];
        end
    end

    // ---- shadow issued-address queues (the in-order pairing, §5.6.1) -------
    logic [ADDR_W-1:0]   sh_rd_iss_q [MAX_READS];
    logic [RD_CNT_W-1:0] sh_rd_iss_cnt_q;
    logic [RD_CNT_W-1:0] sh_rd_iss_slot;
    assign sh_rd_iss_slot = resp_valid_q ? (sh_rd_iss_cnt_q - RD_ONE)
                                         : sh_rd_iss_cnt_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_rd_iss_cnt_q <= '0;
        end else begin
            case ({rd_taken, resp_valid_q})
                2'b10:   sh_rd_iss_cnt_q <= sh_rd_iss_cnt_q + RD_ONE;
                2'b01:   sh_rd_iss_cnt_q <= sh_rd_iss_cnt_q - RD_ONE;
                default: sh_rd_iss_cnt_q <= sh_rd_iss_cnt_q;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (resp_valid_q) begin
            for (int i = 0; i < int'(MAX_READS) - 1; i++) begin
                sh_rd_iss_q[i] <= sh_rd_iss_q[i + 1];
            end
        end
        if (rd_taken && (sh_rd_iss_slot < RD_MAX)) begin
            sh_rd_iss_q[sh_rd_iss_slot[RD_IDX_W-1:0]] <= req_addr_q;
        end
    end

    logic [ADDR_W-1:0]   sh_wr_iss_q [WR_DEPTH];
    logic [WR_CNT_W-1:0] sh_wr_iss_cnt_q;
    logic [WR_CNT_W-1:0] sh_wr_iss_slot;
    assign sh_wr_iss_slot = writeack_valid_q ? (sh_wr_iss_cnt_q - WR_ONE)
                                             : sh_wr_iss_cnt_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_wr_iss_cnt_q <= '0;
        end else begin
            case ({wr_taken, writeack_valid_q})
                2'b10:   sh_wr_iss_cnt_q <= sh_wr_iss_cnt_q + WR_ONE;
                2'b01:   sh_wr_iss_cnt_q <= sh_wr_iss_cnt_q - WR_ONE;
                default: sh_wr_iss_cnt_q <= sh_wr_iss_cnt_q;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (writeack_valid_q) begin
            for (int i = 0; i < int'(WR_DEPTH) - 1; i++) begin
                sh_wr_iss_q[i] <= sh_wr_iss_q[i + 1];
            end
        end
        if (wr_taken && (sh_wr_iss_slot < WR_MAX)) begin
            sh_wr_iss_q[sh_wr_iss_slot[WR_IDX_W-1:0]] <= req_addr_q;
        end
    end

    // ---- shadow completion queues (what the client face must present) ------
    logic [ID_W-1:0]     sh_meta_id_q   [MAX_READS];
    logic [ADDR_W-1:0]   sh_meta_addr_q [MAX_READS];
    logic [RD_CNT_W-1:0] sh_meta_cnt_q;
    logic [RD_CNT_W-1:0] sh_meta_slot;
    assign sh_meta_slot = rd_resp_pop ? (sh_meta_cnt_q - RD_ONE) : sh_meta_cnt_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_meta_cnt_q <= '0;
        end else begin
            case ({resp_valid_q, rd_resp_pop})
                2'b10:   sh_meta_cnt_q <= sh_meta_cnt_q + RD_ONE;
                2'b01:   sh_meta_cnt_q <= sh_meta_cnt_q - RD_ONE;
                default: sh_meta_cnt_q <= sh_meta_cnt_q;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (rd_resp_pop) begin
            for (int i = 0; i < int'(MAX_READS) - 1; i++) begin
                sh_meta_id_q[i]   <= sh_meta_id_q[i + 1];
                sh_meta_addr_q[i] <= sh_meta_addr_q[i + 1];
            end
        end
        if (resp_valid_q && (sh_meta_slot < RD_MAX)) begin
            sh_meta_id_q[sh_meta_slot[RD_IDX_W-1:0]]   <= resp_id_q;
            sh_meta_addr_q[sh_meta_slot[RD_IDX_W-1:0]] <= sh_rd_iss_q[0];
        end
    end

    logic [ADDR_W-1:0]   sh_ack_q [WR_DEPTH];
    logic [WR_CNT_W-1:0] sh_ack_cnt_q;
    logic [WR_CNT_W-1:0] sh_ack_slot;
    assign sh_ack_slot = wr_ack_pop ? (sh_ack_cnt_q - WR_ONE) : sh_ack_cnt_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_ack_cnt_q <= '0;
        end else begin
            case ({writeack_valid_q, wr_ack_pop})
                2'b10:   sh_ack_cnt_q <= sh_ack_cnt_q + WR_ONE;
                2'b01:   sh_ack_cnt_q <= sh_ack_cnt_q - WR_ONE;
                default: sh_ack_cnt_q <= sh_ack_cnt_q;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (wr_ack_pop) begin
            for (int i = 0; i < int'(WR_DEPTH) - 1; i++) begin
                sh_ack_q[i] <= sh_ack_q[i + 1];
            end
        end
        if (writeack_valid_q && (sh_ack_slot < WR_MAX)) begin
            sh_ack_q[sh_ack_slot[WR_IDX_W-1:0]] <= sh_wr_iss_q[0];
        end
    end

    // -----------------------------------------------------------------------
    // Assumptions on the drivers
    // -----------------------------------------------------------------------

    // Clients present whole-line addresses only.
    a_rd_line_aligned: assume property (@(posedge clk) disable iff (!rst_n)
        rd_req_valid_q |-> (rd_req_addr_q[LINE_LSB-1:0] == '0));
    a_wr_line_aligned: assume property (@(posedge clk) disable iff (!rst_n)
        wr_req_valid_q |-> (wr_req_addr_q[LINE_LSB-1:0] == '0));

    // A write refused by the stall is HELD unchanged (the client contract that
    // makes "refused, not dropped" meaningful).
    a_write_held_under_stall: assume property (@(posedge clk)
        disable iff (!rst_n)
        (wr_req_valid_q && wr_req_stall) |=>
            (wr_req_valid_q && $stable(wr_req_addr_q)));

    // The `fifo_reg` pop contract, carried through to both client queues.
    a_meta_pop_legal: assume property (@(posedge clk) disable iff (!rst_n)
        rd_resp_pop |-> rd_resp_valid_q);
    a_ack_pop_legal: assume property (@(posedge clk) disable iff (!rst_n)
        wr_ack_pop |-> wr_ack_valid_q);

    // §5.3.4's id uniqueness: at most MAX_READ_IDS reads live at once, which is
    // the ceiling every read-path structure is sized to exactly.
    // The sum is widened: three RD_CNT_W-bit operands can reach 3*(2**RD_CNT_W-1),
    // and a context-determined RD_CNT_W-bit sum would wrap and satisfy the bound
    // vacuously.
    a_reads_bounded: assume property (@(posedge clk) disable iff (!rst_n)
        (int'(sh_rdq_q) + int'(sh_rd_iss_cnt_q) + int'(sh_meta_cnt_q))
            <= int'(RD_MAX));

    // The wrapper's own contract, seen from this side: a response and an ack
    // arrive only for commands this transport handed over.
    a_resp_owes_read: assume property (@(posedge clk) disable iff (!rst_n)
        resp_valid_q |-> (sh_rd_iss_cnt_q != '0));
    a_ack_owes_write: assume property (@(posedge clk) disable iff (!rst_n)
        writeack_valid_q |-> (sh_wr_iss_cnt_q != '0));

    a_no_x_inputs: assume property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({rd_req_valid_q, wr_req_valid_q, rd_resp_pop, wr_ack_pop,
                     req_stall, resp_valid_q, writeack_valid_q}));

    // -----------------------------------------------------------------------
    // The unit's obligations
    // -----------------------------------------------------------------------

    // ---- the two backward edges --------------------------------------------
    // The §5.3.4 peek is the slot's own claim, combinationally.
    p_slot_staged: assert property (@(posedge clk) disable iff (!rst_n)
        rd_slot_staged == rd_req_valid_q);
    // `wr_req_stall` IS the write queue's full_q — an equality, so a stall that
    // never asserts and one that asserts early are the same failure.
    p_stall_is_full: assert property (@(posedge clk) disable iff (!rst_n)
        wr_req_stall == (sh_wrq_q == WR_MAX));
    // The read path has NO backward wire, so its legality is that the queue it
    // pushes into is never full: the by-construction claim, asserted.
    p_read_queue_never_full: assert property (@(posedge clk)
        disable iff (!rst_n)
        sh_rdq_q <= RD_MAX);

    // ---- the wrapper-face command register ---------------------------------
    // Held unchanged while the wrapper stalls: no preemption, no loss, and the
    // precondition of the Avalon hold rule one level up.
    p_command_held: assert property (@(posedge clk) disable iff (!rst_n)
        (req_valid_q && req_stall) |=>
            (req_valid_q && $stable(req_write_q) && $stable(req_addr_q) &&
             $stable(req_id_q)));
    // READS STRICTLY OVER WRITES, stated as the three exhaustive cases of a
    // free command register.
    p_read_priority: assert property (@(posedge clk) disable iff (!rst_n)
        (req_free && rd_avail) |=> (req_valid_q && !req_write_q));
    p_write_when_no_read: assert property (@(posedge clk) disable iff (!rst_n)
        (req_free && !rd_avail && wr_avail) |=> (req_valid_q && req_write_q));
    p_idle_when_empty: assert property (@(posedge clk) disable iff (!rst_n)
        (req_free && !rd_avail && !wr_avail) |=> !req_valid_q);
    // ...and the command the register reloaded with is the chosen queue's HEAD,
    // payload and all: a transport that reordered its own request queues would
    // still satisfy the priority rule above.
    p_read_command_payload: assert property (@(posedge clk)
        disable iff (!rst_n)
        sh_exp_rd_q |-> (req_valid_q && !req_write_q &&
                         (req_addr_q == sh_exp_addr_q) &&
                         (req_id_q == sh_exp_id_q)));
    p_write_command_payload: assert property (@(posedge clk)
        disable iff (!rst_n)
        sh_exp_wr_q |-> (req_valid_q && req_write_q &&
                         (req_addr_q == sh_exp_addr_q)));

    // ---- the read-response metadata channel --------------------------------
    // The head is the oldest completion, carrying the id the bus returned and
    // the address that read was ISSUED with.
    p_meta_valid: assert property (@(posedge clk) disable iff (!rst_n)
        rd_resp_valid_q == (sh_meta_cnt_q != '0));
    p_meta_head: assert property (@(posedge clk) disable iff (!rst_n)
        rd_resp_valid_q |-> ((rd_resp_id_q == sh_meta_id_q[0]) &&
                             (rd_resp_addr_q == sh_meta_addr_q[0])));
    // Show-ahead with a pop at leisure: an unpopped head does not move.
    p_meta_head_stable: assert property (@(posedge clk) disable iff (!rst_n)
        (rd_resp_valid_q && !rd_resp_pop) |=>
            (rd_resp_valid_q && $stable(rd_resp_id_q) &&
             $stable(rd_resp_addr_q)));

    // ---- the fill-data channel ---------------------------------------------
    // A SINGLE-CYCLE presentation, exactly one per bus response, carrying that
    // response's id: the claim that lets the 1,024-bit payload skip the queue.
    p_fill_is_response: assert property (@(posedge clk) disable iff (!rst_n)
        fill_data_valid_q == $past(resp_valid_q));
    p_fill_id: assert property (@(posedge clk) disable iff (!rst_n)
        fill_data_valid_q |-> (fill_data_id_q == $past(resp_id_q)));

    // ---- the write-ack channel ---------------------------------------------
    p_ack_valid: assert property (@(posedge clk) disable iff (!rst_n)
        wr_ack_valid_q == (sh_ack_cnt_q != '0));
    p_ack_head: assert property (@(posedge clk) disable iff (!rst_n)
        wr_ack_valid_q |-> (wr_ack_addr_q == sh_ack_q[0]));
    p_ack_head_stable: assert property (@(posedge clk) disable iff (!rst_n)
        (wr_ack_valid_q && !wr_ack_pop) |=>
            (wr_ack_valid_q && $stable(wr_ack_addr_q)));

    // ---- X-discipline -------------------------------------------------------
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({rd_slot_staged, wr_req_stall, rd_resp_valid_q,
                     fill_data_valid_q, wr_ack_valid_q, req_valid_q}));
    p_req_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        req_valid_q |-> !$isunknown({req_write_q, req_addr_q}));
    p_meta_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        rd_resp_valid_q |-> !$isunknown({rd_resp_id_q, rd_resp_addr_q}));
    p_ack_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        wr_ack_valid_q |-> !$isunknown(wr_ack_addr_q));

    // -----------------------------------------------------------------------
    // Reachability covers — what the stimulus that ran actually visited
    // -----------------------------------------------------------------------
    c_write_queue_full: cover property (@(posedge clk) disable iff (!rst_n)
        wr_req_stall);
    // Genuine contention: both queues have a head and the command register is
    // free on the same cycle, which is the only cycle the priority rule means
    // anything.
    c_arbitration_contention: cover property (@(posedge clk)
        disable iff (!rst_n)
        req_free && rd_avail && wr_avail);
    // The read path at its architectural ceiling.
    c_all_ids_outstanding: cover property (@(posedge clk) disable iff (!rst_n)
        (int'(sh_rdq_q) + int'(sh_rd_iss_cnt_q) + int'(sh_meta_cnt_q))
            == int'(RD_MAX));
    // A metadata head left standing while the data channel presents another
    // line: the metadata/data split doing the thing it exists for.
    c_split_diverged: cover property (@(posedge clk) disable iff (!rst_n)
        rd_resp_valid_q && !rd_resp_pop && fill_data_valid_q);
    // Both completion channels live on one cycle.
    c_meta_and_ack: cover property (@(posedge clk) disable iff (!rst_n)
        rd_resp_valid_q && wr_ack_valid_q);
    // A read taken while writes were queued behind it.
    c_read_overtakes: cover property (@(posedge clk) disable iff (!rst_n)
        rd_taken && wr_avail);

endmodule
