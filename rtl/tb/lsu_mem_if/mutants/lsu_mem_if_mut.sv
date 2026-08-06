// lsu_mem_if_mut — DELIBERATELY BROKEN copies of rtl/core/lsu_mem_if.sv,
// selected by a compile-time define. TB-only: this file is never in a synthesis
// or lint file list, and the module name differs from the real unit's so the
// two can never be confused for one another. Its composition node is
// lsu_mem_cluster_mut.sv beside it.
//
// WHY THIS EXISTS. A verification suite that passes proves nothing until a
// wrong implementation is shown to fail it. Each mutation below breaks exactly
// one clause of the transport's contract, and each is registered as an
// expect-fail CTest naming the directed scenario that must catch it.
//
// Outside the mutation points the body is the unit's, CHARACTER FOR CHARACTER,
// and with no define set it is behaviorally the unit — which the no-mutation
// baseline CTest and rtl/tb/mutant_drift_guard.py both check.
//
// Each mutation is written as `ifdef MUT_NAME / <broken> / `else / <original,
// verbatim> / `endif. The guard refuses any other shape.
//
//   MUT_WRITES_OVER_READS  The wrapper-face arbitration inverted: a queued
//                          write beats a queued read onto the single command
//                          channel, so a latency-critical miss waits behind
//                          fire-and-forget write-throughs.
//   MUT_PREEMPT_IN_FLIGHT  The command register reloads whenever a queue head
//                          is available, whether or not the wrapper has taken
//                          what it already holds — a command in flight is
//                          preempted and the Avalon hold rule is broken with
//                          it.
//   MUT_WR_PUSH_IGNORES_STALL
//                          The write queue's push is not gated by its own
//                          full_q, so a write presented while `wr_req_stall`
//                          is asserted is pushed into a full queue instead of
//                          being left with the client.
//   MUT_META_ADDR_LIVE     The response metadata carries the address of the
//                          command most recently HANDED to the wrapper instead
//                          of the head of the in-order issued-address queue:
//                          indistinguishable from correct whenever at most one
//                          read is outstanding.
//   MUT_ACK_ADDR_LIVE      The same defect on the write side: the ack carries
//                          the most recently issued write address rather than
//                          the one the returning ack retires.
//   MUT_SLOT_STAGED_LOW    The §5.3.4 read-slot peek never reports a claim, so
//                          a second read client would stage on top of the
//                          cache's own request.
//   MUT_FILL_STICKY        The single-presentation fill valid latches instead
//                          of pulsing, so the id-tagged data channel presents
//                          a line that has already been consumed.

module lsu_mem_if_mut (
    input  logic                          clk,
    input  logic                          rst_n,

    // -----------------------------------------------------------------
    // SM client face — read requests
    // -----------------------------------------------------------------
    // REGISTERED forward (the client's flop outputs). No backward wire: read
    // acceptance is unconditional (see BY-CONSTRUCTION LEGALITIES).
    input  logic                          rd_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]    rd_req_addr_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]  rd_req_id_q,

    // COMBINATIONAL backward (producer = this module, consumer = the second
    // read client of §5.3.4; asserted = the slot is claimed = blocking).
    output logic                          rd_slot_staged,

    // -----------------------------------------------------------------
    // SM client face — write requests
    // -----------------------------------------------------------------
    // REGISTERED forward. A stalled client HOLDS the request; the queue takes
    // it on the first cycle `wr_req_stall` is clear (the `wr_en && !stall`
    // AND-gate the sim's drain path writes as a stall check before staging).
    input  logic                          wr_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]    wr_req_addr_q,
    input  logic [lsu_pkg::LINE_W-1:0]    wr_req_data_q,

    // COMBINATIONAL backward (producer = this module, consumer = the write
    // client; asserted = blocking).
    output logic                          wr_req_stall,

    // -----------------------------------------------------------------
    // SM client face — read-response METADATA (queued, popped at leisure)
    // -----------------------------------------------------------------
    // REGISTERED forward, show-ahead head.
    output logic                          rd_resp_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]  rd_resp_id_q,
    output logic [lsu_pkg::ADDR_W-1:0]    rd_resp_addr_q,

    // COMBINATIONAL backward (illegal while !rd_resp_valid_q).
    input  logic                          rd_resp_pop,

    // -----------------------------------------------------------------
    // SM client face — fill DATA (single presentation, guaranteed-accept)
    // -----------------------------------------------------------------
    // REGISTERED forward, one cycle per completed line, no backward wire. The
    // client MUST capture on the presenting cycle.
    output logic                          fill_data_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]  fill_data_id_q,
    output logic [lsu_pkg::LINE_W-1:0]    fill_data_q,

    // -----------------------------------------------------------------
    // SM client face — write acks (queued, drained unconditionally)
    // -----------------------------------------------------------------
    // REGISTERED forward, show-ahead head. The payload is the line address the
    // ack retires, which §5.6 requires for the per-set outstanding-write
    // counter; the bus wrapper's ack channel is payload-free, so the pairing is
    // made here against the issued-write-address queue.
    output logic                          wr_ack_valid_q,
    output logic [lsu_pkg::ADDR_W-1:0]    wr_ack_addr_q,

    // COMBINATIONAL backward (illegal while !wr_ack_valid_q).
    input  logic                          wr_ack_pop,

    // -----------------------------------------------------------------
    // mem_bus_wrapper face — request out
    // -----------------------------------------------------------------
    // REGISTERED forward; held unchanged while `req_stall` (the wrapper's
    // hold-while-busy contract).
    output logic                          req_valid_q,
    output logic                          req_write_q,
    output logic [lsu_pkg::ADDR_W-1:0]    req_addr_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]  req_id_q,
    output logic [lsu_pkg::LINE_W-1:0]    req_wdata_q,

    // COMBINATIONAL backward (producer = the wrapper; asserted = blocking).
    input  logic                          req_stall,

    // -----------------------------------------------------------------
    // mem_bus_wrapper face — completions in
    // -----------------------------------------------------------------
    // REGISTERED forward, guaranteed-accept (the wrapper's contract; the
    // queues below are sized to the architectural ceilings that make it safe).
    input  logic                          resp_valid_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]  resp_id_q,
    input  logic [lsu_pkg::LINE_W-1:0]    resp_data_q,

    input  logic                          writeack_valid_q
);

    localparam int unsigned ADDR_W    = lsu_pkg::ADDR_W;
    localparam int unsigned ID_W      = lsu_pkg::MEM_ID_W;
    localparam int unsigned LINE_W    = lsu_pkg::LINE_W;
    localparam int unsigned MAX_READS = lsu_pkg::MAX_READ_IDS;
    localparam int unsigned WR_DEPTH  = lsu_pkg::WRITE_Q_DEPTH;

    // Record widths. Address occupies the low field of every record so a head
    // slice is a bare part-select.
    localparam int unsigned RD_REC_W = ADDR_W + ID_W;    // {id, addr}
    localparam int unsigned WR_REC_W = ADDR_W + LINE_W;  // {data, addr}

    // Occupancy-output widths, per fifo_reg's port list.
    localparam int unsigned RD_CNT_W = $clog2(MAX_READS + 1);
    localparam int unsigned WR_CNT_W = $clog2(WR_DEPTH + 1);

    // -----------------------------------------------------------------
    // Internal read request queue (never full — see the header)
    // -----------------------------------------------------------------
    logic                 rd_q_head_valid_q;
    logic [RD_REC_W-1:0]  rd_q_head_q;
    logic                 rd_q_full_q;
    logic [RD_CNT_W-1:0]  rd_q_size_q;
    logic [RD_CNT_W:0]    rd_q_pushes_q;
    logic                 rd_q_pop;

    fifo_reg #(
        .WIDTH (RD_REC_W),
        .DEPTH (MAX_READS)
    ) u_rd_q (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (rd_req_valid_q),
        .push_data    ({rd_req_id_q, rd_req_addr_q}),
        .head_valid_q (rd_q_head_valid_q),
        .head_data_q  (rd_q_head_q),
        .full_q       (rd_q_full_q),
        .size_q       (rd_q_size_q),
        .pushes_q     (rd_q_pushes_q),
        .pop          (rd_q_pop),
        .stall        (1'b0)
    );

    logic [ADDR_W-1:0] rd_q_addr;
    logic [ID_W-1:0]   rd_q_id;
    assign rd_q_addr = rd_q_head_q[ADDR_W-1:0];
    assign rd_q_id   = rd_q_head_q[ADDR_W +: ID_W];

`ifdef MUT_SLOT_STAGED_LOW
    assign rd_slot_staged = 1'b0;
`else
    assign rd_slot_staged = rd_req_valid_q;
`endif

    // -----------------------------------------------------------------
    // Internal write request queue (`wr_req_stall` is its full_q)
    // -----------------------------------------------------------------
    logic                 wr_q_head_valid_q;
    logic [WR_REC_W-1:0]  wr_q_head_q;
    logic [WR_CNT_W-1:0]  wr_q_size_q;
    logic [WR_CNT_W:0]    wr_q_pushes_q;
    logic                 wr_q_push;
    logic                 wr_q_pop;

    // The literal `wr_en && !stall` gate: a request presented while the queue
    // is full is not taken, and the client holds it.
`ifdef MUT_WR_PUSH_IGNORES_STALL
    assign wr_q_push = wr_req_valid_q;
`else
    assign wr_q_push = wr_req_valid_q && !wr_req_stall;
`endif

    fifo_reg #(
        .WIDTH (WR_REC_W),
        .DEPTH (WR_DEPTH)
    ) u_wr_q (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (wr_q_push),
        .push_data    ({wr_req_data_q, wr_req_addr_q}),
        .head_valid_q (wr_q_head_valid_q),
        .head_data_q  (wr_q_head_q),
        .full_q       (wr_req_stall),
        .size_q       (wr_q_size_q),
        .pushes_q     (wr_q_pushes_q),
        .pop          (wr_q_pop),
        .stall        (1'b0)
    );

    logic [ADDR_W-1:0] wr_q_addr;
    logic [LINE_W-1:0] wr_q_data;
    assign wr_q_addr = wr_q_head_q[ADDR_W-1:0];
    assign wr_q_data = wr_q_head_q[ADDR_W +: LINE_W];

    // -----------------------------------------------------------------
    // Wrapper-face arbitration: reads strictly over writes
    // -----------------------------------------------------------------
    // The command register is free to reload when it is empty or when the
    // wrapper is taking its current contents this cycle.
    logic req_free;
    logic take_rd;
    logic take_wr;
    logic cmd_taken;

`ifdef MUT_PREEMPT_IN_FLIGHT
    assign req_free  = 1'b1;
`else
    assign req_free  = !req_valid_q || !req_stall;
`endif
`ifdef MUT_WRITES_OVER_READS
    assign take_rd   = req_free && rd_q_head_valid_q && !wr_q_head_valid_q;
    assign take_wr   = req_free && wr_q_head_valid_q;
`else
    assign take_rd   = req_free && rd_q_head_valid_q;
    assign take_wr   = req_free && !rd_q_head_valid_q && wr_q_head_valid_q;
`endif
    assign cmd_taken = req_valid_q && !req_stall;

    assign rd_q_pop = take_rd;
    assign wr_q_pop = take_wr;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            req_valid_q <= 1'b0;
            req_write_q <= 1'b0;
        end else if (take_rd) begin
            req_valid_q <= 1'b1;
            req_write_q <= 1'b0;
        end else if (take_wr) begin
            req_valid_q <= 1'b1;
            req_write_q <= 1'b1;
        end else if (req_free) begin
            req_valid_q <= 1'b0;
        end
    end

    // no-reset: req_addr_q / req_id_q / req_wdata_q are only consumed while
    // req_valid_q (reset) is set, and each is written by the same take that
    // sets it. The read arm leaves req_wdata_q alone and the write arm leaves
    // req_id_q alone — the wrapper ignores the unused field for that direction.
    always_ff @(posedge clk) begin
        if (take_rd) begin
            req_addr_q <= rd_q_addr;
            req_id_q   <= rd_q_id;
        end else if (take_wr) begin
            req_addr_q  <= wr_q_addr;
            req_wdata_q <= wr_q_data;
        end
    end

    // -----------------------------------------------------------------
    // Issued-address pairing queues (in-order, per §5.6.1)
    // -----------------------------------------------------------------
    logic                rd_iss_head_valid_q;
    logic [ADDR_W-1:0]   rd_iss_head_q;
    logic                rd_iss_full_q;
    logic [RD_CNT_W-1:0] rd_iss_size_q;
    logic [RD_CNT_W:0]   rd_iss_pushes_q;

    fifo_reg #(
        .WIDTH (ADDR_W),
        .DEPTH (MAX_READS)
    ) u_rd_issued (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (cmd_taken && !req_write_q),
        .push_data    (req_addr_q),
        .head_valid_q (rd_iss_head_valid_q),
        .head_data_q  (rd_iss_head_q),
        .full_q       (rd_iss_full_q),
        .size_q       (rd_iss_size_q),
        .pushes_q     (rd_iss_pushes_q),
        .pop          (resp_valid_q),
        .stall        (1'b0)
    );

    logic                wr_iss_head_valid_q;
    logic [ADDR_W-1:0]   wr_iss_head_q;
    logic                wr_iss_full_q;
    logic [WR_CNT_W-1:0] wr_iss_size_q;
    logic [WR_CNT_W:0]   wr_iss_pushes_q;

    fifo_reg #(
        .WIDTH (ADDR_W),
        .DEPTH (WR_DEPTH)
    ) u_wr_issued (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (cmd_taken && req_write_q),
        .push_data    (req_addr_q),
        .head_valid_q (wr_iss_head_valid_q),
        .head_data_q  (wr_iss_head_q),
        .full_q       (wr_iss_full_q),
        .size_q       (wr_iss_size_q),
        .pushes_q     (wr_iss_pushes_q),
        .pop          (writeack_valid_q),
        .stall        (1'b0)
    );

    // -----------------------------------------------------------------
    // Read-response metadata queue + the single-presentation data forward
    // -----------------------------------------------------------------
    logic                rd_meta_full_q;
    logic [RD_CNT_W-1:0] rd_meta_size_q;
    logic [RD_CNT_W:0]   rd_meta_pushes_q;
    logic [RD_REC_W-1:0] rd_meta_head_q;

    fifo_reg #(
        .WIDTH (RD_REC_W),
        .DEPTH (MAX_READS)
    ) u_rd_meta (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (resp_valid_q),
`ifdef MUT_META_ADDR_LIVE
        .push_data    ({resp_id_q, req_addr_q}),
`else
        .push_data    ({resp_id_q, rd_iss_head_q}),
`endif
        .head_valid_q (rd_resp_valid_q),
        .head_data_q  (rd_meta_head_q),
        .full_q       (rd_meta_full_q),
        .size_q       (rd_meta_size_q),
        .pushes_q     (rd_meta_pushes_q),
        .pop          (rd_resp_pop),
        .stall        (1'b0)
    );

    assign rd_resp_addr_q = rd_meta_head_q[ADDR_W-1:0];
    assign rd_resp_id_q   = rd_meta_head_q[ADDR_W +: ID_W];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fill_data_valid_q <= 1'b0;
        end else begin
`ifdef MUT_FILL_STICKY
            fill_data_valid_q <= resp_valid_q || fill_data_valid_q;
`else
            fill_data_valid_q <= resp_valid_q;
`endif
        end
    end

    // no-reset: fill_data_q / fill_data_id_q are only consumed when
    // fill_data_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (resp_valid_q) begin
            fill_data_q    <= resp_data_q;
            fill_data_id_q <= resp_id_q;
        end
    end

    // -----------------------------------------------------------------
    // Write-ack queue (payload-free ack + the paired line address)
    // -----------------------------------------------------------------
    logic                wr_ack_full_q;
    logic [WR_CNT_W-1:0] wr_ack_size_q;
    logic [WR_CNT_W:0]   wr_ack_pushes_q;

    fifo_reg #(
        .WIDTH (ADDR_W),
        .DEPTH (WR_DEPTH)
    ) u_wr_ack (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (writeack_valid_q),
`ifdef MUT_ACK_ADDR_LIVE
        .push_data    (req_addr_q),
`else
        .push_data    (wr_iss_head_q),
`endif
        .head_valid_q (wr_ack_valid_q),
        .head_data_q  (wr_ack_addr_q),
        .full_q       (wr_ack_full_q),
        .size_q       (wr_ack_size_q),
        .pushes_q     (wr_ack_pushes_q),
        .pop          (wr_ack_pop),
        .stall        (1'b0)
    );

    // -----------------------------------------------------------------
    // Occupancy outputs this transport does not read
    // -----------------------------------------------------------------
    // Every queue but the write request queue (whose full_q IS wr_req_stall) is
    // bounded by construction, so its occupancy outputs steer nothing. They are
    // sunk here rather than left dangling so the lint gate keeps its teeth
    // everywhere else — the same idiom mem_bus_wrapper uses.
    logic unused_occupancy_sink;
    assign unused_occupancy_sink =
          rd_q_full_q     && (|rd_q_size_q)     && (|rd_q_pushes_q)
       && rd_iss_full_q   && (|rd_iss_size_q)   && (|rd_iss_pushes_q)
       && rd_iss_head_valid_q
       && wr_iss_full_q   && (|wr_iss_size_q)   && (|wr_iss_pushes_q)
       && wr_iss_head_valid_q
       && rd_meta_full_q  && (|rd_meta_size_q)  && (|rd_meta_pushes_q)
       && wr_ack_full_q   && (|wr_ack_size_q)   && (|wr_ack_pushes_q)
       && (|wr_q_size_q)  && (|wr_q_pushes_q);

endmodule
