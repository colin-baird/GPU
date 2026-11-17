// lsu_mem_if — the SM-side external-memory transport between the L1 / copy-engine clients and
// `mem_bus_wrapper`: request queues, the §5.3.2 write buffer, the read-ordering screen, the
// wrapper-face arbiter and beat presenter, and the read-completion queues (spec §5.3.2, §5.3.3,
// §5.3.4, §5.4, §5.6, §5.6.1).
//
// Sim mirror: the client face is `ExternalMemoryInterface` / `FixedLatencyMemory`
// (sim/include/gpu_sim/timing/memory_interface.h); everything behind it is transport internals
// the sim does not model, and the sim's read-ordering screen sits in `L1Cache` (§5.6.1).
//   set_next_read_request()     -> rd_req_valid_q / rd_req_addr_q / rd_req_id_q
//   next_read_request_staged()  -> rd_slot_staged (post-flop; see the port)
//   set_next_write_request()    -> wr_req_valid_q / wr_req_addr_q / wr_req_data_q / wr_req_be_q
//   next_request_stall()        -> wr_req_stall
//   current_has_response()      -> rd_resp_valid_q
//   current_response_front()    -> rd_resp_id_q / rd_resp_addr_q
//   stage_response_pop()        -> rd_resp_pop
// Line data travels as `fill_beat_*`, which the sim's data-free `MemoryResponse` lacks; writes
// are posted, so the sim's write-completion channel has no counterpart (§5.6.1).
//
// Ports:
//   rd_req_*       REGISTERED forward; accepted unconditionally, no backward wire.
//   rd_slot_staged COMBINATIONAL: the read slot carries a claim this cycle.
//   wr_req_*       REGISTERED forward; the client holds a request while `wr_req_stall`.
//   wr_req_stall   COMBINATIONAL backward: the write buffer is full (WRITE_BUFFER_FULL, §5.3.2).
//   rd_resp_*      REGISTERED forward show-ahead metadata head; `rd_resp_pop` COMBINATIONAL back.
//   fill_beat_*    REGISTERED forward, one cycle per beat, no backward wire.
//   req_*          REGISTERED forward to the wrapper, held while `req_stall`; a write carries
//                  one beat of the head record at a time.
//   req_stall, wr_beat_taken  COMBINATIONAL backward from the wrapper.
//   resp_*         REGISTERED forward from the wrapper, one beat each, guaranteed-accept.
//   transport_idle COMBINATIONAL reduction of flop outputs.
//
// Input contracts (unguarded): request addresses are line-aligned; `rd_resp_pop` only while
// `rd_resp_valid_q`; at most MAX_READ_IDS reads outstanding (§5.3.4 unique ids).
//
// Invariants:
//   1. The write queue is the §5.3.2 write buffer; `wr_req_stall` is its `full_q`.
//   2. The read path never fills: each live read holds one slot of exactly one read structure.
//   3. A read whose line matches the write slot or a buffered write is not submitted (§5.4).
//   4. The screen verdict is registered and applies only to the head it was computed for.
//   5. A one-cycle-late verdict can only hold a read wrongly, never release one wrongly;
//      copy-engine reads carry no such guarantee (§5.4).
//   6. Reads beat writes to the wrapper unless screened; a read head in warm-up is not overtaken.
//   7. A command in the command register is never preempted; a write holds it for its burst.
//   8. The write ring never reads the slot it is writing: tail - head == size (mod WR_DEPTH).
//   9. Read returns are in issue order (§5.6.1), so address pairing is head-to-head.
//  10. `transport_idle` is low while any transaction is held here; a posted write is not
//      tracked past the wrapper's acceptance of its last beat.
//
// Design note: resources/rtl_units/lsu_mem_if.md
module lsu_mem_if (
    input  logic                          clk,
    input  logic                          rst_n,

    // -----------------------------------------------------------------
    // SM client face — read requests
    // -----------------------------------------------------------------
    // Accepted unconditionally (invariant 2): a client has no retry path for a read, so a
    // refused read would leave an MSHR allocated forever.
    input  logic                          rd_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]    rd_req_addr_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]  rd_req_id_q,

    // The read slot carries a claim this cycle. Post-flop, so one cycle later than the sim's
    // `next_` peek; the second client (§5.3.4) yields on `l1_cluster`'s pre-flop
    // `copy_rd_slot_staged` instead, which is equivalent to the sim's peek.
    output logic                          rd_slot_staged,

    // -----------------------------------------------------------------
    // SM client face — write requests (the §5.3.2 masked store record)
    // -----------------------------------------------------------------
    // A stalled client holds the request; the queue takes it on the first cycle
    // `wr_req_stall` is clear.
    input  logic                          wr_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]    wr_req_addr_q,
    input  logic [lsu_pkg::LINE_W-1:0]    wr_req_data_q,
    // Per-byte enables for `wr_req_data_q`: every record (store hit, written-around miss,
    // store-secondary drain) carries exactly the bytes its lanes named (§5.3.2).
    input  logic [lsu_pkg::LINE_BYTES-1:0] wr_req_be_q,

    // 1 = the write buffer is full (`WRITE_BUFFER_FULL`).
    output logic                          wr_req_stall,

    // -----------------------------------------------------------------
    // SM client face — read-response METADATA (queued, popped at leisure)
    // -----------------------------------------------------------------
    // Show-ahead head of the completed-read metadata queue.
    output logic                          rd_resp_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]  rd_resp_id_q,
    output logic [lsu_pkg::ADDR_W-1:0]    rd_resp_addr_q,

    // Illegal while !rd_resp_valid_q.
    input  logic                          rd_resp_pop,

    // -----------------------------------------------------------------
    // SM client face — fill DATA BEATS (single presentation, guaranteed-accept)
    // -----------------------------------------------------------------
    // One cycle per returned beat, LINE_BEATS per read in ascending index order under one id.
    // The client must capture on the presenting cycle.
    output logic                          fill_beat_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]  fill_beat_id_q,
    output logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] fill_beat_idx_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0] fill_beat_data_q,

    // -----------------------------------------------------------------
    // mem_bus_wrapper face — request out
    // -----------------------------------------------------------------
    // Held unchanged while `req_stall`. On a write, `req_wdata_q` / `req_wbe_q` carry one beat
    // of the head record and advance on `wr_beat_taken`.
    output logic                          req_valid_q,
    output logic                          req_write_q,
    output logic [lsu_pkg::ADDR_W-1:0]    req_addr_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]  req_id_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0] req_wdata_q,
    output logic [lsu_pkg::AVL_BE_W-1:0]  req_wbe_q,

    input  logic                          req_stall,
    // 1 = the presented write beat was accepted on the bus this cycle.
    input  logic                          wr_beat_taken,

    // -----------------------------------------------------------------
    // mem_bus_wrapper face — completions in
    // -----------------------------------------------------------------
    // Guaranteed-accept, one beat per presentation; the queues are sized to MAX_READ_IDS.
    input  logic                          resp_beat_valid_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]  resp_id_q,
    input  logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] resp_beat_idx_q,
    input  logic [lsu_pkg::AVL_DATA_W-1:0] resp_data_q,

    // -----------------------------------------------------------------
    // Status out
    // -----------------------------------------------------------------
    // The transport half of §5.6.1's completion condition (`lsu_l1`'s `st_idle_q` is the cache
    // half): no external-memory transaction is held in this unit. Combinational over flop
    // outputs, like `lsu_cluster`'s `st_idle`, so the two share one time base.
    output logic                          transport_idle
);

    localparam int unsigned ADDR_W     = lsu_pkg::ADDR_W;
    localparam int unsigned ID_W       = lsu_pkg::MEM_ID_W;
    localparam int unsigned LINE_W     = lsu_pkg::LINE_W;
    localparam int unsigned LINE_BYTES = lsu_pkg::LINE_BYTES;
    localparam int unsigned MAX_READS  = lsu_pkg::MAX_READ_IDS;
    localparam int unsigned WR_DEPTH   = lsu_pkg::WRITE_Q_DEPTH;
    localparam int unsigned AVL_W      = lsu_pkg::AVL_DATA_W;
    localparam int unsigned AVL_BE_W   = lsu_pkg::AVL_BE_W;
    localparam int unsigned BEATS      = lsu_pkg::LINE_BEATS;

    // Line-address geometry: the low OFF_W bits of a line address are zero by
    // contract, so the screen and the queue carry only the line field.
    localparam int unsigned OFF_W  = $clog2(LINE_BYTES);
    localparam int unsigned LADR_W = ADDR_W - OFF_W;

    // Record widths. Address occupies the low field of the read record so a
    // head slice is a bare part-select; the write record is {enables, data},
    // sliced by beat on the way out (its address lives in `wq_line_q`).
    localparam int unsigned RD_REC_W = ADDR_W + ID_W;         // {id, addr}
    localparam int unsigned WR_REC_W = LINE_W + LINE_BYTES;   // {be, data}

    // Write-ring pointers: WR_DEPTH is a power of two (guarded), so the wrap is an increment.
    localparam int unsigned WQ_PTR_W = $clog2(WR_DEPTH);
    localparam logic [WQ_PTR_W-1:0] WQ_PTR_ONE = {{(WQ_PTR_W-1){1'b0}}, 1'b1};

    // Occupancy-output widths, per fifo_reg's port list.
    localparam int unsigned RD_CNT_W = $clog2(MAX_READS + 1);
    localparam int unsigned WR_CNT_W = $clog2(WR_DEPTH + 1);

    // Beat indexing, in the mem_bus_wrapper idiom: apostrophe casts are outside
    // the frontend-intersection subset (rtl_coding_standard.md § The subset is
    // pinned empirically), so constants are part-selected.
    localparam int unsigned BEAT_W    = $clog2(BEATS);
    localparam int unsigned BEATS_M1  = BEATS - 1;
    localparam int unsigned BEATS_M2  = (BEATS >= 2) ? (BEATS - 2) : 0;
    localparam logic [BEAT_W-1:0] BEAT_ONE    = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0] BEAT_LAST   = BEATS_M1[BEAT_W-1:0];
    localparam logic [BEAT_W-1:0] BEAT_PENULT = BEATS_M2[BEAT_W-1:0];

    localparam logic [WR_CNT_W-1:0] WR_CNT_ONE = {{(WR_CNT_W-1){1'b0}}, 1'b1};

    // Elaboration guard: the beat presenter and the penultimate-beat pop need a multi-beat line.
    localparam int BAD_BEATS = (BEATS < 2) ? 1 : 0;
    // Elaboration guard: an increment wrap is the modulo invariant 8 needs only at a
    // power-of-two depth.
    localparam int BAD_WR_DEPTH = (((1 << WQ_PTR_W) != WR_DEPTH)
                                   || (WR_DEPTH < 2)) ? 1 : 0;
    generate
    if (BAD_BEATS != 0) begin : g_beats_guard
        lsu_mem_if_line_must_span_at_least_two_beats u_static_assert ();
    end
    if (BAD_WR_DEPTH != 0) begin : g_wr_depth_guard
        lsu_mem_if_write_queue_depth_must_be_a_power_of_two_of_at_least_two
            u_static_assert ();
    end
    endgenerate

    // -----------------------------------------------------------------
    // Internal read request queue (never full: invariant 2)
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

    assign rd_slot_staged = rd_req_valid_q;

    // -----------------------------------------------------------------
    // The write buffer: the record queue and its line-address field
    // -----------------------------------------------------------------
    logic                 wr_q_head_valid_q;
    logic                 wr_q_ctl_head_q;
    logic [WR_CNT_W-1:0]  wr_q_size_q;
    logic [WR_CNT_W:0]    wr_q_pushes_q;
    logic                 wr_q_push;
    logic                 wr_q_pop;

    // A request presented while the queue is full is not taken; the client holds it.
    assign wr_q_push = wr_req_valid_q && !wr_req_stall;

    // The write buffer's control half: the one occupancy for the record ring and `wq_line_q`.
    // `wr_req_stall` is its `full_q`, `wr_q_size_q` the screen's thermometer and the address
    // insertion index, `wr_q_head_valid_q` "a record is available". The one-bit payload is a
    // tie-off; reusing `fifo_reg` keeps its bound `fifo_reg_sva` checker on this queue.
    fifo_reg #(
        .WIDTH (1),
        .DEPTH (WR_DEPTH)
    ) u_wr_q (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (wr_q_push),
        .push_data    (1'b0),
        .head_valid_q (wr_q_head_valid_q),
        .head_data_q  (wr_q_ctl_head_q),
        .full_q       (wr_req_stall),
        .size_q       (wr_q_size_q),
        .pushes_q     (wr_q_pushes_q),
        .pop          (wr_q_pop),
        .stall        (1'b0)
    );

    // The record ring: written at the tail on a push, read asynchronously at the head, so the
    // head record stands in the cycle the control half reports it. Hand-rolled because
    // `fifo_mlab` and `fifo_ram` publish a registered head. Pointers move on the counter's
    // push and pop, so same-address read-during-write never occurs (invariant 8), and a slot
    // is read only after the push that wrote it.
    logic [WQ_PTR_W-1:0] wq_head_q;
    logic [WQ_PTR_W-1:0] wq_tail_q;
    logic [WR_REC_W-1:0] wq_rec;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wq_head_q <= '0;
            wq_tail_q <= '0;
        end else begin
            if (wr_q_push) begin
                wq_tail_q <= wq_tail_q + WQ_PTR_ONE;
            end
            if (wr_q_pop) begin
                wq_head_q <= wq_head_q + WQ_PTR_ONE;
            end
        end
    end

    prim_ram_mlab #(
        .WIDTH (WR_REC_W),
        .DEPTH (WR_DEPTH)
    ) u_wq_rec (
        .clk   (clk),
        .wen   (wr_q_push),
        .waddr (wq_tail_q),
        .wdata ({wr_req_be_q, wr_req_data_q}),
        .raddr (wq_head_q),
        .rdata (wq_rec)
    );

    // Line addresses of the same queue, kept in flops so the screen can compare every entry at
    // once. Head-compacted like `fifo_reg`'s entries and driven by the same push, pop and
    // insertion index; there is no second occupancy.
    logic [LADR_W-1:0]   wq_line_q [WR_DEPTH];
    logic [WR_CNT_W-1:0] wq_ins_idx;
    logic [WR_DEPTH-1:0] wq_ins_oh;

    assign wq_ins_idx = wr_q_pop ? (wr_q_size_q - WR_CNT_ONE) : wr_q_size_q;
    assign wq_ins_oh  = wr_q_push
                      ? ({{(WR_DEPTH-1){1'b0}}, 1'b1} << wq_ins_idx)
                      : '0;

    // no-reset: wq_line_q[i] is consulted only at indices below wr_q_size_q
    // (reset inside the queue instance), and every slot is loaded in full by
    // the push that validates it.
    always_ff @(posedge clk) begin
        for (int unsigned i = 0; i < WR_DEPTH; i++) begin
            if (wq_ins_oh[i]) begin
                wq_line_q[i] <= wr_req_addr_q[ADDR_W-1 -: LADR_W];
            end else if (wr_q_pop && (i + 1 < WR_DEPTH)) begin
                wq_line_q[i] <= wq_line_q[i+1];
            end
        end
    end

    // Entry i is live iff i < `wr_q_size_q`.
    logic [WR_DEPTH-1:0] wq_vld;
    assign wq_vld = ~({WR_DEPTH{1'b1}} << wr_q_size_q);

    // -----------------------------------------------------------------
    // Read-ordering screen (§5.3.2, §5.4), verdict registered
    // -----------------------------------------------------------------
    logic [LADR_W-1:0] rd_head_line;
    logic              rd_screen_match;
    logic              screen_valid_q;
    logic              screen_match_q;
    logic              rd_eligible;
    logic              rd_screened;

    assign rd_head_line = rd_q_addr[ADDR_W-1 -: LADR_W];

    always_comb begin
        // The registered write slot counts as buffered: the cache's enqueue and
        // the entry's appearance in the queue are one event architecturally.
        rd_screen_match = wr_req_valid_q
                          && (wr_req_addr_q[ADDR_W-1 -: LADR_W] == rd_head_line);
        for (int unsigned i = 0; i < WR_DEPTH; i++) begin
            if (wq_vld[i] && (wq_line_q[i] == rd_head_line)) begin
                rd_screen_match = 1'b1;
            end
        end
    end

    // The any-match OR is registered; the arbiter reads only this pair. `screen_valid_q` clears
    // on a read-queue pop and sets one cycle after a head is present, so a verdict is never
    // applied to another head (invariant 4) and each new head spends one warm-up cycle.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            screen_valid_q <= 1'b0;
            screen_match_q <= 1'b0;
        end else begin
            screen_valid_q <= rd_q_head_valid_q && !rd_q_pop;
            screen_match_q <= rd_screen_match;
        end
    end

    // `screen_valid_q` implies a live head: head validity falls only on a pop, which clears it.
    assign rd_eligible = screen_valid_q && !screen_match_q;
    assign rd_screened = screen_valid_q && screen_match_q;

    // -----------------------------------------------------------------
    // Wrapper-face arbitration and the head-hold write beat presenter
    // -----------------------------------------------------------------
    // The command register is free when empty, when the wrapper takes a read, or when a write
    // burst's last beat is accepted (the burst is sourced from it beat by beat).
    logic req_free;
    logic take_rd;
    logic take_wr;
    logic cmd_taken;
    logic wr_done;

    logic [BEAT_W-1:0] wbeat_q;
    logic [BEAT_W-1:0] wbeat_next;

    assign wr_done   = wr_beat_taken && (wbeat_q == BEAT_LAST);
    assign req_free  = !req_valid_q || (req_write_q ? wr_done : !req_stall);
    assign take_rd   = req_free && rd_eligible;
    // A write goes only with no read head, or with a head whose valid verdict says match; a
    // head in warm-up leaves the port idle (invariant 6).
    assign take_wr   = req_free && wr_q_head_valid_q
                       && (!rd_q_head_valid_q || rd_screened);
    assign cmd_taken = req_valid_q && !req_stall;

    assign rd_q_pop = take_rd;
    // The head record pops when its last beat is loaded into the presenter, so the next record
    // can be taken on the cycle that beat is accepted.
    assign wr_q_pop = wr_beat_taken && (wbeat_q == BEAT_PENULT);

    assign wbeat_next = (wbeat_q == BEAT_LAST) ? '0 : (wbeat_q + BEAT_ONE);

    // Beat slices of the head record ({be, data}): beat b is data word b and its AVL_BE_W
    // enables, taken from the ring's asynchronous output at the head pointer.
    logic [AVL_W-1:0]    wq_first_data;
    logic [AVL_BE_W-1:0] wq_first_be;
    logic [AVL_W-1:0]    wq_next_data;
    logic [AVL_BE_W-1:0] wq_next_be;

    assign wq_first_data = wq_rec[0 +: AVL_W];
    assign wq_first_be   = wq_rec[LINE_W +: AVL_BE_W];
    assign wq_next_data  = wq_rec[wbeat_next*AVL_W +: AVL_W];
    assign wq_next_be    = wq_rec[LINE_W + wbeat_next*AVL_BE_W +: AVL_BE_W];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            req_valid_q <= 1'b0;
            req_write_q <= 1'b0;
            wbeat_q     <= '0;
        end else if (take_rd) begin
            req_valid_q <= 1'b1;
            req_write_q <= 1'b0;
        end else if (take_wr) begin
            req_valid_q <= 1'b1;
            req_write_q <= 1'b1;
            wbeat_q     <= '0;
        end else begin
            if (req_free) begin
                req_valid_q <= 1'b0;
            end
            if (wr_beat_taken) begin
                wbeat_q <= wbeat_next;
            end
        end
    end

    // no-reset: req_addr_q / req_id_q are only consumed while req_valid_q
    // (reset) is set, and each is written by the same take that sets it. A write
    // leaves req_id_q unchanged; the wrapper ignores it for writes.
    always_ff @(posedge clk) begin
        if (take_rd) begin
            req_addr_q <= rd_q_addr;
            req_id_q   <= rd_q_id;
        end else if (take_wr) begin
            req_addr_q <= {wq_line_q[0], {OFF_W{1'b0}}};
        end
    end

    // no-reset: the beat presenter is only consumed while req_valid_q (reset)
    // and req_write_q say a burst is live, and a take loads beat 0 in full.
    // `take_wr` is the load enable and first/next select; the screen's comparators end at the
    // verdict register, so this cone starts at flops.
    always_ff @(posedge clk) begin
        if (take_wr) begin
            req_wdata_q <= wq_first_data;
            req_wbe_q   <= wq_first_be;
        end else if (wr_beat_taken) begin
            req_wdata_q <= wq_next_data;
            req_wbe_q   <= wq_next_be;
        end
    end

    // -----------------------------------------------------------------
    // Issued-read-address pairing queue (in-order, per §5.6.1)
    // -----------------------------------------------------------------
    // The wrapper returns {id, data} without the address; this queue supplies it. A read's last
    // returning beat pops it and pushes the read's metadata on the same edge.
    logic                resp_line_done;

    assign resp_line_done = resp_beat_valid_q && (resp_beat_idx_q == BEAT_LAST);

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
        .pop          (resp_line_done),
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
        .push         (resp_line_done),
        .push_data    ({resp_id_q, rd_iss_head_q}),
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
            fill_beat_valid_q <= 1'b0;
        end else begin
            fill_beat_valid_q <= resp_beat_valid_q;
        end
    end

    // no-reset: the beat payload is only consumed when fill_beat_valid_q
    // (reset) is set, and every presented beat loads it in full.
    always_ff @(posedge clk) begin
        if (resp_beat_valid_q) begin
            fill_beat_data_q <= resp_data_q;
            fill_beat_id_q   <= resp_id_q;
            fill_beat_idx_q  <= resp_beat_idx_q;
        end
    end

    // -----------------------------------------------------------------
    // Transport idle (§5.6.1)
    // -----------------------------------------------------------------
    // One term per structure that can hold a transaction: the client's presented requests, the
    // read, issued and metadata queues, the write buffer, and the command register. The issued
    // queue holds a read until the edge its last beat arrives and the metadata queue from that
    // edge, so the fill beats need no term; the command register alone holds a burst's last beat.
    assign transport_idle = !rd_req_valid_q
                            && !wr_req_valid_q
                            && (rd_q_size_q    == '0)
                            && (rd_iss_size_q  == '0)
                            && (rd_meta_size_q == '0)
                            && (wr_q_size_q    == '0)
                            && !req_valid_q;

    // -----------------------------------------------------------------
    // Occupancy outputs this transport does not read
    // -----------------------------------------------------------------
    // Sunk for the lint gate: the read-side queues' full and push-count outputs (bounded by
    // invariant 2), the issued queue's head valid, the write queue's push count and tie-off
    // payload, and the write address's offset bits (zero by contract).
    logic unused_occupancy_sink;
    assign unused_occupancy_sink =
          rd_q_full_q     && (|rd_q_pushes_q)
       && rd_iss_full_q   && (|rd_iss_pushes_q)
       && rd_iss_head_valid_q
       && rd_meta_full_q  && (|rd_meta_pushes_q)
       && (|wr_q_pushes_q) && wr_q_ctl_head_q
       && (|wr_req_addr_q[OFF_W-1:0]);

endmodule
