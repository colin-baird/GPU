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
//                          write beats an ELIGIBLE queued read onto the single
//                          command channel, so a latency-critical miss waits
//                          behind fire-and-forget write-throughs even when the
//                          read-ordering screen has nothing to say about it.
//   MUT_PREEMPT_IN_FLIGHT  The command register reloads whenever a queue head
//                          is available, whether or not the wrapper has taken
//                          what it already holds and whether or not a write
//                          burst is still sourcing its beats from it — a
//                          command in flight is preempted and the Avalon hold
//                          rule is broken with it.
//   MUT_WR_PUSH_IGNORES_STALL
//                          The write queue's push is not gated by its own
//                          full_q, so a write presented while `wr_req_stall`
//                          is asserted is pushed into a full queue instead of
//                          being left with the client.
//   MUT_BEAT_STATIC        Every beat of a write burst carries the head
//                          record's FIRST quarter, data and enables together:
//                          the burst shape, the beat count and the queue
//                          accounting are all untouched, only three quarters of
//                          the line are wrong. (This arm's target clause is the
//                          beat-select mux, which lives in the head-hold
//                          presenter because the wrapper does not capture the
//                          payload. The record it slices is the write ring's
//                          asynchronous read at the head pointer; the mux, and
//                          therefore this arm, is the same either way.)
//   MUT_VERDICT_SURVIVES_POP
//                          VERDICT-HEAD COHERENCE broken: `screen_valid_q` is
//                          not cleared by the pop that retires the head its
//                          verdict was computed for, so the NEXT head inherits
//                          a stale answer and is authorized (or held) on
//                          another read's behalf. Every other clause still
//                          holds — the comparator is right, the arbitration
//                          shape is right, and on a queue whose heads all agree
//                          the two forms are indistinguishable. It shows only
//                          where consecutive heads DISAGREE about the same
//                          buffered write, which is what the same-line case
//                          drives.
//   MUT_META_ADDR_LIVE     The response metadata carries the address of the
//                          command most recently HANDED to the wrapper instead
//                          of the head of the in-order issued-address queue:
//                          indistinguishable from correct whenever at most one
//                          read is outstanding.
//   MUT_SLOT_STAGED_LOW    The §5.3.4 read-slot peek never reports a claim, so
//                          a second read client would stage on top of the
//                          cache's own request.
//   MUT_FILL_STICKY        The single-presentation fill-beat valid latches
//                          instead of pulsing, so the id-tagged data channel
//                          re-presents a beat that has already been consumed.
//
// RETIRED with the write-around adoption: MUT_ACK_ADDR_LIVE. Avalon-MM posts
// writes and the wrapper synthesizes no completion (§5.6.1), so the transport
// has no ack channel and no issued-write-address queue for the arm to corrupt.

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
    // SM client face — write requests (the §5.3.2 masked store record)
    // -----------------------------------------------------------------
    // REGISTERED forward. A stalled client HOLDS the request; the queue takes
    // it on the first cycle `wr_req_stall` is clear (the `wr_en && !stall`
    // AND-gate the sim's drain path writes as a stall check before staging).
    input  logic                          wr_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]    wr_req_addr_q,
    input  logic [lsu_pkg::LINE_W-1:0]    wr_req_data_q,
    // Per-byte write enables for `wr_req_data_q`. The record is the data
    // array's COMPOSE TAP, published whether or not the array write was
    // suppressed (§5.3.2's RTL note), so all three enqueue arms — store hit,
    // written-around store miss and store-secondary drain — carry exactly the
    // bytes their lanes named and no others. That is correct under
    // write-through for the resident arms too: every byte the mask omits
    // already equals memory.
    input  logic [lsu_pkg::LINE_BYTES-1:0] wr_req_be_q,

    // COMBINATIONAL backward (producer = this module, consumer = the write
    // client; asserted = blocking). This IS `WRITE_BUFFER_FULL`.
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
    // SM client face — fill DATA BEATS (single presentation, guaranteed-accept)
    // -----------------------------------------------------------------
    // REGISTERED forward, one cycle per returned BEAT (LINE_BEATS per read, in
    // ascending index order under one id), no backward wire. The client MUST
    // capture on the presenting cycle.
    output logic                          fill_beat_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]  fill_beat_id_q,
    output logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] fill_beat_idx_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0] fill_beat_data_q,

    // -----------------------------------------------------------------
    // mem_bus_wrapper face — request out
    // -----------------------------------------------------------------
    // REGISTERED forward; held unchanged while `req_stall` (the wrapper's
    // hold-while-busy contract). On a write, `req_wdata_q` / `req_wbe_q` carry
    // ONE BEAT of the head record and advance on `wr_beat_taken`.
    output logic                          req_valid_q,
    output logic                          req_write_q,
    output logic [lsu_pkg::ADDR_W-1:0]    req_addr_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]  req_id_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0] req_wdata_q,
    output logic [lsu_pkg::AVL_BE_W-1:0]  req_wbe_q,

    // COMBINATIONAL backward (producer = the wrapper; asserted = blocking).
    input  logic                          req_stall,
    // COMBINATIONAL backward (producer = the wrapper; asserted = the presented
    // write beat was accepted on the bus this cycle).
    input  logic                          wr_beat_taken,

    // -----------------------------------------------------------------
    // mem_bus_wrapper face — completions in
    // -----------------------------------------------------------------
    // REGISTERED forward, guaranteed-accept (the wrapper's contract; the
    // queues below are sized to the architectural ceilings that make it safe).
    // One BEAT per presentation — see THE METADATA / DATA SPLIT.
    input  logic                          resp_beat_valid_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]  resp_id_q,
    input  logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] resp_beat_idx_q,
    input  logic [lsu_pkg::AVL_DATA_W-1:0] resp_data_q,

    // -----------------------------------------------------------------
    // Status out
    // -----------------------------------------------------------------
    // TRANSPORT IDLE — the §5.6.1 kernel-completion condition's TRANSPORT
    // half, the half `lsu_l1`'s `st_idle_q` states it cannot see. Asserted
    // when no external-memory transaction is held anywhere in this unit: see
    // THE TRANSPORT-IDLE OBSERVABLE in the header for the term-by-term
    // argument and for what a posted write leaves unobservable.
    //
    // COMBINATIONAL, and deliberately so, matching `lsu_cluster`'s `st_idle`
    // (and carrying no `_q` suffix for the same reason): every term is a flop
    // output — this unit's own occupancies and command register, and the
    // client's two presenting valids — so registering the reduction would
    // publish the condition a cycle after it became true and give a consumer
    // that ANDs it with `st_idle` two different time bases.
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

    // Write-ring pointer geometry. WR_DEPTH is a power of two, so a pointer is
    // exactly $clog2(WR_DEPTH) bits and the wrap is a plain increment.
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

    // Elaboration guard: the beat presenter's counter and the penultimate-beat
    // pop both assume a multi-beat line, which the §5.6.1 attach fixes at four.
    localparam int BAD_BEATS = (BEATS < 2) ? 1 : 0;
    // Elaboration guard: the write ring's pointers wrap by increment, which is
    // only the modulo the RDW argument needs at a power-of-two depth.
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
    // The write buffer: the record queue and its line-address field
    // -----------------------------------------------------------------
    logic                 wr_q_head_valid_q;
    logic                 wr_q_ctl_head_q;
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

    // The queue's CONTROL half. This instance owns the occupancy and nothing
    // else: `wr_req_stall` IS its `full_q` (§5.3.2's WRITE_BUFFER_FULL),
    // `wr_q_size_q` is the screen's thermometer and the address field's
    // insertion index, and `wr_q_head_valid_q` is "a record is available".
    // The records themselves are in the LUTRAM ring below and the addresses in
    // `wq_line_q`, so the payload here is a placeholder: one bit, tied off,
    // because a FIFO's occupancy engine is what is wanted and duplicating it
    // locally would be a second thing to keep in sync with `fifo_reg`'s
    // contract (and would drop the bound `fifo_reg_sva` checker that watches
    // this queue's push/pop discipline).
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

    // The record ring. One `prim_ram_mlab` slot per queue entry, written at the
    // tail on the push and read ASYNCHRONOUSLY at the head — so the head record
    // is available in the cycle the control half says a record is there, which
    // is what makes the storage swap schedule-free. Entries do not move: the
    // pointers travel instead of the payload, which is the whole saving over
    // the head-compacting shift this replaces.
    //
    // Same-address read-during-write is unreachable — `tail - head == size`
    // modulo WR_DEPTH, a full queue refuses the push and an empty queue's read
    // is not captured. The argument in full, including the power-of-two term,
    // is in BY-CONSTRUCTION LEGALITIES. Power-up needs no allowance either: a
    // slot is read only once the counter has admitted the push that wrote it.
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

    // The address field of the same queue, head-compacted exactly as
    // `fifo_reg` compacts its entries and driven by the same push, pop and
    // insertion index — no second occupancy state exists (see the header).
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

    // Committed occupancy as a thermometer: entry i is live iff i < size. Taken
    // from the record queue's own `size_q` rather than a second valid vector,
    // so the two halves of one queue cannot disagree about how full it is.
    logic [WR_DEPTH-1:0] wq_vld;
    assign wq_vld = ~({WR_DEPTH{1'b1}} << wr_q_size_q);

    // -----------------------------------------------------------------
    // The read-ordering screen (§5.3.2), verdict registered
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

    // The verdict register — the comparator bank's only consumer. `_valid`
    // tracks HEAD COHERENCE: it clears on the pop that retires the head the
    // verdict was computed for, and sets one cycle after a head is present, so
    // a verdict is never read against a head other than its own.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            screen_valid_q <= 1'b0;
            screen_match_q <= 1'b0;
        end else begin
`ifdef MUT_VERDICT_SURVIVES_POP
            screen_valid_q <= rd_q_head_valid_q;
`else
            screen_valid_q <= rd_q_head_valid_q && !rd_q_pop;
`endif
            screen_match_q <= rd_screen_match;
        end
    end

    // Head validity falls only on a pop, and a pop clears the verdict, so
    // `screen_valid_q` already implies a live head: the two terms below are the
    // whole of "head valid AND its verdict is in" and cost no comparator.
    assign rd_eligible = screen_valid_q && !screen_match_q;
    assign rd_screened = screen_valid_q && screen_match_q;

    // -----------------------------------------------------------------
    // Wrapper-face arbitration and the head-hold beat presenter
    // -----------------------------------------------------------------
    // The command register is free to reload when it is empty, when a read has
    // been taken by the wrapper, or when a write burst's LAST beat has been
    // accepted — the write is only finished with the register then, because the
    // burst is sourced from it beat by beat.
    logic req_free;
    logic take_rd;
    logic take_wr;
    logic cmd_taken;
    logic wr_done;

    logic [BEAT_W-1:0] wbeat_q;
    logic [BEAT_W-1:0] wbeat_next;

    assign wr_done   = wr_beat_taken && (wbeat_q == BEAT_LAST);
`ifdef MUT_PREEMPT_IN_FLIGHT
    assign req_free  = 1'b1;
`else
    assign req_free  = !req_valid_q || (req_write_q ? wr_done : !req_stall);
`endif
`ifdef MUT_WRITES_OVER_READS
    assign take_rd   = req_free && rd_eligible && !wr_q_head_valid_q;
    assign take_wr   = req_free && wr_q_head_valid_q;
`else
    assign take_rd   = req_free && rd_eligible;
    // A write goes only when no read head is present at all, or when the head
    // present carries a verdict that says MATCH. A head still warming up keeps
    // the port idle rather than surrendering it (see the header).
    assign take_wr   = req_free && wr_q_head_valid_q
                       && (!rd_q_head_valid_q || rd_screened);
`endif
    assign cmd_taken = req_valid_q && !req_stall;

    assign rd_q_pop = take_rd;
    // The head is held until its last beat has been LOADED into the presenter;
    // popping then is what lets the next record be taken on the cycle that beat
    // is accepted, so a stream of writes keeps the port's burst cadence.
    assign wr_q_pop = wr_beat_taken && (wbeat_q == BEAT_PENULT);

    assign wbeat_next = (wbeat_q == BEAT_LAST) ? '0 : (wbeat_q + BEAT_ONE);

    // The beat slices of the head record. Beat b is data word b and its 32
    // enables; the record is {be, data}, so both are constant-strided and the
    // selects are the same variable part-select shape the burst engine used to
    // carry (rtl/core/mem_bus_wrapper.sv's beat mux, moved here with the data).
    // The record they slice is the ring's asynchronous output at the head
    // pointer, which stands in the cycle a head flop would have.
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
    // (reset) is set, and each is written by the same take that sets it. The
    // read arm leaves req_id_q's write to itself and the write arm leaves it
    // alone — the wrapper ignores the unused field for that direction.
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
    //
    // NOTE on the presenter's load cone: `take_wr` is both the load enable
    // and the first/next select for all 288 presenter flops. Its cone is
    // register-to-register — the read screen's comparator bank terminates one
    // rank earlier, at the verdict register — which is why the rank is kept
    // in its simplest form: fan-out banding of this enable and `EN_REPL` on
    // the read queue were both fitted against the unregistered screen and
    // measured INEFFECTIVE (same family, no slack progress), so the cut, not
    // the knob, is the remedy this cone carries. The DATA cone into the same
    // flops now runs through the ring's asynchronous lookup
    // (`wq_head_q` -> LUTRAM -> beat mux -> here) rather than through a head
    // flop and a mux; it is still register-to-register, one memory element
    // deeper, and P17 is what prices it.
    always_ff @(posedge clk) begin
        if (take_wr) begin
            req_wdata_q <= wq_first_data;
            req_wbe_q   <= wq_first_be;
        end else if (wr_beat_taken) begin
`ifdef MUT_BEAT_STATIC
            req_wdata_q <= wq_first_data;
            req_wbe_q   <= wq_first_be;
`else
            req_wdata_q <= wq_next_data;
            req_wbe_q   <= wq_next_be;
`endif
        end
    end

    // -----------------------------------------------------------------
    // Issued-read-address pairing queue (in-order, per §5.6.1)
    // -----------------------------------------------------------------
    // A read is retired from the pairing queue by its LAST returning beat —
    // the beat that completes it — which is the same beat that pushes its
    // metadata. Earlier beats of the same read leave the head in place.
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
            fill_beat_valid_q <= 1'b0;
        end else begin
`ifdef MUT_FILL_STICKY
            fill_beat_valid_q <= fill_beat_valid_q || resp_beat_valid_q;
`else
            fill_beat_valid_q <= resp_beat_valid_q;
`endif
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
    // Transport idle (§5.6.1) — see THE TRANSPORT-IDLE OBSERVABLE
    // -----------------------------------------------------------------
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
    // Every queue but the write queue (whose full_q IS wr_req_stall, and whose
    // size_q the screen's thermometer reads) is bounded by construction, so its
    // FULL and PUSH-TOTAL outputs steer nothing — the occupancies themselves
    // are read by the idle reduction above. They are sunk here rather than left
    // dangling so the lint gate keeps its teeth everywhere else — the same
    // idiom mem_bus_wrapper uses.
    // The write address's low OFF_W bits join them: a line address has them
    // zero by contract, so the queue carries only the line field. So does the
    // write queue's placeholder head payload — its control half is instantiated
    // for the occupancy, and the records are in the ring.
    logic unused_occupancy_sink;
    assign unused_occupancy_sink =
          rd_q_full_q     && (|rd_q_pushes_q)
       && rd_iss_full_q   && (|rd_iss_pushes_q)
       && rd_iss_head_valid_q
       && rd_meta_full_q  && (|rd_meta_pushes_q)
       && (|wr_q_pushes_q) && wr_q_ctl_head_q
       && (|wr_req_addr_q[OFF_W-1:0]);

endmodule
