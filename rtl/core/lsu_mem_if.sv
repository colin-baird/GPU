// lsu_mem_if — the SM-side external-memory transport (spec §5.3.3, §5.3.4,
// §5.6). This is the module whose SM face MIRRORS the C++ simulator's
// `ExternalMemoryInterface` surface as an RTL module boundary: registered
// request slots, a combinational-backward write stall, a combinational peek at
// the shared read slot, a show-ahead read-response queue with a client pop, and
// a separate write-ack channel. Everything below the face — arbitration, the
// pending-address pairing, the burst engine's driver — is transport internals
// the sim does not model.
//
// It sits between the L1 / copy-engine clients and `mem_bus_wrapper` (the one
// module that speaks Avalon-MM, §5.6.1). Swapping the bus wrapper leaves this
// module untouched; swapping the client leaves it untouched too.
//
// SIM COUNTERPART: `ExternalMemoryInterface` / `FixedLatencyMemory`
// (sim/include/gpu_sim/timing/memory_interface.h). The mapping is exact by
// design — this boundary is where L3 lockstep against `FixedLatencyMemory`
// begins:
//
//   set_next_read_request(addr, id)   -> rd_req_valid_q / _addr_q / _id_q
//   next_read_request_staged()        -> rd_slot_staged      (see AMBIGUITY 1)
//   set_next_write_request(addr)      -> wr_req_valid_q / _addr_q / _data_q
//   next_request_stall()              -> wr_req_stall
//   current_has_response()            -> rd_resp_valid_q
//   current_response_front()          -> rd_resp_id_q / rd_resp_addr_q
//   stage_response_pop()              -> rd_resp_pop
//   current_has_write_ack()           -> wr_ack_valid_q
//   current_write_ack_front()         -> wr_ack_addr_q
//   stage_write_ack_pop()             -> wr_ack_pop
//
// The sim's `MemoryResponse` carries no line data (the timing model is
// tag-only), so it has no counterpart for `fill_data_*` — see THE METADATA /
// DATA SPLIT below, which is what lets this transport match the sim's data-free
// queue contract without buffering 12 KB of line payload.
//
// ---------------------------------------------------------------------
// THE METADATA / DATA SPLIT (the load-bearing structural decision)
//
// A read completion has two halves with completely different consumption
// shapes, and they travel on two channels:
//
//   1. METADATA {id, line_addr} is QUEUED (`fifo_reg`, depth MAX_READ_IDS) and
//      POPPED AT LEISURE. It is the sim's `current_has_response` /
//      `current_response_front` / `stage_response_pop` triple: the client reads
//      the show-ahead head, decides (the §5.3.4 id-range check — the L1 skips a
//      copy-range head, the engine pops it), and pops when it acts. A head the
//      client leaves alone stays put, including across the deferred-fill window
//      of §5.3.4. 12 entries x 36 bits is 432 flops.
//
//   2. LINE DATA is NOT QUEUED. The 1,024-bit payload is forwarded once,
//      registered, id-tagged, the cycle after the bus wrapper produces it —
//      `fill_data_valid_q` is a SINGLE-CYCLE PRESENTATION and the data is gone
//      the next cycle. Clients capture it into the per-id storage they already
//      own (stage-2 MSHR fill buffers; copy-engine line buffers, §4.6.2), which
//      is where the line has to end up regardless. Queueing it here instead
//      would cost MAX_READ_IDS x 1,024 = 12,288 flops of pure duplication.
//
// The two halves are aligned on their FIRST cycle: the metadata push and the
// data register load happen on the same edge, so a client whose queue was empty
// sees `rd_resp_valid_q` and `fill_data_valid_q` together. They diverge only
// when the client leaves metadata queued — by which time it has already
// captured the data by id.
//
// Single presentation is safe at the source: the wrapper completes at most one
// line per LINE_BEATS `readdatavalid` cycles (§5.6.1 in-order returns, four
// beats per line), so two presentations can never collide.
//
// ---------------------------------------------------------------------
// BY-CONSTRUCTION LEGALITIES (unguarded, in the `fifo_reg` / mem_bus_wrapper
// tradition — a transport that silently drops is a transport whose bugs surface
// far from their cause)
//
//   - THE READ PATH NEVER STALLS. There is no backward wire on the read request
//     slot, matching the sim (`set_next_read_request` cannot fail, and §5.6's
//     reserved read region is what makes that true there). Here it is true
//     structurally: the internal read queue is MAX_READ_IDS deep, and §5.3.4
//     makes read ids UNIQUE while outstanding — [0, num_mshrs) is an MSHR
//     index, [num_mshrs, +copy_engine_max_inflight) a copy line-buffer index —
//     so at most MAX_READ_IDS reads exist at once. A live read occupies exactly
//     one slot of exactly one of {internal read queue, issued-address queue +
//     the wrapper's pending-id queue, response-metadata queue} at a time, so no
//     one of those three can be pushed while full. Read acceptance must stay
//     unconditional for the same reason it does in the sim: the L1 miss path
//     discards the acceptance result, so a refused read would leave an MSHR
//     allocated forever.
//   - `rd_req_addr_q` / `wr_req_addr_q` are LINE_BYTES-aligned (low 7 bits
//     zero) — clients only produce line addresses (the wrapper restates this).
//   - `rd_resp_pop` while `!rd_resp_valid_q`, and `wr_ack_pop` while
//     `!wr_ack_valid_q`, are ILLEGAL (the `fifo_reg` pop contract, carried
//     through).
//   - THE WRITE-ACK QUEUE IS GUARANTEED-ACCEPT. §5.3.3 requires the L1 to drain
//     write acks unconditionally, at most one per cycle, EVERY cycle — the
//     deadlock rule. Under that contract occupancy never exceeds one; the queue
//     is WRITE_Q_DEPTH deep anyway (see the sizing arguments).
//
// ---------------------------------------------------------------------
// QUEUE SIZING ARGUMENTS
//
//   - Internal read queue, DEPTH = MAX_READ_IDS (12). The id-uniqueness ceiling
//     above. Exact, not conservative.
//   - Issued-read-address queue, DEPTH = MAX_READ_IDS (12). Holds one entry per
//     read the wrapper has taken but not yet returned — a subset of the same
//     ceiling. This queue exists because the wrapper's response channel carries
//     {id, data} and NOT the address (deliberately: the wrapper is the protocol
//     layer and Avalon read returns carry no address), while §5.6's ack/response
//     contract has the L1 pairing completions with line addresses. Returns are
//     strictly in issue order (§5.6.1: the MPFE restores per-port order), which
//     is the same property the wrapper's own pending-id queue rests on, so the
//     pairing is head-to-head with no tag matching.
//   - Response-metadata queue, DEPTH = MAX_READ_IDS (12). Same ceiling; this is
//     the sim's documented response-queue bound (§5.6, "Read response queue").
//   - Write request queue, DEPTH = WRITE_Q_DEPTH (4). The restated
//     `write_buffer_depth` (§5.3.2). `wr_req_stall` is its `full_q`, which is
//     exactly the sim's `next_request_stall()`.
//   - Issued-write-address queue, DEPTH = WRITE_Q_DEPTH (4). Occupancy is at
//     most ONE: the wrapper serializes, so a write handed over is the only one
//     in flight until its ack, and the earliest a successor can be handed over
//     is the ack cycle itself (the wrapper returns to idle on the same edge that
//     arms the ack), on which this queue pushes and pops together. Depth 4 is a
//     4x cushion carried for uniformity with the write path's other queues, not
//     a computed bound.
//   - Write-ack queue, DEPTH = WRITE_Q_DEPTH (4). Acks are produced at most once
//     per burst (>= LINE_BEATS + 1 cycles apart) and drained unconditionally at
//     one per cycle (§5.3.3), so occupancy never exceeds one; same cushion.
//
// ---------------------------------------------------------------------
// WRAPPER-FACE ARBITRATION: READS STRICTLY OVER WRITES
//
// One request at a time crosses to `mem_bus_wrapper` (its engine is serialized
// — Avalon cannot post a read and a write concurrently on this port). When both
// queues have a head, the READ wins, unconditionally and without aging. This is
// the RTL form of the sim's reserved-read-region rule (§5.6, "Bounded request
// FIFO with reserved regions"): reads are never starved by writes, because a
// cache miss is latency-critical (a warp is blocked on it) while a write-through
// is fire-and-forget.
//
// ORDERING SAFETY OF THE REORDERING. Letting a read overtake a queued write
// cannot break the §5.4 same-address store->load guarantee. That guarantee rests
// on the write-through SET PIN (§5.3.1/§5.3.2): from the moment a write-through
// is queued until its ack returns, the line's set cannot be evicted and the line
// stays resident with the store's data merged in. A load to that line therefore
// HITS in the L1 for the whole window and generates no external read at all —
// so there is no read of that line for this arbiter to advance past. The only
// external read of a written line that can exist is one issued after the ack,
// and §5.6.1's same-port overlapping-address ordering puts that read behind the
// write at the memory controller. Reads that DO overtake queued writes are, by
// the pin argument, reads of different lines, for which no order is promised
// (§5.4's "Not guaranteed" cross-line entry).
//
// ---------------------------------------------------------------------
// AMBIGUITY 1 — `rd_slot_staged` is post-flop here, pre-flop in the sim.
//
// The sim's `next_read_request_staged()` peeks at the PulseReg's `next_` half:
// the copy engine, evaluating later in the same sweep, sees the claim the cache
// staged THIS cycle and yields the slot before staging its own. In RTL the slot
// arrives already registered (REGISTERED forward is the tree's law), so the
// earliest this module can report a claim is the cycle the claim is presented —
// one cycle later than the sim's peek relative to the deciding client. This
// output therefore means "the read slot carries a claim THIS cycle"; a second
// client's yield decision is combinational and happens one cycle earlier, in
// the cluster that muxes the two clients onto these wires. The wire is exported
// here so that arbitration term has one home and the sim surface has a
// one-to-one RTL counterpart; it is UNEXERCISED until the copy engine exists,
// and the exact cluster-level wiring is a stage-2 decision.
module lsu_mem_if (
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

    assign rd_slot_staged = rd_req_valid_q;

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
    assign wr_q_push = wr_req_valid_q && !wr_req_stall;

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

    assign req_free  = !req_valid_q || !req_stall;
    assign take_rd   = req_free && rd_q_head_valid_q;
    assign take_wr   = req_free && !rd_q_head_valid_q && wr_q_head_valid_q;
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
            fill_data_valid_q <= 1'b0;
        end else begin
            fill_data_valid_q <= resp_valid_q;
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
        .push_data    (wr_iss_head_q),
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
