// fifo_mlab — synchronous FIFO with a show-ahead (first-word-fall-through)
// REGISTERED head, storing its entries in one prim_ram_mlab LUTRAM bank. The
// form for WIDE-SHALLOW queues: a record too wide to flop at depth (fifo_reg
// would spend DEPTH x WIDTH registers plus a full-width shift network) and too
// shallow to earn M10K blocks (fifo_ram prices a word by ceil(WIDTH/40) blocks
// whatever the depth). At DEPTH <= 32 the MLAB ring costs ceil(WIDTH/20)
// memory LABs and the head register alone is flops.
//
// **Port-compatible with fifo_reg and fifo_ram**: the three modules expose the
// identical PORT list with identical semantics and share the WIDTH / DEPTH
// parameters, so a queue may be re-pointed between them by changing the module
// name alone (fifo_reg's EN_REPL knob is physical-only and has no counterpart
// here — an instance that overrides it drops the override when it re-points).
// Any change to the contract below must land in all three files. This sibling
// alone constrains DEPTH to a power of two of at most 32 (the ring pointers
// wrap by truncation, and only DEPTH <= 32 — one MLAB row bank — is
// fit-confirmed for prim_ram_mlab); a queue that outgrows 32 rows re-points to
// fifo_ram.
//
// ---------------------------------------------------------------------
// The show-ahead contract (identical to fifo_reg's / fifo_ram's)
//
//   - REGISTERED head. head_valid_q / head_data_q are flop outputs — there is
//     no combinational path from push / push_data to either.
//   - PUSH -> HEAD VISIBILITY IS 1 CYCLE WHEN EMPTY: a push accepted at cycle
//     T on an empty FIFO shows at the head during T+1 (the bypass arm below).
//   - POP -> NEXT HEAD IS 1 CYCLE AT OCCUPANCY >= 2: the head register
//     captures the next entry off the asynchronous read port on the pop
//     cycle, so entry #2 shows during T+1.
//   - Same-cycle push and pop work at every LEGAL occupancy (1..DEPTH-1: at 0
//     the pop is illegal, at DEPTH the push is illegal — the push-while-full
//     prohibition below is deliberate and unconditional, with no carve-out
//     for a simultaneous pop).
//   - The queue is strictly first-in-first-out; entries never reorder.
//
// INTERFACE LEGALITY (undefined behavior, deliberately unguarded):
//   - `push` while `full_q` is ILLEGAL.
//   - `pop` while `!head_valid_q` is ILLEGAL.
// There is no silent-drop or silent-duplicate logic to absorb either — the
// producer must make both structurally impossible, typically with an occupancy
// gate reading size_q / pushes_q and a head-gated pop.
//
// STRUCTURE. Every accepted entry is written into the ring at wr_ptr_q; the
// head entry lives at rd_ptr_q AND is mirrored in the head_data_q register
// (the ring keeps the head's slot until the pop advances rd_ptr_q past it —
// nothing ever reads a popped slot again). Each non-stalled cycle the head
// register re-captures the entry that will be the head next cycle:
//   - from `push_data` directly (the BYPASS) when this cycle's push lands in
//     an otherwise-empty queue — i.e. occupancy net of a same-cycle pop is
//     zero, which is exactly the case where the ring slot being read is the
//     slot being written and prim_ram_mlab's same-address prohibition binds;
//   - from the asynchronous read port at rd_ptr_q + pop_fire otherwise. The
//     read is combinational ([H]/prim_ram_mlab artifact 4), so the captured
//     value is the ring content this cycle and the boundary published to the
//     consumer is still this module's own register.
// The same-address obligation is discharged structurally: the non-bypass
// capture reads an entry that survives this cycle's pop (occupancy after pop
// >= 1), and the write targets the slot BEHIND the live entries, so the two
// pointers coincide only in the bypass case — where the read is not captured.
//
// FREEZE. Every register — head, pointers, counters — is enabled by
// tick_en = !stall, and the ring write is gated by push_fire (itself
// tick_en-qualified), so a frozen cycle is a complete no-op that re-evaluates
// identically once the stall clears.
module fifo_mlab #(
    parameter int unsigned WIDTH = 32,
    parameter int unsigned DEPTH = 16   // power of two, 2..32 (see header)
) (
    input  logic                          clk,
    input  logic                          rst_n,

    // Push in (REGISTERED forward: the producer's flop outputs). Illegal
    // while full_q.
    input  logic                          push,
    input  logic [WIDTH-1:0]              push_data,

    // Head out (REGISTERED forward, show-ahead).
    output logic                          head_valid_q,
    output logic [WIDTH-1:0]              head_data_q,

    // Occupancy out (REGISTERED forward). size_q counts every accepted,
    // not-yet-popped entry; pushes_q is a free-running count of accepted
    // pushes that WRAPS — a producer computing in-flight = its own issued
    // total minus pushes_q must use modular arithmetic, which is exact
    // because the difference is bounded by DEPTH and the counter is a bit
    // wider than DEPTH needs.
    output logic                          full_q,
    output logic [$clog2(DEPTH+1)-1:0]    size_q,
    output logic [$clog2(DEPTH+1):0]      pushes_q,

    // Backward control in (COMBINATIONAL: producer = the consumer that owns
    // the head, consumer = this FIFO). Illegal while !head_valid_q.
    input  logic                          pop,

    // Backward control in (COMBINATIONAL: producer = the global
    // writeback-stall freeze, consumer = every register in this unit).
    input  logic                          stall
);

    localparam int CNT_W  = $clog2(DEPTH + 1);
    localparam int PUSH_W = CNT_W + 1;
    localparam int PTR_W  = $clog2(DEPTH);

    localparam logic [CNT_W-1:0]  CNT_ONE  = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [PUSH_W-1:0] PUSH_ONE = {{(PUSH_W-1){1'b0}}, 1'b1};
    localparam logic [PTR_W-1:0]  PTR_ONE  = {{(PTR_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0]  CNT_FULL = DEPTH[CNT_W-1:0];

    // Static assert idiom (fifo_reg precedent): DEPTH must be a power of two
    // in 2..32 — the pointers wrap by truncation, and prim_ram_mlab is
    // fit-confirmed only to one 32-row bank.
    generate
    if (DEPTH < 2 || DEPTH > 32 || (DEPTH & (DEPTH - 1)) != 0) begin : g_depth_guard
        fifo_mlab_depth_must_be_a_power_of_two_between_two_and_thirty_two
            u_static_assert ();
    end
    endgenerate

    logic tick_en;
    assign tick_en = !stall;

    logic push_fire;
    logic pop_fire;
    assign push_fire = push && tick_en;
    assign pop_fire  = pop  && tick_en;

    // ---- pointers and occupancy --------------------------------------------
    logic [PTR_W-1:0] wr_ptr_q;
    logic [PTR_W-1:0] rd_ptr_q;

    logic [CNT_W-1:0] size_d;
    always_comb begin
        size_d = size_q;
        if (push_fire && !pop_fire) begin
            size_d = size_q + CNT_ONE;
        end else if (pop_fire && !push_fire) begin
            size_d = size_q - CNT_ONE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            head_valid_q <= 1'b0;
            size_q       <= '0;
            full_q       <= 1'b0;
            pushes_q     <= '0;
            wr_ptr_q     <= '0;
            rd_ptr_q     <= '0;
        end else if (tick_en) begin
            head_valid_q <= (size_d != '0);
            size_q       <= size_d;
            full_q       <= (size_d == CNT_FULL);
            if (push_fire) begin
                pushes_q <= pushes_q + PUSH_ONE;
                wr_ptr_q <= wr_ptr_q + PTR_ONE;
            end
            if (pop_fire) begin
                rd_ptr_q <= rd_ptr_q + PTR_ONE;
            end
        end
    end

    // ---- the ring ----------------------------------------------------------
    // Occupancy net of this cycle's pop; zero means a same-cycle push (if any)
    // becomes the head — the bypass case, and the only case where the capture
    // address could name the slot being written.
    logic [CNT_W-1:0] live_after_pop;
    assign live_after_pop = pop_fire ? (size_q - CNT_ONE) : size_q;

    logic bypass;
    assign bypass = push_fire && (live_after_pop == '0);

    // Next head's ring slot: the current head advances past a popped entry.
    logic [PTR_W-1:0] cap_ptr;
    assign cap_ptr = pop_fire ? (rd_ptr_q + PTR_ONE) : rd_ptr_q;

    logic [WIDTH-1:0] ring_rdata;
    prim_ram_mlab #(
        .WIDTH (WIDTH),
        .DEPTH (DEPTH)
    ) u_ring (
        .clk   (clk),
        .wen   (push_fire),
        .waddr (wr_ptr_q),
        .wdata (push_data),
        .raddr (cap_ptr),
        .rdata (ring_rdata)
    );

    // ---- the head register (the show-ahead capture) ------------------------
    // no-reset: head_data_q is only consumed under head_valid_q (reset). The
    // capture enable admits every cycle the queue is non-empty after this
    // cycle resolves — re-capturing an unmoved head reloads the identical ring
    // word, and the bypass arm substitutes push_data exactly when the ring
    // read would collide with the write (see STRUCTURE).
    always_ff @(posedge clk) begin
        if (tick_en && (size_d != '0)) begin
            head_data_q <= bypass ? push_data : ring_rdata;
        end
    end

endmodule
