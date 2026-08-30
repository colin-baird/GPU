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
// name alone. Like fifo_reg, this sibling accepts a physical-only EN_REPL
// parameter (below) with no behavioral effect at any legal value; an instance
// that overrides it drops the override when it re-points to fifo_ram.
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
// nothing ever reads a popped slot again). The ring's asynchronous read port
// is addressed by a REGISTER — rd_nxt_q, the slot BEHIND the head — on every
// cycle, so the pop steers no address: the read is combinational
// ([H]/prim_ram_mlab artifact 4) off a value that stood at the clock edge,
// and its data is a function of committed state alone. The head register
// LOADS on exactly two cycles and HOLDS on every other:
//   - from `push_data` directly (the BYPASS) when this cycle's push lands in
//     an otherwise-empty queue — i.e. occupancy net of a same-cycle pop is
//     zero, which is exactly the case where the slot being read is (or is
//     beside) the slot being written and prim_ram_mlab's same-address
//     prohibition binds;
//   - from the read port (the PROMOTE) when a pop retires the head at
//     occupancy >= 2, so the slot behind it becomes the head.
// The data select between the two arms reads `size_q` alone (the push is the
// next head whenever the ring holds at most the head), so the pop — a
// COMBINATIONAL backward input whose cone is the consumer's — reaches only
// the capture ENABLE, one LUT ahead of the flop, never the LUTRAM address or
// the data path. The same-address obligation is discharged structurally: the
// PROMOTE reads the slot behind a head that had at least one entry behind
// it, and the write targets the slot BEHIND the live entries, so the two
// pointers coincide only when occupancy is 1 — where the read is never
// captured (a same-cycle push at occupancy 1 either bypasses, with a pop, or
// leaves the head standing, without one).
//
// FREEZE. Every register — head, pointers, counters — is enabled by
// tick_en = !stall, and the ring write is gated by push_fire (itself
// tick_en-qualified), so a frozen cycle is a complete no-op that re-evaluates
// identically once the stall clears.
//
// EN_REPL — the head-capture fan-out knob (PHYSICAL ONLY, the fifo_reg
// precedent). The capture enable (a bypass or a promote this cycle) and the
// arm select (push versus ring) steer EVERY head bit — at a wide WIDTH that
// is two nets into a thousand-plus loads, a routing tail with almost no
// logic depth in it. EN_REPL splits the head register into that many
// equal-as-possible BANDS, each with its own `keep`-held copy of the
// enable/select cone off its own registered occupancy predicates. Every band
// is bit-for-bit the same logic on the same cycle, so the knob is invisible to
// the contract and to every TB. Default 1 is the single net the module has always had.
module fifo_mlab #(
    parameter int unsigned WIDTH = 32,
    parameter int unsigned DEPTH = 16,  // power of two, 2..32 (see header)
    // Head-capture-cone replicas. 1 <= EN_REPL <= WIDTH (elaboration-guarded).
    parameter int unsigned EN_REPL = 1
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

    localparam int WIDTH_I = WIDTH;
    localparam int REPL_I  = EN_REPL;

    // Static assert idiom (fifo_reg precedent): DEPTH must be a power of two
    // in 2..32 — the pointers wrap by truncation, and prim_ram_mlab is
    // fit-confirmed only to one 32-row bank. Every EN_REPL band owns at
    // least one bit.
    generate
    if (DEPTH < 2 || DEPTH > 32 || (DEPTH & (DEPTH - 1)) != 0) begin : g_depth_guard
        fifo_mlab_depth_must_be_a_power_of_two_between_two_and_thirty_two
            u_static_assert ();
    end
    if ((REPL_I < 1) || (REPL_I > WIDTH_I)) begin : g_repl_guard
        fifo_mlab_en_repl_must_be_between_one_and_width u_static_assert ();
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
    // The slot behind the head, kept as a register so the ring's read
    // address is zero-logic off the clock edge: rd_nxt_q == rd_ptr_q + 1 on
    // every cycle (both advance together on a pop).
    logic [PTR_W-1:0] rd_nxt_q;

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
            rd_nxt_q     <= PTR_ONE;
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
                rd_nxt_q <= rd_nxt_q + PTR_ONE;
            end
        end
    end

    // ---- the ring ----------------------------------------------------------
    // Occupancy net of this cycle's pop; zero means a same-cycle push (if any)
    // becomes the head — the bypass case.
    logic [CNT_W-1:0] live_after_pop;
    assign live_after_pop = pop_fire ? (size_q - CNT_ONE) : size_q;

    // The bypass verdict, as band 0 computes it — retained as a named net
    // for the bound checker (fifo_mlab_sva observes it; nothing in the
    // synthesized module reads it once the banded copies drive the head).
    /* verilator lint_off UNUSEDSIGNAL */
    logic bypass;
    /* verilator lint_on UNUSEDSIGNAL */
    assign bypass = push_fire && (live_after_pop == '0);

    // The capture address: the slot behind the head, a register (above).
    logic [PTR_W-1:0] cap_ptr;
    assign cap_ptr = rd_nxt_q;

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
    // head loads on a bypass (the push becomes the head) or a promote (a pop
    // at occupancy >= 2 makes the slot behind the head the head) and holds
    // otherwise; the arm is `take_push_x` — the ring holds at most the head,
    // so a push accepted this cycle is the next head — which a promote never
    // selects (it needs occupancy >= 2) and a bypass always does (it needs
    // occupancy net of the pop to be zero, i.e. at most one entry standing).
    //
    // THE POP IS THE ONLY LATE INPUT, and it reaches exactly one LUT ahead of
    // the head flops: the enable is `pop ? (push && size == 1 || size >= 2)
    // : (push && size == 0)`, and the three occupancy predicates it reads are
    // REGISTERED, one copy per EN_REPL band (written from size_d, so each
    // describes this cycle's size_q). Registered copies rather than derived
    // ones because a synthesizer merges equivalent combinational copies back
    // into one driver and re-derives the kept nets through a buffer chain —
    // Vivado does exactly that under `dont_touch` — whereas distinct flops
    // held apart by `dont_merge` / `dont_touch` give every band a LUT no
    // other band's is equivalent to. The unbanded `bypass` net above is what
    // the SVA observes; every band's enable folds the same verdict.
    (* dont_merge, dont_touch = "yes" *) logic [EN_REPL-1:0] eq0_x_q;  // size_q == 0
    (* dont_merge, dont_touch = "yes" *) logic [EN_REPL-1:0] eq1_x_q;  // size_q == 1
    (* dont_merge, dont_touch = "yes" *) logic [EN_REPL-1:0] ge2_x_q;  // size_q >= 2

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            eq0_x_q <= {EN_REPL{1'b1}};
            eq1_x_q <= '0;
            ge2_x_q <= '0;
        end else if (tick_en) begin
            eq0_x_q <= {EN_REPL{(size_d == '0)}};
            eq1_x_q <= {EN_REPL{(size_d == CNT_ONE)}};
            ge2_x_q <= {EN_REPL{(size_d[CNT_W-1:1] != '0)}};
        end
    end

    (* keep = 1 *) logic [EN_REPL-1:0] cap_en_x;
    (* keep = 1 *) logic [EN_REPL-1:0] take_push_x;

    genvar gb;
    generate
    for (gb = 0; gb < REPL_I; gb++) begin : g_cap_band
        localparam int B_LSB = (gb * WIDTH_I) / REPL_I;
        localparam int B_W   = (((gb + 1) * WIDTH_I) / REPL_I) - B_LSB;

        assign take_push_x[gb] = !ge2_x_q[gb];
        assign cap_en_x[gb]    = tick_en &&
            (pop ? ((push && eq1_x_q[gb]) || ge2_x_q[gb]) : (push && eq0_x_q[gb]));

        always_ff @(posedge clk) begin
            if (cap_en_x[gb]) begin
                head_data_q[B_LSB +: B_W] <= take_push_x[gb]
                    ? push_data[B_LSB +: B_W]
                    : ring_rdata[B_LSB +: B_W];
            end
        end
    end
    endgenerate

endmodule
