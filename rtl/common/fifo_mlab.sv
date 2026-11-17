// fifo_mlab: synchronous FIFO with a show-ahead REGISTERED head and its entries in one
// prim_ram_mlab LUTRAM ring, for wide-shallow queues. No governing spec section; no sim
// counterpart.
// Port-compatible with fifo_reg and fifo_ram (same ports, semantics, WIDTH and DEPTH): a queue
// re-points by module name alone, and a contract change lands in all three files. EN_REPL
// (here and in fifo_reg) is physical only; a re-point to fifo_ram drops it.
//
// Ports: push / push_data REGISTERED forward in. head_valid_q / head_data_q and the occupancy
// outputs REGISTERED forward. pop COMBINATIONAL backward from the head's consumer; it reaches
// only the head-capture enable. stall COMBINATIONAL backward (the writeback-stall freeze): a
// stalled cycle changes no register and writes no ring entry.
// Illegal and unguarded, so the producer makes both structurally impossible: push while
// full_q (even with a same-cycle pop), and pop while !head_valid_q.
// Parameters: DEPTH a power of two in 2..32, since the pointers wrap by truncation (a deeper
// queue uses fifo_ram); 1 <= EN_REPL <= WIDTH. Both elaboration-guarded.
//
// Invariants:
// 1. Push to an empty FIFO shows at the head the next cycle; pop at occupancy >= 2 shows the
//    next entry the next cycle; push and pop together work at occupancy 1..DEPTH-1.
// 2. The ring read address is the register rd_nxt_q == rd_ptr_q + 1, never steered by the pop.
// 3. The ring read is captured only on a promote, when it never addresses the slot written.
// 4. Strict FIFO order; entries never reorder.
//
// Design note: resources/rtl_units/fifo_mlab.md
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

    // Occupancy out (REGISTERED forward). size_q counts accepted, not-yet-popped
    // entries. pushes_q counts accepted pushes and wraps: in-flight = issued -
    // pushes_q is exact in modular arithmetic, since it is bounded by DEPTH and
    // the counter is one bit wider than DEPTH needs.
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

    // Static asserts: DEPTH is a power of two in 2..32; every EN_REPL band owns at least
    // one bit.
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

    // The bypass verdict (this cycle's push becomes the head), named for fifo_mlab_sva;
    // no synthesized logic reads it.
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
    // no-reset: head_data_q is consumed only under head_valid_q (reset). The head loads
    // on a bypass (push data) or a promote (ring data) and holds otherwise.
    //
    // Per-band registered predicates of size_q, written from size_d. Registered, not
    // combinational: equivalent combinational copies merge back into one driver despite
    // dont_touch (rtl/CLAUDE.md rule 7), while distinct flops give each band its own LUT.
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

    // Head-capture enable and arm select per band; pop is their only late input.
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
