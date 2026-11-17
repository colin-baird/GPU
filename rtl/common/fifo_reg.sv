// fifo_reg: synchronous FIFO with a show-ahead REGISTERED head and flopped entry storage, for
// queues shallow enough to flop. No governing spec section; no sim counterpart.
// Port-compatible with fifo_ram and fifo_mlab (same ports, semantics, WIDTH and DEPTH): a queue
// re-points by module name alone, and a contract change lands in all three files. EN_REPL
// (here and in fifo_mlab) is physical only; a re-point to fifo_ram drops it.
//
// Ports: push / push_data REGISTERED forward in. head_valid_q / head_data_q and the occupancy
// outputs REGISTERED forward. pop COMBINATIONAL backward from the head's consumer. stall
// COMBINATIONAL backward (the writeback-stall freeze): a stalled cycle changes no register.
// Illegal and unguarded, so the producer makes both structurally impossible: push while
// full_q (even with a same-cycle pop), and pop while !head_valid_q.
// Parameters: 1 <= EN_REPL <= WIDTH (elaboration-guarded).
//
// Invariants:
// 1. A push to an empty FIFO shows at the head the next cycle; a pop at occupancy >= 2 shows
//    the next entry the next cycle; push and pop together work at occupancy 1..DEPTH-1.
// 2. entry_q[0] is the head and the array stays compacted at the head end: strict FIFO order.
// 3. EN_REPL bands the entries by bit, each band driven by its own copy of the enable cone from
//    identical inputs, so no legal value changes behavior. The copies carry attributes meant
//    to stop synthesis from merging them; whether they survive as separate drivers needs a fit.
module fifo_reg #(
    parameter int unsigned WIDTH = 32,
    parameter int unsigned DEPTH = 16,
    // Entry-enable replicas. 1 <= EN_REPL <= WIDTH (elaboration-guarded).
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

    localparam int DEPTH_I = DEPTH;
    localparam int WIDTH_I = WIDTH;
    localparam int REPL_I  = EN_REPL;
    localparam int CNT_W   = $clog2(DEPTH + 1);
    localparam int PUSH_W  = CNT_W + 1;

    localparam logic [CNT_W-1:0]  CNT_ONE  = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [PUSH_W-1:0] PUSH_ONE = {{(PUSH_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0]  CNT_FULL = DEPTH[CNT_W-1:0];

    // Static assert: 1 <= EN_REPL <= WIDTH, so every band owns at least one bit.
    genvar gb;
    generate
    if ((REPL_I < 1) || (REPL_I > WIDTH_I)) begin : g_repl_guard
        fifo_reg_en_repl_must_be_between_one_and_width u_static_assert ();
    end
    endgenerate

    logic tick_en;
    assign tick_en = !stall;

    logic [WIDTH-1:0] entry_q [DEPTH];

    // The entry-enable cone, one copy per band; band 0's copies also drive the occupancy
    // logic. Without the attributes synthesis recognizes the copies as equivalent and merges
    // them; on a net they keep only the net (rtl/CLAUDE.md rule 7). Timing-driven fan-out
    // split; its physical effect needs a fit.
    (* keep = 1, dont_touch = "yes" *) logic [EN_REPL-1:0] push_fire_x;
    (* keep = 1, dont_touch = "yes" *) logic [EN_REPL-1:0] pop_fire_x;
    (* keep = 1, dont_touch = "yes" *) logic [DEPTH-1:0]   ins_oh_x [EN_REPL];

    generate
    for (gb = 0; gb < REPL_I; gb++) begin : g_en_band
        // Slot the incoming entry occupies, as a one-hot write enable: the
        // tail after this cycle's pop has shifted everything down.
        logic [CNT_W-1:0] ins_idx;

        assign push_fire_x[gb] = push && tick_en;
        assign pop_fire_x[gb]  = pop  && tick_en;
        assign ins_idx         = pop_fire_x[gb] ? (size_q - CNT_ONE) : size_q;
        assign ins_oh_x[gb]    = push_fire_x[gb]
                               ? ({{(DEPTH-1){1'b0}}, 1'b1} << ins_idx)
                               : '0;
    end
    endgenerate

    logic push_fire;
    logic pop_fire;
    assign push_fire = push_fire_x[0];
    assign pop_fire  = pop_fire_x[0];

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
        end else if (tick_en) begin
            head_valid_q <= (size_d != '0);
            size_q       <= size_d;
            full_q       <= (size_d == CNT_FULL);
            if (push_fire) begin
                pushes_q <= pushes_q + PUSH_ONE;
            end
        end
    end

    genvar gi;
    generate
    for (gi = 0; gi < DEPTH_I; gi++) begin : g_entry
        // NEXT keeps the shift source in range at the tail slot, where the
        // shift arm is constant-false and synthesizes away.
        localparam int NEXT = (gi == DEPTH_I - 1) ? gi : gi + 1;

        for (gb = 0; gb < REPL_I; gb++) begin : g_band
            // Band gb of this slot, driven by band gb's enables. Band widths differ by
            // at most one bit; at EN_REPL = 1 the band is the whole entry.
            localparam int B_LSB = (gb * WIDTH_I) / REPL_I;
            localparam int B_W   = (((gb + 1) * WIDTH_I) / REPL_I) - B_LSB;

            // no-reset: entry_q[gi] is consumed only at indices below size_q (reset
            // above), through head_data_q's qualifier head_valid_q. Both arms are
            // tick_en-qualified through push_fire_x / pop_fire_x, so a stall writes nothing.
            always_ff @(posedge clk) begin
                if (ins_oh_x[gb][gi]) begin
                    entry_q[gi][B_LSB +: B_W] <= push_data[B_LSB +: B_W];
                end else if (pop_fire_x[gb] && (gi != DEPTH_I - 1)) begin
                    entry_q[gi][B_LSB +: B_W] <= entry_q[NEXT][B_LSB +: B_W];
                end
            end
        end
    end
    endgenerate

    // REGISTERED forward: entry_q[0]'s flop output, no logic in between.
    assign head_data_q = entry_q[0];

endmodule
