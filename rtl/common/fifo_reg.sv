// fifo_reg — synchronous FIFO with a show-ahead (first-word-fall-through)
// REGISTERED head, storing its entries in a register file. The form for
// shallow queues, where DEPTH x WIDTH is small enough to flop and a block RAM
// would be waste (and, at these depths, would be an MLAB the fitter inferred
// behind the design's back — rtl/CLAUDE.md rule 2 puts all storage inference
// in rtl/prim/, so rtl/common/ either flops it or instantiates a wrapper).
//
// **Port-compatible with fifo_ram**: the two modules expose the identical
// parameter and port list with identical semantics, so a queue may be
// re-pointed from one to the other by changing the module name alone. Pick
// fifo_reg when the storage fits comfortably in registers, fifo_ram (which
// backs its bulk with a prim_ram_sdp instance) when it warrants a block RAM.
// Any change to the contract below must land in both files.
//
// ---------------------------------------------------------------------
// The show-ahead contract (identical to fifo_ram's)
//
//   - REGISTERED head. head_valid_q / head_data_q are flop outputs — the head
//     data IS entry_q[0]'s register, wired straight out. There is no
//     combinational path from push / push_data to either.
//   - PUSH -> HEAD VISIBILITY IS 1 CYCLE WHEN EMPTY: a push accepted at cycle
//     T on an empty FIFO lands in entry_q[0] and shows at the head during T+1.
//   - POP -> NEXT HEAD IS 1 CYCLE AT OCCUPANCY >= 2: the entries shift toward
//     the head on the pop cycle, so entry 1 becomes the head during T+1.
//   - Same-cycle push and pop work at every LEGAL occupancy (1..DEPTH-1: at 0
//     the pop is illegal, at DEPTH the push is illegal — the push-while-full
//     prohibition below is deliberate and unconditional, with no carve-out
//     for a simultaneous pop, so producers need no full-and-popping special
//     case).
//   - The queue is strictly first-in-first-out; entries never reorder.
//
// INTERFACE LEGALITY (undefined behavior, deliberately unguarded):
//   - `push` while `full_q` is ILLEGAL.
//   - `pop` while `!head_valid_q` is ILLEGAL.
// There is no silent-drop or silent-duplicate logic to absorb either — a FIFO
// that quietly discards is a FIFO whose bugs surface far from their cause. The
// producer must make both structurally impossible, typically with an
// occupancy gate reading size_q / pushes_q and a head-gated pop.
//
// STRUCTURE. entry_q[0] is the head; a pop shifts every entry down one slot
// and a push writes the tail slot (size_q, or size_q-1 when a pop retires the
// head the same cycle), so the array is always compacted at the head end. The
// shift is DEPTH x WIDTH flops of mux — cheap while DEPTH is small, which is
// the whole reason the fifo_ram sibling exists.
//
// FREEZE. Every register — entries, valid, counters — is enabled by
// tick_en = !stall, so a frozen cycle is a complete no-op that re-evaluates
// identically once the stall clears.
module fifo_reg #(
    parameter int unsigned WIDTH = 32,
    parameter int unsigned DEPTH = 16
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

    localparam int DEPTH_I = DEPTH;
    localparam int CNT_W   = $clog2(DEPTH + 1);
    localparam int PUSH_W  = CNT_W + 1;

    localparam logic [CNT_W-1:0]  CNT_ONE  = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [PUSH_W-1:0] PUSH_ONE = {{(PUSH_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0]  CNT_FULL = DEPTH[CNT_W-1:0];

    logic tick_en;
    assign tick_en = !stall;

    logic [WIDTH-1:0] entry_q [DEPTH];

    logic push_fire;
    logic pop_fire;
    assign push_fire = push && tick_en;
    assign pop_fire  = pop  && tick_en;

    // Slot the incoming entry occupies, as a one-hot write enable: the tail
    // after this cycle's pop has shifted everything down.
    logic [CNT_W-1:0]  ins_idx;
    logic [DEPTH-1:0]  ins_oh;
    assign ins_idx = pop_fire ? (size_q - CNT_ONE) : size_q;
    assign ins_oh  = push_fire ? ({{(DEPTH-1){1'b0}}, 1'b1} << ins_idx) : '0;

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

        // no-reset: entry_q[gi] is only consumed at indices below size_q
        // (reset above), through head_data_q's qualifier head_valid_q.
        always_ff @(posedge clk) begin
            if (tick_en) begin
                if (ins_oh[gi]) begin
                    entry_q[gi] <= push_data;
                end else if (pop_fire && (gi != DEPTH_I - 1)) begin
                    entry_q[gi] <= entry_q[NEXT];
                end
            end
        end
    end
    endgenerate

    // REGISTERED forward: entry_q[0]'s flop output, no logic in between.
    assign head_data_q = entry_q[0];

endmodule
