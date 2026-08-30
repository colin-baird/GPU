// fifo_reg — synchronous FIFO with a show-ahead (first-word-fall-through)
// REGISTERED head, storing its entries in a register file. The form for
// shallow queues, where DEPTH x WIDTH is small enough to flop and a block RAM
// would be waste (and, at these depths, would be an MLAB the fitter inferred
// behind the design's back — rtl/CLAUDE.md rule 2 puts all storage inference
// in rtl/prim/, so rtl/common/ either flops it or instantiates a wrapper).
//
// **Port-compatible with fifo_ram and fifo_mlab**: the three modules expose
// the identical PORT list with identical semantics and share the WIDTH /
// DEPTH parameters, so a queue may be re-pointed between them by changing the
// module name alone. fifo_reg accepts ONE extra parameter, EN_REPL, which is
// a physical tuning knob with no behavioral effect at any legal value (see
// below); fifo_mlab carries its own EN_REPL for the same fan-out shape at
// its head capture, while fifo_ram has none — a queue that overrides it
// drops the override when it re-points to fifo_ram. Pick fifo_reg when the storage
// fits comfortably in registers, fifo_mlab for a wide-shallow record at a
// power-of-two DEPTH of at most 32 (one prim_ram_mlab ring), fifo_ram (which
// backs its bulk with a prim_ram_sdp instance) when the queue warrants a
// block RAM. Any change to the contract below must land in all three files.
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
//
// ---------------------------------------------------------------------
// EN_REPL: the entry-enable fan-out knob (PHYSICAL ONLY)
//
// The pop decision and the insertion one-hot steer EVERY entry flop: ins_oh[i]
// selects push_data against the shift source at all WIDTH bits of slot i, and
// pop_fire enables the shift on every non-tail slot. At a wide WIDTH that is
// one net into thousands of loads, and the resulting routing tail shows up as
// a timing family with almost no logic depth in it — the shape a replicated
// driver fixes and a pipeline cut cannot.
//
// EN_REPL splits the entry array into that many equal-as-possible BANDS of
// bits, band b owning [b*WIDTH/EN_REPL, (b+1)*WIDTH/EN_REPL), and gives each
// band its own copy of the whole enable cone — tick_en, push_fire, pop_fire,
// the insertion index and the one-hot — derived from the identical inputs and
// held apart by a `keep` attribute, which is what stops synthesis from
// common-subexpressioning the copies back into one net. Every band is
// bit-for-bit the same logic on the same cycle, so EN_REPL is invisible to the
// contract above, to the bound SVA, and to every TB: it changes how many
// physical nodes drive the array, nothing else.
//
// DEFAULT 1 IS TODAY'S SINGLE NET. Band 0's copies are also what the occupancy
// counters read, so at EN_REPL = 1 the netlist is one enable cone exactly as it
// was before the knob existed. Raising it is a per-instance decision justified
// by that instance's load count.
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
    localparam int WIDTH_I = WIDTH;
    localparam int REPL_I  = EN_REPL;
    localparam int CNT_W   = $clog2(DEPTH + 1);
    localparam int PUSH_W  = CNT_W + 1;

    localparam logic [CNT_W-1:0]  CNT_ONE  = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [PUSH_W-1:0] PUSH_ONE = {{(PUSH_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0]  CNT_FULL = DEPTH[CNT_W-1:0];

    // Static assert idiom: an instance of a module that does not exist, so a
    // violated guard fails elaboration under the assertion's NAME (Verilator
    // MODMISSING, Quartus error 12006) and costs nothing when it holds. Every
    // band owns at least one bit.
    genvar gb;
    generate
    if ((REPL_I < 1) || (REPL_I > WIDTH_I)) begin : g_repl_guard
        fifo_reg_en_repl_must_be_between_one_and_width u_static_assert ();
    end
    endgenerate

    logic tick_en;
    assign tick_en = !stall;

    logic [WIDTH-1:0] entry_q [DEPTH];

    // The entry-enable cone, once per band. `keep` is what makes the
    // replication physical: without it synthesis recognizes EN_REPL identical
    // expressions and merges them back into the single net the knob exists to
    // avoid. Band 0's copies are the ones the occupancy logic reads, so
    // EN_REPL = 1 leaves exactly one cone.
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
            // Band gb of this slot, driven by band gb's own copy of the
            // enables. The split is exact when EN_REPL divides WIDTH and off
            // by at most one bit otherwise; at EN_REPL = 1 it is the whole
            // entry.
            localparam int B_LSB = (gb * WIDTH_I) / REPL_I;
            localparam int B_W   = (((gb + 1) * WIDTH_I) / REPL_I) - B_LSB;

            // no-reset: entry_q[gi] is only consumed at indices below size_q
            // (reset above), through head_data_q's qualifier head_valid_q.
            //
            // The freeze needs no gate of its own: both arms below are already
            // qualified by tick_en through push_fire_x / pop_fire_x, so a
            // stalled cycle writes nothing.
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
