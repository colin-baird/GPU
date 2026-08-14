// fifo_ram — synchronous FIFO with a show-ahead (first-word-fall-through)
// REGISTERED head, storing its bulk in a prim_ram_sdp instance. The form for
// queues too deep to flop; its first customer is the tensor orchestrator's
// 128-entry command queue (spec §4.6.1), whose record is tensor_pkg's
// tensor_cmd_t.
//
// **Port-compatible with fifo_reg and fifo_mlab**: the three modules expose
// the identical parameter and port list with identical semantics, so a queue
// may be re-pointed between them by changing the module name alone. Pick
// fifo_reg when DEPTH x WIDTH is small enough to flop (the storage is a
// register file plus a shift), fifo_mlab for a wide-shallow record at a
// power-of-two DEPTH of at most 32 (the storage is one MLAB ring), fifo_ram
// when the queue warrants a block RAM. The physical-only EN_REPL knob the
// two flop-headed siblings carry has no counterpart here; an instance drops
// the override when it re-points to this module.
// Any change to the contract below must land in all three files.
//
// ---------------------------------------------------------------------
// The show-ahead contract
//
//   - REGISTERED head. head_valid_q / head_data_q are flop outputs. There is
//     no combinational path from push / push_data or from the RAM's read data
//     to either of them; a consumer reads the head the way it reads any
//     REGISTERED forward port.
//   - PUSH -> HEAD VISIBILITY IS 1 CYCLE WHEN EMPTY. A push accepted at cycle
//     T on an empty FIFO presents its data at the head during T+1, via the
//     RAM-bypass (cut-through) path below — it never makes the RAM round trip.
//   - POP -> NEXT HEAD IS 1 CYCLE AT OCCUPANCY >= 2. A pop accepted at cycle T
//     while size_q >= 2 presents the next entry at the head during T+1,
//     regardless of queue depth — the next entry is by invariant never still
//     in the RAM array (see "the RAM is never entry #2" below); the distinct
//     sub-cases are bypass, skid slot, and the RAM read bus. This is what the
//     read-ahead pointer and the three-slot output path buy.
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
// producer must make both structurally impossible: the tensor orchestrator's
// scheduler-side occupancy gate (spec §4.3) never issues past `full_q`, and the
// completion path only pops a head it can see.
//
// ---------------------------------------------------------------------
// Structure
//
//   push -----+--> bypass ------------------------------+
//             |                                          v
//             +--> prim_ram_sdp --> read bus (rd_s1_q) --+--> [skid] -> [head]
//
// Three slots can hold an entry outside the RAM: the head, the skid behind it,
// and the RAM's own read-data register ("the bus"). Entries are admitted to the
// RAM only when the head and skid are both occupied, so a short queue never
// touches the RAM at all, and read-ahead keeps the bus loaded whenever the RAM
// holds anything. The load-bearing state invariant, which is exactly what makes
// the 1-cycle pop-to-next-head promise hold, is:
//
//     ram_cnt_q > 0  =>  skid_valid_q || bus_valid_q
//
// i.e. the RAM is never the *second* entry in the queue. It is preserved by two
// rules: (a) a push may bypass the RAM only when the RAM is empty AND the
// output path has room for it behind anything arriving off the bus this cycle
// (so a bus datum and a bypassed push may BOTH land in the same cycle, oldest
// first, when the head and skid are both free); and (b) a read is issued
// whenever the RAM holds an unread entry and this cycle's bus datum, if any, is
// being captured.
//
// STORAGE DISCIPLINE (prim_ram_sdp at OUTPUT_REG=0). The wrapper's internal
// read pipeline has no clock enable at OUTPUT_REG=1, so a datum in its output
// stage would be pushed out from under a consumer frozen by `stall`. At
// OUTPUT_REG=0 the wrapper's only read state is rd_s1_q, which updates ONLY on
// a cycle with `ren` high — and `ren` here is gated by tick_en — so the RAM
// freezes with the FIFO. The FIFO-owned CE-gated fabric registers that capture
// rd_s1_q before a later read can overwrite it are head_data_q and
// skid_data_q; the `rd_issue` rule guarantees the capture happens no later
// than the cycle a new read is accepted:
//
//     a read is issued this cycle ONLY IF the bus is empty, or the bus datum
//     is captured into the output path this same cycle
//
// so an uncaptured bus datum simply parks in rd_s1_q (which holds indefinitely
// while `ren` is low) until the output path has room. Nothing is ever dropped.
//
// FREEZE. Every register in this module — pointers, counters, valid bits, head
// and skid data — is enabled by tick_en = !stall, and both RAM enables are
// gated with it. A frozen cycle accepts nothing, writes nothing, reads nothing
// and pops nothing, so it re-evaluates identically once the stall clears.
//
// SAME-ADDRESS READ-DURING-WRITE never occurs: a read is issued only when
// ram_cnt_q > 0, and the invariant above bounds ram_cnt_q at DEPTH-1 under
// legal input, so the read and write pointers cannot coincide. The wrapper
// leaves that collision UNDEFINED (prim_ram_sdp artifact 4) and this FIFO does
// not rely on it.
//
// PARAMETERS. DEPTH is the capacity in entries and must be >= 4 (the output
// path alone holds 3). The backing RAM is rounded up to 2**$clog2(DEPTH) rows
// so the pointers wrap naturally; at a power-of-two DEPTH there is no waste.
module fifo_ram #(
    parameter int unsigned WIDTH = 32,
    parameter int unsigned DEPTH = 128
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
    // not-yet-popped entry wherever it physically sits (head, skid, bus, RAM);
    // pushes_q is a free-running count of accepted pushes that WRAPS — a
    // producer computing in-flight = its own issued total minus pushes_q must
    // use modular arithmetic, which is exact because the difference is bounded
    // by DEPTH and the counter is a bit wider than DEPTH needs.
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

    localparam int CNT_W     = $clog2(DEPTH + 1);
    localparam int PUSH_W    = CNT_W + 1;
    localparam int AW        = $clog2(DEPTH);
    localparam int RAM_DEPTH = 2 ** AW;

    localparam logic [AW-1:0]     PTR_ONE  = {{(AW-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0]  CNT_ONE  = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [PUSH_W-1:0] PUSH_ONE = {{(PUSH_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0]  CNT_FULL = DEPTH[CNT_W-1:0];

    logic tick_en;
    assign tick_en = !stall;

    // ---- state -----------------------------------------------------------
    logic             skid_valid_q;
    logic [WIDTH-1:0] skid_data_q;
    logic             bus_valid_q;    // a read datum is parked on rd_s1_q
    logic [AW-1:0]    wr_ptr_q;
    logic [AW-1:0]    rd_ptr_q;       // read-ahead pointer
    logic [CNT_W-1:0] ram_cnt_q;      // entries written to RAM, not yet read

    // ---- accepted push / pop ---------------------------------------------
    logic push_fire;
    logic pop_fire;
    assign push_fire = push && tick_en;
    assign pop_fire  = pop  && tick_en;

    // Output-path occupancy AFTER this cycle's pop and BEFORE any insert. The
    // path compacts toward the head, so skid_after_pop implies head_after_pop
    // and "at least one free slot" is exactly !skid_after_pop.
    logic head_after_pop;
    logic skid_after_pop;
    assign head_after_pop = pop_fire ? skid_valid_q : head_valid_q;
    assign skid_after_pop = pop_fire ? 1'b0         : skid_valid_q;

    // ---- admission -------------------------------------------------------
    // The bus datum is the oldest entry outside the head/skid, so it takes the
    // first free slot; a bypassing push takes the one behind it.
    logic cap_fire;
    logic bypass_fire;
    logic rd_issue;
    logic ram_wr_fire;
    assign cap_fire    = bus_valid_q && !skid_after_pop;
    assign bypass_fire = push_fire && (ram_cnt_q == '0)
                         && (bus_valid_q ? !head_after_pop : !skid_after_pop);
    assign rd_issue    = tick_en && (ram_cnt_q != '0) && !(bus_valid_q && skid_after_pop);
    assign ram_wr_fire = push_fire && !bypass_fire;

    logic [WIDTH-1:0] ram_rdata;
    prim_ram_sdp #(
        .WIDTH     (WIDTH),
        .DEPTH     (RAM_DEPTH),
        .OUTPUT_REG(0)                  // see the header: freeze discipline
    ) u_store (
        .clk    (clk),
        .wen    (ram_wr_fire),
        .waddr  (wr_ptr_q),
        .wdata  (push_data),
        .ren    (rd_issue),
        .raddr  (rd_ptr_q),
        .rdata_q(ram_rdata)
    );

    // Entries entering the output path this cycle, oldest first. ins1 can only
    // fire when both slots are free, which is exactly when a bypass is allowed
    // to overtake nothing while the bus also unloads.
    logic             ins0_valid;
    logic [WIDTH-1:0] ins0_data;
    logic             ins1_valid;
    assign ins0_valid = cap_fire || bypass_fire;
    assign ins0_data  = cap_fire ? ram_rdata : push_data;
    assign ins1_valid = cap_fire && bypass_fire;

    // ---- occupancy -------------------------------------------------------
    logic [CNT_W-1:0] size_d;
    always_comb begin
        size_d = size_q;
        if (push_fire && !pop_fire) begin
            size_d = size_q + CNT_ONE;
        end else if (pop_fire && !push_fire) begin
            size_d = size_q - CNT_ONE;
        end
    end

    // ---- control state ---------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            head_valid_q <= 1'b0;
            skid_valid_q <= 1'b0;
            bus_valid_q  <= 1'b0;
            wr_ptr_q     <= '0;
            rd_ptr_q     <= '0;
            ram_cnt_q    <= '0;
            size_q       <= '0;
            full_q       <= 1'b0;
            pushes_q     <= '0;
        end else if (tick_en) begin
            head_valid_q <= head_after_pop || ins0_valid;
            skid_valid_q <= skid_after_pop || (head_after_pop ? ins0_valid : ins1_valid);
            bus_valid_q  <= rd_issue || (bus_valid_q && !cap_fire);

            if (ram_wr_fire) begin
                wr_ptr_q <= wr_ptr_q + PTR_ONE;
            end
            if (rd_issue) begin
                rd_ptr_q <= rd_ptr_q + PTR_ONE;
            end
            if (ram_wr_fire && !rd_issue) begin
                ram_cnt_q <= ram_cnt_q + CNT_ONE;
            end else if (rd_issue && !ram_wr_fire) begin
                ram_cnt_q <= ram_cnt_q - CNT_ONE;
            end

            size_q <= size_d;
            full_q <= (size_d == CNT_FULL);
            if (push_fire) begin
                pushes_q <= pushes_q + PUSH_ONE;
            end
        end
    end

    // ---- output-path datapath --------------------------------------------
    // no-reset: head_data_q / skid_data_q are only consumed under
    // head_valid_q / skid_valid_q (both reset above). These are also the
    // CE-gated fabric registers that capture the RAM read bus.
    always_ff @(posedge clk) begin
        if (tick_en) begin
            if (head_after_pop) begin
                if (pop_fire) begin
                    head_data_q <= skid_data_q;
                end
                if (!skid_after_pop && ins0_valid) begin
                    skid_data_q <= ins0_data;
                end
            end else begin
                if (ins0_valid) begin
                    head_data_q <= ins0_data;
                end
                if (ins1_valid) begin
                    skid_data_q <= push_data;
                end
            end
        end
    end

endmodule
