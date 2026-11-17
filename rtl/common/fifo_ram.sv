// fifo_ram: synchronous FIFO with a show-ahead REGISTERED head and its bulk in a prim_ram_sdp
// instance, for queues too deep to flop. No governing spec section; no sim counterpart.
// Port-compatible with fifo_reg and fifo_mlab (same ports, semantics, WIDTH and DEPTH): a queue
// re-points by module name alone, and a contract change lands in all three files. There is no
// EN_REPL here; an instance re-pointed to this module drops its override.
//
// Ports: push / push_data REGISTERED forward in. head_valid_q / head_data_q and the occupancy
// outputs REGISTERED forward; neither push_data nor the RAM read data reaches them
// combinationally. pop COMBINATIONAL backward from the head's consumer. stall COMBINATIONAL
// backward (the writeback-stall freeze): a stalled cycle changes no register and accesses no RAM.
// Illegal and unguarded, so the producer makes both structurally impossible: push while
// full_q (even with a same-cycle pop), and pop while !head_valid_q.
// Parameters: DEPTH >= 4 (unguarded; the output path alone holds three entries). The RAM has
// 2**$clog2(DEPTH) rows so its pointers wrap by truncation.
//
// Invariants:
// 1. ram_cnt_q > 0 implies skid_valid_q || bus_valid_q: the RAM is never the second entry.
// 2. Push to an empty FIFO shows at the head the next cycle; pop at occupancy >= 2 shows the
//    next entry the next cycle; push and pop together work at occupancy 1..DEPTH-1.
// 3. A read issues only when the bus is empty or its datum is captured the same cycle.
// 4. ram_cnt_q <= DEPTH - 2, so a read and a write never address the same row.
// 5. Strict FIFO order; entries never reorder.
//
// Design note: resources/rtl_units/fifo_ram.md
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

    // Occupancy out (REGISTERED forward). size_q counts accepted, not-yet-popped
    // entries wherever they sit (head, skid, bus, RAM). pushes_q counts accepted
    // pushes and wraps: in-flight = issued - pushes_q is exact in modular
    // arithmetic, since it is bounded by DEPTH and the counter is one bit wider.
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
        .OUTPUT_REG(0)                  // only read state is rd_s1_q, written on ren
    ) u_store (
        .clk    (clk),
        .wen    (ram_wr_fire),
        .waddr  (wr_ptr_q),
        .wdata  (push_data),
        .ren    (rd_issue),
        .raddr  (rd_ptr_q),
        .rdata_q(ram_rdata)
    );

    // Entries entering the output path this cycle, oldest first. ins1 (a bypassed push
    // behind the bus datum) fires only when head and skid are both free.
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
    // no-reset: head_data_q / skid_data_q are consumed only under head_valid_q /
    // skid_valid_q (both reset above). They are the registers that capture the RAM read bus.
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
