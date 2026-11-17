// fifo_async: dual-clock FIFO with a show-ahead REGISTERED read-side head, Gray pointers crossed
// through sync_2ff, and storage in a prim_ram_sdp_dc instance; the tree's way to move a data
// stream between clock domains (rtl_coding_standard.md § Clocking and reset distribution).
// Spec: §5.6.2 (the bridge crossings). Sim mirror: the crossing arithmetic in
// sim/src/timing/hbm_f2.cpp (hbm_cdc_latency_cycles).
// Deliberately not port-compatible with the single-clock FIFOs, so one cannot be silently
// substituted at a domain boundary.
//
// Write-domain ports: push / push_data REGISTERED forward in; full_q REGISTERED forward and
// conservative (may report full while draining, never misses full).
// Read-domain ports: head_valid_q / head_data_q REGISTERED forward, with no path from the RAM or
// the crossed pointers; pop COMBINATIONAL backward from the head's consumer. No empty output.
// Illegal and unguarded: push while full_q; pop while !head_valid_q.
// Reset: both domains are held in reset together before traffic (spec §6.6); a one-sided
// reset misaligns the pointer pair and is not detectable here.
// Parameters: DEPTH a power of two >= 4 (elaboration-guarded; the Gray full test inverts the
// top two pointer bits).
//
// Invariants:
// 1. The crossed write pointer feeds only nonempty_q; every wide enable hangs off flops.
// 2. nonempty_q may lag but is never optimistic: a read never passes the crossed write image.
// 3. A read issues only when the bus is empty or its datum is captured the same cycle.
// 4. Pop-to-next-head is one rd_clk cycle, one entry per cycle while the RAM has data; the
//    crossing latency is not a contract point.
// 5. Strict FIFO order; entries never reorder.
//
// Design note: resources/rtl_units/fifo_async.md
module fifo_async #(
    parameter int unsigned WIDTH = 32,
    // Capacity in entries. Power of two, >= 4.
    parameter int unsigned DEPTH = 16
) (
    // =====================================================================
    // Write side
    // =====================================================================
    input  logic             wr_clk,
    input  logic             wr_rst_n,

    // Push in (REGISTERED forward: the producer's flop outputs). Illegal
    // while full_q.
    input  logic             push,
    input  logic [WIDTH-1:0] push_data,

    // Occupancy out (REGISTERED forward, write domain; conservative).
    output logic             full_q,

    // =====================================================================
    // Read side
    // =====================================================================
    input  logic             rd_clk,
    input  logic             rd_rst_n,

    // Head out (REGISTERED forward, show-ahead, read domain).
    output logic             head_valid_q,
    output logic [WIDTH-1:0] head_data_q,

    // Backward control in (COMBINATIONAL: producer = the consumer that owns
    // the head, consumer = this FIFO). Illegal while !head_valid_q.
    input  logic             pop
);

    localparam int unsigned AW  = $clog2(DEPTH);
    localparam int unsigned PW  = AW + 1;   // pointer width (wrap bit)

    localparam int BAD_DEPTH = ((DEPTH < 4) ||
                                ((DEPTH & (DEPTH - 1)) != 0)) ? 1 : 0;
    generate
    if (BAD_DEPTH != 0) begin : g_depth_guard
        $error("fifo_async: DEPTH must be a power of two >= 4");
    end
    endgenerate

    localparam logic [PW-1:0] PTR_ONE = {{(PW-1){1'b0}}, 1'b1};

    // Pointer state, both domains: each Gray pointer feeds the other domain's synchronizer.
    logic [PW-1:0] wbin_q;
    logic [PW-1:0] wgray_q;
    logic [PW-1:0] rbin_q;
    logic [PW-1:0] rgray_q;

    // ---------------------------------------------------------------------
    // Write domain: crossed read pointer, registered full flag
    // ---------------------------------------------------------------------
    logic [PW-1:0] rgray_sync;

    logic [PW-1:0] wbin_d;
    logic [PW-1:0] wgray_d;
    assign wbin_d  = push ? (wbin_q + PTR_ONE) : wbin_q;
    assign wgray_d = (wbin_d >> 1) ^ wbin_d;

    sync_2ff #(
        .WIDTH (PW)
    ) u_rptr_cross (
        .clk   (wr_clk),
        .rst_n (wr_rst_n),
        .d     (rgray_q),
        .q2_q  (rgray_sync)
    );

    // Gray full test: full when the next write Gray equals the crossed read Gray with
    // its top two bits inverted.
    always_ff @(posedge wr_clk) begin
        if (!wr_rst_n) begin
            wbin_q  <= '0;
            wgray_q <= '0;
            full_q  <= 1'b0;
        end else begin
            wbin_q  <= wbin_d;
            wgray_q <= wgray_d;
            full_q  <= (wgray_d == {~rgray_sync[PW-1:PW-2],
                                    rgray_sync[PW-3:0]});
        end
    end

    // ---------------------------------------------------------------------
    // Read domain: crossed write pointer, the bus -> head output path
    // ---------------------------------------------------------------------
    logic [PW-1:0] wgray_sync;
    logic          nonempty_q;
    logic          bus_valid_q;

    sync_2ff #(
        .WIDTH (PW)
    ) u_wptr_cross (
        .clk   (rd_clk),
        .rst_n (rd_rst_n),
        .d     (wgray_q),
        .q2_q  (wgray_sync)
    );

    // Read issue and head capture come from flops and the consumer's pop only.
    logic cap;
    logic rd_issue;
    assign cap      = bus_valid_q && (!head_valid_q || pop);
    assign rd_issue = nonempty_q && (!bus_valid_q || cap);

    logic [PW-1:0] rbin_d;
    logic [PW-1:0] rgray_d;
    assign rbin_d  = rd_issue ? (rbin_q + PTR_ONE) : rbin_q;
    assign rgray_d = (rbin_d >> 1) ^ rbin_d;

    // Non-empty test against the NEXT read Gray, so a read issued this cycle is already
    // subtracted and nonempty_q never asserts for an entry the read side has consumed.
    always_ff @(posedge rd_clk) begin
        if (!rd_rst_n) begin
            rbin_q       <= '0;
            rgray_q      <= '0;
            nonempty_q   <= 1'b0;
            bus_valid_q  <= 1'b0;
            head_valid_q <= 1'b0;
        end else begin
            rbin_q       <= rbin_d;
            rgray_q      <= rgray_d;
            nonempty_q   <= (rgray_d != wgray_sync);
            bus_valid_q  <= rd_issue || (bus_valid_q && !cap);
            head_valid_q <= (head_valid_q && !pop) || cap;
        end
    end

    // ---------------------------------------------------------------------
    // Storage
    // ---------------------------------------------------------------------
    logic [WIDTH-1:0] ram_rdata;
    prim_ram_sdp_dc #(
        .WIDTH (WIDTH),
        .DEPTH (DEPTH)
    ) u_store (
        .wr_clk (wr_clk),
        .wen    (push),
        .waddr  (wbin_q[AW-1:0]),
        .wdata  (push_data),
        .rd_clk (rd_clk),
        .ren    (rd_issue),
        .raddr  (rbin_q[AW-1:0]),
        .rdata_q(ram_rdata)
    );

    // no-reset: head_data_q is consumed only when head_valid_q (reset above) is set.
    always_ff @(posedge rd_clk) begin
        if (cap) begin
            head_data_q <= ram_rdata;
        end
    end

endmodule
