// fifo_async — dual-clock (asynchronous) FIFO with a show-ahead REGISTERED
// head on the read side, Gray-coded pointers crossed through `sync_2ff`, and
// its storage in a `prim_ram_sdp_dc` instance. The tree's one legal way to
// move a data stream between clock domains (rtl_coding_standard.md
// § Clocking); its first customers are the five per-channel crossings inside
// `core/avl_axi3_bridge` (spec §5.6.2).
//
// The port idiom follows the fifo_reg/fifo_ram/fifo_mlab family where the
// two-domain split permits: push/push_data/full_q on the WRITE side,
// head_valid_q/head_data_q/pop on the READ side. It is deliberately NOT
// port-compatible with the single-clock family — the clock pair and the
// absence of size_q/pushes_q/stall make a silent re-point impossible, which
// is correct: substituting a single-clock FIFO at a domain boundary is a
// design error, not a parameterization.
//
// ---------------------------------------------------------------------
// The show-ahead contract (read domain)
//
//   - REGISTERED head: head_valid_q / head_data_q are read-domain flop
//     outputs; no combinational path from the RAM or the crossed pointers
//     reaches them.
//   - Pop-to-next-head is 1 rd_clk cycle at occupancy >= 2 in the output
//     path, sustaining one entry per rd_clk cycle when the RAM has data —
//     the read pipeline (RAM read bus -> head) refills behind every pop.
//   - Push-to-head visibility is ~5 rd_clk cycles when empty: the write
//     pointer crosses the 2-flop synchronizer (2), the registered non-empty
//     term takes it (1), the RAM read issues (1), the bus datum is captured
//     into the head (1). CROSSING LATENCY IS NOT A CONTRACT POINT —
//     consumers state throughput and ordering claims only.
//   - Strictly first-in-first-out; entries never reorder.
//
// THE REGISTERED NON-EMPTY TERM (read domain). The synchronizer's output
// feeds exactly one flop: `nonempty_q`, the comparison of the crossed write
// Gray against the read pointer's NEXT-state Gray (`rgray_d`, so a read
// issued this cycle is already subtracted). Everything wide hangs off that
// flop and its registered companions — the RAM read enable (the storage
// wrapper's WIDTH-bit read-register clock enable), the pointer advance, the
// bus/head valid bits — never off the synchronizer-plus-compare cone. The
// term is never optimistic: `nonempty_q` asserts only when the pointer the
// read side holds NOW was strictly behind the crossed write image one edge
// earlier, and that image only ever advances, so the entry at `rbin_q` is
// covered by a write whose pointer crossed at least three read-domain
// register stages before the RAM is read. Its staleness — one edge on top
// of the synchronizer's two — only ever makes the FIFO look emptier than
// it is, which is the same conservative direction as the crossing itself
// (a stale "empty" delays the head by one cycle; it can never present an
// entry that is not there). Throughput is unaffected: while entries are in
// the RAM the term holds high and the read pipeline sustains one entry per
// rd_clk cycle.
//
// INTERFACE LEGALITY (undefined behavior, deliberately unguarded — the
// fifo_reg posture; the producer/consumer must make both structurally
// impossible):
//   - `push` while `full_q` is ILLEGAL.
//   - `pop` while `!head_valid_q` is ILLEGAL.
//
// `full_q` is computed against the read pointer's two-edge-stale crossed
// image, so it may assert CONSERVATIVELY (report full while entries are
// draining) but can never fail to assert when the RAM is full: a producer
// gating on it never overruns. There is no read-side empty output — an
// empty FIFO simply presents no head.
//
// RESET. Both domains reset their own pointers and stages to zero
// (sync_2ff's contract: the crossed image also resets to zero). The two
// resets must overlap: BOTH sides held in reset together before traffic,
// which is the composition's bring-up contract (spec §6.6 resets the whole
// machine; a one-sided reset would misalign the pointer pair and is not a
// state this module can detect).
//
// STORAGE DISCIPLINE (prim_ram_sdp_dc). The wrapper's read register updates
// only on `ren` cycles, so an uncaptured read datum parks on `rdata_q`
// indefinitely; a new read is issued only when the bus is empty or its
// datum is captured into the head this cycle — the fifo_ram rule, verbatim.
// The dual-clock cross-domain access contract (a read of an entry is
// defined only when the covering write-pointer value has crossed the
// synchronizer) is satisfied by construction: the read side never advances
// `rbin_q` past the image `wgray_sync` held one edge earlier.
module fifo_async #(
    parameter int unsigned WIDTH = 32,
    // Capacity in entries. Power of two, >= 4 (the Gray full/empty
    // comparisons address the top two pointer bits).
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

    // Occupancy out (REGISTERED forward, write domain; conservative — see
    // header).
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

    // Pointer state, both domains (declared together: each domain's Gray
    // pointer is referenced by the OTHER domain's synchronizer instance).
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

    // Gray full test (the pointer-pair encoding: full when the next write
    // Gray equals the read Gray with its top two bits inverted).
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

    // The read issue and the head capture are driven from flops only (plus
    // the consumer's `pop`); the crossed pointer reaches nothing but
    // `nonempty_q` below.
    logic cap;
    logic rd_issue;
    assign cap      = bus_valid_q && (!head_valid_q || pop);
    assign rd_issue = nonempty_q && (!bus_valid_q || cap);

    logic [PW-1:0] rbin_d;
    logic [PW-1:0] rgray_d;
    assign rbin_d  = rd_issue ? (rbin_q + PTR_ONE) : rbin_q;
    assign rgray_d = (rbin_d >> 1) ^ rbin_d;

    // The Gray non-empty test against the NEXT read pointer (see header):
    // a read issued this cycle is already subtracted, so the registered term
    // can never assert for an entry the read side has consumed.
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

    // no-reset: head_data_q is only consumed when head_valid_q (reset
    // above) is set.
    always_ff @(posedge rd_clk) begin
        if (cap) begin
            head_data_q <= ram_rdata;
        end
    end

endmodule
