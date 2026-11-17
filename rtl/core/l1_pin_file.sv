// l1_pin_file: the L1 data cache's per-set chain-pin ledger, one bit per set, answering "is
// this set un-evictable now?" on two independent query ports.
//
// Spec: §5.3.1 *Line pinning*, §5.3.3 (fill deferral), §5.4 (store->load ordering).
// Sim mirror: `CacheTag::pinned` (sim/include/gpu_sim/timing/cache.h), set in
// `L1Cache::grant_fill_install()`, cleared in `L1Cache::retire_pending_release()`. The RTL
// keeps the bit outside the tag array because it changes on cycles with no tag lookup.
//
// Ports:
//   cpin_set_*     REGISTERED in from the controller: a primary fill installs into the set
//                  (every install, chained or not).
//   cpin_clr_*     REGISTERED in: the last member of the set's chain drains (the primary
//                  itself when its chain is empty).
//   lu_q_*         REGISTERED in: the MISS path's query, the set of the command under lookup.
//   fl_q_*         REGISTERED in: the FILL-DEFER path's query, the set a fill would install.
//   lu_pin_valid_q, lu_pinned_q, fl_pin_valid_q, fl_pinned_q
//                  REGISTERED out: each port's answer, valid one cycle, two after the query.
// The two query ports usually name different sets on the same cycle; sharing one would make the
// fill path wait on the command path in the cycles §5.3.3's deadlock argument covers.
//
// Parameters: LINES is a power of two (guarded) and equals `l1_tag_array`'s LINES.
//
// Input contracts (unchecked here; the producer owns them):
//   - Set and clear never name the same set on one cycle: a set holding a draining chain is
//     pinned, so a different-tag fill into it is deferred. If they do, set wins, since
//     losing a pin permits an eviction and a spurious pin costs only a stall.
//   - Every input is a flop output and is low during reset.
//
// Invariants:
//   1. The chain pin is the only pin reason (§5.3.1). It keeps an installed line resident
//      until its chain, primary included, has drained it, so it guards data, not only order.
//   2. A write-through pins nothing; §5.4's store->load ordering is held at the external
//      port (§5.3.2's read-ordering screen), so the ledger has no write side.
//   3. A query presented at N publishes at N+2, the cycle `l1_tag_array` publishes its
//      verdict, and reflects pin state at the start of N; a set or clear at N is visible
//      from N+1.
//   4. The ledger is a flat flop vector with decoded enables, never RAM: it clears in one
//      reset cycle and serves one set, one clear and two reads per cycle.
module l1_pin_file #(
    // Direct-mapped sets, matching `l1_tag_array`'s LINES.
    parameter int unsigned LINES = 256
) (
    input  logic                     clk,
    input  logic                     rst_n,

    // Chain-pin set in (REGISTERED): a primary fill installs into this set.
    input  logic                     cpin_set_valid_q,
    input  logic [$clog2(LINES)-1:0] cpin_set_set_q,

    // Chain-pin clear in (REGISTERED): the last member of this set's chain drains.
    input  logic                     cpin_clr_valid_q,
    input  logic [$clog2(LINES)-1:0] cpin_clr_set_q,

    // Pin query, MISS path in (REGISTERED).
    input  logic                     lu_q_valid_q,
    input  logic [$clog2(LINES)-1:0] lu_q_set_q,

    // Pin query, MISS path out (REGISTERED): N+2, aligned with `l1_tag_array`'s verdict.
    output logic                     lu_pin_valid_q,
    output logic                     lu_pinned_q,

    // Pin query, FILL-DEFER path in (REGISTERED).
    input  logic                     fl_q_valid_q,
    input  logic [$clog2(LINES)-1:0] fl_q_set_q,

    // Pin query, FILL-DEFER path out (REGISTERED): same schedule as the miss path.
    output logic                     fl_pin_valid_q,
    output logic                     fl_pinned_q
);

    localparam int unsigned SET_W = $clog2(LINES);

    // Elaboration guard (house static-assert idiom).
    localparam int BAD_LINE_COUNT = ((1 << SET_W) != LINES) ? 1 : 0;
    generate
    if (BAD_LINE_COUNT != 0) begin : g_line_count_guard
        l1_pin_file_lines_must_be_a_power_of_two u_static_assert ();
    end
    endgenerate

    // ---- pin vector ---------------------------------------------------------
    // Flat flops with a whole-vector reset: the one-cycle clear, and no RAM inference.
    logic [LINES-1:0] cpin_q;

    // Set wins over clear (the same-set case is unreachable; losing a pin is unsafe).
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cpin_q <= '0;
        end else begin
            if (cpin_clr_valid_q) begin
                cpin_q[cpin_clr_set_q] <= 1'b0;
            end
            if (cpin_set_valid_q) begin
                cpin_q[cpin_set_set_q] <= 1'b1;
            end
        end
    end

    // ---- query pipelines: stage 1 at N+1, stage 2 at N+2 -----------------------
    // Stage 1 captures the LINES:1 read at N (state at the start of N); stage 2 re-registers
    // onto `l1_tag_array`'s N+2 schedule.
    logic lu_s1_valid_q;
    logic lu_s1_cpin_q;
    logic fl_s1_valid_q;
    logic fl_s1_cpin_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lu_s1_valid_q <= 1'b0;
            fl_s1_valid_q <= 1'b0;
        end else begin
            lu_s1_valid_q <= lu_q_valid_q;
            fl_s1_valid_q <= fl_q_valid_q;
        end
    end

    // no-reset: each stage-1 pin bit is read only while its own
    // *_s1_valid_q (reset) is set, and is loaded by every presented query.
    always_ff @(posedge clk) begin
        if (lu_q_valid_q) begin
            lu_s1_cpin_q <= cpin_q[lu_q_set_q];
        end
        if (fl_q_valid_q) begin
            fl_s1_cpin_q <= cpin_q[fl_q_set_q];
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lu_pin_valid_q <= 1'b0;
            fl_pin_valid_q <= 1'b0;
        end else begin
            lu_pin_valid_q <= lu_s1_valid_q;
            fl_pin_valid_q <= fl_s1_valid_q;
        end
    end

    // no-reset: each result is read only while its own *_pin_valid_q (reset)
    // is set.
    always_ff @(posedge clk) begin
        if (lu_s1_valid_q) begin
            lu_pinned_q <= lu_s1_cpin_q;
        end
        if (fl_s1_valid_q) begin
            fl_pinned_q <= fl_s1_cpin_q;
        end
    end

endmodule
