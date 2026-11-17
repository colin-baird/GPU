// l1_tag_array — the L1 data cache's direct-mapped tag store, valid vector and two-stage
// lookup pipeline with fill-priority arbitration (spec §5.3 *Tag array — registered,
// fill-priority arbitration* and its RTL note; the tag install of §5.3.1's fill path).
//
// Sim mirror: `L1Cache`'s `tags_` (sim/src/timing/cache.cpp), the tag install in
// `L1Cache::apply_line_port_results()`, and the fill-conflict refusal at the top of
// `process_load()` / `process_store()` keyed on `fill_installed_set_` and counted by
// `fill_conflict_retry_cycles`. The sim's `CacheTag::pinned` is not here; the chain pin is
// `l1_pin_file`'s.
//
// The controller splits the byte address and hands over a set index and a tag; the tag width
// is derived here from the geometry (17 bits at 32-bit addresses, 256 sets, 128 B lines).
//
// Schedule, N = the cycle a lookup is presented on the controller's flops:
//   N    `cmd_stall` resolves; an accepted lookup issues its tag read and samples its valid
//        bit at the edge ending N, so it decides against the tag state at the start of N.
//   N+1  compare: the resident tag on the RAM read register against the staged request tag,
//        ANDed with the staged valid bit.
//   N+2  `lu_valid_q` pulses for one cycle with `lu_hit_q`, `lu_line_valid_q`, `lu_rtag_q`.
// One lookup per cycle is sustained and results are in presentation order at fixed latency,
// so the unit carries no request tag. An install presented at N is the set's state from N+1.
//
// Ports:
//   cmd_*      REGISTERED forward from the controller; low during reset. Accepted on any cycle
//              `cmd_stall` is low; a refused command is not queued, the controller re-presents it.
//   ins_*      REGISTERED forward; low during reset (the tag RAM has no reset). Accepted
//              unconditionally; §5.3 *Fill-port cadence* (one per cycle) is the controller's.
//   flash_inv  REGISTERED forward, one cycle: the §4.9.1 release.
//   lu_*       REGISTERED forward, valid for one cycle at N+2.
//   cmd_stall  COMBINATIONAL backward to the controller, consumed the same cycle.
//
// Invariants:
//   1. The only refusal is a same-set install; it covers both `prim_ram_sdp`'s undefined
//      same-address read-during-write and §5.3's fill-wins rule, which fall on the same edge.
//   2. One comparator suffices: an install writes at one edge, a lookup reads the RAM only at
//      the edge ending N, and the RAM read register updates only on an accepted read.
//   3. Sampling the valid bit at N rather than N+1 is equivalent only because of (1).
//   4. The fill's tag is never bypassed into the compare: §5.3 mandates the retry, and §5.3.1's
//      registered MSHR file relies on it (no command reaches `find_chain_tail` in a cycle a
//      primary for its set is freed).
//   5. An install's tag write and valid-bit set commit at the same edge.
//   6. An install may replace a valid set (§5.3 allocate on any miss); write-through leaves
//      nothing to write back, and eviction of a pinned set is prevented above this unit.
//   7. Validity is cleared only by reset and `flash_inv`; there is no invalidate instruction
//      (§5.3). Every launch follows an SM reset (§6.2; `soc_csr` holds `soc_rst_n` on a
//      relaunch), so reset is the launch-time clear and `flash_inv` the epoch-boundary one.
module l1_tag_array #(
    // Byte-address width the tag is cut from.
    parameter int unsigned ADDR_W     = 32,
    // Cache lines (direct-mapped sets). 256 x 128 B = spec §5.3's 32 KB.
    parameter int unsigned LINES      = 256,
    // Bytes per cache line; fixes the offset field.
    parameter int unsigned LINE_BYTES = 128
) (
    input  logic                                                     clk,
    input  logic                                                     rst_n,

    // Lookup command; accepted on any cycle `cmd_stall` is low.
    input  logic                                                     cmd_valid_q,
    input  logic [$clog2(LINES)-1:0]                                 cmd_set_q,
    input  logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0]       cmd_tag_q,

    // Fill install; never refused (the fill always wins, §5.3). Writes the tag and sets the
    // set's valid bit at one edge, over whatever the set held.
    input  logic                                                     ins_valid_q,
    input  logic [$clog2(LINES)-1:0]                                 ins_set_q,
    input  logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0]       ins_tag_q,

    // §4.9.1 release: clears every set's valid bit at this cycle's edge. Outranks a same-cycle
    // install, which cannot occur (release requires a drained SM). The tag RAM is untouched;
    // a tag under a clear valid bit never produces a hit.
    input  logic                                                     flash_inv,

    // Lookup response: valid for one cycle at N+2 of an accepted lookup, in presentation order.
    output logic                                                     lu_valid_q,
    // 1 = the set was valid and its tag matched, both as of the lookup's cycle N.
    output logic                                                     lu_hit_q,
    // The set's valid bit at cycle N. A miss with it set is a conflict miss over the resident
    // line, which is what the §5.3.1 pin check needs from the tags.
    output logic                                                     lu_line_valid_q,
    // The resident tag the compare ran against; meaningless when `lu_line_valid_q` is clear.
    // `lsu_l1` sinks it.
    output logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0]       lu_rtag_q,

    // 1 = a fill is installing into the presented command's set; the controller re-presents
    // it next cycle against the post-fill tags (§5.3). A cycle with a presented command and
    // this high is one `fill_conflict_retry_cycles` increment. Independent of `cmd_valid_q`;
    // the controller must not derive `cmd_set_q` from it (combinational loop).
    output logic                                                     cmd_stall
);

    localparam int unsigned SET_W = $clog2(LINES);
    localparam int unsigned OFF_W = $clog2(LINE_BYTES);
    localparam int unsigned TAG_W = ADDR_W - SET_W - OFF_W;

    // Elaboration guards: a violated guard instantiates a module that does not exist, so
    // elaboration fails under the guard's name.
    localparam int BAD_LINE_COUNT = ((1 << SET_W) != LINES) ? 1 : 0;
    localparam int BAD_LINE_BYTES = ((1 << OFF_W) != LINE_BYTES) ? 1 : 0;
    localparam int BAD_TAG_WIDTH  = (ADDR_W <= (SET_W + OFF_W)) ? 1 : 0;
    generate
    if (BAD_LINE_COUNT != 0) begin : g_line_count_guard
        l1_tag_array_lines_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_LINE_BYTES != 0) begin : g_line_bytes_guard
        l1_tag_array_line_bytes_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_TAG_WIDTH != 0) begin : g_tag_width_guard
        l1_tag_array_address_must_leave_at_least_one_tag_bit u_static_assert ();
    end
    endgenerate

    // ---- fill-priority rule (cycle N) ---------------------------------------
    // Invariants 1 and 2: the same-set install is the only refusal, and no later stage needs one.
    logic lookup_accept;

    assign cmd_stall     = ins_valid_q && (cmd_set_q == ins_set_q);
    assign lookup_accept = cmd_valid_q && !cmd_stall;

    // ---- valid vector ------------------------------------------------------
    // Flops outside the RAM word, so reset and `flash_inv` clear every set in one cycle with
    // no RAM port or sweep (block RAM has no reset).
    logic [LINES-1:0] valid_q;

    always_ff @(posedge clk) begin
        if (!rst_n || flash_inv) begin
            valid_q <= '0;
        end else if (ins_valid_q) begin
            valid_q[ins_set_q] <= 1'b1;
        end
    end

    // ---- tag store ---------------------------------------------------------
    // Read issued at cycle N; `rtag_q` holds the resident tag from N+1 until the next accepted
    // lookup, so the compare stage needs no copy. OUTPUT_REG = 0 keeps the verdict at N+2.
    logic [TAG_W-1:0] rtag_q;

    prim_ram_sdp #(
        .WIDTH     (TAG_W),
        .DEPTH     (LINES),
        .OUTPUT_REG(0)              // 1-cycle read
    ) u_tags (
        .clk    (clk),
        .wen    (ins_valid_q),
        .waddr  (ins_set_q),
        .wdata  (ins_tag_q),
        .ren    (lookup_accept),
        .raddr  (cmd_set_q),
        .rdata_q(rtag_q)
    );

    // ---- compare rank, loaded at the edge ending N ------------------------
    // The valid bit is sampled here (invariant 3): one flop instead of a travelling set index,
    // and the vector's read mux off the compare cycle's path.
    logic             s2_valid_q;
    logic             s2_lvalid_q;
    logic [TAG_W-1:0] s2_tag_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            s2_valid_q <= 1'b0;
        end else begin
            s2_valid_q <= lookup_accept;
        end
    end

    // no-reset: the rank is read only while s2_valid_q (reset) is set, and is
    // loaded in full by every accepted lookup.
    always_ff @(posedge clk) begin
        if (lookup_accept) begin
            s2_lvalid_q <= valid_q[cmd_set_q];
            s2_tag_q    <= cmd_tag_q;
        end
    end

    // ---- compare (N+1) -----------------------------------------------------
    logic hit;

    assign hit = s2_lvalid_q && (rtag_q == s2_tag_q);

    // ---- result rank (N+2) -------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lu_valid_q <= 1'b0;
        end else begin
            lu_valid_q <= s2_valid_q;
        end
    end

    // no-reset: the result rank is read only when lu_valid_q (reset) is set.
    // `lu_rtag_q` is re-registered so every output stands at N+2; the RAM's read register is
    // reloaded by the next accepted lookup.
    always_ff @(posedge clk) begin
        if (s2_valid_q) begin
            lu_hit_q        <= hit;
            lu_line_valid_q <= s2_lvalid_q;
            lu_rtag_q       <= rtag_q;
        end
    end

endmodule
