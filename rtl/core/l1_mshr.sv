// l1_mshr — the L1's miss-status holding registers (spec §5.3.1): the entry file, the
// same-line merge and its dependent chains, the per-entry fill receipt, and the external read
// request slot whose id is the MSHR index (§5.3.4). No line data passes through this unit.
//
// Spec: §5.3.1 (entries, allocation, chains, registered file), §5.3 (store-miss fork),
// §5.3.4 (id range, receipt), §5.6.1 (in-order beat returns).
// Sim mirror: `MSHRFile` (sim/src/timing/mshr.cpp), plus `L1Cache::commit_miss_alloc`,
// `L1Cache::retire_pending_release` and the chain-head scan in `L1Cache::drain_chain_head`
// (sim/src/timing/cache.cpp). The sim's entry has no `meta`; §5.3.1's *Simulator note*.
//
// Ports (controller = `lsu_l1`, transport = `lsu_mem_if`):
//   pay_wr_*_q, rel_*_q   REGISTERED forward in (flop outputs); never refused.
//   alloc_*_q, erd_req_*_q   settled controller state behind valid/priority logic,
//       alloc_valid_q gated by alloc_full; never refused.
//   alloc_done/idx/secondary_q, erd_*_q, drain_*_q, fill_ready_q, active_q   REGISTERED
//       forward out.
//   alloc_full, alloc_merge, alloc_tail_idx   COMBINATIONAL backward: functions of the
//       committed file and the presented line only, never of alloc_valid_q.
//   pay_rd_idx / pay_rd_beat in, pay_rd_data out   COMBINATIONAL: an asynchronous LUTRAM read
//       of an address the controller selects from flops; meaningful only in a replay window.
//   rd_req_*_q   REGISTERED forward to the transport; no backward wire.
//   fill_beat_*_q   REGISTERED forward from the transport, guaranteed-accept; id and index only.
//
// Schedule (N = the cycle a command stands on the controller's flops): an allocate at N is in
// the file from N+1, with alloc_*_q and a primary's rd_req_*_q at N+1; a release at N frees
// the slot from N+1, never at N; an entry read at N returns on erd_*_q at N+1; a matching
// last fill beat at N sets fill_ready_q from N+1; a secondary that heads its chain at N is
// offered on drain_*_q at N+1.
//
// Input contracts (unguarded; the producers own them):
//   - alloc_valid_q only while alloc_full is low.
//   - rel_valid_q names a valid entry; each entry is released once, after its own drain.
//   - At most one allocate, one release and one entry read per cycle.
//   - A payload burst belongs to the most recent allocate: it starts the cycle after and ends
//     before the next allocate, writing each column at most once.
//   - pay_rd_idx binds only in a replay window (grant .. grant+PAY_COLS-1 of a store
//     secondary's drain), where it holds still on the drained entry, whose columns are
//     complete and are not rewritten before the replay reads them (invariant 5); the entry
//     itself is released at grant+1.
//   - Fill beats: at most one per cycle, LINE_BEATS per read in ascending index order, and no
//     second line for an id whose entry is unreleased (§5.3.4).
//   - erd_req_valid_q names a valid entry (invariant 4 rests on it).
//   - Every input is low during reset; pay_wr_*_q, rel_*_q and fill_beat_*_q are flop outputs.
//
// Invariants:
//   1. A chain has exactly one tail, and a successor link joins only entries of one line.
//   2. The chain head is derived (no valid entry points at it), never stored.
//   3. The two control banks hold identical contents; unchecked.
//   4. A captured control-bank read targets a valid row, which an allocate never writes.
//   5. A payload column is read strictly after the burst that wrote it, and never at the same
//      {entry, column} a burst is writing.
//   6. fill_ready_q[i] stays set from its line's last beat until entry i is released.
//   7. A merging allocate that links onto the entry released that cycle leaves the new entry
//      its chain's head from the next cycle (no valid entry points at it).
//
// Design note: resources/rtl_units/l1_mshr.md
module l1_mshr #(
    // MSHR entries. Must be a power of two (the id range check). Defaults to
    // the transport's own id-space bound so the two cannot drift.
    parameter int unsigned NUM_MSHRS  = lsu_pkg::NUM_MSHRS,
    // Byte-address width on the external-memory port.
    parameter int unsigned ADDR_W     = lsu_pkg::ADDR_W,
    // Bytes per cache line; fixes the line-address width and the request
    // address's zero offset field.
    parameter int unsigned LINE_BYTES = lsu_pkg::LINE_BYTES,
    // Transport read-id width (§5.3.4 — this unit owns [0, NUM_MSHRS)).
    parameter int unsigned MEM_ID_W   = lsu_pkg::MEM_ID_W,
    // Beats a fetched line returns in (§5.6.1). Must be a power of two and at
    // least two; the LAST beat is what sets the receipt.
    parameter int unsigned LINE_BEATS = lsu_pkg::LINE_BEATS,
    // Opaque per-request metadata, stored and returned untouched: one control column written
    // whole at the allocate, and PAY_COLS store-word columns written and read one beat at a
    // time. The defaults are `l1_cluster`'s widths at the shipped shape.
    parameter int unsigned META_CTL_W = 275,
    parameter int unsigned PAY_BEAT_W = 256,
    parameter int unsigned PAY_COLS   = 4
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Allocate in: settled controller state; lsu_l1 gates alloc_valid_q with alloc_full.
    // Never refused.
    input  logic                                    alloc_valid_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0]    alloc_line_addr_q,
    // The same line unmuxed — the coalescer's two slot lines and its seat
    // (`alloc_line_addr_q == alloc_line_sel_q ? hi : lo`). The merge scan
    // compares every entry against both and selects the verdict, so the
    // seat's 2:1 stands behind the comparator bank, not ahead of it; every
    // registered use of the line reads `alloc_line_addr_q`.
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0]    alloc_line_addr_lo_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0]    alloc_line_addr_hi_q,
    input  logic                                    alloc_line_sel_q,
    input  logic                                    alloc_is_store_q,
    input  logic [META_CTL_W-1:0]                   alloc_meta_q,

    // Payload column write in (REGISTERED forward): one store-word beat group per cycle for
    // the entry the last allocate took, a store secondary's columns over the cycles after its
    // allocate. A load allocation never presents this face.
    input  logic                                    pay_wr_valid_q,
    input  logic [$clog2(PAY_COLS)-1:0]             pay_wr_beat_q,
    input  logic [PAY_BEAT_W-1:0]                   pay_wr_data_q,

    // Allocate result out (REGISTERED forward), one cycle after an accepted allocate.
    // alloc_secondary_q is §5.3.1's merge outcome.
    output logic                                    alloc_done_q,
    output logic [$clog2(NUM_MSHRS)-1:0]            alloc_idx_q,
    output logic                                    alloc_secondary_q,

    // Release in (REGISTERED forward). Frees one entry after its own drain, primary or
    // secondary (§5.3.1); the slot is reusable from the next cycle, never this one.
    input  logic                                    rel_valid_q,
    input  logic [$clog2(NUM_MSHRS)-1:0]            rel_idx_q,

    // Entry read in (REGISTERED forward): the controller presents an index and gets that
    // entry's record one cycle later. The line itself is in the fill skid or the array.
    input  logic                                    erd_req_valid_q,
    input  logic [$clog2(NUM_MSHRS)-1:0]            erd_req_idx_q,

    // Entry read out (REGISTERED forward). Valid for one cycle, one cycle
    // after the request.
    output logic                                    erd_valid_q,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0]    erd_line_addr_q,
    output logic                                    erd_is_store_q,
    output logic                                    erd_secondary_q,
    // 1 = this entry has a successor, so the chain pin its install sets
    // (§5.3.1: EVERY install sets it) outlives this entry's own drain and is
    // cleared later, by the last secondary. 0 = this entry is alone on its
    // chain, so its own drain is what clears the pin.
    output logic                                    erd_chained_q,
    // Control column only: this port serves the fill path and the primary's drain, and a
    // primary is always a load (§5.3), so its gather replay reads no payload.
    output logic [META_CTL_W-1:0]                   erd_meta_q,

    // Secondary-drain candidate out (REGISTERED forward, recomputed every cycle): the
    // lowest-index secondary that heads its chain, with its whole record, so a drain needs no
    // second file access.
    output logic                                    drain_valid_q,
    output logic [$clog2(NUM_MSHRS)-1:0]            drain_idx_q,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0]    drain_line_addr_q,
    output logic                                    drain_is_store_q,
    // 1 = this candidate is the LAST entry of its chain, so draining it must
    // CLEAR the chain pin (§5.3.1).
    output logic                                    drain_last_q,
    // Control column only: a store drain's words come over the payload read face, addressed
    // by the drain rather than by the candidate.
    output logic [META_CTL_W-1:0]                   drain_meta_q,

    // Payload column read in. COMBINATIONAL: the controller drives a select of flops (the live
    // command rank on the grant cycle, the register that grant loaded afterwards). It binds
    // only inside a replay window (header input contracts).
    input  logic [$clog2(NUM_MSHRS)-1:0]            pay_rd_idx,
    input  logic [$clog2(PAY_COLS)-1:0]             pay_rd_beat,

    // Payload column read out. COMBINATIONAL forward: the asynchronous LUTRAM read of
    // pay_rd_*, captured by the consumer's flop the same cycle; it adds no cycle.
    output logic [PAY_BEAT_W-1:0]                   pay_rd_data,

    // Status out (REGISTERED forward). `fill_ready_q[i]` = entry i's line has been fully
    // staged; `active_q` is the valid vector (the controller's idle test).
    output logic [NUM_MSHRS-1:0]                    fill_ready_q,
    output logic [NUM_MSHRS-1:0]                    active_q,

    // Backward control (COMBINATIONAL, read by the controller the same cycle): no entry is
    // free, §5.3.1's MSHR_FULL. A function of the valid vector only, never of alloc_valid_q,
    // so it can be asked about a hypothetical miss; the controller must not derive
    // alloc_valid_q from anything that depends on it combinationally, which would loop.
    output logic                                    alloc_full,

    // Backward control (COMBINATIONAL): alloc_line_addr_q matches a valid entry, so an
    // allocate would join that chain as a secondary. Like alloc_full it ignores
    // alloc_valid_q, so §5.3's store-miss fork can ask before committing (chain, or write
    // around and fetch nothing); the controller keeps no second copy of the line addresses.
    output logic                                    alloc_merge,

    // Backward control (COMBINATIONAL, companion of alloc_merge): the tail a merging allocate
    // would link onto; meaningless while alloc_merge is low. The controller's pin-clear test
    // compares it with the entry being released rather than comparing line addresses.
    output logic [$clog2(NUM_MSHRS)-1:0]            alloc_tail_idx,

    // External-memory transport face — read request out (REGISTERED forward to
    // `lsu_mem_if`). No backward wire: read acceptance is unconditional.
    output logic                                    rd_req_valid_q,
    output logic [ADDR_W-1:0]                       rd_req_addr_q,
    output logic [MEM_ID_W-1:0]                     rd_req_id_q,

    // External-memory transport face — fill BEAT in (REGISTERED forward,
    // SINGLE PRESENTATION per beat, guaranteed-accept). Only the beat's id and
    // index are read here — the data goes to the fill skid. A LAST beat whose
    // id is in this unit's range sets that entry's receipt; every other
    // presentation passes by untouched.
    input  logic                                    fill_beat_valid_q,
    input  logic [MEM_ID_W-1:0]                     fill_beat_id_q,
    input  logic [$clog2(LINE_BEATS)-1:0]           fill_beat_idx_q
);

    localparam int unsigned IDX_W  = $clog2(NUM_MSHRS);
    localparam int unsigned OFF_W  = $clog2(LINE_BYTES);
    localparam int unsigned LADR_W = ADDR_W - OFF_W;
    localparam int unsigned BEAT_W = $clog2(LINE_BEATS);
    localparam int unsigned PCOL_W = $clog2(PAY_COLS);

    // The last beat index, part-selected rather than cast (apostrophe casts
    // are outside the frontend-intersection subset).
    localparam int unsigned BEATS_M1  = LINE_BEATS - 1;
    localparam logic [BEAT_W-1:0] BEAT_LAST = BEATS_M1[BEAT_W-1:0];

    // Elaboration guards; each fails as an instance of a module named for its rule.
    localparam int BAD_MSHR_COUNT = ((1 << IDX_W) != NUM_MSHRS) ? 1 : 0;
    localparam int BAD_LINE_BYTES = ((1 << OFF_W) != LINE_BYTES) ? 1 : 0;
    localparam int BAD_ID_WIDTH   = (MEM_ID_W < IDX_W + 1) ? 1 : 0;
    localparam int BAD_LINE_ADDR  = (ADDR_W <= OFF_W) ? 1 : 0;
    localparam int BAD_LINE_BEATS = (((1 << BEAT_W) != LINE_BEATS)
                                     || (LINE_BEATS < 2)) ? 1 : 0;
    // The payload column decode is a shift of a single set bit, so the column
    // count is a power of two for the same reason the entry count is.
    localparam int BAD_PAY_COLS   = (((1 << PCOL_W) != PAY_COLS)
                                     || (PAY_COLS < 2)) ? 1 : 0;
    generate
    if (BAD_MSHR_COUNT != 0) begin : g_mshr_count_guard
        l1_mshr_entry_count_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_LINE_BYTES != 0) begin : g_line_bytes_guard
        l1_mshr_line_bytes_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_ID_WIDTH != 0) begin : g_id_width_guard
        l1_mshr_transport_id_must_be_wider_than_the_mshr_index u_static_assert ();
    end
    if (BAD_LINE_ADDR != 0) begin : g_line_addr_guard
        l1_mshr_address_must_leave_at_least_one_line_address_bit u_static_assert ();
    end
    if (BAD_LINE_BEATS != 0) begin : g_line_beats_guard
        l1_mshr_line_beats_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    if (BAD_PAY_COLS != 0) begin : g_pay_cols_guard
        l1_mshr_payload_columns_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    endgenerate

    // A one-hot with a single set bit, used to isolate the lowest set bit of a
    // mask (`m & (~m + ONE)`) — the free-slot and drain-candidate picks.
    localparam logic [NUM_MSHRS-1:0] ONE_M = {{(NUM_MSHRS-1){1'b0}}, 1'b1};
    // The same, over the payload column space — the column decoders' seed.
    localparam logic [PAY_COLS-1:0]  ONE_C = {{(PAY_COLS-1){1'b0}}, 1'b1};

    // ---- the file -----------------------------------------------------------
    // The decoded fields the scan, the chain derivation and the receipt read: flat packed
    // vectors with per-entry decoded writes, so they stay in flops (rtl/CLAUDE.md rule 2).
    // The opaque metadata is in the LUTRAM banks below. Only valid_q and fill_ready_q reset.
    logic [NUM_MSHRS-1:0]          valid_q;
    logic [NUM_MSHRS-1:0]          is_store_q;
    logic [NUM_MSHRS-1:0]          is_secondary_q;
    logic [NUM_MSHRS-1:0]          next_valid_q;
    logic [NUM_MSHRS*NUM_MSHRS-1:0] next_oh_q;
    logic [NUM_MSHRS*LADR_W-1:0]   line_addr_q;

    assign active_q = valid_q;

    // ---- allocation: the free-slot pick and the same-line scan --------------
    // `alloc_full` is the file's committed valid vector and nothing else, so
    // the controller reads it the same cycle it would present a miss.
    logic [NUM_MSHRS-1:0] free_mask;
    logic [NUM_MSHRS-1:0] free_oh;

    assign alloc_full = &valid_q;
    assign free_mask  = ~valid_q;
    // Lowest free index — the sim's ascending scan in `MSHRFile::allocate`.
    assign free_oh    = free_mask & (~free_mask + ONE_M);

    // §5.3.1's linear same-line scan, as NUM_MSHRS parallel comparators. The
    // TAIL is the matching entry with no successor; a chain has exactly one,
    // and isolating the lowest keeps the encode deterministic without leaning
    // on that (the sim returns its first match in index order).
    logic [NUM_MSHRS-1:0] tail_match;
    logic [NUM_MSHRS-1:0] tail_oh;
    logic                 tail_hit;

    always_comb begin
        tail_match = '0;
        for (int unsigned e = 0; e < NUM_MSHRS; e++) begin
            tail_match[e] = valid_q[e] && !next_valid_q[e] &&
                            (alloc_line_sel_q
                             ? (line_addr_q[e*LADR_W +: LADR_W] == alloc_line_addr_hi_q)
                             : (line_addr_q[e*LADR_W +: LADR_W] == alloc_line_addr_lo_q));
        end
    end

    assign tail_oh  = tail_match & (~tail_match + ONE_M);
    assign tail_hit = |tail_match;

    // The scan's result, published for interrogation (see `alloc_merge`'s port
    // comment). A chain has exactly one tail and every member carries the same
    // line address, so "the tail matches" and "some valid entry holds this
    // line" are the same predicate.
    assign alloc_merge = tail_hit;

    // ---- the chain-head derivation (the drain candidate) --------------------
    // A secondary heads its chain when no valid entry points at it. The
    // pointer test is a bare one-hot bit because `next_oh_q` is one-hot: the
    // sim's extra `cache_line_addr` equality is redundant — a successor link
    // is only ever written between entries of the same line.
    logic [NUM_MSHRS-1:0] pointed_at;
    logic [NUM_MSHRS-1:0] sec_head;
    logic [NUM_MSHRS-1:0] drain_oh;
    logic                 drain_hit;

    always_comb begin
        pointed_at = '0;
        sec_head   = '0;
        for (int unsigned t = 0; t < NUM_MSHRS; t++) begin
            for (int unsigned u = 0; u < NUM_MSHRS; u++) begin
                if (u != t) begin
                    pointed_at[t] = pointed_at[t] |
                                    (valid_q[u] && next_valid_q[u] &&
                                     next_oh_q[u*NUM_MSHRS + t]);
                end
            end
            sec_head[t] = valid_q[t] && is_secondary_q[t] && !pointed_at[t];
        end
    end

    assign drain_oh  = sec_head & (~sec_head + ONE_M);
    assign drain_hit = |sec_head;

    // ---- one-hot to binary --------------------------------------------------
    // Bit b of the index is the OR of every one-hot position whose ordinal has
    // that bit set. The ordinal test folds at elaboration, so no width-mixed
    // comparison against an integer constant appears anywhere.
    logic [IDX_W-1:0] free_idx;
    logic [IDX_W-1:0] drain_idx;
    logic [IDX_W-1:0] tail_idx;

    always_comb begin
        free_idx  = '0;
        drain_idx = '0;
        tail_idx  = '0;
        for (int unsigned b = 0; b < IDX_W; b++) begin
            for (int unsigned k = 0; k < NUM_MSHRS; k++) begin
                if (((k >> b) & 32'd1) != 32'd0) begin
                    free_idx[b]  = free_idx[b]  | free_oh[k];
                    drain_idx[b] = drain_idx[b] | drain_oh[k];
                    tail_idx[b]  = tail_idx[b]  | tail_oh[k];
                end
            end
        end
    end

    // The tail the scan found, published beside `alloc_merge` (see its port
    // comment): WHICH entry a merging allocate would link onto, not just that
    // one exists. Meaningless while `alloc_merge` is low.
    assign alloc_tail_idx = tail_idx;

    // ---- binary to one-hot --------------------------------------------------
    // A shift of a single set bit: a decoder, width-safe on both sides, and no
    // comparison against an integer constant.
    logic [NUM_MSHRS-1:0] rel_oh;
    logic [NUM_MSHRS-1:0] erd_oh;
    logic [NUM_MSHRS-1:0] fill_oh;

    assign rel_oh = (ONE_M << rel_idx_q)     & {NUM_MSHRS{rel_valid_q}};
    assign erd_oh = (ONE_M << erd_req_idx_q) & {NUM_MSHRS{erd_req_valid_q}};

    // ---- the fill receipt: last beat, in range (§5.3.4) ---------------------
    // Ids in [NUM_MSHRS, NUM_MSHRS + COPY_MAX_INFLIGHT) name copy-engine line buffers and
    // pass untouched. The range test is a zero-compare on the bits above the index, the same
    // one `l1_fill_skid` applies to these wires. Only a line's last beat sets a receipt.
    logic                 fill_mine;
    logic [IDX_W-1:0]     fill_idx;

    assign fill_mine = fill_beat_valid_q
                       && (fill_beat_id_q[MEM_ID_W-1:IDX_W] == '0)
                       && (fill_beat_idx_q == BEAT_LAST);
    assign fill_idx  = fill_beat_id_q[IDX_W-1:0];
    assign fill_oh   = (ONE_M << fill_idx) & {NUM_MSHRS{fill_mine}};

    // ---- per-entry state ----------------------------------------------------
    // One block per entry, decoded by the one-hots above. Allocation and
    // release cannot name the same entry (the pick reads committed state, so a
    // slot being released is still valid and is not picked); allocation and the
    // chain link cannot either (the tail is a valid entry, the allocation
    // target a free one). A link and a release can (invariant 7).
    genvar e;
    generate
    for (e = 0; e < NUM_MSHRS; e++) begin : g_entry
        logic take;
        logic link;
        assign take = alloc_valid_q && free_oh[e];
        assign link = alloc_valid_q && tail_hit && tail_oh[e];

        always_ff @(posedge clk) begin
            if (!rst_n) begin
                valid_q[e] <= 1'b0;
            end else if (take) begin
                valid_q[e] <= 1'b1;
            end else if (rel_oh[e]) begin
                valid_q[e] <= 1'b0;
            end
        end

        // no-reset: every field below is read only while valid_q[e] (reset) is
        // set, and each is written in full by the allocation that sets it. The
        // successor pair is the one exception to "written once": an allocation
        // clears it and a later same-line allocation links it, both under the
        // same validity qualifier.
        always_ff @(posedge clk) begin
            if (take) begin
                is_store_q[e]                    <= alloc_is_store_q;
                is_secondary_q[e]                <= tail_hit;
                line_addr_q[e*LADR_W +: LADR_W]  <= alloc_line_addr_q;
            end
        end

        always_ff @(posedge clk) begin
            if (take) begin
                next_valid_q[e]                        <= 1'b0;
                next_oh_q[e*NUM_MSHRS +: NUM_MSHRS]    <= '0;
            end else if (link) begin
                next_valid_q[e]                        <= 1'b1;
                next_oh_q[e*NUM_MSHRS +: NUM_MSHRS]    <= free_oh;
            end
        end

        // The §5.3.4 receipt. Setting it is unconditional and immediate; it
        // stands until the entry is released, however long the controller
        // defers the install.
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                fill_ready_q[e] <= 1'b0;
            end else if (fill_oh[e]) begin
                fill_ready_q[e] <= 1'b1;
            end else if (rel_oh[e]) begin
                fill_ready_q[e] <= 1'b0;
            end
        end
    end
    endgenerate

    // ---- the metadata plane: LUTRAM columns ---------------------------------
    // Two control banks, because the column has two readers (entry read, drain candidate) and
    // a LUTRAM has one read port; PAY_COLS payload columns, each read only by the drain
    // replay. The write enable is the per-entry `take` with the decode factored out, so
    // invariant 4 does not rest on the alloc_full contract.
    logic                  meta_wen;
    logic [META_CTL_W-1:0] erd_ctl_rd;
    logic [META_CTL_W-1:0] drain_ctl_rd;

    assign meta_wen = alloc_valid_q && !alloc_full;

    // Control bank 0: the entry-read lookup, between erd_req_idx_q and the erd_* rank.
    // Banks 0 and 1 must name the same three write signals (invariant 3); nothing checks it.
    prim_ram_mlab #(
        .WIDTH (META_CTL_W),
        .DEPTH (NUM_MSHRS)
    ) u_meta_ctl_erd (
        .clk   (clk),
        .wen   (meta_wen),
        .waddr (free_idx),
        .wdata (alloc_meta_q),
        .raddr (erd_req_idx_q),
        .rdata (erd_ctl_rd)
    );

    // Control bank 1: the drain candidate's lookup at drain_idx, captured by the drain_* rank.
    prim_ram_mlab #(
        .WIDTH (META_CTL_W),
        .DEPTH (NUM_MSHRS)
    ) u_meta_ctl_drain (
        .clk   (clk),
        .wen   (meta_wen),
        .waddr (free_idx),
        .wdata (alloc_meta_q),
        .raddr (drain_idx),
        .rdata (drain_ctl_rd)
    );

    // The payload columns. Each holds one store-word beat group for every
    // entry; the write decode picks the column a burst beat names, and the read
    // decode picks the column the replay wants this cycle. Both decodes are a
    // shift of a single set bit, not a magnitude compare (the `rel_oh` idiom).
    logic [PAY_COLS-1:0]            pay_wr_col_oh;
    logic [PAY_COLS-1:0]            pay_rd_col_oh;
    logic [PAY_COLS*PAY_BEAT_W-1:0] pay_col_rd;

    assign pay_wr_col_oh = (ONE_C << pay_wr_beat_q) & {PAY_COLS{pay_wr_valid_q}};
    assign pay_rd_col_oh = ONE_C << pay_rd_beat;

    genvar c;
    generate
    for (c = 0; c < PAY_COLS; c++) begin : g_pay_col
        prim_ram_mlab #(
            .WIDTH (PAY_BEAT_W),
            .DEPTH (NUM_MSHRS)
        ) u_meta_pay (
            .clk   (clk),
            .wen   (pay_wr_col_oh[c]),
            // The burst belongs to the LAST allocate, which is the index this
            // unit already registered for its own result port — so the face
            // carries no index of its own (header input contracts).
            .waddr (alloc_idx_q),
            .wdata (pay_wr_data_q),
            .raddr (pay_rd_idx),
            .rdata (pay_col_rd[c*PAY_BEAT_W +: PAY_BEAT_W])
        );
    end
    endgenerate

    // The column select, defaulted rather than left don't-care: the read is
    // unconditional and the X policy forbids an undriven cone leaving the unit.
    always_comb begin
        pay_rd_data = '0;
        for (int unsigned k = 0; k < PAY_COLS; k++) begin
            if (pay_rd_col_oh[k]) begin
                pay_rd_data = pay_col_rd[k*PAY_BEAT_W +: PAY_BEAT_W];
            end
        end
    end

    // ---- allocate result and the external read request ----------------------
    // `l1_cluster` re-derives rd_req_valid_q's term (alloc_valid_q && !alloc_merge) as
    // `copy_rd_slot_staged` for the copy client's yield; a change here moves that term too.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            alloc_done_q   <= 1'b0;
            rd_req_valid_q <= 1'b0;
        end else begin
            alloc_done_q   <= alloc_valid_q;
            rd_req_valid_q <= alloc_valid_q && !tail_hit;
        end
    end

    // no-reset: alloc_idx_q / alloc_secondary_q are read only while
    // alloc_done_q (reset) is set, and rd_req_addr_q / rd_req_id_q only while
    // rd_req_valid_q (reset) is set. Both groups load from the same accepted
    // allocate, so one enable serves them. The request address is the line
    // address with the offset field zeroed — the transport's alignment
    // contract, restated at its producer.
    always_ff @(posedge clk) begin
        if (alloc_valid_q) begin
            alloc_idx_q       <= free_idx;
            alloc_secondary_q <= tail_hit;
            rd_req_addr_q     <= {alloc_line_addr_q, {OFF_W{1'b0}}};
            rd_req_id_q       <= {{(MEM_ID_W-IDX_W){1'b0}}, free_idx};
        end
    end

    // ---- the entry read port ------------------------------------------------
    // One-hot AND-OR over the decoded fields plus bank 0's lookup, registered into the one
    // rank the REGISTERED-forward erd_* face needs. Metadata only: a drain reads the line
    // from the array.
    logic [LADR_W-1:0] erd_line_addr_mux;
    logic              erd_is_store_mux;
    logic              erd_secondary_mux;
    logic              erd_chained_mux;

    always_comb begin
        erd_line_addr_mux = '0;
        erd_is_store_mux  = 1'b0;
        erd_secondary_mux = 1'b0;
        erd_chained_mux   = 1'b0;
        for (int unsigned k = 0; k < NUM_MSHRS; k++) begin
            if (erd_oh[k]) begin
                erd_line_addr_mux = erd_line_addr_mux |
                                    line_addr_q[k*LADR_W +: LADR_W];
                erd_is_store_mux  = erd_is_store_mux  | is_store_q[k];
                erd_secondary_mux = erd_secondary_mux | is_secondary_q[k];
                erd_chained_mux   = erd_chained_mux   | next_valid_q[k];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            erd_valid_q <= 1'b0;
        end else begin
            erd_valid_q <= erd_req_valid_q;
        end
    end

    // no-reset: the entry-read rank is read only while erd_valid_q (reset) is
    // set, and is loaded in full by every presented request.
    always_ff @(posedge clk) begin
        if (erd_req_valid_q) begin
            erd_line_addr_q <= erd_line_addr_mux;
            erd_is_store_q  <= erd_is_store_mux;
            erd_secondary_q <= erd_secondary_mux;
            erd_chained_q   <= erd_chained_mux;
            erd_meta_q      <= erd_ctl_rd;
        end
    end

    // ---- the drain candidate rank -------------------------------------------
    // Recomputed every cycle from the committed file and published a cycle behind it: the
    // file promotes the next chain member the cycle an entry releases and the offer follows a
    // cycle later, so a back-to-back consumer must allow for the candidate still naming the
    // entry it released. The record travels with the candidate, so a drain needs no lookup.
    logic [LADR_W-1:0] drain_line_addr_mux;
    logic              drain_is_store_mux;
    logic              drain_last_mux;

    always_comb begin
        drain_line_addr_mux = '0;
        drain_is_store_mux  = 1'b0;
        drain_last_mux      = 1'b0;
        for (int unsigned k = 0; k < NUM_MSHRS; k++) begin
            if (drain_oh[k]) begin
                drain_line_addr_mux = drain_line_addr_mux |
                                      line_addr_q[k*LADR_W +: LADR_W];
                drain_is_store_mux  = drain_is_store_mux | is_store_q[k];
                drain_last_mux      = drain_last_mux     | (~next_valid_q[k]);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            drain_valid_q <= 1'b0;
        end else begin
            drain_valid_q <= drain_hit;
        end
    end

    // no-reset: the candidate rank is read only while drain_valid_q (reset) is
    // set, and is loaded in full on every cycle a candidate exists.
    always_ff @(posedge clk) begin
        if (drain_hit) begin
            drain_idx_q       <= drain_idx;
            drain_line_addr_q <= drain_line_addr_mux;
            drain_is_store_q  <= drain_is_store_mux;
            drain_last_q      <= drain_last_mux;
            drain_meta_q      <= drain_ctl_rd;
        end
    end

endmodule
