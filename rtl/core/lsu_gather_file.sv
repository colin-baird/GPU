// lsu_gather_file — the per-warp LOAD GATHER BUFFER FILE (spec §5.2.1): the
// one and only assembly point for load data on its way to the register file.
// One buffer per resident warp; each buffer collects the per-lane values of a
// single in-flight load as the L1 extracts them, one cache line at a time, and
// emits ONE writeback packet when the load's active lanes are all present.
//
// Sim mirror: `LoadGatherBufferFile` (sim/include/gpu_sim/timing/
// load_gather_buffer.h). The architectural state is the same set of fields
// §5.2.1 tabulates; the two places this unit deliberately departs from the
// timing model are named under DIVERGENCES below.
//
// ---------------------------------------------------------------------
// THE VALUES LIVE IN BLOCK RAM, THE VALID BITS IN FLOPS
//
// §5.2.1's `values` field is 32 lanes x 32 bits per warp — 8,192 bits at the
// shipped eight-warp geometry. As flops that is most of an ALM budget row
// spent on a structure that is written at most once per cycle and read at most
// once per load, which is the wrong side of the ledger: the tree's binding
// constraint is ALM, not M10K. So the values are ONE `prim_ram_sdp_be`
// instance — NUM_WARPS rows of LANES*WORD_W bits, row = warp — and the write
// port's PER-BYTE ENABLES are what make a partial extraction possible without
// a read-modify-write: a line request that grouped a subset of lanes writes
// exactly that subset, `wb_mask_q` expanded to the four byte lanes of each
// lane's word. Byte enables push the merge into the M10K's own write path
// (contract rule 2 — the wrapper is the only legal home for the storage).
//
// The CONTROL state stays in flops, because it is narrow and read every cycle:
// `busy`, `dest_reg`, `expected_mask`, `slot_valid`.
//
// COMPLETION IS MASK EQUALITY, NOT A POPCOUNT, AND IT IS TESTED ONCE PER FILL.
// §5.2.1 states completion as `filled_count == popcount(expected_mask)`; this
// unit tests `slot_valid == expected_mask` instead. The two agree because a
// slot bit is only ever set inside the expected mask (a fill's mask is a subset
// of the claimed active mask — see the input contract below), and the equality
// is a 32-bit compare where the popcount form is a 32-input adder tree plus a
// compare. The containment the equivalence rests on is a producer obligation,
// asserted in the testbench rather than gated here.
//
// The equality is evaluated ON THE FILL, for the ONE warp the fill targets —
// `(slot_valid[w] | wb_mask) == expected[w]`, which is what `slot_valid[w]`
// becomes at that same edge — and its answer is kept in a per-warp
// `complete_q` bit. A bank of NUM_WARPS comparators re-deciding the same fact
// every cycle would put LANES bits of equality in front of the selection
// network, which is where P26's round-1 fit failed.
//
// ---------------------------------------------------------------------
// THE TAG CONVENTION (§5.2's "tags each with the claiming warp's
// gather-buffer ID")
//
// A fill's target buffer is decoded from the LOW `WARP_W` BITS of the L1's
// opaque client tag. The L1 never interprets the tag — it echoes on the
// writeback whatever the coalescer presented on the command — so the
// convention is owned jointly by `lsu_coalescer` (which builds the tag) and
// this unit (which decodes it); a change to one is a change to both. The bits
// above `WARP_W` are not this unit's and are ignored.
//
// ONE WRITE PER CYCLE, AND WHY NO ARBITRATION LIVES HERE. §5.2.1's write port
// is the L1's single global line-extraction port: at most one line-to-gather
// extraction completes per cycle ACROSS ALL WARPS, with FILL > secondary
// drain > HIT resolved inside the cache (§5.3.1 *Port model*). That is why
// this file needs exactly one RAM write port and no arbiter of its own — the
// `wb_valid_q` face can physically present at most one write per cycle, and
// this unit relies on that rather than re-deriving it.
//
// ---------------------------------------------------------------------
// READ-DURING-WRITE: WHY THE UNDEFINED CORNER IS UNREACHABLE
//
// `prim_ram_sdp_be` leaves a SAME-ADDRESS read-during-write UNDEFINED (its
// artifact 4). This unit reads a row only after that row's buffer is COMPLETE,
// and a complete buffer receives no further fills — every expected lane is
// already valid, and a fill may neither repeat a lane nor reach outside the
// expected mask. The last write therefore lands strictly before the read is
// issued, and the only collisions that can occur are MIXED-address (a fill
// into warp A while warp B's row is being read), which the wrapper defines
// fully. Nothing here depends on the undefined corner.
//
// ---------------------------------------------------------------------
// SELECTION: ROUND-ROBIN, AND THE x0 DROP THAT MUST NOT PERTURB IT
//
// Several buffers can be complete at once and there is one RAM read port and
// one writeback face, so completions are serialized. The pick is ROUND-ROBIN
// from a pointer that advances ONLY on a real writeback's accept, to
// `winner + 1` — the fairness rule of §5.2.1's release. It occupies A CYCLE OF
// ITS OWN: the winner is registered before the read address and the winner's
// metadata mux read it (see divergence 1).
//
// The pick is written as a FLAT MASKED-PRIORITY select: thin the candidates to
// the warps at or after the pointer and take the lowest set bit, or, if that
// set is empty, take the lowest set bit of the whole vector. Two thinned-then-
// OR ranks over eight bits, no adder and no barrel shift. The rotate/isolate/
// rotate idiom it replaces cost 7.295 ns for the same eight bits (P26 round 2);
// the section at the pick itself carries the measurement.
//
// A completed buffer whose `dest_reg` is `x0` writes no register (§8), so
// §5.2.1 DROPS it the cycle it completes: released without ever presenting,
// consuming no writeback-port cycle, and — the clause that makes the rule
// load-bearing rather than cosmetic — WITHOUT ADVANCING THE POINTER. An `x0`
// load never competed for the port, so it must not reorder the loads that do.
// The drop is therefore a pure per-warp flop reset: it touches no shared
// resource, needs no RAM read, and can fire on any number of warps in the same
// cycle, including the cycle another buffer's writeback is accepted.
//
// ---------------------------------------------------------------------
// DIVERGENCES FROM THE TIMING MODEL (registered, not silent)
//
//   1. COMPLETION -> WRITEBACK REQUEST IS +3 CYCLES. The sim raises its
//      writeback the same tick a buffer fills, because its values are a plain
//      array and its selection is free. Here the values are in block RAM at
//      OUTPUT_REG=1 and the round-robin selection is a pipeline stage, so the
//      sequence is: cycle T the completion is visible in `complete_q` and the
//      WINNER IS PICKED; T+1 the read is issued from the registered winner;
//      T+2 the read is in flight; T+3 `wbr_valid_q` rises with `wbr_data_q`
//      already stable. The valid is sequenced behind the read deliberately —
//      the data face is the RAM's own output register, not a copy of it, which
//      is what keeps 1,024 bits of flops out of this unit. That works because
//      the wrapper promises `rdata_q` HOLDS while `ren` is low, and no second
//      read is issued until the present one is accepted.
//
//      The pick stage is the third of those cycles and is a timing decision,
//      not a structural one: the selection network plus the winner's metadata
//      mux is ~8.4 ns of the 11.06 ns path P26 round 1 measured, and no amount
//      of narrowing at the front of that cone reaches 150 MHz with the mux
//      still behind it. The cycle survives the flat-select rewrite, which
//      shortened the network without changing what stands behind it. The x0
//      DROP DOES NOT PAY THIS CYCLE: it reads `complete_q` directly and still
//      fires at T, because it touches no shared resource and traverses no
//      selection.
//   2. THE CLAIM IS NOT FORWARDED COMBINATIONALLY. `gb_busy_q` is a flop
//      output, so a claim is visible to the coalescer the cycle AFTER it is
//      taken; the sim forwards it within the tick. The producer contract
//      ("a claim never targets a busy warp") is what makes the difference
//      unobservable: the coalescer issues one claim and then waits.
//
// ---------------------------------------------------------------------
// THE WRITEBACK FACE IS PROVISIONAL
//
// §4.7's writeback arbiter — where a gather completion is top priority, above
// the shared-memory unit and the reserved fixed writebacks — does not exist in
// RTL yet. `wbr_*` is this unit's half of that boundary as the spec describes
// it (a request held until the arbiter commits), consumed today by the
// testbench standing in for the arbiter. Expect the face to gain arbiter-side
// metadata when the real consumer lands; the mechanics here — hold until
// accept, release on accept, round-robin among competing buffers — are the
// part §5.2.1 pins and are not expected to move.
//
// ---------------------------------------------------------------------
// CHANNEL CONTRACTS (timing_discipline.md classification in the port list)
//
//   - gcl_*_q: REGISTERED forward from the coalescer, GUARANTEED-ACCEPT. There
//     is no backward wire and none is needed: the coalescer's own gate is
//     `gb_busy_q`, read a cycle earlier.
//   - gb_busy_q: REGISTERED forward (the structural-hazard gate §5.2.1 makes
//     the coalescer stall on).
//   - wb_*_q: REGISTERED forward from `l1_cluster`, GUARANTEED-ACCEPT. The
//     extraction port cannot be backpressured — the cache has already
//     committed the line.
//   - wbr_*_q: REGISTERED forward to the writeback arbiter, held until accept.
//   - wbr_accept: COMBINATIONAL backward (producer = the arbiter, consumer =
//     this unit). ILLEGAL while `!wbr_valid_q`.
//
// INPUT CONTRACTS (unguarded — the producer owns them)
//   - At most one claim per cycle, and never to a warp whose `gb_busy_q` bit
//     is set.
//   - `gcl_mask_q` is NON-EMPTY. `lsu_coalescer` completes a fully inactive
//     load at the unload with no claim (§5.2's residual seed), so a claim
//     always expects at least one fill. A zero mask would complete the buffer
//     at claim and present a zero-mask writeback — a shape nothing downstream
//     defines, kept unreachable by contract rather than guarded.
//   - A fill targets a busy warp's claimed load; its mask is a SUBSET of that
//     load's `expected_mask`; no lane is filled twice; and no fill arrives for
//     a buffer that is already complete.
//   - `wbr_accept` while `!wbr_valid_q` is ILLEGAL.
//   - Every input group is a flop output and is low during reset.
module lsu_gather_file #(
    // Lanes per warp (spec WARP_SIZE) and the per-lane value width.
    parameter int unsigned LANES        = 32,
    parameter int unsigned WORD_W       = 32,
    // Resident warps = buffers (§5.2.1: one per warp slot). Power of two.
    parameter int unsigned NUM_WARPS    = lsu_pkg::NUM_WARPS,
    parameter int unsigned WARP_W       = lsu_pkg::WARP_W,
    // The L1's opaque client tag; its low WARP_W bits name the buffer.
    parameter int unsigned CLIENT_TAG_W = 16
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // -----------------------------------------------------------------
    // Claim face — the coalescer claiming a buffer for a load (§5.2.1
    // *Allocation*). REGISTERED forward; a one-cycle pulse.
    // -----------------------------------------------------------------
    input  logic                    gcl_valid_q,
    input  logic [WARP_W-1:0]       gcl_warp_q,
    input  logic [4:0]              gcl_dest_q,
    // The load's active mask (§2.6), latched as expected_mask and never
    // re-sampled.
    input  logic [LANES-1:0]        gcl_mask_q,

    // The coalescer's structural-hazard gate (REGISTERED forward).
    output logic [NUM_WARPS-1:0]    gb_busy_q,

    // -----------------------------------------------------------------
    // Fill face — the L1's line-extraction writeback (§5.2.1 *Write port*).
    // REGISTERED forward, guaranteed-accept, at most one per cycle.
    // -----------------------------------------------------------------
    input  logic                    wb_valid_q,
    input  logic [LANES*WORD_W-1:0] wb_data_q,
    input  logic [LANES-1:0]        wb_mask_q,
    input  logic [CLIENT_TAG_W-1:0] wb_tag_q,

    // -----------------------------------------------------------------
    // Writeback request out (PROVISIONAL — the §4.7 arbiter's face; see the
    // header). REGISTERED forward, held until `wbr_accept`.
    // -----------------------------------------------------------------
    output logic                    wbr_valid_q,
    output logic [WARP_W-1:0]       wbr_warp_q,
    output logic [4:0]              wbr_dest_q,
    output logic [LANES-1:0]        wbr_mask_q,
    output logic [LANES*WORD_W-1:0] wbr_data_q,

    // Backward control in (COMBINATIONAL: producer = the writeback arbiter,
    // consumer = this unit). Illegal while `!wbr_valid_q`.
    input  logic                    wbr_accept
);

    localparam int unsigned WORD_BYTES = WORD_W / 8;
    localparam int unsigned RAM_W      = LANES * WORD_W;
    localparam int unsigned RAM_BE_W   = RAM_W / 8;

    // Increment constants, written as replication-concat literals so no
    // integer-width comparison or apostrophe cast appears (both are outside
    // the frontend-intersection subset — rtl_coding_standard.md).
    localparam logic [NUM_WARPS-1:0] ONE_OH  = {{(NUM_WARPS-1){1'b0}}, 1'b1};
    localparam logic [NUM_WARPS-1:0] ALL_OH  = {NUM_WARPS{1'b1}};
    localparam logic [WARP_W-1:0]    ONE_PTR = {{(WARP_W-1){1'b0}}, 1'b1};

    // Elaboration guards, in the house static-assert idiom (an instance of a
    // module that does not exist, so a violation fails elaboration under the
    // assertion's NAME and costs nothing when it holds).
    localparam int BAD_WARP_COUNT = (((1 << WARP_W) != NUM_WARPS)
                                     || (NUM_WARPS < 2)) ? 1 : 0;
    localparam int BAD_WORD_WIDTH = ((WORD_W % 8 != 0)
                                     || (RAM_W % 8 != 0)) ? 1 : 0;
    localparam int BAD_TAG_WIDTH  = (CLIENT_TAG_W < WARP_W) ? 1 : 0;
    generate
    if (BAD_WARP_COUNT != 0) begin : g_warp_count_guard
        lsu_gather_file_warp_count_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    if (BAD_WORD_WIDTH != 0) begin : g_word_width_guard
        lsu_gather_file_value_width_must_be_a_whole_number_of_bytes u_static_assert ();
    end
    if (BAD_TAG_WIDTH != 0) begin : g_tag_width_guard
        lsu_gather_file_client_tag_must_carry_the_warp_index u_static_assert ();
    end
    endgenerate

    // ---- per-buffer control state (§5.2.1's structure table) ---------------
    // `values` is not here — it is the RAM below. `filled_count` is not here
    // either: completion is mask equality (see the header).
    logic [4:0]       dest_q       [NUM_WARPS];
    logic [LANES-1:0] expected_q   [NUM_WARPS];
    logic [LANES-1:0] slot_valid_q [NUM_WARPS];

    // ---- the presentation sequencer ----------------------------------------
    // GB_IDLE   nothing presenting; a completion may be picked.
    // GB_PICK   the winner is registered; the RAM read is issued from it.
    // GB_READ   the read is in flight (OUTPUT_REG=1, so one cycle here).
    // GB_PRESENT the request is up and held until `wbr_accept`.
    typedef enum logic [1:0] {
        GB_IDLE    = 2'd0,
        GB_PICK    = 2'd1,
        GB_READ    = 2'd2,
        GB_PRESENT = 2'd3
    } gb_state_e;

    gb_state_e         state_q;
    gb_state_e         state_d;
    logic [WARP_W-1:0] rr_ptr_q;
    logic              pick_go;
    logic              rd_go;
    logic              accept_fire;

    // ---- completion, and the two dispositions §5.2.1 gives it ---------------
    // `complete_q` is a REGISTERED per-warp bit, written at the FILL that
    // finishes the buffer rather than re-derived every cycle from a bank of
    // comparators. The two are the same fact on the same cycle — a fill's
    // `slot_valid_q | wb_mask_q` is exactly what `slot_valid_q` becomes — but
    // the registered form takes NUM_WARPS x LANES bits of comparison out of the
    // selection cone and replaces it with ONE LANES-bit equality on the fill
    // path (P26 round 1 measured the parallel form at -5.022, `expected_q ->
    // wbr_mask_q`, with the compare bank at its head).
    //
    // No `gb_busy_q` qualification is needed or wanted: the bit is set only by
    // a fill (which by contract targets a busy, claimed, incomplete buffer) and
    // cleared by reset, by the claim that re-arms the buffer, and by the
    // release or drop that frees it — so `complete_q[w]` implies `gb_busy_q[w]`
    // by construction.
    logic [NUM_WARPS-1:0] complete_q;
    logic [NUM_WARPS-1:0] cand;      // completed, real destination: presents
    logic [NUM_WARPS-1:0] drop_oh;   // completed, x0 destination: released

    always_comb begin
        cand    = '0;
        drop_oh = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            cand[w]    = complete_q[w] && (dest_q[w] != 5'd0);
            drop_oh[w] = complete_q[w] && (dest_q[w] == 5'd0);
        end
    end

    // The fill's own completion test: the target row's slot bits and expected
    // mask, selected by the fill's warp, against the mask arriving with it.
    logic [WARP_W-1:0] fill_warp;
    logic [LANES-1:0]  fill_slot;
    logic [LANES-1:0]  fill_expected;
    logic              fill_completes;

    assign fill_slot      = slot_valid_q[fill_warp];
    assign fill_expected  = expected_q[fill_warp];
    assign fill_completes = ((fill_slot | wb_mask_q) == fill_expected);

    // ---- the round-robin pick ----------------------------------------------
    // A FLAT MASKED-PRIORITY SELECT, in two thinned-then-OR ranks. Thin the
    // candidate vector to the warps at or after the pointer (`above`), take its
    // lowest set bit; if there is none, the scan wrapped, so take the lowest
    // set bit of the unthinned vector instead. That is exactly the round-robin
    // order §5.2.1 asks for — scan rr_ptr..NUM_WARPS-1, then 0..rr_ptr-1 — and
    // every term in it is an 8-bit function of flops.
    //
    // THE ROTATE/ISOLATE/ROTATE IDIOM IT REPLACES was measured and rejected.
    // `{cand, cand} >> rr_ptr_q` -> `x & (~x + 1)` -> `{oh, oh} << rr_ptr_q`
    // puts a carry chain between two BARREL shifts of live data: 7.295 ns for
    // eight bits of logic (P26 round 2), interconnect-dominated and spread
    // across four columns, because the three stages have nothing in common to
    // place together. The flat form has no adder and no data shift at all — the
    // one shift left is `ALL_OH << rr_ptr_q`, a CONSTANT operand, which is a
    // pointer decoder rather than a shifter: one LUT rank of WARP_W inputs.
    //
    // THE PICK IS STILL ITS OWN CYCLE, for the reason it always was: putting
    // the winner's metadata mux behind any selection network in the same cycle
    // does not close 150 MHz (P26 round 1: the pick and the mux together are
    // ~8.4 ns of an 11.06 ns path). GB_PICK registers the winner into
    // `wbr_warp_q` — both the RAM's read address and the index the metadata mux
    // reads — and the mux runs the cycle after, against a settled index.
    logic [NUM_WARPS-1:0] at_or_above;   // warps at or after the pointer
    logic [NUM_WARPS-1:0] above;         // candidates among them
    logic [NUM_WARPS-1:0] above_oh;      // lowest set bit of `above`
    logic [NUM_WARPS-1:0] wrap_oh;       // lowest set bit of `cand`
    logic                 any_above;
    logic [NUM_WARPS-1:0] pick_oh;
    logic [WARP_W-1:0]    pick_warp;
    logic                 pick_valid;

    // Bit k is set for k >= rr_ptr_q. Shifting a constant all-ones vector is
    // the pointer decode written in the file's established `ONE_OH << idx`
    // idiom; no ordinal is ever compared against a signal.
    assign at_or_above = ALL_OH << rr_ptr_q;
    assign above       = cand & at_or_above;
    assign any_above   = |above;
    assign pick_valid  = |cand;

    // genvar declared outside the loop header, inside an explicit generate
    // region: Quartus Lite rejects both inline forms (rtl_coding_standard.md
    // § The subset is pinned empirically).
    genvar gk;

    generate
    for (gk = 0; gk < NUM_WARPS; gk++) begin : g_pick
        if (gk == 0) begin : g_first
            assign above_oh[gk] = above[0];
            assign wrap_oh[gk]  = cand[0];
        end else begin : g_rest
            assign above_oh[gk] = above[gk] && (above[gk-1:0] == '0);
            assign wrap_oh[gk]  = cand[gk]  && (cand[gk-1:0]  == '0);
        end
    end
    endgenerate

    // The wrap leg is reached only when no candidate sits at or after the
    // pointer, in which case every candidate is strictly below it — so the two
    // legs never both contribute and the select is a plain 2:1.
    assign pick_oh = any_above ? above_oh : wrap_oh;

    // One-hot to binary: bit b of the index is the OR of every one-hot
    // position whose ordinal has that bit set. The ordinal test folds at
    // elaboration, so no width-mixed comparison appears.
    always_comb begin
        pick_warp = '0;
        for (int unsigned b = 0; b < WARP_W; b++) begin
            for (int unsigned k = 0; k < NUM_WARPS; k++) begin
                if (((k >> b) & 32'd1) != 32'd0) begin
                    pick_warp[b] = pick_warp[b] | pick_oh[k];
                end
            end
        end
    end

    always_comb begin
        state_d = state_q;
        pick_go = 1'b0;
        rd_go   = 1'b0;
        case (state_q)
            GB_IDLE: begin
                if (pick_valid) begin
                    pick_go = 1'b1;
                    state_d = GB_PICK;
                end
            end
            GB_PICK: begin
                rd_go   = 1'b1;
                state_d = GB_READ;
            end
            GB_READ: begin
                state_d = GB_PRESENT;
            end
            GB_PRESENT: begin
                if (wbr_accept) begin
                    state_d = GB_IDLE;
                end
            end
            default: begin
                state_d = GB_IDLE;
            end
        endcase
    end

    // Qualifying the accept with the state costs nothing and keeps an
    // out-of-contract pulse (illegal while `!wbr_valid_q`) from releasing a
    // buffer that is not presenting.
    assign accept_fire = (state_q == GB_PRESENT) && wbr_accept;

    // ---- the three per-buffer events ---------------------------------------
    // Decoded to one-hot so the per-warp update below never compares a loop
    // ordinal against a signal (the MSHR file's `ONE_M << idx` idiom).
    logic [NUM_WARPS-1:0] claim_oh;
    logic [NUM_WARPS-1:0] fill_oh;
    logic [NUM_WARPS-1:0] release_oh;

    assign fill_warp  = wb_tag_q[WARP_W-1:0];
    assign claim_oh   = (ONE_OH << gcl_warp_q) & {NUM_WARPS{gcl_valid_q}};
    assign fill_oh    = (ONE_OH << fill_warp)  & {NUM_WARPS{wb_valid_q}};
    assign release_oh = (ONE_OH << wbr_warp_q) & {NUM_WARPS{accept_fire}};

    // The three are mutually exclusive per warp by the input contracts — a
    // fill cannot reach a complete buffer, and a claim cannot reach a busy
    // one, so nothing can claim on the cycle its predecessor is released or
    // DROPPED (`gb_busy_q` is still high on both of those cycles, and the
    // coalescer's gate reads it a cycle before it pulses). The priority below
    // is a deterministic tie-break, not a mechanism anything relies on: a claim
    // arriving on a drop cycle would leave the buffer freshly armed and
    // `complete_q[w]` clear, which is the same state the drop alone produces
    // plus the new load — no ordering hazard either way.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gb_busy_q  <= '0;
            complete_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (claim_oh[w]) begin
                    gb_busy_q[w]  <= 1'b1;
                    complete_q[w] <= 1'b0;
                end else if (release_oh[w] || drop_oh[w]) begin
                    gb_busy_q[w]  <= 1'b0;
                    complete_q[w] <= 1'b0;
                end else if (fill_oh[w]) begin
                    complete_q[w] <= fill_completes;
                end
            end
        end
    end

    // no-reset: dest_q / expected_q / slot_valid_q are read only through the
    // fill's completion test, the candidate split and the presentation latch,
    // all gated by `complete_q` or by a fill's own valid (both reset), and
    // every claim writes all three before its buffer becomes readable.
    always_ff @(posedge clk) begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (claim_oh[w]) begin
                dest_q[w]       <= gcl_dest_q;
                expected_q[w]   <= gcl_mask_q;
                slot_valid_q[w] <= '0;
            end else if (release_oh[w] || drop_oh[w]) begin
                slot_valid_q[w] <= '0;
            end else if (fill_oh[w]) begin
                slot_valid_q[w] <= slot_valid_q[w] | wb_mask_q;
            end
        end
    end

    // ---- the sequencer's own state ------------------------------------------
    // `wbr_valid_q` is a flop rather than a decode of `state_q` (the two are
    // provably identical) so the request face is a true flop output, as the
    // REGISTERED-forward classification promises.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q     <= GB_IDLE;
            wbr_valid_q <= 1'b0;
            rr_ptr_q    <= '0;
        end else begin
            state_q     <= state_d;
            wbr_valid_q <= (state_d == GB_PRESENT);
            // §5.2.1: the pointer advances on a real writeback's accept, and
            // on nothing else — an x0 drop must not perturb the ordering.
            if (accept_fire) begin
                rr_ptr_q <= wbr_warp_q + ONE_PTR;
            end
        end
    end

    // `wbr_warp_q` IS the pick register: loaded at GB_PICK's entry, it names the
    // RAM row to read and the buffer whose metadata the next cycle muxes out.
    // Nothing can move that buffer's state underneath it — a busy warp takes no
    // claim, a complete one takes no fill, a candidate is by definition not an
    // x0 drop, and a release needs an accept the sequencer is not yet offering.
    //
    // no-reset: wbr_warp_q / wbr_dest_q / wbr_mask_q are consumed only while
    // wbr_valid_q (reset) is set, plus wbr_warp_q as the read address under
    // `rd_go` (a state, reset) one cycle after its own load. wbr_warp_q
    // additionally gates `release_oh` through `accept_fire`, which is qualified
    // by the same valid.
    always_ff @(posedge clk) begin
        if (pick_go) begin
            wbr_warp_q <= pick_warp;
        end
        if (rd_go) begin
            wbr_dest_q <= dest_q[wbr_warp_q];
            wbr_mask_q <= expected_q[wbr_warp_q];
        end
    end

    // ---- the values ---------------------------------------------------------
    // Row = warp. The write port's byte enables are `wb_mask_q` widened to
    // each lane's word: lane l guards bytes [l*WORD_BYTES +: WORD_BYTES].
    logic [RAM_BE_W-1:0] ram_wben;

    always_comb begin
        ram_wben = '0;
        for (int unsigned l = 0; l < LANES; l++) begin
            ram_wben[l*WORD_BYTES +: WORD_BYTES] = {WORD_BYTES{wb_mask_q[l]}};
        end
    end

    // `wbr_data_q` IS the wrapper's output register — not a copy of it. Legal
    // because `rdata_q` holds while `ren` is low (the wrapper's artifact 4)
    // and no second read is issued until the present request is accepted, so
    // the face is stable for the whole hold.
    prim_ram_sdp_be #(
        .WIDTH      (RAM_W),
        .DEPTH      (NUM_WARPS),
        .OUTPUT_REG (1)
    ) u_values (
        .clk    (clk),
        .wen    (wb_valid_q),
        .wben   (ram_wben),
        .waddr  (fill_warp),
        .wdata  (wb_data_q),
        .ren    (rd_go),
        .raddr  (wbr_warp_q),
        .rdata_q(wbr_data_q)
    );

    // ---- the tag bits this unit does not own --------------------------------
    // Everything above WARP_W is the coalescer's to carry and nobody's to read
    // here (see THE TAG CONVENTION). Sunk rather than left dangling so the
    // lint gate keeps its teeth everywhere else — the `l1_fill_skid` idiom.
    generate
    if (CLIENT_TAG_W > WARP_W) begin : g_tag_sink
        logic unused_tag_sink;
        assign unused_tag_sink = |wb_tag_q[CLIENT_TAG_W-1:WARP_W];
    end
    endgenerate

endmodule
