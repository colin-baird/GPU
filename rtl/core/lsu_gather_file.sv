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
// a read-modify-write. Byte enables push the merge into the M10K's own write
// path (contract rule 2 — the wrapper is the only legal home for the storage).
//
// The CONTROL state stays in flops, because it is narrow and read every cycle:
// `busy`, `dest_reg`, `expected_mask`, `slot_valid`.
//
// ---------------------------------------------------------------------
// THE FILL ARRIVES AS TWO FACES: BEATS OF DATA, ONE PULSE OF CONTROL
//
// An extraction crosses the lane<->line boundary as the §5.3 phased walk — up
// to BEAT_LANES lanes per beat, N beats for the operation — and the L1's
// gather side hands those beats over AS THEY FINISH rather than assembling a
// warp-wide result first. There is nothing for such an assembly register to do
// that this unit's own write port does not: the beat's SERVE MASK becomes byte
// enables and the beat's PHASE places them inside the row. So the boundary is:
//
//   - `wbb_*` — THE DATA FACE, one record per beat, REGISTERED forward and
//     GUARANTEED-ACCEPT. Each beat is one RAM write: `wbb_valid_q` is the write
//     enable (already qualified as a GATHER at its source, so no scatter or
//     fill beat can reach the port), `wbb_tag_q` names the row, `wbb_data_q`
//     replicates across the row and `wbb_srv_q` placed at `wbb_ph_oh_q`'s
//     quarter selects which lanes of it land. The replicate-and-enable shape is
//     the same one the L1's own line write port uses; what it buys here is a
//     BE compose a quarter as wide as a warp-wide fill's would be.
//   - `wb_*` — THE CONTROL FACE, one pulse on the run's LAST beat, carrying the
//     operation's whole lane mask and its tag. This is the only event the
//     completion machinery below reacts to, and it is unchanged by the beats
//     underneath it: `slot_valid |= wb_mask_q`, the equality, `complete_q`, and
//     the x0 drop all key on this one pulse, exactly as they would if the
//     values had arrived in a single write.
//
// THERE IS NO BACKWARD WIRE ON EITHER FACE, and none is needed (design
// principle 6, sketched rather than assumed). §5.2.1 gives the machine ONE
// line-extraction port, so at most one beat can exist per cycle across all
// warps; this unit therefore needs exactly one RAM write port and no arbiter,
// and a write is never refused. A stall would in any case have to reach back
// into the L1's fixed beat sequencer, which has no stall input by construction.
//
// AN EMPTY BEAT WRITES NOTHING, and is not a corner: §5.3's walk publishes a
// beat for an empty phase too, its serve mask clear, and `prim_ram_sdp_be`
// defines `wen` with `wben == '0` as a fully-defined no-op (its artifact 4,
// WRITE ENABLE vs BYTE ENABLE). Keeping the walk uniform is worth more than a
// population-dependent valid.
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
// above `WARP_W` are not this unit's and are ignored. BOTH faces carry the
// tag and both decode it the same way: the beats need it because they write
// the row, and they run AHEAD of the control pulse that would otherwise be the
// only place a row index appeared.
//
// ---------------------------------------------------------------------
// READ-DURING-WRITE: WHY THE UNDEFINED CORNER IS UNREACHABLE
//
// `prim_ram_sdp_be` leaves a SAME-ADDRESS read-during-write UNDEFINED (its
// artifact 4). This unit reads a row only after that row's buffer is COMPLETE,
// and a complete buffer receives no further fills — every expected lane is
// already valid, and a fill may neither repeat a lane nor reach outside the
// expected mask. PER-BEAT WRITES DO NOT WEAKEN THAT, in either direction:
//
//   - EVERY BEAT OF A RUN LANDS AT OR BEFORE THE COMPLETING EDGE. A run's last
//     beat shares its cycle with the control pulse, so both are accepted at the
//     same edge — the edge that also sets `complete_q`. Earlier beats land
//     earlier still. The pick then costs a cycle and the read is issued the
//     cycle after that, so the read is accepted two edges after the last write
//     to the row it reads: strictly later, never coincident.
//   - NO LATER BEAT CAN TARGET A ROW BEING READ. A row is read only while its
//     buffer is complete, and the fill face's contract forbids a fill into a
//     complete buffer — which now reads as "no beat of any further run", since
//     a further run's beats are inseparable from the control pulse that would
//     violate the contract outright. The L1's own port makes the two runs
//     disjoint in time besides: it carries one operation at a time.
//   - THE HELD PRESENTATION IS IMMUNE. `wbr_data_q` IS the wrapper's output
//     register, which moves only on an accepted read (`ren` low holds it), so
//     beats landing in other rows while a request waits cannot disturb it.
//
// The only collisions that can occur are therefore MIXED-address (a beat into
// warp A while warp B's row is being read), which the wrapper defines fully.
// Nothing here depends on the undefined corner.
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
//     extraction's completion pulse; the cache has already committed the line.
//   - wbb_*_q: REGISTERED forward from `l1_cluster`, GUARANTEED-ACCEPT. The
//     extraction's per-beat data, at most one beat per cycle across all warps
//     (§5.2.1's single extraction port). No backward wire exists or is needed —
//     see THE FILL ARRIVES AS TWO FACES.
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
//   - A fill's BEATS carry the same tag as its control pulse, run at most one
//     per cycle, end on the pulse's own cycle with `wbb_last_q` set, and
//     between them serve exactly the lanes of `wb_mask_q` — each once. Beats of
//     two different fills never interleave.
//   - `wbr_accept` while `!wbr_valid_q` is ILLEGAL.
//   - Every input group is a flop output and is low during reset.
module lsu_gather_file #(
    // Lanes per warp (spec WARP_SIZE) and the per-lane value width.
    parameter int unsigned LANES        = 32,
    parameter int unsigned WORD_W       = 32,
    // Lanes carried per fill beat — §5.3's `line_port_beat_lanes`, the width of
    // the L1's lane<->line datapath. Must divide LANES; LANES / BEAT_LANES is
    // the phase count the beat face's one-hot names.
    parameter int unsigned BEAT_LANES   = 8,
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
    // Fill face, CONTROL half — the L1's line-extraction completion (§5.2.1
    // *Write port*). REGISTERED forward, guaranteed-accept, one pulse on the
    // extraction's last beat carrying every lane it populated.
    // -----------------------------------------------------------------
    input  logic                    wb_valid_q,
    input  logic [LANES-1:0]        wb_mask_q,
    input  logic [CLIENT_TAG_W-1:0] wb_tag_q,

    // -----------------------------------------------------------------
    // Fill face, DATA half — the extraction's per-beat values (§5.3's phased
    // walk). REGISTERED forward, guaranteed-accept, at most one beat per cycle
    // across all warps. One beat is one byte-enabled RAM write; see THE FILL
    // ARRIVES AS TWO FACES for why there is no backward wire.
    // -----------------------------------------------------------------
    input  logic                         wbb_valid_q,
    // The beat's BEAT_LANES finished lane words, slot l being lane
    // phase*BEAT_LANES + l of the warp.
    input  logic [BEAT_LANES*WORD_W-1:0] wbb_data_q,
    // Which of those slots are live. Clear throughout on an empty beat, which
    // writes nothing.
    input  logic [BEAT_LANES-1:0]        wbb_srv_q,
    // The beat's phase, one-hot: where its slots sit in the 32-lane row.
    input  logic [LANES/BEAT_LANES-1:0]  wbb_ph_oh_q,
    // The run's end marker, coincident with `wb_valid_q`. The data face's own
    // delimiter; the completion this unit acts on is the control pulse.
    input  logic                         wbb_last_q,
    input  logic [CLIENT_TAG_W-1:0]      wbb_tag_q,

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
    // The beat face's phase count: how many times a beat's data replicates
    // across the row, and how many placements its one-hot chooses between.
    localparam int unsigned BEATS      = LANES / BEAT_LANES;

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
    localparam int BAD_BEAT_SPLIT = ((BEAT_LANES == 0)
                                     || ((LANES % BEAT_LANES) != 0)) ? 1 : 0;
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
    if (BAD_BEAT_SPLIT != 0) begin : g_beat_split_guard
        lsu_gather_file_beat_lanes_must_divide_lanes u_static_assert ();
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
    // Row = warp, ONE WRITE PER FILL BEAT. The beat is a quarter of a row, so
    // it reaches the row the way the L1's own quarter beats reach a cache line:
    // REPLICATED across all BEATS placements, with byte enables set only inside
    // the one this beat's PHASE names. The replication is wires; the enables
    // are the whole per-beat cost, and they are a quarter of the width a
    // warp-wide fill's compose would be — BEAT_LANES serve bits widened to
    // WORD_BYTES each, steered by the phase one-hot.
    //
    // A beat whose serve mask is clear writes nothing (`prim_ram_sdp_be`'s
    // artifact 4: `wen` with `wben == '0` is a defined no-op), which is what
    // lets §5.3's walk publish empty phases without a special case here.
    logic [RAM_BE_W-1:0] ram_wben;
    logic [RAM_W-1:0]    ram_wdata;

    assign ram_wdata = {BEATS{wbb_data_q}};

    always_comb begin
        ram_wben = '0;
        for (int unsigned p = 0; p < BEATS; p++) begin
            if (wbb_ph_oh_q[p]) begin
                for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                    ram_wben[(p*BEAT_LANES + l)*WORD_BYTES +: WORD_BYTES] =
                        {WORD_BYTES{wbb_srv_q[l]}};
                end
            end
        end
    end

    // The beat's target row. Same convention as the control face's, on the same
    // low tag bits (THE TAG CONVENTION).
    logic [WARP_W-1:0] beat_warp;
    assign beat_warp = wbb_tag_q[WARP_W-1:0];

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
        .wen    (wbb_valid_q),
        .wben   (ram_wben),
        .waddr  (beat_warp),
        .wdata  (ram_wdata),
        .ren    (rd_go),
        .raddr  (wbr_warp_q),
        .rdata_q(wbr_data_q)
    );

    // ---- the fill-face bits this unit does not own --------------------------
    // Two of them, sunk rather than left dangling so the lint gate keeps its
    // teeth everywhere else — the `l1_fill_skid` idiom.
    //
    //   - EVERY TAG BIT ABOVE WARP_W, on both faces: the coalescer's to carry
    //     and nobody's to read here (see THE TAG CONVENTION).
    //   - `wbb_last_q`, the data face's in-band run delimiter. It is part of
    //     that face's contract — a consumer with no completion channel of its
    //     own would need it to know a run ended — but THIS consumer takes its
    //     completion event from the coincident control pulse, which carries the
    //     operation's whole lane mask and is what §5.2.1's equality is written
    //     against. Reading `wbb_last_q` instead would restate the same fact one
    //     face over with a narrower mask.
    logic unused_fill_sink;
    generate
    if (CLIENT_TAG_W > WARP_W) begin : g_tag_sink
        assign unused_fill_sink = wbb_last_q
                                  | (|wb_tag_q[CLIENT_TAG_W-1:WARP_W])
                                  | (|wbb_tag_q[CLIENT_TAG_W-1:WARP_W]);
    end else begin : g_no_tag_sink
        assign unused_fill_sink = wbb_last_q;
    end
    endgenerate

endmodule
