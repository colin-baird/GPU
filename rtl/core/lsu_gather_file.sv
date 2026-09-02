// lsu_gather_file — the LOAD GATHER BUFFER FILE (spec §5.2.1): the one and
// only assembly point for load data on its way to the register file. Each
// resident warp owns ENTRIES buffers; each buffer collects the per-lane values
// of a single in-flight load as the L1 extracts them, one cache line at a time,
// and emits ONE writeback packet when the load's active lanes are all present.
//
// Sim mirror: `LoadGatherBufferFile` (sim/include/gpu_sim/timing/
// load_gather_buffer.h). The architectural state is the same set of fields
// §5.2.1 tabulates; the two schedule points this unit's storage imposes, and
// which the timing model charges identically, are named under THE TWO
// SCHEDULE POINTS below.
//
// ---------------------------------------------------------------------
// A BUFFER IS A (WARP, ENTRY) PAIR, AND THE ENTRY IS THE ONLY ROUTING KEY
//
// §5.2.1 gives a warp ENTRIES buffers, so every structure below — the values
// RAM's rows, the control flops, the busy vector, the completion bits and the
// round-robin pick — is indexed by the FLAT ROW
//
//     row = {warp, entry} = warp * ENTRIES + entry,   ROW_W = WARP_W + ENTRY_W
//
// and nothing anywhere in this unit disambiguates by `dest_reg`. The entry
// index rides the tag (THE TAG CONVENTION below) and names the row outright,
// which is the whole of the routing argument — no appeal to the scoreboard's
// WAW uniqueness is needed, and the timing model's mirror routes the same way.
// Per-warp write-after-write safety stays where §8 and §4.3 put it — the
// scoreboard's pending-write gate, and later the issue stage's per-warp
// LSU-outstanding gate — and is no part of this unit's routing.
//
// ---------------------------------------------------------------------
// THE VALUES LIVE IN BLOCK RAM, THE VALID BITS IN FLOPS
//
// §5.2.1's `values` field is 32 lanes x 32 bits per buffer — 32,768 bits at the
// shipped eight-warp, four-entry geometry. As flops that is several ALM budget
// rows spent on a structure that is written at most once per cycle and read at
// most once per load, which is the wrong side of the ledger: the tree's binding
// constraint is ALM, not M10K. So the values are ONE `prim_ram_sdp_be`
// instance — NUM_WARPS*ENTRIES rows of LANES*WORD_W bits, row = {warp, entry} —
// and the write port's PER-BYTE ENABLES are what make a partial extraction
// possible without a read-modify-write. Byte enables push the merge into the
// M10K's own write path (contract rule 2 — the wrapper is the only legal home
// for the storage). THE DEPTH IS EXPECTED TO BE FREE: the byte-enabled packing
// rule prices WIDTH, not depth (a x32 byte-enabled slice is one block whatever
// the row count up to 256), so 32 rows are expected to cost the same 32 blocks
// 8 rows did — an expectation the L4 fit owns, recorded as such in
// `fpga_resource_budget.md`.
//
// The CONTROL state stays in flops, because it is narrow and read every cycle:
// `busy`, `dest_reg`, `expected_mask`, and §5.2.1's `slot_valid` held as its
// complement inside the expected mask (`missing_q`, below) — now ENTRIES copies
// per warp.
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
//     fill beat can reach the port), `wbb_tag_q` names the row (warp AND
//     entry), `wbb_data_q`
//     replicates across the row and `wbb_srv_q` placed at `wbb_ph_oh_q`'s
//     quarter selects which lanes of it land. The replicate-and-enable shape is
//     the same one the L1's own line write port uses; what it buys here is a
//     BE compose a quarter as wide as a warp-wide fill's would be.
//   - `wb_*` — THE CONTROL FACE, one pulse on the run's LAST beat, carrying the
//     operation's whole lane mask and its tag. This is the only event the
//     completion machinery below reacts to, and it is unchanged by the beats
//     underneath it: the outstanding set's `&= ~wb_mask_q`, its zero test, the
//     disposition bits and the x0 drop all key on this one pulse, exactly as
//     they would if the values had arrived in a single write.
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
// COMPLETION IS THE OUTSTANDING SET EMPTYING, NOT A POPCOUNT, AND IT IS TESTED
// ONCE PER FILL. §5.2.1 states completion as
// `filled_count == popcount(expected_mask)`; this unit holds the lanes still
// OWED — `missing_q[r] == expected_mask[r] & ~slot_valid[r]` — and tests that
// the fill empties them. All three forms agree because a slot bit is only ever
// set inside the expected mask (a fill's mask is a subset of the claimed active
// mask — see the input contract below), so `slot_valid | wb_mask == expected`
// is exactly `missing & ~wb_mask == '0'`. The containment the equivalence rests
// on is a producer obligation, asserted in the testbench rather than gated
// here.
//
// HOLDING THE COMPLEMENT IS A TIMING DECISION, and it is the one the shape of
// this cone allows. Written as an equality the test reads THREE 32-bit
// operands per row — the row's slot bits, the row's expected mask and the
// broadcast fill mask — and P27 measured that family at 6.465 ns over four
// ranks, interconnect-dominated. The complement carries the same information in
// TWO, and `expected_q` leaves the completion cone entirely: its only remaining
// reader is the writeback's mask latch, a cycle later and behind a settled
// index. Same rank count, a third fewer nets crossing into the compare bank.
//
// The test is evaluated ON THE FILL, for the ONE row the fill targets —
// `(missing[r] & ~wb_mask) == '0'`, which is what `missing[r]` becomes at that
// same edge — and its answer is kept in the per-row disposition bits
// (`cand_q` / `drop_q`). A bank of comparators re-deciding the same fact every
// cycle would put LANES bits of test in front of the selection network, which
// is where P26's round-1 fit failed.
//
// THE FILL'S ROW IS SELECTED BY DECODED ENABLES, NOT BY A MUX. The obvious way
// to write that one test is to mux `missing_q` down to the fill's row first and
// test once — which at NUM_WARPS rows was an 8:1 in front of a 32-bit reduction
// and at NUM_WARPS*ENTRIES rows is a 32:1 in front of it: three added levels of
// select ahead of the three the reduction already costs, on the capture family
// P27 measures at negative margin. So the shape is inverted: EVERY ROW computes
// `missing_q[r] & ~wb_mask_q` and its own zero test unconditionally, and the
// fill's decoded one-hot is only the CAPTURE ENABLE on that row's disposition
// bit — the same decode `missing_q`'s own per-row update already uses. The cone
// is then flop -> AND-NOT -> zero test -> flop with no select in it at all, at
// the cost of a reduction per row instead of one, and — the point of choosing
// this over registering the fill select — IT ADDS NO CYCLE, so the completion
// -> writeback schedule below is unchanged at +3.
//
// ---------------------------------------------------------------------
// THE TAG CONVENTION (§5.2's "tags each with the claiming warp's
// gather-buffer ID")
//
// The L1's opaque client tag carries the buffer's identity in its low bits:
//
//     tag[WARP_W-1:0]          the claiming WARP
//     tag[WARP_W +: ENTRY_W]   the claimed ENTRY within that warp
//     tag[CLIENT_TAG_W-1 : WARP_W+ENTRY_W]   zero; read by neither unit
//
// and the row it names is `{warp, entry}`. The L1 never interprets the tag — it
// echoes on the writeback whatever the coalescer presented on the command — so
// the convention is owned jointly by `lsu_coalescer` (which builds the tag) and
// this unit (which decodes it); a change to one is a change to both, and the
// same three lines appear in that unit's header. THE CACHE STAYS OPAQUE: adding
// the entry field cost the L1 and its MSHR file nothing, because the tag
// already rides the request's meta from client face to writeback. BOTH faces
// carry the tag and both decode it the same way: the beats need it because they
// write the row, and they run AHEAD of the control pulse that would otherwise
// be the only place a row index appeared.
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
//     same edge — the edge that also sets the row's disposition bit. Earlier
//     beats land
//     earlier still. The pick then costs a cycle and the read is issued the
//     cycle after that, so the read is accepted two edges after the last write
//     to the row it reads: strictly later, never coincident.
//   - NO LATER BEAT CAN TARGET A ROW BEING READ. A row is read only while its
//     buffer is complete, and the fill face's contract forbids a fill into a
//     complete buffer — which now reads as "no beat of any further run", since
//     a further run's beats are inseparable from the control pulse that would
//     violate the contract outright. The L1's own port makes the two runs
//     disjoint in time besides: it carries one operation at a time. A warp's
//     OTHER entries are other ROWS, so their fills are mixed-address traffic
//     like any other warp's.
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
// OVER THE FLAT (WARP, ENTRY) SPACE from a pointer that advances ONLY on a real
// writeback's accept, to `winner + 1` — the fairness rule of §5.2.1's release,
// which names rows and not warps, so a warp with several completions queued
// takes its turns interleaved with everyone else's rather than in a block. It
// occupies A CYCLE OF ITS OWN: the winner is registered before the read address
// and the winner's metadata mux read it (see schedule point 1).
//
// The pick is written as a MASKED-PRIORITY select: thin the candidates to the
// rows at or after the pointer and take the lowest set bit, or, if that set is
// empty, take the lowest set bit of the whole vector. No adder and no barrel
// shift. The rotate/isolate/rotate idiom it replaces cost 7.295 ns for eight
// bits (P26 round 2); the section at the pick itself carries the measurement.
//
// WIDENING THE VECTOR DID NOT LEAVE THE STRUCTURE ALONE — P27 REFUTED THAT.
// At eight candidates the FLAT form (one prefix-zero chain per leg over the
// whole vector, a 2:1, then a one-hot-to-binary encode) closed with margin. At
// 32 it did not: the chain and the encode behind it measured NINE levels and
// 7.267 ns, 885 violating pairs, the worst launching at the very `dest_q` the
// candidate split then read. Widening a prefix-zero network is not one added
// rank — the encode behind it widens too, and both are pure depth. So the
// select is GROUPED at 32: PGROUPS bands, a band-wide chain and a band-wide
// occupancy chain in parallel, and the index taken as {band, within-band}
// rather than from a separate encode (THE SELECT IS GROUPED, at the pick). The
// ORDER is bit-identical — the lowest set bit is in the lowest occupied band —
// and the metadata mux behind it STILL RUNS IN THE FOLLOWING CYCLE against a
// settled registered winner. Collapsing the two into one cycle is what P26
// round 1 measured at 11.06 ns and is not reachable at any candidate count.
//
// A completed buffer whose `dest_reg` is `x0` writes no register (§8), so
// §5.2.1 DROPS it the cycle it completes: released without ever presenting,
// consuming no writeback-port cycle, and — the clause that makes the rule
// load-bearing rather than cosmetic — WITHOUT ADVANCING THE POINTER. An `x0`
// load never competed for the port, so it must not reorder the loads that do.
// The drop is therefore a pure per-ROW flop reset: it touches no shared
// resource, needs no RAM read, and can fire on any number of rows in the same
// cycle, including the cycle another buffer's writeback is accepted.
//
// THE DROP IS ALSO AN OUTSTANDING-COUNT COMPLETION, AND IT MUST LEAVE THE UNIT.
// §4.3's per-warp LSU-outstanding counter is decremented by whichever event
// ends a global entry, and for a load with at least one live lane there are two
// such events, not one: the writeback's release, and this drop. The release is
// visible on the boundary already (it is `wbr_valid_q && wbr_accept`, which the
// composition folds), but the drop releases WITHOUT EVER PRESENTING — so a unit
// that published only the request face would leak one count per `x0` load and
// wedge the warp's issue gate at `ENTRIES` of them. `gxd_valid_q` / `gxd_warp_q`
// is therefore a first-class face: a one-cycle REGISTERED pulse naming the
// dropped row's warp, raised on exactly the cycle `drop_q` stands, which is the
// cycle the timing model calls `release_outstanding` on its own drop path.
//
// IT CARRIES NO FREEZE, and must not: this unit has no `wb_stall_q` input at
// all, and the drop reads the registered completion directly rather than a
// shared port, so it fires on frozen cycles as readily as on unfrozen ones. Its
// consumer (the scoreboard) is outside the writeback-stall freeze for the same
// reason every other completion family is (§8).
//
// ONE DROP PER CYCLE, AND THE FACE IS ONE WARP WIDE ACCORDINGLY. A row's
// `drop_q` rises only under `fill_oh[r]`, and `fill_oh` is one-hot — §5.2.1
// gives the machine ONE line-extraction port, so one control pulse exists per
// cycle machine-wide — and it falls on the very next edge. So at most one row
// can be dropping on any cycle, and the pulse needs no width beyond a single
// warp index. (The "any number of rows may drop at once" clause above is about
// the drop CONTENDING for nothing; it is the fill face, not the drop, that
// bounds the population.)
//
// WHICH DISPOSITION A COMPLETION TAKES IS DECIDED AT THE FILL, not read out of
// a completion bit afterwards. `dest_reg` is settled from the claim, so the
// completing fill can write `cand_q` or `drop_q` directly and the pick cone
// starts at a flop instead of at `complete & (dest != 0)`. Both bits still rise
// on exactly the edge the single completion bit did and fall on exactly the
// edges it did, so the drop still fires at T and the pick still runs at T.
//
// ---------------------------------------------------------------------
// THE TWO SCHEDULE POINTS (this unit's storage imposes them; the timing model
// charges the same two — `LSU_GATHER_WB_REQUEST_CYCLES` and its registered
// busy read)
//
//   1. COMPLETION -> WRITEBACK REQUEST IS +3 CYCLES. The values are in block
//      RAM at OUTPUT_REG=1 and the round-robin selection is a pipeline stage,
//      so the sequence is: cycle T the completion is visible in `cand_q` and
//      the WINNER IS PICKED; T+1 the read is issued from the registered
//      winner; T+2 the read is in flight; T+3 `wbr_valid_q` rises with
//      `wbr_data_q` already stable. The valid is sequenced behind the read
//      deliberately —
//      the data face is the RAM's own output register, not a copy of it, which
//      is what keeps 1,024 bits of flops out of this unit. That works because
//      the wrapper promises `rdata_q` HOLDS while `ren` is low, and no second
//      read is issued until the present one is accepted.
//
//      The pick stage is the third of those cycles and is a timing decision,
//      not a structural one: the selection network plus the winner's metadata
//      mux is ~8.4 ns of the 11.06 ns path P26 round 1 measured, and no amount
//      of narrowing at the front of that cone reaches 150 MHz with the mux
//      still behind it. The cycle survives both selection rewrites — the flat
//      one and P27's grouping of it — which shortened the network without
//      changing what stands behind it. The x0
//      DROP DOES NOT PAY THIS CYCLE: it fires off its own registered bit and still
//      fires at T, because it touches no shared resource and traverses no
//      selection.
//   2. THE CLAIM IS NOT FORWARDED COMBINATIONALLY. `gb_busy_q` is a flop
//      output, so a claim is visible to the coalescer the cycle AFTER it is
//      taken; the sim's `LoadGatherBufferFile` publishes its busy level the
//      same way (a REGISTERED read). The producer contract ("a claim never
//      targets a busy (warp, entry)") is what makes the placement
//      unobservable: the coalescer issues one claim and then waits.
//
//   NOT A SCHEDULE POINT: WRITEBACKS ACROSS ONE WARP'S ENTRIES MAY COMPLETE
//   OUT OF ORDER. §5.2.1 retains ordering WITHIN an entry — every fill of a
//   buffer lands before its writeback — and imposes none ACROSS a warp's
//   entries: a warp's second load can retire before its first if the first
//   missed and the second hit. That is architecturally sound because the
//   scoreboard's WAW gate makes concurrent entries of one warp name distinct
//   destination registers, so two writebacks can never race for the same
//   register file target. The round-robin pick over the flat row space is the
//   mechanism, and it is the spec's rule rather than this unit's choice.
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
//   - gcl_*_q: REGISTERED forward from the coalescer, GUARANTEED-ACCEPT,
//     carrying the ENTRY the coalescer chose as well as the warp. There is no
//     backward wire and none is needed: the coalescer's own gate is
//     `gb_busy_q`, read a cycle earlier.
//   - gb_busy_q: REGISTERED forward (the structural-hazard gate §5.2.1 makes
//     the coalescer stall on), one bit PER ROW, packed `{warp, entry}` — bit
//     `w*ENTRIES + e`. The coalescer reads a warp's whole ENTRIES-bit slice:
//     the gate is "the set is full", and the free entry it claims is the lowest
//     clear bit of that slice.
//   - wb_*_q: REGISTERED forward from `l1_cluster`, GUARANTEED-ACCEPT. The
//     extraction's completion pulse; the cache has already committed the line.
//   - wbb_*_q: REGISTERED forward from `l1_cluster`, GUARANTEED-ACCEPT. The
//     extraction's per-beat data, at most one beat per cycle across all warps
//     (§5.2.1's single extraction port). No backward wire exists or is needed —
//     see THE FILL ARRIVES AS TWO FACES.
//   - wbr_*_q: REGISTERED forward to the writeback arbiter, held until accept.
//   - wbr_accept: COMBINATIONAL backward (producer = the arbiter, consumer =
//     this unit). ILLEGAL while `!wbr_valid_q`.
//   - gxd_*_q: REGISTERED forward to §8's scoreboard, a one-cycle pulse per
//     `x0` drop, GUARANTEED-ACCEPT and FREEZE-EXEMPT (no backward wire exists;
//     the consumer's counter commits un-gated).
//
// INPUT CONTRACTS (unguarded — the producer owns them)
//   - At most one claim per cycle, and never to a (warp, entry) whose
//     `gb_busy_q` bit is set.
//   - `gcl_mask_q` is NON-EMPTY. `lsu_coalescer` completes a fully inactive
//     load at the unload with no claim (§5.2's residual seed), so a claim
//     always expects at least one fill. A zero mask would complete the buffer
//     at claim and present a zero-mask writeback — a shape nothing downstream
//     defines, kept unreachable by contract rather than guarded.
//   - A fill targets a busy (warp, entry)'s claimed load; its mask is a SUBSET
//     of that load's `expected_mask`; no lane is filled twice; and no fill
//     arrives for a buffer that is already complete.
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
    // Resident warps (§5.2.1). Power of two.
    parameter int unsigned NUM_WARPS    = lsu_pkg::NUM_WARPS,
    parameter int unsigned WARP_W       = lsu_pkg::WARP_W,
    // Gather buffers PER RESIDENT WARP (§5.2.1). Power of two, at least two —
    // a one-entry file has no entry field for the tag to carry, which is a
    // different unit rather than a corner of this one.
    parameter int unsigned ENTRIES      = 4,
    // The L1's opaque client tag; its low WARP_W + ENTRY_W bits name the
    // buffer (THE TAG CONVENTION).
    parameter int unsigned CLIENT_TAG_W = 16
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // -----------------------------------------------------------------
    // Claim face — the coalescer claiming a buffer for a load (§5.2.1
    // *Allocation*). REGISTERED forward; a one-cycle pulse. The claim names
    // the ROW: the warp AND the entry the coalescer picked out of that warp's
    // free set.
    // -----------------------------------------------------------------
    input  logic                        gcl_valid_q,
    input  logic [WARP_W-1:0]           gcl_warp_q,
    input  logic [$clog2(ENTRIES)-1:0]  gcl_entry_q,
    input  logic [4:0]                  gcl_dest_q,
    // The load's active mask (§2.6), latched as expected_mask and never
    // re-sampled.
    input  logic [LANES-1:0]            gcl_mask_q,

    // The coalescer's structural-hazard gate (REGISTERED forward), one bit per
    // row, packed {warp, entry} — bit `w*ENTRIES + e`.
    output logic [NUM_WARPS*ENTRIES-1:0] gb_busy_q,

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
    input  logic                    wbr_accept,

    // -----------------------------------------------------------------
    // x0-drop completion out (§5.2.1's drop, §4.3/§8's counter). REGISTERED
    // forward, one cycle per dropped buffer, naming that buffer's warp. This
    // is the second of the two events that end a live-lane load's entry — the
    // one that never reaches the writeback face — and it is FREEZE-EXEMPT:
    // this unit takes no stall of any kind, and the pulse stands on its own
    // cycle whether or not the machine's writeback port is stalled.
    // -----------------------------------------------------------------
    output logic                    gxd_valid_q,
    output logic [WARP_W-1:0]       gxd_warp_q
);

    localparam int unsigned WORD_BYTES = WORD_W / 8;
    localparam int unsigned RAM_W      = LANES * WORD_W;
    localparam int unsigned RAM_BE_W   = RAM_W / 8;
    // The beat face's phase count: how many times a beat's data replicates
    // across the row, and how many placements its one-hot chooses between.
    localparam int unsigned BEATS      = LANES / BEAT_LANES;

    // The flat buffer space: row = {warp, entry}, so a warp's entries occupy
    // one contiguous ENTRIES-bit slice of every per-row vector.
    localparam int unsigned ENTRY_W = $clog2(ENTRIES);
    localparam int unsigned ROWS    = NUM_WARPS * ENTRIES;
    localparam int unsigned ROW_W   = WARP_W + ENTRY_W;

    // The pick's band split (THE SELECT IS GROUPED, at the pick). Four bands
    // once there are enough rows to be worth two prefix ranks, two below that,
    // so every configuration keeps both index fields at least one bit wide.
    localparam int unsigned PGROUPS    = (ROWS >= 16) ? 4 : 2;
    localparam int unsigned GROUP_ROWS = ROWS / PGROUPS;
    localparam int unsigned GIDX_W     = $clog2(PGROUPS);
    localparam int unsigned WIDX_W     = $clog2(GROUP_ROWS);

    // Increment constants, written as replication-concat literals so no
    // integer-width comparison or apostrophe cast appears (both are outside
    // the frontend-intersection subset — rtl_coding_standard.md).
    localparam logic [ROWS-1:0]   ONE_OH  = {{(ROWS-1){1'b0}}, 1'b1};
    localparam logic [ROWS-1:0]   ALL_OH  = {ROWS{1'b1}};
    localparam logic [ROW_W-1:0]  ONE_PTR = {{(ROW_W-1){1'b0}}, 1'b1};

    // Elaboration guards, in the house static-assert idiom (an instance of a
    // module that does not exist, so a violation fails elaboration under the
    // assertion's NAME and costs nothing when it holds).
    localparam int BAD_WARP_COUNT = (((1 << WARP_W) != NUM_WARPS)
                                     || (NUM_WARPS < 2)) ? 1 : 0;
    localparam int BAD_ENTRY_COUNT = (((1 << ENTRY_W) != ENTRIES)
                                      || (ENTRIES < 2)) ? 1 : 0;
    localparam int BAD_WORD_WIDTH = ((WORD_W % 8 != 0)
                                     || (RAM_W % 8 != 0)) ? 1 : 0;
    localparam int BAD_TAG_WIDTH  = (CLIENT_TAG_W < ROW_W) ? 1 : 0;
    localparam int BAD_BEAT_SPLIT = ((BEAT_LANES == 0)
                                     || ((LANES % BEAT_LANES) != 0)) ? 1 : 0;
    // The pick's band split must tile the row space exactly and both index
    // fields must reconstruct the row ordinal — the whole equivalence of the
    // grouped select to the flat one rests on {band, within-band} BEING the
    // row index.
    localparam int BAD_BAND_SPLIT = (((GROUP_ROWS * PGROUPS) != ROWS)
                                     || ((1 << WIDX_W) != GROUP_ROWS)
                                     || ((1 << GIDX_W) != PGROUPS)
                                     || ((GIDX_W + WIDX_W) != ROW_W)) ? 1 : 0;
    generate
    if (BAD_WARP_COUNT != 0) begin : g_warp_count_guard
        lsu_gather_file_warp_count_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    if (BAD_ENTRY_COUNT != 0) begin : g_entry_count_guard
        lsu_gather_file_entries_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    if (BAD_WORD_WIDTH != 0) begin : g_word_width_guard
        lsu_gather_file_value_width_must_be_a_whole_number_of_bytes u_static_assert ();
    end
    if (BAD_TAG_WIDTH != 0) begin : g_tag_width_guard
        lsu_gather_file_client_tag_must_carry_the_warp_and_entry_index u_static_assert ();
    end
    if (BAD_BEAT_SPLIT != 0) begin : g_beat_split_guard
        lsu_gather_file_beat_lanes_must_divide_lanes u_static_assert ();
    end
    if (BAD_BAND_SPLIT != 0) begin : g_band_split_guard
        lsu_gather_file_pick_bands_must_tile_the_row_index u_static_assert ();
    end
    endgenerate

    // ---- per-buffer control state (§5.2.1's structure table) ---------------
    // One set per ROW = {warp, entry}. `values` is not here — it is the RAM
    // below. `filled_count` is not here either: completion is mask equality
    // (see the header).
    logic [4:0]       dest_q       [ROWS];
    logic [LANES-1:0] expected_q   [ROWS];
    // THE OUTSTANDING HALF OF THE SLOT VECTOR, NOT THE ARRIVED HALF. §5.2.1's
    // `slot_valid` and this are the same fact complemented inside the expected
    // mask (`missing_q[r] == expected_q[r] & ~slot_valid[r]`), and holding the
    // complement is what takes `expected_q` OUT of the completion cone — see
    // COMPLETION IS THE OUTSTANDING SET EMPTYING in the header.
    logic [LANES-1:0] missing_q    [ROWS];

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

    gb_state_e        state_q;
    gb_state_e        state_d;
    // The pick register: the winning ROW. `wbr_warp_q` is its warp half.
    logic [ROW_W-1:0] wbr_row_q;
    logic [ROW_W-1:0] rr_ptr_q;
    logic             pick_go;
    logic             rd_go;
    logic             accept_fire;

    // ---- completion, and the two dispositions §5.2.1 gives it ---------------
    // The pair is REGISTERED per row, written at the FILL that finishes the
    // buffer rather than re-derived every cycle from a bank of comparators. The
    // two are the same fact on the same cycle — a fill's `missing_q & ~wb_mask`
    // is exactly what `missing_q` becomes — but the registered form takes the
    // test out of the SELECTION cone entirely (P26 round 1 measured the
    // parallel form at -5.022, `expected_q -> wbr_mask_q`, with the compare
    // bank at its head), and splitting it by disposition takes the `dest_reg`
    // test out too (P27 measured that AND at the head of the pick).
    //
    // At most one of the pair is ever set for a row: they are written on the
    // same edge under complementary enables and cleared together. No
    // `gb_busy_q` qualification is needed or wanted: a bit is set only by a
    // fill (which by contract targets a busy, claimed, incomplete buffer) and
    // cleared by reset, by the claim that re-arms the buffer, and by the
    // release or drop that frees it — so either bit implies `gb_busy_q[r]`
    // by construction.
    logic [ROWS-1:0] cand_q;     // completed, real destination: presents
    logic [ROWS-1:0] drop_q;     // completed, x0 destination: released

    // The fill's completion test, PER ROW rather than behind a select of the
    // fill's row (see THE FILL'S ROW IS SELECTED BY DECODED ENABLES): every row
    // computes whether this fill empties its outstanding set, and the fill's
    // decoded one-hot below is the capture enable. A ROWS:1 mux in front of the
    // test is what this replaces.
    logic [ROW_W-1:0] fill_row;
    logic [ROWS-1:0]  row_completes;

    // ---- the round-robin pick ----------------------------------------------
    // A MASKED-PRIORITY SELECT over two legs, each leg's lowest set bit
    // resolved by BANDED prefix chains (THE SELECT IS GROUPED, below). Thin the
    // candidate vector to the rows at or after the pointer (`above`), take its
    // lowest set bit; if there is none, the scan wrapped, so take the lowest
    // set bit of the unthinned vector instead. That is exactly the round-robin
    // order §5.2.1 asks for over the FLAT (warp, entry) space — scan
    // rr_ptr..ROWS-1, then 0..rr_ptr-1 — and every term in it is a ROWS-bit
    // function of flops.
    //
    // THE ROTATE/ISOLATE/ROTATE IDIOM IT REPLACES was measured and rejected.
    // `{cand, cand} >> rr_ptr_q` -> `x & (~x + 1)` -> `{oh, oh} << rr_ptr_q`
    // puts a carry chain between two BARREL shifts of live data: 7.295 ns for
    // eight bits of logic (P26 round 2), interconnect-dominated and spread
    // across four columns, because the three stages have nothing in common to
    // place together. This form has no adder and no data shift at all — the
    // one shift left is `ALL_OH << rr_ptr_q`, a CONSTANT operand, which is a
    // pointer decoder rather than a shifter: one LUT rank of ROW_W inputs.
    // WHAT WIDENING TO ROWS CANDIDATES DID COST is the depth of the prefix
    // network and of the encode behind it, which is why the chains are banded
    // rather than flat (WIDENING THE VECTOR DID NOT LEAVE THE STRUCTURE ALONE,
    // in the header).
    //
    // THE PICK IS STILL ITS OWN CYCLE, for the reason it always was: putting
    // the winner's metadata mux behind any selection network in the same cycle
    // does not close 150 MHz (P26 round 1: the pick and the mux together are
    // ~8.4 ns of an 11.06 ns path), and the mux is a ROWS:1 now. GB_PICK
    // registers the winner into `wbr_row_q` — both the RAM's read address and
    // the index the metadata mux reads — and the mux runs the cycle after,
    // against a settled index.
    logic [ROWS-1:0]  at_or_above;   // rows at or after the pointer
    logic [ROWS-1:0]  above;         // candidates among them
    logic             any_above;
    logic [ROW_W-1:0] pick_row;
    logic             pick_valid;

    // Bit k is set for k >= rr_ptr_q. Shifting a constant all-ones vector is
    // the pointer decode written in the file's established `ONE_OH << idx`
    // idiom; no ordinal is ever compared against a signal.
    assign at_or_above = ALL_OH << rr_ptr_q;
    assign above       = cand_q & at_or_above;
    assign pick_valid  = |cand_q;

    // THE SELECT IS GROUPED, AND THE INDEX FALLS OUT OF THE GROUPING. Each leg
    // is split into PGROUPS contiguous bands of GROUP_ROWS rows. The lowest set
    // bit of a vector lies in its LOWEST NON-EMPTY BAND, at that band's own
    // lowest set position — and because GROUP_ROWS is a power of two, the row
    // ordinal IS the concatenation {band index, within-band index}. So the flat
    // prefix-zero chain and the one-hot-to-binary encode behind it become a
    // band-wide chain, a PGROUPS-wide chain over the band-occupancy bits, and a
    // mux of the bands' own indices — bit-identical order, half the prefix
    // depth, and no separate encode rank at all. The two legs and the 2:1
    // between them are unchanged (below).
    logic [GROUP_ROWS-1:0] abv_loh    [PGROUPS];
    logic [GROUP_ROWS-1:0] cnd_loh    [PGROUPS];
    logic [PGROUPS-1:0]    abv_gnz;
    logic [PGROUPS-1:0]    cnd_gnz;
    logic [PGROUPS-1:0]    abv_goh;
    logic [PGROUPS-1:0]    cnd_goh;
    logic [WIDX_W-1:0]     abv_widx_g [PGROUPS];
    logic [WIDX_W-1:0]     cnd_widx_g [PGROUPS];
    logic [GIDX_W-1:0]     abv_gidx;
    logic [GIDX_W-1:0]     cnd_gidx;
    logic [ROW_W-1:0]      abv_row;
    logic [ROW_W-1:0]      cnd_row;

    assign any_above = |abv_gnz;

    // genvars declared outside the loop headers, inside an explicit generate
    // region: Quartus Lite rejects both inline forms (rtl_coding_standard.md
    // § The subset is pinned empirically).
    genvar gk;
    genvar gg;

    generate
    for (gk = 0; gk < ROWS; gk++) begin : g_row
        // The fill's per-row completion test (see the header): unconditional,
        // selected by nothing, captured only under the fill's decoded enable.
        // Two operands, both this row's own flops plus the broadcast mask —
        // `expected_q` is not among them.
        assign row_completes[gk] = ((missing_q[gk] & ~wb_mask_q) == '0);
    end

    for (gg = 0; gg < PGROUPS; gg++) begin : g_band
        logic [GROUP_ROWS-1:0] abv_g;
        logic [GROUP_ROWS-1:0] cnd_g;

        assign abv_g = above[gg*GROUP_ROWS +: GROUP_ROWS];
        assign cnd_g = cand_q[gg*GROUP_ROWS +: GROUP_ROWS];

        assign abv_gnz[gg] = |abv_g;
        assign cnd_gnz[gg] = |cnd_g;

        // The band's own lowest set bit, one `prio_lowest_oh` per band per leg
        // — the same encoder the flat form ran over all ROWS bits, now over
        // GROUP_ROWS. The bands are separate INSTANCES rather than one encoder
        // behind a select for the reason the banding exists at all: depth.
        prio_lowest_oh #(
            .WIDTH  (GROUP_ROWS)
        ) u_abv_loh (
            .in_vec (abv_g),
            .out_oh (abv_loh[gg])
        );

        prio_lowest_oh #(
            .WIDTH  (GROUP_ROWS)
        ) u_cnd_loh (
            .in_vec (cnd_g),
            .out_oh (cnd_loh[gg])
        );
    end
    endgenerate

    // The band-level prefix that names the lowest occupied band — the same
    // encoder over the PGROUPS occupancy bits, run in parallel with the
    // band-wide chains above rather than behind them.
    prio_lowest_oh #(
        .WIDTH  (PGROUPS)
    ) u_abv_goh (
        .in_vec (abv_gnz),
        .out_oh (abv_goh)
    );

    prio_lowest_oh #(
        .WIDTH  (PGROUPS)
    ) u_cnd_goh (
        .in_vec (cnd_gnz),
        .out_oh (cnd_goh)
    );

    // One-hot to binary, twice per leg: within a band, and over the bands. Bit
    // b of an index is the OR of every one-hot position whose ordinal has that
    // bit set; the ordinal test folds at elaboration, so no width-mixed
    // comparison appears. The within-band indices are computed for EVERY band
    // in parallel and the band index selects between them, which is what keeps
    // the band prefix and the band contents off each other's path.
    always_comb begin
        for (int unsigned g = 0; g < PGROUPS; g++) begin
            abv_widx_g[g] = '0;
            cnd_widx_g[g] = '0;
            for (int unsigned b = 0; b < WIDX_W; b++) begin
                for (int unsigned k = 0; k < GROUP_ROWS; k++) begin
                    if (((k >> b) & 32'd1) != 32'd0) begin
                        abv_widx_g[g][b] = abv_widx_g[g][b] | abv_loh[g][k];
                        cnd_widx_g[g][b] = cnd_widx_g[g][b] | cnd_loh[g][k];
                    end
                end
            end
        end

        abv_gidx = '0;
        cnd_gidx = '0;
        for (int unsigned b = 0; b < GIDX_W; b++) begin
            for (int unsigned g = 0; g < PGROUPS; g++) begin
                if (((g >> b) & 32'd1) != 32'd0) begin
                    abv_gidx[b] = abv_gidx[b] | abv_goh[g];
                    cnd_gidx[b] = cnd_gidx[b] | cnd_goh[g];
                end
            end
        end

        abv_row = {abv_gidx, abv_widx_g[abv_gidx]};
        cnd_row = {cnd_gidx, cnd_widx_g[cnd_gidx]};
    end

    // The wrap leg is reached only when no candidate sits at or after the
    // pointer, in which case every candidate is strictly below it — so the two
    // legs never both contribute and the select is a plain 2:1. An all-zero
    // vector encodes to row 0 on either leg, the same answer the flat form
    // gave, and `pick_valid` is what keeps it uncaptured.
    assign pick_row = any_above ? abv_row : cnd_row;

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
    // Decoded to one-hot so the per-row update below never compares a loop
    // ordinal against a signal (the MSHR file's `ONE_M << idx` idiom). Every
    // index here is a ROW: the claim's is built from the face's two fields, the
    // fill's is unpacked from the tag (THE TAG CONVENTION).
    logic [ROW_W-1:0] claim_row;
    logic [ROWS-1:0]  claim_oh;
    logic [ROWS-1:0]  fill_oh;
    logic [ROWS-1:0]  release_oh;

    assign claim_row  = {gcl_warp_q, gcl_entry_q};
    assign fill_row   = {wb_tag_q[WARP_W-1:0], wb_tag_q[WARP_W +: ENTRY_W]};
    assign claim_oh   = (ONE_OH << claim_row) & {ROWS{gcl_valid_q}};
    assign fill_oh    = (ONE_OH << fill_row)  & {ROWS{wb_valid_q}};
    assign release_oh = (ONE_OH << wbr_row_q) & {ROWS{accept_fire}};

    // The three are mutually exclusive per row by the input contracts — a
    // fill cannot reach a complete buffer, and a claim cannot reach a busy
    // one, so nothing can claim on the cycle its predecessor is released or
    // DROPPED (`gb_busy_q` is still high on both of those cycles, and the
    // coalescer's gate reads it a cycle before it pulses). The priority below
    // is a deterministic tie-break, not a mechanism anything relies on: a claim
    // arriving on a drop cycle would leave the buffer freshly armed and both
    // disposition bits clear, which is the same state the drop alone produces
    // plus the new load — no ordering hazard either way.
    // THE COMPLETION BIT IS SPLIT BY DISPOSITION AT THE FILL, NOT AFTER IT.
    // §5.2.1 gives a completed buffer two dispositions and the split is decided
    // by `dest_q`, which has been settled since the claim — so the fill edge
    // can write the disposition directly instead of the pick cone re-deriving
    // it from a completion bit every cycle (P26's snipe round measured that AND
    // at the HEAD of the 32-candidate select, on the shape that kept ONE
    // completion bit per row and derived `cand` from it in the pick cone). The
    // disposition steers the ENABLE and never the D input: `row_completes` goes
    // to both flops unmodified, so the completion test's own cone gains
    // nothing. The unwritten bit of the pair is provably already clear — a fill
    // may not reach a complete buffer (input contract), and both bits fall
    // together on the claim, the release and the drop.
    //
    // THE EXPORTED DROP PULSE RIDES THE SAME ARM AS `drop_q`, which is what
    // makes the two coincide by construction rather than by a re-derivation
    // that could drift: `gxd_valid_q` defaults low every cycle and is raised by
    // the one row whose completing fill names an `x0` destination, so it stands
    // on exactly the cycle that row's `drop_q` stands. `fill_oh` is one-hot, so
    // at most one row can raise it (see ONE DROP PER CYCLE in the header) and
    // the loop's later iterations cannot overwrite an earlier row's set.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gb_busy_q   <= '0;
            cand_q      <= '0;
            drop_q      <= '0;
            gxd_valid_q <= 1'b0;
        end else begin
            gxd_valid_q <= 1'b0;
            for (int unsigned r = 0; r < ROWS; r++) begin
                if (claim_oh[r]) begin
                    gb_busy_q[r] <= 1'b1;
                    cand_q[r]    <= 1'b0;
                    drop_q[r]    <= 1'b0;
                end else if (release_oh[r] || drop_q[r]) begin
                    gb_busy_q[r] <= 1'b0;
                    cand_q[r]    <= 1'b0;
                    drop_q[r]    <= 1'b0;
                end else if (fill_oh[r]) begin
                    if (dest_q[r] != 5'd0) begin
                        cand_q[r] <= row_completes[r];
                    end else begin
                        drop_q[r]   <= row_completes[r];
                        gxd_valid_q <= row_completes[r];
                    end
                end
            end
        end
    end

    // no-reset: gxd_warp_q is consumed only when gxd_valid_q (reset) is set,
    // and every drop's pulse is raised by the same fill that loads this
    // register. The warp is the fill row's high field, the same half of the row
    // `wbr_warp_q` publishes on the request face.
    always_ff @(posedge clk) begin
        if (wb_valid_q) begin
            gxd_warp_q <= fill_row[ROW_W-1:ENTRY_W];
        end
    end

    // no-reset: dest_q / expected_q / missing_q are read only through the
    // fill's completion test, the fill's disposition split and the presentation
    // latch, all gated by `cand_q` / `drop_q` or by a fill's own valid (all
    // reset), and every claim writes all three before its buffer becomes
    // readable.
    always_ff @(posedge clk) begin
        for (int unsigned r = 0; r < ROWS; r++) begin
            if (claim_oh[r]) begin
                dest_q[r]     <= gcl_dest_q;
                expected_q[r] <= gcl_mask_q;
                missing_q[r]  <= gcl_mask_q;
            end else if (release_oh[r] || drop_q[r]) begin
                missing_q[r]  <= '0;
            end else if (fill_oh[r]) begin
                missing_q[r]  <= missing_q[r] & ~wb_mask_q;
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
                rr_ptr_q <= wbr_row_q + ONE_PTR;
            end
        end
    end

    // `wbr_row_q` IS the pick register: loaded at GB_PICK's entry, it names the
    // RAM row to read and the buffer whose metadata the next cycle muxes out.
    // Nothing can move that buffer's state underneath it — a busy row takes no
    // claim, a complete one takes no fill, a candidate is by definition not an
    // x0 drop, and a release needs an accept the sequencer is not yet offering.
    //
    // `wbr_warp_q` is the register-file target the §4.7 arbiter needs, and it is
    // the row's high field rather than a second register — the ENTRY half stays
    // internal, because the only consumer of it is this unit's own release.
    //
    // no-reset: wbr_row_q / wbr_dest_q / wbr_mask_q are consumed only while
    // wbr_valid_q (reset) is set, plus wbr_row_q as the read address under
    // `rd_go` (a state, reset) one cycle after its own load. wbr_row_q
    // additionally gates `release_oh` through `accept_fire`, which is qualified
    // by the same valid.
    always_ff @(posedge clk) begin
        if (pick_go) begin
            wbr_row_q <= pick_row;
        end
        if (rd_go) begin
            wbr_dest_q <= dest_q[wbr_row_q];
            wbr_mask_q <= expected_q[wbr_row_q];
        end
    end

    assign wbr_warp_q = wbr_row_q[ROW_W-1:ENTRY_W];

    // ---- the values ---------------------------------------------------------
    // Row = {warp, entry}, ONE WRITE PER FILL BEAT. The beat is a quarter of a row, so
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

    // The beat's target row. Same convention as the control face's, unpacked
    // from the same low tag fields (THE TAG CONVENTION).
    logic [ROW_W-1:0] beat_row;
    assign beat_row = {wbb_tag_q[WARP_W-1:0], wbb_tag_q[WARP_W +: ENTRY_W]};

    // `wbr_data_q` IS the wrapper's output register — not a copy of it. Legal
    // because `rdata_q` holds while `ren` is low (the wrapper's artifact 4)
    // and no second read is issued until the present request is accepted, so
    // the face is stable for the whole hold.
    prim_ram_sdp_be #(
        .WIDTH      (RAM_W),
        .DEPTH      (ROWS),
        .OUTPUT_REG (1)
    ) u_values (
        .clk    (clk),
        .wen    (wbb_valid_q),
        .wben   (ram_wben),
        .waddr  (beat_row),
        .wdata  (ram_wdata),
        .ren    (rd_go),
        .raddr  (wbr_row_q),
        .rdata_q(wbr_data_q)
    );

    // ---- the fill-face bits this unit does not own --------------------------
    // Two of them, sunk rather than left dangling so the lint gate keeps its
    // teeth everywhere else — the `l1_fill_skid` idiom.
    //
    //   - EVERY TAG BIT ABOVE THE ROW FIELDS, on both faces: the coalescer's to
    //     carry and nobody's to read here (see THE TAG CONVENTION).
    //   - `wbb_last_q`, the data face's in-band run delimiter. It is part of
    //     that face's contract — a consumer with no completion channel of its
    //     own would need it to know a run ended — but THIS consumer takes its
    //     completion event from the coincident control pulse, which carries the
    //     operation's whole lane mask and is what §5.2.1's equality is written
    //     against. Reading `wbb_last_q` instead would restate the same fact one
    //     face over with a narrower mask.
    logic unused_fill_sink;
    generate
    if (CLIENT_TAG_W > ROW_W) begin : g_tag_sink
        assign unused_fill_sink = wbb_last_q
                                  | (|wb_tag_q[CLIENT_TAG_W-1:ROW_W])
                                  | (|wbb_tag_q[CLIENT_TAG_W-1:ROW_W]);
    end else begin : g_no_tag_sink
        assign unused_fill_sink = wbb_last_q;
    end
    endgenerate

endmodule
