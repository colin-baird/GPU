// fetch_unit — the §4.2 fetch stage: the per-warp next-fetch PC file, the
// round-robin eligibility scan, the static branch predictor, the redirect
// apply and the fetch→decode register's sideband. It owns the SM's program
// counters and is their SOLE writer (§4.2 "Fetch remains the sole writer of
// the warp PC").
//
// Sim mirror: `FetchStage` (sim/src/timing/fetch_stage.cpp) together with
// `StaticDirectionalBranchPredictor` (sim/src/timing/branch_predictor.cpp).
//
// This module holds no instruction word. `instr_mem`'s read register IS the
// fetch→decode register for the word (`instr_mem`'s header), so an address
// presented during cycle N yields its word during N+1 alongside the
// `fd_valid_q`/`fd_oh_q`/`fd_warp_q`/`fd_pc_q` sideband this module registers.
//
// ---------------------------------------------------------------------
// THE PHYSICAL BUDGET THIS SHAPE IS BUILT TO
//
// Two device facts govern every structural decision below, and both are
// properties of the M10K block the instruction image lives in:
//
//   - A PATH LAUNCHED BY THE IMAGE'S READ DATA HAS ALMOST NO BUDGET. The
//     block's clock-to-out is most of the period and its clock column arrives
//     late relative to the fabric flops, so a word leaving `im_rdata_q` must
//     reach a capture flop within a couple of lookup levels. This module
//     therefore captures the arriving word RAW — `arr_word_q <= im_rdata_q`,
//     no enable, no decode, zero levels — and does every predecode from that
//     flop on the following cycle. Nothing else reads `im_rdata_q`.
//
//   - THE IMAGE'S ADDRESS MUST BE PRODUCED FROM FLOPS IN FOUR LEVELS. That is
//     the whole reason the pick is a registered-eligibility plane rather than
//     a live gate feeding priority encoders: from `elig_q` the pick is two
//     levels (THE PICK, below), the address mux behind it is two more, and the
//     address is reached in four. Everything the mux selects between is a
//     plain flop (`nxt_q`), so no candidate logic sits in front of it.
//
// A consequence, taken deliberately: THERE IS NO PATH FROM THE ARRIVING WORD
// TO THE IMAGE'S ADDRESS. A word's own predicted target cannot steer the same
// cycle's fetch, so the fetch loop is closed by sequential prefetch and a
// squash instead (THE FETCH LOOP, below).
//
// ---------------------------------------------------------------------
// THE THREE RANKS, AND WHAT EACH CYCLE DECIDES
//
//   THE PICK RANK reads `elig_q` — per-warp eligibility computed a cycle
//   earlier and EXACT (ELIGIBILITY, below) — masks it with the two registered
//   transients that must be applied live (`kill_oh_q`), and takes the first
//   live warp in the current scan order as a one-hot. The one-hot steers ONE
//   two-level AND-OR mux of the per-warp `nxt_q` flops onto `im_raddr`.
//
//   THE ARRIVAL RANK captures the word standing on `im_rdata_q` beside the
//   sideband that names it (`arr_word_q`, `arr_pc_q`, `arr_oh_q`,
//   `arr_valid_q`), all raw. The NEXT cycle it predecodes that word, decides
//   `arr_taken`, forms the target from `arr_pc_q` and the immediate, and
//   writes the warp's `nxt_q` on a taken verdict.
//
//   THE PRECOMPUTE RANK forms `elig_d` for the next cycle from this cycle's
//   committed state, this cycle's pick, and decode's next-state exports.
//
// ---------------------------------------------------------------------
// ELIGIBILITY IS REGISTERED, AND IT IS EXACT
//
// §4.2 states the gate arithmetically: warp w is ineligible when
// `buf.size() + inflight_to_w + 1 > capacity`, where `inflight_to_w` counts
// every upstream slot already holding an instruction destined for w. Write
//
//     S(N)[w] = size(N)[w] + inflight(N)[w]
//
// so the gate is exactly `S >= IB_DEPTH`. This unit needs `S(N+1)` at cycle N,
// and it gets it by MAINTAINING THE QUANTITY rather than by reading next-state
// faces: every input below is COMMITTED state, one flop away.
//
// THE MAINTAINED QUANTITY. Let
//
//     T(N)[w] = size(N)[w] + dq(N)[w] + pend(N)[w] + fd(N)[w]
//
// — the number of instructions belonging to w anywhere in the front end at
// cycle N: in its instruction buffer (`occ_q`, whose packed invariant makes
// `size >= k` exactly `occ_q[w][k-1]`), in decode's rank (`dq_oh_q`), in
// decode's pending slot (`pend_oh_q`), and in the fetch register (`fd_oh_q`).
// `S(N) = T(N)` by definition, since inflight is the last three terms.
//
// EVERY TRANSITION, and what it does to T:
//
//   PUSH (decode's rank or its pending slot writes a buffer slot). One entry
//     moves downstream: buffer +1, rank or slot −1. T UNCHANGED.
//   RANK LOAD (the fetch register's live word enters decode's rank). rank +1,
//     register −1. T UNCHANGED.
//   REFUSAL (a rank entry the buffer will not take loads the pending slot).
//     rank −1, slot +1. T UNCHANGED.
//   HOLD (`busy_q` standing over a live word). The register and the rank both
//     retain; the pending slot may still push, which is the PUSH case. T
//     UNCHANGED by the hold itself.
//   POP (`hd_pop[w]`, the scheduler taking the buffer's head). buffer −1.
//     T −1.
//   POP AND PUSH IN ONE CYCLE. buffer −1 +1, rank or slot −1. The push is a
//     move and the pop is the only net loss: T −1, the pop's term alone.
//   FETCH (a NEW word enters the register). T +1. "New" is `!hold &&
//     sel_oh[w]`: under a hold the register retains a word T ALREADY COUNTS,
//     which is why the fetch term is the pick and not the register's next
//     state. (`fd_d[w] = hold ? fd_oh_q[w] : sel_oh[w]` would count the held
//     word twice.)
//   SQUASH (the register's word is discarded instead of loaded into the rank,
//     THE FETCH LOOP below). T −1. `dead[w] = fd_oh_q[w] && doomed_spec`;
//     because `fd_oh_q` is one-hot, a redirect-doomed word can only belong to
//     the redirected warp, so this term needs no redirect case of its own.
//   REDIRECT (`rdr_oh_q[w]`). The buffer is flushed, the rank and slot entries
//     for w are dropped, the register's word is doomed, and w is killed out of
//     this cycle's scan so it cannot be fetched: T(N+1) = 0.
//   LAUNCH. Sets an address and a residency bit; moves no instruction. T
//     unchanged (and a launch is from idle, where T is 0).
//
// NOTHING CAN BE LOST, which is what makes the accounting closed rather than
// merely plausible: a rank entry the buffer refuses always finds the pending
// slot free, because an occupied pending slot IS `busy_q`, which freezes the
// rank; and the register's live word always reaches the rank, because
// `busy_q` over a LIVE word is the hold, which freezes the register too. The
// only cycle the register advances while the rank is frozen is one where the
// register's word is not live — the squash case, which the `dead` term counts.
//
// So, for a warp not being redirected,
//
//     S(N+1)[w] = T(N)[w] − hd_pop[w] − dead[w] + (!hold && sel_oh[w])
//
// and `blocked_d[w] = (S(N+1)[w] >= IB_DEPTH)`, forced to 0 when
// `rdr_oh_q[w]` stands.
//
// IMPLEMENTED AS FOUR THRESHOLDS, NOT AS AN ADDER. Expanding the gate over the
// three subtracted/added terms leaves only comparisons of T against four
// constants:
//
//     no new fetch:  blocked <=> T >= cap + pop + dead
//     a new fetch:   blocked <=> T >= cap − 1 + pop + dead
//
// so `tge[i] = (T >= IB_DEPTH − 1 + i)` for i in 0..3 is all that is needed.
// Each threshold is a function of `occ_q[w]` (IB_DEPTH bits) and the three
// in-flight bits alone — at the default depth six inputs, ONE LOOKUP off
// flops — because the packed invariant turns `T >= m` into `size >= m − n`
// with `n = dq + pend + fd`, i.e. one occupancy bit selected by how many
// in-flight slots are set. A negative index is the tautology `size >= 0` and
// an index past the depth is impossible, so both ends are constants; no
// degenerate depth needs a forced answer.
//
// THE FINAL LOOKUP IS ONE LEVEL BEHIND THE PICK. The fetch term depends on
// this cycle's own pick, so both answers are formed in PARALLEL with it —
// `blk_fetch[w]` assuming w is picked, `blk_nofetch[w]` assuming it is not —
// and the final lookup chooses between them on six inputs: `act_d`,
// `rdr_oh_q[w]`, the two blocked answers, `hold` and `sel_oh[w]`.
//
// THE FETCH REGISTER'S TERM COUNTS THE SLOT, NOT THE ENROLLMENT. §4.2's
// `current_output.warp == W` term is about the slot, so a word standing in the
// register counts even on the cycle it is discarded; the `dead` term is what
// removes it, at the edge it actually leaves.
//
// ONLY THE TRANSIENTS ARE APPLIED LIVE. A redirect and a retirement must mask
// their warp out of the scan of the cycle they stand on — §4.2 point 4's
// "fetching for that warp resumes at the new PC on the next round-robin slot",
// and §6.5's exclusion of a warp being retired — and neither is known a cycle
// ahead. Both arrive already registered and already merged, as `kill_oh_q`,
// so the live term is one AND: `live = elig_q & ~kill_oh_q`.
//
// ---------------------------------------------------------------------
// THE PICK IS A POINTER-PRIORITY PLANE, TWO LEVELS DEEP
//
// §4.2's scan starts at the round-robin pointer and takes the first eligible
// warp at or past it, else the first eligible overall. Equivalently: it takes
// the live warp of least SCAN POSITION, `pos(x) = (x - rr) mod NUM_WARPS`.
// The plane states that order as a registered relation —
//
//     prio_q[w][v] = "v precedes w in this cycle's scan order"
//                  = pos(v) < pos(w)
//
// — committed from `rr_d` beside the pointer itself, because the pointer's
// next value is known a cycle ahead (it advances unconditionally). The pick
// is then
//
//     sel_oh[w] = live[w] & ~|(live & prio_q[w])
//
// which is one lookup rank of AND-OR partials and one lookup to combine them:
// TWO levels from `elig_q`, with no encoder, no rotation and no second-chance
// select in series behind the first. The result is one-hot or all-zero — two
// live warps cannot both lack a live predecessor, because the relation is a
// strict total order — and it is already in warp order for the address mux.
//
// `sel_warp` encodes it to binary for the fetch register's sideband only; it
// feeds a flop and nothing on the address path.
//
// ---------------------------------------------------------------------
// THE FETCH LOOP: SEQUENTIAL PREFETCH WITH SQUASH
//
// `nxt_q[w]` is the address warp w's next fetch will use, and it is a plain
// flop so that it can be the address mux's candidate directly. Its writers, in
// priority order:
//
//   1. LAUNCH (§6.2 step 4). `lch_valid && lch_warps[w]` sets `lch_pc`.
//   2. REDIRECT (§4.2 point 3). `rdr_valid_q && rdr_oh_q[w]` sets the resolved
//      actual next PC. It beats the arrival by construction: the word the same
//      redirect retires must not write the PC it predicted.
//   3. TAKEN ARRIVAL. The arrival rank's verdict on w's own word.
//   4. SEQUENTIAL. A fetch of w advances w's own flop by 4.
//
// Arm 4 is the guess: at the moment a fetch is issued, the previous word of
// that warp may still be in flight, so the only address available is the
// sequential one. Arm 3 corrects it, and TWO CYCLES OF FETCH FOR THAT WARP CAN
// HAVE USED THE GUESS BEFORE THE CORRECTION LANDS. Both are squashed:
//
//   - `spec_q` marks a fetch issued while its own warp's word was ARRIVING.
//     `arr_*` describes exactly that word one cycle later, so
//     `spec_q & arr_taken` says "the guess I issued last cycle followed a word
//     that turned out taken" — the warp match needs no compare, because
//     `spec_q` was formed as `sel_oh & fd_oh_q` and `arr_oh_q` is that same
//     `fd_oh_q`.
//   - `spec2_q` marks a fetch issued in the cycle a taken arrival was being
//     RESOLVED for the same warp. The target lands in `nxt_q` at the end of
//     that cycle, so a fetch issued during it read the stale value and is dead
//     too.
//
// `doomed_spec = (spec_q & arr_taken) | spec2_q`, and a doomed word is treated
// as absent by every consumer exactly like a redirect-doomed one. The OR of
// the two terms is not belt-and-braces: when the standing word is itself
// spec-doomed its `arr_valid_q` is clear, so `arr_taken` is clear, and
// `spec2_q` is the only term that can retire the fetch issued behind it.
//
// SINGLE-WARP BEHAVIOUR. A taken word arriving at cycle A, whose warp is
// re-picked at A and again at A+1, produces two dead words and fetches its
// target at A+2. With other warps filling those slots there are no dead words
// at all: a warp not re-picked until A+2 reads the corrected `nxt_q`.
//
// REDIRECTS NEED NO SECOND DOOM. The word standing while `rdr_oh_q` stands is
// doomed, `nxt_q` takes the target at that edge, and the warp is killed for
// that cycle — so no fetch of that warp can have been issued in the cycle the
// target was written, and the next one reads the target.
//
// A WORD'S ARRIVAL IS CAPTURED ONCE. `fd_new_q <= !hold` marks the cycle a
// word is NEW in the fetch register; `arr_valid_q` takes `fd_live & fd_new_q`,
// so a word held under backpressure does not write the PC file a second time —
// which would revert a sequential increment issued behind it.
//
// The full 32-bit adds target flops (`nxt_q` and `fd_pc_q`); only the low
// $clog2(IMEM_WORDS)+2 bits reach the image's address.
//
// ---------------------------------------------------------------------
// THE DOOMED WORD
//
// `doomed_rdr = |(fd_oh_q & rdr_oh_q)`. A redirected warp's word standing in
// the fetch register is dead: its buffer is being flushed and its PC reset in
// this same cycle, so the word can never be enrolled. `fd_live` is the
// exported "there is a word here worth taking" — `fd_valid_q` with both dooms
// masked — and decode gates its own rank load on it.
//
// The fetch register's Q does NOT change mid-cycle. Masking at every consumer
// is the synthesis-faithful encoding of "the committed slot is treated as
// cleared for this cycle's decisions"; a producer that tried to clear the
// register itself would be describing a latch.
//
// ---------------------------------------------------------------------
// THE BACKPRESSURE HOLD, AND WHY `im_ren` IS ITS COMPLEMENT
//
// `hold = busy_q && fd_live`. On a hold nothing is fetched, the sideband flops
// retain, `skip_backpressure` pulses, and the round-robin pointer STILL
// advances (§4.2: "During a decode stall, the fetch round-robin pointer still
// advances per the standard rule").
//
// The guard is load-bearing: the hold applies only when the register holds a
// LIVE word. An EMPTY or doomed fetch register is refilled even while `busy_q`
// stands, because there is no word in it to lose. Getting this wrong costs a
// fetch slot on every bubble that coincides with a decode stall.
//
// `im_ren = !hold`, NOT `fetch_go`. The read enable reaches the image's own
// address register and shares the address's four-level budget, so the pick's
// "did anything win" reduction is kept out of it. A read accepted with nothing
// picked lands a word in `im_rdata_q` that `fd_valid_q` marks absent, and
// every consumer of the word is qualified by `fd_valid_q` or `fd_live` — the
// arrival rank through `arr_valid_q`, decode through `fd_live`. The word it
// overwrites is never a word anyone still wants: on an unheld cycle the
// standing word was either taken by decode (`busy_q` low) or doomed.
//
// ---------------------------------------------------------------------
// RESIDENCY IS DELIBERATELY DUPLICATED
//
// `warp_scheduler` keeps its own `active_q`, reset ALL-ACTIVE (nothing can
// issue before a launch anyway, because nothing has been fetched). This module
// keeps a SECOND copy, reset ALL-INACTIVE per §6.6 ("all warps are marked
// inactive"), so nothing is fetched until a launch pulse arrives. Both copies
// take the same §6.2 launch pulse and the same retirement pulse, so they agree
// from the launch onward; the duplication exists so that owning the PC file
// does not require re-plumbing the scheduler, and it collapses when the
// control plane lands and residency moves there.
//
// THE TWO COPIES APPLY THE LAUNCH DIFFERENTLY, and the difference is only
// invisible because §6.2's launch is a whole-kernel operation from machine
// idle. Here a launch SETS the named warps and leaves the rest alone; the
// scheduler REPLACES its whole plane with `lch_warps`, which is what keeps an
// unlaunched warp out of §4.9's barrier-release target. A second pulse naming
// a subset while a kernel is running would therefore drop the un-named warps
// from the scheduler and not from here — not a sequence the host interface can
// produce, and the disagreement collapses with the duplication.
//
// ---------------------------------------------------------------------
// NOT FROZEN BY THE WRITEBACK STALL — AND THE ABSENCE IS DELIBERATE
//
// §4.2: "The frontend, which is not frozen by the writeback stall, applies the
// flush on the first (non-repeat) cycle." There is therefore NO `wb_stall_q`
// input on this module, and adding one would be a divergence: a frozen front
// end would drop the redirect apply of a branch resolving into a stalled
// cycle. The §4.7 stall reaches this unit only indirectly, as decode
// backpressure once the buffers back up.
//
// ---------------------------------------------------------------------
// SPECULATION NEVER FAULTS
//
// A wrong-path or past-the-end PC is ordinary speculation (§4.2, and the same
// rule decode carries at §4.8.4): this module has no fault port and no range
// check. `instr_mem` takes the low word-index bits, so a past-the-end PC
// aliases within the image; an illegal word reaching the committed path panics
// at ISSUE as cause 0x2 (§4.8), never here.
module fetch_unit #(
    parameter int unsigned NUM_WARPS  = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W     = issue_pkg::WARP_W,
    // §4.2's parameterizable per-warp buffer depth (default 3). MUST equal the
    // depth of the `instr_buffer` whose `occ_q` arrives here — the threshold
    // selects are indexed from it.
    parameter int unsigned IB_DEPTH   = 3,
    // §4.1's instruction-image size in RV32 words (default 2048 = 8 KB).
    parameter int unsigned IMEM_WORDS = 2048
) (
    input  logic clk,
    input  logic rst_n,

    // ---- kernel launch in (REGISTERED forward, §6.2 step 4) ---------------
    // The only piece of the host interface this module implements, and it is
    // here because this module owns the PC file. A pulse sets every named
    // warp's next-fetch address to `lch_pc` (the host's `START_PC`) and its
    // residency bit. A warp launched on cycle N is first eligible on N+1: the
    // address lands at the same edge the residency bit does, and eligibility
    // is computed for N+1 from both. Argument-register preload (§6.3),
    // `STATUS.DONE` (§6.5) and `CTRL.RESET` (§6.6) belong to the control plane.
    input  logic                               lch_valid,
    input  logic [31:0]                        lch_pc,
    input  logic [NUM_WARPS-1:0]               lch_warps,

    // ---- ECALL retirement in (REGISTERED forward, §6.5) -------------------
    // The retiring warp as a one-hot-or-zero. It clears the residency bit at
    // this cycle's edge; the same warp is masked out of this cycle's scan
    // through `kill_oh_q`, which the producer forms from this and the
    // redirect together.
    input  logic [NUM_WARPS-1:0]               deact_oh_q,

    // ---- branch redirect in (REGISTERED forward, §4.2) --------------------
    // The ALU's EX3 transient, registered once at the front end's boundary and
    // applied in the cycle the registered form stands: the warp's next-fetch
    // address is set, its word in the fetch register is doomed, and the warp
    // is skipped by that cycle's scan. CONTRACT: `rdr_oh_q` is one-hot-or-zero
    // and non-zero exactly while `rdr_valid_q` stands.
    input  logic                               rdr_valid_q,
    input  logic [NUM_WARPS-1:0]               rdr_oh_q,
    input  logic [31:0]                        rdr_tgt_q,

    // ---- scan kill in (REGISTERED forward, §4.2 point 4, §6.5) ------------
    // The two transients that must mask a warp out of the scan of the cycle
    // they stand on, merged by the producer so this module applies ONE term to
    // the registered eligibility plane. CONTRACT: `kill_oh_q == rdr_oh_q |
    // deact_oh_q`.
    input  logic [NUM_WARPS-1:0]               kill_oh_q,

    // ---- branch-shadow clear out (REGISTERED forward, §4.3) ---------------
    // §4.2 point 3 ends with "and the `branch_in_flight` bit is cleared" as
    // part of the fetch stage's redirect apply, so the shadow clear is this
    // module's output: fetch is the architectural applier of the redirect. It
    // is the redirect one-hot itself, and it carries that input's rank.
    output logic [NUM_WARPS-1:0]               rdz_clear,

    // ---- decode-side committed state in (REGISTERED backward, §4.2) -------
    // Everything the eligibility precompute reads that lives downstream, all
    // of it COMMITTED — the gate is maintained as a quantity (header), so no
    // next-state face is needed and nothing here is a cycle of combinational
    // logic deep in someone else's stage.
    //
    // `busy_q` is decode's pending-slot valid — the backpressure stall.
    // `dq_oh_q` is the warp decode's rank holds, all-zero when it is empty;
    // `pend_oh_q` is the pending slot's warp, all-zero unless `busy_q`. Both
    // are qualified by their producer, so this module reads them bare.
    // CONTRACT on both: one bit or none.
    // `occ_q` is the instruction buffer's committed per-warp valid array,
    // slot 0 = head, packed from the head down — the invariant that turns
    // `size >= k` into the single bit `occ_q[w][k-1]`.
    input  logic                               busy_q,
    input  logic [NUM_WARPS-1:0]               dq_oh_q,
    input  logic [NUM_WARPS-1:0]               pend_oh_q,
    input  logic [NUM_WARPS-1:0][IB_DEPTH-1:0] occ_q,

    // ---- scheduler pop in (COMBINATIONAL backward, §4.3) ------------------
    // The head-face pop pulse, the only way an instruction leaves the front
    // end. It is the `−pop` term of the maintained quantity (header), and it
    // is read PER WARP: the producer drives at most one bit, but nothing here
    // depends on that, so the accounting is right for any subset.
    // CONTRACT: `hd_pop[w]` implies warp w's buffer is non-empty
    // (`occ_q[w][0]`) — popping an empty warp would credit an entry that
    // never existed.
    input  logic [NUM_WARPS-1:0]               hd_pop,

    // ---- fetch->decode register out (REGISTERED forward, §4.2) ------------
    // The sideband only. The instruction WORD is not here: it is `instr_mem`'s
    // read register, which stands beside these flops on the same cycle.
    // `fd_oh_q` is the warp as a one-hot, all-zero exactly when `fd_valid_q`
    // is clear (same enable, same reset). `fd_live` is COMBINATIONAL: the
    // valid with both dooms masked, which is what a consumer must qualify its
    // take with.
    output logic                               fd_valid_q,
    output logic [NUM_WARPS-1:0]               fd_oh_q,
    output logic [WARP_W-1:0]                  fd_warp_q,
    output logic [31:0]                        fd_pc_q,
    output logic                               fd_live,

    // ---- instruction memory port ------------------------------------------
    // `im_ren` accepts a read at this cycle's edge and is the ONLY thing that
    // moves `im_rdata_q`, so dropping it is the backpressure hold. `im_raddr`
    // is the selected warp's next-fetch address as a word index — RV32
    // instructions are 4-byte aligned (§4.1), so the slice starts at bit 2.
    output logic                               im_ren,
    output logic [$clog2(IMEM_WORDS)-1:0]      im_raddr,
    input  logic [31:0]                        im_rdata_q,

    // ---- observability out -------------------------------------------------
    // `active_q` is this module's residency copy and `all_inactive` the §6.5
    // termination condition the control plane will publish as `STATUS.DONE`
    // (committed state: it is true the cycle AFTER the last warp's retirement
    // commits). The two skip pulses are §4.2's `fetch_skip_backpressure` and
    // `fetch_skip_all_full` events, mutually exclusive by construction.
    // `arr_taken` / `arr_next_pc` are the arrival rank's verdict on the word
    // that stood in the fetch register LAST cycle — the static prediction that
    // writes the PC file — exported so a testbench can check the predecode on
    // every word the machine ever fetches. They are QUALIFIED BY the arrival's
    // own valid: with no live new word behind them `arr_taken` is low and
    // `arr_next_pc` means nothing.
    output logic [NUM_WARPS-1:0]               active_q,
    output logic                               all_inactive,
    output logic                               skip_backpressure,
    output logic                               skip_all_full,
    output logic                               arr_taken,
    output logic [31:0]                        arr_next_pc
);

    // ---- elaboration guards -----------------------------------------------
    // Static-assert idiom (as in `instr_mem`, `prio_lowest_oh`): an instance
    // of a module that does not exist, so a violated guard fails elaboration
    // under the assertion's NAME and costs nothing when it holds.
    //
    // The buffer depth floor is §4.2's own (the head face is two deep for
    // every warp irrespective of the depth parameter). The out-of-range
    // in-flight indices are handled below without a guard, by forcing the
    // answer.
    localparam int BAD_DEPTH = (IB_DEPTH < 2) ? 1 : 0;
    generate
    if (BAD_DEPTH != 0) begin : g_depth_guard
        fetch_unit_ib_depth_must_be_at_least_two u_static_assert ();
    end
    endgenerate

    // The image must be addressable, and its word index must fit in a PC.
    localparam int BAD_WORDS = ((IMEM_WORDS < 2) || ($clog2(IMEM_WORDS) > 30))
                             ? 1 : 0;
    generate
    if (BAD_WORDS != 0) begin : g_words_guard
        fetch_unit_imem_words_out_of_range u_static_assert ();
    end
    endgenerate

    localparam int unsigned AW = $clog2(IMEM_WORDS);

    localparam logic [WARP_W:0]   RR_ONE = 1;
    localparam logic [WARP_W:0]   NW_X   = (WARP_W+1)'(NUM_WARPS);
    localparam logic [WARP_W-1:0] NW_S   = WARP_W'(NUM_WARPS);

    genvar gw;
    genvar gg;
    genvar gi;

    // =========================================================================
    // Committed state
    // =========================================================================

    // The address each warp's next fetch will use. A plain flop, because it is
    // the address mux's candidate (header).
    logic [NUM_WARPS-1:0][31:0]           nxt_q;
    // Per-warp eligibility for THIS cycle, computed last cycle and exact.
    logic [NUM_WARPS-1:0]                 elig_q;
    // The round-robin pointer, and the scan order it induces, as a relation:
    // `prio_q[w][v]` is "v precedes w". Both are committed from the pointer's
    // next value, which is known a cycle ahead (it advances unconditionally).
    logic [WARP_W-1:0]                    rr_q;
    logic [NUM_WARPS-1:0][NUM_WARPS-1:0]  prio_q;
    // The arrival rank's raw capture of the word standing in the fetch
    // register, and the sideband that names it.
    logic [31:0]                          arr_word_q;
    logic [31:0]                          arr_pc_q;
    logic [NUM_WARPS-1:0]                 arr_oh_q;
    logic                                 arr_valid_q;
    // "The word standing in the fetch register is NEW this cycle", so a held
    // word's arrival is captured once.
    logic                                 fd_new_q;
    // The two squash marks (header). `spec_q`: last cycle's fetch was issued
    // while its own warp's word was arriving. `spec2_q`: last cycle's fetch
    // was issued while a taken arrival for its warp was being resolved.
    logic                                 spec_q;
    logic                                 spec2_q;

    // Forward declarations: the pick and the hold are read by the eligibility
    // precompute, which is written first because it is what the pick reads.
    logic [NUM_WARPS-1:0] sel_oh;
    logic                 hold;
    logic                 fetch_go;

    // =========================================================================
    // The arrival rank: the raw capture (header)
    // =========================================================================

    // Zero levels between the image's read register and these flops: no
    // enable, no decode, no select. Everything about the word is decided from
    // `arr_word_q` on the following cycle.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            arr_valid_q <= 1'b0;
            arr_oh_q    <= '0;
            fd_new_q    <= 1'b0;
        end else begin
            arr_valid_q <= fd_live && fd_new_q;
            arr_oh_q    <= fd_oh_q;
            fd_new_q    <= !hold;
        end
    end

    // no-reset: arr_word_q / arr_pc_q are consumed only through terms
    // qualified by arr_valid_q (reset) — the taken verdict, the PC file's
    // arrival write and the exported prediction alike.
    always_ff @(posedge clk) begin
        arr_word_q <= im_rdata_q;
        arr_pc_q   <= fd_pc_q;
    end

    // =========================================================================
    // The arrival rank: predecode and static prediction (§4.2)
    // =========================================================================
    //
    // This is a DELIBERATE DUPLICATE of the two lines `decode_unit` spends on
    // the same question: decode's copy rides on `ib_entry_t.predicted_taken`
    // to the ALU's resolve while this copy steers the PC file. Reconstructing
    // the target from the word here costs one opcode compare, one funct3 test
    // and one immediate mux — far less than carrying a 32-bit predicted target
    // beside the entry. The map below is bit-identical to `decode_unit`'s
    // `dec_predicted_taken` and to `StaticDirectionalBranchPredictor::
    // predict()`, LEGALITY QUALIFICATION INCLUDED.

    localparam logic [6:0] OPC_JAL    = 7'b1101111;
    localparam logic [6:0] OPC_BRANCH = 7'b1100011;

    logic [6:0] arr_opcode;
    logic [2:0] arr_f3;

    assign arr_opcode = arr_word_q[6:0];
    assign arr_f3     = arr_word_q[14:12];

    // BRANCH reserves funct3 0x2 and 0x3 (§2.1): a reserved value decodes to
    // INVALID, not to a branch, so it must predict NOT TAKEN. Without this
    // qualification a reserved encoding with bit 31 set would redirect the PC
    // to a garbage target that decode would never agree with.
    logic arr_f3_br_ok;
    logic arr_is_branch;
    logic arr_is_jal;

    assign arr_f3_br_ok  = (arr_f3 != 3'h2) && (arr_f3 != 3'h3);
    assign arr_is_branch = (arr_opcode == OPC_BRANCH) && arr_f3_br_ok;
    assign arr_is_jal    = (arr_opcode == OPC_JAL);

    // The B- and J-format immediates (§2.1), both already byte-scaled.
    logic [31:0] arr_imm_b;
    logic [31:0] arr_imm_j;

    assign arr_imm_b = {{19{arr_word_q[31]}}, arr_word_q[31], arr_word_q[7],
                        arr_word_q[30:25], arr_word_q[11:8], 1'b0};
    assign arr_imm_j = {{11{arr_word_q[31]}}, arr_word_q[31], arr_word_q[19:12],
                        arr_word_q[20], arr_word_q[30:21], 1'b0};

    // §4.2's fixed policy: a BACKWARD conditional branch is taken and a
    // forward one is not — and the B-immediate's sign IS the instruction's
    // sign bit, so the direction needs no adder. JAL is always taken. JALR is
    // fall-through (its register-indirect target is unknown at fetch time and
    // it is always mispredicted, resolved at execute). Every other word,
    // `SETRPC` and `JOIN` and illegal encodings included, is fall-through.
    logic        arr_br_taken;
    logic [31:0] arr_p4;
    logic [31:0] arr_pb;
    logic [31:0] arr_pj;
    logic [31:0] arr_tgt;

    assign arr_br_taken = arr_is_branch && arr_word_q[31];
    assign arr_taken    = arr_valid_q && (arr_br_taken || arr_is_jal);

    // Three adders side by side and ONE select behind them, rather than an
    // immediate select ahead of one adder: the select terms are opcode
    // decodes, and this keeps them off the carry chains' inputs.
    assign arr_p4 = arr_pc_q + 32'd4;
    assign arr_pb = arr_pc_q + arr_imm_b;
    assign arr_pj = arr_pc_q + arr_imm_j;

    assign arr_tgt     = arr_is_jal ? arr_pj : arr_pb;
    assign arr_next_pc = arr_taken  ? arr_tgt : arr_p4;

    // =========================================================================
    // The two dooms, the hold, and the image's read enable (header)
    // =========================================================================

    logic doomed_rdr;
    logic doomed_spec;

    assign doomed_rdr  = |(fd_oh_q & rdr_oh_q);
    assign doomed_spec = (spec_q && arr_taken) || spec2_q;

    assign fd_live = fd_valid_q && !doomed_rdr && !doomed_spec;
    assign hold    = busy_q && fd_live;

    assign rdz_clear = rdr_oh_q;

    // The read enable is the hold's complement and nothing else (header): a
    // read accepted with nothing picked lands a word the sideband marks
    // absent.
    assign im_ren = !hold;

    assign fetch_go          = !hold && (|sel_oh);
    assign skip_backpressure = hold;
    assign skip_all_full     = !hold && !(|sel_oh);

    // =========================================================================
    // The precompute rank: eligibility for the next cycle (§4.2, header)
    // =========================================================================

    logic [NUM_WARPS-1:0] lch_oh;      // the launch pulse as a one-hot mask
    logic [NUM_WARPS-1:0] act_d;       // residency's next state
    logic [NUM_WARPS-1:0] blk_fetch;   // blocked, assuming w is picked this cycle
    logic [NUM_WARPS-1:0] blk_nofetch; // blocked, assuming it is not
    logic [NUM_WARPS-1:0] elig_d;

    assign lch_oh = {NUM_WARPS{lch_valid}} & lch_warps;

    // The highest index the threshold selects can reach: `T >= IB_DEPTH + 2`
    // with no in-flight slot set.
    localparam int unsigned SZ_HI = IB_DEPTH + 2;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_elig
        // `sz[j]` is "warp w's buffer holds at least j entries", which the
        // buffer's packed invariant makes one bit of `occ_q[w]`. Both ends are
        // constants rather than storage: at least zero entries is a tautology,
        // and more than the depth is impossible.
        logic [SZ_HI:0] sz;

        for (gi = 0; gi <= int'(SZ_HI); gi++) begin : g_sz
            if (gi == 0) begin : g_zero
                assign sz[gi] = 1'b1;
            end else if (gi <= int'(IB_DEPTH)) begin : g_bit
                assign sz[gi] = occ_q[gw][gi-1];
            end else begin : g_over
                assign sz[gi] = 1'b0;
            end
        end

        // How many of the three in-flight slots hold an instruction for w,
        // as a thermometer of the count rather than as a sum: `T >= m` is
        // `size >= m − n`, so this is what steers the occupancy bit.
        logic n1;
        logic n2;
        logic n3;
        assign n1 = dq_oh_q[gw] || pend_oh_q[gw] || fd_oh_q[gw];
        assign n2 = (dq_oh_q[gw] && pend_oh_q[gw])
                 || (dq_oh_q[gw] && fd_oh_q[gw])
                 || (pend_oh_q[gw] && fd_oh_q[gw]);
        assign n3 = dq_oh_q[gw] && pend_oh_q[gw] && fd_oh_q[gw];

        // `tge[i] = (T >= IB_DEPTH - 1 + i)`. One lookup off flops each at the
        // default depth (three in-flight bits plus at most three occupancy
        // bits); a negative index clamps to the tautology, which is what
        // `size >= (a negative number)` means.
        logic [3:0] tge;

        for (gi = 0; gi < 4; gi++) begin : g_tge
            localparam int TH  = int'(IB_DEPTH) - 1 + gi;
            localparam int I1  = (TH - 1 < 0) ? 0 : TH - 1;
            localparam int I2  = (TH - 2 < 0) ? 0 : TH - 2;
            localparam int I3  = (TH - 3 < 0) ? 0 : TH - 3;
            assign tge[gi] = n3 ? sz[I3]
                           : n2 ? sz[I2]
                           : n1 ? sz[I1]
                                : sz[TH];
        end

        // The two terms that leave the front end at this edge (header): the
        // scheduler's pop, and the register's word being discarded instead of
        // enrolled.
        logic pop;
        logic dead;
        assign pop  = hd_pop[gw];
        assign dead = fd_oh_q[gw] && doomed_spec;

        // A launch beats a retirement naming the same warp: a warp being
        // started must run. This expression IS `active_q`'s next state, and
        // the residency flop below takes it unchanged.
        assign act_d[gw] = (active_q[gw] && !deact_oh_q[gw]) || lch_oh[gw];

        // The gate over the maintained quantity, expanded (header):
        //   no new fetch:  T >= cap + pop + dead
        //   a new fetch:   T >= cap - 1 + pop + dead
        // Both answers are formed in PARALLEL with the pick.
        assign blk_nofetch[gw] = (pop && dead) ? tge[3]
                               : (pop || dead) ? tge[2]
                                               : tge[1];
        assign blk_fetch[gw]   = (pop && dead) ? tge[2]
                               : (pop || dead) ? tge[1]
                                               : tge[0];

        // ONE lookup behind the pick: six inputs (header). A redirected warp
        // has everything of its own flushed at this edge and cannot be
        // fetched during it, so its next-cycle occupancy is zero and the
        // committed state this gate reads no longer describes it.
        assign elig_d[gw] = act_d[gw]
                         && (rdr_oh_q[gw]
                             || !((!hold && sel_oh[gw]) ? blk_fetch[gw]
                                                        : blk_nofetch[gw]));
    end
    endgenerate

    // Reset ALL-INELIGIBLE, pairing with residency's all-inactive power-up
    // (§6.6): nothing is fetched until a launch pulse has been precomputed in.
    always_ff @(posedge clk) begin
        if (!rst_n) elig_q <= '0;
        else        elig_q <= elig_d;
    end

    // =========================================================================
    // The pick rank: the round-robin scan (§4.2, header)
    // =========================================================================

    logic [NUM_WARPS-1:0] live;

    assign live = elig_q & ~kill_oh_q;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_pick
        // "Live, and no live warp precedes me." One-hot or all-zero, because
        // `prio_q` is a strict total order.
        assign sel_oh[gw] = live[gw] && !(|(live & prio_q[gw]));
    end
    endgenerate

    // The winner's index, for the fetch register's binary sideband only — it
    // feeds a flop and nothing on the address path. `sel_oh` is one-hot or
    // all-zero, so the priority of this loop never decides anything; it is an
    // encode, not a select.
    logic [WARP_W-1:0] sel_warp;
    always_comb begin
        sel_warp = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (sel_oh[w]) sel_warp = WARP_W'(w);
        end
    end

    // =========================================================================
    // The address (header)
    // =========================================================================

    // THE MUX'S SHAPE IS PINNED. Every candidate is a plain flop, so behind
    // `sel_oh` the mux is exactly two lookup levels: three (select, candidate)
    // pairs per first-level lookup — six inputs — and one OR of the partials
    // behind them. The group partials are kept nodes because, left alone,
    // synthesis emits the eight-way OR as a chain; two levels is the floor for
    // eight warps in six-input lookups, and the keeps cost nothing that shape
    // does not already need.
    localparam int unsigned MUX_GRP  = 3;
    localparam int unsigned MUX_NGRP = (NUM_WARPS + MUX_GRP - 1) / MUX_GRP;

    (* keep = 1 *) logic [MUX_NGRP-1:0][31:0] addr_part;

    generate
    for (gg = 0; gg < MUX_NGRP; gg++) begin : g_addr_part
        localparam int unsigned W_LO = gg * MUX_GRP;
        localparam int unsigned W_HI = ((gg + 1) * MUX_GRP < NUM_WARPS)
                                     ? (gg + 1) * MUX_GRP : NUM_WARPS;
        always_comb begin
            addr_part[gg] = '0;
            for (int unsigned w = W_LO; w < W_HI; w++) begin
                addr_part[gg] = addr_part[gg] | ({32{sel_oh[w]}} & nxt_q[w]);
            end
        end
    end
    endgenerate

    // The winner's candidate, so the pick steers a mux and the PC file needs
    // no read port.
    logic [31:0] addr_sel;
    always_comb begin
        addr_sel = '0;
        for (int unsigned g = 0; g < MUX_NGRP; g++) begin
            addr_sel = addr_sel | addr_part[g];
        end
    end

    assign im_raddr = addr_sel[AW+1:2];

    assign all_inactive = ~|active_q;

    // =========================================================================
    // The fetch->decode register's sideband (§4.2)
    // =========================================================================

    // `fd_oh_q` travels with `fd_valid_q`: under `!hold`, `fetch_go` is
    // `|sel_oh`, and `sel_oh` is all-zero exactly when that is clear, so the
    // one-hot is non-zero precisely while the valid is set.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fd_valid_q <= 1'b0;
            fd_oh_q    <= '0;
        end else if (!hold) begin
            fd_valid_q <= fetch_go;
            fd_oh_q    <= sel_oh;
        end
    end

    // no-reset: fd_warp_q / fd_pc_q are consumed only while fd_valid_q (reset)
    // is set — the arrival rank's capture, the in-flight accounting and
    // decode's take are all qualified by it. The capture enable is `fetch_go`,
    // which is low on a hold, so a held word keeps its sideband exactly as
    // `im_ren` keeps the word itself.
    always_ff @(posedge clk) begin
        if (fetch_go) begin
            fd_warp_q <= sel_warp;
            fd_pc_q   <= addr_sel;
        end
    end

    // =========================================================================
    // The squash marks (header)
    // =========================================================================

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            spec_q  <= 1'b0;
            spec2_q <= 1'b0;
        end else begin
            spec_q  <= fetch_go && (|(sel_oh & fd_oh_q));
            spec2_q <= fetch_go && arr_taken && (|(sel_oh & arr_oh_q));
        end
    end

    // =========================================================================
    // The PC file (§4.2, §6.2) and warp residency (§6.2, §6.5, §6.6)
    // =========================================================================

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_warp_state
        logic rdr_hit;
        logic arr_hit;
        logic seq_hit;

        // `rdr_oh_q` is meaningful under `rdr_valid_q`, the same shape decode's
        // pending one-hot has under its valid.
        assign rdr_hit = rdr_valid_q && rdr_oh_q[gw];
        assign arr_hit = arr_taken && arr_oh_q[gw];
        assign seq_hit = fetch_go && sel_oh[gw];

        // Priority launch > redirect > taken arrival > sequential (header).
        // The sequential increment is taken off this warp's OWN flop rather
        // than off the address mux's output, so it is a per-warp adder in
        // parallel with the pick and not a rank behind it.
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                nxt_q[gw] <= 32'd0;
            end else if (lch_oh[gw]) begin
                nxt_q[gw] <= lch_pc;
            end else if (rdr_hit) begin
                nxt_q[gw] <= rdr_tgt_q;
            end else if (arr_hit) begin
                nxt_q[gw] <= arr_tgt;
            end else if (seq_hit) begin
                nxt_q[gw] <= nxt_q[gw] + 32'd4;
            end
        end
    end
    endgenerate

    // Residency takes the same next state the eligibility precompute reads, so
    // the two cannot disagree about which warps are resident (§6.6 reset
    // all-inactive).
    always_ff @(posedge clk) begin
        if (!rst_n) active_q <= '0;
        else        active_q <= act_d;
    end

    // =========================================================================
    // The round-robin pointer and its priority plane (§4.2, header)
    // =========================================================================
    //
    // The pointer advances unconditionally every cycle — successful fetch,
    // skip and backpressure hold alike — which is what makes the scan's
    // starting point rotate uniformly even when warps are skipped. Wrap-safe
    // increment rather than a mask, so a non-power-of-two NUM_WARPS counts
    // correctly.
    //
    // The plane is committed beside the pointer from the same next value, so
    // the pick reads a relation rather than deriving one. Reset pairs with the
    // pointer's: at pointer 0 the scan order is warp order, so a lower-numbered
    // warp precedes a higher-numbered one.
    logic [WARP_W:0]                     rr_sum;
    logic [WARP_W-1:0]                   rr_wrap;
    logic [WARP_W-1:0]                   rr_d;
    logic [NUM_WARPS-1:0][WARP_W:0]      pos_d;
    logic [NUM_WARPS-1:0][NUM_WARPS-1:0] prio_d;

    assign rr_sum  = {1'b0, rr_q} + RR_ONE;
    assign rr_wrap = rr_sum[WARP_W-1:0] - NW_S;
    assign rr_d    = (rr_sum >= NW_X) ? rr_wrap : rr_sum[WARP_W-1:0];

    // Each warp's position in the next cycle's scan: `(w - rr_d) mod
    // NUM_WARPS`, computed one bit wider than the index so the unwrapped sum
    // cannot overflow.
    always_comb begin
        for (int unsigned x = 0; x < NUM_WARPS; x++) begin
            logic [WARP_W:0] xw;
            xw = (WARP_W+1)'(x);
            pos_d[x] = (xw >= {1'b0, rr_d}) ? (xw - {1'b0, rr_d})
                                            : ((xw + NW_X) - {1'b0, rr_d});
        end
    end

    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            for (int unsigned v = 0; v < NUM_WARPS; v++) begin
                prio_d[w][v] = (pos_d[v] < pos_d[w]);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rr_q <= '0;
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                for (int unsigned v = 0; v < NUM_WARPS; v++) begin
                    prio_q[w][v] <= (v < w);
                end
            end
        end else begin
            rr_q   <= rr_d;
            prio_q <= prio_d;
        end
    end

endmodule
