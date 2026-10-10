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
//     no enable, no decode, zero levels — and does the immediates and the
//     target adds from that flop on the following cycle. The single
//     exception is §4.2's DIRECTION BIT (`arr_taken_raw_q`), decoded in two
//     levels at the word's own edge because it is the term the squash, the
//     hold, `fd_live`, the read enable and the eligibility precompute all
//     stand behind; two levels is exactly the budget such a path has.
//     Nothing else reads `im_rdata_q`.
//
//   - THE IMAGE'S ADDRESS MUST BE PRODUCED FROM FLOPS IN FOUR LEVELS OR
//     FEWER. That is the whole reason the pick reads registered eligibility
//     and registered blocked-by-others partials rather than a live gate
//     feeding priority encoders: from `elig_q` and `pblk_q` the winner is ONE
//     lookup (THE PICK, below), the address mux behind it is two more, and
//     the address is reached in three. Everything the mux selects between is
//     a plain flop (`nxt_q`), so no candidate logic sits in front of it.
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
//   transients that must be applied live (`kill_win_oh`), and takes the first
//   live warp in the current scan order as a one-hot. The one-hot steers ONE
//   two-level AND-OR mux of the per-warp `nxt_q` flops onto `im_raddr`.
//
//   THE ARRIVAL RANK captures the word standing on `im_rdata_q` beside the
//   sideband that names it (`arr_word_q`, `arr_pc_q`, `arr_oh_q`,
//   `arr_valid_q`) and, decoded from the same word, §4.2's direction bit
//   (`arr_taken_raw_q`). The NEXT cycle it qualifies that bit into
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
//   SQUASH (the register's word is discarded instead of loaded into the rank).
//     T −1. `dead[w] = fd_oh_q[w] && doomed`, over the WHOLE doom — the
//     sequential squash (THE FETCH LOOP below) and the transient window (THE
//     DOOMED WORD below) alike, since a word that never enrolls must leave the
//     count however it died. `fd_oh_q` is one-hot, so the reduction collapses:
//     `fd_oh_q[w] && doomed` is `fd_oh_q[w] && (kill_win_oh[w] || doomed_spec)`.
//
//     The transient half of that term is load-bearing on exactly ONE cycle. On
//     the redirect's own cycle the warp's gate is overridden to 0 (below), so
//     nothing it says matters; on the cycle AFTER, the override is gone, the
//     buffer and both decode slots are already empty, and the only thing left
//     in the count is the dead word the redirect cycle fetched — without this
//     term the warp would carry a phantom entry into the cycle after that. For
//     a RETIRING warp the term never matters either way: `act_d` has already
//     made it ineligible, so its count is never consulted again.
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
// NOTHING IS APPLIED LIVE. The gate is entirely a flop: `elig_q` is what the
// pick reads, and a redirect or a retirement standing on this cycle reaches
// eligibility only through `elig_d`, i.e. from the NEXT cycle. §4.2 point 4's
// "fetching for that warp resumes at the new PC on the next round-robin slot"
// and §6.5's exclusion of a retiring warp are met at the level that matters —
// no word of theirs is ever enrolled — rather than by masking the scan: the
// one fetch such a warp can still win is doomed at its arrival (THE DOOMED
// WORD).
//
// ---------------------------------------------------------------------
// THE PICK IS A POINTER-PRIORITY PLANE, TWO LEVELS DEEP
//
// §4.2's scan starts at the round-robin pointer and takes the first eligible
// warp at or past it, else the first eligible overall. Equivalently: it takes
// the eligible warp of least SCAN POSITION, `pos(x) = (x - rr) mod NUM_WARPS`.
// That order is a relation —
//
//     prio_d[w][v] = "v precedes w in the next cycle's scan order"
//                  = pos(v) < pos(w)
//
// — formed from `rr_d`, because the pointer's next value is known a cycle
// ahead (it advances unconditionally). The scan is then "eligible, and no
// eligible warp precedes me":
//
//     sel_oh[w] = elig_q[w] & ~|(elig_q & precedes[w])
//
// where `precedes[w]` is that relation a cycle on. The whole of the reduction
// on the right is PRECOMPUTED: `elig_d` and `prio_d` are both available a
// cycle early, so the AND-OR is evaluated then
// and committed as `pblk_q[w]` — one partial per group of warps, each a
// single lookup over three (eligible, precedes) pairs. What is left at the
// pick is
//
//     sel_oh[w] = elig_q[w] & ~pblk_q[w][0] & ~pblk_q[w][1] & ...
//
// ONE lookup from flops, with no encoder, no rotation and no second-chance
// select. The address mux behind it is two more, so the image's address is
// reached in THREE levels. The result is one-hot or all-zero — two eligible
// warps cannot both lack an eligible predecessor, because the relation is a
// strict total order — and it is already in warp order for the address mux.
//
// THE TRANSIENTS ARE NOT IN THE PICK, and cannot be: `elig_q` and the
// partials over it are committed before the cycle's redirect and retirement
// are known. A warp being redirected or retired therefore still stands in the
// scan for that one cycle and may win it, fetching from an address the same
// cycle's write is about to replace. That word is dead, and THE DOOMED WORD
// below is what retires it; the cost is one fetch slot, and only when the
// warp actually wins the pick in that cycle.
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
// The first three arms are EARLY — every term in them is a flop or one lookup
// off one — and only the fourth stands behind this cycle's pick, so the three
// are resolved into one value and one "any of them fired" bit in parallel with
// the pick and the pick chooses between that and the increment in a single
// lookup per bit. The register is always enabled and the retain case rides as
// data, so the pick reaches a LUT input and never a clock-enable net.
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
// A warp whose redirect or retirement is standing has TWO dead words to
// retire, not one, because the transient is not in the pick (THE PICK above):
// the word already in the fetch register, and the word the same cycle's fetch
// may still have issued from the stale address. Both are covered by widening
// each transient to a TWO-CYCLE WINDOW —
//
//     kill_win_oh = rdr_oh_q | rdr_oh_q2 | deact_oh_q | deact_oh_q2
//     doomed_rdr  = |(fd_oh_q & kill_win_oh)
//
// where `rdr_oh_q2` / `deact_oh_q2` are the transients one cycle later. The
// second cycle catches EXACTLY the fetch issued during the first and nothing
// else: on the cycle `rdr_oh_q2[w]` stands, the register holds either the
// word fetched while `rdr_oh_q[w]` stood — which is the wrong-path word, and
// belongs to w only if w won that pick — or a word HELD from that cycle; and
// a held word cannot be w's, because w's word then was doomed by the live
// term and a doomed word is never held (the hold is guarded by `fd_live`).
//
// A redirected warp's word is dead because its buffer is being flushed and
// its PC reset; a retiring warp's is dead because the ECALL that retired it is
// older than the word, so nothing after it will ever execute (§6.5). `fd_live`
// is the exported "there is a word here worth taking" — `fd_valid_q` with
// every doom masked — and decode gates its own rank load on it.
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
    // §4.1's instruction-image size in RV32 words (default 8192 = 32 KB).
    parameter int unsigned IMEM_WORDS = 8192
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
    // through `kill_win_oh`, which is formed here from this and the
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

    // The pick's precomputed partials are grouped so each is ONE lookup over
    // three (eligible, precedes) pairs, and the pick that reads them is one
    // lookup over the eligibility bit and the group count.
    localparam int unsigned PGRP  = 3;
    localparam int unsigned PGRPS = (NUM_WARPS + PGRP - 1) / PGRP;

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
    // The round-robin pointer, committed from its own next value (it advances
    // unconditionally, so that value is known a cycle ahead).
    logic [WARP_W-1:0]                    rr_q;
    // The pick's "somebody ahead of me is eligible" partials, one per group of
    // warps, committed from `elig_d` and `prio_d` (THE PICK in the header).
    logic [NUM_WARPS-1:0][PGRPS-1:0]      pblk_q;
    // The two transients, one cycle later, so each covers the two-cycle window
    // THE DOOMED WORD describes.
    logic [NUM_WARPS-1:0]                 rdr_oh_q2;
    logic [NUM_WARPS-1:0]                 deact_oh_q2;
    // The arrival rank's raw capture of the word standing in the fetch
    // register, and the sideband that names it.
    logic [31:0]                          arr_word_q;
    logic [31:0]                          arr_pc_q;
    // §4.2's direction verdict on that word, decoded at the image's own edge
    // rather than a cycle behind it (the arrival rank, below).
    logic                                 arr_taken_raw_q;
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

    localparam logic [6:0] OPC_JAL    = 7'b1101111;
    localparam logic [6:0] OPC_BRANCH = 7'b1100011;

    // Zero levels between the image's read register and the word and sideband
    // flops: no enable, no decode, no select.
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

    // THE DIRECTION BIT IS CAPTURED WITH THE WORD, AND IT IS THE ONE THING
    // THAT IS. §4.2's taken/not-taken verdict is the deepest consumer of the
    // arriving word — it reaches the squash, the hold, `fd_live`, the image's
    // read enable and the eligibility precompute — so decoding it a cycle
    // later puts an opcode compare in front of all five. It is two lookup
    // levels off the word, which is the whole budget an M10K-launched path
    // has (header) and the same depth decode spends on its own form terms, so
    // it is captured here and the five consumers read a flop.
    //
    // THE TARGET IS NOT, and the split is deliberate: the immediates and the
    // adders behind them are wide and reach only `nxt_q` and `arr_next_pc`,
    // both flop-to-flop, so they stay on the following cycle where the whole
    // word is available and the depth is free.
    //
    // `arr_taken_raw_q` DUPLICATES the map applied to `arr_word_q` below, one
    // cycle earlier on the same bits. The bound checker pins the two against
    // each other outright, because a divergence between them would send the
    // PC file somewhere the exported verdict never claimed.
    logic arr_taken_raw;

    assign arr_taken_raw =
        ((im_rdata_q[6:0] == OPC_BRANCH)
         && (im_rdata_q[14:12] != 3'h2) && (im_rdata_q[14:12] != 3'h3)
         && im_rdata_q[31])
        || (im_rdata_q[6:0] == OPC_JAL);

    // no-reset: arr_word_q / arr_pc_q / arr_taken_raw_q are consumed only
    // through terms qualified by arr_valid_q (reset) — the taken verdict, the
    // PC file's arrival write and the exported prediction alike.
    always_ff @(posedge clk) begin
        arr_word_q      <= im_rdata_q;
        arr_pc_q        <= fd_pc_q;
        arr_taken_raw_q <= arr_taken_raw;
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

    logic [6:0] arr_opcode;

    assign arr_opcode = arr_word_q[6:0];

    // Which immediate the target is built from. The DIRECTION question — is
    // this word taken at all — was answered at the word's own edge (the raw
    // capture above); all that is left here is which of the two scatters to
    // add, and a taken word is a JAL or it is a legal backward branch.
    logic arr_is_jal;

    assign arr_is_jal = (arr_opcode == OPC_JAL);

    // The B- and J-format immediates (§2.1), both already byte-scaled.
    logic [31:0] arr_imm_b;
    logic [31:0] arr_imm_j;

    assign arr_imm_b = {{19{arr_word_q[31]}}, arr_word_q[31], arr_word_q[7],
                        arr_word_q[30:25], arr_word_q[11:8], 1'b0};
    assign arr_imm_j = {{11{arr_word_q[31]}}, arr_word_q[31], arr_word_q[19:12],
                        arr_word_q[20], arr_word_q[30:21], 1'b0};

    // §4.2's fixed policy, applied at the raw capture above: a BACKWARD
    // conditional branch is taken and a forward one is not — and the
    // B-immediate's sign IS the instruction's sign bit, so the direction needs
    // no adder. JAL is always taken. JALR is fall-through (its
    // register-indirect target is unknown at fetch time and it is always
    // mispredicted, resolved at execute). Every other word, `SETRPC` and
    // `JOIN` and illegal encodings included, is fall-through. BRANCH reserves
    // funct3 0x2 and 0x3 (§2.1): a reserved value decodes to INVALID, not to a
    // branch, so it predicts NOT TAKEN however its sign bit is set —
    // without that qualification a reserved encoding would redirect the PC to
    // a garbage target decode would never agree with.
    logic [31:0] arr_p4;
    logic [31:0] arr_pb;
    logic [31:0] arr_pj;
    logic [31:0] arr_tgt;

    // The verdict itself is ONE AND off two flops: the direction bit was
    // decoded at the word's own edge (the raw capture above) and this
    // qualifies it with "there was a live new word behind it".
    assign arr_taken    = arr_valid_q && arr_taken_raw_q;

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

    logic [NUM_WARPS-1:0] kill_win_oh;
    logic                 doomed_rdr;
    logic                 doomed_spec;

    // Each transient widened to the two-cycle window the header derives: the
    // cycle it stands, and the cycle after, which is the one that catches the
    // fetch the first cycle's unmasked pick may still have issued.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rdr_oh_q2   <= '0;
            deact_oh_q2 <= '0;
        end else begin
            rdr_oh_q2   <= rdr_oh_q;
            deact_oh_q2 <= deact_oh_q;
        end
    end

    assign kill_win_oh = rdr_oh_q | rdr_oh_q2 | deact_oh_q | deact_oh_q2;

    assign doomed_rdr  = |(fd_oh_q & kill_win_oh);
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
        // The whole doom, not the sequential squash alone (header). The
        // one-hot collapses the reduction: this warp's word is transient-doomed
        // exactly when this warp's own window bit stands.
        assign dead = fd_oh_q[gw] && (kill_win_oh[gw] || doomed_spec);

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

    // "Eligible, and no eligible warp precedes me" — with the right-hand side
    // already reduced, one group at a time, at the previous edge. One lookup
    // from flops (header). One-hot or all-zero, because `prio_d` is a strict
    // total order and `pblk_q` is its faithful reduction.
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_pick
        assign sel_oh[gw] = elig_q[gw] && !(|pblk_q[gw]);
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

    (* keep = 1, dont_touch = "yes" *) logic [MUX_NGRP-1:0][31:0] addr_part;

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
        logic        rdr_hit;
        logic        arr_hit;
        logic        seq_hit;
        logic        early_any;
        logic [31:0] early_val;
        logic [31:0] nxt_d;

        // `rdr_oh_q` is meaningful under `rdr_valid_q`, the same shape decode's
        // pending one-hot has under its valid.
        assign rdr_hit = rdr_valid_q && rdr_oh_q[gw];
        assign arr_hit = arr_taken && arr_oh_q[gw];

        // THE PICK ALONE, NOT `fetch_go`. `fetch_go` is `!hold && |sel_oh`,
        // and `sel_oh[gw]` already implies `|sel_oh`, so the reduction is
        // redundant HERE — and it is not free: it is a wide OR with a fan-out
        // net behind it, sitting between the pick and this warp's write. The
        // sideband keeps `fetch_go`, where the reduction is the answer being
        // asked for.
        assign seq_hit = sel_oh[gw] && !hold;

        // THE LATE TERM ENTERS LAST, AND THERE IS NO CLOCK ENABLE.
        //
        // The four arms are launch > redirect > taken arrival > sequential,
        // exactly as an else-if chain reads them, but three of the four are
        // EARLY — every term in them is a flop or one lookup off one — while
        // the fourth stands behind this cycle's pick. So the three early arms
        // are resolved into one value and one "did any of them fire" bit in
        // parallel with the pick, and the pick then chooses between that value
        // and this warp's own increment in a SINGLE lookup per bit, four
        // inputs wide.
        //
        // The register is always enabled and the retain case is carried as
        // data (`early_val` defaults to `nxt_q[gw]`), so no enable net exists
        // for the pick to fan out across: the priority chain's own default is
        // what a clock enable would otherwise have expressed.
        //
        // THE PRIORITY IS UNCHANGED, and the equivalence is exact:
        //   - some early arm fires -> `early_val` is the highest-priority one
        //     of them, and the sequential arm is suppressed by `!early_any`,
        //     which is the else-if chain reaching that arm first;
        //   - no early arm and a pick -> the increment, the chain's fourth arm;
        //   - no early arm and no pick -> `early_val` is `nxt_q[gw]`, the
        //     chain's fall-through retain.
        assign early_any = lch_oh[gw] || rdr_hit || arr_hit;
        assign early_val = lch_oh[gw] ? lch_pc
                         : rdr_hit    ? rdr_tgt_q
                         : arr_hit    ? arr_tgt
                                      : nxt_q[gw];

        assign nxt_d = (seq_hit && !early_any) ? (nxt_q[gw] + 32'd4)
                                               : early_val;

        // The sequential increment is taken off this warp's OWN flop rather
        // than off the address mux's output, so it is a per-warp adder in
        // parallel with the pick and not a rank behind it.
        always_ff @(posedge clk) begin
            if (!rst_n) nxt_q[gw] <= 32'd0;
            else        nxt_q[gw] <= nxt_d;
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
    // The scan order it induces is formed HERE, combinationally, and consumed
    // only by the pick's precomputed partials below — nothing reads a
    // registered plane, because the reduction over it is what gets registered
    // instead.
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
        if (!rst_n) rr_q <= '0;
        else        rr_q <= rr_d;
    end

    // =========================================================================
    // The pick's precomputed partials (§4.2, header)
    // =========================================================================
    //
    // `pblk_q[w][g]` is "some warp of group g is eligible next cycle AND
    // precedes w in next cycle's scan order". Both operands are known now —
    // `elig_d` is this cycle's precompute and `prio_d` is formed from the
    // pointer's next value — so the whole of the pick's reduction is done at
    // this edge and the pick itself is one lookup over the group count plus
    // this warp's own eligibility bit.
    //
    // The grouping is what keeps each partial to a single lookup: three
    // (eligible, precedes) pairs is six inputs. `prio_d[w][w]` is false, so a
    // warp's own group needs no exclusion — a warp never precedes itself.
    //
    // Reset ALL-CLEAR, pairing with `elig_q`'s: with nothing eligible, nothing
    // blocks.
    logic [NUM_WARPS-1:0][PGRPS-1:0] pblk_d;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_pblk
        for (gg = 0; gg < int'(PGRPS); gg++) begin : g_grp
            localparam int unsigned V_LO = gg * PGRP;
            localparam int unsigned V_HI = ((gg + 1) * PGRP < NUM_WARPS)
                                         ? (gg + 1) * PGRP : NUM_WARPS;
            always_comb begin
                pblk_d[gw][gg] = 1'b0;
                for (int unsigned v = V_LO; v < V_HI; v++) begin
                    pblk_d[gw][gg] = pblk_d[gw][gg]
                                   | (elig_d[v] && prio_d[gw][v]);
                end
            end
        end
    end
    endgenerate

    always_ff @(posedge clk) begin
        if (!rst_n) pblk_q <= '0;
        else        pblk_q <= pblk_d;
    end

endmodule
