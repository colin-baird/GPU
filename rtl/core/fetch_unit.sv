// fetch_unit — the §4.2 fetch stage: the per-warp PC file, the round-robin
// eligibility scan, the static branch predictor, the redirect apply, and the
// fetch→decode register's sideband. It owns the SM's program counters and is
// their SOLE writer (§4.2 "Fetch remains the sole writer of the warp PC").
//
// Sim mirror: `FetchStage` (sim/src/timing/fetch_stage.cpp) together with
// `StaticDirectionalBranchPredictor` (sim/src/timing/branch_predictor.cpp).
// This unit is CYCLE-EXACT with it — every decision below is taken on the same
// modeled cycle the sim takes it, and the one place the two implementations
// cannot be structurally identical (the instruction memory's read latency) is
// covered by the bypass documented under THE PC RECURRENCE below rather than
// by a divergence.
//
// This module holds no instruction word. `instr_mem`'s read register IS the
// fetch→decode register for the word (`instr_mem`'s header), so an address
// presented during cycle N yields its word during N+1 alongside the
// `fd_valid_q`/`fd_warp_q`/`fd_pc_q` sideband this module registers. Dropping
// `im_ren` holds both halves together, which is the whole of §4.2's decode
// backpressure at this boundary.
//
// ---------------------------------------------------------------------
// THE TWO RANKS, AND WHAT EACH CYCLE DECIDES
//
// Everything below happens in cycle N off COMMITTED state — the PC file, the
// residency bits, the round-robin pointer and its mask, the fetch register's
// sideband (including its one-hot warp copy), and decode's two registered
// exports (`busy_q`/`pend_oh_q`, `occ_q`). The only combinational inputs are
// the two backward transients §4.2 and §6.5 define: the ALU's redirect
// (`rdr_*`) and opcol's retirement pulse (`deact_*`).
//
//   THE ARRIVING-WORD RANK reads `im_rdata_q` beside `fd_pc_q` and produces
//   this warp's next PC (`pd_taken` / `pd_next_pc`). Its two consumers are the
//   PC file's word-arrival write and the address bypass.
//
//   THE PICK RANK forms per-warp eligibility and takes the first eligible warp
//   at or past the round-robin pointer, else the first eligible overall, as a
//   one-hot; the one-hot steers ONE AND-OR mux of per-warp address candidates
//   onto `im_raddr`. Everything the mux selects between is formed off flops in
//   parallel with the pick, so the pick's tail is the mux and nothing else.
//
// ---------------------------------------------------------------------
// THE DOOMED WORD
//
// `doomed = fd_valid_q && rdr_valid && rdr_warp == fd_warp_q`. A redirected
// warp's word standing in the fetch register is dead: its buffer is being
// flushed and its PC reset in this same cycle, so the word can never be
// enrolled. `decode_unit` masks its own read of the fetch register with the
// identical term (its `fd_take`), and every term here — the backpressure hold,
// the in-flight accounting, the address bypass — treats the word as absent.
//
// The fetch register's Q does NOT change mid-cycle. Masking at every consumer
// is the synthesis-faithful encoding of the sim's "the committed slot is
// treated as cleared for this cycle's decisions"; a producer that tried to
// clear the register itself would be describing a latch.
//
// ---------------------------------------------------------------------
// THE BACKPRESSURE HOLD, AND ITS GUARD
//
// `hold = fd_valid_q && !doomed && busy_q`. On a hold nothing is fetched
// (`im_ren` low, so the RAM's read register retains the word), the three
// sideband flops retain, `skip_backpressure` pulses, and the round-robin
// pointer STILL advances (§4.2: "During a decode stall, the fetch round-robin
// pointer still advances per the standard rule").
//
// The guard is load-bearing: the hold applies only when the register holds a
// LIVE word. An EMPTY or doomed fetch register is refilled even while `busy_q`
// stands, because there is no word in it to lose — the sim's
// `output_.current().has_value()` condition exactly. Getting this wrong costs
// a fetch slot on every bubble that coincides with a decode stall.
//
// ---------------------------------------------------------------------
// ELIGIBILITY IS FIVE FLOP BITS INTO ONE LOOKUP
//
// §4.2 states the gate arithmetically: warp w is ineligible when
// `buf.size() + inflight_to_w + 1 > capacity`, where `inflight_to_w` counts
// decode's pending entry and the fetch register, both targeting w. The
// instruction buffer's packed invariant (`instr_buffer`'s header: a warp's
// valid bits are contiguous from slot 0) makes `size >= k` exactly
// `occ_q[w][k-1]`, so the whole gate is ONE BIT of the occupancy vector,
// indexed by the in-flight count:
//
//     blocked[w] = occ_q[w][IB_DEPTH-1-inflight[w]]
//
// No adder, no comparator, and `full_q` — the `inflight = 0` case alone — is
// insufficient, which is why `instr_buffer` exports the whole array. The
// degenerate index (`IB_DEPTH = 2` with `inflight = 2`, which would address
// below slot 0) is FORCED BLOCKED at elaboration rather than allowed to wrap:
// `size + 2 + 1 > 2` holds for every size, so blocked is the right constant.
//
// BOTH IN-FLIGHT TERMS ARE ONE-HOT FLOPS, NOT DECODED INDICES. The fetch
// register's warp is kept as `fd_oh_q` beside its binary `fd_warp_q` (same
// enable, same reset), and decode exports its pending warp as `pend_oh_q`
// beside `busy_q`. Warp w's in-flight count is then two bit reads, and the
// whole select above is one lookup over the three occupancy bits and the two
// in-flight bits — the eligibility head is that lookup plus the conjunction
// below, two levels. Decoding a binary warp index at the head costs a third
// level in front of the pick, on the path that ends at the image's address.
//
// `in_fd` deliberately omits the doomed term. A doomed word's warp IS the
// redirected warp, which `rdr_oh` masks out of `elig` regardless, so the
// omission changes no warp's eligibility; keeping it would put the redirect
// compare in front of the occupancy lookup for nothing.
//
// The `inflight = 2` arm is kept because §4.2 defines the gate that way, but
// it decides nothing: `inflight[w] = 2` requires a live fetch register AND a
// pending decode entry, and a live fetch register with `busy_q` set IS the
// backpressure hold — which suppresses the fetch outright. The timing model
// has the same property (its hold branch returns before the scan runs), so
// the arm is unreachable in both implementations rather than in one. It is a
// candidate for collapsing to a 2:1 select if this select ever measures as a
// binding path; that is a shape change, not a correctness one, and it is not
// taken here.
//
// Two more terms sit beside it:
//
//   - THE DEACTIVATION MASK IS REQUIRED, NOT DEFENSIVE. §6.5 marks a warp
//     inactive at the dispatch of its ECALL; `deact_valid_q` stands on that
//     dispatch's own cycle while the residency bit commits at the edge. The
//     sim masks the retiring warp within the same tick for exactly this
//     reason. Without the combinational term this unit would fetch one
//     instruction the timing model does not.
//
//   - THE REDIRECTED WARP IS SKIPPED (§4.2 point 4: "Fetching for that warp
//     resumes at the new PC on the next round-robin slot"). Its buffer was
//     just flushed and its PC reset; the earliest correct-path fetch for it is
//     next cycle.
//
// ---------------------------------------------------------------------
// THE PC RECURRENCE, AND THE NEXT-PC BYPASS
//
// The timing model reads instruction memory COMBINATIONALLY: within one
// evaluate() it picks warp w, reads `imem[pc[w]]`, predicts from that word and
// updates `pc[w]`. An M10K cannot do that. The word arrives one cycle after
// the address that fetched it, so this module's PC file is written at the
// WORD'S ARRIVAL (cycle N+1) rather than at the fetch decision (cycle N) — and
// for exactly one cycle, the cycle its own word is arriving, a warp's PC
// register is stale.
//
// The bypass covers exactly that cycle, and it is applied PER WARP, AHEAD OF
// THE PICK, rather than to the pick's result:
//
//     addr_cand[w] = fd_oh_q[w] ? pd_next_pc   // w's own word is arriving
//                               : pc_q[w]
//     addr_sel     = OR over w of (sel_oh[w] & addr_cand[w])
//
// which is what makes this unit cycle-exact with the timing model rather than
// a divergence: from the cycle after the arrival onward the register itself
// carries the same value, and during the arrival cycle the bypass supplies it.
// Every candidate is a function of flops alone, so the candidates form in
// parallel with the eligibility scan and the pick, and the winner one-hot
// steers a single AND-OR mux at the tail. The alternative — pick first, encode
// the winner to a binary index, compare it with the fetch register's warp,
// then select — puts an encode, a compare and a second mux in series behind
// the pick, on the path that ends at the image's address setup.
//
// The condition is deliberately written as "the arriving word belongs to warp
// w" rather than "the same warp was selected on consecutive cycles". The two
// describe the same set, and the former is IDEMPOTENT UNDER A HOLD: a held
// cycle retains both the word and `fd_pc_q`, so recomputing gives the
// identical value, and the PC file's arrival write repeats harmlessly. The
// doomed term is omitted from the candidate for the reason given under
// ELIGIBILITY: a doomed word's warp is never the selected one.
//
// The full 32-bit adds target a flop (the PC file and `fd_pc_q`); only the low
// $clog2(IMEM_WORDS)+2 bits reach the RAM's address, so the fast slice of each
// adder is narrow.
//
// ---------------------------------------------------------------------
// THE PC FILE'S THREE WRITERS, IN PRIORITY ORDER
//
//   1. LAUNCH (§6.2 step 4). `lch_valid && lch_warps[w]` sets warp w's PC to
//      `lch_pc` (the host's `START_PC`) and its residency bit.
//   2. REDIRECT (§4.2 point 3). `rdr_valid && rdr_warp == w` sets the resolved
//      actual next PC. It beats the word arrival by construction: the word
//      being retired by that same redirect must not write the PC it predicted.
//   3. WORD ARRIVAL. `fd_valid_q && fd_warp_q == w` writes `pd_next_pc`.
//      Tied to the ARRIVAL, not to the fetch decision, and gated on NEITHER
//      the hold NOR `fetch_go` — the timing model updates the PC at the fetch
//      that consumed the word, and the one cycle of skew between the two
//      descriptions is precisely what the bypass covers.
//
// ---------------------------------------------------------------------
// RESIDENCY IS DELIBERATELY DUPLICATED
//
// `warp_scheduler` keeps its own `active_q`, reset ALL-ACTIVE (nothing can
// issue before a launch anyway, because nothing has been fetched). This module
// keeps a SECOND copy, reset ALL-INACTIVE per §6.6 ("all warps are marked
// inactive"), so nothing is fetched until a launch pulse arrives. Both copies
// take the same §6.2 launch pulse and the same registered `deact_*` pulse, so
// they agree from the launch onward; the duplication exists so that owning the
// PC file does not require re-plumbing the scheduler, and it collapses when the
// control plane lands and residency moves there.
//
// THE TWO COPIES APPLY THE LAUNCH DIFFERENTLY, and the difference is only
// invisible because §6.2's launch is a whole-kernel operation from machine
// idle. Here a launch SETS the named warps and leaves the rest alone; the
// scheduler REPLACES its whole plane with `lch_warps`, which is what keeps an
// unlaunched warp out of §4.9's barrier-release target. A second pulse naming a
// subset while a kernel is running would therefore drop the un-named warps from
// the scheduler and not from here — not a sequence the host interface can
// produce, and the disagreement collapses with the duplication.
//
// ---------------------------------------------------------------------
// NOT FROZEN BY THE WRITEBACK STALL — AND THE ABSENCE IS DELIBERATE
//
// §4.2: "The frontend, which is not frozen by the writeback stall, applies the
// flush on the first (non-repeat) cycle." The timing model runs
// `fetch_->evaluate()` and `commit()` unconditionally. There is therefore NO
// `wb_stall_q` input on this module, and adding one would be a divergence: a
// frozen front end would drop the redirect apply of a branch resolving into a
// stalled cycle. The §4.7 stall reaches this unit only indirectly, as decode
// backpressure once the buffers back up.
//
// ---------------------------------------------------------------------
// SPECULATION NEVER FAULTS
//
// A wrong-path or past-the-end PC is ordinary speculation (§4.2, and the same
// rule decode carries at §4.8.4): this module has no fault port and no range
// check. `instr_mem` takes the low word-index bits, so a past-the-end PC
// aliases within the image; an illegal word reaching the committed path
// panics at ISSUE as cause 0x2 (§4.8), never here.
module fetch_unit #(
    parameter int unsigned NUM_WARPS  = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W     = issue_pkg::WARP_W,
    // §4.2's parameterizable per-warp buffer depth (default 3). MUST equal the
    // depth of the `instr_buffer` whose `occ_q` arrives here — the eligibility
    // bit select is indexed from it.
    parameter int unsigned IB_DEPTH   = 3,
    // §4.1's instruction-image size in RV32 words (default 2048 = 8 KB).
    parameter int unsigned IMEM_WORDS = 2048
) (
    input  logic clk,
    input  logic rst_n,

    // ---- kernel launch in (REGISTERED forward, §6.2 step 4) ---------------
    // The only piece of the host interface this module implements, and it is
    // here because this module owns the PC file. A pulse sets every named
    // warp's PC to `lch_pc` (the host's `START_PC`) and its residency bit. A
    // warp launched on cycle N is first eligible on N+1: the PC lands at the
    // same edge the residency bit does, so a same-cycle pick would fetch from
    // a stale PC. Argument-register preload (§6.3), `STATUS.DONE` (§6.5) and
    // `CTRL.RESET` (§6.6) belong to the control plane.
    input  logic                               lch_valid,
    input  logic [31:0]                        lch_pc,
    input  logic [NUM_WARPS-1:0]               lch_warps,

    // ---- ECALL retirement in (REGISTERED forward, §6.5) -------------------
    // `opcol`'s pulse, standing on the cycle the retiring ECALL dispatches.
    // It clears the residency bit at this cycle's edge AND masks the warp out
    // of this cycle's scan (see ELIGIBILITY in the header) — the same rank the
    // timing model's deactivation wire has.
    input  logic                               deact_valid_q,
    input  logic [WARP_W-1:0]                  deact_warp_q,

    // ---- branch redirect in (COMBINATIONAL backward, §4.2) ----------------
    // The ALU's EX3 transient, applied in the cycle it is asserted: the warp's
    // PC is set, its word in the fetch register is doomed, and the warp is
    // skipped by this cycle's scan. No registered slot anywhere on this path.
    input  logic                               rdr_valid,
    input  logic [WARP_W-1:0]                  rdr_warp,
    input  logic [31:0]                        rdr_target,

    // ---- branch-shadow clear out (COMBINATIONAL backward, §4.3) -----------
    // §4.2 point 3 ends with "and the `branch_in_flight` bit is cleared" as
    // part of the fetch stage's redirect apply, so the shadow clear is this
    // module's output: fetch is the architectural applier of the redirect.
    // One-hot of `rdr_warp`, qualified by `rdr_valid`.
    output logic [NUM_WARPS-1:0]               rdz_clear,

    // ---- decode-side committed state in (REGISTERED backward, §4.2) -------
    // Everything the eligibility scan reads that lives on the decode side.
    // `busy_q` is decode's pending-slot valid: it is BOTH the backpressure
    // stall and the qualifier on `pend_oh_q`, the pending entry's warp as a
    // one-hot (meaningful only while `busy_q` stands, exactly like decode's
    // own binary copy). CONTRACT: one bit or none — the real producer sets
    // exactly one under `busy_q`; all-zero counts no warp in the slot; more
    // than one bit is off-contract and would block several warps at once.
    // `occ_q` is the buffer's committed per-warp valid
    // array, slot 0 = head, packed from the head down — the invariant the bit
    // select depends on.
    input  logic                               busy_q,
    input  logic [NUM_WARPS-1:0]               pend_oh_q,
    input  logic [NUM_WARPS-1:0][IB_DEPTH-1:0] occ_q,

    // ---- fetch->decode register out (REGISTERED forward, §4.2) ------------
    // The sideband only. The instruction WORD is not here: it is `instr_mem`'s
    // read register, updated by the same `im_ren` that gates these flops, and
    // it stands beside them on the same cycle.
    output logic                               fd_valid_q,
    output logic [WARP_W-1:0]                  fd_warp_q,
    output logic [31:0]                        fd_pc_q,

    // ---- instruction memory port ------------------------------------------
    // `im_ren` accepts a read at this cycle's edge and is the ONLY thing that
    // moves `im_rdata_q`, so dropping it is the backpressure hold. `im_raddr`
    // is the selected warp's PC as a word index — RV32 instructions are 4-byte
    // aligned (§4.1), so the slice starts at bit 2.
    output logic                               im_ren,
    output logic [$clog2(IMEM_WORDS)-1:0]      im_raddr,
    input  logic [31:0]                        im_rdata_q,

    // ---- observability out -------------------------------------------------
    // `active_q` is this module's residency copy and `all_inactive` the §6.5
    // termination condition the control plane will publish as `STATUS.DONE`
    // (committed state: it is true the cycle AFTER the last warp's retirement
    // commits). The two skip pulses are §4.2's `fetch_skip_backpressure` and
    // `fetch_skip_all_full` events, mutually exclusive by construction.
    // `pd_taken` / `pd_next_pc` are the arriving-word rank's prediction,
    // exported so the duplicated predecode can be checked against decode's own
    // `predicted_taken`; they are QUALIFIED BY `fd_valid_q` — with no word
    // standing they read off a retained `im_rdata_q` and an unqualified
    // `fd_pc_q` and mean nothing.
    output logic [NUM_WARPS-1:0]               active_q,
    output logic                               all_inactive,
    output logic                               skip_backpressure,
    output logic                               skip_all_full,
    output logic                               pd_taken,
    output logic [31:0]                        pd_next_pc
);

    // ---- elaboration guards -----------------------------------------------
    // Static-assert idiom (as in `instr_mem`, `prio_lowest_oh`): an instance
    // of a module that does not exist, so a violated guard fails elaboration
    // under the assertion's NAME and costs nothing when it holds.
    //
    // The buffer depth floor is §4.2's own (the head face is two deep for
    // every warp irrespective of the depth parameter), and it is what makes
    // the `inflight = 1` bit index non-negative. The `inflight = 2` index is
    // handled below without a guard, by forcing the answer.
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

    localparam logic [NUM_WARPS-1:0] WARP_BIT = {{(NUM_WARPS-1){1'b0}}, 1'b1};
    localparam logic [WARP_W:0]      RR_ONE   = 1;
    localparam logic [WARP_W:0]      NW_X     = (WARP_W+1)'(NUM_WARPS);
    localparam logic [WARP_W-1:0]    NW_S     = WARP_W'(NUM_WARPS);

    genvar gw;
    genvar gg;

    // =========================================================================
    // Committed state
    // =========================================================================

    logic [NUM_WARPS-1:0][31:0] pc_q;
    logic [WARP_W-1:0]          rr_q;
    // Warp w is at or past the pointer: `rr_mask_q[w] = (w >= rr_q)`, kept as
    // a flop beside the pointer because the pointer's next value is known a
    // cycle ahead (it advances unconditionally). The scan's rotation is this
    // mask, and it costs the pick nothing.
    logic [NUM_WARPS-1:0]       rr_mask_q;
    // The fetch register's warp as a one-hot, beside the binary `fd_warp_q`:
    // all-zero exactly when `fd_valid_q` is clear (same enable, same reset).
    logic [NUM_WARPS-1:0]       fd_oh_q;

    // =========================================================================
    // The redirect transient: the doomed word and the shadow clear
    // =========================================================================

    logic doomed;
    logic fd_live;

    assign doomed  = fd_valid_q && rdr_valid && (rdr_warp == fd_warp_q);
    assign fd_live = fd_valid_q && !doomed;

    assign rdz_clear = rdr_valid ? (WARP_BIT << rdr_warp) : {NUM_WARPS{1'b0}};

    // =========================================================================
    // The backpressure hold (§4.2)
    // =========================================================================

    logic hold;
    assign hold = fd_live && busy_q;

    // =========================================================================
    // The arriving-word rank: predecode and static prediction (§4.2)
    // =========================================================================
    //
    // This is a DELIBERATE DUPLICATE of the two lines `decode_unit` spends on
    // the same question: both ranks see the same word in the same cycle, and
    // decode's copy rides on `ib_entry_t.predicted_taken` to the ALU's resolve
    // while this copy steers the PC file. Reconstructing the target from the
    // word here costs one opcode compare, one funct3 test and one immediate
    // mux — far less than carrying a 32-bit predicted target beside the entry.
    // The map below is bit-identical to `decode_unit`'s `dec_predicted_taken`
    // and to `StaticDirectionalBranchPredictor::predict()`, LEGALITY
    // QUALIFICATION INCLUDED, and the exported `pd_taken` is what lets a
    // testbench prove it on every word the machine ever fetches.

    localparam logic [6:0] OPC_JAL    = 7'b1101111;
    localparam logic [6:0] OPC_BRANCH = 7'b1100011;

    logic [6:0] pd_opcode;
    logic [2:0] pd_f3;

    assign pd_opcode = im_rdata_q[6:0];
    assign pd_f3     = im_rdata_q[14:12];

    // BRANCH reserves funct3 0x2 and 0x3 (§2.1): a reserved value decodes to
    // INVALID, not to a branch, so it must predict NOT TAKEN. Without this
    // qualification a reserved encoding with bit 31 set would redirect the PC
    // to a garbage target that decode would never agree with.
    logic pd_f3_br_ok;
    logic pd_is_branch;
    logic pd_is_jal;

    assign pd_f3_br_ok  = (pd_f3 != 3'h2) && (pd_f3 != 3'h3);
    assign pd_is_branch = (pd_opcode == OPC_BRANCH) && pd_f3_br_ok;
    assign pd_is_jal    = (pd_opcode == OPC_JAL);

    // The B- and J-format immediates (§2.1), both already byte-scaled.
    logic [31:0] pd_imm_b;
    logic [31:0] pd_imm_j;

    assign pd_imm_b = {{19{im_rdata_q[31]}}, im_rdata_q[31], im_rdata_q[7],
                       im_rdata_q[30:25], im_rdata_q[11:8], 1'b0};
    assign pd_imm_j = {{11{im_rdata_q[31]}}, im_rdata_q[31], im_rdata_q[19:12],
                       im_rdata_q[20], im_rdata_q[30:21], 1'b0};

    // §4.2's fixed policy: a BACKWARD conditional branch is taken and a
    // forward one is not — and the B-immediate's sign IS the instruction's
    // sign bit, so the direction needs no adder. JAL is always taken. JALR is
    // fall-through (its register-indirect target is unknown at fetch time and
    // it is always mispredicted, resolved at execute). Every other word,
    // `SETRPC` and `JOIN` and illegal encodings included, is fall-through.
    logic        pd_br_taken;
    logic [31:0] pc_p4;
    logic [31:0] pc_pb;
    logic [31:0] pc_pj;

    assign pd_br_taken = pd_is_branch && im_rdata_q[31];
    assign pd_taken    = pd_br_taken || pd_is_jal;

    // Three adders side by side and ONE select behind them, rather than an
    // immediate select ahead of one adder: the select terms are opcode
    // decodes, and this keeps them off the carry chains' inputs. The next PC
    // is an address candidate (header), so it must be ready when the pick is.
    assign pc_p4 = fd_pc_q + 32'd4;
    assign pc_pb = fd_pc_q + pd_imm_b;
    assign pc_pj = fd_pc_q + pd_imm_j;

    assign pd_next_pc = pd_is_jal   ? pc_pj :
                        pd_br_taken ? pc_pb : pc_p4;

    // =========================================================================
    // The pick rank: eligibility (§4.2)
    // =========================================================================

    // The bit index the §2.3 gate reduces to, per in-flight count. The
    // `inflight = 2` index is below slot 0 when IB_DEPTH is 2, so that case is
    // FORCED blocked at elaboration and the index is parked at a legal value
    // it never decides anything at (the header: `size + 2 + 1 > 2` holds for
    // every size, so blocked is the correct constant, not a safe default).
    localparam int unsigned OCC_IDX0 = IB_DEPTH - 1;
    localparam int unsigned OCC_IDX1 = IB_DEPTH - 2;
    localparam int unsigned OCC_IDX2 = (IB_DEPTH >= 3) ? (IB_DEPTH - 3) : 0;
    localparam logic        OCC_FRC2 = (IB_DEPTH >= 3) ? 1'b0 : 1'b1;

    logic [NUM_WARPS-1:0] act_eff;     // residency, with the retirement masked
    logic [NUM_WARPS-1:0] in_pend;     // decode's pending entry targets w
    logic [NUM_WARPS-1:0] in_fd;       // the live fetch register targets w
    logic [NUM_WARPS-1:0] blocked;     // the buffer has no room for one more
    logic [NUM_WARPS-1:0] rdr_oh;      // the redirected warp, one-hot
    logic [NUM_WARPS-1:0] elig;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_elig
        localparam logic [WARP_W-1:0] W_IDX = WARP_W'(gw);

        assign rdr_oh[gw]  = rdr_valid && (rdr_warp == W_IDX);
        assign act_eff[gw] = active_q[gw]
                          && !(deact_valid_q && (deact_warp_q == W_IDX));
        assign in_pend[gw] = busy_q && pend_oh_q[gw];
        assign in_fd[gw]   = fd_oh_q[gw];        // no doomed term: header

        // One bit of the occupancy vector, steered by the in-flight count.
        assign blocked[gw] =
            (in_pend[gw] && in_fd[gw]) ? (OCC_FRC2 || occ_q[gw][OCC_IDX2]) :
            (in_pend[gw] || in_fd[gw]) ? occ_q[gw][OCC_IDX1]
                                       : occ_q[gw][OCC_IDX0];

        assign elig[gw] = act_eff[gw] && !blocked[gw] && !rdr_oh[gw];
    end
    endgenerate

    // =========================================================================
    // The pick rank: the round-robin scan (§4.2)
    // =========================================================================
    //
    // THE SCAN IS TWO FIRST-SET-BIT ENCODES AND A SELECT, IN WARP ORDER. Scan
    // position i inspects warp (rr_q + i) mod NUM_WARPS, i.e. the first
    // eligible warp at or past the pointer wins, else the first eligible warp
    // from zero. The registered mask `rr_mask_q` IS "at or past the pointer",
    // so the two encodes run side by side over `elig & rr_mask_q` and over
    // `elig`, and the winner is the first unless it is empty. Neither the
    // eligibility vector nor the winner is ever rotated: the whole network is
    // two encodes deep plus one AND-OR, and the winner one-hot is already in
    // warp order for the address mux below. (A barrel rotate before the encode
    // and its inverse after it — log2(NUM_WARPS) mux ranks each way — is the
    // same function at more than twice the depth; that shape measured ~3.6 ns
    // of the fetch address path on this device before it was replaced.)
    //
    // The common encoder's zero-in/zero-out clause is paired with its own
    // reduction, as its contract requires: `any_hi` selects between the two
    // encodes, and `fetch_any` qualifies the fetch.

    logic [NUM_WARPS-1:0] elig_hi;    // eligible at or past the pointer
    logic [NUM_WARPS-1:0] pick_hi;
    logic [NUM_WARPS-1:0] pick_lo;
    logic                 any_hi;
    logic                 fetch_any;
    logic [NUM_WARPS-1:0] sel_oh;

    assign elig_hi   = elig & rr_mask_q;
    assign any_hi    = |elig_hi;
    assign fetch_any = |elig;

    prio_lowest_oh #(
        .WIDTH  (NUM_WARPS)
    ) u_pick_hi (
        .in_vec (elig_hi),
        .out_oh (pick_hi)
    );

    prio_lowest_oh #(
        .WIDTH  (NUM_WARPS)
    ) u_pick_lo (
        .in_vec (elig),
        .out_oh (pick_lo)
    );

    // One-hot or all-zero: `pick_hi` is all-zero exactly when `any_hi` is
    // clear, so the OR never merges two winners.
    assign sel_oh = pick_hi | ({NUM_WARPS{!any_hi}} & pick_lo);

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

    logic fetch_go;
    assign fetch_go = !hold && fetch_any;

    assign skip_backpressure = hold;
    assign skip_all_full     = !hold && !fetch_any;

    // =========================================================================
    // The address, and the next-PC bypass (header)
    // =========================================================================

    // Per-warp address candidates, each a function of flops alone (header):
    // the warp whose word is arriving takes the arriving word's next PC, every
    // other warp its committed PC. Formed in parallel with the pick.
    //
    // THE MUX'S SHAPE IS PINNED. The candidates and the group partials below
    // are kept nodes, so behind `sel_oh` the mux is exactly two lookup
    // levels: three (select, candidate) pairs per first-level lookup — six
    // inputs — and one OR of the partials behind them. Left to synthesis, the
    // candidate select is folded into the AND-OR and the eight-way OR comes
    // out as a chain: P46 round 3 measured FOUR levels and 3.98 ns on this
    // mux, with two the floor for eight warps in six-input lookups. The keeps
    // cost nothing the two-level shape does not already need.
    (* keep = 1 *) logic [NUM_WARPS-1:0][31:0] addr_cand;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_addr_cand
        assign addr_cand[gw] = fd_oh_q[gw] ? pd_next_pc : pc_q[gw];
    end
    endgenerate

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
                addr_part[gg] = addr_part[gg] | ({32{sel_oh[w]}} & addr_cand[w]);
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

    assign im_ren   = fetch_go;
    assign im_raddr = addr_sel[AW+1:2];

    assign all_inactive = ~|active_q;

    // =========================================================================
    // The fetch->decode register's sideband (§4.2)
    // =========================================================================

    // `fd_oh_q` travels with `fd_valid_q`: under `!hold`, `fetch_go` is
    // `fetch_any`, and `sel_oh` is all-zero exactly when `fetch_any` is clear,
    // so the one-hot is non-zero precisely while the valid is set.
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
    // is set — the doomed compare, the in-flight accounting, the bypass, the
    // PC file's arrival write and `pd_next_pc`'s base are all qualified by it.
    // The capture enable is `fetch_go`, which is low on a hold, so a held word
    // keeps its sideband exactly as `im_ren` keeps the word itself.
    always_ff @(posedge clk) begin
        if (fetch_go) begin
            fd_warp_q <= sel_warp;
            fd_pc_q   <= addr_sel;
        end
    end

    // =========================================================================
    // The PC file (§4.2, §6.2) and warp residency (§6.2, §6.5, §6.6)
    // =========================================================================

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_warp_state
        localparam logic [WARP_W-1:0] W_IDX = WARP_W'(gw);

        logic lch_hit;
        logic arr_hit;
        logic deact_hit;

        assign lch_hit   = lch_valid && lch_warps[gw];
        assign arr_hit   = fd_oh_q[gw];
        assign deact_hit = deact_valid_q && (deact_warp_q == W_IDX);

        // Priority launch > redirect > word arrival (header). The arrival is
        // NOT qualified by the doomed term: a doomed word's warp is by
        // definition the redirected one, so the redirect arm already wins.
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                pc_q[gw] <= 32'd0;
            end else if (lch_hit) begin
                pc_q[gw] <= lch_pc;
            end else if (rdr_oh[gw]) begin
                pc_q[gw] <= rdr_target;
            end else if (arr_hit) begin
                pc_q[gw] <= pd_next_pc;
            end
        end

        // Reset ALL-INACTIVE (§6.6): a launch pulse is required before
        // anything is fetched. A launch and a retirement naming the same warp
        // on one cycle is not a sequence the host interface can produce, and
        // the launch wins if it ever were — a warp being started must run.
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                active_q[gw] <= 1'b0;
            end else if (lch_hit) begin
                active_q[gw] <= 1'b1;
            end else if (deact_hit) begin
                active_q[gw] <= 1'b0;
            end
        end
    end
    endgenerate

    // =========================================================================
    // The round-robin pointer (§4.2)
    // =========================================================================
    //
    // Unconditionally +1 every cycle — successful fetch, skip and backpressure
    // hold alike — which is what makes the scan's starting point rotate
    // uniformly even when warps are skipped. Wrap-safe increment rather than a
    // mask, so a non-power-of-two NUM_WARPS counts correctly.
    //
    // The "at or past the pointer" mask is committed beside the pointer from
    // the same next value, so the pick reads it as a flop. Reset pairs with
    // the pointer's: pointer 0 is "every warp at or past it".
    logic [WARP_W:0]      rr_sum;
    logic [WARP_W-1:0]    rr_wrap;
    logic [WARP_W-1:0]    rr_d;
    logic [NUM_WARPS-1:0] rr_mask_d;

    assign rr_sum  = {1'b0, rr_q} + RR_ONE;
    assign rr_wrap = rr_sum[WARP_W-1:0] - NW_S;
    assign rr_d    = (rr_sum >= NW_X) ? rr_wrap : rr_sum[WARP_W-1:0];

    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            rr_mask_d[w] = (WARP_W'(w) >= rr_d);
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rr_q      <= '0;
            rr_mask_q <= {NUM_WARPS{1'b1}};
        end else begin
            rr_q      <= rr_d;
            rr_mask_q <= rr_mask_d;
        end
    end

endmodule
