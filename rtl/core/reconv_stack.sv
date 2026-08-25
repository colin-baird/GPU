// reconv_stack — the per-warp ACTIVE MASK, ARMED RPC and PARKED-GROUP STACK of
// spec §2.6 (warp divergence, armed-rpc reconvergence). This unit owns all
// three as architectural state, exactly as the register file owns the GPRs.
//
// Sim mirror: NOT a timing-model stage. §2.6 places the mask, the armed rpc and
// the stack in the FUNCTIONAL model (`FunctionalModel::active_mask_`,
// `armed_rpc_`, `div_stack_`, sim/src/functional/functional_model.cpp:945-998),
// and states outright that the timing model keeps no mask/stack registers of
// its own — it consumes the `DivergenceOutcome` the functional model stamped.
// So this is the one unit in the tree whose golden model is the functional
// model, and its L3 lockstep binds there rather than to a stage object. The
// drain loop below is that source transcribed, not an interpretation of it.
//
// Five faces, each with its timing_discipline.md classification:
//
//   ISSUE-STAGE ARM FACE IN (REGISTERED forward, §2.6/§4.3). `ar_*` is the
//   scheduler's ACT rank: one pulse per issued instruction, in per-warp program
//   order. `SETRPC` arms; ANY OTHER instruction clears. It has to be the ISSUE
//   stage and not the dispatch face, because the issue-consumed ops (`BARRIER`,
//   `TMEMBASE`) clear the arm too and never reach dispatch.
//
//   DISPATCH SNOOP IN (REGISTERED forward, §4.4/§4.5). `dp_valid_q` /
//   `dp_bundle_q` — the same face `alu_unit` consumes, shadowed here through
//   three ranks with the ALU's own advance rule, so this unit knows which
//   cycle is a `JOIN`'s EX3 resolve. That is `alu_unit`'s stated input
//   contract for `jn_*`: "stands during every JOIN's RESOLVE cycle (EX3 — the
//   third cycle after the dispatch face presented it), held through a frozen
//   re-presentation".
//
//   THE FREEZE IN (REGISTERED backward, §4.7). `wb_stall_q` is the arbiter's
//   REGISTERED stall — the equation is evaluated over one cycle's faces and
//   the whole freeze domain holds on the following cycle, this unit together
//   with `alu_unit` and the warp scheduler. `was_frozen_q` is one rank behind
//   it ("the previous edge was frozen") and is the dedup key this unit shares
//   with `alu_unit`'s `side_fire`: a JOIN or branch answer is consumed on the
//   first cycle its op is presented, and suppressed on every frozen
//   re-presentation of that same op.
//
//   ALU RESOLVE FACES (COMBINATIONAL, the EX3 cycle). `dv_push_*` in (the
//   divergent branch's parked group) and `jn_*` out (the JOIN answer). Both
//   land in the same cycle the ALU resolves, and they are MUTUALLY EXCLUSIVE by
//   construction — the ALU resolves one op per cycle and a branch is not a
//   JOIN — which is what lets every per-warp step below be a single choice
//   rather than an arbitration.
//
//   MASK OUT (REGISTERED forward, §4.3). `mask_q` is read by the scheduler for
//   the issued bundle's `active_mask` and §8's fully-inactive-global-load
//   suppression.
//
// ---------------------------------------------------------------------
// THE DRAIN LOOP, AND THE ONE READING THAT SHAPES THE WHOLE UNIT
//
// §2.6's `JOIN` at address A:
//
//   while stack non-empty and top.rpc == A:
//       if top.other_mask != 0:                       // a LIVE parked group
//           mask <- top.other_mask ; next_pc <- top.other_pc
//           top.other_mask <- 0                       // spent; entry STAYS
//           SWITCH, stop
//       mask <- top.restore_mask ; pop ; MERGE, continue
//
// A single JOIN execution can therefore pop several SPENT entries and THEN
// switch into a live one. The functional model reports that as `JOIN_SWITCH`
// and leaves `join_entries_drained` at zero, so the timing model charges it one
// cycle however many entries popped first. It is not a corner: it is every
// iteration of §2.6's worked example 3 (the ragged loop), where the drain pops
// one spent entry and switches into the next live one.
//
// That is why the flop cache below is TWO deep and not one. The entry a
// merge-then-switch needs is the one BELOW the spent run, and at run == 1 —
// the ordinary ragged-loop iteration — it is exactly `nxt_q`. One-deep would
// put it in RAM and make the common case unanswerable inside the ALU's window.
//
// ---------------------------------------------------------------------
// WHY THE STACK IS A PER-WARP MLAB
//
// 8 warps x 32 entries x 134 bits is 34 Kbit. As flops that is 34 K registers
// against a design already at ~48 K ALM on a device where ALM binds, so it has
// to be memory. The choice of WHICH memory is the load-bearing one:
//
//   - ONE SHARED M10K would be ~4 blocks and one read port for eight warps.
//     Every warp's refill, every spent-mark write and every walk step would
//     contend for it, and the resolution needs a port arbiter, per-warp
//     staleness bits, a posted-write buffer with read bypass, and a pending
//     record per warp for the resolves that lose. All of that is fabric spent
//     to serialize warps that have nothing to do with each other.
//
//   - A PER-WARP MLAB removes the contention rather than resolving it. Eight
//     independent arrays, each with its own write and read port: warp A's
//     multi-entry walk and warp B's resolve proceed in the same cycle and
//     never meet. There is no arbiter, no staleness bit and no pending record
//     anywhere in this unit, and that absence IS the design.
//
// The MLAB's ASYNCHRONOUS read (prim_ram_mlab artifact 4 — the read address is
// unregistered, the only Cyclone V memory that offers it) is what makes the
// refill free: a pop reads the new `nxt` combinationally in the same cycle it
// pops, so the two-deep cache is coherent at every cycle boundary with no
// refill latency to hide. A registered-read M10K would need a bypass network
// around a one-cycle refill just to sustain one pop per cycle.
//
// Cost, by prim_ram_mlab's rule ceil(WIDTH/20) x ceil(DEPTH/32):
// ceil(134/20) = 7 MLABs per warp, 56 total, 0 M10K, 0 DSP. Wide-and-shallow
// storage defaulting to MLAB is the tree's standing rule.
//
// ARTIFACT-4 COMPLIANCE (the wrapper's one consumer obligation): raddr is never
// equal to waddr while wen is high. The reads this unit issues are refills at
// `sp-3`; the writes are a push at `sp`, and a spent-mark at `sp-1` (switch
// into the top) or `sp-2` (switch into `nxt` after a pop). No step both reads
// and writes, and where a step does both the two addresses differ by at least
// one — except below sp == 3, where the parked refill address would land on a
// live write target and is deflected by one instead (see `mem_raddr`). The
// deflected read is never consumed.
//
// ---------------------------------------------------------------------
// `run_below` — HOW THE DRAIN COUNT IS KNOWN WITHOUT A WALK
//
// `alu_unit` arms its drain countdown from `jn_drain_n` at EX3, one shot, no
// handshake (alu_unit.sv `arm`/`drain_q`). The count is the length of the
// maximal run of SPENT entries at the top sharing the top's `rpc` — up to 31
// entries, which no cycle can scan out of memory.
//
// So it is never scanned. Each entry carries, written once at push time, the
// run length that stood BELOW it:
//
//     run_below(E) = (run_q != 0 && top_q.rpc == E.rpc) ? run_q : 0
//
// and the live count is maintained by the three transitions that can change it:
// a push makes the top live (run <- 0); a switch spends the top
// (run <- 1 + top.run_below); a pop exposes a new top whose run is
// `1 + run_below` if it is spent and 0 if it is live.
//
// The field is SOUND rather than approximate because it is STABLE once written:
// an entry can only become spent while it is the top, which requires everything
// above it to have been popped first. So no entry can change state underneath a
// live entry that recorded the run below it, and the value written at push time
// is still exact whenever it is read.
//
// Note the run is defined against the TOP's own rpc, not against the resolving
// JOIN's address — and that is what makes it maintainable at all, because it
// makes the count a property of the stack rather than of the query. It loses
// nothing: the drain does nothing unless `top.rpc == A`, so where the count is
// read the two are the same value.
//
// ---------------------------------------------------------------------
// THE REDIRECT-CHANNEL GRANT — WHY A FINAL POP CAN WAIT
//
// §4.2 carries ONE redirect per cycle end to end: one warp's PC write, one
// buffer flush, one pending-entry drop. The walk gives this unit a redirect
// producer of its own (ledger D1's final-pop switch), and two collisions
// follow that the resolve faces' one-op-per-cycle exclusivity does NOT cover,
// because a walk is decoupled from the ALU pipe:
//
//   - THE ALU'S OWN REDIRECT. While warp A walks, every other warp keeps
//     flowing through the ALU, and one of them can resolve a mispredict or a
//     JOIN_SWITCH on exactly A's final-pop cycle.
//   - ANOTHER WALK. Walks are per-warp and concurrent (a second deep JOIN
//     resolves into the ALU's drain-busy fallback and this unit arms its own
//     walk regardless — the D3 scenario), so two switch-ending final pops can
//     land on one cycle, and an unarbitrated output would silently drop one —
//     a lost flush, not a lost cycle.
//
// The resolution is a GRANT on the shared channel, with a fixed priority: the
// ALU first — its redirect is a resolve-cycle transient with no deferral
// mechanism — then the lowest-indexed wanting walk. A switch-ending final pop
// that loses the grant simply DOES NOT HAPPEN that cycle: the walk holds
// (`wk_defer`), retries next cycle off unchanged state, and `rc_hold` spans
// the deferral so the warp's shadow cannot clear while its redirect is still
// owed. Merge-ending final pops assert no redirect and never wait.
//
// Deferral is BOUNDED, not merely fair: each walking warp claims the channel
// at most once (its walk then ends), and a warp whose redirect claims a cycle
// is then absent from EX3 for its whole refill-and-resolve window — several
// cycles — so the ALU's claim rate is bounded below one per cycle and a free
// cycle arrives within a warp-count-bounded window.
//
// The deferred cycles fold into ledger D1 (they exist only on D1's already-
// divergent path), and the composition contract falls out of the mask: this
// unit's `rdr_valid` and `alu_unit`'s are never high together, so the two
// faces merge downstream as a plain OR.
//
// ---------------------------------------------------------------------
// THE ARM IS ISSUE-ORDERED AND THE BRANCH IS EXCLUDED FROM THE CLEAR
//
// §2.6: `SETRPC` sets the arm, the next instruction consumes it (a divergent
// branch) or clears it (anything else). A conditional branch consumes it at
// EX3, three cycles after it issues, so it must NOT clear at issue — it is
// excluded there and its own resolve clears the arm instead, whether or not it
// pushed (`FunctionalModel` clears on every non-SETRPC, "including a branch
// that just consumed the arm").
//
// That split is EXACT rather than a near-enough approximation, and the branch
// shadow is why: a shadow-setting op keeps its warp ineligible from issue to
// resolve, so no younger instruction of that warp can reach the arm in the
// window where the branch still owns it. The resolve-side clear reads the same
// shadow pipe the JOIN answer reads, so the two cannot disagree about which
// cycle a warp's branch resolved on.
//
// ---------------------------------------------------------------------
// PANICS (§2.6, §4.8.1)
//
// `dv_push` arrives knowing nothing about the arm or the depth — the ALU has
// neither — so both §2.6 fatal causes are detected here, and the push is
// suppressed when either fires:
//
//   cause 0x6  a divergent branch with no armed SETRPC (an uninstrumented
//              branch: the pass failed to reach it, or hand-asm forgot)
//   cause 0x5  a divergent branch past `DEPTH`
//
// At the default depth 32 the second is vacuously unreachable — §2.6's parked
// lane-disjointness argument bounds live entries at 31 — but it is a
// configured parameter and a smaller depth can genuinely overflow on a ragged
// loop, so it is checked rather than assumed.
//
// ---------------------------------------------------------------------
// REGISTERED DIVERGENCES vs THE TIMING MODEL (the standing small-divergence
// policy; realigned once at this unit's convergence)
//
//   D1  A SPENT RUN OF >= 2 THAT TERMINATES IN A SWITCH costs `run` cycles
//       here — plus any redirect-channel grant deferrals (header) — and ONE
//       cycle in the timing model. The functional model reports
//       merge-then-switch as JOIN_SWITCH with `join_entries_drained` left at 0
//       (functional_model.cpp:969-970), so the sim charges one cycle whatever
//       the run length. This unit cannot: everything below `nxt_q` is in the
//       MLAB and pops one per cycle. The ALU is told JN_MERGE with
//       `jn_drain_n = run`, holds the shadow run-1 cycles, and this unit
//       asserts the redirect itself on the final pop when the walk ends at a
//       live entry.
//
//       run == 1 — the ordinary ragged-loop iteration — is NOT affected: it
//       resolves in one cycle off `nxt_q` and matches the sim exactly. Reaching
//       run >= 2 needs a switched-into group to re-diverge at its own rpc.
//
//       The divergence is in the conservative direction and the SIM is the
//       optimistic side: §2.6 itself says the RAM-backed stack costs one cycle
//       per pop and then declines to charge it on the switch path. Realignment
//       should move the sim, not this unit.
//
//   D2  THE MASK UPDATE IS REGISTERED. The new active mask lands at the end of
//       the resolve cycle and the scheduler sees it from the next, where the
//       functional model updates it atomically at execute. This is not new
//       ground — `dv_push` already worked this way and `mask_q` is declared
//       REGISTERED forward into the scheduler — and it is sound because the
//       warp is in its branch shadow across the whole window.
//
//   D3  `rc_hold` HAS NO SIM COUNTERPART. `alu_unit`'s drain counter falls back
//       to a one-cycle resolve when a second multi-merge arrives while a drain
//       is in flight ("a minor timing under-count, never a hang"). In the sim
//       that is only a timing under-count, because the functional model already
//       drained the stack atomically. Here it would clear the shadow of a warp
//       whose stack has NOT finished popping — an architectural hole, not a
//       timing one. `rc_hold` + `rc_clear` close it: a per-warp COMBINATIONAL
//       veto on the shadow clear while that warp owes further drain cycles,
//       and a matching pulse on the cycle the drain finishes. BOTH halves are
//       needed — a veto alone would swallow the fallback's only clear and hang
//       the warp (see the port comment). Neither costs a term in the §4.3
//       eligibility scan: they qualify the clear at the shadow tracker's D
//       input, not the pick network.
module reconv_stack #(
    parameter int unsigned NUM_WARPS = dispatch_pkg::NUM_WARPS,

    // The §2.6 `divergence_stack_depth`. A power of two >= 2 (prim_ram_mlab's
    // DEPTH rule); 32 is the SimConfig default, at which §2.6's 31-entry
    // runtime bound makes overflow vacuously impossible.
    parameter int unsigned DEPTH = 32
) (
    input  logic clk,
    input  logic rst_n,

    // ---- kernel launch in (REGISTERED forward, §6.2 step 4) ---------------
    // §2.6: the active mask is all-ones (fully converged) at kernel launch.
    // A pulse resets every named warp's mask, arm and stack. Pin-for-pin
    // `fetch_unit`'s launch face minus the PC, which that unit owns.
    input  logic                                   lch_valid,
    input  logic [NUM_WARPS-1:0]                   lch_warps,

    // ---- issue-stage arm face in (REGISTERED forward, §2.6) ---------------
    // One pulse per ISSUED instruction (the scheduler's ACT rank), in per-warp
    // program order. `ar_setrpc` arms with `ar_pc + ar_imm`; anything else
    // clears, EXCEPT `ar_hold` (a conditional branch), which leaves the arm
    // standing for its own EX3 resolve to consume — see the header.
    //
    // The reconvergence address arrives as its two ADDENDS because the ADD
    // belongs here, not on the producer: both are already flopped into the
    // scheduler's bundle register on the ACT rank, so exporting them costs
    // that stage only fan-out, while `pc + imm` there would put a 32-bit adder
    // on a campaign with no slack to spend. Here it sits between two registers
    // with a full cycle to itself.
    input  logic                                   ar_valid,
    input  logic [dispatch_pkg::WARP_W-1:0]        ar_warp,
    input  logic                                   ar_setrpc,
    input  logic                                   ar_hold,
    input  logic [31:0]                            ar_pc,
    input  logic [31:0]                            ar_imm,

    // ---- dispatch snoop in (REGISTERED forward, §4.4/§4.5) ----------------
    // `alu_unit`'s own input face, shadowed here through three ranks with the
    // ALU's advance rule, so this unit knows which cycle is a JOIN's EX3.
    input  logic                                   dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         dp_bundle_q,

    // ---- the writeback freeze in (REGISTERED backward, §4.7) --------------
    // Produced by `wb_arbiter`, consumed by the whole freeze domain one cycle
    // after the equation that raised it. `wb_stall_q` high means THIS edge is
    // frozen: the shadow pipe and the drain walk hold, exactly as the ALU's
    // ranks and the scheduler's bitmap do.
    //
    // `was_frozen_q` is the rank behind it — "the previous edge was frozen" —
    // and it is the once-per-op dedup key shared with `alu_unit`'s
    // `side_fire`. Both units read the same rank, so a JOIN or branch answer
    // fires on the first cycle its op is presented and is suppressed on every
    // frozen re-presentation.
    input  logic                                   wb_stall_q,
    input  logic                                   was_frozen_q,

    // ---- ALU divergence push in (COMBINATIONAL, the EX3 cycle, §2.6) ------
    // `alu_unit`'s `dv_push_*`, pin for pin. The armed rpc is this unit's own.
    input  logic                                   dv_push,
    input  logic [dispatch_pkg::WARP_W-1:0]        dv_push_warp,
    input  logic [31:0]                            dv_push_other_pc,
    input  logic [dispatch_pkg::LANES-1:0]         dv_push_other_mask,
    input  logic [dispatch_pkg::LANES-1:0]         dv_push_restore_mask,

    // ---- JOIN answer out (COMBINATIONAL, the EX3 cycle, §2.6) -------------
    // `alu_unit`'s `jn_*` face. `jn_valid` stands through a frozen
    // re-presentation, and that is the WHOLE of the contract: the state update
    // fired once, at the first presentation's edge (`jn_fire`), so the fields
    // a re-presentation carries are recomputed from POST-UPDATE flops and mean
    // nothing. The ALU never reads them — every consumer of this answer sits
    // behind its `!was_frozen_q` dedup — and no future consumer may either.
    output logic                                   jn_valid,
    output dispatch_pkg::alu_join_e                jn_outcome,
    output logic [31:0]                            jn_next_pc,
    output logic [dispatch_pkg::JOIN_N_W-1:0]      jn_drain_n,

    // ---- redirect-channel claim in (COMBINATIONAL, the EX3 cycle, §4.2) ---
    // High exactly when `alu_unit` asserts its own `rdr_*` this cycle — wired
    // to that unit's `rdr_valid` at composition, TB-driven today. §4.2 has ONE
    // redirect per cycle end to end and the ALU's cannot be deferred, so it
    // owns the channel: a walk's switch-ending final pop holds while this
    // stands (THE REDIRECT-CHANNEL GRANT in the header).
    input  logic                                   rdr_busy,

    // ---- per-warp active mask out (REGISTERED forward, §4.3) -------------
    output logic [NUM_WARPS-1:0][dispatch_pkg::LANES-1:0] mask_q,

    // ---- shadow-clear control out (COMBINATIONAL backward, §4.3; D3) -----
    // A VETO and a matching LATE CLEAR, and both halves are load-bearing.
    //
    // `rc_hold` says this warp owes drain cycles BEYOND this one, so its
    // branch shadow must not clear yet. `rc_clear` pulses on the cycle its
    // drain finishes. The scheduler applies them as
    // `((bs_clear | rdz_clear) & ~rc_hold) | rc_clear`.
    //
    // A veto alone would HANG the warp. `alu_unit` clears the shadow itself at
    // its drain counter's final pop — the cycle this unit's walk also ends on,
    // where `rc_hold` is already low, so the ordinary path needs nothing. But
    // on the drain-busy FALLBACK the ALU clears at the RESOLVE cycle instead
    // and never comes back, so a veto there would swallow the only clear that
    // warp was ever going to get. `rc_clear` is what replaces it.
    output logic [NUM_WARPS-1:0]                   rc_hold,
    output logic [NUM_WARPS-1:0]                   rc_clear,

    // ---- deep-drain redirect out (COMBINATIONAL backward, §4.2; ledger D1) -
    // Asserted on the final pop of a >= 2-entry walk that ends at a live
    // entry. A run == 1 merge-then-switch redirects through the ALU's own
    // `rdr_*` on the JN_SWITCH answer instead and never lights this up.
    // NEVER high while `rdr_busy` stands, and never for two warps at once —
    // the grant (header) forces both — so the composed machine merges this
    // face with `alu_unit`'s as a plain OR.
    output logic                                   rdr_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        rdr_warp,
    output logic [31:0]                            rdr_target,

    // ---- panic face out (§4.8.1; PROVISIONAL — no panic controller yet) ---
    output logic                                   pn_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        pn_warp,
    output logic [31:0]                            pn_pc,
    output logic [3:0]                             pn_cause
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int LANES    = dispatch_pkg::LANES;
    localparam int WARP_W   = dispatch_pkg::WARP_W;
    localparam int JOIN_N_W = dispatch_pkg::JOIN_N_W;

    // Stack-pointer width holds 0..DEPTH inclusive; the run counter holds the
    // same range (a run cannot exceed the stack).
    localparam int SP_W  = $clog2(DEPTH + 1);
    localparam int RUN_W = SP_W;
    localparam int AD_W  = $clog2(DEPTH);

    // §2.6 panic causes.
    localparam logic [3:0] CAUSE_OVERFLOW = 4'h5;
    localparam logic [3:0] CAUSE_NO_RPC   = 4'h6;

    // The parked-group entry (§2.6) plus the `run_below` field of the header.
    typedef struct packed {
        logic [31:0]        rpc;
        logic [31:0]        other_pc;
        logic [LANES-1:0]   other_mask;
        logic [LANES-1:0]   restore_mask;
        logic [RUN_W-1:0]   run_below;
    } entry_t;

    localparam int ENTRY_W = 32 + 32 + LANES + LANES + RUN_W;   // 134

    localparam logic [RUN_W-1:0] RUN_ONE = {{(RUN_W-1){1'b0}}, 1'b1};
    localparam logic [SP_W-1:0]  SP_ONE  = {{(SP_W-1){1'b0}}, 1'b1};
    localparam logic [SP_W-1:0]  SP_TWO  = {{(SP_W-2){1'b0}}, 2'b10};
    localparam logic [SP_W-1:0]  SP_MAX  = SP_W'(DEPTH);

    // =========================================================================
    // The ALU shadow pipe — which cycle is a JOIN's EX3
    // =========================================================================
    // Three ranks mirroring `alu_unit`'s e0/e1/e2 with its exact advance rule
    // (`if (stage_valid && !wb_stall_q)`), carrying only what the resolve needs:
    // the warp, the PC (a JOIN's address IS its PC, §2.6) and the two class
    // bits. Nothing wide is pipelined here — the mask, the operands and the
    // result never enter this unit.
    logic exec_alu;
    logic sn_join;
    logic sn_branch;

    assign exec_alu  = dp_valid_q && (dp_bundle_q.unit == dispatch_pkg::UNIT_ALU);
    assign sn_join   = (dp_bundle_q.op[9:8] == dispatch_pkg::ALU_CLS_SPECIAL)
                    && (dp_bundle_q.op[6:4] == dispatch_pkg::ALU_SP_JOIN);
    assign sn_branch = (dp_bundle_q.op[9:8] == dispatch_pkg::ALU_CLS_BRANCH);

    logic              s0_valid_q, s1_valid_q, s2_valid_q;
    logic [WARP_W-1:0] s0_warp_q,  s1_warp_q,  s2_warp_q;
    logic [31:0]       s0_pc_q,    s1_pc_q,    s2_pc_q;
    logic              s0_join_q,  s1_join_q,  s2_join_q;
    logic              s0_br_q,    s1_br_q,    s2_br_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            s0_valid_q <= 1'b0;
            s1_valid_q <= 1'b0;
            s2_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            s0_valid_q <= exec_alu;
            s1_valid_q <= s0_valid_q;
            s2_valid_q <= s1_valid_q;
        end
    end

    // no-reset: each rank's payload is only consumed when its valid (reset) is
    // set — `alu_unit`'s own idiom for the same ranks.
    always_ff @(posedge clk) begin
        if (exec_alu && !wb_stall_q) begin
            s0_warp_q <= dp_bundle_q.warp;
            s0_pc_q   <= dp_bundle_q.pc;
            s0_join_q <= sn_join;
            s0_br_q   <= sn_branch;
        end
        if (s0_valid_q && !wb_stall_q) begin
            s1_warp_q <= s0_warp_q;
            s1_pc_q   <= s0_pc_q;
            s1_join_q <= s0_join_q;
            s1_br_q   <= s0_br_q;
        end
        if (s1_valid_q && !wb_stall_q) begin
            s2_warp_q <= s1_warp_q;
            s2_pc_q   <= s1_pc_q;
            s2_join_q <= s1_join_q;
            s2_br_q   <= s1_br_q;
        end
    end

    // The resolve cycle, in the ALU's two editions: the ANSWER stands through
    // a frozen re-presentation, the STATE CHANGE fires once, keyed on the same
    // `was_frozen_q` rank as `alu_unit`'s `side_fire`.
    logic jn_res;
    logic jn_fire;
    logic br_fire;

    assign jn_res  = s2_valid_q && s2_join_q;
    assign jn_fire = jn_res && !was_frozen_q;
    assign br_fire = s2_valid_q && s2_br_q && !was_frozen_q;

    // =========================================================================
    // Per-warp state
    // =========================================================================
    logic [NUM_WARPS-1:0][LANES-1:0] mask_d;
    logic [NUM_WARPS-1:0]            arm_valid_q;
    logic [NUM_WARPS-1:0][31:0]      arm_addr_q;
    logic [NUM_WARPS-1:0][SP_W-1:0]  sp_q;
    logic [NUM_WARPS-1:0][RUN_W-1:0] run_q;
    // The two-deep cache is stored FLAT and read through `entry_t` casts in
    // the per-warp blocks below. Member access on an ARRAY ELEMENT
    // (`top_q[w].rpc`) is outside the tree's multi-frontend subset — the
    // yosys frontend silently invents a wire for it — which is why every
    // entry in this tree travels as a packed vector and is unpacked at the
    // point of use (the `ib_entry_t` precedent on the head face).
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] top_q;
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] nxt_q;

    // The walk (ledger D1): per warp, because each warp owns its own MLAB and
    // two walks never contend. `wk_left_q` counts the pops still owed AFTER the
    // resolve cycle's own first pop.
    logic [NUM_WARPS-1:0]            wk_active_q;
    logic [NUM_WARPS-1:0][RUN_W-1:0] wk_left_q;
    logic [NUM_WARPS-1:0][31:0]      wk_rpc_q;

    // =========================================================================
    // Per-warp step decode
    // =========================================================================
    // Every per-warp signal below is a function of that warp's own flops and
    // the one resolve face, so the eight slices are independent by
    // construction — the property the per-warp MLAB exists to preserve.
    logic [NUM_WARPS-1:0] w_push;      // a divergent branch parks a group here
    logic [NUM_WARPS-1:0] w_jres;      // a JOIN resolves for this warp
    logic [NUM_WARPS-1:0] w_walk;      // a drain walk advances this warp

    logic [NUM_WARPS-1:0] w_match;     // top.rpc == the address being drained
    logic [NUM_WARPS-1:0] w_toplive;   // top is a LIVE parked group
    logic [NUM_WARPS-1:0] w_nxttake;   // nxt is live AND tagged with the same A
    logic [NUM_WARPS-1:0] w_deep;      // the run is >= 2: a walk is needed
    logic [NUM_WARPS-1:0] w_switch0;   // switch into the TOP (no pop)
    logic [NUM_WARPS-1:0] w_pop;       // this step pops the top
    logic [NUM_WARPS-1:0] w_popswitch; // ... and switches into the exposed nxt
    logic [NUM_WARPS-1:0] w_last;      // the walk's final pop
    logic [NUM_WARPS-1:0] w_ovf;       // push past DEPTH        (cause 0x5)
    logic [NUM_WARPS-1:0] w_norpc;     // push with no armed rpc (cause 0x6)
    logic [NUM_WARPS-1:0] w_pushok;    // a push that is not a panic

    // The redirect-channel grant (header): a switch-ending final pop WANTS the
    // channel, HOLDS it when granted, and DEFERS — no pop, no state change —
    // when the ALU or a lower-indexed walk claims the cycle.
    logic [NUM_WARPS-1:0] wk_rdr_want;
    logic [NUM_WARPS-1:0] wk_rdr_gnt;
    logic [NUM_WARPS-1:0] wk_defer;

    // The address this warp is draining against: the resolving JOIN's own PC,
    // or the walk's latched copy of it.
    logic [NUM_WARPS-1:0][31:0]      w_addr;
    logic [NUM_WARPS-1:0][RUN_W-1:0] w_run;
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] w_pushent;
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] w_nxtref;    // MLAB refill data
    // The top with its parked group SPENT (`other_mask` cleared) — the one
    // mutation §2.6 makes to an entry that stays on the stack.
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] w_topspent;
    // Fields the non-per-warp blocks below read. Exported as plain vectors
    // for the same subset reason as the storage itself.
    logic [NUM_WARPS-1:0][LANES-1:0]   w_top_other;
    logic [NUM_WARPS-1:0][LANES-1:0]   w_top_restore;
    logic [NUM_WARPS-1:0][RUN_W-1:0]   w_top_runbelow;
    logic [NUM_WARPS-1:0][LANES-1:0]   w_nxt_other;
    logic [NUM_WARPS-1:0][31:0]        w_nxt_otherpc;

    // genvar declared outside the loop header, inside an explicit generate
    // region (rtl_coding_standard.md § The subset is pinned empirically).
    genvar gw;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_warp_step
        localparam logic [WARP_W-1:0] WID = WARP_W'(gw);

        assign w_push[gw] = dv_push && (dv_push_warp == WID);
        assign w_jres[gw] = jn_fire && (s2_warp_q == WID);
        // The walk advance is freeze-gated in lockstep with `alu_unit`'s
        // drain counter — both hold on an edge where `wb_stall_q` stands. Its
        // ARM (the resolve cycle's own pop) is not gated: the ALU arms
        // unconditionally too. A grant deferral (header) makes the walk LAG
        // the ALU's counter, whose final-pop clear then arrives early and is
        // vetoed by `rc_hold`; `rc_clear` on the walk's real last pop is what
        // releases the warp — the same division of labour D3 built for the
        // drain-busy fallback.
        assign w_walk[gw] = wk_active_q[gw] && !wb_stall_q && !wk_defer[gw];

        // The channel want: the walk's next advance is its final pop AND that
        // pop will end in a switch (`w_nxttake` reads the walk's latched rpc
        // while the walk is active). A merge-ending final pop asserts no
        // redirect and never waits.
        assign wk_rdr_want[gw] = wk_active_q[gw] && (wk_left_q[gw] == RUN_ONE)
                             && w_nxttake[gw];

        assign w_addr[gw] = w_jres[gw] ? s2_pc_q : wk_rpc_q[gw];
        assign w_run[gw]  = run_q[gw];

        // The cache pair, unpacked once for this slice.
        entry_t top_l;
        entry_t nxt_l;
        assign top_l = entry_t'(top_q[gw]);
        assign nxt_l = entry_t'(nxt_q[gw]);

        assign w_top_other[gw]    = top_l.other_mask;
        assign w_top_restore[gw]  = top_l.restore_mask;
        assign w_top_runbelow[gw] = top_l.run_below;
        assign w_nxt_other[gw]    = nxt_l.other_mask;
        assign w_nxt_otherpc[gw]  = nxt_l.other_pc;

        assign w_toplive[gw] = top_l.other_mask != {LANES{1'b0}};
        assign w_match[gw]   = (sp_q[gw] != '0) && (top_l.rpc == w_addr[gw]);
        assign w_nxttake[gw] = (sp_q[gw] >= SP_TWO)
                           && (nxt_l.rpc == w_addr[gw])
                           && (nxt_l.other_mask != {LANES{1'b0}});

        // A JOIN whose top matches and is LIVE switches into it with no pop.
        assign w_switch0[gw] = w_jres[gw] && w_match[gw] && w_toplive[gw];
        // A JOIN whose top matches and is SPENT pops; the run decides whether
        // the answer is available now or needs a walk.
        assign w_deep[gw]    = w_jres[gw] && w_match[gw] && !w_toplive[gw]
                           && (w_run[gw] >= {{(RUN_W-2){1'b0}}, 2'b10});

        assign w_last[gw]    = w_walk[gw] && (wk_left_q[gw] == RUN_ONE);
        assign w_pop[gw]     = (w_jres[gw] && w_match[gw] && !w_toplive[gw])
                           || w_walk[gw];
        // Only the LAST pop of a run can end at a live entry — the entries the
        // intermediate pops remove are spent by definition of the run.
        assign w_popswitch[gw] = w_nxttake[gw]
                             && ((w_jres[gw] && w_match[gw] && !w_toplive[gw]
                                  && !w_deep[gw]) || w_last[gw]);

        assign w_ovf[gw]    = w_push[gw] && (sp_q[gw] == SP_MAX);
        assign w_norpc[gw]  = w_push[gw] && !arm_valid_q[gw];
        assign w_pushok[gw] = w_push[gw] && !w_ovf[gw] && !w_norpc[gw];

        // The pushed entry (§2.6). `rpc` is the armed reconvergence address —
        // the ALU has no view of it — and `run_below` is the header's one-shot
        // field, computed here from flops alone.
        entry_t push_l;
        assign push_l.rpc          = arm_addr_q[gw];
        assign push_l.other_pc     = dv_push_other_pc;
        assign push_l.other_mask   = dv_push_other_mask;
        assign push_l.restore_mask = dv_push_restore_mask;
        assign push_l.run_below    =
            ((run_q[gw] != '0) && (sp_q[gw] != '0)
             && (top_l.rpc == arm_addr_q[gw])) ? run_q[gw] : '0;
        assign w_pushent[gw] = push_l;

        // The top, spent. Built here so the state update never has to reach
        // into an array element's member.
        entry_t spent_l;
        always_comb begin
            spent_l            = top_l;
            spent_l.other_mask = '0;
        end
        assign w_topspent[gw] = spent_l;

        // `nxt_l`'s restore mask and run field are read on the POP path
        // (`g_popped`), not in this slice.
        /* verilator lint_off UNUSEDSIGNAL */
        logic unused_nxt;
        /* verilator lint_on UNUSEDSIGNAL */
        assign unused_nxt = ^{nxt_l.restore_mask, nxt_l.run_below};
    end
    endgenerate

    // =========================================================================
    // The redirect-channel grant (header)
    // =========================================================================
    // The ALU's claim masks every want; among the rest the lowest index wins —
    // any fixed rule serves, since deferral is bounded either way (header).
    // The shared encoder's zero-in/zero-out clause is exactly the masked idle
    // case, and the one-hot is consumed as a mask, never as an index.
    logic [NUM_WARPS-1:0] wk_rdr_req;
    assign wk_rdr_req = rdr_busy ? {NUM_WARPS{1'b0}} : wk_rdr_want;

    prio_lowest_oh #(
        .WIDTH  (NUM_WARPS)
    ) u_rdr_gnt (
        .in_vec (wk_rdr_req),
        .out_oh (wk_rdr_gnt)
    );

    assign wk_defer = wk_rdr_want & ~wk_rdr_gnt;

    // =========================================================================
    // The per-warp stacks (rule 2: storage through an rtl/prim/ wrapper)
    // =========================================================================
    // One MLAB array per warp — the header's whole contention argument. The
    // read is ASYNCHRONOUS, so a pop's refill of `nxt_q` lands in the pop's own
    // cycle and the two-deep cache is coherent at every edge.
    logic [NUM_WARPS-1:0]           mem_wen;
    logic [NUM_WARPS-1:0][AD_W-1:0] mem_waddr;
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] mem_wdata;
    logic [NUM_WARPS-1:0][AD_W-1:0] mem_raddr;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_stack
        logic [ENTRY_W-1:0] rdata;

        prim_ram_mlab #(
            .WIDTH (ENTRY_W),
            .DEPTH (DEPTH)
        ) u_mem (
            .clk   (clk),
            .wen   (mem_wen[gw]),
            .waddr (mem_waddr[gw]),
            .wdata (mem_wdata[gw]),
            .raddr (mem_raddr[gw]),
            .rdata (rdata)
        );

        assign w_nxtref[gw] = rdata;

        // A push writes the new top at `sp`; a switch marks the entry it
        // switched INTO spent, at `sp-1` (the top) or `sp-2` (the entry a pop
        // just exposed). A pop on its own writes nothing.
        entry_t nxtspent_l;
        always_comb begin
            nxtspent_l            = entry_t'(nxt_q[gw]);
            nxtspent_l.other_mask = '0;
        end

        always_comb begin
            mem_wen[gw]   = 1'b0;
            mem_waddr[gw] = '0;
            mem_wdata[gw] = top_q[gw];
            if (w_pushok[gw]) begin
                mem_wen[gw]   = 1'b1;
                mem_waddr[gw] = sp_q[gw][AD_W-1:0];
                mem_wdata[gw] = w_pushent[gw];
            end else if (w_switch0[gw]) begin
                mem_wen[gw]   = 1'b1;
                mem_waddr[gw] = AD_W'(sp_q[gw] - SP_ONE);
                mem_wdata[gw] = w_topspent[gw];
            end else if (w_popswitch[gw]) begin
                mem_wen[gw]   = 1'b1;
                mem_waddr[gw] = AD_W'(sp_q[gw] - SP_TWO);
                mem_wdata[gw] = nxtspent_l;
            end
        end

        // The refill: a pop exposes `nxt_q`'s successor, at `sp-3`.
        //
        // ARTIFACT 4 (prim_ram_mlab): raddr must never equal waddr while wen
        // is high. Below sp == 3 there is no successor to refill and the
        // parked address would be 0 — which IS a live write target (a push at
        // sp == 0, a switch at sp == 1). So the parked address is deflected by
        // one whenever it would collide. The deflected read is never consumed:
        // it can only fire below sp == 3, where the pop leaves `nxt_q`
        // invalid and its refill value unread.
        logic [AD_W-1:0] refill_a;
        assign refill_a = (sp_q[gw] >= {{(SP_W-2){1'b0}}, 2'b11})
                        ? AD_W'(sp_q[gw] - {{(SP_W-2){1'b0}}, 2'b11})
                        : '0;
        assign mem_raddr[gw] = (mem_wen[gw] && (refill_a == mem_waddr[gw]))
                            ? (refill_a ^ AD_W'(1))
                            : refill_a;
    end
    endgenerate

    // =========================================================================
    // State update
    // =========================================================================
    // The new top after a pop, and the run that goes with it. A pop makes
    // `nxt_q` the top; its run is `1 + run_below` when it is spent and 0 when
    // it is live, which is the header's third transition.
    logic [NUM_WARPS-1:0][ENTRY_W-1:0] popped_top;
    logic [NUM_WARPS-1:0][RUN_W-1:0] popped_run;

    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_popped
        entry_t nxt_l;
        entry_t newtop_l;
        assign nxt_l = entry_t'(nxt_q[gw]);

        always_comb begin
            newtop_l = nxt_l;
            if (w_popswitch[gw]) begin
                newtop_l.other_mask = '0;
            end
        end
        assign popped_top[gw] = newtop_l;

        // The exposed top's run: `1 + run_below` when it is spent — which a
        // switch makes it, and which it may already have been — else 0.
        assign popped_run[gw] =
            (sp_q[gw] < SP_TWO)                       ? '0 :
            (w_popswitch[gw]
             || (nxt_l.other_mask == {LANES{1'b0}})) ? (RUN_ONE + nxt_l.run_below) :
                                                       '0;
    end
    endgenerate

    // ---- the active mask (§2.6) --------------------------------------------
    always_comb begin
        mask_d = mask_q;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (lch_valid && lch_warps[w]) begin
                mask_d[w] = {LANES{1'b1}};          // §2.6: all-ones at launch
            end else if (w_pushok[w]) begin
                mask_d[w] = mask_q[w] & ~dv_push_other_mask;
            end else if (w_switch0[w]) begin
                mask_d[w] = w_top_other[w];
            end else if (w_popswitch[w]) begin
                mask_d[w] = w_nxt_other[w];
            end else if (w_pop[w]) begin
                // Every merging pop restores; on a multi-entry run the value
                // left standing is the DEEPEST entry's, which is what §2.6's
                // drain loop arrives at.
                mask_d[w] = w_top_restore[w];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            mask_q <= {NUM_WARPS{{LANES{1'b1}}}};
        end else begin
            mask_q <= mask_d;
        end
    end

    // ---- the armed rpc (§2.6) ----------------------------------------------
    // SETRPC arms at ISSUE; anything else clears at issue EXCEPT a conditional
    // branch, whose own EX3 resolve clears it (header). A launch clears.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            arm_valid_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (lch_valid && lch_warps[w]) begin
                    arm_valid_q[w] <= 1'b0;
                end else if (ar_valid && (ar_warp == WARP_W'(w)) && ar_setrpc) begin
                    arm_valid_q[w] <= 1'b1;
                end else if (ar_valid && (ar_warp == WARP_W'(w)) && !ar_hold) begin
                    arm_valid_q[w] <= 1'b0;
                end else if (br_fire && (s2_warp_q == WARP_W'(w))) begin
                    arm_valid_q[w] <= 1'b0;
                end
            end
        end
    end

    // §2.6: `armed_rpc.addr = pc + sext(B-imm)`. `decode_unit` has already
    // sign-extended the B-immediate into the entry's 32-bit `imm`, so the
    // extension is not repeated here — this is an ordinary 32-bit add.
    logic [31:0] ar_addr;
    assign ar_addr = ar_pc + ar_imm;

    // no-reset: the address is only consumed when arm_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (ar_valid && (ar_warp == WARP_W'(w)) && ar_setrpc) begin
                arm_addr_q[w] <= ar_addr;
            end
        end
    end

    // ---- the stack pointer, the cache pair and the run counter -------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sp_q  <= '0;
            run_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (lch_valid && lch_warps[w]) begin
                    sp_q[w]  <= '0;
                    run_q[w] <= '0;
                end else if (w_pushok[w]) begin
                    sp_q[w]  <= sp_q[w] + SP_ONE;
                    run_q[w] <= '0;                  // the new top is LIVE
                end else if (w_switch0[w]) begin
                    run_q[w] <= RUN_ONE + w_top_runbelow[w];
                end else if (w_pop[w]) begin
                    sp_q[w]  <= sp_q[w] - SP_ONE;
                    run_q[w] <= popped_run[w];
                end
            end
        end
    end

    // no-reset: `top_q` / `nxt_q` are only consumed at sp >= 1 / sp >= 2, and
    // `sp_q` is reset — the tree's cache-pair idiom.
    always_ff @(posedge clk) begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (w_pushok[w]) begin
                top_q[w] <= w_pushent[w];
                nxt_q[w] <= top_q[w];
            end else if (w_switch0[w]) begin
                top_q[w] <= w_topspent[w];           // spent; the entry STAYS
            end else if (w_pop[w]) begin
                top_q[w] <= popped_top[w];
                nxt_q[w] <= w_nxtref[w];             // the async MLAB refill
            end
        end
    end

    // ---- the drain walk (ledger D1) ----------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wk_active_q <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                if (lch_valid && lch_warps[w]) begin
                    wk_active_q[w] <= 1'b0;
                end else if (w_deep[w]) begin
                    wk_active_q[w] <= 1'b1;
                end else if (w_last[w]) begin
                    wk_active_q[w] <= 1'b0;
                end
            end
        end
    end

    // no-reset: both are only consumed while wk_active_q (reset) is set.
    always_ff @(posedge clk) begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (w_deep[w]) begin
                // The resolve cycle takes the first pop itself, so the walk
                // owes `run - 1`.
                wk_left_q[w] <= run_q[w] - RUN_ONE;
                wk_rpc_q[w]  <= s2_pc_q;
            end else if (w_walk[w]) begin
                wk_left_q[w] <= wk_left_q[w] - RUN_ONE;
            end
        end
    end

    // =========================================================================
    // Outputs
    // =========================================================================
    // The JOIN answer. `jn_valid` stands through a frozen re-presentation; the
    // fields are recomputed from unchanged flops, so the answer is identical.
    logic              a_match;
    logic              a_toplive;
    logic              a_nxttake;
    entry_t            a_top;
    entry_t            a_nxt;
    logic [RUN_W-1:0]  a_run;

    assign a_top     = entry_t'(top_q[s2_warp_q]);
    assign a_nxt     = entry_t'(nxt_q[s2_warp_q]);
    assign a_run     = run_q[s2_warp_q];
    assign a_toplive = a_top.other_mask != {LANES{1'b0}};
    assign a_match   = (sp_q[s2_warp_q] != '0) && (a_top.rpc == s2_pc_q);
    assign a_nxttake = (sp_q[s2_warp_q] >= SP_TWO) && (a_nxt.rpc == s2_pc_q)
                    && (a_nxt.other_mask != {LANES{1'b0}});

    assign jn_valid = jn_res;

    always_comb begin
        jn_outcome = dispatch_pkg::JN_NOP;
        jn_next_pc = a_top.other_pc;
        jn_drain_n = JOIN_N_W'(RUN_ONE);
        if (a_match) begin
            if (a_toplive) begin
                // The top is a live parked group: switch into it.
                jn_outcome = dispatch_pkg::JN_SWITCH;
                jn_next_pc = a_top.other_pc;
            end else if ((a_run == RUN_ONE) && a_nxttake) begin
                // One spent entry, then a live one tagged with this same JOIN
                // — §2.6's ragged-loop iteration. The functional model calls
                // this JOIN_SWITCH and charges one cycle; so does this.
                jn_outcome = dispatch_pkg::JN_SWITCH;
                jn_next_pc = a_nxt.other_pc;
            end else begin
                // A merge. `jn_drain_n` is the run the ALU holds the shadow
                // for; at run >= 2 the walk finishes the drain (ledger D1).
                jn_outcome = dispatch_pkg::JN_MERGE;
                jn_drain_n = JOIN_N_W'(a_run);
            end
        end
    end

    // The shadow-clear veto and its matching late clear (ledger D3; the port
    // comment carries the argument). `rc_hold` covers every cycle with drain
    // work still owed after it — the resolve cycle of a deep drain, and every
    // walk cycle that is not the COMPLETING pop, grant deferrals and frozen
    // edges included. It must stand on the resolve cycle because that is
    // where `alu_unit` clears when its own drain counter is busy with another
    // warp, and across a deferral because the ALU's counter, which knows
    // nothing of the grant, fires its final-pop clear early there. `rc_clear`
    // pulses on the walk's real last pop.
    always_comb begin
        rc_hold  = '0;
        rc_clear = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (w_deep[w]) begin
                rc_hold[w] = 1'b1;
            end
            if (wk_active_q[w] && !w_last[w]) begin
                rc_hold[w] = 1'b1;
            end
            if (w_last[w]) begin
                rc_clear[w] = 1'b1;
            end
        end
    end

    // The deep-drain redirect (ledger D1): the walk's final pop landed on a
    // live entry, so this JOIN is architecturally a SWITCH whose target the
    // ALU was never told. A run == 1 merge-then-switch went out on the JOIN
    // answer above and does not appear here. The grant makes `w_last &&
    // w_popswitch` at-most-one-hot across warps and never concurrent with the
    // ALU's redirect, so the loop below is an encode, not an arbitration.
    always_comb begin
        rdr_valid  = 1'b0;
        rdr_warp   = '0;
        rdr_target = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (w_last[w] && w_popswitch[w]) begin
                rdr_valid  = 1'b1;
                rdr_warp   = WARP_W'(w);
                rdr_target = w_nxt_otherpc[w];
            end
        end
    end

    // The §2.6 fatal causes. Both are properties of a push that only this unit
    // can see, and both suppress the push (`w_pushok`).
    always_comb begin
        pn_valid = 1'b0;
        pn_warp  = dv_push_warp;
        pn_pc    = s2_pc_q;
        pn_cause = CAUSE_NO_RPC;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (w_norpc[w]) begin
                pn_valid = 1'b1;
                pn_cause = CAUSE_NO_RPC;
            end else if (w_ovf[w]) begin
                pn_valid = 1'b1;
                pn_cause = CAUSE_OVERFLOW;
            end
        end
    end

    // The bundle's operand-addressing and payload fields belong to the units
    // this one only shadows: it reads the warp, the PC and the two class bits
    // out of `op`, and nothing else ever enters. `a_top`/`a_nxt`'s restore mask
    // and run field are read on the STATE path, not on the answer path.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.rd, dp_bundle_q.rs1, dp_bundle_q.rs2,
                             dp_bundle_q.imm, dp_bundle_q.has_rd,
                             dp_bundle_q.active_mask, dp_bundle_q.op[7],
                             dp_bundle_q.op[3:0],
                             a_top.restore_mask, a_top.run_below,
                             a_nxt.restore_mask, a_nxt.run_below};

    // Elaboration guard: `jn_drain_n` must be able to carry the whole run.
    // §2.6 bounds live entries at 31 with a non-empty active set, which is what
    // makes JOIN_N_W = 5 sufficient at the default depth; a deeper configured
    // stack would silently truncate the count the ALU counts down from.
    generate
    if (DEPTH > (1 << JOIN_N_W)) begin : g_drain_n_width
        reconv_stack_depth_exceeds_join_drain_count_width u_static_assert ();
    end
    endgenerate

endmodule
