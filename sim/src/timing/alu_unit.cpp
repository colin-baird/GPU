#include "gpu_sim/timing/alu_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

void ALUUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // accept() stages the EX0 slot (the op's dispatch-face cycle) and marks
    // the tick via the accept wire; evaluate() folds the wire into
    // ex0_valid_'s staging so a tick with no accept stages EX0 empty. The
    // op then advances ex0 -> ex1 -> ex2 -> EX3 resolve, one stage per
    // non-stalled cycle.
    accepted_this_tick_.drive(true);
    ex0_input_.set_next(input);
    ex0_cycle_.set_next(cycle);
}

void ALUUnit::evaluate() {
    // Sample the arbiter's REGISTERED writeback stall ONCE, at the top of the
    // cycle (spec sec 4.7). Everything below -- the JOIN drain advance here and
    // the self-gate in commit() -- reads this sample, so neither phase depends
    // on the arbiter's position in either sweep.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    // REGISTERED opcoll->unit edge via the pull model. The ALU reads opcoll's
    // committed output at the top of evaluate() and self-selects by
    // decoded.target_unit; if it matches, it latches the payload via its own
    // accept(). The scheduler's unit_busy_/bitmap gating guarantees the
    // output never targets a unit that cannot accept it. opcoll_ is null in
    // isolated unit tests, which drive accept() directly.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::ALU) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // The result buffer is a plain double-buffered pipeline register — assign
    // it fresh every cycle. The fully pipelined ALU produces at most one
    // result per cycle, so the default is "no result"; the op resolving in
    // EX3 (if any) overwrites it below.
    result_buffer_.set_next(WritebackEntry{});

    // The skid rank captures what the overwrite above would otherwise discard
    // (spec sec 4.7). Staged UNCONDITIONALLY -- copying an INVALID result rank
    // matters as much as copying a valid one, because that is what prevents a
    // consumed entry from being re-presented as a stale skid on a later frozen
    // cycle. The freeze-gated commit() holds it in lockstep with the result
    // rank, so it advances exactly on unfrozen edges.
    skid_buffer_.set_next(result_buffer_.current());

    // ---- pipe advance ------------------------------------------------------
    // EX0 stages from the accept wire (a no-accept tick stages it empty);
    // each deeper rank stages from the one ahead of it. On a frozen cycle the
    // gated commit() drops these stagings and the committed slots hold, so the
    // re-run evaluate() re-stages identically — the whole pipe freezes in
    // lockstep, matching the RTL's !wb_stall_q rank gates.
    ex0_valid_.set_next(accepted_this_tick_.value());
    ex1_valid_.set_next(ex0_valid_.current());
    ex1_input_.set_next(ex0_input_.current());
    ex1_cycle_.set_next(ex0_cycle_.current());
    ex2_valid_.set_next(ex1_valid_.current());
    ex2_input_.set_next(ex1_input_.current());
    ex2_cycle_.set_next(ex1_cycle_.current());

    // The redirect is a COMBINATIONAL-backward transient. Reset it at the top
    // of every evaluate() so a stalled re-run, or a cycle with no mispredict,
    // asserts nothing. The test-only override (if set) drives it; a real
    // resolved branch below may overwrite it via another drive().
    next_redirect_.reset();
    if (redirect_override_) {
        next_redirect_.drive(*redirect_override_);
    }

    // processed_this_cycle_ is driven unconditionally from the EX3 occupancy
    // (so reset would be redundant).
    processed_this_cycle_.drive(ex2_valid_.current());

    // This cycle's freeze, sampled at the top. It gates BOTH the ALU's own
    // commit() and, here, the JOIN multi-merge drain's advance so the drain
    // freezes in lockstep with the rest of the pipeline.
    const bool frozen = frozen_this_cycle_.value();

    // ---- the per-warp drain walks (spec sec 2.6/4.2): advance ------------
    // A JOIN whose resolve popped a spent run of N>=2 stack entries armed its
    // warp's walk on its resolve cycle (below); here every walking warp pops
    // one modelled entry. These Regs are not seeded via seed_all(), so the
    // committed values are copied and re-staged explicitly. On a frozen cycle
    // every walk HOLDS (no pop, no shadow-clear, no slot load) -- matching
    // the gated commit() that freezes the ALU -- so the total drain length
    // and the once-only completion are both preserved across the freeze.
    // The EX3 block below overrides the entries of a warp whose JOIN resolves
    // this cycle; that warp cannot be walking, because its shadow spans the
    // walk and no younger instruction of it can reach EX3 meanwhile.
    std::array<uint32_t, MAX_WARPS> walk_left = walk_left_.current();
    std::array<bool, MAX_WARPS> walk_switch = walk_switch_.current();
    std::array<uint32_t, MAX_WARPS> walk_pc = walk_pc_.current();
    std::array<bool, MAX_WARPS> slot_valid = slot_valid_.current();
    std::array<uint32_t, MAX_WARPS> slot_pc = slot_pc_.current();
    if (!frozen) {
        for (uint32_t w = 0; w < MAX_WARPS; ++w) {
            if (walk_left[w] == 0) continue;
            --walk_left[w];
            if (walk_left[w] != 0) continue;
            // Final pop. A switch-ending walk landed on a live entry: the
            // switch's redirect is owed and captured in the warp's slot; the
            // shadow stays set until the front end applies it. A merge-ending
            // walk has fully reconverged -- clear the shadow now (deferred
            // from the resolve cycle).
            if (walk_switch[w]) {
                slot_valid[w] = true;
                slot_pc[w] = walk_pc[w];
            } else if (branch_tracker_ != nullptr) {
                branch_tracker_->note_resolved_correctly(w);
            }
        }
    }

    // EX3: resolve + writeback for the op that has traversed the pipe —
    // committed state, three cycles behind its dispatch-face cycle (the RTL's
    // EX3).
    if (ex2_valid_.current()) {
        const DispatchInput& in = ex2_input_.current();
        // Only writeback ops present a result to the writeback arbiter. The
        // ALU is GPRF-only; a GPRF writeback is (has_rd && rd != 0). TMEMRD
        // (TMEM row -> GPR, spec §4.6) runs on the ALU as an ordinary
        // fixed-latency GPRF writeback here (has_rd=true). A non-writeback
        // ALU op — a conditional branch, an ALU op writing x0 — reserves NO
        // writeback slot at issue, so it must not occupy any writeback port
        // either. Producing a result buffer entry for it would make the arbiter
        // see an unscheduled fixed-latency result that can collide with a
        // genuine bitmap-scheduled writeback (the count_fixed_with_result()
        // <= 1 invariant). Branch RESOLUTION still runs below regardless — it
        // is independent of the writeback datapath. JAL/JALR write the link
        // register and DO reserve a slot.
        const bool writes_back = in.decoded.has_rd && in.decoded.rd != 0;
        // 1-cycle latency: result is available after this evaluate. We write
        // into the staged slot; commit() will publish it as the committed
        // result_buffer_, which is what the writeback arbiter reads (via
        // current_has_result()) on the next cycle.
        WritebackEntry& rb = result_buffer_.next_mut();
        rb.valid = writes_back;
        // GPRF destination: the architectural rd.
        rb.dest_reg = in.decoded.rd;
        rb.warp_id = in.warp_id;
        rb.values = in.trace.results;
        rb.source_unit = ExecUnit::ALU;
        rb.pc = in.pc;
        rb.raw_instruction = in.decoded.raw;
        rb.issue_cycle = ex2_cycle_.current();
        // Carry the per-lane active mask this op executed under (spec sec
        // 2.6/4.7). Timing/observability-only — the functional model already
        // applied the masked GPRF write at execute. Full mask on uniform code.
        rb.active_mask = in.trace.active_mask;
        // alu_stats.busy_cycles / .instructions are incremented in commit()
        // (gated on processed_this_cycle_), not here.

        // Branch resolution is combinational — it re-runs each frozen cycle —
        // but every observable effect must fire EXACTLY ONCE. The dedup guard
        // identifies "this evaluate is a repeat of last cycle's evaluate
        // because the freeze held opcoll's hand-off."
        //
        // Guard via the arbiter's REGISTERED `current_was_frozen_last_cycle()`
        // — the rank BEHIND the freeze this unit itself consumes — instead of
        // an ungated producer-side bit. A frozen cycle gates BOTH the
        // scheduler's commit AND opcoll's commit, so if the previous edge was
        // frozen, opcoll's current_output_ is unchanged and the ALU is
        // re-evaluating the same op. The signal exactly tracks "repeat
        // evaluation" with no false positives: a new op cannot reach the
        // resolve stage until at least one unfrozen cycle has fired. Keying on
        // this rank (rather than on the freeze itself) is what makes the
        // side-effects fire on the FIRST cycle the op is presented instead of
        // the last cycle of a hold. In unit-test fixtures that elide the
        // arbiter back-pointer, the guard degrades to "fire always".
        const bool repeat_evaluation =
            (wb_arbiter_ != nullptr) &&
            wb_arbiter_->current_was_frozen_last_cycle();

        const DivergenceOutcome div = in.trace.div_outcome;

        // SETRPC carries is_branch=false and div_outcome=NONE, so it never
        // enters either branch below -- it is a pure arm-the-register op that
        // resolves at issue in the functional model, not here. Its Stats
        // counter (setrpc_issued) is therefore counted at scheduler issue
        // time instead (sim/src/timing/warp_scheduler.cpp), the only point
        // downstream of decode that can identify it by InstructionType.
        if (in.trace.is_branch && !repeat_evaluation) {
            // Conditional branch / JAL / JALR resolution. A DIVERGENT
            // conditional branch (DIVERGE_PUSH, spec sec 2.6/4.2) ALWAYS
            // flushes to the fall-through PC, regardless of what the static
            // predictor guessed: the functional model narrowed the active mask
            // at execute, so the speculatively fetched full-mask fall-through
            // path is invalid and must be refetched even when the static
            // direction was right (pinned policy). A uniform branch and
            // JAL/JALR keep the exact predicted-vs-actual behavior of the
            // pre-divergence model.
            const bool diverged = (div == DivergenceOutcome::DIVERGE_PUSH);
            // Counted once per resolve (this whole block is gated on
            // !repeat_evaluation): a DIVERGE_PUSH is always a flush (see
            // `flush` below), so this is a strict subset of branch_flushes.
            if (diverged) {
                stats_.divergent_branches++;
            }
            const bool direction_mispredict = branch_mispredicted(in);
            const bool flush = diverged || direction_mispredict;
            const uint32_t actual_target = diverged
                ? in.trace.div_next_pc  // fall-through (pc + 4)
                : (in.trace.branch_taken ? in.trace.branch_target
                                         : (in.pc + 4));
            stats_.branch_predictions++;
            // A DIVERGE_PUSH branch is forced to the fall-through regardless of
            // the static prediction (the active mask narrowed), so its "actual
            // direction" (branch_taken=false) is a fabrication of the divergence
            // machinery, not a real resolved direction. Do NOT train the
            // predictor on it. Today's StaticDirectionalBranchPredictor::update
            // is a stateless no-op, but a future stateful predictor must not
            // learn from the forced fall-through direction. (branch_predictions
            // still counts it -- a divergent branch is a real branch completion,
            // it just inflates the denominator of any mispredict-rate figure.)
            if (branch_predictor_ && !diverged) {
                branch_predictor_->update(in.pc, in.decoded, in.prediction,
                                          in.trace.branch_taken,
                                          in.trace.branch_target);
            }
            if (flush) {
                // Assert the combinational-backward redirect this cycle.
                RedirectRequest req;
                req.valid = true;
                req.warp_id = in.warp_id;
                req.target_pc = actual_target;
                next_redirect_.drive(req);
                // A mask-driven divergence flush is a real frontend refill, so
                // it credits branch_flushes — but never branch_mispredictions:
                // a divergent branch executes BOTH directions, so "predicted
                // direction vs actual direction" is meaningless for it, and
                // counting it would make the stat depend on branch direction
                // (backward diverging branches predict taken, then get forced
                // to the fall-through side first). Only uniform branches can
                // mispredict (spec sec 4.2).
                if (direction_mispredict && !diverged) {
                    stats_.branch_mispredictions++;
                }
                stats_.branch_flushes++;
            } else if (branch_tracker_) {
                // Correct prediction: clear the in-flight bit (writes the
                // tracker's next_ slot).
                branch_tracker_->note_resolved_correctly(in.warp_id);
            }
            // No producer-side `branch_resolved_.set_next(true)` needed —
            // the arbiter's was_frozen_last_cycle Reg is the dedup signal
            // source, and it captures freeze history regardless of what the
            // ALU does.
        } else if (!repeat_evaluation &&
                   (div == DivergenceOutcome::JOIN_SWITCH ||
                    div == DivergenceOutcome::JOIN_MERGE ||
                    div == DivergenceOutcome::JOIN_NOP)) {
            // JOIN resolves on the ALU (spec sec 2.6/4.2). It entered the
            // branch shadow at issue (the scheduler treats JOIN as
            // shadow-setting, like a branch), so it must retire the shadow at
            // resolve. JOIN_SWITCH redirects to the parked group exactly like a
            // mispredicted branch — full instruction-buffer flush + refill,
            // crediting branch_flushes — with the deferred shadow-clear handled
            // by FetchStage::apply_redirect. JOIN_MERGE / JOIN_NOP resolve like
            // a correctly-predicted (fall-through) branch: no flush, shadow
            // cleared here. The spent run a JOIN pops (several same-rpc
            // entries) is drained atomically by the functional model at
            // execute; the timing model charges the RAM-backed reconvergence
            // stack's cost of one cycle per popped entry (spec sec 2.6/4.2).
            // For a run of N>=2, join_merges (or join_switches) is counted
            // once here (first resolve) and the completion is DEFERRED to the
            // warp's walk above -- it pops one entry per cycle, holding the
            // JOIN N-1 extra cycles, and on the final pop clears the shadow
            // (a merge) or loads the redirect slot (a merge-then-switch).
            // N<=1 completes here immediately, bit-identical to a single-pop
            // resolve. JOIN is not a predicted-direction branch: it never
            // touches the branch predictor or branch_predictions.
            //
            // The three JOIN Stats counters (join_switches/join_merges/
            // join_nops) are unconditional -- they partition every JOIN
            // resolve by outcome regardless of whether a branch_tracker_ is
            // wired (unit tests may omit it); only the shadow-clearing
            // note_resolved_correctly() call stays gated on branch_tracker_,
            // matching the pre-existing behavior for that call.
            //
            // Freeze dedup: this whole block is gated on !repeat_evaluation, so
            // join_merges++ and the arm fire exactly once even when a freeze
            // holds opcoll and re-presents the same JOIN next cycle. The arm
            // commits UNCONDITIONALLY (see commit()), so a freeze coinciding
            // with the first resolve cycle does not drop it; and the walk
            // advance above is gated on the same freeze sample, so the deferred
            // completion also fires exactly once. This mirrors how a
            // single-cycle branch/merge's side effects already survive a
            // freeze.
            // The spent run this JOIN popped (spec sec 2.6). N>=2 models the
            // RAM stack's N sequential pops: the resolve cycle takes the
            // first and the warp's walk owes N-1 more, one per unfrozen
            // cycle. Walks are per warp, so a second multi-merge resolving
            // while another warp walks is charged its own full run.
            const uint32_t n = in.trace.join_entries_drained;
            if (div == DivergenceOutcome::JOIN_SWITCH) {
                stats_.branch_flushes++;
                stats_.join_switches++;
                if (n >= 2) {
                    // Merge-then-switch through a run of two or more: the
                    // switch's redirect leaves the stack's registered slot
                    // after the walk's final pop, not this cycle.
                    walk_left[in.warp_id] = n - 1;
                    walk_switch[in.warp_id] = true;
                    walk_pc[in.warp_id] = in.trace.div_next_pc;  // parked group other_pc
                } else {
                    RedirectRequest req;
                    req.valid = true;
                    req.warp_id = in.warp_id;
                    req.target_pc = in.trace.div_next_pc;  // parked group other_pc
                    next_redirect_.drive(req);
                }
            } else if (div == DivergenceOutcome::JOIN_MERGE) {
                stats_.join_merges++;
                if (n >= 2) {
                    // DEFER the shadow-clear to the walk's final pop.
                    walk_left[in.warp_id] = n - 1;
                    walk_switch[in.warp_id] = false;
                } else if (branch_tracker_) {
                    branch_tracker_->note_resolved_correctly(in.warp_id);
                }
            } else {  // JOIN_NOP
                stats_.join_nops++;
                if (branch_tracker_) {
                    branch_tracker_->note_resolved_correctly(in.warp_id);
                }
            }
        }
    }

    // ---- the redirect slots: present behind the ALU's own claim -------------
    // The single redirect channel (spec sec 2.6/4.2): this cycle's resolve
    // redirect claims it; otherwise the lowest-indexed COMMITTED pending slot
    // goes out (a slot loaded this cycle presents from the next). The grant
    // is not freeze-gated -- the front end that registers it is outside the
    // freeze domain, and the ALU's own claim already fires on a first-
    // presentation frozen cycle. A slot not granted simply holds, its warp's
    // shadow with it.
    if (!next_redirect_.value().valid) {
        for (uint32_t w = 0; w < MAX_WARPS; ++w) {
            if (!slot_valid_.current()[w]) continue;
            RedirectRequest req;
            req.valid = true;
            req.warp_id = w;
            req.target_pc = slot_pc_.current()[w];
            next_redirect_.drive(req);
            slot_valid[w] = false;
            break;
        }
    }
    walk_left_.set_next(walk_left);
    walk_switch_.set_next(walk_switch);
    walk_pc_.set_next(walk_pc);
    slot_valid_.set_next(slot_valid);
    slot_pc_.set_next(slot_pc);

    // The accept wire is single-tick: clear it so the next tick's staging
    // reflects that tick's accept (or its absence).
    accepted_this_tick_.reset();
}

void ALUUnit::commit() {
    // The drain-walk and redirect-slot Regs commit UNCONDITIONALLY -- ahead of
    // the freeze self-gate below and NOT via commit_all(). A walk's advance is
    // gated on the freeze sample inside evaluate() (so it holds on a frozen
    // cycle), but the Regs must latch every cycle so the first-cycle arm
    // survives a freeze that lands on the JOIN's resolve cycle, and so a
    // slot's grant (ungated, like the front end that consumes it) retires on
    // the cycle it goes out; routing them through the gated commit_all() would
    // drop the staged arm and hang the warp. On a held (frozen) cycle
    // evaluate() re-stages current_ -> next_ unchanged, so this unconditional
    // flip is idempotent.
    walk_left_.commit();
    walk_switch_.commit();
    walk_pc_.commit();
    slot_valid_.commit();
    slot_pc_.commit();

    // Freeze self-gate, reading the sample evaluate() took at the top of this
    // same tick -- never the arbiter directly, so this stage's commit is
    // order-independent of the arbiter's. On a frozen cycle this stage holds:
    // no commit_all() flip (result rank AND skid rank both hold), no Stats
    // increment — so the cycle re-evaluates identically next tick. evaluate()
    // ran unconditionally and is re-runnable. The once-per-branch dedup of
    // side-effects in evaluate() reads the arbiter's REGISTERED
    // was_frozen_last_cycle rank, so a frozen cycle correctly identifies the
    // next cycle's evaluate as a repeat. flush() (panic) is NOT gated by the
    // freeze and is handled separately by the panic cascade.
    if (frozen_this_cycle_.value()) {
        return;
    }

    // Counting Stats at commit() (which a frozen cycle skips) means a
    // re-evaluated cycle is not double-counted.
    if (processed_this_cycle_.value()) {
        stats_.alu_stats.busy_cycles++;
        stats_.alu_stats.instructions++;
    }
    processed_this_cycle_.reset();

    // The redirect is a COMBINATIONAL-backward transient — no committed slot,
    // no flip. evaluate() resets and re-asserts it each cycle; the frontend
    // reads it the same cycle (back-to-front sweep).
    commit_all();
}

void ALUUnit::reset() {
    reset_all();
    next_redirect_.reset();
    redirect_override_.reset();
    accepted_this_tick_.reset();
    processed_this_cycle_.reset();
    frozen_this_cycle_.reset();
    // Not enrolled in register_state, so reset explicitly (matches the
    // unconditional commit in commit()).
    walk_left_.reset();
    walk_switch_.reset();
    walk_pc_.reset();
    slot_valid_.reset();
    slot_pc_.reset();
}

bool ALUUnit::branch_mispredicted(const DispatchInput& input) {
    if (!input.trace.is_branch) {
        return false;
    }

    const uint32_t predicted_next_pc = input.prediction.predicted_taken
        ? input.prediction.predicted_target
        : (input.pc + 4);
    const uint32_t actual_next_pc = input.trace.branch_taken
        ? input.trace.branch_target
        : (input.pc + 4);

    return predicted_next_pc != actual_next_pc;
}

const WritebackEntry& ALUUnit::selected_face() const {
    // Spec sec 4.7: the skid rank is presented while the arbiter's REGISTERED
    // writeback stall is high, the result rank while it is low. A stale skid
    // copy is never presented — consuming the result rank at cycle w implies
    // no LDST source took the port at w, so the equation is false at w and the
    // freeze is low at w+1.
    return (wb_arbiter_ != nullptr &&
            wb_arbiter_->current_writeback_stalled())
               ? skid_buffer_.current()
               : result_buffer_.current();
}

bool ALUUnit::current_has_result() const {
    // REGISTERED unit->arbiter edge. The arbiter reads this one cycle after
    // the unit produced the result — committed state, resolved to the selected
    // face.
    return selected_face().valid;
}

WritebackEntry ALUUnit::consume_result() {
    // Pure read. Returns the committed entry on the selected face and mutates
    // nothing. A consumed result clears naturally — the unfrozen commit() lets
    // evaluate() overwrite the staged result rank fresh; a preempted result
    // moves to the skid rank on that same edge and is presented from there
    // while the freeze is high.
    return selected_face();
}

} // namespace gpu_sim
