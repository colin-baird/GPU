#include "gpu_sim/timing/alu_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

void ALUUnit::accept(const DispatchInput& input, uint64_t cycle) {
    accepted_this_tick_.drive(true);
    ex0_input_.set_next(input);
    ex0_cycle_.set_next(cycle);
}

void ALUUnit::evaluate() {
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    // REGISTERED opcoll->unit edge (pull model). The scheduler's gating guarantees the unit can
    // accept what targets it.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::ALU) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    advance_pipe();

    // Reset every evaluate(), so a frozen re-run or a cycle without a mispredict asserts nothing.
    next_redirect_.reset();
    if (redirect_override_) {
        next_redirect_.drive(*redirect_override_);
    }

    processed_this_cycle_.drive(ex2_valid_.current());

    WalkState walks{walk_left_.current(), walk_switch_.current(), walk_pc_.current(),
                    slot_valid_.current(), slot_pc_.current()};
    if (!frozen_this_cycle_.value()) {
        advance_walks(walks);
    }

    // EX3: resolve and write back the op in ex2_*.
    if (ex2_valid_.current()) {
        const DispatchInput& in = ex2_input_.current();
        // Branch resolution runs whether or not the op presents a result.
        result_buffer_.set_next(make_writeback_entry(in, ExecUnit::ALU, ex2_cycle_.current()));
        // Resolution re-runs each frozen cycle; its effects fire only on the first
        // presentation. With no arbiter every evaluation fires.
        const bool repeat_evaluation =
            (wb_arbiter_ != nullptr) &&
            wb_arbiter_->current_was_frozen_last_cycle();
        if (!repeat_evaluation) {
            // SETRPC (is_branch false, div_outcome NONE) takes neither path; the scheduler
            // counts setrpc_issued.
            if (in.trace.is_branch) {
                resolve_branch(in);
            } else {
                resolve_join(in, walks);
            }
        }
    }

    present_redirect_slot(walks);
    walk_left_.set_next(walks.left);
    walk_switch_.set_next(walks.is_switch);
    walk_pc_.set_next(walks.pc);
    slot_valid_.set_next(walks.slot_valid);
    slot_pc_.set_next(walks.slot_pc);

    accepted_this_tick_.reset();
}

void ALUUnit::advance_pipe() {
    // At most one result per cycle: empty unless the EX3 op overwrites it.
    result_buffer_.set_next(WritebackEntry{});
    skid_buffer_.set_next(result_buffer_.current());

    // A frozen cycle's gated commit() drops these stagings, so the whole pipe holds, like the
    // RTL's !wb_stall_q rank gates. A payload moves only behind a valid op; an invalid rank's
    // payload is never read.
    ex0_valid_.set_next(accepted_this_tick_.value());
    ex1_valid_.set_next(ex0_valid_.current());
    if (ex0_valid_.current()) {
        ex1_input_.set_next(ex0_input_.current());
        ex1_cycle_.set_next(ex0_cycle_.current());
    }
    ex2_valid_.set_next(ex1_valid_.current());
    if (ex1_valid_.current()) {
        ex2_input_.set_next(ex1_input_.current());
        ex2_cycle_.set_next(ex1_cycle_.current());
    }
}

void ALUUnit::advance_walks(WalkState& walks) {
    // Each walking warp pops one entry per unfrozen cycle (spec §2.6, §4.2). A warp whose JOIN
    // resolves in EX3 this cycle cannot be walking, since its shadow spans the walk.
    for (uint32_t w = 0; w < MAX_WARPS; ++w) {
        if (walks.left[w] == 0) continue;
        --walks.left[w];
        if (walks.left[w] != 0) continue;
        // Final pop: a switch loads the redirect slot (the shadow holds until the front end
        // applies it); a merge clears the shadow.
        if (walks.is_switch[w]) {
            walks.slot_valid[w] = true;
            walks.slot_pc[w] = walks.pc[w];
        } else if (branch_tracker_ != nullptr) {
            branch_tracker_->note_resolved_correctly(w);
        }
    }
}

void ALUUnit::resolve_branch(const DispatchInput& in) {
    ResolveCounts counts;
    // A divergent branch (DIVERGE_PUSH) always flushes to the fall-through PC: the functional
    // model narrowed the mask, so the full-mask fall-through fetch is stale (spec §2.6, §4.2).
    const bool diverged = (in.trace.div_outcome == DivergenceOutcome::DIVERGE_PUSH);
    // A strict subset of branch_flushes.
    counts.divergent_branches = diverged;
    const bool direction_mispredict = branch_mispredicted(in);
    const bool flush = diverged || direction_mispredict;
    const uint32_t actual_target = diverged
        ? in.trace.div_next_pc  // fall-through (pc + 4)
        : (in.trace.branch_taken ? in.trace.branch_target
                                 : (in.pc + 4));
    counts.branch_predictions = 1;
    // A DIVERGE_PUSH direction is forced, not resolved, so it does not train the predictor; it
    // still counts in branch_predictions.
    if (branch_predictor_ && !diverged) {
        branch_predictor_->update(in.pc, in.decoded, in.prediction,
                                  in.trace.branch_taken,
                                  in.trace.branch_target);
    }
    if (flush) {
        drive_redirect(in.warp_id, actual_target);
        // A divergence flush credits branch_flushes but never branch_mispredictions: a
        // divergent branch runs both directions, so only a uniform branch mispredicts
        // (spec §4.2).
        counts.branch_mispredictions = direction_mispredict && !diverged;
        counts.branch_flushes = 1;
    } else if (branch_tracker_) {
        // Correct prediction: clear the in-flight bit.
        branch_tracker_->note_resolved_correctly(in.warp_id);
    }
    resolve_counts_.drive(counts);
}

void ALUUnit::resolve_join(const DispatchInput& in, WalkState& walks) {
    // JOIN (spec §2.6, §4.2) entered the branch shadow at issue. JOIN_SWITCH redirects to the
    // parked group like a mispredicted branch (FetchStage::apply_redirect clears the shadow);
    // JOIN_MERGE and JOIN_NOP clear it here. For a spent run of N >= 2 the outcome counts now
    // and completion defers to the warp's walk. The JOIN counters are unconditional; only the
    // shadow clear needs branch_tracker_. JOIN never touches the predictor.
    const DivergenceOutcome div = in.trace.div_outcome;
    const uint32_t w = in.warp_id;
    const uint32_t n = in.trace.join_entries_drained;
    ResolveCounts counts;
    if (div == DivergenceOutcome::JOIN_SWITCH) {
        counts.branch_flushes = 1;
        counts.join_switches = 1;
        if (n >= 2) {
            // Merge-then-switch through a run of two or more: the switch's redirect leaves
            // the stack's registered slot after the walk's final pop, not this cycle.
            walks.left[w] = n - 1;
            walks.is_switch[w] = true;
            walks.pc[w] = in.trace.div_next_pc;  // parked group other_pc
        } else {
            drive_redirect(w, in.trace.div_next_pc);  // parked group other_pc
        }
    } else if (div == DivergenceOutcome::JOIN_MERGE) {
        counts.join_merges = 1;
        if (n >= 2) {
            // DEFER the shadow-clear to the walk's final pop.
            walks.left[w] = n - 1;
            walks.is_switch[w] = false;
        } else if (branch_tracker_) {
            branch_tracker_->note_resolved_correctly(w);
        }
    } else if (div == DivergenceOutcome::JOIN_NOP) {
        counts.join_nops = 1;
        if (branch_tracker_) {
            branch_tracker_->note_resolved_correctly(w);
        }
    }
    resolve_counts_.drive(counts);
}

void ALUUnit::present_redirect_slot(WalkState& walks) {
    // One redirect channel (spec §2.6, §4.2): this cycle's resolve redirect has it, else the
    // lowest committed pending slot goes out. Not freeze-gated, since the front end is outside
    // the freeze domain. An ungranted slot holds, and its warp's shadow with it.
    if (next_redirect_.value().valid) return;
    for (uint32_t w = 0; w < MAX_WARPS; ++w) {
        if (!slot_valid_.current()[w]) continue;
        drive_redirect(w, slot_pc_.current()[w]);
        walks.slot_valid[w] = false;
        return;
    }
}

void ALUUnit::drive_redirect(uint32_t warp_id, uint32_t target_pc) {
    next_redirect_.drive(RedirectRequest{true, warp_id, target_pc});
}

void ALUUnit::commit() {
    // Applied every cycle, ahead of the freeze gate: the walk advance gates itself in
    // evaluate(), while an arm, a slot grant or a resolve count must land even on a frozen
    // cycle.
    walk_left_.commit();
    walk_switch_.commit();
    walk_pc_.commit();
    slot_valid_.commit();
    slot_pc_.commit();
    const ResolveCounts& counts = resolve_counts_.value();
    stats_.divergent_branches += counts.divergent_branches;
    stats_.branch_predictions += counts.branch_predictions;
    stats_.branch_mispredictions += counts.branch_mispredictions;
    stats_.branch_flushes += counts.branch_flushes;
    stats_.join_switches += counts.join_switches;
    stats_.join_merges += counts.join_merges;
    stats_.join_nops += counts.join_nops;
    resolve_counts_.reset();

    // A frozen cycle holds both ranks and counts nothing, so it re-evaluates identically.
    if (frozen_this_cycle_.value()) {
        return;
    }

    if (processed_this_cycle_.value()) {
        stats_.alu_stats.busy_cycles++;
        stats_.alu_stats.instructions++;
    }
    processed_this_cycle_.reset();

    commit_all();
}

void ALUUnit::reset() {
    reset_all();
    next_redirect_.reset();
    redirect_override_.reset();
    resolve_counts_.reset();
    accepted_this_tick_.reset();
    processed_this_cycle_.reset();
    frozen_this_cycle_.reset();
    // Not enrolled in register_state.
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
    // A stale skid copy is never presented: consuming the result rank at cycle w means no LDST
    // source took the port at w, so the freeze is low at w+1 (spec §4.7).
    return (wb_arbiter_ != nullptr &&
            wb_arbiter_->current_writeback_stalled())
               ? skid_buffer_.current()
               : result_buffer_.current();
}

bool ALUUnit::current_has_result() const {
    return selected_face().valid;
}

WritebackEntry ALUUnit::consume_result() {
    // Pure read: the next unfrozen commit() overwrites the result rank, and a preempted result
    // moves to the skid rank on that same edge.
    return selected_face();
}

} // namespace gpu_sim
