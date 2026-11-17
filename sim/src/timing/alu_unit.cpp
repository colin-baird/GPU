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

    // At most one result per cycle: empty unless the EX3 op overwrites it below.
    result_buffer_.set_next(WritebackEntry{});

    skid_buffer_.set_next(result_buffer_.current());

    // ---- pipe advance ------------------------------------------------------
    // A frozen cycle's gated commit() drops these stagings, so the whole pipe holds, like the
    // RTL's !wb_stall_q rank gates.
    ex0_valid_.set_next(accepted_this_tick_.value());
    ex1_valid_.set_next(ex0_valid_.current());
    ex1_input_.set_next(ex0_input_.current());
    ex1_cycle_.set_next(ex0_cycle_.current());
    ex2_valid_.set_next(ex1_valid_.current());
    ex2_input_.set_next(ex1_input_.current());
    ex2_cycle_.set_next(ex1_cycle_.current());

    // Reset every evaluate(), so a frozen re-run or a cycle without a mispredict asserts nothing.
    next_redirect_.reset();
    if (redirect_override_) {
        next_redirect_.drive(*redirect_override_);
    }

    processed_this_cycle_.drive(ex2_valid_.current());

    const bool frozen = frozen_this_cycle_.value();

    // ---- drain walks: advance (spec §2.6, §4.2) -----------------------------
    // Each walking warp pops one entry per unfrozen cycle. A warp whose JOIN resolves in EX3
    // this cycle cannot be walking, since its shadow spans the walk.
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
            // Final pop: a switch loads the redirect slot (the shadow holds until the front
            // end applies it); a merge clears the shadow.
            if (walk_switch[w]) {
                slot_valid[w] = true;
                slot_pc[w] = walk_pc[w];
            } else if (branch_tracker_ != nullptr) {
                branch_tracker_->note_resolved_correctly(w);
            }
        }
    }

    // EX3: resolve and write back the op in ex2_*.
    if (ex2_valid_.current()) {
        const DispatchInput& in = ex2_input_.current();
        // Only a GPRF writeback (rd != x0, JAL/JALR included) presents a result: anything else
        // reserved no slot at issue and could collide with a scheduled writeback (the
        // count_fixed_with_result() <= 1 assert). Branch resolution runs regardless.
        const bool writes_back = in.decoded.has_rd && in.decoded.rd != 0;
        WritebackEntry& rb = result_buffer_.next_mut();
        rb.valid = writes_back;
        rb.dest_reg = in.decoded.rd;
        rb.warp_id = in.warp_id;
        rb.values = in.trace.results;
        rb.source_unit = ExecUnit::ALU;
        rb.pc = in.pc;
        rb.raw_instruction = in.decoded.raw;
        rb.issue_cycle = ex2_cycle_.current();
        rb.active_mask = in.trace.active_mask;
        // Resolution re-runs each frozen cycle; its effects fire only on the first
        // presentation. With no arbiter every evaluation fires.
        const bool repeat_evaluation =
            (wb_arbiter_ != nullptr) &&
            wb_arbiter_->current_was_frozen_last_cycle();

        const DivergenceOutcome div = in.trace.div_outcome;

        // SETRPC (is_branch false, div_outcome NONE) takes neither arm; the scheduler counts
        // setrpc_issued.
        if (in.trace.is_branch && !repeat_evaluation) {
            // A divergent branch (DIVERGE_PUSH) always flushes to the fall-through PC: the
            // functional model narrowed the mask, so the full-mask fall-through fetch is stale
            // (spec §2.6, §4.2).
            const bool diverged = (div == DivergenceOutcome::DIVERGE_PUSH);
            // A strict subset of branch_flushes.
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
            // A DIVERGE_PUSH direction is forced, not resolved, so it does not train the
            // predictor; it still counts in branch_predictions.
            if (branch_predictor_ && !diverged) {
                branch_predictor_->update(in.pc, in.decoded, in.prediction,
                                          in.trace.branch_taken,
                                          in.trace.branch_target);
            }
            if (flush) {
                RedirectRequest req;
                req.valid = true;
                req.warp_id = in.warp_id;
                req.target_pc = actual_target;
                next_redirect_.drive(req);
                // A divergence flush credits branch_flushes but never branch_mispredictions: a
                // divergent branch runs both directions, so only a uniform branch mispredicts
                // (spec §4.2).
                if (direction_mispredict && !diverged) {
                    stats_.branch_mispredictions++;
                }
                stats_.branch_flushes++;
            } else if (branch_tracker_) {
                // Correct prediction: clear the in-flight bit.
                branch_tracker_->note_resolved_correctly(in.warp_id);
            }
        } else if (!repeat_evaluation &&
                   (div == DivergenceOutcome::JOIN_SWITCH ||
                    div == DivergenceOutcome::JOIN_MERGE ||
                    div == DivergenceOutcome::JOIN_NOP)) {
            // JOIN (spec §2.6, §4.2) entered the branch shadow at issue. JOIN_SWITCH redirects
            // to the parked group like a mispredicted branch (FetchStage::apply_redirect clears
            // the shadow); JOIN_MERGE and JOIN_NOP clear it here. For a spent run of N >= 2 the
            // outcome counts now and completion defers to the warp's walk. The JOIN counters
            // are unconditional; only the shadow clear needs branch_tracker_. JOIN never
            // touches the predictor.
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

    // ---- redirect slots --------------------------------------------------------
    // One redirect channel (spec §2.6, §4.2): this cycle's resolve redirect has it, else the
    // lowest committed pending slot goes out. Not freeze-gated, since the front end is outside
    // the freeze domain. An ungranted slot holds, and its warp's shadow with it.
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

    accepted_this_tick_.reset();
}

void ALUUnit::commit() {
    // Committed every cycle, ahead of the freeze gate: the walk advance gates itself in
    // evaluate(), while an arm or a slot grant must land even on a frozen cycle.
    walk_left_.commit();
    walk_switch_.commit();
    walk_pc_.commit();
    slot_valid_.commit();
    slot_pc_.commit();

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
