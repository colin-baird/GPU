#include "gpu_sim/timing/sfu_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

void SfuUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // Writes only into the staged slot.
    busy_.set_next(true);
    cycles_remaining_.set_next(occupancy_);
    WritebackEntry& pr = pending_result_.next_mut();
    // An SFU op to x0 (rd==0) reserves no writeback slot at issue, so it must
    // not present a result to the arbiter (an unscheduled writeback can collide
    // with a genuine bitmap-scheduled one). The SFU never writes the accumulator
    // file. Mirrors the ALU/MUL x0 guard.
    pr.valid = input.decoded.has_rd && input.decoded.rd != 0;
    pr.warp_id = input.warp_id;
    pr.dest_reg = input.decoded.rd;
    pr.values = input.trace.results;
    pr.source_unit = ExecUnit::SFU;
    pr.pc = input.pc;
    pr.raw_instruction = input.decoded.raw;
    pr.issue_cycle = cycle;
    // Per-lane active mask this op executed under (spec sec 2.6/4.7);
    // observability-only, full mask on uniform code.
    pr.active_mask = input.trace.active_mask;
    // sfu_stats.instructions / per-function counts are incremented in commit()
    // (gated on accepted_this_cycle_), not here.
    accepted_this_cycle_.drive(true);
    accepted_func_id_.drive(func_id_of(input.decoded));
}

void SfuUnit::evaluate() {
    // Sample the arbiter's REGISTERED writeback stall ONCE, at the top of the
    // cycle (spec sec 4.7); commit() self-gates on this sample rather than
    // reading the arbiter, so this stage's commit is order-independent.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    // REGISTERED opcoll->unit edge via the pull model.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::SFU) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // Operates on the staged slots (seeded equal to current_* by seed_next()
    // at the top of the tick, possibly updated by accept() earlier this tick).
    // The result buffer is a plain double-buffered pipeline register —
    // assign it fresh every cycle.
    result_buffer_.set_next(WritebackEntry{});
    // The skid rank captures what the overwrite above would otherwise discard
    // (spec sec 4.7). Staged UNCONDITIONALLY, invalid entries included: that is
    // what keeps a consumed entry from being re-presented as a stale skid on a
    // later frozen cycle. The freeze-gated commit() holds it in lockstep with
    // the result rank, so it advances exactly on unfrozen edges.
    skid_buffer_.set_next(result_buffer_.current());
    // Capture the per-cycle busy flag before the body may clear next_busy_;
    // sfu_stats.busy_cycles is incremented at commit().
    busy_this_cycle_.drive(busy_.next());
    if (busy_.next()) {
        cycles_remaining_.next_mut()--;
        if (cycles_remaining_.next() == 0) {
            result_buffer_.set_next(pending_result_.next());
            busy_.set_next(false);
        }
    }
}

void SfuUnit::commit() {
    // Freeze self-gate, reading the sample evaluate() took at the top of this
    // same tick. On a frozen cycle this stage holds — the countdown is
    // decremented at most once per unfrozen cycle, and both writeback ranks
    // hold.
    if (frozen_this_cycle_.value()) {
        return;
    }

    // Both per-cycle flags are consumed and cleared at commit() so a
    // commit() not preceded by an evaluate() never re-counts a stale flag.
    if (busy_this_cycle_.value()) {
        stats_.sfu_stats.busy_cycles++;
    }
    if (accepted_this_cycle_.value()) {
        stats_.sfu_stats.instructions++;
        uint8_t fid = accepted_func_id_.value();
        if (fid < stats_.sfu_stats.func_instructions.size()) {
            stats_.sfu_stats.func_instructions[fid]++;
        }
    }
    busy_this_cycle_.reset();
    accepted_this_cycle_.reset();
    accepted_func_id_.reset();
    frozen_this_cycle_.reset();

    commit_all();
}

const WritebackEntry& SfuUnit::selected_face() const {
    // Spec sec 4.7: the skid rank is presented while the arbiter's REGISTERED
    // writeback stall is high, the result rank while it is low.
    return (wb_arbiter_ != nullptr &&
            wb_arbiter_->current_writeback_stalled())
               ? skid_buffer_.current()
               : result_buffer_.current();
}

bool SfuUnit::current_has_result() const {
    // REGISTERED unit->arbiter edge — committed state on the selected face.
    return selected_face().valid;
}

WritebackEntry SfuUnit::consume_result() {
    // Pure read of the selected face — mutates nothing.
    return selected_face();
}

} // namespace gpu_sim
