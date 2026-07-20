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
    // Writeback-stall self-gate. On a stalled cycle this stage holds — the
    // countdown is decremented at most once per non-stalled cycle.
    if (wb_arbiter_ != nullptr && wb_arbiter_->next_writeback_stall()) {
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

    commit_all();
}

bool SfuUnit::current_has_result() const {
    // REGISTERED unit->arbiter edge — committed state.
    return result_buffer_.current().valid;
}

WritebackEntry SfuUnit::consume_result() {
    // Pure read — mutates nothing.
    return result_buffer_.current();
}

} // namespace gpu_sim
