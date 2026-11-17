#include "gpu_sim/timing/sfu_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

void SfuUnit::accept(const DispatchInput& input, uint64_t cycle) {
    busy_.set_next(true);
    cycles_remaining_.set_next(occupancy_);
    WritebackEntry& pr = pending_result_.next_mut();
    // A write to x0 reserved no writeback slot at issue, so it presents no result.
    pr.valid = input.decoded.has_rd && input.decoded.rd != 0;
    pr.warp_id = input.warp_id;
    pr.dest_reg = input.decoded.rd;
    pr.values = input.trace.results;
    pr.source_unit = ExecUnit::SFU;
    pr.pc = input.pc;
    pr.raw_instruction = input.decoded.raw;
    pr.issue_cycle = cycle;
    pr.active_mask = input.trace.active_mask;
    accepted_this_cycle_.drive(true);
    accepted_func_id_.drive(func_id_of(input.decoded));
}

void SfuUnit::evaluate() {
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    // REGISTERED opcoll->unit edge (pull model).
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::SFU) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    result_buffer_.set_next(WritebackEntry{});
    skid_buffer_.set_next(result_buffer_.current());
    // Sampled before the body may clear busy_.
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
    // A frozen cycle holds the countdown and both ranks and counts nothing.
    if (frozen_this_cycle_.value()) {
        return;
    }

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
    return (wb_arbiter_ != nullptr &&
            wb_arbiter_->current_writeback_stalled())
               ? skid_buffer_.current()
               : result_buffer_.current();
}

bool SfuUnit::current_has_result() const {
    return selected_face().valid;
}

WritebackEntry SfuUnit::consume_result() {
    return selected_face();
}

} // namespace gpu_sim
