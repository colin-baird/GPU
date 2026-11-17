#include "gpu_sim/timing/multiply_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

void MultiplyUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // The pushed entry is visible to this cycle's evaluate() through pipeline_.next().
    PipelineEntry entry;
    // A write to x0 reserved no writeback slot at issue, so it presents no result; an
    // unscheduled result could collide with a scheduled one (count_fixed_with_result() <= 1).
    const bool writes_back = input.decoded.has_rd && input.decoded.rd != 0;
    entry.wb.valid = writes_back;
    entry.wb.warp_id = input.warp_id;
    entry.wb.values = input.trace.results;
    entry.wb.source_unit = ExecUnit::MULTIPLY;
    entry.wb.pc = input.pc;
    entry.wb.raw_instruction = input.decoded.raw;
    entry.wb.issue_cycle = cycle;
    entry.wb.active_mask = input.trace.active_mask;
    entry.wb.dest_reg = input.decoded.rd;
    // The last lane-group enters the pipeline (drain_groups_ - 1) cycles after accept.
    entry.cycles_remaining = pipeline_stages_ + (drain_groups_ - 1);
    pipeline_.next_mut().push_back(entry);
    accepted_this_cycle_.drive(true);
}

void MultiplyUnit::evaluate() {
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    // REGISTERED opcoll->unit edge (pull model).
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::MULTIPLY) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // pipeline_.next() holds the committed entries plus any accepted this cycle.
    auto& staged_pipeline = pipeline_.next_mut();
    busy_this_cycle_.drive(!staged_pipeline.empty());

    // No head-blocked hold: the writeback bitmap guarantees the prior result was consumed or,
    // if load-preempted, moves to the skid rank on this edge, so a ready head always pops.
    result_buffer_.set_next(WritebackEntry{});

    skid_buffer_.set_next(result_buffer_.current());

    for (auto& entry : staged_pipeline) {
        if (entry.cycles_remaining > 0) {
            entry.cycles_remaining--;
        }
    }

    if (!staged_pipeline.empty() && staged_pipeline.front().cycles_remaining == 0) {
        result_buffer_.set_next(staged_pipeline.front().wb);
        staged_pipeline.pop_front();
    }
}

void MultiplyUnit::commit() {
    // A frozen cycle holds the pipeline and both ranks and counts nothing.
    if (frozen_this_cycle_.value()) {
        return;
    }

    if (busy_this_cycle_.value()) {
        stats_.mul_stats.busy_cycles++;
    }
    if (accepted_this_cycle_.value()) {
        stats_.mul_stats.instructions++;
    }
    // Reset here, not at the top of evaluate(): a test may call accept() before evaluate().
    busy_this_cycle_.reset();
    accepted_this_cycle_.reset();
    frozen_this_cycle_.reset();

    commit_all();
}

const WritebackEntry& MultiplyUnit::selected_face() const {
    return (wb_arbiter_ != nullptr &&
            wb_arbiter_->current_writeback_stalled())
               ? skid_buffer_.current()
               : result_buffer_.current();
}

bool MultiplyUnit::current_has_result() const {
    return selected_face().valid;
}

WritebackEntry MultiplyUnit::consume_result() {
    // Pure read: the next unfrozen commit() overwrites the result rank, and a preempted result
    // moves to the skid rank on that same edge.
    return selected_face();
}

std::vector<uint32_t> MultiplyUnit::active_warps() const {
    std::vector<uint32_t> warps;
    const auto& committed = pipeline_.current();
    warps.reserve(committed.size());
    for (const auto& entry : committed) {
        warps.push_back(entry.wb.warp_id);
    }
    return warps;
}

std::vector<MultiplyUnit::PipelineSnapshot> MultiplyUnit::pipeline_snapshot() const {
    std::vector<PipelineSnapshot> snapshot;
    const auto& committed = pipeline_.current();
    snapshot.reserve(committed.size());
    for (const auto& entry : committed) {
        PipelineSnapshot item;
        item.warp_id = entry.wb.warp_id;
        item.pc = entry.wb.pc;
        item.raw_instruction = entry.wb.raw_instruction;
        item.dest_reg = entry.wb.dest_reg;
        snapshot.push_back(item);
    }
    return snapshot;
}

} // namespace gpu_sim
