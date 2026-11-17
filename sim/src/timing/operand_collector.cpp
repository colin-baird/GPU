#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/issue_boundary_trace.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

void OperandCollector::accept(const IssueOutput& issue) {
    busy_.set_next(true);
    instr_.set_next(issue);
}

void OperandCollector::evaluate() {
    // Sampled ahead of the idle early return below.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    output_.set_next(std::nullopt);

    // REGISTERED scheduler->opcoll edge (pull model). busy_.next() holds the seeded committed
    // value, which is never true, so the guard never blocks.
    if (scheduler_ != nullptr && !busy_.next()) {
        const auto& issued = scheduler_->current_output();
        if (issued) {
            accept(*issued);
        }
    }

    busy_this_cycle_.drive(busy_.next());
    if (!busy_.next()) return;

    // Single-cycle gather (spec §4.4): the slot is free again next cycle.
    DispatchInput out;
    out.decoded = instr_.next().decoded;
    out.trace = instr_.next().trace;
    out.warp_id = instr_.next().warp_id;
    out.pc = instr_.next().pc;
    out.prediction = instr_.next().prediction;
    out.smem_wb_deadline = instr_.next().smem_wb_deadline;
    output_.set_next(out);
    busy_.set_next(false);
}

void OperandCollector::commit() {
    // A frozen cycle holds output_, so the downstream units pull the same op again
    // (spec §4.7).
    if (frozen_this_cycle_.value()) {
        return;
    }

    if (busy_this_cycle_.value()) {
        stats_.operand_collector_busy_cycles++;
        // ISSUE boundary record (resources/trace_and_perf_counters.md §4.8) with the two
        // resolved GPRF read addresses, staged past the freeze gate so it is not recorded twice.
        if (boundary_trace_ != nullptr) {
            const IssueOutput& issue = instr_.next();
            boundary_trace_->stage_issue(
                issue.warp_id, issue.pc, issue.decoded.target_unit,
                issue.decoded.has_rd, issue.decoded.rd, issue.decoded.rs1,
                issue.decoded.rs2, issue.trace.active_mask);
        }
    }

    commit_all();
}

void OperandCollector::reset() {
    reset_all();
    busy_this_cycle_.reset();
    frozen_this_cycle_.reset();
}

void OperandCollector::flush() {
    reset();
}

} // namespace gpu_sim
