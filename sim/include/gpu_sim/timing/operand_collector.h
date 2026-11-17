#pragma once

#include "gpu_sim/timing/pipeline_stage.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/warp_scheduler.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/stats.h"
#include <optional>

namespace gpu_sim {

class WritebackArbiter;
class IssueBoundaryTraceWriter;

// The issued op as the operand collector hands it to the execution units.
struct DispatchInput {
    DecodedInstruction decoded;
    TraceEvent trace;
    uint32_t warp_id;
    uint32_t pc;
    BranchPrediction prediction;
    // SHLD reserved-writeback deadline (logical cycles; 0 = unreserved),
    // carried unchanged from IssueOutput to the LdSt unit's addr-gen entry.
    uint64_t smem_wb_deadline = 0;
};

// Operand collection stage (spec §4.4), mirroring rtl/core/opcol.sv: a single slot whose
// gather completes in the cycle it accepts, so busy_ never commits true and the slot is free
// for every issue. It pulls the scheduler's committed output in evaluate() and presents
// output_ to the execution units the next cycle. It is in the writeback freeze domain
// (spec §4.7): commit() holds on a frozen cycle, so the held output is presented again. Peer
// pointers are null in unit tests, which drive accept() directly.
class OperandCollector : public PipelineStage, public RegisteredStage {
public:
    explicit OperandCollector(Stats& stats) : stats_(stats) {
        register_state(&busy_, &instr_, &output_);
    }

    // Committed busy_, for TimingModel::execution_units_drained() and post-commit observers.
    bool current_busy() const { return busy_.current(); }

    void seed_next() { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;

    // Panic flush, called by TimingModel::tick() when the panic signal goes active.
    void flush();

    // Stages the op; evaluate() gathers it in the same cycle. Public for unit tests.
    void accept(const IssueOutput& issue);

    void set_scheduler(WarpScheduler* scheduler) { scheduler_ = scheduler; }
    void set_writeback_arbiter(WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }

    // ISSUE records for the boundary capture (issue_boundary_trace.h); null unless capturing.
    // commit() stages one record per op accepted on an unfrozen cycle; the WritebackArbiter,
    // which shares the writer, owns the staging window.
    void set_boundary_trace(IssueBoundaryTraceWriter* trace) {
        boundary_trace_ = trace;
    }

    // REGISTERED opcoll->unit output; each unit pulls it in evaluate() and self-selects by
    // decoded.target_unit.
    const std::optional<DispatchInput>& current_output() const { return output_.current(); }

    // Post-commit views for build_cycle_snapshot() and record_cycle_trace().
    bool busy() const { return busy_.current(); }
    std::optional<uint32_t> resident_warp() const {
        if (!busy_.current()) return std::nullopt;
        return instr_.current().warp_id;
    }
    const IssueOutput* current_instruction() const {
        return busy_.current() ? &instr_.current() : nullptr;
    }

private:
    Stats& stats_;                       // config (back-pointer)

    // busy_ and instr_ hold the accepted op within its gather cycle. output_ is the registered
    // opcoll->unit slot, reassigned at the top of evaluate().
    Reg<bool> busy_;
    Reg<IssueOutput> instr_;
    Reg<std::optional<DispatchInput>> output_;

    // Counted into operand_collector_busy_cycles at an unfrozen commit().
    Wire<bool> busy_this_cycle_;
    // The arbiter's registered writeback stall, sampled once at the top of evaluate().
    Wire<bool> frozen_this_cycle_;

    WarpScheduler* scheduler_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    IssueBoundaryTraceWriter* boundary_trace_ = nullptr; // sim-instrumentation
};

} // namespace gpu_sim
