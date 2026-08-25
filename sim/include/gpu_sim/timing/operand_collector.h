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

class OperandCollector : public PipelineStage, public RegisteredStage {
public:
    explicit OperandCollector(Stats& stats) : stats_(stats) {
        register_state(&busy_, &instr_, &output_);
    }

    // Back-pressure discipline (REGISTERED + back-pressure direction):
    // current_busy() is a const accessor reading only committed
    // (busy_.current()) state.
    //
    // The WarpScheduler does not read this for issue gating — the operand
    // collector is a uniform single-cycle gather, so an accepted op always
    // drains the same cycle and the single slot is free for the next issue.
    // current_busy() is retained for the panic-drain query
    // (TimingModel::execution_units_drained) and post-commit observers
    // (pipeline_drained / trace_cycle / unit tests).
    bool current_busy() const { return busy_.current(); }

    // Explicit double-buffering via seed_all(). evaluate() unconditionally
    // re-stages output_ at its top (`output_.set_next(std::nullopt);`)
    // before any conditional write, so seeding output_ alongside the rest is
    // byte-identical.
    void seed_next() { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;

    // Panic flush hook. Called from TimingModel::tick() at the commit-phase
    // boundary when the panic signal becomes active. Delegates to reset().
    void flush();

    // Writes only into next_* slots. evaluate() runs afterward in the same
    // tick and consumes next_* (combinational forward inside this stage).
    // Public so isolated unit tests drive it directly.
    void accept(const IssueOutput& issue);

    // The opcoll pulls the scheduler's committed output in evaluate()
    // (REGISTERED scheduler->opcoll edge) and reads the arbiter's writeback
    // stall in commit(). Wired by TimingModel; null in isolated unit tests
    // (then accept() is driven directly and commit() never stalls).
    void set_scheduler(WarpScheduler* scheduler) { scheduler_ = scheduler; }
    void set_writeback_arbiter(WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }

    // ISSUE/WRITEBACK boundary capture (issue_boundary_trace.h). OBSERVATION
    // ONLY: null in ordinary runs; when wired, commit() stages one ISSUE
    // record for the op latched this cycle, past the stall gate so a frozen
    // cycle stages nothing. The staging window itself is owned by the
    // WritebackArbiter (sweep position #1), which shares the writer.
    void set_boundary_trace(IssueBoundaryTraceWriter* trace) {
        boundary_trace_ = trace;
    }

    // REGISTERED opcoll->unit output. current_output() returns the committed
    // slot; each execution unit pulls it at the top of its own evaluate()
    // and self-selects by decoded.target_unit. evaluate() continues to
    // write next_output_.
    const std::optional<DispatchInput>& current_output() const { return output_.current(); }

    // Read by build_cycle_snapshot() / record_cycle_trace(), which run after
    // every stage's commit(). They observe committed end-of-cycle state.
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

    // Every cross-cycle field is a Reg<T>. busy_ and instr_ latch the in-flight
    // op for the single gather cycle. With a uniform 1-cycle gather an accepted
    // op produces its output the same evaluate() and busy_ never carries
    // committed-true across a tick. output_ is the REGISTERED opcoll->unit slot:
    // evaluate() unconditionally re-stages it at the top
    // (`set_next(std::nullopt)`), so seeding it is byte-identical.
    Reg<bool> busy_;
    Reg<IssueOutput> instr_;
    Reg<std::optional<DispatchInput>> output_;

    // Per-cycle scratch flag as Wire<bool>. evaluate() drives the busy
    // condition; commit() reads .value() to increment
    // operand_collector_busy_cycles, so a re-evaluated frozen cycle does
    // not double-count.
    Wire<bool> busy_this_cycle_;
    // This cycle's sample of the arbiter's REGISTERED writeback stall, taken
    // ONCE at the top of evaluate() (spec sec 4.7); commit() self-gates on it
    // rather than reading the arbiter, so this stage's commit is
    // order-independent.
    Wire<bool> frozen_this_cycle_;

    // Nullptr-tolerant back-pointers for unit tests.
    WarpScheduler* scheduler_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    IssueBoundaryTraceWriter* boundary_trace_ = nullptr; // sim-instrumentation
};

} // namespace gpu_sim
