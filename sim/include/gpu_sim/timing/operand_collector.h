#pragma once

#include "gpu_sim/timing/pipeline_stage.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/warp_scheduler.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/stats.h"
#include <optional>

namespace gpu_sim {

class WritebackArbiter;

struct DispatchInput {
    DecodedInstruction decoded;
    TraceEvent trace;
    uint32_t warp_id;
    uint32_t pc;
    BranchPrediction prediction;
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

    // REGISTERED opcoll->unit output. current_output() returns the committed
    // slot; each execution unit pulls it at the top of its own evaluate()
    // and self-selects by decoded.target_unit. evaluate() continues to
    // write next_output_.
    const std::optional<DispatchInput>& current_output() const { return output_.current(); }

    // Combinational-backward collector-frozen signal. Reset at the top of every
    // evaluate(), asserted-blocking polarity. True iff the operand collector is
    // frozen this cycle, which is exactly the condition gating its own commit():
    //   global writeback stall  OR  (local accum stall AND its held output
    //   targets ExecUnit::ACCUM).
    // A non-ACCUM held op is NOT frozen by the local accum stall — it flows to
    // its own, unaffected unit. The WarpScheduler reads this at the top of its
    // issue path: when set, it runs its normal top-of-evaluate bookkeeping but
    // issues nothing this cycle (the single opcoll slot is occupied by the
    // held op). COMBINATIONAL backward, `next_` prefix per the cross-stage
    // accessor naming discipline; backed by Wire<bool>.
    bool next_collector_stalled() const { return collector_stalled_.value(); }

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
    // operand_collector_busy_cycles, so a re-evaluated stalled cycle does
    // not double-count.
    Wire<bool> busy_this_cycle_;

    // COMBINATIONAL-backward collector-frozen signal. evaluate() computes the
    // freeze condition (global stall OR local-accum-stall-and-output-targets-
    // ACCUM), drives this wire, and uses the SAME condition to gate commit().
    // reset() at the top of evaluate() (top-of-evaluate convention) and from
    // reset(). Read cross-stage by the WarpScheduler via
    // next_collector_stalled(). Not enrolled (Wire is not a RegBase).
    Wire<bool> collector_stalled_;

    // Nullptr-tolerant back-pointers for unit tests.
    WarpScheduler* scheduler_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
};

} // namespace gpu_sim
