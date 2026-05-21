#pragma once

#include "gpu_sim/timing/pipeline_stage.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <vector>
#include <optional>

namespace gpu_sim {

class WritebackArbiter : public PipelineStage, public RegisteredStage {
public:
    WritebackArbiter(Scoreboard& scoreboard, Stats& stats);

    void evaluate() override;
    void commit() override;
    void reset() override;

    // Panic flush hook. Called at the commit-phase boundary when the panic
    // signal becomes active. Delegates to reset().
    void flush();

    // Register writeback sources. Phase 10B.3: sources are classified by the
    // arbiter at evaluate() time — the LoadGatherBufferFile (get_type()==LDST)
    // is the variable-latency source and wins the port over the four
    // fixed-latency units.
    void add_source(ExecutionUnit* unit);

    // The writeback that happened this cycle (for stats/trace).
    const std::optional<WritebackEntry>& current_committed_entry() const {
        return entry_.current();
    }
    // COMBINATIONAL backward — asserted whenever evaluate() picked a winner
    // this cycle (read from entry_.next()) OR any source has a committed
    // result waiting (the source-side reads are .current() — committed-state
    // checks composed combinationally into this same-cycle predicate).
    // wb_arbiter is sweep-position #1, so every consumer is downstream and
    // reads this backward. Used by:
    //   - TimingModel::is_idle() (post-commit observation; .next() == .current()
    //     after commit so the value is stable).
    //   - TimingModel::execution_units_drained() (mid-tick — invoked by
    //     PanicController::evaluate() via the wired drained query).
    // Renamed from current_busy() in valiant-munching-pinwheel.md Phase 4:
    // the body genuinely reads .next() (a same-cycle staged value), so the
    // prefix-on-the-name now matches the cycle semantics honestly.
    bool next_busy() const;
    uint32_t ready_source_count() const;

    // Phase 10B.3: combinational-backward writeback stall. A single-slot
    // signal, reset at the top of every evaluate(), asserted-blocking
    // polarity. It is true for the remainder of the cycle when a
    // variable-latency load took the writeback port while a fixed-latency
    // unit also had a result — that fixed-latency unit is preempted. Every
    // issue/execute stage (the five units, OperandCollector) reads this at
    // the top of commit() and self-gates; the WarpScheduler reads it at the
    // top of evaluate() (early-return) and also gates commit(). The arbiter
    // is sequenced FIRST in the evaluate sweep so the signal is readable
    // same-cycle by every consumer. COMBINATIONAL backward, `next_` prefix
    // per the cross-stage accessor naming discipline. Phase 7: backed by
    // Wire<bool>; this accessor is a one-line forwarder to wire_.value().
    bool next_writeback_stall() const { return writeback_stall_.value(); }

private:
    // Counts fixed-latency sources presenting a result this cycle. The
    // scheduler's binding writeback bitmap (10B.0) guarantees this is <= 1;
    // an assert in evaluate() is the live check that the scheduler's runtime
    // issue->writeback offsets are exact.
    uint32_t count_fixed_with_result() const;
    // The single fixed-latency source with a result this cycle, or nullptr.
    ExecutionUnit* first_fixed_with_result() const;

    Scoreboard& scoreboard_;                  // back-pointer
    Stats& stats_;                            // back-pointer
    std::vector<ExecutionUnit*> sources_;     // back-pointer (vector of wired execution-unit pointers)

    // Phase 6 of current_mut() elimination: the previous std::optional pair
    // (committed_ / pending_commit_) was a hand-rolled current/next double
    // buffer. Wrapped as a single Reg<std::optional<WritebackEntry>>:
    //   - evaluate() sets entry_.next_ (the staged "about-to-commit" slot).
    //   - commit() flips current_ = next_ (via commit_all()).
    //   - current_committed_entry() reads entry_.current().
    //   - next_busy() reads entry_.next() (the "winner picked this cycle"
    //     signal — COMBINATIONAL backward, since wb_arbiter is sweep-
    //     position #1 and every consumer is downstream).
    Reg<std::optional<WritebackEntry>> entry_;
    // Phase 7: COMBINATIONAL-backward writeback stall, wrapped as Wire<bool>.
    // drive(true) on a load-vs-fixed preempt; reset() at the top of every
    // evaluate() and from reset(). Not enrolled via register_state (Wire is
    // not a RegBase). Consumers read via next_writeback_stall().
    Wire<bool> writeback_stall_;
};

} // namespace gpu_sim
