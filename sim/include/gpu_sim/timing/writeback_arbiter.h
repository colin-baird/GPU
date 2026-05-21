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
    // COMBINATIONAL backward — asserted whenever the arbiter is doing work
    // this cycle (either picked a winner during evaluate, OR a source has a
    // committed result waiting). wb_arbiter is sweep-position #1, so every
    // consumer is downstream and reads this backward. Used by:
    //   - TimingModel::is_idle() / pipeline_drained() (post-commit).
    //   - TimingModel::execution_units_drained() (mid-tick — invoked by
    //     PanicController::evaluate() via the wired drained query).
    //
    // Phase 10 (valiant-munching-pinwheel.md): the load-bearing cross-module
    // `entry_.next().has_value()` read of the original `next_busy()` body
    // (the audit's Gap-#5 instance) is replaced by the Wire `busy_`. The
    // `current_has_result()` source-side reads — committed state — stay in
    // the body because they catch a source's just-committed result that a
    // sweep-position-#1 arbiter could not have consumed this cycle. So the
    // body composes a Wire-backed term with committed-state terms; no
    // cross-module `Reg::next()` read remains.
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

    // Phase 11 (valiant-munching-pinwheel.md): REGISTERED backward accessor
    // exposing whether the PREVIOUS cycle's writeback was stalled. Consumed
    // by execution units (today: ALUUnit) to dedup once-per-instruction
    // side-effects that would otherwise multi-fire on stall-induced
    // re-evaluations:
    //
    //     if (!wb_arbiter_->current_was_stalled_last_cycle()) {
    //         // fire once-per-branch side-effects
    //     }
    //
    // Why this works: stalls gate both the scheduler's commit AND opcoll's
    // commit, so a stalled cycle holds opcoll's current_output_ unchanged.
    // If was_stalled_last_cycle is true, opcoll is publishing the SAME op
    // the unit processed last cycle — by construction. A new op cannot
    // reach the unit's resolve stage until at least one non-stalled cycle
    // has fired, releasing opcoll's hand-off. So the signal exactly tracks
    // "this cycle is a repeat-evaluation" with no false positives.
    //
    // Replaces the ALU's prior `branch_resolved_` category-4 ungated bit
    // (the codex audit's `next()`-as-cross-cycle-storage complaint),
    // folding its semantics into a clean REGISTERED backward edge.
    bool current_was_stalled_last_cycle() const {
        return was_stalled_last_cycle_.current();
    }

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
    Reg<std::optional<WritebackEntry>> entry_;
    // Phase 7: COMBINATIONAL-backward writeback stall, wrapped as Wire<bool>.
    // drive(true) on a load-vs-fixed preempt; reset() at the top of every
    // evaluate() and from reset(). Not enrolled via register_state (Wire is
    // not a RegBase). Consumers read via next_writeback_stall().
    Wire<bool> writeback_stall_;
    // Phase 10 (valiant-munching-pinwheel.md): COMBINATIONAL-backward
    // arbiter-busy signal, wrapped as Wire<bool>. Drive(true) at the end
    // of evaluate() when a winner was picked (i.e. some source had a
    // committed result). reset() at top of evaluate (top-of-evaluate
    // convention, like writeback_stall_). Consumers read via next_busy().
    // Same shape as writeback_stall_; closes the last backward-combinational
    // cross-module Reg::next() read in the timing model.
    Wire<bool> busy_;
    // Phase 11 (valiant-munching-pinwheel.md): REGISTERED stall history.
    // At end of every evaluate, set_next(writeback_stall_.value()). Commit
    // flips. On the NEXT cycle, current() reflects this cycle's stall —
    // i.e., "was the previous cycle stalled?" Consumed by execution units
    // via current_was_stalled_last_cycle() to dedup repeat-evaluations
    // of stall-held ops without an ungated category-4 producer-side bit.
    // Enrolled via register_state(...). The arbiter's commit is itself
    // ungated, so this Reg flips every cycle regardless of stall.
    Reg<bool> was_stalled_last_cycle_;
};

} // namespace gpu_sim
