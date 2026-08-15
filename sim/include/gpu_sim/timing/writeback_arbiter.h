#pragma once

#include "gpu_sim/timing/pipeline_stage.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <vector>
#include <optional>

namespace gpu_sim {

class IssueBoundaryTraceWriter;

class WritebackArbiter : public PipelineStage, public RegisteredStage {
public:
    WritebackArbiter(Scoreboard& scoreboard, Stats& stats);

    void evaluate() override;
    void commit() override;
    void reset() override;

    // Panic flush hook. Called at the commit-phase boundary when the panic
    // signal becomes active. Delegates to reset().
    void flush();

    // Register writeback sources. Sources are classified by the arbiter at
    // evaluate() time. Two sources report get_type()==LDST (variable
    // latency): the LoadGatherBufferFile (global-memory loads) and the
    // SharedMemoryUnit (shared-memory loads). When more than one LDST source
    // presents a result on the same cycle, a deterministic single-winner
    // pick takes the first by registration order; the loser HOLDS its
    // result (consume_result() is a pure read on both LDST sources) and
    // retires next cycle. The DivideUnit (get_type()==DIVIDE) is a
    // RESERVED-slot writeback: it reserves a worst-case bitmap slot at issue
    // exactly like a fixed unit, but buffers its early-finished result in a
    // single completion slot that can drain into an idle port ahead of the
    // reserved slot. ALU/MULTIPLY/TLOOKUP are the fixed-latency units (TMEMRD retires
    // as an ordinary ALU-path source). There is no separate accumulator
    // port: TMMA/TMEMLD/TMEMZ run on the TENSOR orchestrator, which never
    // registers here at all -- it is the sole TMEM writer and writes it
    // directly (spec sec 4.6.1, 4.7). Priority lattice: Load (single winner
    // among LDST sources) > {reserved fixed writeback, due divide} >
    // opportunistic divide drain (see evaluate()).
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
    // The body composes a Wire-backed term (`busy_`) with committed-state
    // source-side terms. The `current_has_result()` source-side reads stay
    // in the body because they catch a source's just-committed result that
    // a sweep-position-#1 arbiter could not have consumed this cycle.
    bool next_busy() const;
    uint32_t ready_source_count() const;

    // Combinational-backward writeback stall. A single-slot signal, reset
    // at the top of every evaluate(), asserted-blocking polarity. It is true
    // for the remainder of the cycle when a load takes the GPRF port while a
    // DUE writeback (a ready fixed unit OR a divide whose reserved slot is
    // this cycle) must hold. (A divide does not preempt a fixed unit — it
    // waits in its completion slot instead — so a merely-buffered, not-due
    // divide result is not a loser.) This is the ONLY writeback-stall source
    // now that the accumulator port is gone (TMMA/TMEMLD/TMEMZ never present
    // at this arbiter at all, spec sec 4.6.1/4.7).
    // Every issue/execute stage and OperandCollector reads this at the top of
    // commit() and self-gates; the WarpScheduler reads it at the top of
    // evaluate() (early-return) and also gates commit(). The displaced due
    // writeback retries the next logical cycle. The arbiter is sequenced FIRST
    // in the evaluate sweep so the signal is readable same-cycle by every
    // consumer. The GPRF reserved-slot drains gate on this signal (retained
    // for shape symmetry, though moot now that a load preempt is the only
    // stall source and those branches are unreached when a load is present).
    // COMBINATIONAL backward, `next_` prefix per the
    // cross-stage accessor naming discipline. Backed by Wire<bool>; this
    // accessor is a one-line forwarder to wire_.value().
    bool next_writeback_stall() const { return writeback_stall_.value(); }

    // REGISTERED backward accessor exposing whether the PREVIOUS cycle's
    // writeback was stalled. Consumed by execution units (today: ALUUnit)
    // to dedup once-per-instruction side-effects that would otherwise
    // multi-fire on stall-induced re-evaluations:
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
    bool current_was_stalled_last_cycle() const {
        return was_stalled_last_cycle_.current();
    }

    // ISSUE/WRITEBACK boundary capture (issue_boundary_trace.h). OBSERVATION
    // ONLY: null in ordinary runs. The arbiter OWNS the shared writer's
    // per-cycle staging window: evaluate() (sweep position #1) opens it and
    // stages the WB / WB_STALL records; the ungated commit() flushes it --
    // ungated deliberately, because the port itself keeps working on a
    // stalled cycle (the LDST winner drains) and the stream's schema records
    // that fact rather than freezing with the front end.
    void set_boundary_trace(IssueBoundaryTraceWriter* trace) {
        boundary_trace_ = trace;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

private:
    // Counts fixed-latency sources (ALU/MULTIPLY/TLOOKUP) presenting a result
    // this cycle. The DivideUnit is excluded here (its reserved-slot drain is
    // detected via current_writeback_due()); the scheduler's binding writeback
    // bitmap guarantees this is <= 1 AND that a due divide never coincides
    // with a fixed unit. An assert in evaluate() is the live check that the
    // scheduler's runtime issue->writeback offsets are exact.
    uint32_t count_fixed_with_result() const;
    // The single fixed-latency source (ALU/MULTIPLY/TLOOKUP) with a result
    // this cycle, or nullptr. The DivideUnit is excluded (handled via the
    // due/opportunistic tiers).
    ExecutionUnit* first_fixed_with_result() const;

    Scoreboard& scoreboard_;                  // back-pointer
    Stats& stats_;                            // back-pointer
    std::vector<ExecutionUnit*> sources_;     // back-pointer (vector of wired execution-unit pointers)
    IssueBoundaryTraceWriter* boundary_trace_ = nullptr; // sim-instrumentation
    const uint64_t* sim_cycle_ = nullptr;     // back-pointer

    // Single Reg<std::optional<WritebackEntry>> for the writeback decision:
    //   - evaluate() sets entry_.next_ (the staged "about-to-commit" slot).
    //   - commit() flips current_ = next_ (via commit_all()).
    //   - current_committed_entry() reads entry_.current().
    Reg<std::optional<WritebackEntry>> entry_;
    // COMBINATIONAL-backward writeback stall. drive(true) on a load-vs-fixed
    // preempt; reset() at the top of every evaluate() and from reset(). Not
    // enrolled via register_state (Wire is not a RegBase). Consumers read
    // via next_writeback_stall().
    Wire<bool> writeback_stall_;
    // COMBINATIONAL-backward arbiter-busy signal. Drive(true) at the end of
    // evaluate() when a winner was picked (i.e. some source had a committed
    // result). reset() at top of evaluate (top-of-evaluate convention, like
    // writeback_stall_). Consumers read via next_busy().
    Wire<bool> busy_;
    // REGISTERED stall history. At end of every evaluate,
    // set_next(writeback_stall_.value()). Commit flips. On the NEXT cycle,
    // current() reflects this cycle's stall — i.e., "was the previous cycle
    // stalled?" Consumed by execution units via
    // current_was_stalled_last_cycle() to dedup repeat-evaluations of
    // stall-held ops. Enrolled via register_state(...). The arbiter's
    // commit is itself ungated, so this Reg flips every cycle regardless of
    // stall.
    Reg<bool> was_stalled_last_cycle_;
};

} // namespace gpu_sim
