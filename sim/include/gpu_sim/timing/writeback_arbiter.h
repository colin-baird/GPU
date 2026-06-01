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

    // Register writeback sources. Sources are classified by the arbiter at
    // evaluate() time. Two sources report get_type()==LDST (variable
    // latency): the LoadGatherBufferFile (global-memory loads) and the
    // SharedMemoryUnit (shared-memory loads). When more than one LDST source
    // presents a result on the same cycle, a deterministic single-winner
    // pick takes the first by registration order; the loser HOLDS its
    // result (consume_result() is a pure read on both LDST sources) and
    // retires next cycle. The DivideUnit (get_type()==DIVIDE) is a
    // RESERVED-slot writeback: it reserves a worst-case bitmap slot at issue
    // exactly like a fixed unit, but buffers early-finished results in a
    // completion FIFO that can drain into an idle port ahead of the reserved
    // slot. ALU/MULTIPLY/TLOOKUP are the fixed-latency units. Priority
    // lattice: Load (single winner among LDST sources) > {reserved fixed
    // writeback, due divide} > opportunistic divide drain (see evaluate()).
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
    // at the top of every evaluate(), asserted-blocking polarity. It is
    // true for the remainder of the cycle in the SINGLE remaining stall case:
    // a load takes the port while a DUE writeback (a ready fixed unit OR a
    // divide whose reserved slot is this cycle) must hold. (A divide no longer
    // preempts a fixed unit — it buffers in its completion FIFO instead — so
    // there is no divide-induced stall; a merely-buffered, not-due divide
    // front is not a loser.) Every issue/execute stage and OperandCollector
    // reads this at the top of commit() and self-gates; the
    // WarpScheduler reads it at the top of evaluate() (early-return) and also
    // gates commit(). The displaced due writeback retries the next logical
    // cycle. The arbiter is sequenced FIRST in the evaluate sweep so the
    // signal is readable same-cycle by every consumer. COMBINATIONAL backward,
    // `next_` prefix per the cross-stage accessor naming discipline. Backed by
    // Wire<bool>; this accessor is a one-line forwarder to wire_.value().
    bool next_writeback_stall() const { return writeback_stall_.value(); }

    // Combinational-backward LOCAL accumulator-port writeback stall. SEPARATE
    // from the global writeback_stall_ above. Reset at the top of every
    // evaluate(), asserted-blocking polarity. It is true for the remainder of
    // the cycle in the SINGLE accumulator-port preempt case: a SHLDA
    // accumulator result (from the SharedMemoryUnit) takes the accumulator
    // port while the AccumUnit (the fixed-latency accum writer) also presents a
    // result — SHLDA wins and the AccumUnit must hold one cycle. Its consumers
    // are LOCAL to the accumulator lane and never observe the global stall via
    // this signal:
    //   - AccumUnit::commit() ORs it with next_writeback_stall() to self-gate
    //     (freeze the pipeline + result buffer, re-present next cycle).
    //   - OperandCollector::evaluate() folds it (when its held output targets
    //     ExecUnit::ACCUM) into next_collector_stalled().
    // The five GPRF-side units (ALU/MULTIPLY/DIVIDE/TLOOKUP/LDST) never read it.
    // Because the SharedMemoryUnit is single-in-flight (a SHLDA accum result is
    // produced at most once per bram_latency + bank_conflict_degree >= 2
    // cycles), the AccumUnit is preempted at most one cycle at a time and then
    // gets a free cycle to drain — no completion FIFO or issue throttle is
    // needed beyond this chain. COMBINATIONAL backward, `next_` prefix per the
    // cross-stage accessor naming discipline; backed by Wire<bool>.
    bool next_accum_writeback_stall() const {
        return accum_writeback_stall_.value();
    }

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
    // COMBINATIONAL-backward LOCAL accumulator-port writeback stall. drive(true)
    // when a SHLDA accum result preempts the AccumUnit's result on the same
    // cycle; reset() at the top of every evaluate() and from reset(). Not
    // enrolled via register_state (Wire is not a RegBase). Consumers
    // (AccumUnit::commit, OperandCollector) read it via
    // next_accum_writeback_stall(). Physically independent from the global
    // writeback_stall_ — the GPRF-side units never observe it.
    Wire<bool> accum_writeback_stall_;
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
