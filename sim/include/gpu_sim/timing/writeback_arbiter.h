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
    // reserved slot. ALU/MULTIPLY/SFU are the fixed-latency units (TMEMRD retires
    // as an ordinary ALU-path source). There is no separate accumulator
    // port: TMMA/TMEMLD/TMEMZ run on the TENSOR orchestrator, which never
    // registers here at all -- it is the sole TMEM writer and writes it
    // directly (spec sec 4.6.1, 4.7). Priority lattice: Load (single winner
    // among LDST sources) > {reserved fixed writeback, due divide} >
    // opportunistic divide drain (see evaluate()). The fixed-latency units
    // present their SELECTED face — the skid rank while the registered stall
    // is high, the result rank while it is low — so the arbiter's fixed pick
    // reads current_has_result() / consume_result() exactly as before and the
    // one-hot-or-zero invariant holds on the selected set (spec sec 4.7).
    void add_source(ExecutionUnit* unit);

    // The writeback that happened this cycle (for stats/trace).
    const std::optional<WritebackEntry>& current_committed_entry() const {
        return entry_.current();
    }
    // COMBINATIONAL backward — asserted whenever the arbiter is doing work
    // this cycle (either picked a winner during evaluate, OR a source has a
    // committed result waiting). wb_arbiter is sweep-position #1, so every
    // consumer is downstream and reads this backward. This is one of the two
    // surviving reasons the arbiter keeps that sweep position (the other is
    // the boundary-trace window below); the writeback stall itself no longer
    // needs it, being registered. Used by:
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

    // REGISTERED-backward writeback stall (spec sec 4.7). The stall EQUATION
    // — a load taking the GPRF port while a DUE writeback (a ready fixed unit
    // on the selected face OR a divide whose reserved slot is this cycle) must
    // hold — is combinational over registered faces exactly as every other
    // arbitration term, but it is REGISTERED before it leaves the arbiter:
    // this accessor reports the equation as it stood at the PREVIOUS cycle,
    // and that is the cycle the freeze domain holds on. (A divide does not
    // preempt a fixed unit — it waits in its completion slot instead — so a
    // merely-buffered, not-due divide result is not a loser.) An LDST-over-due
    // collision is the ONLY writeback-stall source; TMMA/TMEMLD/TMEMZ never
    // present at this arbiter at all (spec sec 4.6.1/4.7).
    //
    // Every freeze-domain member samples this ONCE at the top of its
    // evaluate() into a per-cycle scratch Wire and gates both its evaluate-time
    // advancement and its commit() on that sample, so no consumer depends on
    // where the arbiter sits in either sweep. The displaced due writeback
    // drains from the producing unit's SKID rank — which the arbiter selects
    // while this signal is high — on the first cycle the LDST source releases
    // the port, so the port schedule is cycle-for-cycle what it would be with
    // no stall at all.
    //
    // Asserted-blocking polarity; `current_` prefix per the cross-stage
    // accessor naming discipline. Backed by PulseReg<bool>: a cycle on which
    // the equation is silent latches false.
    bool current_writeback_stalled() const {
        return writeback_stalled_.current();
    }

    // REGISTERED backward accessor exposing whether the edge ending the
    // PREVIOUS cycle was frozen — one rank behind current_writeback_stalled().
    // Consumed by execution units (today: ALUUnit) to dedup once-per-
    // instruction side-effects that would otherwise multi-fire on
    // freeze-induced re-evaluations:
    //
    //     if (!wb_arbiter_->current_was_frozen_last_cycle()) {
    //         // fire once-per-branch side-effects
    //     }
    //
    // Why this works: a frozen cycle gates both the scheduler's commit AND
    // opcoll's commit, so it holds opcoll's current_output_ unchanged. If the
    // previous edge was frozen, opcoll is publishing the SAME op the unit
    // processed last cycle — by construction. A new op cannot reach the unit's
    // resolve stage until at least one unfrozen cycle has fired, releasing
    // opcoll's hand-off. So the signal exactly tracks "this cycle is a
    // repeat-evaluation" with no false positives, and the side-effects fire on
    // the FIRST cycle an op is presented rather than the last cycle of a hold.
    bool current_was_frozen_last_cycle() const {
        return was_frozen_last_cycle_.current();
    }

    // ISSUE/WRITEBACK boundary capture (issue_boundary_trace.h). OBSERVATION
    // ONLY: null in ordinary runs. The arbiter OWNS the shared writer's
    // per-cycle staging window: evaluate() (sweep position #1) opens it and
    // stages the WB / WB_STALL records; the ungated commit() flushes it --
    // ungated deliberately, because the port itself keeps working on a frozen
    // cycle (the LDST winner drains, and a held due drains from a skid rank)
    // and the stream's schema records that fact rather than freezing with the
    // front end. Owning the window is the second surviving reason the arbiter
    // is sequenced first in the evaluate sweep.
    void set_boundary_trace(IssueBoundaryTraceWriter* trace) {
        boundary_trace_ = trace;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

private:
    // Counts fixed-latency sources (ALU/MULTIPLY/SFU) presenting a result on
    // their SELECTED face this cycle — each unit's current_has_result()
    // already resolves skid-rank-while-frozen vs. result-rank-while-running,
    // so this counts the one-hot-or-zero selected set. The DivideUnit is
    // excluded here (its reserved-slot drain is detected via
    // current_writeback_due()); the scheduler's binding writeback bitmap
    // guarantees this is <= 1. An assert in evaluate() is the live check that
    // the scheduler's runtime issue->writeback offsets are exact.
    uint32_t count_fixed_with_result() const;
    // The single fixed-latency source (ALU/MULTIPLY/SFU) whose selected face
    // carries a result this cycle, or nullptr. The DivideUnit is excluded
    // (handled via the due/opportunistic tiers).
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
    // The stall EQUATION, arbiter-internal. drive(true) on a load-vs-due
    // preempt; reset() at the top of every evaluate() and from reset(). It
    // never leaves this class: it is the D input of writeback_stalled_ below,
    // and the arbitration event it names is exported as the
    // Stats::fixed_writeback_preempted_cycles counter. Not enrolled via
    // register_state (Wire is not a RegBase).
    Wire<bool> writeback_stall_event_;
    // COMBINATIONAL-backward arbiter-busy signal. Drive(true) at the end of
    // evaluate() when a winner was picked (i.e. some source had a committed
    // result). reset() at top of evaluate (top-of-evaluate convention, like
    // writeback_stall_event_). Consumers read via next_busy().
    Wire<bool> busy_;
    // The REGISTERED writeback stall — the freeze the whole domain consumes.
    // evaluate() calls set_next(true) on the collision branch; the arbiter's
    // UNGATED commit latches it, and PulseReg's silence-latches-false
    // semantics de-assert it on any cycle the equation did not fire. So
    // current() at cycle w is the equation as it stood at cycle w-1, and w is
    // the cycle the domain holds. Read by every consumer via
    // current_writeback_stalled(). Enrolled via register_state(...).
    PulseReg<bool> writeback_stalled_;
    // The dedup rank: one register behind writeback_stalled_. At the end of
    // every evaluate, set_next(writeback_stalled_.current()); the ungated
    // commit flips it. On the NEXT cycle current() answers "was the edge that
    // ended the previous cycle frozen?" — i.e. "is this evaluate a
    // re-presentation of the same op?" Consumed by execution units via
    // current_was_frozen_last_cycle(). Enrolled via register_state(...); the
    // arbiter's commit is itself ungated, so this Reg flips every cycle
    // regardless of the freeze.
    Reg<bool> was_frozen_last_cycle_;
};

} // namespace gpu_sim
