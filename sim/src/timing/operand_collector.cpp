#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

void OperandCollector::accept(const IssueOutput& issue) {
    // Writes only into next_* slots. The scheduler's pre-evaluate
    // current_busy() check (which reads the committed busy_ slot) gates calling
    // accept() so we never overwrite an in-flight instruction. Every gather is
    // a uniform single cycle now (VDOT8's accumulator comes from the separate
    // accumulator file, not a third GPRF read port), so an accepted op produces
    // its output in this same evaluate() and never carries across a tick.
    busy_.set_next(true);
    instr_.set_next(issue);
}

void OperandCollector::evaluate() {
    // Compute the collector-frozen condition and publish it on the
    // combinational-backward wire. Reset top-of-evaluate (convention). The
    // collector freezes on:
    //   * the global writeback stall (always — same as every issue/execute
    //     stage), OR
    //   * the LOCAL accumulator-port stall, but ONLY when the held output
    //     (output_.current(), the op the units pull THIS cycle) targets
    //     ExecUnit::ACCUM. A non-ACCUM held op flows to its own unit and must
    //     NOT freeze. Reading output_.current() (committed) — not output_.next()
    //     — matches exactly what the AccumUnit re-pulls if the collector holds,
    //     keeping the AccumUnit's accept idempotent across the frozen cycle.
    // The WarpScheduler reads this via next_collector_stalled() to skip issue.
    collector_stalled_.reset();
    const bool global_stall =
        wb_arbiter_ != nullptr && wb_arbiter_->next_writeback_stall();
    const auto& held_output = output_.current();
    const bool output_targets_accum =
        held_output && held_output->decoded.target_unit == ExecUnit::ACCUM;
    const bool accum_stall =
        wb_arbiter_ != nullptr && wb_arbiter_->next_accum_writeback_stall();
    const bool stalled = global_stall || (accum_stall && output_targets_accum);
    collector_stalled_.drive(stalled);

    // output_ is unconditionally re-staged here every cycle, so seeding it
    // via seed_all() is a no-op (the seeded value is immediately overwritten
    // before any conditional read).
    output_.set_next(std::nullopt);

    // REGISTERED scheduler->opcoll edge via the pull model. The opcoll reads
    // the scheduler's committed output at the top of evaluate() and, if it
    // is free this cycle, latches it via its own accept(). At this point
    // next_busy_ has been seeded equal to current_busy_ and accept() has not
    // yet run, so !next_busy_ is exactly "opcoll free". With a uniform 1-cycle
    // gather, busy_ never carries committed-true (every accepted op drains the
    // same cycle below), so the scheduler — which issues at most one op per
    // cycle through this single slot — always finds the opcoll free; the
    // !busy_.next() guard is a belt-and-braces invariant. scheduler_ is null
    // in isolated unit tests, which drive accept() directly.
    if (scheduler_ != nullptr && !busy_.next()) {
        const auto& issued = scheduler_->current_output();
        if (issued) {
            accept(*issued);
        }
    }

    // Operates on next_*. After seed_next() at the top of the tick, next_*
    // equals current_* (always not-busy for a 1-cycle gather). If accept() ran
    // earlier this tick, next_* now holds the freshly-issued payload.
    // Assign the per-cycle busy flag fresh; operand_collector_busy_cycles
    // is incremented at commit() gated on it.
    busy_this_cycle_.drive(busy_.next());
    if (!busy_.next()) return;

    // Single-cycle gather: the accepted op produces its output this same cycle
    // and the slot returns to free for the next tick.
    DispatchInput out;
    out.decoded = instr_.next().decoded;
    out.trace = instr_.next().trace;
    out.warp_id = instr_.next().warp_id;
    out.pc = instr_.next().pc;
    out.prediction = instr_.next().prediction;
    output_.set_next(out);
    busy_.set_next(false);
}

void OperandCollector::commit() {
    // Writeback-stall self-gate. On a stalled cycle the opcoll holds — no
    // next_->current_ flip — so current_output_, busy_, instr_ are all
    // preserved and the cycle re-evaluates identically next tick. The frozen
    // current_output_ is exactly the frozen input the (re-runnable) downstream
    // units pull idempotently. The freeze condition (global stall OR
    // local-accum-stall-with-ACCUM-output) was computed and published on
    // collector_stalled_ by evaluate() this same tick; read it back here so
    // the gate and the back-pressure signal can never diverge.
    if (collector_stalled_.value()) {
        return;
    }

    // Counting at commit() (skipped on a stalled cycle) means a re-evaluated
    // cycle is not double-counted.
    if (busy_this_cycle_.value()) {
        stats_.operand_collector_busy_cycles++;
    }

    commit_all();
}

void OperandCollector::reset() {
    reset_all();
    busy_this_cycle_.reset();
    collector_stalled_.reset();
}

void OperandCollector::flush() {
    reset();
}

} // namespace gpu_sim
