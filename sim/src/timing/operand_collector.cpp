#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/issue_boundary_trace.h"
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
    // Sample the arbiter's REGISTERED writeback stall ONCE, at the very top of
    // the cycle -- ahead of the idle early-return below, so the sample is
    // always fresh (spec sec 4.7). commit() self-gates on it rather than
    // reading the arbiter, so this stage's commit is order-independent.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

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
    out.smem_wb_deadline = instr_.next().smem_wb_deadline;
    output_.set_next(out);
    busy_.set_next(false);
}

void OperandCollector::commit() {
    // Freeze self-gate, reading the sample evaluate() took at the top of this
    // same tick. On a frozen cycle the opcoll holds — no next_->current_ flip —
    // so current_output_, busy_, instr_ are all preserved and the cycle
    // re-evaluates identically next tick. The held current_output_ is exactly
    // the held input the (re-runnable) downstream units pull idempotently. The
    // opcoll is a member of the GLOBAL freeze domain (§4.7) like every other
    // issue/execute stage, so a held op freezes along with the rest of the
    // front-end and is re-presented next cycle.
    if (frozen_this_cycle_.value()) {
        return;
    }

    // Counting at commit() (skipped on a frozen cycle) means a re-evaluated
    // cycle is not double-counted.
    if (busy_this_cycle_.value()) {
        stats_.operand_collector_busy_cycles++;
        // ISSUE boundary record (schema sec 4.8): the scheduler-face op this
        // stage latched this cycle, with the two resolved GPRF read
        // addresses. Staged here -- past the stall gate, alongside the
        // busy-cycle count -- for the same reason the count is: a frozen
        // cycle re-evaluates the identical accept and must not double-record.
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
