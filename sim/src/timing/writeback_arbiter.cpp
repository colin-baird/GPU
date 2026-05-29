#include "gpu_sim/timing/writeback_arbiter.h"

#include <cassert>

namespace gpu_sim {

WritebackArbiter::WritebackArbiter(Scoreboard& scoreboard, Stats& stats)
    : scoreboard_(scoreboard), stats_(stats) {
    // Enroll was_stalled_last_cycle_ alongside the entry_ Reg. The arbiter's
    // commit is ungated, so this Reg captures the stall history regardless
    // of whether downstream stages froze this cycle.
    register_state(&entry_, &was_stalled_last_cycle_);
}

void WritebackArbiter::add_source(ExecutionUnit* unit) {
    sources_.push_back(unit);
}

namespace {
// The two variable-latency sources are the LoadGatherBufferFile
// (get_type()==LDST) and the DivideUnit (get_type()==DIVIDE). The remaining
// sources (ALU/MULTIPLY/TLOOKUP) are fixed-latency units reserved on the
// scheduler's writeback bitmap. count_fixed_with_result() /
// first_fixed_with_result() scan only the fixed units, so the
// at-most-one-fixed invariant the bitmap guarantees still holds.
bool is_variable_latency(const ExecutionUnit* src) {
    return src->get_type() == ExecUnit::LDST ||
           src->get_type() == ExecUnit::DIVIDE;
}

// Among the variable-latency sources, LDST outranks DIVIDE.
bool is_ldst(const ExecutionUnit* src) {
    return src->get_type() == ExecUnit::LDST;
}
bool is_divide(const ExecutionUnit* src) {
    return src->get_type() == ExecUnit::DIVIDE;
}
}  // namespace

uint32_t WritebackArbiter::count_fixed_with_result() const {
    uint32_t count = 0;
    for (const auto* source : sources_) {
        if (!is_variable_latency(source) && source->current_has_result()) {
            count++;
        }
    }
    return count;
}

ExecutionUnit* WritebackArbiter::first_fixed_with_result() const {
    for (auto* source : sources_) {
        if (!is_variable_latency(source) && source->current_has_result()) {
            return source;
        }
    }
    return nullptr;
}

void WritebackArbiter::evaluate() {
    // REGISTERED unit->arbiter edge + fixed-priority arbitration + the
    // combinational-backward writeback stall. Sources are read through
    // current_has_result() (committed end-of-last-cycle state);
    // consume_result() is a pure read. The arbiter is sequenced FIRST in
    // the evaluate sweep so next_writeback_stall() is readable same-cycle
    // by every consumer.
    entry_.set_next(std::nullopt);
    // Top-of-evaluate reset convention for the wires.
    writeback_stall_.reset();
    busy_.reset();

    // The scheduler's binding writeback bitmap (10B.0) guarantees at most one
    // fixed-latency source presents a result on any cycle. Assert it — a trip
    // means the scheduler's runtime issue->writeback offset is wrong for some
    // unit.
    assert(count_fixed_with_result() <= 1 &&
           "scheduler bitmap must prevent fixed-vs-fixed writeback contention");

    // Locate the (at most one each) ready LDST source, ready DIVIDE source,
    // and ready fixed-latency unit (the assert above guarantees at most one
    // fixed unit).
    ExecutionUnit* ldst = nullptr;
    ExecutionUnit* divide = nullptr;
    for (auto* source : sources_) {
        if (!source->current_has_result()) continue;
        if (is_ldst(source)) {
            ldst = source;
        } else if (is_divide(source)) {
            divide = source;
        }
    }
    ExecutionUnit* fixed = first_fixed_with_result();

    // Three-tier fixed-priority arbitration: LDST > DIVIDE > {ALU,MUL,TLOOKUP}.
    // A load is on the critical path of every dependent instruction, so it
    // retires first; a variable-latency divide retires ahead of the
    // predictable fixed-latency units.
    ExecutionUnit* winner = nullptr;
    if (ldst != nullptr) {
        winner = ldst;
    } else if (divide != nullptr) {
        winner = divide;
    } else if (fixed != nullptr) {
        winner = fixed;
    }
    // else: idle writeback cycle.

    // Generalized writeback-stall rule: assert the combinational-backward
    // stall whenever a LOSER exists this cycle — i.e. two or more sources are
    // ready, so the winner takes the port and every other ready source must
    // hold. This uniformly covers LDST-over-DIVIDE, LDST-over-fixed, and
    // DIVIDE-over-fixed. The DIVIDE winner is exempt from the freeze in its
    // own commit() (see DivideUnit::commit / consumed_this_cycle_), exactly as
    // the gather buffer winner is.
    if (winner != nullptr && ready_source_count() >= 2) {
        writeback_stall_.drive(true);
        // Per-loser-class counters. A fixed unit is preempted whenever it has
        // a result this cycle but did not win (winner is LDST or DIVIDE). A
        // divide is preempted when LDST wins while DIVIDE also had a result.
        if (winner != fixed && fixed != nullptr) {
            stats_.fixed_writeback_preempted_cycles++;
        }
        if (winner == ldst && divide != nullptr) {
            stats_.divide_writeback_preempted_cycles++;
        }
    }

    if (winner != nullptr) {
        WritebackEntry entry = winner->consume_result();
        entry_.set_next(entry);
        if (entry.dest_reg != 0) {
            scoreboard_.clear_pending(entry.warp_id, entry.dest_reg);
        }
        // Drive the busy_ Wire when a winner was picked.
        busy_.drive(true);
    }

    // Capture this cycle's stall state for next cycle's
    // was_stalled_last_cycle() read. The arbiter's commit is ungated, so
    // this flip happens unconditionally.
    was_stalled_last_cycle_.set_next(writeback_stall_.value());
}

void WritebackArbiter::commit() {
    // Latch the staged "about-to-commit" slot via the Reg<T> flip.
    commit_all();
}

bool WritebackArbiter::next_busy() const {
    // COMBINATIONAL backward. Composes a Wire-backed term (the arbiter's
    // own this-cycle work) with committed-state reads (sources with results
    // waiting). The two terms are not redundant: the arbiter runs
    // sweep-position #1, so a source's current_has_result() AFTER COMMIT can
    // be true for a result the source produced THIS cycle that the arbiter
    // could not consume until next tick. pipeline_drained() must see that
    // pending work, hence the composition.
    if (busy_.value()) return true;
    for (const auto* source : sources_) {
        if (source->current_has_result()) return true;
    }
    return false;
}

uint32_t WritebackArbiter::ready_source_count() const {
    uint32_t count = 0;
    for (const auto* source : sources_) {
        if (source->current_has_result()) {
            count++;
        }
    }
    return count;
}

void WritebackArbiter::reset() {
    reset_all();
    writeback_stall_.reset();
    busy_.reset();
}

void WritebackArbiter::flush() {
    reset();
}

} // namespace gpu_sim
