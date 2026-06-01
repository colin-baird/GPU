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
// The variable-latency sources (get_type()==LDST) are the
// LoadGatherBufferFile and the SharedMemoryUnit — both register here as
// LDST and are picked between by deterministic first-registered-wins;
// the loser HOLDs and retires the next non-stalled cycle. Every other
// source — ALU/MULTIPLY/TLOOKUP AND the DivideUnit — is a reserved-slot
// writeback on the scheduler's binding bitmap. count_fixed_with_result()
// / first_fixed_with_result() scan the reserved-slot set EXCLUDING the
// divide (the divide's "reserved fixed writeback" is detected separately
// via current_writeback_due()), so the at-most-one-fixed invariant the
// bitmap guarantees still holds and the divide's bitmap slot is asserted
// distinct from any fixed unit's.
bool is_ldst(const ExecutionUnit* src) {
    return src->get_type() == ExecUnit::LDST;
}
bool is_divide(const ExecutionUnit* src) {
    return src->get_type() == ExecUnit::DIVIDE;
}
} // namespace

uint32_t WritebackArbiter::count_fixed_with_result() const {
    uint32_t count = 0;
    for (const auto* source : sources_) {
        // Accum-destined results retire on the separate accumulator port
        // (drained below), so they are excluded from the GPRF fixed scan and
        // the at-most-one-GPRF-fixed invariant.
        if (!is_ldst(source) && !is_divide(source) &&
            source->current_has_result() &&
            !source->current_result_writes_accum()) {
            count++;
        }
    }
    return count;
}

ExecutionUnit* WritebackArbiter::first_fixed_with_result() const {
    for (auto* source : sources_) {
        if (!is_ldst(source) && !is_divide(source) &&
            source->current_has_result() &&
            !source->current_result_writes_accum()) {
            return source;
        }
    }
    return nullptr;
}

void WritebackArbiter::evaluate() {
    // REGISTERED unit->arbiter edge + fixed-priority arbitration + the
    // combinational-backward writeback stall. Sources are read through
    // current_has_result() / current_writeback_due() (committed
    // end-of-last-cycle state); consume_result() is a pure read (the divide
    // and gather buffers stage their pop/release via a backward wire). The
    // arbiter is sequenced FIRST in the evaluate sweep so
    // next_writeback_stall() is readable same-cycle by every consumer.
    entry_.set_next(std::nullopt);
    // Top-of-evaluate reset convention for the wires.
    writeback_stall_.reset();
    busy_.reset();

    // ---- Accumulator-port contention, resolved FIRST ------------------------
    // The accumulator port (the writeback-arbiter bypass) is physically
    // independent of the GPRF port but has two of its own contenders:
    //   * accum_ldst  — a SHLDA accumulator result from the SharedMemoryUnit
    //                   (an LDST source presenting current_result_writes_accum).
    //                   Higher priority; global-stall-EXEMPT, drains via its own
    //                   release wire.
    //   * accum_fixed — the AccumUnit (VDOT8 / MOV_G2A), the fixed-latency accum
    //                   writer. Honors the global writeback stall.
    // When BOTH present the same cycle the SHLDA wins and the AccumUnit must
    // hold. Rather than a separate LOCAL stall wire, this asserts the GLOBAL
    // writeback_stall_: the whole front-end (scheduler, operand collector, every
    // fixed unit) freezes uniformly for one cycle, so the held AccumUnit result
    // re-presents next cycle with NO dropped issue and NO writeback-bitmap drift
    // (bitmap_head_ freezes in lockstep, so a delayed op's reserved slot waits
    // with it). The contention is detected HERE, before the GPRF reserved-slot
    // drain below, so that drain can gate on the resulting stall. Because the
    // SharedMemoryUnit is single-in-flight, a SHLDA accum result is >= 2 cycles
    // apart, so the AccumUnit is preempted at most one cycle and always drains
    // the next.
    ExecutionUnit* accum_ldst = nullptr;
    ExecutionUnit* accum_fixed = nullptr;
    for (auto* source : sources_) {
        if (is_ldst(source)) {
            if (source->current_has_result() &&
                source->current_result_writes_accum() && accum_ldst == nullptr) {
                accum_ldst = source;
            }
        } else if (source->get_type() == ExecUnit::ACCUM) {
            if (source->current_has_result() && accum_fixed == nullptr) {
                accum_fixed = source;
            }
        }
    }
    if (accum_ldst != nullptr && accum_fixed != nullptr) {
        writeback_stall_.drive(true);
        stats_.accum_writeback_preempted_cycles++;
    }

    // ---- GPRF port classification -------------------------------------------
    // Two LDST-typed sources can present GPRF-destined results: the
    // LoadGatherBufferFile (global-memory loads) and the SharedMemoryUnit
    // (SHLD). When both present, a deterministic single-winner pick keeps the
    // GPRF port single-source-per-cycle: the FIRST registered LDST source wins
    // (the global gather buffer, registered before the SharedMemoryUnit in
    // TimingModel); the loser HOLDS (consume_result() is a pure read) and
    // retires next cycle. A SHLDA (accum-destined) LDST result is EXCLUDED here
    // — it retires on the accumulator port below.
    ExecutionUnit* ldst = nullptr;
    ExecutionUnit* divide = nullptr;
    for (auto* source : sources_) {
        if (is_ldst(source)) {
            if (source->current_has_result() &&
                !source->current_result_writes_accum() && ldst == nullptr) {
                ldst = source;
            }
        } else if (is_divide(source)) {
            divide = source;  // captured regardless; due-ness checked below
        }
    }
    // The single ready fixed-latency unit (ALU/MUL/TLOOKUP), or nullptr.
    ExecutionUnit* fixed = first_fixed_with_result();
    // A divide FIFO front whose reserved slot is THIS cycle (it MUST drain).
    const bool div_due =
        divide != nullptr && divide->current_writeback_due();
    // A buffered-but-not-yet-due divide front (eligible for opportunistic
    // drain into an idle port, but not a loser if it doesn't get one).
    const bool div_front =
        divide != nullptr && divide->current_has_result();

    // The scheduler's binding writeback bitmap (§4.3) guarantees at most one
    // DUE writeback (a fixed unit OR a due divide) presents on any cycle —
    // the divide reserves its own distinct bitmap slot at issue + 34. Assert
    // both: at most one fixed unit, and not (fixed && div_due).
    assert(count_fixed_with_result() <= 1 &&
           "scheduler bitmap must prevent fixed-vs-fixed writeback contention");
    assert(!(fixed != nullptr && div_due) &&
           "scheduler bitmap must prevent fixed-vs-due-divide contention");

    // GPRF priority lattice (plan §4.3):
    //   1. load present -> load wins; if a DUE writeback (fixed or div_due) also
    //      wanted the port, assert the stall (the displaced due writeback
    //      retries next logical cycle). A merely-buffered NOT-due div_front is
    //      not a loser.
    //   2. else fixed (no load) -> fixed wins.
    //   3. else div_due (no load, no fixed) -> divide wins; reserved drain.
    //   4. else div_front (port idle) -> divide wins; opportunistic early drain.
    //   5. else idle.
    // The reserved-slot drains (2/3/4) are GATED on !writeback_stall_: when ANY
    // stall is asserted — a load preempting a due writeback (1) OR a SHLDA
    // preempting the AccumUnit (above) — a reserved-slot writeback must HOLD
    // (its gated commit() re-presents it) rather than be consumed-then-frozen.
    // For the load-preempt case the gate is moot (those branches are only
    // reached when no load is present); it matters for the accum-preempt case,
    // where the GPRF port may have a fixed/divide winner the same cycle a SHLDA
    // forces the global freeze. The LDST winner (1) is exempt — it drains via
    // its release wire even while stalled, so a global load still retires during
    // an accum-induced stall.
    ExecutionUnit* winner = nullptr;
    bool reserved_divide_drain = false;
    bool opportunistic_divide_drain = false;
    if (ldst != nullptr) {
        winner = ldst;
        if (fixed != nullptr || div_due) {
            writeback_stall_.drive(true);
            // A load preempting a due fixed writeback (a fixed unit OR a due
            // divide, which counts as a reserved fixed writeback now).
            stats_.fixed_writeback_preempted_cycles++;
        }
    } else if (fixed != nullptr && !writeback_stall_.value()) {
        winner = fixed;
    } else if (div_due && !writeback_stall_.value()) {
        winner = divide;
        reserved_divide_drain = true;
    } else if (div_front && !writeback_stall_.value()) {
        winner = divide;
        opportunistic_divide_drain = true;
    }
    // else: idle writeback cycle (or all reserved-slot drains held by a stall).

    if (winner != nullptr) {
        WritebackEntry entry = winner->consume_result();
        entry_.set_next(entry);
        if (entry.dest_reg != 0) {
            scoreboard_.clear_pending(entry.warp_id, entry.dest_reg);
        }
        // Drive the busy_ Wire when a winner was picked.
        busy_.drive(true);
        if (reserved_divide_drain) {
            stats_.divide_reserved_drain_count++;
        } else if (opportunistic_divide_drain) {
            stats_.divide_opportunistic_drain_count++;
        }
    }

    // ---- Accumulator writeback port drain (the bypass) ----------------------
    // Retires accum-destined results concurrently with the GPRF arbitration
    // above. SHLDA (accum_ldst) wins over the AccumUnit (accum_fixed) — the
    // contention was already resolved into the global stall at the top. The
    // AccumUnit drains ONLY when no stall is asserted: a stalled cycle holds it
    // (its gated commit() re-presents the result), so it is never drained twice.
    if (accum_ldst != nullptr) {
        // SHLDA wins the accumulator port (exempt; drains via its release wire).
        WritebackEntry accum_entry = accum_ldst->consume_result();
        scoreboard_.clear_accum_pending(accum_entry.warp_id,
                                        accum_entry.accum_index);
        busy_.drive(true);
    } else if (accum_fixed != nullptr && !writeback_stall_.value()) {
        WritebackEntry accum_entry = accum_fixed->consume_result();
        scoreboard_.clear_accum_pending(accum_entry.warp_id,
                                        accum_entry.accum_index);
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
