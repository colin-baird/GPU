#include "gpu_sim/timing/writeback_arbiter.h"

#include "gpu_sim/timing/issue_boundary_trace.h"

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
        if (!is_ldst(source) && !is_divide(source) && source->current_has_result()) {
            count++;
        }
    }
    return count;
}

ExecutionUnit* WritebackArbiter::first_fixed_with_result() const {
    for (auto* source : sources_) {
        if (!is_ldst(source) && !is_divide(source) && source->current_has_result()) {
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

    // ISSUE/WRITEBACK boundary capture: the arbiter owns the shared writer's
    // per-cycle window (schema sec 4.8). Opened here at sweep position #1 so
    // every producer -- this stage's own WB/WB_STALL records below and the
    // OperandCollector's ISSUE record at its commit -- stages into the same
    // real cycle; flushed by this stage's ungated commit().
    if (boundary_trace_ != nullptr) {
        const uint64_t now = sim_cycle_ != nullptr ? *sim_cycle_ : 0;
        boundary_trace_->begin(now);
        boundary_trace_->begin_cycle(now);
    }

    // ---- GPRF port classification -------------------------------------------
    // Two LDST-typed sources can present GPRF-destined results: the
    // LoadGatherBufferFile (global-memory loads) and the SharedMemoryUnit
    // (SHLD). When both present, a deterministic single-winner pick keeps the
    // GPRF port single-source-per-cycle: the FIRST registered LDST source wins
    // (the global gather buffer, registered before the SharedMemoryUnit in
    // TimingModel); the loser HOLDS (consume_result() is a pure read) and
    // retires next cycle. There is no separate accumulator port: TENSOR
    // never registers as a source at all (spec sec 4.6.1, 4.7), so every
    // LDST-typed result presenting here is GPRF-destined.
    ExecutionUnit* ldst = nullptr;
    ExecutionUnit* divide = nullptr;
    for (auto* source : sources_) {
        if (is_ldst(source)) {
            if (source->current_has_result() && ldst == nullptr) {
                ldst = source;
            }
        } else if (is_divide(source)) {
            divide = source;  // captured regardless; due-ness checked below
        }
    }
    // The single ready fixed-latency unit (ALU/MUL/TLOOKUP), or nullptr.
    ExecutionUnit* fixed = first_fixed_with_result();
    // A buffered divide result whose reserved slot is THIS cycle (it MUST
    // drain).
    const bool div_due =
        divide != nullptr && divide->current_writeback_due();
    // A buffered-but-not-yet-due divide result (eligible for opportunistic
    // drain into an idle port, but not a loser if it doesn't get one).
    const bool div_front =
        divide != nullptr && divide->current_has_result();

    // The scheduler's binding writeback bitmap (§4.3) guarantees at most one
    // DUE writeback (a fixed unit OR a due divide) presents on any cycle —
    // the divide reserves its own distinct bitmap slot at issue +
    // kIssueToWritebackOffset[DIVIDE]. Assert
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
    // The reserved-slot drains (2/3/4) are GATED on !writeback_stall_: a load
    // preempting a due writeback (1) means a reserved-slot writeback must HOLD
    // (its gated commit() re-presents it) rather than be consumed-then-frozen.
    // The gate is moot here since those branches are only reached when no
    // load is present, but is retained for symmetry with the winner-selection
    // shape. The LDST winner (1) is exempt — it drains via its release wire
    // even while stalled.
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
        // WB boundary record (schema sec 4.8): the port winner, its
        // registration index (the replay DUT's client-port map), and the
        // priority tier that won.
        if (boundary_trace_ != nullptr) {
            uint32_t src_idx = 0;
            bool src_found = false;
            for (uint32_t i = 0; i < sources_.size(); ++i) {
                if (sources_[i] == winner) {
                    src_idx = i;
                    src_found = true;
                    break;
                }
            }
            // A winner outside sources_ is a wiring error; recording index 0
            // would name the ALU plausibly-but-wrongly, against the stream's
            // no-silent-plausible-answer policy.
            assert(src_found);
            (void)src_found;
            IssueBoundaryTraceWriter::WbTier tier =
                IssueBoundaryTraceWriter::WbTier::FIXED;
            if (winner == ldst) {
                tier = IssueBoundaryTraceWriter::WbTier::LDST;
            } else if (reserved_divide_drain) {
                tier = IssueBoundaryTraceWriter::WbTier::DIV_DUE;
            } else if (opportunistic_divide_drain) {
                tier = IssueBoundaryTraceWriter::WbTier::DIV_OPP;
            }
            boundary_trace_->stage_wb(src_idx, winner->get_type(), tier,
                                      entry.warp_id, entry.dest_reg,
                                      entry.active_mask);
        }
    }

    // WB_STALL boundary record: the one front-end freeze source, recorded on
    // the real cycle it asserted (schema sec 4.8 -- this stream runs on real
    // cycles precisely because the port does not freeze with the front end).
    if (boundary_trace_ != nullptr && writeback_stall_.value()) {
        boundary_trace_->stage_wb_stall();
    }

    // Capture this cycle's stall state for next cycle's
    // was_stalled_last_cycle() read. The arbiter's commit is ungated, so
    // this flip happens unconditionally.
    was_stalled_last_cycle_.set_next(writeback_stall_.value());
}

void WritebackArbiter::commit() {
    // Latch the staged "about-to-commit" slot via the Reg<T> flip.
    commit_all();
    // Flush the shared ISSUE/WRITEBACK capture window (opened in evaluate).
    // This commit is ungated, so the flush is once per real cycle
    // unconditionally; the OperandCollector's stall-gated commit has already
    // run (it is sequenced earlier in the commit sweep), so its ISSUE record
    // -- if this cycle produced one -- is staged by now.
    if (boundary_trace_ != nullptr) {
        boundary_trace_->commit_cycle();
    }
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
