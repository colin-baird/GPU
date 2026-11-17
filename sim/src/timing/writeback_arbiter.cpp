#include "gpu_sim/timing/writeback_arbiter.h"

#include "gpu_sim/timing/issue_boundary_trace.h"

#include <cassert>

namespace gpu_sim {

WritebackArbiter::WritebackArbiter(Scoreboard& scoreboard, Stats& stats)
    : scoreboard_(scoreboard), stats_(stats) {
    register_state(&entry_, &writeback_stalled_, &was_frozen_last_cycle_);
}

void WritebackArbiter::add_source(ExecutionUnit* unit) {
    sources_.push_back(unit);
}

namespace {
// LDST-typed sources are variable latency; every other source holds a reserved bitmap slot.
// The fixed scans exclude the divide, whose reserved drain shows as current_writeback_due().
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
    // The scoreboard clear rides the registered grant (spec §4.7, §8): last cycle's winner in
    // entry_.current() clears at this cycle's edge, so the issue stage sees the register free
    // two cycles after the grant. A dest of x0 clears nothing.
    if (const auto& committed = entry_.current();
        committed.has_value() && committed->dest_reg != 0) {
        scoreboard_.clear_pending(committed->warp_id, committed->dest_reg);
    }
    entry_.set_next(std::nullopt);
    writeback_stall_event_.reset();
    busy_.reset();

    // Open the capture window (resources/trace_and_perf_counters.md §4.8) first in the sweep,
    // so this stage's records and the OperandCollector's ISSUE record share one cycle.
    if (boundary_trace_ != nullptr) {
        const uint64_t now = sim_cycle_ != nullptr ? *sim_cycle_ : 0;
        boundary_trace_->begin(now);
        boundary_trace_->begin_cycle(now);
    }

    // ---- GPRF port classification -------------------------------------------
    // The first registered LDST source with a result wins (the gather buffer is registered
    // before the SharedMemoryUnit); the loser holds, since consume_result() is a pure read.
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
    ExecutionUnit* fixed = first_fixed_with_result();
    // A buffered divide result in its reserved slot: it must drain.
    const bool div_due =
        divide != nullptr && divide->current_writeback_due();
    // A buffered divide result, eligible for an idle port.
    const bool div_front =
        divide != nullptr && divide->current_has_result();

    // The scheduler's bitmap (§4.3) matures at most one due writeback, fixed or divide, per
    // logical cycle. So at most one fixed face is valid, and a fixed face beside a due divide
    // occurs only while frozen: a skid entry held while the divide came due during the lag
    // cycle. The lattice drains the fixed entry first and the divide on the next port-free
    // cycle (spec §4.7).
    assert(count_fixed_with_result() <= 1 &&
           "scheduler bitmap must prevent fixed-vs-fixed writeback contention");
    assert((!(fixed != nullptr && div_due) || writeback_stalled_.current()) &&
           "fixed-vs-due-divide coincidence is legal only on a frozen cycle");

    // GPRF priority (spec §4.3, §4.7): a load; else a fixed unit; else a due divide; else an
    // early divide drain. A load beside a due writeback raises the stall equation. The port is
    // outside the freeze domain, so tiers 2-4 grant on frozen cycles too; that is how a skid
    // entry drains on the first cycle the load releases the port.
    ExecutionUnit* winner = nullptr;
    bool reserved_divide_drain = false;
    bool opportunistic_divide_drain = false;
    if (ldst != nullptr) {
        winner = ldst;
        if (fixed != nullptr || div_due) {
            // Registered into writeback_stalled_ below; the domain freezes next cycle.
            writeback_stall_event_.drive(true);
            stats_.fixed_writeback_preempted_cycles++;
        }
    } else if (fixed != nullptr) {
        winner = fixed;
    } else if (div_due) {
        winner = divide;
        reserved_divide_drain = true;
    } else if (div_front) {
        winner = divide;
        opportunistic_divide_drain = true;
    }
    // else: idle writeback cycle.

    if (winner != nullptr) {
        WritebackEntry entry = winner->consume_result();
        // The grant registers into entry_; its scoreboard clear is applied
        // from the committed rank at the top of next cycle's evaluate().
        entry_.set_next(entry);
        // A preemption by the SharedMemoryUnit is attributed to the scratchpad path
        // (spec §5.7).
        if (writeback_stall_event_.value() && entry.from_scratchpad) {
            stats_.smem_writeback_preempt_cycles++;
        }
        busy_.drive(true);
        if (reserved_divide_drain) {
            stats_.divide_reserved_drain_count++;
        } else if (opportunistic_divide_drain) {
            stats_.divide_opportunistic_drain_count++;
        }
        // WB record (trace_and_perf_counters.md §4.8): the winner, its registration index and
        // the winning tier.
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
            // A winner outside sources_ is a wiring error; index 0 would plausibly but wrongly
            // name the ALU.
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

    if (writeback_stall_event_.value()) {
        writeback_stalled_.set_next(true);
    }

    // WB_STALL is recorded on the frozen cycle, not on the arbitration cycle that raised the
    // equation (trace_and_perf_counters.md §4.8).
    if (writeback_stalled_.current()) {
        stats_.writeback_frozen_cycles++;
        if (boundary_trace_ != nullptr) {
            boundary_trace_->stage_wb_stall();
        }
    }

    was_frozen_last_cycle_.set_next(writeback_stalled_.current());
}

void WritebackArbiter::commit() {
    commit_all();
    // Once per real cycle. The OperandCollector commits earlier in the sweep, so its ISSUE
    // record is already staged.
    if (boundary_trace_ != nullptr) {
        boundary_trace_->commit_cycle();
    }
}

bool WritebackArbiter::next_busy() const {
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
    writeback_stall_event_.reset();
    busy_.reset();
}

void WritebackArbiter::flush() {
    reset();
}

} // namespace gpu_sim
