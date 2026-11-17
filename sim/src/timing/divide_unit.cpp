#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

#include <algorithm>
#include <cassert>
#include <cstdint>

namespace gpu_sim {

namespace {
// Index of the most-significant set bit; 0 for x == 0.
uint32_t msb_index(uint64_t x) {
    if (x == 0) return 0;
    uint32_t idx = 0;
    while (x > 1) {
        x >>= 1;
        ++idx;
    }
    return idx;
}

// Magnitude of a signed 32-bit value; |INT_MIN| fits in 64 bits.
uint64_t signed_magnitude(uint32_t raw) {
    int32_t s = static_cast<int32_t>(raw);
    if (s < 0) {
        return static_cast<uint64_t>(-static_cast<int64_t>(s));
    }
    return static_cast<uint64_t>(s);
}
}  // namespace

uint32_t DivideUnit::compute_cycles(const DispatchInput& input) {
    // Spec §4.6. Each group with an active lane (§2.6) charges INIT + k_g + FIXUP. k_g models a
    // restoring FSM that starts at the deepest active dividend msb: msb(|dividend|) + 1
    // iterations per lane (1 for zero), independent of the divisor, maximized over the group
    // and clamped to [1, kMaxGroupIterations]. Masked-off lanes cost nothing. Divide-by-zero is
    // not special-cased; the functional model produces its result.
    const bool is_signed = (input.decoded.muldiv_op == MulDivOp::DIV ||
                            input.decoded.muldiv_op == MulDivOp::REM);
    uint32_t warp_cycles = 0;
    for (uint32_t group = 0; group < kDivideLaneGroups; ++group) {
        uint32_t group_iters = 0;
        bool group_active = false;
        for (uint32_t slot = 0; slot < kNumDivideLanes; ++slot) {
            const uint32_t lane = group * kNumDivideLanes + slot;
            if (lane >= WARP_SIZE) break;
            if (!((input.trace.active_mask >> lane) & 1u)) continue;
            group_active = true;
            const uint32_t raw_dividend = input.trace.div_dividend[lane];
            const uint64_t dividend_mag =
                is_signed ? signed_magnitude(raw_dividend) : raw_dividend;
            const uint32_t lane_iters =
                dividend_mag == 0 ? 1u : msb_index(dividend_mag) + 1u;
            group_iters = std::max(group_iters, lane_iters);
        }
        if (group_active) {
            warp_cycles += std::clamp(group_iters, 1u, kMaxGroupIterations) + 2;
        }
    }
    return warp_cycles == 0 ? 3u : warp_cycles;
}

void DivideUnit::accept(const DispatchInput& input, uint64_t cycle) {
    assert(!busy_.next() && post_cnt_.next() == 0 && !done_valid_.next() &&
           "divide accepted while occupied — the scheduler's full-occupancy "
           "busy gate must make this impossible");
    busy_.set_next(true);
    // +2: the accept/face cycle and the operand-select cycle (spec §4.6).
    cycles_remaining_.set_next(compute_cycles(input) + 2);
    WritebackEntry& pr = pending_result_.next_mut();
    // A write to x0 reserved no writeback slot, so it skips the completion slot; the divider
    // is still occupied for its full count.
    pr.valid = input.decoded.has_rd && input.decoded.rd != 0;
    pr.warp_id = input.warp_id;
    pr.dest_reg = input.decoded.rd;
    pr.values = input.trace.results;
    pr.source_unit = ExecUnit::DIVIDE;
    pr.pc = input.pc;
    pr.raw_instruction = input.decoded.raw;
    pr.issue_cycle = cycle;
    // logical_cycle_.next() is this cycle's index: evaluate() stages it before accept(), and a
    // unit test calling accept() directly reads the seeded value.
    pending_deadline_.set_next(logical_cycle_.next() + kDeadlineOffset);
    accepted_this_cycle_.drive(true);
}

void DivideUnit::evaluate() {
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    logical_cycle_.set_next(logical_cycle_.current() + 1);

    // REGISTERED opcoll->unit edge via the pull model.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::DIVIDE) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // The push stage advances before the compute body, so a compute finish this cycle loads a
    // fresh count rather than decrementing it.
    if (post_cnt_.next() > 0) {
        post_cnt_.next_mut()--;
        if (post_cnt_.next() == 0) {
            assert(!done_valid_.next() &&
                   "divide completion slot occupied at load — the "
                   "full-occupancy busy gate keeps a successor out until "
                   "the previous result drains");
            done_valid_.set_next(true);
            CompletedDivide& done = done_.next_mut();
            done.result = post_result_.next();
            done.deadline = post_deadline_.next();  // fixed at accept (K-independent)
        }
    }

    // Sampled before the body may clear busy_.
    busy_this_cycle_.drive(busy_.next());
    if (busy_.next()) {
        cycles_remaining_.next_mut()--;
        if (cycles_remaining_.next() == 0) {
            // Only a result that writes back enters the push stage.
            if (pending_result_.next().valid) {
                assert(post_cnt_.next() == 0 &&
                       "divide PUSH stage collision — the full-occupancy "
                       "busy gate keeps successive completions apart");
                post_cnt_.set_next(1);
                post_result_.set_next(pending_result_.next());
                post_deadline_.set_next(pending_deadline_.next());
            }
            busy_.set_next(false);
        }
    }
}

void DivideUnit::commit() {
    // The completion-slot clear is exempt from the freeze, so it applies, with its own latch,
    // above the gate (spec §4.7). It never races the push stage's slot load, which asserts the
    // slot empty.
    if (next_drain_.value().valid) {
        done_valid_.set_next(false);
        done_valid_.commit();
    }
    next_drain_.reset();

    // A frozen cycle holds everything else, logical_cycle_ included, so the deadline stays
    // aligned with the frozen bitmap.
    if (frozen_this_cycle_.value()) {
        return;
    }

    if (busy_this_cycle_.value()) {
        stats_.div_stats.busy_cycles++;
    }
    if (accepted_this_cycle_.value()) {
        stats_.div_stats.instructions++;
    }
    busy_this_cycle_.reset();
    accepted_this_cycle_.reset();
    frozen_this_cycle_.reset();

    commit_all();
}

bool DivideUnit::current_has_result() const {
    return done_valid_.current();
}

bool DivideUnit::current_writeback_due() const {
    return done_valid_.current() &&
           logical_cycle_.current() >= done_.current().deadline;
}

WritebackEntry DivideUnit::consume_result() {
    // Pure read; the clear lands at this unit's commit(). The caller checks
    // current_has_result() first.
    next_drain_.drive(DivideDrainRequest{true});
    return done_.current().result;
}

} // namespace gpu_sim
