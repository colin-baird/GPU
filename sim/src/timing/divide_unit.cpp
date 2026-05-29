#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

#include <algorithm>
#include <cstdint>

namespace gpu_sim {

namespace {
// Index of the most-significant set bit (0-based). msb(0) is unused by the
// caller (the dividend==0 / divisor==0 edge cases are handled before this is
// called for a meaningful magnitude); defined to return 0 for safety.
uint32_t msb_index(uint64_t x) {
    if (x == 0) return 0;
    uint32_t idx = 0;
    while (x > 1) {
        x >>= 1;
        ++idx;
    }
    return idx;
}

// 64-bit magnitude of a 32-bit value interpreted as signed. Handles INT_MIN
// correctly: |INT_MIN| = 0x80000000 fits in 64 bits with msb = 31.
uint64_t signed_magnitude(uint32_t raw) {
    int32_t s = static_cast<int32_t>(raw);
    if (s < 0) {
        return static_cast<uint64_t>(-static_cast<int64_t>(s));
    }
    return static_cast<uint64_t>(s);
}
}  // namespace

uint32_t DivideUnit::compute_iterations(const DispatchInput& input) {
    // Radix-2 early-out, computed timing-side. All 32 lanes are active (the
    // spec has no divergence). For each lane:
    //   divisor == 0           -> kMaxDivideIterations (quotient all-ones; the
    //                             divider emits all 32 bits; matches RV32M
    //                             div-by-zero semantics)
    //   dividend == 0          -> 1 iteration
    //   |dividend| < |divisor| -> 1 iteration (the max(1,...) yields this)
    //   otherwise              -> msb(|dividend|) - msb(|divisor|) + 1
    // The per-warp count is clamp(max over lanes, 1, kMaxDivideIterations).
    const bool is_signed = (input.decoded.muldiv_op == MulDivOp::DIV ||
                            input.decoded.muldiv_op == MulDivOp::REM);
    uint32_t warp_iters = 1;
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        const uint32_t raw_dividend = input.trace.div_dividend[lane];
        const uint32_t raw_divisor = input.trace.div_divisor[lane];

        uint64_t dividend_mag;
        uint64_t divisor_mag;
        if (is_signed) {
            dividend_mag = signed_magnitude(raw_dividend);
            divisor_mag = signed_magnitude(raw_divisor);
        } else {
            dividend_mag = raw_dividend;
            divisor_mag = raw_divisor;
        }

        uint32_t lane_iters;
        if (divisor_mag == 0) {
            lane_iters = kMaxDivideIterations;
        } else if (dividend_mag == 0) {
            lane_iters = 1;
        } else {
            const int32_t diff = static_cast<int32_t>(msb_index(dividend_mag)) -
                                 static_cast<int32_t>(msb_index(divisor_mag)) + 1;
            lane_iters = diff < 1 ? 1u : static_cast<uint32_t>(diff);
        }
        warp_iters = std::max(warp_iters, lane_iters);
    }
    return std::clamp(warp_iters, 1u, kMaxDivideIterations);
}

void DivideUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // Writes only into the staged slot.
    busy_.set_next(true);
    // Variable latency: the radix-2 early-out resolves when all lanes finish.
    cycles_remaining_.set_next(compute_iterations(input));
    WritebackEntry& pr = pending_result_.next_mut();
    pr.valid = true;
    pr.warp_id = input.warp_id;
    pr.dest_reg = input.decoded.rd;
    pr.values = input.trace.results;
    pr.source_unit = ExecUnit::DIVIDE;
    pr.pc = input.pc;
    pr.raw_instruction = input.decoded.raw;
    pr.issue_cycle = cycle;
    // div_stats.instructions is incremented in commit() (gated on
    // accepted_this_cycle_), not here.
    accepted_this_cycle_.drive(true);
}

void DivideUnit::evaluate() {
    // REGISTERED opcoll->unit edge via the pull model.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::DIVIDE) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // Operates on the staged slots (seeded equal to current_* by seed_next()
    // at the top of the tick, possibly updated by accept() earlier this tick).
    // The result buffer is a plain double-buffered pipeline register —
    // assign it fresh every cycle.
    result_buffer_.set_next(WritebackEntry{});
    // Capture the per-cycle busy flag before the body may clear next_busy_;
    // div_stats.busy_cycles is incremented at commit().
    busy_this_cycle_.drive(busy_.next());
    if (busy_.next()) {
        cycles_remaining_.next_mut()--;
        if (cycles_remaining_.next() == 0) {
            result_buffer_.set_next(pending_result_.next());
            busy_.set_next(false);
        }
    }
}

void DivideUnit::commit() {
    // Winner-vs-loser freeze. DIVIDE is a variable-latency writeback source
    // that PREEMPTS fixed units (ranking below LDST). The arbiter's
    // writeback_stall_ is a GLOBAL one-cycle freeze every stage gates on. Two
    // cases for this unit:
    //
    //   (a) DIVIDE WON and was consumed (consumed_this_cycle_ set by
    //       consume_result()). The global stall is asserted to hold the
    //       LOSING fixed unit, but freezing the winning divide here would
    //       retain its already-consumed result in result_buffer_ to be
    //       re-consumed next cycle => DOUBLE WRITEBACK. So the winner is
    //       EXEMPT: advance/flip normally, IGNORING the stall. The
    //       evaluate-staged WritebackEntry{} clears result_buffer_ on the
    //       flip. This mirrors the gather buffer's next_release_ exemption.
    //
    //   (b) DIVIDE LOST / was preempted (stall asserted, not consumed). Hold:
    //       early-return without flipping, so result_buffer_ + the iterative
    //       state are retained and re-presented next cycle.
    //
    // A fixed unit only wins when no LDST and no DIVIDE has a result, so a
    // fixed winner never coincides with an asserted stall — hence ALU/MUL/
    // TLOOKUP need no analogous exemption.
    const bool won_this_cycle = consumed_this_cycle_.value();
    if (!won_this_cycle && wb_arbiter_ != nullptr &&
        wb_arbiter_->next_writeback_stall()) {
        return;
    }

    // Both per-cycle flags are consumed and cleared at commit() so a
    // commit() not preceded by an evaluate() never re-counts a stale flag.
    if (busy_this_cycle_.value()) {
        stats_.div_stats.busy_cycles++;
    }
    if (accepted_this_cycle_.value()) {
        stats_.div_stats.instructions++;
    }
    busy_this_cycle_.reset();
    accepted_this_cycle_.reset();
    consumed_this_cycle_.reset();

    commit_all();
}

bool DivideUnit::current_has_result() const {
    // REGISTERED unit->arbiter edge — committed state.
    return result_buffer_.current().valid;
}

WritebackEntry DivideUnit::consume_result() {
    // Reads committed result-buffer state. As a variable-latency source that
    // can win the port while the global writeback stall holds a losing fixed
    // unit, it drives consumed_this_cycle_ so commit() exempts the winning
    // unit from the freeze (mirrors LoadGatherBufferFile::consume_result
    // driving next_release_). The arbiter runs at sweep position #1 and the
    // units evaluate/commit later in the tick, so the wire is observed by
    // this unit's commit() the same cycle.
    consumed_this_cycle_.drive(true);
    return result_buffer_.current();
}

} // namespace gpu_sim
