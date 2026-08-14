#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

#include <algorithm>
#include <cassert>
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
    // Radix-2 leading-zero-skip early-out, computed timing-side, modeling a
    // standard sequential (restoring/non-restoring) FSM divider that starts at
    // the dividend's most-significant set bit and emits one quotient bit per
    // cycle down to bit 0. The iteration count is therefore the number of
    // significant dividend bits and is DIVISOR-INDEPENDENT. Only ACTIVE lanes
    // (§2.6) participate in the max-iterations reduction -- an inactive
    // lane's dividend is stale and must not lengthen the operation. For each
    // active lane:
    //   iters = msb(|dividend|) + 1            (dividend's significant-bit count)
    //   dividend == 0 -> 1                      (msb_index(0)==0, so 0+1==1)
    // Div-by-zero is NOT special-cased here: a divisor-independent FSM iterates
    // over the dividend regardless, and the architectural RV32M result (-1 /
    // dividend) is produced by the functional model, not by this timing count.
    // The per-warp count is clamp(max over active lanes, 1, kMaxDivideIterations).
    const bool is_signed = (input.decoded.muldiv_op == MulDivOp::DIV ||
                            input.decoded.muldiv_op == MulDivOp::REM);
    uint32_t warp_iters = 1;
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        if (!((input.trace.active_mask >> lane) & 1u)) continue;
        const uint32_t raw_dividend = input.trace.div_dividend[lane];
        const uint64_t dividend_mag =
            is_signed ? signed_magnitude(raw_dividend) : raw_dividend;

        const uint32_t lane_iters =
            dividend_mag == 0 ? 1u : msb_index(dividend_mag) + 1u;
        warp_iters = std::max(warp_iters, lane_iters);
    }
    return std::clamp(warp_iters, 1u, kMaxDivideIterations);
}

void DivideUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // Writes only into the staged slot.
    busy_.set_next(true);
    // Variable latency: the radix-2 early-out resolves when all lanes
    // finish; the +1 is the RTL's cursor-INIT cycle between the face and
    // the iterations (compute occupancy k + 1 — the §4.6 count k itself is
    // the iteration count).
    cycles_remaining_.set_next(compute_iterations(input) + 1);
    WritebackEntry& pr = pending_result_.next_mut();
    // A DIV/REM to x0 (rd==0) reserves no writeback slot at issue. Marking the
    // result invalid here makes evaluate()'s completion path skip the
    // completion-FIFO push, so no spurious writeback obligation reaches the
    // arbiter (mirrors the ALU/MUL/TLOOKUP x0 guard). The divider is still
    // occupied for its full iteration count.
    pr.valid = input.decoded.has_rd && input.decoded.rd != 0;
    pr.warp_id = input.warp_id;
    pr.dest_reg = input.decoded.rd;
    pr.values = input.trace.results;
    pr.source_unit = ExecUnit::DIVIDE;
    pr.pc = input.pc;
    pr.raw_instruction = input.decoded.raw;
    pr.issue_cycle = cycle;
    // Compute the reserved-slot deadline NOW (at accept), so it is independent
    // of the compute count k: the reserved writeback slot is fixed by the
    // issue cycle alone (issue + kDivideLatency + 2). logical_cycle_.next() is
    // this logical cycle's index (production calls accept() inside evaluate()
    // after the top-of-evaluate increment; unit tests calling accept()
    // directly read the seeded value, which is equally consistent). See
    // kDeadlineOffset for the +31 derivation.
    pending_deadline_.set_next(logical_cycle_.next() + kDeadlineOffset);
    // div_stats.instructions is incremented in commit() (gated on
    // accepted_this_cycle_), not here.
    accepted_this_cycle_.drive(true);
}

void DivideUnit::evaluate() {
    // Logical-clock tick. Staged here at the top; commit() holds on a
    // writeback stall, so logical_cycle_ advances exactly once per non-frozen
    // (logical) cycle. accept() reads the just-staged value (.next()) below.
    logical_cycle_.set_next(logical_cycle_.current() + 1);

    // REGISTERED opcoll->unit edge via the pull model.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::DIVIDE) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // The completion post pipe — the RTL's FIXUP and PUSH stages — advances
    // ahead of the compute body so a same-tick compute finish loads a fresh
    // count rather than decrementing it. When the pipe drains, stage the
    // FIFO push with the reserved-slot deadline (absolute logical time).
    if (post_cnt_.next() > 0) {
        post_cnt_.next_mut()--;
        if (post_cnt_.next() == 0) {
            assert(completion_fifo_.current_size() + completion_fifo_.pushes_staged()
                       < kCompletionFifoDepth &&
                   "divide completion FIFO overflow — bound is load-proof "
                   "(see spec §4.6, Completion-FIFO depth bound)");
            CompletedDivide done;
            done.result = post_result_.next();
            done.deadline = post_deadline_.next();  // fixed at accept (k-independent)
            completion_fifo_.stage_push(done);
        }
    }

    // Operates on the staged slots (seeded equal to current_* by seed_next()
    // at the top of the tick, possibly updated by accept() earlier this tick).
    // Capture the per-cycle busy flag before the body may clear next_busy_;
    // div_stats.busy_cycles is incremented at commit().
    busy_this_cycle_.drive(busy_.next());
    if (busy_.next()) {
        cycles_remaining_.next_mut()--;
        if (cycles_remaining_.next() == 0) {
            // Compute finished: free the compute slot and hand the result to
            // the post pipe ONLY if it actually writes back — a DIV/REM to
            // x0 produces no architectural write and reserved no bitmap
            // slot, so it must not enqueue a writeback obligation. The pipe
            // is single-slot by the §4.3 travel-window spacing (a successor
            // cannot complete within two cycles of this finish).
            if (pending_result_.next().valid) {
                assert(post_cnt_.next() == 0 &&
                       "divide completion post pipe collision — the §4.3 "
                       "issue spacing keeps successive completions >= 3 "
                       "cycles apart");
                post_cnt_.set_next(2);
                post_result_.set_next(pending_result_.next());
                post_deadline_.set_next(pending_deadline_.next());
            }
            busy_.set_next(false);
        }
    }
}

void DivideUnit::commit() {
    // Gated-hold on the global writeback stall. DIVIDE is not a
    // preempting source: it only retires as a winner in the arbiter's
    // due-drain / opportunistic-drain tiers, neither of which asserts a stall
    // (no loser), and it is the LOSER (holds) when a load preempts a due
    // divide. So the divide is NEVER consumed while a stall is asserted —
    // there is no winner-exemption case. On a stalled cycle hold: the
    // completion FIFO + the staged pop and all iterative state are retained
    // and re-derived identically next cycle (logical_cycle_ also holds, so
    // deadlines stay aligned with the frozen bitmap).
    if (wb_arbiter_ != nullptr && wb_arbiter_->next_writeback_stall()) {
        return;
    }

    // Apply the REGISTERED completion-FIFO pop driven by consume_result() this
    // cycle (gather-buffer-style). The pop is staged on the RegFifo and
    // commit_all() below applies it (pop-then-push). reset() the wire at the
    // cycle boundary.
    if (next_drain_.value().valid) {
        completion_fifo_.stage_pop();
    }
    next_drain_.reset();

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

    commit_all();

    // High-water mark of the committed completion-FIFO occupancy (validates
    // the §3 bound at runtime). Read after commit_all() so the just-applied
    // push/pop are reflected. sim-instrumentation.
    if (completion_fifo_.current_size() >
        stats_.divide_completion_fifo_max_occupancy) {
        stats_.divide_completion_fifo_max_occupancy =
            completion_fifo_.current_size();
    }
}

bool DivideUnit::current_has_result() const {
    // REGISTERED unit->arbiter edge — committed state. Non-empty FIFO means a
    // result is available for an opportunistic (or due) drain.
    return !completion_fifo_.current_empty();
}

bool DivideUnit::current_writeback_due() const {
    // REGISTERED unit->arbiter edge — committed state. The front MUST drain
    // this cycle iff its reserved-slot deadline has arrived in logical time.
    return !completion_fifo_.current_empty() &&
           logical_cycle_.current() >= completion_fifo_.current_front().deadline;
}

WritebackEntry DivideUnit::consume_result() {
    // Pure read of the committed FIFO front; stages the pop via next_drain_,
    // applied by commit() (mirrors LoadGatherBufferFile::consume_result
    // driving next_release_). The arbiter runs at sweep position #1 and the
    // divide unit commits later in the tick, so the staged pop lands at
    // div_->commit(), which runs before wb_arbiter_->commit() in the commit
    // sweep. Caller must check current_has_result() first.
    next_drain_.drive(DivideDrainRequest{true});
    return completion_fifo_.current_front().result;
}

} // namespace gpu_sim
