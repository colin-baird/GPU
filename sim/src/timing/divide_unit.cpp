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

uint32_t DivideUnit::compute_cycles(const DispatchInput& input) {
    // Narrow-datapath group schedule (spec §4.6): the warp's 32 lanes drain
    // through kNumDivideLanes iterative lanes in kDivideLaneGroups sequential
    // lane-groups. Each group with at least one ACTIVE lane (§2.6) charges
    //   1 (INIT: lane select, magnitudes, cursor load)
    // + k_g (radix-2 leading-zero-skip iterations)
    // + 1 (FIXUP: sign restore into the result rank),
    // where k_g models a sequential restoring FSM that starts at the group's
    // deepest active dividend msb and emits one quotient bit per cycle down
    // to bit 0 — so per lane iters = msb(|dividend|) + 1 (the significant-bit
    // count, DIVISOR-INDEPENDENT; a zero dividend takes 1), and
    // k_g = clamp(max over the group's active lanes, 1, kMaxGroupIterations).
    // Groups with no active lane are skipped at zero cost — a stale
    // masked-off dividend must not lengthen the operation. Signed ops
    // (DIV/REM) use the dividend magnitude; unsigned ops (DIVU/REMU) the raw
    // value. Div-by-zero is NOT special-cased: the FSM iterates over the
    // dividend regardless, and the architectural RV32M result (-1 / dividend)
    // is produced by the functional model, not by this timing count. A warp
    // with no active lane degenerates to K = 3 (one idle group).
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
    // Writes only into the staged slot. accept() is only reachable when the
    // unit is idle end-to-end — the scheduler's issue gate reads
    // current_busy(), which covers compute, the PUSH stage, and the buffered
    // result (no completion overlap, spec §4.3/§4.6).
    assert(!busy_.next() && post_cnt_.next() == 0 && !done_valid_.next() &&
           "divide accepted while occupied — the scheduler's full-occupancy "
           "busy gate must make this impossible");
    busy_.set_next(true);
    // Variable latency: the +2 on the per-warp group-schedule count K is the
    // accept/face cycle itself plus the operand SELECT cycle (compute
    // occupancy K + 2 — spec §4.6).
    cycles_remaining_.set_next(compute_cycles(input) + 2);
    WritebackEntry& pr = pending_result_.next_mut();
    // A DIV/REM to x0 (rd==0) reserves no writeback slot at issue. Marking the
    // result invalid here makes evaluate()'s completion path skip the
    // completion-slot load, so no spurious writeback obligation reaches the
    // arbiter (mirrors the ALU/MUL/TLOOKUP x0 guard). The divider is still
    // occupied for its full compute count.
    pr.valid = input.decoded.has_rd && input.decoded.rd != 0;
    pr.warp_id = input.warp_id;
    pr.dest_reg = input.decoded.rd;
    pr.values = input.trace.results;
    pr.source_unit = ExecUnit::DIVIDE;
    pr.pc = input.pc;
    pr.raw_instruction = input.decoded.raw;
    pr.issue_cycle = cycle;
    // Compute the reserved-slot deadline NOW (at accept), so it is independent
    // of the compute count K: the reserved writeback slot is fixed by the
    // issue cycle alone (issue + kDivideWorstCompute + 5). logical_cycle_.next()
    // is this logical cycle's index (production calls accept() inside
    // evaluate() after the top-of-evaluate increment; unit tests calling
    // accept() directly read the seeded value, which is equally consistent).
    // See kDeadlineOffset for the derivation.
    pending_deadline_.set_next(logical_cycle_.next() + kDeadlineOffset);
    // div_stats.instructions is incremented in commit() (gated on
    // accepted_this_cycle_), not here.
    accepted_this_cycle_.drive(true);
}

void DivideUnit::evaluate() {
    // Sample the arbiter's REGISTERED writeback stall ONCE, at the top of the
    // cycle (spec sec 4.7); commit() self-gates on this sample rather than
    // reading the arbiter, so this stage's commit is order-independent.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    // Logical-clock tick. Staged here at the top; commit() holds on a frozen
    // cycle, so logical_cycle_ advances exactly once per unfrozen (logical)
    // cycle. accept() reads the just-staged value (.next()) below.
    logical_cycle_.set_next(logical_cycle_.current() + 1);

    // REGISTERED opcoll->unit edge via the pull model.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::DIVIDE) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // The completion PUSH stage — the RTL's result rank -> completion-slot
    // register move — advances ahead of the compute body so a same-tick
    // compute finish loads a fresh count rather than decrementing it. When
    // the stage drains, stage the completion-slot load with the
    // reserved-slot deadline (absolute logical time).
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

    // Operates on the staged slots (seeded equal to current_* by seed_next()
    // at the top of the tick, possibly updated by accept() earlier this tick).
    // Capture the per-cycle busy flag before the body may clear next_busy_;
    // div_stats.busy_cycles is incremented at commit().
    busy_this_cycle_.drive(busy_.next());
    if (busy_.next()) {
        cycles_remaining_.next_mut()--;
        if (cycles_remaining_.next() == 0) {
            // Compute finished: free the compute slot and hand the result to
            // the PUSH stage ONLY if it actually writes back — a DIV/REM to
            // x0 produces no architectural write and reserved no bitmap
            // slot, so it must not enqueue a writeback obligation. The stage
            // is free by construction: the full-occupancy busy gate keeps a
            // successor out until the previous result drains.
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
    // The completion-slot clear driven by consume_result() this cycle
    // (gather-buffer-style) is EXEMPT from the freeze, so it is applied ABOVE
    // the gate below — including its own latch, because commit_all() does not
    // run on a frozen cycle. The exemption is required (spec sec 4.7): the
    // writeback port keeps working while the domain is frozen, so a held DUE
    // divide CAN be granted on a frozen cycle. A gated clear would leave the
    // slot occupied, re-present the same result next cycle (a double drain)
    // and wedge the scheduler on the unit's full-occupancy busy gate. The
    // clear cannot race the PUSH stage's completion-slot load: that load
    // asserts the slot is empty, and the busy gate keeps a successor out until
    // the buffered result has drained, so the two never stage this Reg on the
    // same cycle. reset() the wire at the cycle boundary.
    if (next_drain_.value().valid) {
        done_valid_.set_next(false);
        done_valid_.commit();
    }
    next_drain_.reset();

    // Freeze self-gate, reading the sample evaluate() took at the top of this
    // same tick. On a frozen cycle hold: the completion slot's payload and all
    // iterative state are retained and re-derived identically next cycle
    // (logical_cycle_ also holds, so the deadline stays aligned with the frozen
    // bitmap).
    if (frozen_this_cycle_.value()) {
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
    frozen_this_cycle_.reset();

    commit_all();
}

bool DivideUnit::current_has_result() const {
    // REGISTERED unit->arbiter edge — committed state. An occupied completion
    // slot means a result is available for an opportunistic (or due) drain.
    return done_valid_.current();
}

bool DivideUnit::current_writeback_due() const {
    // REGISTERED unit->arbiter edge — committed state. The buffered result
    // MUST drain this cycle iff its reserved-slot deadline has arrived in
    // logical time.
    return done_valid_.current() &&
           logical_cycle_.current() >= done_.current().deadline;
}

WritebackEntry DivideUnit::consume_result() {
    // Pure read of the committed completion slot; stages the clear via
    // next_drain_, applied by commit() (mirrors LoadGatherBufferFile::
    // consume_result driving next_release_). The arbiter runs at sweep
    // position #1 and the divide unit commits later in the tick, so the
    // staged clear lands at div_->commit(), which runs before
    // wb_arbiter_->commit() in the commit sweep. Caller must check
    // current_has_result() first.
    next_drain_.drive(DivideDrainRequest{true});
    return done_.current().result;
}

} // namespace gpu_sim
