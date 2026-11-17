#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"

namespace gpu_sim {

class WritebackArbiter;

// The finished divide in the unit's single completion slot. `deadline` is the logical_cycle_
// value at or after which it is due: it must drain then to land in its reserved slot
// (kIssueToWritebackOffset[DIVIDE]); before that it drains into any idle writeback cycle.
struct CompletedDivide {
    WritebackEntry result;
    uint64_t deadline = 0;
};

// Completion-slot clear staged by consume_result() and applied at commit().
struct DivideDrainRequest {
    bool valid = false;
};

// Divide unit (spec §4.6), mirroring rtl/core/divide_unit.sv: kNumDivideLanes iterative lanes
// drain a warp in sequential lane-groups of data-dependent length, then a one-stage push moves
// the result into a single completion slot. It holds one divide at a time and reports busy
// until that result drains; the result reserves a worst-case writeback slot and drains
// opportunistically before it. commit() holds on a frozen cycle except for the completion-slot
// clear, which the arbiter may grant while frozen (spec §4.7). Peer pointers are null in unit
// tests.
class DivideUnit : public ExecutionUnit, public RegisteredStage {
public:
    explicit DivideUnit(Stats& stats) : stats_(stats) {
        register_state(&busy_, &cycles_remaining_, &pending_result_,
                       &pending_deadline_, &post_cnt_, &post_result_,
                       &post_deadline_, &done_valid_, &done_, &logical_cycle_);
    }

    // Full occupancy: compute, the push stage, or a buffered result (spec §4.3, §4.6).
    bool current_busy() const override {
        return busy_.current() || post_cnt_.current() > 0 ||
               done_valid_.current();
    }

    void set_operand_collector(class OperandCollector* opcoll) {
        opcoll_ = opcoll;
    }
    void set_writeback_arbiter(class WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override {
        reset_all();
        busy_this_cycle_.reset();
        accepted_this_cycle_.reset();
        next_drain_.reset();
        frozen_this_cycle_.reset();
    }
    bool current_has_result() const override;
    // A finished result in the push stage, not yet in the completion slot.
    bool current_post_pending() const { return post_cnt_.current() > 0; }
    // The buffered result's deadline has arrived; it must drain this cycle.
    bool current_writeback_due() const override;
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::DIVIDE; }

    void accept(const DispatchInput& input, uint64_t cycle);
    bool busy() const { return busy_.current(); }
    uint32_t current_cycles_remaining() const { return cycles_remaining_.current(); }
    std::optional<uint32_t> active_warp() const {
        if (!busy_.current()) return std::nullopt;
        return pending_result_.current().warp_id;
    }
    const WritebackEntry* pending_entry() const {
        return busy_.current() ? &pending_result_.current() : nullptr;
    }
    const WritebackEntry* result_entry() const {
        // Committed completion slot, read by the trace path after commit(); null when empty.
        return done_valid_.current() ? &done_.current().result : nullptr;
    }

private:
    static constexpr uint32_t kMaxGroupIterations = kDivideLatency;

    // Logical cycles from accept to the reserved-slot deadline. Evaluated at L and accepted at
    // L+4 with logical index n, a divide ends compute at L+K+5 and commits into the slot at
    // L+K+6 with index n+K+2, which the arbiter compares at L+K+7. A worst-case result
    // (K = kDivideWorstCompute) must be due at once, so the deadline is n + kDivideWorstCompute
    // + 2 for every K, giving slack kDivideWorstCompute - K.
    static constexpr uint32_t kDeadlineOffset = kDivideWorstCompute + 2;

    // Per-warp compute count K: the sum over groups with an active lane of (k_g + 2), k_g the
    // group's clamped radix-2 iteration count; 3 when no lane is active.
    static uint32_t compute_cycles(const DispatchInput& input);

    Stats& stats_;
    Reg<bool> busy_;
    Reg<uint32_t> cycles_remaining_;
    Reg<WritebackEntry> pending_result_;
    // Deadline of the in-flight divide, fixed at accept() so it does not depend on K.
    Reg<uint64_t> pending_deadline_;
    // One-stage push from the result rank into the completion slot: set to 1 when compute
    // finishes; the slot loads when it reaches 0.
    Reg<uint32_t> post_cnt_;
    Reg<WritebackEntry> post_result_;
    Reg<uint64_t> post_deadline_;
    // The completion slot; while occupied the unit reports busy.
    Reg<bool> done_valid_;
    Reg<CompletedDivide> done_;
    // Advances once per unfrozen cycle, in step with the scheduler's writeback bitmap.
    Reg<uint64_t> logical_cycle_;

    // Per-cycle Stats samples, counted at an unfrozen commit().
    Wire<bool> busy_this_cycle_;
    Wire<bool> accepted_this_cycle_;
    // The arbiter's registered writeback stall, sampled once at the top of evaluate().
    Wire<bool> frozen_this_cycle_;

    // Driven by consume_result(); commit() applies it even on a frozen cycle, since a gated
    // clear would drain a held due divide twice (spec §4.7). One per cycle: one arbiter port.
    Wire<DivideDrainRequest> next_drain_;

    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
