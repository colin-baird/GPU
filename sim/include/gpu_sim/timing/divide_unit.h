#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"

namespace gpu_sim {

class WritebackArbiter;

class DivideUnit : public ExecutionUnit, public RegisteredStage {
public:
    explicit DivideUnit(Stats& stats) : stats_(stats) {
        register_state(&busy_, &cycles_remaining_, &pending_result_,
                       &result_buffer_);
    }

    bool current_busy() const override {
        return busy_.current() || result_buffer_.current().valid;
    }

    // Nullptr-tolerant back-pointers for unit tests.
    void set_operand_collector(class OperandCollector* opcoll) {
        opcoll_ = opcoll;
    }
    void set_writeback_arbiter(class WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

    // Re-establish the carry-forward iterative state at the top of the
    // tick. busy_, cycles_remaining_, pending_result_ are genuine
    // multi-cycle carry-forward. seed_all() also seeds result_buffer_; that
    // is byte-identical because evaluate() unconditionally restages it
    // (WritebackEntry{}) at its top before any conditional write.
    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override {
        reset_all();
        busy_this_cycle_.reset();
        accepted_this_cycle_.reset();
        consumed_this_cycle_.reset();
    }
    bool current_has_result() const override;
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
        // The result buffer is a plain double-buffered pipeline register.
        // The trace path runs after commit(), so it reads the committed slot.
        return result_buffer_.current().valid ? &result_buffer_.current() : nullptr;
    }

private:
    // kDivideLatency (execution_unit.h) is the MAX divide iteration count —
    // the clamp upper bound for the radix-2 early-out, NOT a fixed latency.
    static constexpr uint32_t kMaxDivideIterations = kDivideLatency;

    // Radix-2 early-out iteration count for one warp. Reads the raw per-lane
    // operands captured by the functional model on the DIV path and selects
    // signed/unsigned magnitudes via the decoded muldiv_op. The iteration
    // count is clamp(max over lanes of iters(lane), 1, kMaxDivideIterations).
    // This iteration-count POLICY lives entirely in the timing model.
    static uint32_t compute_iterations(const DispatchInput& input);

    Stats& stats_;
    // Every cross-cycle field is a Reg<T>.
    Reg<bool> busy_;
    Reg<uint32_t> cycles_remaining_;
    Reg<WritebackEntry> pending_result_;
    Reg<WritebackEntry> result_buffer_;

    // Per-cycle scratch flags for Stats relocation. evaluate() assigns
    // busy_this_cycle_ fresh; accept() sets accepted_this_cycle_. Both
    // consumed at commit() so a re-evaluated stalled cycle does not
    // double-count div_stats.
    Wire<bool> busy_this_cycle_;
    Wire<bool> accepted_this_cycle_;

    // COMBINATIONAL-backward winner-exemption wire. Driven true inside
    // consume_result() when the arbiter consumes this unit's result this
    // cycle (DIVIDE won the writeback port). commit() reads it: if set, the
    // divide unit ADVANCES (flips its registers and clears result_buffer_)
    // even though next_writeback_stall() is asserted to hold the losing
    // fixed unit — exactly mirroring the gather buffer's next_release_
    // winner exemption. Without this the global writeback-stall freeze would
    // retain the already-consumed result and re-present it next cycle =>
    // double writeback. End-of-commit reset convention (intra-class signal
    // driven during the arbiter's consume and consumed at this unit's
    // commit()), matching busy_this_cycle_ / accepted_this_cycle_.
    Wire<bool> consumed_this_cycle_;

    // Nullptr-tolerant back-pointers for unit tests.
    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
