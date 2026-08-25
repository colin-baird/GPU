#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"

namespace gpu_sim {

class WritebackArbiter;

// Special Function Unit (spec sec 2.3). Executes both the raw TLOOKUP table
// read (function ID 0) and the unified PWL special functions (function IDs
// 1..15) — the functional model owns the bit-exact result; this unit models
// only the timing. Structurally it is a single busy slot, a result rank with
// a skid rank behind it (spec sec 4.7), a freeze self-gate, and the x0
// writeback guard.
// The busy occupancy is RUNTIME:
// compute_sfu_occupancy(num_sfu_lanes) = ceil(WARP_SIZE / num_sfu_lanes) group
// cycles + SFU_PIPE_DEPTH (24 at the default 2 lanes), armed like MULTIPLY's
// runtime drain spacing rather than a compile-time constant.
class SfuUnit : public ExecutionUnit, public RegisteredStage {
public:
    SfuUnit(Stats& stats, uint32_t num_sfu_lanes = kNumSfuLanes)
        : occupancy_(compute_sfu_occupancy(num_sfu_lanes)), stats_(stats) {
        register_state(&busy_, &cycles_remaining_, &pending_result_,
                       &result_buffer_, &skid_buffer_);
    }

    bool current_busy() const override {
        return busy_.current() || result_buffer_.current().valid ||
               skid_buffer_.current().valid;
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
    // multi-cycle carry-forward. seed_all() also seeds result_buffer_ and
    // skid_buffer_; that is byte-identical because evaluate() unconditionally
    // restages both at its top before any conditional write.
    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override {
        reset_all();
        busy_this_cycle_.reset();
        accepted_this_cycle_.reset();
        frozen_this_cycle_.reset();
    }
    bool current_has_result() const override;
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::SFU; }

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
    // The SELECTED writeback face this cycle (spec sec 4.7): the skid rank
    // while the arbiter's REGISTERED writeback stall is high, the result rank
    // while it is low. Defined in the .cpp, which has the arbiter's complete
    // type. With no arbiter wired (isolated unit tests) the result rank is
    // always selected.
    const WritebackEntry& selected_face() const;

    // SFU function ID of an accepted op, for the per-function instruction
    // stats: 0 for raw TLOOKUP (InstructionType::TLOOKUP), the decoded
    // sfu_func_id for InstructionType::SFU.
    static uint8_t func_id_of(const DecodedInstruction& d) {
        return d.type == InstructionType::SFU ? d.sfu_func_id : uint8_t{0};
    }

    // Per-warp busy occupancy: compute_sfu_occupancy(num_sfu_lanes). Runtime-
    // configured at construction (default 24 at 2 lanes), the SFU analog of
    // MultiplyUnit::drain_groups_.
    uint32_t occupancy_;        // config

    Stats& stats_;
    // Every cross-cycle field is a Reg<T>.
    Reg<bool> busy_;
    Reg<uint32_t> cycles_remaining_;
    Reg<WritebackEntry> pending_result_;
    Reg<WritebackEntry> result_buffer_;
    // The SKID rank behind result_buffer_ (spec sec 4.7). evaluate() stages it
    // from result_buffer_'s committed value UNCONDITIONALLY, so on every
    // unfrozen edge it captures exactly what result_buffer_'s overwrite would
    // otherwise have discarded — copying an INVALID entry matters as much as
    // copying a valid one, because that is what stops a consumed entry from
    // ever being re-presented as a stale skid. At the default geometry the
    // SFU's per-warp occupancy is far wider than any observed freeze run, so
    // this rank is never expected to hold a second live entry; it is built
    // uniformly on all three fixed units rather than resting on that cadence
    // argument.
    Reg<WritebackEntry> skid_buffer_;

    // Per-cycle scratch flags for Stats relocation. evaluate() assigns
    // busy_this_cycle_; accept() sets accepted_this_cycle_ / accepted_func_id_.
    // Both consumed at commit() so a re-evaluated frozen cycle does not
    // double-count sfu_stats.
    Wire<bool> busy_this_cycle_;
    Wire<bool> accepted_this_cycle_;
    Wire<uint8_t> accepted_func_id_;
    // This cycle's sample of the arbiter's REGISTERED writeback stall, taken
    // ONCE at the top of evaluate(); commit() self-gates on it rather than
    // reading the arbiter, so this stage's commit is order-independent.
    Wire<bool> frozen_this_cycle_;

    // Nullptr-tolerant back-pointers for unit tests.
    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
