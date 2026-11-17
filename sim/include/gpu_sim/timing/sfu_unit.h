#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"

namespace gpu_sim {

class WritebackArbiter;

// Special Function Unit timing (spec §2.3, §4.6), mirroring rtl/core/sfu_unit.sv: raw TLOOKUP
// (function ID 0) and the PWL functions (IDs 1..15), whose results the functional model owns.
// A single busy slot counts down occupancy_ cycles, then the result passes to a result rank
// with a skid rank behind it (spec §4.7). The scheduler spaces issues by the same occupancy.
// commit() holds everything on a frozen cycle. Peer pointers are null in unit tests.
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

    void set_operand_collector(class OperandCollector* opcoll) {
        opcoll_ = opcoll;
    }
    void set_writeback_arbiter(class WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

    // busy_, cycles_remaining_ and pending_result_ carry across cycles; the two ranks are
    // reassigned at the top of evaluate().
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
        // Committed result rank, read by the trace path after commit().
        return result_buffer_.current().valid ? &result_buffer_.current() : nullptr;
    }

private:
    // The selected writeback face (spec §4.7): the skid rank while the arbiter's registered
    // writeback stall is high, else the result rank (always, with no arbiter).
    const WritebackEntry& selected_face() const;

    // Function ID for the per-function stats: 0 for TLOOKUP, else the decoded sfu_func_id.
    static uint8_t func_id_of(const DecodedInstruction& d) {
        return d.type == InstructionType::SFU ? d.sfu_func_id : uint8_t{0};
    }

    // compute_sfu_occupancy(num_sfu_lanes).
    uint32_t occupancy_;        // config

    Stats& stats_;
    Reg<bool> busy_;
    Reg<uint32_t> cycles_remaining_;
    Reg<WritebackEntry> pending_result_;
    Reg<WritebackEntry> result_buffer_;
    // Skid rank behind result_buffer_ (spec §4.7), staged from its committed value every cycle,
    // an invalid entry included, so a consumed result is never presented again.
    Reg<WritebackEntry> skid_buffer_;

    // Per-cycle Stats samples, counted at an unfrozen commit().
    Wire<bool> busy_this_cycle_;
    Wire<bool> accepted_this_cycle_;
    Wire<uint8_t> accepted_func_id_;
    // The arbiter's registered writeback stall, sampled once at the top of evaluate().
    Wire<bool> frozen_this_cycle_;

    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
