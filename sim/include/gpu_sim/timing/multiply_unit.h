#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <deque>

namespace gpu_sim {

class WritebackArbiter;

// Fully pipelined multiply unit (spec §4.6), mirroring rtl/core/multiply_unit.sv: a front end
// num_lanes wide drains a warp in drain_groups_ groups into a pipeline_stages_-deep pipe, with
// a result rank and a skid rank at the writeback face (spec §4.7). The scheduler spaces issues
// by drain_groups_ and reserves the writeback slot, so accept() is unconditional. commit()
// holds everything on a frozen cycle. Peer pointers are null in unit tests.
class MultiplyUnit : public ExecutionUnit, public RegisteredStage {
public:
    struct PipelineSnapshot {
        uint32_t warp_id = 0;
        uint32_t pc = 0;
        uint32_t raw_instruction = 0;
        uint8_t dest_reg = 0;
    };

    MultiplyUnit(uint32_t pipeline_stages, Stats& stats,
                 uint32_t num_lanes = kNumMultiplyLanes)
        : pipeline_stages_(pipeline_stages),
          drain_groups_(compute_multiply_drain_groups(num_lanes)),
          stats_(stats) {
        register_state(&pipeline_, &result_buffer_, &skid_buffer_);
    }

    bool current_busy() const override {
        // Work in flight: the pipeline, or a result on either writeback rank.
        return !pipeline_.current().empty() || result_buffer_.current().valid ||
               skid_buffer_.current().valid;
    }
    void set_operand_collector(class OperandCollector* opcoll) {
        opcoll_ = opcoll;
    }
    void set_writeback_arbiter(class WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

    // pipeline_ carries across cycles; the two ranks are reassigned at the top of evaluate().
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
    ExecUnit get_type() const override { return ExecUnit::MULTIPLY; }

    void accept(const DispatchInput& input, uint64_t cycle);
    bool busy() const { return !pipeline_.current().empty(); }
    uint32_t pipeline_occupancy() const { return static_cast<uint32_t>(pipeline_.current().size()); }
    std::vector<uint32_t> active_warps() const;
    std::vector<PipelineSnapshot> pipeline_snapshot() const;
    const WritebackEntry* result_entry() const {
        // Committed result rank, read by the trace path after commit().
        return result_buffer_.current().valid ? &result_buffer_.current() : nullptr;
    }

private:
    struct PipelineEntry {
        WritebackEntry wb;
        uint32_t cycles_remaining = 0;
    };

    // The selected writeback face (spec §4.7): the skid rank while the arbiter's registered
    // writeback stall is high, else the result rank (always, with no arbiter).
    const WritebackEntry& selected_face() const;

    uint32_t pipeline_stages_;  // config
    // Lane-groups a warp drains through the front end; adds (drain_groups_ - 1) cycles to each
    // op's completion.
    uint32_t drain_groups_;     // config
    Stats& stats_;              // back-pointer
    Reg<std::deque<PipelineEntry>> pipeline_;
    Reg<WritebackEntry> result_buffer_;
    // Skid rank behind result_buffer_ (spec §4.7), staged from its committed value every cycle,
    // an invalid entry included, so a consumed result is never presented again.
    Reg<WritebackEntry> skid_buffer_;

    // Per-cycle Stats samples, counted and reset at the end of an unfrozen commit().
    Wire<bool> busy_this_cycle_;
    Wire<bool> accepted_this_cycle_;
    // The arbiter's registered writeback stall, sampled once at the top of evaluate().
    Wire<bool> frozen_this_cycle_;

    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
