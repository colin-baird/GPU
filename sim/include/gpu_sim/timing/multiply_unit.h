#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <deque>

namespace gpu_sim {

class WritebackArbiter;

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
        // The scheduler does not poll this — MULTIPLY's input-side structural
        // hazard (the num_lanes-wide front end draining a warp over
        // drain_groups_ cycles) is enforced by the scheduler's own
        // multiply_iteration_latency_ countdown, and its writeback hazard by
        // the bitmap. current_busy() serves only the panic-drain query
        // (execution_units_drained / pipeline_drained), which needs "is any
        // work still in flight": committed pipeline non-empty, or a committed
        // result not yet retired on EITHER writeback rank.
        return !pipeline_.current().empty() || result_buffer_.current().valid ||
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

    // MULTIPLY is GPRF-MUL-only.
    // Re-establish the carry-forward pipeline state at the top of the tick.
    // evaluate() consumes the prior-cycle pipeline state (decrements
    // cycles_remaining, shifts the deque), so the pipeline_ deque is genuine
    // multi-cycle carry-forward. seed_all() also seeds result_buffer_ and
    // skid_buffer_; that is byte-identical because evaluate() unconditionally
    // reassigns both at the top before any conditional write — see
    // multiply_unit.cpp::evaluate().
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
        // The result buffer is a plain double-buffered pipeline register.
        // The trace path runs after commit(), so it reads the committed slot.
        return result_buffer_.current().valid ? &result_buffer_.current() : nullptr;
    }

private:
    struct PipelineEntry {
        WritebackEntry wb;
        uint32_t cycles_remaining = 0;
    };

    // The SELECTED writeback face this cycle (spec sec 4.7): the skid rank
    // while the arbiter's REGISTERED writeback stall is high, the result rank
    // while it is low. Defined in the .cpp, which has the arbiter's complete
    // type. With no arbiter wired (isolated unit tests) the result rank is
    // always selected.
    const WritebackEntry& selected_face() const;

    uint32_t pipeline_stages_;  // config
    // ceil(WARP_SIZE / num_lanes): lane-groups a warp drains through the
    // front end. Adds (drain_groups_ - 1) cycles to each op's completion (the
    // last group enters the pipeline that much after accept). Like
    // LdStUnit::accept(), accept() itself is unconditional — the scheduler's
    // issue-spacing countdown guarantees the front end has freed; an unspaced
    // accept (impossible from the integrated scheduler) would overlap drains
    // the physical front end cannot.
    uint32_t drain_groups_;     // config
    Stats& stats_;              // back-pointer
    // The multiply pipeline and the two writeback ranks are all Reg<T>.
    // accept() / evaluate() write only the staged slots; commit() latches.
    // The result buffer is a plain double-buffered pipeline register —
    // current_has_result() and consume_result() read the committed SELECTED
    // face (REGISTERED unit->arbiter edge; see selected_face()), result_entry()
    // reads the result rank, and consume_result() is a pure read.
    // current_busy() reads committed state (the panic-drain query).
    Reg<std::deque<PipelineEntry>> pipeline_;
    Reg<WritebackEntry> result_buffer_;
    // The SKID rank behind result_buffer_ (spec sec 4.7). evaluate() stages it
    // from result_buffer_'s committed value UNCONDITIONALLY, so on every
    // unfrozen edge it captures exactly what result_buffer_'s overwrite would
    // otherwise have discarded — copying an INVALID entry matters as much as
    // copying a valid one, because that is what stops a consumed entry from
    // ever being re-presented as a stale skid. At the default geometry only
    // the ALU can ever fill this rank (MULTIPLY's issue spacing is wider than
    // any observed freeze run), but the rank is built uniformly on all three
    // fixed units rather than resting on a cadence argument.
    Reg<WritebackEntry> skid_buffer_;

    // Per-cycle scratch flags for Stats relocation. evaluate() drives
    // busy_this_cycle_ (pipeline-non-empty); accept() drives
    // accepted_this_cycle_. Both consumed at commit() to perform the
    // mul_stats increments. Reset at the top of evaluate() so a no-accept
    // cycle defaults to false.
    Wire<bool> busy_this_cycle_;
    Wire<bool> accepted_this_cycle_;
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
