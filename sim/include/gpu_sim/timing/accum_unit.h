#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <deque>

namespace gpu_sim {

class WritebackArbiter;

// The ACCUM execution unit — the SOLE fixed-latency accumulator-file writer.
// VDOT8 (packed INT8 dot-product accumulate) and MOV_G2A (gpr -> accumulator
// move) both run here. Modelled on MultiplyUnit (a pipelined deque + a single
// result buffer, MULTIPLY-style pop + pure-read consume_result()) because the
// two share DSP-pipeline timing, but every result is accumulator-destined:
// accept() routes the destination to the accumulator file (route_dest(true,
// ...)) and the arbiter retires it on the separate accumulator writeback port.
// The unit reserves no GPRF writeback-bitmap slot (kIssueToWritebackOffset
// [ACCUM] == 0); its latency is internal to this pipeline.
class AccumUnit : public ExecutionUnit, public RegisteredStage {
public:
    AccumUnit(uint32_t pipeline_stages, Stats& stats)
        : pipeline_stages_(pipeline_stages), stats_(stats) {
        register_state(&pipeline_, &result_buffer_);
    }

    bool current_busy() const override {
        // The scheduler does not poll this — ACCUM is fully pipelined
        // (kUnitIterationLatency 0) and reserves no writeback slot.
        // current_busy() serves only the panic-drain query
        // (execution_units_drained / pipeline_drained), which needs "is any
        // work still in flight": committed pipeline non-empty or a committed
        // result not yet retired.
        return !pipeline_.current().empty() || result_buffer_.current().valid;
    }
    // Nullptr-tolerant back-pointers for unit tests.
    void set_operand_collector(class OperandCollector* opcoll) {
        opcoll_ = opcoll;
    }
    void set_writeback_arbiter(class WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

    // Re-establish the carry-forward pipeline state at the top of the tick.
    // evaluate() consumes the prior-cycle pipeline state (decrements
    // cycles_remaining, shifts the deque), so the pipeline_ deque is genuine
    // multi-cycle carry-forward. seed_all() also seeds result_buffer_; that is
    // byte-identical because evaluate() unconditionally reassigns it
    // (WritebackEntry{}) at the top before any conditional write.
    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override { reset_all(); busy_this_cycle_.reset(); accepted_this_cycle_.reset(); }
    bool current_has_result() const override;
    bool current_result_writes_accum() const override {
        // REGISTERED unit->arbiter edge — committed result-buffer state. The
        // ACCUM unit only ever produces accum-destined results, so a valid
        // buffer is always routed to the arbiter's accum port.
        return result_buffer_.current().valid;
    }
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::ACCUM; }

    void accept(const DispatchInput& input, uint64_t cycle);
    bool busy() const { return !pipeline_.current().empty(); }
    uint32_t pipeline_occupancy() const { return static_cast<uint32_t>(pipeline_.current().size()); }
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

    uint32_t pipeline_stages_;  // config
    Stats& stats_;              // back-pointer
    // The accumulator pipeline and result buffer are both Reg<T>. accept() /
    // evaluate() write only the staged slot; commit() latches. The result
    // buffer is a plain double-buffered pipeline register —
    // current_has_result() and result_entry() read the committed slot
    // (REGISTERED unit->arbiter edge); consume_result() is a pure read.
    // current_busy() reads the committed slot (the panic-drain query).
    Reg<std::deque<PipelineEntry>> pipeline_;
    Reg<WritebackEntry> result_buffer_;

    // Per-cycle scratch flags for Stats relocation. evaluate() drives
    // busy_this_cycle_ (pipeline-non-empty); accept() drives
    // accepted_this_cycle_. Both consumed at commit() to perform the
    // accum_stats increments. Reset at end-of-commit so a no-accept cycle
    // defaults to false.
    Wire<bool> busy_this_cycle_;
    Wire<bool> accepted_this_cycle_;

    // Nullptr-tolerant back-pointers for unit tests.
    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
