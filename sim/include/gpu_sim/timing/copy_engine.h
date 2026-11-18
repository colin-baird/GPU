#pragma once

#include "gpu_sim/timing/copy_boundary_trace.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <cstdint>
#include <deque>
#include <vector>

namespace gpu_sim {

class WritebackArbiter;
class Scoreboard;
class SharedMemoryUnit;
class TensorUnit;

// One queued CPASYNC descriptor in the copy engine's command FIFO (§4.6.2),
// copied from the dispatched TraceEvent at accept(). The functional model
// performed the copy at issue (§2.7), so the engine moves no bytes.
struct CopyOp {
    uint32_t warp_id = 0;
    // The descriptor as resolved at issue; a later CPSHAPE does not apply to
    // it (§2.7.1).
    uint32_t src_base = 0;    // G, global byte base
    uint32_t dest_base = 0;   // D, scratchpad byte base; unread by the timing model
    uint32_t row_stride = 0;  // S, global bytes between consecutive source rows
    uint32_t row_bytes = 0;   // L
    uint32_t rows = 0;        // R
    // 0 = LINEAR, 1 = TILE (§2.7.2). Unread: both modes cost the same
    // conflict-free write groups (§4.6.2).
    uint32_t mode = 0;
    // Provenance of the enqueuing CPASYNC, for trace and debug; unread here.
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    uint64_t issue_cycle = 0;
};

// The asynchronous global->SMEM copy engine, the COPY unit (§4.6.2;
// rtl/core/copy_engine.sv). Off-arbiter; completion is a registered backward
// per-warp outstanding-copy decrement (§8) when a descriptor's last scratchpad
// write commits. Memory side: an id-range client of the external-memory
// transport (§5.3.4), staging reads only when the cache left the request slot
// empty and popping copy-range response heads. Scratchpad side: a registered
// write-port grant plus a combinational acquire wire (§5.7). Line buffers are
// occupancy bookkeeping only; their occupancy and the write cadence are
// modelled exactly (§4.6.2). In the freeze domain, gated at the top of
// evaluate() because evaluate() stages ungated shared state (§4.6.2,
// Completion). evaluate() runs after the cache and memory interface and before
// SharedMemoryUnit. Every peer pointer may be null; unit tests wire only the
// peers they exercise.
class CopyEngine : public ExecutionUnit, public RegisteredStage {
public:
    // `num_mshrs` is the base of the response-id range (§5.3.4) and
    // `max_inflight` its width and the line-buffer count.
    CopyEngine(uint32_t fifo_depth, uint32_t max_inflight, uint32_t num_mshrs,
               uint32_t line_size_bytes, uint32_t num_banks, Stats& stats,
               bool dual_port = true);

    // The drain predicate (§4.6.2 Drain, §6.5): a queued descriptor or a held
    // line buffer.
    bool current_busy() const override {
        return !fifo_.current_empty() || inflight_lines_.current() != 0;
    }

    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;

    // COPY never presents at the writeback arbiter (§4.6.2, §4.7).
    bool current_has_result() const override { return false; }
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::COPY; }

    void accept(const DispatchInput& input, uint64_t cycle);

    void set_operand_collector(OperandCollector* opcoll) { opcoll_ = opcoll; }
    void set_writeback_arbiter(WritebackArbiter* arbiter) { wb_arbiter_ = arbiter; }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }
    // Receives the outstanding-copy decrement.
    void set_scoreboard(Scoreboard* scoreboard) { scoreboard_ = scoreboard; }
    // The shared external-memory transport (§5.3.4).
    void set_memory_interface(ExternalMemoryInterface* mem_if) { mem_if_ = mem_if; }
    // The grant waits on its committed write-port-busy state, so a draining
    // SHST serialization finishes first (§5.7).
    void set_shared_memory_unit(const SharedMemoryUnit* unit) {
        shared_mem_unit_ = unit;
    }
    // Its committed read-port grant is read only under single-port banks
    // (streamer > engine > SIMT, §5.7).
    void set_tensor_unit(const TensorUnit* tensor_unit) {
        tensor_unit_ = tensor_unit;
    }
    // The boundary-capture writer (copy_boundary_trace.h); instrumentation
    // that no decision reads.
    void set_boundary_trace(CopyBoundaryTraceWriter* trace) {
        boundary_trace_ = trace;
    }

    // The scheduler's copy-FIFO occupancy gate (§4.3): committed depth, and a
    // monotonic committed push count it subtracts from its issued count.
    uint32_t current_fifo_size() const {
        return static_cast<uint32_t>(fifo_.current_size());
    }
    uint64_t current_fifo_pushes() const { return fifo_pushes_total_.current(); }
    uint32_t current_fifo_capacity() const { return fifo_depth_; }

    // The engine holds the scratchpad write ports, or the whole port under
    // single-port banks (§5.7).
    bool current_smem_write_owned() const { return smem_write_owned_.current(); }

    // Asserted on the cycle the grant is staged; SharedMemoryUnit ORs it with
    // the committed grant, so a same-cycle tie goes to the engine (§5.7).
    bool next_smem_write_acquire() const { return smem_write_acquire_.value(); }

    // Committed resident line buffers, and started-but-unwritten rows.
    uint32_t current_inflight_lines() const { return inflight_lines_.current(); }
    uint32_t current_pending_rows() const {
        return static_cast<uint32_t>(rows_.current().size());
    }

private:
    // One started-but-unwritten row of the head descriptor (§4.6.2, Row
    // window). Pushed at its first line issue, popped when its last group is
    // written, so the window is contiguous and in descriptor order.
    struct RowState {
        // Next covering line to request, in cache_line_size_bytes units.
        uint32_t next_line_addr = 0;
        uint32_t lines_total = 0;       // covering lines, the whole row
        uint32_t lines_unissued = 0;    // covering lines not yet requested
        uint32_t lines_outstanding = 0; // requested, response not yet returned
        uint32_t write_groups_left = 0; // conflict-free bank-row writes left
        bool last_of_descriptor = false;
    };

    // One line buffer / response-id slot. `busy` runs from the read's issue to
    // the write of its row; `row_seq` is the absolute row index, so its window
    // position is row_seq - rows_popped_total_.
    struct LineSlot {
        bool busy = false;
        uint64_t row_seq = 0;
    };

    // Raised by evaluate(); commit() pops the FIFO and drives the decrement.
    struct CompletionRequest {
        bool valid = false;
        uint32_t warp_id = 0;
    };

    // Cycles the row formatter primes before presenting a row's first group
    // (§4.6.2, Write cadence).
    static constexpr uint32_t kFormatterPrimeCycles = 2;

    // Covering line reads for one row (§4.6.2): isa::copy_row_lines.
    uint32_t compute_row_lines(uint32_t row_src, uint32_t row_bytes) const;
    // Conflict-free write groups one row costs: ceil(L / write_group_bytes_),
    // at least 1 (§4.6.2).
    uint32_t compute_write_groups(uint32_t row_bytes) const;
    void drain_response();
    void step_write_grant(bool row_ready);
    bool step_formatter();
    void walk_rows();
    void stage_row_ready();
    void stage_util_flags();

    uint32_t fifo_depth_;      // config (copy_fifo_depth)
    uint32_t max_inflight_;    // config (copy_engine_max_inflight)
    uint32_t num_mshrs_;       // config (response-id range base, §5.3.4)
    uint32_t line_size_bytes_; // config (cache_line_size_bytes)
    uint32_t write_group_bytes_; // config (4 * shared_mem_banks)
    bool dual_port_;           // config (shared_mem_dual_port)
    Stats& stats_;             // back-pointer

    // Every enqueued-but-incomplete descriptor, in arrival order (§4.6.2).
    RegFifo<CopyOp> fifo_;
    Reg<uint64_t> fifo_pushes_total_;
    // The row window. Not a RegFifo: a response may update a middle entry.
    Reg<std::deque<RowState>> rows_;
    // Next row of the head descriptor to start; 0 after the head pops.
    Reg<uint32_t> next_row_;
    // Rows ever popped from rows_: the origin of LineSlot::row_seq.
    Reg<uint64_t> rows_popped_total_;
    // Line-buffer / response-id slots, max_inflight_ of them.
    Reg<std::vector<LineSlot>> slots_;
    // Ring allocator: lines are claimed and released in (row, line) order, so
    // the busy slots are the cyclic block [slot_free_, slot_alloc_). A line's
    // response id is num_mshrs_ + slot; the RTL pointer wraps on its own carry,
    // hence the power-of-two copy_engine_max_inflight (SimConfig::validate).
    Reg<uint32_t> slot_alloc_;
    Reg<uint32_t> slot_free_;
    // Busy slots, i.e. resident lines.
    Reg<uint32_t> inflight_lines_;
    // The scratchpad write-port grant (§5.7); one cycle to acquire or release.
    Reg<bool> smem_write_owned_;
    // The front row's lines are all issued and returned, computed over the
    // window's next state and read the following cycle (§4.6.2, Write cadence).
    Reg<bool> row_ready_;
    // The row formatter's session (§4.6.2, Write cadence). `formatter_primed_`
    // counts priming cycles, saturating at kFormatterPrimeCycles.
    Reg<bool> formatter_active_;
    Reg<uint32_t> formatter_primed_;

    // Per-cycle flags, consumed and reset at commit(). `frozen_this_cycle_` is
    // the one sample of the registered writeback stall (§4.7) both phases read.
    Wire<bool> frozen_this_cycle_;
    Wire<bool> accepted_this_cycle_;
    Wire<bool> engine_busy_this_cycle_;
    Wire<bool> mem_wait_this_cycle_;
    Wire<bool> row_written_this_cycle_;
    Wire<bool> line_read_this_cycle_;
    Wire<CompletionRequest> next_completion_;
    // Backs next_smem_write_acquire(); reset at the top of evaluate().
    Wire<bool> smem_write_acquire_;

    // Boundary-capture logical clock: unfrozen cycles evaluated.
    uint64_t logical_cycle_ = 0;  // sim-instrumentation

    CopyBoundaryTraceWriter* boundary_trace_ = nullptr;  // back-pointer
    OperandCollector* opcoll_ = nullptr;                 // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr;             // back-pointer
    const uint64_t* sim_cycle_ = nullptr;                // back-pointer
    Scoreboard* scoreboard_ = nullptr;                   // back-pointer
    ExternalMemoryInterface* mem_if_ = nullptr;          // back-pointer
    const SharedMemoryUnit* shared_mem_unit_ = nullptr;  // back-pointer
    const TensorUnit* tensor_unit_ = nullptr;            // back-pointer
};

} // namespace gpu_sim
