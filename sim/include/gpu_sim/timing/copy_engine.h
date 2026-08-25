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

// One queued CPASYNC descriptor inside the copy engine's single command FIFO
// (spec sec 4.6.2). Every field is copied from the dispatched
// DispatchInput/TraceEvent at accept() time; the functional model has already
// performed the whole copy at issue (spec sec 2.7), so this unit schedules
// line reads and scratchpad row writes only -- it moves no bytes.
struct CopyOp {
    uint32_t warp_id = 0;
    // Fully resolved descriptor, captured by the functional model into the
    // TraceEvent copy_* fields (the tensor_a_base precedent). The shape is a
    // SNAPSHOT taken at issue: a later CPSHAPE cannot retro-apply to a
    // descriptor already sitting in this FIFO (spec sec 2.7.1).
    uint32_t src_base = 0;    // G, global byte base
    uint32_t dest_base = 0;   // D, scratchpad byte base (timing model: unused --
                              // the functional model already wrote the bytes)
    uint32_t row_stride = 0;  // S, global bytes between consecutive source rows
    uint32_t row_bytes = 0;   // L
    uint32_t rows = 0;        // R
    // 0 = LINEAR, 1 = TILE (spec sec 2.7.2). Carried for trace/debug and as
    // an honest RTL translation of the FIFO entry (the hardware address
    // generator needs it); the timing model does not read it, because both
    // modes place a row's words one per bank and so cost the same
    // conflict-free write groups (spec sec 4.6.2).
    uint32_t mode = 0;
    // Provenance of the CPASYNC that enqueued this descriptor. Written by
    // accept() and not read by this unit; kept for parity with TensorOp
    // (tensor_unit.h), which carries the identical triple on the identical
    // terms -- its `pc` feeds the orchestrator's debug dump and its
    // `raw_instruction`/`issue_cycle` are likewise write-only. These are what
    // any FIFO-state dump or per-descriptor trace slice would have to name,
    // and an RTL translation of the entry carries them for the same reason.
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    uint64_t issue_cycle = 0;
};

// The asynchronous global->SMEM copy engine (the COPY unit, spec sec 4.6.2).
//
// Structurally the tensor orchestrator's sibling: a RegisteredStage holding one
// command FIFO, off-arbiter (it presents nothing at the writeback arbiter and
// writes no GPRF), with async completion through a registered backward per-warp
// counter-decrement wire and issue backpressure from FIFO occupancy alone
// (spec sec 4.3).
//
// Three cross-stage surfaces, each a clone of an existing, tested shape:
//
//   * MEMORY (spec sec 5.3.4) -- the engine is an ID-RANGE CLIENT of the
//     existing external-memory transport. It stages reads into the same
//     registered request slot the L1 uses, but only on cycles the cache left
//     that slot unstaged (cache priority, read through
//     ExternalMemoryInterface::next_read_request_staged()), and it tags them
//     with ids in [num_mshrs, num_mshrs + max_inflight). Responses ride the
//     same cross-stage FIFO: the cache's handle_responses() leaves a
//     copy-range head un-popped and this unit, evaluating later in the same
//     sweep, pops it. Engine reads bypass the L1 entirely -- no tag probe, no
//     MSHR entry, no fill, no gather buffer.
//
//   * SCRATCHPAD (spec sec 5.7) -- the mirror image of the tensor streamer's
//     read-port grant: a REGISTERED Reg<bool> write-port grant plus a
//     COMBINATIONAL backward acquire wire that the SharedMemoryUnit's
//     store-pop gate ORs with the committed grant, so a same-cycle tie
//     resolves in the engine's favor (absolute priority).
//
//   * SCOREBOARD (spec sec 8) -- a registered backward per-warp
//     outstanding-copy decrement fired from commit() when a descriptor's LAST
//     scratchpad write commits.
//
// In the timing model no data moves: the "line buffers" are occupancy
// bookkeeping (a busy flag plus the row the slot belongs to), and a row write
// is a cycle of write-port ownership, not a memcpy. Their OCCUPANCY is
// nevertheless modelled exactly as the hardware's: a buffer is claimed when
// its line read issues and freed only when the row it belongs to has been
// WRITTEN, so `copy_engine_max_inflight` bounds RESIDENT lines, not
// outstanding reads (spec sec 4.6.2, Line buffers). That lifetime is what
// bounds a legal row's covering-line count (spec sec 2.7.2) and what lets the
// engine present a row's groups straight out of the buffers with no
// read-during-write hazard.
//
// The write path is a three-cycle affair, not a one-cycle one (spec sec
// 4.6.2, Write cadence): readiness is a REGISTERED predicate over the row
// window, so it stands one cycle after the response pop that completes a row,
// and the row formatter then primes for two cycles before its first group is
// presented. Groups of one row stream one per port-owned cycle after that,
// and the next row -- ready or not -- re-primes.
class CopyEngine : public ExecutionUnit, public RegisteredStage {
public:
    // `num_mshrs` is the base of the engine's response-id range (spec sec
    // 5.3.4); `max_inflight` its width and the line-buffer count.
    // `line_size_bytes` is cache_line_size_bytes (the global read granule);
    // `num_banks` is shared_mem_banks, which sets the conflict-free write
    // group width (4 bytes per bank per cycle, spec sec 4.6.2).
    CopyEngine(uint32_t fifo_depth, uint32_t max_inflight, uint32_t num_mshrs,
               uint32_t line_size_bytes, uint32_t num_banks, Stats& stats,
               bool dual_port = true);

    // Pipeline-drain query (spec sec 4.6.2 Drain / sec 6.5): any queued
    // descriptor or any line buffer still held. Every held buffer belongs to
    // the head descriptor, so the FIFO term alone would suffice; the buffer
    // term is spelled out because the spec's drain condition names both.
    bool current_busy() const override {
        return !fifo_.current_empty() || inflight_lines_.current() != 0;
    }

    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;

    // COPY never presents at the writeback arbiter -- the engine writes only
    // the scratchpad, through its own write-port grant (spec sec 4.6.2, 4.7).
    bool current_has_result() const override { return false; }
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::COPY; }

    void accept(const DispatchInput& input, uint64_t cycle);

    // Nullptr-tolerant back-pointers, wired by TimingModel.
    void set_operand_collector(OperandCollector* opcoll) { opcoll_ = opcoll; }
    void set_writeback_arbiter(WritebackArbiter* arbiter) { wb_arbiter_ = arbiter; }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }
    // Backward completion wire target: CopyEngine::commit() calls
    // scoreboard_->decrement_outstanding_copy(warp) when a descriptor's last
    // scratchpad write commits. nullptr-tolerant for unit tests.
    void set_scoreboard(Scoreboard* scoreboard) { scoreboard_ = scoreboard; }
    // The shared external-memory transport (spec sec 5.3.4). The engine peeks
    // the read-request slot, stages its own reads into it on cycles the cache
    // left it free, and pops copy-range heads off the shared response FIFO.
    void set_memory_interface(ExternalMemoryInterface* mem_if) { mem_if_ = mem_if; }
    // REGISTERED backward read of the SharedMemoryUnit's committed
    // write-port-busy state (spec sec 5.7): the engine may only assert the
    // write-port grant once current_write_port_busy() reads false, so an
    // in-flight SHST bank-conflict serialization finishes draining first.
    void set_shared_memory_unit(const SharedMemoryUnit* unit) {
        shared_mem_unit_ = unit;
    }
    // REGISTERED backward read of the tensor streamer's committed read-port
    // grant. Consulted ONLY under single-port banks, where there is one
    // shared port per bank and exactly one owner at a time, ordered
    // streamer > engine > SIMT (spec sec 5.7 single-port fallback).
    void set_tensor_unit(const TensorUnit* tensor_unit) {
        tensor_unit_ = tensor_unit;
    }
    // Wire the boundary-capture trace writer (copy_boundary_trace.h). PURE
    // INSTRUMENTATION: the writer is on no modelled edge and no decision below
    // reads it, so a null pointer (the unflagged run) leaves every hook a
    // single null test and the unit bit-identical.
    void set_boundary_trace(CopyBoundaryTraceWriter* trace) {
        boundary_trace_ = trace;
    }

    // REGISTERED accessors for the scheduler's copy-FIFO occupancy gate (the
    // tensor-gate clone, spec sec 4.3). current_fifo_size() is the committed
    // queue depth; current_fifo_pushes() is a monotonic committed push
    // counter -- the scheduler computes in-flight = copy_issued_total_ -
    // current_fifo_pushes().
    uint32_t current_fifo_size() const {
        return static_cast<uint32_t>(fifo_.current_size());
    }
    uint64_t current_fifo_pushes() const { return fifo_pushes_total_.current(); }
    uint32_t current_fifo_capacity() const { return fifo_depth_; }

    // REGISTERED grant Reg for the scratchpad WRITE-port ownership handshake
    // (spec sec 5.7): true once the engine holds the banks' write ports
    // (dual-port banks) or the whole port (single-port banks). Consumed by
    // SharedMemoryUnit::evaluate() before popping a new SHST -- and, under
    // single-port banks, any entry -- from shared_mem_fifo_.
    bool current_smem_write_owned() const { return smem_write_owned_.current(); }

    // COMBINATIONAL backward acquire wire (spec sec 5.7): asserted during
    // evaluate() on the cycle the engine STAGES the write-port grant
    // (smem_write_owned_ commits at end of this cycle). SharedMemoryUnit's
    // store-pop gate ORs this with current_smem_write_owned() so both sides
    // cannot claim the write ports in the same cycle. Requires
    // CopyEngine::evaluate() to run BEFORE SharedMemoryUnit::evaluate() in
    // the sweep (backward producer before consumer). The tie goes to the
    // engine, matching its absolute priority.
    bool next_smem_write_acquire() const { return smem_write_acquire_.value(); }

    // REGISTERED observability accessors (tests + the hardware trace track).
    // Committed count of line buffers in flight -- claimed at their read's
    // issue, freed when their row is written (spec sec 4.6.2) -- and committed
    // count of started-but-unwritten descriptor rows.
    uint32_t current_inflight_lines() const { return inflight_lines_.current(); }
    uint32_t current_pending_rows() const {
        return static_cast<uint32_t>(rows_.current().size());
    }

private:
    // One started-but-not-yet-fully-written descriptor row (spec sec 4.6.2
    // row walker). Rows are pushed in descriptor order as their first line
    // read issues and popped in the same order as their last scratchpad
    // write commits, so the deque is always a contiguous window of the head
    // descriptor's rows, at most `max_inflight_ + 1` entries deep (spec sec
    // 4.6.2, Row window).
    struct RowState {
        // Line address (in cache_line_size_bytes units) of the next covering
        // line still to be requested for this row.
        uint32_t next_line_addr = 0;
        uint32_t lines_total = 0;       // covering lines, the whole row
        uint32_t lines_unissued = 0;    // covering lines not yet requested
        uint32_t lines_outstanding = 0; // requested, response not yet returned
        uint32_t write_groups_left = 0; // conflict-free bank-row writes left
        bool last_of_descriptor = false;
    };

    // One line buffer / response-id slot. `row_seq` is the ABSOLUTE row index
    // (rows_popped_total_ + deque position at issue time), which stays valid
    // as the deque's front advances -- the deque index is
    // row_seq - rows_popped_total_. `busy` spans the buffer's whole
    // RESIDENCY: set when the line read is staged, cleared when the row it
    // covers is written, not when its response returns.
    struct LineSlot {
        bool busy = false;
        uint64_t row_seq = 0;
    };

    // REGISTERED completion-decrement request. commit() applies it: pops the
    // command FIFO and drives the scoreboard's backward decrement wire.
    // Mirrors TensorUnit::CompletionRequest -- an intra-class signal whose
    // producer (evaluate()) and consumer (commit()) both run within one tick.
    struct CompletionRequest {
        bool valid = false;
        uint32_t warp_id = 0;
    };

    // Cycles the row formatter spends priming before it can present a row's
    // first group (spec sec 4.6.2, Write cadence): it reads the row's first
    // two source entries out of the line buffers while the destination fields
    // of its first group are computed. Fixed by the engine's datapath, not by
    // any configured parameter.
    static constexpr uint32_t kFormatterPrimeCycles = 2;

    // Covering aligned line reads for a row starting at `row_src` of
    // `row_bytes` bytes: ceil((offset_in_line + L) / line_size) (spec sec
    // 4.6.2). A pure function of the descriptor and the geometry.
    uint32_t compute_row_lines(uint32_t row_src, uint32_t row_bytes) const;
    // Conflict-free bank-row write groups one row costs:
    // ceil(L / (4 * shared_mem_banks)) (spec sec 4.6.2) -- 1 for every row of
    // at most 128 B at the default geometry.
    uint32_t compute_write_groups(uint32_t row_bytes) const;

    uint32_t fifo_depth_;      // config (copy_fifo_depth)
    uint32_t max_inflight_;    // config (copy_engine_max_inflight)
    uint32_t num_mshrs_;       // config (response-id range base, spec sec 5.3.4)
    uint32_t line_size_bytes_; // config (cache_line_size_bytes)
    uint32_t write_group_bytes_; // config (4 * shared_mem_banks)
    bool dual_port_;           // config (shared_mem_dual_port)
    Stats& stats_;             // back-pointer

    // The command FIFO: every enqueued-but-incomplete descriptor from every
    // warp, in arrival order (spec sec 4.6.2). Entirely owned by this unit
    // and enrolled via register_state(), so it freezes with the rest of the
    // unit on a writeback stall.
    RegFifo<CopyOp> fifo_;
    // Monotonic committed push count; the scheduler's in-flight accounting
    // reads it via current_fifo_pushes().
    Reg<uint64_t> fifo_pushes_total_;
    // Row walker window over the head descriptor (see RowState). A
    // Reg<std::deque<T>> rather than a RegFifo because the response path
    // mutates a MIDDLE entry (a row whose line returned out of order), which
    // the push/pop-only FIFO primitive cannot express.
    Reg<std::deque<RowState>> rows_;
    // Absolute index of the next head-descriptor row to start. Reset to 0
    // when the head descriptor pops.
    Reg<uint32_t> next_row_;
    // Number of rows ever popped from rows_. The absolute-index origin for
    // LineSlot::row_seq.
    Reg<uint64_t> rows_popped_total_;
    // Line-buffer / response-id slots, sized max_inflight_ at construction.
    Reg<std::vector<LineSlot>> slots_;
    // Slots are allocated from a RING, not a free list: lines are issued in
    // (row, line) order and released in the same order (a row's buffers go
    // together, when the row is written), so the busy set is always the
    // contiguous cyclic block [slot_free_, slot_alloc_) and the pointer pair
    // is the whole allocator -- a row's k-th line sits at first_slot + k. The
    // response id a line carries is num_mshrs_ + its slot, so the allocation
    // pointer also fixes the id sequence an RTL replay compares against, which
    // is why copy_engine_max_inflight must be a power of two
    // (SimConfig::validate(): the RTL pointer wraps on its own carry).
    Reg<uint32_t> slot_alloc_;
    Reg<uint32_t> slot_free_;
    // Committed count of busy slots (== RESIDENT lines, see LineSlot::busy).
    Reg<uint32_t> inflight_lines_;
    // Scratchpad WRITE-port ownership grant (spec sec 5.7; covers the whole
    // port under single-port banks). One cycle to acquire, one to release --
    // the same double-buffered Reg shape as the streamer's read-port grant.
    Reg<bool> smem_write_owned_;
    // REGISTERED front-row readiness (spec sec 4.6.2, Write cadence): "the
    // front row's lines have all been issued and have all returned", evaluated
    // at the END of evaluate() over the row window's NEXT state and read on
    // the following cycle. The response pop that completes a row therefore
    // makes readiness stand one cycle later -- which is what keeps a row's
    // first buffer read behind the commit of the last fill it needs.
    Reg<bool> row_ready_;
    // The row formatter's session state (spec sec 4.6.2, Write cadence). It
    // loads the front row on the first cycle it is idle and readiness stands,
    // spends kFormatterPrimeCycles priming, and presents one group per
    // port-owned cycle from then until the row's last group, which ends the
    // session. `formatter_primed_` counts the priming cycles elapsed and
    // saturates at kFormatterPrimeCycles.
    Reg<bool> formatter_active_;
    Reg<uint32_t> formatter_primed_;

    // Per-cycle scratch flags / requests, consumed and reset at commit().
    // This cycle's sample of the arbiter's REGISTERED writeback stall, taken
    // ONCE at the top of evaluate() (spec sec 4.7). Both the top-of-evaluate
    // freeze gate and the commit() gate read this sample, so the two phases
    // can never disagree and neither depends on the arbiter's sweep position.
    Wire<bool> frozen_this_cycle_;
    Wire<bool> accepted_this_cycle_;
    Wire<bool> engine_busy_this_cycle_;
    Wire<bool> mem_wait_this_cycle_;
    Wire<bool> row_written_this_cycle_;
    Wire<bool> line_read_this_cycle_;
    Wire<CompletionRequest> next_completion_;
    // Same-cycle write-port acquire signal (see next_smem_write_acquire()).
    // Reset at the top of evaluate(), driven when the grant is staged.
    Wire<bool> smem_write_acquire_;

    // Boundary-capture time base: the count of cycles this unit has actually
    // evaluated. evaluate() applies the freeze at its top and
    // returns before the increment, so this advances exactly once per
    // unfrozen cycle -- the unit's own clock, which is what the capture's
    // logical-time records carry. A plain counter rather than a Reg because it
    // is instrumentation on no modelled edge: nothing reads it, a frozen cycle
    // never reaches it, and a non-frozen cycle evaluates exactly once.
    uint64_t logical_cycle_ = 0;  // sim-instrumentation

    // Nullptr-tolerant back-pointers.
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
