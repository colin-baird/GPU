#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <cstdint>

namespace gpu_sim {

class WritebackArbiter;
class Scoreboard;
class SharedMemoryUnit;

// One queued TMEM-writing op (TMMA.LO/HI, TMEMLD, TMEMZ) inside the tensor
// orchestrator's single FIFO (spec sec 4.6.1). Every field is copied from the
// dispatched DecodedInstruction/DispatchInput at accept() time; the
// functional model has already computed the architectural effect at issue
// (spec sec 2.2) -- this unit only schedules stream slots and completion
// events, never per-PE state.
struct TensorOp {
    InstructionType type = InstructionType::INVALID;
    uint32_t warp_id = 0;
    // Raw decoded immediate (the imm12 row literal), carried for trace/debug
    // only -- it is never consumed behaviorally by this unit (the functional
    // model already resolved effective_row = (tmem_base[warp] + imm12) &
    // 0xFFF at issue, spec sec 2.2, and it is that resolved value the FIFO's
    // TMEM writes actually target, not this field). An RTL translation of
    // this FIFO entry must carry the ISSUE-TIME-resolved effective row, not
    // the raw literal: resolving rows at FIFO-drain time would mis-bind a
    // since-rebased TMEMBASE against ops still queued ahead of it.
    uint16_t tmem_row = 0;
    bool tmma_hi = false;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    uint64_t issue_cycle = 0;
};

// The tensor orchestrator (TENSOR unit): a FIFO + occupancy-modelled
// streamer/array. Off-arbiter -- see execution_unit.h's kIssueToWritebackOffset
// TENSOR entry and spec sec 4.6.1/4.7. Ops start in FIFO order; completions
// are strictly serialized through the FIFO head (at most one per cycle) and
// drive a backward per-warp outstanding-tensor-counter decrement (spec sec
// 4.3, 7.1, 8) -- modelled on DivideUnit's next_drain_ / the load gather
// buffer's next_release_.
class TensorUnit : public ExecutionUnit, public RegisteredStage {
public:
    TensorUnit(uint32_t array_dim, uint32_t fifo_depth, Stats& stats)
        : array_dim_(array_dim), fifo_depth_(fifo_depth), stats_(stats) {
        register_state(&fifo_, &scheduled_, &fifo_pushes_total_,
                       &logical_cycle_, &smem_owned_);
    }

    // Pipeline-drain query (panic-drain / pipeline_drained()): any queued or
    // in-flight (scheduled-but-not-completed) op. Every scheduled entry is a
    // prefix of fifo_ by construction (scheduling proceeds strictly in FIFO
    // order), so "fifo_ non-empty" alone covers both.
    bool current_busy() const override { return !fifo_.current_empty(); }

    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;

    // TENSOR never presents at the writeback arbiter -- it is the sole TMEM
    // writer and writes TMEM directly (spec sec 4.6.1, 4.7, 7.1).
    bool current_has_result() const override { return false; }
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::TENSOR; }

    void accept(const DispatchInput& input, uint64_t cycle);

    // Nullptr-tolerant back-pointers, wired by TimingModel.
    void set_operand_collector(OperandCollector* opcoll) { opcoll_ = opcoll; }
    void set_writeback_arbiter(WritebackArbiter* arbiter) { wb_arbiter_ = arbiter; }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }
    // Backward completion wire target: TensorUnit::commit() calls
    // scoreboard_->decrement_outstanding_tensor(warp) when a completion
    // fires. nullptr-tolerant for unit tests that only want FIFO/timing
    // behavior without a live scoreboard.
    void set_scoreboard(Scoreboard* scoreboard) { scoreboard_ = scoreboard; }
    // REGISTERED backward read of the SharedMemoryUnit's committed
    // stream-port-busy state (spec sec 5.7): the streamer may only assert
    // the SMEM-ownership grant once the SharedMemoryUnit reports
    // current_stream_port_busy() == false -- an in-flight occupant of the
    // port(s) the streamer needs (a load, under dual-port banks; any access,
    // under single-port banks) must finish draining first. An in-flight
    // SHST under dual-port banks does not delay the grant.
    void set_shared_memory_unit(const SharedMemoryUnit* shared_mem_unit) {
        shared_mem_unit_ = shared_mem_unit;
    }

    // REGISTERED accessors for the scheduler's FIFO-occupancy gate (the LDST
    // gate clone, spec sec 4.3). current_fifo_size() is the committed queue
    // depth; current_fifo_pushes() is a monotonic committed push counter
    // mirroring LdStUnit::current_fifo_total_pushes() -- the scheduler
    // computes in-flight = tensor_issued_total_ - current_fifo_pushes().
    uint32_t current_fifo_size() const {
        return static_cast<uint32_t>(fifo_.current_size());
    }
    uint64_t current_fifo_pushes() const { return fifo_pushes_total_.current(); }
    uint32_t current_fifo_capacity() const { return fifo_depth_; }

    // REGISTERED grant Reg for the SMEM-streamer ownership handshake (spec
    // sec 5.7): true once the streamer holds the scratchpad read ports
    // (dual-port banks) or the whole port (single-port banks). Consumed by
    // SharedMemoryUnit::evaluate() before popping a new SHLD -- and, under
    // single-port banks, any entry -- from shared_mem_fifo_.
    bool current_smem_owned() const { return smem_owned_.current(); }

    // COMBINATIONAL backward acquire wire (spec sec 5.7): asserted during
    // evaluate() on the cycle the streamer STAGES the ownership grant
    // (smem_owned_ commits at end of this cycle). SharedMemoryUnit's
    // idle-pop gate ORs this with current_smem_owned() so both sides cannot
    // claim the read ports in the same cycle: without it, the
    // SharedMemoryUnit could pop a new SHLD in the very cycle the streamer
    // observes the ports free and stages the grant -- next cycle both would
    // occupy the read ports. Requires TensorUnit::evaluate() to run BEFORE
    // SharedMemoryUnit::evaluate() in the sweep (backward producer before
    // consumer). Tie goes to the streamer, matching its absolute priority.
    // A SHST popping on the acquisition cycle is legal under dual-port
    // banks (write ports are outside the grant).
    bool next_smem_acquire() const { return smem_acquire_.value(); }

private:
    // One in-flight (scheduled but not yet completed) op's computed
    // absolute-logical-cycle completion time, plus its type (needed to
    // re-derive the weight-start / SMEM window and to classify the
    // completion for stats). A prefix of fifo_'s committed deque, in the
    // same order -- scheduled_.current_front() always corresponds to
    // fifo_.current_front().
    struct ScheduledEntry {
        uint64_t completion_cycle = 0;
        InstructionType type = InstructionType::INVALID;
    };

    // REGISTERED completion-decrement request. commit() applies it: pops
    // both fifo_ and scheduled_ (in lockstep) and drives the scoreboard's
    // backward decrement wire. Mirrors DivideUnit::next_drain_ /
    // LoadGatherBufferFile::next_release_ -- an intra-class signal whose
    // producer (evaluate()) and consumer (commit()) both run within one
    // tick. Not a Reg (no committed twin); reset at commit().
    struct CompletionRequest {
        bool valid = false;
        uint32_t warp_id = 0;
        InstructionType type = InstructionType::INVALID;
    };

    static bool needs_smem(InstructionType type) {
        return type == InstructionType::TMMA ||
               type == InstructionType::TMEM_LOAD;
    }

    // Earliest absolute logical cycle at which `type` may begin its
    // start-event (weight_start for TMMA; the single execute cycle for
    // TMEMLD/TMEMZ), given the most recently scheduled entry (if any).
    // Pure function of committed schedule state -- see the derivation in
    // tensor_unit.cpp (spec sec 4.6.1's pinned timing constants).
    uint64_t compute_pipeline_earliest(InstructionType type, uint64_t now) const;
    // Completion cycle for an op of `type` whose start event is `start`.
    uint64_t compute_completion(InstructionType type, uint64_t start) const;
    // True if any currently-scheduled (in-flight) entry still has SMEM
    // stream/burst cycles remaining at logical cycle `now`, or the next
    // not-yet-scheduled entry needs SMEM (TMMA/TMEMLD). Drives the ownership
    // request (spec sec 5.7): ownership is released at STREAM END, not at op
    // completion -- a TMMA's drain phase (output rows propagating out of the
    // array) touches only TMEM, so the RTL streamer frees the scratchpad the
    // cycle after its last activation read.
    bool compute_needs_smem_request(uint64_t now) const;

    uint32_t array_dim_;   // config (tensor_array_dim)
    uint32_t fifo_depth_;  // config (tensor_fifo_depth)
    Stats& stats_;         // back-pointer

    // The orchestrator FIFO: every queued TMEM-writing op from every warp,
    // in arrival order. Entirely owned by this unit (unlike the cross-stage
    // addr_gen_fifo_/shared_mem_fifo_ pair) -- enrolled via register_state()
    // so it freezes with the rest of the unit on a writeback stall.
    RegFifo<TensorOp> fifo_;
    // Parallel FIFO of computed schedules for the (in-order) prefix of fifo_
    // that has already started. Pops in lockstep with fifo_ (same
    // completion event); pushes independently as later entries get
    // scheduled.
    RegFifo<ScheduledEntry> scheduled_;
    // Monotonic committed push count (scheduler in-flight accounting reads
    // it via current_fifo_pushes()).
    Reg<uint64_t> fifo_pushes_total_;
    // Logical clock: incremented once per non-frozen evaluate(); commit()
    // holds on a writeback stall (mirrors DivideUnit::logical_cycle_), so
    // absolute schedule times stay aligned with the frozen bitmap.
    Reg<uint64_t> logical_cycle_;
    // SMEM-streamer read-port ownership grant (spec sec 5.7; covers the
    // whole port under single-port banks). One cycle to acquire, one cycle
    // to release -- the same double-buffered Reg shape as every other
    // cross-stage grant.
    Reg<bool> smem_owned_;

    // Per-cycle scratch flags / requests, consumed and reset at commit().
    Wire<bool> accepted_this_cycle_;
    Wire<bool> tile_active_this_cycle_;
    Wire<CompletionRequest> next_completion_;
    // Same-cycle ownership-acquire signal (see next_smem_acquire()). Reset
    // at the top of evaluate(), driven when the grant is staged.
    Wire<bool> smem_acquire_;

    // Nullptr-tolerant back-pointers.
    OperandCollector* opcoll_ = nullptr;             // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr;         // back-pointer
    const uint64_t* sim_cycle_ = nullptr;            // back-pointer
    Scoreboard* scoreboard_ = nullptr;               // back-pointer
    const SharedMemoryUnit* shared_mem_unit_ = nullptr; // back-pointer
};

} // namespace gpu_sim
