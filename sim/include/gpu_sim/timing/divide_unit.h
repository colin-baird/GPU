#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"

namespace gpu_sim {

class WritebackArbiter;

// One completed divide buffered in the divide unit's completion FIFO. The
// compute slot frees early (radix-2 leading-zero-skip), the finished raw
// values traverse the RTL's two completion stages (FIXUP, then PUSH — the
// two-entry post pipe below), and the result is not written back until its
// RESERVED slot at issue + kIssueToWritebackOffset[DIVIDE]
// (= kDivideLatency + 5), unless an idle writeback cycle lets it drain
// opportunistically sooner. `deadline` is the absolute logical-clock value
// (see logical_cycle_) at-or-after which the front is "due" — it MUST drain
// on that cycle so it lands no later than its reserved slot. The compute
// occupancy accept() charges is k + 1: the iteration count k plus the RTL's
// cursor-INIT cycle between the face and the iterations.
struct CompletedDivide {
    WritebackEntry result;
    uint64_t deadline = 0;
};

// REGISTERED completion-FIFO pop slot. consume_result() is a pure read of the
// committed FIFO front; instead of popping in place it drives this wire, and
// commit() applies the staged pop. Mirrors the gather buffer's next_release_:
// an intra-class signal whose producer (consume_result(), called by the
// arbiter at sweep position #1) and consumer (commit()) both run within one
// tick. Not a Reg (no committed twin); reset at the owner's commit().
struct DivideDrainRequest {
    bool valid = false;
};

class DivideUnit : public ExecutionUnit, public RegisteredStage {
public:
    explicit DivideUnit(Stats& stats) : stats_(stats) {
        register_state(&busy_, &cycles_remaining_, &pending_result_,
                       &pending_deadline_, &post_cnt_, &post_result_,
                       &post_deadline_, &completion_fifo_, &logical_cycle_);
    }

    // Compute-occupancy ONLY. The completion FIFO is bounded (provably never
    // overflows — see §3 of the plan) and never blocks a new accept, so a
    // buffered-but-not-yet-drained result must NOT make the unit "busy" for
    // the scheduler's issue gate. (The FIFO still counts toward pipeline
    // drain — see current_has_result() and TimingModel::pipeline_drained().)
    bool current_busy() const override {
        return busy_.current();
    }

    // Nullptr-tolerant back-pointers for unit tests.
    void set_operand_collector(class OperandCollector* opcoll) {
        opcoll_ = opcoll;
    }
    void set_writeback_arbiter(class WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

    // Re-establish the carry-forward iterative state at the top of the tick.
    // busy_, cycles_remaining_, pending_result_, and logical_cycle_ are
    // genuine multi-cycle carry-forward; completion_fifo_ is a RegFifo whose
    // committed deque is its only state (seed is a no-op).
    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override {
        reset_all();
        busy_this_cycle_.reset();
        accepted_this_cycle_.reset();
        next_drain_.reset();
    }
    bool current_has_result() const override;
    // A finished result traversing the completion post pipe (the FIXUP/PUSH
    // stages) — not yet a FIFO entry, but still in-flight work the
    // pipeline-drain query must see. REGISTERED committed-state accessor.
    bool current_post_pending() const { return post_cnt_.current() > 0; }
    // True when the FIFO front's reserved-slot deadline has arrived (it MUST
    // drain this cycle). REGISTERED read of committed FIFO + logical-clock
    // state, same shape as current_has_result().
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
        // The completion-FIFO front is the result available for writeback this
        // cycle. The trace path runs after commit(), so it reads committed
        // state. Returns nullptr when the FIFO is empty.
        return completion_fifo_.current_empty()
                   ? nullptr
                   : &completion_fifo_.current_front().result;
    }

private:
    // kDivideLatency (execution_unit.h) is the MAX divide iteration count —
    // the clamp upper bound for the radix-2 early-out, NOT a fixed latency.
    static constexpr uint32_t kMaxDivideIterations = kDivideLatency;

    // Completion-FIFO depth. Sized to the load-proof bound
    // (kIssueToWritebackOffset[DIVIDE] = kDivideLatency + 5): an entry is
    // buffered only while its issue cycle is inside the 37-cycle
    // reserved-slot horizon and pushes trail issues by at least k + 3
    // cycles, so at most ~33 entries can ever be buffered (one per distinct
    // in-flight issue cycle) and 37 never overflows. The scheduler does NOT
    // gate issue on FIFO occupancy; accept() asserts !full() to document
    // the invariant.
    static constexpr uint32_t kCompletionFifoDepth = kDivideLatency + 5;

    // Logical-clock offset from accept to the FIFO entry's reserved-slot
    // deadline. Derivation (1-warp, no-stall trace, issue @L, k iterations):
    //   L   : scheduler issues          L+1 : opcoll pulls
    //   L+2 : accept() (logical index n) — sets cycles_remaining=k, same-cycle
    //         decrements to k-1
    //   L+k+2 : compute occupancy ends (k iterations + the RTL's cursor-INIT
    //         cycle); the post pipe (the FIXUP and PUSH stages) is loaded
    //   L+k+4 : result pushed (committed)
    //   L+37 = L + (kDivideLatency + 5) : reserved writeback slot (the cycle
    //         the arbiter consumes).
    // The arbiter reads current_writeback_due() at cycle D using
    // logical_cycle_.current() = n(D-1). For the worst case (k=32) the result
    // is pushed at L+36 with logical index n(L+2)+34 and must be due
    // immediately, draining at L+37. So deadline = (logical index at accept)
    // + (kDivideLatency + 2). This is INDEPENDENT of k (the result always
    // finishes at-or-before the deadline). Cross-check with the relative form
    // slots_until_due_at_push = kDivideLatency - k: at push (logical index
    // n+(k+2)) the slack is (n + 34) - (n + k + 2) = 32 - k = kDivideLatency -
    // k. k=1 -> 31 (wide opportunistic window); k=32 -> 0 (due at push, no
    // window, drains exactly at the reserved slot). Both endpoints check out.
    static constexpr uint32_t kDeadlineOffset = kDivideLatency + 2;

    // Radix-2 early-out iteration count for one warp. Reads the raw per-lane
    // operands captured by the functional model on the DIV path and selects
    // signed/unsigned magnitudes via the decoded muldiv_op. The iteration
    // count is clamp(max over lanes of iters(lane), 1, kMaxDivideIterations).
    // This iteration-count POLICY lives entirely in the timing model.
    static uint32_t compute_iterations(const DispatchInput& input);

    Stats& stats_;
    // Every cross-cycle field is a Reg<T> / RegFifo<T>.
    Reg<bool> busy_;
    Reg<uint32_t> cycles_remaining_;
    Reg<WritebackEntry> pending_result_;
    // The reserved-slot deadline (absolute logical time) of the in-flight
    // divide, computed at accept() so it is INDEPENDENT of the compute count
    // k. Carried alongside the compute state and copied into the post pipe
    // when compute finishes. (Computing it at push would make it k-dependent —
    // wrong; the reserved slot is fixed by the issue cycle alone.)
    Reg<uint64_t> pending_deadline_;
    // The two-stage completion post pipe — the RTL's FIXUP (sign-restore off
    // the lane registers) and PUSH (result rank -> FIFO) stages. Loaded the
    // cycle compute finishes with count 2; decrements once per non-frozen
    // cycle; stages the FIFO push when it reaches 0. Single-slot: the §4.3
    // travel window keeps a successor's earliest completion at least three
    // cycles behind, so the pipe is always free when loaded (asserted).
    // busy_ is NOT held by the pipe — compute occupancy only (§4.6).
    Reg<uint32_t> post_cnt_;
    Reg<WritebackEntry> post_result_;
    Reg<uint64_t> post_deadline_;
    // Completion FIFO of early-finished divides awaiting their reserved
    // writeback slot. Front is the oldest = earliest reserved deadline, so it
    // serves both the due-drain (reserved slot) and opportunistic-drain
    // (idle port) orderings with one structure.
    RegFifo<CompletedDivide> completion_fifo_;
    // Logical clock: incremented by 1 at the top of every evaluate(); commit()
    // holds on a writeback stall, so it advances only on non-frozen (logical)
    // cycles — the same gating as the scheduler bitmap, so the two never
    // drift. Absolute deadlines in completion_fifo_ are expressed against it.
    Reg<uint64_t> logical_cycle_;

    // Per-cycle scratch flags for Stats relocation. evaluate() assigns
    // busy_this_cycle_ fresh; accept() sets accepted_this_cycle_. Both
    // consumed at commit() so a re-evaluated stalled cycle does not
    // double-count div_stats.
    Wire<bool> busy_this_cycle_;
    Wire<bool> accepted_this_cycle_;

    // REGISTERED completion-FIFO pop slot. consume_result() drives it (a pure
    // read of the committed front); commit() applies the staged pop and reset()s
    // the wire at the cycle boundary, mirroring the gather buffer's
    // next_release_. At most one divide retires per cycle (single writeback
    // arbiter port), so a single-slot signal is sufficient.
    Wire<DivideDrainRequest> next_drain_;

    // Nullptr-tolerant back-pointers for unit tests.
    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
