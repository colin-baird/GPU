#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"

namespace gpu_sim {

class WritebackArbiter;

// The one completed divide buffered in the divide unit's single completion
// slot. The narrow datapath (kNumDivideLanes lanes, spec §4.6) finishes its
// per-group compute, the finished result rank traverses the single PUSH
// completion stage into this slot, and it is written back no later than its
// RESERVED slot at issue + kIssueToWritebackOffset[DIVIDE]
// (= kDivideWorstCompute + 5), draining opportunistically into any earlier
// idle writeback cycle. `deadline` is the absolute logical-clock value (see
// logical_cycle_) at-or-after which the buffered result is "due" — it MUST
// drain on that cycle so it lands no later than its reserved slot. The unit
// holds ONE such result and reports busy until it drains: a second divide
// cannot be accepted while a result is buffered (no completion overlap).
struct CompletedDivide {
    WritebackEntry result;
    uint64_t deadline = 0;
};

// REGISTERED completion-slot pop signal. consume_result() is a pure read of
// the committed completion slot; instead of clearing in place it drives this
// wire, and commit() applies the staged clear. Mirrors the gather buffer's
// next_release_: an intra-class signal whose producer (consume_result(),
// called by the arbiter at sweep position #1) and consumer (commit()) both
// run within one tick. Not a Reg (no committed twin); reset at the owner's
// commit().
struct DivideDrainRequest {
    bool valid = false;
};

class DivideUnit : public ExecutionUnit, public RegisteredStage {
public:
    explicit DivideUnit(Stats& stats) : stats_(stats) {
        register_state(&busy_, &cycles_remaining_, &pending_result_,
                       &pending_deadline_, &post_cnt_, &post_result_,
                       &post_deadline_, &done_valid_, &done_, &logical_cycle_);
    }

    // FULL occupancy: compute (busy_), the completion PUSH stage in flight
    // (post_cnt_), or a buffered result awaiting its writeback drain
    // (done_valid_). The scheduler's issue gate reads this wire, so a new
    // divide cannot launch until the previous one's result has actually left
    // through the writeback port (spec §4.3/§4.6 — no completion overlap).
    bool current_busy() const override {
        return busy_.current() || post_cnt_.current() > 0 ||
               done_valid_.current();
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
    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override {
        reset_all();
        busy_this_cycle_.reset();
        accepted_this_cycle_.reset();
        next_drain_.reset();
        frozen_this_cycle_.reset();
    }
    bool current_has_result() const override;
    // A finished result traversing the completion PUSH stage — not yet in the
    // completion slot, but still in-flight work the pipeline-drain query must
    // see. REGISTERED committed-state accessor.
    bool current_post_pending() const { return post_cnt_.current() > 0; }
    // True when the buffered result's reserved-slot deadline has arrived (it
    // MUST drain this cycle). REGISTERED read of committed slot +
    // logical-clock state, same shape as current_has_result().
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
        // The completion slot is the result available for writeback this
        // cycle. The trace path runs after commit(), so it reads committed
        // state. Returns nullptr when the slot is empty.
        return done_valid_.current() ? &done_.current().result : nullptr;
    }

private:
    // kDivideLatency (execution_unit.h) is the MAX iteration count of ONE
    // lane-group — the per-group clamp upper bound for the radix-2 early-out,
    // NOT a fixed latency.
    static constexpr uint32_t kMaxGroupIterations = kDivideLatency;

    // Logical-clock offset from accept to the buffered result's reserved-slot
    // deadline. Derivation (1-warp, no-stall trace, the issue stage judges
    // the op @L, per-warp compute count K):
    //   L   : the scan judges the op      L+1 : it is selected
    //   L+2 : the act rank publishes it   L+3 : opcoll pulls the issue face
    //   L+4 : accept()/face (logical index n) — sets cycles_remaining=K+2,
    //         same-cycle decrements to K+1
    //   L+K+5 : compute occupancy ends (the face cycle, the operand SELECT
    //         cycle, then per-group INIT + iterations + FIXUP summed over
    //         active groups); the PUSH stage is loaded
    //   L+K+6 : result lands in the completion slot (committed)
    //   L + kDivideWorstCompute + 7 = L + kIssueToWritebackOffset[DIVIDE] :
    //         reserved writeback slot (the cycle the arbiter consumes).
    // The arbiter reads current_writeback_due() at cycle D using
    // logical_cycle_.current() = n(D-1). For the worst case
    // (K = kDivideWorstCompute) the result lands at L+K+4 with logical index
    // n + K + 2 and must be due immediately, draining at L+K+5. So
    // deadline = (logical index at accept) + (kDivideWorstCompute + 2). This
    // is INDEPENDENT of K (the result always finishes at-or-before the
    // deadline). Cross-check with the relative form: at load (logical index
    // n+K+2) the slack is (n + kDivideWorstCompute + 2) - (n + K + 2) =
    // kDivideWorstCompute - K. K = worst -> 0 (due at load, drains exactly
    // at the reserved slot); small K -> a wide opportunistic window. Both
    // endpoints check out.
    static constexpr uint32_t kDeadlineOffset = kDivideWorstCompute + 2;

    // Per-warp compute count K for one warp on the narrow datapath. Reads
    // the raw per-lane operands captured by the functional model on the DIV
    // path and selects signed/unsigned magnitudes via the decoded muldiv_op.
    // The warp's 32 lanes drain through kNumDivideLanes lanes in
    // kDivideLaneGroups sequential lane-groups; each group with at least one
    // ACTIVE lane charges its INIT cycle, its radix-2 iteration count
    // k_g = clamp(max over the group's active lanes of iters(lane), 1,
    // kMaxGroupIterations), and its FIXUP cycle; groups with no active lane
    // are skipped at zero cost. K = sum over active groups of (k_g + 2); a
    // warp with no active lane degenerates to K = 3 (one idle group). This
    // schedule POLICY lives entirely in the timing model.
    static uint32_t compute_cycles(const DispatchInput& input);

    Stats& stats_;
    // Every cross-cycle field is a Reg<T>.
    Reg<bool> busy_;
    Reg<uint32_t> cycles_remaining_;
    Reg<WritebackEntry> pending_result_;
    // The reserved-slot deadline (absolute logical time) of the in-flight
    // divide, computed at accept() so it is INDEPENDENT of the compute count
    // K. Carried alongside the compute state and copied into the PUSH stage
    // when compute finishes. (Computing it at the push would make it
    // K-dependent — wrong; the reserved slot is fixed by the issue cycle
    // alone.)
    Reg<uint64_t> pending_deadline_;
    // The single-stage completion PUSH pipe — the RTL's rank -> completion
    // slot register move. Loaded the cycle compute finishes with count 1;
    // decrements once per non-frozen cycle; stages the completion-slot load
    // when it reaches 0. Single-slot trivially: the unit reports busy until
    // the previous result drains, so no successor can be in flight while the
    // pipe holds a result (asserted).
    Reg<uint32_t> post_cnt_;
    Reg<WritebackEntry> post_result_;
    Reg<uint64_t> post_deadline_;
    // The single completion slot: one early-finished divide awaiting its
    // reserved writeback slot (or an earlier opportunistic drain). While
    // occupied the unit reports busy — there is never more than one divide
    // result in flight (no completion overlap, spec §4.6).
    Reg<bool> done_valid_;
    Reg<CompletedDivide> done_;
    // Logical clock: incremented by 1 at the top of every evaluate(); commit()
    // holds on a frozen cycle, so it advances only on unfrozen (logical)
    // cycles — the same gating as the scheduler bitmap, so the two never
    // drift. The absolute deadline in done_ is expressed against it.
    Reg<uint64_t> logical_cycle_;

    // Per-cycle scratch flags for Stats relocation. evaluate() assigns
    // busy_this_cycle_ fresh; accept() sets accepted_this_cycle_. Both
    // consumed at commit() so a re-evaluated frozen cycle does not
    // double-count div_stats.
    Wire<bool> busy_this_cycle_;
    Wire<bool> accepted_this_cycle_;
    // This cycle's sample of the arbiter's REGISTERED writeback stall, taken
    // ONCE at the top of evaluate(); commit() self-gates on it rather than
    // reading the arbiter, so this stage's commit is order-independent.
    Wire<bool> frozen_this_cycle_;

    // REGISTERED completion-slot pop signal. consume_result() drives it (a
    // pure read of the committed slot); commit() applies the staged clear and
    // reset()s the wire at the cycle boundary, mirroring the gather buffer's
    // next_release_. At most one divide retires per cycle (single writeback
    // arbiter port), so a single-slot signal is sufficient. The clear it
    // drives is EXEMPT from the freeze — the arbiter may grant a held due
    // divide on a frozen cycle, and a gated clear would drain it twice (spec
    // sec 4.7).
    Wire<DivideDrainRequest> next_drain_;

    // Nullptr-tolerant back-pointers for unit tests.
    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
