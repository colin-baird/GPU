#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/trace_event.h"
#include "gpu_sim/sfu_descriptor.h"
#include "gpu_sim/timing/reg.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>

namespace gpu_sim {

// ---------------------------------------------------------------------------
// Scheduler issue-scoreboard constants.
//
// `ExecUnit` (in types.h) has no COUNT sentinel; the tables below are indexed
// by the enum value of the eight real units (ALU..COPY, excluding NONE), so
// the count is fixed here. Enum order is ALU, MULTIPLY, DIVIDE, LDST, SFU,
// SYSTEM, TENSOR, COPY, NONE — note LDST precedes SFU and COPY is last before
// NONE, so the table initializers below must follow that order.
constexpr uint32_t kExecUnitCount = 8;  // ALU..COPY

// Fixed iteration / pipeline latencies. The SFU (spec sec 2.3) is an iterative
// fixed-shape unit (a single busy flag + countdown — see sfu_unit.h) whose
// per-warp occupancy is RUNTIME: ceil(WARP_SIZE / num_sfu_lanes) drain-group
// cycles plus the 8-stage lane pipeline (SFU_PIPE_DEPTH). Like MULTIPLY it is armed
// from a scheduler-side runtime value (sfu_iteration_latency_), NOT from the
// compile-time kUnitIterationLatency table, so its slot there is 0.
// MULTIPLY is a fully-pipelined unit whose depth is the SimConfig field
// `multiply_pipeline_stages` (default 3). The default constant below is used
// only for default-table documentation/tests; the live WarpScheduler computes
// multiply writeback offsets and bitmap length from the configured runtime
// depth.
//
// The divide unit is narrower than the warp (spec §4.6): a warp drains
// through kNumDivideLanes iterative lanes in ceil(WARP_SIZE / lanes)
// sequential lane-GROUPS, each group taking its own INIT cycle, a
// data-dependent radix-2 iteration count, and a FIXUP cycle. kDivideLatency
// is the MAX iteration count of ONE lane-group (the per-group radix-2
// early-out clamp bound) — NOT a fixed compute latency.
// DivideUnit::accept() computes the per-warp compute count
//   K = sum over ACTIVE groups of (k_g + 2),   k_g in [1, kDivideLatency]
// (groups with no active lane are skipped at zero cost; a warp with no
// active group degenerates to K = 3). The divide DOES reserve a WORST-CASE
// writeback slot at issue + kIssueToWritebackOffset[DIVIDE]
// (= kDivideWorstCompute + 7 — the four issue-path edges, then the worst-case K+2 compute occupancy incl.
// the accept/face cycle and the operand SELECT cycle, plus the completion
// PUSH stage, plus the remaining
// registered edge to the arbiter), exactly as a fixed-latency unit does: the
// reserved slot guarantees a drain time so the divide never preempts a fixed
// unit, and the result drains OPPORTUNISTICALLY into any earlier idle port
// cycle. The unit holds ONE result and stays busy until that result drains
// (no completion overlap — measured to buy nothing on real workloads), so
// the compute-side structural hazard is the backward busy-wire gate (full
// occupancy: compute + buffered result) plus a small travel-window
// countdown; the writeback-side hazard is the reserved bitmap slot.
constexpr uint32_t kDivideLatency = 32;
// Divide lane count (the RTL dispatch_pkg's DIV_LANES constant mirrors
// this). Compile-time: the divide's reserved-slot offset — and with it the
// writeback-bitmap length — derives from it.
constexpr uint32_t kNumDivideLanes = 4;
// Number of lane-groups a warp drains through the divide datapath.
inline constexpr uint32_t compute_divide_lane_groups(uint32_t num_divide_lanes) {
    return (WARP_SIZE + num_divide_lanes - 1) / num_divide_lanes;
}
constexpr uint32_t kDivideLaneGroups = compute_divide_lane_groups(kNumDivideLanes);
// Worst-case per-warp compute count K: every group active at the full
// per-group iteration clamp, each paying its INIT and FIXUP cycles.
constexpr uint32_t kDivideWorstCompute = kDivideLaneGroups * (kDivideLatency + 2);
constexpr uint32_t kMulPipelineStages = 4;
// Default SFU lane count (SimConfig::num_sfu_lanes). The SFU is narrower than
// the warp (one private segment-table copy + one DSP per lane): a warp drains
// through in ceil(WARP_SIZE / lanes) group cycles, LDST-addr-gen style.
constexpr uint32_t kNumSfuLanes = 2;
// Default multiply lane count (SimConfig::num_multiply_lanes). The multiply
// unit is deliberately narrower than the warp: post-tensor-core-pivot, scalar
// MUL/MULH* traffic is scaffolding (rescale, interpolation, address math), so
// a warp-wide bank of 32 32x32 multipliers (~the DSP budget of the entire
// 16x16 INT8 systolic array) is not warranted. A warp drains through the
// lanes in ceil(WARP_SIZE / lanes) groups, LDST-addr-gen style.
constexpr uint32_t kNumMultiplyLanes = 4;

inline constexpr uint32_t exec_unit_index(ExecUnit u) {
    return static_cast<uint32_t>(u);
}

// Number of lane-groups a warp drains through the multiply unit's front end:
// ceil(WARP_SIZE / num_multiply_lanes). Group i enters the multiply pipeline
// i cycles after accept, so the last result completes (groups - 1) cycles
// after a full-width unit's would — the term added to the writeback offset —
// and the front end frees for the next op after `groups` cycles — the
// scheduler's issue-spacing countdown.
inline constexpr uint32_t compute_multiply_drain_groups(uint32_t num_multiply_lanes) {
    return (WARP_SIZE + num_multiply_lanes - 1) / num_multiply_lanes;
}

// Number of lane-groups a warp drains through the SFU front end:
// ceil(WARP_SIZE / num_sfu_lanes). This is the per-warp issue spacing (the
// scheduler's sfu_iteration_latency_ / the unit's busy occupancy minus the
// drain).
inline constexpr uint32_t compute_sfu_drain_groups(uint32_t num_sfu_lanes) {
    return (WARP_SIZE + num_sfu_lanes - 1) / num_sfu_lanes;
}

// Per-warp SFU occupancy (spec sec 2.3.4/4.6): the drain-group window (which
// absorbs the descriptor-select face cycle) plus the 8-stage lane pipeline
// (SFU_PIPE_DEPTH). This is the value the SfuUnit loads into its busy countdown
// AND the scheduler arms into unit_busy_[SFU]. At the default num_sfu_lanes =
// 2: ceil(32/2) + 8 = 24. The writeback offset is this + 2 (the two remaining
// REGISTERED forward edges), i.e. 26.
inline constexpr uint32_t compute_sfu_occupancy(uint32_t num_sfu_lanes) {
    return compute_sfu_drain_groups(num_sfu_lanes) + sfu::SFU_PIPE_DEPTH;
}

// Per-unit structural-hazard iteration latency. 0 => no compile-time
// structural input gate. >0 => iterative: the unit cannot accept a new op for
// this many cycles after an issue to it. ALUUnit accept()s unconditionally
// (one op/cycle, fully pipelined). MULTIPLY has a runtime-configured drain
// spacing (compute_multiply_drain_groups(num_multiply_lanes)) armed from the
// scheduler's multiply_iteration_latency_, not this table — the same shape as
// LDST's runtime addr-gen spacing. SfuUnit carries a single busy flag the next
// accept() would clobber; its occupancy is likewise runtime
// (compute_sfu_occupancy(num_sfu_lanes)) and armed from the scheduler's
// sfu_iteration_latency_, so its slot here is 0 too. DivideUnit also carries a
// single busy slot, but its latency is
// data-dependent (radix-2 early-out) and can be delayed by LDST preemption,
// so it CANNOT use a compile-time countdown: its structural hazard is gated
// by the scheduler's backward busy-wire read of the divide unit plus a small
// issue->accept travel window (see warp_scheduler.cpp).
constexpr std::array<uint32_t, kExecUnitCount> kUnitIterationLatency = [] {
    std::array<uint32_t, kExecUnitCount> t{};
    t[exec_unit_index(ExecUnit::ALU)]      = 0;                // fully pipelined
    t[exec_unit_index(ExecUnit::MULTIPLY)] = 0;                // runtime drain
                                                               // spacing (see
                                                               // above), not a
                                                               // compile-time
                                                               // latency
    t[exec_unit_index(ExecUnit::DIVIDE)]   = 0;                // variable latency:
                                                               // structural hazard
                                                               // enforced by the
                                                               // scheduler's backward
                                                               // busy-wire gate +
                                                               // travel-window
                                                               // countdown, not a
                                                               // compile-time latency
    t[exec_unit_index(ExecUnit::LDST)]     = 0;                // FIFO accounting
    t[exec_unit_index(ExecUnit::SFU)]      = 0;                // runtime occupancy
                                                               // (sfu_iteration_
                                                               // latency_), not a
                                                               // compile-time
                                                               // latency
    t[exec_unit_index(ExecUnit::SYSTEM)]   = 0;                // no fixed unit
    t[exec_unit_index(ExecUnit::TENSOR)]   = 0;                // off-arbiter
                                                               // orchestrator,
                                                               // self-scheduled
                                                               // (own FIFO
                                                               // occupancy gate,
                                                               // not this
                                                               // countdown)
    t[exec_unit_index(ExecUnit::COPY)]     = 0;                // off-arbiter copy
                                                               // engine, same
                                                               // shape as TENSOR
                                                               // (own command
                                                               // FIFO gate)
    return t;
}();

// Issue -> writeback distance per unit, in cycles for the default
// configuration, anchored at the ISSUE STAGE'S EVALUATION CYCLE (the cycle the
// §4.3 scan judges the candidate). The issue stage is three registered ranks
// deep -- eligibility, selection, action -- and the dispatch face stands four
// registered edges after the evaluation (evaluate -> select -> act/issue face
// -> operand collect -> unit accept), so every offset below is those edges
// plus the unit's own datapath depth. The live scheduler uses
// compute_issue_to_writeback_offset(unit, configured_mul_depth); this default
// table is retained for tests that explicitly bind the default. TMEMRD runs on
// the ALU (offset 8, an ordinary GPRF writeback); TMMA/TMEMLD/TMEMZ run on the
// TENSOR orchestrator, which is entirely off-arbiter (spec sec 4.6.1, 4.7) and
// reserves NO GPRF bitmap slot (offset 0) -- its completion timing is governed
// by the orchestrator's own stream/FIFO schedule, not a reserved-slot offset.
constexpr uint32_t kIssuePathEdges = 4;   // evaluate -> select -> act -> opcol -> accept

constexpr std::array<uint32_t, kExecUnitCount> kIssueToWritebackOffset = [] {
    std::array<uint32_t, kExecUnitCount> t{};
    t[exec_unit_index(ExecUnit::ALU)]      = 8;                      // 3 pipe boundaries + 4
                                                                     // issue-path edges + the
                                                                     // unit->arbiter edge (the
                                                                     // RTL EX0/EX1/EX2/EX3 shape)
    t[exec_unit_index(ExecUnit::MULTIPLY)] =                         // stages + 4
        kMulPipelineStages + kIssuePathEdges +                       //   + lane-drain tail:
        (compute_multiply_drain_groups(kNumMultiplyLanes) - 1);      //   last group enters
                                                                     //   (groups-1) late
    t[exec_unit_index(ExecUnit::DIVIDE)]   = kDivideWorstCompute + 7; // worst-case
                                                                     // reserved slot;
                                                                     // exact
                                                                     // derivation at
                                                                     // the runtime
                                                                     // accessor's
                                                                     // DIVIDE case
                                                                     // below
    t[exec_unit_index(ExecUnit::LDST)]     = 0;                      // never reserves
    t[exec_unit_index(ExecUnit::SFU)]      =                         // occupancy + 4
        compute_sfu_occupancy(kNumSfuLanes) + kIssuePathEdges;       //   (= 24 + 4 = 28)
    t[exec_unit_index(ExecUnit::SYSTEM)]   = 0;                      // no writeback
    t[exec_unit_index(ExecUnit::TENSOR)]   = 0;                      // off-arbiter
                                                                     // orchestrator;
                                                                     // reserves no
                                                                     // GPRF slot
    t[exec_unit_index(ExecUnit::COPY)]     = 0;                      // off-arbiter
                                                                     // copy engine;
                                                                     // no result, no
                                                                     // GPRF slot
    return t;
}();

inline constexpr uint32_t compute_issue_to_writeback_offset(
    ExecUnit unit, uint32_t multiply_pipeline_stages,
    uint32_t num_multiply_lanes, uint32_t num_sfu_lanes = kNumSfuLanes) {
    uint32_t offset = 0;
    switch (unit) {
        case ExecUnit::ALU:
            // The ALU is a 4-stage pipeline (EX0 broadcast/decode, EX1 lane
            // compute, EX2 select/reduce, EX3 resolve/writeback — spec sec
            // 4.6): 3 internal stage boundaries + the 4 REGISTERED edges of
            // the issue path + the unit->arbiter edge. Fully pipelined — the
            // offset is depth, never spacing.
            offset = 3 + kIssuePathEdges + 1;
            break;
        case ExecUnit::MULTIPLY:
            // The last of the ceil(WARP_SIZE/lanes) lane-groups enters the
            // multiply pipeline (groups - 1) cycles after accept, so the
            // full-warp result completes that much after a warp-wide unit's
            // stages-deep offset.
            offset = multiply_pipeline_stages + kIssuePathEdges +
                     (compute_multiply_drain_groups(num_multiply_lanes) - 1);
            break;
        case ExecUnit::SFU:
            // The SFU reserves a writeback slot at issue + (occupancy + 4): the
            // runtime per-warp occupancy plus the four REGISTERED issue-path
            // edges (the occupancy already ends at the arbiter's face). See
            // compute_sfu_occupancy.
            offset = compute_sfu_occupancy(num_sfu_lanes) + kIssuePathEdges;
            break;
        case ExecUnit::DIVIDE:
            // The divide reserves a WORST-CASE writeback slot at issue so it
            // never preempts a fixed unit; an early-finished result drains
            // opportunistically (or here at the latest) from the unit's
            // single completion buffer. Derivation (evaluate @L): the face
            // accepts at L+4 (the four registered issue-path edges), compute
            // occupies K+2 cycles including the face and the operand SELECT
            // cycle (K = per-group INIT + iterations + FIXUP, summed over
            // active groups), the PUSH stage loads the completion buffer at
            // L+K+6, and the arbiter can consume it from L+K+7 — so the
            // worst case is kDivideWorstCompute + 7. See divide_unit.h.
            offset = kDivideWorstCompute + 3 + kIssuePathEdges;
            break;
        case ExecUnit::TENSOR:
            // The TENSOR orchestrator (TMMA/TMEMLD/TMEMZ) is entirely
            // off-arbiter (spec sec 4.6.1, 4.7); it reserves no GPRF bitmap
            // slot, so its issue->writeback offset is 0. (TMEMRD, the one
            // TMEM-adjacent op that DOES retire on the GPRF port, runs on the
            // ALU and uses the ALU case above.)
            offset = 0;
            break;
        case ExecUnit::COPY:
            // The copy engine (CPASYNC, spec sec 2.7) is off-arbiter like the
            // TENSOR orchestrator: no result, no GPRF writeback slot.
            offset = 0;
            break;
        case ExecUnit::LDST:
        case ExecUnit::SYSTEM:
        case ExecUnit::NONE:
        default:
            offset = 0;
            break;
    }
    return offset;
}

// Per-issue issue->writeback offset for the default multiply/SFU depth/lanes.
inline constexpr uint32_t compute_issue_to_writeback_offset(ExecUnit unit) {
    return compute_issue_to_writeback_offset(unit, kMulPipelineStages,
                                             kNumMultiplyLanes, kNumSfuLanes);
}

inline constexpr uint32_t compute_writeback_bitmap_len(
    uint32_t multiply_pipeline_stages, uint32_t num_multiply_lanes,
    uint32_t num_sfu_lanes = kNumSfuLanes) {
    // DIVIDE is included again: it reserves a worst-case writeback slot at
    // issue + (kDivideWorstCompute + 5), the largest offset by far (the
    // narrow datapath's sequential lane-groups stretch the worst case), so
    // the bitmap must be long enough to hold it (LDST loads retire variably
    // via the gather buffer and still reserve nothing).
    return 1 + std::max({
        compute_issue_to_writeback_offset(ExecUnit::ALU, multiply_pipeline_stages,
                                          num_multiply_lanes, num_sfu_lanes),
        compute_issue_to_writeback_offset(ExecUnit::MULTIPLY, multiply_pipeline_stages,
                                          num_multiply_lanes, num_sfu_lanes),
        compute_issue_to_writeback_offset(ExecUnit::DIVIDE, multiply_pipeline_stages,
                                          num_multiply_lanes, num_sfu_lanes),
        compute_issue_to_writeback_offset(ExecUnit::SFU, multiply_pipeline_stages,
                                          num_multiply_lanes, num_sfu_lanes),
    });
}

// Default bitmap length. WarpScheduler sizes its live bitmap with the runtime
// multiply depth/lanes; this constant remains for default-config test
// expectations.
constexpr uint32_t kWritebackBitmapLen =
    compute_writeback_bitmap_len(kMulPipelineStages, kNumMultiplyLanes);

struct WritebackEntry {
    bool valid = false;
    uint32_t warp_id = 0;
    uint8_t dest_reg = 0;
    std::array<uint32_t, WARP_SIZE> values{};
    ExecUnit source_unit = ExecUnit::NONE;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    uint64_t issue_cycle = 0;  // For latency tracking
    // Per-lane active mask this result was produced under (spec sec 2.6/4.7).
    // The functional model owns the architectural GPRF write and already
    // applies the per-lane enables at execute time, so this field is
    // timing/observability-only: it makes the masked writeback visible to the
    // cycle snapshot / trace without the timing model re-deriving the mask.
    // Defaults to the full 32-lane mask so a uniform (divergence-free) binary
    // is bit-identical to the pre-divergence model.
    uint32_t active_mask = 0xFFFFFFFFu;
    // True for a SharedMemoryUnit (SHLD) completion (spec sec 5.7). Both
    // LDST-typed writeback sources present source_unit == LDST; the arbiter
    // uses this to attribute a preemption of a due reserved-slot writeback
    // to the scratchpad path (smem_writeback_preempt_cycles) rather than to
    // the global gather buffer.
    bool from_scratchpad = false;
};

// COMBINATIONAL-backward branch-redirect signal. The producer (ALUUnit)
// asserts next_redirect_ when a branch resolves with misprediction during
// its evaluate(); FetchStage and DecodeStage read next_redirect() at the
// top of their own evaluate() the SAME cycle and flush as needed. Under
// Principle 6 a redirect is a backward control signal: the back-to-front
// evaluate sweep runs the ALU before the frontend, so the transient is
// delivered with zero handoff latency and there is no current_* twin and
// no commit() flip.
struct RedirectRequest {
    bool valid = false;
    uint32_t warp_id = 0;
    uint32_t target_pc = 0;

    // Combinational gate used by every same-cycle consumer of a register
    // whose committed value may belong to a doomed warp this cycle (fetch's
    // READY/STALL gate, fetch's eligibility-scan inflight_to_w term, decode's
    // pull of fetch.current_output, ...). The synthesis-faithful "consumer
    // ANDs its read of Q with !redirect_for_this_warp" mask. Single helper so
    // future consumers can't drift from each other.
    bool targets(uint32_t w) const { return valid && warp_id == w; }
};

class ExecutionUnit {
public:
    virtual ~ExecutionUnit() = default;
    // Back-pressure discipline (REGISTERED + back-pressure direction):
    // current_busy() is a const accessor that reads only the unit's own
    // committed (current_*) state and returns true while the unit holds
    // any work in flight — a DRAIN-occupancy predicate, not an
    // accept-readiness one: the fixed-latency units count their skid
    // rank, so a unit reports busy for one unfrozen edge after its result
    // was consumed (the skid still shadows the retired entry), and the
    // divide reports busy until its completion slot is granted.
    //
    // The WarpScheduler does not poll current_busy() for issue gating — it
    // predicts unit availability scheduler-side (the unit_busy_ countdowns
    // + the writeback bitmap). current_busy() is retained for the
    // panic-drain query (TimingModel::execution_units_drained) and unit
    // tests. ExecutionUnit is a separate hierarchy from PipelineStage
    // (units produce results consumed by WritebackArbiter rather than
    // participating in the unified evaluate/commit fan-in), but both
    // hierarchies share the discipline. See resources/timing_discipline.md.
    virtual bool current_busy() const = 0;
    // Explicit double-buffering. seed_next() copies every internal
    // carry-forward field current_* -> next_* at the top of the tick,
    // before evaluate(). It makes the "next_* == current_* on entry to
    // evaluate()" precondition explicit and unconditional, so a stalled
    // cycle (skipped commit()) re-establishes it and the next evaluate()
    // re-runs identically — the prerequisite for the writeback stall.
    // Units whose evaluate() re-stages every enrolled Reg each tick
    // (ALUUnit — its pipe slots restage from the accept wire and the prior
    // slot's committed value) implement it as an empty body. Called for every unit at the top of
    // TimingModel::tick(), alongside Scoreboard::seed_next() /
    // BranchShadowTracker::seed_next().
    virtual void seed_next() = 0;
    virtual void evaluate() = 0;
    virtual void commit() = 0;
    virtual void reset() = 0;
    // REGISTERED unit->arbiter edge. current_has_result() reads the unit's
    // committed writeback face; the writeback arbiter reads it one cycle after
    // the unit produced the result. consume_result() is a PURE READ for the
    // fixed-latency units (ALU/MUL/SFU) — it returns the committed
    // WritebackEntry and mutates nothing; the ranks behind it advance only on
    // the unit's own clock-edge commit.
    //
    // Those units carry TWO ranks at the face (spec sec 4.7): the result rank,
    // overwritten fresh on every unfrozen edge ("the overwrite is the
    // consume"), and the SKID rank behind it, which copies the result rank on
    // that same edge and so holds exactly what the overwrite would have
    // discarded. Both accessors return the SELECTED face — the skid rank while
    // the arbiter's registered writeback stall is high, the result rank while
    // it is low — so a result preempted by a load is presented again, from the
    // skid rank, on the first cycle the port frees. Nothing is added to the
    // unfrozen path: the skid rank shadows only entries the overwrite
    // discards, and is presented only while frozen.
    //
    // The LoadGatherBufferFile (the only remaining variable-latency source)
    // drives a same-cycle backward wire from consume_result() (next_release_)
    // so a won load clears even though the freeze would otherwise hold it;
    // this wire drive is the documented exception to "consume_result() mutates
    // nothing." The DivideUnit's consume_result() likewise stages its
    // completion-slot clear via a backward wire applied at its commit()
    // (gather-buffer style), and that clear is exempt from the freeze because
    // the arbiter may grant a held due divide on a frozen cycle; see
    // divide_unit.h.
    virtual bool current_has_result() const = 0;
    virtual WritebackEntry consume_result() = 0;
    virtual ExecUnit get_type() const = 0;

    // REGISTERED unit->arbiter edge. True when this source has a result whose
    // RESERVED writeback slot is the current cycle, i.e. it MUST drain now.
    // Only the DivideUnit overrides this (its completion slot carries a
    // reserved-slot deadline). Every fixed-latency unit and the gather buffer
    // leave the default false: a fixed unit's reserved slot coincides with the
    // cycle its result reaches the presented rank (so current_has_result()
    // already means "due"), and the gather buffer is a pure variable source.
    virtual bool current_writeback_due() const { return false; }
};

// Test-only ExecutionUnit subclass: a queue of pre-built WritebackEntry values
// that tests inject directly via enqueue() and the WritebackArbiter pops via
// consume_result(). Not used in production — production wb-arbiter sources
// are the fixed-latency units (ALU/MULTIPLY/DIVIDE/SFU), the TENSOR
// orchestrator (off-arbiter — see tensor_unit.h), the
// LoadGatherBufferFile, and the SharedMemoryUnit. Even so, the
// class participates in production wiring through the same WritebackArbiter
// interface as the real units, so discipline-compliance matters even for the
// test source.
//
// The storage is a Reg<std::deque<...>>. enqueue() and consume_result()
// each stage their mutation on next_mut() and immediately commit() — the
// canonical test-fixture pattern (the same shape as Reg::initialize() for
// whole-value writes). The arbiter's same-cycle current_has_result() sees
// the value the test wrote. The class derives RegisteredStage so the
// lint's state-shape rule passes; reset() delegates to reset_all(), and
// the seed_next() / commit() overrides remain empty bodies because the
// queue's mutations self-commit inline.
class QueuedWritebackSource : public ExecutionUnit, public RegisteredStage {
public:
    explicit QueuedWritebackSource(ExecUnit type) : type_(type) {
        register_state(&queue_);
    }

    void enqueue(const WritebackEntry& entry) {
        if (entry.valid) {
            // Stage the push on next_, then commit immediately so the
            // arbiter's same-cycle current_has_result() observes it. This
            // is the test-fixture analog of Reg::initialize(value).
            queue_.next_mut().push_back(entry);
            queue_.commit();
        }
    }

    // No carry-forward double-buffered state to seed beyond the Reg's own
    // auto-seed — same shape as ALUUnit which also implements this as an
    // empty body.
    void seed_next() override {}
    void evaluate() override {}
    void commit() override {}
    void reset() override { reset_all(); }
    // QueuedWritebackSource has no dispatch input; it is never "busy" from
    // the scheduler's perspective (the scheduler never targets it).
    bool current_busy() const override { return false; }
    bool current_has_result() const override { return !queue_.current().empty(); }

    // consume_result() pops the queue front. QueuedWritebackSource is a
    // variable-latency source (not a fixed-latency unit on the writeback
    // bitmap) and is not subject to the writeback stall, so the pop here is
    // not a stalled-cycle re-evaluation hazard.
    //
    // Read the front from current(), stage the pop on next_, then commit
    // immediately. The interposed commit is the same test-fixture pattern
    // enqueue() uses — tests calling arbiter.evaluate() (which calls
    // consume_result() inline) expect the pop to be visible the same cycle,
    // with no separately-invoked commit.
    WritebackEntry consume_result() override {
        WritebackEntry entry = queue_.current().front();
        queue_.next_mut().pop_front();
        queue_.commit();
        return entry;
    }

    ExecUnit get_type() const override { return type_; }

    size_t queue_depth() const { return queue_.current().size(); }

private:
    ExecUnit type_;
    // Storage as a Reg<std::deque<...>>. Enrolled in the RegisteredStage
    // mixin so reset_all() drives it; the production-side commit_all() is
    // not called here because the test-only mutators (enqueue /
    // consume_result) self-commit the Reg inline so the staged slot
    // becomes current the same instant the test writes it.
    Reg<std::deque<WritebackEntry>> queue_;
};

} // namespace gpu_sim
