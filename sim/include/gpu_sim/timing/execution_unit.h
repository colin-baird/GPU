#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/trace_event.h"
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
// by the enum value of the seven real units (ALU..ACCUM, excluding NONE), so
// the count is fixed here. Enum order is ALU, MULTIPLY, DIVIDE, LDST, TLOOKUP,
// SYSTEM, ACCUM, NONE — note LDST precedes TLOOKUP and ACCUM is last before
// NONE, so the table initializers below must follow that order.
constexpr uint32_t kExecUnitCount = 7;  // ALU..ACCUM

// Fixed iteration / pipeline latencies. TLOOKUP is an iterative fixed-latency
// unit (a single busy flag + countdown — see tlookup_unit.h); its latency is
// the single source of truth here and the unit references this constant.
// MULTIPLY is a fully-pipelined unit whose depth is the SimConfig field
// `multiply_pipeline_stages` (default 3). The default constant below is used
// only for default-table documentation/tests; the live WarpScheduler computes
// multiply writeback offsets and bitmap length from the configured runtime
// depth.
//
// kDivideLatency is the MAX divide iteration count (the radix-2 early-out
// clamp bound). It is NOT a fixed compute latency — DivideUnit::accept()
// computes a per-warp iteration count and clamps it to [1, kDivideLatency],
// and the early-finished result is buffered in the divide unit's completion
// FIFO (see divide_unit.h). But the divide DOES reserve a WORST-CASE
// writeback slot at issue + kIssueToWritebackOffset[DIVIDE] (= kDivideLatency
// + 2), exactly as the original fixed-latency design did: the reserved slot
// guarantees a drain time so the divide never preempts a fixed unit. The
// compute-side structural hazard is enforced by a backward busy-wire gate
// (compute-only) plus a small travel-window countdown; the writeback-side
// hazard is the reserved bitmap slot.
constexpr uint32_t kDivideLatency = 32;
constexpr uint32_t kTlookupLatency = 17;
constexpr uint32_t kMulPipelineStages = 3;

inline constexpr uint32_t exec_unit_index(ExecUnit u) {
    return static_cast<uint32_t>(u);
}

// Per-unit structural-hazard iteration latency. 0 => no compile-time
// structural input gate. >0 => iterative: the unit cannot accept a new op for
// this many cycles after an issue to it. ALUUnit and MultiplyUnit accept()
// unconditionally (one op/cycle, fully pipelined). TLookupUnit carries a
// single busy flag the next accept() would clobber, so it is iterative with a
// compile-time latency. DivideUnit also carries a single busy slot, but its
// latency is data-dependent (radix-2 early-out) and can be delayed by LDST
// preemption, so it CANNOT use a compile-time countdown: its structural
// hazard is gated by the scheduler's backward busy-wire read of the divide
// unit plus a small issue->accept travel window (see warp_scheduler.cpp).
constexpr std::array<uint32_t, kExecUnitCount> kUnitIterationLatency = [] {
    std::array<uint32_t, kExecUnitCount> t{};
    t[exec_unit_index(ExecUnit::ALU)]      = 0;                // fully pipelined
    t[exec_unit_index(ExecUnit::MULTIPLY)] = 0;                // fully pipelined
    t[exec_unit_index(ExecUnit::DIVIDE)]   = 0;                // variable latency:
                                                               // structural hazard
                                                               // enforced by the
                                                               // scheduler's backward
                                                               // busy-wire gate +
                                                               // travel-window
                                                               // countdown, not a
                                                               // compile-time latency
    t[exec_unit_index(ExecUnit::LDST)]     = 0;                // FIFO accounting
    t[exec_unit_index(ExecUnit::TLOOKUP)]  = kTlookupLatency;  // sequential
    t[exec_unit_index(ExecUnit::SYSTEM)]   = 0;                // no fixed unit
    t[exec_unit_index(ExecUnit::ACCUM)]    = 0;                // fully pipelined
    return t;
}();

// Issue -> writeback distance per unit, in cycles for the default
// configuration. Every forward edge on the scheduler->opcoll->unit->arbiter
// path is REGISTERED, contributing 3 cycles of pipeline depth across the
// chain. The live scheduler uses compute_issue_to_writeback_offset(unit,
// configured_mul_depth); this default table is retained for tests that
// explicitly bind the default. VDOT8 and MOV_G2A run on the ACCUM unit, which
// retires on the separate accumulator writeback port and reserves NO bitmap
// slot (offset 0): its latency is internal to the unit (the multiply pipeline
// depth, reused by AccumUnit), not a reserved-slot offset.
constexpr std::array<uint32_t, kExecUnitCount> kIssueToWritebackOffset = [] {
    std::array<uint32_t, kExecUnitCount> t{};
    t[exec_unit_index(ExecUnit::ALU)]      = 3;                      // 0 + 3 REGISTERED edges
    t[exec_unit_index(ExecUnit::MULTIPLY)] = kMulPipelineStages + 2; // (stages-1) + 3
    t[exec_unit_index(ExecUnit::DIVIDE)]   = kDivideLatency + 2;     // worst-case
                                                                     // reserved slot;
                                                                     // (LATENCY-1) + 3
    t[exec_unit_index(ExecUnit::LDST)]     = 0;                      // never reserves
    t[exec_unit_index(ExecUnit::TLOOKUP)]  = kTlookupLatency + 2;    // (LATENCY-1) + 3
    t[exec_unit_index(ExecUnit::SYSTEM)]   = 0;                      // no writeback
    t[exec_unit_index(ExecUnit::ACCUM)]    = 0;                      // separate accum
                                                                     // port; reserves
                                                                     // no GPRF slot
    return t;
}();

inline constexpr uint32_t compute_issue_to_writeback_offset(
    ExecUnit unit, uint32_t multiply_pipeline_stages) {
    uint32_t offset = 0;
    switch (unit) {
        case ExecUnit::ALU:
            offset = 3;
            break;
        case ExecUnit::MULTIPLY:
            offset = multiply_pipeline_stages + 2;
            break;
        case ExecUnit::TLOOKUP:
            offset = kTlookupLatency + 2;
            break;
        case ExecUnit::DIVIDE:
            // The divide reserves a WORST-CASE writeback slot at issue so it
            // never preempts a fixed unit; an early-finished result drains
            // opportunistically (or here at the latest) from the completion
            // FIFO. See divide_unit.h.
            offset = kDivideLatency + 2;
            break;
        case ExecUnit::ACCUM:
            // The ACCUM unit (VDOT8 / MOV_G2A) retires on the separate
            // accumulator writeback port; it reserves no GPRF bitmap slot, so
            // its issue->writeback offset is 0 (its real latency is internal
            // to the unit, modelled by its own pipeline).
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

// Per-issue issue->writeback offset for the default multiply depth.
inline constexpr uint32_t compute_issue_to_writeback_offset(ExecUnit unit) {
    return compute_issue_to_writeback_offset(unit, kMulPipelineStages);
}

inline constexpr uint32_t compute_writeback_bitmap_len(uint32_t multiply_pipeline_stages) {
    // DIVIDE is included again: it reserves a worst-case writeback slot at
    // issue + (kDivideLatency + 2), the largest offset, so the bitmap must be
    // long enough to hold it (LDST loads retire variably via the gather
    // buffer and still reserve nothing).
    return 1 + std::max({
        compute_issue_to_writeback_offset(ExecUnit::ALU, multiply_pipeline_stages),
        compute_issue_to_writeback_offset(ExecUnit::MULTIPLY, multiply_pipeline_stages),
        compute_issue_to_writeback_offset(ExecUnit::DIVIDE, multiply_pipeline_stages),
        compute_issue_to_writeback_offset(ExecUnit::TLOOKUP, multiply_pipeline_stages),
    });
}

// Default bitmap length. WarpScheduler sizes its live bitmap with the runtime
// multiply depth; this constant remains for default-config test expectations.
constexpr uint32_t kWritebackBitmapLen =
    compute_writeback_bitmap_len(kMulPipelineStages);

struct WritebackEntry {
    bool valid = false;
    uint32_t warp_id = 0;
    uint8_t dest_reg = 0;
    std::array<uint32_t, WARP_SIZE> values{};
    ExecUnit source_unit = ExecUnit::NONE;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    uint64_t issue_cycle = 0;  // For latency tracking
    // Accumulator-file writeback bypass. When writes_accum is set the result is
    // destined for the special-purpose accumulator file (VDOT8 / MOV_G2A), not
    // the GPRF, so the arbiter drains it on the separate accumulator writeback
    // port and clears the accumulator pending bit at accum_index. dest_reg is
    // forced to 0 on such entries so the GPRF clear path never fires.
    bool writes_accum = false;
    uint8_t accum_index = 0;

    // Route this entry's destination, keeping the accumulator-write invariant
    // in one place: an accumulator-destined result (VDOT8 / MOV_G2A) sets
    // writes_accum and forces dest_reg=0 so only the arbiter's separate accum
    // port retires it; a GPRF result carries the architectural rd. Every
    // accum-writing unit funnels through here so none can forget the dest_reg=0
    // zeroing — omitting it would double-retire the entry via the GPRF clear
    // path on top of the accum-port clear.
    void route_dest(bool to_accum, uint8_t rd, uint8_t acc_index) {
        writes_accum = to_accum;
        accum_index = acc_index;
        dest_reg = to_accum ? 0 : rd;
    }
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
    // committed (current_*) state and returns true when the unit cannot
    // accept more work this cycle.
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
    // Units with no carry-forward state (ALUUnit — 1-cycle latency)
    // implement it as an empty body. Called for every unit at the top of
    // TimingModel::tick(), alongside Scoreboard::seed_next() /
    // BranchShadowTracker::seed_next().
    virtual void seed_next() = 0;
    virtual void evaluate() = 0;
    virtual void commit() = 0;
    virtual void reset() = 0;
    // REGISTERED unit->arbiter edge. current_has_result() reads the unit's
    // committed result-buffer state (current_result_buffer_.valid); the
    // writeback arbiter reads it one cycle after the unit produced the
    // result. consume_result() is a PURE READ for the fixed-latency units
    // (ALU/MUL/TLOOKUP) — it returns the committed WritebackEntry and mutates
    // nothing. A preempted (unconsumed) fixed-latency result is held across a
    // writeback stall by the stalled unit's gated commit(); the unit's
    // evaluate() overwrites next_result_buffer_ fresh each non-stalled cycle,
    // so a consumed result naturally clears with no invalidation.
    //
    // The LoadGatherBufferFile (the only remaining variable-latency source)
    // drives a same-cycle backward wire from consume_result() (next_release_)
    // so a won load clears even though the global writeback stall would
    // otherwise freeze it; this wire drive is the documented exception to
    // "consume_result() mutates nothing." The DivideUnit's consume_result()
    // likewise stages a FIFO pop via a backward wire applied at its commit()
    // (gather-buffer style); see divide_unit.h.
    virtual bool current_has_result() const = 0;
    virtual WritebackEntry consume_result() = 0;
    virtual ExecUnit get_type() const = 0;

    // REGISTERED unit->arbiter edge. True when this source has a result whose
    // RESERVED writeback slot is the current cycle, i.e. it MUST drain now.
    // Only the DivideUnit overrides this (its completion FIFO front carries a
    // reserved-slot deadline). Every fixed-latency unit and the gather buffer
    // leave the default false: a fixed unit's reserved slot coincides with the
    // cycle its single-entry buffer becomes valid (so current_has_result()
    // already means "due"), and the gather buffer is a pure variable source.
    virtual bool current_writeback_due() const { return false; }

    // REGISTERED unit->arbiter edge. True when this source's committed result
    // is destined for the accumulator file (VDOT8 / MOV_G2A) rather than the
    // GPRF, so the arbiter drains it on the separate accumulator writeback port
    // (clear_accum_pending) instead of the single-winner GPRF arbitration. The
    // AccumUnit (the sole fixed-latency accumulator writer) overrides it by
    // peeking its committed result buffer; every other source leaves the
    // default false (a GPRF / load / divide writeback never targets the accum
    // file).
    virtual bool current_result_writes_accum() const { return false; }
};

// Test-only ExecutionUnit subclass: a queue of pre-built WritebackEntry values
// that tests inject directly via enqueue() and the WritebackArbiter pops via
// consume_result(). Not used in production — production wb-arbiter sources
// are the fixed-latency units (ALU/MULTIPLY/ACCUM/DIVIDE/TLOOKUP), the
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
