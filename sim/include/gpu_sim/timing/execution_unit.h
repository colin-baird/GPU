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

// Scheduler issue-scoreboard constants. The per-unit tables below are indexed by the
// ExecUnit value (types.h) of the eight real units, ALU..COPY.
constexpr uint32_t kExecUnitCount = 8;  // ALU..COPY

// Maximum radix-2 iteration count of one divide lane-group (the per-group early-out clamp),
// not a fixed latency. A warp drains through the lane-groups in sequence, each paying an INIT
// cycle, k_g iterations and a FIXUP cycle; DivideUnit::accept() sums (k_g + 2) over the
// active groups (spec §4.6).
constexpr uint32_t kDivideLatency = 32;
// Divide lane count (rtl/core/dispatch_pkg.sv DIV_LANES mirrors it). Compile-time because
// the divide's reserved-slot offset, and with it the writeback-bitmap length, derive from it.
constexpr uint32_t kNumDivideLanes = 4;
// Number of lane-groups a warp drains through the divide datapath.
inline constexpr uint32_t compute_divide_lane_groups(uint32_t num_divide_lanes) {
    return (WARP_SIZE + num_divide_lanes - 1) / num_divide_lanes;
}
constexpr uint32_t kDivideLaneGroups = compute_divide_lane_groups(kNumDivideLanes);
// Worst-case per-warp divide compute count K: every group active at the full iteration
// clamp, each paying its INIT and FIXUP cycles.
constexpr uint32_t kDivideWorstCompute = kDivideLaneGroups * (kDivideLatency + 2);
// Default multiply pipeline depth (SimConfig::multiply_pipeline_stages).
constexpr uint32_t kMulPipelineStages = 4;
// Default SFU lane count (SimConfig::num_sfu_lanes); each lane holds a private segment-table
// copy, and a warp drains through in ceil(WARP_SIZE / lanes) group cycles.
constexpr uint32_t kNumSfuLanes = 2;
// Default multiply lane count (SimConfig::num_multiply_lanes). Narrower than the warp because
// scalar multiply carries rescale and address math, not the matmul work; a warp drains through
// in ceil(WARP_SIZE / lanes) groups.
constexpr uint32_t kNumMultiplyLanes = 4;

inline constexpr uint32_t exec_unit_index(ExecUnit u) {
    return static_cast<uint32_t>(u);
}

// Lane-groups a warp drains through the multiply front end. Group i enters the pipeline i
// cycles after accept, so the last result lands (groups - 1) cycles after a full-width unit's
// (the writeback-offset tail), and the front end frees after `groups` cycles (the scheduler's
// issue spacing).
inline constexpr uint32_t compute_multiply_drain_groups(uint32_t num_multiply_lanes) {
    return (WARP_SIZE + num_multiply_lanes - 1) / num_multiply_lanes;
}

// Lane-groups a warp drains through the SFU front end.
inline constexpr uint32_t compute_sfu_drain_groups(uint32_t num_sfu_lanes) {
    return (WARP_SIZE + num_sfu_lanes - 1) / num_sfu_lanes;
}

// Per-warp SFU occupancy (spec §2.3.4, §4.6): the drain-group window, which absorbs the
// descriptor-select face cycle, plus SFU_PIPE_DEPTH. SfuUnit loads it into its busy countdown
// and the scheduler arms it as the SFU issue spacing. At the default 2 lanes: 16 + 8 = 24.
inline constexpr uint32_t compute_sfu_occupancy(uint32_t num_sfu_lanes) {
    return compute_sfu_drain_groups(num_sfu_lanes) + sfu::SFU_PIPE_DEPTH;
}

// Compile-time issue spacing per unit: >0 blocks a new issue to the unit for that many cycles.
// Every entry is 0. MULTIPLY and SFU spacing is runtime, armed from the configured lane count;
// DIVIDE latency is data-dependent, so the scheduler gates it on the unit's busy wire plus an
// issue-to-accept travel window; TENSOR and COPY gate on their own command FIFOs.
constexpr std::array<uint32_t, kExecUnitCount> kUnitIterationLatency = [] {
    std::array<uint32_t, kExecUnitCount> t{};
    t[exec_unit_index(ExecUnit::ALU)]      = 0;                // fully pipelined
    t[exec_unit_index(ExecUnit::MULTIPLY)] = 0;                // runtime drain spacing
    t[exec_unit_index(ExecUnit::DIVIDE)]   = 0;                // busy wire + travel window
    t[exec_unit_index(ExecUnit::LDST)]     = 0;                // FIFO accounting
    t[exec_unit_index(ExecUnit::SFU)]      = 0;                // runtime occupancy
    t[exec_unit_index(ExecUnit::SYSTEM)]   = 0;                // no fixed unit
    t[exec_unit_index(ExecUnit::TENSOR)]   = 0;                // own command-FIFO gate
    t[exec_unit_index(ExecUnit::COPY)]     = 0;                // own command-FIFO gate
    return t;
}();

// Registered edges from the issue stage's evaluation cycle (the §4.3 scan) to the unit's
// accept. Every issue-to-writeback offset is these edges plus the unit's own datapath depth.
constexpr uint32_t kIssuePathEdges = 4;   // evaluate -> select -> act -> opcol -> accept

// compute_issue_to_writeback_offset() at the default configuration. The scheduler calls the
// function with the configured depths and lane counts.
constexpr std::array<uint32_t, kExecUnitCount> kIssueToWritebackOffset = [] {
    std::array<uint32_t, kExecUnitCount> t{};
    t[exec_unit_index(ExecUnit::ALU)]      = 8;                      // 3 + 4 + 1, as below
    t[exec_unit_index(ExecUnit::MULTIPLY)] =                         // stages + 4
        kMulPipelineStages + kIssuePathEdges +                       //   + lane-drain tail
        (compute_multiply_drain_groups(kNumMultiplyLanes) - 1);
    t[exec_unit_index(ExecUnit::DIVIDE)]   = kDivideWorstCompute + 7; // worst-case slot
    t[exec_unit_index(ExecUnit::LDST)]     = 0;                      // never reserves
    t[exec_unit_index(ExecUnit::SFU)]      =                         // occupancy + 4
        compute_sfu_occupancy(kNumSfuLanes) + kIssuePathEdges;       //   (= 24 + 4 = 28)
    t[exec_unit_index(ExecUnit::SYSTEM)]   = 0;                      // no writeback
    t[exec_unit_index(ExecUnit::TENSOR)]   = 0;                      // off-arbiter
    t[exec_unit_index(ExecUnit::COPY)]     = 0;                      // off-arbiter
    return t;
}();

inline constexpr uint32_t compute_issue_to_writeback_offset(
    ExecUnit unit, uint32_t multiply_pipeline_stages,
    uint32_t num_multiply_lanes, uint32_t num_sfu_lanes = kNumSfuLanes) {
    uint32_t offset = 0;
    switch (unit) {
        case ExecUnit::ALU:
            // Four stages EX0..EX3 (spec §4.6): 3 internal boundaries, the issue path,
            // and the unit->arbiter edge.
            offset = 3 + kIssuePathEdges + 1;
            break;
        case ExecUnit::MULTIPLY:
            // The last lane-group enters the pipeline (groups - 1) cycles after accept.
            offset = multiply_pipeline_stages + kIssuePathEdges +
                     (compute_multiply_drain_groups(num_multiply_lanes) - 1);
            break;
        case ExecUnit::SFU:
            // The occupancy already ends at the arbiter's face.
            offset = compute_sfu_occupancy(num_sfu_lanes) + kIssuePathEdges;
            break;
        case ExecUnit::DIVIDE:
            // A worst-case slot, so the divide never preempts a fixed unit; an earlier
            // result drains opportunistically. From evaluation at L: the face accepts at
            // L+4, compute occupies K+2 cycles including the face and operand-select
            // cycles, the push stage loads the completion buffer at L+K+6, and the
            // arbiter can consume it from L+K+7. Worst K is kDivideWorstCompute.
            offset = kDivideWorstCompute + 3 + kIssuePathEdges;
            break;
        case ExecUnit::TENSOR:
            // The tensor orchestrator is off-arbiter (spec §4.6.1, §4.7). TMEMRD retires
            // on the GPRF port but runs on the ALU.
            offset = 0;
            break;
        case ExecUnit::COPY:
            // The copy engine (spec §2.7) is off-arbiter and produces no result.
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
    // The bitmap spans the largest reserving offset, which is the divide's worst-case slot.
    // LDST reserves nothing: loads retire through the gather buffer.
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

// Default-configuration bitmap length; WarpScheduler sizes its bitmap from the configured
// depths and lane counts.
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
    // Active mask the result was produced under (spec §2.6, §4.7). Observability only: the
    // functional model applies the lane enables. Defaults to all lanes.
    uint32_t active_mask = 0xFFFFFFFFu;
    // True for a SharedMemoryUnit completion (spec §5.7), which also reports LDST; the arbiter
    // uses it to attribute a reserved-slot preemption to smem_writeback_preempt_cycles.
    bool from_scratchpad = false;
};

// COMBINATIONAL-backward branch redirect. ALUUnit drives it when a branch resolves
// mispredicted; FetchStage and DecodeStage read it the same cycle and flush. The back-to-front
// evaluate sweep runs the ALU first, so there is no current_* twin.
struct RedirectRequest {
    bool valid = false;
    uint32_t warp_id = 0;
    uint32_t target_pc = 0;

    // Same-cycle mask for any consumer of a register that may hold warp w's doomed state:
    // the consumer ANDs its read with !targets(w).
    bool targets(uint32_t w) const { return valid && warp_id == w; }
};

// An execution unit feeding the WritebackArbiter (spec §4.6, §4.7). A separate hierarchy from
// PipelineStage with the same evaluate / commit discipline (resources/timing_discipline.md);
// TimingModel::tick() calls seed_next() on every unit before any evaluate().
class ExecutionUnit {
public:
    virtual ~ExecutionUnit() = default;
    // True while the unit holds any work in flight, skid rank included: a drain predicate,
    // not accept-readiness. The scheduler predicts availability itself; this feeds
    // TimingModel::execution_units_drained().
    virtual bool current_busy() const = 0;
    // Copies carry-forward state current -> next before evaluate(), so a frozen cycle (commit()
    // skipped) re-runs identically. Empty where evaluate() restages every Reg (ALUUnit).
    virtual void seed_next() = 0;
    virtual void evaluate() = 0;
    virtual void commit() = 0;
    virtual void reset() = 0;
    // REGISTERED unit->arbiter edge; both return the selected face. ALU, MULTIPLY and SFU keep
    // a result rank and a skid rank behind it (spec §4.7): the face is the skid rank while the
    // arbiter's registered writeback stall is high, so a preempted result is presented again.
    // For them consume_result() is a pure read and the ranks advance at commit().
    // LoadGatherBufferFile and DivideUnit instead stage a backward clear from consume_result(),
    // exempt from the freeze.
    virtual bool current_has_result() const = 0;
    virtual WritebackEntry consume_result() = 0;
    virtual ExecUnit get_type() const = 0;

    // REGISTERED: this source's result is in its reserved writeback slot and must drain now.
    // Only DivideUnit overrides it; a fixed unit's result reaches its face in its reserved
    // slot, and the gather buffer reserves none.
    virtual bool current_writeback_due() const { return false; }
};

// Test-only writeback source: tests enqueue() pre-built entries and the arbiter pops them via
// consume_result(). Both stage on queue_.next_mut() and commit at once, so the arbiter sees
// the change the same cycle; seed_next() and commit() are empty.
class QueuedWritebackSource : public ExecutionUnit, public RegisteredStage {
public:
    explicit QueuedWritebackSource(ExecUnit type) : type_(type) {
        register_state(&queue_);
    }

    void enqueue(const WritebackEntry& entry) {
        if (entry.valid) {
            queue_.next_mut().push_back(entry);
            queue_.commit();
        }
    }

    void seed_next() override {}
    void evaluate() override {}
    void commit() override {}
    void reset() override { reset_all(); }
    bool current_busy() const override { return false; }
    bool current_has_result() const override { return !queue_.current().empty(); }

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
    // Enrolled only so reset_all() clears it; the mutators commit it themselves.
    Reg<std::deque<WritebackEntry>> queue_;
};

} // namespace gpu_sim
