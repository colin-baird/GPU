#pragma once

#include "gpu_sim/types.h"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace gpu_sim {

// ISSUE/WRITEBACK boundary-capture trace: a deterministic line-oriented dump
// of the issue->operand-collect edge and the writeback arbiter's port
// decisions, for RTL replay and lockstep harnesses of the GPRF / operand-
// collect / writeback spine. The schema is `resources/trace_and_perf_counters.md`
// §4.8; this writer implements it. It is a stream of its own with two
// producers: OperandCollector (ISSUE) and WritebackArbiter (WB, WB_STALL).
// The arbiter's commit is not gated by the writeback stall (spec §4.7), so
// every record is stamped in real cycles and WB_STALL marks the cycles the
// front end is frozen. Pure instrumentation: no timing decision reads it.
// OperandCollector stages ISSUE in its stall-gated commit(); the arbiter opens
// the cycle in evaluate() and writes it in its ungated commit().

// Machine geometry echoed into the header's CONFIG line, so a replay harness
// can size its DUT and derive the scheduler's writeback-bitmap arithmetic
// from the trace file alone.
struct IssueBoundaryTraceConfig {
    uint32_t num_warps = 0;
    uint32_t warp_size = 0;
    uint32_t multiply_pipeline_stages = 0;
    uint32_t num_multiply_lanes = 0;
    uint32_t num_sfu_lanes = 0;
    uint32_t writeback_bitmap_len = 0;
};

class IssueBoundaryTraceWriter {
public:
    IssueBoundaryTraceWriter(const std::string& path,
                             const IssueBoundaryTraceConfig& config);
    ~IssueBoundaryTraceWriter();

    IssueBoundaryTraceWriter(const IssueBoundaryTraceWriter&) = delete;
    IssueBoundaryTraceWriter& operator=(const IssueBoundaryTraceWriter&) =
        delete;

    // Emits the header lines on the first call and nothing thereafter; the
    // ANCHOR line records the real cycle instrumentation began.
    void begin(uint64_t real_cycle);

    // Called by the WritebackArbiter once per tick. begin_cycle() names the
    // real cycle of every record staged until the next commit_cycle(), which
    // writes them in the schema's stream order (ISSUE, WB, WB_STALL).
    void begin_cycle(uint64_t real_cycle);
    void commit_cycle();

    // Boundary producers, each called where its event becomes a committed
    // wire-level fact (the schema's per-record table).
    //
    // ISSUE: the op the operand collector latched this cycle (spec §4.3,
    // §4.4), with its two resolved GPRF read addresses and active mask.
    void stage_issue(uint32_t warp, uint32_t pc, ExecUnit unit, bool has_rd,
                     uint32_t rd, uint32_t rs1, uint32_t rs2, uint32_t mask);

    // WB: the arbiter's port winner this cycle (spec §4.7) and the tier that
    // won; which LDST source won is carried by src_idx.
    enum class WbTier : uint8_t { LDST, FIXED, DIV_DUE, DIV_OPP };
    void stage_wb(uint32_t src_idx, ExecUnit unit, WbTier tier, uint32_t warp,
                  uint32_t rd, uint32_t mask);

    // WB_STALL: this cycle is frozen by the registered writeback stall
    // (spec §4.7); the scheduler, opcoll and unit registers hold.
    void stage_wb_stall();

private:
    struct IssueRecord {
        uint32_t warp = 0;
        uint32_t pc = 0;
        ExecUnit unit = ExecUnit::NONE;
        bool has_rd = false;
        uint32_t rd = 0;
        uint32_t rs1 = 0;
        uint32_t rs2 = 0;
        uint32_t mask = 0;
    };
    struct WbRecord {
        uint32_t src_idx = 0;
        ExecUnit unit = ExecUnit::NONE;
        WbTier tier = WbTier::LDST;
        uint32_t warp = 0;
        uint32_t rd = 0;
        uint32_t mask = 0;
    };

    // A file sink: every field is I/O bookkeeping or a per-cycle staging
    // buffer, never pipeline state.
    std::ofstream out_;
    std::string path_;                  // sim-instrumentation
    IssueBoundaryTraceConfig config_;   // config
    bool header_written_ = false;       // sim-instrumentation
    uint64_t cycle_ = 0;                // sim-instrumentation

    // Per-cycle staging buckets, one per record stream, written by
    // commit_cycle() in declaration order; each holds at most one record.
    std::vector<IssueRecord> issues_;   // sim-instrumentation
    std::vector<WbRecord> wbs_;         // sim-instrumentation
    bool wb_stall_ = false;             // sim-instrumentation
};

} // namespace gpu_sim
