#pragma once

#include "gpu_sim/types.h"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace gpu_sim {

// ---------------------------------------------------------------------------
// ISSUE/WRITEBACK boundary-capture trace.
//
// A deterministic, line-oriented text dump of the issue->operand-collect edge
// and the writeback arbiter's port decisions, written for consumption by RTL
// replay and lockstep harnesses of the GPRF / operand-collect / writeback
// spine. The normative schema is `resources/trace_and_perf_counters.md`
// sec 4.8 -- this header implements it and must not diverge from it.
//
// It is a FOURTH stream, independent of the TENSOR, MEMORY, and COPY captures:
// its own writer, its own destination, its own CONFIG header, its own record
// kinds. Two producers share it -- OperandCollector (ISSUE records) and
// WritebackArbiter (WB / WB_STALL records) -- which forces the one shape
// difference from the three earlier streams: the arbiter's commit is UNGATED
// by the writeback stall (spec sec 4.7 -- the port itself keeps working on a
// stalled cycle; the LDST winner drains), so this stream's time base is REAL
// cycles for every record, and `WB_STALL` marks the front-end-frozen cycles
// explicitly instead of eliding them from a logical clock. A replay harness
// derives the front-end's logical time by discounting WB_STALL cycles; the
// arbiter's own records need no such join.
//
// PURE SIMULATOR INSTRUMENTATION. The writer holds no Reg/Wire, sits on no
// modelled edge, and no timing decision reads it. Freeze-idempotence comes
// from the producers' call sites, not a staging discard: the OperandCollector
// stages its ISSUE record inside its stall-GATED commit() (a frozen cycle
// stages nothing), and the WritebackArbiter stages during its once-per-tick
// evaluate() and flushes in its ungated commit().
// ---------------------------------------------------------------------------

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

    // Emits the header lines on the first call and nothing thereafter.
    // `real_cycle` pins where in the run instrumentation began (the ANCHOR
    // line). This stream has no logical clock -- see the header comment.
    void begin(uint64_t real_cycle);

    // Per-cycle staging lifecycle, owned by the WritebackArbiter (evaluate
    // sweep position #1 opens the window; its ungated commit flushes).
    // begin_cycle() names the real cycle every record staged until the next
    // commit_cycle() belongs to (and re-arms the buckets — with one flush per
    // tick nothing is ever left over to discard);
    // commit_cycle() flushes the staged records in the schema's fixed stream
    // order (ISSUE, WB, WB_STALL).
    void begin_cycle(uint64_t real_cycle);
    void commit_cycle();

    // Boundary producers. Each is called at the exact point its event becomes
    // a committed wire-level fact; see the per-record table in the schema.
    //
    // ISSUE: the scheduler-face op the operand collector latched this cycle
    // (spec sec 4.3/4.4) -- warp, pc, target unit, destination (has_rd/rd),
    // the two resolved GPRF read addresses, and the active mask. Staged from
    // OperandCollector::commit() past the stall gate, so a frozen cycle
    // contributes nothing and the record lands on the cycle the accept
    // committed.
    void stage_issue(uint32_t warp, uint32_t pc, ExecUnit unit, bool has_rd,
                     uint32_t rd, uint32_t rs1, uint32_t rs2, uint32_t mask);

    // WB: the arbiter's port winner this cycle (spec sec 4.7) -- the source's
    // registration index and unit type, the register-file target, the active
    // mask, and the priority tier that won (LDST loser-holds tier 1/2 detail
    // is carried by src_idx; FIXED / DIV_DUE / DIV_OPP name the reserved and
    // opportunistic tiers).
    enum class WbTier : uint8_t { LDST, FIXED, DIV_DUE, DIV_OPP };
    void stage_wb(uint32_t src_idx, ExecUnit unit, WbTier tier, uint32_t warp,
                  uint32_t rd, uint32_t mask);

    // WB_STALL: the global writeback stall asserted this cycle (an LDST-typed
    // source took the port while a due reserved-slot writeback holds, spec
    // sec 4.7). Doubles as this stream's frozen-front-end marker: these are
    // exactly the cycles the scheduler/opcoll/unit registers hold.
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

    // A file sink, not a clocked-hardware stage: every field below is I/O
    // bookkeeping or a per-cycle staging buffer, never pipeline state.
    std::ofstream out_;
    std::string path_;                  // sim-instrumentation
    IssueBoundaryTraceConfig config_;   // config
    bool header_written_ = false;       // sim-instrumentation
    uint64_t cycle_ = 0;                // sim-instrumentation

    // Per-cycle staging buckets, one per record stream. Cleared (capacity
    // retained) by begin_cycle() and flushed in declaration order by
    // commit_cycle(), which is what fixes the intra-cycle stream order. The
    // scheduler issues at most one op per cycle and the port has one winner,
    // so each bucket holds at most one record per cycle -- asserted at the
    // staging site rather than left to a strict parser.
    std::vector<IssueRecord> issues_;   // sim-instrumentation
    std::vector<WbRecord> wbs_;         // sim-instrumentation
    bool wb_stall_ = false;             // sim-instrumentation
};

} // namespace gpu_sim
