#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace gpu_sim {

// ---------------------------------------------------------------------------
// COPY boundary-capture trace.
//
// A deterministic, line-oriented text dump of the asynchronous global->SMEM
// copy engine's cross-stage boundary events, written for consumption by RTL
// replay and lockstep harnesses. The normative schema is
// `resources/trace_and_perf_counters.md` sec 4.7 -- this header implements it
// and must not diverge from it.
//
// It is a THIRD stream, independent of the TENSOR and MEMORY captures: its own
// writer, its own destination, its own CONFIG header, its own record kinds.
// The engine's share of the external-memory transport (row 24) is already
// captured by the MEMORY stream under ids >= num_mshrs and is deliberately not
// duplicated here; the `LINE_ISSUE` record carries the same id so the two
// streams join without either one growing a record kind.
//
// PURE SIMULATOR INSTRUMENTATION. The writer holds no Reg/Wire, sits on no
// modelled edge, and no timing decision reads it. Its only coupling to the
// timing model is a staging lifecycle that makes it FREEZE-IDEMPOTENT: COPY
// applies the global writeback stall at the TOP of evaluate(), so a frozen
// cycle stages nothing at all and contributes exactly one STALL record.
// ---------------------------------------------------------------------------

// Machine geometry echoed into the header's CONFIG line, so a replay harness
// can size its DUT and interpret request ids from the trace file alone.
struct CopyBoundaryTraceConfig {
    uint32_t copy_fifo_depth = 0;
    uint32_t copy_engine_max_inflight = 0;
    uint32_t num_mshrs = 0;
    uint32_t cache_line_size_bytes = 0;
    uint32_t shared_mem_banks = 0;
    bool shared_mem_dual_port = true;
    uint32_t num_warps = 0;
};

class CopyBoundaryTraceWriter {
public:
    CopyBoundaryTraceWriter(const std::string& path,
                            const CopyBoundaryTraceConfig& config);
    ~CopyBoundaryTraceWriter();

    CopyBoundaryTraceWriter(const CopyBoundaryTraceWriter&) = delete;
    CopyBoundaryTraceWriter& operator=(const CopyBoundaryTraceWriter&) = delete;

    // Emits the three header lines on the first call and nothing thereafter.
    // `real_cycle` / `logical_cycle` pin the logical-to-real correspondence at
    // instrumentation start (the ANCHOR line); every subsequent record offsets
    // from it by the intervening STALL records.
    void begin(uint64_t real_cycle, uint64_t logical_cycle);

    // Per-cycle staging lifecycle. begin_cycle() names the logical cycle every
    // record staged until the next commit_cycle() belongs to and discards
    // anything left over; commit_cycle() flushes the staged records in the
    // schema's fixed stream order.
    void begin_cycle(uint64_t logical_cycle);
    void commit_cycle();

    // Boundary producers. Each is called at the exact point its event becomes
    // a wire-level fact; see the per-record table in the schema.
    void stage_op_accept(uint32_t warp, uint32_t src_base, uint32_t dest_base,
                         uint32_t row_stride, uint32_t row_bytes, uint32_t rows,
                         uint32_t mode);
    void stage_smem_acquire();
    void stage_smem_release();
    void stage_smem_write(uint64_t row_seq, uint32_t group_idx,
                          bool last_of_descriptor);
    void stage_line_issue(uint64_t row_seq, uint32_t line_addr, uint32_t id);
    void stage_completion(uint32_t warp);

    // One frozen real cycle (the global writeback stall, row 16). Written
    // straight through: a frozen cycle emits no logical-time record, so there
    // is nothing for it to be ordered against.
    void record_stall(uint64_t real_cycle);

private:
    struct OpAcceptRecord {
        uint32_t warp = 0;
        uint32_t src_base = 0;
        uint32_t dest_base = 0;
        uint32_t row_stride = 0;
        uint32_t row_bytes = 0;
        uint32_t rows = 0;
        uint32_t mode = 0;
    };
    struct SmemWriteRecord {
        uint64_t row_seq = 0;
        uint32_t group_idx = 0;
        bool last_of_descriptor = false;
    };
    struct LineIssueRecord {
        uint64_t row_seq = 0;
        uint32_t line_addr = 0;
        uint32_t id = 0;
    };

    // A file sink, not a clocked-hardware stage: every field below is I/O
    // bookkeeping or a per-cycle staging buffer, never pipeline state.
    std::ofstream out_;
    std::string path_;                  // sim-instrumentation
    CopyBoundaryTraceConfig config_;    // config
    bool header_written_ = false;       // sim-instrumentation
    uint64_t cycle_ = 0;                // sim-instrumentation

    // Per-cycle staging buckets, one per record stream. Cleared (capacity
    // retained) by begin_cycle() and flushed in declaration order by
    // commit_cycle(), which is what fixes the intra-cycle stream order. The
    // grant edges are flags rather than lists: acquire, release, and a group
    // write are mutually exclusive within a cycle, and at most one of each can
    // occur (spec sec 5.7).
    std::vector<OpAcceptRecord> op_accepts_;   // sim-instrumentation
    bool smem_acquire_ = false;                // sim-instrumentation
    bool smem_release_ = false;                // sim-instrumentation
    std::vector<SmemWriteRecord> smem_writes_; // sim-instrumentation
    std::vector<LineIssueRecord> line_issues_; // sim-instrumentation
    std::vector<uint32_t> completions_;        // sim-instrumentation
};

} // namespace gpu_sim
