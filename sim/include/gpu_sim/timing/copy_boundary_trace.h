#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace gpu_sim {

// COPY boundary-capture trace: a deterministic line-oriented dump of the copy
// engine's cross-stage boundary events, for RTL replay and lockstep harnesses.
// The schema is `resources/trace_and_perf_counters.md` §4.7; this writer
// implements it. It is a stream of its own (writer, file, CONFIG header,
// record kinds); the engine's memory transport is captured by the MEMORY
// stream under ids >= num_mshrs, and LINE_ISSUE carries that id to join them.
// Pure instrumentation: no timing decision reads it. CopyEngine stages nothing
// on a frozen cycle, which contributes exactly one STALL record.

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
    // The ANCHOR line pins logical to real time at instrumentation start;
    // later records offset from it by the intervening STALL records.
    void begin(uint64_t real_cycle, uint64_t logical_cycle);

    // begin_cycle() names the logical cycle of every record staged until the
    // next commit_cycle() and discards anything left over; commit_cycle()
    // writes the staged records in the schema's stream order.
    void begin_cycle(uint64_t logical_cycle);
    void commit_cycle();

    // Boundary producers, each called where its event becomes a wire-level
    // fact (the schema's per-record table).
    void stage_op_accept(uint32_t warp, uint32_t src_base, uint32_t dest_base,
                         uint32_t row_stride, uint32_t row_bytes, uint32_t rows,
                         uint32_t mode);
    void stage_smem_acquire();
    void stage_smem_release();
    void stage_smem_write(uint64_t row_seq, uint32_t group_idx,
                          bool last_of_descriptor);
    void stage_line_issue(uint64_t row_seq, uint32_t line_addr, uint32_t id);
    void stage_completion(uint32_t warp);

    // One frozen real cycle (the registered writeback stall, spec §4.7),
    // written straight through: a frozen cycle has no other record.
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

    // A file sink: every field is I/O bookkeeping or a per-cycle staging
    // buffer, never pipeline state.
    std::ofstream out_;
    std::string path_;                  // sim-instrumentation
    CopyBoundaryTraceConfig config_;    // config
    bool header_written_ = false;       // sim-instrumentation
    uint64_t cycle_ = 0;                // sim-instrumentation

    // Per-cycle staging buckets, one per record stream, written by
    // commit_cycle() in declaration order. The grant edges are flags: at most
    // one acquire, release or group write occurs per cycle (spec §5.7).
    std::vector<OpAcceptRecord> op_accepts_;   // sim-instrumentation
    bool smem_acquire_ = false;                // sim-instrumentation
    bool smem_release_ = false;                // sim-instrumentation
    std::vector<SmemWriteRecord> smem_writes_; // sim-instrumentation
    std::vector<LineIssueRecord> line_issues_; // sim-instrumentation
    std::vector<uint32_t> completions_;        // sim-instrumentation
};

} // namespace gpu_sim
