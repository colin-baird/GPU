#pragma once

#include "gpu_sim/types.h"
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace gpu_sim {

// ---------------------------------------------------------------------------
// TENSOR boundary-capture trace.
//
// A deterministic, line-oriented text dump of the tensor orchestrator's
// cross-stage boundary events, written for consumption by RTL replay and
// lockstep harnesses. The normative schema is
// `resources/trace_and_perf_counters.md` -- this header implements it and must
// not diverge from it.
//
// PURE SIMULATOR INSTRUMENTATION. The writer holds no Reg/Wire, sits on no
// modelled edge, and no timing decision reads it. Its only coupling to the
// timing model is a staging lifecycle that makes it STALL-IDEMPOTENT: the
// producing stage stages records during evaluate() and calls commit_cycle()
// only on a cycle that actually committed, so a writeback-stall-frozen cycle
// (whose evaluate() re-runs identically next cycle) contributes exactly one
// STALL record and no duplicated logical-time records.
// ---------------------------------------------------------------------------

// Machine geometry echoed into the header's CONFIG line, so a replay harness
// can size its DUT from the trace file alone.
struct TensorBoundaryTraceConfig {
    uint32_t array_dim = 0;
    uint32_t mac_pipeline_depth = 0;
    uint32_t rmw_pipeline_depth = 0;
    uint32_t tensor_fifo_depth = 0;
    uint32_t shared_mem_banks = 0;
    uint32_t num_warps = 0;
};

// SMEM ownership-handshake record kinds (spec sec 5.7). GRANT_REQUEST /
// ACQUIRE / RELEASE bracket ownership; READ is one cycle of read-port
// activity inside a held grant.
enum class TensorSmemEventKind : uint8_t {
    GRANT_REQUEST,
    ACQUIRE,
    RELEASE,
    READ
};

class TensorBoundaryTraceWriter {
public:
    TensorBoundaryTraceWriter(const std::string& path,
                              const TensorBoundaryTraceConfig& config);
    ~TensorBoundaryTraceWriter();

    TensorBoundaryTraceWriter(const TensorBoundaryTraceWriter&) = delete;
    TensorBoundaryTraceWriter& operator=(const TensorBoundaryTraceWriter&) = delete;

    // Emits the two header lines on the first call and nothing thereafter.
    // `real_cycle` / `logical_cycle` pin the logical-to-real correspondence at
    // instrumentation start (the ANCHOR line); every subsequent logical-time
    // record offsets from it by the intervening STALL records.
    void begin(uint64_t real_cycle, uint64_t logical_cycle);

    // Per-cycle staging lifecycle. begin_cycle() discards whatever a frozen
    // cycle staged; commit_cycle() flushes the staged records in the schema's
    // fixed stream order.
    void begin_cycle();
    void commit_cycle();

    void stage_op_accept(uint64_t cycle, InstructionType type, uint32_t warp,
                         uint32_t effective_row, bool tmma_hi, uint32_t a_base,
                         uint32_t b_base);
    void stage_smem_event(uint64_t cycle, TensorSmemEventKind kind,
                          bool fill_read, bool tmemld_burst, uint32_t base);
    void stage_tmem_write(uint64_t cycle, uint32_t row, bool half, bool last);
    void stage_tmem_ovw(uint64_t cycle, uint32_t row);
    void stage_completion(uint64_t cycle, uint32_t warp, InstructionType type);

    // One frozen real cycle (the global writeback stall). Written straight
    // through: a frozen cycle emits no logical-time record, so there is
    // nothing for it to be ordered against.
    void record_stall(uint64_t real_cycle);

private:
    struct OpAcceptRecord {
        uint64_t cycle = 0;
        InstructionType type = InstructionType::INVALID;
        uint32_t warp = 0;
        uint32_t effective_row = 0;
        bool tmma_hi = false;
        uint32_t a_base = 0;
        uint32_t b_base = 0;
    };
    struct SmemEventRecord {
        uint64_t cycle = 0;
        TensorSmemEventKind kind = TensorSmemEventKind::GRANT_REQUEST;
        bool fill_read = false;
        bool tmemld_burst = false;
        uint32_t base = 0;
    };
    struct TmemWriteRecord {
        uint64_t cycle = 0;
        uint32_t row = 0;
        bool half = false;
        bool last = false;
    };
    struct TmemOvwRecord {
        uint64_t cycle = 0;
        uint32_t row = 0;
    };
    struct CompletionRecord {
        uint64_t cycle = 0;
        uint32_t warp = 0;
        InstructionType type = InstructionType::INVALID;
    };

    // A file sink, not a clocked-hardware stage: every field below is I/O
    // bookkeeping or a per-cycle staging buffer, never pipeline state.
    std::ofstream out_;
    std::string path_;                     // sim-instrumentation
    TensorBoundaryTraceConfig config_;     // config
    bool header_written_ = false;          // sim-instrumentation

    // Per-cycle staging buckets, one per record stream. Cleared (capacity
    // retained) by begin_cycle() and flushed in declaration order by
    // commit_cycle(), which is what fixes the intra-cycle stream order.
    std::vector<OpAcceptRecord> op_accepts_;    // sim-instrumentation
    std::vector<SmemEventRecord> smem_events_;  // sim-instrumentation
    std::vector<TmemWriteRecord> tmem_writes_;  // sim-instrumentation
    std::vector<TmemOvwRecord> tmem_ovws_;      // sim-instrumentation
    std::vector<CompletionRecord> completions_; // sim-instrumentation
};

} // namespace gpu_sim
