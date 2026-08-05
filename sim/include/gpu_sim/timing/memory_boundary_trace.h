#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace gpu_sim {

// ---------------------------------------------------------------------------
// MEMORY boundary-capture trace.
//
// A deterministic, line-oriented text dump of the L1 <-> ExternalMemoryInterface
// cross-stage boundary (timing_discipline.md row 15, plus the copy engine's
// id-range share of the same transport, row 24), written for consumption by RTL
// replay and lockstep harnesses. The normative schema is
// `resources/trace_and_perf_counters.md` sec 4 -- this header implements it and
// must not diverge from it.
//
// It is a SEPARATE stream from the TENSOR capture (its own writer, its own
// destination, its own CONFIG header). The two boundaries share no time base
// mapping: the tensor orchestrator freezes on the global writeback stall and
// therefore keeps a logical clock, whereas the memory ordering unit is never
// frozen, so every record below carries a REAL timing-model cycle and the
// stream has no STALL/logical-time analogue.
//
// PURE SIMULATOR INSTRUMENTATION. The writer holds no Reg/Wire, sits on no
// modelled edge, and no timing decision reads it. Records are staged by the
// boundary's producers during evaluate() and flushed once per tick by
// commit_cycle(), which fixes the intra-cycle stream order independently of
// the sweep position of each producer.
// ---------------------------------------------------------------------------

// Machine geometry echoed into the header's CONFIG line, so a replay harness
// can size its DUT and interpret request ids from the trace file alone.
struct MemoryBoundaryTraceConfig {
    uint32_t num_mshrs = 0;
    uint32_t copy_engine_max_inflight = 0;
    uint32_t write_buffer_depth = 0;
    uint32_t max_outstanding_writes = 0;
    uint32_t cache_line_size_bytes = 0;
    uint32_t external_memory_latency_cycles = 0;
    std::string memory_backend;
};

class MemoryBoundaryTraceWriter {
public:
    MemoryBoundaryTraceWriter(const std::string& path,
                              const MemoryBoundaryTraceConfig& config);
    ~MemoryBoundaryTraceWriter();

    MemoryBoundaryTraceWriter(const MemoryBoundaryTraceWriter&) = delete;
    MemoryBoundaryTraceWriter& operator=(const MemoryBoundaryTraceWriter&) = delete;

    // Emits the three header lines on the first call and nothing thereafter.
    // `cycle` pins the first captured timing-model cycle (the ANCHOR line).
    void begin(uint64_t cycle);

    // Per-cycle staging lifecycle. begin_cycle() names the cycle every record
    // staged until the next commit_cycle() belongs to and discards anything
    // left over; commit_cycle() flushes in the schema's fixed stream order.
    void begin_cycle(uint64_t cycle);
    void commit_cycle();

    // Boundary producers. Each is called at the exact point its event becomes
    // a wire-level fact; see the per-record table in the schema.
    void stage_read_request(uint32_t line_addr, uint32_t id);
    void stage_write_request(uint32_t line_addr);
    // Idempotent within a cycle: the backward stall is a level signal, so a
    // cycle contributes at most one record however many times it is observed.
    void stage_request_stall();
    void stage_read_response(uint32_t line_addr, uint32_t id);
    void stage_write_ack(uint32_t line_addr);

private:
    struct AddrIdRecord {
        uint32_t line_addr = 0;
        uint32_t id = 0;
    };

    // A file sink, not a clocked-hardware stage: every field below is I/O
    // bookkeeping or a per-cycle staging buffer, never pipeline state.
    std::ofstream out_;
    std::string path_;                    // sim-instrumentation
    MemoryBoundaryTraceConfig config_;    // config
    bool header_written_ = false;         // sim-instrumentation
    uint64_t cycle_ = 0;                  // sim-instrumentation

    // Per-cycle staging buckets, one per record stream. Cleared (capacity
    // retained) by begin_cycle() and flushed in declaration order by
    // commit_cycle(), which is what fixes the intra-cycle stream order.
    bool request_stall_ = false;                 // sim-instrumentation
    std::vector<AddrIdRecord> read_requests_;    // sim-instrumentation
    std::vector<uint32_t> write_requests_;       // sim-instrumentation
    std::vector<AddrIdRecord> read_responses_;   // sim-instrumentation
    std::vector<uint32_t> write_acks_;           // sim-instrumentation
};

} // namespace gpu_sim
