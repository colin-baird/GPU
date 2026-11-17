#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace gpu_sim {

// MEMORY boundary-capture trace: a line-oriented text dump of the
// L1 <-> ExternalMemoryInterface boundary, including the copy engine's
// id-range share of that transport, for RTL replay and lockstep harnesses.
// The schema is resources/trace_and_perf_counters.md §4.6; this writer must
// match it. The stream is separate from the TENSOR capture: the memory side is
// never frozen, so every record carries a real timing-model cycle.
//
// Pure instrumentation: no Reg/Wire, no modelled edge, no timing decision
// reads it. Producers stage records during evaluate(); commit_cycle() flushes
// them once per tick in the schema's fixed stream order.

// Machine geometry echoed into the header's CONFIG line, so a replay harness
// can size its DUT and interpret request ids from the trace file alone.
struct MemoryBoundaryTraceConfig {
    uint32_t num_mshrs = 0;
    uint32_t copy_engine_max_inflight = 0;
    uint32_t write_buffer_depth = 0;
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

    // Boundary producers, each called on the cycle its event is a wire-level
    // fact (schema §4.6.4).
    void stage_read_request(uint32_t line_addr, uint32_t id);
    void stage_write_request(uint32_t line_addr);
    // Idempotent within a cycle: the stall is a level, so at most one record.
    void stage_request_stall();
    void stage_read_response(uint32_t line_addr, uint32_t id);
    void stage_write_ack(uint32_t line_addr);

private:
    struct AddrIdRecord {
        uint32_t line_addr = 0;
        uint32_t id = 0;
    };

    std::ofstream out_;
    std::string path_;                    // sim-instrumentation
    MemoryBoundaryTraceConfig config_;    // config
    bool header_written_ = false;         // sim-instrumentation
    uint64_t cycle_ = 0;                  // sim-instrumentation

    // Per-cycle staging, one bucket per record stream, cleared by
    // begin_cycle() and flushed by commit_cycle().
    bool request_stall_ = false;                 // sim-instrumentation
    std::vector<AddrIdRecord> read_requests_;    // sim-instrumentation
    std::vector<uint32_t> write_requests_;       // sim-instrumentation
    std::vector<AddrIdRecord> read_responses_;   // sim-instrumentation
    std::vector<uint32_t> write_acks_;           // sim-instrumentation
};

} // namespace gpu_sim
