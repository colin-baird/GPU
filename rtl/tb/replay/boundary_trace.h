// boundary_trace — parsers for the boundary-capture traces (v1): the TENSOR
// stream (section 4.1-4.5) and the MEMORY stream (section 4.6).
//
// TWO STREAMS, TWO PARSERS, NO SHARED RECORD SPACE. The captures are separate
// files with separate banners, separate CONFIG geometry and separate time bases
// (the tensor stream is timestamped in TensorUnit LOGICAL cycles with a STALL
// stream as its map to real time; the memory stream carries REAL timing-model
// cycles and has no STALL analogue at all, because the memory ordering unit is
// never frozen). They share only the file-format conventions and the strictness
// policy below. Keeping the parsers separate is what the schema asks for: a new
// record kind in one stream must not become a parse path in the other.
//
// The normative schema is `resources/trace_and_perf_counters.md` section 4;
// this parser implements it and must not diverge from it. Parsing is STRICT:
// an unknown record type, a wrong field count, an unparseable field, a missing
// or unexpected header line, or a non-monotonic cycle field is a hard error
// (`TraceParseError`), never a skipped line. A replay harness that silently
// tolerated a malformed capture would report agreement it never checked.
//
// Time bases are kept exactly as the file states them: every stream except
// STALL is timestamped in TensorUnit LOGICAL cycles, and STALL carries REAL
// timing-model cycles. Converting between them is `ReplayTimeBase`'s job
// (replay_support.h), not the parser's.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rtl_replay {

// Machine geometry from the CONFIG header line. Every derived constant a
// replay needs (weight-stream start offsets, RMW alignment, bank-row width)
// comes from here -- the harness hardcodes no geometry.
// The beat-bus input register at the systolic array's own edge
// (tensor_pkg::TENSOR_ARRAY_IN_STAGE): one flop stage on each operand bus, so
// an activation row presented AT THE PORT exits one cycle later than the bare
// hop-plus-MAC arithmetic would say. It is a term of the in-array latency, not
// a correction applied on top of one. A capture may state it explicitly on the
// CONFIG line; when it does not, this is the value the schema pins.
constexpr uint32_t kTensorArrayInStage = 1;

struct TraceConfig {
    uint32_t array_dim = 0;
    uint32_t mac_pipeline_depth = 0;
    uint32_t rmw_pipeline_depth = 0;
    uint32_t tensor_fifo_depth = 0;
    uint32_t shared_mem_banks = 0;
    uint32_t num_warps = 0;
    uint32_t array_in_stage = kTensorArrayInStage;

    // In-array latency L, measured at the array's PORT: the 2*array_dim
    // nearest-neighbor hops, the per-PE MAC pipeline, and the beat-bus input
    // register. Mirrors TensorUnit::array_latency().
    uint64_t array_latency() const {
        return 2 * static_cast<uint64_t>(array_dim) + mac_pipeline_depth +
               array_in_stage;
    }

    // Cycles from a TMMA's weight-stream start S to its completion cycle C:
    // the array_dim weight beats, the in-array latency, and the TMEM
    // read-modify-write pipe. Mirrors TensorUnit::tmma_completion_offset().
    uint64_t tmma_completion_offset() const {
        return static_cast<uint64_t>(array_dim) + array_latency() +
               rmw_pipeline_depth;
    }

    // Bytes one full-width aligned scratchpad bank-row read covers (spec
    // section 5.7: one word per bank).
    uint32_t row_bytes() const { return shared_mem_banks * 4; }
};

enum class TraceOpType { TMMA, TMEMLD, TMEMZ };

enum class SmemEventKind { GRANT_REQUEST, ACQUIRE, RELEASE, READ };

struct OpAcceptRecord {
    uint64_t cycle = 0;
    TraceOpType type = TraceOpType::TMMA;
    uint32_t warp = 0;
    uint32_t effective_row = 0;
    bool tmma_hi = false;
    uint32_t a_base = 0;
    uint32_t b_base = 0;
};

struct SmemEventRecord {
    uint64_t cycle = 0;
    SmemEventKind kind = SmemEventKind::GRANT_REQUEST;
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
    TraceOpType type = TraceOpType::TMMA;
};

// One parsed capture. Each stream is stored separately and in file order,
// which the schema pins as nondecreasing within a stream.
struct BoundaryTrace {
    TraceConfig config;
    uint64_t anchor_real = 0;
    uint64_t anchor_logical = 0;

    std::vector<OpAcceptRecord> op_accepts;
    std::vector<SmemEventRecord> smem_events;
    std::vector<TmemWriteRecord> tmem_writes;
    std::vector<TmemOvwRecord> tmem_ovws;
    std::vector<CompletionRecord> completions;
    std::vector<uint64_t> stalls; // REAL cycles
};

// ---------------------------------------------------------------------------
// The MEMORY stream (schema section 4.6)
// ---------------------------------------------------------------------------

// Machine geometry from the memory capture's CONFIG header line: the two id
// ranges (spec section 5.3.4), the two occupancy bounds the request stream is
// subject to, the line granularity, and the backend's identity and nominal
// latency.
struct MemoryTraceConfig {
    uint32_t num_mshrs = 0;
    uint32_t copy_engine_max_inflight = 0;
    uint32_t write_buffer_depth = 0;
    uint32_t max_outstanding_writes = 0;
    uint32_t cache_line_size_bytes = 0;
    uint32_t external_memory_latency_cycles = 0;
    std::string memory_backend;

    // The architectural ceiling on simultaneously outstanding reads, and
    // therefore the depth every pending-read structure in the RTL transport is
    // sized to (lsu_pkg::MAX_READ_IDS).
    uint32_t max_read_ids() const {
        return num_mshrs + copy_engine_max_inflight;
    }
    // True for an id the L1's MSHR file owns; false for a copy-engine line
    // buffer. Both travel the same wires -- the id is the only distinction.
    bool is_mshr_id(uint32_t id) const { return id < num_mshrs; }
    // Cycles from a request's staging cycle to the cycle its completion becomes
    // visible at the consumer's head, on the fixed backend: one REGISTERED
    // admission hop and one REGISTERED FIFO hop around the latency countdown
    // (schema section 4.6.5). It is a FLOOR -- deferral can only push a pop
    // later.
    uint64_t completion_offset() const {
        return static_cast<uint64_t>(external_memory_latency_cycles) + 1;
    }
};

struct MemRequestRecord {
    uint64_t cycle = 0;
    uint32_t line_addr = 0;
    uint32_t id = 0;  // reads only; 0 on a write
};

struct MemCompletionRecord {
    uint64_t cycle = 0;
    uint32_t line_addr = 0;
    uint32_t id = 0;  // reads only; 0 on a write ack
};

// One parsed memory capture. Each stream is stored separately and in file
// order, which the schema pins as nondecreasing within a stream; all five share
// the one REAL-cycle time base.
struct MemoryBoundaryTrace {
    MemoryTraceConfig config;
    uint64_t anchor_real = 0;

    std::vector<MemRequestRecord> read_requests;
    std::vector<MemRequestRecord> write_requests;
    std::vector<uint64_t> request_stalls;
    std::vector<MemCompletionRecord> read_responses;
    std::vector<MemCompletionRecord> write_acks;
};

class TraceParseError : public std::runtime_error {
public:
    explicit TraceParseError(const std::string& what)
        : std::runtime_error(what) {}
};

// Parses `path`, throwing TraceParseError on any schema violation and
// std::runtime_error if the file cannot be opened.
BoundaryTrace parse_boundary_trace(const std::string& path);

// Parses a MEMORY capture, with the same strictness contract. Beyond the schema
// rules it enforces the two properties a replay depends on structurally: at most
// one read request and at most one write request per cycle (there is exactly one
// registered request slot of each on the boundary), and a `MEM_RD_RESP` id that
// matches an outstanding `MEM_RD_REQ` by the schema's
// first-unmatched-request-with-this-id rule.
MemoryBoundaryTrace parse_memory_boundary_trace(const std::string& path);

const char* op_type_name(TraceOpType type);

} // namespace rtl_replay
