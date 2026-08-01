// boundary_trace — parser for the TENSOR boundary-capture trace (v1).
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

class TraceParseError : public std::runtime_error {
public:
    explicit TraceParseError(const std::string& what)
        : std::runtime_error(what) {}
};

// Parses `path`, throwing TraceParseError on any schema violation and
// std::runtime_error if the file cannot be opened.
BoundaryTrace parse_boundary_trace(const std::string& path);

const char* op_type_name(TraceOpType type);

} // namespace rtl_replay
