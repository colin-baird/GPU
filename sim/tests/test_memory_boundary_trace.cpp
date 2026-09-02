// Golden-dump and schema-invariant tests for the MEMORY boundary-capture
// trace (--memory-boundary-trace).
//
// Contract under test: resources/trace_and_perf_counters.md sec 4 -- the
// normative schema for the L1 <-> ExternalMemoryInterface capture that RTL
// replay and lockstep harnesses consume (timing_discipline.md row 15, plus
// the copy engine's id-range share of the same transport, row 24). Every
// assertion below is derived from that document and the spec sections it
// cites, never from the shape of the C++ implementation.
//
// ---------------------------------------------------------------------------
// Two fixtures, because the boundary has two halves that no single stimulus
// exercises:
//
//   * a whole-machine run with a raw-encoded instruction stream, which pins
//     the request/response pairing and the backend's latency as it appears
//     end to end (and is the one a replay harness will actually consume);
//   * a directed cache + memory-interface fixture with a backend whose
//     backward stall wire the test drives, because the fixed-latency backend
//     has an unbounded in-flight queue and therefore never asserts it -- the
//     stall record would otherwise be untestable without DRAMSim3.
//
// The capture is pure instrumentation: no functional-model oracle produces
// any part of it, so none of these assertions can be carried by the
// oracle-prepopulated register/memory results.
// ---------------------------------------------------------------------------

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/memory_boundary_trace.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/timing_trace.h"
#include "rv32_encode.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace gpu_sim;

namespace {

// ---- Fixture geometry -----------------------------------------------------
// Named here so the assertions derive their expectations from the same
// constants the machine is configured with, rather than from magic numbers.

constexpr uint32_t kLineSize = 128;
constexpr uint32_t kFullMask = 0xFFFFFFFFu;
constexpr uint32_t kNumMshrs = 4;
constexpr uint32_t kWriteBufferDepth = 4;
constexpr uint32_t kCopyEngineMaxInflight = 8;
constexpr uint32_t kMemLatency = 17;
constexpr uint32_t kCacheSize = 32768;

// A request staged in cycle N is committed at the end of N and admitted to
// the backend's in-flight queue at the top of N+1 (one cycle of REGISTERED
// admission, timing_discipline.md row 15); it completes onto the cross-stage
// FIFO `kMemLatency` cycles later and the consumer, reading committed state,
// pops it the following cycle. The two REGISTERED hops cancel to exactly one
// extra cycle over the raw latency.
constexpr uint64_t kReqToPopSpacing = kMemLatency + 1;
// A write completes at its burst's final beat, not at the read latency (spec
// §5.6.1's posted write): LINE_BEATS = 4 cycles after the backend admits it,
// plus the same registered admission and consumer pop as a read.
constexpr uint64_t kWriteCompleteCycles = 4;
constexpr uint64_t kWriteReqToAckSpacing = kWriteCompleteCycles + 1;

// Load base address. Bank-row irrelevant here; what matters is that the three
// loads below land on three distinct, non-adjacent cache lines so their line
// addresses are unambiguous in the record stream.
constexpr uint32_t kLoadBase = 0x100;

SimConfig make_fixture_config() {
    SimConfig config;
    // Every parameter the CONFIG header echoes, plus the ones that move
    // memory timing, pinned explicitly so the golden cannot drift with a
    // changed default.
    config.num_warps = 1;
    config.l1_cache_size_bytes = kCacheSize;
    config.cache_line_size_bytes = kLineSize;
    config.num_mshrs = kNumMshrs;
    config.write_buffer_depth = kWriteBufferDepth;
    config.copy_engine_max_inflight = kCopyEngineMaxInflight;
    config.external_memory_latency_cycles = kMemLatency;
    config.memory_backend = "fixed";
    config.line_port_beat_lanes = 8;
    config.instruction_buffer_depth = 3;
    config.start_pc = 0;
    config.kernel_args[0] = kLoadBase;
    return config;
}

// The fixture program, one warp. Three loads on distinct lines produce three
// primary MSHR misses (one external read each); the store to the first line
// hits the freshly filled tag and write-throughs, producing the write-request
// and write-ack halves of the boundary.
//
// x1 holds the load base (kernel arg 0).
std::vector<uint32_t> fixture_program() {
    std::vector<uint32_t> prog;
    prog.push_back(LW(5, 1, 0));                                   // line B+0
    prog.push_back(LW(6, 1, static_cast<int32_t>(4 * kLineSize))); // line B+4
    prog.push_back(LW(7, 1, static_cast<int32_t>(8 * kLineSize))); // line B+8
    prog.push_back(SW(5, 1, 0));                                   // hit, WT
    prog.push_back(ECALL());
    // Absorbs the speculative fetch overrun past the deactivating warp
    // (fetch runs ahead of issue by instruction_buffer_depth slots).
    for (int i = 0; i < 6; ++i) prog.push_back(ADDI(5, 5, 1));
    return prog;
}

std::string slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Runs the fixture to completion with the memory capture pointed at `path`
// and returns the file's contents. `cycles_out` receives the run's cycle
// count so an observation-only check can compare captured and uncaptured
// runs.
std::string run_fixture(const std::string& path, uint64_t* cycles_out = nullptr) {
    if (!path.empty()) std::remove(path.c_str());

    SimConfig config = make_fixture_config();
    FunctionalModel model(config);
    const std::vector<uint32_t> prog = fixture_program();
    for (size_t i = 0; i < prog.size(); ++i) {
        model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
    }
    model.memory().write32(kLoadBase, 0xDEADBEEFu);
    model.init_kernel(config);

    Stats stats;
    TimingTraceOptions trace_options;
    trace_options.memory_boundary_path = path;

    bool completed = false;
    {
        TimingModel timing(config, model, stats, trace_options);
        for (uint64_t c = 0; c < 5000; ++c) {
            if (!timing.tick()) {
                completed = true;
                break;
            }
        }
        if (cycles_out != nullptr) *cycles_out = timing.cycle_count();
    }
    REQUIRE(completed);
    return path.empty() ? std::string() : slurp(path);
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::string line;
    std::istringstream in(text);
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

std::vector<std::string> split_fields(const std::string& line) {
    std::vector<std::string> fields;
    std::istringstream in(line);
    std::string tok;
    while (in >> tok) fields.push_back(tok);
    return fields;
}

// ---- Parsed record model --------------------------------------------------

struct Record {
    std::string kind;
    uint64_t cycle = 0;
    uint32_t line_addr = 0;
    uint32_t id = 0;   // MEM_RD_REQ / MEM_RD_RESP only; 0 elsewhere
    size_t line_no = 0;
};

struct ParsedTrace {
    std::string config_line;
    uint64_t anchor_real = 0;
    std::vector<Record> records;  // file order
};

uint64_t to_u64(const std::string& s) {
    return static_cast<uint64_t>(std::stoull(s));
}

uint32_t to_u32(const std::string& s) {
    return static_cast<uint32_t>(std::stoul(s));
}

// Parses the dump against the schema's grammar, failing on anything the
// schema does not define: an unknown record type or a wrong field count.
ParsedTrace parse_trace(const std::string& text) {
    ParsedTrace out;
    const std::vector<std::string> lines = split_lines(text);
    REQUIRE(lines.size() >= 3);

    REQUIRE(lines[0] == "# memory-boundary-trace v1");
    REQUIRE(lines[1].rfind("CONFIG ", 0) == 0);
    out.config_line = lines[1];

    const std::vector<std::string> anchor = split_fields(lines[2]);
    REQUIRE(anchor.size() == 2);
    REQUIRE(anchor[0] == "ANCHOR");
    REQUIRE(anchor[1].rfind("real=", 0) == 0);
    out.anchor_real = to_u64(anchor[1].substr(5));

    for (size_t i = 3; i < lines.size(); ++i) {
        const std::vector<std::string> f = split_fields(lines[i]);
        INFO("line " << (i + 1) << ": " << lines[i]);
        REQUIRE(f.size() >= 2);

        Record rec;
        rec.kind = f[0];
        rec.line_no = i + 1;
        rec.cycle = to_u64(f[1]);

        if (rec.kind == "MEM_REQ_STALL") {
            REQUIRE(f.size() == 2);
        } else if (rec.kind == "MEM_RD_REQ" || rec.kind == "MEM_RD_RESP") {
            REQUIRE(f.size() == 4);
            rec.line_addr = to_u32(f[2]);
            rec.id = to_u32(f[3]);
        } else if (rec.kind == "MEM_WR_REQ" || rec.kind == "MEM_WR_ACK") {
            REQUIRE(f.size() == 3);
            rec.line_addr = to_u32(f[2]);
        } else {
            FAIL("record type outside the schema: " << rec.kind);
        }
        out.records.push_back(rec);
    }
    return out;
}

std::vector<Record> records_of(const ParsedTrace& t, const std::string& kind) {
    std::vector<Record> out;
    for (const Record& rec : t.records) {
        if (rec.kind == kind) out.push_back(rec);
    }
    return out;
}

std::string temp_path(const char* stem) {
    return std::string("mem_boundary_") + stem + ".trace";
}

// ---- Directed cache + memory-interface fixture ----------------------------

// A fixed-latency backend whose backward stall wire the test drives. The
// production FixedLatencyMemory never asserts it (unbounded in-flight queue),
// so without this the MEM_REQ_STALL record has no stimulus outside DRAMSim3.
// Only the stall accessor is overridden; every capture hook stays the
// production one.
class StallingMemory : public FixedLatencyMemory {
public:
    using FixedLatencyMemory::FixedLatencyMemory;
    bool next_request_stall() const override { return stall_; }
    void set_stall(bool stall) { stall_ = stall; }

private:
    bool stall_ = false;
};

MemoryBoundaryTraceConfig make_writer_config() {
    MemoryBoundaryTraceConfig cfg;
    cfg.num_mshrs = kNumMshrs;
    cfg.copy_engine_max_inflight = kCopyEngineMaxInflight;
    cfg.write_buffer_depth = kWriteBufferDepth;
    cfg.cache_line_size_bytes = kLineSize;
    cfg.external_memory_latency_cycles = kMemLatency;
    cfg.memory_backend = "fixed";
    return cfg;
}

// Cache + memory interface + writer, ticked in TimingModel's memory-ordering
// order (cache.evaluate -> mem_if.evaluate -> cache.drain_write_buffer ->
// commits), with the capture's per-cycle staging window opened and closed
// around each tick exactly as TimingModel::tick() does.
struct DirectedFixture {
    Stats stats;
    StallingMemory mem_if{kMemLatency, stats};
    LoadGatherBufferFile gather_file{4, stats};
    RegFifo<MemoryResponse> mem_responses;
    RegFifo<MemoryResponse> mem_write_acks;
    L1Cache cache{kCacheSize, kLineSize, kNumMshrs, kWriteBufferDepth,
                  mem_if, gather_file, stats};
    MemoryBoundaryTraceWriter writer;
    uint64_t cycle = 0;

    explicit DirectedFixture(const std::string& path)
        : writer(path, make_writer_config()) {
        mem_if.set_response_queues(&mem_responses, &mem_write_acks);
        mem_if.set_boundary_trace(&writer);
        writer.begin(1);
    }

    // `inject` runs at the point in the cycle where the coalescing-driven cmd
    // would be processed: after the response drain, before the backend
    // advances.
    template <typename F>
    void tick(F&& inject) {
        ++cycle;
        writer.begin_cycle(cycle);
        cache.evaluate();
        inject();
        mem_if.evaluate();
        cache.drain_write_buffer();
        cache.commit();
        mem_if.commit();
        gather_file.commit();
        mem_responses.commit();
        mem_write_acks.commit();
        writer.commit_cycle();
    }
    void tick() { tick([] {}); }

    // Present `inject` on successive cycles until the cache accepts it. The
    // cache holds its client face for the length of an attempt (spec §5.3), so
    // a direct-API caller re-presents exactly as the coalescer does.
    template <typename F>
    bool present(F&& inject, uint32_t budget = 64) {
        for (uint32_t i = 0; i < budget; ++i) {
            bool accepted = false;
            tick([&] { accepted = inject(); });
            if (accepted) return true;
        }
        return false;
    }

    // Claim `warp_id`'s gather buffer, as the coalescing unit does before a
    // load reaches the cache. The claim is REGISTERED; the commit + evaluate
    // pair moves it from the staged slot into the buffer so the claim has
    // taken effect by the time this returns.
    void claim(uint32_t warp_id) {
        gather_file.claim(warp_id, /*entry=*/0, /*dest_reg=*/1, /*pc=*/0, /*issue_cycle=*/0,
                          /*raw_instruction=*/0);
        gather_file.commit();
        gather_file.evaluate();
    }
};

} // namespace

// ---------------------------------------------------------------------------
// Whole-machine capture
// ---------------------------------------------------------------------------

TEST_CASE("Memory boundary trace: header and CONFIG echo the machine",
          "[memory_boundary_trace]") {
    const std::string path = temp_path("header");
    const ParsedTrace trace = parse_trace(run_fixture(path));

    REQUIRE(trace.config_line ==
            "CONFIG num_mshrs=4 copy_engine_max_inflight=8 write_buffer_depth=4"
            " cache_line_size_bytes=128"
            " external_memory_latency_cycles=17 memory_backend=fixed");
    // The ANCHOR names the first captured cycle. The capture opens on the
    // first tick, so a replay walking real time forward from here needs no
    // offset table -- the memory ordering unit is never frozen, so there is
    // no logical clock and no STALL analogue in this stream.
    REQUIRE(trace.anchor_real == 1);
    std::remove(path.c_str());
}

TEST_CASE("Memory boundary trace: reads pair 1:1 with responses at the "
          "backend's latency", "[memory_boundary_trace]") {
    const std::string path = temp_path("reads");
    const ParsedTrace trace = parse_trace(run_fixture(path));

    const std::vector<Record> reqs = records_of(trace, "MEM_RD_REQ");
    const std::vector<Record> resps = records_of(trace, "MEM_RD_RESP");

    // Three loads on three distinct lines, three primary MSHRs, three
    // external reads. A secondary (same-line) miss would inherit the
    // primary's fetch and produce no record of its own.
    REQUIRE(reqs.size() == 3);
    REQUIRE(resps.size() == reqs.size());

    const uint32_t base_line = kLoadBase / kLineSize;
    REQUIRE(reqs[0].line_addr == base_line);
    REQUIRE(reqs[1].line_addr == base_line + 4);
    REQUIRE(reqs[2].line_addr == base_line + 8);

    for (size_t i = 0; i < reqs.size(); ++i) {
        INFO("read " << i);
        // Ids below num_mshrs are the L1's MSHR file; the id range at and
        // above it belongs to the copy engine (spec sec 5.3.4), which this
        // fixture never runs.
        REQUIRE(reqs[i].id < kNumMshrs);
        // The fixed-latency backend completes in submission order, so the
        // Nth request is the Nth response.
        REQUIRE(resps[i].line_addr == reqs[i].line_addr);
        REQUIRE(resps[i].id == reqs[i].id);
        // The replay harness leans on exactly this spacing to schedule its
        // stimulus; a deferred fill can only ever push a pop later.
        REQUIRE(resps[i].cycle >= reqs[i].cycle + kReqToPopSpacing);
    }
    // At least one pair sees the undeferred minimum -- the backend latency is
    // visible in the file, not merely bounded by it.
    bool exact = false;
    for (size_t i = 0; i < reqs.size(); ++i) {
        if (resps[i].cycle == reqs[i].cycle + kReqToPopSpacing) exact = true;
    }
    REQUIRE(exact);

    // Each staged request is one record: no cycle carries two, and the
    // request stream is strictly ordered in time.
    for (size_t i = 1; i < reqs.size(); ++i) {
        REQUIRE(reqs[i].cycle > reqs[i - 1].cycle);
    }
    std::remove(path.c_str());
}

TEST_CASE("Memory boundary trace: write-through requests pair with acks",
          "[memory_boundary_trace]") {
    const std::string path = temp_path("writes");
    const ParsedTrace trace = parse_trace(run_fixture(path));

    const std::vector<Record> wreqs = records_of(trace, "MEM_WR_REQ");
    const std::vector<Record> acks = records_of(trace, "MEM_WR_ACK");

    // The store hits a line the first load installed; the write-through
    // drains from the write buffer as exactly one line write.
    REQUIRE(wreqs.size() == 1);
    REQUIRE(acks.size() == wreqs.size());
    REQUIRE(wreqs[0].line_addr == kLoadBase / kLineSize);
    REQUIRE(acks[0].line_addr == wreqs[0].line_addr);
    REQUIRE(acks[0].cycle == wreqs[0].cycle + kWriteReqToAckSpacing);

    // The fixed-latency backend's only backward stall is the write port's
    // burst occupancy; a lone write holds nothing behind it, so no drain is
    // ever held.
    REQUIRE(records_of(trace, "MEM_REQ_STALL").empty());
    std::remove(path.c_str());
}

TEST_CASE("Memory boundary trace: capture is observation-only and "
          "deterministic", "[memory_boundary_trace]") {
    uint64_t captured_cycles = 0;
    uint64_t uncaptured_cycles = 0;
    const std::string path_a = temp_path("det_a");
    const std::string path_b = temp_path("det_b");

    const std::string first = run_fixture(path_a, &captured_cycles);
    const std::string second = run_fixture(path_b, &uncaptured_cycles);
    // Two runs of the same program produce byte-identical files.
    REQUIRE(first == second);

    run_fixture(std::string(), &uncaptured_cycles);
    // Turning the capture on moves no cycle: the writer sits on no modelled
    // edge and no timing decision reads it.
    REQUIRE(captured_cycles == uncaptured_cycles);

    std::remove(path_a.c_str());
    std::remove(path_b.c_str());
}

TEST_CASE("Memory boundary trace: golden dump", "[memory_boundary_trace]") {
    const std::string path = temp_path("golden");
    const std::string produced = run_fixture(path);
    const std::string golden = slurp(MEMORY_BOUNDARY_GOLDEN_PATH);

    INFO("golden: " << MEMORY_BOUNDARY_GOLDEN_PATH);
    REQUIRE_FALSE(golden.empty());
    REQUIRE(produced == golden);
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// Directed: refusal and stall
// ---------------------------------------------------------------------------

TEST_CASE("Memory boundary trace: a refused miss stages no request",
          "[memory_boundary_trace]") {
    const std::string path = temp_path("refused");
    std::remove(path.c_str());
    {
        DirectedFixture f(path);
        std::array<uint32_t, WARP_SIZE> results{};
        // Fill every MSHR with a distinct-line load miss, one per warp. Only a
        // load can own an external fetch (spec sec 5.3.1: a chain primary is
        // always a load), so a load miss is the only stimulus that admits a
        // read request. Each allocation is one admitted request.
        for (uint32_t i = 0; i < kNumMshrs; ++i) {
            f.claim(i);
            REQUIRE(f.present([&] {
                return f.cache.process_load((100 + i) * kLineSize, i, kFullMask,
                                            results, 1, 0, 0);
            }));
        }
        // The next miss finds no free MSHR and is refused. A refusal is not
        // an admission, so it contributes no record -- the stream stays a
        // record-per-admission stream a replay can drive one-for-one.
        for (uint32_t i = 0; i < 16; ++i) {
            f.tick([&] {
                (void)f.cache.process_load(200 * kLineSize, 0, kFullMask,
                                           results, 1, 0, 0);
            });
        }
    }

    const ParsedTrace trace = parse_trace(slurp(path));
    const std::vector<Record> reqs = records_of(trace, "MEM_RD_REQ");
    REQUIRE(reqs.size() == kNumMshrs);
    for (uint32_t i = 0; i < kNumMshrs; ++i) {
        INFO("request " << i);
        REQUIRE(reqs[i].line_addr == 100 + i);
        // The MSHR publishes each primary's read behind its allocate and the
        // transport's screen spends one warm-up cycle on it, so the requests
        // trail their allocates by a fixed span and never coincide.
        if (i > 0) REQUIRE(reqs[i].cycle > reqs[i - 1].cycle);
        // Concurrently outstanding primaries occupy distinct MSHRs, so the
        // id a replay keys its in-flight bookkeeping on is unique among them.
        REQUIRE(reqs[i].id < kNumMshrs);
        for (uint32_t j = 0; j < i; ++j) {
            REQUIRE(reqs[i].id != reqs[j].id);
        }
    }
    std::remove(path.c_str());
}

TEST_CASE("Memory boundary trace: a held drain emits a stall and defers the "
          "write request", "[memory_boundary_trace]") {
    const std::string path = temp_path("stall");
    std::remove(path.c_str());
    constexpr uint32_t kStallCycles = 5;
    constexpr uint32_t kStoreLine = 300;
    {
        DirectedFixture f(path);
        f.mem_if.set_stall(true);
        // A store miss is written around (spec sec 5.3 *Write miss*): it
        // fetches nothing and pushes its masked bytes straight into the write
        // buffer.
        REQUIRE(f.present([&] { return f.cache.process_store(kStoreLine, 0, 1, 0, 0); }));
        // Run on so the write buffer is non-empty and the drain is held by the
        // asserted backward wire.
        for (uint32_t i = 0; i < 2 * kMemLatency + 16 + kStallCycles; ++i) f.tick();
        f.mem_if.set_stall(false);
        // Release: the very next drain stages the deferred write request.
        for (uint32_t i = 0; i < 2 * kMemLatency + 8; ++i) f.tick();
    }

    const ParsedTrace trace = parse_trace(slurp(path));
    const std::vector<Record> stalls = records_of(trace, "MEM_REQ_STALL");
    const std::vector<Record> wreqs = records_of(trace, "MEM_WR_REQ");
    const std::vector<Record> acks = records_of(trace, "MEM_WR_ACK");

    // The stall is recorded where it bites -- on the cycles a pending drain
    // was actually held -- so it is contiguous and ends the cycle the wire
    // drops. A cycle with an empty write buffer contributes nothing however
    // long the wire is asserted.
    REQUIRE_FALSE(stalls.empty());
    for (size_t i = 1; i < stalls.size(); ++i) {
        REQUIRE(stalls[i].cycle == stalls[i - 1].cycle + 1);
    }

    // The write request is held for the whole stall and stages on the first
    // unheld cycle -- exactly one record, at the actual admission.
    REQUIRE(wreqs.size() == 1);
    REQUIRE(wreqs[0].line_addr == kStoreLine);
    REQUIRE(wreqs[0].cycle == stalls.back().cycle + 1);
    // No stall record shares a cycle with the admission it was holding.
    for (const Record& stall : stalls) {
        REQUIRE(stall.cycle != wreqs[0].cycle);
    }

    REQUIRE(acks.size() == 1);
    REQUIRE(acks[0].line_addr == kStoreLine);
    // The stallable fixture backend is the fixture form: no port model, a
    // write completing at the read latency.
    REQUIRE(acks[0].cycle == wreqs[0].cycle + kReqToPopSpacing);
    std::remove(path.c_str());
}
