// Golden-dump and schema-invariant tests for the TENSOR boundary-capture
// trace (--tensor-boundary-trace).
//
// Contract under test: resources/trace_and_perf_counters.md sec 4 -- the
// normative schema for the capture that RTL replay and lockstep harnesses
// consume. Every assertion below is derived from that document (and the spec
// sections it cites: gpu_architectural_spec.md sec 2.2 / 4.6.1 / 5.7), never
// from the shape of the C++ implementation.
//
// ---------------------------------------------------------------------------
// Why a raw-encoding fixture and not a compiled kernel:
//
// The golden file pins exact logical cycle numbers. Its stimulus must
// therefore be a byte-stable instruction stream owned by this file, not the
// output of an external RISC-V toolchain whose scheduling/allocation could
// silently reshape the program. Every SimConfig field the trace's CONFIG line
// echoes -- and every field that changes tensor timing -- is set explicitly
// here rather than inherited from a default.
//
// The capture is pure instrumentation: no functional-model oracle produces
// any part of it, so none of these assertions can be carried by the
// oracle-prepopulated register/memory results. A tensor unit stubbed to
// complete in zero cycles, a fill engine that skipped the B-then-A walk, or a
// writer that emitted raw imm12 instead of the issue-resolved TMEM row would
// each fail here.
// ---------------------------------------------------------------------------

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/timing_trace.h"
#include "rv32_encode.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace gpu_sim;

namespace {

// ---- Fixture instruction encodings ---------------------------------------
// TMMA.LO/HI rd_field(b_base GPR), rs1(a_base GPR), imm12(TMEM row).

uint32_t TMMA_LO(uint32_t b_base_reg, uint32_t a_base_reg, int32_t tmem_row) {
    return i_type(tmem_row, a_base_reg, isa::FUNCT3_TMMA_LO, b_base_reg,
                  isa::OP_TENSOR);
}
uint32_t TMMA_HI(uint32_t b_base_reg, uint32_t a_base_reg, int32_t tmem_row) {
    return i_type(tmem_row, a_base_reg, isa::FUNCT3_TMMA_HI, b_base_reg,
                  isa::OP_TENSOR);
}
uint32_t TMEMZ(int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMZ, 0, isa::OP_TENSOR);
}
uint32_t TMEMLD(uint32_t rs1_addr_reg, int32_t tmem_row) {
    return i_type(tmem_row, rs1_addr_reg, isa::FUNCT3_TMEMLD, 0, isa::OP_SHLD);
}
uint32_t TMEMBASE(int32_t base) {
    return i_type(base, 0, isa::FUNCT3_TMEMBASE, 0, isa::OP_SHLD);
}
uint32_t TWAIT() {
    return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
}

// ---- Fixture geometry -----------------------------------------------------
// Named here so the assertions derive their expectations from the same
// constants the machine is configured with, rather than from magic numbers.

constexpr uint32_t kArrayDim = 16;
constexpr uint32_t kMacPipelineDepth = 3;
constexpr uint32_t kArrayInStage = 1;
constexpr uint32_t kSumPipelineDepth = 2;
constexpr uint32_t kRmwPipelineDepth = 3;
constexpr uint32_t kTensorFifoDepth = 128;
constexpr uint32_t kSharedMemBanks = 32;
constexpr uint32_t kNumWarps = 2;
constexpr uint32_t kRowBytes = kSharedMemBanks * 4;  // 128 B bank row

// Warp 0's TMEM base register value, latched by TMEMBASE. Non-zero on
// purpose: it makes every warp-0 record's effective_row differ from its raw
// imm12, so the schema's "effective_row is the issue-time-resolved row" clause
// cannot be satisfied by echoing the immediate.
constexpr uint32_t kWarp0TmemBase = 64;

// Operand bases (all bank-row aligned, as the tensor operand alignment
// contract requires). Distinct per tile so the fill's B-then-A walk is
// unambiguous in the address stream.
constexpr uint32_t kW0ABase = 256;    // shared by warp 0's TMMA pair (A reuse)
constexpr uint32_t kW0BBaseLo = 512;
constexpr uint32_t kW0BBaseHi = 768;
constexpr uint32_t kW1ABase = 1024;
constexpr uint32_t kW1BBase = 1408;

SimConfig make_fixture_config() {
    SimConfig config;
    // Every parameter the CONFIG header echoes, plus the ones that move
    // tensor timing, pinned explicitly so the golden cannot drift with a
    // changed default.
    config.num_warps = kNumWarps;
    config.tensor_array_dim = kArrayDim;
    config.tensor_mac_pipeline_depth = kMacPipelineDepth;
    config.tensor_array_input_stage_depth = kArrayInStage;
    config.tensor_sum_pipeline_depth = kSumPipelineDepth;
    config.tmem_rmw_pipeline_depth = kRmwPipelineDepth;
    config.tensor_fifo_depth = kTensorFifoDepth;
    config.tensor_stage_pair_slots = 2;
    config.tmem_rows = 512;
    config.shared_mem_banks = kSharedMemBanks;
    config.shared_mem_size_words = 8192;
    config.shared_mem_bram_latency_cycles = 1;
    config.shared_mem_dual_port = true;
    config.instruction_buffer_depth = 3;
    config.start_pc = 0;
    return config;
}

// The fixture program. Warp 0 runs the tensor sequence; warp 1 contributes a
// single, deliberately late TMMA so the accept/completion warp fields are
// exercised with more than one value.
//
// Warp 0 (TMEM base 64):
//   x10 = 256, x11 = 512, x12 = 768
//   TMEMBASE 64
//   TMMA.LO b=x11 a=x10 imm=4    -> row 68, half 0, full 4-read fill
//   TMMA.HI b=x12 a=x10 imm=4    -> row 68, half 1, same a_base, full fill
//   TMEMZ imm=100                -> row 164, one overwrite write
//   TMEMLD x10 imm=101           -> row 165, one full-bandwidth SMEM burst
//   TWAIT; ECALL
//
// Warp 1 (TMEM base 0):
//   x13 = 1024, x14 = 1408, a block of ADDIs, then
//   TMMA.LO b=x14 a=x13 imm=9    -> row 9, half 0, full 4-read fill whose
//                                   start must wait out warp 0's TMEMLD burst
//   TWAIT; ECALL
//
// The ADDI block sizes warp 1's arrival so the FIFO order is warp 0's four
// ops followed by warp 1's; the ADDI block after warp 0's ECALL absorbs the
// speculative fetch overrun past a deactivating warp (fetch runs ahead of
// issue by instruction_buffer_depth slots).
std::vector<uint32_t> fixture_program() {
    constexpr int kWarp1Delay = 12;
    constexpr int kOverrunPad = 6;

    std::vector<uint32_t> prog;
    prog.push_back(CSRRS(6, isa::CSR_WARP_ID));  // 0x00
    prog.push_back(BNE(6, 0, 0));                // 0x04, patched below

    prog.push_back(ADDI(10, 0, static_cast<int32_t>(kW0ABase)));
    prog.push_back(ADDI(11, 0, static_cast<int32_t>(kW0BBaseLo)));
    prog.push_back(ADDI(12, 0, static_cast<int32_t>(kW0BBaseHi)));
    prog.push_back(TMEMBASE(static_cast<int32_t>(kWarp0TmemBase)));
    prog.push_back(TMMA_LO(11, 10, 4));
    prog.push_back(TMMA_HI(12, 10, 4));
    prog.push_back(TMEMZ(100));
    prog.push_back(TMEMLD(10, 101));
    prog.push_back(TWAIT());
    prog.push_back(ECALL());
    for (int i = 0; i < kOverrunPad; ++i) prog.push_back(ADDI(5, 5, 1));

    const size_t warp1_block_start = prog.size();
    prog[1] = BNE(6, 0, static_cast<int32_t>((warp1_block_start - 1) * 4));

    prog.push_back(ADDI(13, 0, static_cast<int32_t>(kW1ABase)));
    prog.push_back(ADDI(14, 0, static_cast<int32_t>(kW1BBase)));
    for (int i = 0; i < kWarp1Delay; ++i) prog.push_back(ADDI(5, 5, 1));
    prog.push_back(TMMA_LO(14, 13, 9));
    prog.push_back(TWAIT());
    prog.push_back(ECALL());
    return prog;
}

std::string slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Runs the fixture to completion with the boundary capture pointed at `path`
// and returns the file's contents. Fails the test if the program does not
// retire within the cycle cap (an unbounded run would make the dump
// meaningless as a golden).
std::string run_fixture(const std::string& path) {
    std::remove(path.c_str());

    SimConfig config = make_fixture_config();
    FunctionalModel model(config);
    const std::vector<uint32_t> prog = fixture_program();
    for (size_t i = 0; i < prog.size(); ++i) {
        model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
    }
    model.init_kernel(config);

    Stats stats;
    TimingTraceOptions trace_options;
    trace_options.tensor_boundary_path = path;

    bool completed = false;
    {
        TimingModel timing(config, model, stats, trace_options);
        for (uint64_t c = 0; c < 5000; ++c) {
            if (!timing.tick()) {
                completed = true;
                break;
            }
        }
    }
    REQUIRE(completed);
    return slurp(path);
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

// Stream identity, in the schema's fixed intra-cycle emission order.
enum class Stream { STALL = 0, OP_ACCEPT, SMEM_EVENT, TMEM_WRITE, TMEM_OVW, COMPLETION };

struct Record {
    Stream stream = Stream::STALL;
    std::string kind;
    uint64_t cycle = 0;
    std::vector<std::string> fields;  // fields after the kind token
    size_t line_no = 0;               // 1-based, for failure messages
};

struct ParsedTrace {
    std::string config_line;
    uint64_t anchor_real = 0;
    uint64_t anchor_logical = 0;
    std::vector<Record> records;  // file order
};

uint64_t to_u64(const std::string& s) {
    return static_cast<uint64_t>(std::stoull(s));
}

// Parses the dump against the schema's grammar, failing on anything the
// schema does not define: an unknown record type, a wrong field count, an
// unknown enum token, or a boolean field outside {0,1}.
ParsedTrace parse_trace(const std::string& text) {
    ParsedTrace out;
    const std::vector<std::string> lines = split_lines(text);
    REQUIRE(lines.size() >= 3);

    REQUIRE(lines[0] == "# tensor-boundary-trace v1");
    REQUIRE(lines[1].rfind("CONFIG ", 0) == 0);
    out.config_line = lines[1];

    const std::vector<std::string> anchor = split_fields(lines[2]);
    REQUIRE(anchor.size() == 3);
    REQUIRE(anchor[0] == "ANCHOR");
    REQUIRE(anchor[1].rfind("real=", 0) == 0);
    REQUIRE(anchor[2].rfind("logical=", 0) == 0);
    out.anchor_real = to_u64(anchor[1].substr(5));
    out.anchor_logical = to_u64(anchor[2].substr(8));

    for (size_t i = 3; i < lines.size(); ++i) {
        const std::vector<std::string> f = split_fields(lines[i]);
        INFO("line " << (i + 1) << ": " << lines[i]);
        REQUIRE(f.size() >= 2);

        Record rec;
        rec.kind = f[0];
        rec.line_no = i + 1;
        rec.cycle = to_u64(f[1]);
        rec.fields.assign(f.begin() + 1, f.end());

        // Field counts and enum domains are part of the schema: a record with
        // an extra/missing field, or a token outside the documented set, is a
        // contract violation even if every other invariant holds.
        if (rec.kind == "STALL") {
            rec.stream = Stream::STALL;
            REQUIRE(rec.fields.size() == 1);
        } else if (rec.kind == "OP_ACCEPT") {
            rec.stream = Stream::OP_ACCEPT;
            REQUIRE(rec.fields.size() == 7);
            const std::string& type = rec.fields[1];
            REQUIRE((type == "TMMA" || type == "TMEMLD" || type == "TMEMZ"));
            REQUIRE((rec.fields[4] == "0" || rec.fields[4] == "1"));  // tmma_hi
        } else if (rec.kind == "SMEM_EVENT") {
            rec.stream = Stream::SMEM_EVENT;
            REQUIRE(rec.fields.size() == 5);
            const std::string& k = rec.fields[1];
            REQUIRE((k == "grant_request" || k == "acquire" || k == "release" ||
                     k == "read"));
            REQUIRE((rec.fields[2] == "0" || rec.fields[2] == "1"));  // fill_read
            REQUIRE((rec.fields[3] == "0" || rec.fields[3] == "1"));  // tmemld_burst
        } else if (rec.kind == "TMEM_WRITE") {
            rec.stream = Stream::TMEM_WRITE;
            REQUIRE(rec.fields.size() == 4);
            REQUIRE((rec.fields[2] == "0" || rec.fields[2] == "1"));  // half
            REQUIRE((rec.fields[3] == "0" || rec.fields[3] == "1"));  // last
        } else if (rec.kind == "TMEM_OVW") {
            rec.stream = Stream::TMEM_OVW;
            REQUIRE(rec.fields.size() == 2);
        } else if (rec.kind == "COMPLETION") {
            rec.stream = Stream::COMPLETION;
            REQUIRE(rec.fields.size() == 3);
            const std::string& type = rec.fields[2];
            REQUIRE((type == "TMMA" || type == "TMEMLD" || type == "TMEMZ"));
        } else {
            FAIL("record type outside the schema: " << rec.kind);
        }
        out.records.push_back(rec);
    }
    return out;
}

std::vector<Record> records_of(const ParsedTrace& t, Stream stream) {
    std::vector<Record> out;
    for (const Record& r : t.records) {
        if (r.stream == stream) out.push_back(r);
    }
    return out;
}

// The `read` sub-stream: SMEM_EVENTs whose kind is `read`.
std::vector<Record> read_records(const ParsedTrace& t) {
    std::vector<Record> out;
    for (const Record& r : t.records) {
        if (r.stream == Stream::SMEM_EVENT && r.fields[1] == "read") {
            out.push_back(r);
        }
    }
    return out;
}

// The op sequence the fixture pushes into the orchestrator FIFO, in FIFO
// (arrival) order, with every field derived from the program above and the
// spec's resolution rules -- NOT read back out of the trace.
struct ExpectedOp {
    const char* type;
    uint32_t warp;
    uint32_t effective_row;
    bool tmma_hi;
    uint32_t a_base;
    uint32_t b_base;
    // Aligned bank-row reads this op's staging fill presents, in order.
    std::vector<uint32_t> fill_reads;
};

uint32_t aligned_row(uint32_t base) { return base - (base % kRowBytes); }

// Two aligned bank rows per 256-B tile at the default geometry.
std::vector<uint32_t> tile_rows(uint32_t base) {
    return {aligned_row(base), aligned_row(base) + kRowBytes};
}

std::vector<ExpectedOp> expected_ops() {
    std::vector<ExpectedOp> ops;

    // Warp 0's TMMA.LO: both phases run -- B's rows first, then A's.
    ExpectedOp lo{"TMMA", 0, kWarp0TmemBase + 4, false, kW0ABase, kW0BBaseLo, {}};
    for (uint32_t r : tile_rows(kW0BBaseLo)) lo.fill_reads.push_back(r);
    for (uint32_t r : tile_rows(kW0ABase)) lo.fill_reads.push_back(r);
    ops.push_back(lo);

    // Warp 0's TMMA.HI: the SAME activation base as the LO above, and it
    // refetches it anyway -- the buffer holds no residency state.
    ExpectedOp hi{"TMMA", 0, kWarp0TmemBase + 4, true, kW0ABase, kW0BBaseHi, {}};
    for (uint32_t r : tile_rows(kW0BBaseHi)) hi.fill_reads.push_back(r);
    for (uint32_t r : tile_rows(kW0ABase)) hi.fill_reads.push_back(r);
    ops.push_back(hi);

    // TMEMZ carries neither SMEM base and no half select; no staging fill.
    ops.push_back(ExpectedOp{"TMEMZ", 0, kWarp0TmemBase + 100, false, 0, 0, {}});

    // TMEMLD carries one SMEM base (its burst) and no weight base; its read
    // is the burst, not a staging fill.
    ops.push_back(
        ExpectedOp{"TMEMLD", 0, kWarp0TmemBase + 101, false, kW0ABase, 0, {}});

    // Warp 1's TMMA: its own TMEM base is 0; both fill phases run as always.
    ExpectedOp w1{"TMMA", 1, 9, false, kW1ABase, kW1BBase, {}};
    for (uint32_t r : tile_rows(kW1BBase)) w1.fill_reads.push_back(r);
    for (uint32_t r : tile_rows(kW1ABase)) w1.fill_reads.push_back(r);
    ops.push_back(w1);

    return ops;
}

}  // namespace

// ---------------------------------------------------------------------------
// Golden dump. Byte-for-byte equality against a committed snapshot is the
// coarsest and strictest statement of the schema: it pins record set, field
// values, cycle numbers, stream order, and text formatting all at once, which
// is exactly what a replay harness reading the file depends on.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBoundaryTrace: fixture dump matches the committed golden byte for byte",
          "[tensor][trace][golden]") {
    const std::string produced_path =
        "/tmp/gpu_sim_tensor_boundary_golden.produced.trace";
    const std::string produced = run_fixture(produced_path);
    REQUIRE_FALSE(produced.empty());

    const std::string golden = slurp(TENSOR_BOUNDARY_GOLDEN_PATH);
    INFO("golden: " << TENSOR_BOUNDARY_GOLDEN_PATH);
    INFO("produced (kept on failure): " << produced_path);
    REQUIRE_FALSE(golden.empty());

    if (produced != golden) {
        const std::vector<std::string> got = split_lines(produced);
        const std::vector<std::string> want = split_lines(golden);
        const size_t n = std::min(got.size(), want.size());
        size_t i = 0;
        while (i < n && got[i] == want[i]) ++i;
        std::ostringstream msg;
        msg << "first divergence at line " << (i + 1) << "\n"
            << "  golden:   " << (i < want.size() ? want[i] : "<end of file>")
            << "\n"
            << "  produced: " << (i < got.size() ? got[i] : "<end of file>")
            << "\n"
            << "  line counts: golden " << want.size() << ", produced "
            << got.size();
        FAIL(msg.str());
    }
    std::remove(produced_path.c_str());
}

// ---------------------------------------------------------------------------
// Header. The three-line preamble is fully specified: the version marker, a
// CONFIG line echoing the machine geometry a replay harness sizes its DUT
// from, and an ANCHOR pinning the logical/real correspondence at the first
// evaluated cycle. A CONFIG line that hard-coded defaults instead of echoing
// the run's SimConfig would still produce a plausible file; comparing against
// the fixture's own values is what rules that out.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBoundaryTrace: header is exactly the documented CONFIG/ANCHOR preamble",
          "[tensor][trace]") {
    const std::string path = "/tmp/gpu_sim_tensor_boundary_header.trace";
    const ParsedTrace t = parse_trace(run_fixture(path));

    const SimConfig config = make_fixture_config();
    std::ostringstream expected;
    expected << "CONFIG array_dim=" << config.tensor_array_dim
             << " mac_pipeline_depth=" << config.tensor_mac_pipeline_depth
             << " rmw_pipeline_depth=" << config.tmem_rmw_pipeline_depth
             << " tensor_fifo_depth=" << config.tensor_fifo_depth
             << " shared_mem_banks=" << config.shared_mem_banks
             << " num_warps=" << config.num_warps
             << " array_in_stage=" << config.tensor_array_input_stage_depth
             << " sum_pipeline_depth=" << config.tensor_sum_pipeline_depth;
    REQUIRE(t.config_line == expected.str());

    // Instrumentation starts on the unit's first evaluated cycle, so the
    // anchor's logical time is the first logical cycle and no record predates
    // it. A writer that began late would break a replay harness's
    // logical->real reconstruction.
    REQUIRE(t.anchor_logical == 1);
    REQUIRE(t.anchor_real >= 1);
    for (const Record& r : t.records) {
        if (r.stream == Stream::STALL) continue;
        INFO("line " << r.line_no);
        REQUIRE(r.cycle >= t.anchor_logical);
    }

    // The preamble tokens appear once, at the top, and never as records.
    for (const Record& r : t.records) {
        REQUIRE(r.kind != "CONFIG");
        REQUIRE(r.kind != "ANCHOR");
    }
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// Ordering. Two separate schema clauses: each stream's own cycle field is
// nondecreasing over the file, and within one cycle the streams are flushed
// in the fixed order STALL, OP_ACCEPT, SMEM_EVENT, TMEM_WRITE, TMEM_OVW,
// COMPLETION. A replay harness walks the file once, forward; either violation
// would make that walk wrong.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBoundaryTrace: per-stream cycles are nondecreasing and intra-cycle "
          "stream order is fixed",
          "[tensor][trace]") {
    const std::string path = "/tmp/gpu_sim_tensor_boundary_order.trace";
    const ParsedTrace t = parse_trace(run_fixture(path));

    for (Stream s : {Stream::STALL, Stream::OP_ACCEPT, Stream::SMEM_EVENT,
                     Stream::TMEM_WRITE, Stream::TMEM_OVW, Stream::COMPLETION}) {
        const std::vector<Record> stream = records_of(t, s);
        for (size_t i = 1; i < stream.size(); ++i) {
            INFO("line " << stream[i].line_no);
            REQUIRE(stream[i].cycle >= stream[i - 1].cycle);
        }
    }

    // Logical-time records for one cycle are emitted contiguously (a cycle is
    // flushed exactly once), the cycle strictly increases between groups, and
    // stream order inside a group never runs backwards.
    uint64_t group_cycle = 0;
    bool have_group = false;
    int last_stream = -1;
    for (const Record& r : t.records) {
        if (r.stream == Stream::STALL) continue;
        INFO("line " << r.line_no);
        if (!have_group || r.cycle != group_cycle) {
            if (have_group) REQUIRE(r.cycle > group_cycle);
            group_cycle = r.cycle;
            have_group = true;
            last_stream = -1;
        }
        const int idx = static_cast<int>(r.stream);
        REQUIRE(idx >= last_stream);
        last_stream = idx;
    }
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// OP_ACCEPT contents: FIFO arrival order, the issue-time-resolved TMEM row,
// and the per-type field-applicability table (fields an op type does not
// carry are emitted as 0).
//
// Warp 0 runs with TMEMBASE = 64, so its records' effective_row is imm12+64
// throughout while warp 1's is its bare imm12. A writer that emitted the raw
// immediate would pass on warp 1 and fail on warp 0.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBoundaryTrace: OP_ACCEPT carries resolved rows and per-type fields",
          "[tensor][trace]") {
    const std::string path = "/tmp/gpu_sim_tensor_boundary_accept.trace";
    const ParsedTrace t = parse_trace(run_fixture(path));

    const std::vector<Record> accepts = records_of(t, Stream::OP_ACCEPT);
    const std::vector<ExpectedOp> expected = expected_ops();
    REQUIRE(accepts.size() == expected.size());

    for (size_t i = 0; i < expected.size(); ++i) {
        INFO("op " << i << " at line " << accepts[i].line_no);
        REQUIRE(accepts[i].fields[1] == expected[i].type);
        REQUIRE(to_u64(accepts[i].fields[2]) == expected[i].warp);
        REQUIRE(to_u64(accepts[i].fields[3]) == expected[i].effective_row);
        REQUIRE(to_u64(accepts[i].fields[4]) == (expected[i].tmma_hi ? 1u : 0u));
        REQUIRE(to_u64(accepts[i].fields[5]) == expected[i].a_base);
        REQUIRE(to_u64(accepts[i].fields[6]) == expected[i].b_base);
    }

    // The pair sharing an activation base differs only in the half select --
    // the shape the repeated-base fill check below reads.
    REQUIRE(accepts[0].fields[6] != accepts[1].fields[6]);
    REQUIRE(accepts[0].fields[4] == "0");
    REQUIRE(accepts[1].fields[4] == "1");
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// COMPLETION serialization: at most one per cycle, and in FIFO order. The
// orchestrator's completions are the backward per-warp counter decrement; a
// second completion in the same cycle, or one out of arrival order, would
// break the wait-group retirement inference that reads them.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBoundaryTrace: at most one COMPLETION per cycle, in FIFO order",
          "[tensor][trace]") {
    const std::string path = "/tmp/gpu_sim_tensor_boundary_completion.trace";
    const ParsedTrace t = parse_trace(run_fixture(path));

    const std::vector<Record> completions = records_of(t, Stream::COMPLETION);
    const std::vector<ExpectedOp> expected = expected_ops();
    REQUIRE(completions.size() == expected.size());

    for (size_t i = 1; i < completions.size(); ++i) {
        INFO("line " << completions[i].line_no);
        REQUIRE(completions[i].cycle > completions[i - 1].cycle);
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        INFO("completion " << i << " at line " << completions[i].line_no);
        REQUIRE(to_u64(completions[i].fields[1]) == expected[i].warp);
        REQUIRE(completions[i].fields[2] == expected[i].type);
    }
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// TMEM write windows. The schema derives them exactly: a TMMA's presented
// writes occupy the array_dim consecutive cycles ending at its completion
// cycle C, the write at cycle t targets effective_row + (t - (C - array_dim +
// 1)), half is the op's half select, and last is set only at C. Back-to-back
// TMMAs start array_dim apart, so windows abut without overlapping and at most
// one TMEM_WRITE exists per cycle.
//
// Every clause here is negative-space as much as positive: the window must not
// start early (no write before C - array_dim + 1), last must not be set on any
// intermediate cycle, and no TMEM_WRITE may exist outside some op's window. A
// drain stubbed to present all 16 writes at once, or to fire last on the first
// write, fails.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBoundaryTrace: each TMMA's TMEM_WRITE window is array_dim cycles "
          "ending on its completion",
          "[tensor][trace]") {
    const std::string path = "/tmp/gpu_sim_tensor_boundary_write.trace";
    const ParsedTrace t = parse_trace(run_fixture(path));

    const std::vector<Record> writes = records_of(t, Stream::TMEM_WRITE);
    const std::vector<Record> completions = records_of(t, Stream::COMPLETION);
    const std::vector<ExpectedOp> expected = expected_ops();

    // At most one presented write per cycle.
    for (size_t i = 1; i < writes.size(); ++i) {
        INFO("line " << writes[i].line_no);
        REQUIRE(writes[i].cycle > writes[i - 1].cycle);
    }

    size_t tmma_count = 0;
    size_t consumed = 0;
    std::vector<uint64_t> tmma_completions;
    for (size_t op = 0; op < expected.size(); ++op) {
        if (std::string(expected[op].type) != "TMMA") continue;
        ++tmma_count;
        const uint64_t completion = completions[op].cycle;
        tmma_completions.push_back(completion);
        REQUIRE(completion + 1 >= kArrayDim);
        const uint64_t window_start = completion - (kArrayDim - 1);

        for (uint32_t i = 0; i < kArrayDim; ++i) {
            INFO("op " << op << " write " << i);
            REQUIRE(consumed < writes.size());
            const Record& w = writes[consumed++];
            REQUIRE(w.cycle == window_start + i);
            REQUIRE(to_u64(w.fields[1]) == expected[op].effective_row + i);
            REQUIRE(to_u64(w.fields[2]) == (expected[op].tmma_hi ? 1u : 0u));
            REQUIRE(to_u64(w.fields[3]) == (i + 1 == kArrayDim ? 1u : 0u));
        }
    }
    // No writes outside the derived windows.
    REQUIRE(writes.size() == consumed);
    REQUIRE(writes.size() == tmma_count * kArrayDim);

    // The warp-0 TMMA pair is back to back: their completions are array_dim
    // apart, so their write windows abut exactly (the second's first write is
    // the cycle after the first's last).
    REQUIRE(tmma_completions.size() >= 2);
    REQUIRE(tmma_completions[1] - tmma_completions[0] == kArrayDim);
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// TMEM_OVW: the single overwrite write a TMEMLD/TMEMZ presents, landing on the
// same cycle as its completion (the uniform completion rule), targeting the
// op's resolved row. A TMMA never presents one.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBoundaryTrace: TMEM_OVW accompanies each overwriting op's completion",
          "[tensor][trace]") {
    const std::string path = "/tmp/gpu_sim_tensor_boundary_ovw.trace";
    const ParsedTrace t = parse_trace(run_fixture(path));

    const std::vector<Record> ovws = records_of(t, Stream::TMEM_OVW);
    const std::vector<Record> completions = records_of(t, Stream::COMPLETION);
    const std::vector<ExpectedOp> expected = expected_ops();

    std::vector<size_t> overwriting;
    for (size_t op = 0; op < expected.size(); ++op) {
        if (std::string(expected[op].type) != "TMMA") overwriting.push_back(op);
    }
    REQUIRE(ovws.size() == overwriting.size());

    for (size_t i = 0; i < overwriting.size(); ++i) {
        const size_t op = overwriting[i];
        INFO("op " << op << " overwrite at line " << ovws[i].line_no);
        REQUIRE(ovws[i].cycle == completions[op].cycle);
        REQUIRE(to_u64(ovws[i].fields[1]) == expected[op].effective_row);
    }

    // No overwrite record shares a cycle with a TMMA completion.
    for (size_t op = 0; op < expected.size(); ++op) {
        if (std::string(expected[op].type) != "TMMA") continue;
        for (const Record& o : ovws) REQUIRE(o.cycle != completions[op].cycle);
    }
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// The `read` sub-stream. The schema pins the fill's address walk exactly: one
// aligned bank-row read per cycle on consecutive cycles, the B (weight) tile's
// rows first and ascending, then the A (activation) tile's -- both phases, on
// every fill. Fills never overlap each other, a fill may not start until a
// pending TMEMLD burst has passed, and a TMEMLD's burst is a single read -- so
// at most one `read` record exists per cycle across both sub-streams.
//
// The expected address sequence is computed from the fixture's operand bases
// and the spec's ordering rule, so a fill that walked A-then-B, emitted
// unaligned operand bases instead of bank-row addresses, or dropped a phase on
// a repeated activation base all fail.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBoundaryTrace: fill reads walk B then A rows ascending on every "
          "fill",
          "[tensor][trace]") {
    const std::string path = "/tmp/gpu_sim_tensor_boundary_fill.trace";
    const ParsedTrace t = parse_trace(run_fixture(path));

    const std::vector<Record> reads = read_records(t);
    const std::vector<ExpectedOp> expected = expected_ops();

    // One read per cycle, across fills and bursts alike.
    for (size_t i = 1; i < reads.size(); ++i) {
        INFO("line " << reads[i].line_no);
        REQUIRE(reads[i].cycle > reads[i - 1].cycle);
    }

    // Exactly one of fill_read / tmemld_burst is set on every read record.
    for (const Record& r : reads) {
        INFO("line " << r.line_no);
        REQUIRE((r.fields[2] == "1") != (r.fields[3] == "1"));
    }

    std::vector<Record> fills;
    std::vector<Record> bursts;
    for (const Record& r : reads) {
        if (r.fields[2] == "1") fills.push_back(r);
        else bursts.push_back(r);
    }

    // Fill reads, in file order, are the per-op expected sequences
    // concatenated in FIFO order; each op's own reads land on consecutive
    // cycles.
    size_t consumed = 0;
    for (size_t op = 0; op < expected.size(); ++op) {
        const std::vector<uint32_t>& want = expected[op].fill_reads;
        for (size_t i = 0; i < want.size(); ++i) {
            INFO("op " << op << " fill read " << i);
            REQUIRE(consumed < fills.size());
            const Record& r = fills[consumed];
            REQUIRE(to_u64(r.fields[4]) == want[i]);
            REQUIRE(r.fields[3] == "0");  // not a burst
            if (i > 0) REQUIRE(r.cycle == fills[consumed - 1].cycle + 1);
            ++consumed;
        }
    }
    REQUIRE(consumed == fills.size());

    // The safety property, made visible: two ops sharing an activation base
    // present the SAME number of reads as two that do not.
    REQUIRE(expected[0].a_base == expected[1].a_base);
    REQUIRE(expected[0].fill_reads.size() == 4);
    REQUIRE(expected[1].fill_reads.size() == 4);

    // The TMEMLD burst: one read, at the burst's SMEM base, and it does not
    // share its cycle with any fill read (guaranteed by the one-read-per-cycle
    // check above).
    REQUIRE(bursts.size() == 1);
    REQUIRE(to_u64(bursts[0].fields[4]) == kW0ABase);
    REQUIRE(bursts[0].fields[2] == "0");
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// The row-21a ownership handshake. `acquire` and `release` bracket ownership
// and must strictly alternate; read-port activity is only legal inside a held
// grant, and the request level must be asserted on every cycle the unit is
// actually using the port. A capture that recorded reads outside a grant would
// hand a replay harness an illegal SMEM stimulus.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBoundaryTrace: SMEM reads occur only inside a bracketed grant",
          "[tensor][trace]") {
    const std::string path = "/tmp/gpu_sim_tensor_boundary_grant.trace";
    const ParsedTrace t = parse_trace(run_fixture(path));

    std::vector<uint64_t> request_cycles;
    bool owned = false;
    uint64_t acquire_cycle = 0;
    size_t acquires = 0;
    for (const Record& r : t.records) {
        if (r.stream != Stream::SMEM_EVENT) continue;
        const std::string& kind = r.fields[1];
        INFO("line " << r.line_no << " kind " << kind);
        if (kind == "grant_request") {
            request_cycles.push_back(r.cycle);
            // A level signal carries no payload.
            REQUIRE(r.fields[2] == "0");
            REQUIRE(r.fields[3] == "0");
            REQUIRE(r.fields[4] == "0");
        } else if (kind == "acquire") {
            REQUIRE_FALSE(owned);
            owned = true;
            acquire_cycle = r.cycle;
            ++acquires;
        } else if (kind == "release") {
            REQUIRE(owned);
            REQUIRE(r.cycle > acquire_cycle);
            owned = false;
        } else {  // read
            REQUIRE(owned);
            // Ownership is registered: the grant staged at `acquire_cycle`
            // is only readable from the following cycle onward.
            REQUIRE(r.cycle > acquire_cycle);
            // Using the port implies requesting it.
            REQUIRE(std::find(request_cycles.begin(), request_cycles.end(),
                              r.cycle) != request_cycles.end());
        }
    }
    REQUIRE(acquires > 0);
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// Determinism. The file is specified to contain no timestamps, paths, or any
// other run-varying content, so two runs of the same program must produce
// byte-identical dumps -- the property that makes a golden comparison (and a
// replay harness's reproducibility) meaningful at all.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBoundaryTrace: two runs of the same fixture are byte identical",
          "[tensor][trace]") {
    const std::string path_a = "/tmp/gpu_sim_tensor_boundary_det_a.trace";
    const std::string path_b = "/tmp/gpu_sim_tensor_boundary_det_b.trace";

    const std::string first = run_fixture(path_a);
    const std::string second = run_fixture(path_b);
    REQUIRE_FALSE(first.empty());

    if (first != second) {
        const std::vector<std::string> a = split_lines(first);
        const std::vector<std::string> b = split_lines(second);
        const size_t n = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < n && a[i] == b[i]) ++i;
        std::ostringstream msg;
        msg << "runs diverge at line " << (i + 1) << "\n"
            << "  run A: " << (i < a.size() ? a[i] : "<end of file>") << "\n"
            << "  run B: " << (i < b.size() ? b[i] : "<end of file>");
        FAIL(msg.str());
    }
    std::remove(path_a.c_str());
    std::remove(path_b.c_str());
}
