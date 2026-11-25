// tb_replay_selftest — directed checks of the replay harness itself, ahead of
// any workload replay.
//
// The harness sits between two things it does not own: the capture's schema
// and the spec section 2.2 tile layout. If either is misread, a workload
// replay reports agreement it never actually checked, so both are pinned here
// against the authorities rather than against the harness's own behavior:
//
//   * the SWIZZLE, against isa::tensor_tile_row_addr() -- the single shipping
//     definition of the permutation, the one the functional model's TMMA read
//     path and every tile-staging test write through;
//   * the SCHEMA, against the committed golden dump and against deliberately
//     malformed variants of it;
//   * the TIME BASE, against hand-worked stall patterns.
#include "catch.hpp"

#include "boundary_trace.h"
#include "replay_schedule.h"
#include "replay_support.h"

#include "gpu_sim/isa.h"

#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace rtl_replay;

namespace {

// A scratch trace file that removes itself, so a failing assertion cannot
// leave a stale fixture behind for the next test.
struct ScratchTrace {
    std::string path;

    explicit ScratchTrace(const std::string& contents) {
        static int counter = 0;
        path = "tb_replay_selftest_scratch_" + std::to_string(counter++) +
               ".trace";
        std::ofstream out(path);
        out << contents;
    }
    ~ScratchTrace() { std::remove(path.c_str()); }
};

const char* MINIMAL_HEADER =
    "# tensor-boundary-trace v1\n"
    "CONFIG array_dim=16 mac_pipeline_depth=3 rmw_pipeline_depth=3 "
    "tensor_fifo_depth=128 shared_mem_banks=32 num_warps=2\n"
    "ANCHOR real=1 logical=1\n";

std::string with_header(const std::string& body) {
    return std::string(MINIMAL_HEADER) + body;
}

// The writer side of the section 2.2 layout, exactly as the sim's own tile
// staging helpers do it (sim/tests/test_functional.cpp's stage_tile()): put
// logical row r's bytes at isa::tensor_tile_row_addr(base, r).
void stage_tile(std::vector<uint8_t>& memory, uint32_t base,
                const Tile8& logical) {
    for (uint32_t r = 0; r < gpu_sim::TENSOR_ARRAY_DIM; ++r) {
        const uint32_t row_addr = gpu_sim::isa::tensor_tile_row_addr(base, r);
        for (uint32_t c = 0; c < gpu_sim::TENSOR_ARRAY_DIM; ++c) {
            memory[row_addr + c] = static_cast<uint8_t>(logical[r][c]);
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Swizzle handling (spec section 2.2 / 4.6.1)
// ---------------------------------------------------------------------------

TEST_CASE("ReplaySwizzle: reconstruction inverts the sim's own tile staging",
          "[rtl][replay][swizzle]") {
    // A pattern whose every byte identifies its own (row, col), so a permuted
    // read-out cannot accidentally look correct.
    Tile8 pattern{};
    for (int r = 0; r < 16; r++) {
        for (int c = 0; c < 16; c++) {
            pattern[r][c] = static_cast<int8_t>(r * 16 + c);
        }
    }

    // Every distinct swizzle key T = (base >> 8) & 7, at two different 2 KB
    // neighbourhoods so bits above 10:8 are proven not to participate.
    for (uint32_t block : {0u, 4096u}) {
        for (uint32_t t = 0; t < 8; t++) {
            const uint32_t base = block + t * 256u;
            std::vector<uint8_t> memory(block + 8 * 256u + 256u, 0);
            stage_tile(memory, base, pattern);

            Tile8 read_back{};
            for (uint32_t r = 0; r < 16; r++) {
                const uint32_t row_addr =
                    gpu_sim::isa::tensor_tile_row_addr(base, r);
                for (uint32_t c = 0; c < 16; c++) {
                    read_back[r][c] = static_cast<int8_t>(memory[row_addr + c]);
                }
            }
            INFO("base " << base);
            REQUIRE(read_back == pattern);
        }
    }
}

TEST_CASE("ReplaySwizzle: generated tiles round-trip through the staged layout",
          "[rtl][replay][swizzle]") {
    // The property the whole data plane rests on: the tile the replay hands to
    // the oracle is the tile a hardware reader would assemble from the same
    // seeded bytes lying in memory under the section 2.2 layout.
    constexpr uint32_t SEED = 0xA5A5u;
    for (uint32_t base : {0u, 256u, 768u, 1280u, 1792u, 65536u + 1280u}) {
        std::vector<uint8_t> memory(base + 256u, 0);
        for (uint32_t offset = 0; offset < 256u; offset++) {
            memory[base + offset] = generated_byte(SEED, base + offset);
        }
        Tile8 read_back{};
        for (uint32_t r = 0; r < 16; r++) {
            const uint32_t row_addr =
                gpu_sim::isa::tensor_tile_row_addr(base, r);
            for (uint32_t c = 0; c < 16; c++) {
                read_back[r][c] = static_cast<int8_t>(memory[row_addr + c]);
            }
        }
        INFO("base " << base);
        REQUIRE(generated_tile(SEED, base) == read_back);
    }
}

TEST_CASE("ReplaySwizzle: the permutation is a bijection inside the tile",
          "[rtl][replay][swizzle]") {
    // Contiguity and bijectivity are what let the streamer's fixed two-bank-row
    // fill stay unchanged (spec section 2.2). A reconstruction that read
    // outside the tile, or read one chunk twice, would break both.
    for (uint32_t t = 0; t < 8; t++) {
        const uint32_t base = t * 256u;
        std::set<uint32_t> chunks;
        for (uint32_t r = 0; r < 16; r++) {
            const uint32_t addr = gpu_sim::isa::tensor_tile_row_addr(base, r);
            REQUIRE(addr >= base);
            REQUIRE(addr + 16u <= base + 256u);
            REQUIRE((addr - base) % 16u == 0);
            chunks.insert((addr - base) / 16u);
        }
        REQUIRE(chunks.size() == 16u);
    }
}

TEST_CASE("ReplaySwizzle: the layout is genuinely permuted, not linear",
          "[rtl][replay][swizzle]") {
    // A guard against the reconstruction quietly degrading into a plain
    // row-major read: for every non-zero key at least one row must move.
    for (uint32_t t = 1; t < 8; t++) {
        const uint32_t base = t * 256u;
        bool moved = false;
        for (uint32_t r = 0; r < 16; r++) {
            if (gpu_sim::isa::tensor_tile_row_addr(base, r) != base + r * 16u) {
                moved = true;
            }
        }
        INFO("swizzle key " << t);
        REQUIRE(moved);
    }
    // Key 0 is the identity, which is why an unswizzled harness passes the
    // first tile of a kernel and fails the second.
    for (uint32_t r = 0; r < 16; r++) {
        REQUIRE(gpu_sim::isa::tensor_tile_row_addr(0, r) == r * 16u);
    }
}

TEST_CASE("ReplayOperands: generated bytes are address-keyed and stable",
          "[rtl][replay][operands]") {
    // Address-keying is the property that makes DUT stimulus and oracle input
    // agree without coordination -- including where two TMMAs read the same
    // base at different times.
    REQUIRE(generated_byte(7, 0x1234) == generated_byte(7, 0x1234));
    REQUIRE(generated_tile(7, 1280) == generated_tile(7, 1280));
    // Different seeds must give different streams, or --seed would be inert.
    bool differs = false;
    for (uint32_t addr = 0; addr < 256; addr++) {
        if (generated_byte(1, addr) != generated_byte(2, addr)) {
            differs = true;
        }
    }
    REQUIRE(differs);
}

// ---------------------------------------------------------------------------
// Time base (logical <-> real under the recorded freeze pattern)
// ---------------------------------------------------------------------------

TEST_CASE("ReplayTimeBase: with no stalls logical and real advance together",
          "[rtl][replay][timebase]") {
    ReplayTimeBase timebase(1, 1, {});
    REQUIRE(timebase.real_of(1) == 1);
    REQUIRE(timebase.real_of(50) == 50);
    REQUIRE_FALSE(timebase.frozen(50));
}

TEST_CASE("ReplayTimeBase: each stall inserts exactly one real cycle",
          "[rtl][replay][timebase]") {
    // Real cycles 5 and 6 frozen: logical 5 runs at real 7, and every later
    // logical cycle keeps the +2 skew.
    ReplayTimeBase timebase(1, 1, {5, 6});
    REQUIRE(timebase.real_of(4) == 4);
    REQUIRE(timebase.real_of(5) == 7);
    REQUIRE(timebase.real_of(6) == 8);
    REQUIRE(timebase.frozen(5));
    REQUIRE(timebase.frozen(6));
    REQUIRE_FALSE(timebase.frozen(7));
}

TEST_CASE("ReplayTimeBase: the map is monotone and never lands on a freeze",
          "[rtl][replay][timebase]") {
    std::vector<uint64_t> stalls;
    for (uint64_t c = 3; c < 400; c += 7) {
        stalls.push_back(c);
        stalls.push_back(c + 1);
    }
    ReplayTimeBase timebase(1, 1, stalls);
    uint64_t previous = 0;
    for (uint64_t logical = 1; logical < 200; logical++) {
        const uint64_t real = timebase.real_of(logical);
        REQUIRE(real > previous);
        REQUIRE_FALSE(timebase.frozen(real));
        previous = real;
    }
}

TEST_CASE("ReplayTimeBase: an anchor on a frozen cycle is rejected",
          "[rtl][replay][timebase]") {
    REQUIRE_THROWS_AS(ReplayTimeBase(4, 1, {4}), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Trace parsing (schema section 4, strict)
// ---------------------------------------------------------------------------

TEST_CASE("ReplayTraceParser: the committed golden dump parses",
          "[rtl][replay][parser]") {
    const BoundaryTrace trace = parse_boundary_trace(TENSOR_BOUNDARY_GOLDEN_PATH);
    REQUIRE(trace.config.array_dim == 16);
    REQUIRE(trace.config.mac_pipeline_depth == 3);
    REQUIRE(trace.config.rmw_pipeline_depth == 3);
    REQUIRE(trace.config.shared_mem_banks == 32);
    REQUIRE(trace.config.array_in_stage == kTensorArrayInStage);
    REQUIRE(trace.config.sum_pipeline_depth == kTensorSumPipelineDepth);
    REQUIRE(trace.config.array_latency() == 6);
    REQUIRE(trace.config.tmma_completion_offset() == 25);
    REQUIRE(trace.config.row_bytes() == 128);
    REQUIRE(trace.anchor_real == 1);
    REQUIRE(trace.anchor_logical == 1);
    REQUIRE_FALSE(trace.op_accepts.empty());
    REQUIRE_FALSE(trace.tmem_writes.empty());
    REQUIRE(trace.completions.size() == trace.op_accepts.size());
}

TEST_CASE("ReplayTraceParser: the golden dump resolves into a legal schedule",
          "[rtl][replay][parser]") {
    // build_replay_ops() re-derives every window from CONFIG and cross-checks
    // it against the trace's own records, so this also pins the derivation
    // against a dump the sim committed as a golden.
    const BoundaryTrace trace = parse_boundary_trace(TENSOR_BOUNDARY_GOLDEN_PATH);
    const std::vector<ReplayOp> ops = build_replay_ops(trace, 0x1234u, 0);
    REQUIRE_FALSE(ops.empty());
    for (const ReplayOp& op : ops) {
        if (op.type != TraceOpType::TMMA) {
            REQUIRE(op.writes.empty());
            continue;
        }
        REQUIRE(op.writes.size() == trace.config.array_dim);
        REQUIRE(op.tmma_start + trace.config.tmma_completion_offset() ==
                op.completion_cycle);
        // The last accumulate write lands on the completion cycle, and the
        // array committed that row rmw_pipeline_depth cycles earlier.
        REQUIRE(op.writes.back().cycle == op.completion_cycle);
        REQUIRE(op.writes.back().last);
        REQUIRE(op.writes.front().cycle ==
                op.tmma_start + 1 + trace.config.array_latency() +
                    trace.config.rmw_pipeline_depth);
    }
}

TEST_CASE("ReplayTraceParser: --max-records truncates the op list",
          "[rtl][replay][parser]") {
    const BoundaryTrace trace = parse_boundary_trace(TENSOR_BOUNDARY_GOLDEN_PATH);
    const std::vector<ReplayOp> full = build_replay_ops(trace, 0, 0);
    const std::vector<ReplayOp> clipped = build_replay_ops(trace, 0, 2);
    REQUIRE(clipped.size() == 2u);
    REQUIRE(clipped.size() < full.size());
    // Truncation is a prefix, so the surviving ops keep the schedule they had.
    REQUIRE(clipped[0].completion_cycle == full[0].completion_cycle);
    REQUIRE(clipped[1].completion_cycle == full[1].completion_cycle);
}

TEST_CASE("ReplayTraceParser: an unknown record type is a hard error",
          "[rtl][replay][parser]") {
    ScratchTrace trace(with_header("SOMETHING_NEW 5 0\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(trace.path), TraceParseError);
}

TEST_CASE("ReplayTraceParser: a wrong field count is a hard error",
          "[rtl][replay][parser]") {
    ScratchTrace short_op(with_header("OP_ACCEPT 5 TMMA 0 68 0 256\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(short_op.path), TraceParseError);
    ScratchTrace long_write(with_header("TMEM_WRITE 5 68 0 0 1\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(long_write.path), TraceParseError);
}

TEST_CASE("ReplayTraceParser: malformed field values are hard errors",
          "[rtl][replay][parser]") {
    ScratchTrace bad_type(with_header("OP_ACCEPT 5 TVDOT 0 68 0 256 512\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(bad_type.path), TraceParseError);
    ScratchTrace bad_bool(with_header("TMEM_WRITE 5 68 2 0\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(bad_bool.path), TraceParseError);
    ScratchTrace bad_number(with_header("COMPLETION 5x 0 TMMA\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(bad_number.path), TraceParseError);
    ScratchTrace bad_kind(with_header("SMEM_EVENT 5 prefetch 0 0 0\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(bad_kind.path), TraceParseError);
}

TEST_CASE("ReplayTraceParser: a missing or wrong header is a hard error",
          "[rtl][replay][parser]") {
    ScratchTrace no_banner("CONFIG array_dim=16\n");
    REQUIRE_THROWS_AS(parse_boundary_trace(no_banner.path), TraceParseError);
    ScratchTrace future_version("# tensor-boundary-trace v2\n");
    REQUIRE_THROWS_AS(parse_boundary_trace(future_version.path),
                      TraceParseError);
    ScratchTrace reordered_config(
        "# tensor-boundary-trace v1\n"
        "CONFIG mac_pipeline_depth=3 array_dim=16 rmw_pipeline_depth=3 "
        "tensor_fifo_depth=128 shared_mem_banks=32 num_warps=2\n"
        "ANCHOR real=1 logical=1\n");
    REQUIRE_THROWS_AS(parse_boundary_trace(reordered_config.path),
                      TraceParseError);
    ScratchTrace header_only(MINIMAL_HEADER);
    REQUIRE_NOTHROW(parse_boundary_trace(header_only.path));
}

TEST_CASE("ReplayTraceParser: a backwards cycle field is a hard error",
          "[rtl][replay][parser]") {
    ScratchTrace rewind(with_header("TMEM_WRITE 20 68 0 0\n"
                                    "TMEM_WRITE 19 69 0 0\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(rewind.path), TraceParseError);
    ScratchTrace stall_rewind(with_header("STALL 20\n"
                                          "STALL 20\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(stall_rewind.path), TraceParseError);
}

TEST_CASE("ReplayTraceParser: SMEM_EVENT field applicability is enforced",
          "[rtl][replay][parser]") {
    ScratchTrace both_set(with_header("SMEM_EVENT 5 read 1 1 128\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(both_set.path), TraceParseError);
    ScratchTrace neither_set(with_header("SMEM_EVENT 5 read 0 0 128\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(neither_set.path), TraceParseError);
    ScratchTrace grant_with_base(with_header("SMEM_EVENT 5 acquire 0 0 128\n"));
    REQUIRE_THROWS_AS(parse_boundary_trace(grant_with_base.path),
                      TraceParseError);
}

TEST_CASE("ReplaySchedule: an out-of-FIFO-order completion is rejected",
          "[rtl][replay][parser]") {
    // Per-warp in-order completion through the FIFO head is what makes the Nth
    // OP_ACCEPT the Nth COMPLETION; a capture that broke it would silently
    // mis-bind operands to schedules, so the pairing is checked, not assumed.
    ScratchTrace swapped(
        with_header("OP_ACCEPT 5 TMEMZ 0 100 0 0 0\n"
                    "OP_ACCEPT 6 TMEMZ 1 101 0 0 0\n"
                    "TMEM_OVW 20 100\n"
                    "TMEM_OVW 21 101\n"
                    "COMPLETION 20 1 TMEMZ\n"
                    "COMPLETION 21 0 TMEMZ\n"));
    const BoundaryTrace trace = parse_boundary_trace(swapped.path);
    REQUIRE_THROWS_AS(build_replay_ops(trace, 0, 0), TraceParseError);
}

TEST_CASE("ReplaySchedule: a mismatched TMEM_WRITE window is rejected",
          "[rtl][replay][parser]") {
    std::ostringstream body;
    body << "OP_ACCEPT 5 TMMA 0 64 0 256 512\n";
    // A complete-looking 16-write window with one row wrong: the derivation
    // must not accept it just because the count matches.
    for (uint32_t k = 0; k < 16; k++) {
        body << "TMEM_WRITE " << (60 + k) << " " << (64 + k + (k == 7 ? 1 : 0))
             << " 0 " << (k == 15 ? 1 : 0) << "\n";
    }
    body << "COMPLETION 75 0 TMMA\n";
    ScratchTrace bad_window(with_header(body.str()));
    const BoundaryTrace trace = parse_boundary_trace(bad_window.path);
    REQUIRE_THROWS_AS(build_replay_ops(trace, 0, 0), TraceParseError);
}
