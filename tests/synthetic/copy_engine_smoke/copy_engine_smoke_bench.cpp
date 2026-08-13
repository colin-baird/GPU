// copy_engine_smoke: end-to-end validation of the asynchronous global->SMEM
// copy engine through the full simulator (functional model + timing model).
//
// The kernel (copy_engine_smoke_kernel.S) runs the canonical software
// contract of spec sec 5.7:
//     CPSHAPE -> CPASYNC (LINEAR) -> CPSHAPE -> CPASYNC (TILE)
//             -> CPWAIT 0 -> BARRIER -> SHLD readback -> global store
// and this host checks the published bytes against an INDEPENDENT
// reconstruction of both destination layouts:
//
//   * LINEAR (spec sec 2.7.2): row r, byte j lands at D + r*L + j. With
//     S == L the source is contiguous, so the destination region is
//     byte-identical to source[0..R*L).
//   * TILE (spec sec 2.7.2, swizzle per sec 2.2): the plain row-major grouped
//     address followed by the self-keyed intra-tile XOR
//     `d ^= (d >> 4) & 0x70`. Recomputed here from the spec formula rather
//     than by calling isa::copy_tile_dest_addr(), so a change to the shipping
//     helper has to break this test instead of silently agreeing with itself.
//
// The TILE address math therefore exists in more than one place (this file's
// reference, isa::copy_tile_dest_addr(), and the functional model's walk
// through it). isa.h claims that single definition "cannot drift"; this bench
// is what ENFORCES the claim, by asserting the two independent statements agree
// on every (row, col) of the descriptor extent -- see check_tile_addr_agreement()
// below -- in addition to validating the copied bytes end to end.
//
// It also checks the engine's own counters (spec Appendix B.3): one
// completion per descriptor per warp, R rows written per descriptor, and the
// exact covering-line count derived from the descriptor geometry.

#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include "../../common/copy_boundary_capture.h"
#include "../../common/issue_boundary_capture.h"

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gpu_sim;

namespace {

// Global source: 128-B aligned, 256 B, far above the program text.
constexpr uint32_t kSrcBase = 0x00004000;
constexpr uint32_t kSrcBytes = 256;
// Scratchpad destinations. The TILE destination must be 256-B tile-slot
// aligned (spec sec 2.7.2 legality); the LINEAR one only word-aligned.
constexpr uint32_t kLinearDest = 0x0000;
constexpr uint32_t kTileDest = 0x0400;
// Global output: 512 B (256 LINEAR readback + 256 TILE readback).
constexpr uint32_t kOutBase = 0x00008000;

// Descriptor geometry, mirrored from the kernel's packed shape words.
constexpr uint32_t kLinearRows = 4;
constexpr uint32_t kLinearRowBytes = 64;
constexpr uint32_t kLinearStride = 64;
constexpr uint32_t kTileRows = 16;
constexpr uint32_t kTileRowBytes = 16;
constexpr uint32_t kTileStride = 16;

// Covering aligned line reads for one descriptor (spec sec 4.6.2):
// sum over rows of ceil((offset_in_line + L) / line_size).
uint64_t covering_lines(uint32_t src_base, uint32_t stride, uint32_t rows,
                        uint32_t row_bytes, uint32_t line_size) {
    uint64_t total = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t offset = (src_base + r * stride) % line_size;
        total += (offset + row_bytes + line_size - 1) / line_size;
    }
    return total;
}

struct Options {
    uint32_t num_warps = 1;
    uint32_t memory_latency = SimConfig{}.external_memory_latency_cycles;
    uint64_t max_cycles = 200000;
    bool json_output = false;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path = "";
    std::string trace_file_path = "";
};

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [--num-warps=<1-" << MAX_WARPS << ">] [--memory-latency=<cycles>]\n"
              << "         [--max-cycles=<N>] [--memory-backend=<fixed|dramsim3>]\n"
              << "         [--dramsim3-config-path=<file.ini>] [--trace-file=<path>] [--json]\n";
}

uint32_t parse_u32(const std::string& v, const std::string& n) {
    try { return static_cast<uint32_t>(std::stoul(v, nullptr, 0)); }
    catch (const std::exception&) { throw std::invalid_argument("invalid " + n + ": " + v); }
}
uint64_t parse_u64(const std::string& v, const std::string& n) {
    try { return std::stoull(v, nullptr, 0); }
    catch (const std::exception&) { throw std::invalid_argument("invalid " + n + ": " + v); }
}

Options parse_options(int argc, char* argv[]) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help") { print_usage(argv[0]); std::exit(0); }
        if (a.rfind("--num-warps=", 0) == 0)         { opts.num_warps = parse_u32(a.substr(12), "num-warps"); continue; }
        if (a.rfind("--memory-latency=", 0) == 0)    { opts.memory_latency = parse_u32(a.substr(17), "memory-latency"); continue; }
        if (a.rfind("--max-cycles=", 0) == 0)        { opts.max_cycles = parse_u64(a.substr(13), "max-cycles"); continue; }
        if (a == "--json")                            { opts.json_output = true; continue; }
        if (a.rfind("--memory-backend=", 0) == 0)    { opts.memory_backend = a.substr(17); continue; }
        if (a.rfind("--dramsim3-config-path=", 0) == 0) { opts.dramsim3_config_path = a.substr(23); continue; }
        if (a.rfind("--trace-file=", 0) == 0)        { opts.trace_file_path = a.substr(13); continue; }
        throw std::invalid_argument("unknown argument: " + a);
    }
    return opts;
}

bool all_warps_inactive(const FunctionalModel& m, uint32_t n) {
    for (uint32_t w = 0; w < n; ++w) if (m.is_warp_active(w)) return false;
    return true;
}

// Deterministic, byte-distinguishable source pattern.
uint8_t source_byte(uint32_t i) {
    return static_cast<uint8_t>((i * 7u + 0x31u) & 0xFFu);
}

void seed_memory(FlatMemory& mem) {
    for (uint32_t i = 0; i < kSrcBytes; ++i) {
        mem.write8(kSrcBase + i, source_byte(i));
    }
    for (uint32_t i = 0; i < 512; ++i) {
        mem.write8(kOutBase + i, 0);
    }
}

// The expected LINEAR destination image: row r byte j -> D + r*L + j. With
// S == L that is a straight copy of source[0 .. R*L).
std::vector<uint8_t> expected_linear() {
    std::vector<uint8_t> out(kLinearRows * kLinearRowBytes, 0);
    for (uint32_t r = 0; r < kLinearRows; ++r) {
        for (uint32_t j = 0; j < kLinearRowBytes; ++j) {
            out[r * kLinearRowBytes + j] = source_byte(r * kLinearStride + j);
        }
    }
    return out;
}

// The expected TILE destination image, recomputed straight from spec sec
// 2.7.2's closed form (NOT via isa::copy_tile_dest_addr):
//     d = D + (r >> 4)*(L/16)*256 + (j >> 4)*256 + ((r & 15) << 4) + (j & 15)
//     d ^= (d >> 4) & 0x70
// Note the XOR is applied to the FULL address, destination base included --
// that is what makes the swizzle SELF-KEYED (spec sec 2.2): for a 256-B
// tile-slot-aligned base, `(d >> 4) & 0x70` is the constant `(D >> 8) & 7`
// shifted up by 4, i.e. the tile's slot index within its group. Dropping the
// base would compute a different (wrong) permutation for every slot but the
// zeroth -- kTileDest is deliberately 0x400 (slot key 4) so that mistake
// cannot pass.
//
// The XOR is a per-tile bijection, so every destination byte is written
// exactly once -- asserted below by the write-coverage check.
uint32_t ref_tile_dest(uint32_t r, uint32_t j) {
    const uint32_t d = kTileDest + (r >> 4) * (kTileRowBytes / 16u) * 256u +
                       (j >> 4) * 256u + ((r & 15u) << 4) + (j & 15u);
    return d ^ ((d >> 4) & 0x70u);
}

std::vector<uint8_t> expected_tile(bool& bijective) {
    const uint32_t span = kTileRows * kTileRowBytes;
    std::vector<uint8_t> out(span, 0);
    std::vector<uint8_t> written(span, 0);
    for (uint32_t r = 0; r < kTileRows; ++r) {
        for (uint32_t j = 0; j < kTileRowBytes; ++j) {
            const uint32_t off = ref_tile_dest(r, j) - kTileDest;
            out[off] = source_byte(r * kTileStride + j);
            written[off]++;
        }
    }
    bijective = true;
    for (uint32_t i = 0; i < span; ++i) {
        if (written[i] != 1) bijective = false;
    }
    return out;
}

// Cross-check: the reference above and the shipping isa::copy_tile_dest_addr()
// must agree on every element of the descriptor extent. isa.h names this
// function as the enforcement of its "single definition ... cannot drift"
// claim, so the two statements of the layout are compared directly here rather
// than only indirectly through the copied bytes (which a compensating pair of
// errors in the walk and the reference could in principle survive).
uint32_t check_tile_addr_agreement() {
    uint32_t mismatches = 0;
    for (uint32_t r = 0; r < kTileRows; ++r) {
        for (uint32_t j = 0; j < kTileRowBytes; ++j) {
            if (isa::copy_tile_dest_addr(kTileDest, kTileRowBytes, r, j) !=
                ref_tile_dest(r, j)) {
                ++mismatches;
            }
        }
    }
    return mismatches;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const Options opts = parse_options(argc, argv);

        SimConfig config;
        config.num_warps = opts.num_warps;
        config.external_memory_latency_cycles = opts.memory_latency;
        config.memory_backend = opts.memory_backend;
        config.dramsim3_config_path = opts.dramsim3_config_path;
        config.kernel_args[0] = kSrcBase;
        config.kernel_args[1] = kLinearDest;
        config.kernel_args[2] = kTileDest;
        config.kernel_args[3] = kOutBase;
        config.validate();

        FunctionalModel model(config);
        config.start_pc = load_program(model, CES_KERNEL_ELF);
        seed_memory(model.memory());
        model.init_kernel(config);

        Stats stats;
        TimingTraceOptions trace_options{opts.trace_file_path};
        // This bench builds its own TimingModel rather than going through
        // run_launch(), so the COPY boundary capture reaches it here. It is the
        // capture's reference workload: one LINEAR and one TILE descriptor per
        // warp, the whole record vocabulary in one short dump.
        apply_copy_boundary_capture(trace_options);
        // The ISSUE/WRITEBACK capture reaches this bench the same way. The
        // kernel mixes ALU, LDST (global + shared), and COPY issue with real
        // gather-buffer writebacks, so one short dump covers the ISSUE record
        // and the LDST writeback tier alongside the COPY stream's reference
        // role.
        apply_issue_boundary_capture(trace_options);
        TimingModel timing(config, model, stats, trace_options);
        timing.run(opts.max_cycles);

        if (!all_warps_inactive(model, config.num_warps)) {
            std::cerr << "Kernel did not complete within " << opts.max_cycles
                      << " cycles\n";
            return 2;
        }
        if (model.is_panicked()) {
            std::cerr << "Kernel panicked at pc=0x" << std::hex << model.panic_pc()
                      << " cause=" << std::dec << model.panic_cause() << "\n";
            return 3;
        }

        // ---- Byte-exactness of both destination layouts -------------------
        bool tile_bijective = false;
        const std::vector<uint8_t> want_linear = expected_linear();
        const std::vector<uint8_t> want_tile = expected_tile(tile_bijective);

        uint32_t linear_mismatches = 0;
        for (uint32_t i = 0; i < want_linear.size(); ++i) {
            if (model.memory().read8(kOutBase + i) != want_linear[i]) {
                ++linear_mismatches;
            }
        }
        uint32_t tile_mismatches = 0;
        for (uint32_t i = 0; i < want_tile.size(); ++i) {
            if (model.memory().read8(kOutBase + 256 + i) != want_tile[i]) {
                ++tile_mismatches;
            }
        }

        // ---- Engine counters (spec Appendix B.3) --------------------------
        const uint64_t warps = opts.num_warps;
        const uint64_t want_descriptors = 2 * warps;
        const uint64_t want_rows = (kLinearRows + kTileRows) * warps;
        const uint64_t want_lines =
            (covering_lines(kSrcBase, kLinearStride, kLinearRows,
                            kLinearRowBytes, config.cache_line_size_bytes) +
             covering_lines(kSrcBase, kTileStride, kTileRows, kTileRowBytes,
                            config.cache_line_size_bytes)) * warps;

        const uint32_t tile_addr_mismatches = check_tile_addr_agreement();

        const bool match_linear = linear_mismatches == 0;
        const bool match_tile = tile_mismatches == 0;
        const bool match_tile_addr = tile_addr_mismatches == 0;
        const bool match_descriptors =
            stats.copy_descriptors_completed == want_descriptors;
        const bool match_rows = stats.copy_rows_written == want_rows;
        const bool match_lines = stats.copy_line_reads == want_lines;
        const bool ok = match_linear && match_tile && match_tile_addr &&
                        tile_bijective && match_descriptors && match_rows &&
                        match_lines;

        if (opts.json_output) {
            std::ostringstream ss;
            stats.report_json(ss, config.num_warps);
            std::string json = ss.str();
            const auto pos = json.rfind('}');
            std::ostringstream extra;
            extra << ",\n  \"benchmark\": \"copy_engine_smoke\""
                  << ",\n  \"expected_descriptors\": " << want_descriptors
                  << ",\n  \"expected_rows\": " << want_rows
                  << ",\n  \"expected_lines\": " << want_lines
                  << ",\n  \"linear_mismatches\": " << linear_mismatches
                  << ",\n  \"tile_mismatches\": " << tile_mismatches
                  << ",\n  \"tile_addr_mismatches\": " << tile_addr_mismatches
                  << ",\n  \"tile_bijective\": " << (tile_bijective ? "true" : "false")
                  << ",\n  \"match_linear\": " << (match_linear ? "true" : "false")
                  << ",\n  \"match_tile\": " << (match_tile ? "true" : "false")
                  << ",\n  \"match_tile_addr\": " << (match_tile_addr ? "true" : "false")
                  << ",\n  \"match_descriptors\": " << (match_descriptors ? "true" : "false")
                  << ",\n  \"match_rows\": " << (match_rows ? "true" : "false")
                  << ",\n  \"match_lines\": " << (match_lines ? "true" : "false");
            json.insert(pos, extra.str());
            std::cout << json;
        } else {
            std::cout << "copy_engine_smoke completed\n";
            std::cout << "  warps: " << opts.num_warps
                      << "  cycles: " << timing.cycle_count() << "\n";
            std::cout << "  LINEAR readback mismatches: " << linear_mismatches
                      << (match_linear ? " OK" : " MISMATCH") << "\n";
            std::cout << "  TILE readback mismatches:   " << tile_mismatches
                      << (match_tile ? " OK" : " MISMATCH")
                      << "  (per-tile bijection: "
                      << (tile_bijective ? "OK" : "BROKEN") << ")\n";
            std::cout << "  TILE address agreement (reference vs "
                         "isa::copy_tile_dest_addr): " << tile_addr_mismatches
                      << " mismatches"
                      << (match_tile_addr ? " OK" : " MISMATCH") << "\n";
            std::cout << "  descriptors completed: " << stats.copy_descriptors_completed
                      << "  (expected " << want_descriptors << ")"
                      << (match_descriptors ? " OK" : " MISMATCH") << "\n";
            std::cout << "  rows written:          " << stats.copy_rows_written
                      << "  (expected " << want_rows << ")"
                      << (match_rows ? " OK" : " MISMATCH") << "\n";
            std::cout << "  line reads:            " << stats.copy_line_reads
                      << "  (expected " << want_lines << ")"
                      << (match_lines ? " OK" : " MISMATCH") << "\n";
            std::cout << "  engine busy/mem-wait cycles: "
                      << stats.copy_engine_busy_cycles << "/"
                      << stats.copy_mem_wait_cycles << "\n";
            std::cout << "  cpwait stall cycles:   " << stats.cpwait_stall_cycles
                      << "  SHST write-port blocked: "
                      << stats.copy_write_port_blocked_shst_cycles << "\n";
        }

        return ok ? 0 : 4;
    } catch (const std::exception& e) {
        std::cerr << "copy_engine_smoke_bench error: " << e.what() << "\n";
        return 1;
    }
}
