// Benchmark/correctness harness for gemv_ragged_kernel.c -- the warp-divergence
// demonstration workload (project-plans/gently-forking-fjord.md Phase 6). Unlike
// gemv_cc_bench.cpp (tensor-core, `rows` always a multiple of 32), this kernel
// assigns one row per LANE (`blockIdx.x*32 + threadIdx.x`) via a plain lw/sw dot
// product and early-returns lanes whose row index is out of range -- the classic
// CUDA bounds-guard idiom the pre-divergence kernel_cc uniformity contract
// forbade. With `rows` not a multiple of 32, the guard branch genuinely diverges
// in the last warp, so this bench doubles as the counter-assertion vehicle for
// the warp-divergence observability stats (Stats::divergent_branches et al.,
// UNTESTED.md "Warp-divergence observability counters (phase 5)").
//
// Two scenarios run back to back in one binary:
//   - RAGGED (rows=100, 4 warps => 128 lanes): the last warp splits 4 active /
//     28 early-returning lanes -- a real divergent branch. Asserts output
//     correctness for rows 0..99, that memory beyond row 99's output slot is
//     untouched (sentinel-fill), that divergence counters fired, and that the
//     run completes with zero panics.
//   - UNIFORM (rows=128, 4 warps => 128 lanes): rows is an exact multiple of
//     the lane count, so the guard is uniformly not-taken everywhere --
//     data-dependent divergence, same binary, zero hardware divergence.
//     Asserts divergent_branches == 0.
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"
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

constexpr uint32_t kNumWarps = 4;
constexpr uint32_t kLanesPerWarp = 32;
constexpr uint32_t kNumLanes = kNumWarps * kLanesPerWarp;  // 128
constexpr uint32_t kCols = 256;
constexpr uint32_t kColWords = kCols / 4;  // 64 packed int8x4 words per row
constexpr uint32_t kSentinel = 0xDEADBEEFu;

constexpr uint32_t kMatrixBase = 0x00002000;

struct Options {
    uint64_t max_cycles = 200000;
    bool json_output = false;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path = "";
    std::string trace_file_path = "";
};

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [--max-cycles=<N>] [--memory-backend=<fixed|dramsim3>]\n"
              << "         [--dramsim3-config-path=<file.ini>] [--trace-file=<path>] [--json]\n";
}

uint64_t parse_u64(const std::string& value, const std::string& name) {
    try {
        return std::stoull(value, nullptr, 0);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid value for " + name + ": " + value);
    }
}

Options parse_options(int argc, char* argv[]) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        }
        if (arg.rfind("--max-cycles=", 0) == 0) {
            options.max_cycles = parse_u64(arg.substr(13), "max-cycles");
            continue;
        }
        if (arg == "--json") {
            options.json_output = true;
            continue;
        }
        if (arg.rfind("--memory-backend=", 0) == 0) {
            options.memory_backend = arg.substr(17);
            continue;
        }
        if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            options.dramsim3_config_path = arg.substr(23);
            continue;
        }
        if (arg.rfind("--trace-file=", 0) == 0) {
            options.trace_file_path = arg.substr(13);
            continue;
        }
        throw std::invalid_argument("unknown argument: " + arg);
    }
    return options;
}

int8_t make_matrix_value(uint32_t row, uint32_t col) {
    const uint32_t value = (row * 11u + col * 7u + 5u) % 21u;
    return static_cast<int8_t>(static_cast<int32_t>(value) - 10);
}

int8_t make_vector_value(uint32_t index) {
    const uint32_t value = (index * 13u + 3u) % 17u;
    return static_cast<int8_t>(static_cast<int32_t>(value) - 8);
}

uint32_t pack_int8x4(int8_t v0, int8_t v1, int8_t v2, int8_t v3) {
    return static_cast<uint32_t>(static_cast<uint8_t>(v0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24);
}

struct GemvCase {
    std::vector<int8_t> matrix;    // row-major, rows * kCols
    std::vector<int8_t> vector;    // kCols
    std::vector<int32_t> reference;  // rows
};

// Plain row-major GEMV reference: y[row] = sum_col matrix[row][col] * vector[col].
// Unlike gemv_cc_bench's build_case (which packs W^T into tensor-core tiles),
// this matches gemv_ragged_kernel.c's addressing directly: no transposition.
GemvCase build_case(uint32_t rows) {
    GemvCase test_case;
    test_case.matrix.resize(static_cast<size_t>(rows) * kCols);
    test_case.vector.resize(kCols);
    test_case.reference.assign(rows, 0);

    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t col = 0; col < kCols; ++col) {
            test_case.matrix[static_cast<size_t>(row) * kCols + col] = make_matrix_value(row, col);
        }
    }
    for (uint32_t col = 0; col < kCols; ++col) {
        test_case.vector[col] = make_vector_value(col);
    }
    for (uint32_t row = 0; row < rows; ++row) {
        int32_t accum = 0;
        for (uint32_t col = 0; col < kCols; ++col) {
            accum += static_cast<int32_t>(test_case.matrix[static_cast<size_t>(row) * kCols + col]) *
                     static_cast<int32_t>(test_case.vector[col]);
        }
        test_case.reference[row] = accum;
    }
    return test_case;
}

// Row-major packing that matches gemv_ragged_kernel.c's addressing exactly
// (row_base = mat_base + row*kCols; word w at row_base + w*4) -- a flat byte
// copy grouped into words, no transposition (unlike the tensor-core port's
// W^T tiling in gemv_cc_bench.cpp).
void load_matrix(const std::vector<int8_t>& matrix, uint32_t rows, uint32_t matrix_base,
                 FlatMemory& memory) {
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t row_base = matrix_base + row * kCols;
        for (uint32_t w = 0; w < kColWords; ++w) {
            const uint32_t col = w * 4;
            const uint32_t packed = pack_int8x4(
                matrix[static_cast<size_t>(row) * kCols + col + 0],
                matrix[static_cast<size_t>(row) * kCols + col + 1],
                matrix[static_cast<size_t>(row) * kCols + col + 2],
                matrix[static_cast<size_t>(row) * kCols + col + 3]);
            memory.write32(row_base + col, packed);
        }
    }
}

void load_vector(const std::vector<int8_t>& vector, uint32_t vector_base, FlatMemory& memory) {
    for (uint32_t w = 0; w < kColWords; ++w) {
        const uint32_t col = w * 4;
        const uint32_t packed = pack_int8x4(
            vector[col + 0], vector[col + 1], vector[col + 2], vector[col + 3]);
        memory.write32(vector_base + col, packed);
    }
}

bool all_warps_inactive(const FunctionalModel& model, uint32_t num_warps) {
    for (uint32_t warp = 0; warp < num_warps; ++warp) {
        if (model.is_warp_active(warp)) {
            return false;
        }
    }
    return true;
}

// One scenario: `rows` real output rows out of `kNumLanes` total lanes,
// output sentinel-filled across all kNumLanes slots up front so any store
// past row `rows` (there should be none) is caught. `expect_divergence`
// selects which shape of the divergence-counter assertion applies.
struct ScenarioResult {
    bool ok = false;
    uint64_t cycles = 0;
    Stats stats{};
};

ScenarioResult run_scenario(const char* name, const Options& options, uint32_t rows,
                            bool expect_divergence) {
    ScenarioResult result;
    bool ok = true;

    const uint32_t matrix_bytes = rows * kCols;
    const uint32_t vector_base = (kMatrixBase + matrix_bytes + 0xFFFu) & ~0xFFFu;
    const uint32_t output_base = (vector_base + kCols + 0xFFFu) & ~0xFFFu;

    SimConfig config;
    config.num_warps = kNumWarps;
    config.memory_backend = options.memory_backend;
    config.dramsim3_config_path = options.dramsim3_config_path;
    config.kernel_args[0] = kMatrixBase;
    config.kernel_args[1] = vector_base;
    config.kernel_args[2] = output_base;
    config.kernel_args[3] = rows;
    config.validate();

    FunctionalModel model(config);
    config.start_pc = load_program(model, GEMV_RAGGED_CC_KERNEL_ELF);

    const GemvCase test_case = build_case(rows);
    load_matrix(test_case.matrix, rows, kMatrixBase, model.memory());
    load_vector(test_case.vector, vector_base, model.memory());

    // Sentinel-fill every lane's output slot (0..kNumLanes) up front: rows
    // 0..rows-1 get overwritten by the kernel, rows rows..kNumLanes-1 must
    // NOT be touched by an early-returning lane.
    for (uint32_t lane = 0; lane < kNumLanes; ++lane) {
        model.memory().write32(output_base + lane * sizeof(uint32_t), kSentinel);
    }

    model.init_kernel(config);

    Stats stats;
    TimingTraceOptions trace_options{options.trace_file_path};
    TimingModel timing(config, model, stats, trace_options);
    timing.run(options.max_cycles);

    if (!all_warps_inactive(model, config.num_warps)) {
        std::cerr << "[" << name << "] kernel did not complete within " << options.max_cycles
                  << " cycles\n";
        ok = false;
    }
    if (model.is_panicked()) {
        std::cerr << "[" << name << "] kernel panicked at pc=0x" << std::hex << model.panic_pc()
                  << " cause=" << std::dec << model.panic_cause() << "\n";
        ok = false;
    }

    // (a) rows 0..rows-1 match the reference dot product.
    uint32_t mismatch_count = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t addr = output_base + row * sizeof(uint32_t);
        const int32_t observed = static_cast<int32_t>(model.memory().read32(addr));
        const int32_t expected = test_case.reference[row];
        if (observed != expected) {
            if (mismatch_count < 8) {
                std::cerr << "[" << name << "] mismatch at row " << row << ": expected " << expected
                          << ", observed " << observed << "\n";
            }
            ++mismatch_count;
        }
    }
    if (mismatch_count != 0) {
        std::cerr << "[" << name << "] total output mismatches: " << mismatch_count << "\n";
        ok = false;
    }

    // (b) rows rows..kNumLanes-1 (the early-returning lanes) never stored --
    // their output slots must still read the sentinel.
    uint32_t sentinel_violations = 0;
    for (uint32_t row = rows; row < kNumLanes; ++row) {
        const uint32_t addr = output_base + row * sizeof(uint32_t);
        const uint32_t observed = model.memory().read32(addr);
        if (observed != kSentinel) {
            if (sentinel_violations < 8) {
                std::cerr << "[" << name << "] row " << row
                          << " output was written by an early-returning lane: expected sentinel 0x"
                          << std::hex << kSentinel << ", observed 0x" << observed << std::dec << "\n";
            }
            ++sentinel_violations;
        }
    }
    if (sentinel_violations != 0) {
        std::cerr << "[" << name << "] total sentinel violations: " << sentinel_violations << "\n";
        ok = false;
    }

    // (c) divergence counters (spec sec 2.6; Stats fields documented in
    // resources/trace_and_perf_counters.md Warp Divergence).
    if (expect_divergence) {
        if (stats.divergent_branches < 1) {
            std::cerr << "[" << name << "] expected divergent_branches >= 1, got "
                      << stats.divergent_branches << "\n";
            ok = false;
        }
        if (stats.join_switches < 1) {
            std::cerr << "[" << name << "] expected join_switches >= 1, got " << stats.join_switches
                      << "\n";
            ok = false;
        }
        if (stats.join_merges < 1) {
            std::cerr << "[" << name << "] expected join_merges >= 1, got " << stats.join_merges << "\n";
            ok = false;
        }
        if (stats.divergence_stack_peak < 1) {
            std::cerr << "[" << name << "] expected divergence_stack_peak >= 1, got "
                      << stats.divergence_stack_peak << "\n";
            ok = false;
        }
    } else {
        if (stats.divergent_branches != 0) {
            std::cerr << "[" << name << "] expected divergent_branches == 0 (uniform shape), got "
                      << stats.divergent_branches << "\n";
            ok = false;
        }
    }

    std::cout << "[" << name << "] rows=" << rows << " lanes=" << kNumLanes
              << " cycles=" << timing.cycle_count()
              << " divergent_branches=" << stats.divergent_branches
              << " join_switches=" << stats.join_switches
              << " join_merges=" << stats.join_merges
              << " join_nops=" << stats.join_nops
              << " setrpc_issued=" << stats.setrpc_issued
              << " divergence_stack_peak=" << stats.divergence_stack_peak
              << " -- " << (ok ? "OK" : "FAILED") << "\n";

    result.ok = ok;
    result.cycles = timing.cycle_count();
    result.stats = stats;
    return result;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);

        // RAGGED: rows=100 over 4 warps (128 lanes). The last warp (lanes
        // 96-127) splits 4 active (rows 96-99) / 28 early-returning (rows
        // 100-127) -- a genuinely divergent guard branch.
        const ScenarioResult ragged = run_scenario("ragged rows=100", options, /*rows=*/100,
                                                   /*expect_divergence=*/true);

        // UNIFORM: rows=128 over 4 warps (128 lanes) -- exact multiple of the
        // lane count, so the SAME guard branch is uniformly not-taken
        // everywhere. Same binary, data-dependent (zero) divergence.
        const ScenarioResult uniform = run_scenario("uniform rows=128", options, /*rows=*/128,
                                                     /*expect_divergence=*/false);

        const bool ok = ragged.ok && uniform.ok;

        if (options.json_output) {
            std::ostringstream ss;
            ss << "{\n"
               << "  \"benchmark\": \"gemv_ragged_cc\",\n"
               << "  \"ragged_ok\": " << (ragged.ok ? "true" : "false") << ",\n"
               << "  \"ragged_cycles\": " << ragged.cycles << ",\n"
               << "  \"ragged_divergent_branches\": " << ragged.stats.divergent_branches << ",\n"
               << "  \"ragged_join_switches\": " << ragged.stats.join_switches << ",\n"
               << "  \"ragged_join_merges\": " << ragged.stats.join_merges << ",\n"
               << "  \"ragged_divergence_stack_peak\": " << ragged.stats.divergence_stack_peak << ",\n"
               << "  \"uniform_ok\": " << (uniform.ok ? "true" : "false") << ",\n"
               << "  \"uniform_cycles\": " << uniform.cycles << ",\n"
               << "  \"uniform_divergent_branches\": " << uniform.stats.divergent_branches << "\n"
               << "}\n";
            std::cout << ss.str();
        }

        return ok ? 0 : 4;
    } catch (const std::exception& e) {
        std::cerr << "gemv_ragged_cc_bench error: " << e.what() << "\n";
        return 1;
    }
}
