// ============================================================================
// resid_add16_cc_bench.cpp — CI bench + verification for the C (kernel_cc)
// `resid_add16` kernel (Phase 3 of project-plans/precious-tumbling-melody.md).
// Synthetic, weights-free, always-run: deterministic int16 carry + int8 delta,
// valid (M16h, M16a, s16) constants, verified element-exact against a C++
// golden mirroring the `static16` branch of tools/gpt2_model.py `fixed_forward`
// (`_resid_manifest` static16): two rescales shifted SEPARATELY, summed in
// int32, sat16. Also reports runtime divergence (expect 0).
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include "../common/gpt2_stage_goldens.h"
#include "../common/launch_sequencer.h"
#include "resid_add16_params.h"

#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef RESID_ADD16_ELF
#define RESID_ADD16_ELF "resid_add16_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_T1_ELF
#define RESID_ADD16_T1_ELF "resid_add16_t1_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_B2_ELF
#define RESID_ADD16_B2_ELF "resid_add16_b2_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_B4_ELF
#define RESID_ADD16_B4_ELF "resid_add16_b4_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_B8_ELF
#define RESID_ADD16_B8_ELF "resid_add16_b8_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_B16_ELF
#define RESID_ADD16_B16_ELF "resid_add16_b16_cc_kernel.elf"
#endif

using namespace gpu_sim;

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitMismatch = 4;

constexpr uint32_t kRows = RA_ROWS;   // 64
constexpr uint32_t kCols = RA_COLS;   // 768

constexpr uint32_t kHBase = 0x00100000u;   // int16 [64][768]
constexpr uint32_t kDeltaBase = 0x00120000u;  // int8 [64][768]
constexpr uint32_t kOutBase = 0x00140000u;   // int16 [64][768]

// The resid-add16 golden math lives in the shared header
// tests/common/gpt2_stage_goldens.h — one copy for all the GPT-2 benches. This
// bench uses gpt2_golden::resid_add16_elem.
uint32_t mix(uint32_t h) {
    h ^= h >> 15; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}

// Row-count variants: each entry is a DEFINES rebuild of the same kernel source
// with RA_ROWS pinned to `rows`. `--rows N` selects one (--t1 is the legacy
// alias for `--rows 1`); B in {2,4,8,16} are the batched-decode stream counts of
// project-plans/widely-weaving-wren.md.
struct RowVariant {
    uint32_t rows;
    const char* elf;
};

constexpr RowVariant kRowVariants[] = {
    {1u, RESID_ADD16_T1_ELF},   {2u, RESID_ADD16_B2_ELF},
    {4u, RESID_ADD16_B4_ELF},   {8u, RESID_ADD16_B8_ELF},
    {16u, RESID_ADD16_B16_ELF}, {kRows, RESID_ADD16_ELF},
};

const char* elf_for_rows(uint32_t rows) {
    std::string supported;
    for (const RowVariant& variant : kRowVariants) {
        if (variant.rows == rows) {
            return variant.elf;
        }
        supported += (supported.empty() ? "" : ", ") + std::to_string(variant.rows);
    }
    throw std::invalid_argument("no ELF built for --rows " + std::to_string(rows) +
                                " (supported: " + supported + ")");
}

struct Options {
    uint32_t num_warps = MAX_WARPS;
    uint64_t max_cycles = 5'000'000;
    uint32_t rows = kRows;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
};

Options parse_options(int argc, char* argv[]) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cerr << "Usage: " << argv[0]
                      << " [--num-warps=N] [--max-cycles=N] [--rows N] [--t1] [--json]\n"
                      << "         [--memory-backend=<fixed|dramsim3>] [--dramsim3-config-path=<file>]\n";
            std::exit(0);
        } else if (arg == "--json") {
            /* accepted + ignored */
        } else if (arg == "--t1") {
            o.rows = 1u;   /* legacy alias for --rows 1 */
        } else if (arg == "--rows") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("--rows requires a value");
            }
            o.rows = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (arg.rfind("--rows=", 0) == 0) {
            o.rows = static_cast<uint32_t>(std::stoul(arg.substr(7), nullptr, 0));
        } else if (arg.rfind("--num-warps=", 0) == 0) {
            o.num_warps = static_cast<uint32_t>(std::stoul(arg.substr(12), nullptr, 0));
        } else if (arg.rfind("--max-cycles=", 0) == 0) {
            o.max_cycles = std::stoull(arg.substr(13), nullptr, 0);
        } else if (arg.rfind("--memory-backend=", 0) == 0) {
            o.memory_backend = arg.substr(17);
        } else if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            o.dramsim3_config_path = arg.substr(23);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (o.num_warps == 0 || o.num_warps > MAX_WARPS) {
        throw std::invalid_argument("num-warps must be in [1, " + std::to_string(MAX_WARPS) + "]");
    }
    return o;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);

        // Layer-0-realistic constants (mirror GPT2_h0_resid1_*): M16a ~ 1.08e9,
        // M16h small, s16 = 22. Self-consistency makes exact values immaterial;
        // these exercise the real ranges + int16 saturation.
        const int32_t m16h = 1077045;
        const int32_t m16a = 1077748313;
        const uint32_t s16 = 22u;

        // --rows N (and its --t1 alias) selects the matching RA_ROWS=N ELF; the
        // golden below is generated for the same runtime row count.
        const uint32_t rows = options.rows;
        const char* elf = elf_for_rows(rows);

        std::vector<int16_t> h(rows * kCols);
        std::vector<int8_t> delta(rows * kCols);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < kCols; ++c) {
                // carry spans the full int16 range (incl. values that rail out16).
                h[r * kCols + c] =
                    static_cast<int16_t>(static_cast<int32_t>(mix(0x77u + r * 131u + c * 977u) % 65535u) - 32767);
                delta[r * kCols + c] =
                    static_cast<int8_t>(static_cast<int32_t>(mix(0x11u + r * 313u + c * 131u) % 255u) - 127);
            }
        }

        // C++ golden.
        std::vector<int16_t> golden(rows * kCols);
        for (uint32_t i = 0; i < rows * kCols; ++i) {
            golden[i] = gpt2_golden::resid_add16_elem(h[i], delta[i], m16h, m16a, s16);
        }

        SimConfig config;
        config.num_warps = options.num_warps;
        config.memory_backend = options.memory_backend;
        config.dramsim3_config_path = options.dramsim3_config_path;
        config.validate();
        FunctionalModel model(config);
        for (uint32_t i = 0; i < rows * kCols; ++i) {
            model.memory().write16(kHBase + i * 2u, static_cast<uint16_t>(h[i]));
            model.memory().write8(kDeltaBase + i, static_cast<uint8_t>(delta[i]));
            model.memory().write16(kOutBase + i * 2u, 0);
        }

        const LaunchStep step{elf,
                              {kHBase, kDeltaBase, kOutBase,
                               static_cast<uint32_t>(m16h), static_cast<uint32_t>(m16a), s16},
                              options.max_cycles};
        const LaunchResult lr = run_launch(model, config, step);
        if (!lr.completed || lr.panicked) {
            std::cerr << "resid_add16: kernel "
                      << (lr.panicked ? "panicked" : "did not complete") << "\n";
            return lr.panicked ? 3 : 2;
        }

        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < rows * kCols; ++i) {
            const int16_t got = static_cast<int16_t>(model.memory().read16(kOutBase + i * 2u));
            if (got != golden[i]) {
                if (mismatches < 8) {
                    std::cerr << "resid_add16: mismatch at (" << (i / kCols) << "," << (i % kCols)
                              << "): golden " << golden[i] << " got " << got << "\n";
                }
                ++mismatches;
            }
        }
        if (mismatches != 0) {
            std::cerr << "resid_add16: " << mismatches << " mismatch(es)\n";
            return kExitMismatch;
        }

        std::cout << "resid_add16 (C kernel_cc) verified";
        if (rows != kRows) {
            std::cout << " [rows=" << rows << "]";
        }
        std::cout << "\n";
        std::cout << "  resident warps: " << options.num_warps << "\n";
        std::cout << "  [" << rows << "][768] int16 carry + int8 delta -> int16: element-exact vs golden\n";
        std::cout << "  divergent branches: " << lr.stats.divergent_branches
                  << (lr.stats.divergent_branches == 0 ? " (uniform)\n" : "\n");
        // Canonical metric lines for run_workload_benchmarks.sh.
        std::cout << "  cycles: " << lr.cycles << "\n";
        std::cout << "  issued instructions: " << lr.stats.total_instructions_issued << "\n";
        std::cout << "  RESULT resid_add16_cc PASS\n";
        return kExitOk;
    } catch (const std::exception& e) {
        std::cerr << "resid_add16_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
