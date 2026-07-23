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

int32_t sra_round64(int64_t v, uint32_t k) {
    return static_cast<int32_t>((v + (static_cast<int64_t>(1) << (k - 1u))) >> k);
}
int32_t sat16(int32_t v) {
    if (v > RA_SAT16) v = RA_SAT16;
    if (v < -RA_SAT16) v = -RA_SAT16;
    return v;
}
uint32_t mix(uint32_t h) {
    h ^= h >> 15; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}

struct Options {
    uint32_t num_warps = MAX_WARPS;
    uint64_t max_cycles = 5'000'000;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
};

Options parse_options(int argc, char* argv[]) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cerr << "Usage: " << argv[0]
                      << " [--num-warps=N] [--max-cycles=N] [--json]\n"
                      << "         [--memory-backend=<fixed|dramsim3>] [--dramsim3-config-path=<file>]\n";
            std::exit(0);
        } else if (arg == "--json") {
            /* accepted + ignored */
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

        std::vector<int16_t> h(kRows * kCols);
        std::vector<int8_t> delta(kRows * kCols);
        for (uint32_t r = 0; r < kRows; ++r) {
            for (uint32_t c = 0; c < kCols; ++c) {
                // carry spans the full int16 range (incl. values that rail out16).
                h[r * kCols + c] =
                    static_cast<int16_t>(static_cast<int32_t>(mix(0x77u + r * 131u + c * 977u) % 65535u) - 32767);
                delta[r * kCols + c] =
                    static_cast<int8_t>(static_cast<int32_t>(mix(0x11u + r * 313u + c * 131u) % 255u) - 127);
            }
        }

        // C++ golden.
        std::vector<int16_t> golden(kRows * kCols);
        for (uint32_t i = 0; i < kRows * kCols; ++i) {
            const int32_t acc =
                sra_round64(static_cast<int64_t>(h[i]) * m16h, s16) +
                sra_round64(static_cast<int64_t>(delta[i]) * m16a, s16);
            golden[i] = static_cast<int16_t>(sat16(acc));
        }

        SimConfig config;
        config.num_warps = options.num_warps;
        config.memory_backend = options.memory_backend;
        config.dramsim3_config_path = options.dramsim3_config_path;
        config.validate();
        FunctionalModel model(config);
        for (uint32_t i = 0; i < kRows * kCols; ++i) {
            model.memory().write16(kHBase + i * 2u, static_cast<uint16_t>(h[i]));
            model.memory().write8(kDeltaBase + i, static_cast<uint8_t>(delta[i]));
            model.memory().write16(kOutBase + i * 2u, 0);
        }

        const LaunchStep step{RESID_ADD16_ELF,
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
        for (uint32_t i = 0; i < kRows * kCols; ++i) {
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

        std::cout << "resid_add16 (C kernel_cc) verified\n";
        std::cout << "  resident warps: " << options.num_warps << "\n";
        std::cout << "  [64][768] int16 carry + int8 delta -> int16: element-exact vs golden\n";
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
