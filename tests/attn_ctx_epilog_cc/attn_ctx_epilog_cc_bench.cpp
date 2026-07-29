// ============================================================================
// attn_ctx_epilog_cc_bench.cpp — CI bench + verification for the C (kernel_cc)
// `attn_ctx_epilog` kernel: the attention context epilog as a standalone
// elementwise launch (Phase 3 of project-plans/firmly-braiding-finch.md).
// Synthetic, weights-free, always-run.
//
// The kernel is attention_head_kernel.c's phase 7b with its int32 P.V
// accumulator C read from DRAM. So the golden is the SAME single-copy routine
// the fused attention golden calls internally —
// gpt2_golden::attn_ctx_epilog_row_reference (tests/common/gpt2_stage_goldens.h,
// which attention_head_reference was refactored to call so the two cannot
// drift). RECIP_NORM comes from sfu_evaluate() on the loaded SFU image, i.e. the
// exact table the simulator runs.
//
// COVERAGE. Deterministic int32 C accumulators spanning the real P.V magnitude
// range (|P| <= 127, |V| <= 127, up to T terms -> ~1e6) plus adversarial rows
// that rail the sat8 clamp both ways, and denominators spanning the whole
// RECIP_NORM domain INCLUDING den == 1 (the eexp == 0 corner where
// rshift_round(v, 0) must return v unshifted). Row counts are swept from the
// bench CLI (--rows), including counts that do not divide the warp count, so the
// guarded-wave discipline is exercised; the epilog has no barriers, so an uneven
// distribution is safe by construction but the guard must still prune.
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/sfu_eval.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include "../common/gpt2_stage_goldens.h"
#include "../common/launch_sequencer.h"
#include "attn_ctx_epilog_params.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef ATTN_CTX_EPILOG_ELF
#define ATTN_CTX_EPILOG_ELF "attn_ctx_epilog_cc_kernel.elf"
#endif
#ifndef SFU_IMAGE_PATH
#define SFU_IMAGE_PATH "sfu_bringup_image.bin"
#endif

using namespace gpu_sim;

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitIncomplete = 2;
constexpr int kExitPanic = 3;
constexpr int kExitMismatch = 4;

constexpr uint32_t kHD = ACE_HD;      // 64
constexpr uint32_t kRowsDefault = 64u;   // the GPT-2 prefill T
constexpr uint8_t kFidRecipNorm = static_cast<uint8_t>(ACE_SFU_FID_RECIP_NORM);

// DRAM map (default 64 MB config; clear of the kernel .data/stacks pinned to
// [0x03F00000, 0x04000000)).
constexpr uint32_t kCBase = 0x00100000u;     // int32 [rows][64]
constexpr uint32_t kDenBase = 0x00200000u;   // int32 [rows]
constexpr uint32_t kCtxBase = 0x00210000u;   // int8  [rows][64]
constexpr uint32_t kCxmBase = 0x00220000u;   // int32 [64]

uint32_t mix(uint32_t h) {
    h ^= h >> 15; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}

struct Options {
    uint32_t num_warps = MAX_WARPS;
    uint32_t rows = kRowsDefault;
    uint64_t max_cycles = 5'000'000;
    bool json_output = false;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
};

Options parse_options(int argc, char* argv[]) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cerr << "Usage: " << argv[0]
                      << " [--num-warps=N] [--rows N] [--max-cycles=N] [--json]\n"
                      << "         [--memory-backend=<fixed|dramsim3>] [--dramsim3-config-path=<file>]\n";
            std::exit(0);
        } else if (arg == "--json") {
            o.json_output = true;
        } else if (arg == "--rows") {
            if (i + 1 >= argc) throw std::invalid_argument("--rows requires a value");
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
    if (o.rows == 0u) {
        throw std::invalid_argument("--rows must be >= 1");
    }
    return o;
}

// Per-row denominator: real softmax dens are sums of up to T int8 P values, so
// [1, 127*T]. Row 0 is pinned to 1 (the eexp == 0 corner) and row 1 to the
// maximum, so both ends of the RECIP_NORM domain are always covered.
int32_t gen_den(uint32_t row, uint32_t rows) {
    if (row == 0u) return 1;
    if (row == 1u) return static_cast<int32_t>(127u * rows);
    return static_cast<int32_t>(1u + mix(0xDE0u + row * 7919u) % (127u * rows));
}

int run(const Options& o) {
    const uint32_t rows = o.rows;
    const LookupTable sfu = load_lookup_table_image(SFU_IMAGE_PATH);

    // ---- inputs ------------------------------------------------------------
    // C = sum_j P[j]*V[j][col] with |P| <= 127 summing to den and |V| <= 127, so
    // |C| <= 127*den EXACTLY — the real bound, and the one that keeps the
    // C*mant product inside int32 at den == 1 (where eexp == 0 makes
    // rshift_round a plain truncating cast, in both the kernel and the golden).
    // Every 8th row is pinned to the extremes of that bound so the sat8 clamp
    // fires in both directions.
    std::vector<int32_t> c(static_cast<size_t>(rows) * kHD);
    std::vector<int32_t> den(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        den[r] = gen_den(r, rows);
        const int32_t bound = 127 * den[r];
        const bool rail = (r % 8u) == 3u;
        for (uint32_t col = 0; col < kHD; ++col) {
            const uint32_t h = mix(0xC7A0u + r * 131u + col * 977u);
            const int32_t span = 2 * bound + 1;
            const int32_t base = static_cast<int32_t>(h % static_cast<uint32_t>(span)) - bound;
            c[static_cast<size_t>(r) * kHD + col] = rail ? ((col & 1u) ? bound : -bound) : base;
        }
    }
    // Per-column ctx multipliers ~[1.0e9, 2.0e9] with the layer-0 shift.
    std::vector<int32_t> cx_m(kHD);
    const uint32_t cx_s = 45u;
    for (uint32_t col = 0; col < kHD; ++col) {
        cx_m[col] = static_cast<int32_t>(1000000000u + (mix(0xC0FFEEu + col * 40503u) % 1000000000u));
    }

    // ---- C++ golden (the SAME routine the fused attention golden calls) -----
    std::vector<int8_t> golden(static_cast<size_t>(rows) * kHD);
    for (uint32_t r = 0; r < rows; ++r) {
        gpt2_golden::attn_ctx_epilog_row_reference(&c[static_cast<size_t>(r) * kHD], den[r],
                                                   kHD, sfu, kFidRecipNorm, cx_m.data(), cx_s,
                                                   &golden[static_cast<size_t>(r) * kHD]);
    }

    // ---- run ---------------------------------------------------------------
    SimConfig config;
    config.num_warps = o.num_warps;
    config.memory_backend = o.memory_backend;
    config.dramsim3_config_path = o.dramsim3_config_path;
    config.validate();
    FunctionalModel model(config);
    load_lookup_table(model, SFU_IMAGE_PATH);
    auto& mem = model.memory();
    for (uint32_t r = 0; r < rows; ++r) {
        mem.write32(kDenBase + r * 4u, static_cast<uint32_t>(den[r]));
        for (uint32_t col = 0; col < kHD; ++col) {
            mem.write32(kCBase + (static_cast<size_t>(r) * kHD + col) * 4u,
                        static_cast<uint32_t>(c[static_cast<size_t>(r) * kHD + col]));
            mem.write8(kCtxBase + r * kHD + col, 0);
        }
    }
    for (uint32_t col = 0; col < kHD; ++col) {
        mem.write32(kCxmBase + col * 4u, static_cast<uint32_t>(cx_m[col]));
    }

    const LaunchStep step{ATTN_CTX_EPILOG_ELF,
                          {kCBase, kDenBase, kCtxBase, kCxmBase, cx_s, rows},
                          o.max_cycles};
    const LaunchResult lr = run_launch(model, config, step);
    if (!lr.completed || lr.panicked) {
        std::cerr << "attn_ctx_epilog: kernel "
                  << (lr.panicked ? "panicked" : "did not complete") << "\n";
        return lr.panicked ? kExitPanic : kExitIncomplete;
    }

    uint32_t mismatches = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t col = 0; col < kHD; ++col) {
            const int8_t got = static_cast<int8_t>(mem.read8(kCtxBase + r * kHD + col));
            const int8_t exp = golden[static_cast<size_t>(r) * kHD + col];
            if (got != exp) {
                if (mismatches < 8) {
                    std::cerr << "attn_ctx_epilog: mismatch at (" << r << "," << col
                              << "): golden " << static_cast<int32_t>(exp) << " got "
                              << static_cast<int32_t>(got) << "\n";
                }
                ++mismatches;
            }
        }
    }
    if (mismatches != 0) {
        std::cerr << "attn_ctx_epilog: " << mismatches << " mismatch(es)\n";
        return kExitMismatch;
    }

    if (o.json_output) {
        lr.stats.report_json(std::cout, o.num_warps);
        return kExitOk;
    }
    // run_workload_benchmarks.sh parses "  cycles:" / "  issued instructions:".
    std::cout << "attn-ctx-epilog (C kernel_cc, synthetic) verified\n";
    std::cout << "  rows x head_dim: " << rows << " x " << kHD << "\n";
    std::cout << "  resident warps: " << o.num_warps << "\n";
    std::cout << "  memory backend: " << o.memory_backend << "\n";
    std::cout << "  cycles: " << lr.cycles << "\n";
    std::cout << "  issued instructions: " << lr.stats.total_instructions_issued << "\n";
    std::cout << "  divergent branches (runtime lane splits): " << lr.stats.divergent_branches
              << (lr.stats.divergent_branches == 0 ? " (control stayed warp-uniform)\n" : "\n");
    std::cout << "  ctx verified element-exact vs gpt2_golden::attn_ctx_epilog_row_reference "
                 "(RECIP_NORM via sfu_evaluate)\n";
    std::cout << "  RESULT attn_ctx_epilog_cc PASS\n";
    return kExitOk;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        return run(parse_options(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "attn_ctx_epilog_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
