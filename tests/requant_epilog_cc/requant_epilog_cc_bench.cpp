// ============================================================================
// requant_epilog_cc_bench.cpp — CI bench + verification for the C (kernel_cc)
// `requant_epilog` kernel (Phase 3 of project-plans/precious-tumbling-melody.md).
// Synthetic, weights-free, always-run: deterministic int32 accumulators + valid
// per-column bias/M and shifts, both COMPILE-TIME modes exercised in one binary:
//
//   PLAIN (N=768):  y8 = sat8( sra_round( (C + bias)*M, s ) )
//   GELU  (N=3072): the fc1 pre-GELU-Q4.11 requant, |x|>=16 linear passthrough
//                   vs gpu_gelu(fid 5), post-GELU per-column requant.
//
// The C++ golden mirrors tools/gpt2_model.py exactly (matmul_static + sat8 for
// PLAIN; the fc1 GELU chain in fixed_forward for GELU, using sfu_evaluate() on
// the gpt2 SFU image — fid 5 is gelu_tanh, NOT the bringup image's exact gelu).
// Output is verified element-exact. Also reports runtime divergence (expect 0).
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
#include "requant_epilog_params.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef REQUANT_EPILOG_PLAIN_ELF
#define REQUANT_EPILOG_PLAIN_ELF "requant_epilog_plain_cc_kernel.elf"
#endif
#ifndef REQUANT_EPILOG_GELU_ELF
#define REQUANT_EPILOG_GELU_ELF "requant_epilog_gelu_cc_kernel.elf"
#endif
#ifndef REQUANT_EPILOG_PLAIN_T1_ELF
#define REQUANT_EPILOG_PLAIN_T1_ELF "requant_epilog_plain_t1_cc_kernel.elf"
#endif
#ifndef REQUANT_EPILOG_GELU_T1_ELF
#define REQUANT_EPILOG_GELU_T1_ELF "requant_epilog_gelu_t1_cc_kernel.elf"
#endif
#ifndef REQUANT_EPILOG_PLAIN_B2_ELF
#define REQUANT_EPILOG_PLAIN_B2_ELF "requant_epilog_plain_b2_cc_kernel.elf"
#endif
#ifndef REQUANT_EPILOG_GELU_B2_ELF
#define REQUANT_EPILOG_GELU_B2_ELF "requant_epilog_gelu_b2_cc_kernel.elf"
#endif
#ifndef REQUANT_EPILOG_PLAIN_B4_ELF
#define REQUANT_EPILOG_PLAIN_B4_ELF "requant_epilog_plain_b4_cc_kernel.elf"
#endif
#ifndef REQUANT_EPILOG_GELU_B4_ELF
#define REQUANT_EPILOG_GELU_B4_ELF "requant_epilog_gelu_b4_cc_kernel.elf"
#endif
#ifndef REQUANT_EPILOG_PLAIN_B8_ELF
#define REQUANT_EPILOG_PLAIN_B8_ELF "requant_epilog_plain_b8_cc_kernel.elf"
#endif
#ifndef REQUANT_EPILOG_GELU_B8_ELF
#define REQUANT_EPILOG_GELU_B8_ELF "requant_epilog_gelu_b8_cc_kernel.elf"
#endif
#ifndef REQUANT_EPILOG_PLAIN_B16_ELF
#define REQUANT_EPILOG_PLAIN_B16_ELF "requant_epilog_plain_b16_cc_kernel.elf"
#endif
#ifndef REQUANT_EPILOG_GELU_B16_ELF
#define REQUANT_EPILOG_GELU_B16_ELF "requant_epilog_gelu_b16_cc_kernel.elf"
#endif
#ifndef SFU_IMAGE_PATH
#define SFU_IMAGE_PATH "sfu_gpt2_image.bin"
#endif

using namespace gpu_sim;

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitIncomplete = 2;
constexpr int kExitPanic = 3;
constexpr int kExitMismatch = 4;

constexpr uint32_t kRows = RQ_ROWS;  // 64

// DRAM map (synthetic 64 MB config; clear of the kernel .data/stacks pinned to
// [0x03F00000, 0x04000000)).
constexpr uint32_t kCBase = 0x00100000u;   // int32 [64][N]  (<= 786432 B)
constexpr uint32_t kYBase = 0x00200000u;   // int8  [64][N]
constexpr uint32_t kBiasBase = 0x00240000u;
constexpr uint32_t kMBase = 0x00250000u;
constexpr uint32_t kGmBase = 0x00260000u;
constexpr uint32_t kParamsBase = 0x00270000u;

// The requant golden math (PLAIN + GELU) lives in the shared header
// tests/common/gpt2_stage_goldens.h — one copy for all the GPT-2 benches. This
// bench uses gpt2_golden::requant_plain_elem / requant_gelu_elem.

uint32_t mix(uint32_t h) {
    h ^= h >> 15; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}

// Row-count variants: each entry is a pair of DEFINES rebuilds (PLAIN + GELU) of
// the same kernel sources with RQ_ROWS pinned to `rows`. `--rows N` selects one
// (--t1 is the legacy alias for `--rows 1`); B in {2,4,8,16} are the
// batched-decode stream counts of project-plans/widely-weaving-wren.md. The
// column count N stays a runtime kernel arg, so one ELF pair per B covers every
// width.
struct RowVariant {
    uint32_t rows;
    const char* plain_elf;
    const char* gelu_elf;
};

constexpr RowVariant kRowVariants[] = {
    {1u, REQUANT_EPILOG_PLAIN_T1_ELF, REQUANT_EPILOG_GELU_T1_ELF},
    {2u, REQUANT_EPILOG_PLAIN_B2_ELF, REQUANT_EPILOG_GELU_B2_ELF},
    {4u, REQUANT_EPILOG_PLAIN_B4_ELF, REQUANT_EPILOG_GELU_B4_ELF},
    {8u, REQUANT_EPILOG_PLAIN_B8_ELF, REQUANT_EPILOG_GELU_B8_ELF},
    {16u, REQUANT_EPILOG_PLAIN_B16_ELF, REQUANT_EPILOG_GELU_B16_ELF},
    {kRows, REQUANT_EPILOG_PLAIN_ELF, REQUANT_EPILOG_GELU_ELF},
};

const RowVariant& variant_for_rows(uint32_t rows) {
    std::string supported;
    for (const RowVariant& variant : kRowVariants) {
        if (variant.rows == rows) {
            return variant;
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
            /* accepted + ignored (structured metrics come from the printed lines) */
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
    variant_for_rows(o.rows);   // reject an unbuilt row count before any output
    return o;
}

// Generate a per-column bias/M pair with layer-0-realistic magnitudes (M ~1e9,
// positive; bias small). Self-consistency (golden mirrors kernel) makes the
// exact values immaterial — these exercise the real ranges + saturation.
void gen_cols(uint32_t seed, uint32_t n, std::vector<int32_t>& bias,
              std::vector<int32_t>& m) {
    bias.resize(n);
    m.resize(n);
    for (uint32_t c = 0; c < n; ++c) {
        bias[c] = static_cast<int32_t>(mix(seed + c * 2654435761u) % 4001u) - 2000;
        m[c] = static_cast<int32_t>(1000000000u + (mix(seed ^ (c * 40503u)) % 1000000000u));
    }
}

bool run_and_check(const Options& options, const LookupTable& sfu, bool gelu_mode,
                   uint64_t& total_cycles, uint64_t& total_issued) {
    const uint32_t n = gelu_mode ? 3072u : 768u;
    const uint32_t chunks = n / 32u;
    (void)chunks;
    // --rows N (and its --t1 alias) selects the matching RQ_ROWS=N ELF pair; the
    // golden below is generated for the same runtime row count.
    const RowVariant& variant = variant_for_rows(options.rows);
    const uint32_t rows = variant.rows;

    // Deterministic int32 accumulators spanning the passthrough + mid ranges.
    std::vector<int32_t> cacc(rows * n);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < n; ++c) {
            const uint32_t h = mix(0xABCDu * (gelu_mode ? 3u : 1u) + r * 131u + c * 977u);
            cacc[r * n + c] = static_cast<int32_t>(h % 400001u) - 200000;  // [-200000,200000]
        }
    }
    std::vector<int32_t> bias, m, gbias, gm;
    gen_cols(gelu_mode ? 0x1111u : 0x2222u, n, bias, m);
    const uint32_t s1 = gelu_mode ? 31u : 39u;   // fc1_s / qkv_s magnitude
    const uint32_t s2 = 36u;                      // gelu_s (GELU only)
    if (gelu_mode) {
        gen_cols(0x3333u, n, gbias, gm);          // gm = post-GELU per-column M
        (void)gbias;
    }

    // ---- C++ golden -----------------------------------------------------------
    std::vector<int8_t> golden(rows * n);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < n; ++c) {
            const int32_t acc = cacc[r * n + c];
            golden[r * n + c] =
                !gelu_mode
                    ? gpt2_golden::requant_plain_elem(acc, bias[c], m[c], s1)
                    : gpt2_golden::requant_gelu_elem(acc, bias[c], m[c], s1, gm[c], s2,
                                                     sfu, static_cast<uint8_t>(RQ_SFU_FID_GELU));
        }
    }

    // ---- run the kernel -------------------------------------------------------
    SimConfig config;
    config.num_warps = options.num_warps;
    config.memory_backend = options.memory_backend;
    config.dramsim3_config_path = options.dramsim3_config_path;
    config.validate();
    FunctionalModel model(config);
    if (gelu_mode) {
        load_lookup_table(model, SFU_IMAGE_PATH);   // fid 5 gelu_tanh
    }
    for (uint32_t i = 0; i < rows * n; ++i) {
        model.memory().write32(kCBase + i * 4u, static_cast<uint32_t>(cacc[i]));
        model.memory().write8(kYBase + i, 0);
    }
    for (uint32_t c = 0; c < n; ++c) {
        model.memory().write32(kBiasBase + c * 4u, static_cast<uint32_t>(bias[c]));
        model.memory().write32(kMBase + c * 4u, static_cast<uint32_t>(m[c]));
        if (gelu_mode) {
            model.memory().write32(kGmBase + c * 4u, static_cast<uint32_t>(gm[c]));
        }
    }
    model.memory().write32(kParamsBase + RQ_PARAM_BIAS, kBiasBase);
    model.memory().write32(kParamsBase + RQ_PARAM_M, kMBase);
    model.memory().write32(kParamsBase + RQ_PARAM_GELU_M, kGmBase);
    const uint32_t shifts = gelu_mode ? (s1 | (s2 << 16)) : s1;

    const std::string elf = gelu_mode ? variant.gelu_elf : variant.plain_elf;
    const LaunchStep step{elf, {kCBase, kYBase, kParamsBase, n, shifts, 0u}, options.max_cycles};
    const LaunchResult lr = run_launch(model, config, step);
    total_cycles += lr.cycles;
    total_issued += lr.stats.total_instructions_issued;
    const char* tag = gelu_mode ? "GELU" : "PLAIN";
    if (!lr.completed || lr.panicked) {
        std::cerr << "requant_epilog[" << tag << "]: kernel "
                  << (lr.panicked ? "panicked" : "did not complete") << "\n";
        return false;
    }

    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < rows * n; ++i) {
        const int8_t got = static_cast<int8_t>(model.memory().read8(kYBase + i));
        if (got != golden[i]) {
            if (mismatches < 8) {
                std::cerr << "requant_epilog[" << tag << "]: mismatch at (" << (i / n)
                          << "," << (i % n) << "): golden " << static_cast<int32_t>(golden[i])
                          << " got " << static_cast<int32_t>(got) << "\n";
            }
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        std::cerr << "requant_epilog[" << tag << "]: " << mismatches << " mismatch(es)\n";
        return false;
    }
    std::cout << "  " << tag << " (M=" << rows << " N=" << n << "): element-exact vs golden; "
              << "cycles=" << lr.cycles << " issued=" << lr.stats.total_instructions_issued
              << " divergent=" << lr.stats.divergent_branches
              << (lr.stats.divergent_branches == 0 ? " (uniform)\n" : "\n");
    return true;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);
        const LookupTable sfu = load_lookup_table_image(SFU_IMAGE_PATH);
        std::cout << "requant_epilog (C kernel_cc) verified";
        if (options.rows != kRows) {
            std::cout << " [rows=" << options.rows << "]";
        }
        std::cout << "\n";
        std::cout << "  resident warps: " << options.num_warps << "\n";
        uint64_t total_cycles = 0, total_issued = 0;
        if (!run_and_check(options, sfu, /*gelu_mode=*/false, total_cycles, total_issued)) {
            return kExitMismatch;
        }
        if (!run_and_check(options, sfu, /*gelu_mode=*/true, total_cycles, total_issued)) {
            return kExitMismatch;
        }
        // Canonical metric lines (PLAIN + GELU aggregate) for
        // run_workload_benchmarks.sh (parses "  cycles:" / "  issued instructions:").
        std::cout << "  cycles: " << total_cycles << "\n";
        std::cout << "  issued instructions: " << total_issued << "\n";
        std::cout << "  both modes bit-exact (RESULT requant_epilog_cc PASS)\n";
        return kExitOk;
    } catch (const std::exception& e) {
        std::cerr << "requant_epilog_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
