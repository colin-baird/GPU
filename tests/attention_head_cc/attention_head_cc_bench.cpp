// ============================================================================
// attention_head_cc_bench.cpp — benchmark + verification harness for the C
// (kernel_cc) `attention_head` kernel: single-head causal attention, T=64,
// head_dim=64, DRAM-sourced int8 Q/K/V -> int8 context. Phase 2c of
// project-plans/precious-tumbling-melody.md (the attention core; pause point #1).
//
// THREE MODES (each a CTest entry / CLI flag):
//
//   Synthetic (default, CI): deterministic random int8 Q/K/V + valid random
//     score/ctx requant constants. The host computes the bit-exact golden in
//     C++ mirroring tools/gpt2_model.py `_attention_fixed` for ONE head EXACTLY,
//     using sfu_evaluate() on the loaded SFU image for EXP2NEG (fid 1) and
//     RECIP_NORM (fid 11) — the same tables the simulator runs, unpacked
//     identically. Context is verified element-exact. Also runs THE MEASUREMENT
//     (pause point #1): full vs staging-only vs staging-only-no-transpose at
//     8 warps, reporting cycles + Stats counters and the K-transpose premium.
//
//   Real (--real): loads gpt2_artifacts.bin + goldens/blk0_qkv.bin, and for
//     each of the 12 heads launches the kernel via launch_sequencer with the
//     head's Q/K/V slice and the layer-0 score/ctx constants, comparing the
//     int8 context element-exact against the head's slice of goldens/blk0_ctx.bin.
//     ALL 12 heads bit-exact = the simulator computing real GPT-2 layer-0
//     attention bit-identically (and real-validating Phase 2b's softmax).
//     SKIPs (exit 77) when models/gpt2/artifacts/ is absent.
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch,
// 77 skip (real mode without artifacts).
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/sfu_eval.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include "../common/launch_sequencer.h"
#include "attention_head_params.h"

#include <array>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Real mode needs the GPT-2 memory map + generated manifest (both optional at
// compile time; --real SKIPs at runtime in a weights-free checkout).
#if defined(GPT2_HAVE_MANIFEST)
#include "gpt2_layout.h"
#include "gpt2_manifest.h"
#endif

#ifndef ATTENTION_HEAD_KERNEL_ELF
#define ATTENTION_HEAD_KERNEL_ELF "attention_head_cc_kernel.elf"
#endif
#ifndef ATTENTION_HEAD_STAGEONLY_ELF
#define ATTENTION_HEAD_STAGEONLY_ELF "attention_head_stageonly_cc_kernel.elf"
#endif
#ifndef ATTENTION_HEAD_NOTRANSPOSE_ELF
#define ATTENTION_HEAD_NOTRANSPOSE_ELF "attention_head_notranspose_cc_kernel.elf"
#endif
#ifndef SFU_IMAGE_PATH
#define SFU_IMAGE_PATH "sfu_bringup_image.bin"
#endif
#ifndef GPT2_ARTIFACTS_DIR
#define GPT2_ARTIFACTS_DIR ""
#endif

using namespace gpu_sim;

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitIncomplete = 2;
constexpr int kExitPanic = 3;
constexpr int kExitMismatch = 4;
constexpr int kExitSkip = 77;

constexpr uint32_t kT = ATTN_T;    // 64
constexpr uint32_t kHD = ATTN_HD;  // 64
constexpr uint8_t kFidExp2Neg = static_cast<uint8_t>(ATTN_SFU_FID_EXP2NEG);        // 1
constexpr uint8_t kFidRecipNorm = static_cast<uint8_t>(ATTN_SFU_FID_RECIP_NORM);   // 11

// Synthetic memory map (default 64 MB config; clear of the kernel .data/stacks
// pinned to [0x03F00000, 0x04000000)).
constexpr uint32_t kQBase = 0x00100000u;   // int8 [64][64] = 4 KB
constexpr uint32_t kKBase = 0x00101000u;
constexpr uint32_t kVBase = 0x00102000u;
constexpr uint32_t kCtxBase = 0x00103000u; // int8 [64][64]
constexpr uint32_t kParamsBase = 0x00104000u;
constexpr uint32_t kCxmBase = 0x00104100u; // int32 [64]

// --- shared integer primitives (bit-identical to attention_head_kernel.c) ----

int32_t sra_round32(int32_t v, uint32_t k) {
    return (v + static_cast<int32_t>(1u << (k - 1u))) >> k;
}
int32_t sra_round64(int64_t v, uint32_t k) {
    return static_cast<int32_t>((v + (static_cast<int64_t>(1) << (k - 1u))) >> k);
}
// rshift_round with a RUNTIME shift (mirrors numpy rshift_round incl. k==0 -> v).
int32_t rshift_round_rt(int64_t v, uint32_t k) {
    if (k == 0u) {
        return static_cast<int32_t>(v);
    }
    return static_cast<int32_t>((v + (static_cast<int64_t>(1) << (k - 1u))) >> k);
}
int32_t smax(int32_t a, int32_t b) { return a > b ? a : b; }
int32_t smin(int32_t a, int32_t b) { return a < b ? a : b; }
int8_t sat8(int32_t v) {
    if (v > ATTN_SAT8) v = ATTN_SAT8;
    if (v < -ATTN_SAT8) v = -ATTN_SAT8;
    return static_cast<int8_t>(v);
}

// Bit-exact single-head golden — mirrors tools/gpt2_model.py `_attention_fixed`
// (one head) AND attention_head_kernel.c exactly. q/k/v are [T][HD] int8;
// cx_m is [HD] int32; ctx_out is [T][HD] int8.
void attention_head_reference(const int8_t* q, const int8_t* k, const int8_t* v,
                              const LookupTable& sfu, int32_t score_m,
                              uint32_t score_s, const int32_t* cx_m, uint32_t cx_s,
                              int8_t* ctx_out) {
    std::vector<int32_t> score(kT * kT);
    for (uint32_t i = 0; i < kT; ++i) {
        for (uint32_t j = 0; j < kT; ++j) {
            int32_t acc = 0;
            for (uint32_t d = 0; d < kHD; ++d) {
                acc += static_cast<int32_t>(q[i * kHD + d]) *
                       static_cast<int32_t>(k[j * kHD + d]);
            }
            score[i * kT + j] = acc;
        }
    }
    for (uint32_t i = 0; i < kT; ++i) {
        // rowmax over valid (causal j<=i) columns; invalid seeded INT32_MIN.
        int32_t rowmax = INT32_MIN;
        for (uint32_t j = 0; j <= i; ++j) {
            rowmax = smax(rowmax, score[i * kT + j]);
        }
        std::array<int32_t, ATTN_T> p{};
        int32_t den = 0;
        for (uint32_t j = 0; j < kT; ++j) {
            const int32_t sc = score[i * kT + j];
            const int32_t delta = static_cast<int32_t>(
                static_cast<uint32_t>(rowmax) - static_cast<uint32_t>(sc));
            const int64_t prod = static_cast<int64_t>(delta) * static_cast<int64_t>(score_m);
            int32_t u = smin(smax(sra_round64(prod, score_s), 0),
                             static_cast<int32_t>(ATTN_U16_MAX));
            const uint32_t e = sfu_evaluate(sfu, kFidExp2Neg, static_cast<uint32_t>(u));
            int32_t pv = smin(sra_round32(static_cast<int32_t>(e), ATTN_P_RSHIFT), ATTN_P_MAX);
            if (j > i) {
                pv = 0;  // causal mask
            }
            p[j] = pv;
            den += pv;
        }
        if (den < 1) {
            den = 1;
        }
        const uint32_t packed =
            sfu_evaluate(sfu, kFidRecipNorm, static_cast<uint32_t>(den));
        const uint32_t mant = packed & 0xFFFFu;
        const uint32_t eexp = packed >> 16;
        for (uint32_t col = 0; col < kHD; ++col) {
            int32_t ctx_num = 0;
            for (uint32_t j = 0; j < kT; ++j) {
                ctx_num += p[j] * static_cast<int32_t>(v[j * kHD + col]);
            }
            const int32_t raw =
                rshift_round_rt(static_cast<int64_t>(ctx_num) * static_cast<int64_t>(mant), eexp);
            const int8_t cq =
                sat8(sra_round64(static_cast<int64_t>(raw) * static_cast<int64_t>(cx_m[col]), cx_s));
            ctx_out[i * kHD + col] = cq;
        }
    }
}

// --- deterministic synthetic inputs -----------------------------------------

uint32_t mix(uint32_t h) {
    h ^= h >> 15; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}
int8_t gen_i8(uint32_t seed, uint32_t a, uint32_t b) {
    const uint32_t h = mix(seed + a * 2654435761u + b * 2246822519u);
    return static_cast<int8_t>(static_cast<int32_t>(h % 255u) - 127);   // [-127,127]
}

struct Options {
    bool real_mode = false;
    uint32_t num_warps = MAX_WARPS;
    uint32_t memory_latency = SimConfig{}.external_memory_latency_cycles;
    uint64_t max_cycles = 20'000'000;
    bool json_output = false;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
    std::string artifacts_dir = GPT2_ARTIFACTS_DIR;
};

uint32_t parse_u32(const std::string& value, const std::string& name) {
    try {
        return static_cast<uint32_t>(std::stoul(value, nullptr, 0));
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid value for " + name + ": " + value);
    }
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
            std::cerr << "Usage: " << argv[0]
                      << " [--real] [--num-warps=N] [--memory-latency=N] [--max-cycles=N]\n"
                      << "         [--json] [--memory-backend=<fixed|dramsim3>]\n"
                      << "         [--dramsim3-config-path=<file>] [--artifacts-dir=<dir>]\n";
            std::exit(0);
        } else if (arg == "--real") {
            options.real_mode = true;
        } else if (arg == "--json") {
            options.json_output = true;
        } else if (arg.rfind("--num-warps=", 0) == 0) {
            options.num_warps = parse_u32(arg.substr(12), "num-warps");
        } else if (arg.rfind("--memory-latency=", 0) == 0) {
            options.memory_latency = parse_u32(arg.substr(17), "memory-latency");
        } else if (arg.rfind("--max-cycles=", 0) == 0) {
            options.max_cycles = parse_u64(arg.substr(13), "max-cycles");
        } else if (arg.rfind("--memory-backend=", 0) == 0) {
            options.memory_backend = arg.substr(17);
        } else if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            options.dramsim3_config_path = arg.substr(23);
        } else if (arg.rfind("--artifacts-dir=", 0) == 0) {
            options.artifacts_dir = arg.substr(16);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (options.num_warps == 0 || options.num_warps > MAX_WARPS) {
        throw std::invalid_argument("num-warps must be in [1, " + std::to_string(MAX_WARPS) + "]");
    }
    return options;
}

SimConfig make_config(const Options& options, uint32_t mem_bytes) {
    SimConfig config;
    config.num_warps = options.num_warps;
    config.external_memory_size_bytes = mem_bytes;
    config.external_memory_latency_cycles = options.memory_latency;
    config.memory_backend = options.memory_backend;
    config.dramsim3_config_path = options.dramsim3_config_path;
    return config;
}

// Layer-0-realistic synthetic requant constants (mirroring the magnitudes of
// GPT2_h0_score_* / GPT2_h0_ctx_*): sharp scores (most deltas rail the u16
// clip), ctx M ~1.5e9 with shift 45. Self-consistency (golden mirrors kernel)
// makes the exact values immaterial — these just exercise the real ranges.
void gen_constants(int32_t& score_m, uint32_t& score_s, std::vector<int32_t>& cx_m,
                   uint32_t& cx_s) {
    score_m = 1632463904;   // ~ GPT2_h0_score_M
    score_s = 30u;          // = GPT2_h0_score_s
    cx_s = 45u;             // = GPT2_h0_ctx_s
    cx_m.assign(kHD, 0);
    for (uint32_t c = 0; c < kHD; ++c) {
        const uint32_t h = mix(0xC0FFEEu + c * 40503u);
        // ~[1.0e9, 2.0e9], always positive (mirrors make_ms of a positive mult).
        cx_m[c] = static_cast<int32_t>(1000000000u + (h % 1000000000u));
    }
}

bool run_one(FunctionalModel& model, SimConfig& config, const std::string& elf,
             const std::array<uint32_t, 6>& args, uint64_t max_cycles,
             LaunchResult& out) {
    const LaunchStep step{elf, args, max_cycles};
    out = run_launch(model, config, step);
    return out.completed && !out.panicked;
}

// ============================================================================
// Synthetic mode
// ============================================================================

int verify_synthetic(const Options& options, const LookupTable& sfu) {
    std::vector<int8_t> q(kT * kHD), k(kT * kHD), v(kT * kHD);
    for (uint32_t t = 0; t < kT; ++t) {
        for (uint32_t d = 0; d < kHD; ++d) {
            q[t * kHD + d] = gen_i8(0x51u, t, d);
            k[t * kHD + d] = gen_i8(0x4Bu, t, d);
            v[t * kHD + d] = gen_i8(0x56u, t, d);
        }
    }
    int32_t score_m; uint32_t score_s, cx_s; std::vector<int32_t> cx_m;
    gen_constants(score_m, score_s, cx_m, cx_s);

    std::vector<int8_t> golden(kT * kHD);
    attention_head_reference(q.data(), k.data(), v.data(), sfu, score_m, score_s,
                             cx_m.data(), cx_s, golden.data());

    SimConfig config = make_config(options, SimConfig{}.external_memory_size_bytes);
    config.validate();
    FunctionalModel model(config);
    load_lookup_table(model, SFU_IMAGE_PATH);   // survives init_kernel

    // Stage inputs (persist across the init_kernel of run_launch).
    for (uint32_t i = 0; i < kT * kHD; ++i) {
        model.memory().write8(kQBase + i, static_cast<uint8_t>(q[i]));
        model.memory().write8(kKBase + i, static_cast<uint8_t>(k[i]));
        model.memory().write8(kVBase + i, static_cast<uint8_t>(v[i]));
        model.memory().write8(kCtxBase + i, 0);
    }
    model.memory().write32(kParamsBase + ATTN_PARAM_SCORE_M, static_cast<uint32_t>(score_m));
    model.memory().write32(kParamsBase + ATTN_PARAM_SCORE_S, score_s);
    model.memory().write32(kParamsBase + ATTN_PARAM_CX_S, cx_s);
    model.memory().write32(kParamsBase + ATTN_PARAM_CX_M_BASE, kCxmBase);
    for (uint32_t c = 0; c < kHD; ++c) {
        model.memory().write32(kCxmBase + c * 4u, static_cast<uint32_t>(cx_m[c]));
    }

    LaunchResult lr;
    if (!run_one(model, config, ATTENTION_HEAD_KERNEL_ELF,
                 {kQBase, kKBase, kVBase, kCtxBase, kParamsBase, 0u},
                 options.max_cycles, lr)) {
        std::cerr << "attention_head[synthetic]: kernel "
                  << (lr.panicked ? "panicked" : "did not complete") << "\n";
        return lr.panicked ? kExitPanic : kExitIncomplete;
    }

    uint32_t mismatches = 0;
    for (uint32_t t = 0; t < kT; ++t) {
        for (uint32_t d = 0; d < kHD; ++d) {
            const int8_t got = static_cast<int8_t>(model.memory().read8(kCtxBase + t * kHD + d));
            const int8_t exp = golden[t * kHD + d];
            if (got != exp) {
                if (mismatches < 8) {
                    std::cerr << "attention_head[synthetic]: ctx mismatch at (" << t << "," << d
                              << "): expected " << static_cast<int32_t>(exp) << " got "
                              << static_cast<int32_t>(got) << "\n";
                }
                ++mismatches;
            }
        }
    }
    if (mismatches != 0) {
        std::cerr << "attention_head[synthetic]: " << mismatches << " ctx mismatch(es)\n";
        return kExitMismatch;
    }

    // run_workload_benchmarks.sh parses "  cycles:" / "  issued instructions:".
    std::cout << "attention-head (C kernel_cc, synthetic) verified\n";
    std::cout << "  T x head_dim (causal): " << kT << " x " << kHD << "\n";
    std::cout << "  resident warps: " << options.num_warps << "\n";
    std::cout << "  memory backend: " << options.memory_backend << "\n";
    std::cout << "  external memory latency: " << options.memory_latency << " cycles\n";
    std::cout << "  cycles: " << lr.cycles << "\n";
    std::cout << "  issued instructions: " << lr.stats.total_instructions_issued << "\n";
    std::cout << "  divergent branches (runtime lane splits): " << lr.stats.divergent_branches
              << (lr.stats.divergent_branches == 0 ? " (control stayed warp-uniform)\n" : "\n");
    std::cout << "  MUL/SFU instructions: " << lr.stats.mul_stats.instructions << "/"
              << lr.stats.sfu_stats.instructions << "\n";
    std::cout << "  ctx verified element-exact vs the in-C++ golden "
                 "(EXP2NEG+RECIP_NORM via sfu_evaluate)\n";
    return kExitOk;
}

// The pause-point-#1 measurement: full vs staging-only vs staging-only-no-
// transpose at 8 warps. Reuses the synthetic inputs (already resident). Prints
// cycles + Stats and the K-transpose premium.
int measure(const Options& options) {
    SimConfig config = make_config(options, SimConfig{}.external_memory_size_bytes);
    config.num_warps = MAX_WARPS;   // the measurement is defined at 8 warps
    config.validate();
    FunctionalModel model(config);
    load_lookup_table(model, SFU_IMAGE_PATH);

    // Stage the same synthetic inputs.
    for (uint32_t t = 0; t < kT; ++t) {
        for (uint32_t d = 0; d < kHD; ++d) {
            model.memory().write8(kQBase + t * kHD + d, static_cast<uint8_t>(gen_i8(0x51u, t, d)));
            model.memory().write8(kKBase + t * kHD + d, static_cast<uint8_t>(gen_i8(0x4Bu, t, d)));
            model.memory().write8(kVBase + t * kHD + d, static_cast<uint8_t>(gen_i8(0x56u, t, d)));
        }
    }
    int32_t score_m; uint32_t score_s, cx_s; std::vector<int32_t> cx_m;
    gen_constants(score_m, score_s, cx_m, cx_s);
    model.memory().write32(kParamsBase + ATTN_PARAM_SCORE_M, static_cast<uint32_t>(score_m));
    model.memory().write32(kParamsBase + ATTN_PARAM_SCORE_S, score_s);
    model.memory().write32(kParamsBase + ATTN_PARAM_CX_S, cx_s);
    model.memory().write32(kParamsBase + ATTN_PARAM_CX_M_BASE, kCxmBase);
    for (uint32_t c = 0; c < kHD; ++c) {
        model.memory().write32(kCxmBase + c * 4u, static_cast<uint32_t>(cx_m[c]));
    }
    const std::array<uint32_t, 6> args{kQBase, kKBase, kVBase, kCtxBase, kParamsBase, 0u};

    struct Variant { const char* name; const char* elf; };
    const Variant variants[] = {
        {"full", ATTENTION_HEAD_KERNEL_ELF},
        {"staging-only (K transpose)", ATTENTION_HEAD_STAGEONLY_ELF},
        {"staging-only (no transpose)", ATTENTION_HEAD_NOTRANSPOSE_ELF},
    };
    LaunchResult results[3];
    for (int i = 0; i < 3; ++i) {
        LaunchResult lr;
        if (!run_one(model, config, variants[i].elf, args, options.max_cycles, lr)) {
            std::cerr << "measure[" << variants[i].name << "]: kernel "
                      << (lr.panicked ? "panicked" : "did not complete") << "\n";
            return lr.panicked ? kExitPanic : kExitIncomplete;
        }
        results[i] = lr;
    }

    auto row = [](const char* name, const LaunchResult& r) {
        std::cout << "    " << std::left << std::setw(30) << name << std::right
                  << " cyc=" << std::setw(8) << r.cycles
                  << " issued=" << std::setw(7) << r.stats.total_instructions_issued
                  << " smem_st=" << std::setw(6) << r.stats.shared_mem_stores
                  << " bank_conf=" << std::setw(6) << r.stats.shared_mem_bank_conflicts
                  << " tensor_fifo_stall=" << std::setw(6) << r.stats.tensor_fifo_full_stall_cycles
                  << " twait=" << std::setw(6) << r.stats.twait_stall_cycles
                  << " barr=" << r.stats.barrier_arrivals << "\n";
    };
    const uint64_t full = results[0].cycles;
    const uint64_t stage = results[1].cycles;
    const uint64_t stage_nt = results[2].cycles;
    std::cout << "\nPAUSE POINT #1 MEASUREMENT (K-transpose repack share, 8 warps)\n";
    for (int i = 0; i < 3; ++i) {
        row(variants[i].name, results[i]);
    }
    const double stage_share = full ? 100.0 * static_cast<double>(stage) / static_cast<double>(full) : 0.0;
    const int64_t premium = static_cast<int64_t>(stage) - static_cast<int64_t>(stage_nt);
    const double premium_share = full ? 100.0 * static_cast<double>(premium) / static_cast<double>(full) : 0.0;
    std::cout << "  staging-only / full            = " << std::fixed << std::setprecision(1)
              << stage_share << "%  (upper bound on the staging share of the full kernel)\n";
    std::cout << "  transpose premium (stage - stage_no_transpose) = " << premium
              << " cyc  = " << premium_share << "% of full\n";
    std::cout << "  staging write bank conflicts: K-transpose=" << results[1].stats.shared_mem_bank_conflicts
              << " vs no-transpose=" << results[2].stats.shared_mem_bank_conflicts
              << " (equal by design -- the B-tile dest layout is shared; the premium is read-side)\n";
    std::cout << "  read: " << (premium_share > 20.0
              ? "TRANSPOSE PREMIUM > 20% of full -> PAUSE-POINT DATA (report; do not design HW)\n"
              : "transpose premium is a modest share (see numbers above)\n");
    return kExitOk;
}

int run_synthetic(const Options& options) {
    const LookupTable sfu = load_lookup_table_image(SFU_IMAGE_PATH);
    const int rc = verify_synthetic(options, sfu);
    if (rc != kExitOk) {
        return rc;
    }
    // Measurement runs only when we can build all three variants (8-warp CI).
    if (options.num_warps == MAX_WARPS) {
        return measure(options);
    }
    return kExitOk;
}

// ============================================================================
// Real mode — layer-0 attention over all 12 heads, bit-exact vs Phase-0 golden.
// ============================================================================

uint64_t file_size_or_absent(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    return f.is_open() ? static_cast<uint64_t>(f.tellg()) : 0;
}
std::vector<uint8_t> read_file(const std::string& path, size_t expect) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) throw std::runtime_error("cannot open " + path);
    const size_t bytes = static_cast<size_t>(f.tellg());
    if (bytes != expect) {
        throw std::runtime_error("size mismatch on " + path + ": got " +
                                 std::to_string(bytes) + " expected " + std::to_string(expect));
    }
    f.seekg(0);
    std::vector<uint8_t> buf(bytes);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
    return buf;
}

int run_real(const Options& options) {
#if !defined(GPT2_HAVE_MANIFEST)
    (void)options;
    std::cout << "SKIP: built without gpt2_manifest.h; --real requires models/gpt2/artifacts/\n";
    return kExitSkip;
#else
    const std::string dir = options.artifacts_dir;
    const std::string bin_path = dir + "/gpt2_artifacts.bin";
    const std::string qkv_path = dir + "/goldens/blk0_qkv.bin";
    const std::string ctx_path = dir + "/goldens/blk0_ctx.bin";
    if (dir.empty() || file_size_or_absent(bin_path) == 0 ||
        file_size_or_absent(qkv_path) == 0 || file_size_or_absent(ctx_path) == 0) {
        std::cout << "SKIP: gpt2 artifacts not found (looked in \"" << dir
                  << "\"); real-mode attention test skipped\n";
        return kExitSkip;
    }

    const uint32_t n_head = GPT2_N_HEAD;    // 12
    const uint32_t qkv_cols = 3u * GPT2_N_EMBD;   // 2304
    const uint32_t ctx_cols = GPT2_N_EMBD;        // 768
    const std::vector<uint8_t> qkv = read_file(qkv_path, kT * qkv_cols);
    const std::vector<uint8_t> ctx_golden = read_file(ctx_path, kT * ctx_cols);

    SimConfig config = make_config(options, GPT2_MEM_BYTES);
    config.validate();
    FunctionalModel model(config);
    load_data(model, bin_path, GPT2_ARTIFACT_BASE);
    load_lookup_table(model, SFU_IMAGE_PATH);

    const uint32_t q_base = GPT2_SCRATCH_BASE + 0x00000u;
    const uint32_t k_base = GPT2_SCRATCH_BASE + 0x01000u;
    const uint32_t v_base = GPT2_SCRATCH_BASE + 0x02000u;
    const uint32_t ctx_base = GPT2_SCRATCH_BASE + 0x03000u;
    const uint32_t params_base = GPT2_SCRATCH_BASE + 0x04000u;

    std::cout << "real attention (layer 0, " << n_head << " heads): num_warps="
              << options.num_warps << " score_M=" << GPT2_h0_score_M
              << " score_s=" << GPT2_h0_score_s << " ctx_s=" << GPT2_h0_ctx_s << "\n";

    uint64_t total_cycles = 0;
    uint32_t total_mismatches = 0;
    for (uint32_t h = 0; h < n_head; ++h) {
        // Repack this head's contiguous [T][HD] Q/K/V from the [T][2304] blob.
        for (uint32_t t = 0; t < kT; ++t) {
            for (uint32_t d = 0; d < kHD; ++d) {
                model.memory().write8(q_base + t * kHD + d, qkv[t * qkv_cols + 0u * ctx_cols + h * kHD + d]);
                model.memory().write8(k_base + t * kHD + d, qkv[t * qkv_cols + 1u * ctx_cols + h * kHD + d]);
                model.memory().write8(v_base + t * kHD + d, qkv[t * qkv_cols + 2u * ctx_cols + h * kHD + d]);
                model.memory().write8(ctx_base + t * kHD + d, 0);
            }
        }
        const uint32_t cx_m_base = GPT2_ARTIFACT_BASE + GPT2_h0_ctx_M_OFF + h * kHD * 4u;
        model.memory().write32(params_base + ATTN_PARAM_SCORE_M, static_cast<uint32_t>(GPT2_h0_score_M));
        model.memory().write32(params_base + ATTN_PARAM_SCORE_S, GPT2_h0_score_s);
        model.memory().write32(params_base + ATTN_PARAM_CX_S, GPT2_h0_ctx_s);
        model.memory().write32(params_base + ATTN_PARAM_CX_M_BASE, cx_m_base);

        LaunchResult lr;
        if (!run_one(model, config, ATTENTION_HEAD_KERNEL_ELF,
                     {q_base, k_base, v_base, ctx_base, params_base, 0u},
                     options.max_cycles, lr)) {
            std::cerr << "real head " << h << ": kernel "
                      << (lr.panicked ? "panicked" : "did not complete") << "\n";
            return lr.panicked ? kExitPanic : kExitIncomplete;
        }
        total_cycles += lr.cycles;

        uint32_t mism = 0;
        for (uint32_t t = 0; t < kT; ++t) {
            for (uint32_t d = 0; d < kHD; ++d) {
                const int8_t got = static_cast<int8_t>(model.memory().read8(ctx_base + t * kHD + d));
                const int8_t exp = static_cast<int8_t>(ctx_golden[t * ctx_cols + h * kHD + d]);
                if (got != exp) {
                    if (total_mismatches + mism < 8) {
                        std::cerr << "real head " << h << ": ctx mismatch at (" << t << "," << d
                                  << "): golden " << static_cast<int32_t>(exp) << " got "
                                  << static_cast<int32_t>(got) << "\n";
                    }
                    ++mism;
                }
            }
        }
        total_mismatches += mism;
        std::cout << "  head " << std::setw(2) << h << ": cycles=" << std::setw(8) << lr.cycles
                  << " divergent=" << lr.stats.divergent_branches
                  << (mism == 0 ? "  BIT-EXACT\n" : "  MISMATCH x" + std::to_string(mism) + "\n");
    }

    if (total_mismatches != 0) {
        std::cerr << "real: " << total_mismatches << " ctx mismatch(es) vs blk0_ctx golden\n";
        return kExitMismatch;
    }
    std::cout << "  ALL " << n_head << " heads BIT-EXACT vs goldens/blk0_ctx.bin ("
              << (n_head * kT * kHD) << " int8 values); total cycles " << total_cycles << "\n";
    return kExitOk;
#endif
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);
        return options.real_mode ? run_real(options) : run_synthetic(options);
    } catch (const std::exception& e) {
        std::cerr << "attention_head_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
