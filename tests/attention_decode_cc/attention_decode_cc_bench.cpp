// ============================================================================
// attention_decode_cc_bench.cpp — benchmark + verification harness for the C
// (kernel_cc) `attention_decode` kernel: variable-T single-row decode attention
// for ALL heads of one layer. Phase 2 of
// project-plans/quietly-caching-heron.md.
//
// SYNTHETIC-ONLY, always-run CI. Deterministic random int8 Q/K/V (Q from a
// synthetic qkv row, K/V from a synthetic KV cache in the PINNED TILE-MAJOR
// layout via gpt2_decode_layout.h helpers) + valid random score/ctx requant
// constants. The host computes the bit-exact golden in C++ via
// gpt2_golden::attention_decode_row_reference (single row, T_cur cached
// positions, no causal mask) using sfu_evaluate() on the loaded SFU image for
// EXP2NEG (fid 1) and RECIP_NORM (fid 11) — the same tables the simulator runs.
// The int8 context row is verified element-exact.
//
// The kernel's head count is a COMPILE-TIME macro (AD_N_HEAD), so the bench
// drives FOUR ELFs — the real config (12 heads) and the synthetic-small config
// (2 heads), each in the single-stream and the AD_BATCHED arm — over a matrix of
// T_cur values (1, 33, 65, 96; non-multiples of 32 and the real endpoints) and
// warp counts (default 8 + adversarial 3).
//
// BATCHED ARM (project-plans/widely-weaving-wren.md § Phase 2). The batched ELF
// covers one layer x all heads x all B lockstep decode streams in ONE launch
// over a FLATTENED (head, stream) work space; B is a runtime params word, so the
// bench sweeps n_stream in {1,2,3} against the SAME ELF. Each stream gets its own
// deterministic Q/K/V (the stream index enters the seed) and its own golden ctx
// row, so a stream-addressing mistake cannot pass. n_stream = 3 is deliberately
// a count whose flattened work space does not divide the warp count (12x3 = 36
// over 8 warps: 5 waves with a 4-warp tail), which exercises the guarded-wave
// barrier discipline in the flattened form.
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
#include "attention_decode_params.h"
#include "gpt2_decode_layout.h"

#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifndef ATTENTION_DECODE_REAL_ELF
#define ATTENTION_DECODE_REAL_ELF "attention_decode_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_SYNTH_ELF
#define ATTENTION_DECODE_SYNTH_ELF "attention_decode_synth_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_BATCH_ELF
#define ATTENTION_DECODE_BATCH_ELF "attention_decode_batch_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_BATCH_SYNTH_ELF
#define ATTENTION_DECODE_BATCH_SYNTH_ELF "attention_decode_batch_synth_cc_kernel.elf"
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

constexpr uint32_t kHD = AD_HEAD_DIM;    // 64
constexpr uint32_t kTMax = AD_T_MAX;     // 96
constexpr uint8_t kFidExp2Neg = static_cast<uint8_t>(AD_SFU_FID_EXP2NEG);      // 1
constexpr uint8_t kFidRecipNorm = static_cast<uint8_t>(AD_SFU_FID_RECIP_NORM); // 11

// The kernel's fixed geometry must match the pinned KV-cache layout helpers.
static_assert(AD_HEAD_DIM == GPT2_KV_HEAD_DIM, "head_dim must match KV layout");
static_assert(AD_T_MAX == GPT2_DECODE_T_MAX, "T_MAX must match KV layout");
static_assert(AD_N_HEAD == GPT2_KV_N_HEAD, "real ELF head count must be 12");
static_assert(AD_TILE == GPT2_KV_TILE, "tile edge must match KV layout");
static_assert(AD_HEAD_STRIDE == (AD_T_MAX / AD_TILE) * (AD_HEAD_DIM / AD_TILE) * 256u,
              "AD_HEAD_STRIDE must equal gpt2_kv_head_stride(head_dim, T_MAX)");
// The remaining tile-major agreement (which byte of a head's tile run holds
// element (t, d)) is checked BEHAVIORALLY and per element: this bench writes the
// device cache through gpt2_kv_elem_offset and the kernel reads it through
// ad_kv_chunk_at, so any drift between the two shows up as a context mismatch.

// Synthetic memory map (default 64 MB config; clear of the kernel .data/stacks
// pinned to [0x03F00000, 0x04000000)). Sized for the larger (12-head) config.
constexpr uint32_t kQkvBase = 0x00100000u;    // int8 [3*n_head*64] qkv row
constexpr uint32_t kKBase = 0x00110000u;      // int8 [n_head][T_MAX][64] K cache
constexpr uint32_t kVBase = 0x00130000u;      // int8 [n_head][T_MAX][64] V cache
constexpr uint32_t kCtxBase = 0x00150000u;    // int8 [n_head*64] ctx row
constexpr uint32_t kParamsBase = 0x00151000u; // int32 params block
constexpr uint32_t kCxmBase = 0x00152000u;    // int32 [n_head*64] ctx M

// Batched-arm map (separate from the single-stream one above so the existing
// rows' addresses — and therefore their cycle counts — are untouched). Every
// region holds kMaxStreams consecutive per-stream copies; the region spacing is
// sized for the 12-head config (block_bytes = 12*96*64 = 73,728 per stream).
constexpr uint32_t kMaxStreams = 3u;          // batched sweep upper bound
constexpr uint32_t kBQkvBase = 0x00200000u;   // int8 [S][3*n_head*64] qkv rows
constexpr uint32_t kBKBase = 0x00300000u;     // int8 [S][n_head][T_MAX][64] K
constexpr uint32_t kBVBase = 0x00500000u;     // int8 [S][n_head][T_MAX][64] V
constexpr uint32_t kBCtxBase = 0x00700000u;   // int8 [S][n_head*64] ctx rows
constexpr uint32_t kBParamsBase = 0x00710000u;  // int32 params block (8 words)
constexpr uint32_t kBCxmBase = 0x00711000u;   // int32 [n_head*64] ctx M (shared)
// Both param regions must hold the words their build reads.
static_assert(kCxmBase - kParamsBase >= AD_PARAM_BYTES, "params region too small");
static_assert(kBCxmBase - kBParamsBase >= AD_PARAM_BYTES_BATCHED,
              "batched params region too small");

struct Config {
    const char* name;
    const char* elf;
    uint32_t n_head;
    bool batched;   // AD_BATCHED build: one launch covers all (head, stream) units
};

struct Options {
    uint64_t max_cycles = 5'000'000;
    uint32_t memory_latency = SimConfig{}.external_memory_latency_cycles;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
    // Default matrix; overridable for focused runs.
    std::vector<uint32_t> t_curs = {1u, 33u, 65u, 96u};
    std::vector<uint32_t> warp_counts = {MAX_WARPS, 3u};
    // Stream counts for the batched arm (the single-stream arm is always 1).
    std::vector<uint32_t> stream_counts = {1u, 2u, 3u};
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
                      << " [--memory-latency=N] [--max-cycles=N]\n"
                      << "         [--memory-backend=<fixed|dramsim3>] [--dramsim3-config-path=<file>]\n"
                      << "         [--t-cur=N] [--num-warps=N] [--n-stream=N]\n";
            std::exit(0);
        } else if (arg.rfind("--memory-latency=", 0) == 0) {
            options.memory_latency = parse_u32(arg.substr(17), "memory-latency");
        } else if (arg.rfind("--max-cycles=", 0) == 0) {
            options.max_cycles = parse_u64(arg.substr(13), "max-cycles");
        } else if (arg.rfind("--memory-backend=", 0) == 0) {
            options.memory_backend = arg.substr(17);
        } else if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            options.dramsim3_config_path = arg.substr(23);
        } else if (arg.rfind("--t-cur=", 0) == 0) {
            options.t_curs = {parse_u32(arg.substr(8), "t-cur")};
        } else if (arg.rfind("--num-warps=", 0) == 0) {
            options.warp_counts = {parse_u32(arg.substr(12), "num-warps")};
        } else if (arg.rfind("--n-stream=", 0) == 0) {
            options.stream_counts = {parse_u32(arg.substr(11), "n-stream")};
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    return options;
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

// Layer-realistic synthetic requant constants. score_m/score_s chosen so decode
// deltas span the u16 window (a mix of railed and mid-octave p, not all-zero).
// The RECIP_NORM epilog leaves `raw` at a Q?.16 scale (mant is Q0.16), so
// raw ~ (weighted-avg V)*2^16 ~ millions; the real ctx.M/ctx.s (make_ms of
// s_v/((1<<16)*s_ctx)) is therefore ~1e9 with shift 45. cx_s=45 and cx_m in
// [3e8,7e8] keep the normalized context mostly in int8 range with occasional
// saturation. Self-consistency (golden mirrors kernel) makes the exact values
// immaterial — these just exercise the real ranges.
void gen_constants(uint32_t n_head, int32_t& score_m, uint32_t& score_s,
                   std::vector<int32_t>& cx_m, uint32_t& cx_s) {
    score_m = 2000;
    score_s = 11u;
    cx_s = 45u;
    cx_m.assign(n_head * kHD, 0);
    for (uint32_t c = 0; c < n_head * kHD; ++c) {
        const uint32_t h = mix(0xC0FFEEu + c * 40503u);
        cx_m[c] = static_cast<int32_t>(300000000u + (h % 400000000u));   // [3e8, 7e8]
    }
}

struct RunResult {
    uint64_t cycles = 0;
    uint64_t issued = 0;
    uint64_t divergent = 0;
    uint32_t mismatches = 0;
    uint32_t p_rail = 0;     // stored p == 127 across all heads
    uint32_t cq_sat = 0;     // saturated ctx bytes (|cq| == 127)
    int32_t den_min = 0;
    int32_t den_max = 0;
};

// Verify one (config, T_cur, num_warps, n_stream) point. n_stream > 1 is valid
// only for the batched arm. Returns false on kernel failure (sets *fail_code);
// mismatches surface via out.mismatches.
bool run_point(const Options& options, const Config& cfg, uint32_t t_cur,
               uint32_t num_warps, uint32_t n_stream, const LookupTable& sfu,
               RunResult& out, int& fail_code) {
    const uint32_t n_head = cfg.n_head;
    const uint32_t qkv_cols = 3u * n_head * kHD;    // [Q|K|V]; only Q is read
    const uint32_t ctx_cols = n_head * kHD;
    const uint32_t block_bytes = gpt2_kv_block_bytes(n_head, kHD, kTMax);
    // Stream-0 bases + per-stream strides. The single-stream arm keeps its
    // original map (one stream, stride irrelevant).
    const uint32_t qkv_base = cfg.batched ? kBQkvBase : kQkvBase;
    const uint32_t k_base = cfg.batched ? kBKBase : kKBase;
    const uint32_t v_base = cfg.batched ? kBVBase : kVBase;
    const uint32_t ctx_base = cfg.batched ? kBCtxBase : kCtxBase;
    const uint32_t params_base = cfg.batched ? kBParamsBase : kParamsBase;
    const uint32_t cxm_base = cfg.batched ? kBCxmBase : kCxmBase;

    // Synthetic inputs, DISTINCT PER STREAM (the stream index enters every seed)
    // so a stream-addressing mistake cannot produce a passing run.
    std::vector<std::vector<int8_t>> qkv(n_stream, std::vector<int8_t>(qkv_cols));
    // Host mirrors are LOGICAL [n_head][T_MAX][head_dim] row-major: that is what
    // the row reference consumes. The device image is the tile-major pinned
    // layout, written element-wise through gpt2_kv_elem_offset below — so the
    // bench also proves host and kernel agree on the tiling.
    const uint32_t logical_bytes = n_head * kTMax * kHD;
    std::vector<std::vector<int8_t>> kcache(n_stream,
                                            std::vector<int8_t>(static_cast<size_t>(logical_bytes)));
    std::vector<std::vector<int8_t>> vcache(n_stream,
                                            std::vector<int8_t>(static_cast<size_t>(logical_bytes)));
    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t c = 0; c < qkv_cols; ++c) {
            qkv[s][c] = gen_i8(0x51u + s * 0x9E37u, 0u, c);
        }
        for (uint32_t h = 0; h < n_head; ++h) {
            for (uint32_t t = 0; t < kTMax; ++t) {
                const uint32_t off = (h * kTMax + t) * kHD;
                for (uint32_t d = 0; d < kHD; ++d) {
                    kcache[s][off + d] = gen_i8(0x4Bu + s * 0x9E37u, h * kTMax + t, d);
                    vcache[s][off + d] = gen_i8(0x56u + s * 0x9E37u, h * kTMax + t, d);
                }
            }
        }
    }
    // Requant constants are per-LAYER, hence SHARED across streams (lockstep).
    int32_t score_m; uint32_t score_s, cx_s; std::vector<int32_t> cx_m;
    gen_constants(n_head, score_m, score_s, cx_m, cx_s);

    // Golden: one context row per stream (n_head*head_dim int8 each), per-head
    // decode reference — the batched kernel must reproduce exactly the
    // single-stream math for every (head, stream) pair.
    std::vector<int8_t> golden(static_cast<size_t>(n_stream) * ctx_cols);
    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t h = 0; h < n_head; ++h) {
            const int8_t* q_h = &qkv[s][h * kHD];                      // Q block, head h
            const int8_t* k_h = &kcache[s][h * kTMax * kHD];
            const int8_t* v_h = &vcache[s][h * kTMax * kHD];
            gpt2_golden::attention_decode_row_reference(
                q_h, k_h, v_h, t_cur, kHD, sfu, kFidExp2Neg, kFidRecipNorm, score_m,
                score_s, &cx_m[h * kHD], cx_s, &golden[s * ctx_cols + h * kHD]);
        }
    }

    SimConfig config;
    config.num_warps = num_warps;
    config.external_memory_latency_cycles = options.memory_latency;
    config.memory_backend = options.memory_backend;
    config.dramsim3_config_path = options.dramsim3_config_path;
    config.validate();
    FunctionalModel model(config);
    load_lookup_table(model, SFU_IMAGE_PATH);

    // Stage inputs (persist across the init_kernel of run_launch).
    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t c = 0; c < qkv_cols; ++c) {
            model.memory().write8(qkv_base + s * qkv_cols + c, static_cast<uint8_t>(qkv[s][c]));
        }
        // Logical -> tile-major scatter (the pinned cache layout).
        for (uint32_t h = 0; h < n_head; ++h) {
            for (uint32_t t = 0; t < kTMax; ++t) {
                for (uint32_t d = 0; d < kHD; ++d) {
                    const uint32_t off = gpt2_kv_elem_offset(h, t, d, kHD, kTMax);
                    const uint32_t src = (h * kTMax + t) * kHD + d;
                    model.memory().write8(k_base + s * block_bytes + off,
                                          static_cast<uint8_t>(kcache[s][src]));
                    model.memory().write8(v_base + s * block_bytes + off,
                                          static_cast<uint8_t>(vcache[s][src]));
                }
            }
        }
        for (uint32_t c = 0; c < ctx_cols; ++c) {
            model.memory().write8(ctx_base + s * ctx_cols + c, 0);
        }
    }
    model.memory().write32(params_base + AD_PARAM_SCORE_M, static_cast<uint32_t>(score_m));
    model.memory().write32(params_base + AD_PARAM_SCORE_S, score_s);
    model.memory().write32(params_base + AD_PARAM_CX_S, cx_s);
    model.memory().write32(params_base + AD_PARAM_CX_M_BASE, cxm_base);
    if (cfg.batched) {
        model.memory().write32(params_base + AD_PARAM_N_STREAM, n_stream);
        model.memory().write32(params_base + AD_PARAM_KV_STRIDE, block_bytes);
        model.memory().write32(params_base + AD_PARAM_QKV_STRIDE, qkv_cols);
        model.memory().write32(params_base + AD_PARAM_CTX_STRIDE, ctx_cols);
    }
    for (uint32_t c = 0; c < ctx_cols; ++c) {
        model.memory().write32(cxm_base + c * 4u, static_cast<uint32_t>(cx_m[c]));
    }

    const LaunchStep step{cfg.elf,
                          {qkv_base, k_base, v_base, ctx_base, params_base, t_cur},
                          options.max_cycles};
    const LaunchResult lr = run_launch(model, config, step);
    if (!lr.completed) {
        std::cerr << "attention_decode[" << cfg.name << ", T=" << t_cur << ", nw="
                  << num_warps << ", S=" << n_stream << "]: did not complete\n";
        fail_code = kExitIncomplete;
        return false;
    }
    if (lr.panicked) {
        std::cerr << "attention_decode[" << cfg.name << ", T=" << t_cur << ", nw="
                  << num_warps << ", S=" << n_stream << "]: panicked pc=0x" << std::hex
                  << model.panic_pc() << " cause=" << std::dec << model.panic_cause() << "\n";
        fail_code = kExitPanic;
        return false;
    }

    out.cycles = lr.cycles;
    out.issued = lr.stats.total_instructions_issued;
    out.divergent = lr.stats.divergent_branches;
    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t c = 0; c < ctx_cols; ++c) {
            const int8_t got = static_cast<int8_t>(model.memory().read8(ctx_base + s * ctx_cols + c));
            const int8_t exp = golden[s * ctx_cols + c];
            if (got != exp) {
                if (out.mismatches < 8) {
                    std::cerr << "attention_decode[" << cfg.name << ", T=" << t_cur << ", nw="
                              << num_warps << ", S=" << n_stream << "]: ctx mismatch at stream "
                              << s << " col " << c << " (head " << (c / kHD) << " d "
                              << (c % kHD) << "): expected " << static_cast<int32_t>(exp)
                              << " got " << static_cast<int32_t>(got) << "\n";
                }
                ++out.mismatches;
            }
            if (exp == 127 || exp == -127) {
                ++out.cq_sat;
            }
        }
    }
    // Golden health for the log (recompute den/p ranges cheaply per head).
    out.den_min = INT32_MAX;
    out.den_max = 0;
    return true;
}

int run(const Options& options) {
    const LookupTable sfu = load_lookup_table_image(SFU_IMAGE_PATH);
    const Config configs[] = {
        {"real-12h", ATTENTION_DECODE_REAL_ELF, AD_N_HEAD, false},              // 12
        {"synth-2h", ATTENTION_DECODE_SYNTH_ELF, GPT2_KV_SYN_N_HEAD, false},    // 2
        {"bat-12h", ATTENTION_DECODE_BATCH_ELF, AD_N_HEAD, true},
        {"bat-2h", ATTENTION_DECODE_BATCH_SYNTH_ELF, GPT2_KV_SYN_N_HEAD, true},
    };

    uint64_t total_cycles = 0;
    uint64_t total_issued = 0;
    uint64_t total_divergent = 0;
    uint32_t points = 0;

    std::cout << "attention-decode (C kernel_cc, synthetic) verification matrix\n";
    std::cout << "  head_dim=" << kHD << " T_MAX=" << kTMax
              << " memory backend=" << options.memory_backend << "\n";
    std::cout << std::left << std::setw(11) << "  config" << std::setw(7) << "T_cur"
              << std::setw(6) << "nw" << std::setw(4) << "S" << std::setw(11) << "cycles"
              << std::setw(10) << "issued" << std::setw(6) << "div" << std::setw(8) << "cq_sat"
              << "result\n";

    for (const Config& cfg : configs) {
        // The single-stream arm has no stream axis; the batched arm sweeps it.
        const std::vector<uint32_t> streams =
            cfg.batched ? options.stream_counts : std::vector<uint32_t>{1u};
        for (uint32_t t_cur : options.t_curs) {
            if (t_cur == 0u || t_cur > kTMax) {
                throw std::invalid_argument("t_cur must be in [1, T_MAX]");
            }
            for (uint32_t nw : options.warp_counts) {
                if (nw == 0u || nw > MAX_WARPS) {
                    throw std::invalid_argument("num-warps must be in [1, MAX_WARPS]");
                }
                for (uint32_t ns : streams) {
                    if (ns == 0u || ns > kMaxStreams) {
                        throw std::invalid_argument("n_stream must be in [1, kMaxStreams]");
                    }
                    RunResult r;
                    int fail_code = kExitOk;
                    if (!run_point(options, cfg, t_cur, nw, ns, sfu, r, fail_code)) {
                        return fail_code;
                    }
                    std::cout << std::left << "  " << std::setw(9) << cfg.name << std::setw(7)
                              << t_cur << std::setw(6) << nw << std::setw(4) << ns
                              << std::setw(11) << r.cycles << std::setw(10) << r.issued
                              << std::setw(6) << r.divergent << std::setw(8) << r.cq_sat
                              << (r.mismatches == 0 ? "BIT-EXACT" : "MISMATCH x" +
                                  std::to_string(r.mismatches))
                              << "\n";
                    if (r.mismatches != 0) {
                        std::cerr << "attention_decode: " << r.mismatches
                                  << " ctx mismatch(es) [" << cfg.name << ", T=" << t_cur
                                  << ", nw=" << nw << ", S=" << ns << "]\n";
                        return kExitMismatch;
                    }
                    if (r.divergent != 0) {
                        std::cerr << "attention_decode: runtime divergence " << r.divergent
                                  << " != 0 [" << cfg.name << ", T=" << t_cur << ", nw=" << nw
                                  << ", S=" << ns << "]\n";
                        return kExitMismatch;
                    }
                    total_cycles += r.cycles;
                    total_issued += r.issued;
                    total_divergent += r.divergent;
                    ++points;
                }
            }
        }
    }

    std::cout << "  ---------------------------------------------------------------\n";
    std::cout << "  points: " << points << "  total cycles: " << total_cycles << "\n";
    std::cout << "  divergent branches (runtime lane splits): " << total_divergent
              << (total_divergent == 0 ? " (control stayed warp-uniform)\n" : "\n");
    std::cout << "  ctx rows verified element-exact vs the in-C++ golden "
                 "(EXP2NEG+RECIP_NORM via sfu_evaluate)\n";
    // run_workload_benchmarks.sh parses "  cycles:" / "  issued instructions:".
    std::cout << "  cycles: " << total_cycles << "\n";
    std::cout << "  issued instructions: " << total_issued << "\n";
    return kExitOk;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        return run(parse_options(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "attention_decode_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
