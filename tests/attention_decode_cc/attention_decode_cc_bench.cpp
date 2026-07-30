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
// T_cur values and warp counts (default 8 + adversarial 3).
//
// RUNTIME KV DEPTH (project-plans/firmly-braiding-finch.md P5). The kernel no
// longer carries a compile-time depth: the per-head KV tile-run stride and the
// per-warp score/P DRAM rows arrive as params words, so the T_cur sweep runs
// 1, 33, 65, 96, 512 and 1024 — the last being the wpe context ceiling and 10.7x
// the old SMEM-imposed 96. Each point sizes its cache for t_max = the 16-granular
// pad of ITS OWN T_cur (which is what a real harness does, and which also varies
// the runtime head stride from point to point instead of pinning it once), and the
// device map is bump-allocated at run time from those sizes.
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
#ifndef ATTENTION_DECODE_TENSOR_ELF
#define ATTENTION_DECODE_TENSOR_ELF "attention_decode_tensor_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_TENSOR_SYNTH_ELF
#define ATTENTION_DECODE_TENSOR_SYNTH_ELF "attention_decode_tensor_synth_cc_kernel.elf"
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
constexpr uint8_t kFidExp2Neg = static_cast<uint8_t>(AD_SFU_FID_EXP2NEG);      // 1
constexpr uint8_t kFidRecipNorm = static_cast<uint8_t>(AD_SFU_FID_RECIP_NORM); // 11

// The kernel's fixed geometry must match the pinned KV-cache layout helpers.
static_assert(AD_HEAD_DIM == GPT2_KV_HEAD_DIM, "head_dim must match KV layout");
static_assert(AD_N_HEAD == GPT2_KV_N_HEAD, "real ELF head count must be 12");
static_assert(AD_TILE == GPT2_KV_TILE, "tile edge must match KV layout");
static_assert(AD_T_CEILING == GPT2_DECODE_T_CEILING,
              "the kernel's contracted depth ceiling must match the layout's");
// The remaining tile-major agreement (which byte of a head's tile run holds
// element (t, d)) is checked BEHAVIORALLY and per element: this bench writes the
// device cache through gpt2_kv_elem_offset and the kernel reads it through
// ad_kv_chunk_at, so any drift between the two shows up as a context mismatch.
// The per-head tile-run STRIDE is likewise checked behaviorally: the host writes
// at gpt2_kv_head_stride(hd, t_max) spacing and passes that same value as the
// kernel's AD_PARAM_HEAD_STRIDE.

// Batched sweep upper bound on the stream count. The TENSOR arm is the reason
// this reaches the full B = 16 design point: it must be gated at every batch
// size, and — per the P6-revision finding — at batch sizes > 1 with DISTINCT
// per-stream caches, which is the configuration that catches an operand shape
// that silently mixes one stream's K into another stream's scores.
constexpr uint32_t kMaxStreams = GPT2_DECODE_MAX_STREAMS;

// One point's device map, bump-allocated at run time because every region's size
// depends on the point's cache depth (12 heads x 1024 positions x 64 = 786,432 B
// per K block per stream, vs 73,728 at the old fixed 96). The default 64 MB
// config's kernel .data/stacks are pinned to [0x03F00000, 0x04000000), so the
// arena runs from 1 MB up to that mark. Both arms share the map; the
// single-stream arm simply uses stream 0's regions.
struct PointMap {
    uint32_t qkv, k, v, kt, ctx, params, cxm, ad_scratch, ad_row_stride, end;
};

constexpr uint32_t kArenaBase = 0x00100000u;
constexpr uint32_t kArenaEnd = 0x03F00000u;

PointMap make_point_map(uint32_t n_head, uint32_t n_stream, uint32_t t_max) {
    uint32_t p = kArenaBase;
    auto alloc = [&p](uint32_t bytes) {
        const uint32_t base = p;
        p += (bytes + 127u) & ~127u;
        return base;
    };
    PointMap m{};
    m.qkv = alloc(n_stream * 3u * n_head * kHD);
    m.ctx = alloc(n_stream * n_head * kHD);
    m.params = alloc(AD_PARAM_BYTES_TENSOR);
    m.cxm = alloc(n_head * kHD * 4u);
    m.ad_row_stride = gpt2_ad_row_stride(t_max);
    m.ad_scratch = alloc(gpt2_ad_scratch_bytes(t_max, GPT2_AD_MAX_WARPS));
    const uint32_t block = gpt2_kv_block_bytes(n_head, kHD, t_max);
    m.k = alloc(n_stream * block);
    m.v = alloc(n_stream * block);
    // Kt mirror: K transposed within each tile, the AD_TENSOR arm's S = q.Kt
    // B-operand (gpt2_decode_layout.h). Allocated for every point so the two arms
    // share one map and one seeding pass.
    m.kt = alloc(n_stream * block);
    m.end = p;
    return m;
}

// Arm of the kernel under test. `batched` selects the multi-stream params words
// (both the AD_BATCHED and the AD_TENSOR builds read them); `tensor` additionally
// selects the Kt-mirror params word and lets the harness report the arm.
struct Config {
    const char* name;
    const char* elf;
    uint32_t n_head;
    bool batched;
    bool tensor = false;
};

struct Options {
    uint64_t max_cycles = 100'000'000;
    uint32_t memory_latency = SimConfig{}.external_memory_latency_cycles;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
    // Default matrix; overridable for focused runs.
    // 1/33/65 are non-multiples of the 32-wide strided-t chunk; 96 is the study
    // schedule's depth (the old compile-time ceiling); 512 and 1024 are the
    // runtime-depth points, 1024 being the wpe context ceiling (AD_T_CEILING).
    // 103 is the ragged >96 point the tensor arm's t-tile padding must survive
    // (7 t-tiles, so a 1-t-tile tail group whose HI half is entirely padded).
    std::vector<uint32_t> t_curs = {1u, 33u, 65u, 96u, 103u, 512u, 1024u};
    std::vector<uint32_t> warp_counts = {MAX_WARPS, 3u};
    // Stream counts for the batched arm (the single-stream arm is always 1).
    std::vector<uint32_t> stream_counts = {1u, 2u, 3u};
    // The TENSOR arm sweeps the real batch axis instead: B in {1,2,4,8,16}, the
    // full lockstep design point. Deep-T points drop to the low counts so the
    // matrix stays a CI-sized run (the deep points' job is the t-tile padding,
    // not the stream axis, and the stream axis is fully covered at T <= 128).
    std::vector<uint32_t> tensor_stream_counts = {1u, 2u, 4u, 8u, 16u};
    std::vector<uint32_t> tensor_deep_stream_counts = {1u, 2u};
    uint32_t tensor_deep_t = 128u;
    bool explicit_streams = false;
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
            options.tensor_stream_counts = options.stream_counts;
            options.tensor_deep_stream_counts = options.stream_counts;
            options.explicit_streams = true;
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
    // This point's cache depth: T_cur padded to the tile-major layout's 16-position
    // granularity. Every stride below (and the kernel's AD_PARAM_HEAD_STRIDE) comes
    // from it, so no two points share a geometry unless they share a depth.
    const uint32_t t_max = ((t_cur + GPT2_KV_TILE - 1u) / GPT2_KV_TILE) * GPT2_KV_TILE;
    const uint32_t block_bytes = gpt2_kv_block_bytes(n_head, kHD, t_max);
    const PointMap map = make_point_map(n_head, n_stream, t_max);
    if (map.end > kArenaEnd) {
        std::cerr << "attention_decode[" << cfg.name << ", T=" << t_cur
                  << "]: device map ends at " << map.end << ", past the arena\n";
        fail_code = kExitError;
        return false;
    }
    // Stream-0 bases + per-stream strides; the single-stream arm uses stream 0.
    const uint32_t qkv_base = map.qkv;
    const uint32_t k_base = map.k;
    const uint32_t v_base = map.v;
    const uint32_t ctx_base = map.ctx;
    const uint32_t params_base = map.params;
    const uint32_t cxm_base = map.cxm;

    // Synthetic inputs, DISTINCT PER STREAM (the stream index enters every seed)
    // so a stream-addressing mistake cannot produce a passing run.
    std::vector<std::vector<int8_t>> qkv(n_stream, std::vector<int8_t>(qkv_cols));
    // Host mirrors are LOGICAL [n_head][T_MAX][head_dim] row-major: that is what
    // the row reference consumes. The device image is the tile-major pinned
    // layout, written element-wise through gpt2_kv_elem_offset below — so the
    // bench also proves host and kernel agree on the tiling.
    const uint32_t logical_bytes = n_head * t_max * kHD;
    std::vector<std::vector<int8_t>> kcache(n_stream,
                                            std::vector<int8_t>(static_cast<size_t>(logical_bytes)));
    std::vector<std::vector<int8_t>> vcache(n_stream,
                                            std::vector<int8_t>(static_cast<size_t>(logical_bytes)));
    for (uint32_t s = 0; s < n_stream; ++s) {
        for (uint32_t c = 0; c < qkv_cols; ++c) {
            qkv[s][c] = gen_i8(0x51u + s * 0x9E37u, 0u, c);
        }
        for (uint32_t h = 0; h < n_head; ++h) {
            for (uint32_t t = 0; t < t_max; ++t) {
                const uint32_t off = (h * t_max + t) * kHD;
                for (uint32_t d = 0; d < kHD; ++d) {
                    kcache[s][off + d] = gen_i8(0x4Bu + s * 0x9E37u, h * t_max + t, d);
                    vcache[s][off + d] = gen_i8(0x56u + s * 0x9E37u, h * t_max + t, d);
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
            const int8_t* k_h = &kcache[s][h * t_max * kHD];
            const int8_t* v_h = &vcache[s][h * t_max * kHD];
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
            for (uint32_t t = 0; t < t_max; ++t) {
                for (uint32_t d = 0; d < kHD; ++d) {
                    const uint32_t off = gpt2_kv_elem_offset(h, t, d, kHD, t_max);
                    const uint32_t src = (h * t_max + t) * kHD + d;
                    model.memory().write8(k_base + s * block_bytes + off,
                                          static_cast<uint8_t>(kcache[s][src]));
                    model.memory().write8(v_base + s * block_bytes + off,
                                          static_cast<uint8_t>(vcache[s][src]));
                    // Kt mirror, from the SAME host K byte -- so a mirror/K
                    // disagreement shows up as a tensor-arm mismatch.
                    model.memory().write8(
                        map.kt + s * block_bytes +
                            gpt2_kt_elem_offset(h, t, d, kHD, t_max),
                        static_cast<uint8_t>(kcache[s][src]));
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
    if (cfg.tensor) {
        // The tensor arm streams the Kt mirror for S = q.Kt; arg1 (k_base) is
        // still passed but unread, so the two arms share one launch shape.
        model.memory().write32(params_base + AD_PARAM_KT_BASE, map.kt);
    }
    // Runtime KV depth (both arms): the per-head tile-run stride at this depth and
    // this launch's per-warp score/P DRAM rows.
    model.memory().write32(params_base + AD_PARAM_HEAD_STRIDE,
                           gpt2_kv_head_stride(kHD, t_max));
    model.memory().write32(params_base + AD_PARAM_SCORE_BASE, map.ad_scratch);
    model.memory().write32(params_base + AD_PARAM_P_BASE,
                           map.ad_scratch + GPT2_AD_MAX_WARPS * map.ad_row_stride);
    model.memory().write32(params_base + AD_PARAM_ROW_STRIDE, map.ad_row_stride);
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
        {"ten-12h", ATTENTION_DECODE_TENSOR_ELF, AD_N_HEAD, true, true},
        {"ten-2h", ATTENTION_DECODE_TENSOR_SYNTH_ELF, GPT2_KV_SYN_N_HEAD, true, true},
    };

    uint64_t total_cycles = 0;
    uint64_t total_issued = 0;
    uint64_t total_divergent = 0;
    uint32_t points = 0;

    std::cout << "attention-decode (C kernel_cc, synthetic) verification matrix\n";
    std::cout << "  head_dim=" << kHD << " T_cur ceiling=" << AD_T_CEILING
              << " (cache depth per point = T_cur padded to " << GPT2_KV_TILE << ")"
              << " memory backend=" << options.memory_backend << "\n";
    std::cout << std::left << std::setw(11) << "  config" << std::setw(7) << "T_cur"
              << std::setw(6) << "nw" << std::setw(4) << "S" << std::setw(11) << "cycles"
              << std::setw(10) << "issued" << std::setw(6) << "div" << std::setw(8) << "cq_sat"
              << "result\n";

    for (const Config& cfg : configs) {
        for (uint32_t t_cur : options.t_curs) {
            // The single-stream arm has no stream axis; the batched arm sweeps
            // its own small set; the tensor arm sweeps the real B design point,
            // trimmed at deep T (see Options).
            std::vector<uint32_t> streams{1u};
            if (cfg.tensor) {
                streams = (t_cur > options.tensor_deep_t && !options.explicit_streams)
                              ? options.tensor_deep_stream_counts
                              : options.tensor_stream_counts;
            } else if (cfg.batched) {
                streams = options.stream_counts;
            }
            if (t_cur == 0u || t_cur > AD_T_CEILING) {
                throw std::invalid_argument("t_cur must be in [1, AD_T_CEILING]");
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
