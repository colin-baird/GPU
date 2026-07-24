// ============================================================================
// gpt2_prefill_chain.h — the shared GPT-2 prefill launch-chain infrastructure,
// factored out of gpt2_prefill_cc_bench.cpp so BOTH the prefill bench and the
// decode bench (tests/gpt2_decode_cc/, project-plans/quietly-caching-heron.md
// Phase 1) drive the identical 13-stage transformer-block chain against one
// persistent FunctionalModel. Behavior-preserving extraction: the prefill bench
// composes exactly the same routines it defined inline before.
//
// What lives here (mode-agnostic): option parsing, file helpers, cycle-class
// accounting (Agg / Cls), the per-layer runtime-constant / buffer / ELF
// descriptors (LayerRT / BlockBufs / BlockDims / ChainElfs), the single-launch
// wrapper (do_launch), the 13-stage block chain (run_block), and the golden
// compare helper. What stays in each bench .cpp: real weight loading + gating,
// the synthetic-small config + C++ golden, and main().
//
// QKV HOOK: run_block takes an optional `after_qkv` callback invoked right after
// the qkv requant stage (stage 3), when the int8 qkv buffer holds Q|K|V for all
// T rows. The decode bench uses it to harvest K/V columns into the KV cache; the
// prefill bench passes nothing (default no-op), so its behavior is unchanged.
//
// Header-only, C++17. Names live in namespace gpt2_chain.
// ============================================================================
#ifndef GPT2_PREFILL_CHAIN_H
#define GPT2_PREFILL_CHAIN_H

#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"

#include "../common/launch_sequencer.h"
#include "attention_head_params.h"
#include "requant_epilog_params.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpt2_chain {

using namespace gpu_sim;

// ---- exit codes ------------------------------------------------------------
constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitIncomplete = 2;
constexpr int kExitPanic = 3;
constexpr int kExitMismatch = 4;
constexpr int kExitSkip = 77;

constexpr double kFabricMHz = 150.0;  // DE-10 fabric clock (tools/roofline_matmul.py)

// LN fixed-point layout (recipe-locked: n>=128, in_bits=16 -> p=16, Q=28).
constexpr uint32_t kLnP = 16;
constexpr uint32_t kLnQ = 28;
constexpr uint8_t kFidRsqrt = 3;
constexpr uint8_t kFidExp2Neg = 1;
constexpr uint8_t kFidRecipNorm = 11;
constexpr uint8_t kFidGelu = 5;

// ---- options ---------------------------------------------------------------
struct Options {
    bool real_mode = false;
    uint32_t num_warps = MAX_WARPS;
    uint64_t max_cycles = 200'000'000;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
    std::string artifacts_dir;
};

inline Options parse_options(int argc, char* argv[], const char* default_artifacts_dir) {
    Options o;
    o.artifacts_dir = default_artifacts_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cerr << "Usage: " << argv[0]
                      << " [--real] [--num-warps=N] [--max-cycles=N]\n"
                      << "         [--memory-backend=<fixed|dramsim3>] [--dramsim3-config-path=<file>]\n"
                      << "         [--artifacts-dir=<dir>]\n";
            std::exit(0);
        } else if (arg == "--real") {
            o.real_mode = true;
        } else if (arg.rfind("--num-warps=", 0) == 0) {
            o.num_warps = static_cast<uint32_t>(std::stoul(arg.substr(12), nullptr, 0));
        } else if (arg.rfind("--max-cycles=", 0) == 0) {
            o.max_cycles = std::stoull(arg.substr(13), nullptr, 0);
        } else if (arg.rfind("--memory-backend=", 0) == 0) {
            o.memory_backend = arg.substr(17);
        } else if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            o.dramsim3_config_path = arg.substr(23);
        } else if (arg.rfind("--artifacts-dir=", 0) == 0) {
            o.artifacts_dir = arg.substr(16);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    // matmul_shared tiles the warp grid only at {1,2,3,4,8}.
    const bool ok = o.num_warps == 1 || o.num_warps == 2 || o.num_warps == 3 ||
                    o.num_warps == 4 || o.num_warps == 8;
    if (!ok) {
        throw std::invalid_argument(
            "--num-warps must be in {1,2,3,4,8} (matmul_shared warp-grid constraint)");
    }
    return o;
}

// ---- file helpers ----------------------------------------------------------
inline uint64_t file_size_or_absent(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    return f.is_open() ? static_cast<uint64_t>(f.tellg()) : 0;
}

inline std::vector<uint8_t> read_file(const std::string& path, size_t expect) {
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

// Transpose the artifact's row-major [out][in] int8 weight slice at byte offset
// `off` into a row-major [in][out] region at dst (matmul_shared reads B as plain
// row-major [K][N]). Generic weight-prep used by both the prefill and decode
// real drivers (the HPS-DMA weight-prep analog, not simulated fabric traffic).
inline void load_weight_transposed(const std::string& bin, uint32_t off, uint32_t out_f,
                                   uint32_t in_f, uint32_t dst, FlatMemory& mem) {
    std::ifstream f(bin, std::ios::binary);
    if (!f.is_open()) throw std::runtime_error("cannot open " + bin);
    std::vector<int8_t> src(static_cast<size_t>(out_f) * in_f);
    f.seekg(off);
    f.read(reinterpret_cast<char*>(src.data()), static_cast<std::streamsize>(src.size()));
    for (uint32_t o = 0; o < out_f; ++o) {
        const int8_t* r = &src[static_cast<size_t>(o) * in_f];
        for (uint32_t i = 0; i < in_f; ++i) {
            mem.write8(dst + i * out_f + o, static_cast<uint8_t>(r[i]));
        }
    }
}

// ---- cycle-class accounting ------------------------------------------------
enum class Cls { Matmul, Attention, Epilog, LN, Resid, NumClasses };
constexpr int kNumCls = static_cast<int>(Cls::NumClasses);
inline const char* cls_name(Cls c) {
    switch (c) {
        case Cls::Matmul: return "matmul";
        case Cls::Attention: return "attention";
        case Cls::Epilog: return "epilog";
        case Cls::LN: return "LN";
        case Cls::Resid: return "resid";
        default: return "?";
    }
}

struct Agg {
    uint64_t cycles = 0, issued = 0;
    uint64_t tensor_tile = 0, twait = 0, barriers = 0, divergent = 0;
    std::array<uint64_t, kNumCls> cls_cycles{};
    std::array<uint64_t, kNumCls> cls_div{};
    void add(const LaunchResult& lr, Cls c) {
        cycles += lr.cycles;
        issued += lr.stats.total_instructions_issued;
        tensor_tile += lr.stats.tensor_tile_cycles;
        twait += lr.stats.twait_stall_cycles;
        barriers += lr.stats.barrier_arrivals;
        divergent += lr.stats.divergent_branches;
        cls_cycles[static_cast<int>(c)] += lr.cycles;
        cls_div[static_cast<int>(c)] += lr.stats.divergent_branches;
    }
};

// ---- shared per-layer chain descriptors ------------------------------------
// Absolute DRAM addresses + scalars for one layer, resolved from either the
// manifest (real) or host-generated constant buffers (synth).
struct LayerRT {
    uint32_t ln1_mln, ln1_bq, ln1_s, ln1_eps;
    uint32_t qkv_wt, qkv_bias, qkv_m, qkv_s;
    int32_t  score_m; uint32_t score_s, ctx_s, ctx_m;
    uint32_t proj_wt, proj_bias, proj_m, proj_s;
    int32_t  resid1_m16h, resid1_m16a; uint32_t resid1_s16;
    uint32_t ln2_mln, ln2_bq, ln2_s, ln2_eps;
    uint32_t fc1_wt, fc1_bias, fc1_m, fc1_s;
    uint32_t gelu_m, gelu_s;
    uint32_t fc2_wt, fc2_bias, fc2_m, fc2_s;
    int32_t  resid2_m16h, resid2_m16a; uint32_t resid2_s16;
};

struct BlockBufs {
    uint32_t resid_cur, resid1, post_ln, qkvC, qkv, qHead, kHead, vHead, ctxHead,
             ctx, projC, attn_out, fc1C, gelu, fc2C, mlp_out, attn_params, rq_params;
};
struct BlockDims { uint32_t C, QKV_N, FF, T, n_head, hd; };
struct ChainElfs {
    std::string ln, attn, matmul, rq_plain, rq_gelu, resid;
};

// Optional post-qkv-requant hook (see header comment). Invoked once per layer,
// right after the int8 qkv buffer (bufs.qkv) is fully written.
using QkvHook = std::function<void()>;

inline bool g_failed = false;

// Run one launch, accumulate into agg (class c), return completed && !panicked.
inline bool do_launch(FunctionalModel& model, SimConfig& config, const std::string& elf,
                      const std::array<uint32_t, 6>& args, uint64_t max_cycles, Cls c,
                      Agg& agg, const char* stage) {
    const LaunchStep step{elf, args, max_cycles};
    const LaunchResult lr = run_launch(model, config, step);
    agg.add(lr, c);
    if (!lr.completed || lr.panicked) {
        std::cerr << "  stage '" << stage << "': kernel "
                  << (lr.panicked ? "panicked" : "did not complete") << "\n";
        g_failed = true;
        return false;
    }
    return true;
}

// The 13-stage block chain for ONE layer, writing the next residual into
// bufs.resid_cur. Returns per-layer cycles via `agg`. `after_qkv`, if set, is
// invoked right after the qkv requant stage (bufs.qkv holds int8 Q|K|V).
inline void run_block(FunctionalModel& model, SimConfig& config, const Options& opt,
                      const BlockDims& d, const BlockBufs& b, const ChainElfs& elf,
                      const LayerRT& L, Agg& agg, const QkvHook& after_qkv = {}) {
    const uint32_t T = d.T, C = d.C, QKV_N = d.QKV_N, FF = d.FF;
    auto& mem = model.memory();
    auto write_rq = [&](uint32_t bias, uint32_t m, uint32_t gm) {
        mem.write32(b.rq_params + RQ_PARAM_BIAS, bias);
        mem.write32(b.rq_params + RQ_PARAM_M, m);
        mem.write32(b.rq_params + RQ_PARAM_GELU_M, gm);
    };

    // 1 ln1: resid_cur(i16) -> post_ln(i8)
    do_launch(model, config, elf.ln,
              {b.resid_cur, b.post_ln, L.ln1_mln, L.ln1_bq, L.ln1_s, L.ln1_eps},
              opt.max_cycles, Cls::LN, agg, "ln1");
    // 2 qkv matmul: post_ln . qkvW -> qkvC(i32)
    do_launch(model, config, elf.matmul, {b.post_ln, L.qkv_wt, b.qkvC, T, QKV_N, C},
              opt.max_cycles, Cls::Matmul, agg, "qkv matmul");
    // 3 qkv requant -> qkv(i8)
    write_rq(L.qkv_bias, L.qkv_m, 0);
    do_launch(model, config, elf.rq_plain, {b.qkvC, b.qkv, b.rq_params, QKV_N, L.qkv_s, 0},
              opt.max_cycles, Cls::Epilog, agg, "qkv requant");
    // qkv HOOK: bufs.qkv now holds int8 Q|K|V for all T rows (decode K/V harvest).
    if (after_qkv) after_qkv();
    // 4 attention x n_head: qkv -> ctx(i8)
    for (uint32_t h = 0; h < d.n_head; ++h) {
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t row = t * QKV_N;
            for (uint32_t di = 0; di < d.hd; ++di) {
                mem.write8(b.qHead + t * d.hd + di, mem.read8(b.qkv + row + 0u * C + h * d.hd + di));
                mem.write8(b.kHead + t * d.hd + di, mem.read8(b.qkv + row + 1u * C + h * d.hd + di));
                mem.write8(b.vHead + t * d.hd + di, mem.read8(b.qkv + row + 2u * C + h * d.hd + di));
            }
        }
        mem.write32(b.attn_params + ATTN_PARAM_SCORE_M, static_cast<uint32_t>(L.score_m));
        mem.write32(b.attn_params + ATTN_PARAM_SCORE_S, L.score_s);
        mem.write32(b.attn_params + ATTN_PARAM_CX_S, L.ctx_s);
        mem.write32(b.attn_params + ATTN_PARAM_CX_M_BASE, L.ctx_m + h * d.hd * 4u);
        if (!do_launch(model, config, elf.attn,
                       {b.qHead, b.kHead, b.vHead, b.ctxHead, b.attn_params, 0},
                       opt.max_cycles, Cls::Attention, agg, "attention")) {
            return;
        }
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t di = 0; di < d.hd; ++di) {
                mem.write8(b.ctx + t * C + h * d.hd + di, mem.read8(b.ctxHead + t * d.hd + di));
            }
        }
    }
    // 5 proj matmul: ctx . projW -> projC(i32)
    do_launch(model, config, elf.matmul, {b.ctx, L.proj_wt, b.projC, T, C, C},
              opt.max_cycles, Cls::Matmul, agg, "proj matmul");
    // 6 proj requant -> attn_out(i8)
    write_rq(L.proj_bias, L.proj_m, 0);
    do_launch(model, config, elf.rq_plain, {b.projC, b.attn_out, b.rq_params, C, L.proj_s, 0},
              opt.max_cycles, Cls::Epilog, agg, "proj requant");
    // 7 resid add 1: resid_cur + attn_out -> resid1(i16)
    do_launch(model, config, elf.resid,
              {b.resid_cur, b.attn_out, b.resid1,
               static_cast<uint32_t>(L.resid1_m16h), static_cast<uint32_t>(L.resid1_m16a),
               L.resid1_s16},
              opt.max_cycles, Cls::Resid, agg, "resid1");
    // 8 ln2: resid1 -> post_ln(i8)
    do_launch(model, config, elf.ln,
              {b.resid1, b.post_ln, L.ln2_mln, L.ln2_bq, L.ln2_s, L.ln2_eps},
              opt.max_cycles, Cls::LN, agg, "ln2");
    // 9 fc1 matmul: post_ln . fc1W -> fc1C(i32)
    do_launch(model, config, elf.matmul, {b.post_ln, L.fc1_wt, b.fc1C, T, FF, C},
              opt.max_cycles, Cls::Matmul, agg, "fc1 matmul");
    // 10 fc1 gelu -> gelu(i8)
    write_rq(L.fc1_bias, L.fc1_m, L.gelu_m);
    {
        const uint32_t shifts = L.fc1_s | (L.gelu_s << 16);
        do_launch(model, config, elf.rq_gelu, {b.fc1C, b.gelu, b.rq_params, FF, shifts, 0},
                  opt.max_cycles, Cls::Epilog, agg, "fc1 gelu");
    }
    // 11 fc2 matmul: gelu . fc2W -> fc2C(i32)
    do_launch(model, config, elf.matmul, {b.gelu, L.fc2_wt, b.fc2C, T, C, FF},
              opt.max_cycles, Cls::Matmul, agg, "fc2 matmul");
    // 12 fc2 requant -> mlp_out(i8)
    write_rq(L.fc2_bias, L.fc2_m, 0);
    do_launch(model, config, elf.rq_plain, {b.fc2C, b.mlp_out, b.rq_params, C, L.fc2_s, 0},
              opt.max_cycles, Cls::Epilog, agg, "fc2 requant");
    // 13 resid add 2: resid1 + mlp_out -> resid_cur(i16) [next layer input]
    do_launch(model, config, elf.resid,
              {b.resid1, b.mlp_out, b.resid_cur,
               static_cast<uint32_t>(L.resid2_m16h), static_cast<uint32_t>(L.resid2_m16a),
               L.resid2_s16},
              opt.max_cycles, Cls::Resid, agg, "resid2");
}

template <typename T>
inline uint32_t compare_region(FunctionalModel& model, uint32_t base,
                               const std::vector<uint8_t>& golden, uint32_t count,
                               const char* name) {
    uint32_t mism = 0;
    const T* g = reinterpret_cast<const T*>(golden.data());
    for (uint32_t i = 0; i < count; ++i) {
        T got = sizeof(T) == 1 ? static_cast<T>(model.memory().read8(base + i))
                               : static_cast<T>(model.memory().read16(base + i * 2u));
        if (got != g[i]) {
            if (mism < 4) {
                std::cerr << "  " << name << " mismatch at " << i << ": golden "
                          << static_cast<int64_t>(g[i]) << " got " << static_cast<int64_t>(got) << "\n";
            }
            ++mism;
        }
    }
    return mism;
}

}  // namespace gpt2_chain

#endif  // GPT2_PREFILL_CHAIN_H
