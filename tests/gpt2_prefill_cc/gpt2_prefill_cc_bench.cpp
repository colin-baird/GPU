// ============================================================================
// gpt2_prefill_cc_bench.cpp — GPT-2 124M full prefill, Phase 4 (the deliverable)
// of project-plans/precious-tumbling-melody.md. Chains all 12 transformer
// blocks + ln_f + lm_head as fine-grained host launches via the launch
// sequencer, generalizing the Phase-3 gpt2_block chain over a runtime layer
// loop (per-layer constants from the h0..h11 manifest macros via
// gpt2_layer_consts.h).
//
// TWO MODES:
//
//   REAL (--real; CTest gpt2_prefill_cc_real, SKIP 77 without weights): loads
//     gpt2_artifacts.bin, pre-transposes all 12 layers' + lm_head weights, reads
//     study_tokens.bin, computes the embedding residual on-device (launch 0),
//     runs the 12-layer chain, ln_f, and lm_head, then verifies the last token's
//     int32 logits BIT-EXACT vs study_logits_i32.bin and argmax == 262 (' the',
//     the float model's top-1). Per-layer gating vs the blkL goldens; per-layer
//     cycle table + stage-class breakdown + tokens/s at 150 MHz.
//
//   SYNTH (default; CTest gpt2_prefill_cc_synth + _w3, always runs): a small
//     2-layer d_model=128 (2 heads) d_ff=512 vocab=256 config with deterministic
//     host-generated weights/constants, end-to-end through the SAME launch chain,
//     verified against a C++ golden composed from the shared per-stage golden
//     routines (tests/common/gpt2_stage_goldens.h). Covers sequencing +
//     inter-stage wiring (embedding is skipped: starts from a synthetic int16
//     residual). Emits cycles / issued for run_workload_benchmarks.sh.
//
// EMBEDDING DECISION (real mode): option (a) — a real prefill starts from token
// ids. The h0.resid golden IS the embedding output: h = sat16(sra_round(wte_q[id]
// * emb.M16_1, emb.s16) + sra_round(wpe_q[pos] * emb.M16_2, emb.s16)). This is
// EXACTLY the resid_add16 kernel's math (int16 carry * M16h + int8 delta * M16a,
// summed then sat16). So the host GATHERS wte_q[id[t]] (sign-extended to int16)
// and wpe_q[t] (int8) into two operand buffers — pure address arithmetic, the
// HPS-DMA gather analog, mirroring the head-slice repack the block bench already
// does host-side — and launch 0 runs the EXISTING resid_add16 ELF over them with
// (emb.M16_1, emb.M16_2, emb.s16). Zero new kernels; the arithmetic runs on the
// SM. The result is gated bit-exact vs goldens/h0_resid.bin.
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch, 77 skip.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include "../common/gpt2_stage_goldens.h"
#include "../common/launch_sequencer.h"
#include "attention_head_params.h"
#include "requant_epilog_params.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(GPT2_HAVE_MANIFEST)
#include "gpt2_layout.h"
#include "gpt2_manifest.h"
#include "gpt2_layer_consts.h"
#include "gpt2_prefill_layout.h"
#endif

#ifndef LAYERNORM_FULL_ELF
#define LAYERNORM_FULL_ELF "layernorm_full_cc_kernel.elf"
#endif
#ifndef ATTENTION_HEAD_ELF
#define ATTENTION_HEAD_ELF "attention_head_cc_kernel.elf"
#endif
#ifndef MATMUL_SHARED_ELF
#define MATMUL_SHARED_ELF "matmul_shared_cc_kernel.elf"
#endif
#ifndef REQUANT_PLAIN_ELF
#define REQUANT_PLAIN_ELF "requant_epilog_plain_cc_kernel.elf"
#endif
#ifndef REQUANT_GELU_ELF
#define REQUANT_GELU_ELF "requant_epilog_gelu_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_ELF
#define RESID_ADD16_ELF "resid_add16_cc_kernel.elf"
#endif
// Synthetic-small (d_model=128 / d_ff=512) re-dimensioned variant ELFs.
#ifndef LAYERNORM_FULL_SYNTH_ELF
#define LAYERNORM_FULL_SYNTH_ELF "layernorm_full_synth_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_SYNTH_ELF
#define RESID_ADD16_SYNTH_ELF "resid_add16_synth_cc_kernel.elf"
#endif
#ifndef SFU_IMAGE_PATH
#define SFU_IMAGE_PATH "sfu_gpt2_image.bin"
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

constexpr double kFabricMHz = 150.0;  // DE-10 fabric clock (tools/roofline_matmul.py)

// LN fixed-point layout (recipe-locked: n>=128, in_bits=16 -> p=16, Q=28).
constexpr uint32_t kLnP = 16;
constexpr uint32_t kLnQ = 28;
constexpr uint8_t kFidRsqrt = 3;
constexpr uint8_t kFidExp2Neg = 1;
constexpr uint8_t kFidRecipNorm = 11;
constexpr uint8_t kFidGelu = 5;

struct Options {
    bool real_mode = false;
    uint32_t num_warps = MAX_WARPS;
    uint64_t max_cycles = 200'000'000;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
    std::string artifacts_dir = GPT2_ARTIFACTS_DIR;
};

Options parse_options(int argc, char* argv[]) {
    Options o;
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

// ---- cycle-class accounting ------------------------------------------------
enum class Cls { Matmul, Attention, Epilog, LN, Resid, NumClasses };
constexpr int kNumCls = static_cast<int>(Cls::NumClasses);
const char* cls_name(Cls c) {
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

// ---- shared per-layer chain -------------------------------------------------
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

bool g_failed = false;

// Run one launch, accumulate into agg (class c), return completed && !panicked.
bool do_launch(FunctionalModel& model, SimConfig& config, const std::string& elf,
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
// bufs.resid_cur. Returns per-layer cycles via `agg`.
void run_block(FunctionalModel& model, SimConfig& config, const Options& opt,
               const BlockDims& d, const BlockBufs& b, const ChainElfs& elf,
               const LayerRT& L, Agg& agg) {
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
uint32_t compare_region(FunctionalModel& model, uint32_t base,
                        const std::vector<uint8_t>& golden, uint32_t count, const char* name) {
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

}  // namespace

// The real 12-layer chain needs the generated manifest (offsets + per-layer
// constants); it is compiled only when present. The synthetic mode below owns
// its constants and always builds — so a weights-free checkout still runs the
// synth CI bench and SKIPs only --real.
#if defined(GPT2_HAVE_MANIFEST)

namespace {

// Transpose the artifact's row-major [out][in] int8 weight slice at byte offset
// `off` into a row-major [in][out] region at dst_base.
void load_weight_transposed(const std::string& bin, uint32_t off, uint32_t out_f,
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

// ============================================================================
// REAL MODE — full 12-layer GPT-2 124M prefill, bit-exact to the Phase-0 model.
// ============================================================================
int run_real(const Options& opt) {
    using namespace gpt2_prefill;
    const std::string dir = opt.artifacts_dir;
    const std::string bin = dir + "/gpt2_artifacts.bin";
    const std::string gdir = dir + "/goldens/";
    if (dir.empty() || file_size_or_absent(bin) == 0 ||
        file_size_or_absent(gdir + "h0_resid.bin") == 0 ||
        file_size_or_absent(dir + "/study_tokens.bin") == 0) {
        std::cout << "SKIP: gpt2 artifacts not found (looked in \"" << dir
                  << "\"); gpt2_prefill real bench skipped\n";
        return kExitSkip;
    }

    const uint32_t AB = GPT2_ARTIFACT_BASE;
    const auto tokens_raw = read_file(dir + "/study_tokens.bin", kT * 4u);
    const int32_t* tokens = reinterpret_cast<const int32_t*>(tokens_raw.data());
    const auto g_logits = read_file(dir + "/study_logits_i32.bin", kVocabTrue * 4u);
    const auto g_h0 = read_file(gdir + "h0_resid.bin", kT * kC * 2u);
    const auto g_lnf = read_file(gdir + "ln_f.bin", kT * kC);

    SimConfig config;
    config.num_warps = opt.num_warps;
    config.external_memory_size_bytes = GPT2_MEM_BYTES;
    config.memory_backend = opt.memory_backend;
    config.dramsim3_config_path = opt.dramsim3_config_path;
    config.validate();
    FunctionalModel model(config);
    load_data(model, bin, AB);
    load_lookup_table(model, SFU_IMAGE_PATH);
    auto& mem = model.memory();

    std::cout << "gpt2_prefill (12 layers, real weights): num_warps=" << opt.num_warps
              << " backend=" << opt.memory_backend << "\n";
    std::cout << "  pre-transposing weights (12 layers + lm_head, one-time HPS-DMA analog)...\n";
    for (uint32_t Lr = 0; Lr < kNLayer; ++Lr) {
        const auto& c = kLayer[Lr];
        load_weight_transposed(bin, c.qkv_wq_off, kQkvN, kC, layer_qkv_wt(Lr), mem);
        load_weight_transposed(bin, c.proj_wq_off, kC, kC, layer_proj_wt(Lr), mem);
        load_weight_transposed(bin, c.fc1_wq_off, kFF, kC, layer_fc1_wt(Lr), mem);
        load_weight_transposed(bin, c.fc2_wq_off, kC, kFF, layer_fc2_wt(Lr), mem);
    }
    // lm_head weight [out=vocab_pad][in=C] -> [in=C][out=vocab_pad].
    load_weight_transposed(bin, GPT2_lm_Wq_OFF, kVocabPad, kC, kLmWt, mem);

    // ---- Launch 0: embedding gather + requant via resid_add16 --------------
    // Gather wte_q[id[t]] (sign-extended int16) and wpe_q[t] (int8), then run
    // resid_add16(wte, wpe, resid_cur, emb.M16_1, emb.M16_2, emb.s16) == h0.resid.
    for (uint32_t t = 0; t < kT; ++t) {
        const uint32_t id = static_cast<uint32_t>(tokens[t]);
        const uint32_t wte_row = AB + GPT2_wte_q_OFF + id * kC;
        const uint32_t wpe_row = AB + GPT2_wpe_q_OFF + t * kC;
        for (uint32_t ci = 0; ci < kC; ++ci) {
            const int8_t w = static_cast<int8_t>(mem.read8(wte_row + ci));
            mem.write16(kEmbWte + (t * kC + ci) * 2u, static_cast<uint16_t>(static_cast<int16_t>(w)));
            mem.write8(kEmbWpe + t * kC + ci, mem.read8(wpe_row + ci));
        }
    }
    Agg emb_agg;
    {
        const std::array<uint32_t, 6> args{kEmbWte, kEmbWpe, kResidCur,
                                           static_cast<uint32_t>(GPT2_emb_M16_1),
                                           static_cast<uint32_t>(GPT2_emb_M16_2), GPT2_emb_s16};
        const LaunchStep step{RESID_ADD16_ELF, args, opt.max_cycles};
        const LaunchResult lr = run_launch(model, config, step);
        emb_agg.add(lr, Cls::Resid);
        if (!lr.completed || lr.panicked) {
            std::cerr << "  embedding launch failed\n";
            return lr.panicked ? kExitPanic : kExitIncomplete;
        }
    }
    const uint32_t emb_mism = compare_region<int16_t>(model, kResidCur, g_h0, kT * kC, "h0.resid");
    std::cout << "  launch 0 embedding (resid_add16 gather+requant): "
              << (emb_mism == 0 ? "BIT-EXACT vs h0.resid" : "MISMATCH") << "\n";
    if (emb_mism != 0) return kExitMismatch;

    // ---- 12-layer chain ----------------------------------------------------
    const BlockDims dims{kC, kQkvN, kFF, kT, kNHead, kHD};
    const BlockBufs bufs{kResidCur, kResid1, kPostLn, kQkvC, kQkv, kQHead, kKHead,
                         kVHead, kCtxHead, kCtx, kProjC, kAttnOut, kFc1C, kGelu,
                         kFc2C, kMlpOut, kAttnParams, kRqParams};
    const ChainElfs elfs{LAYERNORM_FULL_ELF, ATTENTION_HEAD_ELF, MATMUL_SHARED_ELF,
                         REQUANT_PLAIN_ELF, REQUANT_GELU_ELF, RESID_ADD16_ELF};

    std::vector<Agg> layer_agg(kNLayer);
    Agg total;
    // Fold the embedding launch (resid class) into the totals.
    total.cycles += emb_agg.cycles;
    total.issued += emb_agg.issued;
    total.cls_cycles[static_cast<int>(Cls::Resid)] += emb_agg.cycles;
    for (uint32_t Lr = 0; Lr < kNLayer; ++Lr) {
        const auto& c = kLayer[Lr];
        LayerRT L{
            AB + c.ln1_mln_off, AB + c.ln1_bq_off, c.ln1_s, c.ln1_eps_ssq,
            layer_qkv_wt(Lr), AB + c.qkv_bias_off, AB + c.qkv_m_off, c.qkv_s,
            c.score_m, c.score_s, c.ctx_s, AB + c.ctx_m_off,
            layer_proj_wt(Lr), AB + c.proj_bias_off, AB + c.proj_m_off, c.proj_s,
            c.resid1_m16h, c.resid1_m16a, c.resid1_s16,
            AB + c.ln2_mln_off, AB + c.ln2_bq_off, c.ln2_s, c.ln2_eps_ssq,
            layer_fc1_wt(Lr), AB + c.fc1_bias_off, AB + c.fc1_m_off, c.fc1_s,
            AB + c.gelu_m_off, c.gelu_s,
            layer_fc2_wt(Lr), AB + c.fc2_bias_off, AB + c.fc2_m_off, c.fc2_s,
            c.resid2_m16h, c.resid2_m16a, c.resid2_s16,
        };
        Agg& a = layer_agg[Lr];
        run_block(model, config, opt, dims, bufs, elfs, L, a);
        if (g_failed) {
            std::cerr << "  layer " << Lr << " chain failed\n";
            return kExitIncomplete;
        }
        // Per-layer gate: resid1 + resid2 vs blkL goldens (full 13-stage compare
        // for L=0 is covered by gpt2_block_cc; here we gate the residual carries).
        const std::string p = gdir + "blk" + std::to_string(Lr);
        const auto g_r1 = read_file(p + "_resid1.bin", kT * kC * 2u);
        const auto g_r2 = read_file(p + "_resid2.bin", kT * kC * 2u);
        const uint32_t m1 = compare_region<int16_t>(model, kResid1, g_r1, kT * kC, "resid1");
        const uint32_t m2 = compare_region<int16_t>(model, kResidCur, g_r2, kT * kC, "resid2");
        std::cout << "  layer " << std::setw(2) << Lr << ": cycles=" << std::setw(9) << a.cycles
                  << "  resid1 " << (m1 == 0 ? "OK" : "FAIL") << "  resid2 "
                  << (m2 == 0 ? "OK" : "FAIL") << "\n";
        if (m1 != 0 || m2 != 0) return kExitMismatch;
        // Fold into totals.
        total.cycles += a.cycles; total.issued += a.issued; total.tensor_tile += a.tensor_tile;
        total.twait += a.twait; total.barriers += a.barriers; total.divergent += a.divergent;
        for (int ci = 0; ci < kNumCls; ++ci) total.cls_cycles[ci] += a.cls_cycles[ci];
    }

    // ---- ln_f + lm_head ----------------------------------------------------
    Agg lnf_agg, lm_agg;
    do_launch(model, config, LAYERNORM_FULL_ELF,
              {kResidCur, kLnf, AB + GPT2_lnf_Mln_OFF, AB + GPT2_lnf_bq_OFF,
               GPT2_lnf_s, GPT2_lnf_eps_ssq},
              opt.max_cycles, Cls::LN, lnf_agg, "ln_f");
    if (g_failed) return kExitIncomplete;
    const uint32_t lnf_mism = compare_region<int8_t>(model, kLnf, g_lnf, kT * kC, "ln_f");
    std::cout << "  ln_f: cycles=" << lnf_agg.cycles << "  "
              << (lnf_mism == 0 ? "BIT-EXACT vs ln_f golden" : "MISMATCH") << "\n";
    if (lnf_mism != 0) return kExitMismatch;

    // lm_head: raw int32 logits (sep_lm; NO requant). M=T, N=vocab_pad, K=C.
    do_launch(model, config, MATMUL_SHARED_ELF, {kLnf, kLmWt, kLmC, kT, kVocabPad, kC},
              opt.max_cycles, Cls::Matmul, lm_agg, "lm_head");
    if (g_failed) return kExitIncomplete;
    std::cout << "  lm_head: cycles=" << lm_agg.cycles << "\n";

    // Compare the LAST token's first vocab_true int32 logits bit-exact.
    const uint32_t last_row = (kT - 1u) * kVocabPad;
    const int32_t* gl = reinterpret_cast<const int32_t*>(g_logits.data());
    uint32_t logit_mism = 0;
    for (uint32_t v = 0; v < kVocabTrue; ++v) {
        const int32_t got = static_cast<int32_t>(mem.read32(kLmC + (last_row + v) * 4u));
        if (got != gl[v] && logit_mism < 4) {
            std::cerr << "  logit mismatch at " << v << ": golden " << gl[v] << " got " << got << "\n";
        }
        logit_mism += (got != gl[v]);
    }

    // argmax over the TRUE vocab (pad columns emit logit 0 and must be excluded).
    int32_t best = INT32_MIN; uint32_t best_id = 0;
    std::vector<std::pair<int32_t, uint32_t>> top;
    top.reserve(kVocabTrue);
    for (uint32_t v = 0; v < kVocabTrue; ++v) {
        const int32_t got = static_cast<int32_t>(mem.read32(kLmC + (last_row + v) * 4u));
        top.emplace_back(got, v);
        if (got > best) { best = got; best_id = v; }
    }
    std::partial_sort(top.begin(), top.begin() + 10, top.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    // Fold ln_f + lm_head into totals.
    for (Agg* a : {&lnf_agg, &lm_agg}) {
        total.cycles += a->cycles; total.issued += a->issued; total.tensor_tile += a->tensor_tile;
        total.twait += a->twait; total.barriers += a->barriers; total.divergent += a->divergent;
        for (int ci = 0; ci < kNumCls; ++ci) total.cls_cycles[ci] += a->cls_cycles[ci];
    }

    // ---- report ------------------------------------------------------------
    std::cout << "\nPER-LAYER CYCLE TABLE\n";
    std::cout << "  " << std::left << std::setw(8) << "layer" << std::right << std::setw(12)
              << "cycles" << std::setw(7) << "%tot" << "\n";
    for (uint32_t Lr = 0; Lr < kNLayer; ++Lr) {
        const double pct = 100.0 * static_cast<double>(layer_agg[Lr].cycles) /
                           static_cast<double>(total.cycles);
        std::cout << "  " << std::left << std::setw(8) << Lr << std::right << std::setw(12)
                  << layer_agg[Lr].cycles << std::fixed << std::setprecision(1)
                  << std::setw(6) << pct << "%\n";
    }
    std::cout << "  " << std::left << std::setw(8) << "embed" << std::right << std::setw(12)
              << emb_agg.cycles << "\n";
    std::cout << "  " << std::left << std::setw(8) << "ln_f" << std::right << std::setw(12)
              << lnf_agg.cycles << "\n";
    std::cout << "  " << std::left << std::setw(8) << "lm_head" << std::right << std::setw(12)
              << lm_agg.cycles << "\n";
    std::cout << "  " << std::left << std::setw(8) << "TOTAL" << std::right << std::setw(12)
              << total.cycles << "\n";

    std::cout << "\nSTAGE-CLASS BREAKDOWN (share of total cycles)\n";
    for (int ci = 0; ci < kNumCls; ++ci) {
        const double pct = 100.0 * static_cast<double>(total.cls_cycles[ci]) /
                           static_cast<double>(total.cycles);
        std::cout << "  " << std::left << std::setw(10) << cls_name(static_cast<Cls>(ci))
                  << std::right << std::setw(12) << total.cls_cycles[ci] << std::fixed
                  << std::setprecision(1) << std::setw(6) << pct << "%\n";
    }

    const double cyc_per_tok = static_cast<double>(total.cycles) / static_cast<double>(kT);
    const double tok_per_s = kFabricMHz * 1e6 / cyc_per_tok;
    std::cout << "\nPERF SUMMARY (" << opt.num_warps << " warps, " << opt.memory_backend
              << " backend)\n";
    std::cout << "  total cycles: " << total.cycles << "\n";
    std::cout << "  tensor tile-cycles: " << total.tensor_tile << "  twait: " << total.twait
              << "  barriers: " << total.barriers << "  runtime divergence: " << total.divergent << "\n";
    std::cout << "  cycles/token: " << std::fixed << std::setprecision(1) << cyc_per_tok << "\n";
    std::cout << "  tokens/s @ " << kFabricMHz << " MHz fabric clock (tools/roofline_matmul.py): "
              << std::setprecision(1) << tok_per_s << "\n";

    // ---- verdict -----------------------------------------------------------
    std::cout << "\nLOGITS (last token, verified bit-exact vs study_logits_i32.bin)\n";
    std::cout << "  logit mismatches (of " << kVocabTrue << "): " << logit_mism << "\n";
    std::cout << "  argmax token id = " << best_id << " (int32 logit " << best << ")\n";
    std::cout << "  top-10 (token_id : int32_logit):\n";
    for (int i = 0; i < 10; ++i) {
        std::cout << "    " << std::setw(2) << (i + 1) << ". id " << std::setw(6)
                  << top[i].second << " : " << top[i].first << "\n";
    }

    if (logit_mism != 0) {
        std::cerr << "\ngpt2_prefill: logits NOT bit-exact (" << logit_mism << " mismatches)\n";
        return kExitMismatch;
    }
    if (best_id != 262u) {
        std::cerr << "\ngpt2_prefill: argmax " << best_id << " != 262 (' the')\n";
        return kExitMismatch;
    }
    std::cout << "\n  RESULT gpt2_prefill_cc PASS  (last-token logits bit-exact; argmax 262 == "
                 "float model top-1 ' the')\n";
    return kExitOk;
}

}  // namespace
#endif  // GPT2_HAVE_MANIFEST

// ============================================================================
// SYNTHETIC-SMALL MODE — 2 layers, d_model=128, d_ff=512, vocab=256, T=64.
// End-to-end through the SAME launch chain; C++ golden from the shared stage
// goldens. Always runs (no weights). Requires the re-dimensioned synth ELFs.
// ============================================================================
namespace {

uint32_t sy_mix(uint32_t h) {
    h ^= h >> 15; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}
int8_t sy_i8(uint32_t seed) { return static_cast<int8_t>(static_cast<int32_t>(sy_mix(seed) % 255u) - 127); }

int run_synth(const Options& opt) {
    // --- small config ---
    constexpr uint32_t T = 64, C = 128, NHEAD = 2, HD = 64, FF = 512, VOCAB = 256, NL = 2;
    constexpr uint32_t QKV_N = 3u * C;
    const LookupTable sfu = load_lookup_table_image(SFU_IMAGE_PATH);

    // --- DRAM map (64 MB config; clear of kernel .data/stacks @ [0x03F00000,...)) ---
    uint32_t p = 0x00100000u;
    auto alloc = [&](uint32_t bytes) { uint32_t b = p; p += (bytes + 127u) & ~127u; return b; };
    // transposed weights (per layer) + lm_head
    struct LW { uint32_t qkv, proj, fc1, fc2; };
    std::vector<LW> lw(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        lw[L].qkv = alloc(C * QKV_N); lw[L].proj = alloc(C * C);
        lw[L].fc1 = alloc(C * FF); lw[L].fc2 = alloc(FF * C);
    }
    const uint32_t lmWt = alloc(C * VOCAB);
    // per-layer constant arrays (host-generated, in DRAM)
    struct LC {
        uint32_t ln1_mln, ln1_bq, ln2_mln, ln2_bq, qkv_bias, qkv_M, proj_bias, proj_M,
                 fc1_bias, fc1_M, gelu_M, fc2_bias, fc2_M, ctx_M;
    };
    std::vector<LC> lc(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        lc[L] = {alloc(C * 4), alloc(C * 4), alloc(C * 4), alloc(C * 4), alloc(QKV_N * 4),
                 alloc(QKV_N * 4), alloc(C * 4), alloc(C * 4), alloc(FF * 4), alloc(FF * 4),
                 alloc(FF * 4), alloc(C * 4), alloc(C * 4), alloc(C * 4)};
    }
    const uint32_t lnf_mln = alloc(C * 4), lnf_bq = alloc(C * 4);
    // activation buffers
    const uint32_t resid_cur = alloc(T * C * 2), resid1 = alloc(T * C * 2);
    const uint32_t post_ln = alloc(T * C), qkvC = alloc(T * QKV_N * 4), qkv = alloc(T * QKV_N);
    const uint32_t qHead = alloc(T * HD), kHead = alloc(T * HD), vHead = alloc(T * HD), ctxHead = alloc(T * HD);
    const uint32_t ctx = alloc(T * C), projC = alloc(T * C * 4), attn_out = alloc(T * C);
    const uint32_t fc1C = alloc(T * FF * 4), gelu = alloc(T * FF), fc2C = alloc(T * C * 4), mlp_out = alloc(T * C);
    const uint32_t lnf = alloc(T * C), lmC = alloc(T * VOCAB * 4);
    const uint32_t attn_params = alloc(128), rq_params = alloc(128);
    // All scratch is bump-allocated from 0x00100000 upward; the kernel_cc linker
    // pins code/.data/stacks to [0x03F00000, 0x04000000), so keep the DEFAULT
    // 64 MB external memory (shrinking it below the stack region panics every
    // kernel). The synth footprint (~2 MB) sits far below the stacks.
    if (p >= 0x03F00000u) {
        std::cerr << "synth: scratch (" << p << ") collides with kernel stacks\n";
        return kExitError;
    }

    SimConfig config;
    config.num_warps = opt.num_warps;
    config.memory_backend = opt.memory_backend;
    config.dramsim3_config_path = opt.dramsim3_config_path;
    config.validate();
    FunctionalModel model(config);
    load_lookup_table(model, SFU_IMAGE_PATH);
    auto& mem = model.memory();

    // --- deterministic synthetic weights + constants ---
    // int8 weights row-major [in][out] directly (no transpose needed; we own them).
    auto gen_wt = [&](uint32_t base, uint32_t in_f, uint32_t out_f, uint32_t seed,
                      std::vector<int8_t>& host) {
        host.resize(static_cast<size_t>(in_f) * out_f);
        for (uint32_t i = 0; i < in_f; ++i)
            for (uint32_t o = 0; o < out_f; ++o) {
                const int8_t w = sy_i8(seed + i * 131u + o * 977u);
                host[i * out_f + o] = w;
                mem.write8(base + i * out_f + o, static_cast<uint8_t>(w));
            }
    };
    // per-column M ~1e9 (positive), bias small; LN Mln ~ small positive; shifts.
    auto gen_M = [&](uint32_t base, uint32_t n, uint32_t seed, std::vector<int32_t>& host) {
        host.resize(n);
        for (uint32_t c = 0; c < n; ++c) {
            host[c] = static_cast<int32_t>(1000000000u + (sy_mix(seed ^ (c * 40503u)) % 800000000u));
            mem.write32(base + c * 4u, static_cast<uint32_t>(host[c]));
        }
    };
    auto gen_bias = [&](uint32_t base, uint32_t n, uint32_t seed, std::vector<int32_t>& host) {
        host.resize(n);
        for (uint32_t c = 0; c < n; ++c) {
            host[c] = static_cast<int32_t>(sy_mix(seed + c * 2654435761u) % 4001u) - 2000;
            mem.write32(base + c * 4u, static_cast<uint32_t>(host[c]));
        }
    };
    auto gen_lnmln = [&](uint32_t base, uint32_t seed, std::vector<int32_t>& host) {
        host.resize(C);
        for (uint32_t c = 0; c < C; ++c) {
            // ~[0.0010,0.0030] folded to shift s (kSynLnS below): M < 2^30.
            const double m = 0.0010 + 0.0020 * (static_cast<double>(sy_mix(seed + c) % 1000u) / 1000.0);
            host[c] = static_cast<int32_t>(std::llround(m * static_cast<double>(1u << 30)));
            mem.write32(base + c * 4u, static_cast<uint32_t>(host[c]));
        }
    };
    auto gen_lnbq = [&](uint32_t base, uint32_t seed, std::vector<int32_t>& host) {
        host.resize(C);
        for (uint32_t c = 0; c < C; ++c) {
            host[c] = static_cast<int32_t>(sy_mix(seed + c * 40503u) % 61u) - 30;
            mem.write32(base + c * 4u, static_cast<uint32_t>(host[c]));
        }
    };

    // Shifts / attention constants (self-consistent: golden mirrors kernel).
    const uint32_t kLnS = 30, kQkvS = 22, kProjS = 22, kFc1S = 20, kGeluS = 20, kFc2S = 22;
    const uint32_t kEps = 0;
    const int32_t kScoreM = 1632463904; const uint32_t kScoreS = 30, kCtxS = 45;
    const int32_t kResid1H = 1077045, kResid1A = 1077748313; const uint32_t kResid1S = 22;
    const int32_t kResid2H = 764720, kResid2A = 1075888625; const uint32_t kResid2S = 22;

    // Host-side mirrors of the weights/constants for the golden.
    struct HW { std::vector<int8_t> qkv, proj, fc1, fc2; };
    std::vector<HW> hw(NL);
    struct HC {
        std::vector<int32_t> ln1_mln, ln1_bq, ln2_mln, ln2_bq, qkv_bias, qkv_M, proj_bias,
            proj_M, fc1_bias, fc1_M, gelu_M, fc2_bias, fc2_M, ctx_M;
    };
    std::vector<HC> hc(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        gen_wt(lw[L].qkv, C, QKV_N, 0x1000u + L * 7u, hw[L].qkv);
        gen_wt(lw[L].proj, C, C, 0x2000u + L * 7u, hw[L].proj);
        gen_wt(lw[L].fc1, C, FF, 0x3000u + L * 7u, hw[L].fc1);
        gen_wt(lw[L].fc2, FF, C, 0x4000u + L * 7u, hw[L].fc2);
        gen_lnmln(lc[L].ln1_mln, 0x11u + L, hc[L].ln1_mln);
        gen_lnbq(lc[L].ln1_bq, 0x12u + L, hc[L].ln1_bq);
        gen_lnmln(lc[L].ln2_mln, 0x13u + L, hc[L].ln2_mln);
        gen_lnbq(lc[L].ln2_bq, 0x14u + L, hc[L].ln2_bq);
        gen_bias(lc[L].qkv_bias, QKV_N, 0x21u + L, hc[L].qkv_bias);
        gen_M(lc[L].qkv_M, QKV_N, 0x22u + L, hc[L].qkv_M);
        gen_bias(lc[L].proj_bias, C, 0x23u + L, hc[L].proj_bias);
        gen_M(lc[L].proj_M, C, 0x24u + L, hc[L].proj_M);
        gen_bias(lc[L].fc1_bias, FF, 0x25u + L, hc[L].fc1_bias);
        gen_M(lc[L].fc1_M, FF, 0x26u + L, hc[L].fc1_M);
        gen_M(lc[L].gelu_M, FF, 0x27u + L, hc[L].gelu_M);
        gen_bias(lc[L].fc2_bias, C, 0x28u + L, hc[L].fc2_bias);
        gen_M(lc[L].fc2_M, C, 0x29u + L, hc[L].fc2_M);
        gen_M(lc[L].ctx_M, C, 0x2Au + L, hc[L].ctx_M);
    }
    std::vector<int8_t> lm_host; gen_wt(lmWt, C, VOCAB, 0x5000u, lm_host);
    std::vector<int32_t> lnf_mln_h, lnf_bq_h;
    gen_lnmln(lnf_mln, 0x31u, lnf_mln_h); gen_lnbq(lnf_bq, 0x32u, lnf_bq_h);

    // --- initial synthetic residual (int16, moderate range) ---
    std::vector<int16_t> resid(T * C);
    for (uint32_t i = 0; i < T * C; ++i) {
        resid[i] = static_cast<int16_t>(static_cast<int32_t>(sy_mix(0xBEEFu + i * 131u) % 4001u) - 2000);
        mem.write16(resid_cur + i * 2u, static_cast<uint16_t>(resid[i]));
    }

    // ============================ C++ GOLDEN ============================
    using namespace gpt2_golden;
    std::vector<int16_t> gr(resid);   // running residual carry
    auto ln_row = [&](const int16_t* x, const std::vector<int32_t>& mln,
                      const std::vector<int32_t>& bq, uint32_t s, int8_t* out) {
        ln_reference_row(x, C, kLnP, kLnQ, mln.data(), bq.data(), s, kEps, sfu, kFidRsqrt, out);
    };
    for (uint32_t L = 0; L < NL; ++L) {
        std::vector<int8_t> pln(T * C);
        for (uint32_t t = 0; t < T; ++t) ln_row(&gr[t * C], hc[L].ln1_mln, hc[L].ln1_bq, kLnS, &pln[t * C]);
        std::vector<int32_t> qc(T * QKV_N);
        matmul_i32(pln.data(), hw[L].qkv.data(), T, QKV_N, C, qc.data());
        std::vector<int8_t> q8(T * QKV_N);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < QKV_N; ++c)
            q8[t * QKV_N + c] = requant_plain_elem(qc[t * QKV_N + c], hc[L].qkv_bias[c], hc[L].qkv_M[c], kQkvS);
        std::vector<int8_t> gctx(T * C);
        for (uint32_t h = 0; h < NHEAD; ++h) {
            std::vector<int8_t> qh(T * HD), kh(T * HD), vh(T * HD), ch(T * HD);
            for (uint32_t t = 0; t < T; ++t) for (uint32_t di = 0; di < HD; ++di) {
                qh[t * HD + di] = q8[t * QKV_N + 0u * C + h * HD + di];
                kh[t * HD + di] = q8[t * QKV_N + 1u * C + h * HD + di];
                vh[t * HD + di] = q8[t * QKV_N + 2u * C + h * HD + di];
            }
            attention_head_reference(qh.data(), kh.data(), vh.data(), T, HD, sfu, kFidExp2Neg,
                                     kFidRecipNorm, kScoreM, kScoreS, &hc[L].ctx_M[h * HD], kCtxS, ch.data());
            for (uint32_t t = 0; t < T; ++t) for (uint32_t di = 0; di < HD; ++di)
                gctx[t * C + h * HD + di] = ch[t * HD + di];
        }
        std::vector<int32_t> pc(T * C);
        matmul_i32(gctx.data(), hw[L].proj.data(), T, C, C, pc.data());
        std::vector<int8_t> ao(T * C);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < C; ++c)
            ao[t * C + c] = requant_plain_elem(pc[t * C + c], hc[L].proj_bias[c], hc[L].proj_M[c], kProjS);
        std::vector<int16_t> r1(T * C);
        for (uint32_t i = 0; i < T * C; ++i) r1[i] = resid_add16_elem(gr[i], ao[i], kResid1H, kResid1A, kResid1S);
        std::vector<int8_t> pln2(T * C);
        for (uint32_t t = 0; t < T; ++t) ln_row(&r1[t * C], hc[L].ln2_mln, hc[L].ln2_bq, kLnS, &pln2[t * C]);
        std::vector<int32_t> f1(T * FF);
        matmul_i32(pln2.data(), hw[L].fc1.data(), T, FF, C, f1.data());
        std::vector<int8_t> gl(T * FF);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < FF; ++c)
            gl[t * FF + c] = requant_gelu_elem(f1[t * FF + c], hc[L].fc1_bias[c], hc[L].fc1_M[c], kFc1S,
                                               hc[L].gelu_M[c], kGeluS, sfu, kFidGelu);
        std::vector<int32_t> f2(T * C);
        matmul_i32(gl.data(), hw[L].fc2.data(), T, C, FF, f2.data());
        std::vector<int8_t> mo(T * C);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < C; ++c)
            mo[t * C + c] = requant_plain_elem(f2[t * C + c], hc[L].fc2_bias[c], hc[L].fc2_M[c], kFc2S);
        for (uint32_t i = 0; i < T * C; ++i) gr[i] = resid_add16_elem(r1[i], mo[i], kResid2H, kResid2A, kResid2S);
    }
    std::vector<int8_t> glnf(T * C);
    for (uint32_t t = 0; t < T; ++t) ln_row(&gr[t * C], lnf_mln_h, lnf_bq_h, kLnS, &glnf[t * C]);
    std::vector<int32_t> glogit(T * VOCAB);
    matmul_i32(glnf.data(), lm_host.data(), T, VOCAB, C, glogit.data());

    // ============================ DEVICE CHAIN ============================
    const BlockDims dims{C, QKV_N, FF, T, NHEAD, HD};
    const BlockBufs bufs{resid_cur, resid1, post_ln, qkvC, qkv, qHead, kHead, vHead, ctxHead,
                         ctx, projC, attn_out, fc1C, gelu, fc2C, mlp_out, attn_params, rq_params};
    const ChainElfs elfs{LAYERNORM_FULL_SYNTH_ELF, ATTENTION_HEAD_ELF, MATMUL_SHARED_ELF,
                         REQUANT_PLAIN_ELF, REQUANT_GELU_ELF, RESID_ADD16_SYNTH_ELF};
    Agg total;
    for (uint32_t L = 0; L < NL; ++L) {
        LayerRT Lr{
            lc[L].ln1_mln, lc[L].ln1_bq, kLnS, kEps,
            lw[L].qkv, lc[L].qkv_bias, lc[L].qkv_M, kQkvS,
            kScoreM, kScoreS, kCtxS, lc[L].ctx_M,
            lw[L].proj, lc[L].proj_bias, lc[L].proj_M, kProjS,
            kResid1H, kResid1A, kResid1S,
            lc[L].ln2_mln, lc[L].ln2_bq, kLnS, kEps,
            lw[L].fc1, lc[L].fc1_bias, lc[L].fc1_M, kFc1S,
            lc[L].gelu_M, kGeluS,
            lw[L].fc2, lc[L].fc2_bias, lc[L].fc2_M, kFc2S,
            kResid2H, kResid2A, kResid2S,
        };
        run_block(model, config, opt, dims, bufs, elfs, Lr, total);
        if (g_failed) { std::cerr << "synth: layer " << L << " failed\n"; return kExitIncomplete; }
    }
    do_launch(model, config, LAYERNORM_FULL_SYNTH_ELF,
              {resid_cur, lnf, lnf_mln, lnf_bq, kLnS, kEps}, opt.max_cycles, Cls::LN, total, "ln_f");
    if (g_failed) return kExitIncomplete;
    do_launch(model, config, MATMUL_SHARED_ELF, {lnf, lmWt, lmC, T, VOCAB, C},
              opt.max_cycles, Cls::Matmul, total, "lm_head");
    if (g_failed) return kExitIncomplete;

    // ---- verify end-to-end vs the C++ golden ----
    uint32_t mism = 0;
    for (uint32_t i = 0; i < T * C; ++i) {
        const int16_t got = static_cast<int16_t>(mem.read16(resid_cur + i * 2u));
        if (got != gr[i] && mism < 4)
            std::cerr << "  resid2 mismatch at " << i << ": golden " << gr[i] << " got " << got << "\n";
        mism += (got != gr[i]);
    }
    uint32_t lnf_m = 0;
    for (uint32_t i = 0; i < T * C; ++i)
        lnf_m += (static_cast<int8_t>(mem.read8(lnf + i)) != glnf[i]);
    uint32_t logit_m = 0;
    for (uint32_t i = 0; i < T * VOCAB; ++i)
        logit_m += (static_cast<int32_t>(mem.read32(lmC + i * 4u)) != glogit[i]);

    // device argmax (last row) vs golden argmax.
    int32_t dbest = INT32_MIN, gbest = INT32_MIN; uint32_t dbid = 0, gbid = 0;
    for (uint32_t v = 0; v < VOCAB; ++v) {
        const int32_t dv = static_cast<int32_t>(mem.read32(lmC + ((T - 1u) * VOCAB + v) * 4u));
        const int32_t gv = glogit[(T - 1u) * VOCAB + v];
        if (dv > dbest) { dbest = dv; dbid = v; }
        if (gv > gbest) { gbest = gv; gbid = v; }
    }

    std::cout << "gpt2_prefill (C kernel_cc, synthetic-small: " << NL << " layers, d_model="
              << C << ", d_ff=" << FF << ", vocab=" << VOCAB << ", T=" << T << ") verified\n";
    std::cout << "  resident warps: " << opt.num_warps << "\n";
    std::cout << "  memory backend: " << opt.memory_backend << "\n";
    std::cout << "  resid2 mismatches: " << mism << "  ln_f mismatches: " << lnf_m
              << "  logit mismatches: " << logit_m << "\n";
    std::cout << "  device argmax id=" << dbid << " golden argmax id=" << gbid << "\n";
    // Divergence lives entirely in the LN class: the sat8 output clamp is a
    // lane-varying hammock (correctly reconverged via SETRPC/JOIN) that rails on
    // this deliberately adversarial synthetic residual. Real GPT-2 LN outputs
    // stay in int8 range, so the real prefill / block bench report LN divergence
    // 0 -- the synth simply also exercises the reconvergence path.
    std::cout << "  runtime divergence: " << total.divergent
              << " (all in LN sat8 clamp on adversarial synthetic data; correctly "
                 "reconverged)\n";
    std::cout << "  runtime divergence by class:";
    for (int ci = 0; ci < kNumCls; ++ci)
        std::cout << " " << cls_name(static_cast<Cls>(ci)) << "=" << total.cls_div[ci];
    std::cout << "\n";
    if (mism != 0 || lnf_m != 0 || logit_m != 0 || dbid != gbid) {
        std::cerr << "gpt2_prefill synth: MISMATCH vs C++ golden\n";
        return kExitMismatch;
    }
    // canonical metric lines for run_workload_benchmarks.sh
    std::cout << "  cycles: " << total.cycles << "\n";
    std::cout << "  issued instructions: " << total.issued << "\n";
    std::cout << "  RESULT gpt2_prefill_cc PASS (end-to-end synthetic bit-exact vs C++ golden)\n";
    return kExitOk;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.real_mode) {
#if defined(GPT2_HAVE_MANIFEST)
            return run_real(options);
#else
            std::cout << "SKIP: --real requires gpt2_manifest.h (models/gpt2/artifacts/)\n";
            return kExitSkip;
#endif
        }
        return run_synth(options);
    } catch (const std::exception& e) {
        std::cerr << "gpt2_prefill_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
