// ============================================================================
// gpt2_block_cc_bench.cpp — GPT-2 block-0 end-to-end, Phase 3 of
// project-plans/precious-tumbling-melody.md. Chains ONE full transformer block
// (real layer-0 weights) as fine-grained host launches via the launch
// sequencer, and after EVERY stage compares the full output buffer element-exact
// against its Phase-0 integer-domain golden.
//
// REAL-ONLY BY DESIGN. This bench has no synthetic C++ golden: a whole-block
// golden would just re-implement the Phase-0 fixed-point model
// (tools/gpt2_model.py `fixed_forward`), which the .bin goldens already capture
// bit-exactly. It therefore SKIPs (exit 77) whenever models/gpt2/artifacts/ is
// absent. The per-stage building blocks each carry their own synthetic,
// weights-free CI bench (layernorm_full_cc, attention_head_cc, matmul_shared_cc,
// requant_epilog_cc, resid_add16_cc); this bench proves they compose into a
// bit-exact block.
//
// STAGE CHAIN (each its own launch; golden compared after each):
//   1  ln1              layernorm_full : h0.resid(i16) -> blk0_post_ln1(i8)
//   2  qkv matmul       matmul_shared  : post_ln1 . qkvW^T -> i32 C
//   3  qkv requant      requant PLAIN  : -> blk0_qkv(i8 [64][2304])
//   4  attention x12    attention_head : per-head -> blk0_ctx(i8 [64][768])
//   5  proj matmul      matmul_shared  : ctx . projW^T -> i32 C
//   6  proj requant     requant PLAIN  : -> blk0_attn_out(i8)
//   7  resid add 1      resid_add16    : h0.resid + attn_out -> blk0_resid1(i16)
//   8  ln2              layernorm_full : resid1 -> blk0_post_ln2(i8)
//   9  fc1 matmul       matmul_shared  : post_ln2 . fc1W^T -> i32 C
//   10 fc1 gelu         requant GELU   : -> blk0_gelu(i8 [64][3072])
//   11 fc2 matmul       matmul_shared  : gelu . fc2W^T -> i32 C
//   12 fc2 requant      requant PLAIN  : -> blk0_mlp_out(i8)
//   13 resid add 2      resid_add16    : resid1 + mlp_out -> blk0_resid2(i16)  [HEADLINE]
//
// MATMUL REUSE. matmul_shared runs UNCHANGED for the four projections. It reads
// A and B as plain row-major INT8 and writes C as raw int32 ([M][N]), with M/N/K
// as RUNTIME args -> ONE ELF covers all four shapes (no per-shape builds). B is
// the weight TRANSPOSED [in][out] (built at load time from the [out][in] blob) —
// NOT pack_weight_tiles (that 256-B tiling is for the older gemv-style kernels;
// matmul_shared stages sub-tiles from a row-major source itself). At 8 warps all
// four shapes satisfy matmul_shared's constraints (M%64==0 with M=64, N%128==0
// for N in {2304,768,3072}, K%64==0 for K in {768,3072}).
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch, 77 skip.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include "../common/elementwise_row_args.h"
#include "../common/launch_sequencer.h"
#include "attention_head_params.h"
#include "requant_epilog_params.h"

#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#if defined(GPT2_HAVE_MANIFEST)
#include "gpt2_layout.h"
#include "gpt2_manifest.h"
#include "gpt2_block_layout.h"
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

struct Options {
    uint32_t num_warps = MAX_WARPS;
    uint64_t max_cycles = 100'000'000;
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
                      << " [--num-warps=N] [--max-cycles=N] [--memory-backend=<fixed|dramsim3>]\n"
                      << "         [--dramsim3-config-path=<file>] [--artifacts-dir=<dir>]\n";
            std::exit(0);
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
    // matmul_shared tiles the warp grid only at {1,2,3,4,8}; the block bench
    // inherits that constraint (every other kernel handles any count).
    const bool ok_warps = o.num_warps == 1 || o.num_warps == 2 || o.num_warps == 3 ||
                          o.num_warps == 4 || o.num_warps == 8;
    if (!ok_warps) {
        throw std::invalid_argument(
            "--num-warps must be in {1,2,3,4,8} (matmul_shared warp-grid constraint)");
    }
    return o;
}

uint64_t file_size_or_absent(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    return f.is_open() ? static_cast<uint64_t>(f.tellg()) : 0;
}

}  // namespace

#if !defined(GPT2_HAVE_MANIFEST)

int main(int, char*[]) {
    std::cout << "SKIP: built without gpt2_manifest.h; gpt2_block_cc_real requires "
                 "models/gpt2/artifacts/\n";
    return kExitSkip;
}

#else  // GPT2_HAVE_MANIFEST

namespace {

// ---- golden / file helpers -------------------------------------------------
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

// Transpose the artifact's row-major [out][in] INT8 weight into a row-major
// [in][out] region in scratch (matmul_shared's B operand). Reads the slice from
// the .bin at byte offset `off`.
void load_weight_transposed(const std::string& bin_path, uint32_t off,
                            uint32_t out_f, uint32_t in_f, uint32_t dst_base,
                            FlatMemory& mem) {
    std::ifstream f(bin_path, std::ios::binary);
    if (!f.is_open()) throw std::runtime_error("cannot open " + bin_path);
    std::vector<int8_t> src(static_cast<size_t>(out_f) * in_f);
    f.seekg(off);
    f.read(reinterpret_cast<char*>(src.data()),
           static_cast<std::streamsize>(src.size()));
    for (uint32_t o = 0; o < out_f; ++o) {
        const int8_t* row = &src[static_cast<size_t>(o) * in_f];
        for (uint32_t i = 0; i < in_f; ++i) {
            mem.write8(dst_base + i * out_f + o, static_cast<uint8_t>(row[i]));
        }
    }
}

// ---- per-stage bookkeeping -------------------------------------------------
struct StageRec {
    std::string name;
    uint64_t cycles = 0;
    uint32_t mismatches = 0;   // UINT32_MAX == not compared this stage
    // aggregated Stats highlights (summed across a stage's launches)
    uint64_t tensor_tile = 0;
    uint64_t sfu_busy = 0;
    uint64_t mul_busy = 0;
    uint64_t twait = 0;
    uint64_t barriers = 0;
    uint64_t divergent = 0;
};

void accumulate(StageRec& s, const LaunchResult& lr) {
    s.cycles += lr.cycles;
    s.tensor_tile += lr.stats.tensor_tile_cycles;
    s.sfu_busy += lr.stats.sfu_stats.busy_cycles;
    s.mul_busy += lr.stats.mul_stats.busy_cycles;
    s.twait += lr.stats.twait_stall_cycles;
    s.barriers += lr.stats.barrier_arrivals;
    s.divergent += lr.stats.divergent_branches;
}

// Compare a scratch region against a golden byte buffer element-exact.
template <typename T>
uint32_t compare_region(FunctionalModel& model, uint32_t base,
                        const std::vector<uint8_t>& golden, uint32_t count,
                        const char* name) {
    uint32_t mism = 0;
    const T* g = reinterpret_cast<const T*>(golden.data());
    for (uint32_t i = 0; i < count; ++i) {
        T got;
        if (sizeof(T) == 1) {
            got = static_cast<T>(model.memory().read8(base + i));
        } else {
            got = static_cast<T>(model.memory().read16(base + i * 2u));
        }
        if (got != g[i]) {
            if (mism < 6) {
                std::cerr << "  " << name << " mismatch at " << i << ": golden "
                          << static_cast<int64_t>(g[i]) << " got "
                          << static_cast<int64_t>(got) << "\n";
            }
            ++mism;
        }
    }
    return mism;
}

int run_real(const Options& options) {
    using namespace gpt2_block;
    const std::string dir = options.artifacts_dir;
    const std::string bin = dir + "/gpt2_artifacts.bin";
    const std::string gdir = dir + "/goldens/";
    if (dir.empty() || file_size_or_absent(bin) == 0 ||
        file_size_or_absent(gdir + "h0_resid.bin") == 0) {
        std::cout << "SKIP: gpt2 artifacts not found (looked in \"" << dir
                  << "\"); gpt2_block real bench skipped\n";
        return kExitSkip;
    }

    const uint32_t C = GPT2_N_EMBD;        // 768
    const uint32_t QKV_N = 3u * C;          // 2304
    const uint32_t FF = 4u * C;             // 3072
    const uint32_t T = GPT2_SEQ_LEN;        // 64
    const uint32_t n_head = GPT2_N_HEAD;    // 12
    const uint32_t hd = GPT2_HEAD_DIM;      // 64

    // Goldens (raw bytes; int8 unless noted int16).
    const auto g_h0resid = read_file(gdir + "h0_resid.bin", T * C * 2);       // i16 input
    const auto g_post_ln1 = read_file(gdir + "blk0_post_ln1.bin", T * C);
    const auto g_qkv = read_file(gdir + "blk0_qkv.bin", T * QKV_N);
    const auto g_ctx = read_file(gdir + "blk0_ctx.bin", T * C);
    const auto g_attn_out = read_file(gdir + "blk0_attn_out.bin", T * C);
    const auto g_resid1 = read_file(gdir + "blk0_resid1.bin", T * C * 2);     // i16
    const auto g_post_ln2 = read_file(gdir + "blk0_post_ln2.bin", T * C);
    const auto g_gelu = read_file(gdir + "blk0_gelu.bin", T * FF);
    const auto g_mlp_out = read_file(gdir + "blk0_mlp_out.bin", T * C);
    const auto g_resid2 = read_file(gdir + "blk0_resid2.bin", T * C * 2);     // i16

    SimConfig config;
    config.num_warps = options.num_warps;
    config.external_memory_size_bytes = GPT2_MEM_BYTES;
    config.memory_backend = options.memory_backend;
    config.dramsim3_config_path = options.dramsim3_config_path;
    config.validate();
    FunctionalModel model(config);
    load_data(model, bin, GPT2_ARTIFACT_BASE);         // weights/biases/M/LN consts
    load_lookup_table(model, SFU_IMAGE_PATH);           // gpt2 image (fid 5 gelu_tanh)

    // Build the four transposed weight matrices ([out][in] blob -> [in][out]).
    load_weight_transposed(bin, GPT2_h0_qkv_Wq_OFF, QKV_N, C, kQkvWt, model.memory());
    load_weight_transposed(bin, GPT2_h0_proj_Wq_OFF, C, C, kProjWt, model.memory());
    load_weight_transposed(bin, GPT2_h0_fc1_Wq_OFF, FF, C, kFc1Wt, model.memory());
    load_weight_transposed(bin, GPT2_h0_fc2_Wq_OFF, C, FF, kFc2Wt, model.memory());

    // Load the block input (h0.resid, int16) into scratch.
    for (uint32_t i = 0; i < T * C; ++i) {
        model.memory().write16(kH0Resid + i * 2u,
                               static_cast<uint16_t>(reinterpret_cast<const int16_t*>(g_h0resid.data())[i]));
    }

    // Artifact-region bases for per-column bias / M / LN constants.
    const uint32_t AB = GPT2_ARTIFACT_BASE;
    std::cout << "gpt2_block (layer 0, real weights): num_warps=" << options.num_warps
              << " backend=" << options.memory_backend << "\n";

    std::vector<StageRec> stages;
    bool failed = false;

    // Helper lambdas ---------------------------------------------------------
    auto do_launch = [&](StageRec& s, const std::string& elf,
                        const std::array<uint32_t, 6>& args) -> bool {
        const LaunchStep step{elf, args, options.max_cycles};
        const LaunchResult lr = run_launch(model, config, step);
        accumulate(s, lr);
        if (!lr.completed || lr.panicked) {
            std::cerr << "  stage '" << s.name << "': kernel "
                      << (lr.panicked ? "panicked" : "did not complete") << "\n";
            failed = true;
            return false;
        }
        return true;
    };
    auto write_rq_params = [&](uint32_t bias_off, uint32_t m_off, uint32_t gm_off) {
        model.memory().write32(kRqParams + RQ_PARAM_BIAS, AB + bias_off);
        model.memory().write32(kRqParams + RQ_PARAM_M, AB + m_off);
        model.memory().write32(kRqParams + RQ_PARAM_GELU_M, AB + gm_off);
    };

    // Stage 1: ln1 ------------------------------------------------------------
    {
        StageRec s; s.name = "1  ln1";
        do_launch(s, LAYERNORM_FULL_ELF,
                  {kH0Resid, kPostLn1, AB + GPT2_h0_ln1_Mln_OFF, AB + GPT2_h0_ln1_bq_OFF,
                   gpt2_rows::ln_arg4(GPT2_h0_ln1_s, T), GPT2_h0_ln1_eps_ssq});
        s.mismatches = compare_region<int8_t>(model, kPostLn1, g_post_ln1, T * C, "post_ln1");
        failed |= (s.mismatches != 0); stages.push_back(s);
    }
    // Stage 2: qkv matmul -----------------------------------------------------
    {
        StageRec s; s.name = "2  qkv matmul";
        do_launch(s, MATMUL_SHARED_ELF, {kPostLn1, kQkvWt, kQkvC, T, QKV_N, C});
        s.mismatches = UINT32_MAX; stages.push_back(s);
    }
    // Stage 3: qkv requant (PLAIN) -------------------------------------------
    {
        StageRec s; s.name = "3  qkv requant";
        write_rq_params(GPT2_h0_qkv_bias_OFF, GPT2_h0_qkv_M_OFF, 0);
        do_launch(s, REQUANT_PLAIN_ELF, {kQkvC, kQkv, kRqParams, QKV_N, GPT2_h0_qkv_s, T});
        s.mismatches = compare_region<int8_t>(model, kQkv, g_qkv, T * QKV_N, "qkv");
        failed |= (s.mismatches != 0); stages.push_back(s);
    }
    // Stage 4: attention x12 --------------------------------------------------
    {
        StageRec s; s.name = "4  attention x12";
        for (uint32_t h = 0; h < n_head; ++h) {
            // Extract this head's compact [T][hd] Q/K/V from the computed qkv.
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t d = 0; d < hd; ++d) {
                    const uint32_t qkv_row = t * QKV_N;
                    model.memory().write8(kQHead + t * hd + d,
                                          model.memory().read8(kQkv + qkv_row + 0u * C + h * hd + d));
                    model.memory().write8(kKHead + t * hd + d,
                                          model.memory().read8(kQkv + qkv_row + 1u * C + h * hd + d));
                    model.memory().write8(kVHead + t * hd + d,
                                          model.memory().read8(kQkv + qkv_row + 2u * C + h * hd + d));
                }
            }
            model.memory().write32(kAttnParams + ATTN_PARAM_SCORE_M, static_cast<uint32_t>(GPT2_h0_score_M));
            model.memory().write32(kAttnParams + ATTN_PARAM_SCORE_S, GPT2_h0_score_s);
            model.memory().write32(kAttnParams + ATTN_PARAM_CX_S, GPT2_h0_ctx_s);
            model.memory().write32(kAttnParams + ATTN_PARAM_CX_M_BASE,
                                  AB + GPT2_h0_ctx_M_OFF + h * hd * 4u);
            if (!do_launch(s, ATTENTION_HEAD_ELF,
                          {kQHead, kKHead, kVHead, kCtxHead, kAttnParams, 0})) {
                break;
            }
            // Scatter this head's ctx [T][hd] into the assembled ctx [T][C].
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t d = 0; d < hd; ++d) {
                    model.memory().write8(kCtx + t * C + h * hd + d,
                                          model.memory().read8(kCtxHead + t * hd + d));
                }
            }
        }
        s.mismatches = compare_region<int8_t>(model, kCtx, g_ctx, T * C, "ctx");
        failed |= (s.mismatches != 0); stages.push_back(s);
    }
    // Stage 5: proj matmul ----------------------------------------------------
    {
        StageRec s; s.name = "5  proj matmul";
        do_launch(s, MATMUL_SHARED_ELF, {kCtx, kProjWt, kProjC, T, C, C});
        s.mismatches = UINT32_MAX; stages.push_back(s);
    }
    // Stage 6: proj requant (PLAIN) ------------------------------------------
    {
        StageRec s; s.name = "6  proj requant";
        write_rq_params(GPT2_h0_proj_bias_OFF, GPT2_h0_proj_M_OFF, 0);
        do_launch(s, REQUANT_PLAIN_ELF, {kProjC, kAttnOut, kRqParams, C, GPT2_h0_proj_s, T});
        s.mismatches = compare_region<int8_t>(model, kAttnOut, g_attn_out, T * C, "attn_out");
        failed |= (s.mismatches != 0); stages.push_back(s);
    }
    // Stage 7: resid add 1 ----------------------------------------------------
    {
        StageRec s; s.name = "7  resid add 1";
        do_launch(s, RESID_ADD16_ELF,
                  {kH0Resid, kAttnOut, kResid1,
                   static_cast<uint32_t>(GPT2_h0_resid1_M16h),
                   static_cast<uint32_t>(GPT2_h0_resid1_M16a),
                   gpt2_rows::ra_arg5(GPT2_h0_resid1_s16, T)});
        s.mismatches = compare_region<int16_t>(model, kResid1, g_resid1, T * C, "resid1");
        failed |= (s.mismatches != 0); stages.push_back(s);
    }
    // Stage 8: ln2 ------------------------------------------------------------
    {
        StageRec s; s.name = "8  ln2";
        do_launch(s, LAYERNORM_FULL_ELF,
                  {kResid1, kPostLn2, AB + GPT2_h0_ln2_Mln_OFF, AB + GPT2_h0_ln2_bq_OFF,
                   gpt2_rows::ln_arg4(GPT2_h0_ln2_s, T), GPT2_h0_ln2_eps_ssq});
        s.mismatches = compare_region<int8_t>(model, kPostLn2, g_post_ln2, T * C, "post_ln2");
        failed |= (s.mismatches != 0); stages.push_back(s);
    }
    // Stage 9: fc1 matmul -----------------------------------------------------
    {
        StageRec s; s.name = "9  fc1 matmul";
        do_launch(s, MATMUL_SHARED_ELF, {kPostLn2, kFc1Wt, kFc1C, T, FF, C});
        s.mismatches = UINT32_MAX; stages.push_back(s);
    }
    // Stage 10: fc1 gelu (GELU) ----------------------------------------------
    {
        StageRec s; s.name = "10 fc1 gelu";
        write_rq_params(GPT2_h0_fc1_bias_OFF, GPT2_h0_fc1_M_OFF, GPT2_h0_gelu_M_OFF);
        const uint32_t shifts = static_cast<uint32_t>(GPT2_h0_fc1_s) |
                                (static_cast<uint32_t>(GPT2_h0_gelu_s) << 16);
        do_launch(s, REQUANT_GELU_ELF, {kFc1C, kGelu, kRqParams, FF, shifts, T});
        s.mismatches = compare_region<int8_t>(model, kGelu, g_gelu, T * FF, "gelu");
        failed |= (s.mismatches != 0); stages.push_back(s);
    }
    // Stage 11: fc2 matmul ----------------------------------------------------
    {
        StageRec s; s.name = "11 fc2 matmul";
        do_launch(s, MATMUL_SHARED_ELF, {kGelu, kFc2Wt, kFc2C, T, C, FF});
        s.mismatches = UINT32_MAX; stages.push_back(s);
    }
    // Stage 12: fc2 requant (PLAIN) ------------------------------------------
    {
        StageRec s; s.name = "12 fc2 requant";
        write_rq_params(GPT2_h0_fc2_bias_OFF, GPT2_h0_fc2_M_OFF, 0);
        do_launch(s, REQUANT_PLAIN_ELF, {kFc2C, kMlpOut, kRqParams, C, GPT2_h0_fc2_s, T});
        s.mismatches = compare_region<int8_t>(model, kMlpOut, g_mlp_out, T * C, "mlp_out");
        failed |= (s.mismatches != 0); stages.push_back(s);
    }
    // Stage 13: resid add 2 (HEADLINE) ---------------------------------------
    {
        StageRec s; s.name = "13 resid add 2";
        do_launch(s, RESID_ADD16_ELF,
                  {kResid1, kMlpOut, kResid2,
                   static_cast<uint32_t>(GPT2_h0_resid2_M16h),
                   static_cast<uint32_t>(GPT2_h0_resid2_M16a),
                   gpt2_rows::ra_arg5(GPT2_h0_resid2_s16, T)});
        s.mismatches = compare_region<int16_t>(model, kResid2, g_resid2, T * C, "resid2");
        failed |= (s.mismatches != 0); stages.push_back(s);
    }

    // ---- report ------------------------------------------------------------
    uint64_t total_cycles = 0, tensor_total = 0, sfu_total = 0, mul_total = 0,
             twait_total = 0, barr_total = 0, div_total = 0;
    for (const auto& s : stages) {
        total_cycles += s.cycles; tensor_total += s.tensor_tile; sfu_total += s.sfu_busy;
        mul_total += s.mul_busy; twait_total += s.twait; barr_total += s.barriers;
        div_total += s.divergent;
    }

    std::cout << "\nPER-STAGE TABLE (golden = Phase-0 integer checkpoint)\n";
    std::cout << "  " << std::left << std::setw(16) << "stage" << std::right
              << std::setw(11) << "cycles" << std::setw(7) << "%tot"
              << std::setw(10) << "tensor" << std::setw(9) << "sfu"
              << std::setw(9) << "mul" << std::setw(9) << "twait"
              << std::setw(8) << "barr" << std::setw(6) << "div" << "   golden\n";
    for (const auto& s : stages) {
        const double pct = total_cycles ? 100.0 * static_cast<double>(s.cycles) /
                                          static_cast<double>(total_cycles) : 0.0;
        std::string verdict;
        if (s.mismatches == UINT32_MAX) verdict = "(raw i32 C)";
        else if (s.mismatches == 0) verdict = "PASS";
        else verdict = "FAIL x" + std::to_string(s.mismatches);
        std::cout << "  " << std::left << std::setw(16) << s.name << std::right
                  << std::setw(11) << s.cycles << std::fixed << std::setprecision(1)
                  << std::setw(6) << pct << "%"
                  << std::setw(10) << s.tensor_tile << std::setw(9) << s.sfu_busy
                  << std::setw(9) << s.mul_busy << std::setw(9) << s.twait
                  << std::setw(8) << s.barriers << std::setw(6) << s.divergent
                  << "   " << verdict << "\n";
    }
    std::cout << "  " << std::left << std::setw(16) << "TOTAL" << std::right
              << std::setw(11) << total_cycles << std::setw(7) << "100%"
              << std::setw(10) << tensor_total << std::setw(9) << sfu_total
              << std::setw(9) << mul_total << std::setw(9) << twait_total
              << std::setw(8) << barr_total << std::setw(6) << div_total << "\n";

    // Pause-point-#5 evidence: the reduction/barrier + twait share.
    const double tensor_share = total_cycles ? 100.0 * static_cast<double>(tensor_total) /
                                               static_cast<double>(total_cycles) : 0.0;
    const double twait_share = total_cycles ? 100.0 * static_cast<double>(twait_total) /
                                              static_cast<double>(total_cycles) : 0.0;
    std::cout << "\nPHASE-3 PERF SNAPSHOT (" << options.num_warps << " warps)\n";
    std::cout << "  total block cycles: " << total_cycles << "\n";
    std::cout << "  tensor tile-cycles: " << tensor_total << " (" << std::fixed
              << std::setprecision(1) << tensor_share << "% of block)\n";
    std::cout << "  twait stall cycles: " << twait_total << " (" << twait_share << "% of block)\n";
    std::cout << "  barrier arrivals:   " << barr_total
              << "   (pause point #5: LN/softmax reduction + barrier share is the "
                 "elementwise/attention stages, not the matmuls)\n";
    std::cout << "  runtime divergence: " << div_total
              << (div_total == 0 ? " (all stages warp-uniform)\n" : "\n");

    if (failed) {
        std::cerr << "\ngpt2_block: one or more stages FAILED vs golden\n";
        return kExitMismatch;
    }
    std::cout << "\n  ALL STAGES BIT-EXACT vs Phase-0 goldens; block-0 output "
                 "(resid2) matches blk0_resid2 element-exact.\n";
    std::cout << "  RESULT gpt2_block_cc PASS\n";
    return kExitOk;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);
        return run_real(options);
    } catch (const std::exception& e) {
        std::cerr << "gpt2_block_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}

#endif  // GPT2_HAVE_MANIFEST
