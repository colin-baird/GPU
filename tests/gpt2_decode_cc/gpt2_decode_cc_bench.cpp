// ============================================================================
// gpt2_decode_cc_bench.cpp — GPT-2 autoregressive-decode KV-cache harness,
// Phase 1 of project-plans/quietly-caching-heron.md. NO new GPU kernels: this
// phase lands the KV-cache memory map (gpt2_decode_layout.h), the prefill-chain
// reuse (drives the shared gpt2_prefill_chain.h run_block with the post-qkv
// hook), and the host decode-loop bookkeeping skeleton. Phases 2-3 add the
// decode-shaped kernels and wire GPU launches into the step loop.
//
// TWO MODES (mirroring gpt2_prefill_cc_bench):
//
//   REAL (--real; CTest gpt2_decode_kvinit_real, SKIP 77 without weights): loads
//     the artifacts, runs the EXISTING 12-layer prefill chain, and after each
//     layer's qkv stage harvests that layer's K columns (768..1535) and V
//     columns (1536..2303) of all 64 prompt rows into the pinned KV cache
//     (GPT2_KV_BASE) at positions t=0..63. Every cached byte is then verified
//     BIT-EXACT against models/gpt2/artifacts/goldens/blkL_qkv.bin for all 12
//     layers x 12 heads x 64 rows x 64 head_dim, K and V.
//
//   SYNTH (default; CTest gpt2_decode_kvinit_synth + _w2, always runs): a small
//     2-layer d_model=128 (2 heads) config (mirroring the prefill synth) runs the
//     same chain with the harvest hook and verifies the cached K/V against a C++
//     stage-golden qkv (tests/common/gpt2_stage_goldens.h). It then runs the
//     DECODE-LOOP SKELETON: GPT2_DECODE_STEPS steps of pure host bookkeeping
//     (append a deterministic pseudo-K/V row per position to every layer's cache,
//     host argmax over a pseudo-logits buffer, feed the id back), verifying at
//     the end that every cache cell (prompt + appended) matches its expected
//     value, the append offsets are contiguous (no overlap / no gap), and the
//     fed-back id sequence equals an independent host recomputation. No GPU
//     launches inside the step loop in this phase.
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch, 77 skip.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"

#include "../common/gpt2_stage_goldens.h"
#include "../common/launch_sequencer.h"
#include "attention_head_params.h"
#include "gpt2_decode_layout.h"
#include "gpt2_prefill_chain.h"
#include "gpt2_prefill_synth.h"
#include "requant_epilog_params.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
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
// Matmul ELF macros + arm selection (matmul_elfs / wspec_warp_gate) come from
// gpt2_prefill_chain.h; CMake target_compile_definitions supply the real paths.
#ifndef REQUANT_PLAIN_ELF
#define REQUANT_PLAIN_ELF "requant_epilog_plain_cc_kernel.elf"
#endif
#ifndef REQUANT_GELU_ELF
#define REQUANT_GELU_ELF "requant_epilog_gelu_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_ELF
#define RESID_ADD16_ELF "resid_add16_cc_kernel.elf"
#endif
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
using namespace gpt2_chain;

namespace {

// ---- KV-cache harvest + verification (geometry-parameterized) --------------
// Copy the K columns (1*C..) and V columns (2*C..) of `prompt_len` qkv rows for
// every head into layer L's K/V blocks in the cache at kv_base. The qkv buffer
// is int8 [prompt_len][QKV_N] with QKV_N == 3*C laid out [Q(C)|K(C)|V(C)].
void harvest_kv(FlatMemory& mem, uint32_t qkv_base, uint32_t kv_base, uint32_t layer,
                uint32_t prompt_len, uint32_t n_head, uint32_t head_dim, uint32_t C,
                uint32_t QKV_N, uint32_t t_max) {
    const uint32_t kbase = gpt2_kv_k_base(kv_base, layer, n_head, head_dim, t_max);
    const uint32_t vbase = gpt2_kv_v_base(kv_base, layer, n_head, head_dim, t_max);
    for (uint32_t h = 0; h < n_head; ++h) {
        for (uint32_t t = 0; t < prompt_len; ++t) {
            const uint32_t qrow = t * QKV_N;
            const uint32_t ksrc = qkv_base + qrow + 1u * C + h * head_dim;
            const uint32_t vsrc = qkv_base + qrow + 2u * C + h * head_dim;
            const uint32_t off = gpt2_kv_row_offset(h, t, head_dim, t_max);
            for (uint32_t di = 0; di < head_dim; ++di) {
                mem.write8(kbase + off + di, mem.read8(ksrc + di));
                mem.write8(vbase + off + di, mem.read8(vsrc + di));
            }
        }
    }
}

// Verify layer L's cached K/V prompt rows against a reference qkv int8
// [prompt_len][QKV_N] image (either the on-disk golden or the C++ stage golden).
// Returns the number of mismatching bytes (K + V).
uint32_t verify_kv_vs_ref(FlatMemory& mem, const int8_t* ref_qkv, uint32_t kv_base,
                          uint32_t layer, uint32_t prompt_len, uint32_t n_head,
                          uint32_t head_dim, uint32_t C, uint32_t QKV_N, uint32_t t_max) {
    const uint32_t kbase = gpt2_kv_k_base(kv_base, layer, n_head, head_dim, t_max);
    const uint32_t vbase = gpt2_kv_v_base(kv_base, layer, n_head, head_dim, t_max);
    uint32_t mism = 0;
    for (uint32_t h = 0; h < n_head; ++h) {
        for (uint32_t t = 0; t < prompt_len; ++t) {
            const uint32_t off = gpt2_kv_row_offset(h, t, head_dim, t_max);
            for (uint32_t di = 0; di < head_dim; ++di) {
                const int8_t gk = ref_qkv[t * QKV_N + 1u * C + h * head_dim + di];
                const int8_t gv = ref_qkv[t * QKV_N + 2u * C + h * head_dim + di];
                mism += (static_cast<int8_t>(mem.read8(kbase + off + di)) != gk);
                mism += (static_cast<int8_t>(mem.read8(vbase + off + di)) != gv);
            }
        }
    }
    return mism;
}

// ---- decode-loop pseudo generators (deterministic, host-only) --------------
// A cached-byte pattern for the APPENDED positions (t >= prompt): distinctive per
// (layer, head, t, head_dim index, which=K/V). Used both to write and to verify.
int8_t decode_kv_byte(uint32_t layer, uint32_t head, uint32_t t, uint32_t di, uint32_t which) {
    uint32_t h = gpt2_synth::sy_mix(0xD00D0000u ^ (layer * 2654435761u) ^ (head * 40503u));
    h = gpt2_synth::sy_mix(h ^ (t * 2246822519u) ^ (di * 3266489917u) ^ (which * 0x9E3779B9u));
    return static_cast<int8_t>(static_cast<int32_t>(h % 255u) - 127);
}

// A pseudo-logit for the greedy feedback loop: deterministic in (step, prev_id, v).
int32_t decode_pseudo_logit(uint32_t step, uint32_t prev_id, uint32_t v) {
    uint32_t h = gpt2_synth::sy_mix(0x106175u ^ (step * 2654435761u));
    h = gpt2_synth::sy_mix(h ^ (prev_id * 40503u) ^ (v * 2246822519u));
    return static_cast<int32_t>(h);
}
// argmax over [0, vocab) (ties: lowest id).
uint32_t decode_argmax(uint32_t step, uint32_t prev_id, uint32_t vocab) {
    int32_t best = INT32_MIN;
    uint32_t best_id = 0;
    for (uint32_t v = 0; v < vocab; ++v) {
        const int32_t l = decode_pseudo_logit(step, prev_id, v);
        if (l > best) { best = l; best_id = v; }
    }
    return best_id;
}

}  // namespace

// ============================================================================
// REAL MODE — 12-layer prefill chain + KV-init verification vs blkL_qkv goldens.
// ============================================================================
#if defined(GPT2_HAVE_MANIFEST)
namespace {

int run_real(const Options& opt) {
    using namespace gpt2_prefill;
    // The pinned KV cache must sit ABOVE the prefill scratch high-water mark and
    // fit the 512 MiB map (both layouts are in scope only here).
    static_assert(GPT2_KV_BASE >= kScratchEnd,
                  "KV cache base overlaps the prefill scratch region");
    static_assert(static_cast<uint64_t>(GPT2_KV_BASE) + GPT2_KV_TOTAL_BYTES <= GPT2_MEM_BYTES,
                  "KV cache overruns the 512 MiB map");

    const std::string dir = opt.artifacts_dir;
    const std::string bin = dir + "/gpt2_artifacts.bin";
    const std::string gdir = dir + "/goldens/";
    if (dir.empty() || file_size_or_absent(bin) == 0 ||
        file_size_or_absent(gdir + "blk0_qkv.bin") == 0 ||
        file_size_or_absent(dir + "/study_tokens.bin") == 0) {
        std::cout << "SKIP: gpt2 artifacts not found (looked in \"" << dir
                  << "\"); gpt2_decode kvinit real bench skipped\n";
        return kExitSkip;
    }

    const uint32_t AB = GPT2_ARTIFACT_BASE;
    const auto tokens_raw = read_file(dir + "/study_tokens.bin", kT * 4u);
    const int32_t* tokens = reinterpret_cast<const int32_t*>(tokens_raw.data());
    const auto g_h0 = read_file(gdir + "h0_resid.bin", kT * kC * 2u);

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

    std::cout << "gpt2_decode KV-init (12 layers, real weights): num_warps=" << opt.num_warps
              << " backend=" << opt.memory_backend << "\n";
    std::cout << "  KV cache: base=0x" << std::hex << GPT2_KV_BASE << std::dec
              << " total=" << GPT2_KV_TOTAL_BYTES << " B (12 layers x 12 heads x "
              << GPT2_DECODE_T_MAX << " x 64, K+V int8)\n";

    std::cout << "  pre-transposing weights (12 layers, no lm_head for KV-init)...\n";
    for (uint32_t Lr = 0; Lr < kNLayer; ++Lr) {
        const auto& c = kLayer[Lr];
        load_weight_transposed(bin, c.qkv_wq_off, kQkvN, kC, layer_qkv_wt(Lr), mem);
        load_weight_transposed(bin, c.proj_wq_off, kC, kC, layer_proj_wt(Lr), mem);
        load_weight_transposed(bin, c.fc1_wq_off, kFF, kC, layer_fc1_wt(Lr), mem);
        load_weight_transposed(bin, c.fc2_wq_off, kC, kFF, layer_fc2_wt(Lr), mem);
    }

    // ---- Launch 0: embedding gather + requant via resid_add16 (== h0.resid) --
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
    if (!do_launch(model, config, RESID_ADD16_ELF,
                   {kEmbWte, kEmbWpe, kResidCur, static_cast<uint32_t>(GPT2_emb_M16_1),
                    static_cast<uint32_t>(GPT2_emb_M16_2), GPT2_emb_s16},
                   opt.max_cycles, Cls::Resid, emb_agg, "embedding")) {
        return kExitIncomplete;
    }
    const uint32_t emb_mism = compare_region<int16_t>(model, kResidCur, g_h0, kT * kC, "h0.resid");
    std::cout << "  launch 0 embedding: " << (emb_mism == 0 ? "BIT-EXACT vs h0.resid" : "MISMATCH")
              << "\n";
    if (emb_mism != 0) return kExitMismatch;

    // ---- 12-layer chain with per-layer K/V harvest hook --------------------
    const BlockDims dims{kC, kQkvN, kFF, kT, kNHead, kHD};
    const BlockBufs bufs{kResidCur, kResid1, kPostLn, kQkvC, kQkv, kQHead, kKHead,
                         kVHead, kCtxHead, kCtx, kProjC, kAttnOut, kFc1C, kGelu,
                         kFc2C, kMlpOut, kAttnParams, kRqParams};
    const MatmulElfs mm = matmul_elfs(opt);
    const ChainElfs elfs{LAYERNORM_FULL_ELF, ATTENTION_HEAD_ELF, mm.shared,
                         REQUANT_PLAIN_ELF, REQUANT_GELU_ELF, RESID_ADD16_ELF,
                         mm.fused_plain, mm.fused_gelu, mm.fused_resid};

    uint32_t total_mism = 0;
    uint64_t total_cycles = emb_agg.cycles;
    for (uint32_t Lr = 0; Lr < kNLayer; ++Lr) {
        const auto& c = kLayer[Lr];
        const LayerRT L{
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
        Agg agg;
        run_block(model, config, opt, dims, bufs, elfs, L, agg, [&]() {
            harvest_kv(mem, bufs.qkv, GPT2_KV_BASE, Lr, kT, kNHead, kHD, kC, kQkvN,
                       GPT2_DECODE_T_MAX);
        });
        if (g_failed) { std::cerr << "  layer " << Lr << " chain failed\n"; return kExitIncomplete; }
        total_cycles += agg.cycles;

        const auto g_qkv = read_file(gdir + "blk" + std::to_string(Lr) + "_qkv.bin", kT * kQkvN);
        const uint32_t m = verify_kv_vs_ref(mem, reinterpret_cast<const int8_t*>(g_qkv.data()),
                                            GPT2_KV_BASE, Lr, kT, kNHead, kHD, kC, kQkvN,
                                            GPT2_DECODE_T_MAX);
        total_mism += m;
        std::cout << "  layer " << std::setw(2) << Lr << ": cycles=" << std::setw(9) << agg.cycles
                  << "  KV cache " << (m == 0 ? "BIT-EXACT vs blk" + std::to_string(Lr) + "_qkv"
                                             : "MISMATCH (" + std::to_string(m) + ")")
                  << "\n";
        if (m != 0) return kExitMismatch;
    }

    std::cout << "  total chain cycles (embed + 12 blocks): " << total_cycles << "\n";
    std::cout << "  SUMMARY gpt2_decode_kvinit cache_bytes=" << GPT2_KV_TOTAL_BYTES
              << " mismatches=" << total_mism << "\n";
    if (total_mism != 0) {
        std::cerr << "gpt2_decode kvinit real: KV cache NOT bit-exact\n";
        return kExitMismatch;
    }
    std::cout << "  RESULT gpt2_decode_kvinit_real PASS  (all 12 layers x 12 heads x 64 rows x "
                 "64 head_dim of K and V bit-exact vs blkL_qkv goldens)\n";
    return kExitOk;
}

}  // namespace
#endif  // GPT2_HAVE_MANIFEST

// ============================================================================
// SYNTH MODE — KV-init vs C++ stage golden + decode-loop bookkeeping skeleton.
// ============================================================================
namespace {

int run_synth(const Options& opt) {
    constexpr uint32_t T = GPT2_DECODE_PROMPT, C = 128, NHEAD = GPT2_KV_SYN_N_HEAD, HD = 64;
    constexpr uint32_t FF = 512, NL = GPT2_DECODE_SYN_N_LAYER, VOCAB = 256;
    constexpr uint32_t QKV_N = 3u * C;
    constexpr uint32_t T_MAX = GPT2_DECODE_T_MAX, STEPS = GPT2_DECODE_STEPS;
    const LookupTable sfu = load_lookup_table_image(SFU_IMAGE_PATH);

    // --- DRAM map (64 MB config; clear of kernel .data/stacks @ [0x03F00000)) ---
    uint32_t p = 0x00100000u;
    auto alloc = [&](uint32_t bytes) { uint32_t b = p; p += (bytes + 127u) & ~127u; return b; };
    struct LW { uint32_t qkv, proj, fc1, fc2; };
    std::vector<LW> lw(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        lw[L].qkv = alloc(C * QKV_N); lw[L].proj = alloc(C * C);
        lw[L].fc1 = alloc(C * FF); lw[L].fc2 = alloc(FF * C);
    }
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
    const uint32_t resid_cur = alloc(T * C * 2), resid1 = alloc(T * C * 2);
    const uint32_t post_ln = alloc(T * C), qkvC = alloc(T * QKV_N * 4), qkv = alloc(T * QKV_N);
    const uint32_t qHead = alloc(T * HD), kHead = alloc(T * HD), vHead = alloc(T * HD), ctxHead = alloc(T * HD);
    const uint32_t ctx = alloc(T * C), projC = alloc(T * C * 4), attn_out = alloc(T * C);
    const uint32_t fc1C = alloc(T * FF * 4), gelu = alloc(T * FF), fc2C = alloc(T * C * 4), mlp_out = alloc(T * C);
    const uint32_t attn_params = alloc(128), rq_params = alloc(128);
    // KV cache: NL layers x (K block + V block), int8 [NHEAD][T_MAX][HD], from the
    // synth bench's own bump arena (NOT GPT2_KV_BASE, which is for the 512 MiB map).
    const uint32_t kv_base = alloc(NL * gpt2_kv_layer_stride(NHEAD, HD, T_MAX));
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

    // --- deterministic synthetic weights + constants (shared generators) ---
    using namespace gpt2_synth;
    // qkv/proj/fc2/gelu shifts sit in the fused-epilog hi range [33,63] and
    // fc1 in the lo range [1,31] (matmul_fused_params.h contract), mirroring
    // the real manifest ranges; the golden composes with the same constants.
    const uint32_t kLnS = 30, kQkvS = 33, kProjS = 33, kFc1S = 20, kGeluS = 33, kFc2S = 33;
    const uint32_t kEps = 0;
    const int32_t kScoreM = 1632463904; const uint32_t kScoreS = 30, kCtxS = 45;
    const int32_t kResid1H = 1077045, kResid1A = 1077748313; const uint32_t kResid1S = 22;
    const int32_t kResid2H = 764720, kResid2A = 1075888625; const uint32_t kResid2S = 22;

    struct HW { std::vector<int8_t> qkv, proj, fc1, fc2; };
    std::vector<HW> hw(NL);
    struct HC {
        std::vector<int32_t> ln1_mln, ln1_bq, ln2_mln, ln2_bq, qkv_bias, qkv_M, proj_bias,
            proj_M, fc1_bias, fc1_M, gelu_M, fc2_bias, fc2_M, ctx_M;
    };
    std::vector<HC> hc(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        gen_wt(mem, lw[L].qkv, C, QKV_N, 0x1000u + L * 7u, hw[L].qkv);
        gen_wt(mem, lw[L].proj, C, C, 0x2000u + L * 7u, hw[L].proj);
        gen_wt(mem, lw[L].fc1, C, FF, 0x3000u + L * 7u, hw[L].fc1);
        gen_wt(mem, lw[L].fc2, FF, C, 0x4000u + L * 7u, hw[L].fc2);
        gen_lnmln(mem, lc[L].ln1_mln, C, 0x11u + L, hc[L].ln1_mln);
        gen_lnbq(mem, lc[L].ln1_bq, C, 0x12u + L, hc[L].ln1_bq);
        gen_lnmln(mem, lc[L].ln2_mln, C, 0x13u + L, hc[L].ln2_mln);
        gen_lnbq(mem, lc[L].ln2_bq, C, 0x14u + L, hc[L].ln2_bq);
        gen_bias(mem, lc[L].qkv_bias, QKV_N, 0x21u + L, hc[L].qkv_bias);
        gen_M(mem, lc[L].qkv_M, QKV_N, 0x22u + L, hc[L].qkv_M);
        gen_bias(mem, lc[L].proj_bias, C, 0x23u + L, hc[L].proj_bias);
        gen_M(mem, lc[L].proj_M, C, 0x24u + L, hc[L].proj_M);
        gen_bias(mem, lc[L].fc1_bias, FF, 0x25u + L, hc[L].fc1_bias);
        gen_M(mem, lc[L].fc1_M, FF, 0x26u + L, hc[L].fc1_M);
        gen_M(mem, lc[L].gelu_M, FF, 0x27u + L, hc[L].gelu_M);
        gen_bias(mem, lc[L].fc2_bias, C, 0x28u + L, hc[L].fc2_bias);
        gen_M(mem, lc[L].fc2_M, C, 0x29u + L, hc[L].fc2_M);
        gen_M(mem, lc[L].ctx_M, C, 0x2Au + L, hc[L].ctx_M);
    }

    // --- initial synthetic residual (int16, moderate range) ---
    std::vector<int16_t> resid(T * C);
    for (uint32_t i = 0; i < T * C; ++i) {
        resid[i] = static_cast<int16_t>(static_cast<int32_t>(sy_mix(0xBEEFu + i * 131u) % 4001u) - 2000);
        mem.write16(resid_cur + i * 2u, static_cast<uint16_t>(resid[i]));
    }

    // ---- C++ GOLDEN: full block chain, capturing per-layer qkv (q8) ----------
    using namespace gpt2_golden;
    std::vector<std::vector<int8_t>> g_qkv(NL, std::vector<int8_t>(T * QKV_N));
    std::vector<int16_t> gr(resid);
    auto ln_row = [&](const int16_t* x, const std::vector<int32_t>& mln,
                      const std::vector<int32_t>& bq, uint32_t s, int8_t* out) {
        ln_reference_row(x, C, kLnP, kLnQ, mln.data(), bq.data(), s, kEps, sfu, kFidRsqrt, out);
    };
    for (uint32_t L = 0; L < NL; ++L) {
        std::vector<int8_t> pln(T * C);
        for (uint32_t t = 0; t < T; ++t) ln_row(&gr[t * C], hc[L].ln1_mln, hc[L].ln1_bq, kLnS, &pln[t * C]);
        std::vector<int32_t> qc(T * QKV_N);
        matmul_i32(pln.data(), hw[L].qkv.data(), T, QKV_N, C, qc.data());
        std::vector<int8_t>& q8 = g_qkv[L];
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
        std::vector<int8_t> glv(T * FF);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < FF; ++c)
            glv[t * FF + c] = requant_gelu_elem(f1[t * FF + c], hc[L].fc1_bias[c], hc[L].fc1_M[c], kFc1S,
                                                hc[L].gelu_M[c], kGeluS, sfu, kFidGelu);
        std::vector<int32_t> f2(T * C);
        matmul_i32(glv.data(), hw[L].fc2.data(), T, C, FF, f2.data());
        std::vector<int8_t> mo(T * C);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < C; ++c)
            mo[t * C + c] = requant_plain_elem(f2[t * C + c], hc[L].fc2_bias[c], hc[L].fc2_M[c], kFc2S);
        for (uint32_t i = 0; i < T * C; ++i) gr[i] = resid_add16_elem(r1[i], mo[i], kResid2H, kResid2A, kResid2S);
    }

    // ---- DEVICE CHAIN: run the blocks with the K/V harvest hook --------------
    const BlockDims dims{C, QKV_N, FF, T, NHEAD, HD};
    const BlockBufs bufs{resid_cur, resid1, post_ln, qkvC, qkv, qHead, kHead, vHead, ctxHead,
                         ctx, projC, attn_out, fc1C, gelu, fc2C, mlp_out, attn_params, rq_params};
    const MatmulElfs mm = matmul_elfs(opt);
    const ChainElfs elfs{LAYERNORM_FULL_SYNTH_ELF, ATTENTION_HEAD_ELF, mm.shared,
                         REQUANT_PLAIN_ELF, REQUANT_GELU_ELF, RESID_ADD16_SYNTH_ELF,
                         mm.fused_plain, mm.fused_gelu, mm.fused_resid};
    uint64_t total_cycles = 0;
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
        Agg agg;
        run_block(model, config, opt, dims, bufs, elfs, Lr, agg, [&]() {
            harvest_kv(mem, bufs.qkv, kv_base, L, T, NHEAD, HD, C, QKV_N, T_MAX);
        });
        if (g_failed) { std::cerr << "synth: layer " << L << " failed\n"; return kExitIncomplete; }
        total_cycles += agg.cycles;
    }

    // ---- verify KV-init prompt rows vs the C++ stage golden ------------------
    uint32_t kv_mism = 0;
    for (uint32_t L = 0; L < NL; ++L) {
        kv_mism += verify_kv_vs_ref(mem, g_qkv[L].data(), kv_base, L, T, NHEAD, HD, C, QKV_N, T_MAX);
    }

    std::cout << "gpt2_decode KV-init (C kernel_cc, synthetic-small: " << NL << " layers, d_model="
              << C << ", " << NHEAD << " heads, T=" << T << ", T_MAX=" << T_MAX << ")\n";
    std::cout << "  resident warps: " << opt.num_warps << "  backend: " << opt.memory_backend << "\n";
    std::cout << "  KV-init mismatches (vs C++ qkv golden, K+V, all layers): " << kv_mism << "\n";
    if (kv_mism != 0) {
        std::cerr << "gpt2_decode synth: KV-init MISMATCH vs C++ golden\n";
        return kExitMismatch;
    }

    // ---- structural check: append offsets contiguous (no overlap / no gap) ---
    // Independent of any device state: prove the row-offset arithmetic packs
    // positions 0..T_MAX-1 (and heads) with exactly HD bytes each, no gap/overlap.
    uint32_t layout_bad = 0;
    for (uint32_t h = 0; h < NHEAD; ++h) {
        if (gpt2_kv_row_offset(h, 0, HD, T_MAX) != h * T_MAX * HD) ++layout_bad;
        for (uint32_t t = 1; t < T_MAX; ++t) {
            if (gpt2_kv_row_offset(h, t, HD, T_MAX) !=
                gpt2_kv_row_offset(h, t - 1, HD, T_MAX) + HD) {
                ++layout_bad;
            }
        }
        if (h > 0 && gpt2_kv_row_offset(h, 0, HD, T_MAX) !=
                         gpt2_kv_row_offset(h - 1, T_MAX - 1, HD, T_MAX) + HD) {
            ++layout_bad;
        }
    }

    // ---- DECODE-LOOP SKELETON: append pseudo K/V + greedy feedback (no GPU) ---
    constexpr uint32_t kInitId = 42u;
    std::vector<uint32_t> fed_ids;
    fed_ids.reserve(STEPS);
    uint32_t prev = kInitId;
    for (uint32_t s = 0; s < STEPS; ++s) {
        const uint32_t t = T + s;   // new position (64..95)
        // Append one pseudo K/V row per head to every layer's cache.
        for (uint32_t L = 0; L < NL; ++L) {
            const uint32_t kbase = gpt2_kv_k_base(kv_base, L, NHEAD, HD, T_MAX);
            const uint32_t vbase = gpt2_kv_v_base(kv_base, L, NHEAD, HD, T_MAX);
            for (uint32_t h = 0; h < NHEAD; ++h) {
                const uint32_t off = gpt2_kv_row_offset(h, t, HD, T_MAX);
                for (uint32_t di = 0; di < HD; ++di) {
                    mem.write8(kbase + off + di, static_cast<uint8_t>(decode_kv_byte(L, h, t, di, 0)));
                    mem.write8(vbase + off + di, static_cast<uint8_t>(decode_kv_byte(L, h, t, di, 1)));
                }
            }
        }
        // Host argmax over the pseudo-logits, feed back.
        const uint32_t id = decode_argmax(s, prev, VOCAB);
        fed_ids.push_back(id);
        prev = id;
    }

    // ---- verify every cache cell (prompt + appended) == expected -------------
    uint32_t cell_mism = 0;
    for (uint32_t L = 0; L < NL; ++L) {
        const uint32_t kbase = gpt2_kv_k_base(kv_base, L, NHEAD, HD, T_MAX);
        const uint32_t vbase = gpt2_kv_v_base(kv_base, L, NHEAD, HD, T_MAX);
        for (uint32_t h = 0; h < NHEAD; ++h) {
            for (uint32_t t = 0; t < T_MAX; ++t) {
                const uint32_t off = gpt2_kv_row_offset(h, t, HD, T_MAX);
                for (uint32_t di = 0; di < HD; ++di) {
                    int8_t ek, ev;
                    if (t < T) {  // prompt region: harvested qkv golden columns
                        ek = g_qkv[L][t * QKV_N + 1u * C + h * HD + di];
                        ev = g_qkv[L][t * QKV_N + 2u * C + h * HD + di];
                    } else {      // appended region: pseudo pattern
                        ek = decode_kv_byte(L, h, t, di, 0);
                        ev = decode_kv_byte(L, h, t, di, 1);
                    }
                    cell_mism += (static_cast<int8_t>(mem.read8(kbase + off + di)) != ek);
                    cell_mism += (static_cast<int8_t>(mem.read8(vbase + off + di)) != ev);
                }
            }
        }
    }

    // ---- verify fed-back id sequence vs independent host recomputation -------
    uint32_t id_mism = 0;
    {
        uint32_t p2 = kInitId;
        for (uint32_t s = 0; s < STEPS; ++s) {
            const uint32_t expect = decode_argmax(s, p2, VOCAB);
            if (s >= fed_ids.size() || fed_ids[s] != expect) ++id_mism;
            p2 = expect;
        }
    }

    std::cout << "  decode-loop skeleton: steps=" << STEPS << " (positions " << T << ".."
              << (T_MAX - 1u) << ")\n";
    std::cout << "  layout contiguity errors: " << layout_bad << "\n";
    std::cout << "  cache-cell mismatches (prompt + appended, K+V): " << cell_mism << "\n";
    std::cout << "  fed-back id mismatches: " << id_mism << "\n";
    std::cout << "  fed-back id sequence:";
    for (uint32_t s = 0; s < fed_ids.size() && s < 8u; ++s) std::cout << " " << fed_ids[s];
    std::cout << (fed_ids.size() > 8u ? " ..." : "") << "\n";
    if (layout_bad != 0 || cell_mism != 0 || id_mism != 0) {
        std::cerr << "gpt2_decode synth: decode-loop skeleton FAILED\n";
        return kExitMismatch;
    }
    std::cout << "  chain cycles: " << total_cycles << "\n";
    std::cout << "  RESULT gpt2_decode_cc PASS (KV-init bit-exact vs C++ golden; loop skeleton "
                 "cache + offsets + feedback verified)\n";
    return kExitOk;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv, GPT2_ARTIFACTS_DIR);
        if (!wspec_warp_gate(options)) {
            return kExitSkip;
        }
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
        std::cerr << "gpt2_decode_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
