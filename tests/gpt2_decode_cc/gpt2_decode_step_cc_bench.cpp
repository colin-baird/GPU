// ============================================================================
// gpt2_decode_step_cc_bench.cpp — GPT-2 autoregressive decode, ONE step end-to-
// end on real weights, Phase 3 of project-plans/quietly-caching-heron.md.
//
// REAL-ONLY (CTest gpt2_decode_step_real, SKIP 77 without weights OR without the
// decode/ golden tree — generate it with `tools/gpt2_model.py decode --emit`).
//
// FLOW:
//   1. Run the EXISTING 12-layer prefill chain WITH lm_head (gpt2_prefill_chain
//      run_block + ln_f + lm_head) AND the per-layer K/V harvest hook, filling
//      the pinned KV cache at positions 0..63. The prefill argmax over the true
//      vocab is CROSS-CHECKED == decode_tokens_i32.bin[64] (== 262 ' the') — the
//      token fed into the decode step.
//   2. Run ONE decode step (T 64->65) via the reusable run_decode_step routine
//      (gpt2_decode_step.h) at M=1 shapes: embedding (fed token 262, position 64)
//      -> 12 blocks (each: ln1 -> qkv matmul(M64)+requant_t1 -> append K/V ->
//      attention_decode(T_cur=65) -> proj matmul(M64)+requant_t1 -> resid1 ->
//      ln2 -> fc1 matmul(M64)+gelu_t1 -> fc2 matmul(M64)+requant_t1 -> resid2)
//      -> ln_f -> lm_head matmul(M64). EVERY stage's live row is gated BIT-EXACT
//      vs the corresponding decode/goldens/*.bin (1 + 9*12 + 1 + 1 = 111 gates).
//   3. The step's last-token int32 logits (lmC row 0) are additionally verified
//      bit-exact vs decode_logits_i32.bin row 1, and the argmax over the true
//      vocab must equal decode_tokens_i32.bin[65] (== 614).
//   4. Cycle report: prefill portion, decode-step portion, per-stage-class split,
//      cycles/decode-token, and the projected 32-step decode total.
//
// The decode step reuses the prefill scratch buffers (prefill is DONE before the
// step; its activation scratch is dead). The four matmul-A staging buffers
// (post_ln / ctx / gelu / lnf) have rows 1..63 zeroed once at init so the
// M-padded-to-64 matmuls consume deterministic garbage rows (only C row 0 is
// used). The big lm_head C region ([64][50304] int32) is reused for the step's
// lm_head too.
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch, 77 skip.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"

#include "../common/launch_sequencer.h"
#include "attention_head_params.h"
#include "gpt2_decode_layout.h"
#include "gpt2_decode_step.h"
#include "gpt2_prefill_chain.h"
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
// Single-token (t1) decode-shaped variant ELFs + the decode attention kernel.
#ifndef LAYERNORM_FULL_T1_ELF
#define LAYERNORM_FULL_T1_ELF "layernorm_full_t1_cc_kernel.elf"
#endif
#ifndef REQUANT_PLAIN_T1_ELF
#define REQUANT_PLAIN_T1_ELF "requant_epilog_plain_t1_cc_kernel.elf"
#endif
#ifndef REQUANT_GELU_T1_ELF
#define REQUANT_GELU_T1_ELF "requant_epilog_gelu_t1_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_T1_ELF
#define RESID_ADD16_T1_ELF "resid_add16_t1_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_ELF
#define ATTENTION_DECODE_ELF "attention_decode_cc_kernel.elf"
#endif
#ifndef SFU_IMAGE_PATH
#define SFU_IMAGE_PATH "sfu_gpt2_image.bin"
#endif
#ifndef GPT2_ARTIFACTS_DIR
#define GPT2_ARTIFACTS_DIR ""
#endif

using namespace gpu_sim;
using namespace gpt2_chain;

#if defined(GPT2_HAVE_MANIFEST)

namespace {

// Zero rows 1..63 of a [64][row_bytes] int8 A-staging buffer (row 0 is written
// live by the t1 kernels each step; the M-padded matmuls read all 64 rows).
void zero_pad_rows(FlatMemory& mem, uint32_t base, uint32_t row_bytes) {
    for (uint32_t r = 1; r < gpt2_decode_step::kMPad; ++r) {
        const uint32_t rb = base + r * row_bytes;
        for (uint32_t i = 0; i < row_bytes; ++i) mem.write8(rb + i, 0);
    }
}

int run_step(const Options& opt) {
    using namespace gpt2_prefill;
    using namespace gpt2_decode_step;

    // Layout invariants: the pinned KV cache sits above the prefill scratch and
    // fits the 512 MiB map (both layouts in scope here).
    static_assert(GPT2_KV_BASE >= kScratchEnd,
                  "KV cache base overlaps the prefill scratch region");
    static_assert(static_cast<uint64_t>(GPT2_KV_BASE) + GPT2_KV_TOTAL_BYTES <= GPT2_MEM_BYTES,
                  "KV cache overruns the 512 MiB map");
    // The reused lm_head C region ([64][vocab_pad] int32) is big enough for the
    // decode step's lm_head (same [64][vocab_pad] shape).
    static_assert(kI32_Vocab == kMPad * kVocabPad * 4u, "lm_head C region size");

    const std::string dir = opt.artifacts_dir;
    const std::string bin = dir + "/gpt2_artifacts.bin";
    const std::string gdir = dir + "/goldens/";
    const std::string ddir = dir + "/decode/";
    const std::string dgdir = ddir + "goldens/";
    // SKIP unless BOTH the weights and the decode golden tree are present.
    if (dir.empty() || file_size_or_absent(bin) == 0 ||
        file_size_or_absent(dir + "/study_tokens.bin") == 0 ||
        file_size_or_absent(ddir + "decode_tokens_i32.bin") == 0 ||
        file_size_or_absent(dgdir + "h0_resid.bin") == 0) {
        std::cout << "SKIP: gpt2 weights and/or decode goldens not found (looked in \""
                  << dir << "\"); generate the decode tree with "
                     "`tools/gpt2_model.py decode --emit`. gpt2_decode_step real bench skipped\n";
        return kExitSkip;
    }

    const uint32_t AB = GPT2_ARTIFACT_BASE;
    const auto tokens_raw = read_file(dir + "/study_tokens.bin", kT * 4u);
    const int32_t* tokens = reinterpret_cast<const int32_t*>(tokens_raw.data());
    const auto g_h0 = read_file(gdir + "h0_resid.bin", kT * kC * 2u);
    // Decode golden trace: ids (prompt 64 + steps 32) and per-step logits.
    const auto dec_tokens_raw =
        read_file(ddir + "decode_tokens_i32.bin", (kT + GPT2_DECODE_STEPS) * 4u);
    const int32_t* dec_tokens = reinterpret_cast<const int32_t*>(dec_tokens_raw.data());
    const auto dec_logits_raw =
        read_file(ddir + "decode_logits_i32.bin", GPT2_DECODE_STEPS * kVocabTrue * 4u);
    const int32_t* dec_logits = reinterpret_cast<const int32_t*>(dec_logits_raw.data());
    const uint32_t fed_token = static_cast<uint32_t>(dec_tokens[kT]);        // 262
    const uint32_t expect_next = static_cast<uint32_t>(dec_tokens[kT + 1u]); // 614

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

    std::cout << "gpt2_decode_step (one decode step, real weights): num_warps=" << opt.num_warps
              << " backend=" << opt.memory_backend << "\n";
    std::cout << "  fed token (prefill argmax expected) = " << fed_token
              << "; decode-step argmax expected = " << expect_next << "\n";

    // ---- weight prep (12 layers + lm_head, one-time HPS-DMA analog) ---------
    std::cout << "  pre-transposing weights (12 layers + lm_head)...\n";
    for (uint32_t Lr = 0; Lr < kNLayer; ++Lr) {
        const auto& c = kLayer[Lr];
        load_weight_transposed(bin, c.qkv_wq_off, kQkvN, kC, layer_qkv_wt(Lr), mem);
        load_weight_transposed(bin, c.proj_wq_off, kC, kC, layer_proj_wt(Lr), mem);
        load_weight_transposed(bin, c.fc1_wq_off, kFF, kC, layer_fc1_wt(Lr), mem);
        load_weight_transposed(bin, c.fc2_wq_off, kC, kFF, layer_fc2_wt(Lr), mem);
    }
    load_weight_transposed(bin, GPT2_lm_Wq_OFF, kVocabPad, kC, kLmWt, mem);

    // ---- prefill launch 0: embedding gather + requant via resid_add16 ------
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
    Agg prefill;
    if (!do_launch(model, config, RESID_ADD16_ELF,
                   {kEmbWte, kEmbWpe, kResidCur, static_cast<uint32_t>(GPT2_emb_M16_1),
                    static_cast<uint32_t>(GPT2_emb_M16_2), GPT2_emb_s16},
                   opt.max_cycles, Cls::Resid, prefill, "prefill embedding")) {
        return kExitIncomplete;
    }
    if (compare_region<int16_t>(model, kResidCur, g_h0, kT * kC, "prefill h0.resid") != 0) {
        std::cerr << "  prefill embedding NOT bit-exact vs h0.resid\n";
        return kExitMismatch;
    }

    // ---- prefill 12-layer chain (WITH K/V harvest) -------------------------
    const BlockDims dims{kC, kQkvN, kFF, kT, kNHead, kHD};
    const BlockBufs bufs{kResidCur, kResid1, kPostLn, kQkvC, kQkv, kQHead, kKHead,
                         kVHead, kCtxHead, kCtx, kProjC, kAttnOut, kFc1C, kGelu,
                         kFc2C, kMlpOut, kAttnParams, kRqParams};
    const MatmulElfs mm = matmul_elfs(opt);
    const ChainElfs elfs{LAYERNORM_FULL_ELF, ATTENTION_HEAD_ELF, mm.shared,
                         REQUANT_PLAIN_ELF, REQUANT_GELU_ELF, RESID_ADD16_ELF,
                         mm.fused_plain, mm.fused_gelu, mm.fused_resid};

    std::vector<LayerRT> layers(kNLayer);
    for (uint32_t Lr = 0; Lr < kNLayer; ++Lr) {
        const auto& c = kLayer[Lr];
        layers[Lr] = LayerRT{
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
        run_block(model, config, opt, dims, bufs, elfs, layers[Lr], prefill, [&]() {
            // Harvest this layer's prompt K/V (positions 0..63) into the pinned
            // cache — the same append the decode step uses, one row per position.
            for (uint32_t t = 0; t < kT; ++t) {
                append_kv_row(mem, kQkv + t * kQkvN, GPT2_KV_BASE, Lr, t, kNHead, kHD, kC,
                              GPT2_DECODE_T_MAX);
            }
        });
        if (g_failed) { std::cerr << "  prefill layer " << Lr << " failed\n"; return kExitIncomplete; }
    }

    // ---- prefill ln_f + lm_head + argmax cross-check -----------------------
    do_launch(model, config, LAYERNORM_FULL_ELF,
              {kResidCur, kLnf, AB + GPT2_lnf_Mln_OFF, AB + GPT2_lnf_bq_OFF,
               GPT2_lnf_s, GPT2_lnf_eps_ssq},
              opt.max_cycles, Cls::LN, prefill, "prefill ln_f");
    if (g_failed) return kExitIncomplete;
    // Narrow-M lm_head (the flagship prefill bench's override): only the LAST
    // token's logits row is consumed, so at nw >= 4 run the MM_MT16 build as a
    // 4-warp launch over the last 16 ln_f rows (M pads to 16, not 64).
    const bool narrow_lm = opt.num_warps >= 4u;
    const uint32_t lm_m = narrow_lm ? 16u : kT;
    const uint32_t lm_a = kLnf + (kT - lm_m) * kC;
    const uint32_t chain_warps = config.num_warps;
    if (narrow_lm) config.num_warps = 4u;
    do_launch(model, config, narrow_lm ? mm.mt16 : mm.shared,
              {lm_a, kLmWt, kLmC, lm_m, kVocabPad, kC},
              opt.max_cycles, Cls::Matmul, prefill, "prefill lm_head");
    config.num_warps = chain_warps;
    if (g_failed) return kExitIncomplete;
    {
        const uint32_t last_row = (lm_m - 1u) * kVocabPad;
        int32_t best = INT32_MIN; uint32_t best_id = 0;
        for (uint32_t v = 0; v < kVocabTrue; ++v) {
            const int32_t got = static_cast<int32_t>(mem.read32(kLmC + (last_row + v) * 4u));
            if (got > best) { best = got; best_id = v; }
        }
        std::cout << "  prefill argmax = " << best_id << " (expected fed token " << fed_token << ")\n";
        if (best_id != fed_token) {
            std::cerr << "  prefill argmax " << best_id << " != fed token " << fed_token << "\n";
            return kExitMismatch;
        }
    }
    std::cout << "  prefill cycles (embed + 12 blocks + ln_f + lm_head): " << prefill.cycles << "\n";

    // ---- decode step: init A-staging pad rows, build model/bufs/elfs -------
    zero_pad_rows(mem, kPostLn, kC);
    zero_pad_rows(mem, kCtx, kC);
    zero_pad_rows(mem, kGelu, kFF);
    zero_pad_rows(mem, kLnf, kC);

    const DecodeModel M{
        AB, GPT2_wte_q_OFF, GPT2_wpe_q_OFF,
        GPT2_emb_M16_1, GPT2_emb_M16_2, GPT2_emb_s16,
        kLmWt,
        AB + GPT2_lnf_Mln_OFF, AB + GPT2_lnf_bq_OFF, GPT2_lnf_s, GPT2_lnf_eps_ssq,
        kC, kQkvN, kFF, kVocabPad, kVocabTrue, kNHead, kHD, GPT2_DECODE_T_MAX,
        GPT2_KV_BASE,
    };
    const DecodeBufs db{kEmbWte, kEmbWpe, kResidCur, kResid1, kPostLn, kQkvC, kQkv,
                        kCtx, kProjC, kAttnOut, kFc1C, kGelu, kFc2C, kMlpOut, kLnf,
                        kLmC, kAttnParams, kRqParams};
    const DecodeElfs de{LAYERNORM_FULL_T1_ELF, MATMUL_SHARED_ELF, REQUANT_PLAIN_T1_ELF,
                        REQUANT_GELU_T1_ELF, RESID_ADD16_T1_ELF, ATTENTION_DECODE_ELF,
                        MATMUL_MT16_ELF};

    // ---- stage gate: compare each live row bit-exact vs the decode golden ---
    uint32_t gate_count = 0, gate_fail = 0, gate_mism = 0;
    StageGate gate = [&](const std::string& key, uint32_t base, uint32_t count, int elem_bytes) {
        ++gate_count;
        std::string fn = key;
        for (char& ch : fn) if (ch == '.') ch = '_';
        fn = dgdir + fn + ".bin";
        const auto gbytes = read_file(fn, static_cast<size_t>(count) * elem_bytes);
        uint32_t m = 0;
        if (elem_bytes == 1) {
            m = compare_region<int8_t>(model, base, gbytes, count, key.c_str());
        } else if (elem_bytes == 2) {
            m = compare_region<int16_t>(model, base, gbytes, count, key.c_str());
        } else {  // int32 (logits row)
            const int32_t* gv = reinterpret_cast<const int32_t*>(gbytes.data());
            for (uint32_t i = 0; i < count; ++i) {
                const int32_t got = static_cast<int32_t>(model.memory().read32(base + i * 4u));
                if (got != gv[i]) {
                    if (m < 4) {
                        std::cerr << "  " << key << " mism at " << i << ": golden " << gv[i]
                                  << " got " << got << "\n";
                    }
                    ++m;
                }
            }
        }
        gate_mism += m;
        gate_fail += (m != 0);
        std::cout << "  GATE " << std::left << std::setw(16) << key << std::right
                  << (m == 0 ? "  OK" : "  FAIL (" + std::to_string(m) + ")") << "\n";
    };

    std::cout << "\nDECODE STEP 0 (T " << kT << "->" << (kT + 1u) << ", fed token " << fed_token
              << " at position " << kT << ")\n";
    Agg step;
    const uint32_t argmax = run_decode_step(model, config, opt, M, layers, db, de,
                                            /*t_prev=*/kT, /*t_cur=*/kT + 1u, fed_token,
                                            gate, step);
    if (g_failed) { std::cerr << "  decode step: a launch failed\n"; return kExitIncomplete; }

    // ---- logits cross-checks (in addition to the 111 golden gates) ---------
    // lmC row 0 == decode_logits_i32.bin row 1 (the step-0 fixed last row).
    const int32_t* dl1 = dec_logits + 1u * kVocabTrue;
    uint32_t dl_mism = 0;
    for (uint32_t v = 0; v < kVocabTrue; ++v) {
        const int32_t got = static_cast<int32_t>(mem.read32(kLmC + v * 4u));
        if (got != dl1[v]) {
            if (dl_mism < 4) {
                std::cerr << "  decode_logits[1] mism at " << v << ": golden " << dl1[v]
                          << " got " << got << "\n";
            }
            ++dl_mism;
        }
    }

    // ---- report ------------------------------------------------------------
    std::cout << "\nGATE SUMMARY: " << gate_count << " stage gates, " << gate_fail
              << " failed, " << gate_mism << " total mismatching elements\n";
    std::cout << "  decode_logits[1] cross-check: " << (dl_mism == 0 ? "BIT-EXACT" : "MISMATCH")
              << " (" << dl_mism << ")\n";
    std::cout << "  decode-step argmax = " << argmax << " (expected " << expect_next << ")\n";

    std::cout << "\nCYCLES\n";
    std::cout << "  prefill (64-token prompt): " << prefill.cycles << "\n";
    std::cout << "  decode step (1 token):     " << step.cycles << "\n";
    std::cout << "  STAGE-CLASS SPLIT (decode step, share of step cycles)\n";
    for (int ci = 0; ci < kNumCls; ++ci) {
        const double pct = step.cycles ? 100.0 * static_cast<double>(step.cls_cycles[ci]) /
                                             static_cast<double>(step.cycles)
                                       : 0.0;
        std::cout << "    " << std::left << std::setw(10) << cls_name(static_cast<Cls>(ci))
                  << std::right << std::setw(12) << step.cls_cycles[ci] << std::fixed
                  << std::setprecision(1) << std::setw(6) << pct << "%\n";
    }
    const uint64_t proj32 = prefill.cycles + static_cast<uint64_t>(step.cycles) * GPT2_DECODE_STEPS;
    const double tok_per_s = kFabricMHz * 1e6 / static_cast<double>(step.cycles);
    std::cout << "  cycles/decode-token: " << step.cycles << "  (~" << std::fixed
              << std::setprecision(1) << tok_per_s << " decode-tok/s @ " << kFabricMHz << " MHz)\n";
    std::cout << "  projected prefill + " << GPT2_DECODE_STEPS << " decode steps: " << proj32
              << " cycles\n";

    // ---- verdict -----------------------------------------------------------
    const bool ok = (gate_fail == 0) && (gate_mism == 0) && (dl_mism == 0) &&
                    (argmax == expect_next) && (gate_count == 1u + 9u * kNLayer + 1u + 1u);
    std::cout << "\n  SUMMARY gpt2_decode_step gates=" << gate_count << " gate_fail=" << gate_fail
              << " logits_xcheck=" << dl_mism << " argmax=" << argmax << " prefill_cycles="
              << prefill.cycles << " step_cycles=" << step.cycles << "\n";
    if (!ok) {
        std::cerr << "gpt2_decode_step: FAILED (gates " << gate_fail << " fail / " << gate_mism
                  << " mism, logits xcheck " << dl_mism << ", argmax " << argmax << " vs "
                  << expect_next << ", gate_count " << gate_count << ")\n";
        return kExitMismatch;
    }
    std::cout << "  RESULT gpt2_decode_step_real PASS  (111 stage gates bit-exact vs decode "
                 "goldens; fed token " << fed_token << "; argmax " << argmax << " == decode_tokens[65])\n";
    return kExitOk;
}

}  // namespace
#endif  // GPT2_HAVE_MANIFEST

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv, GPT2_ARTIFACTS_DIR);
        if (!wspec_warp_gate(options)) {
            return kExitSkip;
        }
#if defined(GPT2_HAVE_MANIFEST)
        return run_step(options);
#else
        (void)options;
        std::cout << "SKIP: gpt2_decode_step requires gpt2_manifest.h (models/gpt2/artifacts/)\n";
        return kExitSkip;
#endif
    } catch (const std::exception& e) {
        std::cerr << "gpt2_decode_step_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
