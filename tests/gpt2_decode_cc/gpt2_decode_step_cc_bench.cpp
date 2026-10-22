// ============================================================================
// gpt2_decode_step_cc_bench.cpp — GPT-2 autoregressive decode, ONE step end-to-
// end on real weights.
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
//      -> 12 blocks (each: ln1 -> qkv matmul+requant -> append K/V ->
//      attention_decode(T_cur=65) -> proj matmul+requant+resid1 -> ln2 ->
//      fc1 matmul+gelu -> fc2 matmul+requant+resid2, the epilogs fused into
//      the narrow-M projections) -> ln_f -> lm_head matmul. EVERY stored stage's
//      live row is gated BIT-EXACT vs the corresponding decode/goldens/*.bin
//      (1 + 7*12 + 1 + 1 = 87 gates; GPT2_NO_FUSE=1 runs the unfused chain, which
//      also stores and gates the two int8 projection deltas: 111).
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
#include "gpt2_decode_prefill.h"   // shared real-weight prefill (weights, embed, blocks, head)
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
// The decode attention kernel (the elementwise stages reuse the block-stage ELFs
// above: their row count is a launch argument, not a build).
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
    // RUNTIME KV-cache depth for this run. GPT2_DECODE_T_MAX is the pinned map
    // budget's ceiling; every stride/address below is derived from this value.
    constexpr uint32_t kTMax = GPT2_DECODE_T_MAX;
    using namespace gpt2_decode_step;

    // Layout invariants: the pinned KV cache sits above the prefill scratch and
    // fits the 512 MiB map (both layouts in scope here).
    static_assert(GPT2_KV_BASE >= kMap.scratch_end,
                  "KV cache base overlaps the prefill scratch region");
    static_assert(static_cast<uint64_t>(GPT2_KV_BASE) + GPT2_KV_TOTAL_BYTES <= GPT2_MEM_BYTES,
                  "KV cache overruns the 512 MiB map");
    // The reused lm_head C region ([64][vocab_pad] int32) is big enough for the
    // decode step's lm_head (same [64][vocab_pad] shape).
    static_assert(kMap.emb_wte - kMap.lm_c == kMPad * kVocabPad * 4u, "lm_head C region size");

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

    const gpt2_decode_prefill::PrefillRT prt = gpt2_decode_prefill::default_rt(opt);

    SimConfig config;
    config.num_warps = opt.num_warps;
    config.external_memory_size_bytes = memory_bytes_for(prt.lo);
    config.memory_backend = opt.memory_backend;
    config.dramsim3_config_path = opt.dramsim3_config_path;
    config.fpga_clock_mhz = opt.fpga_clock_mhz;
    apply_sim_overrides(config, opt);
    config.validate();
    FunctionalModel model(config);
    load_data(model, bin, AB);
    load_lookup_table(model, SFU_IMAGE_PATH);
    auto& mem = model.memory();

    std::cout << "gpt2_decode_step (one decode step, real weights): num_warps=" << opt.num_warps
              << " num_sms=" << opt.num_sms << (opt.place_weights ? " weights=slice1" : "")
              << " backend=" << opt.memory_backend << "\n";
    std::cout << "  fed token (prefill argmax expected) = " << fed_token
              << "; decode-step argmax expected = " << expect_next << "\n";

    // ---- weight prep (12 layers + lm_head, one-time HPS-DMA analog) ---------
    std::cout << "  pre-transposing weights (12 layers + lm_head)...\n";
    gpt2_decode_prefill::prep_weights(mem, bin, prt.lo);

    // ---- prefill launch 0: embedding gather + requant via resid_add16 ------
    Agg prefill;
    if (!gpt2_decode_prefill::embed_prompt(model, config, opt, tokens, prt, prefill)) {
        return kExitIncomplete;
    }
    if (compare_region<int16_t>(model, kMap.resid_cur, g_h0, kT * kC, "prefill h0.resid") != 0) {
        std::cerr << "  prefill embedding NOT bit-exact vs h0.resid\n";
        return kExitMismatch;
    }

    // ---- prefill 12-layer chain (WITH K/V harvest) -------------------------
    const std::vector<LayerRT> layers = gpt2_decode_prefill::build_layers(AB, prt.lo);
    if (!gpt2_decode_prefill::run_blocks(model, config, opt, layers, prt, GPT2_KV_BASE, kTMax, prefill)) {
        return kExitIncomplete;
    }

    // ---- prefill ln_f + lm_head + argmax cross-check -----------------------
    uint32_t logits_row = 0;
    if (!gpt2_decode_prefill::run_head(model, config, opt, prt, prefill, logits_row, kT - 1u)) {
        return kExitIncomplete;
    }
    {
        const uint32_t best_id = gpt2_decode_prefill::argmax_true_vocab(mem, logits_row);
        std::cout << "  prefill argmax = " << best_id << " (expected fed token " << fed_token << ")\n";
        if (best_id != fed_token) {
            std::cerr << "  prefill argmax " << best_id << " != fed token " << fed_token << "\n";
            return kExitMismatch;
        }
    }
    std::cout << "  prefill cycles (embed + 12 blocks + ln_f + lm_head): " << prefill.cycles << "\n";

    // ---- decode step: init A-staging pad rows, build model/bufs/elfs -------
    zero_pad_rows(mem, kMap.post_ln, kC);
    zero_pad_rows(mem, kMap.ctx, kC);
    zero_pad_rows(mem, kMap.gelu, kFF);
    zero_pad_rows(mem, kMap.lnf, kC);

    const DecodeModel M{
        AB, GPT2_wte_q_OFF, GPT2_wpe_q_OFF,
        GPT2_emb_M16_1, GPT2_emb_M16_2, GPT2_emb_s16,
        prt.lo.lm_wt,
        AB + GPT2_lnf_Mln_OFF, AB + GPT2_lnf_bq_OFF, GPT2_lnf_s, GPT2_lnf_eps_ssq,
        kC, kQkvN, kFF, kVocabPad, kVocabTrue, kNHead, kHD, kTMax,
        GPT2_KV_BASE,
        gpt2_ad_scratch_base(GPT2_KV_BASE, 1u, kNLayer, kNHead, kHD, kTMax),
        gpt2_ad_row_stride(kTMax),
    };
    const DecodeBufs db{kMap.emb_wte, kMap.emb_wpe, kMap.resid_cur, kMap.resid1, kMap.post_ln, kMap.qkv_c, kMap.qkv,
                        kMap.ctx, kMap.proj_c, kMap.attn_out, kMap.fc1_c, kMap.gelu, kMap.fc2_c, kMap.mlp_out, kMap.lnf,
                        kMap.lm_c, kMap.attn_params, kMap.rq_params};
    const DecodeElfs de{LAYERNORM_FULL_ELF, MATMUL_SHARED_ELF, REQUANT_PLAIN_ELF,
                        REQUANT_GELU_ELF, RESID_ADD16_ELF, ATTENTION_DECODE_ELF,
                        gpt2_decode_batch::narrow_elfs(opt), LAYERNORM_SPLIT_ELF};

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

    // ---- logits cross-checks (in addition to the golden stage gates) -------
    // lmC row 0 == decode_logits_i32.bin row 1 (the step-0 fixed last row).
    const int32_t* dl1 = dec_logits + 1u * kVocabTrue;
    uint32_t dl_mism = 0;
    for (uint32_t v = 0; v < kVocabTrue; ++v) {
        const int32_t got = static_cast<int32_t>(mem.read32(kMap.lm_c + v * 4u));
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
    const double tok_per_s = opt.fpga_clock_mhz * 1e6 / static_cast<double>(step.cycles);
    std::cout << "  cycles/decode-token: " << step.cycles << "  (~" << std::fixed
              << std::setprecision(1) << tok_per_s << " decode-tok/s @ " << opt.fpga_clock_mhz
              << " MHz)\n";
    std::cout << "  projected prefill + " << GPT2_DECODE_STEPS << " decode steps: " << proj32
              << " cycles\n";

    // ---- verdict -----------------------------------------------------------
    const uint32_t gates_per_layer = gpt2_decode_batch::decode_fuses_epilogs(de.matmul_narrow, opt)
                                         ? gpt2_decode_batch::kDecodeGatesPerLayerFused
                                         : gpt2_decode_batch::kDecodeGatesPerLayer;
    const uint32_t expect_gates = 1u + gates_per_layer * kNLayer + 1u + 1u;
    const bool ok = (gate_fail == 0) && (gate_mism == 0) && (dl_mism == 0) &&
                    (argmax == expect_next) && (gate_count == expect_gates);
    std::cout << "\n  SUMMARY gpt2_decode_step gates=" << gate_count << " gate_fail=" << gate_fail
              << " logits_xcheck=" << dl_mism << " argmax=" << argmax << " prefill_cycles="
              << prefill.cycles << " step_cycles=" << step.cycles << "\n";
    if (!ok) {
        std::cerr << "gpt2_decode_step: FAILED (gates " << gate_fail << " fail / " << gate_mism
                  << " mism, logits xcheck " << dl_mism << ", argmax " << argmax << " vs "
                  << expect_next << ", gate_count " << gate_count << ")\n";
        return kExitMismatch;
    }
    std::cout << "  RESULT gpt2_decode_step_real PASS  (" << gate_count
              << " stage gates bit-exact vs decode goldens; fed token " << fed_token
              << "; argmax " << argmax << " == decode_tokens[65])\n";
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
