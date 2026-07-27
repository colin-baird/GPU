// ============================================================================
// gpt2_decode_gen_cc_bench.cpp — GPT-2 autoregressive N-token GREEDY GENERATION
// end-to-end on the simulator, Phase 4 (THE deliverable) of
// project-plans/quietly-caching-heron.md.
//
// Runs the full prefill chain (WITH lm_head + per-layer K/V harvest), takes the
// prefill argmax as g[0], then LOOPS the shared run_decode_step routine
// (gpt2_decode_step.h) to autoregressively generate the remaining tokens: decode
// step k (k=1..N-1) feeds g[k-1] at t_prev = 64+k-1 / T_cur = 64+k and returns
// g[k]. The generated id sequence g[0..N-1] must reproduce the Phase-0 fixed
// free-running greedy trace exactly, with every step's int32 logits row
// bit-exact.
//
// TWO MODES (mirroring gpt2_prefill_cc_bench / gpt2_decode_cc_bench):
//
//   REAL (--real; CTest gpt2_decode_gen_real, SKIP 77 without weights OR the
//     decode/ golden tree): real GPT-2 124M weights. Prefill (64-token study
//     prompt) -> g[0] cross-checked == decode_tokens_i32.bin[64] (== 262 ' the')
//     and prefill logits bit-exact vs decode_logits_i32.bin row 0; then N-1
//     decode steps, each gated BOTH: g[k] == decode_tokens_i32.bin[64+k] AND
//     lmC row 0 bit-exact vs decode_logits_i32.bin row k. `--steps N` (default
//     32 == the full golden trace). KV bound asserted: the last fed token lands
//     at cache position 64+N-2 <= 94 < T_MAX (96).
//
//   SYNTH (default; CTest gpt2_decode_gen_synth + _w2, ALWAYS runs, no weights):
//     a small 2-layer d_model=128 (2 heads) d_ff=512 vocab=256 config that runs
//     the REAL step machinery INCLUDING embedding feedback — synthetic wte/wpe
//     tables (via gpt2_prefill_synth.h) so each step embeds the fed-back id with
//     resid_add16 exactly like the real path. A host-side C++ golden composed
//     from the gpt2_golden:: stage routines + attention_decode_row_reference
//     computes the identical steps; every step's logits row + fed id are gated
//     bit-exact. `--steps N` (default 6; >= 5 total => >= 4 decode loops).
//
// NO NEW KERNELS: reuses the block-stage ELFs, the single-token (t1) decode
// variants, matmul_shared (M padded to 64), and attention_decode — plus two new
// DEFINES combos (layernorm_full_synth_t1 / resid_add16_synth_t1) of existing
// sources for the synth config. run_decode_step is the shared step routine,
// unchanged.
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch, 77 skip.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"

#include "../common/gpt2_stage_goldens.h"
#include "../common/launch_sequencer.h"
#include "attention_decode_params.h"
#include "attention_head_params.h"
#include "gpt2_decode_layout.h"
#include "gpt2_decode_step.h"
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
// Synthetic-small (d_model=128 / d_ff=512) re-dimensioned variant ELFs.
#ifndef LAYERNORM_FULL_SYNTH_ELF
#define LAYERNORM_FULL_SYNTH_ELF "layernorm_full_synth_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_SYNTH_ELF
#define RESID_ADD16_SYNTH_ELF "resid_add16_synth_cc_kernel.elf"
#endif
#ifndef LAYERNORM_FULL_SYNTH_T1_ELF
#define LAYERNORM_FULL_SYNTH_T1_ELF "layernorm_full_synth_t1_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_SYNTH_T1_ELF
#define RESID_ADD16_SYNTH_T1_ELF "resid_add16_synth_t1_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_SYNTH_ELF
#define ATTENTION_DECODE_SYNTH_ELF "attention_decode_synth_cc_kernel.elf"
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

// Fold a completed decode-step Agg into a running total (cycles + per-class).
void fold(Agg& tot, const Agg& a) {
    tot.cycles += a.cycles;
    tot.issued += a.issued;
    tot.tensor_tile += a.tensor_tile;
    tot.twait += a.twait;
    tot.barriers += a.barriers;
    tot.divergent += a.divergent;
    for (int ci = 0; ci < kNumCls; ++ci) tot.cls_cycles[ci] += a.cls_cycles[ci];
}

void print_class_split(const Agg& a) {
    for (int ci = 0; ci < kNumCls; ++ci) {
        const double pct = a.cycles ? 100.0 * static_cast<double>(a.cls_cycles[ci]) /
                                          static_cast<double>(a.cycles)
                                    : 0.0;
        std::cout << "    " << std::left << std::setw(10) << cls_name(static_cast<Cls>(ci))
                  << std::right << std::setw(14) << a.cls_cycles[ci] << std::fixed
                  << std::setprecision(1) << std::setw(7) << pct << "%\n";
    }
}

}  // namespace

// ============================================================================
// REAL MODE — full GPT-2 124M prefill + N-token greedy generation.
// ============================================================================
#if defined(GPT2_HAVE_MANIFEST)
namespace {

// Zero rows 1..63 of a [64][row_bytes] int8 A-staging buffer (row 0 written live
// each step by the t1 kernels; the M-padded matmuls read all 64 rows).
void zero_pad_rows(FlatMemory& mem, uint32_t base, uint32_t row_bytes) {
    for (uint32_t r = 1; r < gpt2_decode_step::kMPad; ++r) {
        const uint32_t rb = base + r * row_bytes;
        for (uint32_t i = 0; i < row_bytes; ++i) mem.write8(rb + i, 0);
    }
}

int run_real(const Options& opt, uint32_t steps) {
    using namespace gpt2_prefill;
    using namespace gpt2_decode_step;

    static_assert(GPT2_KV_BASE >= kScratchEnd,
                  "KV cache base overlaps the prefill scratch region");
    static_assert(static_cast<uint64_t>(GPT2_KV_BASE) + GPT2_KV_TOTAL_BYTES <= GPT2_MEM_BYTES,
                  "KV cache overruns the 512 MiB map");
    static_assert(kI32_Vocab == kMPad * kVocabPad * 4u, "lm_head C region size");

    const std::string dir = opt.artifacts_dir;
    const std::string bin = dir + "/gpt2_artifacts.bin";
    const std::string gdir = dir + "/goldens/";
    const std::string ddir = dir + "/decode/";
    const std::string dgdir = ddir + "goldens/";
    if (dir.empty() || file_size_or_absent(bin) == 0 ||
        file_size_or_absent(dir + "/study_tokens.bin") == 0 ||
        file_size_or_absent(ddir + "decode_tokens_i32.bin") == 0 ||
        file_size_or_absent(dgdir + "h0_resid.bin") == 0) {
        std::cout << "SKIP: gpt2 weights and/or decode goldens not found (looked in \"" << dir
                  << "\"); generate the decode tree with `tools/gpt2_model.py decode --emit`. "
                     "gpt2_decode_gen real bench skipped\n";
        return kExitSkip;
    }

    // steps in [1, GPT2_DECODE_STEPS]; the last fed token lands at 64+steps-2 < T_MAX.
    if (steps < 1u || steps > GPT2_DECODE_STEPS) {
        std::cerr << "  --steps must be in [1, " << GPT2_DECODE_STEPS << "]\n";
        return kExitError;
    }
    const uint32_t last_fed_pos = (steps >= 2u) ? (kT + steps - 2u) : (kT - 1u);
    if (last_fed_pos >= GPT2_DECODE_T_MAX) {
        std::cerr << "  KV bound violated: last fed position " << last_fed_pos
                  << " >= T_MAX " << GPT2_DECODE_T_MAX << "\n";
        return kExitError;
    }

    const uint32_t AB = GPT2_ARTIFACT_BASE;
    const auto tokens_raw = read_file(dir + "/study_tokens.bin", kT * 4u);
    const int32_t* tokens = reinterpret_cast<const int32_t*>(tokens_raw.data());
    const auto g_h0 = read_file(gdir + "h0_resid.bin", kT * kC * 2u);
    const auto dec_tokens_raw =
        read_file(ddir + "decode_tokens_i32.bin", (kT + GPT2_DECODE_STEPS) * 4u);
    const int32_t* dec_tokens = reinterpret_cast<const int32_t*>(dec_tokens_raw.data());
    const auto dec_logits_raw =
        read_file(ddir + "decode_logits_i32.bin", GPT2_DECODE_STEPS * kVocabTrue * 4u);
    const int32_t* dec_logits = reinterpret_cast<const int32_t*>(dec_logits_raw.data());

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

    std::cout << "gpt2_decode_gen (real weights): num_warps=" << opt.num_warps
              << " backend=" << opt.memory_backend << " steps=" << steps << "\n";
    std::cout << "  KV bound: last fed token at cache position " << last_fed_pos << " < T_MAX "
              << GPT2_DECODE_T_MAX << " (OK)\n";

    // ---- weight prep (12 layers + lm_head) ---------------------------------
    std::cout << "  pre-transposing weights (12 layers + lm_head)...\n";
    for (uint32_t Lr = 0; Lr < kNLayer; ++Lr) {
        const auto& c = kLayer[Lr];
        load_weight_transposed(bin, c.qkv_wq_off, kQkvN, kC, layer_qkv_wt(Lr), mem);
        load_weight_transposed(bin, c.proj_wq_off, kC, kC, layer_proj_wt(Lr), mem);
        load_weight_transposed(bin, c.fc1_wq_off, kFF, kC, layer_fc1_wt(Lr), mem);
        load_weight_transposed(bin, c.fc2_wq_off, kC, kFF, layer_fc2_wt(Lr), mem);
    }
    load_weight_transposed(bin, GPT2_lm_Wq_OFF, kVocabPad, kC, kLmWt, mem);

    // ---- prefill embedding (resid_add16 gather+requant == h0.resid) --------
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

    // ---- prefill 12-layer chain (WITH K/V harvest into the pinned cache) ----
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
            for (uint32_t t = 0; t < kT; ++t) {
                append_kv_row(mem, kQkv + t * kQkvN, GPT2_KV_BASE, Lr, t, kNHead, kHD, kC,
                              GPT2_DECODE_T_MAX);
            }
        });
        if (g_failed) { std::cerr << "  prefill layer " << Lr << " failed\n"; return kExitIncomplete; }
    }

    // ---- prefill ln_f + lm_head + g[0] -------------------------------------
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

    // g[0] = prefill argmax; cross-check == decode_tokens[64], logits vs row 0.
    const uint32_t last_row = (lm_m - 1u) * kVocabPad;
    uint32_t verify_fail = 0;
    {
        int32_t best = INT32_MIN; uint32_t best_id = 0;
        uint32_t l0_mism = 0;
        for (uint32_t v = 0; v < kVocabTrue; ++v) {
            const int32_t got = static_cast<int32_t>(mem.read32(kLmC + (last_row + v) * 4u));
            if (got > best) { best = got; best_id = v; }
            l0_mism += (got != dec_logits[v]);
        }
        const uint32_t expect0 = static_cast<uint32_t>(dec_tokens[kT]);
        std::cout << "  prefill argmax g[0] = " << best_id << " (expected " << expect0
                  << "); logits vs decode_logits[0]: " << (l0_mism == 0 ? "BIT-EXACT" : "MISMATCH")
                  << " (" << l0_mism << ")\n";
        if (best_id != expect0) { std::cerr << "  g[0] mismatch\n"; ++verify_fail; }
        if (l0_mism != 0) ++verify_fail;
        if (verify_fail) return kExitMismatch;
    }
    std::cout << "  prefill cycles (embed + 12 blocks + ln_f + lm_head): " << prefill.cycles << "\n";

    // ---- decode-step setup -------------------------------------------------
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

    // ---- generation loop ---------------------------------------------------
    std::vector<uint32_t> gen_ids;
    gen_ids.reserve(steps);
    gen_ids.push_back(static_cast<uint32_t>(dec_tokens[kT]));  // g[0] (verified above)
    std::vector<uint64_t> step_cycles;
    Agg gen_total;
    uint32_t id_fail = 0, logit_fail = 0;

    std::cout << "\nGENERATION (" << (steps - 1u) << " decode steps)\n";
    for (uint32_t k = 1; k < steps; ++k) {
        const uint32_t fed = gen_ids[k - 1u];
        const uint32_t t_prev = kT + k - 1u;
        const uint32_t t_cur = kT + k;
        Agg step;
        const StageGate no_gate{};
        const uint32_t got = run_decode_step(model, config, opt, M, layers, db, de,
                                             t_prev, t_cur, fed, no_gate, step);
        if (g_failed) { std::cerr << "  decode step " << k << ": a launch failed\n"; return kExitIncomplete; }

        const uint32_t expect = static_cast<uint32_t>(dec_tokens[kT + k]);
        const int32_t* golden_row = dec_logits + static_cast<size_t>(k) * kVocabTrue;
        uint32_t lm = 0;
        for (uint32_t v = 0; v < kVocabTrue; ++v) {
            const int32_t g = static_cast<int32_t>(mem.read32(kLmC + v * 4u));
            if (g != golden_row[v]) {
                if (lm < 4) {
                    std::cerr << "  step " << k << " logit mism at " << v << ": golden "
                              << golden_row[v] << " got " << g << "\n";
                }
                ++lm;
            }
        }
        const bool id_ok = (got == expect);
        id_fail += !id_ok;
        logit_fail += (lm != 0);
        gen_ids.push_back(got);
        step_cycles.push_back(step.cycles);
        fold(gen_total, step);
        std::cout << "  step " << std::setw(2) << k << " (fed " << std::setw(6) << fed
                  << " @ t=" << std::setw(2) << t_prev << ", T_cur=" << std::setw(2) << t_cur
                  << "): id=" << std::setw(6) << got << (id_ok ? " OK " : " BAD")
                  << "  logits " << (lm == 0 ? "OK" : "FAIL(" + std::to_string(lm) + ")")
                  << "  cycles=" << step.cycles << "\n";
    }

    // ---- report ------------------------------------------------------------
    std::cout << "\nGENERATED ID SEQUENCE (g[0.." << (steps - 1u) << "]):\n ";
    for (uint32_t k = 0; k < steps; ++k) std::cout << " " << gen_ids[k];
    std::cout << "\n";
    std::cout << "GOLDEN    ID SEQUENCE (decode_tokens[64..]):\n ";
    for (uint32_t k = 0; k < steps; ++k) std::cout << " " << dec_tokens[kT + k];
    std::cout << "\n";

    const uint32_t n_decode = steps - 1u;
    std::cout << "\nCYCLES\n";
    std::cout << "  prefill (64-token prompt): " << prefill.cycles << "\n";
    std::cout << "  generation (" << n_decode << " decode steps): " << gen_total.cycles << "\n";
    const uint64_t grand = prefill.cycles + gen_total.cycles;
    std::cout << "  grand total (prefill + generation): " << grand << "\n";
    if (n_decode > 0u) {
        const double cyc_per_dtok = static_cast<double>(gen_total.cycles) / n_decode;
        const double dtok_per_s = kFabricMHz * 1e6 / cyc_per_dtok;
        std::cout << "  cycles/decode-token: " << std::fixed << std::setprecision(1) << cyc_per_dtok
                  << "  (~" << std::setprecision(2) << dtok_per_s << " decode-tok/s @ " << kFabricMHz
                  << " MHz)\n";
        std::cout << "  STAGE-CLASS SPLIT (generation, share of decode cycles)\n";
        print_class_split(gen_total);
    }

    const bool ok = (id_fail == 0) && (logit_fail == 0);
    std::cout << "\n  SUMMARY gpt2_decode_gen steps=" << steps << " id_fail=" << id_fail
              << " logit_fail=" << logit_fail << " prefill_cycles=" << prefill.cycles
              << " gen_cycles=" << gen_total.cycles << " total_cycles=" << grand << "\n";
    if (!ok) {
        std::cerr << "gpt2_decode_gen: FAILED (" << id_fail << " id / " << logit_fail
                  << " logit-row mismatches)\n";
        return kExitMismatch;
    }
    std::cout << "  RESULT gpt2_decode_gen_real PASS  (" << steps
              << " generated ids == golden trace; all logits rows bit-exact)\n";
    return kExitOk;
}

}  // namespace
#endif  // GPT2_HAVE_MANIFEST

// ============================================================================
// SYNTH MODE — 2-layer d_model=128 decode loop with embedding feedback, gated
// bit-exact vs a host-side C++ golden. Always runs (no weights).
// ============================================================================
namespace {

int run_synth(const Options& opt, uint32_t steps) {
    using namespace gpt2_decode_step;
    constexpr uint32_t T = GPT2_DECODE_PROMPT, C = 128, NHEAD = GPT2_KV_SYN_N_HEAD, HD = 64;
    constexpr uint32_t FF = 512, NL = GPT2_DECODE_SYN_N_LAYER, VOCAB = 256;
    constexpr uint32_t QKV_N = 3u * C, T_MAX = GPT2_DECODE_T_MAX;
    const LookupTable sfu = load_lookup_table_image(SFU_IMAGE_PATH);

    if (steps < 2u || (T + steps - 2u) >= T_MAX) {
        std::cerr << "synth: --steps must be in [2, " << (T_MAX - T + 1u) << "]\n";
        return kExitError;
    }

    // --- DRAM map (64 MB config; clear of kernel stacks @ [0x03F00000)) ---
    uint32_t p = 0x00100000u;
    auto alloc = [&](uint32_t bytes) { uint32_t b = p; p += (bytes + 127u) & ~127u; return b; };
    struct LW { uint32_t qkv, proj, fc1, fc2; };
    std::vector<LW> lw(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        lw[L].qkv = alloc(C * QKV_N); lw[L].proj = alloc(C * C);
        lw[L].fc1 = alloc(C * FF); lw[L].fc2 = alloc(FF * C);
    }
    const uint32_t lmWt = alloc(C * VOCAB);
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
    // embedding tables: wte[VOCAB][C] int8, wpe[T_MAX][C] int8.
    const uint32_t wteBase = alloc(VOCAB * C), wpeBase = alloc(T_MAX * C);
    // activation buffers (all [64][*] so the M-padded decode matmuls have 64 rows).
    const uint32_t emb_wte = alloc(T * C * 2), emb_wpe = alloc(T * C);
    const uint32_t resid_cur = alloc(T * C * 2), resid1 = alloc(T * C * 2);
    const uint32_t post_ln = alloc(T * C), qkvC = alloc(T * QKV_N * 4), qkv = alloc(T * QKV_N);
    const uint32_t qHead = alloc(T * HD), kHead = alloc(T * HD), vHead = alloc(T * HD), ctxHead = alloc(T * HD);
    const uint32_t ctx = alloc(T * C), projC = alloc(T * C * 4), attn_out = alloc(T * C);
    const uint32_t fc1C = alloc(T * FF * 4), gelu = alloc(T * FF), fc2C = alloc(T * C * 4), mlp_out = alloc(T * C);
    const uint32_t lnf = alloc(T * C), lmC = alloc(T * VOCAB * 4);
    const uint32_t attn_params = alloc(128), rq_params = alloc(128);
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
    // Embedding rescales: exact wte*8 + wpe*4 (moderate int16 range, no saturation).
    const int32_t kEmbM1 = 33554432, kEmbM2 = 16777216; const uint32_t kEmbS = 22;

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
    std::vector<int8_t> lm_host; gen_wt(mem, lmWt, C, VOCAB, 0x5000u, lm_host);
    std::vector<int32_t> lnf_mln_h, lnf_bq_h;
    gen_lnmln(mem, lnf_mln, C, 0x31u, lnf_mln_h); gen_lnbq(mem, lnf_bq, C, 0x32u, lnf_bq_h);

    // embedding tables + host mirrors (int8).
    std::vector<int8_t> wte_host(static_cast<size_t>(VOCAB) * C), wpe_host(static_cast<size_t>(T_MAX) * C);
    for (uint32_t v = 0; v < VOCAB; ++v)
        for (uint32_t c = 0; c < C; ++c) {
            const int8_t w = sy_i8(0x6000u + v * 131u + c * 977u);
            wte_host[v * C + c] = w; mem.write8(wteBase + v * C + c, static_cast<uint8_t>(w));
        }
    for (uint32_t t = 0; t < T_MAX; ++t)
        for (uint32_t c = 0; c < C; ++c) {
            const int8_t w = sy_i8(0x7000u + t * 131u + c * 977u);
            wpe_host[t * C + c] = w; mem.write8(wpeBase + t * C + c, static_cast<uint8_t>(w));
        }
    // synthetic prompt ids (64), deterministic in [0, VOCAB).
    std::vector<uint32_t> prompt(T);
    for (uint32_t t = 0; t < T; ++t) prompt[t] = sy_mix(0x8000u + t * 2654435761u) % VOCAB;

    // ======================= C++ GOLDEN =======================
    using namespace gpt2_golden;
    auto ln_row = [&](const int16_t* x, const std::vector<int32_t>& mln,
                      const std::vector<int32_t>& bq, uint32_t s, int8_t* out) {
        ln_reference_row(x, C, kLnP, kLnQ, mln.data(), bq.data(), s, kEps, sfu, kFidRsqrt, out);
    };
    // KV mirror per layer: K and V, int8 [NHEAD][T_MAX][HD] (head-major, like the cache).
    std::vector<std::vector<int8_t>> Kmir(NL, std::vector<int8_t>(static_cast<size_t>(NHEAD) * T_MAX * HD, 0));
    std::vector<std::vector<int8_t>> Vmir(NL, std::vector<int8_t>(static_cast<size_t>(NHEAD) * T_MAX * HD, 0));

    // --- prefill golden: embedding -> 2 blocks -> ln_f -> lm_head -> g[0] ---
    std::vector<int16_t> gr(static_cast<size_t>(T) * C);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t c = 0; c < C; ++c)
            gr[t * C + c] = resid_add16_elem(static_cast<int16_t>(wte_host[prompt[t] * C + c]),
                                             wpe_host[t * C + c], kEmbM1, kEmbM2, kEmbS);
    for (uint32_t L = 0; L < NL; ++L) {
        std::vector<int8_t> pln(T * C);
        for (uint32_t t = 0; t < T; ++t) ln_row(&gr[t * C], hc[L].ln1_mln, hc[L].ln1_bq, kLnS, &pln[t * C]);
        std::vector<int32_t> qc(T * QKV_N);
        matmul_i32(pln.data(), hw[L].qkv.data(), T, QKV_N, C, qc.data());
        std::vector<int8_t> q8(T * QKV_N);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < QKV_N; ++c)
            q8[t * QKV_N + c] = requant_plain_elem(qc[t * QKV_N + c], hc[L].qkv_bias[c], hc[L].qkv_M[c], kQkvS);
        // fill KV mirror prompt rows 0..T-1.
        for (uint32_t h = 0; h < NHEAD; ++h) for (uint32_t t = 0; t < T; ++t) for (uint32_t d = 0; d < HD; ++d) {
            Kmir[L][(h * T_MAX + t) * HD + d] = q8[t * QKV_N + 1u * C + h * HD + d];
            Vmir[L][(h * T_MAX + t) * HD + d] = q8[t * QKV_N + 2u * C + h * HD + d];
        }
        std::vector<int8_t> gctx(T * C);
        for (uint32_t h = 0; h < NHEAD; ++h) {
            std::vector<int8_t> qh(T * HD), kh(T * HD), vh(T * HD), ch(T * HD);
            for (uint32_t t = 0; t < T; ++t) for (uint32_t d = 0; d < HD; ++d) {
                qh[t * HD + d] = q8[t * QKV_N + 0u * C + h * HD + d];
                kh[t * HD + d] = q8[t * QKV_N + 1u * C + h * HD + d];
                vh[t * HD + d] = q8[t * QKV_N + 2u * C + h * HD + d];
            }
            attention_head_reference(qh.data(), kh.data(), vh.data(), T, HD, sfu, kFidExp2Neg,
                                     kFidRecipNorm, kScoreM, kScoreS, &hc[L].ctx_M[h * HD], kCtxS, ch.data());
            for (uint32_t t = 0; t < T; ++t) for (uint32_t d = 0; d < HD; ++d)
                gctx[t * C + h * HD + d] = ch[t * HD + d];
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
    std::vector<int8_t> glnf(T * C);
    for (uint32_t t = 0; t < T; ++t) ln_row(&gr[t * C], lnf_mln_h, lnf_bq_h, kLnS, &glnf[t * C]);
    std::vector<int32_t> glogit_pf(T * VOCAB);
    matmul_i32(glnf.data(), lm_host.data(), T, VOCAB, C, glogit_pf.data());
    std::vector<uint32_t> ggen;                 // golden generated ids
    std::vector<std::vector<int32_t>> glogit;   // golden per-step logits (steps rows)
    {
        const int32_t* r = &glogit_pf[(T - 1u) * VOCAB];
        glogit.emplace_back(r, r + VOCAB);
        int32_t best = INT32_MIN; uint32_t bid = 0;
        for (uint32_t v = 0; v < VOCAB; ++v) if (r[v] > best) { best = r[v]; bid = v; }
        ggen.push_back(bid);
    }

    // --- decode golden: per step, single-row block with the KV mirror ---
    for (uint32_t k = 1; k < steps; ++k) {
        const uint32_t fed = ggen[k - 1u];
        const uint32_t pos = T + k - 1u, t_cur = T + k;
        std::vector<int16_t> rrow(C);
        for (uint32_t c = 0; c < C; ++c)
            rrow[c] = resid_add16_elem(static_cast<int16_t>(wte_host[fed * C + c]),
                                       wpe_host[pos * C + c], kEmbM1, kEmbM2, kEmbS);
        for (uint32_t L = 0; L < NL; ++L) {
            std::vector<int8_t> pln(C);
            ln_row(rrow.data(), hc[L].ln1_mln, hc[L].ln1_bq, kLnS, pln.data());
            std::vector<int32_t> qc(QKV_N);
            matmul_i32(pln.data(), hw[L].qkv.data(), 1, QKV_N, C, qc.data());
            std::vector<int8_t> qrow(QKV_N);
            for (uint32_t c = 0; c < QKV_N; ++c)
                qrow[c] = requant_plain_elem(qc[c], hc[L].qkv_bias[c], hc[L].qkv_M[c], kQkvS);
            // append this token's K/V at cache position `pos`.
            for (uint32_t h = 0; h < NHEAD; ++h) for (uint32_t d = 0; d < HD; ++d) {
                Kmir[L][(h * T_MAX + pos) * HD + d] = qrow[1u * C + h * HD + d];
                Vmir[L][(h * T_MAX + pos) * HD + d] = qrow[2u * C + h * HD + d];
            }
            std::vector<int8_t> ctxrow(C);
            for (uint32_t h = 0; h < NHEAD; ++h) {
                attention_decode_row_reference(&qrow[h * HD], &Kmir[L][h * T_MAX * HD],
                                               &Vmir[L][h * T_MAX * HD], t_cur, HD, sfu,
                                               kFidExp2Neg, kFidRecipNorm, kScoreM, kScoreS,
                                               &hc[L].ctx_M[h * HD], kCtxS, &ctxrow[h * HD]);
            }
            std::vector<int32_t> pc(C);
            matmul_i32(ctxrow.data(), hw[L].proj.data(), 1, C, C, pc.data());
            std::vector<int8_t> ao(C);
            for (uint32_t c = 0; c < C; ++c)
                ao[c] = requant_plain_elem(pc[c], hc[L].proj_bias[c], hc[L].proj_M[c], kProjS);
            std::vector<int16_t> r1(C);
            for (uint32_t c = 0; c < C; ++c) r1[c] = resid_add16_elem(rrow[c], ao[c], kResid1H, kResid1A, kResid1S);
            std::vector<int8_t> pln2(C);
            ln_row(r1.data(), hc[L].ln2_mln, hc[L].ln2_bq, kLnS, pln2.data());
            std::vector<int32_t> f1(FF);
            matmul_i32(pln2.data(), hw[L].fc1.data(), 1, FF, C, f1.data());
            std::vector<int8_t> glv(FF);
            for (uint32_t c = 0; c < FF; ++c)
                glv[c] = requant_gelu_elem(f1[c], hc[L].fc1_bias[c], hc[L].fc1_M[c], kFc1S,
                                           hc[L].gelu_M[c], kGeluS, sfu, kFidGelu);
            std::vector<int32_t> f2(C);
            matmul_i32(glv.data(), hw[L].fc2.data(), 1, C, FF, f2.data());
            std::vector<int8_t> mo(C);
            for (uint32_t c = 0; c < C; ++c)
                mo[c] = requant_plain_elem(f2[c], hc[L].fc2_bias[c], hc[L].fc2_M[c], kFc2S);
            for (uint32_t c = 0; c < C; ++c) rrow[c] = resid_add16_elem(r1[c], mo[c], kResid2H, kResid2A, kResid2S);
        }
        std::vector<int8_t> lnfrow(C);
        ln_row(rrow.data(), lnf_mln_h, lnf_bq_h, kLnS, lnfrow.data());
        std::vector<int32_t> logit(VOCAB);
        matmul_i32(lnfrow.data(), lm_host.data(), 1, VOCAB, C, logit.data());
        int32_t best = INT32_MIN; uint32_t bid = 0;
        for (uint32_t v = 0; v < VOCAB; ++v) if (logit[v] > best) { best = logit[v]; bid = v; }
        glogit.push_back(logit);
        ggen.push_back(bid);
    }

    // ======================= DEVICE =======================
    // --- prefill device chain: embedding -> 2 blocks (+harvest) -> ln_f -> lm_head ---
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t c = 0; c < C; ++c) {
            const int8_t w = wte_host[prompt[t] * C + c];
            mem.write16(emb_wte + (t * C + c) * 2u, static_cast<uint16_t>(static_cast<int16_t>(w)));
            mem.write8(emb_wpe + t * C + c, static_cast<uint8_t>(wpe_host[t * C + c]));
        }
    Agg prefill;
    if (!do_launch(model, config, RESID_ADD16_SYNTH_ELF,
                   {emb_wte, emb_wpe, resid_cur, static_cast<uint32_t>(kEmbM1),
                    static_cast<uint32_t>(kEmbM2), kEmbS},
                   opt.max_cycles, Cls::Resid, prefill, "synth embedding")) {
        return kExitIncomplete;
    }

    const BlockDims dims{C, QKV_N, FF, T, NHEAD, HD};
    const BlockBufs bufs{resid_cur, resid1, post_ln, qkvC, qkv, qHead, kHead, vHead, ctxHead,
                         ctx, projC, attn_out, fc1C, gelu, fc2C, mlp_out, attn_params, rq_params};
    const MatmulElfs mm = matmul_elfs(opt);
    const ChainElfs pf_elfs{LAYERNORM_FULL_SYNTH_ELF, ATTENTION_HEAD_ELF, mm.shared,
                            REQUANT_PLAIN_ELF, REQUANT_GELU_ELF, RESID_ADD16_SYNTH_ELF,
                            mm.fused_plain, mm.fused_gelu, mm.fused_resid};
    std::vector<LayerRT> layers(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        layers[L] = LayerRT{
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
        run_block(model, config, opt, dims, bufs, pf_elfs, layers[L], prefill, [&]() {
            for (uint32_t t = 0; t < T; ++t)
                append_kv_row(mem, qkv + t * QKV_N, kv_base, L, t, NHEAD, HD, C, T_MAX);
        });
        if (g_failed) { std::cerr << "synth: prefill layer " << L << " failed\n"; return kExitIncomplete; }
    }
    do_launch(model, config, LAYERNORM_FULL_SYNTH_ELF,
              {resid_cur, lnf, lnf_mln, lnf_bq, kLnS, kEps}, opt.max_cycles, Cls::LN, prefill, "ln_f");
    if (g_failed) return kExitIncomplete;
    do_launch(model, config, mm.shared, {lnf, lmWt, lmC, T, VOCAB, C},
              opt.max_cycles, Cls::Matmul, prefill, "lm_head");
    if (g_failed) return kExitIncomplete;

    // g[0] from the prefill last row + logits vs golden.
    std::vector<uint32_t> gen_ids;
    uint32_t id_fail = 0, logit_fail = 0;
    {
        const uint32_t base = (T - 1u) * VOCAB;
        int32_t best = INT32_MIN; uint32_t bid = 0; uint32_t lm = 0;
        for (uint32_t v = 0; v < VOCAB; ++v) {
            const int32_t got = static_cast<int32_t>(mem.read32(lmC + (base + v) * 4u));
            if (got > best) { best = got; bid = v; }
            lm += (got != glogit[0][v]);
        }
        gen_ids.push_back(bid);
        id_fail += (bid != ggen[0]);
        logit_fail += (lm != 0);
    }

    // --- decode loop on device (run_decode_step) ---
    for (uint32_t r = 1; r < kMPad; ++r) {  // zero A-staging pad rows (once)
        for (uint32_t i = 0; i < C; ++i) { mem.write8(post_ln + r * C + i, 0); mem.write8(ctx + r * C + i, 0); mem.write8(lnf + r * C + i, 0); }
        for (uint32_t i = 0; i < FF; ++i) mem.write8(gelu + r * FF + i, 0);
    }
    const DecodeModel M{
        0u, wteBase, wpeBase, kEmbM1, kEmbM2, kEmbS,
        lmWt, lnf_mln, lnf_bq, kLnS, kEps,
        C, QKV_N, FF, VOCAB, VOCAB, NHEAD, HD, T_MAX, kv_base,
    };
    const DecodeBufs db{emb_wte, emb_wpe, resid_cur, resid1, post_ln, qkvC, qkv,
                        ctx, projC, attn_out, fc1C, gelu, fc2C, mlp_out, lnf, lmC,
                        attn_params, rq_params};
    const DecodeElfs de{LAYERNORM_FULL_SYNTH_T1_ELF, MATMUL_SHARED_ELF, REQUANT_PLAIN_T1_ELF,
                        REQUANT_GELU_T1_ELF, RESID_ADD16_SYNTH_T1_ELF, ATTENTION_DECODE_SYNTH_ELF,
                        MATMUL_MT16_ELF};
    Agg gen_total;
    for (uint32_t k = 1; k < steps; ++k) {
        const uint32_t fed = gen_ids[k - 1u];
        Agg step;
        const StageGate no_gate{};
        const uint32_t got = run_decode_step(model, config, opt, M, layers, db, de,
                                             T + k - 1u, T + k, fed, no_gate, step);
        if (g_failed) { std::cerr << "synth: decode step " << k << " failed\n"; return kExitIncomplete; }
        uint32_t lm = 0;
        for (uint32_t v = 0; v < VOCAB; ++v)
            lm += (static_cast<int32_t>(mem.read32(lmC + v * 4u)) != glogit[k][v]);
        id_fail += (got != ggen[k]);
        logit_fail += (lm != 0);
        gen_ids.push_back(got);
        fold(gen_total, step);
    }

    // ---- report ----
    std::cout << "gpt2_decode_gen (C kernel_cc, synthetic-small: " << NL << " layers, d_model="
              << C << ", " << NHEAD << " heads, d_ff=" << FF << ", vocab=" << VOCAB << ", T=" << T
              << ", steps=" << steps << ")\n";
    std::cout << "  resident warps: " << opt.num_warps << "  backend: " << opt.memory_backend << "\n";
    std::cout << "  device gen ids:";
    for (uint32_t k = 0; k < steps; ++k) std::cout << " " << gen_ids[k];
    std::cout << "\n  golden gen ids:";
    for (uint32_t k = 0; k < steps; ++k) std::cout << " " << ggen[k];
    std::cout << "\n  id mismatches: " << id_fail << "  logit-row mismatches: " << logit_fail << "\n";
    std::cout << "  prefill cycles: " << prefill.cycles << "  generation cycles ("
              << (steps - 1u) << " steps): " << gen_total.cycles << "\n";
    if (id_fail != 0 || logit_fail != 0) {
        std::cerr << "gpt2_decode_gen synth: MISMATCH vs C++ golden\n";
        return kExitMismatch;
    }
    // canonical metric lines for run_workload_benchmarks.sh
    std::cout << "  cycles: " << (prefill.cycles + gen_total.cycles) << "\n";
    std::cout << "  issued instructions: " << (prefill.issued + gen_total.issued) << "\n";
    std::cout << "  RESULT gpt2_decode_gen_synth PASS (prefill + " << (steps - 1u)
              << " decode steps bit-exact vs C++ golden; ids + per-step logits)\n";
    return kExitOk;
}

}  // namespace

// ---- --steps extraction (before the shared parser, which rejects unknowns) --
namespace {
uint32_t extract_steps(int& argc, char* argv[], uint32_t dflt) {
    uint32_t steps = dflt;
    int w = 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--steps" && i + 1 < argc) {
            steps = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (a.rfind("--steps=", 0) == 0) {
            steps = static_cast<uint32_t>(std::stoul(a.substr(8), nullptr, 0));
        } else {
            argv[w++] = argv[i];
        }
    }
    argc = w;
    return steps;
}
}  // namespace

int main(int argc, char* argv[]) {
    try {
        // Default steps differ by mode; peek at --real to pick the default.
        bool real = false;
        for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--real") real = true;
        const uint32_t steps = extract_steps(argc, argv, real ? 32u : 6u);
        const Options options = parse_options(argc, argv, GPT2_ARTIFACTS_DIR);
        if (!wspec_warp_gate(options)) {
            return kExitSkip;
        }
        if (options.real_mode) {
#if defined(GPT2_HAVE_MANIFEST)
            return run_real(options, steps);
#else
            std::cout << "SKIP: --real requires gpt2_manifest.h (models/gpt2/artifacts/)\n";
            return kExitSkip;
#endif
        }
        return run_synth(options, steps);
    } catch (const std::exception& e) {
        std::cerr << "gpt2_decode_gen_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
