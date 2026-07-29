// ============================================================================
// gpt2_decode_prefill.h — the REAL-weight GPT-2 prefill that every decode bench
// runs before it can decode anything: weight prep, the embedding gather, the
// 12-layer block chain WITH the per-layer K/V harvest into a pinned KV cache,
// ln_f, and the narrow-M lm_head.
//
// WHY IT LIVES HERE. Three decode benches (gpt2_decode_step_cc_bench,
// gpt2_decode_gen_cc_bench and the batched gpt2_decode_batch_cc_bench) need the
// IDENTICAL prefill — same launches, same order, same ELF arms — because their
// gates are all stated relative to the flagship prefill configuration
// (43.76M cycles, argmax 262). Sharing it here means a change to the chain, the
// matmul arm selection or the lm_head override lands in all three at once
// instead of drifting. The batched bench additionally needs it PARAMETERIZED
// over (prompt, kv_base) so it can fill one stream's cache at a time
// (project-plans/widely-weaving-wren.md § Phase 1), which is exactly what these
// routines take.
//
// WHAT STAYS IN THE BENCHES. Everything gate-shaped: the h0.resid compare after
// the embedding, the prefill-argmax / logits-row cross-checks, the reporting.
// These routines only launch and report failure through gpt2_chain::g_failed
// (checked via their bool return), matching the chain's existing discipline.
//
// REAL-ONLY. Every address here comes from gpt2_prefill_layout.h /
// gpt2_manifest.h / gpt2_layer_consts.h, so this header is only includable in a
// GPT2_HAVE_MANIFEST build (the benches include it inside that guard).
//
// Header-only, C++17. Names live in namespace gpt2_decode_prefill.
// ============================================================================
#ifndef GPT2_DECODE_PREFILL_H
#define GPT2_DECODE_PREFILL_H

#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"

#include "gpt2_decode_batch.h"
#include "gpt2_decode_layout.h"
#include "gpt2_layer_consts.h"
#include "gpt2_manifest.h"
#include "gpt2_prefill_chain.h"
#include "gpt2_prefill_layout.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

// Block-stage ELFs. CMake supplies the real paths via target_compile_definitions
// (so these #ifndef fallbacks only fire in a standalone compile); the matmul
// ELFs + arm selection come from gpt2_prefill_chain.h.
#ifndef LAYERNORM_FULL_ELF
#define LAYERNORM_FULL_ELF "layernorm_full_cc_kernel.elf"
#endif
#ifndef ATTENTION_HEAD_ELF
#define ATTENTION_HEAD_ELF "attention_head_cc_kernel.elf"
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

namespace gpt2_decode_prefill {

using namespace gpu_sim;
using namespace gpt2_prefill;
using gpt2_chain::Agg;
using gpt2_chain::BlockBufs;
using gpt2_chain::BlockDims;
using gpt2_chain::ChainElfs;
using gpt2_chain::Cls;
using gpt2_chain::do_launch;
using gpt2_chain::g_failed;
using gpt2_chain::LayerRT;
using gpt2_chain::load_weight_transposed;
using gpt2_chain::MatmulElfs;
using gpt2_chain::Options;
using gpt2_chain::run_block;

// ---- fixed descriptors over the real prefill scratch map --------------------
inline BlockDims block_dims() { return BlockDims{kC, kQkvN, kFF, kT, t_pad_m_for(kT), kNHead, kHD}; }

inline BlockBufs block_bufs() {
    return BlockBufs{kMap.resid_cur, kMap.resid1, kMap.post_ln, kMap.qkv_c, kMap.qkv, kMap.q_head, kMap.k_head,
                     kMap.v_head, kMap.ctx_head, kMap.ctx, kMap.proj_c, kMap.attn_out, kMap.fc1_c, kMap.gelu,
                     kMap.fc2_c, kMap.mlp_out, kMap.attn_params, kMap.rq_params};
}

inline ChainElfs chain_elfs(const MatmulElfs& mm) {
    return ChainElfs{LAYERNORM_FULL_ELF, ATTENTION_HEAD_ELF, mm.shared,
                     REQUANT_PLAIN_ELF, REQUANT_GELU_ELF, RESID_ADD16_ELF,
                     mm.fused_plain, mm.fused_gelu, mm.fused_resid};
}

// ---- one-time weight prep (12 layers + lm_head) -----------------------------
// Host-side [out][in] -> [in][out] transpose into the resident weight region:
// the HPS-DMA weight-prep analog, not simulated fabric traffic.
inline void prep_weights(FlatMemory& mem, const std::string& bin) {
    for (uint32_t L = 0; L < kNLayer; ++L) {
        const auto& c = kLayer[L];
        load_weight_transposed(bin, c.qkv_wq_off, kQkvN, kC, kMap.layer_qkv_wt(L), mem);
        load_weight_transposed(bin, c.proj_wq_off, kC, kC, kMap.layer_proj_wt(L), mem);
        load_weight_transposed(bin, c.fc1_wq_off, kFF, kC, kMap.layer_fc1_wt(L), mem);
        load_weight_transposed(bin, c.fc2_wq_off, kC, kFF, kMap.layer_fc2_wt(L), mem);
    }
    load_weight_transposed(bin, GPT2_lm_Wq_OFF, kVocabPad, kC, kMap.lm_wt, mem);
}

// ---- per-layer runtime constants from the manifest --------------------------
inline std::vector<LayerRT> build_layers(uint32_t AB) {
    std::vector<LayerRT> layers(kNLayer);
    for (uint32_t L = 0; L < kNLayer; ++L) {
        const auto& c = kLayer[L];
        layers[L] = LayerRT{
            AB + c.ln1_mln_off, AB + c.ln1_bq_off, c.ln1_s, c.ln1_eps_ssq,
            kMap.layer_qkv_wt(L), AB + c.qkv_bias_off, AB + c.qkv_m_off, c.qkv_s,
            c.score_m, c.score_s, c.ctx_s, AB + c.ctx_m_off,
            kMap.layer_proj_wt(L), AB + c.proj_bias_off, AB + c.proj_m_off, c.proj_s,
            c.resid1_m16h, c.resid1_m16a, c.resid1_s16,
            AB + c.ln2_mln_off, AB + c.ln2_bq_off, c.ln2_s, c.ln2_eps_ssq,
            kMap.layer_fc1_wt(L), AB + c.fc1_bias_off, AB + c.fc1_m_off, c.fc1_s,
            AB + c.gelu_m_off, c.gelu_s,
            kMap.layer_fc2_wt(L), AB + c.fc2_bias_off, AB + c.fc2_m_off, c.fc2_s,
            c.resid2_m16h, c.resid2_m16a, c.resid2_s16,
        };
    }
    return layers;
}

// ---- launch 0: embedding gather + requant (== h0.resid) ---------------------
// Host-gathers wte_q[tokens[t]] (int16) and wpe_q[t] (int8) for the whole prompt,
// then one resid_add16 launch produces the int16 residual carry in kMap.resid_cur.
inline bool embed_prompt(FunctionalModel& model, SimConfig& config, const Options& opt,
                         const int32_t* tokens, Agg& agg) {
    auto& mem = model.memory();
    const uint32_t AB = GPT2_ARTIFACT_BASE;
    for (uint32_t t = 0; t < kT; ++t) {
        const uint32_t id = static_cast<uint32_t>(tokens[t]);
        const uint32_t wte_row = AB + GPT2_wte_q_OFF + id * kC;
        const uint32_t wpe_row = AB + GPT2_wpe_q_OFF + t * kC;
        for (uint32_t ci = 0; ci < kC; ++ci) {
            const int8_t w = static_cast<int8_t>(mem.read8(wte_row + ci));
            mem.write16(kMap.emb_wte + (t * kC + ci) * 2u,
                        static_cast<uint16_t>(static_cast<int16_t>(w)));
            mem.write8(kMap.emb_wpe + t * kC + ci, mem.read8(wpe_row + ci));
        }
    }
    return do_launch(model, config, RESID_ADD16_ELF,
                     {kMap.emb_wte, kMap.emb_wpe, kMap.resid_cur, static_cast<uint32_t>(GPT2_emb_M16_1),
                      static_cast<uint32_t>(GPT2_emb_M16_2),
                      gpt2_rows::ra_arg5(GPT2_emb_s16, kT)},
                     opt.max_cycles, Cls::Resid, agg, "prefill embedding");
}

// ---- the 12-layer block chain, harvesting K/V into `kv_base` ----------------
// `kv_base` is the base of ONE stream's whole cache (the batched bench passes
// gpt2_kv_base_of_stream(s, t_max); the single-stream benches pass GPT2_KV_BASE
// == stream 0). Positions 0..kT-1 of every layer are appended, one row per head.
// `t_max` is the RUNTIME cache depth the addressing strides are built from (the
// pinned real config's GPT2_DECODE_T_MAX is its budgeted ceiling).
inline bool run_blocks(FunctionalModel& model, SimConfig& config, const Options& opt,
                       const std::vector<LayerRT>& layers, uint32_t kv_base, uint32_t t_max,
                       Agg& agg) {
    auto& mem = model.memory();
    // The harvest appends prompt positions 0..kT-1 into a cache whose runtime
    // depth is t_max, so a prompt longer than the cache would write past the
    // stream's region. This prefill is pinned to kT (the decode benches' fixed
    // prompt length); the check is here so an arbitrary-length caller cannot
    // silently corrupt the KV map (arbitrary-length PREFILL harvests nothing —
    // the prefill bench passes no hook — and lifting the cache depth is
    // project-plans/firmly-braiding-finch.md P5).
    if (kT > t_max) {
        std::cerr << "  prefill K/V harvest needs a KV depth >= the prompt length ("
                  << kT << " > " << t_max << ")\n";
        return false;
    }
    const BlockDims dims = block_dims();
    const BlockBufs bufs = block_bufs();
    const ChainElfs elfs = chain_elfs(gpt2_chain::matmul_elfs(opt));
    for (uint32_t L = 0; L < kNLayer; ++L) {
        run_block(model, config, opt, dims, bufs, elfs, layers[L], agg, [&]() {
            for (uint32_t t = 0; t < kT; ++t) {
                gpt2_decode_batch::append_kv_row(mem, kMap.qkv + t * kQkvN, kv_base, L, t, kNHead,
                                                 kHD, kC, t_max);
            }
        });
        if (g_failed) {
            std::cerr << "  prefill layer " << L << " failed\n";
            return false;
        }
    }
    return true;
}

// ---- ln_f + lm_head --------------------------------------------------------
// NARROW-M lm_head (the flagship prefill bench's override): only ONE token's
// logits row is consumed, so at nw >= 4 the MM_MT16 build runs as a 4-warp
// launch over the 16 ln_f rows ENDING at that token (M pads to 16, not 64).
// Sets `logits_row_base` to the DRAM base of that consumed int32 logits row.
//
// `last_row` is the ln_f row whose logits are wanted. It is kT - 1 for a
// full-length (64-token) prompt — the flagship configuration — and L - 1 for a
// SHORTER prompt padded out to kT (tests/gpt2_decode_cc/gpt2_generate_cc_bench.
// cpp): causal attention plus per-row LN/requant make row L-1 independent of
// rows >= L, so the padded prefill's row L-1 IS the length-L prefill's last row.
// Below row 16 the window cannot END at `last_row` (there are no rows before
// row 0), so it starts at row 0 instead and the wanted row is read from inside
// it — the narrow launch still applies, only the read index moves.
inline bool run_head(FunctionalModel& model, SimConfig& config, const Options& opt,
                     Agg& agg, uint32_t& logits_row_base, uint32_t last_row = kT - 1u) {
    const uint32_t AB = GPT2_ARTIFACT_BASE;
    do_launch(model, config, LAYERNORM_FULL_ELF,
              {kMap.resid_cur, kMap.lnf, AB + GPT2_lnf_Mln_OFF, AB + GPT2_lnf_bq_OFF,
               gpt2_rows::ln_arg4(GPT2_lnf_s, kT), GPT2_lnf_eps_ssq},
              opt.max_cycles, Cls::LN, agg, "prefill ln_f");
    if (g_failed) return false;
    const MatmulElfs mm = gpt2_chain::matmul_elfs(opt);
    const bool narrow_lm = opt.num_warps >= 4u;
    const uint32_t lm_m = narrow_lm ? 16u : kT;
    const uint32_t win_start = (last_row + 1u >= lm_m) ? (last_row + 1u - lm_m) : 0u;
    const uint32_t lm_a = kMap.lnf + win_start * kC;
    const uint32_t out_row = last_row - win_start;
    const uint32_t chain_warps = config.num_warps;
    if (narrow_lm) config.num_warps = 4u;
    do_launch(model, config, narrow_lm ? mm.mt16 : mm.shared,
              {lm_a, kMap.lm_wt, kMap.lm_c, lm_m, kVocabPad, kC},
              opt.max_cycles, Cls::Matmul, agg, "prefill lm_head");
    config.num_warps = chain_warps;
    logits_row_base = kMap.lm_c + out_row * kVocabPad * 4u;
    return !g_failed;
}

// Argmax over the TRUE vocab (pad columns excluded) of one int32 logits row.
inline uint32_t argmax_true_vocab(FlatMemory& mem, uint32_t row_base) {
    int32_t best = INT32_MIN;
    uint32_t best_id = 0;
    for (uint32_t v = 0; v < kVocabTrue; ++v) {
        const int32_t got = static_cast<int32_t>(mem.read32(row_base + v * 4u));
        if (got > best) { best = got; best_id = v; }
    }
    return best_id;
}

}  // namespace gpt2_decode_prefill

#endif  // GPT2_DECODE_PREFILL_H
