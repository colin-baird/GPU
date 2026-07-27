// ============================================================================
// gpt2_decode_step.h — the reusable ONE-decode-step launch routine for the
// GPT-2 autoregressive-decode bench (project-plans/quietly-caching-heron.md
// § Phase 3). run_decode_step() chains one autoregressive decode step (grow
// T_cur-1 -> T_cur for a single fed token) as fine-grained host launches at
// M=1 shapes, mirroring the prefill run_block() but:
//
//   * elementwise stages use the single-token (t1) kernel variants
//     (layernorm_full_t1 / resid_add16_t1 / requant_epilog_{plain,gelu}_t1),
//   * the four projections + lm_head run the MM_MT16 narrow-M matmul_shared
//     build as 4-WARP launches with M padded to 16 (the 2026-07 bottleneck
//     audit: decode matmuls are array-bound on padded rows post-copy-engine,
//     so M 64 -> 16 is ~3.7x per shape — the same override the prefill bench
//     ships for its lm_head). The live activation is row 0 of a 64-row
//     A-staging buffer (rows 1..63 zeroed once at init, see the bench; MT16
//     reads rows 0..15), and only C row 0 is consumed by the following t1
//     requant / argmax. When the MT16 ELF is absent or num_warps < 4 (the
//     w2 adversarial CI variant), the classic M=64 path is preserved,
//   * attention is the variable-T single-row `attention_decode` kernel reading
//     the pinned KV cache (K/V of positions 0..T_cur-1) — the caller must have
//     appended positions < t_prev already (prefill harvest) and this routine
//     appends the fed token's K/V at t_prev right after the qkv requant.
//
// PHASE-4 LOOPABILITY. run_decode_step is a pure function of (fed_token, t_prev,
// t_cur) over a fixed buffer/weight/cache set. Its side effects are exactly:
//   (1) overwrites the decode scratch/staging buffers (all row-0 live),
//   (2) appends the fed token's K/V at cache position t_prev for all layers,
//   (3) writes the next-token int32 logits into bufs.lmC row 0,
//   (4) accumulates cycle-class counts into `agg`,
// and it RETURNS the argmax token id over the true vocab (the next fed token).
// A caller loops it N times by feeding the returned id back as fed_token with
// t_prev/t_cur incremented; the A-staging rows 1..63 stay zero across steps
// because the t1 kernels only touch row 0.
//
// The optional `gate` callback fires after every stage with a golden key (e.g.
// "blk3.qkv", "h0.resid", "ln_f", "logits_i32"), the device base of the live
// row, its element count, and element size in bytes — the Phase-3 bench uses it
// to compare against the decode/goldens tree; Phase-4 can pass a no-op / sampler.
//
// Header-only, C++17. Names live in namespace gpt2_decode_step. Requires the
// prefill chain (gpt2_prefill_chain.h) for do_launch/LayerRT/Agg/Cls.
// ============================================================================
#ifndef GPT2_DECODE_STEP_H
#define GPT2_DECODE_STEP_H

#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"

#include "attention_decode_params.h"
#include "gpt2_decode_layout.h"
#include "gpt2_prefill_chain.h"
#include "requant_epilog_params.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gpt2_decode_step {

using namespace gpu_sim;
using gpt2_chain::Agg;
using gpt2_chain::Cls;
using gpt2_chain::do_launch;
using gpt2_chain::g_failed;
using gpt2_chain::LayerRT;
using gpt2_chain::Options;

// ---- ELF bundle for the decode step (t1 elementwise + matmul + attn_decode) --
struct DecodeElfs {
    std::string ln_t1;        // layernorm_full_t1 (single-token LayerNorm)
    std::string matmul;       // matmul_shared (classic, M padded to 64; fallback)
    std::string rq_plain_t1;  // requant_epilog_plain_t1
    std::string rq_gelu_t1;   // requant_epilog_gelu_t1
    std::string resid_t1;     // resid_add16_t1 (also drives the embedding add)
    std::string attn_decode;  // attention_decode (all heads, this layer, T_cur)
    std::string matmul_mt16;  // MM_MT16 narrow-M build (4-warp launches, M
                              // padded to 16). Empty -> classic `matmul` path.
};

// ---- buffers (reused prefill scratch). All matmul-A buffers are [64][K] with
// row 0 the live activation and rows 1..63 zeroed once at init; the 1-row
// buffers hold a single [width] row at row 0. -----------------------------------
struct DecodeBufs {
    uint32_t emb_wte, emb_wpe;   // embedding operands: int16 [C] / int8 [C] (row 0)
    uint32_t resid_cur, resid1;  // int16 residual carries (row 0)
    uint32_t post_ln;            // int8 [64][C] LN staging (qkv/fc1/lm_head A)
    uint32_t qkvC;               // int32 [64][QKV_N] qkv matmul C
    uint32_t qkv;                // int8 [QKV_N] qkv row (row 0; Q|K|V)
    uint32_t ctx;                // int8 [64][C] ctx staging (proj A; attn output)
    uint32_t projC;              // int32 [64][C] proj matmul C
    uint32_t attn_out;           // int8 [C] proj requant row (row 0)
    uint32_t fc1C;               // int32 [64][FF] fc1 matmul C
    uint32_t gelu;               // int8 [64][FF] gelu staging (fc2 A)
    uint32_t fc2C;               // int32 [64][C] fc2 matmul C
    uint32_t mlp_out;            // int8 [C] fc2 requant row (row 0)
    uint32_t lnf;                // int8 [64][C] ln_f staging (lm_head A)
    uint32_t lmC;                // int32 [64][VOCAB_PAD] lm_head C (logits at row 0)
    uint32_t attn_params, rq_params;
};

// ---- model-level constants (manifest-resolved by the caller) -----------------
struct DecodeModel {
    uint32_t AB;                 // artifact base (DRAM)
    uint32_t wte_q_off, wpe_q_off;   // int8 embedding tables (byte offsets)
    int32_t  emb_m16_1, emb_m16_2;   // resid_add16 embedding multipliers
    uint32_t emb_s16;
    uint32_t lm_wt;              // transposed lm_head weight base [C][VOCAB_PAD]
    uint32_t lnf_mln, lnf_bq, lnf_s, lnf_eps;   // ln_f constants (DRAM bases/scalars)
    uint32_t C, QKV_N, FF, vocab_pad, vocab_true, n_head, hd, t_max;
    uint32_t kv_base;           // pinned KV cache base
};

// Matmul A-padding. The A/C staging buffers stay 64 rows (== GPT-2 prefill T;
// classic matmul_shared tiles M over that fixed grid). The MT16 launch path
// pads M to 16 instead — same buffers, rows 0..15 read, row 0 live — cutting
// the padded-row array time ~3.7x per shape (all decode N are % 128, the MT16
// 1x4-grid N_t; all K are % 64).
constexpr uint32_t kMPad = 64u;
constexpr uint32_t kMPadMt16 = 16u;

// gate(key, device_base_of_row0, element_count, element_bytes)
//   element_bytes: 1 = int8, 2 = int16, 4 = int32.
using StageGate =
    std::function<void(const std::string& key, uint32_t base, uint32_t count, int elem_bytes)>;

// Append the fed token's K and V (from the just-computed int8 qkv row) into the
// pinned KV cache at position `t` for one layer. qkv row is [Q(C)|K(C)|V(C)];
// head h's K at cols C+64h, V at cols 2C+64h.
inline void append_kv_row(FlatMemory& mem, uint32_t qkv_row, uint32_t kv_base,
                          uint32_t layer, uint32_t t, uint32_t n_head,
                          uint32_t head_dim, uint32_t C, uint32_t t_max) {
    const uint32_t kbase = gpt2_kv_k_base(kv_base, layer, n_head, head_dim, t_max);
    const uint32_t vbase = gpt2_kv_v_base(kv_base, layer, n_head, head_dim, t_max);
    for (uint32_t h = 0; h < n_head; ++h) {
        const uint32_t off = gpt2_kv_row_offset(h, t, head_dim, t_max);
        const uint32_t ksrc = qkv_row + 1u * C + h * head_dim;
        const uint32_t vsrc = qkv_row + 2u * C + h * head_dim;
        for (uint32_t di = 0; di < head_dim; ++di) {
            mem.write8(kbase + off + di, mem.read8(ksrc + di));
            mem.write8(vbase + off + di, mem.read8(vsrc + di));
        }
    }
}

// Run ONE decode step. Returns the argmax token id over the true vocab. See the
// header comment for the full side-effect contract. On a launch failure it sets
// gpt2_chain::g_failed (the caller must check it) and returns 0.
inline uint32_t run_decode_step(FunctionalModel& model, SimConfig& config,
                                const Options& opt, const DecodeModel& M,
                                const std::vector<LayerRT>& layers,
                                const DecodeBufs& b, const DecodeElfs& e,
                                uint32_t t_prev, uint32_t t_cur, uint32_t fed_token,
                                const StageGate& gate, Agg& agg) {
    auto& mem = model.memory();
    const uint32_t C = M.C, QKV_N = M.QKV_N, FF = M.FF;

    auto write_rq = [&](uint32_t bias, uint32_t m, uint32_t gm) {
        mem.write32(b.rq_params + RQ_PARAM_BIAS, bias);
        mem.write32(b.rq_params + RQ_PARAM_M, m);
        mem.write32(b.rq_params + RQ_PARAM_GELU_M, gm);
    };

    // Projection/lm_head launcher: the MT16 narrow-M build as a 4-warp launch
    // (M pads to 16) when available and the warp grid supports it; classic
    // M=64 otherwise (mirrors the prefill bench's lm_head override).
    const bool mt16 = !e.matmul_mt16.empty() && opt.num_warps >= 4u;
    const std::string& mm_elf = mt16 ? e.matmul_mt16 : e.matmul;
    const uint32_t m_pad = mt16 ? kMPadMt16 : kMPad;
    auto do_matmul = [&](uint32_t a, uint32_t w, uint32_t c_buf, uint32_t n, uint32_t k,
                         const char* stage) {
        const uint32_t chain_warps = config.num_warps;
        if (mt16) config.num_warps = 4u;
        do_launch(model, config, mm_elf, {a, w, c_buf, m_pad, n, k},
                  opt.max_cycles, Cls::Matmul, agg, stage);
        config.num_warps = chain_warps;
    };

    // ---- embedding: host-gather wte_q[fed] (i16) + wpe_q[t_prev] (i8), then
    // resid_add16_t1 == h.resid (the fed token's embedding row). --------------
    {
        const uint32_t wte_row = M.AB + M.wte_q_off + fed_token * C;
        const uint32_t wpe_row = M.AB + M.wpe_q_off + t_prev * C;
        for (uint32_t ci = 0; ci < C; ++ci) {
            const int8_t w = static_cast<int8_t>(mem.read8(wte_row + ci));
            mem.write16(b.emb_wte + ci * 2u, static_cast<uint16_t>(static_cast<int16_t>(w)));
            mem.write8(b.emb_wpe + ci, mem.read8(wpe_row + ci));
        }
        do_launch(model, config, e.resid_t1,
                  {b.emb_wte, b.emb_wpe, b.resid_cur, static_cast<uint32_t>(M.emb_m16_1),
                   static_cast<uint32_t>(M.emb_m16_2), M.emb_s16},
                  opt.max_cycles, Cls::Resid, agg, "emb");
        if (gate) gate("h0.resid", b.resid_cur, C, 2);
    }

    // ---- 12 transformer blocks --------------------------------------------
    for (uint32_t L = 0; L < layers.size(); ++L) {
        const LayerRT& lr = layers[L];
        const std::string p = "blk" + std::to_string(L) + ".";

        // ln1: resid_cur(i16) -> post_ln row 0 (i8)
        do_launch(model, config, e.ln_t1,
                  {b.resid_cur, b.post_ln, lr.ln1_mln, lr.ln1_bq, lr.ln1_s, lr.ln1_eps},
                  opt.max_cycles, Cls::LN, agg, "ln1");
        if (gate) gate(p + "post_ln1", b.post_ln, C, 1);

        // qkv matmul: post_ln . qkvW -> qkvC(i32); requant_t1 -> qkv row 0
        do_matmul(b.post_ln, lr.qkv_wt, b.qkvC, QKV_N, C, "qkv matmul");
        write_rq(lr.qkv_bias, lr.qkv_m, 0);
        do_launch(model, config, e.rq_plain_t1, {b.qkvC, b.qkv, b.rq_params, QKV_N, lr.qkv_s, 0},
                  opt.max_cycles, Cls::Epilog, agg, "qkv requant");
        if (gate) gate(p + "qkv", b.qkv, QKV_N, 1);

        // append the fed token's K/V (this layer) at cache position t_prev
        append_kv_row(mem, b.qkv, M.kv_base, L, t_prev, M.n_head, M.hd, C, M.t_max);

        // attention_decode (all heads, this layer): qkv row -> ctx row 0 (i8)
        mem.write32(b.attn_params + AD_PARAM_SCORE_M, static_cast<uint32_t>(lr.score_m));
        mem.write32(b.attn_params + AD_PARAM_SCORE_S, lr.score_s);
        mem.write32(b.attn_params + AD_PARAM_CX_S, lr.ctx_s);
        mem.write32(b.attn_params + AD_PARAM_CX_M_BASE, lr.ctx_m);
        const uint32_t kbase = gpt2_kv_k_base(M.kv_base, L, M.n_head, M.hd, M.t_max);
        const uint32_t vbase = gpt2_kv_v_base(M.kv_base, L, M.n_head, M.hd, M.t_max);
        do_launch(model, config, e.attn_decode,
                  {b.qkv, kbase, vbase, b.ctx, b.attn_params, t_cur},
                  opt.max_cycles, Cls::Attention, agg, "attention_decode");
        if (gate) gate(p + "ctx", b.ctx, C, 1);

        // proj matmul: ctx . projW -> projC(i32); requant_t1 -> attn_out row 0
        do_matmul(b.ctx, lr.proj_wt, b.projC, C, C, "proj matmul");
        write_rq(lr.proj_bias, lr.proj_m, 0);
        do_launch(model, config, e.rq_plain_t1, {b.projC, b.attn_out, b.rq_params, C, lr.proj_s, 0},
                  opt.max_cycles, Cls::Epilog, agg, "proj requant");
        if (gate) gate(p + "attn_out", b.attn_out, C, 1);

        // resid add 1: resid_cur + attn_out -> resid1(i16)
        do_launch(model, config, e.resid_t1,
                  {b.resid_cur, b.attn_out, b.resid1, static_cast<uint32_t>(lr.resid1_m16h),
                   static_cast<uint32_t>(lr.resid1_m16a), lr.resid1_s16},
                  opt.max_cycles, Cls::Resid, agg, "resid1");
        if (gate) gate(p + "resid1", b.resid1, C, 2);

        // ln2: resid1(i16) -> post_ln row 0 (i8)
        do_launch(model, config, e.ln_t1,
                  {b.resid1, b.post_ln, lr.ln2_mln, lr.ln2_bq, lr.ln2_s, lr.ln2_eps},
                  opt.max_cycles, Cls::LN, agg, "ln2");
        if (gate) gate(p + "post_ln2", b.post_ln, C, 1);

        // fc1 matmul: post_ln . fc1W -> fc1C(i32); gelu requant_t1 -> gelu row 0
        do_matmul(b.post_ln, lr.fc1_wt, b.fc1C, FF, C, "fc1 matmul");
        write_rq(lr.fc1_bias, lr.fc1_m, lr.gelu_m);
        {
            const uint32_t shifts = lr.fc1_s | (lr.gelu_s << 16);
            do_launch(model, config, e.rq_gelu_t1, {b.fc1C, b.gelu, b.rq_params, FF, shifts, 0},
                      opt.max_cycles, Cls::Epilog, agg, "fc1 gelu");
        }
        if (gate) gate(p + "gelu", b.gelu, FF, 1);

        // fc2 matmul: gelu . fc2W -> fc2C(i32); requant_t1 -> mlp_out row 0
        do_matmul(b.gelu, lr.fc2_wt, b.fc2C, C, FF, "fc2 matmul");
        write_rq(lr.fc2_bias, lr.fc2_m, 0);
        do_launch(model, config, e.rq_plain_t1, {b.fc2C, b.mlp_out, b.rq_params, C, lr.fc2_s, 0},
                  opt.max_cycles, Cls::Epilog, agg, "fc2 requant");
        if (gate) gate(p + "mlp_out", b.mlp_out, C, 1);

        // resid add 2: resid1 + mlp_out -> resid_cur(i16) [next layer input]
        do_launch(model, config, e.resid_t1,
                  {b.resid1, b.mlp_out, b.resid_cur, static_cast<uint32_t>(lr.resid2_m16h),
                   static_cast<uint32_t>(lr.resid2_m16a), lr.resid2_s16},
                  opt.max_cycles, Cls::Resid, agg, "resid2");
        if (gate) gate(p + "resid2", b.resid_cur, C, 2);
    }

    // ---- ln_f + lm_head ----------------------------------------------------
    do_launch(model, config, e.ln_t1,
              {b.resid_cur, b.lnf, M.lnf_mln, M.lnf_bq, M.lnf_s, M.lnf_eps},
              opt.max_cycles, Cls::LN, agg, "ln_f");
    if (gate) gate("ln_f", b.lnf, C, 1);

    // lm_head matmul (N=vocab_pad, K=C, NO requant): raw int32 logits at row 0
    do_matmul(b.lnf, M.lm_wt, b.lmC, M.vocab_pad, C, "lm_head");
    if (gate) gate("logits_i32", b.lmC, M.vocab_true, 4);

    // argmax over the TRUE vocab (row 0; pad columns excluded).
    int32_t best = INT32_MIN;
    uint32_t best_id = 0;
    for (uint32_t v = 0; v < M.vocab_true; ++v) {
        const int32_t got = static_cast<int32_t>(mem.read32(b.lmC + v * 4u));
        if (got > best) { best = got; best_id = v; }
    }
    return best_id;
}

}  // namespace gpt2_decode_step

#endif  // GPT2_DECODE_STEP_H
