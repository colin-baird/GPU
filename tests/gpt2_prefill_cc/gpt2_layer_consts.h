// ============================================================================
// gpt2_layer_consts.h — runtime-indexable per-layer GPT-2 constants for the
// Phase-4 full-prefill bench (project-plans/precious-tumbling-melody.md).
//
// The generated gpt2_manifest.h exposes every layer's constants as LITERAL
// preprocessor macros named GPT2_h0_*, GPT2_h1_*, ... GPT2_h11_* (there is no
// runtime array). To drive a host loop over the 12 layers with the SAME
// per-layer launch routine, this header token-pastes those macros into a
// constexpr LayerConsts kLayer[GPT2_N_LAYER] table via an X-macro over L=0..11.
//
// Host-only (C++). Requires gpt2_manifest.h to have been included first.
// Offsets are BYTE offsets into the artifact blob (add GPT2_ARTIFACT_BASE for a
// DRAM address); the M/score/resid multipliers are int32 (all < 2^31 by the
// make_ms construction). Fields mirror exactly the layer-0 macros the Phase-3
// gpt2_block bench wired up by hand.
// ============================================================================
#ifndef GPT2_LAYER_CONSTS_H
#define GPT2_LAYER_CONSTS_H

#include "gpt2_manifest.h"

#include <cstdint>

namespace gpt2_prefill {

struct LayerConsts {
    // ln1 (pre-attention LayerNorm)
    uint32_t ln1_mln_off, ln1_bq_off, ln1_s, ln1_eps_ssq;
    // qkv projection (+ requant)
    uint32_t qkv_wq_off, qkv_bias_off, qkv_m_off, qkv_s;
    // attention
    int32_t  score_m;
    uint32_t score_s, ctx_s, ctx_m_off;
    // output projection (+ requant)
    uint32_t proj_wq_off, proj_bias_off, proj_m_off, proj_s;
    // residual add 1
    int32_t  resid1_m16h, resid1_m16a;
    uint32_t resid1_s16;
    // ln2 (pre-MLP LayerNorm)
    uint32_t ln2_mln_off, ln2_bq_off, ln2_s, ln2_eps_ssq;
    // fc1 (+ GELU requant)
    uint32_t fc1_wq_off, fc1_bias_off, fc1_m_off, fc1_s;
    uint32_t gelu_m_off, gelu_s;
    // fc2 (+ requant)
    uint32_t fc2_wq_off, fc2_bias_off, fc2_m_off, fc2_s;
    // residual add 2
    int32_t  resid2_m16h, resid2_m16a;
    uint32_t resid2_s16;
};

// Token-paste GPT2_h<L>_<suffix> (two levels so L expands before ##).
#define GPT2_GLUE3(a, b, c) a##b##c
#define GPT2_XGLUE3(a, b, c) GPT2_GLUE3(a, b, c)
#define GPT2_HL(L, suffix) GPT2_XGLUE3(GPT2_h, L, suffix)

#define GPT2_LAYER_ROW(L) {                                                    \
    GPT2_HL(L, _ln1_Mln_OFF), GPT2_HL(L, _ln1_bq_OFF),                         \
    (uint32_t)GPT2_HL(L, _ln1_s), (uint32_t)GPT2_HL(L, _ln1_eps_ssq),          \
    GPT2_HL(L, _qkv_Wq_OFF), GPT2_HL(L, _qkv_bias_OFF),                        \
    GPT2_HL(L, _qkv_M_OFF), (uint32_t)GPT2_HL(L, _qkv_s),                      \
    (int32_t)GPT2_HL(L, _score_M), (uint32_t)GPT2_HL(L, _score_s),             \
    (uint32_t)GPT2_HL(L, _ctx_s), GPT2_HL(L, _ctx_M_OFF),                      \
    GPT2_HL(L, _proj_Wq_OFF), GPT2_HL(L, _proj_bias_OFF),                      \
    GPT2_HL(L, _proj_M_OFF), (uint32_t)GPT2_HL(L, _proj_s),                    \
    (int32_t)GPT2_HL(L, _resid1_M16h), (int32_t)GPT2_HL(L, _resid1_M16a),      \
    (uint32_t)GPT2_HL(L, _resid1_s16),                                         \
    GPT2_HL(L, _ln2_Mln_OFF), GPT2_HL(L, _ln2_bq_OFF),                         \
    (uint32_t)GPT2_HL(L, _ln2_s), (uint32_t)GPT2_HL(L, _ln2_eps_ssq),          \
    GPT2_HL(L, _fc1_Wq_OFF), GPT2_HL(L, _fc1_bias_OFF),                        \
    GPT2_HL(L, _fc1_M_OFF), (uint32_t)GPT2_HL(L, _fc1_s),                      \
    GPT2_HL(L, _gelu_M_OFF), (uint32_t)GPT2_HL(L, _gelu_s),                    \
    GPT2_HL(L, _fc2_Wq_OFF), GPT2_HL(L, _fc2_bias_OFF),                        \
    GPT2_HL(L, _fc2_M_OFF), (uint32_t)GPT2_HL(L, _fc2_s),                      \
    (int32_t)GPT2_HL(L, _resid2_M16h), (int32_t)GPT2_HL(L, _resid2_M16a),      \
    (uint32_t)GPT2_HL(L, _resid2_s16),                                         \
}

// The full 12-layer constant table, runtime-indexable by layer.
static constexpr LayerConsts kLayer[GPT2_N_LAYER] = {
    GPT2_LAYER_ROW(0),  GPT2_LAYER_ROW(1),  GPT2_LAYER_ROW(2),  GPT2_LAYER_ROW(3),
    GPT2_LAYER_ROW(4),  GPT2_LAYER_ROW(5),  GPT2_LAYER_ROW(6),  GPT2_LAYER_ROW(7),
    GPT2_LAYER_ROW(8),  GPT2_LAYER_ROW(9),  GPT2_LAYER_ROW(10), GPT2_LAYER_ROW(11),
};

#undef GPT2_LAYER_ROW
#undef GPT2_HL
#undef GPT2_XGLUE3
#undef GPT2_GLUE3

}  // namespace gpt2_prefill

#endif  // GPT2_LAYER_CONSTS_H
