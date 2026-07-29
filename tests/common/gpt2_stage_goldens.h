// ============================================================================
// gpt2_stage_goldens.h — ONE copy of the bit-exact C++ stage-golden math for
// the GPT-2 kernel_cc benches (Phase 2/3/4 of
// project-plans/precious-tumbling-melody.md).
//
// Each function mirrors a Phase-0 fixed-point routine in tools/gpt2_model.py
// AND the corresponding kernel_cc kernel EXACTLY (element-for-element, integer
// domain). They were originally duplicated in the four per-stage unit benches
// (layernorm_full_cc, attention_head_cc, requant_epilog_cc, resid_add16_cc);
// this header collapses them to a single definition those benches now consume,
// and the Phase-4 synthetic-small end-to-end prefill composes them into a whole
// C++ golden. SFU-dependent stages (LN's RSQRT, attention's EXP2NEG/RECIP_NORM,
// GELU) call sfu_evaluate() on the loaded SFU image so the golden is
// bit-identical to the hardware PWL datapath by construction.
//
// Header-only, C++17. All names live in namespace gpt2_golden.
// ============================================================================
#ifndef GPT2_STAGE_GOLDENS_H
#define GPT2_STAGE_GOLDENS_H

#include "gpu_sim/functional/sfu_eval.h"

#include <cstdint>
#include <vector>

namespace gpt2_golden {

// ---- shared integer primitives (bit-identical to the kernels) --------------

// Round-to-nearest arithmetic right shift by a COMPILE-TIME-or-runtime k >= 1:
// (v + (1<<(k-1))) >> k. Exact on negatives (arithmetic shift).
inline int32_t sra_round32(int32_t v, uint32_t k) {
    return (v + static_cast<int32_t>(1u << (k - 1u))) >> k;
}
inline int32_t sra_round64(int64_t v, uint32_t k) {
    return static_cast<int32_t>((v + (static_cast<int64_t>(1) << (k - 1u))) >> k);
}
// rshift_round with a RUNTIME shift (mirrors numpy rshift_round incl. k==0 -> v).
inline int32_t rshift_round_rt(int64_t v, uint32_t k) {
    if (k == 0u) {
        return static_cast<int32_t>(v);
    }
    return static_cast<int32_t>((v + (static_cast<int64_t>(1) << (k - 1u))) >> k);
}
inline int32_t smax(int32_t a, int32_t b) { return a > b ? a : b; }
inline int32_t smin(int32_t a, int32_t b) { return a < b ? a : b; }

// sat8: symmetric int8 saturation to [-127, 127] (chk_i8 np.clip(-127, 127)).
inline int8_t sat8(int32_t v) {
    if (v > 127) v = 127;
    if (v < -127) v = -127;
    return static_cast<int8_t>(v);
}
// sat16: symmetric int16 saturation to [-32767, 32767] (chk_i16 np.clip).
inline int16_t sat16(int32_t v) {
    if (v > 32767) v = 32767;
    if (v < -32767) v = -32767;
    return static_cast<int16_t>(v);
}

// ---- recipe-locked constants (mirror the *_params.h macros) ----------------
constexpr int32_t kGeluBound = 32768;   // _GELU_BOUND = 1<<15: |Q4.11| >= 16.0
constexpr int32_t kGeluClipLo = -32768; // GELU SFU input clip low
constexpr int32_t kGeluClipHi = 32767;  // GELU SFU input clip high
constexpr int32_t kAttnPRshift = 9;     // e (Q0.16) -> int8 P: sra_round(e, 9)
constexpr int32_t kAttnU16Max = 65535;  // EXP2NEG U5.11 input clip
constexpr int32_t kAttnPMax = 127;      // max-scaled P clip

// ============================================================================
// LayerNorm (mean-subtracted, per-channel gamma/beta fold), one token row.
// Bit-identical to tools/gpt2_model.py `_ln_apply` (dyn=False) and
// kernel_cc/examples/layernorm_full_kernel.c. d_model / ln_p / ln_q are passed
// so both the GPT-2 config (768, 16, 28) and a smaller synthetic config reuse
// this single copy.
// ============================================================================
inline void ln_reference_row(const int16_t* x, uint32_t d_model, uint32_t ln_p,
                             uint32_t ln_q, const int32_t* mln, const int32_t* bq,
                             uint32_t shift_s, uint32_t eps_ssq,
                             const gpu_sim::LookupTable& sfu, uint8_t fid_rsqrt,
                             int8_t* out) {
    int32_t s_sum = 0;
    for (uint32_t ch = 0; ch < d_model; ++ch) {
        s_sum += static_cast<int32_t>(x[ch]);
    }
    int32_t ssq = 0;
    for (uint32_t ch = 0; ch < d_model; ++ch) {
        const int32_t c = static_cast<int32_t>(d_model) * static_cast<int32_t>(x[ch]) - s_sum;
        const int32_t cp = sra_round32(c, ln_p);
        ssq += cp * cp;
    }
    int32_t ssq_eps = ssq + static_cast<int32_t>(eps_ssq);
    if (ssq_eps < 1) {
        ssq_eps = 1;
    }
    const uint32_t r = gpu_sim::sfu_evaluate(sfu, fid_rsqrt, static_cast<uint32_t>(ssq_eps));
    for (uint32_t ch = 0; ch < d_model; ++ch) {
        const int32_t c = static_cast<int32_t>(d_model) * static_cast<int32_t>(x[ch]) - s_sum;
        const int64_t cr = static_cast<int64_t>(c) * r;   // signed x unsigned (MULHSU)
        const int32_t t = sra_round64(cr, ln_q);
        const int64_t tm = static_cast<int64_t>(t) * mln[ch];
        const int32_t y = sra_round64(tm, shift_s) + bq[ch];
        out[ch] = sat8(y);
    }
}

// ============================================================================
// int8 x int8 -> int32 matmul, all row-major, NO bias (matmul_shared's raw C).
// A [M][K], B [K][N] -> C [M][N]. Used for qkv/proj/fc1/fc2 (bias folded in the
// requant epilog) and for lm_head (sep_lm: raw int32 logits, no requant).
// ============================================================================
inline void matmul_i32(const int8_t* A, const int8_t* B, uint32_t M, uint32_t N,
                       uint32_t K, int32_t* C) {
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            int32_t acc = 0;
            for (uint32_t kk = 0; kk < K; ++kk) {
                acc += static_cast<int32_t>(A[i * K + kk]) *
                       static_cast<int32_t>(B[kk * N + j]);
            }
            C[i * N + j] = acc;
        }
    }
}

// ============================================================================
// Requant epilog (int32 accumulator -> int8), one element. Bias is added in the
// accumulator domain, then per-column M with a shared rounding shift, sat8.
// Bit-identical to `matmul_static` + chk_i8 and requant_epilog_kernel.c PLAIN.
// ============================================================================
inline int8_t requant_plain_elem(int32_t c, int32_t bias, int32_t m, uint32_t s) {
    const int32_t a = c + bias;
    return sat8(sra_round64(static_cast<int64_t>(a) * m, s));
}

// fc1 GELU chain, one element: pre-GELU Q4.11 requant, |x|>=16 linear passthrough
// vs gpu_gelu (fid_gelu), post-GELU per-column requant. Bit-identical to the fc1
// GELU chain in `fixed_forward` and requant_epilog_kernel.c GELU.
inline int8_t requant_gelu_elem(int32_t c, int32_t bias, int32_t m, uint32_t s1,
                                int32_t gm, uint32_t s2,
                                const gpu_sim::LookupTable& sfu, uint8_t fid_gelu) {
    const int32_t a = c + bias;
    const int32_t x411 = sra_round64(static_cast<int64_t>(a) * m, s1);
    int32_t xclip = x411;
    if (xclip < kGeluClipLo) xclip = kGeluClipLo;
    if (xclip > kGeluClipHi) xclip = kGeluClipHi;
    const int32_t gel =
        static_cast<int32_t>(gpu_sim::sfu_evaluate(sfu, fid_gelu, static_cast<uint32_t>(xclip)));
    int32_t gout;
    if (x411 >= kGeluBound) {
        gout = x411;
    } else if (x411 <= -kGeluBound) {
        gout = 0;
    } else {
        gout = gel;
    }
    return sat8(sra_round64(static_cast<int64_t>(gout) * gm, s2));
}

// ============================================================================
// int16 static residual carry add, one element. Two rescales shifted SEPARATELY,
// summed in int32, sat16. Bit-identical to the `static16` branch of `resid_add`
// and resid_add16_kernel.c. ALSO the embedding gather+requant: pass the gathered
// wte int8 (sign-extended to int16) as `h`/M16h=emb.M16_1 and the wpe int8 as
// `delta`/M16a=emb.M16_2 with s16=emb.s16.
// ============================================================================
inline int16_t resid_add16_elem(int32_t h, int32_t delta, int32_t m16h,
                                int32_t m16a, uint32_t s16) {
    const int32_t acc = sra_round64(static_cast<int64_t>(h) * m16h, s16) +
                        sra_round64(static_cast<int64_t>(delta) * m16a, s16);
    return sat16(acc);
}

// ============================================================================
// Attention context epilog, ONE row: RECIP_NORM(den) -> (mant, eexp), then per
// column raw = rshift_round(c*mant, eexp) and cq = sat8(sra_round(raw*cx_m,
// cx_s)). Bit-identical to attention_head_kernel.c phase 7b AND to the
// standalone attn_ctx_epilog kernel (which is that phase reading C from DRAM).
// `c_row` is the row's int32 P.V accumulator, `out_row` its int8 context.
// ============================================================================
inline void attn_ctx_epilog_row_reference(const int32_t* c_row, int32_t den,
                                          uint32_t hd,
                                          const gpu_sim::LookupTable& sfu,
                                          uint8_t fid_recip_norm,
                                          const int32_t* cx_m, uint32_t cx_s,
                                          int8_t* out_row) {
    const uint32_t packed =
        gpu_sim::sfu_evaluate(sfu, fid_recip_norm, static_cast<uint32_t>(den));
    const uint32_t mant = packed & 0xFFFFu;
    const uint32_t eexp = packed >> 16;
    for (uint32_t col = 0; col < hd; ++col) {
        const int32_t raw = rshift_round_rt(
            static_cast<int64_t>(c_row[col]) * static_cast<int64_t>(mant), eexp);
        out_row[col] = sat8(sra_round64(
            static_cast<int64_t>(raw) * static_cast<int64_t>(cx_m[col]), cx_s));
    }
}

// Optional capture of the single-head attention intermediates, for the
// decomposed-vs-fused per-stage A/B gate (project-plans/firmly-braiding-finch.md
// Phase 3). Sizes: score/p are [t_len][t_len], den is [t_len], c2 (the raw P.V
// int32 accumulator) is [t_len][hd].
struct AttentionHeadTrace {
    std::vector<int32_t> score;
    std::vector<int8_t> p;
    std::vector<int32_t> den;
    std::vector<int32_t> c2;
};

// ============================================================================
// Single-head causal attention. Bit-identical to the ONE-head slice of
// tools/gpt2_model.py `_attention_fixed` AND attention_head_kernel.c: scores =
// Q.K^T, causal max-scaled int8 softmax P (EXP2NEG), den = sum of stored P, P.V,
// RECIP_NORM normalization, per-column ctx requant to int8.
// ============================================================================
inline void attention_head_reference(const int8_t* q, const int8_t* k,
                                     const int8_t* v, uint32_t t_len, uint32_t hd,
                                     const gpu_sim::LookupTable& sfu,
                                     uint8_t fid_exp2neg, uint8_t fid_recip_norm,
                                     int32_t score_m, uint32_t score_s,
                                     const int32_t* cx_m, uint32_t cx_s,
                                     int8_t* ctx_out,
                                     AttentionHeadTrace* trace = nullptr) {
    std::vector<int32_t> score(static_cast<size_t>(t_len) * t_len);
    for (uint32_t i = 0; i < t_len; ++i) {
        for (uint32_t j = 0; j < t_len; ++j) {
            int32_t acc = 0;
            for (uint32_t d = 0; d < hd; ++d) {
                acc += static_cast<int32_t>(q[i * hd + d]) *
                       static_cast<int32_t>(k[j * hd + d]);
            }
            score[i * t_len + j] = acc;
        }
    }
    if (trace != nullptr) {
        trace->score = score;
        trace->p.assign(static_cast<size_t>(t_len) * t_len, 0);
        trace->den.assign(t_len, 0);
        trace->c2.assign(static_cast<size_t>(t_len) * hd, 0);
    }
    std::vector<int32_t> p(t_len);
    for (uint32_t i = 0; i < t_len; ++i) {
        int32_t rowmax = INT32_MIN;
        for (uint32_t j = 0; j <= i; ++j) {
            rowmax = smax(rowmax, score[i * t_len + j]);
        }
        int32_t den = 0;
        for (uint32_t j = 0; j < t_len; ++j) {
            const int32_t sc = score[i * t_len + j];
            const int32_t delta = static_cast<int32_t>(
                static_cast<uint32_t>(rowmax) - static_cast<uint32_t>(sc));
            const int64_t prod = static_cast<int64_t>(delta) * static_cast<int64_t>(score_m);
            const int32_t u = smin(smax(sra_round64(prod, score_s), 0), kAttnU16Max);
            const uint32_t e = gpu_sim::sfu_evaluate(sfu, fid_exp2neg, static_cast<uint32_t>(u));
            int32_t pv = smin(sra_round32(static_cast<int32_t>(e), kAttnPRshift), kAttnPMax);
            if (j > i) {
                pv = 0;  // causal mask
            }
            p[j] = pv;
            den += pv;
        }
        if (den < 1) {
            den = 1;
        }
        // ctx numerator = P.V (the decomposed path's int32 C2), then the shared
        // per-row RECIP_NORM + per-column requant epilog.
        std::vector<int32_t> c2_row(hd);
        for (uint32_t col = 0; col < hd; ++col) {
            int32_t ctx_num = 0;
            for (uint32_t j = 0; j < t_len; ++j) {
                ctx_num += p[j] * static_cast<int32_t>(v[j * hd + col]);
            }
            c2_row[col] = ctx_num;
        }
        attn_ctx_epilog_row_reference(c2_row.data(), den, hd, sfu, fid_recip_norm,
                                      cx_m, cx_s, &ctx_out[i * hd]);
        if (trace != nullptr) {
            for (uint32_t j = 0; j < t_len; ++j) {
                trace->p[static_cast<size_t>(i) * t_len + j] = static_cast<int8_t>(p[j]);
            }
            trace->den[i] = den;
            for (uint32_t col = 0; col < hd; ++col) {
                trace->c2[static_cast<size_t>(i) * hd + col] = c2_row[col];
            }
        }
    }
}

// ============================================================================
// Decode-step single-row causal attention (project-plans/quietly-caching-heron.md
// § Phase 2). The autoregressive decode step computes attention for ONE new
// query row against T_cur cached keys/values, per head. This is exactly the
// LAST row (query index i = T_cur - 1) of a full forward at grown length T_cur:
// that query attends to every cached position 0..T_cur-1, all causal-valid, so
// NO causal mask is applied (unlike attention_head_reference's [T][T] grid).
//
// It reuses the SAME integer primitives as attention_head_reference above
// (sra_round64 / smax / smin / rshift_round_rt / sat8 and the kAttn* constants)
// so the decode kernel (attention_decode_kernel.c) is bit-identical to this
// golden AND to the last-row slice of tools/gpt2_model.py `_attention_fixed` at
// the grown length. Inputs are ONE head's slice:
//   q   : int8 [hd]              the new query row (this head's 64 cols)
//   k   : int8 [t_cur][hd]       cached keys, row-major (stride hd)
//   v   : int8 [t_cur][hd]       cached values, row-major (stride hd)
//   cx_m: int32 [hd]             this head's per-column ctx requant multipliers
// and it writes ctx_out : int8 [hd] (this head's context row).
// ============================================================================
inline void attention_decode_row_reference(const int8_t* q, const int8_t* k,
                                           const int8_t* v, uint32_t t_cur,
                                           uint32_t hd,
                                           const gpu_sim::LookupTable& sfu,
                                           uint8_t fid_exp2neg,
                                           uint8_t fid_recip_norm,
                                           int32_t score_m, uint32_t score_s,
                                           const int32_t* cx_m, uint32_t cx_s,
                                           int8_t* ctx_out) {
    // scores = q . K[t]^T over t in [0, t_cur); rowmax over ALL of them (every
    // cached position is causal-valid for the last query row).
    std::vector<int32_t> score(t_cur);
    int32_t rowmax = INT32_MIN;
    for (uint32_t t = 0; t < t_cur; ++t) {
        int32_t acc = 0;
        for (uint32_t d = 0; d < hd; ++d) {
            acc += static_cast<int32_t>(q[d]) * static_cast<int32_t>(k[t * hd + d]);
        }
        score[t] = acc;
        rowmax = smax(rowmax, acc);
    }
    // max-scaled int8 P + int32 denominator (identical chain to the [T][T] path,
    // no causal zeroing since every t < t_cur is valid).
    std::vector<int32_t> p(t_cur);
    int32_t den = 0;
    for (uint32_t t = 0; t < t_cur; ++t) {
        const int32_t delta = static_cast<int32_t>(
            static_cast<uint32_t>(rowmax) - static_cast<uint32_t>(score[t]));
        const int64_t prod = static_cast<int64_t>(delta) * static_cast<int64_t>(score_m);
        const int32_t u = smin(smax(sra_round64(prod, score_s), 0), kAttnU16Max);
        const uint32_t e = gpu_sim::sfu_evaluate(sfu, fid_exp2neg, static_cast<uint32_t>(u));
        const int32_t pv = smin(sra_round32(static_cast<int32_t>(e), kAttnPRshift), kAttnPMax);
        p[t] = pv;
        den += pv;
    }
    if (den < 1) {
        den = 1;
    }
    const uint32_t packed =
        gpu_sim::sfu_evaluate(sfu, fid_recip_norm, static_cast<uint32_t>(den));
    const uint32_t mant = packed & 0xFFFFu;
    const uint32_t eexp = packed >> 16;
    // ctx = P . V over t in [0, t_cur), RECIP_NORM(den) then per-column requant.
    for (uint32_t col = 0; col < hd; ++col) {
        int32_t ctx_num = 0;
        for (uint32_t t = 0; t < t_cur; ++t) {
            ctx_num += p[t] * static_cast<int32_t>(v[t * hd + col]);
        }
        const int32_t raw = rshift_round_rt(
            static_cast<int64_t>(ctx_num) * static_cast<int64_t>(mant), eexp);
        ctx_out[col] =
            sat8(sra_round64(static_cast<int64_t>(raw) * static_cast<int64_t>(cx_m[col]), cx_s));
    }
}

}  // namespace gpt2_golden

#endif  // GPT2_STAGE_GOLDENS_H
