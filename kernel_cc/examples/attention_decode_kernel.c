/* ============================================================================
 * attention_decode_kernel.c — variable-T single-row decode attention for ALL
 * heads of ONE layer (kernel_cc frontend), Phase 2 of
 * project-plans/quietly-caching-heron.md. For the single new decode token (one
 * query row) it computes, per head, causal attention against T_cur cached
 * keys/values and writes the int8 context row. Bit-identical to the last-row
 * slice of tools/gpt2_model.py `_attention_fixed` at grown length T_cur (golden
 * gpt2_golden::attention_decode_row_reference).
 *
 * See attention_decode_params.h for dims, args, the params block, and the SMEM
 * map. Summary of the pipeline, per head (heads sweep warps in uniform waves):
 *
 *   Phase A (scores). Lane L owns cached positions t = L, L+32, L+64 (strided;
 *     AD_CHUNKS=3 covers [0,96)). score[t] = q_h . K_h[t] — a scalar per-lane
 *     64-MAC dot (the tensor core earns nothing at 1x64.64xT_cur; the plan's
 *     chosen shape). K rows are read as u32 words (4 int8/load). The raw int32
 *     dot IS the score. Each score is stored to a per-warp SMEM score row, and
 *     the lane folds VALID (t < T_cur) scores into a running max seeded
 *     INT32_MIN; invalid t contribute INT32_MIN (branchless sign-shift mask).
 *   -- BARRIER 1 -- : rowmax = cross-lane max over the per-warp reduction row.
 *
 *   Phase B (softmax). Lane L re-reads its scores and, for VALID t, forms the
 *     max-scaled int8 P (delta -> u -> EXP2NEG -> sra_round(e,9) -> clip),
 *     masked to 0 for invalid t (branchless AND). P is stored to the per-warp P
 *     row and summed; the lane folds its partial sum into the reduction row.
 *   -- BARRIER 2 -- : den = max(cross-lane sum, 1).
 *
 *   Phase C (P.V + epilog). Lane L owns output columns d0 = L, d1 = L+32
 *     (adjacent lanes own adjacent d so V loads coalesce). ctx_num[d] =
 *     sum_t p[t]*V_h[t][d] over t in [0,T_cur). Then RECIP_NORM(den) ->
 *     (mant,eexp): raw = rshift_round(ctx_num*mant, eexp); cq = sat8(sra_round(
 *     raw*cx_m[64h+d], cx_s)); store int8 into the ctx row (cols 64h..64h+63).
 *
 * BARRIER DISCIPLINE. Every __syncthreads() sits on a warp-uniform path and
 * every warp executes the SAME count: two barriers per wave over a uniform
 * num_waves. The head-ownership guard (`active = head < n_head`) is warp-uniform
 * (derived from warp_id + a uniform loop bound), so the divergence pass prunes
 * it; it wraps only per-lane WORK, never a barrier. Inactive warps store the
 * reduction seeds (INT32_MIN for the max tree, 0 for the sum tree) and cross
 * both barriers. The t < T_cur validity is per-lane DATA, kept branchless with
 * sign-shift AND masks (2b idiom) so it never becomes real divergence. The P.V
 * t-loop bound is T_cur (a warp-uniform kernel arg) so it prunes too.
 *
 * Each phase is a GPU_NOINLINE helper re-reading the identity CSRs and taking
 * the loaded shift amounts (score_s/cx_s) as ARGS — the attention_head lesson:
 * this keeps warp/num_warps un-spilled (guards prunable) and launders the
 * 64-bit variable-shift lowering's internal branches (a0-a5 seed warp-uniform).
 * ============================================================================ */
#include "gpu.h"
#include "attention_decode_params.h"

#define GPU_NOINLINE static __attribute__((noinline))

/* Round-to-nearest arithmetic right shifts (mirror gpt2_model.py sra_round for
 * k>0: (v + (1<<(k-1))) >> k). */
GPU_INLINE int32_t ad_sra_round32(int32_t v, uint32_t k) {
    return (v + (int32_t)(1u << (k - 1u))) >> k;
}
GPU_INLINE int32_t ad_sra_round64(int64_t v, uint32_t k) {
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* Round-to-nearest right shift by a RUNTIME amount k >= 0 — mirrors numpy
 * rshift_round exactly, including rshift_round(v,0) == v (den==1 gives
 * RECIP_NORM eexp==0). */
GPU_INLINE int32_t ad_rshift_round_rt(int64_t v, uint32_t k) {
    if (k == 0u) {
        return (int32_t)v;
    }
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* Branchless signed min/max via gpu_select (values, not control flow). */
GPU_INLINE int32_t ad_smax(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a > b), (uint32_t)a, (uint32_t)b);
}
GPU_INLINE int32_t ad_smin(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a < b), (uint32_t)a, (uint32_t)b);
}

/* Saturating clamp to [-127,127], BRANCHLESS (matches _attention_fixed's
 * chk_i8(np.clip(..., -127, 127))). */
GPU_INLINE int32_t ad_sat8(int32_t v) {
    return ad_smax(ad_smin(v, AD_SAT8), -AD_SAT8);
}

/* Sign-extended int8 from a word at byte offset (word-granular loads). */
GPU_INLINE int32_t ad_ld_i8(uint32_t base, uint32_t byte) {
    return gpu_unpack_i8(gpu_load_u32(base + (byte & ~3u)), byte & 3u);
}

/* q_h . K_h[t]: 64-length int8 dot, both operands read as 16 u32 words
 * (4 int8/load). q_addr = qkv_base + 64*head (byte addr of q_h); k_addr =
 * k_base + row_offset(head,t) (byte addr of K_h[t]). */
GPU_INLINE int32_t ad_dot_qk(uint32_t q_addr, uint32_t k_addr) {
    int32_t acc = 0;
    for (uint32_t w = 0u; w < AD_HEAD_DIM / 4u; ++w) {
        const uint32_t qw = gpu_load_u32(q_addr + w * 4u);
        const uint32_t kw = gpu_load_u32(k_addr + w * 4u);
        acc += gpu_unpack_i8(qw, 0u) * gpu_unpack_i8(kw, 0u);
        acc += gpu_unpack_i8(qw, 1u) * gpu_unpack_i8(kw, 1u);
        acc += gpu_unpack_i8(qw, 2u) * gpu_unpack_i8(kw, 2u);
        acc += gpu_unpack_i8(qw, 3u) * gpu_unpack_i8(kw, 3u);
    }
    return acc;
}

/* Per-column max-scaled int8 P (masked columns zero) — identical chain to
 * softmax_causal / attention_head. valid_mask is an arithmetic all-ones/zeros
 * word from a sign shift at the call site. */
GPU_INLINE int32_t ad_column_p(int32_t rowmax, int32_t score, int32_t valid_mask,
                               int32_t score_m, uint32_t score_s) {
    const int32_t delta = (int32_t)((uint32_t)rowmax - (uint32_t)score);
    const int64_t prod = (int64_t)delta * (int64_t)score_m;
    int32_t u = ad_sra_round64(prod, score_s);
    u = ad_smin(ad_smax(u, 0), AD_U16_MAX);
    const uint32_t e = gpu_exp2neg((uint32_t)u);
    const int32_t p = ad_smin(ad_sra_round32((int32_t)e, AD_P_RSHIFT), AD_P_MAX);
    return p & valid_mask;
}

/* Byte offset of cached row (head, t) within a K/V block (head-major, then
 * time) — mirrors gpt2_kv_row_offset for the fixed real/synth geometry. */
GPU_INLINE uint32_t ad_row_offset(uint32_t head, uint32_t t) {
    return (head * AD_T_MAX + t) * AD_HEAD_DIM;
}

/* ---- per-phase helpers (GPU_NOINLINE — see the note at the top) ---------- */

/* Phase A: scores = q_h . K_h[t] into the per-warp score row; fold VALID scores
 * into a lane max, stored to the per-warp reduction row. */
GPU_NOINLINE void ad_phase_scores(uint32_t qkv_base, uint32_t k_base,
                                  uint32_t t_cur, uint32_t head, int active) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t score_base = AD_SMEM_SCORE_OFF + warp * AD_SMEM_SCORE_PER_WARP;
    const uint32_t red_base = AD_SMEM_RED_OFF + warp * AD_SMEM_RED_PER_WARP;
    const uint32_t q_addr = qkv_base + head * AD_HEAD_DIM;

    int32_t lane_max = (int32_t)0x80000000;
    if (active) {
        for (uint32_t c = 0u; c < AD_CHUNKS; ++c) {
            const uint32_t t = lane + AD_LANES * c;           /* t in [0,96)     */
            const uint32_t k_addr = k_base + ad_row_offset(head, t);
            const int32_t score = ad_dot_qk(q_addr, k_addr);
            gpu_shst((uint32_t)score, score_base + t * 4u, 0);
            /* valid = t < t_cur (all-ones when valid). */
            const int32_t vmask = ((int32_t)t - (int32_t)t_cur) >> 31;
            const int32_t masked =
                (score & vmask) | ((int32_t)0x80000000 & ~vmask);
            lane_max = ad_smax(lane_max, masked);
        }
    }
    gpu_shst((uint32_t)lane_max, red_base + lane * 4u, 0);
}

/* Phase B: max-scaled int8 P into the per-warp P row; fold the per-lane P sum
 * into the per-warp reduction row. rowmax is recomputed from the reduction row
 * (still holding phase A's lane maxima). score_m/score_s arrive as ARGS. */
GPU_NOINLINE void ad_phase_softmax(int32_t score_m, uint32_t score_s,
                                   uint32_t t_cur, int active) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t score_base = AD_SMEM_SCORE_OFF + warp * AD_SMEM_SCORE_PER_WARP;
    const uint32_t p_base = AD_SMEM_P_OFF + warp * AD_SMEM_P_PER_WARP;
    const uint32_t red_base = AD_SMEM_RED_OFF + warp * AD_SMEM_RED_PER_WARP;

    int32_t rowmax = (int32_t)0x80000000;
    for (uint32_t r = 0u; r < AD_LANES; ++r) {
        rowmax = ad_smax(rowmax, (int32_t)gpu_shld(red_base + r * 4u, 0));
    }

    int32_t lane_psum = 0;
    if (active) {
        for (uint32_t c = 0u; c < AD_CHUNKS; ++c) {
            const uint32_t t = lane + AD_LANES * c;
            const int32_t score = (int32_t)gpu_shld(score_base + t * 4u, 0);
            const int32_t vmask = ((int32_t)t - (int32_t)t_cur) >> 31;
            const int32_t p = ad_column_p(rowmax, score, vmask, score_m, score_s);
            gpu_shst((uint32_t)p, p_base + t * 4u, 0);
            lane_psum += p;
        }
    }
    gpu_shst((uint32_t)lane_psum, red_base + lane * 4u, 0);
}

/* Phase C: ctx = P.V + RECIP_NORM/requant epilog. den is recomputed from the
 * reduction row (phase B's partial sums). Lane owns columns d0=lane, d1=lane+32.
 * cx_s arrives as an ARG. */
GPU_NOINLINE void ad_phase_ctx(uint32_t v_base, uint32_t ctx_out,
                               uint32_t cx_m_base, uint32_t cx_s, uint32_t t_cur,
                               uint32_t head, int active) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t p_base = AD_SMEM_P_OFF + warp * AD_SMEM_P_PER_WARP;
    const uint32_t red_base = AD_SMEM_RED_OFF + warp * AD_SMEM_RED_PER_WARP;

    int32_t den = 0;
    for (uint32_t r = 0u; r < AD_LANES; ++r) {
        den += (int32_t)gpu_shld(red_base + r * 4u, 0);
    }
    if (den < 1) {
        den = 1;
    }

    if (active) {
        const uint32_t packed = gpu_recip_norm((uint32_t)den);
        const uint32_t mant = packed & 0xFFFFu;
        const uint32_t eexp = packed >> 16;
        const uint32_t d0 = lane;                 /* output columns owned        */
        const uint32_t d1 = lane + AD_LANES;
        int32_t acc0 = 0, acc1 = 0;
        for (uint32_t t = 0u; t < t_cur; ++t) {
            const int32_t p = (int32_t)gpu_shld(p_base + t * 4u, 0);
            const uint32_t voff = v_base + ad_row_offset(head, t);
            acc0 += p * ad_ld_i8(voff, d0);
            acc1 += p * ad_ld_i8(voff, d1);
        }
        const int32_t raw0 = ad_rshift_round_rt((int64_t)acc0 * (int64_t)mant, eexp);
        const int32_t raw1 = ad_rshift_round_rt((int64_t)acc1 * (int64_t)mant, eexp);
        const int32_t cxm0 = (int32_t)gpu_load_u32(cx_m_base + (head * AD_HEAD_DIM + d0) * 4u);
        const int32_t cxm1 = (int32_t)gpu_load_u32(cx_m_base + (head * AD_HEAD_DIM + d1) * 4u);
        const int32_t cq0 = ad_sat8(ad_sra_round64((int64_t)raw0 * (int64_t)cxm0, cx_s));
        const int32_t cq1 = ad_sat8(ad_sra_round64((int64_t)raw1 * (int64_t)cxm1, cx_s));
        *(volatile int8_t*)(uintptr_t)(ctx_out + head * AD_HEAD_DIM + d0) = (int8_t)cq0;
        *(volatile int8_t*)(uintptr_t)(ctx_out + head * AD_HEAD_DIM + d1) = (int8_t)cq1;
    }
}

/* ---- kernel -------------------------------------------------------------- */

int kernel_main(uint32_t qkv_base, uint32_t k_base, uint32_t v_base,
                uint32_t ctx_out, uint32_t params_base, uint32_t t_cur) {
    /* Uniform params (read once; all lanes read the same words). */
    const int32_t score_m = (int32_t)gpu_load_u32(params_base + AD_PARAM_SCORE_M);
    const uint32_t score_s = gpu_load_u32(params_base + AD_PARAM_SCORE_S);
    const uint32_t cx_s = gpu_load_u32(params_base + AD_PARAM_CX_S);
    const uint32_t cx_m_base = gpu_load_u32(params_base + AD_PARAM_CX_M_BASE);

    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t num_waves = (AD_N_HEAD + nw - 1u) / nw;

    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t head = wave * nw + warp;    /* uniform across lanes       */
        const int active = head < AD_N_HEAD;

        ad_phase_scores(qkv_base, k_base, t_cur, head, active);
        __syncthreads();                /* BARRIER 1: lane maxima visible        */
        ad_phase_softmax(score_m, score_s, t_cur, active);
        __syncthreads();                /* BARRIER 2: P + partial sums visible    */
        ad_phase_ctx(v_base, ctx_out, cx_m_base, cx_s, t_cur, head, active);
    }
    return 0;
}
