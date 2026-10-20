/* ============================================================================
 * layernorm_full_kernel.c — mean-subtracted LayerNorm with per-channel gamma/
 * beta fold, int16 in / int8 out (kernel_cc frontend). The first kernel to
 * compute real GPT-2 math: bit-identical to tools/gpt2_model.py `_ln_apply`
 * (dyn=False) at the V3 parameters (n=768, in_bits=16 -> p=16, Q=28). See
 * layernorm_full_params.h for the full derivation.
 *
 * Layout: T token rows x D=768 channels, where T is a RUNTIME value packed into
 * the high half of arg4 (layernorm_full_params.h) — one ELF per width serves the
 * prefill (T=64), single-token decode (T=1) and batched-decode (T=B) row counts.
 * ONE token per warp per wave; warps
 * sweep the token space in a FIXED number of waves
 * (num_waves = ceil(T / num_warps), uniform across all warps and lanes) so
 * every resident warp executes the SAME number of __syncthreads() barriers —
 * BARRIER is all-resident-warp (spec sec 2.5/4.9); an unequal per-warp barrier
 * count would deadlock. The `token < T` guard derives solely from warp_id + a
 * uniform loop bound (never lane_id), so it is warp-uniform (the divergence
 * pass prunes it): the guard wraps only the per-lane WORK and the final store,
 * NEVER a barrier. Out-of-range tokens in the final wave still store 0 into
 * their per-warp reduction region and cross both barriers.
 *
 * Within a token each lane owns LN_CHUNKS=24 strided channels ch = lane+32*j
 * (32*24 = 768). Two cross-lane reductions per wave (S, then SSQ), each a
 * shared-memory + barrier tree over a per-warp 32-word region (reused between
 * the two reductions — safe: within a warp the 32 lanes run in lockstep, so the
 * SSQ store cannot race the S read; across warps the regions are disjoint):
 *   1. S   = sum over 768 of x                     (int32)
 *   2. SSQ = sum over 768 of c'^2                   (int32), c' = sra_round(D*x - S, p)
 * then RSQRT(SSQ+eps, clamped >=1) -> r (Q0.31), and a per-channel output pass:
 *   t = sra_round(c*r, Q); y = sat8( sra_round(t*Mln[ch], s) + bq[ch] ).
 * The row is 1.5 KB (768 int16); each lane re-reads x across the two accumulate
 * passes and the output pass, hitting L1 after the first sweep.
 *
 * c*r is signed(c) x unsigned(r): written (int64_t)c * (uint32_t)r so gcc emits
 * MUL/MULHSU (c sign-extended in rs1, r zero-extended in rs2). t*Mln is the
 * ordinary signed 64-bit product (MUL/MULH).
 *
 * Args (mirroring _ln_apply / the manifest):
 *   arg0 x_base    int16 row-major [T][768]  (input activations)
 *   arg1 y_base    int8  row-major [T][768]  (output activations)
 *   arg2 mln_base  int32[768]                (per-channel requant multiplier M)
 *   arg3 bq_base   int32[768]                (per-channel int32 bias)
 *   arg4 s_rows    uint32   s | (T << LN_ROWS_LSB)  (shift s >= 1; T token rows)
 *   arg5 eps_ssq   uint32                    (SSQ epsilon, added at the SSQ scale)
 * ============================================================================ */
#include "gpu.h"
#include "layernorm_full_params.h"

/* Round-to-nearest arithmetic right shift by a compile-time-or-runtime k >= 1:
 * (v + (1<<(k-1))) >> k. Mirrors gpt2_model.py sra_round for k>0 (LN only ever
 * uses positive shifts: p=16, Q=28, s~39). */
static inline int32_t ln_sra_round32(int32_t v, uint32_t k) {
    return (v + (int32_t)(1u << (k - 1u))) >> k;
}

static inline int32_t ln_sra_round64(int64_t v, uint32_t k) {
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* sat8: symmetric int8 saturation to [-127, 127] (matches _ln_apply's
 * np.clip(y, -127, 127)). */
static inline int8_t ln_sat8(int32_t v) {
    if (v > 127) {
        v = 127;
    } else if (v < -127) {
        v = -127;
    }
    return (int8_t)v;
}

int kernel_main(uint32_t x_base, uint32_t y_base, uint32_t mln_base,
                uint32_t bq_base, uint32_t s_rows, uint32_t eps_ssq) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    /* Rows are dealt over the SM-global warp grid (gpu.h). */
    const uint32_t gwarp = gpu_grid_warp_id();
    const uint32_t gnw = gpu_grid_num_warps();

    /* Unpack arg4: shift in the low half, token rows in the high half. Both
     * fields are warp-uniform (a0-a5 are seeded uniform). */
    const uint32_t shift_s = s_rows & LN_SHIFT_MASK;
    const uint32_t tokens = s_rows >> LN_ROWS_LSB;

    /* 128 B (32 words) of shared memory per warp for the cross-lane reductions. */
    const uint32_t smem_base = warp * (LN_LANES * 4u);

    /* Fixed wave count (uniform across all warps and lanes) — see header. The
     * one-wave fast path (tokens <= gnw) skips the iterative DIVIDE, which a
     * single-row launch would otherwise pay once per resident warp: at the
     * decode row counts it is always 1 wave. Both operands are warp-uniform, so
     * the divergence pass prunes the branch. */
    const uint32_t num_waves =
        (tokens <= gnw) ? 1u : ((tokens + gnw - 1u) / gnw);

    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t token = wave * gnw + gwarp;   /* uniform across lanes */
        const int active = token < tokens;
        const uint32_t row_x = x_base + token * LN_DMODEL * 2u;   /* int16 row */

        /* -------- Reduction 1: S = sum(x) over the 768-channel row -------- */
        int32_t s_part = 0;
        if (active) {
            for (uint32_t j = 0u; j < LN_CHUNKS; ++j) {
                const uint32_t ch = lane + LN_LANES * j;
                const int32_t x =
                    *(volatile int16_t*)(uintptr_t)(row_x + ch * 2u);
                s_part += x;
            }
        }
        gpu_shst((uint32_t)s_part, smem_base + lane * 4u, 0);
        __syncthreads();
        int32_t s_sum = 0;
        for (uint32_t c = 0u; c < LN_LANES; ++c) {
            s_sum += (int32_t)gpu_shld(smem_base + c * 4u, 0);
        }

        /* -------- Reduction 2: SSQ = sum(c'^2), c' = sra_round(D*x - S, p) -- */
        int32_t ssq_part = 0;
        if (active) {
            for (uint32_t j = 0u; j < LN_CHUNKS; ++j) {
                const uint32_t ch = lane + LN_LANES * j;
                const int32_t x =
                    *(volatile int16_t*)(uintptr_t)(row_x + ch * 2u);
                const int32_t c = (int32_t)LN_DMODEL * x - s_sum;
                const int32_t cp = ln_sra_round32(c, LN_P);
                ssq_part += cp * cp;
            }
        }
        gpu_shst((uint32_t)ssq_part, smem_base + lane * 4u, 0);
        __syncthreads();
        int32_t ssq = 0;
        for (uint32_t c = 0u; c < LN_LANES; ++c) {
            ssq += (int32_t)gpu_shld(smem_base + c * 4u, 0);
        }

        /* ssq_eps = max(SSQ + eps_ssq, 1) — the RSQRT u32 input contract. */
        int32_t ssq_eps = ssq + (int32_t)eps_ssq;
        if (ssq_eps < 1) {
            ssq_eps = 1;
        }
        const uint32_t r = gpu_rsqrt((uint32_t)ssq_eps);   /* Q0.31, unsigned */

        /* -------- Output pass: t = sra_round(c*r, Q); per-channel fold ----- */
        if (active) {
            for (uint32_t j = 0u; j < LN_CHUNKS; ++j) {
                const uint32_t ch = lane + LN_LANES * j;
                const int32_t x =
                    *(volatile int16_t*)(uintptr_t)(row_x + ch * 2u);
                const int32_t c = (int32_t)LN_DMODEL * x - s_sum;
                /* signed(c) x unsigned(r) -> MUL/MULHSU, product fits int64. */
                const int64_t cr = (int64_t)c * (uint32_t)r;
                const int32_t t = ln_sra_round64(cr, LN_Q);
                const int32_t mln = (int32_t)gpu_load_u32(mln_base + ch * 4u);
                const int32_t bq = (int32_t)gpu_load_u32(bq_base + ch * 4u);
                const int64_t tm = (int64_t)t * mln;        /* MUL/MULH */
                const int32_t y = ln_sra_round64(tm, shift_s) + bq;
                *(volatile int8_t*)(uintptr_t)(y_base + token * LN_DMODEL + ch) =
                    ln_sat8(y);
            }
        }
    }

    return 0;
}
