/* ============================================================================
 * requant_epilog_kernel.c — int32-accumulator -> int8 requant epilog for a
 * projection matmul (kernel_cc frontend), Phase 3 of
 * project-plans/precious-tumbling-melody.md. matmul_shared writes the raw int32
 * accumulator C[rows][N]; this stage folds the per-column int32 bias into the
 * accumulator, applies a per-column int32 multiplier M with a shared rounding
 * right shift, and saturates to int8. Bit-identical to tools/gpt2_model.py.
 *
 * TWO COMPILE-TIME MODES (see requant_epilog_params.h for the full contract):
 *   PLAIN (default)          — `matmul_static` + sat8; qkv / attn-proj / fc2.
 *   GELU  (REQUANT_EPILOG_GELU) — the fc1 pre-GELU-Q4.11 requant, |x|>=16 linear
 *                                passthrough vs gpu_gelu(fid 5), post-GELU
 *                                per-column requant of `fixed_forward`.
 *
 * Elementwise, no cross-lane reduction -> NO __syncthreads() at all (trivially
 * uniform barrier count). ONE token row per warp per wave over a FIXED
 * num_waves = ceil(rows / num_warps) (uniform across warps/lanes); each active
 * lane owns the strided columns col = lane + 32*j (N/32 chunks). Both the row
 * count (arg5) and the column count (arg3) are RUNTIME kernel args, so one ELF
 * per mode covers every GPT-2 shape. The `row < rows`
 * guard derives from warp_id + a uniform bound (never lane_id) so the divergence
 * pass prunes it; every value select is branchless (gpu_select on non-zero arms,
 * or sign-shift AND masks for the GELU passthrough) so runtime divergence is 0.
 *
 * The requant shift(s) arrive in the `shifts` kernel ARG (a4, seeded warp-
 * uniform), so the 64-bit variable-shift lowering's internal branches prune
 * (the kernel_cc runtime-shift-amount note): no false divergence from a loaded
 * shift amount.
 * ============================================================================ */
#include "gpu.h"
#include "requant_epilog_params.h"

/* Round-to-nearest arithmetic right shift by a runtime k >= 1 (mirrors
 * gpt2_model.py sra_round for k>0). All block-stage shifts are >= 1. */
static inline int32_t rq_sra_round64(int64_t v, uint32_t k) {
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* Branchless signed min/max via gpu_select (values, not control flow) — keeps
 * the per-column chain warp-uniform even though the operands are per-lane data
 * (an if-clamp would split the active mask at runtime). */
static inline int32_t rq_smax(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a > b), (uint32_t)a, (uint32_t)b);
}
static inline int32_t rq_smin(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a < b), (uint32_t)a, (uint32_t)b);
}
/* Saturating clamp to [-127,127], branchless (matches np.clip(...,-127,127)). */
static inline int32_t rq_sat8(int32_t v) {
    return rq_smax(rq_smin(v, RQ_SAT8), -RQ_SAT8);
}

int kernel_main(uint32_t c_base, uint32_t y_base, uint32_t params_base,
                uint32_t n, uint32_t shifts, uint32_t rows) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t num_warps = gpu_num_warps();

    /* Uniform param bases (every lane loads the same words). */
    const uint32_t bias_base = gpu_load_u32(params_base + RQ_PARAM_BIAS);
    const uint32_t m_base = gpu_load_u32(params_base + RQ_PARAM_M);
#if REQUANT_EPILOG_GELU
    const uint32_t gm_base = gpu_load_u32(params_base + RQ_PARAM_GELU_M);
    const uint32_t s1 = shifts & 0xFFFFu;          /* fc1_s  (pre-GELU Q4.11) */
    const uint32_t s2 = shifts >> 16;              /* gelu_s (post-GELU int8) */
#else
    const uint32_t s = shifts;                     /* shared requant shift     */
#endif

    const uint32_t chunks = n >> 5;                /* N / 32 (N % 32 == 0)     */
    /* rows <= num_warps skips the iterative DIVIDE (see layernorm_full). */
    const uint32_t num_waves =
        (rows <= num_warps) ? 1u : ((rows + num_warps - 1u) / num_warps);

    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t row = wave * num_warps + warp;   /* uniform across lanes */
        if (row < rows) {
            const uint32_t rbase = row * n;
            for (uint32_t j = 0u; j < chunks; ++j) {
                const uint32_t col = lane + RQ_LANES * j;
                const int32_t acc =
                    (int32_t)gpu_load_u32(c_base + (rbase + col) * 4u);
                const int32_t bias = (int32_t)gpu_load_u32(bias_base + col * 4u);
                const int32_t m = (int32_t)gpu_load_u32(m_base + col * 4u);
                const int32_t a = acc + bias;      /* bias in accumulator domain */
#if REQUANT_EPILOG_GELU
                /* pre-GELU requant to Q4.11 (per-column M, shared s1). */
                const int32_t x411 = rq_sra_round64((int64_t)a * (int64_t)m, s1);
                /* gpu_gelu on the int16-grade-clipped input (SFU fid 5). */
                const int32_t xclip =
                    rq_smin(rq_smax(x411, RQ_GELU_CLIP_LO), RQ_GELU_CLIP_HI);
                const int32_t gel = (int32_t)gpu_gelu((uint32_t)xclip);
                /* Branchless |x|>=16 passthrough via sign-shift AND masks (NOT a
                 * zero-arm gpu_select — that re-branchifies; see the 2b lesson):
                 *   hi_mask all-ones iff x411 >= RQ_GELU_BOUND   -> pass x411
                 *   lo_mask all-ones iff x411 <= -RQ_GELU_BOUND  -> pass 0
                 *   else                                          -> pass gel   */
                const int32_t hi_mask = ~((x411 - RQ_GELU_BOUND) >> 31);
                const int32_t lo_mask = (x411 + (RQ_GELU_BOUND - 1)) >> 31;
                const int32_t gout =
                    (x411 & hi_mask) | (gel & ~(hi_mask | lo_mask));
                const int32_t gm = (int32_t)gpu_load_u32(gm_base + col * 4u);
                const int32_t y8 =
                    rq_sat8(rq_sra_round64((int64_t)gout * (int64_t)gm, s2));
#else
                const int32_t y8 =
                    rq_sat8(rq_sra_round64((int64_t)a * (int64_t)m, s));
#endif
                *(volatile int8_t*)(uintptr_t)(y_base + rbase + col) = (int8_t)y8;
            }
        }
    }
    return 0;
}
