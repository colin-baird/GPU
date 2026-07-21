/* ============================================================================
 * softmax_kernel.c — row-softmax kernel (kernel_cc frontend), the SFU
 * compiled-C demonstration bench for EXP2NEG + in-kernel RECIP_NORM.
 *
 * Layout: one row per warp, one column per lane (ROW_COLS == 32 == warp width).
 * Warps sweep the row space in fixed-count "waves" (row = wave*num_warps +
 * warp_id) so every resident warp executes the SAME number of __syncthreads()
 * barriers — BARRIER is all-resident-warp (spec sec 2.5/4.9), so an unequal
 * per-warp barrier count would deadlock. Out-of-range rows in the final wave
 * still store 0 to shared memory and cross the barrier; only the final output
 * store is guarded. The guard `row < rows` derives solely from warp_id + a
 * uniform loop bound (never lane_id), so it is warp-uniform and the divergence
 * pass prunes it — no lane ever actually diverges (spec sec 2.6).
 *
 * Per-element chain (bit-identical to tests/softmax_row/softmax_row_kernel.S
 * and softmax_row_bench.cpp's reference):
 *   delta = row_max - logit            (>= 0; row_max is HOST-precomputed and
 *                                        passed as kernel data, arg1 — matching
 *                                        the .S bench's host/kernel split)
 *   u     = (delta*REQUANT_MUL + REQUANT_RND) >> REQUANT_SH   (U5.11, x log2e)
 *   e     = EXP2NEG(u)                 (Q0.16)
 *
 * Row denominator — computed IN-KERNEL (this is the point of this bench; the
 * .S port applies a host-computed reciprocal, so softmax_cc is what exercises
 * RECIP_NORM in-kernel, through the compiled-C pipeline):
 *   row_sum = cross-lane sum of the 32 per-column e values (shared memory +
 *             barrier reduction; all lanes redundantly sum the row — an
 *             acceptable-SIMT-style uniform per-row scalar)
 *   packed  = RECIP_NORM(row_sum)      (es<<16 | mant, Q0.16 mantissa)
 *
 * Q0.15 probability epilog (mirrors the .S bench exactly; overflow-free
 * round-to-nearest — see the comment at the use site):
 *   p_q15 = ((e*mant >> es) + 1) >> 1
 * ============================================================================ */
#include "gpu.h"

#define ROW_COLS 32u

/* Input requant to the EXP2NEG U5.11 magnitude, x log2e (round-to-nearest
 * fixed-point multiply). REQUANT_MUL = round(log2e * 64 * 2^11) = 189097; the
 * constants MUST match softmax_row_kernel.S / softmax_row_bench.cpp. */
#define REQUANT_MUL 189097u
#define REQUANT_SH  11u
#define REQUANT_RND (1u << (REQUANT_SH - 1u))   /* 1024 */

int kernel_main(uint32_t input_base, uint32_t rowmax_base, uint32_t output_base,
                uint32_t rows, uint32_t arg4, uint32_t arg5) {
    (void)arg4;
    (void)arg5;

    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t num_warps = gpu_num_warps();

    /* 128 B (32 words) of shared memory per warp for the cross-lane reduction. */
    const uint32_t smem_base = warp * (ROW_COLS * 4u);

    /* Fixed wave count (uniform across all warps and lanes) — see header. */
    const uint32_t num_waves = (rows + num_warps - 1u) / num_warps;

    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t row = wave * num_warps + warp;   /* uniform across lanes */

        /* Per-element EXP2NEG (Q0.16). Out-of-range rows contribute 0. */
        uint32_t e_q16 = 0u;
        if (row < rows) {
            const int32_t row_max = (int32_t)gpu_load_u32(rowmax_base + row * 4u);
            const int32_t logit =
                (int32_t)(*(volatile int8_t*)(uintptr_t)(input_base + row * ROW_COLS + lane));
            const int32_t delta = row_max - logit;      /* >= 0 */
            uint32_t u = ((uint32_t)delta * REQUANT_MUL + REQUANT_RND) >> REQUANT_SH;
            if (u > 65535u) {
                u = 65535u;
            }
            e_q16 = gpu_exp2neg(u);
        }

        /* Cross-lane sum of the row's 32 e values via shared memory + barrier.
         * Every lane redundantly reads all 32 words and forms the same row_sum
         * (a uniform per-row scalar; acceptable SIMT style). */
        gpu_shst(e_q16, smem_base + lane * 4u, 0);
        __syncthreads();
        uint32_t row_sum = 0u;
        for (uint32_t c = 0u; c < ROW_COLS; ++c) {
            row_sum += gpu_shld(smem_base + c * 4u, 0);
        }

        if (row < rows) {
            /* RECIP_NORM's u32 input contract requires row_sum >= 1. In softmax
             * the row max always yields delta==0 -> EXP2NEG(0)==65535, so
             * row_sum >= 65535 in practice; the guard honors the contract. */
            if (row_sum == 0u) {
                row_sum = 1u;
            }
            const uint32_t packed = gpu_recip_norm(row_sum);   /* es<<16 | mant */
            const uint32_t es = packed >> 16;
            const uint32_t mant = packed & 0xFFFFu;
            const uint32_t prod = e_q16 * mant;                /* < 2^32 */
            /* Overflow-free round-to-nearest: bit-identical to
             * (prod + (1<<es)) >> (es+1) wherever that doesn't wrap u32
             * (it can, when e and mant are both near 65535 with the row sum
             * just above a power of two). */
            const uint32_t p_q15 = ((prod >> es) + 1u) >> 1u;
            gpu_store_u32(output_base + (row * ROW_COLS + lane) * 4u, p_q15);
        }
    }

    return 0;
}
