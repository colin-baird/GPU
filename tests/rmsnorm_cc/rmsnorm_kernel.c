/* ============================================================================
 * rmsnorm_kernel.c — RMSNorm kernel (kernel_cc frontend), the SFU compiled-C
 * demonstration bench for RSQRT on an IN-KERNEL sum of squares.
 *
 * RMSNorm(x)[i] = x[i] / rms(x),  rms(x) = sqrt( (1/d) * sum_j x[j]^2 ).
 * (No mean subtraction and no learned gain — this is honestly RMSNorm, not the
 * historical "layernorm_lite" name of the .S bench it is modeled on.)
 *
 * Layout: one row per warp, one feature per lane (ROW_COLS == 32 == warp width,
 * so the normalized dimension is d = 32). Warps sweep the row space in
 * fixed-count "waves" (row = wave*num_warps + warp_id) so every resident warp
 * executes the SAME number of __syncthreads() barriers — BARRIER is
 * all-resident-warp (spec sec 2.5/4.9); an unequal per-warp barrier count would
 * deadlock. Out-of-range rows in the final wave still store 0 to shared memory
 * and cross the barrier; only the final output store is guarded. The guard
 * `row < rows` derives solely from warp_id + a uniform loop bound (never
 * lane_id), so it is warp-uniform and the divergence pass prunes it — no lane
 * ever actually diverges (spec sec 2.6).
 *
 * Chain (int8 activations in, int8 activations out):
 *   sq  = x*x                              (per-lane)
 *   ssq = cross-lane sum of the 32 sq      (shared memory + barrier reduction;
 *                                           all lanes redundantly sum the row —
 *                                           an acceptable-SIMT-style uniform
 *                                           per-row scalar)
 *   r   = RSQRT(ssq)                       (Q0.31 = 2^31 / sqrt(ssq))
 *   y   = (x * r) >> OUTPUT_SHIFT          (int8)
 *
 * OUTPUT_SHIFT derivation (mirrors the layernorm_lite mapping, adapted to
 * d = 32). r = RSQRT(ssq) = 2^31 / sqrt(ssq), so
 *   y = (x*r) >> s = x / sqrt(ssq) * 2^(31-s).
 * The normalized activation is x / rms(x) = x * sqrt(d) / sqrt(ssq), hence
 *   y = (x / rms(x)) * 2^(31-s) / sqrt(d) = normalized * 2^(31-s) / sqrt(32).
 * With sqrt(32) = 2^2.5, the output scale is 2^(28.5-s). OUTPUT_SHIFT = 23
 * gives scale 2^5.5 ~= 45, placing this bench's RMS-normalized values (~O(1))
 * in a well-populated int8 range. (Unlike layernorm_lite's d = 64 / sqrt(d)=8,
 * d = 32 has an irrational sqrt(d), so the scale is not a clean power of two —
 * it need not be: the reference and the kernel share this exact integer math,
 * and any int8 saturation is applied identically on both sides.)
 *
 * x*r is computed as the low 32 bits of the product (RISC-V `mul`), then
 * arithmetic-shifted (`srai`); this bench's data keeps ssq large enough
 * (r ~ 2^26, |x| <= 7) that x*r stays within int32.
 * ============================================================================ */
#include "gpu.h"

#define ROW_COLS 32u
#define OUTPUT_SHIFT 23

int kernel_main(uint32_t input_base, uint32_t output_base, uint32_t rows,
                uint32_t arg3, uint32_t arg4, uint32_t arg5) {
    (void)arg3;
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

        /* Per-lane square. Out-of-range rows contribute 0. */
        int32_t x = 0;
        if (row < rows) {
            x = (int32_t)(*(volatile int8_t*)(uintptr_t)(input_base + row * ROW_COLS + lane));
        }
        const uint32_t sq = (uint32_t)(x * x);

        /* Cross-lane sum of squares via shared memory + barrier. Every lane
         * redundantly reads all 32 words and forms the same ssq (a uniform
         * per-row scalar; acceptable SIMT style). */
        gpu_shst(sq, smem_base + lane * 4u, 0);
        __syncthreads();
        uint32_t ssq = 0u;
        for (uint32_t c = 0u; c < ROW_COLS; ++c) {
            ssq += gpu_shld(smem_base + c * 4u, 0);
        }

        if (row < rows) {
            /* RSQRT's u32 input contract requires ssq >= 1; guard the degenerate
             * all-zero row. */
            if (ssq == 0u) {
                ssq = 1u;
            }
            const int32_t r = (int32_t)gpu_rsqrt(ssq);          /* Q0.31 */
            const int32_t prod = (int32_t)((uint32_t)x * (uint32_t)r);
            const int32_t y = prod >> OUTPUT_SHIFT;             /* srai */
            *(volatile int8_t*)(uintptr_t)(output_base + row * ROW_COLS + lane) =
                (int8_t)y;
        }
    }

    return 0;
}
