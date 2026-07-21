/* ============================================================================
 * softmax_row_kernel.c — row-softmax kernel (kernel_cc frontend), the C port
 * of tests/softmax_row/softmax_row_kernel.S. SFU EXP2NEG over a 32-column row
 * with a HOST-precomputed per-row reciprocal (packed RECIP_NORM word) applied
 * in-kernel. This mirrors the .S kernel exactly — it does NOT compute the row
 * denominator in-kernel (that is the distinct, more elaborate demo in
 * tests/softmax_cc/softmax_kernel.c, which exercises RECIP_NORM + a cross-lane
 * shared-memory reduction). Here the host owns max + reciprocal; the kernel
 * owns the per-element EXP2NEG + reciprocal application.
 *
 * Layout: one row per warp (row = warp_id, striding by num_warps), one column
 * per lane (ROW_COLS == 32 == warp width). Output is written to the fixed
 * OUTPUT_BASE baked into the .S kernel.
 *
 * Per-element chain (bit-identical to softmax_row_kernel.S and
 * softmax_row_bench.cpp's reference):
 *   delta = row_max - logit                    (>= 0; row_max HOST-precomputed)
 *   u     = (delta*REQUANT_MUL + REQUANT_RND) >> REQUANT_SH   (U5.11, x log2e)
 *   e     = EXP2NEG(u)                          (Q0.16)
 *   packed = HOST-precomputed RECIP_NORM word of the row sum = (es<<16 | mant)
 *   p_q15 = ((e*mant >> es) + 1) >> 1           (overflow-free round-to-nearest)
 * ============================================================================ */
#include "gpu.h"

#define ROW_COLS    32u
#define OUTPUT_BASE 0x00018000u

/* Input requant to the EXP2NEG U5.11 magnitude, x log2e (round-to-nearest
 * fixed-point multiply). REQUANT_MUL = round(log2e * 64 * 2^11) = 189097; the
 * constants MUST match softmax_row_kernel.S / softmax_row_bench.cpp. */
#define REQUANT_MUL 189097u
#define REQUANT_SH  11u
#define REQUANT_RND (1u << (REQUANT_SH - 1u))   /* 1024 */

int kernel_main(uint32_t logits_base, uint32_t rowmax_base, uint32_t rowrecip_base,
                uint32_t rows, uint32_t arg4, uint32_t arg5) {
    (void)arg4;
    (void)arg5;

    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t num_warps = gpu_num_warps();

    /* row = warp_id, warp_id + num_warps, ... — a uniform (warp_id + uniform
     * loop bound) stride, so the divergence pass prunes this branch. */
    for (uint32_t row = warp; row < rows; row += num_warps) {
        const int32_t row_max = (int32_t)gpu_load_u32(rowmax_base + row * 4u);
        const uint32_t packed = gpu_load_u32(rowrecip_base + row * 4u);   /* es<<16 | mant */

        const int32_t logit =
            (int32_t)(*(volatile int8_t*)(uintptr_t)(logits_base + row * ROW_COLS + lane));
        const int32_t delta = row_max - logit;      /* >= 0 */
        uint32_t u = ((uint32_t)delta * REQUANT_MUL + REQUANT_RND) >> REQUANT_SH;
        if (u > 65535u) {
            u = 65535u;
        }
        const uint32_t e = gpu_exp2neg(u);          /* Q0.16 */

        const uint32_t es = packed >> 16;
        const uint32_t mant = packed & 0xFFFFu;
        const uint32_t prod = e * mant;             /* < 2^32 */
        /* Overflow-free round-to-nearest: bit-identical to
         * (prod + (1<<es)) >> (es+1) wherever that doesn't wrap u32. */
        const uint32_t p_q15 = ((prod >> es) + 1u) >> 1u;
        gpu_store_u32(OUTPUT_BASE + (row * ROW_COLS + lane) * 4u, p_q15);
    }

    return 0;
}
