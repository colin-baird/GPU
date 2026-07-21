/* ============================================================================
 * layernorm_lite_kernel.c — RMS-normalize-style kernel (kernel_cc frontend),
 * the C port of tests/layernorm_lite/layernorm_lite_kernel.S. One row per lane
 * (row = warp_id*32 + lane_id) over a transposed (column-major) VECTOR_LEN=64
 * input: element[row][col] lives at input_base + col*stride + row, stride =
 * rows, so a warp's 32 lanes read 32 consecutive bytes (fully coalesced).
 *
 *   ssq   = sum_col x^2                          (INT32)
 *   ssq   = max(ssq, 1)                          (RSQRT's u32 input needs >= 1)
 *   r     = RSQRT(ssq)                           (Q0.31)
 *   y     = (x * r) >> OUTPUT_SHIFT              (mul low 32, arithmetic shift)
 *
 * The `row >= rows` bounds guard is the classic CUDA divergent early return
 * (derives from lane_id); the divergence pass instruments it. In this bench
 * `rows` is always a multiple of the 32-lane warp width, so the guard resolves
 * uniformly not-taken at runtime and no lane actually diverges — but the port
 * mirrors the .S guard, and an arbitrary `rows` would diverge correctly.
 * ============================================================================ */
#include "gpu.h"

#define VECTOR_LEN   64u
#define OUTPUT_SHIFT 22u

int kernel_main(uint32_t input_base, uint32_t output_base, uint32_t rows,
                uint32_t arg3, uint32_t arg4, uint32_t arg5) {
    (void)arg3;
    (void)arg4;
    (void)arg5;

    const uint32_t row = gpu_warp_id() * 32u + gpu_lane_id();
    if (row >= rows) {
        return 0;   /* out-of-range lane: no row to normalize, no store */
    }

    const uint32_t stride = rows;   /* transposed layout: consecutive cols are `rows` apart */

    uint32_t sumsq = 0u;
    for (uint32_t i = 0u; i < VECTOR_LEN; ++i) {
        const int32_t x =
            (int32_t)(*(volatile int8_t*)(uintptr_t)(input_base + i * stride + row));
        sumsq += (uint32_t)(x * x);
    }

    /* RSQRT's U32 input contract requires ssq >= 1; guard the degenerate row. */
    if (sumsq == 0u) {
        sumsq = 1u;
    }
    const uint32_t r = gpu_rsqrt(sumsq);   /* Q0.31 = 2^31 / sqrt(ssq) */

    for (uint32_t i = 0u; i < VECTOR_LEN; ++i) {
        const int32_t x =
            (int32_t)(*(volatile int8_t*)(uintptr_t)(input_base + i * stride + row));
        const int32_t prod = (int32_t)((uint32_t)x * r);   /* x * r, low 32 bits */
        const int32_t y = prod >> OUTPUT_SHIFT;            /* arithmetic shift */
        *(volatile int8_t*)(uintptr_t)(output_base + i * stride + row) = (int8_t)y;
    }

    return 0;
}
