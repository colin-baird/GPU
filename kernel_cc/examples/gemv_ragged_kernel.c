/* ============================================================================
 * gemv_ragged_kernel.c — ragged-row GEMV, the warp-divergence demonstration
 * kernel: y[row] = sum_k W[row][k] * x[k], one row per lane, via a plain
 * lw/sw dot product (no tensor core -- the tensor path's per-warp weight-
 * stationary design does not map naturally onto an arbitrary row count; see
 * gemv_kernel.c for that port). `rows` need not be a multiple of 32: lanes
 * whose row index falls past the last real row take the classic CUDA
 * bounds-guard early return
 *
 *     uint32_t row = blockIdx.x * 32 + threadIdx.x;
 *     if (row >= rows) return 0;
 *
 * which the ORIGINAL kernel_cc uniformity contract forbade outright (the
 * guard condition derives from threadIdx.x/lane_id, so whenever `rows` is
 * not a multiple of 32 the lanes of the last warp disagree on whether to
 * take it -- a genuinely divergent branch, not a false positive). With
 * hardware divergence support (spec sec 2.6) this now just works: the
 * automatic instrumentation pass (tools/divergence_pass.py) places a SETRPC
 * before the guard branch and unifies gcc's duplicated `-O2` epilogues so
 * both the early-return path and the compute path reconverge to a full
 * active mask at the unified `ret`, before crt0's ECALL ever sees a partial
 * mask (spec sec 2.6's ECALL-needs-full-mask contract). See
 * resources/kernel_cc_programming_model.md.
 * ============================================================================ */
#include "gpu.h"

#define GEMV_K       256u
#define GEMV_K_WORDS (GEMV_K / 4u)   /* 64 packed int8x4 words per row */

int kernel_main(uint32_t mat_base, uint32_t vec_base, uint32_t out_base,
                uint32_t rows, uint32_t arg4, uint32_t arg5) {
    (void)arg4;
    (void)arg5;

    const uint32_t row = blockIdx.x * 32u + threadIdx.x;
    if (row >= rows) {
        return 0;   /* out-of-range lane: no matrix row to reduce, no store */
    }

    const uint32_t row_base = mat_base + row * GEMV_K;
    int32_t accum = 0;
    for (uint32_t w = 0; w < GEMV_K_WORDS; ++w) {
        const uint32_t a_word = gpu_load_u32(row_base + w * 4u);
        const uint32_t b_word = gpu_load_u32(vec_base + w * 4u);
        accum += gpu_unpack_i8(a_word, 0) * gpu_unpack_i8(b_word, 0);
        accum += gpu_unpack_i8(a_word, 1) * gpu_unpack_i8(b_word, 1);
        accum += gpu_unpack_i8(a_word, 2) * gpu_unpack_i8(b_word, 2);
        accum += gpu_unpack_i8(a_word, 3) * gpu_unpack_i8(b_word, 3);
    }

    gpu_store_u32(out_base + row * 4u, (uint32_t)accum);
    return 0;
}
