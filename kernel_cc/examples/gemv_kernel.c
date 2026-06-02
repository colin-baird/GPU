/* ============================================================================
 * gemv_kernel.c — C port of tests/gemv/gemv_kernel.S (kernel_cc frontend demo).
 *
 * INT8 matrix x INT8 vector -> INT32, one output row per (warp,lane). Each lane
 * owns row = warp_id*32 + lane_id and reduces all 256 columns via VDOT8 (4 INT8
 * MACs/instruction). The matrix is lane-major tiled so the 32 lanes of a warp
 * read 4-byte-adjacent words that fall in one 128-byte cache line (coalesced);
 * the vector load is a broadcast.
 *
 * This is the gemv parity reference for the kernel_cc layer. The inner loop uses
 * the latency-hiding idiom the separate accumulator file is built for — two
 * independent accumulator chains, unrolled by 2, with all four loads issued
 * before the consumers — which lands within a few percent of the hand-written
 * assembly. See resources/kernel_cc_programming_model.md.
 * ============================================================================ */
#include "gpu.h"

#define GEMV_COLS        256u
#define GEMV_PACKED_COLS (GEMV_COLS / 4u)                          /* 64 packed words */
#define LANES_PER_WARP   32u
#define TILE_STRIDE      (GEMV_PACKED_COLS * LANES_PER_WARP * 4u)  /* per-warp tile = 8192 B */
#define CHUNK_STRIDE     (LANES_PER_WARP * 4u)                     /* next column chunk = 128 B */

int kernel_main(uint32_t mat_base, uint32_t vec_base, uint32_t out_base,
                uint32_t rows, uint32_t arg4, uint32_t arg5) {
    (void)arg4;
    (void)arg5;

    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t row = warp * LANES_PER_WARP + lane;

    /* Warp-uniform guard: the bench sets rows = num_warps*32, so every lane is in
       range and no lane diverges. (Kept to mirror the assembly kernel exactly.) */
    if (row >= rows) {
        return 0;
    }

    uint32_t mptr = mat_base + warp * TILE_STRIDE + lane * 4u;     /* coalesced per-lane tile ptr */
    uint32_t vptr = vec_base;                                      /* broadcast vector ptr        */

    /* Two independent accumulator chains, unrolled by 2. All four loads are
       issued before the two VDOT8s, so the memory requests go in flight ahead of
       their consumers (the SM issues in program order). The two accumulators form
       two independent VDOT8 chains, so neither stalls on the other's 3-cycle
       accumulate latency. */
    gpu_acc_zero(0);
    gpu_acc_zero(1);
    for (uint32_t c = 0; c < GEMV_PACKED_COLS; c += 2u) {
        const uint32_t a0 = gpu_load_u32(mptr);
        const uint32_t b0 = gpu_load_u32(vptr);
        const uint32_t a1 = gpu_load_u32(mptr + CHUNK_STRIDE);
        const uint32_t b1 = gpu_load_u32(vptr + 4u);
        vdot8(0, a0, b0);                                          /* acc[0] += dot8 (even chunk) */
        vdot8(1, a1, b1);                                          /* acc[1] += dot8 (odd chunk)  */
        mptr += 2u * CHUNK_STRIDE;
        vptr += 8u;
    }

    const uint32_t sum = gpu_a2g(0) + gpu_a2g(1);
    gpu_store_u32(out_base + row * 4u, sum);
    return 0;
}
