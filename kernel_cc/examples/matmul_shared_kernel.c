/* ============================================================================
 * matmul_shared_kernel.c — C port of tests/matmul_shared/matmul_shared_kernel.S
 * (kernel_cc frontend). Tensor-core matmul: C[M x N] = A[M x K] . B[K x N],
 * all row-major INT8, INT32 accumulate, via the weight-stationary 16x16
 * systolic array. See matmul_shared_kernel.S's header comment for the full
 * per-warp-ownership / LO-HI-super-tile / TWAIT design rationale (this is a
 * line-for-line port).
 *
 * TMEM rows are immediate-only (gpu.h hardware-truth 4), so the per-warp
 * output-row base can't be computed from gpu_warp_id() at runtime: this
 * kernel branches ONCE on warp_id into 8 otherwise-identical bodies, each
 * invoking the always_inline MM_BODY() helper with a literal `trow` argument
 * baked per case (inter-warp divergence is allowed; the body itself stays
 * warp-uniform). See resources/kernel_cc_programming_model.md.
 * ============================================================================ */
#include "gpu.h"

/* Stage a 16x16 row-major INT8 tile from global (row stride `stride` bytes)
 * into a contiguous 256 B SMEM tile at `dst`. `row0`/`col0` are the tile's
 * origin (element indices; 1 byte/element so also byte offsets). `lane_hi2` =
 * lane_id>>2 (0..7), `bir` = (lane_id&3)*4. Mirrors STAGE_TILE in
 * matmul_shared_kernel.S exactly. */
GPU_INLINE void stage_tile(uint32_t dst, uint32_t src, uint32_t stride,
                           uint32_t row0, uint32_t col0, uint32_t lane_hi2,
                           uint32_t bir) {
    const uint32_t tile_origin = src + row0 * stride + col0;
    const uint32_t half0_global = tile_origin + lane_hi2 * stride + bir;
    const uint32_t half0_smem = dst + (lane_hi2 << 4) + bir;
    gpu_shst(gpu_load_u32(half0_global), half0_smem, 0);
    const uint32_t half1_global = half0_global + (stride << 3);
    gpu_shst(gpu_load_u32(half1_global), half0_smem, 128);
}

/* Zero all 16 TMEM rows of the super-tile at TROW, and read+store all 16 rows
 * back out. Manually unrolled (NOT a C for-loop over the row offset): `row`
 * must be a literal at each individual gpu_tmemz/gpu_tmemrd call site (gpu.h
 * hardware-truth 4) -- a loop-carried offset added to TROW would need the
 * compiler to fully unroll the loop before the "i" asm constraint is checked,
 * which is not guaranteed at any optimization level. A flat sequence of
 * TROW+<literal> expressions, by contrast, is an ordinary compile-time
 * constant expression once TROW itself is inlined to a literal (no unrolling
 * required) -- exactly mirroring the 16 explicit TMEMZ/TMEMRD lines in
 * matmul_shared_kernel.S. */
#define MM_TMEMZ_ALL16(TROW) do {                                             \
    gpu_tmemz((TROW)+0);  gpu_tmemz((TROW)+1);  gpu_tmemz((TROW)+2);          \
    gpu_tmemz((TROW)+3);  gpu_tmemz((TROW)+4);  gpu_tmemz((TROW)+5);          \
    gpu_tmemz((TROW)+6);  gpu_tmemz((TROW)+7);  gpu_tmemz((TROW)+8);          \
    gpu_tmemz((TROW)+9);  gpu_tmemz((TROW)+10); gpu_tmemz((TROW)+11);         \
    gpu_tmemz((TROW)+12); gpu_tmemz((TROW)+13); gpu_tmemz((TROW)+14);         \
    gpu_tmemz((TROW)+15);                                                     \
} while (0)

#define MM_EPILOG_ALL16(TROW, C_PTR, C_STRIDE) do {                           \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+0));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+1));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+2));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+3));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+4));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+5));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+6));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+7));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+8));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+9));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+10)); (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+11)); (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+12)); (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+13)); (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+14)); (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+15));                            \
} while (0)

/* Per-warp compute body. `trow` = warp*16 -- both the TMEM row base and the
 * initial M-row (both use a 16-row unit, so the same literal serves both). */
GPU_INLINE void mm_body(uint32_t a_base, uint32_t b_base, uint32_t c_base,
                        uint32_t m, uint32_t n, uint32_t k,
                        uint32_t lane, uint32_t stride_m, uint32_t a_smem,
                        uint32_t blo_smem, uint32_t bhi_smem,
                        uint32_t lane_hi2, uint32_t bir, uint32_t c_row_stride,
                        int trow) {
    for (uint32_t m_row = (uint32_t)trow; m_row < m; m_row += stride_m) {
        for (uint32_t n_col = 0u; n_col < n; n_col += 32u) {
            MM_TMEMZ_ALL16(trow);

            for (uint32_t kt = 0u; kt < k; kt += 16u) {
                gpu_twait(); /* drain before restaging (no-op if idle) */

                stage_tile(a_smem, a_base, k, m_row, kt, lane_hi2, bir);
                stage_tile(blo_smem, b_base, n, kt, n_col, lane_hi2, bir);
                stage_tile(bhi_smem, b_base, n, kt, n_col + 16u, lane_hi2, bir);

                gpu_tmma_lo(a_smem, blo_smem, trow);
                gpu_tmma_hi(a_smem, bhi_smem, trow);
            }

            uint32_t c_ptr = c_base + (m_row * n + n_col + lane) * 4u;
            MM_EPILOG_ALL16(trow, c_ptr, c_row_stride);
        }
    }
}

int kernel_main(uint32_t a_base, uint32_t b_base, uint32_t c_base,
                uint32_t m, uint32_t n, uint32_t k) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t num_warps = gpu_num_warps();

    const uint32_t stride_m = num_warps << 4;          /* num_warps*16 */
    const uint32_t warp_smem_base = warp << 11;         /* warp*2048 */
    const uint32_t a_smem = warp_smem_base;
    const uint32_t blo_smem = warp_smem_base + 256u;
    const uint32_t bhi_smem = warp_smem_base + 512u;
    const uint32_t lane_hi2 = lane >> 2;
    const uint32_t bir = (lane & 3u) << 2;
    const uint32_t c_row_stride = n << 2;

#define MM_CASE(TROW)                                                         \
    mm_body(a_base, b_base, c_base, m, n, k, lane, stride_m, a_smem,          \
            blo_smem, bhi_smem, lane_hi2, bir, c_row_stride, (TROW))

    switch (warp) {
        case 0: MM_CASE(0);   break;
        case 1: MM_CASE(16);  break;
        case 2: MM_CASE(32);  break;
        case 3: MM_CASE(48);  break;
        case 4: MM_CASE(64);  break;
        case 5: MM_CASE(80);  break;
        case 6: MM_CASE(96);  break;
        case 7: MM_CASE(112); break;
        default: break;
    }
#undef MM_CASE

    return 0;
}
