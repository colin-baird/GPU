/* ============================================================================
 * gemv_kernel.c — C port of tests/gemv/gemv_kernel.S (kernel_cc frontend demo).
 *
 * Tensor-core GEMV: y[row] = sum_k W[row][k] * x[k], via the weight-stationary
 * 16x16 systolic array. Each warp produces 32 output rows (one LO/HI TMEM row
 * pair) reducing K=256 in sixteen 16-wide tiles. See gemv_kernel.S's header
 * comment for the full A/B-tile derivation (this is a line-for-line port).
 *
 * TMEM rows are immediate-only (gpu.h hardware-truth 4), so the per-warp
 * output row can't be computed from gpu_warp_id() at runtime: this kernel
 * branches ONCE on warp_id into 8 otherwise-identical bodies, each invoking
 * the always_inline GEMV_BODY() helper with a literal `row` argument baked
 * per case (inter-warp divergence is allowed; the body itself stays
 * warp-uniform). See resources/kernel_cc_programming_model.md.
 *
 * STAGING STAYS SIMT — DELIBERATE, MEASURED (project-plans/
 * swiftly-ferrying-osprey.md Phase 5). Neither staging site below converts to a
 * copy-engine descriptor (spec 2.7):
 *   - The A tile is a COMPUTED operand: a 16-B broadcast into row 0 of an
 *     otherwise ZERO tile, and the engine copies bytes, it cannot write
 *     constants.
 *   - The B weight pair is a flat contiguous copy, but the blob is ALREADY
 *     pre-tiled into 256-B tiles (tests/common/weight_tile_packer.h), which
 *     forces the one descriptor that reproduces those bytes to be
 *     {R=32, L=16, S=16, TILE} -- the format's worst case on both axes at
 *     once (rows share a source line, so the engine re-reads each line 8x;
 *     and a 16-B row still costs a whole port-owned SMEM write cycle).
 *     Measured on the converted build: 6,849 -> 11,019 cycles (+61%) and
 *     524 -> 4,106 external reads, so it was reverted.
 * The "when to use which path" rule in resources/kernel_cc_programming_model.md
 * generalizes this: descriptors want a ROW-MAJOR source with L >= 128 B.
 * ============================================================================ */
#include "gpu.h"

#define GEMV_K       256u
#define K_TILES      (GEMV_K / 16u)   /* 16 reduction tiles */

/* Stage the mostly-zero A tile for k-tile `kt` (tile index, 0..K_TILES-1):
 * row 0 holds x[kt*16..kt*16+16), all other rows are zero. Branchless mask on
 * lane_hi2 (row within the current half), exactly mirroring GEMV_STAGE_A in
 * gemv_kernel.S. NOTE the intra-tile XOR row swizzle (gpu_tile_swz, spec 2.2)
 * is the IDENTITY here: a_smem = warp*2048 gives T = (a_smem>>8)&7 = 0, so the
 * plain row-major addresses below are already the swizzled ones. */
GPU_INLINE void gemv_stage_a(uint32_t dst, uint32_t xbase, uint32_t kt,
                             uint32_t lane_hi2, uint32_t bir) {
    const uint32_t raw = gpu_load_u32(xbase + (kt << 4) + bir);
    const uint32_t mask = 0u - (uint32_t)(lane_hi2 == 0u);
    const uint32_t half0_addr = dst + (lane_hi2 << 4) + bir;
    gpu_shst(raw & mask, half0_addr, 0);
    gpu_shst(0u, half0_addr, 128);
}

/* Copy a contiguous pre-packed row-major 256 B (64-word) tile from `src` to
 * `dst` via two 32-lane passes (lane l -> word l, then word l+32), applying
 * the intra-tile XOR row swizzle (gpu_tile_swz, spec 2.2) on the destination:
 * the hoisted key s permutes the row bits 6:4, so the host blob stays plainly
 * row-major and each pass still covers 32 distinct banks (degree 1). */
GPU_INLINE void copy_tile256(uint32_t dst, uint32_t src, uint32_t lane4) {
    const uint32_t s = (dst >> 4) & 0x70u;      /* tile swizzle key */
    gpu_shst(gpu_load_u32(src + lane4), (dst + lane4) ^ s, 0);
    gpu_shst(gpu_load_u32(src + lane4 + 128u), (dst + lane4) ^ s, 128);
}

/* Per-warp compute body. `row` = warp*16 (TMEM row base; only row+0 is used).
 * B_lo tiles for this warp start at b_base + row*512 (matches
 * gemv_kernel.S's trow*512 for K_TILES=16). */
GPU_INLINE void gemv_body(uint32_t b_base, uint32_t vec_base, uint32_t out_base,
                          uint32_t lane, uint32_t lane_hi2, uint32_t bir,
                          uint32_t lane4, uint32_t a_smem, uint32_t blo_smem,
                          uint32_t bhi_smem, int row) {
    uint32_t b_lo_ptr = b_base + (uint32_t)row * 512u;

    gpu_tmemz(row);
    for (uint32_t kt = 0u; kt < K_TILES; ++kt) {
        gpu_twait(); /* drain before restaging (no-op if idle) */

        gemv_stage_a(a_smem, vec_base, kt, lane_hi2, bir);
        copy_tile256(blo_smem, b_lo_ptr, lane4);
        copy_tile256(bhi_smem, b_lo_ptr + 256u, lane4);

        gpu_tmma_lo(a_smem, blo_smem, row);
        gpu_tmma_hi(a_smem, bhi_smem, row);

        b_lo_ptr += 512u;
    }

    /* SOFTWARE DRAIN before the readback (gpu.h hardware-truth 3a): the last
     * k-tile's TMMA pair is still in flight here, and TMEMRD of a row a
     * same-warp tensor op has not yet retired is UNPREDICTABLE. One drain
     * covers the whole readback sequence (a single row here). */
    gpu_twait();
    const uint32_t y = gpu_tmemrd(row);
    gpu_store_u32(out_base + (uint32_t)row * 8u + lane4, y);
    (void)lane;
}

int kernel_main(uint32_t mat_base, uint32_t vec_base, uint32_t out_base,
                uint32_t rows, uint32_t arg4, uint32_t arg5) {
    (void)arg4;
    (void)arg5;
    (void)rows; /* every resident warp always owns exactly one 32-row band */

    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();

    const uint32_t warp_smem_base = warp << 11;      /* warp*2048 */
    const uint32_t a_smem = warp_smem_base;
    const uint32_t blo_smem = warp_smem_base + 256u;
    const uint32_t bhi_smem = warp_smem_base + 512u;
    const uint32_t lane_hi2 = lane >> 2;
    const uint32_t bir = (lane & 3u) << 2;
    const uint32_t lane4 = lane << 2;

#define GEMV_CASE(ROW)                                                        \
    gemv_body(mat_base, vec_base, out_base, lane, lane_hi2, bir, lane4,       \
              a_smem, blo_smem, bhi_smem, (ROW))

    switch (warp) {
        case 0: GEMV_CASE(0);   break;
        case 1: GEMV_CASE(16);  break;
        case 2: GEMV_CASE(32);  break;
        case 3: GEMV_CASE(48);  break;
        case 4: GEMV_CASE(64);  break;
        case 5: GEMV_CASE(80);  break;
        case 6: GEMV_CASE(96);  break;
        case 7: GEMV_CASE(112); break;
        default: break;
    }
#undef GEMV_CASE

    return 0;
}
