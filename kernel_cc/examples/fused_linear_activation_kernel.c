/* ============================================================================
 * fused_linear_activation_kernel.c — C port of
 * tests/fused_linear_activation/fused_linear_activation_kernel.S (kernel_cc
 * frontend).
 *
 * Tensor-core fused linear + activation:
 *   out[row] = SiLU_table(sum_k input[k] * weight[row][k])
 * via the weight-stationary 16x16 systolic array (TMMA), then an SFU SiLU
 * epilog. Each warp produces 32 outputs (one LO/HI TMEM row pair) reducing
 * K=128 in eight 16-wide tiles. The linear part follows gemv_kernel.c's A/B
 * tile mapping exactly (K=128 instead of K=256); see gemv_kernel.S /
 * fused_linear_activation_kernel.S for the full derivation.
 *
 * Epilog (bit-exact with the .S and the bench reference): TMEMRD yields the 32
 * INT32 linear accumulators (lane c = output col c); each lane requants to
 * S Q4.11 (accum << 1), evaluates SiLU in one SFU op (FID 4, spec sec 2.3),
 * then requants the Q4.11 result down to an int8-grade activation (>> 5).
 *
 * TMEM rows are immediate-only (gpu.h hardware-truth 4): the per-warp output
 * row is baked per switch(warp_id) case, exactly as in gemv_kernel.c.
 *
 * STAGING STAYS SIMT — DELIBERATE, MEASURED. Same two reasons as gemv_kernel.c
 * (see its header for the derivation): the A tile is a computed mostly-zero
 * broadcast, and the pre-tiled weight blob forces the copy-engine descriptor
 * for the B pair to {R=32, L=16, S=16, TILE}, the format's worst case. The
 * converted build measured 3,802 -> 5,863 cycles (+54%) with 266 -> 2,057
 * external reads and was reverted (project-plans/swiftly-ferrying-osprey.md
 * Phase 5).
 * ============================================================================ */
#include "gpu.h"

#define FLA_K       128u
#define K_TILES     (FLA_K / 16u)   /* 8 reduction tiles */

/* Requant shifts + SFU function ID — MUST match
 * fused_linear_activation_kernel.S and the bench reference exactly. */
#define ACCUM_TO_Q411_SHIFT 1
#define Q411_TO_INT8_SHIFT  5

/* Stage the mostly-zero A (input) tile for k-tile `kt` (0..K_TILES-1): row 0
 * holds input[kt*16..kt*16+16), all other rows are zero. Branchless mask on
 * lane_hi2, mirroring GEMV_STAGE_A. NOTE the intra-tile XOR row swizzle
 * (gpu_tile_swz, spec 2.2) is the IDENTITY here: a_smem = warp*2048 gives
 * T = 0, so the plain row-major addresses below are already swizzled. */
GPU_INLINE void fla_stage_a(uint32_t dst, uint32_t xbase, uint32_t kt,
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
 * B_lo tiles for this warp start at weights_base + row*256 (= trow*32*K_TILES
 * for K_TILES=8, matching the host's tile-index formula). */
GPU_INLINE void fla_body(uint32_t weights_base, uint32_t input_base,
                         uint32_t out_base, uint32_t lane_hi2, uint32_t bir,
                         uint32_t lane4, uint32_t a_smem, uint32_t blo_smem,
                         uint32_t bhi_smem, int row) {
    uint32_t b_lo_ptr = weights_base + (uint32_t)row * 256u;

    gpu_tmemz(row);
    for (uint32_t kt = 0u; kt < K_TILES; ++kt) {
        gpu_twait(); /* drain before restaging (no-op if idle) */

        fla_stage_a(a_smem, input_base, kt, lane_hi2, bir);
        copy_tile256(blo_smem, b_lo_ptr, lane4);
        copy_tile256(bhi_smem, b_lo_ptr + 256u, lane4);

        gpu_tmma_lo(a_smem, blo_smem, row);
        gpu_tmma_hi(a_smem, bhi_smem, row);

        b_lo_ptr += 512u;
    }

    /* SFU SiLU epilog — bit-exact with the .S: requant INT32 accum -> S Q4.11,
     * one SILU op, requant Q4.11 -> int8-grade activation. Opens with the
     * SOFTWARE READBACK DRAIN (gpu.h hardware-truth 3a): the last k-tile's
     * TMMA pair is still in flight here, and reading a TMEM row a same-warp
     * tensor op has not yet retired is UNPREDICTABLE. */
    gpu_twait();
    const uint32_t acc = gpu_tmemrd(row);
    const int32_t x_q411 = (int32_t)acc << ACCUM_TO_Q411_SHIFT;
    const uint32_t silu = gpu_silu((uint32_t)x_q411);
    const int32_t act = (int32_t)silu >> Q411_TO_INT8_SHIFT;
    gpu_store_u32(out_base + (uint32_t)row * 8u + lane4, (uint32_t)act);
}

int kernel_main(uint32_t input_base, uint32_t weights_base, uint32_t out_base,
                uint32_t output_count, uint32_t arg4, uint32_t arg5) {
    (void)arg4;
    (void)arg5;
    (void)output_count; /* every resident warp owns exactly one 32-output band */

    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();

    const uint32_t warp_smem_base = warp << 11;      /* warp*2048 */
    const uint32_t a_smem = warp_smem_base;
    const uint32_t blo_smem = warp_smem_base + 256u;
    const uint32_t bhi_smem = warp_smem_base + 512u;
    const uint32_t lane_hi2 = lane >> 2;
    const uint32_t bir = (lane & 3u) << 2;
    const uint32_t lane4 = lane << 2;

#define FLA_CASE(ROW)                                                          \
    fla_body(weights_base, input_base, out_base, lane_hi2, bir, lane4,         \
             a_smem, blo_smem, bhi_smem, (ROW))

    switch (warp) {
        case 0: FLA_CASE(0);   break;
        case 1: FLA_CASE(16);  break;
        case 2: FLA_CASE(32);  break;
        case 3: FLA_CASE(48);  break;
        case 4: FLA_CASE(64);  break;
        case 5: FLA_CASE(80);  break;
        case 6: FLA_CASE(96);  break;
        case 7: FLA_CASE(112); break;
        default: break;
    }
#undef FLA_CASE

    return 0;
}
