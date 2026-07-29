/* ============================================================================
 * resid_add16_kernel.c — int16 static residual carry add (kernel_cc frontend),
 * Phase 3 of project-plans/precious-tumbling-melody.md. Bit-identical to the
 * `static16` branch of tools/gpt2_model.py `fixed_forward`'s `resid_add`
 * (`_resid_manifest` static16 semantics):
 *
 *     acc   = sra_round( (int64)h*M16h, s16 ) + sra_round( (int64)delta*M16a,
 *             s16 )                            (two rescales shifted SEPARATELY,
 *                                               then summed in int32)
 *     out16 = sat16( acc )                     (np.clip(-32767, 32767))
 *
 * h int16 carry + int8 delta -> int16 next carry. See resid_add16_params.h for
 * the full contract, args, and the [T][768] shape (T is a RUNTIME value packed
 * into the high half of arg5, so one ELF per width serves every row count).
 *
 * Elementwise, no cross-lane reduction -> NO __syncthreads(). ONE row per warp
 * per wave over a FIXED num_waves = ceil(rows / num_warps) (uniform); each active
 * lane owns col = lane + 32*j (24 chunks). The `row < rows` guard derives from
 * warp_id + a uniform bound (pruned); the shift s16 arrives in a kernel ARG
 * (a5, seeded warp-uniform) so its 64-bit variable-shift lowering prunes ->
 * runtime divergence 0.
 * ============================================================================ */
#include "gpu.h"
#include "resid_add16_params.h"

/* Round-to-nearest arithmetic right shift by a runtime k >= 1 (mirrors
 * gpt2_model.py sra_round for k>0; s16 is always >= 1). */
static inline int32_t ra_sra_round64(int64_t v, uint32_t k) {
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* Saturating clamp to [-32767, 32767], branchless (matches np.clip on per-lane
 * data — an if-clamp would split the active mask at runtime). */
static inline int32_t ra_sat16(int32_t v) {
    const int32_t hi = (int32_t)gpu_select((uint32_t)(v > RA_SAT16),
                                           (uint32_t)RA_SAT16, (uint32_t)v);
    return (int32_t)gpu_select((uint32_t)(hi < -RA_SAT16),
                               (uint32_t)(-RA_SAT16), (uint32_t)hi);
}

int kernel_main(uint32_t h_base, uint32_t delta_base, uint32_t out_base,
                uint32_t m16h, uint32_t m16a, uint32_t s16_rows) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t num_warps = gpu_num_warps();
    const int32_t mh = (int32_t)m16h;
    const int32_t ma = (int32_t)m16a;

    /* Unpack arg5: shift in the low half, row count in the high half. Both
     * fields are warp-uniform (a0-a5 are seeded uniform). */
    const uint32_t s16 = s16_rows & RA_SHIFT_MASK;
    const uint32_t rows = s16_rows >> RA_ROWS_LSB;

    /* rows <= num_warps skips the iterative DIVIDE (see layernorm_full). */
    const uint32_t num_waves =
        (rows <= num_warps) ? 1u : ((rows + num_warps - 1u) / num_warps);
    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t row = wave * num_warps + warp;   /* uniform across lanes */
        if (row < rows) {
            const uint32_t rbase = row * RA_COLS;
            for (uint32_t j = 0u; j < RA_CHUNKS; ++j) {
                const uint32_t col = lane + RA_LANES * j;
                const int32_t h =
                    *(volatile int16_t*)(uintptr_t)(h_base + (rbase + col) * 2u);
                const int32_t d =
                    *(volatile int8_t*)(uintptr_t)(delta_base + rbase + col);
                const int32_t acc =
                    ra_sra_round64((int64_t)h * (int64_t)mh, s16) +
                    ra_sra_round64((int64_t)d * (int64_t)ma, s16);
                *(volatile int16_t*)(uintptr_t)(out_base + (rbase + col) * 2u) =
                    (int16_t)ra_sat16(acc);
            }
        }
    }
    return 0;
}
