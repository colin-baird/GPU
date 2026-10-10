/* ============================================================================
 * multi_sm_partition.c — the multi-SM bring-up kernel (spec §6.4 sm_id /
 * num_sms, the launch-boundary memory model).
 *
 * Every SM runs this one broadcast image and partitions a row-parallel job by
 * its sm_id strap: SM s owns rows [s*R/n, (s+1)*R/n) of an R-row block (one
 * row = 32 words = 128 B), warp-strided within the SM. Per owned row the warp
 *   1. stages the row of input A into its private SMEM slot through the async
 *      copy engine (gpu_cp_async + gpu_cp_wait — engine traffic on the SM's
 *      external port),
 *   2. barriers (uniform: every resident warp runs the same trip count),
 *   3. combines the staged words with a directly loaded row of input B (LSU /
 *      L1 traffic) and stores the result to the row's slot in OUT.
 * Lane 0 of every warp then writes one CSR-witness word so a machine whose
 * straps read wrong is visible independently of the partition arithmetic.
 *
 * MEMORY-MODEL DISCIPLINE (the §5.4 multi-SM rules, and exactly the
 * conditions under which the perf_sim backend's sequential per-SM slices
 * equal the concurrent machine): A and B are read-only for the whole launch,
 * OUT rows are disjoint per SM by the row partition, the witness words are
 * disjoint per (sm, warp), and there are no writable globals.
 *
 * CONTRACT: rows % (num_sms * num_warps) == 0 (uniform barrier counts), and
 * num_sms * num_warps <= 64 (the linker template's stack-arena sizing for the
 * SM-global warp index).
 *
 * Kernel arguments (x1..x6):
 *   a0 = input A base  (R rows x 128 B, host-seeded, read-only)
 *   a1 = input B base  (R rows x 128 B, host-seeded, read-only)
 *   a2 = OUT base      (R rows x 128 B, then num_sms*num_warps witness words)
 *   a3 = R, the total row count
 * ========================================================================== */

#include "gpu.h"

int kernel_main(uint32_t a_base, uint32_t b_base, uint32_t out_base,
                uint32_t rows, uint32_t arg4, uint32_t arg5) {
    (void)arg4;
    (void)arg5;

    const uint32_t lane = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t sm = gpu_sm_id();
    const uint32_t nsms = gpu_num_sms();

    const uint32_t rows_per_sm = rows / nsms;
    const uint32_t row_lo = sm * rows_per_sm;

    /* One 128 B staging slot per warp; rows land linearly. */
    const uint32_t smem_slot = warp * 128u;
    gpu_cp_shape(128u, GPU_CP_SHAPE_PACK(1u, 128u, GPU_CP_MODE_LINEAR));

    for (uint32_t r = warp; r < rows_per_sm; r += nw) {
        const uint32_t row = row_lo + r;

        gpu_cp_async(a_base + row * 128u, smem_slot);
        gpu_cp_wait();
        __syncthreads();

        const uint32_t a_val = gpu_shld(smem_slot + lane * 4u, 0);
        const uint32_t b_val =
            *(const volatile uint32_t*)(b_base + row * 128u + lane * 4u);
        *(volatile uint32_t*)(out_base + row * 128u + lane * 4u) =
            a_val + b_val * 3u + (row << 16) + lane;

        /* The staging slot is reused next iteration; the second barrier keeps
         * every warp's reuse behind every warp's reads of this round. */
        __syncthreads();
    }

    /* CSR witness: one word per (sm, warp), written by lane 0 only (disjoint
     * addresses; no same-address store collision). */
    if (lane == 0u) {
        *(volatile uint32_t*)(out_base + rows * 128u + (sm * nw + warp) * 4u) =
            0xB0000000u | (nsms << 8) | sm;
    }
    return 0;
}
