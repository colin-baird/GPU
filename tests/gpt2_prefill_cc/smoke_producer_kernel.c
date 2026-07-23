/* ============================================================================
 * smoke_producer_kernel.c — Phase-1 multi-launch plumbing fixture (NOT a
 * benchmark kernel; lives with the bench, not in kernel_cc/examples/), per
 * project-plans/precious-tumbling-melody.md § Phase 1.
 *
 * Every lane of every resident warp writes a distinctive pattern word derived
 * from (arg0 base, warp id, lane id, arg1 seed) to global memory in the scratch
 * region, then crosses one __syncthreads() (all-resident-warp BARRIER — this is
 * what exercises barrier re-initialisation across sequential launches) and
 * writes the bitwise-inverted pattern to a second region. The consumer ELF
 * reads both regions back and verifies them.
 *
 * Args: arg0 = producer_base (scratch), arg1 = seed. arg2..arg5 unused.
 * Control flow is fully warp-uniform: total = num_warps*32 lanes, every lane
 * valid, no divergent branch, barrier on a uniform path (residual-uniformity
 * contract, resources/kernel_cc_programming_model.md).
 * ============================================================================ */
#include "gpu.h"
#include "gpt2_layout.h"

int kernel_main(uint32_t producer_base, uint32_t seed,
                uint32_t arg2, uint32_t arg3, uint32_t arg4, uint32_t arg5) {
    (void)arg2;
    (void)arg3;
    (void)arg4;
    (void)arg5;

    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t total = gpu_num_warps() * 32u;
    const uint32_t gid = warp * 32u + lane;

    const uint32_t pattern = gpt2_smoke_pattern(seed, warp, lane);

    /* Region A: the raw pattern, one word per global thread. */
    gpu_store_u32(producer_base + gid * 4u, pattern);

    /* All-resident-warp barrier on a uniform path. Its purpose here is to prove
     * the barrier re-initialises cleanly on every launch of the sequence. */
    __syncthreads();

    /* Region B (immediately above region A): the inverted pattern, written
     * after the barrier so the consumer can confirm post-barrier progress. */
    gpu_store_u32(producer_base + (total + gid) * 4u, pattern ^ 0xFFFFFFFFu);
    return 0;
}
