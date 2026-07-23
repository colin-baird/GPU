/* ============================================================================
 * smoke_consumer_kernel.c — Phase-1 multi-launch plumbing fixture (NOT a
 * benchmark kernel; lives with the bench, not in kernel_cc/examples/), per
 * project-plans/precious-tumbling-melody.md § Phase 1.
 *
 * A DIFFERENT ELF from the producer, run as the second step of the launch
 * sequence against the SAME persistent FlatMemory. Each lane reads back the
 * producer's two pattern words, VERIFIES them in-kernel, writes a transformed
 * pattern plus a per-warp completion flag, and stamps a per-lane verification
 * status word (0 == pass) that the host asserts on.
 *
 * WHY VERIFICATION IS SURFACED RATHER THAN A gpu_panic():
 *   1. gpu_panic() is `ebreak`, a NORETURN op. The divergence instrumentation
 *      pass (tools/divergence_pass.py) only leaves a conditional branch to a
 *      noreturn block uninstrumented when it proves the branch WARP-UNIFORM, and
 *      every memory load taints — a per-lane readback is lane-varying by
 *      construction. So "panic on a per-lane data mismatch" cannot even compile.
 *   2. Even a warp-uniform gpu_panic() is unsafe in a kernel that also returns
 *      normally: the compiler emits the ebreak block right after the function's
 *      `ret`, and the timing model speculatively fetches/decodes it in the ret's
 *      branch shadow at low warp counts, spuriously panicking (see the bench's
 *      panic fixture and the Phase-1 report). No production kernel uses
 *      gpu_panic() for this reason.
 * The consumer therefore verifies branchlessly and stamps a per-lane status word
 * (0 == pass) for the host to check; gpu_panic() itself is exercised separately
 * by gpt2_smoke_panic_kernel.c (an unconditional entry-point panic).
 *
 * Args: arg0 = producer_base, arg1 = seed, arg2 = consumer_base. arg3..arg5
 * unused. Control flow is warp-uniform except the guarded per-warp flag write.
 * ============================================================================ */
#include "gpu.h"
#include "gpt2_layout.h"

int kernel_main(uint32_t producer_base, uint32_t seed, uint32_t consumer_base,
                uint32_t arg3, uint32_t arg4, uint32_t arg5) {
    (void)arg3;
    (void)arg4;
    (void)arg5;

    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t total = gpu_num_warps() * 32u;
    const uint32_t gid = warp * 32u + lane;

    const uint32_t pattern = gpt2_smoke_pattern(seed, warp, lane);

    /* Branchless per-lane verification of region A (raw) and region B (inverted);
     * `bad` is 0 iff both readbacks match. No control-flow divergence. */
    uint32_t bad = 0u;
    bad |= (uint32_t)(gpu_load_u32(producer_base + gid * 4u) != pattern);
    bad |= (uint32_t)(gpu_load_u32(producer_base + (total + gid) * 4u) != (pattern ^ 0xFFFFFFFFu));

    /* Surface the per-lane verdict (0 == pass) and the transformed pattern under
     * fully uniform control flow. */
    gpu_store_u32(GPT2_SMOKE_STATUS_BASE + gid * 4u,
                  gpu_select(bad, GPT2_SMOKE_STATUS_BAD | gid, 0u));
    gpu_store_u32(consumer_base + gid * 4u, gpt2_smoke_transform(pattern, seed));

    /* All-resident-warp barrier on a uniform path (second ELF exercising the
     * same barrier re-init across the launch sequence). */
    __syncthreads();

    /* Per-warp completion flag: lane 0 of each warp stamps a magic word carrying
     * its warp id. `lane == 0` is a divergent-but-RECONVERGING branch, which the
     * pass instruments normally (both paths reach the return). */
    if (lane == 0u) {
        gpu_store_u32(consumer_base + (total + warp) * 4u, GPT2_SMOKE_FLAG_MAGIC | warp);
    }
    return 0;
}
