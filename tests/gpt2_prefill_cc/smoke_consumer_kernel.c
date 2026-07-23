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
 * WHY THE PER-LANE VERIFICATION IS SURFACED RATHER THAN A gpu_panic():
 *   gpu_panic() is `ebreak`, a NORETURN op. The divergence instrumentation pass
 *   (tools/divergence_pass.py) only leaves a conditional branch to a noreturn
 *   block uninstrumented when it proves the branch WARP-UNIFORM, and every
 *   memory load taints — a per-lane readback is lane-varying by construction.
 *   So "panic on a per-lane data mismatch" cannot even compile. The per-lane
 *   verdict is therefore stamped branchlessly into a status word (0 == pass).
 *
 * The kernel ALSO carries a warp-uniform launch-integrity gate that DOES use
 * gpu_panic() (see the null-base check below). This exercises the fault-
 * registration contract (spec §4.8): the compiler outlines the noreturn ebreak
 * block after kernel_main's `ret`, so on a well-formed launch it sits in the
 * ret's branch shadow and is fetched speculatively — but fault registration is
 * at ISSUE, behind the branch-shadow gate, so the redirect flush discards it
 * with no spurious panic at any warp count. (A prior kernel-side workaround
 * banned this placement while a wrong-path EBREAK latched a spurious panic at
 * 1–6 warps; that defect is fixed, so the natural gpu_panic() gate is restored.)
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

    // Warp-uniform launch-integrity gate. producer_base and consumer_base are
    // kernel arguments — identical across all lanes — so this branch is
    // warp-uniform and the divergence pass leaves it uninstrumented; gpu_panic()
    // (NORETURN) is outlined after the function's `ret`. On a well-formed launch
    // (non-null bases) the guard is never taken and the outlined ebreak lands in
    // the ret's branch shadow: with fault registration at ISSUE (spec §4.8) it
    // is fetched speculatively but flushed, never latching a panic, at any warp
    // count. Only a genuinely corrupt (null-base) launch panics here.
    if (producer_base == 0u || consumer_base == 0u) {
        gpu_panic();
    }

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
