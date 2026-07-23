/* ============================================================================
 * smoke_panic_kernel.c — Phase-1 plumbing fixture: an unconditional, warp-
 * uniform gpu_panic() at the kernel entry point. Used only by the bench's
 * negative sub-test to confirm the launch sequencer detects and reports a
 * panicked launch (LaunchResult::panicked) and stops the sequence.
 *
 * An unconditional gpu_panic() at the ENTRY of kernel_main: the fault is on the
 * committed (non-speculative) path and registers at ISSUE (spec §4.8), so the
 * panic fires deterministically at every warp count. (A gpu_panic() in a
 * ret-shadow position is now equally safe — the wrong-path EBREAK defect it
 * used to trip is fixed; the consumer kernel exercises that placement.)
 * ============================================================================ */
#include "gpu.h"

int kernel_main(uint32_t arg0, uint32_t arg1, uint32_t arg2,
                uint32_t arg3, uint32_t arg4, uint32_t arg5) {
    (void)arg0;
    (void)arg1;
    (void)arg2;
    (void)arg3;
    (void)arg4;
    (void)arg5;
    gpu_panic();
}
