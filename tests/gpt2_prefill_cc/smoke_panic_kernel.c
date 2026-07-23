/* ============================================================================
 * smoke_panic_kernel.c — Phase-1 plumbing fixture: an unconditional, warp-
 * uniform gpu_panic() at the kernel entry point. Used only by the bench's
 * negative sub-test to confirm the launch sequencer detects and reports a
 * panicked launch (LaunchResult::panicked) and stops the sequence.
 *
 * The ebreak sits at the ENTRY of kernel_main (the target of crt0's
 * `call kernel_main`), NOT after a `ret`, so it is reached by the normal
 * fetch/redirect flow rather than in a branch shadow — unlike a gpu_panic()
 * emitted after a function's return, which the timing model can speculatively
 * decode at low warp counts (see smoke_consumer_kernel.c and the Phase-1
 * report). This is the safe, reliable way to trigger a panic from a kernel.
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
