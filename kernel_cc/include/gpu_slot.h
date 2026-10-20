/* ============================================================================
 * gpu_slot.h — the SLOT-ROUND argument word (spec 6.8 multi-SM launches).
 *
 * Dual-language (gnu11 kernels, gnu++17 host benches), so the host that builds
 * a round and the kernel that decodes it share one definition. The kernel-side
 * decoders (gpu_slot_count / gpu_slot_n / gpu_slot_offset / gpu_slot_idle)
 * live in gpu.h, next to the identity CSRs they read.
 *
 * A slot round is a launch in which SM s runs the whole problem on its OWN
 * buffer set, slot s of n, every buffer base advanced by s << sh. The host
 * lays the n slots out at a power-of-two stride (1 << sh) and passes slot 0's
 * bases; the round rides in the high half of one of the kernel's 16-bit count
 * arguments:
 *     word = count | sh << GPU_SLOT_SH_LSB | n << GPU_SLOT_N_LSB
 * n == 0 (the high half clear) is an ordinary launch.
 * ============================================================================ */
#ifndef GPU_SLOT_H
#define GPU_SLOT_H

#define GPU_SLOT_COUNT_MASK 0xFFFFu
#define GPU_SLOT_SH_LSB     16
#define GPU_SLOT_SH_MASK    31u
#define GPU_SLOT_N_LSB      24
#define GPU_SLOT_WORD(count, sh, n)                                        \
    ((unsigned)(count) | ((unsigned)(sh) << GPU_SLOT_SH_LSB) |             \
     ((unsigned)(n) << GPU_SLOT_N_LSB))

#endif /* GPU_SLOT_H */
