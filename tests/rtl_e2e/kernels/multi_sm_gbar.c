/* ============================================================================
 * multi_sm_gbar.c — the GBARRIER bring-up kernel (spec §2.5, §4.9.1, §6.8):
 * three epochs separated by two grid barriers, with every epoch after the
 * first reading data ANOTHER SM wrote in the epoch before it.
 *
 * WHY THE SHAPE IS WHAT IT IS. Without a grid barrier the cross-SM read is
 * simply undefined (§5.4: an SM's stores are visible to another SM only across
 * an epoch boundary), so the kernel's answer at epoch 2 and 3 is the whole
 * proof that the barrier drained the writer's memory and invalidated the
 * reader's L1. There are TWO barriers rather than one because the sync node
 * has to RE-ARM: a node that double-fires, or one that loses its second grant,
 * shows up here as a hang or as an epoch-3 region built from stale bytes.
 *
 * The partition rotates: SM s owns rows [s*R/n, (s+1)*R/n) of every region and
 * writes ONLY those, while every read past the first epoch names the NEXT SM's
 * band. At num_sms == 1 the rotation degenerates to self-reads — still a valid
 * program (an SM releases its own grid barrier), and still an exercise of the
 * drain and the invalidate, but the cross-SM claim needs num_sms >= 2.
 *
 *   epoch 1   s0 = S[orow][lane]                       (orow = the NEXT SM's
 *             P[row][lane] = (0xA5000000 | (sm+1)<<20      matching row; S is
 *                             | (row<<5) | lane) + s0      untouched, so 0)
 *   ---- gpu_grid_sync() ----
 *   epoch 2   S[row][lane] = 0x5EED0000 | (row<<5) | lane
 *             Q[row][lane] = P[orow][lane] * 3 + 1
 *   ---- gpu_grid_sync() ----
 *   epoch 3   R[row][lane] = Q[orow][lane] ^ P[row][lane] ^ S[orow][lane]
 *
 * THE S REGION IS THE INVALIDATE'S WITNESS. Epoch 1 READS the neighbour's S
 * band while nothing writes it, so those lines are resident and valid in this
 * SM's L1. Epoch 2's owner overwrites them, and because the cache is
 * write-through / no-write-allocate the writer's own L1 never holds them —
 * only the reader's stale copies do. Epoch 3 reads the same addresses again.
 * A release that cleared the arrival plane but NOT L1 validity (§4.9.1: "the
 * clear and the invalidate are the release event") hits those stale lines and
 * folds zeros into R, so the region diverges from the timing model's. The
 * P/Q chain proves the drain; S proves the invalidate.
 *
 * UNIFORMITY. Both `gpu_grid_sync()` calls sit at the top level, outside every
 * loop and every conditional, so each warp of each SM executes exactly two of
 * them and the active mask is full at both (§2.5: a partial mask panics). The
 * row loops are warp-uniform — `r` is derived from `warp_id`/`num_warps`, never
 * from `lane_id` — so no lane-varying branch exists anywhere in the kernel.
 *
 * MEMORY-MODEL DISCIPLINE (§5.4, per epoch): within an epoch every SM writes
 * only its own band, and no location is both read and written in one epoch by
 * different SMs. There are no writable globals. Those are exactly the
 * conditions under which perf_sim's epoch-rotated per-SM slices equal the
 * concurrent machine.
 *
 * CONTRACT: rows % (num_sms * num_warps) == 0, and num_sms * num_warps <= 64
 * (the linker template's gwarp-block reservation, as for every multi-SM
 * kernel).
 *
 * Kernel arguments (x1..x6):
 *   a0 = P base   (R rows x 128 B — epoch 1's output)
 *   a1 = Q base   (R rows x 128 B — epoch 2's output)
 *   a2 = R base   (R rows x 128 B — epoch 3's output)
 *   a3 = S base   (R rows x 128 B — the invalidate witness; must be zero at
 *                  launch, which host-untouched external memory is)
 *   a4 = R, the total row count across all SMs
 * ========================================================================== */

#include "gpu.h"

int kernel_main(uint32_t p_base, uint32_t q_base, uint32_t r_base,
                uint32_t s_base, uint32_t rows, uint32_t arg5) {
    (void)arg5;

    const uint32_t lane = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t sm = gpu_sm_id();
    const uint32_t nsms = gpu_num_sms();

    const uint32_t rows_per_sm = rows / nsms;
    const uint32_t row_lo = sm * rows_per_sm;
    /* The band this SM READS from after each barrier: its neighbour's, wrapping
     * at the last SM. Uniform across the whole launch, so no SM reads a band
     * another SM is writing in the same epoch. */
    const uint32_t other_lo = ((sm + 1u) % nsms) * rows_per_sm;

    const uint32_t byte = lane * 4u;

    /* ---- epoch 1: owned writes, plus the read that fills S into L1 -------- */
    for (uint32_t r = warp; r < rows_per_sm; r += nw) {
        const uint32_t row = row_lo + r;
        const uint32_t orow = other_lo + r;
        /* Nobody writes S this epoch, so this is a defined read of zero — and
         * it leaves the neighbour's S line valid in this SM's L1. */
        const uint32_t s0 =
            *(const volatile uint32_t*)(s_base + orow * 128u + byte);
        *(volatile uint32_t*)(p_base + row * 128u + byte) =
            (0xA5000000u | ((sm + 1u) << 20) | (row << 5) | lane) + s0;
    }

    gpu_grid_sync();

    /* ---- epoch 2: read the neighbour's epoch-1 band, overwrite own S ------ */
    for (uint32_t r = warp; r < rows_per_sm; r += nw) {
        const uint32_t row = row_lo + r;
        const uint32_t orow = other_lo + r;
        *(volatile uint32_t*)(s_base + row * 128u + byte) =
            0x5EED0000u | (row << 5) | lane;
        const uint32_t v =
            *(const volatile uint32_t*)(p_base + orow * 128u + byte);
        *(volatile uint32_t*)(q_base + row * 128u + byte) = v * 3u + 1u;
    }

    gpu_grid_sync();

    /* ---- epoch 3: read the neighbour's epoch-2 bands ---------------------- */
    for (uint32_t r = warp; r < rows_per_sm; r += nw) {
        const uint32_t row = row_lo + r;
        const uint32_t orow = other_lo + r;
        const uint32_t v =
            *(const volatile uint32_t*)(q_base + orow * 128u + byte);
        const uint32_t own =
            *(const volatile uint32_t*)(p_base + row * 128u + byte);
        /* The same address epoch 1 read and the neighbour rewrote: a machine
         * that did not invalidate on release answers with the stale zero. */
        const uint32_t s2 =
            *(const volatile uint32_t*)(s_base + orow * 128u + byte);
        *(volatile uint32_t*)(r_base + row * 128u + byte) = v ^ own ^ s2;
    }

    return 0;
}
