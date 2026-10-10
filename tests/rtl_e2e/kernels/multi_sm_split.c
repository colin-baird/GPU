/* ============================================================================
 * multi_sm_split.c — the port-splitter stress kernel (spec §6.8's per-SM port
 * seam, §4.9.1): every SM keeps reads to DIFFERENT channels in flight at once
 * so the seam's issue-order presentation is load-bearing, and posts a burst
 * of write-arounds across all its channels and then grid-syncs, so the
 * barrier's drain has to wait for posted writes the SM itself has already
 * let go of.
 *
 * THE CHANNEL MAP IS THE WHOLE POINT. The Verilated multi-SM machine stripes
 * each SM's port across four channels at 4 KB (byte address bits 13:12), so a
 * 128-byte row's channel is row bits 6:5 — rows [0,32) of a band sit on
 * channel 0, [32,64) on channel 1, and so on — and the channels are skewed:
 * each is slower than the one before it. A warp that walks its band STRIPE
 * FASTEST (row = stripe*32 + j*num_warps + warp, stripe = k % 4) therefore
 * issues consecutive accesses to channels 0,1,2,3,0,1,2,3,…: a read to the
 * slowest channel is always followed by one to the fastest, whose beats come
 * back first and must wait behind it. With several warps doing this at once
 * the seam holds returned lines from every channel while an older read is
 * still outstanding on a slower one. Epoch 3 walks the stripes in REVERSE so
 * the fast-after-slow pairing appears in both orders.
 *
 * Every store is a whole-line write-around (the L1 is write-through,
 * no-write-allocate), so a warp's 32 stores are 32 posted bursts spread over
 * all four channels, issued as fast as the write buffer drains, and the
 * gpu_grid_sync() that follows can only release once every one of them has
 * completed at its channel — the seam's posted-write count is the only thing
 * that knows.
 *
 *   epoch 1   P[row][lane] = 0xA5000000 | (sm+1)<<20 | row<<5 | lane   (own band, stripe-fastest walk)
 *   ---- gpu_grid_sync() ----
 *   epoch 2   Q[row][lane] = P[orow][lane] * 3 + 1                    (neighbour's band, stripe-fastest)
 *   ---- gpu_grid_sync() ----
 *   epoch 3   R[row][lane] = Q[orow][lane] ^ P[row][lane]             (neighbour's Q, REVERSE stripes; own P)
 *
 * MEMORY-MODEL DISCIPLINE (§5.4, per epoch): within an epoch every SM writes
 * only its own band and reads only bands nobody writes that epoch; no
 * writable globals. Both gpu_grid_sync() calls sit at the top level under a
 * full active mask (§2.5), and every loop bound is warp-uniform.
 *
 * CONTRACT: rows / num_sms == 128 (one 32-row stripe per channel, four
 * channels), 32 % num_warps == 0, and num_sms * num_warps <= 64 (the linker
 * template's gwarp-block reservation). The stripe arithmetic is shifts and
 * masks on purpose: a runtime divide inside these loops would hand the
 * iterative divider the whole kernel's cycle count.
 *
 * Kernel arguments (x1..x6):
 *   a0 = P base   (rows x 128 B — epoch 1's output)
 *   a1 = Q base   (rows x 128 B — epoch 2's output)
 *   a2 = R base   (rows x 128 B — epoch 3's output)
 *   a3 = rows, the total row count across all SMs
 * ========================================================================== */

#include "gpu.h"

#define STRIPE_ROWS 32u  /* 4 KB channel stripe / 128 B row */
#define NSTRIPES 4u      /* channels per SM in the Verilated machine; a band is one stripe per channel */
#define NSTRIPES_LOG2 2u

/* The k-th row of a warp's walk through its band, stripe fastest: the stripe
 * rotates on every step (reversed when `reverse` is set) and the row within
 * the stripe advances by the warp count once per full rotation, so a warp's
 * consecutive accesses land on channels 0,1,2,3,0,1,2,3,... and the four
 * warps together cover every row of every stripe exactly once. */
static inline uint32_t band_row(uint32_t k, uint32_t nw, uint32_t warp,
                                uint32_t reverse) {
    uint32_t stripe = k & (NSTRIPES - 1u);
    if (reverse) stripe = (NSTRIPES - 1u) - stripe;
    const uint32_t j = k >> NSTRIPES_LOG2;
    return stripe * STRIPE_ROWS + j * nw + warp;
}

int kernel_main(uint32_t p_base, uint32_t q_base, uint32_t r_base,
                uint32_t rows, uint32_t arg4, uint32_t arg5) {
    (void)arg4;
    (void)arg5;

    const uint32_t lane = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t sm = gpu_sm_id();
    const uint32_t nsms = gpu_num_sms();

    const uint32_t rows_per_sm = rows / nsms;
    const uint32_t rows_per_warp = rows_per_sm / nw;
    const uint32_t row_lo = sm * rows_per_sm;
    const uint32_t other_lo = ((sm + 1u) % nsms) * rows_per_sm;
    const uint32_t byte = lane * 4u;

    /* ---- epoch 1: own band, stripe-fastest — one posted burst per row ---- */
    for (uint32_t k = 0; k < rows_per_warp; k++) {
        const uint32_t r = band_row(k, nw, warp, 0u);
        const uint32_t row = row_lo + r;
        *(volatile uint32_t*)(p_base + row * 128u + byte) =
            0xA5000000u | ((sm + 1u) << 20) | (row << 5) | lane;
    }

    gpu_grid_sync();

    /* ---- epoch 2: the neighbour's P, stripe-fastest (slow then fast) ----- */
    for (uint32_t k = 0; k < rows_per_warp; k++) {
        const uint32_t r = band_row(k, nw, warp, 0u);
        const uint32_t row = row_lo + r;
        const uint32_t orow = other_lo + r;
        const uint32_t v =
            *(const volatile uint32_t*)(p_base + orow * 128u + byte);
        *(volatile uint32_t*)(q_base + row * 128u + byte) = v * 3u + 1u;
    }

    gpu_grid_sync();

    /* ---- epoch 3: the neighbour's Q with the stripes reversed ------------- */
    for (uint32_t k = 0; k < rows_per_warp; k++) {
        const uint32_t r = band_row(k, nw, warp, 1u);
        const uint32_t row = row_lo + r;
        const uint32_t orow = other_lo + r;
        const uint32_t v =
            *(const volatile uint32_t*)(q_base + orow * 128u + byte);
        const uint32_t own =
            *(const volatile uint32_t*)(p_base + row * 128u + byte);
        *(volatile uint32_t*)(r_base + row * 128u + byte) = v ^ own;
    }

    return 0;
}
