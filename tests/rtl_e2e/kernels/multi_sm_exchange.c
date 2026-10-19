/* ============================================================================
 * multi_sm_exchange.c — the multi-SM exchange kernel (spec §2.5, §4.9.1,
 * §5.4, §6.8): per-SM tensor-core work, then three grid-barrier epochs of
 * cross-SM gathers, with byte-disjoint stores from every SM into the SAME
 * cache lines, lane-varying control flow, loads from the broadcast image's
 * .rodata, and per-lane stack state carried across every barrier. Four
 * epochs, three gpu_grid_sync() calls.
 *
 * Notation: SM s of NS, warp w of NW, gwarp g = s*NW + w (the SM-global warp
 * index crt0 keys the stack arenas on), lane l. X0/X1 are one 128 B line per
 * gwarp; Y is 16 lines every SM writes a byte-disjoint share of.
 *
 *   epoch 1  copy-engine stage (TILE mode) of SM s's A shard (16x16 INT8) and
 *            B pair p = (w+s)%8 (16x32 INT8) into the warp's SMEM slot; TMEMZ
 *            + TMMA lo/hi into the warp's 16 TMEM rows; TWAIT; TMEMRD all 16
 *            rows -> C[g] (16 rows x 32 INT32). X0[g][l] = colsum ^ K[...].
 *            Y round 1: SM s stores, with byte stores under lane-varying
 *            control, exactly the bytes b of each line with b % NS == s.
 *            Stack: eight per-lane words written for the epoch-4 check.
 *   ---- gpu_grid_sync() ----
 *   epoch 2  X1[g][l] = fold over every SM s' of X0[s'*NW + w][(l+s')%32]
 *            (all-gather, own SM included), mixed with C of the NEXT SM's
 *            next warp and a 16-line gather of Y, then a divergent loop
 *            whose trip count is data.
 *   ---- gpu_grid_sync() ----
 *   epoch 3  X0[g][l] = weighted sum over every SM s' of X1[s'*NW+(w+1)%NW][l]
 *            — X0 is REWRITTEN, the lines every SM read (and cached) in epoch 2.
 *            Y round 2: the same byte ownership, new values.
 *   ---- gpu_grid_sync() ----
 *   epoch 4  OUT[g][l] = the epoch-2 fold re-run over the NEW X0, at the same
 *            addresses epoch 2 read, mixed with the same Y gather and own X1.
 *            Self-checks, then STATUS[g] = 0x600D0000 | g.
 *
 * WHAT EACH EPOCH BREAKS IF THE MACHINE IS WRONG.
 *  - Epoch 1: the copy engine's TILE layout, the tensor array and the
 *    TMEMRD readback, checked ABSOLUTELY — each lane recomputes one element
 *    of its C block from the global inputs with scalar multiplies and
 *    compares (a mismatch panics, so a backend agreeing with a wrong golden
 *    cannot pass). And §5.4's byte-disjoint rule: NS SMs' masked whole-line
 *    bursts into one line within one epoch, which only per-byte masking at
 *    the memory keeps from losing an SM's bytes.
 *  - Epoch 2: the drain (every SM's C/X0/Y stores in memory before release)
 *    and the cross-SM read path at NS SMs; the 16-line Y gather is one load
 *    instruction touching 16 lines, every one written by all NS SMs.
 *  - Epochs 3 and 4: the release's L1 invalidate. Epoch 2 left the X0 and Y
 *    lines resident in every SM's L1; epoch 3's owners rewrite them (and an
 *    SM's own Y bytes hit its own stale line, updating only those bytes);
 *    epoch 4 reads the same addresses. A release that skipped the invalidate
 *    folds stale epoch-1 values into OUT. The window below is laid out so the
 *    regions do not alias one another in a 32 KB direct-mapped L1, keeping
 *    those lines resident until epoch 4 asks for them.
 *  - Throughout: the gwarp-keyed per-lane stack. Eight volatile stack words
 *    per lane are written in epoch 1 and checked in epoch 4 (a mismatch
 *    panics); at NS*NW gwarps up to 48 every arena of the reservation that a
 *    six-SM, eight-warp launch reaches is live and concurrently written, so
 *    an arena overlap shows as another gwarp's values.
 *
 * MEMORY-MODEL DISCIPLINE (§5.4, per epoch): every word is written by one
 * gwarp per epoch except Y, whose bytes are partitioned across SMs (and whose
 * lines are partitioned across a SM's warps); no SM reads in an epoch what any
 * SM writes in that epoch; no writable globals. Every gpu_grid_sync() sits at
 * the top level under a full mask (§2.5); the only lane-varying branches are
 * inside the epochs, and the warp-uniform loops run NS and NW, the same on
 * every warp. Under these rules perf_sim's sequential epoch rotation, its
 * lockstep machine and the concurrent RTL machine agree on final memory.
 *
 * CONTRACT: NS <= 16 (the A image holds 16 shards), NS * NW <= 64 (the
 * gwarp-block reservation; also the X/STATUS/OUT sizing), NW <= 8. The window
 * base must be 32 KB aligned.
 *
 * Kernel arguments (x1..x6):
 *   a0 = IN base   A shards at +0 (16 x 256 B, shard s = SM s's 16x16 A,
 *                  row-major), B pairs at +0x1000 (8 x 512 B, pair p a
 *                  row-major 16x32 B); host-seeded, read-only
 *   a1 = C base    NS*NW blocks of 2 KB (16 rows x 32 INT32)
 *   a2 = WIN base  32 KB aligned: X0 +0x1000, X1 +0x3000, Y +0x5000 (16
 *                  lines), STATUS +0x5800 (one word per gwarp), OUT +0x6000
 * ========================================================================== */

#include "gpu.h"

#define WIN_X0 0x1000u
#define WIN_X1 0x3000u
#define WIN_Y 0x5000u
#define WIN_STATUS 0x5800u
#define WIN_OUT 0x6000u
#define Y_LINES 16u
#define B_PAIRS_OFF 0x1000u
#define FNV 0x01000193u

/* The mixing table every lane indexes with a lane-varying subscript, so each
 * access is a real load from the broadcast image's .rodata (slice 0, §6.8). */
static const uint32_t kMix[64] = {
    0x4ABEA221u, 0x23148989u, 0x609DFE03u, 0xDEB12800u,
    0x6C442CB6u, 0xC7E4F8C4u, 0xF8FBA7E4u, 0x3CDB9EEAu,
    0xF9520068u, 0xE116868Bu, 0xA2023CBDu, 0xA37B51B9u,
    0x524F3905u, 0x6CA3B276u, 0x5104E85Au, 0x9FD533B3u,
    0x50AB4B56u, 0x80FE62C5u, 0xA6BCEDC7u, 0x332C7C88u,
    0x20BD47DAu, 0xE0BB7C4Fu, 0x434A346Du, 0x60416D7Fu,
    0xE0E10A5Eu, 0xD064E22Fu, 0x07DF3AF2u, 0x89EA30E4u,
    0xCC6C522Bu, 0x4E37087Cu, 0x9F51F27Bu, 0xCEE481EAu,
    0x3C59A1F1u, 0x651EA4DAu, 0x8FC01AC6u, 0xA31B717Cu,
    0x9797D3A2u, 0xC4AC1880u, 0x42C28A7Du, 0x64327351u,
    0xD9E9C06Du, 0x46524825u, 0x62A51616u, 0xC53F2B3Au,
    0x94B9C33Eu, 0x2447E8ABu, 0x2A1A245Eu, 0x7D7B3B98u,
    0x4536912Fu, 0x6CF9881Au, 0x99F932DAu, 0xAF93E7F0u,
    0x1E7F46ABu, 0x3EDDB4A0u, 0x14554798u, 0xEF84BDE2u,
    0x1FEFB566u, 0xC7BF19F1u, 0x3D4A8EC5u, 0xBA62DCCBu,
    0xF530844Bu, 0x4D57959Cu, 0xFE90B68Eu, 0xA696FBD3u,
};

/* The value stack word i of (gwarp, lane) must hold from epoch 1 to 4. */
static inline uint32_t stack_word(uint32_t g, uint32_t lane, uint32_t i) {
    return (g << 24) ^ (lane << 16) ^ (i * 0x9E3779B1u) ^ 0x5A5Au;
}

/* Y round: SM `sm` stores its share of every Y line warp `warp` owns (lines
 * j = warp, warp+nw, ...): byte b of a line is SM (b % nsms)'s. Lane l covers
 * bytes 4l..4l+3, so whether a lane stores byte k of its word is lane-varying
 * control flow; `own` is (4l) % nsms, advanced per byte without a divide. */
static inline void y_round(uint32_t win, uint32_t warp, uint32_t nw,
                           uint32_t sm, uint32_t nsms, uint32_t lane,
                           uint32_t val, uint32_t own) {
    for (uint32_t j = warp; j < Y_LINES; j += nw) {
        const uint32_t line = win + WIN_Y + j * 128u;
        uint32_t r = own;
        for (uint32_t k = 0; k < 4u; k++) {
            if (r == sm) {
                *(volatile uint8_t*)(line + lane * 4u + k) =
                    (uint8_t)((val >> (8u * k)) ^ (j * 0x5Bu) ^ (sm * 3u));
            }
            r = (r + 1u == nsms) ? 0u : r + 1u;
        }
    }
}

/* Fold every SM's X line at warp column `wcol` (epochs 2 and 4 read the SAME
 * addresses), plus one lane-varying 16-line gather of Y. */
static inline uint32_t gather_fold(uint32_t xbase, uint32_t win, uint32_t g,
                                   uint32_t wcol, uint32_t nw, uint32_t nsms,
                                   uint32_t warp, uint32_t lane) {
    uint32_t acc = g * FNV;
    for (uint32_t s2 = 0; s2 < nsms; s2++) {
        const uint32_t v = gpu_load_u32(xbase + (s2 * nw + wcol) * 128u +
                                        ((lane + s2) & 31u) * 4u);
        acc = (acc ^ v) * FNV;
    }
    const uint32_t yline = ((lane >> 1) ^ warp) & (Y_LINES - 1u);
    const uint32_t y = gpu_load_u32(win + WIN_Y + yline * 128u + lane * 4u);
    return acc ^ (y * 3u);
}

int kernel_main(uint32_t in_base, uint32_t c_base, uint32_t win,
                uint32_t arg3, uint32_t arg4, uint32_t arg5) {
    (void)arg3;
    (void)arg4;
    (void)arg5;

    const uint32_t lane = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t sm = gpu_sm_id();
    const uint32_t nsms = gpu_num_sms();
    const uint32_t g = sm * nw + warp;
    const uint32_t next_w = (warp + 1u == nw) ? 0u : warp + 1u;
    const uint32_t next_s = (sm + 1u == nsms) ? 0u : sm + 1u;
    /* (4 * lane) % nsms, the first Y byte's owner — the one divide. */
    const uint32_t own0 = (lane * 4u) % nsms;

    volatile uint32_t stk[8];

    /* ================= epoch 1: stage, TMMA, readback, Y round 1 ========= */
    const uint32_t slot = warp * 1024u;
    const uint32_t a_src = in_base + sm * 256u;
    const uint32_t pair = (warp + sm) & 7u;
    const uint32_t b_src = in_base + B_PAIRS_OFF + pair * 512u;

    gpu_cp_shape(16u, GPU_CP_SHAPE_PACK(16u, 16u, GPU_CP_MODE_TILE));
    gpu_cp_async(a_src, slot);
    gpu_cp_shape(32u, GPU_CP_SHAPE_PACK(16u, 32u, GPU_CP_MODE_TILE));
    gpu_cp_async(b_src, slot + 256u);
    gpu_cp_wait();

    switch (warp) { /* set-once TMEM base: 16 rows per warp */
        case 0: gpu_set_tmem_base(0); break;
        case 1: gpu_set_tmem_base(16); break;
        case 2: gpu_set_tmem_base(32); break;
        case 3: gpu_set_tmem_base(48); break;
        case 4: gpu_set_tmem_base(64); break;
        case 5: gpu_set_tmem_base(80); break;
        case 6: gpu_set_tmem_base(96); break;
        default: gpu_set_tmem_base(112); break;
    }

#define ROWS16(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) \
                  M(8) M(9) M(10) M(11) M(12) M(13) M(14) M(15)
#define ZERO_ROW(r) gpu_tmemz(r);
    ROWS16(ZERO_ROW)
    gpu_tmma_lo(slot, slot + 256u, 0);
    gpu_tmma_hi(slot, slot + 512u, 0);
    gpu_twait();

    const uint32_t c_blk = c_base + g * 2048u;
    uint32_t colsum = 0;
#define READ_ROW(r)                                                    \
    {                                                                  \
        const uint32_t v = gpu_tmemrd(r);                              \
        gpu_store_u32(c_blk + (r) * 128u + lane * 4u, v);              \
        colsum += v * (2u * (r) + 1u);                                 \
    }
    ROWS16(READ_ROW)

    /* The absolute TMMA check: lane l recomputes C[rc][l] of its own block,
     * rc = (l + g) % 16, from the global inputs, and reads the stored element
     * back (a same-warp store -> load, §5.4). */
    uint32_t bad = 0;
    {
        const uint32_t rc = (lane + g) & 15u;
        int32_t expect = 0;
        for (uint32_t k = 0; k < 16u; k++) {
            const int32_t a = *(const volatile int8_t*)(a_src + rc * 16u + k);
            const int32_t b = *(const volatile int8_t*)(b_src + k * 32u + lane);
            expect += a * b;
        }
        bad |= gpu_load_u32(c_blk + rc * 128u + lane * 4u) ^ (uint32_t)expect;
    }

    const uint32_t x0 = colsum ^ kMix[(lane * 5u + g) & 63u];
    gpu_store_u32(win + WIN_X0 + g * 128u + lane * 4u, x0);
    y_round(win, warp, nw, sm, nsms, lane, x0, own0);

    stk[0] = stack_word(g, lane, 0);
    stk[1] = stack_word(g, lane, 1);
    stk[2] = stack_word(g, lane, 2);
    stk[3] = stack_word(g, lane, 3);
    stk[4] = stack_word(g, lane, 4);
    stk[5] = stack_word(g, lane, 5);
    stk[6] = stack_word(g, lane, 6);
    stk[7] = stack_word(g, lane, 7);

    gpu_grid_sync();

    /* ================= epoch 2: all-gather X0, C of the next SM ========== */
    {
        uint32_t acc = gather_fold(win + WIN_X0, win, g, warp, nw, nsms, warp, lane);
        acc ^= gpu_load_u32(c_base + (next_s * nw + next_w) * 2048u +
                            (lane & 15u) * 128u + lane * 4u);
        /* A loop whose trip count is data: lanes leave it at different
         * iterations and reconverge after it. */
        const uint32_t trips = (acc >> 7) & 3u;
        for (uint32_t t = 0; t <= trips; t++) {
            acc = acc * 0x2545F491u + kMix[(lane + t * 11u) & 63u];
        }
        gpu_store_u32(win + WIN_X1 + g * 128u + lane * 4u, acc);
    }

    gpu_grid_sync();

    /* ================= epoch 3: rewrite X0 from every SM's X1; Y round 2 = */
    {
        uint32_t acc = 0;
        for (uint32_t s2 = 0; s2 < nsms; s2++) {
            acc += gpu_load_u32(win + WIN_X1 + (s2 * nw + next_w) * 128u +
                                lane * 4u) * (s2 + 1u);
        }
        acc ^= kMix[(lane * 7u + sm) & 63u];
        gpu_store_u32(win + WIN_X0 + g * 128u + lane * 4u, acc);
        y_round(win, warp, nw, sm, nsms, lane, acc * 0x2545F491u, own0);
    }

    gpu_grid_sync();

    /* ================= epoch 4: re-read epoch 2's addresses; checks ====== */
    {
        uint32_t acc = gather_fold(win + WIN_X0, win, g, warp, nw, nsms, warp, lane);
        acc ^= gpu_load_u32(win + WIN_X1 + g * 128u + lane * 4u);
        gpu_store_u32(win + WIN_OUT + g * 128u + lane * 4u, acc);
    }

    bad |= stk[0] ^ stack_word(g, lane, 0);
    bad |= stk[1] ^ stack_word(g, lane, 1);
    bad |= stk[2] ^ stack_word(g, lane, 2);
    bad |= stk[3] ^ stack_word(g, lane, 3);
    bad |= stk[4] ^ stack_word(g, lane, 4);
    bad |= stk[5] ^ stack_word(g, lane, 5);
    bad |= stk[6] ^ stack_word(g, lane, 6);
    bad |= stk[7] ^ stack_word(g, lane, 7);
    /* An absolute check failed: panic, so no golden can paper over it. The
     * EBREAK is spelled out rather than gpu_panic() because the branch is
     * lane-varying and needs a reconvergence point, which a noreturn path
     * does not have; under the partial mask a failing lane subset leaves, the
     * EBREAK still panics (§2.6's full-mask rule, cause 0x3). */
    if (bad != 0u) {
        __asm__ volatile("ebreak" ::: "memory");
    }

    if (lane == 0u) {
        gpu_store_u32(win + WIN_STATUS + g * 4u, 0x600D0000u | g);
    }
    return 0;
}
