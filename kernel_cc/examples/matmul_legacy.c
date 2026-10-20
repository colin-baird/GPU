/* ============================================================================
 * matmul_legacy.c — the BARRIERED DATA-PARALLEL tensor-core matmul: all warps
 * run the same program, each owning one output sub-tile, synchronized by two
 * collective barriers per K-strip round. It is the reference/oracle form of the
 * matmul (the bit-exact yardstick every other shape is checked against) and the
 * fallback for launches with fewer than 8 resident warps. The warp-specialized
 * kernel lives in matmul_gemm.c; the SMEM map, the staging descriptor builders,
 * the TMEM base-switch machinery and the epilog bodies are shared and live in
 * mm_common.h.
 *
 * Its build matrix is MM_MT16 x MM_SHADOW_EPILOG x MM_SIMT_STAGE x MM_FUSE
 * (documented in mm_common.h).
 *
 * GEOMETRY (at the default 8 resident warps; generalizes below):
 *   - SM output tile = M_t x N_t = 64 x 128, reduced over K in K_s=64 strips.
 *     The warps form a 2x4 grid: n_blocks = min(num_warps, 4) columns and
 *     m_bands = num_warps / n_blocks rows. Warp w owns
 *     (m_band, n_block) = (w / n_blocks, w % n_blocks) and computes a
 *     32(M) x 32(N) sub-tile = 1,024 INT32 accumulators. That sub-tile lives
 *     in TMEM rows 32w .. 32w+31, selected ONCE at entry by the set-once base
 *     switch (gpu_set_tmem_base(32*w), spec 9.1 / gpu.h hardware-truth 4); the
 *     shared body then names base-relative literal rows 0..31. At the default
 *     8 warps x 64 rows (two 32-row parities each, MM_SHADOW_EPILOG-ready)
 *     exactly fills the 512-row TMEM; the single-parity form uses the low half.
 *
 * ROUND CADENCE. Each round uses the canonical wait_group DOUBLE-BUFFER
 * pattern: issue batch r's 16 TMMAs behind batch r-1 already in the
 * orchestrator FIFO, gpu_twait_group(16) to retire batch r-1 while batch r
 * streams, plus a per-warp gpu_cp_wait() and two collective __syncthreads (the
 * wait and a visibility barrier atop the round, a drain barrier before staging)
 * — the array never drains to empty at a round boundary (spec 2.5/9.1; see the
 * round-loop invariant comment in kernel_main).
 *
 * CROSS-TILE SOFTWARE PIPELINE (eliminates the tile-boundary array bubble). The
 * LAST round's [drain barrier -> stage] slot stages nothing for the current
 * tile, so it instead stages the NEXT (m,n) tile's round-0 A super-strip 0 +
 * round-0 B, overlapping the current tile's epilog TMEMRD readback. So the next
 * tile's round 0 finds its operands already staged and the array resumes without
 * the former ~5k-cycle idle bubble. This is only safe because the parity
 * sequence is made globally CONTINUOUS across tiles: the per-tile phase (toggled
 * A by S&1, B by R&1, with S = ceil(K/128) super-strips and R = K/64 rounds)
 * guarantees the parities the next tile's round 0 reads were last read within
 * this tile at batch <= R-2, which the last round's drain barrier has globally
 * drained. Without continuity, an odd S or odd R would restart the next tile on
 * the parity the in-flight final batch is still reading (K=384: S=3), corrupting
 * it. The COLD PROLOGUE (kernel_main, before the walk) seeds only tile 0; every
 * later tile is seeded by its predecessor's cross-tile stage, so the walk body
 * carries no per-tile prologue staging and no prologue barrier — the next tile's
 * round-0 BARRIER_vis is the first barrier after all cross-tile staging and
 * supplies the visibility ordering (see the kernel_main invariant for the full
 * per-shape derivation of the <= R-2 bound and the barrier justification).
 *
 * SHADOWED EPILOG (MM_SHADOW_EPILOG=1). By default a tile's epilog runs with the
 * array IDLE: the last round's batch is drained to zero (MM_EPILOG_DRAIN) before
 * the first TMEMRD, and the next tile's TMMAs cannot be enqueued until the epilog
 * has freed the accumulator rows. With MM_SHADOW_EPILOG the warp uses BOTH of its
 * TMEM accumulator parities (spec 7.1's 512-row TMEM = 8 warps x 2 x 32 rows), so
 * tile N's epilog reads parity p while the array accumulates tile N+1 into p^1.
 *
 *   PARITY ADDRESSING. Warp w owns TMEM rows 2*MM_PAR_ROWS*w .. +2*MM_PAR_ROWS-1,
 *   split into two MM_PAR_ROWS-row parities. The base register ALWAYS names the
 *   parity currently being accumulated — which is also the parity the next epilog
 *   reads — so the round loop, TMEMZ and the whole epilog keep their base-relative
 *   literals 0..MM_PAR_ROWS-1 UNCHANGED (no duplicated epilog body; IMEM is 8 KB
 *   and the fused epilogs are the largest thing in it). Only the tile-boundary
 *   launch of the NEXT tile names the other parity, at literal offset
 *   +MM_PAR_ROWS when the current parity is the low half and -MM_PAR_ROWS when it
 *   is the high half; the negative form is legal and exact under the spec 7.1
 *   wrap-once rule, effective_row = (base + imm12) & 0xFFF. Those are the only two
 *   duplicated code sites (mm_shadow_launch_hi / _lo). The base is re-pointed once
 *   per tile by mm_set_tmem_base_q(q), q = 2*w + parity, a 16-arm literal switch
 *   (base MM_PAR_ROWS*q). Corners at 8 warps: q=15 -> base 480, rows 480..511;
 *   MM_MT16 q=15 -> base 240, rows 240..255 — exactly the physical TMEM.
 *   A relative "previous parity" literal cannot work for BOTH parities (it would
 *   have to be -32 from one and +32 from the other), which is why the base moves
 *   and the epilog does not.
 *
 *   ROUND-LOOP ROTATION. The loop is re-associated so a tile is ENTERED with its
 *   round-0 batch already in flight: the body becomes [TWAIT_group, BARRIER_drain,
 *   stage r+1, CPWAIT, BARRIER_vis, issue r+1] and the last round is peeled. The
 *   emitted global sequence per warp is IDENTICAL to the single-parity form (same
 *   instructions, same order, 2 barriers per round), so every WAR/RAW argument in
 *   the round-loop invariant carries over verbatim. Tile 0's batch 0 is seeded by
 *   the shadow prologue; every later tile's by its predecessor's boundary.
 *
 *   THE SHADOW WINDOW, and why it is safe. At the tile boundary, after the
 *   cross-tile stage and its BARRIER_vis, the warp enqueues MM_SHADOW_GROUP ops =
 *   MM_PAR_ROWS TMEMZ (zeroing parity p^1) followed by MM_TMMA_BATCH TMMAs into
 *   p^1. Then the epilog runs, and its drain is the WAIT-GROUP form
 *   gpu_twait_group(MM_SHADOW_GROUP) rather than a full gpu_twait():
 *     RAW. The orchestrator retires a warp's TMEM writes in issue order (spec
 *     4.6.1), so "outstanding <= MM_SHADOW_GROUP" can only hold once every op
 *     older than the just-enqueued group has retired — i.e. every write to
 *     parity p is committed before the first TMEMRD of p. If any tile-N op were
 *     still outstanding, all MM_SHADOW_GROUP newer ones would be too and the
 *     count would exceed the threshold.
 *     WAR. The epilog reads parity p only; the in-flight group writes p^1 only.
 *     Disjoint rows, so the spec 7.1 UNPREDICTABLE case never arises (the
 *     simulator's same-warp hazard checker is fatal by default and validates
 *     exactly this).
 *     TMEMZ-before-TMMA. Same FIFO-order argument: the zeroing of p^1 is enqueued
 *     ahead of the TMMAs that accumulate onto it, so it needs no wait or barrier.
 *     Parity p^1 was last READ by tile N-1's epilog, which completed before tile
 *     N's rounds began.
 *   The drain keeps this placement (after the epilog's per-column bias/M
 *   loads, immediately before the first TMEMRD) so those DRAM loads still ride
 *   the wait. On the FINAL tile there is no next tile to enqueue, so the walk
 *   issues a plain gpu_twait() at the call site and the wait-group threshold is
 *   trivially met.
 *
 *   BARRIER INTERACTION (the invariant to hold on to). All warps reach the
 *   boundary BARRIER_vis together; each then runs its epilog independently, and
 *   the next barrier any of them reaches is tile N+1's round-0 BARRIER_drain. So
 *   every co-warp's epilog executes inside that one window and a slow warp delays
 *   only that drain barrier — by which time the array already holds all warps'
 *   tile-N+1 round-0 batches. No epilog ever runs across a barrier, and the
 *   per-round barrier count is unchanged, so no warp can be one barrier ahead.
 *
 *   COST. Two parities per warp is the full 512-row TMEM at 8 warps, and .text
 *   grows ~1.3-1.5 KB (the peeled round, the two launch arms, the 16-arm base
 *   switch). Note the divergence pass's SETRPC is a B-type branch: a
 *   reconvergence target more than 4 KiB from its arming site cannot be encoded
 *   and GAS silently mis-relaxes it, so the launch arms are deliberately NOINLINE
 *   (they keep ~400 B out of kernel_main, which the MM_SIMT_STAGE build needs to
 *   stay inside the reach of its whole-walk region). tools/divergence_pass.py
 *   fails the build if a span ever exceeds it.
 *
 * Host-side validation (matmul_shared_cc_bench.cpp) guarantees:
 *   num_warps in {1,2,3,4,8},  M % (32*m_bands) == 0,
 *   N % (32*n_blocks) == 0,  K % 64 == 0.
 * ============================================================================ */
#include "mm_common.h"

/* Stage a tile's ROUND-0 operands: super-strip 0 (A) into parity base `a_dst`
 * and the round-0 B strips into parity base `b_dst`, at SM-tile origin
 * (m_row, n_col). Shared by tile 0's cold prologue and every later tile's
 * last-round cross-tile stage (identical shape, different bases/parities). */
GPU_INLINE void mm_stage_round0(uint32_t a_base, uint32_t b_base,
                                uint32_t m_row, uint32_t n_col,
                                uint32_t n, uint32_t k,
                                uint32_t a_dst, uint32_t b_dst) {
    mm_stage_a_auto(a_base, m_row, k, 0u, a_dst);
    mm_stage_b(b_base, n_col, n, 0u, b_dst);
}

/* mm_tmemz is inlined (NO register operands — 32 immediate TMEMZ — so a call
 * boundary would only force the per-tile loop invariants to be saved/restored
 * across it for zero benefit). */
GPU_INLINE void mm_tmemz(void) { MM_TMEMZ_ALL32(0); }

/* One M-row-group's k-tiles for the warp's sub-tile: 4 k-tiles, LO/HI per tile
 * (8 TMMAs). A tile kt4 at A_BUF + kt4*256 (A_BUF carries the K-half term, so
 * the 4 tiles are group slots h*4+kt4); B tiles of k-tile kt at
 * B_BUF + kt*2048 (LO, group slot nb*2) and +256 (HI, slot nb*2+1). TROW is
 * the base-relative row of the row-group (0 or 16). A warp's TMMAs reading its
 * own just-staged tiles rely on same-warp issue order. */
#define MM_TMMA8(A_BUF, B_BUF, TROW) do {                                     \
    gpu_tmma_lo((A_BUF),        (B_BUF),          (TROW));                     \
    gpu_tmma_hi((A_BUF),        (B_BUF) + 256u,   (TROW));                     \
    gpu_tmma_lo((A_BUF) + 256u, (B_BUF) + 2048u,  (TROW));                     \
    gpu_tmma_hi((A_BUF) + 256u, (B_BUF) + 2304u,  (TROW));                     \
    gpu_tmma_lo((A_BUF) + 512u, (B_BUF) + 4096u,  (TROW));                     \
    gpu_tmma_hi((A_BUF) + 512u, (B_BUF) + 4352u,  (TROW));                     \
    gpu_tmma_lo((A_BUF) + 768u, (B_BUF) + 6144u,  (TROW));                     \
    gpu_tmma_hi((A_BUF) + 768u, (B_BUF) + 6400u,  (TROW));                     \
} while (0)

/* One round's whole MM_TMMA_BATCH: the sub-tile's M-row-groups (two at
 * 32 rows, one at MM_MT16) read from A super-strip halves 2,048 B apart.
 * ROFF is the parity offset added to every base-relative row literal — 0 for
 * the parity the TMEM base register currently names, +/-MM_PAR_ROWS for the
 * warp's other parity (MM_SHADOW_EPILOG). */
#if MM_MT16
#define MM_ISSUE_BATCH(A_CUR, B_CUR, ROFF) MM_TMMA8((A_CUR), (B_CUR), (ROFF))
#else
#define MM_ISSUE_BATCH(A_CUR, B_CUR, ROFF) do {                               \
    MM_TMMA8((A_CUR),         (B_CUR), (ROFF));                               \
    MM_TMMA8((A_CUR) + 2048u, (B_CUR), (ROFF) + 16);                          \
} while (0)
#endif

#if MM_SHADOW_EPILOG
/* SHADOW LAUNCH: enqueue the NEXT SM tile's accumulator zeroing and its
 * round-0 TMMA batch into the warp's OTHER parity (row offset ROFF), leaving
 * exactly MM_SHADOW_GROUP ops in flight ahead of the current tile's epilog.
 * TMEMZ FIRST is load-bearing: the orchestrator retires a warp's TMEM writes
 * in issue order (spec 4.6.1), so the zeroing is guaranteed to land before the
 * TMMAs that accumulate onto it — no barrier, no wait.
 *
 * The two parity arms are NOINLINE and BRANCH-FREE. Out-of-lining keeps ~400 B
 * of immediate-only TMEM ops out of kernel_main, which matters: the divergence
 * pass's SETRPC is a B-type branch, so a reconvergence target more than 4 KiB
 * from its arming site cannot be encoded, and kernel_main's outer walk sits
 * inside one such region in the MM_SIMT_STAGE build (see the SHADOWED EPILOG
 * note in the file header). Branch-free matters because a callee reached with
 * an RPC already armed must not consume it. */
#define MM_SHADOW_LAUNCH_BODY(A_CUR, B_CUR, ROFF) do {                        \
    MM_TMEMZ_ALL32(ROFF);                                                     \
    MM_ISSUE_BATCH((A_CUR), (B_CUR), (ROFF));                                 \
} while (0)
GPU_NOINLINE void mm_shadow_launch_hi(uint32_t a_cur, uint32_t b_cur) {
    MM_SHADOW_LAUNCH_BODY(a_cur, b_cur, MM_PAR_ROWS);
}
GPU_NOINLINE void mm_shadow_launch_lo(uint32_t a_cur, uint32_t b_cur) {
    MM_SHADOW_LAUNCH_BODY(a_cur, b_cur, -MM_PAR_ROWS);
}

/* Stage the operands round KN of THIS tile needs: its B strips into the other
 * B parity every round, plus -- when KN opens the second half of a super-strip
 * pair, so a NEW 128-K super-strip comes due two rounds out -- that super-strip
 * into the other A parity (full line, or the L=64 ragged tail). KN is the base
 * K-column of the round being staged; the caller has just passed the drain
 * barrier that frees the parities written here. Names the enclosing scope's
 * walk state directly (a macro, not a helper, so nothing is forced live across
 * a call boundary in the round loop). */
#define MM_STAGE_ROUND(KN) do {                                               \
    mm_stage_b(b_base, n_col, n, (KN),                                        \
               16384u + ((b_off & 8192u) ^ (((KN) & 64u) << 7)));             \
    if (((KN) & 64u) != 0u) {                                                 \
        const uint32_t s_ = (KN) + 64u;                                       \
        if (s_ < k) {                                                         \
            mm_stage_a_auto(a_base, m_row, k, s_,                             \
                            (a_off & 8192u) ^ ((s_ & 128u) << 6));            \
        }                                                                     \
    }                                                                         \
} while (0)
#endif  /* MM_SHADOW_EPILOG */

int kernel_main(uint32_t a_base_a, uint32_t b_base_a, uint32_t c_base_a,
                uint32_t m_a, uint32_t n_a, uint32_t k_a) {
    /* SLOT ROUND (mm_common.h) first, then the arguments go straight into the
     * pinned walk registers below: a value the compiler parks in a spill slot
     * comes back through a tp-relative reload, which the divergence pass must
     * treat as lane-varying. */
    MM_SLOT_ENTER(a_base_a, b_base_a, c_base_a, m_a);
    /* Pinned (m,n)-walk state (see the register-discipline note in the header).
     * The (m_row, n_col) SM-tile origin is warp-UNIFORM (uniform bounds and
     * uniform strides), which the all-warp __syncthreads() in the K-loop
     * requires. */
    register uint32_t a_base asm("s1") = a_base_a;
    register uint32_t b_base asm("s2") = b_base_a;
    register uint32_t c_base asm("s3") = c_base_a;
#if MM_FUSE
    /* Fused modes pack M | sA<<16 | sB<<24 into arg3 (matmul_fused_params.h);
     * the walk uses the unpacked M, the epilog re-derives the shifts from the
     * original packed arg (still warp-uniform) at its cold call site. */
    register uint32_t m      asm("s4") = m_a & MMF_M_MASK;
#else
    /* The RAW arg3 word: the walk bounds its rows by MM_ROWS(m), and the SM
     * share re-derives the slot round from it at each use (mm_common.h). */
    register uint32_t m      asm("s4") = m_a;
#endif
    register uint32_t n      asm("s5") = n_a;
    register uint32_t k      asm("s6") = k_a;
    register uint32_t m_row  asm("s7");
    register uint32_t n_col  asm("s8");
    /* Per-warp geometry, derived once from the identity CSRs. n_blocks columns
     * x m_bands rows of warps; this warp owns grid cell (mb, nb). */
    const uint32_t nw = gpu_num_warps();
    const uint32_t w = gpu_warp_id();
    const uint32_t n_blocks = nw < 4u ? nw : 4u;
    const uint32_t m_bands = nw / n_blocks;
    const uint32_t mb = w / n_blocks;
    const uint32_t nb = w - mb * n_blocks;
    /* SM tile M = 32*m_bands (16*m_bands at MM_MT16). */
    const uint32_t m_t = m_bands << (MM_MT16 ? 4 : 5);
    const uint32_t n_t = n_blocks << 5;                  /* SM tile N = 32*n_blocks */

#if MM_SHADOW_EPILOG
    /* Two accumulator parities per warp: slot q = 2*w + p at TMEM row
     * MM_PAR_ROWS*q (spec 7.1's 512-row TMEM = 8 warps x 2 x 32 rows). q is the
     * ONLY parity state the walk carries; the base register always names the
     * parity CURRENTLY being accumulated, which is also the parity the next
     * epilog reads at literals 0..MM_PAR_ROWS-1. */
    uint32_t q = w << 1;                                 /* p = 0 for tile 0 */
    mm_set_tmem_base_q(q);
#else
    /* Set-once TMEM base: the ONLY inter-warp branch. Warp w's 32-row output
     * region is TMEM rows 32*w..32*w+31; set the base to 32*w once, then the
     * shared body names literal rows 0..31 (gpu_set_tmem_base needs a compile-
     * time literal, hence a switch over literal arms). */
    switch (w) {
        case 0: gpu_set_tmem_base(0);   break;
        case 1: gpu_set_tmem_base(32);  break;
        case 2: gpu_set_tmem_base(64);  break;
        case 3: gpu_set_tmem_base(96);  break;
        case 4: gpu_set_tmem_base(128); break;
        case 5: gpu_set_tmem_base(160); break;
        case 6: gpu_set_tmem_base(192); break;
        case 7: gpu_set_tmem_base(224); break;
        default: break;
    }
#endif

    /* COLUMN-PARALLEL OVER THE SMs (mm_common.h): this SM walks the SM-tile
     * columns [mm_sm_col_lo, n_hi) of every M row. n_hi is pinned with the
     * rest of the walk state; the low bound is re-derived from the identity
     * CSRs at each use rather than carried, which keeps every loop bound out
     * of a spill. An SM whose share is empty (fewer tiles than SMs) stages
     * nothing and exits. */
    register uint32_t n_hi   asm("s0") = mm_sm_col_hi(n, n_t, m);
    if (mm_sm_col_lo(n, n_t, m) == n_hi) return 0;
    /* A band / B strip within a parity, with the CONTINUITY PHASE folded into
     * bit 13 (the 8192-B parity selector). a_off/b_off start at phase 0 for
     * tile 0 and are XOR-advanced by S&1 / R&1 at each tile boundary (below),
     * so the A/B parity SEQUENCE is globally continuous across SM tiles instead
     * of restarting at parity 0 each tile. This is what makes cross-tile
     * staging (staging tile t+1's round-0 buffers during tile t's last round)
     * safe for every K%64==0 shape — see the CROSS-TILE PIPELINE note below.
     * mb (bit 12) and the phase (bit 13) are disjoint bits, so a read XORs the
     * per-round parity selector into bit 13 while the band in bit 12 is
     * untouched; no new live round-loop state (a_off/b_off already existed). */
    uint32_t a_off = mb << 12;   /* warp A band @ super-strip (4096 B) | phase<<13 */
    uint32_t b_off = nb << 9;    /* warp B strip @ group slot nb*2 (512 B) | phase<<13 */

    /* COLD PROLOGUE (tile 0 only, phase 0): stage super-strip 0 -> A parity 0
     * and round-0 B -> B parity 0, so tile 0's round 0 has operands staged.
     * Every later tile's round-0 operands are instead staged by the PREVIOUS
     * tile's last-round cross-tile step (below), so the steady-state (m,n) walk
     * carries NO per-tile prologue staging and NO prologue barrier. Hoisting
     * tile 0's staging here (rather than an in-walk first-tile branch) keeps the
     * walk body branch-light. Visibility of this staging to tile 0's round-0
     * TMMAs is provided by that round's MM_STAGE_WAIT + BARRIER_vis (the first
     * wait/barrier pair that follows; under MM_SIMT_STAGE the wait is empty and
     * the barrier alone suffices). mm_stage_round0 picks full vs half strip 0
     * (full when k>=128; half at k<128 == K==64). */
    mm_stage_round0(a_base, b_base, 0u, mm_sm_col_lo(n, n_t, m), n, k, 0u, 16384u);

    /* Continuity-phase advance amounts. K-only, so walk-invariant and computed
     * ONCE: A flips its parity sequence when the super-strip count S=ceil(K/128)
     * is odd, B when the round count R=K/64 is odd. The single pair of locals is
     * used at BOTH the cross-tile a_dst/b_dst construction and the post-epilog
     * a_off/b_off advance, so the two can never drift bit-for-bit. */
    const uint32_t a_ph = MM_CONTINUITY_PHASE_A(k);
    const uint32_t b_ph = MM_CONTINUITY_PHASE_B(k);

#if MM_SHADOW_EPILOG
    /* SHADOW PROLOGUE (tile 0 only). Every LATER tile enters its body with its
     * accumulator parity already zeroed and its round-0 TMMA batch already in
     * the orchestrator FIFO (both enqueued by the predecessor's MM_SHADOW_LAUNCH
     * — that is what the epilog runs in the shadow of). Tile 0 has no
     * predecessor, so it is seeded here: zero parity 0, then promote the cold
     * prologue's staging with the round-0 MM_STAGE_WAIT + BARRIER_vis and issue
     * batch 0. This is the ONE barrier the walk owes outside the round loop; the
     * per-tile barrier count is unchanged at 2 per round (see the round-loop
     * invariant). */
    mm_tmemz();
    MM_STAGE_WAIT();
    __syncthreads();                    /* BARRIER_vis: tile 0 round-0 staging */
    MM_ISSUE_BATCH(a_off, 16384u + b_off, 0);
#endif

    /* Epilog call for the current (m_row, n_col) tile: identical in both walk
     * forms, so it is written once. */
#if MM_FUSE
#define MM_EPILOG_CALL()                                                      \
    mm_epilog_fused(c_base, m_row + (mb << (MM_MT16 ? 4 : 5)),                \
                    n_col + (nb << 5), n, m_a)
#else
#define MM_EPILOG_CALL()                                                      \
    mm_epilog(c_base + ((m_row + (mb << (MM_MT16 ? 4 : 5))) * n +             \
                        n_col + (nb << 5) + gpu_lane_id()) * 4u,              \
              n << 2)
#endif

    for (m_row = 0u; m_row < MM_ROWS(m); m_row += m_t) {
        for (n_col = mm_sm_col_lo(n, n_t, m); n_col < n_hi; n_col += n_t) {
            /* Cooperative K-strip loop with DECOUPLED double buffers, driven by
             * the wait_group double-buffer pattern (spec 2.5/9.1).
             *   SMEM: A region [0,16384) = 2 A-parities x 8192 B super-strips;
             *         B region [16384,32768) = 2 B-parities x 8192 B (4 strips).
             * A parity flips per 128-K super-strip (every 2 rounds), B parity
             * per round. Both selectors are recomputed from kb XOR the tile's
             * continuity phase held in a_off/b_off bit 13, so NO ping-pong state
             * is carried across the loop:
             *   A parity base = (a_off & 8192) ^ ((kb & 128) << 6)  -> 0 / 8192
             *   A K-half off  = (kb & 64) << 4                      -> 0 / 1024
             *     (K-half h selects k-tile group slots h*4..h*4+3, i.e. +1024)
             *   B parity base = (b_off & 8192) ^ ((kb & 64)  << 7)  -> 0 / 8192
             * (the read below folds a_off's band into the A parity base for
             * free: a_off ^ ((kb&128)<<6) yields band|parity in one XOR).
             *
             * WHY A PER-WARP WAIT PLUS TWO BARRIERS PER ROUND. Both per-warp
             * completion counters (outstanding-tensor for TWAIT, outstanding-
             * copy for CPWAIT) watch ONLY the issuing warp, but the A/B parities
             * are staged and read COOPERATIVELY (a band's 4 warps share an A
             * super-strip; a block's 2 warps share a B strip; the staging
             * descriptors are round-robined across all warps). So each round
             * needs all three:
             *   - MM_STAGE_WAIT (atop the round, engine builds only): the
             *     per-warp fact "the descriptors I enqueued for round r have
             *     LANDED in the scratchpad". Copies are asynchronous — nothing
             *     about having issued a CPASYNC says its bytes are there — so
             *     this is what the following barrier has to promote. (Under
             *     MM_SIMT_STAGE it is empty: SIMT stores complete at issue in
             *     program order, which is the fact the engine build must buy
             *     back with CPWAIT.)
             *   - BARRIER_vis (atop the round): converts those per-warp facts
             *     into the GLOBAL "every warp's round-r staging is complete",
             *     ordering it BEFORE any warp's batch-r TMMA can reach the
             *     array, so a TMMA never reads a half-staged parity. This is
             *     exactly the spec 5.7 promotion CPWAIT -> BARRIER -> read; the
             *     barrier's role is unchanged from the SIMT path, only the fact
             *     it promotes is.
             *     For round 0 it also orders the cross-tile / cold-prologue
             *     staging of THIS tile's round-0 operands (it is the first
             *     barrier after that staging, and the MM_STAGE_WAIT above it is
             *     the first wait), which is why there is no separate per-tile
             *     prologue barrier (see the CROSS-TILE PIPELINE paragraph below).
             *   - BARRIER_drain (before staging): gpu_twait_group(16) gives this
             *     warp the per-warp fact "my batch r-1 is done"; the barrier
             *     converts 8 such per-warp facts into the GLOBAL "all warps'
             *     batch r-1 is done" that staging needs before overwriting the
             *     parity batch r-1 was reading. It (a) frees the B parity round
             *     r+1 overwrites [last read at r-1] and (b) on even rounds frees
             *     the A parity super-strip j+1 overwrites [last read by
             *     super-strip j-1 at rounds 2j-2/2j-1, all <= 2j-1 and so
             *     drained here]. Neither barrier idles the array: batch r is
             *     already queued in the FIFO (issued above) when the drain wait
             *     runs, so the array streams batch r-1 then batch r across both
             *     syncs instead of going empty at the round boundary.
             *
             * WAR SAFETY UNDER ASYNC STAGING. BARRIER_drain protects a parity
             * from being overwritten while a TMMA still reads it, and that
             * argument survives the move to the engine UNCHANGED, because the
             * engine cannot write ahead of its descriptor: a CPASYNC's SMEM
             * writes strictly FOLLOW its enqueue (spec 4.6.2 — the row walker
             * only starts on a descriptor once it is in the command FIFO), and
             * every staging CPASYNC in this loop is issued AFTER BARRIER_drain.
             * So "descriptor enqueued after the drain barrier" gives exactly
             * what "SHST issued after the drain barrier" gave: no write to the
             * parity can precede the global drain of the batches that read it.
             * What the engine does NOT preserve is the converse (RAW) fact —
             * a SIMT store was complete the moment it issued, an engine write
             * is not — and that is precisely the gap MM_STAGE_WAIT fills before
             * BARRIER_vis. Nothing else about the parity algebra changes: the
             * regions, the parity selectors and the continuity phase are the
             * same bytes and the same schedule in both builds.
             * Note also that the round's TMMAs read the OTHER parity from the
             * one being staged, so an in-flight engine write and an in-flight
             * tensor stream never touch the same words — the spec 5.7 read-
             * during-write hazard (which the engine's write-port grant does NOT
             * resolve) is avoided structurally by the double buffering, exactly
             * as it was for concurrent SHSTs.
             *
             * CROSS-TILE PIPELINE. The LAST round's [drain barrier -> stage]
             * slot stages nothing for THIS tile (no next round), so it stages
             * the NEXT tile's round-0 A super-strip 0 + round-0 B into the
             * CONTINUITY parities, overlapping the epilog and eliminating the
             * array-idle bubble at the tile boundary. Safety rests on the
             * continuity phase: the next tile's round 0 reads A parity
             * P_A = A_phase ^ (S&1) and B parity P_B = B_phase ^ (R&1) (local
             * super-strip/round index 0), where S = ceil(K/128) super-strips and
             * R = K/64 rounds per tile. Within THIS tile the last batch that
             * reads P_A is super-strip S-2's high half at round 2S-3, and the
             * last batch that reads P_B is round R-2 -- BOTH <= R-2 for every
             * shape:
             *   K%128==0 (S super-strips, R=2S rounds): last round R-1=2S-1;
             *     A last read 2S-3 = R-3, B last read R-2. Continuity moves the
             *     next tile OFF the parity the in-flight final batch (round R-1,
             *     which reads super-strip S-1 = P_A^1 and round R-1 = P_B^1) is
             *     still using -- WITHOUT it an odd S (e.g. K=384: S=3) would put
             *     super-strip S-1 back on parity 0 and the cross-tile stage would
             *     clobber it.
             *   K%128==64 (tail; S=ceil(K/128), R=2S-1 odd, last round even):
             *     A last read of P_A is super-strip S-2 high half at 2S-3 = R-2,
             *     B last read R-2. The tail's last super-strip S-1 is a HALF on
             *     parity P_A^1, never touched by the cross-tile stage.
             *   K==64 (single round, S=R=1): P_A/P_B are the OTHER parity, last
             *     read by tile t-1 (fully drained), never by this tile
             *     (2S-3 = R-2 = -1 < 0). The structure degenerates correctly:
             *     every round is a last round.
             * In all cases the parity the cross-tile stage overwrites was last
             * read at batch <= R-2, and this round's (round R-1's) BARRIER_drain
             * globally drains all batches <= R-2. So the overwrite is safe --
             * and by the WAR-SAFETY note above, equally safe when the overwrite
             * is an engine descriptor enqueued at that point rather than a run
             * of SHSTs. The cross-tile descriptors additionally get the whole
             * epilog (32 TMEMRD + store pairs) as free copy latency before the
             * next tile's round-0 MM_STAGE_WAIT looks at them -- EXCEPT under
             * MM_SHADOW_EPILOG, which needs those bytes visible BEFORE the
             * epilog (that is what its shadow launch reads), so there the wait
             * and its barrier sit ahead of the epilog and the copy latency
             * overlaps the tail of this tile's last TMMA batch instead. */
#if !MM_SHADOW_EPILOG
            mm_tmemz();
            for (uint32_t kb = 0u; kb < k; kb += 64u) {
                MM_STAGE_WAIT();  /* my round-r copies have landed in SMEM */
                __syncthreads();  /* BARRIER_vis: round-r staging visible */
                const uint32_t a_cur =
                    (a_off ^ ((kb & 128u) << 6)) + ((kb & 64u) << 4);
                const uint32_t b_cur =
                    16384u + (b_off ^ ((kb & 64u) << 7));
                MM_ISSUE_BATCH(a_cur, b_cur, 0);
                gpu_twait_group(MM_TMMA_BATCH);  /* batch r queued; batch r-1 done */
                __syncthreads();  /* BARRIER_drain: ALL warps' batch r-1 done */
                if (kb + 64u < k) {
                    /* NOT the last round: stage THIS tile's next round. B every
                     * round into the other B parity; A on even rounds into the
                     * other A parity (full line, or half for the ragged tail).
                     * Written out rather than routed through MM_STAGE_ROUND
                     * (defined above, and compiled out entirely at
                     * MM_SHADOW_EPILOG=0): the two forms are semantically
                     * identical but the
                     * macro's expansion perturbs -O1's allocation here, and
                     * this path must stay byte-identical to the pre-
                     * MM_SHADOW_EPILOG build (verified by objcopy). */
                    mm_stage_b(b_base, n_col, n, kb + 64u,
                               16384u + ((b_off & 8192u) ^ (((kb + 64u) & 64u) << 7)));
                    if ((kb & 64u) == 0u) {
                        const uint32_t s = kb + 128u;   /* next super-strip base K */
                        if (s < k) {
                            const uint32_t a_next =
                                (a_off & 8192u) ^ ((s & 128u) << 6);
                            mm_stage_a_auto(a_base, m_row, k, s, a_next);
                        }
                    }
                } else {
                    /* LAST round: cross-tile stage the NEXT tile's round-0
                     * operands into the continuity parities, unless this is the
                     * final tile. Next-tile bases are recomputed here (cold path)
                     * and the phase amounts reuse the walk-invariant a_ph/b_ph.
                     * The allocator does hoist a_dst into a callee-saved register
                     * live across the round loop, which is harmless -- the hot
                     * round loop stays spill-free (see the .div.s hot-path
                     * check). */
                    uint32_t n_col_next = n_col + n_t;
                    uint32_t m_row_next = m_row;
                    if (n_col_next >= n_hi) { n_col_next = mm_sm_col_lo(n, n_t, m); m_row_next = m_row + m_t; }
                    if (m_row_next < MM_ROWS(m)) { /* uniform: skip on final tile */
                        const uint32_t a_dst = (a_off & 8192u) ^ a_ph;
                        const uint32_t b_dst = 16384u + ((b_off & 8192u) ^ b_ph);
                        mm_stage_round0(a_base, b_base, m_row_next, n_col_next,
                                        n, k, a_dst, b_dst);
                    }
                }
            }

            MM_EPILOG_CALL();
            /* Advance the continuity phase for the next tile: A by S&1 (odd
             * super-strip count flips the A parity sequence), B by R&1 — the
             * same a_ph/b_ph used to build the cross-tile a_dst/b_dst above, so
             * the two sites stay bit-identical. */
            a_off ^= a_ph;
            b_off ^= b_ph;
#else       /* MM_SHADOW_EPILOG: the ROTATED round loop (see the file header) */
            /* Tile entry invariant: this tile's parity is zeroed and its
             * round-0 batch is ALREADY in the FIFO (prologue, or the previous
             * tile's MM_SHADOW_LAUNCH). The loop body is the SAME six steps in
             * the same global order as the single-parity form above, merely
             * re-associated so that "issue batch r+1" is the tail of iteration
             * r rather than the head of iteration r+1:
             *     ... T, Bd, S(r+1), W, Bv, I(r+1) | T, Bd, S(r+2), W, Bv, ...
             * Consequently every WAR/RAW argument in the round-loop invariant
             * above carries over verbatim (same instructions, same order, same
             * barrier count of 2 per round). */
            for (uint32_t kb = 0u; kb + 64u < k; kb += 64u) {
                gpu_twait_group(MM_TMMA_BATCH); /* batch r queued; batch r-1 done */
                __syncthreads();  /* BARRIER_drain: ALL warps' batch r-1 done */
                const uint32_t kn = kb + 64u;
                MM_STAGE_ROUND(kn);
                MM_STAGE_WAIT();  /* my round-(r+1) copies have landed in SMEM */
                __syncthreads();  /* BARRIER_vis: round-(r+1) staging visible */
                const uint32_t a_cur =
                    (a_off ^ ((kn & 128u) << 6)) + ((kn & 64u) << 4);
                const uint32_t b_cur =
                    16384u + (b_off ^ ((kn & 64u) << 7));
                MM_ISSUE_BATCH(a_cur, b_cur, 0);
            }
            /* Last round's drain barrier (the loop above exits with round R-1's
             * batch queued), then the cross-tile stage — unchanged in placement
             * and in its WAR argument. */
            gpu_twait_group(MM_TMMA_BATCH);
            __syncthreads();      /* BARRIER_drain: ALL warps' batch R-2 done */
            uint32_t n_col_next = n_col + n_t;
            uint32_t m_row_next = m_row;
            if (n_col_next >= n_hi) { n_col_next = mm_sm_col_lo(n, n_t, m); m_row_next = m_row + m_t; }
            const uint32_t more = (uint32_t)(m_row_next < MM_ROWS(m));  /* warp-uniform */
            if (more != 0u) {
                mm_stage_round0(a_base, b_base, m_row_next, n_col_next, n, k,
                                (a_off & 8192u) ^ a_ph,
                                16384u + ((b_off & 8192u) ^ b_ph));
                MM_STAGE_WAIT();
                __syncthreads();  /* BARRIER_vis: NEXT tile's round-0 staging */
                /* Advance the continuity phase, then launch the next tile into
                 * the OTHER parity. The base register still names THIS tile's
                 * parity, so the other one is +MM_PAR_ROWS when the current
                 * parity is the low half of the warp's 2*MM_PAR_ROWS-row region
                 * and -MM_PAR_ROWS when it is the high half (the negative form
                 * resolves through the spec 7.1 wrap-once rule). Both arms are
                 * selected by the warp-UNIFORM parity bit of q. */
                a_off ^= a_ph;
                b_off ^= b_ph;
                if ((q & 1u) == 0u) {
                    mm_shadow_launch_hi(a_off, 16384u + b_off);
                } else {
                    mm_shadow_launch_lo(a_off, 16384u + b_off);
                }
            } else {
                gpu_twait();      /* final tile: nothing to shadow, full drain */
            }
            MM_EPILOG_CALL();     /* reads this tile's parity at literals 0..31 */
            if (more != 0u) {
                q ^= 1u;
                mm_set_tmem_base_q(q);
            }
#endif  /* MM_SHADOW_EPILOG */
        }
    }
#undef MM_EPILOG_CALL

    return 0;
}
