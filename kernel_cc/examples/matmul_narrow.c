/* ============================================================================
 * matmul_narrow.c — the WARP-SPECIALIZED NARROW-M tensor-core matmul: warp 0
 * steers the whole 16x128 SM tile, warps 1..3 drain the previous tile's raw
 * int32 epilog inside the array's compute window. The SMEM map, the staging
 * descriptor builders, the TMEM base-switch machinery and the epilog body are
 * shared with the other matmul shapes and live in mm_common.h. This file has
 * NO build knobs.
 *
 * WHY A THIRD SHAPE. Decode-step and last-token GEMMs have M <= 16, so the
 * 64-row SM tile of matmul_gemm.c would pad 4x of the tensor array away. The
 * data-parallel MM_MT16 arm of matmul_legacy.c serves that M today at a 16x128
 * SM tile, but it pays two collective barriers per K-strip round and runs its
 * writeback with the array idle. This file keeps the MT16 GEOMETRY EXACTLY —
 * same SMEM map, same descriptors, same swizzle, same bytes — and replaces the
 * barriered data-parallel loop with the role split of the warp-specialized
 * shape, so the epilog of SM tile N-1 executes inside the array window of SM
 * tile N and the round loop carries no barrier at all.
 *
 *   - WARP 0, the STEERING warp, owns the WHOLE 16x128 SM tile. It issues every
 *     CPSHAPE/CPASYNC descriptor (A and B, both SMEM parities — the round-robin
 *     partition collapses into one warp), every TMEMZ/TMMA of the tile, and
 *     every CPWAIT/TWAIT. It never runs an epilog.
 *   - WARPS 1..3, the EPILOG FLEET, issue no tensor op at all. After each
 *     per-tile barrier they drain the OTHER TMEM parity — the tile the steering
 *     warp finished one iteration ago — via TMEMRD + raw int32 C stores.
 *
 * The shape requires num_warps == 4 (1 steering + 3 fleet, host-enforced by
 * matmul_shared_cc_bench --narrow). Its output contract is M % 16 == 0,
 * N % 128 == 0, K % 64 == 0, and its C bytes are bit-identical to the
 * data-parallel MM_MT16 build's for every such shape.
 *
 * SMEM MAP — the MT16 one, unchanged (mm_common.h). 32,768 B exactly:
 *   - A region [0, 16,384): two 8,192-B parities. The SM tile is a single
 *     16-row M-row-group (m_bands = 1), so a parity holds one 16-row x 128-K
 *     super-strip staged as ONE {R=16, L=128, S=k} TILE descriptor — 2,048 B of
 *     the parity, spanning tile slots 0..7 of the group. The A parity flips
 *     every TWO rounds (round 2j reads k-tiles 0..3, round 2j+1 k-tiles 4..7),
 *     so each A cache line is fetched exactly once (w_A = 1).
 *   - B region [16,384, 32,768): two 8,192-B parities, each holding one round's
 *     64 k-rows x 128 N-bytes as FOUR {R=16, L=128, S=n} descriptors, k-tile
 *     group t at +t*2,048. The B parity flips every round.
 * Both parity selectors are recomputed from the round index kb XOR a per-tile
 * CONTINUITY PHASE held in bit 13 of a_off/b_off (A flips its sequence when
 * S = ceil(K/128) is odd, B when R = K/64 is odd), so the parity sequence is
 * globally continuous across SM tiles and the cross-tile stage below can never
 * clobber a parity an in-flight batch is still reading. The ragged K%128==64
 * super-strip is the SAME A descriptor with L = 64 (tile slots 0..3; slots 4..7
 * are never read), so A staging stays a single code path.
 *
 * TMEM MAP (spec 7.1's 512-row TMEM). A 16x128 int32 SM tile is 16 rows x 4
 * column-blocks of 32 = 64 TMEM rows. Two parities ping-pong per tile, so the
 * shape occupies 128 of the 512 physical rows: parity p at rows 64p..64p+63,
 * sub-tile s (the 16x32 block at output column offset 32s) at rows
 * 64p + 16s .. +15. Two addressing modes over that one map, both reached
 * through mm_set_tmem_base_q(q) at base MM_PAR_ROWS*q = 16q:
 *   - The steering warp latches the base ONCE PER TILE to 64p (q = 4p) and then
 *     names every row-group with an ABSOLUTE in-parity literal 16s, s = 0..3.
 *     Four literals cover the whole tile.
 *   - The fleet re-latches per 16-row SUB-TILE (q = 4p + s) and reuses the
 *     unchanged base-relative mm_epilog body at literals 0..15. Cross-warp
 *     readback of rows another warp wrote is exactly the spec 2.5/7.1
 *     TWAIT -> BARRIER -> TMEMRD idiom.
 *
 * A-TILE-MAJOR ISSUE ORDER (a design REQUIREMENT, not a tuning choice). The
 * streamer's operand staging buffer holds ONE activation tile, so a TMMA whose
 * a_base equals the buffered one skips its A refetch (spec 4.6.1). The
 * data-parallel MT16 form is B-MAJOR within each warp's MM_TMMA8 batch (one A
 * tile feeding a LO/HI pair, then the next A tile), which floors reuse at 50%.
 * A single tensor issuer makes the ordering ITS OWN: for each A tile (16 M-rows
 * x 16 K) this kernel issues the ops of ALL FOUR N-blocks back to back — 8
 * consecutive TMMAs with an identical a_base — so reuse is a STRUCTURAL
 * 7/8 = 87.5%. A round is 4 A tiles x 8 = 32 TMMAs; the k-tile dimension is a
 * real loop, because a k-tile step only moves the two GPR operand cursors,
 * while the N-block dimension cannot be, because the TMEM row must be a
 * compile-time literal.
 *
 * SYNCHRONIZATION — ONE all-warp BARRIER per SM tile, no new hardware. The
 * steering warp's barrier sits at the BOTTOM of its tile body, the fleet's at
 * the TOP of its own, so barrier k separates "steering finished tile k" from
 * "fleet drains tile k". Between barrier k and barrier k+1 the steering warp
 * computes tile k+1 into parity (k+1)&1 while the fleet drains parity k&1.
 *   BARRIER-COUNT INVARIANT (deadlock-critical under spec 4.9). Both role
 *     bodies walk the SAME warp-uniform (m_row, n_col) nest and execute
 *     EXACTLY ONE __syncthreads() per iteration and NONE anywhere else — no
 *     prologue barrier, no tail barrier, no barrier inside any helper. Both
 *     therefore arrive N_tiles times. The steering warp then exits; the fleet's
 *     final epilog runs after the last barrier, so it needs no partner.
 *   RAW (steering's writes -> fleet's reads). The steering warp arrives at
 *     barrier k having issued NOTHING for tile k+1 (it cannot: tile k+1's
 *     parity is the one the fleet is reading until it arrives). There is
 *     therefore no newer prefix for a wait_group threshold to hold in flight,
 *     and the only threshold that proves tile k's writes retired is ZERO: the
 *     drain is a full gpu_twait(). This costs nothing here — TWAIT 0 idles the
 *     WARP while the array keeps draining the backlog, and the warp has no
 *     other work left (tile k+1's round-0 operands were already staged by the
 *     cross-tile CPASYNCs above it).
 *   WAR (fleet's reads -> steering's next writes). On release from barrier k
 *     the steering warp begins writing parity (k+1)&1 = the parity the fleet
 *     read for tile k-1. Every one of those TMEMRDs was ISSUED before the
 *     fleet arrived, and BARRIER gates issue (spec 4.9), so in issue order —
 *     which is the order the functional model applies TMEM effects — the reads
 *     all precede the writes. See the RTL obligation in spec 7.1: a TMEMRD
 *     reads TMEM in its execute stage, while a post-release TMEMZ must still
 *     traverse operand collect, the orchestrator FIFO and the array schedule
 *     before its write commits, so the hardware window is wide, not tight.
 *   ROUND-INTERNAL VISIBILITY NEEDS NO BARRIER. The two per-round barriers of
 *     the data-parallel form exist only because staging and consumption are
 *     split across warps: BARRIER_vis promoted each warp's CPWAIT to "every
 *     warp's staging landed", BARRIER_drain promoted each warp's TWAIT to
 *     "every warp's batch retired". With ONE issuer both facts are already
 *     per-warp facts.
 *       WAR (consumption -> restaging) IS THE ROUND'S FIRST ACT. Round r opens
 *       on a FULL gpu_twait(), which retires batch r-1 and with it every older
 *       reader of the SMEM parities the enqueue below overwrites: B flips per
 *       round, so staging r+1 lands in the parity batch r-1 read, and A flips
 *       per two rounds, so a super-strip enqueue lands in the parity batches
 *       r-1 and r-2 read. A THRESHOLD twait_group CANNOT SUBSTITUTE AT THIS
 *       POINT. Batch r has not been issued yet when the wait executes, so batch
 *       r-1 is the NEWEST outstanding batch and any nonzero threshold is
 *       satisfied while r-1 is still streaming operands out of exactly the
 *       parity the enqueue is about to overwrite — a silent wrong answer, not a
 *       stall. Zero is the only sufficient threshold, and it is cheap: TWAIT 0
 *       idles the WARP, and by the argument in ROUND-LOOP STAGING DEPTH below
 *       the array has normally drained the backlog before the warp arrives.
 *       RAW (staging -> consumption) IS THE ROUND'S LAST WAIT. Round r+1's
 *       descriptors are enqueued BEFORE the wait for round r's, so the wait is
 *       a THRESHOLD one: gpu_cp_wait_group(D), with D the literal descriptor
 *       count JUST enqueued, releases once at most D copies remain outstanding,
 *       and per-warp in-order descriptor completion (spec 5.7) makes those D
 *       exactly the ones just enqueued — so everything older, round r's staging
 *       included, has landed in the scratchpad. This warp is the only enqueuer
 *       and the only consumer, so no BARRIER_vis promotion is needed. D is a
 *       compile-time literal per round flavor (B-only round 4; B + A-super-strip
 *       round 5; the last round's cross-tile round-0 stage 5), which is what the
 *       intrinsic's "i" constraint requires; the final tile's last round stages
 *       nothing and uses the full gpu_cp_wait().
 *
 * ROUND-LOOP STAGING DEPTH — TWO ROUNDS IN FLIGHT. The steering warp enqueues
 * round r+1's descriptors BEFORE waiting for round r's, so the copy engine
 * already holds the next round's work at the moment it finishes the current
 * round's and its descriptor queue never empties. The round is
 *
 *     gpu_twait()  ->  enqueue r+1  ->  gpu_cp_wait_group(D)  ->  issue batch r
 *
 * and the engine sees a handoff at the TOP of every round instead of a refill
 * after the array has already consumed what was fetched. This is the maximum
 * depth two SMEM parities admit: staging r+2 would target the parity batch r is
 * reading, so more depth needs a third parity, which does not fit the 32 KB map.
 *   THE PER-ROUND ARRAY DRAIN IS THE RESIDUAL, NOT A COST. Fetch time per round
 *   exceeds array time per round at this narrow M, so the array must idle that
 *   margin somewhere whatever the loop shape is. In steady state batch r-1
 *   retires BEFORE staging r lands, so the opening gpu_twait() releases early
 *   and the bubble is that fetch/array margin plus this warp's short serial
 *   window (the enqueue), not an added serialization.
 *   PEELS. Round 0 opens against an empty array — the tile boundary below ends
 *   on a full drain — so its twait is free, and the round-0 operands its
 *   cp_wait_group covers were staged by the previous tile's cross-tile step, or
 *   for tile 0 by the cold prologue. The LAST round has no r+1 to stage, and the
 *   cross-tile stage of the NEXT tile's round-0 operands takes that slot,
 *   unchanged in role; on the final tile there is nothing to stage and the wait
 *   degenerates to the full gpu_cp_wait(). K = 64 (R = 1) is all peel — its one
 *   round is a last round — and K = 128 (R = 2) is round 0 plus a last round
 *   with no interior round between them.
 *   CROSS-TILE WAR IS TRIVIAL AT THIS ENQUEUE POINT. The cross-tile stage sits
 *   after the last round's full twait and BEFORE the last round's batch is
 *   issued, so at the moment those descriptors are enqueued this warp — the only
 *   tensor issuer in the shape — has NOTHING in flight, and no parity can be
 *   under an in-flight read. The continuity phase is still what keeps the
 *   written parities distinct from the ones the last round's batch is about to
 *   read: B flips per round and A per two, so advancing the phase by (R&1) and
 *   (S&1) sends the next tile's round 0 to the opposite parity of each pair.
 *
 * OUTSTANDING-COUNTER BUDGET. Concentrating a whole SM tile on one warp puts 32
 * TMMAs per round plus 64 TMEMZ per tile on a single outstanding-tensor
 * counter. That counter is a uint8 (spec 8), but it CANNOT overflow: the
 * scheduler's tensor-FIFO occupancy gate (spec 4.3) blocks issue while
 * fifo_size + in_flight + 1 > tensor_fifo_depth, and the FIFO pops only at
 * completion, so the total in-flight count — which with a single issuer IS this
 * warp's counter — is hard-capped at tensor_fifo_depth (128 by default, and
 * SimConfig::validate() enforces <= 255). A tile's whole 64-row zeroing is
 * issued as ONE BURST rather than split into lazy bands: 64 ops is a quarter of
 * the 64x128 shape's per-tile zeroing, small enough that the FIFO-occupancy gate
 * is not the binding cost here.
 *   WHERE THE BURST SITS IN ROUND 0, and why. TMEMZ reads no SMEM, so it has no
 *   staging dependence and is free to sit anywhere in the round; program order
 *   plus the orchestrator's per-warp in-order retirement (spec 4.6.1) is the
 *   whole ordering story against the accumulation that follows. What it must NOT
 *   do is sit between the round's opening twait and the descriptor enqueue: 64
 *   serial issue slots there would delay the engine handoff that this loop shape
 *   exists to make early, idling the fetcher exactly where it is the bottleneck.
 *   It therefore sits AFTER the round-0 gpu_cp_wait_group, immediately ahead of
 *   batch 0 — where it costs nothing, because round 0's twait leaves the array
 *   EMPTY, so the burst fills a real array bubble instead of displacing TMMA
 *   work.
 *
 * ROLE BLENDING IS NOT DONE HERE. Giving the steering warp a share of the drain
 * (4 sub-tiles over 4 warps instead of 4 over 3) was measured and REJECTED in
 * the 64x128 shape — see the ROLE-BLENDING note in matmul_gemm.c — because it
 * puts a whole sub-tile on the steering warp's serial tail while the fleet was
 * never the critical path. The same structure holds here, so the fleet's
 * critical warp (warp 1) drains two sub-tiles and warp 0 drains none.
 *
 * REGISTER DISCIPLINE. Built at -O1 with REQUIRE_SPILL_INTERLEAVE (see the
 * register-discipline note in mm_common.h). The hot round loop — TWAIT, the
 * staging calls, CPWAIT, the 32 TMMAs — is spill-free; the walk's cold tile-boundary
 * path reloads a handful of walk-invariant values from the interleave arena,
 * each a single coalesced line for the whole warp.
 * ============================================================================ */
#define MM_WARP_SPEC 1
/* The MT16 geometry selector: 16-row accumulator granule (MM_PAR_ROWS), the
 * single-M-row-group A staging layout, and the 16-row epilog body. This file
 * uses it as a GEOMETRY choice, not as the data-parallel variant axis it names
 * in matmul_legacy.c — nothing of that shape's round structure is reachable
 * here, since MM_WARP_SPEC selects the role-split bodies throughout. */
#define MM_MT16 1
#include "mm_common.h"
#if MM_FUSE || MM_SIMT_STAGE || MM_SHADOW_EPILOG
#error "matmul_narrow.c is a distinct execution shape: it composes with none of MM_FUSE / MM_SIMT_STAGE / MM_SHADOW_EPILOG"
#endif

/* Fixed SM-tile geometry. The warps no longer form an output grid, so the tile
 * is the same whatever the warp count; the role split is what needs exactly 4. */
#define MM_NW_TILE_M 16u
#define MM_NW_TILE_N 128u
/* Sub-tiles of the SM tile: 16(M) x 32(N) column blocks, one TMEM row-group
 * each. The fleet's drain unit and the steering warp's TMMA row literal 16*s. */
#define MM_NW_SUBTILES 4u
/* Fleet warps (all but the steering warp). 4 sub-tiles over 3 warps by the
 * stride-3 partition, so warp 1 drains two and warps 2..3 one each. */
#define MM_NW_FLEET_WARPS 3u

/* Steering-warp A staging: the ONE TILE descriptor of an A super-strip. The SM
 * tile is a single 16-row M-row-group, so the cooperative mm_stage_a_auto's
 * per-group loop and its round-robin stride both collapse away. L = 128 for a
 * full super-strip, L = 64 for the ragged K%128==64 tail — the SAME descriptor,
 * selected branchlessly (gpu_select) so the divergence pass sees no branch on
 * this warp-uniform predicate. NOINLINE so the body exists once for its two
 * call sites. */
GPU_NOINLINE void mm_nw_stage_a(uint32_t a_base, uint32_t m_row, uint32_t k,
                                uint32_t kb, uint32_t dst) {
    const uint32_t row_bytes = gpu_select((k - kb) >> 7, 128u, 64u);
    gpu_cp_shape(k, MM_TILE_R16 | row_bytes);
    gpu_cp_async(a_base + m_row * k + kb, dst);
}

/* Round-0 operands of the SM tile at (m_row, n_col): super-strip 0 and the
 * round-0 B strips. Shared by tile 0's cold prologue and every later tile's
 * last-round cross-tile stage. */
GPU_INLINE void mm_nw_stage_round0(uint32_t a_base, uint32_t b_base,
                                   uint32_t m_row, uint32_t n_col,
                                   uint32_t n, uint32_t k,
                                   uint32_t a_dst, uint32_t b_dst) {
    mm_nw_stage_a(a_base, m_row, k, 0u, a_dst);
    mm_stage_b_single(b_base, n_col, n, 0u, b_dst);
}

/* Zero the tile's 64 accumulator rows at the currently latched parity base,
 * named by absolute in-parity literals. NOINLINE so the 64 immediate TMEMZs
 * exist once for both parities. */
GPU_NOINLINE void mm_nw_zero_tile(void) {
    MM_TMEMZ_LO16(0);
    MM_TMEMZ_LO16(16);
    MM_TMEMZ_LO16(32);
    MM_TMEMZ_LO16(48);
}

/* ONE A TILE, ALL FOUR N-BLOCKS — the A-tile-major unit (see the file header).
 * A is the rs1 operand of every TMMA here, so all eight ops share one a_base
 * and the streamer's single-entry activation buffer hits on seven of them.
 * B_ADDR is the k-tile group's base; N-block nb sits 512 B further on (its LO
 * tile) with the HI tile another 256 B up, and accumulates into the absolute
 * in-parity row literal 16*nb. */
#define MM_NW_ATILE(A_ADDR, B_ADDR) do {                                      \
    gpu_tmma_lo((A_ADDR), (B_ADDR),          0);                              \
    gpu_tmma_hi((A_ADDR), (B_ADDR) +  256u,  0);                              \
    gpu_tmma_lo((A_ADDR), (B_ADDR) +  512u, 16);                              \
    gpu_tmma_hi((A_ADDR), (B_ADDR) +  768u, 16);                              \
    gpu_tmma_lo((A_ADDR), (B_ADDR) + 1024u, 32);                              \
    gpu_tmma_hi((A_ADDR), (B_ADDR) + 1280u, 32);                              \
    gpu_tmma_lo((A_ADDR), (B_ADDR) + 1536u, 48);                              \
    gpu_tmma_hi((A_ADDR), (B_ADDR) + 1792u, 48);                              \
} while (0)

/* One round of the whole 16x128 SM tile: MM_NW_ROUND_OPS TMMAs in A-tile-major
 * order over the round's four k-tiles. A k-tile step moves only the two GPR
 * cursors (A by one 256-B tile, B by one 2,048-B k-tile group), so this stays a
 * real loop. NOINLINE so its operand cursors are allocated independently of the
 * walk's pinned state. Both parameters are warp-uniform (a0-a1 at entry), so
 * the divergence pass prunes the guard and the TMMA stream runs at a full
 * active mask. */
GPU_NOINLINE void mm_nw_issue_round(uint32_t a_cur, uint32_t b_cur) {
    uint32_t a_ = a_cur;
    uint32_t b_ = b_cur;
    for (uint32_t t_ = 0u; t_ < 4u; ++t_) {
        MM_NW_ATILE(a_, b_);
        a_ += 256u;
        b_ += 2048u;
    }
}

/* THE STEERING WARP (warp 0). Owns every descriptor, every TMEM write and every
 * wait of every SM tile; runs no epilog. Its barrier is the LAST thing in each
 * tile iteration. The barrier-count invariant and the RAW/WAR proofs are in the
 * SYNCHRONIZATION note in the file header; the comments below only annotate the
 * code that implements them. */
GPU_NOINLINE void mm_nw_steer(uint32_t a_base, uint32_t b_base,
                              uint32_t m, uint32_t n, uint32_t k) {
    /* Continuity-phase advance amounts: A flips its parity sequence when
     * S = ceil(K/128) is odd, B when R = K/64 is odd, keeping the parity
     * sequence globally continuous across SM tiles so the cross-tile stage can
     * never clobber a parity an in-flight batch is still reading. K-only, so
     * walk-invariant and computed once. */
    const uint32_t a_ph = MM_CONTINUITY_PHASE_A(k);
    const uint32_t b_ph = MM_CONTINUITY_PHASE_B(k);
    /* a_off/b_off carry ONLY the continuity phase (bit 13): the band and strip
     * bits the data-parallel form keeps here are a warp's share of the tile,
     * and this warp's share is the whole tile. */
    uint32_t a_off = 0u;
    uint32_t b_off = 0u;
    uint32_t qpar = 0u;               /* 4*parity: TMEM base 64*parity */

    /* Cold prologue (tile 0 only): every later tile's round-0 operands are
     * staged by its predecessor's cross-tile step below. */
    mm_nw_stage_round0(a_base, b_base, 0u, 0u, n, k, 0u, 16384u);

    for (uint32_t m_row = 0u; m_row < m; m_row += MM_NW_TILE_M) {
        for (uint32_t n_col = 0u; n_col < n; n_col += MM_NW_TILE_N) {
            /* Name this tile's parity; every row literal below is absolute
             * within it (0..63). */
            mm_set_tmem_base_q(qpar);
            for (uint32_t kb = 0u; kb < k; kb += 64u) {
                /* Batch kb-64 has retired, so nothing is left reading the SMEM
                 * parities the enqueue below overwrites. Only the FULL drain
                 * proves that here — batch kb is not issued until the bottom of
                 * this body, so kb-64 is the NEWEST outstanding batch and every
                 * nonzero threshold leaves it in flight. At kb == 0 the tile
                 * boundary below already drained, so this is free. */
                gpu_twait();
                if (kb + 64u < k) {
                    /* NOT the last round: stage THIS tile's next round while the
                     * engine is still fetching this round's, so its descriptor
                     * queue never empties. B every round into the other B
                     * parity; A on even rounds into the other A parity (full
                     * line, or the L=64 ragged tail). */
                    mm_stage_b_single(b_base, n_col, n, kb + 64u,
                                      16384u + ((b_off & 8192u) ^
                                                (((kb + 64u) & 64u) << 7)));
                    if ((kb & 64u) == 0u && kb + 128u < k) {
                        mm_nw_stage_a(a_base, m_row, k, kb + 128u,
                                      (a_off & 8192u) ^
                                          (((kb + 128u) & 128u) << 6));
                        /* 4 B + 1 A descriptors just enqueued; leaving exactly
                         * those outstanding proves round kb's staging landed. */
                        gpu_cp_wait_group(5);
                    } else {
                        gpu_cp_wait_group(4);  /* 4 B descriptors */
                    }
                } else {
                    /* Last round: the cross-tile stage of the NEXT tile's
                     * round-0 operands takes the r+1 slot, so those copies ride
                     * this round's array time and the barrier below as free
                     * latency. WAR is trivial at this point — the twait above
                     * drained, and this round's batch is not issued yet, so this
                     * warp has NOTHING in flight. The continuity phase is what
                     * keeps the written parities off the ones the batch below is
                     * about to read. K=64 (S=R=1) degenerates correctly: its one
                     * round is a last round, and the parities written were last
                     * read by the PREVIOUS SM tile. */
                    uint32_t n_col_next = n_col + MM_NW_TILE_N;
                    uint32_t m_row_next = m_row;
                    if (n_col_next >= n) {
                        n_col_next = 0u;
                        m_row_next = m_row + MM_NW_TILE_M;
                    }
                    if (m_row_next < m) {
                        mm_nw_stage_round0(a_base, b_base, m_row_next,
                                           n_col_next, n, k,
                                           (a_off & 8192u) ^ a_ph,
                                           16384u + ((b_off & 8192u) ^ b_ph));
                        gpu_cp_wait_group(5);  /* 1 A + 4 B descriptors */
                    } else {
                        /* Final tile: nothing left to stage, so the threshold
                         * that proves this round's operands landed is zero. */
                        gpu_cp_wait();
                    }
                }
                /* The tile's zeroing sits HERE — after the enqueue, so it cannot
                 * delay the engine handoff, and ahead of the accumulation, which
                 * program order plus in-order retirement (spec 4.6.1) is enough
                 * to order. Round 0's twait left the array empty, so the burst
                 * fills a bubble. */
                if (kb == 0u) { mm_nw_zero_tile(); }
                /* A parity base ^ super-strip, plus the K-half within it; B
                 * parity base ^ round. Both recomputed from kb and the tile's
                 * continuity phase, so the loop carries no ping-pong state. */
                const uint32_t a_cur =
                    (a_off ^ ((kb & 128u) << 6)) + ((kb & 64u) << 4);
                const uint32_t b_cur =
                    16384u + (b_off ^ ((kb & 64u) << 7));
                mm_nw_issue_round(a_cur, b_cur);
            }
            /* RAW: nothing for the next tile is enqueued yet (its parity is
             * still being read by the fleet), so the only threshold that proves
             * this tile's writes retired is zero. The array keeps draining the
             * backlog while this waits. */
            gpu_twait();
            __syncthreads();  /* the ONE barrier per tile (bottom of body) */
            a_off ^= a_ph;
            b_off ^= b_ph;
            qpar ^= 4u;
        }
    }
}

/* THE EPILOG FLEET (warps 1..3). Issues no tensor op; drains the SM tile the
 * steering warp finished, from the parity named by qpar, as raw int32 C stores
 * (mm_epilog's MM_EPILOG_DRAIN compiles out under MM_WARP_SPEC — a fleet warp's
 * outstanding-tensor counter is provably zero, and the per-tile BARRIER is the
 * whole ordering story). Its barrier is the FIRST thing in each tile iteration,
 * so barrier k separates "steering finished tile k" from "fleet drains tile k"
 * and both roles execute exactly one barrier per (m_row, n_col) iteration. The
 * final tile's epilog runs after the last barrier, unpartnered. */
GPU_NOINLINE void mm_nw_fleet(uint32_t c_base, uint32_t m, uint32_t n) {
    /* Sub-tile share: 4 sub-tiles over 3 fleet warps by the stride-3 partition
     * — warp 1 takes s = 0 and 3, warps 2..3 take s = 1..2. Warp-uniform. */
    const uint32_t wf = gpu_warp_id() - 1u;
    const uint32_t lane = gpu_lane_id();
    uint32_t qpar = 0u;

    for (uint32_t m_row = 0u; m_row < m; m_row += MM_NW_TILE_M) {
        for (uint32_t n_col = 0u; n_col < n; n_col += MM_NW_TILE_N) {
            __syncthreads();  /* the ONE barrier per tile (top of body) */
            for (uint32_t s = wf; s < MM_NW_SUBTILES; s += MM_NW_FLEET_WARPS) {
                /* Sub-tile s of parity qpar>>2: output origin
                 * (m_row, n_col + 32s), 16 rows at base-relative literals
                 * 0..15. */
                mm_set_tmem_base_q(qpar + s);
                mm_epilog(c_base + (m_row * n + n_col + (s << 5) + lane) * 4u,
                          n << 2);
            }
            qpar ^= 4u;
        }
    }
}

int kernel_main(uint32_t a_base_a, uint32_t b_base_a, uint32_t c_base_a,
                uint32_t m_a, uint32_t n_a, uint32_t k_a) {
    /* The ONE role branch. It reads only CSR 0xC00 (warp id), which the
     * divergence pass classifies as a warp-uniform taint source, so it is
     * pruned: no SETRPC brackets it and both role bodies — with their
     * BARRIER/TMEMBASE/TMMA full-active-mask requirements — run unarmed. */
    if (gpu_warp_id() == 0u) {
        mm_nw_steer(a_base_a, b_base_a, m_a, n_a, k_a);
    } else {
        mm_nw_fleet(c_base_a, m_a, n_a);
    }
    return 0;
}
