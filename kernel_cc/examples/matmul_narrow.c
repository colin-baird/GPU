/* ============================================================================
 * matmul_narrow.c — the WARP-SPECIALIZED NARROW-M tensor-core matmul: warp 0
 * steers the whole 16x128 SM tile, warps 1..3 drain the previous tile's raw
 * int32 epilog inside the array's compute window. The SMEM map, the staging
 * descriptor builders, the TMEM base-switch machinery and the epilog body are
 * shared with the other matmul shapes and live in mm_common.h. Its one build
 * knob is MM_FUSE (mm_common.h): 0 drains raw int32 C, 1/2/3 drain through the
 * fused requant / GELU / requant+residual epilogs (matmul_fused_params.h), so a
 * decode-step projection writes its finished activation row in the array
 * window instead of leaving it to a one-row elementwise launch.
 *
 * WHY A THIRD SHAPE. Decode-step and last-token GEMMs have M <= 16, so the
 * 64-row SM tile of matmul_gemm.c would pad 4x of the tensor array away. The
 * data-parallel MM_MT16 arm of matmul_legacy.c serves that M today at a 16x128
 * SM tile, but it pays two collective barriers per K-strip round and runs its
 * writeback with the array idle. This file keeps the MT16 TILE GEOMETRY EXACTLY
 * — same tile layout, same swizzle, same bytes fetched per round — widens the B
 * staging region from two parities to three, and replaces the
 * barriered data-parallel loop with the role split of the warp-specialized
 * shape, so the epilog of SM tile N-1 executes inside the array window of SM
 * tile N and the round loop carries no barrier at all.
 *
 *   - WARP 0, the STEERING warp, owns the WHOLE 16x128 SM tile. It issues every
 *     CPSHAPE/CPASYNC descriptor (A and B, every SMEM parity — the round-robin
 *     partition collapses into one warp), every TMEMZ/TMMA of the tile, and
 *     every CPWAIT/TWAIT. It never runs an epilog.
 *   - WARPS 1..3, the EPILOG FLEET, issue no tensor op at all. After each
 *     per-tile barrier they drain the OTHER TMEM parity — the tile the steering
 *     warp finished one iteration ago — via TMEMRD + raw int32 C stores, or
 *     under MM_FUSE through the fused epilog, which stores only the live rows
 *     (arg3's M field; mm_common.h's LIVE-ROW BOUND).
 *
 * The shape requires num_warps == 4 (1 steering + 3 fleet, host-enforced by
 * matmul_shared_cc_bench --narrow). Its output contract is M % 16 == 0 (under
 * MM_FUSE, any live M: the walk rounds it up to whole 16-row tiles and the
 * epilog stores only the live rows), N % 128 == 0, K % 64 == 0, and its output
 * bytes are bit-identical to the data-parallel MM_MT16 build's at the same
 * MM_FUSE mode for every such shape.
 *
 * SMEM MAP — 28,672 B, inside the spec 5.7 DEFAULT 32 KB scratchpad. Fitting
 * the default is a requirement, not a convenience: the scratchpad is a MACHINE
 * parameter — the RTL elaborates its size as a package constant and the
 * FunctionalModel allocates it once at construction — so a map that exceeded
 * it could not be rescued by any per-launch knob; the writes above the top
 * would be dropped (the simulator's clamp-tolerant path, spec 5.7) or aliased
 * onto the low region (a narrow hardware address field). Two regions:
 *   - A region [0, 4,096): TWO 2,048-B parities. The SM tile is a single
 *     16-row M-row-group (m_bands = 1), so a parity holds exactly one 16-row x
 *     128-K super-strip staged as ONE {R=16, L=128, S=k} TILE descriptor —
 *     tile slots 0..7 of the group, 2,048 B — and the parity is sized to it
 *     (the MT16 layout's 8,192-B parity would leave three quarters unused,
 *     and that slack is what pays for the third B parity below).
 *     The A parity flips every TWO rounds (round 2j reads k-tiles 0..3,
 *     round 2j+1 k-tiles 4..7), so each A cache line is fetched exactly once
 *     (w_A = 1). TWO parities are already enough for the depth-2 loop below:
 *     A is staged once per SUPER-STRIP, so the strip written while round r
 *     runs is the one read two rounds later, and the parity it lands on was
 *     last read by round r-1 — exactly what the round's twait_group proves.
 *     The ragged K%128==64 super-strip is the SAME A descriptor with L = 64
 *     (tile slots 0..3; slots 4..7 are never read), so A staging stays a single
 *     code path.
 *   - B region [4,096, 28,672): THREE 8,192-B parities at 4,096 / 12,288 /
 *     20,480, each holding one round's 64 k-rows x 128 N-bytes, staged as
 *     ONE {R=64, L=128, S=n} descriptor whose TILE group term (r>>4)*2,048
 *     puts k-tile group t at +t*2,048 (mm_stage_b_single). B advances
 *     one parity per round, so the parity written for round r+2 is the one
 *     round r-1 read — the one-round slack that makes the full-overlap loop
 *     below sound (see ROUND-LOOP STAGING DEPTH).
 * The A parity selector is recomputed from the round index kb XOR a per-tile
 * CONTINUITY PHASE held in bit 11 of a_off (the sequence flips when
 * S = ceil(K/128) is odd), so it stays globally continuous across SM tiles.
 * The B parity is NOT a recomputed selector: mod 3 has no XOR-bit form, so the
 * steering warp carries a RING CURSOR — a base that steps 4,096 -> 12,288 ->
 * 20,480 -> 4,096 once per round and NEVER resets, at a tile boundary or
 * anywhere else. Cursor continuity across tiles is therefore automatic (the
 * ring position simply carries through the walk), and cross-tile safety needs
 * no phase algebra at all: every tile ends on a full gpu_twait(), so at the
 * first round of a tile nothing is outstanding and no B parity can be under an
 * in-flight read. The fleet never touches B staging, so the cursor is
 * steering-local register state.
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
 *       WAR (consumption -> restaging) IS PROVED BY A THRESHOLD TWAIT PLACED
 *       AFTER THE ISSUE, and the placement is the whole argument. The round
 *       enqueues staging r+2, which writes the B parity batch r-1 read (B steps
 *       one parity per round over THREE, so r+2 and r-1 name the same one) and,
 *       on the super-strip cadence, the A parity batches r-2/r-1 read. The
 *       sufficient fact is therefore "batch r-1 has retired", and
 *       gpu_twait_group(MM_NW_ROUND_OPS) proves exactly that — but ONLY because
 *       batch r has ALREADY been issued when it executes. Batch r is then the
 *       newest outstanding batch, so a counter of at most one batch's worth of
 *       ops leaves batch r alone in flight and everything older, r-1 included,
 *       retired. Move the same wait ahead of the issue and it proves nothing:
 *       r-1 would be the newest batch and the threshold would be satisfied
 *       while r-1 is still streaming operands out of the parity about to be
 *       overwritten — a silent wrong answer, not a stall.
 *       RAW (staging -> consumption) IS THE ROUND'S FIRST WAIT. Round r+1's
 *       descriptors are already enqueued when round r opens (they went out at
 *       round r-1), so the wait is a THRESHOLD one: gpu_cp_wait_group(D)
 *       releases once at most D copies remain outstanding, and per-warp
 *       in-order descriptor completion (spec 5.7) makes those D exactly the
 *       newest D — so everything older, round r's staging included, has landed
 *       in the scratchpad. D is thus the descriptor count enqueued AFTER round
 *       r's, which at the top of round r is round r+1's batch alone: 1 for a
 *       B-only round (one R=64 B descriptor), 2 when that round also opens an
 *       A super-strip. This warp
 *       is the only enqueuer and the only consumer, so no BARRIER_vis promotion
 *       is needed, and D is a compile-time literal per round flavor as the
 *       intrinsic's "i" constraint requires.
 *
 * ROUND-LOOP STAGING DEPTH — TWO ROUNDS OF STAGING AHEAD, FULL OVERLAP. The
 * steady-state round is
 *
 *     gpu_cp_wait_group(D)                 -- staging r landed; staging r+1
 *                                             remains in flight
 *     issue batch r                        -- 32 TMMAs; batch r-1 is STILL
 *                                             DRAINING, so the array never
 *                                             empties between rounds
 *     gpu_twait_group(MM_NW_ROUND_OPS)     -- batch r-1 retired (sound only
 *                                             here; see SYNCHRONIZATION)
 *     enqueue staging r+2                  -- B always, A on its super-strip
 *                                             cadence; writes the parity r-1
 *                                             last read, just proven free
 *
 * so the engine holds two rounds of work whenever the warp is between the
 * enqueue and the next round's wait, and the warp's serial window — the staging
 * build plus the 32 TMMA issue slots — runs INSIDE batch r-1's drain instead of
 * inside an empty-array gap. Both the array and the copy engine are continuously
 * fed; the round period is the larger of the two spans rather than their sum.
 *   TWO B PARITIES CANNOT DO THIS. With B alternating over two parities,
 *   staging r+2 writes the parity batch r is READING, so the enqueue must wait
 *   for batch r to retire — while engine continuity needs it issued before batch
 *   r even starts. The two obligations are contradictory, and the best a
 *   two-parity map admits is one round of lookahead bought with a full per-round
 *   gpu_twait() that empties the array every round. The third B parity is what
 *   weakens the write-to-read distance by one round: staging r+2 then lands on
 *   the parity batch r-1 read, and r-1's retirement is provable at a point where
 *   batch r is already running.
 *   PEELS. At tile entry the steady state needs round 0's staging landed or in
 *   flight and rounds 1 and 2 enqueued. Round 0 therefore opens by enqueueing
 *   round 1's B (round 1 is odd, so it opens no A super-strip) before its own
 *   wait, and its trailing slot enqueues round 2's staging with NO twait_group
 *   in front of it: the tile boundary below ends on a full gpu_twait(), so at
 *   round 0 nothing is outstanding and both parities are trivially free. Round
 *   R-2 has no r+2 to stage and so carries neither a twait_group nor an enqueue.
 *   The LAST round has no r+1 either, so nothing is outstanding beyond its own
 *   staging and its wait degenerates to the full gpu_cp_wait(); the cross-tile
 *   stage of the NEXT tile's round-0 operands takes its trailing slot, behind a
 *   gpu_twait_group that retires batch R-2. That is the exact fact the A side
 *   needs when S = ceil(K/128) is odd (the next tile's strip 0 lands on the
 *   parity strip S-2 held, whose last reader is round R-2); the B side needs
 *   only round R-3, which follows. K = 64 (R = 1) is all peel — its one round is
 *   both round 0 and the last round — and K = 128 (R = 2) is round 0 (which is
 *   also round R-2) plus a last round, with no interior round between them.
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
 *   do is sit ahead of round 0's round-1 enqueue: 64 serial issue slots there
 *   would delay the engine handoff that this loop shape exists to make early,
 *   idling the fetcher exactly where it is the bottleneck. It therefore sits
 *   AFTER the round-0 gpu_cp_wait_group, immediately ahead of batch 0 — where it
 *   costs nothing, because the tile boundary above leaves the array EMPTY, so
 *   the burst fills a real array bubble instead of displacing TMMA work.
 *   IT ALSO SETS THE IN-FLIGHT PEAK. The counter tops out at 64 TMEMZ plus two
 *   batches (round 0's and round 1's) = 128 ops, exactly the default tensor-FIFO
 *   depth, so the occupancy gate is reached but never exceeded; from round 2 on
 *   the peak is two batches = 64.
 *
 * ROLE BLENDING IS NOT DONE HERE. Giving the steering warp a share of the drain
 * (4 sub-tiles over 4 warps instead of 4 over 3) was measured and REJECTED in
 * the 64x128 shape — see the ROLE-BLENDING note in matmul_gemm.c — because it
 * puts a whole sub-tile on the steering warp's serial tail while the fleet was
 * never the critical path. The same structure holds here, so the fleet's
 * critical warp (warp 1) drains two sub-tiles and warp 0 drains none.
 *
 * REGISTER DISCIPLINE. Built at -O1 with REQUIRE_SPILL_INTERLEAVE (see the
 * register-discipline note in mm_common.h). The two B ring cursors are ordinary
 * loop-carried registers and displace nothing: they take the slots the
 * two-parity form spent on the B continuity phase and its per-round XOR
 * selector. The hot round loop — TWAIT, the
 * staging calls, CPWAIT, the 32 TMMAs — spills none of its own live state; what
 * the arena serves it is the walk-invariant call arguments. The walk's cold tile-boundary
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
#if MM_SIMT_STAGE || MM_SHADOW_EPILOG
#error "matmul_narrow.c is a distinct execution shape: it composes with neither MM_SIMT_STAGE nor MM_SHADOW_EPILOG"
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
/* TMMAs in one round's batch (4 A tiles x 4 N-blocks x LO/HI). Also the
 * gpu_twait_group threshold that retires the PREVIOUS round's batch once this
 * round's has been issued — tie any change to MM_NW_ATILE's op count. */
#define MM_NW_ROUND_OPS 32
/* A staging: two 2,048-B parities at 0 and MM_NW_A_PARITY, so bit 11 of an A
 * cursor is its parity selector. */
#define MM_NW_A_PARITY 2048u
/* Cross-tile A continuity phase — mm_common.h's rule ((S & 1) selects the
 * parity the next tile's strip 0 lands on, S = ceil(k/128)) at THIS map's
 * parity bit, 11, not the 64-row shapes' 13. */
#define MM_NW_CONTINUITY_PHASE_A(k) MM_CONTINUITY_PHASE_A_AT(k, 11)
/* The walk's M from the raw arg3: the plain M, or under MM_FUSE the live-M
 * field of the packed word (matmul_fused_params.h). The walk covers ceil(M/16)
 * SM tiles either way, since both roles bound their M loop with `<`. */
#if MM_FUSE
#define MM_NW_ROWS(m_word) ((m_word) & MMF_M_MASK)
#else
#define MM_NW_ROWS(m_word) (m_word)
#endif
/* B staging ring: three 8,192-B parities immediately above the A region. */
#define MM_NW_B_BASE (2u * MM_NW_A_PARITY)                     /* 4,096 */
#define MM_NW_B_PARITY 8192u
#define MM_NW_B_LIMIT (MM_NW_B_BASE + 3u * MM_NW_B_PARITY)   /* 28,672 */

/* Ring successor of a B parity base: 4,096 -> 12,288 -> 20,480 -> 4,096.
 * Branchless (gpu_select) so the divergence pass sees no branch on this
 * warp-uniform cursor; mod 3 admits no XOR-bit form, which is why the B parity
 * is a carried cursor rather than a recomputed selector. */
GPU_INLINE uint32_t mm_nw_b_next(uint32_t base) {
    const uint32_t up = base + MM_NW_B_PARITY;
    return gpu_select(up ^ MM_NW_B_LIMIT, up, MM_NW_B_BASE);
}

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

/* Operands of round r+2 of the SM tile at (m_row, n_col), r = kb/64: this
 * round's staging-ahead batch. B every round, into the ring parity `b_dst`;
 * A only when round r+2 OPENS a super-strip, which is exactly when r is even
 * (r and r+2 share the round-within-strip position, so round r+2 starts strip
 * s+1 iff round r started strip s). The caller guarantees round r+2 exists. */
GPU_INLINE void mm_nw_stage_ahead(uint32_t a_base, uint32_t b_base,
                                  uint32_t m_row, uint32_t n_col,
                                  uint32_t n, uint32_t k, uint32_t kb,
                                  uint32_t a_off, uint32_t b_dst) {
    mm_stage_b_single(b_base, n_col, n, kb + 128u, b_dst);
    if ((kb & 64u) == 0u) {
        mm_nw_stage_a(a_base, m_row, k, kb + 128u,
                      a_off ^ (((kb + 128u) & 128u) << 4));
    }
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
                              uint32_t m, uint32_t n, uint32_t k,
                              uint32_t n_lo, uint32_t n_hi) {
    /* A's continuity-phase advance: the A parity sequence flips per SM tile
     * when S = ceil(K/128) is odd, keeping it globally continuous across tiles
     * so the cross-tile stage can never clobber a parity an in-flight batch is
     * still reading. K-only, so walk-invariant and computed once. B needs no
     * counterpart — its ring cursor never resets. */
    const uint32_t a_ph = MM_NW_CONTINUITY_PHASE_A(k);
    /* a_off carries ONLY the continuity phase (bit 11): the band and strip bits
     * the data-parallel form keeps here are a warp's share of the tile, and this
     * warp's share is the whole tile. */
    uint32_t a_off = 0u;
    /* The B ring cursors, the only ping-pong state the loop carries. b_read is
     * the parity the round being ISSUED reads; b_stage is the parity round r+2
     * will read, which is the ring PREDECESSOR of b_read (r+2 and r-1 name the
     * same parity over three). Both step one parity per round, forever. */
    uint32_t b_read = MM_NW_B_BASE;
    uint32_t b_stage = MM_NW_B_LIMIT - MM_NW_B_PARITY;
    uint32_t qpar = 0u;               /* 4*parity: TMEM base 64*parity */

    /* Cold prologue (tile 0 only): every later tile's round-0 operands are
     * staged by its predecessor's cross-tile step below. */
    mm_nw_stage_round0(a_base, b_base, 0u, n_lo, n, k, 0u, b_read);

    for (uint32_t m_row = 0u; m_row < m; m_row += MM_NW_TILE_M) {
        for (uint32_t n_col = n_lo; n_col < n_hi; n_col += MM_NW_TILE_N) {
            /* Name this tile's parity; every row literal below is absolute
             * within it (0..63). */
            mm_set_tmem_base_q(qpar);
            for (uint32_t kb = 0u; kb < k; kb += 64u) {
                if (kb == 0u) {
                    /* ROUND-0 PEEL, first half: bring the pipeline to depth by
                     * enqueueing round 1's B ahead of this round's own wait
                     * (round 1 is odd, so it opens no A super-strip). The tile
                     * boundary below ended on a full drain, so nothing is
                     * outstanding and the parity is trivially free. Round 0's
                     * own operands were staged by the previous tile's cross-tile
                     * step, or for tile 0 by the cold prologue. */
                    if (kb + 64u < k) {
                        mm_stage_b_single(b_base, n_col, n, 64u,
                                          mm_nw_b_next(b_read));
                    }
                }
                if (kb + 64u < k) {
                    /* Round r+1's descriptors are the only ones enqueued after
                     * round r's, and in-order completion (spec 5.7) makes the
                     * threshold exact: 1 for a B-only round (its one R=64 B
                     * descriptor), 2 when round r+1 also opens an A
                     * super-strip — which is when r is odd. */
                    if ((kb & 64u) != 0u) {
                        gpu_cp_wait_group(2);
                    } else {
                        gpu_cp_wait_group(1);
                    }
                } else {
                    /* Last round: nothing was enqueued after its staging, so
                     * the threshold that proves those operands landed is zero.
                     * The engine's next work is this round's cross-tile stage
                     * below. */
                    gpu_cp_wait();
                }
                /* The tile's zeroing sits HERE — after the round-1 enqueue, so
                 * it cannot delay the engine handoff, and ahead of the
                 * accumulation, which program order plus in-order retirement
                 * (spec 4.6.1) is enough to order. The tile boundary left the
                 * array empty, so the burst fills a bubble. */
                if (kb == 0u) { mm_nw_zero_tile(); }
                /* A parity base ^ super-strip (bit 11), plus the K-half
                 * within it (4 tiles x 256 B), recomputed from kb and the
                 * tile's continuity phase; B is the ring cursor. */
                const uint32_t a_cur =
                    (a_off ^ ((kb & 128u) << 4)) + ((kb & 64u) << 4);
                mm_nw_issue_round(a_cur, b_read);
                if (kb + 64u >= k) {
                    /* LAST ROUND. Batch R-1 is issued and still draining, so
                     * gpu_twait_group retires batch R-2 — the strongest fact
                     * available here and exactly the one the cross-tile A needs
                     * when S is odd (the next tile's strip 0 lands on the parity
                     * strip S-2 held, last read by round R-2). The cross-tile B
                     * lands on the ring successor of this round's parity, last
                     * read by round R-3, which follows. Those copies then ride
                     * this batch's drain and the barrier below as free latency.
                     * K=64 (R=1) degenerates correctly: its one round is both
                     * round 0 and the last round, and the parities written were
                     * last read by the PREVIOUS SM tile. */
                    gpu_twait_group(MM_NW_ROUND_OPS);
                    uint32_t n_col_next = n_col + MM_NW_TILE_N;
                    uint32_t m_row_next = m_row;
                    if (n_col_next >= n_hi) {
                        n_col_next = n_lo;
                        m_row_next = m_row + MM_NW_TILE_M;
                    }
                    if (m_row_next < m) {
                        mm_nw_stage_round0(a_base, b_base, m_row_next,
                                           n_col_next, n, k, a_off ^ a_ph,
                                           mm_nw_b_next(b_read));
                    }
                } else if (kb + 128u < k) {
                    /* STAGE TWO ROUNDS AHEAD, into the parity round r-1 read.
                     * At kb == 0 there is no batch r-1 and nothing is
                     * outstanding, so the wait is skipped; from round 1 on,
                     * gpu_twait_group is sound precisely because batch r was
                     * issued just above (see the file header). */
                    if (kb != 0u) { gpu_twait_group(MM_NW_ROUND_OPS); }
                    mm_nw_stage_ahead(a_base, b_base, m_row, n_col, n, k, kb,
                                      a_off, b_stage);
                }
                /* Round R-2 falls through both arms: it has no round r+2 to
                 * stage, so it carries neither wait nor enqueue. */
                b_read = mm_nw_b_next(b_read);
                b_stage = mm_nw_b_next(b_stage);
            }
            /* RAW: nothing for the next tile is enqueued yet (its parity is
             * still being read by the fleet), so the only threshold that proves
             * this tile's writes retired is zero. The array keeps draining the
             * backlog while this waits. */
            gpu_twait();
            __syncthreads();  /* the ONE barrier per tile (bottom of body) */
            a_off ^= a_ph;
            qpar ^= 4u;
        }
    }
}

/* THE EPILOG FLEET (warps 1..3). Issues no tensor op; drains the SM tile the
 * steering warp finished, from the parity named by qpar, as raw int32 C stores
 * or, under MM_FUSE, through mm_epilog_fused (the drain macro compiles out
 * under MM_WARP_SPEC in both — a fleet warp's outstanding-tensor counter is
 * provably zero, and the per-tile BARRIER is the whole ordering story). `c_base`
 * is the param-block base under MM_FUSE, and `m_word` is the raw arg3: the
 * plain M, or under MM_FUSE the packed live-M + shifts the fused epilog
 * re-derives. Its barrier is the FIRST thing in each tile iteration, so barrier
 * k separates "steering finished tile k" from "fleet drains tile k" and both
 * roles execute exactly one barrier per (m_row, n_col) iteration. The final
 * tile's epilog runs after the last barrier, unpartnered. */
GPU_NOINLINE void mm_nw_fleet(uint32_t c_base, uint32_t m_word, uint32_t n,
                              uint32_t n_lo, uint32_t n_hi) {
    const uint32_t m = MM_NW_ROWS(m_word);
    /* Sub-tile share: 4 sub-tiles over 3 fleet warps by the stride-3 partition
     * — warp 1 takes s = 0 and 3, warps 2..3 take s = 1..2. Warp-uniform. */
    const uint32_t wf = gpu_warp_id() - 1u;
#if !MM_FUSE
    const uint32_t lane = gpu_lane_id();
#endif
    uint32_t qpar = 0u;

    for (uint32_t m_row = 0u; m_row < m; m_row += MM_NW_TILE_M) {
        for (uint32_t n_col = n_lo; n_col < n_hi; n_col += MM_NW_TILE_N) {
            __syncthreads();  /* the ONE barrier per tile (top of body) */
            for (uint32_t s = wf; s < MM_NW_SUBTILES; s += MM_NW_FLEET_WARPS) {
                /* Sub-tile s of parity qpar>>2: output origin
                 * (m_row, n_col + 32s), 16 rows at base-relative literals
                 * 0..15. */
                mm_set_tmem_base_q(qpar + s);
#if MM_FUSE
                mm_epilog_fused(c_base, m_row, n_col + (s << 5), n, m_word);
#else
                mm_epilog(c_base + (m_row * n + n_col + (s << 5) + lane) * 4u,
                          n << 2);
#endif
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
    /* COLUMN-PARALLEL OVER THE SMs (spec 6.8; mm_common.h's SM share):
     * this SM owns the 128-column SM tiles [n_lo, n_hi), so a decode-step
     * projection or the lm_head reads only its own block of weight columns.
     * Both roles walk the same share (the per-SM barrier-count invariant). At
     * one SM the share is [0, n) without a divide; an SM with an empty share
     * exits before either role starts. */
    /* The narrow-M build runs no slot rounds: arg3 is the plain M, or under
     * MM_FUSE the packed live-M + shifts (MM_NW_ROWS unpacks the M). */
    const uint32_t n_lo = mm_sm_col_lo(n_a, MM_NW_TILE_N, 0u);
    const uint32_t n_hi = mm_sm_col_hi(n_a, MM_NW_TILE_N, 0u);
    if (n_lo == n_hi) return 0;
    if (gpu_warp_id() == 0u) {
        mm_nw_steer(a_base_a, b_base_a, MM_NW_ROWS(m_a), n_a, k_a, n_lo, n_hi);
    } else {
        mm_nw_fleet(c_base_a, m_a, n_a, n_lo, n_hi);
    }
    return 0;
}
