/* ============================================================================
 * matmul_gemm.c — the WARP-SPECIALIZED matrix-matrix tensor-core matmul: warp 0
 * steers the whole 64x128 SM tile, warps 1..7 drain the previous tile's epilog
 * inside the array's compute window. The SMEM map, the staging descriptor
 * builders, the TMEM base-switch machinery and the epilog bodies are shared
 * with the data-parallel kernel and live in mm_common.h. MM_FUSE 0/1/2/3 is
 * this file's only knob.
 *
 * WARP-SPECIALIZED SHAPE. The data-parallel kernel in matmul_legacy.c runs all
 * 8 warps on the same program, each owning one 32x32 sub-tile, and its
 * writeback epilog therefore runs with the array IDLE (its MM_SHADOW_EPILOG
 * proved a same-warp overlap unreachable — the TMEMRD readback interlocks
 * against the warp's own in-flight batch). This kernel splits the warps by ROLE
 * instead, so the epilog of SM tile N-1 executes inside the array window of SM
 * tile N:
 *
 *   - WARP 0, the STEERING warp, owns the WHOLE 64x128 SM tile. It issues every
 *     CPSHAPE/CPASYNC descriptor (A and B, both SMEM parities — the round-robin
 *     partition collapses into one warp), every TMEMZ/TMMA of the tile, and
 *     every CPWAIT/TWAIT. It never runs an epilog.
 *   - WARPS 1..7, the EPILOG FLEET, issue no tensor op at all. After each
 *     per-tile barrier they drain the OTHER TMEM parity — the tile the steering
 *     warp finished one iteration ago — via TMEMRD + raw int32 C stores.
 *
 * TMEM MAP (spec 7.1's 512-row TMEM as TWO SM-tile parities, not 8 warps x 2).
 * A 64x128 int32 SM tile is 64 rows x 4 column-blocks of 32 = 256 TMEM rows =
 * exactly one parity; parity p occupies rows 256p..256p+255. Within a parity
 * the 8 sub-tiles keep the data-parallel map — sub-tile s = m_band*4 + nb at
 * rows 32s..32s+31 — so the SMEM operand layout, the descriptors and the epilog
 * body are all reused byte-for-byte. Two addressing modes over that one map:
 *   - The steering warp latches the base ONCE PER TILE to 256p (the 16-arm
 *     literal switch mm_set_tmem_base_q at q = 8p) and then names every
 *     row-group with an ABSOLUTE in-parity literal: the (mrg, nb) row-group is
 *     literal 128*(mrg>>1) + 32*nb + 16*(mrg&1), i.e. R0(mrg) + 32*nb with
 *     R0 in {0, 16, 128, 144}. 16 literals cover the whole tile.
 *   - The fleet re-latches per 32-row SUB-TILE (q = 8p + s) and reuses the
 *     unchanged base-relative epilog body at literals 0..31. Cross-warp
 *     readback of rows another warp wrote is exactly the spec 2.5/7.1
 *     TWAIT -> BARRIER -> TMEMRD idiom.
 *
 * A-TILE-MAJOR ISSUE ORDER (a design REQUIREMENT, not a tuning choice). The
 * streamer's operand staging buffer holds ONE activation tile, so a TMMA whose
 * a_base equals the buffered one skips its A refetch (spec 4.6.1). The
 * data-parallel 8-warp form reaches only ~58%: a warp's MM_TMMA8 batch
 * (matmul_legacy.c) is B-MAJOR (one A tile feeding a LO/HI pair, then the next
 * A tile), which floors reuse at 50%, and the extra ~8% is luck in the
 * cross-warp interleave. A single tensor issuer makes the ordering ITS OWN:
 * for each A tile (16 M-rows x 16 K) this kernel
 * issues the ops of ALL FOUR N-blocks back to back — 8 consecutive TMMAs with
 * an identical a_base — so reuse is a STRUCTURAL 7/8 = 87.5%. The loop nest is
 * mrg-outer (unrolled 4, because R0 must be a compile-time literal), k-tile
 * inner (a real loop, because kt4 only moves the two GPR operand cursors).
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
 *   ROUND-INTERNAL VISIBILITY NEEDS NO BARRIER — and the =1 path has none.
 *     The two per-round barriers of the data-parallel form exist only because
 *     staging and consumption are split across warps: BARRIER_vis promoted each
 *     warp's CPWAIT to "every warp's staging landed", BARRIER_drain promoted
 *     each warp's TWAIT to "every warp's batch retired". With ONE issuer both
 *     facts are already per-warp facts. The steering warp's own gpu_cp_wait()
 *     is the entire RAW story for staging (spec 2.7/5.7), and its own
 *     gpu_twait_group() is the entire WAR story for restaging: the round loop
 *     issues round r's 128 TMMAs and then waits for the counter to fall to 128,
 *     which by per-warp FIFO retirement order (spec 4.6.1) can only happen once
 *     EVERY op older than round r's batch has retired — i.e. rounds <= r-1 have
 *     stopped reading the SMEM parities round r+1 is about to overwrite.
 *     Neither per-round barrier of the data-parallel form exists here.
 *
 * OUTSTANDING-COUNTER BUDGET. Concentrating a whole SM tile on one warp puts
 * 128 TMMAs per round plus 256 TMEMZ per tile on a single outstanding-tensor
 * counter. That counter is a uint8 (spec 8), but it CANNOT overflow: the
 * scheduler's tensor-FIFO occupancy gate (spec 4.3) blocks issue while
 * fifo_size + in_flight + 1 > tensor_fifo_depth, and the FIFO pops only at
 * completion, so the total in-flight count — which with a single issuer IS this
 * warp's counter — is hard-capped at tensor_fifo_depth (128 by default, and
 * SimConfig::validate() enforces <= 255). The observation-only
 * Stats::tensor_outstanding_peak reports the measured maximum. Zeroing is still
 * split LAZILY into two 128-row bands (sub-tiles 0-3 before the mrg 0/1 TMMAs,
 * 4-7 before the mrg 2/3 ones) rather than one 256-op burst at tile entry, so
 * the steering warp spends less of round 0 parked on that gate and reaches its
 * round-1 descriptors sooner. The total TMEMZ work is unchanged from the
 * data-parallel form (8 warps x 32 rows = the same 256 rows per SM tile).
 *
 * THE FUSED FLEET (MM_FUSE 1/2/3). The whole point of the shape is to run the
 * REQUANT/GELU/RESIDUAL epilog — not the raw int32 store — inside the array
 * window, so the fleet drives mm_epilog_fused unchanged: same
 * MMF_ONE row bodies, same per-column bias/M contract, same output bytes. Two
 * things differ from the data-parallel form, both because a fleet warp owns no
 * tensor op:
 *   - MM_EPILOG_DRAIN compiles out. A fleet warp's outstanding-tensor counter
 *     is provably zero; the per-tile BARRIER is the whole ordering story.
 *   - The epilog's opening per-column bias/M DRAM loads no longer ride that
 *     drain, so their miss sits at the head of the fleet's post-barrier work.
 *     PREFETCHING them one barrier early (touch the lines before arriving, let
 *     the fills run under the barrier wait) was implemented and MEASURED: it
 *     buys −0.04% (qkv) / −0.09% (proj) and COSTS +0.35% (fc1) / +0.10% (fc2)
 *     — a net loss, because the ~1..5k extra issued instructions are real while
 *     the latency they hide is not on the binding path (the fleet finishes well
 *     inside the array window; the residual tile-boundary cost is transport and
 *     MUL contention, not the fleet's own critical path). So the loads stay
 *     exactly where mm_epilog_fused already puts them.
 * The fleet's `ep_base` argument is arg2 in both forms: the raw C base when
 * !MM_FUSE, the param-block base when MM_FUSE (matmul_fused_params.h).
 *
 * COMPOSITION. This file IS the warp-specialized execution shape, not a
 * modifier on the data-parallel one: it requires num_warps == 8 (1 steering + 7
 * fleet, host-enforced) and is mutually exclusive with the MM_MT16,
 * MM_SIMT_STAGE and MM_SHADOW_EPILOG axes of matmul_legacy.c (static #error).
 * It DOES compose with every MM_FUSE mode. The one structural asymmetry to
 * know about: 8 sub-tiles over 7 fleet warps means warp 1 drains two and
 * warps 2..7 one each, so the
 * fleet's critical path is 2 sub-tiles. Blending the steering warp into the
 * drain (8 shares over 8 warps) was measured and REJECTED — see the
 * ROLE-BLENDING note above mm_ws_steer.
 *
 * Host-side validation (matmul_shared_cc_bench.cpp --wspec) guarantees
 * num_warps == 8 with the fixed 64x128 SM tile:
 *   M % 64 == 0, N % 128 == 0, K % 64 == 0.
 * ============================================================================ */
#define MM_WARP_SPEC 1
#include "mm_common.h"
#if MM_MT16 || MM_SIMT_STAGE || MM_SHADOW_EPILOG
#error "matmul_gemm.c is a distinct execution shape: it composes with none of MM_MT16 / MM_SIMT_STAGE / MM_SHADOW_EPILOG"
#endif

/* The barrier-count invariant and the RAW/WAR proofs are in the
 * SYNCHRONIZATION note in the file header; the comments below only annotate the
 * code that implements them. */

/* Fixed SM-tile geometry: MM_WARP_SPEC always owns the whole recommended
 * 64x128 tile (spec 9.1) regardless of how the warps are counted, because the
 * warps no longer form an output grid. */
#define MM_WS_TILE_M 64u
#define MM_WS_TILE_N 128u
/* TMMAs one round issues for the whole SM tile: 4 A-row-groups x 4 k-tiles x
 * 4 N-blocks x LO/HI. It is EXACTLY the round loop's gpu_twait_group threshold
 * — see the WAR argument in the file header. Tie any change to MM_WS_ATILE. */
#define MM_WS_ROUND_OPS 128

/* Steering-warp A staging: enqueue the descriptors of one A super-strip
 * (four 16-row M-row-groups, MM_A_GROUP_STRIDE apart). A full super-strip
 * (L = 128) is ONE descriptor {R = 64, L = 128, S = k}: its TILE group term
 * (r>>4)*2,048 lands each 16-row group exactly MM_A_GROUP_STRIDE further on,
 * byte-for-byte where the cooperative mm_stage_a_auto's per-group R = 16
 * descriptors put it, with no engine refill between groups (see ONE
 * DESCRIPTOR PER STAGING MOVE in mm_common.h). The ragged K%128==64 tail
 * (L = 64, group stride 1,024 B) is the cooperative form unrolled: four
 * {R = 16, L = 64} descriptors, one per group. The full/tail branch tests only
 * this function's own arguments, which the divergence pass proves uniform, so
 * it carries no SETRPC/JOIN. NOINLINE: at two call sites per tile the call is
 * free, and the body exists once. */
GPU_NOINLINE void mm_ws_stage_a(uint32_t a_base, uint32_t m_row, uint32_t k,
                                uint32_t kb, uint32_t dst) {
    const uint32_t g = a_base + m_row * k + kb;
    if ((k - kb) >> 7) {
        gpu_cp_shape(k, MM_TILE_R64 | 128u);
        gpu_cp_async(g, dst);
        return;
    }
    const uint32_t g_step = k << 4;                 /* 16 M-rows */
    gpu_cp_shape(k, MM_TILE_R16 | 64u);
    gpu_cp_async(g, dst);
    gpu_cp_async(g + g_step, dst + MM_A_GROUP_STRIDE);
    gpu_cp_async(g + 2u * g_step, dst + 2u * MM_A_GROUP_STRIDE);
    gpu_cp_async(g + 3u * g_step, dst + 3u * MM_A_GROUP_STRIDE);
}

/* Round-0 operands of the SM tile at (m_row, n_col): super-strip 0 and the
 * round-0 B strips. Shared by tile 0's cold prologue and every later tile's
 * last-round cross-tile stage, exactly as mm_stage_round0 is in the
 * data-parallel walk. */
GPU_INLINE void mm_ws_stage_round0(uint32_t a_base, uint32_t b_base,
                                   uint32_t m_row, uint32_t n_col,
                                   uint32_t n, uint32_t k,
                                   uint32_t a_dst, uint32_t b_dst) {
    mm_ws_stage_a(a_base, m_row, k, 0u, a_dst);
    mm_stage_b_single(b_base, n_col, n, 0u, b_dst);
}

/* Zero one 32-row sub-tile at the currently latched base. NOINLINE so the 32
 * immediate TMEMZs exist once for all eight sub-tiles of both parities. */
GPU_NOINLINE void mm_ws_tmemz32(void) { MM_TMEMZ_ALL32(0); }

/* LAZY ZEROING, one 128-row M-BAND at a time: zero the four consecutive 32-row
 * sub-tiles starting at slot `q0` (= 8*parity + 4*band), then put the base back
 * on that parity's 256*parity — which `q0 & 8` names for either band — so the
 * TMMA stream keeps naming absolute in-parity literals. The zeroing of a band
 * is issued immediately before the TMMAs of the M-rows it covers; the
 * orchestrator retires a warp's TMEM writes in issue order (spec 4.6.1), so
 * program order alone orders it ahead of the accumulation and neither a wait
 * nor a barrier is needed.
 *
 * WHY LAZY, GIVEN THE COUNTER CANNOT OVERFLOW. The tile's 256 TMEMZ are the
 * steering warp's tile-start RAMP, and the barrier that starts it also
 * releases the epilog fleet into its C-store burst, so warp 0 is competing for
 * issue slots exactly then. Front-loading all 256 leaves the array with
 * nothing but 1-cycle TMEMZs to chew on through that window; splitting at the
 * band boundary gets 64 TMMAs (1,024 array cycles of backlog) in first and
 * runs the second band's zeroing in their shadow. MEASURED at the fc1 shape:
 * 256-up-front costs +16k cycles (644,600) against this form's 628,348.
 * Zeroing at the finer A-row-group granularity (64 rows, four chunks) was also
 * measured and is a wash — inside the ~0.5% register-allocation noise — so the
 * coarser, smaller-.text form ships. */
GPU_NOINLINE void mm_ws_zero_band(uint32_t q0) {
    mm_set_tmem_base_q(q0);      mm_ws_tmemz32();
    mm_set_tmem_base_q(q0 + 1u); mm_ws_tmemz32();
    mm_set_tmem_base_q(q0 + 2u); mm_ws_tmemz32();
    mm_set_tmem_base_q(q0 + 3u); mm_ws_tmemz32();
    mm_set_tmem_base_q(q0 & 8u);
}

/* ONE A TILE, ALL FOUR N-BLOCKS — the A-tile-major unit (see the file header).
 * A is the rs1 operand of every TMMA here, so all eight ops share one a_base
 * and the streamer's single-entry activation buffer hits on seven of them.
 * B_ADDR is the k-tile group's base for N-block 0; block nb sits 512 B further
 * on (its LO tile) with the HI tile another 256 B up. R0 is the absolute
 * in-parity row literal of this A tile's row-group at N-block 0. */
#define MM_WS_ATILE(A_ADDR, B_ADDR, R0) do {                                  \
    gpu_tmma_lo((A_ADDR), (B_ADDR),          (R0));                           \
    gpu_tmma_hi((A_ADDR), (B_ADDR) +  256u,  (R0));                           \
    gpu_tmma_lo((A_ADDR), (B_ADDR) +  512u,  (R0) + 32);                      \
    gpu_tmma_hi((A_ADDR), (B_ADDR) +  768u,  (R0) + 32);                      \
    gpu_tmma_lo((A_ADDR), (B_ADDR) + 1024u,  (R0) + 64);                      \
    gpu_tmma_hi((A_ADDR), (B_ADDR) + 1280u,  (R0) + 64);                      \
    gpu_tmma_lo((A_ADDR), (B_ADDR) + 1536u,  (R0) + 96);                      \
    gpu_tmma_hi((A_ADDR), (B_ADDR) + 1792u,  (R0) + 96);                      \
} while (0)

/* One A-row-group's four k-tiles (the round's whole K_s=64 strip for that
 * group): 32 TMMAs, still A-major inside each. kt4 moves only the two GPR
 * cursors (A by one 256-B tile, B by one 2,048-B k-tile group), so this stays
 * a real loop; the mrg dimension cannot, because R0 must be a literal. */
#define MM_WS_MRG(A_ADDR, B_ADDR, R0) do {                                    \
    uint32_t a_ = (A_ADDR);                                                   \
    uint32_t b_ = (B_ADDR);                                                   \
    for (uint32_t t_ = 0u; t_ < 4u; ++t_) {                                   \
        MM_WS_ATILE(a_, b_, (R0));                                            \
        a_ += 256u;                                                           \
        b_ += 2048u;                                                          \
    }                                                                         \
} while (0)

/* One round of the whole 64x128 SM tile: 128 TMMAs in A-tile-major order, with
 * round 0's lazy zeroing of M-band 1 folded in between the two bands (band 0's
 * is hoisted to the caller, ahead of the round's CPWAIT). `qpar` is the
 * 8*parity TMEM slot selector; `zero` is nonzero only on round 0. NOINLINE so
 * the twelve-odd operand cursors it needs are allocated independently of the
 * walk's pinned state. Both extra parameters are warp-uniform (a0-a5 at
 * entry), so the divergence pass prunes the guard and the TMEMBASE/TMMA stream
 * runs at a full active mask. */
GPU_NOINLINE void mm_ws_issue_round(uint32_t a_cur, uint32_t b_cur,
                                    uint32_t qpar, uint32_t zero) {
    MM_WS_MRG(a_cur,         b_cur, 0);
    MM_WS_MRG(a_cur + 2048u, b_cur, 16);
    if (zero != 0u) { mm_ws_zero_band(qpar + 4u); }
    MM_WS_MRG(a_cur + 4096u, b_cur, 128);
    MM_WS_MRG(a_cur + 6144u, b_cur, 144);
}

/* One fleet sub-tile's epilog, named against the currently latched TMEM base.
 * Sub-tile S = m_band*4 + nb of the SM tile at (m_row, n_col), so its output
 * origin is (m_row + 32*(S>>2), n_col + 32*(S&3)). A macro rather than a
 * helper so the classic and fused forms share the fleet loop verbatim while
 * each names only the state it needs from the enclosing scope. */
#if MM_FUSE
#define MM_WS_EPILOG(S)                                                       \
    mm_epilog_fused(ep_base, m_row + (((S) >> 2) << 5),                       \
                    n_col + (((S) & 3u) << 5), n, m_pack)
#else
#define MM_WS_EPILOG(S)                                                       \
    mm_epilog(ep_base + ((m_row + (((S) >> 2) << 5)) * n + n_col +            \
                         (((S) & 3u) << 5) + lane) * 4u, n << 2)
#endif

/* THE STEERING WARP (warp 0). Owns every descriptor, every TMEM write and
 * every wait of every SM tile; runs no epilog. Its barrier is the LAST thing
 * in each tile iteration.
 *
 * ROLE BLENDING — MEASURED AND REJECTED. The obvious follow-on
 * is to give warp 0 one sub-tile share too (8 over 8 instead of 8 over 7), so
 * the fleet's critical warp drains one sub-tile rather than two. It was built
 * (previous tile's sub-tile 7, prev coords derived from the walk, drained just
 * ahead of the tile's gpu_twait) and it LOSES on every projection shape:
 *   qkv 547,314 -> 566,474 (+3.5%)   proj 223,570 -> 252,409 (+12.9%)
 *   fc1 844,750 -> 973,942 (+15.3%)  fc2 666,684 ->  695,268 (+4.3%)
 * The counter that names the mechanism is twait_stall_cycles, which collapses
 * to 1,747 on all four shapes (from 31,436 / 10,489 / 41,574 / 10,622): warp 0
 * spends the array-drain window running an epilog instead of waiting, so the
 * drain stops overlapping anything and the epilog lands on the tile boundary
 * SERIALLY. The premise was wrong — the fleet is not the critical path here.
 * Its two-sub-tile warp finishes well inside the array window (the residual
 * per-tile cost is transport and MUL contention, not fleet latency), so taking
 * work off it buys nothing while putting a whole sub-tile on the steering
 * warp's serial tail costs the full epilog minus the drain it displaced. */
GPU_NOINLINE void mm_ws_steer(uint32_t a_base, uint32_t b_base,
                              uint32_t m, uint32_t n, uint32_t k,
                              uint32_t n_lo, uint32_t n_hi) {
    /* Continuity-phase advance amounts, exactly as in the data-parallel walk:
     * A flips its parity sequence when S = ceil(K/128) is odd, B when
     * R = K/64 is odd, keeping the parity sequence globally continuous across
     * SM tiles so the cross-tile stage can never clobber a parity an in-flight
     * batch is still reading. */
    const uint32_t a_ph = MM_CONTINUITY_PHASE_A(k);
    const uint32_t b_ph = MM_CONTINUITY_PHASE_B(k);
    /* a_off/b_off carry ONLY the continuity phase now (bit 13): the band and
     * strip bits the data-parallel form kept here were the warp's share of the
     * tile, and this warp's share is the whole tile. */
    uint32_t a_off = 0u;
    uint32_t b_off = 0u;
    uint32_t qpar = 0u;               /* 8*parity: TMEM base 256*parity */

    /* Cold prologue (tile 0 only): every later tile's round-0 operands are
     * staged by its predecessor's cross-tile step below. */
    mm_ws_stage_round0(a_base, b_base, 0u, n_lo, n, k, 0u, 16384u);

    for (uint32_t m_row = 0u; m_row < m; m_row += MM_WS_TILE_M) {
        for (uint32_t n_col = n_lo; n_col < n_hi; n_col += MM_WS_TILE_N) {
            /* Name this tile's parity; every row literal below is absolute
             * within it (0..255). */
            mm_set_tmem_base_q(qpar);
            for (uint32_t kb = 0u; kb < k; kb += 64u) {
                const uint32_t first = (uint32_t)(kb == 0u);
                /* M-band 0's lazy zeroing is hoisted AHEAD of the CPWAIT
                 * below: TMEMZ reads no SMEM, so it needs no staged operand,
                 * and putting 128 rows of array work in front of the wait
                 * covers the tile-boundary window in which the epilog fleet's
                 * C-store burst contends with the copy engine for the memory
                 * transport (measured: -3.3k cycles at the fc1 shape). Band 1
                 * is zeroed inside the issue routine, between the two bands. */
                if (first != 0u) { mm_ws_zero_band(qpar); }
                /* My round-kb descriptors have landed. With a single issuer
                 * this per-warp fact IS the global fact — no BARRIER_vis. */
                gpu_cp_wait();
                const uint32_t a_cur =
                    (a_off ^ ((kb & 128u) << 6)) + ((kb & 64u) << 4);
                const uint32_t b_cur =
                    16384u + (b_off ^ ((kb & 64u) << 7));
                mm_ws_issue_round(a_cur, b_cur, qpar, first);
                /* Round kb's MM_WS_ROUND_OPS TMMAs are queued; the counter
                 * falling to that threshold proves every OLDER op retired
                 * (per-warp FIFO retirement order, spec 4.6.1) — i.e. rounds
                 * <= kb-64 have stopped reading the SMEM parities the staging
                 * below overwrites. That is the whole WAR argument, per-warp:
                 * no BARRIER_drain, because there is no other reader.
                 * Round 0 is the one round whose batch is LARGER than the
                 * threshold (it carries the tile's 256 TMEMZ too), so there it
                 * proves something weaker — which is fine, because round 0
                 * overwrites no parity this tile has read: the continuity
                 * phase points its staging at the parities the PREVIOUS SM
                 * tile used, and that tile ended on a full gpu_twait(). */
                gpu_twait_group(MM_WS_ROUND_OPS);
                if (kb + 64u < k) {
                    mm_stage_b_single(b_base, n_col, n, kb + 64u,
                                  16384u + ((b_off & 8192u) ^
                                            (((kb + 64u) & 64u) << 7)));
                    if ((kb & 64u) == 0u) {
                        const uint32_t s = kb + 128u;
                        if (s < k) {
                            mm_ws_stage_a(a_base, m_row, k, s,
                                          (a_off & 8192u) ^ ((s & 128u) << 6));
                        }
                    }
                } else {
                    /* Last round: cross-tile stage the NEXT tile's round-0
                     * operands into the continuity parities (unchanged in
                     * placement and WAR argument), so they ride the full drain
                     * and the barrier below as free copy latency. */
                    uint32_t n_col_next = n_col + MM_WS_TILE_N;
                    uint32_t m_row_next = m_row;
                    if (n_col_next >= n_hi) {
                        n_col_next = n_lo;
                        m_row_next = m_row + MM_WS_TILE_M;
                    }
                    if (m_row_next < m) {
                        mm_ws_stage_round0(a_base, b_base, m_row_next,
                                           n_col_next, n, k,
                                           (a_off & 8192u) ^ a_ph,
                                           16384u + ((b_off & 8192u) ^ b_ph));
                    }
                }
            }
            /* RAW: nothing for the next tile is enqueued yet (its parity is
             * still being read by the fleet), so the only threshold that
             * proves this tile's writes retired is zero. The array keeps
             * draining the backlog while this waits. */
            gpu_twait();
            __syncthreads();  /* the ONE barrier per tile (bottom of body) */
            a_off ^= a_ph;
            b_off ^= b_ph;
            qpar ^= 8u;
        }
    }
}

/* THE EPILOG FLEET (warps 1..7). Issues no tensor op; drains the SM tile the
 * steering warp finished, from the parity named by qpar. Its barrier is the
 * FIRST thing in each tile iteration, so barrier k separates "steering
 * finished tile k" from "fleet drains tile k" and both roles execute exactly
 * one barrier per (m_row, n_col) iteration. The final tile's epilog runs after
 * the last barrier, unpartnered. `ep_base` is the raw int32 C base in the
 * classic form and the fused param-block base in the MM_FUSE forms (arg2 in
 * both cases, matmul_fused_params.h); `m_pack` carries the packed shift
 * amounts the fused epilog re-derives (unused, and unpassed, when !MM_FUSE). */
GPU_NOINLINE void mm_ws_fleet(uint32_t ep_base, uint32_t m, uint32_t n,
                              uint32_t n_lo, uint32_t n_hi
#if MM_FUSE
                              , uint32_t m_pack
#endif
                              ) {
    /* Sub-tile share: 8 sub-tiles over 7 fleet warps by the stride-7 partition
     * — warp 1 takes s = 0 and 7, warps 2..7 take s = 1..6. Warp-uniform. */
    const uint32_t wf = gpu_warp_id() - 1u;
#if !MM_FUSE
    const uint32_t lane = gpu_lane_id();
#endif
    uint32_t qpar = 0u;

    for (uint32_t m_row = 0u; m_row < m; m_row += MM_WS_TILE_M) {
        for (uint32_t n_col = n_lo; n_col < n_hi; n_col += MM_WS_TILE_N) {
            __syncthreads();  /* the ONE barrier per tile (top of body) */
            for (uint32_t s = wf; s < 8u; s += 7u) {
                /* Sub-tile s = m_band*4 + nb of parity qpar>>3. */
                mm_set_tmem_base_q(qpar + s);
                MM_WS_EPILOG(s);
            }
            qpar ^= 8u;
        }
    }
}
#undef MM_WS_EPILOG

int kernel_main(uint32_t a_base_a, uint32_t b_base_a, uint32_t c_base_a,
                uint32_t m_a, uint32_t n_a, uint32_t k_a) {
    /* Fused modes pack M | sA<<16 | sB<<24 into arg3; the walk uses the
     * unpacked M and the fleet re-derives the shifts from the packed word. */
    /* SLOT ROUND (mm_common.h), before either role starts. */
    MM_SLOT_ENTER(a_base_a, b_base_a, c_base_a, m_a);
    const uint32_t m = MM_ROWS(m_a);
    /* The ONE role branch. It reads only CSR 0xC00 (warp id), which the
     * divergence pass classifies as a warp-uniform taint source, so it is
     * pruned: no SETRPC brackets it and both role bodies — with their
     * BARRIER/TMEMBASE/TMMA full-active-mask requirements — run unarmed. */
    /* COLUMN-PARALLEL OVER THE SMs (spec 6.8; mm_common.h's SM share):
     * this SM owns the 128-column SM tiles [n_lo, n_hi) of every M row, so it
     * reads only its own B columns and writes only its own C columns. Both
     * roles walk the same share, which keeps the barrier-count invariant per
     * SM. At one SM the share is [0, n) without a divide; an SM with an empty
     * share (fewer tiles than SMs) exits before either role starts. */
    const uint32_t n_lo = mm_sm_col_lo(n_a, MM_WS_TILE_N, m_a);
    const uint32_t n_hi = mm_sm_col_hi(n_a, MM_WS_TILE_N, m_a);
    if (n_lo == n_hi) return 0;
    if (gpu_warp_id() == 0u) {
        mm_ws_steer(a_base_a, b_base_a, m, n_a, k_a, n_lo, n_hi);
    } else {
        mm_ws_fleet(c_base_a, m, n_a, n_lo, n_hi
#if MM_FUSE
                    , m_a
#endif
                    );
    }
    return 0;
}
