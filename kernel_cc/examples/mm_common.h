/* ============================================================================
 * mm_common.h — the shared contracts of the kernel_cc tensor-core matmul
 * family. Computes C[M x N] = A[M x K] . B[K x N], all row-major INT8, INT32
 * accumulate, via the weight-stationary 16x16 systolic array (TMMA); see spec
 * 9.1 and resources/kernel_cc_programming_model.md for the full rationale.
 *
 * Three execution shapes include this header: the warp-specialized
 * matrix-matrix kernel in matmul_gemm.c (64x128 SM tile, 8 warps), the
 * warp-specialized narrow-M kernel in matmul_narrow.c (16x128 SM tile, 4
 * warps), and the barriered data-parallel kernel in matmul_legacy.c.
 * What lives here is what those shapes share — the SMEM map and its parity /
 * continuity algebra, the copy-engine staging descriptor builders (and their
 * SIMT-staging oracle), the TMEM accumulator base-switch machinery, and the
 * writeback epilog bodies (raw int32 and the fused requant/GELU/residual
 * family). What one shape owns lives in that shape's file.
 *
 * GEOMETRY. The SM output tile is M_t x N_t = 64 x 128, reduced over K in
 * K_s=64 strips.
 *   - Arithmetic intensity. Fixing the 8,192-accumulator TMEM area and
 *     minimizing waste-weighted perimeter M_t*w_A + N_t*w_B (w_A = 1 via
 *     full-line A staging, w_B = 1 at N_t >= 128) gives N_t = 2*M_t -> 64x128,
 *     AI_eff = M_t*N_t/(M_t*w_A + N_t*w_B) = 8192/192 = 42.7 (~35 at the K=768
 *     bench shape once C write-through traffic is counted) vs 32 for the old
 *     half-line-A tile (w_A = 2). Averaged over a
 *     round the SM streams A 32 lines + B 64 lines = 96 DRAM lines / 524,288
 *     MACs (~8 B/cyc required, deep under the 21.3 B/cyc DDR3-800 wall).
 *
 * FULL-LINE A STAGING (w_A -> 1). A is row-major with K-stride, so a K_s=64
 * strip covers only the low OR high 64 K-bytes of A's 128-B cache line; staging
 * per round re-fetched each A line twice (w_A = 2). Instead A is staged in whole
 * 128-B lines (128 K-columns = one "super-strip") ONCE per TWO compute rounds:
 * round 2j consumes the super-strip's low 64 K-columns, round 2j+1 the high 64.
 * Each A line is fetched exactly once (w_A = 1). B keeps its per-round cadence.
 *
 * SMEM MAP (32,768 B, EXACTLY FULL at 8 warps): two independently ping-ponged
 * regions with decoupled parities. Both regions are GROUPED so that the 8
 * tiles one 16-row staging group fills occupy one contiguous 2,048-B
 * run of 8 consecutive 256-B tile slots -- which, combined with the ISA's
 * intra-tile XOR row swizzle (gpu_tile_swz in gpu.h; T = (tile_base>>8)&7 =
 * the tile's index within its group here), makes every staged row
 * bank-conflict-free (degree 1): the row lands at 8 distinct
 * within-tile chunks, one per bank quad.
 *   - A region [0, 16,384): two A-parities of 8,192 B each. A parity holds one
 *     64-row x 128-K super-strip = 2 bands x 2 M-row-groups x 8 k-tiles:
 *     band mb at mb*4096, M-row-group mrg at mrg*2048, k-tile kt = h*4 + kt4
 *     at kt*256 (h = K-half = K-col>>6, kt4 = tile within the half), element
 *     [i][kk] at the SWIZZLED chunk of row i, byte kk. A parity flips per
 *     super-strip (every 2 rounds). Shared-READ by a band's 4 warps;
 *     cooperatively STAGED by all warps.
 *   - B region [16,384, 32,768): two B-parities of 8,192 B each. A parity holds
 *     one round's 64 k-rows x 128 N-bytes as 4 k-tile groups kt at kt*2048,
 *     each holding the 8 tiles (nb*2 + half) at (nb*2+half)*256 (strip nb,
 *     LO/HI half), element [k][j] at the SWIZZLED chunk of row k, byte j. B
 *     parity flips per round. Shared-READ by a block's 2 warps; cooperatively
 *     STAGED by all.
 *   The A and B parities are DECOUPLED (A every 2 rounds, B every round); both
 *   parity selectors are recomputed from the round index kb XOR a per-tile
 *   CONTINUITY PHASE (held in a_off/b_off bit 13), so NO ping-pong state is
 *   carried in the round loop. The next super-strip's A / next round's B are
 *   staged after this round's TMMAs, overlapping fetch with array streaming.
 *
 * STAGING IS COPY-ENGINE DESCRIPTORS (spec 2.7 / 4.6.2), not SIMT loads+SHSTs.
 * Every staging move this kernel makes is a plain 2D-strided read of a row-major
 * source into the SWIZZLED GROUPED TILE layout, i.e. a CPASYNC TILE descriptor
 * {R rows, L row-bytes, global row stride S} covering one or more consecutive
 * 16-row destination GROUPS. The TILE address function places row r's group at
 * D + (r>>4)*(L/16)*256, so the descriptor's own group stride is L*16 bytes.
 *   R = 16 PER GROUP (the cooperative routines below). One descriptor per
 *   group, whose group term (r>>4)*(L/16)*256 is identically zero, so the
 *   kernel's group stride stays its own business — the SAME code covers every
 *   n_blocks (whose groups keep the 8-slot 2,048-B stride even though only
 *   2*n_blocks slots are used), the ragged L = 64 tail, and the MM_MT16 A
 *   layout (groups 4,096 B apart):
 *   - A: one descriptor per 16-row M-row-group -> {R=16, L=128, S=k},
 *        source G = a_base + (m_row + 16g)*k + kb, destination D = the group's
 *        2,048-B run of 8 tile slots. A super-strip is m_t/16 such descriptors
 *        (4 at 8 warps, 2 at 1-4 warps, m_bands at MM_MT16).
 *   - B: one descriptor per 16-k-row k-tile group -> {R=16, L=N_t, S=n},
 *        source G = b_base + (kb + 16t)*n + n_col, destination D = dst + t*2048.
 *        A round is always 4 such descriptors (64 k-rows).
 *   ONE DESCRIPTOR PER STAGING MOVE (the single-issuer routines of the
 *   warp-specialized shapes). At L = 128 the descriptor's group stride is
 *   8*256 = 2,048 B — exactly this map's own group stride (8 tile slots per
 *   group) — so row r of one tall descriptor reads source row G + r*S and
 *   lands at within-group row r&15 of group r>>4, byte-for-byte where the
 *   (r>>4)-th R = 16 descriptor at D + (r>>4)*2048 would have put it: the tall
 *   descriptor IS the R = 16 sequence, merged. A round's B is ONE
 *   {R=64, L=128, S=n} (mm_stage_b_single) and a full 64-row A super-strip of
 *   matmul_gemm.c ONE {R=64, L=128, S=k}. Merging matters for supply, not
 *   correctness: the engine walks only the head descriptor of its FIFO and
 *   starts the next only after the head's last row is written (spec 4.6.2),
 *   so every descriptor boundary drains its line reads to zero. The
 *   warp-specialized shapes are the ones whose round period the fetch bounds,
 *   so they take the merged form; the data-parallel shape is issue-bound, and
 *   there the merge measured a 0.1-0.7% net loss (its runtime full/tail and
 *   n_blocks shape selection costs issue slots the refills never cost), so it
 *   keeps R = 16.
 * The TILE address function is exactly the SIMT staging walk (MM_SIMT_STAGE
 * below) in closed form (spec 2.7.2), so the destination bytes it writes are
 * identical to the SIMT path's — the swizzle, the grouping, and the degree-1
 * bank scatter all carry over unchanged, now generated in the engine's
 * address generator.
 *
 * DESCRIPTOR DISTRIBUTION: ROUND-ROBIN over the resident warps (warp w takes
 * descriptors w, w+nw, ...), the same stride-num_warps cooperative partition the
 * SIMT passes used. A round enqueues at most 4 B descriptors plus (on even
 * rounds, and on the cross-tile/prologue stage) at most 4 A descriptors, so the
 * shared 16-deep command FIFO peaks at 8 entries — half full, and measured
 * copy_fifo_full_stall_cycles = 0. Per-warp outstanding counts stay at 2 for
 * num_warps >= 4 and at most 8 at 1-2 warps (where one warp owns the whole
 * partition anyway), far under the 255-count budget. (A single-issuer design
 * was rejected: it concentrates a round's 8 descriptors on one warp, so that
 * warp alone absorbs the FIFO-occupancy issue gate while the others idle at the
 * barrier, for no reduction in engine work.) Warps with no descriptor in a
 * round (warps 4-7 at 8 warps) simply fall through their CPWAIT — correctness
 * rests on the barrier, not on who issued.
 *
 * RAGGED K-TAIL: K % 64 == 0 is the contract. When K % 128 == 64 the last
 * super-strip is a HALF (64 K-columns, one round), which is the SAME per-group
 * descriptor with L = 64 instead of 128: legal (L % 16 == 0), it spans tile
 * slots 0..3 of each group (the low K-half; the high half is never read), and
 * the engine writes whole rows under its own port grant, so the tail stages at
 * bank-conflict degree 1 like everything else. In the cooperative routine L is
 * the ONLY thing that differs, so A staging is a single code path. Its group
 * stride (64*16 = 1,024 B) is not the map's, so a merged R = 64 tail would
 * misplace groups 1..3: matmul_gemm.c's single-issuer A keeps four R = 16
 * descriptors for the tail.
 *
 * SIMT-STAGING TOGGLE: building with MM_SIMT_STAGE=1 restores the original
 * cooperative load+gpu_shst staging routines verbatim (mm_stage_a /
 * mm_stage_a_half / mm_stage_b) and drops the CPWAITs. It is the permanent A/B
 * correctness oracle for the engine path and is registered as its own CTest
 * variant; the round structure, the SMEM map, and the TMMA reads are identical
 * in both modes.
 *
 * REGISTER DISCIPLINE. This kernel sits at RV32's allocatable-register budget;
 * every spilled uniform scatters across the 32 per-lane stacks (one write-
 * allocate line per lane) unless the spill-interleave pass coalesces it, so the
 * (m,n)-walk state is PINNED to callee-saved registers, the staging swizzles are
 * rematerialized per call rather than held live, and the K-strip round loop is
 * kept free of un-inlined calls. Build with REQUIRE_SPILL_INTERLEAVE (a bail
 * fails the build). MEASURED effect of the descriptor conversion (-O1, vs the
 * MM_SIMT_STAGE build): .text 4,856 -> 2,776 B (-43%; MM_MT16 4,240 -> 2,388),
 * spill-arena ops 38 -> 31 (MM_MT16 42 -> 29), REQUIRE_SPILL_INTERLEAVE clean in
 * both modes. Note the branchless min/max in the staging routines is load-
 * bearing for this: written as `nw < 4 ? .. : ..` the same code cost ~340 extra
 * issued instructions per run and 7 more spill-arena ops, because the divergence
 * pass must bracket every warp-id-derived branch it cannot prove uniform.
 * The cross-tile pipeline adds a handful of walk-entry spill
 * slots; most of them are lane-varying (not uniform), but that is harmless here
 * — the interleave arena coalesces uniform and lane-varying spills alike. The
 * round loop's TMMA/wait/barrier section is spill-free; the staging helper
 * reloads ~5 walk-invariant values from the arena per round (the SIMT build
 * does the same), each a single coalesced line for the whole warp rather than a
 * 32-line scatter, which is exactly what REQUIRE_SPILL_INTERLEAVE guarantees.
 * ============================================================================ */
#ifndef MM_COMMON_H
#define MM_COMMON_H

#include "gpu.h"

/* ---- compile-time build modes (add_gpu_kernel DEFINES; default = classic) --
 * MM_FUSE selects the writeback epilog (tests/matmul_shared_cc/
 * matmul_fused_params.h holds the full contract + host-side param block):
 *   0 raw int32 C store (classic)     1 fused PLAIN requant -> int8
 *   2 fused GELU chain -> int8        3 fused requant + resid_add16 -> int16
 * In fused modes arg2 is the param-block base (not c_base) and arg3 packs
 * M | sA<<16 | sB<<24 so the shift amounts stay warp-uniform-provable. Every
 * execution shape supports every MM_FUSE mode. At the MM_MT16 geometry M is
 * the LIVE row count and need not be a multiple of 16: the walk covers
 * ceil(M/16) SM tiles and the fused epilog stores only rows < M.
 * The remaining macros name an execution shape or a variant of one. Each is
 * owned by exactly one kernel file, and this header branches on them only
 * where a contract the two shapes share genuinely differs.
 * MM_MT16 selects the NARROW-M GEOMETRY: a 16-row accumulator granule
 * (MM_PAR_ROWS), a single-M-row-group A staging layout, and a 16-row epilog
 * body. Used for narrow-M shapes (the last-token-only lm_head) where 64-row
 * padding wastes the tensor array. In matmul_legacy.c it halves the per-warp
 * sub-tile to 16(M)x32(N), so the SM tile becomes 16*m_bands x 128,
 * M % (16*m_bands) == 0 (unfused; see the live M above), and the hot staging
 * paths require num_warps >= 4
 * (host contract). matmul_narrow.c sets it together with MM_WARP_SPEC to give
 * the role-split shape that same 16x128 SM tile.
 * MM_SIMT_STAGE=1 (matmul_legacy.c) restores the pre-copy-engine cooperative
 * load+gpu_shst staging (the A/B correctness oracle; see the SIMT-STAGING
 * TOGGLE note above). It composes with every MM_FUSE mode and with MM_MT16.
 * MM_SHADOW_EPILOG=1 (matmul_legacy.c) runs each SM tile's epilog in the
 * SHADOW of the NEXT tile's already-enqueued TMMAs, using the warp's SECOND
 * TMEM accumulator parity (see the SHADOWED EPILOG note in matmul_legacy.c).
 * It composes with every MM_FUSE mode, with MM_MT16 and with MM_SIMT_STAGE; at
 * 0 the kernel is byte-identical to the single-parity form.
 * MM_WARP_SPEC selects the WARP-SPECIALIZED role split: warp 0 steers the whole
 * SM tile (all descriptors, all TMEMZ/TMMA, all waits) while the remaining
 * warps drain the previous TMEM parity's epilog inside the array window. It is
 * not a build knob — matmul_gemm.c (64x128 tile, 8 warps) and matmul_narrow.c
 * (16x128 tile, 4 warps, MM_MT16 geometry) each ARE such a shape and set it
 * unconditionally. It is mutually exclusive with MM_SIMT_STAGE and
 * MM_SHADOW_EPILOG. */
#ifndef MM_FUSE
#define MM_FUSE 0
#endif
#ifndef MM_MT16
#define MM_MT16 0
#endif
#ifndef MM_SIMT_STAGE
#define MM_SIMT_STAGE 0
#endif
#ifndef MM_SHADOW_EPILOG
#define MM_SHADOW_EPILOG 0
#endif
#ifndef MM_WARP_SPEC
#define MM_WARP_SPEC 0
#endif
#if MM_FUSE
#include "matmul_fused_params.h"
#endif

#define GPU_NOINLINE static __attribute__((noinline))

/* COLUMN-PARALLEL SM SHARE (spec 6.8; gpu.h CONTIGUOUS SM SHARE). Every matmul
 * build splits its output over the SMs of a launch by whole SM tiles: this SM
 * owns columns [mm_sm_col_lo, mm_sm_col_hi) of an n-wide output in n_t-wide
 * tiles, a contiguous block, so it reads only its own B (weight) columns and
 * writes only its own C columns. n stays the full row pitch of B and C. At one
 * SM the share is [0, n) and neither function divides.
 *
 * The CSR reads here are VOLATILE so a walk can re-derive a bound at its point
 * of use instead of carrying it: a carried copy can spill under a walk's
 * register pressure, the spill-interleave pass makes that reload tp-relative,
 * and the divergence pass treats a non-sp reload as lane-varying -- which
 * would instrument the walk's own loop bounds. A volatile read cannot be
 * hoisted into such a spill. */
GPU_INLINE uint32_t mm_sm_id_v(void) {
    uint32_t v; __asm__ volatile("csrr %0, 0xC03" : "=r"(v)); return v;
}
GPU_INLINE uint32_t mm_num_sms_v(void) {
    uint32_t v; __asm__ volatile("csrr %0, 0xC04" : "=r"(v)); return v;
}
/* SLOT ROUNDS (gpu.h). The plain builds take arg3 as GPU_SLOT_WORD(M, sh, n):
 * in a slot round each SM runs the WHOLE matrix of its own slot (A, B and C
 * advanced by sm_id << sh) -- the per-head attention matmuls, too small to
 * split -- so its column share is [0, n). `m_word` is the raw arg3. Three
 * builds run no slot rounds: the fused builds, which pack their epilog
 * shifts into arg3's high half (matmul_fused_params.h); the MM_SIMT_STAGE
 * copy-engine oracle builds, whose register pressure parks the raw arg3 in a
 * spill slot the divergence pass cannot trust as uniform; and the narrow-M
 * build (matmul_narrow.c), which takes arg3 as the plain M.
 *
 * MM_SLOT_ENTER is a slot-round build's entry: an SM with no slot exits
 * before any staging or barrier, the others move every operand base to their
 * own slot. It must run before anything else reads the arguments (see
 * matmul_legacy.c's kernel_main). */
#if MM_FUSE
#define MM_SLOT_ROUNDS 0
#define MM_SLOT_ENTER(a_base, b_base, c_base, m_word) do { } while (0)
#define MM_SLOT_ROUND(m_word) 0u
#define MM_ROWS(m_word) ((m_word) & MMF_M_MASK)
#elif MM_SIMT_STAGE
#define MM_SLOT_ROUNDS 0
#define MM_SLOT_ENTER(a_base, b_base, c_base, m_word) do { } while (0)
#define MM_SLOT_ROUND(m_word) 0u
#define MM_ROWS(m_word) (m_word)
#else
#define MM_SLOT_ROUNDS 1
#define MM_SLOT_ENTER(a_base, b_base, c_base, m_word) do {                     \
    if (gpu_slot_idle(m_word)) return 0;                                      \
    (a_base) += gpu_slot_offset(m_word);                                      \
    (b_base) += gpu_slot_offset(m_word);                                      \
    (c_base) += gpu_slot_offset(m_word);                                      \
} while (0)
#define MM_SLOT_ROUND(m_word) gpu_slot_n(m_word)
#define MM_ROWS(m_word) gpu_slot_count(m_word)
#endif
GPU_INLINE uint32_t mm_sm_col_lo(uint32_t n, uint32_t n_t, uint32_t m_word) {
    const uint32_t nsm = mm_num_sms_v();
    const uint32_t sm = mm_sm_id_v();
    if (nsm == 1u || sm == 0u || MM_SLOT_ROUND(m_word) != 0u) return 0u;
    return ((sm * (n / n_t)) / nsm) * n_t;
}
GPU_INLINE uint32_t mm_sm_col_hi(uint32_t n, uint32_t n_t, uint32_t m_word) {
    const uint32_t nsm = mm_num_sms_v();
    const uint32_t next = mm_sm_id_v() + 1u;
    if (next == nsm || MM_SLOT_ROUND(m_word) != 0u) return n;
    return ((next * (n / n_t)) / nsm) * n_t;
}

#if MM_SIMT_STAGE
/* ===========================================================================
 * SIMT STAGING PATH (MM_SIMT_STAGE=1) — the pre-copy-engine routines, kept
 * VERBATIM as the A/B correctness oracle for the descriptor path below. Every
 * destination byte the two paths write is identical (the copy engine's TILE
 * address function is this walk in closed form, spec 2.7.2), so a bit-exact
 * diff between the two builds is a direct check on the engine.
 * ========================================================================= */

/* Cooperative FULL-LINE A staging: stage one 64-row x 128-K super-strip (all
 * m_bands, both K-halves) into A-parity base `dst`; `kb` is the super-strip's
 * base K-column. Each pass reads one M-row's full 128 contiguous K-bytes (one
 * cache line, w_A = 1) with all 32 lanes (lane l -> K-cols 4l..4l+3) and folds
 * it into the tiled super-strip: band mb at mb*4096, M-row-group mrg at
 * mrg*2048, k-tile kt = l>>2 (= h*4 + kt4, so one pass spans a full 2,048-B
 * 8-tile group) at kt*256, element [i][kk] at the swizzled chunk of row i
 * (gpu_tile_swz), byte kk. Round 2j later reads k-tiles 0..3 (the low K-half),
 * round 2j+1 k-tiles 4..7. The swizzle puts the 8 tiles' row-i chunks on 8
 * DISTINCT bank quads (chunk low bits = (i&7)^kt), so the pass's 32 lanes
 * cover all 32 banks: staging degree 1 (was 8 pre-swizzle).
 *
 * HOT PATH (n_blocks == 4, num_warps 4 or 8): exactly 8 full-line passes/warp.
 * Warp `warp` owns the CONTIGUOUS super-strip rows [8*warp, 8*warp+8), a run
 * that stays inside ONE band, ONE M-row-group, and ONE 128-B tile half (mb,
 * mrg, i&8 constant), so the global source and the UNSWIZZLED dest cursor are
 * linear: g0/d0 are hoisted (one multiply for g0), and each pass advances g by
 * K (next M-row) and d by 16 B (next tile row) by CONSTANT increment — no
 * per-pass multiply or bit-slicing. The swizzle is applied at the store as
 * d ^ s with the per-lane constant s = (d>>4)&0x70 hoisted out of the loop (d
 * bits 10:8 = the lane's k-tile, constant across the run; the XOR touches only
 * row bits 6:4, which never carry within the run). The cursor-tie asm keeps
 * g/d one register apiece. General n_blocks<4 (num_warps 1/2/3, m_bands == 1,
 * 32 rows) uses the per-row stride partition. */
GPU_INLINE void mm_stage_a(uint32_t a_base, uint32_t m_row, uint32_t k,
                           uint32_t kb, uint32_t dst) {
    const uint32_t l = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t lane_g = l << 2;                     /* K-col 4l of the line */
    const uint32_t lane_d = ((l >> 2) << 8) +           /* k-tile kt = l>>2: 256 */
                            ((l & 3u) << 2);            /* word in tile row */
    if (nw >= 4u) {                         /* n_blocks == 4 */
#if MM_MT16
        /* 16-row bands: the super-strip is 16*m_bands rows (32 at nw=8, 16 at
         * nw=4), 4 contiguous rows per warp, mrg always 0. */
        const uint32_t row0 = warp << 2;    /* super-strip rows [4w, 4w+4) */
        uint32_t g = a_base + (m_row + row0) * k + kb + lane_g;
        uint32_t d = dst + ((warp >> 2) << 12) +        /* band mb: 4096 */
                     ((warp & 3u) << 6) + lane_d;       /* i0 = 4*(w&3): *16 */
        const uint32_t s = (d >> 4) & 0x70u;            /* tile swizzle key */
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t j = 0u; j < 4u; ++j) {
            gpu_shst(gpu_load_u32(g), d ^ s, 0);
            g += k;
            d += 16u;
            __asm__("" : "+r"(g), "+r"(d));
        }
#else
        const uint32_t row0 = warp << 3;    /* super-strip rows [8w, 8w+8) */
        uint32_t g = a_base + (m_row + row0) * k + kb + lane_g;
        uint32_t d = dst + ((warp >> 2) << 12) +        /* band mb: 4096 */
                     (((warp >> 1) & 1u) << 11) +       /* M-row-group mrg: 2048 */
                     ((warp & 1u) << 7) + lane_d;       /* i0 = 8*(w&1): *16 */
        const uint32_t s = (d >> 4) & 0x70u;            /* tile swizzle key */
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t j = 0u; j < 8u; ++j) {
            gpu_shst(gpu_load_u32(g), d ^ s, 0);
            g += k;
            d += 16u;
            __asm__("" : "+r"(g), "+r"(d));
        }
#endif
        return;
    }
    /* nw < 4u here (nw >= 4u returned above): m_bands == 1, 32 (16 at MM_MT16)
     * full-line rows; grow < 16 keeps mrg 0, so the layout terms degenerate. */
    for (uint32_t grow = warp; grow < (MM_MT16 ? 16u : 32u); grow += nw) {
        const uint32_t g = a_base + (m_row + grow) * k + kb + lane_g;
        const uint32_t d = dst + (((grow >> 4) & 1u) << 11) +
                           ((grow & 15u) << 4) + lane_d;
        gpu_shst(gpu_load_u32(g), gpu_tile_swz(d), 0);
    }
}

/* Ragged-K tail: stage a HALF super-strip (64 K-columns = k-tiles 0..3) into
 * the low-K-half tile slots of A-parity base `dst`; `kb` is the strip's base
 * K-column. Used once per output tile when K % 128 == 64 (the trailing strip);
 * k-tiles 4..7 of that parity are never read. The destination layout is
 * identical to the k-tiles 0..3 mm_stage_a produces, so MM_TMMA8 reads it the
 * same way. This is the former half-line staging (16-lane 64-B half-line
 * passes). KNOWN LIMITATION: a half-line pass touches only 4 tiles (T=0..3)
 * at 2 rows each, and rows r/r+1 (r even) hit the SAME 4 bank quads under the
 * XOR swizzle ((r^T) and ((r+1)^T) span one quad 4-set), so the tail stages at
 * degree 2, not the full-line path's degree 1 (pre-swizzle it was degree 4). */
GPU_INLINE void mm_stage_a_half(uint32_t a_base, uint32_t m_row, uint32_t k,
                                uint32_t kb, uint32_t dst) {
    const uint32_t l = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t lane_g = (l >> 4) * k + ((l & 15u) << 2);
    const uint32_t lane_d = (((l & 15u) >> 2) << 8) + ((l & 3u) << 2);
    const uint32_t lrow = l >> 4;
    if (nw >= 4u) {                         /* n_blocks == 4 */
#if MM_MT16
        /* 16-row bands (mrg always 0): warp stages rows [4q, 4q+4) of band mb
         * as 2 half-line passes x 2 lrow rows. */
        const uint32_t mb = warp >> 2;      /* band (0 or 1) */
        const uint32_t q = warp & 3u;       /* 0..3 within band */
        const uint32_t twok = k << 1;
        uint32_t g = a_base + (m_row + (mb << 4) + (q << 2)) * k + kb + lane_g;
        uint32_t d = dst + (mb << 12) + (((q << 2) + lrow) << 4) + lane_d;
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t j = 0u; j < 2u; ++j) {
            gpu_shst(gpu_load_u32(g), gpu_tile_swz(d), 0);
            g += twok;
            d += 32u;
            __asm__("" : "+r"(g), "+r"(d));
        }
#else
        const uint32_t mb = warp >> 2;      /* band (0 or 1) */
        const uint32_t q = warp & 3u;       /* 0..3 within band */
        const uint32_t mrg = q >> 1;        /* M-row-group (0 or 1) */
        const uint32_t twok = k << 1;
        uint32_t g = a_base + (m_row + (mb << 5) + (q << 3)) * k + kb + lane_g;
        uint32_t d = dst + (mb << 12) + (mrg << 11) +
                     ((((q & 1u) << 3) + lrow) << 4) + lane_d;
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t j = 0u; j < 4u; ++j) {
            gpu_shst(gpu_load_u32(g), gpu_tile_swz(d), 0);
            g += twok;
            d += 32u;
            __asm__("" : "+r"(g), "+r"(d));
        }
#endif
        return;
    }
    /* nw < 4u here (nw >= 4u returned above), so n_blocks == nw and
     * m_bands == 1: one 16-row-pair band (8 row-pairs at MM_MT16, whose
     * sr < 16 keeps the mrg term 0), 16 (8) A-passes. */
    const uint32_t total = MM_MT16 ? 8u : 16u;
    for (uint32_t ap = warp; ap < total; ap += nw) {
        const uint32_t mb = ap >> 4;
        const uint32_t rp = ap & 15u;
        const uint32_t sr = (rp << 1) + lrow;
        const uint32_t g = a_base + (m_row + (mb << 5) + (rp << 1)) * k + kb + lane_g;
        const uint32_t d = dst + (mb << 12) + ((sr >> 4) << 11) +
                           ((sr & 15u) << 4) + lane_d;
        gpu_shst(gpu_load_u32(g), gpu_tile_swz(d), 0);
    }
}

/* Cooperative B staging: stage all n_blocks B strips of one round into B-parity
 * base `dst`. Tiles land grouped by k-tile: group kt at kt*2048, tile
 * (nb*2 + half) at (nb*2+half)*256 within the group, rows swizzled
 * (gpu_tile_swz) — so one pass's 8 destination tiles are the 8 slots of one
 * group and its row-k chunks land on 8 distinct bank quads: degree 1.
 *
 * HOT PATH (n_blocks == 4, num_warps 4 or 8) — LINE-ALIGNED + CONTIGUOUS. The
 * SM tile is N_t = 128 B wide = exactly one cache line, so warp `warp` owns the
 * CONTIGUOUS k-row block [warp*rpw, warp*rpw+rpw) (rpw = 64/num_warps = 8 or
 * 16), which stays inside ONE k-tile group (kr0>>4 constant). One pass per
 * k-row reads that k-row's full 128 contiguous N-bytes (lane l -> N-col
 * n_col+4l, w_B=1 — every DRAM line fully used) and scatters to the group's 8
 * tiles by lane (tile nb*2+half = l>>2). g0/d0 are hoisted; each pass advances
 * g by N (next k-row) and the UNSWIZZLED cursor d by 16 B (next tile row) by
 * CONSTANT increment — no per-pass multiply or bit-slicing; the swizzle is the
 * hoisted per-lane XOR key s at the store (d bits 10:8 = the lane's tile slot,
 * constant across the run). Staging per-n_block instead would fetch each line
 * four times at 25% use and the re-tile's AI gain evaporates. General
 * n_blocks<4 (num_warps 1/2/3): narrower-than-a-line tile, per-unit partition
 * (unit u -> strip k-rows 4u..4u+4), accepted higher waste at those counts. */
GPU_INLINE void mm_stage_b(uint32_t b_base, uint32_t n_col, uint32_t n,
                           uint32_t kb, uint32_t dst) {
    const uint32_t l = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    if (nw >= 4u) {                                 /* n_blocks == 4 */
        const uint32_t m_bands = nw >> 2;           /* nw/4 */
        const uint32_t rpw = 32u >> m_bands;        /* 16 (nw=4) or 8 (nw=8) */
        const uint32_t kr0 = warp * rpw;
        const uint32_t lane_d = ((l >> 2) << 8) +       /* tile nb*2+half: 256 */
                                ((l & 3u) << 2);        /* word in tile row */
        uint32_t g = b_base + (kb + kr0) * n + n_col + (l << 2);
        uint32_t d = dst + ((kr0 >> 4) << 11) +
                     ((kr0 & 15u) << 4) + lane_d;
        const uint32_t s = (d >> 4) & 0x70u;            /* tile swizzle key */
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t blk = rpw >> 2; blk != 0u; --blk) { /* rpw is 8 or 16 */
            gpu_shst(gpu_load_u32(g), d ^ s, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
            gpu_shst(gpu_load_u32(g), d ^ s, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
            gpu_shst(gpu_load_u32(g), d ^ s, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
            gpu_shst(gpu_load_u32(g), d ^ s, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
        }
        return;
    }
    const uint32_t n_blocks = nw;
    const uint32_t lane_g = (l >> 3) * n + ((l & 7u) << 2);
    const uint32_t lane_d = (((l & 7u) >> 2) << 8) + ((l >> 3) << 4) +
                            ((l & 3u) << 2);
    const uint32_t total = n_blocks << 4;
    for (uint32_t bu = warp; bu < total; bu += nw) {
        const uint32_t nb = bu >> 4;
        const uint32_t u = bu & 15u;
        const uint32_t g = b_base + (kb + (u << 2)) * n + n_col + (nb << 5) + lane_g;
        const uint32_t d = dst + ((u >> 2) << 11) + (nb << 9) +
                           ((u & 3u) << 6) + lane_d;
        gpu_shst(gpu_load_u32(g), gpu_tile_swz(d), 0);
    }
}

/* Stage the A super-strip whose base K-column is `kb` into parity base `dst`,
 * picking the full-line (mm_stage_a) vs half-line (mm_stage_a_half) path by the
 * ONE half-line threshold: a strip is full iff it has >= 128 K-columns left
 * (k - kb >= 128), else it is the ragged 64-K tail. Every A-staging site funnels
 * through here so the threshold lives in exactly one place. */
GPU_INLINE void mm_stage_a_auto(uint32_t a_base, uint32_t m_row, uint32_t k,
                                uint32_t kb, uint32_t dst) {
    if (k - kb >= 128u) {
        mm_stage_a(a_base, m_row, k, kb, dst);
    } else {
        mm_stage_a_half(a_base, m_row, k, kb, dst);
    }
}

/* No per-warp completion wait is needed after staging. Spec 5.7 guarantees the
 * same-warp RAW direction — a warp's own SHSTs are visible to its own later
 * TMMA/TMEMLD operand fetch on program order alone — and the round's
 * BARRIER_vis promotes those per-warp facts to the cross-warp visibility the
 * cooperative partition needs. */
#define MM_STAGE_WAIT() do { } while (0)

#else   /* !MM_SIMT_STAGE */
/* ===========================================================================
 * COPY-ENGINE STAGING PATH (default) — spec 2.7 / 4.6.2. Both routines below
 * emit exactly one CPSHAPE plus a round-robin slice of CPASYNC descriptors;
 * they issue NO loads, NO SHSTs, and no address arithmetic beyond the two
 * cursors. See the file header (STAGING IS COPY-ENGINE DESCRIPTORS,
 * DESCRIPTOR DISTRIBUTION, RAGGED K-TAIL) for the derivation.
 * ========================================================================= */

/* Byte distance between consecutive A M-row-groups in a parity. Non-MT16 packs
 * two 16-row groups (mrg 0/1) per 4,096-B band, so consecutive groups are
 * 2,048 B apart across bands too; MM_MT16 uses one group per band, so they are
 * a whole band apart. In both cases group g holds global rows
 * [m_row + 16g, m_row + 16g + 16). */
#if MM_MT16
#define MM_A_GROUP_STRIDE 4096u
#else
#define MM_A_GROUP_STRIDE 2048u
#endif

/* Shape words with row_bytes left at 0, to be OR-ed with the runtime L.
 * MM_TILE_R16 is one 16-row group per descriptor (group term identically
 * zero). MM_TILE_R64 covers four groups in one descriptor and is used only at
 * L = 128, where its group term (r>>4)*(L/16)*256 = (r>>4)*2,048 is exactly
 * the map's group stride (see the file header, ONE DESCRIPTOR PER STAGING
 * MOVE). */
#define MM_TILE_R16 GPU_CP_SHAPE_PACK(16u, 0u, GPU_CP_MODE_TILE)
#define MM_TILE_R64 GPU_CP_SHAPE_PACK(64u, 0u, GPU_CP_MODE_TILE)

/* Cooperative A staging: enqueue this warp's share of the m_t/16 TILE
 * descriptors that fill one A super-strip at parity base `dst`, `kb` being the
 * strip's base K-column. L = 128 for a full super-strip; the ragged K%128==64
 * tail is the same descriptor with L = 64 (tile slots 0..3 = the low K-half),
 * so the ONE half-strip threshold still lives in exactly one place and the two
 * cases share a single code path. */
GPU_INLINE void mm_stage_a_auto(uint32_t a_base, uint32_t m_row, uint32_t k,
                                uint32_t kb, uint32_t dst) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    /* m_bands = max(nw>>2, 1), branchless: nw>>2 is 0 exactly when nw < 4. */
    const uint32_t m_bands = gpu_select(nw >> 2, nw >> 2, 1u);
    const uint32_t n_grp = MM_MT16 ? m_bands : (m_bands << 1);
    /* k and kb are multiples of 64, so (k-kb)>>7 is nonzero iff >= 128 K-cols
     * remain — a full super-strip. Branchless (gpu_select) so the divergence
     * pass sees no branch at all on this warp-uniform predicate. */
    const uint32_t row_bytes = gpu_select((k - kb) >> 7, 128u, 64u);
    gpu_cp_shape(k, MM_TILE_R16 | row_bytes);
    uint32_t g = a_base + (m_row + (warp << 4)) * k + kb;
    uint32_t d = dst + warp * MM_A_GROUP_STRIDE;
    for (uint32_t i = warp; i < n_grp; i += nw) {
        gpu_cp_async(g, d);
        g += (nw << 4) * k;
        d += nw * MM_A_GROUP_STRIDE;
    }
}

/* Cooperative B staging: enqueue this warp's share of the 4 TILE descriptors
 * that fill one round's 64 k-rows x N_t bytes at parity base `dst`, one per
 * 16-k-row k-tile group (group t at dst + t*2048). L = N_t = 32*n_blocks, so a
 * descriptor row is the k-row's full N_t contiguous bytes across all strips
 * (w_B = 1) and lands on tile slots 0..2*n_blocks-1 of the group. */
GPU_INLINE void mm_stage_b(uint32_t b_base, uint32_t n_col, uint32_t n,
                           uint32_t kb, uint32_t dst) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    /* n_blocks = min(nw, 4), branchless (same nw>>2 predicate). */
    const uint32_t n_blocks = gpu_select(nw >> 2, 4u, nw);
    gpu_cp_shape(n, MM_TILE_R16 | (n_blocks << 5));
    uint32_t g = b_base + (kb + (warp << 4)) * n + n_col;
    uint32_t d = dst + (warp << 11);
    for (uint32_t t = warp; t < 4u; t += nw) {
        gpu_cp_async(g, d);
        g += (nw << 4) * n;
        d += nw << 11;
    }
}

#if MM_WARP_SPEC
/* SINGLE-ISSUER B staging: one round's 64 k-rows x 128 B as ONE TILE
 * descriptor {R = 64, L = 128, S = n}, its four 16-k-row groups landing
 * 2,048 B apart through the TILE group term (MM_TILE_R64) — byte-for-byte the
 * four R = 16 descriptors at dst + t*2048, without the three engine refills
 * their boundaries cost. Every warp-specialized shape stages B this way — its
 * SM tile is 128 columns wide whatever its M — so the routine lives here
 * rather than in either shape's file. NOINLINE: at two call sites per tile the
 * call is free, and the descriptor's address arithmetic stays out of the
 * round loop's register allocation. */
GPU_NOINLINE void mm_stage_b_single(uint32_t b_base, uint32_t n_col, uint32_t n,
                                    uint32_t kb, uint32_t dst) {
    gpu_cp_shape(n, MM_TILE_R64 | 128u);
    gpu_cp_async(b_base + kb * n + n_col, dst);
}
#endif  /* MM_WARP_SPEC */

/* Engine copies are ASYNC: the round loop drains this warp's own descriptors
 * before the round's BARRIER_vis promotes them to all-warp visibility (spec
 * 5.7 copy-engine ordering contract, rule 1). A full drain is exactly right —
 * at this point the only outstanding copies are the ones staged for THIS round
 * (the previous round's were drained by the previous MM_STAGE_WAIT). */
#define MM_STAGE_WAIT() gpu_cp_wait()
#endif  /* MM_SIMT_STAGE */

/* Rows in ONE per-warp accumulator parity: the warp's sub-tile height in TMEM
 * rows (32, or 16 for the single-M-row-group MM_MT16 sub-tile). Under
 * MM_SHADOW_EPILOG the warp owns TWO such parities and the row literals below
 * are offset by +/- MM_PAR_ROWS to name the other one. */
#if MM_MT16
#define MM_PAR_ROWS 16
#else
#define MM_PAR_ROWS 32
#endif

/* The per-round TMMA batch a warp issues into the orchestrator FIFO: two
 * MM_TMMA8 invocations (row-groups 0 and 16) = 16 TMMAs (one invocation = 8 at
 * MM_MT16, whose sub-tile is a single row-group). It is exactly the
 * gpu_twait_group threshold in the round loop: waiting for the counter to fall
 * to MM_TMMA_BATCH retires everything the warp issued BEFORE this round's batch
 * (the prior round's 16 TMMAs, and — in the single-parity form — the 32
 * tile-start TMEMZs) while this round's 16 stay in flight. Tie any change to
 * the MM_TMMA8 count. */
#if MM_MT16
#define MM_TMMA_BATCH 8u
#else
#define MM_TMMA_BATCH 16u
#endif

/* Cross-tile SMEM-parity continuity phase (bit 13 of a_off/b_off at the
 * 64-row shapes' 8 KB parities): the parity the NEXT tile's round-0 staging
 * must land in so it never clobbers a parity an in-flight batch is still
 * reading (S = strips = ceil(k/128), R = rounds = k/64). ONE definition shared
 * by the data-parallel walk and mm_ws_steer — a macro, not an inline, so both
 * expansions are textually identical and the =0 builds' -O1 byte-identity
 * cannot be perturbed. The A rule is factored over its parity bit because
 * matmul_narrow.c applies the same rule to 2 KB A parities (bit 11). */
#define MM_CONTINUITY_PHASE_A_AT(k, bit) ((((k) + 127u) >> 7) & 1u) << (bit)  /* (S&1)<<bit */
#define MM_CONTINUITY_PHASE_A(k) MM_CONTINUITY_PHASE_A_AT(k, 13)
#define MM_CONTINUITY_PHASE_B(k) (((k) >> 6) & 1u) << 13           /* (R&1)<<13 */

/* Zero one parity's TMEM rows, and read+store all of them back out. Manually
 * unrolled (NOT a C for-loop over the row offset): `row` must be a literal at
 * each gpu_tmemz/gpu_tmemrd site (gpu.h hardware-truth 4). The per-warp base
 * offset lives in the TMEM base register, so the literals here are just
 * OFF+0..OFF+31 with OFF = 0 for the base-relative parity the epilog reads and
 * OFF = +/-MM_PAR_ROWS for the other one (MM_SHADOW_EPILOG; the negative form
 * resolves through the spec 7.1 wrap-once rule, `(base + imm12) & 0xFFF`). */
#define MM_TMEMZ_LO16(OFF) do {                                               \
    gpu_tmemz((OFF)+0);  gpu_tmemz((OFF)+1);                                  \
    gpu_tmemz((OFF)+2);  gpu_tmemz((OFF)+3);                                  \
    gpu_tmemz((OFF)+4);  gpu_tmemz((OFF)+5);                                  \
    gpu_tmemz((OFF)+6);  gpu_tmemz((OFF)+7);                                  \
    gpu_tmemz((OFF)+8);  gpu_tmemz((OFF)+9);                                  \
    gpu_tmemz((OFF)+10); gpu_tmemz((OFF)+11);                                 \
    gpu_tmemz((OFF)+12); gpu_tmemz((OFF)+13);                                 \
    gpu_tmemz((OFF)+14); gpu_tmemz((OFF)+15);                                 \
} while (0)
#if MM_MT16
#define MM_TMEMZ_ALL32(OFF) MM_TMEMZ_LO16(OFF)
#else
#define MM_TMEMZ_ALL32(OFF) do {                                              \
    MM_TMEMZ_LO16(OFF);                                                       \
    gpu_tmemz((OFF)+16); gpu_tmemz((OFF)+17);                                 \
    gpu_tmemz((OFF)+18); gpu_tmemz((OFF)+19);                                 \
    gpu_tmemz((OFF)+20); gpu_tmemz((OFF)+21);                                 \
    gpu_tmemz((OFF)+22); gpu_tmemz((OFF)+23);                                 \
    gpu_tmemz((OFF)+24); gpu_tmemz((OFF)+25);                                 \
    gpu_tmemz((OFF)+26); gpu_tmemz((OFF)+27);                                 \
    gpu_tmemz((OFF)+28); gpu_tmemz((OFF)+29);                                 \
    gpu_tmemz((OFF)+30); gpu_tmemz((OFF)+31);                                 \
} while (0)
#endif

/* SOFTWARE READBACK DRAIN (gpu.h hardware-truth 3a). The round loop exits on
 * its partial gpu_twait_group(MM_TMMA_BATCH), so the LAST round's batch of
 * MM_TMMA_BATCH TMMAs is still in flight when an epilog starts; reading a TMEM
 * row one of them has not yet retired is UNPREDICTABLE. ONE drain covers the
 * whole 32-row (16 at MM_MT16) readback sequence. Placed as LATE as possible —
 * after each epilog's address setup and per-column bias/M loads, immediately
 * before its first TMEMRD — so that setup issues in the shadow of the drain
 * instead of behind it (measured: draining at the call site instead costs
 * ~18 cycles per epilog site).
 *
 * Under MM_SHADOW_EPILOG the drain is the WAIT-GROUP form, not a full drain:
 * the caller has already enqueued the NEXT SM tile's MM_SHADOW_GROUP ops
 * (MM_PAR_ROWS TMEMZ + MM_TMMA_BATCH TMMAs, all into the OTHER parity), so
 * "outstanding <= MM_SHADOW_GROUP" is exactly "every op of the tile being read
 * has retired" by per-warp FIFO program order (spec 4.6.1) — while the array
 * keeps streaming the next tile. On the FINAL tile nothing new is enqueued, so
 * the caller issues a full gpu_twait() before the call and this threshold is
 * trivially already met. */
/* Under MM_WARP_SPEC the epilog is the FLEET's, and a fleet warp issues no
 * TMMA/TMEMZ/TMEMLD at all: its own outstanding-tensor counter is provably
 * zero, so the drain is a no-op and compiles out. The ordering against the
 * STEERING warp's writes is the per-tile BARRIER (spec 2.5/7.1's cross-warp
 * TWAIT -> BARRIER -> TMEMRD idiom), not a per-warp wait. */
#if MM_WARP_SPEC
#define MM_EPILOG_DRAIN() do { } while (0)
#elif MM_SHADOW_EPILOG
#define MM_SHADOW_GROUP (MM_TMMA_BATCH + MM_PAR_ROWS)
#define MM_EPILOG_DRAIN() gpu_twait_group(MM_SHADOW_GROUP)
#else
#define MM_EPILOG_DRAIN() gpu_twait()
#endif

#define MM_EPILOG_ONE(ROW, C_PTR, C_STRIDE)                                   \
    gpu_store_u32((C_PTR), gpu_tmemrd(ROW)); (C_PTR) += (C_STRIDE)
#define MM_EPILOG_LO16(C_PTR, C_STRIDE) do {                                  \
    MM_EPILOG_ONE(0,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(1,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(2,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(3,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(4,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(5,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(6,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(7,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(8,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(9,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(10, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(11, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(12, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(13, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(14, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(15, (C_PTR), (C_STRIDE)); \
} while (0)
#if MM_MT16
#define MM_EPILOG_ALL32(C_PTR, C_STRIDE) MM_EPILOG_LO16((C_PTR), (C_STRIDE))
#else
#define MM_EPILOG_ALL32(C_PTR, C_STRIDE) do {                                 \
    MM_EPILOG_LO16((C_PTR), (C_STRIDE));                                      \
    MM_EPILOG_ONE(16, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(17, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(18, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(19, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(20, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(21, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(22, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(23, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(24, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(25, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(26, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(27, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(28, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(29, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(30, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(31, (C_PTR), (C_STRIDE)); \
} while (0)
#endif

#if MM_SHADOW_EPILOG || MM_WARP_SPEC
/* Set the issuing warp's TMEM base to accumulator slot `q` = 2*warp + parity,
 * i.e. row MM_PAR_ROWS*q — the set-once idiom (spec 9.1) generalized to the
 * TWO parities per warp the 512-row TMEM affords (spec 7.1). gpu_set_tmem_base
 * needs a compile-time literal, hence the 16 literal arms; NOINLINE so the
 * arms exist ONCE for both call sites (kernel entry and the per-tile parity
 * flip). At 8 warps the top slot is q=15 -> base 480, rows 480..511 (240..255
 * at MM_MT16) — exactly the physical TMEM.
 *
 * MM_WARP_SPEC reuses the SAME 16 arms with a different reading of `q`: the
 * 512-row TMEM is two 256-row SM-TILE parities rather than 8 warps x 2, so
 * q = 8*parity + sub_tile selects the 32-row sub-tile the fleet drains, and
 * q = 8*parity (sub_tile 0) is the parity base the steering warp names its
 * absolute in-parity row literals against. Both readings land on base 32*q. */
GPU_NOINLINE void mm_set_tmem_base_q(uint32_t q) {
    switch (q) {
        case 0:  gpu_set_tmem_base(MM_PAR_ROWS * 0);  break;
        case 1:  gpu_set_tmem_base(MM_PAR_ROWS * 1);  break;
        case 2:  gpu_set_tmem_base(MM_PAR_ROWS * 2);  break;
        case 3:  gpu_set_tmem_base(MM_PAR_ROWS * 3);  break;
        case 4:  gpu_set_tmem_base(MM_PAR_ROWS * 4);  break;
        case 5:  gpu_set_tmem_base(MM_PAR_ROWS * 5);  break;
        case 6:  gpu_set_tmem_base(MM_PAR_ROWS * 6);  break;
        case 7:  gpu_set_tmem_base(MM_PAR_ROWS * 7);  break;
        case 8:  gpu_set_tmem_base(MM_PAR_ROWS * 8);  break;
        case 9:  gpu_set_tmem_base(MM_PAR_ROWS * 9);  break;
        case 10: gpu_set_tmem_base(MM_PAR_ROWS * 10); break;
        case 11: gpu_set_tmem_base(MM_PAR_ROWS * 11); break;
        case 12: gpu_set_tmem_base(MM_PAR_ROWS * 12); break;
        case 13: gpu_set_tmem_base(MM_PAR_ROWS * 13); break;
        case 14: gpu_set_tmem_base(MM_PAR_ROWS * 14); break;
        case 15: gpu_set_tmem_base(MM_PAR_ROWS * 15); break;
        default: break;
    }
}
#endif
/* mm_epilog stays a NOINLINE call: its c_ptr walk over 32 TMEMRD+store pairs
 * is a real live-set, and allocating it independently of the walk keeps it from
 * perturbing the caller's pinned (m,n)-walk state (measured: inlining it raised
 * the spill count and DRAM traffic). */
#if !MM_FUSE
GPU_NOINLINE void mm_epilog(uint32_t c_ptr, uint32_t c_row_stride) {
    MM_EPILOG_DRAIN();
    MM_EPILOG_ALL32(c_ptr, c_row_stride);
}
#else
/* ---- FUSED writeback epilogs (MM_FUSE modes; matmul_fused_params.h) --------
 * The requant/GELU/residual math is applied per TMEMRD row readback in a
 * NOINLINE epilog so none of its state is live across the K-round loop (the
 * same isolation rationale as mm_epilog). The per-element core is itself a
 * NOINLINE helper: the unrolled row sites stay small (TMEMRD + bias add +
 * call + store) and the IMEM cost of the 64-bit multiply/shift/saturate chain
 * is paid once, not 32 times. The math is copied VERBATIM from
 * requant_epilog_kernel.c / resid_add16_kernel.c so the fused output is
 * bit-identical to the standalone-launch composition. Shift amounts arrive
 * via the packed arg3 (warp-uniform), so the 64-bit variable-shift lowering's
 * internal branches prune; per-column bias/M are per-LANE data loaded once
 * per output tile (amortized over the sub-tile's rows). */
/* mulh via inline asm: at -O1 GCC lowers (int64)i32*(int64)i32 as a FULL
 * 64x64 DImode multiply (4 MUL-unit ops) instead of the widening mul+mulh
 * pair — on the single-slot 4-lane multiply unit (8-cycle occupancy per op)
 * that doubles the epilog's MUL pressure. Forcing the high word through mulh
 * pins every 64-bit product to exactly 2 MUL ops. */
static inline int32_t mmf_mulh32(int32_t x, int32_t y) {
    int32_t r;
    __asm__("mulh %0, %1, %2" : "=r"(r) : "r"(x), "r"(y));
    return r;
}

/* (int32)((x*y + (1<<(k-1))) >> k) on the widened 64-bit product — bit-
 * identical to gpt2_model.py sra_round, BRANCH-FREE (the generic int64
 * variable-shift lowering emits k>=32 branches the divergence pass would have
 * to instrument inside a NOINLINE callee), and SPECIALIZED by the shift's
 * compile-time-known side of 32 (the matmul_fused_params.h per-mode contract;
 * host-asserted in run_block). Two variants:
 *
 *   _hi: k in [33,63]. The rounding constant 2^(k-1) and the kept result
 *        bits live entirely in the HIGH product word: the low word can
 *        neither carry nor contribute a kept bit, so the low multiply is
 *        skipped outright — mulh + add + sra, ~4 ops.
 *   _lo: k in [1,31]. Classic two-word funnel: round in the low word,
 *        carry-propagate, (lo>>k)|(hi<<(32-k)), ~9 ops.
 *
 * All shift amounts are 32-bit with values in [0,31] — no branches. */
static inline int32_t mmf_mul_sra_round_hi(int32_t x, int32_t y, uint32_t k) {
    const int32_t hi = mmf_mulh32(x, y);
    return (hi + (int32_t)(1u << (k - 33u))) >> (k - 32u);
}
static inline int32_t mmf_mul_sra_round_lo(int32_t x, int32_t y, uint32_t k) {
    const uint32_t lo = (uint32_t)x * (uint32_t)y;
    const int32_t hi = mmf_mulh32(x, y);
    const uint32_t rnd = 1u << (k - 1u);
    const uint32_t lo2 = lo + rnd;
    const int32_t hi2 = hi + (int32_t)(lo2 < lo);
    return (int32_t)((lo2 >> k) | ((uint32_t)hi2 << (32u - k)));
}
static inline int32_t mmf_smax(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a > b), (uint32_t)a, (uint32_t)b);
}
static inline int32_t mmf_smin(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a < b), (uint32_t)a, (uint32_t)b);
}
static inline int32_t mmf_sat8(int32_t v) {
    return mmf_smax(mmf_smin(v, MMF_SAT8), -MMF_SAT8);
}

#if MM_FUSE == 1
GPU_NOINLINE int32_t mmf_rq8(int32_t a, int32_t mcol, uint32_t sa) {
    return mmf_sat8(mmf_mul_sra_round_hi(a, mcol, sa));
}
#elif MM_FUSE == 2
GPU_NOINLINE int32_t mmf_gelu8(int32_t a, int32_t mcol, int32_t gm,
                               uint32_t s1, uint32_t s2) {
    /* pre-GELU requant to Q4.11 (per-column M, shared s1). */
    const int32_t x411 = mmf_mul_sra_round_lo(a, mcol, s1);
    const int32_t xclip =
        mmf_smin(mmf_smax(x411, MMF_GELU_CLIP_LO), MMF_GELU_CLIP_HI);
    const int32_t gel = (int32_t)gpu_gelu((uint32_t)xclip);
    /* Branchless |x|>=16 passthrough via sign-shift AND masks (a zero-arm
     * gpu_select re-branchifies — see kernel_cc_programming_model.md's
     * zero-arm-select note). */
    const int32_t hi_mask = ~((x411 - MMF_GELU_BOUND) >> 31);
    const int32_t lo_mask = (x411 + (MMF_GELU_BOUND - 1)) >> 31;
    const int32_t gout = (x411 & hi_mask) | (gel & ~(hi_mask | lo_mask));
    return mmf_sat8(mmf_mul_sra_round_hi(gout, gm, s2));
}
#elif MM_FUSE == 3
static inline int32_t mmf_sat16(int32_t v) {
    return mmf_smax(mmf_smin(v, MMF_SAT16), -MMF_SAT16);
}
GPU_NOINLINE int32_t mmf_resid16(int32_t a, int32_t mcol, uint32_t sa,
                                 int32_t h, int32_t m16h, int32_t m16a,
                                 uint32_t sb) {
    const int32_t y8 = mmf_sat8(mmf_mul_sra_round_hi(a, mcol, sa));
    const int32_t acc = mmf_mul_sra_round_lo(h, m16h, sb) +
                        mmf_mul_sra_round_lo(y8, m16a, sb);
    return mmf_sat16(acc);
}
#endif

/* Fused epilog for the warp's sub-tile: (row0, col0) is the sub-tile origin in
 * the output, n the row stride. Opens its per-column bias/M loads FIRST, then
 * MM_EPILOG_DRAIN()s the warp's last TMMA batch just before the first TMEMRD,
 * so those DRAM loads ride the drain window. Under MM_WARP_SPEC the drain
 * compiles out (a fleet warp has nothing outstanding); the loads stay here
 * anyway — see the fused-fleet note in the file header for the measurement
 * that rejected prefetching them across the per-tile barrier. */
GPU_NOINLINE void mm_epilog_fused(uint32_t params, uint32_t row0, uint32_t col0,
                                  uint32_t n, uint32_t m_pack) {
    const uint32_t sa = (m_pack >> MMF_SHIFT_A_LSB) & MMF_SHIFT_MASK;
    const uint32_t sb = m_pack >> MMF_SHIFT_B_LSB;
    const uint32_t col = col0 + gpu_lane_id();
    const uint32_t y_base = gpu_load_u32(params + MMF_PARAM_Y);
    const int32_t bias =
        (int32_t)gpu_load_u32(gpu_load_u32(params + MMF_PARAM_BIAS) + col * 4u);
    const int32_t mcol =
        (int32_t)gpu_load_u32(gpu_load_u32(params + MMF_PARAM_M) + col * 4u);
#if MM_FUSE == 1
    (void)sb;
    uint32_t y_ptr = y_base + row0 * n + col;
    const uint32_t stride = n;
#define MMF_ONE(R) do {                                                       \
    const int32_t a_ = (int32_t)gpu_tmemrd(R) + bias;                          \
    *(volatile int8_t*)(uintptr_t)y_ptr = (int8_t)mmf_rq8(a_, mcol, sa);       \
    y_ptr += stride;                                                           \
} while (0)
#elif MM_FUSE == 2
    const int32_t gm =
        (int32_t)gpu_load_u32(gpu_load_u32(params + MMF_PARAM_GM) + col * 4u);
    uint32_t y_ptr = y_base + row0 * n + col;
    const uint32_t stride = n;
#define MMF_ONE(R) do {                                                       \
    const int32_t a_ = (int32_t)gpu_tmemrd(R) + bias;                          \
    *(volatile int8_t*)(uintptr_t)y_ptr =                                      \
        (int8_t)mmf_gelu8(a_, mcol, gm, sa, sb);                               \
    y_ptr += stride;                                                           \
} while (0)
#elif MM_FUSE == 3
    const uint32_t h_base = gpu_load_u32(params + MMF_PARAM_H);
    const int32_t m16h = (int32_t)gpu_load_u32(params + MMF_PARAM_M16H);
    const int32_t m16a = (int32_t)gpu_load_u32(params + MMF_PARAM_M16A);
    uint32_t h_ptr = h_base + (row0 * n + col) * 2u;
    uint32_t y_ptr = y_base + (row0 * n + col) * 2u;
    const uint32_t stride = n * 2u;
#define MMF_ONE(R) do {                                                       \
    const int32_t a_ = (int32_t)gpu_tmemrd(R) + bias;                          \
    const int32_t h_ = *(volatile int16_t*)(uintptr_t)h_ptr;                   \
    *(volatile int16_t*)(uintptr_t)y_ptr =                                     \
        (int16_t)mmf_resid16(a_, mcol, sa, h_, m16h, m16a, sb);                \
    h_ptr += stride;                                                           \
    y_ptr += stride;                                                           \
} while (0)
#endif
    MM_EPILOG_DRAIN();
#if MM_MT16
    /* LIVE-ROW BOUND (the narrow-M geometry). Here m_pack's M field is the
     * LIVE row count, which may be smaller than the 16-row sub-tile (a decode
     * step's B streams): rows at or past it are padding, so they are neither
     * computed nor stored and the output buffer's pad rows stay untouched.
     * `live` is warp-uniform (row0 and m_pack both are), so every row guard
     * is a uniform branch. A sub-tile whose origin is already past M (the
     * second M band of an 8-warp grid) has no live rows. */
    const uint32_t m_live = m_pack & MMF_M_MASK;
    const uint32_t live = gpu_select((uint32_t)(m_live > row0), m_live - row0, 0u);
#define MMF_ROW(R) do { if ((R) < live) { MMF_ONE(R); } } while (0)
    MMF_ROW(0);  MMF_ROW(1);  MMF_ROW(2);  MMF_ROW(3);
    MMF_ROW(4);  MMF_ROW(5);  MMF_ROW(6);  MMF_ROW(7);
    MMF_ROW(8);  MMF_ROW(9);  MMF_ROW(10); MMF_ROW(11);
    MMF_ROW(12); MMF_ROW(13); MMF_ROW(14); MMF_ROW(15);
#undef MMF_ROW
#else
    MMF_ONE(0);  MMF_ONE(1);  MMF_ONE(2);  MMF_ONE(3);
    MMF_ONE(4);  MMF_ONE(5);  MMF_ONE(6);  MMF_ONE(7);
    MMF_ONE(8);  MMF_ONE(9);  MMF_ONE(10); MMF_ONE(11);
    MMF_ONE(12); MMF_ONE(13); MMF_ONE(14); MMF_ONE(15);
    MMF_ONE(16); MMF_ONE(17); MMF_ONE(18); MMF_ONE(19);
    MMF_ONE(20); MMF_ONE(21); MMF_ONE(22); MMF_ONE(23);
    MMF_ONE(24); MMF_ONE(25); MMF_ONE(26); MMF_ONE(27);
    MMF_ONE(28); MMF_ONE(29); MMF_ONE(30); MMF_ONE(31);
#endif
#undef MMF_ONE
}
#endif  /* MM_FUSE */

#endif  /* MM_COMMON_H */
