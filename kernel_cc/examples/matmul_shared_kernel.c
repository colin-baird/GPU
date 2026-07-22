/* ============================================================================
 * matmul_shared_kernel.c — cooperative K-strip tensor-core matmul (kernel_cc).
 * Computes C[M x N] = A[M x K] . B[K x N], all row-major INT8, INT32
 * accumulate, via the weight-stationary 16x16 systolic array (TMMA). This is
 * the 64x128 SM-tile re-tiling of the cooperative design; see spec 9.1 and
 * resources/kernel_cc_programming_model.md for the full rationale.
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
 *     8 warps x 32 rows (256) exactly fills the 256-row TMEM.
 *   - Arithmetic intensity. Fixing the 8,192-accumulator TMEM area and
 *     minimizing waste-weighted perimeter M_t*w_A + N_t*w_B (w_A = 128/K_s = 2,
 *     w_B = 1 at N_t >= 128) gives N_t = 2*M_t -> 64x128, AI_eff = 8192/256 =
 *     32 (~29 with C write-through) vs 9.7 for the old 128x32 tile. Per K_s=64
 *     round the SM streams A 64 lines + B 64 lines = 16 KB for 524,288 MACs
 *     (~8 B/cyc required, deep under the 21.3 B/cyc DDR3-800 wall).
 *
 * SMEM MAP (per parity, at 8 warps):
 *   - A strips: one per m_band, 32 rows x 64 K-bytes = 2,048 B each, laid out
 *     as 8 contiguous 256 B tiles (2 M-row-groups x 4 k-tiles; tile (mrg,kt) at
 *     mrg*1024 + kt*256, element [i][kk] at i*16 + kk). Shared-READ by the 4
 *     warps of the band; cooperatively STAGED by all warps.
 *   - B strips: one per n_block, 64 k-rows x 32 N-bytes = 2,048 B each, laid
 *     out as 4 tile-pairs (tile-pair kt at kt*512: LO 256 B then HI 256 B).
 *     Shared-READ by the 2 warps of the block; cooperatively STAGED by all.
 *   - Per parity = (m_bands + n_blocks) * 2,048 B = 12,288 B; double-buffered
 *     (parity stride = that), total 24,576 B <= 32,768 B scratchpad.
 *   Both A and B strips ride the SAME double-buffered parity region: each round
 *   stages the NEXT round's whole parity (all strips) after issuing its TMMAs,
 *   overlapping fetch with array streaming. One gpu_twait() + __syncthreads()
 *   collective drain per round (spec 2.5/9.1) proves the parity being
 *   overwritten has no un-streamed reader.
 *
 * COOPERATIVE STAGING: 96 staging passes touching 128 DRAM lines/round (A: 32
 * two-line passes, B: 64 single-line passes) partitioned across the warps by
 * a stride-num_warps loop (12 passes/warp at 8 warps). Each pass is one
 * 32-lane global load + SMEM store; the
 * lane->(global,SMEM) swizzles (mm_stage_a / mm_stage_b) fold the tiled
 * destination so a row-major source needs no host-side transposition. B
 * staging is LINE-ALIGNED at the primary geometry (N_t = 128 B = one cache
 * line): each B pass reads one k-row's full 128 contiguous N-bytes across all
 * 4 n_block strips (w_B = 1), the move that realizes AI_eff = 32 — see
 * mm_stage_b for why per-n_block staging would fetch each line 4x.
 *
 * Host-side validation (matmul_shared_cc_bench.cpp) guarantees:
 *   num_warps in {1,2,3,4,8},  M % (32*m_bands) == 0,
 *   N % (32*n_blocks) == 0,  K % 64 == 0.
 *
 * REGISTER DISCIPLINE. This kernel sits at RV32's allocatable-register budget;
 * every spilled uniform scatters across the 32 per-lane stacks (one write-
 * allocate line per lane) unless the spill-interleave pass coalesces it, so the
 * (m,n)-walk state is PINNED to callee-saved registers, the staging swizzles are
 * rematerialized per call rather than held live, and the K-strip round loop is
 * kept free of un-inlined calls. Build with REQUIRE_SPILL_INTERLEAVE (a bail
 * fails the build).
 * ============================================================================ */
#include "gpu.h"

#define GPU_NOINLINE static __attribute__((noinline))

/* Cooperative A staging: stage all m_bands A strips of one K_s=64 round into
 * parity base `dst`. The strip lands as 8 contiguous 256 B tiles
 * (mrg*1024 + kt*256), the row-major 16x16 layout TMMA streams.
 *
 * HOT PATH (n_blocks == 4, num_warps 4 or 8). The 32 A-passes are split into
 * CONTIGUOUS 4-pass blocks — warp `warp` owns passes [4*warp, 4*warp+4), a run
 * of 4 row-pairs that stays inside ONE band (mb = warp>>2) and ONE M-row-group
 * (mrg constant). Contiguity makes both the global source and the tiled SMEM
 * dest linear: the per-round base (g0/d0, one multiply for g0) is hoisted out of
 * the pass sequence, and each pass advances g by 2*K (next row-pair) and d by
 * 32 B (next tile row-pair) by CONSTANT increment — no per-pass multiply, no
 * per-pass bit-slicing. The cursor-tie asm keeps g/d one register apiece.
 * General n_blocks<4 (num_warps 1/2/3) uses the per-pass stride partition. */
GPU_INLINE void mm_stage_a(uint32_t a_base, uint32_t m_row, uint32_t k,
                           uint32_t kb, uint32_t dst) {
    const uint32_t l = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t lane_g = (l >> 4) * k + ((l & 15u) << 2);
    const uint32_t lane_d = (((l & 15u) >> 2) << 8) + ((l & 3u) << 2);
    const uint32_t lrow = l >> 4;
    if (nw >= 4u) {                         /* n_blocks == 4 */
        const uint32_t mb = warp >> 2;      /* band (0 or 1) */
        const uint32_t q = warp & 3u;       /* 0..3 within band */
        const uint32_t mrg = q >> 1;        /* M-row-group (0 or 1) */
        const uint32_t twok = k << 1;
        uint32_t g = a_base + (m_row + (mb << 5) + (q << 3)) * k + kb + lane_g;
        uint32_t d = dst + (mb << 11) + (mrg << 10) +
                     ((((q & 1u) << 3) + lrow) << 4) + lane_d;
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t j = 0u; j < 4u; ++j) {
            gpu_shst(gpu_load_u32(g), d, 0);
            g += twok;
            d += 32u;
            __asm__("" : "+r"(g), "+r"(d));
        }
        return;
    }
    /* nw < 4u here (nw >= 4u returned above), so n_blocks == nw and
     * m_bands == nw / n_blocks == 1: one 16-row-pair band, 16 A-passes. */
    const uint32_t total = 16u;
    for (uint32_t ap = warp; ap < total; ap += nw) {
        const uint32_t mb = ap >> 4;
        const uint32_t rp = ap & 15u;
        const uint32_t sr = (rp << 1) + lrow;
        const uint32_t g = a_base + (m_row + (mb << 5) + (rp << 1)) * k + kb + lane_g;
        const uint32_t d = dst + (mb << 11) + ((sr >> 4) << 10) +
                           ((sr & 15u) << 4) + lane_d;
        gpu_shst(gpu_load_u32(g), d, 0);
    }
}

/* Cooperative B staging: stage all n_blocks B strips of one round into parity
 * base `dst` (B strips start after the m_bands A strips). B strips land as 4
 * tile-pairs (kt*512, LO then HI), each a row-major 16x16 tile TMMA streams.
 *
 * HOT PATH (n_blocks == 4, num_warps 4 or 8) — LINE-ALIGNED + CONTIGUOUS. The
 * SM tile is N_t = 128 B wide = exactly one cache line, so warp `warp` owns the
 * CONTIGUOUS k-row block [warp*rpw, warp*rpw+rpw) (rpw = 64/num_warps = 8 or
 * 16), which stays inside ONE k-tile (kr0>>4 constant). One pass per k-row
 * reads that k-row's full 128 contiguous N-bytes (lane l -> N-col n_col+4l,
 * w_B=1 — every DRAM line fully used) and scatters to the 4 n_block strips by
 * lane (strip = l>>3). g0/d0 are hoisted; each pass advances g by N (next
 * k-row) and d by 16 B (next tile row) by CONSTANT increment — no per-pass
 * multiply or bit-slicing. Staging per-n_block instead would fetch each line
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
        const uint32_t lane_d = ((l >> 3) << 11) +      /* n_block strip base */
                                (((l & 7u) >> 2) << 8) + /* LO/HI half */
                                ((l & 3u) << 2);         /* word in tile row */
        uint32_t g = b_base + (kb + kr0) * n + n_col + (l << 2);
        uint32_t d = dst + (m_bands << 11) + ((kr0 >> 4) << 9) +
                     ((kr0 & 15u) << 4) + lane_d;
        __asm__("" : "+r"(g), "+r"(d));
        for (uint32_t blk = rpw >> 2; blk != 0u; --blk) { /* rpw is 8 or 16 */
            gpu_shst(gpu_load_u32(g), d, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
            gpu_shst(gpu_load_u32(g), d, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
            gpu_shst(gpu_load_u32(g), d, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
            gpu_shst(gpu_load_u32(g), d, 0); g += n; d += 16u; __asm__("" : "+r"(g), "+r"(d));
        }
        return;
    }
    const uint32_t n_blocks = nw;
    const uint32_t a_region = 2048u;  /* m_bands == nw/n_blocks == 1 in this (nw < 4) path */
    const uint32_t lane_g = (l >> 3) * n + ((l & 7u) << 2);
    const uint32_t lane_d = (((l & 7u) >> 2) << 8) + ((l >> 3) << 4) +
                            ((l & 3u) << 2);
    const uint32_t total = n_blocks << 4;
    for (uint32_t bu = warp; bu < total; bu += nw) {
        const uint32_t nb = bu >> 4;
        const uint32_t u = bu & 15u;
        const uint32_t g = b_base + (kb + (u << 2)) * n + n_col + (nb << 5) + lane_g;
        const uint32_t d = dst + a_region + (nb << 11) + ((u >> 2) << 9) +
                           ((u & 3u) << 6) + lane_d;
        gpu_shst(gpu_load_u32(g), d, 0);
    }
}

/* Zero the warp's 32 output TMEM rows, and read+store all 32 back out. Manually
 * unrolled (NOT a C for-loop over the row offset): `row` must be a literal at
 * each gpu_tmemz/gpu_tmemrd site (gpu.h hardware-truth 4). The per-warp base
 * offset lives in the TMEM base register, so the literals here are just 0..31. */
#define MM_TMEMZ_ALL32 do {                                                   \
    gpu_tmemz(0);  gpu_tmemz(1);  gpu_tmemz(2);  gpu_tmemz(3);                \
    gpu_tmemz(4);  gpu_tmemz(5);  gpu_tmemz(6);  gpu_tmemz(7);                \
    gpu_tmemz(8);  gpu_tmemz(9);  gpu_tmemz(10); gpu_tmemz(11);               \
    gpu_tmemz(12); gpu_tmemz(13); gpu_tmemz(14); gpu_tmemz(15);               \
    gpu_tmemz(16); gpu_tmemz(17); gpu_tmemz(18); gpu_tmemz(19);               \
    gpu_tmemz(20); gpu_tmemz(21); gpu_tmemz(22); gpu_tmemz(23);               \
    gpu_tmemz(24); gpu_tmemz(25); gpu_tmemz(26); gpu_tmemz(27);               \
    gpu_tmemz(28); gpu_tmemz(29); gpu_tmemz(30); gpu_tmemz(31);               \
} while (0)

#define MM_EPILOG_ONE(ROW, C_PTR, C_STRIDE)                                   \
    gpu_store_u32((C_PTR), gpu_tmemrd(ROW)); (C_PTR) += (C_STRIDE)
#define MM_EPILOG_ALL32(C_PTR, C_STRIDE) do {                                 \
    MM_EPILOG_ONE(0,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(1,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(2,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(3,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(4,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(5,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(6,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(7,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(8,  (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(9,  (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(10, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(11, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(12, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(13, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(14, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(15, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(16, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(17, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(18, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(19, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(20, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(21, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(22, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(23, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(24, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(25, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(26, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(27, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(28, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(29, (C_PTR), (C_STRIDE)); \
    MM_EPILOG_ONE(30, (C_PTR), (C_STRIDE)); MM_EPILOG_ONE(31, (C_PTR), (C_STRIDE)); \
} while (0)

/* mm_tmemz is inlined (NO register operands — 32 immediate TMEMZ — so a call
 * boundary would only force the per-tile loop invariants to be saved/restored
 * across it for zero benefit). mm_epilog stays a NOINLINE call: its c_ptr walk
 * over 32 TMEMRD+store pairs is a real live-set, and allocating it independently
 * of kernel_main keeps it from perturbing the pinned (m,n)-walk state (measured:
 * inlining it raised the spill count and DRAM traffic). */
GPU_INLINE void mm_tmemz(void) { MM_TMEMZ_ALL32; }
GPU_NOINLINE void mm_epilog(uint32_t c_ptr, uint32_t c_row_stride) {
    MM_EPILOG_ALL32(c_ptr, c_row_stride);
}

/* One M-row-group's k-tiles for the warp's sub-tile: 4 k-tiles, LO/HI per tile
 * (8 TMMAs). A tile kt at A_BUF + kt*256; B tile-pair kt at B_BUF + kt*512
 * (LO), +256 (HI). TROW is the base-relative row of the row-group (0 or 16). A
 * warp's TMMAs reading its own just-staged tiles rely on same-warp issue
 * order. */
#define MM_TMMA8(A_BUF, B_BUF, TROW) do {                                     \
    gpu_tmma_lo((A_BUF),        (B_BUF),          (TROW));                     \
    gpu_tmma_hi((A_BUF),        (B_BUF) + 256u,   (TROW));                     \
    gpu_tmma_lo((A_BUF) + 256u, (B_BUF) + 512u,   (TROW));                     \
    gpu_tmma_hi((A_BUF) + 256u, (B_BUF) + 768u,   (TROW));                     \
    gpu_tmma_lo((A_BUF) + 512u, (B_BUF) + 1024u,  (TROW));                     \
    gpu_tmma_hi((A_BUF) + 512u, (B_BUF) + 1280u,  (TROW));                     \
    gpu_tmma_lo((A_BUF) + 768u, (B_BUF) + 1536u,  (TROW));                     \
    gpu_tmma_hi((A_BUF) + 768u, (B_BUF) + 1792u,  (TROW));                     \
} while (0)

int kernel_main(uint32_t a_base_a, uint32_t b_base_a, uint32_t c_base_a,
                uint32_t m_a, uint32_t n_a, uint32_t k_a) {
    /* Per-warp geometry, derived once from the identity CSRs. n_blocks columns
     * x m_bands rows of warps; this warp owns grid cell (mb, nb). */
    const uint32_t nw = gpu_num_warps();
    const uint32_t w = gpu_warp_id();
    const uint32_t n_blocks = nw < 4u ? nw : 4u;
    const uint32_t m_bands = nw / n_blocks;
    const uint32_t mb = w / n_blocks;
    const uint32_t nb = w - mb * n_blocks;
    const uint32_t m_t = m_bands << 5;                   /* SM tile M = 32*m_bands */
    const uint32_t n_t = n_blocks << 5;                  /* SM tile N = 32*n_blocks */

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

    /* Pinned (m,n)-walk state (see the register-discipline note in the header).
     * The (m_row, n_col) SM-tile origin is warp-UNIFORM (uniform bounds and
     * uniform strides), which the all-warp __syncthreads() in the K-loop
     * requires. */
    register uint32_t a_base asm("s1") = a_base_a;
    register uint32_t b_base asm("s2") = b_base_a;
    register uint32_t c_base asm("s3") = c_base_a;
    register uint32_t m      asm("s4") = m_a;
    register uint32_t n      asm("s5") = n_a;
    register uint32_t k      asm("s6") = k_a;
    register uint32_t m_row  asm("s7");
    register uint32_t n_col  asm("s8");
    const uint32_t stride = (m_bands + n_blocks) << 11;  /* parity stride (B) */
    const uint32_t a_off  = mb << 11;                    /* warp A strip @ parity */
    const uint32_t b_off  = (m_bands + nb) << 11;        /* warp B strip @ parity */

    for (m_row = 0u; m_row < m; m_row += m_t) {
        for (n_col = 0u; n_col < n; n_col += n_t) {
            mm_tmemz();

            /* Cooperative K-strip loop. Both A and B strips ride the double-
             * buffered parity region: stage round r+1 into the other parity
             * while TMMA(r) streams the current one. The twait + __syncthreads()
             * at the top of each round drains everyone's round r-1 TMMAs and
             * publishes round r's staged strips. `cur` toggles between parity
             * base 0 and `stride` via `cur = stride - cur`. */
            uint32_t cur = stride;
            gpu_twait();      /* drain own TMEMZs */
            __syncthreads();  /* all drained -> parity 0 dead */
            mm_stage_a(a_base, m_row, k, 0u, stride - cur);
            mm_stage_b(b_base, n_col, n, 0u, stride - cur);
            for (uint32_t kb = 0u; kb < k; kb += 64u) {
                gpu_twait();      /* drain OWN queued tensor ops */
                __syncthreads();  /* all drained round r-1; round r visible */
                cur = stride - cur;
                MM_TMMA8(cur + a_off,          cur + b_off, 0);
                MM_TMMA8(cur + a_off + 1024u,  cur + b_off, 16);
                if (kb + 64u < k) {
                    mm_stage_a(a_base, m_row, k, kb + 64u, stride - cur);
                    mm_stage_b(b_base, n_col, n, kb + 64u, stride - cur);
                }
            }

            mm_epilog(c_base + ((m_row + (mb << 5)) * n + n_col + (nb << 5) +
                                gpu_lane_id()) * 4u,
                      n << 2);
        }
    }

    return 0;
}
