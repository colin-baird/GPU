/* ============================================================================
 * matmul_shared_kernel.c — C port of tests/matmul_shared/matmul_shared_kernel.S
 * (kernel_cc frontend). Tensor-core matmul: C[M x N] = A[M x K] . B[K x N],
 * all row-major INT8, INT32 accumulate, via the weight-stationary 16x16
 * systolic array. This is a port of the COOPERATIVE K-STRIP design — see
 * matmul_shared_kernel.S's header comment for the full rationale. Summary:
 *
 *   - Warp w owns the 16-row M-band(s) [w*16, w*16+16) (TMEM rows are
 *     per-warp immediates), but all warps walk (n, k) in LOCKSTEP and share
 *     ONE cooperatively staged B strip per 64-element K-strip round, so B is
 *     fetched from DRAM once per M-pass instead of once per warp.
 *   - The B strip is DOUBLE-BUFFERED (ping-pong parity at 8192 + p*2048):
 *     each round stages the NEXT round's strip after issuing its own TMMAs,
 *     overlapping the fetch with array streaming. One gpu_twait() +
 *     __syncthreads() collective drain per round (spec sec 2.5/9.1 idiom)
 *     proves the parity being overwritten has no un-streamed reader; the
 *     private A strips (warp w at w*1024, four contiguous 256 B tiles per
 *     64-element strip) need only the warp's own gpu_twait().
 *   - A is staged in line-friendly 64-element strips: 8 row-pair passes,
 *     each 32-lane load covering two full 64 B row segments.
 *
 * TMEM rows are immediate-only (gpu.h hardware-truth 4), so every
 * TMEMZ/TMMA/TMEMRD site needs the warp's row base as a literal. Unlike the
 * .S (which instantiates the whole body 8x) and the previous C port (which
 * inlined mm_body 8x and OVERFLOWED the 8 KB IMEM once the cooperative
 * round body grew), this port keeps ONE shared copy of the loops and staging
 * code and switches on warp_id only inside the three TMEM-touching blocks
 * (MM_TMEMZ / the per-round TMMA batch / the epilog readback), each an 8-way
 * switch over literal-baked arms; the K-strip round loop itself is ALSO
 * instantiated per warp inside a dispatch switch (macro MM_KB_LOOP) so the
 * hot path contains no function calls -- see MM_KB_LOOP's comment. All the
 * switches are warp-uniform (warp_id is lane-uniform). Everything
 * else that was assembly-time-literal in the .S (the B staging unit start =
 * warp_id, the A strip base = warp*1024, the initial M-row = warp*16) is an
 * ordinary runtime value here. See resources/kernel_cc_programming_model.md.
 *
 * Host-side validation (matmul_shared_cc_bench.cpp) guarantees:
 *   N % 32 == 0,  K % 64 == 0,  M % (num_warps*16) == 0.
 * ============================================================================ */
#include "gpu.h"

/* Cooperative staging of one 64x32 B strip into the ping-pong parity at
 * `dst_base`. Unit u covers strip k-rows 4u..4u+4 with one 32-lane pass
 * (lane l -> k-row 4u + (l>>3), byte-in-row (l&7)*4); warp w stages units
 * u = w, w+num_warps, ... — a partition of 0..15 for any num_warps <= 16.
 * `b_gn` folds every k-invariant global term (b_base + n_col + the lane's
 * (l>>3)*N + (l&7)*4 decomposition) and `lane_dst` folds the parity base and
 * the lane's SMEM decomposition ((l&7)>>2)*256 + (l>>3)*16 + (l&3)*4 -- both
 * folded by the caller to keep the register live-set small (this kernel sits
 * right at RV32's allocatable-register budget; every extra live value spills,
 * and a spilled uniform scatters across the 32 per-lane stacks, costing a
 * write-allocate line fetch per lane). The strip lands as four 512 B
 * tile-PAIRS (pair t at +t*512: B_lo 256 B then B_hi 256 B). */
GPU_INLINE void b_stage_units(uint32_t b_gn, uint32_t n, uint32_t kb,
                              uint32_t lane_dst, uint32_t warp,
                              uint32_t num_warps) {
    for (uint32_t u = warp; u < 16u; u += num_warps) {
        const uint32_t g = b_gn + (kb + (u << 2)) * n;
        const uint32_t d = lane_dst + ((u >> 2) << 9) + ((u & 3u) << 6);
        gpu_shst(gpu_load_u32(g), d, 0);
    }
}

/* One A-strip staging pass: 32 lanes cover two full 64 B row segments. The
 * global cursor walks by 2K (a row pair) and the SMEM cursor by 32 B per
 * pass; gpu_shst's IMM must be a literal token, so the cursor lives in a
 * register and IMM stays 0. The empty asm ties each pass's cursors to ONE
 * register apiece: without it, GCC reassociates the 8-pass chain into
 * several parallel base+offset cursors, and the extra live registers push
 * the surrounding loop state into per-lane stack spills (32-line scattered
 * accesses -- see b_stage_units) that cost far more than the serial chain. */
#define MM_A_PASS(G, D, TWO_K) do {                                           \
    gpu_shst(gpu_load_u32(G), (D), 0);                                        \
    (G) += (TWO_K);                                                           \
    (D) += 32u;                                                               \
    __asm__("" : "+r"(G), "+r"(D));                                           \
} while (0)

/* Zero all 16 TMEM rows of the super-tile at TROW, and read+store all 16 rows
 * back out. Manually unrolled (NOT a C for-loop over the row offset): `row`
 * must be a literal at each individual gpu_tmemz/gpu_tmemrd call site (gpu.h
 * hardware-truth 4) -- a loop-carried offset added to TROW would need the
 * compiler to fully unroll the loop before the "i" asm constraint is checked,
 * which is not guaranteed at any optimization level. A flat sequence of
 * TROW+<literal> expressions, by contrast, is an ordinary compile-time
 * constant expression once TROW itself is inlined to a literal (no unrolling
 * required) -- exactly mirroring the 16 explicit TMEMZ/TMEMRD lines in
 * matmul_shared_kernel.S. */
#define MM_TMEMZ_ALL16(TROW) do {                                             \
    gpu_tmemz((TROW)+0);  gpu_tmemz((TROW)+1);  gpu_tmemz((TROW)+2);          \
    gpu_tmemz((TROW)+3);  gpu_tmemz((TROW)+4);  gpu_tmemz((TROW)+5);          \
    gpu_tmemz((TROW)+6);  gpu_tmemz((TROW)+7);  gpu_tmemz((TROW)+8);          \
    gpu_tmemz((TROW)+9);  gpu_tmemz((TROW)+10); gpu_tmemz((TROW)+11);         \
    gpu_tmemz((TROW)+12); gpu_tmemz((TROW)+13); gpu_tmemz((TROW)+14);         \
    gpu_tmemz((TROW)+15);                                                     \
} while (0)

#define MM_EPILOG_ALL16(TROW, C_PTR, C_STRIDE) do {                           \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+0));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+1));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+2));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+3));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+4));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+5));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+6));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+7));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+8));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+9));  (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+10)); (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+11)); (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+12)); (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+13)); (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+14)); (C_PTR) += (C_STRIDE);     \
    gpu_store_u32((C_PTR), gpu_tmemrd((TROW)+15));                            \
} while (0)

/* The three TMEM-row-literal blocks, each an 8-way warp_id switch over
 * literal-baked arms (see header). Deliberately NOT inlined: as real calls,
 * each body's register needs are allocated independently, so the big switch
 * arms cannot force the caller's loop state into per-lane stack spills (a
 * spilled uniform costs a 32-line scattered access -- see b_stage_units). */
#define GPU_NOINLINE static __attribute__((noinline))
GPU_NOINLINE void mm_tmemz_for_warp(uint32_t warp) {
    switch (warp) {
        case 0: MM_TMEMZ_ALL16(0);   break;
        case 1: MM_TMEMZ_ALL16(16);  break;
        case 2: MM_TMEMZ_ALL16(32);  break;
        case 3: MM_TMEMZ_ALL16(48);  break;
        case 4: MM_TMEMZ_ALL16(64);  break;
        case 5: MM_TMEMZ_ALL16(80);  break;
        case 6: MM_TMEMZ_ALL16(96);  break;
        case 7: MM_TMEMZ_ALL16(112); break;
        default: break;
    }
}

/* 4 k-tiles: TMMA_LO/HI per tile (async, queued). A warp's TMMAs reading its
 * own just-staged tiles rely on same-warp issue order, as the .S does. */
#define MM_TMMA8(A_BUF, CUR, TROW) do {                                       \
    gpu_tmma_lo((A_BUF),        (CUR),          (TROW));                      \
    gpu_tmma_hi((A_BUF),        (CUR) + 256u,   (TROW));                      \
    gpu_tmma_lo((A_BUF) + 256u, (CUR) + 512u,   (TROW));                      \
    gpu_tmma_hi((A_BUF) + 256u, (CUR) + 768u,   (TROW));                      \
    gpu_tmma_lo((A_BUF) + 512u, (CUR) + 1024u,  (TROW));                      \
    gpu_tmma_hi((A_BUF) + 512u, (CUR) + 1280u,  (TROW));                      \
    gpu_tmma_lo((A_BUF) + 768u, (CUR) + 1536u,  (TROW));                      \
    gpu_tmma_hi((A_BUF) + 768u, (CUR) + 1792u,  (TROW));                      \
} while (0)

GPU_NOINLINE void mm_epilog_for_warp(uint32_t warp, uint32_t c_ptr,
                                   uint32_t c_row_stride) {
    switch (warp) {
        case 0: MM_EPILOG_ALL16(0,   c_ptr, c_row_stride); break;
        case 1: MM_EPILOG_ALL16(16,  c_ptr, c_row_stride); break;
        case 2: MM_EPILOG_ALL16(32,  c_ptr, c_row_stride); break;
        case 3: MM_EPILOG_ALL16(48,  c_ptr, c_row_stride); break;
        case 4: MM_EPILOG_ALL16(64,  c_ptr, c_row_stride); break;
        case 5: MM_EPILOG_ALL16(80,  c_ptr, c_row_stride); break;
        case 6: MM_EPILOG_ALL16(96,  c_ptr, c_row_stride); break;
        case 7: MM_EPILOG_ALL16(112, c_ptr, c_row_stride); break;
        default: break;
    }
}

/* Rematerialize the lane-invariant SMEM staging destinations from CSRs at
 * each use site (a handful of ALU ops) instead of keeping them live across
 * the loops -- register pressure, not instruction count, is what hurts here.
 * A strip dest = warp*1024 + ((l&15)>>2)*256 + (l>>4)*16 + (l&3)*4 (the
 * ((l&15)>>2) term is the tile split: byte 16t of a strip row lands in
 * contiguous 256 B tile t). B strip dest (parity-relative) =
 * ((l&7)>>2)*256 + (l>>3)*16 + (l&3)*4 (LO/HI half select). */
GPU_INLINE uint32_t a_lane_dest_remat(uint32_t warp) {
    const uint32_t l = gpu_lane_id();
    return (warp << 10) + (((l & 15u) >> 2) << 8) + ((l >> 4) << 4) +
           ((l & 3u) << 2);
}
GPU_INLINE uint32_t b_lane_dest_remat(void) {
    const uint32_t l = gpu_lane_id();
    return (((l & 7u) >> 2) << 8) + ((l >> 3) << 4) + ((l & 3u) << 2);
}

/* The whole per-(m,n) K-strip loop for one warp, with the TMEM row base
 * baked as a literal. Instantiated once per warp inside the dispatch switch
 * below (mirroring the .S's per-warp MM_BODY): keeping the round path free
 * of function calls is what keeps it free of per-lane stack traffic -- a
 * call clobbers every caller-saved register, and anything the allocator
 * then parks in a stack slot costs a 32-line scattered access per touch
 * (see b_stage_units's comment). Inside the arm the live set (folded
 * global bases, n/k bounds, kb, cur, the staging cursors) fits the
 * register file outright. */
#define MM_KB_LOOP(TROW, A_GM, B_GN, N_, K_, CUR)                             \
    do {                                                                      \
        (CUR) = 8192u + 2048u;                                                \
        gpu_twait();     /* drain own tensor ops (incl. the TMEMZs) */        \
        __syncthreads(); /* ALL drained -> parity 0 is dead */                \
        b_stage_units((B_GN), (N_), 0u,                                       \
                      ((CUR) ^ 2048u) + b_lane_dest_remat(),                  \
                      (uint32_t)(TROW) >> 4, gpu_num_warps());                \
        for (uint32_t kb = 0u; kb < (K_); kb += 64u) {                        \
            gpu_twait();     /* drain OWN queued tensor ops */                \
            __syncthreads(); /* ALL drained round r-1; B(r) visible */        \
            (CUR) ^= 2048u;  /* flip: current strip = B(r) */                 \
            uint32_t g = (A_GM) + kb;                                         \
            uint32_t d = a_lane_dest_remat((uint32_t)(TROW) >> 4);            \
            const uint32_t two_k = (K_) << 1;                                 \
            MM_A_PASS(g, d, two_k);                                           \
            MM_A_PASS(g, d, two_k);                                           \
            MM_A_PASS(g, d, two_k);                                           \
            MM_A_PASS(g, d, two_k);                                           \
            MM_A_PASS(g, d, two_k);                                           \
            MM_A_PASS(g, d, two_k);                                           \
            MM_A_PASS(g, d, two_k);                                           \
            MM_A_PASS(g, d, two_k);                                           \
            MM_TMMA8(((uint32_t)(TROW)) << 6, (CUR), (TROW));                 \
            if (kb + 64u < (K_)) {                                            \
                b_stage_units((B_GN), (N_), kb + 64u,                         \
                              ((CUR) ^ 2048u) + b_lane_dest_remat(),          \
                              (uint32_t)(TROW) >> 4, gpu_num_warps());        \
            }                                                                 \
        }                                                                     \
    } while (0)

int kernel_main(uint32_t a_base, uint32_t b_base, uint32_t c_base_a,
                uint32_t m_a, uint32_t n_a, uint32_t k_a) {
    /* The eight values live across the whole (m, n) walk, PINNED to
     * callee-saved registers. Left to its own devices the allocator gives
     * the callee-saved registers to the switch arms' internals and keeps
     * THESE in stack slots (load-modify-store per n iteration) -- and on
     * this ABI every stack-slot access scatters across the 32 per-lane
     * stacks (one line fetch per lane; see b_stage_units's comment).
     * Pinning removes that discretion. The arms are call-free, so their
     * internals (kb, cur, the staging cursors) live entirely in
     * caller-saved registers and never touch the stack either. */
    register uint32_t a_g0   asm("s1");
    register uint32_t b_g0   asm("s2");
    register uint32_t c_base asm("s3") = c_base_a;
    register uint32_t m      asm("s4") = m_a;
    register uint32_t n      asm("s5") = n_a;
    register uint32_t k      asm("s6") = k_a;
    register uint32_t m_row  asm("s7");
    register uint32_t n_col  asm("s8");

    /* Fold every loop-invariant global-address term into one base each:
     * a_g0 = a_base + (lane>>4)*K + (lane&15)*4 (A strip, pass row 0)
     * b_g0 = b_base + (lane>>3)*N + (lane&7)*4  (B strip, unit row 0)
     * warp_id/lane_id/num_warps are re-read from their CSRs where needed
     * (one csrr apiece) rather than held live. */
    {
        const uint32_t lane0 = gpu_lane_id();
        a_g0 = a_base + (lane0 >> 4) * k + ((lane0 & 15u) << 2);
        b_g0 = b_base + (lane0 >> 3) * n + ((lane0 & 7u) << 2);
    }

    /* Identical trip counts across warps -- the all-warp __syncthreads()
     * depends on m/n/k/num_warps being warp-uniform. */
    for (m_row = gpu_warp_id() << 4; m_row < m;
         m_row += gpu_num_warps() << 4) {
        for (n_col = 0u; n_col < n; n_col += 32u) {
            mm_tmemz_for_warp(gpu_warp_id());

            uint32_t cur;
            switch (gpu_warp_id()) {
                case 0: MM_KB_LOOP(0,   a_g0 + m_row * k, b_g0 + n_col, n, k, cur); break;
                case 1: MM_KB_LOOP(16,  a_g0 + m_row * k, b_g0 + n_col, n, k, cur); break;
                case 2: MM_KB_LOOP(32,  a_g0 + m_row * k, b_g0 + n_col, n, k, cur); break;
                case 3: MM_KB_LOOP(48,  a_g0 + m_row * k, b_g0 + n_col, n, k, cur); break;
                case 4: MM_KB_LOOP(64,  a_g0 + m_row * k, b_g0 + n_col, n, k, cur); break;
                case 5: MM_KB_LOOP(80,  a_g0 + m_row * k, b_g0 + n_col, n, k, cur); break;
                case 6: MM_KB_LOOP(96,  a_g0 + m_row * k, b_g0 + n_col, n, k, cur); break;
                case 7: MM_KB_LOOP(112, a_g0 + m_row * k, b_g0 + n_col, n, k, cur); break;
                default: break;
            }
            (void)cur;

            mm_epilog_for_warp(
                gpu_warp_id(),
                c_base + (m_row * n + n_col + gpu_lane_id()) * 4u, n << 2);
        }
    }

    return 0;
}
