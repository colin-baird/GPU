/* ============================================================================
 * matmul_shared_kernel.c — C port of tests/matmul_shared/matmul_shared_kernel.S
 * (kernel_cc frontend). Standard 2D-blocked shared-memory matmul
 * (INT8 x INT8 -> INT32), a faithful translation of the hand-written assembly.
 *
 * The SM computes one BM x BN output block at a time. For each BK-slice of K it
 * COOPERATIVELY stages an A-block (BM x BK) and a B-block (BK x BN) into the
 * per-SM scratchpad, BARRIERs, and the inner product reads both operands from
 * the scratchpad (SHLD). Each lane owns one output column and TM output rows,
 * holding TM running sums in the accumulator file across the whole K loop.
 *
 * All branch/loop bounds are warp-uniform (derived from kernel args, warp_id,
 * num_warps); lane_id only feeds addresses and data — preserving the SIMT
 * no-divergence contract exactly as the assembly does.
 *
 * REGISTER PRESSURE (the dominant kernel_cc parity lever): RV32 has 32 GPRs and
 * each lane owns a SEPARATE stack, so a single compiler spill — though uniform
 * across the warp — writes 32 distinct per-lane addresses 1 KB apart, i.e. 32
 * separate cache lines. A spill therefore costs ~32x a cheap recompute. So,
 * unlike a normal CPU port, this kernel deliberately RECOMPUTES staging addresses
 * with multiplies inside the loops (mirroring the assembly) instead of carrying
 * running pointers across the K loop: trading a 1-cycle `mul` for a 32-line DRAM
 * scatter is the right call here. Keeping the K-loop live set small is what keeps
 * the inner loops spill-free. See resources/kernel_cc_programming_model.md.
 *
 * Work assignment:
 *   * BN = 32 columns per block -> lane L owns block column L.
 *   * BM = num_warps * TM rows per block -> warp w owns block rows
 *     [w*TM, w*TM + TM); lane L accumulates acc[0..TM-1] for those rows.
 *
 * Scratchpad layout (byte offsets):
 *   As region: [0,             BM*64)        BM rows x (BK/4) words, row stride 64 B
 *   Bs region: [BM*64, BM*64 + BK*BN)        (BK/4) rows x BN words, row stride 128 B
 *
 * B is laid out K-chunk-major (Bp[kc][col] = B[4kc..4kc+3][col] at
 * b_base + (kc*N + col)*4); A is row-major packed (a_base + row*K + kc*4); C is
 * row-major INT32 (c_base + (row*N + col)*4). See matmul_shared_bench.cpp.
 * ============================================================================ */
#include "gpu.h"

#define TM            8u    /* output rows per lane (accumulators per lane) */
#define BN            32u   /* output columns per block (= SIMT lane width)  */
#define BK            64u   /* K-block (reduction tile); BK/4 = 16 chunks    */
#define KCH           (BK / 4u)        /* packed K-chunks per K-block = 16    */
#define AS_ROW_STRIDE (KCH * 4u)       /* As row stride in bytes = 64         */
#define BS_ROW_STRIDE (BN * 4u)        /* Bs row stride in bytes = 128        */

int kernel_main(uint32_t a_base, uint32_t b_base, uint32_t c_base,
                uint32_t m, uint32_t n, uint32_t k) {
    const uint32_t warp = gpu_warp_id();        /* uniform within a warp */
    const uint32_t lane = gpu_lane_id();
    const uint32_t num_warps = gpu_num_warps();
    const uint32_t bm = num_warps * TM;         /* BM = num_warps*TM rows/block */
    const uint32_t bs_base = bm * AS_ROW_STRIDE; /* Bs region base = BM*64      */

    /* Per-lane staging decomposition (As copies 2 rows/warp-iter: lanes 0..15 ->
       even row of the pair, 16..31 -> odd; each lane copies one K-chunk word). */
    const uint32_t kc = lane & 15u;             /* K-chunk within the block      */
    const uint32_t kc_byte = kc << 2;           /* kc*4                          */
    const uint32_t row_half = lane >> 4;        /* 0/1: which row of the pair    */

    for (uint32_t rb = 0u; rb < m; rb += bm) {
        for (uint32_t cb = 0u; cb < n; cb += BN) {
            gpu_acc_zero(0);
            gpu_acc_zero(1);
            gpu_acc_zero(2);
            gpu_acc_zero(3);
            gpu_acc_zero(4);
            gpu_acc_zero(5);
            gpu_acc_zero(6);
            gpu_acc_zero(7);

            for (uint32_t kk = 0u; kk < k; kk += BK) {
                /* ---- Stage As: As word (rl, kc) <- A[rb+rl][kk + 4*kc],
                   rl = 2*blk + row_half. Address recomputed per iter. ---- */
                for (uint32_t blk = warp; blk < (bm >> 1); blk += num_warps) {
                    const uint32_t rl = (blk << 1) + row_half;
                    const uint32_t a_addr = a_base + (rb + rl) * k + kk + kc_byte;
                    const uint32_t as_off = (rl << 6) + kc_byte;     /* rl*64 + kc*4 */
                    gpu_shst(gpu_load_u32(a_addr), as_off, 0);
                }

                /* ---- Stage Bs: lane L copies column L of K-chunk row kk/4+blk.
                   Bs word (blk, L) <- B[kk/4+blk][cb+L]. ---- */
                for (uint32_t blk = warp; blk < KCH; blk += num_warps) {
                    const uint32_t kcg = (kk >> 2) + blk;            /* global K-chunk */
                    const uint32_t b_addr = b_base + ((kcg * n) + cb + lane) * 4u;
                    const uint32_t bs_off = bs_base + (blk << 7) + (lane << 2);
                    gpu_shst(gpu_load_u32(b_addr), bs_off, 0);
                }
                __syncthreads();   /* all staged words visible before any read */

                /* ---- Inner product: acc[r] += A[r]*B. Broadcast A row across
                   lanes, per-lane B column. 8 independent accumulator chains,
                   each fed by its SHLD issued just ahead of its VDOT8. ---- */
                uint32_t bs_ptr = bs_base + (lane << 2);            /* Bs_base + lane*4 */
                uint32_t as_ptr = warp * (TM * AS_ROW_STRIDE);     /* warp As base     */
                for (uint32_t chunk = 0u; chunk < KCH; ++chunk) {
                    const uint32_t bword = gpu_shld(bs_ptr, 0);    /* per-lane B column */
                    vdot8(0, gpu_shld(as_ptr, 0), bword);
                    vdot8(1, gpu_shld(as_ptr, AS_ROW_STRIDE), bword);
                    vdot8(2, gpu_shld(as_ptr, 2 * AS_ROW_STRIDE), bword);
                    vdot8(3, gpu_shld(as_ptr, 3 * AS_ROW_STRIDE), bword);
                    vdot8(4, gpu_shld(as_ptr, 4 * AS_ROW_STRIDE), bword);
                    vdot8(5, gpu_shld(as_ptr, 5 * AS_ROW_STRIDE), bword);
                    vdot8(6, gpu_shld(as_ptr, 6 * AS_ROW_STRIDE), bword);
                    vdot8(7, gpu_shld(as_ptr, 7 * AS_ROW_STRIDE), bword);
                    bs_ptr += BS_ROW_STRIDE;   /* next Bs chunk (+128) */
                    as_ptr += 4u;              /* next As chunk (kc*4 += 4) */
                }
                __syncthreads();   /* all warps done reading before next staging */
            }

            /* ---- Write this block's TM results per lane to C. C row =
               rb + warp*TM + r; column = cb + lane. Address recomputed here. ---- */
            uint32_t c_ptr = c_base + (((rb + warp * TM) * n) + cb + lane) * 4u;
            const uint32_t c_row_stride = n << 2;   /* N*4 */
            gpu_store_u32(c_ptr, gpu_a2g(0)); c_ptr += c_row_stride;
            gpu_store_u32(c_ptr, gpu_a2g(1)); c_ptr += c_row_stride;
            gpu_store_u32(c_ptr, gpu_a2g(2)); c_ptr += c_row_stride;
            gpu_store_u32(c_ptr, gpu_a2g(3)); c_ptr += c_row_stride;
            gpu_store_u32(c_ptr, gpu_a2g(4)); c_ptr += c_row_stride;
            gpu_store_u32(c_ptr, gpu_a2g(5)); c_ptr += c_row_stride;
            gpu_store_u32(c_ptr, gpu_a2g(6)); c_ptr += c_row_stride;
            gpu_store_u32(c_ptr, gpu_a2g(7));
        }
    }
    return 0;
}
