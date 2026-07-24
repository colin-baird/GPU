/* ============================================================================
 * gemv_scalar_kernel.c — pure scalar-path SIMT GEMV for the M=1 (batch-1 decode)
 * projection shapes, kernel_cc frontend. Phase 2 of
 * project-plans/quietly-caching-heron.md, candidate path (c).
 *
 * Computes the raw int32 accumulator y[1][N] = x[1][K] . W[K][N], all operands
 * INT8, INT32 accumulate, WITHOUT the tensor core. The requant to int8 stays a
 * separate stage (requant_epilog), exactly as the tensor path leaves raw int32
 * for matmul_shared -> requant_epilog. W is row-major [K][N] int8 — the SAME
 * host-transposed weight layout matmul_shared consumes as its B operand, so no
 * new weight prep: a decode step can point either path at the identical weight
 * blob.
 *
 * At 1x64.64xT_cur the tensor core earns nothing (<=1/16 A-tile utilization,
 * spec 9.1 "GEMV is inefficient by design"); this scalar path spreads the N*K
 * MACs across warps/lanes with no TMMA, no TMEM, no shared memory, and no
 * barriers.
 *
 * COALESCED COLUMN OWNERSHIP. Lanes own ADJACENT output columns: a warp covers a
 * contiguous 32-column group, warps split the N space, and the K reduction is
 * the inner loop. For output column n = base + lane (base a per-warp 32-aligned
 * group origin):
 *   acc = sum_{kk<K} x[kk] * W[kk*N + n]
 * The W read W[kk*N + n] has 32 adjacent lanes touching 32 adjacent int8 bytes
 * (one cache line -> a single coalesced line request); x[kk] is a UNIFORM
 * broadcast load (all lanes, same byte). W is streamed with a carried row
 * pointer (+= N per K row) rather than a per-iteration multiply, to keep the
 * narrow multiply unit (spec 4.4) fed with the productive x*W MAC instead of an
 * address mul.
 *
 * UNIFORM GUARD / ZERO DIVERGENCE. The only control flow is the wave loop
 * `for (base = warp*32; base < N; base += num_warps*32)`. `base` derives solely
 * from warp_id + a uniform stride and the uniform arg N (never lane_id), so the
 * divergence pass prunes it. Because CONTRACT `N % 32 == 0` holds (every decode
 * projection shape: 2304/768/3072/768/50304 are all multiples of 32) and `base`
 * is 32-aligned, `base < N` implies `base + lane < N` for every lane — so there
 * is no per-lane column guard at all and runtime divergence is 0 by
 * construction (the bench asserts divergent_branches == 0).
 *
 * ARGS (crt0 marshals six):
 *   arg0 x_base   int8  [K]      (the single activation row)
 *   arg1 w_base   int8  [K][N]   (row-major weight, == matmul_shared's B)
 *   arg2 y_base   int32 [N]      (raw accumulator output)
 *   arg3 n        uint32         (output columns; MUST be a multiple of 32)
 *   arg4 k        uint32         (reduction length)
 *   arg5 unused
 * ============================================================================ */
#include "gpu.h"

int kernel_main(uint32_t x_base, uint32_t w_base, uint32_t y_base,
                uint32_t n, uint32_t k, uint32_t arg5) {
    (void)arg5;
    const uint32_t lane = gpu_lane_id();
    const uint32_t warp = gpu_warp_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t stride = nw << 5;          /* num_warps * 32 columns per wave */

    /* Wave loop: warp-uniform bound + stride (no lane_id) -> pruned, no SETRPC. */
    for (uint32_t base = warp << 5; base < n; base += stride) {
        const uint32_t col = base + lane;     /* base 32-aligned, n%32==0 -> col<n */
        int32_t acc = 0;
        uint32_t w_ptr = w_base + col;        /* W[0*N + col]; carried += n per row */
        for (uint32_t kk = 0; kk < k; ++kk) {
            const int32_t xk =
                *(volatile int8_t*)(uintptr_t)(x_base + kk);   /* uniform broadcast */
            const int32_t wkn =
                *(volatile int8_t*)(uintptr_t)w_ptr;           /* coalesced across lanes */
            acc += xk * wkn;
            w_ptr += n;
        }
        *(volatile int32_t*)(uintptr_t)(y_base + col * 4u) = acc;
    }
    return 0;
}
