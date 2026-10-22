/* ============================================================================
 * layernorm_full_kernel.c — mean-subtracted LayerNorm with per-channel gamma/
 * beta fold, int16 in / int8 out (kernel_cc frontend). The first kernel to
 * compute real GPT-2 math: bit-identical to tools/gpt2_model.py `_ln_apply`
 * (dyn=False) at the V3 parameters (n=768, in_bits=16 -> p=16, Q=28). See
 * layernorm_full_params.h for the full derivation.
 *
 * Layout: T token rows x D=768 channels, where T is a RUNTIME value packed into
 * the high half of arg4 (layernorm_full_params.h) — one ELF per width serves the
 * prefill (T=64), single-token decode (T=1) and batched-decode (T=B) row counts.
 * ONE token per warp per wave; warps
 * sweep the token space in a FIXED number of waves
 * (num_waves = ceil(T / num_warps), uniform across all warps and lanes) so
 * every resident warp executes the SAME number of __syncthreads() barriers —
 * BARRIER is all-resident-warp (spec sec 2.5/4.9); an unequal per-warp barrier
 * count would deadlock. The `token < T` guard derives solely from warp_id + a
 * uniform loop bound (never lane_id), so it is warp-uniform (the divergence
 * pass prunes it): the guard wraps only the per-lane WORK and the final store,
 * NEVER a barrier. Out-of-range tokens in the final wave still store 0 into
 * their per-warp reduction region and cross both barriers.
 *
 * Within a token each lane owns LN_CHUNKS=24 strided channels ch = lane+32*j
 * (32*24 = 768). Two cross-lane reductions per wave (S, then SSQ), each a
 * shared-memory + barrier tree over a per-warp 32-word region (reused between
 * the two reductions — safe: within a warp the 32 lanes run in lockstep, so the
 * SSQ store cannot race the S read; across warps the regions are disjoint):
 *   1. S   = sum over 768 of x                     (int32)
 *   2. SSQ = sum over 768 of c'^2                   (int32), c' = sra_round(D*x - S, p)
 * then RSQRT(SSQ+eps, clamped >=1) -> r (Q0.31), and a per-channel output pass:
 *   t = sra_round(c*r, Q); y = sat8( sra_round(t*Mln[ch], s) + bq[ch] ).
 * The row is 1.5 KB (768 int16); each lane re-reads x across the two accumulate
 * passes and the output pass, hitting L1 after the first sweep.
 *
 * c*r is signed(c) x unsigned(r): written (int64_t)c * (uint32_t)r so gcc emits
 * MUL/MULHSU (c sign-extended in rs1, r zero-extended in rs2). t*Mln is the
 * ordinary signed 64-bit product (MUL/MULH).
 *
 * Args (mirroring _ln_apply / the manifest):
 *   arg0 x_base    int16 row-major [T][768]  (input activations)
 *   arg1 y_base    int8  row-major [T][768]  (output activations)
 *   arg2 mln_base  int32[768]                (per-channel requant multiplier M)
 *   arg3 bq_base   int32[768]                (per-channel int32 bias)
 *   arg4 s_rows    uint32   s | (T << LN_ROWS_LSB)  (shift s >= 1; T token rows)
 *   arg5 eps_ssq   uint32                    (SSQ epsilon, added at the SSQ scale)
 *
 * LN_SPLIT=1 builds the SPLIT-ROW form for one- and two-row launches (a decode
 * step at B <= 2): instead of one warp per row, EVERY warp of EVERY SM works on
 * every row. Same args, same bytes out. Its rows run one after another, each a
 * latency chain of two SM-wide reductions, so past two rows the row-per-warp
 * form above (rows in parallel across the warp grid) is the faster one and
 * the host keeps it there.
 *   - STATISTICS, REDUNDANT PER SM. Each SM computes S and SSQ of the whole
 *     row with its warps splitting the 32-channel groups (warp w takes groups
 *     w, w+nw, ...), then a two-barrier SMEM reduction gives every warp the
 *     total. Both sums are exact int32 sums, so the split order cannot change
 *     them and no cross-SM exchange is needed.
 *   - OUTPUT, SPLIT OVER THE SMs. SM s writes only its contiguous share of the
 *     LN_CHUNKS groups (gpu.h CONTIGUOUS SM SHARE), one group per warp per
 *     wave, so the multiply-heavy per-channel fold is divided over the machine.
 * Rows are walked in order; every warp runs every row, so the barrier count
 * (four per row) is uniform within the SM. An SM with an empty output share
 * exits at entry, before any barrier.
 * ============================================================================ */
#include "gpu.h"
#include "layernorm_full_params.h"

#ifndef LN_SPLIT
#define LN_SPLIT 0
#endif

/* Round-to-nearest arithmetic right shift by a compile-time-or-runtime k >= 1:
 * (v + (1<<(k-1))) >> k. Mirrors gpt2_model.py sra_round for k>0 (LN only ever
 * uses positive shifts: p=16, Q=28, s~39). */
static inline int32_t ln_sra_round32(int32_t v, uint32_t k) {
    return (v + (int32_t)(1u << (k - 1u))) >> k;
}

static inline int32_t ln_sra_round64(int64_t v, uint32_t k) {
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* sat8: symmetric int8 saturation to [-127, 127] (matches _ln_apply's
 * np.clip(y, -127, 127)). */
static inline int8_t ln_sat8(int32_t v) {
    if (v > 127) {
        v = 127;
    } else if (v < -127) {
        v = -127;
    }
    return (int8_t)v;
}

/* r = RSQRT(max(SSQ + eps_ssq, 1)) — the RSQRT u32 input contract. */
static inline uint32_t ln_rsqrt_eps(int32_t ssq, uint32_t eps_ssq) {
    int32_t ssq_eps = ssq + (int32_t)eps_ssq;
    if (ssq_eps < 1) {
        ssq_eps = 1;
    }
    return gpu_rsqrt((uint32_t)ssq_eps);   /* Q0.31, unsigned */
}

/* This lane's share of S = sum(x) over chunks j0, j0+jstep, ... of a row. */
static inline int32_t ln_row_sum(uint32_t row_x, uint32_t lane, uint32_t j0,
                                 uint32_t jstep) {
    int32_t sum = 0;
    for (uint32_t j = j0; j < LN_CHUNKS; j += jstep) {
        sum += *(volatile int16_t*)(uintptr_t)(row_x + (lane + LN_LANES * j) * 2u);
    }
    return sum;
}

/* This lane's share of SSQ = sum(c'^2), c' = sra_round(D*x - S, p), over the
 * same chunks. */
static inline int32_t ln_row_ssq(uint32_t row_x, uint32_t lane, uint32_t j0,
                                 uint32_t jstep, int32_t s_sum) {
    int32_t ssq = 0;
    for (uint32_t j = j0; j < LN_CHUNKS; j += jstep) {
        const int32_t x =
            *(volatile int16_t*)(uintptr_t)(row_x + (lane + LN_LANES * j) * 2u);
        const int32_t cp = ln_sra_round32((int32_t)LN_DMODEL * x - s_sum, LN_P);
        ssq += cp * cp;
    }
    return ssq;
}

/* One channel of the output pass: t = sra_round(c*r, Q); per-channel fold. */
static inline void ln_out_channel(uint32_t row_x, uint32_t row_y, uint32_t ch,
                                  int32_t s_sum, uint32_t r, uint32_t mln_base,
                                  uint32_t bq_base, uint32_t shift_s) {
    const int32_t x = *(volatile int16_t*)(uintptr_t)(row_x + ch * 2u);
    const int32_t c = (int32_t)LN_DMODEL * x - s_sum;
    /* signed(c) x unsigned(r) -> MUL/MULHSU, product fits int64. */
    const int64_t cr = (int64_t)c * (uint32_t)r;
    const int32_t t = ln_sra_round64(cr, LN_Q);
    const int32_t mln = (int32_t)gpu_load_u32(mln_base + ch * 4u);
    const int32_t bq = (int32_t)gpu_load_u32(bq_base + ch * 4u);
    const int64_t tm = (int64_t)t * mln;        /* MUL/MULH */
    const int32_t y = ln_sra_round64(tm, shift_s) + bq;
    *(volatile int8_t*)(uintptr_t)(row_y + ch) = ln_sat8(y);
}

#if LN_SPLIT
/* SMEM map of the split form: the per-warp partials [warp][lane] at 0, then
 * warp 0's 32-word butterfly row, then the one-word total. LNS_MAX_WARPS is
 * the machine's resident-warp ceiling (the simulator's GPU_MAX_WARPS, which
 * kernel_cc does not see): a larger warp grid would alias the butterfly row. */
#define LNS_MAX_WARPS 8u
#define LNS_BFLY_BASE (LNS_MAX_WARPS * LN_LANES * 4u)
#define LNS_TOTAL (LNS_BFLY_BASE + LN_LANES * 4u)

/* Sum of `part` over every lane of every warp of this SM, returned to all of
 * them. The scratchpad serves one access at a time, so the reduction is
 * shaped to keep its access count low: every warp stores its 32 partials;
 * warp 0 alone sums each lane's column over the warps, folds its 32 column
 * sums with a five-step butterfly through its own scratch row, and stores the
 * total as one word; every warp then reads that word.
 *   The butterfly needs no barrier: a warp's own SHST is visible to its own
 *   later SHLD, because the shared FIFO is in-order with no bypass and a warp
 *   issues in program order (spec 5.7). The same order makes each step's
 *   store land after the previous step's partner reads.
 *   BARRIER 1: every partial is stored before warp 0 reads the columns.
 *   BARRIER 2: the total is stored before any warp reads it.
 * Reuse across calls needs nothing more: the next call's partial stores follow
 * this call's barrier 2, which warp 0 reaches only after reading the columns;
 * warp 0 rewrites the butterfly row and the total only after the next call's
 * barrier 1, which every warp reaches only after reading this total. */
static inline int32_t ln_sm_sum(int32_t part, uint32_t warp, uint32_t lane,
                                uint32_t nw) {
    gpu_shst((uint32_t)part, (warp * LN_LANES + lane) * 4u, 0);
    __syncthreads();
    if (warp == 0u) {
        int32_t v = 0;
        for (uint32_t w = 0u; w < nw; ++w) {
            v += (int32_t)gpu_shld((w * LN_LANES + lane) * 4u, 0);
        }
        for (uint32_t k = LN_LANES >> 1; k != 0u; k >>= 1) {
            gpu_shst((uint32_t)v, LNS_BFLY_BASE + lane * 4u, 0);
            v += (int32_t)gpu_shld(LNS_BFLY_BASE + (lane ^ k) * 4u, 0);
        }
        /* Every lane holds the total; all store the same word. */
        gpu_shst((uint32_t)v, LNS_TOTAL, 0);
    }
    __syncthreads();
    return (int32_t)gpu_shld(LNS_TOTAL, 0);
}

int kernel_main(uint32_t x_base, uint32_t y_base, uint32_t mln_base,
                uint32_t bq_base, uint32_t s_rows, uint32_t eps_ssq) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    const uint32_t nw = gpu_num_warps();
    const uint32_t shift_s = s_rows & LN_SHIFT_MASK;
    const uint32_t tokens = s_rows >> LN_ROWS_LSB;

    /* This SM's output share of the LN_CHUNKS 32-channel groups. One SM owns
     * them all without a divide. All three identity values are warp-uniform,
     * so both bounds are, and the exit below takes the whole SM at once. */
    const uint32_t nsm = gpu_num_sms();
    const uint32_t sm = gpu_sm_id();
    const uint32_t g_lo = (nsm == 1u) ? 0u : (sm * LN_CHUNKS) / nsm;
    const uint32_t g_hi = (nsm == 1u) ? LN_CHUNKS : ((sm + 1u) * LN_CHUNKS) / nsm;
    if (g_lo == g_hi) return 0;

    for (uint32_t token = 0u; token < tokens; ++token) {
        const uint32_t row_x = x_base + token * LN_DMODEL * 2u;   /* int16 row */

        /* S and SSQ over the whole row, this warp taking groups warp,
         * warp+nw, ... */
        const int32_t s_sum = ln_sm_sum(ln_row_sum(row_x, lane, warp, nw), warp, lane, nw);
        const int32_t ssq =
            ln_sm_sum(ln_row_ssq(row_x, lane, warp, nw, s_sum), warp, lane, nw);
        const uint32_t r = ln_rsqrt_eps(ssq, eps_ssq);

        /* Output pass over this SM's groups only. */
        const uint32_t row_y = y_base + token * LN_DMODEL;
        for (uint32_t g = g_lo + warp; g < g_hi; g += nw) {
            ln_out_channel(row_x, row_y, lane + LN_LANES * g, s_sum, r, mln_base,
                           bq_base, shift_s);
        }
    }
    return 0;
}
#else
int kernel_main(uint32_t x_base, uint32_t y_base, uint32_t mln_base,
                uint32_t bq_base, uint32_t s_rows, uint32_t eps_ssq) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    /* Rows are dealt over the SM-global warp grid (gpu.h). */
    const uint32_t gwarp = gpu_grid_warp_id();
    const uint32_t gnw = gpu_grid_num_warps();

    /* Unpack arg4: shift in the low half, token rows in the high half. Both
     * fields are warp-uniform (a0-a5 are seeded uniform). */
    const uint32_t shift_s = s_rows & LN_SHIFT_MASK;
    const uint32_t tokens = s_rows >> LN_ROWS_LSB;

    /* 128 B (32 words) of shared memory per warp for the cross-lane reductions. */
    const uint32_t smem_base = warp * (LN_LANES * 4u);

    /* Fixed wave count (uniform across all warps and lanes) — see header. The
     * one-wave fast path (tokens <= gnw) skips the iterative DIVIDE, which a
     * single-row launch would otherwise pay once per resident warp: at the
     * decode row counts it is always 1 wave. Both operands are warp-uniform, so
     * the divergence pass prunes the branch. */
    const uint32_t num_waves =
        (tokens <= gnw) ? 1u : ((tokens + gnw - 1u) / gnw);

    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t token = wave * gnw + gwarp;   /* uniform across lanes */
        const int active = token < tokens;
        const uint32_t row_x = x_base + token * LN_DMODEL * 2u;   /* int16 row */

        /* -------- Reduction 1: S = sum(x) over the 768-channel row -------- */
        int32_t s_part = 0;
        if (active) {
            s_part = ln_row_sum(row_x, lane, 0u, 1u);
        }
        gpu_shst((uint32_t)s_part, smem_base + lane * 4u, 0);
        __syncthreads();
        int32_t s_sum = 0;
        for (uint32_t c = 0u; c < LN_LANES; ++c) {
            s_sum += (int32_t)gpu_shld(smem_base + c * 4u, 0);
        }

        /* -------- Reduction 2: SSQ = sum(c'^2), c' = sra_round(D*x - S, p) -- */
        int32_t ssq_part = 0;
        if (active) {
            ssq_part = ln_row_ssq(row_x, lane, 0u, 1u, s_sum);
        }
        gpu_shst((uint32_t)ssq_part, smem_base + lane * 4u, 0);
        __syncthreads();
        int32_t ssq = 0;
        for (uint32_t c = 0u; c < LN_LANES; ++c) {
            ssq += (int32_t)gpu_shld(smem_base + c * 4u, 0);
        }

        const uint32_t r = ln_rsqrt_eps(ssq, eps_ssq);

        /* -------- Output pass: t = sra_round(c*r, Q); per-channel fold ----- */
        if (active) {
            for (uint32_t j = 0u; j < LN_CHUNKS; ++j) {
                ln_out_channel(row_x, y_base + token * LN_DMODEL, lane + LN_LANES * j,
                               s_sum, r, mln_base, bq_base, shift_s);
            }
        }
    }

    return 0;
}
#endif  /* LN_SPLIT */
