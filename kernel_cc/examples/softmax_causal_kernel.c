/* ============================================================================
 * softmax_causal_kernel.c — in-kernel CAUSAL softmax epilog for GPT-2 attention
 * (kernel_cc frontend).
 *
 * Consumes an int32 score matrix of `t_len` rows at row stride `t_pad_n` (both
 * RUNTIME) and emits, per row i, max-scaled int8 P (masked entries zero) plus an
 * int32 row denominator. Bit-identical to the softmax steps of
 * tools/gpt2_model.py `_attention_fixed` (masked / rowmax / delta / u / e / p_q /
 * den) at any t_len. The P·V + RECIP_NORM normalization is
 * deliberately NOT here — it is a separate attention-kernel epilog that
 * consumes this P/den pair. See softmax_causal_params.h for the full math and
 * the constant derivations.
 *
 * Layout: t_len score rows x t_pad_n columns, BOTH runtime kernel args (arg5 and
 * the high bits of arg4 — see softmax_causal_params.h), so one ELF covers every
 * shape whose row count and row stride are multiples of the warp width. The row
 * stride is separate from the row count because the decomposed prefill-attention
 * path pads the score matrix's COLUMN dimension to 128 for the wspec S matmul
 * while the causal length stays the real T. Padded columns j >= t_len satisfy
 * j > i for every processed row i, so the existing causal predicate masks them
 * with no extra code: they seed
 * INT32_MIN into the max tree and store p = 0 — which is exactly what makes the
 * K-padded P.V matmul that consumes P exact. ONE row per warp
 * per wave; warps
 * sweep the row space in a FIXED number of waves
 * (num_waves = ceil(t_len / num_warps), uniform across all warps and lanes) so
 * every resident warp executes the SAME number of __syncthreads() barriers —
 * BARRIER is all-resident-warp (spec sec 2.5/4.9); an unequal per-warp barrier
 * count would deadlock. The `row < t_len` guard derives solely from warp_id + a
 * uniform loop bound (never lane_id), so it is warp-uniform (the divergence
 * pass prunes it): the guard wraps only the per-lane WORK and the final stores,
 * NEVER a barrier. Out-of-range rows in the final wave still store their seed
 * (INT32_MIN for the max tree, 0 for the sum tree) into their per-warp
 * reduction region and cross both barriers.
 *
 * Within a row each lane owns t_pad_n/32 strided columns col = lane + 32*j
 * (2 chunks at t_pad_n=64). Causal validity (col <= row) is per-lane DATA, kept branchless
 * with gpu_select — it never becomes real control-flow divergence. Two
 * cross-lane reductions per wave over a per-warp 32-word SMEM region (reused
 * between the two — safe: within a warp the 32 lanes run in lockstep, so the
 * sum store cannot race the max read; across warps the regions are disjoint):
 *   1. rowmax = MAX over valid columns of score   (int32; invalid seeded
 *               INT32_MIN so they never win the max)
 *   2. den    = SUM over columns of the stored p  (int32; masked p already 0)
 *
 * Per-column chain (see softmax_causal_params.h):
 *   delta = rowmax - score                    (int32; wraps defined via u32 sub)
 *   u     = clip(sra_round((int64)delta*M, s), 0, 65535)
 *   e     = EXP2NEG(u)                         (Q0.16, SFU fid 1)
 *   p     = valid ? clip(sra_round(e, P_RSHIFT), 0, 127) : 0   (int8)
 * delta is int32 and M is int32; their product is taken as (int64_t)delta * M
 * so gcc emits the MUL/MULH pair (int32 x int32 -> int64) — the full 64-bit
 * product before the rounding shift, never the truncated low word.
 *
 * NOTE on the INT32_MIN max seed vs the reference's -(1<<30): identical for any
 * real score row (scores fit ~+-2^20, and column i is always valid so rowmax is
 * a real score). INT32_MIN is the strictly-correct "never wins" seed and only
 * differs from -(1<<30) for synthetic scores below -2^30 (which real attention
 * never produces); the bench golden uses the same INT32_MIN seed, so kernel and
 * golden stay bit-exact by construction.
 *
 * Args (mirroring _attention_fixed's softmax portion):
 *   arg0 scores_base  int32 row-major [t_len][t_pad_n]  (Q.K^T scores)
 *   arg1 p_out_base   int8  row-major [t_len][t_pad_n]  (max-scaled P; masked
 *                                                        and padded entries 0)
 *   arg2 den_out_base int32[t_len]            (per-row denominator, >= 1)
 *   arg3 score_m      int32                   (score requant multiplier M)
 *   arg4 packed       uint32                  SC_ARG4(shift_s, t_pad_n):
 *                                             low 8 bits = score requant shift
 *                                             s >= 1; high bits = the score / P
 *                                             row stride t_pad_n (% 32 == 0,
 *                                             >= t_len)
 *   arg5 t_len        uint32                  (sequence length T; any T >= 1 --
 *                                             the row guard is warp-uniform)
 * ============================================================================ */
#include "gpu.h"
#include "softmax_causal_params.h"

/* Round-to-nearest arithmetic right shift by k >= 1: (v + (1<<(k-1))) >> k.
 * Mirrors gpt2_model.py sra_round for k > 0 (the score requant s and P_RSHIFT
 * are both positive). */
static inline int32_t sc_sra_round32(int32_t v, uint32_t k) {
    return (v + (int32_t)(1u << (k - 1u))) >> k;
}

static inline int32_t sc_sra_round64(int64_t v, uint32_t k) {
    return (int32_t)((v + ((int64_t)1 << (k - 1u))) >> k);
}

/* Branchless signed min/max via gpu_select (a<b / a>b are values, not control
 * flow) — used for both the cross-lane reduction and the per-lane saturating
 * clamps. Plain `if`-clamps on per-lane data (u, p) would lower to real branches
 * that split the active mask at runtime (measured divergence); gpu_select keeps
 * the whole per-column chain warp-uniform. */
static inline int32_t sc_smax(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a > b), (uint32_t)a, (uint32_t)b);
}
static inline int32_t sc_smin(int32_t a, int32_t b) {
    return (int32_t)gpu_select((uint32_t)(a < b), (uint32_t)a, (uint32_t)b);
}

/* Per-column P: max-scaled int8, zero when masked.
 *
 * `valid_mask` is the causal predicate materialized as an ARITHMETIC all-ones/
 * all-zeros word (0xFFFFFFFF valid, 0 masked) — NOT a 0/1 bool. gpu_select with
 * a constant-0 arm collapses to `p & (0-cond)`, which gcc's cost model then
 * "optimizes" back into a real branch on lane-varying `col <= row` (measured
 * runtime divergence). Building the mask from a sign shift and ANDing it keeps
 * the whole per-column chain branchless / warp-uniform (see the call site). */
static inline int32_t sc_column_p(int32_t rowmax, int32_t score, int32_t valid_mask,
                                  int32_t score_m, uint32_t shift_s) {
    /* delta = rowmax - score, defined two's-complement wrap (avoids signed
     * overflow UB so kernel and golden wrap identically on adversarial rows). */
    const int32_t delta = (int32_t)((uint32_t)rowmax - (uint32_t)score);
    /* int32 x int32 -> int64: gcc emits MUL (low) + MULH (high). */
    const int64_t prod = (int64_t)delta * (int64_t)score_m;
    /* clip(u, 0, 65535) — branchless (u is per-lane data). */
    int32_t u = sc_sra_round64(prod, shift_s);
    u = sc_smin(sc_smax(u, 0), SC_U16_MAX);
    const uint32_t e = gpu_exp2neg((uint32_t)u);        /* Q0.16 */
    /* clip(sra_round(e, 9), 0, 127) — e >= 0 so p >= 0; cap at 127 branchless. */
    const int32_t p = sc_smin(sc_sra_round32((int32_t)e, SC_P_RSHIFT), SC_P_MAX);
    /* causal mask zeroes invalid columns (branchless AND, see the note above). */
    return p & valid_mask;
}

int kernel_main(uint32_t scores_base_a, uint32_t p_out_base_a, uint32_t den_out_base_a,
                uint32_t score_m, uint32_t packed, uint32_t t_len_a) {
    const uint32_t warp = gpu_warp_id();
    const uint32_t lane = gpu_lane_id();
    /* Rows are dealt over the SM-global warp grid, or over the SM's own warps
     * in a slot round (arg5's high half; gpu.h SLOT ROUNDS). */
    const uint32_t slot_word = t_len_a;
    if (gpu_slot_idle(slot_word)) {
        return 0;
    }
    const uint32_t slot_off = gpu_slot_offset(slot_word);
    const uint32_t t_len = gpu_slot_count(slot_word);
    const uint32_t gwarp = gpu_slot_grid_warp_id(slot_word);
    const uint32_t gnw = gpu_slot_grid_num_warps(slot_word);
    const uint32_t scores_base = scores_base_a + slot_off;
    const uint32_t p_out_base = p_out_base_a + slot_off;
    const uint32_t den_out_base = den_out_base_a + slot_off;
    const int32_t m = (int32_t)score_m;

    /* Runtime shift + row stride (warp-uniform: a0-a5 are seeded uniform); the
     * per-lane column count is derived from the STRIDE, not the row count, so
     * the padded columns are swept and zeroed (see the header). */
    const uint32_t shift_s = packed & SC_SHIFT_MASK;
    const uint32_t t_pad_n = packed >> SC_STRIDE_LSB;
    const uint32_t chunks = t_pad_n / SC_LANES;

    /* 128 B (32 words) of shared memory per warp for the cross-lane reductions. */
    const uint32_t smem_base = warp * (SC_LANES * 4u);

    /* Fixed wave count (uniform across all warps and lanes) — see header. */
    const uint32_t num_waves = (t_len + gnw - 1u) / gnw;

    for (uint32_t wave = 0u; wave < num_waves; ++wave) {
        const uint32_t row = wave * gnw + gwarp;   /* uniform across lanes */
        const int active = row < t_len;
        const uint32_t row_scores = scores_base + row * t_pad_n * 4u;  /* int32 row */

        /* -------- Reduction 1: rowmax = max over VALID columns of score ----- */
        int32_t lane_max = (int32_t)0x80000000;   /* INT32_MIN seed */
        if (active) {
            for (uint32_t j = 0u; j < chunks; ++j) {
                const uint32_t col = lane + SC_LANES * j;
                const int32_t score =
                    (int32_t)gpu_load_u32(row_scores + col * 4u);
                /* valid_mask = 0xFFFFFFFF if col <= row else 0, via a sign shift
                 * (col,row are sequence indices well under 2^30, so row-col
                 * never overflows int32). Columns col >= t_len are padding and
                 * always land on the masked side. */
                const int32_t valid_mask =
                    ~(((int32_t)row - (int32_t)col) >> 31);
                /* invalid columns seeded INT32_MIN so they never win the max. */
                const int32_t masked =
                    (score & valid_mask) | ((int32_t)0x80000000 & ~valid_mask);
                lane_max = sc_smax(lane_max, masked);
            }
        }
        gpu_shst((uint32_t)lane_max, smem_base + lane * 4u, 0);
        __syncthreads();
        int32_t rowmax = (int32_t)0x80000000;
        for (uint32_t c = 0u; c < SC_LANES; ++c) {
            rowmax = sc_smax(rowmax, (int32_t)gpu_shld(smem_base + c * 4u, 0));
        }

        /* -------- P pass + Reduction 2: den = sum over columns of stored p -- */
        int32_t lane_psum = 0;
        if (active) {
            for (uint32_t j = 0u; j < chunks; ++j) {
                const uint32_t col = lane + SC_LANES * j;
                const int32_t score =
                    (int32_t)gpu_load_u32(row_scores + col * 4u);
                const int32_t valid_mask =
                    ~(((int32_t)row - (int32_t)col) >> 31);
                const int32_t p = sc_column_p(rowmax, score, valid_mask, m, shift_s);
                *(volatile int8_t*)(uintptr_t)(p_out_base + row * t_pad_n + col) =
                    (int8_t)p;
                lane_psum += p;
            }
        }
        gpu_shst((uint32_t)lane_psum, smem_base + lane * 4u, 0);
        __syncthreads();
        int32_t den = 0;
        for (uint32_t c = 0u; c < SC_LANES; ++c) {
            den += (int32_t)gpu_shld(smem_base + c * 4u, 0);
        }
        if (den < 1) {
            den = 1;                                  /* den = max(sum, 1) */
        }

        /* One int32 den per row: every lane redundantly stores the same
         * uniform value to the same address (branchless; avoids a lane guard). */
        if (active) {
            gpu_store_u32(den_out_base + row * 4u, (uint32_t)den);
        }
    }

    return 0;
}
