/* ============================================================================
 * layernorm_full_params.h — shared dims/constants for the layernorm_full_cc
 * bench (host, C++) and kernel (kernel_cc, C). Plain macros only (no
 * enums/templates) so this header compiles unmodified under both -std=gnu11
 * (kernel_cc/AddGpuKernel.cmake) and -std=c++17 (the bench) — kept in one place
 * so the two sides cannot drift (mirrors mlp_forward_params.h /
 * calmly-chaining-crane.md design decision 5).
 *
 * Kernel: `layernorm_full` — mean-subtracted LayerNorm with per-channel gamma/
 * beta fold, int16 in / int8 out. Reproduces tools/gpt2_model.py `_ln_apply`
 * with dyn=False BIT-EXACTLY at the V3 parameters (n=768, in_bits=16).
 *
 * The math, per token row x[768] int16 (see _ln_manifest / _ln_apply):
 *   S    = sum(x)                         (int32)
 *   c    = D*x - S                        (int32, |c| <= 2*D*32767 ~ 2^25.6)
 *   c'   = sra_round(c, p)                (int32, p = LN_P = 16)
 *   SSQ  = sum(c'^2) + eps_ssq, max(.,1)  (int32, worst case 2^28.75)
 *   r    = RSQRT(SSQ)                     (Q0.31, UNSIGNED — max 2^31 - 2^15)
 *   t    = sra_round(c*r, Q)              (int32 by construction, Q = LN_Q = 28;
 *                                          c*r is signed x unsigned -> MULHSU)
 *   y    = sat8( sra_round(t*Mln[ch], s) + bq[ch] )   (int8, sat = clip[-127,127])
 * where sra_round(v,k) = (v + (1<<(k-1))) >> k (arithmetic; exact on negatives),
 * Mln/bq are per-channel int32 (kernel args), s is a shared shift (kernel arg).
 *
 * p and Q are derived offline from (n, in_bits) in _ln_manifest and are fixed
 * at compile time here; the static asserts below pin them against that
 * derivation, and the real-mode bench cross-checks them against the generated
 * GPT2_h0_ln1_p / _Q manifest macros.
 * ============================================================================ */
#ifndef LAYERNORM_FULL_PARAMS_H
#define LAYERNORM_FULL_PARAMS_H

/* ---- arg4 packing: token rows are a RUNTIME value -------------------------
 * The token/row COUNT is passed at launch, so ONE ELF per WIDTH serves every
 * row count (prefill T=64, single-token decode T=1, batched decode B in
 * [1,16]) — the packed-arg row-count idiom (see
 * resources/kernel_cc_programming_model.md). All six kernel args are already
 * spoken for, so the count rides the spare high half of the requant-shift word
 * (arg4): s is <= 63, rows <= LN_MAX_ROWS.
 *
 *   arg4 = (s & LN_SHIFT_MASK) | (rows << LN_ROWS_LSB)
 *
 * a0-a5 are seeded WARP-UNIFORM, so both unpacked fields are uniform: the
 * `token < rows` guard still derives solely from warp_id + a uniform bound (the
 * divergence pass prunes it) and the 64-bit variable-shift lowering's internal
 * branches still prune. The fixed-wave/barrier structure keeps the barrier
 * count uniform at any row count (num_waves = ceil(rows/num_warps)). */
#define LN_SHIFT_MASK  0xFFFFu
#define LN_ROWS_LSB    16u
#define LN_MAX_ROWS    0xFFFFu

/* ---- Dims (fixed at compile time) ---------------------------------------- */
/* LN_DMODEL / LN_CHUNKS default to GPT-2 d_model=768 but are #ifndef-overridable
 * via add_gpu_kernel DEFINES so a smaller CI config (e.g. the Phase-4 synthetic
 * prefill at d_model=128, LN_CHUNKS=4) can build a re-dimensioned variant ELF
 * from this same source. The default build is byte-for-byte unchanged; the
 * LN_LANES*LN_CHUNKS==LN_DMODEL assert below still pins the tiling. */
#ifndef LN_DMODEL
#define LN_DMODEL   768u  /* D: normalized dimension (GPT-2 d_model)        */
#endif
#define LN_LANES    32u   /* warp width; each lane owns LN_CHUNKS channels  */
#ifndef LN_CHUNKS
#define LN_CHUNKS   24u   /* channels per lane: ch = lane + LN_LANES*j      */
#endif

/* ---- Pre-shift p and c*r shift Q (derived offline from n=768, in_bits=16;
 * see _ln_manifest overflow design). LOCKED — static-asserted below and
 * cross-checked against GPT2_h0_ln1_p/_Q at run time in real mode. */
#define LN_P  16u   /* c' = sra_round(c, p)   */
#define LN_Q  28u   /* t  = sra_round(c*r, Q) */

/* ---- SFU function ID (spec sec 2.3.2 locked table; mirrors gpu.h) --------- */
#define LN_SFU_FID_RSQRT 3u

/* ---- static assertions --------------------------------------------------- */
#if defined(__cplusplus)
#define LN_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define LN_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

LN_STATIC_ASSERT(LN_LANES * LN_CHUNKS == LN_DMODEL,
                 "lanes * channels-per-lane must tile the normalized dimension");
LN_STATIC_ASSERT(LN_P == 16u, "pre-shift p is 16 for n=768, in_bits=16 (see _ln_manifest)");
LN_STATIC_ASSERT(LN_Q == 28u, "c*r shift Q is 28 for n=768, in_bits=16 (see _ln_manifest)");

#endif /* LAYERNORM_FULL_PARAMS_H */
