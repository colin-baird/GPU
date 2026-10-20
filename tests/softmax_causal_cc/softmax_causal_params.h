/* ============================================================================
 * softmax_causal_params.h — shared dims/constants for the softmax_causal_cc
 * bench (host, C++) and kernel (kernel_cc, C). Plain macros only (no
 * enums/templates) so this header compiles unmodified under both -std=gnu11
 * (kernel_cc/AddGpuKernel.cmake) and -std=c++17 (the bench) — kept in one place
 * so the two sides cannot drift (mirrors layernorm_full_params.h).
 *
 * Kernel: `softmax_causal` — the in-kernel CAUSAL softmax epilog for GPT-2
 * attention. Consumes an int32 score matrix of `t_len` rows at row stride
 * `t_pad_n` (BOTH runtime — see the Dims section below) and emits, per row i,
 * max-scaled int8 P (masked entries 0) and an int32 row denominator.
 * Bit-identical to the softmax steps of tools/gpt2_model.py `_attention_fixed`
 * (masked / rowmax / delta / u / e / p_q / den) at any t_len. The P·V +
 * RECIP_NORM epilog is NOT here: in the decomposed prefill-attention path
 * (gpt2_attn_decomposed.h) P feeds the following P·V `matmul_shared` launch
 * and den feeds `attn_ctx_epilog_kernel.c`.
 *
 * The math, per row i of scores[t_len][t_pad_n] int32, valid columns j <= i
 * (causal; columns j >= t_len are padding and are masked by the same predicate):
 *   rowmax = max over VALID j of score[i][j]     (seed invalid with INT32_MIN)
 *   delta  = rowmax - score[i][j]                 (int32; may wrap for masked j
 *                                                  or adversarial full-range
 *                                                  scores — final zeroing / the
 *                                                  self-golden bench cover it)
 *   u      = clip(sra_round((int64)delta * M, s), 0, 65535)   (U5.11, x log2e)
 *   e      = EXP2NEG(u)                            (Q0.16, SFU fid 1)
 *   p      = valid ? clip(sra_round(e, P_RSHIFT), 0, 127) : 0 (int8, max-scaled)
 *   den    = max(sum_j p[i][j], 1)                 (int32; sums the STORED p)
 * where sra_round(v,k) = (v + (1<<(k-1))) >> k (arithmetic; k >= 1). M (score
 * requant multiplier, int32) is its own kernel arg; s is PACKED WITH t_pad_n
 * into arg4 by SC_ARG4(s, t_pad_n) (see the Dims section), because the six crt0
 * arg slots were already full when the runtime row stride landed.
 *
 * P_RSHIFT mirrors gpt2_model.py `_P_RSHIFT` (e Q0.16 -> int8 P: e>>9 lands in
 * [0,128] before the clip to 127). LOCKED here and static-asserted below.
 * ============================================================================ */
#ifndef SOFTMAX_CAUSAL_PARAMS_H
#define SOFTMAX_CAUSAL_PARAMS_H

/* ---- Dims ------------------------------------------------------------------
 * TWO runtime dimensions, because the decomposed prefill-attention path
 * stores the score matrix with a PADDED column stride:
 *
 *   t_len   (arg5)          the real sequence length: the number of score ROWS
 *                           processed AND the causal length. ANY value >= 1 --
 *                           the row space is walked in waves over the SM-global
 *                           warp grid (gpu.h) behind a warp-uniform
 *                           `row < t_len` guard, so an arbitrary prompt length
 *                           needs no row padding. The high half may carry a
 *                           slot round (gpu_slot.h: one head per SM, the three
 *                           buffer bases advanced by sm_id << sh, rows dealt
 *                           over the SM's own warps).
 *   t_pad_n (arg4 high bits) the score / P ROW STRIDE in elements (T_padN, the
 *                           128-granular padded column count the S matmul
 *                           produces). % SC_LANES == 0, >= t_len.
 *
 * The kernel sweeps all t_pad_n columns of each row, not just t_len: columns
 * j >= t_len are >= t_len > i for every processed row i, so the EXISTING causal
 * predicate (j <= i) masks them exactly like any other future column — seeded
 * INT32_MIN in the max tree and stored as p = 0. That is the causality-by-
 * padding argument, and it means the padded P columns are zero by construction,
 * which is what makes the K-padded P.V matmul exact.
 *
 * arg4 packs the shift with the stride (the MM_FUSE arg3 precedent — the six
 * crt0 arg slots are full): arg4 = (s & 0xFF) | (t_pad_n << 8). Use SC_ARG4().
 * s <= 63 and t_pad_n <= 2^24-1 by contract; both stay warp-uniform (a0-a5 are
 * seeded uniform), so no new divergence spans. */
#define SC_T_DEFAULT 64u  /* the GPT-2 prefill sequence length (bench default)   */
#define SC_LANES     32u  /* warp width; each lane owns t_pad_n/SC_LANES columns */

#define SC_SHIFT_MASK  0xFFu   /* arg4 low bits: the score requant shift s       */
#define SC_STRIDE_LSB  8u      /* arg4 high bits: the score/P row stride T_padN  */
#define SC_ARG4(s, stride) \
    (((uint32_t)(s) & SC_SHIFT_MASK) | ((uint32_t)(stride) << SC_STRIDE_LSB))

/* ---- Quant constants (mirror gpt2_model.py) ------------------------------ */
#define SC_P_RSHIFT 9u      /* e (Q0.16) -> max-scaled int8 P: sra_round(e, 9)   */
#define SC_U16_MAX  65535   /* EXP2NEG U5.11 input clip (u16 domain)             */
#define SC_P_MAX    127     /* symmetric int8 max (max-scaled P clip)            */

/* ---- SFU function ID (spec sec 2.3.2 locked table; mirrors gpu.h) --------- */
#define SC_SFU_FID_EXP2NEG 1u

/* ---- static assertions --------------------------------------------------- */
#if defined(__cplusplus)
#define SC_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define SC_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

SC_STATIC_ASSERT(SC_T_DEFAULT % SC_LANES == 0u,
                 "the default shape's row STRIDE (== SC_T_DEFAULT when the bench "
                 "runs square) must be a multiple of the warp width");
SC_STATIC_ASSERT(SC_ARG4(31u, 1024u) == (31u | (1024u << 8)),
                 "arg4 packing must be shift-in-low-8 | stride-in-high-bits");
SC_STATIC_ASSERT(SC_P_RSHIFT == 9u, "P_RSHIFT is 9 (mirrors gpt2_model.py _P_RSHIFT)");

#endif /* SOFTMAX_CAUSAL_PARAMS_H */
