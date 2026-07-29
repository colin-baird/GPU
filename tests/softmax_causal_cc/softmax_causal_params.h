/* ============================================================================
 * softmax_causal_params.h — shared dims/constants for the softmax_causal_cc
 * bench (host, C++) and kernel (kernel_cc, C). Plain macros only (no
 * enums/templates) so this header compiles unmodified under both -std=gnu11
 * (kernel_cc/AddGpuKernel.cmake) and -std=c++17 (the bench) — kept in one place
 * so the two sides cannot drift (mirrors layernorm_full_params.h /
 * calmly-chaining-crane.md design decision 5).
 *
 * Kernel: `softmax_causal` — the in-kernel CAUSAL softmax epilog for GPT-2
 * attention (Phase 2b of project-plans/precious-tumbling-melody.md). Consumes
 * an int32 [T][T] score matrix and emits, per row i, max-scaled int8 P (masked
 * entries 0) and an int32 row denominator. Bit-identical to the softmax steps
 * of tools/gpt2_model.py `_attention_fixed` (masked / rowmax / delta / u / e /
 * p_q / den) at T=64. The P·V + RECIP_NORM epilog is NOT here — it belongs to
 * Phase 2c's attention kernel, which will consume this P/den pair.
 *
 * The math, per row i of scores[T][T] int32, valid columns j <= i (causal):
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
 * requant multiplier, int32) and s (shared shift) are kernel args.
 *
 * P_RSHIFT mirrors gpt2_model.py `_P_RSHIFT` (e Q0.16 -> int8 P: e>>9 lands in
 * [0,128] before the clip to 127). LOCKED here and static-asserted below.
 * ============================================================================ */
#ifndef SOFTMAX_CAUSAL_PARAMS_H
#define SOFTMAX_CAUSAL_PARAMS_H

/* ---- Dims ------------------------------------------------------------------
 * T (the sequence length; scores are [T][T]) is a RUNTIME kernel arg (arg5) —
 * the packed-arg row-count idiom, here in the spare sixth arg. One ELF covers
 * every T that is a multiple of SC_LANES. The per-lane column count is derived
 * at run time as T / SC_LANES; SC_T_DEFAULT is only the bench's default shape. */
#define SC_T_DEFAULT 64u  /* the GPT-2 prefill sequence length (bench default)   */
#define SC_LANES     32u  /* warp width; each lane owns T/SC_LANES columns       */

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
                 "the sequence length T must be a multiple of the warp width");
SC_STATIC_ASSERT(SC_P_RSHIFT == 9u, "P_RSHIFT is 9 (mirrors gpt2_model.py _P_RSHIFT)");

#endif /* SOFTMAX_CAUSAL_PARAMS_H */
