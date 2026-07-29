/* ============================================================================
 * requant_epilog_params.h — shared dims/param-block layout/constants for the
 * requant_epilog kernel (kernel_cc, C) and its benches (host, C++). Plain
 * macros only so this header compiles unmodified under both -std=gnu11
 * (kernel_cc/AddGpuKernel.cmake) and -std=c++17 (the benches) — one place so the
 * two sides cannot drift (mirrors layernorm_full_params.h /
 * attention_head_params.h). Phase 3 of
 * project-plans/precious-tumbling-melody.md.
 *
 * Kernel: `requant_epilog` — the int32-accumulator -> int8 requant epilog for a
 * projection matmul (matmul_shared writes raw int32 C; this stage adds the
 * per-column int32 bias in the accumulator domain, applies a per-column int32
 * multiplier M with a shared rounding right shift s, and saturates to int8).
 * Two COMPILE-TIME modes, built as two ELFs:
 *
 *   PLAIN (default): bit-identical to tools/gpt2_model.py `matmul_static` +
 *     `chk_i8(np.clip(...,-127,127))`:
 *       acc  = C[r][c] + bias[c]                         (int32 accumulator)
 *       y8   = sat8( sra_round( (int64)acc * M[c], s ) )
 *     Used for qkv / attn-proj / fc2.
 *
 *   GELU (REQUANT_EPILOG_GELU): bit-identical to the fc1 GELU chain in
 *     `fixed_forward`:
 *       acc   = C[r][c] + fc1_bias[c]                    (int32 accumulator)
 *       x411  = sra_round( (int64)acc * fc1_M[c], fc1_s )   (Q4.11)
 *       over_hi = x411 >= RQ_GELU_BOUND  (== 16.0 in Q4.11) -> pass x411
 *       over_lo = x411 <= -RQ_GELU_BOUND                    -> pass 0
 *       else   gel = gpu_gelu( clip(x411, -32768, 32767) )  (Q4.11, SFU fid 5)
 *       gout  = branchless select (sign-shift AND masks; no zero-arm gpu_select)
 *       y8    = sat8( sra_round( (int64)gout * gelu_M[c], gelu_s ) )
 *     Requires the gpt2 SFU image (fid 5 == gelu_tanh, NOT the bringup image's
 *     exact gelu). Used for fc1.
 *
 * ARGS (crt0 always marshals six):
 *   arg0 c_base       int32 [rows][N] row-major   (raw matmul accumulator)
 *   arg1 y_base       int8  [rows][N] row-major   (requantized output)
 *   arg2 params_base  DRAM base of the param block below
 *   arg3 n            uint32  columns per row (RUNTIME: 768 / 2304 / 3072;
 *                             must be a multiple of RQ_LANES == 32)
 *   arg4 shifts       uint32  PLAIN: s;  GELU: fc1_s | (gelu_s << 16)
 *                             (passed as a kernel ARG — a0-a5 are seeded
 *                             warp-uniform, so the 64-bit variable-shift
 *                             lowering's internal branches prune; see the
 *                             kernel_cc runtime-shift note)
 *   arg5 rows         uint32  token rows M (RUNTIME: 64 prefill / 1 decode /
 *                             B batched) — the packed-arg row-count idiom, here
 *                             in the spare sixth arg rather than packed bits
 *
 * PARAM BLOCK (arg2 -> DRAM u32 words, uniform, read once):
 *   [RQ_PARAM_BIAS] bias_base   u32  DRAM base of int32[N] per-column bias
 *   [RQ_PARAM_M]    m_base      u32  DRAM base of int32[N] per-column M
 *   [RQ_PARAM_GELU_M] gm_base   u32  (GELU only) int32[N] per-column post-GELU M
 * ============================================================================ */
#ifndef REQUANT_EPILOG_PARAMS_H
#define REQUANT_EPILOG_PARAMS_H

/* ---- Dims (both M and N are runtime args) --------------------------------- */
/* Neither dimension is compile-time: N (768/2304/3072) arrives in arg3 and the
 * row count M in arg5, so ONE PLAIN ELF (and one GELU ELF) covers every shape
 * AND every row count — prefill T=64, single-token decode M=1, batched decode
 * M=B. Both args are seeded warp-uniform, so the `row < rows` guard still
 * derives from warp_id + a uniform bound and the divergence pass prunes it. */
#define RQ_LANES  32u   /* warp width; each lane owns N/32 strided columns      */

/* ---- Requant constants (mirror gpt2_model.py) ---------------------------- */
#define RQ_SAT8         127     /* sat8 clip (chk_i8 np.clip(-127,127))         */
#define RQ_GELU_BOUND   32768   /* _GELU_BOUND = 1<<15: |Q4.11| >= 16.0 linear  */
#define RQ_GELU_CLIP_LO (-32768)/* GELU SFU input clip low  (np.clip(...,-32768)*/
#define RQ_GELU_CLIP_HI 32767   /* GELU SFU input clip high (...,32767)         */

/* ---- SFU function ID (spec sec 2.3.2 locked table; mirrors gpu.h) --------- */
#define RQ_SFU_FID_GELU 5u

/* ---- Param-block word offsets (bytes into arg2) -------------------------- */
#define RQ_PARAM_BIAS    0u   /* bias_base (fc1_bias in GELU mode)             */
#define RQ_PARAM_M       4u   /* m_base    (fc1_M    in GELU mode)             */
#define RQ_PARAM_GELU_M  8u   /* gelu_M    (GELU mode only)                    */

/* ---- static assertions --------------------------------------------------- */
#if defined(__cplusplus)
#define RQ_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define RQ_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

RQ_STATIC_ASSERT(RQ_GELU_BOUND == (1 << 15), "GELU bound is 16.0 in Q4.11");

#endif /* REQUANT_EPILOG_PARAMS_H */
