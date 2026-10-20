/* ============================================================================
 * attn_ctx_epilog_params.h — shared dims/constants for the attn_ctx_epilog_cc
 * bench (host, C++) and kernel (kernel_cc, C). Plain macros only (no
 * enums/templates) so this header compiles unmodified under both -std=gnu11
 * (kernel_cc/AddGpuKernel.cmake) and -std=c++17 (the bench) — one place so the
 * two sides cannot drift (mirrors attention_head_params.h /
 * requant_epilog_params.h).
 *
 * Kernel: `attn_ctx_epilog` — the attention context epilog as a STANDALONE
 * elementwise launch, i.e. attention_head_kernel.c's phase 7b reading its int32
 * P.V accumulator C from DRAM instead of SMEM. It is the one new kernel of the
 * DECOMPOSED prefill-attention path, where the [T][T] score matrix lives in
 * DRAM and the two matmuls are ordinary `matmul_shared` launches:
 *
 *     S  = Q.K^T        matmul_shared   M=T_padM N=T_padN K=HD   -> int32 DRAM
 *     P,den = softmax   softmax_causal  runtime T, row stride T_padN
 *     C2 = P.V          matmul_shared   M=T_padM N=HD    K=T_padN -> int32 DRAM
 *     ctx = epilog      THIS KERNEL                               -> int8 DRAM
 *
 * MATH, per row i (bit-identical to attention_head phase 7b and to
 * gpt2_golden::attn_ctx_epilog_row_reference):
 *   (eexp, mant) = RECIP_NORM(den[i])          (SFU fid 11; packed eexp<<16|mant)
 *   raw          = rshift_round(C[i][col] * mant, eexp)   (runtime shift, k==0
 *                                                          returns the product)
 *   ctx[i][col]  = sat8(sra_round(raw * cx_m[col], cx_s))
 *
 * ARGS (crt0 always marshals six; all six are used, no params block needed):
 *   arg0 c_base     int32 [rows][ACE_HD] row-major — the P.V accumulator
 *   arg1 den_base   int32 [rows]                   — softmax_causal's denominators
 *   arg2 ctx_out    int8  [rows][ACE_HD] row-major — this head's context (output)
 *   arg3 cx_m_base  int32 [ACE_HD]                 — per-column ctx multipliers
 *   arg4 cx_s       uint32                         — shared ctx requant shift >= 1
 *   arg5 rows       uint32                         — rows to emit (the REAL T,
 *                                                    never the padded T_padM);
 *                                                    the high half may carry a
 *                                                    slot round (gpu_slot.h: all
 *                                                    four bases advanced by
 *                                                    sm_id << sh)
 *
 * Elementwise, no cross-lane reduction -> NO __syncthreads() at all (trivially
 * uniform barrier count). ONE row per warp per wave over a FIXED
 * num_waves = ceil(rows / grid warps) over the SM-global warp grid (gpu.h;
 * the SM's own warps in a slot round), uniform across warps and lanes; each
 * active lane owns the strided columns col = lane + 32*j (ACE_CHUNKS of them).
 * The `row < rows` guard derives from warp_id + a uniform bound (never lane_id)
 * so the divergence pass prunes it, and every clamp is branchless — runtime
 * divergence is 0.
 *
 * WHY HD IS COMPILE-TIME. head_dim is architectural (64 everywhere in this tree:
 * ATTN_HD, AD_HD, GPT2_HEAD_DIM) and fixes the per-lane chunk count; the row
 * count — the only dimension arbitrary-length prefill varies — is the runtime
 * arg5. So one ELF covers every T.
 * ============================================================================ */
#ifndef ATTN_CTX_EPILOG_PARAMS_H
#define ATTN_CTX_EPILOG_PARAMS_H

/* ---- Dims ---------------------------------------------------------------- */
#define ACE_HD     64u   /* head_dim (== ATTN_HD == GPT2_HEAD_DIM)             */
#define ACE_LANES  32u   /* warp width                                         */
#define ACE_CHUNKS (ACE_HD / ACE_LANES)   /* strided columns per lane (2)      */

/* ---- Quant constants (mirror gpt2_model.py _attention_fixed) ------------- */
#define ACE_SAT8 127     /* ctx requant sat8 clip (chk_i8 np.clip(-127,127))   */

/* ---- SFU function ID (spec sec 2.3.2 locked table; mirrors gpu.h) --------- */
#define ACE_SFU_FID_RECIP_NORM 11u

/* ---- static assertions --------------------------------------------------- */
#if defined(__cplusplus)
#define ACE_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define ACE_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

ACE_STATIC_ASSERT(ACE_HD % ACE_LANES == 0u,
                  "head_dim must be a multiple of the warp width");
ACE_STATIC_ASSERT(ACE_SAT8 == 127, "sat8 clip is the symmetric int8 max");

#endif /* ATTN_CTX_EPILOG_PARAMS_H */
