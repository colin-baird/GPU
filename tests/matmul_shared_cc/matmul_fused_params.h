/* ============================================================================
 * matmul_fused_params.h — shared param-block layout/constants for the FUSED-
 * EPILOG builds of the kernel_cc matmul kernels (matmul_legacy.c /
 * matmul_gemm.c) and their host
 * drivers (C++). Plain macros only so this header compiles unmodified under
 * both -std=gnu11 (kernel_cc/AddGpuKernel.cmake) and -std=c++17 (the benches)
 * — one place so the two sides cannot drift (mirrors requant_epilog_params.h).
 *
 * The fused builds replace matmul_shared's raw-int32-C writeback with the
 * requant/GELU/residual epilog math applied directly to the TMEMRD readback,
 * eliminating the standalone requant_epilog / resid_add16 launches AND the
 * int32-C DRAM round trip for the GPT-2 block projections. Selected by the
 * MM_FUSE compile-time define (add_gpu_kernel DEFINES; source unchanged):
 *
 *   MM_FUSE=0 (default)  raw int32 C store — the classic matmul_shared.
 *   MM_FUSE=1 (PLAIN)    y8 = sat8( sra_round( (acc + bias[c]) * M[c], sA ) )
 *                        stored int8 to Y — bit-identical to matmul_shared +
 *                        requant_epilog PLAIN (qkv path).
 *   MM_FUSE=2 (GELU)     the fc1 pre-GELU-Q4.11 requant, |x|>=16 linear
 *                        passthrough vs gpu_gelu (SFU fid 5 == gelu_tanh),
 *                        post-GELU per-column requant, stored int8 to Y —
 *                        bit-identical to matmul_shared + requant_epilog GELU.
 *   MM_FUSE=3 (RESID)    PLAIN y8 as the residual delta, then the resid_add16
 *                        static16 carry add:
 *                          out16 = sat16( sra_round(h*M16H, sB)
 *                                       + sra_round(y8*M16A, sB) )
 *                        stored int16 to Y (the int8 delta is NOT stored) —
 *                        bit-identical to matmul_shared + requant_epilog PLAIN
 *                        + resid_add16 (attn-proj / fc2 paths).
 *
 * ARGS (crt0 always marshals six; a0-a5 are seeded warp-uniform, so shift
 * amounts derived from them keep the 64-bit variable-shift lowering's internal
 * branches prunable — the kernel_cc runtime-shift note):
 *   arg0 a_base   int8 A [M][K] row-major
 *   arg1 b_base   int8 B [K][N] row-major
 *   arg2 params   DRAM base of the param block below (replaces c_base)
 *   arg3 m_pack   M | (sA << MMF_SHIFT_A_LSB) | (sB << MMF_SHIFT_B_LSB)
 *                   M  = token rows (low 16 bits; GPT-2 prefill M = 64)
 *                   sA = requant shift  (PLAIN/RESID: s; GELU: fc1_s)
 *                   sB = second shift   (GELU: gelu_s; RESID: s16; else 0)
 *   arg4 n        uint32 columns (runtime)
 *   arg5 k        uint32 reduction depth (runtime)
 *
 * PARAM BLOCK (arg2 -> DRAM u32 words, uniform, read once per output tile in
 * the NOINLINE fused epilog — nothing here is live across the K-round loop):
 *   [MMF_PARAM_Y]    y_base     u32  output base: int8 [M][N] (PLAIN/GELU) or
 *                                    int16 [M][N] (RESID)
 *   [MMF_PARAM_BIAS] bias_base  u32  DRAM base of int32[N] per-column bias
 *   [MMF_PARAM_M]    m_base     u32  DRAM base of int32[N] per-column M
 *   [MMF_PARAM_GM]   gm_base    u32  (GELU) int32[N] per-column post-GELU M
 *   [MMF_PARAM_H]    h_base     u32  (RESID) int16 [M][N] residual carry in
 *   [MMF_PARAM_M16H] m16h       i32  (RESID) carry rescale multiplier
 *   [MMF_PARAM_M16A] m16a       i32  (RESID) delta rescale multiplier
 * ============================================================================ */
#ifndef MATMUL_FUSED_PARAMS_H
#define MATMUL_FUSED_PARAMS_H

/* ---- arg3 packing --------------------------------------------------------- */
#define MMF_M_MASK        0xFFFFu
#define MMF_SHIFT_A_LSB   16u
#define MMF_SHIFT_B_LSB   24u
#define MMF_SHIFT_MASK    0xFFu

/* ---- per-mode shift-range CONTRACT (host-asserted in run_block) -----------
 * The kernel's round-to-nearest 64-bit shift is specialized by the shift's
 * side of 32 (high-word-only for k>=33, two-word funnel for k<=31) so the
 * epilog stays branch-free AND short. The GPT-2 recipe satisfies these
 * statically (manifest ranges in parens); the synth configs use compliant
 * constants:
 *   MM_FUSE=1  sA in [33,63]            (qkv_s 38..39)
 *   MM_FUSE=2  sA in [1,31], sB in [33,63]  (fc1_s 28..31, gelu_s 35..37)
 *   MM_FUSE=3  sA in [33,63], sB in [1,31]  (proj_s/fc2_s 38..42, s16 20..31)
 * ------------------------------------------------------------------------- */
#define MMF_SHIFT_HI_MIN  33u
#define MMF_SHIFT_LO_MAX  31u

/* ---- param-block word offsets (bytes into arg2) --------------------------- */
#define MMF_PARAM_Y      0u
#define MMF_PARAM_BIAS   4u
#define MMF_PARAM_M      8u
#define MMF_PARAM_GM     12u
#define MMF_PARAM_H      16u
#define MMF_PARAM_M16H   20u
#define MMF_PARAM_M16A   24u

/* ---- epilog math constants (mirror requant_epilog / resid_add16 params) --- */
#define MMF_SAT8         127      /* sat8 clip (chk_i8 np.clip(-127,127))      */
#define MMF_SAT16        32767    /* sat16 clip (np.clip(-32767,32767))        */
#define MMF_GELU_BOUND   32768    /* 16.0 in Q4.11: |x| >= 16 linear passthrough */
#define MMF_GELU_CLIP_LO (-32768) /* GELU SFU input clip low                   */
#define MMF_GELU_CLIP_HI 32767    /* GELU SFU input clip high                  */

#endif /* MATMUL_FUSED_PARAMS_H */
