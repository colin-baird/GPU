/* ============================================================================
 * mlp_forward_params.h — shared dims/shifts/FID/layout constants for the
 * mlp_forward_cc bench (host, C++) and kernel (kernel_cc, C). Plain macros
 * only (no enums/templates) so this header compiles unmodified under both
 * -std=gnu11 (kernel_cc/AddGpuKernel.cmake) and -std=c++17 (the bench) --
 * kept in one place so the two sides cannot drift (project-plans/
 * calmly-chaining-crane.md, design decision 5).
 *
 * Model (v1, fixed at compile time; see the plan for the full derivation):
 *   gather:  X[16x64]   = emb_table[token_ids[0..15]]             (INT8)
 *   L1:      H[16x256]  = requant8(SiLU(X . W1[64x256]))          (TMMA + SFU)
 *   L2:      Y[16x64]   = requant8(H . W2[256x64])                (TMMA)
 *   norm:    N[16x64]   = rmsnorm_row(Y)  per token, d=64         (RSQRT)
 *   logits:  L[16x64]   = N . W3[64x64]                            (TMMA, INT32)
 * ============================================================================ */
#ifndef MLP_FORWARD_PARAMS_H
#define MLP_FORWARD_PARAMS_H

/* ---- Dims (v1, fixed at compile time) ------------------------------------ */
#define MLP_TOKENS   16u   /* T: one full A-tile row block */
#define MLP_D_MODEL  64u   /* 4 K-tiles */
#define MLP_D_FF     256u  /* 8 output bands -> all 8 resident warps busy */
#define MLP_VOCAB    64u   /* 2 output bands; logits stay INT32 */

/* ---- SFU function IDs (spec sec 2.3.2 locked table; mirrors gpu.h) ------- */
#define MLP_SFU_FID_RSQRT 3u
#define MLP_SFU_FID_SILU  4u

/* ---- Per-layer requant shifts (LOCKED against the generated data; left
 * shifts widen INT32 -> Q4.11 ahead of an SFU call, right shifts requant an
 * SFU/accumulator result down to an INT8-grade activation). MUST match the
 * kernel body exactly (mlp_forward_kernel.c).
 *
 * Derivation (measured against mlp_forward_cc_bench.cpp's build_case(), the
 * deterministic [-4,4] generators, and the real SFU image -- see the
 * implementation history for the exact numbers):
 *
 *   MLP_L1_PRE_SFU_SHIFT = 3
 *     L1's INT32 accumulator (K=64, |x|,|w1|<=4) measures in [-216, 436]
 *     (|acc| <= 436) across the whole generated case -- far below the naive
 *     K*4*4=1024 worst case (the modular generators partially cancel).
 *     acc << 3 maps that to x_q411 in [-1728, 3488], i.e. |x| <= 1.7 in real
 *     Q4.11 units -- comfortably inside SiLU's +-8 clamp window (spec sec
 *     2.3) with 4x headroom to spare before the domain check could trip.
 *   MLP_L1_POST_SFU_SHIFT = 4
 *     SiLU(x_q411) is itself Q4.11 (same scale as the input, spec sec 2.3.2);
 *     >> 4 requants it to an int8-grade H. Measured H range: [-33, 127],
 *     100% nonzero, 11.1% railed at the positive rail (SiLU is one-sided --
 *     the railing is expected and stays under the 25% health bound).
 *   MLP_L2_SHIFT = 8
 *     L2's INT32 accumulator (K=256, H and W2 both INT8-grade) measures in
 *     [-15278, 15278]. >> 8 maps that to an int8-grade Y in [-60, 59], 97.1%
 *     nonzero, 0% railed -- healthy headroom below +-127.
 *   MLP_NORM_SHIFT = 23
 *     Per-token sum-of-squares of Y measures in [93128, 101511] (d=64,
 *     |Y|<=60); RSQRT(ssq) is Q0.31 (spec sec 2.3.2), so Y*RSQRT(ssq) is a
 *     32-bit product needing a large right shift to land back in INT8. >> 23
 *     (mirroring rmsnorm_kernel.c's OUTPUT_SHIFT derivation, adapted to
 *     d=64's clean sqrt(64)=8) gives N in [-49, 47], 95.7% nonzero, 0%
 *     railed.
 *
 * All four layers pass the bench's range-health assertions (>=25% nonzero,
 * <=25% railed at +-127) with real margin, and the L1 Q4.11 domain check
 * (|x_q411| <= 16383) with over 4x headroom -- no rail-pinning risk from
 * the shifts themselves at this data scale. ------------------------------ */
#define MLP_L1_PRE_SFU_SHIFT  3u  /* L1 accum -> Q4.11 (left) */
#define MLP_L1_POST_SFU_SHIFT 4u  /* SiLU Q4.11 -> int8-grade H (right) */
#define MLP_L2_SHIFT          8u  /* L2 accum -> int8-grade Y (right) */
#define MLP_NORM_SHIFT        23u /* Y*RSQRT(ssq) -> int8-grade N (right) */

/* ---- Weight blob layout (bytes from weights_base) ------------------------
 * Tile scheme per layer with K inputs / M outputs: (M/32) bands x (K/16)
 * k-tiles x 2 halves x 256 B, tile index (band*KT + kt)*2 + half -- see
 * tests/common/weight_tile_packer.h. Because the tiling is a bit-exact
 * transpose/retile of the same INT8 data (no padding), each layer's tile
 * blob is exactly out_features*in_features bytes:
 *   W1 (K=64,  M=256): 256*64  = 16384 B (16 KB)
 *   W2 (K=256, M=64):  64*256  = 16384 B (16 KB)
 *   W3 (K=64,  M=64):  64*64   = 4096 B  (4 KB)
 * total 36864 B (36 KB), matching the plan's "~36 KB INT8" budget line. */
#define MLP_W1_OFF        0x00000000u
#define MLP_W1_BYTES      16384u
#define MLP_W2_OFF        (MLP_W1_OFF + MLP_W1_BYTES)   /* 0x4000 */
#define MLP_W2_BYTES      16384u
#define MLP_W3_OFF        (MLP_W2_OFF + MLP_W2_BYTES)   /* 0x8000 */
#define MLP_W3_BYTES      4096u
#define MLP_WEIGHTS_BYTES (MLP_W3_OFF + MLP_W3_BYTES)   /* 0x9000 = 36864 B */

/* ---- SMEM map (byte addresses; consumed by mlp_forward_kernel.c, asserted
 * against shared_mem_size_words*4 by the bench) --------------------------- */
#define MLP_SMEM_X_OFF              0x0000u /* X tiles (16x64), 1 KB */
#define MLP_SMEM_X_BYTES            0x0400u
#define MLP_SMEM_H_OFF              0x0400u /* H tiles (16x256), 4 KB */
#define MLP_SMEM_H_BYTES            0x1000u
#define MLP_SMEM_YN_OFF             0x1400u /* Y/N tiles (16x64), 1 KB */
#define MLP_SMEM_YN_BYTES           0x0400u
#define MLP_SMEM_B_STAGE_OFF        0x1800u /* per-warp B staging, 512 B/warp */
#define MLP_SMEM_B_STAGE_PER_WARP   0x0200u
#define MLP_SMEM_REPACK_OFF         0x2800u /* per-warp repack scratch, 2 KB/warp */
#define MLP_SMEM_REPACK_PER_WARP    0x0800u
#define MLP_SMEM_TOTAL_BYTES        0x6800u /* 26 KB; must fit shared_mem_size_words*4 */

#endif /* MLP_FORWARD_PARAMS_H */
