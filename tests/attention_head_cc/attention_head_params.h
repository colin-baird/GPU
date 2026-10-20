/* ============================================================================
 * attention_head_params.h — shared dims/constants + SMEM/TMEM budget for the
 * attention_head_cc bench (host, C++) and kernel (kernel_cc, C). Plain macros
 * only (no enums/templates) so this header compiles unmodified under both
 * -std=gnu11 (kernel_cc/AddGpuKernel.cmake) and -std=c++17 (the bench) — one
 * place so the two sides cannot drift (mirrors softmax_causal_params.h /
 * layernorm_full_params.h).
 *
 * Kernel: `attention_head` — single-head causal attention, T=64, head_dim=64,
 * DRAM-sourced int8 Q/K/V -> int8 context. Bit-identical to the ONE-head
 * slice of tools/gpt2_model.py `_attention_fixed` (scores = Q.K^T, causal
 * softmax with max-scaled int8 P, den = sum of stored P, P.V, RECIP_NORM
 * normalization, per-column ctx requant).
 *
 * PIPELINE (all-warp BARRIER between stages; uniform barrier counts):
 *   1. stage Q  into SMEM A-tile layout          (plain strided word copy)
 *   2. stage K  into SMEM B-tile layout, TRANSPOSED (B = K^T; pause point #1:
 *      per-lane computed-address SHST scatter — see the conflict note below)
 *   3. stage V  into SMEM B-tile layout          (plain strided word copy)
 *   4. scores = Q.K^T via TMMA -> TMEM rows 0..127
 *   5. copy scores TMEM -> SMEM; per-row causal softmax (rowmax / EXP2NEG /
 *      max-scaled int8 P into SMEM A-tile; den = sum of stored P)
 *   6. ctx = P.V via TMMA -> TMEM rows 128..255
 *   7. copy ctx TMEM -> SMEM; per-row epilog: RECIP_NORM(den) -> (mant,eexp),
 *      raw = rshift_round(ctx*mant, eexp), cq = sat8(sra_round(raw*cx_m, cx_s))
 *
 * ARGS (crt0 always marshals six):
 *   arg0 q_base    int8 [T][HD] row-major   (this head's Q)
 *   arg1 k_base    int8 [T][HD] row-major   (this head's K)
 *   arg2 v_base    int8 [T][HD] row-major   (this head's V)
 *   arg3 ctx_out   int8 [T][HD] row-major   (this head's context, output)
 *   arg4 params    int32 block (see ATTN_PARAM_* below)
 *   arg5 slots     0, or GPU_SLOT_WORD(0, sh, n) (gpu.h SLOT ROUNDS) for a
 *                  multi-SM head round: SM s < n runs head slot s with all
 *                  five bases advanced by s << sh, SMs s >= n exit at entry.
 *                  0 runs ONE head at the bases above on SM 0 alone; every
 *                  other SM of a multi-SM launch exits at entry.
 *
 * PARAMS BLOCK (arg4 -> DRAM int32 words, uniform; read once):
 *   [0] score_m   int32   score requant multiplier M (make_ms of
 *                         s_q*s_k/sqrt(HD)*log2e*2^11)
 *   [1] score_s   uint32  score requant shift s (>= 1)
 *   [2] cx_s      uint32  ctx requant shared shift (>= 1)
 *   [3] cx_m_base uint32  DRAM base of this head's 64 per-column int32 ctx M
 *                         (the head's 64-column slice of the layer's [C] ctx.M)
 * ============================================================================ */
#ifndef ATTENTION_HEAD_PARAMS_H
#define ATTENTION_HEAD_PARAMS_H

/* ---- Dims (fixed at compile time) ---------------------------------------- */
#define ATTN_T        64u   /* sequence length (GPT-2 prefill)                */
#define ATTN_HD       64u   /* head_dim                                       */
#define ATTN_LANES    32u   /* warp width                                     */
#define ATTN_KT       4u    /* k-tiles per matmul (HD/16 and T/16)            */
#define ATTN_MG       4u    /* row-groups (T/16)                              */
#define ATTN_BANDS    2u    /* 32-wide output bands (64/32)                   */
#define ATTN_SUPERTILES 8u  /* BANDS * MG super-tiles (16 rows x 32 cols)     */

/* ---- Quant constants (mirror gpt2_model.py _attention_fixed) ------------- */
#define ATTN_P_RSHIFT 9u      /* e (Q0.16) -> max-scaled int8 P: sra_round(e,9) */
#define ATTN_U16_MAX  65535   /* EXP2NEG U5.11 input clip (u16 domain)          */
#define ATTN_P_MAX    127     /* symmetric int8 max (max-scaled P clip)         */
#define ATTN_SAT8     127     /* ctx requant sat8 clip (chk_i8 np.clip -127,127)*/

/* ---- SFU function IDs (spec sec 2.3.2 locked table; mirror gpu.h) --------- */
#define ATTN_SFU_FID_EXP2NEG    1u
#define ATTN_SFU_FID_RECIP_NORM 11u

/* ---- Params-block word offsets (bytes into arg4) ------------------------- */
#define ATTN_PARAM_SCORE_M   0u
#define ATTN_PARAM_SCORE_S   4u
#define ATTN_PARAM_CX_S      8u
#define ATTN_PARAM_CX_M_BASE 12u

/* ---- Ablation flags (pause-point measurement; set by variant wrappers) ---
 * ATTN_STAGE_ONLY   : stage Q+K+V then exit (bounds the staging share).
 * ATTN_NO_TRANSPOSE : stage K V-style (no transpose) — with STAGE_ONLY this
 *                     isolates the K-transpose premium (result is NOT valid
 *                     attention; measurement-only). Default 0 = full kernel. */
#ifndef ATTN_STAGE_ONLY
#define ATTN_STAGE_ONLY 0
#endif
#ifndef ATTN_NO_TRANSPOSE
#define ATTN_NO_TRANSPOSE 0
#endif

/* ============================================================================
 * SMEM MAP (32,768 B budget). Regions with disjoint lifetimes overlap so the
 * live peak stays <= 32 KB. Q/K are consumed by the scores TMMA (phase 4) and
 * then reused: the scores buffer (phase 5) and the ctx buffer (phase 7) share
 * the Q/K address range. V and P persist across their producer/consumer phases.
 *
 *   region     bytes  offset          lifetime
 *   V B-tiles  4096   0x0000          phase 3 (stage) -> phase 6 (P.V)
 *   P A-tiles  4096   0x1000          phase 5 (softmax) -> phase 6 (P.V)
 *   den[64]    256    0x2000          phase 5 -> phase 7
 *   RED        1024   0x2100          per-warp 128 B softmax reduction scratch
 *   PACK       2048   0x2600          per-warp 256 B P-repack scratch
 *   Q A-tiles  4096   0x3000          phase 1 (stage) -> phase 4 (scores)
 *   K B-tiles  4096   0x4000          phase 2 (stage) -> phase 4 (scores)
 *   SCORES/CTX 16384  0x3000          phase 5 (scores int32) / phase 7 (ctx
 *                                     int32) -- reuses the dead Q/K range
 *   live peak  = 0x7000 (28,672 B) during phases 5/7 <= 32,768.
 * ------------------------------------------------------------------------- */
#define ATTN_SMEM_V_OFF        0x0000u   /* 4096: V B-tiles                    */
#define ATTN_SMEM_P_OFF        0x1000u   /* 4096: P A-tiles                    */
#define ATTN_SMEM_DEN_OFF      0x2000u   /* 256:  den[64] int32                */
#define ATTN_SMEM_RED_OFF      0x2100u   /* 1024: per-warp reduction scratch   */
#define ATTN_SMEM_RED_PER_WARP 128u      /* 32 words                           */
#define ATTN_SMEM_PACK_OFF     0x2600u   /* 2048: per-warp P-repack scratch    */
#define ATTN_SMEM_PACK_PER_WARP 256u     /* 64 words (one row's P)             */
#define ATTN_SMEM_Q_OFF        0x3000u   /* 4096: Q A-tiles (phase 1-4)        */
#define ATTN_SMEM_K_OFF        0x4000u   /* 4096: K B-tiles (phase 2-4)        */
#define ATTN_SMEM_SCORES_OFF   0x3000u   /* 16384: scores/ctx int32 (reuses Q/K)*/
#define ATTN_SMEM_PEAK         0x7000u   /* 28,672 B live peak                 */

/* ============================================================================
 * TMEM ROW MAP (256 rows, EXACTLY full):
 *   scores band 0 (cols 0..31)  -> rows   0..63   (query row r at row r)
 *   scores band 1 (cols 32..63) -> rows  64..127  (query row r at row 64+r)
 *   ctx    band 0 (dims 0..31)   -> rows 128..191  (query row r at row 128+r)
 *   ctx    band 1 (dims 32..63)  -> rows 192..255  (query row r at row 192+r)
 * super-tile s (0..7): band = s>>2, rg = s&3 (16 query rows x 32 cols).
 *   score rowbase(s) = (s>>2)*64 + (s&3)*16   -> {0,16,32,48,64,80,96,112}
 *   ctx   rowbase(s) = 128 + score rowbase(s) -> {128,...,240}
 * ------------------------------------------------------------------------- */
#define ATTN_TMEM_SCORE_BASE 0u
#define ATTN_TMEM_CTX_BASE   128u

/* ============================================================================
 * K-TRANSPOSE BANK-CONFLICT NOTE (pause point #1). The B = K^T scatter writes
 * a transposed tile column-by-column: lane l writes the word at
 *   K_OFF + tile*256 + (l&15)*16 + jword*4
 * i.e. consecutive tile rows (k_local) are 16 B apart. bank = (addr>>2)&31, so
 * the (l&15)*16 term steps the bank by 4 per k_local and repeats every 8; with
 * 32 lanes mapped 2-per-k_local across the two j-halves each bank is hit twice
 * -> a 2-WAY write conflict (measured: bench shared_mem_bank_conflicts /
 * shared_mem_conflict_histogram).
 *
 * KEY FINDING: this 2-way write conflict is NOT the transpose premium. The
 * B-tile DESTINATION layout is identical for K^T and V-style staging (both write
 * tile[k_local][j_local] with k_local rows 16 B apart), so the V (and
 * ATTN_NO_TRANSPOSE K) writes have the SAME 2-way conflict. The transpose
 * premium the ablation isolates is entirely READ-SIDE: each transposed dest word
 * gathers 4 keys that are stride-HD apart in DRAM (4 byte-loads + a pack), vs the
 * single contiguous word-load a flat copy does. The bench measurement quantifies
 * exactly this (staging-only vs staging-only-no-transpose cycles).
 * ============================================================================ */

/* ---- static assertions --------------------------------------------------- */
#if defined(__cplusplus)
#define ATTN_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define ATTN_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

ATTN_STATIC_ASSERT(ATTN_LANES * ATTN_BANDS == ATTN_T,
                   "lanes * bands must tile the sequence length T");
ATTN_STATIC_ASSERT(ATTN_KT * 16u == ATTN_HD, "k-tiles must tile head_dim");
ATTN_STATIC_ASSERT(ATTN_MG * 16u == ATTN_T, "row-groups must tile T");
ATTN_STATIC_ASSERT(ATTN_BANDS * ATTN_MG == ATTN_SUPERTILES, "super-tile count");
ATTN_STATIC_ASSERT(ATTN_P_RSHIFT == 9u, "P_RSHIFT is 9 (mirrors _P_RSHIFT)");
ATTN_STATIC_ASSERT(ATTN_SMEM_PEAK <= 32768u, "SMEM live peak exceeds 32 KB");
ATTN_STATIC_ASSERT(ATTN_SMEM_RED_OFF + ATTN_SMEM_RED_PER_WARP * 8u
                   <= ATTN_SMEM_PACK_OFF, "reduction scratch overruns PACK");
ATTN_STATIC_ASSERT(ATTN_SMEM_PACK_OFF + ATTN_SMEM_PACK_PER_WARP * 8u
                   <= ATTN_SMEM_Q_OFF, "P-repack scratch overruns Q");
ATTN_STATIC_ASSERT(ATTN_SMEM_SCORES_OFF + ATTN_T * ATTN_T * 4u
                   <= 32768u, "scores/ctx buffer overruns 32 KB");

#endif /* ATTENTION_HEAD_PARAMS_H */
