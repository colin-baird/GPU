/* ============================================================================
 * attention_decode_params.h — shared dims/constants + SMEM budget + param-block
 * layout for the attention_decode_cc bench (host, C++) and kernel (kernel_cc,
 * C). Plain macros only (no enums/templates) so this header compiles unmodified
 * under both -std=gnu11 (kernel_cc/AddGpuKernel.cmake) and -std=c++17 (the
 * bench) — one place so the two sides cannot drift (mirrors
 * attention_head_params.h / softmax_causal_params.h).
 *
 * Kernel: `attention_decode` — variable-T single-row decode attention for ALL
 * heads of ONE layer (project-plans/quietly-caching-heron.md § Phase 2). For the
 * single new token (one query row) it computes, per head h:
 *   scores[t] = q_h . K_h[t]   for t in [0, T_cur)   (scalar per-lane MACs)
 *   1-row variable-length softmax (max-scaled int8 P + int32 den; NO causal
 *   mask — every cached position is valid for the last row; the t < T_cur
 *   validity is per-lane DATA masked branchlessly, 2b idiom)
 *   ctx_h[d]  = RECIP_NORM(den) + per-column requant over sum_t p[t]*V_h[t][d]
 * bit-identical to the last-row slice of tools/gpt2_model.py `_attention_fixed`
 * at grown length T_cur (golden gpt2_golden::attention_decode_row_reference).
 *
 * Q comes from the step's qkv row (int8 [3*n_head*head_dim], layout
 * [Q|K|V]; head h's q at Q-block cols 64h..64h+63). K and V come from the PINNED
 * KV cache (head-major, then TILE-MAJOR: [n_head][t_tile][d_tile][16 t][16 d]
 * int8 under the spec §2.2 XOR row swizzle; see gpt2_decode_layout.h) — this
 * kernel does NOT append the new token's K/V (that is a separate step).
 *
 * RUNTIME KV DEPTH (project-plans/firmly-braiding-finch.md P5). Nothing here is
 * sized by a compile-time T ceiling any more:
 *   * the only t_max-dependent KV stride — a head's tile-run size inside a K (or
 *     V) block — arrives as the params word AD_PARAM_HEAD_STRIDE (the host mirror
 *     is gpt2_kv_head_stride(head_dim, t_max)); every other address term is a
 *     function of t alone and needs no ceiling;
 *   * the per-warp SCORE and P rows live in DRAM SCRATCH (params words
 *     AD_PARAM_SCORE_BASE / AD_PARAM_P_BASE / AD_PARAM_ROW_STRIDE), not SMEM, so
 *     the 32 KB scratchpad no longer bounds T. SMEM keeps ONLY the 32-word
 *     per-warp reduction row. Score/P rows are per-WARP and read back by the SAME
 *     warp that wrote them (never cross-warp), so the eviction needs no extra
 *     barrier — the two existing barriers still cover exactly the reduction row;
 *   * the strided-t chunk count is ceil(t_cur/32) computed from arg5, so the work
 *     tracks the LIVE depth rather than a padded ceiling.
 * t_cur therefore ranges over [1, 1024] (the wpe context extent) with the map
 * budget — not the kernel — as the only cap.
 *
 * HEADS SWEEP WARPS IN UNIFORM WAVES. num_waves = ceil(n_head/num_warps); in
 * wave w warp `warp` owns head = w*num_warps + warp (active iff head < n_head).
 * Every resident warp executes the SAME barrier count regardless of active head
 * (inactive slots store reduction seeds and cross every barrier — the 2a/2b
 * discipline). Two all-warp barriers per wave (rowmax tree, then den tree).
 *
 * BATCHED BUILD (-DAD_BATCHED, project-plans/widely-weaving-wren.md § Phase 2).
 * One launch covers all heads of ONE layer for ALL B lockstep decode streams.
 * The work space is FLATTENED, not nested: it is the n_head * n_stream set of
 * (head, stream) units, swept over warps by the SAME uniform-wave rule
 * (num_waves = ceil(n_head*n_stream/num_warps); warp `warp` in wave w owns
 * unit = w*num_warps + warp). Flattening — rather than an outer stream loop
 * around the existing head wave — is what packs the warps: 12 heads over 8 warps
 * is 2 waves at 75% occupancy per stream, whereas 12*16 = 192 units over 8 warps
 * is 24 fully-packed waves. Per-(head, stream) math is byte-identical to the
 * single-stream kernel; the ONLY difference is that the four base addresses are
 * biased by the stream's strides (see the params block below).
 *
 * ARGS (crt0 always marshals six; UNCHANGED by the batched build — the batched
 * fields are params-block words, not new args):
 *   arg0 qkv_base   int8 [3*n_head*head_dim] row  (the step's qkv row; Q used)
 *                   batched: STREAM 0's row; stream s at + s*qkv_stride
 *   arg1 k_base     int8 tile-major KV block      (this layer's K cache block)
 *                   batched: STREAM 0's block; stream s at + s*kv_stride
 *   arg2 v_base     int8 tile-major KV block      (this layer's V cache block)
 *                   batched: STREAM 0's block; stream s at + s*kv_stride
 *   arg3 ctx_out    int8 [n_head*head_dim] row    (this layer's ctx row, output)
 *                   batched: STREAM 0's row; stream s at + s*ctx_stride
 *   arg4 params     int32 block (see AD_PARAM_* below)
 *   arg5 t_cur      uint32  number of cached positions (RUNTIME, warp-uniform).
 *                   Lockstep: ONE t_cur for every stream (ragged T_cur is a
 *                   plan non-goal).
 *
 * PARAMS BLOCK (arg4 -> DRAM int32 words, uniform; read once):
 *   [0] score_m   int32   score requant multiplier M
 *   [1] score_s   uint32  score requant shift s (>= 1)
 *   [2] cx_s      uint32  ctx requant shared shift (>= 1)
 *   [3] cx_m_base uint32  DRAM base of this LAYER's n_head*head_dim per-column
 *                         int32 ctx M (indexed by global column 64h + d)
 *   -- words [4..7] are read ONLY by the AD_BATCHED build; the single-stream
 *      kernel skips them --
 *   [4] n_stream    uint32  live stream count B (RUNTIME: ONE batched ELF serves
 *                           every B; there are no per-B builds)
 *   [5] kv_stride   uint32  bytes between consecutive streams' KV caches
 *   [6] qkv_stride  uint32  bytes between consecutive streams' qkv rows
 *   [7] ctx_stride  uint32  bytes between consecutive streams' ctx rows
 *   -- words [8..11] are the RUNTIME-KV-DEPTH block, read by BOTH builds --
 *   [8]  head_stride uint32 bytes one head's tile run occupies inside a K (or V)
 *                          block == gpt2_kv_head_stride(head_dim, t_max)
 *   [9]  score_base  uint32 DRAM base of warp 0's int32 score row
 *   [10] p_base      uint32 DRAM base of warp 0's int32 P row
 *   [11] row_stride  uint32 bytes between consecutive warps' score (and P) rows;
 *                          must be >= 4*t_cur (the host pads it to 128 B)
 * The host writes words [4..7] only when launching the batched ELF; the offsets
 * are declared unconditionally because the host harness (compiled without
 * AD_BATCHED) needs them to address the block.
 * ============================================================================ */
#ifndef ATTENTION_DECODE_PARAMS_H
#define ATTENTION_DECODE_PARAMS_H

/* ---- Dims (fixed at compile time) ---------------------------------------- */
#define AD_HEAD_DIM   64u   /* head_dim (== GPT2_KV_HEAD_DIM)                  */
#define AD_LANES      32u   /* warp width                                     */
/* Highest cached-position count the kernel is contracted for: the wpe context
 * extent. It is NOT a stride source (every stride is runtime) — it exists so the
 * host can bound-check t_cur and size the score/P scratch. */
#define AD_T_CEILING  1024u

/* ---- TILE-MAJOR KV geometry (mirrors gpt2_decode_layout.h) ---------------- */
/* The pinned cache is [head][t_tile][d_tile][16 t][16 d] int8 under the spec
 * §2.2 intra-tile XOR row swizzle (project-plans/firmly-braiding-finch.md P2),
 * so a head's K/V is a dense run of 256-B TMMA tiles. Everything the addressing
 * needs is a function of t EXCEPT the per-head tile-run size, which depends on
 * the cache depth and therefore arrives as AD_PARAM_HEAD_STRIDE. The host mirror
 * of the whole scheme is gpt2_kv_chunk_offset(). */
#define AD_TILE        16u                          /* TMMA tile edge          */
#define AD_D_TILES     (AD_HEAD_DIM / AD_TILE)      /* 4 at head_dim 64        */

/* Compile-time head count. Real GPT-2 config is 12; the synthetic-small CI
 * config is 2. One source builds both via a DEFINES override with an #ifndef
 * guard (Phase-4 synthetic-variant precedent). */
#ifndef AD_N_HEAD
#define AD_N_HEAD     12u
#endif

/* ---- Quant constants (mirror gpt2_model.py _attention_fixed) ------------- */
#define AD_P_RSHIFT   9u      /* e (Q0.16) -> max-scaled int8 P: sra_round(e,9) */
#define AD_U16_MAX    65535   /* EXP2NEG U5.11 input clip (u16 domain)          */
#define AD_P_MAX      127     /* symmetric int8 max (max-scaled P clip)         */
#define AD_SAT8       127     /* ctx requant sat8 clip (chk_i8 np.clip -127,127)*/

/* ---- SFU function IDs (spec sec 2.3.2 locked table; mirror gpu.h) --------- */
#define AD_SFU_FID_EXP2NEG    1u
#define AD_SFU_FID_RECIP_NORM 11u

/* ---- Params-block word offsets (bytes into arg4) ------------------------- */
#define AD_PARAM_SCORE_M   0u
#define AD_PARAM_SCORE_S   4u
#define AD_PARAM_CX_S      8u
#define AD_PARAM_CX_M_BASE 12u
/* Batched-build extension (read only under -DAD_BATCHED; see the block comment).
 * Declared unconditionally so the host harness can write them. */
#define AD_PARAM_N_STREAM   16u
#define AD_PARAM_KV_STRIDE  20u
#define AD_PARAM_QKV_STRIDE 24u
#define AD_PARAM_CTX_STRIDE 28u
/* Runtime-KV-depth block (read by BOTH builds; see the block comment). */
#define AD_PARAM_HEAD_STRIDE 32u
#define AD_PARAM_SCORE_BASE  36u
#define AD_PARAM_P_BASE      40u
#define AD_PARAM_ROW_STRIDE  44u
/* Bytes each build reads out of arg4 (hosts assert their param region fits).
 * The single-stream build reads [0..3] + [8..11] and the batched build reads all
 * twelve, so both need a region covering word 11. */
#define AD_PARAM_BYTES         48u
#define AD_PARAM_BYTES_BATCHED 48u

/* ============================================================================
 * SMEM MAP (32,768 B budget). ONE per-warp region, indexed by warp id:
 *   red : 32 int32 per warp   (cross-lane max/sum reduction scratch)
 * At the default 8 warps: 128 B/warp * 8 = 1,024 B <= 32 KB, INDEPENDENT of the
 * cache depth. The score and P rows used to sit here too (T_MAX int32 each per
 * warp), which is exactly what capped T at 96; they now live in DRAM scratch
 * (AD_PARAM_SCORE_BASE / AD_PARAM_P_BASE / AD_PARAM_ROW_STRIDE) —
 * project-plans/firmly-braiding-finch.md P5, design in
 * project-plans/plainly-stretching-plover.md § "Decode attention, runtime T".
 * ------------------------------------------------------------------------- */
#define AD_SMEM_RED_OFF        0u
#define AD_SMEM_RED_PER_WARP   (AD_LANES * 4u)                 /* 128 B         */
#define AD_SMEM_PEAK           (AD_SMEM_RED_OFF + AD_SMEM_RED_PER_WARP * 8u)

/* ============================================================================
 * TENSOR ARM (-DAD_TENSOR) — project-plans/firmly-braiding-finch.md § "P6
 * revision (2026-07-30)". Same per-(head, stream) unit of work as the scalar
 * arms and the same flattened wave sweep as AD_BATCHED; the two matmuls move
 * onto TMMA in M-PADDED form:
 *
 *   S   = q . Kt   A = q padded to 16 rows (row 0 live), k-dim = d (4 k-tiles)
 *                  B = Kt tile (t_tile, d_tile) = B[k=d_local][j=t_local]
 *                  C = S[0][t]   -> output COLUMN axis is t
 *   ctx = p . V    A = p padded to 16 rows (row 0 live), k-dim = t
 *                  B = V tile (t_tile, d_tile) = B[k=t_local][j=d_local]
 *                  C = ctx[0][d] -> output COLUMN axis is d
 *
 * 15/16 of the array's N slots are idle -- that is the honest cost of a
 * batch-1-per-stream GEMV on a 16x16 array, and it is B-INDEPENDENT (the unit of
 * work is (head, stream) in both arms). Per unit: 4 k-tiles x ceil(t_tiles/2)
 * column groups x (LO+HI) = 8*ceil(t_tiles/2) TMMA for S, and the same again for
 * ctx -- 48 TMMA at T_pad 96.
 *
 * WHY THE COLUMN AXIS MUST BE t (AND d). TMEMRD delivers column c to lane c. An
 * output whose column axis were the (extent-1) stream index would yield ONE
 * useful lane per readback and serialize the whole softmax onto lane 0 --
 * measured at ~4,000 instructions/unit against the scalar arm's ~505, a net
 * LOSS. With t on the column axis, one TMEMRD lands 32 cached positions across
 * 32 lanes and the softmax keeps EXACTLY the scalar arm's strided-chunk shape
 * (lane L owns t = 32g + L), reduction trees and all.
 *
 * That is why the S matmul reads the Kt MIRROR block rather than K: it needs
 * B = Kt[d][t], TMMA has no transpose mode, and an on-device per-unit transpose
 * costs more than the whole win. ctx needs no mirror -- V[t][d] is already the
 * orientation the P.V product wants. See gpt2_decode_layout.h for the mirror's
 * layout, its +50% cache cost, and the standing ZERO-SIMULATED-COST caveat on
 * its host-side maintenance.
 *
 * WARP-PRIVATE, TWO-PASS OVER t. Each warp owns a whole (head, stream) unit, so
 * every buffer below is per-warp and the footprint had to be made INDEPENDENT of
 * T -- the M-padding wastes SMEM and TMEM by the same 16x it wastes the array,
 * and a naive "all column groups resident" form does not fit 8 warps at any
 * useful depth. Two devices fix it:
 *   1. ONE reusable 16-row TMEM S block per warp, re-zeroed and re-used per
 *      column group, instead of ceil(t_tiles/2) resident blocks. TMEM per warp
 *      is a flat 48 rows (16 S + 32 ctx) -> 384 of 512 at 8 warps, at ANY depth.
 *   2. TWO PASSES over t with the scores parked in the P5 DRAM SCRATCH between
 *      them (AD_PARAM_SCORE_BASE / AD_PARAM_ROW_STRIDE, reused verbatim; the P
 *      row is NOT used by this arm). Pass 1 computes every score and the lane
 *      max; pass 2 re-reads them, forms p, repacks P and issues the ctx TMMA one
 *      column group at a time -- so only TWO P tiles are ever live per warp
 *      instead of t_tiles of them.
 * Result: a flat 3,712 B of SMEM per warp, 29,696 B at 8 warps, independent of
 * t_cur. The arm is therefore bounded by AD_T_CEILING alone, like the scalar one.
 *
 * NO NEW BARRIER DISCIPLINE. Two all-warp barriers per wave (max tree, den
 * tree), exactly as the scalar arms, over a uniform num_waves; inactive units
 * store the reduction seeds and cross both. The P repack reads back p words this
 * SAME warp just stored, with no barrier between -- sound because SIMT stores
 * complete in PROGRAM ORDER AT ISSUE (spec 5.7; the property matmul_shared's
 * MM_SIMT_STAGE path already relies on), and the region is per-warp so no other
 * warp can observe it.
 *
 * PARAMS: the AD_BATCHED block verbatim, plus one new word for the Kt base.
 * ========================================================================== */
/* Kt mirror block base for this layer (arg1 names K, which this arm does not
 * read; a params word rather than an arg keeps the six-arg marshalling and the
 * host launch shape identical across all three arms). */
#define AD_PARAM_KT_BASE     48u
#define AD_PARAM_BYTES_TENSOR 52u

/* TMEM: 16 reusable S rows then 2 x 16 ctx rows, per warp. */
#define ADT_TMEM_PER_WARP  48
#define ADT_TMEM_CTX_LO    16   /* ctx columns d 0..31  (row-block base)        */
#define ADT_TMEM_CTX_HI    32   /* ctx columns d 32..63                         */

/* SMEM map (per-warp regions, sized for GPT2_AD_MAX_WARPS == 8 warps).
 * STAGE must be 2048-ALIGNED: the copy engine lands a 2-t-tile run of the
 * already-swizzled cache verbatim, and TMMA re-derives each tile's §2.2 key from
 * its SMEM address, so destination tile slot i must carry the same key as source
 * tile slot i. Staging whole EVEN-t_tile pairs makes the source key
 * ((2g+j)*d_tiles + dt) & 7 == (j*d_tiles + dt) & 7, which the destination
 * matches iff (slot >> 8) % 8 == 0. */
#define ADT_SMEM_STAGE_OFF      0u
#define ADT_SMEM_STAGE_PER_WARP 2048u   /* 2 t-tiles x 4 d-tiles x 256 B        */
#define ADT_SMEM_QA_OFF         (ADT_SMEM_STAGE_OFF + ADT_SMEM_STAGE_PER_WARP * 8u)
#define ADT_SMEM_QA_PER_WARP    1024u   /* 4 A-tiles; only row 0 is ever written */
#define ADT_SMEM_P_OFF          (ADT_SMEM_QA_OFF + ADT_SMEM_QA_PER_WARP * 8u)
#define ADT_SMEM_P_PER_WARP     512u    /* the live column group's 2 A-tiles     */
#define ADT_SMEM_RED_OFF        (ADT_SMEM_P_OFF + ADT_SMEM_P_PER_WARP * 8u)
#define ADT_SMEM_RED_PER_WARP   (AD_LANES * 4u)   /* max tree, den tree, p repack */
#define ADT_SMEM_PEAK           (ADT_SMEM_RED_OFF + ADT_SMEM_RED_PER_WARP * 8u)

/* Column group = 32 cached positions = 2 t-tiles (LO tile then HI tile). */
#define ADT_GROUP_T   (2u * AD_TILE)

/* ---- static assertions --------------------------------------------------- */
#if defined(__cplusplus)
#define AD_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define AD_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

AD_STATIC_ASSERT(AD_HEAD_DIM % AD_TILE == 0u,
                 "head_dim must be a whole number of d-tiles (tile-major cache)");
AD_STATIC_ASSERT(AD_D_TILES != 0u && 8u % AD_D_TILES == 0u,
                 "d_tiles must divide 8 (ad_kv_chunk_at folds +dt into the row XOR)");
AD_STATIC_ASSERT(AD_HEAD_DIM == 2u * AD_LANES,
                 "head_dim must be 2*lanes (each lane owns 2 output columns)");
AD_STATIC_ASSERT(AD_P_RSHIFT == 9u, "P_RSHIFT is 9 (mirrors _P_RSHIFT)");
AD_STATIC_ASSERT(AD_SMEM_PEAK <= 32768u, "SMEM peak exceeds 32 KB");
AD_STATIC_ASSERT(AD_PARAM_BYTES == AD_PARAM_ROW_STRIDE + 4u,
                 "params block runs through the runtime-KV-depth word [11]");
AD_STATIC_ASSERT(AD_PARAM_BYTES_BATCHED == AD_PARAM_BYTES,
                 "both builds address the same 12-word params block");
AD_STATIC_ASSERT(AD_T_CEILING % AD_TILE == 0u,
                 "the contracted depth ceiling must be a whole number of t-tiles");
/* ---- tensor arm ---------------------------------------------------------- */
AD_STATIC_ASSERT(AD_PARAM_BYTES_TENSOR == AD_PARAM_KT_BASE + 4u,
                 "the tensor params block runs through the Kt-base word [12]");
AD_STATIC_ASSERT(ADT_SMEM_PEAK <= 32768u,
                 "tensor-arm SMEM peak exceeds the 32 KB scratchpad");
AD_STATIC_ASSERT(ADT_SMEM_STAGE_PER_WARP % 2048u == 0u &&
                     ADT_SMEM_STAGE_OFF % 2048u == 0u,
                 "every warp's staging slot must be 2048-B aligned (tile-key match)");
AD_STATIC_ASSERT(ADT_SMEM_QA_OFF % 256u == 0u && ADT_SMEM_P_OFF % 256u == 0u,
                 "TMMA operand tiles must be 256-B aligned");
AD_STATIC_ASSERT(ADT_TMEM_PER_WARP * 8 <= 512,
                 "8 warps x 48 TMEM rows must fit the 512-row tensor memory");
AD_STATIC_ASSERT(ADT_SMEM_STAGE_PER_WARP == 2u * AD_D_TILES * 256u,
                 "a staging slot holds exactly one 2-t-tile group");
AD_STATIC_ASSERT(ADT_GROUP_T == 2u * AD_TILE,
                 "a column group is the 32 positions of two adjacent t-tiles");

#endif /* ATTENTION_DECODE_PARAMS_H */
