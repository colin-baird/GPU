/* ============================================================================
 * gpt2_decode_layout.h — KV-cache memory map for the GPT-2 autoregressive
 * decode bench (project-plans/quietly-caching-heron.md § Phase 1).
 *
 * Dual-language header (like gpt2_layout.h): #define constants are
 * language-agnostic and the inline index helpers are valid in both gnu11 (the
 * Phase-2 decode kernels that will consume this pinned cache) and gnu++17 (the
 * host decode harness), so the cache map cannot drift between the RISC-V kernels
 * and their C++ driver.
 *
 * PLACEMENT. The decode bench first runs the EXISTING 12-layer prefill chain
 * (gpt2_prefill_chain.h) on the 512 MiB GPT-2 map, so the KV cache must live
 * ABOVE the prefill scratch high-water mark (gpt2_prefill::kScratchEnd, which
 * ends ~353 MiB into the map). We pin the cache base at 384 MiB (0x18000000),
 * comfortably above that mark and far below GPT2_MEM_BYTES (512 MiB); the header
 * static-asserts the real cache extent fits the map, and the bench .cpp
 * static-asserts GPT2_KV_BASE >= gpt2_prefill::kScratchEnd (no overlap) where
 * both layouts are in scope.
 *
 * PINNED CACHE LAYOUT — TILE-MAJOR (project-plans/firmly-braiding-finch.md P2).
 * Per layer L:
 *
 *     K cache : int8 [n_head][t_tile][d_tile][16 t][16 d]   XOR-swizzled
 *     V cache : int8 [n_head][t_tile][d_tile][16 t][16 d]   XOR-swizzled
 *     Kt cache: int8 [n_head][t_tile][d_tile][16 d][16 t]   XOR-swizzled
 *
 * K then V then Kt, each contiguous, per layer; layers are packed back-to-back; heads
 * are still the outermost axis inside a block. WITHIN a head the cache is a
 * dense run of 256-byte 16x16 TMMA TILES: t_tile = t >> 4 (t_tiles =
 * ceil(t_max/16)), d_tile = d >> 4 (d_tiles = head_dim/16), tile index within
 * the head = t_tile*d_tiles + d_tile, and each tile holds tile[t & 15][d & 15]
 * under the spec §2.2 intra-tile XOR row swizzle (`gpt2_kv_tile_swz` below ==
 * `gpu_tile_swz` in kernel_cc/include/gpu.h; that header is riscv-only inline
 * asm and cannot be host-included, so the one-line identity is mirrored here
 * for the host. Host and kernel agreement is checked BEHAVIORALLY, per element:
 * attention_decode_cc_bench writes the device cache through
 * gpt2_kv_elem_offset and the kernel reads it through its own tile addressing,
 * so any drift is an immediate context mismatch).
 *
 * WHY TILE-MAJOR. A 16x64 block of [t][d] is exactly four contiguous 256-B TMMA
 * tiles, so a tensor-form decode attention arm can stage a head's K (or V)
 * t-tile range with ONE FLAT copy-engine descriptor. Under the old row-major
 * [n_head][T_MAX][head_dim] layout the same stage was an L=16, stride-64
 * CPSHAPE descriptor — the 8x line-read amplification case that made the
 * flat-copy kernels lose under the copy engine
 * (project-plans/swiftly-ferrying-osprey.md).
 *
 * THE Kt MIRROR (project-plans/firmly-braiding-finch.md § "P6 revision"). P2
 * originally shipped ONE layout for both operands on the reasoning that "K-as-A
 * and V-as-B want the identical [t][d] tile shape". That reasoning belonged to a
 * tensor decode form that turned out to be block-diagonal (it computed every
 * lockstep stream's scores against ONE stream's K — see the plan addendum). The
 * corrected per-(head, stream) form is
 *
 *     S   = q . Kt    B-operand Kt[d][t]   -> output column axis is t
 *     ctx = p . V     B-operand V[t][d]    -> output column axis is d
 *
 * and the output's column axis MUST be t (resp. d), because TMEMRD delivers
 * column c to lane c: an output whose column axis is the extent-1 stream index
 * yields one useful lane per readback and serializes the whole softmax onto
 * lane 0 (measured at ~4,000 instructions/unit against the scalar arm's ~505 —
 * a net LOSS). So the S matmul needs Kt[d][t], which the [t][d] cache cannot
 * supply and TMMA cannot transpose. Hence a third block per layer holding K
 * transposed.
 *
 * Kt keeps the SAME tile ORDERING as K and V ([t_tile][d_tile], so a t-tile
 * range is a contiguous run of 256-B tiles staged by one flat copy-engine
 * descriptor, and the §2.2 swizzle-key alignment argument carries over
 * verbatim); only the INTRA-tile element mapping is transposed, [16 d][16 t]
 * instead of [16 t][16 d]. That makes tile (t_tile, d_tile) exactly the
 * B-operand tile B[k = d_local][j = t_local] the S matmul wants, with k-tile
 * index d_tile and column-tile index t_tile.
 *
 * COST. Cache DRAM grows 2 blocks -> 3 (+50%): at the study geometry
 * (12 layers x 12 heads x head_dim 64 x T_MAX 96) one stream is 2,654,208 B and
 * a B = 16 batch is 42.5 MB, inside the 128 MiB above GPT2_KV_BASE. The scalar
 * `attention_decode` arm does NOT read Kt — it keeps reading K[t][d] and remains
 * the permanent bit-exactness oracle; only the AD_TENSOR arm consumes the mirror.
 *
 * ZERO-SIMULATED-COST CAVEAT (standing reporting obligation). Both cache writers
 * — append_kv_row and the prefill K/V harvest — are HOST-side (FlatMemory
 * write8), so maintaining the mirror costs ZERO simulated cycles here. On real
 * hardware the transposed append is ~64 scattered byte-stores per
 * (head, layer, stream) per step (~147 KB/step at B = 16), best folded into the
 * qkv requant epilog rather than paid separately. Any quote of the tensor arm's
 * win must state that this cost is un-modelled.
 *
 * APPEND COST for K and V is unchanged in kind: appending position t for one head
 * writes four 16-byte chunks at stride 256 (one per d-tile), into row (t & 15) ^
 * (tile & 7) of each — four short stores instead of one 64-byte row. The Kt
 * mirror's append is the transposed shape: 64 single bytes, one per d-row, four
 * tiles.
 *
 * The real config is 12 layers x 12 heads x head_dim 64 x T_MAX 96 (= prompt 64
 * + 32 decode steps), i.e. 6 t-tiles x 4 d-tiles x 256 B = 6,144 B per head per
 * block, and THREE blocks per layer (K, V, Kt) since the mirror landed:
 * 12 * 3 * 12 * 6144 = 2,654,208 B (~2.5 MB) per stream, matching the figure in
 * the Kt-mirror note above. The tiling itself is a permutation whenever t_max is
 * a multiple of 16 (a ragged t_max pads up to the tile boundary), so K and V
 * still occupy exactly what the row-major layout did; the +50% is the mirror.
 * The synthetic-small config (2 layers, 2 heads, head_dim 64) mirrors the
 * prefill synth and allocates its cache from that bench's own bump arena (below
 * the 64 MB kernel-stack region), NOT at GPT2_KV_BASE.
 *
 * STREAM-MAJOR EXTENSION (batched decode; project-plans/widely-weaving-wren.md).
 * Batched lockstep decode runs B independent token streams per step. The cache
 * generalizes to B CONTIGUOUS COPIES of the single-stream layout above:
 *
 *     kv_base(s) = GPT2_KV_BASE + s * GPT2_KV_STREAM_STRIDE,  s in [0, B)
 *
 * where GPT2_KV_STREAM_STRIDE == GPT2_KV_TOTAL_BYTES (one stream, all layers).
 * Everything inside a stream is UNCHANGED: layers packed back-to-back, K then V
 * per layer, head-major then tile-major. So every existing offset helper
 * composes — an address is just `stream base + existing per-layer/per-head
 * offset`, and stream 0's addresses are bit-identical to the single-stream map.
 *
 * SCORE/P SCRATCH (project-plans/firmly-braiding-finch.md P5). Immediately above
 * the batch's caches sits a small DRAM region holding `attention_decode`'s
 * per-warp score and P rows, which used to be SMEM-resident and were the reason
 * the cache depth was pinned at 96. It is 2 * MAX_WARPS * align128(4*t_max) bytes
 * — 64 KB even at T = 1024 — and its base/strides reach the kernel as params
 * words. See the § "attention_decode score/P DRAM scratch" helpers below for the
 * layout and gpt2_kv_budget_fits() for the (streams, depth) budget table.
 *
 * Putting it THERE also satisfies an INVARIANT attention_decode's phase A relies
 * on: that phase sweeps a 32-granular t ceiling against this 16-granular depth, so
 * it harmlessly READS up to 2 KB past the last head's tile run (the scores are
 * masked — see the PADDED-TAIL OVER-READ comment in attention_decode_kernel.c).
 * Anything mapped above the caches absorbs that; a future layout which made the KV
 * cache the TOPMOST region would have to pad it by 2 KB instead.
 *
 * Append stays four 16-byte chunks per head per layer PER STREAM: a batched step
 * scatters B * n_layer * n_head appends into K and the same into V. Batching is
 * LOCKSTEP — all B streams sit at the same position, so
 * one t_prev/t_cur pair drives every stream and the attention kernel needs no
 * per-stream length. (Continuous/ragged batching is a non-goal; see the plan's
 * § Non-goals.) B = GPT2_DECODE_MAX_STREAMS = 16 is the design point (it fills
 * the MT16 narrow-M matmul tile exactly); B > 16 is out of scope.
 * ============================================================================ */
#ifndef GPT2_DECODE_LAYOUT_H
#define GPT2_DECODE_LAYOUT_H

#include "gpt2_layout.h"   /* GPT2_MEM_BYTES, GPT2_STATIC_ASSERT */

#include <stdint.h>

/* --- decode schedule ------------------------------------------------------- */
#define GPT2_DECODE_PROMPT   64u   /* fixed study prompt length (== GPT2_SEQ_LEN) */
#define GPT2_DECODE_STEPS    32u   /* greedy-decode steps                         */
/* Cache depth of the COMMITTED STUDY SCHEDULE (prompt 64 + 32 steps): the value
 * every standing 96-cap decode gate runs at, and the depth the static map-budget
 * asserts below are stated against. It is NOT a ceiling any more — the depth an
 * individual run uses is a RUNTIME value (`t_max`) threaded through the
 * gpt2_kv_* helpers, DecodeModel and the attention_decode params block
 * (project-plans/firmly-braiding-finch.md P5), and how far it may go is a
 * BUDGET question answered by gpt2_kv_budget_fits() below, not a macro. */
#define GPT2_DECODE_T_MAX    96u   /* prompt + steps of the study schedule        */
/* Deepest cache any run may request: the wpe position-embedding extent, which is
 * the model's own context limit (== gpt2_prefill::kMaxSeqLen and the kernel's
 * AD_T_CEILING). Whether a given (streams, depth) pair fits the map is a separate
 * question — gpt2_kv_budget_fits(). */
#define GPT2_DECODE_T_CEILING 1024u

GPT2_STATIC_ASSERT(GPT2_DECODE_T_MAX == GPT2_DECODE_PROMPT + GPT2_DECODE_STEPS,
                   "T_MAX must be prompt + steps");

/* --- real pinned KV-cache config ------------------------------------------- */
#define GPT2_DECODE_N_LAYER  12u
#define GPT2_KV_N_HEAD       12u
#define GPT2_KV_HEAD_DIM     64u

/* One K (or V) block for one layer at the STUDY depth: n_head * head_dim * T_MAX
 * int8 bytes. Under the tile-major layout this is the exact footprint whenever the
 * depth is a whole number of 16-position t-tiles, which 96 is; a ragged depth pads
 * up, so runtime-depth callers size through gpt2_kv_block_bytes() instead. */
#define GPT2_KV_BLOCK_BYTES  (GPT2_KV_N_HEAD * GPT2_DECODE_T_MAX * GPT2_KV_HEAD_DIM)
/* One layer holds a K block, a V block, then the Kt mirror block. */
#define GPT2_KV_BLOCKS_PER_LAYER 3u
#define GPT2_KV_LAYER_STRIDE (GPT2_KV_BLOCKS_PER_LAYER * GPT2_KV_BLOCK_BYTES)
/* Whole cache (all layers). */
#define GPT2_KV_TOTAL_BYTES  (GPT2_DECODE_N_LAYER * GPT2_KV_LAYER_STRIDE)

/* Pinned cache base: 384 MiB, above the prefill scratch high-water mark and far
 * below the 512 MiB map end. 128-byte aligned. */
#define GPT2_KV_BASE         0x18000000u

GPT2_STATIC_ASSERT((GPT2_KV_BASE & 127u) == 0u,
                   "KV cache base must be 128-byte aligned");
GPT2_STATIC_ASSERT((uint64_t)GPT2_KV_BASE + GPT2_KV_TOTAL_BYTES <= GPT2_MEM_BYTES,
                   "KV cache overruns the 512 MiB map");

/* --- batched decode streams (stream-major cache) --------------------------- */
/* Design point B: 16 streams, which fills the MM_MT16 narrow-M matmul tile
 * exactly (16 A rows computed, 16 useful). B is a RUNTIME harness parameter in
 * [1, GPT2_DECODE_MAX_STREAMS]; B > 16 would need the M=32/64 matmul builds and
 * is out of scope (project-plans/widely-weaving-wren.md § Non-goals). */
#define GPT2_DECODE_MAX_STREAMS 16u

/* Distance between consecutive streams' caches == one stream's whole footprint
 * (all layers). GPT2_KV_TOTAL_BYTES keeps its single-stream meaning, so nothing
 * in the existing single-stream map shifts. */
#define GPT2_KV_STREAM_STRIDE   GPT2_KV_TOTAL_BYTES

/* Per-stream bases stay 128-B aligned iff the stride is a 128-B multiple. */
GPT2_STATIC_ASSERT((GPT2_KV_STREAM_STRIDE & 127u) == 0u,
                   "KV stream stride must be 128-byte aligned");
/* The batched extent is a RUNTIME question once the depth is runtime (a B=16 run
 * at depth 96 fits, one at depth 1024 does not), so it is checked by
 * gpt2_kv_budget_fits() at the call site rather than asserted here. */

/* --- synthetic-small KV-cache config (mirrors the prefill synth) ------------ */
/* Same T_MAX / head_dim; fewer layers and heads. The synth cache base is a
 * runtime bump allocation in the small bench's 64 MB arena (see the bench), not
 * GPT2_KV_BASE, so only the DIMS are pinned here. */
#define GPT2_DECODE_SYN_N_LAYER  2u
#define GPT2_KV_SYN_N_HEAD       2u
#define GPT2_KV_SYN_HEAD_DIM     64u

/* --- index helpers (dual-language: gnu11 + gnu++17) ------------------------- */

/* TMMA tile edge (spec §2.2): a tile is 16 rows x 16 columns of int8 = 256 B. */
#define GPT2_KV_TILE 16u

GPT2_STATIC_ASSERT(GPT2_DECODE_T_MAX % GPT2_KV_TILE == 0u,
                   "the pinned T_MAX must be a whole number of t-tiles");
GPT2_STATIC_ASSERT(GPT2_KV_HEAD_DIM % GPT2_KV_TILE == 0u,
                   "head_dim must be a whole number of d-tiles");
GPT2_STATIC_ASSERT(GPT2_KV_SYN_HEAD_DIM % GPT2_KV_TILE == 0u,
                   "synthetic head_dim must be a whole number of d-tiles");

/* Spec §2.2 intra-tile XOR row swizzle, applied to a byte offset RELATIVE TO A
 * HEAD's tile run (so it is independent of where the cache is based). Bits 10:8
 * of the offset are the tile's T key; the XOR permutes the row bits 6:4. This is
 * the identical one-liner as `gpu_tile_swz` in kernel_cc/include/gpu.h — that
 * header is riscv-only inline asm and cannot be host-included, so the kernel
 * calls gpu_tile_swz and the host calls this, on the same relative offset. */
static inline uint32_t gpt2_kv_tile_swz(uint32_t rel_off) {
    return rel_off ^ ((rel_off >> 4) & 0x70u);
}

/* Number of 16-position t-tiles a cache depth occupies (the last tile pads). */
static inline uint32_t gpt2_kv_t_tiles(uint32_t t_max) {
    return (t_max + GPT2_KV_TILE - 1u) / GPT2_KV_TILE;
}

/* Bytes one head's tile run occupies inside a K (or V) block. */
static inline uint32_t gpt2_kv_head_stride(uint32_t head_dim, uint32_t t_max) {
    return gpt2_kv_t_tiles(t_max) * (head_dim / GPT2_KV_TILE) * 256u;
}

/* Bytes in one K (or V) block for a given geometry. */
static inline uint32_t gpt2_kv_block_bytes(uint32_t n_head, uint32_t head_dim,
                                           uint32_t t_max) {
    return n_head * gpt2_kv_head_stride(head_dim, t_max);
}

/* Bytes for one layer (K block + V block + Kt mirror block) for a given
 * geometry. */
static inline uint32_t gpt2_kv_layer_stride(uint32_t n_head, uint32_t head_dim,
                                            uint32_t t_max) {
    return GPT2_KV_BLOCKS_PER_LAYER * gpt2_kv_block_bytes(n_head, head_dim, t_max);
}

/* Base of stream S's whole cache, given the batch base and geometry. Streams are
 * contiguous copies of the all-layers single-stream footprint, so this is the
 * only address change batching introduces. Generic in the geometry because the
 * synthetic-small config has its own dims (2 layers, 2 heads) and its own
 * bump-allocated base. */
static inline uint32_t gpt2_kv_stream_base(uint32_t kv_base, uint32_t stream,
                                           uint32_t n_layer, uint32_t n_head,
                                           uint32_t head_dim, uint32_t t_max) {
    return kv_base + stream * n_layer * gpt2_kv_layer_stride(n_head, head_dim, t_max);
}

/* Base of layer L's K block, given the cache base and geometry. */
static inline uint32_t gpt2_kv_k_base(uint32_t kv_base, uint32_t layer,
                                      uint32_t n_head, uint32_t head_dim,
                                      uint32_t t_max) {
    return kv_base + layer * gpt2_kv_layer_stride(n_head, head_dim, t_max);
}

/* Base of layer L's V block (K block base + one block). */
static inline uint32_t gpt2_kv_v_base(uint32_t kv_base, uint32_t layer,
                                      uint32_t n_head, uint32_t head_dim,
                                      uint32_t t_max) {
    return gpt2_kv_k_base(kv_base, layer, n_head, head_dim, t_max) +
           gpt2_kv_block_bytes(n_head, head_dim, t_max);
}

/* Base of layer L's Kt mirror block (K block base + two blocks). Read ONLY by
 * the AD_TENSOR decode-attention arm; the scalar arm uses gpt2_kv_k_base. */
static inline uint32_t gpt2_kv_kt_base(uint32_t kv_base, uint32_t layer,
                                       uint32_t n_head, uint32_t head_dim,
                                       uint32_t t_max) {
    return gpt2_kv_k_base(kv_base, layer, n_head, head_dim, t_max) +
           2u * gpt2_kv_block_bytes(n_head, head_dim, t_max);
}

/* Byte offset, within a K or V block, of the 16-byte CHUNK holding columns
 * [16*d_tile, 16*d_tile+16) of position t for `head` — i.e. one tile row. This
 * is the append unit: four chunks (d_tile 0..3 at head_dim 64) per position.
 *
 *   tile  = (t >> 4) * d_tiles + d_tile          (tile index within the head)
 *   plain = tile * 256 + (t & 15) * 16           (row-major within the head run)
 *   off   = head * head_stride + tile_swz(plain) (§2.2: row ^= tile & 7)
 */
static inline uint32_t gpt2_kv_chunk_offset(uint32_t head, uint32_t t,
                                            uint32_t d_tile, uint32_t head_dim,
                                            uint32_t t_max) {
    const uint32_t d_tiles = head_dim / GPT2_KV_TILE;
    const uint32_t tile = (t / GPT2_KV_TILE) * d_tiles + d_tile;
    const uint32_t plain = tile * 256u + (t % GPT2_KV_TILE) * GPT2_KV_TILE;
    return head * gpt2_kv_head_stride(head_dim, t_max) + gpt2_kv_tile_swz(plain);
}

/* Byte offset of element (head, t, d) within a K or V block. */
static inline uint32_t gpt2_kv_elem_offset(uint32_t head, uint32_t t, uint32_t d,
                                           uint32_t head_dim, uint32_t t_max) {
    return gpt2_kv_chunk_offset(head, t, d / GPT2_KV_TILE, head_dim, t_max) +
           (d % GPT2_KV_TILE);
}

/* Byte offset of element (head, t, d) within the Kt MIRROR block. Same tile
 * ORDERING as K/V (tile = t_tile*d_tiles + d_tile, so a t-tile range stays a
 * contiguous run of 256-B tiles); the intra-tile mapping is transposed, row =
 * d & 15 and column = t & 15, which makes the tile the B-operand
 * B[k = d_local][j = t_local] the AD_TENSOR S = q.Kt matmul streams. The §2.2
 * row swizzle applies to the (now d-indexed) tile row exactly as before. */
static inline uint32_t gpt2_kt_elem_offset(uint32_t head, uint32_t t, uint32_t d,
                                           uint32_t head_dim, uint32_t t_max) {
    const uint32_t d_tiles = head_dim / GPT2_KV_TILE;
    const uint32_t tile = (t / GPT2_KV_TILE) * d_tiles + (d / GPT2_KV_TILE);
    const uint32_t plain =
        tile * 256u + (d % GPT2_KV_TILE) * GPT2_KV_TILE + (t % GPT2_KV_TILE);
    return head * gpt2_kv_head_stride(head_dim, t_max) + gpt2_kv_tile_swz(plain);
}

/* Bytes one stream's whole cache occupies (all layers) for a given geometry --
 * the distance between consecutive streams' bases, and the size of the byte
 * range the batched bench snapshots/restores per stream. */
static inline uint32_t gpt2_kv_stream_bytes(uint32_t n_layer, uint32_t n_head,
                                            uint32_t head_dim, uint32_t t_max) {
    return n_layer * gpt2_kv_layer_stride(n_head, head_dim, t_max);
}

/* --- attention_decode score/P DRAM scratch (runtime KV depth) --------------- */
/* project-plans/firmly-braiding-finch.md P5. `attention_decode`'s per-warp score
 * and P rows used to be SMEM-resident, which is what capped the cache depth at
 * 96 (2 * T_MAX int32 per warp against a 32 KB scratchpad). They now live in a
 * DRAM scratch region laid out as
 *
 *     score rows : warp w at score_base + w * row_stride
 *     P rows     : warp w at p_base     + w * row_stride,
 *     p_base == score_base + MAX_WARPS * row_stride
 *
 * so the whole region is 2 * MAX_WARPS * row_stride and grows LINEARLY in the
 * depth rather than quadratically in anything: 64 KB even at the T = 1024
 * ceiling, i.e. negligible against the KV cache itself. The rows are strictly
 * per-warp (a warp reads back only what it wrote), which is why the eviction
 * needs no barrier beyond the two the kernel already has.
 *
 * `warps` is the RESIDENT warp count the region must serve; hosts pass the
 * hardware maximum so one region serves every --num-warps. */
#define GPT2_AD_MAX_WARPS 8u

/* Bytes between consecutive warps' rows: 4*t_max rounded up to a 128-B line so
 * two warps never share a cache line (and every row base stays aligned). */
static inline uint32_t gpt2_ad_row_stride(uint32_t t_max) {
    return (t_max * 4u + 127u) & ~127u;
}

/* Whole score+P scratch extent for `warps` resident warps at depth t_max. */
static inline uint32_t gpt2_ad_scratch_bytes(uint32_t t_max, uint32_t warps) {
    return 2u * warps * gpt2_ad_row_stride(t_max);
}

/* Where the scratch goes: immediately above the batch's KV caches, 128-B
 * aligned. Derived from the same helpers the cache bases use, so a depth or
 * stream-count change moves both together. */
static inline uint32_t gpt2_ad_scratch_base(uint32_t kv_base, uint32_t n_stream,
                                            uint32_t n_layer, uint32_t n_head,
                                            uint32_t head_dim, uint32_t t_max) {
    const uint32_t kv_end =
        kv_base + n_stream * gpt2_kv_stream_bytes(n_layer, n_head, head_dim, t_max);
    return (kv_end + 127u) & ~127u;
}

/* Does a (streams, depth) combination fit `mem_bytes` above `kv_base`, cache plus
 * score/P scratch? The 512 MiB map is a HARD budget (growth to 1 GiB is a
 * separate decision -- project-plans/firmly-braiding-finch.md pause point 4), so
 * the batched T cap is harness POLICY expressed through this predicate rather
 * than a compile-time ceiling in the kernel. At the pinned real geometry
 * (12 layers x 12 heads x head_dim 64) one stream costs 442,368 B per 16-position
 * t-tile — THREE blocks per layer since the Kt mirror landed, up from 294,912 B
 * for two — and the 128 MiB above GPT2_KV_BASE therefore admits:
 *
 *     B = 1, 2, 4 -> the full T = 1024 ceiling
 *     B = 8       -> T <= 592   (was 896 pre-mirror)
 *     B = 16      -> T <= 288   (was 448 pre-mirror)
 *
 * The committed study schedule (B = 16, T = 96) is unaffected, and so is every
 * standing gate. Deeper batched runs pay the mirror's 50%; if that ever binds,
 * the mirror is the first thing to make optional (the scalar arm never reads it).
 *
 * (The prompt side has its own budget: the prefill scratch must end below
 * GPT2_KV_BASE, which holds for prompts up to ~700 tokens. See
 * gpt2_prefill_layout.h layout_fits().) */
static inline int gpt2_kv_budget_fits(uint32_t kv_base, uint32_t n_stream,
                                      uint32_t n_layer, uint32_t n_head,
                                      uint32_t head_dim, uint32_t t_max,
                                      uint64_t mem_bytes) {
    const uint64_t stream = gpt2_kv_stream_bytes(n_layer, n_head, head_dim, t_max);
    const uint64_t end = (uint64_t)kv_base + (uint64_t)n_stream * stream;
    const uint64_t aligned = (end + 127u) & ~(uint64_t)127u;
    return aligned + gpt2_ad_scratch_bytes(t_max, GPT2_AD_MAX_WARPS) <= mem_bytes;
}

/* --- fixed-geometry convenience wrapper (real pinned config) --------------- */
/* Base of stream S's cache in the pinned real batch (S == 0 -> GPT2_KV_BASE) at
 * a RUNTIME cache depth `t_max`. Only the model geometry (layers, heads,
 * head_dim) is fixed here: everything below a stream base is addressed through
 * the generic gpt2_kv_{k,v}_base / gpt2_kv_{chunk,elem}_offset helpers, because the
 * synthetic-small config has its own dims (2 layers, 2 heads) and its own
 * bump-allocated base and must share the same call sites. `t_max` must not
 * exceed GPT2_DECODE_T_MAX, the depth the pinned map budget is sized for. */
static inline uint32_t gpt2_kv_base_of_stream(uint32_t stream, uint32_t t_max) {
    return gpt2_kv_stream_base(GPT2_KV_BASE, stream, GPT2_DECODE_N_LAYER,
                               GPT2_KV_N_HEAD, GPT2_KV_HEAD_DIM, t_max);
}

#endif /* GPT2_DECODE_LAYOUT_H */
