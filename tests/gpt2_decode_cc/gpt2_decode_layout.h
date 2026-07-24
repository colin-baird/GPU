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
 * PINNED CACHE LAYOUT (what the Phase-2 attention kernel reads). Per layer L:
 *
 *     K cache : int8 [n_head][T_MAX][head_dim]   row-major, contiguous
 *     V cache : int8 [n_head][T_MAX][head_dim]   row-major, contiguous
 *
 * K then V, each contiguous, per layer; layers are packed back-to-back. The
 * layout is HEAD-major, then TIME, then head_dim — so appending position t is
 * writing exactly one 64-byte (head_dim) row per head. A single decode step
 * therefore scatters n_head short rows into K and n_head into V per layer.
 *
 * The real config is 12 layers x 12 heads x head_dim 64 x T_MAX 96
 * (= prompt 64 + 32 decode steps): 12 * 2 * 12 * 96 * 64 = 1,769,472 B (~1.7 MB).
 * The synthetic-small config (2 layers, 2 heads, head_dim 64) mirrors the
 * prefill synth and allocates its cache from that bench's own bump arena (below
 * the 64 MB kernel-stack region), NOT at GPT2_KV_BASE.
 * ============================================================================ */
#ifndef GPT2_DECODE_LAYOUT_H
#define GPT2_DECODE_LAYOUT_H

#include "gpt2_layout.h"   /* GPT2_MEM_BYTES, GPT2_STATIC_ASSERT */

#include <stdint.h>

/* --- decode schedule ------------------------------------------------------- */
#define GPT2_DECODE_PROMPT   64u   /* fixed study prompt length (== GPT2_SEQ_LEN) */
#define GPT2_DECODE_STEPS    32u   /* greedy-decode steps                         */
#define GPT2_DECODE_T_MAX    96u   /* prompt + steps: max cached positions        */

GPT2_STATIC_ASSERT(GPT2_DECODE_T_MAX == GPT2_DECODE_PROMPT + GPT2_DECODE_STEPS,
                   "T_MAX must be prompt + steps");

/* --- real pinned KV-cache config ------------------------------------------- */
#define GPT2_DECODE_N_LAYER  12u
#define GPT2_KV_N_HEAD       12u
#define GPT2_KV_HEAD_DIM     64u

/* One K (or V) block for one layer: [n_head][T_MAX][head_dim] int8 bytes. */
#define GPT2_KV_BLOCK_BYTES  (GPT2_KV_N_HEAD * GPT2_DECODE_T_MAX * GPT2_KV_HEAD_DIM)
/* One layer holds a K block then a V block. */
#define GPT2_KV_LAYER_STRIDE (2u * GPT2_KV_BLOCK_BYTES)
/* Whole cache (all layers). */
#define GPT2_KV_TOTAL_BYTES  (GPT2_DECODE_N_LAYER * GPT2_KV_LAYER_STRIDE)

/* Pinned cache base: 384 MiB, above the prefill scratch high-water mark and far
 * below the 512 MiB map end. 128-byte aligned. */
#define GPT2_KV_BASE         0x18000000u

GPT2_STATIC_ASSERT((GPT2_KV_BASE & 127u) == 0u,
                   "KV cache base must be 128-byte aligned");
GPT2_STATIC_ASSERT((uint64_t)GPT2_KV_BASE + GPT2_KV_TOTAL_BYTES <= GPT2_MEM_BYTES,
                   "KV cache overruns the 512 MiB map");

/* --- synthetic-small KV-cache config (mirrors the prefill synth) ------------ */
/* Same T_MAX / head_dim; fewer layers and heads. The synth cache base is a
 * runtime bump allocation in the small bench's 64 MB arena (see the bench), not
 * GPT2_KV_BASE, so only the DIMS are pinned here. */
#define GPT2_DECODE_SYN_N_LAYER  2u
#define GPT2_KV_SYN_N_HEAD       2u
#define GPT2_KV_SYN_HEAD_DIM     64u

/* --- index helpers (dual-language: gnu11 + gnu++17) ------------------------- */

/* Bytes in one K (or V) block for a given geometry. */
static inline uint32_t gpt2_kv_block_bytes(uint32_t n_head, uint32_t head_dim,
                                           uint32_t t_max) {
    return n_head * t_max * head_dim;
}

/* Bytes for one layer (K block + V block) for a given geometry. */
static inline uint32_t gpt2_kv_layer_stride(uint32_t n_head, uint32_t head_dim,
                                            uint32_t t_max) {
    return 2u * gpt2_kv_block_bytes(n_head, head_dim, t_max);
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

/* Byte offset of the (head, t) row within a K or V block (head-major, then
 * time). Adding this to a K/V block base yields the head_dim-byte row for
 * position t of that head. */
static inline uint32_t gpt2_kv_row_offset(uint32_t head, uint32_t t,
                                          uint32_t head_dim, uint32_t t_max) {
    return (head * t_max + t) * head_dim;
}

/* --- fixed-geometry convenience wrappers (real pinned config) -------------- */
/* base_of(layer): base of layer L's K block in the pinned real cache. */
static inline uint32_t gpt2_kv_base_of(uint32_t layer) {
    return gpt2_kv_k_base(GPT2_KV_BASE, layer, GPT2_KV_N_HEAD, GPT2_KV_HEAD_DIM,
                          GPT2_DECODE_T_MAX);
}
/* V-block base of layer L in the pinned real cache. */
static inline uint32_t gpt2_kv_vbase_of(uint32_t layer) {
    return gpt2_kv_v_base(GPT2_KV_BASE, layer, GPT2_KV_N_HEAD, GPT2_KV_HEAD_DIM,
                          GPT2_DECODE_T_MAX);
}
/* offset(head, t): byte offset of the (head, t) row within a real K/V block. */
static inline uint32_t gpt2_kv_offset(uint32_t head, uint32_t t) {
    return gpt2_kv_row_offset(head, t, GPT2_KV_HEAD_DIM, GPT2_DECODE_T_MAX);
}

#endif /* GPT2_DECODE_LAYOUT_H */
