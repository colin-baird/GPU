// ============================================================================
// gpt2_prefill_layout.h — host-side DRAM scratch map for the full 12-layer
// GPT-2 prefill bench (project-plans/precious-tumbling-melody.md).
//
// Host-only (C++). Two sub-regions bump-allocated ABOVE GPT2_SCRATCH_BASE (which
// itself sits above the 164 MB artifact blob; see gpt2_layout.h), all 128-B
// aligned:
//
//   1. TRANSPOSED-WEIGHTS region (all 12 layers + lm_head RESIDENT, no reload).
//      matmul_shared consumes B as plain row-major [K][N]; the artifact stores
//      each weight row-major [out][in], so the host transposes [out][in] ->
//      [in][out] into these regions once at load time (the HPS-DMA weight-prep
//      analog, not simulated traffic). ~118 MB: 12 x (qkv 1.7 + proj 0.6 +
//      fc1 2.3 + fc2 2.3 MB) + lm_head 768 x 50304 (~38.6 MB). This region is
//      INDEPENDENT of the prompt length.
//
//   2. ACTIVATION / SCRATCH region, sized by the PADDED token-row count
//      `t_pad_m`. Two int16 residual buffers (resid_cur holds the block's
//      input/output carry; resid1 holds the mid-block carry), the int8 stage
//      buffers, the int32 C accumulators (lm_head C is the biggest single
//      buffer at t_pad_m x 50304 x 4 ~= 12.9 MB at 64 rows), per-head Q/K/V/ctx
//      scratch, the ln_f + logits outputs, the embedding operand buffers, and
//      two small param blocks. Every region is a 128-B multiple so bases stay
//      aligned.
//
// RUNTIME PARAMETERIZATION (project-plans/firmly-braiding-finch.md Phase 1).
// The map is a RUNTIME struct built by make_prefill_layout(t_pad_m) rather than
// a fixed constexpr bump allocation, so arbitrary-length prefill can re-size the
// activation region without touching any call site. The allocation ORDER and the
// alignment rules are unchanged, and the static_assert block at the bottom pins
// every field at t_pad_m == 64 (== GPT2_SEQ_LEN) to the offsets the constexpr
// map produced, field by field. The factory is constexpr, so those checks cost
// nothing at run time.
// ============================================================================
#ifndef GPT2_PREFILL_LAYOUT_H
#define GPT2_PREFILL_LAYOUT_H

#include "gpt2_layout.h"     // GPT2_SCRATCH_BASE, GPT2_MEM_BYTES
#include "gpt2_manifest.h"   // GPT2_N_EMBD, GPT2_N_LAYER, GPT2_VOCAB_PAD, ...

#include <cstdint>

namespace gpt2_prefill {

// ---- model dims (from the manifest) ----------------------------------------
constexpr uint32_t kC = GPT2_N_EMBD;          // 768  (d_model)
constexpr uint32_t kQkvN = 3u * kC;           // 2304
constexpr uint32_t kFF = 4u * kC;             // 3072 (d_ff)
constexpr uint32_t kT = GPT2_SEQ_LEN;         // 64   (the flagship prompt length)
constexpr uint32_t kNLayer = GPT2_N_LAYER;    // 12
constexpr uint32_t kNHead = GPT2_N_HEAD;      // 12
constexpr uint32_t kHD = GPT2_HEAD_DIM;       // 64
constexpr uint32_t kVocabPad = GPT2_VOCAB_PAD;   // 50304
constexpr uint32_t kVocabTrue = GPT2_VOCAB_TRUE; // 50257

// ---- transposed-weight sizes (bytes, int8 [in][out]) -----------------------
constexpr uint32_t kQkvWtBytes = kC * kQkvN;      // 1,769,472
constexpr uint32_t kProjWtBytes = kC * kC;        // 589,824
constexpr uint32_t kFc1WtBytes = kC * kFF;        // 2,359,296
constexpr uint32_t kFc2WtBytes = kFF * kC;        // 2,359,296
constexpr uint32_t kLayerWtStride =
    kQkvWtBytes + kProjWtBytes + kFc1WtBytes + kFc2WtBytes;   // 7,077,888
constexpr uint32_t kLmWtBytes = kC * kVocabPad;   // 38,633,472

constexpr uint32_t kParam = 128u;   // param-block size (128-B aligned)

// The whole prefill scratch map for one padded token-row count. Every field is
// an absolute DRAM byte address; the weight-region fields are t_pad_m-invariant.
struct PrefillLayout {
    uint32_t t_pad_m;                       // padded token rows the buffers hold

    // Transposed-weight region.
    uint32_t wt_base, lm_wt, wt_end;

    // Activation / scratch region (allocation order == declaration order).
    uint32_t resid_cur, resid1, post_ln, qkv_c, qkv;
    uint32_t q_head, k_head, v_head, ctx_head, ctx;
    uint32_t proj_c, attn_out, fc1_c, gelu, fc2_c, mlp_out, lnf, lm_c;
    uint32_t emb_wte, emb_wpe, attn_params, rq_params, scratch_end;

    // Per-(layer, matrix) transposed-weight bases.
    constexpr uint32_t layer_qkv_wt(uint32_t layer) const {
        return wt_base + layer * kLayerWtStride;
    }
    constexpr uint32_t layer_proj_wt(uint32_t layer) const {
        return layer_qkv_wt(layer) + kQkvWtBytes;
    }
    constexpr uint32_t layer_fc1_wt(uint32_t layer) const {
        return layer_proj_wt(layer) + kProjWtBytes;
    }
    constexpr uint32_t layer_fc2_wt(uint32_t layer) const {
        return layer_fc1_wt(layer) + kFc1WtBytes;
    }
};

// Bump-allocate the map for `t_pad_m` padded token rows (each base = previous +
// previous size; all sizes are 128-B multiples because every width is).
constexpr PrefillLayout make_prefill_layout(uint32_t t_pad_m) {
    const uint32_t i16_row = t_pad_m * kC * 2u;        // int16 [T][768]
    const uint32_t i8_768 = t_pad_m * kC;              // int8  [T][768]
    const uint32_t i8_2304 = t_pad_m * kQkvN;          // int8  [T][2304]
    const uint32_t i8_3072 = t_pad_m * kFF;            // int8  [T][3072]
    const uint32_t i32_2304 = t_pad_m * kQkvN * 4u;    // int32 [T][2304]
    const uint32_t i32_768 = t_pad_m * kC * 4u;        // int32 [T][768]
    const uint32_t i32_3072 = t_pad_m * kFF * 4u;      // int32 [T][3072]
    const uint32_t i32_vocab = t_pad_m * kVocabPad * 4u;   // int32 [T][50304]
    const uint32_t head = t_pad_m * kHD;               // int8  [T][64]

    PrefillLayout lo{};
    lo.t_pad_m = t_pad_m;
    lo.wt_base = GPT2_SCRATCH_BASE;
    lo.lm_wt = lo.wt_base + kNLayer * kLayerWtStride;
    lo.wt_end = lo.lm_wt + kLmWtBytes;

    lo.resid_cur = lo.wt_end;                     // int16 residual carry (in/out)
    lo.resid1 = lo.resid_cur + i16_row;           // int16 mid-block carry
    lo.post_ln = lo.resid1 + i16_row;             // int8 ln1/ln2/ln_f output
    lo.qkv_c = lo.post_ln + i8_768;               // int32 qkv matmul C
    lo.qkv = lo.qkv_c + i32_2304;                 // int8 qkv
    lo.q_head = lo.qkv + i8_2304;                 // int8 [T][64]
    lo.k_head = lo.q_head + head;
    lo.v_head = lo.k_head + head;
    lo.ctx_head = lo.v_head + head;
    lo.ctx = lo.ctx_head + head;                  // int8 [T][768] assembled
    lo.proj_c = lo.ctx + i8_768;                  // int32 proj matmul C
    lo.attn_out = lo.proj_c + i32_768;            // int8
    lo.fc1_c = lo.attn_out + i8_768;              // int32 fc1 matmul C
    lo.gelu = lo.fc1_c + i32_3072;                // int8 [T][3072]
    lo.fc2_c = lo.gelu + i8_3072;                 // int32 fc2 matmul C
    lo.mlp_out = lo.fc2_c + i32_768;              // int8
    lo.lnf = lo.mlp_out + i8_768;                 // int8 ln_f output
    lo.lm_c = lo.lnf + i8_768;                    // int32 logits [T][50304]
    lo.emb_wte = lo.lm_c + i32_vocab;             // int16 gathered wte rows
    lo.emb_wpe = lo.emb_wte + i16_row;            // int8 gathered wpe rows
    lo.attn_params = lo.emb_wpe + i8_768;         // attention param block
    lo.rq_params = lo.attn_params + kParam;       // requant param block
    lo.scratch_end = lo.rq_params + kParam;
    return lo;
}

// The flagship (T = 64) map. Benches pinned to the 64-token prefill shape use
// this instance directly; arbitrary-length callers build their own with
// make_prefill_layout(t_pad_m).
constexpr PrefillLayout kMap = make_prefill_layout(kT);

// ---- T = 64 offset lock -----------------------------------------------------
// Field-by-field proof that the runtime factory reproduces the pre-runtime
// constexpr bump allocation EXACTLY at the flagship shape. Offsets are stated
// relative to the activation-region base (wt_end) because the weight region's
// absolute address depends on the artifact blob size.
static_assert(kMap.wt_base == GPT2_SCRATCH_BASE, "weight region moved");
static_assert(kMap.lm_wt == GPT2_SCRATCH_BASE + 12u * 7077888u, "lm_head weight moved");
static_assert(kMap.wt_end == kMap.lm_wt + 38633472u, "weight region resized");

static_assert(kMap.resid_cur - kMap.wt_end == 0u, "resid_cur moved");
static_assert(kMap.resid1 - kMap.wt_end == 98304u, "resid1 moved");
static_assert(kMap.post_ln - kMap.wt_end == 196608u, "post_ln moved");
static_assert(kMap.qkv_c - kMap.wt_end == 245760u, "qkv_c moved");
static_assert(kMap.qkv - kMap.wt_end == 835584u, "qkv moved");
static_assert(kMap.q_head - kMap.wt_end == 983040u, "q_head moved");
static_assert(kMap.k_head - kMap.wt_end == 987136u, "k_head moved");
static_assert(kMap.v_head - kMap.wt_end == 991232u, "v_head moved");
static_assert(kMap.ctx_head - kMap.wt_end == 995328u, "ctx_head moved");
static_assert(kMap.ctx - kMap.wt_end == 999424u, "ctx moved");
static_assert(kMap.proj_c - kMap.wt_end == 1048576u, "proj_c moved");
static_assert(kMap.attn_out - kMap.wt_end == 1245184u, "attn_out moved");
static_assert(kMap.fc1_c - kMap.wt_end == 1294336u, "fc1_c moved");
static_assert(kMap.gelu - kMap.wt_end == 2080768u, "gelu moved");
static_assert(kMap.fc2_c - kMap.wt_end == 2277376u, "fc2_c moved");
static_assert(kMap.mlp_out - kMap.wt_end == 2473984u, "mlp_out moved");
static_assert(kMap.lnf - kMap.wt_end == 2523136u, "lnf moved");
static_assert(kMap.lm_c - kMap.wt_end == 2572288u, "lm_c moved");
static_assert(kMap.emb_wte - kMap.wt_end == 15450112u, "emb_wte moved");
static_assert(kMap.emb_wpe - kMap.wt_end == 15548416u, "emb_wpe moved");
static_assert(kMap.attn_params - kMap.wt_end == 15597568u, "attn_params moved");
static_assert(kMap.rq_params - kMap.wt_end == 15597696u, "rq_params moved");
static_assert(kMap.scratch_end - kMap.wt_end == 15597824u, "scratch_end moved");

static_assert(kMap.layer_qkv_wt(0) == kMap.wt_base, "layer 0 qkv weight moved");
static_assert(kMap.layer_fc2_wt(11) + kFc2WtBytes == kMap.lm_wt,
              "per-layer weight stride no longer tiles the region");

static_assert(kMap.wt_end > kMap.wt_base, "weight region wraps");
static_assert(kMap.scratch_end < GPT2_MEM_BYTES,
              "gpt2 prefill scratch overruns 512 MiB");
static_assert((kMap.resid_cur & 127u) == 0u, "activation region misaligned");

}  // namespace gpt2_prefill

#endif  // GPT2_PREFILL_LAYOUT_H
