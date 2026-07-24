// ============================================================================
// gpt2_prefill_layout.h — host-side DRAM scratch map for the Phase-4 full
// 12-layer GPT-2 prefill bench (project-plans/precious-tumbling-melody.md).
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
//      fc1 2.3 + fc2 2.3 MB) + lm_head 768 x 50304 (~38.6 MB).
//
//   2. ACTIVATION / SCRATCH region. Two int16 residual buffers (resid_cur holds
//      the block's input/output carry; resid1 holds the mid-block carry), the
//      int8 stage buffers, the int32 C accumulators (lm_head C is the biggest
//      single buffer at 64 x 50304 x 4 ~= 12.9 MB), per-head Q/K/V/ctx scratch,
//      the ln_f + logits outputs, the embedding operand buffers, and two small
//      param blocks. Every region is a 128-B multiple so bases stay aligned.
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
constexpr uint32_t kT = GPT2_SEQ_LEN;         // 64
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

// Transposed-weight region base + per-(layer,matrix) bases.
constexpr uint32_t kWtBase = GPT2_SCRATCH_BASE;
constexpr uint32_t layer_qkv_wt(uint32_t L) { return kWtBase + L * kLayerWtStride; }
constexpr uint32_t layer_proj_wt(uint32_t L) { return layer_qkv_wt(L) + kQkvWtBytes; }
constexpr uint32_t layer_fc1_wt(uint32_t L) { return layer_proj_wt(L) + kProjWtBytes; }
constexpr uint32_t layer_fc2_wt(uint32_t L) { return layer_fc1_wt(L) + kFc1WtBytes; }
constexpr uint32_t kLmWt = kWtBase + kNLayer * kLayerWtStride;
constexpr uint32_t kWtEnd = kLmWt + kLmWtBytes;

// ---- activation / scratch region -------------------------------------------
constexpr uint32_t kI16Row = kT * kC * 2u;        // 98,304  int16 [64][768]
constexpr uint32_t kI8_768 = kT * kC;             // 49,152  int8  [64][768]
constexpr uint32_t kI8_2304 = kT * kQkvN;         // 147,456 int8  [64][2304]
constexpr uint32_t kI8_3072 = kT * kFF;           // 196,608 int8  [64][3072]
constexpr uint32_t kI32_2304 = kT * kQkvN * 4u;   // 589,824 int32 [64][2304]
constexpr uint32_t kI32_768 = kT * kC * 4u;       // 196,608 int32 [64][768]
constexpr uint32_t kI32_3072 = kT * kFF * 4u;     // 786,432 int32 [64][3072]
constexpr uint32_t kI32_Vocab = kT * kVocabPad * 4u;  // 12,877,824 int32 [64][50304]
constexpr uint32_t kHead = kT * kHD;              // 4,096   int8  [64][64]
constexpr uint32_t kParam = 128u;

// Bump-allocate (each base = previous + previous size; all sizes 128-B multiples).
constexpr uint32_t kResidCur = kWtEnd;                 // int16 residual carry (in/out)
constexpr uint32_t kResid1 = kResidCur + kI16Row;      // int16 mid-block carry
constexpr uint32_t kPostLn = kResid1 + kI16Row;        // int8 ln1/ln2/ln_f output
constexpr uint32_t kQkvC = kPostLn + kI8_768;          // int32 qkv matmul C
constexpr uint32_t kQkv = kQkvC + kI32_2304;           // int8 qkv
constexpr uint32_t kQHead = kQkv + kI8_2304;           // int8 [64][64]
constexpr uint32_t kKHead = kQHead + kHead;
constexpr uint32_t kVHead = kKHead + kHead;
constexpr uint32_t kCtxHead = kVHead + kHead;
constexpr uint32_t kCtx = kCtxHead + kHead;            // int8 [64][768] assembled
constexpr uint32_t kProjC = kCtx + kI8_768;            // int32 proj matmul C
constexpr uint32_t kAttnOut = kProjC + kI32_768;       // int8
constexpr uint32_t kFc1C = kAttnOut + kI8_768;         // int32 fc1 matmul C
constexpr uint32_t kGelu = kFc1C + kI32_3072;          // int8 [64][3072]
constexpr uint32_t kFc2C = kGelu + kI8_3072;           // int32 fc2 matmul C
constexpr uint32_t kMlpOut = kFc2C + kI32_768;         // int8
constexpr uint32_t kLnf = kMlpOut + kI8_768;           // int8 ln_f output
constexpr uint32_t kLmC = kLnf + kI8_768;              // int32 logits [64][50304]
constexpr uint32_t kEmbWte = kLmC + kI32_Vocab;        // int16 gathered wte rows
constexpr uint32_t kEmbWpe = kEmbWte + kI16Row;        // int8 gathered wpe rows
constexpr uint32_t kAttnParams = kEmbWpe + kI8_768;    // attention param block
constexpr uint32_t kRqParams = kAttnParams + kParam;   // requant param block
constexpr uint32_t kScratchEnd = kRqParams + kParam;

static_assert(kWtEnd > kWtBase, "weight region wraps");
static_assert(kScratchEnd < GPT2_MEM_BYTES, "gpt2 prefill scratch overruns 512 MiB");
static_assert((kResidCur & 127u) == 0u, "activation region misaligned");

}  // namespace gpt2_prefill

#endif  // GPT2_PREFILL_LAYOUT_H
