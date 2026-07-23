// ============================================================================
// gpt2_block_layout.h — block-local DRAM scratch map for the gpt2_block_cc
// end-to-end bench (Phase 3 of project-plans/precious-tumbling-melody.md).
//
// Host-only (C++): the kernels receive raw base pointers as launch args, so this
// header just names the scratch regions the bench bump-allocates ABOVE
// GPT2_SCRATCH_BASE (which itself sits above the 164 MB artifact blob; see
// tests/gpt2_prefill_cc/gpt2_layout.h). Two region groups:
//
//   1. TILED (transposed) WEIGHTS. matmul_shared consumes B as plain row-major
//      INT8 [K][N]; the artifact stores each weight row-major [out][in], so the
//      bench transposes [out][in] -> [in][out] into these regions at load time
//      (this is NOT pack_weight_tiles: matmul_shared stages arbitrary 16x16
//      sub-tiles out of a row-major source itself, so no 256-B tiling is needed
//      -- see matmul_shared_cc_bench.cpp / mm_stage_b).
//
//   2. PER-STAGE ACTIVATIONS. Each launch's output buffer (round-tripped through
//      DRAM to the next launch), plus per-head Q/K/V/ctx scratch and the two
//      small param blocks. Every region is a multiple of 128 B (a cache line) so
//      every base stays 128-B aligned.
//
// Total scratch ~9.5 MB, comfortably within the 256 MiB map (GPT2_SCRATCH_BASE
// ~= 231 MB, leaving ~27 MB headroom).
// ============================================================================
#ifndef GPT2_BLOCK_LAYOUT_H
#define GPT2_BLOCK_LAYOUT_H

#include "gpt2_layout.h"   // GPT2_SCRATCH_BASE (from tests/gpt2_prefill_cc)
#include <cstdint>

namespace gpt2_block {

// Sizes (bytes) — all multiples of 128.
constexpr uint32_t kBytesI16Row = 64u * 768u * 2u;     // 98,304  int16 [64][768]
constexpr uint32_t kBytesI8_768 = 64u * 768u;          // 49,152  int8  [64][768]
constexpr uint32_t kBytesI8_2304 = 64u * 2304u;        // 147,456 int8  [64][2304]
constexpr uint32_t kBytesI8_3072 = 64u * 3072u;        // 196,608 int8  [64][3072]
constexpr uint32_t kBytesI32_768 = 64u * 768u * 4u;    // 196,608 int32 [64][768]
constexpr uint32_t kBytesI32_2304 = 64u * 2304u * 4u;  // 589,824 int32 [64][2304]
constexpr uint32_t kBytesI32_3072 = 64u * 3072u * 4u;  // 786,432 int32 [64][3072]
constexpr uint32_t kBytesHead = 64u * 64u;             // 4,096   int8  [64][64]
constexpr uint32_t kBytesParam = 128u;

// Weight-transpose regions (int8 row-major [in][out]).
constexpr uint32_t kQkvWtBytes = 768u * 2304u;   // 1,769,472
constexpr uint32_t kProjWtBytes = 768u * 768u;   // 589,824
constexpr uint32_t kFc1WtBytes = 768u * 3072u;   // 2,359,296
constexpr uint32_t kFc2WtBytes = 3072u * 768u;   // 2,359,296

// Bump-allocated bases (each = previous base + previous size; sizes are 128-B
// multiples so alignment is preserved from the 128-B-aligned GPT2_SCRATCH_BASE).
constexpr uint32_t kQkvWt = GPT2_SCRATCH_BASE;
constexpr uint32_t kProjWt = kQkvWt + kQkvWtBytes;
constexpr uint32_t kFc1Wt = kProjWt + kProjWtBytes;
constexpr uint32_t kFc2Wt = kFc1Wt + kFc1WtBytes;

constexpr uint32_t kH0Resid = kFc2Wt + kFc2WtBytes;    // int16 input (h0.resid)
constexpr uint32_t kPostLn1 = kH0Resid + kBytesI16Row; // int8
constexpr uint32_t kQkvC = kPostLn1 + kBytesI8_768;    // int32 raw qkv matmul C
constexpr uint32_t kQkv = kQkvC + kBytesI32_2304;      // int8 qkv
constexpr uint32_t kQHead = kQkv + kBytesI8_2304;      // int8 [64][64]
constexpr uint32_t kKHead = kQHead + kBytesHead;
constexpr uint32_t kVHead = kKHead + kBytesHead;
constexpr uint32_t kCtxHead = kVHead + kBytesHead;
constexpr uint32_t kCtx = kCtxHead + kBytesHead;       // int8 [64][768] assembled
constexpr uint32_t kProjC = kCtx + kBytesI8_768;       // int32 raw proj matmul C
constexpr uint32_t kAttnOut = kProjC + kBytesI32_768;  // int8
constexpr uint32_t kResid1 = kAttnOut + kBytesI8_768;  // int16
constexpr uint32_t kPostLn2 = kResid1 + kBytesI16Row;  // int8
constexpr uint32_t kFc1C = kPostLn2 + kBytesI8_768;    // int32 raw fc1 matmul C
constexpr uint32_t kGelu = kFc1C + kBytesI32_3072;     // int8 [64][3072]
constexpr uint32_t kFc2C = kGelu + kBytesI8_3072;      // int32 raw fc2 matmul C
constexpr uint32_t kMlpOut = kFc2C + kBytesI32_768;    // int8
constexpr uint32_t kResid2 = kMlpOut + kBytesI8_768;   // int16 (block output)
constexpr uint32_t kAttnParams = kResid2 + kBytesI16Row;
constexpr uint32_t kRqParams = kAttnParams + kBytesParam;
constexpr uint32_t kScratchEnd = kRqParams + kBytesParam;

static_assert(kScratchEnd < GPT2_MEM_BYTES, "gpt2_block scratch overruns 256 MiB");

}  // namespace gpt2_block

#endif  // GPT2_BLOCK_LAYOUT_H
