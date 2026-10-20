// ============================================================================
// gpt2_prefill_layout.h — host-side DRAM scratch map for the full 12-layer
// GPT-2 prefill bench.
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
//      buffers, the int32 C accumulators, per-head Q/K/V/ctx scratch, the ln_f +
//      logits outputs, the embedding operand buffers, and two small param
//      blocks. Every region is a 128-B multiple so bases stay aligned.
//      ONE region is deliberately NOT t_pad_m-scaled: the lm_head C buffer is
//      the biggest single allocation (64 x 50304 x 4 ~= 12.9 MB) and only the
//      LAST token's logits row is ever consumed, so the lm_head launch's M is
//      capped at kLmRows (64) regardless of the prompt length and the buffer is
//      sized for that cap. At t_pad_m == 64 this equals a full t_pad_m-scaled
//      allocation; at T = 1024 the cap saves ~193 MB, which is what keeps
//      arbitrary-length prefill inside the 512 MiB map.
//
//   3. DECOMPOSED-ATTENTION scratch, sized by (t_pad_m, t_pad_n) and appended
//      AFTER every pre-existing region so no established offset moves. The
//      decomposed prefill-attention arm keeps the [T][T] score matrix in DRAM
//      by design; these are the per-head buffers it round-trips through:
//        dec_kt     int8  [HD][t_pad_n]      host-staged K^T matmul B operand
//        dec_v      int8  [t_pad_n][HD]      K-padded V operand (pad rows zero)
//        dec_scores int32 [t_pad_m][t_pad_n] S = Q.K^T
//        dec_p      int8  [t_pad_m][t_pad_n] max-scaled P (padded cols zero)
//        dec_den    int32 [t_pad_m]          per-row softmax denominators
//        dec_c2     int32 [t_pad_m][HD]      C2 = P.V (the epilog's input)
//      All are reused across heads and layers (one head in flight at a time).
//
// RUNTIME PARAMETERIZATION. The map is a RUNTIME struct built by
// make_prefill_layout(t_pad_m, t_pad_n) rather than a fixed constexpr bump
// allocation, so arbitrary-length prefill can re-size the activation region
// without touching any call site. The allocation
// ORDER and the alignment rules are unchanged, and the static_assert block at the
// bottom pins every field at (t_pad_m, t_pad_n) == (64, 128) to the offsets the
// constexpr map produced, field by field. The factory is constexpr, so those
// checks cost nothing at run time.
//
// T_padM vs T_padN: the token-row count pads to 64 (the matmul_shared SM-tile M
// contract) and the SCORE COLUMN count pads to 128 (the wspec N contract), so the
// two are separate parameters. t_pad_n does not affect any pre-existing field.
//
// ARBITRARY PROMPT LENGTH. A caller builds the map for its own prompt
// with make_prefill_layout(t_pad_m_for(T), t_pad_n_for(T)) for any
// T in [1, kMaxSeqLen] and then calls layout_fits() — the 512 MiB map is a hard
// budget (map growth is out of scope), so a length that does not fit must fail
// loudly rather than write past the end of memory. kMaxSeqLen is the position-
// embedding extent from the manifest (1024 rows of wpe), which is the model's
// own context limit; the map ends at ~353.5 MB at T = 64 and ~397.7 MB at
// T = 1024, both inside the 512 MiB.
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

// Longest prompt the model itself can position-encode: the wpe artifact holds
// GPT2_wpe_q_LEN int8 values == kMaxSeqLen rows of kC channels (1024 x 768).
constexpr uint32_t kMaxSeqLen = GPT2_wpe_q_LEN / kC;   // 1024

// ---- transposed-weight sizes (bytes, int8 [in][out]) -----------------------
constexpr uint32_t kQkvWtBytes = kC * kQkvN;      // 1,769,472
constexpr uint32_t kProjWtBytes = kC * kC;        // 589,824
constexpr uint32_t kFc1WtBytes = kC * kFF;        // 2,359,296
constexpr uint32_t kFc2WtBytes = kFF * kC;        // 2,359,296
constexpr uint32_t kLayerWtStride =
    kQkvWtBytes + kProjWtBytes + kFc1WtBytes + kFc2WtBytes;   // 7,077,888
constexpr uint32_t kLmWtBytes = kC * kVocabPad;   // 38,633,472

constexpr uint32_t kParam = 128u;   // param-block size (128-B aligned)

// Padding granularities. Token rows pad to the matmul_shared SM-tile M (64);
// score columns pad to the wspec N contract (128).
constexpr uint32_t kTPadMGran = 64u;
constexpr uint32_t kTPadNGran = 128u;
constexpr uint32_t pad_up(uint32_t v, uint32_t g) { return ((v + g - 1u) / g) * g; }
constexpr uint32_t t_pad_m_for(uint32_t t) { return pad_up(t, kTPadMGran); }
constexpr uint32_t t_pad_n_for(uint32_t t) { return pad_up(t, kTPadNGran); }

// Rows the lm_head launch may cover (see the header note). Only the last token's
// logits row is consumed, so the launch reads a WINDOW of at most this many ln_f
// rows — 16 on the narrow-M MM_MT16 build, kTPadMGran on the classic build — and
// the int32 logits buffer is sized for the cap instead of for t_pad_m.
constexpr uint32_t kLmRows = kTPadMGran;   // 64

// The whole prefill scratch map for one padded token-row count. Every field is
// an absolute DRAM byte address; the weight-region fields are t_pad_m-invariant.
struct PrefillLayout {
    uint32_t t_pad_m;                       // padded token rows the buffers hold
    uint32_t t_pad_n;                       // padded score COLUMNS (128-granular)

    // Transposed-weight region.
    uint32_t wt_base, lm_wt, wt_end;

    // Activation / scratch region (allocation order == declaration order).
    uint32_t resid_cur, resid1, post_ln, qkv_c, qkv;
    uint32_t q_head, k_head, v_head, ctx_head, ctx;
    uint32_t proj_c, attn_out, fc1_c, gelu, fc2_c, mlp_out, lnf, lm_c;
    uint32_t emb_wte, emb_wpe, attn_params, rq_params, dec_base;

    // Decomposed-attention scratch (appended after every pre-existing region).
    uint32_t dec_kt, dec_v, dec_scores, dec_p, dec_den, dec_c2, scratch_end;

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
constexpr PrefillLayout make_prefill_layout(uint32_t t_pad_m, uint32_t t_pad_n) {
    const uint32_t i16_row = t_pad_m * kC * 2u;        // int16 [T][768]
    const uint32_t i8_768 = t_pad_m * kC;              // int8  [T][768]
    const uint32_t i8_2304 = t_pad_m * kQkvN;          // int8  [T][2304]
    const uint32_t i8_3072 = t_pad_m * kFF;            // int8  [T][3072]
    const uint32_t i32_2304 = t_pad_m * kQkvN * 4u;    // int32 [T][2304]
    const uint32_t i32_768 = t_pad_m * kC * 4u;        // int32 [T][768]
    const uint32_t i32_3072 = t_pad_m * kFF * 4u;      // int32 [T][3072]
    const uint32_t i32_vocab = kLmRows * kVocabPad * 4u;   // int32 [kLmRows][50304]
    const uint32_t head = t_pad_m * kHD;               // int8  [T][64]

    PrefillLayout lo{};
    lo.t_pad_m = t_pad_m;
    lo.t_pad_n = t_pad_n;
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
    lo.dec_base = lo.rq_params + kParam;          // end of the pre-decomposed map

    // Decomposed-attention scratch. Every width below is a multiple of 128 B
    // (kHD == 64 and t_pad_n is 128-granular), so all bases stay 128-B aligned;
    // dec_den is rounded up explicitly because t_pad_m*4 is only 256 B at 64.
    lo.dec_kt = lo.dec_base;                                  // int8  [HD][t_pad_n]
    lo.dec_v = lo.dec_kt + kHD * t_pad_n;                     // int8  [t_pad_n][HD]
    lo.dec_scores = lo.dec_v + t_pad_n * kHD;                 // int32 [t_pad_m][t_pad_n]
    lo.dec_p = lo.dec_scores + t_pad_m * t_pad_n * 4u;        // int8  [t_pad_m][t_pad_n]
    lo.dec_den = lo.dec_p + t_pad_m * t_pad_n;                // int32 [t_pad_m]
    lo.dec_c2 = lo.dec_den + ((t_pad_m * 4u + 127u) & ~127u); // int32 [t_pad_m][HD]
    lo.scratch_end = lo.dec_c2 + t_pad_m * kHD * 4u;
    return lo;
}

// Does this map fit the fixed 512 MiB external memory? Arbitrary-length callers
// MUST check (the ceiling is a budget, not an approximation): map growth beyond
// 512 MiB is out of scope, so a length that does not fit is a clean failure.
constexpr bool layout_fits(const PrefillLayout& lo) {
    return lo.scratch_end <= GPT2_MEM_BYTES;
}

// ---- multi-SM weight placement ---------------------------------------------
// The same map with its transposed-weight region moved to HBM slice 1
// (GPT2_WEIGHT_SLICE_BASE, gpt2_layout.h): every activation, scratch and param
// field keeps its address (the old weight span below them simply goes unused),
// so only the weight bases differ from the unplaced chain.
constexpr PrefillLayout with_weights_in_slice1(PrefillLayout lo) {
    lo.wt_base = GPT2_WEIGHT_SLICE_BASE;
    lo.lm_wt = lo.wt_base + kNLayer * kLayerWtStride;
    lo.wt_end = lo.lm_wt + kLmWtBytes;
    return lo;
}

// External memory a map needs: the 512 MiB map, or up to the placed weight
// region's end (rounded to 1 MiB) when the weights sit in slice 1. The
// functional image commits only the pages it touches, so the gap costs nothing.
constexpr uint32_t memory_bytes_for(const PrefillLayout& lo) {
    const uint32_t placed_end = (lo.wt_end + 0xFFFFFu) & ~0xFFFFFu;
    return placed_end > GPT2_MEM_BYTES ? placed_end : GPT2_MEM_BYTES;
}
static_assert(with_weights_in_slice1(make_prefill_layout(64u, 128u)).wt_end <=
                  2u * GPT2_WEIGHT_SLICE_BASE,
              "the placed weight region must fit inside HBM slice 1");
static_assert(memory_bytes_for(make_prefill_layout(64u, 128u)) == GPT2_MEM_BYTES,
              "an unplaced map keeps the 512 MiB memory");

// The flagship (T = 64) map. Benches pinned to the 64-token prefill shape use
// this instance directly; arbitrary-length callers build their own with
// make_prefill_layout(t_pad_m_for(T), t_pad_n_for(T)).
constexpr PrefillLayout kMap =
    make_prefill_layout(t_pad_m_for(kT), t_pad_n_for(kT));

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
// dec_base is the FORMER scratch_end: the decomposed-attention regions are
// appended above it, so this one assertion proves nothing below them moved.
static_assert(kMap.dec_base - kMap.wt_end == 15597824u,
              "a pre-decomposed activation region changed size");

// Decomposed-attention scratch at (t_pad_m, t_pad_n) == (64, 128): kt 8 KB,
// v 8 KB, scores 32 KB, p 8 KB, den 128 B (padded from 256 B of int32), c2 16 KB.
static_assert(kMap.t_pad_n == 128u, "T=64 pads to 128 score columns");
static_assert(kMap.dec_kt - kMap.dec_base == 0u, "dec_kt moved");
static_assert(kMap.dec_v - kMap.dec_base == 8192u, "dec_v moved");
static_assert(kMap.dec_scores - kMap.dec_base == 16384u, "dec_scores moved");
static_assert(kMap.dec_p - kMap.dec_base == 49152u, "dec_p moved");
static_assert(kMap.dec_den - kMap.dec_base == 57344u, "dec_den moved");
static_assert(kMap.dec_c2 - kMap.dec_base == 57600u, "dec_c2 moved");
static_assert(kMap.scratch_end - kMap.dec_base == 73984u, "scratch_end moved");
static_assert((kMap.dec_c2 & 127u) == 0u, "decomposed scratch misaligned");

static_assert(kMap.layer_qkv_wt(0) == kMap.wt_base, "layer 0 qkv weight moved");
static_assert(kMap.layer_fc2_wt(11) + kFc2WtBytes == kMap.lm_wt,
              "per-layer weight stride no longer tiles the region");

static_assert(kMap.wt_end > kMap.wt_base, "weight region wraps");
static_assert(kMap.scratch_end < GPT2_MEM_BYTES,
              "gpt2 prefill scratch overruns 512 MiB");
static_assert((kMap.resid_cur & 127u) == 0u, "activation region misaligned");

// ---- arbitrary-length budget ------------------------------------------------
// The whole point of the runtime map: the model's own context ceiling must fit
// the fixed 512 MiB. Checked here so a regression in any region's width is a
// COMPILE error rather than a failed 1024-token run.
static_assert(layout_fits(make_prefill_layout(t_pad_m_for(kMaxSeqLen),
                                              t_pad_n_for(kMaxSeqLen))),
              "gpt2 prefill scratch at the wpe ceiling (T=1024) overruns 512 MiB");
static_assert(kMaxSeqLen >= kT, "the wpe extent must cover the flagship prompt");
static_assert(kLmRows >= 16u, "the narrow-M lm_head window must fit lm_c");

}  // namespace gpt2_prefill

#endif  // GPT2_PREFILL_LAYOUT_H
