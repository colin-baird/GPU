// ============================================================================
// gpt2_decode_batch.h — the BATCHED LOCKSTEP decode-step launch routine for the
// GPT-2 autoregressive-decode benches. run_decode_step_batched() advances B
// independent token streams by one position each, in one pass of the same
// fine-grained host launch chain the single-stream routine drives
// (gpt2_decode_step.h, which DELEGATES here at B=1 so the two cannot drift).
//
// WHY THIS EXISTS. On the narrow-M matmul path every decode matmul already
// computes 16 A rows and discards 15: the five per-step matmul launches (four projections + lm_head)
// cost the same cycles and stream the same ~124 MB of weights for B=1 as for
// B=16. Making rows 0..B-1 of the existing M-padded A-staging buffers real —
// one stream's activation per row — buys B tokens per step for the matmul cost
// of one. That is the whole lever; it needs no new hardware, no new kernel
// source, and no new DRAM.
//
// LOCKSTEP ASSUMPTION (the v1 contract). All B streams sit at the SAME cache
// position: one t_prev / t_cur pair drives the whole batch. Consequences the
// implementation relies on:
//   * `attn_params` / `rq_params` stay SINGLE SHARED blocks — their contents are
//     per-LAYER constants, identical across streams under lockstep. (This is
//     the one place continuous/ragged batching would break, which is why
//     continuous/ragged batching is out of scope.)
//   * `attention_decode` takes one T_cur for every stream, so neither attention
//     arm needs a per-stream length. The LOOPED arm is B sequential launches,
//     one per stream, of the unmodified single-stream kernel; the
//     BATCHED arm is ONE launch of the AD_BATCHED build covering the flattened
//     (head, stream) work space. See BatchElfs for the A/B selection.
//
// STREAM INDEPENDENCE (the correctness property, and the whole correctness
// gate). Every stream computes batch-1 semantics over shared weights; there is
// NO cross-stream math anywhere in this routine. Stream s reads and writes only
// row s of every staging buffer and only its own KV-cache copy, so a batched
// run's stream s must be bit-identical to a batch-1 run of the same prompt.
//
// ROW ADDRESSING. Every DecodeBufs field is already backed by a 64-row buffer in
// both real (gpt2_prefill_layout.h regions at kT = 64) and synthetic mode, and
// every one of them is dense row-major with pitch == its natural width. So
// stream s's row in ANY buffer is simply `base + s * width * elem_bytes` — no
// new allocation, no new region, no pitch table.
//
// PAD-ROW INVARIANT. The matmul A-staging buffers are M-padded (64 rows for the
// classic build, of which the narrow-M build reads 16). Rows B..63 are zeroed ONCE
// at init by the caller and neither the elementwise kernels nor the fused
// projections touch them — the elementwise loops guard `row < rows` with the
// launch-supplied rows == B, and the fused epilogs store only arg3's live rows
// (== B). Pad rows are
// therefore a CYCLE concern, not a correctness one: each matmul output row is
// independent, so anything left in A rows >= B pollutes only C rows >= B, which
// nobody reads.
//
// KV CACHE. Streams get contiguous copies of the single-stream per-layer map
// (gpt2_decode_layout.h § STREAM-MAJOR EXTENSION), which is TILE-MAJOR within a
// head ([t_tile][d_tile][16t][16d], §2.2-swizzled). Bases come from the GENERIC
// gpt2_kv_stream_base(...) helper driven by DecodeModel's geometry fields plus
// layers.size(), NOT the fixed real-config wrappers — the synthetic-small config
// has its own dims (2 layers, 2 heads) and its own bump-allocated base.
//
// SIDE-EFFECT CONTRACT. run_decode_step_batched is a pure function of
// (fed_tokens, t_prev, t_cur) over a fixed buffer/weight/cache set. Its effects
// are exactly:
//   (1) overwrites rows 0..B-1 of the decode scratch/staging buffers,
//   (2) appends each stream's fed-token K/V at cache position t_prev, all layers,
//   (3) writes stream s's next-token int32 logits into bufs.lmC row s,
//   (4) accumulates cycle-class counts into `agg`,
// and it RETURNS the B argmax token ids over the true vocab (the next fed
// tokens). A caller loops it by feeding the returned ids back with t_prev/t_cur
// incremented. A launch failure sets gpt2_chain::g_failed — the routine does NOT
// early-return (so the launch sequence is identical whether or not a stage
// fails) and the caller MUST check the flag before trusting the returned ids.
//
// The optional `gate` callback fires ONCE PER STREAM PER STAGE with the stream
// index, a golden key ("blk3.qkv", "h0.resid", "ln_f", "logits_i32", ...), the
// device base of THAT STREAM's row, its element count, and element size in
// bytes. The keys are exactly the single-stream keys — the decode benches match
// on them.
//
// Header-only, C++17. Names live in namespace gpt2_decode_batch. Requires the
// prefill chain (gpt2_prefill_chain.h) for do_launch/LayerRT/Agg/Cls.
// ============================================================================
#ifndef GPT2_DECODE_BATCH_H
#define GPT2_DECODE_BATCH_H

#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"

#include "attention_decode_params.h"
#include "gpt2_decode_layout.h"
#include "gpt2_prefill_chain.h"
#include "gpu_memory_map.h"
#include "requant_epilog_params.h"

#include <array>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

// ---- shared decode-bench ELF fallbacks --------------------------------------
// CMake target_compile_definitions supply the real paths, so these #ifndef
// defaults only fire in a standalone compile. They live here — the one header
// every decode bench pulls in, directly or through gpt2_decode_step.h — rather
// than being restated per bench: four benches repeating the same seventeen
// blocks is exactly the kind of list that drifts one entry at a time. Bench-
// specific ELFs (the batched-attention builds, the B-row row-count sets) stay in
// the bench that uses them. The matmul ELF macros + arm selection come from
// gpt2_prefill_chain.h.
#ifndef LAYERNORM_FULL_ELF
#define LAYERNORM_FULL_ELF "layernorm_full_cc_kernel.elf"
#endif
#ifndef ATTENTION_HEAD_ELF
#define ATTENTION_HEAD_ELF "attention_head_cc_kernel.elf"
#endif
#ifndef REQUANT_PLAIN_ELF
#define REQUANT_PLAIN_ELF "requant_epilog_plain_cc_kernel.elf"
#endif
#ifndef REQUANT_GELU_ELF
#define REQUANT_GELU_ELF "requant_epilog_gelu_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_ELF
#define RESID_ADD16_ELF "resid_add16_cc_kernel.elf"
#endif
#ifndef LAYERNORM_SPLIT_ELF
#define LAYERNORM_SPLIT_ELF "layernorm_split_cc_kernel.elf"
#endif
// The decode attention kernel (the elementwise stages reuse the block-stage ELFs
// above at any row count -- the count is a launch argument).
#ifndef ATTENTION_DECODE_ELF
#define ATTENTION_DECODE_ELF "attention_decode_cc_kernel.elf"
#endif
// Synthetic-small (d_model=128 / d_ff=512) re-dimensioned variants.
#ifndef LAYERNORM_FULL_SYNTH_ELF
#define LAYERNORM_FULL_SYNTH_ELF "layernorm_full_synth_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_SYNTH_ELF
#define RESID_ADD16_SYNTH_ELF "resid_add16_synth_cc_kernel.elf"
#endif
#ifndef LAYERNORM_SPLIT_SYNTH_ELF
#define LAYERNORM_SPLIT_SYNTH_ELF "layernorm_split_synth_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_SYNTH_ELF
#define ATTENTION_DECODE_SYNTH_ELF "attention_decode_synth_cc_kernel.elf"
#endif
// Tensor decode-attention arm (M-padded per-(head, stream) TMMA form).
#ifndef ATTENTION_DECODE_TENSOR_ELF
#define ATTENTION_DECODE_TENSOR_ELF "attention_decode_tensor_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_TENSOR_SYNTH_ELF
#define ATTENTION_DECODE_TENSOR_SYNTH_ELF "attention_decode_tensor_synth_cc_kernel.elf"
#endif
#ifndef SFU_IMAGE_PATH
#define SFU_IMAGE_PATH "sfu_gpt2_image.bin"
#endif
#ifndef GPT2_ARTIFACTS_DIR
#define GPT2_ARTIFACTS_DIR ""
#endif

namespace gpt2_decode_batch {

using namespace gpu_sim;
using gpt2_chain::Agg;
using gpt2_chain::Cls;
using gpt2_chain::do_launch;
using gpt2_chain::g_failed;
using gpt2_chain::LayerRT;
using gpt2_chain::Options;

// Matmul A-padding. The A/C staging buffers stay 64 rows (== GPT-2 prefill T;
// classic matmul_shared tiles M over that fixed grid). The narrow-M launch path
// pads M to 16 instead — same buffers, rows 0..15 read, rows 0..B-1 live —
// cutting the padded-row array time ~3.7x per shape (all decode N are % 128,
// the narrow-M 128-column tile; all K are % 64). Both narrow-M builds share
// that 16x128 tile geometry, so ONE padding constant serves them.
constexpr uint32_t kMPad = 64u;
constexpr uint32_t kMPadNarrow = 16u;

// B = 16 is the batched-decode design point precisely BECAUSE it fills the
// narrow-M tile exactly: the tile computes kMPadNarrow rows regardless, so
// streams beyond that row count would need the wider M=32/64 builds and stop
// being free. The two constants live in different headers (the stream cap is
// dual-language, the tile row count is host C++), so couple them here.
static_assert(GPT2_DECODE_MAX_STREAMS <= kMPadNarrow,
              "GPT2_DECODE_MAX_STREAMS must fit the narrow-M A-tile row count "
              "(kMPadNarrow); a larger batch needs the M=32/64 matmul builds");

// The score/P scratch region is sized for GPT2_AD_MAX_GWARPS rows (dual-language
// macros, so they cannot name the simulator's own constants); the kernel indexes
// it by the SM-global warp index, so it must cover every gwarp the runtime's
// stack reservation admits -- crt0's arena guard is what bounds the index.
static_assert(GPT2_AD_MAX_WARPS >= MAX_WARPS,
              "the attention_decode score/P scratch must hold one row per resident warp");
static_assert(GPT2_AD_MAX_GWARPS >= GPU_STACK_GWARP_BLOCKS,
              "the attention_decode score/P scratch must hold one row per reserved gwarp");

// ---- buffers (reused prefill scratch) ---------------------------------------
// All fields are 64-row buffers, dense row-major with pitch == the natural width
// noted below. Rows 0..B-1 are the live per-stream activations; rows B..63 are
// zeroed once at init and never written (see PAD-ROW INVARIANT above).
struct DecodeBufs {
    uint32_t emb_wte, emb_wpe;   // embedding operands: int16 [C] / int8 [C] per row
    uint32_t resid_cur, resid1;  // int16 residual carries (pitch C)
    uint32_t post_ln;            // int8 [64][C] LN staging (qkv/fc1/lm_head A)
    uint32_t qkvC;               // int32 [64][QKV_N] qkv matmul C
    uint32_t qkv;                // int8 [64][QKV_N] qkv rows (Q|K|V)
    uint32_t ctx;                // int8 [64][C] ctx staging (proj A; attn output)
    uint32_t projC;              // int32 [64][C] proj matmul C
    uint32_t attn_out;           // int8 [64][C] proj requant rows
    uint32_t fc1C;               // int32 [64][FF] fc1 matmul C
    uint32_t gelu;               // int8 [64][FF] gelu staging (fc2 A)
    uint32_t fc2C;               // int32 [64][C] fc2 matmul C
    uint32_t mlp_out;            // int8 [64][C] fc2 requant rows
    uint32_t lnf;                // int8 [64][C] ln_f staging (lm_head A)
    uint32_t lmC;                // int32 [64][VOCAB_PAD] lm_head C (logits per row)
    uint32_t attn_params, rq_params;  // SHARED across streams (lockstep, see above)
};

// ---- model-level constants (manifest-resolved by the caller) -----------------
// The layer count is deliberately NOT a field: it is layers.size(), which is
// unambiguous in both the real (12) and synthetic (2) configs and cannot drift
// from the per-layer constant table the same call already carries.
struct DecodeModel {
    uint32_t AB;                 // artifact base (DRAM)
    uint32_t wte_q_off, wpe_q_off;   // int8 embedding tables (byte offsets)
    int32_t  emb_m16_1, emb_m16_2;   // resid_add16 embedding multipliers
    uint32_t emb_s16;
    uint32_t lm_wt;              // transposed lm_head weight base [C][VOCAB_PAD]
    uint32_t lnf_mln, lnf_bq, lnf_s, lnf_eps;   // ln_f constants (DRAM bases/scalars)
    uint32_t C, QKV_N, FF, vocab_pad, vocab_true, n_head, hd, t_max;
    uint32_t kv_base;           // pinned KV cache base of STREAM 0
    // attention_decode's per-warp score/P DRAM scratch (runtime KV depth).
    // `ad_scratch` is the region base -- SM-global warp g's score row is
    // ad_scratch + g*ad_row_stride and its P row
    // ad_scratch + (GPT2_AD_MAX_GWARPS + g)*ad_row_stride. Sized/placed by the
    // caller through gpt2_ad_scratch_base / gpt2_ad_row_stride so one helper pair
    // serves the pinned real map and the synth bump arena alike.
    uint32_t ad_scratch, ad_row_stride;
};

// ---- ELF bundles -------------------------------------------------------------
// The four elementwise kernel builds. Their ROW COUNT is a runtime launch
// value, so one set covers every B — only the WIDTH still picks a build.
// requant needs no width variant either: its
// column count is a runtime kernel arg, so the real-width ELFs serve the
// synthetic width too.
struct RowElfs {
    std::string ln;        // layernorm_full
    std::string rq_plain;  // requant_epilog_plain
    std::string rq_gelu;   // requant_epilog_gelu
    std::string resid;     // resid_add16 (also drives the embedding add)
    // layernorm_full's LN_SPLIT build: every warp of every SM on every row,
    // the faster form up to kLnSplitMaxRows rows. Empty -> `ln` at every B.
    std::string ln_split;
};

// Row counts up to which the LayerNorm stages take the split-row build. Its
// rows run one after another, each a chain of two SM-wide reductions, while
// the row-per-warp build runs rows in parallel across the warp grid, so the
// split wins at one and two rows and loses from four (the layernorm_full_cc
// bench's split/row-per-warp pair; numbers in resources/project_status.md).
constexpr uint32_t kLnSplitMaxRows = 2u;

// The narrow-M matmul slot and its fused-epilog builds, all of one shape: the
// warp-specialized matmul_narrow.c build or the data-parallel MM_MT16 build,
// as gpt2_prefill_chain.h matmul_elfs() resolves the backend. `fused_*` empty
// -> the projections drain raw int32 and the one-row requant / GELU /
// residual launches follow them.
struct NarrowElfs {
    std::string mm;
    std::string fused_plain;   // MM_FUSE=1: qkv requant
    std::string fused_gelu;    // MM_FUSE=2: fc1 GELU chain
    std::string fused_resid;   // MM_FUSE=3: proj / fc2 requant + residual add
    bool has_fused() const {
        return !fused_plain.empty() && !fused_gelu.empty() && !fused_resid.empty();
    }
};
inline NarrowElfs narrow_elfs(const Options& opt) {
    const gpt2_chain::MatmulElfs mm = gpt2_chain::matmul_elfs(opt);
    return {mm.narrow, mm.narrow_fused_plain, mm.narrow_fused_gelu, mm.narrow_fused_resid};
}

// True iff a decode step launches its projections on the narrow-M shape.
inline bool decode_uses_narrow(const NarrowElfs& n, const Options& opt) {
    return !n.mm.empty() && opt.num_warps >= 4u;
}
// True iff a decode step fuses the projections' epilogs into them. The int8
// projection deltas are then never stored, so the per-layer "attn_out" and
// "mlp_out" stage gates do not fire (kDecodeGatesPerLayerFused below).
inline bool decode_fuses_epilogs(const NarrowElfs& n, const Options& opt) {
    return decode_uses_narrow(n, opt) && n.has_fused() && gpt2_chain::fuse_epilogs_enabled();
}
// Stage gates a decode step fires per layer and stream: post_ln1, qkv, ctx,
// attn_out, resid1, post_ln2, gelu, mlp_out, resid2 -- less the two deltas
// when the epilogs are fused.
constexpr uint32_t kDecodeGatesPerLayer = 9u;
constexpr uint32_t kDecodeGatesPerLayerFused = 7u;

// The ELF set for a batched decode step: the B-invariant matmul / attention
// builds plus a row-count-keyed table of elementwise sets. Row counts are a
// BUILD-TIME choice (one ELF per count), so an unbuilt B is a harness
// configuration error, never a silent fallback to a differently-shaped kernel.
struct BatchElfs {
    std::string matmul;         // matmul_shared (classic, M padded to 64; fallback)
    NarrowElfs matmul_narrow;   // the NARROW-M builds the caller resolved
                                // (narrow_elfs()): 4-warp launches, M padded
                                // to 16. Empty `mm` -> classic `matmul` path.
    std::string attn_decode;  // attention_decode (all heads, one layer, one stream)
    // ATTENTION ARM. The looped arm above issues B sequential per-stream
    // launches; the AD_BATCHED build
    // covers all heads x all streams in ONE launch over a flattened (head,
    // stream) work space. Outputs are bit-identical by construction — the
    // per-(head, stream) math is the same source — so the two are an A/B pair,
    // selected explicitly (mirroring gpt2_prefill_chain.h's matmul_elfs() arms).
    // Empty ELF or batched_attn == false -> the looped arm.
    std::string attn_decode_batched;
    bool batched_attn = false;
    // TENSOR ARM. Same one-launch flattened (head, stream) sweep as the
    // batched arm, with both matmuls on TMMA in M-padded per-(head, stream)
    // form, streaming the Kt mirror for S = q.Kt. Bit-identical by
    // construction (TMMA reassociates an exact integer sum), so it is an A/B
    // partner of the other two arms, NOT a new golden. It is THE DEFAULT: the
    // crossover sweep found none -- the arm wins at every measured T_cur
    // (1..512) and warp count (1/2/4/8) at
    // both B = 1 and B = 16, its footprint is flat in T, and its only structural
    // requirement (the Kt mirror) is always present. Selection keys on T, not B
    // (the 16x M-padding waste is batch-independent); with no crossover the rule
    // reduces to "on unless forced off" -- see use_tensor_attention() in
    // gpt2_decode_batch_cc_bench.cpp.
    std::string attn_decode_tensor;
    bool tensor_attn = false;
    RowElfs elementwise;   // B-invariant: the row count is a launch argument

    // True iff the tensor attention arm is both selected and available. Checked
    // FIRST -- it supersedes the batched arm when forced.
    bool use_tensor_attn() const { return tensor_attn && !attn_decode_tensor.empty(); }
    // True iff the batched attention arm is both selected and available.
    bool use_batched_attn() const {
        return !use_tensor_attn() && batched_attn && !attn_decode_batched.empty();
    }
};

// gate(stream, key, device_base_of_that_stream_row, element_count, element_bytes)
//   element_bytes: 1 = int8, 2 = int16, 4 = int32.
using BatchStageGate = std::function<void(uint32_t stream, const std::string& key,
                                          uint32_t base, uint32_t count, int elem_bytes)>;

// ---- one stream's decode trace ----------------------------------------------
// One entry per produced token: the full int32 logits row over the TRUE vocab
// and its argmax. Device runs and host goldens produce the same shape, which is
// what makes every cross-check (batched-vs-solo, arm-vs-arm, device-vs-golden) a
// plain element compare.
struct StreamTrace {
    std::vector<uint32_t> ids;
    std::vector<std::vector<int32_t>> logits;
};

// Append one stream's fed-token K and V (from its just-computed int8 qkv row)
// into that stream's KV cache at position `t` for one layer. The qkv row is
// [Q(C)|K(C)|V(C)]; head h's K at cols C+64h, V at cols 2C+64h. `kv_base` is the
// STREAM's cache base (gpt2_kv_stream_base), not the batch base.
//
// TILE-MAJOR APPEND: position t of one head is not a contiguous head_dim row
// — it is head_dim/16 chunks of 16 bytes, one per d-tile, at stride 256
// within the head's tile run, each landing on the §2.2-swizzled row of its
// tile. Same byte count, four short runs instead of one.
inline void append_kv_row(FlatMemory& mem, uint32_t qkv_row, uint32_t kv_base,
                          uint32_t layer, uint32_t t, uint32_t n_head,
                          uint32_t head_dim, uint32_t C, uint32_t t_max) {
    const uint32_t kbase = gpt2_kv_k_base(kv_base, layer, n_head, head_dim, t_max);
    const uint32_t vbase = gpt2_kv_v_base(kv_base, layer, n_head, head_dim, t_max);
    const uint32_t ktbase = gpt2_kv_kt_base(kv_base, layer, n_head, head_dim, t_max);
    const uint32_t d_tiles = head_dim / GPT2_KV_TILE;
    for (uint32_t h = 0; h < n_head; ++h) {
        const uint32_t ksrc = qkv_row + 1u * C + h * head_dim;
        const uint32_t vsrc = qkv_row + 2u * C + h * head_dim;
        for (uint32_t dt = 0; dt < d_tiles; ++dt) {
            const uint32_t off = gpt2_kv_chunk_offset(h, t, dt, head_dim, t_max);
            const uint32_t d0 = dt * GPT2_KV_TILE;
            for (uint32_t di = 0; di < GPT2_KV_TILE; ++di) {
                const uint8_t kb = mem.read8(ksrc + d0 + di);
                mem.write8(kbase + off + di, kb);
                mem.write8(vbase + off + di, mem.read8(vsrc + d0 + di));
                // Kt MIRROR: the same K byte, transposed within its tile (row =
                // d, column = t). Scattered single bytes rather than a 16-byte
                // run -- and HOST-side, hence zero simulated cycles; see the
                // zero-simulated-cost caveat in gpt2_decode_layout.h.
                mem.write8(ktbase + gpt2_kt_elem_offset(h, t, d0 + di, head_dim, t_max),
                           kb);
            }
        }
    }
}

// Run ONE batched lockstep decode step for `fed_tokens.size()` streams (all at
// position t_prev, growing the cache to t_cur). Returns the per-stream argmax
// token ids over the true vocab. See the header comment for the full contract.
inline std::vector<uint32_t> run_decode_step_batched(
    FunctionalModel& model, SimConfig& config, const Options& opt, const DecodeModel& M,
    const std::vector<LayerRT>& layers, const DecodeBufs& b, const BatchElfs& e,
    uint32_t t_prev, uint32_t t_cur, const std::vector<uint32_t>& fed_tokens,
    const BatchStageGate& gate, Agg& agg) {
    auto& mem = model.memory();
    const uint32_t C = M.C, QKV_N = M.QKV_N, FF = M.FF;

    const uint32_t n_stream = static_cast<uint32_t>(fed_tokens.size());
    if (n_stream == 0u || n_stream > GPT2_DECODE_MAX_STREAMS) {
        throw std::invalid_argument(
            "run_decode_step_batched: batch size must be in [1, " +
            std::to_string(GPT2_DECODE_MAX_STREAMS) + "]; got " + std::to_string(n_stream));
    }
    // The elementwise stages take their row count at launch (== the batch size),
    // so ONE ELF set covers every B.
    const RowElfs& re = e.elementwise;
    const uint32_t n_layer = static_cast<uint32_t>(layers.size());

    // Stream s's row in any staging buffer (every buffer is dense row-major).
    auto row_of = [](uint32_t base, uint32_t s, uint32_t width, uint32_t elem_bytes) {
        return base + s * width * elem_bytes;
    };
    // Base of stream s's whole KV cache (generic geometry: the synthetic config
    // has its own dims and its own bump-allocated base).
    auto kv_of = [&](uint32_t s) {
        return gpt2_kv_stream_base(M.kv_base, s, n_layer, M.n_head, M.hd, M.t_max);
    };
    // Bytes between consecutive streams' caches — the batched attention kernel's
    // stream bias. Derived from the same helper the per-stream bases use, so the
    // two cannot drift.
    const uint32_t kv_stream_stride = kv_of(1u) - kv_of(0u);
    // Fire the stage gate once per stream, at that stream's row. `pitch` is the
    // buffer's row width in elements; `count` is how many the gate compares
    // (they differ only for the logits row: vocab_pad pitch, vocab_true count).
    auto fire = [&](const std::string& key, uint32_t base, uint32_t pitch, uint32_t count,
                    int elem_bytes) {
        if (!gate) return;
        for (uint32_t s = 0; s < n_stream; ++s) {
            gate(s, key, row_of(base, s, pitch, static_cast<uint32_t>(elem_bytes)), count,
                 elem_bytes);
        }
    };

    auto write_rq = [&](uint32_t bias, uint32_t m, uint32_t gm) {
        mem.write32(b.rq_params + RQ_PARAM_BIAS, bias);
        mem.write32(b.rq_params + RQ_PARAM_M, m);
        mem.write32(b.rq_params + RQ_PARAM_GELU_M, gm);
    };

    // Projection/lm_head launcher: the narrow-M build as a 4-warp launch (M pads
    // to 16) when available and the warp grid supports it; classic M=64
    // otherwise. The 4-warp override serves both narrow-M builds: the
    // warp-specialized default needs exactly 4 (1 steering + 3 fleet), and the
    // data-parallel MM_MT16 oracle tiles as a 1x4 output grid there. INVARIANT
    // IN B — this is the launch batching leaves untouched, and the reason
    // batching is free for the matmul class.
    const bool narrow = decode_uses_narrow(e.matmul_narrow, opt);
    const std::string& mm_elf = narrow ? e.matmul_narrow.mm : e.matmul;
    const uint32_t m_pad = narrow ? kMPadNarrow : kMPad;
    // One launch with the chain's warp grid, or a narrow-M build's 4. The warp
    // count is the narrow shape's only per-launch override: its staging map
    // fits the default scratchpad, a machine parameter no launch may raise.
    auto launch_at = [&](bool four_warps, const std::string& elf,
                         const std::array<uint32_t, 6>& args, const char* stage) {
        const uint32_t chain_warps = config.num_warps;
        if (four_warps) config.num_warps = 4u;
        do_launch(model, config, elf, args, opt.max_cycles, Cls::Matmul, agg, stage);
        config.num_warps = chain_warps;
    };
    auto do_matmul = [&](uint32_t a, uint32_t w, uint32_t c_buf, uint32_t n, uint32_t k,
                         const char* stage) {
        launch_at(narrow, mm_elf, {a, w, c_buf, m_pad, n, k}, stage);
    };

    // FUSED PROJECTIONS. The narrow-M fused builds apply the requant / GELU /
    // requant+residual epilog to their own TMEM readback and store only the
    // live rows (arg3's M = n_stream), so each projection writes its finished
    // activation row directly and the one-row elementwise launches drop out.
    // The param block reuses rq_params.
    const bool fused = decode_fuses_epilogs(e.matmul_narrow, opt);
    auto do_fused = [&](const std::string& elf, uint32_t a, uint32_t w, uint32_t n, uint32_t k,
                        uint32_t sa, uint32_t sb, const char* stage) {
        launch_at(true, elf, {a, w, b.rq_params, gpt2_chain::mmf_pack(n_stream, sa, sb), n, k},
                  stage);
    };
    using gpt2_chain::mmf_shift_hi;
    using gpt2_chain::mmf_shift_lo;
    using gpt2_chain::write_mmf_params;
    // LayerNorm build for this batch size (kLnSplitMaxRows).
    const std::string& ln_elf =
        (!re.ln_split.empty() && n_stream <= kLnSplitMaxRows) ? re.ln_split : re.ln;

    // Batched-attention params words [4..7] are step-invariant (geometry, not
    // per-layer constants), so they are written once here rather than per layer.
    // The looped arm never reads them and they are left untouched for it.
    const bool tensor_attn = e.use_tensor_attn();
    const bool batched_attn = e.use_batched_attn();
    if (batched_attn || tensor_attn) {
        mem.write32(b.attn_params + AD_PARAM_N_STREAM, n_stream);
        mem.write32(b.attn_params + AD_PARAM_KV_STRIDE, kv_stream_stride);
        mem.write32(b.attn_params + AD_PARAM_QKV_STRIDE, QKV_N);   // int8 qkv row pitch
        mem.write32(b.attn_params + AD_PARAM_CTX_STRIDE, C);       // int8 ctx row pitch
    }
    // RUNTIME-KV-DEPTH words [8..11], read by BOTH attention arms: the per-head
    // tile-run size at this depth and the per-warp score/P DRAM scratch rows
    // (sized for runtime T_cur; SMEM holds only the fixed 32-word reduction
    // rows). Step-invariant, so written once here. Phase A writes t up to
    // 32*ceil(T_cur/32)-1, which is exactly what gpt2_ad_row_stride(T_cur)
    // sizes, so a row stride below it would let one warp scribble on the next
    // warp's row -- refuse rather than corrupt.
    if (M.ad_row_stride < gpt2_ad_row_stride(t_cur)) {
        throw std::invalid_argument(
            "run_decode_step_batched: the score/P scratch row stride (" +
            std::to_string(M.ad_row_stride) + " B) is too small for T_cur " +
            std::to_string(t_cur));
    }
    mem.write32(b.attn_params + AD_PARAM_HEAD_STRIDE, gpt2_kv_head_stride(M.hd, M.t_max));
    mem.write32(b.attn_params + AD_PARAM_SCORE_BASE, M.ad_scratch);
    mem.write32(b.attn_params + AD_PARAM_P_BASE,
                M.ad_scratch + GPT2_AD_MAX_GWARPS * M.ad_row_stride);
    mem.write32(b.attn_params + AD_PARAM_ROW_STRIDE, M.ad_row_stride);

    // ---- embedding: host-gather wte_q[fed_s] (i16) + wpe_q[t_prev] (i8) into
    // rows 0..B-1, then ONE B-row resid_add16 == h.resid. wpe is position-only,
    // so under lockstep every stream gathers the SAME wpe row. ----------------
    {
        const uint32_t wpe_row = M.AB + M.wpe_q_off + t_prev * C;
        for (uint32_t s = 0; s < n_stream; ++s) {
            const uint32_t wte_row = M.AB + M.wte_q_off + fed_tokens[s] * C;
            const uint32_t dst_wte = row_of(b.emb_wte, s, C, 2u);
            const uint32_t dst_wpe = row_of(b.emb_wpe, s, C, 1u);
            for (uint32_t ci = 0; ci < C; ++ci) {
                const int8_t w = static_cast<int8_t>(mem.read8(wte_row + ci));
                mem.write16(dst_wte + ci * 2u, static_cast<uint16_t>(static_cast<int16_t>(w)));
                mem.write8(dst_wpe + ci, mem.read8(wpe_row + ci));
            }
        }
        do_launch(model, config, re.resid,
                  {b.emb_wte, b.emb_wpe, b.resid_cur, static_cast<uint32_t>(M.emb_m16_1),
                   static_cast<uint32_t>(M.emb_m16_2),
                   gpt2_rows::ra_arg5(M.emb_s16, n_stream)},
                  opt.max_cycles, Cls::Resid, agg, "emb");
        fire("h0.resid", b.resid_cur, C, C, 2);
    }

    // ---- transformer blocks -------------------------------------------------
    for (uint32_t L = 0; L < n_layer; ++L) {
        const LayerRT& lr = layers[L];
        const std::string p = "blk" + std::to_string(L) + ".";

        // ln1: resid_cur(i16) -> post_ln rows 0..B-1 (i8)
        do_launch(model, config, ln_elf,
                  {b.resid_cur, b.post_ln, lr.ln1_mln, lr.ln1_bq,
                   gpt2_rows::ln_arg4(lr.ln1_s, n_stream), lr.ln1_eps},
                  opt.max_cycles, Cls::LN, agg, "ln1");
        fire(p + "post_ln1", b.post_ln, C, C, 1);

        if (fused) {
            // fused qkv matmul+requant (B-invariant): post_ln . qkvW -> qkv(i8)
            write_mmf_params(mem, b.rq_params, b.qkv, lr.qkv_bias, lr.qkv_m, 0, 0, 0, 0);
            do_fused(e.matmul_narrow.fused_plain, b.post_ln, lr.qkv_wt, QKV_N, C,
                     mmf_shift_hi(lr.qkv_s, "qkv_s"), 0, "qkv matmul+requant");
        } else {
            // qkv matmul (B-invariant): post_ln . qkvW -> qkvC(i32); B-row requant
            do_matmul(b.post_ln, lr.qkv_wt, b.qkvC, QKV_N, C, "qkv matmul");
            write_rq(lr.qkv_bias, lr.qkv_m, 0);
            do_launch(model, config, re.rq_plain,
                      {b.qkvC, b.qkv, b.rq_params, QKV_N, lr.qkv_s, n_stream},
                      opt.max_cycles, Cls::Epilog, agg, "qkv requant");
        }
        fire(p + "qkv", b.qkv, QKV_N, QKV_N, 1);

        // append each stream's fed-token K/V (this layer) at cache position t_prev
        for (uint32_t s = 0; s < n_stream; ++s) {
            append_kv_row(mem, row_of(b.qkv, s, QKV_N, 1u), kv_of(s), L, t_prev, M.n_head,
                          M.hd, C, M.t_max);
        }

        // attention_decode (all heads, this layer). The param block is shared —
        // its contents are per-layer constants, identical across streams under
        // lockstep. Two interchangeable arms (see BatchElfs):
        //   BATCHED: ONE launch over the flattened (head, stream) work space,
        //     stream-0 bases plus the strides written above.
        //   LOOPED (v1): B SEQUENTIAL launches of the unmodified per-stream
        //     kernel, one per stream.
        mem.write32(b.attn_params + AD_PARAM_SCORE_M, static_cast<uint32_t>(lr.score_m));
        mem.write32(b.attn_params + AD_PARAM_SCORE_S, lr.score_s);
        mem.write32(b.attn_params + AD_PARAM_CX_S, lr.ctx_s);
        mem.write32(b.attn_params + AD_PARAM_CX_M_BASE, lr.ctx_m);
        if (tensor_attn) {
            // Same launch shape as the batched arm; the Kt mirror base rides a
            // params word so arg1 (K) stays where the other arms expect it.
            const uint32_t kv0 = kv_of(0u);
            mem.write32(b.attn_params + AD_PARAM_KT_BASE,
                        gpt2_kv_kt_base(kv0, L, M.n_head, M.hd, M.t_max));
            do_launch(model, config, e.attn_decode_tensor,
                      {b.qkv, gpt2_kv_k_base(kv0, L, M.n_head, M.hd, M.t_max),
                       gpt2_kv_v_base(kv0, L, M.n_head, M.hd, M.t_max), b.ctx, b.attn_params,
                       t_cur},
                      opt.max_cycles, Cls::Attention, agg, "attention_decode_tensor");
        } else if (batched_attn) {
            const uint32_t kv0 = kv_of(0u);
            do_launch(model, config, e.attn_decode_batched,
                      {b.qkv, gpt2_kv_k_base(kv0, L, M.n_head, M.hd, M.t_max),
                       gpt2_kv_v_base(kv0, L, M.n_head, M.hd, M.t_max), b.ctx, b.attn_params,
                       t_cur},
                      opt.max_cycles, Cls::Attention, agg, "attention_decode_batched");
        } else {
            for (uint32_t s = 0; s < n_stream; ++s) {
                const uint32_t kv_s = kv_of(s);
                const uint32_t kbase = gpt2_kv_k_base(kv_s, L, M.n_head, M.hd, M.t_max);
                const uint32_t vbase = gpt2_kv_v_base(kv_s, L, M.n_head, M.hd, M.t_max);
                do_launch(model, config, e.attn_decode,
                          {row_of(b.qkv, s, QKV_N, 1u), kbase, vbase, row_of(b.ctx, s, C, 1u),
                           b.attn_params, t_cur},
                          opt.max_cycles, Cls::Attention, agg, "attention_decode");
            }
        }
        fire(p + "ctx", b.ctx, C, C, 1);

        if (fused) {
            // fused proj matmul+requant+resid1 (B-invariant): ctx . projW (+
            // resid_cur carry) -> resid1(i16); the int8 delta is not stored
            write_mmf_params(mem, b.rq_params, b.resid1, lr.proj_bias, lr.proj_m, 0,
                             b.resid_cur, lr.resid1_m16h, lr.resid1_m16a);
            do_fused(e.matmul_narrow.fused_resid, b.ctx, lr.proj_wt, C, C,
                     mmf_shift_hi(lr.proj_s, "proj_s"),
                     mmf_shift_lo(lr.resid1_s16, "resid1_s16"), "proj matmul+requant+resid1");
        } else {
            // proj matmul (B-invariant): ctx . projW -> projC(i32); B-row requant
            do_matmul(b.ctx, lr.proj_wt, b.projC, C, C, "proj matmul");
            write_rq(lr.proj_bias, lr.proj_m, 0);
            do_launch(model, config, re.rq_plain,
                      {b.projC, b.attn_out, b.rq_params, C, lr.proj_s, n_stream},
                      opt.max_cycles, Cls::Epilog, agg, "proj requant");
            fire(p + "attn_out", b.attn_out, C, C, 1);

            // resid add 1: resid_cur + attn_out -> resid1(i16)
            do_launch(model, config, re.resid,
                      {b.resid_cur, b.attn_out, b.resid1, static_cast<uint32_t>(lr.resid1_m16h),
                       static_cast<uint32_t>(lr.resid1_m16a),
                       gpt2_rows::ra_arg5(lr.resid1_s16, n_stream)},
                      opt.max_cycles, Cls::Resid, agg, "resid1");
        }
        fire(p + "resid1", b.resid1, C, C, 2);

        // ln2: resid1(i16) -> post_ln rows 0..B-1 (i8)
        do_launch(model, config, ln_elf,
                  {b.resid1, b.post_ln, lr.ln2_mln, lr.ln2_bq,
                   gpt2_rows::ln_arg4(lr.ln2_s, n_stream), lr.ln2_eps},
                  opt.max_cycles, Cls::LN, agg, "ln2");
        fire(p + "post_ln2", b.post_ln, C, C, 1);

        if (fused) {
            // fused fc1 matmul+GELU chain (B-invariant): post_ln . fc1W -> gelu(i8)
            write_mmf_params(mem, b.rq_params, b.gelu, lr.fc1_bias, lr.fc1_m, lr.gelu_m, 0, 0,
                             0);
            do_fused(e.matmul_narrow.fused_gelu, b.post_ln, lr.fc1_wt, FF, C,
                     mmf_shift_lo(lr.fc1_s, "fc1_s"), mmf_shift_hi(lr.gelu_s, "gelu_s"),
                     "fc1 matmul+gelu");
        } else {
            // fc1 matmul (B-invariant): post_ln . fc1W -> fc1C(i32); B-row GELU requant
            do_matmul(b.post_ln, lr.fc1_wt, b.fc1C, FF, C, "fc1 matmul");
            write_rq(lr.fc1_bias, lr.fc1_m, lr.gelu_m);
            const uint32_t shifts = lr.fc1_s | (lr.gelu_s << 16);
            do_launch(model, config, re.rq_gelu,
                      {b.fc1C, b.gelu, b.rq_params, FF, shifts, n_stream},
                      opt.max_cycles, Cls::Epilog, agg, "fc1 gelu");
        }
        fire(p + "gelu", b.gelu, FF, FF, 1);

        if (fused) {
            // fused fc2 matmul+requant+resid2 (B-invariant): gelu . fc2W (+ resid1
            // carry) -> resid_cur(i16) [next layer input]; the int8 delta is not
            // stored
            write_mmf_params(mem, b.rq_params, b.resid_cur, lr.fc2_bias, lr.fc2_m, 0,
                             b.resid1, lr.resid2_m16h, lr.resid2_m16a);
            do_fused(e.matmul_narrow.fused_resid, b.gelu, lr.fc2_wt, C, FF,
                     mmf_shift_hi(lr.fc2_s, "fc2_s"),
                     mmf_shift_lo(lr.resid2_s16, "resid2_s16"), "fc2 matmul+requant+resid2");
        } else {
            // fc2 matmul (B-invariant): gelu . fc2W -> fc2C(i32); B-row requant
            do_matmul(b.gelu, lr.fc2_wt, b.fc2C, C, FF, "fc2 matmul");
            write_rq(lr.fc2_bias, lr.fc2_m, 0);
            do_launch(model, config, re.rq_plain,
                      {b.fc2C, b.mlp_out, b.rq_params, C, lr.fc2_s, n_stream},
                      opt.max_cycles, Cls::Epilog, agg, "fc2 requant");
            fire(p + "mlp_out", b.mlp_out, C, C, 1);

            // resid add 2: resid1 + mlp_out -> resid_cur(i16) [next layer input]
            do_launch(model, config, re.resid,
                      {b.resid1, b.mlp_out, b.resid_cur, static_cast<uint32_t>(lr.resid2_m16h),
                       static_cast<uint32_t>(lr.resid2_m16a),
                       gpt2_rows::ra_arg5(lr.resid2_s16, n_stream)},
                      opt.max_cycles, Cls::Resid, agg, "resid2");
        }
        fire(p + "resid2", b.resid_cur, C, C, 2);
    }

    // ---- ln_f + lm_head ----------------------------------------------------
    do_launch(model, config, ln_elf,
              {b.resid_cur, b.lnf, M.lnf_mln, M.lnf_bq,
               gpt2_rows::ln_arg4(M.lnf_s, n_stream), M.lnf_eps},
              opt.max_cycles, Cls::LN, agg, "ln_f");
    fire("ln_f", b.lnf, C, C, 1);

    // lm_head matmul (N=vocab_pad, K=C, NO requant): raw int32 logits, row per
    // stream. B-invariant like the projections — at B = 16 all 16 tile rows are
    // finally meaningful.
    do_matmul(b.lnf, M.lm_wt, b.lmC, M.vocab_pad, C, "lm_head");
    fire("logits_i32", b.lmC, M.vocab_pad, M.vocab_true, 4);

    // ---- per-stream argmax over the TRUE vocab (pad columns excluded) -------
    std::vector<uint32_t> ids(n_stream, 0u);
    for (uint32_t s = 0; s < n_stream; ++s) {
        const uint32_t base = row_of(b.lmC, s, M.vocab_pad, 4u);
        int32_t best = INT32_MIN;
        uint32_t best_id = 0;
        for (uint32_t v = 0; v < M.vocab_true; ++v) {
            const int32_t got = static_cast<int32_t>(mem.read32(base + v * 4u));
            if (got > best) { best = got; best_id = v; }
        }
        ids[s] = best_id;
    }
    return ids;
}

}  // namespace gpt2_decode_batch

#endif  // GPT2_DECODE_BATCH_H
