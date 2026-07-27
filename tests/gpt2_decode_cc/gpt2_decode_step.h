// ============================================================================
// gpt2_decode_step.h — the reusable ONE-decode-step launch routine for the
// GPT-2 autoregressive-decode bench (project-plans/quietly-caching-heron.md
// § Phase 3). run_decode_step() chains one autoregressive decode step (grow
// T_cur-1 -> T_cur for a single fed token) as fine-grained host launches at
// M=1 shapes, mirroring the prefill run_block() but:
//
//   * elementwise stages use the single-token (t1) kernel variants
//     (layernorm_full_t1 / resid_add16_t1 / requant_epilog_{plain,gelu}_t1),
//   * the four projections + lm_head run the MM_MT16 narrow-M matmul_shared
//     build as 4-WARP launches with M padded to 16 (the 2026-07 bottleneck
//     audit: decode matmuls are array-bound on padded rows post-copy-engine,
//     so M 64 -> 16 is ~3.7x per shape — the same override the prefill bench
//     ships for its lm_head). The live activation is row 0 of a 64-row
//     A-staging buffer (rows 1..63 zeroed once at init, see the bench; MT16
//     reads rows 0..15), and only C row 0 is consumed by the following t1
//     requant / argmax. When the MT16 ELF is absent or num_warps < 4 (the
//     w2 adversarial CI variant), the classic M=64 path is preserved,
//   * attention is the variable-T single-row `attention_decode` kernel reading
//     the pinned KV cache (K/V of positions 0..T_cur-1) — the caller must have
//     appended positions < t_prev already (prefill harvest) and this routine
//     appends the fed token's K/V at t_prev right after the qkv requant.
//
// BATCHED DELEGATION (project-plans/widely-weaving-wren.md § Phase 1). The chain
// above is exactly the B = 1 case of the batched lockstep routine, so this
// header no longer implements it: run_decode_step() DELEGATES to
// gpt2_decode_batch::run_decode_step_batched() with a one-element batch, a
// one-entry row-ELF table {1 -> the t1 builds}, and an adapter that drops the
// (always 0) stream index from the gate. Single-stream and batched decode
// therefore cannot drift — a change to the launch order, the KV addressing or
// the MT16 override lands in both at once, and the standing real decode gates
// (gpt2_decode_step_real / gpt2_decode_gen_real) are bit-exact AND
// cycle-identical proof of the reduction.
//
// The shared pieces — DecodeBufs / DecodeModel / append_kv_row / the M-padding
// constants — live in gpt2_decode_batch.h and are re-exported into this
// namespace below, so existing `gpt2_decode_step::` callers are unaffected.
//
// PHASE-4 LOOPABILITY. run_decode_step is a pure function of (fed_token, t_prev,
// t_cur) over a fixed buffer/weight/cache set. Its side effects are exactly:
//   (1) overwrites the decode scratch/staging buffers (all row-0 live),
//   (2) appends the fed token's K/V at cache position t_prev for all layers,
//   (3) writes the next-token int32 logits into bufs.lmC row 0,
//   (4) accumulates cycle-class counts into `agg`,
// and it RETURNS the argmax token id over the true vocab (the next fed token).
// A caller loops it N times by feeding the returned id back as fed_token with
// t_prev/t_cur incremented; the A-staging rows 1..63 stay zero across steps
// because the t1 kernels only touch row 0.
//
// The optional `gate` callback fires after every stage with a golden key (e.g.
// "blk3.qkv", "h0.resid", "ln_f", "logits_i32"), the device base of the live
// row, its element count, and element size in bytes — the Phase-3 bench uses it
// to compare against the decode/goldens tree; Phase-4 can pass a no-op / sampler.
//
// Header-only, C++17. Names live in namespace gpt2_decode_step. Requires the
// prefill chain (gpt2_prefill_chain.h) for do_launch/LayerRT/Agg/Cls.
// ============================================================================
#ifndef GPT2_DECODE_STEP_H
#define GPT2_DECODE_STEP_H

#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"

#include "gpt2_decode_batch.h"
#include "gpt2_prefill_chain.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gpt2_decode_step {

using namespace gpu_sim;
using gpt2_chain::Agg;
using gpt2_chain::Cls;
using gpt2_chain::do_launch;
using gpt2_chain::g_failed;
using gpt2_chain::LayerRT;
using gpt2_chain::Options;

// Shared with the batched routine (gpt2_decode_batch.h); re-exported so
// `gpt2_decode_step::` / `using namespace gpt2_decode_step` callers are
// unaffected by the move.
using gpt2_decode_batch::append_kv_row;
using gpt2_decode_batch::DecodeBufs;
using gpt2_decode_batch::DecodeModel;
using gpt2_decode_batch::kMPad;
using gpt2_decode_batch::kMPadMt16;

// ---- ELF bundle for the decode step (t1 elementwise + matmul + attn_decode) --
// This is the B = 1 row-ELF set plus the B-invariant matmul/attention builds;
// run_decode_step repackages it as a gpt2_decode_batch::BatchElfs.
struct DecodeElfs {
    std::string ln_t1;        // layernorm_full_t1 (single-token LayerNorm)
    std::string matmul;       // matmul_shared (classic, M padded to 64; fallback)
    std::string rq_plain_t1;  // requant_epilog_plain_t1
    std::string rq_gelu_t1;   // requant_epilog_gelu_t1
    std::string resid_t1;     // resid_add16_t1 (also drives the embedding add)
    std::string attn_decode;  // attention_decode (all heads, this layer, T_cur)
    std::string matmul_mt16;  // MM_MT16 narrow-M build (4-warp launches, M
                              // padded to 16). Empty -> classic `matmul` path.
};

// gate(key, device_base_of_row0, element_count, element_bytes)
//   element_bytes: 1 = int8, 2 = int16, 4 = int32.
using StageGate =
    std::function<void(const std::string& key, uint32_t base, uint32_t count, int elem_bytes)>;

// Run ONE decode step. Returns the argmax token id over the true vocab. See the
// header comment for the full side-effect contract. A launch failure sets
// gpt2_chain::g_failed (the caller must check it) without aborting the chain.
inline uint32_t run_decode_step(FunctionalModel& model, SimConfig& config,
                                const Options& opt, const DecodeModel& M,
                                const std::vector<LayerRT>& layers,
                                const DecodeBufs& b, const DecodeElfs& e,
                                uint32_t t_prev, uint32_t t_cur, uint32_t fed_token,
                                const StageGate& gate, Agg& agg) {
    // The single-stream path stays on the LOOPED attention arm permanently (empty
    // batched ELF, toggle off): at B = 1 there is no launch serialization to
    // amortize, and keeping the unmodified kernel here is what makes this routine
    // cycle-identical to its pre-batching self.
    const gpt2_decode_batch::BatchElfs be{
        e.matmul, e.matmul_mt16, e.attn_decode, /*attn_decode_batched=*/std::string{},
        /*batched_attn=*/false,
        {{1u, gpt2_decode_batch::RowElfs{e.ln_t1, e.rq_plain_t1, e.rq_gelu_t1, e.resid_t1}}}};
    // The single stream is always index 0 under a one-element batch, so the
    // adapter simply drops it.
    gpt2_decode_batch::BatchStageGate batch_gate;
    if (gate) {
        batch_gate = [&gate](uint32_t, const std::string& key, uint32_t base, uint32_t count,
                             int elem_bytes) { gate(key, base, count, elem_bytes); };
    }
    const std::vector<uint32_t> ids = gpt2_decode_batch::run_decode_step_batched(
        model, config, opt, M, layers, b, be, t_prev, t_cur, {fed_token}, batch_gate, agg);
    return ids[0];
}

}  // namespace gpt2_decode_step

#endif  // GPT2_DECODE_STEP_H
