// ============================================================================
// gpt2_decode_step.h — the reusable ONE-decode-step launch routine for the
// GPT-2 autoregressive-decode bench. run_decode_step() chains one
// autoregressive decode step (grow T_cur-1 -> T_cur for a single fed token)
// as fine-grained host launches at M=1 shapes, mirroring the prefill
// run_block() but:
//
//   * the four projections + lm_head run the NARROW-M matmul builds as 4-warp
//     launches (rationale and the classic-M=64 fallback are
//     stated once at gpt2_decode_batch.h's kMPad / kMPadNarrow, which is where
//     the selection is implemented). The live activation is row 0 of the
//     64-row A-staging buffers (rows 1..63 zeroed once at init, see the
//     bench). The projections run their fused-epilog builds
//     (decode_fuses_epilogs), which store the finished row 0 themselves, and
//     only the lm_head's raw int32 C row 0 is read back, by the host argmax,
//   * the LayerNorm stages are the block-stage kernel launched with a row count
//     of 1 (the count is a runtime launch argument, not a build), in its
//     split-row build (kLnSplitMaxRows); the embedding add is the block-stage
//     residual kernel at 1 row,
//   * attention is the variable-T single-row `attention_decode` kernel reading
//     the pinned KV cache (K/V of positions 0..T_cur-1) — the caller must have
//     appended positions < t_prev already (prefill harvest) and this routine
//     appends the fed token's K/V at t_prev right after the qkv projection.
//
// BATCHED DELEGATION. The chain above is exactly the B = 1 case of the batched
// lockstep routine, so run_decode_step() DELEGATES to
// gpt2_decode_batch::run_decode_step_batched() with a one-element batch, a
// the same elementwise ELF set (launched at 1 row), and an adapter that drops the
// (always 0) stream index from the gate. Single-stream and batched decode
// therefore cannot drift — a change to the launch order, the KV addressing or
// the narrow-M override lands in both at once, and the standing real decode gates
// (gpt2_decode_step_real / gpt2_decode_gen_real) are bit-exact AND
// cycle-identical proof of the reduction.
//
// The shared pieces — DecodeBufs / DecodeModel / append_kv_row / kMPad — live in
// gpt2_decode_batch.h and are re-exported into this namespace below so
// `gpt2_decode_step::` callers can keep naming them unqualified.
//
// LOOPABILITY. run_decode_step is a pure function of (fed_token, t_prev,
// t_cur) over a fixed buffer/weight/cache set. Its side effects are exactly:
//   (1) overwrites the decode scratch/staging buffers (all row-0 live),
//   (2) appends the fed token's K/V at cache position t_prev for all layers,
//   (3) writes the next-token int32 logits into bufs.lmC row 0,
//   (4) accumulates cycle-class counts into `agg`,
// and it RETURNS the argmax token id over the true vocab (the next fed token).
// A caller loops it N times by feeding the returned id back as fed_token with
// t_prev/t_cur incremented; the A-staging rows 1..63 stay zero across steps
// because a 1-row elementwise launch only touches row 0.
//
// The optional `gate` callback fires after every stage with a golden key (e.g.
// "blk3.qkv", "h0.resid", "ln_f", "logits_i32"), the device base of the live
// row, its element count, and element size in bytes — gpt2_decode_step_cc_bench
// uses it to compare against the decode/goldens tree; a generation loop can
// pass a no-op / sampler.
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

// ---- ELF bundle for the decode step (elementwise + matmul + attn_decode) -----
// run_decode_step repackages it as a gpt2_decode_batch::BatchElfs, whose
// identically-named fields carry the field documentation.
struct DecodeElfs {
    std::string ln;         // layernorm_full
    std::string matmul;
    std::string rq_plain;   // requant_epilog_plain
    std::string rq_gelu;    // requant_epilog_gelu
    std::string resid;      // resid_add16 (also drives the embedding add)
    std::string attn_decode;
    gpt2_decode_batch::NarrowElfs matmul_narrow;
    std::string ln_split;   // layernorm_full LN_SPLIT build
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
        e.matmul, e.matmul_narrow, e.attn_decode, /*attn_decode_batched=*/std::string{},
        /*batched_attn=*/false, /*attn_decode_tensor=*/std::string{},
        /*tensor_attn=*/false,
        gpt2_decode_batch::RowElfs{e.ln, e.rq_plain, e.rq_gelu, e.resid, e.ln_split}};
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
