// ============================================================================
// gpt2_attn_decomposed.h — the DECOMPOSED single-head prefill-attention path,
// one head per launch sequence (run_head) or, on a multi-SM chain, one head per
// SM in a slot round (SlotLayout / stage_slot / run_round, bottom of file).
//
// WHY. The fused `attention_head` kernel holds the whole int32 [T][T] score
// matrix in SMEM (16 KB at T=64, 4 MB at T=1024) and its TMEM map consumes
// exactly the 256 physical rows at T=64, so it cannot grow past the flagship
// shape. The decomposed path keeps the score matrix in DRAM and expresses the
// same math as FOUR launches of kernels that already exist, plus the one new
// elementwise epilog:
//
//   host: slice + transpose K -> Kt int8 [HD][t_pad_n]   (padded columns zero)
//   1. S  = Q.Kt   matmul_shared    M=t_pad_m N=t_pad_n K=HD       -> int32 DRAM
//   2. P,den       softmax_causal   rows=t_len, row stride=t_pad_n -> int8+int32
//   3. C2 = P.V    matmul_shared    M=t_pad_m N=HD      K=t_pad_n  -> int32 DRAM
//   4. ctx         attn_ctx_epilog  rows=t_len                     -> int8 DRAM
//
// EXACTNESS UNDER PADDING (the causality argument, verified not assumed):
//   * Score columns t_len..t_pad_n-1 are padding. Every processed row i is
//     < t_len <= that column index, so softmax_causal's EXISTING causal
//     predicate (j <= i) masks them: INT32_MIN in the max tree, p = 0 stored.
//     Hence the padded P columns are exactly zero.
//   * The P.V matmul reduces over K = t_pad_n, i.e. it also touches V rows
//     t_len..t_pad_n-1. Those P entries are zero, so the products are zero
//     regardless; the host nevertheless zero-fills the pad rows of the V
//     operand so the operand contains no stale data at all.
//   * Padded M rows (t_len..t_pad_m-1) of S / P / C2 are never read: stages 2
//     and 4 both take `rows = t_len`. Their content is undefined by design.
//
// WARP-GRID CONTRACT. `matmul_shared`'s SM tile is 32*m_bands rows x 32*n_blocks
// columns with n_blocks = min(num_warps, 4). The S launch (N = t_pad_n, a
// multiple of 128) rides the caller's arm/warp count; the P.V launch has
// N = HD = 64, which needs n_blocks <= 2, so it runs as a 2-WARP launch on the
// DATA-PARALLEL build (the same deliberate per-launch warp override the narrow-M
// lm_head uses). decomposed_warp_gate() rejects the counts whose SM tile does
// not divide the S shape.
//
// K^T STAGING IS HOST-SIDE for v1, consistent with the per-head Q/K/V repacks
// the chain already does; an on-device repack is a recorded follow-on.
//
// Header-only, C++17. Names live in namespace gpt2_attn. Deliberately free of
// any gpt2_chain dependency so both the prefill chain and the attention_head
// A/B bench can drive it.
// ============================================================================
#ifndef GPT2_ATTN_DECOMPOSED_H
#define GPT2_ATTN_DECOMPOSED_H

#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"

#include "../attn_ctx_epilog_cc/attn_ctx_epilog_params.h"
#include "../../kernel_cc/include/gpu_slot.h"
#include "../common/launch_sequencer.h"
#include "../softmax_causal_cc/softmax_causal_params.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace gpt2_attn {

using gpu_sim::FlatMemory;
using gpu_sim::FunctionalModel;
using gpu_sim::LaunchResult;
using gpu_sim::LaunchStep;
using gpu_sim::SimConfig;

// The four stages, in launch order — the caller's cycle accounting keys off this.
enum class Stage { Score, Softmax, ContextMm, Epilog, NumStages };
constexpr int kNumStages = static_cast<int>(Stage::NumStages);
inline const char* stage_name(Stage s) {
    switch (s) {
        case Stage::Score: return "attn S=Q.Kt";
        case Stage::Softmax: return "attn softmax";
        case Stage::ContextMm: return "attn C2=P.V";
        case Stage::Epilog: return "attn ctx epilog";
        default: return "?";
    }
}

// The real sequence length plus its two padded extents. t_pad_m pads the token
// ROWS to the matmul SM-tile M (64); t_pad_n pads the score COLUMNS to the wspec
// N contract (128). hd is head_dim, fixed at ACE_HD by the epilog kernel.
struct DecompDims {
    uint32_t t_len = 0;
    uint32_t t_pad_m = 0;
    uint32_t t_pad_n = 0;
    uint32_t hd = ACE_HD;
};

// DRAM scratch, reused across heads (one head is in flight at a time).
struct DecompBufs {
    uint32_t kt = 0;      // int8  [hd][t_pad_n]
    uint32_t v = 0;       // int8  [t_pad_n][hd]
    uint32_t scores = 0;  // int32 [t_pad_m][t_pad_n]
    uint32_t p = 0;       // int8  [t_pad_m][t_pad_n]
    uint32_t den = 0;     // int32 [t_pad_m]
    uint32_t c2 = 0;      // int32 [t_pad_m][hd]
};

// The four ELFs. `mm_s` may be any matmul_shared arm the caller's warp count
// supports (wspec included); `mm_pv` MUST be the data-parallel build, since the
// P.V launch drops to 2 warps.
struct DecompElfs {
    std::string mm_s, mm_pv, softmax, epilog;
};

// Per-head requant constants (the same four words attention_head's param block
// carries), passed directly because the decomposed kernels take them as args.
struct DecompConsts {
    int32_t score_m = 0;
    uint32_t score_s = 0;
    uint32_t cx_m_base = 0;
    uint32_t cx_s = 0;
};

// The P.V launch's fixed warp count: n_blocks = 2 gives an SM tile N of 64 == hd.
constexpr uint32_t kPvWarps = 2u;

// Is `num_warps` a legal grid for the S launch at this shape? matmul_shared's SM
// tile is 32*m_bands x 32*n_blocks with n_blocks = min(num_warps, 4); both extents
// must divide the launch shape. (num_warps == 3 gives a 96-column tile, which
// never divides a 128-granular t_pad_n.)
inline bool decomposed_warp_gate(uint32_t num_warps, const DecompDims& d) {
    const uint32_t n_blocks = num_warps < 4u ? num_warps : 4u;
    if (n_blocks == 0u) return false;
    const uint32_t m_t = (num_warps / n_blocks) * 32u;
    const uint32_t n_t = n_blocks * 32u;
    return d.t_pad_m % m_t == 0u && d.t_pad_n % n_t == 0u;
}

// ---- host-side operand staging ---------------------------------------------

// Kt[d][j] = K[j][d] for j < t_len, 0 for the padded columns — the B operand of
// S = Q.Kt, row-major [hd][t_pad_n] as matmul_shared expects.
inline void stage_kt(FlatMemory& mem, uint32_t k_base, const DecompDims& d,
                     uint32_t kt_base) {
    for (uint32_t di = 0; di < d.hd; ++di) {
        const uint32_t dst = kt_base + di * d.t_pad_n;
        for (uint32_t j = 0; j < d.t_pad_n; ++j) {
            mem.write8(dst + j, j < d.t_len ? mem.read8(k_base + j * d.hd + di) : 0u);
        }
    }
}

// The K-padded V operand: rows [0, t_len) copied, rows [t_len, t_pad_n) zeroed.
inline void stage_v_padded(FlatMemory& mem, uint32_t v_base, const DecompDims& d,
                           uint32_t dst_base) {
    for (uint32_t j = 0; j < d.t_pad_n; ++j) {
        const uint32_t dst = dst_base + j * d.hd;
        for (uint32_t c = 0; c < d.hd; ++c) {
            mem.write8(dst + c, j < d.t_len ? mem.read8(v_base + j * d.hd + c) : 0u);
        }
    }
}

// Zero the padded Q rows [t_len, t_pad_m) so the S matmul reads no stale data
// (their score rows are never consumed, but determinism beats an argument).
inline void zero_q_pad(FlatMemory& mem, uint32_t q_base, const DecompDims& d) {
    for (uint32_t t = d.t_len; t < d.t_pad_m; ++t) {
        for (uint32_t c = 0; c < d.hd; ++c) {
            mem.write8(q_base + t * d.hd + c, 0u);
        }
    }
}

// Stage every host-side operand for one head (K^T, padded V, padded Q rows).
inline void stage_operands(FlatMemory& mem, uint32_t q_base, uint32_t k_base,
                           uint32_t v_base, const DecompDims& d,
                           const DecompBufs& b) {
    zero_q_pad(mem, q_base, d);
    stage_kt(mem, k_base, d, b.kt);
    stage_v_padded(mem, v_base, d, b.v);
}

// ---- the four launches ------------------------------------------------------

// Runs one head's decomposed attention: q/k/v are this head's contiguous
// int8 [t_len][hd] slices, ctx_out its int8 [t_len][hd] context. Host operand
// staging is done here too. Every launch's LaunchResult is appended to `out` in
// stage order (Stage::Score .. Stage::Epilog) so the caller can attribute cycles;
// returns false on the first launch that fails to complete or panics.
inline bool run_head(FunctionalModel& model, SimConfig& config, uint64_t max_cycles,
                     const DecompDims& d, const DecompBufs& b, const DecompElfs& e,
                     const DecompConsts& k, uint32_t q_base, uint32_t k_base,
                     uint32_t v_base, uint32_t ctx_out,
                     std::vector<LaunchResult>* out) {
    stage_operands(model.memory(), q_base, k_base, v_base, d, b);

    struct Launch {
        const std::string* elf;
        std::array<uint32_t, 6> args;
        uint32_t warps;   // 0 = keep the caller's count
    };
    const Launch launches[kNumStages] = {
        // S = Q.Kt   (A = Q [t_pad_m][hd], B = Kt [hd][t_pad_n])
        {&e.mm_s, {q_base, b.kt, b.scores, d.t_pad_m, d.t_pad_n, d.hd}, 0u},
        // P, den = softmax_causal over t_len rows at row stride t_pad_n
        {&e.softmax,
         {b.scores, b.p, b.den, static_cast<uint32_t>(k.score_m),
          SC_ARG4(k.score_s, d.t_pad_n), d.t_len},
         0u},
        // C2 = P.V   (A = P [t_pad_m][t_pad_n], B = V [t_pad_n][hd]); N = hd = 64
        // needs a 2-warp SM tile (see the warp-grid contract in the header).
        {&e.mm_pv, {b.p, b.v, b.c2, d.t_pad_m, d.hd, d.t_pad_n}, kPvWarps},
        // ctx = per-row RECIP_NORM + per-column requant
        {&e.epilog, {b.c2, b.den, ctx_out, k.cx_m_base, k.cx_s, d.t_len}, 0u},
    };

    const uint32_t caller_warps = config.num_warps;
    for (int i = 0; i < kNumStages; ++i) {
        const Launch& l = launches[i];
        if (l.warps != 0u) config.num_warps = l.warps;
        const LaunchResult lr =
            gpu_sim::run_launch(model, config, LaunchStep{*l.elf, l.args, max_cycles});
        config.num_warps = caller_warps;
        if (out != nullptr) out->push_back(lr);
        if (!lr.ok()) return false;
    }
    return true;
}

// ---- multi-SM slot rounds ---------------------------------------------------
// A multi-SM chain runs the arm one head per SM per launch: a gpu_slot.h slot
// round over n head slots laid out 1 << shift apart. Every buffer run_head
// round-trips, plus the head's context output and its per-column ctx M (copied
// in, so the epilog's M base moves with the slot like every other base), sits
// at the same offset in every slot. Each slot is written and read by its own
// SM and the host only.
struct SlotLayout {
    uint32_t q, kt, v, scores, p, den, c2, ctx, cxm;
    uint32_t shift;   // log2 of the slot stride
};

inline SlotLayout slot_layout(const DecompDims& d) {
    auto up128 = [](uint32_t b) { return (b + 127u) & ~127u; };
    SlotLayout sl{};
    uint32_t off = 0u;
    auto take = [&](uint32_t bytes) { const uint32_t o = off; off += up128(bytes); return o; };
    sl.q = take(d.t_pad_m * d.hd);                 // int8  [t_pad_m][hd], pad rows zero
    sl.kt = take(d.hd * d.t_pad_n);                // int8  [hd][t_pad_n]
    sl.v = take(d.t_pad_n * d.hd);                 // int8  [t_pad_n][hd]
    sl.scores = take(d.t_pad_m * d.t_pad_n * 4u);  // int32 [t_pad_m][t_pad_n]
    sl.p = take(d.t_pad_m * d.t_pad_n);            // int8  [t_pad_m][t_pad_n]
    sl.den = take(d.t_pad_m * 4u);                 // int32 [t_pad_m]
    sl.c2 = take(d.t_pad_m * d.hd * 4u);           // int32 [t_pad_m][hd]
    sl.ctx = take(d.t_pad_m * d.hd);               // int8  [t_pad_m][hd], the output
    sl.cxm = take(d.hd * 4u);                      // int32 [hd], this head's ctx M
    sl.shift = 12u;
    while ((1u << sl.shift) < off) ++sl.shift;
    return sl;
}

// Stage one head into its slot: Q is already gathered at slot + sl.q (T rows);
// this zeroes its pad rows, transposes K and pads V out of the caller's
// [T][hd] head buffers, and copies the head's ctx M.
inline void stage_slot(FlatMemory& mem, uint32_t slot, const SlotLayout& sl,
                       const DecompDims& d, uint32_t k_base, uint32_t v_base,
                       uint32_t cx_m_src) {
    zero_q_pad(mem, slot + sl.q, d);
    stage_kt(mem, k_base, d, slot + sl.kt);
    stage_v_padded(mem, v_base, d, slot + sl.v);
    for (uint32_t c = 0; c < d.hd; ++c) {
        mem.write32(slot + sl.cxm + c * 4u, mem.read32(cx_m_src + c * 4u));
    }
}

// Run one slot round of n_active heads (slots 0..n_active-1 at slot_base):
// the same four launches as run_head, each carrying the round in its count
// argument's slot word. `k.cx_m_base` is unused (each slot carries its own M).
inline bool run_round(FunctionalModel& model, SimConfig& config, uint64_t max_cycles,
                      const DecompDims& d, const DecompElfs& e, const DecompConsts& k,
                      const SlotLayout& sl, uint32_t slot_base, uint32_t n_active,
                      std::vector<LaunchResult>* out) {
    auto word = [&](uint32_t count) { return GPU_SLOT_WORD(count, sl.shift, n_active); };
    const uint32_t b = slot_base;
    struct Launch {
        const std::string* elf;
        std::array<uint32_t, 6> args;
        uint32_t warps;   // 0 = keep the caller's count
    };
    const Launch launches[kNumStages] = {
        {&e.mm_s, {b + sl.q, b + sl.kt, b + sl.scores, word(d.t_pad_m), d.t_pad_n, d.hd}, 0u},
        {&e.softmax,
         {b + sl.scores, b + sl.p, b + sl.den, static_cast<uint32_t>(k.score_m),
          SC_ARG4(k.score_s, d.t_pad_n), word(d.t_len)},
         0u},
        {&e.mm_pv, {b + sl.p, b + sl.v, b + sl.c2, word(d.t_pad_m), d.hd, d.t_pad_n}, kPvWarps},
        {&e.epilog, {b + sl.c2, b + sl.den, b + sl.ctx, b + sl.cxm, k.cx_s, word(d.t_len)}, 0u},
    };
    const uint32_t caller_warps = config.num_warps;
    for (int i = 0; i < kNumStages; ++i) {
        const Launch& l = launches[i];
        if (l.warps != 0u) config.num_warps = l.warps;
        const LaunchResult lr =
            gpu_sim::run_launch(model, config, LaunchStep{*l.elf, l.args, max_cycles});
        config.num_warps = caller_warps;
        if (out != nullptr) out->push_back(lr);
        if (!lr.ok()) return false;
    }
    return true;
}

}  // namespace gpt2_attn

#endif  // GPT2_ATTN_DECOMPOSED_H
