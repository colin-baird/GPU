// ============================================================================
// gpt2_decode_synth.h — the ONE synthetic-small decode fixture + host golden
// shared by every synth-mode GPT-2 decode bench (gpt2_decode_cc_bench,
// gpt2_decode_gen_cc_bench, gpt2_decode_batch_cc_bench).
//
// WHY IT EXISTS. The three benches each need the SAME deterministic 2-layer /
// d_model=128 fixture — the same weight and constant images at the same seeds —
// because their goldens are stated over those exact numbers. Three copies of the
// seed table is a landmine: change one seed and the other benches' goldens
// silently diverge from it while every gate still passes. So the fixture lives
// here once:
//
//   * the fixed-point constants (shifts, requant/resid/embedding multipliers),
//   * build_synth_fixture(): the DRAM allocation + gpt2_synth:: generator calls
//     with their seeds, returning device bases AND host mirrors,
//   * make_layers(): the LayerRT table those buffers describe,
//   * synth_golden_trace(): the full host-side reference trace for one prompt —
//     prefill (T rows) then N single-row decode steps over a KV mirror.
//
// ALLOCATION ORDER IS PART OF THE CONTRACT. build_synth_fixture() takes the
// caller's bump allocator and calls it in a fixed order, so every bench's DRAM
// map is exactly what it was when the fixture was inlined. `with_head` selects
// whether the lm_head / ln_f / embedding-table group is allocated at all: the
// KV-init bench (gpt2_decode_cc_bench) has no head and no embedding, and must
// not have those allocations inserted into its map.
//
// GOLDEN SHAPE. synth_golden_trace() returns a StreamTrace whose entry 0 is the
// PREFILL result (last prompt row's logits + argmax) and entry k the k-th decode
// step. The batched bench consumes it per stream; the single-stream generation
// bench is exactly the B = 1 case (its `--steps N` counts the prefill as g[0], so
// it asks for N-1 decode steps).
//
// This is TEST FIXTURE + REFERENCE code: the per-stage arithmetic itself lives
// once in tests/common/gpt2_stage_goldens.h (namespace gpt2_golden) and the
// per-buffer generators once in tests/gpt2_prefill_cc/gpt2_prefill_synth.h
// (namespace gpt2_synth); this header only composes them.
//
// Header-only, C++17. Names live in namespace gpt2_decode_synth.
// ============================================================================
#ifndef GPT2_DECODE_SYNTH_H
#define GPT2_DECODE_SYNTH_H

#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/memory.h"

#include "../common/gpt2_stage_goldens.h"
#include "gpt2_decode_batch.h"
#include "gpt2_prefill_chain.h"
#include "gpt2_layout.h"
#include "gpt2_prefill_synth.h"

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace gpt2_decode_synth {

using gpu_sim::FlatMemory;
using gpu_sim::LookupTable;
using gpt2_chain::LayerRT;
using gpt2_decode_batch::StreamTrace;
// SFU function ids + the recipe-locked LN fixed-point layout (gpt2_prefill_chain.h).
using gpt2_chain::kFidExp2Neg;
using gpt2_chain::kFidGelu;
using gpt2_chain::kFidRecipNorm;
using gpt2_chain::kFidRsqrt;
using gpt2_chain::kLnP;
using gpt2_chain::kLnQ;

// ---- the synthetic-small geometry ------------------------------------------
// T is the prompt length (== GPT2_DECODE_PROMPT) and T_MAX the KV-cache depth;
// the rest mirror a scaled-down GPT-2 block.
struct SynthDims {
    uint32_t C, QKV_N, FF, NL, NHEAD, HD, VOCAB, T, T_MAX;
};

// ---- fixed-point constants --------------------------------------------------
// qkv/proj/fc2/gelu shifts sit in the fused-epilog hi range [33,63] and fc1 in
// the lo range [1,31] (matmul_fused_params.h contract), mirroring the real
// manifest ranges. The embedding rescale is exact wte*8 + wpe*4 (moderate int16
// range, no saturation). The goldens compose with these same constants.
constexpr uint32_t kLnS = 30, kQkvS = 33, kProjS = 33, kFc1S = 20, kGeluS = 33, kFc2S = 33;
constexpr uint32_t kEps = 0;
constexpr int32_t kScoreM = 1632463904;
constexpr uint32_t kScoreS = 30, kCtxS = 45;
constexpr int32_t kResid1H = 1077045, kResid1A = 1077748313;
constexpr uint32_t kResid1S = 22;
constexpr int32_t kResid2H = 764720, kResid2A = 1075888625;
constexpr uint32_t kResid2S = 22;
constexpr int32_t kEmbM1 = 33554432, kEmbM2 = 16777216;
constexpr uint32_t kEmbS = 22;

// ---- per-layer device bases / host mirrors ----------------------------------
struct LayerWeightBufs { uint32_t qkv, proj, fc1, fc2; };
struct LayerConstBufs {
    uint32_t ln1_mln, ln1_bq, ln2_mln, ln2_bq, qkv_bias, qkv_M, proj_bias, proj_M,
             fc1_bias, fc1_M, gelu_M, fc2_bias, fc2_M, ctx_M;
};
struct HostWeights { std::vector<int8_t> qkv, proj, fc1, fc2; };
struct HostConsts {
    std::vector<int32_t> ln1_mln, ln1_bq, ln2_mln, ln2_bq, qkv_bias, qkv_M, proj_bias,
        proj_M, fc1_bias, fc1_M, gelu_M, fc2_bias, fc2_M, ctx_M;
};

// Everything a synth bench needs to drive the device AND compose a host golden.
// The head/embedding group (lm_wt .. wpe_host) is populated only when the
// fixture was built `with_head`.
struct Fixture {
    SynthDims d{};
    std::vector<LayerWeightBufs> lw;
    std::vector<LayerConstBufs> lc;
    std::vector<HostWeights> hw;
    std::vector<HostConsts> hc;
    uint32_t lm_wt = 0, lnf_mln = 0, lnf_bq = 0, wte_base = 0, wpe_base = 0;
    std::vector<int8_t> lm_host, wte_host, wpe_host;
    std::vector<int32_t> lnf_mln_h, lnf_bq_h;
};

// The caller's bump allocator: bytes -> base address.
using Alloc = std::function<uint32_t(uint32_t)>;

// A placed fixture (`place_weights`) takes its matmul weights from HBM slice 1
// (gpt2_synth::Slice1Alloc); the bench sizes memory with
// gpt2_synth::synth_memory_bytes().

// Allocate and fill the synthetic weight/constant images. Calls `alloc` in this
// exact order (see ALLOCATION ORDER above):
//   per layer: qkv, proj, fc1, fc2 weights
//   [with_head] lm_head weight
//   per layer: the 14 constant buffers
//   [with_head] lnf_mln, lnf_bq, wte table, wpe table
inline Fixture build_synth_fixture(FlatMemory& mem, const Alloc& alloc, const SynthDims& d,
                                   bool with_head, bool place_weights = false) {
    using namespace gpt2_synth;
    Slice1Alloc slice1_bump;
    const Alloc slice1 = [&slice1_bump](uint32_t bytes) { return slice1_bump(bytes); };
    const Alloc& alloc_wt = place_weights ? slice1 : alloc;
    Fixture fx;
    fx.d = d;
    fx.lw.resize(d.NL);
    fx.lc.resize(d.NL);
    fx.hw.resize(d.NL);
    fx.hc.resize(d.NL);

    for (uint32_t L = 0; L < d.NL; ++L) {
        fx.lw[L].qkv = alloc_wt(d.C * d.QKV_N);
        fx.lw[L].proj = alloc_wt(d.C * d.C);
        fx.lw[L].fc1 = alloc_wt(d.C * d.FF);
        fx.lw[L].fc2 = alloc_wt(d.FF * d.C);
    }
    if (with_head) fx.lm_wt = alloc_wt(d.C * d.VOCAB);
    for (uint32_t L = 0; L < d.NL; ++L) {
        fx.lc[L] = {alloc(d.C * 4),     alloc(d.C * 4),     alloc(d.C * 4),
                    alloc(d.C * 4),     alloc(d.QKV_N * 4), alloc(d.QKV_N * 4),
                    alloc(d.C * 4),     alloc(d.C * 4),     alloc(d.FF * 4),
                    alloc(d.FF * 4),    alloc(d.FF * 4),    alloc(d.C * 4),
                    alloc(d.C * 4),     alloc(d.C * 4)};
    }
    if (with_head) {
        fx.lnf_mln = alloc(d.C * 4);
        fx.lnf_bq = alloc(d.C * 4);
        fx.wte_base = alloc(d.VOCAB * d.C);
        fx.wpe_base = alloc(d.T_MAX * d.C);
    }

    for (uint32_t L = 0; L < d.NL; ++L) {
        gen_wt(mem, fx.lw[L].qkv, d.C, d.QKV_N, 0x1000u + L * 7u, fx.hw[L].qkv);
        gen_wt(mem, fx.lw[L].proj, d.C, d.C, 0x2000u + L * 7u, fx.hw[L].proj);
        gen_wt(mem, fx.lw[L].fc1, d.C, d.FF, 0x3000u + L * 7u, fx.hw[L].fc1);
        gen_wt(mem, fx.lw[L].fc2, d.FF, d.C, 0x4000u + L * 7u, fx.hw[L].fc2);
        gen_lnmln(mem, fx.lc[L].ln1_mln, d.C, 0x11u + L, fx.hc[L].ln1_mln);
        gen_lnbq(mem, fx.lc[L].ln1_bq, d.C, 0x12u + L, fx.hc[L].ln1_bq);
        gen_lnmln(mem, fx.lc[L].ln2_mln, d.C, 0x13u + L, fx.hc[L].ln2_mln);
        gen_lnbq(mem, fx.lc[L].ln2_bq, d.C, 0x14u + L, fx.hc[L].ln2_bq);
        gen_bias(mem, fx.lc[L].qkv_bias, d.QKV_N, 0x21u + L, fx.hc[L].qkv_bias);
        gen_M(mem, fx.lc[L].qkv_M, d.QKV_N, 0x22u + L, fx.hc[L].qkv_M);
        gen_bias(mem, fx.lc[L].proj_bias, d.C, 0x23u + L, fx.hc[L].proj_bias);
        gen_M(mem, fx.lc[L].proj_M, d.C, 0x24u + L, fx.hc[L].proj_M);
        gen_bias(mem, fx.lc[L].fc1_bias, d.FF, 0x25u + L, fx.hc[L].fc1_bias);
        gen_M(mem, fx.lc[L].fc1_M, d.FF, 0x26u + L, fx.hc[L].fc1_M);
        gen_M(mem, fx.lc[L].gelu_M, d.FF, 0x27u + L, fx.hc[L].gelu_M);
        gen_bias(mem, fx.lc[L].fc2_bias, d.C, 0x28u + L, fx.hc[L].fc2_bias);
        gen_M(mem, fx.lc[L].fc2_M, d.C, 0x29u + L, fx.hc[L].fc2_M);
        gen_M(mem, fx.lc[L].ctx_M, d.C, 0x2Au + L, fx.hc[L].ctx_M);
    }
    if (with_head) {
        gen_wt(mem, fx.lm_wt, d.C, d.VOCAB, 0x5000u, fx.lm_host);
        gen_lnmln(mem, fx.lnf_mln, d.C, 0x31u, fx.lnf_mln_h);
        gen_lnbq(mem, fx.lnf_bq, d.C, 0x32u, fx.lnf_bq_h);
        fx.wte_host.resize(static_cast<size_t>(d.VOCAB) * d.C);
        fx.wpe_host.resize(static_cast<size_t>(d.T_MAX) * d.C);
        for (uint32_t v = 0; v < d.VOCAB; ++v) {
            for (uint32_t c = 0; c < d.C; ++c) {
                const int8_t w = sy_i8(0x6000u + v * 131u + c * 977u);
                fx.wte_host[v * d.C + c] = w;
                mem.write8(fx.wte_base + v * d.C + c, static_cast<uint8_t>(w));
            }
        }
        for (uint32_t t = 0; t < d.T_MAX; ++t) {
            for (uint32_t c = 0; c < d.C; ++c) {
                const int8_t w = sy_i8(0x7000u + t * 131u + c * 977u);
                fx.wpe_host[t * d.C + c] = w;
                mem.write8(fx.wpe_base + t * d.C + c, static_cast<uint8_t>(w));
            }
        }
    }
    return fx;
}

// The per-layer chain descriptor table the fixture's buffers describe.
inline std::vector<LayerRT> make_layers(const Fixture& fx) {
    std::vector<LayerRT> layers(fx.d.NL);
    for (uint32_t L = 0; L < fx.d.NL; ++L) {
        layers[L] = LayerRT{
            fx.lc[L].ln1_mln, fx.lc[L].ln1_bq, kLnS, kEps,
            fx.lw[L].qkv, fx.lc[L].qkv_bias, fx.lc[L].qkv_M, kQkvS,
            kScoreM, kScoreS, kCtxS, fx.lc[L].ctx_M,
            fx.lw[L].proj, fx.lc[L].proj_bias, fx.lc[L].proj_M, kProjS,
            kResid1H, kResid1A, kResid1S,
            fx.lc[L].ln2_mln, fx.lc[L].ln2_bq, kLnS, kEps,
            fx.lw[L].fc1, fx.lc[L].fc1_bias, fx.lc[L].fc1_M, kFc1S,
            fx.lc[L].gelu_M, kGeluS,
            fx.lw[L].fc2, fx.lc[L].fc2_bias, fx.lc[L].fc2_M, kFc2S,
            kResid2H, kResid2A, kResid2S,
        };
    }
    return layers;
}

// Deterministic synthetic prompt for stream `s` (the stream index enters the
// mix, so a multi-stream batch's per-stream cross-checks are not trivially
// satisfied by identical work). Stream 0's prompt is the single-stream benches'
// prompt, so B = 1 batched and single-stream runs agree by construction.
inline std::vector<uint32_t> synth_prompt(const SynthDims& d, uint32_t s) {
    std::vector<uint32_t> pr(d.T);
    for (uint32_t t = 0; t < d.T; ++t) {
        pr[t] = gpt2_synth::sy_mix(0x8000u + s * 0x9E3779B9u + t * 2654435761u) % d.VOCAB;
    }
    return pr;
}

// Full host-side reference trace for ONE prompt: entry 0 is the prefill result
// (last prompt row's int32 logits + argmax), entry k the k-th decode step. The
// KV mirror carries prompt positions 0..T-1 and each step appends at T+k-1,
// exactly as the device cache does.
inline StreamTrace synth_golden_trace(const Fixture& fx, const LookupTable& sfu,
                                      const std::vector<uint32_t>& prompt, uint32_t n_decode) {
    using namespace gpt2_golden;
    const uint32_t C = fx.d.C, QKV_N = fx.d.QKV_N, FF = fx.d.FF, NL = fx.d.NL;
    const uint32_t NHEAD = fx.d.NHEAD, HD = fx.d.HD, VOCAB = fx.d.VOCAB;
    const uint32_t T = fx.d.T, T_MAX = fx.d.T_MAX;

    auto ln_row = [&](const int16_t* x, const std::vector<int32_t>& mln,
                      const std::vector<int32_t>& bq, uint32_t s, int8_t* out) {
        ln_reference_row(x, C, kLnP, kLnQ, mln.data(), bq.data(), s, kEps, sfu, kFidRsqrt, out);
    };

    StreamTrace tr;
    // KV mirror per layer: K and V, int8 [NHEAD][T_MAX][HD] LOGICAL row-major.
    // (The device cache is tile-major/swizzled; this host mirror is the logical
    // view the golden reference consumes, so it is deliberately not tiled.)
    std::vector<std::vector<int8_t>> Kmir(
        NL, std::vector<int8_t>(static_cast<size_t>(NHEAD) * T_MAX * HD, 0));
    std::vector<std::vector<int8_t>> Vmir(
        NL, std::vector<int8_t>(static_cast<size_t>(NHEAD) * T_MAX * HD, 0));

    // ---- prefill: embedding -> NL blocks -> ln_f -> lm_head -> entry 0 ------
    std::vector<int16_t> gr(static_cast<size_t>(T) * C);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t c = 0; c < C; ++c)
            gr[t * C + c] = resid_add16_elem(static_cast<int16_t>(fx.wte_host[prompt[t] * C + c]),
                                             fx.wpe_host[t * C + c], kEmbM1, kEmbM2, kEmbS);
    for (uint32_t L = 0; L < NL; ++L) {
        const HostWeights& w = fx.hw[L];
        const HostConsts& c0 = fx.hc[L];
        std::vector<int8_t> pln(T * C);
        for (uint32_t t = 0; t < T; ++t)
            ln_row(&gr[t * C], c0.ln1_mln, c0.ln1_bq, kLnS, &pln[t * C]);
        std::vector<int32_t> qc(T * QKV_N);
        matmul_i32(pln.data(), w.qkv.data(), T, QKV_N, C, qc.data());
        std::vector<int8_t> q8(T * QKV_N);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < QKV_N; ++c)
            q8[t * QKV_N + c] =
                requant_plain_elem(qc[t * QKV_N + c], c0.qkv_bias[c], c0.qkv_M[c], kQkvS);
        for (uint32_t h = 0; h < NHEAD; ++h) for (uint32_t t = 0; t < T; ++t)
            for (uint32_t d = 0; d < HD; ++d) {
                Kmir[L][(h * T_MAX + t) * HD + d] = q8[t * QKV_N + 1u * C + h * HD + d];
                Vmir[L][(h * T_MAX + t) * HD + d] = q8[t * QKV_N + 2u * C + h * HD + d];
            }
        std::vector<int8_t> gctx(T * C);
        for (uint32_t h = 0; h < NHEAD; ++h) {
            std::vector<int8_t> qh(T * HD), kh(T * HD), vh(T * HD), ch(T * HD);
            for (uint32_t t = 0; t < T; ++t) for (uint32_t d = 0; d < HD; ++d) {
                qh[t * HD + d] = q8[t * QKV_N + 0u * C + h * HD + d];
                kh[t * HD + d] = q8[t * QKV_N + 1u * C + h * HD + d];
                vh[t * HD + d] = q8[t * QKV_N + 2u * C + h * HD + d];
            }
            attention_head_reference(qh.data(), kh.data(), vh.data(), T, HD, sfu, kFidExp2Neg,
                                     kFidRecipNorm, kScoreM, kScoreS, &c0.ctx_M[h * HD], kCtxS,
                                     ch.data());
            for (uint32_t t = 0; t < T; ++t) for (uint32_t d = 0; d < HD; ++d)
                gctx[t * C + h * HD + d] = ch[t * HD + d];
        }
        std::vector<int32_t> pc(T * C);
        matmul_i32(gctx.data(), w.proj.data(), T, C, C, pc.data());
        std::vector<int8_t> ao(T * C);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < C; ++c)
            ao[t * C + c] = requant_plain_elem(pc[t * C + c], c0.proj_bias[c], c0.proj_M[c], kProjS);
        std::vector<int16_t> r1(T * C);
        for (uint32_t i = 0; i < T * C; ++i)
            r1[i] = resid_add16_elem(gr[i], ao[i], kResid1H, kResid1A, kResid1S);
        std::vector<int8_t> pln2(T * C);
        for (uint32_t t = 0; t < T; ++t)
            ln_row(&r1[t * C], c0.ln2_mln, c0.ln2_bq, kLnS, &pln2[t * C]);
        std::vector<int32_t> f1(T * FF);
        matmul_i32(pln2.data(), w.fc1.data(), T, FF, C, f1.data());
        std::vector<int8_t> glv(T * FF);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < FF; ++c)
            glv[t * FF + c] = requant_gelu_elem(f1[t * FF + c], c0.fc1_bias[c], c0.fc1_M[c], kFc1S,
                                                c0.gelu_M[c], kGeluS, sfu, kFidGelu);
        std::vector<int32_t> f2(T * C);
        matmul_i32(glv.data(), w.fc2.data(), T, C, FF, f2.data());
        std::vector<int8_t> mo(T * C);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < C; ++c)
            mo[t * C + c] = requant_plain_elem(f2[t * C + c], c0.fc2_bias[c], c0.fc2_M[c], kFc2S);
        for (uint32_t i = 0; i < T * C; ++i)
            gr[i] = resid_add16_elem(r1[i], mo[i], kResid2H, kResid2A, kResid2S);
    }
    std::vector<int8_t> glnf(T * C);
    for (uint32_t t = 0; t < T; ++t)
        ln_row(&gr[t * C], fx.lnf_mln_h, fx.lnf_bq_h, kLnS, &glnf[t * C]);
    std::vector<int32_t> gl_pf(T * VOCAB);
    matmul_i32(glnf.data(), fx.lm_host.data(), T, VOCAB, C, gl_pf.data());
    {
        const int32_t* r = &gl_pf[(T - 1u) * VOCAB];
        tr.logits.emplace_back(r, r + VOCAB);
        int32_t best = INT32_MIN; uint32_t bid = 0;
        for (uint32_t v = 0; v < VOCAB; ++v) if (r[v] > best) { best = r[v]; bid = v; }
        tr.ids.push_back(bid);
    }

    // ---- decode steps: single-row block over the KV mirror -----------------
    std::vector<int16_t> rrow(C);
    for (uint32_t k = 1; k <= n_decode; ++k) {
        const uint32_t fed = tr.ids[k - 1u];
        const uint32_t pos = T + k - 1u, t_cur = T + k;
        for (uint32_t c = 0; c < C; ++c)
            rrow[c] = resid_add16_elem(static_cast<int16_t>(fx.wte_host[fed * C + c]),
                                       fx.wpe_host[pos * C + c], kEmbM1, kEmbM2, kEmbS);
        for (uint32_t L = 0; L < NL; ++L) {
            const HostWeights& w = fx.hw[L];
            const HostConsts& c0 = fx.hc[L];
            std::vector<int8_t> pln(C);
            ln_row(rrow.data(), c0.ln1_mln, c0.ln1_bq, kLnS, pln.data());
            std::vector<int32_t> qc(QKV_N);
            matmul_i32(pln.data(), w.qkv.data(), 1, QKV_N, C, qc.data());
            std::vector<int8_t> qrow(QKV_N);
            for (uint32_t c = 0; c < QKV_N; ++c)
                qrow[c] = requant_plain_elem(qc[c], c0.qkv_bias[c], c0.qkv_M[c], kQkvS);
            for (uint32_t h = 0; h < NHEAD; ++h) for (uint32_t d = 0; d < HD; ++d) {
                Kmir[L][(h * T_MAX + pos) * HD + d] = qrow[1u * C + h * HD + d];
                Vmir[L][(h * T_MAX + pos) * HD + d] = qrow[2u * C + h * HD + d];
            }
            std::vector<int8_t> ctxrow(C);
            for (uint32_t h = 0; h < NHEAD; ++h) {
                attention_decode_row_reference(&qrow[h * HD], &Kmir[L][h * T_MAX * HD],
                                               &Vmir[L][h * T_MAX * HD], t_cur, HD, sfu,
                                               kFidExp2Neg, kFidRecipNorm, kScoreM, kScoreS,
                                               &c0.ctx_M[h * HD], kCtxS, &ctxrow[h * HD]);
            }
            std::vector<int32_t> pc(C);
            matmul_i32(ctxrow.data(), w.proj.data(), 1, C, C, pc.data());
            std::vector<int8_t> ao(C);
            for (uint32_t c = 0; c < C; ++c)
                ao[c] = requant_plain_elem(pc[c], c0.proj_bias[c], c0.proj_M[c], kProjS);
            std::vector<int16_t> r1(C);
            for (uint32_t c = 0; c < C; ++c)
                r1[c] = resid_add16_elem(rrow[c], ao[c], kResid1H, kResid1A, kResid1S);
            std::vector<int8_t> pln2(C);
            ln_row(r1.data(), c0.ln2_mln, c0.ln2_bq, kLnS, pln2.data());
            std::vector<int32_t> f1(FF);
            matmul_i32(pln2.data(), w.fc1.data(), 1, FF, C, f1.data());
            std::vector<int8_t> glv(FF);
            for (uint32_t c = 0; c < FF; ++c)
                glv[c] = requant_gelu_elem(f1[c], c0.fc1_bias[c], c0.fc1_M[c], kFc1S,
                                           c0.gelu_M[c], kGeluS, sfu, kFidGelu);
            std::vector<int32_t> f2(C);
            matmul_i32(glv.data(), w.fc2.data(), 1, C, FF, f2.data());
            std::vector<int8_t> mo(C);
            for (uint32_t c = 0; c < C; ++c)
                mo[c] = requant_plain_elem(f2[c], c0.fc2_bias[c], c0.fc2_M[c], kFc2S);
            for (uint32_t c = 0; c < C; ++c)
                rrow[c] = resid_add16_elem(r1[c], mo[c], kResid2H, kResid2A, kResid2S);
        }
        std::vector<int8_t> lnfrow(C);
        ln_row(rrow.data(), fx.lnf_mln_h, fx.lnf_bq_h, kLnS, lnfrow.data());
        std::vector<int32_t> logit(VOCAB);
        matmul_i32(lnfrow.data(), fx.lm_host.data(), 1, VOCAB, C, logit.data());
        int32_t best = INT32_MIN; uint32_t bid = 0;
        for (uint32_t v = 0; v < VOCAB; ++v) if (logit[v] > best) { best = logit[v]; bid = v; }
        tr.logits.push_back(logit);
        tr.ids.push_back(bid);
    }
    return tr;
}

}  // namespace gpt2_decode_synth

#endif  // GPT2_DECODE_SYNTH_H
