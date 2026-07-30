// ============================================================================
// gpt2_generate_cc_bench.cpp — GPT-2 124M greedy completion of an ARBITRARY
// user prompt on the simulator, with the per-stage cycle breakdown.
//
// This is the demo sibling of gpt2_decode_gen_cc_bench: same prefill chain,
// same run_decode_step loop, same KV cache — but the prompt comes from a file
// of int32 token ids instead of the committed 64-token study prompt, so there
// is NO golden to gate against and the bench reports instead of verifying.
// (tools/gpt2_generate.py drives it end to end: text -> BPE ids -> this bench
// -> ids -> text, with an optional cross-check against the Phase-0 fixed-point
// model in tools/gpt2_model.py.)
//
// PROMPT LENGTH. Any length the model can position-encode is accepted
// (project-plans/firmly-braiding-finch.md P5 lifted the decode side's fixed
// T = 64 / depth 96; the demo's own documented limits are P8's item, so what is
// stated here is what the code now does):
//   * L <= 64 is PADDED to 64 with `--pad-id` and the logits are read from row
//     L-1, which keeps the strongest configuration — the fused single-launch
//     attention_head kernel, built for exactly ATTN_T rows. The padding is exact,
//     not an approximation: attention is causal and every other stage (LayerNorm,
//     requant, residual, GELU) is per-row, so row L-1 cannot depend on rows >= L.
//     The padded rows' K/V land in the cache at positions L..63, where decode step
//     k overwrites position L+k-1 before any attention reads it (attention at step
//     k covers positions < T_cur = L+k).
//   * L > 64 prefills at T = L exactly, on the DECOMPOSED attention arm (Phase 3).
//     No padding, so no pad-id argument applies.
//
// The KV cache depth is sized at RUNTIME for this run: t_max = the 16-granular pad
// of max(prefill T, L + steps - 1), the tile-major layout's granularity.
//
// LIMITS (budgets, not kernel shapes):
//   prompt      1..1024 tokens   (the wpe position-embedding extent) AND the
//                                prefill scratch map must fit 512 MiB
//   prompt+gen  the KV cache + score/P scratch must fit above GPT2_KV_BASE
//                                (gpt2_kv_budget_fits(); the full 1024 at B = 1)
//
// GATES (optional; the bench reports rather than verifies without them):
//   --expect-first=ID        the prefill argmax g[0]
//   --ref-ids-file=F         int32 expected generated ids (all `steps` of them)
//   --ref-logits-trace=F     int32 [steps][vocab_true] per-step logits rows,
//                            compared BIT-EXACT (tools/gpt2_model.py gen-ref
//                            --logits-trace-out writes it; tools/gpt2_generate.py
//                            --verify-logits wires both up)
//
// REAL-ONLY: needs models/gpt2/artifacts/ (weights + manifest). SKIPs (77)
// otherwise. Greedy argmax only — the decode goldens' determinism story.
//
// USAGE
//   gpt2_generate_cc_bench --prompt-file=<ids.bin> [--prompt-len=L] [--steps=N]
//                          [--pad-id=50256] [--expect-first=ID] [--json]
//                          [--num-warps=N] [--memory-backend=...] ...
//   `ids.bin` is raw int32 token ids (the study prompt's study_tokens.bin is a
//   valid input); --prompt-len truncates it to its first L ids.
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch, 77 skip.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"

#include "../common/launch_sequencer.h"
#include "attention_decode_params.h"
#include "attention_head_params.h"
#include "gpt2_decode_layout.h"
#include "gpt2_decode_step.h"
#include "gpt2_prefill_chain.h"
#include "requant_epilog_params.h"

#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#if defined(GPT2_HAVE_MANIFEST)
#include "gpt2_layout.h"
#include "gpt2_manifest.h"
#include "gpt2_layer_consts.h"
#include "gpt2_prefill_layout.h"
#include "gpt2_decode_prefill.h"   // shared real-weight prefill (weights, embed, blocks, head)
#endif

using namespace gpu_sim;
using namespace gpt2_chain;

namespace {

// ---- bench-local flags (stripped before the shared parser, which rejects
// unknown arguments) --------------------------------------------------------
struct GenArgs {
    std::string prompt_file;
    uint32_t prompt_len = 0;      // 0 = use the whole file
    uint32_t steps = 32;          // tokens to generate, including the prefill argmax
    uint32_t pad_id = 50256;      // GPT-2 <|endoftext|>
    int64_t expect_first = -1;    // optional gate on g[0] (-1 = report only)
    std::string ref_ids;          // int32 expected generated ids (empty = no gate)
    std::string ref_logits;       // int32 [steps][vocab_true] per-step logits rows
    bool json = false;
};

GenArgs extract_gen_args(int& argc, char* argv[]) {
    GenArgs g;
    int w = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--prompt-file=", 0) == 0) {
            g.prompt_file = a.substr(14);
        } else if (a.rfind("--prompt-len=", 0) == 0) {
            g.prompt_len = static_cast<uint32_t>(std::stoul(a.substr(13), nullptr, 0));
        } else if (a.rfind("--steps=", 0) == 0) {
            g.steps = static_cast<uint32_t>(std::stoul(a.substr(8), nullptr, 0));
        } else if (a.rfind("--pad-id=", 0) == 0) {
            g.pad_id = static_cast<uint32_t>(std::stoul(a.substr(9), nullptr, 0));
        } else if (a.rfind("--expect-first=", 0) == 0) {
            g.expect_first = static_cast<int64_t>(std::stoll(a.substr(15), nullptr, 0));
        } else if (a.rfind("--ref-ids-file=", 0) == 0) {
            g.ref_ids = a.substr(15);
        } else if (a.rfind("--ref-logits-trace=", 0) == 0) {
            g.ref_logits = a.substr(19);
        } else if (a == "--json") {
            g.json = true;
        } else {
            argv[w++] = argv[i];
        }
    }
    argc = w;
    return g;
}

// Raw int32 token-id file -> ids. Rejects an empty/odd-sized file up front so a
// bad path fails before the (minutes-long) prefill rather than after it.
std::vector<int32_t> read_token_ids(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) throw std::runtime_error("cannot open prompt file " + path);
    const std::streamoff bytes = f.tellg();
    if (bytes <= 0 || (bytes % 4) != 0) {
        throw std::runtime_error("prompt file " + path + " is not a non-empty int32 id array");
    }
    std::vector<int32_t> ids(static_cast<size_t>(bytes) / 4u);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(ids.data()), bytes);
    return ids;
}

}  // namespace

#if defined(GPT2_HAVE_MANIFEST)
namespace {

// Zero rows 1..63 of a [*][row_bytes] int8 A-staging buffer (row 0 written live
// each step by the 1-row kernels; the M-padded decode matmuls read up to 64 rows,
// so rows beyond kMPad are never an operand and need no zeroing).
void zero_pad_rows(FlatMemory& mem, uint32_t base, uint32_t row_bytes) {
    for (uint32_t r = 1; r < gpt2_decode_step::kMPad; ++r) {
        const uint32_t rb = base + r * row_bytes;
        for (uint32_t i = 0; i < row_bytes; ++i) mem.write8(rb + i, 0);
    }
}

// One int32 array from a file, size-checked (a bad reference must fail before the
// minutes-long run, not after it).
std::vector<int32_t> read_i32(const std::string& path, size_t count) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) throw std::runtime_error("cannot open " + path);
    const size_t bytes = static_cast<size_t>(f.tellg());
    if (bytes != count * 4u) {
        throw std::runtime_error("size mismatch on " + path + ": got " +
                                 std::to_string(bytes) + " expected " +
                                 std::to_string(count * 4u));
    }
    std::vector<int32_t> v(count);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
    return v;
}

// One int32 logits row (vocab_true columns) against the reference, reporting the
// first few differences. Returns the mismatch count.
uint32_t compare_logits_row(FlatMemory& mem, uint32_t row_base, const int32_t* ref,
                            uint32_t step) {
    uint32_t mism = 0;
    for (uint32_t v = 0; v < gpt2_prefill::kVocabTrue; ++v) {
        const int32_t got = static_cast<int32_t>(mem.read32(row_base + v * 4u));
        if (got != ref[v]) {
            if (mism < 4u) {
                std::cerr << "  step " << step << " logit mismatch at " << v
                          << ": reference " << ref[v] << " got " << got << "\n";
            }
            ++mism;
        }
    }
    return mism;
}

int run_generate(const Options& opt, const GenArgs& ga) {
    using namespace gpt2_prefill;
    using namespace gpt2_decode_step;

    const std::string dir = opt.artifacts_dir;
    const std::string bin = dir + "/gpt2_artifacts.bin";
    if (dir.empty() || file_size_or_absent(bin) == 0) {
        std::cout << "SKIP: gpt2 weights not found (looked in \"" << dir
                  << "\"); generate them with `tools/gpt2_model.py emit models/gpt2`. "
                     "gpt2_generate bench skipped\n";
        return kExitSkip;
    }
    if (ga.prompt_file.empty()) {
        std::cerr << "gpt2_generate: --prompt-file=<int32 ids> is required "
                     "(tools/gpt2_generate.py writes one from text)\n";
        return kExitError;
    }

    // ---- prompt: read, truncate, bound-check --------------------------------
    std::vector<int32_t> ids = read_token_ids(ga.prompt_file);
    if (ga.prompt_len != 0u) {
        if (ga.prompt_len > ids.size()) {
            std::cerr << "gpt2_generate: --prompt-len=" << ga.prompt_len << " exceeds the "
                      << ids.size() << " ids in " << ga.prompt_file << "\n";
            return kExitError;
        }
        ids.resize(ga.prompt_len);
    }
    const uint32_t plen = static_cast<uint32_t>(ids.size());
    for (uint32_t t = 0; t < plen; ++t) {
        if (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= kVocabTrue) {
            std::cerr << "gpt2_generate: prompt id " << ids[t] << " at position " << t
                      << " is outside the true vocab [0, " << kVocabTrue << ")\n";
            return kExitError;
        }
    }
    if (ga.steps < 1u) {
        std::cerr << "gpt2_generate: --steps must be >= 1\n";
        return kExitError;
    }

    // ---- prefill shape: pad to 64 below the fused-attention tile, else exact --
    // L <= 64 keeps the fused attention_head arm (built for exactly ATTN_T rows)
    // by padding; L > 64 prefills at T = L on the decomposed arm. Either way the
    // consumed logits row is plen-1 (causal + per-row: see the header note).
    const bool pad_to_tile = plen <= kT;
    const uint32_t pre_T = pad_to_tile ? kT : plen;
    std::vector<int32_t> prompt(pre_T, static_cast<int32_t>(ga.pad_id));
    for (uint32_t t = 0; t < plen; ++t) prompt[t] = ids[t];
    const uint32_t last_row = plen - 1u;

    gpt2_decode_prefill::PrefillRT prt;
    if (!gpt2_decode_prefill::make_prefill_rt(pre_T, prt)) {
        std::cerr << "gpt2_generate: prompt length " << plen << " is out of budget\n";
        return kExitError;
    }
    const PrefillLayout& lo = prt.lo;
    if (lo.scratch_end > GPT2_KV_BASE) {
        std::cerr << "gpt2_generate: the prefill scratch for T=" << pre_T << " ends at "
                  << lo.scratch_end << ", past the pinned KV cache base " << GPT2_KV_BASE
                  << " (shorten the prompt)\n";
        return kExitError;
    }

    // ---- runtime KV depth ---------------------------------------------------
    // The prefill harvests positions 0..pre_T-1 and decode step k (k = 1..steps-1)
    // feeds g[k-1] at position plen+k-1, so the deepest position touched is
    // max(pre_T, plen + steps - 1) - 1. Pad the depth to the tile-major layout's
    // 16-position granularity, then check the map budget: the 512 MiB map is hard.
    const uint32_t needed = (pre_T > plen + ga.steps - 1u) ? pre_T : plen + ga.steps - 1u;
    const uint32_t t_max = ((needed + GPT2_KV_TILE - 1u) / GPT2_KV_TILE) * GPT2_KV_TILE;
    if (t_max > GPT2_DECODE_T_CEILING) {
        std::cerr << "gpt2_generate: prompt(" << plen << ") + steps(" << ga.steps
                  << ") needs a KV depth of " << t_max << " > the model's context extent "
                  << GPT2_DECODE_T_CEILING << "\n";
        return kExitError;
    }
    if (!gpt2_kv_budget_fits(GPT2_KV_BASE, 1u, kNLayer, kNHead, kHD, t_max, GPT2_MEM_BYTES)) {
        std::cerr << "gpt2_generate: a KV depth of " << t_max
                  << " does not fit the 512 MiB map above " << GPT2_KV_BASE
                  << " (shorten the run)\n";
        return kExitError;
    }
    const uint32_t ad_scratch =
        gpt2_ad_scratch_base(GPT2_KV_BASE, 1u, kNLayer, kNHead, kHD, t_max);

    // ---- references (optional gates) ---------------------------------------
    const std::vector<int32_t> ref_ids =
        ga.ref_ids.empty() ? std::vector<int32_t>() : read_i32(ga.ref_ids, ga.steps);
    const std::vector<int32_t> ref_logits =
        ga.ref_logits.empty()
            ? std::vector<int32_t>()
            : read_i32(ga.ref_logits, static_cast<size_t>(ga.steps) * kVocabTrue);

    // ---- machine ------------------------------------------------------------
    const uint32_t AB = GPT2_ARTIFACT_BASE;
    SimConfig config;
    config.num_warps = opt.num_warps;
    config.external_memory_size_bytes = GPT2_MEM_BYTES;
    config.memory_backend = opt.memory_backend;
    config.dramsim3_config_path = opt.dramsim3_config_path;
    config.validate();
    FunctionalModel model(config);
    load_data(model, bin, AB);
    load_lookup_table(model, SFU_IMAGE_PATH);
    auto& mem = model.memory();

    if (!ga.json) {
        std::cout << "gpt2_generate (real weights): num_warps=" << opt.num_warps
                  << " backend=" << opt.memory_backend << " prompt=" << plen
                  << " tokens steps=" << ga.steps << "\n";
        if (pad_to_tile) {
            std::cout << "  prefill padded to T=" << pre_T << " with id " << ga.pad_id
                      << " (fused attention arm); logits read from row " << last_row
                      << " (causal: rows >= " << plen << " cannot affect it)\n";
        } else {
            std::cout << "  prefill at T=" << pre_T << " (decomposed attention arm), T_padM="
                      << lo.t_pad_m << " T_padN=" << lo.t_pad_n << "; logits row " << last_row
                      << "\n";
        }
        // DECODE attention arm. P7 made the M-padded TMMA arm the default for the
        // BATCHED path, but this demo runs run_decode_step (the B = 1 adapter),
        // which is deliberately pinned to the scalar LOOPED arm to preserve its
        // cycle-identity invariant -- so say so, rather than let a reader assume
        // the batched path's 2.59x attention win applies here. At B = 1 decode is
        // matmul/weight-streaming bound anyway (matmul ~84% of the step), so the
        // tensor arm would move the step ~5%.
        std::cout << "  decode attention arm: looped/scalar (B=1 adapter; the "
                     "M-padded TMMA arm is the default only on the batched path)\n";
        std::cout << "  map: prefill scratch ends at " << lo.scratch_end << "; KV depth "
                  << t_max << " (" << gpt2_kv_stream_bytes(kNLayer, kNHead, kHD, t_max)
                  << " B) + score/P scratch at " << ad_scratch << "\n";
        if (!ref_ids.empty() || !ref_logits.empty()) {
            std::cout << "  gates: " << (ref_ids.empty() ? "" : "ids ")
                      << (ref_logits.empty() ? "" : "per-step logits rows ")
                      << "vs the fixed-point reference\n";
        }
        std::cout << "  pre-transposing weights (12 layers + lm_head)...\n";
    }
    gpt2_decode_prefill::prep_weights(mem, bin, lo);

    // ---- prefill (embedding -> 12 blocks with K/V harvest -> ln_f + lm_head) -
    Agg prefill;
    if (!gpt2_decode_prefill::embed_prompt(model, config, opt, prompt.data(), prt, prefill)) {
        return kExitIncomplete;
    }
    const std::vector<LayerRT> layers = gpt2_decode_prefill::build_layers(AB, lo);
    if (!gpt2_decode_prefill::run_blocks(model, config, opt, layers, prt, GPT2_KV_BASE, t_max,
                                         prefill)) {
        return kExitIncomplete;
    }
    uint32_t logits_row = 0;
    if (!gpt2_decode_prefill::run_head(model, config, opt, prt, prefill, logits_row, last_row)) {
        return kExitIncomplete;
    }

    std::vector<uint32_t> gen_ids;
    gen_ids.reserve(ga.steps);
    gen_ids.push_back(gpt2_decode_prefill::argmax_true_vocab(mem, logits_row));
    if (!ga.json) {
        std::cout << "  prefill cycles (embed + 12 blocks + ln_f + lm_head): " << prefill.cycles
                  << "   g[0]=" << gen_ids[0] << "\n";
    }

    // ---- decode-step setup --------------------------------------------------
    zero_pad_rows(mem, lo.post_ln, kC);
    zero_pad_rows(mem, lo.ctx, kC);
    zero_pad_rows(mem, lo.gelu, kFF);
    zero_pad_rows(mem, lo.lnf, kC);

    const DecodeModel M{
        AB, GPT2_wte_q_OFF, GPT2_wpe_q_OFF,
        GPT2_emb_M16_1, GPT2_emb_M16_2, GPT2_emb_s16,
        lo.lm_wt,
        AB + GPT2_lnf_Mln_OFF, AB + GPT2_lnf_bq_OFF, GPT2_lnf_s, GPT2_lnf_eps_ssq,
        kC, kQkvN, kFF, kVocabPad, kVocabTrue, kNHead, kHD, t_max,
        GPT2_KV_BASE,
        ad_scratch, gpt2_ad_row_stride(t_max),
    };
    const DecodeBufs db{lo.emb_wte, lo.emb_wpe, lo.resid_cur, lo.resid1, lo.post_ln, lo.qkv_c, lo.qkv,
                        lo.ctx, lo.proj_c, lo.attn_out, lo.fc1_c, lo.gelu, lo.fc2_c, lo.mlp_out, lo.lnf,
                        lo.lm_c, lo.attn_params, lo.rq_params};
    const DecodeElfs de{LAYERNORM_FULL_ELF, MATMUL_SHARED_ELF, REQUANT_PLAIN_ELF,
                        REQUANT_GELU_ELF, RESID_ADD16_ELF, ATTENTION_DECODE_ELF,
                        MATMUL_MT16_ELF};

    // ---- generation loop ----------------------------------------------------
    // Per-step int32 logits rows are gated as they are produced (the buffer is
    // overwritten by the next step, so it cannot be deferred to the report).
    uint32_t logit_mism = 0;
    if (!ref_logits.empty()) {
        logit_mism += compare_logits_row(mem, logits_row, ref_logits.data(), 0u);
    }
    Agg gen_total;
    std::vector<uint64_t> step_cycles;
    if (!ga.json && ga.steps > 1u) {
        std::cout << "\nGENERATION (" << (ga.steps - 1u) << " decode steps)\n";
    }
    for (uint32_t k = 1; k < ga.steps; ++k) {
        const uint32_t fed = gen_ids[k - 1u];
        Agg step;
        const StageGate no_gate{};
        const uint32_t got = run_decode_step(model, config, opt, M, layers, db, de,
                                             /*t_prev=*/plen + k - 1u, /*t_cur=*/plen + k, fed,
                                             no_gate, step);
        if (g_failed) {
            std::cerr << "  decode step " << k << ": a launch failed\n";
            return kExitIncomplete;
        }
        gen_ids.push_back(got);
        step_cycles.push_back(step.cycles);
        fold(gen_total, step);
        if (!ga.json) {
            std::cout << "  step " << std::setw(2) << k << " (fed " << std::setw(6) << fed
                      << " @ t=" << (plen + k - 1u) << ", T_cur=" << (plen + k)
                      << "): id=" << std::setw(6) << got << "  cycles=" << step.cycles;
            if (!ref_logits.empty()) {
                const uint32_t mism = compare_logits_row(mem, db.lmC, &ref_logits[static_cast<size_t>(k) * kVocabTrue], k);
                logit_mism += mism;
                std::cout << (mism == 0u ? "  logits BIT-EXACT" : "  logits MISMATCH");
            }
            std::cout << "\n";
        } else if (!ref_logits.empty()) {
            logit_mism += compare_logits_row(mem, db.lmC, &ref_logits[static_cast<size_t>(k) * kVocabTrue], k);
        }
    }

    // ---- reference id gate --------------------------------------------------
    uint32_t id_mism = 0;
    for (size_t k = 0; k < ref_ids.size(); ++k) {
        if (gen_ids[k] != static_cast<uint32_t>(ref_ids[k])) {
            if (id_mism < 4u) {
                std::cerr << "  id mismatch at step " << k << ": reference " << ref_ids[k]
                          << " got " << gen_ids[k] << "\n";
            }
            ++id_mism;
        }
    }

    // ---- report -------------------------------------------------------------
    const uint32_t n_decode = ga.steps - 1u;
    const uint64_t grand = prefill.cycles + gen_total.cycles;
    Agg all = prefill;
    fold(all, gen_total);
    const double cyc_per_tok = static_cast<double>(grand) / static_cast<double>(ga.steps);
    const double cyc_per_dtok =
        n_decode ? static_cast<double>(gen_total.cycles) / n_decode : 0.0;

    if (ga.json) {
        std::cout << "{\n  \"prompt_len\": " << plen << ",\n  \"steps\": " << ga.steps
                  << ",\n  \"num_warps\": " << opt.num_warps << ",\n  \"memory_backend\": \""
                  << opt.memory_backend << "\",\n  \"prompt_ids\": [";
        for (uint32_t t = 0; t < plen; ++t) std::cout << (t ? ", " : "") << ids[t];
        std::cout << "],\n  \"generated_ids\": [";
        for (uint32_t k = 0; k < ga.steps; ++k) std::cout << (k ? ", " : "") << gen_ids[k];
        std::cout << "],\n  \"prefill_cycles\": " << prefill.cycles
                  << ",\n  \"generation_cycles\": " << gen_total.cycles
                  << ",\n  \"total_cycles\": " << grand
                  << ",\n  \"issued_instructions\": " << all.issued
                  << ",\n  \"cycles_per_decode_token\": " << std::fixed << std::setprecision(1)
                  << cyc_per_dtok << ",\n  \"decode_tokens_per_second\": " << std::setprecision(2)
                  << (cyc_per_dtok > 0.0 ? kFabricMHz * 1e6 / cyc_per_dtok : 0.0)
                  << ",\n  \"fabric_mhz\": " << kFabricMHz << ",\n  \"step_cycles\": [";
        for (size_t i = 0; i < step_cycles.size(); ++i) {
            std::cout << (i ? ", " : "") << step_cycles[i];
        }
        std::cout << "],\n  \"class_cycles\": {";
        for (int ci = 0; ci < kNumCls; ++ci) {
            std::cout << (ci ? ", " : "") << "\"" << cls_name(static_cast<Cls>(ci))
                      << "\": " << all.cls_cycles[ci];
        }
        std::cout << "}";
        if (!ref_ids.empty() || !ref_logits.empty()) {
            std::cout << ",\n  \"ref_id_mismatches\": " << id_mism
                      << ",\n  \"ref_logit_mismatches\": " << logit_mism;
        }
        std::cout << "\n}\n";
    } else {
        std::cout << "\nPROMPT_IDS:";
        for (uint32_t t = 0; t < plen; ++t) std::cout << " " << ids[t];
        std::cout << "\nGENERATED_IDS:";
        for (uint32_t k = 0; k < ga.steps; ++k) std::cout << " " << gen_ids[k];
        std::cout << "\n\nCYCLES\n";
        // Only an L <= 64 prompt is padded to the fused-attention tile; a longer one
        // prefills at T = L on the decomposed arm, so do not claim padding for it.
        std::cout << "  prefill (" << plen << "-token prompt, "
                  << (pad_to_tile ? "padded to T=" : "run at T=") << pre_T
                  << "): " << prefill.cycles << "\n";
        std::cout << "  generation (" << n_decode << " decode steps): " << gen_total.cycles
                  << "\n";
        std::cout << "  grand total: " << grand << "  (" << std::fixed << std::setprecision(1)
                  << cyc_per_tok << " cycles per generated token, amortized)\n";
        if (n_decode > 0u) {
            std::cout << "  cycles/decode-token: " << std::setprecision(1) << cyc_per_dtok
                      << "  (~" << std::setprecision(2) << (kFabricMHz * 1e6 / cyc_per_dtok)
                      << " decode-tok/s @ " << kFabricMHz << " MHz)\n";
        }
        std::cout << "  STAGE-CLASS SPLIT (prefill + generation)\n";
        print_class_split(all);
        // canonical metric lines for run_workload_benchmarks.sh
        std::cout << "  cycles: " << grand << "\n";
        std::cout << "  issued instructions: " << all.issued << "\n";
        std::cout << "  SUMMARY gpt2_generate prompt_len=" << plen << " steps=" << ga.steps
                  << " prefill_cycles=" << prefill.cycles << " gen_cycles=" << gen_total.cycles
                  << " total_cycles=" << grand << "\n";
    }

    if (ga.expect_first >= 0 && gen_ids[0] != static_cast<uint32_t>(ga.expect_first)) {
        std::cerr << "gpt2_generate: FAILED — g[0]=" << gen_ids[0] << " expected "
                  << ga.expect_first << "\n";
        return kExitMismatch;
    }
    if (!ga.json && (!ref_ids.empty() || !ref_logits.empty())) {
        std::cout << "  REFERENCE GATE: id mismatches " << id_mism
                  << ", logits-row mismatches " << logit_mism << "\n";
        std::cout << "  SUMMARY gpt2_generate_ref prompt_len=" << plen << " steps=" << ga.steps
                  << " t_max=" << t_max << " id_fail=" << id_mism
                  << " logit_fail=" << logit_mism << "\n";
    }
    if (id_mism != 0u || logit_mism != 0u) {
        std::cerr << "gpt2_generate: FAILED — " << id_mism << " id and " << logit_mism
                  << " logit difference(s) from the fixed-point reference\n";
        return kExitMismatch;
    }
    if (!ga.json) {
        std::cout << "  RESULT gpt2_generate PASS (" << ga.steps << " tokens generated"
                  << ((!ref_ids.empty() || !ref_logits.empty())
                          ? ", bit-exact vs the fixed-point reference)\n"
                          : ")\n");
    }
    return kExitOk;
}

}  // namespace
#endif  // GPT2_HAVE_MANIFEST

int main(int argc, char* argv[]) {
    try {
        const GenArgs gen_args = extract_gen_args(argc, argv);
        // Real weights are the only mode here, so --real is implied: inject it
        // ahead of the shared parser rather than re-deriving its resolve step
        // (the real-mode 8-warp wspec default lives there).
        std::vector<char*> forwarded;
        forwarded.reserve(static_cast<size_t>(argc) + 1u);
        char real_flag[] = "--real";
        forwarded.push_back(argv[0]);
        forwarded.push_back(real_flag);
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) != "--real") forwarded.push_back(argv[i]);
        }
        const Options options = parse_options(static_cast<int>(forwarded.size()),
                                              forwarded.data(), GPT2_ARTIFACTS_DIR);
        if (!wspec_warp_gate(options)) return kExitSkip;
#if defined(GPT2_HAVE_MANIFEST)
        return run_generate(options, gen_args);
#else
        (void)gen_args;
        std::cout << "SKIP: gpt2_generate requires gpt2_manifest.h (models/gpt2/artifacts/)\n";
        return kExitSkip;
#endif
    } catch (const std::exception& e) {
        std::cerr << "gpt2_generate_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
