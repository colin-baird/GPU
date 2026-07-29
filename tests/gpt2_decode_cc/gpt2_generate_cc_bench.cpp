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
// SHORTER-THAN-64 PROMPTS. Prefill T is fixed at 64 by the attention kernel
// (ATTN_T, a resident [T][T] score tile), so a length-L prompt (L <= 64) is
// PADDED to 64 with `--pad-id` and the logits are read from row L-1. That is
// exact, not an approximation: attention is causal and every other stage
// (LayerNorm, requant, residual, GELU) is per-row, so row L-1 cannot depend on
// rows >= L. The padded rows' K/V land in the cache at positions L..63, where
// decode step k overwrites position L+k-1 before any attention reads it
// (attention at step k covers positions < T_cur = L+k).
//
// LIMITS (both from the shipped kernel shapes, not from this bench):
//   prompt      1..64 tokens          (ATTN_T = 64 prefill attention tile)
//   prompt+gen  <= GPT2_DECODE_T_MAX  (96: the pinned KV cache depth)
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

// Zero rows 1..63 of a [64][row_bytes] int8 A-staging buffer (row 0 written live
// each step by the t1 kernels; the M-padded matmuls read all 64 rows).
void zero_pad_rows(FlatMemory& mem, uint32_t base, uint32_t row_bytes) {
    for (uint32_t r = 1; r < gpt2_decode_step::kMPad; ++r) {
        const uint32_t rb = base + r * row_bytes;
        for (uint32_t i = 0; i < row_bytes; ++i) mem.write8(rb + i, 0);
    }
}

int run_generate(const Options& opt, const GenArgs& ga) {
    using namespace gpt2_prefill;
    // RUNTIME KV-cache depth for this run. GPT2_DECODE_T_MAX is the pinned map
    // budget's ceiling; every stride/address below is derived from this value.
    constexpr uint32_t kTMax = GPT2_DECODE_T_MAX;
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

    // ---- prompt: read, truncate, bound-check, pad to kT ---------------------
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
    if (plen < 1u || plen > kT) {
        std::cerr << "gpt2_generate: prompt is " << plen << " tokens; the prefill attention "
                     "tile fixes the supported range at 1.."
                  << kT << " (shorten the prompt or rebuild attention_head with a larger "
                     "ATTN_T, which needs a tiled score stage)\n";
        return kExitError;
    }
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
    // Decode step k (k = 1..steps-1) feeds g[k-1] at position plen+k-1, so the
    // last cached position is plen+steps-2 and must stay inside the KV cache.
    const uint32_t last_fed_pos = (ga.steps >= 2u) ? (plen + ga.steps - 2u) : (plen - 1u);
    if (last_fed_pos >= kTMax) {
        std::cerr << "gpt2_generate: prompt(" << plen << ") + steps(" << ga.steps
                  << ") needs cache position " << last_fed_pos << " >= T_MAX "
                  << kTMax << " (raise kTMax or shorten the run)\n";
        return kExitError;
    }
    std::vector<int32_t> padded(kT, static_cast<int32_t>(ga.pad_id));
    for (uint32_t t = 0; t < plen; ++t) padded[t] = ids[t];
    const uint32_t last_row = plen - 1u;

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
        std::cout << "  prefill padded to T=" << kT << " with id " << ga.pad_id
                  << "; logits read from row " << last_row
                  << " (causal: rows >= " << plen << " cannot affect it)\n";
        std::cout << "  KV bound: last fed token at cache position " << last_fed_pos
                  << " < T_MAX " << kTMax << "\n";
        std::cout << "  pre-transposing weights (12 layers + lm_head)...\n";
    }
    gpt2_decode_prefill::prep_weights(mem, bin);

    // ---- prefill (embedding -> 12 blocks with K/V harvest -> ln_f + lm_head) -
    Agg prefill;
    if (!gpt2_decode_prefill::embed_prompt(model, config, opt, padded.data(), prefill)) {
        return kExitIncomplete;
    }
    const std::vector<LayerRT> layers = gpt2_decode_prefill::build_layers(AB);
    if (!gpt2_decode_prefill::run_blocks(model, config, opt, layers, GPT2_KV_BASE, kTMax, prefill)) {
        return kExitIncomplete;
    }
    uint32_t logits_row = 0;
    if (!gpt2_decode_prefill::run_head(model, config, opt, prefill, logits_row, last_row)) {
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
    zero_pad_rows(mem, kMap.post_ln, kC);
    zero_pad_rows(mem, kMap.ctx, kC);
    zero_pad_rows(mem, kMap.gelu, kFF);
    zero_pad_rows(mem, kMap.lnf, kC);

    const DecodeModel M{
        AB, GPT2_wte_q_OFF, GPT2_wpe_q_OFF,
        GPT2_emb_M16_1, GPT2_emb_M16_2, GPT2_emb_s16,
        kMap.lm_wt,
        AB + GPT2_lnf_Mln_OFF, AB + GPT2_lnf_bq_OFF, GPT2_lnf_s, GPT2_lnf_eps_ssq,
        kC, kQkvN, kFF, kVocabPad, kVocabTrue, kNHead, kHD, kTMax,
        GPT2_KV_BASE,
    };
    const DecodeBufs db{kMap.emb_wte, kMap.emb_wpe, kMap.resid_cur, kMap.resid1, kMap.post_ln, kMap.qkv_c, kMap.qkv,
                        kMap.ctx, kMap.proj_c, kMap.attn_out, kMap.fc1_c, kMap.gelu, kMap.fc2_c, kMap.mlp_out, kMap.lnf,
                        kMap.lm_c, kMap.attn_params, kMap.rq_params};
    const DecodeElfs de{LAYERNORM_FULL_ELF, MATMUL_SHARED_ELF, REQUANT_PLAIN_ELF,
                        REQUANT_GELU_ELF, RESID_ADD16_ELF, ATTENTION_DECODE_ELF,
                        MATMUL_MT16_ELF};

    // ---- generation loop ----------------------------------------------------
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
                      << " @ t=" << std::setw(2) << (plen + k - 1u) << ", T_cur=" << std::setw(2)
                      << (plen + k) << "): id=" << std::setw(6) << got
                      << "  cycles=" << step.cycles << "\n";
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
        std::cout << "}\n}\n";
    } else {
        std::cout << "\nPROMPT_IDS:";
        for (uint32_t t = 0; t < plen; ++t) std::cout << " " << ids[t];
        std::cout << "\nGENERATED_IDS:";
        for (uint32_t k = 0; k < ga.steps; ++k) std::cout << " " << gen_ids[k];
        std::cout << "\n\nCYCLES\n";
        std::cout << "  prefill (" << plen << "-token prompt, padded to " << kT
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
    if (!ga.json) {
        std::cout << "  RESULT gpt2_generate PASS (" << ga.steps << " tokens generated)\n";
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
