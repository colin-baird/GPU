// ============================================================================
// gpt2_decode_gen_cc_bench.cpp — GPT-2 autoregressive N-token GREEDY GENERATION
// end-to-end on the simulator.
//
// Runs the full prefill chain (WITH lm_head + per-layer K/V harvest), takes the
// prefill argmax as g[0], then LOOPS the shared run_decode_step routine
// (gpt2_decode_step.h) to autoregressively generate the remaining tokens: decode
// step k (k=1..N-1) feeds g[k-1] at t_prev = 64+k-1 / T_cur = 64+k and returns
// g[k]. The generated id sequence g[0..N-1] must reproduce the offline-generated
// fixed-point free-running greedy trace exactly, with every step's int32 logits
// row bit-exact.
//
// TWO MODES (mirroring gpt2_prefill_cc_bench / gpt2_decode_cc_bench):
//
//   REAL (--real; CTest gpt2_decode_gen_real, SKIP 77 without weights OR the
//     decode/ golden tree): real GPT-2 124M weights. Prefill (64-token study
//     prompt) -> g[0] cross-checked == decode_tokens_i32.bin[64] (== 262 ' the')
//     and prefill logits bit-exact vs decode_logits_i32.bin row 0; then N-1
//     decode steps, each gated BOTH: g[k] == decode_tokens_i32.bin[64+k] AND
//     lmC row 0 bit-exact vs decode_logits_i32.bin row k. `--steps N` (default
//     32 == the full golden trace). KV bound asserted: the last fed token lands
//     at cache position 64+N-2 <= 94 < T_MAX (96).
//
//   SYNTH (default; CTest gpt2_decode_gen_synth + _w2, ALWAYS runs, no weights):
//     a small 2-layer d_model=128 (2 heads) d_ff=512 vocab=256 config that runs
//     the REAL step machinery INCLUDING embedding feedback — synthetic wte/wpe
//     tables (via gpt2_prefill_synth.h) so each step embeds the fed-back id with
//     resid_add16 exactly like the real path. A host-side C++ golden composed
//     from the gpt2_golden:: stage routines + attention_decode_row_reference
//     computes the identical steps; every step's logits row + fed id are gated
//     bit-exact. `--steps N` (default 6; >= 5 total => >= 4 decode loops).
//
// NO NEW KERNELS: reuses the block-stage ELFs, the single-token (t1) decode
// variants, matmul_shared (M padded to 64), and attention_decode — plus two new
// DEFINES combos (layernorm_full_synth_t1 / resid_add16_synth_t1) of existing
// sources for the synth config. run_decode_step is the shared step routine,
// unchanged.
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch, 77 skip.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"

#include "../common/gpt2_stage_goldens.h"
#include "../common/launch_sequencer.h"
#include "../common/rtl_bench_mode.h"
#include "attention_decode_params.h"
#include "attention_head_params.h"
#include "gpt2_decode_layout.h"
#include "gpt2_decode_step.h"
#include "gpt2_decode_synth.h"
#include "gpt2_prefill_chain.h"
#include "requant_epilog_params.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(GPT2_HAVE_MANIFEST)
#include "gpt2_layout.h"
#include "gpt2_manifest.h"
#include "gpt2_layer_consts.h"
#include "gpt2_prefill_layout.h"
#include "gpt2_decode_prefill.h"   // shared real-weight prefill (weights, embed, blocks, head)
#include "gpu_memory_map.h"   // the kernel runtime region the host must keep clear of
#endif

// The shared decode-bench ELF fallbacks (block stages, t1 variants,
// attention_decode, the synth-width builds, SFU_IMAGE_PATH, GPT2_ARTIFACTS_DIR)
// come from gpt2_decode_batch.h via gpt2_decode_step.h; the matmul ELF macros +
// arm selection (matmul_elfs / wspec_warp_gate) come from gpt2_prefill_chain.h.
// CMake target_compile_definitions supply the real paths for all of them.

using namespace gpu_sim;
using namespace gpt2_chain;

namespace {
// --json capture: the run fills these at its summary site; main() silences the
// human-readable report while the run executes and emits the object afterward,
// so stdout is a single parseable JSON document (the bench_compare contract).
struct JsonCapture {
    uint64_t cycles = 0;
    uint64_t issued = 0;
};
JsonCapture g_json_capture;
}  // namespace

// ============================================================================
// REAL MODE — full GPT-2 124M prefill + N-token greedy generation.
// ============================================================================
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

int run_real(const Options& opt, uint32_t steps) {
    using namespace gpt2_prefill;
    // RUNTIME KV-cache depth for this run. GPT2_DECODE_T_MAX is the pinned map
    // budget's ceiling; every stride/address below is derived from this value.
    constexpr uint32_t kTMax = GPT2_DECODE_T_MAX;
    using namespace gpt2_decode_step;

    static_assert(GPT2_KV_BASE >= kMap.scratch_end,
                  "KV cache base overlaps the prefill scratch region");
    static_assert(static_cast<uint64_t>(GPT2_KV_BASE) + GPT2_KV_TOTAL_BYTES <= GPT2_MEM_BYTES,
                  "KV cache overruns the 512 MiB map");
    static_assert(kMap.emb_wte - kMap.lm_c == kMPad * kVocabPad * 4u, "lm_head C region size");

    const std::string dir = opt.artifacts_dir;
    const std::string bin = dir + "/gpt2_artifacts.bin";
    const std::string gdir = dir + "/goldens/";
    const std::string ddir = dir + "/decode/";
    const std::string dgdir = ddir + "goldens/";
    if (dir.empty() || file_size_or_absent(bin) == 0 ||
        file_size_or_absent(dir + "/study_tokens.bin") == 0 ||
        file_size_or_absent(ddir + "decode_tokens_i32.bin") == 0 ||
        file_size_or_absent(dgdir + "h0_resid.bin") == 0) {
        std::cout << "SKIP: gpt2 weights and/or decode goldens not found (looked in \"" << dir
                  << "\"); generate the decode tree with `tools/gpt2_model.py decode --emit`. "
                     "gpt2_decode_gen real bench skipped\n";
        return kExitSkip;
    }

    // steps in [1, GPT2_DECODE_STEPS]; the last fed token lands at 64+steps-2 < T_MAX.
    if (steps < 1u || steps > GPT2_DECODE_STEPS) {
        std::cerr << "  --steps must be in [1, " << GPT2_DECODE_STEPS << "]\n";
        return kExitError;
    }
    const uint32_t last_fed_pos = (steps >= 2u) ? (kT + steps - 2u) : (kT - 1u);
    if (last_fed_pos >= kTMax) {
        std::cerr << "  KV bound violated: last fed position " << last_fed_pos
                  << " >= T_MAX " << kTMax << "\n";
        return kExitError;
    }

    const uint32_t AB = GPT2_ARTIFACT_BASE;
    const auto tokens_raw = read_file(dir + "/study_tokens.bin", kT * 4u);
    const int32_t* tokens = reinterpret_cast<const int32_t*>(tokens_raw.data());
    const auto g_h0 = read_file(gdir + "h0_resid.bin", kT * kC * 2u);
    const auto dec_tokens_raw =
        read_file(ddir + "decode_tokens_i32.bin", (kT + GPT2_DECODE_STEPS) * 4u);
    const int32_t* dec_tokens = reinterpret_cast<const int32_t*>(dec_tokens_raw.data());
    const auto dec_logits_raw =
        read_file(ddir + "decode_logits_i32.bin", GPT2_DECODE_STEPS * kVocabTrue * 4u);
    const int32_t* dec_logits = reinterpret_cast<const int32_t*>(dec_logits_raw.data());

    const gpt2_decode_prefill::PrefillRT prt = gpt2_decode_prefill::default_rt(opt);

    SimConfig config;
    config.num_warps = opt.num_warps;
    config.external_memory_size_bytes = memory_bytes_for(prt.lo);
    config.memory_backend = opt.memory_backend;
    config.dramsim3_config_path = opt.dramsim3_config_path;
    config.fpga_clock_mhz = opt.fpga_clock_mhz;
    apply_sim_overrides(config, opt);
    config.validate();
    FunctionalModel model(config);
    load_data(model, bin, AB);
    load_lookup_table(model, SFU_IMAGE_PATH);
    auto& mem = model.memory();

    std::cout << "gpt2_decode_gen (real weights): num_warps=" << opt.num_warps
              << " num_sms=" << opt.num_sms << (opt.place_weights ? " weights=slice1" : "")
              << " backend=" << opt.memory_backend << " steps=" << steps << "\n";
    std::cout << "  KV bound: last fed token at cache position " << last_fed_pos << " < T_MAX "
              << kTMax << " (OK)\n";

    // ---- weight prep (12 layers + lm_head) ---------------------------------
    std::cout << "  pre-transposing weights (12 layers + lm_head)...\n";
    gpt2_decode_prefill::prep_weights(mem, bin, prt.lo);

    // ---- prefill embedding (resid_add16 gather+requant == h0.resid) --------
    Agg prefill;
    if (!gpt2_decode_prefill::embed_prompt(model, config, opt, tokens, prt, prefill)) {
        return kExitIncomplete;
    }
    if (compare_region<int16_t>(model, kMap.resid_cur, g_h0, kT * kC, "prefill h0.resid") != 0) {
        std::cerr << "  prefill embedding NOT bit-exact vs h0.resid\n";
        return kExitMismatch;
    }

    // ---- prefill 12-layer chain (WITH K/V harvest into the pinned cache) ----
    const std::vector<LayerRT> layers = gpt2_decode_prefill::build_layers(AB, prt.lo);
    if (!gpt2_decode_prefill::run_blocks(model, config, opt, layers, prt, GPT2_KV_BASE, kTMax, prefill)) {
        return kExitIncomplete;
    }

    // ---- prefill ln_f + lm_head + g[0] -------------------------------------
    uint32_t logits_row = 0;
    if (!gpt2_decode_prefill::run_head(model, config, opt, prt, prefill, logits_row, kT - 1u)) {
        return kExitIncomplete;
    }

    // g[0] = prefill argmax; cross-check == decode_tokens[64], logits vs row 0.
    uint32_t verify_fail = 0;
    {
        int32_t best = INT32_MIN; uint32_t best_id = 0;
        uint32_t l0_mism = 0;
        for (uint32_t v = 0; v < kVocabTrue; ++v) {
            const int32_t got = static_cast<int32_t>(mem.read32(logits_row + v * 4u));
            if (got > best) { best = got; best_id = v; }
            l0_mism += (got != dec_logits[v]);
        }
        const uint32_t expect0 = static_cast<uint32_t>(dec_tokens[kT]);
        std::cout << "  prefill argmax g[0] = " << best_id << " (expected " << expect0
                  << "); logits vs decode_logits[0]: " << (l0_mism == 0 ? "BIT-EXACT" : "MISMATCH")
                  << " (" << l0_mism << ")\n";
        if (best_id != expect0) { std::cerr << "  g[0] mismatch\n"; ++verify_fail; }
        if (l0_mism != 0) ++verify_fail;
        if (verify_fail) return kExitMismatch;
    }
    std::cout << "  prefill cycles (embed + 12 blocks + ln_f + lm_head): " << prefill.cycles << "\n";

    // ---- decode-step setup -------------------------------------------------
    zero_pad_rows(mem, kMap.post_ln, kC);
    zero_pad_rows(mem, kMap.ctx, kC);
    zero_pad_rows(mem, kMap.gelu, kFF);
    zero_pad_rows(mem, kMap.lnf, kC);

    const DecodeModel M{
        AB, GPT2_wte_q_OFF, GPT2_wpe_q_OFF,
        GPT2_emb_M16_1, GPT2_emb_M16_2, GPT2_emb_s16,
        prt.lo.lm_wt,
        AB + GPT2_lnf_Mln_OFF, AB + GPT2_lnf_bq_OFF, GPT2_lnf_s, GPT2_lnf_eps_ssq,
        kC, kQkvN, kFF, kVocabPad, kVocabTrue, kNHead, kHD, kTMax,
        GPT2_KV_BASE,
        gpt2_ad_scratch_base(GPT2_KV_BASE, 1u, kNLayer, kNHead, kHD, kTMax),
        gpt2_ad_row_stride(kTMax),
    };
    const DecodeBufs db{kMap.emb_wte, kMap.emb_wpe, kMap.resid_cur, kMap.resid1, kMap.post_ln, kMap.qkv_c, kMap.qkv,
                        kMap.ctx, kMap.proj_c, kMap.attn_out, kMap.fc1_c, kMap.gelu, kMap.fc2_c, kMap.mlp_out, kMap.lnf,
                        kMap.lm_c, kMap.attn_params, kMap.rq_params};
    const DecodeElfs de{LAYERNORM_FULL_ELF, MATMUL_SHARED_ELF, REQUANT_PLAIN_ELF,
                        REQUANT_GELU_ELF, RESID_ADD16_ELF, ATTENTION_DECODE_ELF,
                        gpt2_decode_batch::narrow_elfs(opt), LAYERNORM_SPLIT_ELF};

    // ---- generation loop ---------------------------------------------------
    std::vector<uint32_t> gen_ids;
    gen_ids.reserve(steps);
    gen_ids.push_back(static_cast<uint32_t>(dec_tokens[kT]));  // g[0] (verified above)
    std::vector<uint64_t> step_cycles;
    Agg gen_total;
    uint32_t id_fail = 0, logit_fail = 0;

    std::cout << "\nGENERATION (" << (steps - 1u) << " decode steps)\n";
    for (uint32_t k = 1; k < steps; ++k) {
        const uint32_t fed = gen_ids[k - 1u];
        const uint32_t t_prev = kT + k - 1u;
        const uint32_t t_cur = kT + k;
        Agg step;
        const StageGate no_gate{};
        const uint32_t got = run_decode_step(model, config, opt, M, layers, db, de,
                                             t_prev, t_cur, fed, no_gate, step);
        if (g_failed) { std::cerr << "  decode step " << k << ": a launch failed\n"; return kExitIncomplete; }

        const uint32_t expect = static_cast<uint32_t>(dec_tokens[kT + k]);
        const int32_t* golden_row = dec_logits + static_cast<size_t>(k) * kVocabTrue;
        uint32_t lm = 0;
        for (uint32_t v = 0; v < kVocabTrue; ++v) {
            const int32_t g = static_cast<int32_t>(mem.read32(kMap.lm_c + v * 4u));
            if (g != golden_row[v]) {
                if (lm < 4) {
                    std::cerr << "  step " << k << " logit mism at " << v << ": golden "
                              << golden_row[v] << " got " << g << "\n";
                }
                ++lm;
            }
        }
        const bool id_ok = (got == expect);
        id_fail += !id_ok;
        logit_fail += (lm != 0);
        gen_ids.push_back(got);
        step_cycles.push_back(step.cycles);
        fold(gen_total, step);
        std::cout << "  step " << std::setw(2) << k << " (fed " << std::setw(6) << fed
                  << " @ t=" << std::setw(2) << t_prev << ", T_cur=" << std::setw(2) << t_cur
                  << "): id=" << std::setw(6) << got << (id_ok ? " OK " : " BAD")
                  << "  logits " << (lm == 0 ? "OK" : "FAIL(" + std::to_string(lm) + ")")
                  << "  cycles=" << step.cycles << "\n";
    }

    // ---- report ------------------------------------------------------------
    std::cout << "\nGENERATED ID SEQUENCE (g[0.." << (steps - 1u) << "]):\n ";
    for (uint32_t k = 0; k < steps; ++k) std::cout << " " << gen_ids[k];
    std::cout << "\n";
    std::cout << "GOLDEN    ID SEQUENCE (decode_tokens[64..]):\n ";
    for (uint32_t k = 0; k < steps; ++k) std::cout << " " << dec_tokens[kT + k];
    std::cout << "\n";

    const uint32_t n_decode = steps - 1u;
    std::cout << "\nCYCLES\n";
    std::cout << "  prefill (64-token prompt): " << prefill.cycles << "\n";
    std::cout << "  generation (" << n_decode << " decode steps): " << gen_total.cycles << "\n";
    const uint64_t grand = prefill.cycles + gen_total.cycles;
    std::cout << "  grand total (prefill + generation): " << grand << "\n";
    if (n_decode > 0u) {
        const double cyc_per_dtok = static_cast<double>(gen_total.cycles) / n_decode;
        const double dtok_per_s = kFabricMHz * 1e6 / cyc_per_dtok;
        std::cout << "  cycles/decode-token: " << std::fixed << std::setprecision(1) << cyc_per_dtok
                  << "  (~" << std::setprecision(2) << dtok_per_s << " decode-tok/s @ " << kFabricMHz
                  << " MHz)\n";
        std::cout << "  STAGE-CLASS SPLIT (generation, share of decode cycles)\n";
        print_class_split(gen_total);
    }

    g_json_capture.cycles = grand;
    g_json_capture.issued = prefill.issued + gen_total.issued;
    const bool ok = (id_fail == 0) && (logit_fail == 0);
    std::cout << "\n  SUMMARY gpt2_decode_gen steps=" << steps << " id_fail=" << id_fail
              << " logit_fail=" << logit_fail << " prefill_cycles=" << prefill.cycles
              << " gen_cycles=" << gen_total.cycles << " total_cycles=" << grand << "\n";
    if (!ok) {
        std::cerr << "gpt2_decode_gen: FAILED (" << id_fail << " id / " << logit_fail
                  << " logit-row mismatches)\n";
        return kExitMismatch;
    }
    std::cout << "  RESULT gpt2_decode_gen_real PASS  (" << steps
              << " generated ids == golden trace; all logits rows bit-exact)\n";
    return kExitOk;
}

}  // namespace
#endif  // GPT2_HAVE_MANIFEST

// ============================================================================
// SYNTH MODE — 2-layer d_model=128 decode loop with embedding feedback, gated
// bit-exact vs a host-side C++ golden. Always runs (no weights).
// ============================================================================
namespace {

// `t_max` is the RUNTIME KV cache depth. It defaults to the study schedule's
// 96, but the per-warp score/P rows live in DRAM scratch sized by t_max (not a
// fixed SMEM budget), so passing a larger depth (with enough --steps to reach
// past 96) gives the FULL synth decode CHAIN always-run coverage of those
// deeper depths. The prompt length stays T = 64 so the prefill keeps the fused
// attention_head arm (built for exactly ATTN_T rows); only the cache, the wpe
// table and the score/P scratch grow with t_max.
int run_synth(const Options& opt, uint32_t steps, uint32_t t_max) {
    using namespace gpt2_decode_step;
    using namespace gpt2_decode_synth;
    constexpr uint32_t T = GPT2_DECODE_PROMPT, C = 128, NHEAD = GPT2_KV_SYN_N_HEAD, HD = 64;
    constexpr uint32_t FF = 512, NL = GPT2_DECODE_SYN_N_LAYER, VOCAB = 256;
    constexpr uint32_t QKV_N = 3u * C;
    const uint32_t T_MAX = t_max;
    const LookupTable sfu = load_lookup_table_image(SFU_IMAGE_PATH);

    // The tile-major cache needs a whole number of 16-position t-tiles, and the
    // depth may not exceed what the kernel is contracted for.
    if (T_MAX % GPT2_KV_TILE != 0u || T_MAX < T || T_MAX > GPT2_DECODE_T_CEILING) {
        std::cerr << "synth: --t-max must be a multiple of " << GPT2_KV_TILE << " in ["
                  << T << ", " << GPT2_DECODE_T_CEILING << "]\n";
        return kExitError;
    }
    if (steps < 2u || (T + steps - 2u) >= T_MAX) {
        std::cerr << "synth: --steps must be in [2, " << (T_MAX - T + 1u) << "]\n";
        return kExitError;
    }

    SimConfig config;
    config.num_warps = opt.num_warps;
    config.external_memory_size_bytes =
        gpt2_synth::synth_memory_bytes(opt.place_weights, config.external_memory_size_bytes);
    config.memory_backend = opt.memory_backend;
    config.dramsim3_config_path = opt.dramsim3_config_path;
    config.fpga_clock_mhz = opt.fpga_clock_mhz;
    apply_sim_overrides(config, opt);
    config.validate();
    FunctionalModel model(config);
    load_lookup_table(model, SFU_IMAGE_PATH);
    auto& mem = model.memory();

    // --- DRAM map (64 MB config; clear of the kernel runtime region at GPU_KERNEL_RUNTIME_BASE) ---
    // The weight/constant/embedding images (and their host mirrors) come from
    // the shared synth fixture, which allocates them in this same bump arena.
    uint32_t p = 0x00100000u;
    auto alloc = [&](uint32_t bytes) { uint32_t b = p; p += (bytes + 127u) & ~127u; return b; };
    const SynthDims sd{C, QKV_N, FF, NL, NHEAD, HD, VOCAB, T, T_MAX};
    const Fixture fx =
        build_synth_fixture(mem, alloc, sd, /*with_head=*/true, opt.place_weights);
    // activation buffers (all [64][*] so the M-padded decode matmuls have 64 rows).
    const uint32_t emb_wte = alloc(T * C * 2), emb_wpe = alloc(T * C);
    const uint32_t resid_cur = alloc(T * C * 2), resid1 = alloc(T * C * 2);
    const uint32_t post_ln = alloc(T * C), qkvC = alloc(T * QKV_N * 4), qkv = alloc(T * QKV_N);
    const uint32_t qHead = alloc(T * HD), kHead = alloc(T * HD), vHead = alloc(T * HD), ctxHead = alloc(T * HD);
    const uint32_t ctx = alloc(T * C), projC = alloc(T * C * 4), attn_out = alloc(T * C);
    const uint32_t fc1C = alloc(T * FF * 4), gelu = alloc(T * FF), fc2C = alloc(T * C * 4), mlp_out = alloc(T * C);
    const uint32_t lnf = alloc(T * C), lmC = alloc(T * VOCAB * 4);
    const uint32_t attn_params = alloc(128), rq_params = alloc(128);
    const uint32_t kv_base = alloc(NL * gpt2_kv_layer_stride(NHEAD, HD, T_MAX));
    // attention_decode's per-warp score/P rows (DRAM; see gpt2_decode_layout.h).
    const uint32_t ad_row_stride = gpt2_ad_row_stride(T_MAX);
    const uint32_t ad_scratch = alloc(gpt2_ad_scratch_bytes(T_MAX, GPT2_AD_MAX_GWARPS));
    if (p >= GPU_KERNEL_RUNTIME_BASE) {
        std::cerr << "synth: scratch (" << p << ") collides with kernel stacks\n";
        return kExitError;
    }

    // Synthetic prompt ids (64), deterministic in [0, VOCAB): the shared
    // fixture's stream-0 prompt, so this bench and the batched bench's stream 0
    // decode the identical sequence.
    const std::vector<uint32_t> prompt = synth_prompt(sd, 0u);

    // ======================= C++ GOLDEN =======================
    // The full host trace for this prompt: entry 0 is the prefill result, entry
    // k the k-th decode step. `steps` counts the prefill as g[0], so the golden
    // needs steps-1 decode steps. This is the B = 1 case of the same shared
    // routine the batched bench runs per stream, so the two cannot drift.
    const StreamTrace g = synth_golden_trace(fx, sfu, prompt, steps - 1u);
    const std::vector<uint32_t>& ggen = g.ids;
    const std::vector<std::vector<int32_t>>& glogit = g.logits;

    // ======================= DEVICE =======================
    // --- prefill device chain: embedding -> 2 blocks (+harvest) -> ln_f -> lm_head ---
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t c = 0; c < C; ++c) {
            const int8_t w = fx.wte_host[prompt[t] * C + c];
            mem.write16(emb_wte + (t * C + c) * 2u, static_cast<uint16_t>(static_cast<int16_t>(w)));
            mem.write8(emb_wpe + t * C + c, static_cast<uint8_t>(fx.wpe_host[t * C + c]));
        }
    Agg prefill;
    if (!do_launch(model, config, RESID_ADD16_SYNTH_ELF,
                   {emb_wte, emb_wpe, resid_cur, static_cast<uint32_t>(kEmbM1),
                    static_cast<uint32_t>(kEmbM2), ra_arg5(kEmbS, T)},
                   opt.max_cycles, Cls::Resid, prefill, "synth embedding")) {
        return kExitIncomplete;
    }

    const BlockDims dims{C, QKV_N, FF, T, T, NHEAD, HD};
    const BlockBufs bufs{resid_cur, resid1, post_ln, qkvC, qkv, qHead, kHead, vHead, ctxHead,
                         ctx, projC, attn_out, fc1C, gelu, fc2C, mlp_out, attn_params, rq_params};
    const MatmulElfs mm = matmul_elfs(opt);
    const ChainElfs pf_elfs{LAYERNORM_FULL_SYNTH_ELF, ATTENTION_HEAD_ELF, mm.shared,
                            REQUANT_PLAIN_ELF, REQUANT_GELU_ELF, RESID_ADD16_SYNTH_ELF,
                            mm.fused_plain, mm.fused_gelu, mm.fused_resid};
    const std::vector<LayerRT> layers = make_layers(fx);
    for (uint32_t L = 0; L < NL; ++L) {
        run_block(model, config, opt, dims, bufs, pf_elfs, layers[L], prefill, [&]() {
            for (uint32_t t = 0; t < T; ++t)
                append_kv_row(mem, qkv + t * QKV_N, kv_base, L, t, NHEAD, HD, C, T_MAX);
        });
        if (g_failed) { std::cerr << "synth: prefill layer " << L << " failed\n"; return kExitIncomplete; }
    }
    do_launch(model, config, LAYERNORM_FULL_SYNTH_ELF,
              {resid_cur, lnf, fx.lnf_mln, fx.lnf_bq, ln_arg4(kLnS, T), kEps},
              opt.max_cycles, Cls::LN, prefill, "ln_f");
    if (g_failed) return kExitIncomplete;
    do_launch(model, config, mm.shared, {lnf, fx.lm_wt, lmC, T, VOCAB, C},
              opt.max_cycles, Cls::Matmul, prefill, "lm_head");
    if (g_failed) return kExitIncomplete;

    // g[0] from the prefill last row + logits vs golden.
    std::vector<uint32_t> gen_ids;
    uint32_t id_fail = 0, logit_fail = 0;
    {
        const uint32_t base = (T - 1u) * VOCAB;
        int32_t best = INT32_MIN; uint32_t bid = 0; uint32_t lm = 0;
        for (uint32_t v = 0; v < VOCAB; ++v) {
            const int32_t got = static_cast<int32_t>(mem.read32(lmC + (base + v) * 4u));
            if (got > best) { best = got; bid = v; }
            lm += (got != glogit[0][v]);
        }
        gen_ids.push_back(bid);
        id_fail += (bid != ggen[0]);
        logit_fail += (lm != 0);
    }

    // --- decode loop on device (run_decode_step) ---
    for (uint32_t r = 1; r < kMPad; ++r) {  // zero A-staging pad rows (once)
        for (uint32_t i = 0; i < C; ++i) { mem.write8(post_ln + r * C + i, 0); mem.write8(ctx + r * C + i, 0); mem.write8(lnf + r * C + i, 0); }
        for (uint32_t i = 0; i < FF; ++i) mem.write8(gelu + r * FF + i, 0);
    }
    const DecodeModel M{
        0u, fx.wte_base, fx.wpe_base, kEmbM1, kEmbM2, kEmbS,
        fx.lm_wt, fx.lnf_mln, fx.lnf_bq, kLnS, kEps,
        C, QKV_N, FF, VOCAB, VOCAB, NHEAD, HD, T_MAX, kv_base,
        ad_scratch, ad_row_stride,
    };
    const DecodeBufs db{emb_wte, emb_wpe, resid_cur, resid1, post_ln, qkvC, qkv,
                        ctx, projC, attn_out, fc1C, gelu, fc2C, mlp_out, lnf, lmC,
                        attn_params, rq_params};
    const DecodeElfs de{LAYERNORM_FULL_SYNTH_ELF, MATMUL_SHARED_ELF, REQUANT_PLAIN_ELF,
                        REQUANT_GELU_ELF, RESID_ADD16_SYNTH_ELF, ATTENTION_DECODE_SYNTH_ELF,
                        gpt2_decode_batch::narrow_elfs(opt), LAYERNORM_SPLIT_SYNTH_ELF};
    Agg gen_total;
    for (uint32_t k = 1; k < steps; ++k) {
        const uint32_t fed = gen_ids[k - 1u];
        Agg step;
        const StageGate no_gate{};
        const uint32_t got = run_decode_step(model, config, opt, M, layers, db, de,
                                             T + k - 1u, T + k, fed, no_gate, step);
        if (g_failed) { std::cerr << "synth: decode step " << k << " failed\n"; return kExitIncomplete; }
        uint32_t lm = 0;
        for (uint32_t v = 0; v < VOCAB; ++v)
            lm += (static_cast<int32_t>(mem.read32(lmC + v * 4u)) != glogit[k][v]);
        id_fail += (got != ggen[k]);
        logit_fail += (lm != 0);
        gen_ids.push_back(got);
        fold(gen_total, step);
    }

    // ---- report ----
    std::cout << "gpt2_decode_gen (C kernel_cc, synthetic-small: " << NL << " layers, d_model="
              << C << ", " << NHEAD << " heads, d_ff=" << FF << ", vocab=" << VOCAB << ", T=" << T
              << ", steps=" << steps << ")\n";
    std::cout << "  resident warps: " << opt.num_warps << "  backend: " << opt.memory_backend
              << "\n  KV depth (--t-max): " << T_MAX << "; deepest T_cur reached: "
              << (T + steps - 1u) << (T + steps - 1u > GPT2_DECODE_T_MAX
                                         ? "  (PAST the former depth-96 ceiling)" : "") << "\n";
    std::cout << "  device gen ids:";
    for (uint32_t k = 0; k < steps; ++k) std::cout << " " << gen_ids[k];
    std::cout << "\n  golden gen ids:";
    for (uint32_t k = 0; k < steps; ++k) std::cout << " " << ggen[k];
    std::cout << "\n  id mismatches: " << id_fail << "  logit-row mismatches: " << logit_fail << "\n";
    std::cout << "  prefill cycles: " << prefill.cycles << "  generation cycles ("
              << (steps - 1u) << " steps): " << gen_total.cycles << "\n";
    if (id_fail != 0 || logit_fail != 0) {
        std::cerr << "gpt2_decode_gen synth: MISMATCH vs C++ golden\n";
        return kExitMismatch;
    }
    // canonical metric lines for run_workload_benchmarks.sh
    g_json_capture.cycles = prefill.cycles + gen_total.cycles;
    g_json_capture.issued = prefill.issued + gen_total.issued;
    std::cout << "  cycles: " << (prefill.cycles + gen_total.cycles) << "\n";
    std::cout << "  issued instructions: " << (prefill.issued + gen_total.issued) << "\n";
    std::cout << "  RESULT gpt2_decode_gen_synth PASS (prefill + " << (steps - 1u)
              << " decode steps bit-exact vs C++ golden; ids + per-step logits)\n";
    return kExitOk;
}

}  // namespace

// ---- --steps / --t-max extraction (before the shared parser, which rejects
// ---- unknowns) --------------------------------------------------------------
namespace {
// Pull one `--<name> N` / `--<name>=N` option out of argv, compacting the rest.
uint32_t extract_u32(int& argc, char* argv[], const char* name, uint32_t dflt) {
    const std::string flag = std::string("--") + name;
    const std::string flag_eq = flag + "=";
    uint32_t value = dflt;
    int w = 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == flag && i + 1 < argc) {
            value = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (a.rfind(flag_eq, 0) == 0) {
            value = static_cast<uint32_t>(std::stoul(a.substr(flag_eq.size()), nullptr, 0));
        } else {
            argv[w++] = argv[i];
        }
    }
    argc = w;
    return value;
}

// Pull a bare boolean `--<name>` flag out of argv, compacting the rest.
bool extract_flag(int& argc, char* argv[], const char* name) {
    const std::string flag = std::string("--") + name;
    bool value = false;
    int w = 1;
    for (int i = 1; i < argc; ++i) {
        if (flag == argv[i]) {
            value = true;
        } else {
            argv[w++] = argv[i];
        }
    }
    argc = w;
    return value;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        // Default steps differ by mode; peek at --real to pick the default.
        bool real = false;
        for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--real") real = true;
        const uint32_t steps = extract_u32(argc, argv, "steps", real ? 32u : 6u);
        // Synth-only KV cache DEPTH. Defaults to the study schedule's 96; a
        // larger value lets the synth chain exercise depths beyond what a fixed
        // SMEM score/P budget would allow (see run_synth).
        const uint32_t t_max = extract_u32(argc, argv, "t-max", GPT2_DECODE_T_MAX);
        const bool json = extract_flag(argc, argv, "json");
        // Two statements, not two arguments: each extract_flag rewrites argc and
        // argv, and argument evaluation order is unspecified.
        const bool rtl = extract_flag(argc, argv, "rtl");
        const bool rtl_cl = extract_flag(argc, argv, "rtl-cl");
        if (!gpu_sim::apply_rtl_mode(rtl, rtl_cl, SFU_IMAGE_PATH)) {
            return kExitError;
        }
        const Options options = parse_options(argc, argv, GPT2_ARTIFACTS_DIR);
        if (!wspec_warp_gate(options)) {
            return kExitSkip;
        }
        // Under --json the human-readable report is captured (and discarded)
        // so stdout carries exactly one JSON document.
        std::ostringstream json_sink;
        std::streambuf* saved_cout = json ? std::cout.rdbuf(json_sink.rdbuf()) : nullptr;
        int rc = kExitError;
        if (options.real_mode) {
#if defined(GPT2_HAVE_MANIFEST)
            rc = run_real(options, steps);
#else
            std::cout << "SKIP: --real requires gpt2_manifest.h (models/gpt2/artifacts/)\n";
            rc = kExitSkip;
#endif
        } else {
            rc = run_synth(options, steps, t_max);
        }
        if (saved_cout != nullptr) {
            std::cout.rdbuf(saved_cout);
            std::cout << "{\n  \"benchmark\": \"gpt2_decode_gen_cc\",\n  \"mode\": \""
                      << (options.real_mode ? "real" : "synth")
                      << "\",\n  \"steps\": " << steps
                      << ",\n  \"status\": \""
                      << (rc == kExitOk ? "pass" : (rc == kExitSkip ? "skip" : "fail"))
                      << "\",\n  \"total_cycles\": " << g_json_capture.cycles
                      << ",\n  \"total_instructions_issued\": " << g_json_capture.issued
                      << "\n}\n";
        }
        return rc;
    } catch (const std::exception& e) {
        std::cerr << "gpt2_decode_gen_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
