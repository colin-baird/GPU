// ============================================================================
// gpt2_prefill_cc_bench.cpp — GPT-2 124M full prefill. Chains all 12
// transformer blocks + ln_f + lm_head as fine-grained host launches via the
// launch sequencer, generalizing the gpt2_block chain over a runtime layer
// loop (per-layer constants from the h0..h11 manifest macros via
// gpt2_layer_consts.h).
//
// TWO MODES:
//
//   REAL (--real; CTest gpt2_prefill_cc_real, SKIP 77 without weights): loads
//     gpt2_artifacts.bin, pre-transposes all 12 layers' + lm_head weights, reads
//     study_tokens.bin, computes the embedding residual on-device (launch 0),
//     runs the 12-layer chain, ln_f, and lm_head, then verifies the last token's
//     int32 logits BIT-EXACT vs study_logits_i32.bin and argmax == 262 (' the',
//     the float model's top-1). Per-layer gating vs the blkL goldens; per-layer
//     cycle table + stage-class breakdown + tokens/s at 150 MHz.
//
//     ARBITRARY PROMPT LENGTH (--prompt-file=<ids.bin>): any prompt of
//     T in [1, kMaxSeqLen=1024] ids runs the same chain. T pads to a 64-granular
//     T_padM for the matmul M contract and (in the decomposed attention arm) to a
//     128-granular T_padN for the score columns; the runtime PrefillLayout is
//     sized from those and checked against the fixed 512 MiB map. The committed
//     per-stage goldens exist only for the 64-token study prompt, so an arbitrary
//     prompt is gated against the fixed-point reference model instead:
//     --ref-logits=<file> (int32[vocab_true] last-token logits row, written by
//     `tools/gpt2_model.py gen-ref --logits-out`) and --expect-first=<id> (the
//     reference's argmax). tools/gpt2_prefill_ref.py drives the whole gate.
//
//   SYNTH (default; CTest gpt2_prefill_cc_synth + _w2, always runs): a small
//     2-layer d_model=128 (2 heads) d_ff=512 vocab=256 config with deterministic
//     host-generated weights/constants, end-to-end through the SAME launch chain,
//     verified against a C++ golden composed from the shared per-stage golden
//     routines (tests/common/gpt2_stage_goldens.h). Covers sequencing +
//     inter-stage wiring (embedding is skipped: starts from a synthetic int16
//     residual). Emits cycles / issued for run_workload_benchmarks.sh.
//     --seq-len=T runs the same chain at any length (the always-run
//     arbitrary-length CI shape is T=160 -> T_padM 192, T_padN 256, which
//     exercises the padded-row/padded-column paths with no weights at all).
//
// EMBEDDING DECISION (real mode): option (a) — a real prefill starts from token
// ids. The h0.resid golden IS the embedding output: h = sat16(sra_round(wte_q[id]
// * emb.M16_1, emb.s16) + sra_round(wpe_q[pos] * emb.M16_2, emb.s16)). This is
// EXACTLY the resid_add16 kernel's math (int16 carry * M16h + int8 delta * M16a,
// summed then sat16). So the host GATHERS wte_q[id[t]] (sign-extended to int16)
// and wpe_q[t] (int8) into two operand buffers — pure address arithmetic, the
// HPS-DMA gather analog, mirroring the head-slice repack the block bench already
// does host-side — and launch 0 runs the EXISTING resid_add16 ELF over them with
// (emb.M16_1, emb.M16_2, emb.s16). Zero new kernels; the arithmetic runs on the
// SM. The result is gated bit-exact vs goldens/h0_resid.bin.
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch, 77 skip.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include "../common/gpt2_stage_goldens.h"
#include "../common/launch_sequencer.h"
#include "../common/rtl_bench_mode.h"
#include "attention_head_params.h"
#include "gpt2_prefill_chain.h"
#include "gpt2_prefill_synth.h"
#include "gpu_memory_map.h"   // the kernel runtime region the host must keep clear of
#include "requant_epilog_params.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(GPT2_HAVE_MANIFEST)
#include "gpt2_layout.h"
#include "gpt2_manifest.h"
#include "gpt2_layer_consts.h"
#include "gpt2_prefill_layout.h"
#endif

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
// Synthetic-small (d_model=128 / d_ff=512) re-dimensioned variant ELFs.
#ifndef LAYERNORM_FULL_SYNTH_ELF
#define LAYERNORM_FULL_SYNTH_ELF "layernorm_full_synth_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_SYNTH_ELF
#define RESID_ADD16_SYNTH_ELF "resid_add16_synth_cc_kernel.elf"
#endif
// The matmul execution-shape macro fallbacks (classic / MM_SHADOW_EPILOG /
// MM_WARP_SPEC / MM_MT16) and the arm-selection helpers (MatmulElfs,
// matmul_elfs, wspec_warp_gate) live in gpt2_prefill_chain.h, shared with the
// decode harness; this bench's CMake target_compile_definitions supply the
// real paths.
// The DECOMPOSED prefill-attention arm's two extra ELFs (the S and P.V matmuls
// reuse matmul_shared), its descriptor builder (make_attn_decomp) and its
// warp-grid gate also live in gpt2_prefill_chain.h — shared with the decode
// harness, whose prefill takes the same arm past T = 64.
#ifndef SFU_IMAGE_PATH
#define SFU_IMAGE_PATH "sfu_gpt2_image.bin"
#endif

#ifndef GPT2_ARTIFACTS_DIR
#define GPT2_ARTIFACTS_DIR ""
#endif

using namespace gpu_sim;
using namespace gpt2_chain;

namespace {

// ---- bench-local flags -----------------------------------------------------
// Stripped from argv before the SHARED parser (gpt2_prefill_chain.h), which
// rejects unknown arguments — the same split gpt2_generate_cc_bench uses. These
// are prefill-length concerns only, so they do not belong in the shared Options
// the decode benches also parse.
struct PrefillArgs {
    uint32_t seq_len = 0;         // synth: sequence length (0 = the default 64)
    std::string prompt_file;      // real: int32 token-id file (empty = study prompt)
    uint32_t prompt_len = 0;      // real: truncate the prompt to its first L ids
    std::string ref_logits;       // real: int32[vocab_true] last-token logits row
    int64_t expect_first = -1;    // real: expected argmax id (-1 = report only)
    bool json = false;            // emit one JSON object instead of the report
    bool rtl = false;             // run every launch on the Verilated SM
    bool rtl_cl = false;          // run the whole chain on the Verilated CL core
};

// --json capture: the run fills these at its summary site; main() silences the
// human-readable report while the run executes and emits the object afterward,
// so stdout is a single parseable JSON document (the bench_compare contract).
struct JsonCapture {
    uint64_t cycles = 0;
    uint64_t issued = 0;
};
JsonCapture g_json_capture;

PrefillArgs extract_prefill_args(int& argc, char* argv[]) {
    PrefillArgs a;
    int w = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s.rfind("--seq-len=", 0) == 0) {
            a.seq_len = static_cast<uint32_t>(std::stoul(s.substr(10), nullptr, 0));
        } else if (s.rfind("--prompt-file=", 0) == 0) {
            a.prompt_file = s.substr(14);
        } else if (s.rfind("--prompt-len=", 0) == 0) {
            a.prompt_len = static_cast<uint32_t>(std::stoul(s.substr(13), nullptr, 0));
        } else if (s.rfind("--ref-logits=", 0) == 0) {
            a.ref_logits = s.substr(13);
        } else if (s.rfind("--expect-first=", 0) == 0) {
            a.expect_first = static_cast<int64_t>(std::stoll(s.substr(15), nullptr, 0));
        } else if (s == "--json") {
            a.json = true;
        } else if (s == "--rtl") {
            a.rtl = true;
        } else if (s == "--rtl-cl") {
            a.rtl_cl = true;
        } else {
            argv[w++] = argv[i];
        }
    }
    argc = w;
    return a;
}

}  // namespace

// The real 12-layer chain needs the generated manifest (offsets + per-layer
// constants); it is compiled only when present. The synthetic mode below owns
// its constants and always builds — so a weights-free checkout still runs the
// synth CI bench and SKIPs only --real.
#if defined(GPT2_HAVE_MANIFEST)

namespace {

// ============================================================================
// REAL MODE — full 12-layer GPT-2 124M prefill, bit-exact to the fixed-point
// reference model.
// ============================================================================
int run_real(const Options& opt, const PrefillArgs& ga) {
    using namespace gpt2_prefill;
    const std::string dir = opt.artifacts_dir;
    const std::string bin = dir + "/gpt2_artifacts.bin";
    const std::string gdir = dir + "/goldens/";
    // STUDY mode is the committed 64-token prompt, the only length with per-stage
    // goldens; an explicit --prompt-file is the arbitrary-length path.
    const bool study = ga.prompt_file.empty();
    if (dir.empty() || file_size_or_absent(bin) == 0 ||
        file_size_or_absent(gdir + "h0_resid.bin") == 0 ||
        file_size_or_absent(dir + "/study_tokens.bin") == 0) {
        std::cout << "SKIP: gpt2 artifacts not found (looked in \"" << dir
                  << "\"); gpt2_prefill real bench skipped\n";
        return kExitSkip;
    }
    if (!study && file_size_or_absent(ga.prompt_file) == 0) {
        std::cout << "SKIP: prompt file \"" << ga.prompt_file << "\" not found\n";
        return kExitSkip;
    }

    const uint32_t AB = GPT2_ARTIFACT_BASE;
    // ---- prompt ------------------------------------------------------------
    std::vector<int32_t> prompt;
    {
        const std::string path = study ? dir + "/study_tokens.bin" : ga.prompt_file;
        const uint64_t bytes = file_size_or_absent(path);
        if (bytes == 0 || (bytes % 4u) != 0) {
            std::cerr << "prompt file " << path << " is not a non-empty int32 id array\n";
            return kExitError;
        }
        const auto raw = read_file(path, static_cast<size_t>(bytes));
        const int32_t* ids = reinterpret_cast<const int32_t*>(raw.data());
        uint32_t n = static_cast<uint32_t>(bytes / 4u);
        if (ga.prompt_len != 0u && ga.prompt_len < n) n = ga.prompt_len;
        prompt.assign(ids, ids + n);
    }
    const uint32_t T = static_cast<uint32_t>(prompt.size());
    // The model's own context ceiling: T positions must exist in wpe.
    if (T == 0u || T > kMaxSeqLen) {
        std::cerr << "prompt length " << T << " outside [1, " << kMaxSeqLen
                  << "] (the wpe position-embedding extent)\n";
        return kExitError;
    }
    if (study && T != kT) {
        std::cerr << "study_tokens.bin holds " << T << " ids, expected " << kT << "\n";
        return kExitError;
    }
    // The RUNTIME map for this prompt: token rows pad to 64 (matmul M), score
    // columns to 128 (the wspec N contract). At T == 64 every offset equals the
    // flagship constants (static-asserted in gpt2_prefill_layout.h).
    const uint32_t t_pad_m = t_pad_m_for(T);
    const uint32_t t_pad_n = t_pad_n_for(T);
    const PrefillLayout unplaced = make_prefill_layout(t_pad_m, t_pad_n);
    const PrefillLayout lo = opt.place_weights ? with_weights_in_slice1(unplaced) : unplaced;
    if (!layout_fits(lo)) {
        std::cerr << "prompt length " << T << " needs " << lo.scratch_end
                  << " bytes of the " << GPT2_MEM_BYTES
                  << "-byte map (512 MiB is a hard budget; shorten the prompt)\n";
        return kExitError;
    }

    const auto g_logits =
        study ? read_file(dir + "/study_logits_i32.bin", kVocabTrue * 4u)
              : (ga.ref_logits.empty() ? std::vector<uint8_t>()
                                       : read_file(ga.ref_logits, kVocabTrue * 4u));
    const auto g_h0 = study ? read_file(gdir + "h0_resid.bin", kT * kC * 2u)
                            : std::vector<uint8_t>();
    const auto g_lnf = study ? read_file(gdir + "ln_f.bin", kT * kC)
                             : std::vector<uint8_t>();

    SimConfig config;
    config.num_warps = opt.num_warps;
    config.external_memory_size_bytes = memory_bytes_for(lo);
    config.memory_backend = opt.memory_backend;
    config.dramsim3_config_path = opt.dramsim3_config_path;
    config.fpga_clock_mhz = opt.fpga_clock_mhz;
    apply_sim_overrides(config, opt);
    config.validate();
    FunctionalModel model(config);
    load_data(model, bin, AB);
    load_lookup_table(model, SFU_IMAGE_PATH);
    auto& mem = model.memory();

    std::cout << "gpt2_prefill (12 layers, real weights): num_warps=" << opt.num_warps
              << " num_sms=" << opt.num_sms << " backend=" << opt.memory_backend << "\n";
    std::cout << "  prompt: " << T << " tokens"
              << (study ? " (committed study prompt)" : " (" + ga.prompt_file + ")")
              << "  T_padM=" << t_pad_m << " T_padN=" << t_pad_n << "\n";
    std::cout << "  map: scratch ends at " << lo.scratch_end << " of " << GPT2_MEM_BYTES
              << " bytes; weights at 0x" << std::hex << lo.wt_base << std::dec
              << (opt.place_weights ? " (HBM slice 1, per-SM)" : " (slice 0, shared)") << "\n";
    std::cout << "  pre-transposing weights (12 layers + lm_head, one-time HPS-DMA analog)...\n";
    for (uint32_t Lr = 0; Lr < kNLayer; ++Lr) {
        const auto& c = kLayer[Lr];
        load_weight_transposed(bin, c.qkv_wq_off, kQkvN, kC, lo.layer_qkv_wt(Lr), mem);
        load_weight_transposed(bin, c.proj_wq_off, kC, kC, lo.layer_proj_wt(Lr), mem);
        load_weight_transposed(bin, c.fc1_wq_off, kFF, kC, lo.layer_fc1_wt(Lr), mem);
        load_weight_transposed(bin, c.fc2_wq_off, kC, kFF, lo.layer_fc2_wt(Lr), mem);
    }
    // lm_head weight [out=vocab_pad][in=C] -> [in=C][out=vocab_pad].
    load_weight_transposed(bin, GPT2_lm_Wq_OFF, kVocabPad, kC, lo.lm_wt, mem);

    // ---- Launch 0: embedding gather + requant via resid_add16 --------------
    // Gather wte_q[id[t]] (sign-extended int16) and wpe_q[t] (int8), then run
    // resid_add16(wte, wpe, resid_cur, emb.M16_1, emb.M16_2, emb.s16) == h0.resid.
    // The wpe gather is position-generic: row t of the artifact's [1024][768]
    // int8 position table, for any t < kMaxSeqLen.
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t id = static_cast<uint32_t>(prompt[t]);
        const uint32_t wte_row = AB + GPT2_wte_q_OFF + id * kC;
        const uint32_t wpe_row = AB + GPT2_wpe_q_OFF + t * kC;
        for (uint32_t ci = 0; ci < kC; ++ci) {
            const int8_t w = static_cast<int8_t>(mem.read8(wte_row + ci));
            mem.write16(lo.emb_wte + (t * kC + ci) * 2u, static_cast<uint16_t>(static_cast<int16_t>(w)));
            mem.write8(lo.emb_wpe + t * kC + ci, mem.read8(wpe_row + ci));
        }
    }
    Agg emb_agg;
    {
        const std::array<uint32_t, 6> args{lo.emb_wte, lo.emb_wpe, lo.resid_cur,
                                           static_cast<uint32_t>(GPT2_emb_M16_1),
                                           static_cast<uint32_t>(GPT2_emb_M16_2),
                                           ra_arg5(GPT2_emb_s16, T)};
        const LaunchStep step{RESID_ADD16_ELF, args, opt.max_cycles};
        const LaunchResult lr = run_launch(model, config, step);
        emb_agg.add(lr, Cls::Resid);
        if (!lr.completed || lr.panicked) {
            std::cerr << "  embedding launch failed\n";
            return lr.panicked ? kExitPanic : kExitIncomplete;
        }
    }
    if (study) {
        const uint32_t emb_mism =
            compare_region<int16_t>(model, lo.resid_cur, g_h0, T * kC, "h0.resid");
        std::cout << "  launch 0 embedding (resid_add16 gather+requant): "
                  << (emb_mism == 0 ? "BIT-EXACT vs h0.resid" : "MISMATCH") << "\n";
        if (emb_mism != 0) return kExitMismatch;
    } else {
        std::cout << "  launch 0 embedding (resid_add16 gather+requant): done ("
                  << T << " rows; gated end-to-end on the logits)\n";
    }

    // ---- 12-layer chain ----------------------------------------------------
    const BlockDims dims{kC, kQkvN, kFF, T, t_pad_m, kNHead, kHD};
    const BlockBufs bufs{lo.resid_cur, lo.resid1, lo.post_ln, lo.qkv_c, lo.qkv, lo.q_head, lo.k_head,
                         lo.v_head, lo.ctx_head, lo.ctx, lo.proj_c, lo.attn_out, lo.fc1_c, lo.gelu,
                         lo.fc2_c, lo.mlp_out, lo.attn_params, lo.rq_params};
    const MatmulElfs mm = matmul_elfs(opt);
    const ChainElfs elfs{LAYERNORM_FULL_ELF, ATTENTION_HEAD_ELF, mm.shared,
                         REQUANT_PLAIN_ELF, REQUANT_GELU_ELF, RESID_ADD16_ELF,
                         mm.fused_plain, mm.fused_gelu, mm.fused_resid};

    // SHAPE-AWARE ATTENTION ARM. T == 64 keeps the fused single-launch
    // attention_head (production and the strongest oracle); every other length
    // decomposes (the fused kernel is built for exactly ATTN_T rows).
    // --decomposed-attn forces the decomposed arm at 64 for the A/B.
    const gpt2_attn::DecompBufs dec_bufs{lo.dec_kt, lo.dec_v, lo.dec_scores,
                                         lo.dec_p, lo.dec_den, lo.dec_c2};
    const AttnDecomp dec = make_attn_decomp(T, lo.t_pad_m, lo.t_pad_n, kHD,
                                            dec_bufs, mm.shared);
    const bool decomposed = use_decomposed_attn(opt, T);
    if (decomposed && !decomposed_gate(opt, dec)) {
        return kExitSkip;
    }
    const AttnDecomp* dec_arm = decomposed ? &dec : nullptr;
    std::cout << "  attention arm: " << attention_arm_label(decomposed, opt.num_sms, kNHead)
              << "\n";

    std::vector<Agg> layer_agg(kNLayer);
    Agg total;
    // Fold the embedding launch (resid class) into the totals.
    total.cycles += emb_agg.cycles;
    total.issued += emb_agg.issued;
    total.cls_cycles[static_cast<int>(Cls::Resid)] += emb_agg.cycles;
    for (uint32_t Lr = 0; Lr < kNLayer; ++Lr) {
        const auto& c = kLayer[Lr];
        LayerRT L{
            AB + c.ln1_mln_off, AB + c.ln1_bq_off, c.ln1_s, c.ln1_eps_ssq,
            lo.layer_qkv_wt(Lr), AB + c.qkv_bias_off, AB + c.qkv_m_off, c.qkv_s,
            c.score_m, c.score_s, c.ctx_s, AB + c.ctx_m_off,
            lo.layer_proj_wt(Lr), AB + c.proj_bias_off, AB + c.proj_m_off, c.proj_s,
            c.resid1_m16h, c.resid1_m16a, c.resid1_s16,
            AB + c.ln2_mln_off, AB + c.ln2_bq_off, c.ln2_s, c.ln2_eps_ssq,
            lo.layer_fc1_wt(Lr), AB + c.fc1_bias_off, AB + c.fc1_m_off, c.fc1_s,
            AB + c.gelu_m_off, c.gelu_s,
            lo.layer_fc2_wt(Lr), AB + c.fc2_bias_off, AB + c.fc2_m_off, c.fc2_s,
            c.resid2_m16h, c.resid2_m16a, c.resid2_s16,
        };
        Agg& a = layer_agg[Lr];
        run_block(model, config, opt, dims, bufs, elfs, L, a, {}, dec_arm);
        if (g_failed) {
            std::cerr << "  layer " << Lr << " chain failed\n";
            return kExitIncomplete;
        }
        // Per-layer gate: resid1 + resid2 vs blkL goldens (full 13-stage compare
        // for L=0 is covered by gpt2_block_cc; here we gate the residual carries).
        // Those goldens exist for the 64-token study prompt only; an arbitrary
        // prompt is gated end-to-end on the reference logits instead.
        if (study) {
            const std::string p = gdir + "blk" + std::to_string(Lr);
            const auto g_r1 = read_file(p + "_resid1.bin", T * kC * 2u);
            const auto g_r2 = read_file(p + "_resid2.bin", T * kC * 2u);
            const uint32_t m1 = compare_region<int16_t>(model, lo.resid1, g_r1, T * kC, "resid1");
            const uint32_t m2 = compare_region<int16_t>(model, lo.resid_cur, g_r2, T * kC, "resid2");
            std::cout << "  layer " << std::setw(2) << Lr << ": cycles=" << std::setw(9) << a.cycles
                      << "  resid1 " << (m1 == 0 ? "OK" : "FAIL") << "  resid2 "
                      << (m2 == 0 ? "OK" : "FAIL") << "\n";
            if (m1 != 0 || m2 != 0) return kExitMismatch;
        } else {
            std::cout << "  layer " << std::setw(2) << Lr << ": cycles=" << std::setw(9)
                      << a.cycles << "\n";
        }
        // Fold into totals.
        total.cycles += a.cycles; total.issued += a.issued; total.tensor_tile += a.tensor_tile;
        total.twait += a.twait; total.barriers += a.barriers; total.divergent += a.divergent;
        for (int ci = 0; ci < kNumCls; ++ci) total.cls_cycles[ci] += a.cls_cycles[ci];
    }

    // ---- ln_f + lm_head ----------------------------------------------------
    Agg lnf_agg, lm_agg;
    do_launch(model, config, LAYERNORM_FULL_ELF,
              {lo.resid_cur, lo.lnf, AB + GPT2_lnf_Mln_OFF, AB + GPT2_lnf_bq_OFF,
               ln_arg4(GPT2_lnf_s, T), GPT2_lnf_eps_ssq},
              opt.max_cycles, Cls::LN, lnf_agg, "ln_f");
    if (g_failed) return kExitIncomplete;
    if (study) {
        const uint32_t lnf_mism = compare_region<int8_t>(model, lo.lnf, g_lnf, T * kC, "ln_f");
        std::cout << "  ln_f: cycles=" << lnf_agg.cycles << "  "
                  << (lnf_mism == 0 ? "BIT-EXACT vs ln_f golden" : "MISMATCH") << "\n";
        if (lnf_mism != 0) return kExitMismatch;
    } else {
        std::cout << "  ln_f: cycles=" << lnf_agg.cycles << "\n";
    }

    // lm_head: raw int32 logits (sep_lm; NO requant). Only the LAST token's
    // logits row is consumed, so when the warp grid supports it (nw >= 4) run
    // the narrow-M build (16-row SM tile) as a 4-WARP launch over the last 16
    // ln_f rows: M pads to 16 instead of 64. Both narrow-M builds want exactly
    // that grid — the warp-specialized default is a fixed 1 steering + 3 fleet
    // shape, and the data-parallel MM_MT16 oracle is a 1x4 output grid there
    // (at 8 warps it would be a 2x4 grid, M=32). Post-copy-engine this stage is
    // ARRAY-bound on padded rows (~235 of 256
    // MACs/cyc), so halving padded M nearly halves the stage (measured
    // 5,263,981 -> 2,666,322 cycles standalone at this shape). This gain
    // depends on the stage being array-bound: without the copy engine,
    // B-staging at ~4.9 B/cyc would be the wall and a narrower M would gain
    // ~nothing.
    // The launch covers a WINDOW of ln_f rows ending at the last real token, so
    // its M is independent of the prompt length: 16 rows on the narrow-M build,
    // else kLmRows (64). Every window row is a real token row when T >= lm_m; for
    // a shorter prompt the window starts at row 0 and the padded tail rows are
    // computed and discarded. lm_c is sized for kLmRows (gpt2_prefill_layout.h).
    const bool narrow_lm = opt.num_warps >= 4u && T >= 16u;
    const uint32_t lm_m = narrow_lm ? 16u : kLmRows;
    const uint32_t lm_row0 = T >= lm_m ? T - lm_m : 0u;
    const uint32_t lm_a = lo.lnf + lm_row0 * kC;
    // The warp count is the narrow slot's only per-launch override: its
    // staging map fits the default scratchpad, a machine parameter no launch
    // may raise.
    const uint32_t chain_warps = config.num_warps;
    if (narrow_lm) config.num_warps = 4u;
    do_launch(model, config, narrow_lm ? mm.narrow : mm.shared,
              {lm_a, lo.lm_wt, lo.lm_c, lm_m, kVocabPad, kC},
              opt.max_cycles, Cls::Matmul, lm_agg, "lm_head");
    config.num_warps = chain_warps;
    if (g_failed) return kExitIncomplete;
    std::cout << "  lm_head: cycles=" << lm_agg.cycles << " (M=" << lm_m
              << " over ln_f rows " << lm_row0 << ".." << (lm_row0 + lm_m - 1u) << ")\n";

    // Compare the LAST token's first vocab_true int32 logits bit-exact (against
    // the study golden, or against a --ref-logits reference for other prompts).
    const uint32_t last_row = (T - 1u - lm_row0) * kVocabPad;
    const bool have_ref = !g_logits.empty();
    const int32_t* gl = reinterpret_cast<const int32_t*>(g_logits.data());
    uint32_t logit_mism = 0;
    if (have_ref) {
        for (uint32_t v = 0; v < kVocabTrue; ++v) {
            const int32_t got = static_cast<int32_t>(mem.read32(lo.lm_c + (last_row + v) * 4u));
            if (got != gl[v] && logit_mism < 4) {
                std::cerr << "  logit mismatch at " << v << ": reference " << gl[v]
                          << " got " << got << "\n";
            }
            logit_mism += (got != gl[v]);
        }
    }

    // argmax over the TRUE vocab (pad columns emit logit 0 and must be excluded).
    int32_t best = INT32_MIN; uint32_t best_id = 0;
    std::vector<std::pair<int32_t, uint32_t>> top;
    top.reserve(kVocabTrue);
    for (uint32_t v = 0; v < kVocabTrue; ++v) {
        const int32_t got = static_cast<int32_t>(mem.read32(lo.lm_c + (last_row + v) * 4u));
        top.emplace_back(got, v);
        if (got > best) { best = got; best_id = v; }
    }
    std::partial_sort(top.begin(), top.begin() + 10, top.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    // Fold ln_f + lm_head into totals.
    for (Agg* a : {&lnf_agg, &lm_agg}) {
        total.cycles += a->cycles; total.issued += a->issued; total.tensor_tile += a->tensor_tile;
        total.twait += a->twait; total.barriers += a->barriers; total.divergent += a->divergent;
        for (int ci = 0; ci < kNumCls; ++ci) total.cls_cycles[ci] += a->cls_cycles[ci];
    }

    // ---- report ------------------------------------------------------------
    std::cout << "\nPER-LAYER CYCLE TABLE\n";
    std::cout << "  " << std::left << std::setw(8) << "layer" << std::right << std::setw(12)
              << "cycles" << std::setw(7) << "%tot" << "\n";
    for (uint32_t Lr = 0; Lr < kNLayer; ++Lr) {
        const double pct = 100.0 * static_cast<double>(layer_agg[Lr].cycles) /
                           static_cast<double>(total.cycles);
        std::cout << "  " << std::left << std::setw(8) << Lr << std::right << std::setw(12)
                  << layer_agg[Lr].cycles << std::fixed << std::setprecision(1)
                  << std::setw(6) << pct << "%\n";
    }
    std::cout << "  " << std::left << std::setw(8) << "embed" << std::right << std::setw(12)
              << emb_agg.cycles << "\n";
    std::cout << "  " << std::left << std::setw(8) << "ln_f" << std::right << std::setw(12)
              << lnf_agg.cycles << "\n";
    std::cout << "  " << std::left << std::setw(8) << "lm_head" << std::right << std::setw(12)
              << lm_agg.cycles << "\n";
    std::cout << "  " << std::left << std::setw(8) << "TOTAL" << std::right << std::setw(12)
              << total.cycles << "\n";

    std::cout << "\nSTAGE-CLASS BREAKDOWN (share of total cycles)\n";
    for (int ci = 0; ci < kNumCls; ++ci) {
        const double pct = 100.0 * static_cast<double>(total.cls_cycles[ci]) /
                           static_cast<double>(total.cycles);
        std::cout << "  " << std::left << std::setw(10) << cls_name(static_cast<Cls>(ci))
                  << std::right << std::setw(12) << total.cls_cycles[ci] << std::fixed
                  << std::setprecision(1) << std::setw(6) << pct << "%\n";
    }

    g_json_capture.cycles = total.cycles;
    g_json_capture.issued = total.issued;
    const double cyc_per_tok = static_cast<double>(total.cycles) / static_cast<double>(T);
    const double tok_per_s = opt.fpga_clock_mhz * 1e6 / cyc_per_tok;
    std::cout << "\nPERF SUMMARY (" << opt.num_warps << " warps, " << opt.memory_backend
              << " backend)\n";
    std::cout << "  total cycles: " << total.cycles << "\n";
    std::cout << "  tensor tile-cycles: " << total.tensor_tile << "  twait: " << total.twait
              << "  barriers: " << total.barriers << "  runtime divergence: " << total.divergent << "\n";
    std::cout << "  cycles/token: " << std::fixed << std::setprecision(1) << cyc_per_tok << "\n";
    std::cout << "  tokens/s @ " << opt.fpga_clock_mhz << " MHz fabric clock: "
              << std::setprecision(1) << tok_per_s << "\n";

    // ---- verdict -----------------------------------------------------------
    const std::string ref_name =
        study ? "study_logits_i32.bin" : (have_ref ? ga.ref_logits : "(no reference given)");
    std::cout << "\nLOGITS (last token, row " << (T - 1u) << "; reference " << ref_name << ")\n";
    if (have_ref) {
        std::cout << "  logit mismatches (of " << kVocabTrue << "): " << logit_mism << "\n";
    }
    std::cout << "  argmax token id = " << best_id << " (int32 logit " << best << ")\n";
    std::cout << "  top-10 (token_id : int32_logit):\n";
    for (int i = 0; i < 10; ++i) {
        std::cout << "    " << std::setw(2) << (i + 1) << ". id " << std::setw(6)
                  << top[i].second << " : " << top[i].first << "\n";
    }

    if (logit_mism != 0) {
        std::cerr << "\ngpt2_prefill: logits NOT bit-exact (" << logit_mism << " mismatches)\n";
        return kExitMismatch;
    }
    // Study prompt: the committed argmax (262 == ' the', the float model's top-1).
    // Arbitrary prompt: whatever the caller passed from the reference trace.
    const int64_t want_id = study ? 262 : ga.expect_first;
    if (want_id >= 0 && static_cast<int64_t>(best_id) != want_id) {
        std::cerr << "\ngpt2_prefill: argmax " << best_id << " != " << want_id << "\n";
        return kExitMismatch;
    }
    if (study) {
        std::cout << "\n  RESULT gpt2_prefill_cc PASS  (last-token logits bit-exact; argmax 262 == "
                     "float model top-1 ' the')\n";
    } else if (have_ref) {
        std::cout << "\n  RESULT gpt2_prefill_cc PASS  (T=" << T
                  << " last-token logits bit-exact vs the fixed-point reference; argmax "
                  << best_id << ")\n";
    } else {
        std::cout << "\n  RESULT gpt2_prefill_cc PASS  (T=" << T
                  << " prefill completed; no reference given, report only)\n";
    }
    return kExitOk;
}

}  // namespace
#endif  // GPT2_HAVE_MANIFEST

// ============================================================================
// SYNTHETIC-SMALL MODE — 2 layers, d_model=128, d_ff=512, vocab=256, T=64.
// End-to-end through the SAME launch chain; C++ golden from the shared stage
// goldens. Always runs (no weights). Requires the re-dimensioned synth ELFs.
// ============================================================================
namespace {

int run_synth(const Options& opt, const PrefillArgs& ga) {
    // --- small config ---
    constexpr uint32_t C = 128, NHEAD = 2, HD = 64, FF = 512, VOCAB = 256, NL = 2;
    constexpr uint32_t QKV_N = 3u * C;
    // RUNTIME sequence length (--seq-len; default the flagship 64). The padded
    // extents follow the same granularities as the real map: token rows to 64
    // (the matmul M contract), score columns to 128 (the wspec N contract). This
    // header cannot use gpt2_prefill_layout.h's helpers because the synth mode
    // must build without the generated manifest.
    const uint32_t T = ga.seq_len != 0u ? ga.seq_len : 64u;
    const uint32_t TPM = ((T + 63u) / 64u) * 64u;
    const uint32_t TPN = ((T + 127u) / 128u) * 128u;
    if (T == 0u) {
        std::cerr << "synth: --seq-len must be >= 1\n";
        return kExitError;
    }
    const LookupTable sfu = load_lookup_table_image(SFU_IMAGE_PATH);

    // --- DRAM map (64 MB config; clear of the kernel runtime region at GPU_KERNEL_RUNTIME_BASE) ---
    uint32_t p = 0x00100000u;
    auto alloc = [&](uint32_t bytes) { uint32_t b = p; p += (bytes + 127u) & ~127u; return b; };
    // Transposed weights (per layer) + lm_head: in line with the rest of the
    // map, or from HBM slice 1 when placed (--place-weights, gpt2_layout.h).
    gpt2_synth::Slice1Alloc slice1;
    auto alloc_wt = [&](uint32_t bytes) {
        return opt.place_weights ? slice1(bytes) : alloc(bytes);
    };
    struct LW { uint32_t qkv, proj, fc1, fc2; };
    std::vector<LW> lw(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        lw[L].qkv = alloc_wt(C * QKV_N); lw[L].proj = alloc_wt(C * C);
        lw[L].fc1 = alloc_wt(C * FF); lw[L].fc2 = alloc_wt(FF * C);
    }
    const uint32_t lmWt = alloc_wt(C * VOCAB);
    // per-layer constant arrays (host-generated, in DRAM)
    struct LC {
        uint32_t ln1_mln, ln1_bq, ln2_mln, ln2_bq, qkv_bias, qkv_M, proj_bias, proj_M,
                 fc1_bias, fc1_M, gelu_M, fc2_bias, fc2_M, ctx_M;
    };
    std::vector<LC> lc(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        lc[L] = {alloc(C * 4), alloc(C * 4), alloc(C * 4), alloc(C * 4), alloc(QKV_N * 4),
                 alloc(QKV_N * 4), alloc(C * 4), alloc(C * 4), alloc(FF * 4), alloc(FF * 4),
                 alloc(FF * 4), alloc(C * 4), alloc(C * 4), alloc(C * 4)};
    }
    const uint32_t lnf_mln = alloc(C * 4), lnf_bq = alloc(C * 4);
    // Activation buffers, sized by the PADDED row count: the matmul stages run at
    // M = TPM, so every buffer they read or write must hold TPM rows even though
    // only the first T rows are ever consumed.
    const uint32_t resid_cur = alloc(TPM * C * 2), resid1 = alloc(TPM * C * 2);
    const uint32_t post_ln = alloc(TPM * C), qkvC = alloc(TPM * QKV_N * 4), qkv = alloc(TPM * QKV_N);
    const uint32_t qHead = alloc(TPM * HD), kHead = alloc(TPM * HD), vHead = alloc(TPM * HD),
                   ctxHead = alloc(TPM * HD);
    const uint32_t ctx = alloc(TPM * C), projC = alloc(TPM * C * 4), attn_out = alloc(TPM * C);
    const uint32_t fc1C = alloc(TPM * FF * 4), gelu = alloc(TPM * FF), fc2C = alloc(TPM * C * 4),
                   mlp_out = alloc(TPM * C);
    const uint32_t lnf = alloc(TPM * C), lmC = alloc(TPM * VOCAB * 4);
    const uint32_t attn_params = alloc(128), rq_params = alloc(128);
    // Decomposed-attention scratch (used whenever T != 64 or --decomposed-attn,
    // but allocated unconditionally so the map is one shape).
    const gpt2_attn::DecompBufs dec_bufs{
        alloc(HD * TPN), alloc(TPN * HD), alloc(TPM * TPN * 4),
        alloc(TPM * TPN), alloc(TPM * 4), alloc(TPM * HD * 4)};
    // All scratch is bump-allocated from 0x00100000 upward; the kernel_cc linker
    // pins .data/stacks to [GPU_KERNEL_RUNTIME_BASE, GPU_STACK_TOP), so keep the DEFAULT
    // 64 MB external memory (shrinking it below the stack region panics every
    // kernel). The synth footprint (~2 MB) sits far below the stacks.
    if (p >= GPU_KERNEL_RUNTIME_BASE) {
        std::cerr << "synth: scratch (" << p << ") collides with kernel stacks\n";
        return kExitError;
    }

    SimConfig config;
    config.num_warps = opt.num_warps;
    config.memory_backend = opt.memory_backend;
    config.dramsim3_config_path = opt.dramsim3_config_path;
    config.fpga_clock_mhz = opt.fpga_clock_mhz;
    config.external_memory_size_bytes =
        gpt2_synth::synth_memory_bytes(opt.place_weights, config.external_memory_size_bytes);
    apply_sim_overrides(config, opt);
    config.validate();
    FunctionalModel model(config);
    load_lookup_table(model, SFU_IMAGE_PATH);
    auto& mem = model.memory();

    // --- deterministic synthetic weights + constants ---
    // Generators (int8 weight image / int32 constants) are shared with the
    // decode synth via gpt2_prefill_synth.h so both configs stay bit-identical.
    using gpt2_synth::gen_bias;
    using gpt2_synth::gen_lnbq;
    using gpt2_synth::gen_lnmln;
    using gpt2_synth::gen_M;
    using gpt2_synth::gen_wt;

    // Shifts / attention constants (self-consistent: golden mirrors kernel).
    // qkv/proj/fc2/gelu shifts sit in the fused-epilog hi range [33,63] and
    // fc1 in the lo range [1,31] (matmul_fused_params.h contract), mirroring
    // the real manifest ranges; the golden composes with the same constants.
    const uint32_t kLnS = 30, kQkvS = 33, kProjS = 33, kFc1S = 20, kGeluS = 33, kFc2S = 33;
    const uint32_t kEps = 0;
    const int32_t kScoreM = 1632463904; const uint32_t kScoreS = 30, kCtxS = 45;
    const int32_t kResid1H = 1077045, kResid1A = 1077748313; const uint32_t kResid1S = 22;
    const int32_t kResid2H = 764720, kResid2A = 1075888625; const uint32_t kResid2S = 22;

    // Host-side mirrors of the weights/constants for the golden.
    struct HW { std::vector<int8_t> qkv, proj, fc1, fc2; };
    std::vector<HW> hw(NL);
    struct HC {
        std::vector<int32_t> ln1_mln, ln1_bq, ln2_mln, ln2_bq, qkv_bias, qkv_M, proj_bias,
            proj_M, fc1_bias, fc1_M, gelu_M, fc2_bias, fc2_M, ctx_M;
    };
    std::vector<HC> hc(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        gen_wt(mem, lw[L].qkv, C, QKV_N, 0x1000u + L * 7u, hw[L].qkv);
        gen_wt(mem, lw[L].proj, C, C, 0x2000u + L * 7u, hw[L].proj);
        gen_wt(mem, lw[L].fc1, C, FF, 0x3000u + L * 7u, hw[L].fc1);
        gen_wt(mem, lw[L].fc2, FF, C, 0x4000u + L * 7u, hw[L].fc2);
        gen_lnmln(mem, lc[L].ln1_mln, C, 0x11u + L, hc[L].ln1_mln);
        gen_lnbq(mem, lc[L].ln1_bq, C, 0x12u + L, hc[L].ln1_bq);
        gen_lnmln(mem, lc[L].ln2_mln, C, 0x13u + L, hc[L].ln2_mln);
        gen_lnbq(mem, lc[L].ln2_bq, C, 0x14u + L, hc[L].ln2_bq);
        gen_bias(mem, lc[L].qkv_bias, QKV_N, 0x21u + L, hc[L].qkv_bias);
        gen_M(mem, lc[L].qkv_M, QKV_N, 0x22u + L, hc[L].qkv_M);
        gen_bias(mem, lc[L].proj_bias, C, 0x23u + L, hc[L].proj_bias);
        gen_M(mem, lc[L].proj_M, C, 0x24u + L, hc[L].proj_M);
        gen_bias(mem, lc[L].fc1_bias, FF, 0x25u + L, hc[L].fc1_bias);
        gen_M(mem, lc[L].fc1_M, FF, 0x26u + L, hc[L].fc1_M);
        gen_M(mem, lc[L].gelu_M, FF, 0x27u + L, hc[L].gelu_M);
        gen_bias(mem, lc[L].fc2_bias, C, 0x28u + L, hc[L].fc2_bias);
        gen_M(mem, lc[L].fc2_M, C, 0x29u + L, hc[L].fc2_M);
        gen_M(mem, lc[L].ctx_M, C, 0x2Au + L, hc[L].ctx_M);
    }
    std::vector<int8_t> lm_host; gen_wt(mem, lmWt, C, VOCAB, 0x5000u, lm_host);
    std::vector<int32_t> lnf_mln_h, lnf_bq_h;
    gen_lnmln(mem, lnf_mln, C, 0x31u, lnf_mln_h); gen_lnbq(mem, lnf_bq, C, 0x32u, lnf_bq_h);

    // --- initial synthetic residual (int16, moderate range) ---
    std::vector<int16_t> resid(T * C);
    for (uint32_t i = 0; i < T * C; ++i) {
        resid[i] = static_cast<int16_t>(static_cast<int32_t>(gpt2_synth::sy_mix(0xBEEFu + i * 131u) % 4001u) - 2000);
        mem.write16(resid_cur + i * 2u, static_cast<uint16_t>(resid[i]));
    }

    // ============================ C++ GOLDEN ============================
    using namespace gpt2_golden;
    std::vector<int16_t> gr(resid);   // running residual carry
    auto ln_row = [&](const int16_t* x, const std::vector<int32_t>& mln,
                      const std::vector<int32_t>& bq, uint32_t s, int8_t* out) {
        ln_reference_row(x, C, kLnP, kLnQ, mln.data(), bq.data(), s, kEps, sfu, kFidRsqrt, out);
    };
    for (uint32_t L = 0; L < NL; ++L) {
        std::vector<int8_t> pln(T * C);
        for (uint32_t t = 0; t < T; ++t) ln_row(&gr[t * C], hc[L].ln1_mln, hc[L].ln1_bq, kLnS, &pln[t * C]);
        std::vector<int32_t> qc(T * QKV_N);
        matmul_i32(pln.data(), hw[L].qkv.data(), T, QKV_N, C, qc.data());
        std::vector<int8_t> q8(T * QKV_N);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < QKV_N; ++c)
            q8[t * QKV_N + c] = requant_plain_elem(qc[t * QKV_N + c], hc[L].qkv_bias[c], hc[L].qkv_M[c], kQkvS);
        std::vector<int8_t> gctx(T * C);
        for (uint32_t h = 0; h < NHEAD; ++h) {
            std::vector<int8_t> qh(T * HD), kh(T * HD), vh(T * HD), ch(T * HD);
            for (uint32_t t = 0; t < T; ++t) for (uint32_t di = 0; di < HD; ++di) {
                qh[t * HD + di] = q8[t * QKV_N + 0u * C + h * HD + di];
                kh[t * HD + di] = q8[t * QKV_N + 1u * C + h * HD + di];
                vh[t * HD + di] = q8[t * QKV_N + 2u * C + h * HD + di];
            }
            attention_head_reference(qh.data(), kh.data(), vh.data(), T, HD, sfu, kFidExp2Neg,
                                     kFidRecipNorm, kScoreM, kScoreS, &hc[L].ctx_M[h * HD], kCtxS, ch.data());
            for (uint32_t t = 0; t < T; ++t) for (uint32_t di = 0; di < HD; ++di)
                gctx[t * C + h * HD + di] = ch[t * HD + di];
        }
        std::vector<int32_t> pc(T * C);
        matmul_i32(gctx.data(), hw[L].proj.data(), T, C, C, pc.data());
        std::vector<int8_t> ao(T * C);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < C; ++c)
            ao[t * C + c] = requant_plain_elem(pc[t * C + c], hc[L].proj_bias[c], hc[L].proj_M[c], kProjS);
        std::vector<int16_t> r1(T * C);
        for (uint32_t i = 0; i < T * C; ++i) r1[i] = resid_add16_elem(gr[i], ao[i], kResid1H, kResid1A, kResid1S);
        std::vector<int8_t> pln2(T * C);
        for (uint32_t t = 0; t < T; ++t) ln_row(&r1[t * C], hc[L].ln2_mln, hc[L].ln2_bq, kLnS, &pln2[t * C]);
        std::vector<int32_t> f1(T * FF);
        matmul_i32(pln2.data(), hw[L].fc1.data(), T, FF, C, f1.data());
        std::vector<int8_t> gl(T * FF);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < FF; ++c)
            gl[t * FF + c] = requant_gelu_elem(f1[t * FF + c], hc[L].fc1_bias[c], hc[L].fc1_M[c], kFc1S,
                                               hc[L].gelu_M[c], kGeluS, sfu, kFidGelu);
        std::vector<int32_t> f2(T * C);
        matmul_i32(gl.data(), hw[L].fc2.data(), T, C, FF, f2.data());
        std::vector<int8_t> mo(T * C);
        for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < C; ++c)
            mo[t * C + c] = requant_plain_elem(f2[t * C + c], hc[L].fc2_bias[c], hc[L].fc2_M[c], kFc2S);
        for (uint32_t i = 0; i < T * C; ++i) gr[i] = resid_add16_elem(r1[i], mo[i], kResid2H, kResid2A, kResid2S);
    }
    std::vector<int8_t> glnf(T * C);
    for (uint32_t t = 0; t < T; ++t) ln_row(&gr[t * C], lnf_mln_h, lnf_bq_h, kLnS, &glnf[t * C]);
    std::vector<int32_t> glogit(T * VOCAB);
    matmul_i32(glnf.data(), lm_host.data(), T, VOCAB, C, glogit.data());

    // ============================ DEVICE CHAIN ============================
    const BlockDims dims{C, QKV_N, FF, T, TPM, NHEAD, HD};
    const BlockBufs bufs{resid_cur, resid1, post_ln, qkvC, qkv, qHead, kHead, vHead, ctxHead,
                         ctx, projC, attn_out, fc1C, gelu, fc2C, mlp_out, attn_params, rq_params};
    const MatmulElfs mm = matmul_elfs(opt);
    const ChainElfs elfs{LAYERNORM_FULL_SYNTH_ELF, ATTENTION_HEAD_ELF, mm.shared,
                         REQUANT_PLAIN_ELF, REQUANT_GELU_ELF, RESID_ADD16_SYNTH_ELF,
                         mm.fused_plain, mm.fused_gelu, mm.fused_resid};
    // Shape-aware attention arm (see run_real): at T == 64 the fused kernel is
    // production and the decomposed path runs only under --decomposed-attn (the
    // always-run A/B gate); any other length must decompose.
    const AttnDecomp dec = make_attn_decomp(T, TPM, TPN, HD, dec_bufs, mm.shared);
    const bool decomposed = use_decomposed_attn(opt, T);
    if (decomposed && !decomposed_gate(opt, dec)) {
        return kExitSkip;
    }
    const AttnDecomp* dec_arm = decomposed ? &dec : nullptr;
    Agg total;
    for (uint32_t L = 0; L < NL; ++L) {
        LayerRT Lr{
            lc[L].ln1_mln, lc[L].ln1_bq, kLnS, kEps,
            lw[L].qkv, lc[L].qkv_bias, lc[L].qkv_M, kQkvS,
            kScoreM, kScoreS, kCtxS, lc[L].ctx_M,
            lw[L].proj, lc[L].proj_bias, lc[L].proj_M, kProjS,
            kResid1H, kResid1A, kResid1S,
            lc[L].ln2_mln, lc[L].ln2_bq, kLnS, kEps,
            lw[L].fc1, lc[L].fc1_bias, lc[L].fc1_M, kFc1S,
            lc[L].gelu_M, kGeluS,
            lw[L].fc2, lc[L].fc2_bias, lc[L].fc2_M, kFc2S,
            kResid2H, kResid2A, kResid2S,
        };
        run_block(model, config, opt, dims, bufs, elfs, Lr, total, {}, dec_arm);
        if (g_failed) { std::cerr << "synth: layer " << L << " failed\n"; return kExitIncomplete; }
    }
    do_launch(model, config, LAYERNORM_FULL_SYNTH_ELF,
              {resid_cur, lnf, lnf_mln, lnf_bq, ln_arg4(kLnS, T), kEps},
              opt.max_cycles, Cls::LN, total, "ln_f");
    if (g_failed) return kExitIncomplete;
    // lm_head over all TPM rows (the synth vocab is 256 columns, so unlike the
    // real chain there is nothing to gain from a narrow-M window); only the first
    // T logits rows are compared.
    do_launch(model, config, mm.shared, {lnf, lmWt, lmC, TPM, VOCAB, C},
              opt.max_cycles, Cls::Matmul, total, "lm_head");
    if (g_failed) return kExitIncomplete;

    // ---- verify end-to-end vs the C++ golden ----
    uint32_t mism = 0;
    for (uint32_t i = 0; i < T * C; ++i) {
        const int16_t got = static_cast<int16_t>(mem.read16(resid_cur + i * 2u));
        if (got != gr[i] && mism < 4)
            std::cerr << "  resid2 mismatch at " << i << ": golden " << gr[i] << " got " << got << "\n";
        mism += (got != gr[i]);
    }
    uint32_t lnf_m = 0;
    for (uint32_t i = 0; i < T * C; ++i)
        lnf_m += (static_cast<int8_t>(mem.read8(lnf + i)) != glnf[i]);
    uint32_t logit_m = 0;
    for (uint32_t i = 0; i < T * VOCAB; ++i)
        logit_m += (static_cast<int32_t>(mem.read32(lmC + i * 4u)) != glogit[i]);

    // device argmax (last row) vs golden argmax.
    int32_t dbest = INT32_MIN, gbest = INT32_MIN; uint32_t dbid = 0, gbid = 0;
    for (uint32_t v = 0; v < VOCAB; ++v) {
        const int32_t dv = static_cast<int32_t>(mem.read32(lmC + ((T - 1u) * VOCAB + v) * 4u));
        const int32_t gv = glogit[(T - 1u) * VOCAB + v];
        if (dv > dbest) { dbest = dv; dbid = v; }
        if (gv > gbest) { gbest = gv; gbid = v; }
    }

    std::cout << "gpt2_prefill (C kernel_cc, synthetic-small: " << NL << " layers, d_model="
              << C << ", d_ff=" << FF << ", vocab=" << VOCAB << ", T=" << T << ") verified\n";
    std::cout << "  attention arm: "
              << attention_arm_label(decomposed, opt.num_sms, NHEAD) << "\n";
    std::cout << "  resident warps: " << opt.num_warps << "\n";
    std::cout << "  SMs: " << opt.num_sms << "\n";
    std::cout << "  memory backend: " << opt.memory_backend
              << (opt.place_weights ? " (weights in HBM slice 1, per-SM)" : "") << "\n";
    std::cout << "  resid2 mismatches: " << mism << "  ln_f mismatches: " << lnf_m
              << "  logit mismatches: " << logit_m << "\n";
    std::cout << "  device argmax id=" << dbid << " golden argmax id=" << gbid << "\n";
    // Divergence lives entirely in the LN class: the sat8 output clamp is a
    // lane-varying hammock (correctly reconverged via SETRPC/JOIN) that rails on
    // this deliberately adversarial synthetic residual. Real GPT-2 LN outputs
    // stay in int8 range, so the real prefill / block bench report LN divergence
    // 0 -- the synth simply also exercises the reconvergence path.
    std::cout << "  runtime divergence: " << total.divergent
              << " (all in LN sat8 clamp on adversarial synthetic data; correctly "
                 "reconverged)\n";
    std::cout << "  runtime divergence by class:";
    for (int ci = 0; ci < kNumCls; ++ci)
        std::cout << " " << cls_name(static_cast<Cls>(ci)) << "=" << total.cls_div[ci];
    std::cout << "\n";
    if (mism != 0 || lnf_m != 0 || logit_m != 0 || dbid != gbid) {
        std::cerr << "gpt2_prefill synth: MISMATCH vs C++ golden\n";
        return kExitMismatch;
    }
    // canonical metric lines for run_workload_benchmarks.sh
    g_json_capture.cycles = total.cycles;
    g_json_capture.issued = total.issued;
    std::cout << "  cycles: " << total.cycles << "\n";
    std::cout << "  issued instructions: " << total.issued << "\n";
    std::cout << "  RESULT gpt2_prefill_cc PASS (end-to-end synthetic bit-exact vs C++ golden)\n";
    return kExitOk;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--help") {
                std::cerr << "gpt2_prefill_cc_bench prompt-length flags:\n"
                          << "  --seq-len=T        (synth) sequence length; default 64\n"
                          << "  --prompt-file=F    (real) int32 token-id file; default the study prompt\n"
                          << "  --prompt-len=L     (real) truncate the prompt to its first L ids\n"
                          << "  --ref-logits=F     (real) int32[vocab_true] last-token logits reference\n"
                          << "  --expect-first=ID  (real) required argmax of the last-token logits\n"
                          << "  --json             emit one JSON metrics object instead of the report\n"
                          << "  --rtl              run every kernel launch on the Verilated SM\n"
                          << "  --rtl-cl           run the whole chain on one Verilated CL core\n";
                break;   // parse_options prints the shared usage and exits
            }
        }
        const PrefillArgs prefill_args = extract_prefill_args(argc, argv);
        if (!gpu_sim::apply_rtl_mode(prefill_args.rtl, prefill_args.rtl_cl,
                                     SFU_IMAGE_PATH)) {
            return kExitError;
        }
        const Options options = parse_options(argc, argv, GPT2_ARTIFACTS_DIR);
        if (!wspec_warp_gate(options)) {
            return kExitSkip;
        }
        // Under --json the human-readable report is captured (and discarded)
        // so stdout carries exactly one JSON document.
        std::ostringstream json_sink;
        std::streambuf* saved_cout =
            prefill_args.json ? std::cout.rdbuf(json_sink.rdbuf()) : nullptr;
        int rc = kExitError;
        if (options.real_mode) {
#if defined(GPT2_HAVE_MANIFEST)
            rc = run_real(options, prefill_args);
#else
            std::cout << "SKIP: --real requires gpt2_manifest.h (models/gpt2/artifacts/)\n";
            rc = kExitSkip;
#endif
        } else {
            rc = run_synth(options, prefill_args);
        }
        if (saved_cout != nullptr) {
            std::cout.rdbuf(saved_cout);
            std::cout << "{\n  \"benchmark\": \"gpt2_prefill_cc\",\n  \"mode\": \""
                      << (options.real_mode ? "real" : "synth")
                      << "\",\n  \"status\": \""
                      << (rc == kExitOk ? "pass" : (rc == kExitSkip ? "skip" : "fail"))
                      << "\",\n  \"total_cycles\": " << g_json_capture.cycles
                      << ",\n  \"total_instructions_issued\": " << g_json_capture.issued
                      << "\n}\n";
        }
        return rc;
    } catch (const std::exception& e) {
        std::cerr << "gpt2_prefill_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
