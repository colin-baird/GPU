// ============================================================================
// gpt2_decode_batch_cc_bench.cpp — GPT-2 BATCHED LOCKSTEP decode: B independent
// token streams advanced one position per step through ONE pass of the decode
// launch chain.
//
// THE LEVER. Post-MT16 every decode matmul already computes 16 A rows and
// discards 15. Making rows 0..B-1 of the M-padded A-staging buffers real — one
// stream's activation per row — buys B tokens per step for the matmul cost of
// one, with no new hardware, no new kernel source and no new DRAM. The device
// side is entirely gpt2_decode_batch.h (run_decode_step_batched); this file is
// the harness, the correctness gates and the perf record.
//
// LOCKSTEP CONTRACT. All B streams sit at the SAME cache position: one
// (t_prev, t_cur) pair drives the whole batch, so `attn_params` / `rq_params`
// stay single shared blocks (their contents are per-LAYER constants) and
// `attention_decode` needs no per-stream length. Continuous/ragged batching is a
// non-goal.
//
// ATTENTION ARM A/B. Two interchangeable, bit-identical arms:
// the LOOPED arm (B sequential launches of the unmodified single-stream
// kernel) and the BATCHED arm (ONE launch of the AD_BATCHED build covering the
// flattened n_head*n_stream (head, stream) work space). Default is shape-aware —
// batched at B >= 2, looped at B = 1, where the arms do identical work;
// --looped-attention / --batched-attention force one. The synth gates run the
// batch through BOTH arms and require bit-identical traces, so the oracle cannot
// rot.
//
// STREAM INDEPENDENCE is the whole correctness story: stream s reads and writes
// only row s of every staging buffer and only its own KV-cache copy, so a
// batched run's stream s must be BIT-IDENTICAL to a batch-1 run of the same
// prompt. Three gates test exactly that:
//
//   SYNTH CI (default; always runs, no weights). B in {1,2,4} at d_model 128,
//     2 layers, 2 heads, vocab 256, DISTINCT deterministic prompts per stream
//     (so the cross-check below has teeth; --dup-prompts narrows that to two
//     distinct prompts to exercise the prefill memoization). Per stream, two checks: (i) the
//     prefill logits row + every decode step's logits row and token id bit-exact
//     vs a host C++ golden composed from tests/common/gpt2_stage_goldens.h, and
//     (ii) STREAM-VS-SOLO — the same prompt re-run batch-1 in the same process
//     from an independent copy of its post-prefill KV cache, ON THE LOOPED ARM,
//     required to match the batched stream bit-for-bit; and (iii) WHOLE-BATCH
//     CROSS-ARM — the identical batch re-run on the other attention arm from
//     restored caches, required to match every stream and step. Plus the B<tile
//     PAD-ROW gate: with B < 16 live rows, rows B..63 of the four
//     matmul A-staging buffers must still be all-zero after the last step. Plus,
//     under --prefill-each, the MEMO gate: streams sharing a prompt were
//     prefilled independently, so their KV snapshots must be byte-identical.
//
//   REAL GATE A — identical prompts (--real --batch 16). B copies of the study
//     prompt. Every stream's per-step int32 logits row must equal the existing
//     models/gpt2/artifacts/decode/decode_logits_i32.bin golden EXACTLY over the
//     full true-vocab width (50,257 — not a sample), every step, and every
//     stream's argmax must match decode_tokens_i32.bin.
//
//   REAL GATE B — spot independence (--real --batch 2). Stream 0 is the study
//     prompt, gated against the golden as in gate A. Stream 1 is a DIFFERENT
//     64-token prompt derived deterministically from the study tokens by a left
//     rotation of half the prompt length: alt[i] = study[(i + 32) % 64]. It has
//     no golden, so it is gated STREAM-VS-SOLO (batch-1 re-run ON THE LOOPED ARM
//     from an independent copy of its post-prefill KV cache — which also makes
//     this the real-weight cross-arm oracle), plus a POSITIVE CONTROL that
//     streams 0 and 1 actually differ — if they matched, the gate would be
//     vacuous.
//
// PREFILL MEMOIZATION (--prefill-each disables it) — READ THIS BEFORE TRUSTING
// A NUMBER. Prefill is per-stream and sequential (batched prefill is a plan
// non-goal), so real gate A at B=16 would cost 16 x 43.76M cycles of pure
// simulation. Instead a given TOKEN SEQUENCE is prefilled ONCE and any later
// stream with an identical prompt gets that stream's KV-cache region replicated
// by a host-side byte copy (gpt2_kv_stream_base gives both bases; the region is
// GPT2_KV_STREAM_STRIDE bytes) together with the prefill argmax. This is
// legitimate ONLY because every gate here is on the DECODE steps, and because
// the replicated state is bit-defined: the post-prefill KV cache plus the first
// fed token is the ENTIRE carry into the step loop (the step's first act is to
// overwrite the residual rows from the fed-token embedding). It is NOT a
// correctness shortcut for the prefill itself — gate B still runs two genuine
// independent prefills, and `--prefill-each` forces a real per-stream prefill
// for the record. The replication is itself verified: under --prefill-each,
// every group of streams sharing a prompt must produce BYTE-IDENTICAL caches,
// which is exactly what replication produces (verify_memo_groups). The synth
// mode runs the SAME check and carries the standing CI gate for it — its
// prompts are distinct per stream by default, so --dup-prompts gives stream s
// prompt s%2 to create the shared-prompt groups; see the memo CTests. Real mode
// exercises it at --real --batch 4 --steps 1 --prefill-each (B=2 is reserved
// for gate B's distinct prompts).
//
// CLI: --batch B (default 16 real / 2 synth), --steps N (default 2; N is the
// number of batched DECODE steps after prefill), --real, --artifacts-dir=<dir>,
// --num-warps=N, --max-cycles=N, --prefill-each, --dup-prompts (synth: stream s
// takes prompt s%2, so two streams share a prompt group), --looped-attention,
// --batched-attention, --json. A B with no built row-count ELF set is rejected
// by BatchElfs::elfs_for_rows (built row counts: {1,2,4,8,16} real,
// {1,2,4} synth).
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
#include "gpt2_decode_batch.h"
#include "gpt2_decode_layout.h"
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

// The shared decode-bench ELF fallbacks (block stages, the t1 == 1-row
// variants, attention_decode, the synth-width builds, SFU_IMAGE_PATH,
// GPT2_ARTIFACTS_DIR) come from gpt2_decode_batch.h; the matmul ELF macros +
// arm selection (matmul_elfs / wspec_warp_gate) come from gpt2_prefill_chain.h.
// Only this bench's own ELFs are declared here. CMake target_compile_definitions
// supply the real paths.
//
// Batched-attention builds.
#ifndef ATTENTION_DECODE_BATCH_ELF
#define ATTENTION_DECODE_BATCH_ELF "attention_decode_batch_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_BATCH_SYNTH_ELF
#define ATTENTION_DECODE_BATCH_SYNTH_ELF "attention_decode_batch_synth_cc_kernel.elf"
#endif

using namespace gpu_sim;
using namespace gpt2_chain;
using gpt2_decode_batch::BatchElfs;
using gpt2_decode_batch::BatchStageGate;
using gpt2_decode_batch::DecodeBufs;
using gpt2_decode_batch::DecodeModel;
using gpt2_decode_batch::kMPad;
using gpt2_decode_batch::RowElfs;
using gpt2_decode_batch::StreamTrace;
using gpt2_decode_batch::run_decode_step_batched;

namespace {

// ---- bench-local options (extracted before the shared parser, which rejects
// unknown arguments) ---------------------------------------------------------
struct BatchOptions {
    uint32_t batch = 0;          // 0 => mode default (16 real / 2 synth)
    uint32_t steps = 2;          // batched DECODE steps after prefill
    bool prefill_each = false;   // force a genuine per-stream prefill
    bool dup_prompts = false;    // synth: stream s gets prompt (s % 2), so two
                                 // streams share a prompt group (memo coverage)
    bool json = false;
    // ATTENTION ARM A/B. Neither flag => the shape-aware
    // default in use_batched_attention(); the flags force one arm for the A/B
    // measurement and for keeping both arms under CI.
    bool looped_attention = false;
    bool batched_attention = false;
    // TENSOR arm. It is the DEFAULT; this flag FORCES it, which keeps the
    // gpt2_decode_batch_synth_tensor* CTests testing the arm their names claim
    // even if the default is ever changed. Mutually exclusive with the two
    // scalar-arm force flags and with --no-tensor-attn.
    bool tensor_attention = false;
    // The permanent oracle flag: force the SCALAR arm everywhere.
    bool no_tensor_attn = false;
    // Run every kernel launch on the Verilated SM instead of the timing model.
    bool rtl = false;
    // Run the whole chain on one persistent Verilated CL core instead.
    bool rtl_cl = false;
};

// Resolve the TENSOR arm. The crossover sweep found NO crossover: the
// M-padded TMMA form is faster than the scalar arm at every measured point
// -- T_cur 1..512 x warp counts 1/2/4/8, at
// both B = 1 and B = 16 (1.26x at T = 1, 1.53x at T = 16, 2.86x at T = 96,
// 4.26x at T = 512; ratios within ~0.1x between B = 1 and B = 16, confirming the
// M-padding waste is batch-independent). Its footprint is flat in T (48 TMEM
// rows and 3,712 B of SMEM per warp) and its only structural requirement is the
// Kt mirror block, which the cache layout always carries -- so there is no
// validity bound left to test and the rule is simply "on unless forced off".
// --no-tensor-attn (or either scalar-arm force flag) drops back to the oracle;
// --tensor-attention FORCES the arm, so a test that names it stays a test of it
// regardless of what the default becomes. The combinations are checked for
// contradiction at parse time, so the order of the tests below cannot matter.
bool use_tensor_attention(const BatchOptions& bo) {
    if (bo.tensor_attention) return true;
    if (bo.no_tensor_attn || bo.looped_attention || bo.batched_attention) return false;
    return true;
}

bool use_batched_attention(const BatchOptions& bo, uint32_t batch) {
    if (bo.looped_attention) return false;
    if (bo.batched_attention) return true;
    return batch >= 2u;
}

BatchOptions extract_batch_options(int& argc, char* argv[]) {
    BatchOptions bo;
    int w = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--looped-attention") {
            bo.looped_attention = true;
        } else if (a == "--batched-attention") {
            bo.batched_attention = true;
        } else if (a == "--tensor-attention") {
            bo.tensor_attention = true;
        } else if (a == "--no-tensor-attn") {
            bo.no_tensor_attn = true;
        } else if (a == "--batch" && i + 1 < argc) {
            bo.batch = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (a.rfind("--batch=", 0) == 0) {
            bo.batch = static_cast<uint32_t>(std::stoul(a.substr(8), nullptr, 0));
        } else if (a == "--steps" && i + 1 < argc) {
            bo.steps = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
        } else if (a.rfind("--steps=", 0) == 0) {
            bo.steps = static_cast<uint32_t>(std::stoul(a.substr(8), nullptr, 0));
        } else if (a == "--prefill-each") {
            bo.prefill_each = true;
        } else if (a == "--dup-prompts") {
            bo.dup_prompts = true;
        } else if (a == "--json") {
            bo.json = true;
        } else if (a == "--rtl") {
            bo.rtl = true;
        } else if (a == "--rtl-cl") {
            bo.rtl_cl = true;
        } else {
            argv[w++] = argv[i];
        }
    }
    argc = w;
    if (bo.looped_attention && bo.batched_attention) {
        throw std::invalid_argument(
            "--looped-attention and --batched-attention are mutually exclusive arms");
    }
    // --tensor-attention forces the arm on and every other force flag forces it
    // off, so any pairing of them is a contradiction rather than a precedence
    // question. Refuse it instead of silently letting one win.
    if (bo.tensor_attention && (bo.no_tensor_attn || bo.looped_attention ||
                                bo.batched_attention)) {
        throw std::invalid_argument(
            "--tensor-attention contradicts --no-tensor-attn / --looped-attention / "
            "--batched-attention (they force opposite arms)");
    }
    return bo;
}

// Read one stream's int32 logits row (pitch `vocab_pad`, `vocab_true` values).
std::vector<int32_t> read_logits_row(FlatMemory& mem, uint32_t lmC, uint32_t stream,
                                     uint32_t vocab_pad, uint32_t vocab_true) {
    std::vector<int32_t> row(vocab_true);
    const uint32_t base = lmC + stream * vocab_pad * 4u;
    for (uint32_t v = 0; v < vocab_true; ++v) {
        row[v] = static_cast<int32_t>(mem.read32(base + v * 4u));
    }
    return row;
}

// Run `steps` batched lockstep decode steps starting at cache position `t0`
// (the first fed token lands at t0), feeding each stream's argmax back. Records
// per-stream traces and per-step cycles. Returns false if any launch failed.
bool run_steps(FunctionalModel& model, SimConfig& config, const Options& opt,
               const DecodeModel& M, const std::vector<LayerRT>& layers,
               const DecodeBufs& bufs, const BatchElfs& elfs, uint32_t t0,
               std::vector<uint32_t> fed, uint32_t steps, std::vector<StreamTrace>& traces,
               std::vector<uint64_t>& step_cycles, Agg& total) {
    const uint32_t n_stream = static_cast<uint32_t>(fed.size());
    traces.assign(n_stream, StreamTrace{});
    const BatchStageGate no_gate{};
    for (uint32_t k = 0; k < steps; ++k) {
        Agg step;
        fed = run_decode_step_batched(model, config, opt, M, layers, bufs, elfs, t0 + k,
                                      t0 + k + 1u, fed, no_gate, step);
        if (g_failed) return false;
        for (uint32_t s = 0; s < n_stream; ++s) {
            traces[s].ids.push_back(fed[s]);
            traces[s].logits.push_back(
                read_logits_row(model.memory(), bufs.lmC, s, M.vocab_pad, M.vocab_true));
        }
        step_cycles.push_back(step.cycles);
        fold(total, step);
    }
    return true;
}

// Compare two traces element-for-element; returns the number of differing steps.
uint32_t trace_diff_steps(const StreamTrace& a, const StreamTrace& b) {
    uint32_t bad = 0;
    const size_t n = a.ids.size() < b.ids.size() ? a.ids.size() : b.ids.size();
    if (a.ids.size() != b.ids.size()) ++bad;
    for (size_t k = 0; k < n; ++k) {
        if (a.ids[k] != b.ids[k] || a.logits[k] != b.logits[k]) ++bad;
    }
    return bad;
}

// ---- KV-cache region snapshot / replication ---------------------------------
// The post-prefill KV cache plus the first fed token is the ENTIRE carry from
// prefill into the batched step loop, so snapshotting the region is a complete
// and exact record of one stream's prefill result (see the header comment).
struct PrefillSnap {
    std::vector<uint32_t> prompt;
    std::vector<uint8_t> kv;
    uint32_t first_token = 0;
};

std::vector<uint8_t> kv_snapshot(FlatMemory& mem, uint32_t base, uint32_t bytes) {
    std::vector<uint8_t> out(bytes);
    for (uint32_t i = 0; i < bytes; ++i) out[i] = mem.read8(base + i);
    return out;
}

void kv_restore(FlatMemory& mem, uint32_t base, const std::vector<uint8_t>& in) {
    for (size_t i = 0; i < in.size(); ++i) mem.write8(base + static_cast<uint32_t>(i), in[i]);
}

// MEMOIZATION VERIFICATION (--prefill-each). With memoization off, every stream
// gets a genuine prefill, so streams sharing a prompt produce INDEPENDENTLY
// COMPUTED snapshots. They must be byte-identical — which is exactly what the
// memoized path produces by construction, so this is the standing proof that
// replication is not a correctness shortcut. Returns the number of multi-stream
// prompt groups found and, via `fail`, the number of byte-differing snapshots.
uint32_t verify_memo_groups(const std::vector<PrefillSnap>& snaps, uint32_t& fail) {
    uint32_t groups = 0;
    for (size_t i = 0; i < snaps.size(); ++i) {
        bool head = true;
        for (size_t j = 0; j < i; ++j) {
            if (snaps[j].prompt == snaps[i].prompt) { head = false; break; }
        }
        if (!head) continue;
        uint32_t members = 0;
        for (size_t j = i; j < snaps.size(); ++j) {
            if (snaps[j].prompt != snaps[i].prompt) continue;
            ++members;
            if (snaps[j].kv != snaps[i].kv || snaps[j].first_token != snaps[i].first_token) {
                ++fail;
            }
        }
        if (members > 1u) ++groups;
    }
    return groups;
}

// ---- A-staging pad rows -----------------------------------------------------
// Zero rows [from, kMPad) of a [64][row_bytes] int8 buffer. Rows 0..B-1 are the
// live per-stream activations; the B-row elementwise kernels never touch the
// rest, so zeroing once at init is what makes the pad-row invariant hold.
void zero_rows(FlatMemory& mem, uint32_t base, uint32_t row_bytes, uint32_t from) {
    for (uint32_t r = from; r < kMPad; ++r) {
        const uint32_t rb = base + r * row_bytes;
        for (uint32_t i = 0; i < row_bytes; ++i) mem.write8(rb + i, 0);
    }
}

// Count nonzero bytes in rows [from, kMPad) — the pad-row gate.
uint64_t count_nonzero_rows(FlatMemory& mem, uint32_t base, uint32_t row_bytes, uint32_t from) {
    uint64_t bad = 0;
    for (uint32_t r = from; r < kMPad; ++r) {
        const uint32_t rb = base + r * row_bytes;
        for (uint32_t i = 0; i < row_bytes; ++i) bad += (mem.read8(rb + i) != 0);
    }
    return bad;
}

// ---- report ----------------------------------------------------------------
// The per-B performance measurement: total step cycles, cycles/token and
// the class split. `steps` decode steps x `batch` streams = tokens produced.
void print_perf(const char* label, uint32_t batch, uint32_t steps, uint64_t prefill_cycles,
                const Agg& step_total, const std::vector<uint64_t>& step_cycles) {
    const double per_step = static_cast<double>(step_total.cycles) / steps;
    const double per_token = per_step / batch;
    std::cout << "\nCYCLES (" << label << ", B=" << batch << ", " << steps << " decode steps)\n";
    std::cout << "  prefill (all streams, one-time): " << prefill_cycles << "\n";
    std::cout << "  per-step cycles:                ";
    for (const uint64_t c : step_cycles) std::cout << " " << c;
    std::cout << "\n";
    std::cout << "  decode steps total:              " << step_total.cycles << "\n";
    std::cout << "  cycles/step:                     " << std::fixed << std::setprecision(1)
              << per_step << "\n";
    std::cout << "  cycles/token (step/B):           " << per_token << "  (~"
              << std::setprecision(2) << (kFabricMHz * 1e6 / per_token) << " tok/s aggregate @ "
              << kFabricMHz << " MHz)\n";
    std::cout << "  STAGE-CLASS SPLIT (decode steps, share of step cycles)\n";
    print_class_split(step_total);
}

void print_json(const char* mode, uint32_t batch, uint32_t steps, uint64_t prefill_cycles,
                const Agg& step_total, bool pass) {
    const double per_step = static_cast<double>(step_total.cycles) / steps;
    std::ostringstream os;
    os << "{\n  \"benchmark\": \"gpt2_decode_batch_cc\",\n  \"mode\": \"" << mode
       << "\",\n  \"batch\": " << batch << ",\n  \"steps\": " << steps
       << ",\n  \"status\": \"" << (pass ? "pass" : "fail")
       << "\",\n  \"prefill_cycles\": " << prefill_cycles
       << ",\n  \"step_cycles\": " << step_total.cycles
       << ",\n  \"cycles\": " << (prefill_cycles + step_total.cycles)
       << ",\n  \"total_cycles\": " << (prefill_cycles + step_total.cycles)
       << ",\n  \"issued_instructions\": " << step_total.issued
       << ",\n  \"total_instructions_issued\": " << step_total.issued
       << ",\n  \"cycles_per_step\": " << std::fixed << std::setprecision(1) << per_step
       << ",\n  \"cycles_per_token\": " << (per_step / batch)
       << ",\n  \"class_cycles\": {";
    for (int ci = 0; ci < kNumCls; ++ci) {
        os << (ci ? ", " : "") << "\"" << cls_name(static_cast<Cls>(ci)) << "\": "
           << step_total.cls_cycles[ci];
    }
    os << "}\n}\n";
    std::cout << os.str();
}

}  // namespace

// ============================================================================
// REAL MODE — full GPT-2 124M, gates A (identical prompts vs the decode golden)
// and B (spot independence, stream-vs-solo).
// ============================================================================
#if defined(GPT2_HAVE_MANIFEST)
namespace {

int run_real(const Options& opt, const BatchOptions& bo) {
    using namespace gpt2_prefill;
    // RUNTIME KV-cache depth for this run. This bench runs the COMMITTED STUDY
    // SCHEDULE (prompt 64 + 32 steps), whose depth is GPT2_DECODE_T_MAX; the depth
    // is a runtime value everywhere below (including in the attention kernel),
    // so this is a schedule constant, not a ceiling. The (streams, depth) BUDGET
    // is checked at run time against gpt2_kv_budget_fits, which also covers the
    // score/P scratch above the caches.
    constexpr uint32_t kTMax = GPT2_DECODE_T_MAX;
    namespace pf = gpt2_decode_prefill;

    static_assert(GPT2_KV_BASE >= kMap.scratch_end,
                  "KV cache base overlaps the prefill scratch region");
    static_assert(kMap.emb_wte - kMap.lm_c == kMPad * kVocabPad * 4u, "lm_head C region size");
    static_assert(kParam >= AD_PARAM_BYTES_TENSOR,
                  "attention param region must hold the batched arm's words [4..11]");
    if (!gpt2_kv_budget_fits(GPT2_KV_BASE, GPT2_DECODE_MAX_STREAMS, kNLayer, kNHead, kHD,
                             kTMax, GPT2_MEM_BYTES)) {
        std::cerr << "batched KV cache + score/P scratch at depth " << kTMax
                  << " overrun the " << GPT2_MEM_BYTES << "-byte map\n";
        return kExitError;
    }

    const uint32_t B = bo.batch ? bo.batch : GPT2_DECODE_MAX_STREAMS;
    const uint32_t steps = bo.steps;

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
                     "gpt2_decode_batch real bench skipped\n";
        return kExitSkip;
    }

    if (B < 1u || B > GPT2_DECODE_MAX_STREAMS) {
        std::cerr << "  --batch must be in [1, " << GPT2_DECODE_MAX_STREAMS << "]\n";
        return kExitError;
    }
    // Decode step k (1-based) is gated against golden row k, and the golden trace
    // holds GPT2_DECODE_STEPS rows (0 = prefill), so steps <= STEPS-1. The last
    // fed token lands at cache position kT + steps - 1, which must stay < T_MAX.
    if (steps < 1u || steps > GPT2_DECODE_STEPS - 1u) {
        std::cerr << "  --steps must be in [1, " << (GPT2_DECODE_STEPS - 1u) << "]\n";
        return kExitError;
    }
    if (kT + steps - 1u >= kTMax) {
        std::cerr << "  KV bound violated: last fed position " << (kT + steps - 1u)
                  << " >= T_MAX " << kTMax << "\n";
        return kExitError;
    }

    const uint32_t AB = GPT2_ARTIFACT_BASE;
    const auto tokens_raw = read_file(dir + "/study_tokens.bin", kT * 4u);
    const int32_t* study = reinterpret_cast<const int32_t*>(tokens_raw.data());
    const auto g_h0 = read_file(gdir + "h0_resid.bin", kT * kC * 2u);
    const auto dec_tokens_raw =
        read_file(ddir + "decode_tokens_i32.bin", (kT + GPT2_DECODE_STEPS) * 4u);
    const int32_t* dec_tokens = reinterpret_cast<const int32_t*>(dec_tokens_raw.data());
    const auto dec_logits_raw =
        read_file(ddir + "decode_logits_i32.bin", GPT2_DECODE_STEPS * kVocabTrue * 4u);
    const int32_t* dec_logits = reinterpret_cast<const int32_t*>(dec_logits_raw.data());

    // ---- prompts: the study prompt everywhere, plus gate B's rotated variant
    // on stream 1 at B == 2 (see the header comment for the exact derivation).
    const bool gate_b = (B == 2u);
    std::vector<uint32_t> study_prompt(kT);
    for (uint32_t t = 0; t < kT; ++t) study_prompt[t] = static_cast<uint32_t>(study[t]);
    std::vector<std::vector<uint32_t>> prompts(B, study_prompt);
    if (gate_b) {
        for (uint32_t t = 0; t < kT; ++t) prompts[1][t] = study_prompt[(t + kT / 2u) % kT];
    }

    // Every stream prefills the flagship 64-token shape, so one default runtime
    // prefill shape serves them all.
    const pf::PrefillRT prt = pf::default_rt(opt);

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

    if (!bo.json) {
        std::cout << "gpt2_decode_batch (real weights): num_warps=" << opt.num_warps
                  << " num_sms=" << opt.num_sms
                  << (opt.place_weights ? " weights=slice1" : "")
                  << " backend=" << opt.memory_backend << " batch=" << B << " steps=" << steps
                  << (bo.prefill_each ? " prefill-each" : " prefill-memoized")
                  << " attention=" << (use_tensor_attention(bo) ? "tensor" : use_batched_attention(bo, B) ? "batched" : "looped")
                  << "\n";
        std::cout << "  gates: A (identical prompts vs decode golden)"
                  << (gate_b ? " + B (stream 1 = study prompt rotated by 32, stream-vs-solo)" : "")
                  << "\n";
    }

    // The elementwise stages take their row count at launch, so ONE ELF set
    // serves every B.
    const RowElfs rows{LAYERNORM_FULL_ELF, REQUANT_PLAIN_ELF, REQUANT_GELU_ELF,
                       RESID_ADD16_ELF, LAYERNORM_SPLIT_ELF};
    const bool batched_attn = use_batched_attention(bo, B);
    const BatchElfs be{MATMUL_SHARED_ELF,
                       gpt2_decode_batch::narrow_elfs(opt),
                       ATTENTION_DECODE_ELF,
                       ATTENTION_DECODE_BATCH_ELF,
                       batched_attn,
                       ATTENTION_DECODE_TENSOR_ELF,
                       use_tensor_attention(bo),
                       rows};

    std::cout << "  pre-transposing weights (12 layers + lm_head)...\n";
    pf::prep_weights(mem, bin, prt.lo);
    const std::vector<LayerRT> layers = pf::build_layers(AB, prt.lo);

    // ---- per-stream prefill (memoized by prompt unless --prefill-each) ------
    Agg prefill;
    std::vector<PrefillSnap> snaps;
    std::vector<uint32_t> fed0(B, 0);
    std::vector<uint32_t> snap_of(B, 0);   // which snapshot each stream came from
    uint32_t real_prefills = 0, replicated = 0, h0_fail = 0;
    for (uint32_t s = 0; s < B; ++s) {
        int reuse = -1;
        if (!bo.prefill_each) {
            for (size_t i = 0; i < snaps.size(); ++i) {
                if (snaps[i].prompt == prompts[s]) { reuse = static_cast<int>(i); break; }
            }
        }
        const uint32_t kv_base = gpt2_kv_base_of_stream(s, kTMax);
        if (reuse >= 0) {
            kv_restore(mem, kv_base, snaps[static_cast<size_t>(reuse)].kv);
            fed0[s] = snaps[static_cast<size_t>(reuse)].first_token;
            snap_of[s] = static_cast<uint32_t>(reuse);
            ++replicated;
            if (!bo.json) {
                std::cout << "  stream " << s << ": KV replicated from stream-prompt group #"
                          << reuse << " (first fed token " << fed0[s] << ")\n";
            }
            continue;
        }
        std::vector<int32_t> toks(kT);
        for (uint32_t t = 0; t < kT; ++t) toks[t] = static_cast<int32_t>(prompts[s][t]);
        if (!pf::embed_prompt(model, config, opt, toks.data(), prt, prefill)) return kExitIncomplete;
        // The study prompt's embedding has a golden; the rotated one does not.
        if (prompts[s] == study_prompt) {
            h0_fail += (compare_region<int16_t>(model, kMap.resid_cur, g_h0, kT * kC,
                                                "prefill h0.resid") != 0);
        }
        if (!pf::run_blocks(model, config, opt, layers, prt, kv_base, kTMax, prefill)) return kExitIncomplete;
        uint32_t logits_row = 0;
        if (!pf::run_head(model, config, opt, prt, prefill, logits_row, kT - 1u)) return kExitIncomplete;
        fed0[s] = pf::argmax_true_vocab(mem, logits_row);
        snap_of[s] = static_cast<uint32_t>(snaps.size());
        snaps.push_back(PrefillSnap{prompts[s], kv_snapshot(mem, kv_base, gpt2_kv_stream_bytes(kNLayer, kNHead, kHD, kTMax)),
                                    fed0[s]});
        ++real_prefills;
        if (!bo.json) {
            std::cout << "  stream " << s << ": prefill done, argmax " << fed0[s] << "\n";
        }
    }

    // ---- memoization verification (--prefill-each): every group of streams
    // sharing a prompt must have produced BYTE-IDENTICAL caches, which is
    // exactly what replication produces.
    uint32_t memo_groups = 0, memo_fail = 0;
    if (bo.prefill_each) {
        memo_groups = verify_memo_groups(snaps, memo_fail);
        std::cout << "  MEMO-VERIFY: " << real_prefills << " genuine prefills, " << memo_groups
                  << " multi-stream prompt group(s), " << memo_fail
                  << " byte-differing snapshot(s)\n";
    }

    // ---- decode setup: pad rows B..63 of the A-staging buffers -------------
    zero_rows(mem, kMap.post_ln, kC, B);
    zero_rows(mem, kMap.ctx, kC, B);
    zero_rows(mem, kMap.gelu, kFF, B);
    zero_rows(mem, kMap.lnf, kC, B);

    const DecodeModel M{
        AB, GPT2_wte_q_OFF, GPT2_wpe_q_OFF,
        GPT2_emb_M16_1, GPT2_emb_M16_2, GPT2_emb_s16,
        prt.lo.lm_wt,
        AB + GPT2_lnf_Mln_OFF, AB + GPT2_lnf_bq_OFF, GPT2_lnf_s, GPT2_lnf_eps_ssq,
        kC, kQkvN, kFF, kVocabPad, kVocabTrue, kNHead, kHD, kTMax,
        GPT2_KV_BASE,
        // The score/P scratch sits above ALL streams' caches (real gate A runs the
        // B=16 design point), so it is placed for the maximum batch, not for `B`.
        gpt2_ad_scratch_base(GPT2_KV_BASE, GPT2_DECODE_MAX_STREAMS, kNLayer, kNHead,
                             kHD, kTMax),
        gpt2_ad_row_stride(kTMax),
    };
    const DecodeBufs db{kMap.emb_wte, kMap.emb_wpe, kMap.resid_cur, kMap.resid1, kMap.post_ln, kMap.qkv_c, kMap.qkv,
                        kMap.ctx, kMap.proj_c, kMap.attn_out, kMap.fc1_c, kMap.gelu, kMap.fc2_c, kMap.mlp_out, kMap.lnf,
                        kMap.lm_c, kMap.attn_params, kMap.rq_params};

    // ---- batched decode steps ----------------------------------------------
    std::vector<StreamTrace> traces;
    std::vector<uint64_t> step_cycles;
    Agg step_total;
    if (!run_steps(model, config, opt, M, layers, db, be, kT, fed0, steps, traces, step_cycles,
                   step_total)) {
        std::cerr << "  a batched decode launch failed\n";
        return kExitIncomplete;
    }

    // ---- GATE A: every study-prompt stream vs the decode golden ------------
    uint32_t gate_a_streams = 0, gate_a_id_fail = 0, gate_a_logit_fail = 0;
    for (uint32_t s = 0; s < B; ++s) {
        if (prompts[s] != study_prompt) continue;
        ++gate_a_streams;
        if (fed0[s] != static_cast<uint32_t>(dec_tokens[kT])) ++gate_a_id_fail;
        for (uint32_t k = 0; k < steps; ++k) {
            const int32_t* g = dec_logits + static_cast<size_t>(k + 1u) * kVocabTrue;
            uint32_t mism = 0;
            for (uint32_t v = 0; v < kVocabTrue; ++v) mism += (traces[s].logits[k][v] != g[v]);
            if (mism != 0) {
                ++gate_a_logit_fail;
                std::cerr << "  gate A: stream " << s << " step " << (k + 1u) << ": " << mism
                          << " logit mismatches vs decode_logits[" << (k + 1u) << "]\n";
            }
            if (traces[s].ids[k] != static_cast<uint32_t>(dec_tokens[kT + k + 1u])) {
                ++gate_a_id_fail;
                std::cerr << "  gate A: stream " << s << " step " << (k + 1u) << ": id "
                          << traces[s].ids[k] << " != golden "
                          << dec_tokens[kT + k + 1u] << "\n";
            }
        }
    }

    // ---- PAD-ROW gate: rows B..63 must still be all-zero -------------------
    uint64_t pad_nonzero = 0;
    if (B < kMPad) {
        pad_nonzero += count_nonzero_rows(mem, kMap.post_ln, kC, B);
        pad_nonzero += count_nonzero_rows(mem, kMap.ctx, kC, B);
        pad_nonzero += count_nonzero_rows(mem, kMap.gelu, kFF, B);
        pad_nonzero += count_nonzero_rows(mem, kMap.lnf, kC, B);
    }

    // ---- GATE B: stream 1 vs a batch-1 re-run of the same prompt ------------
    // The solo run needs an independent copy of stream 1's POST-PREFILL cache
    // (the batched run has already appended to the live one), so it restores the
    // snapshot into an otherwise unused stream slot and decodes from there.
    uint32_t gate_b_diff = 0, gate_b_control = 0;
    if (gate_b) {
        const uint32_t solo_slot = B;   // first slot past the batch
        if (solo_slot >= GPT2_DECODE_MAX_STREAMS) {
            std::cerr << "  gate B needs a free stream slot; B=" << B << " leaves none\n";
            return kExitError;
        }
        const PrefillSnap& s1 = snaps[snap_of[1]];
        kv_restore(mem, gpt2_kv_base_of_stream(solo_slot, kTMax), s1.kv);
        DecodeModel Ms = M;
        Ms.kv_base = gpt2_kv_base_of_stream(solo_slot, kTMax);
        // The solo re-run always uses the LOOPED arm's unmodified single-stream
        // kernel. When the batch ran batched (the B >= 2 default), this gate is
        // therefore ALSO the cross-arm oracle: batched stream 1 must equal a
        // looped batch-1 run bit-for-bit.
        BatchElfs be_solo = be;
        be_solo.batched_attn = false;
        std::vector<StreamTrace> solo;
        std::vector<uint64_t> solo_step_cycles;
        Agg solo_total;
        if (!run_steps(model, config, opt, Ms, layers, db, be_solo, kT, {s1.first_token}, steps,
                       solo, solo_step_cycles, solo_total)) {
            std::cerr << "  gate B: a solo decode launch failed\n";
            return kExitIncomplete;
        }
        gate_b_diff = trace_diff_steps(traces[1], solo[0]);
        // POSITIVE CONTROL: streams 0 and 1 must actually differ, otherwise the
        // independence gate would be vacuous.
        gate_b_control = (trace_diff_steps(traces[0], traces[1]) == 0u) ? 1u : 0u;
        if (!bo.json) {
            std::cout << "\nGATE B (spot independence)\n";
            std::cout << "  stream 1 vs solo batch-1 re-run: "
                      << (gate_b_diff == 0 ? "BIT-EXACT" : "MISMATCH") << " (" << gate_b_diff
                      << " differing steps)\n";
            std::cout << "  positive control (stream 0 != stream 1): "
                      << (gate_b_control == 0 ? "OK (they differ)" : "VACUOUS (identical!)")
                      << "\n";
            std::cout << "  solo decode cycles (" << steps << " steps): " << solo_total.cycles
                      << "  per step:";
            for (const uint64_t c : solo_step_cycles) std::cout << " " << c;
            std::cout << "\n";
        }
    }

    // ---- report ------------------------------------------------------------
    const bool ok = (gate_a_id_fail == 0) && (gate_a_logit_fail == 0) && (h0_fail == 0) &&
                    (pad_nonzero == 0) && (memo_fail == 0) && (gate_b_diff == 0) &&
                    (gate_b_control == 0) && (gate_a_streams > 0);
    if (!bo.json) {
        std::cout << "\nGATE A (identical prompts vs decode_logits_i32.bin / "
                     "decode_tokens_i32.bin)\n";
        std::cout << "  gated streams: " << gate_a_streams << " x " << steps << " steps over "
                  << kVocabTrue << " true-vocab columns\n";
        std::cout << "  id mismatches: " << gate_a_id_fail
                  << "   logits-row mismatches: " << gate_a_logit_fail << "\n";
        std::cout << "  PAD-ROW gate (rows " << B << ".." << (kMPad - 1u) << " of post_ln/ctx/"
                  << "gelu/ln_f): " << pad_nonzero << " nonzero bytes\n";
        std::cout << "  prefills: " << real_prefills << " genuine, " << replicated
                  << " replicated by host byte copy\n";
        print_perf("real", B, steps, prefill.cycles, step_total, step_cycles);
        std::cout << "\n  SUMMARY gpt2_decode_batch_real batch=" << B << " steps=" << steps
                  << " gate_a_streams=" << gate_a_streams << " id_fail=" << gate_a_id_fail
                  << " logit_fail=" << gate_a_logit_fail << " pad_nonzero=" << pad_nonzero
                  << " gate_b_diff=" << gate_b_diff << " gate_b_vacuous=" << gate_b_control
                  << " memo_fail=" << memo_fail << " prefill_cycles=" << prefill.cycles
                  << " step_cycles=" << step_total.cycles << "\n";
    }
    if (bo.json) print_json("real", B, steps, prefill.cycles, step_total, ok);
    if (!ok) {
        std::cerr << "gpt2_decode_batch real: FAILED\n";
        return kExitMismatch;
    }
    if (!bo.json) {
        std::cout << "  RESULT gpt2_decode_batch_real PASS  (" << gate_a_streams
                  << " stream(s) bit-exact vs the decode golden"
                  << (gate_b ? "; stream 1 bit-exact vs its solo batch-1 re-run" : "") << ")\n";
    }
    return kExitOk;
}

}  // namespace
#endif  // GPT2_HAVE_MANIFEST

// ============================================================================
// SYNTH MODE — 2-layer d_model=128 batched decode with DISTINCT per-stream
// prompts, gated bit-exact vs a host C++ golden AND vs per-stream solo runs.
// Always runs (no weights).
// ============================================================================
namespace {

int run_synth(const Options& opt, const BatchOptions& bo) {
    using namespace gpt2_decode_synth;
    constexpr uint32_t T = GPT2_DECODE_PROMPT, C = 128, NHEAD = GPT2_KV_SYN_N_HEAD, HD = 64;
    constexpr uint32_t FF = 512, NL = GPT2_DECODE_SYN_N_LAYER, VOCAB = 256;
    constexpr uint32_t QKV_N = 3u * C, T_MAX = GPT2_DECODE_T_MAX;

    const uint32_t B = bo.batch ? bo.batch : 2u;
    const uint32_t steps = bo.steps;
    // Upper bound is MAX_STREAMS - 1, not MAX_STREAMS: the per-stream solo
    // cross-check decodes from the cache slot just past the batch.
    if (B < 1u || B >= GPT2_DECODE_MAX_STREAMS) {
        std::cerr << "synth: --batch must be in [1, " << (GPT2_DECODE_MAX_STREAMS - 1u)
                  << "] (one stream slot is reserved for the solo cross-check)\n";
        return kExitError;
    }
    if (steps < 1u || (T + steps - 1u) >= T_MAX) {
        std::cerr << "synth: --steps must be in [1, " << (T_MAX - T) << "]\n";
        return kExitError;
    }
    // ONE elementwise ELF set for every B (the row count is a launch argument).
    // Synth-width LN/resid builds; requant's column count is a runtime kernel
    // arg, so the real-width ELFs serve this width too.
    const RowElfs rows{LAYERNORM_FULL_SYNTH_ELF, REQUANT_PLAIN_ELF, REQUANT_GELU_ELF,
                       RESID_ADD16_SYNTH_ELF, LAYERNORM_SPLIT_SYNTH_ELF};
    const bool batched_attn = use_batched_attention(bo, B);
    const BatchElfs be{MATMUL_SHARED_ELF,
                       gpt2_decode_batch::narrow_elfs(opt),
                       ATTENTION_DECODE_SYNTH_ELF,
                       ATTENTION_DECODE_BATCH_SYNTH_ELF,
                       batched_attn,
                       ATTENTION_DECODE_TENSOR_SYNTH_ELF,
                       use_tensor_attention(bo),
                       rows};

    const LookupTable sfu = load_lookup_table_image(SFU_IMAGE_PATH);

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
    const uint32_t qHead = alloc(T * HD), kHead = alloc(T * HD), vHead = alloc(T * HD),
                   ctxHead = alloc(T * HD);
    const uint32_t ctx = alloc(T * C), projC = alloc(T * C * 4), attn_out = alloc(T * C);
    const uint32_t fc1C = alloc(T * FF * 4), gelu = alloc(T * FF), fc2C = alloc(T * C * 4),
                   mlp_out = alloc(T * C);
    const uint32_t lnf = alloc(T * C), lmC = alloc(T * VOCAB * 4);
    constexpr uint32_t kSynthParamBytes = 128;   // >= the batched arm's 8 words
    static_assert(kSynthParamBytes >= AD_PARAM_BYTES_TENSOR, "attn param block too small");
    const uint32_t attn_params = alloc(kSynthParamBytes), rq_params = alloc(kSynthParamBytes);
    // One cache slot per stream plus one for the solo cross-check.
    const uint32_t kv_stride = NL * gpt2_kv_layer_stride(NHEAD, HD, T_MAX);
    const uint32_t kv_base = alloc((B + 1u) * kv_stride);
    // attention_decode's per-warp score/P rows (DRAM; see gpt2_decode_layout.h).
    const uint32_t ad_row_stride = gpt2_ad_row_stride(T_MAX);
    const uint32_t ad_scratch = alloc(gpt2_ad_scratch_bytes(T_MAX, GPT2_AD_MAX_GWARPS));
    if (p >= GPU_KERNEL_RUNTIME_BASE) {
        std::cerr << "synth: scratch (" << p << ") collides with kernel stacks\n";
        return kExitError;
    }

    // --- prompts: DISTINCT per stream (the stream index enters the mix), so the
    // stream-vs-solo cross-check is not trivially satisfied by identical work.
    // --dup-prompts instead gives stream s prompt (s % 2), which is what puts
    // two streams in one prompt group and so exercises the prefill memoization
    // (and, under --prefill-each, its byte-identity verification). Adjacent
    // streams still differ, so the positive control keeps its teeth.
    std::vector<std::vector<uint32_t>> prompts(B);
    for (uint32_t s = 0; s < B; ++s) {
        prompts[s] = synth_prompt(sd, bo.dup_prompts ? (s % 2u) : s);
    }

    // ======================= C++ GOLDEN =======================
    // Per prompt, the full host trace: entry 0 the prefill result, entry k the
    // k-th decode step. The SAME shared routine the single-stream generation
    // bench runs at B = 1, so the two benches' goldens cannot drift.
    std::vector<StreamTrace> golden(B);
    for (uint32_t s = 0; s < B; ++s) golden[s] = synth_golden_trace(fx, sfu, prompts[s], steps);

    // ======================= DEVICE =======================
    const std::vector<LayerRT> layers = make_layers(fx);
    const BlockDims dims{C, QKV_N, FF, T, T, NHEAD, HD};
    const BlockBufs bufs{resid_cur, resid1, post_ln, qkvC, qkv, qHead, kHead, vHead, ctxHead,
                         ctx, projC, attn_out, fc1C, gelu, fc2C, mlp_out, attn_params, rq_params};
    const MatmulElfs mm = matmul_elfs(opt);
    const ChainElfs pf_elfs{LAYERNORM_FULL_SYNTH_ELF, ATTENTION_HEAD_ELF, mm.shared,
                            REQUANT_PLAIN_ELF, REQUANT_GELU_ELF, RESID_ADD16_SYNTH_ELF,
                            mm.fused_plain, mm.fused_gelu, mm.fused_resid};

    // One stream's prefill: embedding -> NL blocks (+K/V harvest into `slot`'s
    // cache) -> ln_f -> lm_head. Returns the prefill argmax over the vocab.
    Agg prefill;
    auto synth_prefill = [&](const std::vector<uint32_t>& prompt, uint32_t slot,
                             uint32_t& argmax_out, std::vector<int32_t>& logits_out) {
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t c = 0; c < C; ++c) {
                const int8_t w = fx.wte_host[prompt[t] * C + c];
                mem.write16(emb_wte + (t * C + c) * 2u,
                            static_cast<uint16_t>(static_cast<int16_t>(w)));
                mem.write8(emb_wpe + t * C + c, static_cast<uint8_t>(fx.wpe_host[t * C + c]));
            }
        if (!do_launch(model, config, RESID_ADD16_SYNTH_ELF,
                       {emb_wte, emb_wpe, resid_cur, static_cast<uint32_t>(kEmbM1),
                        static_cast<uint32_t>(kEmbM2), ra_arg5(kEmbS, T)},
                       opt.max_cycles, Cls::Resid, prefill, "synth embedding")) {
            return false;
        }
        const uint32_t slot_base =
            gpt2_kv_stream_base(kv_base, slot, NL, NHEAD, HD, T_MAX);
        for (uint32_t L = 0; L < NL; ++L) {
            run_block(model, config, opt, dims, bufs, pf_elfs, layers[L], prefill, [&]() {
                for (uint32_t t = 0; t < T; ++t) {
                    gpt2_decode_batch::append_kv_row(mem, qkv + t * QKV_N, slot_base, L, t, NHEAD,
                                                     HD, C, T_MAX);
                }
            });
            if (g_failed) return false;
        }
        do_launch(model, config, LAYERNORM_FULL_SYNTH_ELF,
                  {resid_cur, lnf, fx.lnf_mln, fx.lnf_bq, ln_arg4(kLnS, T), kEps},
                  opt.max_cycles, Cls::LN, prefill, "ln_f");
        if (g_failed) return false;
        do_launch(model, config, mm.shared, {lnf, fx.lm_wt, lmC, T, VOCAB, C}, opt.max_cycles,
                  Cls::Matmul, prefill, "lm_head");
        if (g_failed) return false;
        logits_out = read_logits_row(mem, lmC, T - 1u, VOCAB, VOCAB);
        int32_t best = INT32_MIN; uint32_t bid = 0;
        for (uint32_t v = 0; v < VOCAB; ++v)
            if (logits_out[v] > best) { best = logits_out[v]; bid = v; }
        argmax_out = bid;
        return true;
    };

    // --- per-stream prefill (distinct prompts => nothing to memoize, unless a
    // future prompt set repeats; the same memo path as real mode runs here).
    std::vector<PrefillSnap> snaps;
    std::vector<uint32_t> fed0(B, 0), snap_of(B, 0);
    uint32_t pf_id_fail = 0, pf_logit_fail = 0, real_prefills = 0, replicated = 0;
    for (uint32_t s = 0; s < B; ++s) {
        const uint32_t slot_base = gpt2_kv_stream_base(kv_base, s, NL, NHEAD, HD, T_MAX);
        int reuse = -1;
        if (!bo.prefill_each) {
            for (size_t i = 0; i < snaps.size(); ++i) {
                if (snaps[i].prompt == prompts[s]) { reuse = static_cast<int>(i); break; }
            }
        }
        if (reuse >= 0) {
            kv_restore(mem, slot_base, snaps[static_cast<size_t>(reuse)].kv);
            fed0[s] = snaps[static_cast<size_t>(reuse)].first_token;
            snap_of[s] = static_cast<uint32_t>(reuse);
            ++replicated;
            continue;
        }
        std::vector<int32_t> pf_logits;
        if (!synth_prefill(prompts[s], s, fed0[s], pf_logits)) {
            std::cerr << "synth: stream " << s << " prefill failed\n";
            return kExitIncomplete;
        }
        pf_id_fail += (fed0[s] != golden[s].ids[0]);
        pf_logit_fail += (pf_logits != golden[s].logits[0]);
        snap_of[s] = static_cast<uint32_t>(snaps.size());
        snaps.push_back(PrefillSnap{prompts[s], kv_snapshot(mem, slot_base, kv_stride), fed0[s]});
        ++real_prefills;
    }

    // --- MEMO-VERIFY (--prefill-each): streams sharing a prompt were prefilled
    // independently here, so their snapshots must be byte-identical. Reached
    // with --dup-prompts, which is what puts two streams in one prompt group.
    uint32_t memo_groups = 0, memo_fail = 0;
    if (bo.prefill_each) memo_groups = verify_memo_groups(snaps, memo_fail);

    // --- decode setup: pad rows B..63 of the A-staging buffers ---
    zero_rows(mem, post_ln, C, B);
    zero_rows(mem, ctx, C, B);
    zero_rows(mem, gelu, FF, B);
    zero_rows(mem, lnf, C, B);

    const DecodeModel M{
        0u, fx.wte_base, fx.wpe_base, kEmbM1, kEmbM2, kEmbS,
        fx.lm_wt, fx.lnf_mln, fx.lnf_bq, kLnS, kEps,
        C, QKV_N, FF, VOCAB, VOCAB, NHEAD, HD, T_MAX, kv_base,
        ad_scratch, ad_row_stride,
    };
    const DecodeBufs db{emb_wte, emb_wpe, resid_cur, resid1, post_ln, qkvC, qkv,
                        ctx, projC, attn_out, fc1C, gelu, fc2C, mlp_out, lnf, lmC,
                        attn_params, rq_params};

    // --- batched decode steps ---
    std::vector<StreamTrace> traces;
    std::vector<uint64_t> step_cycles;
    Agg step_total;
    if (!run_steps(model, config, opt, M, layers, db, be, T, fed0, steps, traces, step_cycles,
                   step_total)) {
        std::cerr << "synth: a batched decode launch failed\n";
        return kExitIncomplete;
    }

    // --- gate (i): every stream vs its C++ golden ---
    uint32_t g_id_fail = pf_id_fail, g_logit_fail = pf_logit_fail;
    for (uint32_t s = 0; s < B; ++s) {
        for (uint32_t k = 0; k < steps; ++k) {
            g_id_fail += (traces[s].ids[k] != golden[s].ids[k + 1u]);
            g_logit_fail += (traces[s].logits[k] != golden[s].logits[k + 1u]);
        }
    }

    // --- PAD-ROW gate: rows B..63 must still be all-zero ---
    uint64_t pad_nonzero = 0;
    if (B < kMPad) {
        pad_nonzero += count_nonzero_rows(mem, post_ln, C, B);
        pad_nonzero += count_nonzero_rows(mem, ctx, C, B);
        pad_nonzero += count_nonzero_rows(mem, gelu, FF, B);
        pad_nonzero += count_nonzero_rows(mem, lnf, C, B);
    }

    // --- gate (ii): every stream vs a batch-1 solo re-run of its own prompt,
    // decoded from an independent copy of its post-prefill KV cache in the slot
    // just past the batch. ---
    const uint32_t solo_slot = B;
    uint32_t solo_diff = 0, solo_control = 0;
    Agg solo_total;
    std::vector<uint64_t> solo_step_cycles;
    {
        // The solo re-runs always use the LOOPED arm's unmodified single-stream
        // attention kernel, so when the batch ran batched this doubles as a
        // cross-arm oracle (see also the whole-batch A/B below).
        BatchElfs be_solo = be;
        be_solo.batched_attn = false;
        DecodeModel Ms = M;
        Ms.kv_base = gpt2_kv_stream_base(kv_base, solo_slot, NL, NHEAD, HD, T_MAX);
        for (uint32_t s = 0; s < B; ++s) {
            const PrefillSnap& sn = snaps[snap_of[s]];
            kv_restore(mem, Ms.kv_base, sn.kv);
            std::vector<StreamTrace> solo;
            if (!run_steps(model, config, opt, Ms, layers, db, be_solo, T, {sn.first_token}, steps,
                           solo, solo_step_cycles, solo_total)) {
                std::cerr << "synth: solo re-run of stream " << s << " failed\n";
                return kExitIncomplete;
            }
            solo_diff += trace_diff_steps(traces[s], solo[0]);
        }
        // POSITIVE CONTROL: adjacent streams must actually differ.
        for (uint32_t s = 1; s < B; ++s) {
            solo_control += (trace_diff_steps(traces[s - 1u], traces[s]) == 0u) ? 1u : 0u;
        }
    }

    // --- gate (iii): WHOLE-BATCH CROSS-ARM A/B. Re-run the identical batch on
    // the other attention arm from restored post-prefill caches; the two arms
    // must agree bit-for-bit on every stream and every step. This is the gate
    // that keeps the looped arm alive as an oracle for the batched arm (the
    // default), which is bit-exact by construction. ---
    uint32_t arm_diff = 0;
    Agg arm_total;
    std::vector<uint64_t> arm_step_cycles;
    {
        BatchElfs be_alt = be;
        be_alt.tensor_attn = false;   // the A/B partner is always a scalar arm
        be_alt.batched_attn = !be.use_batched_attn();
        for (uint32_t s = 0; s < B; ++s) {
            kv_restore(mem, gpt2_kv_stream_base(kv_base, s, NL, NHEAD, HD, T_MAX),
                       snaps[snap_of[s]].kv);
        }
        std::vector<StreamTrace> alt;
        if (!run_steps(model, config, opt, M, layers, db, be_alt, T, fed0, steps, alt,
                       arm_step_cycles, arm_total)) {
            std::cerr << "synth: cross-arm re-run failed\n";
            return kExitIncomplete;
        }
        for (uint32_t s = 0; s < B; ++s) arm_diff += trace_diff_steps(traces[s], alt[s]);
    }

    // ---- report ----
    const bool ok = (g_id_fail == 0) && (g_logit_fail == 0) && (pad_nonzero == 0) &&
                    (solo_diff == 0) && (solo_control == 0) && (arm_diff == 0) &&
                    (memo_fail == 0);
    if (!bo.json) {
        std::cout << "gpt2_decode_batch (C kernel_cc, synthetic-small: " << NL
                  << " layers, d_model=" << C << ", " << NHEAD << " heads, d_ff=" << FF
                  << ", vocab=" << VOCAB << ", T=" << T << ", batch=" << B << ", steps=" << steps
                  << ")\n";
        std::cout << "  resident warps: " << opt.num_warps << "  backend: " << opt.memory_backend
                  << "  attention arm: " << (be.use_tensor_attn() ? "tensor" : be.use_batched_attn() ? "batched" : "looped") << "\n";
        std::cout << "  prefills: " << real_prefills << " genuine, " << replicated
                  << " replicated ("
                  << (bo.dup_prompts ? "prompt s%2 per stream" : "distinct prompts per stream")
                  << ")\n";
        for (uint32_t s = 0; s < B; ++s) {
            std::cout << "  stream " << s << " ids:";
            std::cout << " " << fed0[s];
            for (uint32_t k = 0; k < steps; ++k) std::cout << " " << traces[s].ids[k];
            std::cout << "   (golden";
            for (uint32_t k = 0; k <= steps; ++k) std::cout << " " << golden[s].ids[k];
            std::cout << ")\n";
        }
        std::cout << "  GATE golden : id mismatches " << g_id_fail << ", logits-row mismatches "
                  << g_logit_fail << "\n";
        std::cout << "  GATE solo   : " << B << " stream(s) vs batch-1 re-run, " << solo_diff
                  << " differing steps; positive control "
                  << (solo_control == 0 ? "OK (streams differ)" : "VACUOUS (identical streams!)")
                  << "\n";
        std::cout << "  GATE pad-row: rows " << B << ".." << (kMPad - 1u)
                  << " of post_ln/ctx/gelu/ln_f -> " << pad_nonzero << " nonzero bytes\n";
        std::cout << "  GATE arm A/B: " << (be.use_tensor_attn() ? "tensor" : be.use_batched_attn() ? "batched" : "looped")
                  << " vs " << (be.use_tensor_attn() || !be.use_batched_attn() ? "batched" : "looped") << " attention, "
                  << arm_diff << " differing (stream, step) pairs; other-arm step cycles "
                  << arm_total.cycles << " vs " << step_total.cycles << "\n";
        std::cout << "  GATE memo   : "
                  << (bo.prefill_each
                          ? std::to_string(memo_groups) + " multi-stream prompt group(s), " +
                                std::to_string(memo_fail) + " byte-differing snapshot(s)"
                          : std::string("not run (memoized prefill; --prefill-each verifies)"))
                  << "\n";
        print_perf("synth", B, steps, prefill.cycles, step_total, step_cycles);
        std::cout << "  solo cross-check cycles (" << B << " x " << steps
                  << " batch-1 steps): " << solo_total.cycles << "  per step:";
        for (const uint64_t c : solo_step_cycles) std::cout << " " << c;
        std::cout << "\n  cross-arm re-run cycles (" << steps << " batched steps): "
                  << arm_total.cycles << "  per step:";
        for (const uint64_t c : arm_step_cycles) std::cout << " " << c;
        std::cout << "\n";
    }
    if (!ok) {
        if (bo.json) print_json("synth", B, steps, prefill.cycles, step_total, false);
        std::cerr << "gpt2_decode_batch synth: MISMATCH (golden id " << g_id_fail << " / logits "
                  << g_logit_fail << ", solo " << solo_diff << ", pad " << pad_nonzero
                  << ", control " << solo_control << ", arm " << arm_diff << ", memo " << memo_fail
                  << ")\n";
        return kExitMismatch;
    }
    if (bo.json) {
        print_json("synth", B, steps, prefill.cycles, step_total, true);
        return kExitOk;
    }
    // canonical metric lines for run_workload_benchmarks.sh
    std::cout << "  cycles: "
              << (prefill.cycles + step_total.cycles + solo_total.cycles + arm_total.cycles)
              << "\n";
    std::cout << "  issued instructions: "
              << (prefill.issued + step_total.issued + solo_total.issued + arm_total.issued)
              << "\n";
    std::cout << "  RESULT gpt2_decode_batch_synth PASS (B=" << B << " x " << steps
              << " decode steps bit-exact vs the C++ golden, vs per-stream batch-1 re-runs, "
                 "and across both attention arms)\n";
    return kExitOk;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const BatchOptions bo = extract_batch_options(argc, argv);
        if (!gpu_sim::apply_rtl_mode(bo.rtl, bo.rtl_cl, SFU_IMAGE_PATH)) {
            return kExitError;
        }
        const Options options = parse_options(argc, argv, GPT2_ARTIFACTS_DIR);
        if (!wspec_warp_gate(options)) {
            return kExitSkip;
        }
        if (options.real_mode) {
#if defined(GPT2_HAVE_MANIFEST)
            return run_real(options, bo);
#else
            std::cout << "SKIP: --real requires gpt2_manifest.h (models/gpt2/artifacts/)\n";
            return kExitSkip;
#endif
        }
        return run_synth(options, bo);
    } catch (const std::exception& e) {
        std::cerr << "gpt2_decode_batch_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
