// ============================================================================
// gpt2_decode_batch_cc_bench.cpp — GPT-2 BATCHED LOCKSTEP decode: B independent
// token streams advanced one position per step through ONE pass of the decode
// launch chain, Phase 1B of project-plans/widely-weaving-wren.md.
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
// non-goal (plan § Non-goals).
//
// ATTENTION ARM A/B (plan § Phase 2). Two interchangeable, bit-identical arms:
// the v1 LOOPED arm (B sequential launches of the unmodified single-stream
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
//     (so the cross-check below has teeth). Per stream, two checks: (i) the
//     prefill logits row + every decode step's logits row and token id bit-exact
//     vs a host C++ golden composed from tests/common/gpt2_stage_goldens.h, and
//     (ii) STREAM-VS-SOLO — the same prompt re-run batch-1 in the same process
//     from an independent copy of its post-prefill KV cache, ON THE LOOPED ARM,
//     required to match the batched stream bit-for-bit; and (iii) WHOLE-BATCH
//     CROSS-ARM — the identical batch re-run on the other attention arm from
//     restored caches, required to match every stream and step. Plus the B<tile
//     PAD-ROW gate (plan Risk #2): with B < 16 live rows, rows B..63 of the four
//     matmul A-staging buffers must still be all-zero after the last step.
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
// which is exactly what replication produces (run it at --real --batch 4
// --steps 1 --prefill-each; B=2 is reserved for gate B's distinct prompts).
//
// CLI: --batch B (default 16 real / 2 synth), --steps N (default 2; N is the
// number of batched DECODE steps after prefill), --real, --artifacts-dir=<dir>,
// --num-warps=N, --max-cycles=N, --prefill-each, --looped-attention,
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
#include "attention_decode_params.h"
#include "attention_head_params.h"
#include "gpt2_decode_batch.h"
#include "gpt2_decode_layout.h"
#include "gpt2_prefill_chain.h"
#include "gpt2_prefill_synth.h"
#include "requant_epilog_params.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#if defined(GPT2_HAVE_MANIFEST)
#include "gpt2_layout.h"
#include "gpt2_manifest.h"
#include "gpt2_layer_consts.h"
#include "gpt2_prefill_layout.h"
#include "gpt2_decode_prefill.h"   // shared real-weight prefill (weights, embed, blocks, head)
#endif

#ifndef LAYERNORM_FULL_ELF
#define LAYERNORM_FULL_ELF "layernorm_full_cc_kernel.elf"
#endif
#ifndef ATTENTION_HEAD_ELF
#define ATTENTION_HEAD_ELF "attention_head_cc_kernel.elf"
#endif
// Matmul ELF macros + arm selection (matmul_elfs / wspec_warp_gate) come from
// gpt2_prefill_chain.h; CMake target_compile_definitions supply the real paths.
#ifndef REQUANT_PLAIN_ELF
#define REQUANT_PLAIN_ELF "requant_epilog_plain_cc_kernel.elf"
#endif
#ifndef REQUANT_GELU_ELF
#define REQUANT_GELU_ELF "requant_epilog_gelu_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_ELF
#define RESID_ADD16_ELF "resid_add16_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_ELF
#define ATTENTION_DECODE_ELF "attention_decode_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_SYNTH_ELF
#define ATTENTION_DECODE_SYNTH_ELF "attention_decode_synth_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_BATCH_ELF
#define ATTENTION_DECODE_BATCH_ELF "attention_decode_batch_cc_kernel.elf"
#endif
#ifndef ATTENTION_DECODE_BATCH_SYNTH_ELF
#define ATTENTION_DECODE_BATCH_SYNTH_ELF "attention_decode_batch_synth_cc_kernel.elf"
#endif
#ifndef LAYERNORM_FULL_SYNTH_ELF
#define LAYERNORM_FULL_SYNTH_ELF "layernorm_full_synth_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_SYNTH_ELF
#define RESID_ADD16_SYNTH_ELF "resid_add16_synth_cc_kernel.elf"
#endif
// Row-count (B) elementwise builds. Row count 1 is the pre-existing "t1" naming;
// rows 2/4/8/16 are the widely-weaving-wren Phase-0B DEFINES combos. requant has
// NO synth-width variant on purpose: its column count is a runtime kernel arg,
// so the real-width RQ_ROWS=B ELFs serve both widths.
#ifndef LAYERNORM_FULL_T1_ELF
#define LAYERNORM_FULL_T1_ELF "layernorm_full_t1_cc_kernel.elf"
#endif
#ifndef REQUANT_PLAIN_T1_ELF
#define REQUANT_PLAIN_T1_ELF "requant_epilog_plain_t1_cc_kernel.elf"
#endif
#ifndef REQUANT_GELU_T1_ELF
#define REQUANT_GELU_T1_ELF "requant_epilog_gelu_t1_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_T1_ELF
#define RESID_ADD16_T1_ELF "resid_add16_t1_cc_kernel.elf"
#endif
#ifndef LAYERNORM_FULL_SYNTH_T1_ELF
#define LAYERNORM_FULL_SYNTH_T1_ELF "layernorm_full_synth_t1_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_SYNTH_T1_ELF
#define RESID_ADD16_SYNTH_T1_ELF "resid_add16_synth_t1_cc_kernel.elf"
#endif
// Standalone-compile fallbacks for the B-row builds (CMake supplies the real
// paths). GPT2_BATCH_ROW_ELFS(B) expands to the four real-width ELF paths in
// RowElfs field order.
#ifndef LAYERNORM_FULL_B2_ELF
#define LAYERNORM_FULL_B2_ELF "layernorm_full_b2_cc_kernel.elf"
#endif
#ifndef LAYERNORM_FULL_B4_ELF
#define LAYERNORM_FULL_B4_ELF "layernorm_full_b4_cc_kernel.elf"
#endif
#ifndef LAYERNORM_FULL_B8_ELF
#define LAYERNORM_FULL_B8_ELF "layernorm_full_b8_cc_kernel.elf"
#endif
#ifndef LAYERNORM_FULL_B16_ELF
#define LAYERNORM_FULL_B16_ELF "layernorm_full_b16_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_B2_ELF
#define RESID_ADD16_B2_ELF "resid_add16_b2_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_B4_ELF
#define RESID_ADD16_B4_ELF "resid_add16_b4_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_B8_ELF
#define RESID_ADD16_B8_ELF "resid_add16_b8_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_B16_ELF
#define RESID_ADD16_B16_ELF "resid_add16_b16_cc_kernel.elf"
#endif
#ifndef REQUANT_PLAIN_B2_ELF
#define REQUANT_PLAIN_B2_ELF "requant_epilog_plain_b2_cc_kernel.elf"
#endif
#ifndef REQUANT_PLAIN_B4_ELF
#define REQUANT_PLAIN_B4_ELF "requant_epilog_plain_b4_cc_kernel.elf"
#endif
#ifndef REQUANT_PLAIN_B8_ELF
#define REQUANT_PLAIN_B8_ELF "requant_epilog_plain_b8_cc_kernel.elf"
#endif
#ifndef REQUANT_PLAIN_B16_ELF
#define REQUANT_PLAIN_B16_ELF "requant_epilog_plain_b16_cc_kernel.elf"
#endif
#ifndef REQUANT_GELU_B2_ELF
#define REQUANT_GELU_B2_ELF "requant_epilog_gelu_b2_cc_kernel.elf"
#endif
#ifndef REQUANT_GELU_B4_ELF
#define REQUANT_GELU_B4_ELF "requant_epilog_gelu_b4_cc_kernel.elf"
#endif
#ifndef REQUANT_GELU_B8_ELF
#define REQUANT_GELU_B8_ELF "requant_epilog_gelu_b8_cc_kernel.elf"
#endif
#ifndef REQUANT_GELU_B16_ELF
#define REQUANT_GELU_B16_ELF "requant_epilog_gelu_b16_cc_kernel.elf"
#endif
#ifndef LAYERNORM_FULL_SYNTH_B2_ELF
#define LAYERNORM_FULL_SYNTH_B2_ELF "layernorm_full_synth_b2_cc_kernel.elf"
#endif
#ifndef LAYERNORM_FULL_SYNTH_B4_ELF
#define LAYERNORM_FULL_SYNTH_B4_ELF "layernorm_full_synth_b4_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_SYNTH_B2_ELF
#define RESID_ADD16_SYNTH_B2_ELF "resid_add16_synth_b2_cc_kernel.elf"
#endif
#ifndef RESID_ADD16_SYNTH_B4_ELF
#define RESID_ADD16_SYNTH_B4_ELF "resid_add16_synth_b4_cc_kernel.elf"
#endif
#define GPT2_BATCH_ROW_ELFS(B)                                             \
    LAYERNORM_FULL_B##B##_ELF, REQUANT_PLAIN_B##B##_ELF,                   \
        REQUANT_GELU_B##B##_ELF, RESID_ADD16_B##B##_ELF
#ifndef SFU_IMAGE_PATH
#define SFU_IMAGE_PATH "sfu_gpt2_image.bin"
#endif
#ifndef GPT2_ARTIFACTS_DIR
#define GPT2_ARTIFACTS_DIR ""
#endif

using namespace gpu_sim;
using namespace gpt2_chain;
using gpt2_decode_batch::BatchElfs;
using gpt2_decode_batch::BatchStageGate;
using gpt2_decode_batch::DecodeBufs;
using gpt2_decode_batch::DecodeModel;
using gpt2_decode_batch::kMPad;
using gpt2_decode_batch::RowElfs;
using gpt2_decode_batch::run_decode_step_batched;

namespace {

// ---- bench-local options (extracted before the shared parser, which rejects
// unknown arguments) ---------------------------------------------------------
struct BatchOptions {
    uint32_t batch = 0;          // 0 => mode default (16 real / 2 synth)
    uint32_t steps = 2;          // batched DECODE steps after prefill
    bool prefill_each = false;   // force a genuine per-stream prefill
    bool json = false;
    // ATTENTION ARM A/B (plan § Phase 2). Neither flag => the shape-aware
    // default in use_batched_attention(); the flags force one arm for the A/B
    // measurement and for keeping both arms under CI.
    bool looped_attention = false;
    bool batched_attention = false;
};

// Resolve the attention arm for a batch size. SHAPE-AWARE DEFAULT, mirroring
// gpt2_prefill_chain.h's wspec-matmul default: the batched kernel's win is the
// removal of B-1 launch serializations plus the packing of the flattened
// (head, stream) waves, so it needs B >= 2 to have anything to remove. At B = 1
// the two arms do identical work and the looped arm runs the unmodified
// single-stream ELF, which keeps the shipped batch-1 decode path byte-identical.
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
        } else if (a == "--json") {
            bo.json = true;
        } else {
            argv[w++] = argv[i];
        }
    }
    argc = w;
    if (bo.looped_attention && bo.batched_attention) {
        throw std::invalid_argument(
            "--looped-attention and --batched-attention are mutually exclusive arms");
    }
    return bo;
}

// ---- cycle bookkeeping -----------------------------------------------------
void fold(Agg& tot, const Agg& a) {
    tot.cycles += a.cycles;
    tot.issued += a.issued;
    tot.tensor_tile += a.tensor_tile;
    tot.twait += a.twait;
    tot.barriers += a.barriers;
    tot.divergent += a.divergent;
    for (int ci = 0; ci < kNumCls; ++ci) tot.cls_cycles[ci] += a.cls_cycles[ci];
}

void print_class_split(const Agg& a) {
    for (int ci = 0; ci < kNumCls; ++ci) {
        const double pct = a.cycles ? 100.0 * static_cast<double>(a.cls_cycles[ci]) /
                                          static_cast<double>(a.cycles)
                                    : 0.0;
        std::cout << "    " << std::left << std::setw(10) << cls_name(static_cast<Cls>(ci))
                  << std::right << std::setw(14) << a.cls_cycles[ci] << std::fixed
                  << std::setprecision(1) << std::setw(7) << pct << "%\n";
    }
}

// ---- per-stream decode trace ------------------------------------------------
// One entry per executed decode step: the full int32 logits row over the TRUE
// vocab and the argmax token id. Batched and solo runs produce the same shape,
// which is what makes the stream-vs-solo gate a plain memcmp.
struct StreamTrace {
    std::vector<uint32_t> ids;
    std::vector<std::vector<int32_t>> logits;
};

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

// Count nonzero bytes in rows [from, kMPad) — the pad-row gate (plan Risk #2).
uint64_t count_nonzero_rows(FlatMemory& mem, uint32_t base, uint32_t row_bytes, uint32_t from) {
    uint64_t bad = 0;
    for (uint32_t r = from; r < kMPad; ++r) {
        const uint32_t rb = base + r * row_bytes;
        for (uint32_t i = 0; i < row_bytes; ++i) bad += (mem.read8(rb + i) != 0);
    }
    return bad;
}

// ---- report ----------------------------------------------------------------
// The measurement the plan asks for, per B: total step cycles, cycles/token and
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
       << ",\n  \"issued_instructions\": " << step_total.issued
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
    namespace pf = gpt2_decode_prefill;

    static_assert(GPT2_KV_BASE >= kScratchEnd,
                  "KV cache base overlaps the prefill scratch region");
    static_assert(static_cast<uint64_t>(GPT2_KV_BASE) + GPT2_KV_ALL_STREAMS_BYTES <= GPT2_MEM_BYTES,
                  "batched KV cache overruns the 512 MiB map");
    static_assert(kI32_Vocab == kMPad * kVocabPad * 4u, "lm_head C region size");
    static_assert(kParam >= AD_PARAM_BYTES_BATCHED,
                  "attention param region must hold the batched arm's words [4..7]");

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
    if (kT + steps - 1u >= GPT2_DECODE_T_MAX) {
        std::cerr << "  KV bound violated: last fed position " << (kT + steps - 1u)
                  << " >= T_MAX " << GPT2_DECODE_T_MAX << "\n";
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

    if (!bo.json) {
        std::cout << "gpt2_decode_batch (real weights): num_warps=" << opt.num_warps
                  << " backend=" << opt.memory_backend << " batch=" << B << " steps=" << steps
                  << (bo.prefill_each ? " prefill-each" : " prefill-memoized")
                  << " attention=" << (use_batched_attention(bo, B) ? "batched" : "looped")
                  << "\n";
        std::cout << "  gates: A (identical prompts vs decode golden)"
                  << (gate_b ? " + B (stream 1 = study prompt rotated by 32, stream-vs-solo)" : "")
                  << "\n";
    }

    // Resolve the row-count ELF set BEFORE any simulation: an unbuilt B is a
    // harness configuration error, and finding out after B prefills would waste
    // tens of millions of simulated cycles.
    std::map<uint32_t, RowElfs> rows{
        {1u, RowElfs{LAYERNORM_FULL_T1_ELF, REQUANT_PLAIN_T1_ELF, REQUANT_GELU_T1_ELF,
                     RESID_ADD16_T1_ELF}},
        {2u, RowElfs{GPT2_BATCH_ROW_ELFS(2)}},
        {4u, RowElfs{GPT2_BATCH_ROW_ELFS(4)}},
        {8u, RowElfs{GPT2_BATCH_ROW_ELFS(8)}},
        {16u, RowElfs{GPT2_BATCH_ROW_ELFS(16)}},
    };
    const bool batched_attn = use_batched_attention(bo, B);
    const BatchElfs be{MATMUL_SHARED_ELF,        MATMUL_MT16_ELF, ATTENTION_DECODE_ELF,
                       ATTENTION_DECODE_BATCH_ELF, batched_attn,  rows};
    be.elfs_for_rows(B);   // throws with the built-row-count list if B is unbuilt

    std::cout << "  pre-transposing weights (12 layers + lm_head)...\n";
    pf::prep_weights(mem, bin);
    const std::vector<LayerRT> layers = pf::build_layers(AB);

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
        const uint32_t kv_base = gpt2_kv_base_of_stream(s);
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
        if (!pf::embed_prompt(model, config, opt, toks.data(), prefill)) return kExitIncomplete;
        // The study prompt's embedding has a golden; the rotated one does not.
        if (prompts[s] == study_prompt) {
            h0_fail += (compare_region<int16_t>(model, kResidCur, g_h0, kT * kC,
                                                "prefill h0.resid") != 0);
        }
        if (!pf::run_blocks(model, config, opt, layers, kv_base, prefill)) return kExitIncomplete;
        uint32_t logits_row = 0;
        if (!pf::run_head(model, config, opt, prefill, logits_row)) return kExitIncomplete;
        fed0[s] = pf::argmax_true_vocab(mem, logits_row);
        snap_of[s] = static_cast<uint32_t>(snaps.size());
        snaps.push_back(PrefillSnap{prompts[s], kv_snapshot(mem, kv_base, GPT2_KV_STREAM_STRIDE),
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
                    ++memo_fail;
                }
            }
            if (members > 1u) ++memo_groups;
        }
        std::cout << "  MEMO-VERIFY: " << real_prefills << " genuine prefills, " << memo_groups
                  << " multi-stream prompt group(s), " << memo_fail
                  << " byte-differing snapshot(s)\n";
    }

    // ---- decode setup: pad rows B..63 of the A-staging buffers -------------
    zero_rows(mem, kPostLn, kC, B);
    zero_rows(mem, kCtx, kC, B);
    zero_rows(mem, kGelu, kFF, B);
    zero_rows(mem, kLnf, kC, B);

    const DecodeModel M{
        AB, GPT2_wte_q_OFF, GPT2_wpe_q_OFF,
        GPT2_emb_M16_1, GPT2_emb_M16_2, GPT2_emb_s16,
        kLmWt,
        AB + GPT2_lnf_Mln_OFF, AB + GPT2_lnf_bq_OFF, GPT2_lnf_s, GPT2_lnf_eps_ssq,
        kC, kQkvN, kFF, kVocabPad, kVocabTrue, kNHead, kHD, GPT2_DECODE_T_MAX,
        GPT2_KV_BASE,
    };
    const DecodeBufs db{kEmbWte, kEmbWpe, kResidCur, kResid1, kPostLn, kQkvC, kQkv,
                        kCtx, kProjC, kAttnOut, kFc1C, kGelu, kFc2C, kMlpOut, kLnf,
                        kLmC, kAttnParams, kRqParams};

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
        pad_nonzero += count_nonzero_rows(mem, kPostLn, kC, B);
        pad_nonzero += count_nonzero_rows(mem, kCtx, kC, B);
        pad_nonzero += count_nonzero_rows(mem, kGelu, kFF, B);
        pad_nonzero += count_nonzero_rows(mem, kLnf, kC, B);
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
        kv_restore(mem, gpt2_kv_base_of_stream(solo_slot), s1.kv);
        DecodeModel Ms = M;
        Ms.kv_base = gpt2_kv_base_of_stream(solo_slot);
        // The solo re-run always uses the LOOPED arm's unmodified single-stream
        // kernel. When the batch ran batched (the B >= 2 default), this gate is
        // therefore ALSO the cross-arm oracle: batched stream 1 must equal a
        // looped batch-1 run bit-for-bit.
        BatchElfs be_solo = be;
        be_solo.batched_attn = false;
        std::vector<StreamTrace> solo;
        std::vector<uint64_t> solo_cycles;
        Agg solo_total;
        if (!run_steps(model, config, opt, Ms, layers, db, be_solo, kT, {s1.first_token}, steps,
                       solo, solo_cycles, solo_total)) {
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
                      << "\n";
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
    // Row-count ELF set, resolved BEFORE any simulation so an unbuilt B fails
    // fast. Synth-width LN/resid builds; requant's column count is a runtime
    // kernel arg, so the real-width RQ_ROWS=B ELFs serve this width too.
    std::map<uint32_t, RowElfs> rows{
        {1u, RowElfs{LAYERNORM_FULL_SYNTH_T1_ELF, REQUANT_PLAIN_T1_ELF, REQUANT_GELU_T1_ELF,
                     RESID_ADD16_SYNTH_T1_ELF}},
        {2u, RowElfs{LAYERNORM_FULL_SYNTH_B2_ELF, REQUANT_PLAIN_B2_ELF, REQUANT_GELU_B2_ELF,
                     RESID_ADD16_SYNTH_B2_ELF}},
        {4u, RowElfs{LAYERNORM_FULL_SYNTH_B4_ELF, REQUANT_PLAIN_B4_ELF, REQUANT_GELU_B4_ELF,
                     RESID_ADD16_SYNTH_B4_ELF}},
    };
    const bool batched_attn = use_batched_attention(bo, B);
    const BatchElfs be{MATMUL_SHARED_ELF,
                       MATMUL_MT16_ELF,
                       ATTENTION_DECODE_SYNTH_ELF,
                       ATTENTION_DECODE_BATCH_SYNTH_ELF,
                       batched_attn,
                       rows};
    be.elfs_for_rows(B);   // throws with the built-row-count list if B is unbuilt

    const LookupTable sfu = load_lookup_table_image(SFU_IMAGE_PATH);

    // --- DRAM map (64 MB config; clear of kernel stacks @ [0x03F00000)) ---
    uint32_t p = 0x00100000u;
    auto alloc = [&](uint32_t bytes) { uint32_t b = p; p += (bytes + 127u) & ~127u; return b; };
    struct LW { uint32_t qkv, proj, fc1, fc2; };
    std::vector<LW> lw(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        lw[L].qkv = alloc(C * QKV_N); lw[L].proj = alloc(C * C);
        lw[L].fc1 = alloc(C * FF); lw[L].fc2 = alloc(FF * C);
    }
    const uint32_t lmWt = alloc(C * VOCAB);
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
    const uint32_t wteBase = alloc(VOCAB * C), wpeBase = alloc(T_MAX * C);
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
    static_assert(kSynthParamBytes >= AD_PARAM_BYTES_BATCHED, "attn param block too small");
    const uint32_t attn_params = alloc(kSynthParamBytes), rq_params = alloc(kSynthParamBytes);
    // One cache slot per stream plus one for the solo cross-check.
    const uint32_t kv_stride = NL * gpt2_kv_layer_stride(NHEAD, HD, T_MAX);
    const uint32_t kv_base = alloc((B + 1u) * kv_stride);
    if (p >= 0x03F00000u) {
        std::cerr << "synth: scratch (" << p << ") collides with kernel stacks\n";
        return kExitError;
    }

    SimConfig config;
    config.num_warps = opt.num_warps;
    config.memory_backend = opt.memory_backend;
    config.dramsim3_config_path = opt.dramsim3_config_path;
    config.validate();
    FunctionalModel model(config);
    load_lookup_table(model, SFU_IMAGE_PATH);
    auto& mem = model.memory();

    // --- deterministic synthetic weights + constants (shared generators) ---
    using namespace gpt2_synth;
    // Same constant set as the single-stream generation bench: qkv/proj/fc2/gelu
    // shifts in the fused-epilog hi range [33,63] and fc1 in the lo range [1,31]
    // (matmul_fused_params.h contract), mirroring the real manifest ranges.
    const uint32_t kLnS = 30, kQkvS = 33, kProjS = 33, kFc1S = 20, kGeluS = 33, kFc2S = 33;
    const uint32_t kEps = 0;
    const int32_t kScoreM = 1632463904; const uint32_t kScoreS = 30, kCtxS = 45;
    const int32_t kResid1H = 1077045, kResid1A = 1077748313; const uint32_t kResid1S = 22;
    const int32_t kResid2H = 764720, kResid2A = 1075888625; const uint32_t kResid2S = 22;
    const int32_t kEmbM1 = 33554432, kEmbM2 = 16777216; const uint32_t kEmbS = 22;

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

    std::vector<int8_t> wte_host(static_cast<size_t>(VOCAB) * C),
        wpe_host(static_cast<size_t>(T_MAX) * C);
    for (uint32_t v = 0; v < VOCAB; ++v)
        for (uint32_t c = 0; c < C; ++c) {
            const int8_t w = sy_i8(0x6000u + v * 131u + c * 977u);
            wte_host[v * C + c] = w; mem.write8(wteBase + v * C + c, static_cast<uint8_t>(w));
        }
    for (uint32_t t = 0; t < T_MAX; ++t)
        for (uint32_t c = 0; c < C; ++c) {
            const int8_t w = sy_i8(0x7000u + t * 131u + c * 977u);
            wpe_host[t * C + c] = w; mem.write8(wpeBase + t * C + c, static_cast<uint8_t>(w));
        }

    // DISTINCT prompt per stream (the stream index enters the mix), so the
    // stream-vs-solo cross-check is not trivially satisfied by identical work.
    auto stream_prompt = [&](uint32_t s) {
        std::vector<uint32_t> pr(T);
        for (uint32_t t = 0; t < T; ++t) {
            pr[t] = sy_mix(0x8000u + s * 0x9E3779B9u + t * 2654435761u) % VOCAB;
        }
        return pr;
    };
    std::vector<std::vector<uint32_t>> prompts(B);
    for (uint32_t s = 0; s < B; ++s) prompts[s] = stream_prompt(s);

    // ======================= C++ GOLDEN =======================
    using namespace gpt2_golden;
    auto ln_row = [&](const int16_t* x, const std::vector<int32_t>& mln,
                      const std::vector<int32_t>& bq, uint32_t s, int8_t* out) {
        ln_reference_row(x, C, kLnP, kLnQ, mln.data(), bq.data(), s, kEps, sfu, kFidRsqrt, out);
    };
    // Full host trace for ONE prompt: index 0 is the prefill result, index k the
    // k-th decode step. Structurally identical to the single-stream generation
    // bench's golden, parameterized by the prompt.
    auto golden_trace = [&](const std::vector<uint32_t>& prompt) {
        StreamTrace tr;
        std::vector<std::vector<int8_t>> Kmir(
            NL, std::vector<int8_t>(static_cast<size_t>(NHEAD) * T_MAX * HD, 0));
        std::vector<std::vector<int8_t>> Vmir(
            NL, std::vector<int8_t>(static_cast<size_t>(NHEAD) * T_MAX * HD, 0));
        std::vector<int16_t> gr(static_cast<size_t>(T) * C);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t c = 0; c < C; ++c)
                gr[t * C + c] = resid_add16_elem(static_cast<int16_t>(wte_host[prompt[t] * C + c]),
                                                 wpe_host[t * C + c], kEmbM1, kEmbM2, kEmbS);
        for (uint32_t L = 0; L < NL; ++L) {
            std::vector<int8_t> pln(T * C);
            for (uint32_t t = 0; t < T; ++t)
                ln_row(&gr[t * C], hc[L].ln1_mln, hc[L].ln1_bq, kLnS, &pln[t * C]);
            std::vector<int32_t> qc(T * QKV_N);
            matmul_i32(pln.data(), hw[L].qkv.data(), T, QKV_N, C, qc.data());
            std::vector<int8_t> q8(T * QKV_N);
            for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < QKV_N; ++c)
                q8[t * QKV_N + c] =
                    requant_plain_elem(qc[t * QKV_N + c], hc[L].qkv_bias[c], hc[L].qkv_M[c], kQkvS);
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
                                         kFidRecipNorm, kScoreM, kScoreS, &hc[L].ctx_M[h * HD],
                                         kCtxS, ch.data());
                for (uint32_t t = 0; t < T; ++t) for (uint32_t d = 0; d < HD; ++d)
                    gctx[t * C + h * HD + d] = ch[t * HD + d];
            }
            std::vector<int32_t> pc(T * C);
            matmul_i32(gctx.data(), hw[L].proj.data(), T, C, C, pc.data());
            std::vector<int8_t> ao(T * C);
            for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < C; ++c)
                ao[t * C + c] =
                    requant_plain_elem(pc[t * C + c], hc[L].proj_bias[c], hc[L].proj_M[c], kProjS);
            std::vector<int16_t> r1(T * C);
            for (uint32_t i = 0; i < T * C; ++i)
                r1[i] = resid_add16_elem(gr[i], ao[i], kResid1H, kResid1A, kResid1S);
            std::vector<int8_t> pln2(T * C);
            for (uint32_t t = 0; t < T; ++t)
                ln_row(&r1[t * C], hc[L].ln2_mln, hc[L].ln2_bq, kLnS, &pln2[t * C]);
            std::vector<int32_t> f1(T * FF);
            matmul_i32(pln2.data(), hw[L].fc1.data(), T, FF, C, f1.data());
            std::vector<int8_t> glv(T * FF);
            for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < FF; ++c)
                glv[t * FF + c] = requant_gelu_elem(f1[t * FF + c], hc[L].fc1_bias[c],
                                                    hc[L].fc1_M[c], kFc1S, hc[L].gelu_M[c],
                                                    kGeluS, sfu, kFidGelu);
            std::vector<int32_t> f2(T * C);
            matmul_i32(glv.data(), hw[L].fc2.data(), T, C, FF, f2.data());
            std::vector<int8_t> mo(T * C);
            for (uint32_t t = 0; t < T; ++t) for (uint32_t c = 0; c < C; ++c)
                mo[t * C + c] =
                    requant_plain_elem(f2[t * C + c], hc[L].fc2_bias[c], hc[L].fc2_M[c], kFc2S);
            for (uint32_t i = 0; i < T * C; ++i)
                gr[i] = resid_add16_elem(r1[i], mo[i], kResid2H, kResid2A, kResid2S);
        }
        std::vector<int8_t> glnf(T * C);
        for (uint32_t t = 0; t < T; ++t)
            ln_row(&gr[t * C], lnf_mln_h, lnf_bq_h, kLnS, &glnf[t * C]);
        std::vector<int32_t> gl_pf(T * VOCAB);
        matmul_i32(glnf.data(), lm_host.data(), T, VOCAB, C, gl_pf.data());
        {
            const int32_t* r = &gl_pf[(T - 1u) * VOCAB];
            tr.logits.emplace_back(r, r + VOCAB);
            int32_t best = INT32_MIN; uint32_t bid = 0;
            for (uint32_t v = 0; v < VOCAB; ++v) if (r[v] > best) { best = r[v]; bid = v; }
            tr.ids.push_back(bid);
        }
        // decode steps: single-row block over the KV mirror
        std::vector<int16_t> rrow(C);
        for (uint32_t k = 1; k <= steps; ++k) {
            const uint32_t fed = tr.ids[k - 1u];
            const uint32_t pos = T + k - 1u, t_cur = T + k;
            for (uint32_t c = 0; c < C; ++c)
                rrow[c] = resid_add16_elem(static_cast<int16_t>(wte_host[fed * C + c]),
                                           wpe_host[pos * C + c], kEmbM1, kEmbM2, kEmbS);
            for (uint32_t L = 0; L < NL; ++L) {
                std::vector<int8_t> pln(C);
                ln_row(rrow.data(), hc[L].ln1_mln, hc[L].ln1_bq, kLnS, pln.data());
                std::vector<int32_t> qc(QKV_N);
                matmul_i32(pln.data(), hw[L].qkv.data(), 1, QKV_N, C, qc.data());
                std::vector<int8_t> qrow(QKV_N);
                for (uint32_t c = 0; c < QKV_N; ++c)
                    qrow[c] = requant_plain_elem(qc[c], hc[L].qkv_bias[c], hc[L].qkv_M[c], kQkvS);
                for (uint32_t h = 0; h < NHEAD; ++h) for (uint32_t d = 0; d < HD; ++d) {
                    Kmir[L][(h * T_MAX + pos) * HD + d] = qrow[1u * C + h * HD + d];
                    Vmir[L][(h * T_MAX + pos) * HD + d] = qrow[2u * C + h * HD + d];
                }
                std::vector<int8_t> ctxrow(C);
                for (uint32_t h = 0; h < NHEAD; ++h) {
                    attention_decode_row_reference(&qrow[h * HD], &Kmir[L][h * T_MAX * HD],
                                                   &Vmir[L][h * T_MAX * HD], t_cur, HD, sfu,
                                                   kFidExp2Neg, kFidRecipNorm, kScoreM, kScoreS,
                                                   &hc[L].ctx_M[h * HD], kCtxS, &ctxrow[h * HD]);
                }
                std::vector<int32_t> pc(C);
                matmul_i32(ctxrow.data(), hw[L].proj.data(), 1, C, C, pc.data());
                std::vector<int8_t> ao(C);
                for (uint32_t c = 0; c < C; ++c)
                    ao[c] = requant_plain_elem(pc[c], hc[L].proj_bias[c], hc[L].proj_M[c], kProjS);
                std::vector<int16_t> r1(C);
                for (uint32_t c = 0; c < C; ++c)
                    r1[c] = resid_add16_elem(rrow[c], ao[c], kResid1H, kResid1A, kResid1S);
                std::vector<int8_t> pln2(C);
                ln_row(r1.data(), hc[L].ln2_mln, hc[L].ln2_bq, kLnS, pln2.data());
                std::vector<int32_t> f1(FF);
                matmul_i32(pln2.data(), hw[L].fc1.data(), 1, FF, C, f1.data());
                std::vector<int8_t> glv(FF);
                for (uint32_t c = 0; c < FF; ++c)
                    glv[c] = requant_gelu_elem(f1[c], hc[L].fc1_bias[c], hc[L].fc1_M[c], kFc1S,
                                               hc[L].gelu_M[c], kGeluS, sfu, kFidGelu);
                std::vector<int32_t> f2(C);
                matmul_i32(glv.data(), hw[L].fc2.data(), 1, C, FF, f2.data());
                std::vector<int8_t> mo(C);
                for (uint32_t c = 0; c < C; ++c)
                    mo[c] = requant_plain_elem(f2[c], hc[L].fc2_bias[c], hc[L].fc2_M[c], kFc2S);
                for (uint32_t c = 0; c < C; ++c)
                    rrow[c] = resid_add16_elem(r1[c], mo[c], kResid2H, kResid2A, kResid2S);
            }
            std::vector<int8_t> lnfrow(C);
            ln_row(rrow.data(), lnf_mln_h, lnf_bq_h, kLnS, lnfrow.data());
            std::vector<int32_t> logit(VOCAB);
            matmul_i32(lnfrow.data(), lm_host.data(), 1, VOCAB, C, logit.data());
            int32_t best = INT32_MIN; uint32_t bid = 0;
            for (uint32_t v = 0; v < VOCAB; ++v) if (logit[v] > best) { best = logit[v]; bid = v; }
            tr.logits.push_back(logit);
            tr.ids.push_back(bid);
        }
        return tr;
    };

    std::vector<StreamTrace> golden(B);
    for (uint32_t s = 0; s < B; ++s) golden[s] = golden_trace(prompts[s]);

    // ======================= DEVICE =======================
    std::vector<LayerRT> layers(NL);
    for (uint32_t L = 0; L < NL; ++L) {
        layers[L] = LayerRT{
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
    }
    const BlockDims dims{C, QKV_N, FF, T, NHEAD, HD};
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
                const int8_t w = wte_host[prompt[t] * C + c];
                mem.write16(emb_wte + (t * C + c) * 2u,
                            static_cast<uint16_t>(static_cast<int16_t>(w)));
                mem.write8(emb_wpe + t * C + c, static_cast<uint8_t>(wpe_host[t * C + c]));
            }
        if (!do_launch(model, config, RESID_ADD16_SYNTH_ELF,
                       {emb_wte, emb_wpe, resid_cur, static_cast<uint32_t>(kEmbM1),
                        static_cast<uint32_t>(kEmbM2), kEmbS},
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
                  {resid_cur, lnf, lnf_mln, lnf_bq, kLnS, kEps}, opt.max_cycles, Cls::LN, prefill,
                  "ln_f");
        if (g_failed) return false;
        do_launch(model, config, mm.shared, {lnf, lmWt, lmC, T, VOCAB, C}, opt.max_cycles,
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

    // --- decode setup: pad rows B..63 of the A-staging buffers ---
    zero_rows(mem, post_ln, C, B);
    zero_rows(mem, ctx, C, B);
    zero_rows(mem, gelu, FF, B);
    zero_rows(mem, lnf, C, B);

    const DecodeModel M{
        0u, wteBase, wpeBase, kEmbM1, kEmbM2, kEmbS,
        lmWt, lnf_mln, lnf_bq, kLnS, kEps,
        C, QKV_N, FF, VOCAB, VOCAB, NHEAD, HD, T_MAX, kv_base,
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
            std::vector<uint64_t> solo_cycles;
            if (!run_steps(model, config, opt, Ms, layers, db, be_solo, T, {sn.first_token}, steps,
                           solo, solo_cycles, solo_total)) {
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
    // that keeps the looped arm alive as an oracle after the batched arm becomes
    // the default (plan Phase 2: "outputs must be bit-exact by construction"). ---
    uint32_t arm_diff = 0;
    Agg arm_total;
    {
        BatchElfs be_alt = be;
        be_alt.batched_attn = !be.use_batched_attn();
        for (uint32_t s = 0; s < B; ++s) {
            kv_restore(mem, gpt2_kv_stream_base(kv_base, s, NL, NHEAD, HD, T_MAX),
                       snaps[snap_of[s]].kv);
        }
        std::vector<StreamTrace> alt;
        std::vector<uint64_t> alt_cycles;
        if (!run_steps(model, config, opt, M, layers, db, be_alt, T, fed0, steps, alt, alt_cycles,
                       arm_total)) {
            std::cerr << "synth: cross-arm re-run failed\n";
            return kExitIncomplete;
        }
        for (uint32_t s = 0; s < B; ++s) arm_diff += trace_diff_steps(traces[s], alt[s]);
    }

    // ---- report ----
    const bool ok = (g_id_fail == 0) && (g_logit_fail == 0) && (pad_nonzero == 0) &&
                    (solo_diff == 0) && (solo_control == 0) && (arm_diff == 0);
    if (!bo.json) {
        std::cout << "gpt2_decode_batch (C kernel_cc, synthetic-small: " << NL
                  << " layers, d_model=" << C << ", " << NHEAD << " heads, d_ff=" << FF
                  << ", vocab=" << VOCAB << ", T=" << T << ", batch=" << B << ", steps=" << steps
                  << ")\n";
        std::cout << "  resident warps: " << opt.num_warps << "  backend: " << opt.memory_backend
                  << "  attention arm: " << (be.use_batched_attn() ? "batched" : "looped") << "\n";
        std::cout << "  prefills: " << real_prefills << " genuine, " << replicated
                  << " replicated (distinct prompts per stream)\n";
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
        std::cout << "  GATE arm A/B: " << (be.use_batched_attn() ? "batched" : "looped")
                  << " vs " << (be.use_batched_attn() ? "looped" : "batched") << " attention, "
                  << arm_diff << " differing (stream, step) pairs; other-arm step cycles "
                  << arm_total.cycles << " vs " << step_total.cycles << "\n";
        print_perf("synth", B, steps, prefill.cycles, step_total, step_cycles);
        std::cout << "  solo cross-check cycles (" << B << " x " << steps
                  << " batch-1 steps): " << solo_total.cycles << "\n";
    }
    if (!ok) {
        if (bo.json) print_json("synth", B, steps, prefill.cycles, step_total, false);
        std::cerr << "gpt2_decode_batch synth: MISMATCH (golden id " << g_id_fail << " / logits "
                  << g_logit_fail << ", solo " << solo_diff << ", pad " << pad_nonzero
                  << ", control " << solo_control << ", arm " << arm_diff << ")\n";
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
