// Benchmark harness for the mlp_forward_cc kernel: the project's first
// end-to-end quantized-LLM inference chain (embedding gather -> linear+SiLU
// -> linear -> RMSNorm -> logits) in one kernel launch, per
// project-plans/calmly-chaining-crane.md. Builds a bit-exact host reference
// for the full chain and verifies MLP_FORWARD_KERNEL_ELF's logits output
// against it. Modeled closely on
// tests/fused_linear_activation_cc/fused_linear_activation_cc_bench.cpp (same
// Options/arg parsing/--json/backends/timeout-snapshot/summary shape).
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/sfu_eval.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"
#include "mlp_forward_params.h"
#include "../common/weight_tile_packer.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gpu_sim;

#ifndef MLP_FORWARD_KERNEL_ELF
#define MLP_FORWARD_KERNEL_ELF ""
#endif

#ifndef SFU_IMAGE_PATH
#define SFU_IMAGE_PATH "sfu_bringup_image.bin"
#endif

namespace {

constexpr uint32_t kTokens = MLP_TOKENS;
constexpr uint32_t kDModel = MLP_D_MODEL;
constexpr uint32_t kDFF = MLP_D_FF;
constexpr uint32_t kVocab = MLP_VOCAB;

constexpr uint8_t kFidSilu = static_cast<uint8_t>(MLP_SFU_FID_SILU);
constexpr uint8_t kFidRsqrt = static_cast<uint8_t>(MLP_SFU_FID_RSQRT);

// Memory layout: four input/output regions from kInputBase upward, each
// 0x1000-aligned (embedding table, token ids, weight blob, logits output).
// kernel_args[0..3] = the four region bases (arg4/arg5 unused).
constexpr uint32_t kInputBase = 0x00002000;

struct Options {
    uint32_t num_warps = MAX_WARPS;
    uint32_t memory_latency = SimConfig{}.external_memory_latency_cycles;
    uint64_t max_cycles = 5000000;
    bool json_output = false;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path = "";
    std::string trace_file_path = "";
};

// Every intermediate of the reference chain, retained so build_case's range
// diagnostics/assertions can gate each layer's output (X/H/Y/N) as it is
// produced, ahead of the final logits comparison.
struct WorkloadCase {
    std::vector<int8_t> embedding;    // [vocab][d_model]
    std::vector<uint32_t> token_ids;  // [tokens]
    std::vector<int8_t> w1;           // [d_ff][d_model]
    std::vector<int8_t> w2;           // [d_model][d_ff]
    std::vector<int8_t> w3;           // [vocab][d_model]

    std::vector<int8_t> x;            // [tokens][d_model]   gather output
    std::vector<int8_t> h;            // [tokens][d_ff]      L1 output (post-SiLU)
    std::vector<int8_t> y;            // [tokens][d_model]   L2 output
    std::vector<int8_t> n;            // [tokens][d_model]   norm output
    std::vector<int32_t> logits;      // [tokens][vocab]     final output (no requant)
};

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [--num-warps=<1-" << MAX_WARPS << ">] [--memory-latency=<cycles>] [--max-cycles=<N>]\n"
              << "         [--memory-backend=<fixed|dramsim3>] [--dramsim3-config-path=<file.ini>]\n";
    std::cerr << "Defaults: --num-warps=" << MAX_WARPS
              << " --memory-latency=" << SimConfig{}.external_memory_latency_cycles << " --max-cycles=5000000 --memory-backend=fixed\n";
}

uint32_t parse_u32(const std::string& value, const std::string& name) {
    try {
        return static_cast<uint32_t>(std::stoul(value, nullptr, 0));
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid value for " + name + ": " + value);
    }
}

uint64_t parse_u64(const std::string& value, const std::string& name) {
    try {
        return std::stoull(value, nullptr, 0);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid value for " + name + ": " + value);
    }
}

Options parse_options(int argc, char* argv[]) {
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        }
        if (arg.rfind("--num-warps=", 0) == 0) {
            options.num_warps = parse_u32(arg.substr(12), "num-warps");
            continue;
        }
        if (arg.rfind("--memory-latency=", 0) == 0) {
            options.memory_latency = parse_u32(arg.substr(17), "memory-latency");
            continue;
        }
        if (arg.rfind("--max-cycles=", 0) == 0) {
            options.max_cycles = parse_u64(arg.substr(13), "max-cycles");
            continue;
        }
        if (arg == "--json") {
            options.json_output = true;
            continue;
        }
        if (arg.rfind("--memory-backend=", 0) == 0) {
            options.memory_backend = arg.substr(17);
            continue;
        }
        if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            options.dramsim3_config_path = arg.substr(23);
            continue;
        }
        if (arg.rfind("--trace-file=", 0) == 0) {
            options.trace_file_path = arg.substr(13);
            continue;
        }
        throw std::invalid_argument("unknown argument: " + arg);
    }

    if (options.num_warps == 0 || options.num_warps > MAX_WARPS) {
        throw std::invalid_argument("num-warps must be in [1, " + std::to_string(MAX_WARPS) + "]");
    }

    return options;
}

int32_t sat8(int32_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return v;
}

// Deterministic modular generators, values in [-4, 4] -- same style as
// fused_linear_activation_cc_bench.cpp's make_input_value/make_weight_value.
int8_t make_emb_value(uint32_t vocab_idx, uint32_t d_idx) {
    const uint32_t value = (vocab_idx * 7u + d_idx * 11u + 3u) % 9u;
    return static_cast<int8_t>(static_cast<int32_t>(value) - 4);
}

uint32_t make_token_id(uint32_t token_index) {
    return (token_index * 13u + 5u) % kVocab;
}

int8_t make_weight_value(uint32_t out_index, uint32_t in_index) {
    const uint32_t value = (out_index * 5u + in_index * 11u + 1u) % 9u;
    return static_cast<int8_t>(static_cast<int32_t>(value) - 4);
}

struct RangeStats {
    int32_t min_v = 0;
    int32_t max_v = 0;
    double pct_nonzero = 0.0;
    double pct_railed = 0.0;
};

RangeStats compute_range_stats(const std::vector<int8_t>& data) {
    RangeStats stats;
    stats.min_v = data.empty() ? 0 : data[0];
    stats.max_v = data.empty() ? 0 : data[0];
    uint32_t nonzero = 0;
    uint32_t railed = 0;

    for (int8_t v : data) {
        stats.min_v = std::min(stats.min_v, static_cast<int32_t>(v));
        stats.max_v = std::max(stats.max_v, static_cast<int32_t>(v));
        if (v != 0) {
            ++nonzero;
        }
        if (v == 127 || v == -128) {
            ++railed;
        }
    }

    const double total = static_cast<double>(data.size());
    stats.pct_nonzero = 100.0 * static_cast<double>(nonzero) / total;
    stats.pct_railed = 100.0 * static_cast<double>(railed) / total;
    return stats;
}

void print_range_diag(const char* name, const RangeStats& stats) {
    std::cerr << "  " << name << ": min=" << stats.min_v << " max=" << stats.max_v
              << " nonzero=" << std::fixed << std::setprecision(1) << stats.pct_nonzero
              << "% railed=" << stats.pct_railed << "%\n"
              << std::defaultfloat;
}

// Throws with the offending percentage in the message if the layer's INT8
// output range is unhealthy (all-zero-ish or rail-pinned) -- see
// mlp_forward_params.h's shift-derivation comment for how the locked shifts
// were chosen against this exact check.
void check_range_health(const char* name, const RangeStats& stats) {
    if (stats.pct_nonzero < 25.0) {
        throw std::runtime_error(std::string(name) + " range unhealthy: only " +
                                 std::to_string(stats.pct_nonzero) + "% nonzero (need >= 25%)");
    }
    if (stats.pct_railed > 25.0) {
        throw std::runtime_error(std::string(name) + " range unhealthy: " +
                                 std::to_string(stats.pct_railed) + "% railed at +-127 (need <= 25%)");
    }
}

// Bit-exact reference for the full chain: plain integer math plus
// sfu_evaluate on the same SFU image the simulator loads (spec sec 2.3),
// mirroring exactly what the kernel's TMMA + SFU epilogs compute. Retains
// every intermediate (WorkloadCase) so each layer's output can be range-gated
// as it is produced.
WorkloadCase build_case(const LookupTable& sfu_table) {
    WorkloadCase c;
    c.embedding.resize(kVocab * kDModel);
    c.token_ids.resize(kTokens);
    c.w1.resize(kDFF * kDModel);
    c.w2.resize(kDModel * kDFF);
    c.w3.resize(kVocab * kDModel);
    c.x.resize(kTokens * kDModel);
    c.h.resize(kTokens * kDFF);
    c.y.resize(kTokens * kDModel);
    c.n.resize(kTokens * kDModel);
    c.logits.assign(kTokens * kVocab, 0);

    for (uint32_t v = 0; v < kVocab; ++v) {
        for (uint32_t d = 0; d < kDModel; ++d) {
            c.embedding[v * kDModel + d] = make_emb_value(v, d);
        }
    }
    for (uint32_t t = 0; t < kTokens; ++t) {
        c.token_ids[t] = make_token_id(t);
    }
    for (uint32_t f = 0; f < kDFF; ++f) {
        for (uint32_t j = 0; j < kDModel; ++j) {
            c.w1[f * kDModel + j] = make_weight_value(f, j);
        }
    }
    for (uint32_t d = 0; d < kDModel; ++d) {
        for (uint32_t f = 0; f < kDFF; ++f) {
            c.w2[d * kDFF + f] = make_weight_value(d, f);
        }
    }
    for (uint32_t v = 0; v < kVocab; ++v) {
        for (uint32_t d = 0; d < kDModel; ++d) {
            c.w3[v * kDModel + d] = make_weight_value(v, d);
        }
    }

    // Gather: X[t][j] = emb[token_ids[t]][j].
    for (uint32_t t = 0; t < kTokens; ++t) {
        const uint32_t token_id = c.token_ids[t];
        for (uint32_t j = 0; j < kDModel; ++j) {
            c.x[t * kDModel + j] = c.embedding[token_id * kDModel + j];
        }
    }

    // L1: acc = X . W1^T, requant to Q4.11, SiLU via sfu_evaluate, requant to
    // int8-grade H. The Q4.11 window assertion is the SiLU-domain guard (spec
    // sec 2.3's signed Q4.11 input contract); it must hold for every element,
    // not just on average.
    for (uint32_t t = 0; t < kTokens; ++t) {
        for (uint32_t f = 0; f < kDFF; ++f) {
            int32_t acc = 0;
            for (uint32_t j = 0; j < kDModel; ++j) {
                acc += static_cast<int32_t>(c.x[t * kDModel + j]) *
                       static_cast<int32_t>(c.w1[f * kDModel + j]);
            }
            const int32_t x_q411 = acc << MLP_L1_PRE_SFU_SHIFT;
            if (x_q411 > 16383 || x_q411 < -16383) {
                throw std::runtime_error(
                    "L1 SiLU input out of Q4.11 window at token " + std::to_string(t) +
                    " feature " + std::to_string(f) + ": x_q411=" + std::to_string(x_q411) +
                    " (acc=" + std::to_string(acc) + ")");
            }
            const uint32_t silu = sfu_evaluate(sfu_table, kFidSilu, static_cast<uint32_t>(x_q411));
            c.h[t * kDFF + f] = static_cast<int8_t>(
                sat8(static_cast<int32_t>(silu) >> MLP_L1_POST_SFU_SHIFT));
        }
    }
    {
        const RangeStats stats = compute_range_stats(c.h);
        print_range_diag("H (post-L1/SiLU)", stats);
        check_range_health("H", stats);
    }

    // L2: acc = H . W2^T, requant (no activation) to int8-grade Y.
    for (uint32_t t = 0; t < kTokens; ++t) {
        for (uint32_t d = 0; d < kDModel; ++d) {
            int32_t acc = 0;
            for (uint32_t f = 0; f < kDFF; ++f) {
                acc += static_cast<int32_t>(c.h[t * kDFF + f]) *
                       static_cast<int32_t>(c.w2[d * kDFF + f]);
            }
            c.y[t * kDModel + d] = static_cast<int8_t>(sat8(acc >> MLP_L2_SHIFT));
        }
    }
    {
        const RangeStats stats = compute_range_stats(c.y);
        print_range_diag("Y (post-L2)", stats);
        check_range_health("Y", stats);
    }

    // Norm: per-token RMS-style normalize via RSQRT(sum of squares), mirroring
    // rmsnorm_kernel.c's exact integer math (32-bit wrapping multiply then
    // arithmetic shift).
    for (uint32_t t = 0; t < kTokens; ++t) {
        uint32_t ssq = 0;
        for (uint32_t d = 0; d < kDModel; ++d) {
            const int32_t yv = c.y[t * kDModel + d];
            ssq += static_cast<uint32_t>(yv * yv);
        }
        if (ssq == 0) {
            ssq = 1;
        }
        const int32_t r = static_cast<int32_t>(sfu_evaluate(sfu_table, kFidRsqrt, ssq));
        for (uint32_t d = 0; d < kDModel; ++d) {
            const int32_t yv = c.y[t * kDModel + d];
            const int32_t prod = static_cast<int32_t>(static_cast<uint32_t>(yv) * static_cast<uint32_t>(r));
            c.n[t * kDModel + d] = static_cast<int8_t>(sat8(prod >> MLP_NORM_SHIFT));
        }
    }
    {
        const RangeStats stats = compute_range_stats(c.n);
        print_range_diag("N (post-norm)", stats);
        check_range_health("N", stats);
    }

    // Logits: raw INT32, no requant (final output).
    for (uint32_t t = 0; t < kTokens; ++t) {
        for (uint32_t v = 0; v < kVocab; ++v) {
            int32_t acc = 0;
            for (uint32_t d = 0; d < kDModel; ++d) {
                acc += static_cast<int32_t>(c.n[t * kDModel + d]) *
                       static_cast<int32_t>(c.w3[v * kDModel + d]);
            }
            c.logits[t * kVocab + v] = acc;
        }
    }

    return c;
}

void load_embedding_table(const std::vector<int8_t>& embedding, uint32_t base, FlatMemory& memory) {
    const uint32_t words = (kVocab * kDModel) / 4;
    for (uint32_t chunk = 0; chunk < words; ++chunk) {
        const uint32_t idx = chunk * 4;
        memory.write32(base + chunk * sizeof(uint32_t),
                       pack_int8x4(embedding[idx + 0], embedding[idx + 1],
                                   embedding[idx + 2], embedding[idx + 3]));
    }
}

void load_token_ids(const std::vector<uint32_t>& token_ids, uint32_t base, FlatMemory& memory) {
    for (uint32_t t = 0; t < token_ids.size(); ++t) {
        memory.write32(base + t * sizeof(uint32_t), token_ids[t]);
    }
}

void clear_words(uint32_t base, uint32_t word_count, FlatMemory& memory) {
    for (uint32_t i = 0; i < word_count; ++i) {
        memory.write32(base + i * sizeof(uint32_t), 0);
    }
}

bool all_warps_inactive(const FunctionalModel& model, uint32_t num_warps) {
    for (uint32_t warp = 0; warp < num_warps; ++warp) {
        if (model.is_warp_active(warp)) {
            return false;
        }
    }
    return true;
}

void dump_timeout_snapshot(const TimingModel& timing) {
    const auto& snapshot_opt = timing.current_cycle_snapshot();
    if (!snapshot_opt.has_value()) {
        return;
    }

    const auto& snapshot = *snapshot_opt;
    std::cerr << "Last cycle snapshot at cycle " << snapshot.cycle << ":\n";
    std::cerr << "  opcoll busy=" << snapshot.opcoll_busy
              << " alu busy=" << snapshot.alu_busy
              << " mul busy=" << snapshot.mul_busy
              << " div busy=" << snapshot.div_busy
              << " sfu busy=" << snapshot.sfu_busy
              << " ldst busy=" << snapshot.ldst_busy
              << " ldst fifo=" << snapshot.ldst_fifo_depth
              << " mshrs=" << snapshot.active_mshrs
              << " write buffer=" << snapshot.write_buffer_depth << "\n";

    for (uint32_t warp = 0; warp < snapshot.num_warps; ++warp) {
        const auto& warp_state = snapshot.warps[warp];
        if (!warp_state.active) {
            continue;
        }

        std::cerr << "  warp " << warp
                  << " state=" << to_string(warp_state.state)
                  << " rest=" << to_string(warp_state.rest_reason)
                  << " pc=0x" << std::hex << warp_state.pc << std::dec
                  << " rd=x" << static_cast<int>(warp_state.dest_reg) << "\n";
    }
}

bool verify_output(const FunctionalModel& model, uint32_t output_base,
                   const std::vector<int32_t>& reference) {
    uint32_t mismatch_count = 0;

    for (uint32_t out = 0; out < reference.size(); ++out) {
        const uint32_t addr = output_base + out * sizeof(uint32_t);
        const int32_t observed = static_cast<int32_t>(model.memory().read32(addr));
        const int32_t expected = reference[out];
        if (observed == expected) {
            continue;
        }

        if (mismatch_count < 8) {
            std::cerr << "Mismatch at logit " << out
                      << ": expected " << expected
                      << ", observed " << observed << "\n";
        }
        ++mismatch_count;
    }

    if (mismatch_count == 0) {
        return true;
    }

    std::cerr << "Total mismatches: " << mismatch_count << "\n";
    return false;
}

void print_summary(const Options& options, const TimingModel& timing, const Stats& stats) {
    const double total_macs = static_cast<double>(kTokens) *
        (static_cast<double>(kDModel) * kDFF + static_cast<double>(kDFF) * kDModel +
         static_cast<double>(kDModel) * kDModel);
    const double cycles = static_cast<double>(timing.cycle_count());
    const double macs_per_cycle = total_macs / cycles;
    const double tokens_per_cycle = static_cast<double>(kTokens) / cycles;

    std::cout << "MLP forward kernel (C kernel_cc) verified\n";
    std::cout << "  tokens: " << kTokens << "\n";
    std::cout << "  d_model: " << kDModel << "  d_ff: " << kDFF << "  vocab: " << kVocab << "\n";
    std::cout << "  resident warps: " << options.num_warps << "\n";
    std::cout << "  memory backend: " << options.memory_backend << "\n";
    std::cout << "  external memory latency: " << options.memory_latency << " cycles\n";
    std::cout << "  cycles: " << timing.cycle_count() << "\n";
    std::cout << "  issued instructions: " << stats.total_instructions_issued << "\n";
    std::cout << "  fetch skips: " << stats.fetch_skip_count
              << " (backpressure=" << stats.fetch_skip_backpressure
              << " all_full=" << stats.fetch_skip_all_full << ")\n";
    std::cout << "  scheduler idle: " << stats.scheduler_idle_cycles
              << " (frontend=" << stats.scheduler_frontend_stall_cycles
              << " backend=" << stats.scheduler_stall_backend_cycles << ")\n";
    std::cout << "  MACs/cycle: " << macs_per_cycle << "\n";
    std::cout << "  tokens/cycle: " << tokens_per_cycle << "\n";
    std::cout << "  SFU instructions: " << stats.sfu_stats.instructions << "\n";
    std::cout << "  cache hits/misses: " << stats.cache_hits
              << "/" << stats.cache_misses << "\n";
    std::cout << "  total line requests: " << stats.total_line_requests << "\n";
    std::cout << "  external reads/writes: " << stats.external_memory_reads
              << "/" << stats.external_memory_writes << "\n";
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);

        // SMEM budget check (design decision 1 in the plan): the kernel's
        // fixed map (X/H/Y-N/B-staging/repack-scratch) must fit the
        // scratchpad regardless of --num-warps.
        if (MLP_SMEM_TOTAL_BYTES > SimConfig{}.shared_mem_size_words * 4u) {
            throw std::runtime_error("mlp_forward SMEM map (" +
                                     std::to_string(MLP_SMEM_TOTAL_BYTES) +
                                     " B) exceeds the shared scratchpad");
        }

        const uint32_t emb_bytes = kVocab * kDModel;
        const uint32_t emb_base = kInputBase;
        const uint32_t token_ids_base = (emb_base + emb_bytes + 0xFFFu) & ~0xFFFu;
        const uint32_t token_bytes = kTokens * sizeof(uint32_t);
        const uint32_t weights_base = (token_ids_base + token_bytes + 0xFFFu) & ~0xFFFu;
        const uint32_t weights_bytes = MLP_WEIGHTS_BYTES;
        const uint32_t logits_base = (weights_base + weights_bytes + 0xFFFu) & ~0xFFFu;

        SimConfig config;
        config.num_warps = options.num_warps;
        config.external_memory_latency_cycles = options.memory_latency;
        config.memory_backend = options.memory_backend;
        config.dramsim3_config_path = options.dramsim3_config_path;
        config.kernel_args[0] = emb_base;
        config.kernel_args[1] = token_ids_base;
        config.kernel_args[2] = weights_base;
        config.kernel_args[3] = logits_base;
        config.validate();

        FunctionalModel model(config);
        config.start_pc = load_program(model, MLP_FORWARD_KERNEL_ELF);

        const LookupTable sfu_table = load_lookup_table_image(SFU_IMAGE_PATH);
        const WorkloadCase test_case = build_case(sfu_table);

        load_embedding_table(test_case.embedding, emb_base, model.memory());
        load_token_ids(test_case.token_ids, token_ids_base, model.memory());
        pack_weight_tiles(test_case.w1, kDFF, kDModel, weights_base + MLP_W1_OFF, model.memory());
        pack_weight_tiles(test_case.w2, kDModel, kDFF, weights_base + MLP_W2_OFF, model.memory());
        pack_weight_tiles(test_case.w3, kVocab, kDModel, weights_base + MLP_W3_OFF, model.memory());
        clear_words(logits_base, kTokens * kVocab, model.memory());
        model.init_kernel(config);
        load_lookup_table(model, SFU_IMAGE_PATH);

        Stats stats;
        TimingTraceOptions trace_options{options.trace_file_path};
        TimingModel timing(config, model, stats, trace_options);
        timing.run(options.max_cycles);

        if (!all_warps_inactive(model, config.num_warps)) {
            std::cerr << "Kernel did not complete within " << options.max_cycles
                      << " cycles\n";
            dump_timeout_snapshot(timing);
            return 2;
        }

        if (model.is_panicked()) {
            std::cerr << "Kernel panicked at pc=0x" << std::hex << model.panic_pc()
                      << " cause=" << std::dec << model.panic_cause() << "\n";
            return 3;
        }

        if (!verify_output(model, logits_base, test_case.logits)) {
            return 4;
        }

        if (options.json_output) {
            std::ostringstream ss;
            stats.report_json(ss, config.num_warps);
            std::string json = ss.str();
            const double cycles = static_cast<double>(timing.cycle_count());
            const double total_macs = static_cast<double>(kTokens) *
                (static_cast<double>(kDModel) * kDFF + static_cast<double>(kDFF) * kDModel +
                 static_cast<double>(kDModel) * kDModel);
            auto pos = json.rfind('}');
            std::ostringstream derived;
            derived << std::setprecision(6)
                    << ",\n  \"benchmark\": \"mlp_forward_cc\""
                    << ",\n  \"macs_per_cycle\": " << total_macs / cycles
                    << ",\n  \"tokens_per_cycle\": " << static_cast<double>(kTokens) / cycles;
            json.insert(pos, derived.str());
            std::cout << json;
        } else {
            print_summary(options, timing, stats);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "mlp_forward_cc_bench error: " << e.what() << "\n";
        return 1;
    }
}
