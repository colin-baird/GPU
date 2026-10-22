// ============================================================================
// layernorm_full_cc_bench.cpp — benchmark + verification harness for the C
// (kernel_cc) `layernorm_full` kernel: mean-subtracted LayerNorm with
// per-channel gamma/beta fold, int16 in / int8 out. The first kernel to
// compute real GPT-2 math on the simulator.
//
// Two modes:
//
//   Synthetic (default, CI): deterministic pseudorandom int16 x[64][768]
//     (full range including railed +-32767 values and a sink-token-like
//     outlier row) + random-but-valid per-channel Mln/bq, shared shift s, and
//     eps_ssq. The host computes the bit-exact golden in C++ mirroring the
//     kernel math EXACTLY, using sfu_evaluate() on the loaded SFU image for
//     RSQRT (the same fid-3 table the simulator runs). Output is verified
//     element-exact (strict, no tolerance). Cycles / issued-instructions
//     summary + --json, mirroring rmsnorm_cc_bench so run_workload_benchmarks.sh
//     can consume it.
//
//   Real (--real): loads the 164 MB gpt2_artifacts.bin at GPT2_ARTIFACT_BASE,
//     stages goldens/h0_resid.bin (int16 [64,768], the layer-0 LN input) into
//     scratch, points the kernel at the blob's layer-0 ln1 constants
//     (GPT2_h0_ln1_Mln/bq/s/eps_ssq from the generated manifest), runs one
//     launch through tests/common/launch_sequencer.h, and compares the output
//     BIT-EXACT against goldens/blk0_post_ln1.bin (int8 [64,768]). Passing =
//     the simulator computing real GPT-2 layer-0 LayerNorm bit-identically to
//     the fixed-point reference model (tools/gpt2_model.py). SKIPs (exit 77)
//     when models/gpt2/artifacts/ is absent.
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch,
// 77 skip (real mode without artifacts).
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/sfu_eval.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include "../common/gpt2_stage_goldens.h"
#include "../common/launch_sequencer.h"
#include "layernorm_full_params.h"

#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// The GPT-2 memory map + generated manifest are needed only for --real. Both
// are optional at compile time so a weights-free checkout still builds the
// synthetic bench; --real SKIPs at runtime there.
#if defined(GPT2_HAVE_MANIFEST)
#include "gpt2_layout.h"
#include "gpt2_manifest.h"
// Cross-check the offline-derived p/Q against the params header at COMPILE time
// (the headline invariant: the kernel's fixed-point layout is the manifest's).
static_assert(GPT2_h0_ln1_p == LN_P, "manifest ln1 p disagrees with LN_P");
static_assert(GPT2_h0_ln1_Q == LN_Q, "manifest ln1 Q disagrees with LN_Q");
#endif

#ifndef LAYERNORM_FULL_KERNEL_ELF
#define LAYERNORM_FULL_KERNEL_ELF "layernorm_full_cc_kernel.elf"
#endif
#ifndef SFU_IMAGE_PATH
#define SFU_IMAGE_PATH "sfu_bringup_image.bin"
#endif
#ifndef GPT2_ARTIFACTS_DIR
#define GPT2_ARTIFACTS_DIR ""
#endif

using namespace gpu_sim;

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitIncomplete = 2;
constexpr int kExitPanic = 3;
constexpr int kExitMismatch = 4;
constexpr int kExitSkip = 77;

constexpr uint32_t kTokens = 64u;         // default row count (GPT-2 prefill T)
constexpr uint32_t kDModel = LN_DMODEL;   // 768
constexpr uint8_t kFidRsqrt = LN_SFU_FID_RSQRT;  // 3

// Synthetic-mode memory map (default 64 MB config; well clear of the kernel's
// .data/stacks, which the linker script pins to [GPU_KERNEL_RUNTIME_BASE,
// GPU_STACK_TOP) per kernel_cc/runtime/gpu_memory_map.h).
constexpr uint32_t kSynXBase = 0x00100000u;   // int16 [64][768] = 96 KB
constexpr uint32_t kSynMlnBase = 0x00200000u; // int32 [768]
constexpr uint32_t kSynBqBase = 0x00210000u;  // int32 [768]
constexpr uint32_t kSynYBase = 0x00300000u;   // int8  [64][768] = 48 KB
constexpr uint32_t kSynShift = 30u;           // shared requant shift s
constexpr uint32_t kSynEpsSsq = 40u;          // SSQ epsilon

// Bit-exact stage-golden math (LayerNorm row incl. RSQRT via the SFU image)
// lives in the shared header tests/common/gpt2_stage_goldens.h — one copy for
// all the GPT-2 benches. This bench uses gpt2_golden::ln_reference_row.

// Row count (token count) is a RUNTIME kernel value packed into the high half of
// arg4 (layernorm_full_params.h), so ONE ELF covers every count: `--rows N`
// simply changes the packed word. --t1 is the legacy alias for `--rows 1`;
// B in {2,4,8,16} are the batched-decode stream counts. Synthetic mode
// only — real mode always runs the full 64-token layer-0 row set.
uint32_t ln_pack_arg4(uint32_t shift_s, uint32_t rows) {
    if (shift_s > LN_SHIFT_MASK || rows > LN_MAX_ROWS) {
        throw std::invalid_argument("layernorm_full: shift/rows out of packed-arg range");
    }
    return shift_s | (rows << LN_ROWS_LSB);
}

struct Options {
    bool real_mode = false;
    uint32_t rows = kTokens;
    uint32_t num_warps = MAX_WARPS;
    uint32_t memory_latency = SimConfig{}.external_memory_latency_cycles;
    uint64_t max_cycles = 5000000;
    bool json_output = false;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
    std::string trace_file_path;
    std::string artifacts_dir = GPT2_ARTIFACTS_DIR;
    // --kernel-elf selects another build of the same source (the LN_SPLIT
    // split-row build); --num-sms runs it on the lockstep multi-SM machine.
    std::string kernel_elf = LAYERNORM_FULL_KERNEL_ELF;
    uint32_t num_sms = 1;
};

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [--real] [--rows <N>] [--t1] [--num-warps=<1-" << MAX_WARPS
              << ">] [--memory-latency=<cycles>]\n"
              << "         [--max-cycles=<N>] [--json] [--memory-backend=<fixed|dramsim3>]\n"
              << "         [--dramsim3-config-path=<file.ini>] [--artifacts-dir=<dir>]\n"
              << "         [--kernel-elf=<elf>] [--num-sms=<N>]\n";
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
        } else if (arg == "--real") {
            options.real_mode = true;
        } else if (arg == "--t1") {
            options.rows = 1u;   /* legacy alias for --rows 1 */
        } else if (arg == "--rows") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("--rows requires a value");
            }
            options.rows = parse_u32(argv[++i], "rows");
        } else if (arg.rfind("--rows=", 0) == 0) {
            options.rows = parse_u32(arg.substr(7), "rows");
        } else if (arg == "--json") {
            options.json_output = true;
        } else if (arg.rfind("--num-warps=", 0) == 0) {
            options.num_warps = parse_u32(arg.substr(12), "num-warps");
        } else if (arg.rfind("--memory-latency=", 0) == 0) {
            options.memory_latency = parse_u32(arg.substr(17), "memory-latency");
        } else if (arg.rfind("--max-cycles=", 0) == 0) {
            options.max_cycles = parse_u64(arg.substr(13), "max-cycles");
        } else if (arg.rfind("--memory-backend=", 0) == 0) {
            options.memory_backend = arg.substr(17);
        } else if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            options.dramsim3_config_path = arg.substr(23);
        } else if (arg.rfind("--trace-file=", 0) == 0) {
            options.trace_file_path = arg.substr(13);
        } else if (arg.rfind("--artifacts-dir=", 0) == 0) {
            options.artifacts_dir = arg.substr(16);
        } else if (arg.rfind("--kernel-elf=", 0) == 0) {
            options.kernel_elf = arg.substr(13);
        } else if (arg.rfind("--num-sms=", 0) == 0) {
            options.num_sms = parse_u32(arg.substr(10), "num-sms");
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (options.num_warps == 0 || options.num_warps > MAX_WARPS) {
        throw std::invalid_argument("num-warps must be in [1, " + std::to_string(MAX_WARPS) + "]");
    }
    if (options.rows == 0u) {
        throw std::invalid_argument("--rows must be >= 1");
    }
    if (options.num_sms == 0u) {
        throw std::invalid_argument("--num-sms must be >= 1");
    }
    return options;
}

// --- deterministic synthetic inputs -----------------------------------------

int16_t gen_x(uint32_t row, uint32_t col) {
    uint32_t h = row * 2654435761u + col * 2246822519u + 0x9E3779B9u;
    h ^= h >> 15;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    int32_t v = static_cast<int32_t>(h % 65535u) - 32767;   // [-32767, 32767]
    const uint32_t sel = h & 63u;
    if (sel == 0u) {
        v = 32767;          // exact positive rail
    } else if (sel == 1u) {
        v = -32767;         // exact negative rail
    }
    if (row == 0u) {
        // Sink-token-like outlier row: large-magnitude, sign-alternating —
        // mirrors tools/gpt2_model.py's position-0 attention-sink channel
        // blow-up.
        const int32_t big = 20000 + static_cast<int32_t>(h % 12768u);  // [20000, 32767]
        v = (col & 1u) ? big : -big;
    }
    return static_cast<int16_t>(v);
}

int32_t gen_mln(uint32_t ch) {
    // Per-channel real multiplier ~ [0.0010, 0.0030] (gamma/s_out grade),
    // folded to the shared shift s=kSynShift; M stays < 2^30 (fits int32).
    uint32_t h = ch * 2654435761u + 0x01234567u;
    h ^= h >> 13;
    const double mult = 0.0010 + 0.0020 * (static_cast<double>(h % 1000u) / 1000.0);
    return static_cast<int32_t>(std::llround(mult * static_cast<double>(1u << kSynShift)));
}

int32_t gen_bq(uint32_t ch) {
    uint32_t h = ch * 40503u + 7u;
    h ^= h >> 11;
    return static_cast<int32_t>(h % 61u) - 30;   // [-30, 30]
}

// --- file helpers (real mode) -----------------------------------------------

uint64_t file_size_or_absent(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        return 0;
    }
    return static_cast<uint64_t>(file.tellg());
}

std::vector<uint8_t> read_file(const std::string& path, size_t expect_bytes) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("cannot open " + path);
    }
    const size_t bytes = static_cast<size_t>(file.tellg());
    if (bytes != expect_bytes) {
        throw std::runtime_error("size mismatch on " + path + ": got " +
                                 std::to_string(bytes) + " expected " +
                                 std::to_string(expect_bytes));
    }
    file.seekg(0);
    std::vector<uint8_t> buf(bytes);
    file.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
    return buf;
}

// --- reporting --------------------------------------------------------------

void print_summary(const std::string& label, const Options& options, uint64_t cycles,
                   const Stats& stats, uint32_t tokens) {
    const double elements = static_cast<double>(tokens) * static_cast<double>(kDModel);
    std::cout << label << " verified\n";
    std::cout << "  tokens x d_model: " << tokens << " x " << kDModel << "\n";
    std::cout << "  resident warps: " << options.num_warps << "\n";
    std::cout << "  memory backend: " << options.memory_backend << "\n";
    std::cout << "  external memory latency: " << options.memory_latency << " cycles\n";
    std::cout << "  cycles: " << cycles << "\n";
    std::cout << "  issued instructions: " << stats.total_instructions_issued << "\n";
    std::cout << "  scheduler idle: " << stats.scheduler_idle_cycles
              << " (frontend=" << stats.scheduler_frontend_stall_cycles
              << " backend=" << stats.scheduler_stall_backend_cycles << ")\n";
    std::cout << "  elements/cycle: " << elements / static_cast<double>(cycles) << "\n";
    std::cout << "  MUL instructions: " << stats.mul_stats.instructions << "\n";
    std::cout << "  SFU instructions: " << stats.sfu_stats.instructions << "\n";
    std::cout << "  barrier arrivals/releases: " << stats.barrier_arrivals
              << "/" << stats.barrier_releases << "\n";
    std::cout << "  divergent branches: " << stats.divergent_branches
              << (stats.divergent_branches == 0 ? " (uniform)\n" : "\n");
    std::cout << "  cache hits/misses: " << stats.cache_hits << "/" << stats.cache_misses << "\n";
}

void print_json(uint64_t cycles, const Stats& stats, uint32_t num_warps, uint32_t tokens) {
    std::ostringstream ss;
    stats.report_json(ss, num_warps);
    std::string json = ss.str();
    const double cyclesd = static_cast<double>(cycles);
    const double elements = static_cast<double>(tokens) * static_cast<double>(kDModel);
    auto pos = json.rfind('}');
    std::ostringstream derived;
    derived << std::setprecision(6)
            << ",\n  \"benchmark\": \"layernorm_full_cc\""
            << ",\n  \"elements_per_cycle\": " << elements / cyclesd;
    json.insert(pos, derived.str());
    std::cout << json;
}

// ============================================================================
// Synthetic mode
// ============================================================================

int run_synthetic(const Options& options) {
    const LookupTable sfu_table = load_lookup_table_image(SFU_IMAGE_PATH);

    // --rows N (and its --t1 alias) sets the RUNTIME token count passed in the
    // high half of arg4; the golden below is generated for the same count.
    const uint32_t tokens = options.rows;
    const std::string& elf = options.kernel_elf;

    // Build inputs + bit-exact golden.
    std::vector<int16_t> x(tokens * kDModel);
    std::vector<int32_t> mln(kDModel);
    std::vector<int32_t> bq(kDModel);
    std::vector<int8_t> reference(tokens * kDModel);

    for (uint32_t ch = 0; ch < kDModel; ++ch) {
        mln[ch] = gen_mln(ch);
        bq[ch] = gen_bq(ch);
    }
    for (uint32_t row = 0; row < tokens; ++row) {
        for (uint32_t col = 0; col < kDModel; ++col) {
            x[row * kDModel + col] = gen_x(row, col);
        }
        gpt2_golden::ln_reference_row(&x[row * kDModel], kDModel, LN_P, LN_Q,
                                      mln.data(), bq.data(), kSynShift, kSynEpsSsq,
                                      sfu_table, kFidRsqrt, &reference[row * kDModel]);
    }

    SimConfig config;
    config.num_warps = options.num_warps;
    config.external_memory_latency_cycles = options.memory_latency;
    config.memory_backend = options.memory_backend;
    config.dramsim3_config_path = options.dramsim3_config_path;
    config.kernel_args[0] = kSynXBase;
    config.kernel_args[1] = kSynYBase;
    config.kernel_args[2] = kSynMlnBase;
    config.kernel_args[3] = kSynBqBase;
    config.kernel_args[4] = ln_pack_arg4(kSynShift, tokens);
    config.kernel_args[5] = kSynEpsSsq;
    config.num_sms = options.num_sms;
    config.validate();

    FunctionalModel model(config);

    // Stage inputs (int16 x, int32 Mln/bq) into external memory.
    for (uint32_t i = 0; i < tokens * kDModel; ++i) {
        model.memory().write16(kSynXBase + i * 2u, static_cast<uint16_t>(x[i]));
    }
    for (uint32_t ch = 0; ch < kDModel; ++ch) {
        model.memory().write32(kSynMlnBase + ch * 4u, static_cast<uint32_t>(mln[ch]));
        model.memory().write32(kSynBqBase + ch * 4u, static_cast<uint32_t>(bq[ch]));
    }
    for (uint32_t i = 0; i < tokens * kDModel; ++i) {
        model.memory().write8(kSynYBase + i, 0);
    }

    load_lookup_table(model, SFU_IMAGE_PATH);

    // run_launch runs one SM directly and several on the lockstep multi-SM
    // machine; the check below covers the bytes every SM wrote.
    TimingTraceOptions trace_options{options.trace_file_path};
    const LaunchStep step{elf, config.kernel_args, options.max_cycles};
    const LaunchResult result = run_launch(model, config, step, trace_options);
    const Stats& stats = result.stats;
    const uint64_t cycles = result.cycles;
    const bool completed = result.completed;
    const bool panicked = result.panicked;

    if (!completed) {
        std::cerr << "layernorm_full: kernel did not complete within "
                  << options.max_cycles << " cycles\n";
        return kExitIncomplete;
    }
    if (panicked) {
        std::cerr << "layernorm_full: kernel panicked (SM 0 pc=0x" << std::hex
                  << model.panic_pc() << " cause=" << std::dec << model.panic_cause() << ")\n";
        return kExitPanic;
    }

    // Element-exact verification + output health stats.
    uint32_t mismatches = 0;
    uint32_t railed = 0;
    uint32_t zeros = 0;
    for (uint32_t i = 0; i < tokens * kDModel; ++i) {
        const int8_t got = static_cast<int8_t>(model.memory().read8(kSynYBase + i));
        const int8_t exp = reference[i];
        if (got != exp) {
            if (mismatches < 8) {
                std::cerr << "layernorm_full: mismatch at token " << (i / kDModel)
                          << " ch " << (i % kDModel) << ": expected "
                          << static_cast<int32_t>(exp) << " got "
                          << static_cast<int32_t>(got) << "\n";
            }
            ++mismatches;
        }
        if (exp == 127 || exp == -127) {
            ++railed;
        }
        if (exp == 0) {
            ++zeros;
        }
    }
    if (mismatches != 0) {
        std::cerr << "layernorm_full: " << mismatches << " mismatch(es)\n";
        return kExitMismatch;
    }

    if (options.json_output) {
        print_json(cycles, stats, config.num_warps, tokens);
    } else {
        std::string label = "LayerNorm-full (C kernel_cc, synthetic)";
        if (tokens != kTokens) {
            label += " [rows=" + std::to_string(tokens) + "]";
        }
        if (options.num_sms > 1u) {
            label += " [sms=" + std::to_string(options.num_sms) + "]";
        }
        print_summary(label, options, cycles, stats, tokens);
        const double total = static_cast<double>(tokens * kDModel);
        std::cout << "  output health: railed " << railed << " ("
                  << (100.0 * railed / total) << "%), zeros " << zeros << " ("
                  << (100.0 * zeros / total) << "%)\n";
    }
    return kExitOk;
}

// ============================================================================
// Real mode — layer-0 ln1 on real GPT-2 weights, bit-exact vs the
// reference-model golden.
// ============================================================================

int run_real(const Options& options) {
#if !defined(GPT2_HAVE_MANIFEST)
    (void)options;
    std::cout << "SKIP: built without gpt2_manifest.h; --real requires "
                 "models/gpt2/artifacts/\n";
    return kExitSkip;
#else
    const std::string dir = options.artifacts_dir;
    const std::string bin_path = dir + "/gpt2_artifacts.bin";
    const std::string x_path = dir + "/goldens/h0_resid.bin";
    const std::string y_path = dir + "/goldens/blk0_post_ln1.bin";
    if (dir.empty() || file_size_or_absent(bin_path) == 0 ||
        file_size_or_absent(x_path) == 0 || file_size_or_absent(y_path) == 0) {
        std::cout << "SKIP: gpt2 artifacts not found (looked in \"" << dir
                  << "\"); real-mode LayerNorm test skipped\n";
        return kExitSkip;
    }

    // Runtime cross-check of the manifest fixed-point layout against the params
    // header (the compile-time static_asserts already pin p/Q; this echoes them).
    if (GPT2_h0_ln1_p != LN_P || GPT2_h0_ln1_Q != LN_Q) {
        std::cerr << "real: manifest p/Q (" << GPT2_h0_ln1_p << "/" << GPT2_h0_ln1_Q
                  << ") disagree with params header (" << LN_P << "/" << LN_Q << ")\n";
        return kExitMismatch;
    }

    const std::vector<uint8_t> x_bytes = read_file(x_path, kTokens * kDModel * 2u);
    const std::vector<uint8_t> golden = read_file(y_path, kTokens * kDModel);

    SimConfig config;
    config.num_warps = options.num_warps;
    config.external_memory_size_bytes = GPT2_MEM_BYTES;
    config.external_memory_latency_cycles = options.memory_latency;
    config.memory_backend = options.memory_backend;
    config.dramsim3_config_path = options.dramsim3_config_path;
    config.num_sms = options.num_sms;
    config.validate();

    const uint32_t x_base = GPT2_SCRATCH_BASE;
    const uint32_t y_base = GPT2_SCRATCH_BASE + 0x00020000u;   // 128 KB above x
    const uint32_t mln_base = GPT2_ARTIFACT_BASE + GPT2_h0_ln1_Mln_OFF;
    const uint32_t bq_base = GPT2_ARTIFACT_BASE + GPT2_h0_ln1_bq_OFF;
    const uint32_t shift_s = GPT2_h0_ln1_s;
    const uint32_t eps_ssq = GPT2_h0_ln1_eps_ssq;

    FunctionalModel model(config);

    // Resident weight/constant blob + the layer-0 LN input, then the SFU table
    // (fid-3 RSQRT is preset-independent, so sfu_bringup_image.bin's table is
    // bit-identical to the _RSQRT the golden was generated with). The table
    // survives init_kernel, so loading it once before run_launch suffices.
    load_data(model, bin_path, GPT2_ARTIFACT_BASE);
    for (uint32_t i = 0; i < kTokens * kDModel; ++i) {
        const uint16_t v = static_cast<uint16_t>(x_bytes[i * 2u]) |
                           (static_cast<uint16_t>(x_bytes[i * 2u + 1u]) << 8);
        model.memory().write16(x_base + i * 2u, v);
    }
    for (uint32_t i = 0; i < kTokens * kDModel; ++i) {
        model.memory().write8(y_base + i, 0);
    }
    load_lookup_table(model, SFU_IMAGE_PATH);

    LaunchStep step{options.kernel_elf,
                    {x_base, y_base, mln_base, bq_base,
                     ln_pack_arg4(shift_s, kTokens), eps_ssq},
                    options.max_cycles};
    TimingTraceOptions trace_options{options.trace_file_path};
    const LaunchResult result = run_launch(model, config, step, trace_options);

    std::cout << "real LayerNorm (layer-0 ln1): num_warps=" << options.num_warps
              << " shift_s=" << shift_s << " eps_ssq=" << eps_ssq
              << " (Mln@0x" << std::hex << mln_base << " bq@0x" << bq_base << std::dec << ")\n";
    if (!result.completed) {
        std::cerr << "real: kernel did not complete within " << options.max_cycles << " cycles\n";
        return kExitIncomplete;
    }
    if (result.panicked) {
        std::cerr << "real: kernel panicked at pc=0x" << std::hex << model.panic_pc()
                  << " cause=" << std::dec << model.panic_cause() << "\n";
        return kExitPanic;
    }

    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < kTokens * kDModel; ++i) {
        const int8_t got = static_cast<int8_t>(model.memory().read8(y_base + i));
        const int8_t exp = static_cast<int8_t>(golden[i]);
        if (got != exp) {
            if (mismatches < 8) {
                std::cerr << "real: mismatch at token " << (i / kDModel) << " ch "
                          << (i % kDModel) << ": golden " << static_cast<int32_t>(exp)
                          << " got " << static_cast<int32_t>(got) << "\n";
            }
            ++mismatches;
        }
    }
    std::cout << "  cycles: " << result.cycles << "\n";
    std::cout << "  issued instructions: " << result.stats.total_instructions_issued << "\n";
    if (mismatches != 0) {
        std::cerr << "real: " << mismatches << " mismatch(es) vs blk0_post_ln1 golden\n";
        return kExitMismatch;
    }

    // A few verified sample values, so the log shows real GPT-2 numbers.
    std::cout << "  BIT-EXACT vs goldens/blk0_post_ln1.bin (" << (kTokens * kDModel)
              << " int8 values)\n";
    std::cout << "  samples (token,ch -> y):";
    const uint32_t sample_idx[] = {0, kDModel + 5, 10 * kDModel + 100, 63 * kDModel + 767};
    for (uint32_t s : sample_idx) {
        std::cout << " (" << (s / kDModel) << "," << (s % kDModel) << " -> "
                  << static_cast<int32_t>(static_cast<int8_t>(model.memory().read8(y_base + s)))
                  << ")";
    }
    std::cout << "\n";
    return kExitOk;
#endif
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);
        return options.real_mode ? run_real(options) : run_synthetic(options);
    } catch (const std::exception& e) {
        std::cerr << "layernorm_full_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
