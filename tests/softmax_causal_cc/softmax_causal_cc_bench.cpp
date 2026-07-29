// ============================================================================
// softmax_causal_cc_bench.cpp — benchmark + verification harness for the C
// (kernel_cc) `softmax_causal` kernel: the in-kernel CAUSAL softmax epilog for
// GPT-2 attention (Phase 2b of project-plans/precious-tumbling-melody.md).
//
// Consumes an int32 [T][T] score matrix and emits, per row i, max-scaled int8 P
// (masked entries 0) plus an int32 row denominator. Bit-identical to the
// softmax steps of tools/gpt2_model.py `_attention_fixed` (masked / rowmax /
// delta / u / e / p_q / den).
//
// SYNTHETIC-ONLY by design. There is NO P/den golden in the Phase-0 artifact
// set: attention P is an internal, un-checkpointed intermediate, so real
// end-to-end validation of this epilog arrives in Phase 2c (the attention
// kernel that consumes P·V + RECIP_NORM), cross-checked against the numpy
// fixed-point model there. Here the host computes the bit-exact golden in C++
// mirroring the kernel math EXACTLY — including sfu_evaluate() on the loaded SFU
// image for EXP2NEG (the same fid-1 table the simulator runs) — over adversarial
// score-row families the Phase-0 accuracy study worries about (attention-sink,
// flat, full-range, short-prefix, railed). The plan's "replay captures/gpt2.npz"
// wording is satisfied by these synthetic equivalents (noted as a deviation);
// output P and den are verified element-exact (strict, no tolerance).
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/sfu_eval.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include "../common/launch_sequencer.h"
#include "softmax_causal_params.h"

#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef SOFTMAX_CAUSAL_KERNEL_ELF
#define SOFTMAX_CAUSAL_KERNEL_ELF "softmax_causal_cc_kernel.elf"
#endif
#ifndef SFU_IMAGE_PATH
#define SFU_IMAGE_PATH "sfu_bringup_image.bin"
#endif

using namespace gpu_sim;

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitIncomplete = 2;
constexpr int kExitPanic = 3;
constexpr int kExitMismatch = 4;

constexpr uint32_t kT = SC_T_DEFAULT;   // 64 (T is a runtime kernel arg)
constexpr uint8_t kFidExp2Neg = static_cast<uint8_t>(SC_SFU_FID_EXP2NEG);  // 1

// Score requant (M, s). s = 11 (mirrors the softmax_row REQUANT_SH scale) and
// M = 4096 give u ~= 2*delta: a score-delta of ~1024 units maps to ~one octave
// (u=2048 = 2^-1), so the "flat" family lands mid-window while the sink/railed
// families rail the u16 clip. These are synthetic stand-ins for the real
// per-head score.M/score.s (make_ms of s_q*s_k/sqrt(hd)*log2e*2^11); the exact
// values are immaterial to the self-golden validation.
constexpr int32_t kScoreM = 4096;
constexpr uint32_t kScoreS = 11;

// Synthetic memory map (default 64 MB config; well clear of the kernel's
// .data/stacks which the linker pins to [0x03F00000, 0x04000000)).
constexpr uint32_t kScoresBase = 0x00100000u;   // int32 [64][64] = 16 KB
constexpr uint32_t kPBase = 0x00200000u;        // int8  [64][64] = 4 KB
constexpr uint32_t kDenBase = 0x00210000u;      // int32 [64]     = 256 B

// --- shared integer primitives (bit-identical to softmax_causal_kernel.c) ----

int32_t sra_round32(int32_t v, uint32_t k) {
    return (v + static_cast<int32_t>(1u << (k - 1u))) >> k;
}
int32_t sra_round64(int64_t v, uint32_t k) {
    return static_cast<int32_t>((v + (static_cast<int64_t>(1) << (k - 1u))) >> k);
}

struct Options {
    uint32_t num_warps = MAX_WARPS;
    uint32_t memory_latency = SimConfig{}.external_memory_latency_cycles;
    uint64_t max_cycles = 5000000;
    bool json_output = false;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
    std::string trace_file_path;
};

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [--num-warps=<1-" << MAX_WARPS << ">] [--memory-latency=<cycles>]\n"
              << "         [--max-cycles=<N>] [--json] [--memory-backend=<fixed|dramsim3>]\n"
              << "         [--dramsim3-config-path=<file.ini>] [--trace-file=<file>]\n";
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
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (options.num_warps == 0 || options.num_warps > MAX_WARPS) {
        throw std::invalid_argument("num-warps must be in [1, " + std::to_string(MAX_WARPS) + "]");
    }
    return options;
}

// --- deterministic synthetic score-row families -----------------------------

uint32_t mix(uint32_t h) {
    h ^= h >> 15;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

enum class Family { Sink, Flat, RandomFull, Prefix, Railed };

const char* family_name(Family f) {
    switch (f) {
        case Family::Sink: return "attention-sink";
        case Family::Flat: return "flat";
        case Family::RandomFull: return "random-full-range";
        case Family::Prefix: return "short-prefix";
        case Family::Railed: return "railed";
    }
    return "?";
}

// Build a full [T][T] int32 score matrix for a family (deterministic seed).
void gen_scores(Family f, std::vector<int32_t>& scores) {
    scores.assign(kT * kT, 0);
    for (uint32_t i = 0; i < kT; ++i) {
        for (uint32_t j = 0; j < kT; ++j) {
            const uint32_t h = mix(i * 2654435761u + j * 2246822519u + 0x9E3779B9u);
            int32_t v = 0;
            switch (f) {
                case Family::Sink: {
                    // One hugely dominant column (col 0, always causal-valid);
                    // everything else small noise -> delta rails the u16 clip.
                    v = (j == 0u) ? 100000 : (static_cast<int32_t>(h % 129u) - 64);
                    break;
                }
                case Family::Flat: {
                    // Near-equal scores: deltas in [0, ~2048] -> mid-octave sums.
                    v = 5000 + (static_cast<int32_t>(h % 2049u) - 1024);
                    break;
                }
                case Family::RandomFull: {
                    // Full-range int32: delta subtraction wraps int32 (kernel and
                    // golden wrap identically via u32 arithmetic).
                    v = static_cast<int32_t>(h);
                    break;
                }
                case Family::Prefix: {
                    // Monotone-in-j: rowmax sits on the diagonal (j==i). Row 0 ->
                    // single valid element (p=127, den=127); row 63 -> full row.
                    v = static_cast<int32_t>(j) * 500 + (static_cast<int32_t>(h % 65u) - 32);
                    break;
                }
                case Family::Railed: {
                    // +-(1<<29): |delta| <= 2^30 (fits int32, no wrap) but
                    // delta*M ~ 2^42 needs the 64-bit MUL/MULH product.
                    v = (h & 1u) ? (1 << 29) : -(1 << 29);
                    v += static_cast<int32_t>(h % 257u) - 128;
                    break;
                }
            }
            scores[i * kT + j] = v;
        }
    }
}

// Bit-exact host golden — mirrors softmax_causal_kernel.c exactly.
void softmax_causal_reference(const int32_t* scores, const LookupTable& sfu_table,
                              int32_t score_m, uint32_t shift_s,
                              int8_t* p_out, int32_t* den_out) {
    for (uint32_t i = 0; i < kT; ++i) {
        // rowmax over VALID columns (j <= i); invalid seeded INT32_MIN.
        int32_t rowmax = INT32_MIN;
        for (uint32_t j = 0; j <= i; ++j) {
            if (scores[i * kT + j] > rowmax) {
                rowmax = scores[i * kT + j];
            }
        }
        int32_t den = 0;
        for (uint32_t j = 0; j < kT; ++j) {
            const int32_t score = scores[i * kT + j];
            const int32_t delta = static_cast<int32_t>(
                static_cast<uint32_t>(rowmax) - static_cast<uint32_t>(score));
            const int64_t prod = static_cast<int64_t>(delta) * static_cast<int64_t>(score_m);
            int32_t u = sra_round64(prod, shift_s);
            if (u < 0) {
                u = 0;
            } else if (u > SC_U16_MAX) {
                u = SC_U16_MAX;
            }
            const uint32_t e = sfu_evaluate(sfu_table, kFidExp2Neg, static_cast<uint32_t>(u));
            int32_t p = sra_round32(static_cast<int32_t>(e), SC_P_RSHIFT);
            if (p > SC_P_MAX) {
                p = SC_P_MAX;
            }
            if (j > i) {
                p = 0;   // causal mask
            }
            p_out[i * kT + j] = static_cast<int8_t>(p);
            den += p;
        }
        if (den < 1) {
            den = 1;
        }
        den_out[i] = den;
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

// Per-family run outcome (verification + perf).
struct FamilyResult {
    Family family;
    uint64_t cycles = 0;
    uint64_t issued = 0;
    uint64_t divergent_branches = 0;   // runtime lane-splitting branches (want 0)
    uint32_t mismatches = 0;
    // Health of the (bit-exact) golden, for the log.
    uint32_t p_rail = 0;   // stored p == 127 (valid entries)
    int32_t den_min = 0;
    int32_t den_max = 0;
};

int run(const Options& options) {
    const LookupTable sfu_table = load_lookup_table_image(SFU_IMAGE_PATH);

    SimConfig config;
    config.num_warps = options.num_warps;
    config.external_memory_latency_cycles = options.memory_latency;
    config.memory_backend = options.memory_backend;
    config.dramsim3_config_path = options.dramsim3_config_path;
    config.validate();

    FunctionalModel model(config);
    // The SFU table (fid-1 EXP2NEG) survives init_kernel, so one load up front
    // covers every family launch.
    load_lookup_table(model, SFU_IMAGE_PATH);

    const Family families[] = {Family::Sink, Family::Flat, Family::RandomFull,
                               Family::Prefix, Family::Railed};

    std::vector<int32_t> scores;
    std::vector<int8_t> ref_p(kT * kT);
    std::vector<int32_t> ref_den(kT);
    std::vector<FamilyResult> results;
    uint64_t total_cycles = 0;
    uint64_t total_issued = 0;
    uint64_t total_divergent = 0;

    TimingTraceOptions trace_options{options.trace_file_path};

    for (Family f : families) {
        gen_scores(f, scores);
        softmax_causal_reference(scores.data(), sfu_table, kScoreM, kScoreS,
                                 ref_p.data(), ref_den.data());

        // Stage scores; clear output regions (persist across launches).
        for (uint32_t idx = 0; idx < kT * kT; ++idx) {
            model.memory().write32(kScoresBase + idx * 4u, static_cast<uint32_t>(scores[idx]));
            model.memory().write8(kPBase + idx, 0);
        }
        for (uint32_t i = 0; i < kT; ++i) {
            model.memory().write32(kDenBase + i * 4u, 0);
        }

        LaunchStep step{SOFTMAX_CAUSAL_KERNEL_ELF,
                        {kScoresBase, kPBase, kDenBase,
                         static_cast<uint32_t>(kScoreM), SC_ARG4(kScoreS, kT), kT},
                        options.max_cycles};
        const LaunchResult lr = run_launch(model, config, step, trace_options);

        if (!lr.completed || !all_warps_inactive(model, config.num_warps)) {
            std::cerr << "softmax_causal[" << family_name(f) << "]: kernel did not complete within "
                      << options.max_cycles << " cycles\n";
            return kExitIncomplete;
        }
        if (lr.panicked) {
            std::cerr << "softmax_causal[" << family_name(f) << "]: kernel panicked at pc=0x"
                      << std::hex << model.panic_pc() << " cause=" << std::dec
                      << model.panic_cause() << "\n";
            return kExitPanic;
        }

        FamilyResult fr;
        fr.family = f;
        fr.cycles = lr.cycles;
        fr.issued = lr.stats.total_instructions_issued;
        fr.divergent_branches = lr.stats.divergent_branches;
        fr.den_min = INT32_MAX;
        fr.den_max = 0;

        for (uint32_t i = 0; i < kT; ++i) {
            for (uint32_t j = 0; j < kT; ++j) {
                const int8_t got = static_cast<int8_t>(model.memory().read8(kPBase + i * kT + j));
                const int8_t exp = ref_p[i * kT + j];
                if (got != exp) {
                    if (fr.mismatches < 8) {
                        std::cerr << "softmax_causal[" << family_name(f) << "]: P mismatch at ("
                                  << i << "," << j << "): expected " << static_cast<int32_t>(exp)
                                  << " got " << static_cast<int32_t>(got) << "\n";
                    }
                    ++fr.mismatches;
                }
                if (j <= i && exp == SC_P_MAX) {
                    ++fr.p_rail;
                }
            }
            const int32_t got_den = static_cast<int32_t>(model.memory().read32(kDenBase + i * 4u));
            const int32_t exp_den = ref_den[i];
            if (got_den != exp_den) {
                if (fr.mismatches < 8) {
                    std::cerr << "softmax_causal[" << family_name(f) << "]: den mismatch at row "
                              << i << ": expected " << exp_den << " got " << got_den << "\n";
                }
                ++fr.mismatches;
            }
            if (exp_den < fr.den_min) {
                fr.den_min = exp_den;
            }
            if (exp_den > fr.den_max) {
                fr.den_max = exp_den;
            }
        }
        if (fr.mismatches != 0) {
            std::cerr << "softmax_causal[" << family_name(f) << "]: " << fr.mismatches
                      << " mismatch(es)\n";
            return kExitMismatch;
        }

        // Adversarial spot-check on the short-prefix family: row 0 must be a
        // single valid element (p=127, den=127); row 63 spans the full width.
        if (f == Family::Prefix) {
            if (ref_p[0] != SC_P_MAX || ref_den[0] != SC_P_MAX) {
                std::cerr << "softmax_causal[short-prefix]: row 0 expected p=127/den=127, got p="
                          << static_cast<int32_t>(ref_p[0]) << " den=" << ref_den[0] << "\n";
                return kExitMismatch;
            }
        }

        total_cycles += fr.cycles;
        total_issued += fr.issued;
        total_divergent += fr.divergent_branches;
        results.push_back(fr);
    }

    if (options.json_output) {
        std::ostringstream ss;
        ss << std::setprecision(6);
        ss << "{\n  \"benchmark\": \"softmax_causal_cc\"";
        ss << ",\n  \"num_warps\": " << options.num_warps;
        ss << ",\n  \"T\": " << kT;
        ss << ",\n  \"cycles\": " << total_cycles;
        ss << ",\n  \"issued_instructions\": " << total_issued;
        ss << ",\n  \"divergent_branches\": " << total_divergent;
        ss << ",\n  \"families\": [";
        for (size_t k = 0; k < results.size(); ++k) {
            ss << (k ? ",\n" : "\n") << "    {\"name\": \"" << family_name(results[k].family)
               << "\", \"cycles\": " << results[k].cycles
               << ", \"issued\": " << results[k].issued
               << ", \"den_min\": " << results[k].den_min
               << ", \"den_max\": " << results[k].den_max
               << ", \"p_rail\": " << results[k].p_rail << "}";
        }
        ss << "\n  ]\n}\n";
        std::cout << ss.str();
    } else {
        const double elements = static_cast<double>(kT) * static_cast<double>(kT) *
                                static_cast<double>(results.size());
        std::cout << "softmax-causal (C kernel_cc, synthetic) verified\n";
        std::cout << "  T x T (causal): " << kT << " x " << kT << "\n";
        std::cout << "  families: " << results.size()
                  << " (attention-sink, flat, random-full-range, short-prefix, railed)\n";
        std::cout << "  resident warps: " << options.num_warps << "\n";
        std::cout << "  memory backend: " << options.memory_backend << "\n";
        std::cout << "  external memory latency: " << options.memory_latency << " cycles\n";
        std::cout << "  cycles: " << total_cycles << "\n";
        std::cout << "  issued instructions: " << total_issued << "\n";
        std::cout << "  elements/cycle: " << elements / static_cast<double>(total_cycles) << "\n";
        std::cout << "  divergent branches (runtime lane splits): " << total_divergent
                  << (total_divergent == 0 ? " (control stayed warp-uniform)\n" : "\n");
        std::cout << "  per-family (cycles / issued / den[min,max] / p@127):\n";
        for (const FamilyResult& fr : results) {
            std::cout << "    " << std::left << std::setw(18) << family_name(fr.family)
                      << std::right << " " << std::setw(8) << fr.cycles << " / "
                      << std::setw(8) << fr.issued << " / [" << fr.den_min << ", " << fr.den_max
                      << "] / " << fr.p_rail << "\n";
        }
        std::cout << "  P and den verified element-exact vs the in-C++ golden "
                     "(EXP2NEG via sfu_evaluate)\n";
    }
    return kExitOk;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);
        return run(options);
    } catch (const std::exception& e) {
        std::cerr << "softmax_causal_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
