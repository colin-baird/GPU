// ============================================================================
// gpt2_phase1_smoke.cpp — Phase-1 host bench for the GPT-2 prefill plan
// (project-plans/precious-tumbling-melody.md § Phase 1). NO new simulator
// behavior: this exercises the plumbing later phases build on — a 512 MiB
// external-memory map, host-driven sequential kernel launches over one
// persistent FunctionalModel/FlatMemory (tests/common/launch_sequencer.h), and
// artifact-blob loading via load_data().
//
// Two modes, each a CTest entry:
//   --mode=launch    (always runs, no weights) producer->consumer two-ELF
//                    sequence + big-memory canaries.
//   --mode=artifact  (runs only when models/gpt2/artifacts/ is present; exits
//                    with the SKIP code otherwise) load the full 164 MB
//                    gpt2_artifacts.bin at GPT2_ARTIFACT_BASE, verify it against
//                    the file + manifest, then re-run the smoke sequence to
//                    prove a resident weight blob doesn't perturb launches.
//
// Exit codes: 0 ok, 1 error, 2 launch didn't complete, 3 panic, 4 verify
// mismatch, 77 skip (artifact mode with no artifacts).
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"

#include "../common/launch_sequencer.h"
#include "gpt2_layout.h"

#include <array>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// The generated GPT-2 manifest is present iff CMake found it at configure time
// (models/gpt2/artifacts/gpt2_manifest.h). Guarded so the bench compiles in a
// checkout with no weights; the artifact-load test SKIPs at runtime there.
#if defined(GPT2_HAVE_MANIFEST)
#include "gpt2_manifest.h"
#endif

using namespace gpu_sim;

#ifndef SMOKE_PRODUCER_ELF
#define SMOKE_PRODUCER_ELF ""
#endif
#ifndef SMOKE_CONSUMER_ELF
#define SMOKE_CONSUMER_ELF ""
#endif
#ifndef SMOKE_PANIC_ELF
#define SMOKE_PANIC_ELF ""
#endif
#ifndef GPT2_ARTIFACTS_DIR
#define GPT2_ARTIFACTS_DIR ""
#endif

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitIncomplete = 2;
constexpr int kExitPanic = 3;
constexpr int kExitMismatch = 4;
constexpr int kExitSkip = 77;  // CTest SKIP_RETURN_CODE

constexpr uint32_t kCanaryLow = 0xCA11AB1Eu;   // written at GPT2_ARTIFACT_BASE
constexpr uint32_t kCanaryHigh = 0xDEADBEEFu;  // written near the top of 512 MiB

// Returns file size, or 0 if the file is absent/unopenable (artifact-present
// gate; defined below).
uint64_t file_size_or_absent(const std::string& path);

struct Options {
    std::string mode = "launch";
    uint32_t num_warps = 8;
    std::string artifacts_dir = GPT2_ARTIFACTS_DIR;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
};

uint32_t parse_u32(const std::string& value, const std::string& name) {
    try {
        return static_cast<uint32_t>(std::stoul(value, nullptr, 0));
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid value for " + name + ": " + value);
    }
}

Options parse_options(int argc, char* argv[]) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--mode=", 0) == 0) {
            options.mode = arg.substr(7);
        } else if (arg.rfind("--num-warps=", 0) == 0) {
            options.num_warps = parse_u32(arg.substr(12), "num-warps");
        } else if (arg.rfind("--artifacts-dir=", 0) == 0) {
            options.artifacts_dir = arg.substr(16);
        } else if (arg.rfind("--memory-backend=", 0) == 0) {
            options.memory_backend = arg.substr(17);
        } else if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            options.dramsim3_config_path = arg.substr(23);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (options.num_warps == 0 || options.num_warps > MAX_WARPS) {
        throw std::invalid_argument("num-warps must be in [1, " + std::to_string(MAX_WARPS) + "]");
    }
    if (options.mode != "launch" && options.mode != "artifact") {
        throw std::invalid_argument("mode must be one of {launch, artifact}");
    }
    return options;
}

SimConfig make_config(const Options& options) {
    SimConfig config;
    config.num_warps = options.num_warps;
    config.external_memory_size_bytes = GPT2_MEM_BYTES;
    config.memory_backend = options.memory_backend;
    config.dramsim3_config_path = options.dramsim3_config_path;
    return config;
}

// Runs the producer->consumer sequence against a persistent model and verifies
// the consumer's transformed output + per-warp completion flags host-side.
// Returns 0 on success or one of the kExit* codes on failure.
int run_and_verify_smoke(FunctionalModel& model, SimConfig& config) {
    const uint32_t num_warps = config.num_warps;
    const uint32_t total = num_warps * 32u;

    std::vector<LaunchStep> steps = {
        LaunchStep{SMOKE_PRODUCER_ELF,
                   {GPT2_SMOKE_PRODUCER_BASE, GPT2_SMOKE_SEED, 0, 0, 0, 0},
                   5'000'000},
        LaunchStep{SMOKE_CONSUMER_ELF,
                   {GPT2_SMOKE_PRODUCER_BASE, GPT2_SMOKE_SEED, GPT2_SMOKE_CONSUMER_BASE, 0, 0, 0},
                   5'000'000},
    };

    const std::vector<LaunchResult> results = run_sequence(model, config, steps);
    const char* names[] = {"producer", "consumer"};
    for (size_t i = 0; i < results.size(); ++i) {
        const LaunchResult& r = results[i];
        std::cout << "  launch[" << i << "] " << names[i]
                  << ": completed=" << r.completed
                  << " panicked=" << r.panicked
                  << " cycles=" << r.cycles << "\n";
        if (r.panicked) {
            std::cerr << "smoke: " << names[i] << " panicked at pc=0x" << std::hex
                      << model.panic_pc() << " cause=" << std::dec << model.panic_cause()
                      << "\n";
            return kExitPanic;
        }
        if (!r.completed) {
            std::cerr << "smoke: " << names[i] << " did not complete\n";
            return kExitIncomplete;
        }
    }
    if (results.size() != steps.size()) {
        std::cerr << "smoke: sequence stopped early after " << results.size()
                  << " launch(es)\n";
        return kExitIncomplete;
    }

    // Host verification of the consumer's outputs: transformed pattern, the
    // consumer's own per-lane verification status (0 == it saw the producer's
    // data intact), and the per-warp completion flags.
    uint32_t mismatches = 0;
    for (uint32_t warp = 0; warp < num_warps; ++warp) {
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            const uint32_t gid = warp * 32u + lane;
            const uint32_t pattern = gpt2_smoke_pattern(GPT2_SMOKE_SEED, warp, lane);
            const uint32_t expect = gpt2_smoke_transform(pattern, GPT2_SMOKE_SEED);
            const uint32_t got = model.memory().read32(GPT2_SMOKE_CONSUMER_BASE + gid * 4u);
            if (got != expect && mismatches < 8) {
                std::cerr << "smoke: transformed word gid=" << gid << " expected 0x"
                          << std::hex << expect << " got 0x" << got << std::dec << "\n";
            }
            mismatches += (got != expect);

            const uint32_t status = model.memory().read32(GPT2_SMOKE_STATUS_BASE + gid * 4u);
            if (status != 0u) {
                if (mismatches < 8) {
                    std::cerr << "smoke: in-kernel verify FAILED at gid=" << gid
                              << " (status=0x" << std::hex << status << std::dec << ")\n";
                }
                ++mismatches;
            }
        }
        const uint32_t flag =
            model.memory().read32(GPT2_SMOKE_CONSUMER_BASE + (total + warp) * 4u);
        const uint32_t expect_flag = GPT2_SMOKE_FLAG_MAGIC | warp;
        if (flag != expect_flag) {
            std::cerr << "smoke: completion flag warp=" << warp << " expected 0x" << std::hex
                      << expect_flag << " got 0x" << flag << std::dec << "\n";
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        std::cerr << "smoke: " << mismatches << " host-verification mismatch(es)\n";
        return kExitMismatch;
    }
    std::cout << "  host verification OK (" << total << " transformed words + "
              << total << " status words + " << num_warps << " completion flags)\n";
    return kExitOk;
}

// Negative check: run the dedicated always-panic fixture and confirm the
// sequencer reports panicked=true (and thus stops). Exercises gpu_panic() and
// the sequencer's panic handling end-to-end. Returns 0 iff a panic was
// correctly detected.
int run_and_verify_panic(FunctionalModel& model, SimConfig& config) {
    const std::vector<LaunchStep> steps = {
        LaunchStep{SMOKE_PANIC_ELF, {0, 0, 0, 0, 0, 0}, 5'000'000},
    };
    const std::vector<LaunchResult> results = run_sequence(model, config, steps);
    if (results.size() != 1 || !results.front().panicked) {
        std::cerr << "smoke: expected the panic fixture to panic, but it did not"
                  << " (results=" << results.size()
                  << " panicked=" << (results.empty() ? -1 : int(results.front().panicked))
                  << ")\n";
        return kExitMismatch;
    }
    std::cout << "  panic fixture panicked as expected (pc=0x" << std::hex
              << model.panic_pc() << " cause=" << std::dec << model.panic_cause() << ")\n";
    return kExitOk;
}

int do_launch_smoke(const Options& options) {
    SimConfig config = make_config(options);
    config.validate();
    FunctionalModel model(config);

    // Big-memory canaries: writing near the top of 512 MiB only succeeds if
    // FlatMemory really is that large (write32 bounds-checks and would throw
    // otherwise). Placed well clear of the scratch smoke regions.
    model.memory().write32(GPT2_ARTIFACT_BASE, kCanaryLow);
    model.memory().write32(GPT2_MEM_BYTES - 4u, kCanaryHigh);
    std::cout << "launch smoke: 512 MiB memory, num_warps=" << options.num_warps
              << ", backend=" << options.memory_backend << "\n";

    const int rc = run_and_verify_smoke(model, config);
    if (rc != kExitOk) {
        return rc;
    }

    // Canaries must survive both launches untouched.
    const uint32_t low = model.memory().read32(GPT2_ARTIFACT_BASE);
    const uint32_t high = model.memory().read32(GPT2_MEM_BYTES - 4u);
    if (low != kCanaryLow || high != kCanaryHigh) {
        std::cerr << "launch smoke: canary corrupted (low=0x" << std::hex << low
                  << " high=0x" << high << std::dec << ")\n";
        return kExitMismatch;
    }
    std::cout << "  canaries intact at 0x04000000 and top-of-512MiB\n";

    // Negative sub-test: exercise gpu_panic() + the sequencer's panic handling.
    const int prc = run_and_verify_panic(model, config);
    if (prc != kExitOk) {
        return prc;
    }

    std::cout << "launch smoke PASSED\n";
    return kExitOk;
}

// Reads `count` bytes at `offset` from a file; throws on short read.
std::vector<uint8_t> read_file_bytes(const std::string& path, uint64_t offset, size_t count) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("cannot open " + path);
    }
    file.seekg(static_cast<std::streamoff>(offset));
    std::vector<uint8_t> buf(count);
    file.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count));
    if (static_cast<size_t>(file.gcount()) != count) {
        throw std::runtime_error("short read from " + path);
    }
    return buf;
}

uint64_t file_size(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("cannot open " + path);
    }
    return static_cast<uint64_t>(file.tellg());
}

// Spot-check: the bytes FlatMemory holds at GPT2_ARTIFACT_BASE+offset match the
// file at that offset, for `len` bytes.
bool spot_check(FunctionalModel& model, const std::string& bin_path,
                const char* label, uint64_t offset, size_t len) {
    const std::vector<uint8_t> file_bytes = read_file_bytes(bin_path, offset, len);
    for (size_t i = 0; i < len; ++i) {
        const uint8_t mem = model.memory().read8(static_cast<uint32_t>(GPT2_ARTIFACT_BASE + offset + i));
        if (mem != file_bytes[i]) {
            std::cerr << "artifact: mismatch at " << label << " offset " << (offset + i)
                      << ": file=" << static_cast<int>(file_bytes[i])
                      << " mem=" << static_cast<int>(mem) << "\n";
            return false;
        }
    }
    std::cout << "  spot-check " << label << " @off " << offset << " (" << len
              << " B) matches\n";
    return true;
}

int do_artifact_load(const Options& options) {
    const std::string bin_path = options.artifacts_dir + "/gpt2_artifacts.bin";
    if (options.artifacts_dir.empty() || file_size_or_absent(bin_path) == 0) {
        std::cout << "SKIP: gpt2_artifacts.bin not found (looked in \""
                  << options.artifacts_dir << "\"); artifact-load test skipped\n";
        return kExitSkip;
    }

    SimConfig config = make_config(options);
    config.validate();
    FunctionalModel model(config);

    const uint64_t bytes = file_size(bin_path);
    std::cout << "artifact load: " << bin_path << " (" << bytes << " bytes)\n";
    if (bytes != GPT2_ARTIFACT_BYTES) {
        std::cerr << "artifact: size " << bytes << " != expected " << GPT2_ARTIFACT_BYTES << "\n";
        return kExitMismatch;
    }

    load_data(model, bin_path, GPT2_ARTIFACT_BASE);

    // Total-byte + manifest-offset spot checks. Offsets come from the generated
    // manifest when present; otherwise a coarse pair (start / last byte).
#if defined(GPT2_HAVE_MANIFEST)
    if (GPT2_BIN_BYTES != GPT2_ARTIFACT_BYTES) {
        std::cerr << "artifact: manifest GPT2_BIN_BYTES " << GPT2_BIN_BYTES
                  << " != layout GPT2_ARTIFACT_BYTES " << GPT2_ARTIFACT_BYTES << "\n";
        return kExitMismatch;
    }
    const bool ok =
        spot_check(model, bin_path, "h0_fc1_Wq", GPT2_h0_fc1_Wq_OFF, 64) &&
        spot_check(model, bin_path, "wte_q", GPT2_wte_q_OFF, 64) &&
        spot_check(model, bin_path, "lm_Wq", GPT2_lm_Wq_OFF, 64) &&
        spot_check(model, bin_path, "last-byte", GPT2_BIN_BYTES - 4, 4);
#else
    std::cout << "  (no manifest; coarse start/end spot-check only)\n";
    const bool ok =
        spot_check(model, bin_path, "start", 0, 64) &&
        spot_check(model, bin_path, "last-byte", GPT2_ARTIFACT_BYTES - 4, 4);
#endif
    if (!ok) {
        return kExitMismatch;
    }

    // Prove a 164 MB-resident weight blob doesn't perturb the launch machinery.
    std::cout << "artifact load: re-running smoke sequence over resident weights\n";
    const int rc = run_and_verify_smoke(model, config);
    if (rc != kExitOk) {
        return rc;
    }

    // Confirm the artifact blob is still byte-intact after the launches ran.
#if defined(GPT2_HAVE_MANIFEST)
    if (!spot_check(model, bin_path, "wte_q(post-launch)", GPT2_wte_q_OFF, 64)) {
        return kExitMismatch;
    }
#endif
    std::cout << "artifact load PASSED\n";
    return kExitOk;
}

// Returns file size, or 0 if the file is absent/unopenable (used only for the
// artifact-present gate, so 0 == "skip").
uint64_t file_size_or_absent(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        return 0;
    }
    return static_cast<uint64_t>(file.tellg());
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.mode == "launch") {
            return do_launch_smoke(options);
        }
        return do_artifact_load(options);
    } catch (const std::exception& e) {
        std::cerr << "gpt2_phase1_smoke error: " << e.what() << "\n";
        return kExitError;
    }
}
