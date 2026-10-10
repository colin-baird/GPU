// ============================================================================
// gemv_scalar_cc_bench.cpp — CI bench + projection-path measurement for the
// M=1 (batch-1 decode) GEMV.
//
// TWO MODES:
//
//   CI (default, always-run, weights-free): runs the scalar-path
//     `gemv_scalar` kernel at a couple of small M=1 shapes and verifies the raw
//     int32 accumulator y[1][N] = x[1][K] . W[K][N] BIT-EXACT vs a local C++
//     int32 matmul golden (written here, NOT tests/common/gpt2_stage_goldens.h).
//     Asserts runtime divergence == 0 and reports the kernel instruction count.
//
//   MEASURE (--measure): the projection-path decision data. For
//     each of decode's five projection shapes at M=1 (qkv 768x2304, proj
//     768x768, fc1 768x3072, fc2 3072x768, lm_head 768x50304) it runs BOTH
//     candidate paths at 8 warps / fixed backend and prints a cycles table:
//       (a) matmul_shared UNCHANGED with M padded to 64 (row 0 real, rows 1..63
//           garbage; only C row 0 consumed) — zero new code,
//       (c) gemv_scalar (this kernel).
//     Both paths' row-0 output is checked bit-exact vs the same M=1 golden (so
//     the measurement is on correct kernels), and gemv_scalar's IPC / exec-unit
//     / cache picture is printed so the pause-point record can say WHERE the
//     cycles go. The GEMV-utilization hardware pause point is PRE-WAIVED for v1
//     (measure and record only).
//
// Exit codes: 0 ok, 1 error, 2 incomplete, 3 panic, 4 verify mismatch.
// ============================================================================
#include "gpu_sim/config.h"
#include "../common/sim_overrides.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"

#include "../common/launch_sequencer.h"

#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifndef GEMV_SCALAR_ELF
#define GEMV_SCALAR_ELF "gemv_scalar_cc_kernel.elf"
#endif
#ifndef MATMUL_SHARED_ELF
#define MATMUL_SHARED_ELF "matmul_shared_cc_kernel.elf"
#endif

using namespace gpu_sim;

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitIncomplete = 2;
constexpr int kExitPanic = 3;
constexpr int kExitMismatch = 4;

// DRAM map (256 MiB config). Reads stay below the kernel .data/stack window
// [GPU_KERNEL_RUNTIME_BASE, GPU_STACK_TOP) (kernel_cc/runtime/gpu_memory_map.h); int32 outputs sit above it.
constexpr uint32_t kABase = 0x00100000u;   // int8 A[64][K] (row 0 == x[1][K])
constexpr uint32_t kWBase = 0x00400000u;   // int8 W[K][N]  (== matmul_shared B)
constexpr uint32_t kCBase = 0x04000000u;   // int32 C[64][N] (matmul path)
constexpr uint32_t kYBase = 0x05000000u;   // int32 y[N]     (gemv path)
constexpr uint32_t kMemBytes = 256u * 1024u * 1024u;

int8_t gen8(uint32_t s) {
    s ^= s >> 15; s *= 0x85EBCA6Bu; s ^= s >> 13; s *= 0xC2B2AE35u; s ^= s >> 16;
    return static_cast<int8_t>(static_cast<int32_t>(s % 255u) - 127);
}

// Local M=1 int32 golden: y[n] = sum_k x[k] * W[k*N + n]  (raw accumulate).
void golden_row(const std::vector<int8_t>& x, const std::vector<int8_t>& w,
                uint32_t n, uint32_t k, std::vector<int32_t>& y) {
    y.assign(n, 0);
    for (uint32_t nn = 0; nn < n; ++nn) {
        int32_t acc = 0;
        for (uint32_t kk = 0; kk < k; ++kk) {
            acc += static_cast<int32_t>(x[kk]) * static_cast<int32_t>(w[kk * n + nn]);
        }
        y[nn] = acc;
    }
}

struct Options {
    uint32_t num_warps = MAX_WARPS;
    uint64_t max_cycles = 200'000'000;
    bool measure = false;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
    // The is_sim_override_arg() set (`--hbm-*`, `--mem-*`, the clock flags),
    // replayed onto the SimConfig by apply_sim_overrides().
    std::vector<std::string> sim_overrides;
};

Options parse_options(int argc, char* argv[]) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cerr << "Usage: " << argv[0]
                      << " [--measure] [--num-warps=N] [--max-cycles=N] [--json]\n"
                      << "         [--memory-backend=<fixed|dramsim3|hbm_f2>] [--dramsim3-config-path=<file>]\n"
                      << "         [--fpga-clock-mhz=<MHz>] [--hbm-*=<v>] [--mem-*=<v>]\n"
                      << "         [--dram-clock-mhz=<MHz>] [--axi-clock-mhz=<MHz>]\n";
            std::exit(0);
        } else if (arg == "--measure") {
            o.measure = true;
        } else if (arg == "--json") {
            /* accepted + ignored */
        } else if (arg.rfind("--num-warps=", 0) == 0) {
            o.num_warps = static_cast<uint32_t>(std::stoul(arg.substr(12), nullptr, 0));
        } else if (arg.rfind("--max-cycles=", 0) == 0) {
            o.max_cycles = std::stoull(arg.substr(13), nullptr, 0);
        } else if (arg.rfind("--memory-backend=", 0) == 0) {
            o.memory_backend = arg.substr(17);
        } else if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            o.dramsim3_config_path = arg.substr(23);
        } else if (is_sim_override_arg(arg)) {
            o.sim_overrides.push_back(arg);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (o.num_warps == 0 || o.num_warps > MAX_WARPS) {
        throw std::invalid_argument("num-warps must be in [1, " + std::to_string(MAX_WARPS) + "]");
    }
    return o;
}

// Stage A[rowsA][K] and W[K][N] deterministically; return x (= A row 0) and W.
void stage_inputs(FunctionalModel& model, uint32_t rowsA, uint32_t n, uint32_t k,
                  uint32_t seed, std::vector<int8_t>& x, std::vector<int8_t>& w) {
    auto& mem = model.memory();
    x.assign(k, 0);
    w.assign(static_cast<size_t>(k) * n, 0);
    for (uint32_t r = 0; r < rowsA; ++r) {
        for (uint32_t c = 0; c < k; ++c) {
            const int8_t v = gen8(seed + r * 2654435761u + c * 2246822519u);
            mem.write8(kABase + r * k + c, static_cast<uint8_t>(v));
            if (r == 0) x[c] = v;
        }
    }
    for (uint32_t kk = 0; kk < k; ++kk) {
        for (uint32_t nn = 0; nn < n; ++nn) {
            const int8_t v = gen8(seed ^ (kk * 40503u) ^ (nn * 2654435761u));
            mem.write8(kWBase + kk * n + nn, static_cast<uint8_t>(v));
            w[kk * n + nn] = v;
        }
    }
}

// One gemv_scalar launch. Returns false on incomplete/panic. Writes cycles/stats.
bool run_gemv(FunctionalModel& model, SimConfig& config, uint32_t n, uint32_t k,
              uint64_t max_cycles, LaunchResult& lr) {
    for (uint32_t nn = 0; nn < n; ++nn) model.memory().write32(kYBase + nn * 4u, 0);
    const LaunchStep step{GEMV_SCALAR_ELF, {kABase, kWBase, kYBase, n, k, 0u}, max_cycles};
    lr = run_launch(model, config, step);
    return lr.completed && !lr.panicked;
}

// One matmul_shared launch at M=64 (row 0 real). Returns false on incomplete/panic.
bool run_matmul_m64(FunctionalModel& model, SimConfig& config, uint32_t n, uint32_t k,
                    uint64_t max_cycles, LaunchResult& lr) {
    const uint32_t M = 64u;
    for (uint32_t i = 0; i < M * n; ++i) model.memory().write32(kCBase + i * 4u, 0);
    const LaunchStep step{MATMUL_SHARED_ELF, {kABase, kWBase, kCBase, M, n, k}, max_cycles};
    lr = run_launch(model, config, step);
    return lr.completed && !lr.panicked;
}

uint32_t check_row(FunctionalModel& model, uint32_t base, const std::vector<int32_t>& golden,
                   uint32_t n, const char* tag) {
    uint32_t mism = 0;
    for (uint32_t nn = 0; nn < n; ++nn) {
        const int32_t got = static_cast<int32_t>(model.memory().read32(base + nn * 4u));
        if (got != golden[nn]) {
            if (mism < 6) {
                std::cerr << "  " << tag << " mismatch at n=" << nn << ": golden " << golden[nn]
                          << " got " << got << "\n";
            }
            ++mism;
        }
    }
    return mism;
}

SimConfig make_config(const Options& o) {
    SimConfig config;
    config.num_warps = o.num_warps;
    config.external_memory_size_bytes = kMemBytes;
    config.memory_backend = o.memory_backend;
    config.dramsim3_config_path = o.dramsim3_config_path;
    apply_sim_overrides(config, o.memory_backend, o.sim_overrides);
    config.validate();
    return config;
}

// ---- CI mode: small M=1 shapes bit-exact vs golden, divergence 0 -----------
int run_ci(const Options& o) {
    struct Shape { const char* name; uint32_t n, k; };
    const Shape shapes[] = {{"small_A", 64u, 96u}, {"small_B", 128u, 64u}};
    std::cout << "gemv_scalar (C kernel_cc) CI: M=1 raw-int32 GEMV, bit-exact vs local golden\n";
    std::cout << "  resident warps: " << o.num_warps << "\n";
    uint64_t total_div = 0;
    for (const Shape& s : shapes) {
        SimConfig config = make_config(o);
        FunctionalModel model(config);
        std::vector<int8_t> x, w;
        stage_inputs(model, 1u, s.n, s.k, 0xC0FFEEu ^ (s.n * 131u + s.k), x, w);
        std::vector<int32_t> golden;
        golden_row(x, w, s.n, s.k, golden);

        LaunchResult lr;
        if (!run_gemv(model, config, s.n, s.k, o.max_cycles, lr)) {
            std::cerr << "gemv_scalar[" << s.name << "]: kernel "
                      << (lr.panicked ? "panicked" : "did not complete") << "\n";
            return lr.panicked ? kExitPanic : kExitIncomplete;
        }
        const uint32_t mism = check_row(model, kYBase, golden, s.n, s.name);
        if (mism != 0) {
            std::cerr << "gemv_scalar[" << s.name << "]: " << mism << " mismatch(es)\n";
            return kExitMismatch;
        }
        total_div += lr.stats.divergent_branches;
        std::cout << "  " << std::left << std::setw(8) << s.name << " N=" << std::setw(4) << s.n
                  << " K=" << std::setw(4) << s.k << ": bit-exact; cycles=" << lr.cycles
                  << " issued=" << lr.stats.total_instructions_issued
                  << " divergent=" << lr.stats.divergent_branches
                  << (lr.stats.divergent_branches == 0 ? " (uniform)" : "") << "\n";
    }
    if (total_div != 0) {
        std::cerr << "gemv_scalar: NON-ZERO runtime divergence (" << total_div << ")\n";
        return kExitMismatch;
    }
    std::cout << "  RESULT gemv_scalar_cc PASS (bit-exact vs golden; divergence 0)\n";
    return kExitOk;
}

// ---- MEASURE mode: five decode shapes, both paths, cycles table ------------
int run_measure(const Options& o) {
    struct Shape { const char* name; uint32_t n, k; };
    const Shape shapes[] = {
        {"qkv",     2304u, 768u},
        {"proj",     768u, 768u},
        {"fc1",     3072u, 768u},
        {"fc2",      768u, 3072u},
        {"lm_head", 50304u, 768u},
    };

    std::cout << "gemv_scalar projection-path MEASUREMENT (M=1 decode), num_warps=" << o.num_warps
              << " backend=" << o.memory_backend << "\n";
    std::cout << "  paths: (a) matmul_shared M-padded-to-64   (c) gemv_scalar (scalar SIMT)\n\n";
    std::cout << "  shape    |     N |    K | matmul_M64 cyc | gemv_scalar cyc |  ratio(mm/gemv)\n";
    std::cout << "  ---------+-------+------+----------------+-----------------+----------------\n";

    struct Row { std::string name; uint32_t n, k; uint64_t mm, gemv; LaunchResult glr; };
    std::vector<Row> rows;

    for (const Shape& s : shapes) {
        SimConfig config = make_config(o);
        FunctionalModel model(config);
        std::vector<int8_t> x, w;
        stage_inputs(model, 64u, s.n, s.k, 0xABCDu ^ (s.n * 131u + s.k), x, w);
        std::vector<int32_t> golden;
        golden_row(x, w, s.n, s.k, golden);

        // (a) matmul_shared M=64
        LaunchResult mlr;
        if (!run_matmul_m64(model, config, s.n, s.k, o.max_cycles, mlr)) {
            std::cerr << "matmul_shared[" << s.name << "]: kernel "
                      << (mlr.panicked ? "panicked" : "did not complete") << "\n";
            return mlr.panicked ? kExitPanic : kExitIncomplete;
        }
        if (check_row(model, kCBase, golden, s.n, "matmul row0") != 0) return kExitMismatch;

        // (c) gemv_scalar
        LaunchResult glr;
        if (!run_gemv(model, config, s.n, s.k, o.max_cycles, glr)) {
            std::cerr << "gemv_scalar[" << s.name << "]: kernel "
                      << (glr.panicked ? "panicked" : "did not complete") << "\n";
            return glr.panicked ? kExitPanic : kExitIncomplete;
        }
        if (check_row(model, kYBase, golden, s.n, "gemv") != 0) return kExitMismatch;

        rows.push_back({s.name, s.n, s.k, mlr.cycles, glr.cycles, glr});
        std::cout << "  " << std::left << std::setw(8) << s.name << " | " << std::right
                  << std::setw(5) << s.n << " | " << std::setw(4) << s.k << " | "
                  << std::setw(14) << mlr.cycles << " | " << std::setw(15) << glr.cycles << " | "
                  << std::setw(14) << std::fixed << std::setprecision(3)
                  << (static_cast<double>(mlr.cycles) / static_cast<double>(glr.cycles)) << "\n";
    }

    // ---- gemv_scalar exec-unit / IPC picture (WHERE the cycles go) ----------
    std::cout << "\n  gemv_scalar exec-unit picture (per shape):\n";
    std::cout << "  shape    |    cycles |    issued |   IPC | mul_instr | mul_busy | ldst_instr"
                 " | cache hit% | idle_cyc | div\n";
    std::cout << "  ---------+-----------+-----------+-------+-----------+----------+------------"
                 "-+------------+----------+----\n";
    for (const Row& r : rows) {
        const Stats& st = r.glr.stats;
        const double ipc = r.glr.cycles ? static_cast<double>(st.total_instructions_issued) /
                                              static_cast<double>(r.glr.cycles)
                                        : 0.0;
        const uint64_t acc = st.cache_hits + st.cache_misses;
        const double hitpct = acc ? 100.0 * static_cast<double>(st.cache_hits) /
                                        static_cast<double>(acc)
                                  : 0.0;
        std::cout << "  " << std::left << std::setw(8) << r.name << " | " << std::right
                  << std::setw(9) << r.glr.cycles << " | " << std::setw(9)
                  << st.total_instructions_issued << " | " << std::setw(5) << std::fixed
                  << std::setprecision(3) << ipc << " | " << std::setw(9) << st.mul_stats.instructions
                  << " | " << std::setw(8) << st.mul_stats.busy_cycles << " | " << std::setw(10)
                  << st.ldst_stats.instructions << " | " << std::setw(10) << std::setprecision(2)
                  << hitpct << " | " << std::setw(8) << st.scheduler_idle_cycles << " | "
                  << std::setw(3) << st.divergent_branches << "\n";
    }
    std::cout << "\n  RESULT gemv_scalar_measure PASS (both paths bit-exact on all five shapes)\n";
    return kExitOk;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Options o = parse_options(argc, argv);
        return o.measure ? run_measure(o) : run_ci(o);
    } catch (const std::exception& e) {
        std::cerr << "gemv_scalar_cc_bench error: " << e.what() << "\n";
        return kExitError;
    }
}
