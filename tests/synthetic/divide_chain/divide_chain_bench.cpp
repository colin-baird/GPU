#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"
#include "divide_iterations.h"
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace gpu_sim;

namespace {

constexpr uint32_t kOutputBase = 0x00001000;

struct Options {
    uint32_t num_warps = 2;
    uint32_t iterations = 8;
    uint32_t memory_latency = SimConfig{}.external_memory_latency_cycles;
    uint64_t max_cycles = 200000;
    bool json_output = false;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path = "";
    std::string trace_file_path = "";
};

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [--num-warps=<1-" << MAX_WARPS << ">] [--iterations=<N>] [--memory-latency=<cycles>]\n"
              << "         [--max-cycles=<N>] [--memory-backend=<fixed|dramsim3>]\n"
              << "         [--dramsim3-config-path=<file.ini>] [--trace-file=<path>] [--json]\n";
}

uint32_t parse_u32(const std::string& v, const std::string& n) {
    try { return static_cast<uint32_t>(std::stoul(v, nullptr, 0)); }
    catch (const std::exception&) { throw std::invalid_argument("invalid " + n + ": " + v); }
}
uint64_t parse_u64(const std::string& v, const std::string& n) {
    try { return std::stoull(v, nullptr, 0); }
    catch (const std::exception&) { throw std::invalid_argument("invalid " + n + ": " + v); }
}

Options parse_options(int argc, char* argv[]) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help") { print_usage(argv[0]); std::exit(0); }
        if (a.rfind("--num-warps=", 0) == 0)         { opts.num_warps = parse_u32(a.substr(12), "num-warps"); continue; }
        if (a.rfind("--iterations=", 0) == 0)        { opts.iterations = parse_u32(a.substr(13), "iterations"); continue; }
        if (a.rfind("--memory-latency=", 0) == 0)    { opts.memory_latency = parse_u32(a.substr(17), "memory-latency"); continue; }
        if (a.rfind("--max-cycles=", 0) == 0)        { opts.max_cycles = parse_u64(a.substr(13), "max-cycles"); continue; }
        if (a == "--json")                            { opts.json_output = true; continue; }
        if (a.rfind("--memory-backend=", 0) == 0)    { opts.memory_backend = a.substr(17); continue; }
        if (a.rfind("--dramsim3-config-path=", 0) == 0) { opts.dramsim3_config_path = a.substr(23); continue; }
        if (a.rfind("--trace-file=", 0) == 0)        { opts.trace_file_path = a.substr(13); continue; }
        throw std::invalid_argument("unknown argument: " + a);
    }
    return opts;
}

bool all_warps_inactive(const FunctionalModel& m, uint32_t n) {
    for (uint32_t w = 0; w < n; ++w) if (m.is_warp_active(w)) return false;
    return true;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const Options opts = parse_options(argc, argv);

        SimConfig config;
        config.num_warps = opts.num_warps;
        config.external_memory_latency_cycles = opts.memory_latency;
        config.memory_backend = opts.memory_backend;
        config.dramsim3_config_path = opts.dramsim3_config_path;
        config.kernel_args[0] = opts.iterations;
        config.kernel_args[1] = kOutputBase;
        config.kernel_args[2] = 0;
        config.kernel_args[3] = 0;
        config.validate();

        FunctionalModel model(config);
        config.start_pc = load_program(model, DIVCHAIN_KERNEL_ELF);
        // Pre-zero the output region so the post-run read is unambiguous.
        for (uint32_t lane = 0; lane < 32; ++lane) {
            model.memory().write32(kOutputBase + lane * 4, 0);
        }
        model.init_kernel(config);

        Stats stats;
        TimingTraceOptions trace_options{opts.trace_file_path};
        TimingModel timing(config, model, stats, trace_options);
        timing.run(opts.max_cycles);

        if (!all_warps_inactive(model, config.num_warps)) {
            std::cerr << "Kernel did not complete within " << opts.max_cycles << " cycles\n";
            return 2;
        }
        if (model.is_panicked()) {
            std::cerr << "Kernel panicked at pc=0x" << std::hex << model.panic_pc()
                      << " cause=" << std::dec << model.panic_cause() << "\n";
            return 3;
        }

        // Verify functional div-by-zero result: every lane wrote x15 = -1.
        bool divzero_ok = true;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const int32_t v = static_cast<int32_t>(model.memory().read32(kOutputBase + lane * 4));
            if (v != -1) { divzero_ok = false; break; }
        }

        // DIV instruction count: a dependent chain across iterations + 1
        // div-by-zero per warp => num_warps × (iterations + 1).
        const uint64_t expected_div_instructions = static_cast<uint64_t>(opts.num_warps) * (opts.iterations + 1);

        // DIVIDE is variable-latency on the narrow datapath (spec §4.6): a
        // divide's busy duration is its data-dependent group-schedule count
        // K = sum over active groups of (k_g + 2), NOT a fixed worst case.
        // The divide unit serves one divide at a time, so div_stats.busy_cycles
        // over the run is the SUM of each issued divide's compute occupancy
        // (K plus the accept/face cycle).
        // Source of truth for the per-divide formula: spec §4.6 and
        // DivideUnit::compute_cycles (sim/src/timing/divide_unit.cpp),
        // replicated for the uniform-warp case in tests/synthetic/divide_iterations.h.
        //
        // We walk the dividend exactly as the kernel does: per warp, a
        // self-dependent chain x10 = x10 / 3 starting x10 = 1000000, repeated
        // `iterations` times (signed RV32M DIV, truncation toward zero; all
        // values positive here), then one DIV-by-zero (x15 = x10 / 0). All
        // lanes share these immediate-initialized operands, so the per-warp
        // busy count equals the scalar occupancy sum. The iteration count is
        // divisor-independent (leading-zero-skip over the dividend), so the
        // final DIV-by-zero costs msb(|final x10|)+1 plus the init cycle —
        // NOT a fixed 32.
        uint64_t per_warp_busy = 0;
        int64_t dividend = 1000000;  // li x10, 1000000
        const int64_t divisor = 3;   // li x11, 3
        for (uint32_t i = 0; i < opts.iterations; ++i) {
            per_warp_busy += gpu_sim_bench::divide_compute_occupancy(dividend, /*is_signed=*/true);
            dividend = dividend / divisor;  // signed truncation toward zero
        }
        // Final DIV-by-zero (x15 = x10 / 0): divisor-independent count over the
        // post-chain dividend.
        per_warp_busy += gpu_sim_bench::divide_compute_occupancy(dividend, /*is_signed=*/true);
        const uint64_t expected_div_busy = per_warp_busy * static_cast<uint64_t>(opts.num_warps);

        const bool ok_div_count = stats.div_stats.instructions == expected_div_instructions;
        const bool ok_div_busy  = stats.div_stats.busy_cycles == expected_div_busy;

        if (opts.json_output) {
            std::ostringstream ss;
            stats.report_json(ss, config.num_warps);
            std::string json = ss.str();
            const auto pos = json.rfind('}');
            std::ostringstream extra;
            extra << ",\n  \"benchmark\": \"divide_chain\""
                  << ",\n  \"iterations\": " << opts.iterations
                  << ",\n  \"expected_div_instructions\": " << expected_div_instructions
                  << ",\n  \"expected_div_busy_cycles\": " << expected_div_busy
                  << ",\n  \"match_div_count\": " << (ok_div_count ? "true" : "false")
                  << ",\n  \"match_div_busy\": " << (ok_div_busy ? "true" : "false")
                  << ",\n  \"divzero_result_ok\": " << (divzero_ok ? "true" : "false");
            json.insert(pos, extra.str());
            std::cout << json;
        } else {
            std::cout << "divide_chain completed\n";
            std::cout << "  warps: " << opts.num_warps
                      << "  iterations: " << opts.iterations
                      << "  cycles: " << timing.cycle_count() << "\n";
            std::cout << "  div_instructions: " << stats.div_stats.instructions
                      << " (expected " << expected_div_instructions << ")"
                      << (ok_div_count ? " OK" : " MISMATCH") << "\n";
            std::cout << "  div_busy_cycles: " << stats.div_stats.busy_cycles
                      << " (expected " << expected_div_busy << ")"
                      << (ok_div_busy ? " OK" : " MISMATCH") << "\n";
            std::cout << "  div_avg_latency: "
                      << (stats.div_stats.instructions == 0 ? 0.0
                          : static_cast<double>(stats.div_stats.busy_cycles)
                            / static_cast<double>(stats.div_stats.instructions)) << " cyc/instr\n";
            std::cout << "  divzero_result: " << (divzero_ok ? "OK (-1 as per RV32M)" : "MISMATCH") << "\n";
            std::cout << "  total_instr: " << stats.total_instructions_issued
                      << "  IPC: " << static_cast<double>(stats.total_instructions_issued) /
                                       static_cast<double>(timing.cycle_count()) << "\n";
            std::cout << "  scheduler_idle: " << stats.scheduler_idle_cycles
                      << " (frontend=" << stats.scheduler_frontend_stall_cycles
                      << " backend=" << stats.scheduler_stall_backend_cycles << ")\n";
        }

        return (ok_div_count && ok_div_busy && divzero_ok) ? 0 : 4;
    } catch (const std::exception& e) {
        std::cerr << "divide_chain_bench error: " << e.what() << "\n";
        return 1;
    }
}
