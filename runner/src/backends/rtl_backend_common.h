// The launch-surface pieces the three Verilated backends share (`rtl` over
// `SmTopHarness`, `rtl_soc` over `SocTopHarnessT`, `rtl_cl` over `ClCoreHarnessT`).
// Each backend keeps its own machine body, since the memory model, launch face and
// cycle report differ between the machines. Private to runner/src/backends/.
#pragma once

#include "gpu_sim/config.h"
#include "runner/backend.h"
#include "runner/exit_codes.h"
#include "runner/memory_dump.h"

#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace gpu_sim {
namespace rtl_backend {

// The cycle budget when the command line names no --max-cycles. A Verilated
// harness's `run()` takes a hard budget rather than perf_sim's "0 = unlimited",
// because a wedged machine has no state that would end the loop.
constexpr uint64_t kDefaultMaxCycles = 5000000;

// parse_run_options() with `max_cycles` defaulting to kDefaultMaxCycles.
// --functional-only is ignored rather than refused, so the RISC-V compliance
// driver, which always passes it, can run an RTL backend.
inline bool parse_rtl_run_options(int argc, char* argv[], const SimConfig& config,
                                  RunOptions& options,
                                  const std::function<bool(const std::string&)>& extra_flag = {}) {
    if (!parse_run_options(argc, argv, config, options, extra_flag)) return false;
    if (options.max_cycles == 0) options.max_cycles = kDefaultMaxCycles;
    return true;
}

// The calibration knob of the Avalon-slave backends (`rtl`, `rtl_soc`):
// `--rtl-mem-delay=<N>` (N >= 1), an explicit slave delay in place of the one
// derived from the simulator's latency. An `extra_flag` for parse_rtl_run_options.
inline bool parse_rtl_mem_delay(const std::string& arg, int& mem_delay_override) {
    std::string value;
    if (!flag_value(arg, "--rtl-mem-delay=", value)) return true;
    uint32_t delay = 0;
    if (!parse_u32(value, delay) || delay > static_cast<uint32_t>(INT32_MAX)) delay = 0;
    mem_delay_override = static_cast<int>(delay);
    if (mem_delay_override < 1) {
        std::cerr << "Error: invalid --rtl-mem-delay value: " << value
                  << " (a cycle count >= 1)\n";
        return false;
    }
    return true;
}

// The refusals every elaboration owes a config describing another machine:
// a warp count beyond the elaborated one, and a scratchpad geometry other
// than the elaborated one (a package constant on the RTL end — a staging map
// reaching above the DUT's top aliases silently instead of faulting).
// Returns CLEAN when the config fits, else LOAD_CONFIG after a diagnostic.
template <class Harness>
int refuse_elaboration_mismatch(const SimConfig& config) {
    if (config.num_warps == 0 || config.num_warps > Harness::kNumWarps) {
        std::cerr << "Error: --num-warps=" << config.num_warps
                  << " exceeds the elaborated warp count (" << Harness::kNumWarps << ")\n";
        return runner_exit::LOAD_CONFIG;
    }
    if (config.shared_mem_size_words != Harness::kSmemWords ||
        config.shared_mem_banks != Harness::kSmemBanks) {
        std::cerr << "Error: shared_mem_size_words=" << config.shared_mem_size_words
                  << " x shared_mem_banks=" << config.shared_mem_banks
                  << " differs from the elaborated scratchpad (" << Harness::kSmemWords
                  << " words x " << Harness::kSmemBanks << " banks)\n";
        return runner_exit::LOAD_CONFIG;
    }
    return runner_exit::CLEAN;
}

// The multi-SM panic line: the single-SM `PANIC:` diagnostic with the SM
// index in front. The multi-SM harnesses carry no fetch-PC probe, so an
// issue-side fault (whose face publishes no PC) reports no address at all.
// `Record` is a harness panic record (`sm`, `warp`, `has_pc`, `pc`, `cause`).
template <class Record>
void print_panic_line(const Record& record) {
    std::cerr << "PANIC: sm=" << record.sm << " warp=" << record.warp;
    if (record.has_pc) {
        std::cerr << " pc=0x" << std::hex << record.pc << std::dec;
    }
    std::cerr << " cause=0x" << std::hex << record.cause << std::dec;
    if (!record.has_pc) {
        std::cerr << " (issue-side fault face publishes no PC)";
    }
    std::cerr << "\n";
}

// A `--data=<file>@<addr>` host preload through the harness's `load_data`.
// Returns false after printing its own diagnostic.
template <class Harness>
bool apply_data_preload(Harness& machine, const std::string& spec) {
    std::string data_path;
    uint32_t addr = 0;
    if (!parse_data_preload(spec, data_path, addr)) return false;
    try {
        machine.load_data(data_path, addr);
    } catch (const std::exception& e) {
        std::cerr << "Error loading data: " << e.what() << "\n";
        return false;
    }
    return true;
}

// The tail every RTL run ends in, after its cycle report. A harness invariant
// violation overrides any status (nothing read back can be trusted) and writes no
// dump. Otherwise the status picks the exit code: `on_panic` prints the panic
// diagnostic, `on_stop` (optional) runs on a timeout or completion before anything
// else is written, and dumps are written only on completion.
template <class Harness, class Status>
int finish_run(const Harness& machine, Status status,
               const std::vector<MemoryDumpSpec>& memory_dumps,
               const std::function<void()>& on_panic,
               const std::function<void()>& on_stop = {}) {
    if (!machine.invariant_error().empty()) {
        std::cerr << "RTL_INVARIANT: " << machine.invariant_error() << "\n";
        return runner_exit::PANIC;
    }
    if (status == Status::Panicked) {
        on_panic();
        return runner_exit::PANIC;
    }
    if (status == Status::Timeout) {
        if (on_stop) on_stop();
        std::cerr << "Error: simulation did not complete (timeout or hang)\n";
        return runner_exit::TIMEOUT;
    }
    if (on_stop) on_stop();
    const MemoryByteReader byte_reader = [&machine](uint32_t addr) {
        return machine.read_mem(addr, 1)[0];
    };
    if (!write_memory_dumps(memory_dumps, byte_reader)) return runner_exit::LOAD_CONFIG;
    return runner_exit::CLEAN;
}

} // namespace rtl_backend
} // namespace gpu_sim
