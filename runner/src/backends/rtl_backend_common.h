// rtl_backend_common.h — the launch-surface pieces the three Verilated
// backends share (`rtl` over `SmTopHarness`, `rtl_soc` over `SocTopHarnessT`,
// `rtl_cl` over `ClCoreHarnessT`): the default cycle budget, the common flag
// parse, the elaboration refusals, the multi-SM panic line, the `--data`
// preload and the status-to-exit-code tail. Each backend keeps its own
// `run_machine` body — the memory model, the launch face and the cycle report
// differ between the machines for real reasons.
//
// Private to runner/src/backends/; header-only.
#pragma once

#include "gpu_sim/config.h"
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

// A Verilated harness's `run()` takes a hard cycle budget rather than the
// perf_sim backend's "0 means unlimited": a machine that wedges has no
// architectural state to inspect that would end the loop, so an unbounded run
// is an unbounded hang. When the command line names no --max-cycles, this
// bound stands in — large enough that no program the RTL can currently execute
// reaches it, small enough that a wedge is reported in tens of seconds rather
// than never.
constexpr uint64_t kDefaultMaxCycles = 5000000;

// The flags every RTL backend takes, parsed once ahead of the machine.
struct RtlRunOptions {
    std::string lookup_table_path;
    // `--max-cycles`, kDefaultMaxCycles when the command line names none.
    uint64_t max_cycles = 0;
    std::vector<MemoryDumpSpec> memory_dumps;
    // Each `--data=` argument's `<file>@<addr>`, in command-line order.
    std::vector<std::string> data_preloads;
};

// Parse `--dump-mem=`, `--data=`, `--lookup-table=` and `--max-cycles=`
// into `options`; every other argument is offered to `extra_flag` (when
// given), which takes its own flags and returns false after printing a
// diagnostic for a malformed one. Returns false after a diagnostic on any
// malformed flag; the caller exits LOAD_CONFIG.
//
// --functional-only is ACCEPTED AND IGNORED by every RTL backend: hardware has
// no functional-only mode, and ignoring the flag rather than rejecting it is
// what lets the RISC-V compliance driver, which passes it unconditionally, run
// an RTL backend on the perf_sim command line — the flag only ever selected
// how a program was executed, never what it computes.
inline bool parse_rtl_run_options(int argc, char* argv[], const SimConfig& config,
                                  RtlRunOptions& options,
                                  const std::function<bool(const std::string&)>& extra_flag = {}) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.substr(0, 11) == "--dump-mem=") {
            MemoryDumpSpec spec;
            if (!parse_memory_dump_spec(arg.substr(11), config.external_memory_size_bytes,
                                        spec)) {
                return false;
            }
            options.memory_dumps.push_back(spec);
        } else if (arg.substr(0, 7) == "--data=") {
            options.data_preloads.push_back(arg.substr(7));
        } else if (arg.substr(0, 15) == "--lookup-table=") {
            options.lookup_table_path = arg.substr(15);
        } else if (arg.substr(0, 13) == "--max-cycles=") {
            try {
                options.max_cycles = std::stoull(arg.substr(13));
            } catch (const std::exception&) {
                std::cerr << "Error: invalid --max-cycles value: " << arg.substr(13) << "\n";
                return false;
            }
        } else if (extra_flag && !extra_flag(arg)) {
            return false;
        }
    }
    if (options.max_cycles == 0) options.max_cycles = kDefaultMaxCycles;
    return true;
}

// The calibration EXPERIMENT knob of the Avalon-slave backends (`rtl`,
// `rtl_soc`): `--rtl-mem-delay=<N>`, an explicit slave delay in place of the
// one derived from the simulator's latency (0 = derive). An `extra_flag` for
// parse_rtl_run_options.
inline bool parse_rtl_mem_delay(const std::string& arg, int& mem_delay_override) {
    if (arg.substr(0, 16) != "--rtl-mem-delay=") return true;
    try {
        mem_delay_override = std::stoi(arg.substr(16));
    } catch (const std::exception&) {
        mem_delay_override = 0;
    }
    if (mem_delay_override < 1) {
        std::cerr << "Error: invalid --rtl-mem-delay value: " << arg.substr(16)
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
// Returns false after printing its own diagnostic; the address parse matches
// the perf_sim backend's (std::stoul base 0, so decimal and 0x both work).
template <class Harness>
bool apply_data_preload(Harness& machine, const std::string& spec) {
    const auto at_pos = spec.find('@');
    if (at_pos == std::string::npos) {
        std::cerr << "Error: --data requires format <file>@<addr>\n";
        return false;
    }
    const std::string data_path = spec.substr(0, at_pos);
    uint32_t addr = 0;
    try {
        addr = static_cast<uint32_t>(std::stoul(spec.substr(at_pos + 1), nullptr, 0));
    } catch (const std::exception&) {
        std::cerr << "Error: invalid address in --data: " << spec.substr(at_pos + 1) << "\n";
        return false;
    }
    try {
        machine.load_data(data_path, addr);
    } catch (const std::exception& e) {
        std::cerr << "Error loading data: " << e.what() << "\n";
        return false;
    }
    return true;
}

// The tail every RTL run ends in, after its cycle report. A standing-invariant
// violation means the DUT broke a contract the harness enforces on every edge,
// so nothing read back afterwards can be trusted — including a "Completed"
// verdict: it is reported and no dump is written. Otherwise the run status
// picks the exit code; `on_panic` prints the machine's panic diagnostic, and
// `on_stop` (optional) runs on a timeout and on completion before anything
// else is written (the single-SM backend's register dump). Dumps are written
// only on a completed run. `Status` is the harness's run-status enum.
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
