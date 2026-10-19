#include "runner/backends/rtl_soc_backend.h"

#include "runner/exit_codes.h"
#include "runner/memory_dump.h"
#include "soc_top_harness.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace gpu_sim {

namespace {

using rtl_harness::SocRunStatus;

// A hard default cycle budget, as the single-SM RTL backend keeps one: a
// Verilated machine that wedges has no state that would end an unbounded run.
constexpr uint64_t kDefaultMaxCycles = 5000000;

// The multi-SM panic line: the single-SM `PANIC:` diagnostic with the SM
// index in front. The soc harness carries no fetch-PC probe, so an issue-side
// fault (whose face publishes no PC) reports no address at all.
void print_panic_diagnostic(const rtl_harness::SocPanicRecord& record) {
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

// A `--data=<file>@<addr>` host preload, as the single-SM backend parses it.
template <typename Harness>
bool apply_data_preload(Harness& machine, const std::string& spec) {
    const auto at_pos = spec.find('@');
    if (at_pos == std::string::npos) {
        std::cerr << "Error: --data requires format <file>@<addr>\n";
        return false;
    }
    const std::string data_path = spec.substr(0, at_pos);
    uint32_t addr = 0;
    try {
        addr = static_cast<uint32_t>(
            std::stoul(spec.substr(at_pos + 1), nullptr, 0));
    } catch (const std::exception&) {
        std::cerr << "Error: invalid address in --data: "
                  << spec.substr(at_pos + 1) << "\n";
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

// The backend's options, parsed once ahead of the elaboration choice.
struct SocRunOptions {
    std::string lookup_table_path;
    uint64_t max_cycles = 0;
    // The calibration EXPERIMENT knob, as on the single-SM backend: an
    // explicit channel-0 slave delay in place of the derived one. 0 = derive.
    int mem_delay_override = 0;
    std::vector<MemoryDumpSpec> memory_dumps;
    // Each `--data=` argument's `<file>@<addr>`, in command-line order.
    std::vector<std::string> data_preloads;
};

// One launch on the machine `Harness` elaborates — everything past option
// parsing, identical for every elaborated SM count.
template <typename Harness>
int run_machine(const ProgramImage& image, SimConfig& config,
                const SocRunOptions& options) {
    if (config.num_warps == 0 || config.num_warps > Harness::kNumWarps) {
        std::cerr << "Error: --num-warps=" << config.num_warps
                  << " exceeds the elaborated warp count ("
                  << Harness::kNumWarps << ")\n";
        return runner_exit::LOAD_CONFIG;
    }
    // The scratchpad geometry refusal, as on the single-SM backend.
    if (config.shared_mem_size_words != Harness::kSmemWords ||
        config.shared_mem_banks != Harness::kSmemBanks) {
        std::cerr << "Error: shared_mem_size_words=" << config.shared_mem_size_words
                  << " x shared_mem_banks=" << config.shared_mem_banks
                  << " differs from the elaborated scratchpad ("
                  << Harness::kSmemWords << " words x "
                  << Harness::kSmemBanks << " banks)\n";
        return runner_exit::LOAD_CONFIG;
    }
    const uint32_t warp_mask = (config.num_warps >= 32)
                                   ? 0xFFFFFFFFu
                                   : ((1u << config.num_warps) - 1u);

    // Channel 0's slave delay, derived from the sim's latency by the whole-SM
    // rule (avalon_slave.h); the harness skews channels 1.. from it.
    const int fixed_delay =
        options.mem_delay_override > 0
            ? options.mem_delay_override
            : rtl_tb::sm_fixed_delay_for_sim_latency(
                  config.external_memory_latency_cycles);
#if defined(GPU_SIM_USE_DRAMSIM3)
    rtl_tb::RuntimeMode memory_model;
    memory_model.fixed.delay = fixed_delay;
    if (config.memory_backend == "dramsim3") {
        if (config.dramsim3_config_path.empty()) {
            std::cerr << "--memory-backend=dramsim3 requires a non-empty "
                         "dramsim3_config_path\n";
            return runner_exit::LOAD_CONFIG;
        }
        memory_model.dram.config_path = config.dramsim3_config_path;
        memory_model.dram.output_dir = config.dramsim3_output_dir;
        memory_model.dram.dram_clock_mhz = config.dram_clock_mhz;
        memory_model.dram.fabric_clock_mhz = config.fpga_clock_mhz;
    }
    Harness machine(memory_model);
#else
    if (config.memory_backend == "dramsim3") {
        std::cerr << "--memory-backend=dramsim3 with the rtl_soc backend: built "
                     "without DRAMSim3\n";
        return runner_exit::LOAD_CONFIG;
    }
    Harness machine(fixed_delay);
#endif

    // §6.2 steps 1-3, broadcast: image, SFU image, host data, arguments.
    try {
        machine.load_program(image);
    } catch (const std::exception& e) {
        std::cerr << "Error loading program image: " << e.what() << "\n";
        return runner_exit::LOAD_CONFIG;
    }

    if (config.start_pc == 0 && image.entry_pc != 0) {
        config.start_pc = image.entry_pc;
    }

    if (!options.lookup_table_path.empty()) {
        try {
            machine.load_lookup_table(options.lookup_table_path);
        } catch (const std::exception& e) {
            std::cerr << "Error loading lookup table: " << e.what() << "\n";
            return runner_exit::LOAD_CONFIG;
        }
    }

    for (const std::string& spec : options.data_preloads) {
        if (!apply_data_preload(machine, spec)) {
            return runner_exit::LOAD_CONFIG;
        }
    }

    std::array<uint32_t, Harness::kNumArgs> args{};
    for (uint32_t a = 0; a < Harness::kNumArgs; ++a) {
        args[a] = config.kernel_args[a];
    }
    machine.preload_args(warp_mask, args);

    // §6.2 step 4 on every SM at once; the count reported is from the pulse.
    const uint64_t launch_cycle = machine.cycles();
    machine.launch(config.start_pc, warp_mask);
    const SocRunStatus status = machine.run(options.max_cycles);

    // `Total cycles:` keeps the whole count from the pulse, settle window
    // included; `Kernel cycles (launch to quiet):` takes §6.5's window off, as
    // the single-SM backend does.
    std::cout << "Total cycles:              "
              << (machine.cycles() - launch_cycle) << "\n";
    if (status == SocRunStatus::Completed) {
        std::cout << "Kernel cycles (launch to quiet): "
                  << (machine.cycles() - launch_cycle - Harness::kSettleCycles)
                  << "\n";
    }

    if (!machine.invariant_error().empty()) {
        std::cerr << "RTL_INVARIANT: " << machine.invariant_error() << "\n";
        return runner_exit::PANIC;
    }

    if (status == SocRunStatus::Panicked) {
        print_panic_diagnostic(machine.panic());
        return runner_exit::PANIC;
    }
    if (status == SocRunStatus::Timeout) {
        std::cerr << "Error: simulation did not complete (timeout or hang)\n";
        return runner_exit::TIMEOUT;
    }

    const MemoryByteReader byte_reader = [&machine](uint32_t addr) {
        return machine.read_mem(addr, 1)[0];
    };
    if (!write_memory_dumps(options.memory_dumps, byte_reader)) {
        return runner_exit::LOAD_CONFIG;
    }

    return runner_exit::CLEAN;
}

} // namespace

int RtlSocBackend::run(const ProgramImage& image, SimConfig& config,
                       int argc, char* argv[]) {
    SocRunOptions options;

    // --functional-only is accepted and ignored, as on the single-SM RTL
    // backend: one machine, no functional-only mode.
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.substr(0, 11) == "--dump-mem=") {
            MemoryDumpSpec spec;
            if (!parse_memory_dump_spec(arg.substr(11),
                                        config.external_memory_size_bytes,
                                        spec)) {
                return runner_exit::LOAD_CONFIG;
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
                std::cerr << "Error: invalid --max-cycles value: "
                          << arg.substr(13) << "\n";
                return runner_exit::LOAD_CONFIG;
            }
        } else if (arg.substr(0, 16) == "--rtl-mem-delay=") {
            try {
                options.mem_delay_override = std::stoi(arg.substr(16));
            } catch (const std::exception&) {
                options.mem_delay_override = 0;
            }
            if (options.mem_delay_override < 1) {
                std::cerr << "Error: invalid --rtl-mem-delay value: "
                          << arg.substr(16) << " (a cycle count >= 1)\n";
                return runner_exit::LOAD_CONFIG;
            }
        }
    }
    if (options.max_cycles == 0) options.max_cycles = kDefaultMaxCycles;

    // The Verilated NUM_SMS is elaborated, not configured: the backend runs
    // the elaboration whose count --num-sms names, and a count no build holds
    // describes a machine this runner cannot run.
    if (config.num_sms == rtl_harness::SocTopHarness::kNumSms) {
        return run_machine<rtl_harness::SocTopHarness>(image, config, options);
    }
#if defined(RUNNER_HAVE_RTL_SOC6_BACKEND)
    if (config.num_sms == rtl_harness::SocTopHarness6::kNumSms) {
        return run_machine<rtl_harness::SocTopHarness6>(image, config, options);
    }
#endif
    std::cerr << "Error: --num-sms=" << config.num_sms
              << " matches no elaborated SM count (built: "
              << rtl_harness::SocTopHarness::kNumSms
#if defined(RUNNER_HAVE_RTL_SOC6_BACKEND)
              << ", " << rtl_harness::SocTopHarness6::kNumSms
#endif
              << ")\n";
    return runner_exit::LOAD_CONFIG;
}

} // namespace gpu_sim
