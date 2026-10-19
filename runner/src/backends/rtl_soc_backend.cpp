#include "runner/backends/rtl_soc_backend.h"

#include "rtl_backend_common.h"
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

// The backend's options: the common RTL set plus the calibration knob.
struct SocRunOptions : rtl_backend::RtlRunOptions {
    // An explicit channel-0 slave delay in place of the derived one; 0 = derive.
    int mem_delay_override = 0;
};

// One launch on the machine `Harness` elaborates — everything past option
// parsing, identical for every elaborated SM count.
template <typename Harness>
int run_machine(const ProgramImage& image, SimConfig& config,
                const SocRunOptions& options) {
    if (const int refused = rtl_backend::refuse_elaboration_mismatch<Harness>(config)) {
        return refused;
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
        if (!rtl_backend::apply_data_preload(machine, spec)) {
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

    return rtl_backend::finish_run(machine, status, options.memory_dumps,
                                   [&] { rtl_backend::print_panic_line(machine.panic()); });
}

} // namespace

int RtlSocBackend::run(const ProgramImage& image, SimConfig& config,
                       int argc, char* argv[]) {
    SocRunOptions options;
    const auto extra_flag = [&](const std::string& arg) {
        return rtl_backend::parse_rtl_mem_delay(arg, options.mem_delay_override);
    };
    if (!rtl_backend::parse_rtl_run_options(argc, argv, config, options, extra_flag)) {
        return runner_exit::LOAD_CONFIG;
    }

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
