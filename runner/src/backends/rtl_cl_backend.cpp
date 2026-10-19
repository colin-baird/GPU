#include "runner/backends/rtl_cl_backend.h"

#include "cl_core_harness.h"
#include "rtl_backend_common.h"
#include "runner/exit_codes.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <string>

namespace gpu_sim {

namespace {

using rtl_harness::ClRunStatus;

// One launch on the machine `Harness` elaborates — everything past option
// parsing, identical for both elaborated SM counts.
template <typename Harness>
int run_machine(const ProgramImage& image, SimConfig& config,
                const rtl_backend::RtlRunOptions& options) {
    if (const int refused = rtl_backend::refuse_elaboration_mismatch<Harness>(config)) {
        return refused;
    }

    std::unique_ptr<Harness> machine;
    try {
        machine = std::make_unique<Harness>(
            static_cast<int>(config.external_memory_latency_cycles), nullptr,
            config.memory_backend == "hbm_f2" ? &config : nullptr);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return runner_exit::LOAD_CONFIG;
    }
    if (!machine->invariant_error().empty()) {
        std::cerr << "RTL_INVARIANT: " << machine->invariant_error() << "\n";
        return runner_exit::LOAD_CONFIG;
    }

    // §6.2 steps 1-3: image, SFU image, host data, arguments.
    try {
        machine->load_program(image);
    } catch (const std::exception& e) {
        std::cerr << "Error loading program image: " << e.what() << "\n";
        return runner_exit::LOAD_CONFIG;
    }
    if (config.start_pc == 0 && image.entry_pc != 0) config.start_pc = image.entry_pc;
    if (!options.lookup_table_path.empty()) {
        try {
            machine->load_lookup_table(options.lookup_table_path);
        } catch (const std::exception& e) {
            std::cerr << "Error loading lookup table: " << e.what() << "\n";
            return runner_exit::LOAD_CONFIG;
        }
    }
    for (const std::string& spec : options.data_preloads) {
        if (!rtl_backend::apply_data_preload(*machine, spec)) return runner_exit::LOAD_CONFIG;
    }
    std::array<uint32_t, Harness::kNumArgs> args{};
    for (uint32_t a = 0; a < Harness::kNumArgs; ++a) args[a] = config.kernel_args[a];
    machine->preload_args(args);

    // §6.2 step 4 on every SM at once; the count reported is the CYCLE
    // register's launch-to-DONE.
    machine->launch(config.start_pc, config.num_warps);
    const ClRunStatus status = machine->run(options.max_cycles);
    std::cout << "Total cycles:              " << machine->kernel_cycles() << "\n";
    if (const HbmAxiFabric* fabric = machine->hbm_fabric()) fabric->report(std::cout);

    return rtl_backend::finish_run(*machine, status, options.memory_dumps,
                                   [&] { rtl_backend::print_panic_line(machine->panic()); });
}

} // namespace

int RtlClBackend::run(const ProgramImage& image, SimConfig& config, int argc, char* argv[]) {
    rtl_backend::RtlRunOptions options;
    if (!rtl_backend::parse_rtl_run_options(argc, argv, config, options)) {
        return runner_exit::LOAD_CONFIG;
    }

    if (config.memory_backend == "dramsim3") {
        std::cerr << "Error: --memory-backend=dramsim3 with the rtl_cl backend: the DDR3 "
                     "model has no AXI-face form (use --memory-backend=hbm_f2)\n";
        return runner_exit::LOAD_CONFIG;
    }
    // The Verilated NUM_SMS is elaborated, not configured: the backend runs
    // the elaboration whose count --num-sms names, and a count no build holds
    // describes a machine this runner cannot run.
    if (config.num_sms == rtl_harness::ClCoreHarness::kNumSms) {
        return run_machine<rtl_harness::ClCoreHarness>(image, config, options);
    }
    if (config.num_sms == rtl_harness::ClCoreHarness2::kNumSms) {
        return run_machine<rtl_harness::ClCoreHarness2>(image, config, options);
    }
    std::cerr << "Error: --num-sms=" << config.num_sms
              << " matches no elaborated SM count (built: "
              << rtl_harness::ClCoreHarness::kNumSms << ", "
              << rtl_harness::ClCoreHarness2::kNumSms << ")\n";
    return runner_exit::LOAD_CONFIG;
}

} // namespace gpu_sim
