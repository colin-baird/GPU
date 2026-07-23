#include "runner/backends/perf_sim_backend.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/timing_trace.h"
#include "gpu_sim/stats.h"
#include <iostream>
#include <string>
#include <cstring>

namespace gpu_sim {

void PerfSimBackend::load_image(FunctionalModel& model,
                                const ProgramImage& image) {
    load_image_into_model(model, image);
}

int PerfSimBackend::run_functional_only(FunctionalModel& model,
                                        const SimConfig& config,
                                        uint64_t max_cycles) {
    uint32_t pcs[MAX_WARPS];
    for (uint32_t w = 0; w < config.num_warps; ++w) {
        pcs[w] = config.start_pc;
    }

    uint64_t total_instructions = 0;
    uint64_t cycle = 0;

    while (true) {
        bool any_active = false;
        for (uint32_t w = 0; w < config.num_warps; ++w) {
            if (!model.is_warp_active(w)) continue;
            any_active = true;

            TraceEvent evt = model.execute(w, pcs[w]);
            ++total_instructions;

            // Per-instruction panic precision (contract §5, defect D5). Check
            // immediately after THIS warp's execute() so no other warp executes
            // after a fault, and the faulting warp's own PC is NOT advanced
            // below (its committed state stays at PANIC_PC). This covers every
            // fault source uniformly — EBREAK (r31 cause), illegal instruction
            // (0x2), the divergence faults (0x3-0x6), and the memory / runaway-
            // fetch faults (0x7 / 0x8) — matching the timing backend's
            // (halts?, warp, pc, cause) outcome.
            if (model.is_panicked()) {
                std::cerr << "PANIC: warp=" << w << " pc=0x" << std::hex
                          << model.panic_pc() << " cause=" << std::dec
                          << model.panic_cause() << "\n";
                std::cout << "\nPanic warp " << w << " registers (lane 0):\n";
                for (int r = 0; r < 32; ++r) {
                    std::cout << "  x" << r << " = 0x" << std::hex
                              << model.register_file().read(w, 0, r)
                              << std::dec << "\n";
                }
                return 1;
            }

            // Divergence-aware PC advance (spec sec 2.6). A JOIN that pops a DIV
            // entry redirects to the parked taken path; every other outcome
            // (uniform branch, DIVERGE_PUSH continuing at fall-through, SETRPC,
            // JOIN merge) advances via the scalar branch fields or falls through.
            if (evt.div_outcome == DivergenceOutcome::JOIN_SWITCH) {
                pcs[w] = evt.div_next_pc;
            } else if (evt.is_branch && evt.branch_taken) {
                pcs[w] = evt.branch_target;
            } else {
                pcs[w] += 4;
            }
        }

        if (!any_active) break;

        ++cycle;
        if (max_cycles > 0 && cycle >= max_cycles) {
            std::cerr << "Max cycles reached (" << max_cycles << ")\n";
            break;
        }
    }

    std::cout << "Functional simulation complete: " << total_instructions
              << " instructions executed across " << config.num_warps
              << " warps\n\n";

    for (uint32_t w = 0; w < config.num_warps; ++w) {
        std::cout << "Warp " << w << " registers (lane 0):\n";
        for (int r = 0; r < 32; ++r) {
            uint32_t val = model.register_file().read(w, 0, r);
            if (val != 0) {
                std::cout << "  x" << r << " = 0x" << std::hex << val
                          << " (" << std::dec << static_cast<int32_t>(val)
                          << ")\n";
            }
        }
    }

    // A panic returns 1 immediately from inside the loop (per-instruction
    // check above), so reaching here means the run either completed or timed
    // out. Check for max-cycle timeout.
    for (uint32_t w = 0; w < config.num_warps; ++w) {
        if (model.is_warp_active(w)) {
            std::cerr << "Error: functional simulation did not complete (timeout or hang)\n";
            return 1;
        }
    }

    return 0;
}

int PerfSimBackend::run(const ProgramImage& image, SimConfig& config,
                        int argc, char* argv[]) {
    // Parse backend-specific options from CLI
    std::string lookup_table_path;
    std::string trace_file_path;
    bool json_output = false;
    uint64_t max_cycles = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.substr(0, 15) == "--lookup-table=") {
            lookup_table_path = arg.substr(15);
        } else if (arg.substr(0, 13) == "--trace-file=") {
            trace_file_path = arg.substr(13);
        } else if (arg == "--json") {
            json_output = true;
        } else if (arg.substr(0, 13) == "--max-cycles=") {
            try {
                max_cycles = std::stoull(arg.substr(13));
            } catch (const std::exception&) {
                std::cerr << "Error: invalid --max-cycles value: "
                          << arg.substr(13) << "\n";
                return 1;
            }
        }
    }

    // Create functional model and load program image
    FunctionalModel model(config);
    try {
        load_image(model, image);
    } catch (const std::exception& e) {
        std::cerr << "Error loading program image: " << e.what() << "\n";
        return 1;
    }

    if (config.start_pc == 0 && image.entry_pc != 0) {
        config.start_pc = image.entry_pc;
    }

    // Load lookup table if specified
    if (!lookup_table_path.empty()) {
        try {
            load_lookup_table(model, lookup_table_path);
        } catch (const std::exception& e) {
            std::cerr << "Error loading lookup table: " << e.what() << "\n";
            return 1;
        }
    }

    // Load data files from CLI (--data=<file>@<addr>)
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.substr(0, 7) == "--data=") {
            std::string spec = arg.substr(7);
            auto at_pos = spec.find('@');
            if (at_pos == std::string::npos) {
                std::cerr << "Error: --data requires format <file>@<addr>\n";
                return 1;
            }
            std::string data_path = spec.substr(0, at_pos);
            uint32_t addr;
            try {
                addr = static_cast<uint32_t>(
                    std::stoul(spec.substr(at_pos + 1), nullptr, 0));
            } catch (const std::exception&) {
                std::cerr << "Error: invalid address in --data: "
                          << spec.substr(at_pos + 1) << "\n";
                return 1;
            }
            try {
                load_data(model, data_path, addr);
            } catch (const std::exception& e) {
                std::cerr << "Error loading data: " << e.what() << "\n";
                return 1;
            }
        }
    }

    // Initialize kernel with final config
    model.init_kernel(config);

    if (config.functional_only) {
        return run_functional_only(model, config, max_cycles);
    }

    // Timing model execution
    Stats stats;
    TimingTraceOptions trace_options;
    trace_options.output_path = trace_file_path;
    TimingModel timing(config, model, stats, trace_options);
    timing.run(max_cycles);

    if (json_output) {
        stats.report_json(std::cout, config.num_warps);
    } else {
        stats.report(std::cout, config.num_warps);
    }

    // Print register state for each warp (lane 0)
    if (!json_output) {
        std::cout << "\n--- Final Register State ---\n";
        for (uint32_t w = 0; w < config.num_warps; ++w) {
            std::cout << "Warp " << w << " (lane 0):\n";
            for (int r = 0; r < 32; ++r) {
                uint32_t val = model.register_file().read(w, 0, r);
                if (val != 0) {
                    std::cout << "  x" << r << " = 0x" << std::hex << val
                              << " (" << std::dec << static_cast<int32_t>(val)
                              << ")\n";
                }
            }
        }
    }

    if (model.is_panicked()) return 1;

    // Check if simulation ended due to max-cycle timeout rather than completion
    bool all_done = true;
    for (uint32_t w = 0; w < config.num_warps; ++w) {
        if (model.is_warp_active(w)) {
            all_done = false;
            break;
        }
    }
    if (!all_done) {
        std::cerr << "Error: simulation did not complete (timeout or hang)\n";
        return 1;
    }

    return 0;
}

} // namespace gpu_sim
