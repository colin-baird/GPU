#include "runner/backends/perf_sim_backend.h"
#include "runner/exit_codes.h"
#include "runner/memory_dump.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/timing_trace.h"
#include "gpu_sim/stats.h"
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cstring>

namespace gpu_sim {

namespace {

// Single source of the panic diagnostic shared by both backend paths (defect
// D8b). Prints the machine-readable `PANIC: warp= pc= cause=` line to stderr
// and the faulting warp's lane-0 register dump to stdout — the functional and
// timing paths must emit identical text. When `drain_timed_out` is set the
// line also flags the MAX_DRAIN_CYCLES escape-hatch halt (defect D9); the
// functional backend has no drain, so it always passes false.
void print_panic_diagnostic(const FunctionalModel& model, bool drain_timed_out) {
    const uint32_t warp = model.panic_warp();
    std::cerr << "PANIC: warp=" << warp << " pc=0x" << std::hex
              << model.panic_pc() << " cause=0x" << model.panic_cause()
              << std::dec;
    if (drain_timed_out) {
        std::cerr << " drain_timeout=1 (pipeline did not quiesce within "
                     "MAX_DRAIN_CYCLES)";
    }
    std::cerr << "\n";
    std::cout << "\nPanic warp " << warp << " registers (lane 0):\n";
    for (int r = 0; r < 32; ++r) {
        std::cout << "  x" << r << " = 0x" << std::hex
                  << model.register_file().read(warp, 0, r) << std::dec << "\n";
    }
}

} // namespace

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
                // Functional backend has no timing drain, so no drain-timeout.
                print_panic_diagnostic(model, /*drain_timed_out=*/false);
                return runner_exit::PANIC;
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

    // A panic returns runner_exit::PANIC immediately from inside the loop
    // (per-instruction check above), so reaching here means the run either
    // completed or timed out. Check for max-cycle timeout.
    for (uint32_t w = 0; w < config.num_warps; ++w) {
        if (model.is_warp_active(w)) {
            std::cerr << "Error: functional simulation did not complete (timeout or hang)\n";
            return runner_exit::TIMEOUT;
        }
    }

    return runner_exit::CLEAN;
}

int PerfSimBackend::run(const ProgramImage& image, SimConfig& config,
                        int argc, char* argv[]) {
    // Parse backend-specific options from CLI
    std::string lookup_table_path;
    std::string trace_file_path;
    std::string tensor_boundary_trace_path;
    std::string memory_boundary_trace_path;
    std::string copy_boundary_trace_path;
    std::string issue_boundary_trace_path;
    bool json_output = false;
    uint64_t max_cycles = 0;
    std::vector<MemoryDumpSpec> memory_dumps;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.substr(0, 11) == "--dump-mem=") {
            MemoryDumpSpec spec;
            if (!parse_memory_dump_spec(arg.substr(11),
                                        config.external_memory_size_bytes,
                                        spec)) {
                return runner_exit::LOAD_CONFIG;
            }
            memory_dumps.push_back(spec);
        } else if (arg.substr(0, 15) == "--lookup-table=") {
            lookup_table_path = arg.substr(15);
        } else if (arg.substr(0, 13) == "--trace-file=") {
            trace_file_path = arg.substr(13);
        } else if (arg.substr(0, 24) == "--tensor-boundary-trace=") {
            tensor_boundary_trace_path = arg.substr(24);
        } else if (arg.substr(0, 24) == "--memory-boundary-trace=") {
            memory_boundary_trace_path = arg.substr(24);
        } else if (arg.substr(0, 22) == "--copy-boundary-trace=") {
            copy_boundary_trace_path = arg.substr(22);
        } else if (arg.substr(0, 23) == "--issue-boundary-trace=") {
            issue_boundary_trace_path = arg.substr(23);
        } else if (arg == "--json") {
            json_output = true;
        } else if (arg.substr(0, 13) == "--max-cycles=") {
            try {
                max_cycles = std::stoull(arg.substr(13));
            } catch (const std::exception&) {
                std::cerr << "Error: invalid --max-cycles value: "
                          << arg.substr(13) << "\n";
                return runner_exit::LOAD_CONFIG;
            }
        }
    }

    // Create functional model and load program image
    FunctionalModel model(config);
    // The functional model arbitrates architectural state on both paths, so
    // external memory reads the same whether the timing model ran or not.
    const MemoryByteReader byte_reader = [&model](uint32_t addr) {
        return model.memory().read8(addr);
    };
    try {
        load_image(model, image);
    } catch (const std::exception& e) {
        std::cerr << "Error loading program image: " << e.what() << "\n";
        return runner_exit::LOAD_CONFIG;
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
            return runner_exit::LOAD_CONFIG;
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
                return runner_exit::LOAD_CONFIG;
            }
            std::string data_path = spec.substr(0, at_pos);
            uint32_t addr;
            try {
                addr = static_cast<uint32_t>(
                    std::stoul(spec.substr(at_pos + 1), nullptr, 0));
            } catch (const std::exception&) {
                std::cerr << "Error: invalid address in --data: "
                          << spec.substr(at_pos + 1) << "\n";
                return runner_exit::LOAD_CONFIG;
            }
            try {
                load_data(model, data_path, addr);
            } catch (const std::exception& e) {
                std::cerr << "Error loading data: " << e.what() << "\n";
                return runner_exit::LOAD_CONFIG;
            }
        }
    }

    // A multi-SM workload runs as num_sms SEQUENTIAL SLICES, one per sm_id,
    // over the one persistent external memory — the §6.4/§6.5 launch-boundary
    // model's functional golden. init_kernel() resets the per-SM architectural
    // state (register file, TMEM, SMEM, warp masks) between slices exactly as
    // it does between chained launches, while FlatMemory persists; for kernels
    // obeying the multi-SM memory model (outputs disjoint per SM, inputs
    // read-only within the launch), the final image is identical to the
    // concurrent machine's. At the default num_sms = 1 this is one plain run.
    const uint32_t num_sms = config.num_sms;

    if (config.functional_only) {
        for (uint32_t sm = 0; sm < num_sms; ++sm) {
            config.sm_id = sm;
            if (num_sms > 1) {
                std::cout << "=== SM slice " << sm << " of " << num_sms << " ===\n";
            }
            model.init_kernel(config);
            const int result = run_functional_only(model, config, max_cycles);
            if (result != runner_exit::CLEAN) return result;
        }
        if (!write_memory_dumps(memory_dumps, byte_reader)) {
            return runner_exit::LOAD_CONFIG;
        }
        return runner_exit::CLEAN;
    }

    // Timing model execution: a fresh TimingModel and Stats per slice (the
    // launch-sequencer convention). Boundary-trace paths name one file, so a
    // multi-SM traced run keeps the LAST slice's capture.
    for (uint32_t sm = 0; sm < num_sms; ++sm) {
        config.sm_id = sm;
        if (num_sms > 1) {
            std::cout << "=== SM slice " << sm << " of " << num_sms << " ===\n";
        }
        model.init_kernel(config);
        Stats stats;
        TimingTraceOptions trace_options;
        trace_options.output_path = trace_file_path;
        trace_options.tensor_boundary_path = tensor_boundary_trace_path;
        trace_options.memory_boundary_path = memory_boundary_trace_path;
        trace_options.copy_boundary_path = copy_boundary_trace_path;
        trace_options.issue_boundary_path = issue_boundary_trace_path;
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

        if (model.is_panicked()) {
            // Timing path now emits the same PANIC diagnostic the functional path
            // does (defect D8b), flagging a drain-timeout if the drain hit
            // MAX_DRAIN_CYCLES without quiescing (defect D9 — the stat is set by
            // PanicController::commit()).
            print_panic_diagnostic(model, stats.panic_drain_timeout);
            return runner_exit::PANIC;
        }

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
            return runner_exit::TIMEOUT;
        }
    }  // per-sm_id slice

    if (!write_memory_dumps(memory_dumps, byte_reader)) {
        return runner_exit::LOAD_CONFIG;
    }

    return runner_exit::CLEAN;
}

} // namespace gpu_sim
