#include "runner/backends/perf_sim_backend.h"
#include "runner/exit_codes.h"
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

// One `--dump-mem=<file>@<addr>:<len>` request: `length` bytes of external
// memory starting at `addr`, written raw (no header, no padding) to `path`
// once the run completes cleanly.
struct MemoryDumpSpec {
    std::string path;
    uint32_t addr = 0;
    uint32_t length = 0;
};

// Parse one unsigned 32-bit numeric field. Accepts decimal and the `0x` hex
// form (std::stoul base 0, matching --data's address parse) and requires the
// WHOLE field to be consumed, so a value such as `0xnotanaddr` is rejected
// instead of silently reading as 0.
bool parse_u32_field(const std::string& text, uint32_t& out) {
    if (text.empty() || text[0] == '-') return false;
    unsigned long value = 0;
    std::size_t consumed = 0;
    try {
        value = std::stoul(text, &consumed, 0);
    } catch (const std::exception&) {
        return false;
    }
    if (consumed != text.size()) return false;
    if (value > 0xFFFFFFFFul) return false;
    out = static_cast<uint32_t>(value);
    return true;
}

// Parse a `--dump-mem` argument value into `spec`. Returns false — after
// printing a diagnostic — on any malformed field, a zero length, or a range
// that leaves external memory. Every spec is parsed BEFORE the run starts, so
// a typo costs no simulation time and can never yield a truncated dump file.
bool parse_memory_dump_spec(const std::string& value, uint32_t memory_size,
                            MemoryDumpSpec& spec) {
    const auto at_pos = value.rfind('@');
    if (at_pos == std::string::npos) {
        std::cerr << "Error: --dump-mem requires format <file>@<addr>:<len>: "
                  << value << "\n";
        return false;
    }
    const auto colon_pos = value.find(':', at_pos + 1);
    if (colon_pos == std::string::npos) {
        std::cerr << "Error: --dump-mem requires format <file>@<addr>:<len>: "
                  << value << "\n";
        return false;
    }
    spec.path = value.substr(0, at_pos);
    if (spec.path.empty()) {
        std::cerr << "Error: --dump-mem has an empty file path: " << value << "\n";
        return false;
    }
    const std::string addr_text = value.substr(at_pos + 1, colon_pos - at_pos - 1);
    const std::string len_text = value.substr(colon_pos + 1);
    if (!parse_u32_field(addr_text, spec.addr)) {
        std::cerr << "Error: invalid address in --dump-mem: " << addr_text << "\n";
        return false;
    }
    if (!parse_u32_field(len_text, spec.length)) {
        std::cerr << "Error: invalid length in --dump-mem: " << len_text << "\n";
        return false;
    }
    if (spec.length == 0) {
        std::cerr << "Error: --dump-mem length must be nonzero: " << value << "\n";
        return false;
    }
    // Range-checked here rather than at write time: an out-of-range request is
    // a config error, never a short or partially written file.
    const uint64_t end = static_cast<uint64_t>(spec.addr) + spec.length;
    if (end > static_cast<uint64_t>(memory_size)) {
        std::cerr << "Error: --dump-mem range [0x" << std::hex << spec.addr
                  << ", 0x" << end << ") exceeds external memory size 0x"
                  << memory_size << std::dec << "\n";
        return false;
    }
    return true;
}

// Write every requested region, in flag order, from the functional model's
// external memory. Called only after a CLEAN outcome: a panicked or timed-out
// run leaves no file behind, so a dump can never be mistaken for the result of
// a run that did not finish.
bool write_memory_dumps(const FunctionalModel& model,
                        const std::vector<MemoryDumpSpec>& dumps) {
    for (const MemoryDumpSpec& spec : dumps) {
        std::ofstream out(spec.path, std::ios::binary | std::ios::trunc);
        if (!out) {
            std::cerr << "Error: cannot open --dump-mem file for writing: "
                      << spec.path << "\n";
            return false;
        }
        for (uint32_t i = 0; i < spec.length; ++i) {
            const char byte =
                static_cast<char>(model.memory().read8(spec.addr + i));
            out.write(&byte, 1);
        }
        out.flush();
        if (!out) {
            std::cerr << "Error: failed writing --dump-mem file: " << spec.path
                      << "\n";
            return false;
        }
    }
    return true;
}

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

    // Initialize kernel with final config
    model.init_kernel(config);

    if (config.functional_only) {
        const int result = run_functional_only(model, config, max_cycles);
        if (result != runner_exit::CLEAN) return result;
        if (!write_memory_dumps(model, memory_dumps)) {
            return runner_exit::LOAD_CONFIG;
        }
        return result;
    }

    // Timing model execution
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

    if (!write_memory_dumps(model, memory_dumps)) {
        return runner_exit::LOAD_CONFIG;
    }

    return runner_exit::CLEAN;
}

} // namespace gpu_sim
