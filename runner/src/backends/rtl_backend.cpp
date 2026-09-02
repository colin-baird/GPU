#include "runner/backends/rtl_backend.h"

#include "runner/exit_codes.h"
#include "runner/memory_dump.h"
#include "sm_top_harness.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace gpu_sim {

namespace {

using rtl_harness::RunStatus;
using rtl_harness::SmTopHarness;

// `SmTopHarness::run()` takes a hard cycle budget rather than the perf_sim
// backend's "0 means unlimited": a Verilated machine that wedges has no
// architectural state to inspect that would end the loop, so an unbounded run
// is an unbounded hang. When the command line names no --max-cycles, this bound
// stands in — large enough that no program the RTL can currently execute
// reaches it, small enough that a wedge is reported in tens of seconds rather
// than never.
constexpr uint64_t kDefaultMaxCycles = 5000000;

// The lane every register dump reports, matching the perf_sim backend's.
constexpr uint32_t kDumpLane = 0;

// Print the final register state in the perf_sim backend's exact text. The
// compliance driver (tests/riscv-isa/run_tests.sh) scrapes `x3` out of these
// lines with a regex written against that backend, so the two must agree
// character for character — including the rule that only nonzero registers
// appear.
void print_register_state(const SmTopHarness& machine, uint32_t num_warps) {
    std::cout << "\n--- Final Register State ---\n";
    for (uint32_t w = 0; w < num_warps; ++w) {
        std::cout << "Warp " << w << " (lane 0):\n";
        for (uint32_t r = 0; r < SmTopHarness::kNumRegs; ++r) {
            // §2.1's x0 is hardwired zero, and §7's bank array never writes its
            // row, so the architectural value is 0 by definition rather than by
            // readback. Reading the row would report a block RAM's power-up
            // state as if it were committed state.
            const uint32_t val =
                (r == 0) ? 0u : machine.read_gpr(w, r, kDumpLane);
            if (val != 0) {
                std::cout << "  x" << r << " = 0x" << std::hex << val
                          << " (" << std::dec << static_cast<int32_t>(val)
                          << ")\n";
            }
        }
    }
}

// The perf_sim backend's `PANIC: warp= pc= cause=` line, byte for byte, so host
// automation parses one diagnostic whichever machine faulted.
//
// CAVEAT ON `pc`. §6.1's PANIC_PC has no pin on the issue-side fault face, so
// the RTL panic record carries a PC only for a divergence-stack fault. For an
// issue-side fault the PC printed is the faulting warp's fetch PC read out at
// halt: the warp is stopped, so it is the best available witness, but it is
// where fetch STOPPED, not necessarily the faulting instruction's address.
void print_panic_diagnostic(const SmTopHarness& machine) {
    const rtl_harness::PanicRecord& record = machine.panic();
    const uint32_t warp = record.warp;
    // Without a PC in the record the next-fetch address is the nearest
    // thing the machine holds: under sequential prefetch it runs ahead of
    // the architectural PC, so it is labelled as what it is.
    const uint32_t pc = record.has_pc ? record.pc : machine.read_next_fetch_pc(warp);
    std::cerr << "PANIC: warp=" << warp << (record.has_pc ? " pc=0x" : " next_fetch_pc=0x") << std::hex << pc
              << " cause=0x" << record.cause << std::dec;
    if (!record.has_pc) {
        std::cerr << " pc_approx=1 (issue-side fault face publishes no PC; "
                     "value is the warp's halted fetch PC)";
    }
    std::cerr << "\n";
    std::cout << "\nPanic warp " << warp << " registers (lane 0):\n";
    for (uint32_t r = 0; r < SmTopHarness::kNumRegs; ++r) {
        const uint32_t val = (r == 0) ? 0u : machine.read_gpr(warp, r, kDumpLane);
        std::cout << "  x" << r << " = 0x" << std::hex << val << std::dec << "\n";
    }
}

// A `--data=<file>@<addr>` host preload. Returns false after printing its own
// diagnostic; the address parse matches the perf_sim backend's (std::stoul
// base 0, so decimal and 0x both work).
bool apply_data_preload(SmTopHarness& machine, const std::string& spec) {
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

} // namespace

int RtlBackend::run(const ProgramImage& image, SimConfig& config,
                    int argc, char* argv[]) {
    std::string lookup_table_path;
    std::string issue_boundary_trace_path;
    uint64_t max_cycles = 0;
    std::vector<MemoryDumpSpec> memory_dumps;

    // --functional-only is ACCEPTED AND IGNORED. There is no functional-only
    // mode here: `sm_top` is one machine, and the thing the flag selects in the
    // perf_sim backend — the functional model without the timing model — has no
    // counterpart in hardware. Ignoring rather than rejecting it is what lets
    // the RISC-V compliance driver, which passes the flag unconditionally, run
    // this backend on the same command line as perf_sim; the flag only ever
    // selected how a program was executed, never what it computes, so the
    // compliance verdict (exit code plus gp) is unaffected.
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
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
        } else if (arg.substr(0, 23) == "--issue-boundary-trace=") {
            // The perf_sim backend's flag, same spelling, same record format
            // (trace_and_perf_counters.md sec 4.8): the harness writes the
            // RTL's issue/writeback schedule so tools/issue_stream_diff.py
            // can compare the two machines record for record.
            issue_boundary_trace_path = arg.substr(23);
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
    if (max_cycles == 0) max_cycles = kDefaultMaxCycles;

    if (config.num_warps == 0 || config.num_warps > SmTopHarness::kNumWarps) {
        std::cerr << "Error: --num-warps=" << config.num_warps
                  << " exceeds the elaborated warp count ("
                  << SmTopHarness::kNumWarps << ")\n";
        return runner_exit::LOAD_CONFIG;
    }
    // The scratchpad is elaborated, not configured (sm_top_harness.h): a
    // config naming another geometry describes a different machine, and a
    // kernel staging map reaching above the DUT's top aliases silently
    // instead of faulting.
    if (config.shared_mem_size_words != SmTopHarness::kSmemWords ||
        config.shared_mem_banks != SmTopHarness::kSmemBanks) {
        std::cerr << "Error: shared_mem_size_words=" << config.shared_mem_size_words
                  << " x shared_mem_banks=" << config.shared_mem_banks
                  << " differs from the elaborated scratchpad ("
                  << SmTopHarness::kSmemWords << " words x "
                  << SmTopHarness::kSmemBanks << " banks)\n";
        return runner_exit::LOAD_CONFIG;
    }
    // §6.2's CTRL.START names an arbitrary warp set; the runner's --num-warps
    // is a COUNT, so it maps to the contiguous low warps — the same set the
    // perf_sim backend runs.
    const uint32_t warp_mask = (config.num_warps >= 32)
                                   ? 0xFFFFFFFFu
                                   : ((1u << config.num_warps) - 1u);

    // The harness's Avalon slave runs in FIXED mode at the simulator's own
    // external-memory latency, so the two memories cost the same nominally.
    // See sm_top_harness.h on why that still does not make cycle counts
    // comparable. `--memory-backend=dramsim3` puts DRAMSim3 behind the Avalon
    // port instead, the same device the timing model's backend models.
#if defined(GPU_SIM_USE_DRAMSIM3)
    rtl_tb::RuntimeMode memory_model;
    memory_model.fixed.delay =
        static_cast<int>(config.external_memory_latency_cycles);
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
    SmTopHarness machine(memory_model);
#else
    if (config.memory_backend == "dramsim3") {
        std::cerr << "--memory-backend=dramsim3 with the rtl backend: built "
                     "without DRAMSim3\n";
        return runner_exit::LOAD_CONFIG;
    }
    SmTopHarness machine(static_cast<int>(config.external_memory_latency_cycles));
#endif

    // §6.2 steps 1-3, in order: image, SFU image, host data, arguments.
    try {
        machine.load_program(image);
    } catch (const std::exception& e) {
        std::cerr << "Error loading program image: " << e.what() << "\n";
        return runner_exit::LOAD_CONFIG;
    }

    if (config.start_pc == 0 && image.entry_pc != 0) {
        config.start_pc = image.entry_pc;
    }

    if (!lookup_table_path.empty()) {
        try {
            machine.load_lookup_table(lookup_table_path);
        } catch (const std::exception& e) {
            std::cerr << "Error loading lookup table: " << e.what() << "\n";
            return runner_exit::LOAD_CONFIG;
        }
    }

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.substr(0, 7) == "--data=") {
            if (!apply_data_preload(machine, arg.substr(7))) {
                return runner_exit::LOAD_CONFIG;
            }
        }
    }

    std::array<uint32_t, SmTopHarness::kNumArgs> args{};
    for (uint32_t a = 0; a < SmTopHarness::kNumArgs; ++a) {
        args[a] = config.kernel_args[a];
    }
    machine.preload_args(warp_mask, args);
    if (!issue_boundary_trace_path.empty()) {
        machine.set_issue_boundary_trace(issue_boundary_trace_path);
    }

    // §6.2 step 4. The harness counts from construction, and everything before
    // this point is the host load sequence — a §4.1 image fill, the §2.3.3 SFU
    // image, the argument preload, §6.6's TMEM zero sweep. On real hardware
    // that work is the CSR/DMA plane's, not the kernel's, so the count reported
    // below is measured FROM the launch pulse. It is still not the timing
    // model's number: see sm_top_harness.h on the structural pipe depth the RTL
    // transport carries and the registered ranks several units ship beyond
    // their sim mirrors.
    const uint64_t launch_cycle = machine.cycles();
    machine.launch(config.start_pc, warp_mask);
    const RunStatus status = machine.run(max_cycles);

    std::cout << "Total cycles:              "
              << (machine.cycles() - launch_cycle) << "\n";

    // A standing-invariant violation means the DUT broke a contract the harness
    // enforces on every edge, so nothing read back afterwards can be trusted —
    // including a "Completed" verdict. Report it and write no dumps.
    if (!machine.invariant_error().empty()) {
        std::cerr << "RTL_INVARIANT: " << machine.invariant_error() << "\n";
        return runner_exit::PANIC;
    }

    if (status == RunStatus::Panicked) {
        print_panic_diagnostic(machine);
        return runner_exit::PANIC;
    }
    if (status == RunStatus::Timeout) {
        print_register_state(machine, config.num_warps);
        std::cerr << "Error: simulation did not complete (timeout or hang)\n";
        return runner_exit::TIMEOUT;
    }

    print_register_state(machine, config.num_warps);

    const MemoryByteReader byte_reader = [&machine](uint32_t addr) {
        return machine.read_mem(addr, 1)[0];
    };
    if (!write_memory_dumps(memory_dumps, byte_reader)) {
        return runner_exit::LOAD_CONFIG;
    }

    return runner_exit::CLEAN;
}

} // namespace gpu_sim
