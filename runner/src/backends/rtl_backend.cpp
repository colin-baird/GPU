#include "runner/backends/rtl_backend.h"

#include "rtl_backend_common.h"
#include "runner/exit_codes.h"
#include "runner/memory_dump.h"
#include "sm_top_harness.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace gpu_sim {

namespace {

using rtl_harness::RunStatus;
using rtl_harness::SmTopHarness;

// The lane every register dump reports, matching the perf_sim backend's.
constexpr uint32_t kDumpLane = 0;

// The final register state in the perf_sim backend's exact text, nonzero registers
// only: tests/riscv-isa/run_tests.sh scrapes `x3` from it with one regex for both.
void print_register_state(const SmTopHarness& machine, uint32_t num_warps) {
    std::cout << "\n--- Final Register State ---\n";
    for (uint32_t w = 0; w < num_warps; ++w) {
        std::cout << "Warp " << w << " (lane 0):\n";
        for (uint32_t r = 0; r < SmTopHarness::kNumRegs; ++r) {
            // x0 is hardwired zero (§2.1) and its register-file row is never
            // written (§7), so reading it would report RAM power-up state.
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

// The perf_sim backend's `PANIC: warp= pc= cause=` line and register dump. The
// panic record carries a PC only for a divergence-stack fault: the issue-side
// fault face has no PANIC_PC pin (§6.1).
void print_panic_diagnostic(const SmTopHarness& machine) {
    const rtl_harness::PanicRecord& record = machine.panic();
    const uint32_t warp = record.warp;
    // Without a PC in the record, the halted warp's next-fetch address is printed
    // as `next_fetch_pc` with `pc_approx=1`: under sequential prefetch it can run
    // ahead of the faulting instruction.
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

// dispatch_pkg::exec_unit_e as a trace label.
const char* unit_name(uint32_t unit) {
    switch (unit) {
        case 0: return "alu";
        case 1: return "mul";
        case 2: return "div";
        case 3: return "ldst";
        case 4: return "sfu";
        case 5: return "sys";
        case 6: return "tensor";
        case 7: return "copy";
        default: return "?";
    }
}

// The `--trace` line, one per cycle on stderr from the launch pulse: the RTL peer of
// TimingModel::trace_cycle(). Format and tokens: trace_and_perf_counters.md §2.4.
void trace_cycle(const SmTopHarness& machine, uint64_t launch_cycle) {
    const Vsm_top& dut = machine.dut();
    std::cerr << "cycle=" << std::setw(6) << (machine.cycles() - launch_cycle);
    std::cerr << " issue=";
    bool any = false;
    for (uint32_t w = 0; w < SmTopHarness::kNumWarps; ++w) {
        if ((dut.hd_pop >> w) & 1u) {
            std::cerr << (any ? ",W" : "W") << w;
            any = true;
        }
    }
    if (!any) std::cerr << "--";
    if (dut.dp_valid_q) {
        // dispatch_pkg::dispatch_bundle_t, packed MSB-first:
        // {warp[3], pc[32], unit[3], op[10], has_rd, rd[5], rs1[5], rs2[5],
        //  imm[32], active_mask[32]} = 128 bits, read as four 32-bit words
        // with word 0 the least significant.
        const uint32_t w2 = dut.dp_bundle_q[2];
        const uint32_t w3 = dut.dp_bundle_q[3];
        const uint32_t rd = (w2 >> 10) & 0x1Fu;
        const bool has_rd = ((w2 >> 15) & 1u) != 0;
        const uint32_t unit = (w2 >> 26) & 0x7u;
        const uint32_t pc = (w2 >> 29) | (w3 << 3);
        const uint32_t warp = (w3 >> 29) & 0x7u;
        std::cerr << " dispatch=W" << warp << ":" << unit_name(unit);
        if (has_rd) std::cerr << ":x" << rd;
        std::cerr << ":pc=0x" << std::hex << pc << std::dec;
    } else {
        std::cerr << " dispatch=--";
    }
    if (dut.cmt_valid_q) {
        std::cerr << " wb=W" << static_cast<uint32_t>(dut.cmt_warp_q) << ":x"
                  << static_cast<uint32_t>(dut.cmt_dest_q);
    } else {
        std::cerr << " wb=--";
    }
    // The Avalon port's command this cycle (spec §5.6.1): a read command or one
    // beat of a write burst standing at the port.
    std::cerr << " avl=" << (dut.avl_write ? "W" : dut.avl_read ? "R" : "-");
    std::cerr << "\n";
}

// `SmTopHarness::run()` with the trace line after every step — the same
// termination tests in the same order, so a traced run ends on the same cycle
// as an untraced one.
RunStatus run_traced(SmTopHarness& machine, uint64_t max_cycles,
                     uint64_t launch_cycle) {
    for (uint64_t i = 0; i < max_cycles; i++) {
        if (machine.panic().valid) return RunStatus::Panicked;
        if (machine.drained()) return RunStatus::Completed;
        machine.step();
        trace_cycle(machine, launch_cycle);
    }
    if (machine.panic().valid) return RunStatus::Panicked;
    return machine.drained() ? RunStatus::Completed : RunStatus::Timeout;
}

} // namespace

int RtlBackend::run(const ProgramImage& image, SimConfig& config,
                    int argc, char* argv[]) {
    rtl_backend::RtlRunOptions options;
    std::string issue_boundary_trace_path;
    // `--rtl-mem-delay` (rtl_backend::parse_rtl_mem_delay); 0 = derive.
    int mem_delay_override = 0;
    const auto extra_flag = [&](const std::string& arg) {
        if (arg.substr(0, 23) == "--issue-boundary-trace=") {
            // The perf_sim backend's flag and record format
            // (trace_and_perf_counters.md §4.8), compared by tools/issue_stream_diff.py.
            issue_boundary_trace_path = arg.substr(23);
            return true;
        }
        return rtl_backend::parse_rtl_mem_delay(arg, mem_delay_override);
    };
    if (!rtl_backend::parse_rtl_run_options(argc, argv, config, options, extra_flag)) {
        return runner_exit::LOAD_CONFIG;
    }

    if (const int refused = rtl_backend::refuse_elaboration_mismatch<SmTopHarness>(config)) {
        return refused;
    }
    // This machine is one SM (its sm_id/num_sms straps are tied 0 and 1), so a
    // multi-SM config is refused toward rtl_soc.
    if (config.num_sms != 1) {
        std::cerr << "Error: --num-sms=" << config.num_sms
                  << " with the single-SM rtl backend (use --backend=rtl_soc)\n";
        return runner_exit::LOAD_CONFIG;
    }
    // §6.2's CTRL.START names an arbitrary warp set; the runner's --num-warps
    // is a COUNT, so it maps to the contiguous low warps — the same set the
    // perf_sim backend runs.
    const uint32_t warp_mask = (config.num_warps >= 32)
                                   ? 0xFFFFFFFFu
                                   : ((1u << config.num_warps) - 1u);

    // The harness's Avalon slave in fixed mode, its delay derived from the simulator's
    // external-memory latency by rtl_tb::sm_fixed_delay_for_sim_latency so the memory
    // cost matches; `--memory-backend=dramsim3` puts DRAMSim3 behind the port instead.
    const int fixed_delay =
        mem_delay_override > 0
            ? mem_delay_override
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
    SmTopHarness machine(memory_model);
#else
    if (config.memory_backend == "dramsim3") {
        std::cerr << "--memory-backend=dramsim3 with the rtl backend: built "
                     "without DRAMSim3\n";
        return runner_exit::LOAD_CONFIG;
    }
    SmTopHarness machine(fixed_delay);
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

    std::array<uint32_t, SmTopHarness::kNumArgs> args{};
    for (uint32_t a = 0; a < SmTopHarness::kNumArgs; ++a) {
        args[a] = config.kernel_args[a];
    }
    machine.preload_args(warp_mask, args);
    if (!issue_boundary_trace_path.empty()) {
        machine.set_issue_boundary_trace(issue_boundary_trace_path);
    }

    // §6.2 step 4. The harness counts from construction, so the reported count is
    // taken from the launch pulse, excluding the host load sequence. How it compares
    // with the timing model's count is SmTopHarness's contract
    // (rtl/harness/sm_top/sm_top_harness.h).
    const uint64_t launch_cycle = machine.cycles();
    machine.launch(config.start_pc, warp_mask);
    if (config.trace_enabled) trace_cycle(machine, launch_cycle);
    const RunStatus status = config.trace_enabled
                                 ? run_traced(machine, options.max_cycles, launch_cycle)
                                 : machine.run(options.max_cycles);

    // `Total cycles:` is the count from the launch pulse, §6.5's settle window
    // included. `Kernel cycles (launch to quiet):` takes the window off, ending on
    // the last busy cycle: the number to put beside the timing model's.
    std::cout << "Total cycles:              "
              << (machine.cycles() - launch_cycle) << "\n";
    if (status == RunStatus::Completed) {
        std::cout << "Kernel cycles (launch to quiet): "
                  << (machine.cycles() - launch_cycle - SmTopHarness::kSettleCycles)
                  << "\n";
    }

    // The register state is printed on a timeout and on completion alike.
    return rtl_backend::finish_run(
        machine, status, options.memory_dumps, [&] { print_panic_diagnostic(machine); },
        [&] { print_register_state(machine, config.num_warps); });
}

} // namespace gpu_sim
