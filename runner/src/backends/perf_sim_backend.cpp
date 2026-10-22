#include "runner/backends/perf_sim_backend.h"
#include "runner/exit_codes.h"
#include "runner/memory_dump.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/timing/hbm_f2.h"
#include "gpu_sim/timing/mem_port_link.h"
#include "gpu_sim/timing/multi_sm_machine.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/timing_trace.h"
#include "gpu_sim/stats.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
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

// The per-warp lane-0 register dump both result paths print at the end of a
// run. The header text differs between them ("Warp N registers (lane 0)" on
// the functional path, "Warp N (lane 0)" on the timing path) and each is a
// stable output surface, so the infix is a parameter rather than a second
// copy of the loop.
void print_warp_registers(const FunctionalModel& model, uint32_t num_warps,
                          const char* header_infix) {
    for (uint32_t w = 0; w < num_warps; ++w) {
        std::cout << "Warp " << w << header_infix << " (lane 0):\n";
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

// One SM's whole persistent state on the timing path: private architectural
// state and timing state, over the shared external memory the FunctionalModel
// was constructed with. In a multi-SM machine the SM's external-memory port
// (its splitter over its channel backends) is built here so the lockstep
// driver can read the seam; it is declared before the timing model that
// borrows it so it outlives it.
struct TimingSmContext {
    SimConfig config;
    std::unique_ptr<FunctionalModel> model;
    Stats stats;
    std::unique_ptr<ExternalMemoryInterface> memory;
    std::unique_ptr<TimingModel> timing;
};

} // namespace

void PerfSimBackend::load_image(FunctionalModel& model,
                                const ProgramImage& image) {
    load_image_into_model(model, image);
}

PerfSimBackend::FunctionalStatus PerfSimBackend::run_functional_slice(
    FunctionalModel& model, const SimConfig& config, uint64_t max_cycles,
    FunctionalSmState& state) {
    if (!state.started) {
        for (uint32_t w = 0; w < config.num_warps; ++w) {
            state.pcs[w] = config.start_pc;
        }
        state.started = true;
    }

    while (true) {
        bool any_active = false;
        bool any_runnable = false;
        for (uint32_t w = 0; w < config.num_warps; ++w) {
            if (!model.is_warp_active(w)) continue;
            any_active = true;
            // A warp parked at a grid barrier executes nothing further until
            // the machine releases it — the functional-only mirror of the
            // scheduler's park gate.
            if (state.gbar_parked[w]) continue;
            any_runnable = true;

            TraceEvent evt = model.execute(w, state.pcs[w]);
            ++state.total_instructions;

            // Per-instruction panic precision (contract §5, defect D5). Check
            // immediately after THIS warp's execute() so no other warp executes
            // after a fault, and the faulting warp's own PC is NOT advanced
            // below (its committed state stays at PANIC_PC). This covers every
            // fault source uniformly — EBREAK (r31 cause), illegal instruction
            // (0x2), the divergence faults (0x3-0x6), and the memory / runaway-
            // fetch faults (0x7 / 0x8) — matching the timing backend's
            // (halts?, warp, pc, cause) outcome.
            if (model.is_panicked()) {
                return FunctionalStatus::Panicked;
            }

            // GBARRIER is a functional no-op whose whole effect is the park
            // (spec §4.9.1). Its PC advances below like any other fall-through
            // instruction, so the warp resumes after it on release.
            if (evt.decoded.type == InstructionType::GBARRIER) {
                state.gbar_parked[w] = true;
            }

            // Divergence-aware PC advance (spec sec 2.6). A JOIN that pops a DIV
            // entry redirects to the parked taken path; every other outcome
            // (uniform branch, DIVERGE_PUSH continuing at fall-through, SETRPC,
            // JOIN merge) advances via the scalar branch fields or falls through.
            if (evt.div_outcome == DivergenceOutcome::JOIN_SWITCH) {
                state.pcs[w] = evt.div_next_pc;
            } else if (evt.is_branch && evt.branch_taken) {
                state.pcs[w] = evt.branch_target;
            } else {
                state.pcs[w] += 4;
            }
        }

        if (!any_active) return FunctionalStatus::Finished;

        // Every live warp is parked: this SM has reached the grid barrier.
        // There is no pipeline to drain on this path, so readiness is the park
        // alone. At num_sms <= 1 there is no grid to wait for and the SM
        // releases itself, which is what keeps a single-SM kernel using the
        // intrinsic running unchanged.
        if (!any_runnable) {
            if (config.num_sms > 1) {
                return FunctionalStatus::GbarReady;
            }
            state.gbar_parked.fill(false);
        }

        ++state.cycle;
        if (max_cycles > 0 && state.cycle >= max_cycles) {
            std::cerr << "Max cycles reached (" << max_cycles << ")\n";
            return FunctionalStatus::CyclesExhausted;
        }
    }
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

    if (config.start_pc == 0 && image.entry_pc != 0) {
        config.start_pc = image.entry_pc;
    }

    // ONE external memory image for the whole grid. Every SM's FunctionalModel
    // executes over it; all their other architectural state (registers, TMEM,
    // SMEM, instruction memory, lookup table) is private. That is what makes
    // the epoch model expressible at all: a store any SM makes lands in the one
    // image, and a grid barrier is where the other SMs are allowed to see it
    // (spec §4.9.1, §5.4).
    auto shared_memory =
        std::make_shared<FlatMemory>(config.external_memory_size_bytes);
    const MemoryByteReader byte_reader = [shared_memory](uint32_t addr) {
        return shared_memory->read8(addr);
    };

    const uint32_t num_sms = config.num_sms;

    // Bring one SM's private state up: its own model over the shared image,
    // then the program, lookup table and data files. The image's data segments
    // and every --data file land in the shared memory, so each SM after the
    // first rewrites bytes that are already there — idempotent, and it keeps
    // one load path rather than two.
    auto build_model = [&](uint32_t sm_id, SimConfig& sm_config,
                           std::unique_ptr<FunctionalModel>& out) -> int {
        sm_config = config;
        sm_config.sm_id = sm_id;
        out = std::make_unique<FunctionalModel>(sm_config, shared_memory);
        try {
            load_image(*out, image);
        } catch (const std::exception& e) {
            std::cerr << "Error loading program image: " << e.what() << "\n";
            return runner_exit::LOAD_CONFIG;
        }
        if (!lookup_table_path.empty()) {
            try {
                load_lookup_table(*out, lookup_table_path);
            } catch (const std::exception& e) {
                std::cerr << "Error loading lookup table: " << e.what() << "\n";
                return runner_exit::LOAD_CONFIG;
            }
        }
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg.substr(0, 7) != "--data=") continue;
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
                load_data(*out, data_path, addr);
            } catch (const std::exception& e) {
                std::cerr << "Error loading data: " << e.what() << "\n";
                return runner_exit::LOAD_CONFIG;
            }
        }
        return runner_exit::CLEAN;
    };

    if (config.functional_only) {
        std::vector<SimConfig> configs(num_sms);
        std::vector<std::unique_ptr<FunctionalModel>> models(num_sms);
        std::vector<FunctionalSmState> states(num_sms);
        std::vector<bool> finished(num_sms, false);
        for (uint32_t sm = 0; sm < num_sms; ++sm) {
            const int status = build_model(sm, configs[sm], models[sm]);
            if (status != runner_exit::CLEAN) return status;
        }

        // Epoch rotation — the memory-image golden. Each pass advances every
        // unfinished SM until it finishes or parks the whole SM at the grid
        // barrier; once no SM can make progress on its own, every ready SM is
        // released together and the next epoch begins. The timing path below
        // does not rotate: it runs the SMs in lockstep. The two agree on the
        // final image by the epoch model's construction, which is what makes
        // this path the functional golden for the concurrent machine.
        bool timed_out = false;
        bool panicked = false;
        uint32_t panicked_sm = 0;
        while (!timed_out && !panicked) {
            bool all_finished = true;
            for (uint32_t sm = 0; sm < num_sms && !panicked; ++sm) {
                if (finished[sm]) continue;
                const FunctionalStatus status = run_functional_slice(
                    *models[sm], configs[sm], max_cycles, states[sm]);
                if (status == FunctionalStatus::Panicked) {
                    // A panic on any SM halts the whole launch (spec §4.8.1).
                    panicked = true;
                    panicked_sm = sm;
                } else if (status == FunctionalStatus::Finished) {
                    finished[sm] = true;
                } else if (status == FunctionalStatus::CyclesExhausted) {
                    timed_out = true;
                } else {
                    all_finished = false;
                }
            }
            if (panicked || timed_out || all_finished) break;
            // Every SM that is not finished is parked and ready, so the grid
            // barrier is satisfied: release them all and rotate again.
            for (uint32_t sm = 0; sm < num_sms; ++sm) {
                if (!finished[sm]) states[sm].gbar_parked.fill(false);
            }
        }

        if (panicked) {
            // Functional backend has no timing drain, so no drain-timeout.
            print_panic_diagnostic(*models[panicked_sm],
                                   /*drain_timed_out=*/false);
            return runner_exit::PANIC;
        }

        for (uint32_t sm = 0; sm < num_sms; ++sm) {
            if (num_sms > 1) {
                std::cout << "=== SM slice " << sm << " of " << num_sms << " ===\n";
            }
            std::cout << "Functional simulation complete: "
                      << states[sm].total_instructions
                      << " instructions executed across " << configs[sm].num_warps
                      << " warps\n\n";
            print_warp_registers(*models[sm], configs[sm].num_warps,
                                 " registers");
        }

        // A panic returned runner_exit::PANIC above, so reaching here means the
        // run either completed or timed out.
        for (uint32_t sm = 0; sm < num_sms; ++sm) {
            for (uint32_t w = 0; w < configs[sm].num_warps; ++w) {
                if (models[sm]->is_warp_active(w)) {
                    std::cerr << "Error: functional simulation did not complete (timeout or hang)\n";
                    return runner_exit::TIMEOUT;
                }
            }
        }

        if (!write_memory_dumps(memory_dumps, byte_reader)) {
            return runner_exit::LOAD_CONFIG;
        }
        return runner_exit::CLEAN;
    }

    // ---- Timing model ------------------------------------------------------
    // One SM runs its TimingModel to completion on its own clock. N SMs run
    // in LOCKSTEP: one machine clock ticks every SM each cycle and the
    // §4.9.1 sync node joins their grid barriers through registered ranks
    // (MultiSmMachine), so a parked SM spends real machine cycles waiting and
    // the machine's cycle count is the launch's wall clock. Each SM's port
    // is built here — its memory link in front of its splitter over its
    // channel backends (spec §6.8) — and handed to its TimingModel, so the
    // driver can read the seam's idle.
    // The functional-only path above keeps the sequential epoch rotation:
    // it is the memory-image golden, and epoch-serialized slices equal the
    // concurrent machine on final memory by the epoch model's construction.
    // Boundary-trace paths name ONE file, so a traced multi-SM run captures
    // SM 0 only.
    std::vector<std::unique_ptr<TimingSmContext>> contexts;
    contexts.reserve(num_sms);
    // The F2 HBM path's fabric is shared by every SM's channels and stepped
    // by the machine once per cycle after every SM; a single SM's splitter
    // builds and steps its own.
    std::shared_ptr<HbmFabric> hbm_fabric;
    if (num_sms > 1 && config.memory_backend == "hbm_f2") {
        try {
            hbm_fabric = std::make_shared<HbmFabric>(config);
        } catch (const std::exception& e) {
            std::cerr << "Config error: " << e.what() << "\n";
            return runner_exit::LOAD_CONFIG;
        }
    }
    for (uint32_t sm = 0; sm < num_sms; ++sm) {
        auto ctx = std::make_unique<TimingSmContext>();
        const int status = build_model(sm, ctx->config, ctx->model);
        if (status != runner_exit::CLEAN) return status;
        TimingTraceOptions trace_options;
        if (sm == 0) {
            trace_options.output_path = trace_file_path;
            trace_options.tensor_boundary_path = tensor_boundary_trace_path;
            trace_options.memory_boundary_path = memory_boundary_trace_path;
            trace_options.copy_boundary_path = copy_boundary_trace_path;
            trace_options.issue_boundary_path = issue_boundary_trace_path;
        }
        if (num_sms > 1) {
            try {
                ctx->memory = make_soc_memory_port(ctx->config, ctx->stats, hbm_fabric);
            } catch (const std::exception& e) {
                std::cerr << "Config error: " << e.what() << "\n";
                return runner_exit::LOAD_CONFIG;
            }
            ctx->timing = std::make_unique<TimingModel>(ctx->config, *ctx->model,
                                                        ctx->stats, ctx->memory.get(),
                                                        trace_options);
        } else {
            ctx->timing = std::make_unique<TimingModel>(ctx->config, *ctx->model,
                                                        ctx->stats, trace_options);
        }
        contexts.push_back(std::move(ctx));
    }

    bool panicked = false;
    uint32_t panicked_sm = 0;
    bool timed_out = false;
    if (num_sms == 1) {
        TimingSmContext& ctx = *contexts[0];
        const TimingModel::RunStatus status = ctx.timing->run(max_cycles);
        if (ctx.model->is_panicked()) {
            panicked = true;
        } else if (status == TimingModel::RunStatus::CyclesExhausted) {
            timed_out = true;
        }
    } else {
        std::vector<MultiSmSlot> slots(num_sms);
        for (uint32_t sm = 0; sm < num_sms; ++sm) {
            slots[sm].timing = contexts[sm]->timing.get();
            slots[sm].model = contexts[sm]->model.get();
            slots[sm].memory = contexts[sm]->memory.get();
            slots[sm].stats = &contexts[sm]->stats;
        }
        MultiSmMachine machine(std::move(slots), config.soc_link_stages,
                               config.effective_sim_threads());
        machine.set_fabric(hbm_fabric.get());
        const auto wall_start = std::chrono::steady_clock::now();
        const MultiSmMachine::Status status = machine.run(max_cycles);
        const double wall_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        if (status == MultiSmMachine::Status::Panicked) {
            // A panic on any SM halts the whole launch (spec §4.8.1); the
            // faulting SM drained alone and the others stopped where they were.
            panicked = true;
            panicked_sm = machine.panicked_sm();
        } else if (status == MultiSmMachine::Status::CyclesExhausted) {
            std::cerr << "Timing model: max cycles reached (" << max_cycles << ")\n";
            timed_out = true;
        }
        // The machine's own count comes first: the launch's wall clock, the
        // number a concurrent multi-SM machine reports. The per-SM reports
        // follow, each SM's cycles being the machine cycle it reached DONE.
        std::cout << "=== Machine: " << num_sms << " SMs in lockstep ===\n";
        // The wall clock per simulated machine cycle is the tick cost of the
        // whole machine — the SMs and, under hbm_f2, the shared fabric's
        // AXI and DRAM ticks — the number a backend's cost is judged by.
        const double wall_us_per_cycle =
            machine.cycle_count() > 0 ? wall_seconds * 1e6 / static_cast<double>(machine.cycle_count())
                                      : 0.0;
        if (json_output) {
            std::cout << "{\n  \"machine_total_cycles\": " << machine.cycle_count()
                      << ",\n  \"num_sms\": " << num_sms
                      << ",\n  \"gbarrier_releases\": " << machine.node().release_count()
                      << ",\n  \"wall_seconds\": " << wall_seconds
                      << ",\n  \"wall_us_per_cycle\": " << wall_us_per_cycle;
            if (hbm_fabric) {
                std::cout << ",\n";
                hbm_fabric->axi().report_json(std::cout);
            }
            std::cout << "\n}\n";
        } else {
            std::cout << "Total cycles:              " << machine.cycle_count() << "\n";
            std::cout << "Grid-barrier releases:     " << machine.node().release_count() << "\n";
            std::cout << "Wall time:                 " << wall_seconds << " s ("
                      << wall_us_per_cycle << " us/cycle)\n";
            if (hbm_fabric) hbm_fabric->axi().report(std::cout);
            std::cout << "\n";
        }
    }

    for (uint32_t sm = 0; sm < num_sms; ++sm) {
        TimingSmContext& ctx = *contexts[sm];
        if (num_sms > 1) {
            std::cout << "=== SM " << sm << " of " << num_sms << " ===\n";
        }
        if (json_output) {
            ctx.stats.report_json(std::cout, ctx.config.num_warps);
        } else {
            ctx.stats.report(std::cout, ctx.config.num_warps);
            std::cout << "\n--- Final Register State ---\n";
            print_warp_registers(*ctx.model, ctx.config.num_warps, "");
        }
    }

    if (panicked) {
        // The timing path emits the same PANIC diagnostic the functional
        // path does, flagging a drain-timeout when the drain hit
        // MAX_DRAIN_CYCLES without quiescing (the stat is set by
        // PanicController::commit()).
        print_panic_diagnostic(*contexts[panicked_sm]->model,
                               contexts[panicked_sm]->stats.panic_drain_timeout);
        return runner_exit::PANIC;
    }

    // Anything short of every warp of every SM retired is a timeout or a hang —
    // including the deadlock a mismatched grid-barrier sequence produces, which
    // is a program error the spec surfaces exactly this way.
    for (uint32_t sm = 0; sm < num_sms; ++sm) {
        for (uint32_t w = 0; w < contexts[sm]->config.num_warps; ++w) {
            if (contexts[sm]->model->is_warp_active(w)) {
                std::cerr << "Error: simulation did not complete (timeout or hang)\n";
                return runner_exit::TIMEOUT;
            }
        }
    }

    if (!write_memory_dumps(memory_dumps, byte_reader)) {
        return runner_exit::LOAD_CONFIG;
    }

    return runner_exit::CLEAN;
}

} // namespace gpu_sim
