// ============================================================================
// launch_sequencer.h — host-side sequencer for running a list of kernel
// launches against ONE persistent FunctionalModel/FlatMemory.
//
// At config.num_sms > 1 the same model is SM 0 of a lockstep multi-SM machine
// (run_multi_sm_launch): peer models over its memory image, one TimingModel
// and soc memory port per SM, the shared HBM fabric under hbm_f2.
//
// The GPT-2 prefill bring-up is host-driven multi-launch: a C++ host loop
// re-launches kernels per layer/stage and the activations round-trip through
// external memory. This header packages that loop. FlatMemory (external DRAM)
// persists across launches — that is the whole point — while each launch gets a
// fresh TimingModel and fresh Stats so per-launch cycles/counters stay
// separable.
//
// What init_kernel() DOES reset on every launch (so callers do not have to):
//   * the register file (re-seeded with this launch's kernel_args),
//   * the per-warp active mask + armed-rpc + divergence stacks,
//   * the per-warp TMEM base and copy shape registers.
// What it does NOT touch — the state spec sec 6.6 carries across a launch:
//   * FlatMemory (external DRAM),
//   * Tensor Memory (TMEM): zeroed only when the model is built or reset(),
//     so a launch sees the previous launch's rows, as on hardware,
//   * SharedMemory (the scratchpad): poisoned when the model is built or
//     reset(), then carried launch to launch; its contents are undefined to
//     a kernel that did not write them this launch.
// The persistent model is therefore the multi-launch relaunch the hardware
// performs: a kernel that leans on zeroed TMEM or scratchpad at launch fails
// here as it would on the device. The L1 data cache lives in the TimingModel,
// so a fresh TimingModel per launch starts the cache cold (sec 6.8's launch
// boundary); because the cache is write-through, resident FlatMemory is
// already coherent with anything a prior launch stored.
//
// Header-only, C++17.
// ============================================================================
#pragma once

#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/hbm_f2.h"
#include "gpu_sim/timing/mem_port_link.h"
#include "gpu_sim/timing/multi_sm_machine.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/timing_trace.h"

#include "copy_boundary_capture.h"
#include "issue_boundary_capture.h"
#include "memory_boundary_capture.h"
#include "tensor_boundary_capture.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu_sim {

// One kernel launch: which ELF to run, the six kernel arguments seeded into
// x1..x6 of every lane, and the per-launch cycle budget.
struct LaunchStep {
    std::string elf_path;
    std::array<uint32_t, 6> kernel_args{};
    uint64_t max_cycles = 5'000'000;
};

// Outcome of a single launch. `completed` is true iff every resident warp went
// inactive within max_cycles; `panicked` reflects an ebreak (gpu_panic). The
// per-launch Stats and cycle count are captured for aggregation by the caller.
struct LaunchResult {
    bool completed = false;
    bool panicked = false;
    // The runner's whole count for the launch. On the simulator that is the
    // timing model's cycle_count(); on the Verilated SM it is the harness's
    // count from the launch pulse INCLUDING §6.5's settle window; on the CL
    // core it is the hardware's own launch-to-DONE count.
    uint64_t cycles = 0;
    // The launch-to-quiet count: `cycles` with any completion-detection
    // window taken off, so it is the field to put beside the simulator's
    // `cycles` (they are the same number on the simulator itself). Equal to
    // `cycles` wherever the runner has no such window.
    uint64_t kernel_cycles = 0;
    Stats stats;

    // A launch "succeeded" iff it drained without panicking.
    bool ok() const { return completed && !panicked; }
};

// The signature every launch runner presents, including run_launch itself.
using LaunchRunnerFn = LaunchResult (*)(FunctionalModel&, SimConfig&,
                                        const LaunchStep&,
                                        const TimingTraceOptions&);

// Process-global launch-runner override. When set, run_launch() forwards every
// launch to it instead of executing on the simulator — the seam that lets a
// host-driven multi-launch chain run its kernels on another machine (the
// Verilated RTL SM, via tests/common/rtl_launch_runner.h) without any chain
// code knowing. Null (the default) is the simulator path.
//
// An override MUST NOT call run_launch(): the forward is unconditional, so
// that would recurse without bound.
inline LaunchRunnerFn& launch_runner_override() {
    static LaunchRunnerFn fn = nullptr;
    return fn;
}

// Optional per-launch cycle line (stderr, machine-parsable): set
// GPU_SIM_LAUNCH_DUMP=1 to emit one line per launch naming the ELF, the cycle
// count, the launch-to-quiet count and the verdict. Every launch runner emits
// the SAME line, so two runs of one chain on two machines correlate launch for
// launch; `kernel_cycles` is the column to diff across machines.
inline void dump_launch_line(const std::string& elf_path, const LaunchResult& result) {
    const char* dump = std::getenv("GPU_SIM_LAUNCH_DUMP");
    if (dump == nullptr || dump[0] != '1') return;
    const char* status = result.panicked ? "panic"
                       : result.completed ? "ok"
                                          : "timeout";
    std::fprintf(stderr, "LAUNCH %s cycles=%llu kernel_cycles=%llu status=%s\n",
                 elf_path.c_str(),
                 static_cast<unsigned long long>(result.cycles),
                 static_cast<unsigned long long>(result.kernel_cycles), status);
}

// The peer SMs of a multi-SM chain (spec §6.8), keyed by the chain's own
// model, which is SM 0. Each peer is a FunctionalModel over SM 0's external
// memory image with private registers, TMEM, scratchpad, instruction memory
// and lookup table, built on the first multi-SM launch and kept for the
// model's whole chain — so TMEM and the scratchpad persist launch to launch on
// every SM, as §6.6 says they do on the device. The bench's model must
// outlive its chain (the map holds the peers, not SM 0).
inline std::map<const FunctionalModel*, std::vector<std::unique_ptr<FunctionalModel>>>&
multi_sm_peers() {
    static std::map<const FunctionalModel*, std::vector<std::unique_ptr<FunctionalModel>>> peers;
    return peers;
}

// Fold SM `from`'s counters into a multi-SM launch's result: the additive
// counters the GPT-2 chain reports (instructions, tensor / barrier /
// divergence activity, MUL and SFU busy cycles), summed over the grid.
// Everything else in the result's Stats stays SM 0's own.
inline void fold_peer_stats(Stats& into, const Stats& from) {
    into.total_instructions_issued += from.total_instructions_issued;
    into.tensor_tile_cycles += from.tensor_tile_cycles;
    into.twait_stall_cycles += from.twait_stall_cycles;
    into.barrier_arrivals += from.barrier_arrivals;
    into.divergent_branches += from.divergent_branches;
    into.mul_stats.busy_cycles += from.mul_stats.busy_cycles;
    into.sfu_stats.busy_cycles += from.sfu_stats.busy_cycles;
}

// ONE launch on the lockstep multi-SM machine (config.num_sms > 1): SM 0 is
// `model`, SMs 1..N-1 its peers (multi_sm_peers()). Every SM runs the same
// ELF with the same six arguments — the CSR block broadcasts one launch — and
// tells itself apart only by its sm_id strap (§6.4). Each SM gets a fresh
// TimingModel behind its own soc memory port (the memory link and the port
// splitter, spec §6.8), and under hbm_f2 every port drives one shared HBM
// fabric, all ticked by MultiSmMachine on one machine clock. The launch's
// cycle count is the machine's: launch pulse to the CSR's DONE join, so a
// multi-SM launch ends with every SM drained and every posted write done,
// and the next launch's L1 invalidate (a fresh TimingModel) makes this
// launch's stores visible to every SM — the launch boundary is the chain's
// grid-wide barrier.
inline void run_multi_sm_launch(FunctionalModel& model, SimConfig& config,
                                const LaunchStep& step,
                                const TimingTraceOptions& launch_trace,
                                LaunchResult& result) {
    const uint32_t n = config.num_sms;
    auto& peers = multi_sm_peers()[&model];
    while (peers.size() + 1u < n) {
        SimConfig peer_config = config;
        peer_config.sm_id = static_cast<uint32_t>(peers.size() + 1u);
        peers.push_back(std::make_unique<FunctionalModel>(peer_config, model.memory_handle()));
    }
    std::vector<FunctionalModel*> sms{&model};
    for (uint32_t s = 1; s < n; ++s) {
        FunctionalModel& peer = *peers[s - 1u];
        // The map is keyed by address: a chain whose model reuses a dead
        // model's address must not inherit peers bound to the old image.
        if (peer.memory_handle() != model.memory_handle()) {
            throw std::logic_error(
                "run_multi_sm_launch: peer SMs are bound to another model's memory image");
        }
        // The broadcast program and the host-loaded tables: SM 0's copies are
        // current (the program was just loaded into it), so each peer takes
        // them verbatim rather than re-parsing the ELF.
        peer.instruction_memory() = model.instruction_memory();
        peer.lookup_table() = model.lookup_table();
        sms.push_back(&peer);
    }

    struct SmContext {
        SimConfig config;
        Stats stats;
        std::unique_ptr<ExternalMemoryInterface> memory;
        std::unique_ptr<TimingModel> timing;
    };
    std::shared_ptr<HbmFabric> fabric;
    if (config.memory_backend == "hbm_f2") fabric = std::make_shared<HbmFabric>(config);
    std::vector<std::unique_ptr<SmContext>> contexts;
    std::vector<MultiSmSlot> slots;
    for (uint32_t s = 0; s < n; ++s) {
        auto ctx = std::make_unique<SmContext>();
        ctx->config = config;
        ctx->config.sm_id = s;
        sms[s]->init_kernel(ctx->config);
        ctx->memory = make_soc_memory_port(ctx->config, ctx->stats, fabric);
        // Boundary traces name one file each, so SM 0 alone is traced.
        ctx->timing = std::make_unique<TimingModel>(
            ctx->config, *sms[s], ctx->stats, ctx->memory.get(),
            s == 0 ? launch_trace : TimingTraceOptions{});
        slots.push_back({ctx->timing.get(), sms[s], ctx->memory.get(), &ctx->stats});
        contexts.push_back(std::move(ctx));
    }
    MultiSmMachine machine(std::move(slots), config.soc_link_stages,
                           config.effective_sim_threads());
    machine.set_fabric(fabric.get());
    machine.run(step.max_cycles);
    result.cycles = machine.cycle_count();
    result.kernel_cycles = result.cycles;

    result.completed = true;
    result.panicked = false;
    for (uint32_t s = 0; s < n; ++s) {
        for (uint32_t warp = 0; warp < config.num_warps; ++warp) {
            if (sms[s]->is_warp_active(warp)) result.completed = false;
        }
        result.panicked = result.panicked || sms[s]->is_panicked();
    }
    result.stats = contexts[0]->stats;
    for (uint32_t s = 1; s < n; ++s) fold_peer_stats(result.stats, contexts[s]->stats);
}

// Runs ONE launch against a persistent model. Mutates `config` in place
// (start_pc from the loaded ELF, kernel_args from the step) — the caller's
// SimConfig carries all the non-per-launch fields (num_warps, num_sms,
// backend, memory size, latencies) and is reused across the whole sequence.
// config.num_sms > 1 runs the launch on the lockstep multi-SM machine
// (run_multi_sm_launch); its result's Stats are SM 0's with the chain-level
// counters summed over every SM (fold_peer_stats).
inline LaunchResult run_launch(FunctionalModel& model, SimConfig& config,
                               const LaunchStep& step,
                               const TimingTraceOptions& trace_options = {}) {
    if (LaunchRunnerFn runner = launch_runner_override(); runner != nullptr) {
        return runner(model, config, step, trace_options);
    }
    // load_program returns the ELF entry point; init_kernel then re-seeds the
    // register file and clears per-launch state (see the header comment) while
    // FlatMemory, TMEM and the scratchpad are left untouched.
    config.start_pc = load_program(model, step.elf_path);
    config.kernel_args = step.kernel_args;
    config.validate();

    LaunchResult result;
    // Fresh TimingModel + fresh Stats (result.stats) so this launch's cycle
    // count and counters are independent of its neighbours.
    // The TENSOR, MEMORY, COPY, and ISSUE boundary captures, when the
    // environment enables them, each need a distinct file per launch for the
    // same reason (tensor_boundary_capture.h, memory_boundary_capture.h,
    // copy_boundary_capture.h, issue_boundary_capture.h).
    TimingTraceOptions launch_trace = trace_options;
    apply_tensor_boundary_capture(launch_trace);
    apply_memory_boundary_capture(launch_trace);
    apply_copy_boundary_capture(launch_trace);
    apply_issue_boundary_capture(launch_trace);
    if (config.num_sms > 1) {
        run_multi_sm_launch(model, config, step, launch_trace, result);
    } else {
        model.init_kernel(config);
        TimingModel timing(config, model, result.stats, launch_trace);
        timing.run(step.max_cycles);
        result.cycles = timing.cycle_count();
        result.kernel_cycles = result.cycles;

        result.completed = true;
        for (uint32_t warp = 0; warp < config.num_warps; ++warp) {
            if (model.is_warp_active(warp)) {
                result.completed = false;
                break;
            }
        }
        result.panicked = model.is_panicked();
    }

    // Optional per-launch SMEM access-pattern dump (stderr, machine-parsable):
    // set GPU_SIM_SMEM_PATTERN_DUMP=1 to emit one line per launch with the
    // Stats::SmemAccessPattern histograms, for aggregation across a
    // multi-launch chain whose harness does not otherwise print Stats.
    if (const char* dump = std::getenv("GPU_SIM_SMEM_PATTERN_DUMP");
        dump != nullptr && dump[0] == '1') {
        std::fprintf(stderr, "SMEM_PATTERN %s loads", step.elf_path.c_str());
        for (uint64_t c : result.stats.shared_mem_pattern_loads) {
            std::fprintf(stderr, " %llu", static_cast<unsigned long long>(c));
        }
        std::fprintf(stderr, " stores");
        for (uint64_t c : result.stats.shared_mem_pattern_stores) {
            std::fprintf(stderr, " %llu", static_cast<unsigned long long>(c));
        }
        std::fprintf(stderr, "\n");
    }

    // Optional per-launch scratchpad-path dump (stderr, machine-parsable): set
    // GPU_SIM_SMEM_DUMP=1 to emit one line per launch with the writeback
    // freeze, SHLD reservation, shared-store RAW gate and barrier-release
    // counters (spec sec 4.3 / 4.7 / 4.9 / 5.7), for attributing a chain's
    // scratchpad timing per kernel without the harness printing full Stats.
    if (const char* dump = std::getenv("GPU_SIM_SMEM_DUMP");
        dump != nullptr && dump[0] == '1') {
        const Stats& s = result.stats;
        std::fprintf(stderr,
                     "SMEM %s cycles=%llu frozen=%llu preempt=%llu smem_preempt=%llu "
                     "reserved=%llu hits=%llu early=%llu late=%llu deferral=%llu "
                     "store_drain=%llu barrier_hold=%llu barrier_releases=%llu\n",
                     step.elf_path.c_str(),
                     static_cast<unsigned long long>(result.cycles),
                     static_cast<unsigned long long>(s.writeback_frozen_cycles),
                     static_cast<unsigned long long>(s.fixed_writeback_preempted_cycles),
                     static_cast<unsigned long long>(s.smem_writeback_preempt_cycles),
                     static_cast<unsigned long long>(s.smem_wb_reserved),
                     static_cast<unsigned long long>(s.smem_wb_reserved_hits),
                     static_cast<unsigned long long>(s.smem_wb_reserved_early),
                     static_cast<unsigned long long>(s.smem_wb_reserved_late),
                     static_cast<unsigned long long>(s.smem_wb_reserve_deferral_cycles),
                     static_cast<unsigned long long>(s.smem_store_drain_stall_cycles),
                     static_cast<unsigned long long>(s.barrier_smem_drain_hold_cycles),
                     static_cast<unsigned long long>(s.barrier_releases));
    }

    // Optional per-launch instruction-mix dump (stderr, machine-parsable): set
    // GPU_SIM_MIX_DUMP=1 to emit one line per launch carrying the issue-time
    // mix histograms, so a multi-launch chain can be attributed per kernel
    // without the harness printing full Stats. Zero bins are omitted; the
    // printed type bins sum to `issued`.
    if (const char* dump = std::getenv("GPU_SIM_MIX_DUMP");
        dump != nullptr && dump[0] == '1') {
        const Stats& s = result.stats;
        uint64_t sum_warp_stall_scoreboard = 0, sum_warp_stall_unit_busy = 0;
        uint64_t sum_warp_buffer_empty = 0, sum_warp_stall_barrier = 0;
        for (uint32_t w = 0; w < config.num_warps; ++w) {
            sum_warp_stall_scoreboard += s.warp_stall_scoreboard[w];
            sum_warp_stall_unit_busy += s.warp_stall_unit_busy[w];
            sum_warp_buffer_empty += s.warp_stall_buffer_empty[w];
            sum_warp_stall_barrier += s.warp_stall_barrier[w];
        }
        std::fprintf(stderr,
                     "MIX %s cycles=%llu issued=%llu tile_cycles=%llu "
                     "idle=%llu frontend=%llu backend=%llu "
                     "ext_rd=%llu ext_wr=%llu rd_lat=%llu rd_lat_n=%llu "
                     "miss=%llu hit=%llu mshr_stall=%llu copy_wait=%llu "
                     "stage_stall=%llu stage_fetch=%llu twait=%llu cpwait=%llu "
                     "tfifo=%llu sb=%llu ub=%llu be=%llu bar=%llu copy_busy=%llu",
                     step.elf_path.c_str(),
                     static_cast<unsigned long long>(result.cycles),
                     static_cast<unsigned long long>(
                         s.total_instructions_issued),
                     static_cast<unsigned long long>(s.tensor_tile_cycles),
                     static_cast<unsigned long long>(s.scheduler_idle_cycles),
                     static_cast<unsigned long long>(
                         s.scheduler_frontend_stall_cycles),
                     static_cast<unsigned long long>(
                         s.scheduler_stall_backend_cycles),
                     static_cast<unsigned long long>(s.external_memory_reads),
                     static_cast<unsigned long long>(s.external_memory_writes),
                     static_cast<unsigned long long>(
                         s.external_read_latency_total),
                     static_cast<unsigned long long>(
                         s.external_read_latency_count),
                     static_cast<unsigned long long>(s.cache_misses),
                     static_cast<unsigned long long>(s.cache_hits),
                     static_cast<unsigned long long>(s.mshr_stall_cycles),
                     static_cast<unsigned long long>(s.copy_mem_wait_cycles),
                     static_cast<unsigned long long>(
                         s.tensor_stage_start_stall_cycles),
                     static_cast<unsigned long long>(
                         s.tensor_stage_fetch_cycles),
                     static_cast<unsigned long long>(s.twait_stall_cycles),
                     static_cast<unsigned long long>(s.cpwait_stall_cycles),
                     static_cast<unsigned long long>(
                         s.tensor_fifo_full_stall_cycles),
                     static_cast<unsigned long long>(sum_warp_stall_scoreboard),
                     static_cast<unsigned long long>(sum_warp_stall_unit_busy),
                     static_cast<unsigned long long>(sum_warp_buffer_empty),
                     static_cast<unsigned long long>(sum_warp_stall_barrier),
                     static_cast<unsigned long long>(s.copy_engine_busy_cycles));
        // Copy-engine line-buffer occupancy histogram: cih<N>=<cycles>. A
        // buffer counts from its read's issue until its row is written, so
        // this is residency, not outstanding reads. Bin 0 is cycles with no
        // line held at all, the direct read on whether the fetcher runs
        // steadily or in bursts.
        for (size_t b = 0; b < Stats::kCopyInflightHistBins; ++b) {
            if (s.copy_inflight_histogram[b] == 0) continue;
            std::fprintf(stderr, " cih%zu=%llu", b,
                         static_cast<unsigned long long>(
                             s.copy_inflight_histogram[b]));
        }
        auto emit = [](const char* tag, const uint64_t* bins, size_t count) {
            for (size_t i = 0; i < count; ++i) {
                if (bins[i] == 0) continue;
                std::fprintf(stderr, " %s%zu=%llu", tag, i,
                             static_cast<unsigned long long>(bins[i]));
            }
        };
        emit("t", s.issued_by_type.data(), Stats::kNumInstructionTypes);
        emit("r", s.issued_alu_r_ops.data(), Stats::kNumAluOps);
        emit("i", s.issued_alu_i_ops.data(), Stats::kNumAluOps);
        emit("m", s.issued_mem_ops.data(), Stats::kNumMemOps);
        emit("d", s.issued_muldiv_ops.data(), Stats::kNumMulDivOps);
        std::fprintf(stderr, "\n");
    }

    // Optional per-launch memory-system dump (stderr, machine-parsable): set
    // GPU_SIM_MEM_DUMP=1 to emit one line per launch with the L1 hit/miss
    // split, the structural stall counters, and the store-miss-policy
    // counters. Same purpose as the two dumps above — attributing a
    // multi-launch chain whose harness does not print full Stats — for
    // memory-policy A/B work.
    if (const char* dump = std::getenv("GPU_SIM_MEM_DUMP");
        dump != nullptr && dump[0] == '1') {
        const Stats& s = result.stats;
        std::fprintf(stderr,
                     "MEM %s cycles=%llu hit=%llu miss=%llu ld_hit=%llu "
                     "ld_miss=%llu st_hit=%llu st_miss=%llu wa_st_miss=%llu "
                     "rd_screen=%llu port_hold=%llu mshr_stall=%llu "
                     "wb_stall=%llu pin_stall=%llu "
                     "merged_ld=%llu merged_st=%llu gb_stall=%llu "
                     "ext_rd=%llu ext_wr=%llu\n",
                     step.elf_path.c_str(),
                     static_cast<unsigned long long>(result.cycles),
                     static_cast<unsigned long long>(s.cache_hits),
                     static_cast<unsigned long long>(s.cache_misses),
                     static_cast<unsigned long long>(s.load_hits),
                     static_cast<unsigned long long>(s.load_misses),
                     static_cast<unsigned long long>(s.store_hits),
                     static_cast<unsigned long long>(s.store_misses),
                     static_cast<unsigned long long>(s.write_around_store_misses),
                     static_cast<unsigned long long>(s.read_screen_hold_cycles),
                     static_cast<unsigned long long>(s.external_read_order_hold_cycles),
                     static_cast<unsigned long long>(s.mshr_stall_cycles),
                     static_cast<unsigned long long>(s.write_buffer_stall_cycles),
                     static_cast<unsigned long long>(s.line_pin_stall_cycles),
                     static_cast<unsigned long long>(s.mshr_merged_loads),
                     static_cast<unsigned long long>(s.mshr_merged_stores),
                     static_cast<unsigned long long>(s.gather_buffer_stall_cycles),
                     static_cast<unsigned long long>(s.external_memory_reads),
                     static_cast<unsigned long long>(s.external_memory_writes));
    }

    dump_launch_line(step.elf_path, result);
    return result;
}

// Runs a sequence of launches over one persistent model, stopping on the first
// launch that fails to complete or panics. The returned vector holds one
// LaunchResult per launch attempted (shorter than `steps` iff it stopped early);
// inspect the last element to see why it stopped.
inline std::vector<LaunchResult> run_sequence(FunctionalModel& model, SimConfig& config,
                                              const std::vector<LaunchStep>& steps,
                                              const TimingTraceOptions& trace_options = {}) {
    std::vector<LaunchResult> results;
    results.reserve(steps.size());
    for (const LaunchStep& step : steps) {
        results.push_back(run_launch(model, config, step, trace_options));
        if (!results.back().ok()) {
            break;
        }
    }
    return results;
}

} // namespace gpu_sim
