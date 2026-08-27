// ============================================================================
// rtl_launch_runner.h — the launch_sequencer.h launch runner that executes a
// kernel on the Verilated full-SM RTL (`rtl_harness::SmTopHarness`) instead of
// on the simulator's timing model.
//
// A host-driven multi-launch chain (the GPT-2 prefill/decode flagships) runs a
// long list of kernels over ONE persistent external memory, with host code
// reading and rewriting that memory between launches. Two facts make the RTL a
// drop-in for the simulator's per-launch execution:
//
//   * The simulator gives every launch a fresh TimingModel and clears the
//     register file, TMEM, SMEM and the divergence state (init_kernel), while
//     FlatMemory persists. A FRESH SmTopHarness per launch is exactly that:
//     its instruction image, SFU image, register file and TMEM all start from
//     the prim wrappers' zero power-up state (the one-launch-per-instance rule
//     in sm_top_harness.h), and nothing else survives construction.
//   * The external memory the chain persists is the harness's borrowed
//     BackingStore, which `FlatMemoryStore` below points straight at the
//     model's FlatMemory. Host code between launches therefore reads exactly
//     the bytes the RTL wrote, with no copy step.
//
// Install it with `enable_rtl_launches()`; everything downstream — run_launch,
// run_sequence, and every chain helper built on them — is unchanged.
//
// Header-only, C++17. Compiled only where the `sm_top_harness` target exists
// (Verilator is never a hard dependency of this repository).
// ============================================================================
#pragma once

#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/memory.h"

#include "launch_sequencer.h"
#include "sm_top_harness.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace gpu_sim {

// The harness's external memory, backed by the model's FlatMemory — so the
// sim-side host code and the RTL master address one set of bytes.
//
// BOUNDS. FlatMemory is a SIZED array and the RTL master is a LINE-granular
// bus: a fill for an address near the top of memory reads a whole 32-byte line
// and grazes past the end, which FlatMemory's own accessors would throw on.
// Reads past the top return zero and writes past the top are dropped, matching
// the sparse ByteStore the harness otherwise runs against (and the simulator's
// own clamp-tolerant treatment of the memory beyond the configured size).
// An in-bounds architectural access is unaffected; a kernel that genuinely
// runs off the end of memory is caught by the model's own bounds panic on the
// simulator arm of the same chain.
class FlatMemoryStore final : public rtl_harness::BackingStore {
public:
    explicit FlatMemoryStore(FlatMemory& memory) : memory_(memory) {}

    void write(uint32_t addr, const uint8_t* src, std::size_t len) override {
        const std::size_t n = clamped_len(addr, len);
        if (n != 0) std::memcpy(memory_.data() + addr, src, n);
    }

    void read(uint32_t addr, uint8_t* dst, std::size_t len) const override {
        const std::size_t n = clamped_len(addr, len);
        if (n != 0) std::memcpy(dst, memory_.data() + addr, n);
        if (n < len) std::memset(dst + n, 0, len - n);
    }

    void write_byte(uint32_t addr, uint8_t value) override {
        if (addr < memory_.size()) memory_.data()[addr] = value;
    }

    uint32_t read_word(uint32_t addr) const override {
        uint8_t bytes[4];
        read(addr, bytes, 4);
        return static_cast<uint32_t>(bytes[0]) |
               (static_cast<uint32_t>(bytes[1]) << 8) |
               (static_cast<uint32_t>(bytes[2]) << 16) |
               (static_cast<uint32_t>(bytes[3]) << 24);
    }

private:
    std::size_t clamped_len(uint32_t addr, std::size_t len) const {
        const uint32_t size = memory_.size();
        if (addr >= size) return 0;
        return std::min<std::size_t>(len, size - addr);
    }

    FlatMemory& memory_;
};

// The §2.3.3 SFU image every launch loads through the SFU's load port. It is
// process-global for the same reason the runner override is: a chain's launch
// steps carry no image path, and the image is a machine-level constant for the
// whole chain rather than a per-launch quantity. Empty (the default) skips the
// load, leaving every descriptor zero — legal for a chain whose kernels use no
// SFU function.
inline std::string& rtl_lookup_table_path() {
    static std::string path;
    return path;
}
inline void set_rtl_lookup_table_path(std::string path) {
    rtl_lookup_table_path() = std::move(path);
}

namespace rtl_launch_detail {

// The RTL's cycle budget, as a multiple of the launch step's. The two machines
// are the same architecture but not the same schedule: the RTL transport
// carries structural pipe depth the timing model does not, and several units
// ship registered ranks beyond their sim mirrors, so an RTL run of the same
// kernel takes measurably more cycles than the simulator's. The chain's
// max_cycles are sized for the simulator, so applying them unscaled would
// report a healthy kernel as a timeout.
constexpr uint64_t kCycleBudgetScale = 2;

// Everything a failed launch can say about itself, on one stderr block: the
// harness's standing-invariant verdict (a violation means nothing read back
// afterwards can be trusted), the latched panic record, and every warp's fetch
// PC — the direct witness for a hang.
inline void report_failure(const rtl_harness::SmTopHarness& machine,
                           const std::string& elf_path,
                           rtl_harness::RunStatus status) {
    const char* verdict = status == rtl_harness::RunStatus::Panicked ? "PANIC"
                        : status == rtl_harness::RunStatus::Timeout  ? "TIMEOUT"
                                                                     : "INVARIANT";
    std::fprintf(stderr, "RTL_LAUNCH_FAIL %s %s cycles=%llu\n", verdict,
                 elf_path.c_str(),
                 static_cast<unsigned long long>(machine.cycles()));
    if (!machine.invariant_error().empty()) {
        std::fprintf(stderr, "  invariant: %s\n",
                     machine.invariant_error().c_str());
    }
    const rtl_harness::PanicRecord& panic = machine.panic();
    if (panic.valid) {
        // §6.1's PANIC_PC has no pin on the issue-side fault face, so `pc` is
        // meaningful only for a divergence-stack panic.
        std::fprintf(stderr, "  panic: face=%s warp=%u cause=0x%x",
                     panic.face == rtl_harness::PanicFace::Issue ? "issue"
                                                                 : "divergence",
                     panic.warp, panic.cause);
        if (panic.has_pc) {
            std::fprintf(stderr, " pc=0x%x", panic.pc);
        } else {
            std::fprintf(stderr, " pc=none");
        }
        std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "  next fetch pc (the sequential-prefetch address file):");
    for (uint32_t w = 0; w < rtl_harness::SmTopHarness::kNumWarps; ++w) {
        std::fprintf(stderr, " w%u=0x%x", w, machine.read_next_fetch_pc(w));
    }
    std::fprintf(stderr, "\n");
}

}  // namespace rtl_launch_detail

// Runs ONE launch on the Verilated SM against the model's persistent
// FlatMemory. Signature-compatible with run_launch(), which is what makes it
// installable through launch_runner_override().
//
// `config` is mutated exactly as run_launch() mutates it (start_pc from the
// loaded ELF, kernel_args from the step) so a chain that reads either field
// back sees the same thing on both machines. The functional model's own
// per-launch state is NOT touched: on this arm the RTL holds the architectural
// state, and the model is present only for its memory.
//
// `trace_options` has no counterpart here — the timing model's trace surface
// is the simulator's, and `sm_top` publishes none of it.
//
// The returned `stats` stays default-constructed. The RTL exposes no §6
// performance-counter plane, and a synthesized number would be indistinguishable
// from a measured one at every consumer.
inline LaunchResult run_launch_rtl(FunctionalModel& model, SimConfig& config,
                                   const LaunchStep& step,
                                   const TimingTraceOptions& trace_options) {
    using rtl_harness::RunStatus;
    using rtl_harness::SmTopHarness;
    (void)trace_options;

    if (config.num_warps == 0 || config.num_warps > SmTopHarness::kNumWarps) {
        throw std::runtime_error(
            "run_launch_rtl: num_warps=" + std::to_string(config.num_warps) +
            " is outside the elaborated warp count (1.." +
            std::to_string(SmTopHarness::kNumWarps) + ")");
    }
    // The scratchpad is elaborated, not configured (sm_top_harness.h): a chain
    // whose config names another geometry would run its kernels on a machine
    // other than the one its simulator arm models, and a staging map reaching
    // above the DUT's top aliases silently instead of faulting.
    if (config.shared_mem_size_words != SmTopHarness::kSmemWords ||
        config.shared_mem_banks != SmTopHarness::kSmemBanks) {
        throw std::runtime_error(
            "run_launch_rtl: shared_mem_size_words=" +
            std::to_string(config.shared_mem_size_words) + " x shared_mem_banks=" +
            std::to_string(config.shared_mem_banks) +
            " differs from the elaborated scratchpad (" +
            std::to_string(SmTopHarness::kSmemWords) + " words x " +
            std::to_string(SmTopHarness::kSmemBanks) + " banks)");
    }
    // §6.2's CTRL.START names an arbitrary warp set; SimConfig carries a COUNT,
    // so it maps to the contiguous low warps — the set the simulator runs.
    const uint32_t warp_mask = (1u << config.num_warps) - 1u;

    // The chain's persistent external memory, shared with the host code that
    // runs between launches.
    FlatMemoryStore store(model.memory());
    // The external-memory model, read from the same SimConfig fields the timing
    // model reads, so `--memory-backend=dramsim3` means one device on both
    // machines. FIXED is the default and stays the mode every correctness gate
    // runs in; DRAM mode is a performance instrument (see `avalon_slave.h`).
#if defined(GPU_SIM_USE_DRAMSIM3)
    rtl_tb::RuntimeMode memory_model;
    memory_model.fixed.delay =
        static_cast<int>(config.external_memory_latency_cycles);
    if (config.memory_backend == "dramsim3") {
        if (config.dramsim3_config_path.empty()) {
            throw std::runtime_error(
                "--memory-backend=dramsim3 requires a non-empty "
                "dramsim3_config_path");
        }
        memory_model.dram.config_path = config.dramsim3_config_path;
        memory_model.dram.output_dir = config.dramsim3_output_dir;
        memory_model.dram.dram_clock_mhz = config.dram_clock_mhz;
        memory_model.dram.fabric_clock_mhz = config.fpga_clock_mhz;
    }
    SmTopHarness machine(memory_model, &store);
#else
    if (config.memory_backend == "dramsim3") {
        throw std::runtime_error(
            "--memory-backend=dramsim3 with --rtl: built without DRAMSim3");
    }
    SmTopHarness machine(
        static_cast<int>(config.external_memory_latency_cycles), &store);
#endif

    // §6.2 steps 1-3. load_program() routes segments below the instruction
    // image into §4.1's write port and everything above it into the shared
    // store — the same split the simulator's loader applies, so the model's
    // own loader must NOT also run or the data segments would be written twice.
    const ProgramImage image = load_program_image(step.elf_path);
    machine.load_program(image);
    config.start_pc = image.entry_pc;
    config.kernel_args = step.kernel_args;
    config.validate();

    if (!rtl_lookup_table_path().empty()) {
        machine.load_lookup_table(rtl_lookup_table_path());
    }

    std::array<uint32_t, SmTopHarness::kNumArgs> args{};
    for (uint32_t a = 0; a < SmTopHarness::kNumArgs; ++a) {
        args[a] = step.kernel_args[a];
    }
    machine.preload_args(warp_mask, args);

    // §6.2 step 4. Everything above this point is the host load sequence — on
    // real hardware the CSR/DMA plane's work, not the kernel's — so the cycle
    // count reported is measured FROM the launch pulse, matching the runner's
    // RTL backend.
    const uint64_t launch_cycle = machine.cycles();
    machine.launch(config.start_pc, warp_mask);
    const RunStatus status =
        machine.run(step.max_cycles * rtl_launch_detail::kCycleBudgetScale);

    LaunchResult result;
    result.cycles = machine.cycles() - launch_cycle;
    result.completed = status == RunStatus::Completed;
    result.panicked = status == RunStatus::Panicked;

    // A standing-invariant violation means the DUT broke a contract the harness
    // checks on every edge, so a "Completed" verdict beside one is worthless.
    const bool invariant_broken = !machine.invariant_error().empty();
    if (invariant_broken) result.completed = false;
    if (!result.ok()) {
        rtl_launch_detail::report_failure(machine, step.elf_path, status);
    }

    dump_launch_line(step.elf_path, result);
    return result;
}

// Installs run_launch_rtl as the process's launch runner and names the SFU
// image every launch loads. Idempotent.
inline void enable_rtl_launches(const std::string& lookup_table_path) {
    launch_runner_override() = &run_launch_rtl;
    set_rtl_lookup_table_path(lookup_table_path);
}

}  // namespace gpu_sim
