// ============================================================================
// cl_launch_runner.h — the launch_sequencer.h launch runner that executes a
// kernel on the Verilated F2 CL core (`rtl_harness::ClCoreHarness`) over the
// §6.1/§6.7 host surface: CSR pokes on the AXI4-Lite face, images as load-window
// write bursts, results out of the AXI3 slaves' one shared store.
//
// It is the LOCAL TWIN OF THE DEPLOYMENT RUNNER. Its sibling
// (rtl_launch_runner.h) drives the bare `sm_top` faces a host will never see;
// this one drives exactly the registers and windows the eventual on-device
// runner drives, so every host-side sequencing rule the deployment path depends
// on is exercised here first.
//
// ONE PERSISTENT MACHINE FOR THE WHOLE CHAIN — the opposite of the sibling, and
// the capability under test. `SmTopHarness` is one-launch-per-instance because
// nothing exists to restore §6.3's zeroed registers, so its runner constructs a
// fresh harness per launch. `cl_core` has the control plane that does restore
// them: `soc_csr`'s launch FSM sweeps x1–x31 for every launched warp on EVERY
// launch, and `CTRL.RESET` runs the §6.6 quiesce → reset → TMEM-zero sequence.
// So the runner constructs ONE machine and chains every launch of a
// prefill/decode flagship through it, which puts both launch paths, the GPR
// sweep and the reset sequence under the flagships' bit-exact stage goldens
// rather than under a smoke test alone: a launch whose ELF repeats the
// previous launch's takes §6.2's START-from-DONE relaunch (no image reload,
// no CTRL.RESET), and one that changes the image goes through the reset
// sequence first — `ClCoreHarness` picks. The external memory is the model's own FlatMemory
// (via `FlatMemoryStore`), so host code between launches reads exactly the bytes
// the RTL wrote. That sharing is the documented stand-in for a data path, not
// the path itself: the hardware one is `ClCoreHarness::window_read` /
// `window_write` — the §6.7 HBM data window, which the harness smoke covers on
// one launch and the deployment runner will use for every transfer. A chain
// here stays on the shared view because it costs nothing and the chains are
// long.
//
// ONE CHAIN PER PROCESS is the contract that follows: the machine holds
// architectural state, so it cannot be silently rebuilt for a second chain over
// a different FlatMemory. A second chain is refused rather than served.
//
// Install it with `enable_cl_launches()`; everything downstream — run_launch,
// run_sequence, and every chain helper built on them — is unchanged.
//
// Header-only, C++17. Compiled only where the `cl_core_harness` target exists
// (Verilator is never a hard dependency of this repository).
// ============================================================================
#pragma once

#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/memory.h"

#include "cl_core_harness.h"
#include "flat_memory_store.h"
#include "launch_sequencer.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace gpu_sim {

// The §2.3.3 SFU image the machine is loaded with. Process-global for the same
// reason the runner override is: a chain's launch steps carry no image path,
// and the image is a machine-level constant for the whole chain rather than a
// per-launch quantity. Empty (the default) skips the load, leaving every
// descriptor zero — legal for a chain whose kernels use no SFU function.
//
// It is deliberately NOT the sibling runner's accessor: sharing one would make
// either header drag in the other harness's build.
inline std::string& cl_lookup_table_path() {
    static std::string path;
    return path;
}
inline void set_cl_lookup_table_path(std::string path) {
    cl_lookup_table_path() = std::move(path);
}

namespace cl_launch_detail {

// The CL core's cycle budget, as a multiple of the launch step's. It is larger
// than the sibling runner's for four compounding reasons:
//
//   * everything that scale covers — the RTL transport carries structural pipe
//     depth the timing model does not, and several units ship registered ranks
//     beyond their sim mirrors, so an RTL run of a kernel takes measurably more
//     cycles than the simulator's;
//   * every external access additionally crosses the §5.6.2 Avalon→AXI3 bridge
//     and its CDC, whose transport depth no sim-sized budget accounts for;
//   * the per-channel latency skew is deliberate, so the slowest channel — not
//     the nominal latency — sets a memory-bound kernel's pace; and
//   * the budget clock is SLOW CYCLES SINCE THE LAUNCH WRITE, which includes
//     the host's own AXI-Lite status polling, not just the kernel's execution.
//
// A budget is a hang detector, not a performance claim: it is sized so a
// healthy kernel is never reported as a timeout.
constexpr uint64_t kClCycleBudgetScale = 3;

// The chain's ONE machine. It is process-global because the launch-runner seam
// is: a `LaunchRunnerFn` is a plain function pointer carrying no state, while
// the machine must outlive every launch in the chain.
//
// The harness BORROWS the store, so the store is declared first — the order a
// destruction would have to follow.
//
// The SM count is the chain's `config.num_sms`, fixed at power-up: 1 builds the
// one-SM CL core, 2 the two-SM elaboration (`ClCoreHarness2`, linked where the
// `cl_core_harness_sms2` target exists — GPT2_HAVE_CL_LAUNCH_SMS2). Exactly one
// of the two harness pointers is set.
struct ClMachine {
    std::unique_ptr<FlatMemoryStore> store;
    std::unique_ptr<rtl_harness::ClCoreHarness> harness;
#if defined(GPT2_HAVE_CL_LAUNCH_SMS2)
    std::unique_ptr<rtl_harness::ClCoreHarness2> harness2;
#endif
    // The FlatMemory the store was bound to, kept for the one-chain-per-process
    // check below.
    const FlatMemory* memory = nullptr;
    // The SM count the machine was powered up with.
    uint32_t num_sms = 0;
    // The §2.3.3 image is loaded once for the machine's whole life (below).
    bool sfu_loaded = false;
};

// The machine is deliberately NEVER DESTROYED. Verilator's context is its own
// static singleton, and a Verilated model destroyed after it aborts the process
// at exit ("bad/deleted VerilatedContext pointer") — the two teardown orders are
// unspecified relative to each other. Nothing here holds a resource the OS does
// not reclaim, so the machine is left standing instead of raced.
inline ClMachine& cl_machine() {
    static ClMachine* machine = new ClMachine();
    return *machine;
}

// Everything a failed launch can say about itself, on one stderr block: the
// harness's standing-invariant verdict (a violation means nothing read back
// afterwards can be trusted) and the §6.1.1 panic registers.
//
// There is no per-warp fetch-PC dump here, unlike the sibling. That witness
// comes from a Verilator observation probe into `fetch_unit`, and this harness
// drives the host surface only — a deployment host has no such view either, so
// a hang on this arm is diagnosed by re-running the same chain under `--rtl`.
template <typename Harness>
inline void report_failure(const Harness& machine,
                           const std::string& elf_path,
                           rtl_harness::ClRunStatus status,
                           uint64_t kernel_cycles) {
    // Timeout doubles as the invariant-error return, so the verdict is read off
    // the error string first (`cl_core_harness.h`).
    const bool invariant = !machine.invariant_error().empty();
    const char* verdict =
        status == rtl_harness::ClRunStatus::Panicked ? "PANIC"
        : invariant                                  ? "INVARIANT"
                                                     : "TIMEOUT";
    std::fprintf(stderr, "CL_LAUNCH_FAIL %s %s kernel_cycles=%llu\n", verdict,
                 elf_path.c_str(),
                 static_cast<unsigned long long>(kernel_cycles));
    if (invariant) {
        std::fprintf(stderr, "  invariant: %s\n",
                     machine.invariant_error().c_str());
    }
    const rtl_harness::ClPanicRecord& panic = machine.panic();
    if (panic.valid) {
        std::fprintf(stderr, "  panic: sm=%u warp=%u cause=0x%x", panic.sm,
                     panic.warp, panic.cause);
        // PANIC_PC has no pin on the issue-side fault face, so a zero PC means
        // "no PC was published", never "the fault was at 0".
        if (panic.has_pc) {
            std::fprintf(stderr, " pc=0x%x", panic.pc);
        } else {
            std::fprintf(stderr, " pc=none");
        }
        std::fprintf(stderr, "\n");
    }
}

}  // namespace cl_launch_detail

namespace cl_launch_detail {

// One launch on the powered-up machine `hw` (either elaboration). See
// run_launch_cl for the sequencing contract.
template <typename Harness>
inline LaunchResult run_on(Harness& hw, ClMachine& machine, SimConfig& config,
                           const LaunchStep& step) {
    using rtl_harness::ClRunStatus;
    // §6.2 steps 1-3. The harness's own sequencing decides between the two
    // launch paths, so no reset is issued here: load_program() leaves an
    // unchanged image where it is (the machine stays in DONE and the launch
    // below relaunches from there), and resets before writing a changed one.
    // It routes segments below the instruction image into the load window's
    // instruction sub-window and everything above it into the shared store on
    // every call — the same split the simulator's loader applies, so the
    // model's own loader must NOT also run or the data segments would be
    // written twice.
    const ProgramImage image = load_program_image(step.elf_path);
    hw.load_program(image);
    config.start_pc = image.entry_pc;
    config.kernel_args = step.kernel_args;
    config.validate();

    // ONCE, for the machine's whole life: §6.6's persistence clause holds for
    // the ENTIRE §2.3.3 image — the table copies (block RAM, no reset port)
    // and the descriptor file (`sfu_unit`'s prim_ram_mlab, likewise
    // reset-less) both ride out every `CTRL.RESET` the IDLE gate issues — so
    // an image reloaded per launch would be a host that does not trust its
    // machine. Loading once is also the arm under test: every SFU-using
    // launch after the first is a witness that the image really persisted.
    if (!machine.sfu_loaded && !cl_lookup_table_path().empty()) {
        hw.load_lookup_table(cl_lookup_table_path());
        machine.sfu_loaded = true;
    }

    std::array<uint32_t, Harness::kNumArgs> args{};
    for (uint32_t a = 0; a < Harness::kNumArgs; ++a) {
        args[a] = step.kernel_args[a];
    }
    hw.preload_args(args);

    // §6.2 step 4. `launch()` takes a warp COUNT, not a mask: `soc_csr` derives
    // the launch mask from NUM_WARPS (warp i launches iff i < NUM_WARPS), which
    // is the contiguous low-warp set the simulator runs.
    hw.launch(config.start_pc, config.num_warps);
    const ClRunStatus status =
        hw.run(step.max_cycles * cl_launch_detail::kClCycleBudgetScale);

    LaunchResult result;
    // CYCLE_LO/CYCLE_HI: the hardware's own launch→DONE count, which is the
    // number the deployment host reports. The harness-side cycle count includes
    // image loads and CSR polling and is a cost measure, not a kernel measure.
    result.cycles = hw.kernel_cycles();
    // The hardware's DONE already stands at the end of `soc_csr`'s own settle
    // window, which the CYCLE count includes; there is no harness window to
    // take off, so the two fields are one number here.
    result.kernel_cycles = result.cycles;
    result.completed = status == ClRunStatus::Completed;
    result.panicked = status == ClRunStatus::Panicked;

    // A standing-invariant violation means the DUT or a slave model broke a
    // contract the harness checks continuously, so a "Completed" verdict beside
    // one is worthless. It surfaces as Timeout, so the string is what decides.
    if (!hw.invariant_error().empty()) result.completed = false;
    if (!result.ok()) {
        report_failure(hw, step.elf_path, status, result.cycles);
    }

    dump_launch_line(step.elf_path, result);
    return result;
}

}  // namespace cl_launch_detail

// Runs ONE launch on the Verilated CL core against the model's persistent
// FlatMemory. Signature-compatible with run_launch(), which is what makes it
// installable through launch_runner_override().
//
// `config` is mutated exactly as run_launch() mutates it (start_pc from the
// loaded ELF, kernel_args from the step) so a chain that reads either field
// back sees the same thing on both machines. The functional model's own
// per-launch state is NOT touched: on this arm the RTL holds the architectural
// state, and the model is present only for its memory.
//
// `trace_options` has no counterpart here — the timing model's trace surface is
// the simulator's, and `cl_core` publishes none of it.
//
// The returned `stats` stays default-constructed. The RTL exposes no §6
// performance-counter plane, and a synthesized number would be indistinguishable
// from a measured one at every consumer.
inline LaunchResult run_launch_cl(FunctionalModel& model, SimConfig& config,
                                  const LaunchStep& step,
                                  const TimingTraceOptions& trace_options) {
    using rtl_harness::ClCoreHarness;
    (void)trace_options;

    if (config.num_warps == 0 || config.num_warps > ClCoreHarness::kNumWarps) {
        throw std::runtime_error(
            "run_launch_cl: num_warps=" + std::to_string(config.num_warps) +
            " is outside the elaborated warp count (1.." +
            std::to_string(ClCoreHarness::kNumWarps) + ")");
    }
    // The scratchpad is elaborated, not configured (cl_core_harness.h): a chain
    // whose config names another geometry would run its kernels on a machine
    // other than the one its simulator arm models, and a staging map reaching
    // above the DUT's top aliases silently instead of faulting.
    if (config.shared_mem_size_words != ClCoreHarness::kSmemWords ||
        config.shared_mem_banks != ClCoreHarness::kSmemBanks) {
        throw std::runtime_error(
            "run_launch_cl: shared_mem_size_words=" +
            std::to_string(config.shared_mem_size_words) +
            " x shared_mem_banks=" + std::to_string(config.shared_mem_banks) +
            " differs from the elaborated scratchpad (" +
            std::to_string(ClCoreHarness::kSmemWords) + " words x " +
            std::to_string(ClCoreHarness::kSmemBanks) + " banks)");
    }
    // The CL core's memory is the F2 HBM path: `--memory-backend=hbm_f2` puts
    // the simulator's own HBM fabric behind the RTL bridges' AXI faces
    // (cl_core_harness.h, HBM FABRIC mode), the default `fixed` the harness's
    // own fixed-latency slaves. The DDR3 model has no AXI-face form, so it is
    // refused rather than silently downgraded to fixed latency — which would
    // report DRAM-backed numbers that were never measured.
    if (config.memory_backend == "dramsim3") {
        throw std::runtime_error(
            "--memory-backend=dramsim3 is not supported with --rtl-cl: the CL core's "
            "memory is the F2 HBM path (use --memory-backend=hbm_f2 "
            "--hbm-slice-map=passthrough --hbm-ch-sel-lsb=12)");
    }

    cl_launch_detail::ClMachine& machine = cl_launch_detail::cl_machine();
    if (machine.num_sms == 0) {
        // The machine is powered up on the first launch of the chain, bound for
        // its whole life to this model's memory and SM count.
        if (config.num_sms != 1u && config.num_sms != 2u) {
            throw std::runtime_error("run_launch_cl: num_sms=" + std::to_string(config.num_sms) +
                                     " has no CL-core elaboration (1 or 2)");
        }
        machine.memory = &model.memory();
        machine.num_sms = config.num_sms;
        machine.store = std::make_unique<FlatMemoryStore>(model.memory());
        const SimConfig* fabric = config.memory_backend == "hbm_f2" ? &config : nullptr;
        const int latency = static_cast<int>(config.external_memory_latency_cycles);
        std::string error;
        if (config.num_sms == 1u) {
            machine.harness =
                std::make_unique<ClCoreHarness>(latency, machine.store.get(), fabric);
            error = machine.harness->invariant_error();
        } else {
#if defined(GPT2_HAVE_CL_LAUNCH_SMS2)
            machine.harness2 = std::make_unique<rtl_harness::ClCoreHarness2>(
                latency, machine.store.get(), fabric);
            error = machine.harness2->invariant_error();
#else
            throw std::runtime_error(
                "run_launch_cl: built without the 2-SM CL-core harness (cl_core_harness_sms2)");
#endif
        }
        // Construction latches an ID/GEOM mismatch into the error string
        // rather than throwing (cl_core_harness.h); surfacing it here, beside
        // the geometry refusals above, turns a wrong machine into one clean
        // message instead of a cascade of load failures.
        if (!error.empty()) throw std::runtime_error("run_launch_cl: " + error);
    } else if (machine.num_sms != config.num_sms) {
        throw std::runtime_error("run_launch_cl: the chain's SM count changed after power-up");
    } else if (machine.memory != &model.memory()) {
        // Rebuilding would discard the register file, the scratchpad, TMEM and
        // both loaded images — the very state a persistent machine exists to
        // carry — so a second chain in one process is refused, not served.
        // (Pointer identity is the check, which relies on the benches keeping
        // exactly one FunctionalModel alive per process — true of every
        // current bench, whose run_real/run_synth split is an if/else. A
        // second model REUSING a dead model's address would pass this guard.)
        throw std::runtime_error(
            "run_launch_cl: a second chain over a different FunctionalModel is "
            "not supported — the CL core is one persistent machine per process");
    }
#if defined(GPT2_HAVE_CL_LAUNCH_SMS2)
    if (machine.harness2 != nullptr) {
        return cl_launch_detail::run_on(*machine.harness2, machine, config, step);
    }
#endif
    return cl_launch_detail::run_on(*machine.harness, machine, config, step);
}

// Installs run_launch_cl as the process's launch runner and names the SFU image
// the machine is loaded with. Idempotent.
inline void enable_cl_launches(const std::string& lookup_table_path) {
    launch_runner_override() = &run_launch_cl;
    set_cl_lookup_table_path(lookup_table_path);
}

}  // namespace gpu_sim
