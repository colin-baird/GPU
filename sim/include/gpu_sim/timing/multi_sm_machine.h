#pragma once

#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/ctrl_pipe.h"
#include "gpu_sim/timing/gbar_sync_node.h"
#include "gpu_sim/timing/machine_fabric.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/timing_model.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace gpu_sim {

// One SM of a lockstep multi-SM machine: its timing model, the functional
// model it executes, the external-memory port the driver built for it (the
// port splitter over its channel backends), and its stats. All borrowed.
struct MultiSmSlot {
    TimingModel* timing = nullptr;        // back-pointer
    FunctionalModel* model = nullptr;     // back-pointer
    ExternalMemoryInterface* memory = nullptr;  // back-pointer
    Stats* stats = nullptr;               // back-pointer
};

// The multi-SM machine (spec §6.8) in LOCKSTEP: one machine clock ticks
// every SM once per cycle, and the §4.9.1 grid barrier is joined by the
// registered ranks of gbar_sync_node.h, so a parked SM spends real machine
// cycles waiting for its siblings and for the node's release latency.
//
// THE CONTROL-PLANE LINK (`soc_top`'s `ctrl_pipe` pair per SM, spec §6.8):
// every wire between an SM and the control-plane end of the composition
// crosses `link_stages + 1` register ranks (a capture rank at the control-
// plane end plus `link_stages` free ranks) in each direction, the same for
// every SM. Inbound (one CtrlPipe per SM): the launch pulse, the node's
// grant and the CSR's panic issue inhibit. Outbound: the SM's exported
// ready, drained, all-warps-inactive, DONE and panic planes. The port seam's
// own idle (the memory link and the splitter, on the control-plane die) is
// registered once (`seam_far_idle_q`) and ANDed there with the SM's piped
// terms — into both §4.9.1 join arms and into the DONE join.
//
// Per machine cycle t:
//   1. Each SM's inbound pipe presents this cycle's pins: the launch (an SM
//      ticks from the cycle its launch stands at its pin), the grant — every
//      launched, unfinished SM consumes it before ticking, clearing its grid
//      plane and flash-invalidating its L1, so its released warps are
//      eligible in this very cycle — and the panic issue inhibit, from which
//      a non-faulting SM stops ticking.
//   2. Every launched, unfinished, uninhibited SM ticks cycle t — on the
//      simulation thread pool, since no SM's tick reads what another's
//      writes in the same cycle (the memory image is partitioned per epoch,
//      spec §5.4; each SM reaches only its own fabric ports) — and the
//      machine's own per-SM latches are read and written around the ticks,
//      in SM order; a registered shared memory fabric then advances through
//      the cycle (everything past the port seams).
//   3. The control-plane end: the node evaluates over the ranks it captured
//      last cycle and captures this cycle's piped planes ANDed with the
//      registered seam idle; the CSR's panic state registers the piped panic
//      planes; the DONE join reads the piped DONE planes ANDed with the
//      registered seam idle. Then every pipe and seam register takes this
//      cycle's words, and each SM's export face registers this cycle's
//      committed all-arrived and drained terms.
//
// An SM is FINISHED once its pipeline has drained with every warp retired
// AND its port seam is idle (posted writes completed) — §6.5's DONE at soc
// scope; a finished SM ticks no further, so its own cycle count is the
// cycles it ran from its launch pin. The MACHINE is done on the cycle the
// control-plane end sees every SM's DONE plane and every registered seam
// idle at once — the CSR's quiet join — and its count is that cycle,
// counted from the launch leaving the control plane. A §4.8.1 panic on any
// SM halts the launch: the faulting SM runs its panic drain, the CSR's
// inhibit reaches every other SM through the pipes, and each stops where it
// stands on the cycle the inhibit reaches its pin (every instruction it
// issued before then has already executed functionally, at issue).
class MultiSmMachine {
public:
    enum class Status { Finished, Panicked, CyclesExhausted };

    // `link_stages` is `soc_top`'s LINK_STAGES (SimConfig::soc_link_stages):
    // the control pipes are link_stages + 1 ranks each way. `sim_threads`
    // (SimConfig::sim_threads) is how many threads tick the SMs each cycle;
    // the timing is identical at every count.
    explicit MultiSmMachine(std::vector<MultiSmSlot> sms, uint32_t link_stages = 2,
                            uint32_t sim_threads = 1);

    // A memory fabric shared by every SM (the F2 HBM path), stepped once
    // per machine cycle after every SM has ticked. Borrowed; optional.
    void set_fabric(MachineFabric* fabric) { fabric_ = fabric; }

    // One machine cycle. Returns false once the launch is over: the DONE
    // join seen, or a panic drained with the inhibit at every SM.
    bool tick();
    // Run until every SM is finished, a panic drained, or max_cycles machine
    // cycles elapsed (0 = unbounded).
    Status run(uint64_t max_cycles);

    uint64_t cycle_count() const { return cycle_; }
    uint32_t num_sms() const { return static_cast<uint32_t>(sms_.size()); }
    // The faulting SM after a Panicked run.
    uint32_t panicked_sm() const { return panicked_sm_; }
    const GbarSyncNode& node() const { return node_; }

private:
    // Inbound pipe planes.
    static constexpr uint32_t kInLaunch = 1u << 0;
    static constexpr uint32_t kInGrant = 1u << 1;
    static constexpr uint32_t kInInhibit = 1u << 2;
    // Outbound pipe planes.
    static constexpr uint32_t kOutReady = 1u << 0;
    static constexpr uint32_t kOutDrained = 1u << 1;
    static constexpr uint32_t kOutInactive = 1u << 2;
    static constexpr uint32_t kOutDone = 1u << 3;
    static constexpr uint32_t kOutPanic = 1u << 4;

    std::vector<MultiSmSlot> sms_;   // config: the borrowed SM contexts
    uint32_t sim_threads_ = 1;       // config
    std::vector<bool> launched_;     // sim-instrumentation: per-SM launch latch (the pulse seen at the pin)
    std::vector<bool> finished_;     // sim-instrumentation: per-SM DONE latch
    std::vector<bool> inhibited_;    // sim-instrumentation: per-SM halt latch (the inhibit seen at the pin)
    // One SM's cycle: the terms read before the ticks (written serially)
    // and what the machine reads off it afterwards (written by its tick), on
    // a cache line of its own because each SM's tick writes its entry
    // concurrently.
    struct alignas(64) SmCycle {
        uint32_t pins = 0;             // this cycle's inbound pin word
        uint8_t panic_face = 0;        // the panic plane the cycle starts from
        uint8_t seam_live = 0;         // the seam idle the cycle starts from
        uint8_t ticking = 0;           // launched, unfinished, uninhibited
        uint8_t more = 0;              // tick()'s result
        uint8_t port_idle = 0;         // ticked, tick() false, current_port_idle()
        uint8_t faulted = 0;           // the functional model's panic
        uint8_t all_inactive = 0;      // current_all_warps_inactive()
        uint8_t sm_done = 0;           // launched and current_sm_done()
        uint8_t gbar_all_arrived = 0;  // current_gbarrier_all_arrived()
        uint8_t gbar_drained = 0;      // current_gbarrier_drained()
    };
    // The SM's tick and the terms read off it after, run on the pool.
    void tick_sm(uint32_t s);

    std::vector<SmCycle> cycle_out_;  // sim-instrumentation: per SM, this cycle
    // Per-cycle scratch, sized once: tick() fills every entry before it
    // reads any.
    std::vector<GbarSyncNode::Inputs> node_in_;  // sim-instrumentation: this cycle's node inputs
    std::vector<GbarSmFace> faces_;  // timing-naming-allow: container of state-holding sub-objects stepped by tick()
    std::vector<std::unique_ptr<CtrlPipe>> ctl_in_;   // timing-naming-allow: container of state-holding sub-objects stepped by tick()
    std::vector<std::unique_ptr<CtrlPipe>> ctl_out_;  // timing-naming-allow: container of state-holding sub-objects stepped by tick()
    std::vector<std::unique_ptr<CtrlPipe>> seam_idle_;  // timing-naming-allow: container of state-holding sub-objects stepped by tick()
    CtrlPipe csr_panicked_;          // timing-naming-allow: a state-holding sub-object stepped by tick() (the CSR's PANICKED state, the inhibit it drives)
    GbarSyncNode node_;
    MachineFabric* fabric_ = nullptr;  // back-pointer: the shared fabric, stepped after the SMs
    uint64_t cycle_ = 0;             // sim-instrumentation
    bool done_ = false;              // sim-instrumentation: the DONE join seen
    bool panicked_ = false;          // sim-instrumentation
    uint32_t panicked_sm_ = 0;       // sim-instrumentation
};

} // namespace gpu_sim
