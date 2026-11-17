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

// The lockstep multi-SM machine (spec §6.8): one machine clock ticks every
// launched, unfinished, uninhibited SM once per cycle, and the §4.9.1 grid
// barrier joins through GbarSyncNode, so a parked SM spends real cycles.
// Every control wire between an SM and the control-plane end crosses
// link_stages + 1 ranks each way (soc_top's ctrl_pipe pair); each SM's port-
// seam idle is registered once there and ANDed into both join arms and the
// DONE join. An SM finishes when tick() returns false with its seam idle; the
// machine is done when the control-plane end sees every DONE plane and seam
// idle at once. A §4.8.1 panic halts the launch: the faulting SM runs its
// drain and the CSR's inhibit stops every other SM where it stands. The SMs
// tick on the simulation thread pool, since no SM's tick reads what another's
// writes in the same cycle (per-epoch memory ownership, spec §5.4).
class MultiSmMachine {
public:
    enum class Status { Finished, Panicked, CyclesExhausted };

    // `link_stages` is soc_top's LINK_STAGES (SimConfig::soc_link_stages).
    // `sim_threads` (SimConfig::sim_threads) threads tick the SMs; the timing
    // is identical at every count.
    explicit MultiSmMachine(std::vector<MultiSmSlot> sms, uint32_t link_stages = 2,
                            uint32_t sim_threads = 1);

    // Optional shared fabric (the F2 HBM path), borrowed.
    void set_fabric(MachineFabric* fabric) { fabric_ = fabric; }

    // One machine cycle. Returns false once the launch is over: the DONE
    // join seen, or a panic drained with the inhibit at every SM.
    bool tick();
    // Run until every SM is finished, a panic drained, or max_cycles machine
    // cycles elapsed (0 = unbounded).
    Status run(uint64_t max_cycles);

    // Machine cycles, counted from the launch leaving the control plane.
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
    std::vector<bool> launched_;     // sim-instrumentation: per-SM launch seen at the pin
    std::vector<bool> finished_;     // sim-instrumentation: per-SM DONE latch
    std::vector<bool> inhibited_;    // sim-instrumentation: per-SM inhibit seen at the pin
    // One SM's terms for this cycle, read before its tick or written by it.
    // A cache line each, since the SMs' ticks write their entries concurrently.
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
    // Per-cycle scratch: tick() fills every entry before it reads any.
    std::vector<GbarSyncNode::Inputs> node_in_;  // sim-instrumentation: this cycle's node inputs
    std::vector<GbarSmFace> faces_;  // timing-naming-allow: stepped by tick()
    std::vector<std::unique_ptr<CtrlPipe>> ctl_in_;   // timing-naming-allow: stepped by tick()
    std::vector<std::unique_ptr<CtrlPipe>> ctl_out_;  // timing-naming-allow: stepped by tick()
    std::vector<std::unique_ptr<CtrlPipe>> seam_idle_;  // timing-naming-allow: stepped by tick()
    CtrlPipe csr_panicked_;          // timing-naming-allow: CSR PANICKED state; stepped by tick()
    GbarSyncNode node_;
    MachineFabric* fabric_ = nullptr;  // back-pointer: the shared fabric, stepped after the SMs
    uint64_t cycle_ = 0;             // sim-instrumentation
    bool done_ = false;              // sim-instrumentation: the DONE join seen
    bool panicked_ = false;          // sim-instrumentation
    uint32_t panicked_sm_ = 0;       // sim-instrumentation
};

} // namespace gpu_sim
