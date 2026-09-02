#pragma once

#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/gbar_sync_node.h"
#include "gpu_sim/timing/machine_fabric.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/timing_model.h"

#include <cstdint>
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
// Per machine cycle t:
//   1. If the node's grant stands at the SM pins this cycle, every unfinished
//      SM consumes it before ticking — clears its grid plane and
//      flash-invalidates its L1 — so its released warps are eligible in the
//      same cycle, as the scheduler's scan is.
//   2. Every unfinished SM ticks cycle t; a registered shared memory fabric
//      then advances through the cycle (everything past the port seams).
//   3. The node evaluates over the ranks it captured last cycle and captures
//      this cycle's exported planes (each SM's ready and drained ANDed with
//      its port's seam idle, and its all-warps-inactive plane); then each
//      SM's export face registers this cycle's committed all-arrived and
//      drained terms.
//
// An SM is FINISHED once its pipeline has drained with every warp retired
// AND its port seam is idle (posted writes completed) — §6.5's DONE at soc
// scope. A finished SM ticks no further, so its own cycle count is the
// machine cycle it reached DONE; the machine's count is the cycle the last
// SM did. A §4.8.1 panic on any SM halts the launch: the faulting SM runs
// its panic drain alone and every other SM stops where it is.
class MultiSmMachine {
public:
    enum class Status { Finished, Panicked, CyclesExhausted };

    explicit MultiSmMachine(std::vector<MultiSmSlot> sms);

    // A memory fabric shared by every SM (the F2 HBM path), stepped once
    // per machine cycle after every SM has ticked. Borrowed; optional.
    void set_fabric(MachineFabric* fabric) { fabric_ = fabric; }

    // One machine cycle. Returns false once nothing is left to tick.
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
    std::vector<MultiSmSlot> sms_;   // config: the borrowed SM contexts
    std::vector<bool> finished_;     // sim-instrumentation: per-SM DONE latch
    std::vector<GbarSmFace> faces_;  // timing-naming-allow: container of state-holding sub-objects stepped by tick()
    GbarSyncNode node_;
    MachineFabric* fabric_ = nullptr;  // back-pointer: the shared fabric, stepped after the SMs
    uint64_t cycle_ = 0;             // sim-instrumentation
    bool panicked_ = false;          // sim-instrumentation
    uint32_t panicked_sm_ = 0;       // sim-instrumentation
};

} // namespace gpu_sim
