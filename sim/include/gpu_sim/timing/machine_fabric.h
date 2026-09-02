#pragma once

namespace gpu_sim {

// A memory fabric shared by every SM of a machine, stepped once per machine
// cycle after every SM has ticked — the position at which everything past
// the per-SM port seams (spec §6.8) advances in lockstep with the SMs. The
// multi-SM machine steps it when one is registered; a single SM's port
// splitter steps the fabric it built itself.
class MachineFabric {
public:
    virtual ~MachineFabric() = default;
    virtual void tick_after_sm_cycle() = 0;
};

} // namespace gpu_sim
