#pragma once

#include "gpu_sim/timing/reg.h"

#include <cstdint>
#include <vector>

namespace gpu_sim {

// The registered ranks of the grid-barrier join (spec §4.9.1, §6.8): the
// per-SM ready/drained export face (GbarSmFace) and the sync node that ANDs
// every SM's ready-or-retired and broadcasts the release (GbarSyncNode). Both
// are pure functions of committed state, one flop per rank. From the last
// SM's ready standing at the node's input, the grant leaves the pin rank two
// cycles later and is consumed in the cycle it stands at the SM. In a multi-SM
// machine the planes and the grant also cross the control-plane link
// (multi_sm_machine.h); a lone SM's own node has none. MultiSmMachine (or
// TimingModel, for a lone SM) steps both once per cycle after the SMs have
// ticked, feeding that cycle's committed SM state.

class GbarSmFace : public RegisteredStage {
public:
    GbarSmFace();

    struct Inputs {
        bool all_arrived = false;    // >= 1 resident warp, all parked on the grid plane
        bool drained = false;        // the SM's drain conjunction (§6.5 minus warp inactivity)
        bool release_taken = false;  // the grant is consumed next cycle (forces all_arrived_q_ low)
    };

    void evaluate(const Inputs& in);
    void commit() { commit_all(); }
    void reset() { reset_all(); }
    void step(const Inputs& in) { evaluate(in); commit(); }

    bool current_all_arrived() const { return all_arrived_q_.current(); }
    bool current_ready() const { return ready_q_.current(); }
    bool current_drained() const { return drained_q_.current(); }

private:
    // The scheduler's all-arrived predicate, forced low for the cycle a
    // release is consumed so the node's re-arm always sees ready fall.
    Reg<bool> all_arrived_q_;
    // Exported ready: all_arrived_q_ (one rank earlier) AND the drain term.
    Reg<bool> ready_q_;
    // Exported drain term, for the node's retired-and-drained arm.
    Reg<bool> drained_q_;
};

class GbarSyncNode : public RegisteredStage {
public:
    explicit GbarSyncNode(uint32_t num_sms);

    struct Inputs {
        bool ready = false;     // the SM's exported ready AND its port-seam idle
        bool inactive = false;  // every warp of the SM retired
        bool drained = false;   // the SM's exported drained AND its port-seam idle
    };

    // One cycle: the fire decision over the committed input ranks, the
    // re-arm bookkeeping, and the capture of this cycle's SM planes into the
    // input ranks. `in` must hold one entry per SM.
    void evaluate(const std::vector<Inputs>& in);
    void commit() { commit_all(); }
    void reset() { reset_all(); }
    void step(const std::vector<Inputs>& in) { evaluate(in); commit(); }

    // The grant leaving the pin rank this cycle: consumed now by a lone SM,
    // carried to every SM's pin through the inbound pipes in a multi-SM one.
    bool current_release() const { return release_pin_.current(); }
    // The registered broadcast itself (one cycle ahead of the pin).
    bool current_release_q() const { return release_q_.current(); }
    bool current_armed() const { return armed_q_.current(); }
    // Releases fired since construction.
    uint64_t release_count() const { return release_count_; }

private:
    uint32_t num_sms_;  // config

    // Input ranks, one bit per SM: ready, all warps inactive, drained.
    Reg<std::vector<bool>> rdy_q_;
    Reg<std::vector<bool>> inact_q_;
    Reg<std::vector<bool>> drn_q_;
    // Single fire: `fire = armed && |rdy && &(rdy | (inact & drn))`. A fire
    // disarms; the node re-arms once every SM's ready has been seen low
    // (`cleared_q_`, sticky per SM), so a release still in flight cannot fire
    // twice. An all-retired machine never fires.
    Reg<bool> armed_q_;
    Reg<std::vector<bool>> cleared_q_;
    // The registered release broadcast, one cycle wide.
    Reg<bool> release_q_;
    // release_q_ one cycle later: the grant at the SM pins.
    Reg<bool> release_pin_;

    uint64_t release_count_ = 0;  // sim-instrumentation
};

} // namespace gpu_sim
