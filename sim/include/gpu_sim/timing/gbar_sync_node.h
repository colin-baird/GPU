#pragma once

#include "gpu_sim/timing/reg.h"

#include <cstdint>
#include <vector>

namespace gpu_sim {

// The registered ranks of the grid-barrier join in a multi-SM composition
// (spec §4.9.1, §6.8): the per-SM ready/drained export face and the sync
// node that ANDs every SM's ready-or-retired and broadcasts the release.
// Both are models of REGISTERED cross-SM signalling — pure functions of
// committed state, one flop per rank — and together they set the release
// latency the timing model charges: from the last SM's exported ready
// standing at the node's input to the grant leaving the node's pin rank is
// two cycles, and the grant is consumed in the cycle it stands at the SM.
// In a multi-SM machine the exported planes and the grant also cross the
// control-plane link's ranks (multi_sm_machine.h); a lone SM's own node has
// none.
//
// The lockstep multi-SM driver (multi_sm_machine.h) steps both once per
// machine cycle, after every SM has ticked, feeding them that cycle's
// committed SM state; the values they hold afterwards are the ranks' values
// at the next clock edge.
//
// Ranks, SM side (GbarSmFace, one per SM):
//   all_arrived_q — the scheduler's registered all-arrived predicate: every
//                   resident warp parked on the grid plane, forced low for
//                   the cycle a release is consumed so the node's re-arm
//                   always sees the ready fall.
//   ready_q       — the SM's exported ready: all_arrived_q AND the drain
//                   conjunction (§6.5's DONE predicate minus warp
//                   inactivity), registered once on the way out.
//   drained_q     — the drain conjunction alone, registered — the second
//                   term of the node's retired-and-drained arm.
//
// Ranks, node side (GbarSyncNode):
//   rdy_q / inact_q / drn_q — the node's registered input ranks: each SM's
//                   ready and drained (each ANDed with that SM's registered
//                   port-seam idle at the composition's control-plane end)
//                   and its all-warps-inactive plane.
//   release_q     — the registered release broadcast, one cycle wide.
//   release_pin   — the grant one cycle after release_q: the cycle a lone
//                   SM's scheduler consumes it and its L1 valid vector
//                   clears, and the word a multi-SM machine's inbound pipes
//                   carry to every SM's pin.
//
// SINGLE FIRE. `fire = armed && |rdy && &(rdy | (inact & drn))`: at least one
// SM genuinely parked, every SM ready or DONE. The node arms once per epoch:
// a fire clears `armed_q` and starts a sticky per-SM record of readies seen
// low; it re-arms only once every SM's ready has fallen at least once, so
// the several cycles a release takes to clear a plane and travel back cannot
// fire it again. An all-retired machine never fires (`|rdy` is false).

class GbarSmFace : public RegisteredStage {
public:
    GbarSmFace();

    struct Inputs {
        bool all_arrived = false;    // every resident warp parked on the grid plane, at least one resident
        bool drained = false;        // the SM's drain conjunction (§6.5 minus warp inactivity)
        bool release_taken = false;  // the grant is consumed in the NEXT cycle (forces all_arrived_q low)
    };

    void evaluate(const Inputs& in);
    void commit() { commit_all(); }
    void reset() { reset_all(); }
    void step(const Inputs& in) { evaluate(in); commit(); }

    bool current_all_arrived() const { return all_arrived_q_.current(); }
    bool current_ready() const { return ready_q_.current(); }
    bool current_drained() const { return drained_q_.current(); }

private:
    Reg<bool> all_arrived_q_;
    Reg<bool> ready_q_;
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

    // The grant leaving the pin rank this cycle — consumed in this cycle by
    // a lone SM, carried to every SM's pin through the inbound pipes in a
    // multi-SM machine.
    bool current_release() const { return release_pin_.current(); }
    // The registered broadcast itself (one cycle ahead of the pin).
    bool current_release_q() const { return release_q_.current(); }
    bool current_armed() const { return armed_q_.current(); }
    // Releases fired since construction.
    uint64_t release_count() const { return release_count_; }

private:
    uint32_t num_sms_;  // config

    Reg<std::vector<bool>> rdy_q_;
    Reg<std::vector<bool>> inact_q_;
    Reg<std::vector<bool>> drn_q_;
    Reg<bool> armed_q_;
    Reg<std::vector<bool>> cleared_q_;
    Reg<bool> release_q_;
    Reg<bool> release_pin_;

    uint64_t release_count_ = 0;  // sim-instrumentation
};

} // namespace gpu_sim
