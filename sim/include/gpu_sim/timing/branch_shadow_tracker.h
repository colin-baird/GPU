#pragma once

#include "gpu_sim/timing/reg.h"
#include "gpu_sim/types.h"
#include <array>

namespace gpu_sim {

// The per-warp branch-shadow bit (spec §4.2 "Branch handling"): REGISTERED
// state that holds a warp out of issue between a shadowing op's issue and its
// resolution. Three event-shaped writers stage into next:
//   note_branch_issued      WarpScheduler::select_rank, on BRANCH/JAL/JALR/JOIN
//   note_resolved_correctly ALUUnit, on a correct resolve (or a merge walk's end)
//   note_redirect_applied   FetchStage::apply_redirect, when the registered redirect stands
// A redirecting resolve leaves the bit set until the apply, so the scheduler
// never issues from the buffer about to be flushed. The only reader,
// current_in_flight(), sees a clear one cycle after it is staged. A set and a
// clear never meet on one warp in one cycle: the scheduler issues a shadowing
// op only while current() is false, and both clears imply current() is true.
class BranchShadowTracker : public RegisteredStage {
public:
    using ShadowBits = std::array<bool, MAX_WARPS>;

    BranchShadowTracker() {
        register_state(&shadow_);
        reset();
    }

    void reset() { reset_all(); }

    bool current_in_flight(WarpId w) const { return shadow_.current()[w]; }

    void note_branch_issued(WarpId w) { shadow_.next_mut()[w] = true; }
    void note_resolved_correctly(WarpId w) { shadow_.next_mut()[w] = false; }
    void note_redirect_applied(WarpId w) { shadow_.next_mut()[w] = false; }

    void seed_next() { seed_all(); }
    void commit() { commit_all(); }

private:
    Reg<ShadowBits> shadow_;
};

} // namespace gpu_sim
