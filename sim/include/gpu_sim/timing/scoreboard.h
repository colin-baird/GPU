#pragma once

#include "gpu_sim/timing/reg.h"
#include "gpu_sim/types.h"

namespace gpu_sim {

// POD wrapping the whole per-warp register-pending bit array as one value, so
// it can be held in a single Reg<T> (whole-array wrapping — not per-element
// Reg<bool>). A Reg<ScoreboardBits> copy compiles to the same array copy the
// hand-rolled double-buffer did.
struct ScoreboardBits {
    bool pending[MAX_WARPS][NUM_REGS] = {};
    // Parallel pending bits for the special-purpose accumulator register file
    // (VDOT8 / MOV_G2A / MOV_A2G). Tracked independently of the GPRF pending
    // array above, so a VDOT8 accumulator write never stalls a GPRF reader and
    // vice versa. Lives inside the same ScoreboardBits POD, so it rides the
    // existing single Reg<ScoreboardBits> double-buffer with no extra enroll.
    bool pending_accum[MAX_WARPS][NUM_ACCUM_REGS] = {};
};

class Scoreboard : public RegisteredStage {
public:
    Scoreboard() {
        register_state(&bits_);
        reset();
    }

    // Reset BOTH committed and staged state (Reg::reset() clears both slots).
    void reset() { reset_all(); }

    // Read from current state (used by scheduler)
    bool current_pending(WarpId warp, RegIndex reg) const {
        if (reg == 0) return false;
        return bits_.current().pending[warp][reg];
    }

    // Write to next state (used by issue and writeback)
    void set_pending(WarpId warp, RegIndex reg) {
        if (reg == 0) return;
        bits_.next_mut().pending[warp][reg] = true;
    }

    void clear_pending(WarpId warp, RegIndex reg) {
        if (reg == 0) return;
        bits_.next_mut().pending[warp][reg] = false;
    }

    // Accumulator-file pending bits — same REGISTERED double-buffer discipline
    // as the GPRF trio above, but with NO r0 special-case (the accumulator file
    // has no hardwired-zero index). current_* reads committed state (scheduler
    // hazard check); set_*/clear_* write the next slot (issue / writeback).
    bool current_accum_pending(WarpId warp, RegIndex index) const {
        return bits_.current().pending_accum[warp][index];
    }

    void set_accum_pending(WarpId warp, RegIndex index) {
        bits_.next_mut().pending_accum[warp][index] = true;
    }

    void clear_accum_pending(WarpId warp, RegIndex index) {
        bits_.next_mut().pending_accum[warp][index] = false;
    }

    // Flip double-buffered state.
    void commit() { commit_all(); }

    // Seed next from current at start of cycle.
    void seed_next() { seed_all(); }

private:
    Reg<ScoreboardBits> bits_;
};

} // namespace gpu_sim
