#pragma once

#include "gpu_sim/timing/reg.h"
#include "gpu_sim/types.h"
#include <cassert>

namespace gpu_sim {

// POD wrapping the whole per-warp register-pending bit array as one value, so
// it can be held in a single Reg<T> (whole-array wrapping — not per-element
// Reg<bool>). A Reg<ScoreboardBits> copy compiles to the same array copy the
// hand-rolled double-buffer did.
struct ScoreboardBits {
    bool pending[MAX_WARPS][NUM_REGS] = {};
    // Per-warp outstanding-tensor counter (spec sec 4.6.1, 7.1, 8): the
    // number of TMEM-writing ops (TMMA/TMEMLD/TMEMZ) issued by this warp that
    // have not yet had their completion (backward decrement wire from the
    // tensor orchestrator) fire. Incremented at issue by the scheduler,
    // decremented at completion by the TensorUnit. Width bounded by
    // tensor_fifo_depth (the FIFO-occupancy gate caps total in-flight ops
    // before this could overflow), and SimConfig::validate() enforces
    // tensor_fifo_depth <= 255 so a legal configuration can never wrap
    // this uint8_t. Lives inside
    // the same ScoreboardBits POD, so it rides the existing single
    // Reg<ScoreboardBits> double-buffer with no extra enroll.
    uint8_t outstanding_tensor[MAX_WARPS] = {};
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

    // Outstanding-tensor counter — same REGISTERED double-buffer discipline as
    // the GPRF pending bits above. current_* reads committed state (the
    // scheduler's TMEMRD auto-interlock / TWAIT gate, spec sec 4.3, 8);
    // increment/decrement write the next slot. A same-cycle increment (a new
    // TMMA/TMEMLD/TMEMZ issuing) and decrement (an older one's completion
    // firing) for the same warp compose correctly: both mutate next_mut() in
    // place, so evaluate-order within the cycle does not matter.
    uint8_t current_outstanding_tensor(WarpId warp) const {
        return bits_.current().outstanding_tensor[warp];
    }

    void increment_outstanding_tensor(WarpId warp) {
        ++bits_.next_mut().outstanding_tensor[warp];
    }

    void decrement_outstanding_tensor(WarpId warp) {
        assert(bits_.next().outstanding_tensor[warp] > 0 &&
               "decrement_outstanding_tensor: counter underflow");
        --bits_.next_mut().outstanding_tensor[warp];
    }

    // Flip double-buffered state.
    void commit() { commit_all(); }

    // Seed next from current at start of cycle.
    void seed_next() { seed_all(); }

private:
    Reg<ScoreboardBits> bits_;
};

} // namespace gpu_sim
