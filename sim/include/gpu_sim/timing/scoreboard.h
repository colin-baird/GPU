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
    // Per-warp outstanding-COPY counter (spec sec 2.7, 4.6.2, 8): the number
    // of CPASYNC descriptors issued by this warp whose last scratchpad write
    // has not yet committed (the copy engine's backward decrement wire).
    // Incremented at issue by the scheduler, decremented at completion by the
    // CopyEngine. It gates exactly one instruction, CPWAIT. Width bounded by
    // copy_fifo_depth (the copy-FIFO occupancy gate caps total in-flight
    // descriptors before this could overflow), and SimConfig::validate()
    // enforces copy_fifo_depth <= 255 so a legal configuration can never wrap
    // this uint8_t -- the identical coupling outstanding_tensor has. Rides
    // the same single Reg<ScoreboardBits> double-buffer with no extra enroll.
    uint8_t outstanding_copy[MAX_WARPS] = {};
    // Per-warp outstanding-LSU counter (spec sec 4.3, 5.2, 5.2.1): the number
    // of GLOBAL memory ops this warp has issued to LDST whose entry has not
    // yet completed. Incremented at issue by the scheduler; decremented by the
    // two completion events the memory path publishes -- a load's gather
    // writeback or x0 drop (sec 5.2.1), and the coalescing unit's entry-retire
    // event (sec 5.2). Both are REGISTERED, so a warp becomes re-eligible the
    // cycle AFTER its op completes. Shared-memory ops never count: they take
    // the scratchpad FIFO and touch neither structure. Width is bounded by
    // gather_entries, which the issue gate refuses at and SimConfig::validate()
    // holds well inside a uint8_t.
    uint8_t outstanding_lsu[MAX_WARPS] = {};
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
    // scheduler's TWAIT issue gate, spec sec 4.3, 8);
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

    // Outstanding-copy counter — the exact peer of the tensor counter above
    // (spec sec 8). current_* is read by the scheduler's CPWAIT scan-time
    // gate; increment fires at CPASYNC issue and decrement from the copy
    // engine's backward completion wire. A same-cycle increment/decrement for
    // the same warp composes in the staged next_ value exactly as it does for
    // the tensor counter.
    uint8_t current_outstanding_copy(WarpId warp) const {
        return bits_.current().outstanding_copy[warp];
    }

    void increment_outstanding_copy(WarpId warp) {
        ++bits_.next_mut().outstanding_copy[warp];
    }

    void decrement_outstanding_copy(WarpId warp) {
        assert(bits_.next().outstanding_copy[warp] > 0 &&
               "decrement_outstanding_copy: counter underflow");
        --bits_.next_mut().outstanding_copy[warp];
    }

    // Outstanding-LSU counter — the third member of the same family (spec sec
    // 4.3). current_* is read by the scheduler's per-warp memory issue gate;
    // increment fires at the issue of a global load or store, and the two
    // decrements arrive from the gather file (writeback or x0 drop) and the
    // coalescing unit (entry retire). Both decrement sites run before
    // Scoreboard::commit() in the tick sweep, so the counter the scheduler
    // reads next cycle already carries them.
    uint8_t current_outstanding_lsu(WarpId warp) const {
        return bits_.current().outstanding_lsu[warp];
    }

    void increment_outstanding_lsu(WarpId warp) {
        ++bits_.next_mut().outstanding_lsu[warp];
    }

    void decrement_outstanding_lsu(WarpId warp) {
        assert(bits_.next().outstanding_lsu[warp] > 0 &&
               "decrement_outstanding_lsu: counter underflow");
        --bits_.next_mut().outstanding_lsu[warp];
    }

    // Flip double-buffered state.
    void commit() { commit_all(); }

    // Seed next from current at start of cycle.
    void seed_next() { seed_all(); }

private:
    Reg<ScoreboardBits> bits_;
};

} // namespace gpu_sim
