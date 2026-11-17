#pragma once

#include "gpu_sim/timing/reg.h"
#include "gpu_sim/types.h"
#include <cassert>

namespace gpu_sim {

// The whole scoreboard as one value, held in a single Reg. Each uint8_t counter is bounded by
// a FIFO or entry count that SimConfig::validate() caps at 255.
struct ScoreboardBits {
    bool pending[MAX_WARPS][NUM_REGS] = {};
    // TMMA/TMEMLD/TMEMZ ops issued and not yet completed (spec §4.6.1, §8); bounded by
    // tensor_fifo_depth.
    uint8_t outstanding_tensor[MAX_WARPS] = {};
    // CPASYNC descriptors whose last scratchpad write has not committed (spec §2.7, §4.6.2);
    // gates CPWAIT. Bounded by copy_fifo_depth.
    uint8_t outstanding_copy[MAX_WARPS] = {};
    // Global memory ops issued to LDST and not yet completed (spec §4.3, §5.2, §5.2.1); shared
    // memory ops never count. Bounded by gather_entries.
    uint8_t outstanding_lsu[MAX_WARPS] = {};
};

// Per-warp register-pending bits and outstanding-op counters (spec §4.3, §8), mirroring
// rtl/core/scoreboard.sv. The scheduler reads committed state through current_*; issue and
// completion events stage into next, so a same-cycle increment and decrement for one warp
// compose in any order. x0 is never pending.
class Scoreboard : public RegisteredStage {
public:
    Scoreboard() {
        register_state(&bits_);
        reset();
    }

    void reset() { reset_all(); }

    bool current_pending(WarpId warp, RegIndex reg) const {
        if (reg == 0) return false;
        return bits_.current().pending[warp][reg];
    }

    void set_pending(WarpId warp, RegIndex reg) {
        if (reg == 0) return;
        bits_.next_mut().pending[warp][reg] = true;
    }

    void clear_pending(WarpId warp, RegIndex reg) {
        if (reg == 0) return;
        bits_.next_mut().pending[warp][reg] = false;
    }

    // Read by the TWAIT issue gate.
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

    // Read by the CPWAIT issue gate; incremented at CPASYNC issue.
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

    // Read by the per-warp memory issue gate. Decremented by the gather file (writeback or x0
    // drop) and the coalescing unit (entry retire), both before commit() in the tick.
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

    void commit() { commit_all(); }

    // Seed next from current at start of cycle.
    void seed_next() { seed_all(); }

private:
    Reg<ScoreboardBits> bits_;
};

} // namespace gpu_sim
