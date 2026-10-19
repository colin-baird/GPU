#pragma once

#include "gpu_sim/timing/reg.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gpu_sim {

// The simulator's mirror of `rtl/common/ctrl_pipe.sv`: a DEPTH-rank register
// chain carrying a word of control planes (one plane per bit) between an SM
// and the control-plane end of a multi-SM composition (spec §6.8's
// control-plane link). Every bit is delayed by exactly DEPTH cycles, so the
// order among everything one chain carries is preserved; the chain resets
// to zero, which every consumer reads as "nothing yet" (busy on an idle
// plane, no pulse on a strobe).
//
// One step per machine cycle: `current_out()` read before a cycle's step is
// the word stepped in DEPTH cycles earlier.
class CtrlPipe : public RegisteredStage {
public:
    explicit CtrlPipe(uint32_t depth) : depth_(depth) {
        if (depth < 1) throw std::invalid_argument("CtrlPipe: depth must be >= 1");
        ranks_.initialize(std::vector<uint32_t>(depth, 0u));
        register_state(&ranks_);
    }

    // The word at the chain's far end this cycle.
    uint32_t current_out() const { return ranks_.current().back(); }

    // One cycle: every rank takes its predecessor's word, rank 0 takes `d`.
    void step(uint32_t d) {
        std::vector<uint32_t>& next = ranks_.next_mut();
        for (uint32_t k = depth_ - 1; k > 0; --k) next[k] = ranks_.current()[k - 1];
        next[0] = d;
        commit_all();
    }

    void reset() {
        reset_all();
        ranks_.initialize(std::vector<uint32_t>(depth_, 0u));
    }

private:
    uint32_t depth_;  // config
    Reg<std::vector<uint32_t>> ranks_;
};

} // namespace gpu_sim
