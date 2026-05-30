#pragma once

#include "gpu_sim/types.h"
#include <cstdint>
#include <cstring>

namespace gpu_sim {

// Per-lane special-purpose accumulator register file used by VDOT8 and the
// accumulator move instructions (MOV_G2A / MOV_A2G). It is separate from the
// 32-entry GPRF (FunctionalRegisterFile): VDOT8 reads/writes its accumulator
// here instead of consuming a third GPRF read port, so VDOT8 gathers only
// rs1/rs2 from the GPRF in a single cycle.
//
// NUM_ACCUM_REGS entries per lane, indexed by accum_index (the low 4 bits of a
// 5-bit register field). Unlike the GPRF there is no r0 pinning — index 0 is a
// normal read/write accumulator.
class FunctionalAccumulatorFile {
public:
    FunctionalAccumulatorFile() { reset(); }

    void reset() {
        std::memset(accum_, 0, sizeof(accum_));
    }

    uint32_t read(WarpId warp, LaneId lane, RegIndex index) const {
        return accum_[warp][lane][index];
    }

    void write(WarpId warp, LaneId lane, RegIndex index, uint32_t value) {
        accum_[warp][lane][index] = value;
    }

private:
    uint32_t accum_[MAX_WARPS][WARP_SIZE][NUM_ACCUM_REGS];
};

} // namespace gpu_sim
