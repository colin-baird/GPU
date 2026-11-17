#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/timing/instruction_buffer.h"
#include "gpu_sim/timing/reg.h"

namespace gpu_sim {

// Per-warp hardware state. Fetch is the sole writer of `pc_`. `active_` is
// cleared by ECALL retirement (spec §6.5; carried to fetch by
// TimingModel::deactivation_request_) and by the panic drain (spec §4.8.1).
// seed_next() / commit() step both Regs; TimingModel::tick() calls them for
// every warp each tick, and fixtures that drive FetchStage or WarpScheduler
// directly call them the same way. Not a RegisteredStage, so the struct stays
// movable for `std::vector<WarpState>`.
struct WarpState {
    Reg<uint32_t> pc_;      // timing-naming-allow: stepped by seed_next()/commit() below
    Reg<bool> active_;      // timing-naming-allow: stepped by seed_next()/commit() below
    InstructionBuffer instr_buffer;

    explicit WarpState(uint32_t buffer_depth = 3) : instr_buffer(buffer_depth) {}

    void reset(uint32_t start_pc) {
        pc_.initialize(start_pc);
        active_.initialize(true);
        instr_buffer.reset();
    }

    void seed_next() {
        pc_.seed();
        active_.seed();
    }

    void commit() {
        pc_.commit();
        active_.commit();
    }
};

} // namespace gpu_sim
