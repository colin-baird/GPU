#pragma once

#include "runner/backend.h"
#include "gpu_sim/functional/functional_model.h"
#include <array>
#include <cstdint>

namespace gpu_sim {

// Performance simulator backend: functional and cycle-accurate timing models.
//
// A multi-SM launch runs num_sms per-SM contexts over one shared external memory
// image (spec §4.9.1, §5.4), each with its own FunctionalModel, TimingModel and Stats.
// The timing path ticks the SMs in lockstep on one machine clock (MultiSmMachine). The
// functional-only path rotates epochs: it advances every unfinished SM until it finishes
// or parks at a grid barrier, then releases every parked SM together.
class PerfSimBackend : public Backend {
public:
    int run(const ProgramImage& image, SimConfig& config,
            int argc, char* argv[]) override;
    std::string name() const override { return "perf_sim"; }

private:
    // Why the functional-only stepper handed the SM back. With no drain on this path,
    // an SM is GbarReady the moment every live warp has parked.
    enum class FunctionalStatus { Finished, GbarReady, CyclesExhausted, Panicked };

    // The functional-only stepper's per-SM state, persistent across epochs; `cycle` is
    // the cumulative count the max_cycles budget is measured against.
    struct FunctionalSmState {
        std::array<uint32_t, MAX_WARPS> pcs{};
        std::array<bool, MAX_WARPS> gbar_parked{};
        uint64_t total_instructions = 0;
        uint64_t cycle = 0;
        bool started = false;
    };

    void load_image(FunctionalModel& model, const ProgramImage& image);

    // Advance one SM's functional-only execution until it finishes, parks the
    // whole SM at a grid barrier, exhausts its budget, or panics.
    FunctionalStatus run_functional_slice(FunctionalModel& model,
                                          const SimConfig& config,
                                          uint64_t max_cycles,
                                          FunctionalSmState& state);
};

} // namespace gpu_sim
