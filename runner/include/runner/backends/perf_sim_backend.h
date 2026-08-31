#pragma once

#include "runner/backend.h"
#include "gpu_sim/functional/functional_model.h"
#include <array>
#include <cstdint>

namespace gpu_sim {

// Performance simulator backend: functional and cycle-accurate timing models.
//
// A multi-SM launch runs as num_sms per-SM contexts in EPOCH ROTATION over one
// shared external memory image (spec §4.9.1, §5.4). Each context keeps its own
// FunctionalModel, TimingModel and Stats for the whole run; a rotation advances
// every unfinished SM until it either finishes or parks at a grid barrier, and
// the release is granted to every ready SM together before the next rotation.
// At the default num_sms = 1 the rotation is one context run once.
class PerfSimBackend : public Backend {
public:
    int run(const ProgramImage& image, SimConfig& config,
            int argc, char* argv[]) override;
    std::string name() const override { return "perf_sim"; }

private:
    // Why the functional-only stepper handed the SM back. The peer of
    // TimingModel::RunStatus, with the same meanings; there is no drain to wait
    // on here, so an SM is ready the moment every live warp has parked.
    enum class FunctionalStatus { Finished, GbarReady, CyclesExhausted, Panicked };

    // The functional-only stepper's per-SM state, persistent across epochs: the
    // per-warp PCs and grid-barrier parks, the instruction count, and the
    // cumulative cycle the max_cycles budget is measured against.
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
