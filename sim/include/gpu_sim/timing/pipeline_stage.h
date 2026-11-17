#pragma once

namespace gpu_sim {

class PipelineStage {
public:
    virtual ~PipelineStage() = default;
    // READY/STALL outputs are `const` accessors over the stage's committed
    // (current_*) state (resources/timing_discipline.md).
    virtual void evaluate() = 0;
    virtual void commit() = 0;
    virtual void reset() = 0;
};

} // namespace gpu_sim
