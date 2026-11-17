#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include <functional>

namespace gpu_sim {

// The SM panic FSM (spec §4.8.1): starts at the drain step for a fault the
// functional model latched at issue, drains in-flight work, then deactivates
// every warp and halts. step_ is 2 while draining and 3 at the halt.
// TimingModel::tick() calls seed_next() and commit() every tick, in both the
// panic and non-panic branches; commit() is never gated by the writeback stall.
class PanicController : public RegisteredStage {
public:
    // Drain-step escape hatch (spec §4.8.1 step 5). It must exceed the longest
    // legitimate completion, a worst-case divide issued as the drain starts:
    // kIssueToWritebackOffset[DIVIDE] = kDivideWorstCompute + 7 cycles.
    static constexpr uint32_t MAX_DRAIN_CYCLES = kDivideWorstCompute + 12;

    PanicController(uint32_t num_warps, WarpState* warps,
                    FunctionalModel& func_model, Stats& stats);

    // Starts the FSM at the drain step for a fault FunctionalModel::execute()
    // already latched at issue (spec §4.8.4), recording its warp, PC and cause.
    void trigger_functional(uint32_t warp_id, uint32_t pc, uint32_t cause);
    void evaluate();
    void reset();

    void seed_next() { seed_all(); }
    // Also records the panic_drain_timeout stat.
    void commit();

    bool is_active() const { return active_.current(); }
    bool is_done() const { return done_.current(); }
    uint32_t step() const { return step_.current(); }
    uint32_t panic_warp() const { return panic_warp_.current(); }
    uint32_t panic_pc() const { return panic_pc_.current(); }
    uint32_t panic_cause() const { return panic_cause_.current(); }

    // True iff the drain step reached MAX_DRAIN_CYCLES without the pipeline
    // going quiescent (spec §4.8.1 step 5); false after a clean drain.
    bool drain_timed_out() const { return drain_timed_out_.current(); }

    // The drain-complete query; TimingModel wires
    // TimingModel::execution_units_drained(). Unset, the drain completes at
    // once, as fixtures that never wire it rely on.
    void set_drained_query(std::function<bool()> drained_fn) {
        drained_query_ = std::move(drained_fn);
    }

private:
    uint32_t num_warps_;  // config
    WarpState* warps_;    // back-pointer
    FunctionalModel& func_model_;
    Stats& stats_;        // back-pointer

    Reg<bool> active_{false};
    Reg<bool> done_{false};
    Reg<uint32_t> step_{0};
    Reg<uint32_t> drain_cycles_{0};
    Reg<uint32_t> panic_warp_{0};
    Reg<uint32_t> panic_pc_{0};
    Reg<uint32_t> panic_cause_{0};
    // Set when the drain step exits via the MAX_DRAIN_CYCLES escape hatch.
    Reg<bool> drain_timed_out_{false};

    std::function<bool()> drained_query_;
};

} // namespace gpu_sim
