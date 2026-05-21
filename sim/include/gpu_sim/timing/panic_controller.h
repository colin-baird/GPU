#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/functional/functional_model.h"
#include <functional>

namespace gpu_sim {

class PanicController : public RegisteredStage {
public:
    PanicController(uint32_t num_warps, WarpState* warps, FunctionalModel& func_model);

    void trigger(uint32_t warp_id, uint32_t pc);
    void evaluate();
    void reset();

    // Seed staged state from committed state at top-of-tick. Mirrors the
    // `seed_next()` helper on Scoreboard / BranchShadowTracker. Driven by
    // `TimingModel::tick()` on every tick (both panic and non-panic branches).
    void seed_next() { seed_all(); }
    // Latch staged state into committed state at end-of-tick. Mirrors the
    // `commit()` helper on Scoreboard. Ungated by design — the panic flow
    // runs independently of the writeback-stall gate.
    void commit() { commit_all(); }

    bool is_active() const { return active_.current(); }
    bool is_done() const { return done_.current(); }
    uint32_t step() const { return step_.current(); }
    uint32_t panic_warp() const { return panic_warp_.current(); }
    uint32_t panic_pc() const { return panic_pc_.current(); }
    uint32_t panic_cause() const { return panic_cause_.current(); }

    // Phase 6: replace the prior pre-evaluate set_units_drained() setter
    // (which latched live state from another stage in violation of the
    // discipline) with a wired callable. evaluate() invokes the callable
    // when it needs to query whether all execution units / opcoll / ldst
    // FIFO / writeback arbiter are drained. The callable is expected to
    // read only committed (current_*) state — the caller (TimingModel)
    // composes it from each unit's is_ready()/next_has_result() etc., which
    // are already REGISTERED accessors. Wired once at construction by
    // TimingModel; tests may also drive it directly to override the
    // drained query.
    void set_drained_query(std::function<bool()> drained_fn) {
        drained_query_ = std::move(drained_fn);
    }

private:
    uint32_t num_warps_;  // config
    WarpState* warps_;    // back-pointer
    FunctionalModel& func_model_;

    // Phase 1 (valiant-munching-pinwheel.md / Gap #1 from the
    // sparkling-dazzling-starfish.md audit): the FSM's seven previously-plain
    // fields are now `Reg<T>`s, enrolled via `register_state(...)` in the
    // constructor body. evaluate() reads current_ for the case discriminator
    // (which equals next_ at start-of-evaluate after seed_all()) and writes
    // staged transitions via set_next() / next_mut(). trigger() likewise
    // stages all seven via set_next(); the TimingModel::tick() commit phase
    // calls commit_all() (in both panic and non-panic branches) to latch the
    // staged values at the cycle boundary.
    Reg<bool> active_{false};
    Reg<bool> done_{false};
    Reg<uint32_t> step_{0};
    Reg<uint32_t> drain_cycles_{0};
    Reg<uint32_t> panic_warp_{0};
    Reg<uint32_t> panic_pc_{0};
    Reg<uint32_t> panic_cause_{0};

    // Phase 6 wiring-based drained query. nullptr-tolerant: when unset (e.g.
    // tests that never wire it), the controller treats units as drained
    // immediately so the state machine progresses without external help.
    std::function<bool()> drained_query_;

    static constexpr uint32_t MAX_DRAIN_CYCLES = 32;
};

} // namespace gpu_sim
