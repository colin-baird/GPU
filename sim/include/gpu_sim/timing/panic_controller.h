#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include <functional>

namespace gpu_sim {

class PanicController : public RegisteredStage {
public:
    // Drain-step escape hatch (spec §4.8.1 step 5). The bound must exceed
    // every LEGITIMATE in-flight completion, or the timeout flag loses its
    // "stuck unit" meaning: the longest is a worst-case divide ISSUED on the
    // drain-start cycle — its face lands 2 registered edges later, compute
    // occupies kDivideWorstCompute + 2 cycles (the face, the operand SELECT
    // cycle, and the group schedule), the PUSH stage one more, and the
    // idle-port drain one more (the drained pipeline leaves the writeback
    // port free, so the result leaves opportunistically), ~279 cycles in
    // all; the +12 leaves ~5 cycles of true margin. Panic is a fatal path,
    // so the bound prices halt latency only.
    static constexpr uint32_t MAX_DRAIN_CYCLES = kDivideWorstCompute + 12;

    PanicController(uint32_t num_warps, WarpState* warps,
                    FunctionalModel& func_model, Stats& stats);

    // Trigger the panic FSM for a fault the FUNCTIONAL model already detected
    // and latched at issue -- a uniform-only op under a partial mask, a
    // non-uniform JALR, a reconvergence-stack overflow, a divergent branch with
    // no armed SETRPC (spec sec 2.6 / 4.8.3), or an EBREAK (r31-lane-0 cause).
    // Every fault registers inside FunctionalModel::execute() at issue
    // (spec §4.8, contract §1), so the cause is already latched by
    // FunctionalModel::latch_panic before this call; the FSM starts the drain
    // directly at step 2, preserving the latched cause for host diagnostics.
    void trigger_functional(uint32_t warp_id, uint32_t pc, uint32_t cause);
    void evaluate();
    void reset();

    // Seed staged state from committed state at top-of-tick. Mirrors the
    // `seed_next()` helper on Scoreboard / BranchShadowTracker. Driven by
    // `TimingModel::tick()` on every tick (both panic and non-panic branches).
    void seed_next() { seed_all(); }
    // Latch staged state into committed state at end-of-tick. Mirrors the
    // `commit()` helper on Scoreboard. Ungated by design — the panic flow
    // runs independently of the writeback-stall gate. Also records the
    // drain-timeout stat (a Stats side effect belongs in commit(), never
    // evaluate() — coding standard § "Stats increments belong in commit()").
    void commit();

    bool is_active() const { return active_.current(); }
    bool is_done() const { return done_.current(); }
    uint32_t step() const { return step_.current(); }
    uint32_t panic_warp() const { return panic_warp_.current(); }
    uint32_t panic_pc() const { return panic_pc_.current(); }
    uint32_t panic_cause() const { return panic_cause_.current(); }

    // True iff the drain step reached MAX_DRAIN_CYCLES without the pipeline
    // ever going quiescent — the escape-hatch halt (§4.8.1 step 5, defect D9),
    // distinct from a clean drain. Stays false on a normal drain-then-halt.
    // Exposed for tests; the runner surfaces the same signal via the
    // `panic_drain_timeout` Stats field this controller sets in commit().
    bool drain_timed_out() const { return drain_timed_out_.current(); }

    // Wired callable used by evaluate() to query whether all execution units
    // / opcoll / ldst FIFO / writeback arbiter are drained. The caller
    // (TimingModel::execution_units_drained) composes it from each unit's
    // `current_busy()` / `current_has_result()` / `current_fifo_empty()`
    // (REGISTERED accessors) and the writeback arbiter's `next_busy()`
    // (COMBINATIONAL-backward Wire). Wired once at construction by
    // TimingModel; tests may also drive it directly to override the drained
    // query.
    void set_drained_query(std::function<bool()> drained_fn) {
        drained_query_ = std::move(drained_fn);
    }

private:
    uint32_t num_warps_;  // config
    WarpState* warps_;    // back-pointer
    FunctionalModel& func_model_;
    Stats& stats_;        // back-pointer

    // The FSM's seven fields are `Reg<T>`s, enrolled via
    // `register_state(...)` in the constructor body. evaluate() reads
    // current_ for the case discriminator (which equals next_ at
    // start-of-evaluate after seed_all()) and writes staged transitions via
    // set_next() / next_mut(). trigger_functional() likewise stages all seven
    // via set_next() (step_ = 2, the drain step); the TimingModel::tick()
    // commit phase calls commit_all() (in both panic and non-panic branches)
    // to latch the staged values at the cycle boundary.
    Reg<bool> active_{false};
    Reg<bool> done_{false};
    Reg<uint32_t> step_{0};
    Reg<uint32_t> drain_cycles_{0};
    Reg<uint32_t> panic_warp_{0};
    Reg<uint32_t> panic_pc_{0};
    Reg<uint32_t> panic_cause_{0};
    // Latched true when the drain step exits via the MAX_DRAIN_CYCLES
    // escape hatch (a stuck unit) rather than a clean quiescence.
    Reg<bool> drain_timed_out_{false};

    // Wiring-based drained query. nullptr-tolerant: when unset (e.g. tests
    // that never wire it), the controller treats units as drained
    // immediately so the state machine progresses without external help.
    std::function<bool()> drained_query_;
};

} // namespace gpu_sim
