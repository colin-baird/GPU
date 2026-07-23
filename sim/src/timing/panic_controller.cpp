#include "gpu_sim/timing/panic_controller.h"

namespace gpu_sim {

PanicController::PanicController(uint32_t num_warps, WarpState* warps,
                                 FunctionalModel& func_model)
    : num_warps_(num_warps), warps_(warps), func_model_(func_model) {
    // Enroll the FSM Regs so seed_all() / commit_all() / reset_all() drive
    // them uniformly. The member initializers above seeded both halves of
    // each Reg, so no explicit reset is required here.
    register_state(&active_, &done_, &step_, &drain_cycles_,
                   &panic_warp_, &panic_pc_, &panic_cause_);
}

void PanicController::trigger_functional(uint32_t warp_id, uint32_t pc,
                                         uint32_t cause) {
    active_.set_next(true);
    done_.set_next(false);
    // Every fault registers inside FunctionalModel::execute() at issue (spec
    // §4.8, contract §1): a divergence fault (cause 0x3-0x6) or an EBREAK
    // (r31-lane-0 cause) has already read the offending architectural state and
    // latched panic_cause_ via FunctionalModel::latch_panic before this trigger
    // runs. The FSM therefore starts directly at the drain step (2), preserving
    // the already-latched cause for host diagnostics rather than re-deriving it.
    step_.set_next(2);
    drain_cycles_.set_next(0);
    panic_warp_.set_next(warp_id);
    panic_pc_.set_next(pc);
    panic_cause_.set_next(cause);
}

void PanicController::evaluate() {
    // Cross-cycle committed-state reads. After seed_all() at top-of-tick,
    // next_ == current_, so the case dispatch is equivalent either way; we
    // use current() to make the cross-cycle semantics explicit.
    if (!active_.current() || done_.current()) return;

    switch (step_.current()) {
    case 2: {
        // Drain already-dispatched work until the machine is quiescent.
        // Query the wired callable; when unwired (test fixtures that don't
        // supply one), treat as drained so the state machine progresses.
        // drain_cycles_ is staged via next_mut() — read the seeded next_
        // (== current_ at entry) and increment in place.
        const uint32_t new_drain = drain_cycles_.next() + 1;
        drain_cycles_.set_next(new_drain);
        const bool drained = drained_query_ ? drained_query_() : true;
        if (drained || new_drain >= MAX_DRAIN_CYCLES) {
            step_.set_next(3);
        }
        break;
    }
    case 3:
        // Halt the full SM once the pipeline has drained.
        // active_ is Reg<bool>; stage next-cycle's deactivation for every
        // warp. In the panic flow fetch.evaluate() does not run, so the
        // deactivation_request_ Wire is not needed here —
        // TimingModel::tick()'s panic branch commits warps_[w].active_ in
        // its commit phase and the staged-false becomes current_=false in
        // time for the post-commit snapshot to observe an inactive warp.
        // Subsequent panic ticks (which re-run panic_->evaluate at step 3
        // if not yet done) repeat the staged write idempotently.
        for (uint32_t w = 0; w < num_warps_; ++w) {
            warps_[w].active_.set_next(false);
        }
        done_.set_next(true);
        break;
    }
}

void PanicController::reset() {
    // Delegate to reset_all(), clearing both halves of all enrolled Regs
    // uniformly. A post-reset snapshot of "last panic info" reads zero.
    reset_all();
    // drained_query_ is not cleared; it represents wiring, not transient
    // state, and is owned by the construction-time setup.
}

} // namespace gpu_sim
