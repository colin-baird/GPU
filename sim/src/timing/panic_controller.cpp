#include "gpu_sim/timing/panic_controller.h"

namespace gpu_sim {

PanicController::PanicController(uint32_t num_warps, WarpState* warps,
                                 FunctionalModel& func_model, Stats& stats)
    : num_warps_(num_warps), warps_(warps), func_model_(func_model),
      stats_(stats) {
    register_state(&active_, &done_, &step_, &drain_cycles_,
                   &panic_warp_, &panic_pc_, &panic_cause_, &drain_timed_out_);
}

void PanicController::trigger_functional(uint32_t warp_id, uint32_t pc,
                                         uint32_t cause) {
    active_.set_next(true);
    done_.set_next(false);
    // The cause is already latched at issue, so the FSM starts at the drain.
    step_.set_next(2);
    drain_cycles_.set_next(0);
    panic_warp_.set_next(warp_id);
    panic_pc_.set_next(pc);
    panic_cause_.set_next(cause);
}

void PanicController::evaluate() {
    if (!active_.current() || done_.current()) return;

    switch (step_.current()) {
    case 2: {
        // Drain already-dispatched work until the machine is quiescent.
        const uint32_t new_drain = drain_cycles_.next() + 1;
        drain_cycles_.set_next(new_drain);
        const bool drained = drained_query_ ? drained_query_() : true;
        if (drained || new_drain >= MAX_DRAIN_CYCLES) {
            step_.set_next(3);
            if (!drained) {
                drain_timed_out_.set_next(true);
            }
        }
        break;
    }
    case 3:
        // Halt: deactivate every warp. Fetch does not run in the panic
        // branch, so staging active_ directly suffices; tick()'s panic branch
        // commits it.
        for (uint32_t w = 0; w < num_warps_; ++w) {
            warps_[w].active_.set_next(false);
        }
        done_.set_next(true);
        break;
    }
}

void PanicController::commit() {
    commit_all();
    if (drain_timed_out_.current()) {
        stats_.panic_drain_timeout = true;
    }
}

void PanicController::reset() {
    reset_all();
    // drained_query_ is wiring and survives reset.
}

} // namespace gpu_sim
