#include "gpu_sim/timing/gbar_sync_node.h"

#include <stdexcept>

namespace gpu_sim {

GbarSmFace::GbarSmFace() {
    register_state(&all_arrived_q_, &ready_q_, &drained_q_);
}

void GbarSmFace::evaluate(const Inputs& in) {
    // ready_q registers the all-arrived RANK (last cycle's predicate) with
    // this cycle's drain conjunction: the two terms reach the export one
    // rank apart, exactly as the scheduler's predicate register sits one
    // flop ahead of the SM's ready register.
    ready_q_.set_next(all_arrived_q_.current() && in.drained);
    drained_q_.set_next(in.drained);
    all_arrived_q_.set_next(in.all_arrived && !in.release_taken);
}

GbarSyncNode::GbarSyncNode(uint32_t num_sms) : num_sms_(num_sms) {
    if (num_sms < 1) {
        throw std::invalid_argument("GbarSyncNode: num_sms must be at least 1");
    }
    rdy_q_.initialize(std::vector<bool>(num_sms, false));
    inact_q_.initialize(std::vector<bool>(num_sms, false));
    drn_q_.initialize(std::vector<bool>(num_sms, false));
    cleared_q_.initialize(std::vector<bool>(num_sms, false));
    // Reset leaves the node ARMED, so the first epoch's join fires without
    // waiting for a ready fall nobody could produce.
    armed_q_.initialize(true);
    register_state(&rdy_q_, &inact_q_, &drn_q_, &armed_q_, &cleared_q_,
                   &release_q_, &release_pin_);
}

void GbarSyncNode::evaluate(const std::vector<Inputs>& in) {
    if (in.size() != num_sms_) {
        throw std::invalid_argument("GbarSyncNode: one input per SM required");
    }
    const std::vector<bool>& rdy = rdy_q_.current();
    const std::vector<bool>& inact = inact_q_.current();
    const std::vector<bool>& drn = drn_q_.current();

    bool any_ready = false;
    bool all_ready_or_done = true;
    for (uint32_t s = 0; s < num_sms_; ++s) {
        any_ready = any_ready || rdy[s];
        all_ready_or_done = all_ready_or_done && (rdy[s] || (inact[s] && drn[s]));
    }
    const bool fire = armed_q_.current() && any_ready && all_ready_or_done;

    // The grant reaches the SM pins one rank after the broadcast register.
    release_pin_.set_next(release_q_.current());
    release_q_.set_next(fire);

    if (fire) {
        ++release_count_;
        armed_q_.set_next(false);
        // Start the epoch's re-arm record from this cycle's view: an SM
        // already not-ready (a retired one) is cleared at once.
        std::vector<bool> cleared(num_sms_);
        for (uint32_t s = 0; s < num_sms_; ++s) cleared[s] = !rdy[s];
        cleared_q_.set_next(cleared);
    } else if (!armed_q_.current()) {
        std::vector<bool> cleared_now(num_sms_);
        bool all_cleared = true;
        for (uint32_t s = 0; s < num_sms_; ++s) {
            cleared_now[s] = cleared_q_.current()[s] || !rdy[s];
            all_cleared = all_cleared && cleared_now[s];
        }
        cleared_q_.set_next(cleared_now);
        if (all_cleared) armed_q_.set_next(true);
    }

    // Capture this cycle's SM planes into the input ranks.
    std::vector<bool> next_rdy(num_sms_);
    std::vector<bool> next_inact(num_sms_);
    std::vector<bool> next_drn(num_sms_);
    for (uint32_t s = 0; s < num_sms_; ++s) {
        next_rdy[s] = in[s].ready;
        next_inact[s] = in[s].inactive;
        next_drn[s] = in[s].drained;
    }
    rdy_q_.set_next(next_rdy);
    inact_q_.set_next(next_inact);
    drn_q_.set_next(next_drn);
}

} // namespace gpu_sim
