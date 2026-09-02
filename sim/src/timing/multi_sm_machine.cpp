#include "gpu_sim/timing/multi_sm_machine.h"

#include <stdexcept>

namespace gpu_sim {

MultiSmMachine::MultiSmMachine(std::vector<MultiSmSlot> sms)
    : sms_(std::move(sms)),
      finished_(sms_.size(), false),
      faces_(sms_.size()),
      node_(static_cast<uint32_t>(sms_.size())) {
    if (sms_.empty()) {
        throw std::invalid_argument("MultiSmMachine: at least one SM required");
    }
    for (const MultiSmSlot& s : sms_) {
        if (s.timing == nullptr || s.model == nullptr || s.memory == nullptr ||
            s.stats == nullptr) {
            throw std::invalid_argument("MultiSmMachine: every slot needs all four members");
        }
    }
}

bool MultiSmMachine::tick() {
    const uint32_t n = num_sms();
    bool any_ticked = false;
    cycle_++;

    // 1. The grant standing at the pins this cycle is consumed before the
    //    tick: the released warps are eligible in this very cycle and the
    //    L1 valid vector clears at its edge.
    const bool release = node_.current_release();
    if (release) {
        for (uint32_t s = 0; s < n; ++s) {
            if (!finished_[s]) sms_[s].timing->release_gbarrier();
        }
    }

    // 2. Every unfinished SM ticks. After a panic only the faulting SM runs
    //    (its panic drain); the others hold where they are.
    for (uint32_t s = 0; s < n; ++s) {
        if (finished_[s]) continue;
        if (panicked_ && s != panicked_sm_) continue;
        MultiSmSlot& slot = sms_[s];
        // The parked/ready-wait census reads the state the tick starts from.
        if (slot.timing->current_gbarrier_all_arrived()) {
            slot.stats->gbarrier_parked_cycles++;
            if (faces_[s].current_ready()) slot.stats->gbarrier_ready_wait_cycles++;
        }
        const bool more = slot.timing->tick();
        any_ticked = true;
        if (!panicked_ && slot.model->is_panicked()) {
            panicked_ = true;
            panicked_sm_ = s;
        }
        if (!more && slot.memory->current_port_idle()) {
            finished_[s] = true;
        }
    }
    // The shared fabric advances through the cycle every SM just ticked:
    // its AXI-domain ticks see the commands every SM pushed at this edge.
    if (fabric_ != nullptr) fabric_->tick_after_sm_cycle();

    // 3. The join's registered ranks: the node over last cycle's captured
    //    planes, then the capture of this cycle's, then each export face.
    std::vector<GbarSyncNode::Inputs> in(n);
    for (uint32_t s = 0; s < n; ++s) {
        const bool seam_idle = sms_[s].memory->current_port_idle();
        in[s].ready = faces_[s].current_ready() && seam_idle;
        in[s].drained = faces_[s].current_drained() && seam_idle;
        in[s].inactive = sms_[s].timing->current_all_warps_inactive();
    }
    node_.step(in);
    for (uint32_t s = 0; s < n; ++s) {
        GbarSmFace::Inputs fi;
        fi.all_arrived = sms_[s].timing->current_gbarrier_all_arrived();
        fi.drained = sms_[s].timing->current_gbarrier_drained();
        fi.release_taken = node_.current_release();
        faces_[s].step(fi);
    }

    if (panicked_) return !finished_[panicked_sm_];
    return any_ticked;
}

MultiSmMachine::Status MultiSmMachine::run(uint64_t max_cycles) {
    while (tick()) {
        if (max_cycles > 0 && cycle_ >= max_cycles) {
            bool all_done = true;
            for (uint32_t s = 0; s < num_sms(); ++s) all_done = all_done && finished_[s];
            if (panicked_) return Status::Panicked;
            if (!all_done) return Status::CyclesExhausted;
            return Status::Finished;
        }
    }
    return panicked_ ? Status::Panicked : Status::Finished;
}

} // namespace gpu_sim
