#include "gpu_sim/timing/multi_sm_machine.h"

#include <stdexcept>

namespace gpu_sim {

MultiSmMachine::MultiSmMachine(std::vector<MultiSmSlot> sms, uint32_t link_stages)
    : sms_(std::move(sms)),
      launched_(sms_.size(), false),
      finished_(sms_.size(), false),
      inhibited_(sms_.size(), false),
      faces_(sms_.size()),
      csr_panicked_(1),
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
    // Each direction of an SM's control pipe pair is a DEPTH = 1 capture
    // rank at the control-plane end plus link_stages free ranks (`soc_top`
    // defines its CTL_STAGES as LINK_STAGES). The seam term is registered
    // once at the control-plane end.
    for (size_t s = 0; s < sms_.size(); ++s) {
        ctl_in_.push_back(std::make_unique<CtrlPipe>(link_stages + 1));
        ctl_out_.push_back(std::make_unique<CtrlPipe>(link_stages + 1));
        seam_idle_.push_back(std::make_unique<CtrlPipe>(1));
    }
}

bool MultiSmMachine::tick() {
    const uint32_t n = num_sms();
    cycle_++;

    // 1. The pins this cycle, at the inbound pipes' SM ends.
    std::vector<uint32_t> pins(n);
    for (uint32_t s = 0; s < n; ++s) {
        pins[s] = ctl_in_[s]->current_out();
        if ((pins[s] & kInLaunch) != 0) launched_[s] = true;
        // The inhibit halts an SM that did not fault; a faulting SM runs its
        // own panic drain to the end.
        if ((pins[s] & kInInhibit) != 0 && !sms_[s].model->is_panicked()) {
            inhibited_[s] = true;
        }
    }
    // The grant standing at the pin is consumed before the tick: the
    // released warps are eligible in this very cycle and the L1 valid vector
    // clears at its edge. A panicked SM is halting, not synchronizing.
    for (uint32_t s = 0; s < n; ++s) {
        if ((pins[s] & kInGrant) != 0 && launched_[s] && !finished_[s] &&
            !inhibited_[s] && !sms_[s].model->is_panicked()) {
            sms_[s].timing->release_gbarrier();
        }
    }

    // 2. Every launched, unfinished, uninhibited SM ticks. Two of the planes
    //    the control-plane end samples this cycle are read off the state the
    //    cycle starts from, before the tick: the SM's panic report face (a
    //    register — a fault latched at issue in cycle t reports from t + 1)
    //    and the port seam's live idle (`soc_top`'s `seam_far_idle`, a
    //    reduction over the link's and the splitter's registers as they
    //    stand this cycle, which the seam register then captures).
    std::vector<bool> panic_face(n);
    std::vector<bool> seam_live(n);
    for (uint32_t s = 0; s < n; ++s) {
        MultiSmSlot& slot = sms_[s];
        panic_face[s] = slot.model->is_panicked();
        seam_live[s] = slot.memory->current_port_idle();
        if (!launched_[s] || finished_[s] || inhibited_[s]) continue;
        // The parked/ready-wait census reads the state the tick starts from.
        if (slot.timing->current_gbarrier_all_arrived()) {
            slot.stats->gbarrier_parked_cycles++;
            if (faces_[s].current_ready()) slot.stats->gbarrier_ready_wait_cycles++;
        }
        // tick() returns false on the SM's DONE (current_sm_done(), the
        // plane exported below) with its port seam idle — or, on a panicked
        // SM, when its panic drain ends, which need not wait for the seam, so
        // the seam's idle is required here too.
        const bool more = slot.timing->tick();
        if (!panicked_ && slot.model->is_panicked()) {
            panicked_ = true;
            panicked_sm_ = s;
        }
        if (!more && slot.memory->current_port_idle()) finished_[s] = true;
    }
    // The shared fabric advances through the cycle every SM just ticked:
    // its AXI-domain ticks see the commands every SM pushed at this edge.
    if (fabric_ != nullptr) fabric_->tick_after_sm_cycle();

    // 3. The control-plane end, over the pipes' far ends and the registered
    //    seam terms as they stand this cycle.
    std::vector<GbarSyncNode::Inputs> in(n);
    bool all_done = true;
    bool any_panic = false;
    for (uint32_t s = 0; s < n; ++s) {
        const uint32_t planes = ctl_out_[s]->current_out();
        const bool seam_idle = seam_idle_[s]->current_out() != 0;
        in[s].ready = (planes & kOutReady) != 0 && seam_idle;
        in[s].drained = (planes & kOutDrained) != 0 && seam_idle;
        in[s].inactive = (planes & kOutInactive) != 0;
        all_done = all_done && (planes & kOutDone) != 0 && seam_idle;
        any_panic = any_panic || (planes & kOutPanic) != 0;
    }
    // The grant leaving the node's pin rank this cycle is the word the
    // inbound pipes carry to every SM.
    const bool grant = node_.current_release();
    node_.step(in);
    // The CSR's PANICKED state is entered off the first piped panic plane
    // and held; its registered decode is the issue inhibit it drives.
    const bool inhibit = csr_panicked_.current_out() != 0;
    csr_panicked_.step((any_panic || inhibit) ? 1u : 0u);
    if (all_done && !panicked_) done_ = true;

    for (uint32_t s = 0; s < n; ++s) {
        uint32_t word = 0;
        if (cycle_ == 1) word |= kInLaunch;
        if (grant) word |= kInGrant;
        if (inhibit) word |= kInInhibit;
        ctl_in_[s]->step(word);
    }
    for (uint32_t s = 0; s < n; ++s) {
        TimingModel& t = *sms_[s].timing;
        uint32_t word = 0;
        if (faces_[s].current_ready()) word |= kOutReady;
        if (faces_[s].current_drained()) word |= kOutDrained;
        // A faulted SM never presents retired: the RTL `sm_top` has no panic
        // drain, so its warps stay resident until the inhibit stops them, and
        // a join reading the timing model's panic drain as §6.5's DONE would
        // fire a release the program never reached (§4.9.1: the barrier adds
        // no escape path).
        const bool faulted = sms_[s].model->is_panicked();
        if (t.current_all_warps_inactive() && !faulted) word |= kOutInactive;
        if (launched_[s] && t.current_sm_done() && !faulted) word |= kOutDone;
        if (panic_face[s]) word |= kOutPanic;
        ctl_out_[s]->step(word);
        seam_idle_[s]->step(seam_live[s] ? 1u : 0u);
    }
    // Each SM's export face registers this cycle's committed terms; the
    // all-arrived rank is forced low on the cycle before a grant reaches the
    // pin, so the node's re-arm always sees the ready fall.
    for (uint32_t s = 0; s < n; ++s) {
        GbarSmFace::Inputs fi;
        fi.all_arrived = sms_[s].timing->current_gbarrier_all_arrived();
        fi.drained = sms_[s].timing->current_gbarrier_drained();
        fi.release_taken = (ctl_in_[s]->current_out() & kInGrant) != 0;
        faces_[s].step(fi);
    }

    if (panicked_) {
        // The launch is over once the faulting SM has drained and the
        // inhibit has reached every other SM.
        if (!finished_[panicked_sm_]) return true;
        for (uint32_t s = 0; s < n; ++s) {
            if (s != panicked_sm_ && launched_[s] && !finished_[s] && !inhibited_[s] &&
                !sms_[s].model->is_panicked()) {
                return true;
            }
        }
        return false;
    }
    return !done_;
}

MultiSmMachine::Status MultiSmMachine::run(uint64_t max_cycles) {
    while (tick()) {
        if (max_cycles > 0 && cycle_ >= max_cycles) {
            if (panicked_) return Status::Panicked;
            return done_ ? Status::Finished : Status::CyclesExhausted;
        }
    }
    return panicked_ ? Status::Panicked : Status::Finished;
}

} // namespace gpu_sim
