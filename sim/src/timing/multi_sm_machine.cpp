#include "gpu_sim/timing/multi_sm_machine.h"

#include "gpu_sim/sim_thread_pool.h"

#include <stdexcept>

namespace gpu_sim {

MultiSmMachine::MultiSmMachine(std::vector<MultiSmSlot> sms, uint32_t link_stages,
                               uint32_t sim_threads)
    : sms_(std::move(sms)),
      sim_threads_(sim_threads),
      launched_(sms_.size(), false),
      finished_(sms_.size(), false),
      inhibited_(sms_.size(), false),
      cycle_out_(sms_.size()),
      node_in_(sms_.size()),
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

void MultiSmMachine::tick_sm(uint32_t s) {
    SmCycle& out = cycle_out_[s];
    const MultiSmSlot& slot = sms_[s];
    TimingModel& t = *slot.timing;
    if (out.ticking != 0) out.more = t.tick() ? 1 : 0;
    // The terms the machine reads off this SM after its tick. The shared
    // fabric's tick, which runs between here and their readers, reaches only
    // its own side of the SM's crossings, so it changes none of them.
    // Each is read only where its reader needs it.
    out.port_idle =
        (out.ticking != 0 && out.more == 0 && slot.memory->current_port_idle()) ? 1 : 0;
    out.faulted = slot.model->is_panicked() ? 1 : 0;
    out.all_inactive = t.current_all_warps_inactive() ? 1 : 0;
    out.sm_done = (launched_[s] && t.current_sm_done()) ? 1 : 0;
    out.gbar_all_arrived = t.current_gbarrier_all_arrived() ? 1 : 0;
    out.gbar_drained = t.current_gbarrier_drained() ? 1 : 0;
}

bool MultiSmMachine::tick() {
    const uint32_t n = num_sms();
    cycle_++;

    // 1. The pins this cycle, at the inbound pipes' SM ends.
    for (uint32_t s = 0; s < n; ++s) {
        cycle_out_[s].pins = ctl_in_[s]->current_out();
        if ((cycle_out_[s].pins & kInLaunch) != 0) launched_[s] = true;
        // The inhibit halts an SM that did not fault; a faulting SM runs its
        // own panic drain to the end.
        if ((cycle_out_[s].pins & kInInhibit) != 0 && !sms_[s].model->is_panicked()) {
            inhibited_[s] = true;
        }
    }
    // The grant standing at the pin is consumed before the tick: the
    // released warps are eligible in this very cycle and the L1 valid vector
    // clears at its edge. A panicked SM is halting, not synchronizing.
    for (uint32_t s = 0; s < n; ++s) {
        if ((cycle_out_[s].pins & kInGrant) != 0 && launched_[s] && !finished_[s] &&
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
    //    The SMs' ticks share nothing but the memory image, whose per-epoch
    //    ownership (spec §5.4, §6.8) keeps them apart, and the fabric, each
    //    reaching only its own ports; so they run on the simulation thread
    //    pool, with everything that reads or writes machine state before
    //    and after them, in SM order.
    for (uint32_t s = 0; s < n; ++s) {
        MultiSmSlot& slot = sms_[s];
        cycle_out_[s].panic_face = slot.model->is_panicked() ? 1 : 0;
        cycle_out_[s].seam_live = slot.memory->current_port_idle() ? 1 : 0;
        cycle_out_[s].ticking = (launched_[s] && !finished_[s] && !inhibited_[s]) ? 1 : 0;
        if (cycle_out_[s].ticking == 0) continue;
        // The parked/ready-wait census reads the state the tick starts from.
        if (slot.timing->current_gbarrier_all_arrived()) {
            slot.stats->gbarrier_parked_cycles++;
            if (faces_[s].current_ready()) slot.stats->gbarrier_ready_wait_cycles++;
        }
    }
    SimThreadPool::instance().parallel_for(sim_threads_, n,
                                           [this](uint32_t s) { tick_sm(s); });
    for (uint32_t s = 0; s < n; ++s) {
        const SmCycle& out = cycle_out_[s];
        if (out.ticking == 0) continue;
        // tick() returns false on the SM's DONE (current_sm_done(), the
        // plane exported below) with its port seam idle — or, on a panicked
        // SM, when its panic drain ends, which need not wait for the seam, so
        // the seam's idle is required here too.
        if (!panicked_ && out.faulted != 0) {
            panicked_ = true;
            panicked_sm_ = s;
        }
        if (out.more == 0 && out.port_idle != 0) finished_[s] = true;
    }
    // The shared fabric advances through the cycle every SM just ticked:
    // its AXI-domain ticks see the commands every SM pushed at this edge.
    if (fabric_ != nullptr) fabric_->tick_after_sm_cycle();

    // 3. The control-plane end, over the pipes' far ends and the registered
    //    seam terms as they stand this cycle.
    std::vector<GbarSyncNode::Inputs>& in = node_in_;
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
        const SmCycle& out = cycle_out_[s];
        uint32_t word = 0;
        if (faces_[s].current_ready()) word |= kOutReady;
        if (faces_[s].current_drained()) word |= kOutDrained;
        // A faulted SM never presents retired: the RTL `sm_top` has no panic
        // drain, so its warps stay resident until the inhibit stops them, and
        // a join reading the timing model's panic drain as §6.5's DONE would
        // fire a release the program never reached (§4.9.1: the barrier adds
        // no escape path).
        const bool faulted = out.faulted != 0;
        if (out.all_inactive != 0 && !faulted) word |= kOutInactive;
        if (out.sm_done != 0 && !faulted) word |= kOutDone;
        if (out.panic_face != 0) word |= kOutPanic;
        ctl_out_[s]->step(word);
        seam_idle_[s]->step(out.seam_live != 0 ? 1u : 0u);
    }
    // Each SM's export face registers this cycle's committed terms; the
    // all-arrived rank is forced low on the cycle before a grant reaches the
    // pin, so the node's re-arm always sees the ready fall.
    for (uint32_t s = 0; s < n; ++s) {
        GbarSmFace::Inputs fi;
        fi.all_arrived = cycle_out_[s].gbar_all_arrived != 0;
        fi.drained = cycle_out_[s].gbar_drained != 0;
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
