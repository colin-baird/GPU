#include "gpu_sim/timing/ideal_ldst_path.h"
#include <algorithm>

namespace gpu_sim {

IdealLdstPath::IdealLdstPath(LdStUnit& ldst, LoadGatherBufferFile& gather_file,
                             uint32_t latency_cycles, uint32_t interval_cycles,
                             Stats& stats)
    : ldst_(ldst), gather_file_(gather_file), latency_cycles_(latency_cycles),
      interval_cycles_(interval_cycles), stats_(stats) {
    register_state(&in_flight_, &next_accept_cycle_);
}

void IdealLdstPath::evaluate() {
    const uint64_t cycle = sim_cycle_ != nullptr ? *sim_cycle_ : 0;

    // Step 1: retire the oldest op whose latency has elapsed. At most one per
    // cycle — the gather-buffer deposit port is a single physical port
    // (spec §5.3), and modelling the black box as anything wider would hand
    // the sweep throughput the acceptance interval is supposed to bound.
    // A store has no result to deposit and retires unconditionally.
    if (!in_flight_.next().empty()) {
        const IdealLdstInFlight& head = in_flight_.next().front();
        if (head.ready_cycle <= cycle) {
            bool retired = true;
            if (head.is_load) {
                retired = gather_file_.try_write(
                    head.warp_id, head.gather_entry, head.active_mask,
                    head.values, LoadGatherBufferFile::GatherWriteSource::FILL);
            }
            if (retired) {
                stats_.ideal_ldst_ops++;
                stats_.ideal_ldst_latency_total += cycle - head.issue_cycle;
                in_flight_.next_mut().pop_front();
            }
        }
    }

    // Step 2: accept a new op if the interval has elapsed. The acceptance is
    // the box's only throughput bound; everything it models behind address
    // generation is collapsed into (interval, latency).
    if (cycle < next_accept_cycle_.next()) return;
    if (ldst_.current_fifo_empty()) return;
    const AddrGenFIFOEntry& entry = ldst_.current_fifo_front();

    // The gather-entry set is the per-warp landing budget, exactly as on the
    // real path: a load whose warp's set is full waits for one to free. This
    // is what makes the resident-warp count (times gather_entries) the
    // latency-hiding budget, so the sweep must keep it.
    //
    // The committed busy vector is a cycle behind a claim this box fired last
    // cycle (§5.2.1's registered publication), and unlike the coalescing unit
    // this box has no same-warp start term to cover that lag — so the entries
    // its own in-flight loads hold are excluded alongside the busy ones. That
    // makes the free-entry answer here both the gate and the choice.
    uint32_t free_entry = gather_file_.entries_per_warp();
    if (entry.is_load) {
        uint32_t taken = 0;
        for (const auto& op : in_flight_.next()) {
            if (op.is_load && op.warp_id == entry.warp_id) {
                taken |= 1u << op.gather_entry;
            }
        }
        for (uint32_t e = 0; e < gather_file_.entries_per_warp(); ++e) {
            if (((taken >> e) & 1u) == 0 &&
                !gather_file_.buffer(entry.warp_id, e).busy) {
                free_entry = e;
                break;
            }
        }
        if (free_entry == gather_file_.entries_per_warp()) {
            stats_.gather_buffer_stall_cycles++;
            return;
        }
    }

    if (addr_gen_fifo_ != nullptr) {
        addr_gen_fifo_->stage_pop();
    }
    next_accept_cycle_.set_next(cycle + interval_cycles_);

    IdealLdstInFlight in_flight;
    // The modelled latency runs from the cycle the op entered address
    // generation (AddrGenFIFOEntry::issue_cycle is stamped by LdStUnit::accept),
    // so AGEN occupancy and any queueing in the addr-gen FIFO are inside the
    // budget rather than added to it. The floor is the next cycle: the deposit
    // cannot precede the acceptance, and the gather buffer's claim (staged
    // here, applied by gather_file_.evaluate() at the top of the next tick)
    // must land first.
    in_flight.ready_cycle =
        std::max(cycle + 1, entry.issue_cycle + latency_cycles_);
    in_flight.issue_cycle = entry.issue_cycle;
    in_flight.warp_id = entry.warp_id;
    in_flight.active_mask = entry.trace.active_mask;
    in_flight.is_load = entry.is_load;
    if (entry.is_load) {
        in_flight.values = entry.trace.results;
        // The entry chosen by the gate above — the lowest one neither busy nor
        // already held by one of this warp's in-flight loads.
        in_flight.gather_entry = free_entry;
        gather_file_.claim(entry.warp_id, in_flight.gather_entry,
                           entry.dest_reg, entry.trace.pc, entry.issue_cycle,
                           entry.trace.decoded.raw, entry.trace.active_mask);
    }
    in_flight_.next_mut().push_back(in_flight);
}

void IdealLdstPath::commit() {
    // The addr-gen FIFO pop was staged on the RegFifo in evaluate() and is
    // applied by TimingModel's dedicated ungated cross-stage commit pass, not
    // here — same convention as CoalescingUnit.
    commit_all();
}

void IdealLdstPath::reset() {
    reset_all();
}

} // namespace gpu_sim
