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

    // Step 1: retire the oldest ready op, at most one per cycle (the single
    // gather write port, §5.2.1). A store has nothing to deposit.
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

    // Step 2: accept a new op if the interval has elapsed.
    if (cycle < next_accept_cycle_.next()) return;
    if (ldst_.current_fifo_empty()) return;
    const AddrGenFIFOEntry& entry = ldst_.current_fifo_front();

    // A load waits for a free entry in its warp's set. The committed busy
    // vector lags last cycle's claim by a cycle (§5.2.1) and this path has no
    // same-warp start term, so entries held by its own in-flight loads are
    // excluded too.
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
    // Latency counts from LdStUnit::accept, so AGEN and FIFO queueing are
    // inside it. The floor is the next cycle, after the claim staged here has
    // landed.
    in_flight.ready_cycle =
        std::max(cycle + 1, entry.issue_cycle + latency_cycles_);
    in_flight.issue_cycle = entry.issue_cycle;
    in_flight.warp_id = entry.warp_id;
    in_flight.active_mask = entry.trace.active_mask;
    in_flight.is_load = entry.is_load;
    if (entry.is_load) {
        in_flight.values = entry.trace.results;
        in_flight.gather_entry = free_entry;
        gather_file_.claim(entry.warp_id, in_flight.gather_entry,
                           entry.dest_reg, entry.trace.pc, entry.issue_cycle,
                           entry.trace.decoded.raw, entry.trace.active_mask);
    }
    in_flight_.next_mut().push_back(in_flight);
}

void IdealLdstPath::commit() {
    commit_all();
}

void IdealLdstPath::reset() {
    reset_all();
}

} // namespace gpu_sim
