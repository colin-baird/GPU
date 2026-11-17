#include "gpu_sim/timing/coalescing_unit.h"
#include <algorithm>
#include <cassert>

namespace gpu_sim {

CoalescingUnit::CoalescingUnit(LdStUnit& ldst, L1Cache& cache,
                               LoadGatherBufferFile& gather_file,
                               uint32_t line_size, Stats& stats,
                               bool l1_banked_line_port, L1BankMap l1_bank_map,
                               L1BankPacking l1_bank_packing)
    : ldst_(ldst), cache_(cache), gather_file_(gather_file),
      line_size_(line_size), stats_(stats),
      l1_banked_line_port_(l1_banked_line_port), l1_bank_map_(l1_bank_map),
      l1_bank_packing_(l1_bank_packing),
      unload_beats_(ldst.current_addr_gen_beats()) {
    register_state(&slots_, &senior_sel_, &cmd_in_flight_);
}

namespace {

// §5.2 leader election: the leader is the lowest set lane of `residual`, and
// the match mask is every residual lane on the leader's line (a 1-to-N
// broadcast compare, not CAM matching). `residual` must be non-zero.
uint32_t leader_match_mask(const std::array<uint32_t, WARP_SIZE>& addresses,
                           uint32_t residual, uint32_t line_size,
                           uint32_t& leader_out) {
    uint32_t leader = static_cast<uint32_t>(__builtin_ctz(residual));
    leader_out = leader;
    uint32_t leader_tag = addresses[leader] / line_size;
    uint32_t match = 0;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        if (!(residual & (1u << i))) continue;
        if (addresses[i] / line_size == leader_tag) {
            match |= (1u << i);
        }
    }
    return match;
}

} // namespace

uint32_t l1_bank_group_beat_count(const std::array<uint32_t, WARP_SIZE>& addresses,
                                  uint32_t lane_mask, L1BankMap bank_map) {
    assert(lane_mask != 0 && "l1_bank_group_beat_count: empty lane group");
    std::array<uint32_t, kL1LineBanks> lanes_in_bank{};
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        if (!(lane_mask & (1u << i))) continue;
        const uint32_t addr = addresses[i];
        const uint32_t bank = (bank_map == L1BankMap::QUARTER)
                                  ? (addr >> 5) & (kL1LineBanks - 1)
                                  : (addr >> 2) & (kL1LineBanks - 1);
        lanes_in_bank[bank]++;
    }
    uint32_t beats = 0;
    for (uint32_t b = 0; b < kL1LineBanks; ++b) {
        beats += (lanes_in_bank[b] + kL1BankPortLanes - 1) / kL1BankPortLanes;
    }
    return beats;
}

uint32_t l1_fixed_phase_beat_count(const std::array<uint32_t, WARP_SIZE>& addresses,
                                   uint32_t lane_mask, L1BankMap bank_map) {
    assert(lane_mask != 0 && "l1_fixed_phase_beat_count: empty lane group");
    uint32_t beats = 0;
    for (uint32_t p = 0; p < WARP_SIZE / kL1BankPortLanes; ++p) {
        uint32_t banks_touched = 0;
        for (uint32_t i = p * kL1BankPortLanes; i < (p + 1) * kL1BankPortLanes; ++i) {
            if (!(lane_mask & (1u << i))) continue;
            const uint32_t addr = addresses[i];
            const uint32_t bank = (bank_map == L1BankMap::QUARTER)
                                      ? (addr >> 5) & (kL1LineBanks - 1)
                                      : (addr >> 2) & (kL1LineBanks - 1);
            banks_touched |= (1u << bank);
        }
        beats += std::max(1u, static_cast<uint32_t>(__builtin_popcount(banks_touched)));
    }
    return beats;
}

uint32_t unique_line_count(const std::array<uint32_t, WARP_SIZE>& addresses,
                           uint32_t line_size, uint32_t active_mask) {
    uint32_t remaining = active_mask;
    uint32_t lines = 0;
    while (remaining != 0) {
        uint32_t leader;
        uint32_t match = leader_match_mask(addresses, remaining, line_size, leader);
        remaining &= ~match;
        ++lines;
    }
    return lines;
}

void CoalescingUnit::record_accepted_request(const CoalSlot& slot) {
    // Recorded whatever l1_banked_line_port says; that knob changes only the
    // staged charge. For a primary load miss these are the lane group's
    // would-cost, not a charge: its extraction rides the fill.
    const auto& addrs = slot.entry.trace.mem_addresses;
    const uint32_t match = slot.lane_mask;
    const uint32_t quarter_beats =
        l1_bank_group_beat_count(addrs, match, L1BankMap::QUARTER);
    const uint32_t interleaved_beats =
        l1_bank_group_beat_count(addrs, match, L1BankMap::INTERLEAVED);
    assert(quarter_beats >= 1 && quarter_beats <= 7 &&
           interleaved_beats >= 1 && interleaved_beats <= 7 &&
           "bank-group beat count outside [1, 7]");
    stats_.l1_bank_beats_quarter += quarter_beats;
    stats_.l1_bank_beats_histogram_quarter[quarter_beats - 1]++;
    stats_.l1_bank_beats_interleaved += interleaved_beats;
    stats_.l1_bank_beats_histogram_interleaved[interleaved_beats - 1]++;
    // Histogram index is beats - 4, the fixed walk's floor.
    const uint32_t phased_quarter =
        l1_fixed_phase_beat_count(addrs, match, L1BankMap::QUARTER);
    const uint32_t phased_interleaved =
        l1_fixed_phase_beat_count(addrs, match, L1BankMap::INTERLEAVED);
    assert(phased_quarter >= 4 && phased_quarter <= 16 &&
           phased_interleaved >= 4 && phased_interleaved <= 16 &&
           "fixed-phase beat count outside [4, 16]");
    stats_.l1_fixed_phase_beats_quarter += phased_quarter;
    stats_.l1_fixed_phase_histogram_quarter[phased_quarter - 4]++;
    stats_.l1_fixed_phase_beats_interleaved += phased_interleaved;
    stats_.l1_fixed_phase_histogram_interleaved[phased_interleaved - 4]++;
}

void CoalescingUnit::elect_group(CoalSlot& slot) const {
    // One iteration of §5.2's election into the slot's presentation pair,
    // which nothing disturbs until this group's outcome.
    uint32_t leader = 0;
    slot.lane_mask = leader_match_mask(slot.entry.trace.mem_addresses,
                                       slot.residual, line_size_, leader);
    slot.leader_lane = leader;
    // Computed here because the per-lane addresses live only in this stage;
    // 0 means unbanked (L1Cache::resolve_port_beats applies the floor).
    slot.port_beat_cost = 0;
    if (l1_banked_line_port_) {
        slot.port_beat_cost = static_cast<uint8_t>(
            l1_bank_packing_ == L1BankPacking::PHASED
                ? l1_fixed_phase_beat_count(slot.entry.trace.mem_addresses,
                                            slot.lane_mask, l1_bank_map_)
                : l1_bank_group_beat_count(slot.entry.trace.mem_addresses,
                                           slot.lane_mask, l1_bank_map_));
    }
}

void CoalescingUnit::retire_entry(const AddrGenFIFOEntry& entry) {
    // Every store and every fully inactive load (§5.2); a load with live lanes
    // is retired by its gather writeback. Fires on its completion cycle, stall
    // or not (§8).
    if (scoreboard_ != nullptr) {
        scoreboard_->decrement_outstanding_lsu(entry.warp_id);
    }
}

void CoalescingUnit::stage_command(const CoalSlot& slot) {
    const auto& entry = slot.entry;
    const uint32_t leader_addr = entry.trace.mem_addresses[slot.leader_lane];
    if (entry.is_load) {
        // The tag carries the warp and its gather entry, which the cache
        // echoes to name the buffer row (§5.2.1).
        cache_.set_next_load_cmd(leader_addr, entry.warp_id, slot.lane_mask,
                                 entry.trace.results, entry.issue_cycle,
                                 entry.trace.pc, entry.trace.decoded.raw,
                                 slot.port_beat_cost, slot.gather_entry);
    } else {
        cache_.set_next_store_cmd(leader_addr / line_size_, entry.warp_id,
                                  entry.issue_cycle, entry.trace.pc,
                                  entry.trace.decoded.raw, slot.port_beat_cost);
    }
}

void CoalescingUnit::evaluate() {
    // A command staged on cycle T stands on the client face at T+1, and the
    // cache's next_cmd_ready() (evaluated earlier in the tick) answers it, so a
    // slot in PRESENT re-stages every cycle until accepted. The passes below
    // run in order because the seat, the start gate and the presentation read
    // facts settled only after every slot has been stepped.
    const std::array<CoalSlot, kCoalSlots>& cur = slots_.next();
    const uint32_t sen = senior_sel_.next();

    // Nothing below can move. Exiting before next_mut() keeps the slot
    // array's dirty flag clear (timing_discipline.md § The dirty-flag skip).
    if (cur[0].state == CoalSlotState::EMPTY &&
        cur[1].state == CoalSlotState::EMPTY && !cmd_in_flight_.next() &&
        ldst_.current_fifo_empty()) {
        return;
    }

    // Start-of-cycle facts the passes need after they begin mutating the
    // staged array in place.
    std::array<CoalSlotState, kCoalSlots> state_at_start{};
    std::array<uint32_t, kCoalSlots> warp_at_start{};
    for (uint32_t s = 0; s < kCoalSlots; ++s) {
        state_at_start[s] = cur[s].state;
        warp_at_start[s] = cur[s].entry.warp_id;
    }
    std::array<CoalSlot, kCoalSlots>& slots = slots_.next_mut();

    // Slots whose last line request retires this cycle; the start gate may
    // refill them and the seat may hand over on the same edge (§5.2).
    std::array<bool, kCoalSlots> freeing{};

    // ---- The outcome. -----------------------------------------------------
    // One registered outcome per accepted attempt (§5.3.3). At most one
    // attempt is outstanding and it is the senior's, so the outcome needs no
    // addressing; the asserts cross-check that invariant.
    const CacheAttemptOutcome& outcome = cache_.current_attempt_outcome();
    if (outcome.valid) {
        assert(state_at_start[sen] == CoalSlotState::WAIT &&
               "a cache outcome landed with no attempt in flight");
        // Only the allocate path's outcome carries a checkable warp_id.
        assert((outcome.disposition != CacheAttemptDisposition::ALLOCATED ||
                outcome.warp_id == warp_at_start[sen]) &&
               "a cache outcome named an entry the senior slot is not holding");
        slots[sen].residual &= ~slots[sen].lane_mask;
        if (slots[sen].residual == 0) {
            // A store's only completion (§5.2).
            if (!slots[sen].entry.is_load) retire_entry(slots[sen].entry);
            slots[sen] = CoalSlot{};
            freeing[sen] = true;
        } else {
            // The promote: the successor's pair was elected in the shadow of
            // this attempt off a residual settled since MATCH, so electing it
            // here gives the same group, standing at OUTCOME+1 (§5.2).
            elect_group(slots[sen]);
            slots[sen].state = CoalSlotState::READY;
        }
    }

    // ---- The acceptance. --------------------------------------------------
    // Only the senior presents, so only the senior can be accepted.
    if (cmd_in_flight_.next()) {
        if (cache_.next_cmd_ready()) {
            assert(state_at_start[sen] == CoalSlotState::PRESENT &&
                   "an acceptance landed on a slot that was not presenting");
            record_accepted_request(slots[sen]);
            slots[sen].state = CoalSlotState::WAIT;
        }
        cmd_in_flight_.set_next(false);
    }

    // ---- The unload, and the election it feeds. ---------------------------
    // Only one slot unloads at a time: the FIFO heads are a single resource.
    bool unload_path_busy = false;
    for (uint32_t s = 0; s < kCoalSlots; ++s) {
        switch (state_at_start[s]) {
        case CoalSlotState::UNLOAD: {
            unload_path_busy = true;
            if (--slots[s].unload_left > 0) break;
            // The last beat pops the FIFO, seeds the residual from the active
            // mask (§2.6) and arms a load's gather claim, once per entry.
            if (addr_gen_fifo_ != nullptr) {
                addr_gen_fifo_->stage_pop();
            }
            const auto& entry = slots[s].entry;
            slots[s].residual = entry.trace.active_mask;
            if (slots[s].residual == 0) {
                // A fully inactive entry completes here with no line request
                // and no claim, so it publishes its entry-retire (§5.2).
                retire_entry(entry);
                slots[s] = CoalSlot{};
                freeing[s] = true;
                break;
            }
            // Unique lines = the line requests this entry will issue.
            const uint32_t unique_lines = unique_line_count(
                entry.trace.mem_addresses, line_size_, entry.trace.active_mask);
            stats_.unique_lines_histogram[unique_lines - 1]++;
            stats_.total_line_requests += unique_lines;
            if (entry.is_load) {
                // The warp's busy slice is settled here: the start gate's
                // same-warp term keeps every claim of this warp out of the
                // gather file's one-cycle publication lag (§5.2, §5.2.1).
                const std::optional<uint32_t> free_entry =
                    gather_file_.current_free_entry(entry.warp_id);
                assert(free_entry.has_value() &&
                       "a load reached its claim with its gather entry set full");
                slots[s].gather_entry = free_entry.value_or(0);
                // An x0-destination load still claims: §5.2.1's drop rule
                // executes at the gather file, on completion, not here.
                gather_file_.claim(entry.warp_id, slots[s].gather_entry,
                                   entry.dest_reg, entry.trace.pc,
                                   entry.issue_cycle, entry.trace.decoded.raw,
                                   entry.trace.active_mask);
            }
            slots[s].state = CoalSlotState::ELECT;
            break;
        }
        case CoalSlotState::ELECT:
            slots[s].state = CoalSlotState::MATCH;
            break;
        case CoalSlotState::MATCH:
            // Whether the slot presents or parks is decided at the seat.
            elect_group(slots[s]);
            slots[s].state = CoalSlotState::READY;
            break;
        default:
            break;
        }
    }

    // ---- The start gate (§5.2). -------------------------------------------
    // A free or freeing slot, an idle unload path, a clear gather hazard for a
    // load, and a warp that matches no occupied slot (§5.2's per-warp
    // blocking, which also covers the gather file's one-cycle claim lag).
    uint32_t fill_slot = kCoalSlots;
    if (freeing[sen]) {
        fill_slot = sen;
    } else {
        for (uint32_t s = 0; s < kCoalSlots; ++s) {
            if (state_at_start[s] == CoalSlotState::EMPTY) { fill_slot = s; break; }
        }
    }
    if (fill_slot < kCoalSlots && !unload_path_busy &&
        !ldst_.current_fifo_empty()) {
        const AddrGenFIFOEntry& head = ldst_.current_fifo_front();
        bool warp_blocked = false;
        for (uint32_t s = 0; s < kCoalSlots; ++s) {
            if (state_at_start[s] == CoalSlotState::EMPTY || freeing[s]) continue;
            if (warp_at_start[s] == head.warp_id) warp_blocked = true;
        }
        // §5.2.1: the warp's whole entry set is full. Tested before the pull,
        // so a blocked load keeps its FIFO entry.
        const bool gather_blocked =
            head.is_load && gather_file_.current_busy(head.warp_id);
        if (gather_blocked) {
            stats_.gather_buffer_stall_cycles++;
        } else if (!warp_blocked) {
            slots[fill_slot] = CoalSlot{};
            slots[fill_slot].state = CoalSlotState::UNLOAD;
            slots[fill_slot].entry = head;
            slots[fill_slot].unload_left = unload_beats_;
        }
    }

    // ---- The seat. --------------------------------------------------------
    // Hands over on the senior's free; re-points at an admitted slot that
    // becomes the sole occupant.
    uint32_t next_sen = sen;
    if (freeing[sen] || state_at_start[sen] == CoalSlotState::EMPTY) {
        const uint32_t other = (sen + 1) % kCoalSlots;
        const bool other_is_older =
            state_at_start[other] != CoalSlotState::EMPTY && !freeing[other];
        if (other_is_older) {
            next_sen = other;
        } else if (slots[sen].state != CoalSlotState::EMPTY) {
            next_sen = sen;
        } else if (slots[other].state != CoalSlotState::EMPTY) {
            next_sen = other;
        }
    }
    senior_sel_.set_next(next_sen);

    // ---- The presentation. ------------------------------------------------
    // A command staged now stands next cycle, so the next-cycle seat holder
    // stages; a junior parked in READY waits for the senior's final retire.
    if (slots[next_sen].state == CoalSlotState::READY) {
        slots[next_sen].state = CoalSlotState::PRESENT;
    }
    if (slots[next_sen].state == CoalSlotState::PRESENT) {
        stage_command(slots[next_sen]);
        cmd_in_flight_.set_next(true);
    }

}

void CoalescingUnit::commit() {
    commit_all();
}

void CoalescingUnit::reset() {
    reset_all();
}

} // namespace gpu_sim
