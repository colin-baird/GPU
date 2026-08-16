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

// Match mask for leader-election coalescing: of the lanes still set in
// `residual`, the subset whose 128-byte line tag equals the leader's. The
// leader is the lowest set bit in `residual`. This is a 1-to-N broadcast
// equality compare (the leader's tag against every residual lane's tag),
// not associative/CAM matching.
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
        // QUARTER: byte-address bits [6:5] (contiguous 32-byte quarters).
        // INTERLEAVED: bits [3:2] (word-interleaved). A naturally aligned
        // lane touches exactly one bank under either mapping.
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
        // A multi-bank phase serializes one beat per touched bank; an empty
        // or single-bank phase costs its one beat (no early exit -- the
        // fixed walk is what makes the sequencer cheap).
        beats += std::max(1u, static_cast<uint32_t>(__builtin_popcount(banks_touched)));
    }
    return beats;
}

uint32_t unique_line_count(const std::array<uint32_t, WARP_SIZE>& addresses,
                           uint32_t line_size, uint32_t active_mask) {
    // Seeded from the caller's active mask (§2.6) instead of a hardcoded
    // all-lanes value: inactive lanes carry stale addresses and must not
    // contribute a line to the count.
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
    // Banked lane<->line would-cost, recorded exactly once per ACCEPTED line
    // request (a held cmd re-stages without reaching this point) and
    // unconditionally under BOTH mappings: the classifier is pure, so a run
    // charging the unconditional beat model still reports what the banked
    // datapath would cost. SimConfig::l1_banked_line_port changes only the
    // charge (the cost staged with the cmd), never these counters. A primary
    // load miss's extraction actually rides its fixed 4-beat fill, so for
    // primaries these record the datapath's would-cost of the lane group, not
    // a charge levied at fill time.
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
    // Fixed-phase packing, same unconditional both-mappings recording:
    // histogram index is beats - 4 (the fixed walk's floor), so index 0 counts
    // requests the simple first-8-lanes-first order serves with no repacking.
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
    // §5.2's minimum-line-request rule, one iteration: the leader is the
    // lowest residual lane and the group is every residual lane aliasing the
    // leader's line. The result is registered into the slot's presentation
    // pair, which nothing disturbs until this group's outcome.
    uint32_t leader = 0;
    slot.lane_mask = leader_match_mask(slot.entry.trace.mem_addresses,
                                       slot.residual, line_size_, leader);
    slot.leader_lane = leader;
    // Banked lane<->line packing (SimConfig::l1_banked_line_port), computed
    // here because the per-lane addresses live only in this stage. 0 means
    // "unbanked"; the cache charges max(WARP_SIZE / line_port_beat_lanes,
    // cost) either way -- the unconditional crossing is the floor, so banking
    // only ever adds beats.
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
    // §5.2's ENTRY-RETIRE event, the completion an entry has when it produces
    // no gather writeback: every STORE (a store claims nothing and writes back
    // nothing), and a fully inactive LOAD (§2.6 — no live lane, so no claim is
    // ever armed and no writeback can retire it). §4.3's per-warp
    // LSU-outstanding counter is the consumer; a load with live lanes is
    // retired by its gather writeback instead.
    //
    // This unit carries no writeback-stall gate on either phase, so the
    // decrement is outside the freeze as §8 requires: it fires on the cycle its
    // completion occurs, stall or not.
    if (scoreboard_ != nullptr) {
        scoreboard_->decrement_outstanding_lsu(entry.warp_id);
    }
}

void CoalescingUnit::stage_command(const CoalSlot& slot) {
    const auto& entry = slot.entry;
    const uint32_t leader_addr = entry.trace.mem_addresses[slot.leader_lane];
    if (entry.is_load) {
        // The tag carries the claiming warp AND the entry it claimed — the
        // cache echoes both on the gather writeback, which is what names the
        // buffer row (§5.2's tag convention, §5.2.1).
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
    // Valid/ready handshake against the cache's client face:
    //
    //   producer (this)        consumer (cache)
    //   ─────────────          ────────────────
    //   stage cmd N → next_*_cmd_ (commit buffer)
    //                          cache.commit flips next → current
    //                          cache.evaluate processes current_*_cmd_
    //                          and asserts next_cmd_ready iff accepted
    //   read next_cmd_ready ← (this cycle's cache.evaluate, run earlier
    //                          in tick order)
    //   present again | wait out the outcome
    //
    // A command staged on cycle T stands on the client face at T+1, so a slot
    // in PRESENT re-stages every cycle until the accept: the cache refusing is
    // the face holding a valid, not a lost election. The flow below is a
    // next-state function of the seeded slot array: the passes run in order and
    // each writes the value the commit latches, because the seat handover, the
    // start gate and the presentation decision all read facts that are settled
    // only after every slot has been stepped.
    const std::array<CoalSlot, kCoalSlots>& cur = slots_.next();
    const uint32_t sen = senior_sel_.next();

    // Cheap idle exit. With both slots empty, no command in flight and no
    // visible FIFO head, nothing below can move — and taking the exit leaves
    // the slot array's dirty flag clear, which is what keeps a compute-bound
    // kernel from paying a whole-array copy on every cycle it has no memory
    // access resident (see timing_discipline.md § The dirty-flag skip).
    if (cur[0].state == CoalSlotState::EMPTY &&
        cur[1].state == CoalSlotState::EMPTY && !cmd_in_flight_.next() &&
        ldst_.current_fifo_empty()) {
        return;
    }

    // Start-of-cycle facts the passes below need after they have begun
    // mutating: each slot's state and the warp it holds. Snapshotting these two
    // scalars is what lets the flow run in place on the staged array instead of
    // through a whole-array next-state copy.
    std::array<CoalSlotState, kCoalSlots> state_at_start{};
    std::array<uint32_t, kCoalSlots> warp_at_start{};
    for (uint32_t s = 0; s < kCoalSlots; ++s) {
        state_at_start[s] = cur[s].state;
        warp_at_start[s] = cur[s].entry.warp_id;
    }
    std::array<CoalSlot, kCoalSlots>& slots = slots_.next_mut();

    // Slots whose last line request retires on this cycle. A freeing slot is
    // not an occupied one: §5.2's "completes all transactions" is satisfied at
    // the outcome, so this cycle's start gate may refill it and the seat may
    // hand over on the same edge.
    std::array<bool, kCoalSlots> freeing{};

    // ---- The outcome. -----------------------------------------------------
    // The cache publishes exactly one registered outcome per accepted attempt,
    // on the cycle that attempt resolved — an allocate-only one cycle ahead of
    // a granted one, and later than either if the attempt had to wait in place
    // for the MSHR file or the lane<->line network. The residual commits on
    // that edge, which is also the edge that pre-encodes the next leader, so a
    // retired request's successor walks the ELECT/MATCH pair from here.
    //
    // THE OUTCOME NEEDS NO ADDRESSING. Only the SENIOR slot owns the client
    // face and its valid falls the cycle after acceptance, so at most one
    // attempt is ever outstanding and the channel can only be naming the
    // senior's entry. This unit therefore selects on nothing — the channel's
    // warp_id / issue_cycle are a cross-check, not a routing key, and the
    // asserts below state that invariant rather than depending on it.
    const CacheAttemptOutcome& outcome = cache_.current_attempt_outcome();
    if (outcome.valid) {
        assert(state_at_start[sen] == CoalSlotState::WAIT &&
               "a cache outcome landed with no attempt in flight");
        // The allocate path sources its metadata from the allocated entry, so
        // the warp it names is checkable here; the granted path's carrier is
        // populated only where the command's own fields reach it.
        assert((outcome.disposition != CacheAttemptDisposition::ALLOCATED ||
                outcome.warp_id == warp_at_start[sen]) &&
               "a cache outcome named an entry the senior slot is not holding");
        slots[sen].residual &= ~slots[sen].lane_mask;
        if (slots[sen].residual == 0) {
            // The entry ends here. A STORE has no other completion, so this is
            // where its entry-retire event is published (§5.2).
            if (!slots[sen].entry.is_load) retire_entry(slots[sen].entry);
            slots[sen] = CoalSlot{};
            freeing[sen] = true;
        } else {
            // THE PROMOTE. The successor's ELECT/MATCH pair already ran in the
            // shadow of this attempt — `residual & ~lane_mask` is settled from
            // the MATCH edge through the outcome, so the pair cannot move
            // under it however long the attempt runs — and the outcome edge
            // only promotes it into the presentation registers. The group
            // stands at OUTCOME+1, so the intra-entry cadence is the client
            // face's own recurrence rather than the election's.
            elect_group(slots[sen]);
            slots[sen].state = CoalSlotState::READY;
        }
    }

    // ---- The acceptance. --------------------------------------------------
    // Only the senior presents, so only the senior can be accepted. Its valid
    // falls the cycle after acceptance and its fields are held to the outcome.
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
            // The last beat carries the FIFO's meta pop, latches the entry's
            // meta, seeds the residual from the warp's active mask (§2.6) and
            // arms a load's gather claim. It is the one event that happens
            // exactly once per entry.
            if (addr_gen_fifo_ != nullptr) {
                addr_gen_fifo_->stage_pop();
            }
            const auto& entry = slots[s].entry;
            slots[s].residual = entry.trace.active_mask;
            if (slots[s].residual == 0) {
                // A fully inactive entry -- a divergent op with no live lane --
                // completes right here: no line request, no gather claim, the
                // slot frees. §5.2's residual seed is what makes that fall out
                // rather than needing a special case downstream. It is also
                // the one load that never reaches a gather buffer, so its
                // entry-retire event is published here alongside a store's.
                retire_entry(entry);
                slots[s] = CoalSlot{};
                freeing[s] = true;
                break;
            }
            // The unique-lines-per-access histogram, recorded on the pull. The
            // number of unique 128-byte lines is the number of line requests
            // this entry will issue (1 fully coalesced .. popcount(active_mask)
            // fully scattered). Seeded from the same active mask as the
            // residual above so the histogram and the actual drain cannot
            // drift apart.
            const uint32_t unique_lines = unique_line_count(
                entry.trace.mem_addresses, line_size_, entry.trace.active_mask);
            stats_.unique_lines_histogram[unique_lines - 1]++;
            stats_.total_line_requests += unique_lines;
            if (entry.is_load) {
                // THE ENTRY IS CHOSEN ONCE, HERE. The last unload beat is the
                // one event that happens exactly once per entry, and at this
                // edge the warp's busy slice is settled: the start gate's
                // same-warp term means no claim of this warp's can be inside
                // the gather file's one-cycle publication lag. The lowest free
                // entry is latched per slot and rides both the claim and every
                // line request's tag (§5.2, §5.2.1).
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
            // The 32 parallel line compares register the group. Whether the
            // slot presents or parks is decided once the seat is known.
            elect_group(slots[s]);
            slots[s].state = CoalSlotState::READY;
            break;
        default:
            break;
        }
    }

    // ---- The start gate. --------------------------------------------------
    // A new entry starts only when a slot is free (or freeing on this cycle's
    // final retire), the unload path is idle, the gather-buffer hazard
    // (§5.2.1) is clear for a load, and the entry's warp matches no occupied
    // slot's warp. That last term is §5.2's per-warp blocking stated as a
    // gate: one warp's transactions complete before that warp's next entry
    // starts, and it applies to stores exactly as it does to loads. It is also
    // what keeps a warp from racing its own just-fired gather claim, which the
    // gather file publishes only on the cycle after it is taken.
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
        // §5.2.1's structural hazard, tested on the FIFO's meta head BEFORE
        // the entry is pulled -- a blocked load keeps occupying the FIFO. The
        // hazard is "the warp's ENTRY SET is full", not one busy bit: a warp
        // owns gather_entries buffers and only an exhausted set blocks a load.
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
    // It hands over on the senior's free, and is re-pointed at an admitted
    // slot whenever that slot becomes the sole occupant.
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
    // A slot that has elected its group raises valid on the cycle it holds the
    // seat; a junior parked in READY waits for the senior's final retire. In
    // the model a command staged now stands on the client face next cycle, so
    // the slot that will be presenting THEN is the one that stages HERE.
    if (slots[next_sen].state == CoalSlotState::READY) {
        slots[next_sen].state = CoalSlotState::PRESENT;
    }
    if (slots[next_sen].state == CoalSlotState::PRESENT) {
        stage_command(slots[next_sen]);
        cmd_in_flight_.set_next(true);
    }

}

void CoalescingUnit::commit() {
    // The addr-gen FIFO pop is applied by TimingModel's dedicated ungated
    // cross-stage commit pass, not here. CoalescingUnit::commit does not
    // mutate the FIFO directly; the pop intent was already staged on the
    // RegFifo in evaluate(). commit_all() flips the wrapped Regs in one
    // sweep.
    commit_all();
}

void CoalescingUnit::reset() {
    reset_all();
    // The cross-stage addr-gen FIFO is owned by TimingModel and reset by
    // TimingModel; do not clear it here.
}

} // namespace gpu_sim
