#include "gpu_sim/timing/cache.h"
#include <algorithm>
#include <cassert>

namespace gpu_sim {

L1Cache::L1Cache(uint32_t cache_size, uint32_t line_size, uint32_t num_mshrs,
                 uint32_t write_buffer_depth,
                 ExternalMemoryInterface& mem_if,
                 LoadGatherBufferFile& gather_file, Stats& stats,
                 uint32_t line_port_beat_lanes)
    : cache_size_(cache_size), line_size_(line_size),
      num_sets_(cache_size / line_size),
      mshrs_(num_mshrs),
      write_buffer_depth_(write_buffer_depth),
      mem_if_(mem_if), gather_file_(gather_file), stats_(stats),
      line_port_beats_per_op_(WARP_SIZE / line_port_beat_lanes) {
    // A warp's lanes partition evenly into beats (also checked by
    // SimConfig::validate()); WARP_SIZE beats fit the uint8_t countdown.
    assert(line_port_beat_lanes >= 1 && line_port_beat_lanes <= WARP_SIZE &&
           WARP_SIZE % line_port_beat_lanes == 0 &&
           "line_port_beat_lanes must divide WARP_SIZE");
    // Every register except the MSHR file, which the cache drives itself.
    register_state(&tags_, &write_buffer_, &pending_fill_,
                   &last_miss_event_, &last_fill_event_,
                   &last_drain_event_, &last_pin_stall_event_,
                   &load_cmd_, &store_cmd_,
                   &line_port_beats_left_, &pending_applies_,
                   &writer_row_, &writer_block_left_,
                   &client_act_, &client_hold_left_, &pending_release_,
                   &read_queue_, &read_screen_valid_, &read_screen_match_,
                   &miss_act_, &attempt_outcome_);
    // Size the tag vector before anything indexes it; reset() re-sizes it too.
    tags_.initialize(std::vector<CacheTag>(num_sets_));
}

uint32_t L1Cache::get_set(uint32_t addr) const {
    return (addr / line_size_) % num_sets_;
}

uint32_t L1Cache::get_tag(uint32_t addr) const {
    return addr / line_size_ / num_sets_;
}

uint32_t L1Cache::get_line_addr(uint32_t addr) const {
    return addr / line_size_;
}

bool L1Cache::write_buffer_holds_line(uint32_t line_addr) const {
    // The committed FIFO includes an entry whose drain is staged this cycle, which
    // must count: that write reaches the port a cycle ahead of the read. The record
    // staged this cycle counts too, since its enqueue and its appearance in the
    // buffer are one event (§5.3.2's RTL note).
    if (staged_write_line_.value() == static_cast<int64_t>(line_addr)) return true;
    for (uint32_t queued : write_buffer_.current()) {
        if (queued == line_addr) return true;
    }
    return false;
}

bool L1Cache::queue_write_through(uint32_t line_addr) {
    if (write_buffer_.port_claimed()) {
        stats_.write_buffer_port_conflict_cycles++;
        return false;
    }
    // A queued write-through pins nothing: §5.4's store->load ordering is closed
    // by the read-ordering screen at submission and by the external port past it.
    write_buffer_.claim_port();
    write_buffer_.stage_push(line_addr);
    staged_write_line_.drive(static_cast<int64_t>(line_addr));
    return true;
}

bool L1Cache::line_port_free() const {
    // The staged term is an intra-stage self-read: a second contender this cycle sees a
    // multi-beat claim made earlier in the cycle (a one-beat claim stages 0). A final-beat
    // cycle's committed count is 1, so the earliest regrant is the cycle after it.
    return line_port_beats_left_.current() == 0 && line_port_beats_left_.next() == 0;
}

bool L1Cache::reader_blocked_by_writer(uint32_t set) const {
    return writer_block_left_.current() > 0 && writer_row_.current() == set;
}

bool L1Cache::client_face_busy() const {
    // `cmd_stall` stays asserted for the whole attempt (§5.3): an act bidding for
    // the network, a miss disposition waiting on the MSHR file, or the cadence
    // hold that outlives either.
    return client_act_.current().valid || client_act_.next().valid ||
           miss_act_.current().valid || miss_act_.next().valid ||
           client_hold_left_.current() > 0;
}

void L1Cache::claim_line_port(LinePortDirection direction, uint32_t set,
                              uint32_t beats) {
    stats_.line_port_busy_cycles++;
    line_port_beats_left_.set_next(static_cast<uint8_t>(beats - 1));
    if (direction == LinePortDirection::SCATTER) {
        // A same-row reader is refused through G+N+2. The count is read before
        // each cycle's decrement, hence one shorter than the span.
        writer_row_.set_next(set);
        writer_block_left_.set_next(
            static_cast<uint8_t>(beats + L1_ROW_TURNAROUND_TRAIL_CYCLES - 1));
    }
}

void L1Cache::schedule_apply(LinePortApply apply, uint32_t beats) {
    apply.delay = beats + (apply.push_write_through
                               ? L1_STORE_RECORD_TRAIL_CYCLES
                               : L1_ARRAY_RESULT_TRAIL_CYCLES);
    pending_applies_.next_mut().push_back(apply);
}

void L1Cache::apply_line_port_results() {
    auto& queue = pending_applies_.next_mut();
    if (queue.empty()) return;
    // The queue is in delay order (pending_applies_), so only its head can be due.
    for (auto& entry : queue) {
        if (entry.delay > 0) entry.delay--;
    }
    while (!queue.empty() && queue.front().delay == 0) {
        const LinePortApply& apply = queue.front();
        if (apply.tag_install) {
            // The tag flips at install completion and not before; a command
            // presented this cycle is refused and retried against the new tags.
            auto& tag_slot = tags_.next_mut()[apply.set];
            tag_slot.valid = true;
            tag_slot.tag = apply.tag;
            fill_installed_set_.drive(static_cast<int32_t>(apply.set));
            // The primary replays out of the installed row as a GATHER drain,
            // eligible from the next cycle.
            mshrs_.next_at(apply.primary_index).fill_installed = true;
            // The fill FSM is free again: the next response may be taken.
            pending_fill_.next_mut().valid = false;
            queue.pop_front();
            continue;
        }
        if (apply.direction == LinePortDirection::GATHER) {
            const bool applied = gather_file_.try_write(
                apply.warp_id, apply.gather_entry, apply.lane_mask,
                apply.values, apply.source);
            if (!applied) break;  // gather port lost this cycle; land next
            queue.pop_front();
            continue;
        }
        if (!apply.push_write_through) {
            queue.pop_front();
            continue;
        }
        if (!queue_write_through(apply.line_addr)) break;
        queue.pop_front();
    }
}

void L1Cache::advance_line_port() {
    if (writer_block_left_.current() > 0) {
        writer_block_left_.set_next(
            static_cast<uint8_t>(writer_block_left_.current() - 1));
    }
    const uint8_t owed = line_port_beats_left_.current();
    if (owed == 0) {
        return;
    }
    stats_.line_port_busy_cycles++;
    line_port_beats_left_.set_next(static_cast<uint8_t>(owed - 1));
}

void L1Cache::retire_pending_release() {
    const auto& rel = pending_release_.current();
    if (!rel.valid) return;
    mshrs_.free(rel.index);
    // A suppressed clear never leaks the pin: whatever kept the chain alive
    // clears it at its own drain.
    if (rel.clear_pin && !chain_survives_release(rel.line_addr, rel.index)) {
        tags_.next_mut()[rel.set].pinned = false;
        pin_cleared_line_.drive(static_cast<int64_t>(rel.line_addr));
    }
    pending_release_.next_mut().valid = false;
}

void L1Cache::step_external_reads() {
    // The staged queue includes a read a primary's allocate pushed earlier in this
    // evaluate; only the screen's verdict is registered.
    auto& queue = read_queue_.next_mut();
    if (queue.empty()) {
        read_screen_valid_.set_next(false);
        read_screen_match_.set_next(false);
        return;
    }
    // A head yields the wrapper face to a pending write only on a verdict that
    // is both valid and a MATCH; a warming-up head holds it (§5.6).
    const bool yields = read_screen_valid_.current() && read_screen_match_.current();
    read_holds_port_.drive(!yields);
    bool popped = false;
    if (read_screen_valid_.current()) {
        if (read_screen_match_.current()) {
            // Held: the matching write drains first.
            stats_.read_screen_hold_cycles++;
        } else {
            mem_if_.set_next_read_request(queue.front().line_addr,
                                          queue.front().mshr_index);
            queue.pop_front();
            popped = true;
        }
    }
    // The verdict belongs to the head it was computed for: it clears on every pop
    // and is valid one cycle after a head is present.
    read_screen_valid_.set_next(!queue.empty() && !popped);
    read_screen_match_.set_next(!queue.empty() &&
                                write_buffer_holds_line(queue.front().line_addr));
}

uint32_t L1Cache::records_in_flight() const {
    // A record holds its slot from its scatter's grant through its hand-off at
    // G+N+4, so a record staged this cycle still counts.
    uint32_t reserved = 0;
    for (const auto& apply : pending_applies_.next()) {
        if (apply.push_write_through) ++reserved;
    }
    if (staged_write_line_.value() >= 0) ++reserved;
    return reserved;
}

bool L1Cache::write_record_admits() const {
    // Every enqueue is reserved here, so a record always finds room on arrival.
    const uint32_t reserved = records_in_flight();
    if (reserved >= L1_WRITE_RECORD_SLOTS) return false;
    return write_buffer_.current_size() + reserved < write_buffer_depth_;
}

bool L1Cache::record_blinds_read(uint32_t line_addr) const {
    // Covers a record from its accepted scatter until it is staged; from the
    // staging cycle on, write_buffer_holds_line sees it, so the hold covers the
    // screen's blind window and not one cycle more.
    for (const auto& apply : pending_applies_.next()) {
        if (apply.push_write_through && apply.line_addr == line_addr) return true;
    }
    const auto& act = client_act_.next();
    return act.valid && act.direction == LinePortDirection::SCATTER &&
           act.line_addr == line_addr;
}

void L1Cache::accept_client_act(const ClientAct& act) {
    ClientAct staged = act;
    staged.valid = true;
    staged.delay = L1_CLIENT_GRANT_LATENCY_CYCLES;
    client_act_.set_next(staged);
}

uint32_t L1Cache::client_post_grant_hold() const {
    // Busy on the grant cycle (act still valid) and the one after; the
    // successor is accepted at G+2 (L1_CLIENT_PORT_CADENCE_TRAIL_CYCLES).
    return L1_CLIENT_PORT_CADENCE_TRAIL_CYCLES - 1;
}

void L1Cache::publish_outcome(CacheAttemptDisposition disposition,
                             uint32_t warp_id, bool is_store,
                             uint64_t issue_cycle) {
    CacheAttemptOutcome outcome;
    outcome.valid = true;
    outcome.disposition = disposition;
    outcome.warp_id = warp_id;
    outcome.is_store = is_store;
    outcome.issue_cycle = issue_cycle;
    attempt_outcome_.set_next(outcome);
}

bool L1Cache::miss_alloc_shadows_line(uint32_t line_addr) const {
    const auto& committed = miss_act_.current();
    if (committed.valid && committed.entry.cache_line_addr == line_addr) return true;
    const auto& staged = miss_act_.next();
    return staged.valid && staged.entry.cache_line_addr == line_addr;
}

bool L1Cache::chain_survives_release(uint32_t line_addr, uint32_t released) const {
    // Decided at the release, not carried from the drain's grant, because the
    // chain can grow between the two: the RTL's chain-growth pin-clear
    // suppression, over the file's live contents and the registered disposition.
    if (miss_alloc_shadows_line(line_addr)) return true;
    for (uint32_t i = 0; i < mshrs_.num_entries(); ++i) {
        if (i == released) continue;
        const auto& e = mshrs_.current_at(i);
        if (e.valid && e.cache_line_addr == line_addr) return true;
    }
    return false;
}

void L1Cache::commit_miss_alloc() {
    auto& act = miss_act_.next_mut();
    if (!act.valid) return;
    if (act.delay > 0) {
        act.delay--;
        if (act.delay > 0) return;
    }
    // MSHR_FULL re-tested against the verdict in hand, waiting in place (§5.3; the
    // RTL's `ms_alloc_valid` gate in rtl/core/lsu_l1.sv). With one command in flight
    // and this the only allocator, the file cannot fill between verdict and allocate,
    // so the branch is unreachable.
    if (!mshrs_.has_free()) {
        stats_.mshr_stall_cycles++;
        stalled_.drive(true);
        stall_reason_.drive(CacheStallReason::MSHR_FULL);
        return;
    }
    // §5.4's read hold. It always clears: records reach the transport with no
    // dependence on the client face.
    if (record_blinds_read(act.entry.cache_line_addr)) {
        stats_.record_read_hold_cycles++;
        return;
    }
    const int mshr_idx = mshrs_.allocate(act.entry);

    auto& miss_ev = last_miss_event_.next_mut();
    miss_ev.valid = true;
    miss_ev.warp_id = act.entry.warp_id;
    miss_ev.line_addr = act.entry.cache_line_addr;
    miss_ev.is_store = act.entry.is_store;
    miss_ev.pc = act.entry.pc;
    miss_ev.raw_instruction = act.entry.raw_instruction;
    miss_ev.merged_secondary = act.merged_secondary;

    if (act.merged_secondary) {
        // The tail is re-read: a resident chaining access (§5.4) has no install
        // ahead of it, so its chain can drain before the allocate. The RTL bounces
        // that attempt (`act_chain_gone`); here the entry stands as its own chain
        // head on the still-pinned line (chain_survives_release kept the pin).
        const int tail_idx =
            mshrs_.find_chain_tail(act.entry.cache_line_addr);
        if (tail_idx >= 0) {
            mshrs_.next_at(static_cast<uint32_t>(tail_idx)).next_in_chain =
                static_cast<uint32_t>(mshr_idx);
        }
        if (act.entry.is_store) {
            stats_.mshr_merged_stores++;
        } else {
            stats_.mshr_merged_loads++;
        }
    } else {
        // The primary's read, screened by step_external_reads.
        PendingExternalRead read;
        read.line_addr = act.entry.cache_line_addr;
        read.mshr_index = static_cast<uint32_t>(mshr_idx);
        read_queue_.next_mut().push_back(read);
    }

    publish_outcome(CacheAttemptDisposition::ALLOCATED, act.entry.warp_id,
                    act.entry.is_store, act.entry.issue_cycle);
    act.valid = false;
}

void L1Cache::grant_client_act() {
    auto& act = client_act_.next_mut();
    if (!act.valid) return;
    if (act.delay > 0) {
        act.delay--;
        if (act.delay > 0) return;
    }
    if (!line_port_free()) {
        stats_.line_port_wait_cmd_cycles++;
        return;
    }
    if (act.direction == LinePortDirection::GATHER &&
        reader_blocked_by_writer(act.set)) {
        stats_.line_port_wait_cmd_cycles++;
        return;
    }
    // §5.3.2's record-slot admission, tested where the scatter is requested; the
    // attempt waits in place.
    if (act.direction == LinePortDirection::SCATTER && !write_record_admits()) {
        stats_.write_buffer_stall_cycles++;
        stalled_.drive(true);
        stall_reason_.drive(CacheStallReason::WRITE_BUFFER_FULL);
        return;
    }
    claim_line_port(act.direction, act.set, act.beats);
    LinePortApply apply;
    apply.direction = act.direction;
    if (act.direction == LinePortDirection::GATHER) {
        apply.warp_id = act.warp_id;
        apply.gather_entry = act.gather_entry;
        apply.lane_mask = act.lane_mask;
        apply.values = act.values;
        apply.source = LoadGatherBufferFile::GatherWriteSource::HIT;
    } else {
        apply.push_write_through = true;
        apply.line_addr = act.line_addr;
    }
    schedule_apply(apply, act.beats);
    client_hold_left_.set_next(static_cast<uint8_t>(act.post_grant_hold));
    publish_outcome(CacheAttemptDisposition::GRANTED, act.warp_id, act.is_store,
                    act.issue_cycle);
    act.valid = false;
}

bool L1Cache::process_load(uint32_t addr, uint32_t warp_id, uint32_t lane_mask,
                           const std::array<uint32_t, WARP_SIZE>& results,
                           uint64_t issue_cycle, uint32_t pc, uint32_t raw_instruction,
                           uint8_t port_beat_cost, uint32_t gather_entry) {
    uint32_t set = get_set(addr);
    uint32_t tag = get_tag(addr);
    uint32_t line_addr = get_line_addr(addr);

    // Fill-conflict retry (§5.3 *Tag array*), ahead of every side effect so a
    // retried command leaves no partial state. A load miss in the install cycle
    // would otherwise chain onto a chain about to start draining and be orphaned.
    if (fill_installed_set_.value() == static_cast<int32_t>(set)) {
        stats_.fill_conflict_retry_cycles++;
        return false;
    }

    // Chain-close hold (pin_cleared_line_).
    if (pin_cleared_line_.value() == static_cast<int64_t>(get_line_addr(addr))) {
        stats_.chain_close_retry_cycles++;
        return false;
    }

    // The busy client face is the lane<->line subsystem refusing the command,
    // so it charges the same counter as a lost grant.
    if (client_face_busy()) {
        stats_.line_port_wait_cmd_cycles++;
        return false;
    }

    // Residency is not the hit condition (§5.4 *Guaranteed*): a resident access
    // is served directly only when no same-line chain still holds an undrained
    // member, else it chains behind the older secondaries. Such a resident
    // secondary is an ordinary secondary, and its line is already pinned.
    const auto& tags = tags_.current();
    const bool resident = tags[set].valid && tags[set].tag == tag;
    const int tail_idx = mshrs_.find_chain_tail(line_addr);
    if (resident && tail_idx < 0) {
        // Hit: granted at C+4 at the earliest, lanes written at G+N+3.
        ClientAct act;
        act.direction = LinePortDirection::GATHER;
        act.beats = resolve_port_beats(port_beat_cost);
        act.set = set;
        act.warp_id = warp_id;
        act.gather_entry = gather_entry;
        act.lane_mask = lane_mask;
        act.values = results;
        act.post_grant_hold = client_post_grant_hold();
        act.issue_cycle = issue_cycle;
        accept_client_act(act);
        stats_.cache_hits++;
        stats_.load_hits++;
        return true;
    }

    // Line-pin stall: the request is not accepted, so no miss counter moves. A
    // resident chaining access never reaches it, since it installs no tag.
    if (tags[set].valid && tags[set].tag != tag && tags[set].pinned) {
        stats_.line_pin_stall_cycles++;
        stalled_.drive(true);
        stall_reason_.drive(CacheStallReason::LINE_PINNED);
        auto& pin_ev = last_pin_stall_event_.next_mut();
        pin_ev.valid = true;
        pin_ev.warp_id = warp_id;
        pin_ev.requested_line_addr = line_addr;
        pin_ev.pinned_line_addr = tags[set].tag * num_sets_ + set;
        pin_ev.is_store = false;
        return false;
    }

    if (!mshrs_.has_free()) {
        stats_.mshr_stall_cycles++;
        stalled_.drive(true);
        stall_reason_.drive(CacheStallReason::MSHR_FULL);
        return false;
    }

    // Hit/miss is the tag's answer alone; a resident access that chains counts as
    // a hit and also in resident_chained_accesses.
    if (resident) {
        stats_.cache_hits++;
        stats_.load_hits++;
        stats_.resident_chained_accesses++;
    } else {
        stats_.cache_misses++;
        stats_.load_misses++;
    }

    MSHREntry entry;
    entry.cache_line_addr = line_addr;
    entry.is_store = false;
    entry.warp_id = warp_id;
    entry.gather_entry = gather_entry;
    entry.pc = pc;
    entry.raw_instruction = raw_instruction;
    entry.issue_cycle = issue_cycle;
    entry.results = results;
    entry.lane_mask = lane_mask;
    entry.is_secondary = (tail_idx >= 0);
    // Charged at this entry's own drain, whose lane group is this request's.
    entry.port_beat_cost = port_beat_cost;

    PendingMissAlloc act;
    act.valid = true;
    act.delay = L1_ACT_LATENCY_CYCLES;
    act.entry = entry;
    act.merged_secondary = (tail_idx >= 0);
    miss_act_.set_next(act);

    // An allocate-only command frees the face L1_CLIENT_ALLOC_CADENCE_CYCLES after
    // the accept.
    client_hold_left_.set_next(
        static_cast<uint8_t>(L1_CLIENT_ALLOC_CADENCE_CYCLES - 1));
    return true;  // Request accepted (but result will come later)
}

bool L1Cache::process_store(uint32_t line_addr, uint32_t warp_id, uint64_t issue_cycle,
                            uint32_t pc, uint32_t raw_instruction,
                            uint8_t port_beat_cost) {
    uint32_t addr = line_addr * line_size_;
    uint32_t set = get_set(addr);
    uint32_t tag = get_tag(addr);

    // Fill-conflict retry, as on the load path.
    if (fill_installed_set_.value() == static_cast<int32_t>(set)) {
        stats_.fill_conflict_retry_cycles++;
        return false;
    }

    // The chain-close hold, exactly as on the load path.
    if (pin_cleared_line_.value() == static_cast<int64_t>(line_addr)) {
        stats_.chain_close_retry_cycles++;
        return false;
    }

    if (client_face_busy()) {
        stats_.line_port_wait_cmd_cycles++;
        return false;
    }

    // As on the load path, a same-line chain sends the store down the secondary
    // path whether or not the line is resident, so it cannot reach memory ahead
    // of an older secondary's record (§5.4).
    const auto& tags = tags_.current();
    const bool resident = tags[set].valid && tags[set].tag == tag;
    const int tail_idx = mshrs_.find_chain_tail(line_addr);

    // Store hit and written-around miss are the same compose pass, whose tap is
    // the write-through record (spec §5.3 *Write miss*); the model carries no line
    // data, so the suppressed array write is invisible here. A store that finds a
    // same-line MSHR must chain instead: written around an in-flight fill, it
    // would be overwritten by the stale fetched line.
    if (tail_idx < 0) {
        ClientAct act;
        act.direction = LinePortDirection::SCATTER;
        act.beats = resolve_port_beats(port_beat_cost);
        act.set = set;
        act.line_addr = line_addr;
        act.warp_id = warp_id;
        act.is_store = true;
        act.issue_cycle = issue_cycle;
        act.post_grant_hold = client_post_grant_hold();
        accept_client_act(act);
        if (resident) {
            stats_.cache_hits++;
            stats_.store_hits++;
        } else {
            stats_.cache_misses++;
            stats_.store_misses++;
            stats_.write_around_store_misses++;
            // No miss trace event: that event marks an MSHR allocation.
        }
        return true;
    }

    // Store secondary: pin check first, as on the load path.
    if (tags[set].valid && tags[set].tag != tag && tags[set].pinned) {
        stats_.line_pin_stall_cycles++;
        stalled_.drive(true);
        stall_reason_.drive(CacheStallReason::LINE_PINNED);
        auto& pin_ev = last_pin_stall_event_.next_mut();
        pin_ev.valid = true;
        pin_ev.warp_id = warp_id;
        pin_ev.requested_line_addr = line_addr;
        pin_ev.pinned_line_addr = tags[set].tag * num_sets_ + set;
        pin_ev.is_store = true;
        return false;
    }

    if (!mshrs_.has_free()) {
        stats_.mshr_stall_cycles++;
        stalled_.drive(true);
        stall_reason_.drive(CacheStallReason::MSHR_FULL);
        return false;
    }

    // Hit/miss is the tag's answer, as on the load path.
    if (resident) {
        stats_.cache_hits++;
        stats_.store_hits++;
        stats_.resident_chained_accesses++;
    } else {
        stats_.cache_misses++;
        stats_.store_misses++;
    }

    MSHREntry entry;
    entry.cache_line_addr = line_addr;
    entry.is_store = true;
    entry.warp_id = warp_id;
    entry.pc = pc;
    entry.raw_instruction = raw_instruction;
    entry.issue_cycle = issue_cycle;
    entry.is_secondary = true;
    // Charged at the secondary drain's compose pass.
    entry.port_beat_cost = port_beat_cost;

    // A store only ever chains, inheriting the primary's external read.
    PendingMissAlloc act;
    act.valid = true;
    act.delay = L1_ACT_LATENCY_CYCLES;
    act.entry = entry;
    act.merged_secondary = true;
    miss_act_.set_next(act);

    client_hold_left_.set_next(
        static_cast<uint8_t>(L1_CLIENT_ALLOC_CADENCE_CYCLES - 1));
    return true;
}

void L1Cache::grant_fill_install() {
    auto& pf = pending_fill_.next_mut();
    if (!pf.valid || pf.granted) return;
    // The countdown starts the cycle after B.
    if (fill_taken_.value()) return;
    if (pf.delay > 0) {
        pf.delay--;
        if (pf.delay > 0) return;
    }

    const auto& mshr = mshrs_.current_at(pf.response.mshr_id);
    assert(!mshr.is_secondary && "fill response must complete a primary MSHR");

    uint32_t addr = mshr.cache_line_addr * line_size_;
    uint32_t set = get_set(addr);
    uint32_t new_tag = get_tag(addr);

    // A set pinned by a different line's chain cannot be evicted: defer, and
    // retry each cycle from `pending_fill_`.
    const auto& tags = tags_.current();
    if (tags[set].valid && tags[set].pinned && tags[set].tag != new_tag) {
        stats_.line_pin_stall_cycles++;
        auto& fill_ev = last_fill_event_.next_mut();
        fill_ev.valid = true;
        fill_ev.warp_id = mshr.warp_id;
        fill_ev.line_addr = mshr.cache_line_addr;
        fill_ev.is_store = mshr.is_store;
        fill_ev.pc = mshr.pc;
        fill_ev.raw_instruction = mshr.raw_instruction;
        fill_ev.chain_length_at_fill = 0;
        fill_ev.deferred = true;
        return;
    }

    // The install is a writer at the fixed whole-line charge and extracts nothing;
    // the primary's GATHER replay serves the waiting lanes (§5.3.1).
    if (!line_port_free()) {
        stats_.line_port_wait_fill_cycles++;
        return;
    }

    // Count the full chain length at install time for tracing.
    uint32_t chain_length = 1;
    for (uint32_t nxt = mshr.next_in_chain; nxt != MSHREntry::INVALID_MSHR;
         nxt = mshrs_.current_at(nxt).next_in_chain) {
        chain_length++;
    }

    claim_line_port(LinePortDirection::SCATTER, set, line_port_beats_per_op_);
    // Every install sets the chain pin at its grant: the primary's own drain has
    // yet to read the line (§5.3.1 *Line pinning*).
    tags_.next_mut()[set].pinned = true;

    LinePortApply apply;
    apply.direction = LinePortDirection::SCATTER;
    apply.tag_install = true;
    apply.set = set;
    apply.tag = new_tag;
    apply.primary_index = pf.response.mshr_id;
    schedule_apply(apply, line_port_beats_per_op_);
    pf.granted = true;

    auto& fill_ev = last_fill_event_.next_mut();
    fill_ev.valid = true;
    fill_ev.warp_id = mshr.warp_id;
    fill_ev.line_addr = mshr.cache_line_addr;
    fill_ev.is_store = mshr.is_store;
    fill_ev.pc = mshr.pc;
    fill_ev.raw_instruction = mshr.raw_instruction;
    fill_ev.chain_length_at_fill = chain_length;
}

void L1Cache::handle_responses() {
    // Retire one write completion per cycle, ahead of every early return, so the
    // channel never waits behind a fill. It carries no cache-side accounting; it
    // retires the write from the backend's outstanding set, which kernel
    // completion waits on (§5.6.1).
    if (mem_if_.current_has_write_ack()) {
        mem_if_.stage_write_ack_pop();
    }

    // The fill FSM holds one line at a time, so lines install in arrival order.
    if (pending_fill_.current().valid) return;

    // Read fills only; write completions use the channel drained above.
    if (!mem_if_.current_has_response()) return;
    auto resp = mem_if_.current_response_front();
    // Ids at or above num_mshrs belong to the copy engine (spec §5.3.4): leave
    // the head unpopped for the engine, which evaluates later in the sweep.
    if (resp.mshr_id >= mshrs_.num_entries()) return;
    mem_if_.stage_response_pop();

    auto& pf = pending_fill_.next_mut();
    pf.valid = true;
    pf.granted = false;
    pf.response = resp;
    fill_taken_.drive(true);
    // The install reaches the pins at B+5 (L1_FILL_ARBITRATION_CYCLES).
    pf.delay = L1_FILL_ARBITRATION_CYCLES + L1_RANK_LATENCY_CYCLES;
}

void L1Cache::drain_chain_head() {
    // Drain the first chain head (no valid same-line entry links to it) whose line
    // is resident and pinned. A primary heads its own chain and replays here once
    // its install completes.
    const uint32_t n = mshrs_.num_entries();
    for (uint32_t i = 0; i < n; ++i) {
        const auto& cand = mshrs_.current_at(i);
        if (!cand.valid) continue;
        // Granted already; its release is not yet visible.
        if (cand.draining) continue;
        if (!cand.is_secondary && !cand.fill_installed) continue;

        uint32_t line_addr = cand.cache_line_addr;
        uint32_t addr = line_addr * line_size_;
        uint32_t set = get_set(addr);
        uint32_t tag = get_tag(addr);
        const auto& tags = tags_.current();
        if (!tags[set].valid || tags[set].tag != tag || !tags[set].pinned) {
            continue;
        }

        // A predecessor whose release has not committed still links here, which
        // paces a chain at one member per port period.
        bool is_head = true;
        for (uint32_t j = 0; j < n; ++j) {
            if (j == i) continue;
            const auto& other = mshrs_.current_at(j);
            if (!other.valid) continue;
            if (other.cache_line_addr != line_addr) continue;
            if (other.next_in_chain == i) {
                is_head = false;
                break;
            }
        }
        if (!is_head) continue;

        // Drain exactly one per cycle.
        const uint32_t beats = resolve_port_beats(cand.port_beat_cost);
        LinePortApply apply;
        if (cand.is_store) {
            if (!write_record_admits()) {
                // Record-slot backpressure; retry next cycle, no stall counter.
                return;
            }
            // Each chain member pays its own compose grant.
            if (!line_port_free()) {
                stats_.line_port_wait_drain_cycles++;
                return;
            }
            apply.direction = LinePortDirection::SCATTER;
            apply.push_write_through = true;
            apply.line_addr = line_addr;
        } else {
            // Load drain: a GATHER reader, so it also waits out a same-row writer.
            if (!line_port_free()) {
                stats_.line_port_wait_drain_cycles++;
                return;
            }
            if (reader_blocked_by_writer(set)) {
                stats_.line_port_wait_drain_cycles++;
                return;
            }
            apply.direction = LinePortDirection::GATHER;
            apply.warp_id = cand.warp_id;
            apply.gather_entry = cand.gather_entry;
            apply.lane_mask = cand.lane_mask;
            apply.values = cand.results;
            // FILL source, so a port collision charges the HIT side.
            apply.source = LoadGatherBufferFile::GatherWriteSource::FILL;
        }
        claim_line_port(apply.direction, set, beats);
        schedule_apply(apply, beats);

        if (cand.is_secondary) {
            stats_.secondary_drain_cycles++;
            auto& drain_ev = last_drain_event_.next_mut();
            drain_ev.valid = true;
            drain_ev.warp_id = cand.warp_id;
            drain_ev.line_addr = line_addr;
            drain_ev.is_store = cand.is_store;
            drain_ev.pc = cand.pc;
            drain_ev.raw_instruction = cand.raw_instruction;
        }
        // Released at the drain's grant: presented next cycle
        // (L1_MSHR_RELEASE_LAG_CYCLES), with the pin clear for a chain's last member.
        mshrs_.next_at(i).draining = true;
        PendingMSHRRelease release;
        release.valid = true;
        release.index = i;
        release.clear_pin = (cand.next_in_chain == MSHREntry::INVALID_MSHR);
        release.set = set;
        release.line_addr = line_addr;
        pending_release_.set_next(release);
        return;
    }
}

void L1Cache::drain_write_buffer() {
    // Submit one entry per cycle; on a backend stall the entry stays for retry.
    if (write_buffer_.current_empty()) return;
    // Reads strictly over writes (§5.6): a write starts only with no read head,
    // or a head whose valid verdict is MATCH.
    if (read_holds_port_.value()) return;
    if (mem_if_.next_write_request_stall(write_buffer_.current_front())) {
        // The boundary capture records the stall where it holds a pending drain.
        mem_if_.trace_request_stall();
        return;
    }
    mem_if_.set_next_write_request(write_buffer_.current_front());
    write_buffer_.stage_pop();
}

void L1Cache::evaluate() {
    // Seed in place; load_cmd_, store_cmd_ and attempt_outcome_ are PulseRegs,
    // which clear at commit.
    stalled_.reset();
    stall_reason_.reset();
    fill_installed_set_.reset();
    staged_write_line_.reset();
    pin_cleared_line_.reset();
    read_holds_port_.reset();
    fill_taken_.reset();
    // Trace events default to not-valid; the other fields are dead then. Each
    // clear is guarded on the flag being set, because next_mut() marks the
    // register dirty and would defeat the dirty-flag skip (reg.h); when the flag
    // is already clear, staged and committed values are identical.
    last_miss_event_.seed();
    if (last_miss_event_.next().valid) {
        last_miss_event_.next_mut().valid = false;
    }
    last_fill_event_.seed();
    if (last_fill_event_.next().valid || last_fill_event_.next().deferred) {
        auto& fill_ev = last_fill_event_.next_mut();
        fill_ev.valid = false;
        fill_ev.deferred = false;
    }
    last_drain_event_.seed();
    if (last_drain_event_.next().valid) {
        last_drain_event_.next_mut().valid = false;
    }
    last_pin_stall_event_.seed();
    if (last_pin_stall_event_.next().valid) {
        last_pin_stall_event_.next_mut().valid = false;
    }
    pending_fill_.seed();
    tags_.seed();
    mshrs_.seed_next();
    line_port_beats_left_.seed();
    pending_applies_.seed();
    writer_row_.seed();
    writer_block_left_.seed();
    client_act_.seed();
    client_hold_left_.seed();
    pending_release_.seed();
    read_queue_.seed();
    read_screen_valid_.seed();
    read_screen_match_.seed();
    miss_act_.seed();

    // Age the client face's cadence hold before anything reads it.
    if (client_hold_left_.current() > 0) {
        client_hold_left_.set_next(
            static_cast<uint8_t>(client_hold_left_.current() - 1));
    }

    advance_line_port();
    apply_line_port_results();

    // Present the release a drain staged one cycle ago.
    retire_pending_release();

    // FILL > secondary drain > HIT by call order. An act that has won the rank
    // is committed, so a fill ready behind a waiting hit follows it.
    handle_responses();
    grant_fill_install();
    drain_chain_head();
    grant_client_act();
    // A miss disposition never contends for the network.
    commit_miss_alloc();

    // Present the command coalescing staged last cycle; acceptance is published
    // on next_cmd_ready_.
    next_cmd_ready_.reset();
    int processed_count = 0;
    if (load_cmd_.current().valid) {
        const auto& lc = load_cmd_.current();
        bool ok = process_load(lc.addr, lc.warp_id, lc.lane_mask, lc.results,
                               lc.issue_cycle, lc.pc, lc.raw_instruction,
                               lc.port_beat_cost, lc.gather_entry);
        if (ok) {
            next_cmd_ready_.drive(true);
            ++processed_count;
        }
    }
    if (store_cmd_.current().valid) {
        const auto& sc = store_cmd_.current();
        bool ok = process_store(sc.line_addr, sc.warp_id, sc.issue_cycle, sc.pc,
                                sc.raw_instruction, sc.port_beat_cost);
        if (ok) {
            next_cmd_ready_.drive(true);
            ++processed_count;
        }
    }
    // Coalescing stages one command type at a time.
    assert(processed_count <= 1 &&
           "valid/ready handshake: cache processed >1 cmd in a single cycle");

    // The screen runs last, so its verdict covers the record staged this cycle.
    step_external_reads();
}

void L1Cache::set_next_load_cmd(uint32_t addr, uint32_t warp_id, uint32_t lane_mask,
                                const std::array<uint32_t, WARP_SIZE>& results,
                                uint64_t issue_cycle, uint32_t pc,
                                uint32_t raw_instruction, uint8_t port_beat_cost,
                                uint32_t gather_entry) {
    // Coalescing may re-stage every cycle; the PulseReg slot is empty after commit.
    auto& lc = load_cmd_.next_mut();
    lc.valid = true;
    lc.addr = addr;
    lc.warp_id = warp_id;
    lc.gather_entry = gather_entry;
    lc.lane_mask = lane_mask;
    lc.results = results;
    lc.issue_cycle = issue_cycle;
    lc.pc = pc;
    lc.raw_instruction = raw_instruction;
    lc.port_beat_cost = port_beat_cost;
}

void L1Cache::set_next_store_cmd(uint32_t line_addr, uint32_t warp_id,
                                 uint64_t issue_cycle, uint32_t pc,
                                 uint32_t raw_instruction, uint8_t port_beat_cost) {
    auto& sc = store_cmd_.next_mut();
    sc.valid = true;
    sc.line_addr = line_addr;
    sc.warp_id = warp_id;
    sc.issue_cycle = issue_cycle;
    sc.pc = pc;
    sc.raw_instruction = raw_instruction;
    sc.port_beat_cost = port_beat_cost;
}

bool L1Cache::any_pinned_tag() const {
    for (const auto& t : tags_.current()) {
        if (t.pinned) return true;
    }
    return false;
}

CacheStallReason L1Cache::next_cmd_stall_reason() const {
    if (!mshrs_.has_free()) return CacheStallReason::MSHR_FULL;
    if (write_buffer_.current_size() >= write_buffer_depth_) return CacheStallReason::WRITE_BUFFER_FULL;
    if (any_pinned_tag()) return CacheStallReason::LINE_PINNED;
    // The network carrying an operation, or the client face held by an attempt.
    if (line_port_beats_left_.current() > 0 || client_face_busy()) {
        return CacheStallReason::PORT_BUSY;
    }
    return CacheStallReason::NONE;
}

void L1Cache::commit() {
    commit_all();
    mshrs_.commit();
    // Keeps the wire from reaching a direct-API call after commit.
    fill_installed_set_.reset();
}

bool L1Cache::is_idle() const {
    // Any work whose effect has not landed keeps the cache busy, including a
    // command staged this cycle (the next() reads). A write that has left the
    // write buffer is the backend's to account for (mem_if.is_idle(), §5.6.1).
    return !pending_fill_.current().valid && !mshrs_.has_active() && write_buffer_.current_empty()
           && line_port_beats_left_.current() == 0
           && pending_applies_.current().empty()
           && !client_act_.current().valid && client_hold_left_.current() == 0
           && !pending_release_.current().valid
           && !miss_act_.current().valid
           && read_queue_.current().empty()
           && !load_cmd_.current().valid && !load_cmd_.next().valid
           && !store_cmd_.current().valid && !store_cmd_.next().valid;
}

uint32_t L1Cache::active_mshr_count() const {
    uint32_t count = 0;
    for (uint32_t i = 0; i < mshrs_.num_entries(); ++i) {
        if (mshrs_.current_at(i).valid) {
            count++;
        }
    }
    return count;
}

std::vector<uint32_t> L1Cache::active_mshr_warps() const {
    std::vector<uint32_t> warps;
    for (uint32_t i = 0; i < mshrs_.num_entries(); ++i) {
        if (mshrs_.current_at(i).valid) {
            warps.push_back(mshrs_.current_at(i).warp_id);
        }
    }
    return warps;
}

void L1Cache::reset() {
    // reset_all() empties the tag vector, so it is re-sized here.
    reset_all();
    tags_.initialize(std::vector<CacheTag>(num_sets_));
    mshrs_.reset();
    stalled_.reset();
    stall_reason_.reset();
    next_cmd_ready_.reset();
    fill_installed_set_.reset();
    staged_write_line_.reset();
    pin_cleared_line_.reset();
    read_holds_port_.reset();
    fill_taken_.reset();
}

uint32_t L1Cache::pinned_line_count() const {
    uint32_t count = 0;
    for (const auto& t : tags_.current()) {
        if (t.valid && t.pinned) count++;
    }
    return count;
}

uint32_t L1Cache::secondary_mshr_count() const {
    uint32_t count = 0;
    for (uint32_t i = 0; i < mshrs_.num_entries(); ++i) {
        const auto& m = mshrs_.current_at(i);
        if (m.valid && m.is_secondary) count++;
    }
    return count;
}

} // namespace gpu_sim
