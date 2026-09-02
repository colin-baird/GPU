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
    // A warp's lanes must partition evenly into beats — the sequencer is a
    // fixed beat counter, not a residue-aware one. SimConfig::validate()
    // enforces this too. The countdown is a uint8_t, which WARP_SIZE beats
    // fit comfortably.
    assert(line_port_beat_lanes >= 1 && line_port_beat_lanes <= WARP_SIZE &&
           WARP_SIZE % line_port_beat_lanes == 0 &&
           "line_port_beat_lanes must divide WARP_SIZE");
    // Enroll every Reg / RegFifo / PulseReg so reset_all() / commit_all()
    // drive them uniformly. The cache has no seed_next() — it self-seeds
    // the carry-forward Regs in-place at the top of evaluate() (see the
    // seed block). The load_cmd_ / store_cmd_ slots are PulseReg<T>, which
    // is self-clearing at commit, so they need no entry in the in-place
    // seed block. See cache.h above register declarations and
    // resources/timing_discipline.md.
    register_state(&tags_, &write_buffer_, &pending_fill_,
                   &last_miss_event_, &last_fill_event_,
                   &last_drain_event_, &last_pin_stall_event_,
                   &load_cmd_, &store_cmd_,
                   &line_port_beats_left_, &pending_applies_,
                   &writer_row_, &writer_block_left_,
                   &client_act_, &client_hold_left_, &pending_release_,
                   &read_queue_, &read_screen_valid_, &read_screen_match_,
                   &miss_act_, &attempt_outcome_);
    // Initial tag vector sizing. reset() applies the same sizing through
    // reset_all() + explicit re-sizing, but the constructor needs the vector
    // initialized to num_sets_ elements before any evaluate()/process_load can
    // index it.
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
    // Scans the whole committed FIFO, including an entry whose drain was
    // already staged this cycle. That inclusion is load-bearing, not
    // conservatism for its own sake: the write reaches the port a whole cycle
    // ahead of the read rather than alongside it. The record staged this cycle
    // counts too — the enqueue and the entry's appearance in the buffer are one
    // event architecturally, and only the registered forward edge separates
    // them (§5.3.2's RTL note).
    if (staged_write_line_.value() == static_cast<int64_t>(line_addr)) return true;
    for (uint32_t queued : write_buffer_.current()) {
        if (queued == line_addr) return true;
    }
    return false;
}

bool L1Cache::queue_write_through(uint32_t line_addr) {
    // Single, fallible enqueue wrapper. The write buffer has one enqueue port
    // per cycle: if it is already claimed, refuse without staging anything.
    if (write_buffer_.port_claimed()) {
        stats_.write_buffer_port_conflict_cycles++;
        return false;
    }
    // Claim the port and stage the enqueue (applied to write_buffer_ at
    // commit). A queued write-through pins nothing: the write is done as far
    // as the cache is concerned once it is in the buffer, and the §5.4
    // store->load ordering is closed by the read-ordering screen at
    // submission and by the external port past it.
    write_buffer_.claim_port();
    write_buffer_.stage_push(line_addr);
    staged_write_line_.drive(static_cast<int64_t>(line_addr));
    return true;
}

bool L1Cache::line_port_free() const {
    // Committed term: no beats owed from an earlier grant. Staged term: no
    // operation granted earlier this cycle is still holding the network past
    // the cycle boundary. The staged term is an intra-stage self-read of a
    // value this same evaluate() staged — the network is one physical
    // resource, so the second contender in a cycle must see the first
    // contender's claim.
    //
    // The final-beat cycle is still occupied (its committed count is 1), so
    // the earliest regrant is the cycle after it.
    return line_port_beats_left_.current() == 0 && line_port_beats_left_.next() == 0;
}

bool L1Cache::reader_blocked_by_writer(uint32_t set) const {
    return writer_block_left_.current() > 0 && writer_row_.current() == set;
}

bool L1Cache::client_face_busy() const {
    // One command is in flight, whichever kind: a port-consuming act bidding
    // for the network, a miss disposition waiting on the MSHR file, or the
    // cadence hold that outlives either. `cmd_stall` stays asserted for the
    // whole attempt (§5.3), so a second command is never admitted behind one.
    return client_act_.current().valid || client_act_.next().valid ||
           miss_act_.current().valid || miss_act_.next().valid ||
           client_hold_left_.current() > 0;
}

void L1Cache::claim_line_port(LinePortDirection direction, uint32_t set,
                              uint32_t beats) {
    stats_.line_port_busy_cycles++;
    line_port_beats_left_.set_next(static_cast<uint8_t>(beats - 1));
    if (direction == LinePortDirection::SCATTER) {
        // A writer occupies the array's write window from grant+3 through its
        // last compose write at grant+beats+2, and a reader of that same row
        // is refused for the whole of it. The count is read before this
        // cycle's decrement, so it is one shorter than the span.
        writer_row_.set_next(set);
        writer_block_left_.set_next(
            static_cast<uint8_t>(beats + L1_ROW_TURNAROUND_TRAIL_CYCLES - 1));
    }
}

void L1Cache::schedule_apply(LinePortApply apply, uint32_t beats) {
    // A store's write-through record is the compose tap one rank behind the
    // array's own result; everything else — a GATHER's lanes, and an install's
    // completion — lands on the array's published G+N+3 schedule.
    apply.delay = beats + (apply.push_write_through
                               ? L1_STORE_RECORD_TRAIL_CYCLES
                               : L1_ARRAY_RESULT_TRAIL_CYCLES);
    pending_applies_.next_mut().push_back(apply);
}

void L1Cache::apply_line_port_results() {
    auto& queue = pending_applies_.next_mut();
    if (queue.empty()) return;
    // Grants are at least one operation's beats apart and every trail is the
    // same fixed length, so the queue is in delay order and at most its head
    // can be due. Decrement in place and land the head when it expires.
    for (auto& entry : queue) {
        if (entry.delay > 0) entry.delay--;
    }
    while (!queue.empty() && queue.front().delay == 0) {
        const LinePortApply& apply = queue.front();
        if (apply.tag_install) {
            // The install completes: the tag flips now and not before, so a
            // command that hit a partially installed line cannot exist. A
            // command presented on this cycle is refused and retried against
            // the post-fill tags.
            auto& tag_slot = tags_.next_mut()[apply.set];
            tag_slot.valid = true;
            tag_slot.tag = apply.tag;
            fill_installed_set_.drive(static_cast<int32_t>(apply.set));
            // The primary replays out of the installed row through the
            // ordinary GATHER path; it becomes drain-eligible from the next
            // cycle, which is where its replay is granted.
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
    // A suppressed clear is never a leaked pin: whatever kept the chain alive
    // becomes its tail and clears the pin at its own drain.
    if (rel.clear_pin && !chain_survives_release(rel.line_addr, rel.index)) {
        tags_.next_mut()[rel.set].pinned = false;
        pin_cleared_line_.drive(static_cast<int64_t>(rel.line_addr));
    }
    pending_release_.next_mut().valid = false;
}

void L1Cache::step_external_reads() {
    // The read queue is read as the staged view: a primary's allocate pushes
    // its read earlier in this same evaluate, and the MSHR publishes it on the
    // cycle it allocates. Only the SCREEN's verdict is registered.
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
            // Held: the matching write drains first, and the port's own
            // same-address ordering covers everything past submission.
            stats_.read_screen_hold_cycles++;
        } else {
            mem_if_.set_next_read_request(queue.front().line_addr,
                                          queue.front().mshr_index);
            queue.pop_front();
            popped = true;
        }
    }
    // The verdict is a property of the live set of buffered writes and of the
    // head it was computed for: it clears on every pop and becomes available
    // one cycle after a head is present, so every read head spends exactly one
    // cycle ineligible while its any-match bit is computed.
    read_screen_valid_.set_next(!queue.empty() && !popped);
    read_screen_match_.set_next(!queue.empty() &&
                                write_buffer_holds_line(queue.front().line_addr));
}

uint32_t L1Cache::records_in_flight() const {
    // §5.3.2's RECORD LEDGER, as an occupancy: every record reserved but not
    // yet accepted by the transport. A record takes its slot at its scatter's
    // GRANT, accumulates over the compose tap's run, and is handed to the
    // transport at G+N+4 — so the slot is held for N+5 cycles counting the
    // cycle of the hand-off itself, which is why a record staged this cycle
    // still counts.
    uint32_t reserved = 0;
    for (const auto& apply : pending_applies_.next()) {
        if (apply.push_write_through) ++reserved;
    }
    if (staged_write_line_.value() >= 0) ++reserved;
    return reserved;
}

bool L1Cache::write_record_admits() const {
    // Two terms, and both are §5.3.2's. The SLOT count is the cache-side gate:
    // at L1_WRITE_RECORD_SLOTS occupied the scatter is not requested and
    // WRITE_BUFFER_FULL is reported. The DEPTH term is how the transport's own
    // backpressure reaches a store: a record cannot leave its slot while the
    // write queue is full, so the slots fill and the gate above closes. With
    // at most one enqueue per cycle and every enqueue reserved here, a record
    // always finds room when it arrives.
    const uint32_t reserved = records_in_flight();
    if (reserved >= L1_WRITE_RECORD_SLOTS) return false;
    return write_buffer_.current_size() + reserved < write_buffer_depth_;
}

bool L1Cache::record_blinds_read(uint32_t line_addr) const {
    // §5.4's READ HOLD. §5.3.2's read-ordering screen scans the write buffer,
    // so it sees a record only from the cycle the cache stages it there. A
    // record still INSIDE the cache — reserved by an accepted scatter, or
    // accumulating over its compose tap's run — is invisible to it, and a
    // same-line load miss allocating in that window would issue its external
    // read past a write it must follow. The allocate waits instead, which is
    // where the read is issued (§5.3.1). A record already staged is NOT
    // covered here: the screen has taken over responsibility for it on the
    // same cycle (write_buffer_holds_line includes the staged push), so the
    // hold covers the blind window and not one cycle more.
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
    // The client face's own recurrence, the same for EVERY port-consuming
    // command, store and load alike: the attempt's outcome is registered off
    // the grant and lands at grant+1, and the producer re-presents at grant+2,
    // so the face is busy on the grant cycle and the one after it — a
    // structural hold that does not scale with the operation's N. The
    // successor then bids for the network at its own grant, where
    // line_port_free() applies the port's N-cycle regrant, so the sustained
    // accept-to-accept cadence is max(GRANT_LATENCY + 2, N) = max(6, N) — six
    // for every operation up to the six-beat spread, N above it. The store's
    // record path does not set its period either: the two record slots
    // sustain one record per ceil((N+5)/2) cycles, at or under that cadence
    // at every N (§5.3.2's RTL note).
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
    // The chain pin's clear is decided HERE, at the release, and not carried
    // from the drain's grant: a chain can grow between the two. The file
    // offers the drain candidate before an allocate for the same line has
    // acted, so the entry that would be orphaned may not exist yet when the
    // grant reads `next_in_chain` — the RTL's chain-growth pin-clear
    // suppression, evaluated over the file's live contents rather than over a
    // pointer sampled a cycle earlier. Both halves matter: an entry already in
    // the file, and a disposition that has been registered but has not
    // allocated yet.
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
    // MSHR_FULL is re-tested here, against the verdict already in hand, and
    // the attempt waits in place until the file has room — the same
    // wait-in-place stall the port and the write buffer use (§5.3, and the
    // RTL's `alloc_valid = act_needs_alloc && !alloc_full`). Nothing about the
    // command is committed before this point, so waiting costs nothing but the
    // cycle, and the client face stays held for the whole of it.
    // With only one command in flight and this the sole allocator between
    // accept and act, the file cannot fill between them, so this branch is
    // structurally unreachable; it stays to mirror the RTL's alloc_valid gate.
    if (!mshrs_.has_free()) {
        stats_.mshr_stall_cycles++;
        stalled_.drive(true);
        stall_reason_.drive(CacheStallReason::MSHR_FULL);
        return;
    }
    // §5.4's READ HOLD (record_blinds_read). The allocate is where a primary
    // issues its external read, so it waits while a write-through record the
    // §5.3.2 screen cannot yet see names this line. Progress is unconditional:
    // records reach the transport with no dependence on the client face, so
    // the hold always clears.
    if (record_blinds_read(act.entry.cache_line_addr)) {
        stats_.record_read_hold_cycles++;
        return;
    }
    // Nothing is committed before the registered disposition: a store that
    // allocated early could not be recalled, and a load that allocated early
    // would fetch a line the verdict might still bounce.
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
        // THE CHAIN IS RE-READ HERE, NOT TRUSTED FROM THE VERDICT. A RESIDENT
        // chaining access (§5.4, RESIDENCY IS NOT THE HIT CONDITION) has no
        // install ahead of it to bounce it, so its chain CAN drain out from
        // under a disposition already registered — the fall the RTL answers by
        // bouncing the attempt and re-presenting it against a fresh verdict.
        // The model reaches the same end state a cycle sooner: the entry
        // simply stands as its own chain head on a line that is resident and
        // still pinned (the pin survives, because chain_survives_release
        // covers a registered-but-unallocated disposition and then this entry
        // itself), so it drains in place instead of being linked behind a
        // member that no longer exists.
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
        // The MSHR publishes the primary's read one cycle behind the allocate;
        // the transport then screens it against the buffered write-throughs
        // (step_external_reads).
        PendingExternalRead read;
        read.line_addr = act.entry.cache_line_addr;
        read.mshr_index = static_cast<uint32_t>(mshr_idx);
        read_queue_.next_mut().push_back(read);
    }

    // A miss retires on its ALLOCATE, not on an array grant: the response is
    // registered off this cycle, so it lands one cycle before a granted
    // attempt's would.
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
    // The act re-bids every cycle until its resource is won; the producer,
    // held by the busy client face, cannot tell a wait from a bounce.
    if (!line_port_free()) {
        stats_.line_port_wait_cmd_cycles++;
        return;
    }
    if (act.direction == LinePortDirection::GATHER &&
        reader_blocked_by_writer(act.set)) {
        stats_.line_port_wait_cmd_cycles++;
        return;
    }
    // §5.3.2's record-slot admission, tested where the scatter is requested:
    // at two records reserved-but-not-yet-accepted the scatter is not granted
    // and the attempt waits in place, exactly as it does for the network or
    // the MSHR file. This is the only condition under which the write path
    // paces a store at all.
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
    // A port-consuming attempt retires at the array GRANT: the rank's
    // operation is committed but a bounce is still possible after the load,
    // and only the client slot can be re-presented.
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

    // Fill-conflict retry: a load racing an install that completes into this
    // set this cycle is rejected and re-staged by coalescing's valid/ready
    // handshake. This precedes every tag read, MSHR access, side effect, and
    // trace event so a retried command leaves no partial state. Retrying
    // loads (not just stores) closes the orphaned-secondary hang — a load
    // miss in the install cycle would chain onto a chain that is about to
    // start draining.
    if (fill_installed_set_.value() == static_cast<int32_t>(set)) {
        stats_.fill_conflict_retry_cycles++;
        return false;
    }

    // A chain-closing pin clear is presented for this line this cycle: the
    // committed tag and MSHR file both still show the departing state, so a
    // verdict taken here would chain onto a tail that is already leaving and
    // a pin already committed to drop. Refuse and let the producer
    // re-present against the honest answer one cycle later.
    if (pin_cleared_line_.value() == static_cast<int64_t>(get_line_addr(addr))) {
        stats_.chain_close_retry_cycles++;
        return false;
    }

    // One command is in flight. The client face refuses while the previous
    // command's act is still bidding for the network or its cadence hold has
    // not expired (§5.3, *The command slot is held for the length of an
    // attempt*). That hold is the lane<->line subsystem refusing the command
    // just as a lost grant is, so it charges the same counter: with the
    // client cadence longer than the network's own regrant, the hold is in
    // fact the usual reason a client command waits.
    if (client_face_busy()) {
        stats_.line_port_wait_cmd_cycles++;
        return false;
    }

    // RESIDENCY IS NOT THE HIT CONDITION (§5.4 *Guaranteed*). The tag answers
    // HIT from the cycle a fill's install completes, but the chain that
    // install was fetched for keeps draining afterwards, one member per port
    // period — so a resident access served on residency alone would jump the
    // queue ahead of an older same-line secondary. The disposition is the
    // conjunction of two answers: served DIRECTLY only when the line is
    // resident AND no same-line chain still holds an un-drained member;
    // anything else chains. A resident secondary is not a new flow — same
    // allocate, same drain, same record path — and the pin already protects
    // the line, because the chain it joins is the chain whose install made the
    // line resident.
    const auto& tags = tags_.current();
    const bool resident = tags[set].valid && tags[set].tag == tag;
    const int tail_idx = mshrs_.find_chain_tail(line_addr);
    if (resident && tail_idx < 0) {
        // Cache hit. The disposition is registered and the array command rank
        // presents it to the lane<->line network four cycles from here; the
        // lanes reach the gather buffer a further N+3 cycles after that grant.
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

    // Line-pin stall, checked before accepting the request. A pin stall means
    // this request has not been accepted, so the miss/load-miss counters must
    // not be incremented here. A RESIDENT chaining access never reaches it:
    // its own line is the pinned one, and it installs no tag, so it can evict
    // nothing.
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

    // Hit/miss is the TAG's answer and nothing else, so a resident access that
    // chains counts as a hit here even though it is dispositioned as a
    // secondary; resident_chained_accesses is what makes that population
    // visible on its own.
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
    // Captured at allocation, charged at this entry's own drain: the drain's
    // lane group is exactly this request's, so its staging-time cost holds.
    entry.port_beat_cost = port_beat_cost;

    // A miss is not an array operation, so it never reaches the lane<->line
    // rank — but its disposition still rides the lookup pipeline: the file
    // allocates L1_ACT_LATENCY_CYCLES after the accept, and publishes the
    // primary's read one cycle later.
    PendingMissAlloc act;
    act.valid = true;
    act.delay = L1_ACT_LATENCY_CYCLES;
    act.entry = entry;
    act.merged_secondary = (tail_idx >= 0);
    miss_act_.set_next(act);

    // A command that only allocates never reaches the array rank, so the face
    // frees five cycles after the accept rather than on the port's cadence.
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

    // Fill-conflict retry: a store racing an install that completes into this
    // set this cycle is rejected and re-staged. Precedes every tag read, MSHR
    // access, side effect, and trace event.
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

    // The store's disposition takes the same conjunction the load's does
    // (RESIDENCY IS NOT THE HIT CONDITION, at process_load): a same-line chain
    // sends the store down the secondary path whether or not the line is
    // resident, because a store served in place over a live chain would reach
    // memory ahead of an older secondary's record (§5.4).
    const auto& tags = tags_.current();
    const bool resident = tags[set].valid && tags[set].tag == tag;
    const int tail_idx = mshrs_.find_chain_tail(line_addr);

    // Store hit and written-around store miss are the same act: a compose pass
    // over the lane<->line network whose tap becomes the write-through record.
    // The written-around form suppresses the array write, which the timing
    // model — carrying no line data — does not distinguish; what it shares
    // with the hit is the charge and the retry path (spec §5.3 *Write miss*).
    // The record-slot admission is not tested here: it is §5.3.2's gate at the
    // scatter's own grant, where the attempt waits in place.
    //
    // A store that DOES find a same-line MSHR takes the secondary path below:
    // writing around an in-flight fill would let the fill install data read
    // from memory before this store, leaving the resident line stale.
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
            // No cache_miss_alloc trace event: that event marks an MSHR
            // allocation, and this miss allocates nothing.
        }
        return true;
    }

    // Store secondary: pin check first. Non-acceptance path must not bump the
    // miss counters. A RESIDENT chaining store never reaches it, for the same
    // reason a resident chaining load does not.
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

    // Hit/miss is the TAG's answer, as on the load path.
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
    // Captured at allocation, charged at the secondary drain's compose pass.
    entry.port_beat_cost = port_beat_cost;

    // Chained onto the in-flight fill: the secondary inherits the primary's
    // external read and merges at drain. A store never allocates a primary, so
    // it never issues an external read of its own. Like a load miss, its
    // disposition is registered with the verdict and the file acts on it
    // L1_ACT_LATENCY_CYCLES later.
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
    // B — the cycle the fill FSM takes the line — is the cycle the descriptor
    // read is presented, so the countdown starts on the cycle AFTER it.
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

    // If the target set is currently pinned for a different line (another
    // line's chain is still draining), we cannot evict it. Defer this install
    // until the pin is released. The fill stays in `pending_fill_` and is
    // retried each cycle, so deferred fills install in chain-arrival order.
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

    // The install is an ordinary port operation writing one beat per cycle
    // into the same window a store compose uses, so it is a WRITER and always
    // costs the fixed whole-line charge. The install extracts nothing: the
    // lanes waiting on the line are served afterwards by the primary's own
    // GATHER replay out of the installed row.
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
    // EVERY install sets the chain pin, off the registered grant: the
    // installed line is the only copy of the fetched data and the primary's
    // own drain has yet to read it (§5.3.1 *Line pinning*).
    tags_.next_mut()[set].pinned = true;

    LinePortApply apply;
    apply.direction = LinePortDirection::SCATTER;
    apply.tag_install = true;
    apply.set = set;
    apply.tag = new_tag;
    apply.primary_index = pf.response.mshr_id;
    schedule_apply(apply, line_port_beats_per_op_);
    // The fill FSM holds the line until its install completes, so the next
    // response is not consumed before then.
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
    // Step 1: retire at most one write completion per cycle, UNCONDITIONALLY —
    // ahead of the deferred-fill early return below, so the completion channel
    // can never sit behind a fill. A retirement carries no cache-side
    // accounting: a queued write-through pins nothing, and the written line is
    // usually not resident at all (§5.3 *Write miss*). What it does is retire
    // the write from the backend's outstanding set, which is what kernel
    // completion waits on (§5.6.1) — so an undrained channel would both grow
    // without bound and hold the machine permanently non-idle.
    if (mem_if_.current_has_write_ack()) {
        mem_if_.stage_write_ack_pop();
    }

    // pending_fill_ is REGISTERED: read from current_, write next_. The
    // top-of-evaluate seed carries an in-flight fill forward. The fill FSM
    // holds one line from the cycle it takes the response through the cycle
    // its install completes, so responses are consumed — and lines installed —
    // in arrival order.
    if (pending_fill_.current().valid) return;

    // Read fills only — write completions arrive on the separate channel
    // drained above, never on responses_.
    //
    // At most one response is consumed per cycle. The peek reads the
    // cross-stage RegFifo's current_front — last cycle's committed completion;
    // the stage_pop applies at the cross-stage commit pass, atomic with
    // mem_if's same-cycle stage_push.
    if (!mem_if_.current_has_response()) return;
    auto resp = mem_if_.current_response_front();
    // Shared response FIFO, disjoint head ownership by id range (spec
    // §5.3.4). Ids in [num_mshrs, num_mshrs + copy_engine_max_inflight)
    // belong to the copy engine's line buffers, not to this MSHR file:
    // leave the head UN-POPPED and consume nothing this cycle. The
    // engine, evaluating later in the same sweep, pops it. The two pops
    // are mutually exclusive by the range check, and this skip adds no
    // early return ahead of the unconditional write-ack drain above, so
    // the §5.3.3 deadlock invariant is untouched. Never true with an
    // idle engine: no instruction can produce a copy-range id.
    if (resp.mshr_id >= mshrs_.num_entries()) return;
    mem_if_.stage_response_pop();

    auto& pf = pending_fill_.next_mut();
    pf.valid = true;
    pf.granted = false;
    pf.response = resp;
    fill_taken_.drive(true);
    // The fill FSM reads the MSHR descriptor now, has the line address one
    // cycle later, presents the pin-defer query at +2, resolves it on the tag
    // array's own schedule at +4, and the array command rank puts the install
    // on the network's pins at +5.
    pf.delay = L1_FILL_ARBITRATION_CYCLES + L1_RANK_LATENCY_CYCLES;
}

void L1Cache::drain_chain_head() {
    // Find the first valid MSHR that is the chain head for its line (i.e., no
    // other valid same-line MSHR points to it via `next_in_chain`) and whose
    // line is resident and pinned. A primary is the first member of its own
    // chain and replays through this same path once its install completes.
    const uint32_t n = mshrs_.num_entries();
    for (uint32_t i = 0; i < n; ++i) {
        const auto& cand = mshrs_.current_at(i);
        if (!cand.valid) continue;
        // The file keeps offering an entry until its release is visible; the
        // draining bit is what stops the same entry draining twice inside
        // that window.
        if (cand.draining) continue;
        // A primary replays out of its own installed row, so it is eligible
        // only from the cycle after its install completes.
        if (!cand.is_secondary && !cand.fill_installed) continue;

        uint32_t line_addr = cand.cache_line_addr;
        uint32_t addr = line_addr * line_size_;
        uint32_t set = get_set(addr);
        uint32_t tag = get_tag(addr);
        // Registered tag array: read tags_.current(), like every other tag
        // reader. The pin-clear is the write side and rides the release.
        const auto& tags = tags_.current();
        if (!tags[set].valid || tags[set].tag != tag || !tags[set].pinned) {
            continue;
        }

        // Confirm this entry is the chain head: no other valid same-line
        // MSHR references `i` in `next_in_chain`. A predecessor whose release
        // has not yet committed still points here, which is exactly what
        // paces a chain at one member per lane<->line port period.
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
                // Normal write-buffer backpressure; leave pinned, retry next
                // cycle. No stall-counter bump.
                return;
            }
            // The store data crosses the shared lane<->line network to
            // compose the line, so this drain needs the network free. Each
            // chain entry pays its own grant.
            if (!line_port_free()) {
                stats_.line_port_wait_drain_cycles++;
                return;
            }
            apply.direction = LinePortDirection::SCATTER;
            apply.push_write_through = true;
            apply.line_addr = line_addr;
        } else {
            // Load drain: replays the recorded lanes out of the resident row
            // through the ordinary GATHER path. It is a reader, so it also
            // waits out any writer still composing into the same row.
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
            // Drains are tagged as FILL-source so a HIT-vs-drain collision
            // counts as a HIT loss in stats (HIT loses to FILL and drain).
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
        // The entry is released at its drain's GRANT — presented one cycle
        // later, and free from the cycle after that. The chain pin, cleared by
        // the chain's last member, rides the same release.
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
    // Drain one entry per cycle if external memory can accept. Backends with
    // a bounded request FIFO (DRAMSim3) raise next_request_stall() when the
    // write region is full; the entry stays in write_buffer_ and is retried
    // next cycle. The timing model tracks tags only — functional data is
    // unaffected — but skipping the stall check would lose the write,
    // mis-count external_memory_writes, and leave the line never observed by
    // the memory model. write_buffer_ is a registered FIFO: the pop is staged
    // here and applied by commit(), so the entry submitted this cycle is not
    // removed from write_buffer_ until the cycle boundary.
    if (write_buffer_.current_empty()) return;
    // Wrapper-face arbitration: reads strictly over writes, qualified by the
    // read-ordering screen (§5.6). A write starts only when there is no read
    // head at all, or the head present carries a valid verdict that says
    // MATCH. Letting a write in during a head's warm-up would grant the
    // channel on the strength of a verdict that has not been computed.
    if (read_holds_port_.value()) return;
    if (mem_if_.next_write_request_stall(write_buffer_.current_front())) {
        // The boundary capture records the stall where it bites -- a pending
        // drain held by the backward wire -- not merely where it is asserted.
        mem_if_.trace_request_stall();
        return;
    }
    mem_if_.set_next_write_request(write_buffer_.current_front());
    write_buffer_.stage_pop();
}

void L1Cache::evaluate() {
    // seed_next: scratch fields (stall flags, trace events) clear to false
    // so an unwritten cycle commits a quiescent observable state. The
    // pending_fill_ slot is a multi-cycle carrier — it holds one line from
    // the cycle the response is taken through the cycle its install completes
    // — so it copies forward; the install's apply clears it.
    //
    // In-place seeding is used here rather than seed_all() because the
    // trace-event Regs need both a seed AND an immediate clear of .valid
    // (an un-driven cycle commits valid=false) — a behavior the generic
    // seed_all() cannot express in one call. load_cmd_ / store_cmd_ are
    // PulseReg<T>, which is self-clearing at commit, so they need no entry
    // below.
    //
    // stalled_ / stall_reason_ / fill_installed_set_ are Wire<T>; reset() at
    // the top of evaluate de-asserts them.
    stalled_.reset();
    stall_reason_.reset();
    fill_installed_set_.reset();
    staged_write_line_.reset();
    pin_cleared_line_.reset();
    read_holds_port_.reset();
    fill_taken_.reset();
    // Trace events: only the .valid flag matters when un-asserted. Seed the
    // whole struct from current (faithful to a Reg<T>'s auto-seed semantics)
    // then clear .valid. Faithful to pre-migration: only .valid was assigned;
    // the other fields are observationally dead when valid is false.
    // seed() IS `next_ = current_`, and it is dirty-aware: an untouched
    // register skips the copy entirely (reg.h). Spelling it as an explicit
    // set_next(current()) instead would mark the register dirty every cycle
    // and defeat that -- for tags_ that self-seed alone was 15 GB of pointless
    // copying on one GPT-2 block.
    //
    // Each clear is guarded on the flag already being set. next_mut() marks
    // the register dirty whether or not the assignment changes anything, so
    // an unguarded `.valid = false` on an already-invalid event would copy
    // the whole struct every cycle for nothing (these four fire on well under
    // 1% of cycles). Guarding is exact rather than approximate here: when the
    // flag is already clear the staged and committed structs are identical
    // byte-for-byte, so the skipped commit latches the same value the copy
    // would have.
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
    // REGISTERED tag array: seed next from current so an un-touched set
    // carries forward; grant_fill_install / apply_line_port_results /
    // retire_pending_release write tags_.next_mut(), commit() flips into
    // tags_.current().
    tags_.seed();
    // REGISTERED MSHR file: seed its next-state from committed state.
    mshrs_.seed_next();
    // REGISTERED lane<->line network occupancy, its deferred-effect queue and
    // the row-turnaround window: seed next from current so a multi-beat
    // operation and its trailing pipeline carry across cycles.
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

    // Serve this cycle's beat of any operation the network is already
    // carrying and age the writer's row-turnaround window. This runs ahead of
    // every grant site because a busy network refuses all of them.
    advance_line_port();

    // Land the effects whose array pipeline has run out. This precedes this
    // cycle's command processing so a command racing an install's tag write
    // sees it and bounces.
    apply_line_port_results();

    // Present the release a drain staged one cycle ago.
    retire_pending_release();

    // FILL > secondary drain > HIT priority, applied at the array command
    // rank's load and never re-decided: an operation that has won the rank is
    // committed, so a fill that becomes ready behind a waiting hit takes the
    // network after it rather than displacing it.
    handle_responses();
    grant_fill_install();
    drain_chain_head();
    grant_client_act();
    // The miss disposition acts on the same rank the client act rides, and it
    // never contends for the network — a miss is not an array operation.
    commit_miss_alloc();

    // Process the cmd staged by coalescing at the previous cycle. Cache is
    // memoryless — the slot is unconditionally cleared after the attempt.
    // Whether the attempt succeeded is exposed to coalescing combinationally
    // via next_cmd_ready_ (which coalescing reads later in the same tick to
    // decide advance vs re-stage). On failure, the cmd is dropped; the
    // senior CoalSlot named by coalescing's slots_/senior_sel_ holds the
    // source data and re-stages next cycle.
    next_cmd_ready_.reset();
    int processed_count = 0;
    if (load_cmd_.current().valid) {
        const auto& lc = load_cmd_.current();
        bool ok = process_load(lc.addr, lc.warp_id, lc.lane_mask, lc.results,
                               lc.issue_cycle, lc.pc, lc.raw_instruction,
                               lc.port_beat_cost, lc.gather_entry);
        // No mid-cycle Q write — the PulseReg<LoadCommand> slot's seed-to-T{}
        // at the top of the next tick defaults the slot to invalid, so
        // coalescing must explicitly re-stage to keep the slot live.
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
    // Throughput invariant: at most one cmd per cycle (coalescing only
    // stages one type at a time). When ready is asserted, exactly one cmd
    // was processed.
    assert(processed_count <= 1 &&
           "valid/ready handshake: cache processed >1 cmd in a single cycle");

    // The transport's read-ordering screen runs last, so its any-match verdict
    // covers the write-through record this cycle staged.
    step_external_reads();
}

void L1Cache::set_next_load_cmd(uint32_t addr, uint32_t warp_id, uint32_t lane_mask,
                                const std::array<uint32_t, WARP_SIZE>& results,
                                uint64_t issue_cycle, uint32_t pc,
                                uint32_t raw_instruction, uint8_t port_beat_cost,
                                uint32_t gather_entry) {
    // The slot is memoryless — cleared every evaluate. Coalescing may stage
    // every cycle (re-stage on hold) and overwriting an empty slot is
    // harmless. Asserting that the prior value was empty is unnecessary now.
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
    // Chain pin over all sets — used by next_cmd_stall_reason() for
    // LINE_PINNED trace classification.
    for (const auto& t : tags_.current()) {
        if (t.pinned) return true;
    }
    return false;
}

CacheStallReason L1Cache::next_cmd_stall_reason() const {
    // Trace classification: pure cache-state resource-exhaustion accessor.
    // Independent of any in-flight cmd. Order: MSHR_FULL > WB_FULL >
    // LINE_PINNED > PORT_BUSY — the deepest resource first, with the
    // transient lane<->line occupancy reported only when nothing else holds
    // the head warp back (see the CacheStallReason ordering rule in cache.h).
    if (!mshrs_.has_free()) return CacheStallReason::MSHR_FULL;
    if (write_buffer_.current_size() >= write_buffer_depth_) return CacheStallReason::WRITE_BUFFER_FULL;
    if (any_pinned_tag()) return CacheStallReason::LINE_PINNED;
    // PORT_BUSY covers both halves of the one-command-in-flight rule: the
    // network itself carrying an operation, and the client face held for the
    // length of the previous command's attempt.
    if (line_port_beats_left_.current() > 0 || client_face_busy()) {
        return CacheStallReason::PORT_BUSY;
    }
    return CacheStallReason::NONE;
}

void L1Cache::commit() {
    // Flip the REGISTERED observable state. stalled_ / stall_reason_ /
    // next_cmd_ready_ / fill_installed_set_ are Wire<T> — all COMBINATIONAL
    // same-tick (no current/next pair, no commit() flip; reset at top of
    // evaluate(), observed mid-tick). The tag array, the MSHR file, and the
    // write-buffer FIFO are all REGISTERED — see
    // resources/timing_discipline.md row 10. The gather-extract port-claim
    // flag is owned by LoadGatherBufferFile (Wire<bool>).
    //
    // commit_all() drives every enrolled Reg (tags_, pending_fill_, the four
    // last_*_event_, load_cmd_, store_cmd_) and the write_buffer_ RegFifo
    // (pop-then-push applied, staging slots and port-claim flag cleared) in
    // one sweep. The MSHR file is committed separately.
    commit_all();
    mshrs_.commit();
    // fill_installed_set_ is COMBINATIONAL same-tick scratch (Wire<int32_t>,
    // default -1) — reset it at the tick boundary so it cannot leak into the
    // next tick. evaluate() also resets it at the top of the tick (the
    // production path); the dual reset is preserved exactly.
    fill_installed_set_.reset();
}

bool L1Cache::is_idle() const {
    // Idle reflects committed observable state. pending_fill_.current() is
    // set when a deferred fill is carrying across cycles. Current/next cmd
    // slots also count — an in-flight cmd is not idle. A write that left
    // write_buffer_ is the backend's to account for: it stays in the backend's
    // outstanding set until its completion returns, so mem_if.is_idle() (not
    // this predicate) is what holds kernel completion open across the
    // durability window (§5.6.1).
    //
    // load_cmd_.next() / store_cmd_.next() are intra-class staged reads of
    // the same Reg; they observe a cmd that has been set_next'd by
    // coalescing this cycle but not yet committed.
    // An operation still owing beats on the lane<->line network, an effect
    // still inside the array's pipeline, an act still bidding for the network,
    // a release still to be presented, or a read still waiting on the screen
    // is all live work whose architectural effect has not landed yet, so each
    // keeps the cache non-idle.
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
    // reset_all() clears every enrolled Reg's current_ AND next_ to T{} and
    // clears the RegFifo's deque + staging. Then re-size the tag vector back to
    // num_sets_ (Reg::reset() value-initializes the inner vector to empty), and
    // clear the combinational scratch + the MSHR file by hand.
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
