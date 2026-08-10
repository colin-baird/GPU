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
      l1_bank_packing_(l1_bank_packing) {
    register_state(&processing_, &current_entry_, &residual_mask_,
                   &cmd_in_flight_);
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

void CoalescingUnit::evaluate() {
    // Valid/ready handshake:
    //
    //   producer (this)        consumer (cache)
    //   ─────────────          ────────────────
    //   stage cmd N → next_*_cmd_ (commit buffer)
    //                          cache.commit flips next → current
    //                          cache.evaluate processes current_*_cmd_
    //                          and asserts next_cmd_ready iff accepted
    //   read next_cmd_ready ← (this cycle's cache.evaluate, run earlier
    //                          in tick order)
    //   advance | re-stage
    //
    // Cache is memoryless: it clears current_*_cmd_ every evaluate
    // regardless of success. Producer-side retry lives entirely in
    // (current_entry_, residual_mask_, processing_) — on !ready we leave
    // those untouched and re-stage the same cmd at the bottom.

    // Step 1: read this cycle's ack from cache. Only meaningful if we
    // staged a cmd last cycle (cmd_in_flight_); otherwise the ready signal
    // reflects an unrelated or stale cycle and must not advance us. All
    // reads .next() (the seeded staged value, equal to current_ at the top
    // of the tick); mutations via set_next / next_mut. On accept we clear
    // the leader's matched lanes from the residual mask; an empty residual
    // means the warp is fully serviced.
    if (cmd_in_flight_.next()) {
        if (cache_.next_cmd_ready()) {
            uint32_t leader;
            uint32_t match = leader_match_mask(
                current_entry_.next().trace.mem_addresses,
                residual_mask_.next(), line_size_, leader);
            // Banked lane<->line would-cost, recorded exactly once per
            // ACCEPTED line request (a held cmd re-stages without reaching
            // this point) and unconditionally under BOTH mappings: the
            // classifier is pure, so a run charging the unconditional beat
            // model still reports what the banked datapath would cost.
            // SimConfig::l1_banked_line_port changes only the charge (the
            // cost staged with the cmd in Step 3), never these counters.
            // A primary load miss's extraction actually rides its fixed
            // 4-beat fill, so for primaries these record the datapath's
            // would-cost of the lane group, not a charge levied at fill
            // time.
            const auto& addrs = current_entry_.next().trace.mem_addresses;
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
            // Fixed-phase packing, same unconditional both-mappings
            // recording: histogram index is beats - 4 (the fixed walk's
            // floor), so index 0 counts requests the simple
            // first-8-lanes-first order serves with no repacking.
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
            residual_mask_.next_mut() &= ~match;
            if (residual_mask_.next() == 0) {
                processing_.set_next(false);
            }
        }
        cmd_in_flight_.set_next(false);
    }

    // Step 2: pop a new entry from the LDST FIFO if we're idle.
    if (!processing_.next()) {
        if (ldst_.current_fifo_empty()) return;
        const auto& fifo_front = ldst_.current_fifo_front();

        // For loads, the target warp's gather buffer must be free. If busy,
        // stall without popping — another load for this warp is outstanding.
        if (fifo_front.is_load && gather_file_.current_busy(fifo_front.warp_id)) {
            stats_.gather_buffer_stall_cycles++;
            return;
        }

        current_entry_.set_next(fifo_front);
        // Stage the pop directly on the cross-stage addr-gen FIFO. The pop
        // applies at TimingModel's dedicated ungated cross-stage commit pass
        // (NOT at CoalescingUnit's own commit), so it drains even on a
        // writeback-stall cycle when LdStUnit's commit is gated and the
        // producer holds its push.
        if (addr_gen_fifo_ != nullptr) {
            addr_gen_fifo_->stage_pop();
        }
        processing_.set_next(true);

        // Leader-election coalescing: initialize the residual lane mask to
        // the warp's active mask (§2.6) -- an inactive lane carries a stale
        // address from a divergent instruction and must generate no line
        // request or MSHR allocation. The per-cycle drain (Steps 1 and 3)
        // issues one line request per unique line, clearing matched lanes on
        // cache accept.
        const auto& entry = current_entry_.next();
        residual_mask_.set_next(entry.trace.active_mask);

        // Record the unique-lines-per-access histogram. The number of unique
        // 128-byte lines determines how many cycles this warp will occupy the
        // coalescer (1 fully coalesced .. popcount(active_mask) fully
        // scattered). Seeded from the same active mask as residual_mask_
        // above so the histogram/stat and the actual drain cannot drift.
        uint32_t unique_lines = unique_line_count(entry.trace.mem_addresses, line_size_,
                                                  entry.trace.active_mask);
        stats_.unique_lines_histogram[unique_lines - 1]++;
        stats_.total_line_requests += unique_lines;

        if (entry.is_load) {
            gather_file_.claim(entry.warp_id, entry.dest_reg,
                               entry.trace.pc, entry.issue_cycle,
                               entry.trace.decoded.raw, entry.trace.active_mask);
        }
    }

    // Step 3: stage the current lane's cmd into the commit buffer. We
    // stage every cycle we have work — on a hold (!ready last cycle), the
    // re-stage repeats the same cmd so cache attempts it again next cycle.
    // The slot's overwrite is harmless because cache cleared it at evaluate
    // and our prior commit, if any, has already been consumed.
    if (processing_.next()) {
        const auto& entry = current_entry_.next();
        // Leader-election: the leader is the lowest residual lane; the match
        // mask is every residual lane aliasing the leader's line. Issue one
        // line request for that line. residual_mask_ advances only when the
        // cache asserted ready (Step 1), so a held cmd re-stages identically.
        uint32_t leader;
        uint32_t match = leader_match_mask(entry.trace.mem_addresses,
                                           residual_mask_.next(),
                                           line_size_, leader);
        uint32_t leader_addr = entry.trace.mem_addresses[leader];

        // Banked lane<->line packing (SimConfig::l1_banked_line_port),
        // computed here because the per-lane addresses live only in this
        // stage. 0 means "unbanked"; the cache charges
        // max(WARP_SIZE / line_port_beat_lanes, cost) either way -- the
        // unconditional crossing is the floor, so banking only ever adds
        // beats. A held cmd re-stages an identical cost: it is a pure
        // function of (addresses, match) and residual_mask_ advances only
        // on accept.
        uint8_t port_beat_cost = 0;
        if (l1_banked_line_port_) {
            port_beat_cost = static_cast<uint8_t>(
                l1_bank_packing_ == L1BankPacking::PHASED
                    ? l1_fixed_phase_beat_count(entry.trace.mem_addresses, match,
                                                l1_bank_map_)
                    : l1_bank_group_beat_count(entry.trace.mem_addresses, match,
                                               l1_bank_map_));
        }

        if (entry.is_load) {
            cache_.set_next_load_cmd(
                leader_addr, entry.warp_id, match,
                entry.trace.results, entry.issue_cycle,
                entry.trace.pc, entry.trace.decoded.raw, port_beat_cost);
        } else {
            uint32_t line_addr = leader_addr / line_size_;
            cache_.set_next_store_cmd(line_addr, entry.warp_id,
                                      entry.issue_cycle,
                                      entry.trace.pc,
                                      entry.trace.decoded.raw, port_beat_cost);
        }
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
