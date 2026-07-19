#include "gpu_sim/timing/coalescing_unit.h"

namespace gpu_sim {

CoalescingUnit::CoalescingUnit(LdStUnit& ldst, L1Cache& cache,
                               LoadGatherBufferFile& gather_file,
                               uint32_t line_size, Stats& stats)
    : ldst_(ldst), cache_(cache), gather_file_(gather_file),
      line_size_(line_size), stats_(stats) {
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

        if (entry.is_load) {
            cache_.set_next_load_cmd(
                leader_addr, entry.warp_id, match,
                entry.trace.results, entry.issue_cycle,
                entry.trace.pc, entry.trace.decoded.raw);
        } else {
            uint32_t line_addr = leader_addr / line_size_;
            cache_.set_next_store_cmd(line_addr, entry.warp_id,
                                      entry.issue_cycle,
                                      entry.trace.pc,
                                      entry.trace.decoded.raw);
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
