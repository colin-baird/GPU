#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/copy_engine.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/warp_scheduler.h"

#include <cassert>

namespace gpu_sim {

uint32_t bank_conflict_degree(const std::array<uint32_t, WARP_SIZE>& addresses,
                              uint32_t num_banks, uint32_t active_mask) {
    // Each iteration serves one distinct word per bank, so the iteration
    // count is the worst bank's distinct-word count.
    assert(num_banks > 0 && "bank_conflict_degree: num_banks must be > 0");
    assert((num_banks & (num_banks - 1)) == 0 &&
           "bank_conflict_degree: num_banks must be a power of two");
    // A zero mask would never terminate the loop below.
    assert(active_mask != 0 &&
           "bank_conflict_degree: active_mask must be non-zero");
    const uint32_t bank_mask = num_banks - 1;
    uint32_t remaining = active_mask;
    uint32_t cycles = 0;
    while (remaining != 0) {
        std::array<bool, WARP_SIZE> bank_served{};
        std::array<uint32_t, WARP_SIZE> bank_word{};
        uint32_t serviced = 0;

        // First pass: pick a leader per bank.
        for (uint32_t i = 0; i < WARP_SIZE; ++i) {
            if (!(remaining & (1u << i))) continue;
            const uint32_t word = addresses[i] >> 2;
            const uint32_t bank = word & bank_mask;
            if (!bank_served[bank]) {
                bank_served[bank] = true;
                bank_word[bank] = word;
                serviced |= (1u << i);
            }
        }
        // Second pass: broadcast merge (§5.7). The bank is a field of the
        // word, so a lane compares only against its own bank's leader.
        for (uint32_t i = 0; i < WARP_SIZE; ++i) {
            if (!(remaining & (1u << i))) continue;
            if (serviced & (1u << i)) continue;
            const uint32_t word = addresses[i] >> 2;
            const uint32_t bank = word & bank_mask;
            if (bank_served[bank] && bank_word[bank] == word) {
                serviced |= (1u << i);
            }
        }
        remaining &= ~serviced;
        ++cycles;
    }
    return cycles;
}

Stats::SmemAccessPattern smem_access_pattern(
    const std::array<uint32_t, WARP_SIZE>& addresses, uint32_t num_banks,
    uint32_t active_mask) {
    using P = Stats::SmemAccessPattern;
    assert(num_banks > 0 && (num_banks & (num_banks - 1)) == 0 &&
           "smem_access_pattern: num_banks must be a nonzero power of two");
    assert(active_mask != 0 &&
           "smem_access_pattern: active_mask must be non-zero");
    const uint32_t bank_mask = num_banks - 1;
    const uint32_t row_shift = static_cast<uint32_t>(__builtin_ctz(num_banks));
    // Every clause is per lane phase: lanes [p*banks, (p+1)*banks) are served
    // on cycle p (§5.7), so only an intra-phase collision costs cycles.
    // bank_word is indexed phase * banks + bank, within WARP_SIZE.
    std::array<uint32_t, WARP_SIZE> bank_word{};
    std::array<bool, WARP_SIZE> bank_claimed{};
    // Per-phase row fold for the MULTI_ROW / SEG_BROADCAST split below.
    std::array<uint32_t, WARP_SIZE> phase_row{};
    std::array<bool, WARP_SIZE> phase_seen{};
    bool intra_phase_conflict = false;
    bool phase_row_uniform = true;
    bool duplicate_words = false;
    bool first = true;
    uint32_t first_word = 0, first_key = 0;
    bool single_word = true, single_key = true;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        if (!(active_mask & (1u << i))) continue;
        const uint32_t word = addresses[i] >> 2;
        const uint32_t bank = word & bank_mask;
        const uint32_t row = word >> row_shift;
        const uint32_t phase = i >> row_shift;
        const uint32_t key = bank ^ (i & bank_mask);
        const uint32_t slot = phase * num_banks + bank;
        if (bank_claimed[slot]) {
            if (bank_word[slot] != word) intra_phase_conflict = true;
            duplicate_words |= (bank_word[slot] == word);
        } else {
            bank_claimed[slot] = true;
            bank_word[slot] = word;
        }
        if (phase_seen[phase]) {
            phase_row_uniform &= (row == phase_row[phase]);
        } else {
            phase_seen[phase] = true;
            phase_row[phase] = row;
        }
        if (first) {
            first = false;
            first_word = word;
            first_key = key;
        } else {
            single_word &= (word == first_word);
            single_key &= (key == first_key);
        }
    }
    if (intra_phase_conflict) return P::CONFLICTED;
    if (single_word) return P::BROADCAST;
    if (!phase_row_uniform) return P::MULTI_ROW;
    if (duplicate_words) return P::SEG_BROADCAST;
    if (single_key) return first_key == 0 ? P::IDENTITY : P::XOR_PERM;
    return P::ROW_PERM;
}

bool smem_fixed_mapping_fast_path(
    const std::array<uint32_t, WARP_SIZE>& addresses, uint32_t num_banks,
    uint32_t active_mask, bool is_load) {
    assert(num_banks > 0 && (num_banks & (num_banks - 1)) == 0 &&
           "smem_fixed_mapping_fast_path: num_banks must be a nonzero power of two");
    assert(active_mask != 0 &&
           "smem_fixed_mapping_fast_path: active_mask must be non-zero");
    const uint32_t bank_mask = num_banks - 1;
    const uint32_t row_shift = static_cast<uint32_t>(__builtin_ctz(num_banks));

    // Disagreement masks against the first active lane, over every lane: the
    // controls are shared across phases (§5.7). Routable iff no bit disagrees
    // in both.
    bool first = true;
    uint32_t first_t = 0, first_bank = 0;
    uint32_t t_disagree = 0, bank_disagree = 0;
    // Row uniformity is per phase: one shared row address per service cycle.
    std::array<uint32_t, WARP_SIZE> phase_row{};
    std::array<bool, WARP_SIZE> phase_seen{};
    bool phase_row_uniform = true;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        if (!(active_mask & (1u << i))) continue;
        const uint32_t word = addresses[i] >> 2;
        const uint32_t bank = word & bank_mask;
        const uint32_t row = word >> row_shift;
        const uint32_t phase = i >> row_shift;
        const uint32_t t = bank ^ (i & bank_mask);
        if (first) {
            first = false;
            first_t = t;
            first_bank = bank;
        } else {
            t_disagree |= (t ^ first_t);
            bank_disagree |= (bank ^ first_bank);
        }
        if (phase_seen[phase]) {
            phase_row_uniform &= (row == phase_row[phase]);
        } else {
            phase_seen[phase] = true;
            phase_row[phase] = row;
        }
    }
    const bool routable = ((t_disagree & bank_disagree) & bank_mask) == 0;
    if (!routable) return false;
    // An all-XOR mapping is a bijection within each phase, and the write
    // network carries a row per lane, so a store needs no row uniformity.
    if (is_load) return phase_row_uniform;
    return ((t_disagree & bank_mask) == 0) || phase_row_uniform;
}

uint32_t smem_distinct_word_count(
    const std::array<uint32_t, WARP_SIZE>& addresses, uint32_t num_banks,
    uint32_t active_mask) {
    assert(num_banks > 0 && (num_banks & (num_banks - 1)) == 0 &&
           "smem_distinct_word_count: num_banks must be a nonzero power of two");
    assert(active_mask != 0 &&
           "smem_distinct_word_count: active_mask must be non-zero");
    // A lane counts iff no lower active lane reads the same word.
    uint32_t distinct = 0;
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        if (!(active_mask & (1u << i))) continue;
        const uint32_t word = addresses[i] >> 2;
        bool is_first_holder = true;
        for (uint32_t j = 0; j < i; ++j) {
            if (!(active_mask & (1u << j))) continue;
            if ((addresses[j] >> 2) == word) {
                is_first_holder = false;
                break;
            }
        }
        if (is_first_holder) ++distinct;
    }
    return distinct;
}

SharedMemoryUnit::SharedMemoryUnit(uint32_t num_banks,
                                   uint32_t bram_latency_cycles,
                                   Stats& stats, bool dual_port,
                                   bool fixed_mapping)
    : num_banks_(num_banks),
      bram_latency_cycles_(bram_latency_cycles),
      dual_port_(dual_port),
      fixed_mapping_(fixed_mapping),
      stats_(stats) {
    register_state(&busy_, &cycles_remaining_, &pending_entry_,
                   &result_buffer_, &completions_total_, &head_armed_,
                   &store_landing_);
}

bool SharedMemoryUnit::fifo_committed_empty() const {
    return ldst_ != nullptr
               ? ldst_->current_shared_fifo_empty()
               : (shared_mem_fifo_ == nullptr || shared_mem_fifo_->current_empty());
}

void SharedMemoryUnit::evaluate() {
    // consume_result() ran earlier this tick inside the arbiter's evaluate();
    // its release applies at commit(). A busy unit counts down; an idle one
    // may pop.

    // A presented store record reaches the bank write ports two cycles later
    // (§5.7), one past the occupancy that presented it.
    if (store_landing_.next() > 0) {
        store_landing_.next_mut()--;
    }

    // FIFO admission (§5.7): the head is armed next cycle iff it survives this
    // one un-popped; a pop below overrides this.
    const bool fifo_empty = fifo_committed_empty();
    head_armed_.set_next(!fifo_empty);

    if (busy_.next()) {
        if (cycles_remaining_.next() > 0) {
            cycles_remaining_.next_mut()--;
        }
        // Completion, once; a held result is already valid and just holds.
        if (cycles_remaining_.next() == 0 && !result_buffer_.next().valid) {
            const auto& entry = pending_entry_.next();
            if (entry.trace.is_shared_load) {
                // An x0 SHLD is dropped without presenting a writeback.
                if (entry.dest_reg != 0) {
                    WritebackEntry& wb = result_buffer_.next_mut();
                    wb.valid = true;
                    wb.warp_id = entry.warp_id;
                    wb.dest_reg = entry.dest_reg;
                    wb.values = entry.trace.results;
                    wb.source_unit = ExecUnit::LDST;
                    wb.pc = entry.trace.pc;
                    wb.raw_instruction = entry.trace.decoded.raw;
                    wb.issue_cycle = entry.issue_cycle;
                    // For the arbiter's smem_writeback_preempt_cycles.
                    wb.from_scratchpad = true;
                    // Reserved-SHLD instrumentation (§4.3): the result
                    // presents at the scheduler's committed logical cycle + 2.
                    // Early means a freeze elapsed while this exempt unit kept
                    // draining (§5.7); late means the reservation was missed.
                    if (entry.smem_wb_deadline != 0 && scheduler_ != nullptr) {
                        const uint64_t present =
                            scheduler_->current_logical_cycle() + 2;
                        if (present == entry.smem_wb_deadline) {
                            stats_.smem_wb_reserved_hits++;
                        } else if (present > entry.smem_wb_deadline) {
                            stats_.smem_wb_reserved_late++;
                        } else {
                            stats_.smem_wb_reserved_early++;
                        }
                    }
                } else {
                    // Counted here exactly once: commit() is never gated, so
                    // busy_ = false latches this cycle.
                    stats_.loads_dropped_x0++;
                    completions_total_.next_mut()++;
                    busy_.set_next(false);
                    pending_entry_.next_mut().valid = false;
                }
            } else {
                // SHST: its last record lands one cycle after busy_ clears.
                completions_total_.next_mut()++;
                busy_.set_next(false);
                pending_entry_.next_mut().valid = false;
                store_landing_.set_next(1);
            }
        }
        return;
    }

    // Tensor-streamer read-port gate (§5.7): the committed grant ORed with the
    // same-cycle acquire wire, so a tie goes to the streamer. Under dual-port
    // banks only a SHLD head waits (holding back stores queued behind it);
    // under single-port banks the whole pop waits.
    const bool streamer_holds_read_ports =
        tensor_unit_ != nullptr && (tensor_unit_->current_smem_owned() ||
                                    tensor_unit_->next_smem_acquire());
    if (streamer_holds_read_ports && !dual_port_) {
        return;
    }

    // Copy-engine write-port gate (§5.7), the mirror image: a SHST head waits,
    // and under single-port banks so does a SHLD.
    const bool engine_holds_write_ports =
        copy_engine_ != nullptr &&
        (copy_engine_->current_smem_write_owned() ||
         copy_engine_->next_smem_write_acquire());

    if (fifo_empty) {
        return;
    }
    // A head visible only since this cycle waits one more (§5.7).
    if (!head_armed_.current()) {
        return;
    }
    const auto& front =
        ldst_ != nullptr
            ? ldst_->current_shared_fifo_front()
            : shared_mem_fifo_->current_front();
    if (streamer_holds_read_ports && front.trace.is_shared_load) {
        return;
    }
    // The counter watches the SHST starvation residual the short ownership
    // windows bound (§5.7, spec Appendix B.3).
    if (engine_holds_write_ports &&
        (!dual_port_ || !front.trace.is_shared_load)) {
        if (!front.trace.is_shared_load) {
            stats_.copy_write_port_blocked_shst_cycles++;
        }
        return;
    }
    if (shared_mem_fifo_ != nullptr) {
        shared_mem_fifo_->stage_pop();
    }
    // The successor head stands a cycle of its own before it may pop.
    head_armed_.set_next(false);

    pending_entry_.set_next(front);
    busy_.set_next(true);
    const uint32_t degree =
        bank_conflict_degree(front.trace.mem_addresses, num_banks_, front.trace.active_mask);
    // §5.7's four service counts: PHASES or 2W + 2, plus the read network's
    // cut for a load. Both predicates run on every pop, so the counters below
    // report the split under either charge.
    const uint32_t service_phases = WARP_SIZE / num_banks_;
    const bool fixed_fast = smem_fixed_mapping_fast_path(
        front.trace.mem_addresses, num_banks_, front.trace.active_mask,
        front.trace.is_shared_load);
    const uint32_t fixed_slow_words =
        fixed_fast ? 0
                   : smem_distinct_word_count(front.trace.mem_addresses,
                                              num_banks_,
                                              front.trace.active_mask);
    const uint32_t read_cut = front.trace.is_shared_load ? 1 : 0;
    const uint32_t fixed_service =
        (fixed_fast ? service_phases : (2 * fixed_slow_words + 2)) + read_cut;
    const uint32_t occupancy = fixed_mapping_ ? fixed_service : degree;
    cycles_remaining_.set_next(bram_latency_cycles_ + occupancy);

    // Per-op stats, once at pop. The histogram index is degree - 1.
    if (front.trace.is_shared_load) {
        stats_.shared_mem_loads++;
    } else {
        stats_.shared_mem_stores++;
        // Only a store pops while the streamer holds the read ports.
        if (streamer_holds_read_ports) {
            stats_.shared_mem_stores_during_stream++;
        }
    }
    const uint32_t active_lanes =
        static_cast<uint32_t>(__builtin_popcount(front.trace.active_mask));
    assert(degree >= 1 && degree <= active_lanes &&
           "bank_conflict_degree must be in [1, popcount(active_mask)]");
    stats_.shared_mem_bank_conflicts += (degree - 1);
    stats_.shared_mem_conflict_histogram[degree - 1]++;
    const Stats::SmemAccessPattern pattern = smem_access_pattern(
        front.trace.mem_addresses, num_banks_, front.trace.active_mask);
    auto& pattern_hist = front.trace.is_shared_load
                             ? stats_.shared_mem_pattern_loads
                             : stats_.shared_mem_pattern_stores;
    pattern_hist[static_cast<size_t>(pattern)]++;
    // Recorded whichever charge is in force.
    if (fixed_fast) {
        stats_.shared_mem_fixed_fast_accesses++;
    } else {
        stats_.shared_mem_fixed_slow_accesses++;
        stats_.shared_mem_fixed_slow_cycles += fixed_slow_words;
    }
}

void SharedMemoryUnit::commit() {
    // No freeze gate (§5.7). An arbiter that picks the gather buffer never
    // calls consume_result(), so the held result re-presents next cycle.
    if (next_release_.value()) {
        result_buffer_.set_next(WritebackEntry{});
        busy_.set_next(false);
        pending_entry_.next_mut().valid = false;
        completions_total_.next_mut()++;
    }
    next_release_.reset();

    commit_all();
}

void SharedMemoryUnit::reset() {
    reset_all();
    next_release_.reset();
}

bool SharedMemoryUnit::current_has_result() const {
    return result_buffer_.current().valid;
}

bool SharedMemoryUnit::current_store_path_quiescent() const {
    // Any queued entry counts: a load head can hide a store behind it.
    const bool store_in_service =
        busy_.current() && !pending_entry_.current().trace.is_shared_load;
    return fifo_committed_empty() && !store_in_service &&
           store_landing_.current() == 0;
}

WritebackEntry SharedMemoryUnit::consume_result() {
    next_release_.drive(true);
    return result_buffer_.current();
}

} // namespace gpu_sim
