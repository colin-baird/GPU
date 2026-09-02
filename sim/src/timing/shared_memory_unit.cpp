#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/copy_engine.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/warp_scheduler.h"

#include <cassert>

namespace gpu_sim {

uint32_t bank_conflict_degree(const std::array<uint32_t, WARP_SIZE>& addresses,
                              uint32_t num_banks, uint32_t active_mask) {
    // Iterative residual-mask loop, analog of CoalescingUnit's
    // leader_match_mask / unique_line_count pair but keyed on bank instead of
    // 128-byte cache line. Each iteration serves at most one DISTINCT word
    // per bank; lanes reading the same word (broadcast) are merged into one
    // access regardless of bank; lanes whose bank is claimed but whose word
    // differs stay residual.
    //
    // Returns the number of iterations (== max-distinct-words-per-bank) the
    // worst-case bank requires. A conflict-free / fully-broadcast access
    // returns 1; an all-same-bank-distinct-words access returns WARP_SIZE.
    assert(num_banks > 0 && "bank_conflict_degree: num_banks must be > 0");
    assert((num_banks & (num_banks - 1)) == 0 &&
           "bank_conflict_degree: num_banks must be a power of two");
    // The functional model guarantees active_mask != 0 for any executing
    // instruction (§2.6) -- assert the assumption rather than handling a
    // zero mask (which would never terminate the residual-mask loop below).
    assert(active_mask != 0 &&
           "bank_conflict_degree: active_mask must be non-zero");
    const uint32_t bank_mask = num_banks - 1;
    // Seeded from the caller's active mask instead of a hardcoded all-lanes
    // value: inactive lanes carry stale addresses and must not contribute a
    // word to any bank.
    uint32_t remaining = active_mask;
    uint32_t cycles = 0;
    while (remaining != 0) {
        // For each bank: pick the lowest residual lane in that bank (the
        // bank's "leader"), then sweep the rest of the residual for lanes
        // that read the SAME word -- those merge (broadcast) and clear too.
        // Lanes in the same bank with a DIFFERENT word stay residual.
        //
        // Track which banks have been served this cycle, and what word each
        // served. A two-pass sweep over the residual lanes per cycle keeps
        // the loop trivial.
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
        // Second pass: broadcast merge. Spec wording (§5.7): for every served
        // bank, every other residual lane that reads the SAME word as that
        // bank's leader is merged into the leader's access. The bank index is
        // a field OF the word, so two lanes with the same word are necessarily
        // in the same bank -- comparing a lane's word against its OWN bank's
        // leader is the whole rule, and no cross-bank comparison exists.
        for (uint32_t i = 0; i < WARP_SIZE; ++i) {
            if (!(remaining & (1u << i))) continue;
            if (serviced & (1u << i)) continue;
            const uint32_t word = addresses[i] >> 2;
            const uint32_t bank = word & bank_mask;
            // A lane is broadcast-merged iff its bank was served this cycle
            // by a leader reading the same word; same-bank lanes with a
            // different word do NOT merge.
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
    // Lane phase: the datapath serves lanes [p*banks, (p+1)*banks) on service
    // cycle p (spec sec 5.7, low phase first). Every classification below is
    // PER PHASE -- the phased service makes an intra-phase collision the only
    // kind that costs extra cycles, while lanes in different phases can share
    // a bank freely (they are served on different cycles by construction).
    // With num_banks == WARP_SIZE there is one phase and every clause
    // degenerates to the whole-warp reading.

    // CONFLICTED iff some phase has two lanes on one bank with different
    // words -- the shape no phase of the fixed datapath can serve and the
    // conflict-degree drain must iterate on. bank_word is indexed
    // phase*banks + bank; that product is the lane index space, so
    // WARP_SIZE entries always suffice.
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

    // Fold the per-lane facts against the first active lane. A bit of the
    // butterfly control t(l) that varies across lanes cannot come from a
    // shared XOR control bit; a bit of bank(l) that varies cannot be forced
    // to a constant. Accumulating both disagreement masks lets the per-bit
    // family test collapse to "no bit disagrees on BOTH". The controls are
    // SHARED across the access's lane phases (one detector verdict per
    // access), so both folds run over every active lane; only the row fold
    // below is per phase.
    bool first = true;
    uint32_t first_t = 0, first_bank = 0;
    uint32_t t_disagree = 0, bank_disagree = 0;
    // Per-phase row fold: the datapath serves lanes [p*banks, (p+1)*banks)
    // on service cycle p, and the read side drives ONE shared row address to
    // every bank per cycle -- so row uniformity is required within each
    // phase, not across the warp. A phase's row may differ freely from its
    // neighbor's; the service simply drives a different shared row on that
    // phase's cycle. num_banks == WARP_SIZE degenerates to the whole-warp
    // single-row reading.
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
    // Bit k is realizable iff the lanes agree on t's bit k (XOR mode) or on
    // bank's bit k (force mode); the mapping is routable iff every bit in
    // [0, log2(num_banks)) is realizable.
    const bool routable = ((t_disagree & bank_disagree) & bank_mask) == 0;
    if (!routable) return false;
    // Loads read one shared bank row per phase (which, with routability,
    // already gives every phase a conflict-free service cycle). A store is
    // fast iff the mapping is all-XOR bijective (t agrees on every bit, so
    // within each phase no bank hosts two lanes -- two lanes share a bank
    // iff their lane indices are congruent mod num_banks, i.e. iff they are
    // in different phases -- and rows are free, carried per lane by the
    // write network) or per-phase row-uniform (the load condition). Both
    // arms make every phase conflict-free by construction; a force-bit
    // mapping whose rows differ within a phase takes the word-serial path,
    // so the detector never needs a collision-group row compare.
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
    // A lane counts iff no LOWER active lane reads the same word -- the
    // lowest holder of a word is its representative, so each distinct word is
    // counted exactly once. A quadratic scan over 32 lanes is cheaper than
    // any set structure at this size.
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
    // The unit operates on the staged slots (seeded by seed_next() at the top
    // of the tick). Behavioral contract:
    //  1. If a held result is being consumed by the arbiter this cycle (the
    //     next_release_ wire is driven during consume_result()), it is
    //     applied at commit(): the result_buffer_ is cleared, busy_ is freed.
    //     consume_result() runs INSIDE WritebackArbiter::evaluate(), which is
    //     sweep-position #1 -- this unit's evaluate() runs later, so an
    //     already-consumed result must not be re-presented to the arbiter on
    //     this same cycle.
    //  2. Otherwise, if busy_, decrement cycles_remaining_ once per cycle
    //     (this unit never freezes). When it reaches 0:
    //       - for a SHLD, populate result_buffer_ with the 32-lane result the
    //         functional model precomputed; busy_ stays true until the
    //         arbiter consumes it (visible next cycle via current_has_result).
    //       - for a SHST, free busy_ immediately and arm the store landing
    //         shadow.
    //  3. Otherwise (idle), pop one entry from shared_mem_fifo_ -- provided
    //     it has stood at the head for a full cycle (FIFO admission at
    //     push + 2, the class comment) -- and arm cycles_remaining_ =
    //     bram_latency + the four-count service charge (or, under the legacy
    //     charge, + bank_conflict_degree).

    // The store landing shadow runs down every cycle (spec sec 5.7: a
    // presented store record reaches the bank write ports two cycles later,
    // one cycle past the occupancy that presented it).
    if (store_landing_.next() > 0) {
        store_landing_.next_mut()--;
    }

    // FIFO admission (spec sec 5.7): the head is armed for the NEXT cycle iff
    // it stands there un-popped through this one. A pop below overrides
    // this with false, so the successor head spends a cycle unarmed exactly
    // as a freshly pushed entry does.
    const bool fifo_empty = fifo_committed_empty();
    head_armed_.set_next(!fifo_empty);

    // If a load result is in flight and the arbiter has just consumed it
    // (next_release_ driven in this same tick), keep busy_ as-is here --
    // commit() will apply the release. Same hold-on-stall shape as the gather
    // buffer: consume_result is a pure read; release lands at commit.

    if (busy_.next()) {
        if (cycles_remaining_.next() > 0) {
            cycles_remaining_.next_mut()--;
        }
        // When cycles_remaining_ first reaches 0 the drain just completed.
        // Populate result_buffer_ (loads) or release busy_ (stores) ONCE.
        // On subsequent cycles where the result is held awaiting an arbiter
        // consumption, result_buffer_.next() is already valid; skip
        // re-populating it (it is already correct) and just hold.
        if (cycles_remaining_.next() == 0 && !result_buffer_.next().valid) {
            const auto& entry = pending_entry_.next();
            if (entry.trace.is_shared_load) {
                // Build the load writeback. SHLD (GPRF) -> dest_reg=0 (x0)
                // loads are dropped without presenting a writeback (mirrors
                // the gather buffer file's loads_dropped_x0 path -- the
                // access still executed, we just don't occupy a writeback
                // port). The functional model has already filled
                // evt.results for all 32 lanes.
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
                    // busy_ stays true while result is held; commit() applies
                    // the release when next_release_ is driven by the arbiter.
                    // The result is a scratchpad completion for the arbiter's
                    // preemption accounting (smem_writeback_preempt_cycles).
                    wb.from_scratchpad = true;
                    // Reserved-SHLD schedule instrumentation (spec sec 4.3):
                    // the present cycle, in the scheduler's clock, is the
                    // committed value read here + 2 (this cycle's commit,
                    // then the committed-read present edge). Equal to the
                    // deadline = the result drains into exactly its reserved
                    // slot; earlier = a freeze elapsed while this exempt
                    // datapath kept draining, so the result presents in a
                    // slot the bitmap did not protect and may preempt a due
                    // fixed writeback; later = the reservation was missed
                    // (bank conflict, streamer/queue delay) and the slot
                    // expired unused. Nothing is held in any case.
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
                    // x0-destined SHLD: dropped, no writeback. Free busy_ and
                    // count the drop immediately. The increment is
                    // exactly-once because this unit is exempt from the
                    // writeback-stall freeze (§4.7): commit() always runs
                    // commit_all(), so busy_=false latches this cycle and the
                    // next tick takes the idle-pop path rather than re-running
                    // this branch. Mirrors the gather buffer's
                    // loads_dropped_x0 accounting.
                    stats_.loads_dropped_x0++;
                    completions_total_.next_mut()++;
                    busy_.set_next(false);
                    pending_entry_.next_mut().valid = false;
                }
            } else {
                // SHST: no writeback. Free busy_ immediately. The store's
                // last presented record is still in flight toward the bank
                // write ports for one cycle past this occupancy (spec sec
                // 5.7) -- arm the landing shadow so the store path reads
                // non-quiescent on the cycle after busy_ clears.
                completions_total_.next_mut()++;
                busy_.set_next(false);
                pending_entry_.next_mut().valid = false;
                store_landing_.set_next(1);
            }
        }
        return;
    }

    // Tensor-streamer ownership gate (spec sec 5.7). While the tensor
    // orchestrator's SMEM streamer holds the scratchpad read ports, this
    // unit must not start draining a new SHLD -- a REGISTERED
    // committed-state read of the streamer's grant Reg (one cycle to
    // acquire, one to release), ORed with the streamer's same-cycle
    // COMBINATIONAL acquire wire (next_smem_acquire): on the one cycle
    // where the streamer stages the grant, the committed grant still reads
    // false here, and without the wire this unit could pop a new load in
    // that same cycle -- both sides would then occupy the read ports
    // concurrently next cycle. TensorUnit::evaluate() runs before this unit
    // in the sweep (backward producer before consumer), so the wire is
    // valid to read; the tie resolves in the streamer's favor (absolute
    // priority). An in-flight access already popped continues regardless
    // (guarded above by the busy_.next() early return); only the IDLE-pop
    // path is gated. With dual-port (1R1W) banks the grant covers only the
    // read ports, so the FIFO head's type decides below: a SHST drains on
    // the independent write ports even while the grant is held; a SHLD
    // waits (and, the FIFO being in-order, holds back any stores queued
    // behind it). Single-port banks block the pop path outright, as
    // before. nullptr-tolerant: no tensor unit wired => never blocked,
    // matching prior (pre-tensor-core) behavior exactly.
    const bool streamer_holds_read_ports =
        tensor_unit_ != nullptr && (tensor_unit_->current_smem_owned() ||
                                    tensor_unit_->next_smem_acquire());
    if (streamer_holds_read_ports && !dual_port_) {
        return;
    }

    // Copy-engine WRITE-port ownership gate (spec sec 5.7) -- the mirror of
    // the streamer gate above with the roles swapped. The engine has absolute
    // priority on the write ports: while it holds the grant (a REGISTERED
    // committed read) or is acquiring it this very cycle (the COMBINATIONAL
    // backward acquire wire, which resolves the one-cycle acquisition tie in
    // the engine's favor), a SHST at the head does not pop. Under dual-port
    // (1R1W) banks a SHLD at the head pops regardless -- it contends with the
    // streamer's read grant, not this one -- so the head's type decides below.
    // Under single-port banks there is one shared port per bank and the
    // engine's grant blocks the whole pop path, just as the streamer's does.
    // CopyEngine::evaluate() runs before this unit in the sweep, so the
    // acquire wire is valid to read. nullptr-tolerant: no engine wired =>
    // never blocked, matching prior (pre-copy-engine) behavior exactly.
    const bool engine_holds_write_ports =
        copy_engine_ != nullptr &&
        (copy_engine_->current_smem_write_owned() ||
         copy_engine_->next_smem_write_acquire());

    // Idle: try to pop a new entry from the cross-stage shared-memory FIFO.
    // The committed-state read goes through LdStUnit's REGISTERED accessors
    // (current_shared_fifo_empty / current_shared_fifo_front) -- the same
    // shape CoalescingUnit uses against LdStUnit's global FIFO. ldst_ may
    // be null in unit tests; in that case fall through to direct RegFifo
    // access (the FIFO is committed by TimingModel either way).
    if (fifo_empty) {
        return;
    }
    // FIFO admission (spec sec 5.7): an entry is poppable at push + 2 at the
    // earliest -- head-visible at push + 1, its routability verdict standing
    // beside it from push + 2. A head that only became visible this cycle
    // waits one more.
    if (!head_armed_.current()) {
        return;
    }
    const auto& front =
        ldst_ != nullptr
            ? ldst_->current_shared_fifo_front()
            : shared_mem_fifo_->current_front();
    // Dual-port read-port gate (see the ownership comment above): only a
    // load contends with the streamer's read-port grant.
    if (streamer_holds_read_ports && front.trace.is_shared_load) {
        return;
    }
    // Copy-engine write-port gate (see the ownership comment above): a STORE
    // at the head is withheld while the engine owns/acquires the write ports;
    // under single-port banks a load is withheld too. The counter watches the
    // priority-inversion residual the spec's one-cycle ownership windows
    // bound (Appendix B.3).
    if (engine_holds_write_ports &&
        (!dual_port_ || !front.trace.is_shared_load)) {
        if (!front.trace.is_shared_load) {
            stats_.copy_write_port_blocked_shst_cycles++;
        }
        return;
    }
    // Stage the pop on the cross-stage FIFO; the pop applies at
    // TimingModel::commit_cross_stage_fifos() -- the same ungated pass that
    // commits the AGU FIFO. (No same-cycle in-place mutation of the FIFO.)
    if (shared_mem_fifo_ != nullptr) {
        shared_mem_fifo_->stage_pop();
    }
    // The successor head (if any) spends the next cycle unarmed: a pop
    // consumes the head's standing verdict, and the entry behind it has to
    // stand as head for a cycle of its own before it may pop.
    head_armed_.set_next(false);

    pending_entry_.set_next(front);
    busy_.set_next(true);
    const uint32_t degree =
        bank_conflict_degree(front.trace.mem_addresses, num_banks_, front.trace.active_mask);
    // Fixed bank->slot datapath model (config shared_mem_fixed_mapping, the
    // architectural default), spec sec 5.7's FOUR service counts: a
    // butterfly-routable access presents one bank access per lane phase --
    // WARP_SIZE / num_banks cycles, low phase first -- and anything else
    // runs the word-serial drain, whose every distinct word costs a
    // two-cycle election followed by two delivery ranks (2W + 2). A LOAD of
    // either kind costs ONE MORE cycle than the store on the same schedule:
    // the read network carries a pipeline cut, so its routed words land a
    // cycle after the banks present them. Both predicates are pure and
    // evaluated on every pop so the counters below report the split
    // regardless of which charge is in force.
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

    // Per-op stats (recorded once at pop). The histogram index is degree - 1
    // (index 0 -> degree 1 conflict-free; index 31 -> 32-way conflict),
    // mirroring unique_lines_histogram. shared_mem_bank_conflicts accumulates
    // (degree - 1) extra cycles per access, so a conflict-free access adds 0.
    if (front.trace.is_shared_load) {
        stats_.shared_mem_loads++;
    } else {
        stats_.shared_mem_stores++;
        // Only stores reach the pop path while the streamer holds the read
        // ports (dual-port mode) -- count the write-port overlap.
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
    // Fixed bank->slot split, recorded unconditionally: with the flag clear
    // these are the prospective cost of the datapath, alongside the charge
    // actually applied above.
    if (fixed_fast) {
        stats_.shared_mem_fixed_fast_accesses++;
    } else {
        stats_.shared_mem_fixed_slow_accesses++;
        stats_.shared_mem_fixed_slow_cycles += fixed_slow_words;
    }
}

void SharedMemoryUnit::commit() {
    // The SharedMemoryUnit is STRUCTURALLY EXEMPT from the writeback-stall
    // freeze that the six canonical execution units honor. See
    // gpu_architectural_spec.md §4.7 (priority lattice + exemption bullet),
    // §5.7 (writeback path), and timing_discipline.md rows 16 + 20.
    //
    // Rationale: the BRAM read pipeline is physically independent of the GPRF
    // write port, so a stall asserted because the gather buffer preempted a
    // fixed/divide writeback must not freeze this unit's bank-conflict drain
    // countdown, idle FIFO pops on shared_mem_fifo_, or x0-drop accounting.
    // The unit's only hold mechanism is the LOSER-HOLDS mechanic against the
    // gather buffer: when the arbiter selects the gather buffer as the LDST
    // winner, it never calls consume_result() on this unit, so next_release_
    // stays de-asserted and the release block below is skipped -- result_buffer_
    // persists and re-presents next cycle. The shared-memory completion drains
    // on the first cycle without gather-buffer contention.
    //
    // The exemption is also load-bearing against a FIFO-loss hazard: this
    // unit's evaluate() stages stage_pop() on shared_mem_fifo_ unconditionally
    // on an idle-pop, and the cross-stage FIFO commit pass
    // (TimingModel::commit_cross_stage_fifos()) is ungated. A freeze gate here
    // would let the pop apply to the FIFO while this unit's set_next() updates
    // were discarded by a gated commit_all(), silently losing the entry.

    // Apply a staged release. consume_result() drove next_release_ when the
    // arbiter took our held load result; here we free the slot so a new FIFO
    // entry can be popped next cycle. result_buffer_ is reset to an empty
    // WritebackEntry so current_has_result() returns false next cycle.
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
    // The cross-stage shared_mem_fifo_ is owned by TimingModel and reset by
    // TimingModel; do not clear it here.
}

bool SharedMemoryUnit::current_has_result() const {
    // REGISTERED unit->arbiter edge: true iff the committed result buffer
    // holds a valid load result awaiting writeback. A completed SHLD
    // presents at its natural completion whether or not it was reserved
    // (spec sec 4.7): the reservation fixes where an undisturbed completion
    // lands, and nothing here holds a result back.
    return result_buffer_.current().valid;
}

bool SharedMemoryUnit::current_store_path_quiescent() const {
    // Spec sec 5.7: nothing queued (a load head can hide a store behind it,
    // so any entry counts), no store being served, and no presented store
    // record still in flight toward the bank write ports.
    const bool store_in_service =
        busy_.current() && !pending_entry_.current().trace.is_shared_load;
    return fifo_committed_empty() && !store_in_service &&
           store_landing_.current() == 0;
}

WritebackEntry SharedMemoryUnit::consume_result() {
    // Pure read of the committed result buffer; stages a release via the
    // next_release_ wire applied at commit(). Mirrors the gather buffer's
    // next_release_ and the divide unit's next_drain_: consume_result()
    // mutates no committed state.
    next_release_.drive(true);
    return result_buffer_.current();
}

} // namespace gpu_sim
