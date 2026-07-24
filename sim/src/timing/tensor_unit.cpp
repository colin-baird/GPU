#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

#include <algorithm>
#include <cassert>
#include <iostream>

namespace gpu_sim {

// Bank-conflict degree of one set of concurrently-presented word addresses.
// Thin adapter onto the scratchpad's bank_conflict_degree() so the streamer
// and the SharedMemoryUnit cannot drift in their bank arithmetic (spec sec
// 5.7's single-source-of-truth requirement).
static uint32_t degree_of(const std::array<uint32_t, WARP_SIZE>& addrs,
                          uint32_t count, uint32_t num_banks) {
    if (count == 0) return 1;
    const uint32_t mask =
        count >= WARP_SIZE ? 0xFFFFFFFFu : ((1u << count) - 1u);
    return bank_conflict_degree(addrs, num_banks, mask);
}

StreamBankAnalysis analyze_stream_banks(InstructionType type, uint32_t a_base,
                                        uint32_t b_base, uint32_t array_dim,
                                        uint32_t num_banks) {
    StreamBankAnalysis out;

    if (type == InstructionType::TMEM_LOAD) {
        // A single full-bandwidth 32-word burst (spec sec 2.2.1): one word
        // per bank by construction, so C2/C3 are vacuous and only the C1
        // word-alignment obligation applies.
        out.align_violation = (a_base % 4u) != 0u;
        return out;
    }
    if (type != InstructionType::TMMA || array_dim == 0) {
        return out;  // TMEMZ touches no SMEM.
    }

    // One tile row per cycle per stream. A 16x16 INT8 tile row is array_dim
    // bytes wide, presenting array_dim/4 words to the banks each cycle.
    const uint32_t row_bytes = array_dim;
    const uint32_t row_words = row_bytes / 4u;
    if (row_words == 0 || 2 * row_words > WARP_SIZE) {
        return out;  // Geometry outside what this model covers.
    }

    // C1: tile-row alignment. An unaligned base makes a row read straddle two
    // bank groups, which both defeats the static analysis and guarantees
    // collisions against the other stream.
    out.align_violation =
        (a_base % row_bytes) != 0u || (b_base % row_bytes) != 0u;

    // Walk the overlapped window: weight stream on relative cycles
    // [0, array_dim), activation on [1, array_dim].
    for (uint32_t t = 0; t <= array_dim; ++t) {
        std::array<uint32_t, WARP_SIZE> w_addrs{};
        std::array<uint32_t, WARP_SIZE> a_addrs{};
        std::array<uint32_t, WARP_SIZE> both{};
        uint32_t w_n = 0, a_n = 0, both_n = 0;

        if (t < array_dim) {  // weight stream active
            for (uint32_t w = 0; w < row_words; ++w) {
                const uint32_t addr = b_base + t * row_bytes + w * 4u;
                w_addrs[w_n++] = addr;
                both[both_n++] = addr;
            }
        }
        if (t >= 1) {  // activation stream active (started one cycle later)
            const uint32_t c = t - 1;
            for (uint32_t w = 0; w < row_words; ++w) {
                const uint32_t addr = a_base + c * row_bytes + w * 4u;
                a_addrs[a_n++] = addr;
                both[both_n++] = addr;
            }
        }
        if (both_n == 0) continue;

        const uint32_t w_deg = degree_of(w_addrs, w_n, num_banks);
        const uint32_t a_deg = degree_of(a_addrs, a_n, num_banks);
        const uint32_t both_deg = degree_of(both, both_n, num_banks);

        // A stream colliding with ITSELF is C3; a combined degree that
        // exceeds what either stream causes alone is contention BETWEEN the
        // streams, which is C2. Splitting it this way keeps the two clauses
        // independently attributable instead of lumping every conflict
        // together.
        if (w_deg > 1 || a_deg > 1) out.intrastream_violation = true;
        if (both_deg > std::max(w_deg, a_deg)) out.interstream_violation = true;

        out.worst_degree = std::max(out.worst_degree, both_deg);
        out.conflict_cycles += both_deg - 1;
    }
    return out;
}

void TensorUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // Writes only into the staged slot. The scheduler's tensor-FIFO
    // occupancy gate (spec sec 4.3) guarantees the FIFO is never full when
    // this is called.
    assert(fifo_.current_size() + fifo_.pushes_staged() < fifo_depth_ &&
           "tensor FIFO overflow -- scheduler gate must prevent this");
    TensorOp op;
    op.type = input.decoded.type;
    op.warp_id = input.warp_id;
    op.tmem_row = input.decoded.tmem_row;
    op.tmma_hi = input.decoded.tmma_hi;
    op.pc = input.pc;
    op.raw_instruction = input.decoded.raw;
    op.issue_cycle = cycle;
    // Operand bases the functional model captured at execute (spec sec 2.2:
    // both ops are warp-uniform and read their bases from lane 0). Consumed
    // only by the streamer bank model.
    op.a_base = input.trace.tensor_a_base;
    op.b_base = input.trace.tensor_b_base;
    fifo_.stage_push(op);
    accepted_this_cycle_.drive(true);
}

// Derivation (spec sec 4.6.1's pinned timing constants, generalized to
// array_dim_):
//   TMMA:   weight stream = [S, S+array_dim-1] (array_dim cycles);
//           activation stream = [S+1, S+array_dim] (array_dim cycles,
//           starting 1 cycle after weight); last output row commits at
//           (S+1)+(array_dim-1)+array_dim+1 = S + 2*array_dim + 1.
//   TMEMLD/TMEMZ: single execute cycle S; completion fires at S+1.
uint64_t TensorUnit::compute_completion(InstructionType type, uint64_t start) const {
    if (type == InstructionType::TMMA) {
        return start + 2 * array_dim_ + 1;
    }
    // TMEM_LOAD / TMEM_ZERO.
    return start + 1;
}

uint64_t TensorUnit::compute_pipeline_earliest(InstructionType type, uint64_t now) const {
    uint64_t earliest = now;
    if (scheduled_.current_empty()) {
        return earliest;
    }
    const ScheduledEntry& last = scheduled_.current().back();
    if (last.type == InstructionType::TMMA) {
        const uint64_t last_weight_start = last.completion_cycle - (2 * array_dim_ + 1);
        if (type == InstructionType::TMMA) {
            // Weight streams run back-to-back, feeding the double buffer
            // (bubble-free consecutive TMMAs).
            earliest = std::max(earliest, last_weight_start + array_dim_);
        } else {
            // TMEMLD/TMEMZ following a TMMA: strictly ordered, must wait for
            // the TMMA's FULL completion (not just its own stream window).
            earliest = std::max(earliest, last.completion_cycle);
        }
    } else {
        // Last scheduled was TMEMLD/TMEMZ: strictly ordered -- ANY next op
        // (TMMA or TMEMLD/TMEMZ) starts the cycle after that op's
        // SMEM/execute cycle, i.e. at its completion cycle (completion
        // fires the cycle after execute, so "cycle after execute" ==
        // completion_cycle).
        earliest = std::max(earliest, last.completion_cycle);
    }
    return earliest;
}

bool TensorUnit::compute_needs_smem_request(uint64_t now) const {
    // A scheduled entry holds SMEM only while its stream/burst window is
    // still open (spec sec 5.7: release at stream end, not completion).
    // TMMA started at S: weight stream [S, S+array_dim-1], activation stream
    // [S+1, S+array_dim] -- SMEM needed while now <= S+array_dim, i.e.
    // now <= completion - (array_dim + 1). TMEMLD executes at S =
    // completion - 1 -- SMEM needed while now < completion. TMEMZ never.
    for (const auto& entry : scheduled_.current()) {
        if (!needs_smem(entry.type)) continue;
        const uint64_t stream_end =
            entry.type == InstructionType::TMMA
                ? entry.completion_cycle - (array_dim_ + 1)
                : entry.completion_cycle - 1;
        if (now <= stream_end) return true;
    }
    const size_t scheduled_count = scheduled_.current_size();
    const size_t fifo_size = fifo_.current_size();
    if (scheduled_count < fifo_size) {
        if (needs_smem(fifo_.current()[scheduled_count].type)) return true;
    }
    return false;
}

void TensorUnit::evaluate() {
    // Top-of-evaluate de-assert of the same-cycle acquire wire (Wire
    // convention): re-driven below if the grant is staged this cycle. On a
    // stalled re-evaluated cycle the reset+re-drive repeats identically.
    smem_acquire_.reset();

    // Logical-clock tick, mirroring DivideUnit: commit() holds on a
    // writeback stall, so this advances exactly once per non-frozen cycle.
    logical_cycle_.set_next(logical_cycle_.current() + 1);
    const uint64_t now = logical_cycle_.next();

    // REGISTERED opcoll->unit edge via the pull model.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::TENSOR) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // ---- SMEM-streamer ownership request/grant (spec sec 5.7) -----------
    // Request whenever any in-flight (scheduled) entry, or the next
    // not-yet-scheduled entry, needs SMEM. The grant is asserted only once
    // the SharedMemoryUnit's COMMITTED stream-port-busy state is false -- a
    // REGISTERED backward read, one-cycle handoff. The streamer only reads,
    // so with dual-port (1R1W) banks that read reports a read-port occupant
    // only (an in-flight SHLD, or a drained SHLD result still held for the
    // writeback arbiter); an in-flight SHST drains on the independent write
    // ports and must not delay stream start. Single-port banks report any
    // in-flight access, the original exclusive handoff. Released only when
    // nothing needs SMEM anymore. Held with absolute priority otherwise (no
    // yielding between tiles) -- the default (seeded next_ == current_)
    // already encodes "hold" when neither the acquire nor the release
    // condition fires this cycle.
    //
    // The committed read alone leaves a same-cycle race: the
    // SharedMemoryUnit could pop a new SHLD in this very cycle (its
    // committed state still reads read-port-free here) while we stage the
    // grant. The smem_acquire_ Wire closes it -- the SharedMemoryUnit's
    // idle-pop gate (which evaluates AFTER this unit in the sweep) ORs it
    // with the committed grant, so a same-cycle tie resolves in the
    // streamer's favor (absolute priority, spec sec 5.7). A SHST popping on
    // the acquisition cycle is fine -- write ports are not covered by the
    // grant in dual-port mode.
    const bool needs_smem_now = compute_needs_smem_request(now);
    const bool stream_port_busy =
        shared_mem_unit_ != nullptr &&
        shared_mem_unit_->current_stream_port_busy();
    if (!smem_owned_.current() && needs_smem_now && !stream_port_busy) {
        smem_owned_.set_next(true);
        smem_acquire_.drive(true);
    } else if (smem_owned_.current() && !needs_smem_now) {
        smem_owned_.set_next(false);
    }

    // ---- Schedule the next not-yet-scheduled FIFO entry, if eligible -----
    // Scheduled entries are always a prefix of fifo_ (scheduling proceeds
    // strictly in FIFO/arrival order -- back-to-back TMMAs chain forward,
    // and TMEMLD/TMEMZ block anything from starting ahead of them).
    const size_t scheduled_count = scheduled_.current_size();
    const size_t fifo_size = fifo_.current_size();
    if (scheduled_count < fifo_size) {
        const TensorOp& next_op = fifo_.current()[scheduled_count];
        const uint64_t earliest = compute_pipeline_earliest(next_op.type, now);
        const bool op_needs_smem = needs_smem(next_op.type);
        // The op may only START once SMEM ownership was granted on a PRIOR
        // cycle (COMMITTED true) -- "streams begin only once smem_owned_ is
        // committed true" (spec sec 5.7). TMEMZ needs no SMEM and is never
        // gated by this.
        const bool smem_ok = !op_needs_smem || smem_owned_.current();
        if (now >= earliest && smem_ok) {
            ScheduledEntry entry;
            entry.completion_cycle = compute_completion(next_op.type, now);
            entry.type = next_op.type;
            scheduled_.stage_push(entry);
            // Observation only: analyze the stream this op is about to run
            // and stage the result for commit(). Nothing here influences
            // entry.completion_cycle or any scheduling decision above.
            if (needs_smem(next_op.type)) {
                ScheduledAnalysis staged;
                staged.valid = true;
                staged.analysis =
                    analyze_stream_banks(next_op.type, next_op.a_base,
                                         next_op.b_base, array_dim_, num_banks_);
                staged.type = next_op.type;
                staged.warp_id = next_op.warp_id;
                staged.pc = next_op.pc;
                staged.a_base = next_op.a_base;
                staged.b_base = next_op.b_base;
                scheduled_analysis_.drive(staged);
            }
        }
    }

    // ---- Completion check --------------------------------------------
    // Strictly serialized through the FIFO head: at most one completion per
    // cycle (the scheduled_ front, which corresponds to fifo_'s front).
    if (!scheduled_.current_empty() &&
        now >= scheduled_.current_front().completion_cycle) {
        const TensorOp& done = fifo_.current_front();
        CompletionRequest req;
        req.valid = true;
        req.warp_id = done.warp_id;
        req.type = done.type;
        next_completion_.drive(req);
    }

    // Utilization scratch flag: any work resident this cycle (start-of-cycle
    // FIFO occupancy, or a fresh push this same cycle). Captured here
    // (mirroring the other units' *_this_cycle_ pattern) so commit() can
    // increment the Stats counter exactly once per logical cycle even
    // across a re-evaluated stalled cycle.
    tile_active_this_cycle_.drive(!fifo_.current_empty() || accepted_this_cycle_.value());
}

void TensorUnit::commit() {
    // TENSOR is a canonical frozen unit (spec sec 4.6.1): on a stalled cycle
    // stream slots pause and no completion fires -- the whole unit (its own
    // FIFOs, logical clock, and SMEM grant) freezes in lockstep via this
    // early return, exactly like the other five canonical units.
    if (wb_arbiter_ != nullptr && wb_arbiter_->next_writeback_stall()) {
        return;
    }

    if (next_completion_.value().valid) {
        fifo_.stage_pop();
        scheduled_.stage_pop();
        if (scoreboard_ != nullptr) {
            scoreboard_->decrement_outstanding_tensor(next_completion_.value().warp_id);
        }
        if (next_completion_.value().type == InstructionType::TMMA) {
            stats_.tensor_mma_count++;
        }
    }
    next_completion_.reset();

    // Tensor-FIFO occupancy histogram (spec Appendix B.3: "tensor_fifo_
    // occupancy histogram"). Sampled once per non-frozen commit -- the
    // writeback-stall early return above already guarantees a frozen
    // re-evaluation never reaches this point, so no separate gating flag is
    // needed here (unlike tensor_tile_cycles/tensor_stream_smem_blocked_cycles
    // below, which are gated on scratch flags because they capture something
    // that only sometimes happened THIS cycle -- FIFO occupancy is always
    // defined). Bucket = the committed FIFO size at the start of this cycle
    // (fifo_.current_size(), read before commit_all() applies this cycle's
    // push/pop), clamped into the last bucket for any tensor_fifo_depth
    // configured larger than the histogram's 17 buckets.
    {
        const size_t occupancy = std::min(
            fifo_.current_size(), stats_.tensor_fifo_occupancy_histogram.size() - 1);
        stats_.tensor_fifo_occupancy_histogram[occupancy]++;
    }

    // Utilization / occupancy stats, gated on this-cycle scratch flags so a
    // re-evaluated stalled cycle (which returned above) never double-counts.
    if (tile_active_this_cycle_.value()) {
        stats_.tensor_tile_cycles++;
    }
    if (smem_owned_.next()) {
        stats_.tensor_stream_smem_blocked_cycles++;
    }
    if (accepted_this_cycle_.value()) {
        fifo_pushes_total_.set_next(fifo_pushes_total_.next() + 1);
    }

    // Streamer bank model (spec sec 4.6.1 C1-C3), folded in exactly once per
    // scheduled SMEM-reading op. Gated on the scratch flag for the same
    // reason as the counters above: a writeback-stall-frozen cycle returned
    // before reaching here, and its identical re-evaluation re-drives the
    // wire, so the op is counted once rather than once per stalled cycle.
    if (scheduled_analysis_.value().valid) {
        const StreamBankAnalysis& a = scheduled_analysis_.value().analysis;
        if (a.align_violation) stats_.tensor_stream_align_violations++;
        if (a.interstream_violation) stats_.tensor_stream_interstream_violations++;
        if (a.intrastream_violation) stats_.tensor_stream_intrastream_violations++;
        if (a.any_violation()) {
            stats_.tensor_stream_contract_violations++;
            if (!violation_reported_) {
                violation_reported_ = true;
                const ScheduledAnalysis& s = scheduled_analysis_.value();
                std::cerr << "TENSOR: SMEM operand-contract violation (spec "
                             "sec 4.6.1) -- "
                          << (s.type == InstructionType::TMMA ? "TMMA" : "TMEMLD")
                          << " warp=" << s.warp_id << " pc=0x" << std::hex
                          << s.pc << " a_base=0x" << s.a_base << " b_base=0x"
                          << s.b_base << std::dec << " [";
                if (a.align_violation) std::cerr << "C1-align ";
                if (a.interstream_violation) std::cerr << "C2-interstream ";
                if (a.intrastream_violation) std::cerr << "C3-intrastream ";
                std::cerr << "] worst_degree=" << a.worst_degree
                          << " (first of run; see Stats "
                             "tensor_stream_*_violations)\n";
            }
        }
        stats_.tensor_stream_bank_conflict_cycles += a.conflict_cycles;
        const size_t bucket =
            std::min<size_t>(a.worst_degree - 1,
                             stats_.tensor_stream_conflict_histogram.size() - 1);
        stats_.tensor_stream_conflict_histogram[bucket]++;
    }

    accepted_this_cycle_.reset();
    tile_active_this_cycle_.reset();
    scheduled_analysis_.reset();

    commit_all();
}

void TensorUnit::reset() {
    reset_all();
    accepted_this_cycle_.reset();
    tile_active_this_cycle_.reset();
    next_completion_.reset();
    smem_acquire_.reset();
    scheduled_analysis_.reset();
}

WritebackEntry TensorUnit::consume_result() {
    assert(false && "TensorUnit::consume_result() must never be called -- "
                     "TENSOR is off-arbiter, the sole TMEM writer (spec sec 4.6.1, 4.7)");
    return WritebackEntry{};
}

} // namespace gpu_sim
