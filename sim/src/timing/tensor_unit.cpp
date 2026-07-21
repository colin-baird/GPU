#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

#include <algorithm>
#include <cassert>

namespace gpu_sim {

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
    accepted_this_cycle_.reset();
    tile_active_this_cycle_.reset();

    commit_all();
}

void TensorUnit::reset() {
    reset_all();
    accepted_this_cycle_.reset();
    tile_active_this_cycle_.reset();
    next_completion_.reset();
    smem_acquire_.reset();
}

WritebackEntry TensorUnit::consume_result() {
    assert(false && "TensorUnit::consume_result() must never be called -- "
                     "TENSOR is off-arbiter, the sole TMEM writer (spec sec 4.6.1, 4.7)");
    return WritebackEntry{};
}

} // namespace gpu_sim
