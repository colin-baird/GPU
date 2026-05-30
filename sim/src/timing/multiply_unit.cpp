#include "gpu_sim/timing/multiply_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

void MultiplyUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // Writes only into the staged slot. The newly-pushed entry is visible
    // to this same tick's evaluate() through pipeline_.next().
    PipelineEntry entry;
    // A MUL to x0 (rd==0) reserves no writeback slot at issue, so it must not
    // present a fixed-latency result to the arbiter — an unscheduled writeback
    // can collide with a genuine bitmap-scheduled one (the arbiter's
    // count_fixed_with_result() <= 1 invariant). VDOT8 retires on the separate
    // accumulator port (writes_accum) and is valid even though has_rd is false.
    // Mirrors the ALU x0 guard in alu_unit.cpp.
    const bool writes_back = input.decoded.has_rd && input.decoded.rd != 0;
    entry.wb.valid = writes_back || input.decoded.writes_accum;
    entry.wb.warp_id = input.warp_id;
    entry.wb.values = input.trace.results;
    entry.wb.source_unit = ExecUnit::MULTIPLY;
    entry.wb.pc = input.pc;
    entry.wb.raw_instruction = input.decoded.raw;
    entry.wb.issue_cycle = cycle;
    // VDOT8 writes the accumulator file via the arbiter's separate accum port,
    // not the GPRF. route_dest() forces dest_reg=0 so the GPRF clear path never
    // fires for it; the arbiter clears the accum pending bit at accum_index.
    entry.wb.route_dest(input.decoded.writes_accum, input.decoded.rd,
                        input.decoded.accum_index);
    entry.cycles_remaining = pipeline_stages_;
    pipeline_.next_mut().push_back(entry);
    // mul_stats.instructions is incremented in commit() (gated on
    // accepted_this_cycle_), not here.
    accepted_this_cycle_.drive(true);
}

void MultiplyUnit::evaluate() {
    // REGISTERED opcoll->unit edge via the pull model. Read opcoll's
    // committed output and self-select by target_unit.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::MULTIPLY) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // At entry, pipeline_.next() already contains all prior committed entries
    // (seeded by seed_next() via next_=current_) plus any entry just pushed by
    // accept() this tick. We mutate the staged deque in place: decrement
    // cycles_remaining, and pop the head into the staged result buffer when
    // ready.
    // Assign the per-cycle busy flag fresh; mul_stats.busy_cycles is
    // incremented at commit() gated on it.
    auto& staged_pipeline = pipeline_.next_mut();
    busy_this_cycle_.drive(!staged_pipeline.empty());

    // The result buffer is a plain double-buffered pipeline register —
    // assign it fresh every cycle. There is no head-blocked hold: the
    // writeback bitmap guarantees the prior fixed-latency result was
    // consumed before a fresh one is produced, and a load-preempted result
    // is held by the stalled (gated) commit() — so a non-stalled evaluate()
    // can always pop a ready head unconditionally.
    result_buffer_.set_next(WritebackEntry{});

    for (auto& entry : staged_pipeline) {
        if (entry.cycles_remaining > 0) {
            entry.cycles_remaining--;
        }
    }

    // Check if head of pipeline is done; pop it into the result buffer.
    if (!staged_pipeline.empty() && staged_pipeline.front().cycles_remaining == 0) {
        result_buffer_.set_next(staged_pipeline.front().wb);
        staged_pipeline.pop_front();
    }
}

void MultiplyUnit::commit() {
    // Writeback-stall self-gate. On a stalled cycle this stage holds — no
    // commit_all() flip, no Stats increment — so the pipeline and result
    // buffer re-evaluate identically next tick.
    if (wb_arbiter_ != nullptr && wb_arbiter_->next_writeback_stall()) {
        return;
    }

    // Counting Stats at commit() (skipped on a stalled cycle) means a
    // re-evaluated cycle is not double-counted. Both per-cycle flags are
    // consumed and cleared at commit() so a commit() not preceded by an
    // evaluate() — which the canonical lifecycle never does, but isolated
    // unit tests can — never re-counts a stale flag.
    if (busy_this_cycle_.value()) {
        stats_.mul_stats.busy_cycles++;
    }
    if (accepted_this_cycle_.value()) {
        stats_.mul_stats.instructions++;
    }
    // De-assert the wires after consuming. Reset at end-of-commit rather
    // than at top-of-evaluate — accept() may be called by tests BEFORE
    // evaluate(), so an evaluate-top reset would wipe the just-armed value
    // before commit() reads it.
    busy_this_cycle_.reset();
    accepted_this_cycle_.reset();

    commit_all();
}

bool MultiplyUnit::current_has_result() const {
    // REGISTERED unit->arbiter edge — committed state.
    return result_buffer_.current().valid;
}

WritebackEntry MultiplyUnit::consume_result() {
    // Pure read. A consumed result clears naturally next cycle (the
    // non-stalled commit() lets evaluate() overwrite the staged slot); a
    // preempted result is held by the stalled (gated) commit().
    return result_buffer_.current();
}

std::vector<uint32_t> MultiplyUnit::active_warps() const {
    std::vector<uint32_t> warps;
    const auto& committed = pipeline_.current();
    warps.reserve(committed.size());
    for (const auto& entry : committed) {
        warps.push_back(entry.wb.warp_id);
    }
    return warps;
}

std::vector<MultiplyUnit::PipelineSnapshot> MultiplyUnit::pipeline_snapshot() const {
    std::vector<PipelineSnapshot> snapshot;
    const auto& committed = pipeline_.current();
    snapshot.reserve(committed.size());
    for (const auto& entry : committed) {
        PipelineSnapshot item;
        item.warp_id = entry.wb.warp_id;
        item.pc = entry.wb.pc;
        item.raw_instruction = entry.wb.raw_instruction;
        item.dest_reg = entry.wb.dest_reg;
        snapshot.push_back(item);
    }
    return snapshot;
}

} // namespace gpu_sim
