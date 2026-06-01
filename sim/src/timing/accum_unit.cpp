#include "gpu_sim/timing/accum_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

void AccumUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // Writes only into the staged slot. The newly-pushed entry is visible to
    // this same tick's evaluate() through pipeline_.next(). Every op accepted
    // here is accumulator-destined (VDOT8 / MOV_G2A both have writes_accum), so
    // the entry is valid whenever decoded.writes_accum is set even though
    // has_rd is false (the GPRF rd field is unused). route_dest() forces
    // dest_reg=0 so the GPRF clear path never fires; the arbiter clears the
    // accum pending bit at accum_index.
    PipelineEntry entry;
    entry.wb.valid = input.decoded.writes_accum;
    entry.wb.warp_id = input.warp_id;
    entry.wb.values = input.trace.results;
    entry.wb.source_unit = ExecUnit::ACCUM;
    entry.wb.pc = input.pc;
    entry.wb.raw_instruction = input.decoded.raw;
    entry.wb.issue_cycle = cycle;
    entry.wb.route_dest(true, input.decoded.rd, input.decoded.accum_index);
    entry.cycles_remaining = pipeline_stages_;
    pipeline_.next_mut().push_back(entry);
    // accum_stats.instructions is incremented in commit() (gated on
    // accepted_this_cycle_), not here.
    accepted_this_cycle_.drive(true);
}

void AccumUnit::evaluate() {
    // REGISTERED opcoll->unit edge via the pull model. Read opcoll's committed
    // output and self-select by target_unit.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::ACCUM) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // At entry, pipeline_.next() already contains all prior committed entries
    // (seeded by seed_next() via next_=current_) plus any entry just pushed by
    // accept() this tick. Mutate the staged deque in place: decrement
    // cycles_remaining, and pop the head into the staged result buffer when
    // ready.
    auto& staged_pipeline = pipeline_.next_mut();
    busy_this_cycle_.drive(!staged_pipeline.empty());

    // The result buffer is a plain double-buffered pipeline register — assign
    // it fresh every cycle. There is no head-blocked hold: the ACCUM unit is
    // single-latency and the scheduler issues at most one op/cycle, so two
    // accumulator results can never collide at the port; a load-preempted
    // result is held by the stalled (gated) commit() — so a non-stalled
    // evaluate() can always pop a ready head unconditionally.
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

void AccumUnit::commit() {
    // Writeback-stall self-gate. On a stalled cycle this stage holds — no
    // commit_all() flip, no Stats increment — so the pipeline and result
    // buffer re-evaluate identically next tick. The AccumUnit freezes on
    // EITHER the global writeback stall OR the LOCAL accumulator-port stall:
    //   * The global stall is honored so the unit does not double-accept while
    //     the operand collector is globally frozen and re-presenting a held op.
    //   * The local accum stall (asserted when a SHLDA accum result preempts
    //     this unit's result at the accumulator port) holds the result buffer
    //     so the preempted result is re-presented and drained next cycle.
    // consume_result() is a pure read, so the held result needs no release
    // wire — the gated commit simply does not let evaluate() overwrite it.
    if (wb_arbiter_ != nullptr &&
        (wb_arbiter_->next_writeback_stall() ||
         wb_arbiter_->next_accum_writeback_stall())) {
        return;
    }

    // Counting Stats at commit() (skipped on a stalled cycle) means a
    // re-evaluated cycle is not double-counted. Both per-cycle flags are
    // consumed and cleared at commit() so a commit() not preceded by an
    // evaluate() — which isolated unit tests can do — never re-counts a stale
    // flag.
    if (busy_this_cycle_.value()) {
        stats_.accum_stats.busy_cycles++;
    }
    if (accepted_this_cycle_.value()) {
        stats_.accum_stats.instructions++;
    }
    // De-assert the wires after consuming. Reset at end-of-commit rather than
    // at top-of-evaluate — accept() may be called by tests BEFORE evaluate(),
    // so an evaluate-top reset would wipe the just-armed value before commit()
    // reads it.
    busy_this_cycle_.reset();
    accepted_this_cycle_.reset();

    commit_all();
}

bool AccumUnit::current_has_result() const {
    // REGISTERED unit->arbiter edge — committed state.
    return result_buffer_.current().valid;
}

WritebackEntry AccumUnit::consume_result() {
    // Pure read. A consumed result clears naturally next cycle (the
    // non-stalled commit() lets evaluate() overwrite the staged slot); a
    // preempted result is held by the stalled (gated) commit().
    return result_buffer_.current();
}

} // namespace gpu_sim
