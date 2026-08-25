#include "gpu_sim/timing/multiply_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

void MultiplyUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // Writes only into the staged slot. The newly-pushed entry is visible
    // to this same tick's evaluate() through pipeline_.next().
    PipelineEntry entry;
    // MULTIPLY is GPRF-MUL-only (VDOT8 was removed in the tensor-core pivot). A MUL to x0
    // (rd==0) reserves no writeback slot at issue, so it must not present a
    // fixed-latency result to the arbiter — an unscheduled writeback can
    // collide with a genuine bitmap-scheduled one (the arbiter's
    // count_fixed_with_result() <= 1 invariant). Mirrors the ALU x0 guard in
    // alu_unit.cpp.
    const bool writes_back = input.decoded.has_rd && input.decoded.rd != 0;
    entry.wb.valid = writes_back;
    entry.wb.warp_id = input.warp_id;
    entry.wb.values = input.trace.results;
    entry.wb.source_unit = ExecUnit::MULTIPLY;
    entry.wb.pc = input.pc;
    entry.wb.raw_instruction = input.decoded.raw;
    entry.wb.issue_cycle = cycle;
    // Per-lane active mask this op executed under (spec sec 2.6/4.7);
    // observability-only, full mask on uniform code.
    entry.wb.active_mask = input.trace.active_mask;
    // GPRF destination: a plain MUL writes the architectural rd.
    entry.wb.dest_reg = input.decoded.rd;
    // Total occupancy = lane-drain tail + pipeline depth: the last of the
    // drain_groups_ lane-groups enters the pipeline (drain_groups_ - 1)
    // cycles after accept, and the warp result is complete when it exits.
    entry.cycles_remaining = pipeline_stages_ + (drain_groups_ - 1);
    pipeline_.next_mut().push_back(entry);
    // mul_stats.instructions is incremented in commit() (gated on
    // accepted_this_cycle_), not here.
    accepted_this_cycle_.drive(true);
}

void MultiplyUnit::evaluate() {
    // Sample the arbiter's REGISTERED writeback stall ONCE, at the top of the
    // cycle (spec sec 4.7); commit() self-gates on this sample rather than
    // reading the arbiter, so this stage's commit is order-independent.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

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
    // moves to the skid rank on the same edge — so an unfrozen evaluate() can
    // always pop a ready head unconditionally.
    result_buffer_.set_next(WritebackEntry{});

    // The skid rank captures what the overwrite above would otherwise discard
    // (spec sec 4.7). Staged UNCONDITIONALLY, invalid entries included: that is
    // what keeps a consumed entry from being re-presented as a stale skid on a
    // later frozen cycle. The freeze-gated commit() holds it in lockstep with
    // the result rank, so it advances exactly on unfrozen edges.
    skid_buffer_.set_next(result_buffer_.current());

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
    // Freeze self-gate, reading the sample evaluate() took at the top of this
    // same tick. On a frozen cycle this stage holds — no commit_all() flip
    // (pipeline, result rank and skid rank all hold), no Stats increment — so
    // the cycle re-evaluates identically next tick.
    if (frozen_this_cycle_.value()) {
        return;
    }

    // Counting Stats at commit() (skipped on a frozen cycle) means a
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
    frozen_this_cycle_.reset();

    commit_all();
}

const WritebackEntry& MultiplyUnit::selected_face() const {
    // Spec sec 4.7: the skid rank is presented while the arbiter's REGISTERED
    // writeback stall is high, the result rank while it is low.
    return (wb_arbiter_ != nullptr &&
            wb_arbiter_->current_writeback_stalled())
               ? skid_buffer_.current()
               : result_buffer_.current();
}

bool MultiplyUnit::current_has_result() const {
    // REGISTERED unit->arbiter edge — committed state on the selected face.
    return selected_face().valid;
}

WritebackEntry MultiplyUnit::consume_result() {
    // Pure read. A consumed result clears naturally next cycle (the unfrozen
    // commit() lets evaluate() overwrite the staged result rank); a preempted
    // result moves to the skid rank on that same edge and is presented from
    // there while the freeze is high.
    return selected_face();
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
