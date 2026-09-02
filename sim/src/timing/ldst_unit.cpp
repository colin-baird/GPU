#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

LdStUnit::LdStUnit(uint32_t num_ldst_units, uint32_t fifo_depth,
                   uint32_t shared_fifo_depth, Stats& stats)
    : num_ldst_units_(num_ldst_units), fifo_depth_(fifo_depth),
      shared_fifo_depth_(shared_fifo_depth), stats_(stats) {
    register_state(&busy_, &walk_left_, &pending_entry_, &drain_slot_,
                   &push_slot_, &fifo_total_pushes_);
}

void LdStUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // Writes only into the staged slot. The walk is not armed here: the
    // admission gate below runs first, and only a passing gate starts the
    // BEATS-cycle countdown. A predecessor in its drain cycle is untouched:
    // it left the select rank for the drain rank at the previous edge.
    busy_.set_next(true);
    walk_left_.set_next(0);

    AddrGenFIFOEntry& pe = pending_entry_.next_mut();
    pe.valid = true;
    pe.warp_id = input.warp_id;
    pe.dest_reg = input.decoded.rd;
    pe.is_load = input.trace.is_load;
    pe.is_store = input.trace.is_store;
    pe.trace = input.trace;
    pe.issue_cycle = cycle;
    pe.smem_wb_deadline = input.smem_wb_deadline;
    // ldst_stats.instructions is incremented in commit() (gated on
    // accepted_this_cycle_), not here.
    accepted_this_cycle_.drive(true);
}

void LdStUnit::evaluate() {
    // Sample the arbiter's REGISTERED writeback stall ONCE, at the top of the
    // cycle (spec sec 4.7). The LDST unit is OUTSIDE the freeze domain: its
    // entire share of the freeze is the dispatch shim's consume-once gate
    // below. The operand collector's output face holds under the stall, so
    // one presentation can stand for several consecutive cycles; the shim
    // consumes it on the one cycle of the hold on which the stall is low (the
    // last one -- the cycle the face advances). Nothing else in this unit
    // reads the sample: the walk, the push, the FIFO accounting and commit()
    // all advance on a frozen cycle exactly as on any other.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    // REGISTERED opcoll->unit edge via the pull model. Read opcoll's
    // committed output and self-select by target_unit, gated on the stall so
    // a held presentation is taken exactly once (the RTL shim's
    // `take = sel && !wb_stall_q`). An ungated accept would re-run on every
    // held cycle and reset the walk of the operation it had already started.
    if (opcoll_ != nullptr && !frozen_this_cycle_.value()) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::LDST) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // Operates on the staged slots (seeded equal to current_* by seed_next()
    // at the top of the tick, possibly updated by accept() earlier this tick).
    // Capture the per-cycle busy flag before the body may clear next_busy_;
    // ldst_stats.busy_cycles is incremented at commit().
    busy_this_cycle_.drive(busy_.next());

    // The push slot and the drain rank as they stand at the top of the cycle.
    // The walk below may refill the drain rank; reading both here keeps the
    // ranks one cycle apart, which is exactly the pipeline shape: the entry
    // that leaves the walk spends the next cycle draining, the one after that
    // on the push face, and is pushed on the third.
    const AddrGenFIFOEntry push_now = push_slot_.next();
    const AddrGenFIFOEntry drain_now = drain_slot_.next();
    push_slot_.set_next(drain_now);
    drain_slot_.next_mut().valid = false;

    // Cross-stage push target selection. The AGU is shared between global
    // LD/ST and shared-memory SHLD/SHST -- it does the same rs1+imm address
    // math for both -- and the push target FIFO is selected by the trace flag:
    //   is_shared_load / is_shared_store -> shared_mem_fifo_
    //   is_load        / is_store        -> addr_gen_fifo_
    // The two flag families are mutually exclusive by construction (the
    // functional model sets exactly one in evt). Because the single
    // pending_entry_ holds at most one op at a time, a global and a shared op
    // can never be mid-address-generation simultaneously -- unit_busy_[LDST]
    // spacing is inherited for free across both paths.
    auto target_is_shared = [](const AddrGenFIFOEntry& e) {
        return e.trace.is_shared_load || e.trace.is_shared_store;
    };

    if (push_now.valid) {
        const bool is_shared = target_is_shared(push_now);
        RegFifo<AddrGenFIFOEntry>* target_fifo =
            is_shared ? shared_mem_fifo_ : addr_gen_fifo_;
        // Stage the push on the selected TimingModel-owned RegFifo. The push
        // is unconditional and GUARANTEED-ACCEPT: the admission gate below
        // reserved this entry's slot before its walk started and this stage
        // is the FIFO's only producer, so the queue can only have shrunk
        // since; and the writeback stall does not reach it (this unit is
        // outside the freeze domain, spec sec 4.7).
        if (target_fifo != nullptr) {
            target_fifo->stage_push(push_now);
        }
        // fifo_total_pushes_ counts GLOBAL pushes only: it is the global
        // path's term of the scheduler's per-path in-transit accounting
        // (spec sec 4.3), the twin of the RTL address FIFO's push total. The
        // shared path is accounted separately, against the shared-memory
        // unit's completion total, so a shared push must not move this
        // counter -- it would make the global gate see a phantom push and
        // admit one entry too many.
        if (!is_shared) {
            push_staged_this_cycle_.drive(true);
        }
    }

    if (busy_.next()) {
        if (walk_left_.next() == 0) {
            // ADMISSION GATE, BEFORE THE WALK. An operation presented while
            // its target FIFO has no free entry is held with its walk not yet
            // started; a walk, once started, runs to completion with no
            // backpressure. The occupancy read counts the entries standing in
            // the drain rank and the push slot, which already hold FIFO
            // entries (an entry is outstanding from its first beat push, not
            // from its meta push) -- without those terms the operation
            // accepted on its predecessor's drain cycle would be admitted one
            // entry too many.
            const bool is_shared = target_is_shared(pending_entry_.next());
            RegFifo<AddrGenFIFOEntry>* target_fifo =
                is_shared ? shared_mem_fifo_ : addr_gen_fifo_;
            const uint32_t target_depth =
                is_shared ? shared_fifo_depth_ : fifo_depth_;
            const std::size_t queued =
                target_fifo != nullptr ? target_fifo->current_size() : 0;
            const std::size_t in_push_slot =
                ((push_now.valid && target_is_shared(push_now) == is_shared) ? 1 : 0) +
                ((drain_now.valid && target_is_shared(drain_now) == is_shared) ? 1 : 0);
            if (queued + in_push_slot < target_depth) {
                walk_left_.set_next(current_addr_gen_latency());
            }
        }
        if (walk_left_.next() > 0) {
            walk_left_.next_mut()--;
            if (walk_left_.next() == 0) {
                // The last beat select has run: the entry moves to the drain
                // rank, where the add rank finishes it next cycle, and the
                // select rank is free for the next operation on that very
                // cycle (the BEATS accept cadence).
                drain_slot_.set_next(pending_entry_.next());
                pending_entry_.next_mut().valid = false;
                busy_.set_next(false);
            }
        }
    }
}

void LdStUnit::commit() {
    // NO freeze gate (spec sec 4.7): the LDST unit is outside the writeback
    // freeze domain, so its registers flip on every cycle. A frozen cycle is
    // an ordinary cycle here -- the walk advances, a finished entry pushes,
    // and the push counter follows the push. Only the accept() in evaluate()
    // is gated, and only so that a held presentation is consumed once.

    // Both per-cycle flags are consumed and cleared at commit() so a commit()
    // not preceded by an evaluate() never re-counts a stale flag.
    if (busy_this_cycle_.value()) {
        stats_.ldst_stats.busy_cycles++;
    }
    if (accepted_this_cycle_.value()) {
        stats_.ldst_stats.instructions++;
    }
    busy_this_cycle_.reset();
    accepted_this_cycle_.reset();

    // The push lands at the cross-stage FIFO commit pass (TimingModel-owned,
    // ungated, sequenced after this commit). Advance the global push counter
    // in lockstep with the push intent -- push_staged_this_cycle_ was driven
    // iff the cross-stage commit pass will apply a GLOBAL push to the queue.
    // The scheduler's global FIFO-occupancy gate reads
    // current_fifo_total_pushes() on the next tick (back-to-front sweep:
    // scheduler.evaluate is sequenced after this commit).
    //
    // fifo_total_pushes_ is Reg<uint32_t>. Stage the increment via
    // set_next() / next() (intra-stage staged self-read — commit() is the
    // sole producer). The staged value is latched by commit_all() below,
    // atomically with this stage's other Regs.
    if (push_staged_this_cycle_.value()) {
        fifo_total_pushes_.set_next(fifo_total_pushes_.next() + 1);
    }
    push_staged_this_cycle_.reset();

    commit_all();
}

void LdStUnit::reset() {
    // reset_all() clears fifo_total_pushes_ in lockstep with the other
    // enrolled Regs. The panic-flush-cascade contract holds — both halves
    // (current_ and next_) clear to 0, matching WarpScheduler::reset()'s
    // ldst_issued_total_ clear, so the (issued - pushed) difference restarts
    // at zero.
    reset_all();
    // The cross-stage addr-gen FIFO is owned by TimingModel and reset by
    // TimingModel; do not clear it here.
    busy_this_cycle_.reset();
    accepted_this_cycle_.reset();
    push_staged_this_cycle_.reset();
    frozen_this_cycle_.reset();
}

bool LdStUnit::current_has_result() const {
    // LD/ST unit doesn't produce results through writeback buffer directly.
    // Load results come from cache/MSHR fill path (the LoadGatherBufferFile,
    // which is the separate writeback arbiter source). LdStUnit is not
    // registered with the arbiter.
    return false;
}

WritebackEntry LdStUnit::consume_result() {
    return WritebackEntry{};  // Never called
}

} // namespace gpu_sim
