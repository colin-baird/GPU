#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

namespace gpu_sim {

LdStUnit::LdStUnit(uint32_t num_ldst_units, uint32_t fifo_depth,
                   uint32_t shared_fifo_depth, Stats& stats)
    : num_ldst_units_(num_ldst_units), fifo_depth_(fifo_depth),
      shared_fifo_depth_(shared_fifo_depth), stats_(stats) {
    register_state(&busy_, &walk_left_, &pending_entry_, &push_slot_,
                   &fifo_total_pushes_);
}

void LdStUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // Writes only into the staged slot. The walk is not armed here: the
    // admission gate below runs first, and only a passing gate starts the
    // BEATS + LSU_AGEN_DRAIN_CYCLES countdown.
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
    // cycle (spec sec 4.7). Both the push gate below and commit() read this
    // sample, so the two can never disagree and neither depends on the
    // arbiter's sweep position.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    // REGISTERED opcoll->unit edge via the pull model. Read opcoll's
    // committed output and self-select by target_unit.
    if (opcoll_ != nullptr) {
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

    // The push slot as it stands at the top of the cycle. The walk below may
    // refill it; reading it here keeps the two events one cycle apart, which
    // is exactly the pipeline shape (the entry the drain cycle completes is
    // pushed on the following cycle).
    const AddrGenFIFOEntry push_now = push_slot_.next();
    const bool frozen = frozen_this_cycle_.value();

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

    bool push_consumed = false;
    if (push_now.valid) {
        const bool is_shared = target_is_shared(push_now);
        RegFifo<AddrGenFIFOEntry>* target_fifo =
            is_shared ? shared_mem_fifo_ : addr_gen_fifo_;
        // Stage the push on the selected TimingModel-owned RegFifo
        // conditioned on the freeze -- the literal simulator translation of the
        // RTL `wr_en && !wb_stall_q` AND-gate. On a frozen cycle stage_push is
        // skipped, this stage's commit_all() also early-returns, and the
        // producer's pipeline registers (busy_/walk_left_/pending_entry_/
        // push_slot_) hold; the next-cycle evaluate() re-stages the push
        // identically. The push itself is GUARANTEED-ACCEPT otherwise: the
        // admission gate below reserved this entry's slot before its walk
        // started and this stage is the FIFO's only producer, so the queue can
        // only have shrunk since.
        if (!frozen) {
            if (target_fifo != nullptr) {
                target_fifo->stage_push(push_now);
            }
            // push_staged_this_cycle_ counts pushes onto EITHER FIFO --
            // fifo_total_pushes_ is the combined monotonic push count the
            // scheduler's LDST FIFO-occupancy gate reads to derive the
            // in-transit population (issued - pushed). Combined accounting
            // keeps the gate conservative for both FIFOs (the scheduler
            // decides per-FIFO depth gating using the per-FIFO size accessors
            // separately).
            push_staged_this_cycle_.drive(true);
            push_consumed = true;
        }
    }

    if (busy_.next()) {
        if (walk_left_.next() == 0) {
            // ADMISSION GATE, BEFORE THE WALK. An operation presented while
            // its target FIFO has no free entry is held with its walk not yet
            // started; a walk, once started, runs to completion with no
            // backpressure. The occupancy read counts the entry standing in
            // the push slot, which already holds a FIFO entry (an entry is
            // outstanding from its first beat push, not from its meta push) --
            // without that term the operation accepted on the cycle its
            // predecessor's meta lands would be admitted one entry too many.
            const bool is_shared = target_is_shared(pending_entry_.next());
            RegFifo<AddrGenFIFOEntry>* target_fifo =
                is_shared ? shared_mem_fifo_ : addr_gen_fifo_;
            const uint32_t target_depth =
                is_shared ? shared_fifo_depth_ : fifo_depth_;
            const std::size_t queued =
                target_fifo != nullptr ? target_fifo->current_size() : 0;
            const std::size_t in_push_slot =
                (push_now.valid && target_is_shared(push_now) == is_shared) ? 1
                                                                            : 0;
            if (queued + in_push_slot < target_depth) {
                walk_left_.set_next(current_addr_gen_latency());
            }
        }
        if (walk_left_.next() > 0) {
            walk_left_.next_mut()--;
            if (walk_left_.next() == 0) {
                // The drain cycle has ended: the final beat record and the
                // entry's meta stand on the push face, and the unit is free
                // for the next operation on the very next cycle.
                push_slot_.set_next(pending_entry_.next());
                pending_entry_.next_mut().valid = false;
                busy_.set_next(false);
                return;
            }
        }
    }
    if (push_consumed) {
        push_slot_.next_mut().valid = false;
    }
}

void LdStUnit::commit() {
    // Freeze self-gate, reading the sample evaluate() took at the top of this
    // same tick. LdStUnit is one of the issue/execute units that hold on a
    // frozen cycle: no commit_all() flip, no fifo_total_pushes_
    // staged-increment, so the next tick's seed_next()+evaluate() re-stages the
    // push identically. Coalescing (ungated) may still pop from the cross-stage
    // FIFO this cycle via the TimingModel-owned commit pass, which simply
    // shrinks it; the held push lands on the resumed cycle. Note that
    // push_staged_this_cycle_ is gated at evaluate() on the same sample, so on
    // a frozen cycle this wire is naturally de-asserted (the producer never
    // staged the push).
    if (frozen_this_cycle_.value()) {
        return;
    }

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
    // ungated, sequenced after this commit). Advance the monotonic push
    // counter in lockstep with the push intent — the gating ensures
    // push_staged_this_cycle_ was driven iff the cross-stage commit pass
    // will apply the push to the queue. The scheduler's LDST FIFO-occupancy
    // gate reads current_fifo_total_pushes() on the next tick (back-to-front
    // sweep: scheduler.evaluate is sequenced after this commit).
    //
    // fifo_total_pushes_ is Reg<uint32_t>. Stage the increment via
    // set_next() / next() (intra-stage staged self-read — commit() is the
    // sole producer). The staged value is latched by commit_all() below,
    // atomically with this stage's other Regs. The Wire-gated conditional
    // and the writeback-stall early-return above together preserve the
    // commit-time-increment gating.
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
