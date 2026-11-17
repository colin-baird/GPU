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
    // The walk is armed by the admission gate in evaluate(), not here. A
    // predecessor in its drain cycle has already left the select rank.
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
    accepted_this_cycle_.drive(true);
}

void LdStUnit::evaluate() {
    // The operand collector holds its output under the stall, so a
    // presentation is taken on the one cycle of the hold the stall is low.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    // REGISTERED opcoll->unit edge, pulled. An ungated accept would re-run on
    // every held cycle and restart the walk it had already started.
    if (opcoll_ != nullptr && !frozen_this_cycle_.value()) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::LDST) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // Sampled before the walk below may clear busy_.
    busy_this_cycle_.drive(busy_.next());

    // The ranks as they stand at the top of the cycle: an entry leaving the
    // walk drains next cycle, stands on the push face the one after, and is
    // pushed on the third.
    const AddrGenFIFOEntry push_now = push_slot_.next();
    const AddrGenFIFOEntry drain_now = drain_slot_.next();
    push_slot_.set_next(drain_now);
    drain_slot_.next_mut().valid = false;

    // SHLD/SHST push to shared_mem_fifo_, LD/ST to addr_gen_fifo_; the
    // functional model sets exactly one flag family.
    auto target_is_shared = [](const AddrGenFIFOEntry& e) {
        return e.trace.is_shared_load || e.trace.is_shared_store;
    };

    if (push_now.valid) {
        const bool is_shared = target_is_shared(push_now);
        RegFifo<AddrGenFIFOEntry>* target_fifo =
            is_shared ? shared_mem_fifo_ : addr_gen_fifo_;
        // Guaranteed-accept: the admission gate reserved the slot before the
        // walk, and this stage is the FIFO's only producer.
        if (target_fifo != nullptr) {
            target_fifo->stage_push(push_now);
        }
        // A shared push must not move the global push total (§4.3): the
        // global gate would admit one entry too many.
        if (!is_shared) {
            push_staged_this_cycle_.drive(true);
        }
    }

    if (busy_.next()) {
        if (walk_left_.next() == 0) {
            // The admission gate (§5.1). The drain and push ranks already hold
            // FIFO entries; without them the operation accepted on its
            // predecessor's drain cycle would be admitted one entry too many.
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
                // The last select has run; the select rank is free next cycle.
                drain_slot_.set_next(pending_entry_.next());
                pending_entry_.next_mut().valid = false;
                busy_.set_next(false);
            }
        }
    }
}

void LdStUnit::commit() {
    // No freeze gate (§4.7): the unit is outside the freeze domain.
    if (busy_this_cycle_.value()) {
        stats_.ldst_stats.busy_cycles++;
    }
    if (accepted_this_cycle_.value()) {
        stats_.ldst_stats.instructions++;
    }
    busy_this_cycle_.reset();
    accepted_this_cycle_.reset();

    // The push itself lands at TimingModel's cross-stage commit pass, this
    // same cycle.
    if (push_staged_this_cycle_.value()) {
        fifo_total_pushes_.set_next(fifo_total_pushes_.next() + 1);
    }
    push_staged_this_cycle_.reset();

    commit_all();
}

void LdStUnit::reset() {
    // Clears fifo_total_pushes_ alongside WarpScheduler::reset()'s issued
    // total, so their difference restarts at zero.
    reset_all();
    busy_this_cycle_.reset();
    accepted_this_cycle_.reset();
    push_staged_this_cycle_.reset();
    frozen_this_cycle_.reset();
}

bool LdStUnit::current_has_result() const {
    // Load results reach the arbiter from LoadGatherBufferFile.
    return false;
}

WritebackEntry LdStUnit::consume_result() {
    return WritebackEntry{};  // Never called
}

} // namespace gpu_sim
