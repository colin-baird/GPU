#include "gpu_sim/timing/writeback_arbiter.h"

#include "gpu_sim/timing/issue_boundary_trace.h"

#include <cassert>

namespace gpu_sim {

WritebackArbiter::WritebackArbiter(Scoreboard& scoreboard, Stats& stats)
    : scoreboard_(scoreboard), stats_(stats) {
    // Enroll the two stall ranks alongside the entry_ Reg. The arbiter's
    // commit is ungated, so both capture the freeze history regardless of
    // whether the domain froze this cycle — which is what lets the whole
    // domain consume writeback_stalled_ one cycle later with no lockstep
    // dependency on any consumer.
    register_state(&entry_, &writeback_stalled_, &was_frozen_last_cycle_);
}

void WritebackArbiter::add_source(ExecutionUnit* unit) {
    sources_.push_back(unit);
}

namespace {
// The variable-latency sources (get_type()==LDST) are the
// LoadGatherBufferFile and the SharedMemoryUnit — both register here as
// LDST and are picked between by deterministic first-registered-wins;
// the loser HOLDs and retires the next cycle without contention. Every other
// source — ALU/MULTIPLY/SFU AND the DivideUnit — is a reserved-slot
// writeback on the scheduler's binding bitmap. count_fixed_with_result()
// / first_fixed_with_result() scan the reserved-slot set EXCLUDING the
// divide (the divide's "reserved fixed writeback" is detected separately
// via current_writeback_due()), so the at-most-one-fixed invariant the
// bitmap guarantees still holds and the divide's bitmap slot is asserted
// distinct from any fixed unit's.
bool is_ldst(const ExecutionUnit* src) {
    return src->get_type() == ExecUnit::LDST;
}
bool is_divide(const ExecutionUnit* src) {
    return src->get_type() == ExecUnit::DIVIDE;
}
} // namespace

uint32_t WritebackArbiter::count_fixed_with_result() const {
    uint32_t count = 0;
    for (const auto* source : sources_) {
        if (!is_ldst(source) && !is_divide(source) && source->current_has_result()) {
            count++;
        }
    }
    return count;
}

ExecutionUnit* WritebackArbiter::first_fixed_with_result() const {
    for (auto* source : sources_) {
        if (!is_ldst(source) && !is_divide(source) && source->current_has_result()) {
            return source;
        }
    }
    return nullptr;
}

void WritebackArbiter::evaluate() {
    // REGISTERED unit->arbiter edge + fixed-priority arbitration + the
    // registered-backward writeback stall. Sources are read through
    // current_has_result() / current_writeback_due() (committed
    // end-of-last-cycle state, resolved to the SELECTED face by the fixed
    // units themselves); consume_result() is a pure read (the divide and
    // gather buffers stage their pop/release via a backward wire). The stall
    // equation below is computed here and REGISTERED — the freeze lands on the
    // following cycle — so the arbiter's sweep position is no longer what
    // makes the stall readable; see next_busy() and the boundary-trace window
    // for the two reasons it still runs first.
    // The scoreboard clear rides the REGISTERED commit pulse (spec sec 4.7,
    // sec 8): the port winner of LAST cycle stands in entry_.current() -- the
    // committed decision, the hardware's cmt_* face -- and the scoreboard
    // latches its clear at THIS cycle's edge, so the issue stage's evaluation
    // sees the register free two cycles after the grant. The x0 rule is the
    // scoreboard's: a dest of 0 is never pending and clears nothing.
    if (const auto& committed = entry_.current();
        committed.has_value() && committed->dest_reg != 0) {
        scoreboard_.clear_pending(committed->warp_id, committed->dest_reg);
    }
    entry_.set_next(std::nullopt);
    // Top-of-evaluate reset convention for the wires.
    writeback_stall_event_.reset();
    busy_.reset();

    // ISSUE/WRITEBACK boundary capture: the arbiter owns the shared writer's
    // per-cycle window (schema sec 4.8). Opened here at sweep position #1 so
    // every producer -- this stage's own WB/WB_STALL records below and the
    // OperandCollector's ISSUE record at its commit -- stages into the same
    // real cycle; flushed by this stage's ungated commit().
    if (boundary_trace_ != nullptr) {
        const uint64_t now = sim_cycle_ != nullptr ? *sim_cycle_ : 0;
        boundary_trace_->begin(now);
        boundary_trace_->begin_cycle(now);
    }

    // ---- GPRF port classification -------------------------------------------
    // Two LDST-typed sources can present GPRF-destined results: the
    // LoadGatherBufferFile (global-memory loads) and the SharedMemoryUnit
    // (SHLD). When both present, a deterministic single-winner pick keeps the
    // GPRF port single-source-per-cycle: the FIRST registered LDST source wins
    // (the global gather buffer, registered before the SharedMemoryUnit in
    // TimingModel); the loser HOLDS (consume_result() is a pure read) and
    // retires next cycle. There is no separate accumulator port: TENSOR
    // never registers as a source at all (spec sec 4.6.1, 4.7), so every
    // LDST-typed result presenting here is GPRF-destined.
    ExecutionUnit* ldst = nullptr;
    ExecutionUnit* divide = nullptr;
    for (auto* source : sources_) {
        if (is_ldst(source)) {
            if (source->current_has_result() && ldst == nullptr) {
                ldst = source;
            }
        } else if (is_divide(source)) {
            divide = source;  // captured regardless; due-ness checked below
        }
    }
    // The single ready fixed-latency unit (ALU/MUL/SFU) on its selected
    // writeback face, or nullptr.
    ExecutionUnit* fixed = first_fixed_with_result();
    // A buffered divide result whose reserved slot is THIS cycle (it MUST
    // drain).
    const bool div_due =
        divide != nullptr && divide->current_writeback_due();
    // A buffered-but-not-yet-due divide result (eligible for opportunistic
    // drain into an idle port, but not a loser if it doesn't get one).
    const bool div_front =
        divide != nullptr && divide->current_has_result();

    // The scheduler's binding writeback bitmap (§4.3) guarantees at most one
    // DUE writeback (a fixed unit OR a due divide) matures per LOGICAL cycle —
    // the divide reserves its own distinct bitmap slot at issue +
    // kIssueToWritebackOffset[DIVIDE]. Assert both, on the SELECTED set:
    //   - at most one fixed face is valid, always. While frozen only the skid
    //     ranks are visible (at most one carries the preempted entry) and a
    //     fresh maturation sits invisible in the result rank until the thaw.
    //   - a fixed face beside a due divide is legal ONLY while frozen: a
    //     fixed entry held in a skid rank alongside a divide that came due
    //     during the lag cycle. The lattice resolves it with no new rule —
    //     fixed first, then the divide on the next port-free cycle, whose
    //     result rank is empty because that cycle is the divide's own logical
    //     slot (spec §4.7).
    assert(count_fixed_with_result() <= 1 &&
           "scheduler bitmap must prevent fixed-vs-fixed writeback contention");
    assert((!(fixed != nullptr && div_due) || writeback_stalled_.current()) &&
           "fixed-vs-due-divide coincidence is legal only on a frozen cycle");

    // GPRF priority lattice (spec sec 4.3/4.7):
    //   1. load present -> load wins; if a DUE writeback (fixed or div_due) also
    //      wanted the port, raise the stall equation (the displaced due
    //      writeback moves to the producing unit's skid rank on this same edge
    //      and is presented from there while the registered freeze is high). A
    //      merely-buffered NOT-due div_front is not a loser.
    //   2. else fixed (no load) -> fixed wins.
    //   3. else div_due (no load, no fixed) -> divide wins; reserved drain.
    //   4. else div_front (port idle) -> divide wins; opportunistic early drain.
    //   5. else idle.
    // The port itself is OUTSIDE the freeze domain (spec §4.7): tiers 2-4 grant
    // on a frozen cycle exactly as on any other, which is the whole point of
    // the skid rank — the entry a load preempted is drained from it on the
    // first cycle the LDST source releases the port, frozen or not. Draining is
    // the arbiter's work, not the domain's, and the frozen members simply do
    // not observe the cycle.
    ExecutionUnit* winner = nullptr;
    bool reserved_divide_drain = false;
    bool opportunistic_divide_drain = false;
    if (ldst != nullptr) {
        winner = ldst;
        if (fixed != nullptr || div_due) {
            // The stall EQUATION: a load preempting a due fixed writeback (a
            // fixed unit OR a due divide, which counts as a reserved fixed
            // writeback). It is registered into writeback_stalled_ below, so
            // the domain freezes on the NEXT cycle.
            writeback_stall_event_.drive(true);
            stats_.fixed_writeback_preempted_cycles++;
        }
    } else if (fixed != nullptr) {
        winner = fixed;
    } else if (div_due) {
        winner = divide;
        reserved_divide_drain = true;
    } else if (div_front) {
        winner = divide;
        opportunistic_divide_drain = true;
    }
    // else: idle writeback cycle.

    if (winner != nullptr) {
        WritebackEntry entry = winner->consume_result();
        // The grant registers into entry_; its scoreboard clear is applied
        // from the committed rank at the top of next cycle's evaluate().
        entry_.set_next(entry);
        // Attribute an LDST-over-due preemption to the scratchpad path when
        // the winning LDST-typed source was the SharedMemoryUnit (spec sec
        // 4.7 / 5.7): the shared-memory completion presents at its natural
        // completion and preempts exactly as the gather buffer does.
        if (writeback_stall_event_.value() && entry.from_scratchpad) {
            stats_.smem_writeback_preempt_cycles++;
        }
        // Drive the busy_ Wire when a winner was picked.
        busy_.drive(true);
        if (reserved_divide_drain) {
            stats_.divide_reserved_drain_count++;
        } else if (opportunistic_divide_drain) {
            stats_.divide_opportunistic_drain_count++;
        }
        // WB boundary record (schema sec 4.8): the port winner, its
        // registration index (the replay DUT's client-port map), and the
        // priority tier that won.
        if (boundary_trace_ != nullptr) {
            uint32_t src_idx = 0;
            bool src_found = false;
            for (uint32_t i = 0; i < sources_.size(); ++i) {
                if (sources_[i] == winner) {
                    src_idx = i;
                    src_found = true;
                    break;
                }
            }
            // A winner outside sources_ is a wiring error; recording index 0
            // would name the ALU plausibly-but-wrongly, against the stream's
            // no-silent-plausible-answer policy.
            assert(src_found);
            (void)src_found;
            IssueBoundaryTraceWriter::WbTier tier =
                IssueBoundaryTraceWriter::WbTier::FIXED;
            if (winner == ldst) {
                tier = IssueBoundaryTraceWriter::WbTier::LDST;
            } else if (reserved_divide_drain) {
                tier = IssueBoundaryTraceWriter::WbTier::DIV_DUE;
            } else if (opportunistic_divide_drain) {
                tier = IssueBoundaryTraceWriter::WbTier::DIV_OPP;
            }
            boundary_trace_->stage_wb(src_idx, winner->get_type(), tier,
                                      entry.warp_id, entry.dest_reg,
                                      entry.active_mask);
        }
    }

    // Register the stall equation. The arbiter's commit is ungated, so this
    // latches every cycle; PulseReg's silence-latches-false semantics
    // de-assert it on any cycle the equation did not fire.
    if (writeback_stall_event_.value()) {
        writeback_stalled_.set_next(true);
    }

    // WB_STALL boundary record: the one front-end freeze source, recorded on
    // the FROZEN real cycle -- the cycle on which no ISSUE can land -- not on
    // the arbitration cycle that raised the equation (schema sec 4.8). That
    // matches the tensor/copy STALL records and the replay harness's pin. The
    // arbitration event itself is exported as the
    // fixed_writeback_preempted_cycles counter. This stream runs on real
    // cycles precisely because the port does not freeze with the front end.
    if (writeback_stalled_.current()) {
        stats_.writeback_frozen_cycles++;
        if (boundary_trace_ != nullptr) {
            boundary_trace_->stage_wb_stall();
        }
    }

    // Capture this cycle's freeze for next cycle's
    // current_was_frozen_last_cycle() read (the dedup rank, one register
    // behind). Ungated commit, so this flip happens unconditionally.
    was_frozen_last_cycle_.set_next(writeback_stalled_.current());
}

void WritebackArbiter::commit() {
    // Latch the staged "about-to-commit" slot via the Reg<T> flip.
    commit_all();
    // Flush the shared ISSUE/WRITEBACK capture window (opened in evaluate).
    // This commit is ungated, so the flush is once per real cycle
    // unconditionally; the OperandCollector's freeze-gated commit has already
    // run (it is sequenced earlier in the commit sweep), so its ISSUE record
    // -- if this cycle produced one -- is staged by now. That sequencing is
    // for the capture window only: no freeze-domain member reads this
    // arbiter's committed state inside its own commit().
    if (boundary_trace_ != nullptr) {
        boundary_trace_->commit_cycle();
    }
}

bool WritebackArbiter::next_busy() const {
    // COMBINATIONAL backward. Composes a Wire-backed term (the arbiter's
    // own this-cycle work) with committed-state reads (sources with results
    // waiting). The two terms are not redundant: the arbiter runs
    // sweep-position #1, so a source's current_has_result() AFTER COMMIT can
    // be true for a result the source produced THIS cycle that the arbiter
    // could not consume until next tick. pipeline_drained() must see that
    // pending work, hence the composition.
    if (busy_.value()) return true;
    for (const auto* source : sources_) {
        if (source->current_has_result()) return true;
    }
    return false;
}

uint32_t WritebackArbiter::ready_source_count() const {
    uint32_t count = 0;
    for (const auto* source : sources_) {
        if (source->current_has_result()) {
            count++;
        }
    }
    return count;
}

void WritebackArbiter::reset() {
    reset_all();
    writeback_stall_event_.reset();
    busy_.reset();
}

void WritebackArbiter::flush() {
    reset();
}

} // namespace gpu_sim
