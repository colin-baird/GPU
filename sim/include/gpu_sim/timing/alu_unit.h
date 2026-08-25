#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/branch_predictor.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <optional>

namespace gpu_sim {

class WritebackArbiter;

// The ALU is a FOUR-STAGE, fully pipelined unit (spec sec 4.6; the RTL
// shape): EX0 (face decode + the broadcast rank), EX1 (lane compute — every
// result candidate and every raw compare), EX2 (select + reduce), EX3
// (resolve + the result buffer). The model carries the accepted input down a
// three-deep register pipe (ex0_* -> ex1_* -> ex2_*) and runs the resolution
// / writeback logic on the op that has reached EX3 — so a result reaches the
// arbiter at issue + 6 (kIssueToWritebackOffset[ALU]), the redirect asserts
// three cycles after the op's dispatch-face cycle, and the branch shadow
// spans the five registered issue->resolve edges. Throughput is unchanged:
// one op may enter every cycle, four in flight.
class ALUUnit : public ExecutionUnit, public RegisteredStage {
public:
    explicit ALUUnit(Stats& stats) : stats_(stats) {
        register_state(&result_buffer_, &skid_buffer_, &ex0_valid_, &ex0_input_,
                       &ex0_cycle_, &ex1_valid_, &ex1_input_, &ex1_cycle_,
                       &ex2_valid_, &ex2_input_, &ex2_cycle_);
    }

    bool current_busy() const override {
        return result_buffer_.current().valid || skid_buffer_.current().valid ||
               ex0_valid_.current() || ex1_valid_.current() ||
               ex2_valid_.current();
    }

    // Nullptr-tolerant back-pointers. The ALU pulls opcoll's committed output
    // in evaluate() (REGISTERED opcoll->unit edge) and samples the arbiter's
    // REGISTERED writeback stall at the top of evaluate(). Wired by
    // TimingModel; null in unit tests that exercise the ALU in isolation (then
    // accept() is driven directly and the unit never freezes).
    void set_operand_collector(class OperandCollector* opcoll) {
        opcoll_ = opcoll;
    }
    void set_writeback_arbiter(class WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }
    // The pull model's accept() needs the current simulation cycle. The unit
    // reads it through this pointer into TimingModel::cycle_. Null in unit
    // tests, which call accept(input, cycle) directly with an explicit cycle.
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

    // The pipe slots are re-staged by evaluate() every tick (ex0 from the
    // accept wire, ex1 from ex0's committed value, ex2 from ex1's), so there
    // is nothing to re-establish in seed_next(); a stalled cycle's skipped
    // commit leaves the committed slots for the identical re-evaluation.
    void seed_next() override {}
    void evaluate() override;
    void commit() override;
    void reset() override;
    bool current_has_result() const override;
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::ALU; }

    // Branch resolution happens in the ALU's own evaluate() — on the op in
    // EX3 — it updates the branch predictor, and on misprediction asserts
    // the combinational-backward redirect (next_redirect_); on a correct
    // prediction it clears the branch-shadow tracker's in-flight bit. Wired
    // by TimingModel after construction (nullptr-tolerant for unit tests in
    // isolation).
    void set_branch_tracker(BranchShadowTracker* tracker) {
        branch_tracker_ = tracker;
    }
    void set_branch_predictor(BranchPredictor* predictor) {
        branch_predictor_ = predictor;
    }

    // COMBINATIONAL-backward redirect signal. evaluate() resets
    // next_redirect_ at its top, then asserts it on a mispredicted branch
    // reaching EX3 (gated by the arbiter's `current_was_frozen_last_cycle()`
    // so it fires exactly once, on the FIRST cycle the op is presented,
    // across a multi-cycle writeback freeze).
    // FetchStage and DecodeStage read next_redirect() at the top of their
    // own evaluate() — the back-to-front sweep runs the ALU before the
    // frontend, so the read sees this tick's fresh transient. The redirect
    // is a backward control signal (Principle 6): there is no current_* slot
    // and no commit() flip. The underlying storage is a Wire<RedirectRequest>;
    // this accessor is a one-line forwarder to wire_.value().
    const RedirectRequest& next_redirect() const {
        return next_redirect_.value();
    }

    // Test hook: explicit override of the redirect signal, used by tests that
    // drive ALUUnit in isolation. evaluate() reads this directly into the
    // transient next_redirect_ at its top (before branch resolution); a real
    // resolved branch in the same evaluate() may overwrite it.
    void set_redirect_request_override(bool valid, uint32_t warp_id,
                                       uint32_t target_pc) {
        RedirectRequest req;
        req.valid = valid;
        req.warp_id = warp_id;
        req.target_pc = target_pc;
        redirect_override_ = req;
    }
    void clear_redirect_request_override() {
        redirect_override_.reset();
    }

    // Shared misprediction check. A branch is mispredicted when the predicted
    // next-PC differs from the resolved actual next-PC. Public + static so the
    // trace path (branch_redirect event emission) can reuse it without an ALU
    // instance.
    static bool branch_mispredicted(const DispatchInput& input);

    void accept(const DispatchInput& input, uint64_t cycle);
    bool busy() const {
        return ex0_valid_.current() || ex1_valid_.current() ||
               ex2_valid_.current();
    }
    // The op resolving in EX3 this cycle (else the deepest occupant behind
    // it): the "executing" op the warp trace reports. With four ops in flight
    // the trace path also reads the EX2 and EX1 occupants so every registered
    // occupant gets EXECUTE_ALU state.
    std::optional<uint32_t> active_warp() const {
        if (ex2_valid_.current()) return ex2_input_.current().warp_id;
        if (ex1_valid_.current()) return ex1_input_.current().warp_id;
        if (ex0_valid_.current()) return ex0_input_.current().warp_id;
        return std::nullopt;
    }
    // The EX3 occupant (resolving this cycle), post-commit view.
    const DispatchInput* pending_input() const {
        return ex2_valid_.current() ? &ex2_input_.current() : nullptr;
    }
    // The EX2 occupant (one stage behind resolve), post-commit view.
    const DispatchInput* current_ex2_input() const {
        return ex1_valid_.current() ? &ex1_input_.current() : nullptr;
    }
    // The EX1 occupant (two stages behind resolve), post-commit view.
    const DispatchInput* current_ex1_input() const {
        return ex0_valid_.current() ? &ex0_input_.current() : nullptr;
    }
    const WritebackEntry* result_entry() const {
        // The result buffer is a plain double-buffered pipeline register. The
        // trace path runs after commit(), so it reads the committed slot.
        return result_buffer_.current().valid ? &result_buffer_.current() : nullptr;
    }

private:
    // The SELECTED writeback face this cycle (spec sec 4.7): the skid rank
    // while the arbiter's REGISTERED writeback stall is high, the result rank
    // while it is low. Defined in the .cpp, which has the arbiter's complete
    // type. With no arbiter wired (isolated unit tests) the result rank is
    // always selected.
    const WritebackEntry& selected_face() const;

    Stats& stats_;
    // The ALU's pipeline registers. ex0_* holds the op accepted last cycle
    // (its EX1 stage runs this cycle); ex1_* holds the op one further along
    // (its EX2 stage runs this cycle); ex2_* holds the op at the head of the
    // pipe (its EX3 resolve runs this cycle); result_buffer_ presents EX3's
    // output to the arbiter one cycle later. accept() / evaluate() /
    // consume_result() write only the staged slots via set_next() /
    // next_mut(); commit() latches. External readers (writeback arbiter,
    // scheduler, panic drain, snapshot) see the committed slots.
    Reg<WritebackEntry> result_buffer_;
    // The SKID rank behind result_buffer_ (spec sec 4.7). evaluate() stages it
    // from result_buffer_'s committed value UNCONDITIONALLY, so on every
    // unfrozen edge it captures exactly what result_buffer_'s overwrite would
    // otherwise have discarded — including an invalid entry, which is what
    // keeps a stale copy from ever being presented. The arbiter selects
    // between the two faces on the registered writeback stall (see
    // current_has_result() / consume_result()); the freeze-gated commit()
    // holds this rank exactly as it holds result_buffer_.
    Reg<WritebackEntry> skid_buffer_;
    Reg<bool> ex0_valid_;
    Reg<DispatchInput> ex0_input_;
    Reg<uint64_t> ex0_cycle_;
    Reg<bool> ex1_valid_;
    Reg<DispatchInput> ex1_input_;
    Reg<uint64_t> ex1_cycle_;
    Reg<bool> ex2_valid_;
    Reg<DispatchInput> ex2_input_;
    Reg<uint64_t> ex2_cycle_;
    // Single-tick accept latch. accept() drives it (and stages the ex0
    // payload); evaluate() reads it into ex0_valid_'s staged slot, so a tick
    // with no accept correctly stages ex0 empty. Wire<T> encodes the
    // intra-tick semantics.
    Wire<bool> accepted_this_tick_;

    // Per-cycle scratch flag. evaluate() drives it; commit() reads .value()
    // to relocate alu_stats increments out of evaluate (so a frozen
    // re-evaluated cycle does not double-count).
    Wire<bool> processed_this_cycle_;

    // This cycle's sample of the arbiter's REGISTERED writeback stall, taken
    // ONCE at the top of evaluate(). Both the evaluate-time gating (the JOIN
    // drain advance) and the commit() self-gate read this sample rather than
    // the arbiter, so neither phase's answer depends on where the arbiter sits
    // in the sweep.
    Wire<bool> frozen_this_cycle_;

    // COMBINATIONAL-backward redirect signal. Single transient slot, reset
    // at the top of evaluate() and asserted on a mispredicted branch the
    // same cycle; there is no current_* twin and no commit() flip.
    // FetchStage / DecodeStage read it via next_redirect() at the top of
    // their own evaluate() (back-to-front sweep: ALU runs first).
    // drive()/reset() in evaluate(); reset() also fires from reset(). Not
    // enrolled via register_state (Wire is not a RegBase).
    Wire<RedirectRequest> next_redirect_;
    // Test-only override; when set, evaluate() reads it into next_redirect_.
    std::optional<RedirectRequest> redirect_override_;  // test-only-override

    // JOIN multi-merge iterative drain (spec sec 2.6 / 4.2). A JOIN_MERGE that
    // drains N parked-group stack entries models N sequential pops of the
    // RAM-backed per-warp reconvergence stack, so the ALU holds the resolve for
    // N-1 extra cycles: join_merges is counted (and, for N>=2, the shadow-clear
    // is DEFERRED) on the first resolve cycle, then join_drain_remaining_ counts
    // down one entry per cycle and note_resolved_correctly() clears the shadow
    // on the final pop. N<=1 (every non-ragged merge) arms nothing and is
    // bit-identical to the pre-drain single-cycle merge.
    //
    // These two Regs are NOT enrolled in register_state (so commit_all() does
    // not touch them) and are committed UNCONDITIONALLY by commit(), ahead of
    // its freeze self-gate. That is deliberate: the drain's ADVANCE is
    // separately gated on frozen_this_cycle_ inside evaluate() (so it freezes
    // in lockstep with the rest of the pipeline), while committing the Reg
    // unconditionally is what lets the first-cycle arm SURVIVE a freeze that
    // coincides with the JOIN's resolve cycle -- a freeze-gated commit_all()
    // would drop the staged arm and hang the warp. evaluate() re-derives next_
    // from current_ every cycle, so no seed_next() is required.
    Reg<uint32_t> join_drain_remaining_{0};  // timing-naming-allow: committed unconditionally by commit() (see member comment), deliberately NOT enrolled in register_state so the freeze-gated commit_all() cannot drop the first-cycle drain arm
    Reg<uint32_t> join_drain_warp_{0};  // timing-naming-allow: companion to join_drain_remaining_; unconditional commit, see member comment

    // Once-per-branch dedup for the side-effects above reads
    // `wb_arbiter_->current_was_frozen_last_cycle()` — a REGISTERED backward
    // edge from the arbiter that captures "the edge that ended the previous
    // cycle was frozen," which (by the freeze-gates-opcoll-and-scheduler-commit
    // construction) exactly identifies a repeat-evaluation of an opcoll-held
    // op. It is one rank behind the freeze the unit itself consumes, so the
    // side-effects fire on the first cycle the op is presented.

    // Wired post-construction; nullptr-tolerant for unit tests in isolation.
    BranchShadowTracker* branch_tracker_ = nullptr;  // back-pointer
    BranchPredictor* branch_predictor_ = nullptr;    // back-pointer
    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
