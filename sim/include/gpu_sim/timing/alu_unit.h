#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/branch_predictor.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <array>
#include <optional>

namespace gpu_sim {

class WritebackArbiter;

// Four-stage, fully pipelined ALU (spec §4.6), mirroring rtl/core/alu_unit.sv: EX0 face
// decode, EX1 lane compute, EX2 select and reduce, EX3 resolve and result buffer. The accepted
// input rides ex0_* -> ex1_* -> ex2_* and resolves from ex2_* (EX3), so a result reaches the
// arbiter kIssueToWritebackOffset[ALU] cycles after evaluation; one op may enter per cycle.
// The ALU resolves branches and JOINs (spec §2.6, §4.2): it updates the predictor, drives the
// combinational redirect and clears the branch shadow. Those effects fire once per op, on its
// first presentation: a re-evaluation under a writeback freeze is recognized by the arbiter's
// registered current_was_frozen_last_cycle(). Peer pointers are null in unit tests, where the
// unit never freezes.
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

    void set_operand_collector(class OperandCollector* opcoll) {
        opcoll_ = opcoll;
    }
    void set_writeback_arbiter(class WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }
    // The simulation cycle accept() stamps into issue_cycle.
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }

    // Empty: evaluate() stages from committed state alone, so a frozen re-run stages identically.
    void seed_next() override {}
    void evaluate() override;
    void commit() override;
    void reset() override;
    bool current_has_result() const override;
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::ALU; }

    void set_branch_tracker(BranchShadowTracker* tracker) {
        branch_tracker_ = tracker;
    }
    void set_branch_predictor(BranchPredictor* predictor) {
        branch_predictor_ = predictor;
    }

    // COMBINATIONAL-backward redirect, reset and driven by this cycle's evaluate().
    const RedirectRequest& next_redirect() const {
        return next_redirect_.value();
    }

    // Test hook: evaluate() drives the override before resolution, which may overwrite it.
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

    // The predicted next-PC differs from the resolved one; static for the trace path.
    static bool branch_mispredicted(const DispatchInput& input);

    void accept(const DispatchInput& input, uint64_t cycle);
    bool busy() const {
        return ex0_valid_.current() || ex1_valid_.current() ||
               ex2_valid_.current();
    }
    // The deepest occupant (EX3, else EX2, else EX1), reported by the warp trace; the trace
    // path also reads the EX2 and EX1 occupants below.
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
        // Committed result rank, read by the trace path after commit().
        return result_buffer_.current().valid ? &result_buffer_.current() : nullptr;
    }

private:
    struct WalkState {
        std::array<uint32_t, MAX_WARPS> left;
        std::array<bool, MAX_WARPS> is_switch;
        std::array<uint32_t, MAX_WARPS> pc;
        std::array<bool, MAX_WARPS> slot_valid;
        std::array<uint32_t, MAX_WARPS> slot_pc;
    };

    // The selected writeback face (spec §4.7): the skid rank while the arbiter's registered
    // writeback stall is high, else the result rank (always, with no arbiter).
    const WritebackEntry& selected_face() const;

    void advance_pipe();
    void advance_walks(WalkState& walks);
    void resolve_branch(const DispatchInput& in);
    void resolve_join(const DispatchInput& in, WalkState& walks);
    void present_redirect_slot(WalkState& walks);
    void drive_redirect(uint32_t warp_id, uint32_t target_pc);

    Stats& stats_;
    // ex0_* / ex1_* / ex2_* hold the ops whose EX1 / EX2 / EX3 run this cycle; result_buffer_
    // presents EX3's output to the arbiter the next cycle.
    Reg<WritebackEntry> result_buffer_;
    // Skid rank behind result_buffer_ (spec §4.7), staged from its committed value every cycle,
    // an invalid entry included, so a consumed result is never presented again.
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
    // Driven by accept(); evaluate() stages it into ex0_valid_.
    Wire<bool> accepted_this_tick_;

    // EX3 occupancy, counted into alu_stats at an unfrozen commit().
    Wire<bool> processed_this_cycle_;

    // The arbiter's registered writeback stall, sampled once at the top of evaluate().
    Wire<bool> frozen_this_cycle_;

    Wire<RedirectRequest> next_redirect_;
    // Branch and JOIN counts of a first-presentation resolve, added to stats_ at commit().
    struct ResolveCounts {
        uint32_t divergent_branches = 0;
        uint32_t branch_predictions = 0;
        uint32_t branch_mispredictions = 0;
        uint32_t branch_flushes = 0;
        uint32_t join_switches = 0;
        uint32_t join_merges = 0;
        uint32_t join_nops = 0;
    };
    Wire<ResolveCounts> resolve_counts_;
    // Test-only override; when set, evaluate() reads it into next_redirect_.
    std::optional<RedirectRequest> redirect_override_;  // test-only-override

    // Per-warp reconvergence-stack drain walks and redirect slots (spec §2.6, §4.2). A JOIN that
    // pops a spent run of N >= 2 owes N-1 more pops, one per unfrozen cycle. The final pop clears
    // the shadow (merge) or loads the warp's redirect slot with walk_pc_ (switch); a slot waits
    // for the redirect channel behind the ALU's own redirect, lowest warp first. Not enrolled:
    // commit() latches them every cycle ahead of its freeze gate, so an arm staged on a frozen
    // resolve cycle survives; evaluate() gates the walk advance on the freeze itself.
    Reg<std::array<uint32_t, MAX_WARPS>> walk_left_;  // timing-naming-allow: ungated commit
    Reg<std::array<bool, MAX_WARPS>> walk_switch_;    // timing-naming-allow: ungated commit
    Reg<std::array<uint32_t, MAX_WARPS>> walk_pc_;    // timing-naming-allow: ungated commit
    Reg<std::array<bool, MAX_WARPS>> slot_valid_;     // timing-naming-allow: ungated commit
    Reg<std::array<uint32_t, MAX_WARPS>> slot_pc_;    // timing-naming-allow: ungated commit

    BranchShadowTracker* branch_tracker_ = nullptr;  // back-pointer
    BranchPredictor* branch_predictor_ = nullptr;    // back-pointer
    OperandCollector* opcoll_ = nullptr;     // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr; // back-pointer
    const uint64_t* sim_cycle_ = nullptr;    // back-pointer
};

} // namespace gpu_sim
