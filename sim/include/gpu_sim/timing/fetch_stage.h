#pragma once

#include "gpu_sim/timing/pipeline_stage.h"
#include "gpu_sim/timing/branch_predictor.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/stats.h"
#include <array>
#include <optional>

namespace gpu_sim {

class DecodeStage;          // forward decl: fetch reads decode's committed staging state
class BranchShadowTracker;  // forward decl: fetch clears in-flight on redirect apply
class ALUUnit;              // forward decl: fetch registers alu.next_redirect()

struct FetchOutput {
    uint32_t raw_instruction;
    uint32_t warp_id;
    uint32_t pc;
    BranchPrediction prediction;
};

// The §4.2 fetch stage: the per-warp PC file (its sole writer), the
// round-robin eligibility scan, the static predictor, the redirect apply and
// the fetch->decode register. Spec §4.2 defines each mechanism modelled here:
// the boundary register (misprediction step 1) that registers the ALU redirect
// (`redirect_q_`) and the ECALL retirement (`deact_q_`) once, each with a
// two-cycle doom window (`*_q_` then `*_q2_`); sequential prefetch with squash
// (the arrival rank `arr_` and the marks `spec_`/`spec2_`); and the in-flight
// eligibility count. evaluate() stages every enrolled register on every path,
// so the stage needs no seed. Peer pointers may be null in unit tests: a
// missing decode reads as always ready, a missing ALU, retirement or flush
// wire as never asserted.
class FetchStage : public PipelineStage, public RegisteredStage {
public:
    FetchStage(uint32_t num_warps, WarpState* warps,
               const InstructionMemory& imem, BranchPredictor& predictor, Stats& stats);

    // The round-robin pointer's value on the first cycle after launch
    // (SimConfig::rr_launch_phase, modulo MAX_WARPS). Applied by reset().
    void set_rr_launch_phase(uint32_t phase) {
        rr_launch_phase_ = phase % MAX_WARPS;
        rr_pointer_.initialize(rr_launch_phase_);
    }

    void evaluate() override;
    void commit() override;
    void reset() override;

    // The committed fetch->decode register (REGISTERED forward).
    const std::optional<FetchOutput>& current_output() const { return output_.current(); }

    // The committed register holds a word that is neither doomed by a
    // transient window nor squashed; a function of committed state only.
    // Decode loads its rank only when this is true.
    bool current_output_live() const;

    // The registered redirect standing this cycle (last cycle's ALU
    // transient). Decode drops the warp's staging slots on it, in the same
    // cycle fetch flushes the warp's buffer.
    const RedirectRequest& current_redirect() const { return redirect_q_.current(); }

    // Fetch reads decode's committed busy, rank warp and pending warp.
    void set_decode(const DecodeStage* decode) { decode_ = decode; }

    // Source of the COMBINATIONAL-backward next_redirect() that evaluate()
    // registers into `redirect_q_`.
    void set_alu(const ALUUnit* alu) { alu_ = alu; }

    // The redirect apply clears the warp's shadow bit here
    // (BranchShadowTracker::note_redirect_applied).
    void set_branch_tracker(BranchShadowTracker* tracker) {
        branch_tracker_ = tracker;
    }

    // Test hook: stands in for the ALU's transient, and is registered like
    // it: an override driven during cycle N is applied at cycle N+1.
    void set_redirect_request_override(bool valid, uint32_t warp_id, uint32_t target_pc) {
        RedirectRequest req;
        req.valid = valid;
        req.warp_id = warp_id;
        req.target_pc = target_pc;
        redirect_override_ = req;
    }
    void clear_redirect_request_override() {
        redirect_override_.reset();
    }

    // Test hook: takes precedence over decode_->current_pending_warp().
    void set_decode_pending_warp_override(std::optional<uint32_t> warp) {
        decode_pending_warp_override_ = warp;
        has_pending_override_ = true;
    }

    // Test hook: `ready` takes precedence over !decode_->current_busy().
    void set_decode_ready_override(bool ready) {
        decode_ready_override_ = ready;
        has_ready_override_ = true;
    }

    // The ECALL-retirement transient (per-warp, owned by TimingModel),
    // registered into `deact_q_` on every evaluate() (spec §6.5).
    void set_deactivation_request(
        const Wire<std::array<bool, MAX_WARPS>>* req) {
        deactivation_request_ = req;
    }

    // The per-warp buffer flush request (owned by TimingModel), driven by
    // apply_redirect() and consumed by InstructionBuffer::commit(bool) in the
    // same tick's commit phase.
    void set_instr_buffer_flush_request(
        Wire<std::array<bool, MAX_WARPS>>* req) {
        instr_buffer_flush_request_ = req;
    }

private:
    // The arrival rank: the static prediction of the word that stood in the
    // fetch register last cycle, which corrects the PC file one cycle behind it.
    struct Arrival {
        bool valid = false;      // a live word was NEW in the register last cycle
        uint32_t warp_id = 0;
        bool taken = false;      // its predicted direction
        uint32_t target = 0;     // its predicted target (meaningful when taken)
    };

    bool query_decode_ready() const;
    std::optional<uint32_t> query_decode_pending_warp() const;
    std::optional<uint32_t> query_decode_rank_warp() const;
    bool transient_dooms(uint32_t warp_id) const;
    // Called from evaluate() on the cycle the registered redirect stands:
    // stages the warp PC, drives the flush wire, clears the shadow bit.
    void apply_redirect(uint32_t warp_id, uint32_t target_pc);

    uint32_t num_warps_;                                // config
    WarpState* warps_;                                  // back-pointer
    const InstructionMemory& imem_;                     // back-pointer
    BranchPredictor& predictor_;                        // back-pointer
    Stats& stats_;                                      // back-pointer
    const DecodeStage* decode_ = nullptr;               // back-pointer
    const ALUUnit* alu_ = nullptr;                      // back-pointer
    BranchShadowTracker* branch_tracker_ = nullptr;     // back-pointer

    // The round-robin scan's start, advanced by one every cycle.
    Reg<uint32_t> rr_pointer_;   // over MAX_WARPS, the physical warp count
    uint32_t rr_launch_phase_ = 0;  // config: the pointer's value on the first cycle

    // The fetch->decode register.
    Reg<std::optional<FetchOutput>> output_;

    // The boundary register: the ALU's redirect transient, one cycle late,
    // and its one-cycle echo (the second cycle of the doom window).
    Reg<RedirectRequest> redirect_q_;
    Reg<std::optional<uint32_t>> redirect_q2_;

    // The retirement transient, one cycle late, and its echo.
    Reg<std::array<bool, MAX_WARPS>> deact_q_;
    Reg<std::array<bool, MAX_WARPS>> deact_q2_;

    // The arrival rank (see `Arrival`).
    Reg<Arrival> arr_;

    // The word in the fetch register is new this cycle. A held word's arrival
    // is captured once, so it cannot revert a sequential increment behind it.
    Reg<bool> fd_new_;

    // Squash marks for the word in the fetch register: fetched while its own
    // warp's word was arriving (`spec_`) or while a taken arrival of that warp
    // was being resolved (`spec2_`).
    Reg<bool> spec_;
    Reg<bool> spec2_;

    // Test-only overrides; the default is "ready, no pending warp".
    bool has_pending_override_ = false;                       // test-only-override
    std::optional<uint32_t> decode_pending_warp_override_;    // test-only-override
    bool has_ready_override_ = false;                         // test-only-override
    bool decode_ready_override_ = true;                       // test-only-override

    std::optional<RedirectRequest> redirect_override_;        // test-only-override

    const Wire<std::array<bool, MAX_WARPS>>* deactivation_request_ = nullptr;  // back-pointer

    Wire<std::array<bool, MAX_WARPS>>* instr_buffer_flush_request_ = nullptr;  // back-pointer
};

} // namespace gpu_sim
