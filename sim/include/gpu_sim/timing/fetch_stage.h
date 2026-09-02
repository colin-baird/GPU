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
// the fetch->decode register.
//
// THE FRONT END'S BOUNDARY REGISTER (spec §4.2 "On a misprediction", step 1).
// The ALU's redirect and the ECALL retirement are COMBINATIONAL-backward
// transients on the cycle they are asserted; this stage registers each ONCE
// (`redirect_q_`, `deact_q_`) and every consumer downstream — the PC write,
// the buffer flush, the doomed word, the shadow clear (`note_redirect_applied`)
// and decode's drop of its staging slots — reads the registered copy. So the
// flush lands one cycle after the resolve, and the redirected (or retiring)
// warp may win one more fetch from its stale PC during the resolve cycle AND
// during the apply cycle (the scan reads eligibility computed from committed
// state, which the transient has not reached yet). Both such words are dead:
// a two-cycle doom window per transient (`redirect_q_` then `redirect_q2_`,
// `deact_q_` then `deact_q2_`) masks them at every consumer, so neither is
// ever enrolled. `current_output_live()` is that mask applied to the committed
// fetch register.
//
// SEQUENTIAL PREFETCH WITH SQUASH (spec §4.2 "Static branch prediction"). The
// PC file advances by +4 on every fetch and is corrected one cycle after the
// fetched word stands in the fetch register (the arrival rank `arr_`), so a
// warp re-picked in the cycle its taken word stands (A) and again at A+1
// fetches two dead words; the target is fetched at A+2. `spec_` marks a fetch
// issued while its own warp's word was arriving, `spec2_` one issued while a
// taken arrival for its warp was being resolved; both squash their word.
//
// ELIGIBILITY (spec §4.2 "Fetch stage"). Warp w is eligible when it is
// resident and `buf.size() + inflight_to_w + 1 <= capacity`, where the
// in-flight count is every upstream slot holding a word for w: decode's rank,
// decode's pending slot, and the fetch register (counted as a SLOT, whether
// or not its word is doomed — the doomed word leaves the count at the edge it
// leaves the register). A warp whose registered redirect stood LAST cycle is
// eligible regardless: everything of its own was flushed at that edge.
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

    // The committed register with the two dooms masked — the producer's own
    // "there is a word here worth taking", one combinational level off
    // committed state only (the register, the transient windows, the squash
    // marks and the arrival verdict). Decode qualifies its rank load on it;
    // a doomed word never enters decode.
    bool current_output_live() const;

    // The registered redirect standing THIS cycle (REGISTERED forward): the
    // ALU's transient from last cycle. Decode reads it to drop its staging
    // slots for the redirected warp in the same cycle fetch flushes its
    // buffer, so the two never disagree about which cycle the flush is.
    const RedirectRequest& current_redirect() const { return redirect_q_.current(); }

    // Wire decode after both stages are constructed. Fetch reads decode's
    // committed staging state (busy, rank warp, pending warp) during
    // evaluate() as REGISTERED back-pressure.
    void set_decode(const DecodeStage* decode) { decode_ = decode; }

    // Wire the ALU so fetch.evaluate() can register its COMBINATIONAL-backward
    // next_redirect() into the boundary register at the end of the cycle.
    void set_alu(const ALUUnit* alu) { alu_ = alu; }

    // Wire the branch-shadow tracker so the redirect apply can clear the
    // in-flight bit (write into tracker.next_) on the cycle the registered
    // redirect stands. The scheduler keeps seeing branch_in_flight==true
    // through that cycle, which is what keeps it from issuing a shadow
    // instruction from the not-yet-flushed buffer.
    void set_branch_tracker(BranchShadowTracker* tracker) {
        branch_tracker_ = tracker;
    }

    // Test hook: explicit override of the ALU's transient for unit tests that
    // drive FetchStage in isolation. It is REGISTERED like the real one: an
    // override driven during cycle N is applied at cycle N+1.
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

    // Test hook: explicit override of decode's pending-slot warp for unit
    // tests that drive FetchStage without a real DecodeStage. When set,
    // takes precedence over decode_->current_pending_warp().
    void set_decode_pending_warp_override(std::optional<uint32_t> warp) {
        decode_pending_warp_override_ = warp;
        has_pending_override_ = true;
    }

    // Test hook: explicit override of decode.current_busy() for unit tests.
    // When set, takes precedence over decode_->current_busy().
    void set_decode_ready_override(bool ready) {
        decode_ready_override_ = ready;
        has_ready_override_ = true;
    }

    // Wire the per-warp deactivation-request Wire owned by `TimingModel`. The
    // ECALL-retirement path drives a per-warp bit during the execute phase of
    // the tick; fetch registers it once (`deact_q_`) and applies the
    // registered copy: the retiring warp stays in the scan for the cycle the
    // transient is driven and the cycle the registered copy stands, and any
    // word it wins in either is doomed. Nullptr-tolerant.
    void set_deactivation_request(
        const Wire<std::array<bool, MAX_WARPS>>* req) {
        deactivation_request_ = req;
    }

    // Wire the per-warp instruction-buffer flush-request Wire owned by
    // `TimingModel`. apply_redirect() drives a per-warp bit during the tick
    // the registered redirect stands; the per-warp `instr_buffer.commit()`
    // (called from `TimingModel::tick()` at the end of the commit phase)
    // reads the wire and clears the buffer if asserted, discarding any
    // same-cycle staged push/pop. Reset at top-of-tick. Nullptr-tolerant.
    void set_instr_buffer_flush_request(
        Wire<std::array<bool, MAX_WARPS>>* req) {
        instr_buffer_flush_request_ = req;
    }

private:
    // The arrival rank: the verdict on the word that stood in the fetch
    // register LAST cycle — the static prediction that writes the PC file one
    // cycle behind the word.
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
    // Applied from evaluate() on the cycle the registered redirect stands.
    // Mutates committed state (warp PC, the flush wire, the tracker's staged
    // slot).
    void apply_redirect(uint32_t warp_id, uint32_t target_pc);

    uint32_t num_warps_;                                // config
    WarpState* warps_;                                  // back-pointer
    const InstructionMemory& imem_;                     // back-pointer
    BranchPredictor& predictor_;                        // back-pointer
    Stats& stats_;                                      // back-pointer
    const DecodeStage* decode_ = nullptr;               // back-pointer
    const ALUUnit* alu_ = nullptr;                      // back-pointer
    BranchShadowTracker* branch_tracker_ = nullptr;     // back-pointer

    // Round-robin warp pointer. A clock-edge register: evaluate() reads the
    // committed (pre-advance) value and stages the advanced value; commit()
    // latches it. FetchStage is not seeded (it has no seed_next() — see
    // TimingModel::tick()), which is faithful because evaluate() stages
    // every register below on every code path each cycle.
    Reg<uint32_t> rr_pointer_;   // over MAX_WARPS, the physical warp count
    uint32_t rr_launch_phase_ = 0;  // config: the pointer's value on the first cycle

    // Fetch->decode REGISTERED output slot. evaluate() stages next via
    // set_next(); commit() latches it into the committed slot that
    // current_output() exposes.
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

    // "The word standing in the fetch register is NEW this cycle" — a held
    // word's arrival is captured once, so it does not write the PC file a
    // second time and revert a sequential increment issued behind it.
    Reg<bool> fd_new_;

    // The two squash marks (see the class comment).
    Reg<bool> spec_;
    Reg<bool> spec2_;

    // Test-only overrides; default state is "ready, no pending warp" so a
    // FetchStage exercised in isolation behaves like the previous default.
    bool has_pending_override_ = false;                       // test-only-override
    std::optional<uint32_t> decode_pending_warp_override_;    // test-only-override
    bool has_ready_override_ = false;                         // test-only-override
    bool decode_ready_override_ = true;                       // test-only-override

    // Test hook: redirect-request override for unit tests.
    std::optional<RedirectRequest> redirect_override_;        // test-only-override

    // Per-warp deactivation-request Wire (owned by TimingModel; see
    // set_deactivation_request above). Registered into deact_q_ at the end
    // of every evaluate().
    const Wire<std::array<bool, MAX_WARPS>>* deactivation_request_ = nullptr;  // back-pointer

    // Per-warp instruction-buffer flush-request Wire (owned by TimingModel;
    // see set_instr_buffer_flush_request above). Driven by apply_redirect();
    // consumed at the per-warp instr_buffer.commit() in TimingModel::tick()'s
    // commit phase.
    Wire<std::array<bool, MAX_WARPS>>* instr_buffer_flush_request_ = nullptr;  // back-pointer
};

} // namespace gpu_sim
