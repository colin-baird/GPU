#include "gpu_sim/timing/fetch_stage.h"
#include "gpu_sim/timing/decode_stage.h"
#include "gpu_sim/timing/alu_unit.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"

namespace gpu_sim {

FetchStage::FetchStage(uint32_t num_warps, WarpState* warps,
                       const InstructionMemory& imem, BranchPredictor& predictor, Stats& stats)
    : num_warps_(num_warps), warps_(warps), imem_(imem), predictor_(predictor), stats_(stats) {
    register_state(&rr_pointer_, &output_, &redirect_q_, &redirect_q2_, &deact_q_,
                   &deact_q2_, &arr_, &fd_new_, &spec_, &spec2_);
}

bool FetchStage::query_decode_ready() const {
    if (has_ready_override_) return decode_ready_override_;
    if (decode_) return !decode_->current_busy();
    return true;  // no decode wired (unit-test default): never backpressure
}

std::optional<uint32_t> FetchStage::query_decode_pending_warp() const {
    if (has_pending_override_) return decode_pending_warp_override_;
    if (decode_) return decode_->current_pending_warp();
    return std::nullopt;
}

std::optional<uint32_t> FetchStage::query_decode_rank_warp() const {
    if (decode_) return decode_->current_rank_warp();
    return std::nullopt;
}

bool FetchStage::transient_dooms(uint32_t warp_id) const {
    // The two-cycle doom window (spec §4.2 misprediction step 4): the word
    // fetched in the transient's own cycle and the word fetched in the apply
    // cycle, both from the stale PC.
    return redirect_q_.current().targets(warp_id) ||
           (redirect_q2_.current().has_value() && *redirect_q2_.current() == warp_id) ||
           deact_q_.current()[warp_id] || deact_q2_.current()[warp_id];
}

bool FetchStage::current_output_live() const {
    const auto& out = output_.current();
    if (!out.has_value()) return false;
    const Arrival& arr = arr_.current();
    const bool arr_taken = arr.valid && arr.taken;
    // `spec_` squashes only if the arriving word turned out taken; `spec2_`
    // squashes unconditionally.
    const bool doomed_spec = (spec_.current() && arr_taken) || spec2_.current();
    return !transient_dooms(out->warp_id) && !doomed_spec;
}

void FetchStage::evaluate() {
    // ---- the transients, registered once at this boundary -----------------
    // The back-to-front sweep has already run the ALU, so next_redirect() is
    // this cycle's transient; this cycle applies last cycle's.
    RedirectRequest req_now;
    if (redirect_override_) {
        req_now = *redirect_override_;
    } else if (alu_) {
        req_now = alu_->next_redirect();
    }
    redirect_q_.set_next(req_now);
    const RedirectRequest& req = redirect_q_.current();
    redirect_q2_.set_next(req.valid ? std::optional<uint32_t>(req.warp_id)
                                    : std::nullopt);

    std::array<bool, MAX_WARPS> deact_now{};
    if (deactivation_request_) deact_now = deactivation_request_->value();
    deact_q_.set_next(deact_now);
    deact_q2_.set_next(deact_q_.current());

    // ---- the standing word: its doom, and the hold -------------------------
    // A doomed word is masked at every consumer rather than cleared, and is
    // never held, so it leaves the register at this edge.
    const auto& out = output_.current();
    const Arrival& arr = arr_.current();
    const bool arr_taken = arr.valid && arr.taken;
    const bool live = current_output_live();
    if (out.has_value() && !live) {
        if (transient_dooms(out->warp_id)) {
            stats_.fetch_doomed_words++;
        } else {
            stats_.fetch_squashed_words++;
        }
    }
    // READY/STALL: only a live word is held while decode is busy (spec §4.2
    // decode backpressure).
    const bool hold = live && !query_decode_ready();

    // ---- the PC file's early arms: redirect > taken arrival ---------------
    // The word a redirect retires must not write the PC it predicted.
    if (req.valid) {
        apply_redirect(req.warp_id, req.target_pc);
    }
    if (arr_taken && !req.targets(arr.warp_id)) {
        warps_[arr.warp_id].pc_.set_next(arr.target);
    }

    // ---- the arrival rank for next cycle -----------------------------------
    // Captured once per word, when a live word is new in the register.
    Arrival next_arr;
    if (live && fd_new_.current()) {
        next_arr.valid = true;
        next_arr.warp_id = out->warp_id;
        next_arr.taken = out->prediction.predicted_taken;
        next_arr.target = out->prediction.predicted_target;
    }
    arr_.set_next(next_arr);
    fd_new_.set_next(!hold);

    if (hold) {
        output_.seed();  // hold the live word
        spec_.set_next(false);
        spec2_.set_next(false);
        stats_.fetch_skip_count++;
        stats_.fetch_skip_backpressure++;
        rr_pointer_.set_next((rr_pointer_.current() + 1) % MAX_WARPS);
        return;
    }

    output_.set_next(std::nullopt);

    const std::optional<uint32_t> decode_pending_warp = query_decode_pending_warp();
    const std::optional<uint32_t> decode_rank_warp = query_decode_rank_warp();
    const std::optional<uint32_t>& redirect_last_cycle = redirect_q2_.current();

    // The eligibility scan over the physical warp count (spec §4.2 "Fetch
    // stage"): resident, and room in the buffer for this word plus every
    // in-flight word for the warp (decode rank, decode pending, fetch
    // register). The transients are not in the scan (misprediction step 4);
    // a retiring warp reads as resident while `deact_q_` stands, because its
    // `active_` bit fell a cycle earlier.
    bool fetched = false;
    for (uint32_t i = 0; i < MAX_WARPS; ++i) {
        uint32_t w = (rr_pointer_.current() + i) % MAX_WARPS;
        if (w >= num_warps_) continue;
        const bool resident = warps_[w].active_.current() || deact_q_.current()[w];
        if (!resident) continue;
        auto& buf = warps_[w].instr_buffer;
        uint32_t inflight_to_w = 0;
        if (decode_rank_warp.has_value() && *decode_rank_warp == w) inflight_to_w++;
        if (decode_pending_warp.has_value() && *decode_pending_warp == w) inflight_to_w++;
        if (out.has_value() && out->warp_id == w) inflight_to_w++;
        // Flushed at the last edge: the count can hold only the apply
        // cycle's dead word, so the warp is eligible regardless.
        const bool flushed_last_cycle =
            redirect_last_cycle.has_value() && *redirect_last_cycle == w;
        const bool will_be_full =
            !flushed_last_cycle &&
            (buf.is_full() || (buf.size() + inflight_to_w + 1 > buf.capacity()));
        if (will_be_full) continue;

        const uint32_t pc = warps_[w].pc_.current();
        FetchOutput fo;
        // A wrong-path or past-end PC must never fault here (spec §4.8):
        // read_relaxed() returns 0x0 (INVALID) out of range, and only the
        // committed-path fetch in FunctionalModel::execute() panics.
        fo.raw_instruction = imem_.read_relaxed(pc);
        fo.warp_id = w;
        fo.pc = pc;
        fo.prediction = predictor_.predict(pc, fo.raw_instruction);
        output_.set_next(fo);
        // The sequential guess (spec §4.2); an early arm firing for this
        // warp this cycle wins over it.
        const bool early_arm = req.targets(w) || (arr_taken && arr.warp_id == w);
        if (!early_arm) {
            warps_[w].pc_.set_next(pc + 4);
        }
        spec_.set_next(out.has_value() && out->warp_id == w);
        spec2_.set_next(arr_taken && arr.warp_id == w);
        fetched = true;
        break;
    }

    if (!fetched) {
        spec_.set_next(false);
        spec2_.set_next(false);
        stats_.fetch_skip_count++;
        stats_.fetch_skip_all_full++;
    }

    // The pointer advances by one whether or not a warp was fetched.
    rr_pointer_.set_next((rr_pointer_.current() + 1) % MAX_WARPS);
}

void FetchStage::commit() {
    commit_all();
}

void FetchStage::reset() {
    reset_all();
    // The pointer free-runs from reset in hardware, so the value a launch
    // lands on is a platform property (SimConfig::rr_launch_phase, spec §4.2).
    rr_pointer_.initialize(rr_launch_phase_);
    has_pending_override_ = false;
    decode_pending_warp_override_ = std::nullopt;
    has_ready_override_ = false;
    decode_ready_override_ = true;
    redirect_override_.reset();
}

void FetchStage::apply_redirect(uint32_t warp_id, uint32_t target_pc) {
    // A same-cycle fetch of this warp reads the stale PC and is doomed; its
    // sequential arm is suppressed so this write stands.
    warps_[warp_id].pc_.set_next(target_pc);
    // The flush applies at this tick's InstructionBuffer::commit(bool),
    // discarding any same-cycle staged push or pop.
    if (instr_buffer_flush_request_ != nullptr) {
        auto bits = instr_buffer_flush_request_->value();
        bits[warp_id] = true;
        instr_buffer_flush_request_->drive(bits);
    }
    // The scheduler sees the clear from next cycle, after the flush.
    if (branch_tracker_) {
        branch_tracker_->note_redirect_applied(warp_id);
    }
}

} // namespace gpu_sim
