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
    // The two-cycle doom window of each registered transient: the cycle the
    // registered copy stands (the word already in the register, fetched in
    // the resolve cycle) and the cycle after (the word the apply cycle's
    // unmasked scan may still have fetched from the stale PC).
    return redirect_q_.current().targets(warp_id) ||
           (redirect_q2_.current().has_value() && *redirect_q2_.current() == warp_id) ||
           deact_q_.current()[warp_id] || deact_q2_.current()[warp_id];
}

bool FetchStage::current_output_live() const {
    const auto& out = output_.current();
    if (!out.has_value()) return false;
    const Arrival& arr = arr_.current();
    const bool arr_taken = arr.valid && arr.taken;
    // A fetch issued off the sequential guess while its own warp's word was
    // arriving is dead if that word turned out taken (`spec_`); one issued
    // while a taken arrival for its warp was being resolved read the stale
    // address and is dead too (`spec2_`).
    const bool doomed_spec = (spec_.current() && arr_taken) || spec2_.current();
    return !transient_dooms(out->warp_id) && !doomed_spec;
}

void FetchStage::evaluate() {
    // ---- the transients, registered once at this boundary -----------------
    // The ALU resolved its branch earlier in this same tick (the back-to-front
    // sweep runs execution units before the frontend), so alu_->next_redirect()
    // carries this cycle's fresh transient. It is staged into the boundary
    // register here and APPLIED next cycle; what this cycle applies is the
    // committed copy, last cycle's transient.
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
    // Q does not change mid-cycle. A doomed word is masked at every consumer
    // (here and in decode) rather than cleared; it leaves the register at
    // this edge, because a doomed word is never held.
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
    // READY/STALL gate: a LIVE word decode cannot take this cycle is held
    // (the register retains); an empty or doomed register is refilled even
    // while decode is busy, because there is nothing in it to lose.
    const bool hold = live && !query_decode_ready();

    // ---- the PC file's early arms: redirect > taken arrival ---------------
    // The redirect beats the arrival by construction: the word the same
    // redirect retires must not write the PC it predicted.
    if (req.valid) {
        apply_redirect(req.warp_id, req.target_pc);
    }
    if (arr_taken && !req.targets(arr.warp_id)) {
        warps_[arr.warp_id].pc_.set_next(arr.target);
    }

    // ---- the arrival rank for next cycle -----------------------------------
    // Captured once per word: a live word that is NEW in the register this
    // cycle. A held word's arrival is not captured a second time.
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
        output_.seed();  // retain — REGISTERED hold (next_ = current_, dirty-aware)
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

    // Scan forward from the RR pointer to find the first eligible warp
    // (spec §4.2). A warp is ineligible if pushing this cycle's pick would
    // land in a full buffer once every upstream in-flight instruction
    // targeting that warp commits. Three slots can already hold a word
    // destined for w: decode's rank, decode's pending slot, and the fetch
    // register — the last counted as a SLOT whether or not its word is
    // doomed; the doomed word leaves the count at the edge it leaves the
    // register. Missing any term lets fetch pick the same warp again before
    // the earlier word lands, so the push fails, decode goes pending, and
    // fetch backpressures until the warp drains.
    //
    // The transients are NOT in the scan. A warp being redirected or retired
    // still stands in it for the cycle its registered copy stands and may win
    // it, fetching from an address the same cycle's write is about to
    // replace; that word is doomed at its arrival. The residency term reads
    // the retiring warp as resident through that one cycle for the same
    // reason (the deactivation reached `active_` a cycle before it reaches
    // the registered copy this stage applies).
    // The scan walks the PHYSICAL warp count (spec sec 4.2): an unlaunched
    // warp is simply not resident and is skipped like a retired one.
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
        // A warp whose registered redirect stood last cycle had its buffer
        // flushed and both decode slots dropped at that edge; the only word
        // the count can still hold for it is the dead one the apply cycle
        // fetched, so it is eligible regardless of the count.
        const bool flushed_last_cycle =
            redirect_last_cycle.has_value() && *redirect_last_cycle == w;
        const bool will_be_full =
            !flushed_last_cycle &&
            (buf.is_full() || (buf.size() + inflight_to_w + 1 > buf.capacity()));
        if (will_be_full) continue;

        const uint32_t pc = warps_[w].pc_.current();
        FetchOutput fo;
        // Speculative fetch: a wrong-path or past-end PC is normal
        // speculation and must never fault (spec §4.8). read_relaxed()
        // returns 0x0 (INVALID) for an out-of-range PC; only the committed-
        // path fetch in FunctionalModel::execute() turns a runaway PC into a
        // panic (cause 0x8).
        fo.raw_instruction = imem_.read_relaxed(pc);
        fo.warp_id = w;
        fo.pc = pc;
        fo.prediction = predictor_.predict(pc, fo.raw_instruction);
        output_.set_next(fo);
        // The sequential guess: at the moment a fetch is issued, the previous
        // word of that warp may still be in flight, so the only address
        // available is pc + 4. The arrival rank corrects it a cycle after the
        // word stands. An early arm firing for this warp this cycle (the
        // redirect, a taken arrival) wins over the guess.
        const bool early_arm = req.targets(w) || (arr_taken && arr.warp_id == w);
        if (!early_arm) {
            warps_[w].pc_.set_next(pc + 4);
        }
        // The squash marks for the word just fetched.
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

    // Pointer always advances to (original + 1) over the physical warp
    // count, regardless of which warp was fetched. The advanced value is
    // staged and latched by commit().
    rr_pointer_.set_next((rr_pointer_.current() + 1) % MAX_WARPS);
}

void FetchStage::commit() {
    // Every register is REGISTERED: evaluate() has already encoded the
    // hold-vs-advance decision into the staged output slot (carrying current
    // forward when backpressured, producing nullopt or a fresh fetch
    // otherwise), staged the boundary register from this cycle's transient,
    // and staged the arrival rank, the squash marks and the advanced
    // rr_pointer_. commit() only latches.
    commit_all();
}

void FetchStage::reset() {
    // reset_all() clears both the committed and staged slots of every
    // enrolled register (rr_pointer_ -> 0, output_ -> nullopt, the boundary
    // register and the doom windows -> clear, the arrival rank and squash
    // marks -> clear).
    reset_all();
    // The round-robin pointer starts at the launch phase (spec sec 4.2: the
    // pointer free-runs from reset in hardware, so the value a launch lands
    // on is a platform property, SimConfig::rr_launch_phase).
    rr_pointer_.initialize(rr_launch_phase_);
    has_pending_override_ = false;
    decode_pending_warp_override_ = std::nullopt;
    has_ready_override_ = false;
    decode_ready_override_ = true;
    redirect_override_.reset();
}

void FetchStage::apply_redirect(uint32_t warp_id, uint32_t target_pc) {
    // pc_ is Reg<uint32_t>; stage next-cycle's PC. A fetch of this warp in
    // this same cycle reads the committed (stale) value and is doomed at its
    // arrival by the second cycle of the doom window; the sequential arm is
    // suppressed for it so this write stands.
    warps_[warp_id].pc_.set_next(target_pc);
    // Drive the per-warp instruction-buffer flush-request Wire; the
    // per-warp instr_buffer.commit() at the end of this tick's commit phase
    // reads the wire and clears the buffer (discarding any same-cycle
    // staged push/pop). Production code routes through the wire so the
    // flush is hardware-faithful (staged at evaluate-time, applied at the
    // cycle boundary).
    //
    // A test fixture that omits the setter sees the flush become a no-op —
    // matching the uniform nullptr-tolerance setter convention documented in
    // `timing_discipline.md` § Setter nullptr-tolerance. Fixtures that
    // exercise redirect-flush behavior must wire the Wire and drive the
    // per-warp instr_buffer.commit(flush_bit) themselves.
    if (instr_buffer_flush_request_ != nullptr) {
        auto bits = instr_buffer_flush_request_->value();
        bits[warp_id] = true;
        instr_buffer_flush_request_->drive(bits);
    }
    // Clear branch_in_flight in the tracker's next_ slot on the cycle the
    // flush lands. Through this cycle the scheduler still sees
    // current_branch_in_flight==true, so it does not issue a shadow
    // instruction from the buffer being flushed; branch_tracker.commit() at
    // end-of-cycle then makes current_=false visible to next cycle's
    // scheduler.
    if (branch_tracker_) {
        branch_tracker_->note_redirect_applied(warp_id);
    }
}

} // namespace gpu_sim
