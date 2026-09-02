#include "gpu_sim/timing/decode_stage.h"

namespace gpu_sim {

DecodeStage::DecodeStage(WarpState* warps, FetchStage& fetch)
    : warps_(warps), fetch_(fetch) {
    register_state(&rank_, &pending_);
}

void DecodeStage::seed_next() {
    // Re-establish both carry-forward slots at the top of the tick.
    seed_all();
}

void DecodeStage::evaluate() {
    // The redirect standing THIS cycle is the front end's registered copy of
    // the ALU's transient (spec §4.2, misprediction step 1): fetch applies it
    // — the buffer flush, the PC write — in this same cycle, so dropping the
    // redirected warp's staging entries here keeps the two stages in
    // lockstep about which cycle the flush is. The test-only override stands
    // in for it for fixtures that drive DecodeStage in isolation.
    RedirectRequest req;
    if (redirect_override_) {
        req = *redirect_override_;
    } else {
        req = fetch_.current_redirect();
    }

    // THE STALL AND THE PULL READ THE SAME BIT: the pending slot's COMMITTED
    // valid — bit-for-bit what current_busy() exports to fetch. Fetch holds
    // its word for as long as that bit stands, so gating the pull on what
    // *survives* the redirect instead would let a redirect that drops the
    // pending entry consume a word fetch has already decided to hold: the
    // word would be enrolled here and presented again next cycle, and the
    // functional model executes at issue, so it would execute twice.
    const bool busy = pending_.current().valid;

    // ---- the pending slot: retry, drop, or hold ---------------------------
    if (busy) {
        const Staged& pend = pending_.current();
        if (req.targets(pend.target_warp)) {
            // The flushed warp's refused entry is wrong-path: dropped.
            pending_.next_mut().valid = false;
        } else if (!warps_[pend.target_warp].instr_buffer.is_full()) {
            // Retry the buffer push (§4.2 decode backpressure). EBREAK
            // carries here like any instruction (spec §4.8: fault
            // registration is at issue, not decode).
            warps_[pend.target_warp].instr_buffer.stage_push(pend.entry);
            pending_.next_mut().valid = false;
        }
        // else: the buffer is still full — the seeded slot holds.
    }

    // ---- the rank: push, refuse, drop, or hold -----------------------------
    // The rank drains in every cycle `busy` is clear and freezes in every
    // cycle it stands (except that the redirect drops a doomed occupant
    // either way). The refusal always finds the pending slot free: an
    // occupied pending slot IS `busy`, under which the rank is frozen.
    const Staged& dq = rank_.current();
    if (dq.valid) {
        const bool doomed = req.targets(dq.target_warp);
        if (!busy) {
            if (!doomed) {
                if (!warps_[dq.target_warp].instr_buffer.is_full()) {
                    warps_[dq.target_warp].instr_buffer.stage_push(dq.entry);
                } else {
                    pending_.next_mut() = dq;
                }
            }
            rank_.next_mut().valid = false;
        } else if (doomed) {
            rank_.next_mut().valid = false;
        }
        // else: held under the stall, entry intact.
    }

    // ---- the load: the fetch register's live word enters the rank ----------
    // `fd_take = live && !busy`. A doomed word (redirect window or prefetch
    // squash) is masked at the producer and never enters this stage; fetch
    // applies the same mask to its own hold, so the word it holds is always
    // one this stage will take.
    const auto& fetch_out = fetch_.current_output();
    if (!fetch_out.has_value() || busy || !fetch_.current_output_live()) return;

    DecodedInstruction decoded = Decoder::decode(fetch_out->raw_instruction);

    // EBREAK is enrolled into the instruction buffer like any instruction
    // (spec §4.8, contract §1): fault registration happens at ISSUE, behind
    // the scheduler's branch-shadow gate, so a wrong-path EBREAK squashed by a
    // redirect flush never registers a panic. Decode has no fault role.
    Staged loaded;
    loaded.entry.decoded = decoded;
    loaded.entry.warp_id = fetch_out->warp_id;
    loaded.entry.pc = fetch_out->pc;
    loaded.entry.prediction = fetch_out->prediction;
    loaded.target_warp = fetch_out->warp_id;
    loaded.valid = true;
    rank_.set_next(loaded);
}

void DecodeStage::commit() {
    // Latch both staging slots. The pushes are not done here: evaluate()
    // staged them via instr_buffer.stage_push(), and the per-warp commit
    // driven from TimingModel::tick() applies each pop-then-push alongside
    // this flip.
    commit_all();
}

void DecodeStage::reset() {
    // reset_all() clears both slots of the rank and the pending slot (back to
    // their value-initialized state, valid=false).
    reset_all();
    redirect_override_.reset();
}

} // namespace gpu_sim
