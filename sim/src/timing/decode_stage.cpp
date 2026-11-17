#include "gpu_sim/timing/decode_stage.h"

namespace gpu_sim {

DecodeStage::DecodeStage(WarpState* warps, FetchStage& fetch)
    : warps_(warps), fetch_(fetch) {
    register_state(&rank_, &pending_);
}

void DecodeStage::seed_next() {
    seed_all();
}

void DecodeStage::evaluate() {
    // The registered redirect (spec §4.2 misprediction step 3): fetch
    // flushes the warp's buffer this same cycle, and decode drops its staging
    // entries for the warp.
    RedirectRequest req;
    if (redirect_override_) {
        req = *redirect_override_;
    } else {
        req = fetch_.current_redirect();
    }

    // The pull reads the same committed bit fetch holds on. Gating it on
    // what survives the redirect would let a dropped pending entry admit a
    // word fetch also holds, enrolling (and executing) it twice.
    const bool busy = pending_.current().valid;

    // ---- the pending slot: retry, drop, or hold ---------------------------
    if (busy) {
        const Staged& pend = pending_.current();
        if (req.targets(pend.target_warp)) {
            // The flushed warp's refused entry is wrong-path: dropped.
            pending_.next_mut().valid = false;
        } else if (!warps_[pend.target_warp].instr_buffer.is_full()) {
            // Retry the buffer push (§4.2 decode backpressure).
            warps_[pend.target_warp].instr_buffer.stage_push(pend.entry);
            pending_.next_mut().valid = false;
        }
        // else: the buffer is still full — the seeded slot holds.
    }

    // ---- the rank: push, refuse, drop, or hold -----------------------------
    // The rank drains while `busy` is clear and holds while it stands; the
    // redirect drops it either way. A refusal always finds the pending slot
    // free, since an occupied pending slot is `busy`.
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
    // `fd_take = live && !busy`; fetch holds only a live word, so the word
    // it holds is always one this stage takes.
    const auto& fetch_out = fetch_.current_output();
    if (!fetch_out.has_value() || busy || !fetch_.current_output_live()) return;

    DecodedInstruction decoded = Decoder::decode(fetch_out->raw_instruction);

    // EBREAK is enrolled like any instruction: its panic registers at issue,
    // behind the branch-shadow gate, so a wrong-path EBREAK never panics
    // (spec §4.8).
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
    // The staged buffer pushes apply at each InstructionBuffer::commit(bool).
    commit_all();
}

void DecodeStage::reset() {
    reset_all();
    redirect_override_.reset();
}

} // namespace gpu_sim
