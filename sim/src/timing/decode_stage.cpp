#include "gpu_sim/timing/decode_stage.h"
#include "gpu_sim/timing/alu_unit.h"

namespace gpu_sim {

DecodeStage::DecodeStage(WarpState* warps, FetchStage& fetch)
    : warps_(warps), fetch_(fetch) {
    register_state(&pending_);
}

void DecodeStage::seed_next() {
    // Re-establish the carry-forward pending slot at the top of the tick.
    seed_all();
}

void DecodeStage::evaluate() {
    // Apply the COMBINATIONAL-backward redirect-invalidate at the top of
    // evaluate(), BEFORE the carry-forward guard. The ALU resolved the
    // branch earlier in this same tick (back-to-front sweep); fetch.evaluate()
    // also already ran this cycle and flushed the redirected warp's buffer
    // and cleared its staged fetch output. The invalidate targets next_pending_
    // — the slot evaluate() owns and commit() will flip into current_pending_
    // and push to the buffer. A shadow entry decoded last cycle is carried
    // here in next_pending_ (seed_next() copied it from current_pending_);
    // dropping it here is what keeps the retry below, and commit(), from
    // enrolling a flushed instruction. The committed slot is deliberately NOT
    // touched: it is the backpressure bit fetch already read this cycle.
    RedirectRequest req;
    if (redirect_override_) {
        req = *redirect_override_;
    } else if (alu_) {
        req = alu_->next_redirect();
    }
    if (req.valid) {
        apply_redirect_invalidate(req.warp_id);
    }

    // THE STALL AND THE PULL READ THE SAME BIT. This guard reads the COMMITTED
    // pending slot — bit-for-bit what current_busy() exports to fetch, and
    // untouched by the redirect-invalidate above, which owns only the staged
    // slot. Fetch holds its output word for as long as that bit stands, so
    // gating the pull on what *survives* the redirect instead would let a
    // redirect that drops the pending entry consume a word fetch has already
    // decided to hold: the word would be enrolled here and presented again
    // next cycle, and the functional model executes at issue, so it would
    // execute twice. Reading the committed slot makes producer and consumer
    // structurally incapable of disagreeing about what was consumed.
    if (pending_.current().valid) {
        // Carried-forward pending: retry the buffer push (§4.2 decode
        // backpressure). Even when the retry succeeds, no new fetch output is
        // consumed this cycle — the committed busy state fetch observed still
        // reflects the stall, and the fetch output register is decoded only
        // once the stall has cleared. EBREAK carries here like any instruction
        // (spec §4.8: fault registration is at issue, not decode).
        //
        // The retry is qualified by the STAGED valid bit: a redirect naming
        // this warp dropped the entry above, and a retry off the committed bit
        // alone would push the flushed shadow instruction it left behind.
        if (pending_.next().valid &&
            !warps_[pending_.next().target_warp].instr_buffer.is_full()) {
            warps_[pending_.next().target_warp].instr_buffer.stage_push(
                pending_.next().entry);
            pending_.next_mut().valid = false;
        }
        return;
    }

    const auto& fetch_out = fetch_.current_output();
    if (!fetch_out) return;

    // Combinational redirect mask: fetch does not clear its committed output
    // mid-cycle when a redirect arrives (Q does not change between clock
    // edges). The doomed value still sits in fetch.current_output() this cycle;
    // skip it here. The synthesis encoding is "consumer ANDs its read of the
    // producer's Q with !redirect_for_this_warp." Fetch applies the same mask
    // (via req.targets()) in its own evaluate (gate + eligibility scan), so
    // the doomed output is invisible everywhere mid-cycle.
    if (req.targets(fetch_out->warp_id)) return;

    DecodedInstruction decoded = Decoder::decode(fetch_out->raw_instruction);

    // EBREAK is enrolled into the instruction buffer like any instruction
    // (spec §4.8, contract §1): fault registration happens at ISSUE, behind
    // the scheduler's branch-shadow gate, so a wrong-path EBREAK squashed by a
    // redirect flush never registers a panic. Decode has no fault role.
    BufferEntry entry;
    entry.decoded = decoded;
    entry.warp_id = fetch_out->warp_id;
    entry.pc = fetch_out->pc;
    entry.prediction = fetch_out->prediction;

    pending_.next_mut().entry = entry;
    pending_.next_mut().target_warp = fetch_out->warp_id;
    pending_.next_mut().valid = true;

    // Stage the pending->buffer push here in evaluate(). If the target warp's
    // buffer has room (committed state), the push is staged via
    // instr_buffer.stage_push and the pending_ staged-slot is cleared. The
    // per-warp instr_buffer.commit() called from TimingModel::tick() applies
    // the staged push at the cycle boundary, latching it alongside pending_'s
    // commit_all() flip. If the buffer is full, pending_ stays valid in the
    // staged slot and decode retries next cycle (seed_next() carries
    // pending_ forward).
    if (pending_.next().valid &&
        !warps_[pending_.next().target_warp].instr_buffer.is_full()) {
        warps_[pending_.next().target_warp].instr_buffer.stage_push(
            pending_.next().entry);
        pending_.next_mut().valid = false;
    }
}

void DecodeStage::commit() {
    // Latch the registered state. The double-buffered pending slot —
    // evaluate() wrote the staged value and already applied any
    // redirect-invalidate to it the same cycle the branch resolved. The
    // pending->buffer push is not done here. evaluate() stages the push via
    // instr_buffer.stage_push(); the per-warp commit driven from
    // TimingModel::tick() applies the staged push pop-then-push alongside
    // pending_'s flip.
    commit_all();
}

void DecodeStage::reset() {
    // reset_all() clears both the committed and staged slots of pending_
    // (back to its value-initialized state, valid=false).
    reset_all();
    redirect_override_.reset();
}

void DecodeStage::apply_redirect_invalidate(uint32_t warp_id) {
    // Called from the top of evaluate(), so it operates on the staged
    // pending slot — the slot evaluate() owns and commit() latches into the
    // committed slot before the pending->buffer push. Dropping the shadow
    // entry here prevents commit() from pushing it into the warp buffer.
    if (pending_.next().valid && pending_.next().target_warp == warp_id) {
        pending_.next_mut().valid = false;
    }
}

} // namespace gpu_sim
