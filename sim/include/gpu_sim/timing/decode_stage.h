#pragma once

#include "gpu_sim/timing/pipeline_stage.h"
#include "gpu_sim/timing/fetch_stage.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/decoder.h"
#include <optional>

namespace gpu_sim {

// The §4.2 decode stage: ONE pipeline rank between the fetch register and
// the buffer write, plus the pending slot that holds an entry the buffer
// refused. A word standing in the fetch register during cycle N is decoded
// into the rank at N's edge and pushed into its warp's instruction buffer at
// N+1's edge — two registered edges, fetch register -> rank -> buffer.
//
// THE STALL, THE PULL AND THE HOLD ARE THE SAME BIT. The rank loads from the
// fetch register exactly when `fd_take = fetch live && !busy`, where `busy` is
// the pending slot's COMMITTED valid bit — the same bit `current_busy()`
// exports to fetch as its backpressure. While it stands the rank holds, fetch
// holds its live word, and only the pending slot moves (retrying its push);
// producer and consumer read the same flop, so a word can be neither lost
// nor enrolled twice.
//
// The rank's occupant drains in every cycle `busy` is clear — pushed,
// refused into the pending slot (buffer full), or dropped by the redirect —
// which is the same set of cycles in which the rank can be loaded, so the
// load and the drain never collide.
//
// No fault role — `EBREAK` (and `INVALID`) are enrolled like any instruction;
// fault registration happens at issue (spec §4.8).
class DecodeStage : public PipelineStage, public RegisteredStage {
public:
    DecodeStage(WarpState* warps, FetchStage& fetch);

    // Explicit double-buffering for the two staging slots (both are genuine
    // carry-forward state: the rank holds under backpressure, the pending
    // slot holds until its push lands). seed_next() seeds the staged slots
    // from the committed ones at the top of the tick, making the
    // "staged == committed on entry to evaluate()" precondition explicit and
    // sweep-order-independent. Called at the top of TimingModel::tick()
    // alongside the other stages' seed_next().
    void seed_next();
    void evaluate() override;
    void commit() override;
    void reset() override;

    // The warp whose entry stands in the pending slot (committed).
    std::optional<uint32_t> current_pending_warp() const {
        if (!pending_.current().valid) return std::nullopt;
        return pending_.current().target_warp;
    }
    // The warp whose word stands in the rank (committed). Fetch counts it in
    // §4.2's in-flight term.
    std::optional<uint32_t> current_rank_warp() const {
        if (!rank_.current().valid) return std::nullopt;
        return rank_.current().target_warp;
    }
    // Snapshot helpers (trace).
    const BufferEntry* pending_entry() const {
        return pending_.current().valid ? &pending_.current().entry : nullptr;
    }
    const BufferEntry* current_rank_entry() const {
        return rank_.current().valid ? &rank_.current().entry : nullptr;
    }

    // Back-pressure (REGISTERED + back-pressure direction): true when
    // decode cannot accept a new fetch output this cycle — the pending
    // slot's committed valid bit. evaluate() mutates only the staged slots,
    // so this accessor returns genuinely committed state regardless of
    // evaluate-sweep order — the prerequisite for the back-to-front sweep.
    bool current_busy() const { return pending_.current().valid; }

    // Test hook: explicit override of the registered redirect for unit tests
    // that drive DecodeStage in isolation. When set, evaluate() uses it in
    // place of fetch_.current_redirect() — the redirect standing THIS cycle.
    void set_redirect_request_override(bool valid, uint32_t warp_id) {
        RedirectRequest req;
        req.valid = valid;
        req.warp_id = warp_id;
        // target_pc is unused by DecodeStage's redirect handling.
        redirect_override_ = req;
    }
    void clear_redirect_request_override() {
        redirect_override_.reset();
    }

private:
    // One staging slot: a decoded entry and the warp it belongs to.
    struct Staged {
        BufferEntry entry;
        uint32_t target_warp = 0;
        bool valid = false;
    };

    WarpState* warps_;                  // back-pointer
    FetchStage& fetch_;                 // back-pointer

    // The rank: the word being decoded, loaded from the fetch register.
    Reg<Staged> rank_;
    // The pending slot: an entry the buffer refused, retried until it lands.
    // Its committed valid bit IS the backpressure fetch reads.
    Reg<Staged> pending_;

    // Test hook field.
    std::optional<RedirectRequest> redirect_override_;  // test-only-override
};

} // namespace gpu_sim
