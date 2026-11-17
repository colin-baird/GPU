#pragma once

#include "gpu_sim/timing/pipeline_stage.h"
#include "gpu_sim/timing/fetch_stage.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/decoder.h"
#include <optional>

namespace gpu_sim {

// The §4.2 decode stage: one rank between the fetch register and the buffer
// write (fetch register -> rank -> buffer, two registered edges), plus the
// pending slot that holds an entry the buffer refused and retries its push.
//
// The stall, the pull and the hold are one bit, the pending slot's committed
// valid (`current_busy()`): the rank loads (`live && !busy`) and drains (pushed
// or refused into pending) only while it is clear, the redirect dropping it
// either way, and fetch holds its live word only while it stands, so a word is
// neither lost nor enrolled twice. No fault role: EBREAK and INVALID are
// enrolled like any instruction (spec §4.8).
class DecodeStage : public PipelineStage, public RegisteredStage {
public:
    DecodeStage(WarpState* warps, FetchStage& fetch);

    // Both slots carry forward (the rank holds under backpressure, the
    // pending slot until its push lands), so the stage is seeded each tick.
    void seed_next();
    void evaluate() override;
    void commit() override;
    void reset() override;

    // The warp whose entry stands in the pending slot (committed).
    std::optional<uint32_t> current_pending_warp() const {
        if (!pending_.current().valid) return std::nullopt;
        return pending_.current().target_warp;
    }
    // The warp whose word stands in the rank (committed); part of fetch's
    // in-flight count.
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

    // REGISTERED back-pressure to fetch: decode takes no word this cycle.
    bool current_busy() const { return pending_.current().valid; }

    // Test hook: replaces fetch_.current_redirect(), the redirect standing
    // this cycle.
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
    Reg<Staged> pending_;

    std::optional<RedirectRequest> redirect_override_;  // test-only-override
};

} // namespace gpu_sim
