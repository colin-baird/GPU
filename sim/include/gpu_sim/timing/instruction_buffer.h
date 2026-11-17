#pragma once

#include "gpu_sim/timing/branch_predictor.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/trace_event.h"

namespace gpu_sim {

struct BufferEntry {
    DecodedInstruction decoded;
    uint32_t warp_id;
    uint32_t pc;
    BranchPrediction prediction;
};

// Per-warp instruction buffer between decode and the scheduler (spec §4.2).
// Push (decode), pop (scheduler) and flush (fetch's redirect, through the
// TimingModel-owned flush wire) are staged during evaluate and applied by
// commit(bool), called once per warp per cycle from TimingModel::tick()'s
// commit phase. A flush wins over a same-cycle push and pop; otherwise commit
// applies pop-then-push. is_full() reads committed occupancy, with no
// same-cycle pop credit. push(), pop() and flush() apply immediately and are
// for test fixtures only.
class InstructionBuffer {
public:
    explicit InstructionBuffer(uint32_t depth) : max_depth_(depth) {}

    // Committed-state reads.
    bool is_full() const { return entries_.current_size() >= max_depth_; }
    bool is_empty() const { return entries_.current_empty(); }
    uint32_t size() const { return static_cast<uint32_t>(entries_.current_size()); }
    uint32_t capacity() const { return max_depth_; }
    const BufferEntry& front() const { return entries_.current_front(); }
    // The i-th oldest committed entry (0 = front()); the scheduler reads
    // entries 0 and 1, the two-entry head face of spec §4.2.
    const BufferEntry& entry(std::size_t i) const { return entries_.current()[i]; }

    // A push that would exceed capacity (committed size plus staged pushes) is
    // dropped; decode's is_full() check keeps that from happening.
    void stage_push(const BufferEntry& entry) {
        if (entries_.current_size() + entries_.pushes_staged() < max_depth_) {
            entries_.stage_push(entry);
        }
    }

    void stage_pop() { entries_.stage_pop(); }

    // A flush clears the committed entries and discards the staged ops.
    void commit(bool flush_request = false) {
        if (flush_request) {
            entries_.reset();
            return;
        }
        entries_.commit();
    }

    // Test-only: immediate push.
    void push(const BufferEntry& entry) {
        if (entries_.current_size() < max_depth_) {
            entries_.stage_push(entry);
            entries_.commit();
        }
    }

    // Test-only: immediate pop.
    void pop() {
        if (!entries_.current_empty()) {
            entries_.stage_pop();
            entries_.commit();
        }
    }

    // Test-only: immediate flush.
    void flush() { entries_.reset(); }
    void reset() { entries_.reset(); }

private:
    uint32_t max_depth_;  // config
    // The class stays movable (it lives in std::vector<WarpState>), so it is
    // not a RegisteredStage and commit(bool) drives this FIFO.
    RegFifo<BufferEntry> entries_;  // timing-naming-allow: driven by commit(bool)
};

} // namespace gpu_sim
