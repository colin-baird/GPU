#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/memory_boundary_trace.h"
#include "gpu_sim/timing/reg.h"
#include <deque>

namespace gpu_sim {

struct MemoryRequest {
    uint32_t line_addr = 0;
    uint32_t mshr_id = 0;
    bool is_write = false;
    uint32_t cycles_remaining = 0;
};

struct MemoryResponse {
    uint32_t line_addr = 0;
    uint32_t mshr_id = 0;
    bool is_write = false;
};

// REGISTERED forward request slots.
struct PendingMemoryRequest {
    bool valid = false;
    uint32_t line_addr = 0;
    uint32_t mshr_id = 0;
};

// Abstract interface to external memory. The cache talks to this surface and
// is agnostic to the underlying timing model (fixed-latency, DRAMSim3, ...).
//
// The response / write-ack queues are cross-stage FIFOs touched by both the
// memory backend (producer) and the cache (consumer), owned by TimingModel
// as RegFifo<MemoryResponse> and committed in the dedicated ungated
// cross-stage pass. The interface accessors below model the RTL-faithful
// current()/stage_pop() shape: the cache reads current_response_front()
// (last cycle's committed completion, the natural one-cycle FIFO latency a
// real hardware FIFO presents) and calls stage_response_pop() to claim it;
// the staged pop applies at the cross-stage FIFO commit.
// set_response_queues() wires the TimingModel-owned RegFifos into the
// backend so the backend's evaluate() can stage_push().
class ExternalMemoryInterface {
public:
    virtual ~ExternalMemoryInterface() = default;

    // Evaluate is split into a fabric-clock half and a DRAM-clock half so
    // the DRAMSim3 backend can sequence them at independent positions in
    // TimingModel::tick()'s sweep, surfacing the natural one-fabric-cycle
    // CDC traversal latency through the TimingModel-owned request_fifo_.
    // FixedLatencyMemory does all its work in evaluate_fabric() and
    // overrides evaluate_dram() as a no-op (single-clock backend; no CDC).
    virtual void evaluate_fabric() = 0;
    virtual void evaluate_dram() = 0;
    virtual void commit() = 0;
    virtual void reset() = 0;

    // Convenience wrapper for test fixtures / call sites that drive the
    // backend manually (no TimingModel sweep). Runs both halves
    // back-to-back, then the caller is responsible for committing any
    // cross-stage FIFO it owns (for DRAMSim3 fixtures, the local
    // RegFifo<DRAMSim3PendingChunk>) so the DRAM-side reads of
    // request_fifo_.current() see the fabric-side pushes one tick later
    // — same CDC discipline TimingModel::tick() enforces.
    void evaluate() { evaluate_fabric(); evaluate_dram(); }

    // Cross-stage response FIFO back-pointers. Set once at TimingModel
    // construction (backends wire their evaluate-time stage_push() onto
    // these). Both pointers may be nullptr for unit-test fixtures that
    // exercise the backend in isolation (those tests own local RegFifos
    // and commit them directly, mirroring the addr-gen-fifo fixture
    // pattern).
    virtual void set_response_queues(RegFifo<MemoryResponse>* responses,
                                     RegFifo<MemoryResponse>* write_acks) = 0;

    // REGISTERED request submission. Cache writes via set_next_*_request
    // gated on !next_request_stall(); commit() flips next_ → current_;
    // evaluate() at the next cycle drains current_* into in_flight_ and
    // proceeds with normal latency progression. Acceptance is guaranteed
    // when the stall is clear at submission time.
    virtual void set_next_read_request(uint32_t line_addr, uint32_t mshr_id) = 0;
    virtual void set_next_write_request(uint32_t line_addr) = 0;
    // COMBINATIONAL backward stall — reads end-of-cycle queue/FIFO state.
    // Cache reads same-cycle (cache.evaluate runs before mem_if.evaluate
    // in tick order; cache reads the value mem_if produced last cycle).
    virtual bool next_request_stall() const = 0;
    // The same backward stall, qualified by the line the write would name.
    // A single-port backend has one stall for every address; a backend that
    // fans one port across channels (spec §6.8's port splitter) stalls a
    // write only when the channel that line maps to cannot take it, or when
    // its posted-write bound holds every new burst. The cache asks this form
    // for its write-buffer head; the address-blind form remains the
    // backends' own stall producer.
    virtual bool next_write_request_stall(uint32_t line_addr) const {
        (void)line_addr;
        return next_request_stall();
    }
    // COMBINATIONAL backward peek at THIS cycle's read-request slot: true
    // once a requester has staged a read into it. There is exactly one
    // registered read-request slot per cycle and two clients share it
    // (spec §5.3.4): the L1 takes it whenever it wants it, and the copy
    // engine — which evaluates after the cache/mem_if block — stages a read
    // only on cycles this reads false. Asserted == blocking for the engine,
    // matching the polarity of every other backward stall on this surface.
    virtual bool next_read_request_staged() const = 0;

    // Direct synchronous API. Test-direct path: tests that exercise mem_if
    // in isolation (test_dramsim3_memory, test_timing_components) push
    // requests straight into in_flight_ via these calls. Production cache
    // uses set_next_*_request on miss / write-buffer drain paths.
    virtual bool submit_read(uint32_t line_addr, uint32_t mshr_id) = 0;
    virtual bool submit_write(uint32_t line_addr) = 0;

    // Peek + staged-pop on the cross-stage response FIFO. The cache calls
    // these during its own evaluate() — earlier in the tick sweep than
    // mem_if.evaluate() runs — so the read is against committed state from
    // the end of the previous cycle. stage_response_pop() stages the pop;
    // it applies at the cross-stage FIFO commit. next_has_response() is
    // preserved as an alias for backward compatibility.
    virtual bool current_has_response() const = 0;
    bool next_has_response() const { return current_has_response(); }
    virtual const MemoryResponse& current_response_front() const = 0;
    virtual void stage_response_pop() = 0;

    // Separate write-ack channel. External memory delivers write
    // completions here, NOT on the read-fill response queue, so the cache
    // drains them unconditionally every cycle regardless of fill deferral;
    // the drained ack carries no cache-side accounting and is the durability
    // signal kernel completion waits on (spec 5.6.1).
    // Same cross-stage discipline as the response channel.
    virtual bool current_has_write_ack() const = 0;
    virtual const MemoryResponse& current_write_ack_front() const = 0;
    virtual void stage_write_ack_pop() = 0;
    virtual size_t write_ack_count() const = 0;

    // Idle as the SM sees its port: no request staged, no read outstanding,
    // no completion waiting to be consumed. This is the term the SM-local
    // drain predicates read (§6.5's DONE, §4.9.1's grid-barrier ready).
    virtual bool is_idle() const = 0;
    // Idle including the state a port seam holds beyond the SM's view —
    // spec §6.8's splitter idle: posted writes the channels have not yet
    // completed, staged commands, queued return beats. The multi-SM
    // composition ANDs this into the per-SM drain at the seam. A backend
    // with no seam state of its own is fully idle exactly when it is idle.
    virtual bool current_port_idle() const { return is_idle(); }
    virtual size_t in_flight_count() const = 0;
    virtual size_t response_count() const = 0;

    // MEMORY boundary-capture hookup (memory_boundary_trace.h). OBSERVATION
    // ONLY: the pointer is null on an unflagged run and every hook below is a
    // single null test. Wired once at TimingModel construction; the writer is
    // owned there, this is a back-pointer.
    void set_boundary_trace(MemoryBoundaryTraceWriter* trace) {
        boundary_trace_ = trace;
    }
    // The backward stall, observed by the request producer on a cycle its
    // drain was held. Called by the producer (not by the backend) because
    // "the stall was asserted" and "a requester was held by it" are different
    // facts, and the schema records the second.
    void trace_request_stall() {
        if (boundary_trace_ != nullptr) boundary_trace_->stage_request_stall();
    }

protected:
    // Forward-request and completion-pop hooks, shared by every backend so
    // the capture cannot drift between them.
    void trace_read_request(uint32_t line_addr, uint32_t id) {
        if (boundary_trace_ != nullptr) {
            boundary_trace_->stage_read_request(line_addr, id);
        }
    }
    void trace_write_request(uint32_t line_addr) {
        if (boundary_trace_ != nullptr) {
            boundary_trace_->stage_write_request(line_addr);
        }
    }
    void trace_read_response(uint32_t line_addr, uint32_t id) {
        if (boundary_trace_ != nullptr) {
            boundary_trace_->stage_read_response(line_addr, id);
        }
    }
    void trace_write_ack(uint32_t line_addr) {
        if (boundary_trace_ != nullptr) boundary_trace_->stage_write_ack(line_addr);
    }

    MemoryBoundaryTraceWriter* boundary_trace_ = nullptr;  // back-pointer: sim-instrumentation
};

// Original behavior: every request completes after exactly `latency` cycles.
//
// The REGISTERED request slots are wrapped as
// PulseReg<PendingMemoryRequest>. PulseReg::commit() flips current_ = next_
// and ALSO resets next_ to T{} after the flip, so a cycle on which the
// cache does not stage a fresh request latches T{} into current_ at the
// next commit. evaluate() reads current() (last cycle's request, if any)
// and drains it into in_flight_; no mid-cycle Q write.
//
// The response / write-ack queues are cross-stage RegFifo<MemoryResponse>
// owned by TimingModel (peer of the cache, not a member of mem_if), wired
// via set_response_queues() and committed in
// TimingModel::commit_cross_stage_fifos(). in_flight_ is internal to
// FixedLatencyMemory (no cross-class consumer) and is wrapped as
// Reg<std::deque<MemoryRequest>> enrolled in mem_if's own RegisteredStage.
// FixedLatencyMemory is never gated, so no seed_next() is required: the
// mutation surface is `in_flight_.next_mut()` and commit() flips at the
// cycle boundary (next cycle's evaluate sees the committed survivors).
class FixedLatencyMemory : public ExternalMemoryInterface, public RegisteredStage {
public:
    // `latency` is the read fill latency; `write_latency` the cycles from a
    // write's admission to its completion — 0 means the read latency (the
    // test-fixture default). Avalon-MM posts writes (spec §5.6.1): a write
    // is complete when the port accepts its burst's final beat, a small
    // constant unrelated to the read path. The single port's admission
    // stands for the SM-side transport's command register, so its write
    // completes `LINE_BEATS` cycles later (the wrapper's command rank plus
    // the beats after the first); a per-channel slave behind a port
    // splitter completes one its own constant after admission (spec §6.8).
    // `write_port_hold` is the burst's occupancy of the single port: for
    // that many cycles from a write's admission the backward stall holds
    // the next write in the producer's buffer, so writes leave the port one
    // burst per `write_port_hold + 1` cycles — the transport's own cadence
    // (the next record is taken on the cycle the last beat is accepted). 0
    // means an unoccupied port (one write per cycle: the fixture and
    // splitter-channel form, where the splitter models the face itself).
    FixedLatencyMemory(uint32_t latency, Stats& stats, uint32_t write_latency = 0,
                       uint32_t write_port_hold = 0);

    // Single-clock backend — all work happens in evaluate_fabric();
    // evaluate_dram() is a no-op. Keeps the surface uniform across backends.
    void evaluate_fabric() override;
    void evaluate_dram() override {}
    void commit() override;
    void reset() override;

    // Wire the TimingModel-owned cross-stage response / write-ack RegFifos.
    // Either pointer may be nullptr in unit-test fixtures (those own a
    // local RegFifo and commit it explicitly, mirroring the addr-gen-fifo
    // pattern).
    void set_response_queues(RegFifo<MemoryResponse>* responses,
                             RegFifo<MemoryResponse>* write_acks) override {
        mem_responses_ = responses;
        mem_write_acks_ = write_acks;
    }

    // REGISTERED forward request path.
    void set_next_read_request(uint32_t line_addr, uint32_t mshr_id) override;
    void set_next_write_request(uint32_t line_addr) override;
    // The COMBINATIONAL backward stall: asserted while a write burst holds
    // the port (`write_port_hold` cycles from its admission), false
    // otherwise — the in_flight_ deque itself is unbounded. Driven by
    // evaluate_fabric(), which runs before the cache's write-buffer drain
    // in the tick order, so the drain reads this cycle's occupancy.
    bool next_request_stall() const override { return request_stall_.value(); }
    // Same-cycle peek at the staged read-request slot (spec §5.3.4). The
    // PulseReg defaults to T{} every cycle, so `next().valid` is exactly
    // "a requester has claimed the slot this cycle".
    bool next_read_request_staged() const override {
        return read_request_.next().valid;
    }

    bool submit_read(uint32_t line_addr, uint32_t mshr_id) override;
    bool submit_write(uint32_t line_addr) override;

    bool current_has_response() const override {
        return mem_responses_ && !mem_responses_->current_empty();
    }
    const MemoryResponse& current_response_front() const override {
        return mem_responses_->current_front();
    }
    void stage_response_pop() override {
        if (!mem_responses_ || mem_responses_->current_empty()) return;
        const MemoryResponse& resp = mem_responses_->current_front();
        trace_read_response(resp.line_addr, resp.mshr_id);
        mem_responses_->stage_pop();
    }
    bool current_has_write_ack() const override {
        return mem_write_acks_ && !mem_write_acks_->current_empty();
    }
    const MemoryResponse& current_write_ack_front() const override {
        return mem_write_acks_->current_front();
    }
    void stage_write_ack_pop() override {
        if (!mem_write_acks_ || mem_write_acks_->current_empty()) return;
        trace_write_ack(mem_write_acks_->current_front().line_addr);
        mem_write_acks_->stage_pop();
    }
    size_t write_ack_count() const override {
        return mem_write_acks_ ? mem_write_acks_->current_size() : 0u;
    }
    bool is_idle() const override {
        return in_flight_.current().empty() && wr_port_left_.current() == 0
               && (!mem_responses_ || mem_responses_->current_empty())
               && (!mem_write_acks_ || mem_write_acks_->current_empty())
               && !read_request_.current().valid && !read_request_.next().valid
               && !write_request_.current().valid && !write_request_.next().valid;
    }
    size_t in_flight_count() const override { return in_flight_.current().size(); }
    size_t response_count() const override {
        return mem_responses_ ? mem_responses_->current_size() : 0u;
    }

private:
    uint32_t latency_;          // config
    uint32_t write_latency_;    // config
    uint32_t write_port_hold_;  // config
    Stats& stats_;              // config (back-pointer)
    // Cycles the current write burst still holds the port, counting this
    // cycle's beat: loaded with write_port_hold_ at a write's admission and
    // decremented once per cycle. Registered so the stall it drives is a
    // committed level the producer reads.
    Reg<uint32_t> wr_port_left_;
    // Internal in-flight queue. Mutated only by FixedLatencyMemory; no
    // cross-class consumer. Wrapped as Reg<std::deque<T>> and enrolled in
    // this stage's RegisteredStage (ungated — FixedLatencyMemory has no
    // writeback-stall gate). evaluate() mutates in_flight_.next_mut() in
    // place (decrement cycles_remaining, pop completions, push from
    // current_*_request_). commit_all() flips next_ -> current_; subsequent
    // cycles' evaluate sees the committed survivors (since Reg::commit sets
    // current_=next_, the next cycle's mutation begins from the post-commit
    // state, no seed needed).
    Reg<std::deque<MemoryRequest>> in_flight_;
    // Back-pointers to the TimingModel-owned cross-stage response /
    // write-ack RegFifos. The FIFOs are peers of FixedLatencyMemory and
    // L1Cache (committed in TimingModel::commit_cross_stage_fifos()), not
    // members of either, borrowing the WarpState[] ownership pattern.
    // nullptr-tolerant for unit-test fixtures that own a local RegFifo and
    // commit it directly.
    RegFifo<MemoryResponse>* mem_responses_ = nullptr;  // back-pointer: committed at TimingModel::commit_cross_stage_fifos().
    RegFifo<MemoryResponse>* mem_write_acks_ = nullptr; // back-pointer: committed at TimingModel::commit_cross_stage_fifos().
    // PulseReg<T> request slots. Default to T{} each cycle via
    // PulseReg::commit()'s post-flip reset; cache overrides by calling
    // set_next_*_request during its evaluate.
    PulseReg<PendingMemoryRequest> read_request_;
    PulseReg<PendingMemoryRequest> write_request_;
    // COMBINATIONAL backward stall: the write port's occupancy, driven every
    // evaluate_fabric() (false with an unoccupied port). Kept on this backend
    // (rather than on the abstract base) so the abstract surface stays
    // primitive-free and every backend owns its own stall producer-side wire.
    Wire<bool> request_stall_;
};

} // namespace gpu_sim
