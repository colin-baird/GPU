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

// One REGISTERED forward request slot; `valid` false is an empty slot.
struct PendingMemoryRequest {
    bool valid = false;
    uint32_t line_addr = 0;
    uint32_t mshr_id = 0;
};

// Abstract interface to one SM's external-memory port (spec §5.3.3, §5.6). The L1 cache
// and the copy engine are its requesters; every backend (fixed-latency, DRAMSim3, the
// port link and splitter, hbm_f2) implements it.
// Requests are REGISTERED forward slots (set_next_*_request) behind a COMBINATIONAL
// backward stall. Completions return on two cross-stage RegFifo<MemoryResponse>, read
// fills and write acks, owned and committed by whoever wires them in with
// set_response_queues(): TimingModel (commit_cross_stage_fifos()) for the SM's port; a
// MemPortLink or MemPortSplitter in front of a backend may substitute its own. The consumer
// reads current_*_front() (last cycle's committed entry) and claims it with stage_*_pop().
// A unit-test fixture drives a backend without TimingModel: its queue pointers may then be
// null, or point at fixture-owned RegFifos the fixture commits itself.
class ExternalMemoryInterface {
public:
    virtual ~ExternalMemoryInterface() = default;

    // The fabric-clock and DRAM-clock halves, called back to back in TimingModel::tick().
    // A dual-clock backend passes work between them through a RegFifo, so the crossing
    // costs one fabric cycle; a single-clock backend does all its work in evaluate_fabric().
    virtual void evaluate_fabric() = 0;
    virtual void evaluate_dram() = 0;
    virtual void commit() = 0;
    virtual void reset() = 0;

    // Both halves, for fixtures that drive a backend without TimingModel; the fixture then
    // commits the cross-stage FIFOs it owns.
    void evaluate() { evaluate_fabric(); evaluate_dram(); }

    // Wires the cross-stage completion FIFOs the backend stage_push()es onto; called once
    // by the owner before the first cycle.
    virtual void set_response_queues(RegFifo<MemoryResponse>* responses,
                                     RegFifo<MemoryResponse>* write_acks) = 0;

    // REGISTERED request submission: a request staged this cycle is admitted by the
    // backend's next evaluate. A read is always accepted; a write is staged only while
    // next_write_request_stall() is low.
    virtual void set_next_read_request(uint32_t line_addr, uint32_t mshr_id) = 0;
    virtual void set_next_write_request(uint32_t line_addr) = 0;
    // COMBINATIONAL backward stall, driven during the backend's evaluate and read by the
    // cache's write-buffer drain later in the same cycle.
    virtual bool next_request_stall() const = 0;
    // The backward stall qualified by the write's line. A single-port backend has one
    // stall for every address; the port splitter (spec §6.8) stalls only when that line's
    // channel cannot take the write or its posted-write bound is reached.
    virtual bool next_write_request_stall(uint32_t line_addr) const {
        (void)line_addr;
        return next_request_stall();
    }
    // COMBINATIONAL: true once a requester has staged a read into THIS cycle's one
    // read-request slot. The L1 and the copy engine share the slot (spec §5.3.4); the
    // engine stages a read only on cycles this reads false.
    virtual bool next_read_request_staged() const = 0;

    // Direct submission, bypassing the request slots: the unit-test path (requesters use
    // the slots). Returns false when the backend refuses the request.
    virtual bool submit_read(uint32_t line_addr, uint32_t mshr_id) = 0;
    virtual bool submit_write(uint32_t line_addr) = 0;

    // Read-fill completions. next_has_response() is an alias of current_has_response().
    virtual bool current_has_response() const = 0;
    bool next_has_response() const { return current_has_response(); }
    virtual const MemoryResponse& current_response_front() const = 0;
    virtual void stage_response_pop() = 0;

    // Write completions, on their own channel so the cache drains them every cycle
    // regardless of fill deferral (L1Cache::handle_responses).
    virtual bool current_has_write_ack() const = 0;
    virtual const MemoryResponse& current_write_ack_front() const = 0;
    virtual void stage_write_ack_pop() = 0;
    virtual size_t write_ack_count() const = 0;

    // Idle as the SM sees its port: no request staged, no read outstanding, no completion
    // unconsumed. The SM-local drain predicates read it (§6.5's DONE, §4.9.1's ready).
    virtual bool is_idle() const = 0;
    // Idle including what a port seam holds beyond the SM's view (spec §6.8's splitter
    // idle: uncompleted posted writes, staged commands, queued return beats); the
    // composition ANDs it into the per-SM drain. Equals is_idle() for a seamless backend.
    virtual bool current_port_idle() const { return is_idle(); }
    virtual size_t in_flight_count() const = 0;
    virtual size_t response_count() const = 0;

    // MEMORY boundary-capture hookup (memory_boundary_trace.h), observation only: null on
    // an unflagged run. The writer is owned by TimingModel.
    void set_boundary_trace(MemoryBoundaryTraceWriter* trace) {
        boundary_trace_ = trace;
    }
    // Called by the request producer on a cycle the stall held its drain: the schema
    // records a held requester, not a merely asserted stall.
    void trace_request_stall() {
        if (boundary_trace_ != nullptr) boundary_trace_->stage_request_stall();
    }

protected:
    // Forward-request and completion-pop capture hooks, shared by every backend.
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

// Single-clock fixed-latency backend: a read completes `latency` cycles after admission,
// a write `write_latency` cycles after: the single port, or each splitter channel, of the
// `fixed` backend. The request slots are PulseRegs, empty on any cycle the requester
// stages nothing; evaluate_fabric() admits last cycle's requests. The stage is never
// gated, so its registered state needs no seed.
class FixedLatencyMemory : public ExternalMemoryInterface, public RegisteredStage {
public:
    // `latency`: read fill cycles. `write_latency`: cycles from a write's admission to its
    // completion, 0 meaning `latency`; a posted write completes at its final accepted beat
    // (spec §5.6.1). `write_port_hold`: cycles a write burst holds the port from admission,
    // so writes leave one burst per `write_port_hold + 1` cycles; 0 is an unoccupied port
    // (one write per cycle), the form behind a splitter, which models the face itself.
    FixedLatencyMemory(uint32_t latency, Stats& stats, uint32_t write_latency = 0,
                       uint32_t write_port_hold = 0);

    void evaluate_fabric() override;
    void evaluate_dram() override {}
    void commit() override;
    void reset() override;

    void set_response_queues(RegFifo<MemoryResponse>* responses,
                             RegFifo<MemoryResponse>* write_acks) override {
        mem_responses_ = responses;
        mem_write_acks_ = write_acks;
    }

    void set_next_read_request(uint32_t line_addr, uint32_t mshr_id) override;
    void set_next_write_request(uint32_t line_addr) override;
    // Asserted while a write burst holds the port; in_flight_ itself is unbounded.
    bool next_request_stall() const override { return request_stall_.value(); }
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
    // Cycles the current write burst still holds the port, counting this cycle: loaded
    // with write_port_hold_ at a write's admission, decremented once per cycle.
    Reg<uint32_t> wr_port_left_;
    // Admitted requests counting down to completion, in admission order.
    Reg<std::deque<MemoryRequest>> in_flight_;
    RegFifo<MemoryResponse>* mem_responses_ = nullptr;  // back-pointer: owner-committed
    RegFifo<MemoryResponse>* mem_write_acks_ = nullptr; // back-pointer: owner-committed
    // The REGISTERED request slots.
    PulseReg<PendingMemoryRequest> read_request_;
    PulseReg<PendingMemoryRequest> write_request_;
    // The backward stall, driven every evaluate_fabric() from wr_port_left_.
    Wire<bool> request_stall_;
};

} // namespace gpu_sim
