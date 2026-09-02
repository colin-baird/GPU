#include "gpu_sim/timing/memory_interface.h"

namespace gpu_sim {

FixedLatencyMemory::FixedLatencyMemory(uint32_t latency, Stats& stats,
                                       uint32_t write_latency, uint32_t write_port_hold)
    : latency_(latency),
      write_latency_(write_latency == 0 ? latency : write_latency),
      write_port_hold_(write_port_hold),
      stats_(stats) {
    // The REGISTERED request slots are PulseReg<PendingMemoryRequest>.
    // Enrolled in register_state so commit_all() / reset_all() drive them
    // uniformly. FixedLatencyMemory is NOT in TimingModel::tick()'s seed
    // phase — the default-to-T{} mechanism is PulseReg::commit()'s own
    // internal `next_ = T{}` reset after the current_ = next_ flip (see
    // reg.h).
    //
    // in_flight_ is Reg<std::deque<>> and joins the registered set so
    // commit_all() flips next_ -> current_ uniformly. The response /
    // write-ack queues are TimingModel-owned cross-stage RegFifos wired via
    // set_response_queues and committed in
    // TimingModel::commit_cross_stage_fifos() — never enrolled here.
    register_state(&read_request_, &write_request_, &in_flight_, &wr_port_left_);
}

bool FixedLatencyMemory::submit_read(uint32_t line_addr, uint32_t mshr_id) {
    // Test-direct path: pushes into in_flight_ at submission time.
    // Production cache uses set_next_read_request + commit + evaluate to
    // model the REGISTERED 1-cycle admission.
    //
    // in_flight_ is Reg<std::deque>. Pushes target next_mut(); state becomes
    // observable via current() after the next commit. Test fixtures that
    // bypass tick() interpose mem_if.commit() so submit_read+is_idle /
    // submit_read+evaluate see the committed in-flight count.
    MemoryRequest req;
    req.line_addr = line_addr;
    req.mshr_id = mshr_id;
    req.is_write = false;
    req.cycles_remaining = latency_;
    in_flight_.next_mut().push_back(req);
    stats_.external_memory_reads++;
    return true;
}

bool FixedLatencyMemory::submit_write(uint32_t line_addr) {
    MemoryRequest req;
    req.line_addr = line_addr;
    req.mshr_id = 0;
    req.is_write = true;
    req.cycles_remaining = write_latency_;
    in_flight_.next_mut().push_back(req);
    stats_.external_memory_writes++;
    return true;
}

void FixedLatencyMemory::set_next_read_request(uint32_t line_addr, uint32_t mshr_id) {
    auto& rr = read_request_.next_mut();
    rr.valid = true;
    rr.line_addr = line_addr;
    rr.mshr_id = mshr_id;
    // Stats increment at submit time (consistent with submit_read).
    stats_.external_memory_reads++;
    trace_read_request(line_addr, mshr_id);
}

void FixedLatencyMemory::set_next_write_request(uint32_t line_addr) {
    auto& wr = write_request_.next_mut();
    wr.valid = true;
    wr.line_addr = line_addr;
    stats_.external_memory_writes++;
    trace_write_request(line_addr);
}

void FixedLatencyMemory::evaluate_fabric() {
    // Memoryless-consumer pattern: read committed slot, drain into in_flight_.
    // No mid-cycle Q write — PulseReg's seed-to-T{} at the top of the next
    // tick will default the slot to invalid; the cache must explicitly stage
    // a new request via set_next_*_request to keep the slot live.
    //
    // in_flight_ is Reg<std::deque>. All mutations target next_mut(); the
    // per-entry cycles_remaining decrement and the head-pop on completion
    // run in place on next_mut(). commit_all() flips at end of tick.
    auto& in_flight = in_flight_.next_mut();
    // The write port's burst occupancy: this cycle spends one beat of the
    // burst in progress, and a write admitted this cycle starts its own. The
    // stall the producer reads this cycle is the post-admission occupancy,
    // which is what holds the next record until the cycle the last beat is
    // accepted (the transport takes the next record on that cycle, so it is
    // admitted here the cycle after).
    uint32_t port_left = wr_port_left_.current();
    if (port_left > 0) --port_left;
    if (write_request_.current().valid) port_left = write_port_hold_;
    wr_port_left_.set_next(port_left);
    request_stall_.drive(port_left > 0);
    if (read_request_.current().valid) {
        const auto& cr = read_request_.current();
        MemoryRequest req;
        req.line_addr = cr.line_addr;
        req.mshr_id = cr.mshr_id;
        req.is_write = false;
        req.cycles_remaining = latency_;
        in_flight.push_back(req);
    }
    if (write_request_.current().valid) {
        const auto& cw = write_request_.current();
        MemoryRequest req;
        req.line_addr = cw.line_addr;
        req.mshr_id = 0;
        req.is_write = true;
        req.cycles_remaining = write_latency_;
        in_flight.push_back(req);
    }

    for (auto& req : in_flight) {
        req.cycles_remaining--;
    }

    // Every entry whose countdown reached zero completes this cycle, in
    // admission order. With one latency for both kinds the queue completes
    // strictly from the head; a shorter write latency lets a posted write
    // complete past an older read still counting down, which is the posted
    // write's contract and never reorders reads among themselves.
    for (auto it = in_flight.begin(); it != in_flight.end();) {
        if (it->cycles_remaining != 0) {
            ++it;
            continue;
        }
        const MemoryRequest& req = *it;
        MemoryResponse resp;
        resp.line_addr = req.line_addr;
        resp.mshr_id = req.mshr_id;
        resp.is_write = req.is_write;
        // Completions stage onto the TimingModel-owned cross-stage RegFifos
        // via stage_push(). The cross-stage commit pass applies the push
        // atomically with the cache's stage_pop(); the consumer
        // (cache.handle_responses) reads current_response_front() — last
        // cycle's committed completion — the natural one-cycle FIFO latency
        // a real hardware FIFO presents. Reads complete onto the response
        // queue; writes complete onto the separate write-ack channel the
        // cache drains unconditionally.
        if (req.is_write) {
            if (mem_write_acks_) mem_write_acks_->stage_push(resp);
        } else {
            stats_.external_read_latency_total += latency_;
            stats_.external_read_latency_count++;
            if (mem_responses_) mem_responses_->stage_push(resp);
        }
        it = in_flight.erase(it);
    }
}

void FixedLatencyMemory::commit() {
    // commit_all() flips next_ -> current_ on the
    // PulseReg<PendingMemoryRequest> slots, and PulseReg::commit() also
    // resets next_ to T{} after the flip — so no tail set_next(T{}) is
    // needed. A cycle on which the cache does not re-stage a request latches
    // T{} into current_ at the next commit.
    //
    // commit_all() also flips in_flight_'s Reg<std::deque>. The cross-stage
    // response / write-ack FIFOs are committed by
    // TimingModel::commit_cross_stage_fifos() — not here, because the
    // cross-stage role precludes enrollment in any single stage's commit.
    commit_all();
}

void FixedLatencyMemory::reset() {
    // reset_all() clears both current_ AND next_ for every enrolled Reg,
    // including in_flight_'s Reg<std::deque>. The cross-stage response /
    // write-ack RegFifos are owned by TimingModel and reset there.
    reset_all();
    request_stall_.reset();
}

} // namespace gpu_sim
