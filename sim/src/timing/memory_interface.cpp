#include "gpu_sim/timing/memory_interface.h"

namespace gpu_sim {

FixedLatencyMemory::FixedLatencyMemory(uint32_t latency, Stats& stats,
                                       uint32_t write_latency, uint32_t write_port_hold)
    : latency_(latency),
      write_latency_(write_latency == 0 ? latency : write_latency),
      write_port_hold_(write_port_hold),
      stats_(stats) {
    // The completion queues belong to the owner and are not enrolled here.
    register_state(&read_request_, &write_request_, &in_flight_, &wr_port_left_);
}

bool FixedLatencyMemory::submit_read(uint32_t line_addr, uint32_t mshr_id) {
    // The request is visible to is_idle() and evaluate_fabric() after the next commit().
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
    // Counted at staging, as submit_read counts at submission.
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
    // Admit last cycle's staged requests into in_flight_.
    auto& in_flight = in_flight_.next_mut();
    // Port occupancy: this cycle spends one cycle of the burst in progress and a write
    // admitted this cycle starts its own. The producer reads the post-admission occupancy,
    // so writes are admitted at most one per write_port_hold_ + 1 cycles.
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

    // Every entry whose countdown reached zero completes, in admission order. A shorter
    // write latency lets a posted write complete past an older read; reads never reorder
    // among themselves.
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
    commit_all();
}

void FixedLatencyMemory::reset() {
    reset_all();
    request_stall_.reset();
}

} // namespace gpu_sim
