#include "gpu_sim/timing/mem_port_link.h"

#include "gpu_sim/timing/hbm_f2.h"
#include "gpu_sim/timing/mem_port_splitter.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace gpu_sim {

void MemPortLink::check_params(const Params& params) {
    if (params.stages < 1) {
        throw std::invalid_argument("MemPortLink: stages (soc_link_stages) must be >= 1");
    }
    if (params.stop_at < 1) {
        throw std::invalid_argument("MemPortLink: stop_at (soc_link_stop_at) must be >= 1");
    }
    // The RTL's headroom guard: every beat in the ranks when the stop rises,
    // and every one the SM sends before it sees the stop, fits. Computed in
    // 64 bits so no input can wrap it.
    if (static_cast<uint64_t>(params.fifo_depth) <
        static_cast<uint64_t>(params.stop_at) + 2ull * params.stages + 1ull) {
        throw std::invalid_argument(
            "MemPortLink: fifo_depth must be >= stop_at + 2 * stages + 1 "
            "(soc_link_fifo_depth >= soc_link_stop_at + 2 * soc_link_stages + 1)");
    }
    if (params.line_beats < 1) {
        throw std::invalid_argument("MemPortLink: line_beats must be >= 1");
    }
}

MemPortLink::MemPortLink(const Params& params,
                         std::unique_ptr<ExternalMemoryInterface> downstream)
    : params_(params), downstream_(std::move(downstream)) {
    if (downstream_ == nullptr) {
        throw std::invalid_argument("MemPortLink: a downstream port backend is required");
    }
    check_params(params_);
    stop_ranks_.initialize(std::deque<bool>(params_.stages + 1, false));
    register_state(&read_request_, &write_request_, &face_, &burst_left_, &burst_line_,
                   &busy_until_, &near_, &fifo_, &pres_, &skid_, &pres_taken_,
                   &responses_, &far_fifo_beats_, &stop_ranks_, &ds_responses_,
                   &ds_request_fifo_);
}

// ---------------------------------------------------------------------------
// Upstream face
// ---------------------------------------------------------------------------

void MemPortLink::set_response_queues(RegFifo<MemoryResponse>* responses,
                                      RegFifo<MemoryResponse>* write_acks) {
    mem_responses_ = responses;
    mem_write_acks_ = write_acks;
    downstream_->set_response_queues(&ds_responses_, write_acks);
}

void MemPortLink::set_next_read_request(uint32_t line_addr, uint32_t mshr_id) {
    auto& rr = read_request_.next_mut();
    rr.valid = true;
    rr.line_addr = line_addr;
    rr.mshr_id = mshr_id;
    trace_read_request(line_addr, mshr_id);
}

void MemPortLink::set_next_write_request(uint32_t line_addr) {
    auto& wr = write_request_.next_mut();
    wr.valid = true;
    wr.line_addr = line_addr;
    trace_write_request(line_addr);
}

bool MemPortLink::submit_read(uint32_t line_addr, uint32_t mshr_id) {
    return downstream_->submit_read(line_addr, mshr_id);
}

bool MemPortLink::submit_write(uint32_t line_addr) {
    return downstream_->submit_write(line_addr);
}

bool MemPortLink::current_has_response() const {
    return mem_responses_ && !mem_responses_->current_empty();
}

const MemoryResponse& MemPortLink::current_response_front() const {
    return mem_responses_->current_front();
}

void MemPortLink::stage_response_pop() {
    if (!mem_responses_ || mem_responses_->current_empty()) return;
    const MemoryResponse& resp = mem_responses_->current_front();
    trace_read_response(resp.line_addr, resp.mshr_id);
    mem_responses_->stage_pop();
}

bool MemPortLink::current_has_write_ack() const {
    return mem_write_acks_ && !mem_write_acks_->current_empty();
}

const MemoryResponse& MemPortLink::current_write_ack_front() const {
    return mem_write_acks_->current_front();
}

void MemPortLink::stage_write_ack_pop() {
    if (!mem_write_acks_ || mem_write_acks_->current_empty()) return;
    trace_write_ack(mem_write_acks_->current_front().line_addr);
    mem_write_acks_->stage_pop();
}

size_t MemPortLink::write_ack_count() const {
    return mem_write_acks_ ? mem_write_acks_->current_size() : 0u;
}

bool MemPortLink::transport_busy() const {
    // A burst with beats still to be accepted, or one whose hold reaches
    // the current cycle. `busy_until_` is 0 before the first burst.
    for (const Beat& bt : face_.current()) {
        if (bt.is_write) return true;
    }
    return burst_left_.current() != 0 ||
           (busy_until_.current() != 0 && busy_until_.current() >= cycle_);
}

bool MemPortLink::is_idle() const {
    // The SM's view: nothing staged, the transport not holding a burst, no
    // read in either direction of the link, no completion unconsumed, and
    // the downstream's own SM-face idle. Posted writes in the link are not
    // here.
    if (read_request_.current().valid || read_request_.next().valid) return false;
    if (write_request_.current().valid || write_request_.next().valid) return false;
    if (transport_busy()) return false;
    for (const Beat& bt : face_.current()) {
        if (!bt.is_write) return false;
    }
    for (const Beat& bt : near_.current()) {
        if (!bt.is_write) return false;
    }
    for (const Beat& bt : fifo_.current()) {
        if (!bt.is_write) return false;
    }
    // A command whose first beat the downstream has taken is the
    // downstream's from then on.
    if (pres_.current() && !pres_.current()->is_write && !pres_taken_.current()) return false;
    if (skid_.current() && !skid_.current()->is_write) return false;
    if (!responses_.current().empty() || !ds_responses_.current_empty()) return false;
    if (mem_responses_ && !mem_responses_->current_empty()) return false;
    return downstream_->is_idle();
}

bool MemPortLink::current_port_idle() const {
    if (!is_idle()) return false;
    if (!face_.current().empty()) return false;
    if (!near_.current().empty() || !fifo_.current().empty()) return false;
    if (pres_.current() || skid_.current()) return false;
    return downstream_->current_port_idle();
}

size_t MemPortLink::in_flight_count() const {
    // Commands not yet handed to the downstream: their first beats.
    size_t n = 0;
    for (const Beat& bt : face_.current()) n += bt.head ? 1u : 0u;
    for (const Beat& bt : near_.current()) n += bt.head ? 1u : 0u;
    for (const Beat& bt : fifo_.current()) n += bt.head ? 1u : 0u;
    if (skid_.current() && skid_.current()->head) ++n;
    if (pres_.current() && pres_.current()->head && !pres_taken_.current()) ++n;
    return n + downstream_->in_flight_count();
}

size_t MemPortLink::response_count() const {
    return mem_responses_ ? mem_responses_->current_size() : 0u;
}

// ---------------------------------------------------------------------------
// The clocked body
// ---------------------------------------------------------------------------

void MemPortLink::evaluate_fabric() {
    cycle_++;
    request_stall_.reset();
    const uint64_t now = cycle_;
    const uint64_t stages = params_.stages;

    // 1. Response ranks. A completion the downstream staged last cycle is
    //    visible here now — the far end's response capture — and crosses the
    //    STAGES near ranks: it is staged upstream STAGES cycles from now and
    //    visible to the SM the cycle after.
    auto& responses = responses_.next_mut();
    const std::deque<MemoryResponse>& arrived = ds_responses_.current();
    for (const MemoryResponse& r : arrived) {
        Response pending;
        pending.due = now + stages;
        pending.resp = r;
        responses.push_back(pending);
        ds_responses_.stage_pop();
    }
    while (!responses.empty() && responses.front().due <= now) {
        if (mem_responses_) mem_responses_->stage_push(responses.front().resp);
        responses.pop_front();
    }

    // 2. The SM's face this cycle: ONE beat at most, as the SM's transport
    //    presents one command or burst beat per cycle. The committed request
    //    slots join the transport's queue in staging order (a read ahead of a
    //    write staged in the same tick). A burst in progress offers its next
    //    beat; otherwise the queue's head offers its first beat. A write beat
    //    is taken only while `waitrequest` is low; a read is guaranteed-accept
    //    on the simulator's request face. Each accepted beat stands in the far
    //    capture rank STAGES + 1 cycles later.
    auto& queue = face_.next_mut();
    if (read_request_.current().valid) {
        Beat bt;
        bt.head = true;
        bt.line_addr = read_request_.current().line_addr;
        bt.mshr_id = read_request_.current().mshr_id;
        queue.push_back(bt);
    }
    if (write_request_.current().valid) {
        Beat bt;
        bt.is_write = true;
        bt.head = true;
        bt.line_addr = write_request_.current().line_addr;
        queue.push_back(bt);
    }
    auto& near = near_.next_mut();
    const uint64_t cap = now + stages + 1;
    const bool wait = current_face_waitrequest();
    if (burst_left_.current() != 0) {
        if (!wait) {
            Beat bt;
            bt.is_write = true;
            bt.line_addr = burst_line_.current();
            bt.cap_cycle = cap;
            near.push_back(bt);
            burst_left_.set_next(burst_left_.current() - 1);
            if (burst_left_.current() == 1) {
                busy_until_.set_next(std::max<uint64_t>(busy_until_.current(), now));
            }
        }
    } else if (!queue.empty() && (!queue.front().is_write || !wait)) {
        Beat bt = queue.front();
        queue.pop_front();
        bt.cap_cycle = cap;
        near.push_back(bt);
        if (bt.is_write) {
            burst_line_.set_next(bt.line_addr);
            burst_left_.set_next(params_.line_beats - 1);
            // The transport's hold, from this first beat, and at least to
            // the burst's last beat (later if the stop delays a beat).
            const uint64_t hold_end =
                now + (params_.write_port_hold > 0 ? params_.write_port_hold - 1 : 0);
            busy_until_.set_next(params_.line_beats == 1 ? std::max(hold_end, now) : hold_end);
        }
    }

    // 3. The downstream's fabric half.
    downstream_->evaluate_fabric();
}

void MemPortLink::evaluate_dram() {
    downstream_->evaluate_dram();
    const uint64_t now = cycle_;

    // 4. The far end's edge at the end of this cycle, `mem_port_link_far`'s
    //    register update verbatim. The FIFO pops whenever its head is valid
    //    (pushed in an earlier cycle) and the skid is empty; the popped beat
    //    goes to the presentation register if that is free or being taken,
    //    to the skid otherwise; a held skid moves up when the presentation
    //    register is taken. The capture rank's beats are pushed behind.
    auto& near = near_.next_mut();
    auto& fifo = fifo_.next_mut();
    std::optional<Beat> pres = pres_.current();
    std::optional<Beat> skid = skid_.current();
    const bool taken = pres.has_value() && pres_taken_.current();
    const bool pop = !fifo.empty() && !skid.has_value();
    std::optional<Beat> popped;
    if (pop) {
        popped = fifo.front();
        fifo.pop_front();
    }
    if (skid) {
        if (taken) {
            pres = skid;
            skid.reset();
        }
    } else if (!pres || taken) {
        pres = popped;
    } else {
        skid = popped;
    }
    while (!near.empty() && near.front().cap_cycle <= now) {
        fifo.push_back(near.front());
        near.pop_front();
    }
    pres_.set_next(pres);
    skid_.set_next(skid);

    // 5. The stop: the FIFO's occupancy after this cycle's push and pop,
    //    compared and registered; STAGES pure ranks carry it to the SM's
    //    `waitrequest`.
    const uint32_t fifo_beats = static_cast<uint32_t>(fifo.size());
    far_fifo_beats_.set_next(fifo_beats);
    auto& stops = stop_ranks_.next_mut();
    stops.push_front(fifo_beats >= params_.stop_at);
    stops.pop_back();

    // 6. The downstream's face next cycle: the beat the presentation register
    //    will hold. A command's first beat is handed into the downstream's
    //    slot — read always, a write when the downstream's own write stall
    //    is low (the position the SM's drain reads a bare port's stall from)
    //    — and taken then; a burst's later beats are taken as they stand.
    bool next_taken = false;
    if (pres) {
        if (!pres->head) {
            next_taken = true;
        } else if (!pres->is_write) {
            downstream_->set_next_read_request(pres->line_addr, pres->mshr_id);
            next_taken = true;
        } else if (!downstream_->next_write_request_stall(pres->line_addr)) {
            downstream_->set_next_write_request(pres->line_addr);
            next_taken = true;
        }
    }
    pres_taken_.set_next(next_taken);

    // 7. The write drain's stall, read after this: the transport still
    //    holding its burst at the end of this cycle, or the stop standing at
    //    `waitrequest` on the next — the cycle a write staged now is accepted.
    bool busy_next = burst_left_.next() != 0 ||
                     (busy_until_.next() != 0 && busy_until_.next() >= now);
    for (const Beat& bt : face_.next()) busy_next = busy_next || bt.is_write;
    request_stall_.drive(busy_next || stops.back());
}

void MemPortLink::commit() {
    commit_all();
    downstream_->commit();
}

void MemPortLink::reset() {
    reset_all();
    stop_ranks_.initialize(std::deque<bool>(params_.stages + 1, false));
    downstream_->reset();
    request_stall_.reset();
    cycle_ = 0;
}

// ---------------------------------------------------------------------------
// The factory
// ---------------------------------------------------------------------------

bool soc_seam_applies(const SimConfig& config) {
    return config.num_sms > 1 || config.memory_backend == "hbm_f2";
}

std::unique_ptr<ExternalMemoryInterface> make_soc_memory_port(
    const SimConfig& config, Stats& stats, std::shared_ptr<HbmFabric> shared_fabric) {
    std::unique_ptr<ExternalMemoryInterface> port =
        make_external_memory(config, stats, std::move(shared_fabric));
    if (!soc_seam_applies(config)) return port;
    const uint32_t line_beats = config.cache_line_size_bytes / config.dramsim3_bytes_per_burst;
    MemPortLink::Params params;
    params.stages = config.soc_link_stages;
    params.fifo_depth = config.soc_link_fifo_depth;
    params.stop_at = config.soc_link_stop_at;
    params.line_beats = line_beats;
    params.write_port_hold = line_beats;
    auto link = std::make_unique<MemPortLink>(params, std::move(port));
#ifdef GPU_SIM_USE_DRAMSIM3
    if (auto* ds3 = dynamic_cast<DRAMSim3Memory*>(&link->downstream())) {
        ds3->set_request_fifo(&link->downstream_request_fifo());
    }
#endif
    return link;
}

} // namespace gpu_sim
