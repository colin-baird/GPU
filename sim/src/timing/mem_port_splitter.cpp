#include "gpu_sim/timing/mem_port_splitter.h"

#include "gpu_sim/timing/hbm_f2.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace gpu_sim {

namespace {

uint32_t log2_exact(uint32_t v, const char* what) {
    if (v == 0 || (v & (v - 1)) != 0) {
        throw std::invalid_argument(std::string("MemPortSplitter: ") + what +
                                    " must be a power of two");
    }
    uint32_t n = 0;
    while ((1u << n) != v) ++n;
    return n;
}

} // namespace

MemPortSplitter::MemPortSplitter(
    const Params& params,
    std::vector<std::unique_ptr<ExternalMemoryInterface>> channels)
    : params_(params), sel_shift_(0), sel_mask_(0),
      channels_(std::move(channels)) {
    const uint32_t sel_bits = log2_exact(params_.num_channels, "num_channels");
    const uint32_t line_bits = log2_exact(params_.line_bytes, "line_bytes");
    if (channels_.size() != params_.num_channels) {
        throw std::invalid_argument("MemPortSplitter: one channel backend per channel required");
    }
    if (params_.ch_sel_lsb < line_bits) {
        // A burst must never straddle a channel boundary.
        throw std::invalid_argument("MemPortSplitter: ch_sel_lsb must be >= log2(line_bytes)");
    }
    if (params_.ch_sel_lsb + sel_bits > 32) {
        throw std::invalid_argument("MemPortSplitter: ch_sel_lsb + log2(num_channels) exceeds 32");
    }
    if (params_.max_outstanding_writes < 1 ||
        params_.max_outstanding_writes < params_.num_channels) {
        throw std::invalid_argument(
            "MemPortSplitter: max_outstanding_writes must be >= num_channels and >= 1");
    }
    if (params_.line_beats < 1) {
        throw std::invalid_argument("MemPortSplitter: line_beats must be >= 1");
    }
    sel_shift_ = params_.ch_sel_lsb - line_bits;
    sel_mask_ = params_.num_channels - 1;

    for (uint32_t c = 0; c < params_.num_channels; ++c) {
        ch_responses_.push_back(std::make_unique<RegFifo<MemoryResponse>>());
        ch_write_acks_.push_back(std::make_unique<RegFifo<MemoryResponse>>());
        ch_request_fifos_.push_back(std::make_unique<RegFifo<DRAMSim3PendingChunk>>());
    }
    // The degenerate form wires the channel straight onto the upstream
    // queues in set_response_queues(); the split form gives each channel its
    // own completion queues and re-presents from them.
    if (!pass_through()) {
        for (uint32_t c = 0; c < params_.num_channels; ++c) {
            channels_[c]->set_response_queues(ch_responses_[c].get(),
                                              ch_write_acks_[c].get());
        }
    }

    skids_.initialize(std::vector<std::deque<Skid>>(params_.num_channels));
    arrivals_.initialize(std::vector<std::deque<Arrival>>(params_.num_channels));
    register_state(&read_request_, &write_request_, &skids_, &tickets_,
                   &arrivals_, &scheduled_, &next_present_cycle_, &wr_out_);
}

uint32_t MemPortSplitter::channel_of(uint32_t line_addr) const {
    return (line_addr >> sel_shift_) & sel_mask_;
}

// ---------------------------------------------------------------------------
// Upstream face
// ---------------------------------------------------------------------------

void MemPortSplitter::set_response_queues(RegFifo<MemoryResponse>* responses,
                                          RegFifo<MemoryResponse>* write_acks) {
    mem_responses_ = responses;
    mem_write_acks_ = write_acks;
    if (pass_through()) channels_[0]->set_response_queues(responses, write_acks);
}

void MemPortSplitter::set_next_read_request(uint32_t line_addr, uint32_t mshr_id) {
    if (pass_through()) {
        channels_[0]->set_next_read_request(line_addr, mshr_id);
        return;
    }
    auto& rr = read_request_.next_mut();
    rr.valid = true;
    rr.line_addr = line_addr;
    rr.mshr_id = mshr_id;
    trace_read_request(line_addr, mshr_id);
}

void MemPortSplitter::set_next_write_request(uint32_t line_addr) {
    if (pass_through()) {
        channels_[0]->set_next_write_request(line_addr);
        return;
    }
    auto& wr = write_request_.next_mut();
    wr.valid = true;
    wr.line_addr = line_addr;
    // Admission-counted: the burst is outstanding from the cycle the SM
    // hands it over, which is what bounds the count exactly at the gate.
    wr_out_.next_mut() += 1;
    trace_write_request(line_addr);
}

bool MemPortSplitter::next_request_stall() const {
    if (pass_through()) return channels_[0]->next_request_stall();
    // Address-blind: held when the bound holds every new burst or any
    // channel's skid is occupied.
    if (wr_out_.current() >= params_.max_outstanding_writes) return true;
    for (uint32_t c = 0; c < params_.num_channels; ++c) {
        if (!skids_.next()[c].empty()) return true;
    }
    return false;
}

bool MemPortSplitter::next_write_request_stall(uint32_t line_addr) const {
    if (pass_through()) return channels_[0]->next_write_request_stall(line_addr);
    if (wr_out_.current() >= params_.max_outstanding_writes) return true;
    // The target channel's skid after this cycle's unload attempt: occupied
    // means the channel refused and the upstream command must hold.
    return !skids_.next()[channel_of(line_addr)].empty();
}

bool MemPortSplitter::next_read_request_staged() const {
    if (pass_through()) return channels_[0]->next_read_request_staged();
    return read_request_.next().valid;
}

bool MemPortSplitter::submit_read(uint32_t line_addr, uint32_t mshr_id) {
    if (pass_through()) return channels_[0]->submit_read(line_addr, mshr_id);
    // The interface's direct submission path, kept whole so a caller that
    // uses it on a splitter still gets its read presented: the ticket and
    // the channel submission together, bypassing the request rank.
    const uint32_t c = channel_of(line_addr);
    Ticket t;
    t.channel = c;
    t.resp.line_addr = line_addr;
    t.resp.mshr_id = mshr_id;
    t.resp.is_write = false;
    tickets_.next_mut().push_back(t);
    return channels_[c]->submit_read(line_addr, mshr_id);
}

bool MemPortSplitter::submit_write(uint32_t line_addr) {
    if (pass_through()) return channels_[0]->submit_write(line_addr);
    wr_out_.next_mut() += 1;
    return channels_[channel_of(line_addr)]->submit_write(line_addr);
}

bool MemPortSplitter::current_has_response() const {
    if (pass_through()) return channels_[0]->current_has_response();
    return mem_responses_ && !mem_responses_->current_empty();
}

const MemoryResponse& MemPortSplitter::current_response_front() const {
    if (pass_through()) return channels_[0]->current_response_front();
    return mem_responses_->current_front();
}

void MemPortSplitter::stage_response_pop() {
    if (pass_through()) {
        channels_[0]->stage_response_pop();
        return;
    }
    if (!mem_responses_ || mem_responses_->current_empty()) return;
    const MemoryResponse& resp = mem_responses_->current_front();
    trace_read_response(resp.line_addr, resp.mshr_id);
    mem_responses_->stage_pop();
}

bool MemPortSplitter::current_has_write_ack() const {
    if (pass_through()) return channels_[0]->current_has_write_ack();
    return mem_write_acks_ && !mem_write_acks_->current_empty();
}

const MemoryResponse& MemPortSplitter::current_write_ack_front() const {
    if (pass_through()) return channels_[0]->current_write_ack_front();
    return mem_write_acks_->current_front();
}

void MemPortSplitter::stage_write_ack_pop() {
    if (pass_through()) {
        channels_[0]->stage_write_ack_pop();
        return;
    }
    if (!mem_write_acks_ || mem_write_acks_->current_empty()) return;
    trace_write_ack(mem_write_acks_->current_front().line_addr);
    mem_write_acks_->stage_pop();
}

size_t MemPortSplitter::write_ack_count() const {
    if (pass_through()) return channels_[0]->write_ack_count();
    return mem_write_acks_ ? mem_write_acks_->current_size() : 0u;
}

bool MemPortSplitter::is_idle() const {
    if (pass_through()) return channels_[0]->is_idle();
    // The SM's view of its port: no request staged, no read outstanding
    // (every read holds a ticket until its presentation is scheduled and a
    // scheduled entry until pushed), nothing held for a channel, no
    // completion unconsumed. Posted writes inside the seam do not count.
    if (read_request_.current().valid || read_request_.next().valid) return false;
    if (write_request_.current().valid || write_request_.next().valid) return false;
    if (!tickets_.current().empty() || !scheduled_.current().empty()) return false;
    for (const auto& q : skids_.current()) {
        if (!q.empty()) return false;
    }
    if (mem_responses_ && !mem_responses_->current_empty()) return false;
    return true;
}

bool MemPortSplitter::current_splitter_idle() const {
    if (pass_through()) return channels_[0]->current_port_idle();
    if (!is_idle()) return false;
    return wr_out_.current() == 0;
}

bool MemPortSplitter::current_port_idle() const {
    if (pass_through()) return channels_[0]->current_port_idle();
    if (!current_splitter_idle()) return false;
    for (uint32_t c = 0; c < params_.num_channels; ++c) {
        if (!channels_[c]->current_port_idle()) return false;
    }
    return true;
}

size_t MemPortSplitter::in_flight_count() const {
    size_t n = 0;
    for (const auto& ch : channels_) n += ch->in_flight_count();
    return n;
}

size_t MemPortSplitter::response_count() const {
    if (pass_through()) return channels_[0]->response_count();
    return mem_responses_ ? mem_responses_->current_size() : 0u;
}

// ---------------------------------------------------------------------------
// The clocked body
// ---------------------------------------------------------------------------

void MemPortSplitter::forward_to_channel(uint32_t c, const Skid& req) {
    if (req.is_write) {
        channels_[c]->set_next_write_request(req.line_addr);
    } else {
        channels_[c]->set_next_read_request(req.line_addr, req.mshr_id);
    }
}

void MemPortSplitter::push_upstream_response(const MemoryResponse& resp) {
    if (mem_responses_) mem_responses_->stage_push(resp);
}

void MemPortSplitter::push_upstream_write_ack(const MemoryResponse& resp) {
    if (mem_write_acks_) mem_write_acks_->stage_push(resp);
}

void MemPortSplitter::evaluate_fabric() {
    cycle_++;
    if (pass_through()) {
        channels_[0]->evaluate_fabric();
        return;
    }
    const uint32_t nch = params_.num_channels;
    const uint64_t beats = params_.line_beats;

    // 1. Completions whose presentation ended last cycle reach the SM's
    //    response queue now (the transport's metadata push rides the last
    //    beat's presentation register).
    auto& scheduled = scheduled_.next_mut();
    while (!scheduled.empty() && scheduled.front().push_cycle <= cycle_) {
        push_upstream_response(scheduled.front().resp);
        scheduled.pop_front();
    }

    // 2. Channel write completions: the per-channel `wr_complete` pulses,
    //    one per channel per cycle (a channel's completion queue drains one
    //    entry per cycle, the pulse's own rate). Pulses may coincide across
    //    channels; each retires one admitted burst. The completion is
    //    forwarded upstream so the SM's completion channel keeps its
    //    accounting, though nothing upstream waits on it.
    uint32_t completed = 0;
    for (uint32_t c = 0; c < nch; ++c) {
        if (channels_[c]->current_has_write_ack()) {
            push_upstream_write_ack(channels_[c]->current_write_ack_front());
            channels_[c]->stage_write_ack_pop();
            ++completed;
        }
    }
    if (completed != 0) {
        uint32_t& wr_out = wr_out_.next_mut();
        wr_out = (wr_out >= completed) ? wr_out - completed : 0;
    }

    // 3. Channel read completions become arrivals, one per channel per cycle
    //    (a channel returns at most one line per beat count). A channel's
    //    event stands on the cycle after its last beat, so that beat stood
    //    at cycle_ - 2 at the channel face (the direct-attach convention:
    //    completion staged one cycle after the last beat, visible one cycle
    //    later).
    auto& arrivals = arrivals_.next_mut();
    for (uint32_t c = 0; c < nch; ++c) {
        if (channels_[c]->current_has_response()) {
            Arrival a;
            a.resp = channels_[c]->current_response_front();
            a.last_beat_cycle = cycle_ - 2;
            arrivals[c].push_back(a);
            channels_[c]->stage_response_pop();
        }
    }

    // 4. The presenter: drain the head ticket's channel one beat per cycle.
    //    Beat i of a line whose last beat stood at X stood at X - (B-1) + i
    //    and is presentable from two cycles later; the presentation register
    //    takes one beat per cycle, so a line's beats go out on consecutive
    //    cycles from max(its first beat's earliest cycle, the cycle after the
    //    previous line's last beat). The completion is pushed upstream the
    //    cycle after the last beat is presented.
    auto& tickets = tickets_.next_mut();
    uint64_t next_present = next_present_cycle_.next();
    while (!tickets.empty()) {
        const Ticket& head = tickets.front();
        std::deque<Arrival>& q = arrivals[head.channel];
        if (q.empty()) break;
        const Arrival& a = q.front();
        const uint64_t first_beat = a.last_beat_cycle + 1 - beats;  // never underflows: the channel latency exceeds the beat count
        const uint64_t p0 = std::max(first_beat + 2, next_present);
        const uint64_t p_last = p0 + beats - 1;
        Presentation p;
        p.push_cycle = p_last + 1;
        p.resp = a.resp;
        scheduled.push_back(p);
        next_present = p_last + 1;
        q.pop_front();
        tickets.pop_front();
    }
    next_present_cycle_.set_next(next_present);

    // 5. Upstream request slots: decode, ticket, and the per-channel skid.
    //    The skid unloads into the channel's registered slot, one request
    //    per channel per cycle, held while the channel's own stall stands.
    auto& skids = skids_.next_mut();
    if (read_request_.current().valid) {
        const PendingMemoryRequest& rr = read_request_.current();
        const uint32_t c = channel_of(rr.line_addr);
        Ticket t;
        t.channel = c;
        t.resp.line_addr = rr.line_addr;
        t.resp.mshr_id = rr.mshr_id;
        t.resp.is_write = false;
        tickets.push_back(t);
        Skid s;
        s.is_write = false;
        s.line_addr = rr.line_addr;
        s.mshr_id = rr.mshr_id;
        skids[c].push_back(s);
    }
    if (write_request_.current().valid) {
        const PendingMemoryRequest& wr = write_request_.current();
        Skid s;
        s.is_write = true;
        s.line_addr = wr.line_addr;
        skids[channel_of(wr.line_addr)].push_back(s);
    }
    for (uint32_t c = 0; c < nch; ++c) {
        std::deque<Skid>& q = skids[c];
        if (q.empty()) continue;
        const Skid& head = q.front();
        // A channel refuses only writes (reads are never stalled at a
        // channel), and its stall is last cycle's committed verdict.
        if (head.is_write && channels_[c]->next_request_stall()) continue;
        forward_to_channel(c, head);
        q.pop_front();
    }

    // 6. The channels' own fabric halves.
    for (uint32_t c = 0; c < nch; ++c) channels_[c]->evaluate_fabric();
}

void MemPortSplitter::evaluate_dram() {
    for (auto& ch : channels_) ch->evaluate_dram();
    // The fabric this splitter owns advances through the cycle its
    // channels just pushed into — the position the multi-SM machine steps
    // a shared fabric at.
    if (step_fabric_ && fabric_) fabric_->tick_after_sm_cycle();
}

void MemPortSplitter::attach_fabric(std::shared_ptr<HbmFabric> fabric, bool step_it) {
    fabric_ = std::move(fabric);
    step_fabric_ = step_it;
}

void MemPortSplitter::commit() {
    commit_all();
    for (uint32_t c = 0; c < params_.num_channels; ++c) {
        channels_[c]->commit();
        ch_responses_[c]->commit();
        ch_write_acks_[c]->commit();
        ch_request_fifos_[c]->commit();
    }
}

void MemPortSplitter::reset() {
    reset_all();
    skids_.initialize(std::vector<std::deque<Skid>>(params_.num_channels));
    arrivals_.initialize(std::vector<std::deque<Arrival>>(params_.num_channels));
    for (uint32_t c = 0; c < params_.num_channels; ++c) {
        channels_[c]->reset();
        ch_responses_[c]->reset();
        ch_write_acks_[c]->reset();
        ch_request_fifos_[c]->reset();
    }
    cycle_ = 0;
}

// ---------------------------------------------------------------------------
// The factory
// ---------------------------------------------------------------------------

std::unique_ptr<ExternalMemoryInterface> make_external_memory(
    const SimConfig& config, Stats& stats, std::shared_ptr<HbmFabric> shared_fabric) {
    if (config.memory_backend == "hbm_f2") {
        // The F2 path: the splitter over one bridge model per channel, all
        // of them on one fabric. The single-SM attach keeps the splitter
        // (the CL core has one per SM at NUM_SMS = 1 too), and a fabric
        // nobody else steps is stepped here.
        const bool own_fabric = (shared_fabric == nullptr);
        std::shared_ptr<HbmFabric> fabric =
            own_fabric ? std::make_shared<HbmFabric>(config) : std::move(shared_fabric);
        const uint32_t nch = config.hbm_channels_per_sm;
        std::vector<std::unique_ptr<ExternalMemoryInterface>> channels;
        channels.reserve(nch);
        for (uint32_t c = 0; c < nch; ++c) {
            channels.push_back(std::make_unique<HbmF2Channel>(
                fabric, config.sm_id * nch + c, hbm_slice_base(config, config.sm_id, c),
                stats));
        }
        MemPortSplitter::Params params;
        params.num_channels = nch;
        params.ch_sel_lsb = config.hbm_ch_sel_lsb;
        params.line_bytes = config.cache_line_size_bytes;
        params.line_beats = config.cache_line_size_bytes / config.dramsim3_bytes_per_burst;
        params.max_outstanding_writes = config.mem_splitter_max_outstanding_writes;
        auto splitter = std::make_unique<MemPortSplitter>(params, std::move(channels));
        splitter->attach_fabric(std::move(fabric), own_fabric);
        return splitter;
    }
    const bool dram = config.memory_backend == "dramsim3";
    // The single-SM attach has no splitter (sm_top's port is the bus
    // wrapper's), and one channel is the single port.
    if (config.num_sms <= 1 || config.mem_channels_per_sm <= 1) {
        if (dram) {
#ifdef GPU_SIM_USE_DRAMSIM3
            return std::make_unique<DRAMSim3Memory>(config, stats);
#else
            throw std::invalid_argument(
                "memory_backend=\"dramsim3\" requires the simulator to be built "
                "with -DGPU_SIM_USE_DRAMSIM3=ON (currently OFF)");
#endif
        }
        // The single port's posted write completes at its burst's final beat
        // (§5.6.1), a small constant unrelated to the read latency, and the
        // burst holds the port for its LINE_BEATS cycles.
        const uint32_t line_beats =
            config.cache_line_size_bytes / config.dramsim3_bytes_per_burst;
        return std::make_unique<FixedLatencyMemory>(config.external_memory_latency_cycles,
                                                    stats,
                                                    config.external_memory_write_complete_cycles,
                                                    line_beats);
    }

    const uint32_t nch = config.mem_channels_per_sm;
    const std::vector<uint32_t> latencies = config.mem_channel_latencies();
    std::vector<std::unique_ptr<ExternalMemoryInterface>> channels;
    channels.reserve(nch);
#ifdef GPU_SIM_USE_DRAMSIM3
    std::vector<std::unique_ptr<SimConfig>> channel_configs;
#endif
    for (uint32_t c = 0; c < nch; ++c) {
        if (dram) {
#ifdef GPU_SIM_USE_DRAMSIM3
            // Every engine gets its own stats directory: the engines are
            // independent and one shared directory would interleave their
            // output files (the harness's per-port rule).
            auto cfg = std::make_unique<SimConfig>(config);
            if (!cfg->dramsim3_output_dir.empty()) {
                cfg->dramsim3_output_dir += "-sm" + std::to_string(config.sm_id) +
                                            "-ch" + std::to_string(c);
            }
            channels.push_back(std::make_unique<DRAMSim3Memory>(*cfg, stats));
            channel_configs.push_back(std::move(cfg));
#else
            throw std::invalid_argument(
                "memory_backend=\"dramsim3\" requires the simulator to be built "
                "with -DGPU_SIM_USE_DRAMSIM3=ON (currently OFF)");
#endif
        } else {
            channels.push_back(std::make_unique<FixedLatencyMemory>(
                latencies[c], stats, config.mem_channel_write_complete_cycles));
        }
    }

    MemPortSplitter::Params params;
    params.num_channels = nch;
    params.ch_sel_lsb = config.mem_ch_sel_lsb;
    params.line_bytes = config.cache_line_size_bytes;
    params.line_beats = config.cache_line_size_bytes / config.dramsim3_bytes_per_burst;
    params.max_outstanding_writes = config.mem_splitter_max_outstanding_writes;
    auto splitter = std::make_unique<MemPortSplitter>(params, std::move(channels));
#ifdef GPU_SIM_USE_DRAMSIM3
    if (dram) {
        for (uint32_t c = 0; c < nch; ++c) {
            auto* ds3 = dynamic_cast<DRAMSim3Memory*>(&splitter->channel(c));
            if (ds3 != nullptr) ds3->set_request_fifo(&splitter->channel_request_fifo(c));
        }
        splitter->keep_channel_configs(std::move(channel_configs));
    }
#endif
    return splitter;
}

} // namespace gpu_sim
