#include "gpu_sim/timing/hbm_f2.h"

#ifdef GPU_SIM_USE_DRAMSIM3
#include "dramsim3.h"
#endif

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <unistd.h>

namespace gpu_sim {

// ===========================================================================
// Parameters
// ===========================================================================

HbmF2Params HbmF2Params::from_config(const SimConfig& config) {
    HbmF2Params p;
    p.num_sms = config.num_sms;
    p.channels_per_sm = config.hbm_channels_per_sm;
    p.num_ports = p.num_sms * p.channels_per_sm;
    p.line_bytes = config.cache_line_size_bytes;
    p.beat_bytes = config.dramsim3_bytes_per_burst;
    p.beats = p.line_bytes / p.beat_bytes;
    // One integer time unit for both clocks: the periods are the inverse
    // frequency ratio reduced by their gcd (250 : 450 MHz -> 9 : 5).
    const uint64_t fpga_khz = static_cast<uint64_t>(std::llround(config.fpga_clock_mhz * 1000.0));
    const uint64_t axi_khz = static_cast<uint64_t>(std::llround(config.axi_clock_mhz * 1000.0));
    const uint64_t g = std::gcd(fpga_khz, axi_khz);
    p.sm_period = static_cast<uint32_t>(axi_khz / g);
    p.axi_period = static_cast<uint32_t>(fpga_khz / g);
    p.dram_per_axi = config.dram_clock_mhz / config.axi_clock_mhz;
    p.cdc_latency = config.hbm_cdc_latency_cycles;
    p.ar_depth = config.hbm_bridge_ar_depth;
    p.aw_depth = config.hbm_bridge_aw_depth;
    p.w_depth = config.hbm_bridge_w_depth;
    p.reg_slice = config.hbm_reg_slice_axi;
    p.ip_read_latency = config.hbm_ip_read_latency_axi;
    p.ip_write_resp_latency = config.hbm_ip_write_resp_latency_axi;
    p.nonlocal_penalty = config.hbm_xbar_nonlocal_penalty_axi;
    p.max_outstanding_writes = config.mem_splitter_max_outstanding_writes;
    p.dram_channels = config.hbm_dram_channels;
    p.axi_fixed = (config.hbm_fabric_model == "axi_fixed");
    p.fixed_rd_base = config.hbm_axi_fixed_read_latency_axi;
    p.fixed_rd_skew = config.hbm_axi_fixed_read_skew_axi;
    p.fixed_b_base = config.hbm_axi_fixed_bresp_latency_axi;
    p.fixed_b_skew = config.hbm_axi_fixed_bresp_skew_axi;
    p.ini_path = config.hbm_config_path;
    p.output_dir = config.dramsim3_output_dir + "-hbm";
    return p;
}

std::array<uint32_t, 2> hbm_slice_base(const SimConfig& config, uint32_t sm_id,
                                       uint32_t channel) {
    const uint32_t nch = config.hbm_channels_per_sm;
    // A lone SM shares with nobody: its own segment IS the identity map.
    if (config.hbm_slice_map == "identity" || config.num_sms == 1) {
        return {channel, nch + channel};
    }
    // "local" (SimConfig::hbm_slice_map): private lower halves on the SM's
    // own segment, slice 0 and the upper halves shared on the first unowned
    // pseudo-channel and the ones after it (wrapping onto SM 0's at a full
    // 8-SM port plane).
    const uint32_t shared = (nch * config.num_sms) % 32u;
    const uint32_t lower = channel == 0 ? shared : (nch * sm_id + channel) % 32u;
    const uint32_t upper = (shared + 1u + channel) % 32u;
    return {lower, upper};
}

// ===========================================================================
// The crossings
// ===========================================================================

template <typename T>
void HbmFabric::push_cdc(HbmCdcToAxi<T>& x, const T& payload, uint64_t sm_cycle) {
    typename HbmCdcToAxi<T>::Entry e;
    e.payload = payload;
    e.push_cycle = sm_cycle;
    e.k_first = params_.first_axi_tick_after(sm_cycle);
    x.q.push_back(e);
}

// The writer's registered full flag in `sm_cycle`: pushes through the
// previous edge, less the entries whose AXI-side RAM read stood before the
// edge two before that (the read pointer crosses two synchronizer edges and
// the flag is registered at the third).
template <typename T>
bool HbmFabric::writer_full(HbmCdcToAxi<T>& x, uint64_t sm_cycle) {
    const int64_t horizon =
        (static_cast<int64_t>(sm_cycle) - 3) * static_cast<int64_t>(params_.sm_period);
    auto freed = [&](const typename HbmCdcToAxi<T>::Entry& e) {
        return e.issue_tick >= 0 &&
               (e.issue_tick + 1) * static_cast<int64_t>(params_.axi_period) < horizon;
    };
    // Retire entries that are both handed over and freed at the writer.
    while (!x.q.empty() && x.q.front().pop_tick >= 0 && freed(x.q.front())) {
        x.q.pop_front();
        x.erased++;
    }
    uint32_t occupancy = 0;
    for (const auto& e : x.q) {
        if (e.push_cycle + 1 <= sm_cycle && !freed(e)) ++occupancy;
    }
    return occupancy >= x.depth;
}

template <typename T>
bool HbmFabric::head_valid(const HbmCdcToAxi<T>& x, int64_t k) const {
    const uint64_t idx = x.popped - x.erased;
    if (idx >= x.q.size()) return false;
    const auto& e = x.q[idx];
    if (e.issue_tick < 0) return false;
    const int64_t since = std::max(e.issue_tick + 2, x.last_pop_tick + 1);
    return k >= since;
}

template <typename T>
T HbmFabric::pop_cdc(HbmCdcToAxi<T>& x, int64_t k) {
    auto& e = x.q[x.popped - x.erased];
    e.pop_tick = k;
    x.popped++;
    x.last_pop_tick = k;
    return e.payload;
}

// The RAM read of the next entry issues once its write pointer has crossed
// (two AXI edges after the push) and the output path — the read bus and
// the head — holds at most one entry after this tick's pop.
template <typename T>
void HbmFabric::issue_cdc(HbmCdcToAxi<T>& x, int64_t k) {
    const uint64_t idx = x.issued - x.erased;
    if (idx >= x.q.size()) return;
    auto& e = x.q[idx];
    const int64_t sync_edges = static_cast<int64_t>(params_.cdc_latency) - 2;
    if (k < e.k_first + sync_edges) return;
    if (x.issued - x.popped > 1) return;
    e.issue_tick = k;
    x.issued++;
}

template <typename T>
void HbmFabric::push_to_sm(HbmCdcToSm<T>& x, const T& payload, int64_t k) {
    typename HbmCdcToSm<T>::Entry e;
    e.payload = payload;
    const uint64_t own = params_.first_sm_cycle_after(k) + params_.cdc_latency;
    e.sm_ready = std::max(own, x.last_ready + 1);
    x.last_ready = e.sm_ready;
    x.q.push_back(e);
}

// ===========================================================================
// The fabric
// ===========================================================================

HbmFabric::HbmFabric(const SimConfig& config)
    : params_(HbmF2Params::from_config(config)),
      ports_(params_.num_ports),
      pc_traffic_(32) {
    if (params_.beats < 1 || params_.beats > 16) {
        throw std::invalid_argument("HbmFabric: a line must be 1..16 beats");
    }
    for (Port& p : ports_) {
        p.ar.depth = params_.ar_depth;
        p.aw.depth = params_.aw_depth;
        p.w.depth = params_.w_depth;
    }
    if (!params_.axi_fixed) build_memory_system();
}

HbmFabric::~HbmFabric() {
#ifdef GPU_SIM_USE_DRAMSIM3
    delete mem_;
#endif
}

std::string HbmFabric::materialize_ini() const {
    // The engine reads its ini itself; the channel count is the one field
    // the configuration owns, so a copy with that line rewritten is placed
    // beside the engine's output. The copy is named per process: the output
    // directory is shared by every run on the machine, and two concurrent
    // runs rewriting one file truncate it under each other, after which the
    // engine silently falls back to its default geometry and the timing
    // changes (a parallel ctest or benchmark sweep is exactly that case).
    std::ifstream in(params_.ini_path);
    if (!in.is_open()) {
        throw std::invalid_argument("HbmFabric: cannot open hbm_config_path " +
                                    params_.ini_path);
    }
    std::error_code ec;
    std::filesystem::create_directories(params_.output_dir, ec);
    const std::string out_path = params_.output_dir + "/hbm_f2_" +
                                 std::to_string(params_.dram_channels) + "ch_pid" +
                                 std::to_string(static_cast<long>(::getpid())) + ".ini";
    std::ofstream out(out_path);
    if (!out.is_open()) {
        throw std::runtime_error("HbmFabric: cannot write " + out_path);
    }
    std::string line;
    while (std::getline(in, line)) {
        const auto first = line.find_first_not_of(" \t");
        if (first != std::string::npos && line.compare(first, 8, "channels") == 0) {
            const auto after = line.find_first_not_of(" \t", first + 8);
            if (after != std::string::npos && line[after] == '=') {
                out << "channels = " << params_.dram_channels << "\n";
                continue;
            }
        }
        out << line << "\n";
    }
    return out_path;
}

void HbmFabric::build_memory_system() {
#ifdef GPU_SIM_USE_DRAMSIM3
    delete mem_;
    mem_ = nullptr;
    const std::string ini = materialize_ini();
    auto rcb = [this](uint64_t a) { on_read_complete(a); };
    auto wcb = [](uint64_t) {};
    mem_ = dramsim3::GetMemorySystem(ini, params_.output_dir, std::move(rcb),
                                     std::move(wcb));
    // The engine has parsed its copy; nothing reads it again.
    std::error_code ec;
    std::filesystem::remove(ini, ec);
#else
    throw std::invalid_argument(
        "HbmFabric: hbm_fabric_model=\"dramsim3\" requires -DGPU_SIM_USE_DRAMSIM3=ON");
#endif
}

uint32_t HbmFabric::pseudo_channel_of(uint64_t axi_addr) const {
    return static_cast<uint32_t>((axi_addr >> 29) & 31u);
}

bool HbmFabric::current_is_nonlocal(uint32_t port, uint64_t axi_addr) const {
    // The hardened crossbar is eight 4x4 blocks: a port reaches the four
    // pseudo-channels of its own block directly, everything else over the
    // lateral links.
    return (pseudo_channel_of(axi_addr) / 4u) != (port / 4u);
}

uint32_t HbmFabric::read_latency_for(uint32_t port) const {
    return params_.fixed_rd_base + params_.fixed_rd_skew * (port % params_.channels_per_sm);
}

uint32_t HbmFabric::bresp_latency_for(uint32_t port) const {
    return params_.fixed_b_base + params_.fixed_b_skew * (port % params_.channels_per_sm);
}

// ---- the SM-domain faces ----------------------------------------------------

void HbmFabric::push_ar(uint32_t port, const HbmArCmd& cmd, uint64_t sm_cycle) {
    HbmArCmd c = cmd;
    c.seq = ports_[port].next_seq++;
    push_cdc(ports_[port].ar, c, sm_cycle);
}

void HbmFabric::push_aw(uint32_t port, const HbmAwCmd& cmd, uint64_t sm_cycle) {
    push_cdc(ports_[port].aw, cmd, sm_cycle);
}

void HbmFabric::push_w(uint32_t port, const HbmWBeat& beat, uint64_t sm_cycle) {
    push_cdc(ports_[port].w, beat, sm_cycle);
}

bool HbmFabric::current_ar_full(uint32_t port, uint64_t sm_cycle) {
    return writer_full(ports_[port].ar, sm_cycle);
}

bool HbmFabric::current_aw_full(uint32_t port, uint64_t sm_cycle) {
    return writer_full(ports_[port].aw, sm_cycle);
}

bool HbmFabric::current_w_full(uint32_t port, uint64_t sm_cycle) {
    return writer_full(ports_[port].w, sm_cycle);
}

bool HbmFabric::current_has_r_beat(uint32_t port, uint64_t sm_cycle) const {
    const auto& q = ports_[port].r_out.q;
    return !q.empty() && q.front().sm_ready <= sm_cycle;
}

HbmRBeat HbmFabric::pop_r_beat(uint32_t port) {
    auto& q = ports_[port].r_out.q;
    HbmRBeat b = q.front().payload;
    q.pop_front();
    return b;
}

uint64_t HbmFabric::current_b_ready_cycle(uint32_t port) const {
    const auto& q = ports_[port].b_out.q;
    return q.empty() ? 0u : q.front().sm_ready;
}

void HbmFabric::pop_b(uint32_t port) {
    ports_[port].b_out.q.pop_front();
}

void HbmFabric::reset_port(uint32_t port) {
    Port fresh;
    fresh.ar.depth = params_.ar_depth;
    fresh.aw.depth = params_.aw_depth;
    fresh.w.depth = params_.w_depth;
    ports_[port] = fresh;
    // A DRAM completion for a burst this port no longer holds is dropped
    // at the demux (the waiter names a sequence that no longer exists).
}

// ---- the AXI-domain ticks ---------------------------------------------------

void HbmFabric::tick_after_sm_cycle() {
    sm_cycle_++;
    // Every AXI tick whose end edge lies at or before the end of the NEXT
    // SM cycle: the ticks between this edge and the one the SMs will
    // commit next. Commands pushed at this edge are visible to them from
    // their crossings' first-tick-after rule; nothing they produce can
    // reach an SM before its own crossing latency.
    const uint64_t limit = (sm_cycle_ + 1) * params_.sm_period;
    while (static_cast<uint64_t>(axi_tick_ + 1) * params_.axi_period <= limit) {
        run_axi_tick(axi_tick_);
        axi_tick_++;
    }
}

bool HbmFabric::dram_will_accept(uint64_t addr, bool is_write) const {
    if (params_.axi_fixed) return true;
#ifdef GPU_SIM_USE_DRAMSIM3
    return mem_->WillAcceptTransaction(addr, is_write);
#else
    (void)addr; (void)is_write;
    return true;
#endif
}

void HbmFabric::dram_add(uint64_t addr, bool is_write, uint32_t port, uint64_t seq,
                         uint32_t chunk) {
    if (params_.axi_fixed) return;
#ifdef GPU_SIM_USE_DRAMSIM3
    if (!is_write) waiters_[addr].push_back(Waiter{port, seq, chunk});
    mem_->AddTransaction(addr, is_write);
#else
    (void)addr; (void)is_write; (void)port; (void)seq; (void)chunk;
#endif
}

void HbmFabric::on_read_complete(uint64_t addr) {
    // Invoked inside the engine's ClockTick during run_axi_tick: one
    // callback per transaction added, in address order within a tick.
    auto it = waiters_.find(addr);
    if (it == waiters_.end() || it->second.empty()) return;
    const Waiter w = it->second.front();
    it->second.pop_front();
    if (it->second.empty()) waiters_.erase(it);
    Port& p = ports_[w.port];
    for (ReadBurst& r : p.reads) {
        if (r.cmd.seq == w.seq) {
            r.chunk_done[w.chunk] = axi_tick_;
            return;
        }
    }
}

void HbmFabric::run_axi_tick(int64_t k) {
    for (uint32_t i = 0; i < params_.num_ports; ++i) {
        Port& p = ports_[i];
        ip_accept(p, i, k);
        ip_issue_chunks(p, i, k);
    }
    if (!params_.axi_fixed) {
#ifdef GPU_SIM_USE_DRAMSIM3
        dram_phase_ += params_.dram_per_axi;
        while (dram_phase_ >= 1.0) {
            mem_->ClockTick();
            dram_ticks_++;
            dram_phase_ -= 1.0;
        }
#endif
    }
    for (uint32_t i = 0; i < params_.num_ports; ++i) {
        Port& p = ports_[i];
        ip_return(p, i, k);
        cross_commands(p, i, k);
    }
}

// The IP's command faces at tick k: the AR / AW / W standing at the
// register slice (or, with no slice, at the crossing's head) is taken when
// the IP can queue it.
void HbmFabric::ip_accept(Port& p, uint32_t port, int64_t k) {
    const bool sliced = params_.reg_slice != 0;

    // A source's readiness: through the slice when there is one, else the
    // crossing head itself (held `penalty` ticks for a non-local command).
    auto ar_ready = [&]() -> bool {
        if (sliced) return p.ar_slice.has_value() && p.ar_slice_ready <= k;
        if (!head_valid(p.ar, k)) return false;
        const auto& e = p.ar.q[p.ar.popped - p.ar.erased];
        const int64_t since = std::max(e.issue_tick + 2, p.ar.last_pop_tick + 1);
        const int64_t pen = current_is_nonlocal(port, e.payload.axi_addr) ? params_.nonlocal_penalty : 0;
        return k >= since + pen;
    };
    auto ar_take = [&]() -> HbmArCmd {
        if (sliced) {
            HbmArCmd c = *p.ar_slice;
            p.ar_slice.reset();
            return c;
        }
        return pop_cdc(p.ar, k);
    };
    auto aw_ready = [&]() -> bool {
        if (sliced) return p.aw_slice.has_value() && p.aw_slice_ready <= k;
        if (!head_valid(p.aw, k)) return false;
        const auto& e = p.aw.q[p.aw.popped - p.aw.erased];
        const int64_t since = std::max(e.issue_tick + 2, p.aw.last_pop_tick + 1);
        const int64_t pen = current_is_nonlocal(port, e.payload.axi_addr) ? params_.nonlocal_penalty : 0;
        return k >= since + pen;
    };
    auto aw_take = [&]() -> HbmAwCmd {
        if (sliced) {
            HbmAwCmd c = *p.aw_slice;
            p.aw_slice.reset();
            return c;
        }
        return pop_cdc(p.aw, k);
    };
    auto w_ready = [&]() -> bool {
        if (sliced) return p.w_slice.has_value() && p.w_slice_ready <= k;
        return head_valid(p.w, k);
    };
    auto w_take = [&]() -> HbmWBeat {
        if (sliced) {
            HbmWBeat b = *p.w_slice;
            p.w_slice.reset();
            return b;
        }
        return pop_cdc(p.w, k);
    };

    // AR: one burst per tick, in order behind any burst whose chunks the
    // engine has not all queued yet.
    if (ar_ready()) {
        const bool tail_open = !p.reads.empty() && p.reads.back().chunks_issued < params_.beats;
        HbmArCmd peek = sliced ? *p.ar_slice : p.ar.q[p.ar.popped - p.ar.erased].payload;
        if (!tail_open && dram_will_accept(peek.axi_addr, false)) {
            HbmArCmd c = ar_take();
            ReadBurst r;
            r.cmd = c;
            r.accept_tick = k;
            r.chunk_done.fill(-1);
            if (params_.axi_fixed) {
                for (uint32_t i = 0; i < params_.beats; ++i) {
                    r.chunk_done[i] = k + static_cast<int64_t>(read_latency_for(port));
                }
                r.chunks_issued = params_.beats;
            }
            p.reads.push_back(r);
            const uint32_t pc = pseudo_channel_of(c.axi_addr);
            pc_traffic_[pc].reads++;
            pc_traffic_[pc].beats += params_.beats;
        } else {
            ip_refusals_++;
        }
    }

    // AW: attaches to the oldest burst whose data led its address, else
    // opens a burst; the IP holds at most two bursts' data ahead of the DRAM
    // queue (UNMEASURED: the controller's write-data buffering).
    if (aw_ready()) {
        WriteBurst* leading = nullptr;
        for (WriteBurst& b : p.writes) {
            if (!b.have_aw) { leading = &b; break; }
        }
        HbmAwCmd peek = sliced ? *p.aw_slice : p.aw.q[p.aw.popped - p.aw.erased].payload;
        const bool room = leading != nullptr || p.writes.size() < 2;
        if (room && dram_will_accept(peek.axi_addr, true)) {
            HbmAwCmd c = aw_take();
            if (leading == nullptr) {
                WriteBurst b;
                b.beat_tick.fill(-1);
                p.writes.push_back(b);
                leading = &p.writes.back();
            }
            leading->cmd = c;
            leading->have_aw = true;
            leading->aw_tick = k;
            const uint32_t pc = pseudo_channel_of(c.axi_addr);
            pc_traffic_[pc].writes++;
            pc_traffic_[pc].beats += params_.beats;
        } else {
            ip_refusals_++;
        }
    }

    // W: one beat per tick into the oldest burst whose data stream is open.
    if (w_ready()) {
        WriteBurst* target = nullptr;
        for (WriteBurst& b : p.writes) {
            if (b.beats < params_.beats) { target = &b; break; }
        }
        if (target == nullptr && p.writes.size() < 2) {
            WriteBurst b;
            b.beat_tick.fill(-1);
            p.writes.push_back(b);
            target = &p.writes.back();
        }
        if (target != nullptr) {
            HbmWBeat beat = w_take();
            target->beat_tick[target->beats] = k;
            target->beats++;
            (void)beat;
        }
    }
}

// Column transactions toward the engine: the head read burst's residual
// chunks, then the head write burst's chunks as their data has landed.
void HbmFabric::ip_issue_chunks(Port& p, uint32_t port, int64_t k) {
    if (!p.reads.empty()) {
        // The residual of the most recent AR (only the tail can be partial).
        ReadBurst& tail = p.reads.back();
        while (tail.chunks_issued < params_.beats) {
            const uint64_t addr = tail.cmd.axi_addr +
                                  static_cast<uint64_t>(tail.chunks_issued) * params_.beat_bytes;
            if (!dram_will_accept(addr, false)) break;
            dram_add(addr, false, port, tail.cmd.seq, tail.chunks_issued);
            tail.chunks_issued++;
        }
    }
    while (!p.writes.empty()) {
        WriteBurst& w = p.writes.front();
        if (!w.have_aw) break;
        while (w.chunks_issued < w.beats) {
            const uint64_t addr = w.cmd.axi_addr +
                                  static_cast<uint64_t>(w.chunks_issued) * params_.beat_bytes;
            if (!dram_will_accept(addr, true)) break;
            dram_add(addr, true, port, 0, w.chunks_issued);
            w.chunks_issued++;
            w.last_issue_tick = k;
        }
        if (w.chunks_issued == params_.beats) {
            const int64_t lat = params_.axi_fixed
                                    ? static_cast<int64_t>(bresp_latency_for(port))
                                    : static_cast<int64_t>(params_.ip_write_resp_latency);
            p.b_sched.push_back(w.last_issue_tick + lat);
            p.writes.pop_front();
            continue;
        }
        break;
    }
}

// The IP's response faces at tick k: one R beat and one B per port per
// tick, in order, through the return slice into the bridge's crossings.
void HbmFabric::ip_return(Port& p, uint32_t port, int64_t k) {
    (void)port;
    if (!p.reads.empty()) {
        ReadBurst& r = p.reads.front();
        const uint32_t i = r.beats_sent;
        if (i < params_.beats && r.chunk_done[i] >= 0 &&
            k >= r.chunk_done[i] + 1 + static_cast<int64_t>(params_.ip_read_latency) &&
            k >= p.last_r_tick + 1) {
            HbmRBeat beat;
            beat.mshr_id = r.cmd.mshr_id;
            beat.line_addr = r.cmd.line_addr;
            beat.beat = i;
            beat.last = (i + 1 == params_.beats);
            push_to_sm(p.r_out, beat, k + static_cast<int64_t>(params_.reg_slice));
            p.last_r_tick = k;
            r.beats_sent++;
            if (r.beats_sent == params_.beats) p.reads.pop_front();
        }
    }
    if (!p.b_sched.empty() && p.b_sched.front() <= k) {
        push_to_sm(p.b_out, uint8_t{1}, k + static_cast<int64_t>(params_.reg_slice));
        p.b_sched.pop_front();
    }
}

// The crossings' AXI side at tick k: heads handed into free register
// slices, then the RAM-read bookkeeping behind this tick's pops.
void HbmFabric::cross_commands(Port& p, uint32_t port, int64_t k) {
    if (params_.reg_slice != 0) {
        if (!p.ar_slice.has_value() && head_valid(p.ar, k)) {
            HbmArCmd c = pop_cdc(p.ar, k);
            const int64_t pen = current_is_nonlocal(port, c.axi_addr) ? params_.nonlocal_penalty : 0;
            p.ar_slice = c;
            p.ar_slice_ready = k + static_cast<int64_t>(params_.reg_slice) + pen;
        }
        if (!p.aw_slice.has_value() && head_valid(p.aw, k)) {
            HbmAwCmd c = pop_cdc(p.aw, k);
            const int64_t pen = current_is_nonlocal(port, c.axi_addr) ? params_.nonlocal_penalty : 0;
            p.aw_slice = c;
            p.aw_slice_ready = k + static_cast<int64_t>(params_.reg_slice) + pen;
        }
        if (!p.w_slice.has_value() && head_valid(p.w, k)) {
            p.w_slice = pop_cdc(p.w, k);
            p.w_slice_ready = k + static_cast<int64_t>(params_.reg_slice);
        }
    }
    issue_cdc(p.ar, k);
    issue_cdc(p.aw, k);
    issue_cdc(p.w, k);
}

// ---- the report ---------------------------------------------------------------

void HbmFabric::report(std::ostream& out) const {
    out << "HBM fabric (" << (params_.axi_fixed ? "axi_fixed" : "dramsim3") << "): "
        << params_.num_ports << " ports, " << params_.dram_channels
        << " pseudo-channels, " << axi_tick_ << " AXI ticks, " << dram_ticks_
        << " DRAM ticks, " << ip_refusals_ << " IP refusals\n";
    for (uint32_t pc = 0; pc < pc_traffic_.size(); ++pc) {
        const PcTraffic& t = pc_traffic_[pc];
        if (t.reads == 0 && t.writes == 0) continue;
        out << "  PC " << pc << ": reads=" << t.reads << " writes=" << t.writes
            << " beats=" << t.beats << "\n";
    }
}

void HbmFabric::report_json(std::ostream& out) const {
    out << "  \"hbm_fabric_model\": \"" << (params_.axi_fixed ? "axi_fixed" : "dramsim3")
        << "\",\n  \"hbm_axi_ticks\": " << axi_tick_
        << ",\n  \"hbm_dram_ticks\": " << dram_ticks_
        << ",\n  \"hbm_ip_refusal_ticks\": " << ip_refusals_
        << ",\n  \"hbm_pc_reads\": [";
    for (uint32_t pc = 0; pc < pc_traffic_.size(); ++pc) {
        if (pc > 0) out << ", ";
        out << pc_traffic_[pc].reads;
    }
    out << "],\n  \"hbm_pc_writes\": [";
    for (uint32_t pc = 0; pc < pc_traffic_.size(); ++pc) {
        if (pc > 0) out << ", ";
        out << pc_traffic_[pc].writes;
    }
    out << "]";
}

// ===========================================================================
// The channel: the bridge in the SM domain
// ===========================================================================

HbmF2Channel::HbmF2Channel(std::shared_ptr<HbmFabric> fabric, uint32_t port,
                           const std::array<uint32_t, 2>& slice_base, Stats& stats)
    : fabric_(std::move(fabric)),
      port_(port),
      slice_base_(slice_base),
      stats_(stats),
      beats_(fabric_->params().beats),
      line_bytes_(fabric_->params().line_bytes),
      max_outstanding_writes_(fabric_->params().max_outstanding_writes) {
    if (port_ >= fabric_->params().num_ports) {
        throw std::invalid_argument("HbmF2Channel: port index beyond the fabric's ports");
    }
    read_arrival_.initialize(std::vector<uint64_t>(64, 0));
    register_state(&read_request_, &write_request_, &cmds_, &wr_beat_, &owr_ring_,
                   &owr_cnt_, &rd_beats_, &pending_resp_, &b_pops_due_, &read_arrival_);
}

uint64_t HbmF2Channel::axi_address_of(uint32_t line_addr) const {
    const uint64_t byte_addr = static_cast<uint64_t>(line_addr) * line_bytes_;
    const uint32_t half = static_cast<uint32_t>((byte_addr >> 31) & 1u);
    return (static_cast<uint64_t>(slice_base_[half]) << 29) | (byte_addr & 0x1FFFFFFFull);
}

bool HbmF2Channel::current_raw_hold(uint32_t line_addr) const {
    for (uint32_t tag : owr_ring_.current()) {
        if (tag == line_addr) return true;
    }
    return false;
}

void HbmF2Channel::set_next_read_request(uint32_t line_addr, uint32_t mshr_id) {
    auto& rr = read_request_.next_mut();
    rr.valid = true;
    rr.line_addr = line_addr;
    rr.mshr_id = mshr_id;
    trace_read_request(line_addr, mshr_id);
}

void HbmF2Channel::set_next_write_request(uint32_t line_addr) {
    auto& wr = write_request_.next_mut();
    wr.valid = true;
    wr.line_addr = line_addr;
    trace_write_request(line_addr);
}

bool HbmF2Channel::submit_read(uint32_t line_addr, uint32_t mshr_id) {
    // Test-direct path: the command stands at the face from the next
    // evaluate, as one forwarded by the splitter would.
    Cmd c;
    c.is_write = false;
    c.line_addr = line_addr;
    c.mshr_id = mshr_id;
    c.arrival_cycle = sm_cycle_ + 1;
    cmds_.next_mut().push_back(c);
    return true;
}

bool HbmF2Channel::submit_write(uint32_t line_addr) {
    Cmd c;
    c.is_write = true;
    c.line_addr = line_addr;
    c.arrival_cycle = sm_cycle_ + 1;
    cmds_.next_mut().push_back(c);
    return true;
}

void HbmF2Channel::stage_response_pop() {
    if (!mem_responses_ || mem_responses_->current_empty()) return;
    const MemoryResponse& resp = mem_responses_->current_front();
    trace_read_response(resp.line_addr, resp.mshr_id);
    mem_responses_->stage_pop();
}

void HbmF2Channel::stage_write_ack_pop() {
    if (!mem_write_acks_ || mem_write_acks_->current_empty()) return;
    trace_write_ack(mem_write_acks_->current_front().line_addr);
    mem_write_acks_->stage_pop();
}

void HbmF2Channel::evaluate_fabric() {
    sm_cycle_++;
    const uint64_t X = sm_cycle_;
    request_stall_.reset();

    // 1. Reads whose last beat stood at the face last cycle complete now
    //    (the transport's metadata push rides the last beat's register).
    auto& pending = pending_resp_.next_mut();
    while (!pending.empty() && pending.front().stage_cycle <= X) {
        const PendingResponse& pr = pending.front();
        if (mem_responses_) mem_responses_->stage_push(pr.resp);
        stats_.external_read_latency_total += (X - pr.arrival_cycle);
        stats_.external_read_latency_count++;
        pending.pop_front();
    }

    // 2. BRESPs. A B event standing at the crossing's head in cycle Y is
    //    the `wr_complete` pulse the splitter consumes in Y, so its ack is
    //    staged one cycle earlier; the RAW ring's pop lands at Y's edge.
    auto& pops_due = b_pops_due_.next_mut();
    auto& ring = owr_ring_.next_mut();
    while (!pops_due.empty() && pops_due.front() <= X) {
        pops_due.pop_front();
        if (!ring.empty()) ring.pop_front();
        if (owr_cnt_.next() > 0) owr_cnt_.next_mut() -= 1;
    }
    while (true) {
        const uint64_t ready = fabric_->current_b_ready_cycle(port_);
        if (ready == 0 || ready > X + 1) break;
        fabric_->pop_b(port_);
        const size_t acked = pops_due.size();
        MemoryResponse ack;
        ack.line_addr = (acked < ring.size()) ? ring[acked] : 0u;
        ack.mshr_id = 0;
        ack.is_write = true;
        if (mem_write_acks_) mem_write_acks_->stage_push(ack);
        pops_due.push_back(std::max(ready, X + 1));
    }

    // 3. The R beat standing at the face this cycle, if any.
    if (fabric_->current_has_r_beat(port_, X)) {
        const HbmRBeat beat = fabric_->pop_r_beat(port_);
        if (rd_beats_.next() > 0) rd_beats_.next_mut() -= 1;
        if (beat.last) {
            PendingResponse pr;
            pr.resp.line_addr = beat.line_addr;
            pr.resp.mshr_id = beat.mshr_id;
            pr.resp.is_write = false;
            pr.stage_cycle = X + 1;
            const auto& arrivals = read_arrival_.current();
            pr.arrival_cycle = beat.mshr_id < arrivals.size() ? arrivals[beat.mshr_id] : X;
            pending.push_back(pr);
        }
    }

    // 4. The command the splitter forwarded last cycle stands at the face.
    auto& cmds = cmds_.next_mut();
    if (read_request_.current().valid) {
        const PendingMemoryRequest& rr = read_request_.current();
        Cmd c;
        c.is_write = false;
        c.line_addr = rr.line_addr;
        c.mshr_id = rr.mshr_id;
        c.arrival_cycle = X;
        cmds.push_back(c);
        auto& arrivals = read_arrival_.next_mut();
        if (rr.mshr_id < arrivals.size()) arrivals[rr.mshr_id] = X;
    }
    if (write_request_.current().valid) {
        Cmd c;
        c.is_write = true;
        c.line_addr = write_request_.current().line_addr;
        c.arrival_cycle = X;
        cmds.push_back(c);
    }

    // 5. Admission at the face (avl_waitrequest).
    if (!cmds.empty()) {
        const Cmd head = cmds.front();
        const uint64_t axi_addr = axi_address_of(head.line_addr);
        const uint32_t pc = fabric_->pseudo_channel_of(axi_addr);
        if (!head.is_write) {
            const bool raw = current_raw_hold(head.line_addr);
            const bool full = fabric_->current_ar_full(port_, X);
            if (raw || full) {
                stats_.hbm_bridge_stall_cycles++;
                if (raw) stats_.hbm_bridge_raw_hold_cycles++;
            } else {
                HbmArCmd cmd;
                cmd.axi_addr = axi_addr;
                cmd.line_addr = head.line_addr;
                cmd.mshr_id = head.mshr_id;
                fabric_->push_ar(port_, cmd, X);
                rd_beats_.next_mut() += beats_;
                cmds.pop_front();
                stats_.external_memory_reads++;
                stats_.hbm_pc_reads[pc]++;
                stats_.hbm_pc_beats[pc] += beats_;
                if (fabric_->current_is_nonlocal(port_, axi_addr)) stats_.hbm_nonlocal_accesses++;
            }
        } else {
            const uint32_t b = wr_beat_.next();
            const bool first = (b == 0);
            bool blocked = fabric_->current_w_full(port_, X);
            if (first) {
                blocked = blocked || fabric_->current_aw_full(port_, X) ||
                          owr_cnt_.current() >= max_outstanding_writes_;
            }
            if (blocked) {
                stats_.hbm_bridge_stall_cycles++;
            } else {
                if (first) {
                    HbmAwCmd cmd;
                    cmd.axi_addr = axi_addr;
                    cmd.line_addr = head.line_addr;
                    fabric_->push_aw(port_, cmd, X);
                    ring.push_back(head.line_addr);
                    owr_cnt_.next_mut() += 1;
                    stats_.external_memory_writes++;
                    stats_.hbm_pc_writes[pc]++;
                    stats_.hbm_pc_beats[pc] += beats_;
                    if (fabric_->current_is_nonlocal(port_, axi_addr)) stats_.hbm_nonlocal_accesses++;
                }
                HbmWBeat beat;
                beat.beat = b;
                beat.last = (b + 1 == beats_);
                fabric_->push_w(port_, beat, X);
                if (beat.last) {
                    cmds.pop_front();
                    wr_beat_.set_next(0);
                } else {
                    wr_beat_.set_next(b + 1);
                }
            }
        }
    }

    // 6. The backward stall the splitter reads before forwarding a write
    //    next cycle: the face is still held two cycles out — the beats
    //    left after this cycle, one accepted per cycle at best, reach past
    //    the cycle the forwarded command would be presented in.
    uint64_t pending_beats = 0;
    for (size_t i = 0; i < cmds.size(); ++i) {
        const Cmd& c = cmds[i];
        if (!c.is_write) {
            pending_beats += 1;
        } else {
            pending_beats += beats_ - (i == 0 ? wr_beat_.next() : 0u);
        }
    }
    if (pending_beats >= 2) request_stall_.drive(true);
}

void HbmF2Channel::commit() {
    commit_all();
}

void HbmF2Channel::reset() {
    reset_all();
    read_arrival_.initialize(std::vector<uint64_t>(64, 0));
    request_stall_.reset();
    sm_cycle_ = 0;
    fabric_->reset_port(port_);
}

bool HbmF2Channel::is_idle() const {
    // A-I7's idle plus the SM-side transport: nothing presented, no read
    // beat owed, no write un-BRESP'd, no burst mid-capture, no completion
    // waiting.
    if (read_request_.current().valid || read_request_.next().valid) return false;
    if (write_request_.current().valid || write_request_.next().valid) return false;
    if (!cmds_.current().empty()) return false;
    if (rd_beats_.current() != 0 || owr_cnt_.current() != 0) return false;
    if (wr_beat_.current() != 0) return false;
    if (!pending_resp_.current().empty() || !b_pops_due_.current().empty()) return false;
    if (mem_responses_ && !mem_responses_->current_empty()) return false;
    if (mem_write_acks_ && !mem_write_acks_->current_empty()) return false;
    return true;
}

size_t HbmF2Channel::in_flight_count() const {
    return (rd_beats_.current() + beats_ - 1) / beats_ + owr_cnt_.current() +
           cmds_.current().size();
}

} // namespace gpu_sim
