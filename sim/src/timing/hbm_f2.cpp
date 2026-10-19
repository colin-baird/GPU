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

namespace {

// The global-addressing switch (resources/aws_f2_target.md, Calibration
// basis). Lone-read latency over local, page hit, AXI port group to
// pseudo-channel 0, published for the hardened switch of the same family:
// +1 / +3 / +5 at one to three blocks, +16 / +18 / +20 / +22 at four to
// seven, where the path crosses to the other stack -- `2d - 1` per block
// distance d plus 9 for the stack crossing, every point exact.
constexpr uint32_t kXbarTicksPerBlock = 2;
constexpr uint32_t kXbarStackCrossTicks = 9;
constexpr uint32_t kXbarBlocksPerStack = 4;
// The lateral links run at half the port rate: an R beat holds its link two
// ticks, and a write burst two per W beat plus two for the master switch
// (the published write efficiencies -- 24.9 / 33.3 / 39.9 / 44.4 / 47 % at
// 1 / 2 / 4 / 8 / 16 beats -- are beats / (2 * beats + 2)).
constexpr int64_t kLateralTicksPerBeat = 2;
constexpr int64_t kLateralWriteBurstTicks = 2;

} // namespace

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
      r_links_((params_.num_ports + 1) / 2),
      w_links_((params_.num_ports + 1) / 2),
      link_want_(params_.num_ports, 0),
      link_grant_(params_.num_ports, 0),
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
    // The hardened switch is eight 4x4 blocks: a port reaches the four
    // pseudo-channels of its own block directly, everything else over the
    // lateral links.
    return (pseudo_channel_of(axi_addr) / 4u) != (port / 4u);
}

uint32_t HbmFabric::xbar_latency(uint32_t port, uint64_t axi_addr) const {
    if (params_.axi_fixed) return 0;
    const uint32_t src = port / 4u;
    const uint32_t dst = pseudo_channel_of(axi_addr) / 4u;
    if (src == dst) return 0;
    const uint32_t d = src > dst ? src - dst : dst - src;
    const bool cross = (src / kXbarBlocksPerStack) != (dst / kXbarBlocksPerStack);
    return kXbarTicksPerBlock * d - 1u + (cross ? kXbarStackCrossTicks : 0u);
}

bool HbmFabric::lateral(uint32_t port, uint64_t axi_addr) const {
    return !params_.axi_fixed && current_is_nonlocal(port, axi_addr);
}

uint64_t HbmFabric::drain_lateral_stall_ticks(uint32_t port) {
    const uint64_t n = ports_[port].lateral_stalls;
    ports_[port].lateral_stalls = 0;
    return n;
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

// The read beat the port's head burst owes next is due at the IP's R face
// this tick: its chunk has returned, the controller's latency has passed (the
// DRAM model's only: the fixed slave's latency is its whole figure) and the
// port's previous beat went out on an earlier tick.
bool HbmFabric::r_beat_due(const Port& p, int64_t k) const {
    if (p.reads.empty()) return false;
    const ReadBurst& r = p.reads.front();
    const uint32_t i = r.beats_sent;
    const int64_t ctrl = params_.axi_fixed ? 0 : static_cast<int64_t>(params_.ip_read_latency);
    return i < params_.beats && r.chunk_done[i] >= 0 && k >= r.chunk_done[i] + 1 + ctrl &&
           k >= p.last_r_tick + 1;
}

bool HbmFabric::w_beat_ready(const Port& p, uint32_t port, int64_t k) const {
    if (!p.w_path.empty()) return p.w_path.front().ready <= k;
    return params_.reg_slice == 0 && head_valid(p.w, k) &&
           xbar_latency(port, p.w.q[p.w.popped - p.w.erased].payload.axi_addr) == 0;
}

const HbmWBeat& HbmFabric::w_beat_peek(const Port& p) const {
    if (!p.w_path.empty()) return p.w_path.front().payload;
    return p.w.q[p.w.popped - p.w.erased].payload;
}

// The IP can take a W beat: some burst's data stream is open, or a new
// burst can open (two bursts' data at most ahead of the DRAM queue).
bool HbmFabric::w_has_room(const Port& p) const {
    for (const WriteBurst& b : p.writes) {
        if (b.beats < params_.beats) return true;
    }
    return p.writes.size() < 2;
}

// One tick's grants on one direction's lateral links from the requests in
// `link_want_`: a free link goes to its lone requester, or to the pair
// member that did not hold it last when both wait; a requester left without
// a grant stalls this tick.
void HbmFabric::arbitrate_links(std::vector<LateralLink>& links, int64_t k) {
    for (uint32_t l = 0; l < links.size(); ++l) {
        const uint32_t a = 2 * l;
        const uint32_t b = a + 1;
        const bool wa = link_want_[a] != 0;
        const bool wb = b < params_.num_ports && link_want_[b] != 0;
        link_grant_[a] = 0;
        if (b < params_.num_ports) link_grant_[b] = 0;
        if (!wa && !wb) continue;
        uint32_t g = wa ? a : b;
        if (links[l].free_tick > k) {
            g = params_.num_ports;  // nobody
        } else if (wa && wb) {
            g = (links[l].last_owner == a) ? b : a;
        }
        for (uint32_t i : {a, b}) {
            if (i >= params_.num_ports || link_want_[i] == 0) continue;
            if (i == g) {
                link_grant_[i] = 1;
            } else {
                ports_[i].lateral_stalls++;
                lateral_stalls_++;
            }
        }
    }
}

void HbmFabric::run_axi_tick(int64_t k) {
    // The write-direction links, ahead of the IP's W face: a port asks for
    // its link when a non-local W beat stands ready and the IP has room.
    for (uint32_t i = 0; i < params_.num_ports; ++i) {
        const Port& p = ports_[i];
        link_want_[i] = w_beat_ready(p, i, k) && w_has_room(p) &&
                        lateral(i, w_beat_peek(p).axi_addr);
    }
    arbitrate_links(w_links_, k);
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
    // The read-direction links, ahead of the IP's R face: a port asks for
    // its link when a beat for a non-local burst is due.
    for (uint32_t i = 0; i < params_.num_ports; ++i) {
        const Port& p = ports_[i];
        link_want_[i] = r_beat_due(p, k) && lateral(i, p.reads.front().cmd.axi_addr);
    }
    arbitrate_links(r_links_, k);
    for (uint32_t i = 0; i < params_.num_ports; ++i) {
        Port& p = ports_[i];
        ip_return(p, i, k);
        cross_commands(p, i, k);
    }
}

// The IP's command faces at tick k: the AR / AW at the end of its slice and
// switch path (or, with neither, at the crossing's head) and the W beat at
// its slice (or head) are taken when the IP can queue them; a non-local W
// beat also needs this tick's grant of its master pair's write link.
void HbmFabric::ip_accept(Port& p, uint32_t port, int64_t k) {
    const bool sliced = params_.reg_slice != 0;

    // A command's readiness: the oldest entry on its path, else -- with no
    // slice and no switch latency to pay -- the crossing head itself.
    auto ar_ready = [&]() -> bool {
        if (!p.ar_path.empty()) return p.ar_path.front().ready <= k;
        return !sliced && head_valid(p.ar, k) &&
               xbar_latency(port, p.ar.q[p.ar.popped - p.ar.erased].payload.axi_addr) == 0;
    };
    auto ar_peek = [&]() -> const HbmArCmd& {
        if (!p.ar_path.empty()) return p.ar_path.front().payload;
        return p.ar.q[p.ar.popped - p.ar.erased].payload;
    };
    auto ar_take = [&]() -> HbmArCmd {
        if (!p.ar_path.empty()) {
            HbmArCmd c = p.ar_path.front().payload;
            p.ar_path.pop_front();
            return c;
        }
        return pop_cdc(p.ar, k);
    };
    auto aw_ready = [&]() -> bool {
        if (!p.aw_path.empty()) return p.aw_path.front().ready <= k;
        return !sliced && head_valid(p.aw, k) &&
               xbar_latency(port, p.aw.q[p.aw.popped - p.aw.erased].payload.axi_addr) == 0;
    };
    auto aw_peek = [&]() -> const HbmAwCmd& {
        if (!p.aw_path.empty()) return p.aw_path.front().payload;
        return p.aw.q[p.aw.popped - p.aw.erased].payload;
    };
    auto aw_take = [&]() -> HbmAwCmd {
        if (!p.aw_path.empty()) {
            HbmAwCmd c = p.aw_path.front().payload;
            p.aw_path.pop_front();
            return c;
        }
        return pop_cdc(p.aw, k);
    };
    auto w_take = [&]() -> HbmWBeat {
        if (!p.w_path.empty()) {
            HbmWBeat b = p.w_path.front().payload;
            p.w_path.pop_front();
            return b;
        }
        return pop_cdc(p.w, k);
    };

    // AR: one burst per tick, in order behind any burst whose chunks the
    // engine has not all queued yet.
    if (ar_ready()) {
        const bool tail_open = !p.reads.empty() && p.reads.back().chunks_issued < params_.beats;
        if (!tail_open && dram_will_accept(ar_peek().axi_addr, false)) {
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
    // queue (a model constant: the controller's write-data buffering is not
    // published).
    if (aw_ready()) {
        WriteBurst* leading = nullptr;
        for (WriteBurst& b : p.writes) {
            if (!b.have_aw) { leading = &b; break; }
        }
        const bool room = leading != nullptr || p.writes.size() < 2;
        if (room && dram_will_accept(aw_peek().axi_addr, true)) {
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

    // W: one beat per tick into the oldest burst whose data stream is open
    // (the AW above never changes whether one is: it opens a burst only
    // when fewer than two are held, which already leaves the W face room).
    // A non-local beat crosses its pair's write link, which it holds for
    // two ticks, and the burst's last beat two more.
    if (w_beat_ready(p, port, k) && w_has_room(p)) {
        const bool over_link = lateral(port, w_beat_peek(p).axi_addr);
        if (!over_link || link_grant_[port] != 0) {
            WriteBurst* target = nullptr;
            for (WriteBurst& b : p.writes) {
                if (b.beats < params_.beats) { target = &b; break; }
            }
            if (target == nullptr) {
                WriteBurst b;
                b.beat_tick.fill(-1);
                p.writes.push_back(b);
                target = &p.writes.back();
            }
            const HbmWBeat beat = w_take();
            target->beat_tick[target->beats] = k;
            target->beats++;
            if (over_link) {
                LateralLink& link = w_links_[port / 2];
                link.free_tick = k + kLateralTicksPerBeat + (beat.last ? kLateralWriteBurstTicks : 0);
                link.last_owner = port;
            }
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
// tick, in order, through the return slice into the bridge's crossings. A
// beat for a non-local burst also needs this tick's grant of its master
// pair's read link, which it then holds for two ticks.
void HbmFabric::ip_return(Port& p, uint32_t port, int64_t k) {
    if (r_beat_due(p, k)) {
        ReadBurst& r = p.reads.front();
        const bool over_link = lateral(port, r.cmd.axi_addr);
        if (!over_link || link_grant_[port] != 0) {
            const uint32_t i = r.beats_sent;
            HbmRBeat beat;
            beat.mshr_id = r.cmd.mshr_id;
            beat.line_addr = r.cmd.line_addr;
            beat.beat = i;
            beat.last = (i + 1 == params_.beats);
            push_to_sm(p.r_out, beat, k + static_cast<int64_t>(params_.reg_slice));
            p.last_r_tick = k;
            if (over_link) {
                LateralLink& link = r_links_[port / 2];
                link.free_tick = k + kLateralTicksPerBeat;
                link.last_owner = port;
            }
            r.beats_sent++;
            if (r.beats_sent == params_.beats) p.reads.pop_front();
        }
    }
    if (!p.b_sched.empty() && p.b_sched.front() <= k) {
        push_to_sm(p.b_out, uint8_t{1}, k + static_cast<int64_t>(params_.reg_slice));
        p.b_sched.pop_front();
    }
}

// The crossings' AXI side at tick k: heads handed into their slice and
// switch paths (an AR or AW enters while its path holds fewer entries than
// the slice plus its own switch latency, so a local command waits for the
// one-entry slice and a non-local one streams through the pipeline), then
// the RAM-read bookkeeping behind this tick's pops.
void HbmFabric::cross_commands(Port& p, uint32_t port, int64_t k) {
    const uint32_t slice = params_.reg_slice;
    if (head_valid(p.ar, k)) {
        const uint32_t lat =
            slice + xbar_latency(port, p.ar.q[p.ar.popped - p.ar.erased].payload.axi_addr);
        if (lat > 0 && p.ar_path.size() < lat) {
            p.ar_path.push_back({pop_cdc(p.ar, k), k + static_cast<int64_t>(lat)});
        }
    }
    if (head_valid(p.aw, k)) {
        const uint32_t lat =
            slice + xbar_latency(port, p.aw.q[p.aw.popped - p.aw.erased].payload.axi_addr);
        if (lat > 0 && p.aw_path.size() < lat) {
            p.aw_path.push_back({pop_cdc(p.aw, k), k + static_cast<int64_t>(lat)});
        }
    }
    if (head_valid(p.w, k)) {
        const uint32_t lat =
            slice + xbar_latency(port, p.w.q[p.w.popped - p.w.erased].payload.axi_addr);
        if (lat > 0 && p.w_path.size() < lat) {
            p.w_path.push_back({pop_cdc(p.w, k), k + static_cast<int64_t>(lat)});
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
        << " DRAM ticks, " << ip_refusals_ << " IP refusals, " << lateral_stalls_
        << " lateral-link stall ticks\n";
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
        << ",\n  \"hbm_lateral_stall_ticks\": " << lateral_stalls_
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
    stats_.hbm_lateral_stall_ticks += fabric_->drain_lateral_stall_ticks(port_);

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
                beat.axi_addr = axi_addr;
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
