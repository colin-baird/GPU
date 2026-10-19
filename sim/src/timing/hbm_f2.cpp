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

// THE SWITCH: the HBM IP's global-addressing AXI switch, eight 4x4 blocks of
// four ports and four pseudo-channels each, blocks 0-3 on one stack and 4-7
// on the other (resources/aws_f2_target.md, Calibration basis). A port
// reaches its own block's pseudo-channels directly.
//
// A command to a pseudo-channel d blocks away pays `2d - 1` AXI ticks, plus
// 9 when the path crosses between the stacks, on its way to the IP: the
// published lone-read latencies over local (page hit, AXI port group to
// pseudo-channel 0) are +1 / +3 / +5 at one to three blocks and +16 / +18 /
// +20 / +22 at four to seven, every point exact. The delay is a pipeline,
// not an occupancy, so non-local commands still stream one per tick.
constexpr uint32_t kXbarTicksPerBlock = 2;
constexpr uint32_t kXbarStackCrossTicks = 9;
constexpr uint32_t kXbarBlocksPerStack = 4;
// A non-local access's data crosses a lateral link: each block has two, one
// shared by its ports {4b, 4b+1} and one by {4b+2, 4b+3} (the hardware has
// such a pair toward each neighbour; the model keeps one whichever way the
// path leaves), each at half the port rate. An R beat holds its pair's read
// link two ticks; a write burst holds the write link two per W beat plus two
// for the master switch (the published write efficiencies -- 24.9 / 33.3 /
// 39.9 / 44.4 / 47 % at 1 / 2 / 4 / 8 / 16 beats -- are beats / (2 * beats
// + 2)); a pair's two masters alternate when both wait. Only the requesting
// port's own block is modeled: contention on intermediate hops and several
// blocks converging on one destination block are not (that block's two links,
// ~2 x 7.2 GB/s, roughly coincide with the target pseudo-channel's own
// ~13 GB/s, which the DRAM model binds).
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
    p.slice_remap = (config.hbm_slice_map != "passthrough");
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
    // ("passthrough" uses no slice base; the identity pair stands in.)
    if (config.hbm_slice_map != "local" || config.num_sms == 1) {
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
// The AXI side
// ===========================================================================

HbmAxiFabric::HbmAxiFabric(const HbmF2Params& params)
    : params_(params),
      ports_(params_.num_ports),
      r_links_((params_.num_ports + 1) / 2),
      w_links_((params_.num_ports + 1) / 2),
      link_want_(params_.num_ports, 0),
      link_grant_(params_.num_ports, 0),
      pc_traffic_(32) {
    if (params_.beats < 1 || params_.beats > 16) {
        throw std::invalid_argument("HbmAxiFabric: a line must be 1..16 beats");
    }
    if (!params_.axi_fixed) build_memory_system();
}

HbmAxiFabric::~HbmAxiFabric() {
#ifdef GPU_SIM_USE_DRAMSIM3
    delete mem_;
#endif
}

void HbmAxiFabric::bind_port(uint32_t port, HbmAxiSource<HbmArCmd>& ar,
                             HbmAxiSource<HbmAwCmd>& aw, HbmAxiSource<HbmWBeat>& w) {
    Port& p = ports_.at(port);
    p.ar = &ar;
    p.aw = &aw;
    p.w = &w;
}

void HbmAxiFabric::reset_port(uint32_t port) {
    Port& p = ports_[port];
    Port fresh;
    fresh.ar = p.ar;
    fresh.aw = p.aw;
    fresh.w = p.w;
    // The burst numbering runs on: a DRAM completion for a burst this port
    // no longer holds names a sequence no new burst reuses, and is dropped
    // at the demux.
    fresh.next_seq = p.next_seq;
    p = fresh;
}

std::string HbmAxiFabric::materialize_ini() const {
    // The engine reads its ini itself; the channel count is the one field
    // the configuration owns, so a copy with that line rewritten is placed
    // beside the engine's output. The copy is named per process: the output
    // directory is shared by every run on the machine, and two concurrent
    // runs rewriting one file truncate it under each other, after which the
    // engine silently falls back to its default geometry and the timing
    // changes (a parallel ctest or benchmark sweep is exactly that case).
    std::ifstream in(params_.ini_path);
    if (!in.is_open()) {
        throw std::invalid_argument("HbmAxiFabric: cannot open hbm_config_path " +
                                    params_.ini_path);
    }
    std::error_code ec;
    std::filesystem::create_directories(params_.output_dir, ec);
    const std::string out_path = params_.output_dir + "/hbm_f2_" +
                                 std::to_string(params_.dram_channels) + "ch_pid" +
                                 std::to_string(static_cast<long>(::getpid())) + ".ini";
    std::ofstream out(out_path);
    if (!out.is_open()) {
        throw std::runtime_error("HbmAxiFabric: cannot write " + out_path);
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

void HbmAxiFabric::build_memory_system() {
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
        "HbmAxiFabric: hbm_fabric_model=\"dramsim3\" requires -DGPU_SIM_USE_DRAMSIM3=ON");
#endif
}

uint32_t HbmAxiFabric::pseudo_channel_of(uint64_t axi_addr) const {
    return static_cast<uint32_t>((axi_addr >> 29) & 31u);
}

bool HbmAxiFabric::current_is_nonlocal(uint32_t port, uint64_t axi_addr) const {
    // The hardened switch is eight 4x4 blocks: a port reaches the four
    // pseudo-channels of its own block directly, everything else over the
    // lateral links.
    return (pseudo_channel_of(axi_addr) / 4u) != (port / 4u);
}

uint32_t HbmAxiFabric::xbar_latency(uint32_t port, uint64_t axi_addr) const {
    if (params_.axi_fixed) return 0;
    const uint32_t src = port / 4u;
    const uint32_t dst = pseudo_channel_of(axi_addr) / 4u;
    if (src == dst) return 0;
    const uint32_t d = src > dst ? src - dst : dst - src;
    const bool cross = (src / kXbarBlocksPerStack) != (dst / kXbarBlocksPerStack);
    return kXbarTicksPerBlock * d - 1u + (cross ? kXbarStackCrossTicks : 0u);
}

bool HbmAxiFabric::lateral(uint32_t port, uint64_t axi_addr) const {
    return !params_.axi_fixed && current_is_nonlocal(port, axi_addr);
}

uint64_t HbmAxiFabric::drain_lateral_stall_ticks(uint32_t port) {
    const uint64_t n = ports_[port].lateral_stalls;
    ports_[port].lateral_stalls = 0;
    return n;
}

uint32_t HbmAxiFabric::read_latency_for(uint32_t port) const {
    return params_.fixed_rd_base + params_.fixed_rd_skew * (port % params_.channels_per_sm);
}

uint32_t HbmAxiFabric::bresp_latency_for(uint32_t port) const {
    return params_.fixed_b_base + params_.fixed_b_skew * (port % params_.channels_per_sm);
}

bool HbmAxiFabric::dram_will_accept(uint64_t addr, bool is_write) const {
    if (params_.axi_fixed) return true;
#ifdef GPU_SIM_USE_DRAMSIM3
    return mem_->WillAcceptTransaction(addr, is_write);
#else
    (void)addr; (void)is_write;
    return true;
#endif
}

void HbmAxiFabric::dram_add(uint64_t addr, bool is_write, uint32_t port, uint64_t seq,
                            uint32_t chunk) {
    if (params_.axi_fixed) return;
#ifdef GPU_SIM_USE_DRAMSIM3
    if (!is_write) waiters_[addr].push_back(Waiter{port, seq, chunk});
    mem_->AddTransaction(addr, is_write);
#else
    (void)addr; (void)is_write; (void)port; (void)seq; (void)chunk;
#endif
}

void HbmAxiFabric::on_read_complete(uint64_t addr) {
    // Invoked inside the engine's ClockTick during run_tick: one callback
    // per transaction added, in address order within a tick.
    auto it = waiters_.find(addr);
    if (it == waiters_.end() || it->second.empty()) return;
    const Waiter w = it->second.front();
    it->second.pop_front();
    if (it->second.empty()) waiters_.erase(it);
    Port& p = ports_[w.port];
    for (ReadBurst& r : p.reads) {
        if (r.seq == w.seq) {
            r.chunk_done[w.chunk] = tick_;
            return;
        }
    }
}

// ---- the command paths --------------------------------------------------------

// Ready at the IP this tick: the oldest entry on the path once its slice and
// switch latency are paid, else -- with no slice and no switch latency to
// pay -- the source's head itself.
template <typename T>
bool HbmAxiFabric::path_ready(const std::deque<HbmStaged<T>>& path,
                              const HbmAxiSource<T>& src, uint32_t port, int64_t k) const {
    if (!path.empty()) return path.front().ready <= k;
    return params_.reg_slice == 0 && src.head_valid(k) &&
           xbar_latency(port, src.head().axi_addr) == 0;
}

template <typename T>
const T& HbmAxiFabric::path_peek(const std::deque<HbmStaged<T>>& path,
                                 const HbmAxiSource<T>& src) const {
    if (!path.empty()) return path.front().payload;
    return src.head();
}

template <typename T>
T HbmAxiFabric::path_take(std::deque<HbmStaged<T>>& path, HbmAxiSource<T>& src, int64_t k) {
    if (!path.empty()) {
        T c = path.front().payload;
        path.pop_front();
        return c;
    }
    return src.pop(k);
}

// The source's head enters the slice and switch pipeline while the path
// holds fewer entries than the slice plus the head's own switch latency, so
// a local command waits for the one-entry slice and a non-local one streams.
template <typename T>
void HbmAxiFabric::path_enter(std::deque<HbmStaged<T>>& path, HbmAxiSource<T>& src,
                              uint32_t port, int64_t k) {
    if (!src.head_valid(k)) return;
    const uint32_t lat = params_.reg_slice + xbar_latency(port, src.head().axi_addr);
    if (lat > 0 && path.size() < lat) {
        path.push_back({src.pop(k), k + static_cast<int64_t>(lat)});
    }
}

// The read beat the port's head burst owes next is due at the IP's R face
// this tick: its chunk has returned, the controller's latency has passed (the
// DRAM model's only: the fixed slave's latency is its whole figure) and the
// port's previous beat went out on an earlier tick.
bool HbmAxiFabric::r_beat_due(const Port& p, int64_t k) const {
    if (p.reads.empty()) return false;
    const ReadBurst& r = p.reads.front();
    const uint32_t i = r.beats_sent;
    const int64_t ctrl = params_.axi_fixed ? 0 : static_cast<int64_t>(params_.ip_read_latency);
    return i < r.cmd.beats && r.chunk_done[i] >= 0 && k >= r.chunk_done[i] + 1 + ctrl &&
           k >= p.last_r_tick + 1;
}

HbmAxiFabric::WriteBurst* HbmAxiFabric::open_write(Port& p) {
    for (WriteBurst& b : p.writes) {
        if (!b.closed) return &b;
    }
    return nullptr;
}

// The IP can take a W beat: some burst's data stream is open, or a new
// burst can open (two bursts' data at most ahead of the DRAM queue).
bool HbmAxiFabric::w_has_room(Port& p) const {
    return open_write(p) != nullptr || p.writes.size() < 2;
}

// One tick's grants on one direction's lateral links from the requests in
// `link_want_`: a free link goes to its lone requester, or to the pair
// member that did not hold it last when both wait; a requester left without
// a grant stalls this tick.
void HbmAxiFabric::arbitrate_links(std::vector<LateralLink>& links, int64_t k) {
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

void HbmAxiFabric::run_tick(int64_t k) {
    tick_ = k;
    // The write-direction links, ahead of the IP's W face: a port asks for
    // its link when a non-local W beat stands ready and the IP has room.
    for (uint32_t i = 0; i < params_.num_ports; ++i) {
        Port& p = ports_[i];
        link_want_[i] = path_ready(p.w_path, *p.w, i, k) && w_has_room(p) &&
                        lateral(i, path_peek(p.w_path, *p.w).axi_addr);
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
    // The returns, then each source's head into its slice and switch path.
    for (uint32_t i = 0; i < params_.num_ports; ++i) {
        Port& p = ports_[i];
        ip_return(p, i, k);
        path_enter(p.ar_path, *p.ar, i, k);
        path_enter(p.aw_path, *p.aw, i, k);
        path_enter(p.w_path, *p.w, i, k);
    }
    ticks_run_++;
}

// The IP's command faces at tick k: each of AR / AW / W ready at the end of
// its slice and switch path (or, with neither, at the source's head) is
// taken when the IP can queue it; a non-local W beat also needs this tick's
// grant of its master pair's write link.
void HbmAxiFabric::ip_accept(Port& p, uint32_t port, int64_t k) {
    // AR: one burst per tick, in order behind any burst whose chunks the
    // engine has not all queued yet.
    if (path_ready(p.ar_path, *p.ar, port, k)) {
        const bool tail_open =
            !p.reads.empty() && p.reads.back().chunks_issued < p.reads.back().cmd.beats;
        if (!tail_open && dram_will_accept(path_peek(p.ar_path, *p.ar).axi_addr, false)) {
            ReadBurst r;
            r.cmd = path_take(p.ar_path, *p.ar, k);
            r.seq = p.next_seq++;
            r.chunk_done.fill(-1);
            if (params_.axi_fixed) {
                for (uint32_t i = 0; i < r.cmd.beats; ++i) {
                    r.chunk_done[i] = k + static_cast<int64_t>(read_latency_for(port));
                }
                r.chunks_issued = r.cmd.beats;
            }
            const uint32_t pc = pseudo_channel_of(r.cmd.axi_addr);
            pc_traffic_[pc].reads++;
            pc_traffic_[pc].beats += r.cmd.beats;
            p.reads.push_back(r);
        } else {
            ip_refusals_++;
        }
    }

    // AW: attaches to the oldest burst whose data led its address, else
    // opens a burst; the IP holds at most two bursts' data ahead of the DRAM
    // queue (a model constant: the controller's write-data buffering is not
    // published).
    if (path_ready(p.aw_path, *p.aw, port, k)) {
        WriteBurst* leading = nullptr;
        for (WriteBurst& b : p.writes) {
            if (!b.have_aw) { leading = &b; break; }
        }
        const bool room = leading != nullptr || p.writes.size() < 2;
        if (room && dram_will_accept(path_peek(p.aw_path, *p.aw).axi_addr, true)) {
            const HbmAwCmd c = path_take(p.aw_path, *p.aw, k);
            if (leading == nullptr) {
                p.writes.emplace_back();
                leading = &p.writes.back();
            }
            leading->cmd = c;
            leading->have_aw = true;
            const uint32_t pc = pseudo_channel_of(c.axi_addr);
            pc_traffic_[pc].writes++;
            pc_traffic_[pc].beats += c.beats;
        } else {
            ip_refusals_++;
        }
    }

    // W: one beat per tick into the oldest burst whose data stream is open
    // (the AW above never changes whether one is: it opens a burst only
    // when fewer than two are held, which already leaves the W face room).
    // A non-local beat crosses its pair's write link, which it holds for
    // two ticks, and the burst's last beat two more.
    if (path_ready(p.w_path, *p.w, port, k) && w_has_room(p)) {
        const bool over_link = lateral(port, path_peek(p.w_path, *p.w).axi_addr);
        if (!over_link || link_grant_[port] != 0) {
            WriteBurst* target = open_write(p);
            if (target == nullptr) {
                p.writes.emplace_back();
                target = &p.writes.back();
            }
            const HbmWBeat beat = path_take(p.w_path, *p.w, k);
            target->beats++;
            if (beat.last) target->closed = true;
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
void HbmAxiFabric::ip_issue_chunks(Port& p, uint32_t port, int64_t k) {
    if (!p.reads.empty()) {
        // The residual of the most recent AR (only the tail can be partial).
        ReadBurst& tail = p.reads.back();
        while (tail.chunks_issued < tail.cmd.beats) {
            const uint64_t addr = tail.cmd.axi_addr +
                                  static_cast<uint64_t>(tail.chunks_issued) * params_.beat_bytes;
            if (!dram_will_accept(addr, false)) break;
            dram_add(addr, false, port, tail.seq, tail.chunks_issued);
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
        if (w.closed && w.chunks_issued == w.beats) {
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
// tick, in order, through the return slice to the sink. A beat for a
// non-local burst also needs this tick's grant of its master pair's read
// link, which it then holds for two ticks.
void HbmAxiFabric::ip_return(Port& p, uint32_t port, int64_t k) {
    const int64_t slice = static_cast<int64_t>(params_.reg_slice);
    if (r_beat_due(p, k)) {
        ReadBurst& r = p.reads.front();
        const bool over_link = lateral(port, r.cmd.axi_addr);
        if (!over_link || link_grant_[port] != 0) {
            const uint32_t i = r.beats_sent;
            HbmRBeat beat;
            beat.mshr_id = r.cmd.mshr_id;
            beat.line_addr = r.cmd.line_addr;
            beat.beat = i;
            beat.last = (i + 1 == r.cmd.beats);
            sink_->r_beat(port, beat, k + slice);
            p.last_r_tick = k;
            if (over_link) {
                LateralLink& link = r_links_[port / 2];
                link.free_tick = k + kLateralTicksPerBeat;
                link.last_owner = port;
            }
            r.beats_sent++;
            if (r.beats_sent == r.cmd.beats) p.reads.pop_front();
        }
    }
    if (!p.b_sched.empty() && p.b_sched.front() <= k) {
        sink_->b_resp(port, k + slice);
        p.b_sched.pop_front();
    }
}

// ---- the report ---------------------------------------------------------------

void HbmAxiFabric::report(std::ostream& out) const {
    out << "HBM fabric (" << (params_.axi_fixed ? "axi_fixed" : "dramsim3") << "): "
        << params_.num_ports << " ports, " << params_.dram_channels
        << " pseudo-channels, " << ticks_run_ << " AXI ticks, " << dram_ticks_
        << " DRAM ticks, " << ip_refusals_ << " IP refusals, " << lateral_stalls_
        << " lateral-link stall ticks\n";
    for (uint32_t pc = 0; pc < pc_traffic_.size(); ++pc) {
        const PcTraffic& t = pc_traffic_[pc];
        if (t.reads == 0 && t.writes == 0) continue;
        out << "  PC " << pc << ": reads=" << t.reads << " writes=" << t.writes
            << " beats=" << t.beats << "\n";
    }
}

void HbmAxiFabric::report_json(std::ostream& out) const {
    out << "  \"hbm_fabric_model\": \"" << (params_.axi_fixed ? "axi_fixed" : "dramsim3")
        << "\",\n  \"hbm_axi_ticks\": " << ticks_run_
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
// The simulator's fabric: the crossings in front of the AXI side
// ===========================================================================

template <typename T>
void HbmFabric::push_cdc(HbmCdcToAxi<T>& x, const T& payload, uint64_t sm_cycle) {
    typename HbmCdcToAxi<T>::Entry e;
    e.payload = payload;
    e.push_cycle = sm_cycle;
    e.k_first = params().first_axi_tick_after(sm_cycle);
    x.q.push_back(e);
}

// The writer's registered full flag in `sm_cycle`: pushes through the
// previous edge, less the entries whose AXI-side RAM read stood before the
// edge two before that (the read pointer crosses two synchronizer edges and
// the flag is registered at the third).
template <typename T>
bool HbmFabric::writer_full(HbmCdcToAxi<T>& x, uint64_t sm_cycle) {
    const int64_t horizon =
        (static_cast<int64_t>(sm_cycle) - 3) * static_cast<int64_t>(params().sm_period);
    auto freed = [&](const typename HbmCdcToAxi<T>::Entry& e) {
        return e.issue_tick >= 0 &&
               (e.issue_tick + 1) * static_cast<int64_t>(params().axi_period) < horizon;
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

// The RAM read of the next entry issues once its write pointer has crossed
// (two AXI edges after the push) and the output path — the read bus and
// the head — holds at most one entry after this tick's pop.
template <typename T>
void HbmFabric::issue_cdc(HbmCdcToAxi<T>& x, int64_t k) {
    const uint64_t idx = x.issued - x.erased;
    if (idx >= x.q.size()) return;
    auto& e = x.q[idx];
    const int64_t sync_edges = static_cast<int64_t>(params().cdc_latency) - 2;
    if (k < e.k_first + sync_edges) return;
    if (x.issued - x.popped > 1) return;
    e.issue_tick = k;
    x.issued++;
}

template <typename T>
void HbmFabric::push_to_sm(HbmCdcToSm<T>& x, const T& payload, int64_t k) {
    typename HbmCdcToSm<T>::Entry e;
    e.payload = payload;
    const uint64_t own = params().first_sm_cycle_after(k) + params().cdc_latency;
    e.sm_ready = std::max(own, x.last_ready + 1);
    x.last_ready = e.sm_ready;
    x.q.push_back(e);
}

HbmFabric::HbmFabric(const SimConfig& config)
    : ip_(HbmF2Params::from_config(config)), ports_(ip_.params().num_ports) {
    for (uint32_t i = 0; i < params().num_ports; ++i) {
        Port& p = ports_[i];
        p.ar.depth = params().ar_depth;
        p.aw.depth = params().aw_depth;
        p.w.depth = params().w_depth;
        ip_.bind_port(i, p.ar, p.aw, p.w);
    }
    ip_.bind_sink(*this);
}

HbmFabric::~HbmFabric() = default;

void HbmFabric::r_beat(uint32_t port, const HbmRBeat& beat, int64_t k) {
    push_to_sm(ports_[port].r_out, beat, k);
}

void HbmFabric::b_resp(uint32_t port, int64_t k) {
    push_to_sm(ports_[port].b_out, uint8_t{1}, k);
}

// ---- the SM-domain faces ----------------------------------------------------

namespace {

// A command's burst length at a face, 0 meaning one line; AXI3 caps a burst
// at 16 beats, and the IP's per-burst bookkeeping is sized to it.
uint32_t burst_beats(uint32_t beats, uint32_t line_beats) {
    if (beats == 0) return line_beats;
    if (beats > 16) throw std::logic_error("HbmFabric: a burst is 1..16 beats");
    return beats;
}

} // namespace

void HbmFabric::push_ar(uint32_t port, const HbmArCmd& cmd, uint64_t sm_cycle) {
    HbmArCmd c = cmd;
    c.beats = burst_beats(c.beats, params().beats);
    push_cdc(ports_[port].ar, c, sm_cycle);
}

void HbmFabric::push_aw(uint32_t port, const HbmAwCmd& cmd, uint64_t sm_cycle) {
    HbmAwCmd c = cmd;
    c.beats = burst_beats(c.beats, params().beats);
    push_cdc(ports_[port].aw, c, sm_cycle);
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
    Port& p = ports_[port];
    p = Port{};
    p.ar.depth = params().ar_depth;
    p.aw.depth = params().aw_depth;
    p.w.depth = params().w_depth;
    ip_.reset_port(port);
}

void HbmFabric::tick_after_sm_cycle() {
    sm_cycle_++;
    // Every AXI tick whose end edge lies at or before the end of the NEXT
    // SM cycle: the ticks between this edge and the one the SMs will
    // commit next. Commands pushed at this edge are visible to them from
    // their crossings' first-tick-after rule; nothing they produce can
    // reach an SM before its own crossing latency.
    const uint64_t limit = (sm_cycle_ + 1) * params().sm_period;
    while (static_cast<uint64_t>(axi_tick_ + 1) * params().axi_period <= limit) {
        ip_.run_tick(axi_tick_);
        // The crossings' RAM reads behind this tick's pops.
        for (Port& p : ports_) {
            issue_cdc(p.ar, axi_tick_);
            issue_cdc(p.aw, axi_tick_);
            issue_cdc(p.w, axi_tick_);
        }
        axi_tick_++;
    }
}

// ===========================================================================
// The AXI side driven from a bridge's AXI planes
// ===========================================================================

HbmAxiFaces::HbmAxiFaces(const HbmF2Params& params)
    : ip_(params), ports_(ip_.params().num_ports) {
    for (uint32_t i = 0; i < ports_.size(); ++i) {
        Port& p = ports_[i];
        ip_.bind_port(i, p.ar, p.aw, p.w);
    }
    ip_.bind_sink(*this);
}

void HbmAxiFaces::r_beat(uint32_t port, const HbmRBeat& beat, int64_t k) {
    ports_[port].r_due.emplace_back(k, beat);
}

void HbmAxiFaces::b_resp(uint32_t port, int64_t k) {
    ports_[port].b_due.push_back(k);
}

void HbmAxiFaces::tick(const std::vector<Presented>& in, std::vector<Driven>& out) {
    if (in.size() != ports_.size()) {
        throw std::invalid_argument("HbmAxiFaces: one Presented entry per port");
    }
    const int64_t k = tick_;
    for (uint32_t i = 0; i < ports_.size(); ++i) {
        Port& p = ports_[i];
        const Presented& f = in[i];
        // What no AXI3 master may present; the IP's per-burst bookkeeping is
        // sized to the 16-beat cap, so it is refused rather than modeled.
        if ((f.ar_valid && (f.ar_beats < 1 || f.ar_beats > 16)) ||
            (f.aw_valid && (f.aw_beats < 1 || f.aw_beats > 16))) {
            throw std::logic_error("HbmAxiFaces: AxLEN + 1 outside 1..16");
        }
        if (f.w_valid && !f.w_last && p.w_open_beats + 1 >= 16) {
            throw std::logic_error("HbmAxiFaces: a W burst past 16 beats without WLAST");
        }
        p.ar.valid = f.ar_valid;
        p.ar.taken = false;
        p.ar.payload = HbmArCmd{};
        p.ar.payload.axi_addr = f.ar_addr;
        p.ar.payload.line_addr = static_cast<uint32_t>(f.ar_addr / ip_.params().line_bytes);
        p.ar.payload.beats = f.ar_beats;
        p.aw.valid = f.aw_valid;
        p.aw.taken = false;
        p.aw.payload = HbmAwCmd{};
        p.aw.payload.axi_addr = f.aw_addr;
        p.aw.payload.line_addr = static_cast<uint32_t>(f.aw_addr / ip_.params().line_bytes);
        p.aw.payload.beats = f.aw_beats;
        // A W beat's destination is its burst's AW: the oldest handshaken AW
        // whose data has not closed, else -- when no burst's data has closed
        // ahead of its AW -- the AW standing at the face now. Without either,
        // the beat waits for its AW.
        p.w.taken = false;
        p.w.valid = false;
        if (f.w_valid) {
            if (!p.aw_unmatched.empty()) {
                p.w.payload.axi_addr = p.aw_unmatched.front();
                p.w.valid = true;
            } else if (p.w_ahead == 0 && f.aw_valid) {
                p.w.payload.axi_addr = f.aw_addr;
                p.w.valid = true;
            }
            p.w.payload.last = f.w_last;
        }
    }

    ip_.run_tick(k);

    out.assign(ports_.size(), Driven{});
    for (uint32_t i = 0; i < ports_.size(); ++i) {
        Port& p = ports_[i];
        Driven& d = out[i];
        d.ar_ready = p.ar.taken;
        d.aw_ready = p.aw.taken;
        d.w_ready = p.w.taken;
        if (p.aw.taken) {
            if (p.w_ahead > 0) {
                p.w_ahead--;  // its data closed before it
            } else {
                p.aw_unmatched.push_back(p.aw.payload.axi_addr);
            }
        }
        if (p.w.taken) {
            if (p.w.payload.last) {
                p.w_open_beats = 0;
                // The burst's AW: handshaken earlier or beside it this tick,
                // else still to come.
                if (!p.aw_unmatched.empty()) {
                    p.aw_unmatched.pop_front();
                } else {
                    p.w_ahead++;
                }
            } else {
                p.w_open_beats++;
            }
        }
        if (!p.r_due.empty()) {
            if (p.r_due.front().first < k) {
                throw std::logic_error("HbmAxiFaces: an R beat fell due off its tick");
            }
            if (p.r_due.front().first == k) {
                const HbmRBeat& b = p.r_due.front().second;
                d.r_valid = true;
                d.r_beat = b.beat;
                d.r_last = b.last;
                p.r_due.pop_front();
            }
        }
        if (!p.b_due.empty()) {
            if (p.b_due.front() < k) {
                throw std::logic_error("HbmAxiFaces: a B fell due off its tick");
            }
            if (p.b_due.front() == k) {
                d.b_valid = true;
                p.b_due.pop_front();
            }
        }
    }
    tick_++;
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
    // The SLICE_REMAP = 0 build zero-extends the SM address unchanged.
    if (!fabric_->params().slice_remap) return byte_addr;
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
        const uint32_t pc = fabric_->axi().pseudo_channel_of(axi_addr);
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
                cmd.beats = beats_;
                fabric_->push_ar(port_, cmd, X);
                rd_beats_.next_mut() += beats_;
                cmds.pop_front();
                stats_.external_memory_reads++;
                stats_.hbm_pc_reads[pc]++;
                stats_.hbm_pc_beats[pc] += beats_;
                if (fabric_->axi().current_is_nonlocal(port_, axi_addr)) stats_.hbm_nonlocal_accesses++;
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
                    cmd.beats = beats_;
                    fabric_->push_aw(port_, cmd, X);
                    ring.push_back(head.line_addr);
                    owr_cnt_.next_mut() += 1;
                    stats_.external_memory_writes++;
                    stats_.hbm_pc_writes[pc]++;
                    stats_.hbm_pc_beats[pc] += beats_;
                    if (fabric_->axi().current_is_nonlocal(port_, axi_addr)) stats_.hbm_nonlocal_accesses++;
                }
                HbmWBeat beat;
                beat.axi_addr = axi_addr;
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
