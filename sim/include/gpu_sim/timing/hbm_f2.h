#pragma once

#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/machine_fabric.h"
#include "gpu_sim/timing/reg.h"

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace dramsim3 { class MemorySystem; }

namespace gpu_sim {

// The F2 deployment memory path behind a port splitter's channel face
// (spec §5.6.2, resources/aws_f2_target.md): one `HbmF2Channel` per
// (SM, channel) plays the per-channel Avalon->AXI3 bridge
// (`rtl/core/avl_axi3_bridge.sv`) in the SM's clock domain, and one
// `HbmFabric` shared by every channel of every SM plays everything past the
// bridge's AXI faces — the per-plane register slices of the CL package, the
// HBM IP's 32 pseudo-channel ports and the DRAM behind them (one DRAMSim3
// engine with one channel per pseudo-channel), all on the 450 MHz AXI clock
// and the 900 MHz DRAM clock.
//
// TWO CLOCK DOMAINS, ONE INTEGER TIME BASE. The SM domain and the AXI domain
// are asynchronous in the RTL, crossed by `common/fifo_async` in both
// directions. The model keeps one integer time unit in which both periods
// are whole numbers (250 MHz : 450 MHz is 9 : 5, the CL harness's 18 : 10),
// numbers every SM cycle by the time of the edge that ends it and every AXI
// tick likewise, and turns each crossing into an ordered delay line with the
// FIFO's own arithmetic: a push at one domain's edge is a head in the other
// domain after that domain's 2 synchronizer edges + 1 RAM read + 1 capture
// (`hbm_cdc_latency_cycles`, 4 -- the RTL's `fifo_async` now takes one
// more destination edge for its registered non-empty term, a standing
// divergence until the model is realigned), coincident edges not counting, and the
// heads that follow sustain one per destination cycle. The +0..1 cycle of
// phase the RTL shows per crossing therefore falls out of the edge
// arithmetic rather than being a knob.
//
// THE SCHEDULE OF ONE ISOLATED READ, SM cycles at 250 / AXI at 450 (the
// figure `test_hbm_f2.cpp` pins):
//   N     the SM stages the read
//   N+1   the splitter's request rank
//   N+2   the command stands at the bridge face; accepted, the AR is
//         pushed into the crossing at this cycle's end edge (W)
//   AXI   the AR is a head 4 AXI edges after W (visible in the 5th tick),
//         popped there; one register slice (`hbm_reg_slice_axi`); the IP
//         issues the four 32 B column transactions to the pseudo-channel;
//         each returned chunk becomes an R beat `hbm_ip_read_latency_axi`+1
//         ticks later, beats at one per tick in burst order, the slice again
//   SM    each R beat is a head 4 SM edges after its push, one per cycle;
//         the read completes the cycle after its last beat stood at the face
//         and the splitter presents it two cycles later (§5.6's +2).
//
// The bridge's own state — the AR/AW/W command crossings' writer-side full
// flags (depths 4/4/8, computed against the read pointer's two-edge-stale
// crossed image and registered, so a slot frees at the writer three SM
// edges after the AXI-side RAM read that consumed it), the RAW ring of
// outstanding write line tags popped at BRESP (A-I1, bounded by the
// splitter's posted-write bound), the outstanding read-beat counter and the
// beat-in-burst counter (A-I7's idle) — lives in the channel; the fabric
// carries the crossings' AXI-side pointers because it owns the AXI ticks.
//
// THE FABRIC'S TWO MODELS (`hbm_fabric_model`):
//   "dramsim3"  — the HBM2e pseudo-channels are one DRAMSim3 MemorySystem
//                 with `hbm_dram_channels` channels of 512 MB, 64-bit, BL 4
//                 (one transaction = one 256-bit AXI beat) under the
//                 `chrorabgbaco` mapping that makes the pseudo-channel
//                 address bits [33:29]; the AXI address is the bridge's
//                 slice-remapped 34-bit one, so the pseudo-channel a burst
//                 lands on is the slice map's verdict.
//   "axi_fixed" — a per-port fixed-latency AXI3 slave (the shape of
//                 `rtl/tb/mem_common/axi3_slave.h` without its jitter): the
//                 first R beat `hbm_axi_fixed_read_latency_axi + skew * c`
//                 ticks after the AR, BRESP `hbm_axi_fixed_bresp_latency_axi
//                 + skew * c` after the burst's completion. The calibration
//                 twin of the `cl_core` harness.

// One outbound command crossing (SM -> AXI): the fifo_async arithmetic in
// tick units, shared by the AR, AW and W crossings of a port.
template <typename T>
struct HbmCdcToAxi {
    struct Entry {
        T payload{};
        uint64_t push_cycle = 0;   // the SM cycle whose end edge pushed it
        int64_t k_first = 0;       // first AXI tick strictly after that edge
        int64_t issue_tick = -1;   // AXI tick of the RAM read (read pointer advance)
        int64_t pop_tick = -1;     // AXI tick of the consumer's handshake
    };
    std::deque<Entry> q;
    uint64_t issued = 0;           // running totals over every entry ever pushed
    uint64_t popped = 0;
    uint64_t erased = 0;           // entries retired from `q` (popped and freed)
    int64_t last_pop_tick = -1;
    uint32_t depth = 4;
};

// One inbound crossing (AXI -> SM), drained unconditionally on the SM side:
// only the ordered ready cycles matter.
template <typename T>
struct HbmCdcToSm {
    struct Entry {
        T payload{};
        uint64_t sm_ready = 0;     // the SM cycle in which it stands at the head
    };
    std::deque<Entry> q;
    uint64_t last_ready = 0;
};

struct HbmArCmd {
    uint64_t axi_addr = 0;
    uint32_t line_addr = 0;
    uint32_t mshr_id = 0;
    uint64_t seq = 0;
};
struct HbmAwCmd {
    uint64_t axi_addr = 0;
    uint32_t line_addr = 0;
};
struct HbmWBeat {
    uint32_t beat = 0;
    bool last = false;
};
struct HbmRBeat {
    uint32_t mshr_id = 0;
    uint32_t line_addr = 0;
    uint32_t beat = 0;
    bool last = false;
};

// The parameters both halves share, derived from SimConfig once.
struct HbmF2Params {
    uint32_t num_sms = 1;
    uint32_t channels_per_sm = 4;
    uint32_t num_ports = 4;
    uint32_t line_bytes = 128;
    uint32_t beat_bytes = 32;
    uint32_t beats = 4;
    uint32_t sm_period = 9;        // in the common time unit
    uint32_t axi_period = 5;
    double dram_per_axi = 2.0;
    uint32_t cdc_latency = 4;
    uint32_t ar_depth = 4;
    uint32_t aw_depth = 4;
    uint32_t w_depth = 8;
    uint32_t reg_slice = 1;
    uint32_t ip_read_latency = 0;
    uint32_t ip_write_resp_latency = 1;
    uint32_t nonlocal_penalty = 0;
    uint32_t max_outstanding_writes = 16;
    uint32_t dram_channels = 32;
    bool axi_fixed = false;
    uint32_t fixed_rd_base = 17;
    uint32_t fixed_rd_skew = 7;
    uint32_t fixed_b_base = 2;
    uint32_t fixed_b_skew = 1;
    std::string ini_path;
    std::string output_dir;

    static HbmF2Params from_config(const SimConfig& config);
    // The first AXI tick whose end edge lies strictly after the SM edge that
    // ends cycle `sm_cycle`, and the first SM cycle whose end edge lies
    // strictly after the edge that ends AXI tick `axi_tick`.
    int64_t first_axi_tick_after(uint64_t sm_cycle) const {
        return static_cast<int64_t>((sm_cycle * sm_period) / axi_period);
    }
    uint64_t first_sm_cycle_after(int64_t axi_tick) const {
        return static_cast<uint64_t>(((axi_tick + 1) * axi_period) / sm_period) + 1;
    }
};

// The shared fabric: register slices, the HBM IP's ports and the DRAM. Owned
// through a shared_ptr by every channel's splitter; ticked once per machine
// cycle after every SM's halves — by the multi-SM machine when one exists,
// else by the one splitter that built it.
class HbmFabric : public MachineFabric {
public:
    explicit HbmFabric(const SimConfig& config);
    ~HbmFabric() override;

    // MachineFabric: run the AXI ticks whose end edges fall inside the SM
    // cycle just completed.
    void tick_after_sm_cycle() override;

    const HbmF2Params& params() const { return params_; }  // timing-naming-allow: configuration, not clocked state

    // ---- the channel-facing faces (SM domain) --------------------------
    // Push at the end edge of `sm_cycle`.
    void push_ar(uint32_t port, const HbmArCmd& cmd, uint64_t sm_cycle);
    void push_aw(uint32_t port, const HbmAwCmd& cmd, uint64_t sm_cycle);
    void push_w(uint32_t port, const HbmWBeat& beat, uint64_t sm_cycle);
    // The writer-side registered full flags as they stand in `sm_cycle`.
    bool current_ar_full(uint32_t port, uint64_t sm_cycle);
    bool current_aw_full(uint32_t port, uint64_t sm_cycle);
    bool current_w_full(uint32_t port, uint64_t sm_cycle);
    // Inbound heads: the R beat / B event standing at the port's SM-side
    // head in `sm_cycle`, if any (one per cycle by construction).
    bool current_has_r_beat(uint32_t port, uint64_t sm_cycle) const;
    HbmRBeat pop_r_beat(uint32_t port);
    // The SM cycle the next B event stands at the head, or 0 when none.
    uint64_t current_b_ready_cycle(uint32_t port) const;
    void pop_b(uint32_t port);
    void reset_port(uint32_t port);

    uint32_t pseudo_channel_of(uint64_t axi_addr) const;
    bool current_is_nonlocal(uint32_t port, uint64_t axi_addr) const;

    // ---- the report -------------------------------------------------------
    struct PcTraffic {
        uint64_t reads = 0;
        uint64_t writes = 0;
        uint64_t beats = 0;
    };
    const std::vector<PcTraffic>& pc_traffic() const { return pc_traffic_; }  // timing-naming-allow: report counters
    uint64_t axi_ticks() const { return axi_tick_; }     // timing-naming-allow: report counter
    uint64_t dram_ticks() const { return dram_ticks_; }  // timing-naming-allow: report counter
    uint64_t sm_cycles() const { return sm_cycle_; }     // timing-naming-allow: report counter
    uint64_t ip_refusal_ticks() const { return ip_refusals_; }  // timing-naming-allow: report counter
    void report(std::ostream& out) const;
    void report_json(std::ostream& out) const;

private:
    struct ReadBurst {
        HbmArCmd cmd;
        int64_t accept_tick = 0;
        std::array<int64_t, 16> chunk_done{};
        uint32_t chunks_issued = 0;
        uint32_t beats_sent = 0;
    };
    struct WriteBurst {
        HbmAwCmd cmd;
        bool have_aw = false;
        int64_t aw_tick = -1;
        uint32_t beats = 0;
        std::array<int64_t, 16> beat_tick{};
        uint32_t chunks_issued = 0;
        int64_t last_issue_tick = -1;
    };
    struct Port {
        HbmCdcToAxi<HbmArCmd> ar;
        HbmCdcToAxi<HbmAwCmd> aw;
        HbmCdcToAxi<HbmWBeat> w;
        std::optional<HbmArCmd> ar_slice;
        int64_t ar_slice_ready = 0;
        std::optional<HbmAwCmd> aw_slice;
        int64_t aw_slice_ready = 0;
        std::optional<HbmWBeat> w_slice;
        int64_t w_slice_ready = 0;
        std::deque<ReadBurst> reads;
        std::deque<WriteBurst> writes;
        int64_t last_r_tick = -1;
        std::deque<int64_t> b_sched;      // B handshake ticks at the IP face, in order
        HbmCdcToSm<HbmRBeat> r_out;
        HbmCdcToSm<uint8_t> b_out;
        uint64_t next_seq = 0;
        uint64_t pending_dram_chunks = 0;
    };
    struct Waiter {
        uint32_t port = 0;
        uint64_t seq = 0;
        uint32_t chunk = 0;
    };

    template <typename T>
    void push_cdc(HbmCdcToAxi<T>& x, const T& payload, uint64_t sm_cycle);
    template <typename T>
    bool writer_full(HbmCdcToAxi<T>& x, uint64_t sm_cycle);
    template <typename T>
    bool head_valid(const HbmCdcToAxi<T>& x, int64_t k) const;
    template <typename T>
    T pop_cdc(HbmCdcToAxi<T>& x, int64_t k);
    template <typename T>
    void issue_cdc(HbmCdcToAxi<T>& x, int64_t k);
    template <typename T>
    void push_to_sm(HbmCdcToSm<T>& x, const T& payload, int64_t k);

    void run_axi_tick(int64_t k);
    void ip_accept(Port& p, uint32_t port, int64_t k);
    void ip_issue_chunks(Port& p, uint32_t port, int64_t k);
    void ip_return(Port& p, uint32_t port, int64_t k);
    void cross_commands(Port& p, uint32_t port, int64_t k);
    bool dram_will_accept(uint64_t addr, bool is_write) const;
    void dram_add(uint64_t addr, bool is_write, uint32_t port, uint64_t seq, uint32_t chunk);
    void on_read_complete(uint64_t addr);
    void build_memory_system();
    std::string materialize_ini() const;
    uint32_t read_latency_for(uint32_t port) const;
    uint32_t bresp_latency_for(uint32_t port) const;

    HbmF2Params params_;                       // config
    std::vector<Port> ports_;                  // timing-naming-allow: the AXI-domain event queues, timestamped
    dramsim3::MemorySystem* mem_ = nullptr;    // config (the DRAM engine; deleted in the destructor)
    std::unordered_map<uint64_t, std::deque<Waiter>> waiters_;  // timing-naming-allow: DRAM completion demux, keyed by chunk address
    uint64_t sm_cycle_ = 0;                    // timing-naming-allow: machine cycles ticked so far
    int64_t axi_tick_ = 0;                     // timing-naming-allow: AXI ticks run so far
    double dram_phase_ = 0.0;                  // timing-naming-allow: the AXI->DRAM clock accumulator
    uint64_t dram_ticks_ = 0;                  // sim-instrumentation
    uint64_t ip_refusals_ = 0;                 // sim-instrumentation
    std::vector<PcTraffic> pc_traffic_;        // sim-instrumentation
};

// One channel of one SM's port: the Avalon->AXI3 bridge in the SM domain.
class HbmF2Channel : public ExternalMemoryInterface, public RegisteredStage {
public:
    HbmF2Channel(std::shared_ptr<HbmFabric> fabric, uint32_t port,
                 const std::array<uint32_t, 2>& slice_base, Stats& stats);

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
    bool next_request_stall() const override { return request_stall_.value(); }
    bool next_read_request_staged() const override { return read_request_.next().valid; }

    bool submit_read(uint32_t line_addr, uint32_t mshr_id) override;
    bool submit_write(uint32_t line_addr) override;

    bool current_has_response() const override {
        return mem_responses_ && !mem_responses_->current_empty();
    }
    const MemoryResponse& current_response_front() const override {
        return mem_responses_->current_front();
    }
    void stage_response_pop() override;
    bool current_has_write_ack() const override {
        return mem_write_acks_ && !mem_write_acks_->current_empty();
    }
    const MemoryResponse& current_write_ack_front() const override {
        return mem_write_acks_->current_front();
    }
    void stage_write_ack_pop() override;
    size_t write_ack_count() const override {
        return mem_write_acks_ ? mem_write_acks_->current_size() : 0u;
    }
    bool is_idle() const override;
    size_t in_flight_count() const override;
    size_t response_count() const override {
        return mem_responses_ ? mem_responses_->current_size() : 0u;
    }

    // ---- observability -----------------------------------------------------
    uint32_t port() const { return port_; }  // timing-naming-allow: configuration
    uint64_t axi_address_of(uint32_t line_addr) const;  // timing-naming-allow: the pure address extension
    uint32_t current_outstanding_writes() const { return owr_cnt_.current(); }
    uint32_t current_outstanding_read_beats() const { return rd_beats_.current(); }
    bool current_raw_hold(uint32_t line_addr) const;

private:
    struct Cmd {
        bool is_write = false;
        uint32_t line_addr = 0;
        uint32_t mshr_id = 0;
        uint64_t arrival_cycle = 0;
    };
    struct PendingResponse {
        MemoryResponse resp{};
        uint64_t stage_cycle = 0;
        uint64_t arrival_cycle = 0;
    };

    std::shared_ptr<HbmFabric> fabric_;   // config: the shared fabric (owned jointly)
    uint32_t port_;                        // config
    std::array<uint32_t, 2> slice_base_;   // config: §5.6.2's quasi-static slice map
    Stats& stats_;                         // config (back-pointer)
    uint32_t beats_;                       // config
    uint32_t line_bytes_;                  // config
    uint32_t max_outstanding_writes_;      // config

    RegFifo<MemoryResponse>* mem_responses_ = nullptr;   // back-pointer: committed by the owner of the queues.
    RegFifo<MemoryResponse>* mem_write_acks_ = nullptr;  // back-pointer: committed by the owner of the queues.

    PulseReg<PendingMemoryRequest> read_request_;
    PulseReg<PendingMemoryRequest> write_request_;
    // The commands presented at the bridge face, oldest first (the splitter's
    // channel register and whatever it holds behind a refused head).
    Reg<std::deque<Cmd>> cmds_;
    // Beats of the head write burst already accepted.
    Reg<uint32_t> wr_beat_;
    // The RAW ring (A-I1): line tags of writes admitted and not yet BRESP'd.
    Reg<std::deque<uint32_t>> owr_ring_;
    Reg<uint32_t> owr_cnt_;
    // R beats owed upstream (A-I7).
    Reg<uint32_t> rd_beats_;
    // Completions whose last beat stood at the face last cycle.
    Reg<std::deque<PendingResponse>> pending_resp_;
    // B events already acknowledged upstream whose ring pop is due.
    Reg<std::deque<uint64_t>> b_pops_due_;
    // Submit cycle per outstanding read, by id, for the latency stat.
    Reg<std::vector<uint64_t>> read_arrival_;
    // COMBINATIONAL backward: the face will still be held two cycles out.
    Wire<bool> request_stall_;

    uint64_t sm_cycle_ = 0;  // timing-naming-allow: the SM-domain cycle the crossings are timestamped in
};

// The slice map for one channel of one SM: the pseudo-channel base of each
// 512 MB half. "local" places SM s's channel c on pseudo-channel
// channels_per_sm * s + c for both halves (the committed deployment
// placement); "identity" is the control plane's reset default,
// half * channels_per_sm + c, the same for every SM.
std::array<uint32_t, 2> hbm_slice_base(const SimConfig& config, uint32_t sm_id,
                                       uint32_t channel);

} // namespace gpu_sim
