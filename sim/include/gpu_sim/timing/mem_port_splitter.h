#pragma once

#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/dramsim3_memory.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

namespace gpu_sim {

class HbmFabric;

// The per-SM external-memory port splitter (spec §6.8's RTL note, the seam
// `soc_top` places between each SM's single §5.6.1 master and its
// NUM_CHANNELS channel planes). Sits behind the same `ExternalMemoryInterface`
// face the cache and the copy engine already talk to, so nothing inside the
// SM knows the fan-out happened, and fans requests out across C channel
// backends — each itself an `ExternalMemoryInterface` (the fixed-latency
// model at a per-channel latency, or a DRAMSim3 engine per channel) — while
// restoring per-SM read-issue order on the way back.
//
// THE CHANNEL CONTRACT IS `ExternalMemoryInterface`. A channel is any backend
// that accepts one registered read and one registered write request per
// cycle, returns read completions in issue order on its response queue, and
// signals a write's completion on its write-ack queue (the RTL's per-channel
// `wr_complete` pulse). That is the seam a deployment fabric plugs into: an
// Avalon->AXI3 bridge model with its clock crossing, in front of a memory
// fabric shared by every SM's channels, is one more implementation of the
// same class handed to this constructor.
//
// THE SCHEDULE (the RTL contract this mirrors, cycle for cycle):
//
//   Request: +1. A request the SM stages at cycle N sits in the splitter's
//   registered slot at N+1, where it is decoded and staged into its channel's
//   slot; the channel admits it at N+2 — one cycle later than a direct
//   attach. A channel that refuses (its own backward stall) holds the request
//   in a per-channel skid and the upstream write stall reports that skid as
//   occupied; reads are never refused by a channel.
//
//   Response: +2, in ticket order, one beat per cycle. The channel returns a
//   line as LINE_BEATS beats on consecutive cycles; each beat is presented
//   upstream two cycles after it appears at the channel (the beat FIFO head
//   plus the presentation register), the presenter drains one beat per cycle
//   from the channel named by the head TICKET — tickets are pushed in
//   upstream read-acceptance order — and a read's completion reaches the
//   SM's response queue on the cycle after its last presented beat. A read
//   whose beats returned early on a fast channel therefore waits for every
//   older read to be presented, then streams out at one beat per cycle
//   behind it. The simulator's channel backends return a line as one event
//   on the cycle after its last beat, so the presenter reconstructs the
//   four beat times from that event and schedules the completion's push
//   cycle accordingly.
//
//   Posted writes. A write is admitted upstream whenever the outstanding
//   posted-write count is below the bound; the count rises at admission and
//   falls when the channel's completion arrives, so the bound is exact and a
//   channel that never completes becomes visible backpressure on the SM's
//   write buffer (`next_write_request_stall`). Upstream, writes stay posted:
//   the SM's own port-idle view counts a write done once the splitter took
//   it, and only the seam's idle (`current_port_idle`) waits for completion.
//
// DEGENERATE FORM. With one channel the splitter is a transparent
// pass-through: every call forwards to the channel and no rank is added, so
// a single-channel machine's cycle counts are the single-port backend's.
// (The RTL's single-channel build keeps its ranks; the sim's single-port
// reference is the single-SM attach, which has no splitter at all.) No
// machine configuration builds this form — make_external_memory() hands
// out the bare backend for one channel — so it exists as the equivalence
// harness the splitter's tests pin the pass-through claim with.
class MemPortSplitter : public ExternalMemoryInterface, public RegisteredStage {
public:
    struct Params {
        uint32_t num_channels = 1;            // power of two >= 1
        uint32_t ch_sel_lsb = 12;             // byte-address bit the channel field starts at
        uint32_t line_bytes = 128;            // cache line size (line_addr is a line index)
        uint32_t line_beats = 4;              // beats per line at the channel face
        uint32_t max_outstanding_writes = 16; // posted-write admission bound
    };

    MemPortSplitter(const Params& params,
                    std::vector<std::unique_ptr<ExternalMemoryInterface>> channels);

    // ---- ExternalMemoryInterface ----------------------------------------
    void evaluate_fabric() override;
    void evaluate_dram() override;
    void commit() override;
    void reset() override;

    void set_response_queues(RegFifo<MemoryResponse>* responses,
                             RegFifo<MemoryResponse>* write_acks) override;

    void set_next_read_request(uint32_t line_addr, uint32_t mshr_id) override;
    void set_next_write_request(uint32_t line_addr) override;
    bool next_request_stall() const override;
    bool next_write_request_stall(uint32_t line_addr) const override;
    bool next_read_request_staged() const override;

    bool submit_read(uint32_t line_addr, uint32_t mshr_id) override;
    bool submit_write(uint32_t line_addr) override;

    bool current_has_response() const override;
    const MemoryResponse& current_response_front() const override;
    void stage_response_pop() override;
    bool current_has_write_ack() const override;
    const MemoryResponse& current_write_ack_front() const override;
    void stage_write_ack_pop() override;
    size_t write_ack_count() const override;

    bool is_idle() const override;
    bool current_port_idle() const override;
    size_t in_flight_count() const override;
    size_t response_count() const override;

    // ---- the seam -------------------------------------------------------
    uint32_t num_channels() const { return params_.num_channels; }  // timing-naming-allow: configuration, not clocked state
    bool pass_through() const { return params_.num_channels == 1; }  // timing-naming-allow: configuration, not clocked state
    uint32_t channel_of(uint32_t line_addr) const;  // timing-naming-allow: the pure address decode
    ExternalMemoryInterface& channel(uint32_t c) { return *channels_[c]; }
    const ExternalMemoryInterface& channel(uint32_t c) const { return *channels_[c]; }  // timing-naming-allow: the owned channel backend, not a value
    // The per-channel CDC request FIFO a DRAMSim3 channel is wired onto
    // (committed here, in the splitter's own commit).
    RegFifo<DRAMSim3PendingChunk>& channel_request_fifo(uint32_t c) {
        return *ch_request_fifos_[c];
    }
    // The RTL `idle`: nothing staged in either direction, no read
    // outstanding, the posted-write count at zero.
    bool current_splitter_idle() const;
    uint32_t current_outstanding_writes() const { return wr_out_.current(); }
    // A DRAMSim3 channel holds its configuration by reference; the factory
    // parks the per-channel copies here so they outlive the engines.
    void keep_channel_configs(std::vector<std::unique_ptr<SimConfig>> configs) {
        channel_configs_ = std::move(configs);
    }
    // The F2 HBM fabric the channels share (timing/hbm_f2.h). A splitter
    // that built the fabric itself — the single-SM attach, where no machine
    // exists to step it — steps it after its channels' halves each cycle;
    // a fabric handed in by the multi-SM driver is stepped by the machine.
    void attach_fabric(std::shared_ptr<HbmFabric> fabric, bool step_it);
    HbmFabric* fabric() const { return fabric_.get(); }  // timing-naming-allow: the shared fabric, not a value

private:
    // A read's place in the issue-order record: the channel it went to and
    // the completion it will present.
    struct Ticket {
        uint32_t channel = 0;
        MemoryResponse resp{};
    };
    // A line returned by a channel, awaiting presentation: `last_beat_cycle`
    // is the cycle its final beat stood at the channel face.
    struct Arrival {
        MemoryResponse resp{};
        uint64_t last_beat_cycle = 0;
    };
    // A completion whose beats are scheduled: pushed upstream at `push_cycle`.
    struct Presentation {
        uint64_t push_cycle = 0;
        MemoryResponse resp{};
    };
    // A request held for a channel that could not take it this cycle
    // (`cycles_remaining` unused).
    using Skid = MemoryRequest;

    void forward_to_channel(uint32_t c, const Skid& req);
    void push_upstream_response(const MemoryResponse& resp);
    void push_upstream_write_ack(const MemoryResponse& resp);

    Params params_;           // config
    uint32_t sel_shift_;      // config: line_addr >> sel_shift_ yields the channel field
    uint32_t sel_mask_;       // config

    // Declared before the channels so they are destroyed after them.
    std::vector<std::unique_ptr<SimConfig>> channel_configs_;         // config
    std::shared_ptr<HbmFabric> fabric_;                               // config: the shared F2 fabric, when the channels are its
    bool step_fabric_ = false;                                        // config
    std::vector<std::unique_ptr<ExternalMemoryInterface>> channels_;  // config: the owned channel backends
    // Per-channel completion queues and CDC request FIFOs, owned here so a
    // channel's cross-stage traffic commits with the splitter (the
    // TimingModel-owned slots serve the upstream face only).
    std::vector<std::unique_ptr<RegFifo<MemoryResponse>>> ch_responses_;          // timing-naming-allow: per-channel cross-stage FIFOs committed in commit()
    std::vector<std::unique_ptr<RegFifo<MemoryResponse>>> ch_write_acks_;         // timing-naming-allow: per-channel cross-stage FIFOs committed in commit()
    std::vector<std::unique_ptr<RegFifo<DRAMSim3PendingChunk>>> ch_request_fifos_; // timing-naming-allow: per-channel CDC FIFOs committed in commit()

    // Upstream cross-stage queues (TimingModel-owned).
    RegFifo<MemoryResponse>* mem_responses_ = nullptr;  // back-pointer: committed at TimingModel::commit_cross_stage_fifos().
    RegFifo<MemoryResponse>* mem_write_acks_ = nullptr; // back-pointer: committed at TimingModel::commit_cross_stage_fifos().

    // REGISTERED upstream request slots — the splitter's own rank.
    PulseReg<PendingMemoryRequest> read_request_;
    PulseReg<PendingMemoryRequest> write_request_;
    // Per-channel skid: requests admitted upstream and not yet taken by the
    // channel (one entry in the common case; a queue only because reads are
    // guaranteed-accept upstream and may land behind a refused write).
    Reg<std::vector<std::deque<Skid>>> skids_;
    // The issue-order record (I1).
    Reg<std::deque<Ticket>> tickets_;
    // Per-channel returned lines not yet presented.
    Reg<std::vector<std::deque<Arrival>>> arrivals_;
    // Completions whose presentation is scheduled, ordered by push cycle.
    Reg<std::deque<Presentation>> scheduled_;
    // First cycle the presenter can take a beat (one beat per cycle).
    Reg<uint64_t> next_present_cycle_;
    // Outstanding posted writes (admission-counted).
    Reg<uint32_t> wr_out_;

    uint64_t cycle_ = 0;  // sim-instrumentation
};

// The external-memory backend for one SM: a single-port backend
// (`FixedLatencyMemory` / `DRAMSim3Memory`) when the configuration names one
// channel or one SM — the single-SM attach has no splitter — and otherwise a
// `MemPortSplitter` over `mem_channels_per_sm` channel backends at the
// configured per-channel latencies. A DRAMSim3 channel's engine writes its
// stats under `dramsim3_output_dir` suffixed with the SM and channel index,
// as the Verilated harness does. The returned single-port DRAMSim3 backend
// still needs its CDC request FIFO wired by the owner (TimingModel).
//
// The "hbm_f2" backend is the exception to the single-SM rule: the F2 CL
// core carries the splitter and the bridges at every SM count, so the
// factory builds the splitter over `hbm_channels_per_sm` `HbmF2Channel`s at
// any count, over `shared_fabric` when the multi-SM driver hands one in
// (the driver then steps it) and over a fabric of its own otherwise.
std::unique_ptr<ExternalMemoryInterface> make_external_memory(
    const SimConfig& config, Stats& stats,
    std::shared_ptr<HbmFabric> shared_fabric = nullptr);

} // namespace gpu_sim
