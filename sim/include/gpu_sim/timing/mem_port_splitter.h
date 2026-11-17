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

// The per-SM external-memory port splitter (spec §6.8's RTL note on the splitter,
// rtl/core/mem_port_splitter.sv): fans one SM's §5.6.1 port out across num_channels
// channel backends, each itself an ExternalMemoryInterface returning reads in issue
// order, and restores per-SM read-issue order on the way back. Request: +1 cycle (the
// splitter's registered slot), a write refused by its channel waiting in that channel's
// skid. Response: +2, one beat per cycle in ticket (read-issue) order, the completion
// pushed the cycle after its last beat. Posted writes are counted from admission to their
// channel's write ack and bounded by max_outstanding_writes; is_idle() excludes them,
// current_port_idle() waits for them.
// With one channel the splitter is a pass-through that adds no rank (the RTL's
// single-channel build keeps its ranks); make_external_memory() builds that form only for
// `hbm_f2` at hbm_channels_per_sm = 1.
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
    uint32_t num_channels() const { return params_.num_channels; }  // timing-naming-allow: config
    bool pass_through() const { return params_.num_channels == 1; }  // timing-naming-allow: config
    uint32_t channel_of(uint32_t line_addr) const;  // timing-naming-allow: the pure address decode
    ExternalMemoryInterface& channel(uint32_t c) { return *channels_[c]; }
    const ExternalMemoryInterface& channel(uint32_t c) const { return *channels_[c]; }  // timing-naming-allow: owned
    // The CDC request FIFO a DRAMSim3 channel is wired onto, committed in commit().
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
    // The F2 HBM fabric the channels share (timing/hbm_f2.h). With `step_it` the splitter
    // steps it after its channels each cycle (a fabric it built itself); otherwise the
    // multi-SM machine does.
    void attach_fabric(std::shared_ptr<HbmFabric> fabric, bool step_it);
    HbmFabric* fabric() const { return fabric_.get(); }  // timing-naming-allow: the shared fabric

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
    std::shared_ptr<HbmFabric> fabric_;                               // config: F2 fabric or null
    bool step_fabric_ = false;                                        // config
    std::vector<std::unique_ptr<ExternalMemoryInterface>> channels_;  // config: owned
    // Per-channel completion queues and CDC request FIFOs, committed with the splitter.
    std::vector<std::unique_ptr<RegFifo<MemoryResponse>>> ch_responses_;          // timing-naming-allow: commit()
    std::vector<std::unique_ptr<RegFifo<MemoryResponse>>> ch_write_acks_;         // timing-naming-allow: commit()
    std::vector<std::unique_ptr<RegFifo<DRAMSim3PendingChunk>>> ch_request_fifos_; // timing-naming-allow: commit()

    RegFifo<MemoryResponse>* mem_responses_ = nullptr;  // back-pointer: upstream queue
    RegFifo<MemoryResponse>* mem_write_acks_ = nullptr; // back-pointer: upstream queue

    // REGISTERED upstream request slots — the splitter's own rank.
    PulseReg<PendingMemoryRequest> read_request_;
    PulseReg<PendingMemoryRequest> write_request_;
    // Per-channel skid: requests admitted upstream and not yet taken by the channel. A
    // queue because a guaranteed-accept read may land behind a refused write.
    Reg<std::vector<std::deque<Skid>>> skids_;
    // The read-issue-order record (spec §6.8: returns in per-SM read-issue order).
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

// The external-memory backend for one SM. On `fixed` / `dramsim3`: a single-port backend
// for one SM or one channel (no splitter), else a MemPortSplitter over
// `mem_channels_per_sm` channels, each DRAMSim3 engine's stats under `dramsim3_output_dir`
// suffixed with the SM and channel index. A single-port DRAMSim3 backend needs its request
// FIFO wired by the owner. On `hbm_f2`, at any SM count: a splitter over
// `hbm_channels_per_sm` HbmF2Channels on `shared_fabric`, or on its own stepped fabric.
std::unique_ptr<ExternalMemoryInterface> make_external_memory(
    const SimConfig& config, Stats& stats,
    std::shared_ptr<HbmFabric> shared_fabric = nullptr);

} // namespace gpu_sim
