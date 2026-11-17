#pragma once

#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/dramsim3_memory.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <optional>

namespace gpu_sim {

class HbmFabric;

// The per-SM pipelined port link of the `soc_top` composition (spec §6.8, the RTL and
// simulator notes on the port link; rtl/core/mem_port_link.sv, mem_port_link_far.sv):
// STAGES = `soc_link_stages` register ranks each way between the SM's §5.6.1 face and its
// port backend, behind the same ExternalMemoryInterface, modelled a beat at a time. The
// SM's face takes one beat per cycle; a command reaches the downstream's face STAGES + 3
// cycles later than without the link and a completion reaches the SM STAGES + 1 later.
// The far end's registered stop (FIFO occupancy >= STOP_AT) reaches the SM's waitrequest
// STAGES + 1 cycles after its compare and holds writes only (reads are guaranteed-accept,
// spec §5.6). The SM transport's write cadence is charged here: a burst holds the port to
// its last accepted beat and for at least write_port_hold cycles from its first.
// is_idle() is the SM's view, excluding posted writes in the link; current_port_idle()
// adds the link's whole population to the downstream's seam idle.
class MemPortLink : public ExternalMemoryInterface, public RegisteredStage {
public:
    struct Params {
        uint32_t stages = 2;           // register ranks per direction (soc_top LINK_STAGES)
        uint32_t fifo_depth = 16;      // far-end command FIFO, beats (LINK_FIFO_DEPTH)
        uint32_t stop_at = 10;         // stop threshold, beats (LINK_STOP_AT)
        uint32_t line_beats = 4;       // beats per write burst
        uint32_t write_port_hold = 4;  // minimum burst occupancy, cycles from the first beat
    };

    MemPortLink(const Params& params, std::unique_ptr<ExternalMemoryInterface> downstream);

    // The RTL link's elaboration guards (STAGES and STOP_AT >= 1,
    // FIFO_DEPTH >= STOP_AT + 2 * STAGES + 1, a non-empty burst); throws
    // std::invalid_argument. Called by the constructor and SimConfig::validate().
    static void check_params(const Params& params);

    // ---- ExternalMemoryInterface ----------------------------------------
    void evaluate_fabric() override;
    void evaluate_dram() override;
    void commit() override;
    void reset() override;

    void set_response_queues(RegFifo<MemoryResponse>* responses,
                             RegFifo<MemoryResponse>* write_acks) override;

    void set_next_read_request(uint32_t line_addr, uint32_t mshr_id) override;
    void set_next_write_request(uint32_t line_addr) override;
    bool next_request_stall() const override { return request_stall_.value(); }
    bool next_read_request_staged() const override { return read_request_.next().valid; }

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

    // ---- the link -------------------------------------------------------
    ExternalMemoryInterface& downstream() { return *downstream_; }
    const ExternalMemoryInterface& downstream() const { return *downstream_; }  // timing-naming-allow: owned backend
    // The far end's command-FIFO occupancy in beats after the last cycle's
    // push and pop, the term `stop_q` registers.
    uint32_t current_far_fifo_beats() const { return far_fifo_beats_.current(); }
    // A DRAMSim3 single-port downstream's CDC request FIFO, owned and committed here.
    RegFifo<DRAMSim3PendingChunk>& downstream_request_fifo() { return ds_request_fifo_; }

private:
    // One beat in the link. `head` marks a command's first beat (the one the
    // downstream's slot takes); `cap_cycle` is the cycle the beat stands in
    // the far capture rank.
    struct Beat {
        bool is_write = false;
        bool head = false;
        uint32_t line_addr = 0;
        uint32_t mshr_id = 0;
        uint64_t cap_cycle = 0;
    };
    // A completion crossing the response ranks, staged upstream at `due`.
    struct Response {
        uint64_t due = 0;
        MemoryResponse resp{};
    };

    // The level standing at the SM's `waitrequest` this cycle.
    bool current_face_waitrequest() const { return stop_ranks_.current().back(); }
    // The SM transport holds a burst through the current cycle.
    bool transport_busy() const;

    Params params_;  // config
    std::unique_ptr<ExternalMemoryInterface> downstream_;  // config: the owned port backend

    RegFifo<MemoryResponse>* mem_responses_ = nullptr;  // back-pointer: TimingModel-owned
    RegFifo<MemoryResponse>* mem_write_acks_ = nullptr; // back-pointer: TimingModel-owned
    // The downstream's read-completion queue, owned here so the response ranks can delay
    // it; write completions go straight upstream (no link carries them).
    RegFifo<MemoryResponse> ds_responses_;
    RegFifo<DRAMSim3PendingChunk> ds_request_fifo_;

    // REGISTERED upstream request slots: the SM transport's acceptance edge.
    PulseReg<PendingMemoryRequest> read_request_;
    PulseReg<PendingMemoryRequest> write_request_;
    // Commands the SM's transport holds whose first beat the face has not taken, in
    // staging order (a read ahead of a write staged in the same tick). A command staged
    // during a burst waits for the burst's last beat.
    Reg<std::deque<Beat>> face_;
    // The SM transport's write burst at the face: beats still to be accepted
    // (and the burst's line), and the last cycle it holds the transport once
    // they all are.
    Reg<uint32_t> burst_left_;
    Reg<uint32_t> burst_line_;
    Reg<uint64_t> busy_until_;
    // Beats in the near ranks (accepted, not yet in the far capture), the far command
    // FIFO, the presentation register and its one-entry skid, and whether the beat in the
    // presentation register is taken this cycle. The FIFO pops whenever the skid is empty.
    // A command's first beat is taken when the downstream's write stall is low (a read
    // always) and otherwise stands with every beat behind it; later beats are taken as
    // they stand.
    Reg<std::deque<Beat>> near_;
    Reg<std::deque<Beat>> fifo_;
    Reg<std::optional<Beat>> pres_;
    Reg<std::optional<Beat>> skid_;
    Reg<bool> pres_taken_;
    // Completions in the response ranks.
    Reg<std::deque<Response>> responses_;
    // The far FIFO's occupancy (beats) after each cycle and the stop chain:
    // entry k of `stop_ranks_` is the far end's compare from k + 1 cycles
    // ago, the last entry the level standing at the SM's `waitrequest`.
    Reg<uint32_t> far_fifo_beats_;
    Reg<std::deque<bool>> stop_ranks_;

    // COMBINATIONAL backward stall to the SM's write drain: the transport's
    // own burst occupancy OR the stop standing at its `waitrequest`.
    Wire<bool> request_stall_;

    uint64_t cycle_ = 0;  // sim-instrumentation
};

// Whether the configuration models an SM inside the `soc_top` composition,
// behind its port link and control pipes (spec §6.8): every multi-SM
// machine, and the F2 path at any SM count — `memory_backend = "hbm_f2"`
// models the CL core, whose lone SM still sits behind `soc_top`. A single SM
// on the `fixed` or `dramsim3` backend is the bare `sm_top` attach.
bool soc_seam_applies(const SimConfig& config);

// The memory port of one SM: when `soc_seam_applies()`, the `mem_port_link`
// the RTL composition places in front of every SM's port backend, over
// `make_external_memory()`'s backend (the splitter over the SM's channels,
// or the F2 bridges over `shared_fabric`); otherwise that backend directly.
// `soc_link_stages`, `soc_link_fifo_depth` and `soc_link_stop_at` configure
// the link; the SM transport's minimum burst hold is `LINE_BEATS` cycles.
std::unique_ptr<ExternalMemoryInterface> make_soc_memory_port(
    const SimConfig& config, Stats& stats,
    std::shared_ptr<HbmFabric> shared_fabric = nullptr);

} // namespace gpu_sim
