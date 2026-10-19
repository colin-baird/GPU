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

// The per-SM pipelined port link of a multi-SM composition (spec §6.8's
// RTL note on `mem_port_link`): the register ranks `soc_top` places between
// each SM's §5.6.1 master face and its port splitter, so that every wire
// between the SM and the splitter is flop to flop. Sits behind the same
// `ExternalMemoryInterface` face the cache and the copy engine talk to and
// in front of the SM's port backend (the splitter over its channels), so
// nothing inside the SM knows the link is there.
//
// THE SCHEDULE (rtl/core/mem_port_link.sv + mem_port_link_far.sv, cycle for
// cycle at STAGES = `soc_link_stages`):
//
//   Command: +(STAGES + 3). A command the SM's transport has accepted at
//   cycle t (the link's rank 0 captures it on that edge) is in the last
//   near rank during t + STAGES, in the far end's capture rank during
//   t + STAGES + 1, in the far FIFO during t + STAGES + 2 (popped the same
//   cycle when the skid is empty) and in the presentation register — on
//   the splitter's face — during t + STAGES + 3. Here the request the SM
//   stages at tick N is the transport's acceptance at N + 1 (the bare
//   seam's admission cycle), so the link hands it to the downstream port's
//   request slot during tick N + STAGES + 3 and the downstream admits it at
//   N + STAGES + 4: STAGES + 3 cycles later than without the link.
//
//   Response: +(STAGES + 1). The splitter's presentation register is
//   captured by the far end's response rank and crosses STAGES pure ranks,
//   with no flow control. A completion the downstream port stages at tick P
//   (visible to the SM at P + 1 without the link) is visible at
//   P + STAGES + 2.
//
//   THE LINK IS MODELLED A BEAT AT A TIME, as built. A read is one command
//   beat and a write burst LINE_BEATS beats, and the SM's face takes one
//   beat per cycle, as the SM's `mem_bus_wrapper` presents them: a burst's
//   beats back to back, each held until `waitrequest` is low, and a command
//   staged while a burst is in progress after the burst's last beat (the
//   simulator's requesters may stage a read beside a write burst; the
//   transport serializes it). A burst's first beat staged against a low
//   stall is accepted on the next cycle. Every accepted beat crosses the STAGES near ranks into the far
//   capture rank, is pushed into the far command FIFO at the end of that
//   cycle, and is popped the cycle after into the presentation register —
//   or, while the presentation register stands refused, into its one-entry
//   skid — whenever the skid is empty (`mem_port_link_far`'s pop: head
//   valid AND skid empty, never the downstream's stall). The presentation
//   register is the downstream's face: a command's first beat standing
//   there is handed to the downstream's request slot when the downstream's
//   own write stall (the splitter's posted-write bound or a refusing
//   channel) is low — a read always — and stands otherwise, with every
//   later beat behind it; a burst's later beats are taken one per cycle.
//   (The splitter's own registered refusal — the beat it parks in its
//   input skid — is the splitter's, not modelled here.)
//
//   The stop: the far end's registered `stop_q` is the FIFO's occupancy
//   after the cycle's push and pop compared against STOP_AT, and it reaches
//   the SM's `waitrequest` through STAGES pure ranks: the face sees, in
//   cycle c, the compare made in cycle c - STAGES - 1. It holds the SM's
//   next write burst at its first beat (the write drain reads it) and
//   stops a burst in progress between beats. A read is guaranteed-accept on
//   the simulator's request face (spec §5.6) and is not held by it — the
//   read-id budget, not the stop, bounds the reads in flight.
//
// THE SM TRANSPORT'S WRITE CADENCE lives on this face too, because this is
// the SM's port in the composition: a write burst holds the SM's transport
// until its last beat is accepted and for at least `write_port_hold` cycles
// from its first (the single-port fixed backend's hold, `FixedLatencyMemory`),
// so unstopped writes leave the SM one burst per LINE_BEATS + 1 cycles.
//
// IDLE. `is_idle()` is the SM's view: nothing staged, no read in the link
// in either direction, no completion unconsumed, the transport not mid-
// burst, and the downstream's own SM-face idle. A posted write inside the
// link is not in it, exactly as a posted write inside the splitter is not;
// `current_port_idle()` adds the link's whole population (both dies) to the
// downstream's seam idle. (The RTL folds only the far end's `far_idle` and
// covers the near ranks by the control pipe's matching depth; the two folds
// read idle on the same cycles, because a beat clears the near ranks before
// the far end can go quiet behind it.)
class MemPortLink : public ExternalMemoryInterface, public RegisteredStage {
public:
    struct Params {
        uint32_t stages = 2;           // register ranks per direction (soc_top LINK_STAGES)
        uint32_t fifo_depth = 16;      // far-end command FIFO, beats (LINK_FIFO_DEPTH)
        uint32_t stop_at = 10;         // stop threshold, beats (LINK_STOP_AT)
        uint32_t line_beats = 4;       // beats per write burst
        uint32_t write_port_hold = 4;  // the SM transport's minimum burst occupancy, cycles from its first beat
    };

    MemPortLink(const Params& params, std::unique_ptr<ExternalMemoryInterface> downstream);

    // The RTL link's elaboration guards a parameter set must meet (STAGES and
    // STOP_AT at least one, the headroom bound in 64 bits, a non-empty
    // burst); throws std::invalid_argument. The constructor and
    // SimConfig::validate() both call it.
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
    const ExternalMemoryInterface& downstream() const { return *downstream_; }  // timing-naming-allow: the owned downstream backend, not a value
    // The far end's command-FIFO occupancy in beats after the last cycle's
    // push and pop, the term `stop_q` registers.
    uint32_t current_far_fifo_beats() const { return far_fifo_beats_.current(); }
    // A DRAMSim3 single-port downstream's CDC request FIFO, owned and
    // committed here (the TimingModel wires only a backend it holds itself).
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
    std::unique_ptr<ExternalMemoryInterface> downstream_;  // config: the owned port backend (the splitter over its channels)

    // Upstream cross-stage queues (TimingModel-owned).
    RegFifo<MemoryResponse>* mem_responses_ = nullptr;  // back-pointer: committed at TimingModel::commit_cross_stage_fifos().
    RegFifo<MemoryResponse>* mem_write_acks_ = nullptr; // back-pointer: committed at TimingModel::commit_cross_stage_fifos().
    // The downstream's completion queue, owned here so the response ranks
    // can delay what it presents (write completions go straight upstream:
    // no link carries them, the splitter's sideband terminates at its count).
    RegFifo<MemoryResponse> ds_responses_;
    RegFifo<DRAMSim3PendingChunk> ds_request_fifo_;

    // REGISTERED upstream request slots: the SM transport's acceptance edge.
    PulseReg<PendingMemoryRequest> read_request_;
    PulseReg<PendingMemoryRequest> write_request_;
    // Commands the SM's transport holds whose first beat the face has not
    // taken yet, in staging order.
    Reg<std::deque<Beat>> face_;
    // The SM transport's write burst at the face: beats still to be accepted
    // (and the burst's line), and the last cycle it holds the transport once
    // they all are.
    Reg<uint32_t> burst_left_;
    Reg<uint32_t> burst_line_;
    Reg<uint64_t> busy_until_;
    // Beats in the near ranks (accepted, not yet in the far capture), the far
    // command FIFO, the presentation register and its skid, and whether the
    // beat standing in the presentation register this cycle is taken.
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
// the link; the SM transport's burst cadence is `LINE_BEATS` cycles.
std::unique_ptr<ExternalMemoryInterface> make_soc_memory_port(
    const SimConfig& config, Stats& stats,
    std::shared_ptr<HbmFabric> shared_fabric = nullptr);

} // namespace gpu_sim
