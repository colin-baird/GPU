#pragma once

#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

namespace dramsim3 { class MemorySystem; }

namespace gpu_sim {

// One DRAM burst of a cache line in the CDC request FIFO. At namespace scope so the
// backend's owner can hold the RegFifo.
struct DRAMSim3PendingChunk {
    uint64_t chunk_byte_addr = 0;
    uint32_t line_addr = 0;
    uint32_t mshr_id = 0;   // unused for writes
    bool     is_write = false;
};

// External-memory backend over a DRAMSim3 DDR3 model (`memory_backend = "dramsim3"`, the
// ini at `dramsim3_config_path`): an SM's single port, or one splitter channel. It
// models the spec §5.6.1 fabric port in front of a fabric-to-DRAM clock crossing that
// carries each line as chunks_per_line_ DRAM bursts.
// evaluate_fabric() owns the request slots and the port sequencers; evaluate_dram() runs
// this fabric cycle's DRAM ticks and releases completions. Commands and completions cross
// between the halves through RegFifos, one fabric cycle per crossing; a member is mutated
// by one half unless its comment says otherwise. The request FIFO belongs to the
// backend's owner (TimingModel, MemPortLink, MemPortSplitter or a test fixture), which
// wires it with set_request_fifo() and commits it.
class DRAMSim3Memory : public ExternalMemoryInterface, public RegisteredStage {
public:
    DRAMSim3Memory(const SimConfig& cfg, Stats& stats);
    ~DRAMSim3Memory() override;

    // Both halves are ungated and share one registered set, so one commit() and one
    // reset() serve both.
    void evaluate_fabric() override;
    void evaluate_dram() override;
    void commit() override;
    void reset() override;

    void set_response_queues(RegFifo<MemoryResponse>* responses,
                             RegFifo<MemoryResponse>* write_acks) override {
        mem_responses_ = responses;
        mem_write_acks_ = write_acks;
    }

    // Wires the CDC request FIFO, which the caller owns and commits.
    void set_request_fifo(RegFifo<DRAMSim3PendingChunk>* fifo) {
        request_fifo_ = fifo;
    }

    void set_next_read_request(uint32_t line_addr, uint32_t mshr_id) override;
    void set_next_write_request(uint32_t line_addr) override;
    // Asserted when the write region cannot take another line's chunks; reads are never
    // stalled (request_fifo_depth_).
    bool next_request_stall() const override { return request_stall_.value(); }
    bool next_read_request_staged() const override {
        return read_request_.next().valid;
    }

    bool submit_read(uint32_t line_addr, uint32_t mshr_id) override;
    bool submit_write(uint32_t line_addr) override;

    bool current_has_response() const override {
        return mem_responses_ && !mem_responses_->current_empty();
    }
    const MemoryResponse& current_response_front() const override {
        return mem_responses_->current_front();
    }
    void stage_response_pop() override {
        if (!mem_responses_ || mem_responses_->current_empty()) return;
        const MemoryResponse& resp = mem_responses_->current_front();
        trace_read_response(resp.line_addr, resp.mshr_id);
        mem_responses_->stage_pop();
    }
    bool current_has_write_ack() const override {
        return mem_write_acks_ && !mem_write_acks_->current_empty();
    }
    const MemoryResponse& current_write_ack_front() const override {
        return mem_write_acks_->current_front();
    }
    void stage_write_ack_pop() override {
        if (!mem_write_acks_ || mem_write_acks_->current_empty()) return;
        trace_write_ack(mem_write_acks_->current_front().line_addr);
        mem_write_acks_->stage_pop();
    }
    size_t write_ack_count() const override {
        return mem_write_acks_ ? mem_write_acks_->current_size() : 0u;
    }
    bool is_idle() const override;
    size_t in_flight_count() const override;
    size_t response_count() const override {
        return mem_responses_ ? mem_responses_->current_size() : 0u;
    }

    // Snapshot helpers for tests.
    size_t request_fifo_size() const {
        return request_fifo_ ? request_fifo_->current_size() : 0u;
    }
    uint32_t chunks_per_line() const { return chunks_per_line_; }
    size_t dram_ticks() const { return dram_ticks_.current(); }
    size_t max_observed_response_queue() const { return max_response_queue_; }
    uint32_t read_response_queue_capacity() const { return read_response_queue_capacity_; }
    size_t max_observed_write_ack_queue() const { return max_write_ack_queue_; }
    uint32_t write_ack_queue_capacity() const { return write_ack_queue_capacity_; }

private:
    struct ReadAssembly {
        uint32_t line_addr        = 0;
        uint16_t chunks_remaining = 0;
        bool     active           = false;
        uint64_t submit_cycle     = 0;
    };

    // ── Fabric-side Avalon port model (spec §5.6.1) ────────────────────────
    // One chunk-sized beat per fabric cycle each way. A read command holds the outbound
    // port one cycle; a write burst holds it chunks_per_line_ cycles, one chunk entering
    // the request FIFO per beat. A queued read wins over starting a burst but never
    // preempts one (§5.6: reads strictly over writes). A completed line returns over
    // chunks_per_line_ inbound beats and reaches the cache on the last.

    // A read command accepted while the outbound port was occupied, waiting
    // for the sequencer to post it.
    struct ReadCmd {
        uint32_t line_addr = 0;
        uint32_t mshr_id   = 0;
    };

    // An in-progress outbound write burst: one writedata beat per fabric
    // cycle until all chunks_per_line chunks have entered the request FIFO.
    struct WriteBurst {
        uint32_t line_addr  = 0;
        uint32_t next_chunk = 0;
        bool     active     = false;
    };

    // A line whose DRAM chunks have all completed, waiting for the inbound
    // beat sequencer. Carries the submit cycle so the read-latency stat is
    // stamped at final-beat delivery (what the cache observes).
    struct CompletedRead {
        MemoryResponse resp{};
        uint64_t submit_cycle = 0;
    };

    // The line currently streaming back over the inbound beats.
    struct ReadReturn {
        MemoryResponse resp{};
        uint64_t submit_cycle = 0;
        uint32_t beats_left   = 0;
        bool     active       = false;
    };

    // A synthetic write ack, one per submit_write, released once the line's last chunk is
    // accepted by AddTransaction (spec §5.6.1: a posted write completes at its final
    // accepted beat). Release retires the write from the outstanding-write set that
    // is_idle() and the same-address read hold read.
    struct PendingWriteAck {
        uint32_t line_addr = 0;
        uint64_t release_dram_tick = 0;
    };

    void rebuild_memory_system();
    void on_read_complete(uint64_t hex_addr);

    // Fabric-port helpers (fabric-clock half).
    void advance_fabric_port();
    void advance_read_return();
    void stage_chunk(uint32_t line_addr, uint32_t chunk_idx, uint32_t mshr_id,
                     bool is_write);
    void issue_read_chunks(uint32_t line_addr, uint32_t mshr_id);
    void start_write_burst(uint32_t line_addr);
    // Same-address read hold (spec §5.6.1): true while a write to `line_addr` is submitted
    // and not yet retired by its ack. A matching read command waits at the outbound port,
    // so no read reaches DRAM ahead of an earlier overlapping write.
    bool write_outstanding_to_line(uint32_t line_addr) const;
    void deliver_read_response(const MemoryResponse& resp, uint64_t submit_cycle);

    const SimConfig& cfg_;  // config (back-pointer)
    Stats& stats_;          // config (back-pointer)

    std::unique_ptr<dramsim3::MemorySystem> mem_;  // config (constructed once / on reset)

    // ── Config (const after construction) ──────────────────────────────────
    uint32_t bytes_per_burst_;   // config
    uint32_t line_size_;         // config
    uint32_t chunks_per_line_;   // config
    // Request FIFO depth in chunks. SimConfig::validate() requires at least
    // (num_mshrs + copy_engine_max_inflight + write_buffer_depth) * chunks_per_line_; with
    // writes confined to write_region_capacity_, every read id (spec §5.3.4) keeps a
    // line's worth of slots, so a read always finds room.
    uint32_t request_fifo_depth_;    // config
    // write_buffer_depth * chunks_per_line_: the bound on write_chunks_outstanding_.
    uint32_t write_region_capacity_; // config
    // Completion-queue bounds asserted at each push: one read response per read id
    // (num_mshrs + copy_engine_max_inflight, spec §5.3.4); for write acks,
    // write_buffer_depth + dramsim3_write_commit_latency_tck + chunks_per_line_, a safe
    // over-estimate.
    uint32_t read_response_queue_capacity_;  // config
    uint32_t write_ack_queue_capacity_;      // config

    // DRAM ticks per fabric cycle (dram_clock_mhz / fpga_clock_mhz).
    double ticks_per_fabric_;          // config
    // Fractional DRAM-tick accumulator: evaluate_dram() adds ticks_per_fabric_ and runs
    // one DRAM tick per whole unit; the residual carries to the next fabric cycle.
    Reg<double> phase_;

    // DRAM ticks since reset; the clock write-ack release ticks are stamped in.
    Reg<size_t> dram_ticks_;

    // ── Internal scheduling state ──────────────────────────────────────────
    RegFifo<DRAMSim3PendingChunk>* request_fifo_ = nullptr;  // back-pointer: owner-committed
    RegFifo<MemoryResponse>* mem_responses_ = nullptr;       // back-pointer: owner-committed
    RegFifo<MemoryResponse>* mem_write_acks_ = nullptr;      // back-pointer: owner-committed

    // Write chunks accepted but not yet issued to DRAM (command queue, burst in progress,
    // request FIFO). Both halves write next_mut() in one tick: the fabric half adds
    // chunks_per_line_ per submit_write, the DRAM half subtracts one per issued chunk.
    Reg<uint32_t> write_chunks_outstanding_;

    // The backward stall: reset at the top of evaluate_fabric(), driven at its end when
    // the write region cannot take another line's chunks.
    Wire<bool> request_stall_;

    // One line per submit_write whose chunks have not all issued to DRAM, in submit order
    // (the order write chunks issue). Pushed by the fabric half, popped by the DRAM half
    // when the line's last chunk is accepted. With pending_write_acks_ it is the
    // outstanding-write list write_outstanding_to_line() scans.
    RegFifo<uint32_t> unscheduled_write_acks_;

    // Chunks issued for the head of unscheduled_write_acks_; reset to 0 when it reaches
    // chunks_per_line_ and the head graduates to pending_write_acks_.
    Reg<uint32_t> head_write_chunks_issued_;

    // Graduated write acks, stamped with the DRAM tick their last chunk was accepted and
    // released by evaluate_dram() one fabric cycle later; in release-tick order.
    RegFifo<PendingWriteAck> pending_write_acks_;

    // ── Fabric-side port sequencer state (fabric-clock half) ───────────────
    // Commands accepted while the outbound port was busy, awaiting the sequencer.
    // Acceptance stays guaranteed; only the cycle their chunks enter the request FIFO is
    // deferred (the RTL wrapper's waitrequest hold).
    RegFifo<ReadCmd> pending_read_cmds_;
    RegFifo<uint32_t> pending_write_cmds_;

    // The outbound write burst in progress (one beat per fabric cycle).
    Reg<WriteBurst> write_burst_;

    // COMBINATIONAL claim on the outbound port this cycle, reset by advance_fabric_port();
    // at most one command or beat takes the port per cycle.
    Wire<bool> next_port_claimed_;

    // Inbound return channel: lines whose DRAM chunks have all completed (pushed by the
    // DRAM half's on_read_complete) and the line streaming back over the inbound beats.
    RegFifo<CompletedRead> completed_reads_;
    Reg<ReadReturn> read_return_;

    // Read reassembly per response id over the shared id space (spec §5.3.4): MSHRs in
    // [0, num_mshrs), copy-engine line buffers after. Activated by submit_read (fabric
    // half), completed by on_read_complete (DRAM half).
    Reg<std::vector<ReadAssembly>> read_assembly_;

    // Read chunk byte address -> every read id waiting on it. Two in-flight reads of one
    // chunk are legal (a copy-engine row may alias a cache miss or another row) and merge
    // into one DRAM transaction. A map because DRAMSim3's callback returns sparse 64-bit
    // addresses; model bookkeeping, not hardware.
    Reg<std::unordered_map<uint64_t, std::vector<uint32_t>>> read_chunk_to_mshr_;

    // ── Simulator instrumentation (not modeled clocked hardware) ───────────
    // Fabric cycles since reset; stamps read submit cycles for the latency stat.
    uint64_t fabric_cycle_ = 0;     // sim-instrumentation

    // Peak completion-queue depths, for tests.
    size_t max_response_queue_ = 0; // sim-instrumentation
    size_t max_write_ack_queue_ = 0;// sim-instrumentation

    // ── REGISTERED state ───────────────────────────────────────────────────
    // The request slots.
    PulseReg<PendingMemoryRequest> read_request_;
    PulseReg<PendingMemoryRequest> write_request_;
};

} // namespace gpu_sim
