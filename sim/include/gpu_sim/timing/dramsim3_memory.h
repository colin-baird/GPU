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

// External-memory backend backed by DRAMSim3. Sits behind the same
// `ExternalMemoryInterface` surface used by the cache and is selected by
// `SimConfig::memory_backend == "dramsim3"`. Models the DE-10 Nano DDR3 with
// an asynchronous fabric/DRAM clock crossing, chunked cache-line transfers,
// and the spec §5.6.1 fabric-port beat discipline (one 32-byte beat per
// fabric cycle per direction; see the fabric-port comment block below).
//
// The class is structured as two clock stages — a fabric-clock half
// (evaluate_fabric) and a DRAM-clock half (evaluate_dram) — sequenced at
// independent positions in TimingModel::tick()'s sweep. request_fifo_ lives
// in TimingModel as a RegFifo<DRAMSim3PendingChunk> committed in the
// dedicated ungated cross-stage pass; the fabric-clock half stages chunk
// pushes, the DRAM-clock half stages chunk pops. The internal scheduling
// state is enrolled in the class's RegisteredStage so commit_all() flips
// each at the cycle boundary: read_assembly_, read_chunk_to_mshr_,
// write_chunks_outstanding_, phase_, and dram_ticks_ are Reg<T>;
// pending_write_acks_ is a RegFifo (fabric stage_push, DRAM stage_pop,
// one-fabric-cycle CDC latency consistent with the rest of the fabric/DRAM
// boundary). Fabric/DRAM partitioning is enforced by call discipline (each
// member is mutated only by the half that owns it). The shared
// PulseReg<PendingMemoryRequest> request slots (read_request_,
// write_request_) live on the fabric half. Completion responses / write-acks
// stage onto the TimingModel-owned cross-stage RegFifos (mem_responses_ /
// mem_write_acks_) from the DRAM-clock half; the cache reads
// current_response_front() — last cycle's committed completion, the
// documented CDC latency.
struct DRAMSim3PendingChunk {
    uint64_t chunk_byte_addr = 0;
    uint32_t line_addr = 0;
    uint32_t mshr_id = 0;   // unused for writes
    bool     is_write = false;
};

class DRAMSim3Memory : public ExternalMemoryInterface, public RegisteredStage {
public:
    DRAMSim3Memory(const SimConfig& cfg, Stats& stats);
    ~DRAMSim3Memory() override;

    // Stage split. The fabric half drains the PulseReg<PendingMemoryRequest>
    // request slots and stages chunk pushes onto the TimingModel-owned
    // request_fifo_; the DRAM half walks the phase_/ClockTick loop, stages
    // per-tick pops on request_fifo_, and stages mem_responses_ /
    // mem_write_acks_ pushes from DRAMSim3 completion callbacks. Both halves
    // are ungated (no writeback stall on memory backends), so a single
    // commit() and a single reset() suffice — the registered set holds the
    // union of both halves' Reg state.
    void evaluate_fabric() override;
    void evaluate_dram() override;
    void commit() override;
    void reset() override;

    // Cross-stage response FIFO back-pointers — DRAMSim3 uses the
    // TimingModel-owned slots (DRAM-clock-side stage_push from
    // on_read_complete / synthetic ack release; fabric-clock-side stage_pop
    // from cache.handle_responses). The cache reads current_response_front()
    // — last cycle's committed completion — surfacing the documented
    // one-cycle CDC traversal latency.
    void set_response_queues(RegFifo<MemoryResponse>* responses,
                             RegFifo<MemoryResponse>* write_acks) override {
        mem_responses_ = responses;
        mem_write_acks_ = write_acks;
    }

    // Cross-stage request FIFO back-pointer. The FIFO is owned by TimingModel
    // and committed in the dedicated ungated cross-stage pass alongside
    // addr_gen_fifo_ / mem_responses_ / mem_write_acks_. nullptr-tolerant for
    // unit-test fixtures that own a local RegFifo and commit it directly.
    void set_request_fifo(RegFifo<DRAMSim3PendingChunk>* fifo) {
        request_fifo_ = fifo;
    }

    // REGISTERED forward request path.
    void set_next_read_request(uint32_t line_addr, uint32_t mshr_id) override;
    void set_next_write_request(uint32_t line_addr) override;
    // COMBINATIONAL backward stall — true when the write region of the
    // request FIFO can't accept another write's worth of chunks. Reads
    // are never stalled (the read region is sized to
    // (num_mshrs + copy_engine_max_inflight) * chunks_per_line).
    // Backed by request_stall_ Wire<bool>; one-line forwarder to .value().
    bool next_request_stall() const override { return request_stall_.value(); }
    // Same-cycle peek at the staged read-request slot (spec §5.3.4), the
    // copy engine's cache-priority arbitration read. Same PulseReg shape as
    // FixedLatencyMemory's.
    bool next_read_request_staged() const override {
        return read_request_.next().valid;
    }

    bool submit_read(uint32_t line_addr, uint32_t mshr_id) override;
    bool submit_write(uint32_t line_addr) override;

    // Peek + staged-pop on the TimingModel-owned cross-stage RegFifos. The
    // cache reads current_response_front() — last cycle's committed
    // completion (the natural one-cycle FIFO latency a real hardware FIFO
    // presents) — and calls stage_response_pop() to claim it; the pop applies
    // at TimingModel::commit_cross_stage_fifos(). nullptr-tolerant for
    // fixtures that exercise the backend with a local RegFifo.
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
    // DRAMSim3PendingChunk is defined at public header scope above (not as a
    // nested type here) so TimingModel can hold a
    // RegFifo<DRAMSim3PendingChunk> for the cross-stage request_fifo_.

    struct ReadAssembly {
        uint32_t line_addr        = 0;
        uint16_t chunks_remaining = 0;
        bool     active           = false;
        uint64_t submit_cycle     = 0;
    };

    // ── Fabric-side Avalon port model (spec §5.6.1) ────────────────────────
    // The 256-bit f2h_sdram port moves one 32-byte beat per fabric cycle in
    // each direction. Outbound: a read command occupies the command port for
    // one cycle (burstcount = chunks_per_line; data returns on the separate
    // read-return channel); a write burst occupies command + writedata for
    // chunks_per_line consecutive cycles, one chunk entering the CDC request
    // FIFO per beat. read/write are never asserted concurrently, and a
    // queued read wins over starting a new write burst (§5.6 wrapper-face
    // arbitration: reads strictly over writes) but never preempts a burst in
    // progress. Inbound: a completed line streams back over chunks_per_line
    // readdatavalid beats; the fill is presented to the cache on the final
    // beat, bounding fill delivery to one line per chunks_per_line cycles.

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

    // One synthetic write ack, created per submit_write. DRAMSim3's own
    // write callback fires at submit+1 (it models a posted write) and folds
    // multiple in-flight same-line writes into one event — neither faithful
    // to write durability nor 1:1 with write-throughs. So the wrapper
    // synthesizes a write ack per submit_write, released a parameterized
    // DRAM-cycle commit latency after the write is issued to DRAM — counted
    // from the acceptance of the line's LAST chunk by AddTransaction, not
    // from submission into the request FIFO: under WillAcceptTransaction
    // backpressure or a deep FIFO backlog, submission-anchored timing would
    // report the write durable before it ever reached DRAM. The ack is what
    // retires a write from the backend's outstanding-write set, so it gates
    // both kernel-completion durability and the same-address read hold below.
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
    // Same-address port ordering (spec §5.6.1): true while any write to
    // `line_addr` is still outstanding inside the backend — submitted but not
    // yet retired by its write completion. The outstanding set is exactly the
    // two write-ack FIFOs below (unscheduled, then commit-latency pending);
    // this is the small address list plus an equality compare that the port's
    // ordering guarantee costs in hardware, not a scheduler. A read command
    // that matches is held at the outbound port, so the port never presents a
    // read ahead of an earlier overlapping write and the ordering the DRAM
    // controller sees matches the order the SM issued.
    bool write_outstanding_to_line(uint32_t line_addr) const;
    void deliver_read_response(const MemoryResponse& resp, uint64_t submit_cycle);

    const SimConfig& cfg_;  // config (back-pointer)
    Stats& stats_;          // config (back-pointer)

    std::unique_ptr<dramsim3::MemorySystem> mem_;  // config (constructed once / on reset)

    // ── Config (const after construction) ──────────────────────────────────
    uint32_t bytes_per_burst_;   // config
    uint32_t line_size_;         // config
    uint32_t chunks_per_line_;   // config
    // The request FIFO is logically split into two reserved regions:
    //   - reads: (num_mshrs + copy_engine_max_inflight) * chunks_per_line
    //     slots — one term per read requester (spec sec 5.3.4) — never
    //     starved by writes, guaranteeing submit_read always succeeds (at
    //     most num_mshrs cache reads are in flight by MSHR construction plus
    //     at most copy_engine_max_inflight copy-engine line reads).
    //   - writes: write_buffer_depth * chunks_per_line slots — submit_write
    //     returns false when the write region is full, which the cache
    //     consumes as backpressure (drain_write_buffer pops only on success).
    // request_fifo_depth_ is exactly the sum of the two regions. Anything
    // larger is wasteful; anything smaller violates the architectural bound.
    uint32_t request_fifo_depth_;    // config
    uint32_t write_region_capacity_; // config
    // Architectural bounds on the two completion queues, each asserted at
    // its push site:
    //   - read responses: at most one per in-flight MSHR plus one per
    //     in-flight copy-engine line buffer, so
    //     num_mshrs + copy_engine_max_inflight (spec sec 5.3.4).
    //   - write acks: a write is outstanding either unscheduled (bounded by
    //     write_buffer_depth, the write region's own line bound) or inside its
    //     commit-latency window. At most one write graduates into that window
    //     per DRAM tick, so at most write_commit_latency_tck of them are
    //     counting down at once. The chunks_per_line cushion absorbs the
    //     bounded same-cycle multi-release overshoot.
    uint32_t read_response_queue_capacity_;  // config
    uint32_t write_ack_queue_capacity_;      // config
    // Synthetic write-ack durability latency: DRAM cycles from a write being
    // issued to DRAM until its ack is released to the cache (SimConfig
    // dramsim3_write_commit_latency_tck). Models the DDR write-commit window
    // (~CWL + BL/2 + tWR, plus column spacing for a multi-chunk line).
    uint32_t write_commit_latency_tck_;      // config

    // DRAM ticks per fabric tick. Fractional ratios accumulate in `phase_`.
    double ticks_per_fabric_;          // config
    // CDC fractional fabric→DRAM clock accumulator. Each DRAM-half evaluate
    // adds `ticks_per_fabric_` and the `while (phase_ >= 1.0)` loop subtracts
    // 1.0 per DRAM tick issued — the residual is staged across the fabric
    // cycle boundary, gating how many DRAM ticks the next fabric cycle will
    // perform. This is architectural scheduling state, not observational.
    Reg<double> phase_;

    // Total DRAMSim3 ClockTicks issued since construction or last reset.
    // The DRAM cycle counter that gates write-ack release timing: the
    // chunk-issue loop stamps a graduating ack's release tick as
    // `dram_ticks_.next() + write_commit_latency_tck_` when the line's last
    // chunk is accepted, and the release-tick gate (`release_dram_tick <=
    // dram_ticks_`) reads the just-incremented staged value via `.next()`
    // — both intra-evaluate staged self-reads (the DRAM half is the sole
    // producer). Lives here (with phase_, not under the "Simulator
    // instrumentation" heading) because both are architectural CDC
    // scheduling state.
    Reg<size_t> dram_ticks_;

    // ── Internal scheduling state ──────────────────────────────────────────
    //
    // The cross-stage request FIFO is owned by TimingModel as
    // `RegFifo<DRAMSim3PendingChunk>` and is committed in the dedicated
    // ungated cross-stage pass; the back-pointer below references it. Both
    // clock halves use the multi-push / multi-pop extensions on RegFifo (the
    // fabric half stages up to chunks_per_line pushes per submit; the DRAM
    // half may stage multiple pops per fabric cycle when
    // ticks_per_fabric_ > 1).
    RegFifo<DRAMSim3PendingChunk>* request_fifo_ = nullptr;  // back-pointer: committed at TimingModel::commit_cross_stage_fifos().
    RegFifo<MemoryResponse>* mem_responses_ = nullptr;       // back-pointer: TimingModel-owned cross-stage RegFifo.
    RegFifo<MemoryResponse>* mem_write_acks_ = nullptr;      // back-pointer: TimingModel-owned cross-stage RegFifo.

    // Write chunks accepted but not yet issued to DRAM — spanning the
    // pending command queue, an in-flight burst, and the request FIFO.
    // Tracked explicitly so submit_write can enforce the write-region bound
    // in O(1) across that whole pre-DRAM pipeline. Mutated in the
    // fabric-clock half on acceptance, in the DRAM-clock half on chunk
    // issue, and committed atomically with the rest of the backend's
    // registered state. The fabric and DRAM halves both write next_mut()
    // through different code paths in the same tick; that is legal because
    // both stages are ungated and the cross-half visibility is intra-tick.
    Reg<uint32_t> write_chunks_outstanding_;  // fabric half: += chunks_per_line on submit_write; DRAM half: -= 1 on chunk issue

    // COMBINATIONAL backward stall exposed by next_request_stall() to the
    // cache's drain_write_buffer. Top-of-evaluate convention (the fabric
    // half is the producer): reset at the top of evaluate_fabric();
    // drive(true) at the END of evaluate_fabric() (after submit_write may
    // have appended write chunks) when the write-region FIFO can no longer
    // accept another line's worth of chunks. Cache's drain_write_buffer
    // runs LATER in the same memory-ordering carve-out unit (cache.evaluate
    // → mem_if.evaluate_fabric → mem_if.evaluate_dram →
    // cache.drain_write_buffer), so it reads the fresh fabric-half value
    // the same tick — the literal RTL wr_en && !stall AND-gate translation.
    Wire<bool> request_stall_;

    // Write acks whose line has NOT yet fully issued to DRAM. Together with
    // pending_write_acks_ this pair IS the backend's outstanding-write address
    // list, which write_outstanding_to_line() scans. One line_addr per
    // submit_write, in submit order — which is also the order the
    // request FIFO issues write chunks, so the head entry is always the
    // write whose chunks are draining next. Produced by the fabric half
    // (stage_push in submit_write); consumed by the DRAM half (stage_pop
    // when the line's last chunk is accepted by AddTransaction, at which
    // point the entry graduates into pending_write_acks_ with its release
    // tick stamped). The one-fabric-cycle staging latency matches the
    // request FIFO's own CDC traversal, so an entry becomes visible to the
    // DRAM half in lockstep with its chunks.
    RegFifo<uint32_t> unscheduled_write_acks_;

    // Write chunks issued (AddTransaction-accepted) toward the HEAD entry of
    // unscheduled_write_acks_. DRAM-half intra-evaluate staged self-read
    // (same shape as phase_/dram_ticks_): reaches chunks_per_line_ exactly
    // when the head write's last chunk issues, then resets to 0 for the
    // next write. Write chunks issue strictly in FIFO order (reads may
    // interleave but never reorder writes), so a simple count suffices.
    Reg<uint32_t> head_write_chunks_issued_;

    // Synthetic write acks awaiting their commit latency: entries graduate
    // here from unscheduled_write_acks_ when their line's last chunk is
    // accepted by DRAM, stamped release_dram_tick = issue tick +
    // write_commit_latency_tck_. Sorted by release tick by construction
    // (graduation order is chunk-issue order; the latency is a constant),
    // so the release drain's front-pop is correct. Both producer (the
    // chunk-issue loop) and consumer (the release-tick drain) live in the
    // DRAM half; staged pushes commit at the fabric-cycle boundary, so a
    // graduation is visible to the release drain one fabric cycle later —
    // consistent with the rest of the fabric/DRAM boundary. Enrolled in
    // the register_state(...) call (RegFifo<T> derives RegBase like
    // Reg<T>).
    RegFifo<PendingWriteAck> pending_write_acks_;

    // ── Fabric-side port sequencer state (fabric-clock half) ───────────────
    // Commands accepted by submit_read/submit_write while the outbound port
    // was occupied. Acceptance stays guaranteed (the cache and copy engine
    // keep their no-retry invariants); only the cycle a command's chunks
    // enter the CDC request FIFO is deferred, exactly the RTL wrapper's
    // waitrequest hold. Reads and writes queue separately so the sequencer
    // can apply the reads-strictly-over-writes arbitration.
    RegFifo<ReadCmd> pending_read_cmds_;
    RegFifo<uint32_t> pending_write_cmds_;

    // The outbound write burst in progress (one beat per fabric cycle).
    Reg<WriteBurst> write_burst_;

    // COMBINATIONAL intra-cycle claim on the outbound port: reset at the top
    // of evaluate_fabric, driven by whichever of the burst continuation /
    // queued-command issue / same-cycle direct issue takes the port this
    // cycle. Encodes "read and write are never asserted concurrently".
    Wire<bool> next_port_claimed_;

    // Inbound return channel: lines whose DRAM chunks have all completed
    // (pushed by the DRAM half's on_read_complete, one-fabric-cycle CDC into
    // the fabric half — same discipline as the request FIFO) and the line
    // currently streaming back over readdatavalid beats.
    RegFifo<CompletedRead> completed_reads_;
    Reg<ReadReturn> read_return_;

    // Per-id read reassembly. Indexed by the RESPONSE ID over the shared id
    // space (spec sec 5.3.4): cache MSHR indices in [0, num_mshrs) and
    // copy-engine line buffers in [num_mshrs, num_mshrs +
    // copy_engine_max_inflight). Sized to the sum.
    // Owned by the DRAM-clock half (the submit_read entry that activates a
    // slot is also written by the fabric half — intra-tick next_mut() shape).
    Reg<std::vector<ReadAssembly>> read_assembly_;

    // Reverse map from a read chunk's byte address to its WAITER LIST — every
    // in-flight requester id awaiting that chunk. A list, not a single id:
    // since the copy engine became a second read requester, two in-flight
    // reads of one chunk are legal (an engine row may alias a cache miss or
    // another engine row — matmul_shared's ragged-K tail at K=64 does this),
    // and duplicates merge memory-side at issue (one DRAM transaction, all
    // waiters satisfied at its completion). A single-id map overwrites the
    // first waiter and deadlocks it. DRAM-clock half. Associative (not
    // direct-indexed) by deliberate exception to the no-hot-path-map rule:
    // keys are sparse 64-bit DRAM byte addresses arriving at the third-party
    // DRAMSim3 completion callback, where no compact direct index exists.
    // This is a model-side bookkeeping map at the backend boundary, not
    // synthesized hardware.
    Reg<std::unordered_map<uint64_t, std::vector<uint32_t>>> read_chunk_to_mshr_;

    // ── Simulator instrumentation (not modeled clocked hardware) ───────────
    // Fabric-clock cycle counter, incremented once per evaluate(). Used to
    // tag in-flight reads with their submit cycle so per-request latency
    // (submit→response) can be accumulated into Stats on completion.
    uint64_t fabric_cycle_ = 0;     // sim-instrumentation

    // Peak queue depths observed; used by tests to assert the architectural
    // bounds are respected under stress.
    size_t max_response_queue_ = 0; // sim-instrumentation
    size_t max_write_ack_queue_ = 0;// sim-instrumentation

    // ── REGISTERED state ───────────────────────────────────────────────────
    // PulseReg<T> request slots. PulseReg::commit() defaults next_ to T{}
    // after the flip; cache overrides by calling set_next_*_request during
    // its evaluate. No mid-cycle current_mut() write, no tail-of-commit
    // set_next(T{}) — the commit-time reset inside the type encodes the
    // memoryless contract.
    PulseReg<PendingMemoryRequest> read_request_;
    PulseReg<PendingMemoryRequest> write_request_;
};

} // namespace gpu_sim
