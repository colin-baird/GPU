#include "gpu_sim/timing/dramsim3_memory.h"

#include "dramsim3.h"

#include <cassert>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace gpu_sim {

DRAMSim3Memory::DRAMSim3Memory(const SimConfig& cfg, Stats& stats)
    : cfg_(cfg),
      stats_(stats),
      bytes_per_burst_(cfg.dramsim3_bytes_per_burst),
      line_size_(cfg.cache_line_size_bytes),
      chunks_per_line_(cfg.cache_line_size_bytes / cfg.dramsim3_bytes_per_burst),
      request_fifo_depth_(cfg.dramsim3_request_fifo_depth),
      write_region_capacity_(cfg.write_buffer_depth *
                             (cfg.cache_line_size_bytes /
                              cfg.dramsim3_bytes_per_burst)),
      read_response_queue_capacity_(cfg.num_mshrs +
                                    cfg.copy_engine_max_inflight),
      write_ack_queue_capacity_(cfg.write_buffer_depth +
                                cfg.dramsim3_write_commit_latency_tck +
                                (cfg.cache_line_size_bytes /
                                 cfg.dramsim3_bytes_per_burst)),
      write_commit_latency_tck_(cfg.dramsim3_write_commit_latency_tck),
      ticks_per_fabric_(cfg.dram_clock_mhz / cfg.fpga_clock_mhz) {
    if (cfg.dramsim3_config_path.empty()) {
        throw std::invalid_argument(
            "DRAMSim3Memory requires a non-empty dramsim3_config_path");
    }
    if (chunks_per_line_ == 0) {
        throw std::invalid_argument(
            "DRAMSim3Memory: cache_line_size_bytes < dramsim3_bytes_per_burst");
    }
    // Size the per-id read-assembly vector once, then enroll every Reg in
    // the registered set so commit_all() / reset_all() drive them uniformly.
    // The vector is indexed by the RESPONSE ID, whose space is shared by two
    // clients (spec sec 5.3.4): [0, num_mshrs) are cache MSHR indices and
    // [num_mshrs, num_mshrs + copy_engine_max_inflight) are copy-engine line
    // buffers. DRAMSim3Memory is the one backend that is not id-blind, so it
    // is the one that has to be sized for both.
    // Both clock halves (evaluate_fabric / evaluate_dram) share the same
    // registered set since neither is writeback-stall-gated; the fabric/DRAM
    // partitioning is enforced by call discipline, not by separate commits.
    read_assembly_.initialize(
        std::vector<ReadAssembly>(cfg.num_mshrs + cfg.copy_engine_max_inflight));
    register_state(&read_request_, &write_request_,
                   &write_chunks_outstanding_, &unscheduled_write_acks_,
                   &head_write_chunks_issued_, &pending_write_acks_,
                   &read_assembly_, &read_chunk_to_mshr_,
                   &phase_, &dram_ticks_,
                   &pending_read_cmds_, &pending_write_cmds_, &write_burst_,
                   &completed_reads_, &read_return_);
    rebuild_memory_system();
}

DRAMSim3Memory::~DRAMSim3Memory() = default;

void DRAMSim3Memory::rebuild_memory_system() {
    mem_.reset();
    // DRAMSim3 prints a "WARNING: Output directory ... not exists!" to stdout
    // when the dir is missing — that contaminates --json output. Pre-create it
    // so the warning never fires. Errors are intentionally swallowed: if the
    // dir can't be created, DRAMSim3 falls back to cwd and emits its warning.
    std::error_code ec;
    std::filesystem::create_directories(cfg_.dramsim3_output_dir, ec);
    auto rcb = [this](uint64_t a) { on_read_complete(a); };
    // DRAMSim3's write callback fires at submit+1 (it models a posted write)
    // and is address-only — it cannot drive a 1:1, durability-faithful write
    // ack. Writes are still issued to DRAMSim3 for bank/bus contention, but
    // the cache-facing write ack is synthesized in submit_write/evaluate;
    // the write callback itself is intentionally a no-op.
    auto wcb = [](uint64_t) {};
    mem_.reset(dramsim3::GetMemorySystem(cfg_.dramsim3_config_path,
                                         cfg_.dramsim3_output_dir,
                                         std::move(rcb),
                                         std::move(wcb)));
}

bool DRAMSim3Memory::submit_read(uint32_t line_addr, uint32_t mshr_id) {
    // Runs on the fabric clock. Stages chunk pushes on the TimingModel-owned
    // cross-stage request_fifo_ (multi-push via stage_push); the DRAM-clock
    // half sees the new chunks one fabric cycle later via
    // request_fifo_->current()[pops_staged()], the documented CDC traversal
    // latency.
    auto& assembly = read_assembly_.next_mut();
    if (mshr_id >= assembly.size()) {
        throw std::out_of_range("DRAMSim3Memory: mshr_id out of range");
    }
    // Architectural invariant: at most (num_mshrs + copy_engine_max_inflight)
    // reads can be in flight at once -- one per MSHR plus one per copy-engine
    // line buffer (spec sec 5.3.4) -- and the request FIFO reserves that many
    // times chunks_per_line slots for reads. The bound is checked against the committed size plus any
    // pushes already staged this fabric cycle (multi-line submits within
    // one cycle from a stressed path).
    const std::size_t fifo_occupancy =
        (request_fifo_ ? request_fifo_->current_size() + request_fifo_->pushes_staged() : 0u);
    assert(fifo_occupancy + chunks_per_line_ <= request_fifo_depth_ &&
           "DRAMSim3Memory request FIFO would overflow on submit_read; "
           "writes must be confined to the write region (submit_write enforces "
           "this) so reads always have their reserved slots");
    if (fifo_occupancy + chunks_per_line_ > request_fifo_depth_) {
        return false;
    }
    auto& a = assembly[mshr_id];
    if (a.active) {
        // The cache should not reuse an MSHR id while one is in flight; bail
        // out rather than corrupt state.
        return false;
    }
    a.line_addr        = line_addr;
    a.chunks_remaining = static_cast<uint16_t>(chunks_per_line_);
    a.active           = true;
    a.submit_cycle     = fabric_cycle_;

    // Outbound-port arbitration (spec §5.6.1): a read command occupies the
    // shared port for one cycle. When the port is free this cycle and no
    // earlier read is queued ahead, issue directly — the uncontended path is
    // cycle-identical to a wrapper driving the bus as the command arrives.
    // Otherwise queue; the sequencer issues it on the next free cycle
    // (reads strictly over writes, never preempting a burst in progress).
    // A read whose line still has an outstanding write is never posted, free
    // port or not: the external port executes overlapping-address transactions
    // in the order it receives them (§5.6.1), so presenting the read first
    // would break the ordering the architecture leans on in §5.4. It queues
    // instead and the sequencer releases it once the write retires.
    if (!next_port_claimed_.value() &&
        !write_outstanding_to_line(line_addr) &&
        pending_read_cmds_.current_size() + pending_read_cmds_.pushes_staged() == 0) {
        issue_read_chunks(line_addr, mshr_id);
        next_port_claimed_.drive(true);
    } else {
        pending_read_cmds_.stage_push(ReadCmd{line_addr, mshr_id});
    }
    stats_.external_memory_reads++;
    return true;
}

void DRAMSim3Memory::stage_chunk(uint32_t line_addr, uint32_t chunk_idx,
                                 uint32_t mshr_id, bool is_write) {
    DRAMSim3PendingChunk chunk;
    chunk.chunk_byte_addr = static_cast<uint64_t>(line_addr) * line_size_ +
                            static_cast<uint64_t>(chunk_idx) * bytes_per_burst_;
    chunk.line_addr = line_addr;
    chunk.mshr_id = mshr_id;
    chunk.is_write = is_write;
    if (request_fifo_) request_fifo_->stage_push(chunk);
}

bool DRAMSim3Memory::write_outstanding_to_line(uint32_t line_addr) const {
    // Committed reads of both write-ack FIFOs. A write submitted earlier this
    // same fabric cycle is not yet visible here, and does not need to be: the
    // cache's read-ordering screen (spec §5.3.2) holds a read of a line while
    // that line sits in the write buffer, and the write leaves the buffer no
    // earlier than the cycle its request is staged — so a read and an
    // overlapping write can never reach the request slots on one cycle.
    for (const uint32_t queued : unscheduled_write_acks_.current()) {
        if (queued == line_addr) return true;
    }
    for (const auto& pending : pending_write_acks_.current()) {
        if (pending.line_addr == line_addr) return true;
    }
    return false;
}

void DRAMSim3Memory::issue_read_chunks(uint32_t line_addr, uint32_t mshr_id) {
    // One command cycle posts the whole burstcount = chunks_per_line read;
    // the chunks enter the CDC request FIFO together, representing the
    // controller-side burst the single command names.
    for (uint32_t i = 0; i < chunks_per_line_; ++i) {
        stage_chunk(line_addr, i, mshr_id, /*is_write=*/false);
    }
}

bool DRAMSim3Memory::submit_write(uint32_t line_addr) {
    // Fabric-clock half. The write-region bound is checked against the
    // committed write-chunk count plus any same-cycle pushes that have not
    // yet committed — those are tracked through the staged
    // write_chunks_outstanding_ counter (next_mut(), still pre-commit). Writes
    // are confined to write_region_capacity_ * chunks_per_line slots; beyond
    // that, return false so the cache holds the entry in its write_buffer
    // and retries.
    const uint32_t staged_write_chunks = write_chunks_outstanding_.next();
    if (staged_write_chunks + chunks_per_line_ > write_region_capacity_) {
        return false;
    }
    // Outbound-port arbitration (spec §5.6.1): a write burst occupies the
    // shared port for chunks_per_line consecutive beat cycles. Start the
    // burst this cycle only when the port is free and no earlier write is
    // queued or in flight; otherwise queue behind them (writes never
    // reorder). write_chunks_outstanding_ counts a write's chunks from
    // acceptance here until DRAM pop, so the write-region bound and the
    // backward stall cover queued-but-unissued bursts too.
    const bool burst_busy =
        write_burst_.current().active || write_burst_.next().active;
    if (!next_port_claimed_.value() && !burst_busy &&
        pending_write_cmds_.current_size() + pending_write_cmds_.pushes_staged() == 0) {
        start_write_burst(line_addr);
        next_port_claimed_.drive(true);
    } else {
        pending_write_cmds_.stage_push(line_addr);
    }
    write_chunks_outstanding_.next_mut() += chunks_per_line_;
    stats_.external_memory_writes++;
    // Register exactly one synthetic write ack for this write-through — 1:1
    // with submit_write, with no same-line folding: two write-throughs of one
    // line are two independent outstanding writes.
    // The ack's release timer does NOT start here: spec §5.6 releases the
    // ack write_commit_latency_tck_ DRAM cycles after the write is ISSUED
    // to DRAM, and under WillAcceptTransaction backpressure (or a request-
    // FIFO backlog deeper than the commit latency) issuance can lag this
    // submit by arbitrarily many cycles — a submit-anchored timer would
    // report the write durable, and release the same-address read hold,
    // before it existed in DRAM. The entry therefore waits, unstamped, in
    // submit order; the
    // DRAM half stamps its release tick when the line's last chunk is
    // accepted by AddTransaction (see evaluate_dram). stage_push commits at
    // the fabric-cycle boundary — the entry becomes visible to the DRAM
    // half in lockstep with its chunks in the request FIFO (same CDC
    // traversal latency).
    unscheduled_write_acks_.stage_push(line_addr);
    return true;
}

void DRAMSim3Memory::set_next_read_request(uint32_t line_addr, uint32_t mshr_id) {
    auto& rr = read_request_.next_mut();
    rr.valid = true;
    rr.line_addr = line_addr;
    rr.mshr_id = mshr_id;
    trace_read_request(line_addr, mshr_id);
}

void DRAMSim3Memory::set_next_write_request(uint32_t line_addr) {
    auto& wr = write_request_.next_mut();
    wr.valid = true;
    wr.line_addr = line_addr;
    trace_write_request(line_addr);
}

void DRAMSim3Memory::start_write_burst(uint32_t line_addr) {
    // First writedata beat: chunk 0 enters the CDC request FIFO this cycle;
    // the sequencer pushes one further chunk per cycle until the burst
    // completes.
    stage_chunk(line_addr, 0, /*mshr_id=*/0, /*is_write=*/true);
    auto& wb = write_burst_.next_mut();
    wb.line_addr = line_addr;
    wb.next_chunk = 1;
    wb.active = (chunks_per_line_ > 1);
}

void DRAMSim3Memory::advance_fabric_port() {
    // Outbound-port sequencer, one action per fabric cycle. Priority:
    // continue an in-progress write burst (a burst is never preempted),
    // else issue a queued read command (reads strictly over writes,
    // §5.6 wrapper-face arbitration) unless the same-address ordering hold
    // blocks it, else start a queued write burst — which is also how a held
    // read makes progress, since the write it waits on is the one that then
    // takes the port.
    // Runs before the request-slot drain so a same-cycle new submit sees
    // the port already claimed and queues behind.
    next_port_claimed_.reset();

    const WriteBurst& wb = write_burst_.current();
    if (wb.active) {
        stage_chunk(wb.line_addr, wb.next_chunk, /*mshr_id=*/0, /*is_write=*/true);
        auto& next = write_burst_.next_mut();
        next.next_chunk = wb.next_chunk + 1;
        if (next.next_chunk == chunks_per_line_) next.active = false;
        next_port_claimed_.drive(true);
        return;
    }
    if (!pending_read_cmds_.current_empty()) {
        const ReadCmd& cmd = pending_read_cmds_.current_front();
        // Same-address ordering hold (§5.6.1). The read command queue is
        // in-order, so a held head holds the reads behind it too — the simple
        // hardware shape. Holding here (rather than at the DRAM-side issue
        // gate) is what keeps the request FIFO free of an inversion: the
        // blocking write's chunks are never stuck behind the read they block.
        if (write_outstanding_to_line(cmd.line_addr)) {
            stats_.external_read_order_hold_cycles++;
        } else {
            issue_read_chunks(cmd.line_addr, cmd.mshr_id);
            pending_read_cmds_.stage_pop();
            next_port_claimed_.drive(true);
            return;
        }
    }
    if (!pending_write_cmds_.current_empty()) {
        start_write_burst(pending_write_cmds_.current_front());
        pending_write_cmds_.stage_pop();
        next_port_claimed_.drive(true);
    }
}

void DRAMSim3Memory::deliver_read_response(const MemoryResponse& resp,
                                           uint64_t submit_cycle) {
    // Final readdatavalid beat: present the line to the cache. The latency
    // stat is stamped here — delivery is what the cache observes.
    assert(mem_responses_ &&
           "DRAMSim3Memory: mem_responses_ back-pointer required for completion");
    const std::size_t depth =
        mem_responses_->current_size() + mem_responses_->pushes_staged() + 1u;
    assert(depth <= read_response_queue_capacity_ &&
           "DRAMSim3Memory read response queue overflow on read completion");
    mem_responses_->stage_push(resp);
    stats_.external_read_latency_total += (fabric_cycle_ - submit_cycle);
    stats_.external_read_latency_count++;
    if (depth > max_response_queue_) {
        max_response_queue_ = depth;
    }
}

void DRAMSim3Memory::advance_read_return() {
    // Inbound readdatavalid beat sequencer: a completed line streams back
    // over chunks_per_line beats on the read-return channel (independent of
    // the outbound command/writedata port), delivering to the cache on the
    // final beat — at most one line per chunks_per_line fabric cycles.
    const ReadReturn& rr = read_return_.current();
    if (rr.active) {
        auto& next = read_return_.next_mut();
        next.beats_left = rr.beats_left - 1;
        if (next.beats_left == 0) {
            deliver_read_response(rr.resp, rr.submit_cycle);
            next.active = false;
        }
        return;
    }
    if (!completed_reads_.current_empty()) {
        const CompletedRead& cr = completed_reads_.current_front();
        completed_reads_.stage_pop();
        if (chunks_per_line_ == 1) {
            deliver_read_response(cr.resp, cr.submit_cycle);
            return;
        }
        auto& next = read_return_.next_mut();
        next.resp = cr.resp;
        next.submit_cycle = cr.submit_cycle;
        next.beats_left = chunks_per_line_ - 1;  // this cycle is beat 1
        next.active = true;
    }
}

void DRAMSim3Memory::evaluate_fabric() {
    // Fabric-clock half. Drain current_*_request_ into the fabric-port
    // sequencer. No mid-cycle Q write — PulseReg<PendingMemoryRequest>
    // defaults to T{} at the next commit via its post-flip reset (see reg.h).
    //
    // request_stall_ Wire follows the top-of-evaluate convention — reset()
    // here so a prior tick's drive(true) cannot leak into this tick if the
    // post-submit write-chunk count is now under the bound.
    request_stall_.reset();

    advance_fabric_port();

    if (read_request_.current().valid) {
        submit_read(read_request_.current().line_addr,
                    read_request_.current().mshr_id);
    }
    if (write_request_.current().valid) {
        submit_write(write_request_.current().line_addr);
    }

    advance_read_return();
    ++fabric_cycle_;

    // Drive the stall AFTER any same-cycle submit_write has staged its
    // chunks, so the cache's drain_write_buffer (which runs later in the
    // sweep, before mem_if.evaluate_dram) reads the post-fabric-half
    // write-region occupancy.
    if (write_chunks_outstanding_.next() + chunks_per_line_ > write_region_capacity_) {
        request_stall_.drive(true);
    }
}

void DRAMSim3Memory::evaluate_dram() {
    // DRAM-clock half. Walks the phase_/ClockTick loop using committed-state
    // reads of request_fifo_ (last fabric cycle's pushes). Stages multi-pops
    // on request_fifo_, multi-pushes on mem_responses_ / mem_write_acks_.
    // on_read_complete (invoked by mem_->ClockTick) writes into
    // read_assembly_.next_mut() and stages a push on mem_responses_.
    // phase_ and dram_ticks_ are Reg<T> intra-stage staged self-reads in this
    // loop: this evaluate is the sole producer of both, so reading .next()
    // after the in-place mutation of next_mut() is the legal staged self-read.
    phase_.next_mut() += ticks_per_fabric_;
    while (phase_.next() >= 1.0) {
        // Peek at the next chunk to issue: committed FIFO head minus the
        // pops staged so far this fabric cycle. The multi-pop counter on
        // RegFifo is what makes this composable across N DRAM ticks per
        // fabric cycle.
        if (request_fifo_) {
            const std::size_t already_staged = request_fifo_->pops_staged();
            const auto& committed = request_fifo_->current();
            if (already_staged < committed.size()) {
                const auto& c = committed[already_staged];
                if (mem_->WillAcceptTransaction(c.chunk_byte_addr, c.is_write)) {
                    bool issue_to_dram = true;
                    if (c.is_write) {
                        // One chunk consumed: the staged write-chunk
                        // counter decrements by one. The cache reads
                        // committed state and only sees this change after
                        // the fabric-cycle commit.
                        write_chunks_outstanding_.next_mut() -= 1u;
                        // Count this chunk toward the head unscheduled
                        // write ack; when the line's last chunk is
                        // accepted, stamp the ack's release tick (issue
                        // tick + commit latency) and graduate it into
                        // pending_write_acks_. Write chunks issue strictly
                        // in FIFO order, so the head entry is always this
                        // chunk's owning write. Intra-evaluate staged
                        // self-reads (this evaluate is the sole producer
                        // of both Regs), same shape as phase_/dram_ticks_.
                        head_write_chunks_issued_.next_mut() += 1u;
                        if (head_write_chunks_issued_.next() == chunks_per_line_) {
                            const std::size_t head =
                                unscheduled_write_acks_.pops_staged();
                            assert(unscheduled_write_acks_.current_size() > head &&
                                   "DRAMSim3Memory: write chunk issued with no "
                                   "matching unscheduled write ack");
                            const uint32_t ack_line =
                                unscheduled_write_acks_.current()[head];
                            assert(ack_line == c.line_addr &&
                                   "DRAMSim3Memory: unscheduled write-ack order "
                                   "diverged from write-chunk issue order");
                            pending_write_acks_.stage_push(
                                {ack_line,
                                 dram_ticks_.next() + write_commit_latency_tck_});
                            unscheduled_write_acks_.stage_pop();
                            head_write_chunks_issued_.set_next(0);
                        }
                    } else {
                        // Two in-flight reads of one chunk are legal since the
                        // copy engine became a second requester (the cache's
                        // MSHR merge forbids the cache-only case, but an
                        // engine row read may alias a cache miss or another
                        // engine row, e.g. matmul_shared's ragged-K tail at
                        // K=64: two 64-B rows in one line). A plain
                        // chunk->id map overwrites the first waiter and
                        // deadlocks it, so the map holds a waiter LIST and
                        // duplicate in-flight reads merge memory-side: one
                        // DRAM transaction, every waiter satisfied when it
                        // completes (what a real controller's read-merge
                        // queue does).
                        auto& waiters =
                            read_chunk_to_mshr_.next_mut()[c.chunk_byte_addr];
                        issue_to_dram = waiters.empty();
                        waiters.push_back(c.mshr_id);
                    }
                    if (issue_to_dram) {
                        mem_->AddTransaction(c.chunk_byte_addr, c.is_write);
                    }
                    request_fifo_->stage_pop();
                }
            }
        }
        mem_->ClockTick();
        dram_ticks_.next_mut() += 1;
        phase_.next_mut() -= 1.0;
    }

    // Release synthetic write acks whose commit latency has elapsed.
    // pending_write_acks_ is sorted by release tick; a front-drain is correct.
    // Writes to mem_write_acks_ go through stage_push (multi-push safe).
    // pending_write_acks_ is a RegFifo<PendingWriteAck>; peek the
    // next-to-pop entry via current()[pops_staged()] (same multi-pop pattern
    // as the DRAMSim3 request_fifo_ consumer above) and stage_pop() each
    // iteration. The committed deque holds only entries pushed by previous
    // ticks; pushes staged this tick by submit_write are not yet visible —
    // that is the intended one-fabric-cycle CDC latency.
    std::size_t acks_pushed_this_cycle = 0;
    // dram_ticks_.next() is the just-incremented staged value (intra-stage
    // staged self-read — this evaluate is the sole producer).
    while (pending_write_acks_.current_size() > pending_write_acks_.pops_staged() &&
           pending_write_acks_.current()[pending_write_acks_.pops_staged()]
                   .release_dram_tick <= dram_ticks_.next()) {
        assert(mem_write_acks_ &&
               "DRAMSim3Memory: mem_write_acks_ back-pointer required for ack release");
        const auto& entry =
            pending_write_acks_.current()[pending_write_acks_.pops_staged()];
        MemoryResponse ack{entry.line_addr, 0, true};
        mem_write_acks_->stage_push(ack);
        ++acks_pushed_this_cycle;
        pending_write_acks_.stage_pop();
    }
    // Track the queue-depth peak observed (committed size + staged
    // pushes, since the staged pushes are what would land at commit).
    if (mem_write_acks_) {
        const std::size_t depth =
            mem_write_acks_->current_size() + acks_pushed_this_cycle;
        assert(depth <= write_ack_queue_capacity_ &&
               "DRAMSim3Memory write-ack queue overflow on synthetic release");
        if (depth > max_write_ack_queue_) max_write_ack_queue_ = depth;
    }
}

void DRAMSim3Memory::commit() {
    // commit_all() flips every enrolled Reg in lockstep — both halves'
    // registered state, the PulseReg request slots, and the internal
    // scheduling Reg<containers>. The cross-stage RegFifos (request_fifo_,
    // mem_responses_, mem_write_acks_) are owned by TimingModel and
    // committed in TimingModel::commit_cross_stage_fifos(); never here.
    commit_all();
}

bool DRAMSim3Memory::is_idle() const {
    if (request_fifo_ && !request_fifo_->current_empty()) return false;
    if (mem_responses_ && !mem_responses_->current_empty()) return false;
    if (mem_write_acks_ && !mem_write_acks_->current_empty()) return false;
    // Both write-ack FIFOs are RegFifos; the committed slot is the live
    // state, matching the rest of the FIFO discipline (staged pushes from
    // this tick don't count until commit).
    if (!unscheduled_write_acks_.current_empty()) return false;
    if (!pending_write_acks_.current_empty()) return false;
    if (read_request_.current().valid || read_request_.next().valid) return false;
    if (write_request_.current().valid || write_request_.next().valid) return false;
    if (!pending_read_cmds_.current_empty()) return false;
    if (!pending_write_cmds_.current_empty()) return false;
    if (write_burst_.current().active || write_burst_.next().active) return false;
    if (!completed_reads_.current_empty()) return false;
    if (read_return_.current().active) return false;
    for (const auto& a : read_assembly_.current()) {
        if (a.active) return false;
    }
    return true;
}

size_t DRAMSim3Memory::in_flight_count() const {
    // A write is in flight from submit_write until its synthetic ack
    // releases: first unscheduled (chunks not yet fully issued to DRAM),
    // then pending (commit-latency countdown). current_size() is the
    // committed count on both.
    size_t n = unscheduled_write_acks_.current_size() +
               pending_write_acks_.current_size();
    for (const auto& a : read_assembly_.current()) {
        if (a.active) ++n;
    }
    // Reads past DRAM completion but still streaming back over the inbound
    // beats remain in flight until final-beat delivery.
    n += completed_reads_.current_size();
    if (read_return_.current().active) ++n;
    return n;
}

void DRAMSim3Memory::reset() {
    // reset_all() clears every enrolled Reg's current_ AND next_. The
    // cross-stage RegFifos (request_fifo_, mem_responses_, mem_write_acks_)
    // are owned by TimingModel; resetting them is TimingModel's
    // responsibility (or the test fixture's, for fixtures that own local
    // RegFifos).
    reset_all();
    // read_assembly_ defaults to an empty vector after reset_all(); re-size it
    // over the full shared id space (cache MSHRs + copy-engine line buffers).
    read_assembly_.initialize(std::vector<ReadAssembly>(
        cfg_.num_mshrs + cfg_.copy_engine_max_inflight));
    // phase_ and dram_ticks_ are enrolled in register_state and cleared by
    // reset_all() above.
    fabric_cycle_ = 0;
    max_response_queue_ = 0;
    max_write_ack_queue_ = 0;
    // De-assert the stall wire and the intra-cycle port claim. The
    // fabric-half producer will re-establish both on the next evaluate; this
    // resets the post-evaluate residual so a reset()-then-read sequence
    // (before the next evaluate) observes the de-asserted defaults.
    request_stall_.reset();
    next_port_claimed_.reset();
    rebuild_memory_system();
}

void DRAMSim3Memory::on_read_complete(uint64_t addr) {
    // Invoked from within mem_->ClockTick() during evaluate_dram(). All state
    // writes target next_mut() on the DRAM-clock half's Reg containers; the
    // response push stages onto the TimingModel-owned mem_responses_ RegFifo.
    auto& chunk_to_mshr = read_chunk_to_mshr_.next_mut();
    auto it = chunk_to_mshr.find(addr);
    if (it == chunk_to_mshr.end()) return;
    // One DRAM transaction may satisfy several waiters (duplicate in-flight
    // reads of one chunk merge memory-side at issue; see evaluate_dram).
    const std::vector<uint32_t> waiters = std::move(it->second);
    chunk_to_mshr.erase(it);

    auto& assembly = read_assembly_.next_mut();
    for (const uint32_t mshr_id : waiters) {
        auto& a = assembly[mshr_id];
        if (a.chunks_remaining == 0 || !a.active) continue;
        --a.chunks_remaining;
        if (a.chunks_remaining == 0) {
            // The line's last DRAM chunk has completed: hand it to the
            // fabric half's inbound beat sequencer (one-fabric-cycle CDC
            // through the RegFifo, then chunks_per_line readdatavalid beats
            // before the cache sees the fill). The response-queue capacity
            // bound (num_mshrs + copy_engine_max_inflight) is asserted at
            // final-beat delivery; completed_reads_ + read_return_ hold a
            // subset of the same in-flight ids so they respect it too.
            CompletedRead completed;
            completed.resp = MemoryResponse{a.line_addr, mshr_id, false};
            completed.submit_cycle = a.submit_cycle;
            completed_reads_.stage_push(completed);
            a.active = false;
        }
    }
}

} // namespace gpu_sim
