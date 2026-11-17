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
      ticks_per_fabric_(cfg.dram_clock_mhz / cfg.fpga_clock_mhz) {
    if (cfg.dramsim3_config_path.empty()) {
        throw std::invalid_argument(
            "DRAMSim3Memory requires a non-empty dramsim3_config_path");
    }
    if (chunks_per_line_ == 0) {
        throw std::invalid_argument(
            "DRAMSim3Memory: cache_line_size_bytes < dramsim3_bytes_per_burst");
    }
    // read_assembly_ spans the whole shared id space: this backend is not id-blind.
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
    // DRAMSim3 warns on stdout, corrupting --json output, when its output directory is
    // missing, so create it first. A failure is ignored: DRAMSim3 then falls back to cwd.
    std::error_code ec;
    std::filesystem::create_directories(cfg_.dramsim3_output_dir, ec);
    auto rcb = [this](uint64_t a) { on_read_complete(a); };
    // DRAMSim3's write callback fires at submit+1 and folds same-line writes, so it cannot
    // be the 1:1 write ack; writes still go to DRAMSim3 for bank and bus contention, and the
    // ack is synthesized (PendingWriteAck).
    auto wcb = [](uint64_t) {};
    mem_.reset(dramsim3::GetMemorySystem(cfg_.dramsim3_config_path,
                                         cfg_.dramsim3_output_dir,
                                         std::move(rcb),
                                         std::move(wcb)));
}

bool DRAMSim3Memory::submit_read(uint32_t line_addr, uint32_t mshr_id) {
    auto& assembly = read_assembly_.next_mut();
    if (mshr_id >= assembly.size()) {
        throw std::out_of_range("DRAMSim3Memory: mshr_id out of range");
    }
    // A read always has room (request_fifo_depth_); checked against the committed size
    // plus pushes already staged this fabric cycle.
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
        // A requester never reuses an id still in flight; refuse rather than corrupt state.
        return false;
    }
    a.line_addr        = line_addr;
    a.chunks_remaining = static_cast<uint16_t>(chunks_per_line_);
    a.active           = true;
    a.submit_cycle     = fabric_cycle_;

    // Issue directly when the port is free, no earlier read is queued and the line has no
    // outstanding write (the same-address hold, spec §5.6.1, §5.4); otherwise queue for
    // advance_fabric_port().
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
    // Committed state only: a write submitted this fabric cycle is not seen, and need not
    // be, because the cache's read-ordering screen (spec §5.3.2) never stages a read and
    // an overlapping write on one cycle.
    for (const uint32_t queued : unscheduled_write_acks_.current()) {
        if (queued == line_addr) return true;
    }
    for (const auto& pending : pending_write_acks_.current()) {
        if (pending.line_addr == line_addr) return true;
    }
    return false;
}

void DRAMSim3Memory::issue_read_chunks(uint32_t line_addr, uint32_t mshr_id) {
    // One command cycle posts the whole line; its chunks enter the request FIFO together.
    for (uint32_t i = 0; i < chunks_per_line_; ++i) {
        stage_chunk(line_addr, i, mshr_id, /*is_write=*/false);
    }
}

bool DRAMSim3Memory::submit_write(uint32_t line_addr) {
    // The write-region bound, against the staged count (this cycle's earlier writes).
    const uint32_t staged_write_chunks = write_chunks_outstanding_.next();
    if (staged_write_chunks + chunks_per_line_ > write_region_capacity_) {
        return false;
    }
    // Start the burst now when the port is free and no earlier write is queued or in
    // flight; otherwise queue behind them (writes never reorder).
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
    // One ack per write, with no same-line folding. It waits unreleased until the line's
    // last chunk is accepted by DRAM (evaluate_dram), which backpressure can delay
    // arbitrarily.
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
    // Beat 0 enters the request FIFO now; advance_fabric_port() pushes one chunk per cycle
    // after it.
    stage_chunk(line_addr, 0, /*mshr_id=*/0, /*is_write=*/true);
    auto& wb = write_burst_.next_mut();
    wb.line_addr = line_addr;
    wb.next_chunk = 1;
    wb.active = (chunks_per_line_ > 1);
}

void DRAMSim3Memory::advance_fabric_port() {
    // One port action per fabric cycle, in priority order: continue a burst, issue the
    // queued head read unless the same-address hold blocks it, start a queued burst (which
    // is how a held read's blocking write drains). Runs before the request-slot drain so a
    // same-cycle submit sees the port claimed.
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
        // A held head holds the reads behind it. Holding here, not at DRAM issue, keeps the
        // blocking write's chunks from queuing behind the read they block.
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
    // Final inbound beat: the line reaches the cache, and the latency stat is stamped.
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
    // Inbound beat sequencer, independent of the outbound port: one line per
    // chunks_per_line_ fabric cycles, delivered on its final beat.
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

    // After this cycle's submit_write, so the cache's write drain reads the occupancy
    // including it.
    if (write_chunks_outstanding_.next() + chunks_per_line_ > write_region_capacity_) {
        request_stall_.drive(true);
    }
}

void DRAMSim3Memory::evaluate_dram() {
    // Issues at most one request-FIFO chunk per DRAM tick, reading committed FIFO state
    // (last fabric cycle's pushes). phase_, dram_ticks_ and head_write_chunks_issued_ are
    // produced only here, so reading their staged next() is sound.
    phase_.next_mut() += ticks_per_fabric_;
    while (phase_.next() >= 1.0) {
        // The next chunk: the committed FIFO past the pops staged this fabric cycle.
        if (request_fifo_) {
            const std::size_t already_staged = request_fifo_->pops_staged();
            const auto& committed = request_fifo_->current();
            if (already_staged < committed.size()) {
                const auto& c = committed[already_staged];
                if (mem_->WillAcceptTransaction(c.chunk_byte_addr, c.is_write)) {
                    bool issue_to_dram = true;
                    if (c.is_write) {
                        write_chunks_outstanding_.next_mut() -= 1u;
                        // When the line's last chunk is accepted the write is complete
                        // (spec §5.6.1) and its ack, the head of unscheduled_write_acks_
                        // since write chunks issue in order, graduates stamped with this
                        // tick.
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
                                {ack_line, dram_ticks_.next()});
                            unscheduled_write_acks_.stage_pop();
                            head_write_chunks_issued_.set_next(0);
                        }
                    } else {
                        // A chunk already in flight gains a waiter and is not issued
                        // again (read_chunk_to_mshr_).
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

    // Release graduated acks from the front (release-tick order). Entries graduated this
    // fabric cycle are staged and wait for the next.
    std::size_t acks_pushed_this_cycle = 0;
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
    if (mem_write_acks_) {
        const std::size_t depth =
            mem_write_acks_->current_size() + acks_pushed_this_cycle;
        assert(depth <= write_ack_queue_capacity_ &&
               "DRAMSim3Memory write-ack queue overflow on synthetic release");
        if (depth > max_write_ack_queue_) max_write_ack_queue_ = depth;
    }
}

void DRAMSim3Memory::commit() {
    // The request FIFO and the completion queues are committed by their owners.
    commit_all();
}

bool DRAMSim3Memory::is_idle() const {
    if (request_fifo_ && !request_fifo_->current_empty()) return false;
    if (mem_responses_ && !mem_responses_->current_empty()) return false;
    if (mem_write_acks_ && !mem_write_acks_->current_empty()) return false;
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
    // A write is in flight from submit_write until its ack releases.
    size_t n = unscheduled_write_acks_.current_size() +
               pending_write_acks_.current_size();
    for (const auto& a : read_assembly_.current()) {
        if (a.active) ++n;
    }
    // A read is in flight until its final inbound beat.
    n += completed_reads_.current_size();
    if (read_return_.current().active) ++n;
    return n;
}

void DRAMSim3Memory::reset() {
    // The request FIFO and the completion queues are reset by their owners.
    reset_all();
    // reset_all() empties read_assembly_; re-size it over the shared id space.
    read_assembly_.initialize(std::vector<ReadAssembly>(
        cfg_.num_mshrs + cfg_.copy_engine_max_inflight));
    fabric_cycle_ = 0;
    max_response_queue_ = 0;
    max_write_ack_queue_ = 0;
    request_stall_.reset();
    next_port_claimed_.reset();
    rebuild_memory_system();
}

void DRAMSim3Memory::on_read_complete(uint64_t addr) {
    // DRAMSim3's read callback, called from mem_->ClockTick() in evaluate_dram().
    auto& chunk_to_mshr = read_chunk_to_mshr_.next_mut();
    auto it = chunk_to_mshr.find(addr);
    if (it == chunk_to_mshr.end()) return;
    const std::vector<uint32_t> waiters = std::move(it->second);
    chunk_to_mshr.erase(it);

    auto& assembly = read_assembly_.next_mut();
    for (const uint32_t mshr_id : waiters) {
        auto& a = assembly[mshr_id];
        if (a.chunks_remaining == 0 || !a.active) continue;
        --a.chunks_remaining;
        if (a.chunks_remaining == 0) {
            // The line's last chunk is back: hand it to the fabric half's inbound beats.
            CompletedRead completed;
            completed.resp = MemoryResponse{a.line_addr, mshr_id, false};
            completed.submit_cycle = a.submit_cycle;
            completed_reads_.stage_push(completed);
            a.active = false;
        }
    }
}

} // namespace gpu_sim
