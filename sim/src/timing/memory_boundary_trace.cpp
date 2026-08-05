#include <cassert>
#include "gpu_sim/timing/memory_boundary_trace.h"

#include <iostream>

namespace gpu_sim {

MemoryBoundaryTraceWriter::MemoryBoundaryTraceWriter(
    const std::string& path, const MemoryBoundaryTraceConfig& config)
    : out_(path), path_(path), config_(config) {
    if (!out_.is_open()) {
        std::cerr << "MEMORY boundary trace: cannot open '" << path
                  << "' for writing -- no trace will be produced\n";
    }
}

MemoryBoundaryTraceWriter::~MemoryBoundaryTraceWriter() {
    if (out_.is_open()) out_.close();
}

void MemoryBoundaryTraceWriter::begin(uint64_t cycle) {
    if (header_written_ || !out_.is_open()) return;
    header_written_ = true;
    out_ << "# memory-boundary-trace v1\n"
         << "CONFIG num_mshrs=" << config_.num_mshrs
         << " copy_engine_max_inflight=" << config_.copy_engine_max_inflight
         << " write_buffer_depth=" << config_.write_buffer_depth
         << " max_outstanding_writes=" << config_.max_outstanding_writes
         << " cache_line_size_bytes=" << config_.cache_line_size_bytes
         << " external_memory_latency_cycles="
         << config_.external_memory_latency_cycles
         << " memory_backend=" << config_.memory_backend << "\n"
         << "ANCHOR real=" << cycle << "\n";
}

void MemoryBoundaryTraceWriter::begin_cycle(uint64_t cycle) {
    cycle_ = cycle;
    request_stall_ = false;
    read_requests_.clear();
    write_requests_.clear();
    read_responses_.clear();
    write_acks_.clear();
}

void MemoryBoundaryTraceWriter::stage_read_request(uint32_t line_addr,
                                                   uint32_t id) {
    // One registered read-request slot per cycle (schema 4.6.3); a second
    // staging in one cycle is a producer bug, caught here rather than at the
    // strict replay parser.
    assert(read_requests_.empty());
    read_requests_.push_back(AddrIdRecord{line_addr, id});
}

void MemoryBoundaryTraceWriter::stage_write_request(uint32_t line_addr) {
    assert(write_requests_.empty());
    write_requests_.push_back(line_addr);
}

void MemoryBoundaryTraceWriter::stage_request_stall() {
    request_stall_ = true;
}

void MemoryBoundaryTraceWriter::stage_read_response(uint32_t line_addr,
                                                    uint32_t id) {
    read_responses_.push_back(AddrIdRecord{line_addr, id});
}

void MemoryBoundaryTraceWriter::stage_write_ack(uint32_t line_addr) {
    write_acks_.push_back(line_addr);
}

void MemoryBoundaryTraceWriter::commit_cycle() {
    if (!out_.is_open()) return;
    // Flush order IS the schema's intra-cycle stream order. It is fixed here
    // rather than by producer sweep position so a producer moving within the
    // tick cannot reshape the file.
    if (request_stall_) {
        out_ << "MEM_REQ_STALL " << cycle_ << '\n';
    }
    for (const AddrIdRecord& rec : read_requests_) {
        out_ << "MEM_RD_REQ " << cycle_ << ' ' << rec.line_addr << ' '
             << rec.id << '\n';
    }
    for (uint32_t line_addr : write_requests_) {
        out_ << "MEM_WR_REQ " << cycle_ << ' ' << line_addr << '\n';
    }
    for (const AddrIdRecord& rec : read_responses_) {
        out_ << "MEM_RD_RESP " << cycle_ << ' ' << rec.line_addr << ' '
             << rec.id << '\n';
    }
    for (uint32_t line_addr : write_acks_) {
        out_ << "MEM_WR_ACK " << cycle_ << ' ' << line_addr << '\n';
    }
}

} // namespace gpu_sim
