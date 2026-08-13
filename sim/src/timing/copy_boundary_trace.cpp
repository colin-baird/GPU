#include "gpu_sim/timing/copy_boundary_trace.h"

#include <cassert>
#include <iostream>

#include "gpu_sim/isa.h"

namespace gpu_sim {

namespace {

// Symbolic destination-mode token (spec sec 2.7.2). Only the two defined modes
// can reach the command FIFO -- the issue-time PANIC_COPY_DESC gate rejects
// every reserved value -- so anything else is a wiring error, and the trace
// says so rather than silently printing a plausible name.
const char* copy_mode_name(uint32_t mode) {
    switch (mode) {
        case isa::COPY_MODE_LINEAR: return "LINEAR";
        case isa::COPY_MODE_TILE:   return "TILE";
        default:                    return "INVALID";
    }
}

} // namespace

CopyBoundaryTraceWriter::CopyBoundaryTraceWriter(
    const std::string& path, const CopyBoundaryTraceConfig& config)
    : out_(path), path_(path), config_(config) {
    if (!out_.is_open()) {
        std::cerr << "COPY boundary trace: cannot open '" << path
                  << "' for writing -- no trace will be produced\n";
    }
}

CopyBoundaryTraceWriter::~CopyBoundaryTraceWriter() {
    if (out_.is_open()) out_.close();
}

void CopyBoundaryTraceWriter::begin(uint64_t real_cycle,
                                    uint64_t logical_cycle) {
    if (header_written_ || !out_.is_open()) return;
    header_written_ = true;
    out_ << "# copy-boundary-trace v1\n"
         << "CONFIG copy_fifo_depth=" << config_.copy_fifo_depth
         << " copy_engine_max_inflight=" << config_.copy_engine_max_inflight
         << " num_mshrs=" << config_.num_mshrs
         << " cache_line_size_bytes=" << config_.cache_line_size_bytes
         << " shared_mem_banks=" << config_.shared_mem_banks
         << " shared_mem_dual_port=" << (config_.shared_mem_dual_port ? 1 : 0)
         << " num_warps=" << config_.num_warps << "\n"
         << "ANCHOR real=" << real_cycle << " logical=" << logical_cycle
         << "\n";
}

void CopyBoundaryTraceWriter::begin_cycle(uint64_t logical_cycle) {
    cycle_ = logical_cycle;
    op_accepts_.clear();
    smem_acquire_ = false;
    smem_release_ = false;
    smem_writes_.clear();
    line_issues_.clear();
    completions_.clear();
}

void CopyBoundaryTraceWriter::stage_op_accept(uint32_t warp, uint32_t src_base,
                                              uint32_t dest_base,
                                              uint32_t row_stride,
                                              uint32_t row_bytes, uint32_t rows,
                                              uint32_t mode) {
    // One descriptor may be accepted per cycle -- the operand collector
    // dispatches at most one op (schema sec 4.7.4); a second staging in one
    // cycle is a producer bug, caught here rather than at a strict parser.
    assert(op_accepts_.empty());
    OpAcceptRecord rec;
    rec.warp = warp;
    rec.src_base = src_base;
    rec.dest_base = dest_base;
    rec.row_stride = row_stride;
    rec.row_bytes = row_bytes;
    rec.rows = rows;
    rec.mode = mode;
    op_accepts_.push_back(rec);
}

void CopyBoundaryTraceWriter::stage_smem_acquire() { smem_acquire_ = true; }

void CopyBoundaryTraceWriter::stage_smem_release() { smem_release_ = true; }

void CopyBoundaryTraceWriter::stage_smem_write(uint64_t row_seq,
                                               uint32_t group_idx,
                                               bool last_of_descriptor) {
    // One conflict-free bank-row group per port-owned cycle (spec sec 4.6.2).
    assert(smem_writes_.empty());
    SmemWriteRecord rec;
    rec.row_seq = row_seq;
    rec.group_idx = group_idx;
    rec.last_of_descriptor = last_of_descriptor;
    smem_writes_.push_back(rec);
}

void CopyBoundaryTraceWriter::stage_line_issue(uint64_t row_seq,
                                               uint32_t line_addr,
                                               uint32_t id) {
    // One line read per cycle -- the engine writes the transport's single
    // registered request slot (spec sec 5.3.4).
    assert(line_issues_.empty());
    LineIssueRecord rec;
    rec.row_seq = row_seq;
    rec.line_addr = line_addr;
    rec.id = id;
    line_issues_.push_back(rec);
}

void CopyBoundaryTraceWriter::stage_completion(uint32_t warp) {
    // Completions serialize through the single command-FIFO head (spec
    // sec 4.6.2), so at most one fires per cycle.
    assert(completions_.empty());
    completions_.push_back(warp);
}

void CopyBoundaryTraceWriter::commit_cycle() {
    if (!out_.is_open()) return;
    // Flush order IS the schema's intra-cycle stream order. Within a stream
    // the staging order is the producer's emission order, which iterates only
    // fixed-order structures, so the whole file is a pure function of the
    // simulated run.
    for (const OpAcceptRecord& rec : op_accepts_) {
        out_ << "OP_ACCEPT " << cycle_ << ' ' << rec.warp << ' ' << rec.src_base
             << ' ' << rec.dest_base << ' ' << rec.row_stride << ' '
             << rec.row_bytes << ' ' << rec.rows << ' '
             << copy_mode_name(rec.mode) << '\n';
    }
    if (smem_acquire_) {
        out_ << "SMEM_ACQUIRE " << cycle_ << '\n';
    }
    if (smem_release_) {
        out_ << "SMEM_RELEASE " << cycle_ << '\n';
    }
    for (const SmemWriteRecord& rec : smem_writes_) {
        out_ << "SMEM_WRITE " << cycle_ << ' ' << rec.row_seq << ' '
             << rec.group_idx << ' ' << (rec.last_of_descriptor ? 1 : 0)
             << '\n';
    }
    for (const LineIssueRecord& rec : line_issues_) {
        out_ << "LINE_ISSUE " << cycle_ << ' ' << rec.row_seq << ' '
             << rec.line_addr << ' ' << rec.id << '\n';
    }
    for (uint32_t warp : completions_) {
        out_ << "COMPLETION " << cycle_ << ' ' << warp << '\n';
    }
}

void CopyBoundaryTraceWriter::record_stall(uint64_t real_cycle) {
    if (!out_.is_open()) return;
    out_ << "STALL " << real_cycle << '\n';
}

} // namespace gpu_sim
