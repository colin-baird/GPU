#include "gpu_sim/timing/issue_boundary_trace.h"

#include <cassert>
#include <iostream>

namespace gpu_sim {

namespace {

// Symbolic unit token. Every real unit can appear at the ISSUE boundary
// (SYSTEM included -- ECALL/EBREAK issue like any op); only a NONE-unit
// decode is a wiring error, and the trace says so rather than silently
// printing a plausible name.
const char* exec_unit_token(ExecUnit unit) {
    switch (unit) {
        case ExecUnit::ALU:      return "ALU";
        case ExecUnit::MULTIPLY: return "MULTIPLY";
        case ExecUnit::DIVIDE:   return "DIVIDE";
        case ExecUnit::LDST:     return "LDST";
        case ExecUnit::SFU:      return "SFU";
        case ExecUnit::SYSTEM:   return "SYSTEM";
        case ExecUnit::TENSOR:   return "TENSOR";
        case ExecUnit::COPY:     return "COPY";
        default:                 return "INVALID";
    }
}

const char* wb_tier_token(IssueBoundaryTraceWriter::WbTier tier) {
    switch (tier) {
        case IssueBoundaryTraceWriter::WbTier::LDST:    return "LDST";
        case IssueBoundaryTraceWriter::WbTier::FIXED:   return "FIXED";
        case IssueBoundaryTraceWriter::WbTier::DIV_DUE: return "DIV_DUE";
        case IssueBoundaryTraceWriter::WbTier::DIV_OPP: return "DIV_OPP";
        default:                                        return "INVALID";
    }
}

} // namespace

IssueBoundaryTraceWriter::IssueBoundaryTraceWriter(
    const std::string& path, const IssueBoundaryTraceConfig& config)
    : out_(path), path_(path), config_(config) {
    if (!out_.is_open()) {
        std::cerr << "ISSUE boundary trace: cannot open '" << path
                  << "' for writing -- no trace will be produced\n";
    }
}

IssueBoundaryTraceWriter::~IssueBoundaryTraceWriter() {
    if (out_.is_open()) out_.close();
}

void IssueBoundaryTraceWriter::begin(uint64_t real_cycle) {
    if (header_written_ || !out_.is_open()) return;
    header_written_ = true;
    out_ << "# issue-boundary-trace v1\n"
         << "CONFIG num_warps=" << config_.num_warps
         << " warp_size=" << config_.warp_size
         << " multiply_pipeline_stages=" << config_.multiply_pipeline_stages
         << " num_multiply_lanes=" << config_.num_multiply_lanes
         << " num_sfu_lanes=" << config_.num_sfu_lanes
         << " writeback_bitmap_len=" << config_.writeback_bitmap_len << "\n"
         << "ANCHOR real=" << real_cycle << "\n";
}

void IssueBoundaryTraceWriter::begin_cycle(uint64_t real_cycle) {
    cycle_ = real_cycle;
    issues_.clear();
    wbs_.clear();
    wb_stall_ = false;
}

void IssueBoundaryTraceWriter::stage_issue(uint32_t warp, uint32_t pc,
                                           ExecUnit unit, bool has_rd,
                                           uint32_t rd, uint32_t rs1,
                                           uint32_t rs2, uint32_t mask) {
    // The scheduler issues at most one op per cycle through the single
    // operand-collector slot (spec sec 4.3/4.4); a second staging in one
    // cycle is a producer bug, caught here rather than at a strict parser.
    assert(issues_.empty());
    IssueRecord rec;
    rec.warp = warp;
    rec.pc = pc;
    rec.unit = unit;
    rec.has_rd = has_rd;
    rec.rd = rd;
    rec.rs1 = rs1;
    rec.rs2 = rs2;
    rec.mask = mask;
    issues_.push_back(rec);
}

void IssueBoundaryTraceWriter::stage_wb(uint32_t src_idx, ExecUnit unit,
                                        WbTier tier, uint32_t warp,
                                        uint32_t rd, uint32_t mask) {
    // One physically single writeback port, one winner per cycle (spec
    // sec 4.7).
    assert(wbs_.empty());
    WbRecord rec;
    rec.src_idx = src_idx;
    rec.unit = unit;
    rec.tier = tier;
    rec.warp = warp;
    rec.rd = rd;
    rec.mask = mask;
    wbs_.push_back(rec);
}

void IssueBoundaryTraceWriter::stage_wb_stall() { wb_stall_ = true; }

void IssueBoundaryTraceWriter::commit_cycle() {
    if (!out_.is_open()) return;
    // Flush order IS the schema's intra-cycle stream order. Within a stream
    // the staging order is the producer's emission order, so the whole file
    // is a pure function of the simulated run.
    for (const IssueRecord& rec : issues_) {
        out_ << "ISSUE " << cycle_ << ' ' << rec.warp << ' ' << rec.pc << ' '
             << exec_unit_token(rec.unit) << ' ' << (rec.has_rd ? 1 : 0) << ' '
             << rec.rd << ' ' << rec.rs1 << ' ' << rec.rs2 << ' ' << rec.mask
             << '\n';
    }
    for (const WbRecord& rec : wbs_) {
        out_ << "WB " << cycle_ << ' ' << rec.src_idx << ' '
             << exec_unit_token(rec.unit) << ' ' << wb_tier_token(rec.tier)
             << ' ' << rec.warp << ' ' << rec.rd << ' ' << rec.mask << '\n';
    }
    if (wb_stall_) {
        out_ << "WB_STALL " << cycle_ << '\n';
    }
}

} // namespace gpu_sim
