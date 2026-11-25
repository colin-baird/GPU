#include "gpu_sim/timing/tensor_boundary_trace.h"

#include <iostream>

namespace gpu_sim {

namespace {

// Symbolic op-type token. Only the three TMEM-writing types can reach the
// orchestrator FIFO (spec sec 4.6.1); anything else is a wiring error, and the
// trace says so rather than silently printing a plausible name.
const char* op_type_name(InstructionType type) {
    switch (type) {
        case InstructionType::TMMA:       return "TMMA";
        case InstructionType::TMEM_LOAD:  return "TMEMLD";
        case InstructionType::TMEM_ZERO:  return "TMEMZ";
        default:                          return "INVALID";
    }
}

const char* smem_event_kind_name(TensorSmemEventKind kind) {
    switch (kind) {
        case TensorSmemEventKind::GRANT_REQUEST: return "grant_request";
        case TensorSmemEventKind::ACQUIRE:       return "acquire";
        case TensorSmemEventKind::RELEASE:       return "release";
        case TensorSmemEventKind::READ:          return "read";
    }
    return "invalid";
}

} // namespace

TensorBoundaryTraceWriter::TensorBoundaryTraceWriter(
    const std::string& path, const TensorBoundaryTraceConfig& config)
    : out_(path), path_(path), config_(config) {
    if (!out_.is_open()) {
        std::cerr << "TENSOR boundary trace: cannot open '" << path
                  << "' for writing -- no trace will be produced\n";
    }
}

TensorBoundaryTraceWriter::~TensorBoundaryTraceWriter() {
    if (out_.is_open()) out_.close();
}

void TensorBoundaryTraceWriter::begin(uint64_t real_cycle,
                                      uint64_t logical_cycle) {
    if (header_written_ || !out_.is_open()) return;
    header_written_ = true;
    out_ << "# tensor-boundary-trace v1\n"
         << "CONFIG array_dim=" << config_.array_dim
         << " mac_pipeline_depth=" << config_.mac_pipeline_depth
         << " rmw_pipeline_depth=" << config_.rmw_pipeline_depth
         << " tensor_fifo_depth=" << config_.tensor_fifo_depth
         << " shared_mem_banks=" << config_.shared_mem_banks
         << " num_warps=" << config_.num_warps
         << " array_in_stage=" << config_.array_in_stage
         << " sum_pipeline_depth=" << config_.sum_pipeline_depth << "\n"
         << "ANCHOR real=" << real_cycle << " logical=" << logical_cycle
         << "\n";
}

void TensorBoundaryTraceWriter::begin_cycle() {
    op_accepts_.clear();
    smem_events_.clear();
    tmem_writes_.clear();
    tmem_ovws_.clear();
    completions_.clear();
}

void TensorBoundaryTraceWriter::stage_op_accept(uint64_t cycle,
                                                InstructionType type,
                                                uint32_t warp,
                                                uint32_t effective_row,
                                                bool tmma_hi, uint32_t a_base,
                                                uint32_t b_base) {
    OpAcceptRecord rec;
    rec.cycle = cycle;
    rec.type = type;
    rec.warp = warp;
    rec.effective_row = effective_row;
    // Fields a given op type does not carry are zeroed here, so the record
    // reflects the operands the orchestrator actually latches: TMEMLD carries
    // one SMEM base and no half select, TMEMZ carries neither base.
    rec.tmma_hi = (type == InstructionType::TMMA) && tmma_hi;
    rec.a_base = (type == InstructionType::TMEM_ZERO) ? 0u : a_base;
    rec.b_base = (type == InstructionType::TMMA) ? b_base : 0u;
    op_accepts_.push_back(rec);
}

void TensorBoundaryTraceWriter::stage_smem_event(uint64_t cycle,
                                                 TensorSmemEventKind kind,
                                                 bool fill_read,
                                                 bool tmemld_burst,
                                                 uint32_t base) {
    SmemEventRecord rec;
    rec.cycle = cycle;
    rec.kind = kind;
    rec.fill_read = fill_read;
    rec.tmemld_burst = tmemld_burst;
    rec.base = base;
    smem_events_.push_back(rec);
}

void TensorBoundaryTraceWriter::stage_tmem_write(uint64_t cycle, uint32_t row,
                                                 bool half, bool last) {
    TmemWriteRecord rec;
    rec.cycle = cycle;
    rec.row = row;
    rec.half = half;
    rec.last = last;
    tmem_writes_.push_back(rec);
}

void TensorBoundaryTraceWriter::stage_tmem_ovw(uint64_t cycle, uint32_t row) {
    TmemOvwRecord rec;
    rec.cycle = cycle;
    rec.row = row;
    tmem_ovws_.push_back(rec);
}

void TensorBoundaryTraceWriter::stage_completion(uint64_t cycle, uint32_t warp,
                                                 InstructionType type) {
    CompletionRecord rec;
    rec.cycle = cycle;
    rec.warp = warp;
    rec.type = type;
    completions_.push_back(rec);
}

void TensorBoundaryTraceWriter::commit_cycle() {
    if (!out_.is_open()) return;
    // Flush order IS the schema's intra-cycle stream order. Within a stream
    // the staging order is the producer's emission order, which iterates only
    // fixed-order structures, so the whole file is a pure function of the
    // simulated run.
    for (const OpAcceptRecord& rec : op_accepts_) {
        out_ << "OP_ACCEPT " << rec.cycle << ' ' << op_type_name(rec.type)
             << ' ' << rec.warp << ' ' << rec.effective_row << ' '
             << (rec.tmma_hi ? 1 : 0) << ' ' << rec.a_base << ' ' << rec.b_base
             << '\n';
    }
    for (const SmemEventRecord& rec : smem_events_) {
        out_ << "SMEM_EVENT " << rec.cycle << ' '
             << smem_event_kind_name(rec.kind) << ' '
             << (rec.fill_read ? 1 : 0) << ' ' << (rec.tmemld_burst ? 1 : 0)
             << ' ' << rec.base << '\n';
    }
    for (const TmemWriteRecord& rec : tmem_writes_) {
        out_ << "TMEM_WRITE " << rec.cycle << ' ' << rec.row << ' '
             << (rec.half ? 1 : 0) << ' ' << (rec.last ? 1 : 0) << '\n';
    }
    for (const TmemOvwRecord& rec : tmem_ovws_) {
        out_ << "TMEM_OVW " << rec.cycle << ' ' << rec.row << '\n';
    }
    for (const CompletionRecord& rec : completions_) {
        out_ << "COMPLETION " << rec.cycle << ' ' << rec.warp << ' '
             << op_type_name(rec.type) << '\n';
    }
}

void TensorBoundaryTraceWriter::record_stall(uint64_t real_cycle) {
    if (!out_.is_open()) return;
    out_ << "STALL " << real_cycle << '\n';
}

} // namespace gpu_sim
