#include "replay_schedule.h"

#include "gpu_sim/functional/alu.h"

#include <algorithm>
#include <sstream>

namespace rtl_replay {

namespace {

// The RTL row ports are TMEM_ROW_W = 12 bits wide (tensor_pkg), and the
// capture's row field is deliberately NOT re-wrapped -- the 12-bit wrap was
// applied once at issue, so a TMMA based near the top of the row space sweeps
// past it. Such a row cannot be presented at the unit boundary without
// choosing a wrap policy the spec has not pinned, so a replay refuses it
// rather than truncating silently.
constexpr uint32_t ROW_PORT_LIMIT = 1u << 12;

[[noreturn]] void fail(const std::string& what) {
    throw TraceParseError("boundary trace schedule: " + what);
}

void require(bool condition, const std::string& what) {
    if (!condition) {
        fail(what);
    }
}

} // namespace

std::vector<ReplayOp> build_replay_ops(const BoundaryTrace& trace,
                                       uint32_t seed, uint64_t max_ops) {
    const TraceConfig& config = trace.config;
    const uint64_t dim = config.array_dim;
    const uint64_t completion_offset = config.tmma_completion_offset();

    // An op with no completion never finished inside the capture window.
    size_t count = std::min(trace.op_accepts.size(), trace.completions.size());
    if (max_ops != 0) {
        count = std::min<size_t>(count, static_cast<size_t>(max_ops));
    }

    std::vector<ReplayOp> ops;
    ops.reserve(count);

    size_t write_index = 0;
    size_t ovw_index = 0;

    for (size_t i = 0; i < count; ++i) {
        const OpAcceptRecord& accept = trace.op_accepts[i];
        const CompletionRecord& completion = trace.completions[i];

        // The FIFO-order pairing is the orchestrator's contract; if it does
        // not hold, everything downstream of it is guesswork.
        {
            std::ostringstream msg;
            msg << "op " << i << ": OP_ACCEPT " << op_type_name(accept.type)
                << " warp " << accept.warp << " pairs with COMPLETION "
                << op_type_name(completion.type) << " warp " << completion.warp
                << " -- completions are not in FIFO order";
            require(accept.type == completion.type && accept.warp == completion.warp,
                    msg.str());
        }
        require(completion.cycle >= accept.cycle,
                "an op completes before it is accepted");

        ReplayOp op;
        op.type = accept.type;
        op.warp = accept.warp;
        op.effective_row = accept.effective_row;
        op.tmma_hi = accept.tmma_hi;
        op.a_base = accept.a_base;
        op.b_base = accept.b_base;
        op.completion_cycle = completion.cycle;

        if (accept.type == TraceOpType::TMMA) {
            require(completion.cycle >= completion_offset + trace.anchor_logical,
                    "a TMMA completes before its own weight stream could start");
            op.weight_start = completion.cycle - completion_offset;

            op.a_tile = generated_tile(seed, accept.a_base);
            op.b_tile = generated_tile(seed, accept.b_base);
            op.product = gpu_sim::execute_tmma_tile(op.a_tile, op.b_tile);

            // The presented writes occupy the array_dim cycles ending at C,
            // one per cycle, at consecutive rows from effective_row.
            const uint64_t window_start = completion.cycle - (dim - 1);
            for (uint64_t k = 0; k < dim; ++k) {
                require(write_index < trace.tmem_writes.size(),
                        "a TMMA's accumulate-write window runs past the last "
                        "TMEM_WRITE record");
                const TmemWriteRecord& write = trace.tmem_writes[write_index++];
                std::ostringstream msg;
                msg << "TMMA completing at " << completion.cycle
                    << ": expected TMEM_WRITE cycle " << (window_start + k)
                    << " row " << (accept.effective_row + k) << " half "
                    << accept.tmma_hi << " last " << (k == dim - 1) << ", got cycle "
                    << write.cycle << " row " << write.row << " half "
                    << write.half << " last " << write.last;
                require(write.cycle == window_start + k &&
                            write.row == accept.effective_row + k &&
                            write.half == accept.tmma_hi &&
                            write.last == (k == dim - 1),
                        msg.str());
                require(write.row < ROW_PORT_LIMIT,
                        "an accumulate row exceeds the 12-bit TMEM row port; "
                        "the wrap policy past the row space is not pinned by "
                        "the spec and cannot be replayed");
                op.writes.push_back(write);
            }
        } else {
            require(ovw_index < trace.tmem_ovws.size(),
                    "a TMEMLD/TMEMZ has no TMEM_OVW record");
            const TmemOvwRecord& ovw = trace.tmem_ovws[ovw_index++];
            std::ostringstream msg;
            msg << op_type_name(accept.type) << " completing at "
                << completion.cycle << ": expected TMEM_OVW at that cycle for "
                << "row " << accept.effective_row << ", got cycle " << ovw.cycle
                << " row " << ovw.row;
            require(ovw.cycle == completion.cycle &&
                        ovw.row == accept.effective_row,
                    msg.str());
            require(ovw.row < ROW_PORT_LIMIT,
                    "an overwrite row exceeds the 12-bit TMEM row port");
            op.ovw_row = ovw.row;
            if (accept.type == TraceOpType::TMEMLD) {
                op.ovw_data = generated_tmemld_row(seed, accept.a_base);
            }
        }
        ops.push_back(std::move(op));
    }

    return ops;
}

uint64_t last_logical_cycle(const std::vector<ReplayOp>& ops,
                            uint64_t settle_cycles) {
    uint64_t last = 0;
    for (const ReplayOp& op : ops) {
        last = std::max(last, op.completion_cycle);
    }
    return last + settle_cycles;
}

} // namespace rtl_replay
