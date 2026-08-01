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

    propagate_rtl_schedule(config, ops);
    return ops;
}

// ---------------------------------------------------------------------------
// The D3 propagation (replay_schedule.h states why it cannot be a constant).
//
// Walk the ops in FIFO order carrying two schedules at once: the model's, read
// straight out of the capture, and the cluster's, which differs only in the
// tile latency. For each op decide -- from the CAPTURE -- whether its start was
// pinned by the ordering rule or by something later (an arrival, a fill, the
// SMEM grant). A pinned start is recomputed against the cluster's predecessor;
// an unpinned one keeps the capture's own cycle, which is what makes the offset
// reset instead of growing without bound.
void propagate_rtl_schedule(const TraceConfig& config,
                            std::vector<ReplayOp>& ops) {
    const uint64_t dim = config.array_dim;
    const uint64_t model_tile_lat = config.tmma_completion_offset();
    const uint64_t rtl_tile_lat = model_tile_lat + kArrayInStage;
    // Spec section 4.6.1: a move is one execute cycle and its overwriting row
    // write is presented the next, so its completion -- the cycle the next op
    // chains on -- is start + 1 in both schedules.
    constexpr uint64_t kMoveLat = 1;

    bool have_prev = false;
    bool prev_tmma = false;
    uint64_t prev_model_start = 0;
    uint64_t prev_model_completion = 0;
    uint64_t prev_rtl_start = 0;
    uint64_t prev_rtl_completion = 0;

    for (ReplayOp& op : ops) {
        const bool tmma = op.type == TraceOpType::TMMA;
        const uint64_t model_start =
            tmma ? op.weight_start : op.completion_cycle - kMoveLat;

        // The earliest start spec section 4.6.1's ordering rules allow, in each
        // schedule. Tiles behind tiles chain on the previous WEIGHT START (the
        // cadence); everything else chains on the previous COMPLETION.
        uint64_t model_earliest = 0;
        uint64_t rtl_earliest = 0;
        if (have_prev) {
            if (prev_tmma && tmma) {
                model_earliest = prev_model_start + dim;
                rtl_earliest = prev_rtl_start + dim;
            } else {
                model_earliest = prev_model_completion;
                rtl_earliest = prev_rtl_completion;
            }
        }

        // Chain-limited iff the capture's own start is exactly the bound. An op
        // that started later was waiting on something outside the ordering rule
        // -- its arrival, its fill, or the SMEM grant -- and none of those move
        // with D3, so it keeps the cycle the capture recorded.
        const bool chain_limited = have_prev && model_start == model_earliest;
        const uint64_t rtl_start =
            chain_limited ? rtl_earliest : std::max(model_start, rtl_earliest);
        const uint64_t rtl_completion =
            rtl_start + (tmma ? rtl_tile_lat : kMoveLat);
        const uint64_t model_completion =
            model_start + (tmma ? model_tile_lat : kMoveLat);

        op.rtl_start = rtl_start;
        op.rtl_completion_cycle = rtl_completion;
        op.rtl_shift = rtl_completion - model_completion;

        have_prev = true;
        prev_tmma = tmma;
        prev_model_start = model_start;
        prev_model_completion = model_completion;
        prev_rtl_start = rtl_start;
        prev_rtl_completion = rtl_completion;
    }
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
