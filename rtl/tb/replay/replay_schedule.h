// replay_schedule — turns a parsed capture into the per-op schedule both DUT
// replays drive from: when each op's beats go in, what data they carry, and
// what the oracle says must come out.
//
// Every cycle here is the CAPTURE's own, verbatim. The timing model and the
// RTL cluster implement one schedule, so a captured completion cycle is the
// cycle the cluster must produce; there is nothing to propagate and no offset
// to carry.
//
// The pairing rule is the orchestrator's own contract (spec section 4.6.1):
// ops START in FIFO order and completions are serialized through the FIFO
// head, so the Nth OP_ACCEPT is the Nth COMPLETION. Everything else --
// weight-stream start, the accumulate-write window, the overwrite cycle --
// derives from that op's completion cycle and the CONFIG geometry.
//
// Every derivation is cross-checked against the trace's own records rather
// than trusted: a mismatch means the capture and the documented schema
// disagree, which is a finding about the capture, not something for a replay
// to paper over. Such a mismatch is raised as a TraceParseError.
#pragma once

#include "boundary_trace.h"
#include "replay_support.h"

#include <array>
#include <cstdint>
#include <vector>

namespace rtl_replay {

// One op of the capture, fully resolved: trace timing plus oracle values.
struct ReplayOp {
    TraceOpType type = TraceOpType::TMMA;
    uint32_t warp = 0;
    uint32_t effective_row = 0;
    bool tmma_hi = false;
    uint32_t a_base = 0;
    uint32_t b_base = 0;

    // Logical cycle the op's final TMEM write is presented (spec section
    // 4.6.1's uniform completion rule).
    uint64_t completion_cycle = 0;

    // TMMA only. `weight_start` is the logical cycle of weight beat 0; the
    // activation run starts exactly one cycle later. `product` is the RAW
    // 16x16 tile the array must emit (execute_tmma_tile), before TMEM
    // accumulation.
    uint64_t weight_start = 0;
    Tile8 a_tile{};
    Tile8 b_tile{};
    Tile32 product{};
    // The op's array_dim presented accumulate writes, in cycle order, copied
    // from the trace after validation.
    std::vector<TmemWriteRecord> writes;

    // TMEMLD/TMEMZ only: the full-row overwrite presented at `completion_cycle`.
    uint32_t ovw_row = 0;
    std::array<uint32_t, gpu_sim::TMEM_BANKS> ovw_data{};

};

// Resolves the trace into ops. Ops still in flight when the capture ends (an
// OP_ACCEPT with no COMPLETION) are dropped -- their schedule is unobservable,
// so replaying them would be inventing expectations.
//
// `max_ops` (0 = all) truncates the op list, which truncates stimulus and
// expectations together.
std::vector<ReplayOp> build_replay_ops(const BoundaryTrace& trace,
                                       uint32_t seed, uint64_t max_ops);

// Last logical cycle any replay must run to observe every expectation of
// `ops` at a DUT sitting `trailing_cycles` behind the completion boundary
// (0 for the TMEM write port, rmw_pipeline_depth for the array's output rows).
uint64_t last_logical_cycle(const std::vector<ReplayOp>& ops,
                            uint64_t settle_cycles);

} // namespace rtl_replay
