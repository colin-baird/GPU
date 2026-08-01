// replay_schedule — turns a parsed capture into the per-op schedule both DUT
// replays drive from: when each op's beats go in, what data they carry, and
// what the oracle says must come out.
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

// ---------------------------------------------------------------------------
// DIVERGENCE D3, AND WHY IT IS NOT A CONSTANT SHIM
//
// tensor_array.sv's "THE BEAT-BUS INPUT REGISTER" section: the array carries
// one flop stage on each operand bus at its own edge, so TENSOR_ARRAY_LAT is
// 2*DIM + MAC_PIPE + 1 and a TMMA completes at S + 55 where the timing model
// that produced these captures puts it at S + 54. The capture's CONFIG header
// has no field for the term, so it is carried here as a named constant, the
// same treatment tensor_drain's +1 gets as kMoveWritePresentShift.
//
// THE TRAP. D3 is uniform PER TMMA, but the per-op offset against the capture
// is NOT uniform, because the orchestrator's ops chain. Spec section 4.6.1's
// ordering rules (TensorUnit::compute_pipeline_earliest) say:
//
//   TMMA after TMMA   starts at the previous WEIGHT START + array_dim  (cadence)
//   move after TMMA   starts at the previous COMPLETION
//   anything after a move  starts at that move's COMPLETION
//
// A cadence-chained tile inherits nothing: its start is pinned to a start, so a
// run of back-to-back TMMAs all shift by exactly the one D3 term. A
// COMPLETION-chained op inherits its predecessor's whole accumulated shift, and
// if it is itself a TMMA it adds another D3 term on top. So a workload that
// interleaves moves with tile runs -- which is what every accumulate-then-
// multiply kernel does -- accumulates one cycle per (move, tile-run) group, and
// the offset resets only where an op becomes arrival- or fill-limited again
// rather than chain-limited. Measured on the shipped corpus: matmul and gpt2
// hold at +1 throughout, and attention walks 1, 2, 3, 4, 5, 6 and back to 1
// several times over its 432 ops.
//
// So the D3 shim is a PER-OP COMPUTED OFFSET, propagated below, not an addition.
// A flat "+1 everywhere" would pass two of the three shipped captures and be
// wrong on the third, which is exactly the shape of bug a replay exists to
// catch rather than to contain.
//
// WHAT THE PROPAGATION ASSUMES, STATED PLAINLY. It reads each op's chain
// relationship off the CAPTURE (was this start pinned to its predecessor, or
// was it later than the ordering rule required?) and re-runs only the
// ARITHMETIC with the cluster's constant. It therefore still proves the
// cluster's cycles op for op, but it no longer independently proves that the
// cluster CHAINS the way the model does -- that part is now assumed, where
// before D3 it was compared. Re-capturing the corpus from a model carrying the
// input stage would restore it; that is a sim change and is deliberately not
// made here.
constexpr uint64_t kArrayInStage = 1;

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

    // ---- the cluster's own schedule, propagated through D3 ----------------
    // Every field above is the TIMING MODEL's. These three are the cluster's,
    // and they are what a replay of a D3-carrying DUT must expect.
    //
    // `rtl_start` is the weight-stream start for a TMMA and the single execute
    // cycle for a move. `rtl_completion_cycle` is the SEQUENCER's completion --
    // rtl_start + TENSOR_TMMA_LAT for a tile, rtl_start + 1 for a move -- which
    // is the cycle the next op chains on. It is deliberately NOT the cycle a
    // move's completion PULSE fires: that carries tensor_drain's separate +1
    // (D2), which each replay applies itself with its own named constant, so
    // the two divergences never get folded into one unaudited number.
    uint64_t rtl_start = 0;
    uint64_t rtl_completion_cycle = 0;
    // rtl_completion_cycle - completion_cycle, the accumulated D3 offset. Zero
    // only for an op no tile precedes in its chain; reported by the replays so
    // a run states how far the corpus actually drove the propagation.
    uint64_t rtl_shift = 0;
};

// Resolves the trace into ops. Ops still in flight when the capture ends (an
// OP_ACCEPT with no COMPLETION) are dropped -- their schedule is unobservable,
// so replaying them would be inventing expectations.
//
// `max_ops` (0 = all) truncates the op list, which truncates stimulus and
// expectations together.
std::vector<ReplayOp> build_replay_ops(const BoundaryTrace& trace,
                                       uint32_t seed, uint64_t max_ops);

// Fills every op's rtl_* fields by walking the chain (see the D3 note above).
// Called by build_replay_ops(); exposed so the replay self-test can drive it on
// hand-built op lists whose chain structure is chosen rather than captured.
void propagate_rtl_schedule(const TraceConfig& config,
                            std::vector<ReplayOp>& ops);

// Last logical cycle any replay must run to observe every expectation of
// `ops` at a DUT sitting `trailing_cycles` behind the completion boundary
// (0 for the TMEM write port, rmw_pipeline_depth for the array's output rows).
uint64_t last_logical_cycle(const std::vector<ReplayOp>& ops,
                            uint64_t settle_cycles);

} // namespace rtl_replay
