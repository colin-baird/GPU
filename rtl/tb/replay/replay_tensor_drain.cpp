// replay_tensor_drain — L2 workload trace replay for rtl/core/tensor_drain.sv.
//
// DUT boundary driven:   the DESCRIPTOR STREAM (desc_valid_q / desc_op_q /
//                        desc_row_q / desc_hi_q and the separate desc_done_q
//                        completion wire) reconstructed from the capture's
//                        OP_ACCEPT and COMPLETION records through tensor_seq's
//                        descriptor-handoff rules, plus the capture's STALL
//                        stream re-injected on the freeze pin.
// DUT boundary observed: the whole drain schedule -- every accumulate drive
//                        cycle with its row, column half and end-of-tile marker,
//                        every overwrite drive with its row and payload
//                        selector, every completion pulse, and the spec section
//                        4.3 parity status -- compared against the capture's own
//                        TMEM_WRITE, TMEM_OVW and COMPLETION records.
//
// THE EQUALITY THIS PROVES. The capture's records were produced by the timing
// model's OWN schedule (compute_tmem_write / compute_completion) over real
// workloads. Requiring the unit's accumulate drive to land on every captured
// write cycle minus the RMW depth, and its completions to land on the captured
// completion cycles, is therefore the sim-mirror claim proved at the wire over
// the whole captured corpus -- not "the unit produced a legal schedule" but "the
// unit produced THIS schedule".
//
// THE TWO BOUNDARY OFFSETS, AND WHY THEY ARE NOT THE SAME KIND OF THING.
//
//   * kAccWritePipe (= TMEM_RMW_PIPE). The capture records the cycle a TMEM
//     write is PRESENTED. This unit does not present writes -- it drives
//     tensor_mem's accumulate port, whose c0 is the old-value READ, and the
//     accumulated write is presented R cycles later (spec 4.6.1's RMW pipe,
//     tensor_mem.sv's port contract). Observing the drive R cycles before the
//     captured write is a change of OBSERVATION POINT across a documented
//     pipeline, not a disagreement about timing.
//
//   * kMoveWritePresentShift (= 1). This one IS a disagreement, and it is
//     deliberate. tensor_drain.sv's header records it under "THE MOVE WRITE
//     PATH, AND A PHYSICAL-CONSTRAINT DIVERGENCE (+1 CYCLE)": tensor_mem's
//     overwrite port is depth 1, so a write present at C would have to be driven
//     at C - 1, and neither move class can be -- a TMEMLD's burst return only
//     lands at C, and a TMEMZ with a zero residual commit lead is first heard of
//     at C. The RTL therefore drives the overwrite port on the sequencer's
//     completion cycle C, the write presents at C + 1, and head_done_q fires at
//     C + 1 with it, where the timing model puts both at C. The shim below is
//     that one cycle, written out loudly rather than folded into an expectation:
//     the presented write is expected at `record.cycle + kMoveWritePresentShift`
//     and the observable DRIVE one cycle before that, and a move's completion at
//     `record.cycle + kMoveWritePresentShift`. Setting the shim to zero
//     (--mutate=no-move-shift) restores the timing model's cycle and MUST fail,
//     which is what pins the divergence as a known quantity rather than letting
//     it drift.
//
// WHAT THE CAPTURE DOES NOT RECORD, AND HOW IT IS RECONSTRUCTED. A move's
// RESIDUAL COMMIT LEAD -- how far its descriptor rides ahead of its completion
// -- is tensor_seq's, and the trace has no field for it. tensor_drain's contract
// says the drive and the completion do not depend on it (only which internal
// path serves the overwrite port does: the queue head, or the descriptor itself
// when the lead is zero), so this replay CHOOSES a lead per TMEMZ, rotating
// through all three legal values wherever the surrounding schedule permits, and
// so exercises both paths against one set of expectations. A TMEMLD's descriptor
// rides its own completion cycle by construction and always takes the bypass.
#include "Vtensor_drain.h"
#include "verilated.h"

#include "boundary_trace.h"
#include "replay_schedule.h"
#include "replay_support.h"

#include "gpu_sim/types.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace rtl_replay;

constexpr uint32_t ROW_LIMIT = 1u << 12;
constexpr unsigned DIM = gpu_sim::TENSOR_ARRAY_DIM;

// tensor_pkg::TMEM_RMW_PIPE. The accumulate port's c0 is the old-value read and
// the accumulated write is presented R cycles later, so the drive this unit owns
// sits R cycles ahead of the write the capture records. A change of observation
// point across a documented pipeline, not a timing disagreement.
constexpr uint64_t kAccWritePipe = 3;

// tensor_pkg::TENSOR_ARRAY_LAT - 1: how long a tile's descriptor occupies the
// unit's queue entry, from publication to the cycle its walk is armed (the
// module header's DESC_DEPTH sizing note). Used only to check that the
// descriptor stream this replay builds is one the single cursor can serve.
// Carries kArrayInStage with the latency it is derived from.
constexpr uint64_t kTileQueueHold = 34 + kArrayInStage;

// Spec 4.3's issue-to-execute distance: the status published during T describes
// the accumulate read of T + 2.
constexpr uint64_t kParityLookahead = 2;

// tensor_pkg::TENSOR_RD_LEAD -- the ceiling on a TMEMZ's residual commit lead.
constexpr uint64_t kMaxResidual = 2;

// ===========================================================================
// THE DOCUMENTED DIVERGENCE, AS AN EXPLICIT SHIM.
//
// tensor_drain.sv's header, "THE MOVE WRITE PATH, AND A PHYSICAL-CONSTRAINT
// DIVERGENCE (+1 CYCLE)": a move's TMEM write is PRESENTED at C + 1 and its
// completion fires there, where the timing model that produced this capture puts
// both at C. Every TMEM_OVW and every move COMPLETION record is therefore
// compared one cycle later than the capture states it. This is a deliberate,
// bounded, architecturally visible deviation -- it is written here as its own
// named constant so that removing it is a one-line experiment (and a registered
// mutation gate) rather than an archaeology exercise.
// ===========================================================================
uint64_t g_move_write_present_shift = 1;

uint32_t op_code(TraceOpType type) {
    switch (type) {
        case TraceOpType::TMEMLD: return 1;
        case TraceOpType::TMEMZ:  return 2;
        default:                  return 0;
    }
}

// One op, resolved into the descriptor this replay drives and the expectations
// the capture states for it.
struct Driven {
    TraceOpType type = TraceOpType::TMMA;
    uint32_t warp = 0;
    uint32_t row = 0;
    bool hi = false;

    uint64_t start = 0;       // S
    uint64_t completion = 0;  // C, from the capture's COMPLETION record
    uint64_t desc = 0;        // P, the descriptor cycle
    unsigned residual = 0;    // r, TMEMZ only
    // Cycle the descriptor leaves the unit's single-cursor queue.
    uint64_t consumed = 0;
};

// The earliest descriptor cycle an op of this shape can have, used to keep a
// chosen residual lead from pushing a move's descriptor past its successor's.
uint64_t earliest_desc(const Driven& op) {
    switch (op.type) {
        case TraceOpType::TMMA:   return op.start - 1;
        case TraceOpType::TMEMLD: return op.completion;
        default:                  return op.completion - kMaxResidual;
    }
}

struct Expect {
    struct Beat {
        uint32_t row = 0;
        bool half = false;
        bool last = false;
    };
    struct Write {
        uint32_t row = 0;
        bool zero = false;
    };
    std::map<uint64_t, Beat> acc;
    std::map<uint64_t, Write> ovw;
    std::set<uint64_t> done;
};

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    // --mutate=no-move-shift is this replay's own gate and is not one of the
    // shared perturbations, so it is stripped before the common parser sees it.
    bool drop_move_shift = false;
    std::vector<char*> forwarded;
    forwarded.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mutate=no-move-shift") == 0) {
            drop_move_shift = true;
            continue;
        }
        forwarded.push_back(argv[i]);
    }

    ReplayOptions options;
    BoundaryTrace trace;
    std::vector<ReplayOp> ops;
    try {
        options = parse_replay_options(
            static_cast<int>(forwarded.size()), forwarded.data(),
            "replay_tensor_drain: rebuilds a captured TENSOR workload trace's "
            "descriptor stream, drives it into rtl/core/tensor_drain.sv, and "
            "requires the unit's accumulate drive, overwrite drive, completion "
            "stream and spec 4.3 parity status to reproduce the capture's own "
            "TMEM write and completion cycles exactly. Adds "
            "--mutate=no-move-shift, which removes the documented move "
            "write-present shim and must fail.");
        trace = parse_boundary_trace(options.trace_path);
        ops = build_replay_ops(trace, options.seed, options.max_records);
    } catch (const std::exception& error) {
        std::cerr << "replay_tensor_drain: " << error.what() << "\n";
        return 2;
    }

    if (drop_move_shift) g_move_write_present_shift = 0;

    if (ops.empty()) {
        std::cerr << "replay_tensor_drain: this trace slice resolves no "
                     "completed op, so there is nothing to drive into the unit\n";
        return 2;
    }
    if (trace.config.array_dim != DIM ||
        trace.config.rmw_pipeline_depth != kAccWritePipe) {
        std::cerr << "replay_tensor_drain: the capture's geometry does not fit "
                     "the built DUT\n";
        return 2;
    }

    // ---- ops, with the start and completion cycles the capture states -------
    std::vector<Driven> driven;
    driven.reserve(ops.size());
    for (const ReplayOp& op : ops) {
        if (op.effective_row >= ROW_LIMIT) {
            std::cerr << "replay_tensor_drain: an op carries a row wider than "
                         "the RTL record\n";
            return 2;
        }
        Driven entry;
        entry.type = op.type;
        entry.warp = op.warp;
        entry.row = op.effective_row;
        entry.hi = op.tmma_hi;
        // A TMMA's start is its weight-stream start; a move's is its single
        // execute cycle, one before the row write the timing model's uniform
        // completion rule puts its completion on.
        entry.start = op.type == TraceOpType::TMMA ? op.weight_start
                                                   : op.completion_cycle - 1;
        entry.completion = op.completion_cycle;
        driven.push_back(entry);
    }

    // ---- the descriptor stream, per tensor_seq's handoff rules --------------
    //
    //   TMMA    P = S - 1
    //   TMEMLD  P = S + 1 = C          (always the zero-lead bypass path)
    //   TMEMZ   P = C - r, r in [0, TENSOR_RD_LEAD]
    //
    // r is not recorded, so it is CHOSEN: the preference order rotates per op so
    // that both the queued path and the bypass path are exercised, and a choice
    // is only taken when it keeps the stream strictly increasing and leaves the
    // successor's descriptor room.
    std::array<unsigned, 3> preference{2u, 1u, 0u};
    uint64_t residual_census[3] = {0, 0, 0};
    uint64_t bypass_moves = 0;
    {
        bool have_prev = false;
        uint64_t prev_desc = 0;
        for (size_t i = 0; i < driven.size(); ++i) {
            Driven& op = driven[i];
            if (op.type == TraceOpType::TMMA) {
                if (op.start == 0) {
                    std::cerr << "replay_tensor_drain: a tile starts at cycle 0, "
                                 "so its descriptor precedes the trace\n";
                    return 2;
                }
                op.desc = op.start - 1;
                op.residual = 0;
                op.consumed = op.desc + kTileQueueHold;
            } else if (op.type == TraceOpType::TMEMLD) {
                op.desc = op.completion;
                op.residual = 0;
                op.consumed = op.completion;
                ++bypass_moves;
            } else {
                const bool have_next = i + 1 < driven.size();
                const uint64_t next_floor =
                    have_next ? earliest_desc(driven[i + 1]) : ~0ull;
                unsigned chosen = 2;
                bool found = false;
                for (unsigned k = 0; k < preference.size(); ++k) {
                    const unsigned r = preference[(i + k) % preference.size()];
                    if (op.completion < r) continue;
                    const uint64_t candidate = op.completion - r;
                    if (have_prev && candidate <= prev_desc) continue;
                    if (have_next && candidate >= next_floor) continue;
                    chosen = r;
                    found = true;
                    break;
                }
                if (!found) {
                    std::cerr << "replay_tensor_drain: op " << i
                              << " (TMEMZ completing at " << op.completion
                              << ") has no residual commit lead that keeps the "
                                 "descriptor stream in start order -- the "
                                 "capture's schedule is not one tensor_seq's "
                                 "descriptor handoff can express\n";
                    return 2;
                }
                op.residual = chosen;
                op.desc = op.completion - chosen;
                op.consumed = op.completion;
                ++residual_census[chosen];
                if (chosen == 0) ++bypass_moves;
            }
            if (have_prev && op.desc <= prev_desc) {
                std::cerr << "replay_tensor_drain: op " << i
                          << " wants descriptor cycle " << op.desc
                          << ", not past its predecessor's " << prev_desc
                          << " -- the descriptor stream carries at most one per "
                             "cycle, in start order\n";
                return 2;
            }
            prev_desc = op.desc;
            have_prev = true;
        }
    }

    // The single cursor serves the tile and the move consumption points only
    // because they never coincide: at a move's completion cycle every older
    // descriptor must already have left the queue, or the overwrite port would
    // be driven from a stale head.
    for (size_t i = 0; i < driven.size(); ++i) {
        if (driven[i].type == TraceOpType::TMMA) continue;
        for (size_t j = 0; j < i; ++j) {
            if (driven[j].consumed < driven[i].completion) continue;
            std::cerr << "replay_tensor_drain: the move completing at "
                      << driven[i].completion
                      << " is behind a descriptor still queued there (op " << j
                      << ", consumed at " << driven[j].consumed << ")\n";
            return 2;
        }
    }

    const uint64_t first_desc = driven.front().desc;
    if (first_desc < trace.anchor_logical) {
        std::cerr << "replay_tensor_drain: the first descriptor rides cycle "
                  << first_desc << ", before the trace anchor "
                  << trace.anchor_logical << " -- the capture begins mid-op\n";
        return 2;
    }

    // ---- expectations, from the capture's own records -----------------------
    Expect expect;
    {
        size_t write_index = 0;
        size_t ovw_index = 0;
        for (const ReplayOp& op : ops) {
            if (op.type == TraceOpType::TMMA) {
                for (const TmemWriteRecord& write : op.writes) {
                    // The capture's cycle is the PRESENTED write; the drive this
                    // unit owns is the accumulate port's c0, R cycles earlier.
                    if (write.cycle < kAccWritePipe) {
                        std::cerr << "replay_tensor_drain: a TMEM write is "
                                     "recorded before its own accumulate drive "
                                     "could have been presented\n";
                        return 2;
                    }
                    // ... plus divergence D3 (tensor_array.sv, "THE BEAT-BUS
                    // INPUT REGISTER"): the drain's walk is pinned to the
                    // array's exit schedule, so one more cycle of in-array
                    // latency moves every accumulate drive with it. FLAT here,
                    // because this replay drives the descriptor stream at the
                    // capture's own cycles -- nothing chains. The cluster-scope
                    // rule is different (replay_schedule.h).
                    const uint64_t drive =
                        write.cycle - kAccWritePipe + kArrayInStage;
                    Expect::Beat beat;
                    beat.row = write.row;
                    beat.half = write.half;
                    beat.last = write.last;
                    if (!expect.acc.emplace(drive, beat).second) {
                        std::cerr << "replay_tensor_drain: two accumulate drives "
                                     "want cycle " << drive << "\n";
                        return 2;
                    }
                    ++write_index;
                }
                // A tile's completion fires with its last presented write, so
                // it carries D3 and nothing else -- the move shim is the
                // overwrite path's alone.
                expect.done.insert(op.completion_cycle + kArrayInStage);
            } else {
                const TmemOvwRecord& record = trace.tmem_ovws[ovw_index++];
                // THE SHIM. The write presents at the capture's cycle plus the
                // documented +1; the DRIVE this unit owns is one cycle before
                // the presented write, through tensor_mem's depth-1 overwrite
                // port.
                const uint64_t presented =
                    record.cycle + g_move_write_present_shift;
                const uint64_t drive = presented - 1;
                Expect::Write write;
                write.row = record.row;
                write.zero = op.type == TraceOpType::TMEMZ;
                if (!expect.ovw.emplace(drive, write).second) {
                    std::cerr << "replay_tensor_drain: two overwrite drives want "
                                 "cycle " << drive << "\n";
                    return 2;
                }
                // ... and the completion fires with the presented write.
                expect.done.insert(record.cycle + g_move_write_present_shift);
            }
        }
        (void)write_index;
    }

    // The spec 4.3 status, derived from the same accumulate window: the status
    // published during T describes the accumulate read of T + 2. Captured rows
    // are all inside the 12-bit port (build_replay_ops refuses any that are
    // not), so the drive's own low bit is the true sweep parity here.
    std::map<uint64_t, bool> expect_parity;
    for (const auto& beat : expect.acc) {
        if (beat.first < kParityLookahead) continue;
        expect_parity[beat.first - kParityLookahead] = (beat.second.row & 1u) != 0;
    }

    // ---- the mutation gate --------------------------------------------------
    //
    // Applied to the DRIVE side only, after the expectations are fixed, so a
    // correct DUT must report a divergence. (--mutate=no-move-shift is the
    // exception by design: it perturbs the EXPECTATION, because what it tests is
    // that the documented divergence is real.)
    if (options.mutation == Mutation::OPERAND_BIT) {
        // One bit of the first op's driven row. It reaches either the
        // accumulate drive or the overwrite drive, both of which are compared.
        driven[0].row ^= 1u;
    } else if (options.mutation == Mutation::BEAT_SHIFT) {
        // The first tile's descriptor rides one cycle late, so its whole
        // accumulate run, its completion and its parity status move against the
        // capture.
        bool shifted = false;
        for (Driven& op : driven) {
            if (op.type != TraceOpType::TMMA) continue;
            op.desc += 1;
            shifted = true;
            break;
        }
        if (!shifted) {
            std::cerr << "replay_tensor_drain: --mutate=beat-shift found no "
                         "tile whose descriptor it could delay\n";
            return 2;
        }
    }

    // ---- the descriptor stream as a cycle map -------------------------------
    struct Pulse {
        bool valid = false;
        uint32_t op = 0;
        uint32_t row = 0;
        bool hi = false;
        bool done = false;
    };
    std::map<uint64_t, Pulse> stream;
    for (const Driven& op : driven) {
        Pulse& pulse = stream[op.desc];
        pulse.valid = true;
        pulse.op = op_code(op.type);
        pulse.row = op.row;
        pulse.hi = op.hi;
        if (op.type != TraceOpType::TMMA) {
            stream[op.completion].done = true;
        }
    }

    // ---- run ----------------------------------------------------------------
    ReplayTimeBase real_timebase(trace.anchor_real, trace.anchor_logical,
                                 trace.stalls);
    uint64_t last_logical = 0;
    for (const auto& beat : expect.acc) last_logical = std::max(last_logical, beat.first);
    for (uint64_t cycle : expect.done) last_logical = std::max(last_logical, cycle);
    last_logical += 8;
    const uint64_t real_end = real_timebase.real_end_for(last_logical);

    const auto shim_line = [&]() {
        std::cout << "SHIM tensor_drain move_write_present_shift="
                  << g_move_write_present_shift
                  << " (tensor_drain.sv header: a move's TMEM write is presented"
                     " at C+1 and its completion fires there, where the timing"
                     " model puts both at C)"
                  << " tmemz_residual_lead_2=" << residual_census[2]
                  << " tmemz_residual_lead_1=" << residual_census[1]
                  << " tmemz_residual_lead_0=" << residual_census[0]
                  << " bypass_moves=" << bypass_moves << "\n";
    };

    Vtensor_drain dut;
    dut.rst_n = 0;
    dut.stall = 0;
    dut.desc_valid_q = 0;
    dut.desc_op_q = 0;
    dut.desc_row_q = 0;
    dut.desc_hi_q = 0;
    dut.desc_done_q = 0;
    for (int i = 0; i < 2; i++) {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }
    dut.rst_n = 1;

    uint64_t logical = trace.anchor_logical;
    uint64_t real = trace.anchor_real;
    uint64_t beats = 0;
    uint64_t writes = 0;
    uint64_t dones = 0;
    uint64_t status_cycles = 0;

    // The registered group as it stood after the PREVIOUS edge, which is what it
    // carries during this cycle and what a frozen cycle must leave alone.
    bool held_acc_valid = false;
    uint32_t held_acc_row = 0;
    bool held_acc_half = false;
    bool held_acc_last = false;
    bool held_done = false;
    bool held_status = false;
    bool held_parity = false;

    for (; real < real_end; real++) {
        const bool freeze = real_timebase.frozen(real);

        const auto pulse = stream.find(logical);
        if (pulse != stream.end()) {
            dut.desc_valid_q = pulse->second.valid ? 1 : 0;
            dut.desc_op_q = static_cast<uint8_t>(pulse->second.op);
            dut.desc_row_q = static_cast<uint16_t>(pulse->second.row);
            dut.desc_hi_q = pulse->second.hi ? 1 : 0;
            dut.desc_done_q = pulse->second.done ? 1 : 0;
        } else {
            dut.desc_valid_q = 0;
            dut.desc_op_q = 0;
            dut.desc_row_q = 0;
            dut.desc_hi_q = 0;
            dut.desc_done_q = 0;
        }
        dut.stall = freeze ? 1 : 0;

        dut.clk = 0;
        dut.eval();

        const bool acc_valid = dut.acc_valid_q != 0;
        const uint32_t acc_row = static_cast<uint32_t>(dut.acc_row_q);
        const bool acc_half = dut.acc_half_q != 0;
        const bool acc_last = dut.acc_last_q != 0;
        const bool done = dut.head_done_q != 0;
        const bool status = dut.drain_parity_valid_q != 0;
        const bool parity = dut.drain_parity_q != 0;
        const bool ovw_valid = dut.ovw_valid_q != 0;
        const uint32_t ovw_row = static_cast<uint32_t>(dut.ovw_row_q);
        const bool ovw_zero = dut.ovw_zero_q != 0;

        // The registered group may not move before the edge: the descriptor
        // stream is REGISTERED forward and `stall` is COMBINATIONAL backward.
        if (acc_valid != held_acc_valid || done != held_done ||
            status != held_status ||
            (acc_valid && (acc_row != held_acc_row || acc_half != held_acc_half ||
                           acc_last != held_acc_last)) ||
            (status && parity != held_parity)) {
            shim_line();
            return report_divergence(
                {real, logical, "a registered output moved before the edge",
                 "held", "changed"});
        }

        if (freeze) {
            dut.clk = 1;
            dut.eval();
            if ((dut.acc_valid_q != 0) != held_acc_valid ||
                (dut.head_done_q != 0) != held_done ||
                (dut.drain_parity_valid_q != 0) != held_status) {
                shim_line();
                return report_divergence(
                    {real, logical, "a frozen cycle moved a registered output",
                     "held", "changed"});
            }
            continue;
        }

        // ---- the accumulate drive, against the capture's write window -------
        {
            const auto want = expect.acc.find(logical);
            const bool want_beat = want != expect.acc.end();
            if (acc_valid != want_beat) {
                shim_line();
                return report_divergence({real, logical, "acc_valid_q",
                                          want_beat ? "1" : "0",
                                          acc_valid ? "1" : "0"});
            }
            if (want_beat) {
                if (acc_row != want->second.row || acc_half != want->second.half ||
                    acc_last != want->second.last) {
                    shim_line();
                    return report_divergence(
                        {real, logical, "accumulate drive (row/half/last)",
                         std::to_string(want->second.row) + "/" +
                             std::to_string(want->second.half ? 1 : 0) + "/" +
                             std::to_string(want->second.last ? 1 : 0),
                         std::to_string(acc_row) + "/" +
                             std::to_string(acc_half ? 1 : 0) + "/" +
                             std::to_string(acc_last ? 1 : 0)});
                }
                beats++;
            }
        }

        // ---- the overwrite drive, at the capture's cycle plus the shim ------
        {
            const auto want = expect.ovw.find(logical);
            const bool want_write = want != expect.ovw.end();
            if (ovw_valid != want_write) {
                shim_line();
                return report_divergence({real, logical, "ovw_valid_q",
                                          want_write ? "1" : "0",
                                          ovw_valid ? "1" : "0"});
            }
            if (want_write) {
                if (ovw_row != want->second.row ||
                    ovw_zero != want->second.zero) {
                    shim_line();
                    return report_divergence(
                        {real, logical, "overwrite drive (row/zero)",
                         std::to_string(want->second.row) + "/" +
                             std::to_string(want->second.zero ? 1 : 0),
                         std::to_string(ovw_row) + "/" +
                             std::to_string(ovw_zero ? 1 : 0)});
                }
                writes++;
            }
        }

        // ---- the completion stream ------------------------------------------
        {
            const bool want_done = expect.done.count(logical) != 0;
            if (done != want_done) {
                shim_line();
                return report_divergence({real, logical, "head_done_q",
                                          want_done ? "1" : "0",
                                          done ? "1" : "0"});
            }
            if (want_done) dones++;
        }

        // ---- the spec 4.3 parity status --------------------------------------
        {
            const auto want = expect_parity.find(logical);
            const bool want_status = want != expect_parity.end();
            if (status != want_status) {
                shim_line();
                return report_divergence({real, logical, "drain_parity_valid_q",
                                          want_status ? "1" : "0",
                                          status ? "1" : "0"});
            }
            if (want_status) {
                if (parity != want->second) {
                    shim_line();
                    return report_divergence(
                        {real, logical, "drain_parity_q",
                         want->second ? "1" : "0", parity ? "1" : "0"});
                }
                status_cycles++;
            }
        }

        dut.clk = 1;
        dut.eval();
        held_acc_valid = dut.acc_valid_q != 0;
        held_acc_row = static_cast<uint32_t>(dut.acc_row_q);
        held_acc_half = dut.acc_half_q != 0;
        held_acc_last = dut.acc_last_q != 0;
        held_done = dut.head_done_q != 0;
        held_status = dut.drain_parity_valid_q != 0;
        held_parity = dut.drain_parity_q != 0;
        logical++;
    }

    shim_line();

    // A run that ended early would otherwise report a clean pass over a prefix.
    if (beats != expect.acc.size() || writes != expect.ovw.size() ||
        dones != expect.done.size() || status_cycles != expect_parity.size()) {
        return report_divergence(
            {real, logical,
             "event counts (beats/overwrites/completions/status cycles)",
             std::to_string(expect.acc.size()) + "/" +
                 std::to_string(expect.ovw.size()) + "/" +
                 std::to_string(expect.done.size()) + "/" +
                 std::to_string(expect_parity.size()),
             std::to_string(beats) + "/" + std::to_string(writes) + "/" +
                 std::to_string(dones) + "/" + std::to_string(status_cycles)});
    }

    std::cout << "REPLAY tensor_drain PASS trace=" << options.trace_path
              << " ops=" << driven.size() << " accumulate_beats=" << beats
              << " overwrite_drives=" << writes << " completions=" << dones
              << " parity_status_cycles=" << status_cycles
              << " stalls=" << trace.stalls.size() << "\n";
    return 0;
}
