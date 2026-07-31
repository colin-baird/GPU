// replay_tensor_cmd_fe — L2 workload trace replay for rtl/core/tensor_cmd_fe.sv.
//
// DUT boundary driven:   the DISPATCH port (disp_valid_q / disp_cmd_q) from the
//                        capture's OP_ACCEPT stream, the COMPLETION EVENT port
//                        (head_done_q) derived from its COMPLETION stream, the
//                        backward seq_take, and stall.
// DUT boundary observed: comp_valid / comp_warp / comp_op, compared against the
//                        capture's COMPLETION stream record for record, plus
//                        full_q as a standing legality invariant.
//
// COMPLETION TIMING. The capture timestamps a COMPLETION at the cycle the op's
// final TMEM write is PRESENTED (spec section 4.6.1's uniform completion rule;
// trace_and_perf_counters.md section 4.4 pins a TMMA's last=1 TMEM_WRITE and
// its COMPLETION to the same cycle). That is exactly the cycle
// tensor_cmd_fe.sv's header says head_done_q is high, and the decrement pulse
// is COMBINATIONAL off it — timing_discipline.md row 22's staged-backward
// shape, the sim's next_release_ — so `comp_valid` is presented DURING that
// same cycle. The comparison is therefore a direct equality with the capture's
// COMPLETION stream: at every recorded cycle C the pulse is asserted with that
// record's (warp, type), and on every other cycle it is not. No shift, no
// tolerance. A Reg-disciplined scoreboard consuming it reads the cleared
// counter from C+1, which is where the timing model's is (row 22: staged during
// the completion cycle, observed by the scheduler the next one).
//
// The pulse is also freeze-gated, so a frozen real cycle must present nothing
// even while the capture's completion cycle is the logical cycle being held.
//
// THE TAKE POLICY IS THE HARNESS'S. The capture records no seq_take -- the
// sequencer that will drive it is not built yet -- so this replay applies the
// fastest LEGAL policy: take whenever a sequencer view exists and the in-flight
// queue has room. That is the policy most favorable to the unit, which is what
// makes a failure meaningful: if the oldest op is not at the retire view by its
// captured completion cycle under the fastest legal handoff, no sequencer could
// have made that schedule either.
#include "Vtensor_cmd_fe.h"
#include "verilated.h"

#include "boundary_trace.h"
#include "replay_schedule.h"
#include "replay_support.h"

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace rtl_replay;

// Mirrors tensor_pkg's record field widths.
constexpr uint32_t WARP_MAX = 8;
constexpr uint32_t ROW_LIMIT = 1u << 12;
constexpr uint32_t ADDR_LIMIT = 1u << 15;

// One driven command record, packed to tensor_pkg::tensor_cmd_t's bit layout.
struct DrivenCmd {
    uint64_t packed = 0;
    uint32_t warp = 0;
    uint32_t op = 0;
};

uint32_t op_code(TraceOpType type) {
    switch (type) {
        case TraceOpType::TMEMLD: return 1;
        case TraceOpType::TMEMZ:  return 2;
        default:                  return 0;
    }
}

uint64_t pack_cmd(uint32_t op, uint32_t warp, uint32_t row, bool hi,
                  uint32_t a_base, uint32_t b_base) {
    return (static_cast<uint64_t>(op & 0x3u) << 46) |
           (static_cast<uint64_t>(warp & 0x7u) << 43) |
           (static_cast<uint64_t>(row & 0xFFFu) << 31) |
           (static_cast<uint64_t>(hi ? 1u : 0u) << 30) |
           (static_cast<uint64_t>(a_base & 0x7FFFu) << 15) |
           static_cast<uint64_t>(b_base & 0x7FFFu);
}

// The registered outputs this replay reads.
struct RegSample {
    bool seq_valid = false;
    bool inflight_full = false;
    bool head_valid = false;
    bool full = false;
    uint32_t size = 0;

    bool matches(const RegSample& o) const {
        return seq_valid == o.seq_valid && inflight_full == o.inflight_full &&
               head_valid == o.head_valid && full == o.full && size == o.size;
    }
};

// The combinational completion port, as presented during one cycle.
struct CompSample {
    bool valid = false;
    uint32_t warp = 0;
    uint32_t op = 0;
};

struct Dut {
    Vtensor_cmd_fe core;

    void drive(bool disp_valid, uint64_t cmd, bool take, bool done) {
        core.disp_valid_q = disp_valid ? 1 : 0;
        core.disp_cmd_q = cmd;
        core.seq_take = take ? 1 : 0;
        core.head_done_q = done ? 1 : 0;
    }

    RegSample sample() const {
        RegSample s;
        s.seq_valid = core.seq_valid_q != 0;
        s.inflight_full = core.inflight_full_q != 0;
        s.head_valid = core.head_valid_q != 0;
        s.full = core.full_q != 0;
        s.size = static_cast<uint32_t>(core.size_q);
        return s;
    }

    // comp_warp / comp_op carry no qualifier of their own — they are the
    // in-flight head's fields — so they are read only under the pulse.
    CompSample sample_completion() const {
        CompSample c;
        c.valid = core.comp_valid != 0;
        if (c.valid) {
            c.warp = static_cast<uint32_t>(core.comp_warp);
            c.op = static_cast<uint32_t>(core.comp_op);
        }
        return c;
    }
};

const char* op_name(uint32_t op) {
    switch (op) {
        case 0: return "TMMA";
        case 1: return "TMEMLD";
        case 2: return "TMEMZ";
        default: return "?";
    }
}

} // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    ReplayOptions options;
    BoundaryTrace trace;
    std::vector<ReplayOp> ops;
    try {
        options = parse_replay_options(
            argc, argv,
            "replay_tensor_cmd_fe: drives a captured TENSOR workload trace's "
            "OP_ACCEPT and COMPLETION streams into rtl/core/tensor_cmd_fe.sv "
            "and compares the unit's completion stream against the capture's, "
            "record for record.");
        trace = parse_boundary_trace(options.trace_path);
        ops = build_replay_ops(trace, options.seed, options.max_records);
    } catch (const std::exception& error) {
        std::cerr << "replay_tensor_cmd_fe: " << error.what() << "\n";
        return 2;
    }

    if (ops.empty()) {
        std::cerr << "replay_tensor_cmd_fe: this trace slice resolves no "
                     "completed op, so there is nothing to drive into the "
                     "unit\n";
        return 2;
    }
    if (ops.size() > trace.op_accepts.size()) {
        std::cerr << "replay_tensor_cmd_fe: more resolved ops than OP_ACCEPT "
                     "records\n";
        return 2;
    }

    // ---- stimulus and expectations ----------------------------------------
    //
    // The Nth OP_ACCEPT is the Nth COMPLETION (the FIFO-order pairing
    // build_replay_ops() already validated), so the accept CYCLE comes from the
    // OP_ACCEPT record and everything else from the resolved op. The two are
    // cross-checked rather than assumed to describe the same op.
    std::map<uint64_t, DrivenCmd> accept_at;   // logical cycle -> record
    std::map<uint64_t, size_t> done_at;        // logical cycle -> op index
    std::map<uint64_t, DrivenCmd> expect_comp; // logical cycle -> identity
    uint64_t first_accept_cycle = 0;

    for (size_t i = 0; i < ops.size(); i++) {
        const ReplayOp& op = ops[i];
        const OpAcceptRecord& accept = trace.op_accepts[i];
        if (accept.type != op.type || accept.warp != op.warp ||
            accept.effective_row != op.effective_row) {
            std::cerr << "replay_tensor_cmd_fe: OP_ACCEPT " << i
                      << " does not describe the op its COMPLETION resolved\n";
            return 2;
        }
        if (op.warp >= WARP_MAX || op.effective_row >= ROW_LIMIT ||
            op.a_base >= ADDR_LIMIT || op.b_base >= ADDR_LIMIT) {
            std::cerr << "replay_tensor_cmd_fe: OP_ACCEPT " << i
                      << " carries a field wider than the RTL record\n";
            return 2;
        }
        if (accept.cycle < trace.anchor_logical) {
            std::cerr << "replay_tensor_cmd_fe: an accept precedes the trace "
                         "anchor -- the capture begins mid-op\n";
            return 2;
        }
        if (accept.cycle >= op.completion_cycle) {
            std::cerr << "replay_tensor_cmd_fe: op " << i << " completes at or "
                         "before it is accepted\n";
            return 2;
        }

        DrivenCmd cmd;
        cmd.op = op_code(op.type);
        cmd.warp = op.warp;
        cmd.packed = pack_cmd(cmd.op, op.warp, op.effective_row, op.tmma_hi,
                              op.a_base, op.b_base);
        // The dispatch port presents at most one op per cycle, and completions
        // are serialized one per cycle through the head: a capture that says
        // otherwise contradicts the schema it was written to.
        if (!accept_at.emplace(accept.cycle, cmd).second) {
            std::cerr << "replay_tensor_cmd_fe: two OP_ACCEPT records share "
                         "cycle " << accept.cycle << "\n";
            return 2;
        }
        if (!done_at.emplace(op.completion_cycle, i).second) {
            std::cerr << "replay_tensor_cmd_fe: two COMPLETION records share "
                         "cycle " << op.completion_cycle << "\n";
            return 2;
        }
        expect_comp[op.completion_cycle] = cmd;
        if (i == 0) {
            first_accept_cycle = accept.cycle;
        }
    }

    // ---- the mutation gate -------------------------------------------------
    //
    // Applied to the DRIVE side only, after the expectations are fixed, so a
    // correct DUT must report a divergence.
    if (options.mutation == Mutation::OPERAND_BIT) {
        // One bit of one driven command record's warp field: a value error with
        // correct timing, which the completion port carries and nothing else
        // masks.
        accept_at[first_accept_cycle].packed ^= uint64_t{1} << 43;
    } else if (options.mutation == Mutation::BEAT_SHIFT) {
        // One cycle of completion-event skew, identities untouched: the pulse
        // must land one cycle off the capture's COMPLETION record. The op
        // chosen is the first whose next cycle is not already a completion
        // cycle, so the shift stays a shift rather than a merge.
        bool shifted = false;
        for (const auto& entry : done_at) {
            if (done_at.count(entry.first + 1) != 0) {
                continue;
            }
            const uint64_t cycle = entry.first;
            const size_t index = entry.second;
            done_at.erase(cycle);
            done_at[cycle + 1] = index;
            shifted = true;
            break;
        }
        if (!shifted) {
            std::cerr << "replay_tensor_cmd_fe: --mutate=beat-shift found no "
                         "completion cycle it could shift into a free cycle\n";
            return 2;
        }
    }

    // ---- run ---------------------------------------------------------------
    ReplayTimeBase timebase(trace.anchor_real, trace.anchor_logical,
                            trace.stalls);
    const uint64_t last_logical = last_logical_cycle(ops, 4);
    const uint64_t real_end = timebase.real_end_for(last_logical);

    Dut dut;
    dut.core.rst_n = 0;
    dut.core.stall = 0;
    dut.drive(false, 0, false, false);
    dut.core.clk = 0;
    dut.core.eval();
    for (int i = 0; i < 2; i++) {
        dut.core.clk = 0;
        dut.core.eval();
        dut.core.clk = 1;
        dut.core.eval();
    }
    dut.core.rst_n = 1;

    uint64_t logical = trace.anchor_logical;
    uint64_t real = trace.anchor_real;
    uint64_t completions_seen = 0;
    uint64_t takes = 0;
    RegSample last = dut.sample();

    for (; real < real_end; real++) {
        const bool freeze = timebase.frozen(real);

        const auto accept = accept_at.find(logical);
        const bool disp_valid = accept != accept_at.end();
        const uint64_t cmd = disp_valid ? accept->second.packed : 0;
        const bool done = done_at.count(logical) != 0;
        // The fastest legal handoff (see the header): take whenever the port
        // contract allows one.
        const bool take = last.seq_valid && !last.inflight_full;

        // Legality is the capture's to honor, not something to drive past. A
        // captured accept meeting full_q would mean the scheduler's section 4.3
        // occupancy gate admitted an op this queue had no room for.
        if (disp_valid && last.full) {
            return report_divergence({real, logical,
                                      "full_q (a captured accept met a full "
                                      "queue)", "0", "1"});
        }
        // A captured completion with no retire view means the op was not at the
        // head by its completion cycle even under the fastest legal handoff.
        if (done && !last.head_valid) {
            return report_divergence({real, logical,
                                      "head_valid_q (at a captured COMPLETION "
                                      "cycle)", "1", "0"});
        }

        dut.drive(disp_valid, cmd, take, done);
        dut.core.stall = freeze ? 1 : 0;

        dut.core.clk = 0;
        dut.core.eval();
        // Every REGISTERED output must hold: applying inputs may not move one
        // before the edge.
        if (!dut.sample().matches(last)) {
            return report_divergence(
                {real, logical, "registered output (moved before the edge)",
                 "held", "changed"});
        }

        // The completion port is COMBINATIONAL and presented DURING this cycle,
        // so it is read here, against the capture's own COMPLETION record for
        // this logical cycle. A frozen real cycle presents no decrement at all.
        const CompSample comp = dut.sample_completion();
        const auto want = expect_comp.find(logical);
        const bool want_comp = !freeze && want != expect_comp.end();
        if (comp.valid != want_comp) {
            return report_divergence({real, logical,
                                      freeze ? "comp_valid (frozen cycle)"
                                             : "comp_valid",
                                      want_comp ? "1" : "0",
                                      comp.valid ? "1" : "0"});
        }
        if (want_comp) {
            if (comp.warp != want->second.warp) {
                return report_divergence(
                    {real, logical, "comp_warp",
                     std::to_string(want->second.warp),
                     std::to_string(comp.warp)});
            }
            if (comp.op != want->second.op) {
                return report_divergence({real, logical, "comp_op",
                                          op_name(want->second.op),
                                          op_name(comp.op)});
            }
            completions_seen++;
        }

        dut.core.clk = 1;
        dut.core.eval();
        if (take && !freeze) {
            takes++;
        }

        const RegSample now = dut.sample();

        if (freeze) {
            if (!now.matches(last)) {
                return report_divergence(
                    {real, logical, "registered outputs (frozen cycle must "
                                    "hold)", "held", "changed"});
            }
            continue;
        }

        logical++;
        last = now;
    }

    // Every captured completion must have been observed, in the order the
    // capture recorded them: a run that ended early would otherwise report a
    // clean pass over a prefix.
    if (completions_seen != ops.size()) {
        return report_divergence({real, logical, "completion count",
                                  std::to_string(ops.size()),
                                  std::to_string(completions_seen)});
    }

    std::cout << "REPLAY tensor_cmd_fe PASS trace=" << options.trace_path
              << " ops=" << ops.size() << " completions=" << completions_seen
              << " takes=" << takes << " stalls=" << trace.stalls.size()
              << "\n";
    return 0;
}
