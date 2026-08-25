// replay_tensor_mem — L2 workload trace replay for rtl/core/tensor_mem.sv.
//
// DUT boundary driven:   the ACCUMULATE ENTRY (acc_valid_q / acc_row_q /
//                        acc_half_q / acc_last_q / acc_data_q), the OVERWRITE
//                        PORT (ovw_valid_q / ovw_row_q / ovw_data_q), the
//                        TMEMRD REQUEST port (rd_valid_q / rd_row_q, used by
//                        the end-of-trace readback only), and stall.
// DUT boundary observed:  acc_commit_valid_q / acc_commit_last_q,
//                        ovw_commit_valid_q, rd_stall, and rd_data_valid_q /
//                        rd_data_q during the readback.
//
// The capture reports TMEM writes at the cycle they are PRESENTED, which is
// the RMW pipe's EXIT. The unit's entry is rmw_pipeline_depth accepted cycles
// earlier (tensor_mem.sv's port contract: a beat accepted at L presents its
// write, and fires its completion pulse, at L+TMEM_RMW_PIPE), so a TMEM_WRITE
// at cycle t is driven as a beat at cycle t - rmw_pipeline_depth. The
// overwrite port is depth 1 by the same contract, so a TMEM_OVW at cycle t is
// driven at t - 1.
//
// Values come from the oracles, never from the trace: an accumulate beat
// carries the RAW product row execute_tmma_tile() computes from the seeded
// operand tiles, and a TMEMLD's overwrite carries the 32 seeded words at its
// burst base. The same stream is applied to a FunctionalTensorMemory, which
// the end-of-trace readback drain compares every touched row against through
// the DUT's own TMEMRD port.
#include "Vtensor_mem.h"
#include "verilated.h"

#include "boundary_trace.h"
#include "replay_schedule.h"
#include "replay_support.h"
#include "stall_pin.h"

#include "gpu_sim/functional/tensor_memory.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <vector>

// tensor_mem takes the §4.7 freeze as two replicas of one level, one per
// half of its state; every replica carries the same level and both must be
// driven.
template <>
struct rtl_replay::StallReplicas<Vtensor_mem> {
    static constexpr int kBits = rtl_replay::kTensorMemStallReplicas;
};

namespace {

using namespace rtl_replay;

// Mirrors tensor_pkg::TMEM_ROWS / TMEM_COLS.
constexpr uint32_t TMEM_ROWS = 512;
constexpr int COLS = static_cast<int>(gpu_sim::TMEM_BANKS);
constexpr int HALF = COLS / 2;
constexpr int RD_LATENCY = 2;

using Row32 = std::array<uint32_t, gpu_sim::TMEM_BANKS>;
using Half16 = std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM>;

struct BeatIn {
    bool acc_valid = false;
    uint32_t acc_row = 0;
    bool acc_half = false;
    bool acc_last = false;
    Half16 acc_data{};

    bool ovw_valid = false;
    uint32_t ovw_row = 0;
    Row32 ovw_data{};
};

struct CommitOut {
    bool acc = false;
    bool acc_last = false;
    bool ovw = false;
};

// One reference-model event, ordered by the cycle its write is presented.
struct RefEvent {
    uint64_t cycle = 0;
    bool overwrite = false;
    uint32_t row = 0;
    bool half = false;
    Half16 acc_data{};
    Row32 ovw_data{};
};

struct Dut {
    Vtensor_mem core;

    void drive(const BeatIn& in) {
        core.acc_valid_q = in.acc_valid ? 1 : 0;
        core.acc_row_q = static_cast<uint16_t>(in.acc_row & 0xFFFu);
        core.acc_half_q = in.acc_half ? 1 : 0;
        core.acc_last_q = in.acc_last ? 1 : 0;
        for (int j = 0; j < HALF; j++) {
            core.acc_data_q[j] = static_cast<uint32_t>(in.acc_data[j]);
        }
        core.ovw_valid_q = in.ovw_valid ? 1 : 0;
        core.ovw_row_q = static_cast<uint16_t>(in.ovw_row & 0xFFFu);
        for (int c = 0; c < COLS; c++) {
            core.ovw_data_q[c] = in.ovw_data[c];
        }
    }

    void tick() {
        core.clk = 0;
        core.eval();
        core.clk = 1;
        core.eval();
    }
};

std::string hex_row(const Row32& row) {
    std::ostringstream out;
    out << std::hex;
    for (int c = 0; c < COLS; c++) {
        out << (c == 0 ? "" : ",") << row[c];
    }
    return out.str();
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
            "replay_tensor_mem: drives a captured TENSOR workload trace into "
            "rtl/core/tensor_mem.sv and compares commits, timing, and the final "
            "memory image.");
        trace = parse_boundary_trace(options.trace_path);
        ops = build_replay_ops(trace, options.seed, options.max_records);
    } catch (const std::exception& error) {
        std::cerr << "replay_tensor_mem: " << error.what() << "\n";
        return 2;
    }

    const TraceConfig& config = trace.config;
    if (config.array_dim != gpu_sim::TENSOR_ARRAY_DIM) {
        std::cerr << "replay_tensor_mem: trace array_dim=" << config.array_dim
                  << " does not match the built DUT\n";
        return 2;
    }
    const uint64_t rmw = config.rmw_pipeline_depth;

    // ---- stimulus, expectations, and the reference event stream -----------
    std::map<uint64_t, BeatIn> inputs;
    std::map<uint64_t, CommitOut> expected;
    std::vector<RefEvent> ref_events;
    std::set<uint32_t> touched_rows;
    // Cycle of the first and of the last surviving accumulate ENTRY, for the
    // mutation gate below.
    uint64_t first_acc_entry = 0;
    bool have_first_acc = false;

    for (const ReplayOp& op : ops) {
        if (op.type == TraceOpType::TMMA) {
            for (size_t k = 0; k < op.writes.size(); k++) {
                const TmemWriteRecord& write = op.writes[k];
                if (write.cycle < rmw + trace.anchor_logical) {
                    std::cerr << "replay_tensor_mem: an accumulate beat would "
                                 "enter before the trace anchor -- the capture "
                                 "begins mid-op\n";
                    return 2;
                }
                const uint64_t entry = write.cycle - rmw;
                BeatIn& beat = inputs[entry];
                beat.acc_valid = true;
                beat.acc_row = write.row;
                beat.acc_half = write.half;
                beat.acc_last = write.last;
                beat.acc_data = op.product[k];
                if (!have_first_acc) {
                    first_acc_entry = entry;
                    have_first_acc = true;
                }

                CommitOut& commit = expected[write.cycle];
                commit.acc = true;
                commit.acc_last = write.last;

                RefEvent event;
                event.cycle = write.cycle;
                event.row = write.row;
                event.half = write.half;
                event.acc_data = op.product[k];
                ref_events.push_back(event);
                touched_rows.insert(write.row);
            }
        } else {
            if (op.completion_cycle < 1 + trace.anchor_logical) {
                std::cerr << "replay_tensor_mem: an overwrite would enter "
                             "before the trace anchor\n";
                return 2;
            }
            BeatIn& beat = inputs[op.completion_cycle - 1];
            beat.ovw_valid = true;
            beat.ovw_row = op.ovw_row;
            beat.ovw_data = op.ovw_data;

            expected[op.completion_cycle].ovw = true;

            RefEvent event;
            event.cycle = op.completion_cycle;
            event.overwrite = true;
            event.row = op.ovw_row;
            event.ovw_data = op.ovw_data;
            ref_events.push_back(event);
            touched_rows.insert(op.ovw_row);
        }
    }

    std::stable_sort(ref_events.begin(), ref_events.end(),
                     [](const RefEvent& a, const RefEvent& b) {
                         return a.cycle < b.cycle;
                     });

    // A trace slice with no presented write would report a clean pass having
    // checked nothing -- the one result a comparison harness must never
    // produce.
    if (ref_events.empty()) {
        std::cerr << "replay_tensor_mem: this trace slice presents no TMEM "
                     "write, so there is nothing to drive into the unit\n";
        return 2;
    }

    // ---- the mutation gate -------------------------------------------------
    //
    // Applied to the DRIVE side only, after the expectations are fixed, so a
    // correct DUT must report a divergence.
    if (options.mutation == Mutation::BEAT_SHIFT) {
        if (!have_first_acc) {
            std::cerr << "replay_tensor_mem: --mutate=beat-shift needs at "
                         "least one accumulate beat in the trace\n";
            return 2;
        }
        // One cycle of accumulate-beat skew, values untouched: its commit
        // pulse must land one cycle off the capture's write-present record.
        BeatIn& from = inputs[first_acc_entry];
        BeatIn& to = inputs[first_acc_entry + 1];
        to.acc_valid = from.acc_valid;
        to.acc_row = from.acc_row;
        to.acc_half = from.acc_half;
        to.acc_last = from.acc_last;
        to.acc_data = from.acc_data;
        from.acc_valid = false;
    } else if (options.mutation == Mutation::OPERAND_BIT) {
        // Accumulate DATA is observable at this boundary only through the
        // final memory image -- the write port is internal. So a value
        // perturbation has to land on a row that SURVIVES to the readback
        // drain: an in-range row with no later overwrite. Corrupting the
        // first beat instead would be silently masked whenever a TMEMZ later
        // reclaims that row, which is the common shape in the attention and
        // GPT-2 captures.
        std::vector<uint64_t> last_overwrite_of_row(1u << 12, 0);
        for (const RefEvent& event : ref_events) {
            if (event.overwrite) {
                last_overwrite_of_row[event.row] = event.cycle;
            }
        }
        bool mutated = false;
        for (auto it = ref_events.rbegin(); it != ref_events.rend(); ++it) {
            if (it->overwrite || it->row >= TMEM_ROWS) {
                continue;
            }
            if (last_overwrite_of_row[it->row] > it->cycle) {
                continue;
            }
            inputs[it->cycle - rmw].acc_data[0] ^= 1;
            mutated = true;
            break;
        }
        if (!mutated) {
            std::cerr << "replay_tensor_mem: --mutate=operand-bit needs an "
                         "in-range accumulate row that is not overwritten "
                         "afterwards; this trace has none\n";
            return 2;
        }
    }
    gpu_sim::FunctionalTensorMemory reference(TMEM_ROWS);
    for (const RefEvent& event : ref_events) {
        if (event.overwrite) {
            reference.load_row(event.row, event.ovw_data);
        } else {
            reference.accumulate_half(event.row, event.half,
                                      event.acc_data.data());
        }
    }

    // ---- run ---------------------------------------------------------------
    ReplayTimeBase timebase(trace.anchor_real, trace.anchor_logical,
                            trace.stalls);
    const uint64_t last_logical = last_logical_cycle(ops, 4);
    const uint64_t real_end = timebase.real_end_for(last_logical);

    Dut dut;
    dut.core.rst_n = 0;
    rtl_replay::drive_stall(dut.core, false);
    dut.core.rd_valid_q = 0;
    dut.core.rd_row_q = 0;
    dut.core.zero_start = 0;
    dut.drive(BeatIn{});
    dut.tick();
    dut.tick();
    dut.core.rst_n = 1;

    uint64_t logical = trace.anchor_logical;
    uint64_t real = trace.anchor_real;
    CommitOut held;

    for (; real < real_end; real++) {
        const bool freeze = timebase.frozen(real);
        const auto beat = inputs.find(logical);
        dut.drive(beat != inputs.end() ? beat->second : BeatIn{});
        rtl_replay::drive_stall(dut.core, freeze);

        dut.core.clk = 0;
        dut.core.eval();
        // rd_stall is combinational and must never fire: this replay presents
        // no TMEMRD request until the drain, when no accumulate traffic remains.
        if (dut.core.rd_stall != 0) {
            return report_divergence({real, logical, "rd_stall", "0", "1"});
        }
        dut.core.clk = 1;
        dut.core.eval();

        const CommitOut now{dut.core.acc_commit_valid_q != 0,
                            dut.core.acc_commit_last_q != 0,
                            dut.core.ovw_commit_valid_q != 0};

        if (freeze) {
            if (now.acc != held.acc || now.ovw != held.ovw ||
                (now.acc && now.acc_last != held.acc_last)) {
                return report_divergence(
                    {real, logical, "commit pulses (frozen cycle must hold)",
                     "held", "changed"});
            }
            continue;
        }

        logical++;
        const auto want_it = expected.find(logical);
        const CommitOut want =
            want_it != expected.end() ? want_it->second : CommitOut{};
        if (now.acc != want.acc) {
            return report_divergence({real, logical, "acc_commit_valid_q",
                                      want.acc ? "1" : "0",
                                      now.acc ? "1" : "0"});
        }
        if (want.acc && now.acc_last != want.acc_last) {
            return report_divergence({real, logical, "acc_commit_last_q",
                                      want.acc_last ? "1" : "0",
                                      now.acc_last ? "1" : "0"});
        }
        if (now.ovw != want.ovw) {
            return report_divergence({real, logical, "ovw_commit_valid_q",
                                      want.ovw ? "1" : "0",
                                      now.ovw ? "1" : "0"});
        }
        held = now;
    }

    // ---- end-of-trace readback drain --------------------------------------
    // Quiesce first: the driver contract forbids a TMEMRD of a row with a
    // write still in flight, and an empty pipe makes that trivially true.
    dut.drive(BeatIn{});
    rtl_replay::drive_stall(dut.core, false);
    for (uint64_t i = 0; i < rmw + RD_LATENCY + 2; i++) {
        dut.tick();
        real++;
        logical++;
    }

    // A handful of never-written rows ride along as controls: the drain must
    // read them back as zero, which is what makes "every touched row matches"
    // a statement about the writes rather than about the readback path.
    std::vector<uint32_t> readback(touched_rows.begin(), touched_rows.end());
    for (uint32_t row : {0u, 1u, TMEM_ROWS / 2, TMEM_ROWS - 1}) {
        if (touched_rows.count(row) == 0) {
            readback.push_back(row);
        }
    }

    for (uint32_t row : readback) {
        BeatIn idle;
        dut.drive(idle);
        dut.core.rd_valid_q = 1;
        dut.core.rd_row_q = static_cast<uint16_t>(row & 0xFFFu);
        dut.core.clk = 0;
        dut.core.eval();
        if (dut.core.rd_stall != 0) {
            return report_divergence({real, logical, "rd_stall (quiesced drain)",
                                      "0", "1"});
        }
        dut.core.clk = 1;
        dut.core.eval();
        real++;
        logical++;

        // A grant at cycle L presents its data during cycle L+RD_LATENCY. The
        // tick above already advanced to L+1, so RD_LATENCY-1 more ticks land
        // exactly on the presenting cycle -- one further tick would step past
        // it and read a valid-low port.
        dut.core.rd_valid_q = 0;
        for (int i = 0; i < RD_LATENCY - 1; i++) {
            dut.tick();
            real++;
            logical++;
        }
        if (dut.core.rd_data_valid_q == 0) {
            return report_divergence(
                {real, logical, "rd_data_valid_q (row " + std::to_string(row) + ")",
                 "1", "0"});
        }
        Row32 got{};
        for (int c = 0; c < COLS; c++) {
            got[c] = dut.core.rd_data_q[c];
        }
        const Row32 want = reference.read_row(row);
        if (got != want) {
            return report_divergence(
                {real, logical, "tmem row " + std::to_string(row),
                 hex_row(want), hex_row(got)});
        }
    }

    std::cout << "REPLAY tensor_mem PASS trace=" << options.trace_path
              << " ops=" << ops.size() << " writes=" << ref_events.size()
              << " rows_checked=" << readback.size()
              << " stalls=" << trace.stalls.size() << "\n";
    return 0;
}
