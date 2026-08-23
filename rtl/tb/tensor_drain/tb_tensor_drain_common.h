// Shared L1 scenario suite for rtl/core/tensor_drain.sv, templated on the
// Verilated model class so one suite runs against every parameterization — and
// against the deliberately broken copies in tb/tensor_drain/mutants/, which is
// what turns "the suite passes" into "the suite would have caught this".
//
// TWO REFERENCES, DELIBERATELY. Every cycle is compared against
// tensor_drain_model.h — the contract restated as an absolute-cycle event map
// rather than as the unit's lead pipe and sweep counter — and, on top of that,
// the schedule scenarios pin an EXPLICIT expected cycle set computed here from
// the module header's drive table and spec section 4.6.1's arithmetic alone:
// the accumulate beat at S + 37 + i, the S + 55 tile completion, the 16-cycle
// back-to-back cadence, the move write driven on the sequencer's completion
// cycle, and the two-cycles-ahead parity status of spec section 4.3. Nothing
// here is derived from the DUT's observed behavior or from the C++ timing
// model's internals.
//
// THE EXPECTATIONS ARE WHOLE-TRACE SETS, NOT SPOT CHECKS. A scenario states the
// complete cycle set on which each pulse may fire and the helper compares the
// entire run against it, so an EXTRA accumulate beat, an extra completion or an
// extra parity-status cycle fails exactly as loudly as a missing one. That is
// the negative space these claims live in: a latency claim proved only by "it
// eventually happened" would still pass against a unit that fired every cycle.
//
// SAMPLING. Each cycle applies its inputs and evaluates at the low clock phase.
// There:
//   - the REGISTERED group (the accumulate drive, head_done_q and the parity
//     status) is sampled and must not have moved since the previous edge — the
//     descriptor stream is REGISTERED forward and `stall` is COMBINATIONAL
//     backward, so this is the half that says they cannot reach a flop output
//     without an edge. The value read there is the one the group carries DURING
//     this cycle, which is what a schedule assertion is written in terms of;
//   - the COMBINATIONAL group (the overwrite drive) is sampled and compared,
//     because that phase IS the cycle it is presented during. ovw_valid_q is
//     desc_done_q wired through, so it is a function of this cycle's inputs.
//
// INTERFACE LEGALITY. A completion pulse with no move owed, two descriptors in
// one cycle, overlapping accumulate runs and a descriptor population past
// DESC_DEPTH are all undefined by the unit's header. The scheduler below refuses
// to emit any of them and the model throws on any that slipped through — a
// scenario that tries is a bug in the scenario and is reported as one.
#ifndef RTL_TB_TENSOR_DRAIN_TB_TENSOR_DRAIN_COMMON_H_
#define RTL_TB_TENSOR_DRAIN_TB_TENSOR_DRAIN_COMMON_H_

#include "catch.hpp"
#include "verilated.h"

#include "fifo_tb_common.h"
#include "tensor_drain_model.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace tensor_drain_tb {

using fifo_tb::Rng;
using fifo_tb::seed_from_env;
using fifo_tb::soak_scale;


// What a sweep must have REACHED for its pass to mean anything. A sweep that
// never walked a tile, never folded a sweep row, never bypassed a zero-lead
// move and never froze burned cycles without visiting the corners it exists for.
struct Coverage {
    uint64_t tmma_runs = 0;
    uint64_t tmemz_writes = 0;
    uint64_t tmemld_writes = 0;
    uint64_t bypass_moves = 0;      // a move whose descriptor rides its own C
    uint64_t abutting_runs = 0;     // a beat the cycle after another run's last
    uint64_t clamped_beats = 0;     // sweep row >= TMEM_ROWS (tensor_mem drops)
    uint64_t folded_beats = 0;      // sweep row > 0xFFF (this unit folds)
    uint64_t parity_seams = 0;      // two consecutive same-parity status cycles
    uint64_t adjacent_dones = 0;    // completions one cycle apart
    uint64_t frozen = 0;
};

// ---------------------------------------------------------------------------
// One observed logical cycle. The registered fields are the values the group
// carries DURING this cycle.
// ---------------------------------------------------------------------------
struct Obs {
    uint64_t cycle = 0;
    bool ovw_valid = false;
    uint32_t ovw_row = 0;
    bool ovw_zero = false;
    bool acc_valid = false;
    uint32_t acc_row = 0;
    bool acc_half = false;
    bool acc_last = false;
    bool head_done = false;
    bool parity_valid = false;
    bool parity = false;
};

// ---------------------------------------------------------------------------
// One DUT + its reference, checked every cycle
// ---------------------------------------------------------------------------
template <class Dut>
class Tb {
 public:
    explicit Tb(const Params& params) : p_(params), model_(params) { reset(); }

    const Params& params() const { return p_; }
    uint64_t cycles() const { return logical_; }
    const std::vector<Obs>& trace() const { return trace_; }
    const Model& model() const { return model_; }
    Coverage& coverage() { return cov_; }

    void reset() {
        dut_.rst_n = 0;
        dut_.stall = 0;
        drive(Inputs{});
        dut_.clk = 0;
        dut_.eval();
        raw_tick();
        raw_tick();
        dut_.rst_n = 1;
        model_.reset();
        stream_.clear();
        logical_ = 0;
        trace_.clear();
        cov_ = Coverage{};
        last_run_end_ = 0;
        have_run_end_ = false;
        last_done_ = 0;
        have_done_ = false;
        last_reg_ = sample_registered();
    }

    void schedule(const std::vector<ScheduledOp>& ops) {
        stream_ = descriptor_stream(ops);
    }

    // One clock. `stall` freezes. Returns what the unit presented DURING the
    // cycle (nothing is returned for a frozen cycle beyond the held values).
    Obs cycle(bool stall) {
        Inputs in;
        const auto pulse = stream_.find(logical_);
        if (pulse != stream_.end()) {
            in.desc_valid = pulse->second.valid;
            in.desc_op = pulse->second.op;
            in.desc_row = pulse->second.row;
            in.desc_hi = pulse->second.hi;
            in.desc_done = pulse->second.done;
        }

        const Comb want_comb = model_.comb(in);

        drive(in);
        dut_.stall = stall ? 1 : 0;
        dut_.clk = 0;
        dut_.eval();

        const RegSample reg_now = sample_registered();
        if (!(reg_now == last_reg_)) {
            std::ostringstream os;
            os << "cycle " << logical_
               << ": a registered output moved before the clock edge";
            FAIL(os.str());
        }

        Obs obs;
        obs.cycle = logical_;
        obs.ovw_valid = dut_.ovw_valid_q != 0;
        obs.ovw_row = static_cast<uint32_t>(dut_.ovw_row_q);
        obs.ovw_zero = dut_.ovw_zero_q != 0;
        obs.acc_valid = reg_now.acc_valid;
        obs.acc_row = reg_now.acc_row;
        obs.acc_half = reg_now.acc_half;
        obs.acc_last = reg_now.acc_last;
        obs.head_done = reg_now.head_done;
        obs.parity_valid = reg_now.parity_valid;
        obs.parity = reg_now.parity;

        compare_comb(obs, want_comb);

        model_.step(in, stall);
        dut_.clk = 1;
        dut_.eval();
        const RegSample after = sample_registered();

        if (stall) {
            if (!(after == last_reg_)) {
                std::ostringstream os;
                os << "cycle " << logical_
                   << ": a frozen cycle moved a registered output";
                FAIL(os.str());
            }
            cov_.frozen++;
        } else {
            compare_registered(after, model_.out());
        }
        last_reg_ = after;

        if (!stall) {
            record_coverage(obs, in);
            trace_.push_back(obs);
            logical_++;
        }
        return obs;
    }

    void run(uint64_t n) {
        for (uint64_t i = 0; i < n; i++) cycle(false);
    }

    void self_check() const { model_.self_check(); }

 private:
    struct RegSample {
        bool acc_valid = false;
        uint32_t acc_row = 0;
        bool acc_half = false;
        bool acc_last = false;
        bool head_done = false;
        bool parity_valid = false;
        bool parity = false;

        bool operator==(const RegSample& o) const {
            if (acc_valid != o.acc_valid || head_done != o.head_done ||
                parity_valid != o.parity_valid) {
                return false;
            }
            // The parity payload is qualified by its own valid, and the
            // accumulate payload registers carry no reset at all.
            if (parity_valid && parity != o.parity) return false;
            if (!acc_valid) return true;
            return acc_row == o.acc_row && acc_half == o.acc_half &&
                   acc_last == o.acc_last;
        }
    };

    void raw_tick() {
        dut_.clk = 0;
        dut_.eval();
        dut_.clk = 1;
        dut_.eval();
    }

    void drive(const Inputs& in) {
        dut_.desc_valid_q = in.desc_valid ? 1 : 0;
        dut_.desc_op_q = static_cast<uint8_t>(in.desc_op);
        dut_.desc_row_q = static_cast<uint16_t>(in.desc_row);
        dut_.desc_hi_q = in.desc_hi ? 1 : 0;
        dut_.desc_done_q = in.desc_done ? 1 : 0;
    }

    RegSample sample_registered() const {
        RegSample s;
        s.acc_valid = dut_.acc_valid_q != 0;
        s.acc_row = static_cast<uint32_t>(dut_.acc_row_q);
        s.acc_half = dut_.acc_half_q != 0;
        s.acc_last = dut_.acc_last_q != 0;
        s.head_done = dut_.head_done_q != 0;
        s.parity_valid = dut_.drain_parity_valid_q != 0;
        s.parity = dut_.drain_parity_q != 0;
        return s;
    }

    void compare_comb(const Obs& obs, const Comb& want) {
        std::ostringstream where;
        where << "cycle " << logical_ << " (overwrite drive)";
        INFO(where.str());
        REQUIRE(obs.ovw_valid == want.ovw_valid);
        if (want.ovw_valid) {
            REQUIRE(obs.ovw_row == want.ovw_row);
            REQUIRE(obs.ovw_zero == want.ovw_zero);
        }
    }

    void compare_registered(const RegSample& got, const RegOut& want) {
        std::ostringstream where;
        where << "cycle " << logical_ << " (registered group after the edge)";
        INFO(where.str());
        REQUIRE(got.acc_valid == want.acc_valid);
        REQUIRE(got.head_done == want.head_done);
        REQUIRE(got.parity_valid == want.parity_valid);
        if (want.parity_valid) REQUIRE(got.parity == want.parity);
        if (want.acc_valid) {
            REQUIRE(got.acc_row == want.acc_row);
            REQUIRE(got.acc_half == want.acc_half);
            REQUIRE(got.acc_last == want.acc_last);
        }
    }

    void record_coverage(const Obs& obs, const Inputs& in) {
        if (obs.acc_valid) {
            const auto event = model_.acc_events().find(logical_);
            if (event != model_.acc_events().end()) {
                if (event->second.sweep_row >= p_.tmem_rows) cov_.clamped_beats++;
                if (event->second.sweep_row > p_.row_mask()) cov_.folded_beats++;
            }
            if (have_run_end_ && last_run_end_ + 1 == logical_) {
                cov_.abutting_runs++;
            }
            if (obs.acc_last) {
                cov_.tmma_runs++;
                last_run_end_ = logical_;
                have_run_end_ = true;
            }
        }
        if (obs.ovw_valid) {
            if (obs.ovw_zero) cov_.tmemz_writes++;
            else cov_.tmemld_writes++;
            if (in.desc_valid && is_move(in.desc_op)) cov_.bypass_moves++;
        }
        if (obs.head_done) {
            if (have_done_ && last_done_ + 1 == logical_) cov_.adjacent_dones++;
            last_done_ = logical_;
            have_done_ = true;
        }
        if (obs.parity_valid && !trace_.empty()) {
            const Obs& prev = trace_.back();
            if (prev.cycle + 1 == logical_ && prev.parity_valid &&
                prev.parity == obs.parity) {
                cov_.parity_seams++;
            }
        }
    }

    Params p_;
    Model model_;
    Dut dut_;

    std::map<uint64_t, DescPulse> stream_;
    uint64_t logical_ = 0;
    std::vector<Obs> trace_;
    RegSample last_reg_;
    Coverage cov_;
    uint64_t last_run_end_ = 0;
    bool have_run_end_ = false;
    uint64_t last_done_ = 0;
    bool have_done_ = false;
};

// ---------------------------------------------------------------------------
// Whole-run expectation helpers
//
// Each compares the ENTIRE trace against a stated cycle set, so an extra pulse
// fails as loudly as a missing one.
// ---------------------------------------------------------------------------

// The accumulate drive spec section 4.6.1's schedule puts a tile's output rows
// on: output row i of a tile whose descriptor rides P is driven at
// P + acc_lead + i + TENSOR_ARRAY_LAT carrying the TRUE sweep row
// effective_row + i. acc_lead is the lead pipe's arm-to-walk cycle plus the
// lookahead registers that carry the walk to the port, and it is a constant of
// the drain schedule -- the unit trades depth between those two chains when the
// published lookahead moves, so this offset does not move with it.
struct AccExpect {
    struct Beat {
        uint32_t sweep = 0;
        bool half = false;
        bool last = false;
    };
    std::map<uint64_t, Beat> beats;

    void add_tile(const Params& p, uint64_t desc, uint32_t row, bool hi) {
        for (unsigned i = 0; i < p.dim; i++) {
            const uint64_t cycle = desc + p.acc_lead + i + p.array_lat;
            if (beats.count(cycle) != 0) {
                FAIL("two accumulate runs want cycle "
                     << cycle << " -- consecutive runs abut, they never overlap");
            }
            Beat beat;
            beat.sweep = row + i;  // spec 2.2: no re-wrap across the sweep
            beat.half = hi;
            beat.last = i + 1 == p.dim;
            beats[cycle] = beat;
        }
    }
};

template <class Dut>
void check_acc(const Tb<Dut>& tb, const AccExpect& expect) {
    const Params& p = tb.params();
    for (const Obs& obs : tb.trace()) {
        const auto want = expect.beats.find(obs.cycle);
        const bool want_beat = want != expect.beats.end();
        INFO("cycle " << obs.cycle << ": accumulate drive");
        REQUIRE(obs.acc_valid == want_beat);
        if (!want_beat) continue;
        // The 12-bit port drive FOLDS a sweep row past the port width onto
        // ROW_OOB, which tensor_mem's spec 7.1 clamp drops. Truncating it
        // instead would alias rows 4096.. onto LIVE rows 0..14.
        INFO("sweep row " << want->second.sweep);
        REQUIRE(obs.acc_row == p.fold(want->second.sweep));
        REQUIRE(obs.acc_half == want->second.half);
        REQUIRE(obs.acc_last == want->second.last);
    }
    for (const auto& beat : expect.beats) REQUIRE(beat.first < tb.cycles());
}

struct OvwExpect {
    struct Write {
        uint32_t row = 0;
        bool zero = false;
    };
    std::map<uint64_t, Write> writes;
};

template <class Dut>
void check_ovw(const Tb<Dut>& tb, const OvwExpect& expect) {
    for (const Obs& obs : tb.trace()) {
        const auto want = expect.writes.find(obs.cycle);
        const bool want_write = want != expect.writes.end();
        INFO("cycle " << obs.cycle << ": overwrite drive");
        REQUIRE(obs.ovw_valid == want_write);
        if (!want_write) continue;
        REQUIRE(obs.ovw_row == want->second.row);
        REQUIRE(obs.ovw_zero == want->second.zero);
    }
    for (const auto& write : expect.writes) REQUIRE(write.first < tb.cycles());
}

template <class Dut>
void check_dones(const Tb<Dut>& tb, const std::set<uint64_t>& cycles) {
    for (const Obs& obs : tb.trace()) {
        INFO("cycle " << obs.cycle << ": head_done_q");
        REQUIRE(obs.head_done == (cycles.count(obs.cycle) != 0));
    }
    for (uint64_t cycle : cycles) REQUIRE(cycle < tb.cycles());
}

// The spec section 4.3 status, stated as its own cycle map: the parity the
// accumulate read of cycle T + parity_lookahead will carry, taken from the
// TRUE sweep row.
template <class Dut>
void check_parity(const Tb<Dut>& tb, const AccExpect& expect) {
    const Params& p = tb.params();
    for (const Obs& obs : tb.trace()) {
        const auto want = expect.beats.find(obs.cycle + p.parity_lookahead);
        const bool want_status = want != expect.beats.end();
        INFO("cycle " << obs.cycle << ": drain parity status");
        REQUIRE(obs.parity_valid == want_status);
        if (!want_status) continue;
        // The TRUE 13-bit sweep parity, not the folded drive's: a clamped row
        // still occupies its read slot, and its parity still blocks.
        REQUIRE(obs.parity == ((want->second.sweep & 1u) != 0));
    }
}

// The published-lookahead alignment as a property of the RUN rather than of a
// stated map: the status at T must describe the accumulate drive observed at
// T + parity_lookahead, and a frozen cycle must shift both sides together (the
// trace holds logical cycles only, which is the only kind of cycle the
// scheduler it serves counts).
template <class Dut>
void check_parity_lookahead(const Tb<Dut>& tb) {
    const Params& p = tb.params();
    const std::vector<Obs>& trace = tb.trace();
    for (size_t i = 0; i < trace.size(); i++) {
        const size_t ahead = i + p.parity_lookahead;
        if (ahead >= trace.size()) break;
        INFO("logical cycle " << trace[i].cycle << " status vs logical cycle "
                              << trace[ahead].cycle << " accumulate drive");
        REQUIRE(trace[i].parity_valid == trace[ahead].acc_valid);
        if (!trace[i].parity_valid) continue;
        const auto event = tb.model().acc_events().find(trace[ahead].cycle);
        REQUIRE(event != tb.model().acc_events().end());
        REQUIRE(trace[i].parity == ((event->second.sweep_row & 1u) != 0));
        // Clamp-blindness at the wire: the slot is occupied and its parity
        // published even when the drive itself has been folded out of range.
        if (event->second.sweep_row > p.row_mask()) {
            REQUIRE(trace[ahead].acc_row == p.row_oob());
        }
    }
}

// ---------------------------------------------------------------------------
// Random legal schedules
//
// Row bases are drawn from three bands so the fold boundary is reached by
// construction rather than by luck: inside the physical row space, between it
// and the port width (where tensor_mem clamps and this unit does nothing), and
// at the very top (where the sweep leaves the port width and this unit folds).
// ---------------------------------------------------------------------------
inline std::vector<ScheduledOp> random_schedule(const Params& p, uint32_t seed,
                                                unsigned ops) {
    Rng rng(seed);
    // The first start is kept at or past the TMMA descriptor lead so a
    // leading tile's P = S - (RD_LEAD - 1) stays non-negative.
    Schedule schedule(p, /*first_start=*/kRdLead + rng.below(8));
    for (unsigned i = 0; i < ops; i++) {
        const unsigned pick = rng.below(100);
        const unsigned band = rng.below(100);
        uint32_t row = 0;
        if (band < 55) {
            row = rng.below(p.tmem_rows);
        } else if (band < 80) {
            row = p.tmem_rows + rng.below(p.row_mask() - p.tmem_rows - p.dim);
        } else {
            row = p.row_mask() - rng.below(p.dim);
        }
        const uint64_t gap = rng.below(5);
        if (pick < 20) {
            schedule.add(Op::TMEMZ, row, false, gap, rng.below(kRdLead + 1));
        } else if (pick < 32) {
            schedule.add(Op::TMEMLD, row, false, gap);
        } else {
            schedule.add(Op::TMMA, row, (rng.next() & 1u) != 0, gap);
        }
    }
    return schedule.ops();
}

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

// Reset leaves the tracker idle: no accumulate drive, no overwrite, no
// completion, no parity status, and it stays that way while nothing arrives.
template <class Dut>
void scenario_reset(const Params& p) {
    Tb<Dut> tb(p);
    tb.run(p.tmma_lat + 24);
    check_acc(tb, AccExpect{});
    check_ovw(tb, OvwExpect{});
    check_dones(tb, {});
    check_parity(tb, AccExpect{});
    tb.self_check();
}

// THE DRAIN WALK, as an explicit cycle set. One TMMA whose descriptor rides
// P = S - (RD_LEAD - 1): the accumulate drive for row i lands at exactly
// S + 37 + i carrying effective_row + i, `last` fires on i = DIM-1 and nowhere
// else, the completion is at S + 55, and the parity status leads the drive by
// two.
// Everything outside those windows is asserted EMPTY over the whole run, which
// is the negative space a "the beat eventually arrived" check would miss.
template <class Dut>
void scenario_tmma_walk(const Params& p) {
    Schedule schedule(p, /*first_start=*/9);
    schedule.add(Op::TMMA, 0x120, /*hi=*/true);
    const ScheduledOp& op = schedule.ops().front();

    Tb<Dut> tb(p);
    tb.schedule(schedule.ops());
    tb.run(schedule.last_cycle() + 16);

    AccExpect expect;
    expect.add_tile(p, op.desc, op.row, op.hi);

    // The header's drive table, restated here in terms of S so a reader can
    // check it against spec 4.6.1 without going through P.
    for (unsigned i = 0; i < p.dim; i++) {
        const uint64_t cycle = op.start + p.array_lat + 1 + i;
        INFO("row " << i);
        REQUIRE(expect.beats.count(cycle) == 1);
        REQUIRE(expect.beats.at(cycle).sweep == op.row + i);
    }
    check_acc(tb, expect);
    check_parity(tb, expect);
    check_parity_lookahead(tb);
    check_ovw(tb, OvwExpect{});
    // The uniform completion rule: the last accumulate write is presented
    // TMEM_RMW_PIPE cycles after its beat, and the op retires there.
    check_dones(tb, {op.start + p.tmma_lat});
    REQUIRE(op.completion == op.start + p.tmma_lat);
    REQUIRE(tb.coverage().tmma_runs == 1);
    tb.self_check();
}

// Back-to-back tiles: their descriptors are DIM apart, so their accumulate runs
// ABUT at the 16-cycle cadence with neither a gap nor an overlapping beat. The
// run is asserted as one unbroken 3*DIM-cycle stretch of drive with `last`
// exactly every DIM cycles, which a walk whose new-run load lost the previous
// run's final beat would fail on.
template <class Dut>
void scenario_back_to_back(const Params& p) {
    Schedule schedule(p, /*first_start=*/5);
    schedule.add(Op::TMMA, 0x40, false);
    schedule.add(Op::TMMA, 0x80, true);
    schedule.add(Op::TMMA, 0xC0, false);

    Tb<Dut> tb(p);
    tb.schedule(schedule.ops());
    tb.run(schedule.last_cycle() + 16);

    AccExpect expect;
    std::set<uint64_t> dones;
    for (const ScheduledOp& op : schedule.ops()) {
        expect.add_tile(p, op.desc, op.row, op.hi);
        dones.insert(op.completion);
        REQUIRE(op.completion == op.start + p.tmma_lat);
    }
    // The cadence itself, before any DUT is consulted.
    REQUIRE(schedule.ops()[1].start == schedule.ops()[0].start + p.dim);
    REQUIRE(schedule.ops()[2].start == schedule.ops()[1].start + p.dim);

    check_acc(tb, expect);
    check_parity(tb, expect);
    check_parity_lookahead(tb);
    check_dones(tb, dones);
    REQUIRE(tb.coverage().abutting_runs >= 2);
    REQUIRE(tb.coverage().tmma_runs == 3);
    tb.self_check();
}

// THE ROW SWEEP AND ITS FOLD (spec 2.2 wrap-once-then-clamp, spec 7.1 clamp).
// A tile based near the top of the row space sweeps past 0xFFF, and the 12-bit
// port drive must FOLD those steps onto ROW_OOB rather than truncate them: a
// 12-bit counter would present rows 4096..4110 as 0..14, which are LIVE rows
// tensor_mem would silently corrupt with a write the spec says to DROP.
//
// The bases walk the whole boundary: inside the physical row space, across
// TMEM_ROWS (where tensor_mem clamps and this unit does nothing), and across
// 0xFFF (where this unit folds).
template <class Dut>
void scenario_row_sweep_clamp(const Params& p) {
    const uint32_t bases[] = {0x008u, 0x1F8u, 0x200u, 0x800u, 0xFF0u, 0xFF8u,
                              0xFFFu};
    for (uint32_t base : bases) {
        INFO("effective_row 0x" << std::hex << base << std::dec);
        Schedule schedule(p, /*first_start=*/7);
        schedule.add(Op::TMMA, base, /*hi=*/false);
        const ScheduledOp& op = schedule.ops().front();

        Tb<Dut> tb(p);
        tb.schedule(schedule.ops());
        tb.run(schedule.last_cycle() + 12);

        AccExpect expect;
        expect.add_tile(p, op.desc, op.row, op.hi);
        check_acc(tb, expect);
        check_parity(tb, expect);
        check_parity_lookahead(tb);
        // A fully clamped tail still completes on its scheduled cycle:
        // completion here is a CYCLE, never a count of writes that landed.
        check_dones(tb, {op.start + p.tmma_lat});

        unsigned beats = 0;
        unsigned folded = 0;
        for (const Obs& obs : tb.trace()) {
            if (!obs.acc_valid) continue;
            const uint32_t sweep = expect.beats.at(obs.cycle).sweep;
            ++beats;
            if (sweep > p.row_mask()) {
                ++folded;
                // THE ALIASING CHECK. The folded drive must land past the
                // physical row space, never on a live row.
                INFO("sweep row " << sweep << " folded to " << obs.acc_row);
                REQUIRE(obs.acc_row == p.row_oob());
                REQUIRE(obs.acc_row >= p.tmem_rows);
            } else {
                // Rows 512..4095 need no folding at all: they are representable
                // and tensor_mem clamps them itself.
                REQUIRE(obs.acc_row == sweep);
            }
        }
        // The beat is still PRESENTED for every step of the sweep, clamped or
        // not -- only the write disappears, and that happens in tensor_mem.
        REQUIRE(beats == p.dim);
        const uint32_t past = base + p.dim - 1 > p.row_mask()
                                  ? base + p.dim - 1 - p.row_mask()
                                  : 0u;
        REQUIRE(folded == past);
        tb.self_check();
    }
}

// The fold is not a re-wrap: a base at the very top of the row space folds
// fifteen of its sixteen steps, and NONE of them may present a row that a
// truncating 12-bit sweep would have produced.
template <class Dut>
void scenario_sweep_never_aliases(const Params& p) {
    Schedule schedule(p, /*first_start=*/7);
    schedule.add(Op::TMMA, p.row_mask(), /*hi=*/true);
    const ScheduledOp& op = schedule.ops().front();

    Tb<Dut> tb(p);
    tb.schedule(schedule.ops());
    tb.run(schedule.last_cycle() + 12);

    unsigned beats = 0;
    for (const Obs& obs : tb.trace()) {
        if (!obs.acc_valid) continue;
        INFO("beat " << beats << " at cycle " << obs.cycle);
        // A truncating sweep would present 0, 1, ... 14 here.
        REQUIRE(obs.acc_row >= p.tmem_rows);
        if (beats != 0) REQUIRE(obs.acc_row == p.row_oob());
        ++beats;
    }
    REQUIRE(beats == p.dim);
    check_dones(tb, {op.start + p.tmma_lat});
    REQUIRE(tb.coverage().folded_beats == p.dim - 1);
    tb.self_check();
}

// A TMEMZ. Its overwrite port is driven on the sequencer's COMPLETION cycle C
// with the zero strobe set, so the write presents at C + 1, and head_done_q
// fires at C + 1 with it -- the ACCEPTED +1 divergence the module header
// documents, pinned here as the unit's contract rather than as an accident. The
// sweep walks every residual commit lead the architecture produces.
template <class Dut>
void scenario_tmemz_write(const Params& p) {
    for (unsigned r = 0; r <= kRdLead; r++) {
        INFO("residual commit lead " << r);
        Schedule schedule(p, /*first_start=*/6);
        schedule.add(Op::TMMA, 0x30, false);
        schedule.add(Op::TMEMZ, 0x77, false, /*gap=*/0, /*want_r=*/r);
        const ScheduledOp& tile = schedule.ops()[0];
        const ScheduledOp& move = schedule.ops()[1];
        REQUIRE(move.residual == r);
        REQUIRE(move.desc == move.completion - r);

        Tb<Dut> tb(p);
        tb.schedule(schedule.ops());
        tb.run(schedule.last_cycle() + 12);

        AccExpect expect;
        expect.add_tile(p, tile.desc, tile.row, tile.hi);
        check_acc(tb, expect);
        check_parity(tb, expect);

        OvwExpect ovw;
        ovw.writes[move.completion] = {move.row, /*zero=*/true};
        check_ovw(tb, ovw);
        // Wherever the descriptor rides, the drive is on C and the completion
        // one cycle later.
        check_dones(tb, {tile.completion, move.completion + 1});
        if (r == 0) REQUIRE(tb.coverage().bypass_moves == 1);
        else REQUIRE(tb.coverage().bypass_moves == 0);
        tb.self_check();
    }
}

// A TMEMLD. Its descriptor rides its own completion cycle (P = S + 1 = C), so
// it always takes the bypass path, and its overwrite carries ovw_zero_q low --
// the payload selector that tells the cluster to present the scratchpad burst
// return rather than an all-zero row.
template <class Dut>
void scenario_tmemld_write(const Params& p) {
    Schedule schedule(p, /*first_start=*/6);
    schedule.add(Op::TMMA, 0x30, false);
    schedule.add(Op::TMEMLD, 0x88, false);
    const ScheduledOp& tile = schedule.ops()[0];
    const ScheduledOp& move = schedule.ops()[1];
    REQUIRE(move.desc == move.completion);

    Tb<Dut> tb(p);
    tb.schedule(schedule.ops());
    tb.run(schedule.last_cycle() + 12);

    OvwExpect ovw;
    ovw.writes[move.completion] = {move.row, /*zero=*/false};
    check_ovw(tb, ovw);
    check_dones(tb, {tile.completion, move.completion + 1});
    REQUIRE(tb.coverage().tmemld_writes == 1);
    REQUIRE(tb.coverage().bypass_moves == 1);
    tb.self_check();
}

// A move into an idle tracker: the r = 0 bypass, where the descriptor and the
// completion pulse land on the SAME cycle and the queue never sees the entry at
// all. The tightest schedule the architecture produces, and the one case the
// queue's head cannot serve.
template <class Dut>
void scenario_bypass_move(const Params& p) {
    for (Op op : {Op::TMEMZ, Op::TMEMLD}) {
        INFO(op_name(op));
        Schedule schedule(p, /*first_start=*/4);
        schedule.add(op, 0x123, false, /*gap=*/0, /*want_r=*/0);
        const ScheduledOp& move = schedule.ops().front();
        REQUIRE(move.desc == move.completion);

        Tb<Dut> tb(p);
        tb.schedule(schedule.ops());
        tb.run(schedule.last_cycle() + 10);

        OvwExpect ovw;
        ovw.writes[move.completion] = {move.row, op == Op::TMEMZ};
        check_ovw(tb, ovw);
        check_acc(tb, AccExpect{});
        check_dones(tb, {move.completion + 1});
        REQUIRE(tb.coverage().bypass_moves == 1);
        tb.self_check();
    }
}

// THE COMPLETION STREAM, at the tightest legal packings. A move behind a TMMA
// completing back to back, then a chain of moves one cycle apart: at most one
// head_done_q per cycle, in ARRIVAL order, with the whole cycle set stated so an
// extra or a missing pulse fails identically.
template <class Dut>
void scenario_done_order(const Params& p) {
    Schedule schedule(p, /*first_start=*/5);
    schedule.add(Op::TMMA, 0x40, false);
    schedule.add(Op::TMEMZ, 0x11, false);   // starts on the tile's completion
    schedule.add(Op::TMEMLD, 0x12, false);  // one cycle behind it
    schedule.add(Op::TMEMZ, 0x13, false);   // and one behind that
    schedule.add(Op::TMMA, 0x60, true);

    Tb<Dut> tb(p);
    tb.schedule(schedule.ops());
    tb.run(schedule.last_cycle() + 16);

    AccExpect expect;
    OvwExpect ovw;
    std::set<uint64_t> dones;
    std::vector<uint64_t> in_order;
    for (const ScheduledOp& op : schedule.ops()) {
        if (op.op == Op::TMMA) {
            expect.add_tile(p, op.desc, op.row, op.hi);
            dones.insert(op.completion);
            in_order.push_back(op.completion);
        } else {
            ovw.writes[op.completion] = {op.row, op.op == Op::TMEMZ};
            dones.insert(op.completion + 1);
            in_order.push_back(op.completion + 1);
        }
    }
    // Arrival order, stated before the DUT is consulted: the schedule itself
    // must serialize completions, or the expectation is not a claim.
    for (size_t i = 1; i < in_order.size(); i++) {
        REQUIRE(in_order[i] > in_order[i - 1]);
    }
    REQUIRE(dones.size() == in_order.size());

    check_acc(tb, expect);
    check_ovw(tb, ovw);
    check_dones(tb, dones);
    check_parity(tb, expect);
    // The moves chain one cycle apart, so their completions do too.
    REQUIRE(tb.coverage().adjacent_dones >= 2);
    tb.self_check();
}

// THE PARITY SEAM (spec 7.1's port-conflict bound). Two abutting tiles, the
// first based EVEN so its last read is odd and the second based ODD so its
// first read is odd: the status holds one parity for exactly two consecutive
// cycles at the seam and never three, which is the bound that makes a pre-issue
// skip sufficient. This is the same claim sim/tests/test_tmem_parity_gate.cpp
// pins on the timing model, held here at the wire.
template <class Dut>
void scenario_parity_seam(const Params& p) {
    Schedule schedule(p, /*first_start=*/5);
    schedule.add(Op::TMMA, 0x100, false);  // even base: last read odd
    schedule.add(Op::TMMA, 0x201, false);  // odd base: first read odd

    Tb<Dut> tb(p);
    tb.schedule(schedule.ops());
    tb.run(schedule.last_cycle() + 12);

    AccExpect expect;
    for (const ScheduledOp& op : schedule.ops()) {
        expect.add_tile(p, op.desc, op.row, op.hi);
    }
    check_acc(tb, expect);
    check_parity(tb, expect);
    check_parity_lookahead(tb);

    // The seam, named: the status cycle of the first tile's last read and of
    // the second tile's first read are adjacent and carry the same parity.
    const uint64_t seam = schedule.ops()[0].desc + p.acc_lead + (p.dim - 1) +
                          p.array_lat - p.parity_lookahead;
    const std::vector<Obs>& trace = tb.trace();
    REQUIRE(trace.at(seam).parity_valid);
    REQUIRE(trace.at(seam + 1).parity_valid);
    REQUIRE(trace.at(seam).parity);
    REQUIRE(trace.at(seam + 1).parity);

    // ... and never three in a row, anywhere in the run.
    for (size_t i = 2; i < trace.size(); i++) {
        INFO("logical cycle " << trace[i].cycle);
        const bool run3 = trace[i].parity_valid && trace[i - 1].parity_valid &&
                          trace[i - 2].parity_valid &&
                          trace[i].parity == trace[i - 1].parity &&
                          trace[i].parity == trace[i - 2].parity;
        REQUIRE_FALSE(run3);
    }
    REQUIRE(tb.coverage().parity_seams >= 1);
    tb.self_check();
}

// CLAMP-BLINDNESS. A tile whose sweep leaves the row space still occupies every
// one of its parity slots, and the parity it publishes is the TRUE sweep row's
// -- not the folded drive's, which is odd for every folded step and would
// collapse the alternation into a constant.
template <class Dut>
void scenario_parity_clamp_blind(const Params& p) {
    Schedule schedule(p, /*first_start=*/7);
    schedule.add(Op::TMMA, 0xFF8, false);  // even base, folds from step 8

    Tb<Dut> tb(p);
    tb.schedule(schedule.ops());
    tb.run(schedule.last_cycle() + 12);

    AccExpect expect;
    expect.add_tile(p, schedule.ops()[0].desc, schedule.ops()[0].row, false);
    check_parity(tb, expect);
    check_parity_lookahead(tb);

    unsigned folded_status = 0;
    for (const Obs& obs : tb.trace()) {
        if (!obs.parity_valid) continue;
        const uint32_t sweep =
            expect.beats.at(obs.cycle + p.parity_lookahead).sweep;
        INFO("status cycle " << obs.cycle << " for sweep row " << sweep);
        REQUIRE(obs.parity == ((sweep & 1u) != 0));
        if (sweep > p.row_mask()) {
            ++folded_status;
            // The folded drive is ROW_OOB, which is odd; an even sweep row
            // behind it must still publish EVEN.
            if ((sweep & 1u) == 0) REQUIRE_FALSE(obs.parity);
        }
    }
    REQUIRE(folded_status >= p.dim / 2);
    tb.self_check();
}

// A frozen cycle is not a cycle. The freeze slides across the whole span of a
// tile plus a trailing move, so every piece of state the unit holds -- the lead
// pipe, the walk, the two carry registers, the queue, the completion arm and
// the parity lookahead -- is straddled by a burst at least once.
template <class Dut>
void scenario_freeze_walk(const Params& p) {
    Schedule schedule(p, /*first_start=*/5);
    schedule.add(Op::TMMA, 0xFF0, true);
    schedule.add(Op::TMEMZ, 0x21, false, /*gap=*/0, /*want_r=*/1);
    const uint64_t span = schedule.last_cycle() + 4;

    AccExpect expect;
    expect.add_tile(p, schedule.ops()[0].desc, schedule.ops()[0].row, true);
    OvwExpect ovw;
    ovw.writes[schedule.ops()[1].completion] = {schedule.ops()[1].row, true};
    const std::set<uint64_t> dones = {schedule.ops()[0].completion,
                                      schedule.ops()[1].completion + 1};

    // Every third cycle of the span in turn, which keeps the sweep inside the
    // tier-1 budget while still straddling each stage of the unit.
    for (uint64_t at = 0; at < span; at += 3) {
        Tb<Dut> tb(p);
        tb.schedule(schedule.ops());
        INFO("freeze burst starting at logical cycle " << at);
        for (uint64_t i = 0; i < span + 8; i++) {
            if (i == at) {
                for (unsigned k = 0; k < 3; k++) tb.cycle(true);
            }
            tb.cycle(false);
        }
        check_acc(tb, expect);
        check_ovw(tb, ovw);
        check_dones(tb, dones);
        check_parity(tb, expect);
        check_parity_lookahead(tb);
        REQUIRE(tb.coverage().frozen == 3);
        tb.self_check();
    }
}

// A freeze burst is indistinguishable from no freeze, in LOGICAL time. Two runs
// of the same stimulus, one frozen at random, must produce the identical
// per-logical-cycle observation sequence -- including the parity lookahead,
// which freezes with everything else and so keeps leading by two LOGICAL cycles.
template <class Dut>
void scenario_freeze_twin(const Params& p, uint32_t seed, unsigned ops) {
    const std::vector<ScheduledOp> schedule = random_schedule(p, seed, ops);
    const uint64_t cycles = last_cycle_of(schedule) + 32;

    Tb<Dut> plain(p);
    plain.schedule(schedule);
    plain.run(cycles);

    Tb<Dut> frozen(p);
    frozen.schedule(schedule);
    Rng rng(seed ^ 0xF00Du);
    for (uint64_t done = 0; done < cycles; done++) {
        if (rng.next() % 100u < 18u) {
            const unsigned burst = 1u + rng.next() % 5u;
            for (unsigned k = 0; k < burst; k++) frozen.cycle(true);
        }
        frozen.cycle(false);
    }

    REQUIRE(frozen.trace().size() == plain.trace().size());
    for (size_t i = 0; i < plain.trace().size(); i++) {
        const Obs& a = plain.trace()[i];
        const Obs& b = frozen.trace()[i];
        INFO("logical cycle " << i);
        REQUIRE(a.acc_valid == b.acc_valid);
        if (a.acc_valid) {
            REQUIRE(a.acc_row == b.acc_row);
            REQUIRE(a.acc_half == b.acc_half);
            REQUIRE(a.acc_last == b.acc_last);
        }
        REQUIRE(a.ovw_valid == b.ovw_valid);
        if (a.ovw_valid) {
            REQUIRE(a.ovw_row == b.ovw_row);
            REQUIRE(a.ovw_zero == b.ovw_zero);
        }
        REQUIRE(a.head_done == b.head_done);
        REQUIRE(a.parity_valid == b.parity_valid);
        if (a.parity_valid) REQUIRE(a.parity == b.parity);
    }
    check_parity_lookahead(frozen);
    REQUIRE(frozen.coverage().frozen > 0);
    frozen.self_check();
}

// Mixed traffic: random op classes, random residual leads, random row bases
// including the fold boundary, with freeze bursts, compared against the
// reference every cycle. What this reaches that the directed scenarios do not is
// the CROSS product -- a folded tile behind a bypass move behind a run that a
// freeze straddles.
template <class Dut>
void scenario_soak(const Params& p, uint32_t seed, unsigned ops,
                   unsigned freeze_pct, Coverage* cov) {
    const std::vector<ScheduledOp> schedule = random_schedule(p, seed, ops);
    Tb<Dut> tb(p);
    tb.schedule(schedule);

    Rng rng(seed ^ 0x5A17u);
    const uint64_t cycles = last_cycle_of(schedule) + 32;
    // LOGICAL cycles: a frozen cycle is not one, so the sweep runs until the
    // schedule's last expectation has actually been reached.
    while (tb.cycles() < cycles) {
        tb.cycle(rng.below(100) < freeze_pct);
    }
    check_parity_lookahead(tb);
    tb.self_check();

    // The whole-run cycle sets, rebuilt from the schedule: the soak is a
    // negative-space check too, not just a per-cycle comparison.
    AccExpect expect;
    OvwExpect ovw;
    std::set<uint64_t> dones;
    for (const ScheduledOp& op : schedule) {
        if (op.op == Op::TMMA) {
            expect.add_tile(p, op.desc, op.row, op.hi);
            dones.insert(op.completion);
        } else {
            ovw.writes[op.completion] = {op.row, op.op == Op::TMEMZ};
            dones.insert(op.completion + 1);
        }
    }
    check_acc(tb, expect);
    check_ovw(tb, ovw);
    check_dones(tb, dones);
    check_parity(tb, expect);

    if (cov != nullptr) {
        cov->tmma_runs += tb.coverage().tmma_runs;
        cov->tmemz_writes += tb.coverage().tmemz_writes;
        cov->tmemld_writes += tb.coverage().tmemld_writes;
        cov->bypass_moves += tb.coverage().bypass_moves;
        cov->abutting_runs += tb.coverage().abutting_runs;
        cov->clamped_beats += tb.coverage().clamped_beats;
        cov->folded_beats += tb.coverage().folded_beats;
        cov->parity_seams += tb.coverage().parity_seams;
        cov->adjacent_dones += tb.coverage().adjacent_dones;
        cov->frozen += tb.coverage().frozen;
    }
}

}  // namespace tensor_drain_tb

#endif  // RTL_TB_TENSOR_DRAIN_TB_TENSOR_DRAIN_COMMON_H_
