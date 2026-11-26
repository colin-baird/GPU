// Shared L1 scenario suite for rtl/core/tensor_seq.sv, templated on the
// Verilated model class so one suite runs against every parameterization — and
// against the deliberately broken copies in tb/tensor_seq/mutants/, which is
// what turns "the suite passes" into "the suite would have caught this".
//
// TWO REFERENCES, DELIBERATELY. Every cycle is compared against
// tensor_seq_model.h — the contract restated in ABSOLUTE cycle numbers rather
// than in the unit's two countdowns — and, on top of that, the schedule
// scenarios pin an EXPLICIT expected cycle set computed here from spec section
// 4.6.1's arithmetic alone: the DIM-cycle back-to-back cadence, the
// S + TENSOR_TMMA_LAT tile completion, the strict move ordering with its
// "execute may land ON the prior completion cycle" identity, and the
// S-RD_LEAD+1 index lead tensor_stage's three-stage read-out obliges. Nothing here is derived from the
// DUT's observed behavior or from the C++ timing model's internals.
//
// THE EXPECTATIONS ARE WHOLE-TRACE SETS, NOT SPOT CHECKS. A scenario states the
// complete cycle set on which each pulse may fire and the helper compares the
// entire run against it, so an EXTRA index cycle, an extra take or an extra
// descriptor fails exactly as loudly as a missing one. That is the negative
// space these claims live in: a latency claim proved only by "it eventually
// happened" would still pass against a unit that fired every cycle.
//
// SAMPLING. Each cycle applies its inputs and evaluates at the low clock phase.
// There:
//   - the REGISTERED group (desc_valid_q, its payload, desc_done_q) is sampled
//     and must not have moved since the previous edge — every backward input is
//     COMBINATIONAL by the port contract, so this is the half that says they
//     cannot reach a flop output without an edge. The value read there is the
//     one the group carries DURING this cycle, which is what a schedule
//     assertion is written in terms of;
//   - the COMBINATIONAL group (the index port, str_take, and the array-facing
//     stream this unit wires straight through, with its slot pipe) is sampled
//     and compared, because that phase IS the cycle it is presented during.
//
// THE READ-OUT ECHO. tensor_stage answers an index driven at X on the port
// during X + TENSOR_RD_LEAD. The harness plays that role: it holds an
// RD_LEAD-deep pipe of the DUT's OWN index port and returns a slot/row-keyed
// byte pattern, frozen by the same wire the unit is. The array-facing outputs
// are then checked against what was driven, which is the "wired straight
// through, no second valid pipeline" claim at the wire, and a_row_slot_q
// against the slot of the index each beat answers.
//
// INTERFACE LEGALITY. A view that changes or is withdrawn without a take, a
// residency flag that retracts, and a read-out return that does not match the
// index it answers are all undefined by the contract. The harness refuses to
// drive any of them — a scenario that tries is a bug in the scenario and is
// reported as one.
#ifndef RTL_TB_TENSOR_SEQ_TB_TENSOR_SEQ_COMMON_H_
#define RTL_TB_TENSOR_SEQ_TB_TENSOR_SEQ_COMMON_H_

#include "catch.hpp"
#include "verilated.h"

#include "fifo_tb_common.h"
#include "tb_tensor_seq_echo.h"
#include "tensor_seq_model.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace tensor_seq_tb {

using fifo_tb::Rng;
using fifo_tb::seed_from_env;
using fifo_tb::soak_scale;

// What a sweep must have REACHED for its pass to mean anything. A sweep that
// never started a tile, never interleaved a move and never froze burned cycles
// without visiting the corners it exists for.
struct Coverage {
    uint64_t tmma_starts = 0;
    uint64_t tmemz_starts = 0;
    uint64_t tmemld_starts = 0;
    uint64_t back_to_back = 0;    // a run starting the cycle after one ended
    uint64_t clamped_moves = 0;   // a move committed with residual lead < RD_LEAD
    uint64_t done_desc_clash = 0; // desc_done_q and desc_valid_q in one cycle
    uint64_t frozen = 0;
    uint64_t grant_denied = 0;
};

inline std::string row_str(const Row& row, unsigned dim) {
    std::ostringstream os;
    os << "[";
    for (unsigned i = 0; i < dim; i++) {
        if (i != 0) os << " ";
        os << static_cast<unsigned>(row[i]);
    }
    os << "]";
    return os.str();
}

// ---------------------------------------------------------------------------
// One queued op, with the two schedule inputs the harness controls for it
// ---------------------------------------------------------------------------
struct Queued {
    Cmd cmd;
    unsigned slot = 0;
    // Earliest logical cycle the op may be PRESENTED as the admitted head. The
    // harness never presents it before the previous op's take either, so this
    // is the head-visibility knob the residual-lead scenarios turn.
    uint64_t visible_at = 0;
    // Logical cycle from which str_ready_next3 is asserted for it. Ignored for
    // moves, which read no staging slot and are unbound by the start gate.
    uint64_t ready2_at = 0;
};

// One observed logical cycle. The registered fields are the values the group
// carries DURING this cycle.
struct Obs {
    uint64_t cycle = 0;
    bool a_rd_en = false;
    unsigned a_rd_slot = 0;
    unsigned a_rd_row = 0;
    bool str_take = false;
    unsigned take_op = 0;
    bool desc_valid = false;
    unsigned desc_op = 0;
    unsigned desc_warp = 0;
    unsigned desc_row = 0;
    bool desc_hi = false;
    bool desc_done = false;
    // The array-facing beat valid and the run's slot, as presented during the
    // cycle.
    bool a_row_valid = false;
    unsigned a_row_slot = 0;
};

// What a scenario states it expects, as whole-run cycle sets.
struct DescExpect {
    uint64_t cycle = 0;
    unsigned op = 0;
    unsigned warp = 0;
    unsigned row = 0;
    bool hi = false;
};

// ---------------------------------------------------------------------------
// One DUT + its reference, checked every cycle
// ---------------------------------------------------------------------------
template <class Dut>
class Tb {
 public:
    Tb(const Params& params, uint32_t seed)
        : p_(params), seed_(seed), model_(params) {
        reset();
    }

    const Params& params() const { return p_; }
    uint64_t cycles() const { return logical_; }
    const std::vector<Obs>& trace() const { return trace_; }
    const std::deque<Started>& started() const { return model_.started(); }
    Coverage& coverage() { return cov_; }

    void enqueue(const Queued& op) { queue_.push_back(op); }

    bool drained() const { return head_ == queue_.size(); }

    void reset() {
        dut_.rst_n = 0;
        dut_.stall = 0;
        dut_.str_valid = 0;
        dut_.str_queued = 0;
        dut_.str_cmd = 0;
        dut_.str_slot = 0;
        dut_.str_ready_next3 = 0;
        dut_.smem_owned_q = 0;
        drive_return(false, Row{});
        dut_.clk = 0;
        dut_.eval();
        raw_tick();
        raw_tick();
        dut_.rst_n = 1;
        model_.reset();
        queue_.clear();
        head_ = 0;
        logical_ = 0;
        real_ = 0;
        trace_.clear();
        echo_.clear();
        echo_.resize(p_.rd_lead);
        cov_ = Coverage{};
        last_reg_ = sample_registered();
    }

    // One clock. `stall` freezes; `owned` is tensor_stage's committed grant.
    // Returns what the unit presented DURING the cycle.
    Obs cycle(bool stall, bool owned) {
        Inputs in;
        const bool have_head = head_ < queue_.size() &&
                               logical_ >= queue_[head_].visible_at;
        if (have_head) {
            const Queued& q = queue_[head_];
            in.str_valid = true;
            in.str_cmd = q.cmd;
            in.str_slot = q.slot;
            in.str_ready_next3 =
                q.cmd.op == Op::TMMA ? (logical_ >= q.ready2_at) : true;
        }
        in.smem_owned = owned;
        const EchoSlot& returning = echo_.front();
        in.a_rd_valid = returning.a_valid;
        in.a_rd_data = returning.a_data;

        const Comb want_comb = model_.comb(in, stall);

        dut_.str_valid = in.str_valid ? 1 : 0;
        // The harness presents only QUEUED ops (there is no admit queue to
        // bypass here), so the queued view is the valid view.
        dut_.str_queued = in.str_valid ? 1 : 0;
        fifo_tb::assign_port(dut_.str_cmd, in.str_cmd.packed());
        dut_.str_slot = static_cast<uint8_t>(in.str_slot);
        dut_.str_ready_next3 = in.str_ready_next3 ? 1 : 0;
        dut_.smem_owned_q = in.smem_owned ? 1 : 0;
        drive_return(in.a_rd_valid, in.a_rd_data);
        dut_.stall = stall ? 1 : 0;

        dut_.clk = 0;
        dut_.eval();

        // The registered group must not have moved: applying inputs may not
        // reach a flop output without an edge.
        const RegSample reg_now = sample_registered();
        if (!(reg_now == last_reg_)) {
            std::ostringstream os;
            os << "cycle " << logical_
               << ": a registered output moved before the clock edge";
            FAIL(os.str());
        }

        Obs obs;
        obs.cycle = logical_;
        obs.a_rd_en = dut_.a_rd_en != 0;
        obs.a_rd_slot = static_cast<unsigned>(dut_.a_rd_slot);
        obs.a_rd_row = static_cast<unsigned>(dut_.a_rd_row);
        obs.str_take = dut_.str_take != 0;
        obs.take_op = static_cast<unsigned>(in.str_cmd.op);
        obs.desc_valid = reg_now.desc_valid;
        obs.desc_op = reg_now.desc_op;
        obs.desc_warp = reg_now.desc_warp;
        obs.desc_row = reg_now.desc_row;
        obs.desc_hi = reg_now.desc_hi;
        obs.desc_done = reg_now.desc_done;
        obs.a_row_valid = dut_.a_row_valid_q != 0;
        obs.a_row_slot = static_cast<unsigned>(dut_.a_row_slot_q);

        compare_comb(obs, want_comb, in, returning.a_slot);

        // ---- advance both sides ------------------------------------------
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
            record_coverage(obs, want_comb);
            if (obs.str_take) head_++;
            push_echo(obs, in);
            trace_.push_back(obs);
            logical_++;
        }
        real_++;
        return obs;
    }

    // Runs `n` unfrozen cycles with the grant held or withheld.
    void run(uint64_t n, bool owned = true) {
        for (uint64_t i = 0; i < n; i++) cycle(false, owned);
    }

 private:
    struct EchoSlot {
        bool a_valid = false;
        unsigned a_slot = 0;
        Row a_data{};
    };

    struct RegSample {
        bool desc_valid = false;
        unsigned desc_op = 0;
        unsigned desc_warp = 0;
        unsigned desc_row = 0;
        bool desc_hi = false;
        bool desc_done = false;

        bool operator==(const RegSample& o) const {
            // The payload registers carry no reset and are qualified by
            // desc_valid_q, so nothing says what they hold without one.
            if (desc_valid != o.desc_valid || desc_done != o.desc_done) {
                return false;
            }
            if (!desc_valid) return true;
            return desc_op == o.desc_op && desc_warp == o.desc_warp &&
                   desc_row == o.desc_row && desc_hi == o.desc_hi;
        }
    };

    void raw_tick() {
        dut_.clk = 0;
        dut_.eval();
        dut_.clk = 1;
        dut_.eval();
    }

    void drive_return(bool a_valid, const Row& a_data) {
        dut_.a_rd_valid_q = a_valid ? 1 : 0;
        tensor_seq_tb::pack_row(dut_.a_rd_data_q, a_data, p_.dim);
    }

    RegSample sample_registered() const {
        RegSample s;
        s.desc_valid = dut_.desc_valid_q != 0;
        s.desc_op = static_cast<unsigned>(dut_.desc_op_q);
        s.desc_warp = static_cast<unsigned>(dut_.desc_warp_q);
        s.desc_row = static_cast<unsigned>(dut_.desc_row_q);
        s.desc_hi = dut_.desc_hi_q != 0;
        s.desc_done = dut_.desc_done_q != 0;
        return s;
    }

    void compare_comb(const Obs& obs, const Comb& want, const Inputs& in,
                      unsigned returning_slot) {
        std::ostringstream where;
        where << "cycle " << logical_;
        INFO(where.str());
        REQUIRE(obs.str_take == want.str_take);
        REQUIRE(obs.a_rd_en == want.a_rd_en);
        if (want.a_rd_en) {
            REQUIRE(obs.a_rd_row == want.a_rd_row);
            // The activation slot register carries no reset: it means nothing
            // before the first commit has loaded it.
            if (model_.a_slot_known()) {
                REQUIRE(obs.a_rd_slot == want.a_rd_slot);
            }
        }
        // The array-facing stream is the read-port return wired through, and
        // each beat carries the slot of the index it answers.
        REQUIRE((dut_.a_row_valid_q != 0) == in.a_rd_valid);
        if (in.a_rd_valid) {
            const Row got = tensor_seq_tb::unpack_row(dut_.a_row_data_q, p_.dim);
            INFO("activation beat " << row_str(got, p_.dim) << " for driven "
                                    << row_str(in.a_rd_data, p_.dim));
            REQUIRE(got == in.a_rd_data);
            REQUIRE(static_cast<unsigned>(dut_.a_row_slot_q) == returning_slot);
        }
    }

    void compare_registered(const RegSample& got, const RegOut& want) {
        std::ostringstream where;
        where << "cycle " << logical_ << " (registered group after the edge)";
        INFO(where.str());
        REQUIRE(got.desc_valid == want.desc_valid);
        REQUIRE(got.desc_done == want.desc_done);
        if (want.desc_valid) {
            REQUIRE(got.desc_op == want.desc_op);
            REQUIRE(got.desc_warp == want.desc_warp);
            REQUIRE(got.desc_row == want.desc_row);
            REQUIRE(got.desc_hi == want.desc_hi);
        }
    }

    void record_coverage(const Obs& obs, const Comb& want) {
        // Back to back, the next commit lands on the previous run's last index.
        if (obs.a_rd_en && obs.a_rd_row == p_.dim - 1) {
            last_run_end_ = logical_;
            have_run_end_ = true;
        }
        if (want.tmma_commit) {
            cov_.tmma_starts++;
            if (have_run_end_ && last_run_end_ == logical_) {
                cov_.back_to_back++;
            }
        }
        if (want.move_commit) {
            if (queue_[head_].cmd.op == Op::TMEMZ) cov_.tmemz_starts++;
            else cov_.tmemld_starts++;
            if (want.residual_lead < p_.rd_lead) cov_.clamped_moves++;
        }
        if (obs.desc_done && obs.desc_valid) cov_.done_desc_clash++;
        if (head_ < queue_.size() && queue_[head_].cmd.op == Op::TMEMLD &&
            logical_ >= queue_[head_].visible_at && !obs.str_take) {
            cov_.grant_denied++;
        }
    }

    // The read-out answers the index driven RD_LEAD cycles ago. A frozen cycle
    // pushes nothing: the pipe holds, exactly as tensor_stage's does.
    void push_echo(const Obs& obs, const Inputs& in) {
        (void)in;
        EchoSlot slot;
        slot.a_valid = obs.a_rd_en;
        if (obs.a_rd_en) {
            slot.a_slot = obs.a_rd_slot;
            slot.a_data = echo_row(seed_, obs.a_rd_slot, obs.a_rd_row, p_.dim);
        }
        echo_.pop_front();
        echo_.push_back(slot);
    }

    Params p_;
    uint32_t seed_;
    Model model_;
    Dut dut_;

    std::vector<Queued> queue_;
    size_t head_ = 0;
    uint64_t logical_ = 0;
    uint64_t real_ = 0;
    std::vector<Obs> trace_;
    std::deque<EchoSlot> echo_;
    RegSample last_reg_;
    Coverage cov_;
    uint64_t last_run_end_ = 0;
    bool have_run_end_ = false;
};

// ---------------------------------------------------------------------------
// Whole-run expectation helpers
//
// Each compares the ENTIRE trace against a stated cycle set, so an extra pulse
// fails as loudly as a missing one. That negative space is the whole point: a
// latency claim proved only by "it eventually fired" would also pass against a
// unit that fired every cycle.
// ---------------------------------------------------------------------------

// The index cycles spec section 4.6.1's schedule and tensor_stage's
// RD_LEAD-deep read-out put a tile's beat run on: activation beat i of a tile
// starting at S is indexed at S + i - RD_LEAD + 1.

// A TMMA's DESCRIPTOR cycle P: its commit leads S by RD_LEAD and the descriptor
// pulses one cycle after the commit, so P = S - (RD_LEAD - 1) (tensor_seq.sv's
// DESCRIPTOR HANDOFF).
inline uint64_t tmma_desc(const Params& p, uint64_t start) {
    return start - (p.rd_lead - 1);
}

struct IndexExpect {
    std::map<uint64_t, std::pair<unsigned, unsigned>> a;  // cycle -> (row, slot)

    void add_tile(const Params& p, uint64_t start, unsigned slot) {
        for (unsigned i = 0; i < p.dim; i++) {
            const uint64_t cycle = start + i - p.rd_lead + 1;
            if (a.count(cycle) != 0) {
                FAIL("two activation runs want index cycle " << cycle
                     << " -- consecutive runs abut, they never overlap");
            }
            a[cycle] = {i, slot};
        }
    }
};

template <class Dut>
void check_index_runs(const Tb<Dut>& tb, const IndexExpect& expect) {
    for (const Obs& obs : tb.trace()) {
        const auto a = expect.a.find(obs.cycle);
        const bool want_a = a != expect.a.end();
        INFO("cycle " << obs.cycle << ": activation index port");
        REQUIRE(obs.a_rd_en == want_a);
        if (want_a) {
            REQUIRE(obs.a_rd_row == a->second.first);
            REQUIRE(obs.a_rd_slot == a->second.second);
        }
    }
    // A run whose cycles fall past the end of the trace was never observed at
    // all, which a per-cycle sweep alone cannot see.
    for (const auto& entry : expect.a) {
        REQUIRE(entry.first < tb.cycles());
    }
}

template <class Dut>
void check_takes(const Tb<Dut>& tb, const std::set<uint64_t>& cycles) {
    for (const Obs& obs : tb.trace()) {
        INFO("cycle " << obs.cycle << ": str_take");
        REQUIRE(obs.str_take == (cycles.count(obs.cycle) != 0));
    }
    for (uint64_t cycle : cycles) REQUIRE(cycle < tb.cycles());
}

template <class Dut>
void check_descriptors(const Tb<Dut>& tb,
                       const std::vector<DescExpect>& expect) {
    std::map<uint64_t, const DescExpect*> by_cycle;
    for (const DescExpect& d : expect) {
        if (!by_cycle.emplace(d.cycle, &d).second) {
            FAIL("two descriptors want cycle " << d.cycle
                 << " -- the stream is at most one per cycle");
        }
    }
    for (const Obs& obs : tb.trace()) {
        const auto want = by_cycle.find(obs.cycle);
        INFO("cycle " << obs.cycle << ": desc_valid_q");
        REQUIRE(obs.desc_valid == (want != by_cycle.end()));
        if (want != by_cycle.end()) {
            REQUIRE(obs.desc_op == want->second->op);
            REQUIRE(obs.desc_warp == want->second->warp);
            REQUIRE(obs.desc_row == want->second->row);
            REQUIRE(obs.desc_hi == want->second->hi);
        }
    }
    for (const DescExpect& d : expect) REQUIRE(d.cycle < tb.cycles());
}

template <class Dut>
void check_dones(const Tb<Dut>& tb, const std::set<uint64_t>& cycles) {
    for (const Obs& obs : tb.trace()) {
        INFO("cycle " << obs.cycle << ": desc_done_q");
        REQUIRE(obs.desc_done == (cycles.count(obs.cycle) != 0));
    }
    for (uint64_t cycle : cycles) REQUIRE(cycle < tb.cycles());
}

// ---------------------------------------------------------------------------
// Command builders
// ---------------------------------------------------------------------------
inline Cmd make_cmd(Op op, unsigned warp, unsigned row, bool hi,
                    unsigned a_base, unsigned b_base) {
    Cmd cmd;
    cmd.op = op;
    cmd.warp = warp;
    cmd.effective_row = row;
    cmd.tmma_hi = hi;
    cmd.a_base = a_base;
    cmd.b_base = b_base;
    return cmd;
}

inline Queued tmma(const Params& p, unsigned warp, unsigned row, bool hi,
                   unsigned slot, uint64_t visible_at, uint64_t ready2_at) {
    Queued q;
    q.cmd = make_cmd(Op::TMMA, warp, row, hi, 0x1000u + 0x100u * slot,
                     0x2000u + 0x100u * slot);
    q.slot = slot % p.slots;
    q.visible_at = visible_at;
    q.ready2_at = ready2_at;
    return q;
}

inline Queued move_op(Op op, unsigned warp, unsigned row, uint64_t visible_at) {
    Queued q;
    q.cmd = make_cmd(op, warp, row, false, 0x0800u, 0x0000u);
    q.visible_at = visible_at;
    q.ready2_at = 0;
    return q;
}

inline Params params_of(unsigned slots) {
    Params p;
    p.slots = slots;
    return p;
}

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

// Reset leaves the sequencer idle: no take, no index, no descriptor, and it
// stays that way while nothing is admitted.
template <class Dut>
void scenario_reset(const Params& p) {
    Tb<Dut> tb(p, 0x7E51u);
    tb.run(24);
    check_index_runs(tb, IndexExpect{});
    check_takes(tb, {});
    check_descriptors(tb, {});
    check_dones(tb, {});
}

// A single TMMA from an idle pipeline. The gate is the only bound, so the whole
// schedule hangs off the cycle residency is declared:
//   commit  = ready2       (the earliest cycle the start gate allows)
//   S       = commit + RD_LEAD
//   take    = S
//   W index [commit, commit+DIM-1] rows 0..DIM-1
//   A index [commit+1, commit+DIM] rows 0..DIM-1
//   desc    = commit + 1 = S - (RD_LEAD - 1)
// and NOTHING happens on any cycle before `ready2`, which is the negative space
// the start gate lives in: a unit that ignored it would index a tile that is
// not in the buffer yet.
template <class Dut>
void scenario_tmma_from_idle(const Params& p) {
    const uint64_t ready2 = 9;
    Tb<Dut> tb(p, 0x7E52u);
    tb.enqueue(tmma(p, 2, 0x41, false, 0, /*visible_at=*/1,
                    /*ready2_at=*/ready2));
    tb.run(ready2 + p.dim + 8);

    const uint64_t commit = ready2;
    const uint64_t start = commit + p.rd_lead;

    IndexExpect expect;
    expect.add_tile(p, start, 0);
    check_index_runs(tb, expect);
    check_takes(tb, {start});
    check_descriptors(tb, {{commit + 1, static_cast<unsigned>(Op::TMMA), 2,
                            0x41, false}});
    // A TMMA has no done from this unit: its completion is the drain tracker's.
    check_dones(tb, {});

    REQUIRE(tb.started().size() == 1);
    REQUIRE(tb.started().front().start_cycle == start);
    REQUIRE(tb.started().front().completion_cycle == start + p.tmma_lat);
}

// The start gate as a gate, not as a delay: residency declared LATE moves the
// whole schedule with it, and residency declared before the order bound does
// not move it early.
template <class Dut>
void scenario_start_gate_binds(const Params& p) {
    for (uint64_t ready2 : {uint64_t{1}, uint64_t{5}, uint64_t{30}}) {
        Tb<Dut> tb(p, 0x7E53u);
        tb.enqueue(tmma(p, 0, 0x10, false, 0, /*visible_at=*/1, ready2));
        tb.run(ready2 + p.dim + 6);
        INFO("residency declared at " << ready2);
        // Head visibility clamps a TMMA's commit exactly as it clamps a move's.
        const uint64_t commit = std::max<uint64_t>(ready2, 1);
        IndexExpect expect;
        expect.add_tile(p, commit + p.rd_lead, 0);
        check_index_runs(tb, expect);
        check_takes(tb, {commit + p.rd_lead});
    }
}

// Back-to-back TMMAs: the cadence is EXACTLY DIM cycles. Both tiles are
// resident from the start, so nothing but the cadence bound can decide the
// second tile's start, and the negative space runs over every cycle between the
// first commit and the second: a unit whose cadence load is off by one starts
// the second run a cycle early or a cycle late, and either shows up here.
template <class Dut>
void scenario_back_to_back_cadence(const Params& p) {
    Tb<Dut> tb(p, 0x7E54u);
    tb.enqueue(tmma(p, 0, 0x20, false, 0, 1, 1));
    tb.enqueue(tmma(p, 1, 0x30, true, 1, 1, 1));
    tb.enqueue(tmma(p, 2, 0x40, false, 0, 1, 1));
    tb.run(3 * p.dim + 3 * p.rd_lead + 12);

    const uint64_t s0 = 1 + p.rd_lead;
    const uint64_t s1 = s0 + p.dim;
    const uint64_t s2 = s1 + p.dim;

    IndexExpect expect;
    expect.add_tile(p, s0, 0);
    expect.add_tile(p, s1, 1 % p.slots);
    expect.add_tile(p, s2, 0);
    check_index_runs(tb, expect);
    check_takes(tb, {s0, s1, s2});
    check_descriptors(tb, {{tmma_desc(p, s0), 0, 0, 0x20, false},
                           {tmma_desc(p, s1), 0, 1, 0x30, true},
                           {tmma_desc(p, s2), 0, 2, 0x40, false}});
    check_dones(tb, {});
    REQUIRE(tb.coverage().back_to_back >= 2);
}

// A TMEMZ after a TMMA. Spec section 4.6.1's strict ordering, with the "execute
// may land ON the prior completion cycle" identity: the TMEMZ's execute cycle
// IS the TMMA's completion cycle C, and its own completion is C+1. The TMEMZ
// binds nothing on its take, so it commits RD_LEAD cycles early -- the residual
// lead at its ceiling -- which is where its descriptor rides.
template <class Dut>
void scenario_tmemz_after_tmma(const Params& p) {
    Tb<Dut> tb(p, 0x7E55u);
    tb.enqueue(tmma(p, 0, 0x20, false, 0, 1, 1));
    tb.enqueue(move_op(Op::TMEMZ, 3, 0x77, /*visible_at=*/1));
    tb.run(p.tmma_lat + 3 * p.rd_lead + 12);

    const uint64_t s0 = 1 + p.rd_lead;
    const uint64_t c0 = s0 + p.tmma_lat;
    const uint64_t commit_z = c0 - p.rd_lead;
    const uint64_t s_z = c0;
    const uint64_t c_z = s_z + p.move_lat;

    IndexExpect expect;
    expect.add_tile(p, s0, 0);
    check_index_runs(tb, expect);
    // A move's take IS its commit, which for a TMEMZ waiting at the head is
    // RD_LEAD cycles before its start.
    check_takes(tb, {s0, commit_z});
    check_descriptors(tb, {{tmma_desc(p, s0), 0, 0, 0x20, false},
                           {commit_z + 1, static_cast<unsigned>(Op::TMEMZ), 3,
                            0x77, false}});
    check_dones(tb, {c_z});
    REQUIRE(tb.started().size() == 2);
    REQUIRE(tb.started().back().start_cycle == s_z);
    REQUIRE(tb.started().back().residual_lead == p.rd_lead);
}

// A TMEMLD after a TMMA. It binds the scratchpad read port -- the first read of
// its full-bandwidth burst IS presented on the take cycle -- so it commits AT
// its start and cannot lead at all: take = S = C_prev, descriptor at S+1, and
// its CHAIN POINT at S + BURST_BEATS, where the whole TMEM row exists.
template <class Dut>
void scenario_tmemld_after_tmma(const Params& p) {
    Tb<Dut> tb(p, 0x7E56u);
    tb.enqueue(tmma(p, 0, 0x20, false, 0, 1, 1));
    tb.enqueue(move_op(Op::TMEMLD, 4, 0x88, /*visible_at=*/1));
    tb.run(p.tmma_lat + 3 * p.rd_lead + 12);

    const uint64_t s0 = 1 + p.rd_lead;
    const uint64_t c0 = s0 + p.tmma_lat;
    const uint64_t s_ld = c0;
    const uint64_t c_ld = s_ld + p.burst_beats;

    check_takes(tb, {s0, s_ld});
    check_descriptors(tb, {{tmma_desc(p, s0), 0, 0, 0x20, false},
                           {s_ld + 1, static_cast<unsigned>(Op::TMEMLD), 4,
                            0x88, false}});
    check_dones(tb, {c_ld});
    REQUIRE(tb.started().back().residual_lead == 0);
}

// THE GRANT OBLIGATION. A TMEMLD's burst reads the scratchpad on its take cycle
// with no ownership check of its own, so this unit must never take one without
// the committed grant. The gate is checked as negative space over a long
// window: the order bound is long satisfied and the op is at the head, and
// still nothing may fire.
template <class Dut>
void scenario_tmemld_grant_gate(const Params& p) {
    const uint64_t grant_at = 40;
    Tb<Dut> tb(p, 0x7E57u);
    tb.enqueue(move_op(Op::TMEMLD, 1, 0x55, /*visible_at=*/1));
    for (uint64_t i = 0; i < grant_at + 10; i++) {
        tb.cycle(/*stall=*/false, /*owned=*/i >= grant_at);
    }
    check_takes(tb, {grant_at});
    check_descriptors(tb, {{grant_at + 1, static_cast<unsigned>(Op::TMEMLD), 1,
                            0x55, false}});
    check_dones(tb, {grant_at + p.burst_beats});
    REQUIRE(tb.coverage().grant_denied >= grant_at - 1);
}

// Move to move: each move's execute lands ON its predecessor's completion, so a
// run of moves costs exactly one cycle each. The run is placed behind a TMMA so
// the moves inherit a live completion countdown rather than the empty-schedule
// zero -- which is where the countdown's HOLD on a move commit matters: the new
// bound is one cycle past the old one, so the countdown holds and then resumes
// its ordinary decrement.
//
// The middle op is a TMEMLD, whose zero lead makes its commit land on its own
// start rather than RD_LEAD before it, so the two commit rules are exercised
// against each other in one chain.
template <class Dut>
void scenario_move_to_move(const Params& p) {
    Tb<Dut> tb(p, 0x7E58u);
    tb.enqueue(tmma(p, 0, 0x20, false, 0, 1, 1));
    tb.enqueue(move_op(Op::TMEMZ, 0, 0x10, 1));
    tb.enqueue(move_op(Op::TMEMLD, 1, 0x11, 1));
    tb.enqueue(move_op(Op::TMEMZ, 2, 0x12, 1));

    const uint64_t s_tile = 1 + p.rd_lead;
    const uint64_t c_tile = s_tile + p.tmma_lat;
    tb.run(c_tile + 4 * p.rd_lead + 16);

    const uint64_t s0 = c_tile;                // the TMEMZ executes on C
    const uint64_t s1 = s0 + p.move_lat;       // the TMEMLD on the TMEMZ's C
    // ...and the last TMEMZ on the TMEMLD's chain point, which its whole burst
    // sets rather than move_lat.
    const uint64_t s2 = s1 + p.burst_beats;
    // The first TMEMZ has been waiting at the head, so it commits RD_LEAD early.
    // The TMEMLD commits at its start. The last TMEMZ only becomes the head the
    // cycle after the TMEMLD's take, so its lead clamps to whatever the burst
    // leaves between that cycle and its own start -- the commit moves, the
    // start does not.
    const uint64_t r2 = p.burst_beats - 1 < p.rd_lead
                            ? p.burst_beats - 1 : p.rd_lead;
    check_takes(tb, {s_tile, s0 - p.rd_lead, s1, s2 - r2});
    check_descriptors(
        tb, {{tmma_desc(p, s_tile), 0, 0, 0x20, false},
             {s0 - p.rd_lead + 1, static_cast<unsigned>(Op::TMEMZ), 0, 0x10,
              false},
             {s1 + 1, static_cast<unsigned>(Op::TMEMLD), 1, 0x11, false},
             {s2 - r2 + 1, static_cast<unsigned>(Op::TMEMZ), 2, 0x12, false}});
    check_dones(tb, {s0 + p.move_lat, s1 + p.burst_beats, s2 + p.move_lat});
}

// The head-visibility clamp: a TMEMZ that only just became the head commits
// where it can rather than where the lead would put it, and its START does not
// move. The sweep walks the clamp from its ceiling (r = RD_LEAD) down through
// every residual to zero.
template <class Dut>
void scenario_residual_lead_clamp(const Params& p) {
    for (unsigned r = 0; r <= p.rd_lead; r++) {
        Tb<Dut> tb(p, 0x7E59u + r);
        tb.enqueue(tmma(p, 0, 0x20, false, 0, 1, 1));
        const uint64_t s0 = 1 + p.rd_lead;
        const uint64_t c0 = s0 + p.tmma_lat;
        // Visible exactly r cycles before the order bound.
        tb.enqueue(move_op(Op::TMEMZ, 5, 0x66, /*visible_at=*/c0 - r));
        tb.run(c0 + 3 * p.rd_lead + 8);

        INFO("residual lead " << r);
        const uint64_t commit_z = c0 - r;
        check_takes(tb, {s0, commit_z});
        // The clamp delays the COMMIT, never the START: S is the order bound
        // whatever the residual is.
        REQUIRE(tb.started().back().start_cycle == c0);
        REQUIRE(tb.started().back().residual_lead == r);
        check_descriptors(tb, {{tmma_desc(p, s0), 0, 0, 0x20, false},
                               {commit_z + 1, static_cast<unsigned>(Op::TMEMZ),
                                5, 0x66, false}});
        // Wherever the descriptor rides, the completion is still C = S + 1.
        check_dones(tb, {c0 + p.move_lat});
    }
}

// A TMEMZ accepted into an empty pipeline. tensor_cmd_fe's tightest schedule:
// accepted at A, at the head at A+1, committed there with the residual clamped
// to zero, and its row written at A+2 -- so the descriptor and the completion
// pulse land on the SAME cycle.
template <class Dut>
void scenario_empty_pipeline_move(const Params& p) {
    const uint64_t visible = 7;
    Tb<Dut> tb(p, 0x7E5Au);
    tb.enqueue(move_op(Op::TMEMZ, 6, 0x99, visible));
    tb.run(visible + 10);
    check_takes(tb, {visible});
    check_descriptors(tb, {{visible + 1, static_cast<unsigned>(Op::TMEMZ), 6,
                            0x99, false}});
    check_dones(tb, {visible + p.move_lat});
    REQUIRE(tb.started().front().start_cycle == visible);
    REQUIRE(tb.started().front().completion_cycle == visible + p.move_lat);
}

// THE r = 1 COLLISION the module header proves, constructed. A TMEMZ clamped to
// a residual lead of one completes on the very cycle the TMMA behind it -- a
// tile whose operands are already resident, and which became the head one cycle
// after the TMEMZ's take -- publishes its own descriptor at S - (RD_LEAD - 1).
// Both wires
// assert in that one cycle, which is exactly why desc_done_q is a wire of its
// own rather than a flag on the descriptor pulse: tying them together would
// have to hold the descriptor back to C and put two descriptors on one cycle.
template <class Dut>
void scenario_done_desc_collision(const Params& p) {
    REQUIRE(p.rd_lead >= 2);
    Tb<Dut> tb(p, 0x7E5Bu);
    tb.enqueue(tmma(p, 0, 0x20, false, 0, 1, 1));
    const uint64_t s0 = 1 + p.rd_lead;
    const uint64_t c0 = s0 + p.tmma_lat;
    tb.enqueue(move_op(Op::TMEMZ, 5, 0x66, /*visible_at=*/c0 - 1));
    // The trailing TMMA is resident throughout, so nothing but head visibility
    // decides its commit.
    tb.enqueue(tmma(p, 7, 0x50, false, 1, /*visible_at=*/1, /*ready2_at=*/1));
    tb.run(c0 + p.tmma_lat + 3 * p.rd_lead + 12);

    const uint64_t commit_z = c0 - 1;   // clamped: r = 1
    const uint64_t c_z = c0 + p.move_lat;
    // The head advances the cycle after the take, and the trailing TMMA commits
    // there because its operands are already resident.
    const uint64_t commit_t = commit_z + 1;
    const uint64_t s_t = commit_t + p.rd_lead;

    check_takes(tb, {s0, commit_z, s_t});
    check_descriptors(tb, {{tmma_desc(p, s0), 0, 0, 0x20, false},
                           {commit_z + 1, static_cast<unsigned>(Op::TMEMZ), 5,
                            0x66, false},
                           {commit_t + 1, 0, 7, 0x50, false}});
    check_dones(tb, {c_z});

    // The collision itself: the TMEMZ's completion and the TMMA's descriptor,
    // one cycle, two wires.
    REQUIRE(c_z == commit_t + 1);
    bool saw = false;
    for (const Obs& obs : tb.trace()) {
        if (obs.cycle != c_z) continue;
        REQUIRE(obs.desc_done);
        REQUIRE(obs.desc_valid);
        REQUIRE(obs.desc_op == 0);  // the TMMA's descriptor, not the TMEMZ's
        REQUIRE(obs.desc_warp == 7);
        saw = true;
    }
    REQUIRE(saw);
    REQUIRE(tb.coverage().done_desc_clash == 1);
}

// The bubble a move between two TMMAs costs, in two arms (the TMEMLD arm is the
// one sim/tests/test_tensor_orchestrator.cpp pins: the second TMMA's completion
// lands 20 cycles later than back-to-back at the default geometry). Nothing in
// the unit special-cases it: the arms differ only in which countdown gates
// which candidate.
//
// `interposed_ready2` is the cycle the second tile's operands become resident,
// which is tensor_stage's business and differs between the two arms: a TMEMZ
// touches no scratchpad, so the fill behind it runs during the first tile and
// the tile is long resident; a TMEMLD's burst may not overlap a fill, so the
// fill is held until the burst cycle has passed and its operands land only
// after it.
template <class Dut>
uint64_t run_interleave_arm(const Params& p, Op interposed,
                            uint64_t (*ready2_of)(const Params&, uint64_t)) {
    Tb<Dut> tb(p, 0x7E5Cu);
    tb.enqueue(tmma(p, 0, 0x20, false, 0, 1, 1));
    const uint64_t s0 = 1 + p.rd_lead;
    const uint64_t c0 = s0 + p.tmma_lat;
    if (interposed != Op::TMMA) {
        tb.enqueue(move_op(interposed, 1, 0x33, /*visible_at=*/1));
    }
    tb.enqueue(tmma(p, 2, 0x40, false, 0, /*visible_at=*/1,
                    /*ready2_at=*/ready2_of(p, c0)));
    tb.run(c0 + p.tmma_lat + 4 * p.rd_lead + 16);
    REQUIRE(tb.started().size() == (interposed == Op::TMMA ? 2u : 3u));
    return tb.started().back().completion_cycle;
}

inline uint64_t ready2_resident(const Params& p, uint64_t) {
    (void)p;
    return 1;  // prefetched while the first tile streams
}
inline uint64_t ready2_after_burst(const Params& p, uint64_t c0) {
    // The TMEMLD's burst runs from its own start cycle c0 through
    // c0 + burst_beats - 1 and blocks every fill DECISION through its LAST read
    // (spec section 4.6.1's non-overlap rule), so the fill behind it is decided
    // at c0 + burst_beats and presents its reads on
    // c0 + burst_beats + 1 .. c0 + burst_beats + fill_reads. str_ready_next3 --
    // the start gate rd_lead cycles early, clamped at the fill's first read --
    // therefore rises at c0 + burst_beats + 1 + lead_index.
    return c0 + p.burst_beats + 1 + p.lead_index();
}

template <class Dut>
void scenario_move_interleave_bubble(const Params& p) {
    const uint64_t back_to_back =
        run_interleave_arm<Dut>(p, Op::TMMA, ready2_resident);
    const uint64_t with_tmemz =
        run_interleave_arm<Dut>(p, Op::TMEMZ, ready2_resident);
    const uint64_t with_tmemld =
        run_interleave_arm<Dut>(p, Op::TMEMLD, ready2_after_burst);

    // The back-to-back arm's second tile chains on the CADENCE, whose reference
    // is the previous tile's start.
    const uint64_t s0 = 1 + p.rd_lead;
    REQUIRE(back_to_back == s0 + p.dim + p.tmma_lat);

    // A TMEMZ costs L_tile + MOVE_LAT - DIM = 10 at the defaults: the second
    // tile chains on the move's COMPLETION instead of on the cadence, and pays
    // the whole tile latency again. The gap grows one-for-one with L_tile,
    // because the two arms chain on different references.
    INFO("TMEMZ interleave bubble");
    REQUIRE(with_tmemz - back_to_back == p.tmma_lat + p.move_lat - p.dim);

    // A TMEMLD costs more still: no beat of its burst may overlap the fill
    // behind it, so the second tile is RESIDENCY-bound rather than order-bound
    // -- its operands land where the fill's own decide/read/lookahead walk puts
    // them. The fill is decided at C + BURST, so the lookahead rises at
    // C + BURST + 1 + lead_index and the start is rd_lead after that. 20 at the
    // defaults.
    INFO("TMEMLD interleave bubble");
    REQUIRE(with_tmemld - back_to_back ==
            p.tmma_lat + p.burst_beats + 1 + p.lead_index() + p.rd_lead -
                p.dim);
    if (p.dim == 16 && p.tmma_lat == 25 && p.rd_lead == 3 &&
        p.fill_reads == 8 && p.burst_beats == 2) {
        REQUIRE(with_tmemz - back_to_back == 10);
        REQUIRE(with_tmemld - back_to_back == 20);
    }
}

// A frozen cycle is not a cycle. The freeze walks across every piece of state
// the unit holds -- the commit decision, a run in progress, the order
// countdowns and the done pipe -- and each frozen cycle must emit no pulse,
// move no flop, and resume exactly where it paused.
template <class Dut>
void scenario_freeze_walk(const Params& p) {
    // A freeze placed on each of the first `span` cycles in turn, which covers
    // the commit, the whole activation run, the seam, and the descriptor edge.
    const unsigned span = p.dim + 2 * p.rd_lead + 4;
    for (unsigned at = 0; at < span; at++) {
        Tb<Dut> tb(p, 0x7E5Du + at);
        tb.enqueue(tmma(p, 0, 0x20, false, 0, 1, 1));
        tb.enqueue(move_op(Op::TMEMZ, 1, 0x21, 1));
        INFO("freeze burst starting at logical cycle " << at);
        for (unsigned i = 0; i < span + 8; i++) {
            if (i == at) {
                // The whole schedule is logical time, so a burst of any length
                // must be invisible to it.
                for (unsigned k = 0; k < 3; k++) tb.cycle(true, true);
            }
            tb.cycle(false, true);
        }
        const uint64_t s0 = 1 + p.rd_lead;
        IndexExpect expect;
        expect.add_tile(p, s0, 0);
        check_index_runs(tb, expect);
        REQUIRE(tb.coverage().frozen == 3);
    }
}

// The same walk, aimed at the state the first one cannot reach: the completion
// countdown deep into its run, a move's commit, its descriptor edge and the
// done pipe carrying its completion. The freeze slides across the whole window
// from the move's earliest possible commit to a few cycles past its completion,
// so every stage of the done pipe is straddled by a burst at least once.
template <class Dut>
void scenario_freeze_walk_move(const Params& p) {
    const uint64_t s0 = 1 + p.rd_lead;
    const uint64_t c0 = s0 + p.tmma_lat;
    const uint64_t window_start = c0 - p.rd_lead - 2;
    const unsigned span = 2 * p.rd_lead + 6;
    for (unsigned at = 0; at < span; at++) {
        Tb<Dut> tb(p, 0x7E6Du + at);
        tb.enqueue(tmma(p, 0, 0x20, false, 0, 1, 1));
        tb.enqueue(move_op(Op::TMEMZ, 1, 0x21, 1));
        INFO("freeze burst starting at logical cycle " << (window_start + at));
        tb.run(window_start + at);
        for (unsigned k = 0; k < 3; k++) tb.cycle(true, true);
        tb.run(span + 8);

        const uint64_t commit_z = c0 - p.rd_lead;
        check_takes(tb, {s0, commit_z});
        check_descriptors(tb, {{tmma_desc(p, s0), 0, 0, 0x20, false},
                               {commit_z + 1, static_cast<unsigned>(Op::TMEMZ),
                                1, 0x21, false}});
        check_dones(tb, {c0 + p.move_lat});
        REQUIRE(tb.coverage().frozen == 3);
    }
}

// The run's slot at the array port across abutting tiles on alternating slots
// (spec section 4.6.1, the array feed cadence). Tile k starts at
// S_k = S_0 + k*DIM and its beats are on the port at S_k + 1 .. S_k + DIM. The
// next tile's commit, S_k + DIM - RD_LEAD, reloads the run's slot register while
// beats DIM - RD_LEAD .. DIM - 1 of the current run are still to come off the
// read port: those beats must still carry tile k's slot, and the next run's beat
// 0, at S_k + DIM + 1, tile k+1's. The expected slot of every cycle comes from
// that arithmetic and the queue, never from the index the unit drove, so a slot
// delay that is a stage short or long, fed from the live view, or loaded at the
// take, fails on the beats around each change.
//
// With `freeze_at` >= 0, a three-cycle freeze precedes that logical cycle. A
// frozen cycle presents the beat and slot of the logical cycle after it, since
// both are registers the freeze holds, so every frozen cycle is held to that
// cycle's expectation: a slot pipe that shifts through the freeze shows the
// next run's slot on a beat still owed to the current one.
template <class Dut>
void run_slot_changeover(const Params& p, int64_t freeze_at) {
    Tb<Dut> tb(p, 0x7E5E0000u + static_cast<uint32_t>(freeze_at + 1));
    // 0, 1, 0 at two slots; 1, 2, 3 wider, so no tile sits on the slot an
    // unloaded register would show.
    const unsigned first = p.slots > 2 ? 1u : 0u;
    unsigned slot[3];
    for (unsigned k = 0; k < 3; k++) {
        slot[k] = (first + k) % p.slots;
        tb.enqueue(tmma(p, k, 0x20u + 0x10u * k, false, slot[k], 1, 1));
    }
    const uint64_t s0 = 1 + p.rd_lead;
    std::map<uint64_t, unsigned> beat_slot;
    for (unsigned k = 0; k < 3; k++) {
        for (unsigned i = 0; i < p.dim; i++) {
            beat_slot[s0 + k * p.dim + 1 + i] = slot[k];
        }
    }

    std::vector<Obs> frozen;
    const uint64_t end = s0 + 3 * p.dim + 4;
    for (uint64_t c = 0; c < end; c++) {
        if (freeze_at >= 0 && c == static_cast<uint64_t>(freeze_at)) {
            for (int f = 0; f < 3; f++) frozen.push_back(tb.cycle(true, true));
        }
        tb.cycle(false, true);
    }

    const auto check = [&](const Obs& obs, const char* what) {
        const auto want = beat_slot.find(obs.cycle);
        INFO(what << " at logical cycle " << obs.cycle);
        REQUIRE(obs.a_row_valid == (want != beat_slot.end()));
        if (want != beat_slot.end()) {
            INFO("beat " << ((obs.cycle - s0 - 1) % p.dim) << " of the run "
                 "started at " << (obs.cycle - 1 - (obs.cycle - s0 - 1) % p.dim));
            REQUIRE(obs.a_row_slot == want->second);
        }
    };
    for (const Obs& obs : tb.trace()) check(obs, "accepted cycle");
    for (const Obs& obs : frozen) check(obs, "frozen cycle");

    // The schedule the expectation was written against.
    check_takes(tb, {s0, s0 + p.dim, s0 + 2 * p.dim});
    IndexExpect expect;
    for (unsigned k = 0; k < 3; k++) expect.add_tile(p, s0 + k * p.dim, slot[k]);
    check_index_runs(tb, expect);
    if (freeze_at >= 0) REQUIRE(tb.coverage().frozen == 3);
}

template <class Dut>
void scenario_slot_changeover(const Params& p) {
    run_slot_changeover<Dut>(p, -1);
}

// The freeze walked across the first changeover: from the cycle before the next
// tile's commit, S_1 - RD_LEAD - 1, to two cycles into the next run.
template <class Dut>
void scenario_slot_changeover_freeze(const Params& p) {
    const int64_t s1 = static_cast<int64_t>(1 + p.rd_lead + p.dim);
    for (int64_t at = s1 - static_cast<int64_t>(p.rd_lead) - 1; at <= s1 + 2;
         at++) {
        INFO("freeze before logical cycle " << at);
        run_slot_changeover<Dut>(p, at);
    }
}

// A freeze burst is indistinguishable from no freeze, in LOGICAL time. Two runs
// of the same stimulus, one frozen at random, must produce the identical
// per-logical-cycle observation sequence.
template <class Dut>
void scenario_freeze_twin(const Params& p, uint32_t seed, unsigned ops) {
    const auto build = [&](Tb<Dut>& tb) {
        Rng rng(seed);
        uint64_t visible = 1;
        for (unsigned i = 0; i < ops; i++) {
            const unsigned pick = rng.next() % 100u;
            if (pick < 60) {
                tb.enqueue(tmma(p, i % 8u, 0x100u + i, (i & 1u) != 0, i + 1,
                                visible, visible));
            } else if (pick < 80) {
                tb.enqueue(move_op(Op::TMEMZ, i % 8u, 0x200u + i, visible));
            } else {
                tb.enqueue(move_op(Op::TMEMLD, i % 8u, 0x300u + i, visible));
            }
            visible += rng.next() % 3u;
        }
    };

    Tb<Dut> plain(p, seed);
    build(plain);
    const uint64_t cycles = static_cast<uint64_t>(ops) * (p.tmma_lat + 4) + 64;
    plain.run(cycles);

    Tb<Dut> frozen(p, seed);
    build(frozen);
    Rng rng(seed ^ 0xF00Du);
    uint64_t done = 0;
    while (done < cycles) {
        if (rng.next() % 100u < 18u) {
            const unsigned burst = 1u + rng.next() % 5u;
            for (unsigned k = 0; k < burst; k++) frozen.cycle(true, true);
        }
        frozen.cycle(false, true);
        done++;
    }

    REQUIRE(frozen.trace().size() == plain.trace().size());
    for (size_t i = 0; i < plain.trace().size(); i++) {
        const Obs& a = plain.trace()[i];
        const Obs& b = frozen.trace()[i];
        INFO("logical cycle " << i);
        REQUIRE(a.a_rd_en == b.a_rd_en);
        if (a.a_rd_en) REQUIRE(a.a_rd_row == b.a_rd_row);
        REQUIRE(a.str_take == b.str_take);
        REQUIRE(a.desc_valid == b.desc_valid);
        REQUIRE(a.desc_done == b.desc_done);
        if (a.desc_valid) {
            REQUIRE(a.desc_op == b.desc_op);
            REQUIRE(a.desc_row == b.desc_row);
        }
    }
    REQUIRE(frozen.coverage().frozen > 0);
}

// Mixed traffic: random op classes, random residency profiles, a contended
// grant and freeze bursts, compared against the reference every cycle. What
// this reaches that the directed scenarios do not is the CROSS product --
// a clamped move behind a contended TMEMLD behind a run that a freeze
// straddles.
template <class Dut>
void scenario_soak(const Params& p, uint32_t seed, unsigned ops,
                   unsigned freeze_pct, unsigned grant_pct, unsigned tmemz_pct,
                   unsigned tmemld_pct, Coverage* cov) {
    Tb<Dut> tb(p, seed);
    Rng rng(seed);
    uint64_t visible = 1;
    for (unsigned i = 0; i < ops; i++) {
        const unsigned pick = rng.next() % 100u;
        if (pick < tmemz_pct) {
            tb.enqueue(move_op(Op::TMEMZ, i % 8u, 0x200u + (i & 0x3FFu),
                               visible));
        } else if (pick < tmemz_pct + tmemld_pct) {
            tb.enqueue(move_op(Op::TMEMLD, i % 8u, 0x300u + (i & 0x3FFu),
                               visible));
        } else {
            // Residency somewhere between "already prefetched" and "many cycles
            // late", so both the gate and the order bound take turns binding.
            const uint64_t ready2 = visible + rng.next() % 24u;
            tb.enqueue(tmma(p, i % 8u, 0x100u + (i & 0x3FFu), (i & 1u) != 0,
                            i + 1, visible, ready2));
        }
        visible += rng.next() % 6u;
    }

    const uint64_t budget = static_cast<uint64_t>(ops) * (p.tmma_lat + 24) + 512;
    for (uint64_t i = 0; i < budget && !tb.drained(); i++) {
        const bool freeze = (rng.next() % 100u) < freeze_pct;
        const bool owned = (rng.next() % 100u) < grant_pct;
        tb.cycle(freeze, owned);
    }
    // A sweep that ended with ops never started proved nothing about the tail.
    REQUIRE(tb.drained());

    if (cov != nullptr) {
        cov->tmma_starts += tb.coverage().tmma_starts;
        cov->tmemz_starts += tb.coverage().tmemz_starts;
        cov->tmemld_starts += tb.coverage().tmemld_starts;
        cov->back_to_back += tb.coverage().back_to_back;
        cov->clamped_moves += tb.coverage().clamped_moves;
        cov->done_desc_clash += tb.coverage().done_desc_clash;
        cov->frozen += tb.coverage().frozen;
        cov->grant_denied += tb.coverage().grant_denied;
    }
}

}  // namespace tensor_seq_tb

#endif  // RTL_TB_TENSOR_SEQ_TB_TENSOR_SEQ_COMMON_H_
