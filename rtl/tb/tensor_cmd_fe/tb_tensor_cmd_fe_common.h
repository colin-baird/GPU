// Shared L1 scenario suite for rtl/core/tensor_cmd_fe.sv, templated on the
// Verilated model class so one suite runs against every parameterization — and
// against the deliberately broken copies in tb/tensor_cmd_fe/mutants/, which is
// what turns "the suite passes" into "the suite would have caught this".
//
// REFERENCE MODEL. tensor_cmd_fe_model.h, the contract restated as two queues.
// Nothing here is derived from the DUT's observed behavior.
//
// TWO OUTPUT GROUPS, TWO SAMPLING POINTS. Every cycle applies its inputs and
// evaluates at the low clock phase. There:
//   - the REGISTERED group must not have moved — both backward inputs are
//     levels read DURING the cycle (`seq_take` COMBINATIONAL, `stall`
//     REGISTERED backward off the arbiter), so this is the half of the
//     contract that says they may not reach a flop output without an edge;
//   - the COMBINATIONAL completion port is sampled and compared, because that
//     phase IS the cycle the pulse is presented during. Sampling it after the
//     edge would read it against a popped retire view, which is exactly the
//     one-cycle-late reading the port classification rules out.
//
// INTERFACE LEGALITY. Push while full, take with no sequencer view or a full
// in-flight queue, and complete with no retire view are undefined by the
// contract. The harness refuses to drive any of them — a scenario that tries is
// a bug in the scenario and is reported as one.
#ifndef RTL_TB_TENSOR_CMD_FE_TB_TENSOR_CMD_FE_COMMON_H_
#define RTL_TB_TENSOR_CMD_FE_TB_TENSOR_CMD_FE_COMMON_H_

#include "catch.hpp"
#include "verilated.h"

#include "fifo_tb_common.h"
#include "tensor_cmd_fe_model.h"

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace tensor_cmd_fe_tb {

using fifo_tb::Rng;
using fifo_tb::seed_from_env;
using fifo_tb::soak_scale;

// A distinct, recognizable record per op index, so a reordered or duplicated
// entry is visible in the failure message rather than inferred from a counter.
inline Cmd make_cmd(unsigned index, Op op, unsigned warp) {
    Cmd cmd;
    cmd.op = op;
    cmd.warp = warp;
    cmd.effective_row = (0x100u + index * 3u) & 0xFFFu;
    cmd.tmma_hi = (index & 1u) != 0;
    cmd.a_base = (0x2000u + index * 0x40u) & 0x7FFFu;
    cmd.b_base = (0x0100u + index * 0x80u) & 0x7FFFu;
    return cmd;
}

// One driven cycle's stimulus.
struct Stim {
    bool push = false;
    Cmd cmd;
    bool take = false;
    bool done = false;
};

// One DUT + its reference, checked every cycle.
template <class Dut>
class Tb {
 public:
    Tb(unsigned depth, unsigned inflight_depth)
        : depth_(depth), inflight_depth_(inflight_depth),
          model_(depth, inflight_depth) {
        reset();
    }

    unsigned depth() const { return depth_; }
    unsigned inflight_depth() const { return inflight_depth_; }
    uint64_t cycles() const { return cycles_; }
    // The registered group after the last driven cycle's edge, paired with the
    // completion port as it stood DURING that cycle.
    const Cycle& out() const { return last_; }
    const Model& model() const { return model_; }

    bool seq_valid() const { return last_.reg.seq_valid; }
    Cmd seq_cmd() const { return Cmd::unpack(last_.reg.seq_cmd); }
    bool head_valid() const { return last_.reg.head_valid; }
    Cmd head_cmd() const { return Cmd::unpack(last_.reg.head_cmd); }
    bool inflight_full() const { return last_.reg.inflight_full; }
    bool full() const { return last_.reg.full; }
    unsigned size() const { return last_.reg.size; }
    uint64_t pushes() const { return last_.reg.pushes; }
    // The completion port as presented during the cycle just driven.
    bool comp_valid() const { return last_.comp.valid; }
    unsigned comp_warp() const { return last_.comp.warp; }
    unsigned comp_op() const { return last_.comp.op; }

    void reset() {
        dut_.rst_n = 0;
        dut_.disp_valid_q = 0;
        dut_.disp_cmd_q = 0;
        dut_.head_done_q = 0;
        dut_.seq_take = 0;
        dut_.stall = 0;
        dut_.clk = 0;
        dut_.eval();
        raw_tick();
        raw_tick();
        dut_.rst_n = 1;
        model_.reset();
        last_.reg = sample_registered();
        last_.comp = Comp{};
        check("reset release");
    }

    // One clock with the given stimulus. Checks the no-combinational-path claim
    // before the edge and the full output contract after it.
    void cycle(const Stim& stim, bool stall, const char* tag) {
        if (stim.push && !model_.may_push()) {
            FAIL("scenario bug: disp_valid_q driven while full_q (undefined by "
                 "contract), " << tag << " at cycle " << cycles_);
        }
        if (stim.take && !model_.may_take()) {
            FAIL("scenario bug: seq_take driven while !seq_valid_q or "
                 "inflight_full_q (undefined by contract), " << tag
                 << " at cycle " << cycles_);
        }
        if (stim.done && !model_.may_complete()) {
            FAIL("scenario bug: head_done_q driven while !head_valid_q "
                 "(undefined by contract), " << tag << " at cycle " << cycles_);
        }

        dut_.disp_valid_q = stim.push ? 1 : 0;
        dut_.disp_cmd_q = stim.cmd.packed();
        dut_.seq_take = stim.take ? 1 : 0;
        dut_.head_done_q = stim.done ? 1 : 0;
        dut_.stall = stall ? 1 : 0;

        dut_.clk = 0;
        dut_.eval();
        const View mid = sample_registered();
        if (!mid.matches(last_.reg)) {
            FAIL("combinational path from an input to a registered output at "
                 << tag << " cycle " << cycles_ << ": before " << last_.reg.str()
                 << " after applying inputs " << mid.str());
        }
        // The completion port is presented DURING this cycle, off the retire
        // view the edge has not popped yet.
        const Comp comp_got = sample_completion();
        const Comp comp_want = model_.completion(stim.done, stall);
        if (!comp_got.matches(comp_want)) {
            FAIL("completion port mismatch at " << tag << " cycle " << cycles_
                 << " (DEPTH=" << depth_ << " INFLIGHT_DEPTH=" << inflight_depth_
                 << "): expected " << comp_want.str() << " got "
                 << comp_got.str());
        }

        dut_.clk = 1;
        dut_.eval();

        model_.step(stim.push, stim.cmd.packed(), stim.take, stim.done, stall);
        cycles_++;
        last_.reg = sample_registered();
        last_.comp = comp_got;
        check(tag);
    }

    void idle(int n, const char* tag) {
        for (int i = 0; i < n; i++) {
            cycle(Stim{}, false, tag);
        }
    }

    void accept(const Cmd& cmd, const char* tag) {
        Stim stim;
        stim.push = true;
        stim.cmd = cmd;
        cycle(stim, false, tag);
    }

    void take(const char* tag) {
        Stim stim;
        stim.take = true;
        cycle(stim, false, tag);
    }

    void complete(const char* tag) {
        Stim stim;
        stim.done = true;
        cycle(stim, false, tag);
    }

 private:
    View sample_registered() const {
        View v;
        v.seq_valid = dut_.seq_valid_q != 0;
        v.seq_cmd = static_cast<uint64_t>(dut_.seq_cmd_q);
        v.inflight_full = dut_.inflight_full_q != 0;
        v.head_valid = dut_.head_valid_q != 0;
        v.head_cmd = static_cast<uint64_t>(dut_.head_cmd_q);
        v.full = dut_.full_q != 0;
        v.size = static_cast<unsigned>(dut_.size_q);
        v.pushes = static_cast<uint64_t>(dut_.pushes_q);
        return v;
    }

    // comp_warp / comp_op carry no qualifier of their own — they are the
    // in-flight head's fields, which are no-reset storage — so they are read
    // only under the pulse.
    Comp sample_completion() const {
        Comp c;
        c.valid = dut_.comp_valid != 0;
        if (c.valid) {
            c.warp = static_cast<unsigned>(dut_.comp_warp);
            c.op = static_cast<unsigned>(dut_.comp_op);
        }
        return c;
    }

    void raw_tick() {
        dut_.clk = 0;
        dut_.eval();
        dut_.clk = 1;
        dut_.eval();
    }

    void check(const char* tag) {
        if (!last_.reg.matches(model_.out())) {
            FAIL("output mismatch at " << tag << " cycle " << cycles_
                 << " (DEPTH=" << depth_ << " INFLIGHT_DEPTH=" << inflight_depth_
                 << "): expected " << model_.out().str() << " got "
                 << last_.reg.str());
        }
        checks_++;
    }

    unsigned depth_;
    unsigned inflight_depth_;
    Dut dut_;
    Model model_;
    Cycle last_;
    uint64_t cycles_ = 0;
    uint64_t checks_ = 0;
};

// ---------------------------------------------------------------------------
// Scenarios. Each is a named adversarial target from the port contract.
// ---------------------------------------------------------------------------

// Post-reset state, and the fact that an idle unit invents nothing.
template <class Dut>
void scenario_reset(unsigned depth, unsigned inflight_depth) {
    Tb<Dut> tb(depth, inflight_depth);
    REQUIRE_FALSE(tb.seq_valid());
    REQUIRE_FALSE(tb.head_valid());
    REQUIRE_FALSE(tb.inflight_full());
    REQUIRE_FALSE(tb.full());
    REQUIRE_FALSE(tb.comp_valid());
    REQUIRE(tb.size() == 0u);
    REQUIRE(tb.pushes() == 0u);
    tb.idle(8, "post-reset idle");
    REQUIRE_FALSE(tb.seq_valid());
    REQUIRE_FALSE(tb.head_valid());
    REQUIRE_FALSE(tb.comp_valid());
    REQUIRE(tb.size() == 0u);
    REQUIRE(tb.pushes() == 0u);
}

// The wait_group contract (spec section 4.6.1), adversarially.
//
// The op stream is built so that every out-of-order shortcut the contract names
// would be VISIBLE: a TMEMZ and a TMEMLD sit behind a run of TMMAs, so a
// "short op skips the queue" or per-op-class fast path retires them early; the
// same warp appears twice in flight, so a per-warp completion path would
// collapse or reorder them; and the warps interleave, so a per-warp queue would
// retire warp 1's second op ahead of warp 0's first.
//
// The completion stream is checked identity by identity against the ARRIVAL
// ORDER of the stimulus, not against the model's internal queue, and the cycles
// between completions are checked to carry no completion at all — an early
// retirement has nowhere to hide in either direction.
template <class Dut>
void scenario_in_order_completion(unsigned depth, unsigned inflight_depth) {
    Tb<Dut> tb(depth, inflight_depth);

    std::vector<Cmd> ops;
    ops.push_back(make_cmd(0, Op::TMMA, 0));
    ops.push_back(make_cmd(1, Op::TMMA, 1));
    ops.push_back(make_cmd(2, Op::TMEMZ, 2));    // queued behind a TMMA run
    ops.push_back(make_cmd(3, Op::TMMA, 1));     // warp 1 twice in flight
    ops.push_back(make_cmd(4, Op::TMEMLD, 3));
    ops.push_back(make_cmd(5, Op::TMEMZ, 0));    // warp 0 again, behind warp 1
    if (ops.size() > depth) {
        ops.resize(depth);
    }

    // Accept them back to back: arrival order is the cycle order here.
    for (size_t i = 0; i < ops.size(); i++) {
        tb.accept(ops[i], "accept run");
        REQUIRE(tb.seq_valid());
        // The sequencer view is the OLDEST not-yet-taken op throughout.
        REQUIRE(tb.seq_cmd().packed() == ops[0].packed());
    }
    // Nothing has been taken, so nothing can retire and nothing has.
    REQUIRE_FALSE(tb.head_valid());
    REQUIRE_FALSE(tb.comp_valid());
    tb.idle(6, "queued, untaken");
    REQUIRE_FALSE(tb.comp_valid());
    REQUIRE(tb.size() == ops.size());

    std::deque<Cmd> expected(ops.begin(), ops.end());
    size_t taken = 0;
    size_t completed = 0;

    // Take as deep as the in-flight queue allows, so several ops are in flight
    // at once and a reordering DUT has a choice to get wrong.
    while (taken < ops.size() && taken < inflight_depth) {
        tb.take("take into flight");
        taken++;
        REQUIRE(tb.head_valid());
        REQUIRE(tb.head_cmd().packed() == expected.front().packed());
        REQUIRE_FALSE(tb.comp_valid());
    }
    REQUIRE(taken >= 2);

    while (completed < ops.size()) {
        // A gap with no completion driven: nothing may retire on its own.
        tb.idle(3, "gap before completion");
        REQUIRE_FALSE(tb.comp_valid());
        REQUIRE(tb.head_valid());
        REQUIRE(tb.head_cmd().packed() == expected.front().packed());

        tb.complete("retire the head");
        completed++;
        const Cmd want = expected.front();
        expected.pop_front();
        INFO("completion " << completed << " of " << ops.size());
        REQUIRE(tb.comp_valid());
        REQUIRE(tb.comp_warp() == want.warp);
        REQUIRE(tb.comp_op() == static_cast<unsigned>(want.op));

        // The pulse is one cycle wide: the next cycle carries no completion
        // unless another is driven.
        tb.idle(1, "after completion");
        REQUIRE_FALSE(tb.comp_valid());

        if (taken < ops.size()) {
            tb.take("refill flight");
            taken++;
        }
    }
    REQUIRE(expected.empty());
    REQUIRE(tb.size() == 0u);
    REQUIRE_FALSE(tb.head_valid());
    REQUIRE_FALSE(tb.seq_valid());
}

// Serialization through the head under a completion-every-cycle drive: one
// retirement per cycle, in arrival order, for as long as the backlog lasts and
// not one beyond it.
template <class Dut>
void scenario_completion_every_cycle(unsigned depth, unsigned inflight_depth) {
    Tb<Dut> tb(depth, inflight_depth);
    const unsigned n = inflight_depth;

    std::deque<Cmd> expected;
    for (unsigned i = 0; i < n; i++) {
        const Cmd cmd = make_cmd(i, i % 2 == 0 ? Op::TMMA : Op::TMEMZ, i % 4);
        tb.accept(cmd, "build backlog");
        expected.push_back(cmd);
    }
    for (unsigned i = 0; i < n; i++) {
        tb.take("fill the in-flight queue");
    }
    REQUIRE(tb.inflight_full());
    REQUIRE_FALSE(tb.seq_valid());

    // head_done_q held high across the whole drained backlog.
    unsigned completions = 0;
    for (unsigned i = 0; i < n; i++) {
        tb.complete("drain at one completion per cycle");
        REQUIRE(tb.comp_valid());
        completions++;
        const Cmd want = expected.front();
        expected.pop_front();
        REQUIRE(tb.comp_warp() == want.warp);
        REQUIRE(tb.comp_op() == static_cast<unsigned>(want.op));
        REQUIRE(tb.size() == n - completions);
    }
    REQUIRE(completions == n);
    REQUIRE(expected.empty());
    REQUIRE_FALSE(tb.head_valid());

    // The cycle after the last legal completion carries no pulse: the drive
    // stopped, and the unit invents no retirement to fill the gap.
    tb.idle(4, "past the backlog");
    REQUIRE_FALSE(tb.comp_valid());
    REQUIRE(tb.size() == 0u);
}

// The take handoff and the two views' coherence: the sequencer view advances
// only on seq_take, the retire view only on head_done_q, and the sequencer view
// is never behind the retire view in arrival order.
template <class Dut>
void scenario_take_handoff(unsigned depth, unsigned inflight_depth) {
    Tb<Dut> tb(depth, inflight_depth);
    const unsigned n = inflight_depth + 1 <= depth ? inflight_depth + 1 : depth;
    REQUIRE(n >= 3);

    std::vector<Cmd> ops;
    for (unsigned i = 0; i < n; i++) {
        ops.push_back(make_cmd(i, Op::TMMA, i % 4));
        tb.accept(ops.back(), "accept");
    }
    REQUIRE(tb.seq_cmd().packed() == ops[0].packed());
    REQUIRE_FALSE(tb.head_valid());

    // No take: the sequencer view holds, and no retire view appears.
    tb.idle(5, "no take");
    REQUIRE(tb.seq_cmd().packed() == ops[0].packed());
    REQUIRE_FALSE(tb.head_valid());

    tb.take("first take");
    REQUIRE(tb.seq_cmd().packed() == ops[1].packed());
    REQUIRE(tb.head_cmd().packed() == ops[0].packed());

    // No completion: the retire view holds while the sequencer view advances.
    for (unsigned i = 1; i < inflight_depth; i++) {
        tb.take("take deeper");
        REQUIRE(tb.head_cmd().packed() == ops[0].packed());
        REQUIRE(tb.seq_cmd().packed() == ops[i + 1].packed());
        // Exactness of the in-flight capacity accessor, checked at every
        // occupancy up to it.
        REQUIRE(tb.inflight_full() == (i + 1 == inflight_depth));
    }
    REQUIRE(tb.inflight_full());
    tb.idle(4, "in-flight queue full, no completion");
    REQUIRE(tb.inflight_full());
    REQUIRE(tb.head_cmd().packed() == ops[0].packed());

    // A completion is the only thing that clears the in-flight full condition,
    // and it advances the retire view by exactly one.
    tb.complete("retire head");
    REQUIRE_FALSE(tb.inflight_full());
    REQUIRE(tb.head_cmd().packed() == ops[1].packed());
    REQUIRE(tb.seq_cmd().packed() == ops[inflight_depth].packed());
}

// Freeze discipline. A frozen cycle accepts nothing, takes nothing, retires
// nothing and presents no completion, whatever is held on the ports; and the
// same accepted stimulus with and without freeze bursts produces identical
// per-accepted-cycle output traces.
template <class Dut>
void scenario_freeze(unsigned depth, unsigned inflight_depth) {
    // (a) all three ports active on the frozen cycle, at once.
    {
        Tb<Dut> tb(depth, inflight_depth);
        tb.accept(make_cmd(0, Op::TMMA, 0), "accept");
        tb.accept(make_cmd(1, Op::TMEMZ, 1), "accept");
        tb.take("take");
        REQUIRE(tb.head_valid());
        const View before = tb.out().reg;

        Stim busy;
        busy.push = true;
        busy.cmd = make_cmd(2, Op::TMEMLD, 2);
        busy.take = true;
        busy.done = true;
        for (int i = 0; i < 9; i++) {
            tb.cycle(busy, true, "frozen accept + take + complete");
            REQUIRE(tb.out().reg.matches(before));
            REQUIRE_FALSE(tb.comp_valid());
        }
        // Releasing the freeze with the same stimulus still presented applies it
        // exactly once.
        tb.cycle(busy, false, "release with the stimulus held");
        REQUIRE(tb.comp_valid());
        REQUIRE(tb.comp_warp() == 0u);
        REQUIRE(tb.comp_op() == static_cast<unsigned>(Op::TMMA));
        REQUIRE(tb.size() == 2u);  // two accepted, one retired, one accepted
    }

    // (b) the completion pulse is SUPPRESSED for as long as the freeze lasts and
    // presented exactly once on the first unfrozen cycle. Its source
    // `head_done_q` holds across the freeze — the drain tracker is frozen by the
    // same wire — so the stimulus below is what the producer really presents,
    // and a scoreboard frozen by that wire consumes exactly one decrement.
    {
        Tb<Dut> tb(depth, inflight_depth);
        tb.accept(make_cmd(0, Op::TMEMZ, 5), "accept");
        tb.accept(make_cmd(1, Op::TMMA, 6), "accept");
        tb.take("take");
        tb.take("take");

        Stim done;
        done.done = true;
        for (int i = 0; i < 7; i++) {
            tb.cycle(done, true, "head_done_q held across a freeze");
            REQUIRE_FALSE(tb.comp_valid());
            REQUIRE(tb.size() == 2u);
            REQUIRE(tb.head_cmd().warp == 5u);  // nothing retired
        }
        tb.cycle(done, false, "first unfrozen cycle presents the pulse");
        REQUIRE(tb.comp_valid());
        REQUIRE(tb.comp_warp() == 5u);
        REQUIRE(tb.comp_op() == static_cast<unsigned>(Op::TMEMZ));
        REQUIRE(tb.size() == 1u);

        // And exactly once: the producer drops head_done_q now that the op
        // retired, and no second pulse appears.
        tb.idle(1, "after the pulse");
        REQUIRE_FALSE(tb.comp_valid());
        REQUIRE(tb.head_cmd().warp == 6u);
    }
}

// ---------------------------------------------------------------------------
// Randomized stimulus, shared by the soak and the freeze twin so both drive the
// identical operation stream.
// ---------------------------------------------------------------------------

struct Request {
    bool push = false;
    Cmd cmd;
    bool take = false;
    bool done = false;
};

inline std::vector<Request> gen_requests(uint32_t seed, unsigned n,
                                         unsigned push_pct, unsigned take_pct,
                                         unsigned done_pct) {
    Rng rng(seed);
    std::vector<Request> requests;
    requests.reserve(n);
    for (unsigned i = 0; i < n; i++) {
        Request req;
        req.push = rng.chance(push_pct);
        req.take = rng.chance(take_pct);
        req.done = rng.chance(done_pct);
        const unsigned kind = rng.below(3);
        req.cmd = make_cmd(i, static_cast<Op>(kind), rng.below(8));
        requests.push_back(req);
    }
    return requests;
}

// What a randomized run actually reached. A soak that never filled either
// queue, never emptied them, and never drove all three ports on one cycle has
// not exercised the contract however long it ran.
struct Coverage {
    uint64_t saw_empty = 0;
    uint64_t saw_full = 0;
    uint64_t saw_inflight_full = 0;
    uint64_t saw_push_take_done = 0;
    uint64_t saw_take_done = 0;
    uint64_t saw_back_to_back_completion = 0;
    uint64_t saw_take_blocked_by_inflight_full = 0;
    uint64_t saw_frozen = 0;

    void merge(const Coverage& o) {
        saw_empty += o.saw_empty;
        saw_full += o.saw_full;
        saw_inflight_full += o.saw_inflight_full;
        saw_push_take_done += o.saw_push_take_done;
        saw_take_done += o.saw_take_done;
        saw_back_to_back_completion += o.saw_back_to_back_completion;
        saw_take_blocked_by_inflight_full += o.saw_take_blocked_by_inflight_full;
        saw_frozen += o.saw_frozen;
    }
};

// Runs a stream of requested operations, resolving each against the legality
// preconditions (a push is dropped while full, a take without a view or with a
// full in-flight queue, a completion with no retire view) so the ACCEPTED
// stream is a deterministic function of the requests alone — independent of how
// many stalled cycles were injected. That is what makes the freeze twin exact.
//
// It also carries the ordering scoreboard: every accepted push is appended to
// an arrival-order list and every observed completion must match its front.
template <class Dut>
std::vector<Cycle> run_requests(unsigned depth, unsigned inflight_depth,
                                const std::vector<Request>& requests,
                                uint32_t stall_seed, unsigned stall_pct,
                                const char* tag, Coverage* cov = nullptr) {
    Tb<Dut> tb(depth, inflight_depth);
    Rng rng(stall_seed);
    std::vector<Cycle> trace;
    trace.reserve(requests.size() + 1);
    trace.push_back(tb.out());

    std::deque<Cmd> expected;  // accepted, not yet completed, in arrival order
    bool previous_completion = false;

    for (const Request& req : requests) {
        Stim stim;
        stim.push = req.push && !tb.full();
        stim.cmd = req.cmd;
        stim.take = req.take && tb.seq_valid() && !tb.inflight_full();
        stim.done = req.done && tb.head_valid();

        if (cov != nullptr) {
            cov->saw_empty += tb.size() == 0 ? 1 : 0;
            cov->saw_full += tb.full() ? 1 : 0;
            cov->saw_inflight_full += tb.inflight_full() ? 1 : 0;
            cov->saw_push_take_done +=
                (stim.push && stim.take && stim.done) ? 1 : 0;
            cov->saw_take_done += (stim.take && stim.done) ? 1 : 0;
            cov->saw_take_blocked_by_inflight_full +=
                (req.take && tb.seq_valid() && tb.inflight_full()) ? 1 : 0;
        }

        if (stall_pct > 0 && rng.chance(stall_pct)) {
            const unsigned burst = 1 + rng.below(12);
            if (cov != nullptr) {
                cov->saw_frozen += burst;
            }
            for (unsigned i = 0; i < burst; i++) {
                tb.cycle(stim, true, tag);
                // The pulse is freeze-gated: a held completion presents nothing
                // until the stall clears, however long the burst.
                if (tb.comp_valid()) {
                    FAIL("completion presented on a frozen cycle at " << tag
                         << " cycle " << tb.cycles());
                }
            }
        }
        tb.cycle(stim, false, tag);
        trace.push_back(tb.out());

        if (stim.push) {
            expected.push_back(stim.cmd);
        }
        if (tb.comp_valid()) {
            if (expected.empty()) {
                FAIL("completion with nothing accepted and outstanding at "
                     << tag << " cycle " << tb.cycles());
            }
            const Cmd want = expected.front();
            expected.pop_front();
            if (tb.comp_warp() != want.warp ||
                tb.comp_op() != static_cast<unsigned>(want.op)) {
                FAIL("completion out of arrival order at " << tag << " cycle "
                     << tb.cycles() << ": expected " << want.str() << " got w"
                     << tb.comp_warp() << "/" << op_name(tb.comp_op()));
            }
            if (cov != nullptr && previous_completion) {
                cov->saw_back_to_back_completion++;
            }
            previous_completion = true;
        } else {
            previous_completion = false;
        }

        // The two views' coherence: everything in flight is also counted by the
        // occupancy accessor, and the in-flight population never passes its
        // capacity.
        if (tb.size() > depth) {
            FAIL("size_q past DEPTH at " << tag << " cycle " << tb.cycles());
        }
        if (tb.full() != (tb.size() == depth)) {
            FAIL("full_q disagrees with size_q at " << tag << " cycle "
                 << tb.cycles());
        }
    }
    return trace;
}

inline void require_traces_identical(const std::vector<Cycle>& a,
                                     const std::vector<Cycle>& b,
                                     const char* what) {
    if (a.size() != b.size()) {
        FAIL(what << ": trace lengths differ (" << a.size() << " vs " << b.size()
             << ")");
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (!a[i].matches(b[i])) {
            FAIL(what << ": diverged at accepted cycle " << i << ": "
                 << a[i].str() << " vs " << b[i].str());
        }
    }
    REQUIRE(!a.empty());
}

// No loss, no duplication, no reordering, under a random legal storm across all
// three ports with freeze bursts folded in.
template <class Dut>
void scenario_soak(unsigned depth, unsigned inflight_depth, uint32_t seed,
                   unsigned push_pct, unsigned take_pct, unsigned done_pct,
                   unsigned stall_pct, unsigned n, Coverage* cov) {
    const std::vector<Request> requests =
        gen_requests(seed, n, push_pct, take_pct, done_pct);
    const std::vector<Cycle> trace = run_requests<Dut>(
        depth, inflight_depth, requests, seed ^ 0x9E3779B9u, stall_pct, "soak",
        cov);
    REQUIRE(trace.size() == requests.size() + 1);
}

inline void require_soak_coverage(const Coverage& cov) {
    REQUIRE(cov.saw_empty > 0);
    REQUIRE(cov.saw_full > 0);
    REQUIRE(cov.saw_inflight_full > 0);
    REQUIRE(cov.saw_push_take_done > 0);
    REQUIRE(cov.saw_take_done > 0);
    REQUIRE(cov.saw_back_to_back_completion > 0);
    REQUIRE(cov.saw_take_blocked_by_inflight_full > 0);
    REQUIRE(cov.saw_frozen > 0);
}

// The freeze twin: the same accepted stimulus run with and without freeze
// bursts must produce byte-identical per-accepted-cycle traces. Combined with
// the per-cycle hold check inside Tb::cycle, this pins both halves of the
// contract — a frozen cycle changes nothing, and a resumed cycle behaves as if
// the freeze never happened.
template <class Dut>
void scenario_freeze_twin(unsigned depth, unsigned inflight_depth, uint32_t seed,
                          unsigned n) {
    const std::vector<Request> requests = gen_requests(seed, n, 55, 50, 45);
    const std::vector<Cycle> no_freeze = run_requests<Dut>(
        depth, inflight_depth, requests, seed, 0, "freeze twin: reference");
    for (unsigned stall_pct : {15u, 50u, 90u}) {
        const std::vector<Cycle> frozen = run_requests<Dut>(
            depth, inflight_depth, requests, seed ^ (stall_pct * 2654435761u),
            stall_pct, "freeze twin: with freeze bursts");
        INFO("stall_pct " << stall_pct);
        require_traces_identical(no_freeze, frozen, "freeze twin");
    }
}

// The occupancy accessors in their documented consumer shape.
//
// size_q counts every accepted, not-yet-completed op WHEREVER IT SITS, so the
// scheduler's section 4.3 gate protects the arrival queue as well: the sweep
// below parks ops in the in-flight queue, where an implementation that counted
// only the arrival queue would report room that does not exist.
template <class Dut>
void scenario_occupancy(unsigned depth, unsigned inflight_depth) {
    // (a) the transfer cycle: a take moves an op between queues and changes
    // nothing about how many are outstanding.
    {
        Tb<Dut> tb(depth, inflight_depth);
        tb.accept(make_cmd(0, Op::TMMA, 0), "accept");
        REQUIRE(tb.size() == 1u);
        tb.take("take: the transfer cycle");
        REQUIRE(tb.size() == 1u);
        tb.idle(3, "in flight");
        REQUIRE(tb.size() == 1u);
        tb.complete("retire");
        REQUIRE(tb.size() == 0u);
    }

    // (b) full_q is exact at DEPTH with the population SPLIT across the two
    // queues: take every op into flight as it arrives until the in-flight queue
    // fills, so the arrival queue holds at most one entry the whole time.
    {
        Tb<Dut> tb(depth, inflight_depth);
        unsigned accepted = 0;
        while (accepted < inflight_depth && accepted < depth) {
            tb.accept(make_cmd(accepted, Op::TMMA, accepted % 4), "accept");
            accepted++;
            tb.take("park in flight");
        }
        REQUIRE(tb.size() == accepted);
        while (accepted < depth) {
            REQUIRE_FALSE(tb.full());
            tb.accept(make_cmd(accepted, Op::TMEMZ, accepted % 4), "accept");
            accepted++;
            REQUIRE(tb.size() == accepted);
        }
        REQUIRE(tb.full());
        REQUIRE(tb.size() == depth);
        // full_q stays asserted while nothing retires, and clears one cycle
        // after the first retirement.
        tb.idle(3, "held at full");
        REQUIRE(tb.full());
        tb.complete("retire one");
        REQUIRE_FALSE(tb.full());
        REQUIRE(tb.size() == depth - 1);
    }

    // (c) pushes_q counts accepted pushes and WRAPS. The counter is one bit
    // wider than DEPTH needs, so the run below laps it several times and the
    // documented modular identity is checked on every cycle.
    {
        Tb<Dut> tb(depth, inflight_depth);
        const unsigned pw = clog2(depth + 1) + 1;
        const uint64_t pmask = (uint64_t{1} << pw) - 1;
        uint64_t accepted_total = 0;
        bool wrapped = false;
        uint64_t previous = tb.pushes();
        const unsigned laps = 4;
        while (accepted_total < (uint64_t{1} << pw) * laps) {
            if (!tb.full()) {
                tb.accept(make_cmd(static_cast<unsigned>(accepted_total),
                                   Op::TMMA, 0),
                          "wrap sweep accept");
                accepted_total++;
            } else if (tb.seq_valid() && !tb.inflight_full()) {
                tb.take("wrap sweep take");
            } else if (tb.head_valid()) {
                tb.complete("wrap sweep retire");
            } else {
                tb.idle(1, "wrap sweep idle");
            }
            if (tb.pushes() < previous) {
                wrapped = true;
            }
            previous = tb.pushes();
            if (tb.pushes() != (accepted_total & pmask)) {
                FAIL("pushes_q lost a push: accepted " << accepted_total
                     << " pushes_q " << tb.pushes());
            }
        }
        REQUIRE(wrapped);
    }
}

}  // namespace tensor_cmd_fe_tb

#endif  // RTL_TB_TENSOR_CMD_FE_TB_TENSOR_CMD_FE_COMMON_H_
