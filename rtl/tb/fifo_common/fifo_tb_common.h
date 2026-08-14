// Shared L1 harness for the three show-ahead FIFOs in rtl/common/. fifo_ram,
// fifo_reg and fifo_mlab publish the identical parameter list, port list and
// contract, so every scenario here is templated on the Verilated model class
// and runs unchanged against any of them — which is itself part of the
// contract being tested (a queue must be re-pointable between the modules by
// changing the module name alone).
//
// REFERENCE MODEL. Ref below is the contract restated as a queue, written from
// the siblings' headers and nothing else: it has no skid slot, no read bus, no
// register file, no ring. The two 1-cycle latency clauses are encoded in
// the single fact that a step() applies the pop, then the push, then republishes
// the new front as the registered head. So a DUT that took two cycles to expose
// a pushed entry on an empty FIFO, or two cycles to promote entry #2 after a
// pop, mismatches on the very next cycle — the model IS the latency check, not
// a value-only oracle.
//
// FREEZE. step() returns immediately on a stalled cycle, so the model's outputs
// hold. Every stalled cycle driven at the DUT is therefore a positive check
// that the DUT held too.
//
// COMBINATIONAL-PATH CHECK. Every cycle applies its inputs, evaluates at the
// low clock phase, and requires that no registered output moved before the
// edge. That is the REGISTERED-head half of the contract, checked on every
// cycle of every scenario rather than once.
//
// INTERFACE LEGALITY. The contract declares `push` while full and `pop` while
// the head is invalid to be undefined behavior, deliberately unguarded. The
// harness refuses to drive either — a scenario that tries is a bug in the
// scenario, and is reported as one.
#ifndef RTL_TB_FIFO_COMMON_FIFO_TB_COMMON_H_
#define RTL_TB_FIFO_COMMON_FIFO_TB_COMMON_H_

#include "catch.hpp"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <sstream>
#include <string>
#include <vector>

namespace fifo_tb {

// $clog2: ceil(log2(n)), with clog2(1) == 0.
inline unsigned clog2(unsigned n) {
    unsigned r = 0;
    while ((1u << r) < n) {
        r++;
    }
    return r;
}

inline uint64_t width_mask(unsigned width) {
    return width >= 64 ? ~uint64_t{0} : ((uint64_t{1} << width) - 1);
}

// Free-running push counter width, from the port declaration
// `output logic [$clog2(DEPTH+1):0] pushes_q`.
inline unsigned pushes_width(unsigned depth) { return clog2(depth + 1) + 1; }

// Scale knob for the soak lengths (all tier-1 budgeted; crank for a long run).
inline double soak_scale() {
    const char* env = std::getenv("RTL_TB_SOAK_SCALE");
    if (env == nullptr) {
        return 1.0;
    }
    const double v = std::atof(env);
    return v > 0.0 ? v : 1.0;
}

inline uint32_t seed_from_env(uint32_t fallback) {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : fallback;
}

// Verilator sizes a port to its declared width (CData / SData / IData / QData),
// so the payload assignment has to narrow to whatever the model chose.
template <class T>
inline void assign_port(T& dst, uint64_t value) {
    dst = static_cast<T>(value);
}

// Deterministic PRNG, so the TB carries no <random> implementation dependence
// across toolchains.
class Rng {
 public:
    explicit Rng(uint32_t seed) : state_(seed | 1u) {}
    uint32_t next() {
        state_ = state_ * 1664525u + 1013904223u;
        return state_;
    }
    // Uniform on [0, n).
    unsigned below(unsigned n) { return static_cast<unsigned>(next() % n); }
    // True with probability pct/100.
    bool chance(unsigned pct) { return below(100) < pct; }
    uint64_t data(unsigned width) {
        const uint64_t hi = static_cast<uint64_t>(next()) << 32;
        return (hi | next()) & width_mask(width);
    }

 private:
    uint32_t state_;
};

// The registered outputs, as visible during one cycle.
struct Snap {
    bool head_valid = false;
    uint64_t head_data = 0;
    bool full = false;
    unsigned size = 0;
    uint64_t pushes = 0;

    // head_data is a no-reset register by contract, only meaningful under
    // head_valid; comparing it while invalid would compare X-fill garbage.
    bool matches(const Snap& o) const {
        if (head_valid != o.head_valid || full != o.full || size != o.size
            || pushes != o.pushes) {
            return false;
        }
        return !head_valid || head_data == o.head_data;
    }

    std::string str() const {
        std::ostringstream os;
        os << "{head_valid=" << head_valid << " head_data=0x" << std::hex << head_data
           << std::dec << " full=" << full << " size=" << size << " pushes=" << pushes
           << "}";
        return os.str();
    }
};

// The contract as a queue. Nothing here knows how the storage is organized.
class Ref {
 public:
    Ref(unsigned width, unsigned depth)
        : depth_(depth),
          data_mask_(width_mask(width)),
          pushes_mask_(width_mask(pushes_width(depth))) {}

    void reset() {
        q_.clear();
        out_ = Snap{};
    }

    void step(bool push, uint64_t data, bool pop, bool stall) {
        if (stall) {
            return;  // a frozen cycle accepts nothing and changes nothing
        }
        if (pop) {
            q_.pop_front();
        }
        if (push) {
            q_.push_back(data & data_mask_);
            out_.pushes = (out_.pushes + 1) & pushes_mask_;
        }
        out_.size = static_cast<unsigned>(q_.size());
        out_.full = (out_.size == depth_);
        out_.head_valid = !q_.empty();
        if (out_.head_valid) {
            out_.head_data = q_.front();  // show-ahead: the new front, next cycle
        }
    }

    const Snap& out() const { return out_; }
    bool head_valid() const { return out_.head_valid; }
    uint64_t head_data() const { return out_.head_data; }
    bool full() const { return out_.full; }
    unsigned size() const { return out_.size; }
    uint64_t pushes() const { return out_.pushes; }
    const std::deque<uint64_t>& contents() const { return q_; }

 private:
    unsigned depth_;
    uint64_t data_mask_;
    uint64_t pushes_mask_;
    std::deque<uint64_t> q_;
    Snap out_;
};

// One DUT + its reference, checked every cycle.
template <class Dut>
class Tb {
 public:
    Tb(unsigned width, unsigned depth)
        : width_(width), depth_(depth), ref_(width, depth) {
        reset();
    }

    unsigned width() const { return width_; }
    unsigned depth() const { return depth_; }
    uint64_t cycles() const { return cycles_; }
    const Ref& ref() const { return ref_; }
    const Snap& out() const { return last_; }
    bool head_valid() const { return last_.head_valid; }
    uint64_t head_data() const { return last_.head_data; }
    unsigned size() const { return last_.size; }
    bool full() const { return last_.full; }
    uint64_t pushes() const { return last_.pushes; }

    void reset() {
        dut_.rst_n = 0;
        dut_.push = 0;
        dut_.pop = 0;
        dut_.stall = 0;
        dut_.push_data = 0;
        dut_.clk = 0;
        dut_.eval();
        raw_tick();
        raw_tick();
        dut_.rst_n = 1;
        ref_.reset();
        last_ = sample();
        check("reset release");
    }

    // One clock with the given stimulus. Checks the no-combinational-path
    // claim before the edge and the full output contract after it.
    void cycle(bool push, uint64_t data, bool pop, bool stall, const char* tag) {
        if (push && last_.full) {
            FAIL("scenario bug: push driven while full_q (undefined by contract), "
                 << tag << " at cycle " << cycles_);
        }
        if (pop && !last_.head_valid) {
            FAIL("scenario bug: pop driven while !head_valid_q (undefined by "
                 "contract), " << tag << " at cycle " << cycles_);
        }
        dut_.push = push ? 1 : 0;
        dut_.pop = pop ? 1 : 0;
        dut_.stall = stall ? 1 : 0;
        // Verilator's input convention: the caller keeps values inside the
        // declared port width. A DUT whose datapath is a whole-word register
        // copy (fifo_mlab's bypass arm) would otherwise carry the
        // out-of-range bits straight to the head.
        assign_port(dut_.push_data, data & width_mask(width_));

        dut_.clk = 0;
        dut_.eval();
        const Snap mid = sample();
        if (!mid.matches(last_)) {
            FAIL("combinational path from an input to a registered output at "
                 << tag << " cycle " << cycles_ << ": before " << last_.str()
                 << " after applying inputs " << mid.str());
        }
        dut_.clk = 1;
        dut_.eval();

        ref_.step(push, data, pop, stall);
        cycles_++;
        last_ = sample();
        check(tag);
    }

    void push_cycle(uint64_t data, const char* tag) { cycle(true, data, false, false, tag); }
    void pop_cycle(const char* tag) { cycle(false, 0, true, false, tag); }
    void idle(int n, const char* tag) {
        for (int i = 0; i < n; i++) {
            cycle(false, 0, false, false, tag);
        }
    }

    // Fill from empty with `n` back-to-back pushes of consecutive payloads.
    void fill(unsigned n, uint64_t base, const char* tag) {
        for (unsigned i = 0; i < n; i++) {
            push_cycle(base + i, tag);
        }
    }

 private:
    Snap sample() const {
        Snap s;
        s.head_valid = dut_.head_valid_q != 0;
        s.head_data = static_cast<uint64_t>(dut_.head_data_q);
        s.full = dut_.full_q != 0;
        s.size = static_cast<unsigned>(dut_.size_q);
        s.pushes = static_cast<uint64_t>(dut_.pushes_q);
        return s;
    }

    void raw_tick() {
        dut_.clk = 0;
        dut_.eval();
        dut_.clk = 1;
        dut_.eval();
    }

    void check(const char* tag) {
        if (!last_.matches(ref_.out())) {
            FAIL("output mismatch at " << tag << " cycle " << cycles_
                 << " (WIDTH=" << width_ << " DEPTH=" << depth_ << ")"
                 << ": expected " << ref_.out().str() << " got " << last_.str());
        }
        checks_++;
    }

    unsigned width_;
    unsigned depth_;
    Dut dut_;
    Ref ref_;
    Snap last_;
    uint64_t cycles_ = 0;
    uint64_t checks_ = 0;
};

// ---------------------------------------------------------------------------
// Randomized stimulus, shared by the soak, the freeze twin and the equivalence
// cross-check so all three drive the identical operation stream.
// ---------------------------------------------------------------------------

struct Op {
    bool push = false;
    uint64_t data = 0;
    bool pop = false;
};

// `push_pct` / `pop_pct` set the density; heavy densities drive push and pop
// together most cycles, which is where the same-cycle corners live.
inline std::vector<Op> gen_ops(uint32_t seed, unsigned n, unsigned width,
                               unsigned push_pct, unsigned pop_pct) {
    Rng rng(seed);
    std::vector<Op> ops;
    ops.reserve(n);
    for (unsigned i = 0; i < n; i++) {
        Op op;
        op.push = rng.chance(push_pct);
        op.pop = rng.chance(pop_pct);
        op.data = rng.data(width);
        ops.push_back(op);
    }
    return ops;
}

// Runs a stream of requested operations, resolving each against the legality
// preconditions (a push is dropped while full, a pop while empty) so the
// ACCEPTED stream is a deterministic function of the ops alone — independent
// of how many stalled cycles were injected. That is what makes the freeze-twin
// and cross-module comparisons exact.
//
// What a randomized run actually reached. A soak that never filled the queue,
// never drained it, and never issued a same-cycle push+pop has not exercised
// the contract however long it ran — the counters below turn that from an
// assumption into an assertion.
struct Coverage {
    uint64_t saw_empty = 0;
    uint64_t saw_full = 0;
    uint64_t saw_push_pop = 0;
    uint64_t saw_pop_at_2plus = 0;
    uint64_t saw_push_at_max = 0;  // a push accepted at occupancy DEPTH-1
    uint64_t saw_frozen = 0;

    void merge(const Coverage& o) {
        saw_empty += o.saw_empty;
        saw_full += o.saw_full;
        saw_push_pop += o.saw_push_pop;
        saw_pop_at_2plus += o.saw_pop_at_2plus;
        saw_push_at_max += o.saw_push_at_max;
        saw_frozen += o.saw_frozen;
    }
};

// `stall_pct` > 0 injects freeze bursts of 1..12 cycles ahead of each accepted
// cycle, holding the stimulus across them. `record_every_cycle` extends the
// returned trace to the frozen cycles as well, for comparisons that must be
// cycle-identical rather than accepted-cycle-identical.
template <class Dut>
std::vector<Snap> run_ops(unsigned width, unsigned depth, const std::vector<Op>& ops,
                          uint32_t stall_seed, unsigned stall_pct, const char* tag,
                          bool record_every_cycle = false, Coverage* cov = nullptr) {
    Tb<Dut> tb(width, depth);
    Rng rng(stall_seed);
    std::vector<Snap> trace;
    trace.reserve(ops.size() + 1);
    trace.push_back(tb.out());
    for (const Op& op : ops) {
        const bool do_push = op.push && !tb.full();
        const bool do_pop = op.pop && tb.head_valid();
        if (cov != nullptr) {
            cov->saw_empty += tb.size() == 0 ? 1 : 0;
            cov->saw_full += tb.full() ? 1 : 0;
            cov->saw_push_pop += (do_push && do_pop) ? 1 : 0;
            cov->saw_pop_at_2plus += (do_pop && tb.size() >= 2) ? 1 : 0;
            cov->saw_push_at_max += (do_push && tb.size() == depth - 1) ? 1 : 0;
        }
        if (stall_pct > 0 && rng.chance(stall_pct)) {
            const unsigned burst = 1 + rng.below(12);
            if (cov != nullptr) {
                cov->saw_frozen += burst;
            }
            for (unsigned i = 0; i < burst; i++) {
                tb.cycle(do_push, op.data, do_pop, true, tag);
                if (record_every_cycle) {
                    trace.push_back(tb.out());
                }
            }
        }
        tb.cycle(do_push, op.data, do_pop, false, tag);
        trace.push_back(tb.out());
    }
    return trace;
}

inline void require_traces_identical(const std::vector<Snap>& a, const std::vector<Snap>& b,
                                     const char* what) {
    if (a.size() != b.size()) {
        FAIL(what << ": trace lengths differ (" << a.size() << " vs " << b.size() << ")");
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (!a[i].matches(b[i])) {
            FAIL(what << ": diverged at accepted cycle " << i << ": " << a[i].str()
                 << " vs " << b[i].str());
        }
    }
    REQUIRE(a.size() > 0);
}

// ---------------------------------------------------------------------------
// Scenarios. Each is a named adversarial target from the show-ahead contract.
// ---------------------------------------------------------------------------

// Post-reset state, and the fact that reset dominates a pending push.
template <class Dut>
void scenario_reset(unsigned width, unsigned depth) {
    Tb<Dut> tb(width, depth);
    REQUIRE_FALSE(tb.head_valid());
    REQUIRE_FALSE(tb.full());
    REQUIRE(tb.size() == 0u);
    REQUIRE(tb.pushes() == 0u);
    // An idle FIFO stays put: no spontaneous head, no counter drift.
    tb.idle(8, "post-reset idle");
    REQUIRE_FALSE(tb.head_valid());
    REQUIRE(tb.size() == 0u);
    REQUIRE(tb.pushes() == 0u);
}

// Latency clause 1: a push accepted at T on an EMPTY FIFO shows at the head
// during T+1. Checked at occupancy exactly 0, both straight out of reset and
// after draining back to empty. A DUT that routed the push through its storage
// instead of the bypass would show the head a cycle (or more) late.
template <class Dut>
void scenario_push_to_head_one_cycle(unsigned width, unsigned depth) {
    Tb<Dut> tb(width, depth);
    const uint64_t mask = width_mask(width);

    // (a) immediately after reset.
    REQUIRE_FALSE(tb.head_valid());
    tb.push_cycle(0xA5A5A5A5ull, "push on empty, straight from reset");
    REQUIRE(tb.head_valid());
    REQUIRE(tb.head_data() == (0xA5A5A5A5ull & mask));
    REQUIRE(tb.size() == 1u);

    // (b) after draining back to empty. The bypass must re-arm; a DUT that
    // only bypassed once out of reset fails here.
    tb.pop_cycle("drain to empty");
    REQUIRE_FALSE(tb.head_valid());
    tb.push_cycle(0x5A5A5A5Aull, "push on empty, immediately after draining");
    REQUIRE(tb.head_valid());
    REQUIRE(tb.head_data() == (0x5A5A5A5Aull & mask));

    // (c) after the storage has actually been used: fill to capacity, drain,
    // then push on empty again. This is the case where a stale read pointer or
    // an unretired storage entry would surface at the head instead of the
    // bypassed datum.
    tb.pop_cycle("drain to empty");
    tb.fill(depth, 0x100, "fill to full");
    REQUIRE(tb.full());
    for (unsigned i = 0; i < depth; i++) {
        tb.pop_cycle("drain full FIFO");
    }
    REQUIRE_FALSE(tb.head_valid());
    tb.push_cycle(0xDEADBEEFull, "push on empty after a full fill/drain");
    REQUIRE(tb.head_valid());
    REQUIRE(tb.head_data() == (0xDEADBEEFull & mask));

    // (d) a push accepted on an empty FIFO one cycle after a pop emptied it.
    tb.pop_cycle("drain to empty");
    tb.push_cycle(0x1234ull, "push on the cycle after empty");
    REQUIRE(tb.head_data() == (0x1234ull & mask));
    tb.pop_cycle("drain to empty");
}

// Latency clause 2: a pop accepted at T while size_q >= 2 shows entry #2 at the
// head during T+1, in EVERY case. The three sub-cases below are the three
// places entry #2 can physically be in fifo_ram (skid slot / RAM read bus /
// arriving with a same-cycle bypass); they are ordinary legal stimulus for
// fifo_reg, which reaches the same head in the same cycle by shifting, and for
// fifo_mlab, which reaches it through the ring's asynchronous read.
template <class Dut>
void scenario_pop_to_next_head_one_cycle(unsigned width, unsigned depth) {
    const uint64_t mask = width_mask(width);

    // (a) entry #2 in the slot directly behind the head: two back-to-back
    // pushes from empty.
    {
        Tb<Dut> tb(width, depth);
        tb.push_cycle(0x11, "push A");
        tb.push_cycle(0x22, "push B");
        REQUIRE(tb.size() == 2u);
        REQUIRE(tb.head_data() == (0x11ull & mask));
        tb.pop_cycle("pop A at occupancy 2");
        REQUIRE(tb.head_valid());                        // no bubble
        REQUIRE(tb.head_data() == (0x22ull & mask));     // and the right entry
    }

    // (b) entry #2 in flight out of the backing storage: three back-to-back
    // pushes from empty put the third entry into the RAM, and the first pop
    // leaves the second entry on the read bus with the slot behind the head
    // empty. The pop that follows must still promote it in one cycle.
    {
        Tb<Dut> tb(width, depth);
        tb.push_cycle(0x31, "push A");
        tb.push_cycle(0x32, "push B");
        tb.push_cycle(0x33, "push C");
        REQUIRE(tb.size() == 3u);
        tb.pop_cycle("pop A at occupancy 3");
        REQUIRE(tb.head_data() == (0x32ull & mask));
        tb.pop_cycle("pop B with entry #2 off the storage read path");
        REQUIRE(tb.head_valid());
        REQUIRE(tb.head_data() == (0x33ull & mask));
    }

    // (c) the dual-insert corner: a push arriving on exactly the cycle a datum
    // is captured off the storage read path, with both output slots free. Both
    // must land, oldest first.
    {
        Tb<Dut> tb(width, depth);
        tb.push_cycle(0x41, "push A");
        tb.push_cycle(0x42, "push B");
        tb.push_cycle(0x43, "push C");
        tb.pop_cycle("pop A, leaving entry #2 on the read path");
        REQUIRE(tb.size() == 2u);
        tb.cycle(true, 0x44, true, false, "same-cycle push D + pop B (dual insert)");
        REQUIRE(tb.size() == 2u);
        REQUIRE(tb.head_valid());
        REQUIRE(tb.head_data() == (0x43ull & mask));     // C promoted in 1 cycle
        tb.pop_cycle("pop C");
        REQUIRE(tb.head_data() == (0x44ull & mask));     // D was not reordered
        tb.pop_cycle("pop D");
        REQUIRE_FALSE(tb.head_valid());
    }

    // (d) entry #2 deep in the storage: fill to capacity, then pop at every
    // occupancy from DEPTH down to 2 and require the head to advance each time.
    {
        Tb<Dut> tb(width, depth);
        tb.fill(depth, 0x500, "fill to full");
        for (unsigned i = 0; i < depth - 1; i++) {
            tb.pop_cycle("pop while occupancy >= 2");
            REQUIRE(tb.head_valid());
            REQUIRE(tb.head_data() == ((0x500ull + i + 1) & mask));
        }
    }
}

// The aggregate zero-bubble check: fill to capacity, then drain one entry per
// cycle for DEPTH consecutive cycles. Any extra latency anywhere in the storage
// read path shows up as a cycle where head_valid_q drops mid-drain.
template <class Dut>
void scenario_full_rate_drain(unsigned width, unsigned depth) {
    Tb<Dut> tb(width, depth);
    const uint64_t mask = width_mask(width);
    // Fill at full rate too: one accepted push per cycle, no gaps.
    for (unsigned i = 0; i < depth; i++) {
        REQUIRE_FALSE(tb.full());
        tb.push_cycle(0x1000 + i, "full-rate fill");
    }
    REQUIRE(tb.full());
    REQUIRE(tb.size() == depth);

    for (unsigned i = 0; i < depth; i++) {
        REQUIRE(tb.head_valid());                                   // no bubble
        REQUIRE(tb.head_data() == ((0x1000ull + i) & mask));        // in order
        tb.pop_cycle("full-rate drain");
    }
    REQUIRE_FALSE(tb.head_valid());
    REQUIRE(tb.size() == 0u);

    // Immediately refill at full rate: the drained FIFO must accept DEPTH
    // entries back-to-back with no recovery cycles.
    for (unsigned i = 0; i < depth; i++) {
        REQUIRE_FALSE(tb.full());
        tb.push_cycle(0x2000 + i, "full-rate refill");
    }
    REQUIRE(tb.full());
    for (unsigned i = 0; i < depth; i++) {
        REQUIRE(tb.head_data() == ((0x2000ull + i) & mask));
        tb.pop_cycle("full-rate second drain");
    }
}

// Same-cycle push and pop at every occupancy the contract permits it.
//
// Occupancy 0 is EXCLUDED: a pop with an invalid head is undefined by the
// contract, so the harness must not drive it. The top of the range is
// DEPTH-1 rather than DEPTH for the same reason on the push side — `push`
// while `full_q` is undefined even when a pop retires an entry the same cycle.
template <class Dut>
void scenario_same_cycle_push_pop(unsigned width, unsigned depth) {
    const uint64_t mask = width_mask(width);
    for (unsigned occ = 1; occ <= depth - 1; occ++) {
        // Only the interesting occupancies at large DEPTH: the low end, the
        // boundary where the output path overflows into storage, and the top.
        if (occ > 5 && occ + 2 < depth && occ != depth / 2) {
            continue;
        }
        Tb<Dut> tb(width, depth);
        std::deque<uint64_t> expect;
        for (unsigned i = 0; i < occ; i++) {
            expect.push_back((0x3000ull + i) & mask);
        }
        tb.fill(occ, 0x3000, "build occupancy");
        REQUIRE(tb.size() == occ);
        REQUIRE_FALSE(tb.full());

        INFO("occupancy " << occ);
        const uint64_t first = (0x7F00ull + occ) & mask;
        tb.cycle(true, first, true, false, "same-cycle push+pop");
        expect.pop_front();
        expect.push_back(first);
        REQUIRE(tb.size() == occ);                                  // net zero
        REQUIRE(tb.head_valid());
        REQUIRE(tb.head_data() == expect.front());                  // advanced by one

        // Sustained: hold the occupancy with push+pop every cycle for a few
        // laps of the whole queue, then drain and check the order end to end.
        for (unsigned i = 0; i < 3 * depth; i++) {
            const uint64_t d = (0x9000ull + i) & mask;
            tb.cycle(true, d, true, false, "sustained same-cycle push+pop");
            expect.pop_front();
            expect.push_back(d);
            REQUIRE(tb.size() == occ);
            REQUIRE(tb.head_data() == expect.front());
        }
        while (tb.head_valid()) {
            REQUIRE(tb.head_data() == expect.front());
            expect.pop_front();
            tb.pop_cycle("drain after sustained push+pop");
        }
        REQUIRE(expect.empty());
    }

    // At full, a pop is the only legal action; the entry it makes room for may
    // be pushed on the very next cycle (full_q has fallen by then).
    {
        Tb<Dut> tb(width, depth);
        tb.fill(depth, 0x4000, "fill to full");
        REQUIRE(tb.full());
        tb.pop_cycle("pop at full");
        REQUIRE_FALSE(tb.full());
        REQUIRE(tb.size() == depth - 1);
        tb.cycle(true, 0xBEEF, true, false, "push+pop the cycle after full");
        REQUIRE(tb.size() == depth - 1);
        REQUIRE(tb.head_data() == ((0x4002ull) & mask));
    }
}

// Randomized no-loss / no-duplicate / in-order soak. The reference model is a
// queue, so a dropped, duplicated or reordered entry is a head-data mismatch on
// the cycle it would surface.
template <class Dut>
void scenario_soak(unsigned width, unsigned depth, uint32_t seed, unsigned push_pct,
                   unsigned pop_pct, unsigned stall_pct, unsigned n_ops, Coverage* cov) {
    const std::vector<Op> ops = gen_ops(seed, n_ops, width, push_pct, pop_pct);
    const std::vector<Snap> trace =
        run_ops<Dut>(width, depth, ops, seed ^ 0x9E3779B9u, stall_pct, "soak", false, cov);
    REQUIRE(trace.size() == ops.size() + 1);
}

// The vacuity self-check for the randomized runs: a soak that never reached
// these states proved nothing, however many cycles it burned.
inline void require_soak_coverage(const Coverage& cov) {
    REQUIRE(cov.saw_empty > 0);
    REQUIRE(cov.saw_full > 0);
    REQUIRE(cov.saw_push_pop > 0);
    REQUIRE(cov.saw_pop_at_2plus > 0);
    REQUIRE(cov.saw_push_at_max > 0);
    REQUIRE(cov.saw_frozen > 0);
}

// Freeze discipline, strongest form: the same accepted stimulus run with and
// without stall bursts must produce byte-identical per-accepted-cycle output
// traces. Combined with the per-cycle hold check inside Tb::cycle (the
// reference model is a no-op on a stalled cycle, so the DUT must hold too),
// this pins both halves of the contract: a frozen cycle changes nothing, and a
// resumed cycle behaves as if the freeze never happened.
template <class Dut>
void scenario_freeze_twin(unsigned width, unsigned depth, uint32_t seed, unsigned n_ops) {
    const std::vector<Op> ops = gen_ops(seed, n_ops, width, 55, 45);
    const std::vector<Snap> no_freeze =
        run_ops<Dut>(width, depth, ops, seed, 0, "freeze twin: no-freeze reference");
    // Burst lengths are 1..12 cycles inside run_ops; the probability sweep
    // moves from occasional freezes to a mostly-frozen line.
    for (unsigned stall_pct : {15u, 50u, 90u}) {
        const std::vector<Snap> frozen =
            run_ops<Dut>(width, depth, ops, seed ^ (stall_pct * 2654435761u), stall_pct,
                         "freeze twin: with freeze bursts");
        INFO("stall_pct " << stall_pct);
        require_traces_identical(no_freeze, frozen, "freeze twin");
    }
}

// Occupancy accessors in their documented consumer shape (timing_discipline
// row 21(b)): a producer that counts its own issued total and derives
// in-flight = issued - pushes_q under MODULAR arithmetic, with the FIFO's push
// port a fixed pipeline distance behind the issue point. The soak runs long
// enough to wrap pushes_q many times over, so a saturating or over-wide
// counter — or a producer-side assumption that the difference is ordinary
// arithmetic — fails.
template <class Dut>
void scenario_pushes_wrap_and_inflight(unsigned width, unsigned depth, uint32_t seed,
                                       unsigned n_cycles) {
    Tb<Dut> tb(width, depth);
    Rng rng(seed);
    const unsigned pw = pushes_width(depth);
    const uint64_t pmask = width_mask(pw);

    // The producer's own free-running total, in full precision.
    uint64_t issued_total = 0;
    // Issue-to-push pipeline: an entry issued this cycle reaches the FIFO's
    // push port kIssueDelay cycles later.
    constexpr unsigned kIssueDelay = 2;
    std::deque<uint64_t> in_flight;  // payloads between issue and push
    bool wrapped = false;
    uint64_t prev_pushes = tb.pushes();

    for (unsigned c = 0; c < n_cycles; c++) {
        // The gate the accessor exists for: occupancy the producer can see
        // (pushes_q-derived) plus its own in-flight count must stay under DEPTH.
        const unsigned inflight_n = static_cast<unsigned>(in_flight.size());
        const bool may_issue = (tb.size() + inflight_n) < depth && rng.chance(70);
        const bool do_pop = tb.head_valid() && rng.chance(60);

        const bool do_push = in_flight.size() >= kIssueDelay;
        uint64_t push_data = 0;
        if (do_push) {
            push_data = in_flight.front();
        }
        // A push is only legal while !full_q; the gate above guarantees it.
        if (do_push && tb.full()) {
            FAIL("occupancy gate admitted a push while full at cycle " << c);
        }
        if (do_push) {
            in_flight.pop_front();
        }
        if (may_issue) {
            in_flight.push_back(rng.data(width));
            issued_total++;
        }

        tb.cycle(do_push, push_data, do_pop, false, "pushes_q in-flight gate");

        if (tb.pushes() < prev_pushes) {
            wrapped = true;
        }
        prev_pushes = tb.pushes();

        // The documented modular identity, checked every cycle.
        const uint64_t modular_inflight = (issued_total - tb.pushes()) & pmask;
        if (modular_inflight != in_flight.size()) {
            FAIL("modular in-flight mismatch at cycle " << c << ": issued=" << issued_total
                 << " pushes_q=" << tb.pushes() << " mask=0x" << std::hex << pmask
                 << std::dec << " -> " << modular_inflight << ", expected "
                 << in_flight.size());
        }
        if ((issued_total & pmask) != ((tb.pushes() + in_flight.size()) & pmask)) {
            FAIL("pushes_q lost a push at cycle " << c);
        }
    }
    // The wrap must actually have been exercised, or the test proved nothing
    // about the WRAPPING half of the contract.
    REQUIRE(wrapped);
    REQUIRE(issued_total > (uint64_t{1} << pw));
}

}  // namespace fifo_tb

#endif  // RTL_TB_FIFO_COMMON_FIFO_TB_COMMON_H_
