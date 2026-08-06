// tb_l1_pin_file — SMOKE coverage for rtl/core/l1_pin_file.sv, the L1 data
// cache's per-set pin ledger (spec §5.3.1 *Line pinning*, §5.3.2's
// write-through pinning and `max_outstanding_writes` cap, §5.3.3's
// unconditional write-ack drain). The unit is standalone — no cache controller
// instantiates it — and its exploration window is open, so per rtl/CLAUDE.md
// § Test-authoring timing this is the mechanical smoke gate rather than a
// directed L1 suite: a randomized command sweep against a small self-contained
// reference model, plus directed cases for each property the module header
// pins. The adversarial ladder — SVA, mutation gates, lockstep against the
// timing model's `outstanding_writes_` / `CacheTag::pinned` — is authored once
// the unit settles.
//
// THE REFERENCE is written from the module header and the spec alone, never
// from observed DUT behavior. It carries its own chain-pin vector, its own
// per-set COUNTS and its own two-stage query pipelines, and it advances by the
// same rule the hardware does: a query presented on cycle N resolves against
// the ledger as of the START of N and publishes at N+2; a set/clear/enqueue/ack
// presented on N is part of the ledger every query presented at N+1 or later
// sees, and of no query presented at N or earlier.
//
// THE REFERENCE KEEPS THE COUNT REPRESENTATION DELIBERATELY. The DUT derives
// "does any outstanding write name this set" from a FIFO of set indices (the
// acks are strictly in order, so the enqueued-but-unacked writes ARE a queue);
// the reference keeps a literal per-set integer count, which is §5.3.2's own
// wording and the sim's structure. The two are independent representations of
// the same ledger, so every cycle of every scenario is an equivalence check
// between them — which is exactly what a re-representation needs.
//
// THREE PROPERTIES CARRY THE WEIGHT HERE.
//
//   1. THE HANDOFF. §5.3.1's two pin reasons have independent lifecycles and a
//      write-allocate store miss starts both on one cycle. The continuity case
//      below walks a full chain-pin -> write-ack-pin handoff and back, and
//      asserts the query result on EVERY cycle of the window — a one-cycle gap
//      is exactly the failure that would let a line be evicted with a write in
//      flight, and only a per-cycle equality can see it.
//   2. THE UNCONDITIONAL ACK DRAIN. `wr_ack_pop == wr_ack_valid_q` is asserted
//      on every cycle of every scenario in this file, by the shared checker,
//      including under a saturated cap, a refused enqueue, both query ports
//      busy and pins being set and cleared. §5.3.3's deadlock argument is what
//      that equality IS.
//   3. THE IN-ORDER ACK CONTRACT. The DUT's queue representation rests on it:
//      the bus wrapper synthesizes one ack per write-through in command order
//      (§5.6.1) and `lsu_mem_if` pairs the retiring address through its
//      in-order issued-write-address queue, so an ack always names the set of
//      the OLDEST unacked write-through. The harness models that queue and
//      asserts the equality on every ack it drives, so no scenario in this file
//      can silently leave the contract — the stimulus-side half of the DUT's
//      "the popped head IS the acked set" invariant. The DUT-side half (that
//      the module's own head carries the same value) is not observable from a
//      port and becomes an SVA property when the unit settles; under legal
//      stimulus the two candidate clear authorities — the `wr_ack_set_q` port,
//      which the module uses, and the queue head — are indistinguishable by
//      construction, which is why the choice is argued in the module header
//      rather than tested here.
#include "catch.hpp"

#include "Vl1_pin_file.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <deque>
#include <random>
#include <string>

namespace {

// ---------------------------------------------------------------------------
// Geometry, restated from the module header / shipped defaults rather than
// read from the DUT: LINES 256, MAX_OUTSTANDING_WRITES 32.
// ---------------------------------------------------------------------------
constexpr int kLines = 256;
constexpr int kCap = 32;

#define PIN_CHECK(cond, msg)            \
    do {                                \
        const bool pin_ok = (cond);     \
        if (!pin_ok) {                  \
            FAIL(msg);                  \
        }                               \
        REQUIRE(pin_ok);                \
    } while (0)

// ---------------------------------------------------------------------------
// What one cycle presents on the DUT's input groups.
// ---------------------------------------------------------------------------
struct In {
    bool cpin_set = false;
    int cpin_set_set = 0;
    bool cpin_clr = false;
    int cpin_clr_set = 0;
    bool wq = false;
    int wq_set = 0;
    bool ack = false;
    int ack_set = 0;
    bool lu_q = false;
    int lu_set = 0;
    bool fl_q = false;
    int fl_set = 0;
};

// ---------------------------------------------------------------------------
// The reference: the ledger plus the two query pipelines, as seen DURING the
// current cycle.
// ---------------------------------------------------------------------------
struct Ref {
    std::array<bool, kLines> cpin{};
    std::array<int, kLines> wcnt{};
    int total = 0;

    struct S1 {
        bool valid = false;
        bool cpin = false;
        bool wpin = false;
    };
    struct Out {
        bool valid = false;
        bool pinned = false;
        bool chain = false;
    };
    S1 lu_s1{};
    S1 fl_s1{};
    Out lu_out{};
    Out fl_out{};

    void reset() { *this = Ref{}; }

    bool cap_stall() const { return total >= kCap; }

    void step(const In& in) {
        Ref nx = *this;

        // Stage 2 takes stage 1's contents; stage 1 samples the ledger AS OF
        // THIS CYCLE. Both edges happen together, so the order here is the
        // hardware's: read old, write new.
        if (lu_s1.valid) {
            nx.lu_out.pinned = lu_s1.cpin || lu_s1.wpin;
            nx.lu_out.chain = lu_s1.cpin;
        }
        nx.lu_out.valid = lu_s1.valid;
        if (fl_s1.valid) {
            nx.fl_out.pinned = fl_s1.cpin || fl_s1.wpin;
            nx.fl_out.chain = fl_s1.cpin;
        }
        nx.fl_out.valid = fl_s1.valid;

        nx.lu_s1.valid = in.lu_q;
        if (in.lu_q) {
            nx.lu_s1.cpin = cpin[static_cast<size_t>(in.lu_set)];
            nx.lu_s1.wpin = wcnt[static_cast<size_t>(in.lu_set)] != 0;
        }
        nx.fl_s1.valid = in.fl_q;
        if (in.fl_q) {
            nx.fl_s1.cpin = cpin[static_cast<size_t>(in.fl_set)];
            nx.fl_s1.wpin = wcnt[static_cast<size_t>(in.fl_set)] != 0;
        }

        // The write-ack pin. An enqueue and an ack naming the same set on one
        // cycle leave the count untouched.
        const bool same = in.wq && in.ack && (in.wq_set == in.ack_set);
        if (in.wq && !same) nx.wcnt[static_cast<size_t>(in.wq_set)] += 1;
        if (in.ack && !same) nx.wcnt[static_cast<size_t>(in.ack_set)] -= 1;
        if (in.wq && !in.ack) nx.total += 1;
        if (in.ack && !in.wq) nx.total -= 1;

        // The chain pin. Set wins over clear.
        if (in.cpin_clr) nx.cpin[static_cast<size_t>(in.cpin_clr_set)] = false;
        if (in.cpin_set) nx.cpin[static_cast<size_t>(in.cpin_set_set)] = true;

        *this = nx;
    }
};

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------
class Unit {
public:
    Vl1_pin_file dut;
    Ref ref;
    int64_t cycle = 0;
    // The in-order model of the enqueued-but-unacked write-throughs (§5.6.1).
    // Front = the oldest, which is the only set an ack may legally name.
    std::deque<int> order;

    Unit() {
        idle_inputs();
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < 4; i++) {
            dut.clk = 0;
            dut.eval();
            dut.clk = 1;
            dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
        ref.reset();
        cycle = 0;
    }

    void idle_inputs() {
        dut.cpin_set_valid_q = 0;
        dut.cpin_set_set_q = 0;
        dut.cpin_clr_valid_q = 0;
        dut.cpin_clr_set_q = 0;
        dut.wq_valid_q = 0;
        dut.wq_set_q = 0;
        dut.wr_ack_valid_q = 0;
        dut.wr_ack_set_q = 0;
        dut.lu_q_valid_q = 0;
        dut.lu_q_set_q = 0;
        dut.fl_q_valid_q = 0;
        dut.fl_q_set_q = 0;
    }

    void drive(const In& in) {
        idle_inputs();
        dut.cpin_set_valid_q = in.cpin_set ? 1 : 0;
        dut.cpin_set_set_q = static_cast<uint8_t>(in.cpin_set_set);
        dut.cpin_clr_valid_q = in.cpin_clr ? 1 : 0;
        dut.cpin_clr_set_q = static_cast<uint8_t>(in.cpin_clr_set);
        dut.wq_valid_q = in.wq ? 1 : 0;
        dut.wq_set_q = static_cast<uint8_t>(in.wq_set);
        dut.wr_ack_valid_q = in.ack ? 1 : 0;
        dut.wr_ack_set_q = static_cast<uint8_t>(in.ack_set);
        dut.lu_q_valid_q = in.lu_q ? 1 : 0;
        dut.lu_q_set_q = static_cast<uint8_t>(in.lu_set);
        dut.fl_q_valid_q = in.fl_q ? 1 : 0;
        dut.fl_q_set_q = static_cast<uint8_t>(in.fl_set);
    }

    void present() {
        dut.clk = 0;
        dut.eval();
    }
    void advance() {
        dut.clk = 1;
        dut.eval();
        cycle++;
    }

    void check_all(const In& in, const std::string& label) {
        // §5.3.3's rule, asserted on EVERY cycle of every scenario: one ack is
        // consumed whenever one is presented, gated by nothing at all.
        PIN_CHECK((dut.wr_ack_pop != 0) == in.ack,
                  label << ": wr_ack_pop was " << (dut.wr_ack_pop != 0)
                        << " with wr_ack_valid_q " << in.ack
                        << " — the drain is UNCONDITIONAL");
        PIN_CHECK((dut.wq_cap_stall != 0) == ref.cap_stall(),
                  label << ": wq_cap_stall was " << (dut.wq_cap_stall != 0)
                        << ", want " << ref.cap_stall());
        PIN_CHECK(static_cast<int>(dut.wr_outstanding_q) == ref.total,
                  label << ": wr_outstanding_q was "
                        << static_cast<int>(dut.wr_outstanding_q) << ", want "
                        << ref.total);
        PIN_CHECK((dut.lu_pin_valid_q != 0) == ref.lu_out.valid,
                  label << ": lu_pin_valid_q was " << (dut.lu_pin_valid_q != 0)
                        << ", want " << ref.lu_out.valid);
        if (ref.lu_out.valid) {
            PIN_CHECK((dut.lu_pinned_q != 0) == ref.lu_out.pinned,
                      label << ": lu_pinned_q was " << (dut.lu_pinned_q != 0)
                            << ", want " << ref.lu_out.pinned);
            PIN_CHECK((dut.lu_chain_pinned_q != 0) == ref.lu_out.chain,
                      label << ": lu_chain_pinned_q was "
                            << (dut.lu_chain_pinned_q != 0) << ", want "
                            << ref.lu_out.chain);
        }
        PIN_CHECK((dut.fl_pin_valid_q != 0) == ref.fl_out.valid,
                  label << ": fl_pin_valid_q was " << (dut.fl_pin_valid_q != 0)
                        << ", want " << ref.fl_out.valid);
        if (ref.fl_out.valid) {
            PIN_CHECK((dut.fl_pinned_q != 0) == ref.fl_out.pinned,
                      label << ": fl_pinned_q was " << (dut.fl_pinned_q != 0)
                            << ", want " << ref.fl_out.pinned);
            PIN_CHECK((dut.fl_chain_pinned_q != 0) == ref.fl_out.chain,
                      label << ": fl_chain_pinned_q mismatch");
        }
    }

    // The in-order ack contract, enforced on the STIMULUS: an ack names the
    // oldest unacked write-through's set and nothing else. The DUT's queue
    // representation is only equivalent to a per-set count while this holds,
    // so a scenario that violated it would be testing undefined behavior.
    void check_order(const In& in, const std::string& label) {
        if (!in.ack) {
            return;
        }
        PIN_CHECK(!order.empty(),
                  label << ": acked with nothing outstanding — the input "
                           "contract forbids it");
        PIN_CHECK(order.front() == in.ack_set,
                  label << ": acked set " << in.ack_set
                        << " but the OLDEST unacked write-through names "
                        << order.front()
                        << " — acks are strictly in order (§5.6.1)");
    }

    void tick(const In& in, const std::string& label) {
        check_order(in, label);
        drive(in);
        present();
        check_all(in, label);
        advance();
        ref.step(in);
        // The ack retires the oldest; the enqueue joins the tail.
        if (in.ack && !order.empty()) {
            order.pop_front();
        }
        if (in.wq) {
            order.push_back(in.wq_set);
        }
    }

    void tick_idle(const std::string& label) { tick(In{}, label); }

    // The set an ack may legally name right now.
    int oldest() const { return order.empty() ? -1 : order.front(); }

    // Runs one cycle that queries `set` on the MISS port and requires the
    // published verdict (from the query presented two cycles ago) to match
    // `want`. Callers drive a steady query and read the pipeline's output.
    bool published_pinned() const { return dut.lu_pinned_q != 0; }

    void pulse_reset() {
        idle_inputs();
        dut.rst_n = 0;
        present();
        advance();
        dut.rst_n = 1;
        present();
        ref.reset();
        order.clear();
    }
};

// A cycle that queries one set on both ports plus whatever else is given.
In query(In in, int set) {
    in.lu_q = true;
    in.lu_set = set;
    return in;
}

}  // namespace

TEST_CASE("l1_pin_file: reset leaves every set unpinned and nothing outstanding",
          "[rtl][l1_pin]") {
    Unit u;
    const std::array<int, 5> sets = {0, 1, 17, 128, 255};
    for (int s : sets) {
        u.tick(query(In{}, s), "post-reset query");
    }
    for (int k = 0; k < 3; k++) {
        u.tick_idle("post-reset drain");
        if (u.ref.lu_out.valid) {
            PIN_CHECK(!u.published_pinned(),
                      "a set was pinned after reset");
        }
    }
}

TEST_CASE("l1_pin_file: the chain pin's lifecycle", "[rtl][l1_pin]") {
    Unit u;
    constexpr int S = 42;

    // A query presented on the SAME cycle as the set sees the pre-set state:
    // the pin commits at that cycle's edge, exactly like a tag install.
    In in;
    in.cpin_set = true;
    in.cpin_set_set = S;
    u.tick(query(in, S), "query racing the chain-pin set");
    // From the next cycle it is pinned, and it stays pinned indefinitely.
    for (int k = 0; k < 6; k++) {
        u.tick(query(In{}, S), "pinned query " + std::to_string(k));
    }
    // Two cycles of pipeline, so the verdicts land here.
    u.tick_idle("drain 1");
    u.tick_idle("drain 2");

    // Clear, and the same one-cycle-later rule applies.
    In clr;
    clr.cpin_clr = true;
    clr.cpin_clr_set = S;
    u.tick(query(clr, S), "query racing the chain-pin clear");
    for (int k = 0; k < 4; k++) {
        u.tick(query(In{}, S), "unpinned query " + std::to_string(k));
    }
    u.tick_idle("drain 1");
    u.tick_idle("drain 2");

    // A neighbouring set was never touched.
    u.tick(query(In{}, S + 1), "neighbour query");
    u.tick_idle("drain 1");
    u.tick_idle("drain 2");
}

TEST_CASE("l1_pin_file: the write-ack pin's lifecycle and its count",
          "[rtl][l1_pin]") {
    Unit u;
    constexpr int S = 77;

    // Three write-throughs to one set: the pin is one bit but the count is
    // what decides when it drops, so it must take three acks and not one.
    for (int k = 0; k < 3; k++) {
        In enq;
        enq.wq = true;
        enq.wq_set = S;
        u.tick(query(enq, S), "enqueue " + std::to_string(k));
    }
    for (int k = 0; k < 3; k++) {
        u.tick(query(In{}, S), "pinned by count " + std::to_string(k));
    }
    // Two acks: still pinned, because one write is still outstanding.
    for (int k = 0; k < 2; k++) {
        In ack;
        ack.ack = true;
        ack.ack_set = S;
        u.tick(query(ack, S), "ack " + std::to_string(k));
    }
    for (int k = 0; k < 3; k++) {
        u.tick(query(In{}, S), "still pinned after two acks " + std::to_string(k));
    }
    // The third ack retires the last write, and the pin drops exactly one
    // cycle later — not on the ack cycle, not two cycles later.
    In last;
    last.ack = true;
    last.ack_set = S;
    u.tick(query(last, S), "the last ack");
    for (int k = 0; k < 3; k++) {
        u.tick(query(In{}, S), "unpinned after the last ack " + std::to_string(k));
    }
    u.tick_idle("drain 1");
    u.tick_idle("drain 2");
    PIN_CHECK(u.ref.total == 0, "the reference lost track of the total");
    PIN_CHECK(u.dut.wr_outstanding_q == 0,
              "the global outstanding-write total did not return to zero");
}

TEST_CASE("l1_pin_file: an enqueue and an ack to the same set on one cycle "
          "cancel", "[rtl][l1_pin]") {
    Unit u;
    constexpr int S = 5;
    In enq;
    enq.wq = true;
    enq.wq_set = S;
    u.tick(enq, "prime the set");
    u.tick_idle("settle");

    // Both arms name the same set: the count must be UNCHANGED, so the pin
    // must survive the ack. The ack retires the only outstanding write for S,
    // so the one thing holding the pin up is the write enqueued on the very
    // same cycle. Dropping it here would leave the set evictable with a
    // write-through in flight, which is the window §5.4 rests on being closed.
    In both;
    both.wq = true;
    both.wq_set = S;
    both.ack = true;
    both.ack_set = S;
    u.tick(query(both, S), "same-set enqueue and ack");
    for (int k = 0; k < 3; k++) {
        u.tick(query(In{}, S), "count unchanged " + std::to_string(k));
    }
    // And one ack now clears it, which is only true if the count really is 1.
    In ack;
    ack.ack = true;
    ack.ack_set = S;
    u.tick(query(ack, S), "final ack");
    for (int k = 0; k < 3; k++) {
        u.tick(query(In{}, S), "unpinned " + std::to_string(k));
    }
    u.tick_idle("drain 1");
    u.tick_idle("drain 2");
}

TEST_CASE("l1_pin_file: writes to one set interleaved with others retire one "
          "ack at a time", "[rtl][l1_pin]") {
    Unit u;
    constexpr int S = 33;
    constexpr int T = 90;
    constexpr int V = 210;

    // S, T, S, V, S — three writes to ONE set with unrelated writes between
    // them, so the outstanding writes naming S sit at three different depths
    // and the residual match has to look past the entry it just retired. The
    // pin on S must survive the first two of its acks and drop on the third,
    // and T's and V's pins must drop on THEIR acks and not before.
    const std::array<int, 5> seq = {S, T, S, V, S};
    for (size_t k = 0; k < seq.size(); k++) {
        In enq;
        enq.wq = true;
        enq.wq_set = seq[k];
        u.tick(query(enq, S), "enqueue " + std::to_string(k));
    }
    for (int k = 0; k < 3; k++) {
        u.tick(query(In{}, S), "all five outstanding " + std::to_string(k));
    }
    PIN_CHECK(u.published_pinned(), "S was not pinned with three writes out");

    // Retire them oldest-first, one per cycle with settle gaps, querying S the
    // whole way. The shared checker compares against the counter reference on
    // every cycle; these named assertions state the two moments that matter.
    for (size_t k = 0; k < seq.size(); k++) {
        In ack;
        ack.ack = true;
        ack.ack_set = u.oldest();
        u.tick(query(ack, S), "ack " + std::to_string(k));
        for (int j = 0; j < 3; j++) {
            u.tick(query(In{}, S), "after ack " + std::to_string(k) + "." +
                                       std::to_string(j));
        }
        const bool last_s_retired = (k >= 4);
        if (!last_s_retired) {
            PIN_CHECK(u.published_pinned(),
                      "S went unpinned after ack " << k
                          << " while a write-through to S was still in flight");
        }
    }
    PIN_CHECK(!u.published_pinned(),
              "S stayed pinned after its last write-through acked");
    PIN_CHECK(u.dut.wr_outstanding_q == 0, "the queue did not fully drain");

    // T and V are unpinned too — nothing about the interleaving left a pin
    // standing on a set whose only write retired in the middle of the run.
    u.tick(query(In{}, T), "T after the drain");
    u.tick(query(In{}, V), "V after the drain");
    u.tick_idle("drain 1");
    u.tick_idle("drain 2");
}

TEST_CASE("l1_pin_file: a push and a pop on one cycle, same set and different",
          "[rtl][l1_pin]") {
    Unit u;
    constexpr int A = 7;
    constexpr int B = 8;
    constexpr int C = 9;

    // DIFFERENT SETS. Outstanding = [A, B]; one cycle acks A and enqueues C.
    // A's pin must drop (nothing left names it), B's must stand, C's must
    // rise — three independent per-set outcomes from one cycle.
    for (int s : {A, B}) {
        In enq;
        enq.wq = true;
        enq.wq_set = s;
        u.tick(enq, "prime " + std::to_string(s));
    }
    In swap;
    swap.ack = true;
    swap.ack_set = u.oldest();
    swap.wq = true;
    swap.wq_set = C;
    u.tick(query(swap, A), "ack A while enqueueing C");
    for (int k = 0; k < 3; k++) {
        u.tick(query(In{}, A), "A after its ack " + std::to_string(k));
    }
    PIN_CHECK(!u.published_pinned(), "A stayed pinned after its only ack");
    u.tick(query(In{}, B), "B still outstanding");
    u.tick(query(In{}, C), "C just enqueued");
    u.tick(query(In{}, C), "C settle");
    PIN_CHECK(u.published_pinned(),
              "C was not pinned by the write enqueued on a popping cycle");
    PIN_CHECK(static_cast<int>(u.dut.wr_outstanding_q) == 2,
              "a same-cycle push and pop moved the occupancy");

    // SAME SET, at depth. Outstanding = [B, C]; enqueue C again so the queue
    // holds two entries naming C, then ack B while enqueueing C once more.
    In more;
    more.wq = true;
    more.wq_set = C;
    u.tick(more, "a second C");
    In swap2;
    swap2.ack = true;
    swap2.ack_set = u.oldest();
    swap2.wq = true;
    swap2.wq_set = C;
    u.tick(query(swap2, C), "ack B while enqueueing a third C");
    for (int k = 0; k < 3; k++) {
        u.tick(query(In{}, C), "C held by three entries " + std::to_string(k));
    }
    PIN_CHECK(u.published_pinned(), "C lost its pin with three writes out");

    // Now drain C one ack at a time; the pin drops only on the last.
    for (int k = 0; k < 3; k++) {
        In ack;
        ack.ack = true;
        ack.ack_set = u.oldest();
        u.tick(query(ack, C), "drain C " + std::to_string(k));
        for (int j = 0; j < 3; j++) {
            u.tick(query(In{}, C), "drain C settle " + std::to_string(k) + "." +
                                       std::to_string(j));
        }
        if (k < 2) {
            PIN_CHECK(u.published_pinned(),
                      "C unpinned after ack " << k << " of three");
        }
    }
    PIN_CHECK(!u.published_pinned(), "C stayed pinned after its last ack");

    // SAME SET, at the head only: one entry for C, acked and re-enqueued on
    // one cycle. The pin must never fall — the incoming entry is the only
    // thing holding it, and it is the case the residual match must include.
    In one;
    one.wq = true;
    one.wq_set = C;
    u.tick(one, "one more C");
    u.tick_idle("settle");
    for (int k = 0; k < 4; k++) {
        In cycle_in;
        cycle_in.ack = true;
        cycle_in.ack_set = u.oldest();
        cycle_in.wq = true;
        cycle_in.wq_set = C;
        u.tick(query(cycle_in, C), "re-enqueue C on its ack cycle " +
                                       std::to_string(k));
    }
    for (int k = 0; k < 3; k++) {
        u.tick(query(In{}, C), "C across the re-enqueues " + std::to_string(k));
    }
    PIN_CHECK(u.published_pinned(),
              "C lost its pin across a run of same-cycle ack-and-re-enqueue "
              "cycles, with a write-through outstanding the whole time");
    PIN_CHECK(static_cast<int>(u.dut.wr_outstanding_q) == 1,
              "the occupancy drifted across same-cycle push/pop pairs");
}

TEST_CASE("l1_pin_file: the cap fills over distinct sets and drains in order",
          "[rtl][l1_pin]") {
    Unit u;
    // One write per set, over kCap distinct sets, so the queue is full with
    // every entry naming a different set. Draining in order must clear exactly
    // one pin per ack and leave every other set pinned — the widest residual
    // match this unit can be asked for (kCap-1 entries) on every cycle.
    std::array<int, kCap> sets{};
    for (int k = 0; k < kCap; k++) {
        sets[static_cast<size_t>(k)] = (k * 7 + 3) % kLines;
        In enq;
        enq.wq = true;
        enq.wq_set = sets[static_cast<size_t>(k)];
        u.tick(enq, "fill " + std::to_string(k));
    }
    u.present();
    PIN_CHECK(u.dut.wq_cap_stall != 0, "the queue did not report full");
    PIN_CHECK(static_cast<int>(u.dut.wr_outstanding_q) == kCap,
              "the occupancy is not the cap");

    for (int k = 0; k < kCap; k++) {
        In ack;
        ack.ack = true;
        ack.ack_set = u.oldest();
        // Query the set being retired on the miss port and a set still deep in
        // the queue on the fill port, so both outcomes are checked every cycle
        // by the shared checker against the counter reference.
        ack.lu_q = true;
        ack.lu_set = sets[static_cast<size_t>(k)];
        ack.fl_q = true;
        ack.fl_set = sets[static_cast<size_t>(kCap - 1)];
        u.tick(ack, "drain " + std::to_string(k));
        for (int j = 0; j < 2; j++) {
            In q;
            q.lu_q = true;
            q.lu_set = sets[static_cast<size_t>(k)];
            q.fl_q = true;
            q.fl_set = sets[static_cast<size_t>(kCap - 1)];
            u.tick(q, "drain settle " + std::to_string(k) + "." +
                          std::to_string(j));
        }
        PIN_CHECK(!u.published_pinned(),
                  "set " << sets[static_cast<size_t>(k)]
                         << " stayed pinned after its only write acked");
        if (k < kCap - 1) {
            PIN_CHECK(u.dut.fl_pinned_q != 0,
                      "the last set in the queue lost its pin while its write "
                      "was still outstanding, at drain " << k);
        }
    }
    PIN_CHECK(u.dut.wr_outstanding_q == 0, "the queue did not empty");
    PIN_CHECK(u.dut.wq_cap_stall == 0, "the full flag survived the drain");
}

TEST_CASE("l1_pin_file: the store-miss handoff keeps a set pinned with no gap",
          "[rtl][l1_pin]") {
    Unit u;
    constexpr int S = 100;

    // §5.3, *Write miss*: a write-allocate store miss's fill install starts a
    // chain AND queues a write-through for the same set, on one cycle. From
    // that cycle's edge until the last of {chain drained, write acked}, the set
    // must be pinned on EVERY cycle — a one-cycle gap is an eviction window.
    In start;
    start.cpin_set = true;
    start.cpin_set_set = S;
    start.wq = true;
    start.wq_set = S;
    u.tick(query(start, S), "the store-miss install cycle");

    // Hold both reasons for a while, then hand off: the last secondary drains
    // (chain pin CLEARS) while the write is still unacked.
    for (int k = 0; k < 4; k++) {
        u.tick(query(In{}, S), "both reasons " + std::to_string(k));
    }
    In handoff;
    handoff.cpin_clr = true;
    handoff.cpin_clr_set = S;
    u.tick(query(handoff, S), "chain pin clears, write still in flight");
    for (int k = 0; k < 4; k++) {
        u.tick(query(In{}, S), "write-ack pin alone " + std::to_string(k));
    }
    // The chain term is gone but the effective pin is not — the two reasons
    // are independent and only their OR governs.
    PIN_CHECK(u.published_pinned(),
              "the set went unpinned when the chain pin cleared, while its "
              "write-through was still unacked — the handoff dropped the pin");
    PIN_CHECK(u.dut.lu_chain_pinned_q == 0,
              "the chain term survived its clear; the stall attribution would "
              "blame the wrong reason");

    // The reverse handoff: the ack lands while a NEW chain pin is already set,
    // so the set stays pinned across that transition too.
    In reverse;
    reverse.cpin_set = true;
    reverse.cpin_set_set = S;
    u.tick(query(reverse, S), "a new chain pin arrives");
    In ack;
    ack.ack = true;
    ack.ack_set = S;
    u.tick(query(ack, S), "the write acks under the new chain pin");
    for (int k = 0; k < 4; k++) {
        u.tick(query(In{}, S), "chain pin alone " + std::to_string(k));
    }
    PIN_CHECK(u.published_pinned(),
              "the set went unpinned when the write acked, while a chain was "
              "still draining");

    // Only clearing the last reason unpins it.
    In fin;
    fin.cpin_clr = true;
    fin.cpin_clr_set = S;
    u.tick(query(fin, S), "the last reason clears");
    for (int k = 0; k < 3; k++) {
        u.tick(query(In{}, S), "finally unpinned " + std::to_string(k));
    }
    u.tick_idle("drain 1");
    u.tick_idle("drain 2");
    PIN_CHECK(!u.published_pinned(),
              "the set stayed pinned after both reasons cleared");
}

TEST_CASE("l1_pin_file: the global cap refuses the enqueue that would exceed it",
          "[rtl][l1_pin]") {
    Unit u;
    // Spread the writes over several sets so the cap is provably GLOBAL and
    // not a per-set count reaching its width.
    for (int k = 0; k < kCap; k++) {
        PIN_CHECK(u.dut.wq_cap_stall == 0,
                  "wq_cap_stall asserted at " << k << " outstanding writes, "
                                                 "below the cap");
        In enq;
        enq.wq = true;
        enq.wq_set = (k * 7) % kLines;
        u.tick(enq, "cap fill " + std::to_string(k));
    }
    u.present();
    PIN_CHECK(u.dut.wq_cap_stall != 0,
              "wq_cap_stall did not assert at the cap");
    PIN_CHECK(static_cast<int>(u.dut.wr_outstanding_q) == kCap,
              "the outstanding total did not reach the cap exactly");
    // It stays asserted while nothing retires...
    for (int k = 0; k < 3; k++) {
        u.tick_idle("held at the cap " + std::to_string(k));
        PIN_CHECK(u.dut.wq_cap_stall != 0, "the cap stall lapsed on its own");
    }
    // ...and one ack returns exactly one credit, one cycle later.
    In ack;
    ack.ack = true;
    ack.ack_set = 0;
    u.tick(ack, "one ack returns one credit");
    u.present();
    PIN_CHECK(u.dut.wq_cap_stall == 0,
              "the cap stall did not clear one cycle after an ack");
    // Re-enqueueing puts it straight back.
    In enq;
    enq.wq = true;
    enq.wq_set = 3;
    u.tick(enq, "re-enqueue to the cap");
    u.present();
    PIN_CHECK(u.dut.wq_cap_stall != 0, "the cap did not re-assert");
}

TEST_CASE("l1_pin_file: the ack drain is unconditional under every other load",
          "[rtl][l1_pin]") {
    Unit u;
    // Saturate the cap first, so the enqueue path is refusing and the unit is
    // in its most-blocked state.
    for (int k = 0; k < kCap; k++) {
        In enq;
        enq.wq = true;
        enq.wq_set = 9;
        u.tick(enq, "saturate " + std::to_string(k));
    }
    u.present();
    PIN_CHECK(u.dut.wq_cap_stall != 0, "the cap did not saturate");

    // Now present an ack on every cycle while everything else this unit has is
    // busy: both query ports, a chain-pin set and clear, and (illegally, from
    // the controller's point of view, but harmlessly here) nothing gating the
    // drain. The shared checker asserts wr_ack_pop on each of these.
    for (int k = 0; k < kCap; k++) {
        In in;
        in.ack = true;
        in.ack_set = 9;
        in.lu_q = true;
        in.lu_set = 9;
        in.fl_q = true;
        in.fl_set = (k * 13) % kLines;
        in.cpin_set = true;
        in.cpin_set_set = (k * 3) % kLines;
        in.cpin_clr = true;
        in.cpin_clr_set = (k * 3 + 1) % kLines;
        u.tick(in, "loaded ack drain " + std::to_string(k));
    }
    u.present();
    PIN_CHECK(u.dut.wr_outstanding_q == 0,
              "the acks did not all retire — the drain was gated by something");
    PIN_CHECK(u.dut.wq_cap_stall == 0, "the cap stall survived a full drain");
}

TEST_CASE("l1_pin_file: the two query ports are independent", "[rtl][l1_pin]") {
    Unit u;
    // The MISS path and the FILL-DEFER path consult the ledger on the same
    // cycle for DIFFERENT sets; sharing one port would serialize them in
    // exactly the family of cycles §5.3.3's deadlock argument is about.
    In prep;
    prep.cpin_set = true;
    prep.cpin_set_set = 11;
    u.tick(prep, "pin set 11 via the chain");
    In prep2;
    prep2.wq = true;
    prep2.wq_set = 200;
    u.tick(prep2, "pin set 200 via a write");
    u.tick_idle("settle");

    for (int k = 0; k < 4; k++) {
        In in;
        in.lu_q = true;
        in.lu_set = (k % 2 == 0) ? 11 : 12;
        in.fl_q = true;
        in.fl_set = (k % 2 == 0) ? 200 : 201;
        u.tick(in, "concurrent queries " + std::to_string(k));
    }
    u.tick_idle("drain 1");
    u.tick_idle("drain 2");
}

TEST_CASE("l1_pin_file: reset clears the whole ledger in one cycle",
          "[rtl][l1_pin]") {
    Unit u;
    const std::array<int, 4> sets = {3, 64, 129, 254};
    for (int s : sets) {
        In in;
        in.cpin_set = true;
        in.cpin_set_set = s;
        in.wq = true;
        in.wq_set = s;
        u.tick(in, "pin both ways");
    }
    u.tick_idle("settle");
    PIN_CHECK(static_cast<int>(u.dut.wr_outstanding_q) == 4,
              "the pre-reset outstanding total is wrong");

    u.pulse_reset();

    // Every set is unpinned and the whole ledger is zero — in ONE cycle, which
    // is why the counters are fabric and not block RAM.
    for (int s : sets) {
        u.tick(query(In{}, s), "post-reset query");
    }
    u.tick_idle("drain 1");
    u.tick_idle("drain 2");
    PIN_CHECK(u.dut.wr_outstanding_q == 0,
              "the outstanding total survived reset");
    PIN_CHECK(u.dut.wq_cap_stall == 0, "the cap stall survived reset");
    // And the ledger is usable again immediately.
    In again;
    again.wq = true;
    again.wq_set = 3;
    u.tick(again, "re-pin after reset");
    for (int k = 0; k < 3; k++) {
        u.tick(query(In{}, 3), "re-pinned " + std::to_string(k));
    }
}

TEST_CASE("l1_pin_file: randomized ledger sweep", "[rtl][l1_pin]") {
    Unit u;
    std::mt19937 rng(0x51F11EDu);
    // A small set pool so enqueues, acks and pins actually collide on the same
    // sets, plus occasional far-away sets so the LINES:1 muxes see real index
    // variety.
    const std::array<int, 8> set_pool = {0, 1, 5, 64, 65, 128, 200, 255};

    // What is legally ackable: the OLDEST unacked write-through and nothing
    // else (the in-order ack contract, §5.6.1). The sweep keeps its own queue
    // — a third representation beside the DUT's and the reference's counts —
    // so an out-of-order ack cannot slip in unnoticed.
    std::deque<int> pending;
    int total = 0;

    constexpr int64_t kCycles = 1600;
    // Equal enqueue and ack rates leave the occupancy on a symmetric random
    // walk that only reaches either extreme by luck. The sweep instead
    // alternates a FILL phase and a DRAIN phase, so the queue is driven the
    // whole way to full and the whole way back several times over — the full
    // range of residual-match widths, and the cap's assert/release edges.
    constexpr int64_t kPhase = 200;
    int64_t enqueues = 0;
    int64_t acks = 0;
    int64_t cap_cycles = 0;
    int64_t empty_cycles = 0;
    int64_t pin_sets = 0;
    int64_t pinned_verdicts = 0;

    for (int64_t t = 0; t < kCycles; t++) {
        In in;
        const bool filling = ((t / kPhase) % 2) == 0;
        const unsigned enq_rate = filling ? 3u : 1u;  // out of 4
        const unsigned ack_rate = filling ? 1u : 3u;  // out of 4

        if (total < kCap && (rng() % 4u) < enq_rate) {
            in.wq = true;
            in.wq_set = set_pool[rng() % set_pool.size()];
            enqueues++;
        }
        if (!pending.empty() && (rng() % 4u) < ack_rate) {
            in.ack = true;
            in.ack_set = pending.front();
            acks++;
        }
        if ((rng() % 5u) == 0u) {
            in.cpin_set = true;
            in.cpin_set_set = set_pool[rng() % set_pool.size()];
            pin_sets++;
        }
        if ((rng() % 5u) == 0u) {
            const int s = set_pool[rng() % set_pool.size()];
            // The input contract: set and clear never name the same set on one
            // cycle. The sweep honors it rather than probing it.
            if (!in.cpin_set || in.cpin_set_set != s) {
                in.cpin_clr = true;
                in.cpin_clr_set = s;
            }
        }
        in.lu_q = (rng() % 4u) != 0u;
        in.lu_set = set_pool[rng() % set_pool.size()];
        in.fl_q = (rng() % 4u) != 0u;
        in.fl_set = static_cast<int>(rng() % kLines);

        if (total >= kCap) cap_cycles++;
        if (total == 0) empty_cycles++;
        if (u.ref.lu_out.valid && u.ref.lu_out.pinned) pinned_verdicts++;

        u.tick(in, "sweep cycle " + std::to_string(t));

        if (in.ack) pending.pop_front();
        if (in.wq) pending.push_back(in.wq_set);
        if (in.wq && !in.ack) total += 1;
        if (in.ack && !in.wq) total -= 1;
    }

    PIN_CHECK(enqueues > 300, "the sweep enqueued too little: " << enqueues);
    PIN_CHECK(acks > 300, "the sweep acked too little: " << acks);
    PIN_CHECK(pin_sets > 100, "the sweep set too few chain pins: " << pin_sets);
    PIN_CHECK(cap_cycles > 50,
              "the sweep spent too little time at the global cap, where the "
              "residual match is widest: " << cap_cycles);
    PIN_CHECK(empty_cycles > 20,
              "the sweep never drained the queue, so the last-ack pin drop was "
              "never exercised at depth zero: " << empty_cycles);
    PIN_CHECK(pinned_verdicts > 200,
              "the sweep produced too few PINNED verdicts to mean anything: "
                  << pinned_verdicts);
}
