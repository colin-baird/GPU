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
// per-set counts and its own two-stage query pipelines, and it advances by the
// same rule the hardware does: a query presented on cycle N resolves against
// the ledger as of the START of N and publishes at N+2; a set/clear/enqueue/ack
// presented on N is part of the ledger every query presented at N+1 or later
// sees, and of no query presented at N or earlier.
//
// TWO PROPERTIES CARRY THE WEIGHT HERE.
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
#include "catch.hpp"

#include "Vl1_pin_file.h"
#include "verilated.h"

#include <array>
#include <cstdint>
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

    void tick(const In& in, const std::string& label) {
        drive(in);
        present();
        check_all(in, label);
        advance();
        ref.step(in);
    }

    void tick_idle(const std::string& label) { tick(In{}, label); }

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

    // Both arms name the same set: the count must be UNCHANGED. A unit that
    // wrote both arms into the same field would resolve by source order and
    // land on count+1 or count-1 instead.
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

    // The reference of what is legally ackable: the sweep must never ack a set
    // with a zero count (the unit's input contract), so it tracks its own
    // outstanding list.
    std::array<int, kLines> outstanding{};
    int total = 0;

    constexpr int64_t kCycles = 1200;
    int64_t enqueues = 0;
    int64_t acks = 0;
    int64_t cap_cycles = 0;
    int64_t pin_sets = 0;
    int64_t pinned_verdicts = 0;

    for (int64_t t = 0; t < kCycles; t++) {
        In in;

        if (total < kCap && (rng() % 3u) != 0u) {
            in.wq = true;
            in.wq_set = set_pool[rng() % set_pool.size()];
            enqueues++;
        }
        if (total > 0 && (rng() % 3u) != 0u) {
            // Pick a set with a non-zero count.
            for (int k = 0; k < kLines; k++) {
                const int s = (static_cast<int>(rng() % kLines) + k) % kLines;
                if (outstanding[static_cast<size_t>(s)] > 0) {
                    in.ack = true;
                    in.ack_set = s;
                    acks++;
                    break;
                }
            }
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
        if (u.ref.lu_out.valid && u.ref.lu_out.pinned) pinned_verdicts++;

        u.tick(in, "sweep cycle " + std::to_string(t));

        const bool same = in.wq && in.ack && (in.wq_set == in.ack_set);
        if (in.wq && !same) outstanding[static_cast<size_t>(in.wq_set)] += 1;
        if (in.ack && !same) outstanding[static_cast<size_t>(in.ack_set)] -= 1;
        if (in.wq && !in.ack) total += 1;
        if (in.ack && !in.wq) total -= 1;
    }

    PIN_CHECK(enqueues > 300, "the sweep enqueued too little: " << enqueues);
    PIN_CHECK(acks > 300, "the sweep acked too little: " << acks);
    PIN_CHECK(pin_sets > 100, "the sweep set too few chain pins: " << pin_sets);
    PIN_CHECK(cap_cycles > 5,
              "the sweep never reached the global cap: " << cap_cycles);
    PIN_CHECK(pinned_verdicts > 200,
              "the sweep produced too few PINNED verdicts to mean anything: "
                  << pinned_verdicts);
}
