// tb_l1_pin_file — SMOKE coverage for rtl/core/l1_pin_file.sv, the L1 data
// cache's per-set chain-pin ledger (spec §5.3.1 *Line pinning* and its RTL
// note). The unit is standalone — no cache controller instantiates it — and its
// exploration window is open, so per rtl/CLAUDE.md § Test-authoring timing this
// is the mechanical smoke gate rather than a directed L1 suite: a randomized
// command sweep against a small self-contained reference model, plus directed
// cases for each property the module header pins. The adversarial ladder — SVA,
// mutation gates, lockstep against the timing model's `CacheTag::pinned` — is
// authored once the unit settles.
//
// THE LEDGER IS ONE BIT PER SET AND NOTHING ELSE. §5.3.1 gives a set exactly
// one pin reason, the chain pin: SET by every primary fill install (chained or
// not) and CLEARED when the last member of that chain drains — the primary
// counting as the first member of its own chain, so an unchained primary's pin
// runs from its install to its own drain. A write-through pins nothing; under
// write-around the written line is usually not resident, and the §5.4
// store→load ordering a residency lock would buy comes from the read-ordering
// screen (§5.3.2) plus the port's same-address ordering (§5.6.1). So this unit
// has one pin vector, one set port, one clear port and two query ports, and
// every scenario below is shaped as a chain: install pins, drains clear.
//
// THE REFERENCE is written from the module header and the spec alone, never
// from observed DUT behavior. It carries its own pin vector and its own two
// query pipelines, and it advances by the same rule the hardware does: a query
// presented on cycle N resolves against the ledger as of the START of N and
// publishes at N+2; a set or clear presented on N is part of the ledger every
// query presented at N+1 or later sees, and of no query presented at N or
// earlier — the same schedule as a tag install.
//
// THE REFERENCE TRACKS THE VALID QUALIFIERS RATHER THAN ASSUMING ZEROS. Each
// pipeline's pin register is no-reset state loaded only when its own stage's
// valid bit says a query is there, so its contents are undefined until the
// first query flows through and are undefined again for the value a killed
// query would have carried. The reference mirrors that exactly — it loads on
// the same enables and the checker reads a pin bit only while its qualifier is
// set — which is what makes the `--x-assign 0` and `--x-assign unique` builds
// agree bit for bit.
//
// FOUR TIMING CLAIMS CARRY THE WEIGHT, and each is checked in its negative
// space as well as its positive one.
//
//   1. N+2 PUBLICATION. A query presented at N produces NO valid pulse at N or
//      N+1, exactly one at N+2, and none at N+3. A unit that published early,
//      late, or twice fails on the pulses, not on the value.
//   2. START-OF-CYCLE RESOLUTION. A set or clear presented at N is invisible to
//      a query presented at N and visible to one presented at N+1. Both edges of
//      that boundary are pinned, for both the set and the clear direction.
//   3. ONE QUERY PER CYCLE, IN ORDER. The two stages are a pipeline, not an
//      occupancy: a run of queries on consecutive cycles publishes on
//      consecutive cycles in presentation order. A unit that served one query at
//      a time would drop or delay all but the first.
//   4. PORT INDEPENDENCE. The miss path and the fill-defer path query different
//      sets on the same cycle and must not serialize (§5.3.1's two-port
//      argument, which is §5.3.3's deadlock argument). One cycle drives both
//      ports with different sets in opposite pin states and each must publish
//      its own answer; a shared pipeline, or a crossed pair of wires, fails.
#include "catch.hpp"

#include "Vl1_pin_file.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <deque>
#include <random>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Geometry, restated from the module header / shipped defaults rather than
// read from the DUT: LINES 256, so SET_W 8.
// ---------------------------------------------------------------------------
constexpr int kLines = 256;

// The query port's timing shape, from the module header. Written once here so
// no scenario hand-solves it.
constexpr int64_t kQueryLatency = 2;

// One Catch2 assertion per call: a scenario body that checked nothing is then
// visibly different from one that passed, which a bare FAIL-on-failure macro
// cannot show (it reports zero assertions either way).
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
    bool lu_q = false;
    int lu_set = 0;
    bool fl_q = false;
    int fl_set = 0;
};

// The two query ports, named so a directed scenario can be written once and
// run on either.
enum class Port { Miss, Fill };

const char* port_name(Port p) { return p == Port::Miss ? "lu" : "fl"; }

In query_on(In in, Port p, int set) {
    if (p == Port::Miss) {
        in.lu_q = true;
        in.lu_set = set;
    } else {
        in.fl_q = true;
        in.fl_set = set;
    }
    return in;
}

// ---------------------------------------------------------------------------
// The reference: the pin vector plus the two query pipelines, as seen DURING
// the current cycle.
// ---------------------------------------------------------------------------
struct Ref {
    // One bit per set, cleared whole in one cycle by reset — which is what
    // makes the storage fabric and not block RAM.
    std::vector<bool> cpin = std::vector<bool>(kLines, false);

    // A pipeline rank: a reset-bearing valid qualifier and the no-reset pin
    // bit it qualifies. `pin` is meaningful only while `valid` is set.
    struct Rank {
        bool valid = false;
        bool pin = false;
    };
    Rank lu_s1{};
    Rank fl_s1{};
    Rank lu_out{};
    Rank fl_out{};

    // Reset clears the pin vector and every valid qualifier in one cycle. It
    // does NOT clear the no-reset pin registers, and nothing may read them.
    void reset_edge() {
        cpin.assign(kLines, false);
        lu_s1.valid = false;
        fl_s1.valid = false;
        lu_out.valid = false;
        fl_out.valid = false;
    }

    void step(const In& in, bool rst_n) {
        Ref nx = *this;

        // The no-reset payload registers carry their own enables and take no
        // part in reset: stage 2 latches whatever stage 1 was holding, and
        // stage 1 samples the ledger AS OF THE START OF THIS CYCLE. Read old,
        // write new — both edges happen together.
        if (lu_s1.valid) nx.lu_out.pin = lu_s1.pin;
        if (fl_s1.valid) nx.fl_out.pin = fl_s1.pin;
        if (in.lu_q) nx.lu_s1.pin = cpin[static_cast<size_t>(in.lu_set)];
        if (in.fl_q) nx.fl_s1.pin = cpin[static_cast<size_t>(in.fl_set)];

        if (!rst_n) {
            nx.reset_edge();
        } else {
            nx.lu_out.valid = lu_s1.valid;
            nx.fl_out.valid = fl_s1.valid;
            nx.lu_s1.valid = in.lu_q;
            nx.fl_s1.valid = in.fl_q;

            // Set wins over clear. The same-set case is unreachable under the
            // input contract, and losing a pin is the unsafe direction.
            if (in.cpin_clr) nx.cpin[static_cast<size_t>(in.cpin_clr_set)] = false;
            if (in.cpin_set) nx.cpin[static_cast<size_t>(in.cpin_set_set)] = true;
        }

        *this = nx;
    }

    const Rank& out(Port p) const { return p == Port::Miss ? lu_out : fl_out; }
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
        ref = Ref{};
        cycle = 0;
    }

    void idle_inputs() {
        dut.cpin_set_valid_q = 0;
        dut.cpin_set_set_q = 0;
        dut.cpin_clr_valid_q = 0;
        dut.cpin_clr_set_q = 0;
        dut.lu_q_valid_q = 0;
        dut.lu_q_set_q = 0;
        dut.fl_q_valid_q = 0;
        dut.fl_q_set_q = 0;
    }

    void drive(const In& in) {
        dut.cpin_set_valid_q = in.cpin_set ? 1 : 0;
        dut.cpin_set_set_q = static_cast<uint8_t>(in.cpin_set_set);
        dut.cpin_clr_valid_q = in.cpin_clr ? 1 : 0;
        dut.cpin_clr_set_q = static_cast<uint8_t>(in.cpin_clr_set);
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

    bool valid(Port p) const {
        return (p == Port::Miss ? dut.lu_pin_valid_q : dut.fl_pin_valid_q) != 0;
    }
    bool pinned(Port p) const {
        return (p == Port::Miss ? dut.lu_pinned_q : dut.fl_pinned_q) != 0;
    }

    // Every published bit on both ports, against the reference, on the cycle
    // currently presented. A pin bit is compared only while its own valid
    // qualifier is set — the no-reset registers hold nothing defined outside
    // that window, which is the whole reason the two X modes agree.
    void check_all(const std::string& label) {
        for (Port p : {Port::Miss, Port::Fill}) {
            const Ref::Rank& want = ref.out(p);
            PIN_CHECK(valid(p) == want.valid,
                      label << ": " << port_name(p) << "_pin_valid_q was "
                            << valid(p) << ", want " << want.valid);
            if (want.valid) {
                PIN_CHECK(pinned(p) == want.pin,
                          label << ": " << port_name(p) << "_pinned_q was "
                                << pinned(p) << ", want " << want.pin);
            }
        }
    }

    // A cycle, split so a scenario can add its own named assertions between
    // the shared check and the edge.
    void begin(const In& in, const std::string& label) {
        idle_inputs();
        drive(in);
        present();
        check_all(label);
    }
    void end(const In& in, bool rst_n = true) {
        advance();
        ref.step(in, rst_n);
    }
    void tick(const In& in, const std::string& label) {
        begin(in, label);
        end(in);
    }
    void tick_idle(const std::string& label) { tick(In{}, label); }

    // One reset cycle. The input contract says every input group is a flop
    // output and is low during reset, so the harness honors it rather than
    // probing undefined stimulus.
    void tick_reset(const std::string& label) {
        idle_inputs();
        dut.rst_n = 0;
        present();
        check_all(label);
        advance();
        ref.step(In{}, /*rst_n=*/false);
        dut.rst_n = 1;
    }

    // Runs cycles until nothing is left in either pipeline, so a scenario's
    // next assertion is not reading a verdict the previous one left behind.
    void settle(const std::string& label) {
        for (int64_t k = 0; k < kQueryLatency; k++) {
            tick_idle(label + " settle " + std::to_string(k));
        }
    }
};

// A chain install: pins `set` on this cycle, visible from the next.
void install(Unit& u, int set, const std::string& label) {
    In in;
    in.cpin_set = true;
    in.cpin_set_set = set;
    u.tick(in, label);
}

// The last member of the chain drains: clears `set` on this cycle.
void drain_last(Unit& u, int set, const std::string& label) {
    In in;
    in.cpin_clr = true;
    in.cpin_clr_set = set;
    u.tick(in, label);
}

// Presents one query on `p` on an otherwise idle cycle, walks the negative
// space (no valid pulse at N or N+1), requires exactly one pulse at N+2
// carrying `want`, and requires it to fall again at N+3. Leaves the DUT idle.
void query_and_check(Unit& u, Port p, int set, bool want,
                     const std::string& label) {
    const In q = query_on(In{}, p, set);
    u.begin(q, label);
    PIN_CHECK(!u.valid(p),
              label << ": " << port_name(p)
                    << "_pin_valid_q asserted on the presentation cycle itself");
    u.end(q);

    for (int64_t k = 1; k < kQueryLatency; k++) {
        u.begin(In{}, label);
        PIN_CHECK(!u.valid(p),
                  label << ": " << port_name(p)
                        << "_pin_valid_q asserted early, " << k
                        << " cycle(s) after presentation");
        u.end(In{});
    }

    u.begin(In{}, label);
    PIN_CHECK(u.valid(p),
              label << ": " << port_name(p)
                    << "_pin_valid_q did not assert at presentation + 2");
    PIN_CHECK(u.pinned(p) == want,
              label << ": " << port_name(p) << "_pinned_q was " << u.pinned(p)
                    << ", want " << want);
    u.end(In{});

    u.begin(In{}, label);
    PIN_CHECK(!u.valid(p),
              label << ": " << port_name(p)
                    << "_pin_valid_q stayed high for more than one cycle");
    u.end(In{});
}

}  // namespace

TEST_CASE("l1_pin_file: reset leaves every set unpinned", "[rtl][l1_pin]") {
    Unit u;
    const std::array<int, 5> sets = {0, 1, 17, 128, 255};
    for (int s : sets) {
        for (Port p : {Port::Miss, Port::Fill}) {
            query_and_check(u, p, s, false,
                            "post-reset query, set " + std::to_string(s));
        }
    }
}

TEST_CASE("l1_pin_file: a query publishes exactly once, two cycles after "
          "presentation", "[rtl][l1_pin]") {
    Unit u;
    constexpr int kPinned = 42;
    constexpr int kClear = 43;
    install(u, kPinned, "install pins the set");
    u.settle("after install");

    // Both polarities on both ports: the schedule is a property of the port,
    // not of the answer it happens to carry.
    for (Port p : {Port::Miss, Port::Fill}) {
        query_and_check(u, p, kPinned, true, "pinned set, N+2 schedule");
        query_and_check(u, p, kClear, false, "unpinned set, N+2 schedule");
    }

    // And an idle run publishes nothing at all — the pipeline does not
    // manufacture verdicts for queries nobody presented.
    for (int k = 0; k < 6; k++) {
        u.begin(In{}, "idle run " + std::to_string(k));
        PIN_CHECK(!u.valid(Port::Miss) && !u.valid(Port::Fill),
                  "a valid pulse appeared on an idle cycle " << k);
        u.end(In{});
    }
}

TEST_CASE("l1_pin_file: a query sees the ledger as of the start of its own "
          "cycle", "[rtl][l1_pin]") {
    // The tightest form of §5.3.1's "a pin set or cleared on cycle N is
    // visible to queries presented at N+1 and later — the same rule as a tag
    // install". A unit that bypassed the set or clear into the same cycle's
    // read mux would fail the first arm of each pair; one that took an extra
    // cycle to commit would fail the second.
    for (Port p : {Port::Miss, Port::Fill}) {
        const std::string pn = port_name(p);
        constexpr int S = 77;

        // The SET edge. Racing query -> 0, next-cycle query -> 1.
        {
            Unit u;
            In racing = query_on(In{}, p, S);
            racing.cpin_set = true;
            racing.cpin_set_set = S;
            u.tick(racing, pn + ": query racing the install");
            u.tick(query_on(In{}, p, S), pn + ": query one cycle after");

            // The racing query's verdict lands first, then the next one's.
            u.begin(In{}, pn + ": set-edge verdict 0");
            PIN_CHECK(u.valid(p), pn << ": the racing query never published");
            PIN_CHECK(!u.pinned(p),
                      pn << ": a query presented on the SAME cycle as the "
                            "install saw the pin — the ledger must be read as "
                            "of the start of the presentation cycle");
            u.end(In{});

            u.begin(In{}, pn + ": set-edge verdict 1");
            PIN_CHECK(u.valid(p), pn << ": the following query never published");
            PIN_CHECK(u.pinned(p),
                      pn << ": a query presented one cycle after the install "
                            "did NOT see the pin — the commit took more than "
                            "one cycle");
            u.end(In{});
        }

        // The CLEAR edge, the mirror. Racing query -> 1, next-cycle query -> 0.
        {
            Unit u;
            install(u, S, pn + ": pin the set first");
            u.settle(pn + ": before the clear");

            In racing = query_on(In{}, p, S);
            racing.cpin_clr = true;
            racing.cpin_clr_set = S;
            u.tick(racing, pn + ": query racing the drain");
            u.tick(query_on(In{}, p, S), pn + ": query one cycle after");

            u.begin(In{}, pn + ": clear-edge verdict 0");
            PIN_CHECK(u.valid(p), pn << ": the racing query never published");
            PIN_CHECK(u.pinned(p),
                      pn << ": a query presented on the SAME cycle as the last "
                            "drain lost the pin a cycle early");
            u.end(In{});

            u.begin(In{}, pn + ": clear-edge verdict 1");
            PIN_CHECK(u.valid(p), pn << ": the following query never published");
            PIN_CHECK(!u.pinned(p),
                      pn << ": the pin survived into the cycle after the last "
                            "member of its chain drained");
            u.end(In{});
        }
    }
}

TEST_CASE("l1_pin_file: a chain pins its set from install to last drain",
          "[rtl][l1_pin]") {
    Unit u;
    constexpr int S = 128;
    constexpr int kNeighbour = 129;

    // The whole §5.3.1 lifecycle at the granularity the unit sees it: one
    // install pins, an arbitrary number of drains change nothing, and the last
    // drain clears. The pin must hold on EVERY cycle in between — a one-cycle
    // gap is an eviction window for a line that exists nowhere else.
    install(u, S, "the primary fill installs");
    const In hold_q = query_on(In{}, Port::Miss, S);
    for (int k = 0; k < 8; k++) {
        u.begin(hold_q, "held pin " + std::to_string(k));
        if (u.ref.lu_out.valid) {
            PIN_CHECK(u.pinned(Port::Miss),
                      "the chain pin lapsed on cycle " << k
                          << " of the drain window, with the chain still live");
        }
        u.end(hold_q);
    }
    u.settle("after the held window");

    // A set the chain never touched is untouched: the decoded enables address
    // one bit, not a neighbourhood.
    query_and_check(u, Port::Miss, kNeighbour, false, "the neighbour set");
    query_and_check(u, Port::Miss, S, true, "still pinned");

    drain_last(u, S, "the last member of the chain drains");
    u.settle("after the last drain");
    query_and_check(u, Port::Miss, S, false, "unpinned after the last drain");
    query_and_check(u, Port::Fill, S, false, "unpinned, fill-defer view");

    // A second chain over the same set behaves identically — the ledger holds
    // no residue of the first.
    install(u, S, "a second chain installs into the same set");
    u.settle("after the second install");
    query_and_check(u, Port::Miss, S, true, "the second chain's pin");
    drain_last(u, S, "the second chain's last drain");
    u.settle("after the second drain");
    query_and_check(u, Port::Miss, S, false, "unpinned again");
}

TEST_CASE("l1_pin_file: back-to-back queries publish one per cycle in order",
          "[rtl][l1_pin]") {
    Unit u;
    // Alternating pin states so the ORDER of the published stream is
    // observable: a unit that reordered, dropped or repeated a verdict would
    // have to reproduce this exact pattern by accident.
    const std::array<int, 4> pinned_sets = {4, 33, 96, 251};
    const std::array<int, 4> clear_sets = {5, 34, 97, 252};
    for (int s : pinned_sets) {
        install(u, s, "seed pin " + std::to_string(s));
    }
    u.settle("after seeding");

    struct Req {
        int lu_set;
        bool lu_want;
        int fl_set;
        bool fl_want;
    };
    std::vector<Req> stream;
    // A pattern that is not the same on the two ports and not periodic with
    // period 2, so a crossed or stale rank shows up.
    const std::array<int, 10> lu_pattern = {1, 0, 0, 1, 1, 1, 0, 1, 0, 0};
    const std::array<int, 10> fl_pattern = {0, 0, 1, 1, 0, 1, 1, 0, 1, 0};
    for (size_t i = 0; i < lu_pattern.size(); i++) {
        const size_t j = i % pinned_sets.size();
        stream.push_back(Req{
            lu_pattern[i] ? pinned_sets[j] : clear_sets[j],
            lu_pattern[i] != 0,
            fl_pattern[i] ? pinned_sets[(j + 2) % pinned_sets.size()]
                          : clear_sets[(j + 2) % clear_sets.size()],
            fl_pattern[i] != 0});
    }

    std::deque<Req> due;
    const int64_t total = static_cast<int64_t>(stream.size()) + kQueryLatency;
    for (int64_t t = 0; t < total; t++) {
        In in;
        const bool presenting = t < static_cast<int64_t>(stream.size());
        if (presenting) {
            const Req& r = stream[static_cast<size_t>(t)];
            in.lu_q = true;
            in.lu_set = r.lu_set;
            in.fl_q = true;
            in.fl_set = r.fl_set;
            due.push_back(r);
        }
        u.begin(in, "streamed query " + std::to_string(t));

        // A verdict is due exactly kQueryLatency cycles after each
        // presentation, with no bubble: a unit that could only hold one query
        // at a time would stall this stream, and the equality catches both a
        // missing pulse and an extra one.
        const bool verdict_due =
            (t >= kQueryLatency) &&
            (t - kQueryLatency < static_cast<int64_t>(stream.size()));
        PIN_CHECK(u.valid(Port::Miss) == verdict_due,
                  "cycle " << t << ": lu_pin_valid_q was " << u.valid(Port::Miss)
                           << ", want " << verdict_due
                           << " — the pipeline did not sustain one query per "
                              "cycle");
        PIN_CHECK(u.valid(Port::Fill) == verdict_due,
                  "cycle " << t << ": fl_pin_valid_q was " << u.valid(Port::Fill)
                           << ", want " << verdict_due);
        if (verdict_due) {
            const Req& want = due.front();
            PIN_CHECK(u.pinned(Port::Miss) == want.lu_want,
                      "cycle " << t << ": the miss port published "
                               << u.pinned(Port::Miss) << " for set "
                               << want.lu_set << ", want " << want.lu_want
                               << " — the stream published out of order");
            PIN_CHECK(u.pinned(Port::Fill) == want.fl_want,
                      "cycle " << t << ": the fill-defer port published "
                               << u.pinned(Port::Fill) << " for set "
                               << want.fl_set << ", want " << want.fl_want);
            due.pop_front();
        }
        u.end(in);
    }
    PIN_CHECK(due.empty(), "not every streamed query published a verdict");
}

TEST_CASE("l1_pin_file: the two query ports are independent", "[rtl][l1_pin]") {
    Unit u;
    // The miss path (§5.3.1) and the fill-defer path (§5.3.3) consult the
    // ledger for DIFFERENT sets on the same cycle. Sharing one port would make
    // a deferred fill wait on a command lookup — exactly the family of cycles
    // §5.3.3's deadlock argument is about.
    constexpr int kPinnedA = 11;
    constexpr int kPinnedB = 200;
    constexpr int kClearA = 12;
    constexpr int kClearB = 201;
    install(u, kPinnedA, "pin A");
    install(u, kPinnedB, "pin B");
    u.settle("after pinning");

    // Opposite answers on one cycle, then swapped, so neither a shared
    // pipeline nor a crossed pair of output wires survives.
    struct Pair {
        int lu_set;
        bool lu_want;
        int fl_set;
        bool fl_want;
    };
    const std::array<Pair, 4> pairs = {Pair{kPinnedA, true, kClearB, false},
                                       Pair{kClearA, false, kPinnedB, true},
                                       Pair{kPinnedA, true, kPinnedB, true},
                                       Pair{kClearA, false, kClearB, false}};
    for (const Pair& pr : pairs) {
        In in;
        in.lu_q = true;
        in.lu_set = pr.lu_set;
        in.fl_q = true;
        in.fl_set = pr.fl_set;
        u.tick(in, "opposed concurrent queries");
        u.tick_idle("opposed pair, N+1");
        u.begin(In{}, "opposed pair, N+2");
        PIN_CHECK(u.valid(Port::Miss) && u.valid(Port::Fill),
                  "one of the two ports did not publish for a cycle that "
                  "presented a query on both");
        PIN_CHECK(u.pinned(Port::Miss) == pr.lu_want,
                  "the miss port published " << u.pinned(Port::Miss)
                      << " for set " << pr.lu_set << ", want " << pr.lu_want
                      << " — it answered the OTHER port's set");
        PIN_CHECK(u.pinned(Port::Fill) == pr.fl_want,
                  "the fill-defer port published " << u.pinned(Port::Fill)
                      << " for set " << pr.fl_set << ", want " << pr.fl_want
                      << " — it answered the OTHER port's set");
        u.end(In{});
        u.tick_idle("opposed pair, N+3");
    }

    // One port busy while the other is idle: a shared pipeline would let the
    // idle port's rank be driven by the busy one's query.
    for (Port p : {Port::Miss, Port::Fill}) {
        const Port other = (p == Port::Miss) ? Port::Fill : Port::Miss;
        const int set = (p == Port::Miss) ? kPinnedA : kPinnedB;
        const In solo = query_on(In{}, p, set);
        for (int k = 0; k < 4; k++) {
            u.begin(solo, "single-port run " + std::to_string(k));
            PIN_CHECK(!u.valid(other),
                      port_name(other)
                          << "_pin_valid_q asserted while only "
                          << port_name(p)
                          << " was presenting queries — the ports share a "
                             "pipeline");
            u.end(solo);
        }
        u.settle("single-port drain");
    }
}

TEST_CASE("l1_pin_file: a set and a clear for different sets on one cycle both "
          "commit", "[rtl][l1_pin]") {
    Unit u;
    constexpr int kInstalling = 60;
    constexpr int kDraining = 61;
    // The ordinary concurrency §5.3.1 calls out: a fill installing into one set
    // while the last secondary of ANOTHER chain drains. Both are single-bit
    // writes to the same vector on the same cycle, and both must land.
    install(u, kDraining, "an earlier chain pins its set");
    u.settle("before the concurrent cycle");

    In both;
    both.cpin_set = true;
    both.cpin_set_set = kInstalling;
    both.cpin_clr = true;
    both.cpin_clr_set = kDraining;
    u.tick(both, "install and last-drain on one cycle");
    u.settle("after the concurrent cycle");

    query_and_check(u, Port::Miss, kInstalling, true,
                    "the set that installed on the concurrent cycle");
    query_and_check(u, Port::Fill, kDraining, false,
                    "the set whose chain finished on the concurrent cycle");

    // And the reverse assignment of roles, so the outcome is not an artifact
    // of which index happened to be larger.
    install(u, kDraining, "re-pin the other set");
    u.settle("before the reversed cycle");
    In rev;
    rev.cpin_set = true;
    rev.cpin_set_set = kDraining;
    rev.cpin_clr = true;
    rev.cpin_clr_set = kInstalling;
    u.tick(rev, "reversed install and last-drain");
    u.settle("after the reversed cycle");
    query_and_check(u, Port::Miss, kDraining, true, "reversed: pinned");
    query_and_check(u, Port::Miss, kInstalling, false, "reversed: cleared");
}

TEST_CASE("l1_pin_file: set wins over clear on the same set", "[rtl][l1_pin]") {
    Unit u;
    constexpr int S = 90;
    // The input contract makes this unreachable — a set holding a draining
    // chain is pinned, and a fill that would install a different tag into it
    // is deferred — but the module DEFINES it, because losing a pin permits an
    // eviction while a spurious pin costs only a stall. Both starting states
    // must end pinned.
    In both;
    both.cpin_set = true;
    both.cpin_set_set = S;
    both.cpin_clr = true;
    both.cpin_clr_set = S;

    u.tick(both, "same-set set and clear, from unpinned");
    u.settle("after the collision");
    query_and_check(u, Port::Miss, S, true,
                    "set did not win the same-set collision from unpinned");

    u.tick(both, "same-set set and clear, from pinned");
    u.settle("after the second collision");
    query_and_check(u, Port::Fill, S, true,
                    "set did not win the same-set collision from pinned");

    // A clear on its own still clears, so the arbitration is not a stuck-at.
    drain_last(u, S, "a clear on its own");
    u.settle("after the lone clear");
    query_and_check(u, Port::Miss, S, false, "the lone clear did not take");
}

TEST_CASE("l1_pin_file: reset clears the whole vector in one cycle with "
          "queries in flight", "[rtl][l1_pin]") {
    Unit u;
    const std::array<int, 5> sets = {3, 64, 129, 254, 0};
    for (int s : sets) {
        install(u, s, "pin " + std::to_string(s));
    }
    u.settle("before reset");
    query_and_check(u, Port::Miss, sets[0], true, "pinned before reset");

    // Present a query on BOTH ports and then reset while it sits in stage 1.
    In q;
    q.lu_q = true;
    q.lu_set = sets[1];
    q.fl_q = true;
    q.fl_set = sets[2];
    u.tick(q, "the query that reset will flush");

    u.tick_reset("the reset cycle");

    // Nothing may publish: the in-flight query's qualifiers were cleared at the
    // reset edge, so the no-reset pin registers it would have driven are never
    // read. This is also the arm that makes the two X modes agree — a unit that
    // published an unqualified rank here would differ between them.
    for (int k = 0; k < 6; k++) {
        u.begin(In{}, "post-reset quiet " + std::to_string(k));
        PIN_CHECK(!u.valid(Port::Miss) && !u.valid(Port::Fill),
                  "a valid pulse appeared " << k
                      << " cycle(s) after reset — the in-flight query was not "
                         "flushed");
        u.end(In{});
    }

    // Every set is unpinned, in ONE reset cycle over the whole vector — the
    // property that keeps this storage in fabric rather than block RAM.
    for (int s : sets) {
        query_and_check(u, Port::Miss, s, false,
                        "set " + std::to_string(s) + " survived reset");
    }

    // And the ledger is usable again immediately.
    install(u, sets[3], "re-pin after reset");
    u.settle("after re-pinning");
    query_and_check(u, Port::Fill, sets[3], true, "re-pinned after reset");
}

TEST_CASE("l1_pin_file: randomized ledger sweep", "[rtl][l1_pin]") {
    Unit u;
    std::mt19937 rng(0x51F11EDu);
    // A small set pool so installs, drains and queries actually collide on the
    // same sets; the fill-defer port additionally draws from the whole index
    // space so the LINES:1 read mux sees real variety.
    const std::array<int, 8> set_pool = {0, 1, 5, 64, 65, 128, 200, 255};

    constexpr int64_t kCycles = 2000;
    int64_t installs = 0;
    int64_t drains = 0;
    int64_t both_ports = 0;
    int64_t set_and_clear = 0;
    int64_t pinned_verdicts = 0;
    int64_t clear_verdicts = 0;

    for (int64_t t = 0; t < kCycles; t++) {
        In in;
        // Alternating phases so the vector spends long runs mostly pinned and
        // long runs mostly clear, rather than hovering half-populated.
        const bool pinning = ((t / 250) % 2) == 0;
        const unsigned set_rate = pinning ? 2u : 1u;  // out of 8
        const unsigned clr_rate = pinning ? 1u : 3u;  // out of 8

        if ((rng() % 8u) < set_rate) {
            in.cpin_set = true;
            in.cpin_set_set = set_pool[rng() % set_pool.size()];
            installs++;
        }
        if ((rng() % 8u) < clr_rate) {
            const int s = set_pool[rng() % set_pool.size()];
            // The input contract: set and clear never name the same set on one
            // cycle. The sweep honors it; the directed case above probes the
            // defined-but-unreachable collision.
            if (!in.cpin_set || in.cpin_set_set != s) {
                in.cpin_clr = true;
                in.cpin_clr_set = s;
                drains++;
            }
        }
        if (in.cpin_set && in.cpin_clr) set_and_clear++;

        in.lu_q = (rng() % 4u) != 0u;
        in.lu_set = set_pool[rng() % set_pool.size()];
        in.fl_q = (rng() % 4u) != 0u;
        in.fl_set = ((rng() % 2u) == 0u)
                        ? set_pool[rng() % set_pool.size()]
                        : static_cast<int>(rng() % kLines);
        if (in.lu_q && in.fl_q) both_ports++;

        if (u.ref.lu_out.valid) {
            if (u.ref.lu_out.pin) {
                pinned_verdicts++;
            } else {
                clear_verdicts++;
            }
        }

        u.tick(in, "sweep cycle " + std::to_string(t));
    }

    // The sweep is only evidence if it exercised the populations it exists for.
    PIN_CHECK(installs > 200, "the sweep installed too few pins: " << installs);
    PIN_CHECK(drains > 200, "the sweep drained too few chains: " << drains);
    PIN_CHECK(both_ports > 400,
              "the sweep rarely drove both query ports on one cycle: "
                  << both_ports);
    PIN_CHECK(set_and_clear > 20,
              "the sweep rarely set and cleared on one cycle: "
                  << set_and_clear);
    PIN_CHECK(pinned_verdicts > 300,
              "the sweep produced too few PINNED verdicts to mean anything: "
                  << pinned_verdicts);
    PIN_CHECK(clear_verdicts > 300,
              "the sweep produced too few UNPINNED verdicts: "
                  << clear_verdicts);
}
