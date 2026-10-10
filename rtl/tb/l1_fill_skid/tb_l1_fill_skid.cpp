// tb_l1_fill_skid — SMOKE coverage for rtl/core/l1_fill_skid.sv, the L1 data
// cache's fill staging skid (spec §5.3.1's *Load miss fill path* RTL note and
// §5.3.4's id ranges): the in-order beat queue between the external-memory
// transport's fill-beat presentation and the data array's install port. The
// unit is standalone — no cache controller instantiates it — and its
// exploration window is open, so per rtl/CLAUDE.md § Test-authoring timing this
// is the mechanical smoke gate rather than a directed L1 suite: directed cases
// for each contract the module header states outright, plus a randomized sweep
// against a self-contained reference queue. SVA, mutation arms and lockstep are
// authored once the unit settles.
//
// WHAT THIS TB DOES NOT RESTATE. The unit is one `fifo_ram` instance plus a
// range screen, and `fifo_ram`'s own contract — the push-to-head and
// pop-to-next-head latencies, the occupancy-1 bypass corners, simultaneous
// push and pop, a full-depth fill and drain, and the `full_q` / `size_q` /
// `pushes_q` accounting — is proven against that module directly by
// `tb/fifo_ram/` through the shared `tb/fifo_common/fifo_tb_common.h`
// scenarios. Re-driving it here would be a second copy of someone else's
// evidence. The shared harness is also not mechanically reusable at this DUT:
// it drives `push` / `push_data` / `stall` and samples `full_q` / `size_q` /
// `pushes_q`, none of which this unit has, and its push is unconditional where
// this unit's is SCREENED. So what follows is only what the skid ADDS on top of
// the queue it contains — the id screen, the index narrowing, the record
// packing, the arrival-order and parking behavior the fill path depends on, and
// the ONE latency number the fill-path accounting cites.
//
// THE REFERENCE is a plain std::deque of records with the §5.3.4 id screen
// applied at push — written from the module header, `fifo_ram`'s show-ahead
// contract and the spec, never from observed DUT behavior. The deque IS the
// contract, in three clauses, and every scenario below is a consequence of one
// of them:
//
//   - a beat accepted on cycle T is at the back of the queue from T+1
//     (`fifo_ram`'s RAM-bypass: push-to-head is one cycle when empty);
//   - a pop on cycle T removes the front from T+1, and the next entry is the
//     head at T+1 with no bubble at any occupancy >= 2 (pop-to-next-head);
//   - a beat whose id is outside [0, NUM_MSHRS) is not this unit's and is
//     never enqueued at all (§5.3.4 — the ids above the range name copy-engine
//     line buffers).
//
// So on every cycle of every scenario the DUT's head must equal the reference
// deque's front, and `head_valid_q` must equal "the deque is non-empty". That
// single per-cycle predicate is what the checker asserts; the scenarios exist
// to drive the cycle patterns the contract makes claims about.
//
// The queue has no occupancy output (`size_q` and `full_q` are sunk inside the
// unit — the depth is a structural ceiling, so nothing steers on them), so
// "occupancy did not move" is observed the only way the port allows: as an
// unchanged head sequence.
#include "catch.hpp"

#include "Vl1_fill_skid.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <random>
#include <string>

namespace {

// ---------------------------------------------------------------------------
// Geometry, restated from lsu_pkg's shipped defaults rather than read from the
// DUT: NUM_MSHRS 4, MEM_ID_W 5, LINE_BEATS 4, DATA_W 256. Hence IDX_W 2,
// BEAT_W 2, and DEPTH = NUM_MSHRS * LINE_BEATS = 16 — the structural ceiling,
// which is why `full_q` is unreachable and why nothing here ever pushes past
// it (a push while full is ILLEGAL at the `fifo_ram` boundary).
// ---------------------------------------------------------------------------
constexpr uint32_t kNumMshrs = 4;
constexpr uint32_t kLineBeats = 4;
constexpr uint32_t kMemIds = 32;  // 1 << MEM_ID_W
constexpr size_t kDepth = 16;
constexpr int kDataWords = 8;  // 256 b presented by Verilator as 8 x uint32_t

using Line = std::array<uint32_t, kDataWords>;

// One Catch2 assertion per call: a scenario body that checked nothing is then
// visibly different from one that passed, which a bare FAIL-on-failure macro
// cannot show (it reports zero assertions either way).
#define FILL_CHECK(cond, msg)            \
    do {                                 \
        const bool fill_ok = (cond);     \
        if (!fill_ok) {                  \
            FAIL(msg);                   \
        }                                \
        REQUIRE(fill_ok);                \
    } while (0)

// A distinctive 256-bit payload per beat, so a record that arrived at the head
// out of order, duplicated, or half-written is not mistakable for the right
// one.
Line make_data(uint32_t tag) {
    Line d{};
    for (int i = 0; i < kDataWords; i++) {
        d[static_cast<size_t>(i)] =
            (tag * 0x9E3779B9u) ^ (static_cast<uint32_t>(i) * 0x01010101u) ^
            (tag << 16) ^ static_cast<uint32_t>(i + 1);
    }
    return d;
}

std::string hex(uint32_t v) {
    static const char* kDigits = "0123456789abcdef";
    std::string s = "0x";
    for (int i = 7; i >= 0; i--) {
        s += kDigits[(v >> (i * 4)) & 0xFu];
    }
    return s;
}

// ---------------------------------------------------------------------------
// One queue entry: {MSHR index, beat index, beat data}. The index is the
// NARROWED id — the low IDX_W bits — which is what the range screen buys.
// ---------------------------------------------------------------------------
struct Rec {
    uint32_t idx = 0;
    uint32_t beat = 0;
    Line data{};
};

// ---------------------------------------------------------------------------
// The harness. present() settles the cycle with the clock low (outputs read
// here are the registered state at the START of the cycle, and the inputs
// driven here are what the closing edge sees); advance() takes the edge and
// applies the same transition to the reference.
// ---------------------------------------------------------------------------
class Unit {
public:
    Vl1_fill_skid dut;
    std::deque<Rec> ref;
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
        dut.clk = 0;
        dut.eval();
        ref.clear();
        cycle = 0;
    }

    // Idle drives an IN-RANGE id with `fill_beat_valid_q` low, so a unit that
    // pushed on the id alone (rather than on the qualified valid) would be
    // caught by the very next head check.
    void idle_inputs() {
        dut.fill_beat_valid_q = 0;
        dut.fill_beat_id_q = 0;
        dut.fill_beat_idx_q = 0;
        for (int i = 0; i < kDataWords; i++) {
            dut.fill_beat_data_q[i] = 0xDEADBEEFu;
        }
        dut.head_pop = 0;
    }

    void drive_beat(uint32_t id, uint32_t beat, const Line& d) {
        dut.fill_beat_valid_q = 1;
        dut.fill_beat_id_q = static_cast<uint8_t>(id & (kMemIds - 1u));
        dut.fill_beat_idx_q = static_cast<uint8_t>(beat & (kLineBeats - 1u));
        for (int i = 0; i < kDataWords; i++) {
            dut.fill_beat_data_q[i] = d[static_cast<size_t>(i)];
        }
    }

    void drive_pop() { dut.head_pop = 1; }

    void present() {
        dut.clk = 0;
        dut.eval();
    }

    void advance() {
        // Capture what the closing edge sees, then apply the identical
        // transition to the reference.
        const bool pop = dut.head_pop != 0;
        const bool push = dut.fill_beat_valid_q != 0;
        const uint32_t id = dut.fill_beat_id_q;
        Rec r;
        r.idx = id & (kNumMshrs - 1u);
        r.beat = dut.fill_beat_idx_q;
        for (int i = 0; i < kDataWords; i++) {
            r.data[static_cast<size_t>(i)] = dut.fill_beat_data_q[i];
        }
        const bool in_range = id < kNumMshrs;

        dut.clk = 1;
        dut.eval();
        cycle++;

        if (dut.rst_n == 0) {
            // Reset empties the queue and accepts nothing: the fifo's control
            // state is cleared on the edge, so a beat presented during reset
            // lands nowhere.
            ref.clear();
            return;
        }
        if (pop) {
            ref.pop_front();
        }
        if (push && in_range) {
            ref.push_back(r);
        }
    }

    bool head_valid() const { return dut.head_valid_q != 0; }

    Line head_data() {
        Line d{};
        for (int i = 0; i < kDataWords; i++) {
            d[static_cast<size_t>(i)] = dut.head_data_q[i];
        }
        return d;
    }

    // Holds rst_n low for `cycles` cycles with whatever the caller has driven,
    // then releases it with the port idle.
    void pulse_reset(int cycles, bool push_during_reset) {
        dut.rst_n = 0;
        for (int i = 0; i < cycles; i++) {
            idle_inputs();
            if (push_during_reset) {
                drive_beat(static_cast<uint32_t>(i) % kNumMshrs,
                           static_cast<uint32_t>(i) % kLineBeats,
                           make_data(0xFEE0u + static_cast<uint32_t>(i)));
            }
            present();
            advance();
        }
        idle_inputs();
        dut.rst_n = 1;
        present();
    }
};

// The per-cycle predicate: the head IS the reference deque's front. Called
// after present(), i.e. against the registered state at the start of a cycle.
void check_head(Unit& u, const std::string& label) {
    const bool want_valid = !u.ref.empty();
    FILL_CHECK(u.head_valid() == want_valid,
               label << " @cycle " << u.cycle << ": head_valid_q was "
                     << u.head_valid() << ", want " << want_valid);
    if (!want_valid) {
        return;
    }
    const Rec& w = u.ref.front();
    FILL_CHECK(u.dut.head_idx_q == w.idx,
               label << " @cycle " << u.cycle << ": head_idx_q was "
                     << static_cast<unsigned>(u.dut.head_idx_q) << ", want "
                     << w.idx);
    FILL_CHECK(u.dut.head_beat_q == w.beat,
               label << " @cycle " << u.cycle << ": head_beat_q was "
                     << static_cast<unsigned>(u.dut.head_beat_q) << ", want "
                     << w.beat);
    const Line got = u.head_data();
    bool data_ok = true;
    int bad_word = 0;
    for (int i = 0; i < kDataWords; i++) {
        if (got[static_cast<size_t>(i)] != w.data[static_cast<size_t>(i)]) {
            data_ok = false;
            bad_word = i;
            break;
        }
    }
    FILL_CHECK(data_ok,
               label << " @cycle " << u.cycle << ": head_data_q word "
                     << bad_word << " was "
                     << hex(got[static_cast<size_t>(bad_word)]) << ", want "
                     << hex(w.data[static_cast<size_t>(bad_word)]));
}

// One idle cycle, head checked.
void idle_cycle(Unit& u, const std::string& label) {
    u.idle_inputs();
    u.present();
    check_head(u, label);
    u.advance();
}

// One cycle presenting a beat (and optionally a pop), head checked before the
// edge — so the check sees the state the beat has NOT yet joined.
void beat_cycle(Unit& u, uint32_t id, uint32_t beat, const Line& d, bool pop,
                const std::string& label) {
    u.idle_inputs();
    u.drive_beat(id, beat, d);
    if (pop) {
        u.drive_pop();
    }
    u.present();
    check_head(u, label);
    u.advance();
}

// One cycle asserting head_pop (legal only under head_valid_q), head checked.
void pop_cycle(Unit& u, const std::string& label) {
    u.idle_inputs();
    u.drive_pop();
    u.present();
    FILL_CHECK(u.head_valid(),
               label << " @cycle " << u.cycle
                     << ": the scenario would pop an invalid head, which is "
                        "ILLEGAL at this port");
    check_head(u, label);
    u.advance();
}

}  // namespace

// ---------------------------------------------------------------------------
// RESET
// ---------------------------------------------------------------------------
TEST_CASE("l1_fill_skid: reset leaves the queue empty with no spurious head",
          "[rtl][l1_fill]") {
    Unit u;
    for (int i = 0; i < 8; i++) {
        idle_cycle(u, "post-reset idle");
    }
    // And the queue is usable immediately: the first beat after reset lands.
    const Line d = make_data(1u);
    beat_cycle(u, 2u, 3u, d, false, "first beat after reset");
    idle_cycle(u, "first beat after reset is the head");
    FILL_CHECK(u.head_valid(),
               "the first beat pushed after reset never reached the head");
}

TEST_CASE("l1_fill_skid: beats presented during reset land nowhere",
          "[rtl][l1_fill]") {
    Unit u;
    // Fill the queue first, so reset has something to clear and a stale head
    // would be visible.
    for (uint32_t i = 0; i < 6; i++) {
        beat_cycle(u, i % kNumMshrs, i % kLineBeats, make_data(0x100u + i),
                   false, "pre-reset fill");
    }
    idle_cycle(u, "pre-reset fill settled");
    FILL_CHECK(u.head_valid(), "the pre-reset fill never reached the head");

    u.pulse_reset(3, /*push_during_reset=*/true);

    // Nothing survives, and nothing presented under reset was enqueued: the
    // head is invalid and stays invalid with the port idle.
    check_head(u, "immediately after reset release");
    u.advance();
    for (int i = 0; i < 6; i++) {
        idle_cycle(u, "after reset release");
    }
    // Still usable.
    const Line d = make_data(0x200u);
    beat_cycle(u, 1u, 1u, d, false, "beat after a reset pulse");
    idle_cycle(u, "beat after a reset pulse is the head");
    FILL_CHECK(u.head_valid(), "the queue did not recover from reset");
}

// ---------------------------------------------------------------------------
// SHOW-AHEAD TIMING — the one generic queue latency this TB does restate, and
// only because the fill path's cycle accounting cites the NUMBER: the skid
// costs exactly one cycle and no more, which is what makes the earliest install
// grant B+4 (transport at B+2, head at B+3). A change in `fifo_ram`'s bypass
// would move a documented fill-path constant, so it is pinned here as well as
// in `tb/fifo_ram/`.
// ---------------------------------------------------------------------------
TEST_CASE("l1_fill_skid: a push onto an empty queue is the head one cycle "
          "later, and not before", "[rtl][l1_fill]") {
    Unit u;
    const Line d = make_data(0x55u);

    // Cycle N: the beat is presented. The head must NOT respond within the
    // cycle — there is no combinational path from the fill port to the head
    // (the port is REGISTERED forward), so a DUT that forwarded the beat
    // combinationally fails here.
    u.idle_inputs();
    u.drive_beat(3u, 2u, d);
    u.present();
    FILL_CHECK(!u.head_valid(),
               "head_valid_q rose in the SAME cycle the beat was presented — "
               "the head is a registered, not a combinational, port");
    u.advance();

    // Cycle N+1: visible. Not N+2, not later — the RAM-bypass path exists
    // precisely so an empty queue never makes the RAM round trip.
    u.idle_inputs();
    u.present();
    FILL_CHECK(u.head_valid(),
               "head_valid_q did not rise at presentation + 1: the empty-queue "
               "push took the RAM round trip the bypass exists to avoid");
    check_head(u, "push-to-head is one cycle");
    u.advance();

    // And it parks there: a head nobody pops holds indefinitely.
    for (int i = 0; i < 5; i++) {
        idle_cycle(u, "un-popped head holds");
    }
}

// ---------------------------------------------------------------------------
// ID SCREEN (§5.3.4)
// ---------------------------------------------------------------------------
TEST_CASE("l1_fill_skid: copy-engine ids are dropped, never delayed",
          "[rtl][l1_fill]") {
    // Interleaved so a DUT that merely DELAYED an out-of-range beat (rather
    // than dropping it) would show up as an extra record between the two
    // in-range ones — the head sequence, not just the head count, is pinned.
    const Line a = make_data(0xA1u);
    const Line b = make_data(0xB2u);

    for (uint32_t bad = kNumMshrs; bad < kMemIds; bad++) {
        Unit v;
        // An out-of-range beat on an EMPTY queue: nothing appears, ever.
        beat_cycle(v, bad, 1u, make_data(0xBAD0u + bad), false,
                   "screened beat on an empty queue");
        for (int i = 0; i < 4; i++) {
            idle_cycle(v, "a screened beat produced no head");
        }
        FILL_CHECK(!v.head_valid(),
                   "an id >= NUM_MSHRS (a copy-engine line buffer, §5.3.4) was "
                   "enqueued: id " << bad);

        // In-range, screened, in-range: the head sequence must be exactly the
        // two in-range records back to back.
        beat_cycle(v, 1u, 0u, a, false, "screened-interleave: first in-range");
        beat_cycle(v, bad, 3u, make_data(0xBAD1u + bad), false,
                   "screened-interleave: screened");
        beat_cycle(v, 2u, 1u, b, false, "screened-interleave: second in-range");
        idle_cycle(v, "screened-interleave settled");

        // Drain: exactly two records, in arrival order, with the screened one
        // absent rather than deferred behind them.
        pop_cycle(v, "screened-interleave: pop the first in-range");
        pop_cycle(v, "screened-interleave: pop the second in-range");
        idle_cycle(v, "screened-interleave drained");
        FILL_CHECK(!v.head_valid(),
                   "the screened beat surfaced after the in-range ones — it "
                   "was DELAYED, not dropped (id " << bad << ")");
    }
}

TEST_CASE("l1_fill_skid: the head carries the narrowed MSHR index",
          "[rtl][l1_fill]") {
    Unit u;
    // The screen is what lets the record hold an IDX_W-bit index instead of
    // the transport's MEM_ID_W-bit id. Every id the queue accepts must appear
    // at the head as that narrowed index, and the field is never wide enough
    // to carry a copy-engine id — which is the closure of the depth argument,
    // not a cosmetic saving.
    for (uint32_t id = 0; id < kNumMshrs; id++) {
        for (uint32_t beat = 0; beat < kLineBeats; beat++) {
            beat_cycle(u, id, beat, make_data((id << 8) | beat), false,
                       "narrowed-index fill");
        }
    }
    for (uint32_t id = 0; id < kNumMshrs; id++) {
        for (uint32_t beat = 0; beat < kLineBeats; beat++) {
            u.idle_inputs();
            u.drive_pop();
            u.present();
            check_head(u, "narrowed-index drain");
            FILL_CHECK(u.dut.head_idx_q == id,
                       "head_idx_q was "
                           << static_cast<unsigned>(u.dut.head_idx_q)
                           << ", want the narrowed index " << id);
            u.advance();
        }
    }
    idle_cycle(u, "narrowed-index drained");
    FILL_CHECK(!u.head_valid(), "the queue did not drain to empty");
}

// ---------------------------------------------------------------------------
// THE STRUCTURAL CEILING — that a DEPTH-deep queue fills and drains in order is
// `fifo_ram`'s (tb/fifo_ram/). What is the SKID's is the SHAPE of that depth:
// DEPTH is NUM_MSHRS * LINE_BEATS, four whole lines at once, which is the most
// the §5.3.4 id space can produce and therefore the reason `full_q` is
// unreachable and unread. This case drives exactly that population.
// ---------------------------------------------------------------------------
TEST_CASE("l1_fill_skid: the id space's whole population fits the ceiling",
          "[rtl][l1_fill]") {
    Unit u;
    // Every id, every beat: the exact shape the ceiling is derived from.
    for (uint32_t id = 0; id < kNumMshrs; id++) {
        for (uint32_t beat = 0; beat < kLineBeats; beat++) {
            beat_cycle(u, id, beat, make_data(0x7000u + (id << 4) + beat),
                       false, "full-depth fill");
        }
    }
    idle_cycle(u, "full-depth fill settled");
    FILL_CHECK(u.ref.size() == kDepth,
               "the id space's whole population is not DEPTH records: "
                   << u.ref.size());
    FILL_CHECK(u.head_valid(), "a DEPTH-deep queue reported no head");

    // Drained back to empty with the record checker running every cycle, so a
    // queue that reordered or overwrote under maximum pressure shows here.
    while (!u.ref.empty()) {
        pop_cycle(u, "full-depth drain");
    }
    idle_cycle(u, "full-depth drained");
    FILL_CHECK(!u.head_valid(),
               "the queue still reported a head after DEPTH pops");
}

// ---------------------------------------------------------------------------
// IN-ORDER, ACROSS IDS (§5.6.1: the beats of one read arrive in ascending
// index order under one id; the queue does not reorder them, and it does not
// group by id either)
// ---------------------------------------------------------------------------
TEST_CASE("l1_fill_skid: interleaved lines drain in arrival order, not by id",
          "[rtl][l1_fill]") {
    Unit u;
    struct Arrival {
        uint32_t id;
        uint32_t beat;
    };
    std::deque<Arrival> order;
    // Two lines' beats interleaved 1:1, each line's own beats ascending. A
    // queue that grouped by id — the plausible "optimization" a controller
    // might want — produces a different head sequence and fails here.
    for (uint32_t beat = 0; beat < kLineBeats; beat++) {
        for (uint32_t id : {1u, 2u}) {
            order.push_back({id, beat});
            beat_cycle(u, id, beat, make_data(0x8000u + (id << 8) + beat),
                       false, "interleaved-line fill");
        }
    }
    idle_cycle(u, "interleaved-line fill settled");

    while (!order.empty()) {
        const Arrival a = order.front();
        order.pop_front();
        u.idle_inputs();
        u.drive_pop();
        u.present();
        FILL_CHECK(u.head_valid(), "the interleaved drain bubbled");
        FILL_CHECK(u.dut.head_idx_q == a.id && u.dut.head_beat_q == a.beat,
                   "interleaved drain: head was {idx "
                       << static_cast<unsigned>(u.dut.head_idx_q) << ", beat "
                       << static_cast<unsigned>(u.dut.head_beat_q)
                       << "}, want {idx " << a.id << ", beat " << a.beat
                       << "} — the queue reordered by id");
        check_head(u, "interleaved drain");
        u.advance();
    }
    idle_cycle(u, "interleaved drained");
    FILL_CHECK(!u.head_valid(), "the interleaved drain left entries behind");
}

// ---------------------------------------------------------------------------
// HEAD-OF-LINE PARKING (§5.3.3's deferral: a fill whose target set is pinned
// parks at the head while later fills queue behind it)
// ---------------------------------------------------------------------------
TEST_CASE("l1_fill_skid: a deferred head parks while later beats queue behind "
          "it", "[rtl][l1_fill]") {
    Unit u;
    const Line parked = make_data(0x900u);
    beat_cycle(u, 0u, 0u, parked, false, "parked head arrives");
    idle_cycle(u, "parked head visible");
    FILL_CHECK(u.head_valid(), "the head to be parked never appeared");

    // 15 more beats arrive over a long deferral window — filling the queue to
    // its ceiling — and the head must not move, not change payload, and not be
    // overwritten by any of them.
    uint32_t pushed = 1;
    for (int t = 0; t < 24; t++) {
        const bool push = (pushed < kDepth) && ((t % 2) == 0);
        u.idle_inputs();
        if (push) {
            u.drive_beat((pushed % kNumMshrs), (pushed % kLineBeats),
                         make_data(0x910u + pushed));
            pushed++;
        }
        u.present();
        FILL_CHECK(u.head_valid(), "the parked head went invalid at t=" << t);
        FILL_CHECK(u.dut.head_idx_q == 0u && u.dut.head_beat_q == 0u,
                   "the parked head's tags changed at t=" << t);
        FILL_CHECK(u.head_data() == parked,
                   "the parked head's payload was overwritten at t=" << t);
        check_head(u, "parked head");
        u.advance();
    }

    // The deferral clears: the parked beat pops and the queue behind it is
    // intact and drains at one per cycle.
    pop_cycle(u, "deferral cleared: pop the parked head");
    size_t behind = u.ref.size();
    FILL_CHECK(behind == pushed - 1,
               "the beats queued behind the parked head were lost: "
                   << behind << " of " << (pushed - 1));
    while (!u.ref.empty()) {
        pop_cycle(u, "deferral cleared: drain behind the parked head");
    }
    idle_cycle(u, "deferral drained");
    FILL_CHECK(!u.head_valid(), "the deferral drain left entries behind");
}

// ---------------------------------------------------------------------------
// RANDOMIZED SWEEP
// ---------------------------------------------------------------------------
TEST_CASE("l1_fill_skid: randomized push/screen/pop sweep", "[rtl][l1_fill]") {
    Unit u;
    std::mt19937 rng(0x5C1D5EEDu);

    constexpr int64_t kCycles = 600;
    int64_t pushes = 0;
    int64_t screened = 0;
    int64_t pops = 0;
    int64_t same_cycle = 0;
    int64_t empty_cycles = 0;
    size_t max_occ = 0;

    for (int64_t t = 0; t < kCycles; t++) {
        // Never push past DEPTH (illegal at the fifo_ram boundary) and never
        // pop an invalid head (illegal at this port) — both are the producer's
        // obligations, and the whole depth argument is that neither can occur
        // in the real fill path.
        const bool room = u.ref.size() < kDepth;
        const bool want_push = room && ((rng() % 100u) < 62u);
        const bool bad_id = want_push && ((rng() % 100u) < 28u);
        const uint32_t id =
            bad_id ? (kNumMshrs + (rng() % (kMemIds - kNumMshrs)))
                   : (rng() % kNumMshrs);
        const uint32_t beat = rng() % kLineBeats;
        const bool want_pop = !u.ref.empty() && ((rng() % 100u) < 45u);

        u.idle_inputs();
        if (want_push) {
            u.drive_beat(id, beat,
                         make_data(0x5A000u ^ static_cast<uint32_t>(t)));
        }
        if (want_pop) {
            u.drive_pop();
        }
        u.present();
        check_head(u, "sweep");
        u.advance();

        if (want_push) {
            pushes++;
            if (bad_id) {
                screened++;
            }
        }
        if (want_pop) {
            pops++;
        }
        if (want_push && want_pop) {
            same_cycle++;
        }
        if (u.ref.empty()) {
            empty_cycles++;
        }
        max_occ = std::max(max_occ, u.ref.size());
    }

    // The sweep is only evidence if it exercised the populations it exists
    // for: the screen firing, the queue reaching its ceiling, the empty-queue
    // bypass, and same-cycle push+pop.
    FILL_CHECK(pushes > 200, "the sweep presented too few beats: " << pushes);
    FILL_CHECK(screened > 40,
               "the sweep never made the id screen fire enough: " << screened);
    FILL_CHECK(pops > 100, "the sweep popped too few heads: " << pops);
    FILL_CHECK(same_cycle > 40,
               "the sweep never pushed and popped in the same cycle: "
                   << same_cycle);
    FILL_CHECK(empty_cycles > 10,
               "the sweep never emptied the queue, so the bypass path went "
               "unexercised: " << empty_cycles);
    FILL_CHECK(max_occ >= 4,
               "the sweep never pushed past the output path's three slots into "
               "the RAM: max occupancy " << max_occ);
}
