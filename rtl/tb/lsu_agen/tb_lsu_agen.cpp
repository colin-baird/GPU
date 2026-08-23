// tb_lsu_agen — SMOKE coverage for rtl/core/lsu_agen.sv, load/store address
// generation (spec §5.1). The unit is standalone — nothing instantiates it yet
// — and its exploration window is open, so per rtl/CLAUDE.md § Test-authoring
// timing this is the mechanical smoke gate rather than a directed L1 suite:
// directed cases for each contract the module header states outright, plus a
// randomized sweep against a self-contained reference. SVA, mutation arms and
// L2/L3 are authored once the microarchitecture settles.
//
// THE REFERENCE is a schedule, written from the module header and spec §5.1 —
// never from observed DUT behavior. Four clauses, and every scenario below is a
// consequence of one of them:
//
//   1. ACCEPT. An operation presented on cycle P is accepted on the first cycle
//      A >= P on which its TARGET face's `entry_free_q` is high. (The producer
//      only presents while the unit is free, so A is well defined.)
//   2. WALK. Beat k of an accepted operation is pushed on cycle A+2+k, for
//      k in [0, BEATS). The meta record is pushed on cycle A+1+BEATS — the same
//      cycle as the FINAL beat, never earlier. The TWO in A+2+k is the
//      select→add rank: beat k is SELECTED on A+k, ADDED on A+1+k and visible
//      on the push face the cycle after that.
//   3. ROUTE. Every push of an operation goes to the `g_` face if
//      `op_is_shared_q` is low and the `s_` face if it is high; the other face
//      is silent for that operation.
//   4. BUSY. `busy_q` is high on cycles P+1 .. A+BEATS and low elsewhere, so an
//      accepted operation occupies the unit for BEATS+1 cycles. The last of
//      those cycles is the add rank's DRAIN — the select rank is finished and
//      only the final beat's add and the meta record are still in flight.
//   5. ABUTMENT. The state graph is back in AGEN_IDLE on that drain cycle, so a
//      successor presented there is ACCEPTED there: the accept cadence is
//      BEATS, not BEATS+1, and every `op_*` pin belongs to the SUCCESSOR while
//      the previous operation's last beat and meta record are still being
//      formed. The operand-hold contract therefore runs to the operation's LAST
//      SELECT and no further, and everything the add rank needs is staged onto
//      the select edge. `Model` below drives the loose BEATS+1 spacing; the
//      abutting cases near the end of the file drive the tight one, which is
//      the only spacing that can tell a correctly-staged unit from one reading
//      a raw pin a cycle late.
//
// The record contents are arithmetic, not schedule: beat k's address half is
// base[8k+j] + imm for j in [0, BEAT_LANES) at word j, its store half is
// stdata[8k+j] at word BEAT_LANES+j, and the meta record is the header's field
// table packed LSB-first.
//
// ADVERSARIAL DRIVE. The operand vectors are the PRODUCER's registers — the
// unit is contracted to keep no copy and to read them only while it is
// occupied. So the driver POISONS every `op_*` field on any cycle the unit is
// neither presented to nor busy: a unit that latched the operation at accept,
// or that read a lane one cycle late, sees poison and fails on the record.
#include "catch.hpp"

#include "Vlsu_agen.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Geometry, restated from the shipped defaults rather than read from the DUT:
// LANES 32, BEAT_LANES 8, WORD_W 32, WARP_W 3 (lsu_pkg::WARP_W), DEST_W 5.
// Hence BEATS 4, a 512-bit beat record (16 Verilator words) and a 44-bit meta
// record (one uint64_t).
// ---------------------------------------------------------------------------
constexpr uint32_t kLanes = 32;
constexpr uint32_t kBeatLanes = 8;
constexpr uint32_t kBeats = kLanes / kBeatLanes;
constexpr int kBeatWords = 16;   // 512 b / 32
constexpr int kBaseWords = 32;   // 1024 b / 32

using BeatRec = std::array<uint32_t, kBeatWords>;

#define AGEN_CHECK(cond, msg)            \
    do {                                 \
        const bool agen_ok = (cond);     \
        if (!agen_ok) {                  \
            FAIL(msg);                   \
        }                                \
        REQUIRE(agen_ok);                \
    } while (0)

std::string hex(uint64_t v) {
    static const char* kDigits = "0123456789abcdef";
    std::string s = "0x";
    for (int i = 15; i >= 0; i--) {
        s += kDigits[(v >> (i * 4)) & 0xFu];
    }
    return s;
}

// ---------------------------------------------------------------------------
// One operation, in the shape of the provisional dispatch face.
// ---------------------------------------------------------------------------
struct Op {
    uint32_t warp = 0;
    uint32_t dest = 0;
    bool is_store = false;
    bool is_shared = false;
    uint32_t size = 2;
    bool is_signed = false;
    uint32_t mask = 0xFFFFFFFFu;
    uint32_t imm = 0;
    std::array<uint32_t, kLanes> base{};
    std::array<uint32_t, kLanes> stdata{};
};

// The header's meta packing, LSB-first:
//   [31:0] mask, [32] signed, [34:33] size, [35] is_store, [40:36] dest,
//   [43:41] warp.
uint64_t pack_meta(const Op& op) {
    uint64_t m = static_cast<uint64_t>(op.mask);
    m |= static_cast<uint64_t>(op.is_signed ? 1u : 0u) << 32;
    m |= static_cast<uint64_t>(op.size & 0x3u) << 33;
    m |= static_cast<uint64_t>(op.is_store ? 1u : 0u) << 35;
    m |= static_cast<uint64_t>(op.dest & 0x1Fu) << 36;
    m |= static_cast<uint64_t>(op.warp & 0x7u) << 41;
    return m;
}

// Beat k: lane 8k+j's address at word j, its store word at word BEAT_LANES+j.
BeatRec pack_beat(const Op& op, uint32_t k) {
    BeatRec r{};
    for (uint32_t j = 0; j < kBeatLanes; j++) {
        const uint32_t lane = k * kBeatLanes + j;
        r[j] = op.base[lane] + op.imm;  // wraps mod 2^32, as the ISA does
        r[kBeatLanes + j] = op.stdata[lane];
    }
    return r;
}

// A distinctive operand vector per seed, so a beat that arrived from the wrong
// lane group, or a store half muxed from the address half, is not mistakable
// for the right one.
Op make_op(uint32_t seed) {
    Op op;
    op.warp = seed % 8u;
    op.dest = (seed * 7u) % 32u;
    op.is_store = ((seed >> 3) & 1u) != 0u;
    op.is_shared = false;
    op.size = seed % 3u;
    op.is_signed = ((seed >> 2) & 1u) != 0u;
    op.mask = (seed == 0u) ? 0xFFFFFFFFu : (seed * 0x9E3779B9u) | 1u;
    op.imm = seed * 0x40u;
    for (uint32_t l = 0; l < kLanes; l++) {
        op.base[l] = (seed * 0x01000193u) ^ (l * 0x00010000u) ^ (l + 1u);
        op.stdata[l] = (seed * 0x85EBCA6Bu) ^ (l * 0x0F0F0F0Fu) ^ 0xA5A5u;
    }
    return op;
}

// ---------------------------------------------------------------------------
// A push observed on one of the two faces, tagged with the cycle it was
// visible on.
// ---------------------------------------------------------------------------
struct Push {
    int64_t cycle = 0;
    bool shared_face = false;
    bool is_meta = false;
    BeatRec beat{};
    uint64_t meta = 0;
};

// ---------------------------------------------------------------------------
// The harness. present() settles the cycle with the clock low — outputs read
// there are the registered state for the whole cycle, and inputs driven there
// are what the closing edge sees. advance() takes the edge.
// ---------------------------------------------------------------------------
class Unit {
public:
    Vlsu_agen dut;
    int64_t cycle = 0;
    std::vector<Push> pushes;

    Unit() {
        poison_op();
        dut.op_valid_q = 0;
        dut.g_entry_free_q = 1;
        dut.s_entry_free_q = 1;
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
        cycle = 0;
        pushes.clear();
    }

    // Every op_* field driven to a value no scenario uses, so a unit that
    // read one outside its contracted window produces a record that cannot
    // match.
    void poison_op() {
        dut.op_valid_q = 0;
        dut.op_warp_q = 0x5;
        dut.op_dest_q = 0x15;
        dut.op_is_store_q = 1;
        dut.op_is_shared_q = 1;
        dut.op_size_q = 0x3;
        dut.op_signed_q = 1;
        dut.op_mask_q = 0xDEADBEEFu;
        dut.op_imm_q = 0xBAD0BAD0u;
        for (int i = 0; i < kBaseWords; i++) {
            dut.op_base_q[i] = 0xDEAD0000u + static_cast<uint32_t>(i);
            dut.op_stdata_q[i] = 0xBEEF0000u + static_cast<uint32_t>(i);
        }
    }

    // The operand fields, without the valid: what the producer holds stable
    // while the unit is busy.
    void hold_op(const Op& op) {
        dut.op_warp_q = static_cast<uint8_t>(op.warp);
        dut.op_dest_q = static_cast<uint8_t>(op.dest);
        dut.op_is_store_q = op.is_store ? 1 : 0;
        dut.op_is_shared_q = op.is_shared ? 1 : 0;
        dut.op_size_q = static_cast<uint8_t>(op.size);
        dut.op_signed_q = op.is_signed ? 1 : 0;
        dut.op_mask_q = op.mask;
        dut.op_imm_q = op.imm;
        for (uint32_t l = 0; l < kLanes; l++) {
            dut.op_base_q[l] = op.base[l];
            dut.op_stdata_q[l] = op.stdata[l];
        }
    }

    void present_op(const Op& op) {
        hold_op(op);
        dut.op_valid_q = 1;
    }

    void present() {
        dut.clk = 0;
        dut.eval();
    }

    // Records whatever the two faces are showing this cycle.
    void sample() {
        if (dut.g_beat_push_q != 0) {
            Push p;
            p.cycle = cycle;
            p.shared_face = false;
            for (int i = 0; i < kBeatWords; i++) {
                p.beat[static_cast<size_t>(i)] = dut.g_beat_data_q[i];
            }
            pushes.push_back(p);
        }
        if (dut.s_beat_push_q != 0) {
            Push p;
            p.cycle = cycle;
            p.shared_face = true;
            for (int i = 0; i < kBeatWords; i++) {
                p.beat[static_cast<size_t>(i)] = dut.s_beat_data_q[i];
            }
            pushes.push_back(p);
        }
        if (dut.g_meta_push_q != 0) {
            Push p;
            p.cycle = cycle;
            p.shared_face = false;
            p.is_meta = true;
            p.meta = dut.g_meta_data_q;
            pushes.push_back(p);
        }
        if (dut.s_meta_push_q != 0) {
            Push p;
            p.cycle = cycle;
            p.shared_face = true;
            p.is_meta = true;
            p.meta = dut.s_meta_data_q;
            pushes.push_back(p);
        }
    }

    void advance() {
        dut.clk = 1;
        dut.eval();
        cycle++;
    }

    bool busy() const { return dut.busy_q != 0; }
};

// ---------------------------------------------------------------------------
// The reference: a scheduler that models clauses 1-4 of the contract and drives
// the DUT from that model. It presents an operation only when the model says
// the unit is free, records the pushes the model expects, and checks busy_q on
// every cycle.
// ---------------------------------------------------------------------------
class Model {
public:
    // Operations queued to present, in order.
    std::vector<Op> program;
    // Per-cycle entry_free for each face; index is the cycle. Short vectors
    // repeat their last element.
    std::vector<bool> g_free{true};
    std::vector<bool> s_free{true};

    std::vector<Push> expected;

    bool free_at(bool shared, int64_t c) const {
        const std::vector<bool>& v = shared ? s_free : g_free;
        const size_t i = static_cast<size_t>(c);
        return i < v.size() ? v[i] : v.back();
    }

    // Runs `cycles` cycles, presenting the program as fast as the contract
    // allows. Returns with u.pushes holding everything observed.
    void run(Unit& u, int64_t cycles, const std::string& label) {
        size_t next_op = 0;
        bool holding = false;   // an operation is presented, waiting or walking
        bool accepted = false;  // ... and its walk has started
        Op held;
        int64_t present_cycle = 0;  // P
        int64_t ready_cycle = 0;    // A + BEATS: first cycle presentable again
        // busy_q's window, clause 4. The upper bound is unknown until the
        // operation is accepted, which is exactly the "waiting" case.
        int64_t busy_lo = 0;
        int64_t busy_hi = -1;

        for (int64_t c = 0; c < cycles; c++) {
            u.poison_op();
            if (!holding && c >= ready_cycle && next_op < program.size()) {
                held = program[next_op];
                next_op++;
                holding = true;
                accepted = false;
                present_cycle = c;
                busy_lo = c + 1;
                busy_hi = INT64_MAX;
                u.present_op(held);
            } else if (holding) {
                u.hold_op(held);
            }

            u.dut.g_entry_free_q = free_at(false, c) ? 1 : 0;
            u.dut.s_entry_free_q = free_at(true, c) ? 1 : 0;

            u.present();

            const bool want_busy = (c >= busy_lo) && (c <= busy_hi);
            AGEN_CHECK(u.busy() == want_busy,
                       label << " @cycle " << c << ": busy_q was " << u.busy()
                             << ", want " << want_busy);

            // Clause 1: accept on the first cycle the target face is free.
            if (holding && !accepted && free_at(held.is_shared, c)) {
                const int64_t a = c;
                for (uint32_t k = 0; k < kBeats; k++) {
                    Push p;
                    p.cycle = a + 2 + static_cast<int64_t>(k);
                    p.shared_face = held.is_shared;
                    p.beat = pack_beat(held, k);
                    expected.push_back(p);
                }
                Push m;
                m.cycle = a + 1 + static_cast<int64_t>(kBeats);
                m.shared_face = held.is_shared;
                m.is_meta = true;
                m.meta = pack_meta(held);
                expected.push_back(m);

                accepted = true;
                busy_hi = a + static_cast<int64_t>(kBeats);
                ready_cycle = a + static_cast<int64_t>(kBeats) + 1;
            }

            u.sample();
            u.advance();

            // The operand vectors are needed through the add rank's DRAIN cycle
            // and not one cycle longer; the poison on the next cycle proves it.
            if (accepted && c >= busy_hi) {
                holding = false;
            }
        }

        // A walk accepted near the end of the run has beats scheduled past the
        // last simulated cycle; they are not evidence of anything, so they are
        // not expected.
        std::vector<Push> in_window;
        for (const Push& p : expected) {
            if (p.cycle < cycles) {
                in_window.push_back(p);
            }
        }
        expected.swap(in_window);
    }
};

// Compares an observed push stream against the expected one, cycle for cycle.
void compare(const std::vector<Push>& got, const std::vector<Push>& want,
             const std::string& label) {
    AGEN_CHECK(got.size() == want.size(),
               label << ": observed " << got.size() << " pushes, expected "
                     << want.size());
    const size_t n = got.size() < want.size() ? got.size() : want.size();
    for (size_t i = 0; i < n; i++) {
        const Push& g = got[i];
        const Push& w = want[i];
        AGEN_CHECK(g.cycle == w.cycle,
                   label << ": push " << i << " landed on cycle " << g.cycle
                         << ", expected " << w.cycle);
        AGEN_CHECK(g.shared_face == w.shared_face,
                   label << ": push " << i << " @cycle " << g.cycle
                         << " went to the "
                         << (g.shared_face ? "shared" : "global")
                         << " face, expected the "
                         << (w.shared_face ? "shared" : "global") << " face");
        AGEN_CHECK(g.is_meta == w.is_meta,
                   label << ": push " << i << " @cycle " << g.cycle << " was a "
                         << (g.is_meta ? "meta" : "beat") << " record, expected a "
                         << (w.is_meta ? "meta" : "beat") << " record");
        if (g.is_meta) {
            AGEN_CHECK(g.meta == w.meta,
                       label << ": meta push " << i << " @cycle " << g.cycle
                             << " was " << hex(g.meta) << ", expected "
                             << hex(w.meta));
        } else {
            for (int k = 0; k < kBeatWords; k++) {
                AGEN_CHECK(g.beat[static_cast<size_t>(k)] ==
                               w.beat[static_cast<size_t>(k)],
                           label << ": beat push " << i << " @cycle " << g.cycle
                                 << " word " << k << " was "
                                 << hex(g.beat[static_cast<size_t>(k)])
                                 << ", expected "
                                 << hex(w.beat[static_cast<size_t>(k)]));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// THE ABUTTING CADENCE. `Model` above spaces its presentations by BEATS+1, so
// every walk it drives starts a cycle after the previous one's add rank has
// drained. The assembled SM is tighter than that: the state graph is back in
// AGEN_IDLE on the drain cycle, so a waiting operation is ACCEPTED there and
// every `op_*` pin moves to it while the previous operation's final beat and
// meta record are still being formed. This driver reproduces that abutment —
// one presentation every BEATS cycles, the previous operation dropped off the
// pins the instant the next one lands — which is the only spacing under which
// an add-rank read of a raw `op_*` pin can be told apart from a correct one.
void run_abutting(Unit& u, const std::vector<Op>& ops, int64_t cycles) {
    size_t next = 0;
    int64_t next_accept = 0;
    Op held;
    bool holding = false;
    for (int64_t c = 0; c < cycles; c++) {
        u.poison_op();
        if (next < ops.size() && c == next_accept) {
            held = ops[next];
            next++;
            holding = true;
            u.present_op(held);
            next_accept = c + static_cast<int64_t>(kBeats);
        } else if (holding) {
            u.hold_op(held);
        }
        u.present();
        u.sample();
        u.advance();
    }
}

// The push stream `run_abutting` owes for a program accepted at cycle
// i*BEATS: BEATS beats from accept+2, and the meta record riding the last one.
std::vector<Push> abutting_expected(const std::vector<Op>& ops, int64_t cycles) {
    std::vector<Push> want;
    for (size_t i = 0; i < ops.size(); i++) {
        const int64_t a = static_cast<int64_t>(i) * static_cast<int64_t>(kBeats);
        for (uint32_t k = 0; k < kBeats; k++) {
            Push p;
            p.cycle = a + 2 + static_cast<int64_t>(k);
            p.shared_face = ops[i].is_shared;
            p.beat = pack_beat(ops[i], k);
            want.push_back(p);
        }
        Push m;
        m.cycle = a + 1 + static_cast<int64_t>(kBeats);
        m.shared_face = ops[i].is_shared;
        m.is_meta = true;
        m.meta = pack_meta(ops[i]);
        want.push_back(m);
    }
    // A beat and the meta record share the final cycle; `sample()` records the
    // beat first, and the expectation is built in that same order per walk.
    std::vector<Push> in_window;
    for (const Push& p : want) {
        if (p.cycle < cycles) {
            in_window.push_back(p);
        }
    }
    std::stable_sort(in_window.begin(), in_window.end(),
                     [](const Push& a, const Push& b) { return a.cycle < b.cycle; });
    return in_window;
}

}  // namespace

// ---------------------------------------------------------------------------
// RESET
// ---------------------------------------------------------------------------
TEST_CASE("lsu_agen: reset leaves the unit idle with both faces silent",
          "[rtl][lsu_agen]") {
    Unit u;
    for (int i = 0; i < 8; i++) {
        u.poison_op();
        u.present();
        AGEN_CHECK(!u.busy(), "busy_q was set after reset with nothing presented");
        u.sample();
        u.advance();
    }
    AGEN_CHECK(u.pushes.empty(),
               "a face pushed with no operation presented: " << u.pushes.size()
                                                             << " pushes");
}

// ---------------------------------------------------------------------------
// THE WALK — the schedule, pinned as EQUALITIES. A unit that merely delayed the
// meta record, or emitted it with beat 0, passes a stream-order check and fails
// here.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_agen: one operation walks in BEATS beats with the meta last",
          "[rtl][lsu_agen]") {
    Unit u;
    Model m;
    m.program.push_back(make_op(1u));
    m.run(u, 16, "single walk");
    compare(u.pushes, m.expected, "single walk");

    // The schedule the model asserted, restated as the numbers a reader of the
    // header would check: four beats on consecutive cycles, meta with the last.
    AGEN_CHECK(u.pushes.size() == kBeats + 1u,
               "a single operation produced " << u.pushes.size()
                                              << " pushes, expected "
                                              << (kBeats + 1u));
    for (uint32_t k = 0; k < kBeats; k++) {
        AGEN_CHECK(!u.pushes[k].is_meta,
                   "push " << k << " was the meta record; the meta rides the "
                              "FINAL beat, not an earlier one");
        AGEN_CHECK(u.pushes[k].cycle == u.pushes[0].cycle + static_cast<int64_t>(k),
                   "beat " << k << " did not land on a consecutive cycle");
    }
    AGEN_CHECK(u.pushes[kBeats].is_meta, "the last push was not the meta record");
    AGEN_CHECK(u.pushes[kBeats].cycle == u.pushes[kBeats - 1].cycle,
               "the meta record did not share the FINAL beat's cycle — the "
               "consumer's unload invariant rests on exactly that");
}

TEST_CASE("lsu_agen: a negative immediate subtracts and the address wraps",
          "[rtl][lsu_agen]") {
    Unit u;
    Model m;
    Op op = make_op(2u);
    op.imm = 0xFFFFFFF0u;  // -16
    // A base that carries the sum past 2^32, so a unit that widened the adder
    // (or saturated) differs from the ISA's modular base+offset.
    op.base[0] = 0x00000008u;
    op.base[1] = 0xFFFFFFFFu;
    op.base[31] = 0x00000010u;
    m.program.push_back(op);
    m.run(u, 16, "negative immediate");
    compare(u.pushes, m.expected, "negative immediate");
}

TEST_CASE("lsu_agen: the store half is passed through for stores and loads alike",
          "[rtl][lsu_agen]") {
    // The unit does not interpret `op_is_store_q` in the datapath — it copies
    // `op_stdata_q` into every beat record either way, and the consumer decides
    // whether the half means anything. A unit that zeroed or gated the half on
    // a load fails on the second operation here.
    Unit u;
    Model m;
    Op st = make_op(3u);
    st.is_store = true;
    Op ld = make_op(4u);
    ld.is_store = false;
    m.program.push_back(st);
    m.program.push_back(ld);
    m.run(u, 24, "store half passthrough");
    compare(u.pushes, m.expected, "store half passthrough");
}

// ---------------------------------------------------------------------------
// ROUTING (spec §2.4 pipeline routing)
// ---------------------------------------------------------------------------
TEST_CASE("lsu_agen: is_shared routes the whole operation to the shared face",
          "[rtl][lsu_agen]") {
    Unit u;
    Model m;
    Op sh = make_op(5u);
    sh.is_shared = true;
    m.program.push_back(sh);
    m.run(u, 12, "shared route");
    compare(u.pushes, m.expected, "shared route");
    for (const Push& p : u.pushes) {
        AGEN_CHECK(p.shared_face,
                   "a shared operation pushed on the GLOBAL face @cycle "
                       << p.cycle);
    }
}

TEST_CASE("lsu_agen: global and shared operations interleave on their own faces",
          "[rtl][lsu_agen]") {
    Unit u;
    Model m;
    for (uint32_t i = 0; i < 6u; i++) {
        Op op = make_op(10u + i);
        op.is_shared = (i % 2u) == 1u;
        m.program.push_back(op);
    }
    m.run(u, 48, "interleaved faces");
    compare(u.pushes, m.expected, "interleaved faces");
}

// ---------------------------------------------------------------------------
// THE ENTRY GATE
// ---------------------------------------------------------------------------
TEST_CASE("lsu_agen: an operation waits, without pushing, while its face is full",
          "[rtl][lsu_agen]") {
    Unit u;
    Model m;
    // The global face is full for the first 7 cycles; the operation is
    // presented at cycle 0 and must not start until cycle 7.
    m.g_free.assign(7, false);
    m.g_free.push_back(true);
    m.program.push_back(make_op(6u));
    m.run(u, 24, "deferred walk");
    compare(u.pushes, m.expected, "deferred walk");
    AGEN_CHECK(!u.pushes.empty(), "the deferred operation never walked");
    AGEN_CHECK(u.pushes[0].cycle == 9,
               "the first beat landed on cycle " << u.pushes[0].cycle
                                                 << ", expected 9 (accept at 7, "
                                                    "select at 7, add at 8, push "
                                                    "visible at 9)");
}

TEST_CASE("lsu_agen: the two faces gate independently", "[rtl][lsu_agen]") {
    // A GLOBAL operation with the SHARED face full must not be held: a unit
    // that gated on the wrong face (or on both) stalls forever here.
    Unit u;
    Model m;
    m.s_free.assign(1, false);
    m.program.push_back(make_op(7u));
    m.run(u, 16, "global op, shared face full");
    compare(u.pushes, m.expected, "global op, shared face full");
    AGEN_CHECK(u.pushes.size() == kBeats + 1u,
               "a global operation was held by the SHARED face's occupancy");

    // And the mirror image.
    Unit v;
    Model n;
    n.g_free.assign(1, false);
    Op sh = make_op(8u);
    sh.is_shared = true;
    n.program.push_back(sh);
    n.run(v, 16, "shared op, global face full");
    compare(v.pushes, n.expected, "shared op, global face full");
    AGEN_CHECK(v.pushes.size() == kBeats + 1u,
               "a shared operation was held by the GLOBAL face's occupancy");
}

TEST_CASE("lsu_agen: a face that frees mid-wait starts the walk that cycle",
          "[rtl][lsu_agen]") {
    Unit u;
    Model m;
    // Free flickers: low, low, high for one cycle, low again. The walk must
    // start on the single free cycle and run to completion regardless of what
    // the gate does afterwards — the gate is checked once, before the walk.
    m.g_free = {false, false, true, false, false, false, false, false, false,
                false, false, false};
    m.program.push_back(make_op(9u));
    m.run(u, 20, "single free cycle");
    compare(u.pushes, m.expected, "single free cycle");
    AGEN_CHECK(u.pushes.size() == kBeats + 1u,
               "the walk did not complete after the gate closed behind it");
}

// ---------------------------------------------------------------------------
// CADENCE
// ---------------------------------------------------------------------------
TEST_CASE("lsu_agen: back-to-back operations run at the BEATS+1-cycle cadence",
          "[rtl][lsu_agen]") {
    constexpr uint32_t kOps = 8u;
    Unit u;
    Model m;
    for (uint32_t i = 0; i < kOps; i++) {
        m.program.push_back(make_op(20u + i));
    }
    m.run(u, 64, "back to back");
    compare(u.pushes, m.expected, "back to back");

    // The accept cadence is BEATS+1 and it is pinned as an equality: the first
    // beat push of operation i+1 lands exactly BEATS+1 cycles after operation
    // i's. Beat THROUGHPUT inside a walk is still one per cycle — what the
    // select→add rank buys is a one-cycle bubble BETWEEN walks, and a unit that
    // kept the old BEATS cadence (or lost a second cycle) fails here.
    std::vector<int64_t> firsts;
    for (size_t i = 0; i < u.pushes.size(); i++) {
        if (!u.pushes[i].is_meta &&
            (i == 0 || u.pushes[i].cycle != u.pushes[i - 1].cycle + 1)) {
            firsts.push_back(u.pushes[i].cycle);
        }
    }
    AGEN_CHECK(firsts.size() == kOps,
               "the run produced " << firsts.size()
                                   << " walk starts, expected " << kOps);
    for (size_t i = 1; i < firsts.size(); i++) {
        AGEN_CHECK(firsts[i] - firsts[i - 1] ==
                       static_cast<int64_t>(kBeats) + 1,
                   "walk " << i << " started " << (firsts[i] - firsts[i - 1])
                           << " cycles after walk " << (i - 1)
                           << ", expected the BEATS+1 accept cadence "
                           << (kBeats + 1u));
    }
    // The span the cadence implies, restated as the single number a reader
    // checks: N walks at BEATS+1 apart, the first push two cycles after the
    // first accept and the last BEATS+1 cycles after the last.
    const int64_t first = u.pushes.front().cycle;
    const int64_t last = u.pushes.back().cycle;
    AGEN_CHECK(last - first == static_cast<int64_t>(kOps * (kBeats + 1u)) - 2,
               "eight operations spanned " << (last - first)
                                           << " cycles between the first and "
                                              "last push, expected "
                                           << (kOps * (kBeats + 1u) - 2));
}

// ---------------------------------------------------------------------------
// ABUTTING WALKS — the add rank must read the operation it is ADDING, never the
// successor already sitting on the pins
// ---------------------------------------------------------------------------
// Each case below abuts two or more walks at the BEATS cadence and makes every
// op-scoped field differ between neighbours. A unit that reads a raw `op_*` pin
// from its add rank tags the FIRST operation with the SECOND's field, and the
// counterfactual is concrete: the meta record's warp is what §5.2's
// entry-retire pulse names, so a mis-tag there decrements a warp that never
// issued the store and leaks the one that did, wedging §4.3's LSU-outstanding
// gate on both.

TEST_CASE("lsu_agen: an abutting successor does not retag the meta record's warp",
          "[rtl][lsu_agen]") {
    // The minimal shape of the full-SM defect: two warps, one full-warp store
    // each, walks abutting. Warp is the only field that differs, so the meta
    // record is the single thing under test.
    Op a = make_op(3u);
    a.warp = 1u;
    a.is_store = true;
    a.is_shared = false;
    Op b = a;
    b.warp = 0u;

    Unit u;
    const std::vector<Op> ops = {a, b};
    run_abutting(u, ops, 16);
    compare(u.pushes, abutting_expected(ops, 16), "abutting warps");

    // Stated again as the field itself, so a failure names the defect rather
    // than a record mismatch: the first meta record must carry warp 1.
    std::vector<uint64_t> metas;
    for (const Push& p : u.pushes) {
        if (p.is_meta) {
            metas.push_back((p.meta >> 41) & 0x7u);
        }
    }
    AGEN_CHECK(metas.size() == 2u,
               "expected one meta record per operation, saw " << metas.size());
    if (metas.size() == 2u) {
        AGEN_CHECK(metas[0] == 1u,
                   "the FIRST operation's meta record carried warp " << metas[0]
                       << ", expected 1 — the successor accepted on the drain "
                          "cycle retagged it");
        AGEN_CHECK(metas[1] == 0u,
                   "the SECOND operation's meta record carried warp " << metas[1]
                       << ", expected 0");
    }
}

TEST_CASE("lsu_agen: an abutting successor does not retag a walk's immediate",
          "[rtl][lsu_agen]") {
    // The address half of the same hazard. The add rank computes base+imm one
    // cycle after the select, so the FINAL beat's add lands on the drain cycle
    // — the cycle the successor's immediate reaches the pin.
    Op a = make_op(5u);
    a.imm = 0x00000040u;
    Op b = make_op(6u);
    b.imm = 0x7FFF0000u;
    b.warp = (a.warp + 1u) & 0x7u;

    Unit u;
    const std::vector<Op> ops = {a, b};
    run_abutting(u, ops, 16);
    compare(u.pushes, abutting_expected(ops, 16), "abutting immediates");
}

TEST_CASE("lsu_agen: an abutting successor does not steer a walk's final beat to "
          "the other face", "[rtl][lsu_agen]") {
    // The routing half. `*_push_q` is qualified by the operation's face one
    // cycle after the select, so a global walk abutted by a shared successor
    // would push its last beat and its meta record onto the SHARED face.
    Op a = make_op(9u);
    a.is_shared = false;
    a.warp = 2u;
    Op b = make_op(10u);
    b.is_shared = true;
    b.warp = 5u;

    Unit u;
    const std::vector<Op> ops = {a, b};
    run_abutting(u, ops, 16);
    compare(u.pushes, abutting_expected(ops, 16), "abutting faces");

    // The global face must carry BEATS beats plus one meta record, all of them
    // the first operation's — a last beat that defected to the shared face
    // shows up here as a short global stream.
    int g_beats = 0;
    int g_metas = 0;
    for (const Push& p : u.pushes) {
        if (!p.shared_face) {
            if (p.is_meta) {
                g_metas++;
            } else {
                g_beats++;
            }
        }
    }
    AGEN_CHECK(g_beats == static_cast<int>(kBeats),
               "the global face carried " << g_beats << " beats, expected "
                                          << kBeats);
    AGEN_CHECK(g_metas == 1, "the global face carried " << g_metas
                                 << " meta records, expected 1");
}

TEST_CASE("lsu_agen: a run of abutting walks keeps every operation's fields",
          "[rtl][lsu_agen]") {
    // The store/load mix, eight walks deep and every neighbour differing in
    // warp, direction, face, immediate and mask at once — the general form of
    // the three cases above.
    std::vector<Op> ops;
    for (uint32_t i = 0; i < 8u; i++) {
        Op op = make_op(40u + i);
        op.warp = (i * 3u + 1u) & 0x7u;
        op.is_store = (i % 2u) == 0u;
        op.is_shared = (i % 3u) == 0u;
        op.imm = 0x100u * (i + 1u);
        ops.push_back(op);
    }

    Unit u;
    run_abutting(u, ops, 64);
    compare(u.pushes, abutting_expected(ops, 64), "abutting run");
}

// ---------------------------------------------------------------------------
// RANDOMIZED SWEEP
// ---------------------------------------------------------------------------
TEST_CASE("lsu_agen: randomized operations against randomized gating",
          "[rtl][lsu_agen]") {
    for (uint32_t seed = 1; seed <= 6u; seed++) {
        std::mt19937 rng(seed * 7919u);
        Unit u;
        Model m;
        for (uint32_t i = 0; i < 12u; i++) {
            Op op = make_op(seed * 100u + i);
            op.is_shared = (rng() % 3u) == 0u;
            op.is_store = (rng() % 2u) == 0u;
            op.imm = rng();
            for (uint32_t l = 0; l < kLanes; l++) {
                op.base[l] = rng();
                op.stdata[l] = rng();
            }
            m.program.push_back(op);
        }
        m.g_free.clear();
        m.s_free.clear();
        for (int i = 0; i < 200; i++) {
            m.g_free.push_back((rng() % 4u) != 0u);
            m.s_free.push_back((rng() % 4u) != 0u);
        }
        m.run(u, 200, "random sweep seed " + std::to_string(seed));
        compare(u.pushes, m.expected, "random sweep seed " + std::to_string(seed));
    }
}

