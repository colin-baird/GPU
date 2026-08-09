// tb_lsu_addr_fifo — SMOKE coverage for rtl/core/lsu_addr_fifo.sv, the
// beat-shaped load/store decoupling FIFO (spec §5.1), plus the COMPOSED pair
// `lsu_agen -> lsu_addr_fifo` wired together in the harness. Both units are in
// their exploration window (rtl/CLAUDE.md § Test-authoring timing), so this is
// the mechanical smoke gate rather than a directed L1 suite; SVA, mutation arms
// and L2/L3 are authored once the microarchitecture settles.
//
// WHAT THIS TB DOES NOT RESTATE. The unit is a `fifo_ram` and a `fifo_reg` side
// by side, and the generic queue contract they share — push-to-head and
// pop-to-next-head latency, the occupancy-1 corners, simultaneous push and pop,
// a full-depth fill and drain, `full_q` / `size_q` / `pushes_q` accounting — is
// proven against those modules directly by `tb/fifo_ram/` and `tb/fifo_reg/`
// through the shared `tb/fifo_common/` scenarios. What follows is only what
// this unit ADDS on top of the two queues it contains:
//
//   - THE META-LAST INVARIANT. `mh_valid_q` implies its entry's BEATS beat
//     records are already resident, ahead of any later entry's, so the consumer
//     may pop BEATS beats unconditionally. This is the property the coalescer's
//     unload is built on and the only one no sub-module can check.
//   - THE ENTRY ACCOUNTING. `entry_count_q` counts from an entry's FIRST beat
//     push to its META pop, and `entry_free_q` is that count against ENTRIES,
//     registered so it is exact on the cycle the producer reads it. The
//     off-by-one this exists to avoid is a producer that accepts its next
//     operation on the same cycle its previous meta lands — which is exactly
//     the composed pair's steady state, so the pair section below is where the
//     accounting is really tested.
//   - THE META FIELD UNPACKING against `lsu_agen`'s packing.
//
// THE REFERENCE is a deque of entries, each {BEATS beat records, meta record},
// written from the two module headers and spec §5.1 — never from observed DUT
// behavior. Two clauses cover the heads: a push accepted on cycle T is visible
// at the head from T+1, and a pop on cycle T retires the head from T+1 with the
// next entry visible immediately at any occupancy >= 2.
#include "catch.hpp"

#include "Vlsu_addr_fifo.h"
#include "Vlsu_agen.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <deque>
#include <random>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Geometry, restated from the shipped defaults: LANES 32, BEAT_LANES 8,
// WORD_W 32, WARP_W 3, DEST_W 5, ENTRIES 4. Hence BEATS 4, a 512-bit beat
// record (16 Verilator words), a 44-bit meta record, and a beat queue
// ENTRIES*BEATS = 16 rows deep.
// ---------------------------------------------------------------------------
constexpr uint32_t kLanes = 32;
constexpr uint32_t kBeatLanes = 8;
constexpr uint32_t kBeats = kLanes / kBeatLanes;
constexpr uint32_t kEntries = 4;
constexpr int kBeatWords = 16;

using BeatRec = std::array<uint32_t, kBeatWords>;

#define FIFO_CHECK(cond, msg)            \
    do {                                 \
        const bool fifo_ok = (cond);     \
        if (!fifo_ok) {                  \
            FAIL(msg);                   \
        }                                \
        REQUIRE(fifo_ok);                \
    } while (0)

std::string hex(uint64_t v) {
    static const char* kDigits = "0123456789abcdef";
    std::string s = "0x";
    for (int i = 15; i >= 0; i--) {
        s += kDigits[(v >> (i * 4)) & 0xFu];
    }
    return s;
}

// The meta record's fields, per lsu_agen's packing table.
struct Meta {
    uint32_t mask = 0;
    bool is_signed = false;
    uint32_t size = 0;
    bool is_store = false;
    uint32_t dest = 0;
    uint32_t warp = 0;

    uint64_t packed() const {
        uint64_t m = static_cast<uint64_t>(mask);
        m |= static_cast<uint64_t>(is_signed ? 1u : 0u) << 32;
        m |= static_cast<uint64_t>(size & 0x3u) << 33;
        m |= static_cast<uint64_t>(is_store ? 1u : 0u) << 35;
        m |= static_cast<uint64_t>(dest & 0x1Fu) << 36;
        m |= static_cast<uint64_t>(warp & 0x7u) << 41;
        return m;
    }
};

Meta make_meta(uint32_t seed) {
    Meta m;
    m.mask = (seed * 0x9E3779B9u) | 1u;
    m.is_signed = ((seed >> 1) & 1u) != 0u;
    m.size = seed % 3u;
    m.is_store = ((seed >> 2) & 1u) != 0u;
    m.dest = (seed * 5u) % 32u;
    m.warp = seed % 8u;
    return m;
}

BeatRec make_beat(uint32_t tag) {
    BeatRec r{};
    for (int i = 0; i < kBeatWords; i++) {
        r[static_cast<size_t>(i)] = (tag * 0x01000193u) ^
                                    (static_cast<uint32_t>(i) * 0x11111111u) ^
                                    (tag << 13) ^ static_cast<uint32_t>(i + 1);
    }
    return r;
}

// ---------------------------------------------------------------------------
// The harness for the FIFO alone. present() settles the cycle with the clock
// low; advance() takes the edge and applies the same transition to the
// reference queues.
// ---------------------------------------------------------------------------
class Fifo {
public:
    Vlsu_addr_fifo dut;
    int64_t cycle = 0;
    // The two reference queues, and the outstanding-entry count in the unit's
    // own accounting terms (first beat push .. meta pop).
    std::deque<BeatRec> beats;
    std::deque<uint64_t> metas;
    bool in_entry = false;
    uint32_t entries = 0;
    bool free_expect = true;

    Fifo() {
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
        cycle = 0;
    }

    void idle_inputs() {
        dut.beat_push_q = 0;
        dut.meta_push_q = 0;
        dut.bh_pop = 0;
        dut.mh_pop = 0;
        for (int i = 0; i < kBeatWords; i++) {
            dut.beat_data_q[i] = 0xDEADBEEFu;
        }
        dut.meta_data_q = 0xDEADBEEFDEULL;
    }

    void drive_beat(const BeatRec& b) {
        dut.beat_push_q = 1;
        for (int i = 0; i < kBeatWords; i++) {
            dut.beat_data_q[i] = b[static_cast<size_t>(i)];
        }
    }

    void drive_meta(uint64_t m) {
        dut.meta_push_q = 1;
        dut.meta_data_q = m;
    }

    void present() {
        dut.clk = 0;
        dut.eval();
    }

    void advance() {
        const bool bpush = dut.beat_push_q != 0;
        const bool mpush = dut.meta_push_q != 0;
        const bool bpop = dut.bh_pop != 0;
        const bool mpop = dut.mh_pop != 0;
        BeatRec b{};
        for (int i = 0; i < kBeatWords; i++) {
            b[static_cast<size_t>(i)] = dut.beat_data_q[i];
        }
        const uint64_t m = dut.meta_data_q;
        const bool entry_start = bpush && !in_entry;

        dut.clk = 1;
        dut.eval();
        cycle++;

        if (dut.rst_n == 0) {
            beats.clear();
            metas.clear();
            in_entry = false;
            entries = 0;
            free_expect = true;
            return;
        }
        if (bpop) {
            beats.pop_front();
        }
        if (mpop) {
            metas.pop_front();
        }
        if (bpush) {
            beats.push_back(b);
        }
        if (mpush) {
            metas.push_back(m);
        }
        if (mpush) {
            in_entry = false;
        } else if (bpush) {
            in_entry = true;
        }
        if (entry_start) {
            entries++;
        }
        if (mpop) {
            entries--;
        }
        free_expect = entries != kEntries;
    }

    BeatRec head_beat() {
        BeatRec b{};
        for (int i = 0; i < kBeatWords; i++) {
            b[static_cast<size_t>(i)] = dut.bh_data_q[i];
        }
        return b;
    }

    uint64_t head_meta_packed() const {
        uint64_t m = static_cast<uint64_t>(dut.mh_mask_q);
        m |= static_cast<uint64_t>(dut.mh_signed_q ? 1u : 0u) << 32;
        m |= static_cast<uint64_t>(dut.mh_size_q & 0x3u) << 33;
        m |= static_cast<uint64_t>(dut.mh_is_store_q ? 1u : 0u) << 35;
        m |= static_cast<uint64_t>(dut.mh_dest_q & 0x1Fu) << 36;
        m |= static_cast<uint64_t>(dut.mh_warp_q & 0x7u) << 41;
        return m;
    }
};

// The per-cycle predicate: both heads ARE their reference queues' fronts, and
// the occupancy ports are the reference accounting. Called after present().
void check_state(Fifo& f, const std::string& label) {
    FIFO_CHECK(f.dut.bh_valid_q != 0 ? !f.beats.empty() : f.beats.empty(),
               label << " @cycle " << f.cycle << ": bh_valid_q was "
                     << (f.dut.bh_valid_q != 0) << ", want " << !f.beats.empty());
    if (!f.beats.empty() && f.dut.bh_valid_q != 0) {
        const BeatRec got = f.head_beat();
        const BeatRec& want = f.beats.front();
        for (int i = 0; i < kBeatWords; i++) {
            FIFO_CHECK(got[static_cast<size_t>(i)] == want[static_cast<size_t>(i)],
                       label << " @cycle " << f.cycle << ": bh_data_q word " << i
                             << " was " << hex(got[static_cast<size_t>(i)])
                             << ", want " << hex(want[static_cast<size_t>(i)]));
        }
    }
    FIFO_CHECK(f.dut.mh_valid_q != 0 ? !f.metas.empty() : f.metas.empty(),
               label << " @cycle " << f.cycle << ": mh_valid_q was "
                     << (f.dut.mh_valid_q != 0) << ", want " << !f.metas.empty());
    if (!f.metas.empty() && f.dut.mh_valid_q != 0) {
        FIFO_CHECK(f.head_meta_packed() == f.metas.front(),
                   label << " @cycle " << f.cycle << ": the meta head unpacked to "
                         << hex(f.head_meta_packed()) << ", want "
                         << hex(f.metas.front()));
    }
    FIFO_CHECK(f.dut.entry_count_q == f.entries,
               label << " @cycle " << f.cycle << ": entry_count_q was "
                     << static_cast<unsigned>(f.dut.entry_count_q) << ", want "
                     << f.entries);
    FIFO_CHECK((f.dut.entry_free_q != 0) == f.free_expect,
               label << " @cycle " << f.cycle << ": entry_free_q was "
                     << (f.dut.entry_free_q != 0) << ", want " << f.free_expect);
}

// One cycle with whatever the caller has driven, checked before the edge.
void step(Fifo& f, const std::string& label) {
    f.present();
    check_state(f, label);
    f.advance();
}

// One idle cycle.
void idle(Fifo& f, const std::string& label) {
    f.idle_inputs();
    step(f, label);
}

// Pushes one whole entry: BEATS beat records on consecutive cycles, the meta
// sharing the LAST beat's cycle. `pops` optionally runs alongside.
void push_entry(Fifo& f, uint32_t tag, const Meta& meta, const std::string& label) {
    for (uint32_t k = 0; k < kBeats; k++) {
        f.idle_inputs();
        f.drive_beat(make_beat(tag * 16u + k));
        if (k == kBeats - 1u) {
            f.drive_meta(meta.packed());
        }
        step(f, label);
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// RESET
// ---------------------------------------------------------------------------
TEST_CASE("lsu_addr_fifo: reset leaves both queues empty and an entry free",
          "[rtl][lsu_addr_fifo]") {
    Fifo f;
    for (int i = 0; i < 8; i++) {
        idle(f, "post-reset idle");
    }
    FIFO_CHECK(f.dut.entry_free_q != 0, "entry_free_q was low on an empty FIFO");
    FIFO_CHECK(f.dut.entry_count_q == 0, "entry_count_q was non-zero after reset");
    FIFO_CHECK(f.dut.bh_valid_q == 0 && f.dut.mh_valid_q == 0,
               "a head was valid after reset");
}

TEST_CASE("lsu_addr_fifo: reset clears a loaded FIFO and the accounting with it",
          "[rtl][lsu_addr_fifo]") {
    Fifo f;
    push_entry(f, 1u, make_meta(1u), "pre-reset entry");
    idle(f, "pre-reset entry settled");
    FIFO_CHECK(f.dut.mh_valid_q != 0, "the pre-reset entry never reached the head");

    f.dut.rst_n = 0;
    for (int i = 0; i < 3; i++) {
        f.idle_inputs();
        f.drive_beat(make_beat(0xF00u + static_cast<uint32_t>(i)));
        f.present();
        f.advance();
    }
    f.idle_inputs();
    f.dut.rst_n = 1;

    for (int i = 0; i < 4; i++) {
        idle(f, "after reset release");
    }
    // Still usable, and the entry accounting restarts from zero.
    push_entry(f, 2u, make_meta(2u), "entry after a reset pulse");
    idle(f, "entry after a reset pulse settled");
    FIFO_CHECK(f.dut.mh_valid_q != 0, "the FIFO did not recover from reset");
    FIFO_CHECK(f.dut.entry_count_q == 1,
               "entry_count_q was " << static_cast<unsigned>(f.dut.entry_count_q)
                                    << " after one post-reset entry");
}

// ---------------------------------------------------------------------------
// THE META-LAST INVARIANT — the property the whole shape exists for.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_addr_fifo: a visible meta head implies its BEATS beats are queued",
          "[rtl][lsu_addr_fifo]") {
    Fifo f;
    // Two entries pushed back to back. The moment the FIRST meta becomes
    // visible, the consumer pops BEATS beats with NO valid check — exactly what
    // the coalescer's unload does — and every one must be the right beat of the
    // right entry, in order, with no bubble.
    push_entry(f, 3u, make_meta(3u), "entry A");
    push_entry(f, 4u, make_meta(4u), "entry B");

    // Find the cycle the first meta head appears.
    f.idle_inputs();
    f.present();
    FIFO_CHECK(f.dut.mh_valid_q != 0,
               "the meta head was not visible the cycle after its push");

    for (uint32_t k = 0; k < kBeats; k++) {
        const BeatRec want = make_beat(3u * 16u + k);
        FIFO_CHECK(f.dut.bh_valid_q != 0,
                   "beat " << k
                           << " of the entry whose meta is visible was NOT "
                              "queued — the meta-last invariant is broken");
        const BeatRec got = f.head_beat();
        for (int i = 0; i < kBeatWords; i++) {
            FIFO_CHECK(got[static_cast<size_t>(i)] == want[static_cast<size_t>(i)],
                       "unconditional unload: beat " << k << " word " << i
                                                     << " was "
                                                     << hex(got[static_cast<size_t>(i)])
                                                     << ", want "
                                                     << hex(want[static_cast<size_t>(i)]));
        }
        f.dut.bh_pop = 1;
        f.advance();
        f.idle_inputs();
        f.present();
    }

    // The next entry's beats follow immediately; nothing of entry A is left and
    // nothing of entry B was consumed early.
    FIFO_CHECK(f.dut.bh_valid_q != 0, "entry B's beats were not queued behind A's");
    const BeatRec got = f.head_beat();
    const BeatRec want = make_beat(4u * 16u + 0u);
    for (int i = 0; i < kBeatWords; i++) {
        FIFO_CHECK(got[static_cast<size_t>(i)] == want[static_cast<size_t>(i)],
                   "after A's four beats the head was not B's beat 0 at word " << i);
    }
}

TEST_CASE("lsu_addr_fifo: the meta head is not visible before its entry's last beat",
          "[rtl][lsu_addr_fifo]") {
    Fifo f;
    const Meta meta = make_meta(5u);
    for (uint32_t k = 0; k < kBeats; k++) {
        f.idle_inputs();
        f.drive_beat(make_beat(5u * 16u + k));
        if (k == kBeats - 1u) {
            f.drive_meta(meta.packed());
        }
        f.present();
        // Before the final beat's push cycle closes, no meta may be visible:
        // the beats are still arriving.
        FIFO_CHECK(f.dut.mh_valid_q == 0,
                   "a meta head was visible during beat " << k
                        << " — its entry's beats are not all queued yet");
        check_state(f, "meta not early");
        f.advance();
    }
    f.idle_inputs();
    f.present();
    FIFO_CHECK(f.dut.mh_valid_q != 0,
               "the meta head did not appear the cycle after the final beat");
}

// ---------------------------------------------------------------------------
// THE META FIELD UNPACKING (lsu_agen's packing table)
// ---------------------------------------------------------------------------
TEST_CASE("lsu_addr_fifo: the meta head unpacks every field at its own position",
          "[rtl][lsu_addr_fifo]") {
    Fifo f;
    // One-hot-ish records: each pushes a single field to its extreme, so a
    // field read from a neighbour's bits shows up as the wrong value rather
    // than as a coincidence.
    std::vector<Meta> probes;
    Meta m0;
    m0.mask = 0xFFFFFFFFu;
    probes.push_back(m0);
    Meta m1;
    m1.mask = 0x00000001u;
    m1.is_signed = true;
    probes.push_back(m1);
    Meta m2;
    m2.size = 3u;
    probes.push_back(m2);
    Meta m3;
    m3.is_store = true;
    m3.dest = 31u;
    m3.warp = 7u;
    probes.push_back(m3);

    for (size_t i = 0; i < probes.size(); i++) {
        push_entry(f, 6u + static_cast<uint32_t>(i), probes[i], "field probe");
        f.idle_inputs();
        f.present();
        const Meta& p = probes[i];
        FIFO_CHECK(f.dut.mh_mask_q == p.mask,
                   "mh_mask_q was " << hex(f.dut.mh_mask_q) << ", want "
                                    << hex(p.mask));
        FIFO_CHECK((f.dut.mh_signed_q != 0) == p.is_signed, "mh_signed_q mismatch");
        FIFO_CHECK(f.dut.mh_size_q == p.size,
                   "mh_size_q was " << static_cast<unsigned>(f.dut.mh_size_q));
        FIFO_CHECK((f.dut.mh_is_store_q != 0) == p.is_store, "mh_is_store_q mismatch");
        FIFO_CHECK(f.dut.mh_dest_q == p.dest,
                   "mh_dest_q was " << static_cast<unsigned>(f.dut.mh_dest_q));
        FIFO_CHECK(f.dut.mh_warp_q == p.warp,
                   "mh_warp_q was " << static_cast<unsigned>(f.dut.mh_warp_q));
        // Retire it so the next probe is the head.
        f.dut.mh_pop = 1;
        f.advance();
        for (uint32_t k = 0; k < kBeats; k++) {
            f.idle_inputs();
            f.dut.bh_pop = 1;
            step(f, "field probe drain");
        }
    }
}

// ---------------------------------------------------------------------------
// ENTRY ACCOUNTING AND THE GATE
// ---------------------------------------------------------------------------
TEST_CASE("lsu_addr_fifo: the count rises on an entry's FIRST beat, not its meta",
          "[rtl][lsu_addr_fifo]") {
    Fifo f;
    f.idle_inputs();
    f.drive_beat(make_beat(0x20u));
    f.present();
    FIFO_CHECK(f.dut.entry_count_q == 0, "the count moved during the push cycle");
    f.advance();
    f.idle_inputs();
    f.present();
    FIFO_CHECK(f.dut.entry_count_q == 1,
               "entry_count_q was " << static_cast<unsigned>(f.dut.entry_count_q)
                                    << " one cycle after an entry's first beat; "
                                       "counting on the META instead would make "
                                       "the producer's gate one entry too "
                                       "generous");
    // The remaining beats and the meta do not move it again.
    for (uint32_t k = 1; k < kBeats; k++) {
        f.idle_inputs();
        f.drive_beat(make_beat(0x20u + k));
        if (k == kBeats - 1u) {
            f.drive_meta(make_meta(9u).packed());
        }
        step(f, "count holds across the walk");
    }
    idle(f, "count after the walk");
    FIFO_CHECK(f.dut.entry_count_q == 1,
               "the count moved again within one entry");
}

TEST_CASE("lsu_addr_fifo: the gate closes at ENTRIES and reopens on a meta pop",
          "[rtl][lsu_addr_fifo]") {
    Fifo f;
    for (uint32_t e = 0; e < kEntries; e++) {
        push_entry(f, 0x30u + e, make_meta(0x30u + e), "fill to depth");
    }
    idle(f, "filled to depth");
    FIFO_CHECK(f.dut.entry_free_q == 0,
               "entry_free_q was still high with ENTRIES entries outstanding");
    FIFO_CHECK(f.dut.entry_count_q == kEntries,
               "entry_count_q was " << static_cast<unsigned>(f.dut.entry_count_q)
                                    << " at depth");
    for (int i = 0; i < 4; i++) {
        idle(f, "gate stays shut");
        FIFO_CHECK(f.dut.entry_free_q == 0, "the gate reopened with nothing popped");
    }

    // Pop the head entry: its beats, then its meta. Only the META reopens the
    // gate — the beats are freed early by design and the slot is not reclaimed
    // until the entry is finished with.
    for (uint32_t k = 0; k < kBeats; k++) {
        f.idle_inputs();
        f.dut.bh_pop = 1;
        step(f, "unload the head entry");
        FIFO_CHECK(f.dut.entry_free_q == 0,
                   "popping BEATS freed a slot; only the meta pop may");
    }
    f.idle_inputs();
    f.dut.mh_pop = 1;
    step(f, "retire the head entry");
    f.idle_inputs();
    f.present();
    FIFO_CHECK(f.dut.entry_free_q != 0, "the meta pop did not reopen the gate");
    FIFO_CHECK(f.dut.entry_count_q == kEntries - 1u, "the count did not fall");
}

// ---------------------------------------------------------------------------
// RACES
// ---------------------------------------------------------------------------
TEST_CASE("lsu_addr_fifo: pushes and pops on the same cycle, on both queues",
          "[rtl][lsu_addr_fifo]") {
    Fifo f;
    push_entry(f, 0x40u, make_meta(0x40u), "seed entry");
    idle(f, "seed settled");

    // Beat push and beat pop together, repeatedly: the head advances by one
    // each cycle and the queue neither grows nor shrinks.
    for (uint32_t k = 0; k < kBeats; k++) {
        f.idle_inputs();
        f.drive_beat(make_beat(0x50u + k));
        if (k == kBeats - 1u) {
            f.drive_meta(make_meta(0x50u).packed());
        }
        f.dut.bh_pop = 1;
        step(f, "push and pop the beat queue");
    }
    // Meta push and meta pop on the same cycle.
    f.idle_inputs();
    f.dut.mh_pop = 1;
    step(f, "retire the first meta");
    for (uint32_t k = 0; k < kBeats; k++) {
        f.idle_inputs();
        f.drive_beat(make_beat(0x60u + k));
        if (k == kBeats - 1u) {
            f.drive_meta(make_meta(0x60u).packed());
            f.dut.mh_pop = 1;  // retires the SECOND entry as the third arrives
        }
        f.dut.bh_pop = 1;
        step(f, "simultaneous meta push and pop");
    }
    for (int i = 0; i < 4; i++) {
        idle(f, "after the races");
    }
}

// ---------------------------------------------------------------------------
// RANDOMIZED SWEEP
// ---------------------------------------------------------------------------
TEST_CASE("lsu_addr_fifo: randomized entry traffic against the reference queues",
          "[rtl][lsu_addr_fifo]") {
    for (uint32_t seed = 1; seed <= 6u; seed++) {
        std::mt19937 rng(seed * 104729u);
        Fifo f;
        uint32_t tag = 0;
        uint32_t beat_in_entry = 0;
        bool pushing = false;
        // Beats owed to the consumer per outstanding meta, so the "exactly
        // BEATS beat pops per meta pop" contract is honored.
        uint32_t beats_unpopped = 0;
        uint32_t metas_visible = 0;

        for (int c = 0; c < 400; c++) {
            f.idle_inputs();

            // Producer: start an entry only when the gate is open, then walk it
            // to completion — the producer contract, as lsu_agen honors it.
            if (!pushing && f.dut.entry_free_q != 0 && (rng() % 3u) != 0u) {
                pushing = true;
                beat_in_entry = 0;
                tag++;
            }
            if (pushing) {
                f.drive_beat(make_beat(tag * 16u + beat_in_entry));
                if (beat_in_entry == kBeats - 1u) {
                    f.drive_meta(make_meta(tag).packed());
                }
            }

            // Consumer: pop beats it is owed, and retire a meta once its whole
            // entry has been unloaded.
            const bool can_pop_beat = f.dut.bh_valid_q != 0 && beats_unpopped > 0;
            if (can_pop_beat && (rng() % 2u) == 0u) {
                f.dut.bh_pop = 1;
                beats_unpopped--;
                if (beats_unpopped % kBeats == 0u && f.dut.mh_valid_q != 0 &&
                    metas_visible > 0) {
                    f.dut.mh_pop = 1;
                    metas_visible--;
                }
            }

            step(f, "random sweep seed " + std::to_string(seed));

            // Account for what the edge just admitted.
            if (pushing) {
                if (beat_in_entry == kBeats - 1u) {
                    pushing = false;
                    beats_unpopped += kBeats;
                    metas_visible++;
                } else {
                    beat_in_entry++;
                }
            }
        }
    }
}

// ===========================================================================
// THE COMPOSED PAIR — lsu_agen driving lsu_addr_fifo
//
// The two units are wired in the harness rather than in an RTL wrapper: every
// signal crossing between them is REGISTERED on both sides (the push face
// forward, `entry_free_q` back), so copying flop outputs to flop inputs once
// per cycle, with the clock low, IS the wire.
//
// This is where the entry accounting is really under test. `lsu_agen` accepts
// its next operation on the SAME cycle its previous meta lands, so a FIFO that
// counted entries on the meta push would report a free slot that a walk has
// already claimed, and the fifth entry would overrun a four-entry queue.
// ===========================================================================
namespace {

struct PairOp {
    uint32_t warp = 0;
    uint32_t dest = 0;
    bool is_store = false;
    uint32_t size = 0;
    bool is_signed = false;
    uint32_t mask = 0;
    uint32_t imm = 0;
    std::array<uint32_t, kLanes> base{};
    std::array<uint32_t, kLanes> stdata{};

    uint64_t meta() const {
        Meta m;
        m.mask = mask;
        m.is_signed = is_signed;
        m.size = size;
        m.is_store = is_store;
        m.dest = dest;
        m.warp = warp;
        return m.packed();
    }

    BeatRec beat(uint32_t k) const {
        BeatRec r{};
        for (uint32_t j = 0; j < kBeatLanes; j++) {
            const uint32_t lane = k * kBeatLanes + j;
            r[j] = base[lane] + imm;
            r[kBeatLanes + j] = stdata[lane];
        }
        return r;
    }
};

class Pair {
public:
    Vlsu_agen agen;
    Vlsu_addr_fifo fifo;
    int64_t cycle = 0;

    Pair() {
        idle_agen();
        agen.g_entry_free_q = 1;
        agen.s_entry_free_q = 1;
        fifo.beat_push_q = 0;
        fifo.meta_push_q = 0;
        fifo.bh_pop = 0;
        fifo.mh_pop = 0;
        agen.rst_n = 0;
        fifo.rst_n = 0;
        for (int i = 0; i < 4; i++) {
            set_clk(0);
            set_clk(1);
        }
        agen.rst_n = 1;
        fifo.rst_n = 1;
        set_clk(0);
        cycle = 0;
    }

    void set_clk(int v) {
        agen.clk = static_cast<uint8_t>(v);
        fifo.clk = static_cast<uint8_t>(v);
        agen.eval();
        fifo.eval();
    }

    void idle_agen() {
        agen.op_valid_q = 0;
        agen.op_warp_q = 0x5;
        agen.op_dest_q = 0x15;
        agen.op_is_store_q = 1;
        agen.op_is_shared_q = 1;
        agen.op_size_q = 0x3;
        agen.op_signed_q = 1;
        agen.op_mask_q = 0xDEADBEEFu;
        agen.op_imm_q = 0xBAD0BAD0u;
        for (uint32_t l = 0; l < kLanes; l++) {
            agen.op_base_q[l] = 0xDEAD0000u + l;
            agen.op_stdata_q[l] = 0xBEEF0000u + l;
        }
    }

    void hold_op(const PairOp& op) {
        agen.op_warp_q = static_cast<uint8_t>(op.warp);
        agen.op_dest_q = static_cast<uint8_t>(op.dest);
        agen.op_is_store_q = op.is_store ? 1 : 0;
        agen.op_is_shared_q = 0;
        agen.op_size_q = static_cast<uint8_t>(op.size);
        agen.op_signed_q = op.is_signed ? 1 : 0;
        agen.op_mask_q = op.mask;
        agen.op_imm_q = op.imm;
        for (uint32_t l = 0; l < kLanes; l++) {
            agen.op_base_q[l] = op.base[l];
            agen.op_stdata_q[l] = op.stdata[l];
        }
    }

    // Settles the cycle with the clock low and the two units wired together.
    void present() {
        set_clk(0);
        fifo.beat_push_q = agen.g_beat_push_q;
        fifo.meta_push_q = agen.g_meta_push_q;
        for (int i = 0; i < kBeatWords; i++) {
            fifo.beat_data_q[i] = agen.g_beat_data_q[i];
        }
        fifo.meta_data_q = agen.g_meta_data_q;
        agen.g_entry_free_q = fifo.entry_free_q;
        // The shared face is TB-terminated: nothing consumes it, and no
        // operation in this section routes to it.
        agen.s_entry_free_q = 1;
        agen.eval();
        fifo.eval();
    }

    void advance() {
        set_clk(1);
        cycle++;
    }

    BeatRec head_beat() {
        BeatRec b{};
        for (int i = 0; i < kBeatWords; i++) {
            b[static_cast<size_t>(i)] = fifo.bh_data_q[i];
        }
        return b;
    }

    uint64_t head_meta() const {
        uint64_t m = static_cast<uint64_t>(fifo.mh_mask_q);
        m |= static_cast<uint64_t>(fifo.mh_signed_q ? 1u : 0u) << 32;
        m |= static_cast<uint64_t>(fifo.mh_size_q & 0x3u) << 33;
        m |= static_cast<uint64_t>(fifo.mh_is_store_q ? 1u : 0u) << 35;
        m |= static_cast<uint64_t>(fifo.mh_dest_q & 0x1Fu) << 36;
        m |= static_cast<uint64_t>(fifo.mh_warp_q & 0x7u) << 41;
        return m;
    }
};

PairOp make_pair_op(std::mt19937& rng, uint32_t seed) {
    PairOp op;
    op.warp = seed % 8u;
    op.dest = (seed * 3u) % 32u;
    op.is_store = (rng() % 2u) == 0u;
    op.size = rng() % 3u;
    op.is_signed = (rng() % 2u) == 0u;
    op.mask = rng() | 1u;
    op.imm = rng();
    for (uint32_t l = 0; l < kLanes; l++) {
        op.base[l] = rng();
        op.stdata[l] = rng();
    }
    return op;
}

}  // namespace

TEST_CASE("lsu_agen + lsu_addr_fifo: entries arrive intact and the queue never "
          "overruns", "[rtl][lsu_addr_fifo][lsu_agen]") {
    for (uint32_t seed = 1; seed <= 4u; seed++) {
        std::mt19937 rng(seed * 15485863u);
        Pair p;

        // The program, and what the consumer must see.
        std::vector<PairOp> program;
        for (uint32_t i = 0; i < 20u; i++) {
            program.push_back(make_pair_op(rng, seed * 50u + i));
        }

        // Producer state. `hold_age` is -1 while the AGEN is presentable, 0 on
        // the presentation cycle, and counts up while the operand fields must
        // stay held; the fields are released the cycle busy_q falls, and
        // poisoned on every cycle outside that window.
        size_t next_op = 0;
        int hold_age = -1;
        PairOp held;

        // Consumer state: which entry it is unloading and how far into it.
        size_t consume_idx = 0;
        uint32_t consumed_beats = 0;
        // Producer-side entry accounting, to catch a walk that lost a beat.
        size_t produced = 0;
        uint32_t pending_beats = 0;

        for (int64_t c = 0; c < 600; c++) {
            p.idle_agen();
            if (hold_age < 0) {
                if (next_op < program.size()) {
                    held = program[next_op];
                    next_op++;
                    p.hold_op(held);
                    p.agen.op_valid_q = 1;
                    hold_age = 0;
                }
            } else {
                p.hold_op(held);
            }

            p.fifo.bh_pop = 0;
            p.fifo.mh_pop = 0;
            p.present();

            const bool busy_now = p.agen.busy_q != 0;

            // The gate must never be overrun: this is the whole point of the
            // pair.
            FIFO_CHECK(p.fifo.entry_count_q <= kEntries,
                       "seed " << seed << " @cycle " << c
                               << ": entry_count_q reached "
                               << static_cast<unsigned>(p.fifo.entry_count_q)
                               << ", above the FIFO's " << kEntries << " entries");

            // Consumer: once a meta head is visible, unload BEATS beats and
            // then retire the meta — the coalescer's flow, with a random delay
            // so the producer meets real backpressure.
            const bool consuming = p.fifo.mh_valid_q != 0 &&
                                   consume_idx < program.size() &&
                                   (rng() % 3u) != 0u;
            if (consuming) {
                if (consumed_beats < kBeats) {
                    FIFO_CHECK(p.fifo.bh_valid_q != 0,
                               "seed " << seed << " @cycle " << c
                                       << ": a meta head was visible but beat "
                                       << consumed_beats
                                       << " of its entry was not queued — the "
                                          "meta-last invariant is broken");
                    const BeatRec got = p.head_beat();
                    const BeatRec want = program[consume_idx].beat(consumed_beats);
                    for (int i = 0; i < kBeatWords; i++) {
                        FIFO_CHECK(got[static_cast<size_t>(i)] ==
                                       want[static_cast<size_t>(i)],
                                   "seed " << seed << " @cycle " << c << ": entry "
                                           << consume_idx << " beat "
                                           << consumed_beats << " word " << i
                                           << " was "
                                           << hex(got[static_cast<size_t>(i)])
                                           << ", want "
                                           << hex(want[static_cast<size_t>(i)]));
                    }
                    p.fifo.bh_pop = 1;
                    consumed_beats++;
                } else {
                    FIFO_CHECK(p.head_meta() == program[consume_idx].meta(),
                               "seed " << seed << " @cycle " << c << ": entry "
                                       << consume_idx << " meta was "
                                       << hex(p.head_meta()) << ", want "
                                       << hex(program[consume_idx].meta()));
                    p.fifo.mh_pop = 1;
                    consumed_beats = 0;
                    consume_idx++;
                }
                p.agen.eval();
                p.fifo.eval();
            }

            const bool meta_pushed = p.agen.g_meta_push_q != 0;
            const bool beat_pushed = p.agen.g_beat_push_q != 0;

            p.advance();

            if (beat_pushed) {
                pending_beats++;
            }
            if (meta_pushed) {
                produced++;
                FIFO_CHECK(pending_beats == kBeats,
                           "seed " << seed << " @cycle " << c << ": entry "
                                   << produced << " completed with "
                                   << pending_beats << " beat pushes, expected "
                                   << kBeats);
                pending_beats = 0;
            }
            if (hold_age == 0) {
                hold_age = 1;
            } else if (hold_age > 0) {
                hold_age = busy_now ? hold_age + 1 : -1;
            }
        }

        FIFO_CHECK(consume_idx == program.size(),
                   "seed " << seed << ": " << consume_idx << " of "
                           << program.size()
                           << " entries made it through the pair — the run did "
                              "not drain");
    }
}
