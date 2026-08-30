// tb_l1_mshr — SMOKE coverage for rtl/core/l1_mshr.sv, the L1 data cache's
// miss-status holding registers (spec §5.3.1: allocation, same-line merging,
// dependent chains, the registered-file rule; §5.3.4: the per-id fill receipt
// and the copy-engine id range). The unit is standalone — no cache controller
// instantiates it — and its exploration window is open, so per rtl/CLAUDE.md
// § Test-authoring timing this is the mechanical smoke gate rather than a
// directed L1 suite: a randomized command sweep against a small self-contained
// reference model, plus directed cases for each lifecycle and each cycle-
// contract claim the module header pins. The adversarial ladder — SVA,
// mutation gates, lockstep against the timing model's `MSHRFile` — is authored
// once the unit settles.
//
// THERE IS NO DATA PLANE. The file holds no line and returns no line: the
// entry-read port publishes METADATA ONLY, and the transport face is a beat
// PRESENTATION carrying an id and a beat index and nothing else. Everything
// below that used to compare a fetched line compares a receipt bit instead —
// which is why the beat cases carry so much negative space: a receipt set one
// beat early is invisible to any test that only drives a whole line and looks
// at the end state.
//
// THE METADATA IS TWO KINDS, ON TWO FACES, and the reference carries them
// separately because the hardware writes them on different schedules:
//   THE CONTROL COLUMN, `META_CTL_W` bits, written WHOLE at the allocate and
//   read whole by both read ports (`erd_meta_q`, `drain_meta_q`).
//   THE PAYLOAD COLUMNS, four eight-lane store-word groups, written ONE PER
//   CYCLE on their own narrow face over the cycles FOLLOWING an allocate — the
//   face carries no index, so the write lands wherever `alloc_idx_q` is
//   pointing — and read one per cycle on a face whose {index, column} is the
//   DRAIN's, published combinationally as `pay_rd_data`. A load allocate writes
//   the payload columns not at all, and the reference tracks WHICH columns have
//   ever been written so an unwritten one is never compared (under
//   `--x-assign unique` it is X, and the wrapper forbids depending on its
//   power-up contents in either mode).
//
// THE REFERENCE is written from the module header and the spec alone, never
// from observed DUT behavior. It carries its own file and its own copies of
// every registered output, and it advances by the same rule the hardware does:
// everything a cycle presents resolves against the state at the START of that
// cycle and commits at its end. That ordering — not the DUT's structure — is
// what every scenario below asserts.
//
// EVERY ENTRY IS RELEASED AT ITS OWN DRAIN COMPLETION, primary and secondary
// alike (§5.3.1's RTL note: a primary's metadata is what its drain replays
// with, so it cannot free at install). The file itself only sees a release, so
// what the scenarios below encode is the resulting ORDER: a chain's first
// secondary becomes a drain candidate one drain after the primary's install,
// not at the install.
//
// ONE PROPERTY IS DELIBERATELY STRUCTURAL RATHER THAN TESTED HERE. §5.3.3's
// unconditional write-completion drain spans this unit and `l1_pin_file`. The
// half that lives here — a receipt is held indefinitely, and holding it blocks
// nothing — is checked below by the sticky-receipt case; the other half lives
// in a module that has no fill concept at all. The split is what makes the
// combination unconditional by construction rather than by coincidence.
#include "catch.hpp"

#include "Vl1_mshr.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Geometry, restated from the module header / shipped defaults rather than
// read from the DUT: NUM_MSHRS 4, ADDR_W 32, LINE_BYTES 128 (a 25-bit line
// address), MEM_ID_W 4, LINE_BEATS 4, META_CTL_W 275, PAY_BEAT_W 256,
// PAY_COLS 4.
// ---------------------------------------------------------------------------
constexpr int kEntries = 4;
constexpr int kMetaBits = 275;
constexpr int kMetaWords = (kMetaBits + 31) / 32;
constexpr int kPayCols = 4;
constexpr int kPayWords = 8;  // 256 b per column
constexpr int kOffBits = 7;
// §5.6.1: a 128-byte line moves as a 4-beat burst of the 256-bit port.
constexpr int kLineBeats = 4;
constexpr int kLastBeat = kLineBeats - 1;
constexpr uint32_t kLineAddrMask = (1u << 25) - 1u;
// §5.3.4: ids at and above NUM_MSHRS name copy-engine line buffers.
constexpr uint32_t kCopyIdBase = kEntries;

using Meta = std::array<uint32_t, kMetaWords>;
using PayBeat = std::array<uint32_t, kPayWords>;

// One Catch2 assertion per call: a scenario body that checked nothing is then
// visibly different from one that passed, which a bare FAIL-on-failure macro
// cannot show (it reports zero assertions either way).
#define MSHR_CHECK(cond, msg)            \
    do {                                 \
        const bool mshr_ok = (cond);     \
        if (!mshr_ok) {                  \
            FAIL(msg);                   \
        }                                \
        REQUIRE(mshr_ok);                \
    } while (0)

// The DUT stores exactly kMetaBits, so the reference masks the same way or the
// read-back comparison would fail on bits that do not exist.
void mask_meta(Meta& m) {
    const int top_bits = kMetaBits - (kMetaWords - 1) * 32;
    if (top_bits < 32) {
        m[kMetaWords - 1] &= (1u << top_bits) - 1u;
    }
}

Meta make_meta(uint32_t seed) {
    Meta m{};
    for (int w = 0; w < kMetaWords; w++) {
        m[static_cast<size_t>(w)] =
            seed * 2654435761u + static_cast<uint32_t>(w) * 0x9E3779B9u + 1u;
    }
    mask_meta(m);
    return m;
}

// A uniform fill of the opaque field. All-ones is the pattern that catches a
// truncated top word, since the top word is only 19 bits wide.
Meta fill_meta(uint32_t word) {
    Meta m{};
    for (int w = 0; w < kMetaWords; w++) {
        m[static_cast<size_t>(w)] = word;
    }
    mask_meta(m);
    return m;
}

PayBeat make_pay(uint32_t seed) {
    PayBeat p{};
    for (int w = 0; w < kPayWords; w++) {
        p[static_cast<size_t>(w)] =
            seed * 0x85EBCA6Bu + static_cast<uint32_t>(w) * 0xC2B2AE35u + 7u;
    }
    return p;
}

// ---------------------------------------------------------------------------
// What one cycle presents on the DUT's input groups.
// ---------------------------------------------------------------------------
struct In {
    bool alloc = false;
    uint32_t alloc_line = 0;
    bool alloc_is_store = false;
    Meta alloc_meta{};

    bool rel = false;
    int rel_idx = 0;

    bool erd = false;
    int erd_idx = 0;

    // One fill BEAT: an id and a beat index, no data.
    bool beat = false;
    uint32_t beat_id = 0;
    int beat_idx = 0;

    // One payload COLUMN write. The face has no index: the column lands in the
    // entry `alloc_idx_q` is pointing at, which is the last allocate's.
    bool pay_wr = false;
    int pay_wr_beat = 0;
    PayBeat pay_wr_data{};

    // The payload read address, presented every cycle (the read is
    // unconditional and its result is combinational).
    int pay_rd_idx = 0;
    int pay_rd_beat = 0;
};

// ---------------------------------------------------------------------------
// The reference: the committed file plus every registered output, all as seen
// DURING the current cycle.
// ---------------------------------------------------------------------------
struct Ref {
    // The file.
    std::array<bool, kEntries> valid{};
    std::array<uint32_t, kEntries> line{};
    std::array<bool, kEntries> is_store{};
    std::array<bool, kEntries> secondary{};
    std::array<bool, kEntries> next_valid{};
    std::array<int, kEntries> next_idx{};
    std::array<Meta, kEntries> meta{};
    // The payload plane, and which of its columns have ever been written.
    std::array<std::array<PayBeat, kPayCols>, kEntries> pay{};
    std::array<std::array<bool, kPayCols>, kEntries> pay_written{};
    std::array<bool, kEntries> fill_ready{};
    // Which entries' payload registers have ever been written. Everything in
    // the file except `valid` and `fill_ready` is no-reset state qualified by
    // one of those two, so under `--x-assign unique` an unwritten field is X
    // and comparing it would be comparing noise. The reference tracks the
    // qualifier rather than pretending the DUT holds zeros.
    std::array<bool, kEntries> ever_alloc{};

    // Registered outputs.
    bool alloc_done = false;
    int alloc_idx = 0;
    bool alloc_sec = false;
    bool rd_valid = false;
    uint32_t rd_addr = 0;
    uint32_t rd_id = 0;
    bool erd_valid = false;
    uint32_t erd_line_addr = 0;
    bool erd_is_store = false;
    bool erd_secondary = false;
    bool erd_chained = false;
    Meta erd_meta{};
    bool erd_rec_ok = false;
    bool drain_valid = false;
    int drain_idx = 0;
    uint32_t drain_line_addr = 0;
    bool drain_is_store = false;
    bool drain_last = false;
    Meta drain_meta{};

    void reset() { *this = Ref{}; }

    // §5.3.1: allocation takes the FIRST free slot, scanning ascending.
    int free_slot() const {
        for (int i = 0; i < kEntries; i++) {
            if (!valid[static_cast<size_t>(i)]) return i;
        }
        return -1;
    }

    bool full() const { return free_slot() < 0; }

    // §5.3.1's same-line scan: the chain TAIL is the matching valid entry
    // whose successor field is empty.
    int chain_tail(uint32_t l) const {
        for (int i = 0; i < kEntries; i++) {
            const size_t u = static_cast<size_t>(i);
            if (valid[u] && line[u] == l && !next_valid[u]) return i;
        }
        return -1;
    }

    // A secondary heads its chain when no valid entry points at it.
    int drain_candidate() const {
        for (int i = 0; i < kEntries; i++) {
            const size_t u = static_cast<size_t>(i);
            if (!valid[u] || !secondary[u]) continue;
            bool pointed = false;
            for (int j = 0; j < kEntries; j++) {
                const size_t v = static_cast<size_t>(j);
                if (j == i) continue;
                if (valid[v] && next_valid[v] && next_idx[v] == i) pointed = true;
            }
            if (!pointed) return i;
        }
        return -1;
    }

    // Advance one cycle: every decision reads the state at the start of the
    // cycle; every write lands at its end.
    void step(const In& in) {
        const int pick = free_slot();
        const int tail = in.alloc ? chain_tail(in.alloc_line) : -1;
        const int cand = drain_candidate();

        // Outputs for the NEXT cycle, computed from THIS cycle's state.
        Ref nx = *this;

        nx.alloc_done = in.alloc;
        if (in.alloc) {
            nx.alloc_idx = pick;
            nx.alloc_sec = (tail >= 0);
            nx.rd_addr = static_cast<uint32_t>(in.alloc_line) << kOffBits;
            nx.rd_id = static_cast<uint32_t>(pick);
        }
        nx.rd_valid = in.alloc && (tail < 0);

        nx.erd_valid = in.erd;
        if (in.erd) {
            const size_t u = static_cast<size_t>(in.erd_idx);
            nx.erd_rec_ok = ever_alloc[u];
            nx.erd_line_addr = line[u];
            nx.erd_is_store = is_store[u];
            nx.erd_secondary = secondary[u];
            nx.erd_chained = next_valid[u];
            nx.erd_meta = meta[u];
        }

        nx.drain_valid = (cand >= 0);
        if (cand >= 0) {
            const size_t u = static_cast<size_t>(cand);
            nx.drain_idx = cand;
            nx.drain_line_addr = line[u];
            nx.drain_is_store = is_store[u];
            nx.drain_last = !next_valid[u];
            nx.drain_meta = meta[u];
        }

        // The file's own updates.
        if (in.alloc) {
            const size_t p = static_cast<size_t>(pick);
            nx.valid[p] = true;
            nx.line[p] = in.alloc_line;
            nx.is_store[p] = in.alloc_is_store;
            nx.secondary[p] = (tail >= 0);
            nx.meta[p] = in.alloc_meta;
            nx.next_valid[p] = false;
            nx.next_idx[p] = 0;
            nx.ever_alloc[p] = true;
            if (tail >= 0) {
                nx.next_valid[static_cast<size_t>(tail)] = true;
                nx.next_idx[static_cast<size_t>(tail)] = pick;
            }
        }
        if (in.rel) {
            const size_t r = static_cast<size_t>(in.rel_idx);
            nx.valid[r] = false;
            nx.fill_ready[r] = false;
        }
        // §5.3.4: only the LAST beat of an IN-RANGE id is a receipt. Ids at or
        // above NUM_MSHRS belong to the copy engine and pass by untouched, and
        // beats 0 .. LINE_BEATS-2 mean nothing to this file — they are staged
        // in the fill skid. A receipt landing on the cycle its own entry is
        // released is excluded by §5.3.4's id uniqueness (the receipt precedes
        // the install, which precedes the drain that releases), so no scenario
        // drives that overlap and the order below is never exercised.
        if (in.beat && in.beat_id < kCopyIdBase && in.beat_idx == kLastBeat) {
            nx.fill_ready[static_cast<size_t>(in.beat_id)] = true;
        }
        // A payload column write targets the LAST allocate's index — the
        // registered `alloc_idx_q` standing during THIS cycle, not the pick the
        // same cycle's allocate would make. A burst is spaced so the two never
        // coincide, and the reference uses the same address the hardware does
        // so a face that quietly indexed the pick instead would show up.
        if (in.pay_wr) {
            const size_t e = static_cast<size_t>(alloc_idx);
            const size_t c = static_cast<size_t>(in.pay_wr_beat);
            nx.pay[e][c] = in.pay_wr_data;
            nx.pay_written[e][c] = true;
        }

        *this = nx;
    }
};

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------
class Unit {
public:
    Vl1_mshr dut;
    Ref ref;
    In cur{};  // what THIS cycle is presenting, for the combinational read
    int64_t cycle = 0;

    Unit() { apply_reset(false); }

    // Drive reset for four cycles and release it. With `check_quiet` the
    // registered outputs are inspected on every reset cycle past the first
    // edge: rule 5's post-reset value for every state element, and no spurious
    // activity while reset is held.
    void apply_reset(bool check_quiet) {
        idle_inputs();
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < 4; i++) {
            dut.clk = 1;
            dut.eval();
            dut.clk = 0;
            dut.eval();
            if (check_quiet) {
                const std::string w = "reset cycle " + std::to_string(i);
                MSHR_CHECK(dut.alloc_done_q == 0, w << ": alloc_done_q asserted");
                MSHR_CHECK(dut.rd_req_valid_q == 0,
                           w << ": rd_req_valid_q asserted");
                MSHR_CHECK(dut.erd_valid_q == 0, w << ": erd_valid_q asserted");
                MSHR_CHECK(dut.drain_valid_q == 0,
                           w << ": drain_valid_q asserted");
                MSHR_CHECK(dut.fill_ready_q == 0, w << ": fill_ready_q nonzero");
                MSHR_CHECK(dut.active_q == 0, w << ": active_q nonzero");
                MSHR_CHECK(dut.alloc_full == 0,
                           w << ": alloc_full asserted over an empty file");
            }
        }
        dut.rst_n = 1;
        dut.eval();
        ref.reset();
        cycle = 0;
    }

    void idle_inputs() {
        dut.alloc_valid_q = 0;
        dut.alloc_line_addr_q = 0;
        dut.alloc_line_addr_lo_q = 0;
        dut.alloc_line_addr_hi_q = 0;
        dut.alloc_line_sel_q = 0;
        dut.alloc_is_store_q = 0;
        for (int w = 0; w < kMetaWords; w++) dut.alloc_meta_q[w] = 0;
        dut.rel_valid_q = 0;
        dut.rel_idx_q = 0;
        dut.erd_req_valid_q = 0;
        dut.erd_req_idx_q = 0;
        dut.fill_beat_valid_q = 0;
        dut.fill_beat_id_q = 0;
        dut.fill_beat_idx_q = 0;
        dut.pay_wr_valid_q = 0;
        dut.pay_wr_beat_q = 0;
        for (int w = 0; w < kPayWords; w++) dut.pay_wr_data_q[w] = 0;
        dut.pay_rd_idx = 0;
        dut.pay_rd_beat = 0;
    }

    void drive(const In& in) {
        idle_inputs();
        cur = in;
        if (in.alloc) {
            dut.alloc_valid_q = 1;
            dut.alloc_line_addr_q = in.alloc_line & kLineAddrMask;
            // The unmuxed pair carries the one line on both slots (a single
            // client here); the seat picks slot 0.
            dut.alloc_line_addr_lo_q = in.alloc_line & kLineAddrMask;
            dut.alloc_line_addr_hi_q = in.alloc_line & kLineAddrMask;
            dut.alloc_line_sel_q = 0;
            dut.alloc_is_store_q = in.alloc_is_store ? 1 : 0;
            for (int w = 0; w < kMetaWords; w++) {
                dut.alloc_meta_q[w] = in.alloc_meta[static_cast<size_t>(w)];
            }
        }
        if (in.rel) {
            dut.rel_valid_q = 1;
            dut.rel_idx_q = static_cast<uint8_t>(in.rel_idx);
        }
        if (in.erd) {
            dut.erd_req_valid_q = 1;
            dut.erd_req_idx_q = static_cast<uint8_t>(in.erd_idx);
        }
        if (in.beat) {
            dut.fill_beat_valid_q = 1;
            dut.fill_beat_id_q = static_cast<uint8_t>(in.beat_id);
            dut.fill_beat_idx_q = static_cast<uint8_t>(in.beat_idx);
        }
        if (in.pay_wr) {
            dut.pay_wr_valid_q = 1;
            dut.pay_wr_beat_q = static_cast<uint8_t>(in.pay_wr_beat);
            for (int w = 0; w < kPayWords; w++) {
                dut.pay_wr_data_q[w] = in.pay_wr_data[static_cast<size_t>(w)];
            }
        }
        dut.pay_rd_idx = static_cast<uint8_t>(in.pay_rd_idx);
        dut.pay_rd_beat = static_cast<uint8_t>(in.pay_rd_beat);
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

    bool full() const { return dut.alloc_full != 0; }
    uint32_t ready() const { return static_cast<uint32_t>(dut.fill_ready_q); }

    // Present one cycle's inputs and settle. Every DUT output then reads its
    // value for THIS cycle, so a scenario can make its own negative-space
    // assertion before `commit` runs the shared checker and steps on.
    void begin(const In& in) {
        drive(in);
        present();
    }
    void commit(const In& in, const std::string& label) {
        check_all(label);
        advance();
        ref.step(in);
    }

    void tick(const In& in, const std::string& label) {
        begin(in);
        commit(in, label);
    }

    void tick_idle(const std::string& label) { tick(In{}, label); }

    void check_all(const std::string& label) {
        MSHR_CHECK(full() == ref.full(),
                   label << ": alloc_full was " << full() << ", want "
                         << ref.full());
        MSHR_CHECK((dut.alloc_done_q != 0) == ref.alloc_done,
                   label << ": alloc_done_q was " << (dut.alloc_done_q != 0)
                         << ", want " << ref.alloc_done);
        if (ref.alloc_done) {
            MSHR_CHECK(static_cast<int>(dut.alloc_idx_q) == ref.alloc_idx,
                       label << ": alloc_idx_q was "
                             << static_cast<int>(dut.alloc_idx_q) << ", want "
                             << ref.alloc_idx);
            MSHR_CHECK((dut.alloc_secondary_q != 0) == ref.alloc_sec,
                       label << ": alloc_secondary_q was "
                             << (dut.alloc_secondary_q != 0) << ", want "
                             << ref.alloc_sec);
        }
        MSHR_CHECK((dut.rd_req_valid_q != 0) == ref.rd_valid,
                   label << ": rd_req_valid_q was " << (dut.rd_req_valid_q != 0)
                         << ", want " << ref.rd_valid);
        if (ref.rd_valid) {
            MSHR_CHECK(dut.rd_req_addr_q == ref.rd_addr,
                       label << ": rd_req_addr_q was " << dut.rd_req_addr_q
                             << ", want " << ref.rd_addr);
            MSHR_CHECK(static_cast<uint32_t>(dut.rd_req_id_q) == ref.rd_id,
                       label << ": rd_req_id_q was "
                             << static_cast<uint32_t>(dut.rd_req_id_q)
                             << ", want " << ref.rd_id);
        }
        MSHR_CHECK((dut.erd_valid_q != 0) == ref.erd_valid,
                   label << ": erd_valid_q was " << (dut.erd_valid_q != 0)
                         << ", want " << ref.erd_valid);
        if (ref.erd_valid && ref.erd_rec_ok) {
            MSHR_CHECK(dut.erd_line_addr_q == ref.erd_line_addr,
                       label << ": erd_line_addr_q was " << dut.erd_line_addr_q
                             << ", want " << ref.erd_line_addr);
            MSHR_CHECK((dut.erd_is_store_q != 0) == ref.erd_is_store,
                       label << ": erd_is_store_q mismatch");
            MSHR_CHECK((dut.erd_secondary_q != 0) == ref.erd_secondary,
                       label << ": erd_secondary_q mismatch");
            MSHR_CHECK((dut.erd_chained_q != 0) == ref.erd_chained,
                       label << ": erd_chained_q was "
                             << (dut.erd_chained_q != 0) << ", want "
                             << ref.erd_chained);
            for (int w = 0; w < kMetaWords; w++) {
                MSHR_CHECK(dut.erd_meta_q[w] == ref.erd_meta[static_cast<size_t>(w)],
                           label << ": erd_meta_q word " << w << " mismatch");
            }
        }
        MSHR_CHECK((dut.drain_valid_q != 0) == ref.drain_valid,
                   label << ": drain_valid_q was " << (dut.drain_valid_q != 0)
                         << ", want " << ref.drain_valid);
        if (ref.drain_valid) {
            MSHR_CHECK(static_cast<int>(dut.drain_idx_q) == ref.drain_idx,
                       label << ": drain_idx_q was "
                             << static_cast<int>(dut.drain_idx_q) << ", want "
                             << ref.drain_idx);
            MSHR_CHECK(dut.drain_line_addr_q == ref.drain_line_addr,
                       label << ": drain_line_addr_q mismatch");
            MSHR_CHECK((dut.drain_is_store_q != 0) == ref.drain_is_store,
                       label << ": drain_is_store_q mismatch");
            MSHR_CHECK((dut.drain_last_q != 0) == ref.drain_last,
                       label << ": drain_last_q was " << (dut.drain_last_q != 0)
                             << ", want " << ref.drain_last);
            for (int w = 0; w < kMetaWords; w++) {
                MSHR_CHECK(dut.drain_meta_q[w] ==
                               ref.drain_meta[static_cast<size_t>(w)],
                           label << ": drain_meta_q word " << w << " mismatch");
            }
        }
        // THE PAYLOAD READ IS COMBINATIONAL — the addressed column of the
        // addressed entry, this cycle, with no register of its own. It is
        // compared only where the reference knows the column was written: an
        // untouched column is X under `--x-assign unique` and the wrapper
        // forbids depending on its power-up contents in either mode.
        {
            const size_t e = static_cast<size_t>(cur.pay_rd_idx);
            const size_t c = static_cast<size_t>(cur.pay_rd_beat);
            if (ref.pay_written[e][c]) {
                for (int w = 0; w < kPayWords; w++) {
                    MSHR_CHECK(dut.pay_rd_data[w] ==
                                   ref.pay[e][c][static_cast<size_t>(w)],
                               label << ": pay_rd_data word " << w
                                     << " for entry " << cur.pay_rd_idx
                                     << " column " << cur.pay_rd_beat
                                     << " mismatch");
                }
            }
        }

        uint32_t want_ready = 0;
        uint32_t want_active = 0;
        for (int i = 0; i < kEntries; i++) {
            if (ref.fill_ready[static_cast<size_t>(i)]) want_ready |= (1u << i);
            if (ref.valid[static_cast<size_t>(i)]) want_active |= (1u << i);
        }
        MSHR_CHECK(ready() == want_ready,
                   label << ": fill_ready_q was " << ready() << ", want "
                         << want_ready);
        MSHR_CHECK(static_cast<uint32_t>(dut.active_q) == want_active,
                   label << ": active_q was "
                         << static_cast<uint32_t>(dut.active_q) << ", want "
                         << want_active);
    }
};

// Convenience builders.
In alloc_in(uint32_t line, bool is_store, uint32_t seed) {
    In in;
    in.alloc = true;
    in.alloc_line = line;
    in.alloc_is_store = is_store;
    in.alloc_meta = make_meta(seed);
    return in;
}
In rel_in(int idx) {
    In in;
    in.rel = true;
    in.rel_idx = idx;
    return in;
}
In erd_in(int idx) {
    In in;
    in.erd = true;
    in.erd_idx = idx;
    return in;
}
In pay_wr_in(int col, uint32_t seed) {
    In in;
    in.pay_wr = true;
    in.pay_wr_beat = col;
    in.pay_wr_data = make_pay(seed);
    return in;
}
In pay_rd_in(int idx, int col) {
    In in;
    in.pay_rd_idx = idx;
    in.pay_rd_beat = col;
    return in;
}
In beat_in(uint32_t id, int idx) {
    In in;
    in.beat = true;
    in.beat_id = id;
    in.beat_idx = idx;
    return in;
}

// Present every beat of one line, in ascending order, one per cycle.
void run_whole_line(Unit& u, uint32_t id, const std::string& what) {
    for (int b = 0; b < kLineBeats; b++) {
        u.tick(beat_in(id, b), what + " beat " + std::to_string(b));
    }
}

}  // namespace

TEST_CASE("l1_mshr: reset clears the file and holds every output quiet",
          "[rtl][l1_mshr]") {
    Unit u;
    // Reset from a POPULATED file, so the post-reset values below are the
    // reset's doing and not the absence of any activity. Two entries on one
    // chain plus a receipt puts every reset-bearing state element — the valid
    // vector, the receipt vector, and the four registered valid outputs — in
    // its asserted state first.
    u.tick(alloc_in(0x123u, false, 1u), "pre-reset primary");
    u.tick(alloc_in(0x123u, true, 2u), "pre-reset secondary");
    run_whole_line(u, 0u, "pre-reset fill");
    u.tick(erd_in(0), "pre-reset entry read");
    u.begin(In{});
    MSHR_CHECK(u.ready() == 0x1u, "the pre-reset receipt never landed");
    MSHR_CHECK(static_cast<uint32_t>(u.dut.active_q) == 0x3u,
               "the pre-reset file is not populated");
    u.commit(In{}, "pre-reset settle");

    u.apply_reset(true);

    // And the file is genuinely empty afterwards, not merely quiet.
    for (int k = 0; k < 4; k++) {
        u.tick_idle("post-reset idle " + std::to_string(k));
    }
    MSHR_CHECK(!u.full(), "post-reset: alloc_full asserted on an empty file");
}

TEST_CASE("l1_mshr: a primary allocation publishes its result and its fetch at "
          "N+1 and not at N", "[rtl][l1_mshr]") {
    Unit u;
    const uint32_t L = 0x01234u;
    const In a = alloc_in(L, false, 11u);

    // Cycle N — the presentation. Nothing may stand yet: the pick, the scan
    // and the link all resolve against the state at the START of N.
    u.begin(a);
    MSHR_CHECK(u.dut.alloc_done_q == 0,
               "alloc_done_q stood on the PRESENTING cycle");
    MSHR_CHECK(u.dut.rd_req_valid_q == 0,
               "rd_req_valid_q stood on the PRESENTING cycle — the fetch must "
               "not precede the allocation it names");
    MSHR_CHECK(u.dut.active_q == 0,
               "the entry joined the file on its own presentation cycle");
    u.commit(a, "primary allocate");

    // Cycle N+1 — the result and the external read stand together, which is
    // the cycle the timing model's registered request slot delivers, so the
    // miss->fetch path carries no divergence.
    u.begin(In{});
    MSHR_CHECK(u.dut.alloc_done_q != 0, "alloc_done_q did not stand at N+1");
    MSHR_CHECK(static_cast<int>(u.dut.alloc_idx_q) == 0,
               "the first allocation did not take slot 0");
    MSHR_CHECK(u.dut.alloc_secondary_q == 0,
               "a first-of-its-line allocation was reported as a merge");
    MSHR_CHECK(u.dut.rd_req_valid_q != 0, "a primary allocation issued no fetch");
    MSHR_CHECK(u.dut.rd_req_addr_q == (L << kOffBits),
               "the fetch address is not the line address with a zero offset "
               "field");
    MSHR_CHECK(static_cast<uint32_t>(u.dut.rd_req_id_q) == 0u,
               "the fetch id is not the MSHR index the allocation took");
    u.commit(In{}, "allocate result cycle");

    // Cycle N+2 — both are one-cycle publications.
    u.begin(In{});
    MSHR_CHECK(u.dut.alloc_done_q == 0, "alloc_done_q stood for a second cycle");
    MSHR_CHECK(u.dut.rd_req_valid_q == 0,
               "rd_req_valid_q stood for a second cycle — the transport would "
               "see two fetches for one miss");
    u.commit(In{}, "allocate result deasserts");
}

TEST_CASE("l1_mshr: a secondary allocation issues no external fetch",
          "[rtl][l1_mshr]") {
    Unit u;
    const uint32_t L = 0x40000u;
    u.tick(alloc_in(L, false, 9u), "primary allocate");
    u.tick_idle("primary fetch stands");

    const In s = alloc_in(L, true, 10u);
    u.begin(s);
    MSHR_CHECK(u.dut.rd_req_valid_q == 0,
               "a fetch stood on a secondary's presenting cycle");
    u.commit(s, "secondary allocate");

    u.begin(In{});
    MSHR_CHECK(u.dut.alloc_done_q != 0, "the secondary allocation never landed");
    MSHR_CHECK(u.dut.alloc_secondary_q != 0,
               "alloc_secondary_q was clear for a same-line merge");
    MSHR_CHECK(static_cast<int>(u.dut.alloc_idx_q) == 1,
               "the secondary did not take the next free slot");
    MSHR_CHECK(u.dut.rd_req_valid_q == 0,
               "a SECONDARY allocation issued an external fetch — it must "
               "inherit the primary's");
    u.commit(In{}, "secondary result cycle");
}

TEST_CASE("l1_mshr: a different line does not merge", "[rtl][l1_mshr]") {
    Unit u;
    u.tick(alloc_in(0x100u, false, 1u), "first line");
    const In b = alloc_in(0x101u, true, 2u);
    u.begin(b);
    u.commit(b, "second line");
    u.begin(In{});
    MSHR_CHECK(u.dut.alloc_secondary_q == 0,
               "a distinct line was reported as a merge");
    MSHR_CHECK(u.dut.rd_req_valid_q != 0,
               "the second line's own fetch was suppressed");
    u.commit(In{}, "second line result");
    // Two primaries, two fetches, no chain: the drain candidate stays empty
    // because neither entry is a secondary.
    u.tick_idle("no chain exists");
    MSHR_CHECK(u.dut.drain_valid_q == 0,
               "a drain candidate appeared with no secondary in the file");
}

TEST_CASE("l1_mshr: same-line misses merge onto the chain tail in order",
          "[rtl][l1_mshr]") {
    Unit u;
    const uint32_t L = 0x2ABCDu;
    u.tick(alloc_in(L, true, 3u), "primary miss");
    u.tick(alloc_in(L, false, 4u), "first secondary");
    u.tick(alloc_in(L, false, 5u), "second secondary");
    u.tick_idle("settle");
    // The chain is P -> S1 -> S2, so no secondary is drainable while the
    // primary is still valid: the head-detection scan sees S1 pointed at, and
    // the primary is not a secondary so it is never a candidate itself.
    MSHR_CHECK(u.dut.drain_valid_q == 0,
               "a secondary was offered for drain while its primary was still "
               "outstanding");
    // Every entry's record says whether its chain outlives its own drain — the
    // term §5.3.1's chain pin is cleared from. The tail's does not.
    u.tick(erd_in(0), "read the primary");
    u.begin(In{});
    MSHR_CHECK(u.dut.erd_chained_q != 0,
               "erd_chained_q was clear for a primary with a dependent chain");
    u.commit(In{}, "primary record");
    u.tick(erd_in(1), "read the middle secondary");
    u.begin(In{});
    MSHR_CHECK(u.dut.erd_chained_q != 0,
               "erd_chained_q was clear for a middle chain entry");
    MSHR_CHECK(u.dut.erd_secondary_q != 0,
               "a merged entry was not marked secondary");
    u.commit(In{}, "middle record");
    u.tick(erd_in(2), "read the tail");
    u.begin(In{});
    MSHR_CHECK(u.dut.erd_chained_q == 0,
               "erd_chained_q was set for the chain TAIL — the pin would "
               "outlive the chain and nothing would ever clear it");
    u.commit(In{}, "tail record");
}

TEST_CASE("l1_mshr: the entry read returns metadata for one cycle only",
          "[rtl][l1_mshr]") {
    Unit u;
    // An adversarial opaque field: all ones, so a dropped or truncated top
    // word (only 19 of its 32 bits exist) shows up as a mismatch rather than
    // as two matching zeros.
    In a = alloc_in(0x1FFFFFFu, true, 0u);
    a.alloc_meta = fill_meta(0xFFFFFFFFu);
    u.tick(a, "allocate with an all-ones metadata field");
    u.tick_idle("settle");

    const In r = erd_in(0);
    u.begin(r);
    MSHR_CHECK(u.dut.erd_valid_q == 0,
               "erd_valid_q stood on the REQUEST cycle");
    u.commit(r, "entry read request");

    u.begin(In{});
    MSHR_CHECK(u.dut.erd_valid_q != 0, "the entry read produced no record");
    MSHR_CHECK(u.dut.erd_line_addr_q == 0x1FFFFFFu,
               "the record's line address did not round-trip");
    MSHR_CHECK(u.dut.erd_is_store_q != 0, "is_store did not round-trip");
    for (int w = 0; w < kMetaWords; w++) {
        const uint32_t want = a.alloc_meta[static_cast<size_t>(w)];
        MSHR_CHECK(u.dut.erd_meta_q[w] == want,
                   "erd_meta_q word " << w << " was " << u.dut.erd_meta_q[w]
                                      << ", want " << want);
    }
    u.commit(In{}, "entry read record");

    u.begin(In{});
    MSHR_CHECK(u.dut.erd_valid_q == 0,
               "erd_valid_q stood for a second cycle — the fill path would "
               "consume one record twice");
    u.commit(In{}, "entry read record retires");

    // A second request re-reads the same record: the port has no occupancy and
    // does not consume the entry.
    u.tick(erd_in(0), "re-read the same entry");
    u.begin(In{});
    MSHR_CHECK(u.dut.erd_valid_q != 0, "the entry read is not repeatable");
    MSHR_CHECK(u.dut.erd_line_addr_q == 0x1FFFFFFu,
               "the re-read record differs from the first");
    u.commit(In{}, "record again");
}

TEST_CASE("l1_mshr: the chain promotes one entry per cycle, one cycle behind "
          "the file", "[rtl][l1_mshr]") {
    Unit u;
    const uint32_t L = 0x30000u;
    u.tick(alloc_in(L, false, 6u), "primary");
    u.tick(alloc_in(L, false, 7u), "secondary 1");
    u.tick(alloc_in(L, false, 8u), "secondary 2");
    u.tick_idle("settle");
    MSHR_CHECK(u.dut.drain_valid_q == 0,
               "a candidate was offered while the primary still held the head");

    // The primary is released at ITS OWN drain completion, so the first
    // secondary's candidacy begins one drain after the install rather than at
    // it. Present that release at N.
    u.tick(rel_in(0), "the primary's drain completes");

    // N+1: the candidate rank is published one cycle behind the file, so it
    // still shows the pre-release view — no candidate. A combinational-forward
    // candidate would already be offering S1 here.
    u.begin(In{});
    MSHR_CHECK(u.dut.drain_valid_q == 0,
               "the candidate moved on the cycle the release was committed — "
               "the rank is published one cycle BEHIND the file");
    u.commit(In{}, "one cycle behind the file");

    // N+2: S1 heads the chain and is offered, with its whole record.
    u.begin(In{});
    MSHR_CHECK(u.dut.drain_valid_q != 0,
               "no drain candidate two cycles after the primary was released");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 1,
               "the drain candidate was not the chain head");
    MSHR_CHECK(u.dut.drain_line_addr_q == L,
               "the candidate's line address did not travel with it");
    MSHR_CHECK(u.dut.drain_last_q == 0,
               "drain_last_q asserted for a candidate with a successor — the "
               "chain pin would clear one entry early");
    u.commit(In{}, "S1 offered");

    // THE CADENCE. Release the two remaining entries on CONSECUTIVE cycles and
    // watch the published candidate follow one per cycle at a CONSTANT lag: a
    // file that needed two cycles to promote, or whose lag accumulated, would
    // show a repeat or a gap here. (Each release names a valid entry, each
    // entry is released once, and no allocate is presented, so the input
    // contract holds throughout.)
    u.tick(rel_in(1), "drain S1");
    u.begin(rel_in(2));
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 1,
               "the candidate advanced faster than one cycle behind the file");
    u.commit(rel_in(2), "drain S2 back-to-back");

    u.begin(In{});
    MSHR_CHECK(u.dut.drain_valid_q != 0,
               "the promotion stalled: S2 was never published as head");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 2,
               "the successor was not promoted exactly one cycle after S1 left "
               "the file");
    MSHR_CHECK(u.dut.drain_last_q != 0,
               "drain_last_q was clear for the final entry of the chain");
    u.commit(In{}, "S2 published as head");

    u.begin(In{});
    MSHR_CHECK(u.dut.drain_valid_q == 0,
               "a drain candidate survived the end of the chain");
    MSHR_CHECK(u.dut.active_q == 0, "the file did not empty");
    u.commit(In{}, "chain exhausted");
}

TEST_CASE("l1_mshr: the fill receipt is set by the LAST beat and by no earlier "
          "beat", "[rtl][l1_mshr]") {
    Unit u;
    u.tick(alloc_in(0x500u, false, 12u), "allocate id 0");
    u.tick(alloc_in(0x501u, false, 13u), "allocate id 1");
    u.tick_idle("settle");

    // Beats 0 .. LINE_BEATS-2 are staged in the fill skid and mean NOTHING
    // here. Checked on the presenting cycle AND on the cycle after it, so a
    // receipt set one beat early cannot hide behind the registered edge.
    for (int b = 0; b < kLastBeat; b++) {
        const In nb = beat_in(1u, b);
        u.begin(nb);
        MSHR_CHECK(u.ready() == 0u,
                   "a non-last beat asserted a receipt on its presenting "
                   "cycle, beat " << b);
        u.commit(nb, "non-last beat " + std::to_string(b));
        u.begin(In{});
        MSHR_CHECK(u.ready() == 0u,
                   "a non-last beat asserted a receipt one cycle later, beat "
                       << b);
        u.commit(In{}, "after non-last beat " + std::to_string(b));
    }

    // The LAST beat, presented at N: nothing at N, the receipt at N+1.
    const In lb = beat_in(1u, kLastBeat);
    u.begin(lb);
    MSHR_CHECK(u.ready() == 0u,
               "fill_ready_q asserted on the LAST beat's presenting cycle — "
               "the receipt commits at that cycle's edge, not before it");
    u.commit(lb, "last beat of id 1");

    u.begin(In{});
    MSHR_CHECK(u.ready() == 0x2u,
               "the last beat did not set exactly its own entry's receipt: "
                   << u.ready());
    u.commit(In{}, "receipt stands");

    // Two reads' beats interleaved under distinct ids: each id's receipt is
    // set by ITS OWN last beat and by nothing the other read presents.
    u.tick(alloc_in(0x502u, false, 14u), "allocate id 2");
    u.tick(alloc_in(0x503u, false, 15u), "allocate id 3");
    for (int b = 0; b < kLineBeats; b++) {
        u.tick(beat_in(2u, b), "interleave id 2 beat " + std::to_string(b));
        if (b < kLastBeat) {
            MSHR_CHECK((u.ready() & 0x4u) == 0u,
                       "id 2's receipt landed before its last beat");
        }
        u.tick(beat_in(3u, b), "interleave id 3 beat " + std::to_string(b));
        if (b < kLastBeat) {
            MSHR_CHECK((u.ready() & 0x8u) == 0u,
                       "id 3's receipt landed before its last beat");
        }
    }
    u.tick_idle("interleave settles");
    MSHR_CHECK(u.ready() == 0xEu,
               "the interleaved reads did not each receipt exactly once: "
                   << u.ready());
}

TEST_CASE("l1_mshr: the fill receipt is unconditional, sticky, and cleared by "
          "release", "[rtl][l1_mshr]") {
    Unit u;
    u.tick(alloc_in(0x600u, false, 16u), "allocate id 0");
    u.tick(alloc_in(0x601u, false, 17u), "allocate id 1");
    u.tick(alloc_in(0x602u, false, 18u), "allocate id 2");
    run_whole_line(u, 0u, "id 0 fill");
    u.tick_idle("id 0 receipt lands");
    MSHR_CHECK(u.ready() == 0x1u, "id 0's receipt never landed");

    // UNCONDITIONAL: the last beat of id 2 presented on a cycle the file is
    // simultaneously allocating (a fourth line, into the last free slot),
    // releasing (id 0, whose own drain has completed) and serving an entry
    // read. Nothing the controller is doing may delay or refuse it. The
    // allocate and the release name different LINES, as the input contract
    // requires.
    In busy = beat_in(2u, kLastBeat);
    busy.alloc = true;
    busy.alloc_line = 0x603u;
    busy.alloc_is_store = false;
    busy.alloc_meta = make_meta(19u);
    busy.rel = true;
    busy.rel_idx = 0;
    busy.erd = true;
    busy.erd_idx = 1;
    u.begin(busy);
    MSHR_CHECK((u.ready() & 0x4u) == 0u,
               "id 2's receipt stood on its presenting cycle");
    u.commit(busy, "last beat under a busy file");

    u.begin(In{});
    MSHR_CHECK((u.ready() & 0x4u) != 0u,
               "the receipt was refused on a cycle the file was allocating, "
               "releasing and reading — it is unconditional");
    MSHR_CHECK((u.ready() & 0x1u) == 0u,
               "the released entry's receipt survived its release");
    u.commit(In{}, "busy-cycle receipt lands");

    // STICKY: many idle cycles and unrelated traffic, and the receipt stands
    // through all of it — §5.3.4's deferred-fill window depends on that.
    for (int k = 0; k < 16; k++) {
        u.tick_idle("sticky idle " + std::to_string(k));
        MSHR_CHECK((u.ready() & 0x4u) != 0u,
                   "a receipt was lost while the controller ignored it, idle "
                       << k);
    }
    u.tick(erd_in(2), "unrelated entry read during the hold");
    run_whole_line(u, 1u, "another line's fill during the hold");
    u.tick_idle("settle");
    MSHR_CHECK((u.ready() & 0x4u) != 0u,
               "a receipt did not survive unrelated traffic");
    MSHR_CHECK((u.ready() & 0x2u) != 0u, "the second line's receipt was lost");

    // CLEARED BY RELEASE, and only for the entry released.
    u.begin(rel_in(2));
    MSHR_CHECK((u.ready() & 0x4u) != 0u,
               "the receipt cleared on the release's PRESENTING cycle");
    u.commit(rel_in(2), "release the receipted entry");
    u.begin(In{});
    MSHR_CHECK((u.ready() & 0x4u) == 0u,
               "fill_ready_q survived the release of its entry");
    MSHR_CHECK((u.ready() & 0x2u) != 0u,
               "releasing one entry cleared another entry's receipt");
    u.commit(In{}, "release commits");
}

TEST_CASE("l1_mshr: copy-engine ids pass by untouched", "[rtl][l1_mshr]") {
    Unit u;
    u.tick(alloc_in(0x700u, false, 20u), "allocate id 0");
    run_whole_line(u, 0u, "id 0 fill");
    u.tick_idle("settle");
    MSHR_CHECK(u.ready() == 0x1u, "the baseline receipt never landed");

    // §5.3.4: ids in [NUM_MSHRS, NUM_MSHRS + copy_engine_max_inflight) name
    // copy-engine line buffers. Every beat of theirs — the LAST one above all,
    // since that is the one that carries a receipt for an in-range id — must
    // change nothing at all here. The baseline receipt is what makes this an
    // "unchanged" check rather than a trivially-zero one.
    for (uint32_t id = kCopyIdBase; id < 16u; id++) {
        for (int b = 0; b < kLineBeats; b++) {
            u.tick(beat_in(id, b), "copy-range id " + std::to_string(id) +
                                       " beat " + std::to_string(b));
            MSHR_CHECK(u.ready() == 0x1u,
                       "a copy-engine beat disturbed fill_ready_q: id "
                           << id << " beat " << b << " -> " << u.ready());
            MSHR_CHECK(u.dut.active_q == 0x1u,
                       "a copy-engine beat disturbed the file");
        }
    }

    // And an own-range read still receipts correctly afterwards.
    u.tick(alloc_in(0x701u, false, 21u), "allocate id 1");
    run_whole_line(u, 1u, "id 1 fill");
    u.tick_idle("settle");
    MSHR_CHECK(u.ready() == 0x3u,
               "the own-range receipt after copy traffic was lost: "
                   << u.ready());
}

TEST_CASE("l1_mshr: a slot freed this cycle is not reusable until the next",
          "[rtl][l1_mshr]") {
    Unit u;
    u.tick(alloc_in(0x800u, false, 22u), "allocate 0");
    u.tick(alloc_in(0x801u, false, 23u), "allocate 1");
    u.tick(alloc_in(0x802u, false, 24u), "allocate 2");

    // `alloc_full` is a function of the committed valid vector ONLY, so it
    // reads correctly on a cycle with no allocate presented — that is what
    // lets the controller interrogate it for a hypothetical miss.
    u.begin(alloc_in(0x803u, false, 25u));
    MSHR_CHECK(!u.full(), "the file reported full with one slot still free");
    u.commit(alloc_in(0x803u, false, 25u), "allocate 3");

    u.begin(In{});
    MSHR_CHECK(u.full(),
               "alloc_full was clear on an IDLE cycle over a full file — it "
               "must not be qualified by alloc_valid_q");
    u.commit(In{}, "file full, nothing presented");

    // §5.3.1's registered-file rule at its tightest point: the release is
    // presented on this cycle, and the file is STILL full on this cycle. That
    // is the extra `MSHR_FULL` cycle the spec calls out by name.
    u.begin(rel_in(2));
    MSHR_CHECK(u.full(),
               "alloc_full dropped on the cycle a release was PRESENTED — a "
               "slot freed this cycle must not be reusable this cycle");
    u.commit(rel_in(2), "release slot 2");

    u.begin(In{});
    MSHR_CHECK(!u.full(), "alloc_full did not drop the cycle after the release");
    u.commit(In{}, "the slot is free");

    // And the freed slot is the one the next allocation takes — the ascending
    // scan, not a round-robin.
    u.tick(alloc_in(0x804u, false, 26u), "allocate into the freed slot");
    u.tick_idle("result");
    MSHR_CHECK(static_cast<int>(u.dut.alloc_idx_q) == 2,
               "the allocation did not take the lowest free slot");
}

TEST_CASE("l1_mshr: full occupancy with merges still landing into the last slot",
          "[rtl][l1_mshr]") {
    Unit u;
    const uint32_t L = 0x900u;
    // Three live entries on one chain, then a fourth merge fills the file. A
    // merge is still an allocation: §5.3.1 says secondary allocation adds no
    // stall condition beyond MSHR_FULL, so it lands exactly while a slot is
    // free and not once the file is full.
    u.tick(alloc_in(L, true, 27u), "primary");
    u.tick(alloc_in(L, false, 28u), "secondary 1");
    u.tick(alloc_in(L, false, 29u), "secondary 2");
    const In s3 = alloc_in(L, false, 30u);
    u.begin(s3);
    MSHR_CHECK(!u.full(), "the file reported full with one slot still free");
    u.commit(s3, "secondary 3 into the last slot");
    u.begin(In{});
    MSHR_CHECK(static_cast<int>(u.dut.alloc_idx_q) == 3,
               "the fourth merge did not take the last slot");
    MSHR_CHECK(u.dut.alloc_secondary_q != 0,
               "the fourth merge was not reported as a secondary");
    MSHR_CHECK(u.full(), "the file did not report full after the fourth entry");
    MSHR_CHECK(static_cast<uint32_t>(u.dut.active_q) == 0xFu,
               "not every entry is active at full occupancy");
    u.commit(In{}, "full occupancy");

    // Draining the chain returns capacity one entry at a time, and every
    // promotion is visible in the candidate two cycles after its predecessor's
    // release (one for the file, one for the rank).
    u.tick(rel_in(0), "the primary's own drain completes");
    u.tick_idle("file commits");
    u.tick_idle("rank republishes");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 1, "wrong chain head");
    u.tick(rel_in(1), "drain S1");
    u.tick_idle("file commits");
    u.tick_idle("rank republishes");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 2, "wrong chain head");
    u.tick(rel_in(2), "drain S2");
    u.tick_idle("file commits");
    u.tick_idle("rank republishes");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 3, "wrong chain head");
    MSHR_CHECK(u.dut.drain_last_q != 0, "the final entry was not marked last");
    u.tick(rel_in(3), "drain S3");
    u.tick_idle("file commits");
    u.tick_idle("rank republishes");
    MSHR_CHECK(u.dut.drain_valid_q == 0, "a candidate survived an empty file");
    MSHR_CHECK(!u.full(), "the file still reported full when empty");
}

TEST_CASE("l1_mshr: two independent chains coexist and the lower index leads",
          "[rtl][l1_mshr]") {
    Unit u;
    // Two lines, two chains. The candidate is the lowest-index chain HEAD, so
    // once both primaries are gone the lower-indexed secondary is offered
    // first — a unit that scanned per line, or that stored a head pointer,
    // would order these differently.
    u.tick(alloc_in(0xA00u, false, 31u), "chain A primary (slot 0)");
    u.tick(alloc_in(0xA01u, false, 32u), "chain B primary (slot 1)");
    u.tick(alloc_in(0xA01u, false, 33u), "chain B secondary (slot 2)");
    u.tick(alloc_in(0xA00u, true, 34u), "chain A secondary (slot 3)");
    u.tick_idle("settle");
    u.tick(rel_in(1), "chain B's primary drains");
    u.tick_idle("file commits");
    u.tick_idle("rank republishes");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 2,
               "chain B's secondary was not offered once its primary was gone");
    u.tick(rel_in(0), "chain A's primary drains");
    u.tick_idle("file commits");
    u.tick_idle("rank republishes");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 2,
               "the candidate is not the LOWEST-index chain head");
    MSHR_CHECK(u.dut.drain_last_q != 0,
               "chain B's only secondary was not marked last");
    u.tick(rel_in(2), "drain chain B");
    u.tick_idle("file commits");
    u.tick_idle("rank republishes");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 3,
               "chain A's secondary was not offered after chain B drained");
    MSHR_CHECK(u.dut.drain_is_store_q != 0,
               "the candidate's is_store did not travel with it");
}

TEST_CASE("l1_mshr: a released slot re-allocated to a new line starts a fresh "
          "chain", "[rtl][l1_mshr]") {
    Unit u;
    // The successor field of a freed entry is stale by construction; a
    // reallocation must clear it, or the new entry would be reported as
    // chained and its install would set a pin nothing ever clears.
    u.tick(alloc_in(0xB00u, false, 35u), "primary");
    u.tick(alloc_in(0xB00u, false, 36u), "secondary");
    u.tick_idle("settle");
    u.tick(rel_in(0), "the primary's drain completes");
    u.tick(rel_in(1), "the secondary's drain completes");
    u.tick_idle("commit");
    u.tick(alloc_in(0xC00u, false, 37u), "fresh allocation into slot 0");
    u.tick(erd_in(0), "read it");
    u.begin(In{});
    MSHR_CHECK(u.dut.erd_valid_q != 0, "the entry read produced no record");
    MSHR_CHECK(u.dut.erd_chained_q == 0,
               "a freshly allocated entry reported a dependent chain — the "
               "successor field was not cleared at allocation");
    MSHR_CHECK(u.dut.erd_secondary_q == 0,
               "a fresh allocation to an unseen line was marked secondary");
    MSHR_CHECK(u.dut.drain_valid_q == 0,
               "a stale successor link left a phantom chain head behind");
    u.commit(In{}, "record");
}

// ---------------------------------------------------------------------------
// THE PAYLOAD COLUMNS
//
// Control at the allocate, payload over the cycles after it, and a read face
// whose {index, column} the drain owns. The write face carries NO index — it
// lands wherever `alloc_idx_q` points — so every case below is as much about
// WHICH entry a column reached as about the bits in it.
// ---------------------------------------------------------------------------
TEST_CASE("l1_mshr: a store's payload columns are written one per cycle and "
          "read back at {index, column}", "[rtl][l1_mshr]") {
    Unit u;
    u.tick(alloc_in(0xD00u, true, 60u), "store allocate into slot 0");

    // The burst: one column per cycle over the four cycles AFTER the allocate,
    // which is the window `alloc_idx_q` stands on this entry.
    std::array<PayBeat, kPayCols> want{};
    for (int c = 0; c < kPayCols; c++) {
        want[static_cast<size_t>(c)] = make_pay(200u + static_cast<uint32_t>(c));
        In in = pay_wr_in(c, 200u + static_cast<uint32_t>(c));
        u.tick(in, "payload column " + std::to_string(c));
    }

    // THE READ IS COMBINATIONAL: the addressed column stands during the very
    // cycle its address is presented, with no register of its own. A read port
    // that cost a cycle would show the PREVIOUS address's column here.
    for (int c = 0; c < kPayCols; c++) {
        In in = pay_rd_in(0, c);
        u.begin(in);
        for (int w = 0; w < kPayWords; w++) {
            MSHR_CHECK(u.dut.pay_rd_data[w] ==
                           want[static_cast<size_t>(c)][static_cast<size_t>(w)],
                       "column " << c << " word " << w
                                 << " did not read back in the cycle its "
                                    "address was presented");
        }
        u.commit(in, "read column " + std::to_string(c));
    }

    // AND THE CONTROL COLUMN IS UNTOUCHED BY THE BURST — the two planes are
    // separate storage, so a burst that had spilled into the control bank
    // would corrupt the record the drain replays with.
    u.tick(erd_in(0), "read the record");
    In quiet;
    u.begin(quiet);
    MSHR_CHECK(u.dut.erd_valid_q != 0, "the entry read produced no record");
    const Meta ctl = make_meta(60u);
    for (int w = 0; w < kMetaWords; w++) {
        MSHR_CHECK(u.dut.erd_meta_q[w] == ctl[static_cast<size_t>(w)],
                   "erd_meta_q word " << w
                                      << " moved while the payload columns "
                                         "were being written");
    }
    u.commit(quiet, "record after the burst");
}

TEST_CASE("l1_mshr: a payload column write lands on the LAST allocate's index",
          "[rtl][l1_mshr]") {
    Unit u;
    // Two entries, two bursts, distinct patterns. The write face has no index
    // of its own, so a decode that used the free-slot PICK instead of the
    // registered allocate index would put the second burst in the wrong entry
    // — and, on the allocate cycle itself, would write an entry that does not
    // exist yet.
    u.tick(alloc_in(0xE00u, true, 61u), "store allocate into slot 0");
    for (int c = 0; c < kPayCols; c++) {
        u.tick(pay_wr_in(c, 300u + static_cast<uint32_t>(c)),
               "slot 0 column " + std::to_string(c));
    }
    u.tick(alloc_in(0xE01u, true, 62u), "store allocate into slot 1");
    for (int c = 0; c < kPayCols; c++) {
        u.tick(pay_wr_in(c, 400u + static_cast<uint32_t>(c)),
               "slot 1 column " + std::to_string(c));
    }

    for (int e = 0; e < 2; e++) {
        const uint32_t base = (e == 0) ? 300u : 400u;
        for (int c = 0; c < kPayCols; c++) {
            In in = pay_rd_in(e, c);
            u.begin(in);
            const PayBeat want = make_pay(base + static_cast<uint32_t>(c));
            for (int w = 0; w < kPayWords; w++) {
                MSHR_CHECK(u.dut.pay_rd_data[w] == want[static_cast<size_t>(w)],
                           "entry " << e << " column " << c << " word " << w
                                    << " holds another entry's burst");
            }
            u.commit(in, "readback");
        }
    }
}

TEST_CASE("l1_mshr: a column write disturbs no other column of its entry",
          "[rtl][l1_mshr]") {
    Unit u;
    u.tick(alloc_in(0xE10u, true, 63u), "store allocate into slot 0");
    for (int c = 0; c < kPayCols; c++) {
        u.tick(pay_wr_in(c, 500u + static_cast<uint32_t>(c)),
               "first burst column " + std::to_string(c));
    }
    // Release and re-allocate the same slot, then write ONE column. The other
    // three must still hold the first burst: the write decode is a one-hot
    // shift of the beat index, and nothing clears a column at allocation.
    u.tick(rel_in(0), "release slot 0");
    u.tick_idle("commit");
    u.tick(alloc_in(0xE11u, true, 64u), "re-allocate slot 0");
    u.tick(pay_wr_in(1, 999u), "rewrite only column 1");

    for (int c = 0; c < kPayCols; c++) {
        In in = pay_rd_in(0, c);
        u.begin(in);
        const PayBeat want =
            (c == 1) ? make_pay(999u) : make_pay(500u + static_cast<uint32_t>(c));
        for (int w = 0; w < kPayWords; w++) {
            MSHR_CHECK(u.dut.pay_rd_data[w] == want[static_cast<size_t>(w)],
                       "column " << c << " word " << w
                                 << " moved when a different column was "
                                    "written");
        }
        u.commit(in, "selective readback");
    }
}

TEST_CASE("l1_mshr: the payload read follows its own index while another "
          "entry's burst is in flight", "[rtl][l1_mshr]") {
    Unit u;
    // The read face is the DRAIN's, presented by the controller from the index
    // its array command rank captured — deliberately not the always-published
    // candidate, which can move mid-replay. From this unit's side that is one
    // property: the read is addressed by `pay_rd_idx` and by nothing else,
    // including the entry a write burst is filling on the very same cycles.
    u.tick(alloc_in(0xE20u, true, 65u), "store allocate into slot 0");
    for (int c = 0; c < kPayCols; c++) {
        u.tick(pay_wr_in(c, 600u + static_cast<uint32_t>(c)),
               "slot 0 column " + std::to_string(c));
    }
    u.tick(alloc_in(0xE21u, true, 66u), "store allocate into slot 1");

    // Slot 1's burst runs while slot 0's columns are read, one per cycle, in
    // the order a replay would take them.
    for (int c = 0; c < kPayCols; c++) {
        In in = pay_wr_in(c, 700u + static_cast<uint32_t>(c));
        in.pay_rd_idx = 0;
        in.pay_rd_beat = c;
        u.begin(in);
        const PayBeat want = make_pay(600u + static_cast<uint32_t>(c));
        for (int w = 0; w < kPayWords; w++) {
            MSHR_CHECK(u.dut.pay_rd_data[w] == want[static_cast<size_t>(w)],
                       "the replay of entry 0 column " << c << " word " << w
                           << " picked up the burst filling entry 1");
        }
        u.commit(in, "concurrent read/write");
    }
}

TEST_CASE("l1_mshr: randomized command sweep", "[rtl][l1_mshr]") {
    Unit u;
    std::mt19937 rng(0xB0FFEDu);
    // A small line pool so merges actually happen, and a fill/release policy
    // that keeps the file cycling through every occupancy.
    const std::array<uint32_t, 5> line_pool = {0x10u, 0x11u, 0x12u, 0x13u,
                                               0x14u};

    // Per-id beat bookkeeping: a primary's fetch returns exactly LINE_BEATS
    // beats in ascending order under its own id, and no second line starts for
    // an id whose first is unreleased (§5.3.4's id uniqueness).
    std::array<bool, kEntries> fetching{};
    std::array<int, kEntries> next_beat{};

    // The payload burst in flight, if any. A burst belongs to the LAST
    // allocate and the face carries no index, so the sweep holds allocates off
    // for its duration — the same spacing §5.3's client cadence gives the real
    // controller for free.
    int pay_left = 0;
    int pay_col = 0;
    uint32_t pay_seed = 0;

    constexpr int64_t kCycles = 1200;
    int64_t pay_writes = 0;
    int64_t pay_reads_checked = 0;
    int64_t allocs = 0;
    int64_t merges = 0;
    int64_t releases = 0;
    int64_t last_beats = 0;
    int64_t mid_beats = 0;
    int64_t copy_beats = 0;
    int64_t full_cycles = 0;
    int64_t cand_cycles = 0;

    for (int64_t t = 0; t < kCycles; t++) {
        In in;
        int new_primary = -1;

        // A PAYLOAD COLUMN, if a burst is running. It is presented BEFORE the
        // allocate decision so the allocate can be held off for the window.
        if (pay_left > 0) {
            in.pay_wr = true;
            in.pay_wr_beat = pay_col;
            in.pay_wr_data = make_pay(pay_seed + static_cast<uint32_t>(pay_col));
            pay_writes++;
        }

        // The payload READ address, presented unconditionally over the whole
        // {entry, column} space — the read is combinational and has no valid.
        in.pay_rd_idx = static_cast<int>(rng() % kEntries);
        in.pay_rd_beat = static_cast<int>(rng() % kPayCols);
        if (u.ref.pay_written[static_cast<size_t>(in.pay_rd_idx)]
                             [static_cast<size_t>(in.pay_rd_beat)]) {
            pay_reads_checked++;
        }

        // ALLOCATE, only when a slot is free (the unit's input contract). The
        // line is drawn from the pool so the same-line scan fires often.
        if (pay_left == 0 && !u.ref.full() && (rng() % 3u) != 0u) {
            const uint32_t l = line_pool[rng() % line_pool.size()];
            // The `find_chain_tail` invariant: an allocate and a release never
            // name the same LINE on one cycle. The sweep honors it rather than
            // violating it — the discharge is upstream (every release is a
            // drain completion on a resident, pinned line, which hits), not
            // here.
            in = alloc_in(l, (rng() % 2u) == 0u,
                          static_cast<uint32_t>(t) + 1000u);
            allocs++;
            if (u.ref.chain_tail(l) >= 0) {
                merges++;
            } else {
                new_primary = u.ref.free_slot();
            }
        }

        // RELEASE. Every entry is released at its own drain completion, so the
        // sweep releases either the offered chain head or a primary whose
        // fetch has been receipted — the two real completion events.
        if ((rng() % 4u) == 0u) {
            int victim = -1;
            const int cand = u.ref.drain_candidate();
            if (cand >= 0 && (rng() % 2u) == 0u) {
                victim = cand;
            } else {
                for (int i = 0; i < kEntries; i++) {
                    const size_t v = static_cast<size_t>(i);
                    if (u.ref.valid[v] && !u.ref.secondary[v] &&
                        u.ref.fill_ready[v]) {
                        victim = i;
                        break;
                    }
                }
            }
            if (victim >= 0 &&
                !(in.alloc && u.ref.line[static_cast<size_t>(victim)] ==
                                  in.alloc_line)) {
                in.rel = true;
                in.rel_idx = victim;
                releases++;
            }
        }

        // ENTRY READ of any valid slot.
        for (int i = 0; i < kEntries; i++) {
            const int idx = (static_cast<int>(rng() % kEntries) + i) % kEntries;
            if (u.ref.valid[static_cast<size_t>(idx)]) {
                in.erd = true;
                in.erd_idx = idx;
                break;
            }
        }

        // ONE FILL BEAT, either the next beat of an outstanding own-range read
        // or copy-range traffic that must be ignored. A last beat is never
        // presented on the cycle its own entry is released: the receipt
        // precedes the install, which precedes the drain that releases.
        if ((rng() % 2u) == 0u) {
            if ((rng() % 5u) == 0u) {
                in.beat = true;
                in.beat_id = kCopyIdBase + (rng() % 12u);
                in.beat_idx = static_cast<int>(rng() % kLineBeats);
                copy_beats++;
            } else {
                const int start = static_cast<int>(rng() % kEntries);
                for (int k = 0; k < kEntries; k++) {
                    const int i = (start + k) % kEntries;
                    const size_t v = static_cast<size_t>(i);
                    if (!fetching[v]) continue;
                    const bool is_last = (next_beat[v] == kLastBeat);
                    if (is_last && in.rel && in.rel_idx == i) continue;
                    in.beat = true;
                    in.beat_id = static_cast<uint32_t>(i);
                    in.beat_idx = next_beat[v];
                    if (is_last) {
                        last_beats++;
                        fetching[v] = false;
                        next_beat[v] = 0;
                    } else {
                        mid_beats++;
                        next_beat[v]++;
                    }
                    break;
                }
            }
        }

        if (u.ref.full()) full_cycles++;
        if (u.ref.drain_valid) cand_cycles++;
        const bool started_store = in.alloc && in.alloc_is_store;
        u.tick(in, "sweep cycle " + std::to_string(t));

        // The burst walks its columns; a STORE allocate arms the next one, to
        // run over the four cycles this allocate's index stands on.
        if (pay_left > 0) {
            pay_left--;
            pay_col++;
        }
        if (started_store) {
            pay_left = kPayCols;
            pay_col = 0;
            pay_seed = 800u + static_cast<uint32_t>(t);
        }

        // Bookkeeping that follows the commit: a release retires its id's
        // fetch state, and a new primary starts one.
        if (in.rel) {
            const size_t r = static_cast<size_t>(in.rel_idx);
            fetching[r] = false;
            next_beat[r] = 0;
        }
        if (new_primary >= 0) {
            const size_t p = static_cast<size_t>(new_primary);
            fetching[p] = true;
            next_beat[p] = 0;
        }
    }

    // The sweep is only evidence if it actually exercised the populations it
    // exists for.
    MSHR_CHECK(allocs > 150, "the sweep allocated too little: " << allocs);
    MSHR_CHECK(merges > 60, "the sweep merged too rarely: " << merges);
    MSHR_CHECK(releases > 50, "the sweep released too rarely: " << releases);
    MSHR_CHECK(last_beats > 20,
               "the sweep completed too few lines: " << last_beats);
    MSHR_CHECK(mid_beats > 60,
               "the sweep presented too few non-last beats: " << mid_beats);
    MSHR_CHECK(copy_beats > 40,
               "the sweep presented too little copy-range traffic: "
                   << copy_beats);
    MSHR_CHECK(full_cycles > 20,
               "the sweep never ran the file at full occupancy: "
                   << full_cycles);
    MSHR_CHECK(cand_cycles > 50,
               "the sweep rarely had a drain candidate outstanding: "
                   << cand_cycles);
    MSHR_CHECK(pay_writes > 100,
               "the sweep wrote too few payload columns: " << pay_writes);
    MSHR_CHECK(pay_reads_checked > 300,
               "the sweep compared too few payload reads: "
                   << pay_reads_checked);
}
