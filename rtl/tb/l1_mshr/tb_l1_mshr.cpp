// tb_l1_mshr — SMOKE coverage for rtl/core/l1_mshr.sv, the L1 data cache's
// miss-status holding registers (spec §5.3.1: allocation, same-line merging,
// dependent chains, the registered-file rule, the per-MSHR fill buffers, and
// §5.3.4's id-indexed capture). The unit is standalone — no cache controller
// instantiates it — and its exploration window is open, so per rtl/CLAUDE.md
// § Test-authoring timing this is the mechanical smoke gate rather than a
// directed L1 suite: a randomized command sweep against a small self-contained
// reference model, plus directed cases for each lifecycle the module header
// pins. The adversarial ladder — SVA, mutation gates, lockstep against the
// timing model's `MSHRFile` — is authored once the unit settles.
//
// THE REFERENCE is written from the module header and the spec alone, never
// from observed DUT behavior. It carries its own file, its own fill buffers
// and its own copies of every registered output, and it advances by the same
// rule the hardware does: everything a cycle presents resolves against the
// state at the START of that cycle and commits at its end. That ordering —
// not the DUT's structure — is what every scenario below asserts.
//
// ONE PROPERTY IS DELIBERATELY STRUCTURAL RATHER THAN TESTED HERE. §5.3.3's
// deadlock rule (write acks drain unconditionally, even while a fill sits
// captured and undrained) spans this unit and `l1_pin_file`. The half that
// lives here — a captured line is held indefinitely, and holding it blocks
// nothing — is checked below by the "capture the controller ignores" case;
// the half that lives there is `wr_ack_pop = wr_ack_valid_q`, a wire in a
// module that has no fill concept at all. The split is what makes the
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
// read from the DUT: NUM_MSHRS 4, ADDR_W 32, LINE_BYTES 128 (so a 25-bit line
// address and a 1,024-bit line), MEM_ID_W 4, META_W 1,299.
// ---------------------------------------------------------------------------
constexpr int kEntries = 4;
constexpr int kMetaBits = 1299;
constexpr int kMetaWords = (kMetaBits + 31) / 32;
constexpr int kLineWords = 32;
constexpr int kOffBits = 7;
constexpr uint32_t kLineAddrMask = (1u << 25) - 1u;
// §5.3.4: ids at and above NUM_MSHRS name copy-engine line buffers.
constexpr uint32_t kCopyIdBase = kEntries;

using Meta = std::array<uint32_t, kMetaWords>;
using Line = std::array<uint32_t, kLineWords>;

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

Meta make_meta(uint32_t seed) {
    Meta m{};
    for (int w = 0; w < kMetaWords; w++) {
        m[static_cast<size_t>(w)] =
            seed * 2654435761u + static_cast<uint32_t>(w) * 0x9E3779B9u + 1u;
    }
    // The DUT stores exactly kMetaBits, so the reference must mask the same
    // way or the read-back comparison would fail on bits that do not exist.
    const int top_bits = kMetaBits - (kMetaWords - 1) * 32;
    if (top_bits < 32) {
        m[kMetaWords - 1] &= (1u << top_bits) - 1u;
    }
    return m;
}

Line make_line(uint32_t seed) {
    Line l{};
    for (int w = 0; w < kLineWords; w++) {
        l[static_cast<size_t>(w)] =
            seed * 0x85EBCA6Bu + static_cast<uint32_t>(w) * 0xC2B2AE35u + 7u;
    }
    return l;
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

    bool fill = false;
    uint32_t fill_id = 0;
    Line fill_line{};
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
    std::array<bool, kEntries> fill_ready{};
    std::array<Line, kEntries> fline{};
    // Which payload registers have ever been written. Everything in the file
    // is no-reset state qualified by a valid bit, so under `--x-assign unique`
    // an unwritten field is X and comparing it would be comparing noise. The
    // reference tracks the qualifier rather than pretending the DUT holds
    // zeros.
    std::array<bool, kEntries> ever_alloc{};
    std::array<bool, kEntries> ever_fill{};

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
    Line erd_line{};
    bool erd_rec_ok = false;
    bool erd_line_ok = false;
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
            nx.erd_line_ok = ever_fill[u];
            nx.erd_line_addr = line[u];
            nx.erd_is_store = is_store[u];
            nx.erd_secondary = secondary[u];
            nx.erd_chained = next_valid[u];
            nx.erd_meta = meta[u];
            nx.erd_line = fline[u];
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
        if (in.fill && in.fill_id < kCopyIdBase) {
            const size_t f = static_cast<size_t>(in.fill_id);
            nx.fill_ready[f] = true;
            nx.fline[f] = in.fill_line;
            nx.ever_fill[f] = true;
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
        dut.alloc_valid_q = 0;
        dut.alloc_line_addr_q = 0;
        dut.alloc_is_store_q = 0;
        for (int w = 0; w < kMetaWords; w++) dut.alloc_meta_q[w] = 0;
        dut.rel_valid_q = 0;
        dut.rel_idx_q = 0;
        dut.erd_req_valid_q = 0;
        dut.erd_req_idx_q = 0;
        dut.fill_data_valid_q = 0;
        dut.fill_data_id_q = 0;
        for (int w = 0; w < kLineWords; w++) dut.fill_data_q[w] = 0;
    }

    void drive(const In& in) {
        idle_inputs();
        if (in.alloc) {
            dut.alloc_valid_q = 1;
            dut.alloc_line_addr_q = in.alloc_line & kLineAddrMask;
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
        if (in.fill) {
            dut.fill_data_valid_q = 1;
            dut.fill_data_id_q = static_cast<uint8_t>(in.fill_id);
            for (int w = 0; w < kLineWords; w++) {
                dut.fill_data_q[w] = in.fill_line[static_cast<size_t>(w)];
            }
        }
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

    // Present one cycle's inputs, compare every observable against the
    // reference, then advance both. Returns nothing: a mismatch fails.
    void tick(const In& in, const std::string& label) {
        drive(in);
        present();
        check_all(label);
        advance();
        ref.step(in);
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
        if (ref.erd_valid && ref.erd_line_ok) {
            for (int w = 0; w < kLineWords; w++) {
                MSHR_CHECK(dut.erd_line_q[w] == ref.erd_line[static_cast<size_t>(w)],
                           label << ": erd_line_q word " << w << " mismatch");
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
        uint32_t want_ready = 0;
        uint32_t want_active = 0;
        for (int i = 0; i < kEntries; i++) {
            if (ref.fill_ready[static_cast<size_t>(i)]) want_ready |= (1u << i);
            if (ref.valid[static_cast<size_t>(i)]) want_active |= (1u << i);
        }
        MSHR_CHECK(static_cast<uint32_t>(dut.fill_ready_q) == want_ready,
                   label << ": fill_ready_q was "
                         << static_cast<uint32_t>(dut.fill_ready_q) << ", want "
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
In fill_in(uint32_t id, uint32_t seed) {
    In in;
    in.fill = true;
    in.fill_id = id;
    in.fill_line = make_line(seed);
    return in;
}

}  // namespace

TEST_CASE("l1_mshr: reset leaves the file empty and nothing outstanding",
          "[rtl][l1_mshr]") {
    Unit u;
    for (int k = 0; k < 4; k++) {
        u.tick_idle("post-reset idle");
    }
    MSHR_CHECK(!u.full(), "post-reset: alloc_full asserted on an empty file");
}

TEST_CASE("l1_mshr: a primary allocation takes slot 0 and issues the fetch",
          "[rtl][l1_mshr]") {
    Unit u;
    // The result and the external read request both stand one cycle after the
    // presentation cycle — the same cycle the timing model's registered
    // request slot delivers, so the miss->fetch path carries no divergence.
    u.tick(alloc_in(0x01234u, false, 11u), "primary allocate");
    u.tick_idle("allocate result cycle");
    // And the record is readable through the entry port.
    u.tick(erd_in(0), "entry read request");
    u.tick_idle("entry read response");
}

TEST_CASE("l1_mshr: a different line does not merge", "[rtl][l1_mshr]") {
    Unit u;
    u.tick(alloc_in(0x100u, false, 1u), "first line");
    u.tick(alloc_in(0x101u, true, 2u), "second line");
    u.tick_idle("settle");
    // Two primaries, two fetches, no chain: the drain candidate stays empty
    // because neither entry is a secondary.
    u.tick_idle("no chain exists");
}

TEST_CASE("l1_mshr: same-line misses merge onto the chain tail in order",
          "[rtl][l1_mshr]") {
    Unit u;
    const uint32_t L = 0x2ABCDu;
    u.tick(alloc_in(L, true, 3u), "primary store miss");
    u.tick(alloc_in(L, false, 4u), "first secondary");
    u.tick(alloc_in(L, false, 5u), "second secondary");
    u.tick_idle("settle");
    // The chain is P -> S1 -> S2, so no secondary is drainable while the
    // primary is still valid: the head-detection scan sees S1 pointed at.
    MSHR_CHECK(u.dut.drain_valid_q == 0,
               "a secondary was offered for drain while its primary was still "
               "outstanding");
    // The primary's record says its chain is non-empty — the term §5.3.1's
    // chain pin is computed from.
    u.tick(erd_in(0), "read the primary");
    u.tick_idle("primary record");
    MSHR_CHECK(u.dut.erd_chained_q != 0,
               "erd_chained_q was clear for a primary with a dependent chain");
}

TEST_CASE("l1_mshr: the chain drains one entry per cycle, head first",
          "[rtl][l1_mshr]") {
    Unit u;
    const uint32_t L = 0x30000u;
    u.tick(alloc_in(L, false, 6u), "primary");
    u.tick(alloc_in(L, false, 7u), "secondary 1");
    u.tick(alloc_in(L, false, 8u), "secondary 2");
    u.tick_idle("settle");

    // The primary is freed at its install. From the next cycle S1 heads the
    // chain, and the candidate rank offers it one cycle after that.
    u.tick(rel_in(0), "free the primary");
    u.tick_idle("file commits the free");
    MSHR_CHECK(u.dut.drain_valid_q != 0,
               "no drain candidate one cycle after the primary was freed");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 1,
               "the drain candidate was not the chain head");
    MSHR_CHECK(u.dut.drain_last_q == 0,
               "drain_last_q asserted for a candidate with a successor — the "
               "chain pin would clear one entry early");

    // Draining S1 promotes S2, and S2 IS the last: draining it is what clears
    // the chain pin.
    u.tick(rel_in(1), "drain the head secondary");
    u.tick_idle("file commits");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 2,
               "the successor was not promoted to chain head");
    MSHR_CHECK(u.dut.drain_last_q != 0,
               "drain_last_q was clear for the final entry of the chain");

    u.tick(rel_in(2), "drain the last secondary");
    u.tick_idle("file commits");
    MSHR_CHECK(u.dut.drain_valid_q == 0,
               "a drain candidate survived the end of the chain");
}

TEST_CASE("l1_mshr: a secondary issues no external fetch", "[rtl][l1_mshr]") {
    Unit u;
    const uint32_t L = 0x40000u;
    u.drive(alloc_in(L, false, 9u));
    u.present();
    u.advance();
    u.ref.step(alloc_in(L, false, 9u));
    // The primary's fetch stands this cycle.
    u.idle_inputs();
    u.present();
    MSHR_CHECK(u.dut.rd_req_valid_q != 0, "a primary allocation issued no fetch");
    u.advance();
    u.ref.step(In{});

    u.tick(alloc_in(L, false, 10u), "secondary allocate");
    u.idle_inputs();
    u.present();
    MSHR_CHECK(u.dut.rd_req_valid_q == 0,
               "a SECONDARY allocation issued an external fetch — it must "
               "inherit the primary's");
    MSHR_CHECK(u.dut.alloc_secondary_q != 0,
               "alloc_secondary_q was clear for a same-line merge");
    u.advance();
    u.ref.step(In{});
}

TEST_CASE("l1_mshr: a fill is captured by response id and held indefinitely",
          "[rtl][l1_mshr]") {
    Unit u;
    u.tick(alloc_in(0x500u, false, 12u), "allocate id 0");
    u.tick(alloc_in(0x501u, false, 13u), "allocate id 1");
    u.tick_idle("settle");

    // Capture for id 1 while the controller is doing something else entirely.
    // The receipt must NOT be up on the presenting cycle: the capture commits
    // at that cycle's edge, exactly like a tag install.
    const In cap1 = fill_in(1u, 21u);
    u.drive(cap1);
    u.present();
    MSHR_CHECK((u.dut.fill_ready_q & 0x2u) == 0,
               "fill_ready_q asserted on the presenting cycle — the capture "
               "commits at that cycle's edge, not before it");
    u.check_all("capture id 1");
    u.advance();
    u.ref.step(cap1);
    // THE CAPTURE THE CONTROLLER IGNORES: many cycles of unrelated traffic,
    // and the receipt and the payload must both survive all of it.
    for (int k = 0; k < 12; k++) {
        u.tick_idle("ignored-capture idle " + std::to_string(k));
        MSHR_CHECK((u.dut.fill_ready_q & 0x2u) != 0,
                   "a captured fill's receipt was lost while the controller "
                   "ignored it");
    }
    u.tick(alloc_in(0x502u, true, 14u), "unrelated allocation during the hold");
    u.tick(erd_in(0), "unrelated entry read during the hold");
    u.tick_idle("settle");
    MSHR_CHECK((u.dut.fill_ready_q & 0x2u) != 0,
               "a captured fill's receipt did not survive unrelated traffic");

    // Now read it: the payload must be byte-for-byte what was presented.
    u.tick(erd_in(1), "read the captured line");
    u.tick_idle("captured line stands");

    // Releasing the entry retires the receipt.
    u.tick(rel_in(1), "release the filled entry");
    u.tick_idle("release commits");
    MSHR_CHECK((u.dut.fill_ready_q & 0x2u) == 0,
               "fill_ready_q survived the release of its entry");
}

TEST_CASE("l1_mshr: copy-engine ids pass by untouched", "[rtl][l1_mshr]") {
    Unit u;
    u.tick(alloc_in(0x600u, false, 15u), "allocate id 0");
    u.tick_idle("settle");
    // §5.3.4: ids in [NUM_MSHRS, NUM_MSHRS + copy_engine_max_inflight) name
    // copy-engine line buffers. Presenting one must change nothing at all
    // here — not the receipts, not the buffers, not the file.
    for (uint32_t id = kCopyIdBase; id < kCopyIdBase + 8u; id++) {
        u.tick(fill_in(id, 100u + id), "copy-range fill id " + std::to_string(id));
        MSHR_CHECK(u.dut.fill_ready_q == 0,
                   "a copy-engine id set an MSHR fill receipt");
    }
    // And a real capture still works afterwards.
    u.tick(fill_in(0u, 31u), "own-range capture after copy traffic");
    u.tick_idle("settle");
    MSHR_CHECK((u.dut.fill_ready_q & 0x1u) != 0,
               "the own-range capture was lost");
    u.tick(erd_in(0), "read it back");
    u.tick_idle("payload stands");
}

TEST_CASE("l1_mshr: a slot freed this cycle is not reusable until the next",
          "[rtl][l1_mshr]") {
    Unit u;
    // Fill the file.
    u.tick(alloc_in(0x700u, false, 16u), "allocate 0");
    u.tick(alloc_in(0x701u, false, 17u), "allocate 1");
    u.tick(alloc_in(0x702u, false, 18u), "allocate 2");
    u.tick(alloc_in(0x703u, false, 19u), "allocate 3");
    u.tick_idle("file full");
    MSHR_CHECK(u.full(), "a full file did not report MSHR_FULL");

    // §5.3.1's registered-file rule, at its tightest point: the release is
    // presented on this cycle, and the file is STILL full on this cycle. That
    // is the extra `MSHR_FULL` cycle the spec calls out by name.
    u.drive(rel_in(2));
    u.present();
    MSHR_CHECK(u.full(),
               "alloc_full dropped on the cycle a release was PRESENTED — a "
               "slot freed this cycle must not be reusable this cycle");
    u.advance();
    u.ref.step(rel_in(2));

    u.idle_inputs();
    u.present();
    MSHR_CHECK(!u.full(), "alloc_full did not drop the cycle after the release");
    u.advance();
    u.ref.step(In{});

    // And the freed slot is the one the next allocation takes — the ascending
    // scan, not a round-robin.
    u.tick(alloc_in(0x704u, false, 20u), "allocate into the freed slot");
    u.tick_idle("result");
    MSHR_CHECK(static_cast<int>(u.dut.alloc_idx_q) == 2,
               "the allocation did not take the lowest free slot");
}

TEST_CASE("l1_mshr: full occupancy with merges still landing into the last slot",
          "[rtl][l1_mshr]") {
    Unit u;
    const uint32_t L = 0x800u;
    // Three live entries on one chain, then a fourth merge fills the file. A
    // merge is still an allocation: §5.3.1 says secondary allocation adds no
    // stall condition beyond MSHR_FULL, so it lands exactly while a slot is
    // free and not once the file is full.
    u.tick(alloc_in(L, true, 21u), "primary");
    u.tick(alloc_in(L, false, 22u), "secondary 1");
    u.tick(alloc_in(L, false, 23u), "secondary 2");
    u.present();
    MSHR_CHECK(!u.full(), "the file reported full with one slot still free");
    u.tick(alloc_in(L, false, 24u), "secondary 3 into the last slot");
    u.tick_idle("settle");
    MSHR_CHECK(u.full(), "the file did not report full after the fourth entry");
    MSHR_CHECK(static_cast<uint32_t>(u.dut.active_q) == 0xFu,
               "not every entry is active at full occupancy");

    // Draining the chain returns capacity one entry at a time, and every
    // promotion is visible in the candidate.
    u.tick(rel_in(0), "free the primary");
    u.tick_idle("commit");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 1, "wrong chain head");
    u.tick(rel_in(1), "drain S1");
    u.tick_idle("commit");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 2, "wrong chain head");
    u.tick(rel_in(2), "drain S2");
    u.tick_idle("commit");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 3, "wrong chain head");
    MSHR_CHECK(u.dut.drain_last_q != 0, "the final entry was not marked last");
    u.tick(rel_in(3), "drain S3");
    u.tick_idle("commit");
    MSHR_CHECK(u.dut.drain_valid_q == 0, "a candidate survived an empty file");
    MSHR_CHECK(!u.full(), "the file still reported full when empty");
}

TEST_CASE("l1_mshr: two independent chains coexist and the lower index leads",
          "[rtl][l1_mshr]") {
    Unit u;
    // Two lines, two chains. The candidate is the lowest-index chain HEAD, so
    // once both primaries are freed the lower-indexed secondary is offered
    // first — a unit that scanned per line, or that stored a head pointer,
    // would order these differently.
    u.tick(alloc_in(0x900u, false, 25u), "chain A primary (slot 0)");
    u.tick(alloc_in(0x901u, false, 26u), "chain B primary (slot 1)");
    u.tick(alloc_in(0x901u, false, 27u), "chain B secondary (slot 2)");
    u.tick(alloc_in(0x900u, true, 28u), "chain A secondary (slot 3)");
    u.tick_idle("settle");
    u.tick(rel_in(1), "free chain B's primary");
    u.tick_idle("commit");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 2,
               "chain B's secondary was not offered once its primary was freed");
    u.tick(rel_in(0), "free chain A's primary");
    u.tick_idle("commit");
    MSHR_CHECK(static_cast<int>(u.dut.drain_idx_q) == 2,
               "the candidate is not the LOWEST-index chain head");
    u.tick(rel_in(2), "drain chain B");
    u.tick_idle("commit");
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
    u.tick(alloc_in(0xA00u, false, 29u), "primary");
    u.tick(alloc_in(0xA00u, false, 30u), "secondary");
    u.tick_idle("settle");
    u.tick(rel_in(0), "free the primary");
    u.tick(rel_in(1), "drain the secondary");
    u.tick_idle("commit");
    u.tick(alloc_in(0xB00u, false, 31u), "fresh allocation into slot 0");
    u.tick(erd_in(0), "read it");
    u.tick_idle("record");
    MSHR_CHECK(u.dut.erd_chained_q == 0,
               "a freshly allocated entry reported a dependent chain — the "
               "successor field was not cleared at allocation");
    MSHR_CHECK(u.dut.erd_secondary_q == 0,
               "a fresh allocation to an unseen line was marked secondary");
}

TEST_CASE("l1_mshr: randomized command sweep", "[rtl][l1_mshr]") {
    Unit u;
    std::mt19937 rng(0xB0FFEDu);
    // A small line pool so merges actually happen, and a fill/release policy
    // that keeps the file cycling through every occupancy.
    const std::array<uint32_t, 5> line_pool = {0x10u, 0x11u, 0x12u, 0x13u,
                                               0x14u};

    constexpr int64_t kCycles = 900;
    int64_t allocs = 0;
    int64_t merges = 0;
    int64_t releases = 0;
    int64_t captures = 0;
    int64_t full_cycles = 0;

    for (int64_t t = 0; t < kCycles; t++) {
        In in;

        // ALLOCATE, only when a slot is free (the unit's input contract). The
        // line is drawn from the pool so the same-line scan fires often.
        if (!u.ref.full() && (rng() % 3u) != 0u) {
            const uint32_t l = line_pool[rng() % line_pool.size()];
            // The `find_chain_tail` invariant: an allocate and a release never
            // name the same LINE on one cycle. The sweep honors it rather than
            // violating it — the discharge is upstream (l1_tag_array's refusal
            // and the resident-line hit path), not here.
            in = alloc_in(l, (rng() % 2u) == 0u,
                          static_cast<uint32_t>(t) + 1000u);
            allocs++;
            if (u.ref.chain_tail(l) >= 0) merges++;
        }

        // RELEASE: prefer the chain head the unit is offering, otherwise a
        // primary whose fill has been captured — the two real release events.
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

        // FILL for an outstanding primary that has not been captured, plus
        // copy-range traffic that must be ignored.
        if ((rng() % 3u) == 0u) {
            if ((rng() % 5u) == 0u) {
                in.fill = true;
                in.fill_id = kCopyIdBase + (rng() % 8u);
                in.fill_line = make_line(static_cast<uint32_t>(t) + 5000u);
            } else {
                for (int i = 0; i < kEntries; i++) {
                    const size_t v = static_cast<size_t>(i);
                    if (u.ref.valid[v] && !u.ref.secondary[v] &&
                        !u.ref.fill_ready[v]) {
                        in.fill = true;
                        in.fill_id = static_cast<uint32_t>(i);
                        in.fill_line =
                            make_line(static_cast<uint32_t>(t) + 2000u);
                        captures++;
                        break;
                    }
                }
            }
        }

        if (u.ref.full()) full_cycles++;
        u.tick(in, "sweep cycle " + std::to_string(t));
    }

    // The sweep is only evidence if it actually exercised the populations it
    // exists for.
    MSHR_CHECK(allocs > 150, "the sweep allocated too little: " << allocs);
    MSHR_CHECK(merges > 60, "the sweep merged too rarely: " << merges);
    MSHR_CHECK(releases > 50, "the sweep released too rarely: " << releases);
    MSHR_CHECK(captures > 30, "the sweep captured too few fills: " << captures);
    MSHR_CHECK(full_cycles > 20,
               "the sweep never ran the file at full occupancy: "
                   << full_cycles);
}
