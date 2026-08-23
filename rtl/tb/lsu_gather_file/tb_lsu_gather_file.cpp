// tb_lsu_gather_file — SMOKE coverage for rtl/core/lsu_gather_file.sv, the
// per-warp load gather buffer file (spec §5.2.1). The unit is standalone — no
// coalescer and no writeback arbiter exist in RTL yet, so the TB stands in for
// both — and its exploration window is open, so per rtl/CLAUDE.md
// § Test-authoring timing this is the mechanical smoke gate rather than a
// directed L1 suite: directed cases for each clause the module header states
// outright, plus a randomized sweep. SVA, mutation arms and L2/L3 are authored
// once the unit settles.
//
// THE REFERENCE is a complete cycle-accurate mirror of the unit written from
// the spec, the module header and `prim_ram_sdp_be`'s artifact 4 — never from
// observed DUT behavior. It models four things the DUT models:
//
//   1. The per-buffer control state (§5.2.1's table minus `values` and
//      `filled_count`): busy, dest_reg, expected_mask latched at claim, and
//      slot_valid accumulating fills.
//   2. The value RAM as NUM_WARPS rows of 32 words, written ONE BEAT AT A TIME
//      under the beat's serve mask placed at its phase, power-up zeros,
//      contents surviving reset (BRAM has none).
//   3. The RAM's READ PATH REGISTERS exactly as the wrapper documents them —
//      `rd_s1` behind the registered address, `rd_s2` gated by the pipelined
//      read enable — which is what makes the two-cycle latency and the
//      "rdata_q holds while ren is low" clause checkable rather than assumed.
//      The unit's writeback data face IS that output register, so a DUT that
//      copied the row into flops and a DUT that leaned on the hold clause are
//      indistinguishable here only while the clause holds — which is the
//      point.
//   4. The presentation sequencer: the round-robin pick IN ITS OWN CYCLE (the
//      winner is registered before the read address and the metadata mux read
//      it), the read, the held request, the release on accept, and the pointer
//      advancing on a real accept and on nothing else.
//
// A FILL IS A RUN OF BEATS ENDING ON ITS CONTROL PULSE, and this TB stands in
// for the L1's §5.3 phased walk: it drives one beat per cycle — one per phase,
// EMPTY PHASES INCLUDED, since the walk has no early exit and an all-clear
// byte-enable write is a defined no-op — with the last beat sharing its cycle
// with `wb_valid_q`. Every scenario's timing is therefore stated against the
// CONTROL PULSE — the beats before it write the RAM and nothing else, so
// completion is one event whatever the run's length.
//
// Every output is compared against that mirror on EVERY cycle of every
// scenario, so a scenario's job is only to drive the cycle patterns the
// contract makes claims about. The two claims worth naming, because a mirror
// alone would not force them to be exercised:
//
//   - COMPLETION -> REQUEST IS EXACTLY +3 (the registered divergence from the
//     timing model): pick, read issue, read in flight, valid. Pinned as an
//     equality, not a bound: a DUT one cycle slower or faster fails.
//   - THE x0 DROP DOES NOT PAY THE PICK CYCLE. It is released at completion+1
//     — it traverses no selection network — so the drop and the writeback
//     request are pinned at DIFFERENT latencies off the same event, and a DUT
//     that routed the drop through the sequencer fails the x0 run below.
//   - THE x0 DROP DOES NOT ADVANCE THE POINTER (§5.2.1). Pinned by ORDERING —
//     an x0 buffer between two real ones changes which real load retires
//     first if the pointer moves, so the scenario reads the fairness order,
//     not merely the absence of a request.
//   - THE x0 DROP PUBLISHES ITS COMPLETION (§4.3/§8). The drop is one of the
//     two events that end a live-lane load's entry, and it is the one with no
//     writeback to be seen at: `gxd_valid_q` / `gxd_warp_q` is therefore the
//     only thing standing between an `x0` load and a permanently leaked
//     LSU-outstanding count. It is pinned as a one-cycle pulse COINCIDENT with
//     the release, on the drop's own cycle, naming the dropped row's warp —
//     and, just as sharply, as SILENT for every load that retires through the
//     writeback face instead, since a spurious pulse double-decrements.
//
// PRODUCER OBLIGATIONS. §5.2.1's faces are unguarded, so this TB owns them:
// it never claims a busy warp, never fills a complete buffer or a lane twice,
// never fills outside the claimed expected mask, never lets two fills' beats
// interleave, and never accepts while no request is up. The helpers below
// enforce that against the reference and FAIL the test if a scenario would
// violate it — an illegal stimulus is a broken test, not a DUT bug.
#include "catch.hpp"

#include "Vlsu_gather_file.h"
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
// LANES 32, WORD_W 32, NUM_WARPS 8 (lsu_pkg), ENTRIES 4, CLIENT_TAG_W 16.
//
// A BUFFER IS A ROW = {warp, entry} = warp * ENTRIES + entry. Every per-buffer
// structure in the DUT — the busy vector, the control state, the value RAM's
// rows and the round-robin pick — is indexed that way, and the tag carries both
// fields (THE TAG CONVENTION). The scenarios below name a warp and an entry;
// most of them use entry 0 because what they pin is not entry-dependent, and
// the randomized sweep is what drives the whole row space.
// ---------------------------------------------------------------------------
constexpr uint32_t kLanes = 32;
constexpr uint32_t kBeatLanes = 8;
constexpr uint32_t kBeats = kLanes / kBeatLanes;
constexpr uint32_t kBeatLaneMask = (1u << kBeatLanes) - 1u;
constexpr uint32_t kWarps = 8;
constexpr uint32_t kWarpMask = kWarps - 1u;
constexpr uint32_t kEntries = 4;
constexpr uint32_t kEntryMask = kEntries - 1u;
constexpr uint32_t kRows = kWarps * kEntries;
constexpr uint32_t kRowMask = kRows - 1u;
constexpr uint32_t kFullMask = 0xFFFFFFFFu;

// The flat row index, and the busy-vector bit that names it.
constexpr uint32_t row_of(uint32_t warp, uint32_t entry) {
    return warp * kEntries + entry;
}
constexpr uint32_t row_bit(uint32_t warp, uint32_t entry) {
    return 1u << row_of(warp, entry);
}

using Row = std::array<uint32_t, kLanes>;
using BeatWords = std::array<uint32_t, kBeatLanes>;

// One Catch2 assertion per call: a scenario body that checked nothing is then
// visibly different from one that passed, which a bare FAIL-on-failure macro
// cannot show (it reports zero assertions either way).
#define GB_CHECK(cond, msg)            \
    do {                               \
        const bool gb_ok = (cond);     \
        if (!gb_ok) {                  \
            FAIL(msg);                 \
        }                              \
        REQUIRE(gb_ok);                \
    } while (0)

// A distinctive word per (row, lane, generation), so a value that landed in
// the wrong row — a neighbouring warp's OR a neighbouring entry of the same
// warp's — the wrong lane, or came from a previous load is not mistakable for
// the right one.
uint32_t make_word(uint32_t row, uint32_t lane, uint32_t gen) {
    return (row * 0x01000000u) ^ (lane * 0x00010000u) ^ (gen * 0x9E3779B9u) ^
           0xA5A50000u ^ (lane + 1u);
}

Row make_row(uint32_t row, uint32_t gen) {
    Row r{};
    for (uint32_t l = 0; l < kLanes; l++) {
        r[l] = make_word(row, l, gen);
    }
    return r;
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
// What the TB drives on one cycle. Everything defaults to idle.
// ---------------------------------------------------------------------------
struct Stim {
    bool claim = false;
    uint32_t claim_warp = 0;
    uint32_t claim_entry = 0;
    uint32_t claim_dest = 0;
    uint32_t claim_mask = kFullMask;

    // The fill's CONTROL pulse: the completion event, on the run's last beat.
    bool fill = false;
    uint32_t fill_warp = 0;
    uint32_t fill_entry = 0;
    uint32_t fill_mask = 0;

    // The fill's DATA beat: one byte-enabled RAM write.
    bool beat = false;
    uint32_t beat_warp = 0;
    uint32_t beat_entry = 0;
    uint32_t beat_phase = 0;
    uint32_t beat_srv = 0;         // beat-local, kBeatLanes bits
    bool beat_last = false;
    BeatWords beat_data{};

    bool accept = false;
};

// One beat of a fill's run: which phase it places and which of that phase's
// lanes it serves.
struct Beat {
    uint32_t phase = 0;
    uint32_t srv = 0;
};

// The §5.3 walk at its floor: one beat per phase, in ascending phase order,
// EMPTY PHASES INCLUDED. `split` re-serializes each non-empty phase into two
// beats, which is what a phase straddling two quarters costs in the L1 — from
// this unit's side the only difference is a second write with the other half of
// the serve bits.
std::vector<Beat> beats_of(uint32_t mask, bool split) {
    std::vector<Beat> out;
    for (uint32_t p = 0; p < kBeats; p++) {
        const uint32_t srv = (mask >> (p * kBeatLanes)) & kBeatLaneMask;
        if (split && srv != 0u) {
            const uint32_t lo = srv & (~srv + 1u);   // the lowest served lane
            const uint32_t hi = srv & ~lo;
            out.push_back({p, lo});
            out.push_back({p, hi});
        } else {
            out.push_back({p, srv});
        }
    }
    return out;
}

enum RefState { REF_IDLE = 0, REF_PICK = 1, REF_READ = 2, REF_PRESENT = 3 };

// ---------------------------------------------------------------------------
// The reference: a cycle-accurate mirror (see the header). Every field here
// corresponds to a named piece of DUT state, and nothing is derived from the
// DUT.
// ---------------------------------------------------------------------------
struct Ref {
    // §5.2.1's per-buffer control state, one set per ROW = {warp, entry}.
    std::array<bool, kRows> busy{};
    std::array<uint32_t, kRows> dest{};
    std::array<uint32_t, kRows> expected{};
    std::array<uint32_t, kRows> slot_valid{};

    // The value RAM: power-up zeros, no reset (BRAM has none).
    std::array<Row, kRows> row{};

    // The wrapper's read path, modeled clause by clause (artifact 4).
    Row rd_s1{};
    Row rd_s2{};
    bool ren_s1 = false;

    // The presentation sequencer. `wbr_row` is the pick register; the DUT's
    // `wbr_warp_q` is its warp half.
    int state = REF_IDLE;
    uint32_t rr = 0;
    bool wbr_valid = false;
    uint32_t wbr_row = 0;
    uint32_t wbr_dest = 0;
    uint32_t wbr_mask = 0;

    uint32_t wbr_warp() const { return wbr_row / kEntries; }

    bool complete(uint32_t r) const {
        return busy[r] && (slot_valid[r] == expected[r]);
    }
    bool candidate(uint32_t r) const { return complete(r) && dest[r] != 0u; }
    bool dropping(uint32_t r) const { return complete(r) && dest[r] == 0u; }

    // §5.2.1's x0-drop completion, as §4.3's counter sees it: the pulse stands
    // on exactly the cycles a row is dropping — the same cycles the buffer is
    // released — and names that row's warp. One control pulse exists per cycle
    // machine-wide (the single extraction port), so at most one row can be
    // dropping at a time; a second one would mean the stimulus violated the
    // fill face's contract, and the checker below fails on it rather than
    // picking a winner.
    uint32_t dropping_rows() const {
        uint32_t n = 0;
        for (uint32_t r = 0; r < kRows; r++) {
            if (dropping(r)) {
                n++;
            }
        }
        return n;
    }
    bool gxd_valid() const { return dropping_rows() != 0u; }
    uint32_t gxd_warp() const {
        for (uint32_t r = 0; r < kRows; r++) {
            if (dropping(r)) {
                return r / kEntries;
            }
        }
        return 0u;
    }

    bool any_candidate() const {
        for (uint32_t r = 0; r < kRows; r++) {
            if (candidate(r)) {
                return true;
            }
        }
        return false;
    }

    // The round-robin pick: the first candidate at or after the pointer, over
    // the FLAT (warp, entry) row space.
    uint32_t pick() const {
        for (uint32_t k = 0; k < kRows; k++) {
            const uint32_t r = (rr + k) & kRowMask;
            if (candidate(r)) {
                return r;
            }
        }
        return rr;
    }

    // The pick registers the winner; the read is issued from it the cycle
    // after, so the RAM's address is `wbr_warp` and never the live pick.
    bool pick_go() const { return state == REF_IDLE && any_candidate(); }
    bool rd_go() const { return state == REF_PICK; }

    // The lanes a legal fill may still target for this row.
    uint32_t remaining(uint32_t r) const {
        return expected[r] & ~slot_valid[r];
    }

    // One clock edge. Everything is computed from the pre-edge state first,
    // then applied — the same discipline the RTL's flops obey.
    void edge(const Stim& s, bool rst_n) {
        const bool go_pick = pick_go();
        const bool go_read = rd_go();
        const uint32_t sel = pick();
        const bool accept_fire = (state == REF_PRESENT) && s.accept;

        int state_d = state;
        if (state == REF_IDLE) {
            state_d = go_pick ? REF_PICK : REF_IDLE;
        } else if (state == REF_PICK) {
            state_d = REF_READ;
        } else if (state == REF_READ) {
            state_d = REF_PRESENT;
        } else if (accept_fire) {
            state_d = REF_IDLE;
        }

        // The RAM's read path sees the row as it was BEFORE this edge's write,
        // addressed by the winner registered on the previous edge. The winner's
        // metadata is read from the same index and on the same cycle.
        const Row pre = row[wbr_row];
        const uint32_t sel_dest = dest[wbr_row];
        const uint32_t sel_exp = expected[wbr_row];
        if (ren_s1) {
            rd_s2 = rd_s1;
        }
        if (go_read) {
            rd_s1 = pre;
        }
        ren_s1 = go_read;

        // The beat's byte-enabled write: the beat's data replicated across the
        // row, its serve bits placed at its phase selecting which lanes land.
        // A beat with no served lane writes nothing, which the wrapper defines.
        if (s.beat) {
            const uint32_t br = row_of(s.beat_warp, s.beat_entry);
            for (uint32_t l = 0; l < kBeatLanes; l++) {
                if ((s.beat_srv >> l) & 1u) {
                    row[br][s.beat_phase * kBeatLanes + l] = s.beat_data[l];
                }
            }
        }

        // Per-buffer control state. Claim > release/drop > fill, the DUT's
        // tie-break; the three are mutually exclusive per warp by contract.
        std::array<bool, kRows> drop{};
        for (uint32_t r = 0; r < kRows; r++) {
            drop[r] = dropping(r);
        }
        const uint32_t claim_row = row_of(s.claim_warp, s.claim_entry);
        const uint32_t fill_row = row_of(s.fill_warp, s.fill_entry);
        for (uint32_t r = 0; r < kRows; r++) {
            const bool claim_r = s.claim && claim_row == r;
            const bool rel_r = (accept_fire && wbr_row == r) || drop[r];
            const bool fill_r = s.fill && fill_row == r;
            if (claim_r) {
                busy[r] = true;
                dest[r] = s.claim_dest;
                expected[r] = s.claim_mask;
                slot_valid[r] = 0u;
            } else if (rel_r) {
                busy[r] = false;
                slot_valid[r] = 0u;
            } else if (fill_r) {
                slot_valid[r] |= s.fill_mask;
            }
        }

        // The sequencer.
        if (go_pick) {
            wbr_row = sel;
        }
        if (go_read) {
            wbr_dest = sel_dest;
            wbr_mask = sel_exp;
        }
        if (accept_fire) {
            rr = (wbr_row + 1u) & kRowMask;
        }
        state = state_d;
        wbr_valid = (state_d == REF_PRESENT);

        if (!rst_n) {
            // Synchronous reset clears exactly what the DUT's reset branches
            // clear: busy, the sequencer state, the request valid and the
            // pointer. The RAM and its read path have no reset.
            busy.fill(false);
            state = REF_IDLE;
            wbr_valid = false;
            rr = 0;
        }
    }

    uint32_t busy_bits() const {
        uint32_t b = 0;
        for (uint32_t r = 0; r < kRows; r++) {
            if (busy[r]) {
                b |= (1u << r);
            }
        }
        return b;
    }
};

// ---------------------------------------------------------------------------
// The harness. present() settles the cycle with the clock low (outputs read
// here are the registered state at the START of the cycle, and the inputs
// driven here are what the closing edge sees); the edge is taken inside
// step(), which applies the identical transition to the reference.
// ---------------------------------------------------------------------------
class Unit {
public:
    Vlsu_gather_file dut;
    Ref ref;
    int64_t cycle = 0;

    // Legality-guard state for the beat face's run-shape contract: whether a
    // fill run is open, whose it is, and which lanes its beats have served.
    bool run_open_ = false;
    uint32_t run_row_ = 0;
    uint32_t run_srv_ = 0;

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
        ref = Ref{};
        cycle = 0;
    }

    void idle_inputs() {
        dut.gcl_valid_q = 0;
        dut.gcl_warp_q = 0;
        dut.gcl_entry_q = 0;
        dut.gcl_dest_q = 0;
        dut.gcl_mask_q = 0;
        dut.wb_valid_q = 0;
        dut.wb_mask_q = 0;
        // In-range tags with both valids low, so a DUT that wrote on a tag
        // alone rather than on the qualified valid is caught by the very next
        // data check.
        dut.wb_tag_q = 0;
        dut.wbb_valid_q = 0;
        dut.wbb_srv_q = 0;
        dut.wbb_ph_oh_q = 1;
        dut.wbb_last_q = 0;
        dut.wbb_tag_q = 0;
        for (uint32_t l = 0; l < kBeatLanes; l++) {
            dut.wbb_data_q[l] = 0xDEADBEEFu;
        }
        dut.wbr_accept = 0;
    }

    void drive(const Stim& s) {
        idle_inputs();
        if (s.claim) {
            dut.gcl_valid_q = 1;
            dut.gcl_warp_q = static_cast<uint8_t>(s.claim_warp & kWarpMask);
            dut.gcl_entry_q = static_cast<uint8_t>(s.claim_entry & kEntryMask);
            dut.gcl_dest_q = static_cast<uint8_t>(s.claim_dest & 0x1Fu);
            dut.gcl_mask_q = s.claim_mask;
        }
        if (s.fill) {
            dut.wb_valid_q = 1;
            dut.wb_mask_q = s.fill_mask;
            // THE TAG CONVENTION: warp in the low WARP_W bits, entry above it.
            // The tag's upper bits carry a pattern this unit must ignore.
            dut.wb_tag_q = static_cast<uint16_t>(
                (s.fill_warp & kWarpMask) |
                ((s.fill_entry & kEntryMask) << 3) | 0xBE00u);
        }
        if (s.beat) {
            dut.wbb_valid_q = 1;
            dut.wbb_srv_q = static_cast<uint8_t>(s.beat_srv & kBeatLaneMask);
            dut.wbb_ph_oh_q = static_cast<uint8_t>(1u << s.beat_phase);
            dut.wbb_last_q = s.beat_last ? 1 : 0;
            // A DIFFERENT upper-bit pattern from the control face's, so a DUT
            // that crossed the two tags is caught rather than agreeing by
            // accident.
            dut.wbb_tag_q = static_cast<uint16_t>(
                (s.beat_warp & kWarpMask) |
                ((s.beat_entry & kEntryMask) << 3) | 0x4700u);
            for (uint32_t l = 0; l < kBeatLanes; l++) {
                dut.wbb_data_q[l] = s.beat_data[l];
            }
        }
        if (s.accept) {
            dut.wbr_accept = 1;
        }
    }

    void present() {
        dut.clk = 0;
        dut.eval();
    }

    // Settles an IDLE cycle in a hand-stepped scenario. The drive is the whole
    // point: `drive()` is what returns the pins to idle, so a scenario that
    // presented without it would leave the PREVIOUS step's stimulus standing —
    // most damagingly a fill pulse, which is then a second fill into a buffer
    // that is complete or already released, exactly what this face's input
    // contract forbids. The reference is advanced by `take_edge(Stim{})` in
    // these scenarios, so the two would be looking at different cycles.
    void present_idle() {
        drive(Stim{});
        present();
    }

    void take_edge(const Stim& s) {
        const bool rst_n = dut.rst_n != 0;
        dut.clk = 1;
        dut.eval();
        cycle++;
        ref.edge(s, rst_n);
    }

    Row wbr_data() {
        Row d{};
        for (uint32_t l = 0; l < kLanes; l++) {
            d[l] = dut.wbr_data_q[l];
        }
        return d;
    }

    // Every output against the mirror, at the start of the cycle.
    void check(const std::string& label) {
        GB_CHECK(dut.gb_busy_q == ref.busy_bits(),
                 label << " @cycle " << cycle << ": gb_busy_q was "
                       << hex(dut.gb_busy_q) << ", want "
                       << hex(ref.busy_bits()));
        // The §5.2.1 x0-drop pulse (§4.3/§8's third LSU decrement edge). Every
        // cycle of every scenario: a load whose entry ends at the drop is
        // invisible on `wbr_*_q`, so this face is the ONLY thing that keeps
        // the warp's outstanding counter from leaking, and an extra pulse
        // double-decrements it. Both directions are errors.
        GB_CHECK(ref.dropping_rows() <= 1u,
                 label << " @cycle " << cycle << ": " << ref.dropping_rows()
                       << " rows are dropping at once — the stimulus completed "
                          "two buffers on one cycle, which the single "
                          "extraction port makes impossible");
        GB_CHECK((dut.gxd_valid_q != 0) == ref.gxd_valid(),
                 label << " @cycle " << cycle << ": gxd_valid_q was "
                       << static_cast<unsigned>(dut.gxd_valid_q) << ", want "
                       << ref.gxd_valid());
        if (ref.gxd_valid()) {
            GB_CHECK(dut.gxd_warp_q == ref.gxd_warp(),
                     label << " @cycle " << cycle << ": gxd_warp_q was "
                           << static_cast<unsigned>(dut.gxd_warp_q)
                           << ", want " << ref.gxd_warp()
                           << " — the decrement would land on the wrong warp");
        }
        GB_CHECK((dut.wbr_valid_q != 0) == ref.wbr_valid,
                 label << " @cycle " << cycle << ": wbr_valid_q was "
                       << static_cast<unsigned>(dut.wbr_valid_q) << ", want "
                       << ref.wbr_valid);
        if (!ref.wbr_valid) {
            return;
        }
        GB_CHECK(dut.wbr_warp_q == ref.wbr_warp(),
                 label << " @cycle " << cycle << ": wbr_warp_q was "
                       << static_cast<unsigned>(dut.wbr_warp_q) << ", want "
                       << ref.wbr_warp());
        GB_CHECK(dut.wbr_dest_q == ref.wbr_dest,
                 label << " @cycle " << cycle << ": wbr_dest_q was "
                       << static_cast<unsigned>(dut.wbr_dest_q) << ", want "
                       << ref.wbr_dest);
        GB_CHECK(dut.wbr_mask_q == ref.wbr_mask,
                 label << " @cycle " << cycle << ": wbr_mask_q was "
                       << hex(dut.wbr_mask_q) << ", want " << hex(ref.wbr_mask));
        const Row got = wbr_data();
        for (uint32_t l = 0; l < kLanes; l++) {
            // Only the lanes the load actually claimed carry meaning; a lane
            // outside the mask is stale row content by construction.
            if (((ref.wbr_mask >> l) & 1u) == 0u) {
                continue;
            }
            GB_CHECK(got[l] == ref.rd_s2[l],
                     label << " @cycle " << cycle << ": wbr_data_q lane " << l
                           << " was " << hex(got[l]) << ", want "
                           << hex(ref.rd_s2[l]));
        }
    }

    // The producer obligations the unguarded faces put on this TB. A scenario
    // that would violate one is a broken test.
    void assert_legal(const Stim& s, const std::string& label) {
        const uint32_t claim_row = row_of(s.claim_warp, s.claim_entry);
        const uint32_t fill_row = row_of(s.fill_warp, s.fill_entry);
        const uint32_t beat_row = row_of(s.beat_warp, s.beat_entry);
        if (s.claim) {
            GB_CHECK(!ref.busy[claim_row],
                     label << " @cycle " << cycle
                           << ": the scenario would claim busy row "
                           << claim_row << " — ILLEGAL at this face");
        }
        if (s.fill) {
            GB_CHECK(ref.busy[fill_row],
                     label << " @cycle " << cycle
                           << ": the scenario would fill idle row "
                           << fill_row << " — ILLEGAL at this face");
            GB_CHECK(!ref.complete(fill_row),
                     label << " @cycle " << cycle
                           << ": the scenario would fill the COMPLETE buffer of "
                              "row " << fill_row << " — ILLEGAL at this face");
            GB_CHECK((s.fill_mask & ~ref.remaining(fill_row)) == 0u,
                     label << " @cycle " << cycle
                           << ": the scenario would refill a lane or reach "
                              "outside expected_mask on row " << fill_row);
            GB_CHECK(s.fill_mask != 0u,
                     label << " @cycle " << cycle
                           << ": a fill with an empty mask is not a fill");
        }
        if (s.beat) {
            GB_CHECK(ref.busy[beat_row],
                     label << " @cycle " << cycle
                           << ": the scenario would write a fill beat into "
                              "idle row " << beat_row
                           << " — ILLEGAL at this face");
            GB_CHECK(!ref.complete(beat_row),
                     label << " @cycle " << cycle
                           << ": the scenario would write a fill beat into the "
                              "COMPLETE buffer of row " << beat_row
                           << " — ILLEGAL, and the clause the unit's "
                              "RDW-unreachability argument rests on");
            GB_CHECK(s.beat_phase < kBeats,
                     label << " @cycle " << cycle
                           << ": a fill beat named phase " << s.beat_phase);
            // The run-shape half of the face contract: beats of two fills
            // never interleave, and a run serves each lane at most once,
            // inside the target's remaining (unfilled, expected) lanes.
            if (run_open_) {
                GB_CHECK(beat_row == run_row_,
                         label << " @cycle " << cycle
                               << ": a beat for row " << beat_row
                               << " interleaved into row " << run_row_
                               << "'s open run — ILLEGAL at this face");
            } else {
                run_open_ = true;
                run_row_  = beat_row;
                run_srv_  = 0u;
            }
            const uint32_t placed = s.beat_srv << (s.beat_phase * kBeatLanes);
            GB_CHECK((placed & run_srv_) == 0u,
                     label << " @cycle " << cycle
                           << ": the run re-served a lane (accum "
                           << hex(run_srv_) << ", beat " << hex(placed) << ")");
            GB_CHECK((placed & ~ref.remaining(beat_row)) == 0u,
                     label << " @cycle " << cycle
                           << ": a beat served a lane outside row "
                           << beat_row << "'s remaining expected lanes");
            run_srv_ |= placed;
        }
        // The control pulse closes its run: same ROW (both tag fields), and the
        // run's beats served exactly the pulse's lanes, each once. Checked
        // AFTER the beat block because the last beat shares the pulse's cycle
        // and must be accumulated before the closure compares.
        if (s.fill && run_open_) {
            GB_CHECK(fill_row == run_row_,
                     label << " @cycle " << cycle
                           << ": the control pulse named row " << fill_row
                           << " over row " << run_row_
                           << "'s open run — ILLEGAL at this face");
            GB_CHECK(run_srv_ == s.fill_mask,
                     label << " @cycle " << cycle
                           << ": the run's beats served " << hex(run_srv_)
                           << " but the pulse claims " << hex(s.fill_mask));
            run_open_ = false;
        }
        if (s.accept) {
            GB_CHECK(ref.wbr_valid,
                     label << " @cycle " << cycle
                           << ": the scenario would accept with no request up "
                              "— ILLEGAL at this face");
        }
    }

    void step(const Stim& s, const std::string& label) {
        drive(s);
        present();
        assert_legal(s, label);
        check(label);
        take_edge(s);
    }

    void idle(const std::string& label) { step(Stim{}, label); }

    void idle_for(int n, const std::string& label) {
        for (int i = 0; i < n; i++) {
            idle(label);
        }
    }

    // Holds rst_n low for `cycles` cycles with the port idle, then releases.
    void pulse_reset(int cycles) {
        dut.rst_n = 0;
        for (int i = 0; i < cycles; i++) {
            drive(Stim{});
            present();
            take_edge(Stim{});
        }
        dut.rst_n = 1;
        drive(Stim{});
        present();
    }

    // Claim, checking the face is free first. The entry defaults to 0: a
    // scenario names one only when what it pins is entry-dependent.
    void claim(uint32_t warp, uint32_t dest, uint32_t mask,
               const std::string& label, uint32_t entry = 0) {
        Stim s;
        s.claim = true;
        s.claim_warp = warp;
        s.claim_entry = entry;
        s.claim_dest = dest;
        s.claim_mask = mask;
        step(s, label);
    }

    // ONE FILL, AS THE L1 DELIVERS IT: its beats one per cycle, the last of
    // them carrying the control pulse. `tail` is merged into that last cycle,
    // so a scenario times an accept or any other event against the fill's
    // COMPLETION — the one event the control machinery keys on.
    void fill_tail(uint32_t warp, uint32_t mask, const Row& data, bool split,
                   const Stim& tail, const std::string& label,
                   uint32_t entry = 0) {
        const std::vector<Beat> bs = beats_of(mask, split);
        for (size_t i = 0; i < bs.size(); i++) {
            const bool last = (i + 1 == bs.size());
            Stim s = last ? tail : Stim{};
            s.beat = true;
            s.beat_warp = warp;
            s.beat_entry = entry;
            s.beat_phase = bs[i].phase;
            s.beat_srv = bs[i].srv;
            s.beat_last = last;
            for (uint32_t l = 0; l < kBeatLanes; l++) {
                s.beat_data[l] = data[bs[i].phase * kBeatLanes + l];
            }
            if (last) {
                s.fill = true;
                s.fill_warp = warp;
                s.fill_entry = entry;
                s.fill_mask = mask;
            }
            step(s, label);
        }
    }

    void fill(uint32_t warp, uint32_t mask, const Row& data,
              const std::string& label, uint32_t entry = 0) {
        fill_tail(warp, mask, data, false, Stim{}, label, entry);
    }

    // Runs idle cycles until a request is up (bounded), then returns the cycle
    // count spent waiting.
    int64_t wait_for_request(int64_t limit, const std::string& label) {
        int64_t waited = 0;
        while (!ref.wbr_valid && waited < limit) {
            idle(label);
            waited++;
        }
        GB_CHECK(ref.wbr_valid,
                 label << ": no writeback request appeared within " << limit
                       << " cycles");
        return waited;
    }

    // Accepts the request that is currently up.
    void accept(const std::string& label) {
        Stim s;
        s.accept = true;
        step(s, label);
    }
};

// Lane groups standing in for the lanes a leader-elected line request would
// have grouped: `parts` disjoint slices of `mask`.
std::vector<uint32_t> split_mask(uint32_t mask, uint32_t parts) {
    std::vector<uint32_t> out(parts, 0u);
    uint32_t seen = 0;
    for (uint32_t l = 0; l < kLanes; l++) {
        if (((mask >> l) & 1u) == 0u) {
            continue;
        }
        out[seen % parts] |= (1u << l);
        seen++;
    }
    // Drop empty groups so no scenario ever presents an empty fill.
    std::vector<uint32_t> nonempty;
    for (uint32_t m : out) {
        if (m != 0u) {
            nonempty.push_back(m);
        }
    }
    return nonempty;
}

}  // namespace

// ---------------------------------------------------------------------------
// RESET
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: reset leaves every buffer free and nothing "
          "presenting", "[rtl][lsu_gather]") {
    Unit u;
    for (int i = 0; i < 8; i++) {
        u.idle("post-reset idle");
    }
    GB_CHECK(u.dut.gb_busy_q == 0,
             "a buffer was busy out of reset: " << hex(u.dut.gb_busy_q));
    GB_CHECK(u.dut.wbr_valid_q == 0,
             "a writeback request was up out of reset");
}

TEST_CASE("lsu_gather_file: reset clears an in-flight load and the file is "
          "usable again", "[rtl][lsu_gather]") {
    Unit u;
    const Row d = make_row(3u, 1u);
    u.claim(3u, 7u, kFullMask, "pre-reset claim");
    u.fill(3u, 0x0000FFFFu, d, "pre-reset partial fill");
    u.idle("pre-reset settle");
    GB_CHECK(u.dut.gb_busy_q == row_bit(3u, 0u),
             "the pre-reset claim never took: " << hex(u.dut.gb_busy_q));

    u.pulse_reset(3);
    u.check("immediately after reset release");
    u.take_edge(Stim{});
    u.idle_for(4, "after reset release");
    GB_CHECK(u.dut.gb_busy_q == 0,
             "a buffer survived reset: " << hex(u.dut.gb_busy_q));

    // Usable: a fresh load runs to completion.
    const Row d2 = make_row(3u, 2u);
    u.claim(3u, 9u, kFullMask, "post-reset claim");
    u.fill(3u, kFullMask, d2, "post-reset fill");
    u.wait_for_request(8, "post-reset request");
    GB_CHECK(u.dut.wbr_warp_q == 3u && u.dut.wbr_dest_q == 9u,
             "the post-reset load retired with the wrong metadata");
    u.accept("post-reset accept");
    u.idle_for(3, "post-reset drained");
    GB_CHECK(u.dut.gb_busy_q == 0, "the post-reset load never released");
}

// ---------------------------------------------------------------------------
// SINGLE-FILL COMPLETION — the fully-coalesced load, and the ONE latency
// number the divergence ledger cites: completion -> request is exactly +3.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: a fully-coalesced load retires three cycles after "
          "its single fill", "[rtl][lsu_gather]") {
    Unit u;
    const Row d = make_row(2u, 5u);
    u.claim(2u, 14u, kFullMask, "coalesced claim");

    // The fill lands on this cycle's edge, so the buffer is complete from the
    // NEXT cycle. The request must not be up before then, must not be up on
    // the completion cycle (that is the PICK), nor on the two cycles the read
    // occupies, and must be up exactly three cycles after completion.
    u.fill(2u, kFullMask, d, "coalesced fill");

    u.present_idle();
    GB_CHECK(u.dut.wbr_valid_q == 0,
             "wbr_valid_q rose on the completion cycle — the winner has only "
             "just been picked and the value RAM's read cannot have happened "
             "yet");
    u.check("completion cycle (the pick)");
    u.take_edge(Stim{});

    u.present_idle();
    GB_CHECK(u.dut.wbr_valid_q == 0,
             "wbr_valid_q rose at completion + 1 — the read is only being "
             "issued from the registered winner here");
    u.check("completion + 1 (the read issue)");
    u.take_edge(Stim{});

    u.present_idle();
    GB_CHECK(u.dut.wbr_valid_q == 0,
             "wbr_valid_q rose at completion + 2 — the read is still in flight "
             "at OUTPUT_REG=1");
    u.check("completion + 2");
    u.take_edge(Stim{});

    u.present_idle();
    GB_CHECK(u.dut.wbr_valid_q != 0,
             "wbr_valid_q did not rise at completion + 3: the documented "
             "gather-completion divergence from the timing model is +3 — the "
             "pick cycle plus the RAM's two-cycle read — an equality, not a "
             "bound");
    GB_CHECK(u.dut.wbr_warp_q == 2u, "the request named the wrong warp");
    GB_CHECK(u.dut.wbr_dest_q == 14u, "the request named the wrong destination");
    GB_CHECK(u.dut.wbr_mask_q == kFullMask, "the request carried the wrong mask");
    u.check("completion + 3");
    // The data must already be stable on the cycle the valid rises — the whole
    // reason the valid is sequenced behind the read.
    const Row got = u.wbr_data();
    for (uint32_t l = 0; l < kLanes; l++) {
        GB_CHECK(got[l] == d[l],
                 "wbr_data_q lane " << l << " was " << hex(got[l]) << ", want "
                                    << hex(d[l])
                                    << " — the data face was not stable on the "
                                       "cycle wbr_valid_q rose");
    }
    u.take_edge(Stim{});

    u.accept("coalesced accept");
    u.idle("coalesced released");
    GB_CHECK(u.dut.gb_busy_q == 0, "the buffer was not released on accept");
    GB_CHECK(u.dut.wbr_valid_q == 0, "the request did not drop on accept");
}

// ---------------------------------------------------------------------------
// MULTI-FILL ACCUMULATION — the leader-elected load: several line requests,
// each populating its own slice of the slots, arriving in scrambled order.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: slots accumulate across scrambled partial fills",
          "[rtl][lsu_gather]") {
    Unit u;
    const Row d = make_row(5u, 11u);
    u.claim(5u, 21u, kFullMask, "scattered claim");

    // Eight groups, delivered in an order no line-request sequence would
    // produce, with gaps between them: nothing may complete early and the
    // last group is what completes the buffer whichever one it is.
    std::vector<uint32_t> groups = split_mask(kFullMask, 8u);
    const std::array<size_t, 8> order = {5, 0, 7, 2, 6, 1, 4, 3};
    for (size_t i = 0; i < order.size(); i++) {
        u.fill(5u, groups[order[i]], d, "scattered fill");
        if (i + 1 < order.size()) {
            GB_CHECK(u.dut.wbr_valid_q == 0,
                     "a partially-filled buffer raised a writeback request "
                     "after " << (i + 1) << " of " << order.size()
                              << " groups");
            u.idle_for(2, "scattered gap");
            GB_CHECK(u.dut.wbr_valid_q == 0,
                     "a partially-filled buffer raised a writeback request in "
                     "the gap after group " << (i + 1));
        }
    }

    u.wait_for_request(8, "scattered request");
    const Row got = u.wbr_data();
    for (uint32_t l = 0; l < kLanes; l++) {
        GB_CHECK(got[l] == d[l],
                 "wbr_data_q lane " << l << " was " << hex(got[l]) << ", want "
                                    << hex(d[l])
                                    << " — a partial fill landed in the wrong "
                                       "lanes");
    }
    u.accept("scattered accept");
    u.idle_for(2, "scattered released");
}

// ---------------------------------------------------------------------------
// DIVERGENT MASKS (§2.6 / §5.2.1: expected_mask is the load's active mask,
// latched at claim; the inactive lanes never receive a fill and must not block
// completion)
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: a divergent load completes on its active lanes "
          "alone", "[rtl][lsu_gather]") {
    const std::array<uint32_t, 5> masks = {
        0x0F0F0F0Fu, 0x80000001u, 0x00000001u, 0x0000FFFFu, 0xAAAAAAAAu};
    for (uint32_t mi = 0; mi < masks.size(); mi++) {
        Unit u;
        const uint32_t mask = masks[mi];
        const Row d = make_row(1u, 30u + mi);
        u.claim(1u, 3u, mask, "divergent claim");

        std::vector<uint32_t> groups = split_mask(mask, 3u);
        for (size_t i = 0; i < groups.size(); i++) {
            u.fill(1u, groups[i], d, "divergent fill");
            if (i + 1 < groups.size()) {
                GB_CHECK(u.dut.wbr_valid_q == 0,
                         "a divergent load retired before all its ACTIVE lanes "
                         "arrived (mask " << hex(mask) << ")");
                u.idle("divergent gap");
            }
        }

        u.wait_for_request(8, "divergent request");
        GB_CHECK(u.dut.wbr_mask_q == mask,
                 "wbr_mask_q was " << hex(u.dut.wbr_mask_q) << ", want the "
                                      "latched expected_mask " << hex(mask));
        const Row got = u.wbr_data();
        for (uint32_t l = 0; l < kLanes; l++) {
            if (((mask >> l) & 1u) == 0u) {
                continue;
            }
            GB_CHECK(got[l] == d[l],
                     "divergent load (mask " << hex(mask) << ") lane " << l
                                             << " was " << hex(got[l])
                                             << ", want " << hex(d[l]));
        }
        u.accept("divergent accept");
        u.idle_for(2, "divergent released");
        GB_CHECK(u.dut.gb_busy_q == 0, "the divergent load never released");
    }
}

// ---------------------------------------------------------------------------
// CONCURRENT BUFFERS — the reason the file exists rather than a single buffer:
// several warps assemble at once, their fills interleaved.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: buffers of different warps assemble independently "
          "under interleaved fills", "[rtl][lsu_gather]") {
    Unit u;
    constexpr uint32_t kActive = 4;
    const std::array<uint32_t, kActive> warps = {0, 2, 5, 7};
    const std::array<uint32_t, kActive> dests = {11, 12, 13, 14};
    std::array<Row, kActive> data{};
    std::array<std::vector<uint32_t>, kActive> groups{};

    for (uint32_t i = 0; i < kActive; i++) {
        data[i] = make_row(warps[i], 40u + i);
        groups[i] = split_mask(kFullMask, 4u);
        u.claim(warps[i], dests[i], kFullMask, "concurrent claim");
    }
    GB_CHECK(u.dut.gb_busy_q == (row_bit(0u, 0u) | row_bit(2u, 0u) |
                                 row_bit(5u, 0u) | row_bit(7u, 0u)),
             "the four claims did not land on warps 0, 2, 5 and 7: "
                 << hex(u.dut.gb_busy_q));

    // Round-robin the fills across warps so no warp's groups are contiguous:
    // a DUT that decoded the tag once and reused it, or that shared slot bits
    // between rows, corrupts a neighbour here.
    for (uint32_t g = 0; g < 4; g++) {
        for (uint32_t i = 0; i < kActive; i++) {
            u.fill(warps[i], groups[i][g], data[i], "concurrent fill");
        }
    }

    // All four complete within a few cycles of each other and retire one at a
    // time, in round-robin order from the pointer (which is 0 here).
    std::vector<uint32_t> retired;
    for (uint32_t i = 0; i < kActive; i++) {
        u.wait_for_request(16, "concurrent request");
        const uint32_t w = u.dut.wbr_warp_q;
        retired.push_back(w);
        // The value must be that warp's, not a neighbour's.
        const Row got = u.wbr_data();
        size_t which = 0;
        for (uint32_t k = 0; k < kActive; k++) {
            if (warps[k] == w) {
                which = k;
            }
        }
        GB_CHECK(u.dut.wbr_dest_q == dests[which],
                 "warp " << w << " retired with destination "
                         << static_cast<unsigned>(u.dut.wbr_dest_q) << ", want "
                         << dests[which]);
        for (uint32_t l = 0; l < kLanes; l++) {
            GB_CHECK(got[l] == data[which][l],
                     "warp " << w << " lane " << l << " was " << hex(got[l])
                             << ", want " << hex(data[which][l])
                             << " — a neighbour's fill landed in this row");
        }
        u.accept("concurrent accept");
    }
    u.idle_for(3, "concurrent drained");
    GB_CHECK(u.dut.gb_busy_q == 0, "not every concurrent buffer released");
    GB_CHECK(retired == std::vector<uint32_t>({0, 2, 5, 7}),
             "the four simultaneous completions did not retire in round-robin "
             "order from the pointer");
}

// ---------------------------------------------------------------------------
// ROUND-ROBIN FAIRNESS — the pointer advances to winner + 1 on accept, so a
// warp that just retired goes to the back of the queue.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: the pointer advances past the winner, so no warp "
          "starves", "[rtl][lsu_gather]") {
    Unit u;
    // Warps 1 and 2 both complete; 1 wins (pointer 0), pointer becomes 2.
    u.claim(1u, 4u, kFullMask, "fairness claim w1");
    u.claim(2u, 5u, kFullMask, "fairness claim w2");
    u.fill(1u, kFullMask, make_row(1u, 60u), "fairness fill w1");
    u.fill(2u, kFullMask, make_row(2u, 61u), "fairness fill w2");

    u.wait_for_request(8, "fairness first");
    GB_CHECK(u.dut.wbr_warp_q == 1u,
             "the first winner was warp " << static_cast<unsigned>(u.dut.wbr_warp_q)
                                          << ", want warp 1 (pointer at 0)");
    u.accept("fairness accept w1");

    // While warp 2 waits, re-claim warp 1 and complete it again. With the
    // pointer at 2, warp 2 must still win — a DUT that picked the lowest index
    // rather than scanning from the pointer would starve warp 2 here.
    u.claim(1u, 6u, kFullMask, "fairness re-claim w1");
    u.fill(1u, kFullMask, make_row(1u, 62u), "fairness re-fill w1");
    u.wait_for_request(8, "fairness second");
    GB_CHECK(u.dut.wbr_warp_q == 2u,
             "the second winner was warp " << static_cast<unsigned>(u.dut.wbr_warp_q)
                                           << ", want warp 2: the pointer is at "
                                              "2 and a lowest-index pick would "
                                              "starve it");
    GB_CHECK(u.dut.wbr_dest_q == 5u, "warp 2 retired with the wrong destination");
    u.accept("fairness accept w2");

    // Pointer is now 3; warp 1's second load is the only candidate and wraps
    // around to win.
    u.wait_for_request(8, "fairness third");
    GB_CHECK(u.dut.wbr_warp_q == 1u && u.dut.wbr_dest_q == 6u,
             "the pointer did not wrap around to warp 1's second load");
    u.accept("fairness accept w1 again");
    u.idle_for(3, "fairness drained");
    GB_CHECK(u.dut.gb_busy_q == 0, "the fairness scenario left a buffer busy");
}

// ---------------------------------------------------------------------------
// x0 DROP (§5.2.1) — released the cycle it completes, never presented, and
// crucially WITHOUT advancing the pointer.
//
// WHY THE NON-ADVANCE TAKES A COINCIDENCE TO OBSERVE. The pointer is only
// readable through WHICH of several simultaneous candidates wins, and two
// candidates can only coexist behind a HELD request — there is one fill port,
// so buffers complete one at a time and a lone candidate is picked the instant
// it completes, whatever the pointer says. Freeing the port means accepting,
// and an accept writes the pointer, overwriting whatever a buggy drop had done
// to it. So the one arrangement in which a drop-advance survives to be seen is
// a drop landing on the SAME CYCLE as the accept: a DUT that advanced on drop
// would have both writers live at once, and the contended pick that follows
// reads the result. That is what this scenario builds.
//
// WHAT IT THEREFORE DOES NOT COVER, STATED PLAINLY. A drop-advance that yields
// to the accept on the coincident cycle is INVISIBLE at this unit's ports —
// every later contended pick is preceded by an accept that rewrites the
// pointer, so the corrupted value never reaches a decision. The scenario below
// catches the drop-wins form (confirmed by mutation) and cannot catch the
// accept-wins form; the black-box interface simply does not expose it. Closing
// that gap needs a white-box property on the pointer register itself —
// "rr_ptr_q changes only on an accepted writeback" — which is owed as SVA when
// the unit settles, and is the reason this scenario is not the whole story.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: an x0 load is dropped and does not perturb the "
          "round-robin order", "[rtl][lsu_gather]") {
    Unit u;
    // Pointer is 0. Warp 0 holds the port; warps 2 and 6 queue up behind it;
    // warp 4 is an x0 load timed to complete on warp 0's accept cycle.
    u.claim(0u, 8u, kFullMask, "x0 order: claim w0 (holder)");
    u.claim(2u, 9u, kFullMask, "x0 order: claim w2");
    u.claim(6u, 10u, kFullMask, "x0 order: claim w6");
    u.claim(4u, 0u, kFullMask, "x0 order: claim w4 (x0)");

    u.fill(0u, kFullMask, make_row(0u, 70u), "x0 order: fill w0");
    u.wait_for_request(8, "x0 order: w0 presents");
    GB_CHECK(u.dut.wbr_warp_q == 0u, "the holding request named the wrong warp");

    // Both real followers complete while the port is held, so the pick after
    // the accept is genuinely contended.
    u.fill(2u, kFullMask, make_row(2u, 71u), "x0 order: fill w2 under the hold");
    u.fill(6u, kFullMask, make_row(6u, 72u), "x0 order: fill w6 under the hold");

    // The x0 load's last fill lands here, so it is COMPLETE on the next cycle
    // — which is the cycle the accept is driven.
    u.fill(4u, 0x0000FFFFu, make_row(4u, 73u), "x0 order: partial fill w4");
    u.fill(4u, 0xFFFF0000u, make_row(4u, 73u), "x0 order: last fill w4");
    GB_CHECK((u.dut.gb_busy_q & row_bit(4u, 0u)) != 0u,
             "warp 4 released before its load was complete");

    u.accept("x0 order: accept w0 on the cycle w4 drops");

    u.present_idle();
    GB_CHECK((u.dut.gb_busy_q & row_bit(4u, 0u)) == 0u,
             "the x0 buffer did not release on the cycle it completed");
    u.check("x0 order: after the coincident accept and drop");
    u.take_edge(Stim{});

    // Pointer must be 1 (winner 0 + 1), NOT 5 (the dropped warp 4 + 1).
    u.wait_for_request(8, "x0 order: first contended pick");
    GB_CHECK(u.dut.wbr_warp_q == 2u,
             "the contended pick chose warp "
                 << static_cast<unsigned>(u.dut.wbr_warp_q)
                 << ", want warp 2 — the x0 drop advanced the round-robin "
                    "pointer past warp 4, which §5.2.1 forbids");
    GB_CHECK(u.dut.wbr_dest_q == 9u, "warp 2 retired with the wrong destination");
    u.accept("x0 order: accept w2");

    u.wait_for_request(8, "x0 order: second contended pick");
    GB_CHECK(u.dut.wbr_warp_q == 6u, "warp 6's load was lost");
    u.accept("x0 order: accept w6");
    u.idle_for(3, "x0 order drained");
    GB_CHECK(u.dut.gb_busy_q == 0, "the x0 order scenario left a buffer busy");
}

TEST_CASE("lsu_gather_file: an x0 load releases the cycle it completes and "
          "occupies no writeback cycle", "[rtl][lsu_gather]") {
    Unit u;
    // Every buffer takes an x0 load. None may ever present, and each must be
    // released exactly one cycle after its last fill lands — that is what
    // "dropped the cycle it completes" means in cycles, and it is what makes
    // the drop cost no writeback-port slot.
    //
    // This is also the pin that separates the drop from the writeback: a real
    // load's request stands at completion + 3, the drop fires at completion + 0
    // and its buffer is free at completion + 1. A DUT that pushed the drop
    // through the pick stage — the natural way to write it wrong once the pick
    // is registered — releases a cycle late and fails here.
    for (uint32_t w = 0; w < kWarps; w++) {
        u.claim(w, 0u, kFullMask, "x0 run claim");
    }
    GB_CHECK(u.dut.gb_busy_q == u.ref.busy_bits(),
             "not every buffer took its x0 claim: " << hex(u.dut.gb_busy_q));

    for (uint32_t w = 0; w < kWarps; w++) {
        // The fill lands on this cycle's edge: the buffer is complete from the
        // next cycle and released at the end of it.
        u.fill(w, kFullMask, make_row(w, 80u + w), "x0 run fill");
        u.present_idle();
        GB_CHECK((u.dut.gb_busy_q & row_bit(w, 0u)) != 0u,
                 "warp " << w << " released on its COMPLETION cycle rather "
                                 "than at the end of it");
        GB_CHECK(u.dut.wbr_valid_q == 0,
                 "an x0 load presented a writeback request");
        u.check("x0 run: completion cycle");
        u.take_edge(Stim{});
        u.present_idle();
        GB_CHECK((u.dut.gb_busy_q & row_bit(w, 0u)) == 0u,
                 "warp " << w << "'s x0 buffer was still busy one cycle after "
                                 "completion — the drop is not immediate");
        u.check("x0 run: release cycle");
        u.take_edge(Stim{});
    }
    for (int i = 0; i < 8; i++) {
        u.idle("x0 run settle");
        GB_CHECK(u.dut.wbr_valid_q == 0,
                 "an x0 load presented a writeback request after settling");
    }
    GB_CHECK(u.dut.gb_busy_q == 0, "an x0 load never released its buffer");

    // And the file is immediately reusable by the same warps.
    u.claim(0u, 16u, kFullMask, "x0 run: real claim w0");
    u.fill(0u, kFullMask, make_row(0u, 91u), "x0 run: real fill w0");
    u.wait_for_request(8, "x0 run: real request");
    GB_CHECK(u.dut.wbr_warp_q == 0u && u.dut.wbr_dest_q == 16u,
             "a real load after a run of drops did not retire correctly");
    u.accept("x0 run: accept w0");
    u.idle_for(3, "x0 run drained");
    GB_CHECK(u.dut.gb_busy_q == 0, "the x0 run left a buffer busy");
}

// ---------------------------------------------------------------------------
// THE DROP'S COMPLETION PULSE (§5.2.1's drop as §4.3/§8's counter sees it).
//
// A global load whose `rd` is `x0` and which has at least one live lane
// occupies a gather entry for its whole life and then leaves it WITHOUT EVER
// PRESENTING. §4.3's per-warp LSU-outstanding counter is incremented at that
// load's issue like any other, so something has to tell the scoreboard the
// entry ended — and the writeback face, the only other observable this unit
// has, is silent for exactly this load. `gxd_*_q` is that something, and the
// three things this scenario pins are the three ways it can be wrong:
//
//   1. IT MUST FIRE, once per drop, ON THE DROP'S OWN CYCLE. A pulse that
//      never comes leaks one count per x0 load and wedges the warp's issue
//      gate at `ENTRIES` of them — the whole defect this face exists to close.
//   2. IT MUST NAME THE DROPPED ROW'S WARP. A wrong warp does not merely fail
//      to free the right budget, it corrupts a second warp's counter downward.
//   3. IT MUST NOT FIRE FOR A LOAD THAT RETIRES NORMALLY. A real load's entry
//      is released by its accepted writeback, which the composition folds into
//      the scoreboard's OTHER decrement edge; a stray drop pulse beside it
//      double-decrements and the warp's budget grows without bound.
//
// The per-cycle mirror check covers all three everywhere; what this scenario
// adds is the DIRECT reading of them on hand-built traces, and the exact-warp
// case at several entries of one warp — the routing the flat row index is the
// only key for.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: an x0 drop publishes a one-cycle completion pulse "
          "naming its warp", "[rtl][lsu_gather]") {
    Unit u;
    // Four x0 loads, deliberately on DIFFERENT warps and different entries, so
    // a pulse that carried the entry index, a constant, or the previous drop's
    // warp is visibly wrong rather than accidentally right.
    const std::array<uint32_t, 4> warps = {5, 1, 6, 1};
    const std::array<uint32_t, 4> entries = {0, 3, 2, 1};

    for (uint32_t i = 0; i < warps.size(); i++) {
        u.claim(warps[i], 0u, kFullMask, "gxd claim", entries[i]);
    }

    for (uint32_t i = 0; i < warps.size(); i++) {
        // No pulse anywhere before the completing fill.
        GB_CHECK(u.dut.gxd_valid_q == 0,
                 "gxd_valid_q was up before load " << i << " completed");
        u.fill(warps[i], kFullMask, make_row(row_of(warps[i], entries[i]),
                                             150u + i),
               "gxd completing fill", entries[i]);

        // The drop cycle: the pulse stands, naming this load's warp, on the
        // same cycle the buffer is still busy and about to be released.
        u.present_idle();
        GB_CHECK(u.dut.gxd_valid_q != 0,
                 "no x0-drop completion pulse on the drop cycle of load " << i
                     << " — §4.3's counter would leak this entry forever");
        GB_CHECK(u.dut.gxd_warp_q == warps[i],
                 "the drop pulse named warp "
                     << static_cast<unsigned>(u.dut.gxd_warp_q) << ", want "
                     << warps[i]
                     << " — a decrement on the wrong warp's budget");
        GB_CHECK(u.dut.wbr_valid_q == 0,
                 "the x0 load presented a writeback as well as dropping");
        u.check("gxd: the drop cycle");
        u.take_edge(Stim{});

        // Exactly one cycle: the pulse is gone the next cycle and stays gone.
        for (int k = 0; k < 4; k++) {
            u.present_idle();
            GB_CHECK(u.dut.gxd_valid_q == 0,
                     "the x0-drop pulse of load " << i << " stood for more "
                     "than one cycle (cycle +" << (k + 1)
                     << ") — the counter would be decremented repeatedly");
            u.check("gxd: after the drop");
            u.take_edge(Stim{});
        }
    }
    GB_CHECK(u.dut.gb_busy_q == 0, "the gxd scenario left a buffer busy");
}

TEST_CASE("lsu_gather_file: a load with a real destination never pulses the "
          "x0-drop face", "[rtl][lsu_gather]") {
    Unit u;
    // The same shape as the x0 run, with every dest non-zero. The whole life
    // of the load is walked — claim, partial fills, the +3 request, the hold,
    // the accept and the release — and the drop face must be silent on every
    // cycle of it. A DUT that pulsed on any completion rather than on an x0
    // one double-decrements the warp's budget, which is as damaging as the
    // leak the face exists to prevent, and in the opposite direction.
    const Row d = make_row(row_of(3u, 2u), 160u);
    u.claim(3u, 17u, kFullMask, "no-gxd claim", 2u);

    std::vector<uint32_t> groups = split_mask(kFullMask, 3u);
    for (size_t i = 0; i < groups.size(); i++) {
        u.fill(3u, groups[i], d, "no-gxd fill", 2u);
        GB_CHECK(u.dut.gxd_valid_q == 0,
                 "the drop face pulsed on a partial fill of a real load");
        u.idle("no-gxd gap");
        GB_CHECK(u.dut.gxd_valid_q == 0,
                 "the drop face pulsed after a partial fill of a real load");
    }

    u.wait_for_request(8, "no-gxd request");
    GB_CHECK(u.dut.gxd_valid_q == 0,
             "the drop face pulsed on the cycle a real load presented");
    for (int i = 0; i < 6; i++) {
        u.idle("no-gxd hold");
        GB_CHECK(u.dut.gxd_valid_q == 0,
                 "the drop face pulsed while a real load's request was held");
    }
    u.accept("no-gxd accept");
    for (int i = 0; i < 6; i++) {
        u.present_idle();
        GB_CHECK(u.dut.gxd_valid_q == 0,
                 "the drop face pulsed around a real load's ACCEPTED release — "
                 "the entry is already retired by the writeback edge, so this "
                 "would decrement the warp's counter twice");
        u.check("no-gxd: after accept");
        u.take_edge(Stim{});
    }
    GB_CHECK(u.dut.gb_busy_q == 0, "the no-gxd scenario left a buffer busy");
}

// A fully inactive load never reaches this unit at all: `lsu_coalescer`
// completes it at the unload with NO CLAIM (§5.2's residual seed), and the
// claim face's input contract states `gcl_mask_q` non-empty for that reason.
// Its entry is retired by the coalescer's `eret_*_q` pulse instead, so the
// partition of §4.3's three decrement edges is: writeback release for a
// live-lane load with a real `rd`, THIS face for a live-lane load to `x0`, and
// entry-retire for every store and every fully inactive entry. What this
// scenario pins is the half of that partition this unit owns — a claimed x0
// buffer whose expected mask is a SINGLE lane still drops through `gxd_*_q`,
// so nothing about the drop path is special-cased on a converged mask.
TEST_CASE("lsu_gather_file: a single-lane x0 load drops through the same face",
          "[rtl][lsu_gather]") {
    Unit u;
    const std::array<uint32_t, 3> masks = {0x00000001u, 0x80000000u,
                                           0x00010000u};
    for (uint32_t i = 0; i < masks.size(); i++) {
        const uint32_t w = 2u + i;
        u.claim(w, 0u, masks[i], "single-lane x0 claim");
        u.fill(w, masks[i], make_row(row_of(w, 0u), 170u + i),
               "single-lane x0 fill");
        u.present_idle();
        GB_CHECK(u.dut.gxd_valid_q != 0 && u.dut.gxd_warp_q == w,
                 "a single-active-lane x0 load did not publish its drop on "
                 "warp " << w);
        u.check("single-lane x0 drop");
        u.take_edge(Stim{});
    }
    u.idle_for(4, "single-lane x0 drained");
    GB_CHECK(u.dut.gb_busy_q == 0, "the single-lane x0 scenario left a buffer busy");
}

// ---------------------------------------------------------------------------
// THE EARLIEST LEGAL RE-CLAIM AFTER A DROP. The completion fact is a REGISTERED
// per-warp bit, so the one corner worth naming is a claim landing next to the
// drop that clears it. A claim ON the drop cycle is EXCLUDED BY CONTRACT — the
// dropping buffer's `gb_busy_q` bit is still set that cycle and the coalescer
// reads it a cycle earlier still — and `assert_legal` fails any scenario that
// tries. What IS legal is the cycle after, and it is the one that would expose
// a completion bit the claim failed to clear: the fresh load would present
// immediately with the previous load's mask and no fills of its own.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: a warp re-claimed the cycle after an x0 drop "
          "starts empty", "[rtl][lsu_gather]") {
    Unit u;
    const Row d = make_row(6u, 140u);
    u.claim(6u, 0u, kFullMask, "drop-reclaim: x0 claim");
    u.fill(6u, kFullMask, d, "drop-reclaim: completing fill");

    // The completion cycle: the drop fires on this edge and the busy bit is
    // still up, so a claim here would be illegal.
    u.present_idle();
    GB_CHECK((u.dut.gb_busy_q & row_bit(6u, 0u)) != 0u,
             "warp 6 released before its drop edge");
    u.check("drop-reclaim: the drop cycle");
    u.take_edge(Stim{});

    // The first legal cycle: busy is down, and the re-claim lands here.
    u.present_idle();
    GB_CHECK((u.dut.gb_busy_q & row_bit(6u, 0u)) == 0u,
             "warp 6's x0 buffer was still busy the cycle after its drop");
    u.take_edge(Stim{});
    u.claim(6u, 24u, 0x0000'00FFu, "drop-reclaim: the re-claim");

    // The fresh load expects eight lanes and has none. A stale completion bit
    // would present a request within three cycles, carrying the OLD full mask.
    for (int i = 0; i < 6; i++) {
        u.idle("drop-reclaim: no phantom completion");
        GB_CHECK(u.dut.wbr_valid_q == 0,
                 "a re-claimed buffer presented a writeback with no fill of its "
                 "own — the previous load's completion bit survived the claim");
    }

    const Row d2 = make_row(6u, 141u);
    u.fill(6u, 0x0000'00FFu, d2, "drop-reclaim: the new load's fill");
    u.wait_for_request(8, "drop-reclaim: the new load's request");
    GB_CHECK(u.dut.wbr_dest_q == 24u && u.dut.wbr_mask_q == 0x0000'00FFu,
             "the re-claimed load retired with the dropped load's metadata");
    u.accept("drop-reclaim: accept");
    u.idle_for(3, "drop-reclaim: drained");
    GB_CHECK(u.dut.gb_busy_q == 0, "the drop-reclaim scenario left a buffer busy");
}

// ---------------------------------------------------------------------------
// A HELD REQUEST — the arbiter may not accept for a long time. Nothing may
// move: not the data face, not the metadata, and no other completion may
// sneak past.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: a request held for many cycles keeps its data "
          "stable and blocks other completions", "[rtl][lsu_gather]") {
    Unit u;
    const Row d1 = make_row(1u, 100u);
    const Row d4 = make_row(4u, 101u);
    u.claim(1u, 17u, kFullMask, "held claim w1");
    u.fill(1u, kFullMask, d1, "held fill w1");
    u.wait_for_request(8, "held request");
    GB_CHECK(u.dut.wbr_warp_q == 1u, "the held request named the wrong warp");

    const Row first = u.wbr_data();

    // Warp 4 claims and completes WHILE warp 1's request is held. Its fills
    // exercise the value RAM's write port against a live output register: the
    // held data face must not move.
    u.claim(4u, 18u, kFullMask, "held: claim w4 under a held request");
    std::vector<uint32_t> groups = split_mask(kFullMask, 4u);
    for (uint32_t g = 0; g < groups.size(); g++) {
        u.fill(4u, groups[g], d4, "held: fill w4 under a held request");
        GB_CHECK(u.dut.wbr_valid_q != 0 && u.dut.wbr_warp_q == 1u,
                 "the held request was displaced by warp 4's activity");
        GB_CHECK(u.wbr_data() == first,
                 "wbr_data_q moved while the request was held and warp 4 was "
                 "written — the value RAM's output register did not hold");
    }
    for (int i = 0; i < 20; i++) {
        u.idle("held: long wait");
        GB_CHECK(u.dut.wbr_valid_q != 0 && u.dut.wbr_warp_q == 1u &&
                     u.dut.wbr_dest_q == 17u && u.dut.wbr_mask_q == kFullMask,
                 "the held request changed while waiting for accept");
        GB_CHECK(u.wbr_data() == first,
                 "wbr_data_q moved while the request was held");
    }
    for (uint32_t l = 0; l < kLanes; l++) {
        GB_CHECK(first[l] == d1[l],
                 "the held request's lane " << l << " was " << hex(first[l])
                                            << ", want " << hex(d1[l]));
    }

    // On accept, warp 4's completion — which has been waiting the whole time —
    // is the next request, with ITS data, not a stale row.
    u.accept("held accept w1");
    u.wait_for_request(8, "held: warp 4's turn");
    GB_CHECK(u.dut.wbr_warp_q == 4u && u.dut.wbr_dest_q == 18u,
             "warp 4's completion was lost while warp 1's request was held");
    const Row second = u.wbr_data();
    for (uint32_t l = 0; l < kLanes; l++) {
        GB_CHECK(second[l] == d4[l],
                 "warp 4's lane " << l << " was " << hex(second[l]) << ", want "
                                  << hex(d4[l])
                                  << " — the output register did not re-load");
    }
    u.accept("held accept w4");
    u.idle_for(3, "held drained");
    GB_CHECK(u.dut.gb_busy_q == 0, "the held scenario left a buffer busy");
}

// ---------------------------------------------------------------------------
// A COMPLETION ARRIVING ON THE ACCEPT CYCLE — the sequencing corner: the
// buffer released this cycle must not be re-picked, and the completion that
// landed this cycle must not be lost.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: a completion landing on the accept cycle is "
          "neither lost nor double-presented", "[rtl][lsu_gather]") {
    Unit u;
    const Row d2 = make_row(2u, 110u);
    const Row d6 = make_row(6u, 111u);
    u.claim(2u, 19u, kFullMask, "accept-race claim w2");
    u.claim(6u, 20u, kFullMask, "accept-race claim w6");
    u.fill(2u, kFullMask, d2, "accept-race fill w2");
    // Warp 6's last fill is deliberately deferred to the exact cycle warp 2's
    // request is accepted.
    u.fill(6u, 0x0000FFFFu, d6, "accept-race partial fill w6");
    u.wait_for_request(8, "accept-race request w2");

    Stim tail;
    tail.accept = true;
    u.fill_tail(6u, 0xFFFF0000u, d6, false, tail,
                "accept-race: accept w2 while w6's last fill lands");

    // Warp 2 must be gone from the busy vector and must NOT present again;
    // warp 6 must retire.
    for (int i = 0; i < 3; i++) {
        u.idle("accept-race settle");
        if (u.dut.wbr_valid_q != 0) {
            GB_CHECK(u.dut.wbr_warp_q != 2u,
                     "warp 2 presented a second time after its accept");
        }
    }
    u.wait_for_request(8, "accept-race request w6");
    GB_CHECK(u.dut.wbr_warp_q == 6u && u.dut.wbr_dest_q == 20u,
             "the completion that landed on the accept cycle was lost");
    const Row got = u.wbr_data();
    for (uint32_t l = 0; l < kLanes; l++) {
        GB_CHECK(got[l] == d6[l],
                 "accept-race lane " << l << " was " << hex(got[l]) << ", want "
                                     << hex(d6[l]));
    }
    u.accept("accept-race accept w6");
    u.idle_for(3, "accept-race drained");
    GB_CHECK(u.dut.gb_busy_q == 0, "the accept-race scenario left a buffer busy");
}

// ---------------------------------------------------------------------------
// CLAIM IMMEDIATELY AFTER RELEASE — the earliest legal re-claim: gb_busy_q is
// a flop, so it drops the cycle after accept and the coalescer may claim then.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: a warp re-claims on the first cycle its busy bit "
          "clears", "[rtl][lsu_gather]") {
    Unit u;
    for (uint32_t round = 0; round < 4; round++) {
        const Row d = make_row(7u, 120u + round);
        u.claim(7u, 1u + round, kFullMask, "back-to-back claim");
        u.fill(7u, kFullMask, d, "back-to-back fill");
        u.wait_for_request(8, "back-to-back request");
        GB_CHECK(u.dut.wbr_dest_q == 1u + round,
                 "round " << round << " retired with destination "
                          << static_cast<unsigned>(u.dut.wbr_dest_q)
                          << " — a stale claim's metadata survived the release");
        const Row got = u.wbr_data();
        for (uint32_t l = 0; l < kLanes; l++) {
            GB_CHECK(got[l] == d[l],
                     "round " << round << " lane " << l << " was "
                              << hex(got[l]) << ", want " << hex(d[l])
                              << " — the previous round's row leaked through");
        }
        u.accept("back-to-back accept");
        // The very next cycle: the busy bit is down and the re-claim is legal.
        u.present_idle();
        GB_CHECK((u.dut.gb_busy_q & row_bit(7u, 0u)) == 0u,
                 "warp 7's busy bit did not clear on the cycle after accept");
        u.take_edge(Stim{});
    }
    GB_CHECK(u.dut.gb_busy_q == 0, "the back-to-back rounds left a buffer busy");
}

// ---------------------------------------------------------------------------
// READ-DURING-WRITE DISCIPLINE — a fill into warp A on the exact cycle warp
// B's row is read. That is a MIXED-address collision, which the value RAM
// defines; the same-address case is unreachable (see the module header) and is
// not driven here.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: a fill into one row on the cycle another row is "
          "read corrupts neither", "[rtl][lsu_gather]") {
    Unit u;
    const Row d0 = make_row(0u, 130u);
    const Row d3 = make_row(3u, 131u);
    u.claim(0u, 22u, kFullMask, "rdw claim w0");
    u.claim(3u, 23u, kFullMask, "rdw claim w3");
    u.fill(0u, kFullMask, d0, "rdw fill w0 (completes)");

    // Warp 0 is complete; the DUT issues its read on the first cycle it is
    // IDLE with a candidate. Start warp 3's fill run on exactly that cycle, so
    // its first BEAT — a real write into another row — shares the cycle the
    // read is accepted.
    std::vector<uint32_t> groups = split_mask(kFullMask, 2u);
    bool drove_on_read = false;
    for (int i = 0; i < 6 && !drove_on_read; i++) {
        if (u.ref.rd_go()) {
            u.fill(3u, groups[0], d3, "rdw: fill beats spanning the read cycle");
            drove_on_read = true;
        } else {
            u.idle("rdw: waiting for the read cycle");
        }
    }
    GB_CHECK(drove_on_read,
             "the scenario never found the read cycle, so the collision it "
             "exists to drive was not driven");

    u.wait_for_request(8, "rdw request w0");
    GB_CHECK(u.dut.wbr_warp_q == 0u, "the rdw scenario picked the wrong warp");
    const Row got0 = u.wbr_data();
    for (uint32_t l = 0; l < kLanes; l++) {
        GB_CHECK(got0[l] == d0[l],
                 "warp 0's lane " << l << " was " << hex(got0[l]) << ", want "
                                  << hex(d0[l])
                                  << " — a same-cycle write to another row "
                                     "disturbed the read");
    }
    u.accept("rdw accept w0");

    u.fill(3u, groups[1], d3, "rdw fill w3 (completes)");
    u.wait_for_request(8, "rdw request w3");
    GB_CHECK(u.dut.wbr_warp_q == 3u, "warp 3's load was lost");
    const Row got3 = u.wbr_data();
    for (uint32_t l = 0; l < kLanes; l++) {
        GB_CHECK(got3[l] == d3[l],
                 "warp 3's lane " << l << " was " << hex(got3[l]) << ", want "
                                  << hex(d3[l])
                                  << " — the fill driven during another row's "
                                     "read was lost or misplaced");
    }
    u.accept("rdw accept w3");
    u.idle_for(3, "rdw drained");
    GB_CHECK(u.dut.gb_busy_q == 0, "the rdw scenario left a buffer busy");
}

// ---------------------------------------------------------------------------
// RANDOMIZED SWEEP — every face driven together, always legally, against the
// mirror on every cycle.
// ---------------------------------------------------------------------------
TEST_CASE("lsu_gather_file: randomized claim/fill/accept sweep",
          "[rtl][lsu_gather]") {
    Unit u;
    std::mt19937 rng(0x6A7BE12Du);

    // A fill occupies a RUN of cycles, so a cycle budget buys far fewer
    // completions than beats; the sweep length is set from the populations
    // below rather than the populations from the length.
    constexpr int64_t kCycles = 6000;
    int64_t claims = 0;
    int64_t x0_claims = 0;
    int64_t fills = 0;
    int64_t beats = 0;
    int64_t empty_beats = 0;
    int64_t accepts = 0;
    int64_t same_cycle_fill_accept = 0;
    int64_t multi_candidate_cycles = 0;
    int64_t multi_entry_cycles = 0;
    int64_t all_busy_cycles = 0;
    int64_t gxd_pulses = 0;
    int64_t gxd_on_accept_cycles = 0;
    uint32_t gen = 200;

    // What each busy buffer was claimed with, so the checker can prove the
    // retired data is the load's own — indexed by ROW, so a value that landed
    // in a neighbouring ENTRY of the same warp is as visible as one that landed
    // in a neighbouring warp.
    std::array<Row, kRows> expect_row{};

    // The fill run currently streaming (see below): at most one exists, so its
    // beats can never interleave with another fill's.
    bool run_live = false;
    uint32_t run_row = 0;
    uint32_t run_mask = 0;
    std::vector<Beat> run_beats;
    size_t run_next = 0;

    for (int64_t t = 0; t < kCycles; t++) {
        Stim s;

        // At most one claim per cycle, never onto a busy ROW. The sweep claims
        // across the whole (warp, entry) space, which is what exercises several
        // entries of one warp in flight at once.
        std::vector<uint32_t> free_rows;
        for (uint32_t r = 0; r < kRows; r++) {
            if (!u.ref.busy[r]) {
                free_rows.push_back(r);
            }
        }
        if (!free_rows.empty() && (rng() % 100u) < 45u) {
            const uint32_t r = free_rows[rng() % free_rows.size()];
            s.claim = true;
            s.claim_warp = r / kEntries;
            s.claim_entry = r % kEntries;
            // One claim in five is an x0 destination (the drop path).
            s.claim_dest = ((rng() % 5u) == 0u) ? 0u : (1u + (rng() % 31u));
            // A spread of active masks, including the fully-converged one.
            const uint32_t roll = rng() % 100u;
            uint32_t mask = kFullMask;
            if (roll < 20u) {
                mask = 1u << (rng() % kLanes);
            } else if (roll < 55u) {
                mask = rng() | (1u << (rng() % kLanes));
            }
            s.claim_mask = mask;
            expect_row[r] = make_row(r, gen++);
        }

        // ONE FILL RUN AT A TIME (the L1's single extraction port), streaming
        // its beats one per cycle onto a busy, not-yet-complete buffer within
        // its remaining lanes. A new run starts only when the previous one's
        // control pulse has gone by, which is what makes beats non-interleaved.
        if (!run_live) {
            std::vector<uint32_t> fillable;
            for (uint32_t r = 0; r < kRows; r++) {
                if (u.ref.busy[r] && !u.ref.complete(r) &&
                    u.ref.remaining(r) != 0u) {
                    fillable.push_back(r);
                }
            }
            if (!fillable.empty() && (rng() % 100u) < 60u) {
                const uint32_t r = fillable[rng() % fillable.size()];
                const uint32_t rem = u.ref.remaining(r);
                // A "line request" grouping: a random subset of the remaining
                // lanes, and sometimes all of them.
                uint32_t sub = ((rng() % 100u) < 35u) ? rem : (rem & rng());
                if (sub == 0u) {
                    // Take the lowest remaining lane so the fill is never
                    // empty.
                    sub = rem & (~rem + 1u);
                }
                run_live = true;
                run_row = r;
                run_mask = sub;
                // One run in three straddles quarters, so a phase's lanes
                // arrive across two beats rather than one.
                run_beats = beats_of(sub, (rng() % 3u) == 0u);
                run_next = 0;
            }
        }
        if (run_live) {
            const Beat& b = run_beats[run_next];
            const bool last = (run_next + 1u == run_beats.size());
            s.beat = true;
            s.beat_warp = run_row / kEntries;
            s.beat_entry = run_row % kEntries;
            s.beat_phase = b.phase;
            s.beat_srv = b.srv;
            s.beat_last = last;
            for (uint32_t l = 0; l < kBeatLanes; l++) {
                s.beat_data[l] =
                    expect_row[run_row][b.phase * kBeatLanes + l];
            }
            if (last) {
                s.fill = true;
                s.fill_warp = s.beat_warp;
                s.fill_entry = s.beat_entry;
                s.fill_mask = run_mask;
            }
        }

        // Accept with a random delay, so requests spend time held.
        if (u.ref.wbr_valid && (rng() % 100u) < 35u) {
            s.accept = true;
        }

        // The drop face's populations, read off the mirror BEFORE the edge —
        // the same instant `check()` compares the pin against it. The
        // coincident case is the interesting one: a drop landing on an accept
        // cycle means the scoreboard sees both LSU decrement edges together,
        // which the counter's summing form is what makes safe.
        if (u.ref.gxd_valid()) {
            gxd_pulses++;
            if (s.accept) {
                gxd_on_accept_cycles++;
            }
        }

        // Before the edge: if a request is up, its payload must be the
        // claiming load's own row.
        if (u.ref.wbr_valid) {
            u.drive(s);
            u.present();
            u.assert_legal(s, "sweep");
            u.check("sweep");
            const Row got = u.wbr_data();
            const uint32_t r = u.ref.wbr_row;
            for (uint32_t l = 0; l < kLanes; l++) {
                if (((u.ref.wbr_mask >> l) & 1u) == 0u) {
                    continue;
                }
                GB_CHECK(got[l] == expect_row[r][l],
                         "sweep @cycle " << u.cycle << ": row " << r
                                         << " lane " << l << " was "
                                         << hex(got[l]) << ", want "
                                         << hex(expect_row[r][l]));
            }
            u.take_edge(s);
        } else {
            u.step(s, "sweep");
        }

        if (s.claim) {
            claims++;
            if (s.claim_dest == 0u) {
                x0_claims++;
            }
        }
        if (s.fill) {
            fills++;
        }
        if (s.beat) {
            beats++;
            if (s.beat_srv == 0u) {
                empty_beats++;
            }
        }
        if (s.accept) {
            accepts++;
        }
        if (s.fill && s.accept) {
            same_cycle_fill_accept++;
        }
        if (run_live) {
            run_next++;
            if (run_next == run_beats.size()) {
                run_live = false;
            }
        }
        uint32_t cands = 0;
        uint32_t warps_multi = 0;
        for (uint32_t w = 0; w < kWarps; w++) {
            uint32_t busy_here = 0;
            for (uint32_t e = 0; e < kEntries; e++) {
                const uint32_t r = row_of(w, e);
                if (u.ref.candidate(r)) {
                    cands++;
                }
                if (u.ref.busy[r]) {
                    busy_here++;
                }
            }
            if (busy_here >= 2u) {
                warps_multi++;
            }
        }
        if (cands >= 2u) {
            multi_candidate_cycles++;
        }
        if (warps_multi > 0u) {
            multi_entry_cycles++;
        }
        if (u.ref.busy_bits() == kFullMask) {
            all_busy_cycles++;
        }
    }

    // The sweep is only evidence if it exercised the populations it exists
    // for: the drop path, contended selection, the accept race, and the
    // all-buffers-busy structural-hazard state the coalescer stalls on. The
    // fill floors are stated per RUN and per BEAT — a fill occupies a run of
    // cycles, so a per-cycle completion floor would be unreachable by
    // construction and would assert nothing.
    GB_CHECK(claims > 300, "the sweep issued too few claims: " << claims);
    GB_CHECK(x0_claims > 40, "the sweep issued too few x0 loads: " << x0_claims);
    GB_CHECK(fills > 800, "the sweep issued too few fill runs: " << fills);
    GB_CHECK(beats > 4000, "the sweep issued too few fill beats: " << beats);
    GB_CHECK(empty_beats > 1000,
             "the sweep never drove an EMPTY beat, so the all-clear "
             "byte-enable write went unexercised: " << empty_beats);
    GB_CHECK(accepts > 150, "the sweep accepted too few requests: " << accepts);
    GB_CHECK(same_cycle_fill_accept > 30,
             "the sweep never landed a COMPLETION on an accept cycle — the "
             "accept-race population the dedicated directed case pins: "
                 << same_cycle_fill_accept);
    GB_CHECK(multi_candidate_cycles > 100,
             "the sweep never contended the selection: " << multi_candidate_cycles);
    GB_CHECK(all_busy_cycles > 20,
             "the sweep never filled every buffer, so the structural-hazard "
             "state went unexercised: " << all_busy_cycles);
    // The drop face is only proven by the mirror if the sweep actually dropped
    // buffers, and the coincident-with-accept population is what exercises the
    // scoreboard's two LSU decrement edges landing together.
    GB_CHECK(gxd_pulses > 40,
             "the sweep never exercised the x0-drop completion face: "
                 << gxd_pulses);
    GB_CHECK(gxd_on_accept_cycles > 0,
             "the sweep never landed an x0 drop on an accept cycle, so the two "
             "LSU decrement edges were never coincident: "
                 << gxd_on_accept_cycles);
    GB_CHECK(multi_entry_cycles > 500,
             "the sweep never held two ENTRIES of one warp in flight at once, "
             "so the file's whole reason for having more than one went "
             "unexercised: " << multi_entry_cycles);
}
