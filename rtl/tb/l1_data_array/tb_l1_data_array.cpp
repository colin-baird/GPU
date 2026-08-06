// tb_l1_data_array — SMOKE coverage for rtl/core/l1_data_array.sv (and the
// storage it instantiates, rtl/core/l1_bank_array.sv), the L1 data cache array
// and its shared, beat-serialized lane<->line port (spec §5.2.1 *Write port*,
// §5.3 *Read hit*, §5.3.1 *Port model*, §5.2's per-byte store rule). The unit
// is standalone — no cache controller or lane-side LSU/coalescer instantiates
// it — and in its exploration window while the lane<->line timing campaign is
// open, so per rtl/CLAUDE.md
// § Test-authoring timing this is the mechanical smoke gate rather than a
// directed L1 suite: a randomized sweep of the four operations against a small,
// self-contained reference model, plus the timing shape the module header
// states explicitly (grant, BEATS + 3 latency, one-operation-per-BEATS
// throughput with the regrant at the PENULTIMATE FABRIC-A beat, busy refusal,
// the three-cycle store -> same-row-reader / store -> fill turnaround, and the
// per-operation state that must ride the beat pipeline for the overlapping
// regrant to be correct — which with the fabric split in two now means state
// that must ride it TWO stages, since a retiring operation's last FABRIC-B beat
// runs while the successor already owns the beat-group rank). The adversarial
// ladder — SVA, mutation gates, lockstep against the timing model — is authored
// once the unit's shape settles.
//
// THE REFERENCE is written from the module header alone, never from observed
// DUT behavior, and it carries its own copy of the array: 256 lines of 32
// words, all zero at power up (the prim_ram_sdp_be wrapper's documented
// power-up state). GATHER rotates the addressed byte down to bit 0 (a logical
// right shift, zero-filling from the top) and size/sign extends it. SCATTER
// applies ACTIVE lanes in ASCENDING lane order onto the stored line, so a later
// lane's byte(s) overwrite an earlier lane's — the header's per-BYTE
// highest-lane-wins rule, realized for free by the iteration order rather than
// restated as its own predicate — and bytes no lane names must survive
// untouched, which is the whole point of composing through byte enables.
// FILL replaces the stored line and extracts from the payload it installed.
// LINE_READ returns the stored line unshaped.
#include "catch.hpp"

// Two DUT builds share this file. The default is the shipped shape
// (BEAT_LANES 8, BEATS 4); defining L1_TB_ONE_BEAT selects the degenerate
// BEAT_LANES = LANES elaboration (the sim's regression anchor config), where
// every scenario runs at BEATS = 1 — the one configuration in which the
// SELECT-stage store-pending term is load-bearing (it is the sole guard on
// the store's first post-grant cycle, before the later stages' terms arm;
// at BEATS >= 2 it is elaboration-gated out as redundant).
#ifdef L1_TB_ONE_BEAT
#include "Vl1_data_array_ob.h"
using L1Dut = Vl1_data_array_ob;
#else
#include "Vl1_data_array.h"
using L1Dut = Vl1_data_array;
#endif
#include "verilated.h"

#include <array>
#include <cstdint>
#include <random>
#include <string>

namespace {

// ---------------------------------------------------------------------------
// Geometry, restated from the module header / shipped defaults rather than
// read from the DUT: LANES 32, BEAT_LANES 8, LINES 256, LINE_WORDS 32,
// WORD_W 32, TAG_W 16.
// ---------------------------------------------------------------------------
constexpr int kLanes = 32;
#ifdef L1_TB_ONE_BEAT
constexpr int kBeats = 1;                              // LANES / BEAT_LANES
#else
constexpr int kBeats = 4;                              // LANES / BEAT_LANES
#endif
constexpr int kLineWords = 32;
constexpr int kLineBytes = kLineWords * 4;             // 128
constexpr int kLines = 256;
constexpr int kOffW = 7;                               // clog2(kLineBytes)
constexpr int kOffWords = (kLanes * kOffW + 31) / 32;  // 7
constexpr int kPayloadWords = kLanes;                  // 1024 b as 32 words

constexpr uint8_t kOpGather = 0;
constexpr uint8_t kOpScatter = 1;
constexpr uint8_t kOpFill = 2;
constexpr uint8_t kOpLineRead = 3;

constexpr uint8_t kSzByte = 0;
constexpr uint8_t kSzHalf = 1;
constexpr uint8_t kSzWord = 2;

// ---------------------------------------------------------------------------
// The port's timing shape, from the module header. Written once here so no
// scenario hand-solves one.
//   - a granted operation's result appears BEATS + 3 cycles after the grant
//     cycle (the array read's two stages, the select stage, the FABRIC-A beat
//     run, and the FABRIC-B beat behind it), uniformly for all four
//     operations — a SCATTER's completion pulse included, even though its last
//     array write landed one cycle earlier, at grant + BEATS + 2;
//   - the port regrants at the PENULTIMATE FABRIC-A beat, grant + BEATS, so a
//     stream sustains one operation per BEATS cycles. FABRIC-B is a pure
//     pipeline extension: it moved the latency, not the cadence;
//   - a store's writes are outstanding from its grant through its final COMPOSE
//     beat — the per-byte merge and the array write run in FABRIC-B, one cycle
//     behind the FABRIC-A beat that produced their inputs — so a SAME-ROW
//     reader or any FILL behind it is granted only at store grant + BEATS + 3.
//     A different-row reader, and a following store, pay nothing. The window
//     therefore expires on exactly the cycle the store publishes its completion
//     pulse, which is what kStoreTurnaroundGrant == kLatency says;
//   - a predecessor's result therefore lands kResultLead cycles after its
//     SUCCESSOR's grant (latency minus cadence), which is where a chained
//     stream must look for it.
// ---------------------------------------------------------------------------
constexpr int64_t kLatency = kBeats + 3;
constexpr int64_t kCadence = kBeats;
constexpr int64_t kStoreTurnaroundGrant = kBeats + 3;
constexpr int64_t kResultLead = kLatency - kCadence;

// A row no scenario ever addresses, used to interrogate the backward wire with
// a command that cannot collide with the operation under test. Scenarios assert
// this invariant rather than assuming it.
constexpr uint32_t kProbeRow = 250u;

// One Catch2 assertion per call: a scenario body that checked nothing is then
// visibly different from one that passed, which a bare FAIL-on-failure macro
// cannot show (it reports zero assertions either way). The failure path keeps
// the streamed message; the passing path is one boolean REQUIRE, so nothing is
// stringified per check.
#define L1_CHECK(cond, msg)            \
    do {                               \
        const bool l1_ok = (cond);     \
        if (!l1_ok) {                  \
            FAIL(msg);                 \
        }                              \
        REQUIRE(l1_ok);                \
    } while (0)

// ---------------------------------------------------------------------------
// The flat-vector port convention for cmd_off_q (7 b/lane, which does not
// divide 32): field `lane` owns bits [lane*7 +: 7] across the word array.
// Every other wide port here is a whole multiple of 32 b wide and is indexed
// directly, one array element per lane/word.
// ---------------------------------------------------------------------------
void set_field(uint32_t* words, int lo, int width, uint32_t value) {
    const uint32_t mask = width >= 32 ? 0xFFFFFFFFu : ((1u << width) - 1u);
    value &= mask;
    const int word = lo / 32;
    const int offset = lo % 32;
    words[word] = (words[word] & ~(mask << offset)) | (value << offset);
    if (offset + width > 32) {
        const int carried = offset + width - 32;
        const uint32_t hi_mask = (1u << carried) - 1u;
        words[word + 1] =
            (words[word + 1] & ~hi_mask) | ((value >> (32 - offset)) & hi_mask);
    }
}

// ---------------------------------------------------------------------------
// One operation
// ---------------------------------------------------------------------------
struct Op {
    uint8_t op = kOpGather;
    uint8_t size = kSzWord;
    bool sgn = false;
    uint32_t mask = 0xFFFFFFFFu;
    uint32_t row = 0;
    std::array<uint32_t, kLanes> off{};             // byte offset in the line
    std::array<uint32_t, kPayloadWords> payload{};  // store words, or the line
    uint16_t tag = 0;
};

uint32_t sign_extend(uint32_t value, int bits) {
    const uint32_t sign_bit = 1u << (bits - 1);
    if ((value & sign_bit) != 0u) {
        return value | (~0u << bits);
    }
    return value & ((1u << bits) - 1u);
}

void place_byte(uint32_t& word, int byte_idx, uint32_t value) {
    const uint32_t shift = static_cast<uint32_t>(byte_idx) * 8u;
    word = (word & ~(0xFFu << shift)) | ((value & 0xFFu) << shift);
}

using Line = std::array<uint32_t, kLineWords>;

// GATHER/FILL extraction: rotate the addressed byte down to bit 0, then size
// and sign/zero extend. Computed for every lane, active or not — inactive
// lanes' offsets are don't-care per the input contract, so their entries are
// meaningless, never wrong; callers only read active-lane entries.
std::array<uint32_t, kLanes> extract_ref(const Op& op, const Line& line) {
    std::array<uint32_t, kLanes> out{};
    for (int l = 0; l < kLanes; l++) {
        const uint32_t offset = op.off[static_cast<size_t>(l)];
        const uint32_t word = line[offset >> 2];
        const uint32_t rotated = word >> ((offset & 3u) * 8u);
        uint32_t val;
        if (op.size == kSzByte) {
            const uint32_t b = rotated & 0xFFu;
            val = op.sgn ? sign_extend(b, 8) : b;
        } else if (op.size == kSzHalf) {
            const uint32_t h = rotated & 0xFFFFu;
            val = op.sgn ? sign_extend(h, 16) : h;
        } else {
            val = rotated;
        }
        out[static_cast<size_t>(l)] = val;
    }
    return out;
}

// SCATTER: apply ACTIVE lanes onto the stored line in ASCENDING lane order, so
// a later lane's byte(s) overwrite an earlier lane's — the header's per-BYTE
// highest-lane-wins rule, which this reference gets for free from the iteration
// order. Bytes no active lane names are never assigned, which is the byte-enable
// contract stated as code.
void scatter_ref(const Op& op, Line& line) {
    for (int l = 0; l < kLanes; l++) {
        if (((op.mask >> l) & 1u) == 0u) continue;
        const uint32_t offset = op.off[static_cast<size_t>(l)];
        const size_t word_idx = offset >> 2;
        const int byte_in_word = static_cast<int>(offset & 3u);
        const uint32_t data = op.payload[static_cast<size_t>(l)];
        if (op.size == kSzByte) {
            place_byte(line[word_idx], byte_in_word, data);
        } else if (op.size == kSzHalf) {
            place_byte(line[word_idx], byte_in_word, data);
            place_byte(line[word_idx], byte_in_word + 1, data >> 8);
        } else {
            line[word_idx] = data;
        }
    }
}

// The reference array: the same power-up state the wrapper documents.
struct Ref {
    std::array<Line, kLines> mem{};

    // Applies `op`'s side effect and returns the result rank the DUT must
    // publish for it (unused for a store).
    std::array<uint32_t, kLanes> apply(const Op& op) {
        Line& line = mem[static_cast<size_t>(op.row)];
        std::array<uint32_t, kLanes> result{};
        switch (op.op) {
            case kOpGather:
                result = extract_ref(op, line);
                break;
            case kOpScatter:
                scatter_ref(op, line);
                break;
            case kOpFill: {
                Line installed{};
                for (int w = 0; w < kLineWords; w++) {
                    installed[static_cast<size_t>(w)] =
                        op.payload[static_cast<size_t>(w)];
                }
                result = extract_ref(op, installed);
                line = installed;
                break;
            }
            default:  // kOpLineRead
                for (int w = 0; w < kLineWords; w++) {
                    result[static_cast<size_t>(w)] = line[static_cast<size_t>(w)];
                }
                break;
        }
        return result;
    }
};

// ---------------------------------------------------------------------------
// Random op generation, honoring the input contract: every ACTIVE lane's offset
// addresses a naturally-aligned access of the operation's size. Inactive lanes'
// offsets/payload words are don't-care by the contract; the generator fills
// them too (deterministically), which is what lets a scenario poison them
// deliberately. Rows are drawn from a small pool so stores and reads actually
// collide on the same line.
// ---------------------------------------------------------------------------
constexpr int kRowPool = 6;
constexpr std::array<uint32_t, kRowPool> kRows = {0u, 1u, 17u, 128u, 200u, 255u};

class OpGen {
public:
    explicit OpGen(uint32_t seed) : rng_(seed) {}

    uint32_t next() { return static_cast<uint32_t>(rng_()); }

    uint32_t aligned_offset(uint8_t size) {
        const uint32_t word_idx = next() % static_cast<uint32_t>(kLineWords);
        uint32_t byte_in_word;
        if (size == kSzByte) {
            byte_in_word = next() % 4u;
        } else if (size == kSzHalf) {
            byte_in_word = (next() % 2u) * 2u;
        } else {
            byte_in_word = 0u;
        }
        return word_idx * 4u + byte_in_word;
    }

    Op make(uint8_t which_op, uint32_t mask) {
        Op op;
        op.op = which_op;
        op.mask = mask;
        op.size = static_cast<uint8_t>(size_dist_(rng_));
        op.sgn = bit_dist_(rng_) != 0;
        op.tag = static_cast<uint16_t>(next() & 0xFFFFu);
        op.row = kRows[static_cast<size_t>(next() % kRowPool)];
        for (int l = 0; l < kLanes; l++) {
            op.off[static_cast<size_t>(l)] = aligned_offset(op.size);
        }
        for (int w = 0; w < kPayloadWords; w++) {
            op.payload[static_cast<size_t>(w)] = next();
        }
        return op;
    }

private:
    std::mt19937 rng_;
    std::uniform_int_distribution<int> size_dist_{0, 2};
    std::uniform_int_distribution<int> bit_dist_{0, 1};
};

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------
class Unit {
public:
    L1Dut dut;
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
        cycle = 0;
    }

    // Idle presents a GATHER-shaped nothing: cmd_valid low, so no command is
    // staged, but cmd_op_q still reads OP_GATHER, which is what makes the
    // write-turnaround refusal observable on an otherwise idle cycle.
    void idle_inputs() {
        dut.cmd_valid_q = 0;
        dut.cmd_op_q = kOpGather;
        dut.cmd_size_q = 0;
        dut.cmd_signed_q = 0;
        dut.cmd_mask_q = 0;
        dut.cmd_row_q = 0;
        dut.cmd_tag_q = 0;
        for (int i = 0; i < kOffWords; i++) dut.cmd_off_q[i] = 0;
        for (int i = 0; i < kPayloadWords; i++) dut.cmd_payload_q[i] = 0;
    }

    // Drives every command port from `op`, leaving cmd_valid_q asserted. Does
    // not advance the clock — callers decide whether the presentation is a
    // grant (port free) or a refused probe.
    void present_op(const Op& op) {
        dut.cmd_valid_q = 1;
        dut.cmd_op_q = op.op;
        dut.cmd_size_q = op.size;
        dut.cmd_signed_q = op.sgn ? 1 : 0;
        dut.cmd_mask_q = op.mask;
        dut.cmd_row_q = static_cast<uint8_t>(op.row);
        dut.cmd_tag_q = op.tag;
        for (int i = 0; i < kOffWords; i++) dut.cmd_off_q[i] = 0;
        for (int l = 0; l < kLanes; l++) {
            set_field(&dut.cmd_off_q[0], l * kOffW, kOffW,
                      op.off[static_cast<size_t>(l)]);
        }
        for (int w = 0; w < kPayloadWords; w++) {
            dut.cmd_payload_q[w] = op.payload[static_cast<size_t>(w)];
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

    bool stall() const { return dut.cmd_stall != 0; }
    bool out_valid() const { return dut.out_valid_q != 0; }

    // Interrogates the backward wire for a HYPOTHETICAL command on the current
    // cycle: cmd_valid_q is low, so it can never be granted, but cmd_stall is a
    // function of cmd_op_q and cmd_row_q, so one cycle can be asked about
    // several commands. That is the whole point of the row-comparing turnaround
    // rule — the verdict differs by op and row on the same cycle.
    bool stall_for(uint8_t op, uint32_t row) {
        dut.cmd_valid_q = 0;
        dut.cmd_op_q = op;
        dut.cmd_row_q = static_cast<uint8_t>(row);
        dut.eval();
        return dut.cmd_stall != 0;
    }

    // Presents `op` and requires the grant to land THIS cycle. Returns the
    // grant cycle in the module header's own convention: the array read is
    // issued on the grant cycle, the select stage runs grant + 1 .. grant +
    // BEATS, FABRIC-A beat b executes on grant + 2 + b, FABRIC-B beat b on
    // grant + 3 + b, and out_valid_q asserts BEATS + 3 cycles after the grant.
    int64_t grant(const Op& op) {
        present_op(op);
        present();
        L1_CHECK(!stall(), "the port refused a grant on a free cycle");
        const int64_t g = cycle;
        advance();
        return g;
    }

    std::array<uint32_t, kLanes> read_data() const {
        std::array<uint32_t, kLanes> out{};
        for (int i = 0; i < kLanes; i++) {
            out[static_cast<size_t>(i)] =
                static_cast<uint32_t>(dut.out_data_q[i]);
        }
        return out;
    }
};

// Checks the result rank against the reference for `op`, plus the echoed
// metadata (mask, op, tag). A store publishes no data — its result is the
// array, checked separately by reading the line back. Inactive extraction slots
// are unspecified (the RTL fills every slot regardless of the active bit — see
// the beat-group rank) and are deliberately skipped; a consumer is expected to
// gate reads by out_mask_q, which this DOES check.
void check_result(Unit& u, const Op& op,
                  const std::array<uint32_t, kLanes>& want,
                  const std::string& label) {
    L1_CHECK(u.dut.out_tag_q == op.tag, label << ": out_tag_q mismatch");
    L1_CHECK(u.dut.out_mask_q == op.mask,
             label << ": out_mask_q did not echo cmd_mask_q");
    L1_CHECK(u.dut.out_op_q == op.op, label << ": out_op_q did not echo "
             "cmd_op_q");
    if (op.op == kOpScatter) return;
    const auto got = u.read_data();
    if (op.op == kOpLineRead) {
        for (int w = 0; w < kLineWords; w++) {
            L1_CHECK(got[static_cast<size_t>(w)] == want[static_cast<size_t>(w)],
                     label << ": line word " << w << " mismatch: got "
                           << got[static_cast<size_t>(w)] << ", want "
                           << want[static_cast<size_t>(w)]);
        }
        return;
    }
    for (int l = 0; l < kLanes; l++) {
        if (((op.mask >> l) & 1u) == 0u) continue;
        L1_CHECK(got[static_cast<size_t>(l)] == want[static_cast<size_t>(l)],
                 label << ": lane " << l << " extraction mismatch: got "
                       << got[static_cast<size_t>(l)] << ", want "
                       << want[static_cast<size_t>(l)]);
    }
}

// Grants `op` on a free port, asserts NO result appears before
// grant + BEATS + 3 (negative-space, every intermediate cycle), asserts the
// backward wire's shape on every one of those cycles — busy until the
// penultimate fabric beat, free from it, and the store turnaround qualified by
// op and row — then asserts the result appears exactly at grant + BEATS + 3 and
// matches the reference. Would fail if the sequencer were stubbed to complete
// in 0 cycles (out_valid_q would assert immediately, failing the negative-space
// loop) or if the latency or the regrant point moved either direction.
//
// The store turnaround is asserted as an EQUALITY, which needs one probe past
// the loop: the window now expires exactly on the result cycle, so the loop
// sees only refusals and the grant-side half of the equality is pinned at
// grant + BEATS + 3 below. A turnaround that never ended would otherwise pass.
void run_and_check(Unit& u, const Op& op, const std::string& label) {
    L1_CHECK(op.row != kProbeRow,
             label << ": the scenario used the reserved probe row, so the "
                      "turnaround probes below would be same-row by accident");
    const auto want = u.ref.apply(op);
    const int64_t g = u.grant(op);
    for (int64_t t = g + 1; t < g + kLatency; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.out_valid(),
                 label << ": out_valid_q asserted early at cycle " << t);
        // Busy until the port's regrant point, free from it on.
        const bool busy = (t < g + kCadence);
        L1_CHECK(u.stall_for(kOpGather, kProbeRow) == busy,
                 label << ": at cycle " << t << " a non-colliding reader was "
                       << (busy ? "granted before the regrant point"
                                : "refused at or after the regrant point"));
        if (op.op == kOpScatter) {
            // A store's writes are outstanding from its grant through its final
            // COMPOSE beat, so a SAME-ROW reader and any fill are refused for
            // exactly that window — even on the cycles a different-row reader is
            // welcome. The window's far end is one cycle past this loop (the
            // result cycle), so it is pinned after it; here the equality's
            // refusal half is what runs.
            const bool writing = (t < g + kStoreTurnaroundGrant);
            L1_CHECK(u.stall_for(kOpGather, op.row) == writing,
                     label << ": at cycle " << t << " a SAME-ROW reader was "
                           << (writing ? "not refused behind a store"
                                       : "still refused after the store's last "
                                         "write had been accepted"));
            L1_CHECK(u.stall_for(kOpFill, kProbeRow) == writing,
                     label << ": at cycle " << t << " a fill was "
                           << (writing ? "not refused behind a store (one write "
                                         "port)"
                                       : "still refused after the store's last "
                                         "write had been accepted"));
        } else if (!busy) {
            // Nothing writes behind a non-store, so nothing is turned around.
            L1_CHECK(!u.stall_for(kOpFill, kProbeRow),
                     label << ": at cycle " << t << " a fill was refused with "
                              "no store in flight");
        }
        u.idle_inputs();
        u.present();
        u.advance();
    }
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(),
             label << ": out_valid_q did not assert at grant + BEATS + 3");
    check_result(u, op, want, label);
    if (op.op == kOpScatter) {
        // The grant-side half of the turnaround equality, on the one cycle the
        // loop above cannot reach: every one of the store's array writes has
        // now been accepted, so the same-row reader and the fill it was holding
        // must both be welcome. Without this the refusal loop alone would be
        // satisfied by a turnaround that never expires.
        L1_CHECK(!u.stall_for(kOpGather, op.row),
                 label << ": a SAME-ROW reader was still refused at grant + "
                          "BEATS + 3, after the store's last compose write had "
                          "been accepted");
        L1_CHECK(!u.stall_for(kOpFill, kProbeRow),
                 label << ": a fill was still refused at grant + BEATS + 3, "
                          "after the store's last compose write had been "
                          "accepted");
    }
    u.idle_inputs();
    u.present();
    u.advance();
}

// Reads line `row` back out of the DUT through a LINE_READ and compares it to
// the reference array. This is the only way a store's effect is observable, so
// every store scenario ends here.
void check_line(Unit& u, uint32_t row, const std::string& label) {
    Op rd;
    rd.op = kOpLineRead;
    rd.row = row;
    rd.mask = 0u;
    rd.tag = static_cast<uint16_t>(0xC000u | row);
    // A LINE_READ of the row a store just composed is the same-row case, so it
    // may have to wait out the store's turnaround; poll the backward wire
    // rather than assuming.
    const auto want = u.ref.apply(rd);
    u.present_op(rd);
    u.present();
    int guard = 0;
    while (u.stall()) {
        u.advance();
        u.present_op(rd);
        u.present();
        L1_CHECK(++guard < 8, label << ": the port never freed for a line "
                 "read");
    }
    const int64_t g = u.cycle;
    u.advance();
    for (int64_t t = g + 1; t < g + kLatency; t++) {
        u.idle_inputs();
        u.present();
        u.advance();
    }
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), label << ": the line read produced no result");
    check_result(u, rd, want, label);
    u.advance();
}

// Advances a just-granted operation from its grant cycle `g` to its REGRANT
// POINT (g + BEATS, the penultimate fabric beat), asserting that the port stays
// busy for every cycle in between. Leaves the harness sitting on the regrant
// cycle with nothing presented, so the caller decides what to grant there.
// Says nothing about out_valid_q: in a chained stream a PREDECESSOR's result
// legitimately lands inside this occupancy (that overlap is the throughput
// claim, checked explicitly by the cadence scenarios).
void run_to_regrant(Unit& u, int64_t g, const std::string& label) {
    for (int64_t t = g + 1; t < g + kCadence; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(u.stall(), label << ": the port went free at cycle " << t
                                  << ", before its regrant point");
        u.advance();
    }
}

// Idles the port from the current cycle until `until` (exclusive), presenting
// nothing.
void idle_until(Unit& u, int64_t until) {
    while (u.cycle < until) {
        u.idle_inputs();
        u.present();
        u.advance();
    }
}

}  // namespace

// ===========================================================================
// Reset and power-up
// ===========================================================================
TEST_CASE("L1DataArray: reset leaves the port idle", "[rtl][l1_data_array]") {
    Unit u;
    for (int i = 0; i < 4; i++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.stall(), "reset: cmd_stall set while idle");
        L1_CHECK(!u.out_valid(), "reset: out_valid_q set");
        u.advance();
    }
}

TEST_CASE("L1DataArray: an untouched line reads back as the wrapper's "
          "documented power-up zeros",
          "[rtl][l1_data_array]") {
    Unit u;
    check_line(u, 42u, "power-up line 42");
    check_line(u, 255u, "power-up line 255");
}

// ===========================================================================
// GATHER / FILL: per-lane word selection, byte rotate, size/sign extension
// ===========================================================================
TEST_CASE("L1DataArray: a fill installs the line and extracts every active "
          "lane from it",
          "[rtl][l1_data_array][fill]") {
    Unit u;
    OpGen gen(0xF111u);
    for (int iter = 0; iter < 60; iter++) {
        const uint32_t mask = (iter % 5 == 0) ? gen.next() : 0xFFFFFFFFu;
        const Op op = gen.make(kOpFill, mask);
        run_and_check(u, op, "fill iter " + std::to_string(iter));
        // The install is only observable through the array: read it back.
        check_line(u, op.row, "fill iter " + std::to_string(iter) + " readback");
    }
}

TEST_CASE("L1DataArray: a gather sources the array, rotating and "
          "sign/zero-extending each active lane",
          "[rtl][l1_data_array][gather]") {
    Unit u;
    OpGen gen(0xC0FFEEu);
    // Seed every pooled row with a fill so the gathers read real data.
    for (int r = 0; r < kRowPool; r++) {
        Op seed = gen.make(kOpFill, 0xFFFFFFFFu);
        seed.row = kRows[static_cast<size_t>(r)];
        run_and_check(u, seed, "gather seed row " + std::to_string(r));
    }
    for (int iter = 0; iter < 200; iter++) {
        const uint32_t mask = (iter % 5 == 0) ? gen.next() : 0xFFFFFFFFu;
        const Op op = gen.make(kOpGather, mask);
        run_and_check(u, op, "gather iter " + std::to_string(iter));
    }
}

// ===========================================================================
// SCATTER: compose-in-array, ascending-lane order, per-byte winner
// ===========================================================================
TEST_CASE("L1DataArray: a store composes into the array in ascending lane "
          "order",
          "[rtl][l1_data_array][scatter]") {
    Unit u;
    OpGen gen(0x5EED1u);
    for (int r = 0; r < kRowPool; r++) {
        Op seed = gen.make(kOpFill, 0xFFFFFFFFu);
        seed.row = kRows[static_cast<size_t>(r)];
        run_and_check(u, seed, "scatter seed row " + std::to_string(r));
    }
    for (int iter = 0; iter < 150; iter++) {
        const uint32_t mask = (iter % 4 == 0) ? gen.next() : 0xFFFFFFFFu;
        const Op op = gen.make(kOpScatter, mask);
        const std::string label = "scatter iter " + std::to_string(iter);
        run_and_check(u, op, label);
        check_line(u, op.row, label + " readback");
    }
}

TEST_CASE("L1DataArray: bytes no lane names survive a store untouched",
          "[rtl][l1_data_array][scatter]") {
    Unit u;
    OpGen gen(0xBEEFu);
    // Install a known line, then store to exactly one byte of it. Every other
    // byte must read back unchanged — the byte-enable contract, which a
    // whole-word or whole-line write would break loudly.
    Op fill = gen.make(kOpFill, 0xFFFFFFFFu);
    fill.row = 7u;
    run_and_check(u, fill, "single-byte store: install");

    Op st = gen.make(kOpScatter, 1u << 13);
    st.row = 7u;
    st.size = kSzByte;
    st.off[13] = 19u * 4u + 2u;
    st.payload[13] = 0xA5u;
    run_and_check(u, st, "single-byte store");
    check_line(u, 7u, "single-byte store readback");
}

TEST_CASE("L1DataArray: two lanes writing different bytes of one word both "
          "land",
          "[rtl][l1_data_array][scatter]") {
    Unit u;
    OpGen gen(11);
    // Lanes 2 and 5 share beat 0. Different bytes of the same word: a per-WORD
    // winner rule (rather than the header's per-BYTE rule) would let the later
    // lane's whole word clobber the earlier lane's byte, which this catches.
    Op op = gen.make(kOpScatter, (1u << 2) | (1u << 5));
    op.row = 3u;
    op.size = kSzByte;
    const uint32_t word_idx = 9;
    op.off[2] = word_idx * 4 + 0;
    op.off[5] = word_idx * 4 + 1;
    op.payload[2] = 0xAAu;
    op.payload[5] = 0xBBu;
    run_and_check(u, op, "different-byte co-land");
    check_line(u, 3u, "different-byte co-land readback");
}

TEST_CASE("L1DataArray: a same-beat store conflict is won by the "
          "highest-indexed lane",
          "[rtl][l1_data_array][scatter]") {
    Unit u;
    OpGen gen(12);
    // Lanes 1 and 6: both in beat 0 (lanes 0-7), same byte, different data.
    Op op = gen.make(kOpScatter, (1u << 1) | (1u << 6));
    op.row = 4u;
    op.size = kSzByte;
    const uint32_t word_idx = 7;
    op.off[1] = word_idx * 4 + 2;
    op.off[6] = word_idx * 4 + 2;
    op.payload[1] = 0x11u;
    op.payload[6] = 0x66u;
    run_and_check(u, op, "same-beat conflict");
    check_line(u, 4u, "same-beat conflict readback");
    // Stated absolutely, not only through the reference: byte 2 of word 7 must
    // carry lane 6's datum.
    L1_CHECK(((u.ref.mem[4][word_idx] >> 16) & 0xFFu) == 0x66u,
             "lane 6 (the higher index) did not win the same-beat conflict");
}

TEST_CASE("L1DataArray: a cross-beat store conflict is won by the "
          "highest-indexed lane",
          "[rtl][l1_data_array][scatter]") {
    Unit u;
    OpGen gen(13);
    // At the default shape lane 3 is in beat 0 and lane 20 in beat 2: beats
    // run in ascending lane order and each is its own array write, so lane
    // 20's beat overwrites lane 3's byte — the rule extending across beats
    // "for free" that the module header claims, realized by the M10K rather
    // than by a register. In the one-beat build both lanes share the single
    // beat and this case collapses onto the same-beat priority scenario —
    // still a valid check, but not distinct coverage there.
    Op op = gen.make(kOpScatter, (1u << 3) | (1u << 20));
    op.row = 5u;
    op.size = kSzByte;
    const uint32_t word_idx = 10;
    op.off[3] = word_idx * 4 + 1;
    op.off[20] = word_idx * 4 + 1;
    op.payload[3] = 0x33u;
    op.payload[20] = 0xCCu;
    run_and_check(u, op, "cross-beat conflict");
    check_line(u, 5u, "cross-beat conflict readback");
    L1_CHECK(((u.ref.mem[5][word_idx] >> 8) & 0xFFu) == 0xCCu,
             "lane 20 (the higher index, a later beat) did not win the "
             "cross-beat conflict");
}

// ===========================================================================
// Inactive lanes contribute nothing
// ===========================================================================
TEST_CASE("L1DataArray: inactive lanes contribute nothing to a store",
          "[rtl][l1_data_array][scatter]") {
    Unit u;
    OpGen gen(0xBADC0DEu);
    Op fill = gen.make(kOpFill, 0xFFFFFFFFu);
    fill.row = 9u;
    run_and_check(u, fill, "poison: install");

    Op op = gen.make(kOpScatter, 0xFFFFFFFFu);
    op.row = 9u;
    // Deactivate lane 9 and poison its offset/data to target a word no OTHER
    // active lane touches, with a value that would visibly corrupt that word if
    // the port mistakenly applied an inactive lane.
    const uint32_t poison_word = 31;
    for (int l = 0; l < kLanes; l++) {
        if (l == 9) continue;
        if ((op.off[static_cast<size_t>(l)] >> 2) == poison_word) {
            op.off[static_cast<size_t>(l)] = (poison_word == 0 ? 1u : 0u) * 4u;
        }
    }
    op.off[9] = poison_word * 4u;
    op.payload[9] = 0xDEADBEEFu;
    op.mask = 0xFFFFFFFFu & ~(1u << 9);
    const uint32_t before = u.ref.mem[9][poison_word];
    // The reference (built from op.mask, which excludes lane 9) is the oracle:
    // if this test passed with lane 9 left active in op.mask, it would prove
    // nothing about inactivity.
    run_and_check(u, op, "poisoned inactive lane");
    check_line(u, 9u, "poisoned inactive lane readback");
    L1_CHECK(u.ref.mem[9][poison_word] == before,
             "the poisoned word changed even though its only writer was "
             "inactive");
}

TEST_CASE("L1DataArray: inactive lanes do not perturb an active lane's "
          "extraction",
          "[rtl][l1_data_array][gather]") {
    Unit u;
    OpGen gen(0xFACADEu);
    Op fill = gen.make(kOpFill, 0xFFFFFFFFu);
    fill.row = 11u;
    run_and_check(u, fill, "perturb: install");

    Op op;
    op.op = kOpGather;
    op.row = 11u;
    op.size = kSzByte;
    op.sgn = false;
    op.mask = 1u << 4;  // only lane 4 is active
    op.tag = 0x1234u;
    for (int l = 0; l < kLanes; l++) {
        op.off[static_cast<size_t>(l)] = gen.next() % kLineBytes;
    }

    Op variant = op;
    variant.tag = 0x1235u;
    // Perturb an INACTIVE lane's offset only. Byte size needs no alignment, so
    // any of the 128 positions is legal regardless of activity.
    variant.off[7] = (op.off[7] + 61u) % kLineBytes;

    run_and_check(u, op, "baseline extraction");
    const auto base = u.read_data();
    run_and_check(u, variant, "perturbed extraction");
    const auto perturbed = u.read_data();

    L1_CHECK(base[4] == perturbed[4],
             "lane 4's value changed when only an INACTIVE lane's offset "
             "moved: got " << perturbed[4] << ", was " << base[4]);
}

// ===========================================================================
// Timing shape
// ===========================================================================
TEST_CASE("L1DataArray: cmd_stall is busy until the penultimate fabric beat",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(1);
    L1_CHECK(!u.stall(), "idle: cmd_stall asserted with nothing granted");
    const Op op = gen.make(kOpGather, 0xFFFFFFFFu);
    const auto want = u.ref.apply(op);
    const int64_t g = u.grant(op);
    for (int64_t t = g + 1; t < g + kCadence; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(u.stall(),
                 "cycle " << t << ": cmd_stall low before the regrant point");
        L1_CHECK(!u.out_valid(),
                 "cycle " << t << ": out_valid_q asserted before the result");
        u.advance();
    }
    // t = g + BEATS: the penultimate fabric beat, and the last cycle of this
    // operation's select stage. The port must offer the regrant slot here — the
    // whole one-per-BEATS claim rests on it — and keep offering it on the final
    // beat too. This op writes nothing, so no turnaround term applies.
    for (int64_t t = g + kCadence; t < g + kLatency; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.stall(),
                 "cycle " << t << ": the port refused an available regrant "
                             "slot at or after the penultimate beat");
        L1_CHECK(!u.out_valid(),
                 "cycle " << t << ": out_valid_q asserted before grant + "
                             "BEATS + 3");
        u.advance();
    }
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "out_valid_q did not assert at grant + BEATS + 3");
    check_result(u, op, want, "stall shape");
    u.advance();
    // The pulse is one cycle wide: with no regrant, the port is idle and silent
    // the cycle after.
    u.idle_inputs();
    u.present();
    L1_CHECK(!u.out_valid(),
             "out_valid_q stayed high past its one-cycle pulse");
    L1_CHECK(!u.stall(), "the port did not return to idle after the pulse");
}

TEST_CASE("L1DataArray: a grant refused while busy leaves no trace",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(7);
    Op seed = gen.make(kOpFill, 0xFFFFFFFFu);
    seed.row = 2u;
    run_and_check(u, seed, "refusal: install");

    Op a = gen.make(kOpGather, 0xFFFFFFFFu);
    a.row = 2u;
    Op poison = gen.make(kOpScatter, 0xFFFFFFFFu);
    poison.row = 2u;
    for (int l = 0; l < kLanes; l++) {
        poison.payload[static_cast<size_t>(l)] =
            0xFEEDFACEu ^ (static_cast<uint32_t>(l) << 24);
    }
    const auto want = u.ref.apply(a);

    const int64_t g = u.grant(a);
    for (int64_t t = g + 1; t < g + kCadence; t++) {
        // Presented every cycle before the regrant point: must be refused every
        // time.
        u.present_op(poison);
        u.present();
        L1_CHECK(u.stall(),
                 "cycle " << t << ": a mid-occupancy presentation was not "
                 "refused");
        u.advance();
    }
    for (int64_t t = g + kCadence; t < g + kLatency; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.stall(), "cycle " << t << ": the port refused an available "
                 "regrant slot");
        u.advance();
    }
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "op a's result did not present");
    // If the grant wire had ignored cmd_stall even once above, the poison
    // store would have been captured and either corrupted op a's extraction or
    // written the array.
    check_result(u, a, want, "op a after refused mid-occupancy presentations");
    u.advance();
    // The reference was never told about the poison store, so this comparison
    // fails outright if any refused presentation reached the array.
    check_line(u, 2u, "line 2 after refused store presentations");
}

TEST_CASE("L1DataArray: back-to-back reads sustain one operation per BEATS "
          "cycles",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(99);
    Op seed = gen.make(kOpFill, 0xFFFFFFFFu);
    seed.row = 17u;
    run_and_check(u, seed, "cadence: install");

    constexpr int kChain = 5;
    std::array<Op, kChain> ops;
    std::array<std::array<uint32_t, kLanes>, kChain> wants{};
    for (int i = 0; i < kChain; i++) {
        // Alternate gather and line read: both source the array on their grant
        // cycle, so the chain exercises the back-to-back read handoff — the
        // successor's read is accepted while the retiring op still has two
        // fabric beats to run, and lands on rd_line_q exactly when it stops
        // needing the line.
        ops[static_cast<size_t>(i)] =
            gen.make(i % 2 == 0 ? kOpGather : kOpLineRead, 0xFFFFFFFFu);
        ops[static_cast<size_t>(i)].row = 17u;
        wants[static_cast<size_t>(i)] = u.ref.apply(ops[static_cast<size_t>(i)]);
    }

    std::array<int64_t, kChain> grants{};
    grants[0] = u.grant(ops[0]);
    for (int i = 1; i < kChain; i++) {
        const int64_t prev = grants[static_cast<size_t>(i - 1)];
        for (int64_t t = prev + 1; t < prev + kCadence; t++) {
            u.idle_inputs();
            u.present();
            if (i >= 2 && t == prev + kResultLead) {
                // Exactly grant[i-2] + BEATS + 3: op i-2's result must appear
                // WHILE op i-1's occupancy is still running — the overlap the
                // throughput claim requires. A harness that serialized accept
                // -> latency -> consume -> accept would never reach this state.
                const std::string label =
                    "op " + std::to_string(i - 2) + " (mid-occupancy overlap)";
                L1_CHECK(u.out_valid(), label << ": result did not appear "
                         "inside the successor's occupancy");
                check_result(u, ops[static_cast<size_t>(i - 2)],
                             wants[static_cast<size_t>(i - 2)], label);
            } else {
                L1_CHECK(!u.out_valid(),
                         "cycle " << t << ": a stray result appeared");
            }
            L1_CHECK(u.stall(), "cycle " << t << ": the port went free before "
                     "its regrant point, breaking the cadence claim");
            u.advance();
        }
        // The penultimate fabric beat: grant op i with zero bubble.
        grants[static_cast<size_t>(i)] = u.grant(ops[static_cast<size_t>(i)]);
        L1_CHECK(grants[static_cast<size_t>(i)] == prev + kCadence,
                 "grant " << i << " landed off-cadence: "
                          << grants[static_cast<size_t>(i)] << " vs expected "
                          << (prev + kCadence));
    }

    // Drain the last two results.
    const int64_t last = grants[kChain - 1];
    for (int64_t t = last + 1; t < last + kLatency; t++) {
        u.idle_inputs();
        u.present();
        if (t == last + kResultLead) {
            const std::string label = "op " + std::to_string(kChain - 2);
            L1_CHECK(u.out_valid(), label << ": result did not appear");
            check_result(u, ops[kChain - 2], wants[kChain - 2], label);
        }
        u.advance();
    }
    u.idle_inputs();
    u.present();
    const std::string label = "op " + std::to_string(kChain - 1);
    L1_CHECK(u.out_valid(),
             label << ": result did not present at its own grant + BEATS + 3");
    check_result(u, ops[kChain - 1], wants[kChain - 1], label);
    u.advance();
}

TEST_CASE("L1DataArray: back-to-back stores sustain the same cadence, and a "
          "same-line reader behind them pays a three-cycle turnaround",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(0x51051u);
    Op seed = gen.make(kOpFill, 0xFFFFFFFFu);
    seed.row = 33u;
    run_and_check(u, seed, "turnaround: install");

    // Three stores back to back. A store's compose beats write the array at
    // grant + 3 .. grant + BEATS + 2, and the NEXT store's first compose write
    // lands the cycle AFTER this one's last — one write per cycle, never two in
    // a cycle — so store -> store needs no bubble and the two never contend for
    // the one write port. Pushing the merge a stage later moved the whole
    // window, not its length, which is why the cadence claim is untouched.
    constexpr int kChain = 3;
    std::array<Op, kChain> ops;
    for (int i = 0; i < kChain; i++) {
        ops[static_cast<size_t>(i)] = gen.make(kOpScatter, 0xFFFFFFFFu);
        ops[static_cast<size_t>(i)].row = 33u;
    }

    int64_t prev = -1;
    for (int i = 0; i < kChain; i++) {
        u.ref.apply(ops[static_cast<size_t>(i)]);
        if (i == 0) {
            prev = u.grant(ops[0]);
            continue;
        }
        run_to_regrant(u, prev, "store " + std::to_string(i - 1));
        // The penultimate fabric beat: another STORE is granted with no bubble.
        const int64_t g = u.grant(ops[static_cast<size_t>(i)]);
        L1_CHECK(g == prev + kCadence,
                 "store " << i << " landed off-cadence: " << g
                          << " vs expected " << (prev + kCadence));
        prev = g;
    }

    // Now a SAME-LINE reader behind the last store — the §5.3.2 write-through
    // staging case. It must be refused until every one of the store's writes
    // has been accepted, which is three cycles past the ordinary regrant point,
    // and it must then see the composed bytes of all THREE stores: the
    // turnaround is exactly what orders the last compose ahead of this read,
    // and it is one cycle longer than it was before the merge moved stages.
    Op rd = gen.make(kOpGather, 0xFFFFFFFFu);
    rd.row = 33u;
    const auto want = u.ref.apply(rd);
    for (int64_t t = prev + 1; t < prev + kStoreTurnaroundGrant; t++) {
        u.present_op(rd);
        u.present();
        L1_CHECK(u.stall(),
                 "cycle " << t << ": a same-line reader was granted before the "
                 "store's writes had all been accepted");
        u.advance();
    }
    u.present_op(rd);
    u.present();
    L1_CHECK(!u.stall(), "the same-line turnaround cost more than three "
             "cycles");
    const int64_t g = u.cycle;
    L1_CHECK(g == prev + kStoreTurnaroundGrant,
             "the reader landed at cycle " << g << ", expected "
                                           << (prev + kStoreTurnaroundGrant));
    u.advance();
    idle_until(u, g + kLatency);
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "the post-turnaround reader produced no result");
    // The reader must see every one of the three stores: the turnaround is
    // exactly what orders the last compose ahead of this read.
    check_result(u, rd, want, "post-turnaround read");
    u.advance();
}

TEST_CASE("L1DataArray: a reader to another line is granted behind a store "
          "with no bubble",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(0xD1FFu);
    // Two distinct lines with known contents.
    Op seed_a = gen.make(kOpFill, 0xFFFFFFFFu);
    seed_a.row = 33u;
    run_and_check(u, seed_a, "cross-line: install 33");
    Op seed_b = gen.make(kOpFill, 0xFFFFFFFFu);
    seed_b.row = 34u;
    run_and_check(u, seed_b, "cross-line: install 34");

    Op st = gen.make(kOpScatter, 0xFFFFFFFFu);
    st.row = 33u;
    u.ref.apply(st);
    Op rd = gen.make(kOpGather, 0xFFFFFFFFu);
    rd.row = 34u;

    const int64_t gs = u.grant(st);
    run_to_regrant(u, gs, "cross-line store");
    // At the regrant point the verdict differs BY ROW on the same cycle: the
    // store's own line is refused, another line is not.
    u.idle_inputs();
    u.present();
    L1_CHECK(u.stall_for(kOpGather, 33u),
             "the store's own line was readable while its writes were still "
             "outstanding");
    L1_CHECK(!u.stall_for(kOpGather, 34u),
             "a reader to another line was refused behind a store");
    L1_CHECK(u.stall_for(kOpFill, 34u),
             "a fill was granted while a store still owned the write port");

    // The reader's array read is accepted on the very cycle one of the store's
    // compose writes is, and its extraction runs while the rest of them are
    // still landing — all in the OTHER row, which is the whole reason the
    // wrapper's different-row independence makes this legal.
    const auto want = u.ref.apply(rd);
    const int64_t gr = u.grant(rd);
    L1_CHECK(gr == gs + kCadence,
             "the cross-line reader landed at cycle " << gr << ", expected "
                                                      << (gs + kCadence));
    idle_until(u, gr + kLatency);
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "the cross-line reader produced no result");
    check_result(u, rd, want, "cross-line read behind a store");
    u.advance();
    // Both lines must be exactly what the reference says: the store's tail
    // beats belong to line 33, not to the reader's line and not to a
    // successor's row.
    check_line(u, 33u, "stored line after a cross-line overlap");
    check_line(u, 34u, "read line after a cross-line overlap");
}

// Grants `a`, grants `b` on a's regrant point, and requires BOTH results to be
// exactly what the reference says. Two distinct overlaps are in play, one per
// fabric stage. The retiring operation's final FABRIC-A beat (ga + BEATS + 1)
// runs one cycle AFTER the successor's grant has reloaded the operand record,
// so everything that beat reads — a fill's extraction source, the operation
// controls — must ride the beat-group rank. Its final FABRIC-B beat
// (ga + BEATS + 2) runs one cycle after the successor's FIRST select cycle has
// reloaded THAT rank, so everything the shaping stage, the per-byte merge and
// the result rank read — the extracted words, the byte selects, the
// size/signedness, the published mask/tag/op, and the compose products and
// write row — must have ridden one stage further, into the mid-rank and the
// compose rank beside it.
void overlap_pair(Unit& u, const Op& a, const Op& b, const std::string& label) {
    const auto want_a = u.ref.apply(a);
    const auto want_b = u.ref.apply(b);
    const int64_t ga = u.grant(a);
    run_to_regrant(u, ga, label + ": leading op");
    const int64_t gb = u.grant(b);
    L1_CHECK(gb == ga + kCadence,
             label << ": the overlapping grant landed at cycle " << gb
                   << ", expected " << (ga + kCadence));

    // The leading op's remaining beats — its last FABRIC-A beat and its last
    // FABRIC-B beat — run entirely on staged state, and publish nothing until
    // the schedule says so.
    for (int64_t t = gb + 1; t < ga + kLatency; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.out_valid(), label << ": the leading result appeared early, "
                                          "at cycle " << t);
        u.advance();
    }
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(),
             label << ": the leading result did not appear at its own grant + "
                      "BEATS + 3");
    check_result(u, a, want_a, label + ": leading op across the overlap");
    u.advance();

    idle_until(u, gb + kLatency);
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), label << ": the trailing result never appeared");
    check_result(u, b, want_b, label + ": trailing op");
    u.advance();
}

TEST_CASE("L1DataArray: an operation granted at the regrant point does not "
          "disturb the retiring one",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(0x0FE11u);

    // The leading op is a FILL in both pairs: its extraction source is the
    // payload it is installing, the one WIDE per-operation datum the fabric
    // still reads on the final beat. Sizes and signedness differ across each
    // pair too, so an operation control read from the record rather than the
    // rank reshapes the leading op's last eight lanes.
    Op a = gen.make(kOpFill, 0xFFFFFFFFu);
    a.row = 21u;
    a.tag = 0xA5A5u;
    a.size = kSzByte;
    a.sgn = true;
    for (int l = 0; l < kLanes; l++) {
        a.off[static_cast<size_t>(l)] = gen.aligned_offset(a.size);
    }

    // FILL behind FILL: the successor's own line staging is what would clobber
    // the leading fill's source if it were captured at grant instead of one
    // cycle behind the record.
    Op b = gen.make(kOpFill, 0x0F0F0F0Fu);
    b.row = 22u;
    b.tag = 0x5A5Au;
    b.size = kSzWord;
    b.sgn = false;
    for (int l = 0; l < kLanes; l++) {
        b.off[static_cast<size_t>(l)] = gen.aligned_offset(b.size);
    }
    overlap_pair(u, a, b, "fill behind fill");
    check_line(u, 21u, "the leading fill's line after a fill/fill overlap");
    check_line(u, 22u, "the trailing fill's line after a fill/fill overlap");

    // FILL then SCATTER: the successor's operation differs, so a rank control
    // captured at grant would make the leading fill's last beat behave like a
    // store (writing nothing into the result rank) and publish the wrong op.
    Op c = gen.make(kOpFill, 0xFFFF0000u);
    c.row = 23u;
    c.tag = 0x1357u;
    Op d = gen.make(kOpScatter, 0x0000FFFFu);
    d.row = 24u;
    d.tag = 0x2468u;
    overlap_pair(u, c, d, "scatter behind fill");
    check_line(u, 23u, "the fill's line after a scatter/fill overlap");
    check_line(u, 24u, "the store's line after a scatter/fill overlap");
}

TEST_CASE("L1DataArray: a retiring operation's FABRIC-B beat is immune to the "
          "successor already owning the beat-group rank",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(0xFABBu);
    // The overlap this case exists for: with the regrant at grant + BEATS, the
    // successor's FIRST FABRIC-A beat and the retiring operation's LAST
    // FABRIC-B beat are the SAME cycle. The beat-group rank therefore describes
    // the SUCCESSOR while the shaping stage is still finishing the predecessor,
    // so anything FABRIC-B or the result rank reads from that rank instead of
    // from the mid-rank publishes the wrong operation's state. Every pair below
    // differs in op, size, signedness, tag and mask so each of those reads is
    // individually fatal.
    Op seed_a = gen.make(kOpFill, 0xFFFFFFFFu);
    seed_a.row = 40u;
    for (int w = 0; w < kPayloadWords; w++) {
        // Bytes with the sign bit set in every word, so a byte-sized SIGNED
        // gather is visibly different from the same bits read as a word — which
        // is what makes a misread size/signedness detectable rather than lucky.
        seed_a.payload[static_cast<size_t>(w)] =
            0xF0E1D2C3u ^ (static_cast<uint32_t>(w) * 0x11111111u);
    }
    run_and_check(u, seed_a, "fabric-B overlap: install 40");
    Op seed_b = gen.make(kOpFill, 0xFFFFFFFFu);
    seed_b.row = 41u;
    for (int w = 0; w < kPayloadWords; w++) {
        seed_b.payload[static_cast<size_t>(w)] =
            0x8F9EADBCu ^ (static_cast<uint32_t>(w) * 0x07070707u);
    }
    run_and_check(u, seed_b, "fabric-B overlap: install 41");

    // A signed BYTE gather retiring under a LINE_READ. If the shaping controls
    // came from the beat-group rank, the gather's LAST beat would be shaped with
    // the line read's identity controls (word-sized, unshifted); if the metadata
    // did, the gather would publish the line read's op, tag and mask.
    Op a;
    a.op = kOpGather;
    a.row = 40u;
    a.size = kSzByte;
    a.sgn = true;
    a.mask = 0xFFFFFFFFu;
    a.tag = 0xBEEFu;
    for (int l = 0; l < kLanes; l++) {
        a.off[static_cast<size_t>(l)] = gen.aligned_offset(a.size);
    }
    Op b;
    b.op = kOpLineRead;
    b.row = 41u;
    b.size = kSzWord;
    b.sgn = false;
    b.mask = 0x0000FFFFu;
    b.tag = 0x0BADu;
    for (int l = 0; l < kLanes; l++) {
        // A line read ignores per-lane offsets by construction — its FABRIC-A
        // word select is the beat's constant slice and its byte select is
        // staged as zero — so give it legal, word-aligned, NON-ZERO offsets
        // that would visibly permute the returned line if they were consulted.
        b.off[static_cast<size_t>(l)] =
            static_cast<uint32_t>((l * 7 + 3) % kLineWords) * 4u;
    }
    L1_CHECK(a.op != b.op && a.tag != b.tag && a.mask != b.mask,
             "the pair must differ in op, tag and mask, or a metadata read "
             "from the wrong rank would go unnoticed");
    overlap_pair(u, a, b, "signed-byte gather retiring under a line read");

    // The mirror: a LINE_READ retiring under a signed BYTE gather. A line read
    // passes the shaping stage unshaped because its controls are staged as the
    // identity in FABRIC-A; reading them live from the rank instead would let
    // the successor's byte size shape the line read's last eight words.
    Op c;
    c.op = kOpLineRead;
    c.row = 40u;
    c.size = kSzWord;
    c.sgn = false;
    c.mask = 0xF0F0F0F0u;
    c.tag = 0xF00Du;
    for (int l = 0; l < kLanes; l++) {
        c.off[static_cast<size_t>(l)] =
            static_cast<uint32_t>((l * 11 + 5) % kLineWords) * 4u;
    }
    Op d;
    d.op = kOpGather;
    d.row = 41u;
    d.size = kSzByte;
    d.sgn = true;
    d.mask = 0xFFFFFFFFu;
    d.tag = 0x0FF0u;
    for (int l = 0; l < kLanes; l++) {
        d.off[static_cast<size_t>(l)] = gen.aligned_offset(d.size);
    }
    L1_CHECK(c.op != d.op && c.tag != d.tag && c.mask != d.mask,
             "the mirror pair must differ in op, tag and mask too");
    overlap_pair(u, c, d, "line read retiring under a signed-byte gather");

    // Neither line moved: both operations are reads, so the array is untouched.
    check_line(u, 40u, "row 40 after the fabric-B overlaps");
    check_line(u, 41u, "row 41 after the fabric-B overlaps");
}

TEST_CASE("L1DataArray: a store's tail beats write its own row when a "
          "successor is granted over them",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(0x0B0Eu);
    Op seed_a = gen.make(kOpFill, 0xFFFFFFFFu);
    seed_a.row = 3u;
    run_and_check(u, seed_a, "tail rows: install 3");
    Op seed_b = gen.make(kOpFill, 0xFFFFFFFFu);
    seed_b.row = 4u;
    run_and_check(u, seed_b, "tail rows: install 4");

    // Two stores to DIFFERENT rows at full cadence. The write row must ride the
    // pipeline all the way to the COMPOSE rank: A's last compose write runs at
    // ga + BEATS + 2, by which cycle B's grant has reloaded the operand record
    // AND B's first select cycle has reloaded the beat-group rank, so a row
    // taken from EITHER of those would land A's upper lanes in B's row —
    // visible in BOTH lines.
    Op a = gen.make(kOpScatter, 0xFFFFFFFFu);
    a.row = 3u;
    Op b = gen.make(kOpScatter, 0xFFFFFFFFu);
    b.row = 4u;
    u.ref.apply(a);
    u.ref.apply(b);

    const int64_t ga = u.grant(a);
    run_to_regrant(u, ga, "tail rows: store A");
    const int64_t gb = u.grant(b);
    L1_CHECK(gb == ga + kCadence,
             "the second store landed off-cadence: " << gb << " vs "
                                                     << (ga + kCadence));
    idle_until(u, gb + kLatency + 1);
    check_line(u, 3u, "row 3 after two overlapped stores");
    check_line(u, 4u, "row 4 after two overlapped stores");
}

TEST_CASE("L1DataArray: an unused regrant slot costs exactly one bubble",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(0x1A7Eu);
    Op seed = gen.make(kOpFill, 0xFFFFFFFFu);
    seed.row = 17u;
    run_and_check(u, seed, "late grant: install");

    Op a = gen.make(kOpGather, 0xFFFFFFFFu);
    a.row = 17u;
    const auto want_a = u.ref.apply(a);
    Op b = gen.make(kOpGather, 0xFFFFFFFFu);
    b.row = 17u;
    const auto want_b = u.ref.apply(b);

    const int64_t ga = u.grant(a);
    run_to_regrant(u, ga, "late grant: op A");
    // The regrant slot passes unused — no command is presented on it.
    u.idle_inputs();
    u.present();
    L1_CHECK(!u.stall_for(kOpGather, kProbeRow),
             "the regrant slot was not offered");
    u.advance();
    // One cycle late, on A's FINAL FABRIC-A beat: still legal, and B simply
    // starts its own schedule from there.
    const int64_t gb = u.grant(b);
    L1_CHECK(gb == ga + kCadence + 1,
             "the late grant landed at cycle " << gb << ", expected "
                                               << (ga + kCadence + 1));
    // A's own result is untouched by the late successor: still grant + BEATS+3.
    idle_until(u, ga + kLatency);
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(),
             "A's result moved when its regrant slot went unused");
    check_result(u, a, want_a, "op A with a late successor");
    u.advance();
    idle_until(u, gb + kLatency);
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "the late-granted op produced no result");
    check_result(u, b, want_b, "op B after a one-cycle bubble");
    u.advance();
}
