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
// states explicitly (grant, BEATS + 1 latency, one-operation-per-BEATS
// throughput, busy refusal, the store -> non-store write turnaround). The
// adversarial ladder — SVA, mutation gates, lockstep against the timing model —
// is authored once the unit's shape settles.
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

#include "Vl1_data_array.h"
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
constexpr int kBeats = 4;                              // LANES / BEAT_LANES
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

// A Catch2 failure that costs nothing on the passing path.
#define L1_CHECK(cond, msg)            \
    do {                               \
        if (!(cond)) {                 \
            FAIL(msg);                 \
        }                              \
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
    Vl1_data_array dut;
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

    // Presents `op` and requires the grant to land THIS cycle. Returns the
    // grant cycle in the module header's own convention: beat g executes on
    // grant + 1 + g, out_valid_q asserts BEATS + 1 cycles after it.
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
// grant + BEATS + 1 (negative-space, every intermediate cycle), asserts the
// write-turnaround shape on the final beat's own cycle, then asserts the result
// appears exactly at grant + BEATS + 1 and matches the reference. Would fail if
// the sequencer were stubbed to complete in 0 cycles (out_valid_q would assert
// immediately, failing the negative-space loop) or if BEATS were miscounted
// either direction.
void run_and_check(Unit& u, const Op& op, const std::string& label) {
    const auto want = u.ref.apply(op);
    const int64_t g = u.grant(op);
    for (int64_t t = g + 1; t < g + kBeats; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.out_valid(),
                 label << ": out_valid_q asserted early at cycle " << t);
        L1_CHECK(u.stall(),
                 label << ": cmd_stall dropped before the final beat (cycle "
                       << t << ")");
        u.advance();
    }
    // The final beat's own cycle. A regrant is legal there UNLESS this is a
    // store, whose composed write lands on this very edge: idle_inputs()
    // presents an OP_GATHER-shaped command, which would need the read port.
    u.idle_inputs();
    u.present();
    if (op.op == kOpScatter) {
        L1_CHECK(u.stall(), label << ": a reading command was NOT refused on "
                 "the cycle a store's final compose writes the array");
    } else {
        L1_CHECK(!u.stall(), label << ": the final beat's own cycle refused an "
                 "available regrant slot");
    }
    u.advance();
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(),
             label << ": out_valid_q did not assert at grant + BEATS + 1");
    check_result(u, op, want, label);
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
    // A LINE_READ granted straight after a store must wait one cycle for the
    // write turnaround; poll the backward wire rather than assuming.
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
    for (int64_t t = g + 1; t <= g + kBeats; t++) {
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
    // Lane 3 is in beat 0, lane 20 is in beat 2: beats run in ascending lane
    // order and each is its own array write, so lane 20's beat overwrites lane
    // 3's byte — the rule extending across beats "for free" that the module
    // header claims, now realized by the M10K rather than by a register.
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
TEST_CASE("L1DataArray: cmd_stall is busy except when idle or on the final "
          "beat",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(1);
    L1_CHECK(!u.stall(), "idle: cmd_stall asserted with nothing granted");
    const Op op = gen.make(kOpGather, 0xFFFFFFFFu);
    const auto want = u.ref.apply(op);
    const int64_t g = u.grant(op);
    for (int64_t t = g + 1; t < g + kBeats; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(u.stall(),
                 "cycle " << t << ": cmd_stall low on a non-final busy beat");
        L1_CHECK(!u.out_valid(),
                 "cycle " << t << ": out_valid_q asserted before the final "
                 "beat");
        u.advance();
    }
    // t = g + BEATS: the final beat's own cycle. This op writes nothing, so a
    // regrant must be legal.
    u.idle_inputs();
    u.present();
    L1_CHECK(!u.stall(), "the final beat's own cycle refused a regrant");
    u.advance();
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "out_valid_q did not assert at grant + BEATS + 1");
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
    for (int64_t t = g + 1; t < g + kBeats; t++) {
        // Presented every non-final busy cycle: must be refused every time.
        u.present_op(poison);
        u.present();
        L1_CHECK(u.stall(),
                 "cycle " << t << ": a mid-occupancy presentation was not "
                 "refused");
        u.advance();
    }
    u.idle_inputs();
    u.present();
    L1_CHECK(!u.stall(), "the final beat's own cycle refused an available "
             "regrant slot");
    u.advance();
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
        // cycle, so the chain exercises the back-to-back read handoff (a
        // regrant's read is accepted on the same edge the retiring op's final
        // beat consumes the previous read's data).
        ops[static_cast<size_t>(i)] =
            gen.make(i % 2 == 0 ? kOpGather : kOpLineRead, 0xFFFFFFFFu);
        ops[static_cast<size_t>(i)].row = 17u;
        wants[static_cast<size_t>(i)] = u.ref.apply(ops[static_cast<size_t>(i)]);
    }

    std::array<int64_t, kChain> grants{};
    grants[0] = u.grant(ops[0]);
    for (int i = 1; i < kChain; i++) {
        const int64_t prev = grants[static_cast<size_t>(i - 1)];
        for (int64_t t = prev + 1; t < prev + kBeats; t++) {
            u.idle_inputs();
            u.present();
            if (t == prev + 1 && i >= 2) {
                // Exactly grant[i-2] + BEATS + 1: op i-2's result must appear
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
            L1_CHECK(u.stall(), "cycle " << t << ": the port went free "
                     "mid-occupancy, breaking the back-to-back claim");
            u.advance();
        }
        // The final beat's own cycle: grant op i with zero bubble.
        grants[static_cast<size_t>(i)] = u.grant(ops[static_cast<size_t>(i)]);
        L1_CHECK(grants[static_cast<size_t>(i)] == prev + kBeats,
                 "grant " << i << " landed off-cadence: "
                          << grants[static_cast<size_t>(i)] << " vs expected "
                          << (prev + kBeats));
    }

    // Drain the last two results.
    const int64_t last = grants[kChain - 1];
    for (int64_t t = last + 1; t < last + kBeats; t++) {
        u.idle_inputs();
        u.present();
        if (t == last + 1) {
            const std::string label = "op " + std::to_string(kChain - 2);
            L1_CHECK(u.out_valid(), label << ": result did not appear");
            check_result(u, ops[kChain - 2], wants[kChain - 2], label);
        }
        u.advance();
    }
    u.idle_inputs();
    u.present();
    u.advance();
    u.idle_inputs();
    u.present();
    const std::string label = "op " + std::to_string(kChain - 1);
    L1_CHECK(u.out_valid(),
             label << ": result did not present at its own grant + BEATS + 1");
    check_result(u, ops[kChain - 1], wants[kChain - 1], label);
    u.advance();
}

TEST_CASE("L1DataArray: back-to-back stores sustain the same cadence, and only "
          "a following reader pays the write turnaround",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(0x51051u);
    Op seed = gen.make(kOpFill, 0xFFFFFFFFu);
    seed.row = 33u;
    run_and_check(u, seed, "turnaround: install");

    // Three stores back to back. A store's beats write the array, but the NEXT
    // store's first write is a cycle later, so store -> store needs no bubble.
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
        for (int64_t t = prev + 1; t < prev + kBeats; t++) {
            u.idle_inputs();
            u.present();
            L1_CHECK(u.stall(), "cycle " << t << ": the port went free "
                     "mid-store");
            u.advance();
        }
        // The final beat's own cycle: another STORE is granted with no bubble,
        // because its own writes start a cycle later than this one's last.
        const int64_t g = u.grant(ops[static_cast<size_t>(i)]);
        L1_CHECK(g == prev + kBeats,
                 "store " << i << " landed off-cadence: " << g
                          << " vs expected " << (prev + kBeats));
        prev = g;
    }

    // Now a reader behind the last store: refused on the final beat, granted
    // the cycle after — exactly one cycle of write turnaround.
    for (int64_t t = prev + 1; t < prev + kBeats; t++) {
        u.idle_inputs();
        u.present();
        u.advance();
    }
    Op rd = gen.make(kOpGather, 0xFFFFFFFFu);
    rd.row = 33u;
    const auto want = u.ref.apply(rd);
    u.present_op(rd);
    u.present();
    L1_CHECK(u.stall(), "a reader was granted on the cycle a store's final "
             "compose writes the array");
    u.advance();
    u.present_op(rd);
    u.present();
    L1_CHECK(!u.stall(), "the write turnaround cost more than one cycle");
    const int64_t g = u.cycle;
    L1_CHECK(g == prev + kBeats + 1,
             "the reader landed at cycle " << g << ", expected "
                                           << (prev + kBeats + 1));
    u.advance();
    for (int64_t t = g + 1; t <= g + kBeats; t++) {
        u.idle_inputs();
        u.present();
        u.advance();
    }
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "the post-turnaround reader produced no result");
    // The reader must see every one of the three stores: the turnaround is
    // exactly what orders the last compose ahead of this read.
    check_result(u, rd, want, "post-turnaround read");
    u.advance();
}
