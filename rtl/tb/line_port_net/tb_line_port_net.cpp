// tb_line_port_net — SMOKE coverage for rtl/core/line_port_net.sv, the L1's
// shared, beat-serialized lane<->line network (spec §5.2.1 *Write port*,
// §5.3 *Read hit*, §5.3.1 *Port model*). The unit is standalone (no L1, LSU
// or coalescer exists in RTL yet) and in its exploration window pending the
// P15 fit — its shape is expected to move on the result — so per
// rtl/CLAUDE.md § Test-authoring timing this is the mechanical smoke gate
// rather than a directed L1 suite: a randomized sweep of gather/scatter
// operations against a small, self-contained reference model, plus the
// timing shape the module header states explicitly (grant, BEATS + 1
// latency, one-operation-per-BEATS throughput, busy refusal). The
// adversarial ladder — SVA, mutation gates, lockstep against the timing
// model — is authored once the unit's shape settles.
//
// THE REFERENCE is written from the module header alone, never from observed
// DUT behavior. GATHER rotates the addressed byte down to bit 0 (a logical
// right shift, zero-filling from the top) and size/sign extends it. SCATTER
// composes a line by applying ACTIVE lanes in ASCENDING lane order onto the
// presented cmd_line_q, so a later lane's byte(s) overwrite an earlier
// lane's — the header's per-BYTE highest-lane-wins rule, realized for free
// by the iteration order rather than restated as its own predicate.
#include "catch.hpp"

#include "Vline_port_net.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <random>
#include <string>

namespace {

// ---------------------------------------------------------------------------
// Geometry, restated from the module header / shipped defaults rather than
// read from the DUT: LANES 32, BEAT_LANES 8, LINE_WORDS 32, WORD_W 32,
// TAG_W 16.
// ---------------------------------------------------------------------------
constexpr int kLanes = 32;
constexpr int kBeats = 4;                             // LANES / BEAT_LANES
constexpr int kLineWords = 32;
constexpr int kLineBytes = kLineWords * 4;             // 128
constexpr int kOffW = 7;                               // clog2(kLineBytes)
constexpr int kOffWords = (kLanes * kOffW + 31) / 32;  // 7

constexpr uint8_t kDirGather = 0;
constexpr uint8_t kDirScatter = 1;
constexpr uint8_t kSzByte = 0;
constexpr uint8_t kSzHalf = 1;
constexpr uint8_t kSzWord = 2;

// A Catch2 failure that costs nothing on the passing path.
#define LP_CHECK(cond, msg)            \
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
uint32_t get_field(const uint32_t* words, int lo, int width) {
    const int word = lo / 32;
    const int offset = lo % 32;
    uint64_t raw = static_cast<uint64_t>(words[word]) >> offset;
    if (offset + width > 32) {
        raw |= static_cast<uint64_t>(words[word + 1]) << (32 - offset);
    }
    const uint32_t mask = width >= 32 ? 0xFFFFFFFFu : ((1u << width) - 1u);
    return static_cast<uint32_t>(raw) & mask;
}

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
    bool scatter = false;
    uint8_t size = kSzWord;
    bool sgn = false;
    uint32_t mask = 0xFFFFFFFFu;
    std::array<uint32_t, kLanes> off{};       // byte offset within the line
    std::array<uint32_t, kLanes> data{};      // scatter store data
    std::array<uint32_t, kLineWords> line{};  // the presented line
    uint16_t tag = 0;
};

uint32_t sign_extend(uint32_t value, int bits) {
    const uint32_t sign_bit = 1u << (bits - 1);
    if ((value & sign_bit) != 0u) {
        return value | (~0u << bits);
    }
    return value & ((1u << bits) - 1u);
}

// ---------------------------------------------------------------------------
// THE REFERENCE MODEL
// ---------------------------------------------------------------------------

// GATHER: rotate the addressed byte down to bit 0, then size/sign extend.
// Computed for every lane, active or not — inactive lanes' offsets are
// don't-care per the input contract, so their entries are meaningless, never
// wrong; callers of this reference only ever read active-lane entries.
std::array<uint32_t, kLanes> gather_ref(const Op& op) {
    std::array<uint32_t, kLanes> out{};
    for (int l = 0; l < kLanes; l++) {
        const uint32_t offset = op.off[static_cast<size_t>(l)];
        const uint32_t word = op.line[offset >> 2];
        const uint32_t byte_in_word = offset & 3u;
        const uint32_t rotated = word >> (byte_in_word * 8u);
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

void place_byte(uint32_t& word, int byte_idx, uint32_t value) {
    const uint32_t shift = static_cast<uint32_t>(byte_idx) * 8u;
    word = (word & ~(0xFFu << shift)) | ((value & 0xFFu) << shift);
}

struct ScatterResult {
    std::array<uint32_t, kLineWords> line{};
    std::array<bool, static_cast<size_t>(kLineBytes)> be{};
};

// SCATTER: apply ACTIVE lanes onto the presented line in ASCENDING lane
// order, so a later lane's byte(s) overwrite an earlier lane's — the
// header's per-BYTE highest-lane-wins rule, which this reference gets for
// free from the iteration order rather than restating as its own predicate.
ScatterResult scatter_ref(const Op& op) {
    ScatterResult result;
    result.line = op.line;
    result.be.fill(false);
    for (int l = 0; l < kLanes; l++) {
        if (((op.mask >> l) & 1u) == 0u) continue;
        const uint32_t offset = op.off[static_cast<size_t>(l)];
        const int word_idx = static_cast<int>(offset >> 2);
        const int byte_in_word = static_cast<int>(offset & 3u);
        const uint32_t data = op.data[static_cast<size_t>(l)];
        if (op.size == kSzByte) {
            place_byte(result.line[static_cast<size_t>(word_idx)], byte_in_word,
                       data);
            result.be[static_cast<size_t>(word_idx * 4 + byte_in_word)] = true;
        } else if (op.size == kSzHalf) {
            place_byte(result.line[static_cast<size_t>(word_idx)], byte_in_word,
                       data);
            place_byte(result.line[static_cast<size_t>(word_idx)],
                       byte_in_word + 1, data >> 8);
            result.be[static_cast<size_t>(word_idx * 4 + byte_in_word)] = true;
            result.be[static_cast<size_t>(word_idx * 4 + byte_in_word + 1)] =
                true;
        } else {
            result.line[static_cast<size_t>(word_idx)] = data;
            for (int b = 0; b < 4; b++) {
                result.be[static_cast<size_t>(word_idx * 4 + b)] = true;
            }
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Random op generation, honoring the input contract: every ACTIVE lane's
// offset addresses a naturally-aligned access of the operation's size.
// Inactive lanes' offsets/data are don't-care by the contract; the generator
// fills them too (deterministically), which is what lets a scenario poison
// them deliberately.
// ---------------------------------------------------------------------------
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

    Op make(bool scatter, uint32_t mask) {
        Op op;
        op.scatter = scatter;
        op.mask = mask;
        op.size = static_cast<uint8_t>(size_dist_(rng_));
        op.sgn = bit_dist_(rng_) != 0;
        op.tag = static_cast<uint16_t>(next() & 0xFFFFu);
        for (int l = 0; l < kLanes; l++) {
            op.off[static_cast<size_t>(l)] = aligned_offset(op.size);
            op.data[static_cast<size_t>(l)] = next();
        }
        for (int w = 0; w < kLineWords; w++) {
            op.line[static_cast<size_t>(w)] = next();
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
    Vline_port_net dut;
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

    void idle_inputs() {
        dut.cmd_valid_q = 0;
        dut.cmd_dir_q = 0;
        dut.cmd_size_q = 0;
        dut.cmd_signed_q = 0;
        dut.cmd_mask_q = 0;
        for (int i = 0; i < kOffWords; i++) dut.cmd_off_q[i] = 0;
        for (int i = 0; i < kLanes; i++) dut.cmd_data_q[i] = 0;
        for (int i = 0; i < kLineWords; i++) dut.cmd_line_q[i] = 0;
        dut.cmd_tag_q = 0;
    }

    // Drives every command port from `op`, leaving cmd_valid_q asserted.
    // Does not advance the clock — callers decide whether the presentation
    // is a grant (network free) or a refused mid-occupancy probe.
    void present_op(const Op& op) {
        dut.cmd_valid_q = 1;
        dut.cmd_dir_q = op.scatter ? kDirScatter : kDirGather;
        dut.cmd_size_q = op.size;
        dut.cmd_signed_q = op.sgn ? 1 : 0;
        dut.cmd_mask_q = op.mask;
        for (int i = 0; i < kOffWords; i++) dut.cmd_off_q[i] = 0;
        for (int l = 0; l < kLanes; l++) {
            set_field(&dut.cmd_off_q[0], l * kOffW, kOffW,
                      op.off[static_cast<size_t>(l)]);
        }
        for (int l = 0; l < kLanes; l++) {
            dut.cmd_data_q[l] = op.data[static_cast<size_t>(l)];
        }
        for (int w = 0; w < kLineWords; w++) {
            dut.cmd_line_q[w] = op.line[static_cast<size_t>(w)];
        }
        dut.cmd_tag_q = op.tag;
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

    // Presents `op` and requires the grant to land THIS cycle (cmd_stall
    // must read low). Returns the grant cycle in the module header's own
    // convention: beat g executes on grant + 1 + g, out_valid_q asserts
    // BEATS + 1 cycles after it.
    int64_t grant(const Op& op) {
        present_op(op);
        present();
        LP_CHECK(!stall(), "the network refused a grant on an idle/free "
                 "cycle");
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
    std::array<bool, static_cast<size_t>(kLineBytes)> read_be() const {
        std::array<bool, static_cast<size_t>(kLineBytes)> be{};
        for (int i = 0; i < kLineBytes; i++) {
            be[static_cast<size_t>(i)] = get_field(&dut.out_be_q[0], i, 1) != 0u;
        }
        return be;
    }
};

// Checks the result rank against the reference for `op`, plus the echoed
// metadata (mask, direction, tag). Inactive gather slots are unspecified
// (the RTL fills every slot regardless of the active bit — see the module
// header's beat-group mux rank) and are deliberately skipped here; a
// consumer is expected to gate reads by out_mask_q, which this DOES check.
void check_result(Unit& u, const Op& op, const std::string& label) {
    LP_CHECK(u.dut.out_tag_q == op.tag, label << ": out_tag_q mismatch");
    LP_CHECK(u.dut.out_mask_q == op.mask, label << ": out_mask_q did not echo "
             "cmd_mask_q");
    if (!op.scatter) {
        LP_CHECK(u.dut.out_dir_q == kDirGather, label << ": out_dir_q "
                 "reported scatter for a gather");
        const auto got = u.read_data();
        const auto want = gather_ref(op);
        for (int l = 0; l < kLanes; l++) {
            if (((op.mask >> l) & 1u) == 0u) continue;
            LP_CHECK(got[static_cast<size_t>(l)] == want[static_cast<size_t>(l)],
                     label << ": lane " << l << " gather mismatch: got "
                           << got[static_cast<size_t>(l)] << ", want "
                           << want[static_cast<size_t>(l)]);
        }
    } else {
        LP_CHECK(u.dut.out_dir_q == kDirScatter, label << ": out_dir_q "
                 "reported gather for a scatter");
        const auto got = u.read_data();
        const auto got_be = u.read_be();
        const auto want = scatter_ref(op);
        for (int w = 0; w < kLineWords; w++) {
            LP_CHECK(got[static_cast<size_t>(w)] == want.line[static_cast<size_t>(w)],
                     label << ": word " << w << " scatter mismatch: got "
                           << got[static_cast<size_t>(w)] << ", want "
                           << want.line[static_cast<size_t>(w)]);
        }
        for (int b = 0; b < kLineBytes; b++) {
            LP_CHECK(got_be[static_cast<size_t>(b)] ==
                         want.be[static_cast<size_t>(b)],
                     label << ": out_be_q bit " << b << " mismatch");
        }
    }
}

// Grants `op` in isolation (network free), asserts NO result appears before
// grant + BEATS + 1 (negative-space, every intermediate cycle), asserts a
// regrant would be legal on the final beat's own cycle even though none is
// presented, then asserts the result appears exactly at grant + BEATS + 1
// and matches the reference. Would fail if the sequencer were stubbed to
// complete in 0 cycles (out_valid_q would assert immediately, failing the
// negative-space loop) or if BEATS were miscounted either direction.
void run_and_check(Unit& u, const Op& op, const std::string& label) {
    const int64_t g = u.grant(op);
    for (int64_t t = g + 1; t < g + kBeats; t++) {
        u.idle_inputs();
        u.present();
        LP_CHECK(!u.out_valid(), label << ": out_valid_q asserted early at "
                 "cycle " << t);
        LP_CHECK(u.stall(), label << ": cmd_stall dropped before the final "
                 "beat (cycle " << t << ")");
        u.advance();
    }
    u.idle_inputs();
    u.present();
    LP_CHECK(!u.stall(), label << ": the final beat's own cycle refused an "
             "available regrant slot");
    u.advance();
    u.idle_inputs();
    u.present();
    LP_CHECK(u.out_valid(), label << ": out_valid_q did not assert at "
             "grant + BEATS + 1");
    check_result(u, op, label);
    u.advance();
}

}  // namespace

// ===========================================================================
// Reset
// ===========================================================================
TEST_CASE("LinePortNet: reset leaves the network idle", "[rtl][line_port_net]") {
    Unit u;
    for (int i = 0; i < 4; i++) {
        u.idle_inputs();
        u.present();
        LP_CHECK(!u.stall(), "reset: cmd_stall set while idle");
        LP_CHECK(!u.out_valid(), "reset: out_valid_q set");
        u.advance();
    }
}

// ===========================================================================
// GATHER: per-lane word selection, byte rotate, size/sign extension
// ===========================================================================
TEST_CASE("LinePortNet: gather rotates, sign/zero-extends and delivers each "
          "active lane's word",
          "[rtl][line_port_net][gather]") {
    Unit u;
    OpGen gen(0xC0FFEEu);
    for (int iter = 0; iter < 200; iter++) {
        const uint32_t mask =
            (iter % 5 == 0) ? gen.next() : 0xFFFFFFFFu;
        const Op op = gen.make(false, mask);
        run_and_check(u, op, "gather iter " + std::to_string(iter));
    }
}

// ===========================================================================
// SCATTER: line compose, ascending-lane order, per-byte winner
// ===========================================================================
TEST_CASE("LinePortNet: scatter composes the line from active lanes in "
          "ascending order",
          "[rtl][line_port_net][scatter]") {
    Unit u;
    OpGen gen(0x5EED1u);
    for (int iter = 0; iter < 200; iter++) {
        const uint32_t mask =
            (iter % 5 == 0) ? gen.next() : 0xFFFFFFFFu;
        const Op op = gen.make(true, mask);
        run_and_check(u, op, "scatter iter " + std::to_string(iter));
    }
}

TEST_CASE("LinePortNet: two lanes writing different bytes of one word both "
          "land",
          "[rtl][line_port_net][scatter]") {
    Unit u;
    OpGen gen(11);
    // Lanes 2 and 5 share beat 0. Different bytes of the same word: a
    // per-WORD winner rule (rather than the header's per-BYTE rule) would
    // let the later lane's whole word clobber the earlier lane's byte, which
    // this catches.
    Op op = gen.make(true, (1u << 2) | (1u << 5));
    op.size = kSzByte;
    const uint32_t word_idx = 9;
    op.off[2] = word_idx * 4 + 0;
    op.off[5] = word_idx * 4 + 1;
    op.data[2] = 0xAAu;
    op.data[5] = 0xBBu;
    run_and_check(u, op, "different-byte co-land");
}

TEST_CASE("LinePortNet: a same-beat scatter conflict is won by the "
          "highest-indexed lane",
          "[rtl][line_port_net][scatter]") {
    Unit u;
    OpGen gen(12);
    // Lanes 1 and 6: both in beat 0 (lanes 0-7), same byte, different data.
    Op op = gen.make(true, (1u << 1) | (1u << 6));
    op.size = kSzByte;
    const uint32_t word_idx = 7;
    op.off[1] = word_idx * 4 + 2;
    op.off[6] = word_idx * 4 + 2;
    op.data[1] = 0x11u;
    op.data[6] = 0x66u;
    run_and_check(u, op, "same-beat conflict");
    // Stated absolutely, not only through the reference: byte 2 of word 7
    // must carry lane 6's datum.
    LP_CHECK(((u.dut.out_data_q[word_idx] >> 16) & 0xFFu) == 0x66u,
             "lane 6 (the higher index) did not win the same-beat conflict");
}

TEST_CASE("LinePortNet: a cross-beat scatter conflict is won by the "
          "highest-indexed lane",
          "[rtl][line_port_net][scatter]") {
    Unit u;
    OpGen gen(13);
    // Lane 3 is in beat 0, lane 20 is in beat 2: beats run in ascending lane
    // order into the shared line register, so lane 20's beat retires after
    // lane 3's and must win — the rule extending across beats "for free"
    // that the module header claims.
    Op op = gen.make(true, (1u << 3) | (1u << 20));
    op.size = kSzByte;
    const uint32_t word_idx = 10;
    op.off[3] = word_idx * 4 + 1;
    op.off[20] = word_idx * 4 + 1;
    op.data[3] = 0x33u;
    op.data[20] = 0xCCu;
    run_and_check(u, op, "cross-beat conflict");
    LP_CHECK(((u.dut.out_data_q[word_idx] >> 8) & 0xFFu) == 0xCCu,
             "lane 20 (the higher index, a later beat) did not win the "
             "cross-beat conflict");
}

// ===========================================================================
// Inactive lanes contribute nothing
// ===========================================================================
TEST_CASE("LinePortNet: inactive lanes contribute nothing to a scatter",
          "[rtl][line_port_net][scatter]") {
    Unit u;
    OpGen gen(0xBADC0DEu);
    Op op = gen.make(true, 0xFFFFFFFFu);
    // Deactivate lane 9 and poison its offset/data to target a word no
    // OTHER active lane touches, with a value that would visibly corrupt
    // that word if the network mistakenly applied an inactive lane.
    const uint32_t poison_word = 31;
    for (int l = 0; l < kLanes; l++) {
        if (l == 9) continue;
        if ((op.off[static_cast<size_t>(l)] >> 2) == poison_word) {
            op.off[static_cast<size_t>(l)] = (poison_word == 0 ? 1u : 0u) * 4u;
        }
    }
    op.off[9] = poison_word * 4u;
    op.data[9] = 0xDEADBEEFu;
    op.mask = 0xFFFFFFFFu & ~(1u << 9);
    // The reference (built from op.mask, which excludes lane 9) is the
    // oracle: if this test passed with lane 9 left active in op.mask, it
    // would prove nothing about inactivity.
    run_and_check(u, op, "poisoned inactive lane");
    LP_CHECK(u.dut.out_data_q[poison_word] == op.line[poison_word],
             "the poisoned word changed even though its only writer was "
             "inactive");
}

TEST_CASE("LinePortNet: inactive lanes do not perturb an active lane's "
          "gather",
          "[rtl][line_port_net][gather]") {
    Unit u;
    OpGen gen(0xFACADEu);
    Op op;
    op.scatter = false;
    op.size = kSzByte;
    op.sgn = false;
    op.mask = 1u << 4;  // only lane 4 is active
    op.tag = 0x1234u;
    for (int l = 0; l < kLanes; l++) {
        op.off[static_cast<size_t>(l)] = gen.next() % kLineBytes;
        op.data[static_cast<size_t>(l)] = 0u;
    }
    for (int w = 0; w < kLineWords; w++) op.line[static_cast<size_t>(w)] = gen.next();

    Op variant = op;
    // Perturb an INACTIVE lane's offset only. Byte size needs no alignment,
    // so any of the 128 positions is legal regardless of activity.
    variant.off[7] = (op.off[7] + 61u) % kLineBytes;

    const int64_t g1 = u.grant(op);
    for (int64_t t = g1 + 1; t < g1 + kBeats; t++) {
        u.idle_inputs();
        u.present();
        u.advance();
    }
    u.idle_inputs();
    u.present();  // the final beat's own cycle -- one more before the result
    u.advance();
    u.idle_inputs();
    u.present();
    LP_CHECK(u.out_valid(), "baseline op: out_valid_q did not assert");
    const auto base_lane4 = u.read_data()[4];
    u.advance();

    const int64_t g2 = u.grant(variant);
    for (int64_t t = g2 + 1; t < g2 + kBeats; t++) {
        u.idle_inputs();
        u.present();
        u.advance();
    }
    u.idle_inputs();
    u.present();  // the final beat's own cycle -- one more before the result
    u.advance();
    u.idle_inputs();
    u.present();
    LP_CHECK(u.out_valid(), "perturbed op: out_valid_q did not assert");
    const auto variant_lane4 = u.read_data()[4];
    u.advance();

    LP_CHECK(base_lane4 == variant_lane4, "lane 4's gather value changed "
             "when only an INACTIVE lane's offset moved: got " << variant_lane4
             << ", was " << base_lane4);
    const auto want = gather_ref(op);
    LP_CHECK(base_lane4 == want[4], "lane 4's gather value does not match "
             "the reference");
}

// ===========================================================================
// Timing shape
// ===========================================================================
TEST_CASE("LinePortNet: cmd_stall is busy except when idle or on the final "
          "beat",
          "[rtl][line_port_net][timing]") {
    Unit u;
    OpGen gen(1);
    LP_CHECK(!u.stall(), "idle: cmd_stall asserted with nothing granted");
    const Op op = gen.make(false, 0xFFFFFFFFu);
    const int64_t g = u.grant(op);
    for (int64_t t = g + 1; t < g + kBeats; t++) {
        u.idle_inputs();
        u.present();
        LP_CHECK(u.stall(), "cycle " << t << ": cmd_stall low on a "
                 "non-final busy beat");
        LP_CHECK(!u.out_valid(), "cycle " << t << ": out_valid_q asserted "
                 "before the final beat");
        u.advance();
    }
    // t = g + BEATS: the final beat's own cycle. A regrant must be legal.
    u.idle_inputs();
    u.present();
    LP_CHECK(!u.stall(), "the final beat's own cycle refused a regrant");
    u.advance();
    u.idle_inputs();
    u.present();
    LP_CHECK(u.out_valid(), "out_valid_q did not assert at grant + BEATS + 1");
    u.advance();
    // The pulse is one cycle wide: with no regrant, the network is idle and
    // silent the cycle after.
    u.idle_inputs();
    u.present();
    LP_CHECK(!u.out_valid(), "out_valid_q stayed high past its one-cycle "
             "pulse");
    LP_CHECK(!u.stall(), "the port did not return to idle after the pulse");
}

TEST_CASE("LinePortNet: a grant refused while busy leaves no trace",
          "[rtl][line_port_net][timing]") {
    Unit u;
    OpGen gen(7);
    const Op a = gen.make(true, 0xFFFFFFFFu);
    Op poison = gen.make(true, 0xFFFFFFFFu);
    for (int l = 0; l < kLanes; l++) {
        poison.data[static_cast<size_t>(l)] =
            0xFEEDFACEu ^ (static_cast<uint32_t>(l) << 24);
    }

    const int64_t g = u.grant(a);
    for (int64_t t = g + 1; t < g + kBeats; t++) {
        // Presented every non-final busy cycle: must be refused every time.
        u.present_op(poison);
        u.present();
        LP_CHECK(u.stall(), "cycle " << t << ": a mid-occupancy presentation "
                 "was not refused");
        u.advance();
    }
    u.idle_inputs();
    u.present();
    LP_CHECK(!u.stall(), "the final beat's own cycle refused an available "
             "regrant slot");
    u.advance();
    u.idle_inputs();
    u.present();
    LP_CHECK(u.out_valid(), "op a's result did not present");
    // If the grant wire had ignored cmd_stall even once above, the poison
    // operand or line would have been captured and this comparison — against
    // op a's own reference — would fail.
    check_result(u, a, "op a after refused mid-occupancy presentations");
    u.advance();
}

TEST_CASE("LinePortNet: back-to-back grants sustain one operation per "
          "BEATS cycles",
          "[rtl][line_port_net][timing]") {
    Unit u;
    OpGen gen(99);
    constexpr int kChain = 5;
    std::array<Op, kChain> ops;
    for (int i = 0; i < kChain; i++) {
        // Alternate gather/scatter so a scatter's final-beat regrant (which
        // reloads the shared line register the same edge that captures the
        // scatter's own composed result) is exercised, not just a uniform
        // stream.
        ops[static_cast<size_t>(i)] = gen.make(i % 2 == 0, 0xFFFFFFFFu);
    }

    std::array<int64_t, kChain> grants{};
    grants[0] = u.grant(ops[0]);
    for (int i = 1; i < kChain; i++) {
        const int64_t prev = grants[static_cast<size_t>(i - 1)];
        for (int64_t t = prev + 1; t < prev + kBeats; t++) {
            u.idle_inputs();
            u.present();
            if (t == prev + 1 && i >= 2) {
                // This is exactly grant[i-2] + BEATS + 1: op i-2's result
                // must appear WHILE op i-1's occupancy is still running —
                // the overlap the throughput claim requires. A harness that
                // serialized accept -> latency -> consume -> accept would
                // never reach this state at all.
                const std::string label =
                    "op " + std::to_string(i - 2) + " (mid-occupancy overlap)";
                LP_CHECK(u.out_valid(), label << ": result did not appear "
                         "inside the successor's occupancy");
                check_result(u, ops[static_cast<size_t>(i - 2)], label);
            } else {
                LP_CHECK(!u.out_valid(), "cycle " << t << ": a stray result "
                         "appeared");
            }
            LP_CHECK(u.stall(), "cycle " << t << ": the network went free "
                     "mid-occupancy, breaking the back-to-back claim");
            u.advance();
        }
        // The final beat's own cycle: grant op i with zero bubble.
        grants[static_cast<size_t>(i)] = u.grant(ops[static_cast<size_t>(i)]);
        LP_CHECK(grants[static_cast<size_t>(i)] == prev + kBeats,
                 "grant " << i << " landed off-cadence: " <<
                 grants[static_cast<size_t>(i)] << " vs expected " <<
                 (prev + kBeats));
    }

    // Drain: op[kChain-2]'s result appears on this window's first cycle, and
    // op[kChain-1]'s at its own grant + BEATS + 1, with no further grant.
    const int64_t last = grants[kChain - 1];
    for (int64_t t = last + 1; t < last + kBeats; t++) {
        u.idle_inputs();
        u.present();
        if (t == last + 1) {
            const std::string label = "op " + std::to_string(kChain - 2);
            LP_CHECK(u.out_valid(), label << ": result did not appear");
            check_result(u, ops[kChain - 2], label);
        } else {
            LP_CHECK(!u.out_valid(), "cycle " << t << ": a stray result "
                     "appeared");
        }
        LP_CHECK(u.stall(), "cycle " << t << ": the network went free during "
                 "the last op's occupancy");
        u.advance();
    }
    u.idle_inputs();
    u.present();
    LP_CHECK(!u.stall(), "the last op's final beat refused an available "
             "regrant slot");
    u.advance();
    u.idle_inputs();
    u.present();
    const std::string label = "op " + std::to_string(kChain - 1);
    LP_CHECK(u.out_valid(), label << ": result did not present at its own "
             "grant + BEATS + 1");
    check_result(u, ops[kChain - 1], label);
    u.advance();
}
