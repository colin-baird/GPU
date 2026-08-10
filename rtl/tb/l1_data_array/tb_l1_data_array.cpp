// tb_l1_data_array — SMOKE coverage for rtl/core/l1_data_array.sv (and the
// storage it instantiates, rtl/core/l1_bank_array.sv), the L1 data cache array
// and its shared, beat-serialized lane<->line port (spec §5.2.1 *Write port*,
// §5.3 *Read hit* and its write-around store miss, §5.3.1 *Port model*,
// §5.3.2's write-through record, §5.2's per-byte store rule). The unit is
// standalone — no cache controller or lane-side LSU/coalescer instantiates it —
// so per rtl/CLAUDE.md § Test-authoring timing this is the mechanical smoke
// gate rather than a directed L1 suite: a randomized sweep of the three
// operations against a small, self-contained reference model, plus the timing
// shape the module header states explicitly (grant, BEATS + 3 latency,
// one-operation-per-BEATS throughput with the regrant at the PENULTIMATE
// FABRIC-A beat, busy refusal, the three-cycle writer -> same-row-reader
// turnaround, the compose tap's per-beat schedule, the fill skid's per-beat
// pop, and the per-operation state that must ride the beat pipeline for the
// overlapping regrant to be correct — which with the fabric split in two means
// state that must ride it TWO stages, since a retiring operation's last
// FABRIC-B beat runs while the successor already owns the beat-group rank).
// The adversarial ladder — SVA, mutation gates, lockstep against the timing
// model — is authored once the unit's shape settles.
//
// THE REFERENCE is written from the module header alone, never from observed
// DUT behavior, and it carries its own copy of the array: 256 lines of 32
// words, all zero at power up (the prim_ram_sdp_be wrapper's documented
// power-up state).
//
//   GATHER  rotates the addressed byte down to bit 0 (a logical right shift,
//           zero-filling from the top) and size/sign extends it. It taps
//           nothing and pops nothing.
//   SCATTER applies ACTIVE lanes onto the stored line under their byte enables,
//           and bytes no lane names must survive untouched, which is the whole
//           point of composing through byte enables. It ALSO publishes, one
//           beat per cycle, the merge products the bank write port takes: the
//           compose tap. Under `cmd_compose_only_q` the tap is identical and
//           the array does not move at all.
//   FILL    installs a line one beat at a time from the fill skid's head,
//           which this harness models: it presents a head beat and advances it
//           when the DUT asserts `fill_beat_taken`. A fill extracts nothing,
//           taps nothing, and never reads `cmd_payload_q` — which is why every
//           fill here drives that port with the bitwise complement of the line
//           it is installing.
//
// SAME-BYTE STORE COLLISIONS ARE UNDEFINED (spec §5.2). When two or more active
// lanes of one store name the same BYTE the stored value is undefined — it need
// not equal any lane's datum — UNLESS every colliding lane writes the same
// value for that byte, in which case that value is stored. The reference tracks
// both halves:
//
//   - it applies lanes in ASCENDING lane order, which is ONE legal outcome and
//     is exact for every store carrying no differing-value collision, so the
//     ordinary sweeps compare byte for byte with nothing masked off;
//   - it MARKS every byte two or more active lanes named with DIFFERING values
//     — per beat for the tap, per line for the array — and those bytes are
//     skipped by the DATA comparisons and by nothing else. The BYTE-ENABLE
//     comparison stays exact, because the enable side is an OR and the byte IS
//     written; only its value is undefined. An undefined byte that stopped
//     being driven, or that took a neighbour with it, therefore still fails.
//
// THE SWEEPS NEVER GENERATE ONE. §5.2's rule is a contract software owes the
// hardware, so the store generator honors it: every lane gets a distinct
// naturally-aligned slot of the line (`OpGen::disjoint_offsets`), and only the
// dedicated collision scenarios below build a collision deliberately. Loads are
// unconstrained — two lanes reading one byte is not a conflict.
#include "catch.hpp"

// Two DUT builds share this file. The default is the shipped shape
// (BEAT_LANES 8, BEATS 4); defining L1_TB_ONE_BEAT selects the degenerate
// BEAT_LANES = LANES elaboration (the sim's regression anchor config), where
// every scenario runs at BEATS = 1 — the one configuration in which the
// SELECT-stage write-pending term is load-bearing (it is the sole guard on
// the writer's first post-grant cycle, before the later stages' terms arm;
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
#include <deque>
#include <random>
#include <string>
#include <utility>
#include <vector>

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
constexpr int kBeatLanes = kLanes / kBeats;
constexpr int kLineWords = 32;
constexpr int kLineBytes = kLineWords * 4;             // 128
constexpr int kLines = 256;
constexpr int kOffW = 7;                               // clog2(kLineBytes)
constexpr int kOffWords = (kLanes * kOffW + 31) / 32;  // 7
constexpr int kPayloadWords = kLanes;                  // 1024 b as 32 words

constexpr uint8_t kOpGather = 0;
constexpr uint8_t kOpScatter = 1;
constexpr uint8_t kOpFill = 2;

constexpr uint8_t kSzByte = 0;
constexpr uint8_t kSzHalf = 1;
constexpr uint8_t kSzWord = 2;

// ---------------------------------------------------------------------------
// The port's timing shape, from the module header. Written once here so no
// scenario hand-solves one.
//   - a granted operation's result appears BEATS + 3 cycles after the grant
//     cycle (the array read's two stages, the select stage, the FABRIC-A beat
//     run, and the FABRIC-B beat behind it), uniformly for all three
//     operations — a writer's completion pulse included, even though its last
//     array write landed one cycle earlier, at grant + BEATS + 2;
//   - the port regrants at the PENULTIMATE FABRIC-A beat, grant + BEATS, so a
//     stream sustains one operation per BEATS cycles. FABRIC-B is a pure
//     pipeline extension: it moved the latency, not the cadence;
//   - a WRITER — a scatter of either variant, or a fill — has writes
//     outstanding from its grant through its final COMPOSE beat, occupying the
//     select, FABRIC-A and compose stages on the way, so a SAME-ROW reader
//     behind it is granted only at writer grant + BEATS + 3. A different-row
//     reader, and any following WRITER of either kind, pay nothing. The window
//     therefore expires on exactly the cycle the writer publishes its
//     completion pulse, which is what kTurnaroundGrant == kLatency says;
//   - a scatter's compose beats leave through the tap at grant + 4 ..
//     grant + BEATS + 3, the last of them on the result cycle and marked by a
//     coincident `tap_last_q`; a fill's beats
//     are popped off the skid at grant + 3 .. grant + BEATS + 2, the same
//     cycles a scatter writes the array;
//   - a predecessor's result therefore lands kResultLead cycles after its
//     SUCCESSOR's grant (latency minus cadence), which is where a chained
//     stream must look for it.
// ---------------------------------------------------------------------------
constexpr int64_t kLatency = kBeats + 3;
constexpr int64_t kCadence = kBeats;
constexpr int64_t kTurnaroundGrant = kBeats + 3;
constexpr int64_t kResultLead = kLatency - kCadence;
// Relative to the grant cycle: the first and last compose-tap beat, and the
// first and last fill-skid pop. Both degenerate correctly at BEATS == 1, where
// each window is one cycle wide.
constexpr int64_t kTapFirst = 4;
constexpr int64_t kTapLast = kBeats + 3;
constexpr int64_t kPopFirst = 3;
constexpr int64_t kPopLast = kBeats + 2;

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
    // SCATTER: suppress the array write, publish the tap anyway (the
    // write-around store miss). Ignored by the DUT for the other operations,
    // which some scenarios exploit by setting it on a fill.
    bool compose_only = false;
    uint32_t mask = 0xFFFFFFFFu;
    uint32_t row = 0;
    std::array<uint32_t, kLanes> off{};             // byte offset in the line
    // SCATTER: per-lane store words, driven onto cmd_payload_q. FILL: the line
    // being installed, driven onto the modelled skid one beat at a time while
    // cmd_payload_q carries its complement.
    std::array<uint32_t, kPayloadWords> payload{};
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
using ByteLine = std::array<uint8_t, kLineBytes>;

// GATHER extraction: rotate the addressed byte down to bit 0, then size and
// sign/zero extend. Computed for every lane, active or not — inactive lanes'
// offsets are don't-care per the input contract, so their entries are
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

// Bytes an access of `size` covers.
int size_bytes(uint8_t size) {
    if (size == kSzByte) return 1;
    if (size == kSzHalf) return 2;
    return 4;
}

// ---------------------------------------------------------------------------
// The compose products of a CONTIGUOUS LANE RANGE. Over one beat's lane slice
// this is exactly what the module's per-byte merge hands the bank write port,
// and therefore exactly what the tap must publish one cycle later; over all
// LANES it is the whole store's effect on the line.
//
// Byte `b` is ENABLED if any active lane of the range named it — the enable
// side is a plain OR — and carries the value the LAST such lane placed there in
// ascending order, which under §5.2 is one legal outcome. It is marked UNDEFINED
// when two or more of those lanes placed DIFFERING values there: §5.2 refuses to
// define that byte, so it is skipped by data comparisons and by nothing else. A
// byte no lane named has its enable CLEAR (its data is unspecified and is not
// checked).
// ---------------------------------------------------------------------------
struct BeatRecord {
    ByteLine data{};
    ByteLine be{};
    ByteLine undef{};
};

BeatRecord lane_range_record(const Op& op, int first_lane, int lane_count) {
    BeatRecord r{};
    for (int i = 0; i < lane_count; i++) {
        const int l = first_lane + i;
        if (((op.mask >> l) & 1u) == 0u) continue;
        const uint32_t offset = op.off[static_cast<size_t>(l)];
        const uint32_t word = op.payload[static_cast<size_t>(l)];
        const int n = size_bytes(op.size);
        for (int k = 0; k < n; k++) {
            const size_t b = static_cast<size_t>(offset) + static_cast<size_t>(k);
            const uint8_t byte = static_cast<uint8_t>((word >> (8 * k)) & 0xFFu);
            if (r.be[b] != 0u && r.data[b] != byte) r.undef[b] = 1u;
            r.data[b] = byte;
            r.be[b] = 1u;
        }
    }
    return r;
}

BeatRecord beat_record(const Op& op, int beat) {
    return lane_range_record(op, beat * kBeatLanes, kBeatLanes);
}

// SCATTER's array effect, derived from the very same record builder the tap
// check uses, taken over the whole warp at once: beats run in ascending
// lane-slice order and each is its own array write, so applying all LANES lanes
// in ascending order leaves exactly what the BEATS sequential writes leave. That
// also makes the CROSS-BEAT collision visible here and not in any single beat's
// tap — two beats naming one byte with differing values is undefined at the
// line even though each beat's own tap is perfectly defined.
//
// The per-line undefined set is REPLACED for every byte this store enables, not
// accumulated: a later defined store over a previously undefined byte makes it
// defined again.
// Returns how many bytes this store left undefined, which the sweeps hold to
// zero.
uint64_t scatter_ref(const Op& op, Line& line, ByteLine& undef) {
    const BeatRecord r = lane_range_record(op, 0, kLanes);
    uint64_t undefined = 0;
    for (int i = 0; i < kLineBytes; i++) {
        const size_t b = static_cast<size_t>(i);
        if (r.be[b] == 0u) continue;
        place_byte(line[static_cast<size_t>(i / 4)], i % 4, r.data[b]);
        undef[b] = r.undef[b];
        if (r.undef[b] != 0u) undefined++;
    }
    return undefined;
}

// The reference array: the same power-up state the wrapper documents.
struct Ref {
    std::array<Line, kLines> mem{};
    // Which bytes of each line §5.2 leaves UNDEFINED — written by two or more
    // active lanes of one store carrying differing values. Power-up zeros are
    // fully defined, as is every installed line.
    std::array<ByteLine, kLines> undef{};
    // How many undefined bytes this reference has ever produced. A sweep that
    // is supposed to honor the §5.2 software contract asserts it stayed zero,
    // so a generator that started producing disagreeing collisions is caught
    // rather than silently masked out of the comparisons.
    uint64_t undef_bytes = 0;

    // Applies `op`'s side effect and returns the result rank the DUT must
    // publish for it (a GATHER's; unused for the two writers, whose out_data_q
    // is unspecified).
    std::array<uint32_t, kLanes> apply(const Op& op) {
        const size_t row = static_cast<size_t>(op.row);
        Line& line = mem[row];
        std::array<uint32_t, kLanes> result{};
        switch (op.op) {
            case kOpGather:
                result = extract_ref(op, line);
                break;
            case kOpScatter:
                // A compose-only scatter's whole effect is the tap: the line
                // is not resident, so nothing may be installed under it.
                if (!op.compose_only) {
                    undef_bytes += scatter_ref(op, line, undef[row]);
                }
                break;
            default:  // kOpFill — install only, beat-sourced
                for (int w = 0; w < kLineWords; w++) {
                    line[static_cast<size_t>(w)] =
                        op.payload[static_cast<size_t>(w)];
                }
                undef[row] = ByteLine{};   // an install defines every byte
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

    // §5.2's same-byte collision rule is a contract SOFTWARE owes the hardware,
    // so a generated store honors it: every lane draws a distinct
    // naturally-aligned slot of the line, which rules a collision out within a
    // beat AND across beats. LINE_BYTES / size_bytes slots always covers LANES
    // (128 byte slots, 64 half, 32 word, against 32 lanes), so the partial
    // Fisher-Yates below never runs out — at word size it degenerates to a
    // permutation of the line's words, which is the densest legal store there
    // is. Sub-word sizes still put several lanes in one word on DIFFERENT
    // bytes, which is not a collision and must all land.
    void disjoint_offsets(Op& op) {
        const int n = size_bytes(op.size);
        const int slots = kLineBytes / n;
        std::array<int, kLineBytes> slot{};
        for (int s = 0; s < slots; s++) slot[static_cast<size_t>(s)] = s;
        for (int l = 0; l < kLanes; l++) {
            const int j = l + static_cast<int>(
                                  next() % static_cast<uint32_t>(slots - l));
            std::swap(slot[static_cast<size_t>(l)], slot[static_cast<size_t>(j)]);
            op.off[static_cast<size_t>(l)] =
                static_cast<uint32_t>(slot[static_cast<size_t>(l)] * n);
        }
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
        // A store's lanes must not collide on a byte (§5.2, above); a gather's
        // may, since two lanes reading one byte is not a conflict.
        if (which_op == kOpScatter) disjoint_offsets(op);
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
// The harness. It also MODELS THE FILL SKID: a fill's line is queued at grant
// as BEATS head beats, the head is presented on `fill_beat_data_q` every cycle,
// and it advances on exactly the cycles the DUT asserts `fill_beat_taken`. A
// pop with nothing staged is an underrun and fails on the spot.
// ---------------------------------------------------------------------------
using FillBeat = std::array<uint32_t, kBeatLanes>;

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
        dut.cmd_compose_only_q = 0;
        dut.cmd_size_q = 0;
        dut.cmd_signed_q = 0;
        dut.cmd_mask_q = 0;
        dut.cmd_row_q = 0;
        dut.cmd_tag_q = 0;
        for (int i = 0; i < kOffWords; i++) dut.cmd_off_q[i] = 0;
        for (int i = 0; i < kPayloadWords; i++) dut.cmd_payload_q[i] = 0;
        drive_fill();
    }

    // Drives every command port from `op`, leaving cmd_valid_q asserted. Does
    // not advance the clock — callers decide whether the presentation is a
    // grant (port free) or a refused probe. A FILL's cmd_payload_q carries the
    // COMPLEMENT of the line it installs: the port is SCATTER-only, so a DUT
    // that sourced an install from it would install a bitwise-inverted line.
    void present_op(const Op& op) {
        dut.cmd_valid_q = 1;
        dut.cmd_op_q = op.op;
        dut.cmd_compose_only_q = op.compose_only ? 1 : 0;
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
            const uint32_t word = op.payload[static_cast<size_t>(w)];
            dut.cmd_payload_q[w] = (op.op == kOpFill) ? ~word : word;
        }
        drive_fill();
    }

    void present() {
        drive_fill();
        dut.clk = 0;
        dut.eval();
    }

    void advance() {
        // The pop is COMBINATIONAL-backward: it is read in the cycle whose
        // edge consumes the beat, so it is sampled BEFORE the edge and the
        // head advances only after it.
        const bool taken = fill_taken();
        dut.clk = 1;
        dut.eval();
        cycle++;
        if (taken) {
            L1_CHECK(!fill_q_.empty(),
                     "fill_beat_taken asserted with no fill beat staged: the "
                     "skid would have underrun at cycle " << cycle);
            if (!fill_q_.empty()) fill_q_.pop_front();
        }
        drive_fill();
    }

    void push_fill(const Op& op) {
        for (int b = 0; b < kBeats; b++) {
            FillBeat beat{};
            for (int i = 0; i < kBeatLanes; i++) {
                beat[static_cast<size_t>(i)] =
                    op.payload[static_cast<size_t>(b * kBeatLanes + i)];
            }
            fill_q_.push_back(beat);
        }
        drive_fill();
    }

    bool fill_staged_empty() const { return fill_q_.empty(); }

    bool stall() const { return dut.cmd_stall != 0; }
    bool out_valid() const { return dut.out_valid_q != 0; }
    bool tap_valid() const { return dut.tap_valid_q != 0; }
    bool tap_last() const { return dut.tap_last_q != 0; }
    bool fill_taken() const { return dut.fill_beat_taken != 0; }

    ByteLine tap_data_bytes() const {
        ByteLine out{};
        for (int w = 0; w < kLineWords; w++) {
            const uint32_t v = static_cast<uint32_t>(dut.tap_data_q[w]);
            for (int k = 0; k < 4; k++) {
                out[static_cast<size_t>(w * 4 + k)] =
                    static_cast<uint8_t>((v >> (8 * k)) & 0xFFu);
            }
        }
        return out;
    }

    ByteLine tap_be_bits() const {
        ByteLine out{};
        for (int i = 0; i < kLineBytes; i++) {
            const uint32_t w = static_cast<uint32_t>(dut.tap_be_q[i / 32]);
            out[static_cast<size_t>(i)] =
                static_cast<uint8_t>((w >> (i % 32)) & 1u);
        }
        return out;
    }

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
    // BEATS, FABRIC-A beat b executes on grant + 2 + b, FABRIC-B (the compose
    // stage) beat b on grant + 3 + b, and out_valid_q asserts BEATS + 3 cycles
    // after the grant.
    int64_t grant(const Op& op) {
        present_op(op);
        present();
        L1_CHECK(!stall(), "the port refused a grant on a free cycle");
        const int64_t g = cycle;
        if (op.op == kOpFill) push_fill(op);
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

private:
    std::deque<FillBeat> fill_q_;

    // The skid's show-ahead head. With nothing staged the port carries a
    // distinctive pattern, so a spurious pop installs something visibly wrong
    // as well as failing the underrun check.
    void drive_fill() {
        for (int i = 0; i < kBeatLanes; i++) {
            const uint32_t word =
                fill_q_.empty() ? (0xBAD00000u ^ static_cast<uint32_t>(i))
                                : fill_q_.front()[static_cast<size_t>(i)];
            dut.fill_beat_data_q[i] = word;
        }
    }
};

// ---------------------------------------------------------------------------
// What the port's two per-beat side channels must be doing on a given cycle,
// computed from the grant cycles alone. `Sched` is the set of operations whose
// windows can reach this cycle; overlapping operations are legal and their
// windows are disjoint by construction (one write per cycle, one tap per
// cycle).
// ---------------------------------------------------------------------------
struct Sched {
    int64_t g = 0;
    const Op* op = nullptr;
};

struct TapExp {
    bool valid = false;
    bool last = false;
    const Op* op = nullptr;
    int beat = 0;
};

TapExp expect_tap(const std::vector<Sched>& sched, int64_t t) {
    TapExp e;
    for (const Sched& s : sched) {
        if (s.op->op != kOpScatter) continue;
        if (t >= s.g + kTapFirst && t <= s.g + kTapLast) {
            e.valid = true;
            e.last = (t == s.g + kTapLast);
            e.op = s.op;
            e.beat = static_cast<int>(t - s.g - kTapFirst);
        }
    }
    return e;
}

bool expect_pop(const std::vector<Sched>& sched, int64_t t) {
    for (const Sched& s : sched) {
        if (s.op->op != kOpFill) continue;
        if (t >= s.g + kPopFirst && t <= s.g + kPopLast) return true;
    }
    return false;
}

// Asserts BOTH side channels on cycle `t`, in both directions:
//   - `tap_valid_q` is set on exactly the scatter beats G+4 .. G+BEATS+3 of
//     some in-flight scatter and CLEAR on every other cycle — so a gather or a
//     fill that published anything fails, and so does a scatter that published
//     one beat early, one beat late, or for its whole occupancy;
//   - `tap_last_q` is set on exactly the run's FINAL tap beat, G+BEATS+3, and
//     clear on every other cycle — every non-final tap beat included, and every
//     cycle with no tap at all, so the marker can never appear unaccompanied;
//   - the published `tap_be_q` is EXACTLY the beat's merge enables (bytes no
//     lane of that beat named are clear — required even for a byte §5.2 left
//     undefined, since the enable side is an OR) and `tap_data_q` carries the
//     byte the beat's lanes stored under every set enable §5.2 defines;
//   - `fill_beat_taken` is set on exactly the install beats G+3 .. G+BEATS+2
//     and clear everywhere else.
void check_port(Unit& u, const std::vector<Sched>& sched, int64_t t,
                const std::string& label) {
    const TapExp e = expect_tap(sched, t);
    const bool tap = u.tap_valid();
    L1_CHECK(tap == e.valid,
             label << ": cycle " << t << ": tap_valid_q was "
                   << (tap ? "SET" : "clear") << ", expected "
                   << (e.valid ? "SET" : "clear"));
    const bool tlast = u.tap_last();
    L1_CHECK(tlast == e.last,
             label << ": cycle " << t << ": tap_last_q was "
                   << (tlast ? "SET" : "clear") << ", expected "
                   << (e.last ? "SET" : "clear")
                   << (e.valid ? "" : " (no tap beat on this cycle)"));
    if (e.valid && tap) {
        const BeatRecord want = beat_record(*e.op, e.beat);
        const ByteLine got_be = u.tap_be_bits();
        int bad_be = -1;
        for (int i = 0; i < kLineBytes; i++) {
            if (got_be[static_cast<size_t>(i)] != want.be[static_cast<size_t>(i)]) {
                bad_be = i;
                break;
            }
        }
        L1_CHECK(bad_be < 0,
                 label << ": cycle " << t << " (tap beat " << e.beat
                       << "): tap_be_q byte " << bad_be << " was "
                       << (bad_be < 0
                               ? 0
                               : static_cast<int>(got_be[static_cast<size_t>(bad_be)]))
                       << ", expected "
                       << (bad_be < 0
                               ? 0
                               : static_cast<int>(want.be[static_cast<size_t>(bad_be)])));
        const ByteLine got_data = u.tap_data_bytes();
        int bad_data = -1;
        for (int i = 0; i < kLineBytes; i++) {
            if (want.be[static_cast<size_t>(i)] == 0u) continue;
            // §5.2: a byte this beat's lanes named with differing values is
            // undefined. Its ENABLE was compared exactly just above — the byte
            // is written either way — so only the datum goes unchecked.
            if (want.undef[static_cast<size_t>(i)] != 0u) continue;
            if (got_data[static_cast<size_t>(i)] != want.data[static_cast<size_t>(i)]) {
                bad_data = i;
                break;
            }
        }
        L1_CHECK(bad_data < 0,
                 label << ": cycle " << t << " (tap beat " << e.beat
                       << "): tap_data_q byte " << bad_data
                       << " does not carry the byte the beat's lanes stored");
    }
    const bool pop = expect_pop(sched, t);
    L1_CHECK(u.fill_taken() == pop,
             label << ": cycle " << t << ": fill_beat_taken was "
                   << (u.fill_taken() ? "SET" : "clear") << ", expected "
                   << (pop ? "SET" : "clear"));
}

// Checks the result rank against the reference for `op`, plus the echoed
// metadata (mask, op, tag). Neither writer publishes data — a store's result is
// the array and the compose tap, a fill's is the array — so only a GATHER's
// out_data_q is read. Inactive extraction slots are unspecified (the RTL fills
// every slot regardless of the active bit — see the beat-group rank) and are
// deliberately skipped; a consumer is expected to gate reads by out_mask_q,
// which this DOES check.
void check_result(Unit& u, const Op& op,
                  const std::array<uint32_t, kLanes>& want,
                  const std::string& label) {
    L1_CHECK(u.dut.out_tag_q == op.tag, label << ": out_tag_q mismatch");
    L1_CHECK(u.dut.out_mask_q == op.mask,
             label << ": out_mask_q did not echo cmd_mask_q");
    L1_CHECK(u.dut.out_op_q == op.op, label << ": out_op_q did not echo "
             "cmd_op_q");
    if (op.op != kOpGather) return;
    const auto got = u.read_data();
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
// penultimate fabric beat, free from it, the writer turnaround qualified by op
// and row, and a following WRITER never refused by that turnaround — plus both
// per-beat side channels on every cycle from the grant to one past the pulse.
// Then asserts the result appears exactly at grant + BEATS + 3 and matches the
// reference. Would fail if the sequencer were stubbed to complete in 0 cycles
// (out_valid_q would assert immediately, failing the negative-space loop), if
// the latency or the regrant point moved either direction, or if either side
// channel fired for the whole occupancy instead of its own window.
//
// The turnaround is asserted as an EQUALITY, which needs one probe past the
// loop: the window expires exactly on the result cycle, so the loop sees only
// refusals and the grant-side half of the equality is pinned at
// grant + BEATS + 3 below. A turnaround that never ended would otherwise pass.
void run_and_check(Unit& u, const Op& op, const std::string& label) {
    L1_CHECK(op.row != kProbeRow,
             label << ": the scenario used the reserved probe row, so the "
                      "turnaround probes below would be same-row by accident");
    const bool writer = (op.op == kOpScatter) || (op.op == kOpFill);
    const auto want = u.ref.apply(op);

    // The grant cycle itself: the port is idle, so neither side channel may be
    // doing anything yet.
    u.idle_inputs();
    u.present();
    check_port(u, {}, u.cycle, label + " (grant cycle)");

    const int64_t g = u.grant(op);
    const std::vector<Sched> sched = {{g, &op}};

    for (int64_t t = g + 1; t < g + kLatency; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.out_valid(),
                 label << ": out_valid_q asserted early at cycle " << t);
        check_port(u, sched, t, label);
        // Busy until the port's regrant point, free from it on.
        const bool busy = (t < g + kCadence);
        L1_CHECK(u.stall_for(kOpGather, kProbeRow) == busy,
                 label << ": at cycle " << t << " a non-colliding reader was "
                       << (busy ? "granted before the regrant point"
                                : "refused at or after the regrant point"));
        // A WRITER's writes are outstanding from its grant through its final
        // COMPOSE beat, so a SAME-ROW reader is refused for exactly that
        // window — even on the cycles a different-row reader is welcome. The
        // window's far end is one cycle past this loop (the result cycle), so
        // it is pinned after it; here the equality's refusal half runs.
        const bool held = writer && (t < g + kTurnaroundGrant);
        L1_CHECK(u.stall_for(kOpGather, op.row) == (busy || held),
                 label << ": at cycle " << t << " a SAME-ROW reader was "
                       << ((busy || held)
                               ? "not refused behind an in-flight writer"
                               : "still refused with no writes outstanding"));
        // Neither writer is ever refused by the turnaround term: the write port
        // carries one write per cycle and never two, whichever mix of stores
        // and fills the stream is. Only the ordinary busy condition applies.
        L1_CHECK(u.stall_for(kOpScatter, op.row) == busy,
                 label << ": at cycle " << t << " a following SCATTER was "
                       << (busy ? "granted while the port was busy"
                                : "refused by the write turnaround"));
        L1_CHECK(u.stall_for(kOpFill, op.row) == busy,
                 label << ": at cycle " << t << " a following FILL was "
                       << (busy ? "granted while the port was busy"
                                : "refused by the write turnaround"));
        u.idle_inputs();
        u.present();
        u.advance();
    }

    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(),
             label << ": out_valid_q did not assert at grant + BEATS + 3");
    // The last tap beat is published on the result cycle, which is what lets
    // the consumer delimit a store record by the result pulse alone.
    check_port(u, sched, g + kLatency, label + " (result cycle)");
    check_result(u, op, want, label);
    if (writer) {
        // The grant-side half of the turnaround equality, on the one cycle the
        // loop above cannot reach: every one of the writer's array writes has
        // now been accepted, so the same-row reader it was holding must be
        // welcome. Without this the refusal loop alone would be satisfied by a
        // turnaround that never expires.
        L1_CHECK(!u.stall_for(kOpGather, op.row),
                 label << ": a SAME-ROW reader was still refused at grant + "
                          "BEATS + 3, after the writer's last array write had "
                          "been accepted");
    }
    u.idle_inputs();
    u.present();
    u.advance();

    // One cycle past the pulse: both side channels must be quiet again, and a
    // fill must have consumed exactly the beats it staged — no more, no fewer.
    u.idle_inputs();
    u.present();
    check_port(u, {}, u.cycle, label + " (one past the pulse)");
    L1_CHECK(u.fill_staged_empty(),
             label << ": the fill skid still holds staged beats after the "
                      "install retired");
    u.advance();
}

// Reads line `row` back out of the DUT through a full-mask, word-sized GATHER
// whose lane l names word l (LANES == LINE_WORDS, so one gather returns the
// whole line). Every store's effect is observable only this way.
Line read_line(Unit& u, uint32_t row, const std::string& label) {
    Op rd;
    rd.op = kOpGather;
    rd.row = row;
    rd.size = kSzWord;
    rd.sgn = false;
    rd.mask = 0xFFFFFFFFu;
    rd.tag = static_cast<uint16_t>(0xC000u | row);
    for (int l = 0; l < kLanes; l++) {
        rd.off[static_cast<size_t>(l)] = static_cast<uint32_t>(l) * 4u;
    }

    // A gather of the row a writer just touched is the same-row case, so it may
    // have to wait out the turnaround; poll the backward wire rather than
    // assuming.
    u.present_op(rd);
    u.present();
    int guard = 0;
    while (u.stall()) {
        u.advance();
        u.present_op(rd);
        u.present();
        L1_CHECK(++guard < 16,
                 label << ": the port never freed for a line read");
    }
    const int64_t g = u.cycle;
    u.advance();
    for (int64_t t = g + 1; t < g + kLatency; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.tap_valid(),
                 label << ": a GATHER published the compose tap at cycle " << t);
        u.advance();
    }
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), label << ": the line read produced no result");
    L1_CHECK(!u.tap_valid(),
             label << ": a GATHER published the compose tap on its result "
                      "cycle");
    L1_CHECK(u.dut.out_tag_q == rd.tag, label << ": line read tag mismatch");
    const auto got = u.read_data();
    Line out{};
    for (int w = 0; w < kLineWords; w++) {
        out[static_cast<size_t>(w)] = got[static_cast<size_t>(w)];
    }
    u.advance();
    return out;
}

// Compared BYTE by byte rather than word by word, because §5.2's undefined
// bytes are masked at byte granularity: the other three bytes of an undefined
// byte's word are ordinary defined bytes and are held to the reference exactly.
void check_line(Unit& u, uint32_t row, const std::string& label) {
    const Line got = read_line(u, row, label);
    const Line& want = u.ref.mem[static_cast<size_t>(row)];
    const ByteLine& undef = u.ref.undef[static_cast<size_t>(row)];
    for (int i = 0; i < kLineBytes; i++) {
        if (undef[static_cast<size_t>(i)] != 0u) continue;
        const int shift = (i % 4) * 8;
        const uint32_t g = (got[static_cast<size_t>(i / 4)] >> shift) & 0xFFu;
        const uint32_t w = (want[static_cast<size_t>(i / 4)] >> shift) & 0xFFu;
        L1_CHECK(g == w,
                 label << ": line byte " << i << " (word " << (i / 4)
                       << ") mismatch: got " << g << ", want " << w);
    }
}

// Advances a just-granted operation from its grant cycle `g` to its REGRANT
// POINT (g + BEATS, the penultimate fabric beat), asserting that the port stays
// busy for every cycle in between and that both side channels keep to their
// windows. Leaves the harness sitting on the regrant cycle with nothing
// presented, so the caller decides what to grant there. Says nothing about
// out_valid_q: in a chained stream a PREDECESSOR's result legitimately lands
// inside this occupancy (that overlap is the throughput claim, checked
// explicitly by the cadence scenarios).
void run_to_regrant(Unit& u, int64_t g, const std::string& label,
                    const std::vector<Sched>& sched) {
    for (int64_t t = g + 1; t < g + kCadence; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(u.stall(), label << ": the port went free at cycle " << t
                                  << ", before its regrant point");
        check_port(u, sched, t, label);
        u.advance();
    }
}

// Idles the port from the current cycle until `until` (exclusive), presenting
// nothing but still holding both side channels to their windows.
void idle_until(Unit& u, int64_t until, const std::vector<Sched>& sched,
                const std::string& label) {
    while (u.cycle < until) {
        u.idle_inputs();
        u.present();
        check_port(u, sched, u.cycle, label);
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
        L1_CHECK(!u.tap_valid(), "reset: tap_valid_q set");
        L1_CHECK(!u.tap_last(), "reset: tap_last_q set");
        L1_CHECK(!u.fill_taken(),
                 "reset: fill_beat_taken set, which would pop the skid with no "
                 "install granted");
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
// FILL: install only, one beat per compose cycle, sourced from the skid
// ===========================================================================
TEST_CASE("L1DataArray: a fill installs the line one beat at a time from the "
          "skid head, taps nothing, and never reads cmd_payload_q",
          "[rtl][l1_data_array][fill]") {
    Unit u;
    OpGen gen(0xF111u);
    for (int iter = 0; iter < 60; iter++) {
        // The mask and the per-lane offsets are irrelevant to an install — it
        // extracts nothing — so they are randomized freely: a DUT that let
        // either steer the install would corrupt the readback.
        const uint32_t mask = (iter % 5 == 0) ? gen.next() : 0xFFFFFFFFu;
        Op op = gen.make(kOpFill, mask);
        // cmd_compose_only_q is a SCATTER field and must be ignored here: an
        // install that honored it would suppress its own array write.
        op.compose_only = (iter % 3 == 0);
        const std::string label = "fill iter " + std::to_string(iter);
        // run_and_check pins fill_beat_taken to exactly G+3 .. G+BEATS+2 and
        // tap_valid_q to nothing at all, on every cycle of the operation.
        run_and_check(u, op, label);
        // The install is only observable through the array: read it back. The
        // reference holds op.payload; the DUT was driven with its complement on
        // cmd_payload_q, so a payload-sourced install fails here loudly.
        check_line(u, op.row, label + " readback");
    }

    // Beat ORDER, stated word by word rather than only in aggregate: each beat
    // of this install carries individually identifiable words, so a beat routed
    // to the wrong quarter of the line, or a skid popped out of order, names
    // exactly which word moved.
    Op ordered;
    ordered.op = kOpFill;
    ordered.row = 88u;
    ordered.mask = 0u;  // an install serves no lanes
    ordered.tag = 0x0BEDu;
    for (int w = 0; w < kLineWords; w++) {
        ordered.payload[static_cast<size_t>(w)] =
            0x1000u + static_cast<uint32_t>((w / kBeatLanes) * 0x100 +
                                            (w % kBeatLanes));
    }
    run_and_check(u, ordered, "quarter-ordered install");
    const Line got = read_line(u, 88u, "quarter-ordered install readback");
    for (int w = 0; w < kLineWords; w++) {
        L1_CHECK(got[static_cast<size_t>(w)] ==
                     ordered.payload[static_cast<size_t>(w)],
                 "install beat " << (w / kBeatLanes) << " landed word " << w
                                 << " as " << got[static_cast<size_t>(w)]
                                 << ", expected "
                                 << ordered.payload[static_cast<size_t>(w)]);
    }
}

// ===========================================================================
// GATHER: per-lane word selection, byte rotate, size/sign extension
// ===========================================================================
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
// SCATTER: compose-in-array under byte enables, and the compose tap that
// exports the same merge products to the write buffer
// ===========================================================================
TEST_CASE("L1DataArray: a store composes into the array under its byte enables "
          "and taps the same merge products",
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
        Op op = gen.make(kOpScatter, mask);
        // Every third iteration is the WRITE-AROUND variant: the merge runs and
        // the tap publishes exactly as before, but the array must not move.
        op.compose_only = (iter % 3 == 0);
        const std::string label = "scatter iter " + std::to_string(iter) +
                                  (op.compose_only ? " (compose-only)" : "");
        // Read the row out of the DUT before and after, so "the array did not
        // change" is proved against the DUT's own earlier contents and not only
        // against the reference. run_and_check checks the tap on every beat.
        const Line before = read_line(u, op.row, label + " before");
        run_and_check(u, op, label);
        const Line after = read_line(u, op.row, label + " after");
        if (op.compose_only) {
            int bad = -1;
            for (int w = 0; w < kLineWords; w++) {
                if (before[static_cast<size_t>(w)] != after[static_cast<size_t>(w)]) {
                    bad = w;
                    break;
                }
            }
            L1_CHECK(bad < 0,
                     label << ": the array changed at word " << bad
                           << " under a compose-only scatter, which must leave "
                              "the resident line untouched");
        }
        check_line(u, op.row, label + " readback");
    }
    L1_CHECK(u.ref.undef_bytes == 0u,
             "the sweep generated " << u.ref.undef_bytes << " differing-value "
             "same-byte collisions, so its generator violated the §5.2 software "
             "contract and masked that many bytes out of its own comparisons");
}

TEST_CASE("L1DataArray: bytes no lane names survive a store untouched, and a "
          "compose-only store touches nothing at all",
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

    // The write-around twin: same single byte, same tap, no array movement. A
    // DUT that wrote anyway would be invisible to a tap-only check, so the
    // before/after comparison is what carries this case.
    Op wa = st;
    wa.compose_only = true;
    wa.payload[13] = 0x5Au;
    wa.tag = static_cast<uint16_t>(st.tag ^ 0x0FF0u);
    const Line before = read_line(u, 7u, "compose-only single byte: before");
    run_and_check(u, wa, "compose-only single byte");
    const Line after = read_line(u, 7u, "compose-only single byte: after");
    int bad = -1;
    for (int w = 0; w < kLineWords; w++) {
        if (before[static_cast<size_t>(w)] != after[static_cast<size_t>(w)]) {
            bad = w;
            break;
        }
    }
    L1_CHECK(bad < 0,
             "a compose-only store moved word " << bad
                 << " of the resident line");
    L1_CHECK(((after[19] >> 16) & 0xFFu) == 0xA5u,
             "the byte a compose-only store named lost the value the earlier "
             "resident store had put there");
}

TEST_CASE("L1DataArray: two lanes writing different bytes of one word both "
          "land",
          "[rtl][l1_data_array][scatter]") {
    Unit u;
    OpGen gen(11);
    // Lanes 2 and 5 share beat 0. Different bytes of the same word are NOT a
    // §5.2 collision and must both land exactly: a merge resolved per WORD
    // rather than per byte would let one lane's whole word clobber the other's
    // byte, which this catches — in the array AND, through run_and_check's
    // per-beat tap check, in the record the write buffer would have taken.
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

namespace {

// Requires that `row`'s undefined set is EXACTLY the bytes listed, so a
// scenario states both halves of §5.2: the colliding byte is unchecked, and
// every other byte of the line — the colliding byte's own word included — is
// still held to the reference by check_line.
void check_undef_set(Unit& u, uint32_t row, const std::vector<int>& bytes,
                     const std::string& label) {
    ByteLine want{};
    for (const int b : bytes) want[static_cast<size_t>(b)] = 1u;
    const ByteLine& got = u.ref.undef[static_cast<size_t>(row)];
    for (int i = 0; i < kLineBytes; i++) {
        L1_CHECK(got[static_cast<size_t>(i)] == want[static_cast<size_t>(i)],
                 label << ": byte " << i << " is marked "
                       << (got[static_cast<size_t>(i)] != 0u ? "undefined"
                                                             : "defined")
                       << ", which is not what §5.2 says about it");
    }
}

// Installs `row` with an all-zero line, so a scenario can state "the colliding
// byte WAS written" against a sentinel: the enable side of the merge is an OR,
// so a collision can never leave a byte undriven, and every contender below is
// non-zero — so any legal outcome, including a value the OR fabricated out of
// two lanes' data, differs from the sentinel.
void install_zero_line(Unit& u, OpGen& gen, uint32_t row,
                       const std::string& label) {
    Op fill = gen.make(kOpFill, 0xFFFFFFFFu);
    fill.row = row;
    for (int w = 0; w < kPayloadWords; w++) {
        fill.payload[static_cast<size_t>(w)] = 0u;
    }
    run_and_check(u, fill, label);
}

}  // namespace

TEST_CASE("L1DataArray: same-beat lanes colliding on one byte store an agreed "
          "value and leave a disagreed one undefined",
          "[rtl][l1_data_array][scatter]") {
    Unit u;
    OpGen gen(12);
    install_zero_line(u, gen, 4u, "same-beat collision: install row 4");
    install_zero_line(u, gen, 6u, "same-beat collision: install row 6");

    // AGREED. Lanes 1 and 6 share beat 0 and name the same byte with the SAME
    // value: §5.2's carve-out, which the merge satisfies structurally because
    // the OR of a value with itself is that value. Lanes 0 and 7 take the
    // word's neighbouring bytes so the case also says a collision does not
    // smear sideways. Nothing is masked — an agreed collision is fully defined,
    // in the array and in the tap alike.
    const uint32_t word_idx = 7;
    Op eq = gen.make(kOpScatter, (1u << 0) | (1u << 1) | (1u << 6) | (1u << 7));
    eq.row = 4u;
    eq.size = kSzByte;
    eq.off[0] = word_idx * 4 + 1;
    eq.off[1] = word_idx * 4 + 2;
    eq.off[6] = word_idx * 4 + 2;
    eq.off[7] = word_idx * 4 + 3;
    eq.payload[0] = 0xE1u;
    eq.payload[1] = 0x5Au;
    eq.payload[6] = 0x5Au;
    eq.payload[7] = 0xE2u;
    run_and_check(u, eq, "agreed same-beat collision");
    check_undef_set(u, 4u, {}, "agreed same-beat collision");
    check_line(u, 4u, "agreed same-beat collision readback");
    L1_CHECK(((u.ref.mem[4][word_idx] >> 16) & 0xFFu) == 0x5Au,
             "the value both colliding lanes wrote is not what the reference "
             "expects at the byte they named");

    // DISAGREED. The same two lanes, differing data: §5.2 leaves that byte
    // undefined — it need not equal either datum. Lanes 0 and 7 hold the rest
    // of the word and lane 20 (a different beat, a different word) holds one
    // more byte, so everything the collision must NOT disturb is still compared
    // exactly.
    const uint32_t other_word = 18;
    Op ne = gen.make(kOpScatter,
                     (1u << 0) | (1u << 1) | (1u << 6) | (1u << 7) | (1u << 20));
    ne.row = 6u;
    ne.size = kSzByte;
    ne.off[0] = word_idx * 4 + 0;
    ne.off[1] = word_idx * 4 + 2;
    ne.off[6] = word_idx * 4 + 2;
    ne.off[7] = word_idx * 4 + 3;
    ne.off[20] = other_word * 4 + 1;
    ne.payload[0] = 0xC1u;
    ne.payload[1] = 0x11u;
    ne.payload[6] = 0x66u;
    ne.payload[7] = 0xC2u;
    ne.payload[20] = 0xC3u;
    // run_and_check's per-beat tap check skips the colliding byte's DATUM and
    // still compares its ENABLE, plus every other byte of every beat, exactly.
    run_and_check(u, ne, "disagreed same-beat collision");
    check_undef_set(u, 6u, {static_cast<int>(word_idx) * 4 + 2},
                    "disagreed same-beat collision");
    check_line(u, 6u, "disagreed same-beat collision readback");
    const Line got = read_line(u, 6u, "disagreed same-beat collision: the byte");
    L1_CHECK(((got[word_idx] >> 16) & 0xFFu) != 0x00u,
             "the byte two lanes disagreed on kept the installed sentinel, so "
             "the merge dropped it rather than leaving it undefined");

    // The same collision under write-around: the tap publishes it, the array
    // does not move at all — undefined byte included, since nothing is written.
    Op wa = ne;
    wa.compose_only = true;
    wa.payload[1] = 0x22u;
    wa.payload[6] = 0x77u;
    wa.tag = static_cast<uint16_t>(ne.tag ^ 0x1111u);
    const Line before = read_line(u, 6u, "compose-only collision: before");
    run_and_check(u, wa, "compose-only disagreed collision");
    const Line after = read_line(u, 6u, "compose-only collision: after");
    int bad = -1;
    for (int w = 0; w < kLineWords; w++) {
        if (before[static_cast<size_t>(w)] != after[static_cast<size_t>(w)]) {
            bad = w;
            break;
        }
    }
    L1_CHECK(bad < 0, "a compose-only collision store moved word " << bad);
}

TEST_CASE("L1DataArray: cross-beat lanes colliding on one byte store an agreed "
          "value and leave a disagreed one undefined",
          "[rtl][l1_data_array][scatter]") {
    Unit u;
    OpGen gen(13);
    install_zero_line(u, gen, 5u, "cross-beat collision: install row 5");
    install_zero_line(u, gen, 8u, "cross-beat collision: install row 8");

    // At the default shape lane 3 is in beat 0 and lane 20 in beat 2, so the two
    // contenders reach the array in DIFFERENT writes: each beat's tap carries
    // only its own lane's byte and is therefore perfectly defined, and the
    // collision exists only in the line the four writes leave behind. In the
    // one-beat build both lanes share the single beat and the case collapses
    // onto the same-beat scenario — still a valid check, but not distinct
    // coverage there.
    const uint32_t word_idx = 10;

    // AGREED across beats: ascending write order lands the value whichever beat
    // wrote last, so the byte is defined and nothing is masked.
    Op eq = gen.make(kOpScatter, (1u << 3) | (1u << 20));
    eq.row = 5u;
    eq.size = kSzByte;
    eq.off[3] = word_idx * 4 + 1;
    eq.off[20] = word_idx * 4 + 1;
    eq.payload[3] = 0x7Eu;
    eq.payload[20] = 0x7Eu;
    run_and_check(u, eq, "agreed cross-beat collision");
    check_undef_set(u, 5u, {}, "agreed cross-beat collision");
    check_line(u, 5u, "agreed cross-beat collision readback");
    L1_CHECK(((u.ref.mem[5][word_idx] >> 8) & 0xFFu) == 0x7Eu,
             "the value both colliding lanes wrote is not what the reference "
             "expects at the byte they named");

    // DISAGREED across beats. Lane 12 (beat 1) takes the neighbouring byte of
    // the same word, so the undefined byte's own word is still held exactly on
    // three of its four bytes.
    Op ne = gen.make(kOpScatter, (1u << 3) | (1u << 12) | (1u << 20));
    ne.row = 8u;
    ne.size = kSzByte;
    ne.off[3] = word_idx * 4 + 1;
    ne.off[20] = word_idx * 4 + 1;
    ne.off[12] = word_idx * 4 + 2;
    ne.payload[3] = 0x33u;
    ne.payload[12] = 0xA7u;
    ne.payload[20] = 0xCCu;
    run_and_check(u, ne, "disagreed cross-beat collision");
    check_undef_set(u, 8u, {static_cast<int>(word_idx) * 4 + 1},
                    "disagreed cross-beat collision");
    check_line(u, 8u, "disagreed cross-beat collision readback");
    const Line got = read_line(u, 8u, "disagreed cross-beat collision: the byte");
    L1_CHECK(((got[word_idx] >> 8) & 0xFFu) != 0x00u,
             "the byte two beats disagreed on kept the installed sentinel, so "
             "the later beat's write never reached the array");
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
    // the port mistakenly applied an inactive lane. Clearing the mask bit of
    // every lane the generator placed in that word — rather than re-pointing
    // those lanes elsewhere — is what keeps the store's ACTIVE lanes byte
    // disjoint, so the scenario says nothing about §5.2's collision rule by
    // accident.
    const uint32_t poison_word = 31;
    uint32_t mask = 0xFFFFFFFFu & ~(1u << 9);
    for (int l = 0; l < kLanes; l++) {
        if (l == 9) continue;
        if ((op.off[static_cast<size_t>(l)] >> 2) == poison_word) {
            mask &= ~(1u << l);
        }
    }
    op.off[9] = poison_word * 4u;
    op.payload[9] = 0xDEADBEEFu;
    op.mask = mask;
    const uint32_t before = u.ref.mem[9][poison_word];
    // The reference (built from op.mask, which excludes lane 9) is the oracle:
    // if this test passed with lane 9 left active in op.mask, it would prove
    // nothing about inactivity. The tap check inside run_and_check applies the
    // same oracle to the write-through record.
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
        // time, and a refused store must publish no tap beat either — the tap
        // is a product of the merge, so a captured-but-refused command would
        // show up there before it showed up in the array.
        u.present_op(poison);
        u.present();
        L1_CHECK(u.stall(),
                 "cycle " << t << ": a mid-occupancy presentation was not "
                 "refused");
        L1_CHECK(!u.tap_valid(),
                 "cycle " << t << ": a refused store presentation reached the "
                 "compose tap");
        u.advance();
    }
    for (int64_t t = g + kCadence; t < g + kLatency; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.stall(), "cycle " << t << ": the port refused an available "
                 "regrant slot");
        L1_CHECK(!u.tap_valid(),
                 "cycle " << t << ": a tap beat appeared with only a gather in "
                 "flight");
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
        // Every link is a GATHER, so each sources the array on its own grant
        // cycle: the chain exercises the back-to-back read handoff — the
        // successor's read is accepted while the retiring op still has two
        // fabric beats to run, and lands on rd_line_q exactly when it stops
        // needing the line. Sizes and signedness vary by construction of the
        // generator, so a control read from the wrong rank reshapes a tail.
        ops[static_cast<size_t>(i)] = gen.make(kOpGather, 0xFFFFFFFFu);
        ops[static_cast<size_t>(i)].row = 17u;
        wants[static_cast<size_t>(i)] = u.ref.apply(ops[static_cast<size_t>(i)]);
    }

    std::vector<Sched> sched;
    std::array<int64_t, kChain> grants{};
    grants[0] = u.grant(ops[0]);
    sched.push_back({grants[0], &ops[0]});
    for (int i = 1; i < kChain; i++) {
        const int64_t prev = grants[static_cast<size_t>(i - 1)];
        for (int64_t t = prev + 1; t < prev + kCadence; t++) {
            u.idle_inputs();
            u.present();
            check_port(u, sched, t, "read cadence");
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
        sched.push_back({grants[static_cast<size_t>(i)], &ops[static_cast<size_t>(i)]});
    }

    // Drain the last two results.
    const int64_t last = grants[kChain - 1];
    for (int64_t t = last + 1; t < last + kLatency; t++) {
        u.idle_inputs();
        u.present();
        check_port(u, sched, t, "read cadence drain");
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

TEST_CASE("L1DataArray: writers of either kind hand off with no bubble, and a "
          "same-line reader behind them pays a three-cycle turnaround",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(0x51051u);
    Op seed = gen.make(kOpFill, 0xFFFFFFFFu);
    seed.row = 33u;
    run_and_check(u, seed, "turnaround: install");

    // Four writers back to back, mixing both kinds. A writer's array writes
    // land at grant + 3 .. grant + BEATS + 2, and the NEXT writer's first write
    // lands the cycle AFTER this one's last — one write per cycle, never two —
    // so store -> store, store -> fill and fill -> store all need no bubble and
    // none of them ever contends for the one write port. The fill in the middle
    // is the case that used to carry a term of its own; it does not any more.
    constexpr int kChain = 4;
    std::array<Op, kChain> ops;
    for (int i = 0; i < kChain; i++) {
        const bool is_fill = (i == 2);
        ops[static_cast<size_t>(i)] =
            gen.make(is_fill ? kOpFill : kOpScatter, 0xFFFFFFFFu);
        ops[static_cast<size_t>(i)].row = 33u;
        // The second store is the write-around variant: it must hand off on the
        // same schedule and hold the same turnaround as a resident store.
        ops[static_cast<size_t>(i)].compose_only = (i == 1);
    }

    std::vector<Sched> sched;
    int64_t prev = -1;
    for (int i = 0; i < kChain; i++) {
        u.ref.apply(ops[static_cast<size_t>(i)]);
        if (i == 0) {
            prev = u.grant(ops[0]);
            sched.push_back({prev, &ops[0]});
            continue;
        }
        run_to_regrant(u, prev, "writer " + std::to_string(i - 1), sched);
        // The regrant cycle itself: the retiring writer is still writing, and
        // the verdict must differ by op on this one cycle — a same-row READER
        // is refused, either kind of WRITER is welcome.
        u.idle_inputs();
        u.present();
        check_port(u, sched, u.cycle, "writer chain regrant");
        L1_CHECK(u.stall_for(kOpGather, 33u),
                 "writer " << (i - 1) << ": a same-row reader was granted at "
                              "the regrant point, while writes were still "
                              "outstanding");
        L1_CHECK(!u.stall_for(kOpScatter, 33u),
                 "writer " << (i - 1) << ": a following SCATTER was refused at "
                              "the regrant point");
        L1_CHECK(!u.stall_for(kOpFill, 33u),
                 "writer " << (i - 1) << ": a following FILL was refused at "
                              "the regrant point — the retired fill-specific "
                              "turnaround term is gone");
        // The penultimate fabric beat: the next writer is granted with no
        // bubble, whichever kind it is.
        const int64_t g = u.grant(ops[static_cast<size_t>(i)]);
        L1_CHECK(g == prev + kCadence,
                 "writer " << i << " landed off-cadence: " << g
                           << " vs expected " << (prev + kCadence));
        sched.push_back({g, &ops[static_cast<size_t>(i)]});
        prev = g;
    }

    // Now a SAME-LINE reader behind the last writer. It must be refused until
    // every one of that writer's array writes has been accepted, which is three
    // cycles past the ordinary regrant point, and it must then see the composed
    // bytes of the whole chain: the turnaround is exactly what orders the last
    // compose ahead of this read. Meanwhile the tap timeline is checked on
    // every cycle, which is where the "an overlapping successor's first tap
    // lands at G+BEATS+4" claim is pinned — writer 0's last tap beat is at
    // g0 + BEATS + 3 and writer 1's first is the very next cycle, with no gap
    // and no interleave, so the consumer needs no per-beat tag.
    Op rd = gen.make(kOpGather, 0xFFFFFFFFu);
    rd.row = 33u;
    const auto want = u.ref.apply(rd);
    for (int64_t t = prev + 1; t < prev + kTurnaroundGrant; t++) {
        u.present_op(rd);
        u.present();
        L1_CHECK(u.stall(),
                 "cycle " << t << ": a same-line reader was granted before the "
                 "writer's writes had all been accepted");
        check_port(u, sched, t, "writer chain tail");
        u.advance();
    }
    u.present_op(rd);
    u.present();
    L1_CHECK(!u.stall(), "the same-line turnaround cost more than three "
             "cycles");
    const int64_t g = u.cycle;
    L1_CHECK(g == prev + kTurnaroundGrant,
             "the reader landed at cycle " << g << ", expected "
                                           << (prev + kTurnaroundGrant));
    u.advance();
    idle_until(u, g + kLatency, sched, "post-turnaround drain");
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "the post-turnaround reader produced no result");
    check_result(u, rd, want, "post-turnaround read");
    u.advance();
    check_line(u, 33u, "line 33 after the mixed writer chain");

    // The same equality with a lone FILL as the writer, granted and consumed
    // rather than only probed: §5.3.1's drain replay in miniature, where the
    // primary's GATHER is a same-row reader behind the fill that installed the
    // line and the turnaround is what makes it see all of it. Stated as an
    // EQUALITY — refused through fill grant + BEATS + 2, granted at fill grant
    // + BEATS + 3 — so a window that never expires fails just as loudly as one
    // that expires early.
    {
        Op fill = gen.make(kOpFill, 0xFFFFFFFFu);
        fill.row = 64u;
        for (int w = 0; w < kLineWords; w++) {
            fill.payload[static_cast<size_t>(w)] =
                0x515A0000u ^ (static_cast<uint32_t>(w) * 0x01020304u);
        }
        u.ref.apply(fill);
        const int64_t gf = u.grant(fill);

        Op fr;
        fr.op = kOpGather;
        fr.row = 64u;
        fr.size = kSzWord;
        fr.sgn = false;
        fr.mask = 0xFFFFFFFFu;
        fr.tag = 0x7A7Au;
        for (int l = 0; l < kLanes; l++) {
            fr.off[static_cast<size_t>(l)] = static_cast<uint32_t>(l) * 4u;
        }
        const auto fr_want = u.ref.apply(fr);

        const std::vector<Sched> live = {{gf, &fill}};
        for (int64_t t = gf + 1; t < gf + kTurnaroundGrant; t++) {
            u.present_op(fr);
            u.present();
            L1_CHECK(u.stall(),
                     "cycle " << t << ": a same-row reader was granted behind "
                     "an in-flight fill, so it could have read a "
                     "half-installed line");
            check_port(u, live, t, "reader behind fill");
            u.advance();
        }
        u.present_op(fr);
        u.present();
        L1_CHECK(!u.stall(),
                 "the reader was still refused at fill grant + BEATS + 3, "
                 "after the install's last beat had been accepted");
        const int64_t gfr = u.cycle;
        L1_CHECK(gfr == gf + kTurnaroundGrant,
                 "the reader landed at cycle " << gfr << ", expected "
                                               << (gf + kTurnaroundGrant));
        u.advance();
        idle_until(u, gfr + kLatency, {}, "reader behind fill drain");
        u.idle_inputs();
        u.present();
        L1_CHECK(u.out_valid(), "the post-fill reader produced no result");
        check_result(u, fr, fr_want, "reader behind fill");
        u.advance();
        L1_CHECK(u.fill_staged_empty(),
                 "the fill skid still holds staged beats after the install "
                 "retired");
    }
}

TEST_CASE("L1DataArray: a reader to another line is granted behind a writer "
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

    std::vector<Sched> sched;
    const int64_t gs = u.grant(st);
    sched.push_back({gs, &st});
    run_to_regrant(u, gs, "cross-line store", sched);
    // At the regrant point the verdict differs BY ROW on the same cycle: the
    // store's own line is refused, another line is not, and neither kind of
    // writer is refused at all.
    u.idle_inputs();
    u.present();
    L1_CHECK(u.stall_for(kOpGather, 33u),
             "the store's own line was readable while its writes were still "
             "outstanding");
    L1_CHECK(!u.stall_for(kOpGather, 34u),
             "a reader to another line was refused behind a store");
    L1_CHECK(!u.stall_for(kOpFill, 34u),
             "a fill was refused behind a store: writers share one write "
             "window and never turn each other around");
    L1_CHECK(!u.stall_for(kOpFill, 33u),
             "a SAME-ROW fill was refused behind a store: the turnaround term "
             "refuses readers only");

    // The reader's array read is accepted on the very cycle one of the store's
    // compose writes is, and its extraction runs while the rest of them are
    // still landing — all in the OTHER row, which is the whole reason the
    // wrapper's different-row independence makes this legal.
    const auto want = u.ref.apply(rd);
    const int64_t gr = u.grant(rd);
    sched.push_back({gr, &rd});
    L1_CHECK(gr == gs + kCadence,
             "the cross-line reader landed at cycle " << gr << ", expected "
                                                      << (gs + kCadence));
    idle_until(u, gr + kLatency, sched, "cross-line drain");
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
// so everything that beat reads — the extraction's shaping inputs, the
// operation controls — must ride the beat-group rank. Its final FABRIC-B beat
// (ga + BEATS + 2) runs one cycle after the successor's FIRST select cycle has
// reloaded THAT rank, so everything the shaping stage, the per-byte merge and
// the result rank read — the extracted words, the byte selects, the
// size/signedness, the published mask/tag/op, and the compose products and
// write row — must have ridden one stage further, into the mid-rank and the
// compose rank beside it.
namespace {
void overlap_pair(Unit& u, const Op& a, const Op& b, const std::string& label) {
    const auto want_a = u.ref.apply(a);
    const auto want_b = u.ref.apply(b);
    std::vector<Sched> sched;
    const int64_t ga = u.grant(a);
    sched.push_back({ga, &a});
    run_to_regrant(u, ga, label + ": leading op", sched);
    u.idle_inputs();
    u.present();
    check_port(u, sched, u.cycle, label + ": regrant cycle");
    const int64_t gb = u.grant(b);
    L1_CHECK(gb == ga + kCadence,
             label << ": the overlapping grant landed at cycle " << gb
                   << ", expected " << (ga + kCadence));
    sched.push_back({gb, &b});

    // The leading op's remaining beats — its last FABRIC-A beat and its last
    // FABRIC-B beat — run entirely on staged state, and publish nothing until
    // the schedule says so.
    for (int64_t t = gb + 1; t < ga + kLatency; t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.out_valid(), label << ": the leading result appeared early, "
                                          "at cycle " << t);
        check_port(u, sched, t, label);
        u.advance();
    }
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(),
             label << ": the leading result did not appear at its own grant + "
                      "BEATS + 3");
    check_port(u, sched, ga + kLatency, label + ": leading result cycle");
    check_result(u, a, want_a, label + ": leading op across the overlap");
    u.advance();

    idle_until(u, gb + kLatency, sched, label + ": trailing drain");
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), label << ": the trailing result never appeared");
    check_port(u, sched, gb + kLatency, label + ": trailing result cycle");
    check_result(u, b, want_b, label + ": trailing op");
    u.advance();
    L1_CHECK(u.fill_staged_empty(),
             label << ": the fill skid still holds staged beats after both "
                      "operations retired");
}
}  // namespace

TEST_CASE("L1DataArray: an operation granted at the regrant point does not "
          "disturb the retiring one",
          "[rtl][l1_data_array][timing]") {
    Unit u;
    OpGen gen(0x0FE11u);

    // The leading op is a FILL in both pairs: its write row is the one
    // per-operation datum its final compose beat still needs, and its metadata
    // is published a cycle after the successor owns the beat-group rank.
    Op a = gen.make(kOpFill, 0xFFFFFFFFu);
    a.row = 21u;
    a.tag = 0xA5A5u;
    a.size = kSzByte;
    a.sgn = true;

    // FILL behind FILL: the successor's own beats are queued behind the
    // leading fill's in the skid, so a pop schedule that ran one cycle wide of
    // its window would install the wrong quarter from the wrong line.
    Op b = gen.make(kOpFill, 0x0F0F0F0Fu);
    b.row = 22u;
    b.tag = 0x5A5Au;
    b.size = kSzWord;
    b.sgn = false;
    overlap_pair(u, a, b, "fill behind fill");
    check_line(u, 21u, "the leading fill's line after a fill/fill overlap");
    check_line(u, 22u, "the trailing fill's line after a fill/fill overlap");

    // FILL then SCATTER: the successor's operation differs, so a rank control
    // captured at grant would make the leading fill's last beat behave like a
    // store (and publish the wrong op), and the store's own tap would start a
    // beat early.
    Op c = gen.make(kOpFill, 0xFFFF0000u);
    c.row = 23u;
    c.tag = 0x1357u;
    Op d = gen.make(kOpScatter, 0x0000FFFFu);
    d.row = 24u;
    d.tag = 0x2468u;
    overlap_pair(u, c, d, "scatter behind fill");
    check_line(u, 23u, "the fill's line after a scatter/fill overlap");
    check_line(u, 24u, "the store's line after a scatter/fill overlap");

    // SCATTER then FILL: the mirror handoff. The store's last compose write and
    // the fill's first install write are adjacent cycles on the one write port.
    Op e = gen.make(kOpScatter, 0xFFFFFFFFu);
    e.row = 25u;
    e.tag = 0x9ABCu;
    Op f = gen.make(kOpFill, 0xFFFFFFFFu);
    f.row = 26u;
    f.tag = 0xCBA9u;
    overlap_pair(u, e, f, "fill behind scatter");
    check_line(u, 25u, "the store's line after a fill/scatter overlap");
    check_line(u, 26u, "the fill's line after a fill/scatter overlap");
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
    // individually fatal. The two rows also hold visibly different lines, so a
    // successor's array read landing one cycle early would corrupt the retiring
    // gather's last beat as well.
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

    // A signed BYTE gather retiring under a word-sized gather of the OTHER row.
    // If the shaping controls came from the beat-group rank, the leading
    // gather's LAST beat would be shaped word-sized and unshifted; if the
    // metadata did, it would publish the successor's op, tag and mask.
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
    b.op = kOpGather;
    b.row = 41u;
    b.size = kSzWord;
    b.sgn = false;
    b.mask = 0x0000FFFFu;
    b.tag = 0x0BADu;
    for (int l = 0; l < kLanes; l++) {
        b.off[static_cast<size_t>(l)] = gen.aligned_offset(b.size);
    }
    L1_CHECK(a.size != b.size && a.sgn != b.sgn && a.tag != b.tag &&
                 a.mask != b.mask,
             "the pair must differ in size, signedness, tag and mask, or a "
             "control read from the wrong rank would go unnoticed");
    overlap_pair(u, a, b, "signed-byte gather retiring under a word gather");

    // The mirror: a word gather retiring under a signed BYTE gather. Reading
    // the controls live from the beat-group rank instead of the mid-rank would
    // let the successor's byte size shape the leading read's last lane group.
    Op c;
    c.op = kOpGather;
    c.row = 40u;
    c.size = kSzWord;
    c.sgn = false;
    c.mask = 0xF0F0F0F0u;
    c.tag = 0xF00Du;
    for (int l = 0; l < kLanes; l++) {
        c.off[static_cast<size_t>(l)] = gen.aligned_offset(c.size);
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
    L1_CHECK(c.size != d.size && c.sgn != d.sgn && c.tag != d.tag &&
                 c.mask != d.mask,
             "the mirror pair must differ in size, signedness, tag and mask "
             "too");
    overlap_pair(u, c, d, "word gather retiring under a signed-byte gather");

    // A GATHER retiring under a SCATTER: the operations differ, so a result
    // rank gated by the beat-group rank's op would drop the gather's last lane
    // group, and a tap gated by it would publish a beat too early.
    Op e;
    e.op = kOpGather;
    e.row = 40u;
    e.size = kSzHalf;
    e.sgn = true;
    e.mask = 0xFFFFFFFFu;
    e.tag = 0x4242u;
    for (int l = 0; l < kLanes; l++) {
        e.off[static_cast<size_t>(l)] = gen.aligned_offset(e.size);
    }
    Op f = gen.make(kOpScatter, 0x3333CCCCu);
    f.row = 41u;
    f.tag = 0x2424u;
    overlap_pair(u, e, f, "gather retiring under a scatter");

    // Row 40 is read-only across all three pairs; row 41 took the store above.
    check_line(u, 40u, "row 40 after the fabric-B overlaps");
    check_line(u, 41u, "row 41 after the fabric-B overlaps");
}

TEST_CASE("L1DataArray: a writer's tail beats write its own row when a "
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

    std::vector<Sched> sched;
    const int64_t ga = u.grant(a);
    sched.push_back({ga, &a});
    run_to_regrant(u, ga, "tail rows: store A", sched);
    const int64_t gb = u.grant(b);
    sched.push_back({gb, &b});
    L1_CHECK(gb == ga + kCadence,
             "the second store landed off-cadence: " << gb << " vs "
                                                     << (ga + kCadence));
    idle_until(u, gb + kLatency + 1, sched, "tail rows drain");
    check_line(u, 3u, "row 3 after two overlapped stores");
    check_line(u, 4u, "row 4 after two overlapped stores");

    // The install's mirror. A fill's write row rides to the compose rank for
    // exactly the same reason a store's does, and its DATA comes off the skid
    // in the cycle it is written, so a pop schedule off by one cycle lands one
    // line's quarter in the other line — visible in both.
    {
        Op fa = gen.make(kOpFill, 0xFFFFFFFFu);
        fa.row = 5u;
        for (int w = 0; w < kLineWords; w++) {
            fa.payload[static_cast<size_t>(w)] =
                0xAAAA0000u | static_cast<uint32_t>(w);
        }
        Op fb = gen.make(kOpFill, 0xFFFFFFFFu);
        fb.row = 6u;
        for (int w = 0; w < kLineWords; w++) {
            fb.payload[static_cast<size_t>(w)] =
                0xBBBB0000u | static_cast<uint32_t>(w);
        }
        u.ref.apply(fa);
        u.ref.apply(fb);

        std::vector<Sched> fsched;
        const int64_t gfa = u.grant(fa);
        fsched.push_back({gfa, &fa});
        run_to_regrant(u, gfa, "tail rows: fill A", fsched);
        const int64_t gfb = u.grant(fb);
        fsched.push_back({gfb, &fb});
        L1_CHECK(gfb == gfa + kCadence,
                 "the second fill landed off-cadence: " << gfb << " vs "
                                                        << (gfa + kCadence));
        idle_until(u, gfb + kLatency + 1, fsched, "fill tail rows drain");
        L1_CHECK(u.fill_staged_empty(),
                 "the fill skid still holds staged beats after both installs "
                 "retired");
        check_line(u, 5u, "row 5 after two overlapped fills");
        check_line(u, 6u, "row 6 after two overlapped fills");
    }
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

    std::vector<Sched> sched;
    const int64_t ga = u.grant(a);
    sched.push_back({ga, &a});
    run_to_regrant(u, ga, "late grant: op A", sched);
    // The regrant slot passes unused — no command is presented on it.
    u.idle_inputs();
    u.present();
    L1_CHECK(!u.stall_for(kOpGather, kProbeRow),
             "the regrant slot was not offered");
    u.idle_inputs();
    u.present();
    u.advance();
    // One cycle late, on A's FINAL FABRIC-A beat: still legal, and B simply
    // starts its own schedule from there.
    const int64_t gb = u.grant(b);
    sched.push_back({gb, &b});
    L1_CHECK(gb == ga + kCadence + 1,
             "the late grant landed at cycle " << gb << ", expected "
                                               << (ga + kCadence + 1));
    // A's own result is untouched by the late successor: still grant + BEATS+3.
    idle_until(u, ga + kLatency, sched, "late grant: A drain");
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(),
             "A's result moved when its regrant slot went unused");
    check_result(u, a, want_a, "op A with a late successor");
    u.advance();
    idle_until(u, gb + kLatency, sched, "late grant: B drain");
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "the late-granted op produced no result");
    check_result(u, b, want_b, "op B after a one-cycle bubble");
    u.advance();
}
