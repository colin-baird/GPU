// tb_l1_data_array — SMOKE coverage for rtl/core/l1_data_array.sv (and the
// storage it instantiates, rtl/core/l1_bank_array.sv), the L1 data cache array
// and its shared, beat-serialized lane<->line port (spec §5.2.1 *Write port*,
// §5.3 *Read hit* and its write-around store miss, §5.3.1 *Port model*,
// §5.3.2's write-through record, §5.2's per-byte store rule). The unit is
// standalone — no cache controller or lane-side LSU/coalescer instantiates it —
// so per rtl/CLAUDE.md § Test-authoring timing this is the mechanical smoke
// gate rather than a directed L1 suite: a randomized sweep of the three
// operations against a small, self-contained reference model, plus the timing
// shape the module header states explicitly (grant, N + 3 latency,
// one-operation-per-N throughput with the regrant at the PENULTIMATE
// FABRIC-A beat, busy refusal, the three-cycle writer -> same-row-reader
// turnaround, the compose tap's per-beat schedule, the fill skid's per-beat
// pop, and the per-operation state that must ride the beat pipeline for the
// overlapping regrant to be correct — which with the fabric split in two means
// state that must ride it TWO stages, since a retiring operation's last
// FABRIC-B beat runs while the successor already owns the beat-group rank).
// The adversarial ladder — SVA, mutation gates, lockstep against the timing
// model — is authored once the unit's shape settles.
//
// N IS PER OPERATION, NOT A CONSTANT. The port's occupancy is the §5.3 fixed
// phased walk's beat count — phases ascending, quarters ascending within a
// phase, an empty or single-quarter phase costing its one beat, so
// N = SUM_p max(1, quarters phase p touches) in [BEATS, 4*BEATS] — and a FILL
// is always exactly BEATS beats on identity presence. Every schedule pin below
// is therefore a derivation off THIS operation's walk, which the harness
// enumerates from the command's own offsets and lane mask through the shared
// mirror in tb/l1_common/l1_phased_walk.h. That enumerator is the reference
// for three separate things at once: the operation's occupancy and latency,
// which beat of the run carries which lanes (so a tap beat's expected byte
// enables are exactly its served lanes' bytes and an empty phase's beat taps
// with every enable clear), and which lanes each gather beat publishes on the
// WRITEBACK BEAT FACE. A scenario whose stimulus keeps every phase inside one
// quarter runs at the floor, N == BEATS, and its expectations are the same
// numbers the unconditional port produces — which is what makes the unbanked
// build below a regression anchor rather than a separate contract.
//
// THE GATHER'S VALUES LEAVE ONE BEAT AT A TIME, and the harness accumulates
// them exactly as the gather buffer file does: a beat overwrites its SERVED
// slots at its PHASE, and the run's last beat shares the completion cycle, so
// the mirror is complete on the cycle `out_valid_q` pulses. A slot no beat
// served keeps a previous operation's value, which `out_mask_q` tells the
// consumer to ignore.
//
// THE REFERENCE is written from the module header and the spec alone, never
// from observed DUT behavior, and it carries its own copy of the array: 256
// lines of 32 words, all zero at power up (the prim_ram_sdp_be wrapper's
// documented power-up state).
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
//           taps nothing, and never reads `cmd_payload_beat_q` — which is why every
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

// Three DUT builds share this file.
//
//   default            the shipped shape: BEAT_LANES 8, BEATS 4, BANKED 1 —
//                      the §5.3 quarter walk, where N is a property of the
//                      operation's own lanes.
//   L1_TB_ONE_BEAT     the degenerate BEAT_LANES = LANES elaboration, where
//                      every scenario runs at BEATS = 1 — the one
//                      configuration in which the SELECT-stage write-pending
//                      term is load-bearing (it is the sole guard on the
//                      writer's first post-grant cycle, before the later
//                      stages' terms arm; at BEATS >= 2 it is
//                      elaboration-gated out as redundant). The one-beat shape
//                      cannot satisfy the banked walk's quarter-shape guard,
//                      so it elaborates the unconditional port.
//   L1_TB_UNBANKED     the DEFAULT geometry with BANKED = 0: the unconditional
//                      one-beat-per-phase port, the sim's regression-anchor
//                      configuration. Every scenario in this file — the
//                      randomized sweeps included — must run at exactly
//                      N == BEATS there, so it is the schedule anchor the
//                      banked walk's variable occupancy is measured against.
#ifdef L1_TB_ONE_BEAT
#include "Vl1_data_array_ob.h"
using L1Dut = Vl1_data_array_ob;
#elif defined(L1_TB_UNBANKED)
#include "Vl1_data_array_ub.h"
using L1Dut = Vl1_data_array_ub;
#else
#include "Vl1_data_array.h"
using L1Dut = Vl1_data_array;
#endif
#include "l1_phased_walk.h"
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
constexpr bool kBanked = false;
#elif defined(L1_TB_UNBANKED)
constexpr int kBeats = 4;                              // LANES / BEAT_LANES
constexpr bool kBanked = false;
#else
constexpr int kBeats = 4;                              // LANES / BEAT_LANES
constexpr bool kBanked = true;
#endif
constexpr int kBeatLanes = kLanes / kBeats;
// A beat-local lane mask, written so the degenerate BEAT_LANES == LANES build
// does not shift a 32-bit literal by 32.
constexpr uint32_t kBeatLaneMask =
    (kBeatLanes >= 32) ? 0xFFFFFFFFu : ((1u << (kBeatLanes % 32)) - 1u);
constexpr int kLineWords = 32;
constexpr int kLineBytes = kLineWords * 4;             // 128
constexpr int kLines = 256;
constexpr int kOffW = 7;                               // clog2(kLineBytes)
constexpr int kOffWords = (kLanes * kOffW + 31) / 32;  // 7
constexpr int kPayloadWords = kLanes;                  // the record, 32 words
constexpr int kWBeatWords = kBeatLanes;                // the beat pin's width

constexpr uint8_t kOpGather = 0;
constexpr uint8_t kOpScatter = 1;
constexpr uint8_t kOpFill = 2;

constexpr uint8_t kSzByte = 0;
constexpr uint8_t kSzHalf = 1;
constexpr uint8_t kSzWord = 2;

// ---------------------------------------------------------------------------
// The port's timing shape, from the module header, written as derivations off
// ONE quantity — the operation's own phased beat count N — so no scenario
// hand-solves a schedule and none of them carries a beat count of its own.
//   - a granted operation's result appears N + 3 cycles after the grant cycle
//     (the array read's two stages, the select stage, the FABRIC-A beat run,
//     and the FABRIC-B beat behind it), uniformly for all three operations —
//     a writer's completion pulse included, even though its last array write
//     landed one cycle earlier, at grant + N + 2;
//   - the port regrants at the PENULTIMATE FABRIC-A beat, grant + N, so a
//     stream sustains one operation per ITS OWN N cycles. FABRIC-B is a pure
//     pipeline extension: it moved the latency, not the cadence;
//   - a WRITER — a scatter of either variant, or a fill — has writes
//     outstanding from its grant through its final COMPOSE beat, occupying the
//     select, FABRIC-A and compose stages on the way, so a SAME-ROW reader
//     behind it is granted only at writer grant + N + 3. A different-row
//     reader, and any following WRITER of either kind, pay nothing. The window
//     therefore expires on exactly the cycle the writer publishes its
//     completion pulse, which is what turnaround_of == latency_of says;
//   - a scatter's compose beats leave through the tap at grant + 4 ..
//     grant + N + 3, the last of them on the result cycle and marked by a
//     coincident `tap_last_q`; a fill's beats are popped off the skid at
//     grant + 3 .. grant + BEATS + 2, the same cycles a scatter writes the
//     array (a fill's N is always BEATS);
//   - a predecessor's result therefore lands kResultLead cycles after its
//     SUCCESSOR's grant (latency minus cadence, which is 3 whatever N is),
//     which is where a chained stream must look for it.
// ---------------------------------------------------------------------------
// Latency less cadence: the same three cycles at every N, because both grow
// with the walk.
constexpr int64_t kResultLead = 3;
// Relative to the grant cycle: the first compose-tap beat and the first fill
// skid pop. Their far ends are functions of N, below. Both windows degenerate
// correctly at BEATS == 1, where each is one cycle wide.
constexpr int64_t kTapFirst = 4;
constexpr int64_t kPopFirst = 3;
// A fill's occupancy is identity presence, so it is BEATS beats whatever its
// mask and offsets say.
constexpr int64_t kFillBeats = kBeats;
constexpr int64_t kPopLast = kBeats + 2;

int64_t latency_of(int64_t n) { return n + 3; }
int64_t cadence_of(int64_t n) { return n; }
int64_t turnaround_of(int64_t n) { return n + 3; }
int64_t tap_last_of(int64_t n) { return n + 3; }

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
    // SCATTER: per-lane store words, driven onto the beat pin one eight-lane
    // group per cycle from the grant. FILL: the line
    // being installed, driven onto the modelled skid one beat at a time while
    // the beat pin carries its complement.
    std::array<uint32_t, kPayloadWords> payload{};
    uint16_t tag = 0;
};

// ---------------------------------------------------------------------------
// THE WALK ENUMERATOR. One operation's whole beat schedule, derived from its
// offsets and lane mask by the shared §5.3 mirror: beat i of the run carries
// phase `walk[i].phase`, serves quarter `walk[i].quarter` (-1 on an EMPTY
// phase's idle beat) and serves exactly the lanes of `walk[i].served`. A FILL
// takes identity presence — BEATS beats regardless of its mask — and so does
// every operation at the unbanked shape, where a beat reaches the whole line.
//
// Everything a scenario needs about the schedule comes from here: N is
// `walk.n`, the tap's per-beat expectation is its served lanes' compose
// products, and a gather beat writes exactly its served lanes' result slots.
// ---------------------------------------------------------------------------
l1walk::Walk walk_of(const Op& op) {
    return l1walk::phased_walk(op.off, op.mask, kBeatLanes, kBanked,
                               op.op == kOpFill);
}

int64_t beats_of(const Op& op) { return walk_of(op).n; }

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
// The compose products of a LANE SET. Over one beat's SERVED lanes this is
// exactly what the module's per-byte merge hands the bank write port, and
// therefore exactly what the tap must publish one cycle later; over all LANES
// it is the whole store's effect on the line.
//
// A served lane's bytes lie inside the beat's own quarter by construction — a
// lane is served on the beat that serves ITS quarter — so this one builder
// states the tap's quarter confinement too: bytes outside the served quarter
// belong to no served lane, so their enables come out clear. Under the
// unbanked shape a beat serves its whole phase and the same builder produces
// the line-wide record.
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

BeatRecord lane_set_record(const Op& op, uint32_t lanes) {
    BeatRecord r{};
    for (int l = 0; l < kLanes; l++) {
        if (((op.mask >> l) & 1u) == 0u) continue;
        if (((lanes >> l) & 1u) == 0u) continue;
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

BeatRecord beat_record(const Op& op, const l1walk::Walk& walk, int beat) {
    return lane_set_record(op, walk[beat].served);
}

// SCATTER's array effect, derived from the very same record builder the tap
// check uses, taken over the whole warp at once: applying all LANES lanes in
// ascending order leaves exactly what the walk's N sequential writes leave.
// Two lanes can name one byte only if they share a QUARTER, and a phase serves
// each of its quarters exactly once, so colliding lanes are either in one beat
// (where the merge is order-free) or in different PHASES — and phases run in
// ascending order, which is ascending lane order. Beats within a phase can
// therefore be reordered by the walk without moving any byte's final value.
// That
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
    const BeatRecord r = lane_set_record(op, 0xFFFFFFFFu);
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

    // Applies `op`'s side effect and returns the per-lane values the DUT's
    // writeback beats must assemble for it (a GATHER's; unused for the two
    // writers, which publish nothing on that face).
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
        pending_valid_ = false;
        drive_payload();
        drive_fill();
    }

    // Drives every command port from `op`, leaving cmd_valid_q asserted. Does
    // not advance the clock — callers decide whether the presentation is a
    // grant (port free) or a refused probe. A non-SCATTER's payload beats carry
    // the COMPLEMENT of its line: the pin is SCATTER-only, so a DUT that
    // sourced an install or a gather from it would produce bitwise-inverted
    // data rather than quietly agreeing.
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
            pending_[static_cast<size_t>(w)] =
                (op.op == kOpScatter) ? word : ~word;
        }
        pending_valid_ = true;
        drive_payload();
        drive_fill();
    }

    void present() {
        drive_payload();
        drive_fill();
        dut.clk = 0;
        dut.eval();
        sample_wb_beat();
    }

    void advance() {
        // The last chance to see this cycle's writeback beat: a caller may
        // reach the edge without having called present() again since the
        // outputs last moved.
        sample_wb_beat();
        // The pop is COMBINATIONAL-backward: it is read in the cycle whose
        // edge consumes the beat, so it is sampled BEFORE the edge and the
        // head advances only after it.
        const bool taken = fill_taken();
        // THE PAYLOAD WALK. A grant restarts it, so beat 0 is the one standing
        // on the pin at the grant itself and beat p stands during grant + p.
        // The earliest legal regrant is grant + N with N >= BEATS, so a walk
        // always retires before the next one arms it and the two arms below
        // cannot contend — which is exactly the argument the record's row-fill
        // rests on.
        const bool granted = (dut.cmd_valid_q != 0) && (dut.cmd_stall == 0);
        dut.clk = 1;
        dut.eval();
        cycle++;
        if (granted) {
            walk_ = pending_;
            pay_beat_ = 1;
        } else if (pay_beat_ >= 1 && pay_beat_ < kBeats) {
            pay_beat_++;
        }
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
    bool wbb_valid() const { return dut.wbb_valid_q != 0; }
    bool wbb_last() const { return dut.wbb_last_q != 0; }
    bool fill_taken() const { return dut.fill_beat_taken != 0; }

    // THE WRITEBACK BEAT FACE, ACCUMULATED INTO THE CONSUMER'S ROW. The array
    // publishes a GATHER's lanes one beat at a time — BEAT_LANES words, the
    // serve mask saying which of them are live, the phase one-hot saying where
    // in the warp they sit — and the gather buffer file writes each beat into
    // the warp's row under those serve bits. This mirror is that row: a beat
    // overwrites exactly its served slots, and a slot no beat served keeps
    // whatever an earlier operation left there, which is what `out_mask_q`
    // tells a consumer to ignore. Sampling it twice in one cycle is harmless —
    // a write of the same slots with the same words.
    void sample_wb_beat() {
        if (dut.wbb_valid_q == 0) return;
        const int phase = l1walk::apply_wb_beat(
            static_cast<uint32_t>(dut.wbb_ph_oh_q),
            static_cast<uint32_t>(dut.wbb_srv_q), dut.wbb_data_q, kBeatLanes,
            wb_shadow_);
        L1_CHECK(phase >= 0,
                 "cycle " << cycle << ": a published writeback beat did not "
                          "carry exactly one phase bit");
    }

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
    // issued on the grant cycle, the select stage runs grant + 1 .. grant + N,
    // FABRIC-A beat b executes on grant + 2 + b, FABRIC-B (the compose
    // stage) beat b on grant + 3 + b, and out_valid_q asserts N + 3 cycles
    // after the grant, where N is this operation's phased beat count.
    int64_t grant(const Op& op) {
        present_op(op);
        present();
        L1_CHECK(!stall(), "the port refused a grant on a free cycle");
        const int64_t g = cycle;
        if (op.op == kOpFill) push_fill(op);
        advance();
        return g;
    }

    std::array<uint32_t, kLanes> read_data() const { return wb_shadow_; }

private:
    std::deque<FillBeat> fill_q_;
    std::array<uint32_t, kLanes> wb_shadow_{};

    // THE PAYLOAD IS A BEAT PIN, and the producer owns its schedule: beat p
    // stands during cycle grant + p, and NOTHING outside a grant's own BEATS
    // cycles is meaningful. So the harness stands the presented command's beat
    // 0 while the command waits for its grant (the DUT captures row 0 on the
    // grant cycle itself), walks beats 1 .. BEATS-1 behind the grant, and
    // drives a POISON pattern on every other cycle — a DUT that sampled the pin
    // outside the window would then write recognizable garbage into a record
    // rather than picking up a stale but plausible value.
    std::array<uint32_t, kPayloadWords> pending_{};
    std::array<uint32_t, kPayloadWords> walk_{};
    bool pending_valid_ = false;
    int pay_beat_ = kBeats;

    void drive_payload() {
        for (int i = 0; i < kWBeatWords; i++) {
            uint32_t word = 0xDEAD0000u ^ static_cast<uint32_t>(i);
            if (pay_beat_ >= 1 && pay_beat_ < kBeats) {
                word = walk_[static_cast<size_t>(pay_beat_ * kBeatLanes + i)];
            } else if (pending_valid_) {
                word = pending_[static_cast<size_t>(i)];
            }
            dut.cmd_payload_beat_q[i] = word;
        }
    }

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
// An entry carries the operation's WALK, enumerated once at the grant, so
// every window below is that operation's own N rather than a file-wide
// constant. Constructed from (grant cycle, op) so a call site reads the same
// as it did when the port had one schedule.
struct Sched {
    Sched(int64_t grant_cycle, const Op* which)
        : g(grant_cycle), op(which), walk(walk_of(*which)) {}

    int64_t g = 0;
    const Op* op = nullptr;
    l1walk::Walk walk;

    int64_t n() const { return walk.n; }
};

struct TapExp {
    bool valid = false;
    bool last = false;
    const Sched* s = nullptr;
    int beat = 0;
};

TapExp expect_tap(const std::vector<Sched>& sched, int64_t t) {
    TapExp e;
    for (const Sched& s : sched) {
        if (s.op->op != kOpScatter) continue;
        if (t >= s.g + kTapFirst && t <= s.g + tap_last_of(s.n())) {
            e.valid = true;
            e.last = (t == s.g + tap_last_of(s.n()));
            e.s = &s;
            e.beat = static_cast<int>(t - s.g - kTapFirst);
        }
    }
    return e;
}

// The writeback beat face's window is the tap's, mirrored onto the gather
// direction: beat g of a GATHER is published at G+4+g, so the run occupies
// G+4 .. G+N+3 and its last beat shares the result cycle. Nothing else on the
// port publishes here — a scatter's and a fill's beats are refused at the
// source, which is what keeps them out of the gather RAM's write port.
TapExp expect_wbb(const std::vector<Sched>& sched, int64_t t) {
    TapExp e;
    for (const Sched& s : sched) {
        if (s.op->op != kOpGather) continue;
        if (t >= s.g + kTapFirst && t <= s.g + tap_last_of(s.n())) {
            e.valid = true;
            e.last = (t == s.g + tap_last_of(s.n()));
            e.s = &s;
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
//   - `tap_valid_q` is set on exactly the scatter beats G+4 .. G+N+3 of some
//     in-flight scatter and CLEAR on every other cycle — so a gather or a
//     fill that published anything fails, and so does a scatter that published
//     one beat early, one beat late, or for its whole occupancy;
//   - `tap_last_q` is set on exactly the run's FINAL tap beat, G+N+3, and
//     clear on every other cycle — every non-final tap beat included, and every
//     cycle with no tap at all, so the marker can never appear unaccompanied.
//     At N > BEATS this is the only thing that delimits the record: the
//     consumer has no beat count of its own;
//   - the published `tap_be_q` is EXACTLY the beat's merge enables — the bytes
//     of the lanes THIS BEAT SERVES, which under the banked walk confines them
//     to the served quarter, and clear everywhere else (required even for a
//     byte §5.2 left undefined, since the enable side is an OR). An EMPTY
//     phase's beat therefore taps with every enable clear;
//   - `tap_data_q` carries the byte the beat's served lanes stored under every
//     set enable §5.2 defines;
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
        const BeatRecord want = beat_record(*e.s->op, e.s->walk, e.beat);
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
                       << " of " << e.s->n() << ", phase "
                       << e.s->walk[e.beat].phase << ", quarter "
                       << e.s->walk[e.beat].quarter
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
                       << " of " << e.s->n() << ", phase "
                       << e.s->walk[e.beat].phase << ", quarter "
                       << e.s->walk[e.beat].quarter
                       << "): tap_data_q byte " << bad_data
                       << " does not carry the byte the beat's served lanes "
                          "stored");
    }
    const TapExp w = expect_wbb(sched, t);
    const bool wbb = u.wbb_valid();
    L1_CHECK(wbb == w.valid,
             label << ": cycle " << t << ": wbb_valid_q was "
                   << (wbb ? "SET" : "clear") << ", expected "
                   << (w.valid ? "SET" : "clear"));
    const bool wlast = u.wbb_last();
    L1_CHECK(wlast == w.last,
             label << ": cycle " << t << ": wbb_last_q was "
                   << (wlast ? "SET" : "clear") << ", expected "
                   << (w.last ? "SET" : "clear")
                   << (w.valid ? "" : " (no writeback beat on this cycle)"));
    if (w.valid && wbb) {
        const uint32_t got_srv = static_cast<uint32_t>(u.dut.wbb_srv_q);
        const uint32_t want_srv =
            (w.s->walk[w.beat].served >> (w.s->walk[w.beat].phase * kBeatLanes))
            & kBeatLaneMask;
        L1_CHECK(got_srv == want_srv,
                 label << ": cycle " << t << " (writeback beat " << w.beat
                       << " of " << w.s->n() << ", phase "
                       << w.s->walk[w.beat].phase << ", quarter "
                       << w.s->walk[w.beat].quarter << "): wbb_srv_q was "
                       << got_srv << ", expected " << want_srv);
        const uint32_t got_ph = static_cast<uint32_t>(u.dut.wbb_ph_oh_q);
        L1_CHECK(got_ph == (1u << w.s->walk[w.beat].phase),
                 label << ": cycle " << t << ": wbb_ph_oh_q named phase other "
                          "than " << w.s->walk[w.beat].phase);
        L1_CHECK(u.dut.wbb_tag_q == w.s->op->tag,
                 label << ": cycle " << t << ": wbb_tag_q was not the "
                          "operation's tag on an intermediate beat");
    }

    const bool pop = expect_pop(sched, t);
    L1_CHECK(u.fill_taken() == pop,
             label << ": cycle " << t << ": fill_beat_taken was "
                   << (u.fill_taken() ? "SET" : "clear") << ", expected "
                   << (pop ? "SET" : "clear"));
}

// Checks the ACCUMULATED writeback beats against the reference for `op`, plus
// the echoed completion metadata (mask, op, tag). Neither writer publishes data
// — a store's result is the array and the compose tap, a fill's is the array —
// so only a GATHER's beats reach the mirror. Inactive slots are unspecified (no
// beat ever serves a lane the walk did not serve) and are deliberately skipped;
// a consumer is expected to gate reads by out_mask_q, which this DOES check.
// The mirror is read on the RESULT CYCLE, when the run's last beat is standing:
// that is precisely the atomicity the consumer relies on.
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

// Grants `op` on a free port, asserts NO result appears before grant + N + 3
// (negative-space, every intermediate cycle), asserts the backward wire's
// shape on every one of those cycles — busy until the penultimate fabric beat,
// free from it, the writer turnaround qualified by op and row, and a following
// WRITER never refused by that turnaround — plus both per-beat side channels
// on every cycle from the grant to one past the pulse. Then asserts the result
// appears exactly at grant + N + 3 and matches the reference. Would fail if the
// sequencer were stubbed to complete in 0 cycles (out_valid_q would assert
// immediately, failing the negative-space loop), if the latency or the regrant
// point moved either direction, or if either side channel fired for the whole
// occupancy instead of its own window.
//
// N IS THIS OPERATION'S OWN, so the whole shape moves with the walk: a
// scenario whose phases each stay in one quarter runs at the floor and a
// scenario that spreads them runs longer, and each is held to its own
// schedule exactly. A DUT that charged a fixed count would fail both
// directions — early on a spread operation, late on a packed one.
//
// The turnaround is asserted as an EQUALITY, which needs one probe past the
// loop: the window expires exactly on the result cycle, so the loop sees only
// refusals and the grant-side half of the equality is pinned at grant + N + 3
// below. A turnaround that never ended would otherwise pass.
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
    const int64_t n = sched[0].n();

    for (int64_t t = g + 1; t < g + latency_of(n); t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.out_valid(),
                 label << ": out_valid_q asserted early at cycle " << t);
        check_port(u, sched, t, label);
        // Busy until the port's regrant point, free from it on.
        const bool busy = (t < g + cadence_of(n));
        L1_CHECK(u.stall_for(kOpGather, kProbeRow) == busy,
                 label << ": at cycle " << t << " a non-colliding reader was "
                       << (busy ? "granted before the regrant point"
                                : "refused at or after the regrant point"));
        // A WRITER's writes are outstanding from its grant through its final
        // COMPOSE beat, so a SAME-ROW reader is refused for exactly that
        // window — even on the cycles a different-row reader is welcome. The
        // window's far end is one cycle past this loop (the result cycle), so
        // it is pinned after it; here the equality's refusal half runs.
        const bool held = writer && (t < g + turnaround_of(n));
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
             label << ": out_valid_q did not assert at grant + N + 3 (N = "
                   << n << ")");
    // The last tap beat is published on the result cycle, which is what lets
    // the consumer delimit a store record by the result pulse alone.
    check_port(u, sched, g + latency_of(n), label + " (result cycle)");
    check_result(u, op, want, label);
    if (writer) {
        // The grant-side half of the turnaround equality, on the one cycle the
        // loop above cannot reach: every one of the writer's array writes has
        // now been accepted, so the same-row reader it was holding must be
        // welcome. Without this the refusal loop alone would be satisfied by a
        // turnaround that never expires.
        L1_CHECK(!u.stall_for(kOpGather, op.row),
                 label << ": a SAME-ROW reader was still refused at grant + N "
                          "+ 3, after the writer's last array write had been "
                          "accepted");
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
//
// ITS OFFSETS ARE THE PACKED IDENTITY, so each phase's eight lanes name eight
// consecutive words — one whole quarter — and the readback runs at the floor,
// N == BEATS, on every build. That is deliberate: the line readback is the
// oracle for every data check in this file and must not carry a schedule of
// its own.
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
    const int64_t n = beats_of(rd);
    L1_CHECK(n == kBeats,
             label << ": the identity-offset line readback took " << n
                   << " beats, not the floor " << kBeats << " — every phase's "
                      "eight consecutive words lie in one quarter");
    u.advance();
    for (int64_t t = g + 1; t < g + latency_of(n); t++) {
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
// POINT (g + N, the penultimate fabric beat, where N is the walk length of the
// operation granted there — the last entry of `sched`), asserting that the port
// stays busy for every cycle in between and that both side channels keep to
// their windows. Leaves the harness sitting on the regrant cycle with nothing
// presented, so the caller decides what to grant there. Says nothing about
// out_valid_q: in a chained stream a PREDECESSOR's result legitimately lands
// inside this occupancy (that overlap is the throughput claim, checked
// explicitly by the cadence scenarios).
void run_to_regrant(Unit& u, int64_t g, const std::string& label,
                    const std::vector<Sched>& sched) {
    const int64_t n = sched.back().n();
    L1_CHECK(sched.back().g == g,
             label << ": run_to_regrant was handed a grant cycle that is not "
                      "the last scheduled operation's");
    for (int64_t t = g + 1; t < g + cadence_of(n); t++) {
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
          "skid head, taps nothing, and never reads cmd_payload_beat_q",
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
        // the payload beat pin, so a payload-sourced install fails here loudly.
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
    const int64_t n = beats_of(op);
    const int64_t g = u.grant(op);
    for (int64_t t = g + 1; t < g + cadence_of(n); t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(u.stall(),
                 "cycle " << t << ": cmd_stall low before the regrant point");
        L1_CHECK(!u.out_valid(),
                 "cycle " << t << ": out_valid_q asserted before the result");
        u.advance();
    }
    // t = g + N: the penultimate fabric beat, and the last cycle of this
    // operation's select stage. The port must offer the regrant slot here — the
    // whole one-per-N claim rests on it — and keep offering it on the final
    // beat too. This op writes nothing, so no turnaround term applies.
    for (int64_t t = g + cadence_of(n); t < g + latency_of(n); t++) {
        u.idle_inputs();
        u.present();
        L1_CHECK(!u.stall(),
                 "cycle " << t << ": the port refused an available regrant "
                             "slot at or after the penultimate beat");
        L1_CHECK(!u.out_valid(),
                 "cycle " << t << ": out_valid_q asserted before grant + N + 3");
        u.advance();
    }
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "out_valid_q did not assert at grant + N + 3");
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

    const int64_t n = beats_of(a);
    const int64_t g = u.grant(a);
    for (int64_t t = g + 1; t < g + cadence_of(n); t++) {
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
    for (int64_t t = g + cadence_of(n); t < g + latency_of(n); t++) {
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

TEST_CASE("L1DataArray: back-to-back reads sustain one operation per its own N "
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
        // The retiring link's OWN N paces the handoff: every link's offsets are
        // drawn independently, so the chain's grants march at a per-operation
        // period rather than a fixed one.
        const int64_t prev_n = sched.back().n();
        for (int64_t t = prev + 1; t < prev + cadence_of(prev_n); t++) {
            u.idle_inputs();
            u.present();
            check_port(u, sched, t, "read cadence");
            if (i >= 2 && t == prev + kResultLead) {
                // Exactly grant[i-2] + N + 3: op i-2's result must appear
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
        L1_CHECK(grants[static_cast<size_t>(i)] == prev + cadence_of(prev_n),
                 "grant " << i << " landed off-cadence: "
                          << grants[static_cast<size_t>(i)] << " vs expected "
                          << (prev + cadence_of(prev_n)) << " (the retiring "
                          << "operation's N is " << prev_n << ")");
        sched.push_back({grants[static_cast<size_t>(i)], &ops[static_cast<size_t>(i)]});
    }

    // Drain the last two results.
    const int64_t last = grants[kChain - 1];
    const int64_t last_n = sched.back().n();
    for (int64_t t = last + 1; t < last + latency_of(last_n); t++) {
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
             label << ": result did not present at its own grant + N + 3");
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
    // land at grant + 3 .. grant + N + 2, and the NEXT writer's first write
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
        const int64_t prev_n = sched.back().n();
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
        L1_CHECK(g == prev + cadence_of(prev_n),
                 "writer " << i << " landed off-cadence: " << g
                           << " vs expected " << (prev + cadence_of(prev_n)));
        sched.push_back({g, &ops[static_cast<size_t>(i)]});
        prev = g;
    }

    // Now a SAME-LINE reader behind the last writer. It must be refused until
    // every one of that writer's array writes has been accepted, which is three
    // cycles past the ordinary regrant point, and it must then see the composed
    // bytes of the whole chain: the turnaround is exactly what orders the last
    // compose ahead of this read. Meanwhile the tap timeline is checked on
    // every cycle, which is where the "an overlapping successor's first tap
    // lands at G+N+4" claim is pinned — writer 0's last tap beat is at
    // g0 + N0 + 3 and writer 1's first is the very next cycle, with no gap
    // and no interleave, so the consumer needs no per-beat tag whatever the
    // two walks' lengths are.
    const int64_t last_writer_n = sched.back().n();
    Op rd = gen.make(kOpGather, 0xFFFFFFFFu);
    rd.row = 33u;
    const auto want = u.ref.apply(rd);
    for (int64_t t = prev + 1; t < prev + turnaround_of(last_writer_n); t++) {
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
    L1_CHECK(g == prev + turnaround_of(last_writer_n),
             "the reader landed at cycle " << g << ", expected "
                                           << (prev +
                                               turnaround_of(last_writer_n)));
    u.advance();
    // The reader joins the schedule: it publishes writeback beats of its own,
    // whose window the drain below holds it to.
    sched.push_back({g, &rd});
    idle_until(u, g + latency_of(beats_of(rd)), sched, "post-turnaround drain");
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
    // + BEATS + 3, a fill's walk being identity presence and therefore always
    // BEATS beats — so a window that never expires fails just as loudly as one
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
        const int64_t fn = live[0].n();
        L1_CHECK(fn == kFillBeats,
                 "an install's identity presence must be exactly "
                     << kFillBeats << " beats, not " << fn);
        for (int64_t t = gf + 1; t < gf + turnaround_of(fn); t++) {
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
        L1_CHECK(gfr == gf + turnaround_of(fn),
                 "the reader landed at cycle " << gfr << ", expected "
                                               << (gf + turnaround_of(fn)));
        u.advance();
        const std::vector<Sched> reading = {{gfr, &fr}};
        idle_until(u, gfr + latency_of(beats_of(fr)), reading,
                   "reader behind fill drain");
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
    const int64_t store_n = sched[0].n();
    const int64_t gr = u.grant(rd);
    sched.push_back({gr, &rd});
    L1_CHECK(gr == gs + cadence_of(store_n),
             "the cross-line reader landed at cycle " << gr << ", expected "
                                                      << (gs +
                                                          cadence_of(store_n)));
    idle_until(u, gr + latency_of(sched.back().n()), sched, "cross-line drain");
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
// fabric stage. The retiring operation's final FABRIC-A beat (ga + Na + 1)
// runs one cycle AFTER the successor's grant has reloaded the operand record,
// so everything that beat reads — the extraction's shaping inputs, the
// operation controls — must ride the beat-group rank. Its final FABRIC-B beat
// (ga + Na + 2) runs one cycle after the successor's FIRST select cycle has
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
    const int64_t na = sched[0].n();
    run_to_regrant(u, ga, label + ": leading op", sched);
    u.idle_inputs();
    u.present();
    check_port(u, sched, u.cycle, label + ": regrant cycle");
    const int64_t gb = u.grant(b);
    L1_CHECK(gb == ga + cadence_of(na),
             label << ": the overlapping grant landed at cycle " << gb
                   << ", expected " << (ga + cadence_of(na)));
    sched.push_back({gb, &b});
    const int64_t nb = sched[1].n();

    // The leading op's remaining beats — its last FABRIC-A beat and its last
    // FABRIC-B beat — run entirely on staged state, and publish nothing until
    // the schedule says so.
    for (int64_t t = gb + 1; t < ga + latency_of(na); t++) {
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
                      "N + 3");
    check_port(u, sched, ga + latency_of(na), label + ": leading result cycle");
    check_result(u, a, want_a, label + ": leading op across the overlap");
    u.advance();

    idle_until(u, gb + latency_of(nb), sched, label + ": trailing drain");
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), label << ": the trailing result never appeared");
    check_port(u, sched, gb + latency_of(nb), label + ": trailing result cycle");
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
    // ga + Na + 2, by which cycle B's grant has reloaded the operand record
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
    const int64_t na = sched[0].n();
    run_to_regrant(u, ga, "tail rows: store A", sched);
    const int64_t gb = u.grant(b);
    sched.push_back({gb, &b});
    L1_CHECK(gb == ga + cadence_of(na),
             "the second store landed off-cadence: " << gb << " vs "
                                                     << (ga + cadence_of(na)));
    idle_until(u, gb + latency_of(sched[1].n()) + 1, sched, "tail rows drain");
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
        L1_CHECK(gfb == gfa + cadence_of(kFillBeats),
                 "the second fill landed off-cadence: " << gfb << " vs "
                     << (gfa + cadence_of(kFillBeats)));
        idle_until(u, gfb + latency_of(kFillBeats) + 1, fsched,
                   "fill tail rows drain");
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
    const int64_t na = sched[0].n();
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
    L1_CHECK(gb == ga + cadence_of(na) + 1,
             "the late grant landed at cycle " << gb << ", expected "
                                               << (ga + cadence_of(na) + 1));
    // A's own result is untouched by the late successor: still grant + N + 3.
    idle_until(u, ga + latency_of(na), sched, "late grant: A drain");
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(),
             "A's result moved when its regrant slot went unused");
    check_result(u, a, want_a, "op A with a late successor");
    u.advance();
    idle_until(u, gb + latency_of(sched[1].n()), sched, "late grant: B drain");
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "the late-granted op produced no result");
    check_result(u, b, want_b, "op B after a one-cycle bubble");
    u.advance();
}

// ===========================================================================
// The phased walk itself: occupancy, the served-lane partition, and the
// schedule the two follow
//
// Every case below builds its per-lane word layout EXPLICITLY, so the beat
// count it exercises is a property of the stimulus and not of a generator's
// seed. Each states the count it was built for and is held to it, which is
// what makes "the port charged the wrong number of beats" a failure rather
// than a different-but-consistent schedule.
// ===========================================================================
namespace {

using WordMap = std::array<int, kLanes>;

// A word-sized operation whose lane l names word `word[l]` of the line. Store
// payloads are lane-distinctive so a beat that served the wrong lanes shows up
// in the tap's data and not only in its enables.
Op word_op(uint8_t which, uint32_t row, uint32_t mask, const WordMap& word,
           uint16_t tag) {
    Op op;
    op.op = which;
    op.row = row;
    op.mask = mask;
    op.size = kSzWord;
    op.sgn = false;
    op.tag = tag;
    for (int l = 0; l < kLanes; l++) {
        const size_t k = static_cast<size_t>(l);
        op.off[k] = static_cast<uint32_t>(word[k]) * 4u;
        op.payload[k] = 0x51A70000u ^ (static_cast<uint32_t>(l) * 0x01030507u) ^
                        static_cast<uint32_t>(tag);
    }
    return op;
}

// Lane l owns word l: each phase's eight consecutive words are one whole
// quarter, so every phase costs its one beat and the walk runs at the floor.
WordMap packed_words() {
    WordMap w{};
    for (int l = 0; l < kLanes; l++) w[static_cast<size_t>(l)] = l;
    return w;
}

// PHASE 0 SPANS ALL FOUR QUARTERS, every other phase exactly one. Its lanes
// step the quarter on every lane (word (l%4)*8 + l/4), so the walk pays four
// beats for phase 0 and one each for phases 1..3 — seven in total, the
// smallest count that is neither the floor nor the ceiling.
WordMap one_wide_phase_words() {
    WordMap w{};
    for (int l = 0; l < kLanes; l++) {
        w[static_cast<size_t>(l)] = (l < kBeatLanes)
                                        ? ((l % 4) * 8 + l / 4)
                                        : ((l / 8) * 8 + (l % 8));
    }
    return w;
}

// EVERY PHASE SPANS ALL FOUR QUARTERS: the ceiling, 16 beats. Lane l takes
// quarter l % 4 and the (l / 4)-th word of it, so all 32 words are distinct
// and a word-sized store over the full mask is byte-disjoint.
WordMap every_phase_wide_words() {
    WordMap w{};
    for (int l = 0; l < kLanes; l++) {
        w[static_cast<size_t>(l)] = (l % 4) * 8 + l / 4;
    }
    return w;
}

// EVERY PHASE SPANS EXACTLY TWO QUARTERS: eight beats, and all 32 words
// distinct so a full-mask word store stays byte-disjoint. Lanes are grouped
// four at a time into a quarter, and the pair of quarters a phase reaches
// alternates with the phase.
WordMap two_quarter_phase_words() {
    WordMap w{};
    for (int l = 0; l < kLanes; l++) {
        const int quarter = ((l / 4) % 2) + 2 * ((l / 8) % 2);
        const int within = (l % 4) + 4 * ((l / 16) % 2);
        w[static_cast<size_t>(l)] = quarter * 8 + within;
    }
    return w;
}

// The count a scenario built its stimulus for. At the UNBANKED shapes the
// presence matrix is the identity for every operation, so the same stimulus
// runs at exactly BEATS beats — which is the whole point of building those
// variants: the scenario stays legal and its schedule pins collapse onto the
// anchor rather than being skipped.
void expect_beats(const Op& op, int64_t banked_n, const std::string& label) {
    const int64_t want = kBanked ? banked_n : kBeats;
    const int64_t got = beats_of(op);
    L1_CHECK(got == want,
             label << ": the stimulus walks " << got << " beats, not the "
                   << want << " its layout was built for");
}

// Installs `row` with a distinctive line so a gather of it reads real data.
void seed_line(Unit& u, uint32_t row, uint32_t key, const std::string& label) {
    Op fill;
    fill.op = kOpFill;
    fill.row = row;
    fill.mask = 0u;
    fill.tag = static_cast<uint16_t>(0xD000u | row);
    for (int l = 0; l < kLanes; l++) {
        fill.off[static_cast<size_t>(l)] = static_cast<uint32_t>(l) * 4u;
    }
    for (int w = 0; w < kLineWords; w++) {
        fill.payload[static_cast<size_t>(w)] =
            key ^ (static_cast<uint32_t>(w) * 0x01020304u) ^ 0xF00D0000u;
    }
    run_and_check(u, fill, label);
}

}  // namespace

TEST_CASE("L1DataArray: a phase spanning all four quarters costs four beats "
          "and the operation regrants at grant + 7",
          "[rtl][l1_data_array][walk]") {
    Unit u;
    seed_line(u, 70u, 0x11223344u, "wide-phase gather: install 70");

    // Phase 0 steps the quarter on every lane; phases 1..3 each stay inside
    // one. N = 4 + 1 + 1 + 1. run_and_check holds the whole schedule to that
    // number: no result before grant + 7 + 3, the port busy through grant + 6
    // and free from grant + 7, and every one of the seven beats' side channels
    // in its own window. A DUT that charged the floor would regrant three
    // cycles early and publish three cycles early; one that charged the
    // ceiling would do both nine cycles late.
    const Op rd = word_op(kOpGather, 70u, 0xFFFFFFFFu, one_wide_phase_words(),
                          0x0777u);
    expect_beats(rd, 7, "one wide phase");
    run_and_check(u, rd, "gather with one four-quarter phase");

    // WHY the extraction above is a real check: the eight lanes of phase 0 are
    // spread over FOUR beats here, so every one of the run's beats writes a
    // different subset of the phase's result slots and a result rank enabled
    // per PHASE rather than per SERVED LANE would leave six of the eight slots
    // holding the last beat's extraction. run_and_check compared all 32 lanes
    // against the reference, which is where that fails. The partition itself —
    // every lane served, none served twice — is asserted here so a mirror that
    // had stopped covering the lanes could not quietly weaken that comparison.
    const l1walk::Walk w = walk_of(rd);
    if (kBanked) {
        uint32_t covered = 0;
        for (int i = 0; i < w.n; i++) covered |= w[i].served;
        L1_CHECK(covered == 0xFFFFFFFFu,
                 "the walk left lanes unserved: " << covered);
        for (int i = 0; i < w.n; i++) {
            for (int j = i + 1; j < w.n; j++) {
                L1_CHECK((w[i].served & w[j].served) == 0u,
                         "beats " << i << " and " << j << " both serve a lane, "
                                  "so one result slot is written twice");
            }
        }
    }
}

TEST_CASE("L1DataArray: the sixteen-beat ceiling walks every quarter of every "
          "phase, tapping one quarter per beat",
          "[rtl][l1_data_array][walk][scatter]") {
    Unit u;
    seed_line(u, 71u, 0x55667788u, "ceiling store: install 71");

    // Every phase touches all four quarters, so the walk is 4 * 4 = 16 beats —
    // the ceiling. The layout is byte-disjoint (all 32 words distinct at word
    // size), so §5.2 leaves nothing undefined and every beat's tap is compared
    // EXACTLY: run_and_check checks all sixteen beats' enables and data
    // against the beat's own served lanes, which under the banked walk means
    // each tap carries exactly one quarter's worth of enables and nothing
    // outside it.
    const Op st = word_op(kOpScatter, 71u, 0xFFFFFFFFu,
                          every_phase_wide_words(), 0x1616u);
    expect_beats(st, 16, "the ceiling store");
    run_and_check(u, st, "sixteen-beat store");
    check_line(u, 71u, "sixteen-beat store readback");
    L1_CHECK(u.ref.undef_bytes == 0u,
             "the ceiling layout produced " << u.ref.undef_bytes
                 << " undefined bytes, so it was not byte-disjoint and its tap "
                    "data comparisons were masked");

    if (kBanked) {
        // The per-beat quarter confinement, stated on the walk the DUT was
        // held to: every beat's served lanes lie in ONE quarter, and the
        // sixteen beats visit the phases in ascending order and the quarters
        // in ascending order within each — the normative walk order, which is
        // what fixes the cross-beat overwrite order at the external face.
        const l1walk::Walk w = walk_of(st);
        int prev_phase = -1;
        int prev_quarter = -1;
        for (int i = 0; i < w.n; i++) {
            const int phase = w[i].phase;
            const int quarter = w[i].quarter;
            L1_CHECK(phase >= prev_phase,
                     "beat " << i << " went back to phase " << phase);
            L1_CHECK(phase != prev_phase || quarter > prev_quarter,
                     "beat " << i << " revisited quarter " << quarter
                             << " of phase " << phase << " out of order");
            for (int l = 0; l < kLanes; l++) {
                if (((w[i].served >> l) & 1u) == 0u) continue;
                L1_CHECK(l1walk::lane_quarter(st.off[static_cast<size_t>(l)]) ==
                             quarter,
                         "beat " << i << " serves lane " << l
                                 << ", which is not in quarter " << quarter);
            }
            prev_phase = phase;
            prev_quarter = quarter;
        }
    }
}

TEST_CASE("L1DataArray: a one-lane operation costs the same four beats as a "
          "densely packed warp",
          "[rtl][l1_data_array][walk]") {
    Unit u;
    seed_line(u, 72u, 0x99AABBCCu, "floor: install 72");

    // THE FLOOR HAS NO EARLY EXIT. One active lane leaves three phases empty
    // and the fourth holding a single quarter, and the walk still pays one
    // beat per phase — exactly what a full-mask packed warp pays. That is the
    // property that makes a one-lane secondary drain cost the same as a hit,
    // and a DUT that shortened an empty phase would publish this result three
    // cycles early.
    const WordMap packed = packed_words();
    const Op lone = word_op(kOpGather, 72u, 1u << 21, packed, 0x0001u);
    expect_beats(lone, kBeats, "the one-lane gather");
    run_and_check(u, lone, "one-lane gather");

    const Op dense = word_op(kOpGather, 72u, 0xFFFFFFFFu, packed, 0xFFFEu);
    expect_beats(dense, kBeats, "the packed gather");
    L1_CHECK(beats_of(lone) == beats_of(dense),
             "a one-lane gather walked " << beats_of(lone)
                 << " beats and a full-mask packed one " << beats_of(dense)
                 << ": the walk has no population dependence");
    run_and_check(u, dense, "densely packed gather");
}

TEST_CASE("L1DataArray: back-to-back operations of DIFFERENT walk lengths "
          "regrant on the retiring one's own N",
          "[rtl][l1_data_array][walk][timing]") {
    Unit u;
    seed_line(u, 73u, 0x0F1E2D3Cu, "mixed cadence: install 73");
    seed_line(u, 74u, 0x4B5A6978u, "mixed cadence: install 74");

    // The cadence claim is PER OPERATION, so the interesting stream is one
    // whose links disagree: a seven-beat leader regrants at grant + 7 and a
    // sixteen-beat successor then holds the port for its own sixteen. A port
    // that paced on a fixed count would grant the successor at the wrong cycle
    // in one direction or the other, and overlap_pair pins the grant to an
    // equality rather than a bound.
    const Op a = word_op(kOpGather, 73u, 0xFFFFFFFFu, one_wide_phase_words(),
                         0x0707u);
    const Op b = word_op(kOpGather, 74u, 0xFFFFFFFFu, every_phase_wide_words(),
                         0x1010u);
    expect_beats(a, 7, "the mixed-cadence leader");
    expect_beats(b, 16, "the mixed-cadence successor");
    if (kBanked) {
        L1_CHECK(beats_of(a) != beats_of(b),
                 "the pair must walk different lengths or the case says "
                 "nothing a fixed cadence would not satisfy");
    }
    overlap_pair(u, a, b, "seven-beat leader under a sixteen-beat successor");

    // The mirror, so neither ordering is the one that happens to work.
    const Op c = word_op(kOpGather, 74u, 0xFFFFFFFFu, every_phase_wide_words(),
                         0x2020u);
    const Op d = word_op(kOpGather, 73u, 0xFFFFFFFFu, two_quarter_phase_words(),
                         0x0808u);
    expect_beats(c, 16, "the mirror leader");
    expect_beats(d, 8, "the mirror successor");
    overlap_pair(u, c, d, "sixteen-beat leader under an eight-beat successor");
}

TEST_CASE("L1DataArray: a same-row reader behind an eight-beat writer waits "
          "that writer's own N + 3 cycles",
          "[rtl][l1_data_array][walk][timing]") {
    Unit u;
    seed_line(u, 75u, 0x13571357u, "long-writer turnaround: install 75");

    // The turnaround window is stage occupancy, not a count, so it must
    // self-extend over a longer walk: an eight-beat store's writes are
    // outstanding from its grant through grant + 10, and the same-row reader
    // behind it is granted at grant + 11 and not before. Stated as an
    // EQUALITY, with the reader granted and CONSUMED, so the ordering claim is
    // carried by the data too — the read must see every one of the store's
    // eight composed beats.
    const Op st = word_op(kOpScatter, 75u, 0xFFFFFFFFu,
                          two_quarter_phase_words(), 0x8888u);
    expect_beats(st, 8, "the long writer");
    u.ref.apply(st);

    std::vector<Sched> sched;
    const int64_t g = u.grant(st);
    sched.push_back({g, &st});
    const int64_t n = sched[0].n();

    Op rd = word_op(kOpGather, 75u, 0xFFFFFFFFu, packed_words(), 0x7575u);
    const auto want = u.ref.apply(rd);

    for (int64_t t = g + 1; t < g + turnaround_of(n); t++) {
        u.present_op(rd);
        u.present();
        L1_CHECK(u.stall(),
                 "cycle " << t << ": a same-row reader was granted behind an "
                             "eight-beat writer whose writes were still "
                             "outstanding (its window runs to grant + "
                          << (n + 2) << ")");
        check_port(u, sched, t, "long-writer turnaround");
        u.advance();
    }
    u.present_op(rd);
    u.present();
    L1_CHECK(!u.stall(),
             "the same-row reader was still refused at the writer's grant + N "
             "+ 3, after its last array write had been accepted");
    const int64_t gr = u.cycle;
    L1_CHECK(gr == g + turnaround_of(n),
             "the reader landed at cycle " << gr << ", expected "
                                           << (g + turnaround_of(n)));
    check_port(u, sched, gr, "long-writer turnaround (grant cycle)");
    u.advance();
    // The reader joins the schedule: its own writeback beats are due from
    // gr + 4 on, and the drain below holds it to that window.
    sched.push_back({gr, &rd});
    idle_until(u, gr + latency_of(beats_of(rd)), sched,
               "long-writer turnaround drain");
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "the post-turnaround reader produced no result");
    check_result(u, rd, want, "reader behind an eight-beat writer");
    u.advance();
    check_line(u, 75u, "row 75 after the eight-beat store");
}

TEST_CASE("L1DataArray: an empty phase still taps, with every byte enable "
          "clear and nothing disturbed",
          "[rtl][l1_data_array][walk][scatter]") {
    Unit u;
    seed_line(u, 76u, 0x2468ACE0u, "empty beat: install 76");

    // Phase 1 has no active lane at all and phase 0 spans two quarters, so the
    // walk is 2 + 1 + 1 + 1 = 5 beats and beat 2 is the empty phase's. It
    // still costs its beat, it still taps, and its tap carries NOTHING: every
    // enable clear, which is what keeps the consumer's accumulation a plain
    // byte-enable-qualified merge with no per-beat population term.
    WordMap word{};
    for (int l = 0; l < kLanes; l++) {
        // Phase 0's eight lanes take two quarters, four words each; the
        // inactive phase's lanes take the words phase 0 left over in those
        // same quarters, so nothing about the layout is special about them.
        if (l < 4) {
            word[static_cast<size_t>(l)] = l;
        } else if (l < 8) {
            word[static_cast<size_t>(l)] = 8 + (l - 4);
        } else if (l < 12) {
            word[static_cast<size_t>(l)] = 4 + (l - 8);
        } else if (l < 16) {
            word[static_cast<size_t>(l)] = 12 + (l - 12);
        } else {
            word[static_cast<size_t>(l)] = l;
        }
    }
    // Lanes 8..15 inactive: at the four-phase shapes that is exactly phase 1,
    // and it is the whole of what makes a beat empty.
    const Op st = word_op(kOpScatter, 76u, 0xFFFF00FFu, word, 0x0E0Eu);
    expect_beats(st, 5, "the empty-phase store");

    const l1walk::Walk w = walk_of(st);
    int empty = -1;
    for (int i = 0; i < w.n; i++) {
        if (w[i].served == 0u) {
            L1_CHECK(empty < 0,
                     "the layout produced more than one empty beat, so the "
                     "case does not isolate the one it names");
            empty = i;
        }
    }
    // A single phase of LANES lanes has no second phase to leave empty, so the
    // degenerate shape carries the store's other checks and not this one.
    if (kBeats >= 2) {
        L1_CHECK(empty >= 0, "the layout produced no empty beat at all");
    }

    const Line before = read_line(u, 76u, "empty beat: before");
    u.ref.apply(st);
    std::vector<Sched> sched;
    const int64_t g = u.grant(st);
    sched.push_back({g, &st});
    const int64_t n = sched[0].n();
    for (int64_t t = g + 1; t < g + latency_of(n); t++) {
        u.idle_inputs();
        u.present();
        check_port(u, sched, t, "empty-phase store");
        if (empty >= 0 && t == g + kTapFirst + empty) {
            // The empty beat, read straight off the pins rather than through
            // the record comparison: the pulse is present, the end marker is
            // not, and not one byte is enabled.
            L1_CHECK(u.tap_valid(),
                     "the empty phase's beat published no tap at all, so a "
                     "consumer counting taps would lose the run's alignment");
            L1_CHECK(!u.tap_last(),
                     "the empty phase's beat was marked as the run's last");
            const ByteLine be = u.tap_be_bits();
            int set = -1;
            for (int i = 0; i < kLineBytes; i++) {
                if (be[static_cast<size_t>(i)] != 0u) {
                    set = i;
                    break;
                }
            }
            L1_CHECK(set < 0,
                     "the empty phase's tap enabled byte " << set
                         << ", so it would write a byte no lane named");
        }
        u.advance();
    }
    u.idle_inputs();
    u.present();
    L1_CHECK(u.out_valid(), "the empty-phase store never completed");
    check_port(u, sched, g + latency_of(n), "empty-phase store (result cycle)");
    u.advance();

    // The line: exactly the active lanes' bytes and nothing else. The empty
    // beat wrote nothing, so every byte its phase's INACTIVE lanes name must
    // still hold what the install left there.
    check_line(u, 76u, "empty-phase store readback");
    const Line after = read_line(u, 76u, "empty beat: after");
    for (int l = kBeatLanes; l < 2 * kBeatLanes && l < kLanes; l++) {
        if (((st.mask >> l) & 1u) != 0u) continue;
        const int wi = word[static_cast<size_t>(l)];
        bool named_by_active = false;
        for (int m = 0; m < kLanes; m++) {
            if (((st.mask >> m) & 1u) == 0u) continue;
            if (word[static_cast<size_t>(m)] == wi) named_by_active = true;
        }
        if (named_by_active) continue;
        L1_CHECK(after[static_cast<size_t>(wi)] ==
                     before[static_cast<size_t>(wi)],
                 "word " << wi << ", named only by an INACTIVE lane of the "
                            "empty phase, changed from "
                         << before[static_cast<size_t>(wi)] << " to "
                         << after[static_cast<size_t>(wi)]);
    }
}
