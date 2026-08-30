// tb_sfu_unit — smoke TB for the piecewise-linear special-function unit and
// its local dispatch controller (rtl/core/sfu_unit.sv), the mechanical
// per-new-module gate while the unit's settle-first exploration window is
// OPEN (rtl/CLAUDE.md § Test-authoring timing). The full ladder (directed L1
// scenario suites, SVA, L2 replay, L3 lockstep against the sim's SFU model)
// is owed at settle and is deliberately NOT attempted here.
//
// Every reference is hand-derived from the spec, never from the DUT and never
// by running the simulator:
//   - §2.3/§2.3.1 the PWL datapath (PRE range reduction, the segment entry
//     base[15:0] | slope[31:16], the fixed interpolation
//     y = ((base << 16) + slope*f16 + 2^15) >> 16, the POST denormalizations
//     and the symmetry folds), §2.3.2's locked saturation constants
//     (EXP2NEG(0) = 65535, RECIP(1) = RSQRT(1) = 0x7fff8000,
//     SIN(1/4 turn) = +16384) and the fixed CLZ-family fraction width 12,
//     §2.3.3's image/descriptor layout;
//   - §2.3 TLOOKUP's rd <- table[rs1 + sext(imm12)];
//   - the §4.6 group-drain schedule and §4.7 buffer / freeze / x0 rules, at
//     this unit's registered ledger shape (D1-D3: eight lane stages, per-warp
//     occupancy GROUPS + 8, issue->writeback offset GROUPS + 10, so the fx
//     face presents GROUPS + 8 cycles after the dispatch face cycle);
//   - ledger D4: an out-of-range table read WRAPS to the low table-address
//     bits (the sim and §2.3.3 still describe a zero fill; the wrap is the
//     registered divergence and is what this TB requires).
//
// Every expected value below is a literal derived by hand in the comment
// beside it, over a tiny image built here (four-segment regions with
// round-number base/slope pairs), so the arithmetic is checkable by eye. The
// interpolation reduces to interp = base + floor((slope*f16 + 2^15) / 2^16),
// and the regions are chosen so slope*f16 / 2^16 is an exact integer wherever
// that keeps a case readable.
//
// The schedule reference is parameterized: SFU_TB_NUM_LANES must match the
// NUM_LANES the DUT was verilated with, and every timing constant derives
// from it, so the same source is the gate at both the 2- and 4-lane shapes.
// Interesting operand values are spread over all 32 lanes, which spans every
// lane group at either shape.
//
// Hazards guarded as counterfactuals:
//   - a unit that read the dispatch face during the drain instead of its
//     capture rank would evaluate a later op's lanes for every group above 0;
//   - per-op constants derived per group rather than once at the face would
//     take a following op's descriptor mid-drain (the back-to-back scenario
//     issues two DIFFERENT families at the minimum legal spacing);
//   - a table RAM whose internal read advance is not gated by the freeze
//     would let the next group's entry overwrite a frozen consumer's data
//     (the freeze scenario stalls squarely inside the address/data window);
//   - the §4.7 stall is REGISTERED — wb_stall_q high means the edge ending
//     this cycle is frozen, so the freeze lands one edge AFTER the collision
//     that computed it. A unit carrying only the result rank would therefore
//     lose a preempted result outright (the edge out of the present cycle is
//     still unfrozen and overwrites it); a skid rank whose valid bit copied
//     under the result rank's valid rather than unconditionally would
//     re-present an entry
//     the arbiter already consumed; a skid captured on frozen edges too
//     would walk the held entry a rank per frozen cycle and drop it;
//   - a POST that rounded the left-shift arms, or a NORM_PACK that added
//     where §2.3.1 packs, or a symmetry fold applied to the WRAP family that
//     carries its own half-wave sign, would each miss exactly one arm;
//   - a CLZ funnel that took the leading-one index from the wrong end, or a
//     CLZ_NORM_EVEN half-index that ignored the exponent parity, would fail
//     the odd/even pair;
//   - a clamp compare written strictly-greater instead of at-or-above would
//     mis-handle the exact domain boundary;
//   - an x0-destined op that raised the face would collide with a
//     bitmap-scheduled writeback;
//   - a result rank written from the active mask rather than unconditionally
//     would drop the masked-off lanes the §4.7 client must still carry.
#include "catch.hpp"

#include "Vsfu_unit.h"
#include "verilated.h"

#include "dispatch_tb_common.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

using dispatch_tb::Bundle;
using dispatch_tb::LaneVec;
using dispatch_tb::Unit;

constexpr int kLanes = dispatch_tb::kLanes;

// ---------------------------------------------------------------------------
// Schedule reference (§4.6/§4.7 at the unit's D1-D3 ledger shape)
// ---------------------------------------------------------------------------
#ifndef SFU_TB_NUM_LANES
#define SFU_TB_NUM_LANES 2
#endif

constexpr int kNumLanes = SFU_TB_NUM_LANES;
constexpr int kGroups = kLanes / kNumLanes;
constexpr int kStages = 8;                       // ledger D1-D3 lane depth
// The dispatch face stands during cycle F; group g enters the lane pipe
// during F+1+g and lands at the end of F+8+g, so the last group lands at the
// end of F+GROUPS+7 and fx_* stands during F+GROUPS+8. In tick terms: a
// value standing during cycle F+n is readable after n ticks past the face
// tick.
constexpr int kFaceToPresent = kGroups + kStages;
// The §4.3 unit-busy countdown spaces SFU accepts by the full occupancy.
constexpr int kMinSpacing = kGroups + kStages;

// §4.5 SFU op encoding: op[0] the variant, op[4:1] the function id.
constexpr uint32_t kVariantTlookup = 0;
constexpr uint32_t kVariantSfu = 1;

uint32_t sfu_op(uint32_t variant, uint32_t fid) { return variant | (fid << 1); }

uint32_t tb_seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : 0x5FA0u;
}

// ---------------------------------------------------------------------------
// The hand-built test image (§2.3.3 word layout)
// ---------------------------------------------------------------------------
// Words [0..63] are raw pattern words for the TLOOKUP / RAW-descriptor reads;
// each PWL family owns a four-segment region above them. Nothing here is the
// production image: the pairs are round numbers so every interpolation below
// is one multiply and one shift done by hand.
constexpr uint32_t kRawWords = 64;
constexpr uint32_t kExpBase = 64;     // EXP_SPLIT segments
constexpr uint32_t kClzBase = 72;     // CLZ_NORM segments (SHR_E / ADD_E)
constexpr uint32_t kPackBase = 76;    // CLZ_NORM segments for NORM_PACK
constexpr uint32_t kEvenBase = 80;    // CLZ_NORM_EVEN segments
constexpr uint32_t kClampBase = 88;   // CLAMP segments (GLU / COMPL / ODD)
constexpr uint32_t kWrapBase = 96;    // WRAP segments
constexpr uint32_t kRawDescBase = 32; // TABLE_BASE of the RAW descriptor

// Function-id assignment for this image.
constexpr uint32_t kFidUnconf = 0;   // never loaded: the all-zero descriptor
constexpr uint32_t kFidExp = 1;
constexpr uint32_t kFidRecip = 2;
constexpr uint32_t kFidRsqrt = 3;
constexpr uint32_t kFidGlu = 4;
constexpr uint32_t kFidRawDesc = 5;
constexpr uint32_t kFidCompl = 6;
constexpr uint32_t kFidOdd = 7;
constexpr uint32_t kFidLog = 8;
constexpr uint32_t kFidSin = 9;
constexpr uint32_t kFidCos = 10;
constexpr uint32_t kFidPack = 11;

// §2.3.3 PRE / SYM / POST codes.
constexpr uint32_t kPreRaw = 0;
constexpr uint32_t kPreClamp = 1;
constexpr uint32_t kPreExp = 2;
constexpr uint32_t kPreClzNorm = 3;
constexpr uint32_t kPreClzEven = 4;
constexpr uint32_t kPreWrap = 5;
constexpr uint32_t kSymNone = 0;
constexpr uint32_t kSymOdd = 1;
constexpr uint32_t kSymGlu = 2;
constexpr uint32_t kSymCompl = 3;
constexpr uint32_t kPostNone = 0;
constexpr uint32_t kPostShrI = 1;
constexpr uint32_t kPostShrE = 2;
constexpr uint32_t kPostShrEHalf = 3;
constexpr uint32_t kPostAddE = 4;
constexpr uint32_t kPostNormPack = 5;

uint32_t raw_pat(uint32_t word) { return 0xA5A50000u | (word * 257u); }

// §2.3.3 segment entry: entry = base[15:0] | slope[31:16].
uint32_t seg_entry(int32_t base, int32_t slope) {
    return (static_cast<uint32_t>(base) & 0xFFFFu)
         | ((static_cast<uint32_t>(slope) & 0xFFFFu) << 16);
}

// §2.3.3 descriptor bit fields.
uint32_t desc_word(uint32_t pre, uint32_t sym, uint32_t post, uint32_t ovf,
                   uint32_t f_in, uint32_t log2segs, uint32_t table_base,
                   uint32_t base_unsigned, uint32_t aux) {
    return pre | (sym << 4) | (post << 6) | (ovf << 9) | (f_in << 10)
         | (log2segs << 14) | (table_base << 18) | (base_unsigned << 28)
         | (aux << 29);
}

struct ImageWord {
    uint32_t addr;   // load-face address: < 1024 table word, >= 1024 descriptor
    uint32_t data;
};

std::vector<ImageWord> build_image() {
    std::vector<ImageWord> image;

    // Raw pattern region, addressed by TLOOKUP and by the RAW descriptors.
    for (uint32_t w = 0; w < kRawWords; w++) {
        image.push_back({w, raw_pat(w)});
    }

    // EXP_SPLIT region: F_IN = 4, LOG2SEGS = 2 => fw = 2, f16 = f << 14, so
    // interp = base + slope*f/4 exactly. Bases run down from the §2.3.2
    // mantissa cap so segment 0 reproduces the locked EXP2NEG(0) = 65535.
    image.push_back({kExpBase + 0, seg_entry(65535, -16384)});
    image.push_back({kExpBase + 1, seg_entry(49152, -12288)});
    image.push_back({kExpBase + 2, seg_entry(36864, -8192)});
    image.push_back({kExpBase + 3, seg_entry(28672, -6144)});

    // CLZ_NORM region: LOG2SEGS = 2, the §2.3.2 fixed fw = 12, f16 = f << 4,
    // so interp = base + round(slope*f/4096). Segment 0's base is the
    // mantissa cap, which is what makes RECIP(1) the locked 0x7fff8000.
    image.push_back({kClzBase + 0, seg_entry(65535, -16384)});
    image.push_back({kClzBase + 1, seg_entry(43690, -8192)});
    image.push_back({kClzBase + 2, seg_entry(32768, -4096)});
    image.push_back({kClzBase + 3, seg_entry(26214, -2048)});

    // NORM_PACK region: a RISING slope off the cap so the interpolant carries
    // a bit above the 16-bit mantissa field. §2.3.1 packs the exponent with
    // an OR, so that bit must survive rather than carry into the exponent.
    for (uint32_t s = 0; s < 4; s++) {
        image.push_back({kPackBase + s, seg_entry(65535, 16384)});
    }

    // CLZ_NORM_EVEN region: LOG2SEGS = 2 => two per-octave halves of two
    // segments each ([1,2) in words 0..1, [2,4) in words 2..3), fw = 12.
    image.push_back({kEvenBase + 0, seg_entry(65535, -8192)});
    image.push_back({kEvenBase + 1, seg_entry(61440, -4096)});
    image.push_back({kEvenBase + 2, seg_entry(46341, -4096)});
    image.push_back({kEvenBase + 3, seg_entry(43691, -2048)});

    // CLAMP region: F_IN = 3, AUX = 3 (domain bound 8 => 64 lsbs),
    // LOG2SEGS = 2 => fw = 4, f16 = f << 12, so interp = base + slope*f/16.
    // Segment 0's base is NEGATIVE: BASE_UNSIGNED is 0 for this family, so
    // the entry must sign-extend as an int16 (§2.3.1).
    image.push_back({kClampBase + 0, seg_entry(-1024, 8192)});
    image.push_back({kClampBase + 1, seg_entry(8192, 4096)});
    image.push_back({kClampBase + 2, seg_entry(12288, 2048)});
    image.push_back({kClampBase + 3, seg_entry(14336, 1024)});

    // WRAP region: LOG2SEGS = 2 => fw = 14 - 2 = 12, f16 = f << 4, so
    // interp = base + round(slope*f/4096) over the folded quarter phase.
    image.push_back({kWrapBase + 0, seg_entry(0, 4096)});
    image.push_back({kWrapBase + 1, seg_entry(4096, 4096)});
    image.push_back({kWrapBase + 2, seg_entry(8192, 2048)});
    image.push_back({kWrapBase + 3, seg_entry(12288, 1024)});

    // Descriptors (image words >= 1024, §2.3.3). Function id 0 is left
    // UNLOADED so its reset-zero descriptor exercises the RAW default.
    const uint32_t d = 1024;
    image.push_back({d + kFidExp,
                     desc_word(kPreExp, kSymNone, kPostShrI, 0, 4, 2,
                               kExpBase, 1, 0)});
    image.push_back({d + kFidRecip,
                     desc_word(kPreClzNorm, kSymNone, kPostShrE, 0, 0, 2,
                               kClzBase, 1, 0)});
    image.push_back({d + kFidRsqrt,
                     desc_word(kPreClzEven, kSymNone, kPostShrEHalf, 0, 0, 2,
                               kEvenBase, 1, 0)});
    image.push_back({d + kFidGlu,
                     desc_word(kPreClamp, kSymGlu, kPostNone, 1, 3, 2,
                               kClampBase, 0, 3)});
    image.push_back({d + kFidRawDesc,
                     desc_word(kPreRaw, kSymNone, kPostNone, 0, 0, 0,
                               kRawDescBase, 0, 0)});
    image.push_back({d + kFidCompl,
                     desc_word(kPreClamp, kSymCompl, kPostNone, 0, 3, 2,
                               kClampBase, 0, 3)});
    image.push_back({d + kFidOdd,
                     desc_word(kPreClamp, kSymOdd, kPostNone, 0, 3, 2,
                               kClampBase, 0, 3)});
    image.push_back({d + kFidLog,
                     desc_word(kPreClzNorm, kSymNone, kPostAddE, 0, 0, 2,
                               kClzBase, 1, 0)});
    // SIN/COS carry SYM = ODD in the §2.3.2 locked set, but §2.3.1's WRAP
    // path owns its own half-wave sign — the fold must not apply twice.
    image.push_back({d + kFidSin,
                     desc_word(kPreWrap, kSymOdd, kPostNone, 0, 0, 2,
                               kWrapBase, 0, 0)});
    image.push_back({d + kFidCos,
                     desc_word(kPreWrap, kSymOdd, kPostNone, 0, 0, 2,
                               kWrapBase, 0, 1)});
    image.push_back({d + kFidPack,
                     desc_word(kPreClzNorm, kSymNone, kPostNormPack, 0, 0, 2,
                               kPackBase, 1, 0)});
    return image;
}

// ---------------------------------------------------------------------------
// Drive helpers
// ---------------------------------------------------------------------------
// ONE PIN, TWO RANKS. The unit does the §4.7 selection itself: `fx_*` is the
// SELECTED face — the skid rank on a cycle whose wb_stall_q is high, the
// result rank on a cycle whose wb_stall_q is low — so it is combinational on
// wb_stall_q, and every read below is taken with this cycle's freeze already
// driven and evaluated. What stands on this pin is what the arbiter can take.
//
// FaceGuard reconstructs both ranks from that one pin and checks, on every
// cycle of every case below, the two things the ranks owe:
//
//   - the unit header's CADENCE claim: at the GROUPS + 8 accept spacing this
//     unit's §4.3 countdown enforces, a second completion cannot mature while
//     a preempted one is still held, so the two ranks are never valid
//     together here. On an unfrozen cycle the face IS the result rank and the
//     modelled skid is what the previous unfrozen edge captured, so "both
//     valid" is directly checkable there. It is a property of the occupancy,
//     not a writeback-contract invariant (the arbiter tolerates a stale skid
//     beside a fresh result), which is why the check lives in the TB and
//     carries no in-module assertion. A violation would put two entries
//     behind a pin that presents exactly one, and the loser would vanish.
//
//   - SKID FIDELITY: on a frozen cycle the face IS the skid, so it must
//     carry, byte for byte, the entry the last unfrozen cycle presented on
//     the result rank. A skid that captured its SUCCESSOR, one that captured
//     on frozen edges too, or an inverted select all show up here as the
//     wrong entry (or none) on the first frozen cycle.
class FaceGuard {
  public:
    void reset() { skid_valid_ = false; }

    // Called pre-edge, with the cycle's inputs driven and settled.
    void observe(const Vsfu_unit& dut) {
        const bool face_v = dut.fx_valid != 0;
        if (dut.wb_stall_q != 0) {
            if (face_v != skid_valid_) {
                FAIL("frozen cycle: the face is the skid rank, and its valid "
                     "does not match the entry the last unfrozen cycle "
                     "presented");
            }
            if (face_v && !same(dut)) {
                FAIL("frozen cycle: the skid carries a different entry than "
                     "the one the result rank presented before the freeze");
            }
            return;  // a frozen edge moves neither rank
        }
        if (face_v && skid_valid_) {
            FAIL("both writeback ranks valid: a completion matured while a "
                 "preempted one was still held");
        }
        skid_valid_ = face_v;
        if (face_v) capture(dut);
    }

  private:
    void capture(const Vsfu_unit& dut) {
        warp_ = dut.fx_warp;
        dest_ = dut.fx_dest;
        mask_ = dut.fx_mask;
        data_ = dispatch_tb::get_wide(dut.fx_data);
    }
    bool same(const Vsfu_unit& dut) const {
        return dut.fx_warp == warp_ && dut.fx_dest == dest_ &&
               dut.fx_mask == mask_ &&
               dispatch_tb::get_wide(dut.fx_data) == data_;
    }

    bool skid_valid_ = false;
    uint32_t warp_ = 0;
    uint32_t dest_ = 0;
    uint32_t mask_ = 0;
    LaneVec data_{};
};

FaceGuard g_face_guard;

void tick(Vsfu_unit& dut) {
    dut.clk = 0;
    dut.eval();
    if (dut.rst_n != 0) g_face_guard.observe(dut);
    dut.clk = 1;
    dut.eval();
}

// Drives the registered freeze for the cycle about to be presented and
// settles the face, which is combinational on it.
void stall(Vsfu_unit& dut, bool frozen) {
    dut.wb_stall_q = frozen ? 1 : 0;
    dut.wb_stall_skid_q = frozen ? 0xF : 0;   // every replica carries the one stall
    dut.eval();
}

void reset(Vsfu_unit& dut) {
    dut.rst_n = 0;
    dut.dp_valid_q = 0;
    dut.wb_stall_q = 0;
    dut.wb_stall_skid_q = 0;
    dut.tl_wen = 0;
    dut.tl_addr = 0;
    dut.tl_data = 0;
    for (int i = 0; i < dispatch_tb::kBundleWords; i++) dut.dp_bundle_q[i] = 0;
    for (int i = 0; i < kLanes; i++) {
        dut.dp_rs1_q[i] = 0;
        dut.dp_rs2_q[i] = 0;
    }
    g_face_guard.reset();
    tick(dut);
    tick(dut);
    dut.rst_n = 1;
}

// The PROVISIONAL load face: one word per cycle, unit idle (the header's
// input contract). The fx face must stay quiet for the whole load.
void load_image(Vsfu_unit& dut) {
    const std::vector<ImageWord> image = build_image();
    for (const ImageWord& w : image) {
        dut.tl_wen = 1;
        dut.tl_addr = w.addr;
        dut.tl_data = w.data;
        tick(dut);
        REQUIRE(dut.fx_valid == 0);
    }
    dut.tl_wen = 0;
    dut.tl_addr = 0;
    dut.tl_data = 0;
    tick(dut);
    REQUIRE(dut.fx_valid == 0);
}

void bring_up(Vsfu_unit& dut) {
    reset(dut);
    load_image(dut);
}

void drive_dp(Vsfu_unit& dut, const Bundle& b, const LaneVec& rs1) {
    uint32_t words[dispatch_tb::kBundleWords];
    dispatch_tb::pack_bundle(b, words);
    for (int i = 0; i < dispatch_tb::kBundleWords; i++) {
        dut.dp_bundle_q[i] = words[i];
    }
    dispatch_tb::set_wide(dut.dp_rs1_q, rs1);
    dut.dp_valid_q = 1;
}

void idle_dp(Vsfu_unit& dut) { dut.dp_valid_q = 0; }

Bundle sfu_bundle(uint32_t variant, uint32_t fid, uint32_t imm, uint32_t warp,
                  uint32_t rd, uint32_t mask) {
    Bundle b;
    b.warp = warp;
    b.pc = 0x8000'0400u;
    b.unit = Unit::kSfu;
    b.op = sfu_op(variant, fid);
    b.has_rd = true;
    b.rd = rd;
    b.imm = imm;
    b.active_mask = mask;
    return b;
}

// A freeze burst: `len` frozen cycles standing in cycle face + `after`.
// wb_stall_q is a level meaning "the edge ending this cycle is frozen", so a
// burst of `len` inserts exactly `len` real cycles into the schedule.
struct Stall {
    int after;
    int len;
};

// Drives one op's face cycle and drains it, requiring fx_valid_q LOW on every
// intervening cycle and HIGH exactly at face + kFaceToPresent (an equality,
// not a lower bound), with every stalled cycle inserting exactly one more.
LaneVec run_op(Vsfu_unit& dut, const Bundle& b, const LaneVec& rs1,
               const std::vector<Stall>& stalls = {}) {
    drive_dp(dut, b, rs1);
    tick(dut);          // the edge ending the face cycle: now standing at F+1
    idle_dp(dut);
    for (int c = 2; c <= kFaceToPresent; c++) {
        for (const Stall& s : stalls) {
            if (s.after != c - 1) continue;
            // Frozen: the face is the skid rank. It may legitimately carry
            // the PREVIOUS op's held result (at the minimum accept spacing
            // the ops abut, so op k+1's face+1 is the cycle after op k
            // presented) -- what it may never do is change, because a frozen
            // edge moves neither rank. FaceGuard checks it against the
            // pre-freeze result rank; the constancy across the burst is
            // asserted here, and this op's own present is pinned to
            // face+kFaceToPresent by the equality below, counting only
            // unfrozen cycles.
            stall(dut, true);
            const uint32_t held_v = dut.fx_valid;
            const uint32_t held_w = dut.fx_warp;
            const uint32_t held_d = dut.fx_dest;
            for (int k = 0; k < s.len; k++) {
                INFO("frozen while standing at face+" << s.after);
                REQUIRE(dut.fx_valid == held_v);
                if (held_v != 0) {
                    REQUIRE(dut.fx_warp == held_w);
                    REQUIRE(dut.fx_dest == held_d);
                }
                tick(dut);
                REQUIRE(dut.fx_valid == held_v);
            }
            stall(dut, false);
        }
        tick(dut);
        INFO("cycle face+" << c);
        REQUIRE(dut.fx_valid == (c == kFaceToPresent ? 1 : 0));
    }
    REQUIRE(dut.fx_warp == b.warp);
    REQUIRE(dut.fx_dest == b.rd);
    REQUIRE(dut.fx_mask == b.active_mask);
    return dispatch_tb::get_wide(dut.fx_data);
}

void check_lanes(const LaneVec& got, const LaneVec& want) {
    for (int l = 0; l < kLanes; l++) {
        INFO("lane " << l << " (group " << (l / kNumLanes) << ")");
        REQUIRE(got.lane[l] == want.lane[l]);
    }
}

// One (input, expected) pair, expected hand-derived in the table's comments.
struct Case {
    uint32_t in;
    uint32_t out;
};

// Spreads the case list over all 32 lanes (lane l takes case (l + rot) % n),
// so every case lands in several distinct lane groups at either lane shape
// and no case can hide in group 0. Runs the op and checks every lane.
void run_family(Vsfu_unit& dut, uint32_t fid, const std::vector<Case>& cases,
                uint32_t warp, uint32_t rd, int rot = 0,
                const std::vector<Stall>& stalls = {}) {
    LaneVec rs1;
    LaneVec want;
    const int n = static_cast<int>(cases.size());
    for (int l = 0; l < kLanes; l++) {
        const Case& c = cases[static_cast<size_t>((l + rot) % n)];
        rs1.lane[l] = c.in;
        want.lane[l] = c.out;
    }
    // The ISA form carries the function id in imm12[3:0] (§2.3); the unit
    // reads it from op[4:1], and the immediate is dead for a PWL op.
    const Bundle b = sfu_bundle(kVariantSfu, fid, fid, warp, rd, 0xFFFF'FFFFu);
    const LaneVec got = run_op(dut, b, rs1, stalls);
    check_lanes(got, want);
}

// ---------------------------------------------------------------------------
// The reference case tables. Each expected value is derived in its comment
// from §2.3.1's datapath over the image above.
// ---------------------------------------------------------------------------

// EXP_SPLIT + SHR_I (the EXP2NEG shape). u = min(rs1, 65535); i = u >> 4 is
// the POST shift; frac = u & 15; k = frac >> 2; f = frac & 3;
// interp = base_k + slope_k*f/4; result = round-to-nearest(interp >> i).
const std::vector<Case>& exp_cases() {
    static const std::vector<Case> v = {
        // u=0: i=0, k=0, f=0 -> interp = 65535, no shift. The §2.3.2 locked
        // EXP2NEG(0) identity: the mantissa cap, not a wrapped 1.0.
        {0u, 65535u},
        // u=37=0b100101: i=2, frac=5, k=1, f=1 -> interp = 49152 - 3072
        // = 46080; (46080 + 2) >> 2 = 11520.
        {37u, 11520u},
        // u=30=0b11110: i=1, frac=14, k=3, f=2 -> interp = 28672 - 3072
        // = 25600; (25600 + 1) >> 1 = 12800.
        {30u, 12800u},
        // u=47=0b101111: i=2, frac=15, k=3, f=3 -> interp = 28672 - 4608
        // = 24064; (24064 + 2) >> 2 = 6016.
        {47u, 6016u},
        // u=256: i=16, k=0, f=0 -> interp = 65535; (65535 + 2^15) >> 16 = 1.
        // The round-to-nearest boundary §2.3.1 calls load-bearing.
        {256u, 1u},
        // u=272: i=17 -> (65535 + 2^16) >> 17 = 0. One integer step past the
        // boundary the result underflows to a TRUE zero (§2.3.1).
        {272u, 0u},
        // rs1 = 0x0001002F > 65535 clips to the u16 magnitude 65535, so
        // i = 4095: far past the underflow point -> 0.
        {0x0001'002Fu, 0u},
    };
    return v;
}

// CLZ_NORM + SHR_E (the RECIP shape). e = floor(log2 u); the mantissa below
// the leading one supplies k (top 2 bits) and f (next 12 bits);
// interp = base_k + round(slope_k*f/4096); sh = e - 15, and the result is
// round(interp >> sh) for sh >= 0 or interp << -sh for sh < 0.
const std::vector<Case>& recip_cases() {
    static const std::vector<Case> v = {
        // u=1: e=0, mantissa below the leading one is 0 -> k=0, f=0 ->
        // interp = 65535; sh = -15 -> 65535 << 15 = 0x7fff8000. The §2.3.2
        // locked RECIP(1).
        {1u, 0x7FFF'8000u},
        // u=0xA000: e=15, mbits = 0xA0000000, below = 0x20000000 ->
        // k = below >> 29 = 1, f = (below >> 17) & 0xFFF = 0 ->
        // interp = 43690; sh = 0 -> 43690.
        {0xA000u, 43690u},
        // u=0xB400: e=15, below = 0x34000000 -> k=1,
        // f = (0x34000000 >> 17) & 0xFFF = 0xA00 = 2560 ->
        // interp = 43690 - 8192*2560/4096 = 43690 - 5120 = 38570; sh = 0.
        {0xB400u, 38570u},
        // u=0xF000: e=15, below = 0x70000000 -> k = 3,
        // f = (0x70000000 >> 17) & 0xFFF = 0x800 = 2048 ->
        // interp = 26214 - 2048*2048/4096 = 26214 - 1024 = 25190; sh = 0.
        {0xF000u, 25190u},
        // u=3: e=1, mbits = 0xC0000000, below = 0x40000000 -> k=2, f=0 ->
        // interp = 32768; sh = -14 -> 32768 << 14 = 0x20000000.
        {3u, 0x2000'0000u},
        // u=0x00100000: e=20, below = 0 -> k=0, f=0 -> interp = 65535;
        // sh = 5 -> (65535 + 16) >> 5 = 2048.
        {0x0010'0000u, 2048u},
        // u=0xFFFFFFFF: e=31, below = 0x7FFFFFFF -> k=3, f=0xFFF=4095 ->
        // slope*f16 = -2048*65520 = -134184960; (-134184960 + 32768)/65536
        // = -2047 exactly -> interp = 26214 - 2047 = 24167; sh = 16 ->
        // (24167 + 32768) >> 16 = 0.
        {0xFFFF'FFFFu, 0u},
    };
    return v;
}

// CLZ_NORM + ADD_E (the LOG2 shape): result = (e << 16) + interp, over the
// same segments as recip_cases().
const std::vector<Case>& log_cases() {
    static const std::vector<Case> v = {
        // u=1: e=0, interp = 65535 -> 0 + 65535.
        {1u, 65535u},
        // u=3: e=1, interp = 32768 -> 65536 + 32768 = 98304.
        {3u, 98304u},
        // u=0xA000: e=15, interp = 43690 -> 983040 + 43690 = 1026730.
        {0xA000u, 1026730u},
        // u=0xB400: e=15, interp = 38570 -> 983040 + 38570 = 1021610.
        {0xB400u, 1021610u},
        // u=0xFFFFFFFF: e=31, interp = 24167 -> 2031616 + 24167 = 2055783.
        {0xFFFF'FFFFu, 2055783u},
    };
    return v;
}

// CLZ_NORM + NORM_PACK (the RECIP_NORM shape): result = (e << 16) | interp,
// over the rising-slope region, where interp exceeds 16 bits — an ADD would
// carry into the exponent field, the §2.3.1 pack must not.
const std::vector<Case>& pack_cases() {
    static const std::vector<Case> v = {
        // u=1: e=0, k=0, f=0 -> interp = 65535 -> 0 | 65535 = 65535.
        {1u, 65535u},
        // u=0x8800: e=15, mbits = 0x88000000, below = 0x08000000 -> k=0,
        // f = (below >> 17) & 0xFFF = 1024 -> interp = 65535 + 16384*1024/4096
        // = 65535 + 4096 = 69631 = 0x10FFF, one bit above the mantissa field;
        // 0xF0000 | 0x10FFF = 0xF0FFF. (The sum would be 0x100FFF: the pack
        // must NOT carry that bit into the exponent.)
        {0x8800u, 0x000F'0FFFu},
        // u=0x88000000: e=31, same mantissa -> interp = 69631 = 0x10FFF;
        // 0x1F0000 | 0x10FFF = 0x1F0FFF (the sum would be 0x200FFF).
        {0x8800'0000u, 0x001F'0FFFu},
    };
    return v;
}

// CLZ_NORM_EVEN + SHR_E_HALF (the RSQRT shape). The normalization shift is
// forced even, so the mantissa lands in [1,4): the half selected by the
// exponent parity picks the coarse ([2,4), segments 2..3) or fine ([1,2),
// segments 0..1) span, and POST shifts by exactly e/2. Every input is >= 1
// (§2.3.2's domain; rs1 == 0 is out of domain and deliberately absent).
const std::vector<Case>& rsqrt_cases() {
    static const std::vector<Case> v = {
        // u=1: e=0 (even), m4 = 2^30, t=0, fine half, off=0 -> k=0, f=0 ->
        // interp = 65535 -> 65535 << 15 = 0x7fff8000. The §2.3.2 locked
        // RSQRT(1), the same constant as RECIP(1).
        {1u, 0x7FFF'8000u},
        // u=2: e=1 (ODD), m4 = 2^31, t=0, coarse half, off=0 ->
        // k = 0 + 2 = 2, f = 0 -> interp = 46341 -> 46341 << 15 = 0x5A828000.
        {2u, 0x5A82'8000u},
        // u=0x5000: e=14 (even), shift 16 -> m4 = 0x50000000, t = 7, fine
        // half, off = 0x10000000 -> k = off >> 29 = 0,
        // f = (off >> 17) & 0xFFF = 2048 -> interp = 65535 - 8192*2048/4096
        // = 61439 -> 61439 << 8 = 0x00EFFF00.
        {0x5000u, 0x00EF'FF00u},
        // u=0x7000: e=14 (even), m4 = 0x70000000, t = 7, off = 0x30000000 ->
        // k = 1, f = 2048 -> interp = 61440 - 4096*2048/4096 = 59392 ->
        // 59392 << 8 = 0x00E80000.
        {0x7000u, 0x00E8'0000u},
        // u=0xA000: e=15 (ODD), shift 16 -> m4 = 0xA0000000, t = 7, coarse
        // half, off = 0x20000000 -> k = (off >> 30) + 2 = 2,
        // f = (off >> 18) & 0xFFF = 2048 -> interp = 46341 - 4096*2048/4096
        // = 44293 -> 44293 << 8 = 0x00AD0500.
        {0xA000u, 0x00AD'0500u},
    };
    return v;
}

// CLAMP + GLU with LINEAR overflow (the SiLU/GELU shape). x is signed;
// |x| clamps to the domain bound 64 lsbs; k = xc >> 4, f = xc & 15;
// interp = base_k + slope_k*f/16. Linear overflow substitutes the UNCLAMPED
// |x| for the interpolant (§2.3.1), and the fold subtracts |x| when x < 0.
const std::vector<Case>& glu_cases() {
    static const std::vector<Case> v = {
        // x=+20: in domain, k=1, f=4 -> interp = 8192 + 1024 = 9216.
        {20u, 9216u},
        // x=-20: same interpolant, fold -> 9216 - 20 = 9196.
        {0xFFFF'FFECu, 9196u},
        // x=0: k=0, f=0 -> interp = -1024 (the int16 base sign-extends).
        {0u, 0xFFFF'FC00u},
        // x=+63: the largest in-domain magnitude, k=3, f=15 ->
        // interp = 14336 + 960 = 15296.
        {63u, 15296u},
        // x=-63: 15296 - 63 = 15233.
        {0xFFFF'FFC1u, 15233u},
        // x=+64: the exact domain boundary IS an overflow (|x| >= bound) ->
        // linear substitution y = |x| = 64. A strictly-greater compare would
        // return the segment-3 interpolant 15296 here instead.
        {64u, 64u},
        // x=-64: substitution then fold -> 64 - 64 = 0.
        {0xFFFF'FFC0u, 0u},
        // x=+100: past the bound -> y = x (§2.3.1's correct limit).
        {100u, 100u},
        // x=-100: 100 - 100 = 0 (the other correct limit).
        {0xFFFF'FF9Cu, 0u},
    };
    return v;
}

// CLAMP + COMPL with FLAT overflow (the sigmoid shape): a negative input
// returns 2^15 - interp (§2.3.2's Q0.15 complement constant), and an
// out-of-domain magnitude holds the boundary segment's value.
const std::vector<Case>& compl_cases() {
    static const std::vector<Case> v = {
        // x=+20: k=1, f=4 -> 9216.
        {20u, 9216u},
        // x=-20: 32768 - 9216 = 23552.
        {0xFFFF'FFECu, 23552u},
        // x=+3: k=0, f=3 -> interp = -1024 + 1536 = 512.
        {3u, 512u},
        // x=-1: k=0, f=1 -> interp = -1024 + 512 = -512;
        // 32768 - (-512) = 33280.
        {0xFFFF'FFFFu, 33280u},
        // x=0: interp = -1024, no fold.
        {0u, 0xFFFF'FC00u},
        // x=+100: flat overflow holds xc = 63 -> 15296.
        {100u, 15296u},
        // x=-100: flat overflow then fold -> 32768 - 15296 = 17472.
        {0xFFFF'FF9Cu, 17472u},
    };
    return v;
}

// CLAMP + ODD with FLAT overflow (the tanh shape): a negative input negates
// the interpolant.
const std::vector<Case>& odd_cases() {
    static const std::vector<Case> v = {
        // x=+20 -> 9216.
        {20u, 9216u},
        // x=-20 -> -9216.
        {0xFFFF'FFECu, 0xFFFF'DC00u},
        // x=+3 -> 512.
        {3u, 512u},
        // x=-3 -> -512.
        {0xFFFF'FFFDu, 0xFFFF'FE00u},
        // x=0 -> interp = -1024, not negated (x is not negative).
        {0u, 0xFFFF'FC00u},
        // x=-100: flat overflow holds 15296, then negates -> -15296.
        {0xFFFF'FF9Cu, 0xFFFF'C440u},
        // x=INT32_MIN: |x| is its own two's complement and is far past the
        // bound -> flat 15296, negated -> -15296.
        {0x8000'0000u, 0xFFFF'C440u},
    };
    return v;
}

// WRAP with AUX = 0 (the SIN shape). p = rs1 & 0xFFFF (one turn);
// quad = p >> 14; r = p & 0x3FFF; the quarter-wave fold gives
// t = (quad odd) ? 2^14 - r : r; t == 2^14 saturates the output to exactly
// +16384 (§2.3.1/§2.3.2); k = t >> 12, f = t & 0xFFF;
// interp = base_k + round(slope_k*f/4096); quad >= 2 negates.
const std::vector<Case>& sin_cases() {
    static const std::vector<Case> v = {
        // rs1 = 0x4000 (a quarter turn): quad=1, r=0, t = 2^14 -> the locked
        // SIN(1/4 turn) = +16384, taken from saturation, not the table.
        {0x4000u, 16384u},
        // rs1 = 0x1000: quad=0, r = 4096, t = 4096 -> k=1, f=0 -> 4096.
        {0x1000u, 4096u},
        // rs1 = 0x2800: quad=0, t = 10240 -> k=2, f = 2048 ->
        // interp = 8192 + 2048*2048/4096 = 8192 + 1024 = 9216.
        {0x2800u, 9216u},
        // rs1 = 0x7800: quad=1, r = 14336, t = 2^14 - 14336 = 2048 -> k=0,
        // f = 2048 -> interp = 0 + 4096*2048/4096 = 2048. The fold's
        // descending branch.
        {0x7800u, 2048u},
        // rs1 = 0x9000: quad=2 (even), r = 4096, t = 4096 -> interp = 4096;
        // quad >= 2 negates -> -4096.
        {0x9000u, 0xFFFF'F000u},
        // rs1 = 0xC000 (three quarters): quad=3, r=0, t = 2^14 saturates to
        // +16384 and then negates -> -16384.
        {0xC000u, 0xFFFF'C000u},
        // rs1 = 0x12800: the turn mask drops the whole turn above 16 bits,
        // so this is 0x2800 again -> 9216.
        {0x0001'2800u, 9216u},
    };
    return v;
}

// WRAP with AUX = 1 (the COS shape): the same table read a quarter turn
// ahead — the phase offset is added inside the 16-bit turn and wraps there.
const std::vector<Case>& cos_cases() {
    static const std::vector<Case> v = {
        // rs1 = 0: p = 0x4000 -> quad=1, r=0, t = 2^14 -> saturates to
        // +16384.
        {0u, 16384u},
        // rs1 = 0x1000: p = 0x5000 -> quad=1, r = 4096, t = 12288 -> k=3,
        // f=0 -> interp = 12288.
        {0x1000u, 12288u},
        // rs1 = 0xC000: p = 0x10000 & 0xFFFF = 0 -> quad=0, t=0 -> k=0, f=0
        // -> interp = 0. The phase add wraps inside the turn.
        {0xC000u, 0u},
    };
    return v;
}

}  // namespace

// ===========================================================================
// 1. Reset and the load face
// ===========================================================================
TEST_CASE("SfuUnit: reset leaves the fx face quiet and the table load never "
          "presents", "[rtl][sfu]") {
    // A unit that presented on anything other than a completed drain — a
    // valid bit derived from the load face, or a drain cursor that started
    // itself out of reset — shows up here before any op exists.
    Vsfu_unit dut;
    reset(dut);
    for (int t = 0; t < 3 * kFaceToPresent; t++) {
        tick(dut);
        REQUIRE(dut.fx_valid == 0);
    }
    load_image(dut);   // REQUIREs fx_valid_q low on every load cycle
    for (int t = 0; t < 3 * kFaceToPresent; t++) {
        tick(dut);
        REQUIRE(dut.fx_valid == 0);
    }
}

// ===========================================================================
// 2. TLOOKUP — the raw path across every lane group
// ===========================================================================
TEST_CASE("SfuUnit: TLOOKUP returns the entry verbatim across every lane "
          "group", "[rtl][sfu]") {
    // §2.3: rd <- table[rs1 + sext(imm12)]. Distinct per-lane addresses so a
    // drain that re-read the dispatch face, or a group steer off by one,
    // returns a neighbouring lane's word.
    Vsfu_unit dut;
    bring_up(dut);

    // (a) A positive immediate: address = lane + 16.
    {
        LaneVec rs1;
        LaneVec want;
        for (int l = 0; l < kLanes; l++) {
            rs1.lane[l] = static_cast<uint32_t>(l);
            want.lane[l] = raw_pat(static_cast<uint32_t>(l) + 16u);
        }
        const Bundle b = sfu_bundle(kVariantTlookup, 0, 16u, 1, 7,
                                    0xFFFF'FFFFu);
        check_lanes(run_op(dut, b, rs1), want);
    }

    // (b) A sign-extended NEGATIVE immediate: address = lane + 8 - 8 = lane.
    // An implementation that zero-extended imm12 would address 4088 + lane.
    {
        LaneVec rs1;
        LaneVec want;
        for (int l = 0; l < kLanes; l++) {
            rs1.lane[l] = static_cast<uint32_t>(l) + 8u;
            want.lane[l] = raw_pat(static_cast<uint32_t>(l));
        }
        const Bundle b = sfu_bundle(kVariantTlookup, 0, 0xFFFF'FFF8u, 2, 8,
                                    0xFFFF'FFFFu);
        check_lanes(run_op(dut, b, rs1), want);
    }

    // (c) Out of range: ledger D4 wraps to the low table-address bits, so
    // rs1 = 1024 + lane reads word `lane`. The sim and §2.3.3 still say a
    // zero fill; the wrap is the registered divergence and the pattern words
    // are non-zero, so the two answers cannot be confused.
    {
        LaneVec rs1;
        LaneVec want;
        for (int l = 0; l < kLanes; l++) {
            rs1.lane[l] = 1024u + static_cast<uint32_t>(l);
            want.lane[l] = raw_pat(static_cast<uint32_t>(l));
        }
        const Bundle b = sfu_bundle(kVariantTlookup, 0, 0u, 3, 9,
                                    0xFFFF'FFFFu);
        check_lanes(run_op(dut, b, rs1), want);
    }

    // (d) The wrap arising from a CARRY out of the address field rather than
    // from rs1 alone: (0x3F0 + lane) + 0x20 = 0x410 + lane -> 16 + lane.
    {
        LaneVec rs1;
        LaneVec want;
        for (int l = 0; l < kLanes; l++) {
            rs1.lane[l] = 0x3F0u + static_cast<uint32_t>(l);
            want.lane[l] = raw_pat(16u + static_cast<uint32_t>(l));
        }
        const Bundle b = sfu_bundle(kVariantTlookup, 0, 0x20u, 4, 10,
                                    0xFFFF'FFFFu);
        check_lanes(run_op(dut, b, rs1), want);
    }
}

TEST_CASE("SfuUnit: a RAW descriptor reads the table through TABLE_BASE",
          "[rtl][sfu]") {
    // §2.3.3: an all-zero (unloaded) descriptor decodes as RAW over the table
    // region, and a loaded RAW descriptor offsets by TABLE_BASE rather than
    // by the immediate. A unit that fed the immediate into a PWL op, or the
    // descriptor base into a TLOOKUP, swaps these two answers.
    Vsfu_unit dut;
    bring_up(dut);

    // Function id 0 was never loaded: reset-zero descriptor, TABLE_BASE 0.
    // The immediate is deliberately non-zero and must NOT reach the address.
    {
        LaneVec rs1;
        LaneVec want;
        for (int l = 0; l < kLanes; l++) {
            rs1.lane[l] = static_cast<uint32_t>(l) + 4u;
            want.lane[l] = raw_pat(static_cast<uint32_t>(l) + 4u);
        }
        const Bundle b = sfu_bundle(kVariantSfu, kFidUnconf, 0x123u, 5, 11,
                                    0xFFFF'FFFFu);
        check_lanes(run_op(dut, b, rs1), want);
    }

    // Function id 5: PRE = RAW, TABLE_BASE = 32 -> address = 32 + rs1.
    {
        LaneVec rs1;
        LaneVec want;
        for (int l = 0; l < kLanes; l++) {
            rs1.lane[l] = static_cast<uint32_t>(l);
            want.lane[l] = raw_pat(kRawDescBase + static_cast<uint32_t>(l));
        }
        const Bundle b = sfu_bundle(kVariantSfu, kFidRawDesc, kFidRawDesc, 6,
                                    12, 0xFFFF'FFFFu);
        check_lanes(run_op(dut, b, rs1), want);
    }
}

// ===========================================================================
// 3. The PWL families
// ===========================================================================
TEST_CASE("SfuUnit: EXP_SPLIT + SHR_I — the 65535 identity, round-to-nearest "
          "and the underflow to true zero", "[rtl][sfu]") {
    Vsfu_unit dut;
    bring_up(dut);
    // Two rotations so each case visits two different lane-group positions.
    run_family(dut, kFidExp, exp_cases(), 1, 13, 0);
    run_family(dut, kFidExp, exp_cases(), 2, 14, 3);
}

TEST_CASE("SfuUnit: CLZ_NORM + SHR_E — the RECIP(1) constant, the normalize "
          "funnel and both shift directions", "[rtl][sfu]") {
    Vsfu_unit dut;
    bring_up(dut);
    run_family(dut, kFidRecip, recip_cases(), 3, 15, 0);
    run_family(dut, kFidRecip, recip_cases(), 4, 16, 2);
}

TEST_CASE("SfuUnit: CLZ_NORM POST arms — ADD_E adds the exponent, NORM_PACK "
          "ORs it", "[rtl][sfu]") {
    // The two arms are only distinguishable when the interpolant carries a
    // bit into the exponent field, which the NORM_PACK region arranges: a
    // shared adder for both arms returns 0x101FFF where §2.3.1 packs 0xF1FFF.
    Vsfu_unit dut;
    bring_up(dut);
    run_family(dut, kFidLog, log_cases(), 5, 17, 0);
    run_family(dut, kFidPack, pack_cases(), 6, 18, 0);
    run_family(dut, kFidPack, pack_cases(), 7, 19, 1);
}

TEST_CASE("SfuUnit: CLZ_NORM_EVEN — odd and even exponents pick their own "
          "half and shift by e/2", "[rtl][sfu]") {
    Vsfu_unit dut;
    bring_up(dut);
    run_family(dut, kFidRsqrt, rsqrt_cases(), 1, 20, 0);
    run_family(dut, kFidRsqrt, rsqrt_cases(), 2, 21, 2);
}

TEST_CASE("SfuUnit: CLAMP + GLU — linear overflow substitutes the unclamped "
          "magnitude on both signs", "[rtl][sfu]") {
    Vsfu_unit dut;
    bring_up(dut);
    run_family(dut, kFidGlu, glu_cases(), 3, 22, 0);
    run_family(dut, kFidGlu, glu_cases(), 4, 23, 4);
}

TEST_CASE("SfuUnit: CLAMP + COMPL and CLAMP + ODD — the negative folds and "
          "the flat overflow", "[rtl][sfu]") {
    Vsfu_unit dut;
    bring_up(dut);
    run_family(dut, kFidCompl, compl_cases(), 5, 24, 0);
    run_family(dut, kFidOdd, odd_cases(), 6, 25, 0);
    run_family(dut, kFidOdd, odd_cases(), 7, 26, 3);
}

TEST_CASE("SfuUnit: WRAP — quarter-point saturation, the quadrant negate and "
          "the turn mask", "[rtl][sfu]") {
    Vsfu_unit dut;
    bring_up(dut);
    run_family(dut, kFidSin, sin_cases(), 1, 27, 0);
    run_family(dut, kFidSin, sin_cases(), 2, 28, 5);
    run_family(dut, kFidCos, cos_cases(), 3, 29, 0);
}

// ===========================================================================
// 4. x0 / no-writeback
// ===========================================================================
TEST_CASE("SfuUnit: x0 and no-rd ops drain silently", "[rtl][sfu]") {
    // §4.7: such an op reserved no bitmap slot, so it must occupy no port
    // cycle — it still owns the lane front end for the full occupancy.
    Vsfu_unit dut;
    bring_up(dut);
    for (int mode = 0; mode < 2; mode++) {
        LaneVec rs1;
        for (int l = 0; l < kLanes; l++) {
            rs1.lane[l] = 1u + static_cast<uint32_t>(l);
        }
        Bundle b = sfu_bundle(kVariantSfu, kFidRecip, kFidRecip, 4, 0,
                              0xFFFF'FFFFu);
        if (mode == 1) {
            b.has_rd = false;
            b.rd = 17;
        }
        drive_dp(dut, b, rs1);
        tick(dut);
        idle_dp(dut);
        for (int c = 2; c <= kFaceToPresent + 6; c++) {
            tick(dut);
            INFO("mode " << mode << " cycle face+" << c);
            REQUIRE(dut.fx_valid == 0);
        }
    }
    // The unit is still functional afterwards: the silent drain left no
    // cursor or shadow-pipe residue.
    run_family(dut, kFidRecip, recip_cases(), 5, 30, 0);
}

// ===========================================================================
// 5. Foreign face traffic
// ===========================================================================
TEST_CASE("SfuUnit: non-SFU face traffic is ignored", "[rtl][sfu]") {
    // §4.5 pull model: the unit acts only on dp_bundle_q.unit == UNIT_SFU.
    Vsfu_unit dut;
    bring_up(dut);
    dispatch_tb::Rng rng(tb_seed() ^ 0x5EEDu);

    LaneVec rs1;
    for (int l = 0; l < kLanes; l++) rs1.lane[l] = rng.next();

    for (Unit u : {Unit::kAlu, Unit::kMultiply, Unit::kDivide, Unit::kLdst,
                   Unit::kSystem, Unit::kTensor, Unit::kCopy}) {
        Bundle b = sfu_bundle(kVariantSfu, kFidExp, kFidExp, 2, 5,
                              0xFFFF'FFFFu);
        b.unit = u;
        drive_dp(dut, b, rs1);
        for (int c = 0; c < kFaceToPresent + 4; c++) {
            tick(dut);
            REQUIRE(dut.fx_valid == 0);
        }
        idle_dp(dut);
    }
    // A real op still lands correctly behind the foreign stream.
    run_family(dut, kFidExp, exp_cases(), 3, 6, 0);
}

// ===========================================================================
// 6. The writeback freeze
// ===========================================================================
TEST_CASE("SfuUnit: the registered freeze shifts the schedule by exactly the "
          "frozen count and changes no value", "[rtl][sfu]") {
    // §4.7: the freeze gates every rank, the drain cursor, the table RAMs'
    // read enable and both writeback ranks. run_op requires the landing cycle
    // exactly, counting only unfrozen cycles, so any rank that advanced
    // through a freeze (or any that failed to advance after it) moves the
    // landing.
    Vsfu_unit dut;
    bring_up(dut);

    // (a) A freeze inside the RAM address/data window. Group g's read is
    // accepted at the edge ending face+3+g and its entry stands during
    // face+4+g: a stall there must hold both the accepted read and the
    // entry. A table RAM whose internal advance ran free would let the
    // FOLLOWING group's entry overwrite the frozen one.
    run_family(dut, kFidRecip, recip_cases(), 1, 7, 0,
               {{3, 1}, {4, 2}, {5, 1}, {6, 3}});

    // (b) A freeze in mid-drain, spanning the pre-select of several groups.
    run_family(dut, kFidGlu, glu_cases(), 2, 8, 1,
               {{1, 2}, {kGroups / 2, 5}, {kGroups, 4}});

    // (c) A freeze over the last group's lane stages, where the completing
    // sideband is read straight from the capture rank.
    run_family(dut, kFidSin, sin_cases(), 3, 9, 2,
               {{kFaceToPresent - 3, 4}, {kFaceToPresent - 1, 6}});

    // (d) A PREEMPTED present cycle. The stall the arbiter computes at the
    // present cycle is registered, so the edge out of that cycle is still
    // unfrozen: the result rank is overwritten and the skid rank — captured
    // on that same edge — is what the FACE switches to on the frozen cycle
    // that follows, so the preempted entry stands on the same pin the
    // arbiter was already watching, one cycle later. The entry then stands
    // for the whole freeze; the first unfrozen edge after it copies an EMPTY
    // result rank over the skid, which a second freeze exposes.
    {
        LaneVec rs1;
        LaneVec want;
        const std::vector<Case>& cases = recip_cases();
        for (int l = 0; l < kLanes; l++) {
            const Case& c = cases[static_cast<size_t>(l) % cases.size()];
            rs1.lane[l] = c.in;
            want.lane[l] = c.out;
        }
        const Bundle b = sfu_bundle(kVariantSfu, kFidRecip, kFidRecip, 6, 21,
                                    0xFFFF'FFFFu);
        const LaneVec got = run_op(dut, b, rs1);
        check_lanes(got, want);
        tick(dut);                       // the unfrozen edge out of the present

        // The registered stall lands here. The result rank was overwritten by
        // an empty drain, so a valid face on these cycles can only be the
        // skid, and it must match the presented result byte for byte.
        stall(dut, true);
        for (int s = 0; s < 8; s++) {
            INFO("frozen cycle " << s);
            REQUIRE(dut.fx_valid == 1);
            REQUIRE(dut.fx_warp == b.warp);
            REQUIRE(dut.fx_dest == b.rd);
            REQUIRE(dut.fx_mask == b.active_mask);
            check_lanes(dispatch_tb::get_wide(dut.fx_data), want);
            tick(dut);
        }
        // Thawed: the face is the empty result rank, so the drain window has
        // closed. The valid copy is unconditional, so the unfrozen edge that
        // follows clears the skid too -- a skid that copied its valid only
        // under the result rank's valid would stand there forever and be
        // drained twice. Freezing again is the only way to look at it.
        stall(dut, false);
        REQUIRE(dut.fx_valid == 0);
        tick(dut);
        stall(dut, true);
        REQUIRE(dut.fx_valid == 0);
        stall(dut, false);
    }
}

TEST_CASE("SfuUnit: a result held only in the skid rank is still occupancy "
          "(§4.5 panic drain)", "[rtl][sfu]") {
    // The unit's panic-drain query ORs the lane ranks, the drain cursor and
    // BOTH writeback ranks. This case builds the state where every term but
    // the skid is provably zero — one op, long since drained, its result
    // preempted into the skid rank — and requires the entry to stand on the
    // face across an arbitrarily long freeze. A query that omitted the skid
    // would call the unit idle with a writeback still owed a port cycle, and
    // the §4.8 drain would tear the SM down over it. While frozen the face IS
    // the skid, so a valid face is an entry still owed.
    Vsfu_unit dut;
    bring_up(dut);

    LaneVec rs1;
    LaneVec want;
    const std::vector<Case>& cases = exp_cases();
    for (int l = 0; l < kLanes; l++) {
        const Case& c = cases[static_cast<size_t>(l) % cases.size()];
        rs1.lane[l] = c.in;
        want.lane[l] = c.out;
    }
    const Bundle b = sfu_bundle(kVariantSfu, kFidExp, kFidExp, 4, 17,
                                0xFFFF'FFFFu);
    check_lanes(run_op(dut, b, rs1), want);
    idle_dp(dut);                        // nothing else ever enters the unit
    tick(dut);                           // preempted: the entry moves to the skid

    stall(dut, true);
    for (int s = 0; s < 13; s++) {
        INFO("frozen cycle " << s);
        REQUIRE(dut.fx_valid == 1);      // the unit is NOT drained
        REQUIRE(dut.fx_warp == b.warp);
        REQUIRE(dut.fx_dest == b.rd);
        check_lanes(dispatch_tb::get_wide(dut.fx_data), want);
        tick(dut);
    }
    // Thawed: the face is the empty result rank, and the unfrozen edge that
    // follows clears the skid behind it — visible only by freezing again.
    stall(dut, false);
    REQUIRE(dut.fx_valid == 0);
    tick(dut);
    stall(dut, true);
    REQUIRE(dut.fx_valid == 0);          // now, and only now, the unit is idle
}

TEST_CASE("SfuUnit: the selected face is a function of logical time and the "
          "freeze, under random freeze bursts", "[rtl][sfu]") {
    // The cadence claim of the unit header, driven at the tightest spacing
    // the §4.3 countdown allows (the full occupancy GROUPS + 8, where op
    // k+1's face cycle IS op k's present cycle) with random freezes of 1-3
    // cycles laid over it. Because the whole unit freezes together, both
    // writeback ranks are pure functions of LOGICAL time — the count of
    // unfrozen cycles — so the SELECTED face is a function of logical time
    // and this cycle's freeze alone, and that is what the case pins as an
    // equality on every cycle: op k's result stands on the face at logical
    // cycle face + kFaceToPresent while unfrozen, and on the face again one
    // logical cycle later while frozen, whatever the freezes did to real
    // time. Both arms of the select are therefore driven against a reference
    // the DUT cannot influence -- an inverted select, a rank that advanced
    // through a freeze, and a schedule off by a cycle each fail on the first
    // mismatching cycle. FaceGuard's cadence check runs underneath, so the
    // two ranks are also proven never to be live together.
    Vsfu_unit dut;
    bring_up(dut);
    dispatch_tb::Rng rng(tb_seed() ^ 0xC0DEu);

    constexpr int kOps = 4;
    const uint32_t fids[kOps] = {kFidRecip, kFidGlu, kFidExp, kFidSin};
    LaneVec ins[kOps];
    LaneVec wants[kOps];
    Bundle ops[kOps];
    for (int k = 0; k < kOps; k++) {
        const std::vector<Case>& cs =
            (fids[k] == kFidRecip) ? recip_cases()
          : (fids[k] == kFidGlu)   ? glu_cases()
          : (fids[k] == kFidExp)   ? exp_cases()
                                   : sin_cases();
        for (int l = 0; l < kLanes; l++) {
            const Case& c = cs[static_cast<size_t>((l + k) % cs.size())];
            ins[k].lane[l] = c.in;
            wants[k].lane[l] = c.out;
        }
        ops[k] = sfu_bundle(kVariantSfu, fids[k], fids[k],
                            static_cast<uint32_t>(k + 1),
                            static_cast<uint32_t>(11 + k),
                            0xFFFF'FFFFu >> k);
    }
    // The op presenting at logical cycle L, or -1.
    auto presenter = [&](int lcyc) {
        if (lcyc < kFaceToPresent) return -1;
        const int rel = lcyc - kFaceToPresent;
        if (rel % kMinSpacing != 0) return -1;
        const int k = rel / kMinSpacing;
        return k < kOps ? k : -1;
    };

    const int last = (kOps - 1) * kMinSpacing + kFaceToPresent + 3;
    int lcyc = 0;
    int burst = 0;
    while (lcyc <= last) {
        const int face = (lcyc % kMinSpacing == 0) ? lcyc / kMinSpacing : -1;
        if (face >= 0 && face < kOps) {
            drive_dp(dut, ops[face], ins[face]);
        } else {
            idle_dp(dut);
        }
        // This cycle's freeze is decided FIRST and driven before the check:
        // the face is combinational on it, so the two are read together.
        if (burst == 0 && rng.below(5) == 0) {
            burst = 1 + static_cast<int>(rng.below(3));
        }
        const bool frozen = burst > 0;
        stall(dut, frozen);

        // The selected face, as an equality against logical time: the skid
        // rank (logical cycle lcyc - 1's result) while frozen, the result
        // rank (logical cycle lcyc's) while not.
        const int on_face = frozen ? presenter(lcyc - 1) : presenter(lcyc);
        INFO("logical cycle " << lcyc << (frozen ? " (frozen)" : ""));
        REQUIRE(dut.fx_valid == (on_face >= 0 ? 1 : 0));
        if (on_face >= 0) {
            REQUIRE(dut.fx_warp == ops[on_face].warp);
            REQUIRE(dut.fx_dest == ops[on_face].rd);
            REQUIRE(dut.fx_mask == ops[on_face].active_mask);
            check_lanes(dispatch_tb::get_wide(dut.fx_data), wants[on_face]);
        }
        tick(dut);
        if (frozen) {
            burst--;
        } else {
            lcyc++;
        }
    }
}

// ===========================================================================
// 7. Back-to-back at the minimum legal spacing
// ===========================================================================
TEST_CASE("SfuUnit: back-to-back ops at the minimum accept spacing keep their "
          "own descriptors and results", "[rtl][sfu]") {
    // The §4.3 countdown spaces accepts by the full occupancy, which is the
    // tightest legal case: op B's face cycle IS op A's present cycle, and B
    // overwrites the capture and per-op ranks one cycle after A's last group
    // read them. Two DIFFERENT families, so a per-op constant taken late —
    // or a sideband read a cycle too far along — mixes the two visibly.
    Vsfu_unit dut;
    bring_up(dut);

    LaneVec rs1a;
    LaneVec wanta;
    LaneVec rs1b;
    LaneVec wantb;
    const std::vector<Case>& a = recip_cases();
    const std::vector<Case>& bcs = glu_cases();
    for (int l = 0; l < kLanes; l++) {
        const Case& ca = a[static_cast<size_t>(l) % a.size()];
        rs1a.lane[l] = ca.in;
        wanta.lane[l] = ca.out;
        const Case& cb = bcs[static_cast<size_t>(l) % bcs.size()];
        rs1b.lane[l] = cb.in;
        wantb.lane[l] = cb.out;
    }
    const Bundle opA = sfu_bundle(kVariantSfu, kFidRecip, kFidRecip, 2, 10,
                                  0xFFFF'FFFFu);
    const Bundle opB = sfu_bundle(kVariantSfu, kFidGlu, kFidGlu, 6, 25,
                                  0x0F0F'FFFFu);

    drive_dp(dut, opA, rs1a);
    tick(dut);
    idle_dp(dut);
    for (int c = 2; c <= kMinSpacing; c++) {
        tick(dut);
        INFO("op A cycle face+" << c);
        REQUIRE(dut.fx_valid == (c == kFaceToPresent ? 1 : 0));
    }
    REQUIRE(dut.fx_warp == opA.warp);
    REQUIRE(dut.fx_dest == opA.rd);
    REQUIRE(dut.fx_mask == opA.active_mask);
    check_lanes(dispatch_tb::get_wide(dut.fx_data), wanta);

    // B's face cycle is this same cycle — the minimum legal spacing.
    drive_dp(dut, opB, rs1b);
    tick(dut);
    idle_dp(dut);
    for (int c = 2; c <= kFaceToPresent; c++) {
        tick(dut);
        INFO("op B cycle face+" << c);
        REQUIRE(dut.fx_valid == (c == kFaceToPresent ? 1 : 0));
    }
    REQUIRE(dut.fx_warp == opB.warp);
    REQUIRE(dut.fx_dest == opB.rd);
    REQUIRE(dut.fx_mask == opB.active_mask);
    check_lanes(dispatch_tb::get_wide(dut.fx_data), wantb);
    tick(dut);
    REQUIRE(dut.fx_valid == 0);
}

// ===========================================================================
// 8. The active mask
// ===========================================================================
TEST_CASE("SfuUnit: a partial active mask rides the sideband while every lane "
          "still computes", "[rtl][sfu]") {
    // §4.6: the SIMT datapath evaluates all 32 lanes whatever the mask says;
    // the mask travels to the §4.7 client verbatim and gates the GPRF write
    // there. A result rank gated by the mask would leave stale words in the
    // masked-off lanes' slices.
    Vsfu_unit dut;
    bring_up(dut);

    for (uint32_t mask : {0x0000'0001u, 0x8000'0000u, 0x0F0F'00FFu,
                          0xAAAA'AAAAu, 0x0000'0000u}) {
        LaneVec rs1;
        LaneVec want;
        const std::vector<Case>& cases = odd_cases();
        for (int l = 0; l < kLanes; l++) {
            const Case& c = cases[static_cast<size_t>(l) % cases.size()];
            rs1.lane[l] = c.in;
            want.lane[l] = c.out;
        }
        const Bundle b = sfu_bundle(kVariantSfu, kFidOdd, kFidOdd, 5, 31,
                                    mask);
        const LaneVec got = run_op(dut, b, rs1);
        INFO("active mask " << mask);
        check_lanes(got, want);   // every lane, masked-off ones included
    }
}
