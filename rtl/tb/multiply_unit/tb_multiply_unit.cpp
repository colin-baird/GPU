// Smoke TB for multiply_unit, the NUM_LANES-lane (default 4) scalar
// multiply unit + local dispatch controller (spec §4.5/§4.6) and §4.7
// FIXED_MUL writeback client. The unit's schedule (its header ledger D1,
// user-authorized: the offset form STAGES + 2 + GROUPS - 1 at the shipped
// 4-stage wrapper = 13): the dispatch face cycle feeds lane-group 0,
// groups 1..7 drain from the capture rank on the following cycles, and
// the fx face presents the completed warp exactly 11 cycles after the face
// cycle, for exactly one unfrozen cycle. The reference is hand-derived
// from the spec + the registered ledger entry: RV32M product semantics
// (§2.1), the §4.5 MULTIPLY op encoding, the §4.6 group-drain occupancy,
// and the §4.7 buffer/freeze/x0 rules — never the DUT and never the
// simulator.
//
// Hazards guarded as counterfactuals: a drain that re-read the dispatch
// face after the face cycle would compute a later op's lanes 4..31; a
// completing sideband read straight from the capture rank would take the
// NEXT warp's warp/dest under back-to-back spacing-8 issue; ranks not
// gated by wb_stall_q would clobber the held due writeback; an x0-destined
// op that raised the face would collide with a bitmap-scheduled writeback;
// a high/low select not pipelined with its group would slice warp A's
// products under warp B's variant.
//
// The §4.7 writeback stall is REGISTERED: wb_stall_q high means the edge
// ending this cycle is frozen, and the freeze therefore lands one edge
// AFTER the collision that computed it. So the result rank is never held
// against the arbiter — the unfrozen edge out of a preempted present cycle
// overwrites it — and a skid rank behind it carries the preempted entry
// across the freeze, reaching the arbiter through the same `fx_*` pin (see
// FaceGuard below). Further counterfactuals: a unit carrying only a result
// rank would lose that entry outright; a skid whose valid bit copied under
// the result rank's valid instead of unconditionally would re-present an
// entry the arbiter already consumed; a skid captured on frozen edges too
// would shift the held entry a rank per frozen cycle and drop it.
#include "catch.hpp"

#include "Vmultiply_unit.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>

#include "dispatch_tb_common.h"

namespace {

using dispatch_tb::Bundle;
using dispatch_tb::LaneVec;
using dispatch_tb::Rng;
using dispatch_tb::Unit;

constexpr int kLanes = dispatch_tb::kLanes;
// The shipped 4-lane / 4-stage shape (ledger D1): the fx face presents
// DURING face+11 (issue->arbiter offset 13). In tick terms: a value
// standing during cycle X is readable after the posedge ending X-1, so
// fx_valid_q is readable after the face tick plus this many more ticks.
constexpr int kFaceToPresent = 10;

// §4.5 MULTIPLY op encoding: op[1:0] = variant (RV32M funct3[1:0]).
enum Variant : uint32_t { kMul = 0, kMulh = 1, kMulhsu = 2, kMulhu = 3 };

// Hand-derived RV32M product reference (§2.1).
uint32_t mul_ref(uint32_t v, uint32_t a, uint32_t b) {
    switch (v) {
        case kMul:
            return a * b;
        case kMulh:
            return static_cast<uint32_t>(
                (static_cast<int64_t>(static_cast<int32_t>(a)) *
                 static_cast<int64_t>(static_cast<int32_t>(b))) >> 32);
        case kMulhsu:
            return static_cast<uint32_t>(
                (static_cast<int64_t>(static_cast<int32_t>(a)) *
                 static_cast<int64_t>(static_cast<uint64_t>(b))) >> 32);
        case kMulhu:
        default:
            return static_cast<uint32_t>(
                (static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
    }
}

// ONE PIN, TWO RANKS. The unit does the §4.7 selection itself: `fx_*` is the
// SELECTED face — the skid rank on a cycle whose wb_stall_q is high, the
// result rank on a cycle whose wb_stall_q is low — so it is combinational on
// wb_stall_q, and every read below is taken with this cycle's freeze already
// driven and evaluated. Neither rank has its own pin any more, which is
// exactly right: what stands on this pin is what the arbiter can take.
//
// FaceGuard reconstructs both ranks from that one pin and checks, on every
// cycle of every case below, the two things the ranks owe:
//
//   - the unit header's CADENCE claim: at the §4.3 accept spacing of GROUPS
//     cycles a second completion cannot mature while a preempted one is
//     still held, so the two ranks are never valid together on this unit. On
//     an unfrozen cycle the face IS the result rank and the modelled skid is
//     what the previous unfrozen edge captured, so "both valid" is directly
//     checkable there. It is a property of the occupancy, not a
//     writeback-contract invariant (the arbiter tolerates a stale skid
//     beside a fresh result), which is why the check lives here and not in
//     the RTL. A violation would put two entries behind a pin that presents
//     exactly one, and the loser would vanish.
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
    void observe(const Vmultiply_unit& dut) {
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
    void capture(const Vmultiply_unit& dut) {
        warp_ = dut.fx_warp;
        dest_ = dut.fx_dest;
        mask_ = dut.fx_mask;
        data_ = dispatch_tb::get_wide(dut.fx_data);
    }
    bool same(const Vmultiply_unit& dut) const {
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

void tick(Vmultiply_unit& dut) {
    dut.clk = 0;
    dut.eval();
    if (dut.rst_n != 0) g_face_guard.observe(dut);
    dut.clk = 1;
    dut.eval();
}

// Drives the registered freeze for the cycle about to be presented and
// settles the face, which is combinational on it.
void stall(Vmultiply_unit& dut, bool frozen) {
    dut.wb_stall_q = frozen ? 1 : 0;
    dut.wb_stall_skid_q = frozen ? 0xF : 0;   // every replica carries the one stall
    dut.eval();
}

void reset(Vmultiply_unit& dut) {
    dut.rst_n = 0;
    dut.dp_valid_q = 0;
    dut.wb_stall_q = 0;
    dut.wb_stall_skid_q = 0;
    g_face_guard.reset();
    tick(dut);
    tick(dut);
    dut.rst_n = 1;
}

void drive_dp(Vmultiply_unit& dut, const Bundle& b, const LaneVec& rs1,
              const LaneVec& rs2) {
    uint32_t words[dispatch_tb::kBundleWords];
    dispatch_tb::pack_bundle(b, words);
    for (int i = 0; i < dispatch_tb::kBundleWords; i++) {
        dut.dp_bundle_q[i] = words[i];
    }
    dispatch_tb::set_wide(dut.dp_rs1_q, rs1);
    dispatch_tb::set_wide(dut.dp_rs2_q, rs2);
    dut.dp_valid_q = 1;
}

void idle_dp(Vmultiply_unit& dut) { dut.dp_valid_q = 0; }

Bundle mul_bundle(uint32_t variant) {
    Bundle b;
    b.warp = 5;
    b.pc = 0x8000'0200u;
    b.unit = Unit::kMultiply;
    b.op = variant;
    b.has_rd = true;
    b.rd = 13;
    b.active_mask = 0xFFFF'FFFFu;
    return b;
}

LaneVec random_vec(Rng& rng) {
    LaneVec v;
    for (int i = 0; i < kLanes; i++) {
        v.lane[i] = rng.next();
    }
    return v;
}

uint32_t tb_seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : 0x30D5u;
}

}  // namespace

TEST_CASE("MultiplyUnit: reset leaves the fx face quiet") {
    Vmultiply_unit dut;
    reset(dut);
    for (int i = 0; i < 16; i++) {
        tick(dut);
        REQUIRE(dut.fx_valid == 0);
    }
}

TEST_CASE("MultiplyUnit: all four variants — value, latency, one-cycle "
          "valid") {
    Vmultiply_unit dut;
    Rng rng(tb_seed());
    for (uint32_t v = 0; v < 4; v++) {
        reset(dut);
        const LaneVec rs1 = random_vec(rng);
        const LaneVec rs2 = random_vec(rng);
        Bundle b = mul_bundle(v);
        b.warp = v + 1;
        b.rd = 8 + v;
        drive_dp(dut, b, rs1, rs2);
        tick(dut);  // the face cycle
        idle_dp(dut);
        for (int c = 1; c < kFaceToPresent; c++) {
            tick(dut);
            INFO("variant " << v << " cycle " << c);
            REQUIRE(dut.fx_valid == 0);
        }
        tick(dut);  // present cycle
        REQUIRE(dut.fx_valid == 1);
        REQUIRE(dut.fx_warp == b.warp);
        REQUIRE(dut.fx_dest == b.rd);
        REQUIRE(dut.fx_mask == 0xFFFF'FFFFu);
        const LaneVec got = dispatch_tb::get_wide(dut.fx_data);
        for (int l = 0; l < kLanes; l++) {
            INFO("variant " << v << " lane " << l);
            REQUIRE(got.lane[l] == mul_ref(v, rs1.lane[l], rs2.lane[l]));
        }
        // Exactly one non-stalled valid cycle (overwrite-is-consume, §4.7).
        tick(dut);
        REQUIRE(dut.fx_valid == 0);
    }
}

TEST_CASE("MultiplyUnit: sign-corner products across the lane groups") {
    // INT32_MIN * -1 (MULH high word 0x40000000... check per reference),
    // UINT32_MAX * UINT32_MAX, INT32_MIN * INT32_MIN, mixed-sign MULHSU —
    // placed in different lane groups so the extension controls are proven
    // on the drain path, not just group 0.
    Vmultiply_unit dut;
    for (uint32_t v = 0; v < 4; v++) {
        reset(dut);
        LaneVec rs1;
        LaneVec rs2;
        for (int l = 0; l < kLanes; l++) {
            switch (l % 8) {
                case 0: rs1.lane[l] = 0x8000'0000u; rs2.lane[l] = 0xFFFF'FFFFu; break;
                case 1: rs1.lane[l] = 0xFFFF'FFFFu; rs2.lane[l] = 0xFFFF'FFFFu; break;
                case 2: rs1.lane[l] = 0x8000'0000u; rs2.lane[l] = 0x8000'0000u; break;
                case 3: rs1.lane[l] = 0x7FFF'FFFFu; rs2.lane[l] = 0x8000'0000u; break;
                case 4: rs1.lane[l] = 0xFFFF'FFFFu; rs2.lane[l] = 0x0000'0001u; break;
                case 5: rs1.lane[l] = 0x0000'0000u; rs2.lane[l] = 0xFFFF'FFFFu; break;
                case 6: rs1.lane[l] = 0x7FFF'FFFFu; rs2.lane[l] = 0x7FFF'FFFFu; break;
                case 7: default: rs1.lane[l] = 0x0001'0000u; rs2.lane[l] = 0x0001'0000u; break;
            }
        }
        drive_dp(dut, mul_bundle(v), rs1, rs2);
        tick(dut);
        idle_dp(dut);
        for (int c = 1; c <= kFaceToPresent; c++) {
            tick(dut);
        }
        REQUIRE(dut.fx_valid == 1);
        const LaneVec got = dispatch_tb::get_wide(dut.fx_data);
        for (int l = 0; l < kLanes; l++) {
            INFO("variant " << v << " lane " << l);
            REQUIRE(got.lane[l] == mul_ref(v, rs1.lane[l], rs2.lane[l]));
        }
    }
}

TEST_CASE("MultiplyUnit: x0 and no-rd ops drain silently") {
    Vmultiply_unit dut;
    Rng rng(tb_seed() ^ 0x9E37u);
    for (int mode = 0; mode < 2; mode++) {
        reset(dut);
        Bundle b = mul_bundle(kMul);
        if (mode == 0) {
            b.rd = 0;  // x0-destined
        } else {
            b.has_rd = false;
        }
        drive_dp(dut, b, random_vec(rng), random_vec(rng));
        tick(dut);
        idle_dp(dut);
        for (int c = 1; c <= kFaceToPresent + 4; c++) {
            tick(dut);
            INFO("mode " << mode << " cycle " << c);
            REQUIRE(dut.fx_valid == 0);
        }
    }
}

TEST_CASE("MultiplyUnit: non-MULTIPLY face traffic is ignored") {
    Vmultiply_unit dut;
    Rng rng(tb_seed() ^ 0x51u);
    reset(dut);
    Bundle b = mul_bundle(kMul);
    b.unit = Unit::kAlu;
    drive_dp(dut, b, random_vec(rng), random_vec(rng));
    tick(dut);
    idle_dp(dut);
    for (int c = 1; c <= kFaceToPresent + 4; c++) {
        tick(dut);
        REQUIRE(dut.fx_valid == 0);
    }
}

TEST_CASE("MultiplyUnit: the registered freeze delays the present by "
          "exactly the frozen count and the preempted result moves to the "
          "skid rank (§4.7)") {
    Vmultiply_unit dut;
    Rng rng(tb_seed() ^ 0xF00Du);
    const LaneVec rs1 = random_vec(rng);
    const LaneVec rs2 = random_vec(rng);
    const Bundle b = mul_bundle(kMulhu);

    // (a) Freeze mid-drain. wb_stall_q high means the edge ending this cycle
    // is frozen, so every frozen cycle inserts exactly one more before the
    // present: the landing is an equality, not a lower bound. A rank that
    // advanced through the freeze would land early; one that failed to
    // resume would land late. Nothing has matured yet, so neither writeback
    // rank may be valid anywhere in the frozen stretch.
    reset(dut);
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int c = 1; c <= 3; c++) {
        tick(dut);
    }
    stall(dut, true);
    for (int s = 0; s < 4; s++) {
        REQUIRE(dut.fx_valid == 0);   // frozen: the face is the (empty) skid
        tick(dut);
        REQUIRE(dut.fx_valid == 0);
    }
    stall(dut, false);
    for (int c = 4; c < kFaceToPresent; c++) {
        tick(dut);
        REQUIRE(dut.fx_valid == 0);
    }
    tick(dut);
    REQUIRE(dut.fx_valid == 1);
    const LaneVec got = dispatch_tb::get_wide(dut.fx_data);
    for (int l = 0; l < kLanes; l++) {
        REQUIRE(got.lane[l] == mul_ref(kMulhu, rs1.lane[l], rs2.lane[l]));
    }

    // (b) A preempted present cycle. The collision the arbiter sees at the
    // present cycle is registered, so the edge OUT of that cycle is still
    // unfrozen and overwrites the result rank; the skid rank captures on the
    // same edge, and the FACE switches to it on the frozen cycle that
    // follows — so the preempted entry stands on the same pin the arbiter
    // was already watching, one cycle later. A unit with only a result rank
    // would show an empty face there and the warp would never retire.
    reset(dut);
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int c = 1; c <= kFaceToPresent; c++) {
        tick(dut);
    }
    REQUIRE(dut.fx_valid == 1);     // the present cycle: the LDST collision
    tick(dut);                        // the unfrozen edge out of it

    // The registered stall lands on THIS cycle. The result rank was
    // overwritten by an empty drain, so a valid face here can only be the
    // skid — the entry the overwrite discarded — and it must match byte for
    // byte. The freeze then stands, and this is the cycle window on which
    // the arbiter drains it.
    stall(dut, true);
    for (int s = 0; s < 6; s++) {
        INFO("frozen cycle " << s);
        REQUIRE(dut.fx_valid == 1);
        REQUIRE(dut.fx_warp == b.warp);
        REQUIRE(dut.fx_dest == b.rd);
        REQUIRE(dut.fx_mask == b.active_mask);
        const LaneVec held = dispatch_tb::get_wide(dut.fx_data);
        for (int l = 0; l < kLanes; l++) {
            INFO("skid lane " << l);
            REQUIRE(held.lane[l] == mul_ref(kMulhu, rs1.lane[l], rs2.lane[l]));
        }
        tick(dut);
    }

    // Thawed: the face is the empty result rank, so the entry's drain window
    // has closed. The first unfrozen edge then copies that empty rank over
    // the skid — checked by freezing once more, the only way to look at it.
    // A skid that copied its valid only under the result rank's valid would
    // stand there forever and be drained a second time.
    stall(dut, false);
    REQUIRE(dut.fx_valid == 0);
    tick(dut);
    stall(dut, true);
    REQUIRE(dut.fx_valid == 0);
}

TEST_CASE("MultiplyUnit: a result held only in the skid rank is still "
          "occupancy (§4.5 panic drain)") {
    // The unit's panic-drain query ORs the drain cursor and the pipeline
    // ranks with BOTH writeback ranks. This case builds the state where every
    // term but the skid is provably zero — one op, long since drained, its
    // result preempted into the skid rank — and requires the entry to stand
    // on the face for as long as the domain is frozen. An occupancy query
    // that ORed only the pipeline ranks and the result rank would call the
    // unit idle with a writeback still owed a port cycle, and the §4.8 drain
    // would tear the SM down over it. While frozen the face IS the skid, so a
    // valid face is an entry still owed.
    Vmultiply_unit dut;
    Rng rng(tb_seed() ^ 0xD8A1u);
    reset(dut);
    const LaneVec rs1 = random_vec(rng);
    const LaneVec rs2 = random_vec(rng);
    Bundle b = mul_bundle(kMul);
    b.warp = 4;
    b.rd = 17;
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);                     // nothing else ever enters the unit
    for (int c = 1; c <= kFaceToPresent; c++) {
        tick(dut);
    }
    REQUIRE(dut.fx_valid == 1);
    tick(dut);                        // preempted: the entry moves to the skid

    stall(dut, true);
    for (int s = 0; s < 9; s++) {
        INFO("frozen cycle " << s);
        REQUIRE(dut.fx_valid == 1);      // the unit is NOT drained
        REQUIRE(dut.fx_warp == b.warp);
        REQUIRE(dut.fx_dest == b.rd);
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

TEST_CASE("MultiplyUnit: the selected face is a function of logical time and "
          "the freeze, under random freeze bursts") {
    // The cadence claim of the unit header, driven at the tightest spacing
    // the scheduler's iteration countdown allows (GROUPS = 8) with random
    // freezes of 1-3 cycles laid over it. Because the whole unit freezes
    // together, both writeback ranks are pure functions of LOGICAL time —
    // the count of unfrozen cycles — so the SELECTED face is a function of
    // logical time and this cycle's freeze alone, and that is what the case
    // pins as an equality on every cycle: op k's result stands on the face
    // at logical cycle face + 11 (ledger D1) while unfrozen, and on the face
    // again at logical cycle face + 12 while frozen, whatever the freezes did
    // to real time. Both arms of the select are therefore driven against a
    // reference the DUT cannot influence -- an inverted select, a rank that
    // advanced through a freeze, and a schedule off by a cycle each fail on
    // the first mismatching cycle. FaceGuard's cadence check runs underneath,
    // so the two ranks are also proven never to be live together.
    Vmultiply_unit dut;
    Rng rng(tb_seed() ^ 0xCADEu);
    reset(dut);

    constexpr int kOps = 6;
    constexpr int kSpacing = 8;          // GROUPS, the §4.3 iteration spacing
    constexpr int kPresent = kFaceToPresent + 1;   // face + 11
    LaneVec la[kOps];
    LaneVec lb[kOps];
    Bundle ops[kOps];
    for (int k = 0; k < kOps; k++) {
        la[k] = random_vec(rng);
        lb[k] = random_vec(rng);
        ops[k] = mul_bundle(static_cast<uint32_t>(k % 4));
        ops[k].warp = static_cast<uint32_t>(k % 8);
        ops[k].rd = static_cast<uint32_t>(1 + k);
        ops[k].active_mask = 0xFFFF'FFFFu >> (k % 3);
    }
    // The op presenting at logical cycle L, or -1.
    auto presenter = [&](int lcyc) {
        if (lcyc < kPresent) return -1;
        const int rel = lcyc - kPresent;
        if (rel % kSpacing != 0) return -1;
        const int k = rel / kSpacing;
        return k < kOps ? k : -1;
    };

    const int last = (kOps - 1) * kSpacing + kPresent + 3;
    int lcyc = 0;
    int burst = 0;
    while (lcyc <= last) {
        const int face = (lcyc % kSpacing == 0) ? lcyc / kSpacing : -1;
        if (face >= 0 && face < kOps) {
            drive_dp(dut, ops[face], la[face], lb[face]);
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
            const LaneVec got = dispatch_tb::get_wide(dut.fx_data);
            for (int l = 0; l < kLanes; l++) {
                INFO("face lane " << l);
                REQUIRE(got.lane[l] == mul_ref(ops[on_face].op,
                                               la[on_face].lane[l],
                                               lb[on_face].lane[l]));
            }
        }
        tick(dut);
        if (frozen) {
            burst--;
        } else {
            lcyc++;
        }
    }
}

TEST_CASE("MultiplyUnit: back-to-back ops at the §4.3 spacing overlap "
          "cleanly") {
    // Two ops issued GROUPS = 8 cycles apart (the scheduler's iteration
    // spacing): warp A's last groups are still in the multiplier pipeline
    // when warp B's face cycle arrives, and warp B overwrites the capture
    // rank one cycle before warp A presents. Distinct variants prove the
    // high/low select and sideband travel with their own op.
    Vmultiply_unit dut;
    Rng rng(tb_seed() ^ 0xB2Bu);
    reset(dut);
    const LaneVec a1 = random_vec(rng);
    const LaneVec a2 = random_vec(rng);
    const LaneVec b1 = random_vec(rng);
    const LaneVec b2 = random_vec(rng);
    Bundle opA = mul_bundle(kMul);
    opA.warp = 2;
    opA.rd = 10;
    Bundle opB = mul_bundle(kMulh);
    opB.warp = 6;
    opB.rd = 20;

    drive_dp(dut, opA, a1, b1);
    tick(dut);  // face A
    idle_dp(dut);
    for (int c = 1; c < 8; c++) {
        tick(dut);
        REQUIRE(dut.fx_valid == 0);
    }
    drive_dp(dut, opB, a2, b2);
    tick(dut);  // face B (A's face + 8, the §4.3 spacing)
    idle_dp(dut);
    REQUIRE(dut.fx_valid == 0);
    tick(dut);
    REQUIRE(dut.fx_valid == 0);
    tick(dut);  // A presents during face A + 11 (ledger D1)
    REQUIRE(dut.fx_valid == 1);
    REQUIRE(dut.fx_warp == opA.warp);
    REQUIRE(dut.fx_dest == opA.rd);
    {
        const LaneVec got = dispatch_tb::get_wide(dut.fx_data);
        for (int l = 0; l < kLanes; l++) {
            INFO("op A lane " << l);
            REQUIRE(got.lane[l] == mul_ref(kMul, a1.lane[l], b1.lane[l]));
        }
    }
    for (int c = 0; c < 7; c++) {
        tick(dut);
        INFO("gap cycle " << c);
        REQUIRE(dut.fx_valid == 0);
    }
    tick(dut);  // B presents during face B + 11 (ledger D1)
    REQUIRE(dut.fx_valid == 1);
    REQUIRE(dut.fx_warp == opB.warp);
    REQUIRE(dut.fx_dest == opB.rd);
    {
        const LaneVec got = dispatch_tb::get_wide(dut.fx_data);
        for (int l = 0; l < kLanes; l++) {
            INFO("op B lane " << l);
            REQUIRE(got.lane[l] == mul_ref(kMulh, a2.lane[l], b2.lane[l]));
        }
    }
    tick(dut);
    REQUIRE(dut.fx_valid == 0);
}

TEST_CASE("MultiplyUnit: active mask rides the sideband unchanged") {
    Vmultiply_unit dut;
    Rng rng(tb_seed() ^ 0xACEu);
    reset(dut);
    Bundle b = mul_bundle(kMul);
    b.active_mask = 0x0F0F'00FFu;
    drive_dp(dut, b, random_vec(rng), random_vec(rng));
    tick(dut);
    idle_dp(dut);
    for (int c = 1; c <= kFaceToPresent; c++) {
        tick(dut);
    }
    REQUIRE(dut.fx_valid == 1);
    REQUIRE(dut.fx_mask == 0x0F0F'00FFu);
}
