// Smoke TB for multiply_unit, the NUM_LANES-lane (default 4) scalar
// multiply unit + local dispatch controller (spec §4.5/§4.6) and §4.7
// FIXED_MUL writeback client. The unit's schedule (its header ledger D1,
// user-authorized: the offset form STAGES + 2 + GROUPS - 1 at the shipped
// 4-stage wrapper = 13): the dispatch face cycle feeds lane-group 0,
// groups 1..7 drain from the capture rank on the following cycles, and
// the fx face presents the completed warp exactly 11 cycles after the face
// cycle, for exactly one non-stalled cycle. The reference is hand-derived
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
// op that raised fx_valid would collide with a bitmap-scheduled writeback;
// a high/low select not pipelined with its group would slice warp A's
// products under warp B's variant.
//
// The §4.7 writeback stall is REGISTERED: wb_stall_q high means the edge
// ending this cycle is frozen, and the freeze therefore lands one edge
// AFTER the collision that computed it. So the result rank is never held
// against the arbiter — the unfrozen edge out of a preempted present cycle
// overwrites it — and the skid rank fxs_* is what carries the preempted
// entry across the freeze. Further counterfactuals: a unit carrying only
// fx_* would lose that entry outright; a skid whose valid bit copied under
// fx_valid_q instead of unconditionally would re-present an entry the
// arbiter already consumed; a skid captured on frozen edges too would
// shift the held entry a rank per frozen cycle and drop it.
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

// Every cycle of every case below also checks the unit header's CADENCE
// claim: at the §4.3 accept spacing of GROUPS cycles a second completion
// cannot mature while a preempted one is still held, so the result rank and
// the skid rank are never valid together on this unit. It is a property of
// the occupancy, not a writeback-contract invariant (the arbiter tolerates a
// stale skid beside a fresh result), which is why the check lives here and
// not in the RTL. A violation would put two entries at a face the arbiter
// selects exactly one of, and the loser would vanish.
void tick(Vmultiply_unit& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
    if (dut.fx_valid_q != 0 && dut.fxs_valid_q != 0) {
        FAIL("both writeback ranks valid: a completion matured while a "
             "preempted one was still held");
    }
}

void reset(Vmultiply_unit& dut) {
    dut.rst_n = 0;
    dut.dp_valid_q = 0;
    dut.wb_stall_q = 0;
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
        REQUIRE(dut.fx_valid_q == 0);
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
            REQUIRE(dut.fx_valid_q == 0);
        }
        tick(dut);  // present cycle
        REQUIRE(dut.fx_valid_q == 1);
        REQUIRE(dut.fx_warp_q == b.warp);
        REQUIRE(dut.fx_dest_q == b.rd);
        REQUIRE(dut.fx_mask_q == 0xFFFF'FFFFu);
        const LaneVec got = dispatch_tb::get_wide(dut.fx_data_q);
        for (int l = 0; l < kLanes; l++) {
            INFO("variant " << v << " lane " << l);
            REQUIRE(got.lane[l] == mul_ref(v, rs1.lane[l], rs2.lane[l]));
        }
        // Exactly one non-stalled valid cycle (overwrite-is-consume, §4.7).
        tick(dut);
        REQUIRE(dut.fx_valid_q == 0);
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
        REQUIRE(dut.fx_valid_q == 1);
        const LaneVec got = dispatch_tb::get_wide(dut.fx_data_q);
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
            REQUIRE(dut.fx_valid_q == 0);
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
        REQUIRE(dut.fx_valid_q == 0);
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
    dut.wb_stall_q = 1;
    for (int s = 0; s < 4; s++) {
        tick(dut);
        REQUIRE(dut.fx_valid_q == 0);
        REQUIRE(dut.fxs_valid_q == 0);
    }
    dut.wb_stall_q = 0;
    for (int c = 4; c < kFaceToPresent; c++) {
        tick(dut);
        REQUIRE(dut.fx_valid_q == 0);
    }
    tick(dut);
    REQUIRE(dut.fx_valid_q == 1);
    const LaneVec got = dispatch_tb::get_wide(dut.fx_data_q);
    for (int l = 0; l < kLanes; l++) {
        REQUIRE(got.lane[l] == mul_ref(kMulhu, rs1.lane[l], rs2.lane[l]));
    }

    // (b) A preempted present cycle. The collision the arbiter sees at the
    // present cycle is registered, so the edge OUT of that cycle is still
    // unfrozen and overwrites the result rank; the skid rank captures on the
    // same edge and is what the arbiter reads on the frozen cycle that
    // follows. A unit whose only writeback rank were fx_* would lose the
    // entry here, and the warp would never retire.
    reset(dut);
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int c = 1; c <= kFaceToPresent; c++) {
        tick(dut);
    }
    REQUIRE(dut.fx_valid_q == 1);     // the present cycle: the LDST collision
    REQUIRE(dut.fxs_valid_q == 0);
    tick(dut);                        // the unfrozen edge out of it
    REQUIRE(dut.fx_valid_q == 0);     // overwritten — the result rank never holds
    REQUIRE(dut.fxs_valid_q == 1);
    REQUIRE(dut.fxs_warp_q == b.warp);
    REQUIRE(dut.fxs_dest_q == b.rd);
    REQUIRE(dut.fxs_mask_q == b.active_mask);
    {
        const LaneVec held = dispatch_tb::get_wide(dut.fxs_data_q);
        for (int l = 0; l < kLanes; l++) {
            INFO("skid lane " << l);
            REQUIRE(held.lane[l] == mul_ref(kMulhu, rs1.lane[l], rs2.lane[l]));
        }
    }

    // The freeze now stands: the skid rank holds the entry, unchanged, for
    // as long as the domain is frozen — this is the cycle window on which
    // the arbiter drains it.
    dut.wb_stall_q = 1;
    for (int s = 0; s < 5; s++) {
        tick(dut);
        REQUIRE(dut.fxs_valid_q == 1);
        REQUIRE(dut.fx_valid_q == 0);
        REQUIRE(dut.fxs_dest_q == b.rd);
        const LaneVec held = dispatch_tb::get_wide(dut.fxs_data_q);
        REQUIRE(held.lane[7] == mul_ref(kMulhu, rs1.lane[7], rs2.lane[7]));
    }

    // The first unfrozen edge after it copies an EMPTY result rank, and the
    // valid copy is unconditional: a skid that copied its valid only under
    // fx_valid_q would stand here forever and be drained a second time.
    dut.wb_stall_q = 0;
    tick(dut);
    REQUIRE(dut.fxs_valid_q == 0);
    REQUIRE(dut.fx_valid_q == 0);
}

TEST_CASE("MultiplyUnit: a result held only in the skid rank is still "
          "occupancy (§4.5 panic drain)") {
    // The unit header's panic-drain query is dr_act_q || s1_v_q || s2_v_q ||
    // s3_v_q || fx_valid_q || fxs_valid_q. This case builds the state where
    // every term but the last is provably zero — one op, long since drained,
    // its result preempted into the skid rank — and requires the entry to
    // stand there. An occupancy query that ORed only the pipeline ranks and
    // the result rank would call the unit idle with a writeback still owed a
    // port cycle, and the §4.8 drain would tear the SM down over it.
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
    REQUIRE(dut.fx_valid_q == 1);
    tick(dut);                        // preempted: the entry moves to the skid
    REQUIRE(dut.fx_valid_q == 0);
    REQUIRE(dut.fxs_valid_q == 1);

    dut.wb_stall_q = 1;
    for (int s = 0; s < 8; s++) {
        tick(dut);
        INFO("frozen cycle " << s);
        REQUIRE(dut.fxs_valid_q == 1);   // the unit is NOT drained
        REQUIRE(dut.fxs_warp_q == b.warp);
        REQUIRE(dut.fxs_dest_q == b.rd);
        REQUIRE(dut.fx_valid_q == 0);
    }
    dut.wb_stall_q = 0;
    tick(dut);
    REQUIRE(dut.fxs_valid_q == 0);       // now, and only now, the unit is idle
}

TEST_CASE("MultiplyUnit: the two writeback ranks never coincide at the §4.3 "
          "accept spacing under random freeze bursts") {
    // The cadence claim of the unit header, driven at the tightest spacing
    // the scheduler's iteration countdown allows (GROUPS = 8) with random
    // freezes of 1-3 cycles laid over it. Because the whole unit freezes
    // together, both writeback faces are pure functions of LOGICAL time —
    // the count of unfrozen cycles — so this case also pins the schedule:
    // op k presents on fx_* at logical face + 11 (ledger D1) and stands on
    // fxs_* at logical face + 12, whatever the freezes did to real time. The
    // face is held verbatim across frozen cycles, exactly as the operand
    // collector holds it.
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
        // Both faces, checked as equalities against logical time.
        const int on_fx = presenter(lcyc);
        const int on_skid = presenter(lcyc - 1);
        INFO("logical cycle " << lcyc);
        REQUIRE(dut.fx_valid_q == (on_fx >= 0 ? 1 : 0));
        REQUIRE(dut.fxs_valid_q == (on_skid >= 0 ? 1 : 0));
        if (on_fx >= 0) {
            REQUIRE(dut.fx_warp_q == ops[on_fx].warp);
            REQUIRE(dut.fx_dest_q == ops[on_fx].rd);
            REQUIRE(dut.fx_mask_q == ops[on_fx].active_mask);
            const LaneVec got = dispatch_tb::get_wide(dut.fx_data_q);
            for (int l = 0; l < kLanes; l++) {
                INFO("fx lane " << l);
                REQUIRE(got.lane[l] == mul_ref(ops[on_fx].op,
                                               la[on_fx].lane[l],
                                               lb[on_fx].lane[l]));
            }
        }
        if (on_skid >= 0) {
            REQUIRE(dut.fxs_warp_q == ops[on_skid].warp);
            REQUIRE(dut.fxs_dest_q == ops[on_skid].rd);
            REQUIRE(dut.fxs_mask_q == ops[on_skid].active_mask);
            const LaneVec got = dispatch_tb::get_wide(dut.fxs_data_q);
            for (int l = 0; l < kLanes; l++) {
                INFO("fxs lane " << l);
                REQUIRE(got.lane[l] == mul_ref(ops[on_skid].op,
                                               la[on_skid].lane[l],
                                               lb[on_skid].lane[l]));
            }
        }
        if (burst == 0 && rng.below(5) == 0) {
            burst = 1 + static_cast<int>(rng.below(3));
        }
        const bool frozen = burst > 0;
        dut.wb_stall_q = frozen ? 1 : 0;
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
        REQUIRE(dut.fx_valid_q == 0);
    }
    drive_dp(dut, opB, a2, b2);
    tick(dut);  // face B (A's face + 8, the §4.3 spacing)
    idle_dp(dut);
    REQUIRE(dut.fx_valid_q == 0);
    tick(dut);
    REQUIRE(dut.fx_valid_q == 0);
    tick(dut);  // A presents during face A + 11 (ledger D1)
    REQUIRE(dut.fx_valid_q == 1);
    REQUIRE(dut.fx_warp_q == opA.warp);
    REQUIRE(dut.fx_dest_q == opA.rd);
    {
        const LaneVec got = dispatch_tb::get_wide(dut.fx_data_q);
        for (int l = 0; l < kLanes; l++) {
            INFO("op A lane " << l);
            REQUIRE(got.lane[l] == mul_ref(kMul, a1.lane[l], b1.lane[l]));
        }
    }
    for (int c = 0; c < 7; c++) {
        tick(dut);
        INFO("gap cycle " << c);
        REQUIRE(dut.fx_valid_q == 0);
    }
    tick(dut);  // B presents during face B + 11 (ledger D1)
    REQUIRE(dut.fx_valid_q == 1);
    REQUIRE(dut.fx_warp_q == opB.warp);
    REQUIRE(dut.fx_dest_q == opB.rd);
    {
        const LaneVec got = dispatch_tb::get_wide(dut.fx_data_q);
        for (int l = 0; l < kLanes; l++) {
            INFO("op B lane " << l);
            REQUIRE(got.lane[l] == mul_ref(kMulh, a2.lane[l], b2.lane[l]));
        }
    }
    tick(dut);
    REQUIRE(dut.fx_valid_q == 0);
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
    REQUIRE(dut.fx_valid_q == 1);
    REQUIRE(dut.fx_mask_q == 0x0F0F'00FFu);
}
