// tb_divide_unit — smoke TB for the narrow iterative divide unit + its local
// dispatch controller (rtl/core/divide_unit.sv), the mechanical
// per-new-module gate while the unit's settle-first exploration window is
// OPEN (rtl/CLAUDE.md § Test-authoring timing).
//
// References are hand-derived from the spec, never from the DUT or the sim:
// the RV32M value rules (§2.1 — truncating signed division, DIV/0 -> -1,
// REM/0 -> dividend, INT_MIN/-1 -> {INT_MIN, 0}), the §4.6 narrow group
// schedule (4 lanes, 8 sequential lane-groups; k_g = clamp(max over the
// group's ACTIVE lanes of msb(|dividend|)+1, 1, 32), divisor-independent;
// groups with no active lane skipped; K = sum over active groups of
// (k_g + 2), degenerating to 3 with no active lane), and the §4.6/§4.7
// no-overlap schedule (face at issue+2, then the dedicated operand-SELECT
// cycle; dv_valid_q presents K + 3 ticks after the face; busy_q spans the
// face's next tick through the drain — an x0 op: through its last FIXUP,
// K + 1 ticks; the reserved slot is issue+277, i.e. dv_due_q rises exactly
// 275 ticks after the face, and the worst case K = 272 arrives already
// due).
//
// THE FREEZE PIN (§4.7). `wb_stall_q` is the arbiter's REGISTERED stall: the
// level means "the edge ending THIS cycle is frozen", and it gates every
// register in the unit EXCEPT the arbiter's grant clear. `dv_take` is
// therefore legal on a frozen cycle — a due divide that lost its reserved
// slot, or an opportunistic drain on the cycle after a collision — and
// dv_valid_q / dv_due_q / busy_q clear on it whatever the freeze says. The
// driver honours the two contracts the unit has no guard for: it never
// presents a DIVIDE face while busy_q stands (the §4.3 issue gate), and never
// asserts dv_take unless dv_valid_q does.
//
// Hazards guarded as counterfactuals:
//   - a warp-wide iteration count (charging every group the warp max) would
//     miss the mixed-group latency checks; a divisor-DEPENDENT count would
//     miss the exact-K ladder;
//   - a unit that counted INACTIVE lanes in a group's max — or charged a
//     fully-inactive group at all — would run long on the masked scenarios;
//   - a unit with completion overlap (busy dropping while a result is
//     buffered) would fail the no-overlap busy probes;
//   - a due bit off by one cycle (a deadline counter loaded at the push
//     instead of the face, or advancing on frozen cycles) would miss the
//     reserved-slot checks, plain and under freeze bursts;
//   - a grant clear gated by the freeze would leave the drained result
//     standing and re-present it on the following cycle — a double drain, and
//     a busy_q that never falls — which the frozen-grant cases catch at the
//     grant edge and on every cycle after it;
//   - the converse, an exemption drawn wider than the grant clear, would let
//     the dispatch face or the deadline counter advance on a frozen cycle:
//     the held-face case pins the capture to the thaw edge and measures the
//     reserved slot from there;
//   - a deadline counter that kept running under an emptied completion slot
//     would raise a phantom due at the drained op's old slot;
//   - a datapath with a special case for INT_MIN or divide-by-zero wired
//     into the WRONG variant would fail the corner sweep's cross-variant
//     placement.
#include "catch.hpp"

#include "Vdivide_unit.h"
#include "verilated.h"

#include "dispatch_tb_common.h"

#include <cstdint>
#include <vector>

namespace {

using dispatch_tb::Bundle;
using dispatch_tb::LaneVec;
using dispatch_tb::Unit;

constexpr uint32_t kOpDiv = 0;   // §4.5 DIVIDE op[1:0]: DIV 00, DIVU 01,
constexpr uint32_t kOpDivu = 1;  // REM 10, REMU 11 (RV32M funct3[1:0])
constexpr uint32_t kOpRem = 2;
constexpr uint32_t kOpRemu = 3;

// §4.6 narrow-datapath geometry (dispatch_pkg DIV_LANES / DIV_GROUPS /
// DIV_WC_COMPUTE).
constexpr int kDivLanes = 4;
constexpr int kDivGroups = 8;
constexpr int kWorstCompute = kDivGroups * (32 + 2);   // 272

// dv_valid_q presents K + kValidLag ticks after the face (the face cycle
// itself, the operand-SELECT cycle, and the PUSH stage).
constexpr int kValidLag = 3;
// The reserved slot: dv_due_q rises exactly this many ticks after the face
// (= issue + 277 with the face at issue + 2).
constexpr int kFaceToDue = kWorstCompute + 3;          // 275

uint32_t tb_seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : 0xD1D2u;
}

void tick(Vdivide_unit& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

void reset(Vdivide_unit& dut) {
    dut.rst_n = 0;
    dut.dp_valid_q = 0;
    dut.dv_take = 0;
    dut.wb_stall_q = 0;
    tick(dut);
    tick(dut);
    dut.rst_n = 1;
}

void drive_dp(Vdivide_unit& dut, const Bundle& b, const LaneVec& rs1,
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

void idle_dp(Vdivide_unit& dut) { dut.dp_valid_q = 0; }

Bundle div_bundle(uint32_t op, uint32_t warp, uint32_t rd, uint32_t mask) {
    Bundle b;
    b.unit = Unit::kDivide;
    b.op = op;
    b.warp = warp;
    b.has_rd = true;
    b.rd = rd;
    b.active_mask = mask;
    return b;
}

// RV32M division, by hand from spec §2.1 (introduction bullets: DIV/0 -> all
// ones, REM/0 -> dividend, INT_MIN/-1 -> {INT_MIN, 0}; quotients truncate
// toward zero).
uint32_t div_ref(uint32_t op, uint32_t a, uint32_t b) {
    const bool is_rem = (op & 2u) != 0;
    const bool is_unsigned = (op & 1u) != 0;
    if (is_unsigned) {
        if (b == 0) {
            return is_rem ? a : 0xFFFFFFFFu;
        }
        return is_rem ? (a % b) : (a / b);
    }
    const int32_t sa = static_cast<int32_t>(a);
    const int32_t sb = static_cast<int32_t>(b);
    if (sb == 0) {
        return is_rem ? a : 0xFFFFFFFFu;
    }
    if (sa == INT32_MIN && sb == -1) {
        return is_rem ? 0u : static_cast<uint32_t>(INT32_MIN);
    }
    return is_rem ? static_cast<uint32_t>(sa % sb)
                  : static_cast<uint32_t>(sa / sb);
}

// One lane's §4.6 early-out count: msb(|dividend|)+1 (signed variants take
// the magnitude, |INT_MIN| = 2^31 -> 32); a zero dividend counts 1.
int lane_k(uint32_t op, uint32_t raw) {
    const bool is_unsigned = (op & 1u) != 0;
    uint64_t mag = raw;
    if (!is_unsigned && static_cast<int32_t>(raw) < 0) {
        mag = static_cast<uint64_t>(
            -static_cast<int64_t>(static_cast<int32_t>(raw)));
    }
    if (mag == 0) return 1;
    int k = 1;
    while ((mag >> k) != 0) k++;
    return k > 32 ? 32 : k;
}

// The §4.6 per-warp compute count K: each lane-group with an active lane
// charges clamp(max over its active lanes, 1, 32) + 2 (INIT + iterations +
// FIXUP); a group with no active lane is skipped; a warp with none
// degenerates to K = 3.
int K_of(uint32_t op, const LaneVec& rs1, uint32_t mask) {
    int K = 0;
    for (int g = 0; g < kDivGroups; g++) {
        int kg = 0;
        bool active = false;
        for (int j = 0; j < kDivLanes; j++) {
            const int lane = g * kDivLanes + j;
            if (((mask >> lane) & 1u) == 0) continue;
            active = true;
            const int lk = lane_k(op, rs1.lane[lane]);
            if (lk > kg) kg = lk;
        }
        if (active) K += (kg < 1 ? 1 : kg) + 2;
    }
    return K == 0 ? 3 : K;
}

// Drives one op's face cycle, then ticks until dv_valid_q, requiring it to
// rise after exactly K + kValidLag ticks — with busy_q held HIGH throughout
// (the §4.6 no-overlap occupancy) — and returns the presented lane data.
// `take_at_once` clears the slot the first presenting cycle (the §4.7
// opportunistic drain) and requires busy to fall with it.
LaneVec run_one(Vdivide_unit& dut, const Bundle& b, const LaneVec& rs1,
                const LaneVec& rs2, bool take_at_once = true) {
    const int K = K_of(b.op, rs1, b.active_mask);
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int t = 1; t < K + kValidLag; t++) {
        INFO("tick " << t << " of K=" << K << " (+lag)");
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.busy_q == 1);
        tick(dut);
    }
    REQUIRE(dut.dv_valid_q == 1);
    REQUIRE(dut.busy_q == 1);                 // buffered result holds the unit
    REQUIRE(dut.dv_warp_q == b.warp);
    REQUIRE(dut.dv_dest_q == b.rd);
    REQUIRE(dut.dv_mask_q == b.active_mask);
    const LaneVec out = dispatch_tb::get_wide(dut.dv_data_q);
    if (take_at_once) {
        dut.dv_take = 1;
        tick(dut);
        dut.dv_take = 0;
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.busy_q == 0);             // ...until the drain frees it
    }
    return out;
}

void check_lanes(uint32_t op, const LaneVec& rs1, const LaneVec& rs2,
                 uint32_t mask, const LaneVec& out) {
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        if (((mask >> lane) & 1u) == 0) continue;
        INFO("op " << op << " lane " << lane << ": "
             << rs1.lane[lane] << " / " << rs2.lane[lane]);
        REQUIRE(out.lane[lane] == div_ref(op, rs1.lane[lane], rs2.lane[lane]));
    }
}

}  // namespace

TEST_CASE("DivideUnit: reset leaves the unit idle", "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);
    for (int t = 0; t < 40; t++) {
        tick(dut);
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.dv_due_q == 0);
        REQUIRE(dut.busy_q == 0);
    }
}

TEST_CASE("DivideUnit: all four variants — values, exact-K latency, corners",
          "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);
    dispatch_tb::Rng rng(tb_seed() ^ 0xD117u);

    // The RV32M corner pairs, placed rotating across lanes so a lane- or
    // group-position special case cannot hide; every pair runs under every
    // variant.
    const std::vector<std::pair<uint32_t, uint32_t>> corners = {
        {0x80000000u, 0xFFFFFFFFu},   // INT_MIN / -1 (signed overflow corner)
        {0x80000000u, 1u},            // INT_MIN / 1
        {0x80000000u, 0x80000000u},
        {7u, 0u},                     // divide by zero, positive dividend
        {0x80000000u, 0u},            // divide by zero, INT_MIN dividend
        {0u, 0u},                     // zero / zero
        {0u, 5u},                     // zero dividend (the k = 1 floor)
        {1u, 1u},
        {0xFFFFFFFFu, 1u},            // -1 or UINT_MAX dividend
        {0xFFFFFFFFu, 2u},
        {0xFFFFFFF9u, 3u},            // -7 / 3
        {7u, 0xFFFFFFFDu},            // 7 / -3
        {0xFFFFFFF9u, 0xFFFFFFFDu},   // -7 / -3
        {1u, 0xFFFFFFFFu},            // 1 / -1 (or 1 / UINT_MAX)
    };

    for (uint32_t op : {kOpDiv, kOpDivu, kOpRem, kOpRemu}) {
        for (int rot = 0; rot < 3; rot++) {
            LaneVec rs1;
            LaneVec rs2;
            for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
                const size_t ci = (static_cast<size_t>(lane) + 7u * rot)
                                  % corners.size();
                if (lane < static_cast<int>(corners.size())) {
                    rs1.lane[(lane + rot * 11) % dispatch_tb::kLanes] =
                        corners[ci].first;
                    rs2.lane[(lane + rot * 11) % dispatch_tb::kLanes] =
                        corners[ci].second;
                } else {
                    rs1.lane[(lane + rot * 11) % dispatch_tb::kLanes] = rng.next();
                    rs2.lane[(lane + rot * 11) % dispatch_tb::kLanes] = rng.next();
                }
            }
            const Bundle b = div_bundle(op, rng.below(8), 1 + rng.below(31),
                                        0xFFFFFFFFu);
            const LaneVec out = run_one(dut, b, rs1, rs2);
            check_lanes(op, rs1, rs2, 0xFFFFFFFFu, out);
        }
    }

    // Pure random soak on top of the corner rotations.
    for (int i = 0; i < 12; i++) {
        const uint32_t op = rng.below(4);
        LaneVec rs1;
        LaneVec rs2;
        for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
            rs1.lane[lane] = rng.next() >> rng.below(33);
            rs2.lane[lane] = rng.next() >> rng.below(33);
        }
        const Bundle b = div_bundle(op, rng.below(8), 1 + rng.below(31),
                                    0xFFFFFFFFu);
        const LaneVec out = run_one(dut, b, rs1, rs2);
        check_lanes(op, rs1, rs2, 0xFFFFFFFFu, out);
    }
}

TEST_CASE("DivideUnit: each lane-group charges its own maximum — the group "
          "schedule is exact and divisor-independent", "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);

    for (int k : {1, 2, 3, 8, 17, 31, 32}) {
        // Lane 5 (group 1) carries the msb that sets ITS group's k_g; every
        // other lane's dividend is 1 (k = 1), so K = 7*(1+2) + (k+2) =
        // k + 23. A warp-wide schedule would charge 8*(k+2); a
        // divisor-dependent count would finish early against the huge
        // divisors. run_one requires the exact K.
        LaneVec rs1;
        LaneVec rs2;
        for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
            rs1.lane[lane] = 1;
            rs2.lane[lane] = 0xFFFFFFFFu;
        }
        rs1.lane[5] = (k == 1) ? 0u : (1u << (k - 1));
        const Bundle b = div_bundle(kOpDivu, 2, 7, 0xFFFFFFFFu);
        REQUIRE(K_of(b.op, rs1, b.active_mask) == k + 23);
        const LaneVec out = run_one(dut, b, rs1, rs2);   // exact-K inside
        check_lanes(b.op, rs1, rs2, b.active_mask, out);
    }

    // The signed magnitude rule: dividend -1 has magnitude 1 -> k = 1 per
    // group under DIV (K = 24), but 32 under DIVU (raw 0xFFFFFFFF, K = 272).
    {
        LaneVec rs1;
        LaneVec rs2;
        for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
            rs1.lane[lane] = 0xFFFFFFFFu;
            rs2.lane[lane] = 3u;
        }
        REQUIRE(K_of(kOpDiv, rs1, 0xFFFFFFFFu) == 24);
        REQUIRE(K_of(kOpDivu, rs1, 0xFFFFFFFFu) == kWorstCompute);
        const LaneVec sgn = run_one(dut, div_bundle(kOpDiv, 1, 3, 0xFFFFFFFFu),
                                    rs1, rs2);
        check_lanes(kOpDiv, rs1, rs2, 0xFFFFFFFFu, sgn);
        const LaneVec uns = run_one(dut, div_bundle(kOpDivu, 1, 3, 0xFFFFFFFFu),
                                    rs1, rs2);
        check_lanes(kOpDivu, rs1, rs2, 0xFFFFFFFFu, uns);
    }
}

TEST_CASE("DivideUnit: fully-inactive lane-groups are skipped at zero cost",
          "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);
    dispatch_tb::Rng rng(tb_seed() ^ 0x6A0Bu);

    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 0xFFFFFFFFu;    // a stale lane would force k_g = 32
        rs2.lane[lane] = 3u;
    }

    // Group 0 alone (lanes 0..3), dividend 9 -> k_0 = 4 -> K = 6. Seven
    // skipped groups full of worst-case stale dividends must cost nothing.
    for (int lane = 0; lane < kDivLanes; lane++) rs1.lane[lane] = 9u;
    {
        const Bundle b = div_bundle(kOpDivu, 4, 9, 0x0000000Fu);
        REQUIRE(K_of(b.op, rs1, b.active_mask) == 6);
        const LaneVec out = run_one(dut, b, rs1, rs2);   // exact K = 6 inside
        check_lanes(b.op, rs1, rs2, b.active_mask, out);
    }

    // A single active lane in a HIGH group (lane 30, group 7) costs that one
    // group alone — group position does not change the cost.
    rs1.lane[30] = 100u;                 // msb 6 -> k_7 = 7 -> K = 9
    {
        const Bundle b = div_bundle(kOpDivu, 5, 10, 1u << 30);
        REQUIRE(K_of(b.op, rs1, b.active_mask) == 9);
        const LaneVec out = run_one(dut, b, rs1, rs2);
        check_lanes(b.op, rs1, rs2, b.active_mask, out);
    }

    // The degenerate warp: NO active lane. Both models special-case this to
    // one idle group (K = 3 — INIT + the single floor iterate + FIXUP), and
    // nothing else pins that they agree: the op must present (rd != x0
    // reserved a slot) at exactly K + 2 = 5 ticks with an all-zero mask.
    {
        const Bundle b = div_bundle(kOpDiv, 6, 11, 0x00000000u);
        REQUIRE(K_of(b.op, rs1, b.active_mask) == 3);
        (void)run_one(dut, b, rs1, rs2);   // exact K = 3 + sideband inside
    }

    // Sparse masks across random operands: exact-K and values throughout.
    for (int i = 0; i < 6; i++) {
        uint32_t mask = rng.next() & rng.next();   // sparse-ish
        if (mask == 0) mask = 0x00010001u;
        LaneVec a;
        LaneVec d;
        for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
            a.lane[lane] = rng.next() >> rng.below(28);
            d.lane[lane] = rng.next();
        }
        const Bundle b = div_bundle(rng.below(4), rng.below(8),
                                    1 + rng.below(31), mask);
        const LaneVec out = run_one(dut, b, a, d);
        check_lanes(b.op, a, d, mask, out);
    }
}

TEST_CASE("DivideUnit: an inactive lane's stale dividend does not lengthen "
          "its group", "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);

    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 9u;         // msb 3 -> k_g = 4 for active groups
        rs2.lane[lane] = 2u;
    }
    rs1.lane[20] = 0xFFFFFFFFu;      // stale lane in group 5: msb 31 would
                                     // force k_5 = 32 (K 48 -> 76)
    const uint32_t mask = 0xFFFFFFFFu & ~(1u << 20);
    const Bundle b = div_bundle(kOpDivu, 4, 9, mask);
    REQUIRE(K_of(b.op, rs1, mask) == 48);
    const LaneVec out = run_one(dut, b, rs1, rs2);   // exact K = 48 inside
    check_lanes(b.op, rs1, rs2, mask, out);
    REQUIRE(dut.dv_valid_q == 0);
}

TEST_CASE("DivideUnit: the reserved slot — dv_due_q rises exactly 275 ticks "
          "after the face", "[rtl][divide]") {
    // A short (K = 24) result buffers for the full window: due must stay low
    // through tick 274 and rise at tick 275 (= issue+277 with the face at
    // issue+2) — with busy_q held the whole time (no completion overlap).
    Vdivide_unit dut;
    reset(dut);

    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 1u;
        rs2.lane[lane] = 1u;
    }
    const Bundle b = div_bundle(kOpDivu, 3, 11, 0xFFFFFFFFu);
    constexpr int kK = 24;                   // 8 groups * (1 + 2)
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int t = 1; t < kK + kValidLag; t++) {
        REQUIRE(dut.dv_valid_q == 0);        // the group schedule + push
        REQUIRE(dut.busy_q == 1);
        tick(dut);
    }
    REQUIRE(dut.dv_valid_q == 1);            // presents at tick 27
    for (int t = kK + kValidLag; t < kFaceToDue; t++) {
        INFO("tick " << t);
        REQUIRE(dut.dv_valid_q == 1);
        REQUIRE(dut.dv_due_q == 0);
        REQUIRE(dut.busy_q == 1);            // no-overlap busy (§4.6)
        tick(dut);
    }
    REQUIRE(dut.dv_due_q == 1);              // tick 275: the reserved slot
    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    REQUIRE(dut.dv_valid_q == 0);
    REQUIRE(dut.dv_due_q == 0);
    REQUIRE(dut.busy_q == 0);
}

TEST_CASE("DivideUnit: the K = 272 worst case arrives already due",
          "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);

    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 0x80000000u | (tb_seed() ^ (7919u * lane));
        rs2.lane[lane] = 3u + 2u * lane;
    }
    const Bundle b = div_bundle(kOpDivu, 6, 20, 0xFFFFFFFFu);
    REQUIRE(K_of(b.op, rs1, b.active_mask) == kWorstCompute);
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int t = 1; t < kFaceToDue; t++) {
        INFO("tick " << t);
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.busy_q == 1);            // the whole group schedule
        tick(dut);
    }
    REQUIRE(dut.dv_valid_q == 1);            // tick 275 = the reserved slot,
    REQUIRE(dut.dv_due_q == 1);              // presented due on arrival
    const LaneVec out = dispatch_tb::get_wide(dut.dv_data_q);
    check_lanes(b.op, rs1, rs2, b.active_mask, out);
    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    REQUIRE(dut.dv_valid_q == 0);
    REQUIRE(dut.busy_q == 0);
}

TEST_CASE("DivideUnit: no completion overlap — the unit stays busy until the "
          "drain, and the next op runs clean after it", "[rtl][divide]") {
    // A K = 24 divide completes and sits buffered: busy_q must hold (a
    // second face would clobber the slot — the scheduler's §4.3 busy gate is
    // what makes overlap impossible). After the drain the next divide runs
    // with its own exact schedule and values.
    Vdivide_unit dut;
    reset(dut);
    dispatch_tb::Rng rng(tb_seed() ^ 0xF1F0u);

    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = rng.below(2);       // k = 1 dividends -> K = 24
        rs2.lane[lane] = rng.next();
    }
    const Bundle b0 = div_bundle(kOpRemu, 1, 5, 0xFFFFFFFFu);
    drive_dp(dut, b0, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int t = 1; t < 24 + kValidLag; t++) {
        REQUIRE(dut.busy_q == 1);
        tick(dut);
    }
    REQUIRE(dut.dv_valid_q == 1);

    // Hold the take back for a long window: busy must not drop for a single
    // cycle while the result waits (an overlap design frees here).
    for (int t = 0; t < 60; t++) {
        REQUIRE(dut.busy_q == 1);
        REQUIRE(dut.dv_valid_q == 1);
        REQUIRE(dut.dv_warp_q == b0.warp);
        tick(dut);
    }
    const LaneVec out0 = dispatch_tb::get_wide(dut.dv_data_q);
    check_lanes(b0.op, rs1, rs2, 0xFFFFFFFFu, out0);
    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    REQUIRE(dut.dv_valid_q == 0);
    REQUIRE(dut.busy_q == 0);

    // The successor (different warp/dest/operands) runs the full contract.
    LaneVec a1;
    LaneVec d1;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        a1.lane[lane] = rng.next() >> rng.below(24);
        d1.lane[lane] = rng.next();
    }
    const Bundle b1 = div_bundle(kOpDiv, 2, 6, 0xFFFFFFFFu);
    const LaneVec out1 = run_one(dut, b1, a1, d1);
    check_lanes(b1.op, a1, d1, 0xFFFFFFFFu, out1);
}

TEST_CASE("DivideUnit: an x0-destined divide computes but presents nothing",
          "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);

    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 0x00010000u;    // k = 17 per group -> K = 152
        rs2.lane[lane] = 3u;
    }
    constexpr int kK = 8 * (17 + 2);
    Bundle b = div_bundle(kOpDiv, 5, 0, 0xFFFFFFFFu);   // rd = x0
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    // Busy spans the compute occupancy exactly (K + 1 ticks after the
    // face's next tick — the SELECT cycle included), then frees WITHOUT ever
    // presenting: no push, no due.
    for (int t = 1; t <= kK + 1; t++) {
        INFO("tick " << t);
        REQUIRE(dut.busy_q == 1);
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.dv_due_q == 0);
        tick(dut);
    }
    for (int t = kK + 2; t <= kK + 12; t++) {
        REQUIRE(dut.busy_q == 0);
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.dv_due_q == 0);
        tick(dut);
    }

    // And the same for has_rd = false (short K = 24 operands this time).
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 1u;
    }
    b.has_rd = false;
    b.rd = 9;
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int t = 1; t <= 40; t++) {
        tick(dut);
        REQUIRE(dut.dv_valid_q == 0);
    }
    REQUIRE(dut.busy_q == 0);
}

TEST_CASE("DivideUnit: non-DIVIDE face traffic is ignored", "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);

    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 0xDEADBEEFu;
        rs2.lane[lane] = 0x12345678u;
    }
    for (Unit u : {Unit::kAlu, Unit::kMultiply, Unit::kLdst, Unit::kSfu,
                   Unit::kTensor, Unit::kCopy}) {
        Bundle b = div_bundle(kOpDiv, 2, 8, 0xFFFFFFFFu);
        b.unit = u;
        drive_dp(dut, b, rs1, rs2);
        tick(dut);
        idle_dp(dut);
        for (int t = 0; t < 36; t++) {
            tick(dut);
            REQUIRE(dut.dv_valid_q == 0);
            REQUIRE(dut.busy_q == 0);
        }
    }
}

TEST_CASE("DivideUnit: a freeze burst is invisible to the result and shifts "
          "the schedule by exactly its length", "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);
    dispatch_tb::Rng rng(tb_seed() ^ 0x57A17u);

    // Mid-size operands (k = 21..32 per group) under a PARTIAL mask so the
    // freeze crosses INIT/ITERATE/FIXUP boundaries of several groups.
    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = rng.next() | 0x00100000u;
        rs2.lane[lane] = rng.next();
    }
    const uint32_t mask = 0x0F0FF0F3u;
    const Bundle b = div_bundle(kOpRem, 7, 30, mask);
    const int K = K_of(b.op, rs1, mask);

    // Mid-compute freeze: freeze bursts must hold every register — the op
    // still presents after exactly K + kValidLag NON-FROZEN ticks, with
    // correct data, and busy_q holds through the bursts.
    drive_dp(dut, b, rs1, rs2);
    int unfrozen = 1;
    tick(dut);
    idle_dp(dut);
    while (unfrozen < K + kValidLag) {
        if (rng.below(3) == 0) {
            dut.wb_stall_q = 1;
            const int burst = 1 + static_cast<int>(rng.below(4));
            for (int s = 0; s < burst; s++) {
                tick(dut);
                REQUIRE(dut.dv_valid_q == 0);
                REQUIRE(dut.busy_q == 1);
            }
            dut.wb_stall_q = 0;
        }
        REQUIRE(dut.dv_valid_q == 0);
        tick(dut);
        unfrozen++;
    }
    REQUIRE(dut.dv_valid_q == 1);
    const LaneVec out = dispatch_tb::get_wide(dut.dv_data_q);
    check_lanes(b.op, rs1, rs2, mask, out);

    // Post-compute freeze across the due window: the reserved-slot counter
    // freezes with the bitmap (§4.7), so due arrives after 274 NON-FROZEN
    // ticks from the face — the buffered result and its deadline hold
    // through bursts.
    int due_ticks = K + kValidLag;      // non-frozen ticks elapsed so far
    while (due_ticks < kFaceToDue) {
        if (rng.below(4) == 0) {
            dut.wb_stall_q = 1;
            const int burst = 1 + static_cast<int>(rng.below(5));
            for (int s = 0; s < burst; s++) {
                tick(dut);
                REQUIRE(dut.dv_due_q == 0);
            }
            dut.wb_stall_q = 0;
        }
        REQUIRE(dut.dv_due_q == 0);
        tick(dut);
        due_ticks++;
    }
    REQUIRE(dut.dv_due_q == 1);

    // A freeze ON the due cycle (an LDST preemption, §4.7): due and the
    // result hold. Here the grant is taken on the first non-frozen cycle; the
    // frozen-grant cases below take the other branch of §4.7's exemption.
    dut.wb_stall_q = 1;
    for (int s = 0; s < 3; s++) {
        tick(dut);
        REQUIRE(dut.dv_valid_q == 1);
        REQUIRE(dut.dv_due_q == 1);
    }
    dut.wb_stall_q = 0;
    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    REQUIRE(dut.dv_valid_q == 0);
    REQUIRE(dut.dv_due_q == 0);
    REQUIRE(dut.busy_q == 0);
}

namespace {

// A K = 24 divide (every lane's dividend 1) driven to its presenting cycle
// and left standing there, undrained. The shared setup for the frozen-grant
// cases below.
LaneVec present_short_divide(Vdivide_unit& dut, const Bundle& b) {
    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 1u;
        rs2.lane[lane] = 1u;
    }
    REQUIRE(K_of(b.op, rs1, b.active_mask) == 24);
    const LaneVec out = run_one(dut, b, rs1, rs2, /*take_at_once=*/false);
    check_lanes(b.op, rs1, rs2, b.active_mask, out);
    return out;
}

}  // namespace

TEST_CASE("DivideUnit: a grant on a FROZEN cycle clears the completion slot, "
          "and the slot never re-presents", "[rtl][divide]") {
    // §4.7: with the stall REGISTERED, the arbiter can grant this unit on a
    // cycle the whole freeze domain is holding — so the grant clear is exempt
    // from the freeze. The counterfactual is a gated clear: the drained result
    // would still stand on the next cycle, be granted a second time, and leave
    // busy_q asserted forever behind it (§4.3's issue gate would never release
    // the warp). Every assertion below is on the exempt path — a clear that
    // waited for the thaw fails at the grant edge.
    Vdivide_unit dut;
    reset(dut);

    const Bundle b = div_bundle(kOpDivu, 2, 12, 0xFFFFFFFFu);
    (void)present_short_divide(dut, b);
    REQUIRE(dut.dv_due_q == 0);          // 27 ticks in: nowhere near the slot

    // The grant lands ON a frozen cycle.
    dut.wb_stall_q = 1;
    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    REQUIRE(dut.dv_valid_q == 0);
    REQUIRE(dut.dv_due_q == 0);
    REQUIRE(dut.busy_q == 0);            // the unit is free while still frozen

    // The double-drain guard: the slot must stay empty for the rest of the
    // freeze (a clear merely DEFERRED to the thaw shows up as a re-present
    // there) and across the thaw itself.
    for (int t = 0; t < 6; t++) {
        INFO("frozen cycle after the grant: " << t);
        tick(dut);
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.dv_due_q == 0);
        REQUIRE(dut.busy_q == 0);
    }
    dut.wb_stall_q = 0;
    for (int t = 0; t < 8; t++) {
        INFO("thawed cycle after the grant: " << t);
        tick(dut);
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.dv_due_q == 0);
        REQUIRE(dut.busy_q == 0);
    }
}

TEST_CASE("DivideUnit: a due divide held across a multi-cycle freeze stays due "
          "and is granted exactly once", "[rtl][divide]") {
    // The SATURATED TAIL of the reserved-slot counter (§4.6). A due divide can
    // lose its slot — to an LDST source, or to a fixed result the arbiter is
    // draining from its skid rank — so dv_due_q has to be a LEVEL that stands
    // until the grant arrives, frozen cycles and unfrozen ones alike, rather
    // than a one-shot pulse on the reserved cycle. The grant then lands
    // mid-freeze and must end the presentation for good.
    Vdivide_unit dut;
    reset(dut);

    const Bundle b = div_bundle(kOpDivu, 3, 14, 0xFFFFFFFFu);
    (void)present_short_divide(dut, b);

    // Tick out to the reserved slot: due must not arrive early.
    for (int t = 24 + kValidLag; t < kFaceToDue; t++) {
        INFO("tick " << t);
        REQUIRE(dut.dv_due_q == 0);
        tick(dut);
    }
    REQUIRE(dut.dv_due_q == 1);

    // Past the slot, UNFROZEN and ungranted: the counter is saturated at zero
    // and due re-asserts on every edge (a counter that wrapped, or a due bit
    // built as a pulse, drops it here).
    for (int t = 0; t < 5; t++) {
        INFO("unfrozen held cycle " << t);
        tick(dut);
        REQUIRE(dut.dv_due_q == 1);
        REQUIRE(dut.dv_valid_q == 1);
        REQUIRE(dut.busy_q == 1);
    }

    // ... and FROZEN and ungranted: the same level, now held rather than
    // recomputed.
    dut.wb_stall_q = 1;
    for (int t = 0; t < 4; t++) {
        INFO("frozen held cycle " << t);
        tick(dut);
        REQUIRE(dut.dv_due_q == 1);
        REQUIRE(dut.dv_valid_q == 1);
        REQUIRE(dut.busy_q == 1);
    }

    // The grant, mid-freeze. Exactly one edge changes the unit's state.
    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    REQUIRE(dut.dv_valid_q == 0);
    REQUIRE(dut.dv_due_q == 0);
    REQUIRE(dut.busy_q == 0);

    for (int t = 0; t < 3; t++) {
        INFO("frozen cycle after the grant: " << t);
        tick(dut);
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.dv_due_q == 0);
        REQUIRE(dut.busy_q == 0);
    }
    dut.wb_stall_q = 0;
    for (int t = 0; t < 6; t++) {
        INFO("thawed cycle after the grant: " << t);
        tick(dut);
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.dv_due_q == 0);
        REQUIRE(dut.busy_q == 0);
    }
}

TEST_CASE("DivideUnit: an opportunistic drain on the cycle after a collision, "
          "and the reserved slot goes quiet with it", "[rtl][divide]") {
    // §4.7 tier 4 under the registered stall: the collision happened on the
    // PREVIOUS cycle, so this cycle is frozen — but the port is free, the
    // completion slot is occupied, and the drain is opportunistic (the result
    // is nowhere near its reserved slot). One frozen cycle is the whole
    // freeze: 98.7% of runs in the measured corpus are length 1.
    Vdivide_unit dut;
    reset(dut);

    const Bundle b = div_bundle(kOpRemu, 5, 21, 0xFFFFFFFFu);
    (void)present_short_divide(dut, b);
    REQUIRE(dut.dv_due_q == 0);

    dut.wb_stall_q = 1;
    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    dut.wb_stall_q = 0;
    REQUIRE(dut.dv_valid_q == 0);
    REQUIRE(dut.busy_q == 0);

    // The op's reserved slot would have arrived at tick 275 from its face. A
    // deadline counter still running under an emptied slot would raise a
    // phantom due there — an arbiter-visible writeback obligation for an op
    // that already retired. Cover the whole window and past it.
    for (int t = 24 + kValidLag + 1; t < kFaceToDue + 12; t++) {
        INFO("tick " << t);
        REQUIRE(dut.dv_due_q == 0);
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.busy_q == 0);
        tick(dut);
    }

    // The unit is genuinely free: the next divide runs its whole contract.
    LaneVec a1;
    LaneVec d1;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        a1.lane[lane] = 0x00000101u + static_cast<uint32_t>(lane);
        d1.lane[lane] = 3u + static_cast<uint32_t>(lane);
    }
    const Bundle b1 = div_bundle(kOpDiv, 1, 4, 0xFFFFFFFFu);
    const LaneVec out1 = run_one(dut, b1, a1, d1);
    check_lanes(b1.op, a1, d1, 0xFFFFFFFFu, out1);
}

TEST_CASE("DivideUnit: the freeze exemption is exactly the grant clear — a "
          "held dispatch face is captured once, on the thaw", "[rtl][divide]") {
    // The converse of the three cases above. The grant clear is the ONLY thing
    // §4.7 exempts; the dispatch face, the group sequencer, the lane state and
    // the reserved-slot counter all stay frozen, including on the cycle the
    // grant lands. The face is a REGISTERED-forward level held by the
    // producers' own freeze, so a unit that captured it on any frozen edge
    // would take the same op twice — and one whose counter ran while the face
    // stood would move the successor's reserved slot earlier by the length of
    // the freeze, which is exactly what the 275-tick measurement from the THAW
    // edge below discriminates.
    Vdivide_unit dut;
    reset(dut);

    const Bundle b0 = div_bundle(kOpDivu, 2, 8, 0xFFFFFFFFu);
    (void)present_short_divide(dut, b0);

    // The grant lands on the first frozen cycle; busy falls at that edge.
    dut.wb_stall_q = 1;
    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    REQUIRE(dut.busy_q == 0);

    // The successor's face now stands — legally, since busy_q is low — and is
    // HELD across the rest of the freeze.
    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 0x00000040u;    // msb 6 -> k = 7 per group, K = 72
        rs2.lane[lane] = 5u;
    }
    constexpr int kK1 = 8 * (7 + 2);
    const Bundle b1 = div_bundle(kOpDivu, 6, 19, 0xFFFFFFFFu);
    REQUIRE(K_of(b1.op, rs1, b1.active_mask) == kK1);
    drive_dp(dut, b1, rs1, rs2);
    for (int t = 0; t < 5; t++) {
        INFO("frozen face cycle " << t);
        tick(dut);
        REQUIRE(dut.busy_q == 0);        // not captured: the unit is frozen
        REQUIRE(dut.dv_valid_q == 0);
    }

    // The thaw edge is the face cycle. Everything downstream is measured from
    // it, and the face drops immediately after — a second capture would run
    // the schedule against operands the driver has withdrawn.
    dut.wb_stall_q = 0;
    tick(dut);
    idle_dp(dut);
    REQUIRE(dut.busy_q == 1);

    for (int t = 1; t < kK1 + kValidLag; t++) {
        INFO("tick " << t << " of K=" << kK1 << " (+lag)");
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.busy_q == 1);
        tick(dut);
    }
    REQUIRE(dut.dv_valid_q == 1);
    REQUIRE(dut.dv_warp_q == b1.warp);
    REQUIRE(dut.dv_dest_q == b1.rd);
    const LaneVec out1 = dispatch_tb::get_wide(dut.dv_data_q);
    check_lanes(b1.op, rs1, rs2, b1.active_mask, out1);

    // And the reserved slot is 275 ticks from THAT edge, not from the frozen
    // cycles the face stood through.
    for (int t = kK1 + kValidLag; t < kFaceToDue; t++) {
        INFO("tick " << t);
        REQUIRE(dut.dv_due_q == 0);
        tick(dut);
    }
    REQUIRE(dut.dv_due_q == 1);

    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    REQUIRE(dut.dv_valid_q == 0);
    REQUIRE(dut.busy_q == 0);
}

TEST_CASE("DivideUnit: the active mask rides through unchanged",
          "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);
    dispatch_tb::Rng rng(tb_seed() ^ 0x3A55u);

    for (int i = 0; i < 8; i++) {
        uint32_t mask = rng.next();
        if (mask == 0) mask = 1;
        LaneVec rs1;
        LaneVec rs2;
        for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
            rs1.lane[lane] = rng.next() >> rng.below(28);
            rs2.lane[lane] = rng.next();
        }
        const Bundle b = div_bundle(rng.below(4), rng.below(8),
                                    1 + rng.below(31), mask);
        const LaneVec out = run_one(dut, b, rs1, rs2);
        check_lanes(b.op, rs1, rs2, mask, out);
    }
}
