// tb_divide_unit — smoke TB for the iterative divide unit + its local
// dispatch controller (rtl/core/divide_unit.sv), the mechanical
// per-new-module gate while the unit's settle-first exploration window is
// OPEN (rtl/CLAUDE.md § Test-authoring timing).
//
// References are hand-derived from the spec, never from the DUT or the sim:
// the RV32M value rules (§2.1 — truncating signed division, DIV/0 -> -1,
// REM/0 -> dividend, INT_MIN/-1 -> {INT_MIN, 0}), the §4.6 iteration-count
// rule (k = clamp(max over ACTIVE lanes of msb(|dividend|)+1, 1, 32),
// divisor-independent), and the §4.6/§4.7 schedule (face at issue+2, the
// INIT cycle after it, then the k early-out iterations, then the fixup and
// push stages — the ledger-D1 pipe; the completion-FIFO front presents
// k + 3 ticks after the face, busy_q spans k + 1 ticks, the reserved slot is
// issue+37, i.e. dv_due_q rises exactly 35 ticks after the face, and the
// k = 32 worst case arrives already due).
//
// Hazards guarded as counterfactuals:
//   - a divisor-DEPENDENT iteration count (e.g. a divider iterating to the
//     quotient's width) would miss the latency ladder's exact-k checks;
//   - a unit that counted INACTIVE lanes in the early-out max would run long
//     on the stale-lane scenario;
//   - a completion FIFO that reordered, dropped, or duplicated buffered
//     results would fail the spaced-issue drain scenario;
//   - a compute slot extended by buffered results (busy_q not compute-only)
//     would fail the busy probe while results wait;
//   - a due bit off by one cycle (deadline computed at push instead of at
//     the face, or a logical clock advancing on frozen cycles) would miss
//     the reserved-slot checks, plain and under freeze bursts;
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

// The §4.3 divide issue spacing (kDivideTravelWindow): the closest two faces
// the integrated scheduler can present. The FIFO-occupancy scenario issues at
// exactly this spacing.
constexpr int kIssueSpacing = 3;

// The schedule pipe around the k iterations (the unit's ledger-D1 stages):
// the INIT cycle between the face and the iterations, then FIXUP and PUSH
// past the last one. The FIFO front presents k + kSchedulePipe ticks after
// the face, busy_q spans k + 1 ticks, and the reserved slot is face + 35
// (= issue + 37).
constexpr int kSchedulePipe = 3;
constexpr int kFaceToDue = 35;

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
    dut.wb_stall = 0;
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

// The §4.6 iteration-count rule: clamp(max over ACTIVE lanes of
// msb(|dividend|)+1, 1, 32), divisor-independent; signed variants take the
// magnitude (|INT_MIN| = 2^31, msb 31).
int k_of(uint32_t op, const LaneVec& rs1, uint32_t mask) {
    const bool is_unsigned = (op & 1u) != 0;
    int k = 1;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        if (((mask >> lane) & 1u) == 0) continue;
        uint32_t raw = rs1.lane[lane];
        uint64_t mag = raw;
        if (!is_unsigned && static_cast<int32_t>(raw) < 0) {
            mag = static_cast<uint64_t>(-static_cast<int64_t>(
                static_cast<int32_t>(raw)));
        }
        int lane_k = 1;
        while ((mag >> lane_k) != 0) lane_k++;   // msb+1 for mag >= 2
        if (mag == 0) lane_k = 1;
        if (lane_k > k) k = lane_k;
    }
    return k > 32 ? 32 : k;
}

// Drives one op's face cycle, then ticks until dv_valid_q, requiring it to
// rise after exactly k + kSchedulePipe ticks; returns the presented lane
// data. `take_at_once` pops the front the first presenting cycle (the §4.7
// opportunistic drain).
LaneVec run_one(Vdivide_unit& dut, const Bundle& b, const LaneVec& rs1,
                const LaneVec& rs2, bool take_at_once = true) {
    const int k = k_of(b.op, rs1, b.active_mask);
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int t = 1; t < k + kSchedulePipe; t++) {
        INFO("tick " << t << " of k=" << k << " (+pipe)");
        REQUIRE(dut.dv_valid_q == 0);
        tick(dut);
    }
    REQUIRE(dut.dv_valid_q == 1);
    REQUIRE(dut.dv_warp_q == b.warp);
    REQUIRE(dut.dv_dest_q == b.rd);
    REQUIRE(dut.dv_mask_q == b.active_mask);
    const LaneVec out = dispatch_tb::get_wide(dut.dv_data_q);
    if (take_at_once) {
        dut.dv_take = 1;
        tick(dut);
        dut.dv_take = 0;
        REQUIRE(dut.dv_valid_q == 0);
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

TEST_CASE("DivideUnit: all four variants — values, exact-k latency, corners",
          "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);
    dispatch_tb::Rng rng(tb_seed() ^ 0xD117u);

    // The RV32M corner pairs, placed rotating across lanes so a lane-position
    // special case cannot hide; every pair runs under every variant.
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
    for (int i = 0; i < 24; i++) {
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

TEST_CASE("DivideUnit: the early-out latency ladder is exact and "
          "divisor-independent", "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);

    for (int k : {1, 2, 3, 8, 17, 31, 32}) {
        // One lane carries the msb that sets k; the divisor is huge so a
        // divisor-dependent iteration count would finish early.
        LaneVec rs1;
        LaneVec rs2;
        for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
            rs1.lane[lane] = 1;
            rs2.lane[lane] = 0xFFFFFFFFu;
        }
        rs1.lane[5] = (k == 1) ? 0u : (1u << (k - 1));
        const Bundle b = div_bundle(kOpDivu, 2, 7, 0xFFFFFFFFu);
        REQUIRE(k_of(b.op, rs1, b.active_mask) == k);
        const LaneVec out = run_one(dut, b, rs1, rs2);   // exact-k inside
        check_lanes(b.op, rs1, rs2, b.active_mask, out);
    }

    // The signed magnitude rule: dividend -1 has magnitude 1 -> k = 1 under
    // DIV, but k = 32 under DIVU (raw 0xFFFFFFFF).
    {
        LaneVec rs1;
        LaneVec rs2;
        for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
            rs1.lane[lane] = 0xFFFFFFFFu;
            rs2.lane[lane] = 3u;
        }
        REQUIRE(k_of(kOpDiv, rs1, 0xFFFFFFFFu) == 1);
        REQUIRE(k_of(kOpDivu, rs1, 0xFFFFFFFFu) == 32);
        const LaneVec sgn = run_one(dut, div_bundle(kOpDiv, 1, 3, 0xFFFFFFFFu),
                                    rs1, rs2);
        check_lanes(kOpDiv, rs1, rs2, 0xFFFFFFFFu, sgn);
        const LaneVec uns = run_one(dut, div_bundle(kOpDivu, 1, 3, 0xFFFFFFFFu),
                                    rs1, rs2);
        check_lanes(kOpDivu, rs1, rs2, 0xFFFFFFFFu, uns);
    }
}

TEST_CASE("DivideUnit: an inactive lane's stale dividend does not lengthen "
          "the warp", "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);

    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 9u;         // msb 3 -> k = 4 for active lanes
        rs2.lane[lane] = 2u;
    }
    rs1.lane[20] = 0xFFFFFFFFu;      // stale lane: msb 31 would force k = 32
    const uint32_t mask = 0xFFFFFFFFu & ~(1u << 20);
    const Bundle b = div_bundle(kOpDivu, 4, 9, mask);
    REQUIRE(k_of(b.op, rs1, mask) == 4);
    const LaneVec out = run_one(dut, b, rs1, rs2);   // exact k = 4 inside
    check_lanes(b.op, rs1, rs2, mask, out);
    REQUIRE(dut.dv_valid_q == 0);
}

TEST_CASE("DivideUnit: the reserved slot — dv_due_q rises exactly 35 ticks "
          "after the face", "[rtl][divide]") {
    // A k = 1 result buffers for the full window: due must stay low through
    // tick 34 and rise at tick 35 (= issue+37 with the face at issue+2).
    Vdivide_unit dut;
    reset(dut);

    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 1u;
        rs2.lane[lane] = 1u;
    }
    const Bundle b = div_bundle(kOpDivu, 3, 11, 0xFFFFFFFFu);
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int t = 1; t < 1 + kSchedulePipe; t++) {
        REQUIRE(dut.dv_valid_q == 0);        // the init + fixup/push pipe
        tick(dut);
    }
    REQUIRE(dut.dv_valid_q == 1);            // k = 1: presents at tick 4
    for (int t = 1 + kSchedulePipe; t < kFaceToDue; t++) {
        INFO("tick " << t);
        REQUIRE(dut.dv_valid_q == 1);
        REQUIRE(dut.dv_due_q == 0);
        REQUIRE(dut.busy_q == 0);            // compute-only busy (§4.6)
        tick(dut);
    }
    REQUIRE(dut.dv_due_q == 1);              // tick 35: the reserved slot
    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    REQUIRE(dut.dv_valid_q == 0);
    REQUIRE(dut.dv_due_q == 0);
}

TEST_CASE("DivideUnit: the k = 32 worst case arrives already due",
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
    REQUIRE(k_of(b.op, rs1, b.active_mask) == 32);
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int t = 1; t <= 32; t++) {
        INFO("tick " << t);
        REQUIRE(dut.dv_valid_q == 0);
        REQUIRE(dut.busy_q == 1);            // init + iterations: k + 1 ticks
        tick(dut);
    }
    for (int t = 33; t < kFaceToDue; t++) {
        INFO("tick " << t);
        REQUIRE(dut.dv_valid_q == 0);        // the fixup/push pipe
        REQUIRE(dut.busy_q == 0);            // ...is not compute occupancy
        tick(dut);
    }
    REQUIRE(dut.dv_valid_q == 1);            // tick 35 = the reserved slot,
    REQUIRE(dut.dv_due_q == 1);              // presented due on arrival
    const LaneVec out = dispatch_tb::get_wide(dut.dv_data_q);
    check_lanes(b.op, rs1, rs2, b.active_mask, out);
    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    REQUIRE(dut.dv_valid_q == 0);
}

TEST_CASE("DivideUnit: spaced issues buffer in FIFO order and busy stays "
          "compute-only", "[rtl][divide]") {
    // Three k = 1 divides at the §4.3 issue spacing, takes withheld: the
    // fronts must drain oldest-first with each op's own warp/dest/data, and
    // busy_q must stay low while results are merely buffered.
    Vdivide_unit dut;
    reset(dut);
    dispatch_tb::Rng rng(tb_seed() ^ 0xF1F0u);

    struct Issued {
        Bundle b;
        LaneVec rs1;
        LaneVec rs2;
    };
    std::vector<Issued> ops;
    for (int i = 0; i < 3; i++) {
        Issued is;
        is.b = div_bundle(kOpRemu, static_cast<uint32_t>(i + 1),
                          static_cast<uint32_t>(5 + i), 0xFFFFFFFFu);
        for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
            is.rs1.lane[lane] = rng.below(2);          // k = 1 dividends
            is.rs2.lane[lane] = rng.next();
        }
        ops.push_back(is);
    }

    for (int i = 0; i < 3; i++) {
        drive_dp(dut, ops[i].b, ops[i].rs1, ops[i].rs2);
        tick(dut);
        idle_dp(dut);
        REQUIRE(dut.busy_q == 1);                      // the k = 1 INIT cycle
        tick(dut);
        REQUIRE(dut.busy_q == 0);                      // ...and compute frees
        for (int gap = 2; gap < kIssueSpacing; gap++) {
            tick(dut);
        }
    }

    for (int i = 0; i < 3; i++) {
        INFO("draining buffered result " << i);
        REQUIRE(dut.dv_valid_q == 1);
        REQUIRE(dut.dv_warp_q == ops[i].b.warp);
        REQUIRE(dut.dv_dest_q == ops[i].b.rd);
        const LaneVec out = dispatch_tb::get_wide(dut.dv_data_q);
        check_lanes(ops[i].b.op, ops[i].rs1, ops[i].rs2, 0xFFFFFFFFu, out);
        dut.dv_take = 1;
        tick(dut);
        dut.dv_take = 0;
    }
    REQUIRE(dut.dv_valid_q == 0);
}

TEST_CASE("DivideUnit: an x0-destined divide computes but presents nothing",
          "[rtl][divide]") {
    Vdivide_unit dut;
    reset(dut);

    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = 0x00010000u;    // k = 17: busy long enough to probe
        rs2.lane[lane] = 3u;
    }
    Bundle b = div_bundle(kOpDiv, 5, 0, 0xFFFFFFFFu);   // rd = x0
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    REQUIRE(dut.busy_q == 1);            // the compute slot is still consumed
    for (int t = 1; t <= 40; t++) {
        tick(dut);
        REQUIRE(dut.dv_valid_q == 0);    // ...but no writeback obligation
        REQUIRE(dut.dv_due_q == 0);
    }
    REQUIRE(dut.busy_q == 0);

    // And the same for has_rd = false.
    b.has_rd = false;
    b.rd = 9;
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    idle_dp(dut);
    for (int t = 1; t <= 40; t++) {
        tick(dut);
        REQUIRE(dut.dv_valid_q == 0);
    }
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

    LaneVec rs1;
    LaneVec rs2;
    for (int lane = 0; lane < dispatch_tb::kLanes; lane++) {
        rs1.lane[lane] = rng.next() | 0x00100000u;     // k = 21..32
        rs2.lane[lane] = rng.next();
    }
    const Bundle b = div_bundle(kOpRem, 7, 30, 0xFFFFFFFFu);
    const int k = k_of(b.op, rs1, b.active_mask);

    // Mid-compute freeze: stall bursts must hold every register — the op
    // still presents after exactly k + kSchedulePipe NON-stalled ticks,
    // with correct data.
    drive_dp(dut, b, rs1, rs2);
    int unstalled = 1;
    tick(dut);
    idle_dp(dut);
    while (unstalled < k + kSchedulePipe) {
        if (rng.below(3) == 0) {
            dut.wb_stall = 1;
            const int burst = 1 + static_cast<int>(rng.below(4));
            for (int s = 0; s < burst; s++) {
                tick(dut);
                REQUIRE(dut.dv_valid_q == 0);
            }
            dut.wb_stall = 0;
        }
        REQUIRE(dut.dv_valid_q == 0);
        tick(dut);
        unstalled++;
    }
    REQUIRE(dut.dv_valid_q == 1);
    const LaneVec out = dispatch_tb::get_wide(dut.dv_data_q);
    check_lanes(b.op, rs1, rs2, b.active_mask, out);

    // Post-compute freeze across the due window: the logical clock freezes
    // with the bitmap (§4.7), so due arrives after 35 NON-stalled ticks from
    // the face — the buffered result and its deadline hold through bursts.
    int due_ticks = k + kSchedulePipe;  // non-stalled ticks elapsed so far
    while (due_ticks < kFaceToDue) {
        if (rng.below(4) == 0) {
            dut.wb_stall = 1;
            const int burst = 1 + static_cast<int>(rng.below(5));
            for (int s = 0; s < burst; s++) {
                tick(dut);
                REQUIRE(dut.dv_due_q == 0);
            }
            dut.wb_stall = 0;
        }
        REQUIRE(dut.dv_due_q == 0);
        tick(dut);
        due_ticks++;
    }
    REQUIRE(dut.dv_due_q == 1);

    // A freeze ON the due cycle (an LDST preemption, §4.7): due and the
    // front hold; the take lands on the first non-stalled cycle.
    dut.wb_stall = 1;
    for (int s = 0; s < 3; s++) {
        tick(dut);
        REQUIRE(dut.dv_valid_q == 1);
        REQUIRE(dut.dv_due_q == 1);
    }
    dut.wb_stall = 0;
    dut.dv_take = 1;
    tick(dut);
    dut.dv_take = 0;
    REQUIRE(dut.dv_valid_q == 0);
    REQUIRE(dut.dv_due_q == 0);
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
