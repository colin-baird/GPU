// Smoke TB for copy_dispatch (rtl/core/copy_dispatch.sv): the COPY dispatch
// shim — the per-warp copy shape register file (spec §2.7.1) and
// `copy_engine`'s descriptor accept face (§2.7.2/§4.6.2), built off the
// broadcast dispatch face (§4.4/§4.5) and the issue stage's CPSHAPE marker
// sideband.
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the integration shims are
// in their exploration window, so the directed L1 + SVA ladder is owed at
// settle).
//
// Every expectation below is hand-derived from spec §2.7 and never from the
// DUT or the simulator:
//   * §2.7's instruction table — CPASYNC reads rs1 = global source base G and
//     rs2 = SMEM destination base D; CPSHAPE reads rs1 = global row stride S
//     and rs2 = the packed shape.
//   * §2.7.1's packed shape layout — rs2[15:0] = L (row_bytes),
//     rs2[27:16] = R (rows), rs2[31:28] = mode (0 LINEAR, 1 TILE).
//   * §2.7's warp-uniformity rule: all register operands are read from LANE 0
//     only — a descriptor is a whole-warp request, not a per-lane one.
//   * §2.7.1's set-once / snapshot-at-CPASYNC rule and its RESET clause (the
//     register is cleared on CTRL.RESET and on every kernel launch, so a
//     CPASYNC with no preceding CPSHAPE sees R = L = 0).
//   * §2.7.1's RTL note: CPSHAPE dispatches to the ALU as an ordinary no-`rd`
//     op, so the `cps_valid_q` MARKER — riding beside the ISSUE face, one rank
//     ahead of the dispatch face — is the only thing that identifies it.
//
// The five contract points the arms below exist to pin:
//
//   1. THE MARKER'S DELAY IS THIS SHIM'S. A shape write must land for the
//      bundle the marker was issued WITH, not the one before or after it.
//   2. THE FILE IS PER WARP, and program-ordered: a warp's CPASYNC sees that
//      warp's most recent CPSHAPE and nothing else, with other warps'
//      CPSHAPEs interleaved freely between them.
//   3. THE SNAPSHOT IS A SNAPSHOT. A later CPSHAPE overwrites the file but
//      cannot retro-apply to a descriptor already handed to the engine.
//   4. LAUNCH CLEARS THE FILE (§2.7.1's reset clause) — the mechanism that
//      turns "no CPSHAPE this kernel" into a §2.7.2 legality fault instead of
//      a silent copy of a stale shape.
//   5. THE WRITEBACK-STALL DEDUP (§4.7). `wb_stall_q` is the arbiter's
//      REGISTERED stall — asserted, it means "the edge ending this cycle is
//      frozen" — and the whole freeze domain, this shim's producer (`opcol`)
//      included, keys on that one level, the marker delay's enable with it.
//      The face therefore stands exactly while the pin is high and advances on
//      exactly the cycles it is low. Both of this shim's effects are
//      once-per-presentation: `acc_valid_q` is a one-cycle FIFO push, and a
//      shape write repeated across a freeze would mask the write behind it.
//      The property is a per-cycle one, not a per-run one: it must hold when
//      the pin alternates 1-0-1-0 as tightly as the arbiter can drive it, and
//      when a freeze lands on the very first cycle a packet reaches the face —
//      with the marker staying welded to its own bundle through both.
#include "catch.hpp"

#include "Vcopy_dispatch.h"
#include "dispatch_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <vector>

using dispatch_tb::Bundle;
using dispatch_tb::LaneVec;
using dispatch_tb::Unit;
using dispatch_tb::kLanes;

namespace {

// §2.7.1's packed shape, assembled from its documented field positions.
uint32_t pack_shape(uint32_t rows, uint32_t row_bytes, uint32_t mode) {
    return ((mode & 0xFu) << 28) | ((rows & 0xFFFu) << 16) |
           (row_bytes & 0xFFFFu);
}

// A lane vector whose lane 0 is `w0` and whose other lanes are decoys: §2.7
// reads lane 0 only, so a shim reading elsewhere produces a value no
// expectation matches.
LaneVec lane0(uint32_t w0, uint32_t decoy) {
    LaneVec v;
    v.lane[0] = w0;
    for (int i = 1; i < kLanes; i++) {
        v.lane[i] = decoy + static_cast<uint32_t>(i) * 0x80u;
    }
    return v;
}

struct Shape {
    uint32_t s = 0;
    uint32_t rows = 0;
    uint32_t row_bytes = 0;
    uint32_t mode = 0;
    uint32_t packed() const { return pack_shape(rows, row_bytes, mode); }
};

// One packet as the producer presents it. A CPSHAPE carries S and the packed
// shape and rides with the marker; a CPASYNC carries G and D and rides without
// one, and `expect` is the shape §2.7.1's program order says it must snapshot.
struct Pkt {
    bool is_shape = false;
    uint32_t warp = 0;
    uint32_t a = 0;   // CPSHAPE: S.  CPASYNC: G.
    uint32_t d = 0;   // CPSHAPE: the packed shape.  CPASYNC: D.
    Shape expect;
};

class Bench {
public:
    Vcopy_dispatch dut;

    Bench() {
        idle();
        dut.rst_n = 0;
        tick();
        tick();
        dut.rst_n = 1;
        dut.eval();
    }

    void idle() {
        dut.dp_valid_q = 0;
        dut.cps_valid_q = 0;
        dut.lch_valid = 0;
        dut.wb_stall_q = 0;
        Bundle poison;
        poison.warp = 5;
        poison.pc = 0xDEAD'BEEFu;
        poison.unit = Unit::kSystem;
        poison.op = 0x3FFu;
        poison.rd = 21;
        poison.active_mask = 0xFFFF'FFFFu;
        dispatch_tb::pack_bundle(poison, &dut.dp_bundle_q[0]);
        dispatch_tb::set_wide(dut.dp_op_a_q, lane0(0xDEAD'DEADu, 0xDEAD'0000u));
        dispatch_tb::set_wide(dut.dp_op_b_q, lane0(0xBEEF'BEEFu, 0xBEEF'0000u));
    }

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }

    // Presents the bundle a CPSHAPE dispatches as: §2.7.1 routes it to the ALU
    // as an arithmetic op with no `rd`, indistinguishable on this face.
    void present_cpshape(uint32_t warp, uint32_t s, uint32_t packed) {
        Bundle bun;
        bun.warp = warp;
        bun.pc = 0x3000u;
        bun.unit = Unit::kAlu;
        bun.op = 0;              // ARITH / ADD, has_rd = 0
        bun.has_rd = false;
        bun.rd = 0;
        bun.rs1 = 14;
        bun.rs2 = 15;
        bun.active_mask = 0xFFFF'FFFFu;
        dut.dp_valid_q = 1;
        dispatch_tb::pack_bundle(bun, &dut.dp_bundle_q[0]);
        dispatch_tb::set_wide(dut.dp_op_a_q, lane0(s, 0x3333'0000u));
        dispatch_tb::set_wide(dut.dp_op_b_q, lane0(packed, 0x4444'0000u));
    }

    void present_cpasync(uint32_t warp, uint32_t g, uint32_t d) {
        Bundle bun;
        bun.warp = warp;
        bun.pc = 0x4000u;
        bun.unit = Unit::kCopy;
        bun.op = 0;              // the routing set has exactly one member
        bun.has_rd = false;
        bun.rd = 0;
        bun.rs1 = 16;
        bun.rs2 = 17;
        bun.active_mask = 0xFFFF'FFFFu;
        dut.dp_valid_q = 1;
        dispatch_tb::pack_bundle(bun, &dut.dp_bundle_q[0]);
        dispatch_tb::set_wide(dut.dp_op_a_q, lane0(g, 0x5555'0000u));
        dispatch_tb::set_wide(dut.dp_op_b_q, lane0(d, 0x6666'0000u));
    }

    // One whole CPSHAPE: the marker on the ISSUE cycle, the bundle on the
    // dispatch cycle one rank later.
    void cpshape(uint32_t warp, const Shape& shape) {
        idle();
        dut.cps_valid_q = 1;
        dut.eval();
        CHECK(dut.acc_valid_q == 0);
        tick();

        idle();
        present_cpshape(warp, shape.s, shape.packed());
        dut.eval();
        CHECK(dut.acc_valid_q == 0);   // a CPSHAPE enqueues nothing
        tick();

        idle();
        dut.eval();
    }

    // One CPASYNC, checked against the shape it must have snapshotted.
    void cpasync(uint32_t warp, uint32_t g, uint32_t d, const Shape& expect) {
        idle();
        present_cpasync(warp, g, d);
        dut.eval();
        CHECK(dut.acc_valid_q == 1);
        CHECK(static_cast<uint32_t>(dut.acc_warp_q) == warp);
        CHECK(dut.acc_g_q == g);
        CHECK(dut.acc_d_q == d);
        CHECK(dut.acc_s_q == expect.s);
        CHECK(static_cast<uint32_t>(dut.acc_l_q) == expect.row_bytes);
        CHECK(static_cast<uint32_t>(dut.acc_r_q) == expect.rows);
        CHECK(static_cast<uint32_t>(dut.acc_mode_q) == expect.mode);
        tick();

        idle();
        dut.eval();
        CHECK(dut.acc_valid_q == 0);
    }

    void launch() {
        idle();
        dut.lch_valid = 1;
        dut.eval();
        tick();
        idle();
        dut.eval();
    }

    // The §4.7 producer model, driven cycle by cycle: the freeze domain holds
    // its state at the edge ending a cycle whose `wb_stall_q` is high, so the
    // dispatch face stands unchanged across a frozen edge and moves to the
    // next packet across an unfrozen one. The ISSUE face runs one rank ahead
    // of it under the same rule, which is why `cps_valid_q` carries the marker
    // of the packet AFTER the one on the dispatch face. `stalls` is the pin,
    // one entry per cycle. Returns the packet index of every `acc_valid_q`
    // pulse; a CPSHAPE packet's single effect is invisible here and is read
    // back through a later CPASYNC instead.
    std::vector<int> run_stream(const std::vector<Pkt>& ops,
                                const std::vector<int>& stalls) {
        // Prime the marker delay so the first packet's marker is already
        // standing beside it, the state one unfrozen edge of the real
        // composition leaves.
        idle();
        dut.cps_valid_q = (!ops.empty() && ops[0].is_shape) ? 1 : 0;
        dut.eval();
        tick();

        std::vector<int> pushed;
        size_t idx = 0;
        for (size_t c = 0; c < stalls.size(); c++) {
            idle();
            if (idx < ops.size()) {
                if (ops[idx].is_shape) {
                    present_cpshape(ops[idx].warp, ops[idx].a, ops[idx].d);
                } else {
                    present_cpasync(ops[idx].warp, ops[idx].a, ops[idx].d);
                }
            }
            // The ISSUE face, one rank ahead: the marker belonging to the
            // packet that has not reached the dispatch face yet.
            dut.cps_valid_q =
                (idx + 1 < ops.size() && ops[idx + 1].is_shape) ? 1 : 0;
            dut.wb_stall_q = stalls[c] ? 1 : 0;
            dut.eval();
            INFO("cycle " << c << " pin " << stalls[c] << " packet " << idx);
            if (stalls[c]) {
                CHECK(dut.acc_valid_q == 0);
            }
            if (dut.acc_valid_q != 0) {
                REQUIRE(idx < ops.size());
                CHECK_FALSE(ops[idx].is_shape);
                CHECK(static_cast<uint32_t>(dut.acc_warp_q) == ops[idx].warp);
                CHECK(dut.acc_g_q == ops[idx].a);
                CHECK(dut.acc_d_q == ops[idx].d);
                CHECK(dut.acc_s_q == ops[idx].expect.s);
                CHECK(static_cast<uint32_t>(dut.acc_l_q) ==
                      ops[idx].expect.row_bytes);
                CHECK(static_cast<uint32_t>(dut.acc_r_q) ==
                      ops[idx].expect.rows);
                CHECK(static_cast<uint32_t>(dut.acc_mode_q) ==
                      ops[idx].expect.mode);
                pushed.push_back(static_cast<int>(idx));
            }
            tick();
            if (!stalls[c]) {
                idx++;   // the face advances on an UNFROZEN edge only
            }
        }
        idle();
        dut.eval();
        return pushed;
    }
};

const Shape kZeroShape{};

}  // namespace

TEST_CASE("copy_dispatch: reset leaves every warp's shape zero",
          "[rtl][copy_dispatch]") {
    Bench b;
    CHECK(b.dut.acc_valid_q == 0);
    // §2.7.1: a CPASYNC with no preceding CPSHAPE sees R = L = 0, which fails
    // §2.7.2's legality rules at issue rather than copying nothing silently.
    for (uint32_t w = 0; w < 8; w++) {
        b.cpasync(w, 0x1000'0000u + w, 0x0000'0100u + w, kZeroShape);
    }
}

TEST_CASE("copy_dispatch: only UNIT_COPY self-selects",
          "[rtl][copy_dispatch]") {
    Bench b;
    const Unit others[] = {Unit::kAlu,  Unit::kMultiply, Unit::kDivide,
                           Unit::kLdst, Unit::kSfu,      Unit::kSystem,
                           Unit::kTensor};
    for (Unit u : others) {
        b.idle();
        Bundle bun;
        bun.warp = 2;
        bun.unit = u;
        bun.op = 0;
        bun.active_mask = 0xFFFF'FFFFu;
        b.dut.dp_valid_q = 1;
        dispatch_tb::pack_bundle(bun, &b.dut.dp_bundle_q[0]);
        b.dut.eval();
        INFO("unit " << static_cast<uint32_t>(u));
        CHECK(b.dut.acc_valid_q == 0);
        b.tick();
    }
    // ... and a dropped valid is inert even with unit == UNIT_COPY.
    b.idle();
    b.present_cpasync(1, 0x40u, 0x80u);
    b.dut.dp_valid_q = 0;
    b.dut.eval();
    CHECK(b.dut.acc_valid_q == 0);
}

TEST_CASE("copy_dispatch: CPSHAPE then CPASYNC builds the descriptor",
          "[rtl][copy_dispatch]") {
    Bench b;
    const Shape linear{/*s=*/0x0000'0400u, /*rows=*/16, /*row_bytes=*/256,
                       /*mode=*/0};
    b.cpshape(4, linear);
    b.cpasync(4, /*G=*/0x2000'0000u, /*D=*/0x0000'0800u, linear);

    // TILE mode and the field extremes, so a mis-sliced packed word shows up.
    const Shape tile{/*s=*/0xFFFF'FF00u, /*rows=*/0xFFFu,
                     /*row_bytes=*/0xFFF0u, /*mode=*/1};
    b.cpshape(4, tile);
    b.cpasync(4, 0x3000'0000u, 0x0000'0C00u, tile);
}

TEST_CASE("copy_dispatch: the marker names its own dispatch cycle",
          "[rtl][copy_dispatch]") {
    Bench b;
    const Shape real{0x0000'0040u, 2, 64, 0};

    // The marker rides one rank AHEAD of the bundle it belongs to. Present a
    // decoy bundle on the marker's own cycle: a shim that latched there would
    // capture the decoy's operands and the decoy's warp.
    b.idle();
    b.present_cpshape(/*warp=*/7, /*s=*/0xBAD0'BAD0u,
                      /*packed=*/pack_shape(0xEEEu, 0xEEEEu, 0xEu));
    b.dut.cps_valid_q = 1;      // the marker for the NEXT slot
    b.dut.eval();
    b.tick();

    b.idle();
    b.present_cpshape(/*warp=*/7, real.s, real.packed());
    b.dut.cps_valid_q = 0;
    b.dut.eval();
    b.tick();
    b.idle();
    b.dut.eval();

    b.cpasync(7, 0x1234'0000u, 0x0000'0040u, real);
}

TEST_CASE("copy_dispatch: the shape file is per warp",
          "[rtl][copy_dispatch]") {
    Bench b;
    const Shape a{0x0000'0100u, 4, 64, 0};
    const Shape c{0x0000'0200u, 8, 128, 1};

    b.cpshape(1, a);
    b.cpshape(5, c);
    // Interleaved back-to-back: each descriptor must snapshot its OWN warp's
    // entry, in program order, with the other warp's write in between.
    b.cpasync(1, 0x1111'0000u, 0x0000'0010u, a);
    b.cpasync(5, 0x5555'0000u, 0x0000'0050u, c);

    const Shape a2{0x0000'0300u, 1, 4, 1};
    b.cpshape(1, a2);
    b.cpasync(5, 0x5555'1000u, 0x0000'0060u, c);   // warp 5 is untouched
    b.cpasync(1, 0x1111'1000u, 0x0000'0020u, a2);
}

TEST_CASE("copy_dispatch: a later CPSHAPE does not retro-apply",
          "[rtl][copy_dispatch]") {
    Bench b;
    const Shape first{0x0000'0080u, 3, 32, 0};
    const Shape second{0x0000'00C0u, 5, 48, 1};

    b.cpshape(0, first);
    b.cpasync(0, 0x0AAA'0000u, 0x0000'0004u, first);
    // The engine holds a snapshot; rewriting the file after the fact changes
    // only what the NEXT descriptor sees.
    b.cpshape(0, second);
    b.cpasync(0, 0x0BBB'0000u, 0x0000'0008u, second);
}

TEST_CASE("copy_dispatch: a launch clears every warp's shape",
          "[rtl][copy_dispatch]") {
    Bench b;
    const Shape s1{0x0000'1000u, 6, 96, 1};
    const Shape s2{0x0000'2000u, 7, 112, 0};
    b.cpshape(2, s1);
    b.cpshape(3, s2);
    b.cpasync(2, 0x2222'0000u, 0x0000'0200u, s1);

    b.launch();

    // §2.7.1's reset clause: both entries are gone, not just the one that was
    // read.
    b.cpasync(2, 0x2222'1000u, 0x0000'0204u, kZeroShape);
    b.cpasync(3, 0x3333'0000u, 0x0000'0300u, kZeroShape);

    // ... and the file still works afterwards.
    b.cpshape(3, s2);
    b.cpasync(3, 0x3333'1000u, 0x0000'0304u, s2);
}

TEST_CASE("copy_dispatch: a held CPASYNC enqueues exactly once",
          "[rtl][copy_dispatch]") {
    Bench b;
    const Shape s{0x0000'0140u, 9, 160, 1};
    b.cpshape(6, s);

    b.idle();
    b.present_cpasync(6, 0x6666'0000u, 0x0000'0600u);
    b.dut.wb_stall_q = 1;
    int pushes = 0;
    for (int i = 0; i < 3; i++) {
        b.dut.eval();
        INFO("frozen cycle " << i);
        CHECK(b.dut.acc_valid_q == 0);
        b.tick();
    }
    b.dut.wb_stall_q = 0;
    b.dut.eval();
    pushes += (b.dut.acc_valid_q != 0) ? 1 : 0;
    CHECK(b.dut.acc_g_q == 0x6666'0000u);
    CHECK(b.dut.acc_d_q == 0x0000'0600u);
    CHECK(b.dut.acc_s_q == s.s);
    CHECK(static_cast<uint32_t>(b.dut.acc_l_q) == s.row_bytes);
    CHECK(static_cast<uint32_t>(b.dut.acc_r_q) == s.rows);
    CHECK(static_cast<uint32_t>(b.dut.acc_mode_q) == s.mode);
    b.tick();

    b.idle();
    b.dut.eval();
    CHECK(b.dut.acc_valid_q == 0);
    CHECK(pushes == 1);
}

TEST_CASE("copy_dispatch: a marker issued behind a frozen dispatch does not "
          "land on it", "[rtl][copy_dispatch]") {
    Bench b;
    const Shape real{0x0000'0240u, 13, 208, 1};

    // The sharp corner the delay's enable exists for. The dispatch face is
    // frozen holding an ORDINARY ALU op (warp 3), while the issue face behind
    // it already carries the CPSHAPE's marker (for warp 6). A delay line that
    // advanced during the freeze would put that marker on the frozen bundle
    // and write warp 3's shape from an unrelated instruction's operands.
    b.idle();
    b.dut.cps_valid_q = 0;
    b.dut.eval();
    b.tick();

    Bundle decoy;
    decoy.warp = 3;
    decoy.pc = 0x5000u;
    decoy.unit = Unit::kAlu;
    decoy.op = 0;
    decoy.has_rd = false;
    decoy.active_mask = 0xFFFF'FFFFu;
    b.idle();
    b.dut.dp_valid_q = 1;
    dispatch_tb::pack_bundle(decoy, &b.dut.dp_bundle_q[0]);
    dispatch_tb::set_wide(b.dut.dp_op_a_q, lane0(0xBAD5'0000u, 0x7777'0000u));
    dispatch_tb::set_wide(b.dut.dp_op_b_q,
                          lane0(pack_shape(0xABCu, 0xCDEFu, 0x2u),
                                0x8888'0000u));
    b.dut.cps_valid_q = 1;      // the marker for the slot BEHIND the freeze
    b.dut.wb_stall_q = 1;
    for (int i = 0; i < 2; i++) {
        b.dut.eval();
        b.tick();
    }
    // The freeze lifts with the decoy still standing: it is consumed as an
    // ordinary ALU op and must write nothing.
    b.dut.wb_stall_q = 0;
    b.dut.eval();
    CHECK(b.dut.acc_valid_q == 0);
    b.tick();

    // Now the marked slot actually dispatches.
    b.idle();
    b.present_cpshape(/*warp=*/6, real.s, real.packed());
    b.dut.eval();
    b.tick();
    b.idle();
    b.dut.eval();

    b.cpasync(6, 0x6000'0000u, 0x0000'0060u, real);
    b.cpasync(3, 0x3000'0000u, 0x0000'0030u, kZeroShape);
}

TEST_CASE("copy_dispatch: a held CPSHAPE writes once and does not shadow the "
          "write behind it", "[rtl][copy_dispatch]") {
    Bench b;
    const Shape held{0x0000'0180u, 11, 176, 0};
    const Shape behind{0x0000'01C0u, 12, 192, 1};

    // The producer freezes with the marker and the bundle both standing, so
    // the delay line must freeze with them: the write must land once, for this
    // bundle's warp, and the NEXT slot's CPSHAPE must still be seen.
    b.idle();
    b.dut.cps_valid_q = 1;
    b.dut.eval();
    b.tick();

    b.idle();
    b.present_cpshape(/*warp=*/2, held.s, held.packed());
    b.dut.cps_valid_q = 1;          // the marker for the slot behind it
    b.dut.wb_stall_q = 1;
    for (int i = 0; i < 3; i++) {
        b.dut.eval();
        b.tick();
    }
    b.dut.wb_stall_q = 0;
    b.dut.eval();
    b.tick();

    // The slot behind: same marker rank, a different warp and shape.
    b.idle();
    b.present_cpshape(/*warp=*/4, behind.s, behind.packed());
    b.dut.eval();
    b.tick();
    b.idle();
    b.dut.eval();

    b.cpasync(2, 0x2000'0000u, 0x0000'0020u, held);
    b.cpasync(4, 0x4000'0000u, 0x0000'0040u, behind);
}

TEST_CASE("copy_dispatch: an alternating freeze applies each presentation "
          "once, marker welded", "[rtl][copy_dispatch]") {
    Bench b;
    const Shape x{/*s=*/0x0000'0500u, /*rows=*/7, /*row_bytes=*/112,
                  /*mode=*/0};
    const Shape y{/*s=*/0x0000'0600u, /*rows=*/9, /*row_bytes=*/144,
                  /*mode=*/1};

    // A CPSHAPE, the CPASYNC that must snapshot it, and a second CPSHAPE for
    // another warp — three consecutive dispatch slots, each of which reaches
    // the face on a frozen cycle and must be applied on the single unfrozen
    // cycle that follows. The marker belongs to slots 0 and 2 and must arrive
    // with them: a delay that advanced on a frozen edge lands the CPASYNC's
    // own G/D on warp 2's shape entry instead.
    const std::vector<Pkt> ops = {
        {/*is_shape=*/true, /*warp=*/2, /*a=*/x.s, /*d=*/x.packed(), {}},
        {/*is_shape=*/false, /*warp=*/2, /*a=*/0x2222'0000u, /*d=*/0x0000'0220u,
         /*expect=*/x},
        {/*is_shape=*/true, /*warp=*/5, /*a=*/y.s, /*d=*/y.packed(), {}}};

    // The pin alternating as tightly as the arbiter can drive it.
    const std::vector<int> stalls = {1, 0, 1, 0, 0, 0};
    const std::vector<int> pushed = b.run_stream(ops, stalls);
    CHECK(pushed == std::vector<int>{1});

    // Both shape writes landed, on their own warps, exactly once: warp 5 has
    // the second CPSHAPE's shape and warp 2 still has the first's, so neither
    // write was dropped, doubled onto the wrong slot, or applied to the
    // CPASYNC's bundle.
    b.cpasync(5, 0x5555'0000u, 0x0000'0550u, y);
    b.cpasync(2, 0x2222'1000u, 0x0000'0224u, x);
}

TEST_CASE("copy_dispatch: a freeze landing on a first presentation applies on "
          "the thaw", "[rtl][copy_dispatch]") {
    Bench b;
    const Shape z{/*s=*/0x0000'0700u, /*rows=*/5, /*row_bytes=*/80, /*mode=*/1};
    const Shape w{/*s=*/0x0000'0800u, /*rows=*/3, /*row_bytes=*/48, /*mode=*/0};

    // The stall boundary seen from the shim's side: the CPSHAPE is applied on
    // an unfrozen cycle, the CPASYNC reaches the face on the very next cycle,
    // and the freeze lands on that first presentation and holds it three
    // cycles. Meanwhile the ISSUE face behind the freeze already carries the
    // NEXT slot's marker — so a marker delay that kept advancing would put it
    // on the frozen CPASYNC and rewrite warp 6's shape from a descriptor's
    // G/D. The descriptor must enqueue exactly once, on the thaw, and the
    // marked slot behind it must still get its own write on the cycle after.
    const std::vector<Pkt> ops = {
        {/*is_shape=*/true, /*warp=*/6, /*a=*/z.s, /*d=*/z.packed(), {}},
        {/*is_shape=*/false, /*warp=*/6, /*a=*/0x6666'0000u, /*d=*/0x0000'0660u,
         /*expect=*/z},
        {/*is_shape=*/true, /*warp=*/3, /*a=*/w.s, /*d=*/w.packed(), {}}};

    const std::vector<int> stalls = {0, 1, 1, 1, 0, 0, 0};
    const std::vector<int> pushed = b.run_stream(ops, stalls);
    CHECK(pushed == std::vector<int>{1});

    b.cpasync(3, 0x3333'0000u, 0x0000'0330u, w);
    b.cpasync(6, 0x6666'1000u, 0x0000'0664u, z);   // uncorrupted by the freeze
}
