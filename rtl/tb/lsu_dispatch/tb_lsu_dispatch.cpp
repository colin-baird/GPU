// Smoke TB for lsu_dispatch (rtl/core/lsu_dispatch.sv): the LDST dispatch
// shim — the broadcast dispatch face (spec §4.4/§4.5) translated into
// `lsu_cluster`'s `op_*_q` operation face (§5.1).
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the integration shims are
// in their exploration window, so the directed L1 + SVA ladder is owed at
// settle).
//
// Every expectation below is hand-derived from two documents and never from
// the DUT or the simulator:
//   * `dispatch_pkg.sv`'s LDST unit-local `op` field map (spec §2.4/§4.5) —
//     op[1:0] size (RV32I funct3[1:0]), op[2] the load is UNSIGNED, op[3]
//     STORE, op[4] the SHARED scratchpad path. The expected `op_signed_q` is
//     the COMPLEMENT of op[2], because `lsu_cluster`'s pin asserts
//     sign-extension (`l1_data_array`: "1 = sign-extend a sub-word gather").
//   * `lsu_cluster`'s / `lsu_agen`'s face contract — `op_valid_q` is a
//     ONE-CYCLE presentation, and every other pin is stable from that cycle
//     through the last cycle `busy_q` is high.
//
// The four contract points the arms below exist to pin:
//
//   1. SELF-SELECT (§4.5's pull model). A presentation whose `unit` is not
//      UNIT_LDST must produce nothing, and must not disturb the held fields of
//      an operation already in flight — the shim shares the face with seven
//      other consumers and sees every one of their bundles.
//   2. THE FIELD UNPACK. Each of the eight reachable LDST forms lands on its
//      own combination of the four control pins, and the two operand vectors
//      arrive as rs1 = per-lane bases, rs2 = per-lane store data.
//   3. ZERO LATENCY. The presentation is combinational: `op_valid_q` and every
//      field are correct on the SAME cycle the dispatch face carries the op.
//      §4.3's LDST occupancy gate and `unit_busy_` spacing countdown are
//      calibrated to that, so a registered presentation would move the accept
//      one cycle past its reserved slot.
//   4. THE WRITEBACK-STALL DEDUP (§4.7). `wb_stall_q` is the arbiter's
//      REGISTERED stall — asserted, it means "the edge ending this cycle is
//      frozen" — and the whole freeze domain, this shim's producer (`opcol`)
//      included, keys on that one level. So the dispatch face holds exactly
//      while the pin is high and advances on exactly the cycles it is low,
//      and `op_valid_q` must pulse EXACTLY ONCE per presentation, on the
//      cycle the pin is low. That is the cycle the sim's own `commit()` gate
//      lets the accept land and the cycle every composed unit's capture rank
//      fires. The property is a per-cycle one, not a per-run one: it must
//      hold when the pin alternates 1-0-1-0 as tightly as the arbiter can
//      drive it, and when a freeze lands on the very first cycle a packet
//      reaches the face.
#include "catch.hpp"

#include "Vlsu_dispatch.h"
#include "dispatch_tb_common.h"
#include "verilated.h"

#include <algorithm>
#include <cstdint>
#include <vector>

using dispatch_tb::Bundle;
using dispatch_tb::LaneVec;
using dispatch_tb::Unit;
using dispatch_tb::kLanes;

namespace {

// The §4.5 LDST `op` encoding, assembled from its documented field positions
// rather than from any constant the RTL exports.
uint32_t ldst_op(uint32_t size, bool is_unsigned, bool is_store,
                 bool is_shared) {
    return (size & 0x3u) | (is_unsigned ? 0x4u : 0u) | (is_store ? 0x8u : 0u) |
           (is_shared ? 0x10u : 0u);
}

constexpr uint32_t kSzByte = 0;
constexpr uint32_t kSzHalf = 1;
constexpr uint32_t kSzWord = 2;

// One presented operation and the face it must produce.
struct Op {
    Bundle bundle;
    LaneVec base;
    LaneVec stdata;

    uint32_t exp_size = 0;
    bool exp_signed = false;
    bool exp_store = false;
    bool exp_shared = false;
};

LaneVec ramp(uint32_t seed) {
    LaneVec v;
    for (int i = 0; i < kLanes; i++) {
        v.lane[i] = seed + static_cast<uint32_t>(i) * 0x1111u;
    }
    return v;
}

Op make_op(uint32_t warp, uint32_t rd, uint32_t size, bool is_unsigned,
           bool is_store, bool is_shared, uint32_t imm, uint32_t mask,
           uint32_t base_seed) {
    Op op;
    op.bundle.warp = warp;
    op.bundle.pc = 0x1000u + warp * 4u;
    op.bundle.unit = Unit::kLdst;
    op.bundle.op = ldst_op(size, is_unsigned, is_store, is_shared);
    op.bundle.has_rd = !is_store;
    op.bundle.rd = rd;
    op.bundle.rs1 = 9;
    op.bundle.rs2 = 11;
    op.bundle.imm = imm;
    op.bundle.active_mask = mask;
    op.base = ramp(base_seed);
    op.stdata = ramp(base_seed ^ 0xA5A5'0000u);
    op.exp_size = size;
    op.exp_signed = !is_unsigned;   // the pin asserts SIGN-EXTENSION
    op.exp_store = is_store;
    op.exp_shared = is_shared;
    return op;
}

class Bench {
public:
    Vlsu_dispatch dut;

    Bench() {
        idle();
        dut.eval();
    }

    // Everything driven to a value no scenario uses, so a field read outside
    // its contracted window produces a mismatch rather than a coincidence.
    void idle() {
        dut.dp_valid_q = 0;
        dut.wb_stall_q = 0;
        Bundle poison;
        poison.warp = 5;
        poison.pc = 0xDEAD'BEEFu;
        poison.unit = Unit::kSystem;
        poison.op = 0x3FFu;
        poison.has_rd = true;
        poison.rd = 21;
        poison.rs1 = 21;
        poison.rs2 = 21;
        poison.imm = 0xBAD0'BAD0u;
        poison.active_mask = 0xDEAD'BEEFu;
        dispatch_tb::pack_bundle(poison, &dut.dp_bundle_q[0]);
        dispatch_tb::set_wide(dut.dp_op_a_q, ramp(0xDEAD'0000u));
        dispatch_tb::set_wide(dut.dp_op_b_q, ramp(0xBEEF'0000u));
    }

    void present(const Bundle& b, const LaneVec& a, const LaneVec& d) {
        dut.dp_valid_q = 1;
        dispatch_tb::pack_bundle(b, &dut.dp_bundle_q[0]);
        dispatch_tb::set_wide(dut.dp_op_a_q, a);
        dispatch_tb::set_wide(dut.dp_op_b_q, d);
    }

    void present(const Op& op) { present(op.bundle, op.base, op.stdata); }

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }

    LaneVec base_out() { return dispatch_tb::get_wide(dut.op_base_q); }
    LaneVec stdata_out() { return dispatch_tb::get_wide(dut.op_stdata_q); }

    // The whole face, checked field for field against the presented op.
    void check_face(const Op& op) {
        CHECK(dut.op_valid_q == 1);
        CHECK(static_cast<uint32_t>(dut.op_warp_q) == op.bundle.warp);
        CHECK(static_cast<uint32_t>(dut.op_dest_q) == op.bundle.rd);
        CHECK((dut.op_is_store_q != 0) == op.exp_store);
        CHECK((dut.op_is_shared_q != 0) == op.exp_shared);
        CHECK(static_cast<uint32_t>(dut.op_size_q) == op.exp_size);
        CHECK((dut.op_signed_q != 0) == op.exp_signed);
        CHECK(dut.op_mask_q == op.bundle.active_mask);
        CHECK(dut.op_imm_q == op.bundle.imm);
        CHECK(base_out() == op.base);
        CHECK(stdata_out() == op.stdata);
    }

    // The same, minus the valid: what the hold rank must still be showing on
    // every later cycle of the operation's window.
    void check_held(const Op& op) {
        CHECK(dut.op_valid_q == 0);
        CHECK(static_cast<uint32_t>(dut.op_warp_q) == op.bundle.warp);
        CHECK(static_cast<uint32_t>(dut.op_dest_q) == op.bundle.rd);
        CHECK((dut.op_is_store_q != 0) == op.exp_store);
        CHECK((dut.op_is_shared_q != 0) == op.exp_shared);
        CHECK(static_cast<uint32_t>(dut.op_size_q) == op.exp_size);
        CHECK((dut.op_signed_q != 0) == op.exp_signed);
        CHECK(dut.op_mask_q == op.bundle.active_mask);
        CHECK(dut.op_imm_q == op.bundle.imm);
        CHECK(base_out() == op.base);
        CHECK(stdata_out() == op.stdata);
    }

    // Presents one op for one cycle, checks the face on that very cycle
    // (contract point 3), then advances.
    void take(const Op& op) {
        present(op);
        dut.eval();
        check_face(op);
        tick();
        idle();
        dut.eval();
    }

    void idle_cycle() {
        idle();
        dut.eval();
        tick();
        dut.eval();
    }

    // The §4.7 producer model, driven cycle by cycle: the freeze domain holds
    // its state at the edge ending a cycle whose `wb_stall_q` is high, so the
    // dispatch face stands unchanged across a frozen edge and moves to the
    // next packet across an unfrozen one. `stalls` is the pin, one entry per
    // cycle; `ops` is the packet stream `opcol` feeds the face, consumed in
    // order. Returns the packet index of every `op_valid_q` pulse, so an arm
    // can assert both the count and the order.
    //
    // Two invariants are checked on every cycle, not just at the end: no
    // accept while the pin is high, and the AGU's field window (the hold
    // rank) still showing the last accepted op on every cycle without a
    // pulse.
    std::vector<int> run_stream(const std::vector<Op>& ops,
                                const std::vector<int>& stalls) {
        std::vector<int> accepted;
        size_t idx = 0;
        for (size_t c = 0; c < stalls.size(); c++) {
            if (idx < ops.size()) {
                present(ops[idx]);
            } else {
                idle();
            }
            dut.wb_stall_q = stalls[c] ? 1 : 0;
            dut.eval();
            INFO("cycle " << c << " pin " << stalls[c] << " packet " << idx);
            if (stalls[c]) {
                CHECK(dut.op_valid_q == 0);
            }
            if (dut.op_valid_q != 0) {
                REQUIRE(idx < ops.size());
                check_face(ops[idx]);
                accepted.push_back(static_cast<int>(idx));
            } else if (idx > 0) {
                check_held(ops[std::min(idx, ops.size()) - 1]);
            }
            tick();
            if (!stalls[c]) {
                idx++;   // the face advances on an UNFROZEN edge only
            }
        }
        return accepted;
    }
};

}  // namespace

TEST_CASE("lsu_dispatch: an idle face presents nothing",
          "[rtl][lsu_dispatch]") {
    Bench b;
    for (int i = 0; i < 4; i++) {
        CHECK(b.dut.op_valid_q == 0);
        b.idle_cycle();
    }
}

TEST_CASE("lsu_dispatch: only UNIT_LDST self-selects", "[rtl][lsu_dispatch]") {
    Bench b;
    const Unit others[] = {Unit::kAlu,  Unit::kMultiply, Unit::kDivide,
                           Unit::kSfu,  Unit::kSystem,   Unit::kTensor,
                           Unit::kCopy};
    for (Unit u : others) {
        Bundle bun;
        bun.warp = 2;
        bun.unit = u;
        // An `op` field whose LOW BITS would decode as a shared store if the
        // shim ever forgot the unit test.
        bun.op = ldst_op(kSzWord, false, true, true);
        bun.rd = 7;
        bun.active_mask = 0xFFFF'FFFFu;
        b.present(bun, ramp(0x1000u), ramp(0x2000u));
        b.dut.eval();
        INFO("unit " << static_cast<uint32_t>(u));
        CHECK(b.dut.op_valid_q == 0);
        b.tick();
        b.idle();
        b.dut.eval();
    }
    // A dropped valid is likewise inert even with unit == UNIT_LDST.
    Bundle ld;
    ld.unit = Unit::kLdst;
    ld.op = ldst_op(kSzWord, false, false, false);
    b.present(ld, ramp(0x30u), ramp(0x40u));
    b.dut.dp_valid_q = 0;
    b.dut.eval();
    CHECK(b.dut.op_valid_q == 0);
}

TEST_CASE("lsu_dispatch: every global LOAD form unpacks to its own face",
          "[rtl][lsu_dispatch]") {
    Bench b;
    // funct3 000 LB, 001 LH, 010 LW, 100 LBU, 101 LHU (RV32I §2.1).
    const Op lb = make_op(0, 5, kSzByte, false, false, false, 0x0000'0004u,
                          0xFFFF'FFFFu, 0x0100'0000u);
    const Op lh = make_op(1, 6, kSzHalf, false, false, false, 0xFFFF'FFF8u,
                          0xFFFF'FFFFu, 0x0200'0000u);
    const Op lw = make_op(2, 7, kSzWord, false, false, false, 0x0000'0040u,
                          0x0000'FFFFu, 0x0300'0000u);
    const Op lbu = make_op(3, 8, kSzByte, true, false, false, 0x0000'0001u,
                           0xFFFF'FFFFu, 0x0400'0000u);
    const Op lhu = make_op(4, 9, kSzHalf, true, false, false, 0xFFFF'FFFEu,
                           0x0000'0001u, 0x0500'0000u);
    b.take(lb);
    b.take(lh);
    b.take(lw);
    b.take(lbu);
    b.take(lhu);
}

TEST_CASE("lsu_dispatch: every global STORE form unpacks to its own face",
          "[rtl][lsu_dispatch]") {
    Bench b;
    // funct3 000 SB, 001 SH, 010 SW. A store neither sign- nor zero-extends,
    // so the encoding's unsigned bit is zero for all three.
    b.take(make_op(5, 0, kSzByte, false, true, false, 0x0000'0002u,
                   0xFFFF'FFFFu, 0x0600'0000u));
    b.take(make_op(6, 0, kSzHalf, false, true, false, 0x0000'0010u,
                   0xAAAA'AAAAu, 0x0700'0000u));
    b.take(make_op(7, 0, kSzWord, false, true, false, 0xFFFF'FF80u,
                   0xFFFF'FFFFu, 0x0800'0000u));
}

TEST_CASE("lsu_dispatch: SHLD and SHST take the shared path, word-sized",
          "[rtl][lsu_dispatch]") {
    Bench b;
    // §2.4's scratchpad pair is word-only: funct3 0x2 lands on size WORD with
    // the unsigned bit clear by the same wire that carries the global forms.
    b.take(make_op(1, 12, kSzWord, false, false, true, 0x0000'0020u,
                   0xFFFF'FFFFu, 0x0900'0000u));
    b.take(make_op(2, 0, kSzWord, false, true, true, 0x0000'0024u,
                   0x0F0F'0F0Fu, 0x0A00'0000u));
}

TEST_CASE("lsu_dispatch: the fields hold past the one-cycle presentation",
          "[rtl][lsu_dispatch]") {
    Bench b;
    const Op op = make_op(4, 13, kSzWord, false, false, false, 0x0000'0100u,
                          0x1234'5678u, 0x0B00'0000u);
    b.present(op);
    b.dut.eval();
    b.check_face(op);
    b.tick();

    // The AGU reads lanes 8..31 and the meta fields on cycles the presentation
    // is long past, so every field must stand while the face carries OTHER
    // units' traffic and idle poison alike.
    b.idle();
    b.dut.eval();
    b.check_held(op);
    b.tick();

    Bundle intruder;
    intruder.warp = 7;
    intruder.unit = Unit::kAlu;
    intruder.op = 0x155u;
    intruder.rd = 31;
    intruder.active_mask = 0xFFFF'FFFFu;
    for (int i = 0; i < 3; i++) {
        b.present(intruder, ramp(0xCCCC'0000u), ramp(0xDDDD'0000u));
        b.dut.eval();
        b.check_held(op);
        b.tick();
    }
    b.idle();
    b.dut.eval();
    b.check_held(op);
}

TEST_CASE("lsu_dispatch: a held presentation is consumed exactly once",
          "[rtl][lsu_dispatch]") {
    Bench b;
    const Op op = make_op(3, 17, kSzHalf, true, false, false, 0x0000'000Cu,
                          0x8000'0001u, 0x0C00'0000u);

    // §4.7's freeze: `opcol`'s rank and the GPRF read enables both gate on
    // !wb_stall_q, so the identical presentation stands for four cycles. It
    // must produce NO accept while frozen.
    b.present(op);
    b.dut.wb_stall_q = 1;
    for (int i = 0; i < 4; i++) {
        b.dut.eval();
        INFO("frozen cycle " << i);
        CHECK(b.dut.op_valid_q == 0);
        b.tick();
    }

    // The stall lifts with the same presentation still standing: exactly one
    // accept, on this cycle, with the fields intact.
    b.dut.wb_stall_q = 0;
    b.dut.eval();
    b.check_face(op);
    b.tick();

    // ... and it does not repeat once the face moves on.
    b.idle();
    b.dut.eval();
    b.check_held(op);
}

TEST_CASE("lsu_dispatch: back-to-back accepts each take exactly one cycle",
          "[rtl][lsu_dispatch]") {
    Bench b;
    const Op first = make_op(0, 3, kSzWord, false, false, false, 0x0000'0008u,
                             0xFFFF'FFFFu, 0x0D00'0000u);
    const Op second = make_op(6, 0, kSzByte, false, true, false, 0x0000'0009u,
                              0x0000'00FFu, 0x0E00'0000u);

    b.present(first);
    b.dut.eval();
    b.check_face(first);
    b.tick();

    // The next dispatch cycle carries a different LDST op: the second accept
    // must present ITS fields, not a blend with the first's.
    b.present(second);
    b.dut.eval();
    b.check_face(second);
    b.tick();

    b.idle();
    b.dut.eval();
    b.check_held(second);
}

TEST_CASE("lsu_dispatch: a stall between two accepts splits them cleanly",
          "[rtl][lsu_dispatch]") {
    Bench b;
    const Op first = make_op(2, 4, kSzWord, false, false, true, 0x0000'0030u,
                             0xFFFF'FFFFu, 0x0F00'0000u);
    const Op second = make_op(5, 0, kSzWord, false, true, true, 0x0000'0034u,
                              0xF0F0'F0F0u, 0x1000'0000u);
    int accepts = 0;

    b.present(first);
    b.dut.eval();
    accepts += (b.dut.op_valid_q != 0) ? 1 : 0;
    b.check_face(first);
    b.tick();

    // The producer freezes with the identical second presentation standing for
    // two cycles before the port frees.
    b.present(second);
    b.dut.wb_stall_q = 1;
    for (int i = 0; i < 2; i++) {
        b.dut.eval();
        CHECK(b.dut.op_valid_q == 0);
        b.check_held(first);   // the first op's window is still open
        b.tick();
    }
    b.dut.wb_stall_q = 0;
    b.dut.eval();
    accepts += (b.dut.op_valid_q != 0) ? 1 : 0;
    b.check_face(second);
    b.tick();

    b.idle();
    b.dut.eval();
    b.check_held(second);
    CHECK(accepts == 2);
}

TEST_CASE("lsu_dispatch: an alternating freeze accepts each presentation once",
          "[rtl][lsu_dispatch]") {
    Bench b;
    // Three distinct LDST forms, so a repeated or skipped accept shows up as
    // the WRONG face and not merely as a wrong count.
    const std::vector<Op> ops = {
        make_op(0, 5, kSzWord, false, false, false, 0x0000'0044u, 0xFFFF'FFFFu,
                0x1100'0000u),
        make_op(3, 0, kSzHalf, false, true, false, 0x0000'0048u, 0x0F0F'0F0Fu,
                0x1200'0000u),
        make_op(6, 14, kSzByte, true, false, true, 0x0000'004Cu, 0x8000'0001u,
                0x1300'0000u)};

    // The pin alternating as tightly as the arbiter can drive it: a frozen
    // edge, an advancing edge, a frozen edge, an advancing edge. Each packet
    // therefore reaches the face on a frozen cycle and is consumed on the
    // single following unfrozen one. The two trailing unfrozen cycles give the
    // third packet its own cycle and then let the face go idle, which is where
    // a shim that re-fired on a stale face would show a fourth pulse.
    const std::vector<int> stalls = {1, 0, 1, 0, 0, 0};
    const std::vector<int> accepted = b.run_stream(ops, stalls);
    CHECK(accepted == std::vector<int>{0, 1, 2});
}

TEST_CASE("lsu_dispatch: a freeze landing on a first presentation accepts on "
          "the thaw", "[rtl][lsu_dispatch]") {
    Bench b;
    const std::vector<Op> ops = {
        make_op(1, 9, kSzWord, false, false, false, 0x0000'0050u, 0xFFFF'FFFFu,
                0x1400'0000u),
        make_op(4, 0, kSzWord, false, true, true, 0x0000'0054u, 0xAAAA'AAAAu,
                0x1500'0000u),
        make_op(7, 21, kSzHalf, true, false, false, 0x0000'0058u, 0x0000'FFFFu,
                0x1600'0000u)};

    // The stall boundary the skid rank exists for, seen from the shim's side:
    // the first packet is consumed, the second reaches the face on the very
    // next cycle and the freeze lands on that first presentation and holds it
    // for three cycles. The second packet must be consumed exactly once, on
    // the thaw, and the third — which reaches the face on the thaw's own edge
    // — must be consumed on the cycle immediately after, with no recovery gap.
    const std::vector<int> stalls = {0, 1, 1, 1, 0, 0, 0};
    const std::vector<int> accepted = b.run_stream(ops, stalls);
    CHECK(accepted == std::vector<int>{0, 1, 2});
}
