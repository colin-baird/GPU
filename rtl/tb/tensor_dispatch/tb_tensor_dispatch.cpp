// Smoke TB for tensor_dispatch (rtl/core/tensor_dispatch.sv): the TENSOR
// dispatch shim — the broadcast dispatch face (spec §4.4/§4.5) plus the issue
// stage's effective-row sideband (§2.2/§7.1) assembled into one
// `tensor_pkg::tensor_cmd_t` on the orchestrator's dispatch face (§4.6.1).
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the integration shims are
// in their exploration window, so the directed L1 + SVA ladder is owed at
// settle).
//
// Every expectation below is hand-derived from three documents and never from
// the DUT or the simulator:
//   * `dispatch_pkg.sv`'s TENSOR unit-local `op` field map (spec §2.2/§4.5) —
//     op[1:0] the op form (TMMA 0, TMEMLD 1, TMEMZ 2, `tensor_op_e` by value),
//     op[2] tmma_hi.
//   * `tensor_pkg::tensor_cmd_t`'s packed field order: op [47:46], warp
//     [45:43], effective_row [42:31], tmma_hi [30], a_base [29:15],
//     b_base [14:0].
//   * Spec §2.2/§2.7's warp-uniformity rule (tensor register operands are read
//     from LANE 0 only) and §4.4's decode-side field mux, which has already
//     made rs2 carry TMMA's rd-field register — so a_base is rs1's lane-0
//     word and b_base is rs2's, with no third read port anywhere.
//
// The four contract points the arms below exist to pin:
//
//   1. SELF-SELECT (§4.5's pull model), and its edge case: TMEMRD is routed to
//      the ALU, not here, so a bundle carrying a tensor-looking `op` under a
//      different `unit` must produce nothing.
//   2. THE PER-FORM OPERAND MAP. TMMA takes both bases; TMEMLD takes only the
//      burst base and leaves b_base zero (matching the functional model, which
//      leaves `tensor_b_base` at 0); TMEMZ takes neither.
//   3. THE ROW SIDEBAND'S DELAY IS THIS SHIM'S. `tmrow_q` rides beside the
//      ISSUE face, one rank ahead of the dispatch face, so the command must
//      carry the row that stood one cycle EARLIER — and that delay is enabled
//      on the same pin the dispatch face freezes on, so the two advance
//      together or not at all. A sideband that kept moving through a freeze
//      would ride off its own packet.
//   4. THE WRITEBACK-STALL DEDUP (§4.7). `wb_stall_q` is the arbiter's
//      REGISTERED stall — asserted, it means "the edge ending this cycle is
//      frozen" — and the whole freeze domain, this shim's producer (`opcol`)
//      included, keys on that one level. The face therefore stands exactly
//      while the pin is high and advances on exactly the cycles it is low, so
//      `disp_valid_q` (a one-cycle FIFO push) must fire once per presentation,
//      on the cycle the pin is low. The property is a per-cycle one, not a
//      per-run one: it must hold when the pin alternates 1-0-1-0 as tightly as
//      the arbiter can drive it, and when a freeze lands on the very first
//      cycle a packet reaches the face — with the row staying welded to its
//      own command through both.
#include "catch.hpp"

#include "Vtensor_dispatch.h"
#include "dispatch_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <vector>

using dispatch_tb::Bundle;
using dispatch_tb::LaneVec;
using dispatch_tb::Unit;
using dispatch_tb::kLanes;

namespace {

constexpr uint32_t kFormTmma = 0;
constexpr uint32_t kFormTmemld = 1;
constexpr uint32_t kFormTmemz = 2;
constexpr uint32_t kSmemAddrMask = 0x7FFFu;  // tensor_pkg::SMEM_ADDR_W = 15

uint32_t tensor_op(uint32_t form, bool hi) {
    return (form & 0x3u) | (hi ? 0x4u : 0u);
}

// The packed `tensor_cmd_t` field reads.
uint32_t cmd_op(uint64_t c) { return static_cast<uint32_t>((c >> 46) & 0x3u); }
uint32_t cmd_warp(uint64_t c) { return static_cast<uint32_t>((c >> 43) & 0x7u); }
uint32_t cmd_row(uint64_t c) {
    return static_cast<uint32_t>((c >> 31) & 0xFFFu);
}
uint32_t cmd_hi(uint64_t c) { return static_cast<uint32_t>((c >> 30) & 0x1u); }
uint32_t cmd_a(uint64_t c) {
    return static_cast<uint32_t>((c >> 15) & kSmemAddrMask);
}
uint32_t cmd_b(uint64_t c) { return static_cast<uint32_t>(c & kSmemAddrMask); }

// A lane vector whose lane 0 is `w0` and whose other lanes are decoys: a shim
// that read the wrong lane produces a value no expectation matches.
LaneVec lane0(uint32_t w0, uint32_t decoy) {
    LaneVec v;
    v.lane[0] = w0;
    for (int i = 1; i < kLanes; i++) {
        v.lane[i] = decoy + static_cast<uint32_t>(i) * 0x40u;
    }
    return v;
}

// A row value no arm uses, so a command that picked up the sideband from the
// wrong cycle carries a value no expectation matches.
constexpr uint32_t kRowPoison = 0xFFFu;

// One packet as the producer presents it: the dispatch-face bundle plus the
// effective row that rode beside it on the ISSUE face one rank earlier.
struct Pkt {
    uint32_t warp = 0;
    uint32_t form = 0;
    bool hi = false;
    uint32_t a = 0;
    uint32_t bb = 0;
    uint32_t row = 0;
};

class Bench {
public:
    Vtensor_dispatch dut;

    Bench() {
        idle();
        dut.tmrow_q = 0;
        // Two edges with the sideband at a known value, so the delay line's
        // contents are defined before any expectation reads them.
        tick();
        tick();
        dut.eval();
    }

    void idle() {
        dut.dp_valid_q = 0;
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

    // Drives the ISSUE-face sideband for one cycle. The shim delays it by the
    // one operand-collect rank, so the row driven here is the row the NEXT
    // cycle's command must carry.
    void issue_row(uint32_t row) {
        idle();
        dut.tmrow_q = row;
        dut.eval();
        tick();
    }

    void present(uint32_t warp, uint32_t form, bool hi, uint32_t a,
                 uint32_t bb) {
        Bundle bun;
        bun.warp = warp;
        bun.pc = 0x2000u;
        bun.unit = Unit::kTensor;
        bun.op = tensor_op(form, hi);
        bun.has_rd = false;
        bun.rd = 0;
        bun.rs1 = 10;
        bun.rs2 = 12;
        bun.imm = 0x0000'0ABCu;   // the RAW row literal; NOT the command's row
        bun.active_mask = 0xFFFF'FFFFu;
        dut.dp_valid_q = 1;
        dispatch_tb::pack_bundle(bun, &dut.dp_bundle_q[0]);
        dispatch_tb::set_wide(dut.dp_op_a_q, lane0(a, 0x1111'0000u));
        dispatch_tb::set_wide(dut.dp_op_b_q, lane0(bb, 0x2222'0000u));
        // The sideband for the FOLLOWING issue slot stands beside the face
        // while this bundle dispatches; the shim must not read it.
        dut.tmrow_q = 0xFFFu;
    }

    void check_cmd(uint32_t form, uint32_t warp, uint32_t row, bool hi,
                   uint32_t a, uint32_t bb) {
        const uint64_t c = dut.disp_cmd_q;
        CHECK(dut.disp_valid_q == 1);
        CHECK(cmd_op(c) == form);
        CHECK(cmd_warp(c) == warp);
        CHECK(cmd_row(c) == row);
        CHECK(cmd_hi(c) == (hi ? 1u : 0u));
        CHECK(cmd_a(c) == a);
        CHECK(cmd_b(c) == bb);
    }

    // The §4.7 producer model, driven cycle by cycle: the freeze domain holds
    // its state at the edge ending a cycle whose `wb_stall_q` is high, so the
    // dispatch face stands unchanged across a frozen edge and moves to the
    // next packet across an unfrozen one. The ISSUE face runs one rank ahead
    // of it under the same rule, which is why `tmrow_q` carries the row of the
    // packet AFTER the one on the dispatch face. `stalls` is the pin, one
    // entry per cycle. Returns the packet index of every `disp_valid_q` pulse,
    // so an arm can assert both the count and the order.
    std::vector<int> run_stream(const std::vector<Pkt>& ops,
                                const std::vector<int>& stalls) {
        // Prime the delay so the first packet's row is already standing beside
        // it, the state one unfrozen edge of the real composition leaves.
        idle();
        dut.tmrow_q = ops.empty() ? kRowPoison : ops[0].row;
        dut.eval();
        tick();

        std::vector<int> pushed;
        size_t idx = 0;
        for (size_t c = 0; c < stalls.size(); c++) {
            if (idx < ops.size()) {
                present(ops[idx].warp, ops[idx].form, ops[idx].hi, ops[idx].a,
                        ops[idx].bb);
            } else {
                idle();
            }
            // The ISSUE face, one rank ahead: the row belonging to the packet
            // that has not reached the dispatch face yet.
            dut.tmrow_q =
                (idx + 1 < ops.size()) ? ops[idx + 1].row : kRowPoison;
            dut.wb_stall_q = stalls[c] ? 1 : 0;
            dut.eval();
            INFO("cycle " << c << " pin " << stalls[c] << " packet " << idx);
            if (stalls[c]) {
                CHECK(dut.disp_valid_q == 0);
            }
            if (dut.disp_valid_q != 0) {
                REQUIRE(idx < ops.size());
                // §2.2's per-form operand map, restated here because the
                // stream mixes forms: TMMA and TMEMLD carry an A base, only
                // TMMA carries a B base, and TMEMZ carries neither.
                const bool reads_a = (ops[idx].form == kFormTmma) ||
                                     (ops[idx].form == kFormTmemld);
                const bool reads_b = (ops[idx].form == kFormTmma);
                check_cmd(ops[idx].form, ops[idx].warp, ops[idx].row,
                          ops[idx].hi, reads_a ? ops[idx].a : 0u,
                          reads_b ? ops[idx].bb : 0u);
                pushed.push_back(static_cast<int>(idx));
            }
            tick();
            if (!stalls[c]) {
                idx++;   // the face advances on an UNFROZEN edge only
            }
        }
        return pushed;
    }
};

}  // namespace

TEST_CASE("tensor_dispatch: an idle face presents nothing",
          "[rtl][tensor_dispatch]") {
    Bench b;
    for (int i = 0; i < 4; i++) {
        b.idle();
        b.dut.eval();
        CHECK(b.dut.disp_valid_q == 0);
        b.tick();
    }
}

TEST_CASE("tensor_dispatch: only UNIT_TENSOR self-selects",
          "[rtl][tensor_dispatch]") {
    Bench b;
    const Unit others[] = {Unit::kAlu,    Unit::kMultiply, Unit::kDivide,
                           Unit::kLdst,   Unit::kSfu,      Unit::kSystem,
                           Unit::kCopy};
    for (Unit u : others) {
        Bundle bun;
        bun.warp = 4;
        bun.unit = u;
        // TMEMRD's home is the ALU (§4.5's special class), and every other
        // unit's `op` field can hold a bit pattern that would decode as a
        // tensor form here.
        bun.op = tensor_op(kFormTmma, true);
        bun.active_mask = 0xFFFF'FFFFu;
        b.dut.dp_valid_q = 1;
        dispatch_tb::pack_bundle(bun, &b.dut.dp_bundle_q[0]);
        b.dut.eval();
        INFO("unit " << static_cast<uint32_t>(u));
        CHECK(b.dut.disp_valid_q == 0);
        b.tick();
        b.idle();
        b.dut.eval();
    }
}

TEST_CASE("tensor_dispatch: TMMA.LO and TMMA.HI carry both operand bases",
          "[rtl][tensor_dispatch]") {
    Bench b;
    b.issue_row(0x123u);
    b.present(/*warp=*/3, kFormTmma, /*hi=*/false, 0x0000'0200u, 0x0000'0400u);
    b.dut.eval();
    b.check_cmd(kFormTmma, 3, 0x123u, false, 0x0200u, 0x0400u);
    b.tick();

    b.idle();
    b.dut.eval();
    b.tick();
    b.issue_row(0x456u);
    b.present(/*warp=*/7, kFormTmma, /*hi=*/true, 0x0000'0800u, 0x0000'0C00u);
    b.dut.eval();
    b.check_cmd(kFormTmma, 7, 0x456u, true, 0x0800u, 0x0C00u);
}

TEST_CASE("tensor_dispatch: TMEMLD carries only the burst base",
          "[rtl][tensor_dispatch]") {
    Bench b;
    // §2.2.1: TMEMLD has no second operand, and the functional model leaves
    // `tensor_b_base` at 0 — so rs2's stale word must not reach the command.
    b.issue_row(0x0ABu);
    b.present(/*warp=*/1, kFormTmemld, /*hi=*/false, 0x0000'1000u,
              0x0000'7FF0u);
    b.dut.eval();
    b.check_cmd(kFormTmemld, 1, 0x0ABu, false, 0x1000u, 0x0000u);
}

TEST_CASE("tensor_dispatch: TMEMZ carries no operand base",
          "[rtl][tensor_dispatch]") {
    Bench b;
    b.issue_row(0xFFEu);
    b.present(/*warp=*/6, kFormTmemz, /*hi=*/false, 0x0000'2AAAu,
              0x0000'5555u);
    b.dut.eval();
    b.check_cmd(kFormTmemz, 6, 0xFFEu, false, 0x0000u, 0x0000u);
}

TEST_CASE("tensor_dispatch: the operand base truncates to the scratchpad width",
          "[rtl][tensor_dispatch]") {
    Bench b;
    // `tensor_cmd_t` carries a 15-bit scratchpad BYTE address; the GPRF word
    // above it is not the command's business.
    b.issue_row(0x001u);
    b.present(/*warp=*/0, kFormTmma, /*hi=*/false, 0xFFFF'8123u, 0xABCD'4567u);
    b.dut.eval();
    b.check_cmd(kFormTmma, 0, 0x001u, false, 0x0123u, 0x4567u);
}

TEST_CASE("tensor_dispatch: the row sideband arrives one rank late",
          "[rtl][tensor_dispatch]") {
    Bench b;
    // The command's row must be the one that stood beside the ISSUE face, not
    // the one standing beside the dispatch face — `present()` deliberately
    // drives 0xFFF on `tmrow_q` during the dispatch cycle.
    b.issue_row(0x321u);
    b.present(2, kFormTmma, false, 0x0000'0010u, 0x0000'0020u);
    b.dut.eval();
    CHECK(cmd_row(b.dut.disp_cmd_q) == 0x321u);
    b.tick();

    // Two tensor ops in consecutive slots take consecutive rows: the delay
    // line must be a pipe, not a latch.
    b.idle();
    b.dut.tmrow_q = 0x0A1u;
    b.dut.eval();
    b.tick();
    b.present(2, kFormTmma, false, 0x0000'0030u, 0x0000'0040u);
    b.dut.tmrow_q = 0x0A2u;
    b.dut.eval();
    CHECK(cmd_row(b.dut.disp_cmd_q) == 0x0A1u);
    b.tick();
    b.present(3, kFormTmma, false, 0x0000'0050u, 0x0000'0060u);
    b.dut.tmrow_q = 0x0A3u;
    b.dut.eval();
    CHECK(cmd_row(b.dut.disp_cmd_q) == 0x0A2u);
}

TEST_CASE("tensor_dispatch: a held presentation pushes exactly once, row intact",
          "[rtl][tensor_dispatch]") {
    Bench b;
    b.issue_row(0x2C4u);

    // §4.7's freeze holds the dispatch face AND must hold the sideband delay
    // with it: the producer re-presents the identical issue face, so
    // `tmrow_q` also stands at the NEXT slot's value throughout.
    b.present(5, kFormTmma, true, 0x0000'1234u, 0x0000'5678u);
    b.dut.wb_stall_q = 1;
    int pushes = 0;
    for (int i = 0; i < 3; i++) {
        b.dut.eval();
        INFO("frozen cycle " << i);
        CHECK(b.dut.disp_valid_q == 0);
        pushes += (b.dut.disp_valid_q != 0) ? 1 : 0;
        b.tick();
    }

    b.dut.wb_stall_q = 0;
    b.dut.eval();
    pushes += (b.dut.disp_valid_q != 0) ? 1 : 0;
    b.check_cmd(kFormTmma, 5, 0x2C4u, true, 0x1234u, 0x5678u);
    b.tick();

    b.idle();
    b.dut.eval();
    CHECK(b.dut.disp_valid_q == 0);
    CHECK(pushes == 1);
}

TEST_CASE("tensor_dispatch: an alternating freeze pushes each presentation "
          "once, row welded", "[rtl][tensor_dispatch]") {
    Bench b;
    // Three forms, three warps, three rows: a repeated, dropped or reordered
    // push shows up as the WRONG command, not merely as a wrong count, and a
    // sideband that advanced on a frozen edge lands one packet's row on
    // another packet's command.
    const std::vector<Pkt> ops = {
        {/*warp=*/2, kFormTmma, /*hi=*/false, 0x0000'0100u, 0x0000'0200u,
         /*row=*/0x011u},
        {/*warp=*/5, kFormTmemld, /*hi=*/false, 0x0000'0300u, 0x0000'0400u,
         /*row=*/0x022u},
        {/*warp=*/7, kFormTmma, /*hi=*/true, 0x0000'0500u, 0x0000'0600u,
         /*row=*/0x033u}};

    // The pin alternating as tightly as the arbiter can drive it: frozen edge,
    // advancing edge, frozen edge, advancing edge. Each packet reaches the
    // face on a frozen cycle and must be consumed on the single unfrozen cycle
    // that follows. The trailing unfrozen cycles give the third packet its own
    // cycle and then idle the face, where a shim re-firing off a stale face
    // would show a fourth push.
    const std::vector<int> stalls = {1, 0, 1, 0, 0, 0};
    const std::vector<int> pushed = b.run_stream(ops, stalls);
    CHECK(pushed == std::vector<int>{0, 1, 2});
    CHECK(b.dut.disp_valid_q == 0);
}

TEST_CASE("tensor_dispatch: a freeze landing on a first presentation pushes on "
          "the thaw", "[rtl][tensor_dispatch]") {
    Bench b;
    const std::vector<Pkt> ops = {
        {/*warp=*/1, kFormTmma, /*hi=*/false, 0x0000'0700u, 0x0000'0800u,
         /*row=*/0x044u},
        {/*warp=*/4, kFormTmemz, /*hi=*/false, 0x0000'0900u, 0x0000'0A00u,
         /*row=*/0x055u},
        {/*warp=*/6, kFormTmma, /*hi=*/true, 0x0000'0B00u, 0x0000'0C00u,
         /*row=*/0x066u}};

    // The stall boundary seen from the shim's side: the first packet is
    // consumed, the second reaches the face on the very next cycle and the
    // freeze lands on that first presentation, holding it three cycles. Its
    // row must be frozen with it — the delay's enable is the same pin — and it
    // must push exactly once, on the thaw, with the third packet pushing on
    // the cycle immediately after and no recovery gap.
    const std::vector<int> stalls = {0, 1, 1, 1, 0, 0, 0};
    const std::vector<int> pushed = b.run_stream(ops, stalls);
    CHECK(pushed == std::vector<int>{0, 1, 2});
    CHECK(b.dut.disp_valid_q == 0);
}
