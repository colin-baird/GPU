// Smoke TB for alu_unit, the four-stage fully pipelined 32-lane integer
// unit + local dispatch controller (spec §4.5/§4.6) and §4.7 FIXED_ALU
// writeback client. The unit's schedule (its header ledger D2,
// user-authorized and adopted into the sim, the spec and the reference
// traces): the dispatch face cycle is EX0 (decode + the broadcast
// rank), the next is EX1 (the lane candidates + raw compares), the next is
// EX2 (select + reduce), the next is EX3 — side effects (redirect, shadow
// clear, push, JOIN outcome consumption) appear during EX3, and the fx face
// presents one cycle after that (issue→arbiter offset 6). The reference is
// hand-derived from the spec alone: RV32I lane
// semantics (§2.1), the §4.5 op encoding, the §4.2 PC-compare flush rule,
// the §2.6 divergence policy (forced fall-through, active-lanes-agree JALR
// base per §4.8.3, N-entry JOIN merge = N-1 held cycles), and the §4.7
// buffer/freeze/x0 rules — never the DUT and never the simulator.
//
// Hazards guarded as counterfactuals: a unit that compared branch DIRECTION
// instead of next-PC would flush a taken branch whose target is its own
// fall-through; a JALR base that read any inactive lane would take a stale
// word; ranks not gated by wb_stall would clobber the held due writeback
// with the frozen pipeline's next op; side effects not deduped on
// was_stalled_q would redirect twice across a stall; a drain arm gated on
// wb_stall would drop a multi-merge landing on a stalled resolve cycle and
// hang the warp's shadow; a unit separating the special class's sub-ops on
// op[4] alone would decode a §6.4 CSR read as a TMEMRD, fire the row query
// under it and write back the row instead of the constant vector.
#include "catch.hpp"

#include "Valu_unit.h"
#include "verilated.h"

#include "dispatch_tb_common.h"

#include <cstdint>
#include <cstdlib>

namespace {

using dispatch_tb::Bundle;
using dispatch_tb::Rng;
using dispatch_tb::Unit;

constexpr int kLanes = dispatch_tb::kLanes;
constexpr int kOperandWords = kLanes;

// --- §4.5 ALU op-field builders ---------------------------------------------
constexpr uint32_t kClsArith = 0;
constexpr uint32_t kClsBranch = 1;
constexpr uint32_t kClsJump = 2;
constexpr uint32_t kClsSpecial = 3;

// fn codes (spec §4.5; sim AluOp order + LUI/AUIPC).
enum Fn : uint32_t {
    kAdd = 0, kSub, kXor, kOr, kAnd, kSll, kSrl, kSra, kSlt, kSltu,
    kLui = 10, kAuipc = 11
};

// JOIN outcome encoding (dispatch_pkg::alu_join_e).
constexpr uint32_t kJnSwitch = 0;
constexpr uint32_t kJnMerge = 1;
constexpr uint32_t kJnNop = 2;

uint32_t op_arith(uint32_t fn, bool src2_imm) {
    return (kClsArith << 8) | ((src2_imm ? 1u : 0u) << 4) | fn;
}
uint32_t op_branch(uint32_t cond, bool pred_taken) {
    return (kClsBranch << 8) | ((pred_taken ? 1u : 0u) << 7) | (cond << 4);
}
uint32_t op_jump(bool is_jalr, bool pred_taken) {
    return (kClsJump << 8) | ((pred_taken ? 1u : 0u) << 7)
         | ((is_jalr ? 1u : 0u) << 4);
}
// The special class's sub-op is op[6:4] (spec §4.5): the three ops it
// carries share nothing but their home, so each is a full 3-bit code.
constexpr uint32_t kSpTmemrd = 0;
constexpr uint32_t kSpJoin = 1;
constexpr uint32_t kSpCsr = 2;

// CSR id under the CSR sub-op, op[1:0] — the low two bits of the §6.4
// address (0xC00/0xC01/0xC02).
constexpr uint32_t kCsrWarpId = 0;
constexpr uint32_t kCsrLaneId = 1;
constexpr uint32_t kCsrNumWarps = 2;

uint32_t op_special_sub(uint32_t sub, uint32_t low) {
    return (kClsSpecial << 8) | (sub << 4) | low;
}
uint32_t op_special(bool is_join) {
    return op_special_sub(is_join ? kSpJoin : kSpTmemrd, 0);
}
uint32_t op_csr(uint32_t csr_id) { return op_special_sub(kSpCsr, csr_id); }

// The §6.4 `num_warps` value the cases below drive on the launch-latched
// port. It is deliberately NOT the elaborated geometry: the CSR reports the
// LAUNCHED warp count, so a unit that answered with its own NUM_WARPS
// localparam must fail here.
constexpr uint32_t kLaunchedWarps = 3;

// Hand-derived §6.4 identity-CSR reference: the word lane `lane` of warp
// `warp` reads. Each is a constant at the ALU — no operand, no row face.
uint32_t csr_ref(uint32_t csr_id, uint32_t warp, int lane) {
    switch (csr_id) {
        case kCsrWarpId:   return warp;
        case kCsrLaneId:   return static_cast<uint32_t>(lane);
        case kCsrNumWarps: return kLaunchedWarps;
        default:           return 0;   // no fourth identity CSR exists
    }
}

// --- hand-derived RV32I lane reference (§2.1) ---------------------------------
uint32_t alu_ref(uint32_t fn, uint32_t a, uint32_t b, uint32_t imm,
                 uint32_t pc) {
    switch (fn) {
        case kAdd:  return a + b;
        case kSub:  return a - b;
        case kXor:  return a ^ b;
        case kOr:   return a | b;
        case kAnd:  return a & b;
        case kSll:  return a << (b & 31);
        case kSrl:  return a >> (b & 31);
        case kSra:  return static_cast<uint32_t>(
                        static_cast<int32_t>(a) >> (b & 31));
        case kSlt:  return static_cast<int32_t>(a) < static_cast<int32_t>(b)
                        ? 1u : 0u;
        case kSltu: return a < b ? 1u : 0u;
        case kLui:  return imm;
        case kAuipc: return pc + imm;
        default:    return 0;
    }
}

void tick(Valu_unit& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

void reset(Valu_unit& dut) {
    dut.rst_n = 0;
    dut.dp_valid_q = 0;
    dut.jn_valid = 0;
    dut.tmrow_dp_q = 0;
    dut.nwarps_q = kLaunchedWarps;
    dut.wb_stall = 0;
    dut.was_stalled_q = 0;
    tick(dut);
    tick(dut);
    dut.rst_n = 1;
}

void drive_dp(Valu_unit& dut, const Bundle& b, const uint32_t* rs1,
              const uint32_t* rs2) {
    uint32_t words[dispatch_tb::kBundleWords];
    dispatch_tb::pack_bundle(b, words);
    for (int i = 0; i < dispatch_tb::kBundleWords; i++) {
        dut.dp_bundle_q[i] = words[i];
    }
    for (int i = 0; i < kOperandWords; i++) {
        dut.dp_rs1_q[i] = rs1 != nullptr ? rs1[i] : 0;
        dut.dp_rs2_q[i] = rs2 != nullptr ? rs2[i] : 0;
    }
    dut.dp_valid_q = 1;
}

Bundle alu_bundle(uint32_t op) {
    Bundle b;
    b.warp = 3;
    b.pc = 0x8000'0100u;
    b.unit = Unit::kAlu;
    b.op = op;
    b.has_rd = true;
    b.rd = 9;
    b.active_mask = 0xFFFF'FFFFu;
    return b;
}

uint32_t tb_seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env)) : 0xA1Du;
}

}  // namespace

TEST_CASE("alu_unit: reset leaves every face quiet") {
    Valu_unit dut;
    reset(dut);
    dut.eval();
    CHECK(dut.fx_valid_q == 0);
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.bs_clear == 0);
    CHECK(dut.dv_push == 0);
    CHECK(dut.tm_req == 0);
}

TEST_CASE("alu_unit: R/I arithmetic sweep matches the RV32I reference at "
          "1 op/cycle, results four cycles behind the face") {
    Valu_unit dut;
    reset(dut);
    Rng rng(tb_seed());

    // Every fn, R-typed then I-typed, streamed back to back: op k's result
    // stands at the fx face exactly four cycles after op k's EX0 face
    // cycle (EX0 -> EX1 -> EX2 -> EX3 -> present, the offset-6 pipeline) —
    // full pipelining, a new op at the face every cycle with four in flight.
    struct Exp {
        bool valid = false;
        uint32_t warp = 0, rd = 0, mask = 0;
        uint32_t data[kLanes] = {};
    };
    Exp pipe[4];   // pipe[0] = in EX3 this cycle; pipe[3] = in EX0

    for (int src2_imm = 0; src2_imm < 2; src2_imm++) {
        for (uint32_t fn = 0; fn <= 11; fn++) {
            if (fn >= kLui && src2_imm == 0) continue;  // U-types decode I-side
            Bundle b = alu_bundle(op_arith(fn, src2_imm != 0));
            b.warp = rng.below(dispatch_tb::kNumWarps);
            b.rd = 1 + rng.below(31);
            b.imm = (fn == kSll || fn == kSrl || fn == kSra)
                        ? rng.below(32) : rng.next();
            b.active_mask = rng.next() | 1u;
            uint32_t rs1[kLanes], rs2[kLanes];
            for (int i = 0; i < kLanes; i++) {
                rs1[i] = rng.next();
                rs2[i] = (fn == kSll || fn == kSrl || fn == kSra)
                             ? rng.below(64) : rng.next();
            }
            drive_dp(dut, b, rs1, rs2);
            dut.eval();
            // Non-control ops: no side effects on any cycle.
            CHECK(dut.rdr_valid == 0);
            CHECK(dut.bs_clear == 0);
            CHECK(dut.dv_push == 0);
            // The op three back presents at the fx face this cycle.
            CHECK(dut.fx_valid_q == (pipe[0].valid ? 1 : 0));
            if (pipe[0].valid) {
                CHECK(dut.fx_warp_q == pipe[0].warp);
                CHECK(dut.fx_dest_q == pipe[0].rd);
                CHECK(dut.fx_mask_q == pipe[0].mask);
                for (int i = 0; i < kLanes; i++) {
                    CHECK(dut.fx_data_q[i] == pipe[0].data[i]);
                }
            }
            pipe[0] = pipe[1];
            pipe[1] = pipe[2];
            pipe[2] = pipe[3];
            pipe[3].valid = true;
            pipe[3].warp = b.warp;
            pipe[3].rd = b.rd;
            pipe[3].mask = b.active_mask;
            for (int i = 0; i < kLanes; i++) {
                pipe[3].data[i] = alu_ref(fn, rs1[i],
                                          src2_imm != 0 ? b.imm : rs2[i],
                                          b.imm, b.pc);
            }
            tick(dut);
        }
    }
    // Drain the four in-flight ops.
    dut.dp_valid_q = 0;
    for (int k = 0; k < 4; k++) {
        dut.eval();
        CHECK(dut.fx_valid_q == 1);
        for (int i = 0; i < kLanes; i++) {
            CHECK(dut.fx_data_q[i] == pipe[0].data[i]);
        }
        pipe[0] = pipe[1];
        pipe[1] = pipe[2];
        pipe[2] = pipe[3];
        tick(dut);
    }
    dut.eval();
    CHECK(dut.fx_valid_q == 0);  // no new op: the buffer clears naturally
}

TEST_CASE("alu_unit: x0 and no-rd ops present nothing (§4.7)") {
    Valu_unit dut;
    reset(dut);

    // rd = x0.
    Bundle b = alu_bundle(op_arith(kAdd, false));
    b.rd = 0;
    uint32_t v[kLanes] = {};
    drive_dp(dut, b, v, v);
    tick(dut);
    dut.dp_valid_q = 0;
    tick(dut);
    tick(dut);
    tick(dut);
    dut.eval();
    CHECK(dut.fx_valid_q == 0);

    // has_rd = 0 (the SETRPC/CPSHAPE shape: arith ADD, slot occupancy only).
    b = alu_bundle(op_arith(kAdd, true));
    b.has_rd = false;
    drive_dp(dut, b, v, v);
    tick(dut);
    dut.dp_valid_q = 0;
    tick(dut);
    tick(dut);
    dut.eval();   // the op's EX3 cycle
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.bs_clear == 0);
    tick(dut);
    dut.eval();
    CHECK(dut.fx_valid_q == 0);
}

TEST_CASE("alu_unit: uniform branch resolution is a PC compare, visible at "
          "EX3 (§4.2)") {
    Valu_unit dut;
    reset(dut);

    // rs1 == rs2 in every lane: BEQ taken uniformly.
    uint32_t eq[kLanes];
    for (int i = 0; i < kLanes; i++) eq[i] = 0x55u + (i << 8);

    // Helper cadence per sub-case: the face cycle (EX0) and the two compute
    // cycles carry no effects; EX3 is the resolve cycle.
    auto resolve = [&](const Bundle& b) {
        drive_dp(dut, b, eq, eq);
        dut.eval();
        CHECK(dut.rdr_valid == 0);   // EX0: nothing resolves yet
        CHECK(dut.bs_clear == 0);
        tick(dut);
        dut.dp_valid_q = 0;
        dut.eval();                  // EX1: still nothing
        CHECK(dut.rdr_valid == 0);
        CHECK(dut.bs_clear == 0);
        tick(dut);
        dut.eval();                  // EX2: still nothing
        CHECK(dut.rdr_valid == 0);
        CHECK(dut.bs_clear == 0);
        tick(dut);
        dut.eval();                  // EX3: the resolve cycle
    };

    // Predicted taken (backward branch), actually taken: no flush, shadow
    // clears the issuing warp's bit.
    Bundle b = alu_bundle(op_branch(0, true));
    b.has_rd = false;
    b.warp = 5;
    b.imm = static_cast<uint32_t>(-64);
    resolve(b);
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.bs_clear == (1u << 5));
    CHECK(dut.dv_push == 0);
    tick(dut);

    // Predicted not-taken, actually taken: flush to pc+imm.
    b.op = op_branch(0, false);
    resolve(b);
    CHECK(dut.rdr_valid == 1);
    CHECK(dut.rdr_warp == 5);
    CHECK(dut.rdr_target == b.pc + b.imm);
    CHECK(dut.bs_clear == 0);
    tick(dut);

    // Predicted taken, actually not-taken (BNE on equal lanes): flush to
    // the fall-through.
    b.op = op_branch(1, true);
    resolve(b);
    CHECK(dut.rdr_valid == 1);
    CHECK(dut.rdr_target == b.pc + 4);
    tick(dut);

    // The counterfactual: predicted taken with imm == 4 — direction is
    // wrong (not-taken) but predicted and actual next-PC coincide at pc+4.
    // A direction compare would flush; the PC compare must not.
    b.op = op_branch(1, true);
    b.imm = 4;
    resolve(b);
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.bs_clear == (1u << 5));
}

TEST_CASE("alu_unit: divergent branch forces the fall-through and pulses "
          "the push face (§2.6)") {
    Valu_unit dut;
    reset(dut);

    // Lanes 0..15 equal (taken), 16..31 differ: divergent under a full mask.
    uint32_t rs1[kLanes], rs2[kLanes];
    for (int i = 0; i < kLanes; i++) {
        rs1[i] = 0x100u + i;
        rs2[i] = (i < 16) ? rs1[i] : ~rs1[i];
    }
    Bundle b = alu_bundle(op_branch(0, true));  // BEQ, predicted taken
    b.has_rd = false;
    b.warp = 2;
    b.imm = 0x40;
    b.active_mask = 0xFFFF'FFFFu;
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    dut.dp_valid_q = 0;
    tick(dut);
    tick(dut);
    dut.eval();   // EX3
    // Always a flush to pc+4, regardless of the (here satisfied-looking)
    // prediction; never a shadow clear (the redirect consumer owns it).
    CHECK(dut.rdr_valid == 1);
    CHECK(dut.rdr_target == b.pc + 4);
    CHECK(dut.bs_clear == 0);
    CHECK(dut.dv_push == 1);
    CHECK(dut.dv_push_warp == 2);
    CHECK(dut.dv_push_other_pc == b.pc + b.imm);
    CHECK(dut.dv_push_other_mask == 0x0000'FFFFu);
    CHECK(dut.dv_push_restore_mask == 0xFFFF'FFFFu);
    tick(dut);

    // The same lanes under a mask covering only the agreeing half: uniform
    // taken, no push.
    b.active_mask = 0x0000'FFFFu;
    drive_dp(dut, b, rs1, rs2);
    tick(dut);
    dut.dp_valid_q = 0;
    tick(dut);
    tick(dut);
    dut.eval();   // EX3
    CHECK(dut.dv_push == 0);
    CHECK(dut.rdr_valid == 0);  // predicted taken, actually taken
    CHECK(dut.bs_clear == (1u << 2));
}

TEST_CASE("alu_unit: JAL links without flushing; JALR's base is the active "
          "lanes' agreed value (§2.1/§2.6/§4.8.3)") {
    Valu_unit dut;
    reset(dut);

    // JAL: predicted taken at pc+imm == actual — no flush, link pc+4.
    Bundle b = alu_bundle(op_jump(false, true));
    b.warp = 6;
    b.rd = 1;
    b.imm = 0x1000;
    uint32_t z[kLanes] = {};
    drive_dp(dut, b, z, z);
    tick(dut);
    dut.dp_valid_q = 0;
    tick(dut);
    tick(dut);
    dut.eval();   // EX3
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.bs_clear == (1u << 6));
    tick(dut);
    dut.eval();
    CHECK(dut.fx_valid_q == 1);
    CHECK(dut.fx_dest_q == 1);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data_q[i] == b.pc + 4);
    }
    tick(dut);

    // JALR: lane 0 INACTIVE with a stale word; every ACTIVE lane carries
    // the same base (the §4.8.3 agreement contract — disagreement is a
    // fatal panic, so conforming stimulus is uniform across active lanes).
    // The stale inactive value must not enter; bit 0 of the target is
    // masked (§2.1).
    uint32_t rs1[kLanes];
    for (int i = 0; i < kLanes; i++) rs1[i] = 0x4000'0001u;
    rs1[0] = 0xDEAD'0000u;  // inactive, stale
    b = alu_bundle(op_jump(true, false));
    b.rd = 1;
    b.imm = 0x10;
    b.active_mask = 0xFFFF'FFFEu;  // lane 0 off
    drive_dp(dut, b, rs1, nullptr);
    tick(dut);
    dut.dp_valid_q = 0;
    tick(dut);
    tick(dut);
    dut.eval();   // EX3
    CHECK(dut.rdr_valid == 1);
    CHECK(dut.rdr_target == ((0x4000'0001u + 0x10u) & ~1u));
    CHECK(dut.bs_clear == 0);
    tick(dut);

    // JALR whose target IS pc+4: the PC compare says no flush.
    for (int i = 1; i < kLanes; i++) rs1[i] = b.pc + 4 - 0x10;
    drive_dp(dut, b, rs1, nullptr);
    tick(dut);
    dut.dp_valid_q = 0;
    tick(dut);
    tick(dut);
    dut.eval();   // EX3
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.bs_clear == (1u << 3));
}

TEST_CASE("alu_unit: TMEMRD queries at EX0, reads the provisional row face "
          "at EX3, writes back at offset 6 (§4.6)") {
    Valu_unit dut;
    reset(dut);

    Bundle b = alu_bundle(op_special(false));
    b.rd = 12;
    // The bundle carries the RAW row literal decode shipped (spec sec 4.5);
    // the sideband carries the issue-resolved (tmem_base + literal) row. They
    // are driven to DIFFERENT values here because the row the unit queries
    // with is the resolved one -- taking the literal would read a based warp's
    // rows as if its base were zero (spec sec 2.2/2.5).
    b.imm = 0x0000'0034u;
    drive_dp(dut, b, nullptr, nullptr);
    dut.tmrow_dp_q = 0x234;
    dut.eval();
    CHECK(dut.tm_req == 1);          // EX0: the query
    CHECK(dut.tm_req_row == 0x234);
    tick(dut);
    dut.dp_valid_q = 0;
    tick(dut);                       // EX1
    tick(dut);                       // EX2
    // EX3: the row data stands now (the producer had three full cycles).
    for (int i = 0; i < kOperandWords; i++) {
        dut.tm_row[i] = 0x7000'0000u + static_cast<uint32_t>(i);
    }
    dut.eval();
    CHECK(dut.tm_req == 0);
    tick(dut);
    dut.eval();
    CHECK(dut.fx_valid_q == 1);
    CHECK(dut.fx_dest_q == 12);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data_q[i] == 0x7000'0000u + static_cast<uint32_t>(i));
    }
    tick(dut);

    // TMEMRD to x0: the query still fires; the buffer stays invalid (§4.7).
    b.rd = 0;
    drive_dp(dut, b, nullptr, nullptr);
    dut.eval();
    CHECK(dut.tm_req == 1);
    tick(dut);
    dut.dp_valid_q = 0;
    tick(dut);
    tick(dut);
    tick(dut);
    dut.eval();
    CHECK(dut.fx_valid_q == 0);
}

TEST_CASE("alu_unit: JOIN outcomes at EX3 — NOP/SWITCH/single MERGE in one "
          "cycle; an N-entry MERGE defers the clear N-1 cycles (§2.6)") {
    Valu_unit dut;
    reset(dut);
    uint32_t z[kLanes] = {};

    Bundle b = alu_bundle(op_special(true));
    b.has_rd = false;
    b.warp = 4;

    // The jn_* face stands during EX3, two cycles after the dispatch face
    // presented the JOIN (the unit header's input contract).
    auto join_resolve = [&](uint32_t outcome, uint32_t drain_n) {
        drive_dp(dut, b, z, z);
        dut.eval();
        CHECK(dut.bs_clear == 0);   // EX0: nothing resolves
        tick(dut);
        dut.dp_valid_q = 0;
        tick(dut);                  // EX1
        tick(dut);                  // EX2
        dut.jn_valid = 1;
        dut.jn_outcome = outcome;
        dut.jn_drain_n = drain_n;
        dut.eval();                 // EX3
    };

    // JOIN_NOP: fall-through, immediate clear.
    join_resolve(kJnNop, 0);
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.bs_clear == (1u << 4));
    tick(dut);
    dut.jn_valid = 0;

    // JOIN_SWITCH: redirect to the parked group's other_pc, no clear here.
    dut.jn_next_pc = 0x9000'0040u;
    join_resolve(kJnSwitch, 0);
    CHECK(dut.rdr_valid == 1);
    CHECK(dut.rdr_target == 0x9000'0040u);
    CHECK(dut.bs_clear == 0);
    tick(dut);
    dut.jn_valid = 0;

    // Single-entry MERGE: immediate clear (bit-identical to the
    // pre-drain single-cycle merge).
    join_resolve(kJnMerge, 1);
    CHECK(dut.bs_clear == (1u << 4));
    tick(dut);
    dut.jn_valid = 0;
    dut.eval();
    CHECK(dut.bs_clear == 0);

    // 4-entry MERGE: no clear at the resolve; the clear lands exactly 3
    // cycles later (one modelled stack pop per cycle).
    b.warp = 1;
    join_resolve(kJnMerge, 4);
    CHECK(dut.bs_clear == 0);       // resolve cycle: armed, no clear
    tick(dut);                      // drain_q = 3
    dut.jn_valid = 0;

    dut.eval();
    CHECK(dut.bs_clear == 0);       // drain_q = 3 -> 2
    tick(dut);
    dut.eval();
    CHECK(dut.bs_clear == 0);       // drain_q = 2 -> 1
    tick(dut);
    dut.eval();
    CHECK(dut.bs_clear == (1u << 1));  // final pop
    tick(dut);
    dut.eval();
    CHECK(dut.bs_clear == 0);
}

TEST_CASE("alu_unit: a MERGE colliding with an in-flight drain falls back "
          "to a one-cycle resolve; the drain is not clobbered (§2.6)") {
    Valu_unit dut;
    reset(dut);
    uint32_t z[kLanes] = {};

    // Warp 7's 3-entry merge: face at T, resolve (arm) at T+3 — and warp
    // 0's 2-entry merge follows one cycle behind in the pipeline, so its
    // resolve lands at T+4 while the drain runs.
    Bundle b = alu_bundle(op_special(true));
    b.has_rd = false;
    b.warp = 7;
    drive_dp(dut, b, z, z);   // T: warp 7 EX0
    tick(dut);

    b.warp = 0;
    drive_dp(dut, b, z, z);   // T+1: warp 0 EX0, warp 7 EX1
    tick(dut);

    dut.dp_valid_q = 0;       // T+2: warp 7 EX2, warp 0 EX1
    tick(dut);

    dut.jn_valid = 1;         // T+3: warp 7 EX3, warp 0 EX2
    dut.jn_outcome = kJnMerge;
    dut.jn_drain_n = 3;
    dut.eval();
    CHECK(dut.bs_clear == 0); // warp 7 arms: no immediate clear
    tick(dut);                // drain_q = 2

    dut.jn_drain_n = 2;       // T+4: warp 0 EX3, drain in flight
    dut.eval();
    CHECK(dut.bs_clear == (1u << 0));  // fallback clear; drain 2 -> 1
    tick(dut);
    dut.jn_valid = 0;

    dut.eval();
    CHECK(dut.bs_clear == (1u << 7));  // warp 7's deferred final pop
    tick(dut);
    dut.eval();
    CHECK(dut.bs_clear == 0);
}

TEST_CASE("alu_unit: the writeback stall freezes every rank and dedups "
          "side effects (§4.7)") {
    Valu_unit dut;
    reset(dut);

    // Land op X (ADD, writes back) in EX1, then let it advance while op Y
    // (a mispredicted branch) enters behind it.
    uint32_t x1[kLanes], x2[kLanes];
    for (int i = 0; i < kLanes; i++) {
        x1[i] = 0x1000u + static_cast<uint32_t>(i);
        x2[i] = 7;
    }
    Bundle bx = alu_bundle(op_arith(kAdd, false));
    bx.warp = 1;
    bx.rd = 20;
    drive_dp(dut, bx, x1, x2);
    tick(dut);                       // X -> e0 rank

    uint32_t eq[kLanes];
    for (int i = 0; i < kLanes; i++) eq[i] = 0xABu;
    Bundle by = alu_bundle(op_branch(0, false));  // BEQ predicted not-taken
    by.has_rd = false;
    by.warp = 2;
    by.imm = 0x80;
    drive_dp(dut, by, eq, eq);       // Y in EX0, X in EX1
    tick(dut);                       // e1 <- X, e0 <- Y
    dut.dp_valid_q = 0;
    tick(dut);                       // X's EX3 (an arith op: no effects)
    tick(dut);                       // fx <- X, and Y reaches EX3

    // Y's resolve cycle: X's result presents, and the arbiter stalls (an
    // LDST source preempted the due X). The TB stands in for opcol and the
    // arbiter: the face is held empty, wb_stall high, was_stalled_q the
    // registered history.
    dut.wb_stall = 1;
    dut.was_stalled_q = 0;
    dut.eval();
    CHECK(dut.rdr_valid == 1);       // Y fires ONCE, on its first EX2 cycle
    CHECK(dut.rdr_target == by.pc + by.imm);
    CHECK(dut.fx_valid_q == 1);      // X held
    CHECK(dut.fx_dest_q == 20);
    CHECK(dut.fx_data_q[0] == 0x1000u + 7u);
    tick(dut);                       // everything holds

    // Two more stalled cycles: identical re-presentation, side effects
    // deduped, X still held.
    dut.was_stalled_q = 1;
    for (int k = 0; k < 2; k++) {
        dut.eval();
        CHECK(dut.rdr_valid == 0);
        CHECK(dut.fx_valid_q == 1);
        CHECK(dut.fx_dest_q == 20);
        CHECK(dut.fx_data_q[0] == 0x1000u + 7u);
        tick(dut);
    }

    // Stall clears; the still-held Y re-evaluates without side effects
    // (was_stalled_q covers the first post-stall cycle) and, writing no
    // register, leaves the buffer empty next cycle.
    dut.wb_stall = 0;
    dut.eval();
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.fx_valid_q == 1);      // X presents through its consume cycle
    tick(dut);                       // fx <- Y (invalid: no rd)
    dut.was_stalled_q = 0;
    dut.eval();
    CHECK(dut.fx_valid_q == 0);
}

TEST_CASE("alu_unit: a stall landing on a multi-merge resolve keeps the "
          "arm and stretches the drain (§2.6/§4.7)") {
    Valu_unit dut;
    reset(dut);
    uint32_t z[kLanes] = {};

    // The 3-entry MERGE's resolve cycle (EX3) is STALLED: the arm must
    // commit anyway (a stall-gated arm would drop it and hang the warp's
    // shadow).
    Bundle b = alu_bundle(op_special(true));
    b.has_rd = false;
    b.warp = 6;
    drive_dp(dut, b, z, z);
    tick(dut);                       // -> e0 rank
    dut.dp_valid_q = 0;
    tick(dut);                       // -> e1 rank
    tick(dut);                       // -> e2 rank: the resolve cycle stands
    dut.jn_valid = 1;
    dut.jn_outcome = kJnMerge;
    dut.jn_drain_n = 3;
    dut.wb_stall = 1;
    dut.was_stalled_q = 0;
    dut.eval();                      // stalled resolve cycle
    CHECK(dut.bs_clear == 0);
    tick(dut);                       // armed: drain_q = 2

    // One more stalled cycle: the drain HOLDS (no pop).
    dut.was_stalled_q = 1;
    dut.eval();
    CHECK(dut.bs_clear == 0);
    tick(dut);                       // still 2

    // Stall clears.
    dut.wb_stall = 0;
    dut.jn_valid = 0;
    dut.eval();
    CHECK(dut.bs_clear == 0);        // drain_q 2 -> 1 at this edge
    tick(dut);
    dut.was_stalled_q = 0;
    dut.eval();
    CHECK(dut.bs_clear == (1u << 6));  // final pop
    tick(dut);
    dut.eval();
    CHECK(dut.bs_clear == 0);
}

TEST_CASE("alu_unit: the three identity CSRs read as constant vectors, "
          "streamed at 1 op/cycle (§6.4)") {
    Valu_unit dut;
    reset(dut);
    Rng rng(tb_seed());

    // The provisional row face is poisoned for the whole case: a CSR read
    // must never source it, on any cycle.
    for (int i = 0; i < kOperandWords; i++) {
        dut.tm_row[i] = 0xBAD0'0000u + static_cast<uint32_t>(i);
    }

    struct Exp {
        bool valid = false;
        uint32_t warp = 0, rd = 0, mask = 0;
        uint32_t data[kLanes] = {};
    };
    Exp pipe[4];   // pipe[0] = presenting this cycle; pipe[3] = in EX0

    const uint32_t ids[3] = {kCsrWarpId, kCsrLaneId, kCsrNumWarps};
    for (int rep = 0; rep < 8; rep++) {
        for (uint32_t k = 0; k < 3; k++) {
            const uint32_t id = ids[k];
            Bundle b = alu_bundle(op_csr(id));
            b.warp = rng.below(dispatch_tb::kNumWarps);
            b.rd = 1 + rng.below(31);
            b.imm = rng.next();          // a CSR read has no immediate role
            b.active_mask = rng.next() | 1u;
            // rs1 = rs2 = x0 and the unit reads no operand: whatever the
            // GPRF happens to present must not reach the result.
            uint32_t g1[kLanes], g2[kLanes];
            for (int i = 0; i < kLanes; i++) {
                g1[i] = rng.next();
                g2[i] = rng.next();
            }
            drive_dp(dut, b, g1, g2);
            dut.eval();
            // EX0: no row query (the sub-op disambiguation) and no control
            // side effect on any cycle — a CSR resolves nothing.
            CHECK(dut.tm_req == 0);
            CHECK(dut.rdr_valid == 0);
            CHECK(dut.bs_clear == 0);
            CHECK(dut.dv_push == 0);
            // The op three back presents at the fx face this cycle.
            CHECK(dut.fx_valid_q == (pipe[0].valid ? 1 : 0));
            if (pipe[0].valid) {
                CHECK(dut.fx_warp_q == pipe[0].warp);
                CHECK(dut.fx_dest_q == pipe[0].rd);
                CHECK(dut.fx_mask_q == pipe[0].mask);
                for (int i = 0; i < kLanes; i++) {
                    CHECK(dut.fx_data_q[i] == pipe[0].data[i]);
                }
            }
            pipe[0] = pipe[1];
            pipe[1] = pipe[2];
            pipe[2] = pipe[3];
            pipe[3].valid = true;
            pipe[3].warp = b.warp;
            pipe[3].rd = b.rd;
            pipe[3].mask = b.active_mask;
            for (int i = 0; i < kLanes; i++) {
                pipe[3].data[i] = csr_ref(id, b.warp, i);
            }
            tick(dut);
        }
    }
    // Drain the four in flight.
    dut.dp_valid_q = 0;
    for (int k = 0; k < 4; k++) {
        dut.eval();
        CHECK(dut.fx_valid_q == 1);
        CHECK(dut.fx_dest_q == pipe[0].rd);
        for (int i = 0; i < kLanes; i++) {
            CHECK(dut.fx_data_q[i] == pipe[0].data[i]);
        }
        pipe[0] = pipe[1];
        pipe[1] = pipe[2];
        pipe[2] = pipe[3];
        tick(dut);
    }
    dut.eval();
    CHECK(dut.fx_valid_q == 0);
}

TEST_CASE("alu_unit: a CSR read and a TMEMRD are distinct special sub-ops "
          "back to back (§4.5/§4.6/§6.4)") {
    Valu_unit dut;
    reset(dut);

    // T: the CSR (lane_id, warp 5, rd 7). T+1: the TMEMRD (rd 8, resolved
    // row 0x123) one cycle behind it in the same pipeline.
    Bundle bc = alu_bundle(op_csr(kCsrLaneId));
    bc.warp = 5;
    bc.rd = 7;
    bc.imm = 0x0000'0023u;   // would be a row literal for a TMEMRD
    drive_dp(dut, bc, nullptr, nullptr);
    dut.tmrow_dp_q = 0x123;
    dut.eval();
    CHECK(dut.tm_req == 0);            // T: the CSR raises no row query
    tick(dut);

    Bundle bt = alu_bundle(op_special(false));
    bt.warp = 5;
    bt.rd = 8;
    bt.imm = 0x0000'0023u;
    drive_dp(dut, bt, nullptr, nullptr);
    dut.tmrow_dp_q = 0x123;
    dut.eval();
    CHECK(dut.tm_req == 1);            // T+1: the TMEMRD does
    CHECK(dut.tm_req_row == 0x123);
    tick(dut);

    dut.dp_valid_q = 0;
    dut.eval();                        // T+2
    CHECK(dut.tm_req == 0);
    tick(dut);

    // T+3 — the CSR's EX3, with the row face carrying a value it must not
    // take (the producer's window belongs to the TMEMRD behind it).
    for (int i = 0; i < kOperandWords; i++) {
        dut.tm_row[i] = 0xBAD0'0000u + static_cast<uint32_t>(i);
    }
    dut.eval();
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.bs_clear == 0);
    tick(dut);

    // T+4 — the CSR presents; the TMEMRD's EX3 stands, so its row lands now.
    dut.eval();
    CHECK(dut.fx_valid_q == 1);
    CHECK(dut.fx_warp_q == 5);
    CHECK(dut.fx_dest_q == 7);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data_q[i] == static_cast<uint32_t>(i));
    }
    for (int i = 0; i < kOperandWords; i++) {
        dut.tm_row[i] = 0x7000'0000u + static_cast<uint32_t>(i);
    }
    dut.eval();
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data_q[i] == static_cast<uint32_t>(i));  // registered
    }
    tick(dut);

    // T+5 — the TMEMRD presents its row.
    dut.eval();
    CHECK(dut.fx_valid_q == 1);
    CHECK(dut.fx_dest_q == 8);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data_q[i] == 0x7000'0000u + static_cast<uint32_t>(i));
    }
}

TEST_CASE("alu_unit: JOIN still resolves beside a CSR read under the "
          "widened special sub-op (§2.6/§6.4)") {
    Valu_unit dut;
    reset(dut);
    uint32_t z[kLanes] = {};

    // T: warp 4's JOIN. T+1: warp 6's warp_id read, one cycle behind.
    Bundle bj = alu_bundle(op_special(true));
    bj.has_rd = false;
    bj.warp = 4;
    drive_dp(dut, bj, z, z);
    tick(dut);

    Bundle bc = alu_bundle(op_csr(kCsrWarpId));
    bc.warp = 6;
    bc.rd = 11;
    drive_dp(dut, bc, z, z);
    dut.eval();
    CHECK(dut.tm_req == 0);
    tick(dut);

    dut.dp_valid_q = 0;
    tick(dut);                         // T+2

    // T+3 — the JOIN's resolve cycle: a fall-through outcome clears its
    // warp's shadow.
    dut.jn_valid = 1;
    dut.jn_outcome = kJnNop;
    dut.jn_drain_n = 0;
    dut.eval();
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.bs_clear == (1u << 4));
    tick(dut);

    // T+4 — the CSR's resolve cycle: it clears no shadow and redirects
    // nothing even with the JOIN face still standing, because it is not a
    // JOIN. The JOIN writes back nothing (has_rd = 0).
    dut.eval();
    CHECK(dut.bs_clear == 0);
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.fx_valid_q == 0);
    tick(dut);
    dut.jn_valid = 0;

    // T+5 — the CSR presents warp 6 in every lane.
    dut.eval();
    CHECK(dut.fx_valid_q == 1);
    CHECK(dut.fx_warp_q == 6);
    CHECK(dut.fx_dest_q == 11);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data_q[i] == 6u);
    }
}

TEST_CASE("alu_unit: a CSR read to x0 presents nothing (§4.7)") {
    Valu_unit dut;
    reset(dut);

    Bundle b = alu_bundle(op_csr(kCsrNumWarps));
    b.rd = 0;
    drive_dp(dut, b, nullptr, nullptr);
    dut.eval();
    CHECK(dut.tm_req == 0);
    tick(dut);
    dut.dp_valid_q = 0;
    tick(dut);
    tick(dut);
    tick(dut);
    dut.eval();
    CHECK(dut.fx_valid_q == 0);
}
