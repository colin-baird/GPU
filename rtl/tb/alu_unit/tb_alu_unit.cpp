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
// word; ranks not gated by wb_stall_q would clobber the held due writeback
// with the frozen pipeline's next op; side effects not deduped on
// was_frozen_q would redirect twice across a freeze; a drain arm gated on
// wb_stall_q would drop a multi-merge landing on a frozen resolve cycle and
// hang the warp's shadow; a unit separating the special class's sub-ops on
// op[4] alone would decode a §6.4 CSR read as a TMEMRD, fire the row query
// under it and write back the row instead of the constant vector.
//
// The §4.7 stall is REGISTERED, which is what the freeze cases below turn
// on: wb_stall_q high means the edge ending this cycle is frozen, so the
// freeze lands one edge AFTER the collision that computed it. The result
// rank is therefore never held against the arbiter — the edge out of a
// preempted present cycle is still unfrozen and overwrites it — and a skid
// rank behind it carries the preempted entry.
//
// BOTH RANKS SIT BEHIND ONE PIN. The unit does the §4.7 selection itself:
// `fx_*` is the SELECTED face — the skid rank on a cycle whose wb_stall_q is
// high, the result rank on a cycle whose wb_stall_q is low — so it is
// combinational on wb_stall_q, and every read of it below is taken with this
// cycle's freeze already driven and evaluated. What the arbiter can take on a
// cycle is exactly what stands on this pin, which makes the pin the whole
// observable contract: a unit carrying only a result rank would show an empty
// face on the frozen cycle and lose the entry outright; a skid whose valid
// copied under the result rank's valid rather than unconditionally would
// re-present, on a later freeze, an entry the arbiter already consumed; and
// because this unit issues one op per cycle it is the only fixed-latency
// client that can hold two DISTINCT entries at once, so a skid that captured
// the result rank's SUCCESSOR instead of its pre-edge value shows up here as
// the wrong entry on the face across a freeze edge — invisible on the other
// two units, and fatal here. An inverted select fails the same way.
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
constexpr uint32_t kCsrSmId = 3;
constexpr uint32_t kCsrNumSms = 4;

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

// The §6.4 sm_id/num_sms straps the cases below drive. Deliberately NOT the
// single-SM tie-off values (0 and 1): a unit that hardwired either instead
// of reading its pin must fail here.
constexpr uint32_t kSmId = 5;
constexpr uint32_t kNumSms = 7;

// Hand-derived §6.4 identity-CSR reference: the word lane `lane` of warp
// `warp` reads. Each is a constant at the ALU — no operand, no row face.
uint32_t csr_ref(uint32_t csr_id, uint32_t warp, int lane) {
    switch (csr_id) {
        case kCsrWarpId:   return warp;
        case kCsrLaneId:   return static_cast<uint32_t>(lane);
        case kCsrNumWarps: return kLaunchedWarps;
        case kCsrSmId:     return kSmId;
        case kCsrNumSms:   return kNumSms;
        default:           return 0;   // ids 5-7 are unencodable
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
    dut.sm_id = kSmId;
    dut.num_sms = kNumSms;
    dut.wb_stall_q = 0;
    dut.wb_stall_skid_q = 0;
    dut.was_frozen_q = 0;
    tick(dut);
    tick(dut);
    dut.rst_n = 1;
}

// Drives the arbiter's two REGISTERED freeze bits (§4.7) as the delayed pair
// they are: wb_stall_q is a level meaning "the edge ending this cycle is
// frozen", and was_frozen_q is that same bit one cycle later, so
// was_frozen_q(w) = wb_stall_q(w-1) always. Driving them independently would
// let this TB prove a dedup rule the composition can never present. Call
// stand() exactly once per cycle, before that cycle's checks.
class FreezePair {
  public:
    explicit FreezePair(Valu_unit& dut) : dut_(&dut) {}

    void stand(bool frozen) {
        dut_->wb_stall_q = frozen ? 1 : 0;
        dut_->wb_stall_skid_q = frozen ? 0xF : 0;   // every replica carries the one stall
        dut_->was_frozen_q = prev_ ? 1 : 0;
        prev_ = frozen;
    }

  private:
    Valu_unit* dut_;
    bool prev_ = false;
};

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
    CHECK(dut.fx_valid == 0);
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
            CHECK(dut.fx_valid == (pipe[0].valid ? 1 : 0));
            if (pipe[0].valid) {
                CHECK(dut.fx_warp == pipe[0].warp);
                CHECK(dut.fx_dest == pipe[0].rd);
                CHECK(dut.fx_mask == pipe[0].mask);
                for (int i = 0; i < kLanes; i++) {
                    CHECK(dut.fx_data[i] == pipe[0].data[i]);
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
        CHECK(dut.fx_valid == 1);
        for (int i = 0; i < kLanes; i++) {
            CHECK(dut.fx_data[i] == pipe[0].data[i]);
        }
        pipe[0] = pipe[1];
        pipe[1] = pipe[2];
        pipe[2] = pipe[3];
        tick(dut);
    }
    dut.eval();
    CHECK(dut.fx_valid == 0);  // no new op: the buffer clears naturally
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
    CHECK(dut.fx_valid == 0);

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
    CHECK(dut.fx_valid == 0);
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
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_dest == 1);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data[i] == b.pc + 4);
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
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_dest == 12);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data[i] == 0x7000'0000u + static_cast<uint32_t>(i));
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
    CHECK(dut.fx_valid == 0);
}

TEST_CASE("alu_unit: a frozen TMEMRD resolve re-reads the held row face and "
          "its result reaches the skid rank (§4.6/§4.7)") {
    // TMEMRD retires on the ALU's ranks like any other ALU op (§4.7), but its
    // data is the §4.6 row face rather than a lane computation, and the face
    // is a PROVISIONAL input the producer holds through a re-presentation.
    // Two claims here: a frozen EX3 re-evaluates the row select identically
    // (a unit that consumed the face on its first evaluation would write a
    // stale or half-updated row on the repeat), and the row result is a
    // skid-rank payload like any other (a three-way EX3 select fed straight
    // to the arbiter rather than latched into the ranks would lose it).
    Valu_unit dut;
    reset(dut);
    FreezePair fz(dut);

    Bundle b = alu_bundle(op_special(false));
    b.warp = 3;
    b.rd = 12;
    b.imm = 0x0000'0034u;            // the raw literal: never the queried row
    fz.stand(false);
    drive_dp(dut, b, nullptr, nullptr);
    dut.tmrow_dp_q = 0x234;
    dut.eval();
    CHECK(dut.tm_req == 1);
    CHECK(dut.tm_req_row == 0x234);
    tick(dut);
    dut.dp_valid_q = 0;
    fz.stand(false);
    tick(dut);                       // EX1
    fz.stand(false);
    tick(dut);                       // EX2

    // EX3 stands, and the domain freezes on it for two cycles. The producer
    // holds the row face across the freeze, as its input contract requires.
    for (int i = 0; i < kOperandWords; i++) {
        dut.tm_row[i] = 0x7000'0000u + static_cast<uint32_t>(i);
    }
    for (int c = 0; c < 2; c++) {
        fz.stand(true);
        dut.eval();
        INFO("frozen EX3 cycle " << c);
        CHECK(dut.tm_req == 0);      // the query belongs to EX0, not here
        // Frozen, so the face is the skid rank -- and nothing has ever
        // presented, so it is empty: the freeze delays the present.
        CHECK(dut.fx_valid == 0);
        tick(dut);
    }
    fz.stand(false);
    dut.eval();
    CHECK(dut.fx_valid == 0);      // the third (thawed) EX3 evaluation
    tick(dut);                       // the unfrozen edge that latches the row

    // The row face is poisoned from here on: the result must already be in
    // the rank, not re-read from the face at present time.
    for (int i = 0; i < kOperandWords; i++) {
        dut.tm_row[i] = 0xBAD0'0000u + static_cast<uint32_t>(i);
    }
    fz.stand(false);
    dut.eval();
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_warp == 3);
    CHECK(dut.fx_dest == 12);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data[i] == 0x7000'0000u + static_cast<uint32_t>(i));
    }
    tick(dut);                       // preempted: the entry moves to the skid

    // Frozen: the face switches to the skid rank, and the row result must
    // still stand there byte for byte -- the entry the result rank's
    // overwrite discarded. The face poisoning above is still in effect, so a
    // rank re-reading tm_row at present time would show 0xBAD0_xxxx here.
    fz.stand(true);
    dut.eval();
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_warp == 3);
    CHECK(dut.fx_dest == 12);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data[i] == 0x7000'0000u + static_cast<uint32_t>(i));
    }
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

TEST_CASE("alu_unit: the selected face switches to the held result across a "
          "freeze edge, and side effects dedup (§4.7)") {
    Valu_unit dut;
    reset(dut);
    FreezePair fz(dut);

    // Three ops at the face on consecutive cycles (full pipelining): A and B
    // both write back, Y is a mispredicted branch that writes nothing.
    //   face   A@F0  B@F1  Y@F2
    //   EX3    A@F3  B@F4  Y@F5
    //   fx     A@F4  B@F5
    // The LDST port preempts A at F4. The stall that collision computes is
    // REGISTERED, so the freeze lands at F5: the edge out of F4 is still
    // unfrozen, overwrites the result rank with B, and the skid rank
    // captures A on that same edge. This unit is the only fixed client that
    // can hold two DISTINCT entries at once, so the face is the whole test:
    // A on F4 (unfrozen, the result rank), A again on F5/F6 (frozen, the
    // skid), and B on F7 (thawed, the result rank). A skid that captured its
    // SUCCESSOR would put B on the face at F5; an inverted select would put B
    // at F5 and A at F7; a unit with no skid would show nothing at F5.
    uint32_t a1[kLanes], a2[kLanes], b1[kLanes], b2[kLanes], eq[kLanes];
    for (int i = 0; i < kLanes; i++) {
        a1[i] = 0x1000u + static_cast<uint32_t>(i);
        a2[i] = 7;
        b1[i] = 0x2000u + static_cast<uint32_t>(i);
        b2[i] = 9;
        eq[i] = 0xABu;
    }
    Bundle ba = alu_bundle(op_arith(kAdd, false));
    ba.warp = 1;
    ba.rd = 20;
    Bundle bb = alu_bundle(op_arith(kAdd, false));
    bb.warp = 3;
    bb.rd = 21;
    Bundle by = alu_bundle(op_branch(0, false));   // BEQ predicted not-taken
    by.has_rd = false;
    by.warp = 2;
    by.imm = 0x80;

    fz.stand(false);
    drive_dp(dut, ba, a1, a2);
    tick(dut);                       // F0
    fz.stand(false);
    drive_dp(dut, bb, b1, b2);
    tick(dut);                       // F1
    fz.stand(false);
    drive_dp(dut, by, eq, eq);
    tick(dut);                       // F2
    dut.dp_valid_q = 0;

    // F3 — A's EX3 (an ADD resolves nothing) and nothing has presented yet.
    fz.stand(false);
    dut.eval();
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.fx_valid == 0);
    tick(dut);

    // F4 — A presents and the LDST source takes the port. The freeze this
    // collision computes is invisible until F5.
    fz.stand(false);
    dut.eval();
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_warp == 1);
    CHECK(dut.fx_dest == 20);
    CHECK(dut.fx_data[0] == 0x1000u + 7u);
    CHECK(dut.rdr_valid == 0);       // B is in EX3: an ADD resolves nothing
    tick(dut);

    // F5 — frozen. The result rank now carries B (the overwrite happened on
    // the unfrozen F4 edge), but the face selects the skid rank, which
    // carries A — the entry that overwrite discarded. A face showing B here
    // means either the skid captured its successor or the select is
    // inverted; a face showing nothing means there is no skid at all. Y's
    // first EX3 evaluation is this frozen cycle, so its redirect fires here,
    // once.
    fz.stand(true);
    dut.eval();
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_warp == 1);
    CHECK(dut.fx_dest == 20);
    CHECK(dut.fx_mask == ba.active_mask);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data[i] == 0x1000u + static_cast<uint32_t>(i) + 7u);
    }
    CHECK(dut.rdr_valid == 1);
    CHECK(dut.rdr_warp == 2);
    CHECK(dut.rdr_target == by.pc + by.imm);
    CHECK(dut.bs_clear == 0);
    CHECK(dut.dv_push == 0);
    tick(dut);

    // F6 — still frozen: A stands on the face unchanged (a frozen edge moves
    // neither rank) and Y's redirect is deduped on was_frozen_q.
    fz.stand(true);
    dut.eval();
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_dest == 20);
    CHECK(dut.fx_data[0] == 0x1000u + 7u);
    tick(dut);

    // F7 — thawed, but Y is still the e2 occupant (the F6 edge was frozen),
    // so was_frozen_q still covers it. The face switches back to the result
    // rank: B, on the very cycle the port is free again. This is the §4.7
    // schedule — held loser on the frozen cycle, its successor on the cycle
    // after — and F5/F6 were A's only drain window.
    fz.stand(false);
    dut.eval();
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_warp == 3);
    CHECK(dut.fx_dest == 21);
    CHECK(dut.fx_data[0] == 0x2000u + 9u);
    tick(dut);

    // F8 — the unfrozen F7 edge retired Y (no rd: nothing presents) and slid
    // B into the skid rank, so the result rank is empty and the face reads
    // empty with it.
    fz.stand(false);
    dut.eval();
    CHECK(dut.rdr_valid == 0);
    CHECK(dut.fx_valid == 0);
    tick(dut);

    // F9 — freezing again shows the skid, which the unfrozen F8 edge emptied:
    // its valid copy is unconditional, so an empty result rank clears it. A
    // skid that copied its valid only under the result rank's valid would
    // still hold B here and hand the arbiter B a second time.
    fz.stand(true);
    dut.eval();
    CHECK(dut.fx_valid == 0);
}

TEST_CASE("alu_unit: a preempted result stands on the face for the whole "
          "freeze and clears on the first unfrozen edge (§4.7)") {
    // The minimal shape of the same contract, with an empty pipeline behind
    // the result so the held entry stands alone: a result on the face at
    // cycle w whose next cycle is frozen must stand on the face at w+1 byte
    // for byte (the skid captured what the empty EX3 overwrote), and must
    // clear on the first unfrozen edge after the thaw -- observed by
    // freezing once more and finding the face empty.
    Valu_unit dut;
    reset(dut);
    FreezePair fz(dut);

    uint32_t r1[kLanes], r2[kLanes];
    for (int i = 0; i < kLanes; i++) {
        r1[i] = 0xDEAD'0000u + static_cast<uint32_t>(i);
        r2[i] = 0x11u * static_cast<uint32_t>(i + 1);
    }
    Bundle b = alu_bundle(op_arith(kXor, false));
    b.warp = 6;
    b.rd = 29;
    b.active_mask = 0x0F0F'00FFu;

    fz.stand(false);
    drive_dp(dut, b, r1, r2);
    tick(dut);                       // F0 (the face)
    dut.dp_valid_q = 0;
    for (int c = 1; c <= 3; c++) {   // F1..F3: EX1, EX2, EX3
        fz.stand(false);
        dut.eval();
        CHECK(dut.fx_valid == 0);
        tick(dut);
    }

    // F4 — the present cycle, and the cycle the LDST source preempts it.
    fz.stand(false);
    dut.eval();
    CHECK(dut.fx_valid == 1);
    tick(dut);

    // F5 — frozen. The result rank was overwritten by an EMPTY EX3 (nothing
    // followed the op), so the entry stands on the face only because the
    // skid captured it. Every field must match.
    fz.stand(true);
    dut.eval();
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_warp == b.warp);
    CHECK(dut.fx_dest == b.rd);
    CHECK(dut.fx_mask == b.active_mask);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data[i] == (r1[i] ^ r2[i]));
    }
    tick(dut);

    // F6, F7 — the freeze stands and so does the entry.
    for (int c = 0; c < 2; c++) {
        fz.stand(true);
        dut.eval();
        CHECK(dut.fx_valid == 1);
        CHECK(dut.fx_dest == b.rd);
        CHECK(dut.fx_data[0] == (r1[0] ^ r2[0]));
        tick(dut);
    }

    // F8 — thawed: the face is the empty result rank again, so the entry's
    // drain window was F5..F7 and nothing is owed here.
    fz.stand(false);
    dut.eval();
    CHECK(dut.fx_valid == 0);
    tick(dut);                       // the unfrozen edge that clears the skid

    // F9 — freeze once more, the only way to look at the skid: the unfrozen
    // F8 edge copied the empty result rank over it, so the face is empty. A
    // skid that copied its valid only under the result rank's valid would
    // still present the entry here, a second time.
    fz.stand(true);
    dut.eval();
    CHECK(dut.fx_valid == 0);
}

TEST_CASE("alu_unit: a result held only in the skid rank is still occupancy "
          "(§4.5 panic drain)") {
    // The unit's panic-drain query ORs the pipeline ranks with BOTH writeback
    // ranks. This case builds the state where every term but the skid is
    // provably zero — one op, four cycles past its EX3, its result preempted
    // into the skid rank — and requires the entry to stand on the face for as
    // long as the domain is frozen. An occupancy query that omitted the skid
    // would call the unit idle with a writeback still owed a port cycle, and
    // the §4.8 drain would tear the SM down over it. The face is the
    // observable: while frozen it IS the skid, so a valid face is an entry
    // still owed.
    Valu_unit dut;
    reset(dut);
    FreezePair fz(dut);

    uint32_t r1[kLanes], r2[kLanes];
    for (int i = 0; i < kLanes; i++) {
        r1[i] = 0x5A5Au + static_cast<uint32_t>(i);
        r2[i] = 3;
    }
    Bundle b = alu_bundle(op_arith(kAdd, false));
    b.warp = 7;
    b.rd = 4;

    fz.stand(false);
    drive_dp(dut, b, r1, r2);
    tick(dut);
    dut.dp_valid_q = 0;              // nothing else ever enters the unit
    for (int c = 1; c <= 4; c++) {   // F1..F4, F4 the present cycle
        fz.stand(false);
        dut.eval();
        tick(dut);
    }
    fz.stand(true);
    dut.eval();
    CHECK(dut.fx_valid == 1);        // the skid: the unit is NOT idle

    for (int c = 0; c < 12; c++) {
        tick(dut);
        fz.stand(true);
        dut.eval();
        INFO("frozen cycle " << c);
        CHECK(dut.fx_valid == 1);
        CHECK(dut.fx_warp == b.warp);
        CHECK(dut.fx_dest == b.rd);
        CHECK(dut.fx_data[0] == 0x5A5Au + 3u);
        CHECK(dut.rdr_valid == 0);   // nothing in flight can resolve
        CHECK(dut.bs_clear == 0);
        CHECK(dut.dv_push == 0);
    }
    tick(dut);
    fz.stand(false);
    dut.eval();
    // Thawed: the face is the empty result rank. The entry had every frozen
    // cycle above to drain, so nothing is owed on this pin any more.
    CHECK(dut.fx_valid == 0);
    tick(dut);                       // the unfrozen edge that clears the skid
    fz.stand(true);
    dut.eval();
    CHECK(dut.fx_valid == 0);        // now, and only now, the unit is idle
}

TEST_CASE("alu_unit: every once-per-op side effect fires exactly once across "
          "a two-cycle freeze (§4.2/§4.7)") {
    // The dedup keys on was_frozen_q — the arbiter's PREVIOUS-edge-frozen bit
    // — and the pair is driven here as the arbiter registers it,
    // was_frozen_q(w) = wb_stall_q(w-1). A gate keyed on the freeze LEVEL
    // would suppress the op's first (unfrozen) evaluation and fire on the
    // repeat instead; an ungated one would fire once per frozen cycle,
    // pushing a duplicate redirect at the front end and a duplicate entry at
    // the reconvergence stack. The op's EX3 is frozen for two cycles, so it
    // is evaluated THREE times (the third is the thawed cycle whose e2 rank
    // the frozen edge held), and each effect must fire on the FIRST of the
    // three — the count alone cannot tell a level-keyed gate apart from the
    // contract, since that gate also fires exactly once, just two cycles
    // late and after the redirect consumer has already fetched down the
    // wrong path.
    struct Tally {
        int rdr = 0;
        int bsc = 0;
        int push = 0;
        // The evaluation index each effect fired on, counted from the op's
        // FIRST EX3 cycle. Anything but 0 means the gate deferred the effect
        // to a repeat evaluation: the count alone would still read 1.
        int rdr_at = -1;
        int bsc_at = -1;
        int push_at = -1;
        uint32_t rdr_target = 0;
        uint32_t rdr_warp = 0;
        uint32_t bsc_bits = 0;
    };
    auto run = [](const Bundle& b, const uint32_t* r1, const uint32_t* r2) {
        Valu_unit dut;
        reset(dut);
        FreezePair fz(dut);
        Tally t;
        fz.stand(false);
        drive_dp(dut, b, r1, r2);
        tick(dut);                   // the face cycle
        dut.dp_valid_q = 0;
        for (int c = 0; c < 2; c++) {   // EX1, EX2: nothing resolves
            fz.stand(false);
            dut.eval();
            CHECK(dut.rdr_valid == 0);
            CHECK(dut.bs_clear == 0);
            CHECK(dut.dv_push == 0);
            tick(dut);
        }
        // EX3 frozen, EX3 frozen again, then three thawed cycles.
        for (int c = 0; c < 5; c++) {
            fz.stand(c < 2);
            dut.eval();
            if (dut.rdr_valid != 0) {
                if (t.rdr == 0) t.rdr_at = c;
                t.rdr++;
                t.rdr_target = dut.rdr_target;
                t.rdr_warp = dut.rdr_warp;
            }
            if (dut.bs_clear != 0) {
                if (t.bsc == 0) t.bsc_at = c;
                t.bsc++;
                t.bsc_bits = dut.bs_clear;
            }
            if (dut.dv_push != 0) {
                if (t.push == 0) t.push_at = c;
                t.push++;
            }
            tick(dut);
        }
        return t;
    };

    uint32_t eq[kLanes];
    for (int i = 0; i < kLanes; i++) eq[i] = 0x77u;

    // (a) A mispredicted branch: one redirect, no shadow clear.
    {
        Bundle b = alu_bundle(op_branch(0, false));   // BEQ predicted not-taken
        b.has_rd = false;
        b.warp = 2;
        b.imm = 0x120;
        const Tally t = run(b, eq, eq);
        CHECK(t.rdr == 1);
        CHECK(t.rdr_at == 0);        // on the FIRST presentation, frozen or not
        CHECK(t.rdr_warp == 2);
        CHECK(t.rdr_target == b.pc + b.imm);
        CHECK(t.bsc == 0);
        CHECK(t.push == 0);
    }

    // (b) A correctly-predicted branch: one shadow clear, no redirect.
    {
        Bundle b = alu_bundle(op_branch(0, true));    // BEQ predicted taken
        b.has_rd = false;
        b.warp = 5;
        b.imm = static_cast<uint32_t>(-32);
        const Tally t = run(b, eq, eq);
        CHECK(t.rdr == 0);
        CHECK(t.bsc == 1);
        CHECK(t.bsc_at == 0);
        CHECK(t.bsc_bits == (1u << 5));
        CHECK(t.push == 0);
    }

    // (c) A divergent branch: one redirect to the fall-through AND one
    // divergence push — two independent side effects on the same evaluation,
    // each deduped on its own.
    {
        uint32_t d1[kLanes], d2[kLanes];
        for (int i = 0; i < kLanes; i++) {
            d1[i] = 0x200u + static_cast<uint32_t>(i);
            d2[i] = (i < 16) ? d1[i] : ~d1[i];
        }
        Bundle b = alu_bundle(op_branch(0, true));
        b.has_rd = false;
        b.warp = 4;
        b.imm = 0x40;
        const Tally t = run(b, d1, d2);
        CHECK(t.rdr == 1);
        CHECK(t.rdr_at == 0);
        CHECK(t.rdr_warp == 4);
        CHECK(t.rdr_target == b.pc + 4);
        CHECK(t.bsc == 0);
        CHECK(t.push == 1);
        CHECK(t.push_at == 0);
    }
}

TEST_CASE("alu_unit: a freeze landing on a multi-merge resolve keeps the "
          "arm and stretches the drain (§2.6/§4.7)") {
    Valu_unit dut;
    reset(dut);
    FreezePair fz(dut);
    uint32_t z[kLanes] = {};

    // The 3-entry MERGE's resolve cycle (EX3) is FROZEN on its first
    // evaluation — legal under the registered stall, whose freeze lands one
    // edge after a collision this op had no part in. The arm must commit
    // anyway (an arm gated on wb_stall_q would drop it and hang the warp's
    // shadow); the drain ADVANCE must not (an ungated advance would pop the
    // deferred clears while the domain that consumes them stood still).
    Bundle b = alu_bundle(op_special(true));
    b.has_rd = false;
    b.warp = 6;
    fz.stand(false);
    drive_dp(dut, b, z, z);
    tick(dut);                       // J0 -> e0 rank
    dut.dp_valid_q = 0;
    fz.stand(false);
    tick(dut);                       // J1 -> e1 rank
    fz.stand(false);
    tick(dut);                       // J2 -> e2 rank: the resolve cycle stands

    dut.jn_valid = 1;
    dut.jn_outcome = kJnMerge;
    dut.jn_drain_n = 3;
    fz.stand(true);
    dut.eval();                      // J3: the frozen resolve cycle
    CHECK(dut.bs_clear == 0);
    CHECK(dut.fx_valid == 0);        // a JOIN writes no register — and the
                                     // face is the skid on this frozen cycle,
                                     // so neither rank is holding one either
    tick(dut);                       // armed: drain_q = 2

    // One more frozen cycle: the drain HOLDS (no pop, no re-arm).
    fz.stand(true);
    dut.eval();
    CHECK(dut.bs_clear == 0);
    tick(dut);                       // still 2

    // Thawed. The op is still the e2 occupant, so was_frozen_q suppresses a
    // second arm, and the drain counter advances 2 -> 1 at this edge.
    fz.stand(false);
    dut.jn_valid = 0;
    dut.eval();
    CHECK(dut.bs_clear == 0);
    tick(dut);
    fz.stand(false);
    dut.eval();
    CHECK(dut.bs_clear == (1u << 6));  // the deferred final pop
    tick(dut);
    fz.stand(false);
    dut.eval();
    CHECK(dut.bs_clear == 0);
}

TEST_CASE("alu_unit: the five identity CSRs read as constant vectors, "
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

    const uint32_t ids[5] = {kCsrWarpId, kCsrLaneId, kCsrNumWarps,
                             kCsrSmId, kCsrNumSms};
    for (int rep = 0; rep < 8; rep++) {
        for (uint32_t k = 0; k < 5; k++) {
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
            CHECK(dut.fx_valid == (pipe[0].valid ? 1 : 0));
            if (pipe[0].valid) {
                CHECK(dut.fx_warp == pipe[0].warp);
                CHECK(dut.fx_dest == pipe[0].rd);
                CHECK(dut.fx_mask == pipe[0].mask);
                for (int i = 0; i < kLanes; i++) {
                    CHECK(dut.fx_data[i] == pipe[0].data[i]);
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
        CHECK(dut.fx_valid == 1);
        CHECK(dut.fx_dest == pipe[0].rd);
        for (int i = 0; i < kLanes; i++) {
            CHECK(dut.fx_data[i] == pipe[0].data[i]);
        }
        pipe[0] = pipe[1];
        pipe[1] = pipe[2];
        pipe[2] = pipe[3];
        tick(dut);
    }
    dut.eval();
    CHECK(dut.fx_valid == 0);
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
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_warp == 5);
    CHECK(dut.fx_dest == 7);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data[i] == static_cast<uint32_t>(i));
    }
    for (int i = 0; i < kOperandWords; i++) {
        dut.tm_row[i] = 0x7000'0000u + static_cast<uint32_t>(i);
    }
    dut.eval();
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data[i] == static_cast<uint32_t>(i));  // registered
    }
    tick(dut);

    // T+5 — the TMEMRD presents its row.
    dut.eval();
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_dest == 8);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data[i] == 0x7000'0000u + static_cast<uint32_t>(i));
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
    CHECK(dut.fx_valid == 0);
    tick(dut);
    dut.jn_valid = 0;

    // T+5 — the CSR presents warp 6 in every lane.
    dut.eval();
    CHECK(dut.fx_valid == 1);
    CHECK(dut.fx_warp == 6);
    CHECK(dut.fx_dest == 11);
    for (int i = 0; i < kLanes; i++) {
        CHECK(dut.fx_data[i] == 6u);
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
    CHECK(dut.fx_valid == 0);
}
