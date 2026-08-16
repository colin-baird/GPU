// Shared helpers for the ISSUE-side TB family (warp_scheduler's P43 pair and
// issue_cluster's P44 closed loop): the `issue_pkg::ib_entry_t` packing, the
// per-instruction-class entry constructors the scan distinguishes, and the
// `issue_pkg::issue_outcome_e` diagnostic codes restated by value.
//
// The bit layout here mirrors rtl/core/issue_pkg.sv's packed struct and must
// move with it. The struct is declared MSB-first (pc, unit, op, has_rd, rd,
// rs1, rs2, imm, predicted_taken, then the fifteen class flags), so bit 0 is
// the LAST declared field. The offsets below are LSB-first.
//
// The peer of `tb/dispatch_common/dispatch_tb_common.h`, which covers the
// DISPATCH side (the bundle, the 1,024-bit operand vectors, the RNG).
#pragma once

#include <cstdint>

#include "dispatch_tb_common.h"

namespace issue_tb {

constexpr int kNumWarps = 8;
constexpr int kEntW = 109;      // issue_pkg::IB_ENTRY_W
constexpr int kEntWords = 28;   // ceil(8 * 109 / 32)

// ---- issue_pkg::issue_outcome_e, restated by value -------------------------
enum Outcome : uint32_t {
    ISO_INACTIVE = 0,
    ISO_BUFFER_EMPTY = 1,
    ISO_BRANCH_SHADOW = 2,
    ISO_SCOREBOARD = 3,
    ISO_UNIT_BUSY_ALU = 4,
    ISO_UNIT_BUSY_MULTIPLY = 5,
    ISO_UNIT_BUSY_DIVIDE = 6,
    ISO_UNIT_BUSY_SFU = 7,
    ISO_UNIT_BUSY_LDST = 8,
    ISO_LSU_OUTSTANDING = 9,
    ISO_UNIT_BUSY_TENSOR = 10,
    ISO_UNIT_BUSY_COPY = 11,
    ISO_AT_BARRIER = 12,
    ISO_AT_TWAIT = 13,
    ISO_AT_CPWAIT = 14,
    ISO_TMEM_PORT_PARITY = 15,
    ISO_READY_NOT_SELECTED = 16,
    ISO_ISSUED = 17
};

// ---- issue_pkg::ib_entry_t field offsets (LSB first) -----------------------
enum : int {
    kBIsShared = 0,
    kBIsStore = 1,
    kBIsLoad = 2,
    kBIsTmemrd = 3,
    kBIsCpshape = 4,
    kBIsCpasync = 5,
    kBIsTensorWriter = 6,
    kBShadowSetting = 7,
    kBIsEcall = 8,
    kBIsInvalid = 9,
    kBIsEbreak = 10,
    kBIsTmembase = 11,
    kBIsCpwait = 12,
    kBIsTwait = 13,
    kBIsBarrier = 14,
    kBPredTaken = 15,
    kBImm = 16,
    kBRs2 = 48,
    kBRs1 = 53,
    kBRd = 58,
    kBHasRd = 63,
    kBOp = 64,
    kBUnit = 74,
    kBPc = 77
};

struct Entry {
    uint32_t pc = 0;
    dispatch_tb::Unit unit = dispatch_tb::Unit::kAlu;
    uint32_t op = 0;
    bool has_rd = false;
    uint32_t rd = 0;
    uint32_t rs1 = 0;
    uint32_t rs2 = 0;
    uint32_t imm = 0;
    bool predicted_taken = false;
    bool is_barrier = false;
    bool is_twait = false;
    bool is_cpwait = false;
    bool is_tmembase = false;
    bool is_ebreak = false;
    bool is_invalid = false;
    bool is_ecall = false;
    bool shadow_setting = false;
    bool is_tensor_writer = false;
    bool is_cpasync = false;
    bool is_cpshape = false;
    bool is_tmemrd = false;
    bool is_load = false;
    bool is_store = false;
    bool is_shared = false;
};

inline void put_bits(uint32_t* words, int lsb, int width, uint64_t value) {
    for (int i = 0; i < width; i++) {
        const int bit = lsb + i;
        const uint32_t m = 1u << (bit % 32);
        if ((value >> i) & 1u) {
            words[bit / 32] |= m;
        } else {
            words[bit / 32] &= ~m;
        }
    }
}

inline void pack_entry(uint32_t* words, int warp, const Entry& e) {
    const int b = warp * kEntW;
    put_bits(words, b + kBPc, 32, e.pc);
    put_bits(words, b + kBUnit, 3, static_cast<uint32_t>(e.unit));
    put_bits(words, b + kBOp, 10, e.op);
    put_bits(words, b + kBHasRd, 1, e.has_rd);
    put_bits(words, b + kBRd, 5, e.rd);
    put_bits(words, b + kBRs1, 5, e.rs1);
    put_bits(words, b + kBRs2, 5, e.rs2);
    put_bits(words, b + kBImm, 32, e.imm);
    put_bits(words, b + kBPredTaken, 1, e.predicted_taken);
    put_bits(words, b + kBIsBarrier, 1, e.is_barrier);
    put_bits(words, b + kBIsTwait, 1, e.is_twait);
    put_bits(words, b + kBIsCpwait, 1, e.is_cpwait);
    put_bits(words, b + kBIsTmembase, 1, e.is_tmembase);
    put_bits(words, b + kBIsEbreak, 1, e.is_ebreak);
    put_bits(words, b + kBIsInvalid, 1, e.is_invalid);
    put_bits(words, b + kBIsEcall, 1, e.is_ecall);
    put_bits(words, b + kBShadowSetting, 1, e.shadow_setting);
    put_bits(words, b + kBIsTensorWriter, 1, e.is_tensor_writer);
    put_bits(words, b + kBIsCpasync, 1, e.is_cpasync);
    put_bits(words, b + kBIsCpshape, 1, e.is_cpshape);
    put_bits(words, b + kBIsTmemrd, 1, e.is_tmemrd);
    put_bits(words, b + kBIsLoad, 1, e.is_load);
    put_bits(words, b + kBIsStore, 1, e.is_store);
    put_bits(words, b + kBIsShared, 1, e.is_shared);
}

// ---- entry constructors, one per instruction class the scan distinguishes --

inline Entry alu(uint32_t rd) {
    Entry e;
    e.unit = dispatch_tb::Unit::kAlu;
    e.has_rd = rd != 0;
    e.rd = rd;
    return e;
}

inline Entry alu_srcs(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    Entry e = alu(rd);
    e.has_rd = true;  // an x0 destination still has has_rd for a real ALU op
    e.rs1 = rs1;
    e.rs2 = rs2;
    return e;
}

inline Entry unit_op(dispatch_tb::Unit u, uint32_t rd) {
    Entry e;
    e.unit = u;
    e.has_rd = rd != 0;
    e.rd = rd;
    return e;
}

inline Entry barrier() {
    Entry e;
    e.unit = dispatch_tb::Unit::kSystem;
    e.is_barrier = true;
    return e;
}

inline Entry twait(uint32_t threshold) {
    Entry e;
    e.unit = dispatch_tb::Unit::kSystem;
    e.is_twait = true;
    e.imm = threshold;
    return e;
}

inline Entry cpwait(uint32_t threshold) {
    Entry e;
    e.unit = dispatch_tb::Unit::kSystem;
    e.is_cpwait = true;
    e.imm = threshold;
    return e;
}

inline Entry tmembase(uint32_t base) {
    Entry e;
    e.unit = dispatch_tb::Unit::kSystem;
    e.is_tmembase = true;
    e.imm = base;
    return e;
}

inline Entry ebreak() {
    Entry e;
    e.unit = dispatch_tb::Unit::kSystem;
    e.is_ebreak = true;
    return e;
}

inline Entry invalid() {
    Entry e;
    e.unit = dispatch_tb::Unit::kAlu;  // decode's fall-through names no unit
    e.is_invalid = true;
    return e;
}

inline Entry ecall() {
    Entry e;
    e.unit = dispatch_tb::Unit::kSystem;
    e.is_ecall = true;
    return e;
}

inline Entry branch(uint32_t op) {
    Entry e;
    e.unit = dispatch_tb::Unit::kAlu;
    e.op = op;
    e.shadow_setting = true;
    return e;
}

inline Entry gload(uint32_t rd) {
    Entry e;
    e.unit = dispatch_tb::Unit::kLdst;
    e.is_load = true;
    e.has_rd = true;
    e.rd = rd;
    return e;
}

inline Entry gstore() {
    Entry e;
    e.unit = dispatch_tb::Unit::kLdst;
    e.is_store = true;
    return e;
}

inline Entry shld(uint32_t rd) {
    Entry e;
    e.unit = dispatch_tb::Unit::kLdst;
    e.is_load = true;
    e.is_shared = true;
    e.has_rd = true;
    e.rd = rd;
    return e;
}

inline Entry shst() {
    Entry e;
    e.unit = dispatch_tb::Unit::kLdst;
    e.is_store = true;
    e.is_shared = true;
    return e;
}

inline Entry tmma(uint32_t row_imm) {
    Entry e;
    e.unit = dispatch_tb::Unit::kTensor;
    e.is_tensor_writer = true;
    e.imm = row_imm;
    return e;
}

inline Entry cpasync() {
    Entry e;
    e.unit = dispatch_tb::Unit::kCopy;
    e.is_cpasync = true;
    return e;
}

inline Entry tmemrd(uint32_t rd, uint32_t row_imm) {
    Entry e;
    e.unit = dispatch_tb::Unit::kAlu;
    e.is_tmemrd = true;
    e.has_rd = true;
    e.rd = rd;
    e.imm = row_imm;
    return e;
}

}  // namespace issue_tb
