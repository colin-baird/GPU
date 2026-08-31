// Shared helpers for the ISSUE-side TB family (warp_scheduler's P43 pair and
// issue_cluster's P44 closed loop): the `issue_pkg::ib_entry_t` packing, the
// per-instruction-class entry constructors the scan distinguishes, the TWO-DEEP
// head face and its producer contract, and the `issue_pkg::issue_outcome_e`
// diagnostic codes restated by value.
//
// The bit layout here mirrors rtl/core/issue_pkg.sv's packed struct and must
// move with it. The struct is declared MSB-first (pc, unit, op, has_rd, rd,
// rs1, rs2, imm, predicted_taken, then the seventeen class flags), so bit 0 is
// the LAST declared field. The offsets below are LSB-first. `ib_entry_t` itself
// is unchanged by the two-deep face — the face carries two of them per warp,
// each in its own flat NUM_WARPS*IB_ENTRY_W vector.
//
// The peer of `tb/dispatch_common/dispatch_tb_common.h`, which covers the
// DISPATCH side (the bundle, the 1,024-bit operand vectors, the RNG).
#pragma once

#include <cstdint>

#include "dispatch_tb_common.h"

namespace issue_tb {

constexpr int kNumWarps = 8;
constexpr int kEntW = 111;      // issue_pkg::IB_ENTRY_W
constexpr int kEntWords = 28;   // ceil(8 * 111 / 32)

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
    ISO_AT_GBARRIER = 13,
    ISO_AT_TWAIT = 14,
    ISO_AT_CPWAIT = 15,
    ISO_TMEM_PORT_PARITY = 16,
    ISO_READY_NOT_SELECTED = 17,
    ISO_ISSUED = 18,
    ISO_SMEM_STORE_DRAIN = 19
};

// ---- issue_pkg::ib_entry_t field offsets (LSB first) -----------------------
enum : int {
    kBIsShared = 0,
    kBIsStore = 1,
    kBIsLoad = 2,
    kBIsTmemrd = 3,
    kBIsSetrpc = 4,
    kBIsCpshape = 5,
    kBIsCpasync = 6,
    kBIsTensorWriter = 7,
    kBShadowSetting = 8,
    kBIsEcall = 9,
    kBIsInvalid = 10,
    kBIsEbreak = 11,
    kBIsTmembase = 12,
    kBIsCpwait = 13,
    kBIsTwait = 14,
    kBIsGbarrier = 15,
    kBIsBarrier = 16,
    kBPredTaken = 17,
    kBImm = 18,
    kBRs2 = 50,
    kBRs1 = 55,
    kBRd = 60,
    kBHasRd = 65,
    kBOp = 66,
    kBUnit = 76,
    kBPc = 79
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
    bool is_gbarrier = false;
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
    bool is_setrpc = false;
    bool is_tmemrd = false;
    bool is_load = false;
    bool is_store = false;
    bool is_shared = false;
};

// The §2.5 / §2.7.3 / §4.8.1 / §4.9 ISSUE-CONSUMED set: the instructions the
// scheduler retires at issue without ever handing them to the operand
// collector. Restated from the spec so a driver can tell a decision that
// engages opcol from one that does not — the issue stage's decide rank pops
// the buffer for both, and only a dispatched decision reaches the issue face.
inline bool is_consumed(const Entry& e) {
    return e.is_barrier || e.is_gbarrier || e.is_twait || e.is_cpwait ||
           e.is_tmembase || e.is_ebreak || e.is_invalid;
}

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
    put_bits(words, b + kBIsGbarrier, 1, e.is_gbarrier);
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
    put_bits(words, b + kBIsSetrpc, 1, e.is_setrpc);
    put_bits(words, b + kBIsTmemrd, 1, e.is_tmemrd);
    put_bits(words, b + kBIsLoad, 1, e.is_load);
    put_bits(words, b + kBIsStore, 1, e.is_store);
    put_bits(words, b + kBIsShared, 1, e.is_shared);
}

// ---- the TWO-DEEP head face (spec §4.2/§4.3) -------------------------------
// One cycle's image of the whole per-warp head face: `hd0` is each warp's head
// and `hd1` the entry behind it. A buffer holding one instruction presents it
// as hd0 with hd1 invalid; an empty buffer presents both invalid.
//
// THE PRODUCER CONTRACT, which the TB owes the DUT: ONE POP ADVANCES THE PAIR
// BY ONE, so whatever stood at `hd1` on the cycle `hd_pop` pulsed MUST stand at
// `hd0` on the next cycle. The issue stage's SELECT rank picks a warp's live
// verdict out of the pair on exactly that basis (hd1's after a pop, hd0's
// otherwise) and captures `hd0_entry_q` wholesale, so a driver that yanks a
// face out from under a pop makes the DUT act on an entry no producer could
// have presented — the result is meaningless rather than merely wrong.
// `check_advance` is that obligation written out; both TBs assert it on every
// cycle rather than trusting their own front-end model.

inline bool same_entry(const Entry& a, const Entry& b) {
    return a.pc == b.pc && a.unit == b.unit && a.op == b.op &&
           a.has_rd == b.has_rd && a.rd == b.rd && a.rs1 == b.rs1 &&
           a.rs2 == b.rs2 && a.imm == b.imm &&
           a.predicted_taken == b.predicted_taken &&
           a.is_barrier == b.is_barrier && a.is_gbarrier == b.is_gbarrier &&
           a.is_twait == b.is_twait &&
           a.is_cpwait == b.is_cpwait && a.is_tmembase == b.is_tmembase &&
           a.is_ebreak == b.is_ebreak && a.is_invalid == b.is_invalid &&
           a.is_ecall == b.is_ecall && a.shadow_setting == b.shadow_setting &&
           a.is_tensor_writer == b.is_tensor_writer &&
           a.is_cpasync == b.is_cpasync && a.is_cpshape == b.is_cpshape &&
           a.is_setrpc == b.is_setrpc && a.is_tmemrd == b.is_tmemrd && a.is_load == b.is_load &&
           a.is_store == b.is_store && a.is_shared == b.is_shared;
}

struct Face {
    bool v0[kNumWarps];
    bool v1[kNumWarps];
    Entry e0[kNumWarps];
    Entry e1[kNumWarps];

    Face() { clear(); }

    void clear() {
        for (int w = 0; w < kNumWarps; w++) {
            v0[w] = false;
            v1[w] = false;
            e0[w] = Entry();
            e1[w] = Entry();
        }
    }

    void set(int w, bool a_valid, const Entry& a, bool b_valid, const Entry& b) {
        v0[w] = a_valid;
        e0[w] = a_valid ? a : Entry();
        v1[w] = b_valid;
        e1[w] = b_valid ? b : Entry();
    }

    void pack(uint32_t* words0, uint32_t* words1, uint32_t& valid0,
              uint32_t& valid1) const {
        for (int i = 0; i < kEntWords; i++) {
            words0[i] = 0;
            words1[i] = 0;
        }
        valid0 = 0;
        valid1 = 0;
        for (int w = 0; w < kNumWarps; w++) {
            pack_entry(words0, w, e0[w]);
            pack_entry(words1, w, e1[w]);
            if (v0[w]) valid0 |= (1u << w);
            if (v1[w]) valid1 |= (1u << w);
        }
    }
};

// Returns the warp whose advance obligation `now` violates, given that `prev`
// was the face presented on a cycle whose pop vector was `pops` — or -1 when
// the pair is legal.
inline int check_advance(const Face& prev, uint32_t pops, const Face& now) {
    for (int w = 0; w < kNumWarps; w++) {
        if (((pops >> w) & 1u) == 0u) continue;
        if (!prev.v1[w]) continue;   // nothing behind the head: may go empty
        if (!now.v0[w]) return w;
        if (!same_entry(now.e0[w], prev.e1[w])) return w;
    }
    return -1;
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

inline Entry gbarrier() {
    Entry e;
    e.unit = dispatch_tb::Unit::kSystem;
    e.is_gbarrier = true;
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
