// rv32_witness_kernels.h — the RV32 instruction encoders and the witness
// kernel bodies the F2 host-surface benches share (`tb/cl_core/` and the
// `harness/cl_core/` smoke).
//
// The encoders are assembled from §2.1's field layouts, never by a
// toolchain: a bench whose expectations come from the spec must not take its
// stimulus from a compiler, or a shared misreading of the encoding would
// cancel out. The kernel bodies below are the two witnesses a host-surface
// bench needs — one that proves the machine COMPUTES and differentiates its
// threads, one that proves a relaunch does not inherit the previous kernel's
// registers.
//
// Header-only and testbench-only; nothing here is ever synthesized.
#pragma once

#include <cstdint>
#include <vector>

namespace rtl_tb {

// ---- RV32 encodings, assembled from §2.1's field layouts -------------------

inline uint32_t r_type(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3,
                       uint32_t rd, uint32_t opc) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opc;
}
inline uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd,
                       uint32_t opc) {
    return ((static_cast<uint32_t>(imm) & 0xFFFu) << 20) | (rs1 << 15) |
           (f3 << 12) | (rd << 7) | opc;
}
inline uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3,
                       uint32_t opc) {
    const uint32_t u = static_cast<uint32_t>(imm) & 0xFFFu;
    return ((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           ((u & 0x1Fu) << 7) | opc;
}
inline uint32_t slli(uint32_t rd, uint32_t rs1, uint32_t sh) {
    return i_type(static_cast<int32_t>(sh), rs1, 1, rd, 0x13);
}
inline uint32_t add(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x00, rs2, rs1, 0, rd, 0x33);
}
inline uint32_t or_(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x00, rs2, rs1, 6, rd, 0x33);
}
inline uint32_t mul(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x01, rs2, rs1, 0, rd, 0x33);
}
inline uint32_t lw(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 2, rd, 0x03);
}
inline uint32_t sw(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, 2, 0x23);
}
inline uint32_t ecall() { return 0x00000073u; }
inline uint32_t ebreak() { return 0x00100073u; }
inline uint32_t csrrs(uint32_t rd, uint32_t csr) {
    return i_type(static_cast<int32_t>(csr), 0, 2, rd, 0x73);
}

// §6.4's identity CSRs, in the one accepted form (CSRRS rd, csr, x0).
constexpr uint32_t kCsrWarpId = 0xC00;
constexpr uint32_t kCsrLaneId = 0xC01;
constexpr uint32_t kCsrNumWarps = 0xC02;
constexpr uint32_t kCsrSmId = 0xC03;
constexpr uint32_t kCsrNumSms = 0xC04;

// The text base both benches place their kernel at.
constexpr uint32_t kTextBase = 0x100;

// x16 := ARG0(x1) + gtid*4, the SM-global thread slot (§6.4).
inline std::vector<uint32_t> gtid_addr_prefix() {
    return {csrrs(10, kCsrWarpId), csrrs(11, kCsrLaneId),
            csrrs(12, kCsrNumWarps), csrrs(13, kCsrSmId),
            mul(15, 13, 12), add(15, 15, 10),
            slli(16, 15, 5), add(16, 16, 11), slli(16, 16, 2),
            add(16, 1, 16)};
}

// The identity witness: every lane stores
// (num_sms<<24)|(sm<<16)|(warp<<8)|lane at its slot. Dirties x10–x18.
inline std::vector<uint32_t> identity_body() {
    std::vector<uint32_t> v = gtid_addr_prefix();
    const std::vector<uint32_t> tail = {
        csrrs(14, kCsrNumSms),
        slli(17, 14, 24), slli(18, 13, 16), or_(17, 17, 18),
        slli(18, 10, 8), or_(17, 17, 18), or_(17, 17, 11),
        sw(17, 16, 0), ecall()};
    v.insert(v.end(), tail.begin(), tail.end());
    return v;
}

// The GPR-zero witness: stores x17 — which the PREVIOUS launch left holding
// a nonzero witness word in every launched lane — without writing it. A
// zero readback is the §6.3 relaunch sweep working; a witness word is a
// relaunch inheriting the previous kernel's registers.
inline std::vector<uint32_t> zero_witness_body() {
    std::vector<uint32_t> v = gtid_addr_prefix();
    v.push_back(sw(17, 16, 0));
    v.push_back(ecall());
    return v;
}

}  // namespace rtl_tb
