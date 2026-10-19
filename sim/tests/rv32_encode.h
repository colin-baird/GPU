#pragma once

// Shared RV32IM (+ custom-extension) instruction encoders for the simulator
// unit tests: the single source of truth, avoiding bit-for-bit duplicate
// definitions across ~two dozen test translation units. All helpers are
// `inline` free functions in namespace `gpu_sim`, so every test TU that
// already does `using namespace gpu_sim;` picks them up unqualified with no
// per-file using-directive.
//
// Scope note: only encoders that are genuinely identical everywhere they
// appear live here. `u_type` / `LUI` are deliberately NOT here — two divergent
// semantics exist in the tree (full-32-bit-value mask vs. 20-bit-field shift),
// so each such file keeps its own local definition. `TWAIT` is likewise local
// because one file needs a wait-group-threshold arity. Tensor / shared-memory
// and other file-specific mnemonics (TMMA_LO, TMEMRD, SHLD, SFU, ...) remain
// local as well; they are thin wrappers over the shared positional encoders
// below. The three copy-engine ops (CPASYNC / CPSHAPE / CPWAIT) DO qualify --
// every test that encodes them encodes them identically -- so they live here.

#include "gpu_sim/isa.h"

#include <cstdint>

namespace gpu_sim {

// ---- Positional field encoders (RV32 base formats) -------------------------

inline uint32_t r_type(uint32_t funct7, uint32_t rs2, uint32_t rs1,
                       uint32_t funct3, uint32_t rd, uint32_t opcode) {
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) |
           (rd << 7) | opcode;
}

inline uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t funct3,
                       uint32_t rd, uint32_t opcode) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) |
           (funct3 << 12) | (rd << 7) | opcode;
}

inline uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1,
                       uint32_t funct3, uint32_t opcode) {
    uint32_t imm_hi = (imm >> 5) & 0x7F;
    uint32_t imm_lo = imm & 0x1F;
    return (imm_hi << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) |
           (imm_lo << 7) | opcode;
}

inline uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1,
                       uint32_t funct3, uint32_t opcode) {
    uint32_t bit12 = (imm >> 12) & 1;
    uint32_t bit11 = (imm >> 11) & 1;
    uint32_t bits10_5 = (imm >> 5) & 0x3F;
    uint32_t bits4_1 = (imm >> 1) & 0xF;
    return (bit12 << 31) | (bits10_5 << 25) | (rs2 << 20) | (rs1 << 15) |
           (funct3 << 12) | (bits4_1 << 8) | (bit11 << 7) | opcode;
}

inline uint32_t j_type(int32_t imm, uint32_t rd, uint32_t opcode) {
    uint32_t bit20 = (imm >> 20) & 1;
    uint32_t bits10_1 = (imm >> 1) & 0x3FF;
    uint32_t bit11 = (imm >> 11) & 1;
    uint32_t bits19_12 = (imm >> 12) & 0xFF;
    return (bit20 << 31) | (bits10_1 << 21) | (bit11 << 20) |
           (bits19_12 << 12) | (rd << 7) | opcode;
}

// ---- Convenience mnemonics (bit-identical across every test that used them) -

inline uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}

inline uint32_t ADD(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_BASE, rs2, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_R);
}

inline uint32_t MUL(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_MUL, rd, isa::OP_ALU_R);
}

inline uint32_t DIV(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_DIV, rd, isa::OP_ALU_R);
}

inline uint32_t LW(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_LW, rd, isa::OP_LOAD);
}

inline uint32_t SW(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SW, isa::OP_STORE);
}

inline uint32_t SB(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SB, isa::OP_STORE);
}

inline uint32_t SH(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SH, isa::OP_STORE);
}

inline uint32_t XORI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_XOR, rd, isa::OP_ALU_I);
}

inline uint32_t SLLI(uint32_t rd, uint32_t rs1, uint32_t shamt) {
    return i_type(static_cast<int32_t>(shamt), rs1, isa::FUNCT3_SLL, rd,
                  isa::OP_ALU_I);
}

inline uint32_t BEQ(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, isa::FUNCT3_BEQ, isa::OP_BRANCH);
}

inline uint32_t BNE(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, isa::FUNCT3_BNE, isa::OP_BRANCH);
}

inline uint32_t BLT(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, isa::FUNCT3_BLT, isa::OP_BRANCH);
}

inline uint32_t JAL(uint32_t rd, int32_t off) {
    return j_type(off, rd, isa::OP_JAL);
}

inline uint32_t JALR(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 0, rd, isa::OP_JALR);
}

inline uint32_t ECALL() {
    return i_type(0, 0, 0, 0, isa::OP_SYSTEM);
}

inline uint32_t EBREAK() {
    return i_type(1, 0, 0, 0, isa::OP_SYSTEM);
}

inline uint32_t CSRRS(uint32_t rd, uint16_t csr) {
    return i_type(csr, 0, isa::FUNCT3_CSRRS, rd, isa::OP_SYSTEM);
}

// SETRPC <rpc_offset>: B-type, rs1=rs2=x0, imm = signed byte offset to the
// reconvergence PC (spec sec 2.6).
inline uint32_t SETRPC(int32_t rpc_offset) {
    return b_type(rpc_offset, 0, 0, isa::FUNCT3_SETRPC, isa::OP_TENSOR);
}

// JOIN: I-type, rd=rs1=x0, imm=0 -- the reconvergence address is the PC this
// instruction is placed at (spec sec 2.6).
inline uint32_t JOIN() {
    return i_type(0, 0, isa::FUNCT3_JOIN, 0, isa::OP_TENSOR);
}

// The three asynchronous copy-engine ops (custom-2, spec sec 2.7). Unlike the
// other custom-extension mnemonics these ARE identical everywhere they appear,
// so they live here rather than being restated per test file.

// CPASYNC rs1, rs2: enqueue one copy descriptor. S-type, imm12 reserved 0.
inline uint32_t CPASYNC(uint32_t rs1_gsrc, uint32_t rs2_sdst) {
    return s_type(0, rs2_sdst, rs1_gsrc, isa::FUNCT3_CPASYNC, isa::OP_SHLD);
}

// CPSHAPE rs1, rs2: set this warp's copy shape. S-type, imm12 reserved 0.
inline uint32_t CPSHAPE(uint32_t rs1_stride, uint32_t rs2_packed) {
    return s_type(0, rs2_packed, rs1_stride, isa::FUNCT3_CPSHAPE, isa::OP_SHLD);
}

// CPWAIT imm12: wait_group on this warp's outstanding-copy counter. I-type.
inline uint32_t CPWAIT(int32_t threshold) {
    return i_type(threshold, 0, isa::FUNCT3_CPWAIT, 0, isa::OP_SHLD);
}

// GBARRIER: the grid barrier (spec §2.5). I-type, every field zero.
inline uint32_t GBARRIER() {
    return i_type(0, 0, isa::FUNCT3_GBARRIER, 0, isa::OP_SHLD);
}

} // namespace gpu_sim
