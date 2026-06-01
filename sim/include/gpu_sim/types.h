#pragma once

#include <array>
#include <cstdint>

namespace gpu_sim {

using WarpId = uint32_t;
using LaneId = uint32_t;
using RegIndex = uint8_t;
using Address = uint32_t;
using Word = uint32_t;

static constexpr uint32_t WARP_SIZE = 32;
#ifndef GPU_MAX_WARPS
#define GPU_MAX_WARPS 8
#endif
static constexpr uint32_t MAX_WARPS = GPU_MAX_WARPS;
static constexpr uint32_t NUM_REGS = 32;
// Per-lane special-purpose accumulator register file (separate from the
// 32-entry GPRF). VDOT8 accumulates into this file; it is indexed by the low 4
// bits of the 5-bit register field, so 16 entries cover the full index space.
static constexpr uint32_t NUM_ACCUM_REGS = 16;

using WarpData = std::array<Word, WARP_SIZE>;

enum class ExecUnit : uint8_t {
    ALU,
    MULTIPLY,
    DIVIDE,
    LDST,
    TLOOKUP,
    SYSTEM,
    ACCUM,
    NONE
};

// Count of real execution units (every ExecUnit value except the NONE
// sentinel). Sizes the per-unit stats arrays indexed by ExecUnit.
static constexpr uint32_t NUM_REAL_EXEC_UNITS = 7;

enum class InstructionType : uint8_t {
    ALU_R,
    ALU_I,
    LUI,
    AUIPC,
    LOAD,
    STORE,
    BRANCH,
    JAL,
    JALR,
    MUL,
    DIV,
    VDOT8,
    MOV_G2A,        // GPR -> accumulator move (custom-0 funct7=0x01)
    MOV_A2G,        // accumulator -> GPR move (custom-0 funct7=0x02)
    TLOOKUP,
    SHARED_LOAD,    // GPR <- shmem[rs1 + imm_i] (custom-2 funct3=0x2)
    SHARED_STORE,   // shmem[rs1 + imm_s] <- rs2 (custom-3 funct3=0x2)
    SHARED_LOAD_ACCUM,  // acc[rd&0xF] <- shmem[rs1 + imm_i] (custom-2 funct3=0x3)
    SHARED_STORE_ACCUM, // shmem[rs1 + imm_s] <- acc[rs2&0xF] (custom-3 funct3=0x3)
    ECALL,
    EBREAK,
    CSR,
    FENCE,
    BARRIER,        // all-warp synchronization (custom-2 funct3=0x0); functional no-op
    INVALID
};

enum class AluOp : uint8_t {
    ADD, SUB, XOR, OR, AND, SLL, SRL, SRA, SLT, SLTU, NONE
};

enum class MulDivOp : uint8_t {
    MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU, NONE
};

enum class MemOp : uint8_t {
    LB, LH, LW, LBU, LHU, SB, SH, SW, NONE
};

enum class BranchOp : uint8_t {
    BEQ, BNE, BLT, BGE, BLTU, BGEU, NONE
};

} // namespace gpu_sim
