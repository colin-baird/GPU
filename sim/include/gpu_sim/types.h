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
// Tensor Memory (TMEM) column count == warp size: TMEM column c always maps
// 1:1 to GPRF/SMEM lane c for every TMEM<->GPRF/SMEM movement (spec sec 7.1).
static constexpr uint32_t TMEM_BANKS = 32;
// Weight-stationary systolic array dimension: K = M = N = this value in v1
// (square 16x16x16 tile matmuls only, spec sec 2.2).
static constexpr uint32_t TENSOR_ARRAY_DIM = 16;

using WarpData = std::array<Word, WARP_SIZE>;

enum class ExecUnit : uint8_t {
    ALU,
    MULTIPLY,
    DIVIDE,
    LDST,
    SFU,        // unified special-function unit (raw TLOOKUP + PWL SFU ops)
    SYSTEM,
    TENSOR,
    COPY,       // asynchronous global->SMEM copy engine (CPASYNC)
    NONE
};

// Count of real execution units (every ExecUnit value except the NONE
// sentinel). Sizes the per-unit stats arrays indexed by ExecUnit.
static constexpr uint32_t NUM_REAL_EXEC_UNITS = 8;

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
    TMMA,           // 16x16x16 weight-stationary tile matmul (custom-0 funct3=0x0/0x1)
    TLOOKUP,        // raw table read: rd <- table[rs1 + imm] (custom-1 funct3=0x0); SFU fn 0
    SFU,            // PWL special function: rd <- f_fid(rs1) (custom-1 funct3=0x1)
    SHARED_LOAD,    // GPR <- shmem[rs1 + imm_i] (custom-2 funct3=0x2)
    SHARED_STORE,   // shmem[rs1 + imm_s] <- rs2 (custom-3 funct3=0x2)
    TMEM_LOAD,      // tmem[row] <- 32 SMEM words at gpr[rs1] (custom-2 funct3=0x3)
    TMEM_READ,      // gpr_lane_c[rd] <- tmem[row][c] for all lanes (custom-0 funct3=0x2)
    TMEM_ZERO,      // tmem[row][*] <- 0 (custom-0 funct3=0x3)
    TWAIT,          // stall issuing warp until outstanding-tensor counter <= imm (custom-0 funct3=0x4)
    SETRPC,         // arm the reconvergence PC (rpc = pc + B-imm); no stack push (custom-0 funct3=0x5)
    JOIN,           // pop the divergence stack: switch to parked path or reconverge (custom-0 funct3=0x6)
    ECALL,
    EBREAK,
    CSR,
    FENCE,
    BARRIER,        // all-warp synchronization (custom-2 funct3=0x0); functional no-op
    TMEMBASE,       // per-warp TMEM base register write (custom-2 funct3=0x1); issue-consumed
    COPY_ASYNC,     // enqueue one 2D global->SMEM copy descriptor (custom-2 funct3=0x4)
    COPY_SHAPE,     // set the per-warp copy shape {S, R, L, mode} (custom-2 funct3=0x5)
    COPY_WAIT,      // wait_group on the outstanding-copy counter (custom-2 funct3=0x6)
    GBARRIER,       // grid-wide cross-SM synchronization (custom-2 funct3=0x7); functional no-op
    INVALID
};

// Control-flow outcome of an instruction with respect to the per-warp active
// mask and divergence stack (spec sec 2.6). Carried on TraceEvent so the timing
// model can drive the same push/redirect/merge the functional model
// resolved at execute time. NONE for every non-control instruction, for
// unconditional JAL/JALR (their redirect rides the existing branch_taken /
// branch_target fields, unchanged), and for SETRPC (which only arms the pending
// reconvergence PC — no stack effect, no redirect).
enum class DivergenceOutcome : uint8_t {
    UNIFORM_BRANCH,   // conditional branch: all active lanes agreed (no stack change)
    DIVERGE_PUSH,     // conditional branch split: entry pushed, active mask narrowed
    JOIN_SWITCH,      // JOIN drained an entry with a parked group: redirect to it
    JOIN_MERGE,       // JOIN drained one or more spent entries: reconverged, fall through
    JOIN_NOP,         // JOIN whose top-of-stack rpc did not match its address: no-op
    NONE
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
