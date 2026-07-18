#pragma once

#include "gpu_sim/types.h"
#include <array>
#include <cstdint>

namespace gpu_sim {

struct DecodedInstruction {
    InstructionType type = InstructionType::INVALID;
    AluOp alu_op = AluOp::NONE;
    MulDivOp muldiv_op = MulDivOp::NONE;
    MemOp mem_op = MemOp::NONE;
    BranchOp branch_op = BranchOp::NONE;
    ExecUnit target_unit = ExecUnit::NONE;
    uint8_t rd = 0;
    uint8_t rs1 = 0;
    uint8_t rs2 = 0;
    int32_t imm = 0;
    bool has_rd = false;
    uint8_t num_src_regs = 0;   // For scoreboard: how many GPRF regs to check
    // Tensor core fields (TMMA/TMEMLD/TMEMRD/TMEMZ, spec sec 2.2/2.2.1). tmem_row
    // is the imm12 TMEM row index (zero-extended, NOT sign-extended — imm holds
    // the sign-extended raw immediate for instructions that need it, but TMEM
    // row addressing always uses the raw 12-bit value). tmma_hi selects the
    // TMMA.LO (false, columns 0-15) vs TMMA.HI (true, columns 16-31) output half.
    uint16_t tmem_row = 0;
    bool tmma_hi = false;
    uint16_t csr_addr = 0;
    uint32_t raw = 0;
};

struct TraceEvent {
    uint32_t warp_id = 0;
    Address pc = 0;
    DecodedInstruction decoded;

    // Per-thread results (32 lanes)
    std::array<uint32_t, WARP_SIZE> results{};
    std::array<Address, WARP_SIZE> mem_addresses{};
    std::array<uint32_t, WARP_SIZE> store_data{};
    std::array<uint8_t, WARP_SIZE> mem_size{};
    bool is_load = false;
    bool is_store = false;
    // Shared-memory (scratchpad) access flags. Set by the functional model on
    // SHLD/SHST execute. Distinct from is_load/is_store so the global-memory
    // coalescer/cache are NOT invoked for shared-memory ops; instead the AGU
    // (LdStUnit) routes the push to the SECOND cross-stage FIFO
    // (TimingModel::shared_mem_fifo_) consumed by SharedMemoryUnit.
    bool is_shared_load = false;
    bool is_shared_store = false;

    // Branch info
    bool is_branch = false;
    bool branch_taken = false;
    Address branch_target = 0;

    // Control flow
    bool is_ecall = false;
    bool is_ebreak = false;
    uint32_t panic_cause = 0;

    // TLOOKUP
    bool is_tlookup = false;
    std::array<uint32_t, WARP_SIZE> tlookup_indices{};

    // DIVIDE — raw per-lane dividend captured by the functional model on the
    // DIV path. The timing model (DivideUnit::accept) reads this plus
    // decoded.muldiv_op to compute the radix-2 leading-zero-skip iteration
    // count (msb(|dividend|)+1, divisor-independent); the iteration-count
    // POLICY lives entirely in the timing model, not here. The divisor is not
    // needed: a standard FSM divider's early-out skips the dividend's leading
    // zeros and does not depend on the divisor.
    std::array<uint32_t, WARP_SIZE> div_dividend{};

    // CSR
    bool is_csr = false;
    uint16_t csr_addr = 0;

    uint64_t sequence_number = 0;
};

} // namespace gpu_sim
