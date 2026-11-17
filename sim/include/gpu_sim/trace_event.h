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
    // tmem_row: the raw zero-extended imm12 (spec sec 2.2, 2.2.1); the TMEM row of TMMA,
    // TMEMLD, TMEMRD and TMEMZ, the base of TMEMBASE. tmma_hi: TMMA.HI (output columns 16-31).
    uint16_t tmem_row = 0;
    bool tmma_hi = false;
    uint16_t csr_addr = 0;
    // SFU function ID, imm12[3:0] of SFU (spec sec 2.3). 0 for raw TLOOKUP, which counts as
    // SFU function 0 in the per-function stats.
    uint8_t sfu_func_id = 0;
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
    // Set on SHLD / SHST instead of is_load / is_store: LdStUnit routes these to the
    // scratchpad FIFO (TimingModel::shared_mem_fifo_), not the coalescer and cache.
    bool is_shared_load = false;
    bool is_shared_store = false;

    // Branch info
    bool is_branch = false;
    bool branch_taken = false;
    Address branch_target = 0;

    // Divergence state (spec sec 2.6), stamped by the functional model, which owns the active
    // mask and stack. active_mask: the lanes this instruction executed under. div_outcome: the
    // control outcome the timing model replays. div_next_pc: the resulting PC, the parked
    // group for JOIN_SWITCH and the fall-through for DIVERGE_PUSH / JOIN_MERGE.
    uint32_t active_mask = 0xFFFFFFFFu;
    DivergenceOutcome div_outcome = DivergenceOutcome::NONE;
    Address div_next_pc = 0;
    // Spent stack entries one JOIN popped (spec sec 2.6): the merged run on JOIN_MERGE, the
    // run popped before the switch on JOIN_SWITCH (0 for a switch into the top), else 0.
    // AluUnit charges a run of N >= 2 as N-1 further pops, one per unfrozen cycle.
    uint32_t join_entries_drained = 0;

    // Control flow
    bool is_ecall = false;
    bool is_ebreak = false;
    uint32_t panic_cause = 0;

    // TLOOKUP / SFU. is_tlookup marks the raw table-read path (per-lane indices
    // captured in tlookup_indices). is_sfu marks the PWL special-function path;
    // sfu_func_id is the descriptor/function ID (spec sec 2.3).
    bool is_tlookup = false;
    std::array<uint32_t, WARP_SIZE> tlookup_indices{};
    bool is_sfu = false;
    uint8_t sfu_func_id = 0;

    // DIVIDE: the raw per-lane dividend, from which DivideUnit derives its
    // divisor-independent iteration count.
    std::array<uint32_t, WARP_SIZE> div_dividend{};

    // TENSOR: raw SMEM operand bases from lane 0 (spec sec 2.2) for the streamer
    // bank-conflict model (spec sec 4.6.1). TMMA sets a = rs1 (activation) and b = the rd-field
    // operand (weight); TMEMLD sets a only (burst base). 0 for every other type.
    uint32_t tensor_a_base = 0;
    uint32_t tensor_b_base = 0;
    // TENSOR: the TMEM row resolved at issue, (tmem_base[warp] + imm12) & 0xFFF (spec sec 2.2),
    // since the functional model owns TMEMBASE; becomes TensorOp::effective_row. Set for TMMA,
    // TMEMLD, TMEMRD and TMEMZ, 0 otherwise.
    uint32_t tensor_row = 0;

    // COPY: the resolved CPASYNC descriptor from lane 0, so CopyEngine reads no functional
    // state: global base G, SMEM base D, row stride S, and the shape in the CPSHAPE rs2
    // format (isa::pack_copy_shape). 0 for every other type.
    uint32_t copy_src_base = 0;
    uint32_t copy_dest_base = 0;
    uint32_t copy_row_stride = 0;
    uint32_t copy_shape_packed = 0;

    // CSR
    bool is_csr = false;
    uint16_t csr_addr = 0;

    uint64_t sequence_number = 0;
};

} // namespace gpu_sim
