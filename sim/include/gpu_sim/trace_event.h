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
    // SFU function ID (custom-1 funct3=0x1, imm12[3:0]). Selects the descriptor
    // the SFU evaluates (spec sec 2.3). Raw TLOOKUP (funct3=0x0) leaves this 0
    // and counts as SFU function 0 in the per-function stats.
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

    // Warp-divergence state (spec sec 2.6). The functional model owns the
    // architectural active mask and reconvergence stack; it stamps every
    // TraceEvent with the mask this instruction executed under and, for control
    // ops, the divergence outcome the timing model needs to reproduce the same
    // push/redirect/merge. active_mask defaults to the full 32-lane mask so a
    // uniform binary (no divergence anywhere) always sees every lane active,
    // div_outcome NONE. div_next_pc carries the resulting PC for control
    // outcomes that need one (parked-group target for JOIN_SWITCH;
    // fall-through for DIVERGE_PUSH / JOIN_MERGE).
    uint32_t active_mask = 0xFFFFFFFFu;
    DivergenceOutcome div_outcome = DivergenceOutcome::NONE;
    Address div_next_pc = 0;
    // Number of spent parked-group stack entries a single JOIN popped in this
    // one execution (spec sec 2.6). The functional model drains all matching
    // spent entries atomically at execute and stamps the count here; the
    // timing model reads it to charge the RAM-backed reconvergence stack's
    // one-cycle-per-pop cost. On JOIN_MERGE it is the whole merged run: a
    // merge of N entries holds the ALU N-1 extra cycles at resolve, so N=1
    // (every non-ragged merge) stays single-cycle. On JOIN_SWITCH it is the
    // spent run popped BEFORE the switch (0 for a switch into the top): a
    // run of two or more is walked one pop per cycle and the switch's
    // redirect leaves the stack's registered slot behind the walk, a run of
    // one resolves like a plain switch. 0 for every other outcome.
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

    // DIVIDE — raw per-lane dividend captured by the functional model on the
    // DIV path. The timing model (DivideUnit::accept) reads this plus
    // decoded.muldiv_op to compute the radix-2 leading-zero-skip iteration
    // count (msb(|dividend|)+1, divisor-independent); the iteration-count
    // POLICY lives entirely in the timing model, not here. The divisor is not
    // needed: a standard FSM divider's early-out skips the dividend's leading
    // zeros and does not depend on the divisor.
    std::array<uint32_t, WARP_SIZE> div_dividend{};

    // TENSOR — raw SMEM operand bases captured by the functional model on the
    // TMMA / TMEMLD path, read from lane 0 (both ops are warp-uniform, spec
    // sec 2.2). Same shape and rationale as div_dividend above: the functional
    // model captures the raw operand, and the POLICY that consumes it lives
    // entirely in the timing model — here, the tensor orchestrator's SMEM
    // streamer bank-conflict model (spec sec 4.6.1, 5.7). TMMA sets both
    // (tensor_a_base = rs1 = activation tile, tensor_b_base = the rd-field
    // mux = weight tile); TMEMLD sets tensor_a_base only (its 32-word burst
    // base) and leaves tensor_b_base 0. Untouched (0) for every other
    // instruction type, and unread unless decoded.type is TMMA/TMEM_LOAD.
    uint32_t tensor_a_base = 0;
    uint32_t tensor_b_base = 0;
    // TENSOR — the ISSUE-TIME-RESOLVED TMEM row this op targets:
    // (tmem_base[warp] + imm12) & 0xFFF, wrapped exactly once (spec sec 2.2).
    // Captured for the same reason as the operand bases above: the functional
    // model owns the per-warp TMEMBASE register, so it is the only place the
    // resolution can happen without the timing model shadowing architectural
    // state. The timing model's copy is what the orchestrator FIFO entry
    // carries (TensorOp::effective_row) and what the TMEM accumulate-read
    // schedule — and therefore the scheduler's TMEMRD parity issue gate (spec
    // sec 4.3) — is derived from. Set for TMMA / TMEMLD / TMEMRD / TMEMZ;
    // untouched (0) for every other instruction type.
    uint32_t tensor_row = 0;

    // COPY — the fully resolved copy descriptor captured by the functional
    // model on the CPASYNC path, read from lane 0 (warp-uniform). Same shape
    // and rationale as tensor_a_base/tensor_b_base above: the functional model
    // commits the copy at issue and publishes the descriptor here so the
    // timing-model copy engine can schedule its line reads and SMEM row writes
    // WITHOUT reading functional-model state (the per-warp CPSHAPE register in
    // particular). copy_src_base is the global byte base G, copy_dest_base the
    // SMEM byte base D, copy_row_stride the global row stride S. The shape
    // snapshot rides copy_shape_packed in the CPSHAPE wire format (bits [15:0]
    // row_bytes L, [27:16] rows R, [31:28] mode) so one field carries the whole
    // descriptor tail. Untouched (0) for every other instruction type, and
    // unread unless decoded.type is COPY_ASYNC.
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
