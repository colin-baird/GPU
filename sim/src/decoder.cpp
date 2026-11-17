#include "gpu_sim/decoder.h"
#include "gpu_sim/isa.h"

namespace gpu_sim {

DecodedInstruction Decoder::decode(uint32_t instruction) {
    DecodedInstruction d;
    d.raw = instruction;

    uint32_t op = isa::opcode(instruction);
    d.rd  = static_cast<uint8_t>(isa::rd(instruction));
    d.rs1 = static_cast<uint8_t>(isa::rs1(instruction));
    d.rs2 = static_cast<uint8_t>(isa::rs2(instruction));

    uint32_t f3 = isa::funct3(instruction);
    uint32_t f7 = isa::funct7(instruction);

    switch (op) {

    case isa::OP_ALU_R: {
        if (f7 == isa::FUNCT7_MULDIV) {
            if (f3 <= isa::FUNCT3_MULHU) {
                d.type = InstructionType::MUL;
                d.target_unit = ExecUnit::MULTIPLY;
            } else {
                d.type = InstructionType::DIV;
                d.target_unit = ExecUnit::DIVIDE;
            }
            d.has_rd = true;
            d.num_src_regs = 2;
            switch (f3) {
                case isa::FUNCT3_MUL:    d.muldiv_op = MulDivOp::MUL;    break;
                case isa::FUNCT3_MULH:   d.muldiv_op = MulDivOp::MULH;   break;
                case isa::FUNCT3_MULHSU: d.muldiv_op = MulDivOp::MULHSU; break;
                case isa::FUNCT3_MULHU:  d.muldiv_op = MulDivOp::MULHU;  break;
                case isa::FUNCT3_DIV:    d.muldiv_op = MulDivOp::DIV;    break;
                case isa::FUNCT3_DIVU:   d.muldiv_op = MulDivOp::DIVU;   break;
                case isa::FUNCT3_REM:    d.muldiv_op = MulDivOp::REM;    break;
                case isa::FUNCT3_REMU:   d.muldiv_op = MulDivOp::REMU;   break;
            }
        } else {
            // funct7 must be BASE, or ALT for SUB / SRA
            d.type = InstructionType::ALU_R;
            d.target_unit = ExecUnit::ALU;
            d.has_rd = true;
            d.num_src_regs = 2;
            switch (f3) {
                case isa::FUNCT3_ADD_SUB:
                    if (f7 == isa::FUNCT7_BASE) d.alu_op = AluOp::ADD;
                    else if (f7 == isa::FUNCT7_ALT) d.alu_op = AluOp::SUB;
                    else d.type = InstructionType::INVALID;
                    break;
                case isa::FUNCT3_SLL:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::SLL;
                    break;
                case isa::FUNCT3_SLT:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::SLT;
                    break;
                case isa::FUNCT3_SLTU:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::SLTU;
                    break;
                case isa::FUNCT3_XOR:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::XOR;
                    break;
                case isa::FUNCT3_SRL_SRA:
                    if (f7 == isa::FUNCT7_BASE) d.alu_op = AluOp::SRL;
                    else if (f7 == isa::FUNCT7_ALT) d.alu_op = AluOp::SRA;
                    else d.type = InstructionType::INVALID;
                    break;
                case isa::FUNCT3_OR:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::OR;
                    break;
                case isa::FUNCT3_AND:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::AND;
                    break;
            }
        }
        break;
    }

    case isa::OP_ALU_I: {
        d.type = InstructionType::ALU_I;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = true;
        d.num_src_regs = 1;
        d.imm = isa::imm_i(instruction);
        switch (f3) {
            case isa::FUNCT3_ADD_SUB: d.alu_op = AluOp::ADD;  break;  // ADDI
            case isa::FUNCT3_SLT:     d.alu_op = AluOp::SLT;  break;  // SLTI
            case isa::FUNCT3_SLTU:    d.alu_op = AluOp::SLTU; break;  // SLTIU
            case isa::FUNCT3_XOR:     d.alu_op = AluOp::XOR;  break;  // XORI
            case isa::FUNCT3_OR:      d.alu_op = AluOp::OR;   break;  // ORI
            case isa::FUNCT3_AND:     d.alu_op = AluOp::AND;  break;  // ANDI
            case isa::FUNCT3_SLL:
                if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                d.alu_op = AluOp::SLL;
                d.imm = d.imm & 0x1F;  // shamt
                break;
            case isa::FUNCT3_SRL_SRA:
                if (f7 == isa::FUNCT7_BASE) d.alu_op = AluOp::SRL;
                else if (f7 == isa::FUNCT7_ALT) d.alu_op = AluOp::SRA;
                else { d.type = InstructionType::INVALID; break; }
                d.imm = d.imm & 0x1F;  // shamt
                break;
        }
        break;
    }

    case isa::OP_LUI:
        d.type = InstructionType::LUI;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = true;
        d.num_src_regs = 0;
        d.imm = isa::imm_u(instruction);
        break;

    case isa::OP_AUIPC:
        d.type = InstructionType::AUIPC;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = true;
        d.num_src_regs = 0;
        d.imm = isa::imm_u(instruction);
        break;

    case isa::OP_JAL:
        d.type = InstructionType::JAL;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = true;
        d.num_src_regs = 0;
        d.imm = isa::imm_j(instruction);
        break;

    case isa::OP_JALR:
        if (f3 != 0) {
            d.type = InstructionType::INVALID;
            break;
        }
        d.type = InstructionType::JALR;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = true;
        d.num_src_regs = 1;
        d.imm = isa::imm_i(instruction);
        break;

    case isa::OP_BRANCH:
        d.type = InstructionType::BRANCH;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = false;
        d.num_src_regs = 2;
        d.imm = isa::imm_b(instruction);
        switch (f3) {
            case isa::FUNCT3_BEQ:  d.branch_op = BranchOp::BEQ;  break;
            case isa::FUNCT3_BNE:  d.branch_op = BranchOp::BNE;  break;
            case isa::FUNCT3_BLT:  d.branch_op = BranchOp::BLT;  break;
            case isa::FUNCT3_BGE:  d.branch_op = BranchOp::BGE;  break;
            case isa::FUNCT3_BLTU: d.branch_op = BranchOp::BLTU; break;
            case isa::FUNCT3_BGEU: d.branch_op = BranchOp::BGEU; break;
            default: d.type = InstructionType::INVALID; break;
        }
        break;

    case isa::OP_LOAD:
        d.type = InstructionType::LOAD;
        d.target_unit = ExecUnit::LDST;
        d.has_rd = true;
        d.num_src_regs = 1;
        d.imm = isa::imm_i(instruction);
        switch (f3) {
            case isa::FUNCT3_LB:  d.mem_op = MemOp::LB;  break;
            case isa::FUNCT3_LH:  d.mem_op = MemOp::LH;  break;
            case isa::FUNCT3_LW:  d.mem_op = MemOp::LW;  break;
            case isa::FUNCT3_LBU: d.mem_op = MemOp::LBU; break;
            case isa::FUNCT3_LHU: d.mem_op = MemOp::LHU; break;
            default: d.type = InstructionType::INVALID; break;
        }
        break;

    case isa::OP_STORE:
        d.type = InstructionType::STORE;
        d.target_unit = ExecUnit::LDST;
        d.has_rd = false;
        d.num_src_regs = 2;
        d.imm = isa::imm_s(instruction);
        switch (f3) {
            case isa::FUNCT3_SB: d.mem_op = MemOp::SB; break;
            case isa::FUNCT3_SH: d.mem_op = MemOp::SH; break;
            case isa::FUNCT3_SW: d.mem_op = MemOp::SW; break;
            default: d.type = InstructionType::INVALID; break;
        }
        break;

    // FENCE is a no-op on a single hart (RV32I).
    case isa::OP_FENCE:
        d.type = InstructionType::FENCE;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = false;
        d.num_src_regs = 0;
        break;

    case isa::OP_SYSTEM:
        if (f3 == isa::FUNCT3_ECALL_EBREAK) {
            uint32_t imm_val = (instruction >> 20) & 0xFFF;
            if (imm_val == 0) {
                d.type = InstructionType::ECALL;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
            } else if (imm_val == 1) {
                d.type = InstructionType::EBREAK;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
            } else {
                d.type = InstructionType::INVALID;
            }
        } else if (f3 == isa::FUNCT3_CSRRS && d.rs1 == 0) {
            uint16_t csr = static_cast<uint16_t>((instruction >> 20) & 0xFFF);
            // Only the GPU identity CSRs, read as CSRRS rd, csr, x0, are legal
            if (csr == isa::CSR_WARP_ID || csr == isa::CSR_LANE_ID ||
                csr == isa::CSR_NUM_WARPS || csr == isa::CSR_SM_ID ||
                csr == isa::CSR_NUM_SMS) {
                d.type = InstructionType::CSR;
                d.target_unit = ExecUnit::ALU;
                d.has_rd = true;
                d.num_src_regs = 0;
                d.csr_addr = csr;
            } else {
                d.type = InstructionType::INVALID;
            }
        } else {
            d.type = InstructionType::INVALID;
        }
        break;

    // custom-0: tensor core and divergence control; encodings in isa.h.
    case isa::OP_TENSOR: {
        // A TMEM row is the raw zero-extended imm12: the low 12 bits of imm_i().
        uint16_t tmem_row12 = static_cast<uint16_t>(
            static_cast<uint32_t>(isa::imm_i(instruction)) & 0xFFFu);
        switch (f3) {
            case isa::FUNCT3_TMMA_LO:
            case isa::FUNCT3_TMMA_HI:
                // The rd field is the weight-base source, gathered on the rs2 path (spec
                // sec 4.4): no GPRF destination, two sources.
                d.type = InstructionType::TMMA;
                d.target_unit = ExecUnit::TENSOR;
                d.has_rd = false;
                d.num_src_regs = 2;
                d.rs2 = d.rd;  // field mux: rd field bits -> source #2, not a GPRF dest
                d.tmem_row = tmem_row12;
                d.tmma_hi = (f3 == isa::FUNCT3_TMMA_HI);
                break;
            case isa::FUNCT3_TMEMRD:
                d.type = InstructionType::TMEM_READ;
                d.target_unit = ExecUnit::ALU;
                d.has_rd = true;
                d.num_src_regs = 0;
                d.tmem_row = tmem_row12;
                break;
            case isa::FUNCT3_TMEMZ:
                d.type = InstructionType::TMEM_ZERO;
                d.target_unit = ExecUnit::TENSOR;
                d.has_rd = false;
                d.num_src_regs = 0;
                d.tmem_row = tmem_row12;
                break;
            case isa::FUNCT3_TWAIT:
                // The wait threshold is unsigned: imm holds the zero-extended imm12.
                d.type = InstructionType::TWAIT;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
                d.imm = static_cast<int32_t>(
                    static_cast<uint32_t>(isa::imm_i(instruction)) & 0xFFFu);
                break;
            case isa::FUNCT3_SETRPC:
                // Resolves on the ALU, the branch resolver (spec sec 2.6).
                d.type = InstructionType::SETRPC;
                d.target_unit = ExecUnit::ALU;
                d.has_rd = false;
                d.num_src_regs = 0;
                d.imm = isa::imm_b(instruction);
                break;
            case isa::FUNCT3_JOIN:
                // Resolves on the ALU like a branch: it can redirect to the parked path.
                d.type = InstructionType::JOIN;
                d.target_unit = ExecUnit::ALU;
                d.has_rd = false;
                d.num_src_regs = 0;
                break;
            default:
                // funct3 0x7 is reserved.
                d.type = InstructionType::INVALID;
                break;
        }
        break;
    }

    // custom-1: raw TLOOKUP and the PWL SFU (spec sec 2.3); encodings in isa.h.
    case isa::OP_TLOOKUP:
        switch (f3) {
            case isa::FUNCT3_TLOOKUP_RAW:
                d.type = InstructionType::TLOOKUP;
                d.target_unit = ExecUnit::SFU;
                d.has_rd = true;
                d.num_src_regs = 1;  // Only rs1 needs scoreboard check
                d.imm = isa::imm_i(instruction);
                break;
            case isa::FUNCT3_SFU: {
                uint32_t imm12 = (instruction >> 20) & 0xFFF;
                if ((imm12 & ~0xFu) != 0) {  // imm12[11:4] must be zero
                    d.type = InstructionType::INVALID;
                    break;
                }
                d.type = InstructionType::SFU;
                d.target_unit = ExecUnit::SFU;
                d.has_rd = true;
                d.num_src_regs = 1;  // Only rs1 needs scoreboard check
                d.sfu_func_id = static_cast<uint8_t>(imm12 & 0xF);
                d.imm = static_cast<int32_t>(imm12);
                break;
            }
            default:
                d.type = InstructionType::INVALID;
                break;
        }
        break;

    // custom-2; encodings in isa.h. SHLD mirrors OP_LOAD so the AGU's address math is reused;
    // LdStUnit picks the scratchpad FIFO from TraceEvent::is_shared_load. The issue-consumed
    // forms (BARRIER, TMEMBASE, CPWAIT, GBARRIER) route to ExecUnit::SYSTEM, which passes the
    // scheduler's structural gates and is never dispatched. CPSHAPE runs on the ALU with no
    // writeback; the functional model applies its effect at issue.
    case isa::OP_SHLD:
        switch (f3) {
            case isa::FUNCT3_SHW:
                d.type = InstructionType::SHARED_LOAD;
                d.target_unit = ExecUnit::LDST;
                d.has_rd = true;
                d.num_src_regs = 1;
                d.imm = isa::imm_i(instruction);
                break;
            case isa::FUNCT3_TMEMLD:
                d.type = InstructionType::TMEM_LOAD;
                d.target_unit = ExecUnit::TENSOR;
                d.has_rd = false;
                d.num_src_regs = 1;  // rs1: SMEM byte address GPR
                d.tmem_row = static_cast<uint16_t>(
                    static_cast<uint32_t>(isa::imm_i(instruction)) & 0xFFFu);
                break;
            case isa::FUNCT3_BARRIER:
                d.type = InstructionType::BARRIER;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
                break;
            case isa::FUNCT3_TMEMBASE:
                // The base rides tmem_row, which the functional model latches into
                // tmem_base_[warp].
                d.type = InstructionType::TMEMBASE;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
                d.tmem_row = static_cast<uint16_t>(
                    static_cast<uint32_t>(isa::imm_i(instruction)) & 0xFFFu);
                break;
            case isa::FUNCT3_CPASYNC:
                // imm12 is reserved and not read. Off the writeback arbiter: no rd.
                d.type = InstructionType::COPY_ASYNC;
                d.target_unit = ExecUnit::COPY;
                d.has_rd = false;
                d.num_src_regs = 2;
                break;
            case isa::FUNCT3_CPSHAPE:
                d.type = InstructionType::COPY_SHAPE;
                d.target_unit = ExecUnit::ALU;
                d.has_rd = false;
                d.num_src_regs = 2;
                break;
            case isa::FUNCT3_CPWAIT:
                // Unsigned threshold, zero-extended like TWAIT's.
                d.type = InstructionType::COPY_WAIT;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
                d.imm = static_cast<int32_t>(
                    static_cast<uint32_t>(isa::imm_i(instruction)) & 0xFFFu);
                break;
            case isa::FUNCT3_GBARRIER:
                // Decodes like BARRIER; the two differ in where the warp parks and in who
                // releases it: BARRIER's release is SM-local, GBARRIER's comes from outside.
                d.type = InstructionType::GBARRIER;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
                break;
            default:
                // Unreachable: all eight custom-2 funct3 values are allocated.
                d.type = InstructionType::INVALID;
                break;
        }
        break;

    // custom-3: SHST mirrors OP_STORE so the AGU's address math and rs2 read are reused.
    case isa::OP_SHST:
        switch (f3) {
            case isa::FUNCT3_SHW:
                d.type = InstructionType::SHARED_STORE;
                d.target_unit = ExecUnit::LDST;
                d.has_rd = false;
                d.num_src_regs = 2;
                d.imm = isa::imm_s(instruction);
                break;
            default:
                d.type = InstructionType::INVALID;
                break;
        }
        break;

    default:
        d.type = InstructionType::INVALID;
        break;
    }

    return d;
}

} // namespace gpu_sim
