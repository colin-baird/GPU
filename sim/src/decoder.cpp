#include "gpu_sim/decoder.h"
#include "gpu_sim/isa.h"

#include <array>
#include <cstddef>

namespace gpu_sim {
namespace {

using IT = InstructionType;
using EU = ExecUnit;

// The bits a row compares and the value they must hold.
struct Encoding {
    uint32_t mask;
    uint32_t match;
};

constexpr uint32_t M_OP = 0x0000007F;

constexpr uint32_t enc(uint32_t op, uint32_t funct3, uint32_t imm12) {
    return (imm12 << 20) | (funct3 << 12) | op;
}

// Each helper is named for the field it compares beyond the opcode.
constexpr Encoding opc(uint32_t op) { return {M_OP, op}; }
constexpr Encoding f3(uint32_t op, uint32_t funct3) { return {0x0000707F, enc(op, funct3, 0)}; }
constexpr Encoding f7(uint32_t op, uint32_t funct3, uint32_t funct7) {
    return {0xFE00707F, enc(op, funct3, funct7 << 5)};
}
constexpr Encoding imm12(uint32_t op, uint32_t funct3, uint32_t imm) {
    return {0xFFF0707F, enc(op, funct3, imm)};
}
// CSRRS rd, csr, x0.
constexpr Encoding csr(uint32_t addr) {
    return {0xFFFFF07F, enc(isa::OP_SYSTEM, isa::FUNCT3_CSRRS, addr)};
}
// SFU with imm12[11:4] zero.
constexpr Encoding sfu() { return {0xFF00707F, enc(isa::OP_TLOOKUP, isa::FUNCT3_SFU, 0)}; }

enum class OpKind : uint8_t { NONE, ALU, MULDIV, MEM, BRANCH };

struct Op {
    OpKind kind = OpKind::NONE;
    uint8_t value = 0;
};

constexpr Op op(AluOp o) { return {OpKind::ALU, static_cast<uint8_t>(o)}; }
constexpr Op op(MulDivOp o) { return {OpKind::MULDIV, static_cast<uint8_t>(o)}; }
constexpr Op op(MemOp o) { return {OpKind::MEM, static_cast<uint8_t>(o)}; }
constexpr Op op(BranchOp o) { return {OpKind::BRANCH, static_cast<uint8_t>(o)}; }

// The value a row writes into DecodedInstruction::imm. UIMM12 is the zero-extended imm12.
enum class Imm : uint8_t { NONE, I, S, B, U, J, SHAMT, UIMM12 };

constexpr uint8_t F_TMEM_ROW = 1;     // tmem_row <- imm12
constexpr uint8_t F_CSR = 2;          // csr_addr <- imm12
constexpr uint8_t F_SFU_FUNC = 4;     // sfu_func_id <- imm12[3:0]
constexpr uint8_t F_TMMA_HI = 8;
// TMMA's rd field is its weight-base source, read on the rs2 path (spec sec 4.4).
constexpr uint8_t F_RS2_FROM_RD = 16;

struct DecodeRow {
    Encoding enc;
    IT type;
    EU unit;
    bool has_rd;
    uint8_t num_src_regs;
    Op op = {};
    Imm imm = Imm::NONE;
    uint8_t flags = 0;
};

// First match wins: a row that matches only the opcode follows that opcode's specific rows
// and yields INVALID with the opcode's operand shape. A word no row matches is INVALID
// with every field but raw, rd, rs1 and rs2 at its default.
constexpr DecodeRow ROWS[] = {
    {f7(isa::OP_ALU_R, isa::FUNCT3_ADD_SUB, isa::FUNCT7_BASE), IT::ALU_R, EU::ALU, true, 2, op(AluOp::ADD)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_ADD_SUB, isa::FUNCT7_ALT), IT::ALU_R, EU::ALU, true, 2, op(AluOp::SUB)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_SLL, isa::FUNCT7_BASE), IT::ALU_R, EU::ALU, true, 2, op(AluOp::SLL)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_SLT, isa::FUNCT7_BASE), IT::ALU_R, EU::ALU, true, 2, op(AluOp::SLT)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_SLTU, isa::FUNCT7_BASE), IT::ALU_R, EU::ALU, true, 2, op(AluOp::SLTU)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_XOR, isa::FUNCT7_BASE), IT::ALU_R, EU::ALU, true, 2, op(AluOp::XOR)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_SRL_SRA, isa::FUNCT7_BASE), IT::ALU_R, EU::ALU, true, 2, op(AluOp::SRL)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_SRL_SRA, isa::FUNCT7_ALT), IT::ALU_R, EU::ALU, true, 2, op(AluOp::SRA)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_OR, isa::FUNCT7_BASE), IT::ALU_R, EU::ALU, true, 2, op(AluOp::OR)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_AND, isa::FUNCT7_BASE), IT::ALU_R, EU::ALU, true, 2, op(AluOp::AND)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_MUL, isa::FUNCT7_MULDIV), IT::MUL, EU::MULTIPLY, true, 2, op(MulDivOp::MUL)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_MULH, isa::FUNCT7_MULDIV), IT::MUL, EU::MULTIPLY, true, 2, op(MulDivOp::MULH)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_MULHSU, isa::FUNCT7_MULDIV), IT::MUL, EU::MULTIPLY, true, 2, op(MulDivOp::MULHSU)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_MULHU, isa::FUNCT7_MULDIV), IT::MUL, EU::MULTIPLY, true, 2, op(MulDivOp::MULHU)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_DIV, isa::FUNCT7_MULDIV), IT::DIV, EU::DIVIDE, true, 2, op(MulDivOp::DIV)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_DIVU, isa::FUNCT7_MULDIV), IT::DIV, EU::DIVIDE, true, 2, op(MulDivOp::DIVU)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_REM, isa::FUNCT7_MULDIV), IT::DIV, EU::DIVIDE, true, 2, op(MulDivOp::REM)},
    {f7(isa::OP_ALU_R, isa::FUNCT3_REMU, isa::FUNCT7_MULDIV), IT::DIV, EU::DIVIDE, true, 2, op(MulDivOp::REMU)},
    {opc(isa::OP_ALU_R), IT::INVALID, EU::ALU, true, 2},

    {f3(isa::OP_ALU_I, isa::FUNCT3_ADD_SUB), IT::ALU_I, EU::ALU, true, 1, op(AluOp::ADD), Imm::I},
    {f3(isa::OP_ALU_I, isa::FUNCT3_SLT), IT::ALU_I, EU::ALU, true, 1, op(AluOp::SLT), Imm::I},
    {f3(isa::OP_ALU_I, isa::FUNCT3_SLTU), IT::ALU_I, EU::ALU, true, 1, op(AluOp::SLTU), Imm::I},
    {f3(isa::OP_ALU_I, isa::FUNCT3_XOR), IT::ALU_I, EU::ALU, true, 1, op(AluOp::XOR), Imm::I},
    {f3(isa::OP_ALU_I, isa::FUNCT3_OR), IT::ALU_I, EU::ALU, true, 1, op(AluOp::OR), Imm::I},
    {f3(isa::OP_ALU_I, isa::FUNCT3_AND), IT::ALU_I, EU::ALU, true, 1, op(AluOp::AND), Imm::I},
    {f7(isa::OP_ALU_I, isa::FUNCT3_SLL, isa::FUNCT7_BASE), IT::ALU_I, EU::ALU, true, 1, op(AluOp::SLL), Imm::SHAMT},
    {f7(isa::OP_ALU_I, isa::FUNCT3_SRL_SRA, isa::FUNCT7_BASE), IT::ALU_I, EU::ALU, true, 1, op(AluOp::SRL), Imm::SHAMT},
    {f7(isa::OP_ALU_I, isa::FUNCT3_SRL_SRA, isa::FUNCT7_ALT), IT::ALU_I, EU::ALU, true, 1, op(AluOp::SRA), Imm::SHAMT},
    {opc(isa::OP_ALU_I), IT::INVALID, EU::ALU, true, 1, {}, Imm::I},

    {opc(isa::OP_LUI), IT::LUI, EU::ALU, true, 0, {}, Imm::U},
    {opc(isa::OP_AUIPC), IT::AUIPC, EU::ALU, true, 0, {}, Imm::U},
    {opc(isa::OP_JAL), IT::JAL, EU::ALU, true, 0, {}, Imm::J},
    {f3(isa::OP_JALR, 0), IT::JALR, EU::ALU, true, 1, {}, Imm::I},

    {f3(isa::OP_BRANCH, isa::FUNCT3_BEQ), IT::BRANCH, EU::ALU, false, 2, op(BranchOp::BEQ), Imm::B},
    {f3(isa::OP_BRANCH, isa::FUNCT3_BNE), IT::BRANCH, EU::ALU, false, 2, op(BranchOp::BNE), Imm::B},
    {f3(isa::OP_BRANCH, isa::FUNCT3_BLT), IT::BRANCH, EU::ALU, false, 2, op(BranchOp::BLT), Imm::B},
    {f3(isa::OP_BRANCH, isa::FUNCT3_BGE), IT::BRANCH, EU::ALU, false, 2, op(BranchOp::BGE), Imm::B},
    {f3(isa::OP_BRANCH, isa::FUNCT3_BLTU), IT::BRANCH, EU::ALU, false, 2, op(BranchOp::BLTU), Imm::B},
    {f3(isa::OP_BRANCH, isa::FUNCT3_BGEU), IT::BRANCH, EU::ALU, false, 2, op(BranchOp::BGEU), Imm::B},
    {opc(isa::OP_BRANCH), IT::INVALID, EU::ALU, false, 2, {}, Imm::B},

    {f3(isa::OP_LOAD, isa::FUNCT3_LB), IT::LOAD, EU::LDST, true, 1, op(MemOp::LB), Imm::I},
    {f3(isa::OP_LOAD, isa::FUNCT3_LH), IT::LOAD, EU::LDST, true, 1, op(MemOp::LH), Imm::I},
    {f3(isa::OP_LOAD, isa::FUNCT3_LW), IT::LOAD, EU::LDST, true, 1, op(MemOp::LW), Imm::I},
    {f3(isa::OP_LOAD, isa::FUNCT3_LBU), IT::LOAD, EU::LDST, true, 1, op(MemOp::LBU), Imm::I},
    {f3(isa::OP_LOAD, isa::FUNCT3_LHU), IT::LOAD, EU::LDST, true, 1, op(MemOp::LHU), Imm::I},
    {opc(isa::OP_LOAD), IT::INVALID, EU::LDST, true, 1, {}, Imm::I},

    {f3(isa::OP_STORE, isa::FUNCT3_SB), IT::STORE, EU::LDST, false, 2, op(MemOp::SB), Imm::S},
    {f3(isa::OP_STORE, isa::FUNCT3_SH), IT::STORE, EU::LDST, false, 2, op(MemOp::SH), Imm::S},
    {f3(isa::OP_STORE, isa::FUNCT3_SW), IT::STORE, EU::LDST, false, 2, op(MemOp::SW), Imm::S},
    {opc(isa::OP_STORE), IT::INVALID, EU::LDST, false, 2, {}, Imm::S},

    // FENCE is a no-op on a single hart (RV32I).
    {opc(isa::OP_FENCE), IT::FENCE, EU::ALU, false, 0},

    // Of the CSR forms, only CSRRS rd, csr, x0 on the GPU identity CSRs is legal.
    {imm12(isa::OP_SYSTEM, isa::FUNCT3_ECALL_EBREAK, 0), IT::ECALL, EU::SYSTEM, false, 0},
    {imm12(isa::OP_SYSTEM, isa::FUNCT3_ECALL_EBREAK, 1), IT::EBREAK, EU::SYSTEM, false, 0},
    {csr(isa::CSR_WARP_ID), IT::CSR, EU::ALU, true, 0, {}, Imm::NONE, F_CSR},
    {csr(isa::CSR_LANE_ID), IT::CSR, EU::ALU, true, 0, {}, Imm::NONE, F_CSR},
    {csr(isa::CSR_NUM_WARPS), IT::CSR, EU::ALU, true, 0, {}, Imm::NONE, F_CSR},
    {csr(isa::CSR_SM_ID), IT::CSR, EU::ALU, true, 0, {}, Imm::NONE, F_CSR},
    {csr(isa::CSR_NUM_SMS), IT::CSR, EU::ALU, true, 0, {}, Imm::NONE, F_CSR},

    // custom-0. SETRPC and JOIN resolve on the ALU, the branch resolver (spec sec 2.6).
    {f3(isa::OP_TENSOR, isa::FUNCT3_TMMA_LO), IT::TMMA, EU::TENSOR, false, 2, {}, Imm::NONE,
     F_TMEM_ROW | F_RS2_FROM_RD},
    {f3(isa::OP_TENSOR, isa::FUNCT3_TMMA_HI), IT::TMMA, EU::TENSOR, false, 2, {}, Imm::NONE,
     F_TMEM_ROW | F_RS2_FROM_RD | F_TMMA_HI},
    {f3(isa::OP_TENSOR, isa::FUNCT3_TMEMRD), IT::TMEM_READ, EU::ALU, true, 0, {}, Imm::NONE, F_TMEM_ROW},
    {f3(isa::OP_TENSOR, isa::FUNCT3_TMEMZ), IT::TMEM_ZERO, EU::TENSOR, false, 0, {}, Imm::NONE, F_TMEM_ROW},
    {f3(isa::OP_TENSOR, isa::FUNCT3_TWAIT), IT::TWAIT, EU::SYSTEM, false, 0, {}, Imm::UIMM12},
    {f3(isa::OP_TENSOR, isa::FUNCT3_SETRPC), IT::SETRPC, EU::ALU, false, 0, {}, Imm::B},
    {f3(isa::OP_TENSOR, isa::FUNCT3_JOIN), IT::JOIN, EU::ALU, false, 0},

    // custom-1 (spec sec 2.3): raw TLOOKUP and the PWL SFU; SFU needs imm12[11:4] zero.
    {f3(isa::OP_TLOOKUP, isa::FUNCT3_TLOOKUP_RAW), IT::TLOOKUP, EU::SFU, true, 1, {}, Imm::I},
    {sfu(), IT::SFU, EU::SFU, true, 1, {}, Imm::UIMM12, F_SFU_FUNC},

    // custom-2 and custom-3. SHLD and SHST mirror OP_LOAD and OP_STORE so the AGU is reused.
    // The issue-consumed forms (BARRIER, TMEMBASE, CPWAIT, GBARRIER) route to SYSTEM, which
    // passes the scheduler's structural gates and is never dispatched. CPSHAPE runs on the
    // ALU with no writeback; the functional model applies its effect at issue.
    {f3(isa::OP_SHLD, isa::FUNCT3_SHW), IT::SHARED_LOAD, EU::LDST, true, 1, {}, Imm::I},
    {f3(isa::OP_SHLD, isa::FUNCT3_TMEMLD), IT::TMEM_LOAD, EU::TENSOR, false, 1, {}, Imm::NONE, F_TMEM_ROW},
    {f3(isa::OP_SHLD, isa::FUNCT3_BARRIER), IT::BARRIER, EU::SYSTEM, false, 0},
    {f3(isa::OP_SHLD, isa::FUNCT3_TMEMBASE), IT::TMEMBASE, EU::SYSTEM, false, 0, {}, Imm::NONE, F_TMEM_ROW},
    {f3(isa::OP_SHLD, isa::FUNCT3_CPASYNC), IT::COPY_ASYNC, EU::COPY, false, 2},
    {f3(isa::OP_SHLD, isa::FUNCT3_CPSHAPE), IT::COPY_SHAPE, EU::ALU, false, 2},
    {f3(isa::OP_SHLD, isa::FUNCT3_CPWAIT), IT::COPY_WAIT, EU::SYSTEM, false, 0, {}, Imm::UIMM12},
    {f3(isa::OP_SHLD, isa::FUNCT3_GBARRIER), IT::GBARRIER, EU::SYSTEM, false, 0},
    {f3(isa::OP_SHST, isa::FUNCT3_SHW), IT::SHARED_STORE, EU::LDST, false, 2, {}, Imm::S},
};

constexpr size_t NUM_ROWS = sizeof(ROWS) / sizeof(ROWS[0]);

struct RowSpan {
    uint8_t begin = 0;
    uint8_t end = 0;
};

// Every row compares the full opcode, and an opcode's rows are contiguous.
constexpr bool rows_grouped_by_opcode() {
    for (size_t i = 0; i < NUM_ROWS; ++i) {
        const Encoding& e = ROWS[i].enc;
        if ((e.mask & M_OP) != M_OP || (e.match & ~e.mask) != 0) return false;
        for (size_t j = i + 2; j < NUM_ROWS; ++j) {
            const uint32_t op_j = ROWS[j].enc.match & M_OP;
            if (op_j == (e.match & M_OP) && op_j != (ROWS[j - 1].enc.match & M_OP)) return false;
        }
    }
    return true;
}
static_assert(rows_grouped_by_opcode(), "decode rows must be grouped by opcode");
static_assert(NUM_ROWS < 256, "RowSpan holds row indices in uint8_t");

constexpr std::array<RowSpan, 128> build_opcode_index() {
    std::array<RowSpan, 128> index{};
    for (size_t i = 0; i < NUM_ROWS; ++i) {
        RowSpan& span = index[ROWS[i].enc.match & M_OP];
        if (span.end == 0) span.begin = static_cast<uint8_t>(i);
        span.end = static_cast<uint8_t>(i + 1);
    }
    return index;
}

constexpr std::array<RowSpan, 128> OPCODE_INDEX = build_opcode_index();

int32_t immediate(Imm field, uint32_t instruction) {
    switch (field) {
        case Imm::NONE:   return 0;
        case Imm::I:      return isa::imm_i(instruction);
        case Imm::S:      return isa::imm_s(instruction);
        case Imm::B:      return isa::imm_b(instruction);
        case Imm::U:      return isa::imm_u(instruction);
        case Imm::J:      return isa::imm_j(instruction);
        case Imm::SHAMT:  return isa::imm_i(instruction) & 0x1F;
        case Imm::UIMM12: return static_cast<int32_t>(instruction >> 20);
    }
    return 0;
}

} // namespace

DecodedInstruction Decoder::decode(uint32_t instruction) {
    DecodedInstruction d;
    d.raw = instruction;
    d.rd  = static_cast<uint8_t>(isa::rd(instruction));
    d.rs1 = static_cast<uint8_t>(isa::rs1(instruction));
    d.rs2 = static_cast<uint8_t>(isa::rs2(instruction));

    const RowSpan span = OPCODE_INDEX[isa::opcode(instruction)];
    for (size_t i = span.begin; i < span.end; ++i) {
        const DecodeRow& row = ROWS[i];
        if ((instruction & row.enc.mask) != row.enc.match) continue;

        const uint16_t imm_field = static_cast<uint16_t>(instruction >> 20);
        d.type = row.type;
        d.target_unit = row.unit;
        d.has_rd = row.has_rd;
        d.num_src_regs = row.num_src_regs;
        d.imm = immediate(row.imm, instruction);
        switch (row.op.kind) {
            case OpKind::NONE:   break;
            case OpKind::ALU:    d.alu_op = static_cast<AluOp>(row.op.value); break;
            case OpKind::MULDIV: d.muldiv_op = static_cast<MulDivOp>(row.op.value); break;
            case OpKind::MEM:    d.mem_op = static_cast<MemOp>(row.op.value); break;
            case OpKind::BRANCH: d.branch_op = static_cast<BranchOp>(row.op.value); break;
        }
        if (row.flags & F_TMEM_ROW) d.tmem_row = imm_field;
        if (row.flags & F_CSR) d.csr_addr = imm_field;
        if (row.flags & F_SFU_FUNC) d.sfu_func_id = static_cast<uint8_t>(imm_field & 0xF);
        if (row.flags & F_RS2_FROM_RD) d.rs2 = d.rd;
        d.tmma_hi = (row.flags & F_TMMA_HI) != 0;
        break;
    }
    return d;
}

} // namespace gpu_sim
