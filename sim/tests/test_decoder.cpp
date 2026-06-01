#include "catch.hpp"
#include "gpu_sim/decoder.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/types.h"

using namespace gpu_sim;

// Helper to build R-type instruction
static uint32_t r_type(uint32_t funct7, uint32_t rs2, uint32_t rs1,
                        uint32_t funct3, uint32_t rd, uint32_t opcode) {
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode;
}

// Helper to build I-type instruction
static uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t funct3,
                        uint32_t rd, uint32_t opcode) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) |
           (funct3 << 12) | (rd << 7) | opcode;
}

// Helper to build S-type instruction
static uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1,
                        uint32_t funct3, uint32_t opcode) {
    uint32_t imm_hi = (imm >> 5) & 0x7F;
    uint32_t imm_lo = imm & 0x1F;
    return (imm_hi << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (imm_lo << 7) | opcode;
}

// Helper to build B-type instruction
static uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1,
                        uint32_t funct3, uint32_t opcode) {
    uint32_t bit12 = (imm >> 12) & 1;
    uint32_t bit11 = (imm >> 11) & 1;
    uint32_t bits10_5 = (imm >> 5) & 0x3F;
    uint32_t bits4_1 = (imm >> 1) & 0xF;
    return (bit12 << 31) | (bits10_5 << 25) | (rs2 << 20) | (rs1 << 15) |
           (funct3 << 12) | (bits4_1 << 8) | (bit11 << 7) | opcode;
}

TEST_CASE("Decoder: ADD", "[decoder]") {
    // ADD x5, x1, x2: funct7=0x00, rs2=2, rs1=1, funct3=0, rd=5, opcode=0110011
    uint32_t instr = r_type(0x00, 2, 1, 0, 5, isa::OP_ALU_R);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::ALU_R);
    REQUIRE(d.alu_op == AluOp::ADD);
    REQUIRE(d.rd == 5);
    REQUIRE(d.rs1 == 1);
    REQUIRE(d.rs2 == 2);
    REQUIRE(d.target_unit == ExecUnit::ALU);
    REQUIRE(d.has_rd == true);
    REQUIRE(d.num_src_regs == 2);
}

TEST_CASE("Decoder: SUB", "[decoder]") {
    uint32_t instr = r_type(0x20, 3, 2, 0, 4, isa::OP_ALU_R);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::ALU_R);
    REQUIRE(d.alu_op == AluOp::SUB);
    REQUIRE(d.rd == 4);
    REQUIRE(d.rs1 == 2);
    REQUIRE(d.rs2 == 3);
}

TEST_CASE("Decoder: SLT", "[decoder]") {
    uint32_t instr = r_type(0x00, 2, 1, 2, 5, isa::OP_ALU_R);
    auto d = Decoder::decode(instr);
    REQUIRE(d.alu_op == AluOp::SLT);
}

TEST_CASE("Decoder: SLTU", "[decoder]") {
    uint32_t instr = r_type(0x00, 2, 1, 3, 5, isa::OP_ALU_R);
    auto d = Decoder::decode(instr);
    REQUIRE(d.alu_op == AluOp::SLTU);
}

TEST_CASE("Decoder: XOR, OR, AND", "[decoder]") {
    REQUIRE(Decoder::decode(r_type(0, 2, 1, 4, 5, isa::OP_ALU_R)).alu_op == AluOp::XOR);
    REQUIRE(Decoder::decode(r_type(0, 2, 1, 6, 5, isa::OP_ALU_R)).alu_op == AluOp::OR);
    REQUIRE(Decoder::decode(r_type(0, 2, 1, 7, 5, isa::OP_ALU_R)).alu_op == AluOp::AND);
}

TEST_CASE("Decoder: shifts R-type", "[decoder]") {
    REQUIRE(Decoder::decode(r_type(0x00, 2, 1, 1, 5, isa::OP_ALU_R)).alu_op == AluOp::SLL);
    REQUIRE(Decoder::decode(r_type(0x00, 2, 1, 5, 5, isa::OP_ALU_R)).alu_op == AluOp::SRL);
    REQUIRE(Decoder::decode(r_type(0x20, 2, 1, 5, 5, isa::OP_ALU_R)).alu_op == AluOp::SRA);
}

TEST_CASE("Decoder: ADDI", "[decoder]") {
    uint32_t instr = i_type(42, 1, 0, 5, isa::OP_ALU_I);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::ALU_I);
    REQUIRE(d.alu_op == AluOp::ADD);
    REQUIRE(d.imm == 42);
    REQUIRE(d.rs1 == 1);
    REQUIRE(d.rd == 5);
    REQUIRE(d.num_src_regs == 1);
}

TEST_CASE("Decoder: ADDI negative immediate", "[decoder]") {
    uint32_t instr = i_type(-10, 1, 0, 5, isa::OP_ALU_I);
    auto d = Decoder::decode(instr);
    REQUIRE(d.imm == -10);
}

TEST_CASE("Decoder: LUI", "[decoder]") {
    // LUI x5, 0x12345: upper 20 bits = 0x12345
    uint32_t instr = (0x12345 << 12) | (5 << 7) | isa::OP_LUI;
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::LUI);
    REQUIRE(d.rd == 5);
    REQUIRE(d.imm == static_cast<int32_t>(0x12345000));
    REQUIRE(d.num_src_regs == 0);
}

TEST_CASE("Decoder: AUIPC", "[decoder]") {
    uint32_t instr = (0x12345 << 12) | (5 << 7) | isa::OP_AUIPC;
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::AUIPC);
    REQUIRE(d.imm == static_cast<int32_t>(0x12345000));
}

TEST_CASE("Decoder: JAL", "[decoder]") {
    // JAL x1, +8: imm[20|10:1|11|19:12]
    // +8 = 0b1000, bits: imm[20]=0, imm[10:1]=0000000100, imm[11]=0, imm[19:12]=00000000
    uint32_t imm20 = 0;
    uint32_t imm10_1 = 4;
    uint32_t imm11 = 0;
    uint32_t imm19_12 = 0;
    uint32_t instr = (imm20 << 31) | (imm10_1 << 21) | (imm11 << 20) |
                     (imm19_12 << 12) | (1 << 7) | isa::OP_JAL;
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::JAL);
    REQUIRE(d.rd == 1);
    REQUIRE(d.imm == 8);
    REQUIRE(d.target_unit == ExecUnit::ALU);
}

TEST_CASE("Decoder: JALR", "[decoder]") {
    uint32_t instr = i_type(100, 3, 0, 1, isa::OP_JALR);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::JALR);
    REQUIRE(d.rd == 1);
    REQUIRE(d.rs1 == 3);
    REQUIRE(d.imm == 100);
    REQUIRE(d.num_src_regs == 1);
}

TEST_CASE("Decoder: BEQ", "[decoder]") {
    uint32_t instr = b_type(8, 2, 1, 0, isa::OP_BRANCH);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::BRANCH);
    REQUIRE(d.branch_op == BranchOp::BEQ);
    REQUIRE(d.rs1 == 1);
    REQUIRE(d.rs2 == 2);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 2);
}

TEST_CASE("Decoder: all branch types", "[decoder]") {
    REQUIRE(Decoder::decode(b_type(8, 2, 1, 0, isa::OP_BRANCH)).branch_op == BranchOp::BEQ);
    REQUIRE(Decoder::decode(b_type(8, 2, 1, 1, isa::OP_BRANCH)).branch_op == BranchOp::BNE);
    REQUIRE(Decoder::decode(b_type(8, 2, 1, 4, isa::OP_BRANCH)).branch_op == BranchOp::BLT);
    REQUIRE(Decoder::decode(b_type(8, 2, 1, 5, isa::OP_BRANCH)).branch_op == BranchOp::BGE);
    REQUIRE(Decoder::decode(b_type(8, 2, 1, 6, isa::OP_BRANCH)).branch_op == BranchOp::BLTU);
    REQUIRE(Decoder::decode(b_type(8, 2, 1, 7, isa::OP_BRANCH)).branch_op == BranchOp::BGEU);
}

TEST_CASE("Decoder: loads", "[decoder]") {
    REQUIRE(Decoder::decode(i_type(0, 1, 0, 5, isa::OP_LOAD)).mem_op == MemOp::LB);
    REQUIRE(Decoder::decode(i_type(0, 1, 1, 5, isa::OP_LOAD)).mem_op == MemOp::LH);
    REQUIRE(Decoder::decode(i_type(0, 1, 2, 5, isa::OP_LOAD)).mem_op == MemOp::LW);
    REQUIRE(Decoder::decode(i_type(0, 1, 4, 5, isa::OP_LOAD)).mem_op == MemOp::LBU);
    REQUIRE(Decoder::decode(i_type(0, 1, 5, 5, isa::OP_LOAD)).mem_op == MemOp::LHU);

    auto d = Decoder::decode(i_type(16, 3, 2, 7, isa::OP_LOAD));
    REQUIRE(d.type == InstructionType::LOAD);
    REQUIRE(d.target_unit == ExecUnit::LDST);
    REQUIRE(d.has_rd == true);
    REQUIRE(d.num_src_regs == 1);
    REQUIRE(d.imm == 16);
}

TEST_CASE("Decoder: stores", "[decoder]") {
    REQUIRE(Decoder::decode(s_type(0, 2, 1, 0, isa::OP_STORE)).mem_op == MemOp::SB);
    REQUIRE(Decoder::decode(s_type(0, 2, 1, 1, isa::OP_STORE)).mem_op == MemOp::SH);
    REQUIRE(Decoder::decode(s_type(0, 2, 1, 2, isa::OP_STORE)).mem_op == MemOp::SW);

    auto d = Decoder::decode(s_type(8, 5, 3, 2, isa::OP_STORE));
    REQUIRE(d.type == InstructionType::STORE);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 2);
}

TEST_CASE("Decoder: M-extension multiply", "[decoder]") {
    auto d = Decoder::decode(r_type(0x01, 2, 1, 0, 5, isa::OP_ALU_R));
    REQUIRE(d.type == InstructionType::MUL);
    REQUIRE(d.muldiv_op == MulDivOp::MUL);
    REQUIRE(d.target_unit == ExecUnit::MULTIPLY);

    REQUIRE(Decoder::decode(r_type(0x01, 2, 1, 1, 5, isa::OP_ALU_R)).muldiv_op == MulDivOp::MULH);
    REQUIRE(Decoder::decode(r_type(0x01, 2, 1, 2, 5, isa::OP_ALU_R)).muldiv_op == MulDivOp::MULHSU);
    REQUIRE(Decoder::decode(r_type(0x01, 2, 1, 3, 5, isa::OP_ALU_R)).muldiv_op == MulDivOp::MULHU);
}

TEST_CASE("Decoder: M-extension divide", "[decoder]") {
    auto d = Decoder::decode(r_type(0x01, 2, 1, 4, 5, isa::OP_ALU_R));
    REQUIRE(d.type == InstructionType::DIV);
    REQUIRE(d.muldiv_op == MulDivOp::DIV);
    REQUIRE(d.target_unit == ExecUnit::DIVIDE);

    REQUIRE(Decoder::decode(r_type(0x01, 2, 1, 5, 5, isa::OP_ALU_R)).muldiv_op == MulDivOp::DIVU);
    REQUIRE(Decoder::decode(r_type(0x01, 2, 1, 6, 5, isa::OP_ALU_R)).muldiv_op == MulDivOp::REM);
    REQUIRE(Decoder::decode(r_type(0x01, 2, 1, 7, 5, isa::OP_ALU_R)).muldiv_op == MulDivOp::REMU);
}

TEST_CASE("Decoder: ECALL", "[decoder]") {
    uint32_t instr = i_type(0, 0, 0, 0, isa::OP_SYSTEM);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::ECALL);
    REQUIRE(d.target_unit == ExecUnit::SYSTEM);
    REQUIRE(d.has_rd == false);
}

TEST_CASE("Decoder: EBREAK", "[decoder]") {
    uint32_t instr = i_type(1, 0, 0, 0, isa::OP_SYSTEM);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::EBREAK);
    REQUIRE(d.target_unit == ExecUnit::SYSTEM);
}

TEST_CASE("Decoder: CSRRS (warp_id)", "[decoder]") {
    // CSRRS x5, 0xC00, x0: funct3=2, imm=0xC00, rs1=0, rd=5
    uint32_t instr = i_type(0xC00, 0, 2, 5, isa::OP_SYSTEM);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::CSR);
    REQUIRE(d.csr_addr == isa::CSR_WARP_ID);
    REQUIRE(d.rd == 5);
    REQUIRE(d.has_rd == true);
}

TEST_CASE("Decoder: CSRRS with nonzero rs1 is invalid", "[decoder]") {
    uint32_t instr = i_type(0xC00, 1, isa::FUNCT3_CSRRS, 5, isa::OP_SYSTEM);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::INVALID);
}

TEST_CASE("Decoder: CSRRW is invalid for identity CSRs", "[decoder]") {
    uint32_t instr = i_type(0xC00, 0, isa::FUNCT3_CSRRW, 5, isa::OP_SYSTEM);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::INVALID);
}

TEST_CASE("Decoder: FENCE is NOP", "[decoder]") {
    uint32_t instr = i_type(0, 0, 0, 0, isa::OP_FENCE);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::FENCE);
    REQUIRE(d.target_unit == ExecUnit::ALU);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 0);
}

TEST_CASE("Decoder: VDOT8", "[decoder]") {
    // VDOT8 rd, x1, x2: R-type, opcode=0001011, funct7=0x00, funct3=0.
    // Spec §2.2: rd is REINTERPRETED as the accumulator index (rd[3:0]); VDOT8
    // reads/writes the accumulator file and NO GPRF rd. It reads exactly two
    // GPRF operands (rs1, rs2) so it gathers in a single operand-collect cycle.
    // VDOT8 runs on the dedicated ACCUM execution unit.
    uint32_t instr = r_type(isa::FUNCT7_VDOT8, 2, 1, 0, 5, isa::OP_VDOT8);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::VDOT8);
    REQUIRE(d.target_unit == ExecUnit::ACCUM);
    REQUIRE(d.has_rd == false);          // accumulator-destined, not a GPRF write
    REQUIRE(d.num_src_regs == 2);        // rs1, rs2 from the GPRF (2-port gather)
    REQUIRE(d.reads_accum == true);      // RAW on the accumulator
    REQUIRE(d.writes_accum == true);     // WAW on the accumulator
    REQUIRE(d.accum_index == 5);         // rd[3:0]
    REQUIRE(d.rs1 == 1);
    REQUIRE(d.rs2 == 2);
}

TEST_CASE("Decoder: VDOT8 accumulator index masks to low 4 bits", "[decoder]") {
    // Spec §2.2/§7.1: only rd[3:0] selects the accumulator; bit 4 is reserved.
    // rd=17 (0b10001) must alias accumulator index 1.
    uint32_t instr = r_type(isa::FUNCT7_VDOT8, 2, 1, 0, 17, isa::OP_VDOT8);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::VDOT8);
    REQUIRE(d.accum_index == 1);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.writes_accum == true);
}

TEST_CASE("Decoder: MOV_G2A", "[decoder]") {
    // MOV_G2A rd, rs1: funct7=0x01. acc[rd[3:0]] <- gpr[rs1]. Executes on the
    // ACCUM unit; writes the accumulator (no GPRF write), reads one GPRF operand.
    uint32_t instr = r_type(isa::FUNCT7_MOV_G2A, 0, 3, 0, 6, isa::OP_VDOT8);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::MOV_G2A);
    REQUIRE(d.target_unit == ExecUnit::ACCUM);
    REQUIRE(d.has_rd == false);          // accumulator-destined
    REQUIRE(d.num_src_regs == 1);        // rs1 from the GPRF
    REQUIRE(d.reads_accum == false);
    REQUIRE(d.writes_accum == true);
    REQUIRE(d.accum_index == 6);         // rd[3:0]
    REQUIRE(d.rs1 == 3);
}

TEST_CASE("Decoder: MOV_G2A accumulator index masks to low 4 bits", "[decoder]") {
    // rd=20 (0b10100) -> acc index 4.
    uint32_t instr = r_type(isa::FUNCT7_MOV_G2A, 0, 3, 0, 20, isa::OP_VDOT8);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::MOV_G2A);
    REQUIRE(d.accum_index == 4);
}

TEST_CASE("Decoder: MOV_A2G", "[decoder]") {
    // MOV_A2G rd, rs1: funct7=0x02. gpr[rd] <- acc[rs1[3:0]]. Executes on ALU;
    // writes the GPRF rd, reads the accumulator (sourced from rs1[3:0]), and
    // reads NO GPRF source operand.
    uint32_t instr = r_type(isa::FUNCT7_MOV_A2G, 0, 9, 0, 7, isa::OP_VDOT8);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::MOV_A2G);
    REQUIRE(d.target_unit == ExecUnit::ALU);
    REQUIRE(d.has_rd == true);           // GPRF rd
    REQUIRE(d.rd == 7);
    REQUIRE(d.num_src_regs == 0);        // source is the accumulator, not the GPRF
    REQUIRE(d.reads_accum == true);
    REQUIRE(d.writes_accum == false);
    REQUIRE(d.accum_index == 9);         // rs1[3:0]
}

TEST_CASE("Decoder: MOV_A2G accumulator index masks to low 4 bits", "[decoder]") {
    // rs1=18 (0b10010) -> acc index 2.
    uint32_t instr = r_type(isa::FUNCT7_MOV_A2G, 0, 18, 0, 7, isa::OP_VDOT8);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::MOV_A2G);
    REQUIRE(d.accum_index == 2);
}

TEST_CASE("Decoder: TLOOKUP", "[decoder]") {
    // TLOOKUP x5, x1, 256: I-type, opcode=0101011
    uint32_t instr = i_type(256, 1, 0, 5, isa::OP_TLOOKUP);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::TLOOKUP);
    REQUIRE(d.target_unit == ExecUnit::TLOOKUP);
    REQUIRE(d.has_rd == true);
    REQUIRE(d.num_src_regs == 1);
    REQUIRE(d.imm == 256);
    REQUIRE(d.rd == 5);
    REQUIRE(d.rs1 == 1);
}

TEST_CASE("Decoder: custom-0 reserved funct7 is invalid", "[decoder]") {
    // Spec §2.2.1: funct7 0x00/0x01/0x02 are VDOT8/MOV_G2A/MOV_A2G; ALL other
    // funct7 values under opcode 0x0b are reserved and decode as illegal.
    // funct7=0x01 is now MOV_G2A (a valid instruction), so the INVALID case
    // must use funct7 >= 0x03.
    REQUIRE(Decoder::decode(r_type(0x03, 2, 1, 0, 5, isa::OP_VDOT8)).type
            == InstructionType::INVALID);
    REQUIRE(Decoder::decode(r_type(0x20, 2, 1, 0, 5, isa::OP_VDOT8)).type
            == InstructionType::INVALID);
    REQUIRE(Decoder::decode(r_type(0x7F, 2, 1, 0, 5, isa::OP_VDOT8)).type
            == InstructionType::INVALID);
}

TEST_CASE("Decoder: custom-0 nonzero funct3 is invalid", "[decoder]") {
    // Spec §2.2.1: all three custom-0 instructions use funct3=000; any other
    // funct3 is reserved/illegal even with a defined funct7.
    REQUIRE(Decoder::decode(r_type(isa::FUNCT7_VDOT8, 2, 1, 0x1, 5, isa::OP_VDOT8)).type
            == InstructionType::INVALID);
    REQUIRE(Decoder::decode(r_type(isa::FUNCT7_MOV_G2A, 0, 3, 0x4, 6, isa::OP_VDOT8)).type
            == InstructionType::INVALID);
    REQUIRE(Decoder::decode(r_type(isa::FUNCT7_MOV_A2G, 0, 9, 0x7, 7, isa::OP_VDOT8)).type
            == InstructionType::INVALID);
}

TEST_CASE("Decoder: BARRIER (custom-2 funct3=0x0)", "[decoder][barrier]") {
    // BARRIER: all-warp synchronization on the custom-2 opcode (shared with
    // SHLD), funct3=0x0. No operands and no GPRF/memory effect; routed to
    // ExecUnit::SYSTEM so the scheduler treats it as a control op consumed at
    // issue rather than dispatching it to a datapath unit.
    uint32_t instr = i_type(0, 0, isa::FUNCT3_BARRIER, 0, isa::OP_SHLD);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::BARRIER);
    REQUIRE(d.target_unit == ExecUnit::SYSTEM);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 0);
    REQUIRE(d.reads_accum == false);
    REQUIRE(d.writes_accum == false);
}

TEST_CASE("Decoder: custom-2 SHLD still decodes after the funct3 split", "[decoder][barrier]") {
    // Regression for the OP_SHLD funct3 switch: funct3=FUNCT3_SHW (0x2) must
    // still decode as SHARED_LOAD with its I-type semantics unchanged.
    uint32_t instr = i_type(64, 3, isa::FUNCT3_SHW, 7, isa::OP_SHLD);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::SHARED_LOAD);
    REQUIRE(d.target_unit == ExecUnit::LDST);
    REQUIRE(d.has_rd == true);
    REQUIRE(d.num_src_regs == 1);
    REQUIRE(d.imm == 64);
    REQUIRE(d.rd == 7);
    REQUIRE(d.rs1 == 3);
}

TEST_CASE("Decoder: custom-2 undefined funct3 is invalid", "[decoder][barrier]") {
    // funct3 0x0 (BARRIER), 0x2 (SHLD), and 0x3 (SHLDA) are defined on
    // custom-2; the rest are reserved (future sub-word widths) and decode as
    // INVALID.
    REQUIRE(Decoder::decode(i_type(0, 0, 0x1, 0, isa::OP_SHLD)).type
            == InstructionType::INVALID);
    REQUIRE(Decoder::decode(i_type(0, 0, 0x4, 0, isa::OP_SHLD)).type
            == InstructionType::INVALID);
    REQUIRE(Decoder::decode(i_type(0, 0, 0x7, 0, isa::OP_SHLD)).type
            == InstructionType::INVALID);
}

TEST_CASE("Decoder: SHLDA (custom-2 funct3=0x3)", "[decoder][shared_accum]") {
    // SHLDA: acc[rd&0xF] <- shmem[rs1 + imm_i]. I-type encoding (rs1 + imm_i),
    // GPR-only addressing. The destination is the accumulator file (not the
    // GPRF): has_rd=false, writes_accum=true, accum_index = rd & 0xF. Only rs1
    // is a GPRF source (num_src_regs=1). rd=0x17 -> accum_index 0x7.
    uint32_t instr = i_type(64, 3, isa::FUNCT3_SHA, 0x17, isa::OP_SHLD);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::SHARED_LOAD_ACCUM);
    REQUIRE(d.target_unit == ExecUnit::LDST);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.writes_accum == true);
    REQUIRE(d.reads_accum == false);
    REQUIRE(d.accum_index == 0x7);
    REQUIRE(d.num_src_regs == 1);
    REQUIRE(d.imm == 64);
    REQUIRE(d.rs1 == 3);
}

TEST_CASE("Decoder: SHSTA (custom-3 funct3=0x3)", "[decoder][shared_accum]") {
    // SHSTA: shmem[rs1 + imm_s] <- acc[rs2&0xF]. S-type encoding (rs1 + imm_s),
    // GPR-only addressing. The store data comes from the accumulator file: the
    // rs2 field is reinterpreted as the accumulator index (low 4 bits), NOT a
    // GPRF source, so reads_accum=true and num_src_regs=1 (rs1 base only).
    // rs2=0x1A -> accum_index 0xA. has_rd=false (a store produces no writeback).
    uint32_t instr = s_type(32, 0x1A, 5, isa::FUNCT3_SHA, isa::OP_SHST);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::SHARED_STORE_ACCUM);
    REQUIRE(d.target_unit == ExecUnit::LDST);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.reads_accum == true);
    REQUIRE(d.writes_accum == false);
    REQUIRE(d.accum_index == 0xA);
    REQUIRE(d.num_src_regs == 1);
    REQUIRE(d.imm == 32);
    REQUIRE(d.rs1 == 5);
}

TEST_CASE("Decoder: custom-3 undefined funct3 is invalid", "[decoder][shared_accum]") {
    // funct3 0x2 (SHST) and 0x3 (SHSTA) are defined on custom-3; the rest are
    // reserved (future sub-word widths) and decode as INVALID.
    REQUIRE(Decoder::decode(s_type(0, 0, 0, 0x0, isa::OP_SHST)).type
            == InstructionType::INVALID);
    REQUIRE(Decoder::decode(s_type(0, 0, 0, 0x1, isa::OP_SHST)).type
            == InstructionType::INVALID);
    REQUIRE(Decoder::decode(s_type(0, 0, 0, 0x7, isa::OP_SHST)).type
            == InstructionType::INVALID);
}
