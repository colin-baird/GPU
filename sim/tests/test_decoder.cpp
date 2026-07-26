#include "catch.hpp"
#include "gpu_sim/decoder.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/types.h"
#include "rv32_encode.h"

using namespace gpu_sim;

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

TEST_CASE("Decoder: TMMA.LO field mux -- rs2 is the rd field, not a GPRF dest",
          "[decoder][tensor]") {
    // TMMA.LO rd, rs1, imm12: I-type, opcode=OP_TENSOR, funct3=FUNCT3_TMMA_LO.
    // Spec §2.2/§4.4: rs1 names a_base; the rd FIELD is read as a source
    // (b_base) via decode's field mux, routed onto d.rs2 -- NOT a GPRF
    // destination. Use distinct rs1/rd field values to catch a decoder that
    // accidentally aliases them.
    uint32_t instr = i_type(4, /*rs1=*/9, isa::FUNCT3_TMMA_LO, /*rd field=*/21, isa::OP_TENSOR);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::TMMA);
    REQUIRE(d.target_unit == ExecUnit::TENSOR);
    REQUIRE(d.has_rd == false);      // no GPRF write -- rd field is a source
    REQUIRE(d.num_src_regs == 2);    // rs1 + the rd-field-as-rs2 mux, 1 cycle
    REQUIRE(d.rs1 == 9);
    REQUIRE(d.rs2 == 21);            // the rd field's bits, muxed onto rs2
    REQUIRE(d.tmem_row == 4);
    REQUIRE(d.tmma_hi == false);
}

TEST_CASE("Decoder: TMMA.HI selects the HI half", "[decoder][tensor]") {
    uint32_t instr = i_type(10, /*rs1=*/2, isa::FUNCT3_TMMA_HI, /*rd field=*/3, isa::OP_TENSOR);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::TMMA);
    REQUIRE(d.target_unit == ExecUnit::TENSOR);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 2);
    REQUIRE(d.rs1 == 2);
    REQUIRE(d.rs2 == 3);
    REQUIRE(d.tmem_row == 10);
    REQUIRE(d.tmma_hi == true);
}

TEST_CASE("Decoder: TMMA tmem_row with imm bit 11 set is NOT sign-extended",
          "[decoder][tensor]") {
    // Row indices are raw (zero-extended) 12-bit values, even though imm_i()
    // sign-extends internally. imm=2049 (0x801) has bit 11 set, so a decoder
    // that forgot to re-mask to 0xFFF after imm_i() would produce a huge
    // negative-looking value instead of row 2049.
    uint32_t instr = i_type(2049, 1, isa::FUNCT3_TMMA_LO, 2, isa::OP_TENSOR);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::TMMA);
    REQUIRE(d.tmem_row == 2049);

    // The all-ones 12-bit value (row 4095, the top of the imm12 range).
    uint32_t instr_max = i_type(4095, 1, isa::FUNCT3_TMMA_LO, 2, isa::OP_TENSOR);
    REQUIRE(Decoder::decode(instr_max).tmem_row == 4095);
}

TEST_CASE("Decoder: TMEMRD is an ordinary ALU GPRF write, no GPRF sources",
          "[decoder][tensor]") {
    // TMEMRD rd, imm12: I-type, funct3=FUNCT3_TMEMRD. Real GPRF destination
    // (rd), no GPRF source operands -- the row is immediate-only.
    uint32_t instr = i_type(2048, /*rs1=*/0, isa::FUNCT3_TMEMRD, /*rd=*/8, isa::OP_TENSOR);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::TMEM_READ);
    REQUIRE(d.target_unit == ExecUnit::ALU);
    REQUIRE(d.has_rd == true);
    REQUIRE(d.rd == 8);
    REQUIRE(d.num_src_regs == 0);
    REQUIRE(d.tmem_row == 2048);  // bit 11 set: catches sign-extension bugs
}

TEST_CASE("Decoder: TMEMZ has no operands, targets TENSOR", "[decoder][tensor]") {
    uint32_t instr = i_type(7, 0, isa::FUNCT3_TMEMZ, 0, isa::OP_TENSOR);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::TMEM_ZERO);
    REQUIRE(d.target_unit == ExecUnit::TENSOR);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 0);
    REQUIRE(d.tmem_row == 7);
}

TEST_CASE("Decoder: TWAIT imm=0 is valid, issue-consumed on SYSTEM", "[decoder][tensor]") {
    uint32_t instr = i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::TWAIT);
    REQUIRE(d.target_unit == ExecUnit::SYSTEM);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 0);
    REQUIRE(d.imm == 0);
}

TEST_CASE("Decoder: TWAIT nonzero imm decodes as an unsigned wait_group threshold",
          "[decoder][tensor]") {
    // Spec §2.5 (revised): imm12 is an UNSIGNED 12-bit wait threshold
    // (wait_group(N)). A nonzero value is legal and decodes as TWAIT with
    // d.imm carrying the zero-extended 12-bit threshold. The instruction is
    // still issue-consumed on SYSTEM with no operands or GPRF write.
    auto d1 = Decoder::decode(i_type(1, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR));
    REQUIRE(d1.type == InstructionType::TWAIT);
    REQUIRE(d1.target_unit == ExecUnit::SYSTEM);
    REQUIRE(d1.has_rd == false);
    REQUIRE(d1.num_src_regs == 0);
    REQUIRE(d1.imm == 1);

    // Top of the imm12 range decodes as the exact unsigned value 4095.
    auto d_max = Decoder::decode(i_type(4095, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR));
    REQUIRE(d_max.type == InstructionType::TWAIT);
    REQUIRE(d_max.imm == 4095);

    // A sign-bit-set encoding (imm[11] == 1) must be ZERO-extended (masked to
    // 0xFFF), not sign-extended: a threshold is unsigned. The i_type helper
    // masks its argument to 12 bits, so imm = -1 places 0xFFF in the field;
    // imm_i() would sign-extend that to -1, but the decoder masks it back to
    // 0xFFF = 4095. A regression to sign-extension would surface here as a
    // negative d.imm (which, promoted against the unsigned counter in the
    // scheduler, would make the gate never stall).
    auto d_neg = Decoder::decode(i_type(-1, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR));
    REQUIRE(d_neg.type == InstructionType::TWAIT);
    REQUIRE(d_neg.imm == 4095);

    // An isolated sign bit (imm field 0x800) masks to 2048, not a negative.
    auto d_signbit = Decoder::decode(i_type(0x800, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR));
    REQUIRE(d_signbit.type == InstructionType::TWAIT);
    REQUIRE(d_signbit.imm == 2048);
}

TEST_CASE("Decoder: custom-0 (OP_TENSOR) reserved funct3 0x7 is invalid",
          "[decoder][tensor]") {
    // funct3 0x5/0x6 used to be reserved too but now decode SETRPC/JOIN (spec
    // sec 2.6) -- see the dedicated SETRPC/JOIN decode tests below. Only 0x7
    // remains reserved/illegal.
    REQUIRE(Decoder::decode(i_type(0, 1, 0x7, 2, isa::OP_TENSOR)).type
            == InstructionType::INVALID);
}

TEST_CASE("Decoder: SETRPC (custom-0 funct3=0x5, B-type) extracts a positive B-imm",
          "[decoder][divergence]") {
    // SETRPC <label>: B-type, rs1=rs2=x0, funct3=0x5, opcode=custom-0
    // (0b0001011). B-imm = signed byte offset to the reconvergence PC.
    //
    // Raw word constructed by hand from the RISC-V B-type layout (NOT via the
    // b_type() test helper or isa::imm_b(), to avoid a shared encode/decode
    // bug masking itself) for imm = +64 (0b0..0_0100_0000, 13-bit signed
    // field with implicit LSB=0):
    //   bit[31]    = imm[12]    = 0
    //   bits[30:25]= imm[10:5]  = 0b000010  (imm bit 6 is the only set bit)
    //   bits[24:20]= rs2        = 0b00000
    //   bits[19:15]= rs1        = 0b00000
    //   bits[14:12]= funct3     = 0b101 (0x5)
    //   bits[11:8] = imm[4:1]   = 0b0000
    //   bit[7]     = imm[11]    = 0
    //   bits[6:0]  = opcode     = 0b0001011
    // Assembled: 0000_0100_0000_0000_0101_0000_0000_1011 = 0x0400500B
    uint32_t instr = 0x0400500Bu;
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::SETRPC);
    REQUIRE(d.imm == 64);
    REQUIRE(d.target_unit == ExecUnit::ALU);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 0);
}

TEST_CASE("Decoder: SETRPC (custom-0 funct3=0x5, B-type) extracts a negative B-imm",
          "[decoder][divergence]") {
    // Same instruction family as above, imm = -64. Two's-complement 13-bit
    // field (implicit LSB=0) for -64 is 0x1FC0 (8192 - 64 = 8128 = 0x1FC0):
    //   bit12     = (0x1FC0 >> 12) & 1 = 1
    //   bit11     = (0x1FC0 >> 11) & 1 = 1
    //   bits10_5  = (0x1FC0 >> 5) & 0x3F  = 0x3E  (0b111110)
    //   bits4_1   = (0x1FC0 >> 1) & 0xF   = 0x0
    // Assembled (rs1=rs2=0, funct3=0x5, opcode=0x0B):
    //   bit31=1, bits30:25=0x3E, bits24:20=0, bits19:15=0, bits14:12=0x5,
    //   bits11:8=0x0, bit7=1, bits6:0=0x0B
    //   = 1111_1100_0000_0000_0101_0000_1000_1011 = 0xFC00508B
    uint32_t instr = 0xFC00508Bu;
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::SETRPC);
    REQUIRE(d.imm == -64);
    REQUIRE(d.target_unit == ExecUnit::ALU);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 0);
}

TEST_CASE("Decoder: SETRPC B-imm round-trips through the shared b_type() helper too",
          "[decoder][divergence]") {
    // Cross-check the hand-derived words above against the pre-existing
    // b_type() helper (already exercised by the BRANCH decode tests in this
    // file) for a spread of offsets, including the ±4KB span boundary.
    for (int32_t imm : {2, -2, 64, -64, 4094, -4096}) {
        uint32_t instr = b_type(imm, /*rs2=*/0, /*rs1=*/0, isa::FUNCT3_SETRPC, isa::OP_TENSOR);
        auto d = Decoder::decode(instr);
        REQUIRE(d.type == InstructionType::SETRPC);
        REQUIRE(d.imm == imm);
    }
}

TEST_CASE("Decoder: JOIN (custom-0 funct3=0x6, I-type) has no operands, targets ALU",
          "[decoder][divergence]") {
    // JOIN: I-type, rd=rs1=x0, imm=0 (.insn i 0x0b, 0x6, x0, x0, 0).
    uint32_t instr = i_type(0, /*rs1=*/0, isa::FUNCT3_JOIN, /*rd=*/0, isa::OP_TENSOR);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::JOIN);
    REQUIRE(d.target_unit == ExecUnit::ALU);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 0);
}

TEST_CASE("Decoder: TMEMLD (custom-2 funct3=0x3, the freed SHLDA slot)",
          "[decoder][tensor]") {
    // TMEMLD rs1, imm12: I-type on custom-2. Unlike SHLD the immediate is NOT
    // added to the address -- rs1 alone is the SMEM byte base, imm12 is
    // entirely the TMEM row. Routes to ExecUnit::TENSOR, not LDST.
    uint32_t instr = i_type(12, /*rs1=*/4, isa::FUNCT3_TMEMLD, /*rd unused*/0, isa::OP_SHLD);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::TMEM_LOAD);
    REQUIRE(d.target_unit == ExecUnit::TENSOR);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 1);
    REQUIRE(d.rs1 == 4);
    REQUIRE(d.tmem_row == 12);
}

TEST_CASE("Decoder: TLOOKUP", "[decoder]") {
    // TLOOKUP x5, x1, 256: I-type, opcode=0101011
    uint32_t instr = i_type(256, 1, 0, 5, isa::OP_TLOOKUP);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::TLOOKUP);
    REQUIRE(d.target_unit == ExecUnit::SFU);
    REQUIRE(d.has_rd == true);
    REQUIRE(d.num_src_regs == 1);
    REQUIRE(d.imm == 256);
    REQUIRE(d.rd == 5);
    REQUIRE(d.rs1 == 1);
}

TEST_CASE("Decoder: BARRIER (custom-2 funct3=0x0)", "[decoder][barrier]") {
    // BARRIER: all-warp synchronization on the custom-2 opcode (shared with
    // SHLD/TMEMLD), funct3=0x0. No operands and no GPRF/memory effect; routed
    // to ExecUnit::SYSTEM so the scheduler treats it as a control op consumed
    // at issue rather than dispatching it to a datapath unit.
    uint32_t instr = i_type(0, 0, isa::FUNCT3_BARRIER, 0, isa::OP_SHLD);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::BARRIER);
    REQUIRE(d.target_unit == ExecUnit::SYSTEM);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 0);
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

TEST_CASE("Decoder: TMEMBASE (custom-2 funct3=0x1)", "[decoder][tensor]") {
    // Spec §2.4/§2.5: custom-2 funct3=0x1 is TMEMBASE, the per-warp TMEM base
    // register write. Immediate-only -- rs1/rd ignored, no GPRF/memory effect;
    // routed to ExecUnit::SYSTEM so the scheduler consumes it at issue (like
    // BARRIER) rather than dispatching it. The 12-bit base is carried in
    // tmem_row so the functional model can read it.
    uint32_t instr = i_type(64, /*rs1 ignored*/ 3, isa::FUNCT3_TMEMBASE,
                            /*rd ignored*/ 7, isa::OP_SHLD);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::TMEMBASE);
    REQUIRE(d.target_unit == ExecUnit::SYSTEM);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 0);
    REQUIRE(d.tmem_row == 64);
}

TEST_CASE("Decoder: TMEMBASE captures imm12 mod 4096 across the sign boundary",
          "[decoder][tensor]") {
    // Spec §2.2/§2.5: the base is the raw 12-bit immediate, effective_row later
    // wraps with & 0xFFF. The decoder stores imm_i(instruction) & 0xFFF, so a
    // negative or "large" imm12 encoding must land as its unsigned 12-bit value
    // -- never a sign-extended 32-bit quantity that would blow past a 12-bit
    // base or index a nonexistent row.
    // -1 encodes field 0xFFF -> base 4095 (the top of the 12-bit range).
    REQUIRE(Decoder::decode(i_type(-1, 0, isa::FUNCT3_TMEMBASE, 0, isa::OP_SHLD))
                .tmem_row == 4095);
    // Field 0x800 is the most-negative imm12 (-2048), which must be captured as
    // 2048, NOT sign-extended to a huge value.
    REQUIRE(Decoder::decode(i_type(0x800, 0, isa::FUNCT3_TMEMBASE, 0, isa::OP_SHLD))
                .tmem_row == 2048);
    // The largest positive imm12 (0x7FF = 2047) is captured verbatim.
    REQUIRE(Decoder::decode(i_type(0x7FF, 0, isa::FUNCT3_TMEMBASE, 0, isa::OP_SHLD))
                .tmem_row == 2047);
    REQUIRE(Decoder::decode(i_type(0, 0, isa::FUNCT3_TMEMBASE, 0, isa::OP_SHLD))
                .tmem_row == 0);
}

TEST_CASE("Decoder: CPASYNC (custom-2 funct3=0x4)", "[decoder][copy]") {
    // CPASYNC rs1, rs2: enqueue one 2D global->SMEM copy descriptor. S-type
    // (the SHST encoding template): rs1 = global source base G, rs2 = SMEM
    // destination base D, no rd, imm12 reserved. Routes to ExecUnit::COPY --
    // off-arbiter like the tensor orchestrator, so no writeback slot.
    uint32_t instr = s_type(/*imm=*/0, /*rs2=*/9, /*rs1=*/4,
                            isa::FUNCT3_CPASYNC, isa::OP_SHLD);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::COPY_ASYNC);
    REQUIRE(d.target_unit == ExecUnit::COPY);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 2);
    REQUIRE(d.rs1 == 4);
    REQUIRE(d.rs2 == 9);
}

TEST_CASE("Decoder: CPSHAPE (custom-2 funct3=0x5)", "[decoder][copy]") {
    // CPSHAPE rs1, rs2: set the per-warp copy shape. Same S-type shape as
    // CPASYNC (rs1 = global row stride S, rs2 = the packed shape word), but it
    // resolves on the ALU with no writeback -- the SETRPC/JOIN precedent.
    uint32_t instr = s_type(/*imm=*/0, /*rs2=*/13, /*rs1=*/2,
                            isa::FUNCT3_CPSHAPE, isa::OP_SHLD);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::COPY_SHAPE);
    REQUIRE(d.target_unit == ExecUnit::ALU);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 2);
    REQUIRE(d.rs1 == 2);
    REQUIRE(d.rs2 == 13);
}

TEST_CASE("Decoder: CPWAIT (custom-2 funct3=0x6)", "[decoder][copy]") {
    // CPWAIT imm12: wait_group against the outstanding-COPY counter. I-type,
    // issue-consumed on SYSTEM exactly like TWAIT: no operands, no GPRF write.
    uint32_t instr = i_type(3, /*rs1 ignored*/ 5, isa::FUNCT3_CPWAIT,
                            /*rd ignored*/ 6, isa::OP_SHLD);
    auto d = Decoder::decode(instr);
    REQUIRE(d.type == InstructionType::COPY_WAIT);
    REQUIRE(d.target_unit == ExecUnit::SYSTEM);
    REQUIRE(d.has_rd == false);
    REQUIRE(d.num_src_regs == 0);
    REQUIRE(d.imm == 3);
}

TEST_CASE("Decoder: CPWAIT threshold is zero-extended, never sign-extended",
          "[decoder][copy]") {
    // The wait threshold is an UNSIGNED 12-bit count (the TWAIT rule): a "-1"
    // encoding is the field 0xFFF = 4095, not a negative int32 that would
    // compare as an unreachable threshold.
    REQUIRE(Decoder::decode(i_type(-1, 0, isa::FUNCT3_CPWAIT, 0, isa::OP_SHLD)).imm
            == 4095);
    REQUIRE(Decoder::decode(i_type(0x800, 0, isa::FUNCT3_CPWAIT, 0, isa::OP_SHLD)).imm
            == 2048);
    REQUIRE(Decoder::decode(i_type(0, 0, isa::FUNCT3_CPWAIT, 0, isa::OP_SHLD)).imm
            == 0);
}

TEST_CASE("Decoder: custom-2 undefined funct3 is invalid", "[decoder][barrier]") {
    // funct3 0x0 (BARRIER), 0x1 (TMEMBASE), 0x2 (SHLD), 0x3 (TMEMLD), 0x4
    // (CPASYNC), 0x5 (CPSHAPE), and 0x6 (CPWAIT) are defined on custom-2. Only
    // funct3 0x7 remains reserved and decodes as INVALID -- the copy-engine ops
    // consumed 0x4-0x6, which this suite previously asserted were reserved.
    REQUIRE(Decoder::decode(i_type(0, 0, 0x7, 0, isa::OP_SHLD)).type
            == InstructionType::INVALID);
    // Guard against a silent regression the other way: the three claimed slots
    // must NOT decode as INVALID.
    REQUIRE(Decoder::decode(i_type(0, 0, 0x4, 0, isa::OP_SHLD)).type
            == InstructionType::COPY_ASYNC);
    REQUIRE(Decoder::decode(i_type(0, 0, 0x5, 0, isa::OP_SHLD)).type
            == InstructionType::COPY_SHAPE);
    REQUIRE(Decoder::decode(i_type(0, 0, 0x6, 0, isa::OP_SHLD)).type
            == InstructionType::COPY_WAIT);
}

TEST_CASE("Decoder: custom-3 funct3=0x3 (the deleted SHSTA slot) is invalid",
          "[decoder][shared_reserved]") {
    // Spec §2.2.1/§2.4: SHSTA is deleted with NO replacement -- there is no
    // TMEM->SMEM store path. custom-3 funct3=0x3 must decode as reserved.
    REQUIRE(Decoder::decode(s_type(0, 0, 0, 0x3, isa::OP_SHST)).type
            == InstructionType::INVALID);
}

TEST_CASE("Decoder: custom-3 undefined funct3 is invalid", "[decoder][shared_reserved]") {
    // Only funct3 0x2 (SHST) is defined on custom-3; the rest are reserved
    // (including the former SHSTA slot, 0x3) and decode as INVALID.
    REQUIRE(Decoder::decode(s_type(0, 0, 0, 0x0, isa::OP_SHST)).type
            == InstructionType::INVALID);
    REQUIRE(Decoder::decode(s_type(0, 0, 0, 0x1, isa::OP_SHST)).type
            == InstructionType::INVALID);
    REQUIRE(Decoder::decode(s_type(0, 0, 0, 0x7, isa::OP_SHST)).type
            == InstructionType::INVALID);
}
