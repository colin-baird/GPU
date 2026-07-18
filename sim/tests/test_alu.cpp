#include "catch.hpp"
#include "gpu_sim/functional/alu.h"
#include <array>
#include <climits>

using namespace gpu_sim;

namespace {
using Tile = std::array<std::array<int8_t, TENSOR_ARRAY_DIM>, TENSOR_ARRAY_DIM>;

Tile zero_tile() {
    Tile t{};
    for (auto& row : t) row.fill(0);
    return t;
}
}  // namespace

TEST_CASE("ALU: ADD", "[alu]") {
    REQUIRE(execute_alu(AluOp::ADD, 5, 3) == 8);
    REQUIRE(execute_alu(AluOp::ADD, 0xFFFFFFFF, 1) == 0);  // Overflow wraps
    REQUIRE(execute_alu(AluOp::ADD, 0, 0) == 0);
}

TEST_CASE("ALU: SUB", "[alu]") {
    REQUIRE(execute_alu(AluOp::SUB, 10, 3) == 7);
    REQUIRE(execute_alu(AluOp::SUB, 0, 1) == 0xFFFFFFFF);
    REQUIRE(execute_alu(AluOp::SUB, 5, 5) == 0);
}

TEST_CASE("ALU: XOR", "[alu]") {
    REQUIRE(execute_alu(AluOp::XOR, 0xFF00FF00, 0x0F0F0F0F) == 0xF00FF00F);
}

TEST_CASE("ALU: OR", "[alu]") {
    REQUIRE(execute_alu(AluOp::OR, 0xFF000000, 0x00FF0000) == 0xFFFF0000);
}

TEST_CASE("ALU: AND", "[alu]") {
    REQUIRE(execute_alu(AluOp::AND, 0xFF00FF00, 0x0F0F0F0F) == 0x0F000F00);
}

TEST_CASE("ALU: SLL", "[alu]") {
    REQUIRE(execute_alu(AluOp::SLL, 1, 0) == 1);
    REQUIRE(execute_alu(AluOp::SLL, 1, 4) == 16);
    REQUIRE(execute_alu(AluOp::SLL, 1, 31) == 0x80000000);
    REQUIRE(execute_alu(AluOp::SLL, 1, 32) == 1);  // Only lower 5 bits used
}

TEST_CASE("ALU: SRL", "[alu]") {
    REQUIRE(execute_alu(AluOp::SRL, 0x80000000, 31) == 1);
    REQUIRE(execute_alu(AluOp::SRL, 16, 4) == 1);
    REQUIRE(execute_alu(AluOp::SRL, 0xFFFFFFFF, 1) == 0x7FFFFFFF);
}

TEST_CASE("ALU: SRA", "[alu]") {
    // Arithmetic right shift preserves sign
    REQUIRE(execute_alu(AluOp::SRA, 0x80000000, 1) == 0xC0000000);
    REQUIRE(execute_alu(AluOp::SRA, 0x80000000, 31) == 0xFFFFFFFF);
    REQUIRE(execute_alu(AluOp::SRA, 0x7FFFFFFF, 1) == 0x3FFFFFFF);
}

TEST_CASE("ALU: SLT", "[alu]") {
    REQUIRE(execute_alu(AluOp::SLT, 0, 1) == 1);  // 0 < 1
    REQUIRE(execute_alu(AluOp::SLT, 1, 0) == 0);  // 1 not < 0
    REQUIRE(execute_alu(AluOp::SLT, 0xFFFFFFFF, 0) == 1);  // -1 < 0 (signed)
    REQUIRE(execute_alu(AluOp::SLT, 5, 5) == 0);  // Equal
}

TEST_CASE("ALU: SLTU", "[alu]") {
    REQUIRE(execute_alu(AluOp::SLTU, 0, 1) == 1);
    REQUIRE(execute_alu(AluOp::SLTU, 0xFFFFFFFF, 0) == 0);  // Large unsigned not < 0
    REQUIRE(execute_alu(AluOp::SLTU, 0, 0xFFFFFFFF) == 1);
}

TEST_CASE("ALU: MUL", "[alu]") {
    REQUIRE(execute_mul(MulDivOp::MUL, 6, 7) == 42);
    // -1 * -1 = 1
    REQUIRE(execute_mul(MulDivOp::MUL, 0xFFFFFFFF, 0xFFFFFFFF) == 1);
    // -3 * 5 = -15
    REQUIRE(execute_mul(MulDivOp::MUL, static_cast<uint32_t>(-3), 5) == static_cast<uint32_t>(-15));
}

TEST_CASE("ALU: MULH signed", "[alu]") {
    // High 32 bits of 0x7FFFFFFF * 0x7FFFFFFF
    REQUIRE(execute_mul(MulDivOp::MULH, 0x7FFFFFFF, 0x7FFFFFFF) == 0x3FFFFFFF);
    // -1 * -1 -> upper bits = 0
    REQUIRE(execute_mul(MulDivOp::MULH, 0xFFFFFFFF, 0xFFFFFFFF) == 0);
}

TEST_CASE("ALU: MULHU unsigned", "[alu]") {
    REQUIRE(execute_mul(MulDivOp::MULHU, 0xFFFFFFFF, 0xFFFFFFFF) == 0xFFFFFFFE);
}

TEST_CASE("ALU: DIV signed", "[alu]") {
    REQUIRE(execute_div(MulDivOp::DIV, 20, 6) == 3);
    REQUIRE(execute_div(MulDivOp::DIV, static_cast<uint32_t>(-20), 6) == static_cast<uint32_t>(-3));
}

TEST_CASE("ALU: DIV by zero", "[alu]") {
    REQUIRE(execute_div(MulDivOp::DIV, 42, 0) == 0xFFFFFFFF);   // -1
    REQUIRE(execute_div(MulDivOp::DIVU, 42, 0) == 0xFFFFFFFF);
}

TEST_CASE("ALU: REM by zero", "[alu]") {
    REQUIRE(execute_div(MulDivOp::REM, 42, 0) == 42);   // dividend
    REQUIRE(execute_div(MulDivOp::REMU, 42, 0) == 42);
}

TEST_CASE("ALU: DIV overflow (INT32_MIN / -1)", "[alu]") {
    REQUIRE(execute_div(MulDivOp::DIV, 0x80000000, 0xFFFFFFFF) == 0x80000000);
}

TEST_CASE("ALU: REM overflow (INT32_MIN % -1)", "[alu]") {
    REQUIRE(execute_div(MulDivOp::REM, 0x80000000, 0xFFFFFFFF) == 0);
}

TEST_CASE("ALU: DIVU", "[alu]") {
    REQUIRE(execute_div(MulDivOp::DIVU, 20, 6) == 3);
    REQUIRE(execute_div(MulDivOp::DIVU, 0xFFFFFFFF, 2) == 0x7FFFFFFF);
}

TEST_CASE("ALU: REMU", "[alu]") {
    REQUIRE(execute_div(MulDivOp::REMU, 20, 6) == 2);
}

TEST_CASE("ALU: TMMA tile identity weight passes activation through", "[alu][tensor]") {
    // A = identity, B = arbitrary distinct values -> out[i][j] should equal
    // B[i][j] (sum_k A[i][k]*B[k][j] collapses to the k==i term).
    Tile a = zero_tile();
    for (uint32_t i = 0; i < TENSOR_ARRAY_DIM; ++i) a[i][i] = 1;

    Tile b = zero_tile();
    for (uint32_t k = 0; k < TENSOR_ARRAY_DIM; ++k) {
        for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
            b[k][j] = static_cast<int8_t>((k * 3 + j) % 11 - 5);  // [-5, 5]
        }
    }

    auto out = execute_tmma_tile(a, b);
    for (uint32_t i = 0; i < TENSOR_ARRAY_DIM; ++i) {
        for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
            REQUIRE(out[i][j] == static_cast<int32_t>(b[i][j]));
        }
    }
}

TEST_CASE("ALU: TMMA tile signed values", "[alu][tensor]") {
    // Row 0 of A: [-1, -2, 3, 4, 0, 0, ...]; column 0 of B: [5, 6, 7, 8, 0, ...].
    // out[0][0] = (-1*5) + (-2*6) + (3*7) + (4*8) = -5 - 12 + 21 + 32 = 36.
    Tile a = zero_tile();
    a[0][0] = -1; a[0][1] = -2; a[0][2] = 3; a[0][3] = 4;

    Tile b = zero_tile();
    b[0][0] = 5; b[1][0] = 6; b[2][0] = 7; b[3][0] = 8;

    auto out = execute_tmma_tile(a, b);
    REQUIRE(out[0][0] == 36);
    // Every other output element is 0 (A row i!=0 is all-zero; column j!=0 of
    // B contributes nothing to out[0][0]'s row/column combination either).
    for (uint32_t i = 1; i < TENSOR_ARRAY_DIM; ++i) {
        for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
            REQUIRE(out[i][j] == 0);
        }
    }
}

TEST_CASE("ALU: TMMA tile max magnitude", "[alu][tensor]") {
    // Every element -128: each product is (-128)*(-128) = 16384; 16 terms sum
    // to 16 * 16384 = 262144 per output element.
    Tile a = zero_tile();
    Tile b = zero_tile();
    for (auto& row : a) row.fill(-128);
    for (auto& row : b) row.fill(-128);

    auto out = execute_tmma_tile(a, b);
    for (uint32_t i = 0; i < TENSOR_ARRAY_DIM; ++i) {
        for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
            REQUIRE(out[i][j] == 262144);
        }
    }
}

TEST_CASE("ALU: Branch BEQ", "[alu]") {
    REQUIRE(evaluate_branch(BranchOp::BEQ, 5, 5) == true);
    REQUIRE(evaluate_branch(BranchOp::BEQ, 5, 6) == false);
}

TEST_CASE("ALU: Branch BNE", "[alu]") {
    REQUIRE(evaluate_branch(BranchOp::BNE, 5, 6) == true);
    REQUIRE(evaluate_branch(BranchOp::BNE, 5, 5) == false);
}

TEST_CASE("ALU: Branch BLT signed", "[alu]") {
    REQUIRE(evaluate_branch(BranchOp::BLT, 0xFFFFFFFF, 0) == true);  // -1 < 0
    REQUIRE(evaluate_branch(BranchOp::BLT, 0, 0xFFFFFFFF) == false);
}

TEST_CASE("ALU: Branch BGE signed", "[alu]") {
    REQUIRE(evaluate_branch(BranchOp::BGE, 5, 5) == true);
    REQUIRE(evaluate_branch(BranchOp::BGE, 6, 5) == true);
    REQUIRE(evaluate_branch(BranchOp::BGE, 4, 5) == false);
}

TEST_CASE("ALU: Branch BLTU unsigned", "[alu]") {
    REQUIRE(evaluate_branch(BranchOp::BLTU, 0, 0xFFFFFFFF) == true);
    REQUIRE(evaluate_branch(BranchOp::BLTU, 0xFFFFFFFF, 0) == false);
}

TEST_CASE("ALU: Branch BGEU unsigned", "[alu]") {
    REQUIRE(evaluate_branch(BranchOp::BGEU, 0xFFFFFFFF, 0) == true);
    REQUIRE(evaluate_branch(BranchOp::BGEU, 5, 5) == true);
}
