#pragma once

#include "gpu_sim/types.h"
#include <array>
#include <cstdint>

namespace gpu_sim {

// Pure functions: given inputs, produce outputs. No state.
uint32_t execute_alu(AluOp op, uint32_t a, uint32_t b);
uint32_t execute_mul(MulDivOp op, uint32_t a, uint32_t b);
uint32_t execute_div(MulDivOp op, uint32_t a, uint32_t b);

// TMMA reference math (spec sec 2.2): one 16x16x16 tile matmul of the row-major INT8
// activation tile a[i][k] and weight tile b[k][j]. Returns the raw product tile; the
// caller accumulates it into TMEM with FunctionalTensorMemory::accumulate_half().
// Per-element sums wrap on INT32 overflow.
std::array<std::array<int32_t, TENSOR_ARRAY_DIM>, TENSOR_ARRAY_DIM> execute_tmma_tile(
    const std::array<std::array<int8_t, TENSOR_ARRAY_DIM>, TENSOR_ARRAY_DIM>& a,
    const std::array<std::array<int8_t, TENSOR_ARRAY_DIM>, TENSOR_ARRAY_DIM>& b);

// Branch evaluation: returns true if branch is taken
bool evaluate_branch(BranchOp op, uint32_t a, uint32_t b);

} // namespace gpu_sim
