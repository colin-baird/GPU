#pragma once

#include "gpu_sim/functional/memory.h"
#include <cstdint>

namespace gpu_sim {

// Bit-exact piecewise-linear SFU evaluator (spec sec 2.3). Reproduces the
// golden model in tools/sfu_tablegen.py (Exp2Neg / RecipU32 / RsqrtU32 /
// SigmoidFamily / SinTurns / Log2U32) exactly, in integer arithmetic. `table`
// supplies both the segment BRAM (via read()) and the function descriptors
// (via descriptor()). `func_id` selects the descriptor; `rs1_val` is the raw
// 32-bit operand (interpreted per the descriptor's PRE mode). Returns the
// 32-bit result word written to rd.
uint32_t sfu_evaluate(const LookupTable& table, uint8_t func_id,
                      uint32_t rs1_val);

}  // namespace gpu_sim
