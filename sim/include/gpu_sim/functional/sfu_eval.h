#pragma once

#include "gpu_sim/functional/memory.h"
#include <cstdint>

namespace gpu_sim {

// Bit-exact piecewise-linear SFU evaluator (spec sec 2.3): reproduces the golden model
// in tools/sfu_tablegen.py in integer arithmetic. `table` supplies the segment table
// (read()) and the descriptors (descriptor()); `func_id` selects the descriptor and
// `rs1_val` is the raw operand, interpreted per its PRE mode. Returns the word written
// to rd.
uint32_t sfu_evaluate(const LookupTable& table, uint8_t func_id,
                      uint32_t rs1_val);

}  // namespace gpu_sim
