#ifndef GPU_SIM_TESTS_SYNTHETIC_DIVIDE_ITERATIONS_H
#define GPU_SIM_TESTS_SYNTHETIC_DIVIDE_ITERATIONS_H

// Operand-faithful replica of DivideUnit::compute_iterations (the timing-model
// source of truth in sim/src/timing/divide_unit.cpp) for the single-lane
// scalar case used by synthetic divide benchmarks. DIVIDE is variable-latency
// per spec §4.6: a warp's busy duration is
//   clamp(max over 32 lanes of iters(lane), 1, 32)
// and the single-slot divide unit serves one divide at a time, so a run's
// div_stats.busy_cycles equals the SUM of every issued divide's iteration
// count — NOT instructions × 32.
//
// Benchmarks whose lanes all share the same immediate-initialized operands
// (no divergence) can use this scalar helper directly: the per-warp count is
// just iters(dividend, divisor) for the common operand pair.

#include <algorithm>
#include <cstdint>

namespace gpu_sim_bench {

// Spec §4.6 worst-case clamp / div-by-zero iteration count. Must track
// kDivideLatency in sim/include/gpu_sim/timing/execution_unit.h (the divide
// unit's source of truth); kept as a literal here because the benchmark
// binaries do not link the timing-internals header.
inline constexpr uint32_t kMaxDivideIterations = 32;

// 0-based index of the most-significant set bit. msb(0) is unused by the
// iteration formula (zero operands are special-cased before this is called).
inline uint32_t divide_msb_index(uint64_t x) {
    if (x == 0) return 0;
    uint32_t idx = 0;
    while (x > 1) {
        x >>= 1;
        ++idx;
    }
    return idx;
}

// Signed-magnitude iteration count for one lane, mirroring compute_iterations:
//   divisor == 0           -> kMaxDivideIterations (full 32-bit quotient)
//   dividend == 0          -> 1
//   |dividend| < |divisor| -> 1 (via the max(1, ...))
//   otherwise              -> msb(|dividend|) - msb(|divisor|) + 1
// `is_signed` selects DIV/REM (operand magnitudes) vs DIVU/REMU (raw values).
inline uint32_t divide_iterations(int64_t dividend, int64_t divisor, bool is_signed) {
    uint64_t dividend_mag;
    uint64_t divisor_mag;
    if (is_signed) {
        dividend_mag = dividend < 0 ? static_cast<uint64_t>(-dividend)
                                    : static_cast<uint64_t>(dividend);
        divisor_mag = divisor < 0 ? static_cast<uint64_t>(-divisor)
                                  : static_cast<uint64_t>(divisor);
    } else {
        dividend_mag = static_cast<uint64_t>(dividend);
        divisor_mag = static_cast<uint64_t>(divisor);
    }

    uint32_t iters;
    if (divisor_mag == 0) {
        iters = kMaxDivideIterations;
    } else if (dividend_mag == 0) {
        iters = 1;
    } else {
        const int32_t diff = static_cast<int32_t>(divide_msb_index(dividend_mag)) -
                             static_cast<int32_t>(divide_msb_index(divisor_mag)) + 1;
        iters = diff < 1 ? 1u : static_cast<uint32_t>(diff);
    }
    return std::clamp(iters, 1u, kMaxDivideIterations);
}

}  // namespace gpu_sim_bench

#endif  // GPU_SIM_TESTS_SYNTHETIC_DIVIDE_ITERATIONS_H
