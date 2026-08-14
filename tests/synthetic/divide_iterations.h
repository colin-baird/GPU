#ifndef GPU_SIM_TESTS_SYNTHETIC_DIVIDE_ITERATIONS_H
#define GPU_SIM_TESTS_SYNTHETIC_DIVIDE_ITERATIONS_H

// Operand-faithful replica of DivideUnit::compute_iterations (the timing-model
// source of truth in sim/src/timing/divide_unit.cpp) for the single-lane
// scalar case used by synthetic divide benchmarks. DIVIDE is variable-latency
// per spec §4.6: a warp's iteration count is
//   clamp(max over 32 lanes of iters(lane), 1, 32)
// and its COMPUTE OCCUPANCY is that count plus the cursor-init cycle that
// precedes the iterations (k + 1). The single-slot divide unit serves one
// divide at a time, so a run's div_stats.busy_cycles equals the SUM of every
// issued divide's occupancy — NOT instructions × 32.
//
// The early-out models a standard sequential FSM divider that skips the
// dividend's leading zeros: iters = msb(|dividend|)+1, DIVISOR-INDEPENDENT.
// Benchmarks whose lanes all share the same immediate-initialized operands
// (no divergence) can use this scalar helper directly with the common dividend.

#include <algorithm>
#include <cstdint>

namespace gpu_sim_bench {

// Spec §4.6 worst-case clamp (and the maximum significant-bit count of a 32-bit
// dividend). Must track kDivideLatency in
// sim/include/gpu_sim/timing/execution_unit.h (the divide unit's source of
// truth); kept as a literal here because the benchmark binaries do not link the
// timing-internals header.
inline constexpr uint32_t kMaxDivideIterations = 32;

// 0-based index of the most-significant set bit. msb(0) returns 0 (a zero
// dividend is handled as 1 iteration by the caller).
inline uint32_t divide_msb_index(uint64_t x) {
    if (x == 0) return 0;
    uint32_t idx = 0;
    while (x > 1) {
        x >>= 1;
        ++idx;
    }
    return idx;
}

// Leading-zero-skip iteration count for one lane, mirroring compute_iterations:
//   iters = msb(|dividend|) + 1   (number of significant dividend bits)
//   dividend == 0 -> 1
// Divisor-independent (a standard FSM divider's early-out skips the dividend's
// leading zeros and does not inspect the divisor; div-by-zero is not special-
// cased here — the architectural result is a functional-model concern).
// `is_signed` selects DIV/REM (dividend magnitude) vs DIVU/REMU (raw value).
inline uint32_t divide_iterations(int64_t dividend, bool is_signed) {
    uint64_t dividend_mag;
    if (is_signed) {
        dividend_mag = dividend < 0 ? static_cast<uint64_t>(-dividend)
                                    : static_cast<uint64_t>(dividend);
    } else {
        dividend_mag = static_cast<uint64_t>(dividend);
    }
    const uint32_t iters =
        dividend_mag == 0 ? 1u : divide_msb_index(dividend_mag) + 1u;
    return std::clamp(iters, 1u, kMaxDivideIterations);
}

// Compute OCCUPANCY for one divide — what div_stats.busy_cycles accumulates:
// the iteration count plus the cursor-init cycle between the dispatch face
// and the iterations (spec §4.6; DivideUnit::accept charges k + 1).
inline uint32_t divide_compute_occupancy(int64_t dividend, bool is_signed) {
    return divide_iterations(dividend, is_signed) + 1u;
}

}  // namespace gpu_sim_bench

#endif  // GPU_SIM_TESTS_SYNTHETIC_DIVIDE_ITERATIONS_H
