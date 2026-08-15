#ifndef GPU_SIM_TESTS_SYNTHETIC_DIVIDE_ITERATIONS_H
#define GPU_SIM_TESTS_SYNTHETIC_DIVIDE_ITERATIONS_H

// Operand-faithful replica of DivideUnit::compute_cycles (the timing-model
// source of truth in sim/src/timing/divide_unit.cpp) for the uniform-warp
// case used by synthetic divide benchmarks. DIVIDE is variable-latency per
// spec §4.6 on a NARROW datapath: the warp's 32 lanes drain through
// kNumDivideLanes iterative lanes in kDivideLaneGroups sequential
// lane-groups, and the per-warp compute count is
//   K = sum over ACTIVE groups of (k_g + 2)
// where k_g = clamp(max over the group's active lanes of iters(lane), 1, 32)
// and the +2 is the group's INIT and FIXUP cycles. The COMPUTE OCCUPANCY is
// K plus the accept/face and operand-SELECT cycles (K + 2). The single-slot
// divide unit serves
// one divide at a time, so a run's div_stats.busy_cycles equals the SUM of
// every issued divide's occupancy.
//
// The per-lane early-out models a standard sequential FSM divider that skips
// the dividend's leading zeros: iters = msb(|dividend|)+1,
// DIVISOR-INDEPENDENT. Benchmarks whose lanes all share the same
// immediate-initialized operands (no divergence) have every group active at
// the same k_g, so K = kDivideLaneGroups * (iters + 2) and the scalar
// helpers below apply directly with the common dividend.

#include <algorithm>
#include <cstdint>

namespace gpu_sim_bench {

// Spec §4.6 per-group worst-case clamp (and the maximum significant-bit count
// of a 32-bit dividend). Must track kDivideLatency in
// sim/include/gpu_sim/timing/execution_unit.h (the divide unit's source of
// truth); kept as a literal here because the benchmark binaries do not link
// the timing-internals header.
inline constexpr uint32_t kMaxDivideIterations = 32;
// Divide datapath lane count and lane-group count (spec §4.6). Must track
// kNumDivideLanes / kDivideLaneGroups in
// sim/include/gpu_sim/timing/execution_unit.h.
inline constexpr uint32_t kNumDivideLanes = 4;
inline constexpr uint32_t kDivideLaneGroups = 32 / kNumDivideLanes;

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

// Leading-zero-skip iteration count for one lane, mirroring compute_cycles:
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

// Per-warp compute count K for a UNIFORM fully-active warp (all 32 lanes
// share the dividend): every lane-group is active at the same per-group
// iteration count, each paying its INIT and FIXUP cycles (spec §4.6).
inline uint32_t divide_warp_cycles(int64_t dividend, bool is_signed) {
    return kDivideLaneGroups * (divide_iterations(dividend, is_signed) + 2u);
}

// Compute OCCUPANCY for one uniform fully-active divide — what
// div_stats.busy_cycles accumulates: the per-warp compute count K plus the
// accept/face and operand-SELECT cycles (spec §4.6; DivideUnit::accept
// charges K + 2).
inline uint32_t divide_compute_occupancy(int64_t dividend, bool is_signed) {
    return divide_warp_cycles(dividend, is_signed) + 2u;
}

}  // namespace gpu_sim_bench

#endif  // GPU_SIM_TESTS_SYNTHETIC_DIVIDE_ITERATIONS_H
