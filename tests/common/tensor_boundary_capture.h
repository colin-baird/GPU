// ============================================================================
// tensor_boundary_capture.h — opt-in TENSOR boundary capture for the workload
// benches.
//
// The capture itself lives in the timing model
// (`TensorBoundaryTraceWriter`, schema: resources/trace_and_perf_counters.md
// §4); this header is only the destination hook the benches share. The
// destination is read from the environment rather than a per-bench CLI flag
// for two reasons:
//
//   * every bench that launches through `run_launch()` is covered by one
//     call site, including the multi-launch GPT-2 chains that thread no
//     `TimingTraceOptions` of their own;
//   * CTest can turn the capture on for a specific test with the
//     `ENVIRONMENT` property, so a capture fixture needs no new arguments and
//     the benchmark command lines the suite already pins stay byte-identical.
//
// A launch writes to `<prefix>.<n>.trace`, `n` counting launches within the
// process from 0. The per-launch suffix is required, not cosmetic: a launch
// gets a fresh `TimingModel` and therefore a fresh writer, so a shared path
// would leave only the last launch's dump behind.
//
// `GPU_SIM_TENSOR_BOUNDARY_TRACE_LAUNCH=<n>` narrows the capture to that one
// launch index. A bench that sweeps a verification matrix runs hundreds of
// launches, and dumping every one costs far more disk than any replay reads;
// the selector keeps a capture fixture's output to the single launch its
// replay consumes. Index numbering is unaffected by the selector, so the
// index a full capture reports is the index to pin.
//
// Header-only, C++17.
// ============================================================================
#pragma once

#include "gpu_sim/timing/timing_trace.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace gpu_sim {

// Capture destination prefix, or nullptr/empty when the capture is off.
inline const char* tensor_boundary_capture_prefix() {
    return std::getenv("GPU_SIM_TENSOR_BOUNDARY_TRACE");
}

// Points `options` at this launch's capture file when the environment asks
// for one, and does nothing otherwise. Call it on the `TimingTraceOptions`
// about to be handed to a `TimingModel`, once per launch: the launch counter
// advances only when the capture is enabled, so the numbering is dense.
inline void apply_tensor_boundary_capture(TimingTraceOptions& options) {
    const char* prefix = tensor_boundary_capture_prefix();
    if (prefix == nullptr || *prefix == '\0') {
        return;
    }
    static uint32_t launch_index = 0;
    const uint32_t index = launch_index++;

    const char* selected = std::getenv("GPU_SIM_TENSOR_BOUNDARY_TRACE_LAUNCH");
    if (selected != nullptr && *selected != '\0' &&
        std::strtoul(selected, nullptr, 10) != index) {
        return;
    }
    options.tensor_boundary_path =
        std::string(prefix) + "." + std::to_string(index) + ".trace";
}

} // namespace gpu_sim
