// ============================================================================
// issue_boundary_capture.h — opt-in ISSUE/WRITEBACK boundary capture for the
// workload benches.
//
// The peer of `tensor_boundary_capture.h` / `memory_boundary_capture.h` /
// `copy_boundary_capture.h` for the issue→operand-collect edge and the
// writeback arbiter's port decisions. The capture itself lives in the timing
// model (`IssueBoundaryTraceWriter`, schema:
// resources/trace_and_perf_counters.md §4.8); this header is only the
// destination hook the benches share, and the rationale for reading the
// destination from the environment rather than a per-bench CLI flag is
// identical to the other three hooks'.
//
// The four captures are independent channels with independent switches: a
// bench run with none of the other three variables set produces byte-identical
// output on those channels to what it produced before this hook existed.
//
// A launch writes to `<prefix>.<n>.trace`, `n` counting launches within the
// process from 0 — the per-launch suffix is required for the same reason as on
// the sibling hooks: each launch gets a fresh `TimingModel` and therefore a
// fresh writer. `GPU_SIM_ISSUE_BOUNDARY_TRACE_LAUNCH=<n>` narrows the capture
// to that one launch index, with numbering unaffected by the selector.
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
inline const char* issue_boundary_capture_prefix() {
    return std::getenv("GPU_SIM_ISSUE_BOUNDARY_TRACE");
}

// Points `options` at this launch's capture file when the environment asks
// for one, and does nothing otherwise. Call it on the `TimingTraceOptions`
// about to be handed to a `TimingModel`, once per launch: the launch counter
// advances only when the capture is enabled, so the numbering is dense.
inline void apply_issue_boundary_capture(TimingTraceOptions& options) {
    const char* prefix = issue_boundary_capture_prefix();
    if (prefix == nullptr || *prefix == '\0') {
        return;
    }
    static uint32_t launch_index = 0;
    const uint32_t index = launch_index++;

    const char* selected = std::getenv("GPU_SIM_ISSUE_BOUNDARY_TRACE_LAUNCH");
    if (selected != nullptr && *selected != '\0' &&
        std::strtoul(selected, nullptr, 10) != index) {
        return;
    }
    options.issue_boundary_path =
        std::string(prefix) + "." + std::to_string(index) + ".trace";
}

} // namespace gpu_sim
