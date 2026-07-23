#pragma once

namespace gpu_sim {

// Runner process exit-code taxonomy (spec §4.8.4 point 7). Distinct codes let
// host automation tell four outcomes apart that all previously collapsed to a
// single `return 1`: a clean completion, a whole-SM panic, a timeout/hang, and
// a load/config error. Defined once here and shared by every runner exit path
// (main.cpp, the perf_sim backend's functional and timing paths).
//
// Value 1 is deliberately left unused: an uncaught-exception `return 1` or a
// crash then stays distinguishable from every deliberate outcome below. `!= 0`
// checks in downstream tooling (bench_compare.py, run_workload_benchmarks.sh,
// matmul_shape_sweep.py) remain valid — any non-zero code is still "failed".
namespace runner_exit {

inline constexpr int CLEAN = 0;         // all warps retired; STATUS.DONE, no panic
inline constexpr int PANIC = 2;         // whole-SM panic (EBREAK / hardware fault); STATUS.PANIC
inline constexpr int TIMEOUT = 3;       // max-cycles exhausted with work remaining, or a hang
inline constexpr int LOAD_CONFIG = 4;   // program-image / config / lookup-table / data load error

} // namespace runner_exit
} // namespace gpu_sim
