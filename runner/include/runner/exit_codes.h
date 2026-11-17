#pragma once

namespace gpu_sim {

// Runner process exit-code taxonomy (spec §4.8.4 point 7), shared by every runner
// exit path. Value 1 is left unused so an uncaught-exception `return 1` or a crash
// stays distinguishable from every deliberate outcome; downstream `!= 0` checks
// still read any non-zero code as a failure.
namespace runner_exit {

inline constexpr int CLEAN = 0;         // all warps retired; STATUS.DONE, no panic
inline constexpr int PANIC = 2;         // whole-SM panic (EBREAK / hardware fault); STATUS.PANIC
inline constexpr int TIMEOUT = 3;       // max-cycles exhausted with work remaining, or a hang
inline constexpr int LOAD_CONFIG = 4;   // program-image / config / lookup-table / data load error

} // namespace runner_exit
} // namespace gpu_sim
