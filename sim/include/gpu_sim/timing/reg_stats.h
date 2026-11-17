#pragma once

// Per-type census of Reg<T> seed / commit copies, compiled in only under the
// GPU_SIM_REG_STATS CMake option (default OFF). "Armed" means a caller staged
// via next_mut() or set_next() since the last seed / commit, so the dirty-flag
// skip cannot elide the copy. An armed commit whose next_ equals current_ is a
// spurious arm: a call-site cleanup (a mutable walk that should be const).

#ifdef GPU_SIM_REG_STATS

#include <cstddef>
#include <cstdint>

namespace gpu_sim::reg_stats {

struct TypeStats {
    const char* type_name = "";
    std::uint64_t instances = 0;
    std::uint64_t seeds = 0;
    std::uint64_t seeds_armed = 0;
    std::uint64_t commits = 0;
    std::uint64_t commits_armed = 0;
    std::uint64_t commits_armed_equal = 0;  // armed, but next_ == current_
    std::uint64_t bytes_moved = 0;          // what copy-always seed + commit would move
    std::uint64_t bytes_moved_armed = 0;    // what the dirty-flag skip leaves
};

// One entry per Reg<T> instantiation, keyed by demangled type name; the Reg
// caches the reference, so the lookup runs once per object.
TypeStats& entry_for(const char* mangled_type_name);

// Prints the table to stderr. Registered with atexit() on first use.
void dump();

} // namespace gpu_sim::reg_stats

#endif // GPU_SIM_REG_STATS
