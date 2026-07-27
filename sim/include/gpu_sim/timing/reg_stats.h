#pragma once

// Measurement-only instrumentation for the Reg<T> double-buffer copies.
//
// Compiled in ONLY under -DGPU_SIM_REG_STATS (CMake option GPU_SIM_REG_STATS,
// default OFF); with the option off this header declares nothing that the
// simulator references and Reg<T> is byte-for-byte the shipping type. It
// answers one question: of the two whole-value copies every Reg<T> performs
// per simulated cycle (seed's next_ = current_, commit's current_ = next_),
// what fraction are copies of a value nobody staged a write to — i.e. what a
// dirty-flag Reg<T> would skip.
//
// Three counts per Reg<T> instantiation:
//   - seeds / commits, and how many of each were "armed" (some caller had
//     invoked next_mut() or set_next() since the last seed/commit). Armed is
//     exactly the set a dirty flag could NOT skip.
//   - spurious arms: armed commits where next_ compared equal to current_
//     anyway — a caller took next_mut() and wrote nothing that mattered.
//     These are the call-site cleanups (a mutable scan that should be a const
//     one), not something the base class can recover.
// Plus the bytes each copy moves, so the table ranks by actual memory traffic
// rather than by call count.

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
    std::uint64_t bytes_moved = 0;          // seed + commit copies, as shipped
    std::uint64_t bytes_moved_armed = 0;    // what a dirty flag would still move
};

// One entry per Reg<T> instantiation, keyed by demangled type name. Returned
// by reference and cached in the Reg instance, so the map lookup happens once
// per object rather than once per cycle.
TypeStats& entry_for(const char* mangled_type_name);

// Prints the table to stderr. Registered with atexit() on first use.
void dump();

} // namespace gpu_sim::reg_stats

#endif // GPU_SIM_REG_STATS
