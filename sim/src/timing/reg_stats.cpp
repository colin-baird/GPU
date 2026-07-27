#include "gpu_sim/timing/reg_stats.h"

#ifdef GPU_SIM_REG_STATS

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cxxabi.h>
#include <map>
#include <string>
#include <vector>

namespace gpu_sim::reg_stats {

namespace {

// Deliberately leaked. dump() runs from an atexit() handler registered on the
// first entry_for() call, i.e. BEFORE this table would otherwise be
// constructed — so a function-local static would be destroyed first and dump()
// would walk a dead tree. A never-destroyed heap map is the standard fix for
// exit-time reporting.
std::map<std::string, TypeStats>& table() {
    static auto* t = new std::map<std::string, TypeStats>();
    return *t;
}

std::string demangle(const char* mangled) {
    int status = 0;
    char* out = abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
    std::string result = (status == 0 && out != nullptr) ? out : mangled;
    std::free(out);
    return result;
}

// Rotating buffers: several pct() results are live at once inside one
// fprintf argument list, so a single static buffer would make every column
// print the last-evaluated value.
const char* pct(double v) {
    static char bufs[8][16];
    static int slot = 0;
    slot = (slot + 1) % 8;
    std::snprintf(bufs[slot], sizeof(bufs[slot]), "%5.1f%%", v);
    return bufs[slot];
}

double ratio_pct(std::uint64_t num, std::uint64_t den) {
    return den ? 100.0 * static_cast<double>(num) / static_cast<double>(den) : 0.0;
}

} // namespace

TypeStats& entry_for(const char* mangled_type_name) {
    static bool registered = [] { std::atexit(&dump); return true; }();
    (void)registered;
    auto& t = table();
    const std::string name = demangle(mangled_type_name);
    auto it = t.find(name);
    if (it == t.end()) {
        it = t.emplace(name, TypeStats{}).first;
        // The key string outlives the entry (std::map nodes are stable).
        it->second.type_name = it->first.c_str();
    }
    return it->second;
}

void dump() {
    std::vector<const TypeStats*> rows;
    for (const auto& [name, s] : table()) rows.push_back(&s);
    if (rows.empty()) return;
    std::sort(rows.begin(), rows.end(),
              [](const TypeStats* a, const TypeStats* b) {
                  return a->bytes_moved > b->bytes_moved;
              });

    std::uint64_t tot_bytes = 0, tot_armed_bytes = 0;
    std::uint64_t tot_calls = 0, tot_armed_calls = 0;
    for (const auto* s : rows) {
        tot_bytes += s->bytes_moved;
        tot_armed_bytes += s->bytes_moved_armed;
        tot_calls += s->seeds + s->commits;
        tot_armed_calls += s->seeds_armed + s->commits_armed;
    }

    std::fprintf(stderr, "\n=== Reg<T> double-buffer copy census ===\n");
    std::fprintf(stderr,
                 "%-52s %5s %14s %7s %14s %7s %8s\n",
                 "Reg<T>", "inst", "copies", "armed", "MB moved", "armed", "spur");
    for (const auto* s : rows) {
        const std::uint64_t calls = s->seeds + s->commits;
        const std::uint64_t armed = s->seeds_armed + s->commits_armed;
        if (calls == 0) continue;
        std::string name = s->type_name;
        if (name.size() > 52) name = name.substr(0, 49) + "...";
        std::fprintf(stderr, "%-52s %5llu %14llu %7s %14.1f %7s %8s\n",
                     name.c_str(),
                     static_cast<unsigned long long>(s->instances),
                     static_cast<unsigned long long>(calls),
                     pct(ratio_pct(armed, calls)),
                     static_cast<double>(s->bytes_moved) / (1024.0 * 1024.0),
                     pct(ratio_pct(s->bytes_moved_armed, s->bytes_moved)),
                     pct(ratio_pct(s->commits_armed_equal, s->commits_armed)));
    }
    std::fprintf(stderr,
                 "\nTOTAL  copies %llu, armed %s | %.1f MB moved, %s would survive a dirty flag\n",
                 static_cast<unsigned long long>(tot_calls),
                 pct(ratio_pct(tot_armed_calls, tot_calls)),
                 static_cast<double>(tot_bytes) / (1024.0 * 1024.0),
                 pct(ratio_pct(tot_armed_bytes, tot_bytes)));
    std::fprintf(stderr,
                 "  armed  = a caller invoked next_mut()/set_next() since the last seed/commit\n"
                 "  spur   = armed commits whose staged value compared EQUAL to the committed one\n"
                 "           (call-site cleanup headroom, not recoverable in Reg<T>)\n\n");
}

} // namespace gpu_sim::reg_stats

#endif // GPU_SIM_REG_STATS
