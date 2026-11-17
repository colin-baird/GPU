#include "gpu_sim/timing/mshr.h"

namespace gpu_sim {

MSHRFile::MSHRFile(uint32_t num_entries)
    : num_entries_(num_entries) {
    // Size the vector before anything indexes it; reset() re-sizes it too.
    register_state(&entries_);
    entries_.initialize(std::vector<MSHREntry>(num_entries));
}

int MSHRFile::allocate(const MSHREntry& entry) {
    // The one-call-per-tick rule holds because L1Cache::commit_miss_alloc, the
    // only caller, acts on at most one miss disposition per cycle.
    const auto& current = entries_.current();
    auto& next = entries_.next_mut();
    for (uint32_t i = 0; i < num_entries_; ++i) {
        if (!current[i].valid) {
            next[i] = entry;
            next[i].valid = true;
            return static_cast<int>(i);
        }
    }
    return -1;
}

void MSHRFile::free(uint32_t index) {
    if (index < num_entries_) {
        entries_.next_mut()[index].valid = false;
    }
}

bool MSHRFile::has_free() const {
    const auto& current = entries_.current();
    for (uint32_t i = 0; i < num_entries_; ++i) {
        if (!current[i].valid) return true;
    }
    return false;
}

bool MSHRFile::has_active() const {
    const auto& current = entries_.current();
    for (uint32_t i = 0; i < num_entries_; ++i) {
        if (current[i].valid) return true;
    }
    return false;
}

int MSHRFile::find_chain_tail(uint32_t line_addr) const {
    const auto& current = entries_.current();
    for (uint32_t i = 0; i < num_entries_; ++i) {
        const auto& e = current[i];
        if (!e.valid) continue;
        if (e.cache_line_addr != line_addr) continue;
        if (e.next_in_chain == MSHREntry::INVALID_MSHR) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

void MSHRFile::seed_next() {
    seed_all();
}

void MSHRFile::commit() {
    commit_all();
}

void MSHRFile::reset() {
    // reset_all() empties the vector, so it is re-sized here.
    reset_all();
    entries_.initialize(std::vector<MSHREntry>(num_entries_));
}

} // namespace gpu_sim
