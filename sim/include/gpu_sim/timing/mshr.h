#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/trace_event.h"
#include "gpu_sim/timing/reg.h"
#include <array>
#include <cstdint>
#include <vector>

namespace gpu_sim {

struct MSHREntry {
    static constexpr uint32_t INVALID_MSHR = 0xFFFFFFFFu;

    bool valid = false;
    uint32_t cache_line_addr = 0;
    bool is_store = false;
    uint32_t warp_id = 0;
    // The gather-buffer entry this load's line request tagged: the drain's only
    // routing key (§5.2.1).
    uint32_t gather_entry = 0;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    uint64_t issue_cycle = 0;
    std::array<uint32_t, WARP_SIZE> mem_addresses{};
    std::array<uint32_t, WARP_SIZE> store_data{};
    std::array<uint8_t, WARP_SIZE> mem_size{};
    // Lane values from the functional model, written to the gather buffer at drain.
    std::array<uint32_t, WARP_SIZE> results{};
    // Load only: the lanes this entry's drain writes into its gather buffer.
    uint32_t lane_mask = 0;
    // Same-line chain in program order: the next entry for the line, or
    // INVALID_MSHR at the tail. A secondary inherits the primary's external read.
    uint32_t next_in_chain = INVALID_MSHR;
    bool is_secondary = false;
    // Primary only: its line's install has completed, making it drain-eligible.
    bool fill_installed = false;
    // Set at this entry's drain grant, so it is not drained again before its
    // release (presented one cycle later) is visible.
    bool draining = false;
    // The command's LoadCommand::port_beat_cost, charged through
    // L1Cache::resolve_port_beats at this entry's drain (primary or secondary).
    uint8_t port_beat_cost = 0;
};

// The registered MSHR file (spec §5.3.1). Reads see committed entries and writes
// (allocate, free, chain link) land in the staged ones, so a slot freed this cycle
// is reusable, and a freed chain tail invisible, only from the next cycle.
// L1Cache drives seed_next() / commit(). An internal helper, not a pipeline stage
// (INTERNAL_HELPER_CLASSES in tools/lint_timing_naming.py): it derives
// RegisteredStage only for seed_all() / commit_all() / reset_all().
class MSHRFile : public RegisteredStage {
public:
    explicit MSHRFile(uint32_t num_entries);

    // Returns the index of the lowest committed-free entry, or -1 if none. At most
    // one call per tick: two would pick the same slot.
    int allocate(const MSHREntry& entry);

    // Clears the staged valid bit.
    void free(uint32_t index);

    // Committed read, and staged write (e.g. a chain link), by index.
    const MSHREntry& current_at(uint32_t index) const { return entries_.current()[index]; }
    MSHREntry& next_at(uint32_t index) { return entries_.next_mut()[index]; }

    bool has_free() const;
    bool has_active() const;

    // The committed chain tail for `line_addr`, or -1 if no entry holds the line.
    int find_chain_tail(uint32_t line_addr) const;
    uint32_t num_entries() const { return num_entries_; }

    void seed_next();
    void commit();
    void reset();

private:
    uint32_t num_entries_;  // config
    // REGISTERED; the whole vector is one register.
    Reg<std::vector<MSHREntry>> entries_;
};

} // namespace gpu_sim
