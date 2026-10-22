#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace gpu_sim {

// Copy the DRAMSim3 ini at `src` to `dst`, replacing the value of every
// `key = value` line whose key `overrides` names. Returns the override keys
// no line set (DRAMSim3 then applies its own default for them). Throws
// std::invalid_argument when `src` cannot be read and std::runtime_error
// when `dst` cannot be written.
std::vector<std::string> write_dramsim3_ini(
    const std::string& src, const std::string& dst,
    const std::vector<std::pair<std::string, std::string>>& overrides);

// The HBM fabric's DRAM engine: the pseudo-channels as DRAMSim3 channel
// controllers, one per pseudo-channel, ticked here rather than through
// `dramsim3::MemorySystem` so the channels can tick on the simulation thread
// pool (SimThreadPool).
//
// The controllers share no mutable state — each owns its queues, bank
// state, refresh counter and stats; the configuration and timing tables
// they read are const — so a DRAM tick is `channels` independent controller
// ticks. `clock()` runs a batch of ticks per channel on the pool and
// then delivers the read completions serially, in the order
// `dramsim3::JedecDRAMSystem::ClockTick` delivers them (tick by tick, each
// tick's completions in channel order, each channel's in its return-queue
// order), so the timing is identical at every thread count. Commands
// (`add`) and acceptance queries arrive between batches, on the caller's
// thread.
class HbmDramEngine {
public:
    using ReadCallback = std::function<void(uint64_t)>;

    // `ini_path` is a DRAMSim3 ini (read once, here); `threads` is the
    // number of threads that tick the channels, the caller's included
    // (SimConfig::effective_sim_threads(); 1 = all on the caller's thread).
    HbmDramEngine(const std::string& ini_path, const std::string& output_dir,
                  uint32_t threads);
    ~HbmDramEngine();
    HbmDramEngine(const HbmDramEngine&) = delete;
    HbmDramEngine& operator=(const HbmDramEngine&) = delete;

    // The addressed channel's transaction queue has room for the command.
    bool current_accepts(uint64_t addr, bool is_write) const;
    // Enqueue one transaction on its channel (current_accepts must hold).
    void add(uint64_t addr, bool is_write);
    // Run `ticks` DRAM clocks, handing every read that completes during
    // them to `on_read`.
    void clock(uint32_t ticks, const ReadCallback& on_read);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;  // timing-naming-allow: the DRAMSim3 controllers and their completion buffers
};

} // namespace gpu_sim
