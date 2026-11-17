#pragma once

#include <cstdint>
#include <functional>
#include <memory>

namespace gpu_sim {

// The process's simulation thread pool (SimConfig::sim_threads), shared by
// the two phases of a machine cycle that run in parallel: MultiSmMachine's SM
// ticks and HbmDramEngine's pseudo-channel ticks. Each thread, the caller
// included, has a fixed home share of a phase's items, so an item stays on one
// core's cache; a thread that finishes its share takes items no one has
// started. Between phases workers spin, then sleep past a spin budget. The
// pool is never reentered: a nested or concurrent parallel_for runs inline.
class SimThreadPool {
public:
    using Item = std::function<void(uint32_t)>;
    // The most items one phase spreads across threads (one bit each in the
    // claim word); a phase with more runs inline.
    static constexpr uint32_t kMaxItems = 32;

    // The process-wide pool. It starts with no workers.
    static SimThreadPool& instance();

    ~SimThreadPool();
    SimThreadPool(const SimThreadPool&) = delete;
    SimThreadPool& operator=(const SimThreadPool&) = delete;

    // Runs `item(i)` for every i in [0, n) on `threads` threads, the caller's
    // included, capped at host_cpus(); returns once all have run, rethrowing
    // the lowest-indexed exception. Runs inline in index order with one thread
    // or item, more than kMaxItems, the pool already running, or under
    // GPU_SIM_REG_STATS (its census is one process-wide table).
    void parallel_for(uint32_t threads, uint32_t n, const Item& item);

private:
    SimThreadPool();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The CPUs this process may run on: its affinity mask where the platform has
// one (a container or `taskset` narrows it, which hardware_concurrency does
// not see), else the hardware's thread count.
uint32_t host_cpus();

} // namespace gpu_sim
