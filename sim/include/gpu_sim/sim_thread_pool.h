#pragma once

#include <cstdint>
#include <functional>
#include <memory>

namespace gpu_sim {

// The process's simulation thread pool (SimConfig::sim_threads): the threads
// that tick a multi-SM machine's SMs (MultiSmMachine) and the hbm_f2 DRAM
// engine's pseudo-channels (HbmDramEngine). Those are two phases of one
// machine cycle that run one after the other, so they share one pool and
// its threads never sit idle through the other phase.
//
// `parallel_for` gives each thread, the caller included, a fixed home share
// of a phase's items, so an item runs on the same thread phase after phase
// and its state stays in that core's cache; a thread that finishes its share
// takes items another has not started, so a worker the OS has descheduled
// delays a phase by at most the item it is running. Between phases the
// workers spin; one that waits past a spin budget sleeps until the next
// phase. The pool is never reentered: a `parallel_for` called from inside an
// item, or from another thread while one is running, runs its items inline.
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

    // Run `item(i)` for every i in [0, n) on `threads` threads, the caller's
    // included (capped at host_cpus() as read when the pool was built; the
    // pool is resized to the count first), and return once every item has
    // run. If items throw, the lowest-indexed exception is rethrown once all
    // of them have run. With one thread or one item, more than kMaxItems, or
    // the pool already running, the items run inline in index order (with
    // the same exception rule); a GPU_SIM_REG_STATS build always runs them
    // inline, since its census is one process-wide table.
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
