#include "gpu_sim/timing/hbm_dram_engine.h"

#include "common.h"
#include "configuration.h"
#include "controller.h"
#include "timing.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace gpu_sim {

namespace {

// The CPUs this process may run on: its affinity mask where the platform
// has one (a container or `taskset` narrows it; hardware_concurrency does
// not see that), else the hardware's thread count.
uint32_t host_cpus() {
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        return std::max(1, CPU_COUNT(&set));
    }
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

// A waiting thread spins this many relax iterations between yields, so a
// descheduled peer gets the core back when the machine is oversubscribed.
constexpr uint32_t kSpinsPerYield = 64;
// A waiting worker reads the clock against its spin budget this often.
constexpr uint32_t kSpinsPerClockCheck = 256;
// A worker waits this long for the next batch before it sleeps. The gap
// between batches is one SM cycle of the rest of the machine (tens of µs at
// six SMs); a sleeping worker's wake-up costs about as much as the batch it
// would run, so a worker only sleeps across a pause in the run (host work
// between launches).
constexpr auto kSpinBudget = std::chrono::microseconds(500);

void spin_wait_step(uint32_t& spins) {
    if (++spins % kSpinsPerYield == 0) {
        std::this_thread::yield();
    } else {
        cpu_relax();
    }
}

} // namespace

struct HbmDramEngine::Impl {
    // One read completion: the batch tick it completed at and its address.
    struct Done {
        uint32_t tick;
        uint64_t addr;
    };
    // A channel's completion buffer on a cache line of its own: buffers of
    // channels run by different threads share no line.
    struct alignas(64) Slot {
        std::vector<Done> done;
    };

    dramsim3::Config config;
    dramsim3::Timing timing;
    std::vector<std::unique_ptr<dramsim3::Controller>> ctrls;
    uint64_t clk = 0;                    // the engine's DRAM clock
    std::vector<Slot> slots;             // per channel, this batch's reads
    std::vector<size_t> cursor;          // per channel, the replay position
    uint32_t batch_ticks = 0;            // the batch being run

    // The worker pool. A batch's channels are claimed a block at a time by
    // whichever thread gets there first, the caller included, so a worker
    // the OS has descheduled delays a batch only by the block it holds. The
    // counters sit on separate cache lines: waiting workers poll
    // `generation` while the running ones claim and retire.
    std::vector<std::thread> workers;
    uint32_t claim_block = 1;             // channels per claim
    alignas(64) std::atomic<uint64_t> generation{0};  // bumped once per batch
    alignas(64) std::atomic<uint32_t> next_channel{0};
    alignas(64) std::atomic<uint32_t> channels_done{0};
    alignas(64) std::atomic<uint32_t> sleepers{0};
    std::atomic<bool> stop{false};
    std::mutex mutex;
    std::condition_variable wake;

    Impl(const std::string& ini_path, const std::string& output_dir, uint32_t threads)
        : config(ini_path, output_dir), timing(config) {
        if (config.IsHMC()) {
            throw std::invalid_argument("HbmDramEngine: an HMC ini is not a JEDEC DRAM system");
        }
        const uint32_t channels = static_cast<uint32_t>(config.channels);
        for (uint32_t c = 0; c < channels; ++c) {
            ctrls.push_back(std::make_unique<dramsim3::Controller>(static_cast<int>(c), config,
                                                                   timing));
        }
        slots.resize(channels);
        cursor.resize(channels);
        next_channel.store(channels);
        const uint32_t n = std::max(1u, std::min({threads, channels, host_cpus()}));
        // Two blocks per thread: few enough claims to keep the counter cold,
        // enough to rebalance around a slow thread.
        claim_block = std::max(1u, channels / (2 * n));
        for (uint32_t w = 1; w < n; ++w) workers.emplace_back([this] { worker(); });
    }

    ~Impl() {
        stop.store(true);
        generation.fetch_add(1);
        {
            std::lock_guard<std::mutex> lock(mutex);
            wake.notify_all();
        }
        for (std::thread& t : workers) t.join();
    }

    // One channel's batch: per tick, the completions ReturnDoneTrans
    // releases at that clock, then the controller's own ClockTick — the
    // order JedecDRAMSystem::ClockTick runs one channel in.
    void run_channel(uint32_t c) {
        std::vector<Done>& d = slots[c].done;
        d.clear();
        dramsim3::Controller& ctrl = *ctrls[c];
        for (uint32_t t = 0; t < batch_ticks; ++t) {
            for (;;) {
                const std::pair<uint64_t, int> r = ctrl.ReturnDoneTrans(clk + t);
                if (r.second < 0) break;
                if (r.second == 0) d.push_back({t, r.first});
            }
            ctrl.ClockTick();
        }
    }

    // Claim and run blocks of channels until the batch has none left. A
    // claim below the channel count always belongs to the current batch: the
    // next one re-opens the counter only after every channel of this one is
    // done, and the claim's acquire orders the batch's parameters before it.
    void run_claims() {
        const uint32_t channels = static_cast<uint32_t>(ctrls.size());
        for (;;) {
            const uint32_t lo = next_channel.fetch_add(claim_block, std::memory_order_acq_rel);
            if (lo >= channels) return;
            const uint32_t hi = std::min(lo + claim_block, channels);
            for (uint32_t c = lo; c < hi; ++c) run_channel(c);
            channels_done.fetch_add(hi - lo, std::memory_order_acq_rel);
        }
    }

    void worker() {
        uint64_t seen = 0;
        for (;;) {
            auto spin_start = std::chrono::steady_clock::now();
            uint32_t spins = 0;
            uint64_t g;
            while ((g = generation.load(std::memory_order_acquire)) == seen) {
                spin_wait_step(spins);
                if (spins % kSpinsPerClockCheck != 0) continue;
                if (std::chrono::steady_clock::now() - spin_start < kSpinBudget) continue;
                std::unique_lock<std::mutex> lock(mutex);
                sleepers.fetch_add(1);
                wake.wait(lock, [&] { return generation.load() != seen; });
                sleepers.fetch_sub(1);
                spin_start = std::chrono::steady_clock::now();
            }
            seen = g;
            if (stop.load()) return;
            run_claims();
        }
    }

    void run_batch(uint32_t ticks) {
        batch_ticks = ticks;
        const uint32_t channels = static_cast<uint32_t>(ctrls.size());
        if (workers.empty()) {
            for (uint32_t c = 0; c < channels; ++c) run_channel(c);
            return;
        }
        channels_done.store(0, std::memory_order_relaxed);
        next_channel.store(0, std::memory_order_release);
        generation.fetch_add(1);
        if (sleepers.load() != 0) {
            std::lock_guard<std::mutex> lock(mutex);
            wake.notify_all();
        }
        run_claims();
        uint32_t spins = 0;
        while (channels_done.load(std::memory_order_acquire) != channels) spin_wait_step(spins);
    }

    // BaseDRAMSystem::PrintEpochStats.
    void print_epoch_stats() {
        if (clk == static_cast<uint64_t>(config.epoch_period)) {
            std::ofstream epoch_out(config.json_epoch_name, std::ofstream::out);
            epoch_out << "[";
        }
        for (auto& ctrl : ctrls) {
            ctrl->PrintEpochStats();
            std::ofstream epoch_out(config.json_epoch_name, std::ofstream::app);
            epoch_out << "," << std::endl;
        }
    }

    uint32_t channel_of(uint64_t addr) const {
        return static_cast<uint32_t>(((addr >> config.shift_bits) >> config.ch_pos) &
                                     config.ch_mask);
    }
};

std::vector<std::string> write_dramsim3_ini(
    const std::string& src, const std::string& dst,
    const std::vector<std::pair<std::string, std::string>>& overrides) {
    std::ifstream in(src);
    if (!in.is_open()) {
        throw std::invalid_argument("cannot open DRAMSim3 ini " + src);
    }
    std::ofstream out(dst);
    if (!out.is_open()) {
        throw std::runtime_error("cannot write DRAMSim3 ini " + dst);
    }
    std::vector<bool> set(overrides.size(), false);
    std::string line;
    while (std::getline(in, line)) {
        const auto first = line.find_first_not_of(" \t");
        bool replaced = false;
        for (size_t i = 0; i < overrides.size() && first != std::string::npos; ++i) {
            const std::string& key = overrides[i].first;
            if (line.compare(first, key.size(), key) != 0) continue;
            const auto after = line.find_first_not_of(" \t", first + key.size());
            if (after == std::string::npos || line[after] != '=') continue;
            out << key << " = " << overrides[i].second << "\n";
            set[i] = true;
            replaced = true;
            break;
        }
        if (!replaced) out << line << "\n";
    }
    std::vector<std::string> missing;
    for (size_t i = 0; i < overrides.size(); ++i) {
        if (!set[i]) missing.push_back(overrides[i].first);
    }
    return missing;
}

HbmDramEngine::HbmDramEngine(const std::string& ini_path, const std::string& output_dir,
                             uint32_t threads)
    : impl_(std::make_unique<Impl>(ini_path, output_dir, threads)) {}

HbmDramEngine::~HbmDramEngine() = default;

bool HbmDramEngine::current_accepts(uint64_t addr, bool is_write) const {
    return impl_->ctrls[impl_->channel_of(addr)]->WillAcceptTransaction(addr, is_write);
}

void HbmDramEngine::add(uint64_t addr, bool is_write) {
    dramsim3::Controller& ctrl = *impl_->ctrls[impl_->channel_of(addr)];
    if (!ctrl.WillAcceptTransaction(addr, is_write)) {
        throw std::logic_error("HbmDramEngine: transaction added to a full channel queue");
    }
    ctrl.AddTransaction(dramsim3::Transaction(addr, is_write));
}

void HbmDramEngine::clock(uint32_t ticks, const ReadCallback& on_read) {
    Impl& m = *impl_;
    const uint64_t period = static_cast<uint64_t>(m.config.epoch_period);
    while (ticks > 0) {
        // A batch ends at an epoch boundary at the latest, where the stats
        // print sees every channel at that tick.
        const uint32_t n =
            static_cast<uint32_t>(std::min<uint64_t>(ticks, period - m.clk % period));
        m.run_batch(n);
        std::fill(m.cursor.begin(), m.cursor.end(), 0);
        for (uint32_t t = 0; t < n; ++t) {
            for (size_t c = 0; c < m.ctrls.size(); ++c) {
                const std::vector<Impl::Done>& d = m.slots[c].done;
                size_t& i = m.cursor[c];
                for (; i < d.size() && d[i].tick == t; ++i) on_read(d[i].addr);
            }
        }
        m.clk += n;
        if (m.clk % period == 0) m.print_epoch_stats();
        ticks -= n;
    }
}

} // namespace gpu_sim
