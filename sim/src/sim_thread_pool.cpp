#include "gpu_sim/sim_thread_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace gpu_sim {

namespace {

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
// A worker waits this long for the next phase before it sleeps. The gap
// between phases is the serial remainder of one machine cycle (a few µs to
// tens of µs); a sleeping worker's wake-up costs about as much as the phase
// it would run, so a worker only sleeps across a pause in the run (host work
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

uint32_t host_cpus() {
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        return static_cast<uint32_t>(std::max(1, CPU_COUNT(&set)));
    }
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

// The claim word: the phase's number in the high half and the mask of its
// unclaimed items in the low half, so one compare-and-swap both checks that
// an item is left in the current phase and takes it.
constexpr uint64_t pack_claim(uint32_t phase, uint32_t unclaimed) {
    return (static_cast<uint64_t>(phase) << 32) | unclaimed;
}

// Thread `w` of `t`'s home items among `n`: a contiguous share, so each item
// runs on the same thread phase after phase and its state stays in that
// core's cache.
uint32_t home_mask(uint32_t w, uint32_t t, uint32_t n) {
    const uint32_t lo = w * n / t;
    const uint32_t hi = (w + 1) * n / t;
    const uint64_t bits = (uint64_t{1} << hi) - (uint64_t{1} << lo);
    return static_cast<uint32_t>(bits);
}

struct SimThreadPool::Impl {
    const uint32_t cpus = host_cpus();  // read once: it is a system call
    std::vector<std::thread> workers;
    std::atomic<bool> running{false};  // a parallel_for holds the pool

    // The phase being run. `item` is read only after a successful claim: a
    // claim can succeed only while its phase has an unclaimed item, so the
    // phase is still open and the caller is still waiting on it — a worker
    // that wakes or finishes late can never claim into another phase.
    // `items` and `sharers` only steer which items a thread asks for, so a
    // late worker may read the next phase's values harmlessly.
    const Item* item = nullptr;
    std::atomic<uint32_t> items{0};
    std::atomic<uint32_t> sharers{1};  // threads with a home share this phase
    uint32_t phase = 0;
    // The lowest-indexed exception an item threw this phase.
    std::mutex error_mutex;
    std::exception_ptr error;
    uint32_t error_index = 0;

    // Separate cache lines: waiting workers poll `generation` while the
    // running ones claim and retire.
    alignas(64) std::atomic<uint64_t> generation{0};  // bumped once per phase, to wake workers
    alignas(64) std::atomic<uint64_t> claim{0};       // pack_claim(); no bits = nothing to claim
    alignas(64) std::atomic<uint32_t> items_done{0};
    alignas(64) std::atomic<uint32_t> sleepers{0};
    std::atomic<bool> stop{false};
    std::mutex mutex;
    std::condition_variable wake;

    ~Impl() { resize(0); }

    void run_item(uint32_t i) {
        try {
            (*item)(i);
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error || i < error_index) {
                error = std::current_exception();
                error_index = i;
            }
        }
    }

    void run_mask(uint32_t mask) {
        uint32_t ran = 0;
        for (uint32_t i = 0; mask != 0; ++i, mask >>= 1) {
            if ((mask & 1u) == 0) continue;
            run_item(i);
            ran++;
        }
        items_done.fetch_add(ran, std::memory_order_acq_rel);
    }

    // Thread `w` claims what is left of its home share in one swap, runs
    // it, then takes the lowest unclaimed item of any share until none is
    // left. A thread without a share (more threads than items) sits the
    // phase out.
    void run_claims(uint32_t w) {
        const uint32_t t = sharers.load(std::memory_order_relaxed);
        if (w >= t) return;
        const uint32_t home = home_mask(w, t, items.load(std::memory_order_relaxed));
        uint64_t c = claim.load(std::memory_order_acquire);
        bool home_taken = false;
        for (;;) {
            const uint32_t unclaimed = static_cast<uint32_t>(c);
            if (unclaimed == 0) return;
            uint32_t take = unclaimed & (~unclaimed + 1u);
            if (!home_taken && (unclaimed & home) != 0) take = unclaimed & home;
            if (!claim.compare_exchange_weak(c, c & ~static_cast<uint64_t>(take),
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
                continue;  // `c` holds the word that beat us
            }
            home_taken = true;
            run_mask(take);
            c = claim.load(std::memory_order_acquire);
        }
    }

    // `seen` is the generation the worker was created at, not the one it
    // first reads: a worker the OS has not run yet when the next stop or
    // phase bump lands must still see that bump.
    void worker(uint32_t w, uint64_t seen) {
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
            run_claims(w);
        }
    }

    // Start or stop workers until `n` exist. Only called with the pool held,
    // between phases.
    void resize(uint32_t n) {
        if (workers.size() == n) return;
        if (!workers.empty()) {
            stop.store(true);
            generation.fetch_add(1);
            {
                std::lock_guard<std::mutex> lock(mutex);
                wake.notify_all();
            }
            for (std::thread& t : workers) t.join();
            workers.clear();
            stop.store(false);
        }
        const uint64_t g = generation.load();
        for (uint32_t w = 1; w <= n; ++w) workers.emplace_back([this, w, g] { worker(w, g); });
    }
};

SimThreadPool& SimThreadPool::instance() {
    static SimThreadPool pool;
    return pool;
}

SimThreadPool::SimThreadPool() : impl_(std::make_unique<Impl>()) {}

SimThreadPool::~SimThreadPool() = default;

// Every item, in index order, on the caller's thread; the lowest-indexed
// exception is rethrown once all have run, as on the pooled path.
static void run_inline(uint32_t n, const SimThreadPool::Item& item) {
    std::exception_ptr error;
    for (uint32_t i = 0; i < n; ++i) {
        try {
            item(i);
        } catch (...) {
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
}

void SimThreadPool::parallel_for(uint32_t threads, uint32_t n, const Item& item) {
    Impl& m = *impl_;
#ifdef GPU_SIM_REG_STATS
    // The Reg<T> census bumps one process-wide table from inside every item.
    threads = 1;
#endif
    if (threads <= 1 || n <= 1) {
        run_inline(n, item);
        return;
    }
    const uint32_t t = std::min(threads, m.cpus);
    if (t <= 1 || n > kMaxItems || m.running.exchange(true)) {
        run_inline(n, item);
        return;
    }
    m.resize(t - 1);
    m.item = &item;
    m.items.store(n, std::memory_order_relaxed);
    m.sharers.store(std::min(t, n), std::memory_order_relaxed);
    m.phase++;
    m.error = nullptr;
    m.items_done.store(0, std::memory_order_relaxed);
    const uint32_t all = static_cast<uint32_t>((uint64_t{1} << n) - 1);
    m.claim.store(pack_claim(m.phase, all), std::memory_order_release);
    m.generation.fetch_add(1);
    if (m.sleepers.load() != 0) {
        std::lock_guard<std::mutex> lock(m.mutex);
        m.wake.notify_all();
    }
    m.run_claims(0);
    uint32_t spins = 0;
    while (m.items_done.load(std::memory_order_acquire) != n) spin_wait_step(spins);
    m.item = nullptr;
    std::exception_ptr error = m.error;
    m.error = nullptr;
    m.running.store(false);
    if (error) std::rethrow_exception(error);
}

} // namespace gpu_sim
