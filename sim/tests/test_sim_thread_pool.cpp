// The simulation thread pool (sim_thread_pool.h): every item of a phase runs
// exactly once on the pool's threads and the call returns only after all of
// them have; the inline cases (one thread, one item, more than kMaxItems, the
// pool already held) run in index order on the caller's thread; the lowest-
// indexed exception wins once every item has run; and a worker that wakes
// or finishes late never runs an item twice or runs one under another
// phase's function — the property a multi-SM run leans on when the machine's
// SM ticks and the DRAM engine's channel ticks alternate every cycle.
//
// Concurrency is proven with items that record which threads ran them and
// with rendezvous items (each waits, with a timeout, until another item is
// running), so a pool that silently ran everything inline fails rather than
// passes. The pool promises no particular spread of items over threads
// within one phase — a late worker may still be running its share, or may
// steer by the previous phase's item count — so the checks that every
// worker took part look across several phases.
//
// A hung pool cannot be recovered from inside the process (a join never
// returns), so a watchdog ends the process with a message instead of
// leaving ctest to time it out.

#include "catch.hpp"
#include "gpu_sim/sim_thread_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace gpu_sim;

namespace {

using Clock = std::chrono::steady_clock;

// The most items one phase spreads over threads (one claim-word bit each).
constexpr uint32_t kMaxItems = SimThreadPool::kMaxItems;

SimThreadPool& pool() { return SimThreadPool::instance(); }

// The thread count the pool actually runs with for a request of `threads`.
uint32_t effective_threads(uint32_t threads) { return std::min(threads, host_cpus()); }

// Per-item run counters for one phase.
struct Counts {
    explicit Counts(uint32_t n) : runs(n) {
        for (auto& r : runs) r.store(0);
    }
    std::vector<std::atomic<uint32_t>> runs;
};

// Every one of `n` items ran exactly once.
void require_exactly_once(const Counts& c, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        CAPTURE(i, n);
        REQUIRE(c.runs[i].load() == 1u);
    }
}

// Rendezvous: an item enters, then waits until `want` items have entered or
// the deadline passes. Records the largest number seen running at once.
struct Rendezvous {
    explicit Rendezvous(uint32_t want_running) : want(want_running) {}
    void enter() {
        const uint32_t now = running.fetch_add(1) + 1;
        uint32_t seen = peak.load();
        while (now > seen && !peak.compare_exchange_weak(seen, now)) {
        }
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        while (peak.load() < want && Clock::now() < deadline) std::this_thread::yield();
        running.fetch_sub(1);
    }
    const uint32_t want;
    std::atomic<uint32_t> running{0};
    std::atomic<uint32_t> peak{0};
};

// Ends the process if it is still running after `kProcessBudget`: a pool
// whose join or phase never returns would otherwise hang the test binary,
// including at exit, where the pool's destructor joins its workers.
constexpr auto kProcessBudget = std::chrono::seconds(240);
const bool watchdog_armed = [] {
    std::thread([] {
        std::this_thread::sleep_for(kProcessBudget);
        std::fprintf(stderr, "test_sim_thread_pool: watchdog: the process is still running after "
                             "%lld s; a parallel_for, resize or the exit-time join is hung\n",
                     static_cast<long long>(kProcessBudget.count()));
        std::fflush(stderr);
        std::_Exit(3);
    }).detach();
    return true;
}();

// Runs `body` on a helper thread and fails (ending the process: the hung
// thread cannot be joined) if it has not returned within `budget`.
template <typename Body>
void within(std::chrono::seconds budget, const char* what, Body body) {
    std::atomic<bool> done{false};
    std::thread helper([&] {
        body();
        done.store(true);
    });
    const auto deadline = Clock::now() + budget;
    while (!done.load() && Clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!done.load()) {
        std::fprintf(stderr, "test_sim_thread_pool: %s did not return within %lld s\n", what,
                     static_cast<long long>(budget.count()));
        std::fflush(stderr);
        std::_Exit(4);
    }
    helper.join();
}

// The distinct threads among `ids`.
size_t distinct(std::vector<std::thread::id> ids) {
    std::sort(ids.begin(), ids.end());
    return static_cast<size_t>(std::unique(ids.begin(), ids.end()) - ids.begin());
}

// A short burst of work whose length varies by (phase, item), so shares
// finish unevenly and threads steal from each other.
uint32_t busy_work(uint32_t phase, uint32_t i) {
    uint32_t x = phase * 2654435761u + i * 40503u + 1u;
    const uint32_t spins = (x >> 7) % 400u;
    for (uint32_t k = 0; k < spins; ++k) x = x * 1664525u + 1013904223u;
    return x;
}

} // namespace

TEST_CASE("SimThreadPool: host_cpus is at least one", "[thread_pool]") {
    CHECK(watchdog_armed);
    CHECK(host_cpus() >= 1u);
}

TEST_CASE("SimThreadPool: every item runs exactly once at 1..12 threads and every pooled item count",
          "[thread_pool]") {
    for (uint32_t threads = 1; threads <= 12; ++threads) {
        for (uint32_t n = 0; n <= kMaxItems; ++n) {
            CAPTURE(threads, n);
            // Counters past n catch an item index the pool should never hand out.
            // Catch2 assertions are not thread-safe: items only count.
            Counts c(kMaxItems + 8);
            pool().parallel_for(threads, n, [&](uint32_t i) {
                c.runs[std::min(i, kMaxItems + 7)].fetch_add(1);
            });
            // Returning means every item has run: no counter may still move.
            require_exactly_once(c, n);
            for (uint32_t i = n; i < kMaxItems + 8; ++i) REQUIRE(c.runs[i].load() == 0u);
        }
    }
}

TEST_CASE("SimThreadPool: the return waits for the slowest item", "[thread_pool]") {
    // A pool that returned once its own share was done would leave items
    // still running when the caller reads their results.
    for (uint32_t threads : {2u, 4u, 8u}) {
        CAPTURE(threads);
        std::vector<uint32_t> out(16, 0);
        pool().parallel_for(threads, 16, [&](uint32_t i) {
            if (i == 15) std::this_thread::sleep_for(std::chrono::milliseconds(30));
            out[i] = i + 1;
        });
        for (uint32_t i = 0; i < 16; ++i) CHECK(out[i] == i + 1);
    }
}

TEST_CASE("SimThreadPool: several threads run one phase's items at once", "[thread_pool]") {
    // The positive control for the inline cases below: at four threads (or
    // the host's count, if smaller) two items are in flight together within
    // one phase, and across a few phases every one of the threads runs items.
    const uint32_t t = effective_threads(4);
    if (t < 2) {
        WARN("host has one CPU: the pool always runs inline");
        return;
    }
    pool().parallel_for(4, 8, [](uint32_t) {});  // the workers exist
    Rendezvous r(2);
    pool().parallel_for(4, t, [&](uint32_t) { r.enter(); });
    CHECK(r.peak.load() >= 2u);

    std::mutex m;
    std::vector<std::thread::id> ids;
    for (int phase = 0; phase < 10; ++phase) {
        pool().parallel_for(4, 2 * t, [&](uint32_t) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            std::lock_guard<std::mutex> lock(m);
            ids.push_back(std::this_thread::get_id());
        });
    }
    CHECK(distinct(ids) == t);
}

TEST_CASE("SimThreadPool: one thread or one item runs inline on the caller's thread",
          "[thread_pool]") {
    const auto caller = std::this_thread::get_id();
    SECTION("one thread, many items: index order, caller's thread") {
        std::vector<uint32_t> order;
        bool all_on_caller = true;
        pool().parallel_for(1, kMaxItems, [&](uint32_t i) {
            order.push_back(i);
            all_on_caller = all_on_caller && std::this_thread::get_id() == caller;
        });
        REQUIRE(order.size() == kMaxItems);
        for (uint32_t i = 0; i < kMaxItems; ++i) CHECK(order[i] == i);
        CHECK(all_on_caller);
    }
    SECTION("zero threads is one thread") {
        std::vector<uint32_t> order;
        bool all_on_caller = true;
        pool().parallel_for(0, 5, [&](uint32_t i) {
            order.push_back(i);
            all_on_caller = all_on_caller && std::this_thread::get_id() == caller;
        });
        REQUIRE(order.size() == 5u);
        for (uint32_t i = 0; i < 5; ++i) CHECK(order[i] == i);
        CHECK(all_on_caller);
    }
    SECTION("many threads, one item: the caller runs it") {
        for (uint32_t threads : {2u, 4u, 12u, 32u}) {
            std::thread::id ran_on;
            uint32_t runs = 0;
            uint32_t index = 99;
            pool().parallel_for(threads, 1, [&](uint32_t i) {
                index = i;
                ran_on = std::this_thread::get_id();
                runs++;
            });
            CHECK(runs == 1u);
            CHECK(index == 0u);
            CHECK(ran_on == caller);
        }
    }
}

TEST_CASE("SimThreadPool: more items than the claim word holds run inline in index order",
          "[thread_pool]") {
    // The claim word holds kMaxItems items; one more must not be dropped or split
    // across a mask that cannot represent it.
    const auto caller = std::this_thread::get_id();
    for (uint32_t n : {kMaxItems + 1, kMaxItems + 2, 2 * kMaxItems, 200u}) {
        for (uint32_t threads : {2u, 4u, 12u}) {
            CAPTURE(n, threads);
            std::vector<uint32_t> order;
            bool all_on_caller = true;
            std::mutex m;  // a pool that did run these concurrently must not crash the check
            pool().parallel_for(threads, n, [&](uint32_t i) {
                std::lock_guard<std::mutex> lock(m);
                order.push_back(i);
                all_on_caller = all_on_caller && std::this_thread::get_id() == caller;
            });
            REQUIRE(order.size() == n);
            for (uint32_t i = 0; i < n; ++i) REQUIRE(order[i] == i);
            CHECK(all_on_caller);
        }
    }
}

TEST_CASE("SimThreadPool: the lowest-indexed exception wins once every item has run",
          "[thread_pool]") {
    for (uint32_t threads : {2u, 4u, 8u, 12u}) {
        CAPTURE(threads);
        Counts c(16);
        std::string what;
        try {
            pool().parallel_for(threads, 16, [&](uint32_t i) {
                c.runs[i].fetch_add(1);
                // The highest-indexed thrower throws first in time; the
                // lowest throws last, after a delay.
                if (i == 3) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    throw std::runtime_error("item 3");
                }
                if (i == 9) throw std::runtime_error("item 9");
                if (i == 15) throw std::logic_error("item 15");
            });
            FAIL("no exception propagated");
        } catch (const std::runtime_error& e) {
            what = e.what();
        }
        CHECK(what == "item 3");
        // Every item ran, the throwers included, and none twice.
        require_exactly_once(c, 16);

        // The pool is usable afterwards, and its next phase carries no
        // stale exception.
        Counts after(16);
        pool().parallel_for(threads, 16, [&](uint32_t i) { after.runs[i].fetch_add(1); });
        require_exactly_once(after, 16);
    }
}

TEST_CASE("SimThreadPool: the inline path runs every item and then rethrows the lowest-indexed exception",
          "[thread_pool]") {
    // The inline and pooled paths keep one contract, so a throwing SM tick
    // leaves the same machine state at one thread as at several: every
    // later item still runs, in index order, and only then does the
    // lowest-indexed exception propagate. An inline loop that let the first
    // throw escape would skip the SMs after the thrower.
    struct Case {
        uint32_t threads;
        uint32_t n;
    };
    // One thread, zero threads, more than kMaxItems at several threads.
    for (const Case k : {Case{1, 8}, Case{0, 8}, Case{4, kMaxItems + 8}, Case{12, 2 * kMaxItems}}) {
        CAPTURE(k.threads, k.n);
        std::vector<uint32_t> order;
        std::string what;
        try {
            pool().parallel_for(k.threads, k.n, [&](uint32_t i) {
                order.push_back(i);
                if (i == 5) throw std::logic_error("item 5");
                if (i == 2) throw std::runtime_error("item 2");
                if (i == k.n - 1) throw std::runtime_error("last item");
            });
            FAIL("no exception propagated");
        } catch (const std::exception& e) {
            what = e.what();
        }
        CHECK(what == "item 2");
        REQUIRE(order.size() == k.n);
        for (uint32_t i = 0; i < k.n; ++i) CHECK(order[i] == i);
    }
    SECTION("one item that throws") {
        uint32_t runs = 0;
        CHECK_THROWS_WITH(pool().parallel_for(4, 1,
                                              [&](uint32_t) {
                                                  runs++;
                                                  throw std::runtime_error("only");
                                              }),
                          "only");
        CHECK(runs == 1u);
    }
    SECTION("a nested call, inline because the pool is held") {
        // Each outer item runs an inner phase whose items 1 and 3 throw; the
        // inner call runs all six, then rethrows item 1's, inside the outer
        // item — which catches it, so the outer phase completes normally.
        const uint32_t outer = 4;
        std::vector<std::vector<uint32_t>> inner(outer);
        std::vector<std::string> caught(outer);
        Counts outer_runs(outer);
        pool().parallel_for(4, outer, [&](uint32_t o) {
            outer_runs.runs[o].fetch_add(1);
            try {
                pool().parallel_for(4, 6, [&](uint32_t i) {
                    inner[o].push_back(i);
                    if (i == 3) throw std::runtime_error("inner 3");
                    if (i == 1) throw std::runtime_error("inner 1");
                });
            } catch (const std::exception& e) {
                caught[o] = e.what();
            }
        });
        require_exactly_once(outer_runs, outer);
        for (uint32_t o = 0; o < outer; ++o) {
            CAPTURE(o);
            CHECK(caught[o] == "inner 1");
            REQUIRE(inner[o].size() == 6u);
            for (uint32_t i = 0; i < 6; ++i) CHECK(inner[o][i] == i);
        }
    }
    // The pool still runs a threaded phase after an inline throw.
    Counts c(kMaxItems);
    pool().parallel_for(4, kMaxItems, [&](uint32_t i) { c.runs[i].fetch_add(1); });
    require_exactly_once(c, kMaxItems);
}

TEST_CASE("SimThreadPool: a nested parallel_for from inside an item runs inline",
          "[thread_pool]") {
    // The machine's SM ticks run on the pool; anything an SM tick reaches
    // that also uses the pool (a lone SM's DRAM engine) must not wait on
    // workers that are all busy running the outer phase.
    const uint32_t outer = 6;
    std::vector<std::vector<uint32_t>> inner_order(outer);
    std::vector<uint8_t> inner_on_outer_thread(outer, 0);
    Counts outer_runs(outer);
    pool().parallel_for(4, outer, [&](uint32_t o) {
        outer_runs.runs[o].fetch_add(1);
        const auto me = std::this_thread::get_id();
        bool same = true;
        pool().parallel_for(4, 8, [&](uint32_t i) {
            inner_order[o].push_back(i);
            same = same && std::this_thread::get_id() == me;
        });
        inner_on_outer_thread[o] = same ? 1 : 0;
    });
    require_exactly_once(outer_runs, outer);
    for (uint32_t o = 0; o < outer; ++o) {
        CAPTURE(o);
        REQUIRE(inner_order[o].size() == 8u);
        for (uint32_t i = 0; i < 8; ++i) CHECK(inner_order[o][i] == i);
        CHECK(inner_on_outer_thread[o] == 1);
    }
}

TEST_CASE("SimThreadPool: concurrent calls from two host threads both run every item once",
          "[thread_pool]") {
    // Two simulations driven from two host threads share the one pool: the
    // one that finds it held runs inline, and neither sees the other's items.
    constexpr uint32_t kRounds = 2000;
    std::atomic<uint32_t> errors{0};
    auto driver = [&](uint32_t seed) {
        for (uint32_t r = 0; r < kRounds; ++r) {
            const uint32_t n = 2 + (r * 7 + seed) % (kMaxItems - 1);  // 2..kMaxItems
            const uint32_t threads = 2 + (r + seed) % 6;
            // A run of the other driver's item, or of an item index past
            // this call's n, lands in a counter this driver checks.
            Counts c(kMaxItems + 1);
            pool().parallel_for(threads, n, [&](uint32_t i) {
                c.runs[std::min(i, kMaxItems)].fetch_add(1);
                (void)busy_work(r, i);
            });
            for (uint32_t i = 0; i <= kMaxItems; ++i) {
                if (c.runs[i].load() != (i < n ? 1u : 0u)) errors.fetch_add(1);
            }
        }
    };
    std::thread a(driver, 1);
    std::thread b(driver, 2);
    a.join();
    b.join();
    CHECK(errors.load() == 0u);
}

TEST_CASE("SimThreadPool: resizing up and down between calls keeps every item once",
          "[thread_pool]") {
    const uint32_t sequence[] = {2, 12, 3, 8, 1, 6, 2, 32, 4, 2, 12, 5};
    for (uint32_t threads : sequence) {
        for (uint32_t rep = 0; rep < 3; ++rep) {
            CAPTURE(threads, rep);
            Counts c(kMaxItems);
            pool().parallel_for(threads, kMaxItems, [&](uint32_t i) {
                c.runs[i].fetch_add(1);
                (void)busy_work(threads, i);
            });
            require_exactly_once(c, kMaxItems);
        }
    }
    // After shrinking to two threads, growing to four again yields four
    // threads that run items: the grown pool really has its workers.
    pool().parallel_for(2, 8, [](uint32_t) {});
    const uint32_t t = effective_threads(4);
    std::mutex m;
    std::vector<std::thread::id> ids;
    for (int phase = 0; phase < 10; ++phase) {
        pool().parallel_for(4, 2 * t, [&](uint32_t) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            std::lock_guard<std::mutex> lock(m);
            ids.push_back(std::this_thread::get_id());
        });
    }
    CHECK(distinct(ids) == t);
}

TEST_CASE("SimThreadPool: a resize straight after the pool grows does not deadlock",
          "[thread_pool][resize]") {
    // A resize stops the current workers (stop flag, generation bump) and
    // joins them. A worker created by the previous resize may not have been
    // scheduled yet — the caller can run a whole phase of short items by
    // itself, stealing the new worker's share — so the stop must reach a
    // worker that first runs after the bump; one that took the bumped
    // generation as its starting point would wait for a phase that never
    // comes and the join would never return.
    within(std::chrono::seconds(60), "alternating 2- and 3-thread phases", [] {
        for (int i = 0; i < 500; ++i) {
            pool().parallel_for(2, 2, [](uint32_t) {});
            pool().parallel_for(3, 2, [](uint32_t) {});
        }
    });
    within(std::chrono::seconds(60), "phases resizing 2 -> 12 -> 5 -> 8 -> 2", [] {
        const uint32_t seq[] = {2, 12, 5, 8, 2};
        for (int i = 0; i < 100; ++i) {
            for (uint32_t t : seq) pool().parallel_for(t, kMaxItems, [](uint32_t) {});
        }
    });
    SUCCEED("every resize returned");
}

TEST_CASE("SimThreadPool: workers that slept past the spin budget rejoin", "[thread_pool]") {
    const uint32_t t = effective_threads(4);
    if (t < 2) {
        WARN("host has one CPU: the pool always runs inline");
        return;
    }
    pool().parallel_for(4, 8, [](uint32_t) {});  // the workers exist and are waiting
    std::mutex m;
    std::vector<std::thread::id> ids;
    for (uint32_t round = 0; round < 6; ++round) {
        CAPTURE(round);
        // Far past the 500 us spin budget: every worker is asleep.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        Rendezvous r(2);
        Counts c(2 * t);
        pool().parallel_for(4, 2 * t, [&](uint32_t i) {
            c.runs[i].fetch_add(1);
            {
                std::lock_guard<std::mutex> lock(m);
                ids.push_back(std::this_thread::get_id());
            }
            r.enter();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        });
        require_exactly_once(c, 2 * t);
        // A worker woke into this phase while the caller was still in it.
        CHECK(r.peak.load() >= 2u);
        // And a plain phase straight after a sleep.
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        Counts d(kMaxItems);
        pool().parallel_for(4, kMaxItems, [&](uint32_t i) { d.runs[i].fetch_add(1); });
        require_exactly_once(d, kMaxItems);
    }
    // Every worker rejoined at some point after sleeping.
    CHECK(distinct(ids) == t);
}

TEST_CASE("SimThreadPool: alternating phases never run an item twice or under a stale phase",
          "[thread_pool][stress]") {
    // The machine and the DRAM engine alternate every cycle (6 SMs, then up
    // to 32 channels). A worker that finished its last item of phase p late,
    // or woke late, must not claim an item of phase p + 1 with phase p's
    // function, nor re-run one of phase p's items once p + 1 has opened.
    //
    // Each phase's function is distinct (it captures its own phase number)
    // and kept alive for a few phases after it returns, so a stale run is
    // counted rather than crashing. Each phase has its own counter row; a
    // row is checked when its phase returns and again two phases later, so
    // a late re-run of a closed phase's item is seen.
    constexpr uint32_t kPhases = 40000;
    constexpr uint32_t kRing = 4;
    std::vector<std::unique_ptr<Counts>> rows(kRing);
    std::vector<uint32_t> row_n(kRing, 0);
    std::vector<std::unique_ptr<SimThreadPool::Item>> fns(kRing);
    std::atomic<uint32_t> open_phase{0};
    std::atomic<uint32_t> stale_runs{0};
    std::atomic<uint64_t> sink{0};
    const uint32_t thread_choices[] = {4, 4, 4, 8, 12, 2};

    auto check_row = [&](uint32_t p) {
        const uint32_t slot = p % kRing;
        const uint32_t n = row_n[slot];
        for (uint32_t i = 0; i < kMaxItems; ++i) {
            const uint32_t want = i < n ? 1u : 0u;
            if (rows[slot]->runs[i].load() != want) {
                CAPTURE(p, i, n, rows[slot]->runs[i].load());
                FAIL("an item ran other than exactly once in its own phase");
            }
        }
    };

    for (uint32_t p = 1; p <= kPhases; ++p) {
        uint32_t n;
        switch (p % 4) {
        case 0: n = 6; break;
        case 1: n = kMaxItems; break;
        case 2: n = 2 + (p * 37u) % (kMaxItems - 1); break;  // 2..kMaxItems
        default: n = kMaxItems; break;
        }
        // Change the thread count rarely: a resize joins every worker, so
        // the late-worker windows live between resizes.
        const uint32_t threads = thread_choices[(p / 5000) % 6];
        const uint32_t slot = p % kRing;
        rows[slot] = std::make_unique<Counts>(kMaxItems);
        row_n[slot] = n;
        Counts* row = rows[slot].get();
        fns[slot] = std::make_unique<SimThreadPool::Item>([&, p, row](uint32_t i) {
            if (open_phase.load(std::memory_order_acquire) != p) stale_runs.fetch_add(1);
            if (i >= kMaxItems) {
                stale_runs.fetch_add(1);
                return;
            }
            row->runs[i].fetch_add(1);
            // Item 0 of every other phase is slow, so its thread is the one
            // still finishing while the others go back to waiting.
            if (i == 0 && (p & 1u) != 0) {
                sink.fetch_add(busy_work(p, i) + busy_work(p + 1, i) + busy_work(p + 2, i));
            } else {
                sink.fetch_add(busy_work(p, i));
            }
        });
        open_phase.store(p, std::memory_order_release);
        pool().parallel_for(threads, n, *fns[slot]);
        // Closed: nothing may run under p from here on.
        open_phase.store(0, std::memory_order_release);
        check_row(p);
        if (p > 2) check_row(p - 2);
        if (stale_runs.load() != 0) {
            CAPTURE(p, n, threads, stale_runs.load());
            FAIL("an item ran outside its open phase");
        }
    }
    for (uint32_t p = kPhases - 1; p <= kPhases; ++p) check_row(p);
    CHECK(stale_runs.load() == 0u);
}
