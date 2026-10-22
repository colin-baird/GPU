// The hbm_f2 fabric's DRAM engine (gpu_sim::HbmDramEngine) against
// DRAMSim3's own MemorySystem driven by the identical command stream. The
// engine ticks its per-channel controllers on the simulation thread pool and
// in batches of DRAM ticks; neither is allowed to move a completion. The
// observable is the read-completion sequence — each read's address and the
// DRAM tick it is delivered on — and it must be the reference's exactly, at
// every thread count and every batch shape:
//   * acceptance agrees command by command, including under saturation
//     (refusals), and add() routes on the ini's channel bits;
//   * the sequence matches across threads 1 / 2 / 4 / 32 (clamped to the
//     host), constant batches of 1 / 2 / 3, and a variable batch schedule
//     with empty batches (the fabric's fractional DRAM-per-AXI phase);
//   * the stream mixes reads and writes over every channel, repeats reads
//     (DRAMSim3 merges same-address reads into one return), and reads after
//     writes to the same address (served from the write buffer a tick
//     later), so that within one batch completions from several channels
//     land on several ticks — the case where a channel-major replay (all of
//     channel 0's batch, then channel 1's) differs from the tick-major
//     order JedecDRAMSystem::ClockTick delivers;
//   * a small epoch_period puts epoch boundaries inside batches; the epoch
//     stats file the engine writes is the reference's byte for byte;
//   * fewer channels than threads, and workers that fall asleep between
//     batches, change nothing.
// A completion's tick is checked at batch resolution: the engine's callback
// fires in the clock() call whose tick window holds the reference's tick
// (at batch 1 that is the tick itself).

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/timing/hbm_dram_engine.h"
#include "temp_dir.h"

#include "dramsim3.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace gpu_sim;

namespace {

// The pseudo-channel ini maps `chrorabgbaco` over 512 MB channels: the
// channel field starts at address bit 29 at every channel count.
constexpr uint32_t kChannelLsb = 29;
constexpr uint64_t kChunkBytes = 32;

// A copy of the tree's pseudo-channel ini with the channel count and the
// epoch period rewritten, written into `dir`.
std::string write_ini(const TempDir& dir, uint32_t channels, uint64_t epoch_period) {
    const std::string out_path = dir.str() + "/engine_test.ini";
    const std::vector<std::string> missing =
        write_dramsim3_ini(SimConfig().hbm_config_path, out_path,
                           {{"channels", std::to_string(channels)},
                            {"epoch_period", std::to_string(epoch_period)}});
    REQUIRE(missing.empty());
    return out_path;
}

std::string slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

uint32_t channel_of(uint64_t addr, uint32_t channels) {
    return static_cast<uint32_t>((addr >> kChannelLsb) & (channels - 1));
}

struct Cmd {
    uint64_t addr;
    bool is_write;
};

// The seeded command stream. Its shape follows the issue window in thirds:
// spread over every channel; two hot channels (saturating their queues);
// reuse-heavy (repeated reads that merge, reads after writes that hit the
// write buffer). Every third keeps some reuse and some random rows, so row
// hits, row conflicts and refreshes all occur.
class CommandStream {
public:
    CommandStream(uint64_t seed, uint32_t channels) : rng_(seed), channels_(channels) {}

    Cmd next(uint64_t tick, uint64_t issue_ticks) {
        const uint32_t third = static_cast<uint32_t>((3 * tick) / std::max<uint64_t>(issue_ticks, 1));
        const uint64_t r = rng_();
        const uint32_t reuse_pct = third == 2 ? 50 : 15;
        if (!recent_.empty() && r % 100 < reuse_pct) {
            const uint64_t addr = recent_[(r >> 8) % recent_.size()];
            // Mostly reads of a recent address (merges, read-after-write).
            return Cmd{addr, ((r >> 40) % 4) == 0};
        }
        uint32_t ch;
        if (third == 1) {
            ch = static_cast<uint32_t>((r >> 8) % 2) * (channels_ / 2);
        } else {
            ch = static_cast<uint32_t>((r >> 8) % channels_);
        }
        // A 1 MB window inside one of eight row neighbourhoods: column, bank
        // and bank-group bits vary freely, the row bits over a small set.
        const uint64_t row_sel = (r >> 16) % 8;
        const uint64_t within = ((r >> 24) % (1u << 15)) * kChunkBytes;
        const uint64_t addr = (static_cast<uint64_t>(ch) << kChannelLsb) | (row_sel << 22) | within;
        const bool is_write = ((r >> 48) % 3) == 0;
        remember(addr);
        return Cmd{addr, is_write};
    }

private:
    void remember(uint64_t addr) {
        if (recent_.size() < 48) {
            recent_.push_back(addr);
        } else {
            recent_[next_slot_++ % recent_.size()] = addr;
        }
    }

    std::mt19937_64 rng_;
    uint32_t channels_;
    std::vector<uint64_t> recent_;
    uint64_t next_slot_ = 0;
};

struct Workload {
    uint64_t seed = 1;
    uint32_t channels = 32;
    uint64_t epoch_period = 1000000;
    uint64_t issue_ticks = 12000;
    uint64_t drain_ticks = 3000;
    std::vector<uint32_t> schedule{1};  // DRAM ticks per clock() call, cycled
    uint32_t max_attempts = 6;          // commands offered per call: 0..max
    bool pause_workers = false;         // let the pool fall asleep now and then
};

struct ReadDone {
    uint64_t addr;
    uint64_t at;  // the reference: the DRAM tick; the engine: the clock() call
};

struct RunResult {
    std::vector<ReadDone> ref;
    std::vector<ReadDone> eng;
    std::vector<uint64_t> call_start;  // the DRAM tick each clock() call begins at
    std::vector<uint32_t> call_ticks;
    uint64_t accepted = 0;
    uint64_t refused = 0;
    uint64_t accept_mismatches = 0;
    std::string ref_epoch;
    std::string eng_epoch;
};

// One lockstep run: DRAMSim3's MemorySystem and the engine see the same
// acceptance queries, the same adds, and the same number of DRAM ticks
// between them.
RunResult run_lockstep(const Workload& w, uint32_t threads) {
    TempDir ini_dir("hbm_engine_ini");
    TempDir ref_dir("hbm_engine_ref");
    TempDir eng_dir("hbm_engine_eng");
    const std::string ini = write_ini(ini_dir, w.channels, w.epoch_period);

    RunResult r;
    uint64_t ref_tick = 0;
    std::unique_ptr<dramsim3::MemorySystem> ref(dramsim3::GetMemorySystem(
        ini, ref_dir.str(), [&r, &ref_tick](uint64_t a) { r.ref.push_back({a, ref_tick}); },
        [](uint64_t) {}));
    {
        HbmDramEngine eng(ini, eng_dir.str(), threads);
        CommandStream cmds(w.seed, w.channels);
        std::mt19937_64 attempts(w.seed ^ 0x9e3779b97f4a7c15ull);
        uint64_t call = 0;
        while (ref_tick < w.issue_ticks + w.drain_ticks) {
            if (ref_tick < w.issue_ticks) {
                const uint32_t n = static_cast<uint32_t>(attempts() % (w.max_attempts + 1));
                for (uint32_t i = 0; i < n; ++i) {
                    const Cmd c = cmds.next(ref_tick, w.issue_ticks);
                    const bool a = ref->WillAcceptTransaction(c.addr, c.is_write);
                    const bool b = eng.current_accepts(c.addr, c.is_write);
                    if (a != b) ++r.accept_mismatches;
                    if (a && b) {
                        ref->AddTransaction(c.addr, c.is_write);
                        eng.add(c.addr, c.is_write);
                        ++r.accepted;
                    } else {
                        ++r.refused;
                    }
                }
            }
            const uint32_t ticks = w.schedule[call % w.schedule.size()];
            r.call_start.push_back(ref_tick);
            r.call_ticks.push_back(ticks);
            for (uint32_t t = 0; t < ticks; ++t) {
                ref->ClockTick();
                ++ref_tick;
            }
            const uint64_t this_call = call;
            eng.clock(ticks, [&r, this_call](uint64_t a) { r.eng.push_back({a, this_call}); });
            ++call;
            if (w.pause_workers && call % 1500 == 0) {
                // Past the pool's spin budget: the workers sleep and must be
                // woken for the next batch.
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
        if (w.pause_workers) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    ref.reset();
    r.ref_epoch = slurp(ref_dir.str() + "/dramsim3epoch.json");
    r.eng_epoch = slurp(eng_dir.str() + "/dramsim3epoch.json");
    return r;
}

// The clock() call whose tick window holds DRAM tick `t`.
uint64_t call_of_tick(const RunResult& r, uint64_t t) {
    const auto it = std::upper_bound(r.call_start.begin(), r.call_start.end(), t);
    return static_cast<uint64_t>(it - r.call_start.begin()) - 1;
}

void require_identical(const RunResult& r) {
    REQUIRE(r.accept_mismatches == 0);
    const size_t n = std::min(r.ref.size(), r.eng.size());
    for (size_t i = 0; i < n; ++i) {
        const uint64_t want_call = call_of_tick(r, r.ref[i].at);
        if (r.ref[i].addr != r.eng[i].addr || want_call != r.eng[i].at) {
            INFO("first divergence at completion " << i << ": reference addr 0x" << std::hex
                 << r.ref[i].addr << std::dec << " at DRAM tick " << r.ref[i].at << " (call "
                 << want_call << "), engine addr 0x" << std::hex << r.eng[i].addr << std::dec
                 << " in call " << r.eng[i].at);
            FAIL("engine read-completion sequence diverges from DRAMSim3's");
        }
    }
    REQUIRE(r.ref.size() == r.eng.size());
}

// Anti-vacuity: the run's reference sequence contains the shapes the
// identity claim is tested on.
struct Coverage {
    uint64_t reads = 0;
    uint64_t multi_channel_ticks = 0;  // ticks delivering reads of 2+ channels
    uint64_t merged = 0;               // same address, same tick, repeated
    uint64_t order_sensitive_calls = 0;  // tick-major != channel-major replay
    uint32_t channels_seen = 0;
};

Coverage coverage_of(const RunResult& r, uint32_t channels) {
    Coverage c;
    c.reads = r.ref.size();
    std::map<uint64_t, std::set<uint32_t>> chans_at_tick;
    std::set<std::pair<uint64_t, uint64_t>> seen_at_tick;
    std::set<uint32_t> all_chans;
    for (const ReadDone& d : r.ref) {
        const uint32_t ch = channel_of(d.addr, channels);
        chans_at_tick[d.at].insert(ch);
        all_chans.insert(ch);
        if (!seen_at_tick.insert({d.addr, d.at}).second) ++c.merged;
    }
    for (const auto& kv : chans_at_tick) {
        if (kv.second.size() >= 2) ++c.multi_channel_ticks;
    }
    c.channels_seen = static_cast<uint32_t>(all_chans.size());
    // Within one call, a channel-major replay reorders the sequence whenever
    // a later tick delivers a lower channel than an earlier tick did.
    std::map<uint64_t, std::vector<std::pair<uint64_t, uint32_t>>> per_call;
    for (const ReadDone& d : r.ref) {
        per_call[call_of_tick(r, d.at)].push_back({d.at, channel_of(d.addr, channels)});
    }
    for (const auto& kv : per_call) {
        const auto& v = kv.second;
        bool sensitive = false;
        for (size_t i = 0; i < v.size() && !sensitive; ++i) {
            for (size_t j = i + 1; j < v.size() && !sensitive; ++j) {
                if (v[j].first > v[i].first && v[j].second < v[i].second) sensitive = true;
            }
        }
        if (sensitive) ++c.order_sensitive_calls;
    }
    return c;
}

std::string describe(const Workload& w, uint32_t threads) {
    std::ostringstream ss;
    ss << "channels=" << w.channels << " threads=" << threads << " epoch=" << w.epoch_period
       << " schedule={";
    for (size_t i = 0; i < w.schedule.size(); ++i) ss << (i ? "," : "") << w.schedule[i];
    ss << "} seed=" << w.seed;
    return ss.str();
}

}  // namespace

TEST_CASE("HbmDramEngine: acceptance and add route on the ini's channel bits",
          "[hbm_f2][dram_engine]") {
    // A read queue holds trans_queue_size (32) transactions per channel. Fill
    // channel 5's with distinct reads and no ticks: the 33rd read to channel
    // 5 is refused by both models, a read to its neighbours is still taken,
    // and an add past the refusal throws instead of overrunning the queue.
    // A router that ignored the channel bits (or used the wrong ones) would
    // refuse the neighbour or accept the 33rd.
    TempDir dir("hbm_engine_route");
    TempDir ref_dir("hbm_engine_route_ref");
    const std::string ini = write_ini(dir, 32, 1000000);
    std::unique_ptr<dramsim3::MemorySystem> ref(
        dramsim3::GetMemorySystem(ini, ref_dir.str(), [](uint64_t) {}, [](uint64_t) {}));
    HbmDramEngine eng(ini, dir.str(), 4);
    const uint64_t ch5 = 5ull << kChannelLsb;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint64_t a = ch5 | (static_cast<uint64_t>(i) * 4096);
        REQUIRE(ref->WillAcceptTransaction(a, false));
        REQUIRE(eng.current_accepts(a, false));
        ref->AddTransaction(a, false);
        eng.add(a, false);
    }
    const uint64_t extra = ch5 | (1ull << 20);
    CHECK_FALSE(ref->WillAcceptTransaction(extra, false));
    CHECK_FALSE(eng.current_accepts(extra, false));
    CHECK_THROWS_AS(eng.add(extra, false), std::logic_error);
    // Writes have their own buffer; neighbouring channels are untouched.
    CHECK(eng.current_accepts(extra, true));
    CHECK(ref->WillAcceptTransaction(extra, true));
    for (uint64_t ch : {4ull, 6ull, 31ull, 0ull}) {
        const uint64_t a = (ch << kChannelLsb) | (1ull << 20);
        CHECK(eng.current_accepts(a, false));
        CHECK(ref->WillAcceptTransaction(a, false));
    }
    // Bits above the channel field do not select a channel (the engine masks
    // them the way DRAMSim3 does): channel 5 + 32 is channel 5 again.
    const uint64_t aliased = (37ull << kChannelLsb) | (1ull << 20);
    CHECK_FALSE(eng.current_accepts(aliased, false));
    CHECK_FALSE(ref->WillAcceptTransaction(aliased, false));
}

TEST_CASE("HbmDramEngine: read completions match DRAMSim3 at every thread count and "
          "batch shape", "[hbm_f2][dram_engine]") {
    // Each arm runs the engine and the reference in lockstep on one seeded
    // stream; the engine's sequence at threads T is additionally compared
    // with its own sequence at one thread.
    const std::vector<std::vector<uint32_t>> schedules{
        {1}, {2}, {3}, {2, 2, 3, 1, 2, 0, 2, 4, 0, 0, 5}};
    for (const std::vector<uint32_t>& schedule : schedules) {
        Workload w;
        w.seed = 0x5eed0000u + schedule.size() * 7 + schedule[0];
        w.schedule = schedule;
        std::vector<ReadDone> single_thread;
        for (uint32_t threads : {1u, 2u, 4u, 32u}) {
            INFO(describe(w, threads));
            const RunResult r = run_lockstep(w, threads);
            require_identical(r);
            const Coverage c = coverage_of(r, w.channels);
            CHECK(r.refused > 0);
            CHECK(c.reads > 5000);
            CHECK(c.channels_seen == w.channels);
            CHECK(c.multi_channel_ticks > 100);
            CHECK(c.merged > 0);
            const bool batched = std::any_of(schedule.begin(), schedule.end(),
                                             [](uint32_t b) { return b > 1; });
            if (batched) CHECK(c.order_sensitive_calls > 20);
            if (threads == 1) {
                single_thread = r.eng;
            } else {
                REQUIRE(r.eng.size() == single_thread.size());
                for (size_t i = 0; i < r.eng.size(); ++i) {
                    if (r.eng[i].addr != single_thread[i].addr ||
                        r.eng[i].at != single_thread[i].at) {
                        INFO("completion " << i);
                        FAIL("engine sequence differs from its own one-thread sequence");
                    }
                }
            }
        }
    }
}

TEST_CASE("HbmDramEngine: a long saturating run stays identical to DRAMSim3",
          "[hbm_f2][dram_engine]") {
    // Several refresh intervals (tREFI 3510) under a full offered load: the
    // queues stay at capacity for long stretches, so acceptance flips every
    // few ticks and the controllers' write-drain mode engages repeatedly.
    Workload w;
    w.seed = 0xfeedbeef;
    w.issue_ticks = 30000;
    w.drain_ticks = 4000;
    w.max_attempts = 16;
    w.schedule = {2};
    for (uint32_t threads : {1u, 4u}) {
        INFO(describe(w, threads));
        const RunResult r = run_lockstep(w, threads);
        require_identical(r);
        CHECK(r.refused > r.accepted / 4);
        CHECK(coverage_of(r, w.channels).order_sensitive_calls > 100);
    }
}

TEST_CASE("HbmDramEngine: epoch boundaries inside a batch keep the sequence and the "
          "epoch stats file", "[hbm_f2][dram_engine]") {
    // epoch_period 1000 is no multiple of 3, and 7 is none of 2, 3 or 4:
    // batches straddle the boundaries and the engine must split them there.
    // The epoch file records each channel's completed-read counts and
    // latencies, so a boundary drained one tick early or late changes it.
    struct Arm {
        uint64_t epoch;
        uint64_t issue;
        uint64_t drain;
        std::vector<uint32_t> schedule;
    };
    const std::vector<Arm> arms{
        {1000, 9000, 2000, {3}},
        {1000, 9000, 2000, {2, 0, 3, 1, 4}},
        {7, 500, 200, {3}},
        {7, 500, 200, {4, 2, 3}},
    };
    for (const Arm& arm : arms) {
        Workload w;
        w.seed = 0xe90c0000u + arm.epoch + arm.schedule.size();
        w.epoch_period = arm.epoch;
        w.issue_ticks = arm.issue;
        w.drain_ticks = arm.drain;
        w.schedule = arm.schedule;
        for (uint32_t threads : {1u, 4u, 32u}) {
            INFO(describe(w, threads));
            const RunResult r = run_lockstep(w, threads);
            require_identical(r);
            REQUIRE_FALSE(r.ref_epoch.empty());
            CHECK(r.ref_epoch.find("num_reads_done") != std::string::npos);
            CHECK(r.eng_epoch == r.ref_epoch);
        }
    }
}

TEST_CASE("HbmDramEngine: fewer channels than threads", "[hbm_f2][dram_engine]") {
    // The pool is capped at the channel count; 4 channels on 8 requested
    // threads and a lone channel on 8 both match the reference.
    for (uint32_t channels : {4u, 1u}) {
        for (const std::vector<uint32_t>& schedule :
             std::vector<std::vector<uint32_t>>{{1}, {3}, {2, 0, 1, 3}}) {
            Workload w;
            w.seed = 0xc4a0000u + channels * 13 + schedule.size();
            w.channels = channels;
            w.issue_ticks = 6000;
            w.drain_ticks = 2000;
            w.schedule = schedule;
            INFO(describe(w, 8));
            const RunResult r = run_lockstep(w, 8);
            require_identical(r);
            CHECK(r.refused > 0);
            CHECK(coverage_of(r, w.channels).channels_seen == channels);
        }
    }
}

TEST_CASE("HbmDramEngine: workers that sleep between batches rejoin without moving a "
          "completion", "[hbm_f2][dram_engine]") {
    // The pool sleeps after its spin budget; every 1500 calls the test idles
    // past it, so batches start with a sleeping pool that must be woken (or
    // run without it), and the engine is destroyed with its workers asleep.
    Workload w;
    w.seed = 0x51ee9u;
    w.pause_workers = true;
    for (const std::vector<uint32_t>& schedule :
         std::vector<std::vector<uint32_t>>{{1}, {2, 3}}) {
        w.schedule = schedule;
        for (uint32_t threads : {2u, 32u}) {
            INFO(describe(w, threads));
            require_identical(run_lockstep(w, threads));
        }
    }
}
