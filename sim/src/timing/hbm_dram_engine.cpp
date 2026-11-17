#include "gpu_sim/timing/hbm_dram_engine.h"

#include "gpu_sim/sim_thread_pool.h"

#include "common.h"
#include "configuration.h"
#include "controller.h"
#include "timing.h"

#include <algorithm>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gpu_sim {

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
    uint32_t threads = 1;                // SimConfig::effective_sim_threads()

    Impl(const std::string& ini_path, const std::string& output_dir, uint32_t sim_threads)
        : config(ini_path, output_dir), timing(config), threads(sim_threads) {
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

    void run_batch(uint32_t ticks) {
        batch_ticks = ticks;
        SimThreadPool::instance().parallel_for(threads, static_cast<uint32_t>(ctrls.size()),
                                               [this](uint32_t c) { run_channel(c); });
    }

    // Mirrors dramsim3::BaseDRAMSystem::PrintEpochStats.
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
