#pragma once

// Shared multi-SM test fixture: N SMs over one FlatMemory, each behind the
// composition's port (`make_soc_memory_port()`: the memory link over its
// splitter), the program in every SM's instruction memory, all under one
// `MultiSmMachine`. Single source of truth for the test TUs that drive the
// lockstep machine (test_multi_sm_machine.cpp, test_multi_sm_soc_seam.cpp,
// test_ctrl_pipe.cpp, test_multi_sm_threads.cpp). Per-file differences —
// warp count, channel count, link geometry — go through the configuration
// tweak, applied to each SM's configuration before validation;
// `MachineFixture` is the common warp-and-channel-count tweak.

#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/mem_port_link.h"
#include "gpu_sim/timing/multi_sm_machine.h"
#include "gpu_sim/timing/timing_model.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace gpu_sim {

using ConfigTweak = std::function<void(SimConfig&, uint32_t)>;

struct MultiSmFixture {
    struct Sm {
        SimConfig config;
        std::unique_ptr<FunctionalModel> model;
        Stats stats;
        std::unique_ptr<ExternalMemoryInterface> port;
        std::unique_ptr<TimingModel> timing;
    };
    std::shared_ptr<FlatMemory> memory;
    std::vector<std::unique_ptr<Sm>> sms;
    std::unique_ptr<MultiSmMachine> machine;

    // One warp per SM, start PC 0, x1 = 0x100 (a data address on channel 0)
    // unless `tweak` says otherwise; the machine's control pipes follow the
    // validated `soc_link_stages`, and `sim_threads` threads tick its SMs.
    MultiSmFixture(uint32_t num_sms, const std::vector<uint32_t>& program,
                   const ConfigTweak& tweak = {}, uint32_t sim_threads = 1)
        : memory(std::make_shared<FlatMemory>(1u << 20)) {
        std::vector<MultiSmSlot> slots;
        for (uint32_t s = 0; s < num_sms; ++s) {
            auto sm = std::make_unique<Sm>();
            sm->config.num_sms = num_sms;
            sm->config.sm_id = s;
            sm->config.num_warps = 1;
            sm->config.start_pc = 0;
            sm->config.kernel_args[0] = 0x100;
            if (tweak) tweak(sm->config, s);
            sm->config.validate();
            sm->model = std::make_unique<FunctionalModel>(sm->config, memory);
            for (size_t i = 0; i < program.size(); ++i) {
                sm->model->instruction_memory().write(static_cast<uint32_t>(i), program[i]);
            }
            sm->model->init_kernel(sm->config);
            sm->port = make_soc_memory_port(sm->config, sm->stats);
            sm->timing = std::make_unique<TimingModel>(sm->config, *sm->model, sm->stats,
                                                       sm->port.get());
            slots.push_back({sm->timing.get(), sm->model.get(), sm->port.get(), &sm->stats});
            sms.push_back(std::move(sm));
        }
        machine = std::make_unique<MultiSmMachine>(std::move(slots),
                                                   sms[0]->config.soc_link_stages, sim_threads);
    }
};

// The shared fixture at a given warp and channel count per SM.
struct MachineFixture : MultiSmFixture {
    MachineFixture(uint32_t num_sms, uint32_t num_warps, const std::vector<uint32_t>& program,
                   uint32_t channels = 4, uint32_t sim_threads = 1)
        : MultiSmFixture(
              num_sms, program,
              [num_warps, channels](SimConfig& c, uint32_t) {
                  c.num_warps = num_warps;
                  c.mem_channels_per_sm = channels;
              },
              sim_threads) {}
};

} // namespace gpu_sim
