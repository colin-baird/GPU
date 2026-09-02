// The lockstep multi-SM machine end to end (spec §4.9.1, §6.8): two timing
// models over one shared external memory, joined by the sync node's
// registered ranks.
//   * the release is consumed exactly five cycles after the last SM's grid
//     plane completes with its pipeline drained: the scheduler's predicate
//     register, the SM's export register, the node's input rank, the
//     broadcast register and the pin rank — the two-cycle node latency on
//     top of the SM-side ranks;
//   * a parked SM spends real machine cycles waiting, counted in the
//     parked / ready-wait census, and the machine's cycle count is the
//     launch's wall clock;
//   * the release flash-invalidates every SM's L1: a line resident before the
//     barrier misses after it;
//   * an SM that retires before the barrier drops out of the join.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/mem_port_splitter.h"
#include "gpu_sim/timing/multi_sm_machine.h"
#include "gpu_sim/timing/timing_model.h"
#include "rv32_encode.h"

#include <cstdint>
#include <memory>
#include <vector>

using namespace gpu_sim;

namespace {

uint32_t GBARRIER() {
    return i_type(0, 0, isa::FUNCT3_GBARRIER, 0, isa::OP_SHLD);
}

// N SMs over one flat memory, each with its own port from the factory, the
// program loaded into every SM's instruction memory.
struct MachineFixture {
    struct Sm {
        SimConfig config;
        std::unique_ptr<FunctionalModel> model;
        Stats stats;
        std::unique_ptr<ExternalMemoryInterface> memory;
        std::unique_ptr<TimingModel> timing;
    };
    std::shared_ptr<FlatMemory> memory;
    std::vector<std::unique_ptr<Sm>> sms;
    std::unique_ptr<MultiSmMachine> machine;

    MachineFixture(uint32_t num_sms, uint32_t num_warps,
                   const std::vector<uint32_t>& program, uint32_t channels = 4)
        : memory(std::make_shared<FlatMemory>(1u << 20)) {
        std::vector<MultiSmSlot> slots;
        for (uint32_t s = 0; s < num_sms; ++s) {
            auto sm = std::make_unique<Sm>();
            sm->config.num_sms = num_sms;
            sm->config.sm_id = s;
            sm->config.num_warps = num_warps;
            sm->config.start_pc = 0;
            sm->config.mem_channels_per_sm = channels;
            sm->config.kernel_args[0] = 0x100;  // x1: a data address on channel 0
            sm->config.validate();
            sm->model = std::make_unique<FunctionalModel>(sm->config, memory);
            for (size_t i = 0; i < program.size(); ++i) {
                sm->model->instruction_memory().write(static_cast<uint32_t>(i), program[i]);
            }
            sm->model->init_kernel(sm->config);
            sm->memory = make_external_memory(sm->config, sm->stats);
            sm->timing = std::make_unique<TimingModel>(sm->config, *sm->model, sm->stats,
                                                       sm->memory.get());
            MultiSmSlot slot;
            slot.timing = sm->timing.get();
            slot.model = sm->model.get();
            slot.memory = sm->memory.get();
            slot.stats = &sm->stats;
            slots.push_back(slot);
            sms.push_back(std::move(sm));
        }
        machine = std::make_unique<MultiSmMachine>(std::move(slots));
    }
};

} // namespace

TEST_CASE("Multi-SM machine: the release is consumed five cycles after the last SM is ready",
          "[multi_sm][gbarrier][timing]") {
    // One warp per SM: SM 1 spins in a counted loop before its barrier so it
    // arrives well after SM 0, and the join waits on it.
    //   0x00: x6 = CSR_SM_ID
    //   0x04: BEQ x6, x0, +0x14   ; SM 0 -> 0x18 (barrier at once)
    //   0x08: ADDI x7, x0, 40
    //   0x0C: ADDI x7, x7, -1
    //   0x10: BNE x7, x0, -4      ; loop
    //   0x14: ADDI x0, x0, 0
    //   0x18: GBARRIER
    //   0x1C: ADDI x10, x0, 7
    //   0x20: ECALL
    MachineFixture f(2, 1, {
        CSRRS(6, isa::CSR_SM_ID),
        BEQ(6, 0, 0x14),
        ADDI(7, 0, 40),
        ADDI(7, 7, -1),
        BNE(7, 0, -4),
        ADDI(0, 0, 0),
        GBARRIER(),
        ADDI(10, 0, 7),
        ECALL(),
    });
    TimingModel& sm1 = *f.sms[1]->timing;
    uint64_t ready_cycle = 0;
    uint64_t release_cycle = 0;
    for (int i = 0; i < 4000; ++i) {
        const bool more = f.machine->tick();
        if (ready_cycle == 0 && sm1.current_gbarrier_ready()) {
            ready_cycle = f.machine->cycle_count();
        }
        if (release_cycle == 0 && f.sms[1]->stats.gbarrier_releases == 1) {
            release_cycle = f.machine->cycle_count();
        }
        if (!more) break;
    }
    REQUIRE(ready_cycle != 0);
    REQUIRE(release_cycle != 0);
    // SM 0 was ready long before SM 1, so SM 1's ready is the last one: its
    // plane completes at the edge ending `ready_cycle`, and the grant is
    // consumed in machine cycle ready_cycle + 5.
    CHECK(f.sms[0]->stats.gbarrier_releases == 1);
    CHECK(release_cycle == ready_cycle + 5);
    CHECK(f.machine->node().release_count() == 1);
    // Both SMs retired with the post-barrier result.
    for (uint32_t s = 0; s < 2; ++s) {
        CHECK_FALSE(f.sms[s]->model->is_warp_active(0));
        CHECK(f.sms[s]->model->register_file().read(0, 0, 10) == 7);
    }
    // SM 0 waited on SM 1: its parked cycles cover SM 1's loop, and its
    // ready-wait census is at least the node's two ranks plus the pin.
    CHECK(f.sms[0]->stats.gbarrier_parked_cycles > f.sms[1]->stats.gbarrier_parked_cycles);
    CHECK(f.sms[0]->stats.gbarrier_ready_wait_cycles >= 3);
    CHECK(f.sms[1]->stats.gbarrier_ready_wait_cycles == 3);
    // The machine's clock is the last SM's DONE, at or after either SM's own.
    CHECK(f.machine->cycle_count() >= f.sms[0]->timing->cycle_count());
    CHECK(f.machine->cycle_count() >= f.sms[1]->timing->cycle_count());
}

TEST_CASE("Multi-SM machine: the release flash-invalidates every SM's L1",
          "[multi_sm][gbarrier][invalidate]") {
    // Load a word (fills a line), barrier, load the same word again: the
    // second load misses because the release cleared the valid vector, so
    // every SM issues two external reads for one address.
    //   0x00: LW x5, 0(x1)
    //   0x04: GBARRIER
    //   0x08: LW x6, 0(x1)
    //   0x0C: ADD x10, x5, x6
    //   0x10: ECALL
    MachineFixture f(2, 1, {
        LW(5, 1, 0),
        GBARRIER(),
        LW(6, 1, 0),
        ADD(10, 5, 6),
        ECALL(),
    });
    const MultiSmMachine::Status status = f.machine->run(20000);
    REQUIRE(status == MultiSmMachine::Status::Finished);
    for (uint32_t s = 0; s < 2; ++s) {
        CHECK(f.sms[s]->stats.external_memory_reads == 2);
        CHECK(f.sms[s]->stats.gbarrier_releases == 1);
        CHECK_FALSE(f.sms[s]->model->is_warp_active(0));
    }
}

TEST_CASE("Multi-SM machine: a retired SM drops out of the join", "[multi_sm][gbarrier][retired]") {
    // SM 1 retires at once; SM 0 parks at the barrier and must be released
    // by SM 1's retired-and-drained arm rather than hang.
    //   0x00: x6 = CSR_SM_ID
    //   0x04: BNE x6, x0, +0x0C   ; SM 1 -> 0x10 (ECALL)
    //   0x08: GBARRIER
    //   0x0C: ADDI x10, x0, 3
    //   0x10: ECALL
    MachineFixture f(2, 1, {
        CSRRS(6, isa::CSR_SM_ID),
        BNE(6, 0, 0x0C),
        GBARRIER(),
        ADDI(10, 0, 3),
        ECALL(),
    });
    const MultiSmMachine::Status status = f.machine->run(20000);
    REQUIRE(status == MultiSmMachine::Status::Finished);
    CHECK(f.sms[0]->stats.gbarrier_releases == 1);
    CHECK(f.sms[0]->model->register_file().read(0, 0, 10) == 3);
    CHECK(f.sms[1]->stats.gbarrier_arrivals == 0);
    CHECK(f.machine->node().release_count() == 1);
}

TEST_CASE("Multi-SM machine: an SM that never reaches the barrier parks the grid until the budget runs out",
          "[multi_sm][gbarrier][deadlock]") {
    // SM 0 parks at its barrier; SM 1 neither arrives nor retires (it spins),
    // so the join never completes — the program-contract deadlock §4.9.1
    // surfaces as a timeout, with no release ever fired.
    //   0x00: x6 = CSR_SM_ID
    //   0x04: BNE x6, x0, +0x08   ; SM 1 -> 0x0C
    //   0x08: GBARRIER            ; SM 0 parks
    //   0x0C: BEQ x0, x0, 0       ; spin forever
    MachineFixture f(2, 1, {
        CSRRS(6, isa::CSR_SM_ID),
        BNE(6, 0, 0x08),
        GBARRIER(),
        BEQ(0, 0, 0),
    });
    const MultiSmMachine::Status status = f.machine->run(3000);
    CHECK(status == MultiSmMachine::Status::CyclesExhausted);
    CHECK(f.machine->node().release_count() == 0);
    CHECK(f.sms[0]->model->is_warp_active(0));
    CHECK(f.sms[0]->stats.gbarrier_parked_cycles > 2000);
}

