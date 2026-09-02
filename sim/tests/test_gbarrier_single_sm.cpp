// The grid barrier on a single SM (spec §4.9.1). A lone SM is still behind a
// sync node in the composition (`soc_top` at NUM_SMS = 1, the CL core), so
// the timing model's self-release is charged the node's ranks exactly as the
// lockstep machine charges them:
//   * the release is consumed five cycles after the plane completes with the
//     pipeline drained — the scheduler's predicate register, the SM's export
//     register, the node's input rank, the broadcast register and the pin —
//     the same `ready + 5` the lockstep test pins, and the released warp's
//     first post-barrier pick is that very cycle;
//   * a write-through in flight holds readiness until the port has accepted
//     its burst's final beat: the drain follows the store's admission by the
//     burst (spec §5.6.1's posted write), not by the read latency — a slower
//     read path moves nothing;
//   * a second GBARRIER releases a second time (the node re-arms); a release
//     that fired once for the epoch and never again would park the warp.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/mem_port_splitter.h"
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

// One SM, one warp, the program in instruction memory, the single-port
// backend from the factory (the same constructor path the runner takes).
struct SingleSm {
    SimConfig config;
    std::shared_ptr<FlatMemory> memory;
    std::unique_ptr<FunctionalModel> model;
    Stats stats;
    std::unique_ptr<ExternalMemoryInterface> port;
    std::unique_ptr<TimingModel> timing;

    explicit SingleSm(const std::vector<uint32_t>& program, uint32_t read_latency = 17)
        : memory(std::make_shared<FlatMemory>(1u << 20)) {
        config.num_sms = 1;
        config.num_warps = 1;
        config.start_pc = 0;
        config.external_memory_latency_cycles = read_latency;
        config.kernel_args[0] = 0x100;  // x1: a data address
        config.validate();
        model = std::make_unique<FunctionalModel>(config, memory);
        for (size_t i = 0; i < program.size(); ++i) {
            model->instruction_memory().write(static_cast<uint32_t>(i), program[i]);
        }
        model->init_kernel(config);
        port = make_external_memory(config, stats);
        timing = std::make_unique<TimingModel>(config, *model, stats, port.get());
    }

    // Tick to completion, recording the first cycle the SM read ready, the
    // cycle each release was consumed, the cycle of the first pick after the
    // first release, and the first cycle a write was staged toward the port.
    struct Trace {
        uint64_t ready_cycle = 0;
        std::vector<uint64_t> release_cycles;
        uint64_t first_post_release_pick = 0;
        uint64_t first_write_stage = 0;
        bool finished = false;
    };
    Trace run(int budget = 4000) {
        Trace t;
        uint64_t releases_seen = 0;
        for (int i = 0; i < budget; ++i) {
            const uint64_t issued_before = stats.total_instructions_issued;
            const bool more = timing->tick();
            const uint64_t c = timing->cycle_count();
            if (t.ready_cycle == 0 && timing->current_gbarrier_ready()) t.ready_cycle = c;
            if (t.first_write_stage == 0 && stats.external_memory_writes == 1) t.first_write_stage = c;
            if (stats.gbarrier_releases > releases_seen) {
                releases_seen = stats.gbarrier_releases;
                t.release_cycles.push_back(c);
            }
            if (releases_seen >= 1 && t.first_post_release_pick == 0 &&
                stats.total_instructions_issued > issued_before) {
                t.first_post_release_pick = c;
            }
            if (!more) {
                t.finished = true;
                break;
            }
        }
        return t;
    }
};

} // namespace

TEST_CASE("Single-SM grid barrier: the release is consumed five cycles after ready, and the "
          "released warp is picked that cycle",
          "[gbarrier][single_sm][timing]") {
    //   0x00: GBARRIER
    //   0x04: ADDI x10, x0, 7
    //   0x08: ECALL
    SingleSm sm({GBARRIER(), ADDI(10, 0, 7), ECALL()});
    const SingleSm::Trace t = sm.run();
    REQUIRE(t.finished);
    REQUIRE(t.ready_cycle != 0);
    REQUIRE(t.release_cycles.size() == 1);
    // The plane completes at the edge ending `ready_cycle` (the SM reads
    // ready on that tick's committed state) and the grant is consumed at the
    // top of tick ready_cycle + 5 — the lockstep machine's count.
    CHECK(t.release_cycles[0] == t.ready_cycle + 5);
    // The grant clears the plane before the tick evaluates, so the released
    // warp's next instruction is picked in the consuming cycle itself.
    CHECK(t.first_post_release_pick == t.release_cycles[0]);
    // The node's census, read at the top of each tick after any grant: parked
    // on the four ticks between the arrival's edge and the consuming tick,
    // waiting on the node for its two ranks plus the pin.
    CHECK(sm.stats.gbarrier_parked_cycles == 4);
    CHECK(sm.stats.gbarrier_ready_wait_cycles == 3);
    CHECK(sm.timing->current_self_gbar_node() != nullptr);
    CHECK(sm.timing->current_self_gbar_node()->release_count() == 1);
    CHECK(sm.model->register_file().read(0, 0, 10) == 7);
}

TEST_CASE("Single-SM grid barrier: a write-through in flight holds ready until the port "
          "accepts its burst's final beat, whatever the read latency",
          "[gbarrier][single_sm][timing][drain]") {
    //   0x00: SW x0, 0(x1)
    //   0x04: GBARRIER
    //   0x08: ADDI x10, x0, 7
    //   0x0C: ECALL
    const std::vector<uint32_t> program = {SW(0, 1, 0), GBARRIER(), ADDI(10, 0, 7), ECALL()};
    SingleSm sm(program);
    const SingleSm::Trace t = sm.run();
    REQUIRE(t.finished);
    REQUIRE(t.first_write_stage != 0);
    REQUIRE(t.ready_cycle != 0);
    // The record is staged toward the port on tick S (the registered write
    // slot stands on S+1, the backend admits it there — the transport's
    // command register), the burst's final beat is accepted LINE_BEATS = 4
    // cycles after the admission, the completion is consumed the cycle after
    // and the port reads idle from then: ready at S + 1 + 4 = S + 5. The
    // barrier itself was picked long before, so the drain is what binds.
    CHECK(t.ready_cycle == t.first_write_stage + 5);
    CHECK(t.release_cycles.size() == 1);
    // With the drain binding, the arrival rank is already registered when
    // the drain rises, and the drain is read combinationally into the export
    // register: the grant is consumed four cycles after ready, one fewer than
    // the arrival-bound count (the SM's export register, the node's input
    // rank, the broadcast register and the pin).
    CHECK(t.release_cycles[0] == t.ready_cycle + 4);

    // Counterfactual: a read path more than twice as slow moves neither the
    // drain nor the release — the write completes at its final beat, not at
    // the read latency (a backend completing a write at the read latency
    // would hold the epoch boundary open for it).
    SingleSm slow(program, 40);
    const SingleSm::Trace ts = slow.run();
    REQUIRE(ts.finished);
    CHECK(ts.first_write_stage == t.first_write_stage);
    CHECK(ts.ready_cycle == t.ready_cycle);
    CHECK(ts.release_cycles == t.release_cycles);
}

TEST_CASE("Single-SM grid barrier: two barriers release twice", "[gbarrier][single_sm][rearm]") {
    //   0x00: GBARRIER
    //   0x04: ADDI x10, x0, 3
    //   0x08: GBARRIER
    //   0x0C: ADDI x10, x10, 4
    //   0x10: ECALL
    SingleSm sm({GBARRIER(), ADDI(10, 0, 3), GBARRIER(), ADDI(10, 10, 4), ECALL()});
    const SingleSm::Trace t = sm.run();
    REQUIRE(t.finished);
    REQUIRE(t.release_cycles.size() == 2);
    CHECK(t.release_cycles[1] > t.release_cycles[0]);
    CHECK(sm.stats.gbarrier_releases == 2);
    CHECK(sm.timing->current_self_gbar_node()->release_count() == 2);
    CHECK(sm.model->register_file().read(0, 0, 10) == 7);
}
