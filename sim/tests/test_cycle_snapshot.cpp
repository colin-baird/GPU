// Cycle-snapshot lazy-build gate.
//
// TimingModel builds a CycleTraceSnapshot every cycle ONLY while a structured
// trace is active; otherwise the build is deferred to the first
// current_cycle_snapshot() query after a tick (nothing mutates timing state
// between the end of a tick and the next tick's seed phase, so the deferred
// payload is the same one the eager scheme would have recorded). These tests
// pin that equivalence — the failure this guards against is a lazily-built
// snapshot that silently reports different pipeline state than the traced run
// every timeout dump and warp-state assertion is written against.
#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"
#include "rv32_encode.h"
#include <cstdio>
#include <string>
#include <vector>

using namespace gpu_sim;

namespace {

// A program with a load miss, an ALU dependent, a multiply and a taken branch,
// so the snapshot's warp states, unit-busy flags and cache counters all take
// non-trivial values over the run rather than idling at their defaults.
std::vector<uint32_t> snapshot_program() {
    return {
        LW(5, 1, 0),
        ADDI(6, 5, 1),
        MUL(7, 6, 6),
        ADDI(8, 0, 3),
        BEQ(0, 0, 4),   // taken forward branch over the next instruction
        ADDI(9, 0, 99),
        ECALL()
    };
}

struct SnapshotFixture {
    SimConfig config;
    FunctionalModel model;
    Stats stats;

    SnapshotFixture() : config(), model(config) {
        config.num_warps = 2;
        config.start_pc = 0;
        config.instruction_buffer_depth = 2;
        config.external_memory_latency_cycles = 12;
        config.kernel_args[0] = 0x1000;
        model = FunctionalModel(config);
        model.memory().write32(0x1000, 0xDEADBEEF);
        const auto program = snapshot_program();
        for (size_t i = 0; i < program.size(); ++i) {
            model.instruction_memory().write(static_cast<uint32_t>(i), program[i]);
        }
        model.init_kernel(config);
    }
};

// Every field the snapshot carries, so a divergence in any one of them fails
// the parity test rather than only the handful a spot check would cover.
bool same_snapshot(const CycleTraceSnapshot& a, const CycleTraceSnapshot& b) {
    if (a.cycle != b.cycle || a.num_warps != b.num_warps ||
        a.active_warps != b.active_warps || a.opcoll_busy != b.opcoll_busy ||
        a.opcoll_warp != b.opcoll_warp || a.alu_busy != b.alu_busy ||
        a.mul_busy != b.mul_busy || a.mul_pipeline_occupancy != b.mul_pipeline_occupancy ||
        a.div_busy != b.div_busy || a.sfu_busy != b.sfu_busy ||
        a.ldst_busy != b.ldst_busy || a.ldst_fifo_depth != b.ldst_fifo_depth ||
        a.active_mshrs != b.active_mshrs || a.secondary_mshrs != b.secondary_mshrs ||
        a.pinned_lines != b.pinned_lines || a.write_buffer_depth != b.write_buffer_depth ||
        a.panic_active != b.panic_active) {
        return false;
    }
    for (uint32_t w = 0; w < a.num_warps; ++w) {
        const auto& x = a.warps[w];
        const auto& y = b.warps[w];
        if (x.warp_id != y.warp_id || x.active != y.active || x.state != y.state ||
            x.rest_reason != y.rest_reason || x.pc != y.pc ||
            x.raw_instruction != y.raw_instruction || x.target_unit != y.target_unit ||
            x.dest_reg != y.dest_reg || x.branch_taken != y.branch_taken ||
            x.branch_target != y.branch_target ||
            x.has_memory_address != y.has_memory_address ||
            x.first_memory_address != y.first_memory_address ||
            x.coalesced_memory != y.coalesced_memory ||
            x.has_active_mask != y.has_active_mask || x.active_mask != y.active_mask ||
            x.div_outcome != y.div_outcome) {
            return false;
        }
    }
    return true;
}

} // namespace

TEST_CASE("Cycle snapshot: absent before the first tick", "[trace][snapshot]") {
    SnapshotFixture f;
    TimingModel timing(f.config, f.model, f.stats);
    REQUIRE_FALSE(timing.current_cycle_snapshot().has_value());
}

TEST_CASE("Cycle snapshot: lazy build tracks the completed tick", "[trace][snapshot]") {
    SnapshotFixture f;
    TimingModel timing(f.config, f.model, f.stats);

    uint32_t ticks = 0;
    while (ticks < 200 && timing.tick()) {
        ++ticks;
        const auto& snap = timing.current_cycle_snapshot();
        REQUIRE(snap.has_value());
        // The snapshot belongs to the tick that just completed, not to a
        // stale earlier one — the lazy build must run per tick, not once.
        REQUIRE(snap->cycle == timing.cycle_count());
        REQUIRE(snap->num_warps == f.config.num_warps);
        // Repeat queries within one tick are served from the cache and must
        // not observe a different machine.
        REQUIRE(same_snapshot(*snap, *timing.current_cycle_snapshot()));
    }
    REQUIRE(ticks > 10);
}

TEST_CASE("Cycle snapshot: lazy payload equals the traced (eager) payload",
          "[trace][snapshot]") {
    // Same program, same config, run twice: once with a structured trace
    // configured (snapshot built inside the tick, before emit_cycle_events)
    // and once without (built on query). Every cycle must agree in full.
    const std::string trace_path = "test_cycle_snapshot_trace.json";

    SnapshotFixture eager_f;
    TimingTraceOptions trace_options;
    trace_options.output_path = trace_path;
    TimingModel eager(eager_f.config, eager_f.model, eager_f.stats, trace_options);

    SnapshotFixture lazy_f;
    TimingModel lazy(lazy_f.config, lazy_f.model, lazy_f.stats);

    uint32_t ticks = 0;
    bool eager_running = true;
    bool lazy_running = true;
    while (ticks < 200 && eager_running) {
        eager_running = eager.tick();
        lazy_running = lazy.tick();
        REQUIRE(eager_running == lazy_running);
        ++ticks;
        REQUIRE(eager.current_cycle_snapshot().has_value());
        REQUIRE(lazy.current_cycle_snapshot().has_value());
        REQUIRE(same_snapshot(*eager.current_cycle_snapshot(),
                              *lazy.current_cycle_snapshot()));
    }
    REQUIRE(ticks > 10);
    REQUIRE(eager.cycle_count() == lazy.cycle_count());

    std::remove(trace_path.c_str());
}
