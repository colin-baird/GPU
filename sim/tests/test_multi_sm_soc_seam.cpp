// The multi-SM machine's soc seam (spec §4.9.1's simulator note, §6.8's
// control-plane link and simulator notes): the control pipes, the
// registered port-seam idle and the joins they feed.
//   * the grid-barrier grant is consumed eleven cycles after the last SM's
//     ready whether the SMs arrive together or one cycle apart, both SMs
//     consume it on the same cycle, and every barrier costs the last
//     arrival nine ready-wait cycles;
//   * when a posted write is the last thing to go quiet, the barrier and
//     the DONE join see the seam's live idle one cycle late through the
//     registered `seam_far_idle_q` — never the live term;
//   * the DONE join is the first cycle at which every SM's DONE plane (three
//     ranks out) and its registered seam idle both stand;
//   * a §4.8.1 panic on one SM stops every other SM from the cycle the
//     CSR's inhibit reaches its pin, eight cycles after the faulting issue,
//     and the launch does not end before then;
//   * a lone SM over `hbm_f2` runs as a one-SM machine from run() (the CL
//     core's soc_top), while a lone SM on `fixed` / `dramsim3` keeps the bare
//     sm_top attach with its own sync node.
//
// Cycle convention: `machine.tick()` returning means machine cycle
// `cycle_count()` has completed; a per-SM observable read then is the state
// that cycle committed.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/mem_port_link.h"
#include "gpu_sim/timing/multi_sm_machine.h"
#include "gpu_sim/timing/timing_model.h"
#include "multi_sm_fixture.h"
#include "rv32_encode.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace gpu_sim;

namespace {

// The shared multi-SM fixture plus a per-cycle record of what each SM
// committed.
struct Machine : MultiSmFixture {
    using MultiSmFixture::MultiSmFixture;

    // Per-cycle record of what each SM committed.
    struct Cycle {
        uint64_t cycle = 0;
        bool more = true;
        std::vector<uint64_t> sm_cycles;
        std::vector<uint64_t> releases;
        std::vector<bool> ready;
        std::vector<bool> port_idle;
        std::vector<bool> sm_done;
        std::vector<bool> panicked;
        uint64_t node_releases = 0;
    };
    std::vector<Cycle> trace;

    // Tick until the machine is done or the budget runs out, recording each
    // cycle; returns the last cycle ticked.
    uint64_t run(int budget = 6000) {
        for (int i = 0; i < budget; ++i) {
            Cycle c;
            c.more = machine->tick();
            c.cycle = machine->cycle_count();
            for (const auto& sm : sms) {
                c.sm_cycles.push_back(sm->timing->cycle_count());
                c.releases.push_back(sm->stats.gbarrier_releases);
                c.ready.push_back(sm->timing->current_gbarrier_ready());
                c.port_idle.push_back(sm->port->current_port_idle());
                c.sm_done.push_back(sm->timing->current_sm_done());
                c.panicked.push_back(sm->model->is_panicked());
            }
            c.node_releases = machine->node().release_count();
            trace.push_back(c);
            if (!c.more) break;
        }
        return trace.empty() ? 0 : trace.back().cycle;
    }
    bool finished() const { return !trace.empty() && !trace.back().more; }

    // First cycle at which SM s's predicate holds (0 if never).
    uint64_t first(uint32_t s, const std::function<bool(const Cycle&, uint32_t)>& pred,
                   uint64_t from = 0) const {
        for (const Cycle& c : trace) {
            if (c.cycle >= from && pred(c, s)) return c.cycle;
        }
        return 0;
    }
    // The cycle the SM's k-th release (1-based) was consumed.
    uint64_t release_cycle(uint32_t s, uint64_t k) const {
        return first(s, [k](const Cycle& c, uint32_t i) { return c.releases[i] >= k; });
    }
    // The first cycle at or after `from` with the SM's ready plane high.
    uint64_t ready_cycle(uint32_t s, uint64_t from = 0) const {
        return first(s, [](const Cycle& c, uint32_t i) { return c.ready[i]; }, from);
    }
    // The last cycle at which SM s's own clock advanced.
    uint64_t last_sm_tick(uint32_t s) const {
        uint64_t prev = 0;
        uint64_t last = 0;
        for (const Cycle& c : trace) {
            if (c.sm_cycles[s] != prev) last = c.cycle;
            prev = c.sm_cycles[s];
        }
        return last;
    }
};

// The first cycle from which the SM's seam reads idle and stays idle to the
// end of the trace (the posted write's completion).
uint64_t seam_settles(const Machine& m, uint32_t s) {
    uint64_t settled = 0;
    for (const Machine::Cycle& c : m.trace) {
        if (!c.port_idle[s]) {
            settled = 0;
        } else if (settled == 0) {
            settled = c.cycle;
        }
    }
    return settled;
}

} // namespace

// ---------------------------------------------------------------------------
// The grid barrier through the pipes
// ---------------------------------------------------------------------------

TEST_CASE("Soc seam: SMs arriving on the same cycle are released together eleven cycles later",
          "[multi_sm][gbarrier][timing]") {
    // Two barriers back to back. Both SMs run the identical program, so their
    // planes rise together; the node fires once per barrier and both SMs
    // consume each grant on the same machine cycle, eleven after the ready
    // (the lone SM's five plus three pipe ranks each way). The census charges
    // every barrier the full wait: nine ready-wait cycles each.
    Machine m(2, {ADDI(5, 0, 1), GBARRIER(), ADDI(6, 0, 2), GBARRIER(), ADDI(10, 0, 7), ECALL()});
    m.run();
    REQUIRE(m.finished());
    const uint64_t r0 = m.ready_cycle(0);
    REQUIRE(r0 != 0);
    REQUIRE(m.ready_cycle(1) == r0);
    CHECK(m.release_cycle(0, 1) == r0 + 11);
    CHECK(m.release_cycle(1, 1) == r0 + 11);
    // Negative space: nothing was consumed on the cycle before.
    for (const auto& c : m.trace) {
        if (c.cycle < r0 + 11) {
            CHECK(c.releases[0] == 0u);
            CHECK(c.releases[1] == 0u);
        }
    }
    const uint64_t r1 = m.ready_cycle(0, r0 + 12);
    REQUIRE(r1 != 0);
    REQUIRE(m.ready_cycle(1, r0 + 12) == r1);
    CHECK(m.release_cycle(0, 2) == r1 + 11);
    CHECK(m.release_cycle(1, 2) == r1 + 11);
    for (uint32_t s = 0; s < 2; ++s) {
        CHECK(m.sms[s]->stats.gbarrier_releases == 2u);
        CHECK(m.sms[s]->stats.gbarrier_ready_wait_cycles == 18u);
        CHECK(m.sms[s]->model->register_file().read(0, 0, 10) == 7u);
    }
    CHECK(m.machine->node().release_count() == 2u);
}

TEST_CASE("Soc seam: SMs arriving one cycle apart are released together off the later ready",
          "[multi_sm][gbarrier][timing]") {
    // SM 1's channel 0 is one cycle slower, so its load completes one cycle
    // after SM 0's. The grant waits on the later SM and reaches both pins on
    // the same cycle; the earlier SM is charged one more ready-wait cycle
    // than the later one. A join that released each SM off its own ready,
    // or ran the pipes of one SM only, would split the two consumption
    // cycles.
    const ConfigTweak slow_sm1 = [](SimConfig& c, uint32_t s) {
        if (s != 1) return;
        std::vector<uint32_t> lat = c.mem_channel_latencies();
        lat[0] += 1;
        c.mem_channel_latency_cycles = lat;
    };
    SECTION("the drain binds: ten cycles after the later ready") {
        // The barrier is picked while the load is outstanding, so the
        // arrival rank is already registered when the drain rises and the
        // drain is read straight into the export register — one rank fewer
        // than the arrival-bound eleven (the lone SM's ready + 4 against its
        // ready + 5, plus three ranks each way).
        Machine m(2, {LW(5, 1, 0), GBARRIER(), ADDI(10, 5, 1), ECALL()}, slow_sm1);
        m.run();
        REQUIRE(m.finished());
        const uint64_t r0 = m.ready_cycle(0);
        const uint64_t r1 = m.ready_cycle(1);
        REQUIRE(r0 != 0);
        REQUIRE(r1 == r0 + 1);
        CHECK(m.release_cycle(0, 1) == r1 + 10);
        CHECK(m.release_cycle(1, 1) == r1 + 10);
        CHECK(m.sms[1]->stats.gbarrier_ready_wait_cycles == 9u);
        CHECK(m.sms[0]->stats.gbarrier_ready_wait_cycles == 10u);
        CHECK(m.machine->node().release_count() == 1u);
    }
    SECTION("the arrival binds: eleven cycles after the later ready") {
        // A branch on the loaded value holds the barrier's pick until the
        // load has returned, so the drain is already high when each SM
        // arrives, one cycle apart.
        Machine m(2, {LW(5, 1, 0), BEQ(5, 5, 4), GBARRIER(), ADDI(10, 5, 1), ECALL()}, slow_sm1);
        m.run();
        REQUIRE(m.finished());
        const uint64_t r0 = m.ready_cycle(0);
        const uint64_t r1 = m.ready_cycle(1);
        REQUIRE(r0 != 0);
        REQUIRE(r1 == r0 + 1);
        CHECK(m.release_cycle(0, 1) == r1 + 11);
        CHECK(m.release_cycle(1, 1) == r1 + 11);
        CHECK(m.sms[1]->stats.gbarrier_ready_wait_cycles == 9u);
        CHECK(m.sms[0]->stats.gbarrier_ready_wait_cycles == 10u);
        CHECK(m.machine->node().release_count() == 1u);
    }
}

TEST_CASE("Soc seam: a posted write still in the seam holds the barrier; the join sees its idle a cycle late",
          "[multi_sm][gbarrier][timing][seam]") {
    // Each SM stores, then arrives. The SM's own drain counts the store done
    // once its transport handed it over, so the ready plane rises long before
    // the channel completes the write (write completion 40 cycles). The seam
    // is then the last term: its live idle first reads high after machine
    // cycle L (the splitter's posted count falling), the registered
    // `seam_far_idle_q` carries it to the node's join in L + 2, the node's
    // input rank, fire, broadcast and pin ranks follow, and the inbound pipe
    // delivers the grant in L + 8. A join that read the live seam term would
    // release in L + 7; one that ignored the seam would release at the
    // ready's + 11, before the store was in memory.
    const ConfigTweak slow_writes = [](SimConfig& c, uint32_t) {
        c.mem_channel_write_complete_cycles = 40;
    };
    Machine m(2, {SW(0, 1, 0), GBARRIER(), ADDI(10, 0, 7), ECALL()}, slow_writes);
    m.run();
    REQUIRE(m.finished());
    const uint64_t r = std::max(m.ready_cycle(0), m.ready_cycle(1));
    REQUIRE(r != 0);
    // The seam settles once per SM before the release (the store is the only
    // write), and the later of the two binds.
    uint64_t settle = 0;
    for (uint32_t s = 0; s < 2; ++s) {
        const uint64_t first_idle_after_ready =
            m.first(s, [](const Machine::Cycle& c, uint32_t i) { return c.port_idle[i]; }, r);
        REQUIRE(first_idle_after_ready != 0);
        settle = std::max(settle, first_idle_after_ready);
    }
    REQUIRE(settle + 8 > r + 11);  // the seam, not the ready, binds
    CHECK(m.release_cycle(0, 1) == settle + 8);
    CHECK(m.release_cycle(1, 1) == settle + 8);
    for (uint32_t s = 0; s < 2; ++s) CHECK(m.sms[s]->stats.gbarrier_releases == 1u);
}

// ---------------------------------------------------------------------------
// The DONE join
// ---------------------------------------------------------------------------

TEST_CASE("Soc seam: the DONE join stands three cycles after the last SM's DONE plane",
          "[multi_sm][done][timing]") {
    // No memory traffic: each SM's DONE plane and its seam idle coincide, so
    // the DONE plane's three outbound ranks bind. SM 1 runs a short loop so
    // the two SMs finish apart; the join waits on the later. Each SM's own
    // count runs from its launch pin (machine cycle 4), so a lone-SM
    // program of T ticks ends the launch at T + 6.
    Machine m(2, {CSRRS(6, isa::CSR_SM_ID), BEQ(6, 0, 0x10), ADDI(7, 0, 9), ADDI(7, 7, -1),
                  BNE(7, 0, -4), ECALL()});
    const uint64_t end = m.run();
    REQUIRE(m.finished());
    uint64_t last_done = 0;
    for (uint32_t s = 0; s < 2; ++s) {
        const uint64_t d =
            m.first(s, [](const Machine::Cycle& c, uint32_t i) { return c.sm_done[i] && c.port_idle[i]; });
        REQUIRE(d != 0);
        // The SM's own clock starts at its launch pin (machine cycle 4) and
        // stops on the cycle it finishes: d - 3 ticks.
        CHECK(m.sms[s]->timing->cycle_count() == d - 3);
        last_done = std::max(last_done, d);
    }
    REQUIRE(m.sms[1]->timing->cycle_count() > m.sms[0]->timing->cycle_count());
    CHECK(end == last_done + 3);
    CHECK(m.machine->cycle_count() == m.sms[1]->timing->cycle_count() + 6);
    // Negative space: the machine was still running the cycle before.
    CHECK(m.trace[m.trace.size() - 2].more);
}

TEST_CASE("Soc seam: when a posted write is last to complete, the DONE join is its registered idle",
          "[multi_sm][done][timing][seam]") {
    // SM 0 stores and retires at once; the write's completion (40 cycles)
    // outlasts its DONE plane's trip through the pipe. The seam's live idle
    // first reads high after cycle L, the registered term carries it into
    // the join in L + 2 — not L + 1, which a live term would give, and not
    // the DONE plane's own arrival, which would end the launch with the
    // store still outstanding. SM 1 has nothing in flight.
    const ConfigTweak slow_writes = [](SimConfig& c, uint32_t) {
        c.mem_channel_write_complete_cycles = 40;
    };
    Machine m(2, {CSRRS(6, isa::CSR_SM_ID), BNE(6, 0, 0x08), SW(0, 1, 0), ECALL()}, slow_writes);
    const uint64_t end = m.run();
    REQUIRE(m.finished());
    const uint64_t done0 = m.first(0, [](const Machine::Cycle& c, uint32_t i) { return c.sm_done[i]; });
    const uint64_t settle = seam_settles(m, 0);
    REQUIRE(done0 != 0);
    REQUIRE(settle != 0);
    REQUIRE(done0 + 3 < settle + 2);  // the seam, not the DONE plane, binds
    CHECK(end == settle + 2);
    // SM 0's own clock ran until its seam went idle (§6.5 at soc scope).
    CHECK(m.last_sm_tick(0) == settle);
}

// ---------------------------------------------------------------------------
// Panic
// ---------------------------------------------------------------------------

TEST_CASE("Soc seam: a non-faulting SM issues for seven cycles after the fault and is stopped on the eighth",
          "[multi_sm][panic][timing]") {
    // SM 0 EBREAKs; SM 1 spins forever. The fault, latched at issue in cycle
    // t, reports from t + 1, crosses the outbound pipe (t + 4), the CSR
    // registers PANICKED (its inhibit stands in t + 5) and the inbound pipe
    // delivers it to SM 1's pin in t + 8: SM 1 ticks through t + 7 and never
    // again. The launch ends only once SM 0 has drained and SM 1 is
    // inhibited — a spinning SM would otherwise hold the machine forever.
    Machine m(2, {CSRRS(6, isa::CSR_SM_ID), BNE(6, 0, 0x08), EBREAK(), BEQ(0, 0, 0)});
    const uint64_t end = m.run();
    REQUIRE(m.finished());
    const uint64_t t = m.first(0, [](const Machine::Cycle& c, uint32_t i) { return c.panicked[i]; });
    REQUIRE(t != 0);
    CHECK_FALSE(m.sms[1]->model->is_panicked());
    CHECK(m.last_sm_tick(1) == t + 7);
    // SM 0's drain ends where its own clock stops; the launch ends at the
    // later of that and SM 1's inhibit.
    const uint64_t sm0_end = m.sms[0]->timing->cycle_count() + 3;
    CHECK(end == std::max(t + 8, sm0_end));
    CHECK(m.machine->panicked_sm() == 0u);
}

TEST_CASE("Soc seam: a panic on the SM the barrier waits for halts the parked SM without a crossing",
          "[multi_sm][panic][gbarrier]") {
    // SM 0 parks at the grid barrier; SM 1 runs a short loop and faults
    // instead of arriving. The parked SM is inhibited eight cycles after the
    // fault like any other SM and never crosses the barrier — the launch
    // ends Panicked rather than waiting out a join that cannot complete.
    const std::vector<uint32_t> prog = {CSRRS(6, isa::CSR_SM_ID), BNE(6, 0, 0x0C), GBARRIER(),
                                        ECALL(), ADDI(7, 0, 12), ADDI(7, 7, -1), BNE(7, 0, -4),
                                        EBREAK()};
    Machine m(2, prog);
    const MultiSmMachine::Status st = m.machine->run(6000);
    CHECK(st == MultiSmMachine::Status::Panicked);
    CHECK(m.machine->panicked_sm() == 1u);
    CHECK(m.sms[0]->stats.gbarrier_releases == 0u);
    CHECK(m.sms[0]->model->is_warp_active(0));
    CHECK(m.sms[0]->stats.gbarrier_parked_cycles > 0u);

    Machine t(2, prog);
    t.run();
    REQUIRE(t.finished());
    const uint64_t fault = t.first(1, [](const Machine::Cycle& c, uint32_t i) { return c.panicked[i]; });
    REQUIRE(fault != 0);
    CHECK(t.last_sm_tick(0) == fault + 7);
    // Whatever the node does, no grant reaches SM 0's pin before its
    // inhibit: a grant decided at cycle f leaves the node's pin rank at
    // f + 2 and stands at the SM's pin at f + 5.
    for (const auto& c : t.trace) {
        if (c.node_releases != 0) {
            CAPTURE(c.cycle, fault);
            CHECK(c.cycle + 5 > fault + 7);
            break;
        }
    }
}

TEST_CASE("Soc seam: a panicked SM is not a retired SM to the grid-barrier join",
          "[multi_sm][panic][gbarrier]") {
    // §4.9.1's retired arm is §6.5's DONE (every warp retired AND drained);
    // §4.9.1 says a panic overrides the park and the barrier adds no escape
    // path. A faulting SM's panic drain empties its warps without retiring
    // them, so a join that read its inactive-and-drained planes as DONE
    // would fire an epoch release for the parked SMs of a halting machine —
    // an epoch boundary the program never reached, kept from being crossed
    // only by the inhibit outrunning the grant through the pipes.
    const std::vector<uint32_t> prog = {CSRRS(6, isa::CSR_SM_ID), BNE(6, 0, 0x0C), GBARRIER(),
                                        ECALL(), ADDI(7, 0, 12), ADDI(7, 7, -1), BNE(7, 0, -4),
                                        EBREAK()};
    Machine t(2, prog);
    t.run();
    REQUIRE(t.finished());
    const uint64_t fault = t.first(1, [](const Machine::Cycle& c, uint32_t i) { return c.panicked[i]; });
    REQUIRE(fault != 0);
    uint64_t fired = 0;
    for (const auto& c : t.trace) {
        if (c.node_releases != 0) {
            fired = c.cycle;
            break;
        }
    }
    CAPTURE(fault, fired);
    CHECK(t.machine->node().release_count() == 0u);
}

// ---------------------------------------------------------------------------
// A lone SM: the F2 path versus the bare attach
// ---------------------------------------------------------------------------

namespace {

SimConfig lone_config(const std::string& backend) {
    SimConfig c;
    c.num_sms = 1;
    c.num_warps = 1;
    c.start_pc = 0;
    c.kernel_args[0] = 0x100;
    c.memory_backend = backend;
    if (backend == "hbm_f2") {
        c.hbm_fabric_model = "axi_fixed";
        c.fpga_clock_mhz = 250.0;
        c.dram_clock_mhz = 900.0;
        c.axi_clock_mhz = 450.0;
    }
#ifdef DRAMSIM3_TEST_INI_PATH
    if (backend == "dramsim3") {
        c.dramsim3_config_path = DRAMSIM3_TEST_INI_PATH;
        c.dramsim3_output_dir = "/tmp/gpu_sim_test_soc_seam_dramsim3";
    }
#endif
    c.validate();
    return c;
}

// One SM built the way the runner builds a lone SM: the timing model owns
// its port (make_soc_memory_port() inside the constructor).
struct LoneSm {
    SimConfig config;
    std::shared_ptr<FlatMemory> memory;
    std::unique_ptr<FunctionalModel> model;
    Stats stats;
    std::unique_ptr<TimingModel> timing;

    LoneSm(const SimConfig& cfg, const std::vector<uint32_t>& program)
        : config(cfg), memory(std::make_shared<FlatMemory>(1u << 20)) {
        model = std::make_unique<FunctionalModel>(config, memory);
        for (size_t i = 0; i < program.size(); ++i) {
            model->instruction_memory().write(static_cast<uint32_t>(i), program[i]);
        }
        model->init_kernel(config);
        timing = std::make_unique<TimingModel>(config, *model, stats);
    }
    // The SM on its own clock: tick() until it reports done.
    uint64_t tick_to_end(int budget = 20000) {
        for (int i = 0; i < budget; ++i) {
            if (!timing->tick()) return timing->cycle_count();
        }
        return 0;
    }
};

} // namespace

TEST_CASE("Soc seam: a lone hbm_f2 SM runs as a one-SM machine from run()",
          "[multi_sm][hbm][launch][timing]") {
    SECTION("its count is the machine's: its own ticks plus the launch and DONE pipes") {
        // The same program on the SM's own clock (tick() to the end) and
        // through run(): run() adds the inbound pipe's three cycles before
        // the SM's first tick and the DONE plane's three after its last.
        const std::vector<uint32_t> prog = {ADDI(5, 0, 3), ADDI(5, 5, 4), ECALL()};
        LoneSm own(lone_config("hbm_f2"), prog);
        const uint64_t ticks = own.tick_to_end();
        REQUIRE(ticks != 0);
        LoneSm soc(lone_config("hbm_f2"), prog);
        CHECK(soc.timing->run(20000) == TimingModel::RunStatus::Finished);
        CHECK(soc.timing->cycle_count() == ticks + 6);
        CHECK(soc.stats.total_cycles == soc.timing->cycle_count());
    }
    SECTION("its grid barrier is the composition's: no node of its own, released at ready + 11") {
        LoneSm sm(lone_config("hbm_f2"), {GBARRIER(), ADDI(10, 0, 7), ECALL()});
        CHECK(sm.timing->current_self_gbar_node() == nullptr);
        CHECK(sm.timing->run(20000) == TimingModel::RunStatus::Finished);
        CHECK(sm.stats.gbarrier_releases == 1u);
        // Nine ready-wait cycles is the machine's join (the bare attach
        // charges three).
        CHECK(sm.stats.gbarrier_ready_wait_cycles == 9u);
        CHECK(sm.model->register_file().read(0, 0, 10) == 7u);
        CHECK(sm.stats.total_cycles == sm.timing->cycle_count());
    }
    SECTION("tick() alone is the SM's own clock: the composition owns the barrier join") {
        // Driven through tick() directly the SM has no node to release it —
        // the one-SM machine run() builds is the only join it has — so a
        // GBARRIER parks it for as long as it is ticked. Callers that drive a
        // lone hbm_f2 SM cycle by cycle must wrap it in a MultiSmMachine.
        LoneSm sm(lone_config("hbm_f2"), {GBARRIER(), ADDI(10, 0, 7), ECALL()});
        for (int i = 0; i < 2000; ++i) REQUIRE(sm.timing->tick());
        CHECK(sm.stats.gbarrier_releases == 0u);
        CHECK(sm.model->is_warp_active(0));
        CHECK(sm.timing->current_gbarrier_ready());
    }
}

TEST_CASE("Soc seam: a lone fixed-backend SM keeps the bare attach, its own node and its own count",
          "[multi_sm][gbarrier][single_sm]") {
    // Single-SM parity with the bare sm_top harness: no link, no pipes, the
    // self-release at the node's ready + 5 (three ready-wait cycles), and
    // run() reporting the SM's own clock.
    const std::vector<uint32_t> prog = {GBARRIER(), ADDI(10, 0, 7), ECALL()};
    LoneSm own(lone_config("fixed"), prog);
    CHECK(own.timing->current_self_gbar_node() != nullptr);
    const uint64_t ticks = own.tick_to_end();
    REQUIRE(ticks != 0);
    CHECK(own.stats.gbarrier_ready_wait_cycles == 3u);

    LoneSm via_run(lone_config("fixed"), prog);
    CHECK(via_run.timing->run(20000) == TimingModel::RunStatus::Finished);
    CHECK(via_run.timing->cycle_count() == ticks);
    CHECK(via_run.stats.total_cycles == ticks);
    CHECK(via_run.stats.gbarrier_ready_wait_cycles == 3u);
}

#if defined(GPU_SIM_USE_DRAMSIM3) && defined(DRAMSIM3_TEST_INI_PATH)
TEST_CASE("Soc seam: a lone dramsim3 SM keeps the bare attach and its own node",
          "[multi_sm][gbarrier][single_sm][dramsim3]") {
    const std::vector<uint32_t> prog = {GBARRIER(), ADDI(10, 0, 7), ECALL()};
    LoneSm own(lone_config("dramsim3"), prog);
    CHECK(own.timing->current_self_gbar_node() != nullptr);
    const uint64_t ticks = own.tick_to_end();
    REQUIRE(ticks != 0);
    CHECK(own.stats.gbarrier_ready_wait_cycles == 3u);
    LoneSm via_run(lone_config("dramsim3"), prog);
    CHECK(via_run.timing->run(20000) == TimingModel::RunStatus::Finished);
    CHECK(via_run.timing->cycle_count() == ticks);
}
#endif
