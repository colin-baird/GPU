// The F2 HBM memory path (memory_backend "hbm_f2", spec §5.6.2's simulator
// mirror), pinned against hand-derived cycle counts from the RTL's numbers:
//   * the two-clock time base — 250 : 450 MHz is 9 : 5, coincident edges do
//     not count toward a crossing;
//   * a lone read's schedule: request rank, bridge acceptance, the AR
//     crossing (4 AXI edges + phase), the register slice, the slave's
//     latency, four R beats at one per AXI tick, the response crossing (4 SM
//     edges + phase, one beat per cycle), the completion the cycle after the
//     last beat — 24 cycles on the bare bridge with a slice, 23 without,
//     27 behind the splitter;
//   * the AR crossing's writer-side full flag: four pushes fill it and the
//     slot frees three SM edges after the AXI side's RAM read;
//   * a write burst's four beats at one per cycle, its BRESP crossing back
//     as one write completion, and the posted-write count falling with it;
//   * the same-address read-after-write hold until that BRESP;
//   * the slice map, both policies, and the 34-bit address extension;
//   * the DRAM completion demux across ports of two SMs;
//   * configuration: validation, the hbm_f2 clock defaults, and the
//     untouched fixed/dramsim3 defaults.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/hbm_f2.h"
#include "gpu_sim/timing/mem_port_splitter.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

using namespace gpu_sim;

namespace {

SimConfig hbm_config(const char* model, uint32_t num_sms = 1, const char* tag = "t") {
    SimConfig c;
    c.memory_backend = "hbm_f2";
    c.hbm_fabric_model = model;
    c.num_sms = num_sms;
    c.fpga_clock_mhz = 250.0;
    c.dram_clock_mhz = 900.0;
    c.axi_clock_mhz = 450.0;
    c.dramsim3_output_dir = std::string("/tmp/gpu_sim_hbm_f2_test_") + tag;
    c.validate();
    return c;
}

// The bare bridge: one channel on its own fabric, the fabric stepped after
// the channel each cycle — the position the splitter steps it at.
struct ChannelBench {
    Stats stats;
    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> acks;
    std::shared_ptr<HbmFabric> fabric;
    std::unique_ptr<HbmF2Channel> ch;
    uint64_t cycle = 0;

    explicit ChannelBench(const SimConfig& cfg, uint32_t port = 0)
        : fabric(std::make_shared<HbmFabric>(cfg)) {
        const uint32_t nch = cfg.hbm_channels_per_sm;
        ch = std::make_unique<HbmF2Channel>(fabric, port,
                                            hbm_slice_base(cfg, port / nch, port % nch),
                                            stats);
        ch->set_response_queues(&responses, &acks);
    }
    void step() {
        ch->evaluate();
        ch->commit();
        responses.commit();
        acks.commit();
        fabric->tick_after_sm_cycle();
        cycle++;
    }
    bool take_response(MemoryResponse& out) {
        if (!ch->current_has_response()) return false;
        out = ch->current_response_front();
        ch->stage_response_pop();
        return true;
    }
    bool take_ack() {
        if (!ch->current_has_write_ack()) return false;
        ch->stage_write_ack_pop();
        return true;
    }
    uint64_t read_visible_cycle(uint32_t line, uint32_t id, int limit = 400) {
        ch->set_next_read_request(line, id);
        for (int i = 0; i < limit; ++i) {
            step();
            MemoryResponse r;
            if (take_response(r)) {
                REQUIRE(r.line_addr == line);
                REQUIRE(r.mshr_id == id);
                return cycle;
            }
        }
        FAIL("read never completed");
        return 0;
    }
};

// The production shape: the factory's splitter over four channels.
struct SplitBench {
    Stats stats;
    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> acks;
    std::unique_ptr<ExternalMemoryInterface> mem;
    uint64_t cycle = 0;

    explicit SplitBench(const SimConfig& cfg) : mem(make_external_memory(cfg, stats)) {
        mem->set_response_queues(&responses, &acks);
    }
    void step() {
        mem->evaluate();
        mem->commit();
        responses.commit();
        acks.commit();
        cycle++;
    }
    bool take_response(MemoryResponse& out) {
        if (!mem->current_has_response()) return false;
        out = mem->current_response_front();
        mem->stage_response_pop();
        return true;
    }
    bool take_ack() {
        if (!mem->current_has_write_ack()) return false;
        mem->stage_write_ack_pop();
        return true;
    }
};

} // namespace

TEST_CASE("HbmF2: the two-clock time base is 9 : 5 and coincident edges do not count",
          "[hbm_f2][clock]") {
    const SimConfig cfg = hbm_config("axi_fixed");
    const HbmF2Params p = HbmF2Params::from_config(cfg);
    CHECK(p.sm_period == 9);
    CHECK(p.axi_period == 5);
    CHECK(p.dram_per_axi == Approx(2.0));
    // SM edge at 9: AXI ticks end at 5, 10, ... -> tick 1 is the first after.
    CHECK(p.first_axi_tick_after(1) == 1);
    // SM edge at 45 coincides with the end of AXI tick 8 (time 45): not
    // counted, so tick 9 is the first strictly after.
    CHECK(p.first_axi_tick_after(5) == 9);
    // AXI tick 3 ends at 20: SM cycle 3 (ends 27) is the first after; AXI
    // tick 8 ends at 45 = the end of SM cycle 5: cycle 6 is the first after.
    CHECK(p.first_sm_cycle_after(3) == 3);
    CHECK(p.first_sm_cycle_after(8) == 6);
    CHECK(p.num_ports == 4);
    CHECK(p.beats == 4);
}

TEST_CASE("HbmF2: a lone read lands at the hand-derived cycle on the bare bridge",
          "[hbm_f2][timing]") {
    // Request staged before step 1; at the face in cycle 2; AR pushed at the
    // edge ending cycle 2 (time 18): first AXI tick after = 3, RAM read at
    // 5, head at 7 (popped), slice -> the slave accepts at 8, first R beat
    // 17 + 1 ticks later at 26, beats at 26..29, slice -> pushed at 27..30
    // (times 140..155): SM-side heads at cycles 20, 21, 22 (own 21 behind
    // the beat before) and 23; completion staged in 24 — visible at 24.
    ChannelBench b(hbm_config("axi_fixed"));
    CHECK(b.read_visible_cycle(5, 2) == 24);
    CHECK(b.stats.external_memory_reads == 1);
    CHECK(b.stats.hbm_pc_reads[0] == 1);
    CHECK(b.stats.hbm_pc_beats[0] == 4);
    CHECK(b.stats.hbm_bridge_stall_cycles == 0);
    b.step();  // the popped completion leaves the queue at this commit
    CHECK(b.ch->is_idle());
    // Without the register slices (the Verilated CL core's wiring) the AR
    // reaches the slave at 7 and the beats push at 25..28 (times 130..145):
    // heads at 19, 20 (the edge at 135 coincides with cycle 15's), 21, 22;
    // completion visible at 23.
    SimConfig unsliced = hbm_config("axi_fixed");
    unsliced.hbm_reg_slice_axi = 0;
    unsliced.validate();
    ChannelBench u(unsliced);
    CHECK(u.read_visible_cycle(5, 2) == 23);
}

TEST_CASE("HbmF2: the per-channel slave latency applies per channel",
          "[hbm_f2][timing]") {
    // Channel c's slave answers 7 * c AXI ticks later; 7 ticks are 35 time
    // units, 3.9 SM cycles, so the completion moves by 4 cycles per channel
    // up to the phase the edges allow.
    std::vector<uint64_t> seen;
    for (uint32_t c = 0; c < 4; ++c) {
        ChannelBench b(hbm_config("axi_fixed"), c);
        seen.push_back(b.read_visible_cycle(5, c));
    }
    CHECK(seen[0] == 24);
    CHECK(seen[1] == 28);
    CHECK(seen[2] == 32);
    CHECK(seen[3] == 36);
}

TEST_CASE("HbmF2: the end-to-end read through the factory's splitter costs +1 and +2",
          "[hbm_f2][timing][splitter]") {
    const SimConfig cfg = hbm_config("axi_fixed");
    SplitBench b(cfg);
    b.mem->set_next_read_request(5, 2);
    uint64_t seen = 0;
    for (int i = 0; i < 200 && seen == 0; ++i) {
        b.step();
        MemoryResponse r;
        if (b.take_response(r)) {
            CHECK(r.line_addr == 5);
            CHECK(r.mshr_id == 2);
            seen = b.cycle;
        }
    }
    CHECK(seen == 27);
    // A read to the same channel presented back to back streams out four
    // beats behind the first.
    SplitBench b2(cfg);
    b2.mem->set_next_read_request(5, 0);
    b2.step();
    b2.mem->set_next_read_request(6, 1);
    std::vector<uint64_t> at;
    for (int i = 0; i < 200 && at.size() < 2; ++i) {
        b2.step();
        MemoryResponse r;
        if (b2.take_response(r)) at.push_back(b2.cycle);
    }
    REQUIRE(at.size() == 2);
    CHECK(at[0] == 27);
    CHECK(at[1] == 31);
}

TEST_CASE("HbmF2: the AR crossing's writer-side full flag is stale by three SM edges",
          "[hbm_f2][crossing]") {
    // Four ARs pushed at the edges ending cycles 1..4 with the AXI side
    // never ticked: the registered flag counts pushes through the previous
    // edge, so it stands in cycle 5 and not in cycle 4.
    const SimConfig cfg = hbm_config("axi_fixed");
    HbmFabric fabric(cfg);
    HbmArCmd cmd;
    for (uint64_t c = 1; c <= 4; ++c) fabric.push_ar(0, cmd, c);
    CHECK_FALSE(fabric.current_ar_full(0, 4));
    CHECK(fabric.current_ar_full(0, 5));
    // Now the AXI side runs: entry 1's RAM read issues at tick 3 (its first
    // tick after the push at time 9 is 1, plus the two synchronizer edges),
    // whose edge is time 20; the writer sees the slot free once three SM
    // edges have passed it — the flag computed at the edge ending cycle 5
    // (time 45) reads a pointer image from before time 27, so the flag
    // still stands in cycle 5 and falls in cycle 6.
    for (int i = 0; i < 6; ++i) fabric.tick_after_sm_cycle();
    CHECK(fabric.current_ar_full(0, 5));
    CHECK_FALSE(fabric.current_ar_full(0, 6));
}

TEST_CASE("HbmF2: a write burst's four beats cross, BRESP comes back as one completion",
          "[hbm_f2][writes]") {
    // Write at the face in cycle 2: AW and beat 0 pushed at 18, beats 1..3
    // at 27, 36, 45. Each crosses on its own: heads at AXI ticks 7, 9, 11,
    // 13, the slice makes the slave see them at 8, 10, 12, 14. The burst
    // completes at 14, BRESP 2 ticks later at 16, the slice pushes it at 17
    // (time 90, coincident with cycle 10's edge): head in cycle 11 + 4 =
    // 15 — the wr_complete pulse of cycle 15, whose ack the channel stages
    // in 14 so the splitter's counter falls at 15's edge.
    ChannelBench b(hbm_config("axi_fixed"));
    b.ch->set_next_write_request(9);
    uint64_t ack_at = 0;
    for (int i = 0; i < 60 && ack_at == 0; ++i) {
        b.step();
        if (b.take_ack()) ack_at = b.cycle;
    }
    CHECK(ack_at == 14);
    CHECK(b.ch->current_outstanding_writes() == 1);
    b.step();
    CHECK(b.ch->current_outstanding_writes() == 0);
    CHECK(b.ch->is_idle());
    CHECK(b.stats.external_memory_writes == 1);
    CHECK(b.stats.hbm_pc_writes[0] == 1);
    // Two writes back to back: the second burst's beats follow the first's
    // (cycles 6..9, pushed at 54..81). Its AW and beats cross at ticks 10,
    // 12, 14, 16 (RAM reads 12, 14, 16, 18; heads 14, 16, 18, 20), the slave
    // sees the last beat at 21, BRESP at 23, pushed at 24 (time 125): head
    // in cycle 14 + 4 = 18, ack staged in 17 — three cycles after the
    // first, not four: four SM cycles are 7.2 AXI ticks, and the second
    // burst's edges fall on the phase that loses one.
    ChannelBench b2(hbm_config("axi_fixed"));
    b2.ch->set_next_write_request(9);
    b2.step();
    b2.ch->set_next_write_request(10);
    std::vector<uint64_t> acks;
    for (int i = 0; i < 60 && acks.size() < 2; ++i) {
        b2.step();
        if (b2.take_ack()) acks.push_back(b2.cycle);
    }
    REQUIRE(acks.size() == 2);
    CHECK(acks[0] == 14);
    CHECK(acks[1] == 17);
}

TEST_CASE("HbmF2: the face-occupancy stall lets the splitter present bursts back to back",
          "[hbm_f2][writes][splitter]") {
    // Behind the splitter the first burst stands at the face in cycles
    // 3..6 (AW pushed at 27; beats at 27, 36, 45, 54 -> RAM reads 7, 9,
    // 11, 12; heads 9, 11, 13, 14; the slave's last beat at 15, BRESP 17,
    // pushed at 18 = time 95: head in cycle 15, ack staged 14, forwarded
    // by the splitter in 15). The second is forwarded in cycle 3 — the
    // stall the splitter reads holds a write only while the face would
    // still be busy at its presentation cycle — reaches the channel in 4
    // and follows the first's beats at 7..10 (pushes 63..90: heads 16, 18,
    // 20, 22; last beat at the slave 23, BRESP 25, pushed at 26 = time 135,
    // coincident with cycle 15's edge: head in cycle 20, ack staged 19,
    // forwarded in 20).
    SplitBench b(hbm_config("axi_fixed"));
    b.mem->set_next_write_request(9);
    b.step();
    b.mem->set_next_write_request(10);
    std::vector<uint64_t> acks;
    for (int i = 0; i < 80 && acks.size() < 2; ++i) {
        b.step();
        if (b.take_ack()) acks.push_back(b.cycle);
    }
    REQUIRE(acks.size() == 2);
    CHECK(acks[0] == 15);
    CHECK(acks[1] == 20);
    CHECK(b.mem->current_port_idle());
}

TEST_CASE("HbmF2: the RAW ring holds a same-line read until the write's BRESP",
          "[hbm_f2][raw]") {
    ChannelBench b(hbm_config("axi_fixed"));
    b.ch->set_next_write_request(9);
    b.step();
    b.step();
    // The read reaches the channel in cycle 4 behind the write burst that
    // holds the face through cycle 5, stands at the face from cycle 6 with
    // the write's tag in the ring, and is refused every cycle until the
    // ring pops at the BRESP's edge (cycle 15): ten held cycles, accepted
    // in 16.
    b.ch->set_next_read_request(9, 1);
    uint64_t ack_at = 0;
    uint64_t resp_at = 0;
    for (int i = 0; i < 100 && (ack_at == 0 || resp_at == 0); ++i) {
        b.step();
        if (b.take_ack()) ack_at = b.cycle;
        MemoryResponse r;
        if (b.take_response(r)) resp_at = b.cycle;
    }
    REQUIRE(ack_at != 0);
    REQUIRE(resp_at != 0);
    CHECK(ack_at == 14);
    CHECK(b.stats.hbm_bridge_raw_hold_cycles == 10);  // cycles 6..15
    CHECK(b.stats.hbm_bridge_stall_cycles == 10);
    // Accepted at 16 instead of 2: the completion moves by exactly 14.
    CHECK(resp_at == 24 + 14);
    // A read to another line is not held: it is accepted the cycle after
    // the burst's last beat, at 6, four cycles after the lone read's 2.
    ChannelBench c(hbm_config("axi_fixed"));
    c.ch->set_next_write_request(9);
    c.step();
    c.step();
    c.ch->set_next_read_request(10, 1);
    uint64_t other_at = 0;
    for (int i = 0; i < 100 && other_at == 0; ++i) {
        c.step();
        c.take_ack();
        MemoryResponse r;
        if (c.take_response(r)) other_at = c.cycle;
    }
    CHECK(c.stats.hbm_bridge_raw_hold_cycles == 0);
    CHECK(c.stats.hbm_bridge_stall_cycles == 0);
    CHECK(other_at == 24 + 4);
}

TEST_CASE("HbmF2: the slice map places both halves of a channel", "[hbm_f2][address]") {
    SimConfig cfg = hbm_config("axi_fixed", 3);
    // Local at three SMs: slice 0 (channel 0, lower half) is shared on the
    // first unowned pseudo-channel, 12; every other lower half is private on
    // 4s + c; the upper halves are shared on 13..16.
    CHECK(hbm_slice_base(cfg, 0, 0) == std::array<uint32_t, 2>{12, 13});
    CHECK(hbm_slice_base(cfg, 2, 0) == std::array<uint32_t, 2>{12, 13});
    CHECK(hbm_slice_base(cfg, 2, 1) == std::array<uint32_t, 2>{9, 14});
    CHECK(hbm_slice_base(cfg, 1, 3) == std::array<uint32_t, 2>{7, 16});
    // Six SMs: the shared slices sit on 24.. (the deployment shape).
    SimConfig six = hbm_config("axi_fixed", 6);
    CHECK(hbm_slice_base(six, 5, 0) == std::array<uint32_t, 2>{24, 25});
    CHECK(hbm_slice_base(six, 5, 3) == std::array<uint32_t, 2>{23, 28});
    // Eight SMs own every segment, so the shared slices wrap onto SM 0's.
    SimConfig eight = hbm_config("axi_fixed", 8);
    CHECK(hbm_slice_base(eight, 7, 0) == std::array<uint32_t, 2>{0, 1});
    // A lone SM shares with nobody: local == identity.
    SimConfig one = hbm_config("axi_fixed", 1);
    CHECK(hbm_slice_base(one, 0, 2) == std::array<uint32_t, 2>{2, 6});
    cfg.hbm_slice_map = "identity";
    cfg.validate();
    CHECK(hbm_slice_base(cfg, 2, 1) == std::array<uint32_t, 2>{1, 5});
    CHECK(hbm_slice_base(cfg, 0, 3) == std::array<uint32_t, 2>{3, 7});
    // The extension: {slice_base[addr[31]], addr[28:0]}.
    ChannelBench b(hbm_config("axi_fixed", 3), 9);  // SM 2, channel 1 -> PC 9 / 14
    const uint32_t low_line = 0x1000u / 128u;
    const uint32_t high_line = 0x80001000u / 128u;
    CHECK(b.ch->axi_address_of(low_line) == ((uint64_t{9} << 29) | 0x1000u));
    CHECK(b.ch->axi_address_of(high_line) == ((uint64_t{14} << 29) | 0x1000u));
    CHECK(b.fabric->pseudo_channel_of(b.ch->axi_address_of(low_line)) == 9);
    // Port 9 sits in crossbar segment 2 with pseudo-channels 8..11: local.
    CHECK_FALSE(b.fabric->current_is_nonlocal(9, b.ch->axi_address_of(low_line)));
    CHECK(b.fabric->current_is_nonlocal(9, uint64_t{3} << 29));
    // Under the identity map SM 2's channel 1 lands on pseudo-channel 1,
    // outside its segment: every access is non-local.
    SimConfig ident = hbm_config("axi_fixed", 3);
    ident.hbm_slice_map = "identity";
    ident.validate();
    ChannelBench i(ident, 9);
    i.read_visible_cycle(low_line, 0);
    CHECK(i.stats.hbm_pc_reads[1] == 1);
    CHECK(i.stats.hbm_nonlocal_accesses == 1);
}

TEST_CASE("HbmF2: the non-local penalty delays a command on the way to the IP",
          "[hbm_f2][address][timing]") {
    // Port 9 is channel 1 (its slave answers 7 ticks later than channel
    // 0's: 28 for a lone read); nine penalty ticks are 45 time units,
    // exactly five SM cycles, so the phase is preserved and the read lands
    // five cycles later.
    SimConfig cfg = hbm_config("axi_fixed", 3);
    cfg.hbm_slice_map = "identity";
    cfg.hbm_xbar_nonlocal_penalty_axi = 9;
    cfg.validate();
    ChannelBench b(cfg, 9);
    CHECK(b.read_visible_cycle(5, 0) == 28 + 5);
}

#ifdef GPU_SIM_USE_DRAMSIM3
TEST_CASE("HbmFabric: DRAM completions are demuxed to the port that issued them",
          "[hbm_f2][dramsim3]") {
    // Two SMs, the local map, a PRIVATE channel: SM 0 channel 1 is port 1 on
    // pseudo-channel 1, SM 1 channel 1 is port 5 on pseudo-channel 5. Both
    // read the same SM-local line at once; each gets its own completion, and
    // the traffic census attributes one read to each pseudo-channel.
    SimConfig cfg = hbm_config("dramsim3", 2, "demux");
    cfg.hbm_dram_channels = 16;  // slice 0 is shared on pseudo-channel 8
    cfg.validate();
    auto fabric = std::make_shared<HbmFabric>(cfg);
    Stats s0;
    Stats s1;
    RegFifo<MemoryResponse> r0;
    RegFifo<MemoryResponse> r1;
    RegFifo<MemoryResponse> a0;
    RegFifo<MemoryResponse> a1;
    HbmF2Channel c0(fabric, 1, hbm_slice_base(cfg, 0, 1), s0);
    HbmF2Channel c1(fabric, 5, hbm_slice_base(cfg, 1, 1), s1);
    c0.set_response_queues(&r0, &a0);
    c1.set_response_queues(&r1, &a1);
    c0.set_next_read_request(77, 3);
    c1.set_next_read_request(77, 5);
    uint64_t seen0 = 0;
    uint64_t seen1 = 0;
    for (int cycle = 1; cycle <= 600 && (seen0 == 0 || seen1 == 0); ++cycle) {
        c0.evaluate();
        c1.evaluate();
        c0.commit();
        c1.commit();
        r0.commit();
        r1.commit();
        a0.commit();
        a1.commit();
        fabric->tick_after_sm_cycle();
        if (seen0 == 0 && c0.current_has_response()) {
            CHECK(c0.current_response_front().mshr_id == 3);
            seen0 = static_cast<uint64_t>(cycle);
        }
        if (seen1 == 0 && c1.current_has_response()) {
            CHECK(c1.current_response_front().mshr_id == 5);
            seen1 = static_cast<uint64_t>(cycle);
        }
    }
    REQUIRE(seen0 != 0);
    REQUIRE(seen1 != 0);
    // Past the crossings and slices (the fixed-slave path's 24 less its 18
    // ticks of slave latency) the DRAM engine's own read costs at least the
    // ACT + CAS + burst of the ini.
    CHECK(seen0 > 14);
    CHECK(seen0 == seen1);
    CHECK(fabric->pc_traffic()[1].reads == 1);
    CHECK(fabric->pc_traffic()[5].reads == 1);
    CHECK(fabric->pc_traffic()[1].beats == 4);
    CHECK(s0.hbm_pc_reads[1] == 1);
    CHECK(s1.hbm_pc_reads[5] == 1);
    CHECK(fabric->dram_ticks() == 2 * fabric->axi_ticks());
}

TEST_CASE("HbmF2: the factory builds the splitter at one SM and a DRAM fabric per port set",
          "[hbm_f2][dramsim3][factory]") {
    SimConfig cfg = hbm_config("dramsim3", 1, "factory");
    cfg.hbm_dram_channels = 4;
    cfg.validate();
    Stats stats;
    auto mem = make_external_memory(cfg, stats);
    auto* splitter = dynamic_cast<MemPortSplitter*>(mem.get());
    REQUIRE(splitter != nullptr);
    CHECK(splitter->num_channels() == 4);
    CHECK(splitter->fabric() != nullptr);
    for (uint32_t c = 0; c < 4; ++c) {
        auto* ch = dynamic_cast<HbmF2Channel*>(&splitter->channel(c));
        REQUIRE(ch != nullptr);
        CHECK(ch->port() == c);
    }
}
#endif

TEST_CASE("HbmF2: configuration — validation and the hbm_f2 clock defaults", "[hbm_f2][config]") {
    SimConfig c;
    CHECK(c.memory_backend == "fixed");
    CHECK(c.fpga_clock_mhz == Approx(150.0));
    CHECK(c.dram_clock_mhz == Approx(400.0));
    CHECK(c.axi_clock_mhz == Approx(450.0));
    CHECK(c.hbm_channels_per_sm == 4);
    CHECK(c.hbm_ch_sel_lsb == 29);
    CHECK(c.hbm_slice_map == "local");
    CHECK(c.hbm_dram_channels == 32);
    CHECK(c.hbm_reg_slice_axi == 1);
    CHECK(c.hbm_xbar_nonlocal_penalty_axi == 0);
    CHECK_FALSE(c.hbm_config_path.empty());

    // Naming the backend on the command line sets the deployment clocks...
    {
        SimConfig d;
        std::vector<std::string> args = {"prog", "--memory-backend=hbm_f2"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        d.apply_cli_overrides(static_cast<int>(argv.size()), argv.data());
        CHECK(d.fpga_clock_mhz == Approx(250.0));
        CHECK(d.dram_clock_mhz == Approx(900.0));
        REQUIRE_NOTHROW(d.validate());
    }
    // ...unless a clock is named alongside it.
    {
        SimConfig d;
        std::vector<std::string> args = {"prog", "--fpga-clock-mhz=150",
                                         "--memory-backend=hbm_f2", "--hbm-slice-map=identity",
                                         "--hbm-fabric-model=axi_fixed",
                                         "--hbm-xbar-nonlocal-penalty-axi=7"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        d.apply_cli_overrides(static_cast<int>(argv.size()), argv.data());
        CHECK(d.fpga_clock_mhz == Approx(150.0));
        CHECK(d.dram_clock_mhz == Approx(900.0));
        CHECK(d.hbm_slice_map == "identity");
        CHECK(d.hbm_fabric_model == "axi_fixed");
        CHECK(d.hbm_xbar_nonlocal_penalty_axi == 7);
    }
    // The other backends keep their own defaults.
    {
        SimConfig d;
        std::vector<std::string> args = {"prog", "--memory-backend=dramsim3"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        d.apply_cli_overrides(static_cast<int>(argv.size()), argv.data());
        CHECK(d.fpga_clock_mhz == Approx(150.0));
        CHECK(d.dram_clock_mhz == Approx(400.0));
    }
    // Validation.
    {
        SimConfig d = hbm_config("axi_fixed");
        d.hbm_slice_map = "elsewhere";
        CHECK_THROWS_AS(d.validate(), std::invalid_argument);
        d = hbm_config("axi_fixed");
        d.hbm_fabric_model = "magic";
        CHECK_THROWS_AS(d.validate(), std::invalid_argument);
        d = hbm_config("axi_fixed");
        d.hbm_dram_channels = 3;
        CHECK_THROWS_AS(d.validate(), std::invalid_argument);
        // Only ADDRESSABLE slices bind the engine's channel count: at the
        // 64 MB default footprint eight SMs touch slice 0 alone (shared on
        // pseudo-channel 0), but a footprint reaching channel 3's lower slice
        // (1.5 GB and up) names SM 7's pseudo-channel 31.
        d = hbm_config("axi_fixed", 8);
        d.hbm_dram_channels = 16;
        d.validate();
        d.external_memory_size_bytes = 0x60000080u;
        CHECK_THROWS_AS(d.validate(), std::invalid_argument);
        d.hbm_dram_channels = 32;
        d.validate();
        // Six SMs share slice 0 on pseudo-channel 24, so even the default
        // footprint needs the whole device.
        d = hbm_config("axi_fixed", 6);
        d.hbm_dram_channels = 16;
        CHECK_THROWS_AS(d.validate(), std::invalid_argument);
        d.hbm_dram_channels = 32;
        d.validate();
        // The local map is defined at the slice grain: a striped multi-SM
        // footprint cannot share slice 0 and is refused.
        d = hbm_config("axi_fixed", 2);
        d.hbm_ch_sel_lsb = 12;
        CHECK_THROWS_AS(d.validate(), std::invalid_argument);
        d.hbm_slice_map = "identity";
        d.validate();
        d = hbm_config("axi_fixed");
        d.hbm_reg_slice_axi = 2;
        CHECK_THROWS_AS(d.validate(), std::invalid_argument);
        d = hbm_config("axi_fixed");
        d.hbm_ch_sel_lsb = 3;
        CHECK_THROWS_AS(d.validate(), std::invalid_argument);
        d = hbm_config("axi_fixed");
        d.axi_clock_mhz = 0.0;
        CHECK_THROWS_AS(d.validate(), std::invalid_argument);
    }
}
