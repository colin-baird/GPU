// The F2 HBM memory path (memory_backend "hbm_f2", spec §5.6.2's simulator
// mirror), pinned against hand-derived cycle counts from the RTL's numbers:
//   * the two-clock time base — 250 : 450 MHz is 9 : 5, coincident edges do
//     not count toward a crossing;
//   * a lone read's schedule: request rank, bridge acceptance, the AR
//     crossing (fifo_async's 5 AXI edges + phase: 2 synchronizer edges, the
//     registered non-empty edge, the RAM read, the head capture), the
//     register slice, the slave's latency, four R beats at one per AXI tick,
//     the response crossing (5 SM edges + phase, one beat per cycle), the
//     completion the cycle after the last beat — 26 cycles on the bare
//     bridge with a slice, 25 without, 29 behind the splitter;
//   * the AR crossing's writer-side full flag: four pushes fill it and the
//     slot frees three SM edges after the AXI side's RAM read;
//   * a write burst's four beats at one per cycle, its BRESP crossing back
//     as one write completion, and the posted-write count falling with it;
//   * the same-address read-after-write hold until that BRESP;
//   * the slice map, both policies, and the 34-bit address extension;
//   * the DRAM completion demux across ports of two SMs;
//   * configuration: validation, the hbm_f2 clock defaults, and the
//     untouched fixed/dramsim3 defaults;
//   * the crossings' sustained rates: one AR per AXI tick, one R beat and
//     one B per SM cycle after the first;
//   * the controller latencies' scope: hbm_ip_read_latency_axi and the
//     write-response latency move only the DRAM fabric, each only its own
//     path;
//   * the HBM IP's switch: the distance law (2d - 1, +9 across the
//     stacks) and its absence under axi_fixed, the AR/AW path pipelining
//     non-local commands at one per tick while keeping a port's order, the
//     lateral links (the R link's two ticks per beat, the W link's two per
//     beat plus two per burst, a pair's alternation, independence across
//     pairs, directions and local masters, the 50 % / 40 % sustained rates
//     and a converging pseudo-channel's ceiling), and the stall-tick
//     counter's path into each SM's Stats.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/hbm_f2.h"
#include "gpu_sim/timing/mem_port_splitter.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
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
    // edge ending cycle 2 (time 18): first AXI tick after = 3, the two
    // synchronizer edges and the registered non-empty edge put the RAM read
    // at 6, head at 8 (popped), slice -> the slave accepts at 9, first R
    // beat 17 + 1 ticks later at 27, beats at 27..30, slice -> pushed at
    // 28..31 (times 145..160): first SM cycle after = 17, 17, 18, 18, so
    // SM-side heads at cycles 22, 23 (own 22 behind the beat before), 24
    // (own 23) and 25 (own 23); completion staged in 26 — visible at 26.
    ChannelBench b(hbm_config("axi_fixed"));
    CHECK(b.read_visible_cycle(5, 2) == 26);
    CHECK(b.stats.external_memory_reads == 1);
    CHECK(b.stats.hbm_pc_reads[0] == 1);
    CHECK(b.stats.hbm_pc_beats[0] == 4);
    CHECK(b.stats.hbm_bridge_stall_cycles == 0);
    b.step();  // the popped completion leaves the queue at this commit
    CHECK(b.ch->is_idle());
    // Without the register slices (the Verilated CL core's wiring) the AR
    // reaches the slave at its head, 8, and the beats push at 26..29 (times
    // 135..150): first SM cycle after = 16 (the edge at 135 coincides with
    // cycle 15's), 16, 17, 17, so heads at 21, 22, 23, 24; completion
    // visible at 25.
    SimConfig unsliced = hbm_config("axi_fixed");
    unsliced.hbm_reg_slice_axi = 0;
    unsliced.validate();
    ChannelBench u(unsliced);
    CHECK(u.read_visible_cycle(5, 2) == 25);
}

TEST_CASE("HbmF2: the per-channel slave latency applies per channel",
          "[hbm_f2][timing]") {
    // Channel c's slave answers 7 * c AXI ticks later; 7 ticks are 35 time
    // units, 3.9 SM cycles, so the completion moves by 4 cycles per channel
    // up to the phase the edges allow. From the lone read's acceptance at 9:
    // c = 1 pushes its beats at 35..38 (times 180..195; the edge at 180
    // coincides with cycle 20's), heads 26..29, visible 30; c = 2 at 42..45
    // (times 215..230; 225 coincides with cycle 25's), first cycles after
    // 24, 25, 26, 26, heads 29, 30, 31, 32, visible 33; c = 3 at 49..52
    // (times 250..265), heads 33, 34, 35, 36, visible 37.
    std::vector<uint64_t> seen;
    for (uint32_t c = 0; c < 4; ++c) {
        ChannelBench b(hbm_config("axi_fixed"), c);
        seen.push_back(b.read_visible_cycle(5, c));
    }
    CHECK(seen[0] == 26);
    CHECK(seen[1] == 30);
    CHECK(seen[2] == 33);
    CHECK(seen[3] == 37);
}

TEST_CASE("HbmF2: the end-to-end read through the factory's splitter costs +1 and +2",
          "[hbm_f2][timing][splitter]") {
    // The splitter's request rank puts the AR at the bridge face in cycle 3
    // (push at time 27): first AXI tick after = 5, RAM read 8, head 10,
    // slave 11, beats 29..32, pushed at 30..33 (times 155..170): heads 23,
    // 24, 25, 26; the bridge's completion at 27 and the splitter's +2 = 29.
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
    CHECK(seen == 29);
    // A read to the same channel presented back to back streams out four
    // beats behind the first: its AR (push at 36: tick 7, RAM read 10, head
    // 12, slave 13) has its chunks back at 30, but its beats wait for the
    // first's at 29..32 and go at 33..36, pushed at 34..37 (times 175..190):
    // heads 27..30 behind the first's 26, completion 31, presented at 33.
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
    CHECK(at[0] == 29);
    CHECK(at[1] == 33);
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
    // Now the AXI side runs: entry 1's RAM read issues at tick 4 (its first
    // tick after the push at time 9 is 1, plus the two synchronizer edges
    // and the registered non-empty edge), whose edge is time 25; the writer
    // sees the slot free once three SM edges have passed it — cycle 5's
    // flag reads a pointer image from before time 18, cycle 6's (computed
    // at the edge ending cycle 5, time 45) one from before time 27, so the
    // flag still stands in cycle 5 and falls in cycle 6.
    for (int i = 0; i < 6; ++i) fabric.tick_after_sm_cycle();
    CHECK(fabric.current_ar_full(0, 5));
    CHECK_FALSE(fabric.current_ar_full(0, 6));
}

TEST_CASE("HbmF2: a write burst's four beats cross, BRESP comes back as one completion",
          "[hbm_f2][writes]") {
    // Write at the face in cycle 2: AW and beat 0 pushed at 18, beats 1..3
    // at 27, 36, 45 (first AXI ticks after 3, 5, 7, 9). Each crosses on its
    // own: RAM reads at 6, 8, 10, 12, heads at 8, 10, 12, 14, the slice
    // makes the slave see them at 9, 11, 13, 15. The burst completes at 15,
    // BRESP 2 ticks later at 17, the slice pushes it at 18 (time 95): head
    // in cycle 11 + 5 = 16 — the wr_complete pulse of cycle 16, whose ack
    // the channel stages in 15 so the splitter's counter falls at 16's edge.
    ChannelBench b(hbm_config("axi_fixed"));
    b.ch->set_next_write_request(9);
    uint64_t ack_at = 0;
    for (int i = 0; i < 60 && ack_at == 0; ++i) {
        b.step();
        if (b.take_ack()) ack_at = b.cycle;
    }
    CHECK(ack_at == 15);
    CHECK(b.ch->current_outstanding_writes() == 1);
    b.step();
    CHECK(b.ch->current_outstanding_writes() == 0);
    CHECK(b.ch->is_idle());
    CHECK(b.stats.external_memory_writes == 1);
    CHECK(b.stats.hbm_pc_writes[0] == 1);
    // Two writes back to back: the second burst's beats follow the first's
    // (cycles 6..9, pushed at 54..81). Its AW and beats cross at ticks 10,
    // 12, 14, 16 (RAM reads 13, 15, 17, 19; heads 15, 17, 19, 21), the slave
    // sees the last beat at 22, BRESP at 24, pushed at 25 (time 130): head
    // in cycle 15 + 5 = 20, ack staged in 19 — four cycles after the first.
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
    CHECK(acks[0] == 15);
    CHECK(acks[1] == 19);
}

TEST_CASE("HbmF2: the face-occupancy stall lets the splitter present bursts back to back",
          "[hbm_f2][writes][splitter]") {
    // Behind the splitter the first burst stands at the face in cycles
    // 3..6 (AW pushed at 27; beats at 27, 36, 45, 54 -> RAM reads 8, 10,
    // 12, 13; heads 10, 12, 14, 15; the slave's last beat at 16, BRESP 18,
    // pushed at 19 = time 100: head in cycle 12 + 5 = 17, ack staged 16,
    // forwarded by the splitter in 17). The second is forwarded in cycle 3
    // — the stall the splitter reads holds a write only while the face
    // would still be busy at its presentation cycle — reaches the channel
    // in 4 and follows the first's beats at 7..10 (pushes 63..90: RAM reads
    // 15, 17, 19, 21; heads 17, 19, 21, 23; last beat at the slave 24,
    // BRESP 26, pushed at 27 = time 140: head in cycle 16 + 5 = 21, ack
    // staged 20, forwarded in 21).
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
    CHECK(acks[0] == 17);
    CHECK(acks[1] == 21);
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
    // ring pops at the BRESP's edge (the B head of cycle 16, from the lone
    // write's schedule): eleven held cycles, accepted in 17.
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
    CHECK(ack_at == 15);
    CHECK(b.stats.hbm_bridge_raw_hold_cycles == 11);  // cycles 6..16
    CHECK(b.stats.hbm_bridge_stall_cycles == 11);
    // Accepted at 17 instead of 2: 15 SM cycles are 27 AXI ticks exactly, so
    // the phase is preserved and the completion moves by exactly 15.
    CHECK(resp_at == 26 + 15);
    // A read to another line is not held: it is accepted the cycle after
    // the burst's last beat, at 6, four cycles after the lone read's 2 (the
    // AR pushed at 54 runs the per-channel case's c = 1 schedule from its
    // slave acceptance at 16: beats pushed at 35..38, visible at 30).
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
    CHECK(other_at == 26 + 4);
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
    // Past the crossings and slices (the fixed-slave path's 26 less its 18
    // ticks of slave latency) the DRAM engine's own read costs at least the
    // ACT + CAS + burst of the ini.
    CHECK(seen0 > 16);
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
    CHECK(c.hbm_cdc_latency_cycles == 5);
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
                                         "--hbm-ip-read-latency-axi=7"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        d.apply_cli_overrides(static_cast<int>(argv.size()), argv.data());
        CHECK(d.fpga_clock_mhz == Approx(150.0));
        CHECK(d.dram_clock_mhz == Approx(900.0));
        CHECK(d.hbm_slice_map == "identity");
        CHECK(d.hbm_fabric_model == "axi_fixed");
        CHECK(d.hbm_ip_read_latency_axi == 7);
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

// ===========================================================================
// The crossings' sustained rates, the controller latencies' scope, and the
// HBM IP's switch (spec §5.6, the F2 HBM path in the simulator;
// resources/aws_f2_target.md, Calibration basis).
// ===========================================================================

namespace {

// A pseudo-channel's base in the 34-bit AXI space plus a line offset.
uint64_t pc_addr(uint32_t pc, uint32_t line) {
    return (uint64_t{pc} << 29) | (uint64_t{line} * 128u);
}

// The fabric driven directly at its SM-domain faces: in cycle `next()` the
// caller pushes and pops, then `step()` runs the AXI ticks that cycle's end
// edge releases — the order a channel's evaluate and the splitter's fabric
// tick keep. `counts` records a per-step observation for timing checks.
struct FabricBench {
    std::shared_ptr<HbmFabric> fabric;
    uint64_t cycle = 0;

    explicit FabricBench(const SimConfig& cfg) : fabric(std::make_shared<HbmFabric>(cfg)) {}
    uint64_t next() const { return cycle + 1; }
    void step() {
        fabric->tick_after_sm_cycle();
        cycle++;
    }
    void push_read(uint32_t port, uint64_t axi_addr, uint32_t id) {
        HbmArCmd c;
        c.axi_addr = axi_addr;
        c.line_addr = static_cast<uint32_t>(axi_addr / 128u);
        c.mshr_id = id;
        fabric->push_ar(port, c, next());
    }
    // A whole burst's AW and W beats pushed at one edge: the crossings hold
    // them as a backlog, so their AXI side runs at its own sustained rate.
    void push_write(uint32_t port, uint64_t axi_addr) {
        HbmAwCmd c;
        c.axi_addr = axi_addr;
        c.line_addr = static_cast<uint32_t>(axi_addr / 128u);
        fabric->push_aw(port, c, next());
        const uint32_t beats = fabric->params().beats;
        for (uint32_t i = 0; i < beats; ++i) {
            HbmWBeat w;
            w.axi_addr = axi_addr;
            w.beat = i;
            w.last = (i + 1 == beats);
            fabric->push_w(port, w, next());
        }
    }
    uint64_t pc_reads() const {
        uint64_t n = 0;
        for (const auto& t : fabric->pc_traffic()) n += t.reads;
        return n;
    }
};

// One R beat as it stood at a port's SM-side head.
struct SeenBeat {
    uint64_t cycle = 0;
    uint32_t port = 0;
    uint32_t mshr_id = 0;
    uint32_t beat = 0;
};

// Runs `cycles` steps, popping at most one R beat per port per cycle from
// each of `ports` (the bridge's guaranteed-accept response face).
std::vector<SeenBeat> drain_beats(FabricBench& b, const std::vector<uint32_t>& ports,
                                  int cycles) {
    std::vector<SeenBeat> seen;
    for (int i = 0; i < cycles; ++i) {
        const uint64_t c = b.next();
        for (uint32_t p : ports) {
            if (b.fabric->current_has_r_beat(p, c)) {
                const HbmRBeat r = b.fabric->pop_r_beat(p);
                seen.push_back(SeenBeat{c, p, r.mshr_id, r.beat});
            }
        }
        b.step();
    }
    return seen;
}

std::vector<uint64_t> beat_cycles_of(const std::vector<SeenBeat>& seen, uint32_t port) {
    std::vector<uint64_t> out;
    for (const SeenBeat& s : seen) {
        if (s.port == port) out.push_back(s.cycle);
    }
    return out;
}

#ifdef GPU_SIM_USE_DRAMSIM3
// The DRAM fabric over every port of an eight-SM plane, so a test can place
// a port in any switch block; the identity slice map keeps the validation
// footprint small and the tests name pseudo-channels directly.
SimConfig dram_plane(const char* tag, uint32_t dram_channels = 32) {
    SimConfig c = hbm_config("axi_fixed", 8, tag);
    c.hbm_fabric_model = "dramsim3";
    c.hbm_slice_map = "identity";
    c.hbm_dram_channels = dram_channels;
    c.validate();
    return c;
}

// One channel with an explicit slice base: its lower half lands on
// pseudo-channel `pc`, whatever block the port sits in.
struct PlacedChannel {
    Stats stats;
    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> acks;
    std::unique_ptr<HbmF2Channel> ch;

    PlacedChannel(std::shared_ptr<HbmFabric> fabric, uint32_t port, uint32_t pc)
        : ch(std::make_unique<HbmF2Channel>(std::move(fabric), port,
                                            std::array<uint32_t, 2>{pc, pc}, stats)) {
        ch->set_response_queues(&responses, &acks);
    }
};

// The cycle a lone read completes on a fresh DRAM fabric, from `port` to
// pseudo-channel `pc`.
uint64_t lone_dram_read(const SimConfig& cfg, uint32_t port, uint32_t pc) {
    auto fabric = std::make_shared<HbmFabric>(cfg);
    PlacedChannel c(fabric, port, pc);
    c.ch->set_next_read_request(5, 1);
    for (uint64_t cycle = 1; cycle <= 1000; ++cycle) {
        c.ch->evaluate();
        c.ch->commit();
        c.responses.commit();
        c.acks.commit();
        fabric->tick_after_sm_cycle();
        if (c.ch->current_has_response()) return cycle;
    }
    FAIL("lone read never completed");
    return 0;
}

// The cycle a lone write's completion is staged, same shape.
uint64_t lone_dram_write(const SimConfig& cfg, uint32_t port, uint32_t pc) {
    auto fabric = std::make_shared<HbmFabric>(cfg);
    PlacedChannel c(fabric, port, pc);
    c.ch->set_next_write_request(9);
    for (uint64_t cycle = 1; cycle <= 1000; ++cycle) {
        c.ch->evaluate();
        c.ch->commit();
        c.responses.commit();
        c.acks.commit();
        fabric->tick_after_sm_cycle();
        if (c.ch->current_has_write_ack()) return cycle;
    }
    FAIL("lone write never acknowledged");
    return 0;
}

#endif

} // namespace

TEST_CASE("HbmF2: the command crossing sustains one entry per AXI tick after its first",
          "[hbm_f2][crossing][timing]") {
    // Eight ARs pushed at the edge ending cycle 1 (time 9) stand in the AR
    // crossing as a backlog. Without a register slice the IP takes each at
    // its head, so the acceptance ticks are the crossing's own head ticks:
    // the first five AXI edges after the push (first tick after = 1; the RAM
    // read at 1 + 3 = 4, the head at 6), then one per tick, 6..13. Step c
    // runs the ticks ending at or before (c + 1) * 9: step 3 runs 5..6,
    // step 4 7..8, step 5 9, step 6 10..11, step 7 12..13. A crossing that
    // delivered one entry per two ticks, or one per SM cycle, would lag this
    // count from step 4 on.
    SimConfig cfg = hbm_config("axi_fixed");
    cfg.hbm_reg_slice_axi = 0;
    cfg.validate();
    FabricBench b(cfg);
    for (uint32_t i = 0; i < 8; ++i) b.push_read(0, pc_addr(0, 10 + i), i);
    std::vector<uint64_t> accepted;
    for (int s = 0; s < 8; ++s) {
        b.step();
        accepted.push_back(b.pc_reads());
    }
    CHECK(accepted == std::vector<uint64_t>{0, 0, 1, 3, 4, 6, 8, 8});

    // One more crossing edge (hbm_cdc_latency_cycles = 6) moves every head
    // one tick later and leaves the rate alone: 7..14.
    SimConfig six = cfg;
    six.hbm_cdc_latency_cycles = 6;
    six.validate();
    FabricBench b6(six);
    for (uint32_t i = 0; i < 8; ++i) b6.push_read(0, pc_addr(0, 10 + i), i);
    std::vector<uint64_t> accepted6;
    for (int s = 0; s < 8; ++s) {
        b6.step();
        accepted6.push_back(b6.pc_reads());
    }
    CHECK(accepted6 == std::vector<uint64_t>{0, 0, 0, 2, 3, 5, 7, 8});

    // The one-entry register slice behind the head does not halve the rate:
    // the IP takes the slice's entry in the tick the next head enters it,
    // so acceptances run at 7..14 as well.
    FabricBench bs(hbm_config("axi_fixed"));
    for (uint32_t i = 0; i < 8; ++i) bs.push_read(0, pc_addr(0, 10 + i), i);
    std::vector<uint64_t> accepted_sliced;
    for (int s = 0; s < 8; ++s) {
        bs.step();
        accepted_sliced.push_back(bs.pc_reads());
    }
    CHECK(accepted_sliced == std::vector<uint64_t>{0, 0, 0, 2, 3, 5, 7, 8});
}

TEST_CASE("HbmF2: the response crossing sustains one R beat per SM cycle after its first",
          "[hbm_f2][crossing][timing]") {
    // Four reads pushed at one edge: heads 6..9, the slice gives the slave
    // them at 7..10, each burst's chunks are back 17 ticks later, and the
    // sixteen beats leave the R face at one per tick, 25..40 (each burst
    // behind the one before it). The return slice pushes them at 26..41
    // (times 135..210) — faster than the SM side drains — so the first
    // stands at the head five SM edges after its push (first SM cycle after
    // time 135 is 16; 16 + 5 = 21) and the rest follow at exactly one per
    // cycle, 21..36, in burst and beat order. Nothing reaches the head
    // earlier.
    FabricBench b(hbm_config("axi_fixed"));
    for (uint32_t i = 0; i < 4; ++i) b.push_read(0, pc_addr(0, 10 + i), i);
    const std::vector<SeenBeat> seen = drain_beats(b, {0}, 60);
    REQUIRE(seen.size() == 16);
    for (uint32_t j = 0; j < 16; ++j) {
        CHECK(seen[j].cycle == 21 + j);
        CHECK(seen[j].mshr_id == j / 4);
        CHECK(seen[j].beat == j % 4);
    }
}

TEST_CASE("HbmF2: the BRESP crossing sustains one B per SM cycle after its first",
          "[hbm_f2][crossing][timing]") {
    // One-beat lines (a 128 B beat) let a write burst complete every AXI
    // tick: six AW + W pairs pushed at one edge reach the slave at 7..12, the
    // fixed slave answers 2 ticks after each burst (9..14), and the return
    // slice pushes the Bs at 10..15 (times 55..80). The first stands at the
    // SM-side head in cycle 6 + 1 + 5 = 12 and the rest at one per cycle,
    // 12..17 — not two in one cycle where two land between one SM edge and
    // the next.
    SimConfig cfg = hbm_config("axi_fixed");
    cfg.dramsim3_bytes_per_burst = 128;
    cfg.validate();
    FabricBench b(cfg);
    REQUIRE(b.fabric->params().beats == 1);
    for (uint32_t i = 0; i < 6; ++i) b.push_write(0, pc_addr(0, 20 + i));
    for (int s = 0; s < 40; ++s) b.step();
    std::vector<uint64_t> ready;
    while (b.fabric->current_b_ready_cycle(0) != 0) {
        ready.push_back(b.fabric->current_b_ready_cycle(0));
        b.fabric->pop_b(0);
    }
    CHECK(ready == std::vector<uint64_t>{12, 13, 14, 15, 16, 17});
}

TEST_CASE("HbmF2: the controller latencies do not apply to the fixed-latency slave",
          "[hbm_f2][timing]") {
    // The axi_fixed slave's latency is its whole figure (the CL harness
    // twin): applying hbm_ip_read_latency_axi or the write-response knob on
    // top of it would move every --rtl-cl calibration read by that many
    // ticks. The lone read lands at 26 and the lone write's ack at 15
    // whatever either knob says.
    for (uint32_t knob : {0u, 43u, 200u}) {
        SimConfig cfg = hbm_config("axi_fixed");
        cfg.hbm_ip_read_latency_axi = knob;
        cfg.hbm_ip_write_resp_latency_axi = knob;
        cfg.validate();
        ChannelBench r(cfg);
        CHECK(r.read_visible_cycle(5, 2) == 26);
        ChannelBench w(cfg);
        w.ch->set_next_write_request(9);
        uint64_t ack_at = 0;
        for (int i = 0; i < 60 && ack_at == 0; ++i) {
            w.step();
            if (w.take_ack()) ack_at = w.cycle;
        }
        CHECK(ack_at == 15);
    }
}

TEST_CASE("HbmF2: the switch adds no latency and no link under the fixed-latency slave",
          "[hbm_f2][switch][timing]") {
    // Port 9 (block 2) reading pseudo-channel 1 (block 0) is two blocks
    // away; the axi_fixed fabric has no switch, so the read lands exactly
    // where channel 1's local read does (the per-channel case: 30) and no
    // lateral-link tick is charged. It still counts as non-local.
    SimConfig cfg = hbm_config("axi_fixed", 3);
    cfg.hbm_slice_map = "identity";
    cfg.validate();
    ChannelBench far(cfg, 9);
    CHECK(far.fabric->xbar_latency(9, pc_addr(1, 0)) == 0);
    CHECK(far.read_visible_cycle(5, 0) == 30);
    CHECK(far.stats.hbm_nonlocal_accesses == 1);
    CHECK(far.stats.hbm_lateral_stall_ticks == 0);
    CHECK(far.fabric->lateral_stall_ticks() == 0);
    // Four back-to-back non-local reads stream their beats at one per tick
    // into the SM side (one per SM cycle there): no half-rate lateral link.
    FabricBench b(cfg);
    for (uint32_t i = 0; i < 4; ++i) b.push_read(9, pc_addr(1, 10 + i), i);
    const std::vector<SeenBeat> seen = drain_beats(b, {9}, 80);
    REQUIRE(seen.size() == 16);
    for (uint32_t j = 1; j < 16; ++j) CHECK(seen[j].cycle == seen[j - 1].cycle + 1);
    CHECK(b.fabric->lateral_stall_ticks() == 0);
}

TEST_CASE("HbmF2: a flat switch-penalty key is unknown to both config paths",
          "[hbm_f2][config]") {
    // The switch's cost is the distance law; there is no flat non-local
    // penalty knob. The config parsers ignore keys they do not own, so a
    // config naming hbm_xbar_nonlocal_penalty_axi neither throws nor changes
    // anything a timing path reads — and gets no warning either.
    const std::string path =
        (std::filesystem::temp_directory_path() / "gpu_sim_hbm_f2_flat_penalty_key.json").string();
    {
        std::ofstream f(path);
        f << "{\n  \"memory_backend\": \"hbm_f2\",\n"
          << "  \"hbm_xbar_nonlocal_penalty_axi\": 9,\n"
          << "  \"hbm_ip_read_latency_axi\": 40\n}\n";
    }
    SimConfig j;
    REQUIRE_NOTHROW(j = SimConfig::from_json(path));
    std::filesystem::remove(path);
    CHECK(j.memory_backend == "hbm_f2");
    CHECK(j.hbm_ip_read_latency_axi == 40);
    const SimConfig def;
    CHECK(j.hbm_ip_write_resp_latency_axi == def.hbm_ip_write_resp_latency_axi);
    CHECK(j.hbm_reg_slice_axi == def.hbm_reg_slice_axi);
    CHECK(j.hbm_cdc_latency_cycles == def.hbm_cdc_latency_cycles);
    REQUIRE_NOTHROW(j.validate());

    SimConfig c;
    std::vector<std::string> args = {"prog", "--memory-backend=hbm_f2",
                                     "--hbm-xbar-nonlocal-penalty-axi=9",
                                     "--hbm_xbar_nonlocal_penalty_axi=9"};
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    REQUIRE_NOTHROW(c.apply_cli_overrides(static_cast<int>(argv.size()), argv.data()));
    CHECK(c.hbm_ip_read_latency_axi == def.hbm_ip_read_latency_axi);
    CHECK(c.hbm_ip_write_resp_latency_axi == def.hbm_ip_write_resp_latency_axi);
    REQUIRE_NOTHROW(c.validate());

    // The parsed configs time a non-local read exactly as the defaults do.
    SimConfig plain = hbm_config("axi_fixed", 3);
    plain.hbm_slice_map = "identity";
    plain.validate();
    SimConfig stale = plain;
    std::vector<std::string> stale_args = {"prog", "--hbm-xbar-nonlocal-penalty-axi=9"};
    std::vector<char*> stale_argv;
    for (auto& a : stale_args) stale_argv.push_back(a.data());
    stale.apply_cli_overrides(static_cast<int>(stale_argv.size()), stale_argv.data());
    stale.validate();
    ChannelBench p(plain, 9);
    ChannelBench s(stale, 9);
    CHECK(p.read_visible_cycle(5, 0) == s.read_visible_cycle(5, 0));
}

#ifdef GPU_SIM_USE_DRAMSIM3
TEST_CASE("HbmF2: the controller's read latency moves a DRAM read and nothing else",
          "[hbm_f2][dramsim3][timing]") {
    // Nine AXI ticks are 45 time units, exactly five SM cycles, so raising
    // hbm_ip_read_latency_axi by 9 keeps every crossing's phase and moves a
    // lone read's completion by exactly 5 — and leaves a lone write's
    // completion where it was (the read knob is not the write path's).
    SimConfig base = dram_plane("rdknob");
    SimConfig more = base;
    more.hbm_ip_read_latency_axi = base.hbm_ip_read_latency_axi + 9;
    more.validate();
    CHECK(base.hbm_ip_read_latency_axi == 43);
    CHECK(lone_dram_read(more, 0, 0) == lone_dram_read(base, 0, 0) + 5);
    CHECK(lone_dram_write(more, 0, 0) == lone_dram_write(base, 0, 0));
}

TEST_CASE("HbmF2: BRESP is due the write-response latency after the burst's last chunk",
          "[hbm_f2][dramsim3][timing][writes]") {
    // The B leaves the IP hbm_ip_write_resp_latency_axi ticks after the
    // burst's last column issues: 9 more ticks are exactly 5 more SM cycles
    // at the completion, and the read path does not move with it.
    SimConfig base = dram_plane("wrknob");
    CHECK(base.hbm_ip_write_resp_latency_axi == 43);
    SimConfig more = base;
    more.hbm_ip_write_resp_latency_axi = base.hbm_ip_write_resp_latency_axi + 9;
    more.validate();
    const uint64_t w43 = lone_dram_write(base, 0, 0);
    CHECK(lone_dram_write(more, 0, 0) == w43 + 5);
    CHECK(lone_dram_read(more, 0, 0) == lone_dram_read(base, 0, 0));
    // With no controller latency the ack lands 43 ticks (23.9 SM cycles)
    // sooner: 23 or 24 cycles by phase, and never at the same cycle.
    SimConfig none = base;
    none.hbm_ip_write_resp_latency_axi = 0;
    none.validate();
    const uint64_t w0 = lone_dram_write(none, 0, 0);
    CHECK(w43 - w0 >= 23);
    CHECK(w43 - w0 <= 24);
}

TEST_CASE("HbmF2: the switch's distance law, every block distance from one port",
          "[hbm_f2][switch]") {
    // 2d - 1 AXI ticks at block distance d, plus 9 when the path crosses
    // between the stacks (blocks 0-3 / 4-7): the published table's
    // +1 / +3 / +5 within the stack and +16 / +18 / +20 / +22 across it.
    const SimConfig cfg = dram_plane("law");
    HbmFabric f(cfg);
    const std::vector<uint32_t> from_block0 = {0, 1, 3, 5, 16, 18, 20, 22};
    for (uint32_t d = 0; d < 8; ++d) {
        for (uint32_t pc = 4 * d; pc < 4 * d + 4; ++pc) {
            CHECK(f.xbar_latency(0, pc_addr(pc, 3)) == from_block0[d]);
            // Every port of block 0 sees the same distance.
            CHECK(f.xbar_latency(3, pc_addr(pc, 3)) == from_block0[d]);
        }
    }
    // Symmetry: block 6 to block 0 costs what block 0 to block 6 does, and
    // the law is a function of the distance, not of the direction.
    CHECK(f.xbar_latency(24, pc_addr(0, 0)) == f.xbar_latency(0, pc_addr(24, 0)));
    CHECK(f.xbar_latency(24, pc_addr(0, 0)) == 20);
    CHECK(f.xbar_latency(31, pc_addr(2, 0)) == 22);
    // Distances measured inside the second stack carry no crossing term.
    CHECK(f.xbar_latency(28, pc_addr(16, 0)) == 5);   // block 7 -> 4, d = 3
    CHECK(f.xbar_latency(20, pc_addr(24, 0)) == 1);   // block 5 -> 6, d = 1
    // The adjacent blocks either side of the stack boundary: d = 1 with the
    // crossing, 2 * 1 - 1 + 9 = 10, both ways; and d = 2 / 3 across it.
    CHECK(f.xbar_latency(12, pc_addr(16, 0)) == 10);  // block 3 -> 4
    CHECK(f.xbar_latency(16, pc_addr(12, 0)) == 10);  // block 4 -> 3
    CHECK(f.xbar_latency(8, pc_addr(16, 0)) == 12);   // block 2 -> 4
    CHECK(f.xbar_latency(4, pc_addr(16, 0)) == 14);   // block 1 -> 4
    // The fixed-latency slave has no switch at any distance.
    HbmFabric fixed(hbm_config("axi_fixed", 8));
    for (uint32_t pc = 0; pc < 32; pc += 3) CHECK(fixed.xbar_latency(0, pc_addr(pc, 0)) == 0);
}

TEST_CASE("HbmF2: the switch's distance latency reaches the read's completion",
          "[hbm_f2][switch][dramsim3][timing]") {
    // From one port, two non-local destinations nine ticks of switch apart
    // (exactly five SM cycles; both cross the same lateral link, both hit
    // a fresh pseudo-channel): the completions differ by exactly 5.
    //   port 12 (block 3): PC 8 (block 2, d = 1) = 1 vs PC 16 (block 4,
    //     d = 1 across the stacks) = 10;
    //   port 8 (block 2): PC 0 (block 0, d = 2) = 3 vs PC 16 (block 4,
    //     d = 2 across the stacks) = 12.
    const SimConfig cfg = dram_plane("dist");
    CHECK(lone_dram_read(cfg, 12, 16) == lone_dram_read(cfg, 12, 8) + 5);
    CHECK(lone_dram_read(cfg, 8, 16) == lone_dram_read(cfg, 8, 0) + 5);
    // On the write path the W data crosses the same hops as its AW, so the
    // distance delays the whole burst: the last chunk issues 9 ticks later
    // across the stacks than one block away, and the BRESP 43 ticks after
    // it lands exactly 5 cycles later. A model that charged the distance
    // to the AW alone would let the data arrive first and move the BRESP
    // by only the AW's lag behind the data — two cycles here.
    CHECK(lone_dram_write(cfg, 12, 16) == lone_dram_write(cfg, 12, 8) + 5);
}

TEST_CASE("HbmF2: non-local commands pipeline through the switch at one per tick",
          "[hbm_f2][switch][dramsim3][timing]") {
    // Port 28 (block 7) to pseudo-channels 0..3 (block 0): 22 ticks of
    // switch behind the one-entry slice. Four ARs pushed at one edge have
    // their crossing heads at 6, 7, 8, 9 and reach the IP 23 ticks after
    // each, 29..32: step 16 runs ticks 28..29, step 17 30..31, step 18
    // 32..33. Nothing reaches the IP before step 16 (the delay is real),
    // and a path that admitted one non-local command at a time would take
    // the fourth no earlier than tick 29 + 3 * 23.
    const SimConfig cfg = dram_plane("arpipe", 32);
    FabricBench b(cfg);
    for (uint32_t i = 0; i < 4; ++i) b.push_read(28, pc_addr(i, 7), i);
    std::vector<uint64_t> accepted;
    for (int s = 0; s < 20; ++s) {
        b.step();
        accepted.push_back(b.pc_reads());
    }
    for (int s = 0; s < 15; ++s) CHECK(accepted[s] == 0);
    CHECK(accepted[15] == 1);  // step 16
    CHECK(accepted[16] == 3);  // step 17
    CHECK(accepted[17] == 4);  // step 18
    for (uint32_t pc = 0; pc < 4; ++pc) CHECK(b.fabric->pc_traffic()[pc].reads == 1);

    // The AW path: two non-local bursts pushed at one edge. Their W data
    // crosses the write link first (it does not wait for its AW), and the
    // AWs reach the IP at 29 and 30 — consecutive ticks, not 23 apart.
    FabricBench w(cfg);
    w.push_write(28, pc_addr(0, 7));
    w.push_write(28, pc_addr(1, 7));
    std::vector<uint64_t> aw_pc0;
    std::vector<uint64_t> aw_pc1;
    for (int s = 0; s < 20; ++s) {
        w.step();
        aw_pc0.push_back(w.fabric->pc_traffic()[0].writes);
        aw_pc1.push_back(w.fabric->pc_traffic()[1].writes);
    }
    for (int s = 0; s < 15; ++s) CHECK(aw_pc0[s] == 0);
    CHECK(aw_pc0[15] == 1);
    for (int s = 0; s < 16; ++s) CHECK(aw_pc1[s] == 0);
    CHECK(aw_pc1[16] == 1);
}

TEST_CASE("HbmF2: a local command behind a non-local one on its port stays in order",
          "[hbm_f2][switch][dramsim3][ordering]") {
    // Port 28: an AR to PC 0 (22 ticks of switch) then one to its own
    // block's PC 28, pushed at one edge. The local AR keeps the one-entry
    // slice, which the non-local one's path still holds, so it reaches the
    // IP the tick after the non-local one (29, 30) — never ahead of it — and
    // its beats follow the non-local burst's at the SM face. A local command
    // allowed past the switch's pipeline would reach the IP at 8 and return
    // its data first, breaking the port's single-ID AXI ordering.
    const SimConfig cfg = dram_plane("order", 32);
    FabricBench b(cfg);
    b.push_read(28, pc_addr(0, 7), 0);
    b.push_read(28, pc_addr(28, 7), 1);
    for (int s = 0; s < 20; ++s) {
        b.step();
        CHECK(b.fabric->pc_traffic()[28].reads <= b.fabric->pc_traffic()[0].reads);
        if (s == 15) {
            CHECK(b.fabric->pc_traffic()[0].reads == 1);
            CHECK(b.fabric->pc_traffic()[28].reads == 0);
        }
    }
    CHECK(b.fabric->pc_traffic()[28].reads == 1);
    const std::vector<SeenBeat> seen = drain_beats(b, {28}, 200);
    REQUIRE(seen.size() == 8);
    for (uint32_t j = 0; j < 8; ++j) {
        CHECK(seen[j].mshr_id == j / 4);
        CHECK(seen[j].beat == j % 4);
    }
}

TEST_CASE("HbmF2: a non-local read's beats cross the read link two ticks each",
          "[hbm_f2][switch][dramsim3][lateral]") {
    // One burst's four chunks come from one bank, tCCD_L (4 tCK, two AXI
    // ticks) apart, so a lone read's beats come due exactly as fast as the
    // link carries them: a lone non-local read never waits.
    const SimConfig cfg = dram_plane("rlink", 8);
    FabricBench lone(cfg);
    lone.push_read(4, pc_addr(0, 7), 0);
    REQUIRE(drain_beats(lone, {4}, 200).size() == 4);
    CHECK(lone.fabric->lateral_stall_ticks() == 0);

    // Four reads to four pseudo-channels of block 0 from port 4 (block 1):
    // the later bursts' chunks are all back by the time the first burst's
    // beats have left, so their twelve beats come due back to back and each
    // waits one tick for the previous beat's two-tick hold — twelve stall
    // ticks — and the sixteen beats leave the IP two ticks apart (30 ticks,
    // 150 time units, from the first to the last: every beat in a cycle of
    // its own at the SM side, 16 or 17 cycles from first to last by phase).
    // A one-tick hold would leave nothing waiting and drain the beats at
    // the SM side's one per cycle, 15 cycles.
    FabricBench far(cfg);
    for (uint32_t i = 0; i < 4; ++i) far.push_read(4, pc_addr(i, 7), i);
    const std::vector<SeenBeat> far_beats = drain_beats(far, {4}, 300);
    REQUIRE(far_beats.size() == 16);
    CHECK(far.fabric->lateral_stall_ticks() == 12);
    for (uint32_t j = 1; j < 16; ++j) CHECK(far_beats[j].cycle > far_beats[j - 1].cycle);
    const uint64_t far_span = far_beats[15].cycle - far_beats[0].cycle;
    CHECK(far_span >= 16);
    CHECK(far_span <= 17);

    // The same four reads from port 0 (block 0, local): no link, beats at
    // one per tick past the first burst, drained at one per SM cycle — the
    // sixteen beats span exactly 15 cycles and nothing waits.
    FabricBench near(cfg);
    for (uint32_t i = 0; i < 4; ++i) near.push_read(0, pc_addr(i, 7), i);
    const std::vector<SeenBeat> near_beats = drain_beats(near, {0}, 300);
    REQUIRE(near_beats.size() == 16);
    CHECK(near.fabric->lateral_stall_ticks() == 0);
    CHECK(near_beats[15].cycle - near_beats[0].cycle == 15);
}

TEST_CASE("HbmF2: the two masters of a pair alternate on the read link",
          "[hbm_f2][switch][dramsim3][lateral][arbitration]") {
    // Ports 4 and 5 share block 1's first lateral link. Each reads its own
    // pseudo-channel of block 0 (fresh, identical timing), so their beats
    // come due on the same ticks. The link carries one beat per two ticks
    // and gives it to the master that did not hold it last: 4, 5, 4, 5, ...
    // at t0, t0 + 2, ..., t0 + 14. Every beat stands at its SM-side head
    // strictly between its pair partner's neighbours. Waiting is charged
    // per port per tick. Each burst's chunks return two ticks apart (one
    // bank), so beat i is due at t0 + 2i or the tick after the port's last
    // beat, whichever is later: port 4 waits 2 ticks for beat 1 (due t0 +
    // 2, granted t0 + 4) and 3 for each of beats 2 and 3 (8 in all); port 5
    // waits 2 for beat 0 and 3 for each of beats 1..3 (11).
    const SimConfig cfg = dram_plane("pair", 4);
    FabricBench b(cfg);
    b.push_read(4, pc_addr(0, 7), 0);
    b.push_read(5, pc_addr(1, 7), 1);
    const std::vector<SeenBeat> seen = drain_beats(b, {4, 5}, 200);
    const std::vector<uint64_t> p4 = beat_cycles_of(seen, 4);
    const std::vector<uint64_t> p5 = beat_cycles_of(seen, 5);
    REQUIRE(p4.size() == 4);
    REQUIRE(p5.size() == 4);
    for (uint32_t j = 0; j < 4; ++j) {
        CHECK(p4[j] < p5[j]);
        if (j + 1 < 4) CHECK(p5[j] < p4[j + 1]);
    }
    CHECK(b.fabric->lateral_stall_ticks() == 19);
    CHECK(b.fabric->drain_lateral_stall_ticks(4) == 8);
    CHECK(b.fabric->drain_lateral_stall_ticks(5) == 11);
    CHECK(b.fabric->drain_lateral_stall_ticks(4) == 0);  // drained
}

TEST_CASE("HbmF2: one pair's read link never delays another pair or a local master",
          "[hbm_f2][switch][dramsim3][lateral]") {
    // Each port reads four lines from four pseudo-channels of its own, so
    // its beats come due back to back and its link binds (twelve stall
    // ticks, from the case above). Run alone, each port's SM-side schedule
    // is the reference; run together, nothing may move.
    const SimConfig cfg = dram_plane("pairs", 16);
    auto burst4 = [](FabricBench& b, uint32_t port, uint32_t first_pc) {
        for (uint32_t i = 0; i < 4; ++i) b.push_read(port, pc_addr(first_pc + i, 7), i);
    };
    auto alone = [&](uint32_t port, uint32_t first_pc) {
        FabricBench b(cfg);
        burst4(b, port, first_pc);
        return beat_cycles_of(drain_beats(b, {port}, 300), port);
    };
    const std::vector<uint64_t> ref4 = alone(4, 0);    // block 1 -> block 0
    const std::vector<uint64_t> ref6 = alone(6, 8);    // block 1 -> block 2
    const std::vector<uint64_t> ref5 = alone(5, 4);    // block 1 -> its own
    REQUIRE(ref4.size() == 16);
    REQUIRE(ref6.size() == 16);
    REQUIRE(ref5.size() == 16);

    // Ports 4 and 6 sit in one block but in different pairs ({4, 5} and
    // {6, 7}): their links are independent.
    FabricBench two(cfg);
    burst4(two, 4, 0);
    burst4(two, 6, 8);
    const std::vector<SeenBeat> seen = drain_beats(two, {4, 6}, 300);
    CHECK(beat_cycles_of(seen, 4) == ref4);
    CHECK(beat_cycles_of(seen, 6) == ref6);
    CHECK(two.fabric->drain_lateral_stall_ticks(4) == 12);
    CHECK(two.fabric->drain_lateral_stall_ticks(6) == 12);

    // Port 5 shares port 4's link but reads its own block's pseudo-channels:
    // local data never asks for the link, so neither port moves.
    FabricBench mixed(cfg);
    burst4(mixed, 4, 0);
    burst4(mixed, 5, 4);
    const std::vector<SeenBeat> mixed_seen = drain_beats(mixed, {4, 5}, 300);
    CHECK(beat_cycles_of(mixed_seen, 4) == ref4);
    CHECK(beat_cycles_of(mixed_seen, 5) == ref5);
    CHECK(mixed.fabric->drain_lateral_stall_ticks(4) == 12);
    CHECK(mixed.fabric->drain_lateral_stall_ticks(5) == 0);

    // Port 5 writing non-local while port 4 reads non-local: the pair's
    // write link is not its read link, so port 4's reads do not move.
    FabricBench rw(cfg);
    burst4(rw, 4, 0);
    for (uint32_t i = 0; i < 4; ++i) rw.push_write(5, pc_addr(8 + i, 9));
    const std::vector<SeenBeat> rw_seen = drain_beats(rw, {4}, 300);
    CHECK(beat_cycles_of(rw_seen, 4) == ref4);
    CHECK(rw.fabric->drain_lateral_stall_ticks(4) == 12);
    CHECK(rw.fabric->pc_traffic()[8].writes == 1);
}

TEST_CASE("HbmF2: a non-local write holds the write link two per beat plus two per burst",
          "[hbm_f2][switch][dramsim3][lateral][writes]") {
    // From the bridge, a burst's W beats reach the IP two ticks apart (the
    // lone write's schedule: 9, 11, 13, 15), exactly the link's per-beat
    // hold, so a lone non-local burst never waits. A second burst behind it
    // (beats ready at 16 and then as the slice frees) finds the link held
    // until 19 by the first burst's last beat (two for the beat, two for
    // the burst): three ticks of wait for its first beat, then one before
    // each of the other three as the slice refills — six in all. Locally
    // neither burst waits.
    const SimConfig cfg = dram_plane("wlink", 4);
    auto run = [&](uint32_t port, uint32_t pc, int writes) {
        auto fabric = std::make_shared<HbmFabric>(cfg);
        PlacedChannel c(fabric, port, pc);
        c.ch->set_next_write_request(9);
        int acks = 0;
        for (uint64_t cycle = 1; cycle <= 300 && acks < writes; ++cycle) {
            if (cycle == 2 && writes > 1) c.ch->set_next_write_request(10);
            if (c.ch->current_has_write_ack()) {
                c.ch->stage_write_ack_pop();
                ++acks;
            }
            c.ch->evaluate();
            c.ch->commit();
            c.responses.commit();
            c.acks.commit();
            fabric->tick_after_sm_cycle();
        }
        CHECK(acks == writes);
        return fabric->lateral_stall_ticks();
    };
    CHECK(run(4, 0, 1) == 0);
    CHECK(run(4, 0, 2) == 6);
    CHECK(run(0, 0, 2) == 0);
}

namespace {

// Saturating streams through the bridge channels on one shared DRAM fabric:
// each stream keeps its port busy — a new read whenever an id is free, a
// new write whenever the posted-write count allows — over sequential lines
// of its own pseudo-channel. The rates are read off the completions in a
// window past the warm-up, in 32 B beats per AXI tick (1.0 = the port's
// 14.4 GB/s AXI face).
struct StreamBench {
    struct Stream {
        PlacedChannel pc;
        bool write = false;
        uint32_t line = 0;
        uint32_t stride = 1;
        std::vector<uint32_t> free_ids;
        std::vector<uint64_t> done;  // completion cycles
        Stream(std::shared_ptr<HbmFabric> f, uint32_t port, uint32_t pc_index)
            : pc(std::move(f), port, pc_index) {}
    };
    std::shared_ptr<HbmFabric> fabric;
    std::vector<std::unique_ptr<Stream>> streams;
    uint64_t cycle = 0;

    explicit StreamBench(const SimConfig& cfg) : fabric(std::make_shared<HbmFabric>(cfg)) {}
    Stream& add(uint32_t port, uint32_t pc, bool write, uint32_t first_line = 0,
                uint32_t stride = 1) {
        streams.push_back(std::make_unique<Stream>(fabric, port, pc));
        Stream& s = *streams.back();
        s.write = write;
        s.line = first_line;
        s.stride = stride;
        for (uint32_t id = 0; id < 32; ++id) s.free_ids.push_back(id);
        return s;
    }
    void run(uint64_t cycles) {
        for (uint64_t i = 0; i < cycles; ++i) {
            ++cycle;
            for (auto& sp : streams) {
                Stream& s = *sp;
                HbmF2Channel& ch = *s.pc.ch;
                if (ch.current_has_response()) {
                    s.free_ids.push_back(ch.current_response_front().mshr_id);
                    ch.stage_response_pop();
                    s.done.push_back(cycle);
                }
                if (ch.current_has_write_ack()) {
                    ch.stage_write_ack_pop();
                    s.done.push_back(cycle);
                }
                if (ch.next_request_stall()) continue;
                if (s.write) {
                    if (ch.current_outstanding_writes() < 15) {
                        ch.set_next_write_request(s.line);
                        s.line += s.stride;
                    }
                } else if (!s.free_ids.empty()) {
                    ch.set_next_read_request(s.line, s.free_ids.back());
                    s.free_ids.pop_back();
                    s.line += s.stride;
                }
            }
            for (auto& sp : streams) sp->pc.ch->evaluate();
            for (auto& sp : streams) {
                sp->pc.ch->commit();
                sp->pc.responses.commit();
                sp->pc.acks.commit();
            }
            fabric->tick_after_sm_cycle();
        }
    }
    // Beats per AXI tick completed by `s` in SM cycles [from, to).
    double rate(const Stream& s, uint64_t from, uint64_t to) const {
        uint64_t n = 0;
        for (uint64_t c : s.done) {
            if (c >= from && c < to) ++n;
        }
        const double ticks = static_cast<double>(to - from) * 9.0 / 5.0;
        return static_cast<double>(n) * fabric->params().beats / ticks;
    }
};

constexpr uint64_t kWarm = 2000;
constexpr uint64_t kRun = 12000;

} // namespace

TEST_CASE("HbmF2: one master pair's non-local reads sustain half the port face",
          "[hbm_f2][switch][dramsim3][lateral][throughput]") {
    // The read link carries one beat per two ticks: a pair streaming
    // non-local reads sustains 0.50 beats per tick between its two masters
    // (7.2 GB/s), split evenly by the alternation, where the same streams
    // read locally are bounded only by the SM-side drain (one beat per SM
    // cycle per port, 0.556 per tick each).
    const SimConfig cfg = dram_plane("bwr", 8);
    StreamBench nl(cfg);
    auto& a = nl.add(4, 0, false);
    auto& b = nl.add(5, 1, false);
    nl.run(kRun);
    const double ra = nl.rate(a, kWarm, kRun);
    const double rb = nl.rate(b, kWarm, kRun);
    CHECK(ra + rb == Approx(0.50).margin(0.01));
    CHECK(ra == Approx(rb).margin(0.01));
    CHECK(a.pc.stats.hbm_lateral_stall_ticks > 0);
    CHECK(b.pc.stats.hbm_lateral_stall_ticks > 0);

    // One master alone gets the whole link: still 0.50, not 0.25.
    StreamBench one(cfg);
    auto& o = one.add(4, 0, false);
    one.run(kRun);
    CHECK(one.rate(o, kWarm, kRun) == Approx(0.50).margin(0.01));

    // The same ports reading their own block locally are not held to it.
    StreamBench loc(cfg);
    auto& la = loc.add(4, 4, false);
    auto& lb = loc.add(5, 5, false);
    loc.run(kRun);
    CHECK(loc.rate(la, kWarm, kRun) + loc.rate(lb, kWarm, kRun) > 1.0);
    CHECK(la.pc.stats.hbm_lateral_stall_ticks == 0);
    CHECK(lb.pc.stats.hbm_lateral_stall_ticks == 0);
}

TEST_CASE("HbmF2: one master pair's non-local 128 B writes sustain 40 % of the port face",
          "[hbm_f2][switch][dramsim3][lateral][throughput][writes]") {
    // A non-local write burst holds the write link 2 ticks per beat plus 2:
    // a 4-beat (128 B) burst every 10 ticks, 0.40 beats per tick (5.76 GB/s,
    // the published 39.9 %), whether one master or both of the pair drive
    // it. A link without the per-burst term would carry 0.50.
    const SimConfig cfg = dram_plane("bww", 8);
    StreamBench pair(cfg);
    auto& a = pair.add(4, 0, true);
    auto& b = pair.add(5, 1, true);
    pair.run(kRun);
    const double ra = pair.rate(a, kWarm, kRun);
    const double rb = pair.rate(b, kWarm, kRun);
    CHECK(ra + rb == Approx(0.40).margin(0.01));
    CHECK(ra == Approx(rb).margin(0.01));

    StreamBench one(cfg);
    auto& o = one.add(4, 0, true);
    one.run(kRun);
    CHECK(one.rate(o, kWarm, kRun) == Approx(0.40).margin(0.01));
    CHECK(o.pc.stats.hbm_lateral_stall_ticks > 0);

    // Locally the bridge's W face (at most one beat per SM cycle, 0.556 per
    // tick) is the bound, well above the link's 0.40.
    StreamBench loc(cfg);
    auto& l = loc.add(4, 4, true);
    loc.run(kRun);
    CHECK(loc.rate(l, kWarm, kRun) > 0.50);
    CHECK(loc.rate(l, kWarm, kRun) <= 5.0 / 9.0 + 0.005);
    CHECK(l.pc.stats.hbm_lateral_stall_ticks == 0);
}

TEST_CASE("HbmF2: two pairs of one block and the two directions keep their own links",
          "[hbm_f2][switch][dramsim3][lateral][throughput]") {
    const SimConfig cfg = dram_plane("bw2", 8);
    // Ports 4..7 (block 1, pairs {4, 5} and {6, 7}) all reading non-local
    // pseudo-channels 0..3: each pair sustains its own 0.50.
    StreamBench four(cfg);
    std::vector<StreamBench::Stream*> s;
    for (uint32_t i = 0; i < 4; ++i) s.push_back(&four.add(4 + i, i, false));
    four.run(kRun);
    const double p01 = four.rate(*s[0], kWarm, kRun) + four.rate(*s[1], kWarm, kRun);
    const double p23 = four.rate(*s[2], kWarm, kRun) + four.rate(*s[3], kWarm, kRun);
    CHECK(p01 == Approx(0.50).margin(0.01));
    CHECK(p23 == Approx(0.50).margin(0.01));

    // One pair reading and writing non-local at once: port 4 reads, port 5
    // writes, each on its own direction's link at its own full rate.
    StreamBench rw(cfg);
    auto& r = rw.add(4, 0, false);
    auto& w = rw.add(5, 1, true);
    rw.run(kRun);
    CHECK(rw.rate(r, kWarm, kRun) == Approx(0.50).margin(0.01));
    CHECK(rw.rate(w, kWarm, kRun) == Approx(0.40).margin(0.01));
}

TEST_CASE("HbmF2: two pairs converging on one pseudo-channel are held to its ceiling",
          "[hbm_f2][switch][dramsim3][lateral][throughput]") {
    // Four ports of block 1 interleave one sequential read stream into
    // pseudo-channel 0 (block 0): the two links could carry 1.0 beats per
    // tick, the pseudo-channel's sequential ceiling (13.16 GB/s, 0.914) is
    // lower and binds; neither link carries more than its 0.50.
    const SimConfig cfg = dram_plane("bwpc", 4);
    StreamBench b(cfg);
    std::vector<StreamBench::Stream*> s;
    for (uint32_t i = 0; i < 4; ++i) s.push_back(&b.add(4 + i, 0, false, i, 4));
    b.run(kRun);
    double total = 0.0;
    for (auto* x : s) total += b.rate(*x, kWarm, kRun);
    CHECK(total == Approx(0.914).margin(0.02));
    CHECK(b.rate(*s[0], kWarm, kRun) + b.rate(*s[1], kWarm, kRun) <= 0.505);
    CHECK(b.rate(*s[2], kWarm, kRun) + b.rate(*s[3], kWarm, kRun) <= 0.505);
}

TEST_CASE("HbmF2: lateral stall ticks reach each SM's Stats and its JSON",
          "[hbm_f2][switch][dramsim3][lateral][stats]") {
    // Port 4 (SM 1) streams non-local reads and port 0 (SM 0) local ones on
    // one fabric. Each channel folds its own port's ticks into its own SM's
    // Stats at its next evaluate: SM 1's counter is the fabric's whole
    // total, SM 0's stays zero, and the JSON report carries the field.
    const SimConfig cfg = dram_plane("stats", 8);
    StreamBench b(cfg);
    auto& local = b.add(0, 0, false);
    auto& far = b.add(4, 1, false);
    b.run(3000);
    CHECK(local.pc.stats.hbm_lateral_stall_ticks == 0);
    REQUIRE(far.pc.stats.hbm_lateral_stall_ticks > 0);
    // The fabric's own total runs one machine cycle ahead of the drains.
    CHECK(far.pc.stats.hbm_lateral_stall_ticks <= b.fabric->lateral_stall_ticks());
    CHECK(b.fabric->lateral_stall_ticks() - far.pc.stats.hbm_lateral_stall_ticks <= 4);
    CHECK(far.pc.stats.hbm_nonlocal_accesses > 0);
    CHECK(local.pc.stats.hbm_nonlocal_accesses == 0);

    std::ostringstream json;
    far.pc.stats.report_json(json, 4);
    CHECK(json.str().find("\"hbm_lateral_stall_ticks\": " +
                          std::to_string(far.pc.stats.hbm_lateral_stall_ticks)) !=
          std::string::npos);
    std::ostringstream text;
    far.pc.stats.report(text, 4);
    CHECK(text.str().find("HBM lateral stall ticks:   " +
                          std::to_string(far.pc.stats.hbm_lateral_stall_ticks)) !=
          std::string::npos);
    std::ostringstream fabric_json;
    b.fabric->report_json(fabric_json);
    CHECK(fabric_json.str().find("\"hbm_lateral_stall_ticks\": " +
                                 std::to_string(b.fabric->lateral_stall_ticks())) !=
          std::string::npos);
}
#endif
