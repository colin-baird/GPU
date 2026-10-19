// The per-SM port splitter's timing contract (spec §6.8's RTL note, the
// seam between one SM's port and its channel backends), pinned against the
// single-port backend it wraps:
//   * a lone read costs exactly +1 (request skid) +2 (beat FIFO head plus the
//     presentation register) over a direct attach at the same channel
//     latency;
//   * read completions are presented in ISSUE order across channels of
//     different latency, one beat per cycle, so a fast channel's read that
//     returned early streams out behind the older slow read, its completion
//     landing four beats after the older one's;
//   * a posted write is admitted while the outstanding count is below the
//     bound, the count rises at admission and falls at the channel's
//     completion, and the bound holds the SM's write buffer through the
//     address-qualified stall;
//   * the SM's view of its port is idle once a write is admitted, while the
//     seam's own idle waits for the completion;
//   * with one channel the splitter is a transparent pass-through — the
//     single-SM cycle counts are the single-port backend's;
//   * the factory builds the single-port backend for one SM or one channel
//     and the splitter otherwise, at the derived per-channel latencies.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/mem_port_splitter.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"

#include <cstdint>
#include <memory>
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t kLineBytes = 128;
constexpr uint32_t kSelLsb = 12;  // 4 KB stripes: line index bit 5 selects the channel

// Line index whose channel field is `ch` (line index = byte / 128).
uint32_t line_on_channel(uint32_t ch, uint32_t n = 0) {
    const uint32_t stripe_lines = (1u << kSelLsb) / kLineBytes;
    return n * stripe_lines * 4u + ch * stripe_lines + 1u;
}

// A bench that drives an ExternalMemoryInterface the way TimingModel::tick()
// does: the requester stages BEFORE the backend evaluates, the cross-stage
// completion queues commit with the backend, and a completion is observed
// through current_response_front() on the cycle after it was staged.
struct Bench {
    Stats stats;
    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> acks;
    std::unique_ptr<ExternalMemoryInterface> mem;
    uint64_t cycle = 0;

    explicit Bench(std::unique_ptr<ExternalMemoryInterface> m) : mem(std::move(m)) {
        mem->set_response_queues(&responses, &acks);
    }

    // One cycle. Returns the completion visible during the NEXT cycle's
    // start (the committed queue front), popping it.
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

std::unique_ptr<MemPortSplitter> make_splitter(Stats& stats,
                                               const std::vector<uint32_t>& latencies,
                                               uint32_t write_latency = 0,
                                               uint32_t max_writes = 16) {
    std::vector<std::unique_ptr<ExternalMemoryInterface>> channels;
    for (uint32_t l : latencies) {
        channels.push_back(std::make_unique<FixedLatencyMemory>(l, stats, write_latency));
    }
    MemPortSplitter::Params p;
    p.num_channels = static_cast<uint32_t>(latencies.size());
    p.ch_sel_lsb = kSelLsb;
    p.line_bytes = kLineBytes;
    p.line_beats = 4;
    p.max_outstanding_writes = max_writes;
    return std::make_unique<MemPortSplitter>(p, std::move(channels));
}

// Cycle (bench.cycle at observation) on which a lone read staged before the
// bench's first step becomes visible.
uint64_t lone_read_visible_cycle(Bench& b, uint32_t line, uint32_t id) {
    b.mem->set_next_read_request(line, id);
    for (int i = 0; i < 200; ++i) {
        b.step();
        MemoryResponse r;
        if (b.take_response(r)) {
            REQUIRE(r.line_addr == line);
            REQUIRE(r.mshr_id == id);
            return b.cycle;
        }
    }
    FAIL("read never completed");
    return 0;
}

} // namespace

TEST_CASE("Port splitter: a lone read costs +1 request and +2 response over a direct attach",
          "[mem_port_splitter][timing]") {
    Stats s_bare;
    Bench bare(std::make_unique<FixedLatencyMemory>(17, s_bare));
    const uint64_t bare_cycle = lone_read_visible_cycle(bare, line_on_channel(2), 3);

    Stats s_split;
    Bench split(make_splitter(s_split, {17, 17, 17, 17}));
    const uint64_t split_cycle = lone_read_visible_cycle(split, line_on_channel(2), 3);

    // The direct attach: staged at cycle 0, visible at L+1.
    CHECK(bare_cycle == 18);
    CHECK(split_cycle == bare_cycle + 3);
}

TEST_CASE("Port splitter: the per-channel latency applies per channel",
          "[mem_port_splitter][timing]") {
    for (uint32_t ch = 0; ch < 4; ++ch) {
        Stats s;
        Bench b(make_splitter(s, {10, 20, 30, 40}));
        const uint64_t seen = lone_read_visible_cycle(b, line_on_channel(ch), ch);
        CHECK(seen == 10u + 10u * ch + 1u + 3u);
    }
}

TEST_CASE("Port splitter: completions are presented in issue order across skewed channels",
          "[mem_port_splitter][timing][reorder]") {
    // Read A (id 0) to the slow channel at cycle 0, read B (id 1) to the
    // fast channel at cycle 1. Direct attaches would show B at 1+10+1 = 12
    // and A at 0+20+1 = 21. Behind the splitter A is presented first,
    // visible at 21+3 = 24, and B's four beats stream out on the four cycles
    // after A's last beat, so B lands exactly four cycles after A.
    Stats s;
    Bench b(make_splitter(s, {10, 20}));
    const uint32_t line_a = line_on_channel(1);
    const uint32_t line_b = line_on_channel(0);
    std::vector<std::pair<uint64_t, uint32_t>> seen;  // (cycle, id)
    b.mem->set_next_read_request(line_a, 0);
    b.step();
    b.mem->set_next_read_request(line_b, 1);
    for (int i = 0; i < 80 && seen.size() < 2; ++i) {
        b.step();
        MemoryResponse r;
        if (b.take_response(r)) seen.emplace_back(b.cycle, r.mshr_id);
    }
    REQUIRE(seen.size() == 2);
    CHECK(seen[0].second == 0);
    CHECK(seen[0].first == 24);
    CHECK(seen[1].second == 1);
    CHECK(seen[1].first == 28);
    // The fast channel's read is not slowed on its own: with nothing older
    // outstanding it returns at its own latency.
    Stats s2;
    Bench b2(make_splitter(s2, {10, 20}));
    CHECK(lone_read_visible_cycle(b2, line_b, 1) == 10u + 1u + 3u);
}

TEST_CASE("Port splitter: two reads on one channel present back to back",
          "[mem_port_splitter][timing]") {
    // Same channel, consecutive cycles: the channel returns them in order
    // one cycle apart, and the presenter — one beat per cycle, four beats
    // per line — spaces the completions by the beat count, not by the
    // cycle apart they were issued.
    Stats s;
    Bench b(make_splitter(s, {12, 12}));
    const uint32_t l0 = line_on_channel(0, 0);
    const uint32_t l1 = line_on_channel(0, 1);
    std::vector<uint64_t> seen;
    b.mem->set_next_read_request(l0, 0);
    b.step();
    b.mem->set_next_read_request(l1, 1);
    for (int i = 0; i < 60 && seen.size() < 2; ++i) {
        b.step();
        MemoryResponse r;
        if (b.take_response(r)) seen.push_back(b.cycle);
    }
    REQUIRE(seen.size() == 2);
    CHECK(seen[0] == 12u + 1u + 3u);
    CHECK(seen[1] == seen[0] + 4u);
}

TEST_CASE("Port splitter: the posted-write bound is exact and the count falls on completion",
          "[mem_port_splitter][writes]") {
    Stats s;
    auto sp = make_splitter(s, {10, 10, 10, 10}, /*write_latency=*/40, /*max_writes=*/4);
    MemPortSplitter& split = *sp;
    Bench b(std::move(sp));
    const uint32_t line = line_on_channel(1);
    // Four admissions on consecutive cycles: each is admitted while the
    // committed count is below the bound.
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK_FALSE(b.mem->next_write_request_stall(line));
        b.mem->set_next_write_request(line + i);
        b.step();
        CHECK(split.current_outstanding_writes() == i + 1);
    }
    // The fifth is held: the bound holds every new burst, whichever channel.
    CHECK(b.mem->next_write_request_stall(line));
    CHECK(b.mem->next_write_request_stall(line_on_channel(3)));
    CHECK(b.mem->next_request_stall());
    // Completions retire admissions; the stall falls with the count.
    uint64_t first_fall = 0;
    for (int i = 0; i < 120; ++i) {
        b.step();
        b.take_ack();
        if (!b.mem->next_write_request_stall(line)) {
            first_fall = b.cycle;
            break;
        }
    }
    REQUIRE(first_fall != 0);
    CHECK(split.current_outstanding_writes() < 4);
    for (int i = 0; i < 120 && split.current_outstanding_writes() != 0; ++i) {
        b.step();
        b.take_ack();
    }
    CHECK(split.current_outstanding_writes() == 0);
    CHECK(split.current_splitter_idle());
}

TEST_CASE("Port splitter: the SM's port idle counts a write done at admission; the seam's waits for completion",
          "[mem_port_splitter][idle]") {
    Stats s;
    auto sp = make_splitter(s, {10, 10}, /*write_latency=*/6);
    MemPortSplitter& split = *sp;
    Bench b(std::move(sp));
    CHECK(b.mem->is_idle());
    CHECK(b.mem->current_port_idle());
    b.mem->set_next_write_request(line_on_channel(0));
    CHECK_FALSE(b.mem->is_idle());  // staged this cycle
    b.step();                       // in the splitter's slot
    CHECK_FALSE(b.mem->is_idle());
    b.step();                       // admitted to the channel: the SM sees its port idle
    CHECK(b.mem->is_idle());
    CHECK_FALSE(split.current_splitter_idle());
    CHECK_FALSE(b.mem->current_port_idle());
    uint64_t idle_at = 0;
    for (int i = 0; i < 40; ++i) {
        b.step();
        b.take_ack();
        if (b.mem->current_port_idle()) {
            idle_at = b.cycle;
            break;
        }
    }
    // Admission at the channel on cycle 2 (staged 0, splitter 1, channel
    // slot 2), the channel counts W = 6 from its drain at cycle 3: the ack is
    // staged at 2 + 6 = 8, visible to the splitter at 9, whose decrement
    // commits at the end of 9 — the seam is idle from cycle 9's end.
    CHECK(idle_at == 9);
    // A read holds the SM's own idle until its completion is consumed.
    b.mem->set_next_read_request(line_on_channel(1), 0);
    for (int i = 0; i < 30; ++i) {
        b.step();
        MemoryResponse r;
        if (b.take_response(r)) break;
        CHECK_FALSE(b.mem->is_idle());
    }
    b.step();
    CHECK(b.mem->is_idle());
    CHECK(b.mem->current_port_idle());
}

TEST_CASE("Port splitter: one channel is a transparent pass-through",
          "[mem_port_splitter][pass_through]") {
    Stats s_bare;
    Bench bare(std::make_unique<FixedLatencyMemory>(17, s_bare));
    Stats s_one;
    Bench one(make_splitter(s_one, {17}));
    CHECK(lone_read_visible_cycle(bare, 5, 2) == lone_read_visible_cycle(one, 5, 2));

    // The write completion lands on the same cycle too, and the staged-read
    // peek forwards.
    auto ack_cycle = [](Bench& b) {
        b.mem->set_next_write_request(9);
        for (int i = 0; i < 60; ++i) {
            b.step();
            if (b.take_ack()) return b.cycle;
        }
        return uint64_t{0};
    };
    CHECK(ack_cycle(bare) == ack_cycle(one));
    CHECK(s_one.external_memory_reads == s_bare.external_memory_reads);
    CHECK(s_one.external_memory_writes == s_bare.external_memory_writes);
    CHECK_FALSE(one.mem->next_read_request_staged());
    one.mem->set_next_read_request(1, 0);
    CHECK(one.mem->next_read_request_staged());
}

TEST_CASE("Port splitter: the factory builds the seam only for a multi-SM machine",
          "[mem_port_splitter][factory]") {
    Stats s;
    SimConfig one_sm;
    one_sm.num_sms = 1;
    one_sm.validate();
    auto bare = make_external_memory(one_sm, s);
    CHECK(dynamic_cast<FixedLatencyMemory*>(bare.get()) != nullptr);

    SimConfig two_sm;
    two_sm.num_sms = 2;
    two_sm.validate();
    auto seam = make_external_memory(two_sm, s);
    auto* split = dynamic_cast<MemPortSplitter*>(seam.get());
    REQUIRE(split != nullptr);
    CHECK(split->num_channels() == 4);
    CHECK_FALSE(split->pass_through());
    // The derived latencies: L + offset + skew * c.
    const std::vector<uint32_t> lat = two_sm.mem_channel_latencies();
    REQUIRE(lat.size() == 4);
    for (uint32_t c = 0; c < 4; ++c) {
        CHECK(lat[c] == two_sm.external_memory_latency_cycles +
                            two_sm.mem_channel_latency_offset_cycles +
                            two_sm.mem_channel_latency_skew_cycles * c);
    }
    // Channel = byte_address[12 +: 2].
    CHECK(split->channel_of(0x0000 / 128) == 0);
    CHECK(split->channel_of(0x1000 / 128) == 1);
    CHECK(split->channel_of(0x2080 / 128) == 2);
    CHECK(split->channel_of(0x3F80 / 128) == 3);
    CHECK(split->channel_of(0x4000 / 128) == 0);

    SimConfig one_channel = two_sm;
    one_channel.mem_channels_per_sm = 1;
    one_channel.validate();
    auto direct = make_external_memory(one_channel, s);
    CHECK(dynamic_cast<FixedLatencyMemory*>(direct.get()) != nullptr);

    SimConfig explicit_list = two_sm;
    explicit_list.mem_channel_latency_cycles = {5, 6, 7, 8};
    explicit_list.validate();
    CHECK(explicit_list.mem_channel_latencies() == std::vector<uint32_t>{5, 6, 7, 8});
}

TEST_CASE("Port splitter: configuration validation", "[mem_port_splitter][config]") {
    SimConfig c;
    c.mem_channels_per_sm = 3;
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c = SimConfig{};
    c.mem_ch_sel_lsb = 5;  // below the line offset width
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c = SimConfig{};
    c.mem_ch_sel_lsb = 31;  // field runs past bit 31
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c = SimConfig{};
    c.mem_channel_latency_cycles = {1, 2};  // not one per channel
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c = SimConfig{};
    c.mem_splitter_max_outstanding_writes = 2;  // below the channel count
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c = SimConfig{};
    c.mem_channel_write_complete_cycles = 0;
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);

    // The CLI list form.
    SimConfig cli;
    const char* argv[] = {"gpu_sim", "--mem-channel-latency-cycles=25,32,39,46",
                          "--mem-channels-per-sm=4", "--mem-ch-sel-lsb=16"};
    cli.apply_cli_overrides(4, const_cast<char**>(argv));
    cli.validate();
    CHECK(cli.mem_channel_latency_cycles == std::vector<uint32_t>{25, 32, 39, 46});
    CHECK(cli.mem_ch_sel_lsb == 16);
}

TEST_CASE("Port splitter: a channel's write completion stands at admission + W and the count falls the cycle after",
          "[mem_port_splitter][writes][timing]") {
    // The completion stands at the splitter W = mem_channel_write_complete_cycles
    // = 4 cycles after the channel admitted the burst (the derivation is
    // config.h's, from the harness slave's registered `wr_complete` pulse),
    // and the splitter's posted count — which
    // the seam's idle and the posted-write bound both read — falls at the
    // end of that cycle, reading lower from admission + W + 1. Staged at
    // cycle 0, the write is in the splitter's slot at 1 and admitted by the
    // channel at 2. A count that fell at the final beat (W = 3) or a
    // completion read live rather than registered would each move the fall
    // a cycle early.
    SimConfig defaults;
    CHECK(defaults.mem_channel_write_complete_cycles == 4u);
    for (uint32_t w : {4u, 3u, 9u}) {
        CAPTURE(w);
        SimConfig c;
        c.num_sms = 2;
        c.mem_channel_write_complete_cycles = w;
        c.validate();
        Stats s;
        auto mem = make_external_memory(c, s);
        auto* split = dynamic_cast<MemPortSplitter*>(mem.get());
        REQUIRE(split != nullptr);
        Bench b(std::move(mem));
        b.mem->set_next_write_request(line_on_channel(2));
        const uint64_t admission = 2;
        std::vector<uint32_t> count;  // count[k]: the committed count in cycle k
        count.push_back(split->current_outstanding_writes());
        for (int i = 0; i < 20; ++i) {
            b.step();
            b.take_ack();
            count.push_back(split->current_outstanding_writes());
        }
        CHECK(count[0] == 0u);
        for (uint64_t k = 1; k < admission + w + 1; ++k) {
            CAPTURE(k);
            CHECK(count[k] == 1u);
        }
        CHECK(count[admission + w + 1] == 0u);
    }
}
