// The per-SM pipelined memory link at the soc composition's port seam (spec
// §5.6's multi-SM port-seam paragraph, §6.8's RTL and simulator notes),
// pinned against the RTL it mirrors (rtl/core/mem_port_link.sv and
// mem_port_link_far.sv) rather than against its own implementation:
//   * a command the SM stages at tick N stands in the downstream slot at
//     N + STAGES + 4 — STAGES + 3 past the bare seam's N + 1 — and nothing
//     reaches the downstream earlier;
//   * a completion the downstream stages at tick P is visible to the SM at
//     P + STAGES + 2 — STAGES + 1 past the bare seam's P + 1;
//   * the far end presents one beat per cycle: a write burst holds the face
//     LINE_BEATS cycles and a read one, a refused write stands with every
//     later command behind it in acceptance order, and an interleaved stream
//     matches an RTL-derived presentation schedule command for command;
//   * the SM transport's own burst occupancy holds its next write for
//     LINE_BEATS cycles (one burst per LINE_BEATS + 1) but never a read;
//   * the far end's stop reaches the SM's write drain STAGES + 1 cycles after
//     the FIFO occupancy that raised it (STAGES after the tick that computed
//     it), against a downstream that never takes a write the SM gets exactly
//     the whole bursts the RTL's 17-beat headroom bound admits, and a read
//     still passes the stop;
//   * the SM's idle view excludes posted writes in the link while the seam's
//     idle includes them;
//   * the factory places the link exactly where the soc seam applies, and
//     the configuration keys carry the RTL's elaboration guard.
//
// Tick convention (the TimingModel's): a requester stages into the link's
// slot during tick N (a read before the port evaluates, the write drain after
// it, reading the backward stall), the slot is current in tick N + 1, and a
// downstream slot staged during tick H is current — "admitted" — in H + 1.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/mem_port_link.h"
#include "gpu_sim/timing/mem_port_splitter.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"
#include "temp_json.h"

#ifdef GPU_SIM_USE_DRAMSIM3
#include "gpu_sim/timing/dramsim3_memory.h"
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace gpu_sim;

namespace {

// A downstream port whose every observable is scripted: it records the tick
// at which each command stands in its slot, refuses writes on the ticks a
// predicate names, and stages completions on the ticks a schedule names.
class ScriptedPort : public ExternalMemoryInterface {
public:
    struct Admit {
        uint64_t cycle = 0;
        bool is_write = false;
        uint32_t line = 0;
        uint32_t id = 0;
    };

    uint64_t cycle = 0;  // the tick being evaluated
    std::vector<Admit> admits;
    std::function<bool(uint64_t)> refuse_write = [](uint64_t) { return false; };
    std::map<uint64_t, std::vector<MemoryResponse>> scheduled;
    bool idle = true;
    bool port_idle = true;

    void evaluate_fabric() override {
        cycle++;
        if (rd_cur_.valid) admits.push_back({cycle, false, rd_cur_.line_addr, rd_cur_.mshr_id});
        if (wr_cur_.valid) admits.push_back({cycle, true, wr_cur_.line_addr, 0});
        auto it = scheduled.find(cycle);
        if (it != scheduled.end() && responses_ != nullptr) {
            for (const MemoryResponse& r : it->second) responses_->stage_push(r);
        }
    }
    void evaluate_dram() override {}
    void commit() override {
        rd_cur_ = rd_next_;
        rd_next_ = PendingMemoryRequest{};
        wr_cur_ = wr_next_;
        wr_next_ = PendingMemoryRequest{};
    }
    void reset() override {}
    void set_response_queues(RegFifo<MemoryResponse>* responses,
                             RegFifo<MemoryResponse>* write_acks) override {
        responses_ = responses;
        write_acks_ = write_acks;
    }
    void set_next_read_request(uint32_t line_addr, uint32_t mshr_id) override {
        rd_next_ = PendingMemoryRequest{true, line_addr, mshr_id};
    }
    void set_next_write_request(uint32_t line_addr) override {
        wr_next_ = PendingMemoryRequest{true, line_addr, 0};
    }
    bool next_request_stall() const override { return refuse_write(cycle); }
    bool next_read_request_staged() const override { return rd_next_.valid; }
    bool submit_read(uint32_t, uint32_t) override { return false; }
    bool submit_write(uint32_t) override { return false; }
    bool current_has_response() const override {
        return responses_ != nullptr && !responses_->current_empty();
    }
    const MemoryResponse& current_response_front() const override {
        return responses_->current_front();
    }
    void stage_response_pop() override { responses_->stage_pop(); }
    bool current_has_write_ack() const override {
        return write_acks_ != nullptr && !write_acks_->current_empty();
    }
    const MemoryResponse& current_write_ack_front() const override {
        return write_acks_->current_front();
    }
    void stage_write_ack_pop() override { write_acks_->stage_pop(); }
    size_t write_ack_count() const override {
        return write_acks_ != nullptr ? write_acks_->current_size() : 0u;
    }
    bool is_idle() const override { return idle; }
    bool current_port_idle() const override { return port_idle; }
    size_t in_flight_count() const override { return 0; }
    size_t response_count() const override { return 0; }

private:
    RegFifo<MemoryResponse>* responses_ = nullptr;
    RegFifo<MemoryResponse>* write_acks_ = nullptr;
    PendingMemoryRequest rd_next_, rd_cur_, wr_next_, wr_cur_;
};

MemPortLink::Params link_params(uint32_t stages = 2, uint32_t depth = 16, uint32_t stop_at = 10) {
    MemPortLink::Params p;
    p.stages = stages;
    p.fifo_depth = depth;
    p.stop_at = stop_at;
    p.line_beats = 4;
    p.write_port_hold = 4;
    return p;
}

// The link over a scripted downstream, driven in the TimingModel's order.
struct LinkBench {
    Stats stats;
    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> acks;
    ScriptedPort* port = nullptr;
    std::unique_ptr<MemPortLink> link;
    uint64_t cycle = 0;

    explicit LinkBench(const MemPortLink::Params& p) {
        auto sp = std::make_unique<ScriptedPort>();
        port = sp.get();
        link = std::make_unique<MemPortLink>(p, std::move(sp));
        link->set_response_queues(&responses, &acks);
    }

    struct Result {
        bool stall = false;        // the backward stall the write drain read
        bool write_taken = false;  // a write was staged this tick
    };
    // One tick: an optional read staged before the port evaluates, then the
    // write drain (staging only when the backward stall is low), then the
    // commit of the link and the SM-side queues.
    Result tick(std::optional<std::pair<uint32_t, uint32_t>> read = std::nullopt,
                std::optional<uint32_t> write = std::nullopt) {
        cycle++;
        if (read) link->set_next_read_request(read->first, read->second);
        link->evaluate();
        Result r;
        r.stall = link->next_write_request_stall(write ? *write : 0u);
        if (write && !r.stall) {
            link->set_next_write_request(*write);
            r.write_taken = true;
        }
        link->commit();
        responses.commit();
        acks.commit();
        return r;
    }
    // Ticks until the downstream has seen `n` commands (bounded).
    void run_until_admits(size_t n, int budget = 400) {
        for (int i = 0; i < budget && port->admits.size() < n; ++i) tick();
        REQUIRE(port->admits.size() >= n);
    }
};

} // namespace

// ---------------------------------------------------------------------------
// Latency
// ---------------------------------------------------------------------------

TEST_CASE("Memory link: a command staged at N stands in the downstream slot at N + STAGES + 4",
          "[mem_port_link][timing]") {
    // RTL: rank 0 captures on the acceptance edge (tick N + 1), the beat is in
    // the last near rank during N + 1 + STAGES, the far capture during
    // N + STAGES + 2, the FIFO during N + STAGES + 3 (popped at once into an
    // empty presentation register) and on the splitter's face during
    // N + STAGES + 4. A bare seam admits it at N + 1, so the link adds
    // STAGES + 3; a link that handed on arrival at the far capture, or that
    // skipped the presentation register, would land a cycle or two early.
    for (uint32_t stages : {1u, 2u, 3u}) {
        for (bool is_write : {false, true}) {
            CAPTURE(stages, is_write);
            LinkBench b(link_params(stages, 16, 8));
            for (int i = 0; i < 3; ++i) b.tick();  // the link settles idle
            const uint64_t n = b.cycle + 1;
            if (is_write) {
                REQUIRE(b.tick(std::nullopt, 0x40u).write_taken);
            } else {
                b.tick(std::make_pair(0x40u, 7u));
            }
            REQUIRE(b.cycle == n);
            // Negative space: nothing reaches the downstream before the
            // command's own cycle.
            for (uint64_t c = n + 1; c < n + stages + 4; ++c) {
                b.tick();
                CHECK(b.port->admits.empty());
            }
            b.tick();
            REQUIRE(b.port->admits.size() == 1);
            CHECK(b.port->admits[0].cycle == n + stages + 4);
            CHECK(b.port->admits[0].is_write == is_write);
            CHECK(b.port->admits[0].line == 0x40u);
            if (!is_write) CHECK(b.port->admits[0].id == 7u);
        }
    }
}

TEST_CASE("Memory link: a downstream completion staged at P is visible to the SM at P + STAGES + 2",
          "[mem_port_link][timing]") {
    // RTL: the splitter's presentation register is captured by the far end's
    // response rank and crosses STAGES pure ranks with no flow control —
    // STAGES + 1 past the bare seam's P + 1. Checked on every tick in
    // between, so a completion that leaked early (or a rank count off by
    // one) fails at the exact cycle.
    for (uint32_t stages : {1u, 2u, 3u}) {
        CAPTURE(stages);
        LinkBench b(link_params(stages, 16, 8));
        const uint64_t p = 10;
        MemoryResponse r;
        r.line_addr = 0x55;
        r.mshr_id = 3;
        b.port->scheduled[p].push_back(r);
        while (b.cycle < p + stages) {
            b.tick();
            CHECK_FALSE(b.link->current_has_response());
        }
        b.tick();  // tick P + STAGES + 1 commits it: visible in P + STAGES + 2
        REQUIRE(b.link->current_has_response());
        CHECK(b.link->current_response_front().line_addr == 0x55u);
        CHECK(b.link->current_response_front().mshr_id == 3u);
    }
}

TEST_CASE("Memory link: back-to-back reads cross one per cycle in both directions",
          "[mem_port_link][timing][throughput]") {
    // A read is one command beat, so the far face presents reads on
    // consecutive cycles and the response ranks carry one completion per
    // cycle: three reads staged on three consecutive ticks are all in flight
    // together. A link that serialized a command behind the previous one's
    // response, or charged a read the burst's face occupancy, would space
    // them out.
    LinkBench b(link_params());
    b.tick(std::make_pair(0x10u, 0u));
    b.tick(std::make_pair(0x11u, 1u));
    b.tick(std::make_pair(0x12u, 2u));
    b.run_until_admits(3);
    REQUIRE(b.port->admits.size() == 3);
    CHECK(b.port->admits[0].cycle == 1 + 6);
    CHECK(b.port->admits[1].cycle == 2 + 6);
    CHECK(b.port->admits[2].cycle == 3 + 6);
    for (uint32_t i = 0; i < 3; ++i) CHECK(b.port->admits[i].id == i);

    LinkBench rb(link_params());
    MemoryResponse r0, r1;
    r0.mshr_id = 0;
    r1.mshr_id = 1;
    rb.port->scheduled[5].push_back(r0);
    rb.port->scheduled[6].push_back(r1);
    std::vector<std::pair<uint64_t, uint32_t>> seen;
    for (int i = 0; i < 20; ++i) {
        rb.tick();
        if (rb.link->current_has_response()) {
            seen.emplace_back(rb.cycle + 1, rb.link->current_response_front().mshr_id);
            rb.link->stage_response_pop();
        }
    }
    REQUIRE(seen.size() == 2);
    CHECK(seen[0] == std::make_pair(uint64_t{9}, 0u));
    CHECK(seen[1] == std::make_pair(uint64_t{10}, 1u));
}

// ---------------------------------------------------------------------------
// The far end's presentation face
// ---------------------------------------------------------------------------

TEST_CASE("Memory link: a write burst holds the far face four cycles, a read one",
          "[mem_port_link][timing][face]") {
    SECTION("a read behind a write waits out the burst's beats") {
        // W staged at 1 is on the face at 7 with its three further beats on
        // 8..10; the read staged at 2 would stand at 8 on an empty face and
        // stands at 11, the cycle after the burst's last beat (RTL: the
        // presentation register takes one FIFO entry, one beat, per cycle).
        LinkBench b(link_params());
        REQUIRE(b.tick(std::nullopt, 0x20u).write_taken);
        b.tick(std::make_pair(0x21u, 4u));
        b.run_until_admits(2);
        CHECK(b.port->admits[0].is_write);
        CHECK(b.port->admits[0].cycle == 7);
        CHECK_FALSE(b.port->admits[1].is_write);
        CHECK(b.port->admits[1].cycle == 11);
    }
    SECTION("a write behind a read follows it on the next cycle") {
        LinkBench b(link_params());
        b.tick(std::make_pair(0x21u, 4u));
        REQUIRE(b.tick(std::nullopt, 0x20u).write_taken);
        b.run_until_admits(2);
        CHECK_FALSE(b.port->admits[0].is_write);
        CHECK(b.port->admits[0].cycle == 7);
        CHECK(b.port->admits[1].is_write);
        CHECK(b.port->admits[1].cycle == 8);
    }
}

TEST_CASE("Memory link: a refused write stands at the face and every later command waits behind it",
          "[mem_port_link][timing][face][ordering]") {
    // The downstream refuses writes on ticks up to 26. W (staged 1) reaches
    // the face at hand tick 6 and stands there; the read staged behind it
    // and a second write are held in acceptance order — a read is never
    // refused downstream, so a link that let it overtake would show it at
    // its free-face cycle 8. Once the refusal lifts W is handed at 27 (in
    // the slot at 28), the read follows its four beats (32) and the second
    // write the read's one (33).
    LinkBench b(link_params());
    b.port->refuse_write = [](uint64_t c) { return c <= 26; };
    REQUIRE(b.tick(std::nullopt, 0x30u).write_taken);  // tick 1
    b.tick(std::make_pair(0x31u, 9u));                  // tick 2
    for (int i = 0; i < 3; ++i) b.tick();               // ticks 3..5: the SM's hold
    REQUIRE(b.tick(std::nullopt, 0x32u).write_taken);  // tick 6
    for (int i = 0; i < 20; ++i) {
        b.tick();
        CHECK(b.port->admits.empty());
    }
    b.run_until_admits(3);
    REQUIRE(b.port->admits.size() == 3);
    CHECK(b.port->admits[0].line == 0x30u);
    CHECK(b.port->admits[0].cycle == 28);
    CHECK(b.port->admits[1].line == 0x31u);
    CHECK(b.port->admits[1].cycle == 32);
    CHECK(b.port->admits[2].line == 0x32u);
    CHECK(b.port->admits[2].cycle == 33);
}

TEST_CASE("Memory link: an interleaved read/write stream matches the RTL presentation schedule",
          "[mem_port_link][timing][face][ordering]") {
    // A reference schedule written from the RTL's structure, not the
    // simulator's: a command accepted at a (the tick after it was staged)
    // can be handed to the downstream from a + STAGES + 2, after the
    // previous command's beats (four for a write, one for a read) have left
    // the presentation register, and — for a write — on a tick the
    // downstream does not refuse; it then stands in the downstream slot the
    // tick after. Commands are handed strictly in acceptance order. The
    // stream mixes reads staged inside the SM's write hold, writes issued at
    // the hold's cadence and two refusal windows.
    LinkBench b(link_params());
    b.port->refuse_write = [](uint64_t c) { return (c >= 20 && c <= 24) || (c >= 51 && c <= 53); };
    struct Cmd {
        uint64_t accept = 0;
        bool is_write = false;
        uint32_t line = 0;
    };
    std::vector<Cmd> accepted;
    // A deterministic mix: on each of 60 ticks stage a read on the ticks the
    // pattern names and try a write on others.
    uint32_t line = 0x100;
    for (uint32_t t = 1; t <= 60; ++t) {
        std::optional<std::pair<uint32_t, uint32_t>> rd;
        std::optional<uint32_t> wr;
        if (t % 7 == 2 || t % 11 == 5) rd = std::make_pair(line++, t & 0xF);
        if (t % 3 != 0) wr = line;
        const uint32_t rd_line = rd ? rd->first : 0;
        const LinkBench::Result r = b.tick(rd, wr);
        // Within one tick the read slot is captured ahead of the write slot.
        if (rd) accepted.push_back({b.cycle + 1, false, rd_line});
        if (r.write_taken) accepted.push_back({b.cycle + 1, true, line++});
    }
    b.run_until_admits(accepted.size(), 600);
    REQUIRE(b.port->admits.size() == accepted.size());
    uint64_t face_free = 0;
    for (size_t i = 0; i < accepted.size(); ++i) {
        CAPTURE(i);
        uint64_t hand = std::max(accepted[i].accept + 4, face_free);
        while (accepted[i].is_write && b.port->refuse_write(hand)) ++hand;
        face_free = hand + (accepted[i].is_write ? 4 : 1);
        CHECK(b.port->admits[i].is_write == accepted[i].is_write);
        CHECK(b.port->admits[i].line == accepted[i].line);
        CHECK(b.port->admits[i].cycle == hand + 1);
    }
}

// ---------------------------------------------------------------------------
// The SM transport's write hold and the far end's stop
// ---------------------------------------------------------------------------

TEST_CASE("Memory link: the SM transport takes one write burst per five cycles and never holds a read",
          "[mem_port_link][timing][hold]") {
    // §5.6: a burst holds the SM's port for LINE_BEATS cycles from its
    // acceptance, and the next record is taken on the cycle the last beat is
    // accepted. A write drain trying every tick is therefore staged on ticks
    // 1, 6, 11, ...; the stall reads high on exactly the four ticks after
    // each staging. A missing hold would take a write every tick; an
    // off-by-one would show 4 or 6.
    LinkBench b(link_params());
    std::vector<uint64_t> taken;
    std::vector<uint64_t> stalled;
    for (uint32_t t = 1; t <= 21; ++t) {
        const LinkBench::Result r = b.tick(std::nullopt, 0x200u + t);
        if (r.write_taken) taken.push_back(b.cycle);
        if (r.stall) stalled.push_back(b.cycle);
    }
    CHECK(taken == std::vector<uint64_t>{1, 6, 11, 16, 21});
    CHECK(stalled == std::vector<uint64_t>{2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20});

    // A read staged inside the hold is taken by the link that very tick: it
    // is accepted on the next and stands on the face right after the first
    // burst's beats, ahead of the second burst.
    LinkBench h(link_params());
    REQUIRE(h.tick(std::nullopt, 0x300u).write_taken);  // tick 1
    const LinkBench::Result in_hold = h.tick(std::make_pair(0x301u, 2u), 0x302u);  // tick 2
    CHECK(in_hold.stall);
    CHECK_FALSE(in_hold.write_taken);
    h.run_until_admits(2);
    CHECK(h.port->admits[0].line == 0x300u);
    CHECK(h.port->admits[1].line == 0x301u);
    CHECK_FALSE(h.port->admits[1].is_write);
    CHECK(h.port->admits[1].cycle == 11);
}

TEST_CASE("Memory link: the stop reaches the write drain STAGES cycles after the tick that computed it (STAGES + 1 after the occupancy)",
          "[mem_port_link][timing][stop]") {
    // The downstream refuses every write until tick 60. The SM's drain tries
    // a write every tick; each burst's beats reach the far capture rank at
    // acceptance + 3 .. + 6. The RTL far end registers its FIFO occupancy
    // (beats past the capture rank, less the presentation register and its
    // skid once both hold a beat) against STOP_AT = 10 and the SM sees it
    // STAGES + 1 cycles later. Bursts are staged at 1, 6, 11, 16: by tick 18
    // the twelfth beat is captured (occupancy 10), so the drain is held from
    // tick 20's view, and the fifth burst — next due at 21 by the hold
    // alone — is refused on 21 and every tick after until the drain empties.
    // RTL cross-check: mem_port_link's own bench stops the SM after
    // STOP_AT + 2 * STAGES + 3 = 17 beats against a never-clearing stall;
    // at one burst per five cycles that bound admits exactly four whole
    // bursts (16 beats) and the fifth burst's first beat is the one refused.
    const MemPortLink::Params p = link_params();
    LinkBench b(p);
    b.port->refuse_write = [](uint64_t c) { return c < 60; };
    std::vector<uint64_t> taken;
    std::map<uint64_t, bool> stall_at;
    std::map<uint64_t, uint32_t> fifo_at;
    uint32_t max_fifo = 0;
    bool read_staged = false;
    for (uint32_t t = 1; t <= 40; ++t) {
        std::optional<std::pair<uint32_t, uint32_t>> rd;
        // A read staged while the stop stands: the stop gates writes only.
        if (t == 30) {
            rd = std::make_pair(0x4FFu, 5u);
            read_staged = true;
        }
        const LinkBench::Result r = b.tick(rd, 0x400u + static_cast<uint32_t>(taken.size()));
        if (r.write_taken) taken.push_back(b.cycle);
        stall_at[b.cycle] = r.stall;
        fifo_at[b.cycle] = b.link->current_far_fifo_beats();
        max_fifo = std::max(max_fifo, b.link->current_far_fifo_beats());
    }
    REQUIRE(read_staged);
    CHECK(taken == std::vector<uint64_t>{1, 6, 11, 16});
    // The drain is held continuously from the fourth burst's acceptance:
    // first by the transport's hold (17..20), then by the stop.
    for (uint64_t c = 17; c <= 40; ++c) {
        CAPTURE(c);
        CHECK(stall_at[c]);
    }
    // The stop rose off the occupancy computed at tick 18, not earlier: on
    // tick 16 the drain was free (the fourth burst was taken).
    CHECK(fifo_at[17] < p.stop_at);
    CHECK(fifo_at[18] >= p.stop_at);
    // Outside the transport's hold the stall is exactly the stop condition
    // as it stood STAGES ticks earlier.
    for (uint64_t c = 1 + p.stages; c <= 40; ++c) {
        bool hold = false;
        for (uint64_t s : taken) hold = hold || (c >= s + 1 && c <= s + 4);
        if (hold) continue;
        CAPTURE(c);
        CHECK(stall_at[c] == (fifo_at[c - p.stages] >= p.stop_at));
    }
    // The headroom guard: the FIFO never holds more than its depth.
    CHECK(max_fifo <= p.fifo_depth);
    CHECK(taken.size() * 4u <= p.stop_at + 2u * p.stages + 3u);

    // Once the downstream takes writes, everything drains in acceptance
    // order — the four bursts, the read accepted under the stop, then the
    // fifth burst the drain finally gets in — and nothing is lost.
    for (int i = 0; i < 200 && taken.size() < 5; ++i) {
        const LinkBench::Result r = b.tick(std::nullopt, 0x400u + static_cast<uint32_t>(taken.size()));
        if (r.write_taken) taken.push_back(b.cycle);
        stall_at[b.cycle] = r.stall;
        fifo_at[b.cycle] = b.link->current_far_fifo_beats();
    }
    REQUIRE(taken.size() == 5);
    CHECK(taken[4] > 60);
    // The stop's fall reaches the drain through the same ranks as its rise:
    // the fifth burst is taken on the first tick whose STAGES-old occupancy
    // is below STOP_AT, and not a tick before.
    CHECK(fifo_at[taken[4] - p.stages] < p.stop_at);
    CHECK(fifo_at[taken[4] - p.stages - 1] >= p.stop_at);
    for (uint64_t c = 41; c <= taken[4]; ++c) {
        CAPTURE(c);
        CHECK(stall_at[c] == (fifo_at[c - p.stages] >= p.stop_at));
    }
    b.run_until_admits(6);
    REQUIRE(b.port->admits.size() == 6);
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(b.port->admits[i].is_write);
        CHECK(b.port->admits[i].line == 0x400u + i);
    }
    CHECK_FALSE(b.port->admits[4].is_write);
    CHECK(b.port->admits[4].line == 0x4FFu);
    CHECK(b.port->admits[5].is_write);
    CHECK(b.port->admits[5].line == 0x404u);
    // The first burst is handed on the first tick the refusal lifts.
    CHECK(b.port->admits[0].cycle == 61);
}

TEST_CASE("Memory link: the headroom bound holds at every legal depth against a never-clearing stall",
          "[mem_port_link][stop]") {
    // The two non-default shapes the RTL link is elaborated at in tier 1
    // (STAGES = 1 with FIFO_DEPTH 8 / STOP_AT 4, and STAGES = 3 with 16 / 8),
    // plus the tightest legal FIFO at the default stop. Whatever the shape,
    // the FIFO never exceeds its depth, the SM never gets more beats in
    // than the RTL's bound STOP_AT + 2 * STAGES + 3, and the stop does bind
    // (the drain is eventually held for good).
    struct Shape {
        uint32_t stages, depth, stop_at;
    };
    for (const Shape& s : {Shape{1, 8, 4}, Shape{3, 16, 8}, Shape{2, 15, 10}}) {
        CAPTURE(s.stages, s.depth, s.stop_at);
        const MemPortLink::Params p = link_params(s.stages, s.depth, s.stop_at);
        LinkBench b(p);
        b.port->refuse_write = [](uint64_t) { return true; };
        uint32_t taken = 0;
        uint32_t max_fifo = 0;
        uint64_t last_taken = 0;
        for (uint32_t t = 1; t <= 120; ++t) {
            if (b.tick(std::nullopt, 0x500u + t).write_taken) {
                ++taken;
                last_taken = b.cycle;
            }
            max_fifo = std::max(max_fifo, b.link->current_far_fifo_beats());
        }
        CHECK(max_fifo <= s.depth);
        CHECK(taken * 4u <= s.stop_at + 2u * s.stages + 3u);
        CHECK(taken >= 1u);
        CHECK(last_taken < 60u);
    }
}

TEST_CASE("Memory link: a stop threshold below one burst still bounds the FIFO at its depth",
          "[mem_port_link][stop]") {
    // STAGES = 1, FIFO_DEPTH = 4, STOP_AT = 1 satisfies the RTL guard
    // (4 >= 1 + 2 + 1) and the configuration's. The RTL's waitrequest stops
    // the SM's master between beats, so against a downstream that never
    // takes a write the SM gets at most STOP_AT + 2 * STAGES + 3 = 6 beats
    // in — the first burst whole, the second refused at its first beat —
    // and the FIFO never holds more than its four entries. A stop that only
    // gates the start of a whole burst lets a second burst in once the
    // first burst's beats are past the stop's sampling, and the modeled FIFO
    // then exceeds a depth the RTL cannot exceed.
    const MemPortLink::Params p = link_params(1, 4, 1);
    LinkBench b(p);
    b.port->refuse_write = [](uint64_t) { return true; };
    uint32_t taken = 0;
    uint32_t max_fifo = 0;
    for (uint32_t t = 1; t <= 120; ++t) {
        if (b.tick(std::nullopt, 0x500u + t).write_taken) ++taken;
        max_fifo = std::max(max_fifo, b.link->current_far_fifo_beats());
    }
    CAPTURE(taken, max_fifo);
    CHECK(taken == 1u);
    CHECK(max_fifo <= p.fifo_depth);
}

// ---------------------------------------------------------------------------
// Idle
// ---------------------------------------------------------------------------

TEST_CASE("Memory link: the SM's idle excludes posted writes in the link; the seam's includes them",
          "[mem_port_link][idle]") {
    SECTION("a write the downstream refuses") {
        // The burst holds the SM's transport for four cycles (not idle), then
        // stands at the far face: posted, so the SM's view is idle while the
        // seam's is not — the term the composition registers into the joins.
        LinkBench b(link_params());
        b.port->refuse_write = [](uint64_t c) { return c < 30; };
        CHECK(b.link->is_idle());
        CHECK(b.link->current_port_idle());
        REQUIRE(b.tick(std::nullopt, 0x60u).write_taken);  // staged: tick 1
        for (int i = 0; i < 4; ++i) {
            b.tick();  // ticks 2..5: accepted, then held by the transport
            CHECK_FALSE(b.link->is_idle());
            CHECK_FALSE(b.link->current_port_idle());
        }
        b.tick();  // tick 6: the transport is free; the write is still in the link
        for (int i = 0; i < 20; ++i) {
            CHECK(b.link->is_idle());
            CHECK_FALSE(b.link->current_port_idle());
            CHECK(b.link->in_flight_count() == 1u);
            b.tick();
        }
        // Handed at 30: from then on the burst is the downstream's and the
        // far face's, and the seam reads busy until its beats have left.
        while (b.cycle < 33) {
            b.tick();
            CHECK_FALSE(b.link->current_port_idle());
        }
        for (int i = 0; i < 4; ++i) b.tick();
        CHECK(b.link->current_port_idle());
        CHECK(b.link->is_idle());
    }
    SECTION("the seam's idle waits for the downstream's own seam idle") {
        LinkBench b(link_params());
        b.port->port_idle = false;
        b.tick();
        CHECK(b.link->is_idle());
        CHECK_FALSE(b.link->current_port_idle());
        b.port->idle = false;
        CHECK_FALSE(b.link->is_idle());
    }
    SECTION("a read in either direction holds the SM's idle") {
        LinkBench b(link_params());
        b.tick(std::make_pair(0x70u, 1u));  // staged
        CHECK_FALSE(b.link->is_idle());
        // In the link (accepted at 2, handed on tick 6) through tick 5.
        while (b.cycle < 5) {
            b.tick();
            CHECK_FALSE(b.link->is_idle());
        }
        // Handed: from tick 6's edge the read is the downstream's (its slot
        // at 7), and the downstream's own idle speaks for it.
        b.tick();
        CHECK(b.link->is_idle());
        b.tick();
        REQUIRE(b.port->admits.size() == 1);
        CHECK(b.port->admits[0].cycle == 7);
        CHECK(b.link->is_idle());
        b.port->idle = false;
        CHECK_FALSE(b.link->is_idle());
        b.port->idle = true;
        // The completion crossing back, then sitting unconsumed.
        MemoryResponse r;
        r.mshr_id = 1;
        b.port->scheduled[b.cycle + 1].push_back(r);
        for (int i = 0; i < 4; ++i) {
            b.tick();
            CHECK_FALSE(b.link->is_idle());
            CHECK_FALSE(b.link->current_port_idle());
        }
        REQUIRE(b.link->current_has_response());
        b.tick();
        CHECK_FALSE(b.link->is_idle());  // still unconsumed
        b.link->stage_response_pop();
        b.tick();
        CHECK(b.link->is_idle());
        CHECK(b.link->current_port_idle());
    }
}

TEST_CASE("Memory link: the seam's idle rises the cycle after a burst's last beat leaves the far face",
          "[mem_port_link][idle][timing]") {
    // RTL: a write handed at tick H stands in the presentation register — the
    // downstream's slot — during H + 1 with its remaining beats on H + 2 ..
    // H + 4, each accepted in its cycle; the register is empty during H + 5,
    // where `far_idle` (and so the seam's live idle that cycle) reads high.
    // The simulator's `current_port_idle()` after tick k is the seam as it
    // stands in k + 1 (the multi-SM machine samples it there), so it must
    // read busy after H + 3 and idle after H + 4. A burst tail that outlived
    // its own last beat by a cycle would hold the seam one cycle long.
    LinkBench b(link_params());
    b.port->refuse_write = [](uint64_t c) { return c < 30; };
    REQUIRE(b.tick(std::nullopt, 0x60u).write_taken);
    while (b.cycle < 30) b.tick();
    REQUIRE(b.port->admits.empty());
    b.tick();  // 31: the first beat stands downstream
    REQUIRE(b.port->admits.size() == 1);
    REQUIRE(b.port->admits[0].cycle == 31);
    while (b.cycle < 33) {
        b.tick();
        CHECK_FALSE(b.link->current_port_idle());
    }
    b.tick();  // 34: the last beat is accepted this cycle
    CHECK(b.link->current_port_idle());
}

// ---------------------------------------------------------------------------
// Composition, factory and configuration
// ---------------------------------------------------------------------------

TEST_CASE("Memory link: over the factory's splitter a lone read costs STAGES + 3 + STAGES + 1 more",
          "[mem_port_link][timing][splitter]") {
    // The composition the multi-SM machine builds: the link in front of the
    // splitter over fixed-latency channels. Against the bare splitter at the
    // same channel latency, a lone read is later by exactly the link's two
    // directions, at every link depth the configuration accepts.
    auto lone_read = [](ExternalMemoryInterface& mem, RegFifo<MemoryResponse>& resp,
                        RegFifo<MemoryResponse>& acks) {
        mem.set_next_read_request(0x1000u / 128u, 2);
        for (uint64_t c = 1; c < 400; ++c) {
            mem.evaluate();
            mem.commit();
            resp.commit();
            acks.commit();
            if (mem.current_has_response()) return c + 1;
        }
        return uint64_t{0};
    };
    SimConfig base;
    base.num_sms = 2;
    base.validate();
    Stats s0;
    RegFifo<MemoryResponse> r0, a0;
    auto bare = make_external_memory(base, s0);
    REQUIRE(dynamic_cast<MemPortSplitter*>(bare.get()) != nullptr);
    bare->set_response_queues(&r0, &a0);
    const uint64_t bare_cycle = lone_read(*bare, r0, a0);
    REQUIRE(bare_cycle != 0);
    for (uint32_t stages : {1u, 2u, 3u}) {
        CAPTURE(stages);
        SimConfig c = base;
        c.soc_link_stages = stages;
        c.soc_link_fifo_depth = 16;
        c.soc_link_stop_at = 8;
        c.validate();
        Stats s;
        RegFifo<MemoryResponse> r, a;
        auto port = make_soc_memory_port(c, s);
        REQUIRE(dynamic_cast<MemPortLink*>(port.get()) != nullptr);
        port->set_response_queues(&r, &a);
        CHECK(lone_read(*port, r, a) == bare_cycle + (stages + 3) + (stages + 1));
    }
}

TEST_CASE("Memory link: the factory places the link exactly where the soc seam applies",
          "[mem_port_link][factory]") {
    Stats s;
    SECTION("a multi-SM machine: the link over the splitter") {
        SimConfig c;
        c.num_sms = 2;
        c.validate();
        CHECK(soc_seam_applies(c));
        auto port = make_soc_memory_port(c, s);
        auto* link = dynamic_cast<MemPortLink*>(port.get());
        REQUIRE(link != nullptr);
        CHECK(dynamic_cast<MemPortSplitter*>(&link->downstream()) != nullptr);
    }
    SECTION("a lone SM on the fixed backend: the bare single port") {
        SimConfig c;
        c.num_sms = 1;
        c.validate();
        CHECK_FALSE(soc_seam_applies(c));
        auto port = make_soc_memory_port(c, s);
        CHECK(dynamic_cast<MemPortLink*>(port.get()) == nullptr);
        CHECK(dynamic_cast<FixedLatencyMemory*>(port.get()) != nullptr);
    }
    SECTION("a lone SM over hbm_f2: the link over the splitter (the CL core's soc_top)") {
        SimConfig c;
        c.memory_backend = "hbm_f2";
        c.hbm_fabric_model = "axi_fixed";
        c.num_sms = 1;
        c.validate();
        CHECK(soc_seam_applies(c));
        auto port = make_soc_memory_port(c, s);
        auto* link = dynamic_cast<MemPortLink*>(port.get());
        REQUIRE(link != nullptr);
        CHECK(dynamic_cast<MemPortSplitter*>(&link->downstream()) != nullptr);
    }
    SECTION("a lone SM on dramsim3 has no soc seam") {
        // The predicate alone: building the port needs a DRAMSim3 build and
        // an ini, which the factory cases above do not depend on.
        SimConfig c;
        c.memory_backend = "dramsim3";
        c.num_sms = 1;
        CHECK_FALSE(soc_seam_applies(c));
    }
}

TEST_CASE("Memory link: constructor guards mirror the RTL's elaboration guards",
          "[mem_port_link][config]") {
    auto build = [](MemPortLink::Params p) {
        return std::make_unique<MemPortLink>(p, std::make_unique<ScriptedPort>());
    };
    CHECK_NOTHROW(build(link_params(2, 15, 10)));  // 15 == 10 + 2*2 + 1: exactly legal
    CHECK_THROWS_AS(build(link_params(2, 14, 10)), std::invalid_argument);
    CHECK_THROWS_AS(build(link_params(0, 16, 10)), std::invalid_argument);
    CHECK_THROWS_AS(build(link_params(2, 16, 0)), std::invalid_argument);
    MemPortLink::Params no_beats = link_params();
    no_beats.line_beats = 0;
    CHECK_THROWS_AS(build(no_beats), std::invalid_argument);
    CHECK_THROWS_AS(MemPortLink(link_params(), nullptr), std::invalid_argument);
}

TEST_CASE("SimConfig: the soc link keys default to the RTL's and carry its headroom guard",
          "[mem_port_link][config]") {
    SimConfig d;
    CHECK(d.soc_link_stages == 2u);
    CHECK(d.soc_link_fifo_depth == 16u);
    CHECK(d.soc_link_stop_at == 10u);
    CHECK_NOTHROW(d.validate());

    SECTION("the bound is FIFO_DEPTH >= STOP_AT + 2 * STAGES + 1, exactly") {
        // The far FIFO is a fifo_mlab, so its depth is a power of two in
        // 2..32; the boundary is pinned on STOP_AT at a legal depth.
        SimConfig c;
        c.soc_link_stages = 3;
        c.soc_link_fifo_depth = 16;
        c.soc_link_stop_at = 9;
        CHECK_NOTHROW(c.validate());
        c.soc_link_stop_at = 10;
        CHECK_THROWS_AS(c.validate(), std::invalid_argument);
        c = SimConfig{};
        c.soc_link_fifo_depth = 17;
        c.soc_link_stop_at = 1;
        CHECK_THROWS_AS(c.validate(), std::invalid_argument);
        c = SimConfig{};
        c.soc_link_stages = 0;
        CHECK_THROWS_AS(c.validate(), std::invalid_argument);
        c = SimConfig{};
        c.soc_link_stop_at = 0;
        CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    }
    SECTION("the JSON path") {
        const std::string ok = write_temp_json(
            "{\n  \"soc_link_stages\": 3,\n  \"soc_link_fifo_depth\": 32,\n"
            "  \"soc_link_stop_at\": 12\n}\n");
        SimConfig j = SimConfig::from_json(ok);
        std::remove(ok.c_str());
        CHECK(j.soc_link_stages == 3u);
        CHECK(j.soc_link_fifo_depth == 32u);
        CHECK(j.soc_link_stop_at == 12u);
        CHECK_NOTHROW(j.validate());

        const std::string bad = write_temp_json(
            "{\n  \"soc_link_stages\": 3,\n  \"soc_link_fifo_depth\": 16,\n"
            "  \"soc_link_stop_at\": 10\n}\n");
        bool threw = false;
        try {
            SimConfig k = SimConfig::from_json(bad);
            k.validate();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        std::remove(bad.c_str());
        CHECK(threw);
    }
    SECTION("the CLI path") {
        std::vector<std::string> args = {"prog", "--soc-link-stages=1", "--soc-link-fifo-depth=8",
                                         "--soc-link-stop-at=4"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        SimConfig c;
        c.apply_cli_overrides(static_cast<int>(argv.size()), argv.data());
        CHECK(c.soc_link_stages == 1u);
        CHECK(c.soc_link_fifo_depth == 8u);
        CHECK(c.soc_link_stop_at == 4u);
        CHECK_NOTHROW(c.validate());

        std::vector<std::string> bad_args = {"prog", "--soc-link-stages=1",
                                             "--soc-link-fifo-depth=7", "--soc-link-stop-at=5"};
        std::vector<char*> bad_argv;
        for (auto& a : bad_args) bad_argv.push_back(a.data());
        SimConfig b;
        b.apply_cli_overrides(static_cast<int>(bad_argv.size()), bad_argv.data());
        CHECK_THROWS_AS(b.validate(), std::invalid_argument);
    }
}

TEST_CASE("SimConfig: the soc link headroom bound is not computed in a width that can wrap",
          "[mem_port_link][config]") {
    // 2 * 0x80000000 wraps to 0 in uint32_t, which a 32-bit sum would accept
    // as fitting a 16-deep FIFO — and the link would then build a
    // two-billion-rank stop chain; a stop threshold of 0xFFFFFFFF wraps the
    // sum the same way and is a stop that can never rise.
    SimConfig c;
    c.soc_link_stages = 0x80000000u;
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c = SimConfig{};
    c.soc_link_stop_at = 0xFFFFFFFFu;
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
}
