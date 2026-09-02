// The fixed-latency backend as the single Avalon port (spec §5.6, §5.6.1):
//   * a write completes at its burst's final beat — `write_latency` cycles
//     after the backend admits it (the transport's command register), whatever
//     the read latency — and the backend reads idle once the completion has
//     been consumed;
//   * the burst holds the port: the backward stall stands for `write_port_hold`
//     cycles from the admission, so a queued second write is admitted the
//     cycle after the first's last beat is accepted — one burst per
//     `write_port_hold + 1` cycles, the transport's own cadence;
//   * the fixture form (no write latency, no hold) keeps a write at the read
//     latency with the stall never asserted.

#include "catch.hpp"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/memory_interface.h"

#include <cstdint>
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t kReadLatency = 17;
constexpr uint32_t kLineBeats = 4;

struct PortFixture {
    Stats stats;
    RegFifo<MemoryResponse> responses;
    RegFifo<MemoryResponse> write_acks;
    FixedLatencyMemory mem;

    PortFixture(uint32_t write_latency, uint32_t write_port_hold)
        : mem(kReadLatency, stats, write_latency, write_port_hold) {
        mem.set_response_queues(&responses, &write_acks);
    }

    // One cycle in the tick's order: the backend evaluates (admitting the
    // request staged last cycle), then the consumer drains any completion
    // standing on the ack channel, then everything commits.
    void tick(bool consume_acks = true) {
        mem.evaluate();
        if (consume_acks && mem.current_has_write_ack()) mem.stage_write_ack_pop();
        mem.commit();
        responses.commit();
        write_acks.commit();
    }
};

} // namespace

TEST_CASE("Fixed port: a write completes at its burst's final beat, independent of the read latency",
          "[memory_interface][fixed][write]") {
    PortFixture f(kLineBeats, kLineBeats);
    // Stage on cycle 0; the registered slot stands on cycle 1 (A), where the
    // backend admits it.
    f.mem.set_next_write_request(0x40);
    f.tick();  // cycle 0: commit -> the slot is current
    CHECK(f.mem.in_flight_count() == 0);
    f.tick();  // cycle A = 1: admitted, countdown 4 -> 3
    CHECK(f.mem.in_flight_count() == 1);
    CHECK_FALSE(f.mem.is_idle());
    f.tick();  // A+1: 2
    f.tick();  // A+2: 1
    CHECK(f.mem.in_flight_count() == 1);
    CHECK(f.write_acks.current_empty());
    f.tick();  // A+3: 0 -> the completion lands on the ack channel
    CHECK(f.mem.in_flight_count() == 0);
    CHECK_FALSE(f.write_acks.current_empty());
    CHECK_FALSE(f.mem.is_idle());  // the completion is still to be consumed
    f.tick();  // A+4: the consumer pops it
    CHECK(f.write_acks.current_empty());
    CHECK(f.mem.is_idle());
    CHECK(f.stats.external_memory_writes == 1);

    // Counterfactual: the fixture form completes a write at the read latency
    // (kReadLatency, not kLineBeats) and asserts no stall.
    PortFixture g(0, 0);
    g.mem.set_next_write_request(0x40);
    g.tick();
    for (uint32_t c = 0; c < kReadLatency - 1; ++c) {
        g.tick();
        CHECK_FALSE(g.mem.next_request_stall());
        CHECK(g.mem.in_flight_count() == 1);
    }
    g.tick();
    CHECK(g.mem.in_flight_count() == 0);
}

TEST_CASE("Fixed port: the burst holds the port, so writes leave one per hold + 1 cycles",
          "[memory_interface][fixed][write][cadence]") {
    PortFixture f(kLineBeats, kLineBeats);
    // A producer that stages a new write on every cycle the stall is clear —
    // the cache's write-buffer drain against this backward wire.
    std::vector<uint32_t> admission_cycles;
    uint32_t cycle = 0;
    bool staged_last_cycle = false;
    for (; cycle < 40; ++cycle) {
        // The tick: evaluate first (admitting the slot staged last cycle and
        // publishing this cycle's occupancy), then the producer's drain reads
        // the stall.
        f.mem.evaluate();
        if (staged_last_cycle) admission_cycles.push_back(cycle);
        staged_last_cycle = false;
        if (!f.mem.next_request_stall()) {
            f.mem.set_next_write_request(0x40 + cycle);
            staged_last_cycle = true;
        }
        if (f.mem.current_has_write_ack()) f.mem.stage_write_ack_pop();
        f.mem.commit();
        f.responses.commit();
        f.write_acks.commit();
    }
    REQUIRE(admission_cycles.size() >= 4);
    // The first write is admitted the cycle after the first stage; every
    // later one lands hold + 1 = 5 cycles after its predecessor: the stall
    // stands on the admission cycle and the three after it, and the drain on
    // the fourth stages the next record, admitted on the fifth.
    for (size_t i = 1; i < admission_cycles.size(); ++i) {
        CHECK(admission_cycles[i] - admission_cycles[i - 1] == kLineBeats + 1);
    }
    // Every admitted write completes: nothing is dropped by the hold.
    for (uint32_t c = 0; c < 8; ++c) f.tick();
    CHECK(f.mem.in_flight_count() == 0);
    CHECK(f.stats.external_memory_writes == admission_cycles.size());
}

TEST_CASE("Fixed port: a read is admitted unconditionally, even while a write burst holds the port",
          "[memory_interface][fixed][read]") {
    // Read acceptance is unconditional at this face (spec §5.6): the port's
    // reads-first arbitration is the transport's and is not modeled here, so
    // a read staged during a write burst is admitted on its own schedule.
    PortFixture f(kLineBeats, kLineBeats);
    f.mem.set_next_write_request(0x40);
    f.tick();
    f.tick();  // the write is admitted; the port is held
    REQUIRE(f.mem.next_request_stall());
    f.mem.set_next_read_request(0x80, 0);
    f.tick();  // the read slot is committed
    f.tick();  // the read is admitted beside the burst in progress
    CHECK(f.mem.in_flight_count() == 2);
    for (uint32_t c = 0; c < kReadLatency; ++c) f.tick();
    CHECK(f.mem.in_flight_count() == 0);
    CHECK(f.stats.external_memory_reads == 1);
}
