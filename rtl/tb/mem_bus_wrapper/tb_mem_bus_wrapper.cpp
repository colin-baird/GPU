// tb_mem_bus_wrapper — SMOKE coverage for rtl/core/mem_bus_wrapper.sv, the
// SM-side <-> Avalon-MM external-memory protocol wrapper (spec §5.6 signal
// table, §5.6.1 f2h_sdram attach contract). The unit has NO sim counterpart
// (the C++ backends chunk lines internally), so — like an rtl/prim/
// wrapper — its reference is the documented contract itself: the shared Avalon
// slave model in tb/mem_common/ is written from §5.6.1 and the module header,
// never from observed DUT behavior, and this TB checks the wrapper's two faces
// against it. Per rtl/CLAUDE.md § Test-authoring timing this is the mechanical
// smoke gate for a unit in its exploration window; the directed suite and SVA
// follow at settle.
//
// WHAT THE TB CHECKS (the slave model's own obligations — waitrequest storms,
// in-order returns, read/write exclusion and hold-while-stalled — are in
// tb/mem_common/avalon_slave.h):
//   - write burst shape: LINE_BEATS accepted beats, address held at the line
//     address for every beat, burstcount == LINE_BEATS, byteenable all-ones,
//     writedata slice b == wdata bits [b*256 +: 256].
//   - write ack: exactly one single-cycle writeack_valid_q pulse per write,
//     the cycle after the final beat's acceptance.
//   - read response: one resp_valid_q pulse per read, id echoed, data equal
//     to the slave pattern for the whole 1024-bit line, responses in issue
//     order (the §5.6.1 in-order contract carried through the wrapper).
//   - req_stall: asserted from acceptance until the engine idles; a request
//     presented under stall is not double-accepted.
#include "catch.hpp"

#include "Vmem_bus_wrapper.h"
#include "verilated.h"

#include "avalon_slave.h"

#include <cstdint>
#include <deque>
#include <random>
#include <vector>

namespace {

using rtl_tb::AcceptedBeat;
using rtl_tb::AvalonSlave;
using rtl_tb::kAvlWords;
using rtl_tb::kBeats;
using rtl_tb::kBeAll;
using rtl_tb::kLineWords;

class Bench {
public:
    Vmem_bus_wrapper dut;
    AvalonSlave<Vmem_bus_wrapper> slave;
    std::mt19937 rng;

    // Observations of the SM face.
    int ack_pulses = 0;
    struct Resp { uint32_t id; std::vector<uint32_t> data; };
    std::deque<Resp> resps;

    int64_t cycle = 0;

    explicit Bench(uint32_t seed, int wait_pct, int gap_pct, int lat)
        : slave(dut, seed, wait_pct, gap_pct, lat), rng(seed ^ 0x5A5Au) {
        dut.req_valid_q = 0;
        dut.req_write_q = 0;
        dut.req_addr_q = 0;
        dut.req_id_q = 0;
        for (int i = 0; i < kLineWords; i++) dut.req_wdata_q[i] = 0;
        slave.quiesce_inputs();
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < 4; i++) {
            dut.clk = 1; dut.eval();
            dut.clk = 0; dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
    }

    // One full clock cycle: drive slave inputs, settle, observe, edge.
    void tick() {
        slave.drive();
        dut.eval();
        slave.observe();
        if (!slave.error.empty()) FAIL(slave.error);

        // The SM response face (registered outputs, stable all cycle).
        if (dut.writeack_valid_q) ack_pulses++;
        if (dut.resp_valid_q) {
            Resp r;
            r.id = dut.resp_id_q;
            r.data.resize(kLineWords);
            for (int w = 0; w < kLineWords; w++) r.data[w] = dut.resp_data_q[w];
            resps.push_back(r);
        }

        dut.clk = 1; dut.eval();
        slave.post_edge();
        dut.clk = 0; dut.eval();
        cycle++;
    }

    // Present one request and hold it until the wrapper takes it.
    void issue(bool is_write, uint32_t addr, uint32_t id,
               const std::vector<uint32_t>& wdata) {
        dut.req_valid_q = 1;
        dut.req_write_q = is_write ? 1 : 0;
        dut.req_addr_q = addr;
        dut.req_id_q = id;
        for (int i = 0; i < kLineWords; i++) {
            dut.req_wdata_q[i] = is_write ? wdata[static_cast<size_t>(i)] : 0;
        }
        for (int guard = 0; guard < 200; guard++) {
            dut.eval();
            const bool taken = !dut.req_stall;
            tick();
            if (taken) {
                dut.req_valid_q = 0;
                return;
            }
        }
        FAIL("request never accepted");
    }

    void drain(int max_cycles) {
        for (int i = 0; i < max_cycles; i++) tick();
    }

    // Run until the request engine idles (the previous command fully accepted
    // on the Avalon face), so a subsequent snapshot of `accepted` cleanly
    // brackets one operation.
    void wait_idle() {
        for (int guard = 0; guard < 200; guard++) {
            dut.eval();
            if (!dut.req_stall) return;
            tick();
        }
        FAIL("request engine never idled");
    }
};

std::vector<uint32_t> random_line(std::mt19937& rng) {
    std::vector<uint32_t> v(kLineWords);
    for (auto& w : v) w = rng();
    return v;
}

void check_write_burst(const std::vector<AcceptedBeat>& beats, uint32_t addr,
                       const std::vector<uint32_t>& wdata) {
    REQUIRE(beats.size() == static_cast<size_t>(kBeats));
    for (int b = 0; b < kBeats; b++) {
        const AcceptedBeat& beat = beats[static_cast<size_t>(b)];
        REQUIRE(!beat.is_read);
        REQUIRE(beat.addr == addr);
        REQUIRE(beat.burstcount == static_cast<uint32_t>(kBeats));
        REQUIRE(beat.byteenable == kBeAll);
        for (int w = 0; w < kAvlWords; w++) {
            REQUIRE(beat.wdata[static_cast<size_t>(w)]
                    == wdata[static_cast<size_t>(b * kAvlWords + w)]);
        }
    }
}

}  // namespace

TEST_CASE("mem_bus_wrapper: single write burst, ack at final-beat acceptance") {
    for (int wait_pct : {0, 50}) {
        Bench b(0xC0FFEEu + static_cast<uint32_t>(wait_pct), wait_pct, 0, 2);
        std::vector<uint32_t> line = random_line(b.rng);
        const uint32_t addr = 0x0003'2680u;  // 128-B aligned

        b.issue(/*is_write=*/true, addr, 0, line);
        b.drain(60);

        check_write_burst(b.slave.accepted, addr, line);
        REQUIRE(b.ack_pulses == 1);
        REQUIRE(b.resps.empty());
    }
}

TEST_CASE("mem_bus_wrapper: single read, id echo and whole-line reassembly") {
    for (int wait_pct : {0, 50}) {
        for (int gap_pct : {0, 40}) {
            Bench b(0xBEEFu ^ static_cast<uint32_t>(wait_pct * 100 + gap_pct),
                    wait_pct, gap_pct, 3);
            const uint32_t addr = 0x0141'0F00u;

            b.issue(/*is_write=*/false, addr, 11, {});
            b.drain(80);

            REQUIRE(b.slave.accepted.size() == 1);
            REQUIRE(b.slave.accepted[0].is_read);
            REQUIRE(b.slave.accepted[0].addr == addr);
            REQUIRE(b.slave.accepted[0].burstcount == static_cast<uint32_t>(kBeats));
            REQUIRE(b.ack_pulses == 0);
            REQUIRE(b.resps.size() == 1);
            REQUIRE(b.resps[0].id == 11);
            REQUIRE(b.resps[0].data == rtl_tb::expected_line(addr));
        }
    }
}

TEST_CASE("mem_bus_wrapper: randomized mixed traffic, in-order responses") {
    for (uint32_t seed : {1u, 2u, 3u}) {
        Bench b(seed, /*wait_pct=*/35, /*gap_pct=*/25, /*lat=*/4);
        std::deque<std::pair<uint32_t, uint32_t>> expect_reads;  // (id, addr)
        int writes = 0;

        std::mt19937 op_rng(seed * 7919u);
        uint32_t next_id = 0;
        for (int op = 0; op < 40; op++) {
            const bool is_write = (op_rng() % 100u) < 40u;
            const uint32_t addr = (op_rng() & 0x00FF'FF80u);
            if (is_write) {
                std::vector<uint32_t> line = random_line(op_rng);
                b.wait_idle();
                size_t before = b.slave.accepted.size();
                b.issue(true, addr, 0, line);
                b.drain(40);
                std::vector<AcceptedBeat> burst(b.slave.accepted.begin()
                                                    + static_cast<long>(before),
                                                b.slave.accepted.end());
                check_write_burst(burst, addr, line);
                writes++;
            } else {
                const uint32_t id = next_id;
                next_id = (next_id + 1) % 12;
                expect_reads.emplace_back(id, addr);
                b.issue(false, addr, id, {});
                // No drain: let reads pile up outstanding behind the slave's
                // latency while further commands issue.
            }
        }
        b.drain(400);

        REQUIRE(b.ack_pulses == writes);
        REQUIRE(b.resps.size() == expect_reads.size());
        while (!expect_reads.empty()) {
            auto [id, addr] = expect_reads.front();
            expect_reads.pop_front();
            REQUIRE(b.resps.front().id == id);
            REQUIRE(b.resps.front().data == rtl_tb::expected_line(addr));
            b.resps.pop_front();
        }
    }
}
