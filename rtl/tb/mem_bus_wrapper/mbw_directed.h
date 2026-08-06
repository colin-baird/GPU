// mbw_directed.h — the directed L1 scenarios for rtl/core/mem_bus_wrapper.sv,
// shared by the real-unit suite (tb_mem_bus_wrapper_directed.cpp) and by the
// mutation gate (tb_mem_bus_wrapper_mutant.cpp), which runs the SAME scenarios
// against a deliberately broken copy.
//
// REFERENCE: the documented §5.6.1 attach contract and the module header, via
// the shared Avalon slave model (tb/mem_common/avalon_slave.h). The unit has no
// sim counterpart, so nothing here may be derived from observed DUT behavior —
// every expectation below is an arithmetic restatement of a clause:
//
//   req_stall            == the engine is presenting a command (state != IDLE),
//                           combinational, so a request offered while it is
//                           asserted is REFUSED, never queued and never lost.
//   write burst          == LINE_BEATS accepted beats, one address, burstcount
//                           LINE_BEATS, full byte enables, slice b of the line
//                           on beat b, held unchanged across a refused cycle.
//   write ack            == one single-cycle pulse, on the cycle AFTER the
//                           final beat's acceptance, and never before.
//   read command         == one burst beat; its id enters an in-order pending
//                           queue MAX_READ_IDS deep.
//   read response        == one single-cycle pulse on the cycle AFTER the
//                           fourth readdatavalid beat — BEAT COUNTING, not a
//                           latency — carrying the pending queue's head id and
//                           the whole reassembled line.
//   completion rates     == at most one line response per LINE_BEATS cycles and
//                           at most one write ack per LINE_BEATS + 1 cycles,
//                           which is what makes both channels guaranteed-accept.
//
// The absolute-cycle claims are checked RELATIVE to the cycles the bus face
// itself produced (the acceptance cycle, the fourth beat's cycle), so they bind
// under waitrequest storms and inter-beat gaps rather than only under a
// quiescent bus — and so a wrapper that answered on a fixed latency instead of
// on beat counting fails them.
#pragma once

#include "catch.hpp"

#include "avalon_slave.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace mbw_tb {

using rtl_tb::AcceptedBeat;
using rtl_tb::AvalonSlave;
using rtl_tb::FixedLatencyMode;
using rtl_tb::kAvlWords;
using rtl_tb::kBeAll;
using rtl_tb::kBeats;
using rtl_tb::kLineWords;

// lsu_pkg::MAX_READ_IDS — the §5.3.4 id ceiling the pending-read queue is sized
// to exactly.
constexpr int kMaxReadIds = 12;

// One observed completion on the SM face.
struct SeenResp {
    uint64_t cycle = 0;
    uint32_t id = 0;
    std::vector<uint32_t> data;
};

// A cheap deterministic PRNG so the scenarios carry no <random> version
// dependence (the tb/prim_ram_sdp/ idiom).
inline uint32_t next_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

inline std::vector<uint32_t> random_line(uint32_t& state) {
    std::vector<uint32_t> v(static_cast<size_t>(kLineWords));
    for (auto& w : v) w = next_rand(state);
    return v;
}

// The bench records the cycle of every event on both faces, because every
// timing claim in the header is a RELATION between two of them.
template <typename Dut>
class Bench {
public:
    Dut dut;
    AvalonSlave<Dut> slave;
    uint64_t cycle = 0;

    // Bus face.
    std::vector<AcceptedBeat> accepted;
    std::vector<uint64_t> accepted_cycles;
    std::vector<uint64_t> beat_cycles;  // cycles a readdatavalid beat landed
    std::vector<uint64_t> cmd_up_cycles;  // cycles avl_read | avl_write was up

    // SM face.
    std::vector<SeenResp> resps;
    std::vector<uint64_t> ack_cycles;
    uint64_t stall_cycles = 0;

    // STORM construction.
    Bench(uint32_t seed, int wait_pct, int gap_pct, int lat)
        : slave(dut, seed, wait_pct, gap_pct, lat) {
        reset();
    }
    // FIXED construction: no waitrequest, no jitter, no gaps.
    explicit Bench(int delay) : slave(dut, FixedLatencyMode{delay}) { reset(); }

    void reset() {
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
            dut.clk = 1;
            dut.eval();
            dut.clk = 0;
            dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
    }

    // One full cycle. The per-cycle invariants are the two clauses that hold on
    // EVERY cycle of EVERY scenario, so they are checked here rather than in
    // any one of them:
    //   - req_stall is the engine presenting a command. `req_stall` is
    //     (state != IDLE) and the two command outputs are (state == READ) and
    //     (state == WRITE), so the equality below is an exact external
    //     restatement of the combinational stall clause.
    //   - read and write are never up together (also the slave's own monitor;
    //     stated here so a scenario failure names it directly).
    void tick() {
        slave.drive();
        dut.eval();

        const bool cmd_up = dut.avl_read || dut.avl_write;
        REQUIRE(!(dut.avl_read && dut.avl_write));
        REQUIRE(static_cast<bool>(dut.req_stall) == cmd_up);
        if (dut.req_stall) stall_cycles++;
        if (cmd_up) cmd_up_cycles.push_back(cycle);
        if (dut.avl_readdatavalid) beat_cycles.push_back(cycle);

        if (dut.writeack_valid_q) ack_cycles.push_back(cycle);
        if (dut.resp_valid_q) {
            SeenResp seen;
            seen.cycle = cycle;
            seen.id = dut.resp_id_q;
            seen.data.resize(static_cast<size_t>(kLineWords));
            for (int w = 0; w < kLineWords; w++) seen.data[static_cast<size_t>(w)] = dut.resp_data_q[w];
            resps.push_back(seen);
        }

        const size_t before = slave.accepted.size();
        slave.observe();
        if (!slave.error.empty()) FAIL(slave.error);
        if (slave.accepted.size() != before) {
            accepted.push_back(slave.accepted.back());
            accepted_cycles.push_back(cycle);
        }

        dut.clk = 1;
        dut.eval();
        slave.post_edge();
        dut.clk = 0;
        dut.eval();
        cycle++;
    }

    void present(bool is_write, uint32_t addr, uint32_t id,
                 const std::vector<uint32_t>& wdata) {
        dut.req_valid_q = 1;
        dut.req_write_q = is_write ? 1 : 0;
        dut.req_addr_q = addr;
        dut.req_id_q = static_cast<uint8_t>(id);
        for (int i = 0; i < kLineWords; i++) {
            dut.req_wdata_q[i] =
                is_write ? wdata[static_cast<size_t>(i)] : 0u;
        }
    }

    void withdraw() { dut.req_valid_q = 0; }

    // Present one request and hold it — unchanged, as the client contract
    // requires — until the cycle the engine takes it. Returns that cycle.
    uint64_t issue(bool is_write, uint32_t addr, uint32_t id,
                   const std::vector<uint32_t>& wdata) {
        present(is_write, addr, id, wdata);
        for (int guard = 0; guard < 400; guard++) {
            dut.eval();
            const bool taken = !dut.req_stall;
            const uint64_t at = cycle;
            tick();
            if (taken) {
                withdraw();
                return at;
            }
        }
        FAIL("request never accepted");
        return 0;
    }

    void run(int cycles) {
        for (int i = 0; i < cycles; i++) tick();
    }

    // Run until the engine is idle again (the command fully accepted).
    void wait_idle() {
        for (int guard = 0; guard < 400; guard++) {
            dut.eval();
            if (!dut.req_stall) return;
            tick();
        }
        FAIL("request engine never idled");
    }
};

// The write burst's shape, checked against the line that was staged.
template <typename Dut>
inline void check_burst(const Bench<Dut>& bench, size_t first, uint32_t addr,
                        const std::vector<uint32_t>& line) {
    REQUIRE(bench.accepted.size() >= first + static_cast<size_t>(kBeats));
    for (int b = 0; b < kBeats; b++) {
        const AcceptedBeat& beat = bench.accepted[first + static_cast<size_t>(b)];
        INFO("beat " << b);
        REQUIRE(!beat.is_read);
        REQUIRE(beat.addr == addr);
        REQUIRE(beat.burstcount == static_cast<uint32_t>(kBeats));
        REQUIRE(beat.byteenable == kBeAll);
        for (int w = 0; w < kAvlWords; w++) {
            REQUIRE(beat.wdata[static_cast<size_t>(w)]
                    == line[static_cast<size_t>(b * kAvlWords + w)]);
        }
    }
}

// ---------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------

// RESET (ladder rung L1's reset clause): every registered output is cleared and
// the engine produces no bus activity at all until a request arrives.
template <typename Dut>
inline void scenario_reset() {
    Bench<Dut> bench(/*delay=*/1);
    for (int i = 0; i < 12; i++) {
        REQUIRE(bench.dut.req_stall == 0);
        REQUIRE(bench.dut.avl_read == 0);
        REQUIRE(bench.dut.avl_write == 0);
        REQUIRE(bench.dut.resp_valid_q == 0);
        REQUIRE(bench.dut.writeack_valid_q == 0);
        bench.tick();
    }
    REQUIRE(bench.accepted.empty());
    REQUIRE(bench.resps.empty());
    REQUIRE(bench.ack_cycles.empty());
    REQUIRE(bench.stall_cycles == 0);
}

// req_stall IS the engine presenting a command, and a command refused by
// waitrequest is HELD rather than lost or replayed: with the slave stalling
// every cycle, the read command stays up, `req_stall` stays asserted for
// exactly those cycles, and when the stall lifts the bus sees ONE command.
template <typename Dut>
inline void scenario_stall_is_engine_busy() {
    Bench<Dut> bench(/*seed=*/0xB0B0u, /*wait_pct=*/100, /*gap_pct=*/0,
                     /*lat=*/2);
    const uint32_t addr_a = 0x0022'3080u;
    const uint32_t addr_b = 0x0055'6E00u;

    // Offered while the engine is idle: the presentation cycle is itself an
    // IDLE cycle (the record is captured at its edge), so the stall may not be
    // asserted on it.
    bench.present(/*is_write=*/false, addr_a, 4, {});
    bench.dut.eval();
    REQUIRE(bench.dut.req_stall == 0);
    const uint64_t staged_a = bench.cycle;
    bench.tick();
    bench.withdraw();

    // Under a permanent waitrequest the command is presented and refused,
    // cycle after cycle, with the stall asserted throughout and nothing
    // accepted. The slave's monitor holds the wrapper to an unchanged command.
    for (int i = 0; i < 12; i++) {
        bench.dut.eval();
        REQUIRE(bench.dut.req_stall == 1);
        REQUIRE(bench.dut.avl_read == 1);
        REQUIRE(bench.dut.avl_write == 0);
        bench.tick();
    }
    REQUIRE(bench.accepted.empty());

    // A SECOND request offered while the engine is busy is REFUSED, not
    // queued: the client holds it, unchanged, and it may not reach the bus
    // until the first command has been accepted.
    bench.present(/*is_write=*/false, addr_b, 5, {});
    for (int i = 0; i < 8; i++) {
        bench.dut.eval();
        REQUIRE(bench.dut.req_stall == 1);
        REQUIRE(bench.dut.avl_read == 1);
        bench.tick();
    }
    REQUIRE(bench.accepted.empty());

    // Lift the waitrequest: the first command is taken once, the engine idles
    // on the following cycle, and that is the cycle the held request is taken.
    bench.slave.wait_pct = 0;
    uint64_t staged_b = 0;
    bool captured_b = false;
    for (int guard = 0; guard < 20 && !captured_b; guard++) {
        bench.dut.eval();
        captured_b = !bench.dut.req_stall;
        staged_b = bench.cycle;
        bench.tick();
        if (captured_b) bench.withdraw();
    }
    REQUIRE(captured_b);
    REQUIRE(bench.accepted.size() == 1);  // the first command, and only it
    REQUIRE(staged_b == bench.accepted_cycles[0] + 1);

    bench.run(60);

    // Both commands reached the bus exactly once, in order, and neither was
    // duplicated by the cycles it spent refused.
    REQUIRE(bench.accepted.size() == 2);
    REQUIRE(bench.accepted[0].is_read);
    REQUIRE(bench.accepted[0].addr == addr_a);
    REQUIRE(bench.accepted[0].burstcount == static_cast<uint32_t>(kBeats));
    REQUIRE(bench.accepted[1].is_read);
    REQUIRE(bench.accepted[1].addr == addr_b);

    // The command was presented on EVERY cycle from the one after its record
    // was captured through its acceptance, with no hole in either run: a
    // wrapper that dropped the command for a cycle would still be accepted
    // eventually, but would have broken the Avalon hold rule in between.
    std::vector<uint64_t> want;
    for (uint64_t c = staged_a + 1; c <= bench.accepted_cycles[0]; c++) {
        want.push_back(c);
    }
    for (uint64_t c = staged_b + 1; c <= bench.accepted_cycles[1]; c++) {
        want.push_back(c);
    }
    REQUIRE(bench.cmd_up_cycles == want);

    REQUIRE(bench.resps.size() == 2);
    REQUIRE(bench.resps[0].id == 4u);
    REQUIRE(bench.resps[0].data == rtl_tb::expected_line(addr_a));
    REQUIRE(bench.resps[1].id == 5u);
    REQUIRE(bench.resps[1].data == rtl_tb::expected_line(addr_b));
    REQUIRE(bench.ack_cycles.empty());
}

// The write burst and its ack, cycle by cycle, on a quiescent bus: four beats
// on consecutive cycles, then the ack on the cycle AFTER the fourth beat's
// acceptance and on no earlier cycle. The negative space is the point — an ack
// synthesized at the command, at the first beat or combinationally at the last
// would all still produce exactly one pulse.
template <typename Dut>
inline void scenario_write_burst_and_ack_timing() {
    Bench<Dut> bench(/*delay=*/2);
    uint32_t rng = 0x1234'5678u;
    const std::vector<uint32_t> line = random_line(rng);
    const uint32_t addr = 0x0003'2680u;

    // A second write is presented WHILE the first burst is still playing, so
    // the engine takes it the cycle it returns to IDLE: consecutive bursts then
    // run at one per LINE_BEATS + 1 cycles, which is the write path's command
    // bandwidth. Issuing it after an idle gap would measure the client instead.
    const std::vector<uint32_t> line2 = random_line(rng);
    const uint32_t addr2 = 0x0007'FF80u;
    bench.issue(/*is_write=*/true, addr, 0, line);
    bench.issue(/*is_write=*/true, addr2, 0, line2);
    bench.run(16);

    REQUIRE(bench.accepted.size() == static_cast<size_t>(2 * kBeats));
    check_burst(bench, 0, addr, line);
    check_burst(bench, static_cast<size_t>(kBeats), addr2, line2);
    for (size_t b = 1; b < static_cast<size_t>(kBeats); b++) {
        REQUIRE(bench.accepted_cycles[b] == bench.accepted_cycles[b - 1] + 1);
        REQUIRE(bench.accepted_cycles[b + static_cast<size_t>(kBeats)]
                == bench.accepted_cycles[b + static_cast<size_t>(kBeats) - 1] + 1);
    }
    REQUIRE(bench.accepted_cycles[static_cast<size_t>(kBeats)]
            == bench.accepted_cycles[0] + static_cast<uint64_t>(kBeats) + 1);

    const uint64_t last_beat_1 =
        bench.accepted_cycles[static_cast<size_t>(kBeats) - 1];
    const uint64_t last_beat_2 = bench.accepted_cycles.back();
    REQUIRE(bench.ack_cycles.size() == 2);
    REQUIRE(bench.ack_cycles[0] == last_beat_1 + 1);
    REQUIRE(bench.ack_cycles[1] == last_beat_2 + 1);
    REQUIRE(bench.ack_cycles[1] - bench.ack_cycles[0]
            == static_cast<uint64_t>(kBeats) + 1);
    REQUIRE(bench.resps.empty());

    // Each ack pulse is one cycle wide and lands nowhere else: re-stated as an
    // explicit sweep so a held ack, an ack at the command, or an ack at any
    // earlier beat names itself rather than passing the count check.
    for (uint64_t c = 0; c < bench.cycle; c++) {
        const bool want = (c == last_beat_1 + 1) || (c == last_beat_2 + 1);
        const bool have =
            std::find(bench.ack_cycles.begin(), bench.ack_cycles.end(), c)
            != bench.ack_cycles.end();
        INFO("cycle " << c << " last beats " << last_beat_1 << "," << last_beat_2);
        REQUIRE(have == want);
    }
}

// The same two claims with waitrequest refusing at random: the burst is still
// exactly LINE_BEATS ACCEPTED beats (refusals are not beats), the command is
// held unchanged across every refusal (the slave's monitor), the write is
// presented continuously from the command through the final acceptance, and the
// ack still lands exactly one cycle after that acceptance — however late it is.
template <typename Dut>
inline void scenario_write_under_waitrequest() {
    for (uint32_t seed : {0x51A11u, 0x9E37u, 0xC0DEu}) {
        Bench<Dut> bench(seed, /*wait_pct=*/55, /*gap_pct=*/0, /*lat=*/3);
        uint32_t rng = seed ^ 0xA5A5u;
        const std::vector<uint32_t> line = random_line(rng);
        const uint32_t addr = 0x0011'4180u;

        const uint64_t staged = bench.issue(/*is_write=*/true, addr, 0, line);
        bench.wait_idle();
        bench.run(8);

        REQUIRE(bench.accepted.size() == static_cast<size_t>(kBeats));
        check_burst(bench, 0, addr, line);
        REQUIRE(bench.ack_cycles.size() == 1);
        REQUIRE(bench.ack_cycles[0] == bench.accepted_cycles.back() + 1);
        // ...and never on a cycle at or before the final acceptance.
        REQUIRE(bench.ack_cycles[0] > bench.accepted_cycles.back());

        // avl_write was up on every cycle from the one after staging through
        // the final acceptance, with no hole: a burst that withdrew mid-flight
        // would be a protocol violation the beat count alone cannot see.
        REQUIRE(bench.cmd_up_cycles.front() == staged + 1);
        REQUIRE(bench.cmd_up_cycles.back() == bench.accepted_cycles.back());
        for (size_t i = 1; i < bench.cmd_up_cycles.size(); i++) {
            REQUIRE(bench.cmd_up_cycles[i] == bench.cmd_up_cycles[i - 1] + 1);
        }
    }
}

// The read response is BEAT COUNTING, not a latency: on a quiescent bus the
// pulse lands on the cycle after the fourth readdatavalid beat and on no
// earlier cycle, carrying the whole reassembled line.
template <typename Dut>
inline void scenario_read_response_timing() {
    for (int delay : {1, 3, 7}) {
        Bench<Dut> bench(delay);
        const uint32_t addr = 0x0141'0F00u;

        bench.issue(/*is_write=*/false, addr, 9, {});
        bench.run(40);

        REQUIRE(bench.accepted.size() == 1);
        REQUIRE(bench.accepted[0].is_read);
        REQUIRE(bench.beat_cycles.size() == static_cast<size_t>(kBeats));
        // Fixed mode returns the beats back to back from the delay.
        REQUIRE(bench.beat_cycles[0]
                == bench.accepted_cycles[0] + static_cast<uint64_t>(delay));
        for (int b = 1; b < kBeats; b++) {
            REQUIRE(bench.beat_cycles[static_cast<size_t>(b)]
                    == bench.beat_cycles[static_cast<size_t>(b - 1)] + 1);
        }

        REQUIRE(bench.resps.size() == 1);
        REQUIRE(bench.resps[0].cycle == bench.beat_cycles.back() + 1);
        REQUIRE(bench.resps[0].id == 9u);
        REQUIRE(bench.resps[0].data == rtl_tb::expected_line(addr));
        REQUIRE(bench.ack_cycles.empty());
    }
}

// The same claim with the beats arriving raggedly: inter-beat gaps and
// waitrequest move every absolute cycle, and the response must still be exactly
// one cycle after the FOURTH beat. A wrapper that answered on a fixed latency,
// or on any beat but the last, diverges here.
template <typename Dut>
inline void scenario_read_beats_with_gaps() {
    for (uint32_t seed : {0xBEEFu, 0x77u, 0x2468u}) {
        Bench<Dut> bench(seed, /*wait_pct=*/40, /*gap_pct=*/55, /*lat=*/2);
        const uint32_t addr = 0x0088'0A80u;

        bench.issue(/*is_write=*/false, addr, 2, {});
        bench.run(120);

        REQUIRE(bench.beat_cycles.size() == static_cast<size_t>(kBeats));
        REQUIRE(bench.resps.size() == 1);
        REQUIRE(bench.resps[0].cycle == bench.beat_cycles.back() + 1);
        REQUIRE(bench.resps[0].id == 2u);
        REQUIRE(bench.resps[0].data == rtl_tb::expected_line(addr));
        // The gaps really happened, so the claim above is not the quiescent one
        // in disguise.
        bool ragged = false;
        for (size_t i = 1; i < bench.beat_cycles.size(); i++) {
            if (bench.beat_cycles[i] != bench.beat_cycles[i - 1] + 1) ragged = true;
        }
        REQUIRE(ragged);
    }
}

// MAX_READ_IDS reads outstanding at once — the pending-id queue at its exact
// depth — returned strictly in issue order, each id paired with its own line,
// at the port's one-line-per-LINE_BEATS return cadence.
template <typename Dut>
inline void scenario_pending_queue_at_depth() {
    // A delay long enough that every one of the 12 commands is issued before
    // the first line comes back: the queue is genuinely full, not merely busy.
    Bench<Dut> bench(/*delay=*/48);
    std::vector<uint32_t> addrs;
    for (int i = 0; i < kMaxReadIds; i++) {
        addrs.push_back(0x0200'0000u + static_cast<uint32_t>(i) * 0x180u);
    }

    std::vector<uint64_t> issue_cycles;
    for (int i = 0; i < kMaxReadIds; i++) {
        issue_cycles.push_back(
            bench.issue(false, addrs[static_cast<size_t>(i)],
                        static_cast<uint32_t>(i), {}));
    }
    // Every command reached the bus before any beat came back (the last one is
    // presented the cycle after its record was captured).
    bench.run(2);
    REQUIRE(bench.accepted.size() == static_cast<size_t>(kMaxReadIds));
    REQUIRE(bench.beat_cycles.empty());
    // A read command occupies the engine for one cycle, so a held client is
    // taken every other cycle: the read path's command bandwidth.
    for (size_t i = 1; i < issue_cycles.size(); i++) {
        REQUIRE(issue_cycles[i] == issue_cycles[i - 1] + 2);
    }

    bench.run(48 + kMaxReadIds * (kBeats + 2) + 16);

    REQUIRE(bench.resps.size() == static_cast<size_t>(kMaxReadIds));
    for (int i = 0; i < kMaxReadIds; i++) {
        INFO("response " << i);
        const SeenResp& seen = bench.resps[static_cast<size_t>(i)];
        REQUIRE(seen.id == static_cast<uint32_t>(i));
        REQUIRE(seen.data == rtl_tb::expected_line(addrs[static_cast<size_t>(i)]));
        if (i > 0) {
            // At most one line per LINE_BEATS cycles — the return-channel
            // ceiling that makes the guaranteed-accept response port safe.
            REQUIRE(seen.cycle - bench.resps[static_cast<size_t>(i - 1)].cycle
                    >= static_cast<uint64_t>(kBeats));
        }
    }
    REQUIRE(bench.ack_cycles.empty());
}

// Reads and writes alternating on one serialized engine: each ack pairs with
// its own burst, each response with its own id, and the two completion channels
// stay independent — including on a cycle that carries both, which the
// scenario searches for rather than hoping to hit.
template <typename Dut>
inline void scenario_interleaved_completions() {
    bool saw_concurrent = false;
    for (int delay = 1; delay <= 10 && !saw_concurrent; delay++) {
        Bench<Dut> bench(delay);
        uint32_t rng = 0xFACEu + static_cast<uint32_t>(delay);
        std::vector<uint32_t> read_addrs;
        std::vector<uint32_t> write_addrs;
        std::vector<std::vector<uint32_t>> lines;

        for (int op = 0; op < 8; op++) {
            const uint32_t addr =
                0x0300'0000u + static_cast<uint32_t>(op) * 0x280u;
            if (op % 2 == 0) {
                read_addrs.push_back(addr);
                bench.issue(false, addr, static_cast<uint32_t>(op / 2), {});
            } else {
                write_addrs.push_back(addr);
                lines.push_back(random_line(rng));
                bench.issue(true, addr, 0, lines.back());
            }
        }
        bench.run(64 + 8 * (delay + kBeats + 2));

        REQUIRE(bench.resps.size() == read_addrs.size());
        for (size_t i = 0; i < read_addrs.size(); i++) {
            INFO("read " << i);
            REQUIRE(bench.resps[i].id == static_cast<uint32_t>(i));
            REQUIRE(bench.resps[i].data == rtl_tb::expected_line(read_addrs[i]));
        }
        REQUIRE(bench.ack_cycles.size() == write_addrs.size());
        // The write bursts appear at the bus in issue order with their own
        // payloads; the reads are single beats between them.
        size_t write_index = 0;
        for (size_t i = 0; i < bench.accepted.size();) {
            if (bench.accepted[i].is_read) {
                i++;
                continue;
            }
            check_burst(bench, i, write_addrs[write_index], lines[write_index]);
            write_index++;
            i += static_cast<size_t>(kBeats);
        }
        REQUIRE(write_index == write_addrs.size());

        for (const uint64_t ack : bench.ack_cycles) {
            for (const SeenResp& seen : bench.resps) {
                if (seen.cycle == ack) saw_concurrent = true;
            }
        }
    }
    // A response and an ack landing on the same cycle: two guaranteed-accept
    // channels firing together, which a shared completion register could not
    // do.
    REQUIRE(saw_concurrent);
}

}  // namespace mbw_tb
