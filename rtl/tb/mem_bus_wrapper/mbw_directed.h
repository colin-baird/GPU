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
//                           combinationally, so a request offered while it is
//                           asserted is REFUSED, never queued and never lost.
//   write burst          == LINE_BEATS accepted beats, one address, burstcount
//                           LINE_BEATS, the PRESENTED beat's own data and its
//                           OWN byte enables on each beat (an all-zero mask
//                           included), held unchanged across a refused cycle.
//   wr_beat_taken        == exactly the cycles a write beat is accepted on the
//                           bus, and no others: the combinational-backward wire
//                           the producer advances its beat pointer on.
//   writes are posted    == no completion channel of any kind exists for a
//                           write (§5.6.1: Avalon-MM has no write response and
//                           this wrapper synthesizes none).
//   read command         == one burst beat; its id enters an in-order pending
//                           queue MAX_READ_IDS deep.
//   read response        == ONE PRESENTATION PER BEAT, on the cycle after each
//                           readdatavalid beat, carrying that beat's quarter of
//                           the line, its index (ascending 0..LINE_BEATS-1) and
//                           the pending queue head's id — which stays constant
//                           across a line because the head is popped by the
//                           LAST beat. No line is assembled here.
//
// The absolute-cycle claims are checked RELATIVE to the cycles the bus face
// itself produced (the acceptance cycle, each beat's cycle), so they bind under
// waitrequest storms and inter-beat gaps rather than only under a quiescent bus
// — and so a wrapper that answered on a fixed latency instead of per beat fails
// them.
#pragma once

#include "catch.hpp"

#include "avalon_slave.h"

#include <cstdint>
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
constexpr int kMaxReadIds = 20;

// One staged write: the whole line plus a per-beat enable mask, which is the
// shape the §5.3.2 masked store record has on the way out.
struct WriteRec {
    uint32_t addr = 0;
    std::vector<uint32_t> line;  // kLineWords words
    std::vector<uint32_t> be;    // kBeats masks
};

// One observed response BEAT on the SM face.
struct SeenBeat {
    uint64_t cycle = 0;
    uint32_t id = 0;
    uint32_t idx = 0;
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

// A masked record. `masked` gives every beat its own arbitrary pattern and
// leaves the LAST beat fully masked — the written-around store miss's dominant
// shape and the all-zero-beat legality the wrapper's header sources by name.
inline WriteRec random_write(uint32_t& state, uint32_t addr, bool masked) {
    WriteRec rec;
    rec.addr = addr;
    rec.line = random_line(state);
    rec.be.resize(static_cast<size_t>(kBeats));
    for (int b = 0; b < kBeats; b++) {
        rec.be[static_cast<size_t>(b)] = masked ? next_rand(state) : kBeAll;
    }
    if (masked) rec.be[static_cast<size_t>(kBeats - 1)] = 0u;
    return rec;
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
    std::vector<uint64_t> beat_cycles;    // cycles a readdatavalid beat landed
    std::vector<uint64_t> cmd_up_cycles;  // cycles avl_read | avl_write was up

    // SM face.
    std::vector<SeenBeat> resps;
    std::vector<uint64_t> wr_taken_cycles;
    uint64_t stall_cycles = 0;

    // `wr_beat_taken` on the cycle tick() just ran. COMBINATIONAL off
    // `avl_waitrequest`, so it is only meaningful once the slave has driven.
    bool beat_taken = false;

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
        for (int i = 0; i < kAvlWords; i++) dut.req_wdata_q[i] = 0;
        dut.req_wbe_q = 0;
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

    // One full cycle. The per-cycle invariants are the clauses that hold on
    // EVERY cycle of EVERY scenario, so they are checked here rather than in
    // any one of them:
    //   - req_stall is the engine presenting a command. `req_stall` is
    //     (state != IDLE) and the two command outputs are (state == READ) and
    //     (state == WRITE), so the equality below is an exact external
    //     restatement of the combinational stall clause.
    //   - wr_beat_taken is a WRITE beat being accepted and nothing else: it is
    //     never up on a read command's cycle, on an idle cycle, or on a write
    //     beat the slave refused. That negative space is the whole content of
    //     the backward wire — a wire that were simply `avl_write` would pass a
    //     beat-count check and lose a beat under every stall.
    //   - read and write are never up together (also the slave's own monitor;
    //     stated here so a scenario failure names it directly).
    void tick() {
        slave.drive();
        dut.eval();

        const bool cmd_up = dut.avl_read || dut.avl_write;
        REQUIRE(!(dut.avl_read && dut.avl_write));
        REQUIRE(static_cast<bool>(dut.req_stall) == cmd_up);
        beat_taken = dut.wr_beat_taken != 0;
        REQUIRE(beat_taken == (static_cast<bool>(dut.avl_write)
                               && !static_cast<bool>(dut.avl_waitrequest)));
        if (beat_taken) wr_taken_cycles.push_back(cycle);
        if (dut.req_stall) stall_cycles++;
        if (cmd_up) cmd_up_cycles.push_back(cycle);
        if (dut.avl_readdatavalid) beat_cycles.push_back(cycle);

        if (dut.resp_beat_valid_q) {
            SeenBeat seen;
            seen.cycle = cycle;
            seen.id = dut.resp_id_q;
            seen.idx = dut.resp_beat_idx_q;
            seen.data.resize(static_cast<size_t>(kAvlWords));
            for (int w = 0; w < kAvlWords; w++) {
                seen.data[static_cast<size_t>(w)] = dut.resp_data_q[w];
            }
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

    void present_read(uint32_t addr, uint32_t id) {
        dut.req_valid_q = 1;
        dut.req_write_q = 0;
        dut.req_addr_q = addr;
        dut.req_id_q = static_cast<uint8_t>(id);
    }

    // The write beat presenter, which is the producer half of the head-hold
    // contract: the burst's beat `beat` stands on the request wires until the
    // wrapper accepts it.
    void present_write(const WriteRec& rec, int beat) {
        dut.req_valid_q = 1;
        dut.req_write_q = 1;
        dut.req_addr_q = rec.addr;
        for (int w = 0; w < kAvlWords; w++) {
            dut.req_wdata_q[w] =
                rec.line[static_cast<size_t>(beat * kAvlWords + w)];
        }
        dut.req_wbe_q = rec.be[static_cast<size_t>(beat)];
    }

    void withdraw() { dut.req_valid_q = 0; }

    // Move the write-beat registers WITHOUT presenting a write. In the composed
    // transport these reload on the cycle a write is taken, which can be a
    // cycle a READ command is still up and being refused — so they are not
    // stable under a held read, and the wrapper may not let them reach the bus.
    void poke_write_bus(uint32_t seed) {
        for (int w = 0; w < kAvlWords; w++) {
            dut.req_wdata_q[w] = seed * 2654435761u + static_cast<uint32_t>(w);
        }
        dut.req_wbe_q = seed ^ 0x0F0F0F0Fu;
    }

    // Present a read and hold it — unchanged, as the client contract requires
    // — until the cycle the engine takes it. Returns that cycle.
    uint64_t issue_read(uint32_t addr, uint32_t id) {
        present_read(addr, id);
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
        FAIL("read request never accepted");
        return 0;
    }

    // Present a write and play its whole burst, advancing the presented beat on
    // `wr_beat_taken` and on nothing else. Returns the cycle the command was
    // captured (the last cycle `req_stall` was clear before the burst began).
    uint64_t issue_write(const WriteRec& rec) {
        present_write(rec, 0);
        uint64_t captured = 0;
        bool have_captured = false;
        int beat = 0;
        for (int guard = 0; guard < 800; guard++) {
            dut.eval();
            if (!have_captured && !dut.req_stall) {
                captured = cycle;
                have_captured = true;
            }
            tick();
            if (beat_taken) {
                beat++;
                if (beat == kBeats) {
                    withdraw();
                    return captured;
                }
                present_write(rec, beat);
            }
        }
        FAIL("write burst never completed");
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

// The write burst's shape, checked against the record that was staged.
template <typename Dut>
inline void check_burst(const Bench<Dut>& bench, size_t first,
                        const WriteRec& rec) {
    REQUIRE(bench.accepted.size() >= first + static_cast<size_t>(kBeats));
    for (int b = 0; b < kBeats; b++) {
        const AcceptedBeat& beat = bench.accepted[first + static_cast<size_t>(b)];
        INFO("beat " << b);
        REQUIRE(!beat.is_read);
        REQUIRE(beat.addr == rec.addr);
        REQUIRE(beat.burstcount == static_cast<uint32_t>(kBeats));
        // PER-BEAT enables. A wrapper that drove all-ones, or that held one
        // beat's mask across the burst, fails here and nowhere else.
        REQUIRE(beat.byteenable == rec.be[static_cast<size_t>(b)]);
        for (int w = 0; w < kAvlWords; w++) {
            REQUIRE(beat.wdata[static_cast<size_t>(w)]
                    == rec.line[static_cast<size_t>(b * kAvlWords + w)]);
        }
    }
}

// One line's worth of response beats: LINE_BEATS presentations, indices
// ascending from zero, ONE id across all of them, each carrying its own quarter
// and landing exactly one cycle after its own readdatavalid beat.
template <typename Dut>
inline void check_resp_line(const Bench<Dut>& bench, size_t first_resp,
                            size_t first_bus_beat, uint32_t id, uint32_t addr) {
    REQUIRE(bench.resps.size() >= first_resp + static_cast<size_t>(kBeats));
    REQUIRE(bench.beat_cycles.size()
            >= first_bus_beat + static_cast<size_t>(kBeats));
    for (int b = 0; b < kBeats; b++) {
        const SeenBeat& seen = bench.resps[first_resp + static_cast<size_t>(b)];
        INFO("response beat " << b);
        REQUIRE(seen.id == id);
        REQUIRE(seen.idx == static_cast<uint32_t>(b));
        REQUIRE(seen.cycle
                == bench.beat_cycles[first_bus_beat + static_cast<size_t>(b)] + 1);
        for (int w = 0; w < kAvlWords; w++) {
            REQUIRE(seen.data[static_cast<size_t>(w)]
                    == rtl_tb::pattern_word(addr, b, w));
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
        REQUIRE(bench.dut.wr_beat_taken == 0);
        REQUIRE(bench.dut.avl_read == 0);
        REQUIRE(bench.dut.avl_write == 0);
        REQUIRE(bench.dut.resp_beat_valid_q == 0);
        bench.tick();
    }
    REQUIRE(bench.accepted.empty());
    REQUIRE(bench.resps.empty());
    REQUIRE(bench.wr_taken_cycles.empty());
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
    bench.present_read(addr_a, 4);
    bench.dut.eval();
    REQUIRE(bench.dut.req_stall == 0);
    const uint64_t staged_a = bench.cycle;
    bench.tick();
    bench.withdraw();

    // Under a permanent waitrequest the command is presented and refused,
    // cycle after cycle, with the stall asserted throughout and nothing
    // accepted. The slave's monitor holds the wrapper to an unchanged command.
    //
    // THE WRITE BUS IS MOVED UNDERNEATH, on every one of those cycles: this is
    // what the composed transport does when a write is taken while a read is
    // still refused, and it is legal — the hold obligation on the beat
    // registers belongs to a WRITE the wrapper has captured, not to a read. So
    // the wrapper must PARK what it does not own: `avl_writedata` at zero and
    // `avl_byteenable` at all-ones for the whole read. An unqualified
    // pass-through would put the moving producer register straight onto the bus
    // under a held command, which is an Avalon hold violation the beat counts
    // and the burst shape cannot see.
    for (int i = 0; i < 12; i++) {
        bench.poke_write_bus(static_cast<uint32_t>(i) + 1u);
        bench.dut.eval();
        REQUIRE(bench.dut.req_stall == 1);
        REQUIRE(bench.dut.avl_read == 1);
        REQUIRE(bench.dut.avl_write == 0);
        REQUIRE(bench.dut.avl_byteenable == kBeAll);
        for (int w = 0; w < kAvlWords; w++) {
            INFO("parked writedata word " << w);
            REQUIRE(bench.dut.avl_writedata[w] == 0u);
        }
        bench.tick();
    }
    REQUIRE(bench.accepted.empty());

    // A SECOND request offered while the engine is busy is REFUSED, not
    // queued: the client holds it, unchanged, and it may not reach the bus
    // until the first command has been accepted.
    bench.present_read(addr_b, 5);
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

    // Two lines back, beat by beat, in issue order.
    REQUIRE(bench.resps.size() == static_cast<size_t>(2 * kBeats));
    check_resp_line(bench, 0, 0, 4u, addr_a);
    check_resp_line(bench, static_cast<size_t>(kBeats),
                    static_cast<size_t>(kBeats), 5u, addr_b);
    // No read ever moves the write-beat wire.
    REQUIRE(bench.wr_taken_cycles.empty());
}

// The write burst, cycle by cycle, on a quiescent bus: four beats on
// consecutive cycles carrying their own masks, `wr_beat_taken` high on exactly
// those four cycles, and NO completion of any kind. The negative space is the
// point — a wrapper that pulsed the backward wire a cycle early, or held it
// across the burst, still produces four beats.
template <typename Dut>
inline void scenario_write_burst_cadence() {
    Bench<Dut> bench(/*delay=*/2);
    uint32_t rng = 0x1234'5678u;
    const WriteRec rec = random_write(rng, 0x0003'2680u, /*masked=*/true);
    const WriteRec rec2 = random_write(rng, 0x0007'FF80u, /*masked=*/false);

    // The second burst is staged the cycle the first releases the engine, so
    // consecutive bursts run at one per LINE_BEATS + 1 cycles — the write
    // path's command bandwidth. Issuing it after an idle gap would measure the
    // client instead.
    bench.issue_write(rec);
    bench.issue_write(rec2);
    bench.run(16);

    REQUIRE(bench.accepted.size() == static_cast<size_t>(2 * kBeats));
    check_burst(bench, 0, rec);
    check_burst(bench, static_cast<size_t>(kBeats), rec2);
    for (size_t b = 1; b < static_cast<size_t>(kBeats); b++) {
        REQUIRE(bench.accepted_cycles[b] == bench.accepted_cycles[b - 1] + 1);
        REQUIRE(bench.accepted_cycles[b + static_cast<size_t>(kBeats)]
                == bench.accepted_cycles[b + static_cast<size_t>(kBeats) - 1] + 1);
    }
    REQUIRE(bench.accepted_cycles[static_cast<size_t>(kBeats)]
            == bench.accepted_cycles[0] + static_cast<uint64_t>(kBeats) + 1);

    // The backward wire IS the acceptance, cycle for cycle — the equality that
    // makes the producer's beat pointer correct, stated as a set equality so a
    // wire that fired on an extra cycle names itself.
    REQUIRE(bench.wr_taken_cycles == bench.accepted_cycles);

    // Writes are posted: the read-return channel never moved.
    REQUIRE(bench.resps.empty());
}

// The same claims with waitrequest refusing at random: the burst is still
// exactly LINE_BEATS ACCEPTED beats (refusals are not beats), the command is
// held unchanged across every refusal (the slave's monitor), the write is
// presented continuously from the command through the final acceptance, and
// `wr_beat_taken` never fires on a refused cycle — which is what keeps the
// producer's beat pointer from running ahead of the bus.
template <typename Dut>
inline void scenario_write_under_waitrequest() {
    for (uint32_t seed : {0x51A11u, 0x9E37u, 0xC0DEu}) {
        Bench<Dut> bench(seed, /*wait_pct=*/55, /*gap_pct=*/0, /*lat=*/3);
        uint32_t rng = seed ^ 0xA5A5u;
        const WriteRec rec = random_write(rng, 0x0011'4180u, /*masked=*/true);

        const uint64_t staged = bench.issue_write(rec);
        bench.wait_idle();
        bench.run(8);

        REQUIRE(bench.accepted.size() == static_cast<size_t>(kBeats));
        check_burst(bench, 0, rec);
        // The wire fired exactly on the accepted-beat cycles: never on one of
        // the many refused cycles this storm produced.
        REQUIRE(bench.wr_taken_cycles == bench.accepted_cycles);
        REQUIRE(bench.resps.empty());

        // avl_write was up on every cycle from the one after staging through
        // the final acceptance, with no hole: a burst that withdrew mid-flight
        // would be a protocol violation the beat count alone cannot see.
        REQUIRE(bench.cmd_up_cycles.front() == staged + 1);
        REQUIRE(bench.cmd_up_cycles.back() == bench.accepted_cycles.back());
        for (size_t i = 1; i < bench.cmd_up_cycles.size(); i++) {
            REQUIRE(bench.cmd_up_cycles[i] == bench.cmd_up_cycles[i - 1] + 1);
        }
        // The storm really refused beats, so the equality above is not the
        // quiescent case in disguise.
        REQUIRE(bench.cmd_up_cycles.size() > static_cast<size_t>(kBeats));
    }
}

// The read return is PER BEAT: on a quiescent bus each presentation lands on
// the cycle after its own readdatavalid beat, indices ascend, and the id is
// constant across the line. A wrapper that assembled a line and answered once
// diverges on the very first check.
template <typename Dut>
inline void scenario_read_response_timing() {
    for (int delay : {1, 3, 7}) {
        Bench<Dut> bench(delay);
        const uint32_t addr = 0x0141'0F00u;

        bench.issue_read(addr, 9);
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

        REQUIRE(bench.resps.size() == static_cast<size_t>(kBeats));
        check_resp_line(bench, 0, 0, 9u, addr);
        // Back-to-back beats mean back-to-back presentations: the response
        // channel has no per-line rate limit any more, and a wrapper that kept
        // one would show a gap here.
        for (int b = 1; b < kBeats; b++) {
            REQUIRE(bench.resps[static_cast<size_t>(b)].cycle
                    == bench.resps[static_cast<size_t>(b - 1)].cycle + 1);
        }
        REQUIRE(bench.wr_taken_cycles.empty());
    }
}

// The same claim with the beats arriving raggedly: inter-beat gaps and
// waitrequest move every absolute cycle, and EACH presentation must still be
// exactly one cycle after ITS OWN beat. A wrapper that answered on a fixed
// latency, or that batched beats, diverges here.
template <typename Dut>
inline void scenario_read_beats_with_gaps() {
    for (uint32_t seed : {0xBEEFu, 0x77u, 0x2468u}) {
        Bench<Dut> bench(seed, /*wait_pct=*/40, /*gap_pct=*/55, /*lat=*/2);
        const uint32_t addr = 0x0088'0A80u;

        bench.issue_read(addr, 2);
        bench.run(120);

        REQUIRE(bench.beat_cycles.size() == static_cast<size_t>(kBeats));
        REQUIRE(bench.resps.size() == static_cast<size_t>(kBeats));
        check_resp_line(bench, 0, 0, 2u, addr);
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
// depth — returned strictly in issue order, each line's four beats carrying
// that line's own id and its own quarters.
template <typename Dut>
inline void scenario_pending_queue_at_depth() {
    // A delay long enough that every one of the kMaxReadIds commands is issued before
    // the first line comes back: the queue is genuinely full, not merely busy.
    Bench<Dut> bench(/*delay=*/48);
    std::vector<uint32_t> addrs;
    for (int i = 0; i < kMaxReadIds; i++) {
        addrs.push_back(0x0200'0000u + static_cast<uint32_t>(i) * 0x180u);
    }

    std::vector<uint64_t> issue_cycles;
    for (int i = 0; i < kMaxReadIds; i++) {
        issue_cycles.push_back(
            bench.issue_read(addrs[static_cast<size_t>(i)],
                             static_cast<uint32_t>(i)));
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

    REQUIRE(bench.resps.size()
            == static_cast<size_t>(kMaxReadIds) * static_cast<size_t>(kBeats));
    for (int i = 0; i < kMaxReadIds; i++) {
        INFO("line " << i);
        check_resp_line(bench, static_cast<size_t>(i * kBeats),
                        static_cast<size_t>(i * kBeats),
                        static_cast<uint32_t>(i),
                        addrs[static_cast<size_t>(i)]);
    }
    REQUIRE(bench.wr_taken_cycles.empty());
}

// Reads and writes alternating on one serialized engine. The two DIRECTIONS are
// independent: the return path is not part of the request engine, so a response
// beat can be presented on the very cycle a write beat is being accepted — the
// scenario searches for that coincidence rather than hoping to hit it, because
// a wrapper that shared one register between them could not produce it.
template <typename Dut>
inline void scenario_interleaved_completions() {
    bool saw_concurrent = false;
    for (int delay = 1; delay <= 10 && !saw_concurrent; delay++) {
        Bench<Dut> bench(delay);
        uint32_t rng = 0xFACEu + static_cast<uint32_t>(delay);
        std::vector<uint32_t> read_addrs;
        std::vector<WriteRec> writes;

        for (int op = 0; op < 8; op++) {
            const uint32_t addr =
                0x0300'0000u + static_cast<uint32_t>(op) * 0x280u;
            if (op % 2 == 0) {
                read_addrs.push_back(addr);
                bench.issue_read(addr, static_cast<uint32_t>(op / 2));
            } else {
                writes.push_back(random_write(rng, addr, /*masked=*/true));
                bench.issue_write(writes.back());
            }
        }
        bench.run(64 + 8 * (delay + kBeats + 2));

        REQUIRE(bench.resps.size()
                == read_addrs.size() * static_cast<size_t>(kBeats));
        for (size_t i = 0; i < read_addrs.size(); i++) {
            INFO("read " << i);
            check_resp_line(bench, i * static_cast<size_t>(kBeats),
                            i * static_cast<size_t>(kBeats),
                            static_cast<uint32_t>(i), read_addrs[i]);
        }
        // The write bursts appear at the bus in issue order with their own
        // payloads and their own masks; the reads are single beats between
        // them.
        size_t write_index = 0;
        for (size_t i = 0; i < bench.accepted.size();) {
            if (bench.accepted[i].is_read) {
                i++;
                continue;
            }
            check_burst(bench, i, writes[write_index]);
            write_index++;
            i += static_cast<size_t>(kBeats);
        }
        REQUIRE(write_index == writes.size());
        REQUIRE(bench.wr_taken_cycles.size()
                == writes.size() * static_cast<size_t>(kBeats));

        for (const uint64_t taken : bench.wr_taken_cycles) {
            for (const SeenBeat& seen : bench.resps) {
                if (seen.cycle == taken) saw_concurrent = true;
            }
        }
    }
    // A read-return presentation on the same cycle a write beat is accepted:
    // the two directions genuinely share nothing.
    REQUIRE(saw_concurrent);
}

}  // namespace mbw_tb
