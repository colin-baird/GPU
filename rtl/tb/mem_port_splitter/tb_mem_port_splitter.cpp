// tb_mem_port_splitter — SMOKE coverage for rtl/core/mem_port_splitter.sv, the
// per-SM 1:C external-memory port splitter at soc_top's port seam (spec §6.8's
// port widening, §5.6.1 on both faces).
//
// The unit has NO sim counterpart, so — like an rtl/prim/ wrapper — its
// reference is its own documented contract: the module's stated invariants
// I1–I4 and the shared Avalon slave model in tb/mem_common/, which is written
// from §5.6.1 and never from observed DUT behavior. Nothing here is read off
// the DUT or off the simulator.
//
// THE BENCH IS BOTH SIDES. Upstream it plays `mem_bus_wrapper`'s master
// exactly: one command at a time, held unchanged until `up_waitrequest`
// clears, a write burst as LINE_BEATS beats over a held address with per-beat
// data and enables. Downstream it serves C independent `AvalonSlave` models in
// STORM mode at DIFFERENT seeds and DIFFERENT base latencies — the skew is the
// point, because a uniform-latency bench would let returns arrive in issue
// order by accident and leave the reorder core untested.
//
// WHAT IT CHECKS:
//   - I1: every upstream beat matches the golden ISSUE-ORDER queue — reads
//     presented whole and in acceptance order, beat indices ascending
//     0..LINE_BEATS-1, exactly LINE_BEATS per read, data equal to the slave
//     model's pattern for that line's quarter.
//   - I2 / route: every downstream command lands on its address's channel; a
//     write burst's beats land contiguously on one channel; the accepted
//     downstream command count equals the accepted upstream count, so nothing
//     is dropped or duplicated.
//   - writes: every byte the master wrote under its enables is in the
//     reference memory, at the address the burst named.
//   - the admission gate: with completions withheld, a new write burst's
//     beat 0 is taken at the face (the stop is REGISTERED and low) but held
//     in the input skid at exactly MAX_OUTSTANDING_WR outstanding, and the
//     stop stands against beat 1 from the next cycle; releasing the
//     completions lets the burst through.
//   - `idle`: low while anything is outstanding, high after quiesce.
//   - the Avalon hold rule on both faces (the slave models' own monitor covers
//     the downstream side; the bench's held command covers the upstream one).
#include "catch.hpp"

#include "Vmem_port_splitter.h"
#include "verilated.h"

#include "avalon_slave.h"

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <random>
#include <vector>

namespace {

using rtl_tb::AcceptedBeat;
using rtl_tb::AvalonSlave;
using rtl_tb::kAvlWords;
using rtl_tb::kBeats;
using rtl_tb::kBeatBytes;
using rtl_tb::kLineWords;
using rtl_tb::pattern_word;

constexpr uint32_t kChannels = 4;      // the DUT's elaborated NUM_CHANNELS
constexpr uint32_t kChSelLsb = 7;      // the TB's -GCH_SEL_LSB (one line/stripe)
constexpr uint32_t kMaxOutstandingWr = 16;  // the DUT's default
constexpr uint32_t kBurstW = 11;       // lsu_pkg::BURSTCOUNT_W

// The scalar Avalon face AvalonSlave binds, one per downstream channel.
struct ChView {
    uint8_t avl_read = 0;
    uint8_t avl_write = 0;
    uint32_t avl_address = 0;
    uint32_t avl_burstcount = 0;
    uint32_t avl_byteenable = 0;
    uint32_t avl_writedata[kAvlWords] = {};
    uint8_t avl_waitrequest = 0;
    uint8_t avl_readdatavalid = 0;
    uint32_t avl_readdata[kAvlWords] = {};
};

uint32_t channel_of(uint32_t addr) {
    return (addr >> kChSelLsb) & (kChannels - 1u);
}

// A field of a packed plane Verilator widened past 32 bits. Only
// `ch_burstcount` needs it; every other wide plane is word-indexed.
uint32_t plane_field(uint64_t v, uint32_t lsb, uint32_t width) {
    return static_cast<uint32_t>((v >> lsb) & ((1ull << width) - 1ull));
}

struct WriteRec {
    uint32_t addr = 0;
    std::vector<uint32_t> line;  // kLineWords words
    std::vector<uint32_t> be;    // kBeats masks
};

class Bench {
public:
    Vmem_port_splitter dut;
    std::array<ChView, kChannels> view;
    std::vector<std::unique_ptr<AvalonSlave<ChView>>> slave;

    // I1's golden: the addresses of accepted reads, in upstream acceptance
    // order. The head is the line whose beats must come out next.
    std::deque<uint32_t> issue_order;
    uint32_t exp_beat = 0;
    uint64_t presented_beats = 0;

    // Downstream census, per channel.
    std::array<uint64_t, kChannels> ch_cmds = {};
    uint64_t up_cmds_accepted = 0;

    // What the slaves actually saw written, byte by byte, against what the
    // bench intended to write.
    std::map<uint32_t, uint8_t> seen_mem;
    std::map<uint32_t, uint8_t> want_mem;

    // Write-completion sideband: a burst's final beat earns one pulse, emitted
    // at one per channel per cycle. `withhold` parks them instead, which is
    // how the admission gate is walked to its bound.
    std::array<uint32_t, kChannels> wr_beat = {};
    std::array<uint32_t, kChannels> owed = {};  // pulses earned, not yet sent
    std::array<bool, kChannels> pulse = {};
    bool withhold = false;

    int64_t cycle = 0;

    Bench() {
        for (uint32_t c = 0; c < kChannels; c++) {
            // Distinct seed, distinct waitrequest density, distinct base
            // latency: channel c is 6 cycles slower than channel c-1, so a
            // later read on a fast channel routinely overtakes an earlier one
            // on a slow channel.
            slave.push_back(std::make_unique<AvalonSlave<ChView>>(
                view[c], 0xC0FFEEu + c * 0x9E37u, 20 + static_cast<int>(c) * 5,
                15, 3 + static_cast<int>(c) * 6));
        }
        dut.up_read = 0;
        dut.up_write = 0;
        dut.up_address = 0;
        dut.up_burstcount = kBeats;
        dut.up_byteenable = 0;
        for (int w = 0; w < kAvlWords; w++) dut.up_writedata[w] = 0;
        for (uint32_t c = 0; c < kChannels; c++) slave[c]->quiesce_inputs();
        push_inputs();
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

    void pull_outputs() {
        for (uint32_t c = 0; c < kChannels; c++) {
            ChView& v = view[c];
            v.avl_read = static_cast<uint8_t>((dut.ch_read >> c) & 1u);
            v.avl_write = static_cast<uint8_t>((dut.ch_write >> c) & 1u);
            v.avl_address = dut.ch_address[c];
            v.avl_burstcount = plane_field(dut.ch_burstcount, kBurstW * c, kBurstW);
            v.avl_byteenable = dut.ch_byteenable[c];
            for (int w = 0; w < kAvlWords; w++) {
                v.avl_writedata[w] =
                    dut.ch_writedata[c * static_cast<uint32_t>(kAvlWords) +
                                     static_cast<uint32_t>(w)];
            }
        }
    }

    void push_inputs() {
        uint32_t waitreq = 0;
        uint32_t rdvalid = 0;
        uint32_t wrdone = 0;
        for (uint32_t c = 0; c < kChannels; c++) {
            const ChView& v = view[c];
            waitreq |= static_cast<uint32_t>(v.avl_waitrequest & 1u) << c;
            rdvalid |= static_cast<uint32_t>(v.avl_readdatavalid & 1u) << c;
            wrdone |= static_cast<uint32_t>(pulse[c] ? 1u : 0u) << c;
            for (int w = 0; w < kAvlWords; w++) {
                dut.ch_readdata[c * static_cast<uint32_t>(kAvlWords) +
                                static_cast<uint32_t>(w)] = v.avl_readdata[w];
            }
        }
        dut.ch_waitrequest = static_cast<uint8_t>(waitreq);
        dut.ch_readdatavalid = static_cast<uint8_t>(rdvalid);
        dut.ch_wr_complete = static_cast<uint8_t>(wrdone);
    }

    // One full clock cycle. `up_accepted` reports whether this cycle's
    // upstream command was taken, which is only meaningful after the eval that
    // settles `up_waitrequest` off the channels' own stalls.
    bool up_accepted = false;

    void tick() {
        // One earned completion per channel leaves as a one-cycle pulse.
        for (uint32_t c = 0; c < kChannels; c++) {
            pulse[c] = !withhold && (owed[c] != 0u);
            if (pulse[c]) owed[c]--;
        }
        for (uint32_t c = 0; c < kChannels; c++) slave[c]->drive();
        push_inputs();
        dut.eval();
        pull_outputs();

        const bool cmd_up = dut.up_read || dut.up_write;
        up_accepted = cmd_up && !dut.up_waitrequest;

        check_response();

        for (uint32_t c = 0; c < kChannels; c++) {
            slave[c]->observe();
            if (!slave[c]->error.empty()) {
                FAIL("channel " + std::to_string(c) + ": " + slave[c]->error);
            }
            harvest(c);
        }

        dut.clk = 1; dut.eval();
        for (uint32_t c = 0; c < kChannels; c++) slave[c]->post_edge();
        dut.clk = 0; dut.eval();
        pull_outputs();
        cycle++;
    }

    // I1: the upstream beat stream against the golden issue-order queue.
    void check_response() {
        if (!dut.up_readdatavalid) return;
        REQUIRE_FALSE(issue_order.empty());
        const uint32_t addr = issue_order.front();
        for (int w = 0; w < kAvlWords; w++) {
            const uint32_t want =
                pattern_word(addr, static_cast<int>(exp_beat), w);
            REQUIRE(dut.up_readdata[w] == want);
        }
        presented_beats++;
        exp_beat++;
        if (exp_beat == static_cast<uint32_t>(kBeats)) {
            exp_beat = 0;
            issue_order.pop_front();
        }
    }

    // The downstream census: route, burst shape, and the written bytes.
    void harvest(uint32_t c) {
        for (const AcceptedBeat& beat : slave[c]->accepted) {
            REQUIRE(channel_of(beat.addr) == c);
            REQUIRE(beat.burstcount == static_cast<uint32_t>(kBeats));
            ch_cmds[c]++;
            if (beat.is_read) continue;
            const uint32_t base = beat.addr + wr_beat[c] * kBeatBytes;
            for (uint32_t b = 0; b < kBeatBytes; b++) {
                if (((beat.byteenable >> b) & 1u) == 0u) continue;
                const uint32_t word = beat.wdata[b / 4];
                seen_mem[base + b] =
                    static_cast<uint8_t>(word >> (8u * (b % 4u)));
            }
            const bool last = wr_beat[c] == static_cast<uint32_t>(kBeats) - 1u;
            wr_beat[c] = (wr_beat[c] + 1u) % static_cast<uint32_t>(kBeats);
            if (last) owed[c]++;
        }
        slave[c]->accepted.clear();
    }

    bool completions_owed() const {
        for (uint32_t c = 0; c < kChannels; c++) {
            if (owed[c] != 0u || pulse[c]) return true;
        }
        return false;
    }

    // The architectural ceiling on simultaneously outstanding reads
    // (lsu_pkg::MAX_READ_IDS): read ids are unique while outstanding, so the
    // real master never exceeds it and the splitter's queues are sized to it.
    // The bench honours the same bound — pushing past it is the interface
    // violation the ticket FIFO deliberately does not absorb.
    static constexpr std::size_t kMaxReadIds = 20;

    void issue_read(uint32_t addr) {
        for (int guard = 0; guard < 20000; guard++) {
            if (issue_order.size() < kMaxReadIds) break;
            tick();
        }
        REQUIRE(issue_order.size() < kMaxReadIds);
        dut.up_read = 1;
        dut.up_write = 0;
        dut.up_address = addr;
        dut.up_burstcount = kBeats;
        dut.up_byteenable = rtl_tb::kBeAll;
        for (int guard = 0; guard < 1000; guard++) {
            tick();
            if (up_accepted) {
                issue_order.push_back(addr);
                up_cmds_accepted++;
                dut.up_read = 0;
                return;
            }
        }
        FAIL("read command never accepted");
    }

    void present_beat(const WriteRec& rec, int beat) {
        for (int w = 0; w < kAvlWords; w++) {
            dut.up_writedata[w] =
                rec.line[static_cast<size_t>(beat * kAvlWords + w)];
        }
        dut.up_byteenable = rec.be[static_cast<size_t>(beat)];
    }

    void issue_write(const WriteRec& rec) {
        dut.up_read = 0;
        dut.up_write = 1;
        dut.up_address = rec.addr;
        dut.up_burstcount = kBeats;
        int beat = 0;
        present_beat(rec, 0);
        for (int guard = 0; guard < 4000; guard++) {
            tick();
            if (!up_accepted) continue;
            note_written(rec, beat);
            up_cmds_accepted++;
            beat++;
            if (beat == kBeats) {
                dut.up_write = 0;
                return;
            }
            present_beat(rec, beat);
        }
        FAIL("write burst never completed");
    }

    void note_written(const WriteRec& rec, int beat) {
        const uint32_t base = rec.addr + static_cast<uint32_t>(beat) * kBeatBytes;
        const uint32_t mask = rec.be[static_cast<size_t>(beat)];
        for (uint32_t b = 0; b < kBeatBytes; b++) {
            if (((mask >> b) & 1u) == 0u) continue;
            const uint32_t word =
                rec.line[static_cast<size_t>(beat * kAvlWords) + b / 4];
            want_mem[base + b] = static_cast<uint8_t>(word >> (8u * (b % 4u)));
        }
    }

    // Run until the splitter reports itself empty, with nothing owed.
    void quiesce(int max_cycles) {
        withhold = false;
        for (int i = 0; i < max_cycles; i++) {
            if (dut.idle && issue_order.empty() && !completions_owed()) return;
            tick();
        }
        FAIL("splitter never went idle");
    }
};

WriteRec make_write(std::mt19937& rng, uint32_t addr) {
    WriteRec rec;
    rec.addr = addr;
    rec.line.resize(kLineWords);
    for (uint32_t& w : rec.line) w = rng();
    rec.be.resize(kBeats);
    for (int b = 0; b < kBeats; b++) {
        // A fully-masked beat is legal on this attach (§5.6.1) and is the
        // shape a written-around store miss produces, so one is always in the
        // mix.
        rec.be[static_cast<size_t>(b)] = (b == 1) ? 0u : rng();
    }
    return rec;
}

// Line addresses that walk all four channels at kChSelLsb = 7.
uint32_t line_addr(uint32_t index) {
    return 0x1000u + index * 128u;
}

}  // namespace

TEST_CASE("mem_port_splitter: an interleaved read/write mix across all channels "
          "is presented upstream in exact issue order",
          "[rtl][mem_port_splitter]") {
    Bench b;
    std::mt19937 rng(0x51173Eu);

    // 24 commands spanning every channel, reads and writes interleaved so a
    // read to a fast channel is issued behind a read to a slow one.
    uint64_t reads = 0;
    uint64_t writes = 0;
    for (uint32_t i = 0; i < 24; i++) {
        const uint32_t addr = line_addr(i);
        if ((i % 3u) == 2u) {
            b.issue_write(make_write(rng, addr));
            writes++;
        } else {
            b.issue_read(addr);
            reads++;
        }
    }
    b.quiesce(20000);

    // I1: every read fully presented, LINE_BEATS beats each, none left over.
    CHECK(b.issue_order.empty());
    CHECK(b.exp_beat == 0u);
    CHECK(b.presented_beats == reads * static_cast<uint64_t>(kBeats));

    // Route and conservation: the downstream commands sum to the upstream
    // ones, and every channel actually carried traffic.
    uint64_t down = 0;
    for (uint32_t c = 0; c < kChannels; c++) {
        CHECK(b.ch_cmds[c] > 0);
        down += b.ch_cmds[c];
    }
    CHECK(down == b.up_cmds_accepted);
    CHECK(b.up_cmds_accepted == reads + writes * static_cast<uint64_t>(kBeats));

    // Every enabled byte the master wrote reached the slave that owns its
    // channel, at the address the burst named.
    CHECK(b.seen_mem == b.want_mem);

    // I4: quiescent means quiescent.
    CHECK(b.dut.idle == 1);
}

TEST_CASE("mem_port_splitter: idle is low while traffic is outstanding",
          "[rtl][mem_port_splitter]") {
    Bench b;
    b.issue_read(line_addr(5));
    // The ticket is in the queue from the acceptance edge, so the very next
    // cycle already reports busy — the ordering the drain fold rests on.
    b.tick();
    CHECK(b.dut.idle == 0);
    b.quiesce(20000);
    CHECK(b.dut.idle == 1);
}

TEST_CASE("mem_port_splitter: the write-admission gate holds a new burst at the "
          "outstanding bound and releases it when completions arrive",
          "[rtl][mem_port_splitter]") {
    Bench b;
    std::mt19937 rng(0xA11CEu);
    b.withhold = true;

    for (uint32_t i = 0; i < kMaxOutstandingWr; i++) {
        b.issue_write(make_write(rng, line_addr(i)));
    }
    CHECK(b.dut.idle == 0);

    // The next burst's FIRST beat is taken at the face — the stop is
    // registered and low — but must not be admitted: the bound is reached and
    // no completion has been returned, so it parks in the input skid and the
    // stop stands against beat 1 from the next cycle on.
    const WriteRec blocked = make_write(rng, line_addr(kMaxOutstandingWr));
    b.dut.up_read = 0;
    b.dut.up_write = 1;
    b.dut.up_address = blocked.addr;
    b.dut.up_burstcount = kBeats;
    b.present_beat(blocked, 0);
    b.tick();
    REQUIRE(b.up_accepted);
    b.note_written(blocked, 0);
    b.up_cmds_accepted++;
    b.present_beat(blocked, 1);
    for (int i = 0; i < 64; i++) {
        b.tick();
        REQUIRE_FALSE(b.up_accepted);
        REQUIRE(b.dut.up_waitrequest == 1);
    }

    // Releasing the parked completions admits the parked beat 0 and the stop
    // falls; the burst then plays out normally from beat 1.
    b.withhold = false;
    bool admitted = false;
    for (int i = 0; i < 256 && !admitted; i++) {
        b.tick();
        if (b.up_accepted) admitted = true;
    }
    CHECK(admitted);
    // Finish the burst so the bench leaves the face clean.
    b.note_written(blocked, 1);
    b.up_cmds_accepted++;
    for (int beat = 2; beat < kBeats; beat++) {
        b.present_beat(blocked, beat);
        bool taken = false;
        for (int i = 0; i < 256 && !taken; i++) {
            b.tick();
            if (b.up_accepted) taken = true;
        }
        REQUIRE(taken);
        b.note_written(blocked, beat);
        b.up_cmds_accepted++;
    }
    b.dut.up_write = 0;

    b.quiesce(20000);
    CHECK(b.dut.idle == 1);
    CHECK(b.seen_mem == b.want_mem);
}

TEST_CASE("mem_port_splitter: reads confined to one channel still come back in "
          "order and drain",
          "[rtl][mem_port_splitter]") {
    Bench b;
    // The worst case the beat FIFOs are sized for: every outstanding read on
    // one channel. Ten is below the architectural MAX_READ_IDS ceiling and
    // well inside the default depth.
    for (uint32_t i = 0; i < 10; i++) {
        b.issue_read(0x1000u + i * (128u * kChannels));
    }
    b.quiesce(20000);
    CHECK(b.presented_beats == 10u * static_cast<uint64_t>(kBeats));
    CHECK(b.ch_cmds[channel_of(0x1000u)] == 10u);
    CHECK(b.dut.idle == 1);
}
