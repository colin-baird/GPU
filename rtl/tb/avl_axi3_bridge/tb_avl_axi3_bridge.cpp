// tb_avl_axi3_bridge — SMOKE coverage for rtl/core/avl_axi3_bridge.sv, the
// per-channel Avalon→AXI3 adapter with clock domain crossing (spec §5.6.2).
//
// The unit has NO sim counterpart, so — like an rtl/prim/ wrapper — its
// reference is its own documented contract (A-I1..A-I7) and the shared AXI3
// slave model in tb/mem_common/, which is written from the AXI3 ordering
// rules and never from observed DUT behavior. Nothing here is read off the
// DUT or off the simulator.
//
// TWO REAL CLOCKS. The bench runs the SM clock and the AXI clock at the
// deployment ratio 250:450 = 5:9 (slow period 18 ticks, fast period 10, one
// coincidence every 90), so every CDC crossing is exercised at a genuinely
// asynchronous phase relationship that drifts through all nine alignments.
// Each domain follows the tree's TB discipline against its own clock:
// drive → eval → observe → edge → post_edge.
//
// THE BENCH IS BOTH SIDES. Upstream it plays one mem_port_splitter channel
// plane exactly: one command at a time, held unchanged until
// avl_waitrequest clears, a write burst as LINE_BEATS beats over a held
// address. Downstream the Axi3Slave model provides ready jitter, latency,
// BRESP parking (b_stall) and the A-I1/A-I2/A-I3 monitors.
//
// WHAT IT CHECKS:
//   - reads return whole lines in issue order, beats ascending, data equal
//     to the slave-visible bytes at acceptance (written bytes over the
//     pattern);
//   - writes land in the slave's memory under their per-beat strobes, and
//     each earns exactly one wr_complete pulse (A-I4);
//   - the A-I1 RAW hold: a same-line read is refused while the write's
//     BRESP is parked, a different-line read flows past, and the slave's
//     own ordering monitor stays clean throughout;
//   - the write-admission bound: with BRESPs parked, burst MAX+1's first
//     beat is refused at exactly MAX_OUTSTANDING_WR outstanding;
//   - `idle`: low while anything is in flight, high after quiesce (A-I7);
//   - axi_err_q: a SLVERR latches the sticky observable;
//   - a mixed storm under ready jitter, latency skew and inter-beat gaps.
//
// The storm never writes a line that has a read outstanding: AXI orders a
// write after a read of one line no more than it orders a read after a
// write, and the bridge deliberately does not buy that ordering — the SM
// cannot produce the race (a same-line store chains as a store secondary
// behind the MSHR, §5.3.1), and the copy engine's exposure is a recorded
// §5.4 non-guarantee. The bench honours the same by-construction shape.
#include "catch.hpp"

#include "Vavl_axi3_bridge.h"
#include "verilated.h"

#include "avalon_slave.h"
#include "axi3_slave.h"
#include "plane_bits.h"

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

using rtl_tb::Axi3Config;
using rtl_tb::Axi3PortView;
using rtl_tb::Axi3Slave;
using rtl_tb::kAvlWords;
using rtl_tb::kBeatBytes;
using rtl_tb::kBeats;
using rtl_tb::kLineWords;
using rtl_tb::pattern_word;

constexpr uint64_t kSlowPeriod = 18;  // 250 MHz
constexpr uint64_t kFastPeriod = 10;  // 450 MHz
constexpr uint32_t kLineBytes = static_cast<uint32_t>(kBeats) * kBeatBytes;
constexpr uint32_t kMaxOutstandingWr = 16;  // the DUT default
constexpr std::size_t kMaxReadIds = 20;     // lsu_pkg::MAX_READ_IDS

// The DUT's AXI3 face is two packed structs (bus_pkg::axi3_req_t and
// axi3_rsp_t). The slave model binds scalar names, so the bench copies the
// struct into an Axi3PortView after every eval and the slave's drives back
// before the next. A struct packs its last member at bit 0.
constexpr uint32_t kAxiAddrW = 34;  // bus_pkg::AXI3_ADDR_W
constexpr uint32_t kAxiIdW = 6;     // bus_pkg::AXI3_ID_W

struct BitCursor {
    uint32_t* w;
    uint32_t pos = 0;

    uint64_t get(uint32_t n) {
        const uint64_t v = rtl_tb::get_bits(w, pos, n);
        pos += n;
        return v;
    }
    void put(uint32_t n, uint64_t v) {
        for (uint32_t i = 0; i < n; i++, pos++) {
            const uint32_t bit = 1u << (pos % 32);
            w[pos / 32] = ((v >> i) & 1u) ? (w[pos / 32] | bit) : (w[pos / 32] & ~bit);
        }
    }
};

// axi3_ax_t, from bit 0: id, burst, size, len, addr.
void get_ax(BitCursor& c, uint8_t& id, uint8_t& burst, uint8_t& size, uint8_t& len,
            uint64_t& addr) {
    id = static_cast<uint8_t>(c.get(kAxiIdW));
    burst = static_cast<uint8_t>(c.get(2));
    size = static_cast<uint8_t>(c.get(3));
    len = static_cast<uint8_t>(c.get(4));
    addr = c.get(kAxiAddrW);
}

void pull_req(Vavl_axi3_bridge& dut, Axi3PortView& v) {
    BitCursor c{dut.axi_req.data()};
    v.axi_bready = static_cast<uint8_t>(c.get(1));
    v.axi_rready = static_cast<uint8_t>(c.get(1));
    v.axi_wid = static_cast<uint8_t>(c.get(kAxiIdW));
    v.axi_wlast = static_cast<uint8_t>(c.get(1));
    v.axi_wstrb = static_cast<uint32_t>(c.get(32));
    for (int i = 0; i < kAvlWords; i++) v.axi_wdata[i] = static_cast<uint32_t>(c.get(32));
    v.axi_wvalid = static_cast<uint8_t>(c.get(1));
    get_ax(c, v.axi_awid, v.axi_awburst, v.axi_awsize, v.axi_awlen, v.axi_awaddr);
    v.axi_awvalid = static_cast<uint8_t>(c.get(1));
    get_ax(c, v.axi_arid, v.axi_arburst, v.axi_arsize, v.axi_arlen, v.axi_araddr);
    v.axi_arvalid = static_cast<uint8_t>(c.get(1));
}

void push_rsp(Vavl_axi3_bridge& dut, const Axi3PortView& v) {
    BitCursor c{dut.axi_rsp.data()};
    c.put(kAxiIdW, v.axi_bid);
    c.put(2, v.axi_bresp);
    c.put(1, v.axi_bvalid);
    c.put(kAxiIdW, v.axi_rid);
    c.put(1, v.axi_rlast);
    c.put(2, v.axi_rresp);
    for (int i = 0; i < kAvlWords; i++) c.put(32, v.axi_rdata[i]);
    c.put(1, v.axi_rvalid);
    c.put(1, v.axi_wready);
    c.put(1, v.axi_awready);
    c.put(1, v.axi_arready);
}

struct PendingRead {
    uint32_t addr = 0;
    std::array<uint32_t, kLineWords> want{};  // expected at acceptance
};

class Bench {
public:
    Vavl_axi3_bridge dut;
    Axi3PortView view;
    Axi3Slave<Axi3PortView> slave;

    // Slow-domain golden state.
    std::deque<PendingRead> issue_order;
    uint32_t exp_beat = 0;
    uint64_t beats_seen = 0;
    uint64_t wr_completes = 0;
    uint64_t writes_issued = 0;
    std::map<uint64_t, uint8_t> want_mem;  // bytes the bench has written
    std::map<uint32_t, uint32_t> reads_open;  // line addr -> outstanding reads

    bool avl_accepted = false;  // sampled at the most recent slow edge

    explicit Bench(const Axi3Config& cfg) : slave(view, cfg) {
        dut.avl_read = 0;
        dut.avl_write = 0;
        dut.avl_address = 0;
        dut.avl_burstcount = kBeats;
        dut.avl_byteenable = 0;
        for (int w = 0; w < kAvlWords; w++) dut.avl_writedata[w] = 0;
        dut.slice_base = 0;
        slave.quiesce_inputs();

        // Reset both domains together (the fifo_async bring-up contract),
        // long enough for several cycles of each.
        dut.rst_n = 0;
        dut.axi_rst_n = 0;
        dut.clk = 0;
        dut.axi_clk = 0;
        eval();
        for (int i = 0; i < 8 * static_cast<int>(kSlowPeriod); i++) tick(false);
        dut.rst_n = 1;
        dut.axi_rst_n = 1;
        eval();
    }

    void eval() {
        push_rsp(dut, view);
        dut.eval();
        pull_req(dut, view);
    }

    // One time tick: advances both square waves, runs each domain's TB
    // callbacks around its own rising edge.
    void tick(bool live = true) {
        t_++;
        const bool slow_new = (t_ % kSlowPeriod) < (kSlowPeriod / 2);
        const bool fast_new = (t_ % kFastPeriod) < (kFastPeriod / 2);
        const bool slow_rise = slow_new && !slow_q_;
        const bool fast_rise = fast_new && !fast_q_;

        if (live && fast_rise) slave.drive();
        eval();

        if (live && slow_rise) sample_slow();
        if (live && fast_rise) {
            slave.observe();
            if (!slave.error.empty()) FAIL("axi3_slave: " + slave.error);
        }

        dut.clk = slow_new ? 1 : 0;
        dut.axi_clk = fast_new ? 1 : 0;
        slow_q_ = slow_new;
        fast_q_ = fast_new;
        eval();

        if (live && fast_rise) slave.post_edge();
    }

    // Advance to (and through) the next slow-domain rising edge.
    void slow_cycle() {
        const uint64_t start = t_;
        while (true) {
            const uint64_t before = t_ % kSlowPeriod;
            tick();
            if (before == kSlowPeriod - 1) break;
            REQUIRE(t_ - start < 4 * kSlowPeriod);
        }
    }

    void run_slow_cycles(int n) {
        for (int i = 0; i < n; i++) slow_cycle();
    }

    // The pre-edge sample of the slow domain: command acceptance, response
    // beats, completion pulses.
    void sample_slow() {
        const bool cmd_up = dut.avl_read || dut.avl_write;
        avl_accepted = cmd_up && !dut.avl_waitrequest;

        if (dut.avl_readdatavalid) {
            REQUIRE_FALSE(issue_order.empty());
            const PendingRead& pr = issue_order.front();
            for (int w = 0; w < kAvlWords; w++) {
                const uint32_t want = pr.want[static_cast<size_t>(
                    static_cast<int>(exp_beat) * kAvlWords + w)];
                REQUIRE(dut.avl_readdata[w] == want);
            }
            beats_seen++;
            exp_beat++;
            if (exp_beat == static_cast<uint32_t>(kBeats)) {
                exp_beat = 0;
                const uint32_t line = pr.addr;
                issue_order.pop_front();
                REQUIRE(reads_open[line] > 0u);
                if (--reads_open[line] == 0u) reads_open.erase(line);
            }
        }

        if (dut.wr_complete) wr_completes++;
    }

    // The expected whole line as a read ACCEPTED NOW must observe it: the
    // bench's own written bytes over the background pattern (the same
    // overlay the slave model serves, anchored by the A-I1 hold).
    std::array<uint32_t, kLineWords> expected_line(uint32_t addr) const {
        std::array<uint32_t, kLineWords> line{};
        for (int b = 0; b < kBeats; b++) {
            for (int w = 0; w < kAvlWords; w++) {
                const uint32_t pat = pattern_word(addr, b, w);
                uint32_t v = 0;
                for (uint32_t byte = 0; byte < 4; byte++) {
                    const uint64_t a = static_cast<uint64_t>(addr) +
                                       static_cast<uint64_t>(b) * kBeatBytes +
                                       static_cast<uint64_t>(w) * 4u + byte;
                    const auto it = want_mem.find(a);
                    const uint8_t x = (it != want_mem.end())
                                          ? it->second
                                          : static_cast<uint8_t>(pat >> (8u * byte));
                    v |= static_cast<uint32_t>(x) << (8u * byte);
                }
                line[static_cast<size_t>(b * kAvlWords + w)] = v;
            }
        }
        return line;
    }

    // Present a read until accepted (held per the Avalon master rule).
    void issue_read(uint32_t addr) {
        for (int guard = 0; guard < 40000; guard++) {
            if (issue_order.size() < kMaxReadIds) break;
            slow_cycle();
        }
        REQUIRE(issue_order.size() < kMaxReadIds);
        dut.avl_read = 1;
        dut.avl_write = 0;
        dut.avl_address = addr;
        dut.avl_burstcount = kBeats;
        dut.avl_byteenable = rtl_tb::kBeAll;
        for (int guard = 0; guard < 40000; guard++) {
            slow_cycle();
            if (avl_accepted) {
                PendingRead pr;
                pr.addr = addr;
                pr.want = expected_line(addr);
                issue_order.push_back(pr);
                reads_open[addr]++;
                dut.avl_read = 0;
                return;
            }
        }
        FAIL("read command never accepted");
    }

    // Present one write burst (LINE_BEATS held beats) until fully accepted.
    // Returns false (without touching golden state) if the FIRST beat is
    // still refused after `first_beat_limit` slow cycles — the admission-
    // gate probe. A burst whose first beat was taken always completes.
    bool issue_write(uint32_t addr, const std::array<uint32_t, kLineWords>& data,
                     const std::array<uint32_t, kBeats>& be,
                     int first_beat_limit = 40000) {
        dut.avl_write = 1;
        dut.avl_read = 0;
        dut.avl_address = addr;
        dut.avl_burstcount = kBeats;
        for (int beat = 0; beat < kBeats; beat++) {
            for (int w = 0; w < kAvlWords; w++) {
                dut.avl_writedata[w] =
                    data[static_cast<size_t>(beat * kAvlWords + w)];
            }
            dut.avl_byteenable = be[static_cast<size_t>(beat)];
            bool taken = false;
            const int limit = (beat == 0) ? first_beat_limit : 40000;
            for (int guard = 0; guard < limit; guard++) {
                slow_cycle();
                if (avl_accepted) {
                    taken = true;
                    break;
                }
            }
            if (!taken) {
                REQUIRE(beat == 0);  // a started burst must complete
                dut.avl_write = 0;
                return false;
            }
        }
        dut.avl_write = 0;
        for (int beat = 0; beat < kBeats; beat++) {
            for (uint32_t byte = 0; byte < kBeatBytes; byte++) {
                if (((be[static_cast<size_t>(beat)] >> byte) & 1u) == 0u) continue;
                const uint32_t word =
                    data[static_cast<size_t>(beat * kAvlWords) + byte / 4u];
                want_mem[static_cast<uint64_t>(addr) +
                         static_cast<uint64_t>(beat) * kBeatBytes + byte] =
                    static_cast<uint8_t>(word >> (8u * (byte % 4u)));
            }
        }
        writes_issued++;
        return true;
    }

    void wait_quiesce() {
        for (int guard = 0; guard < 40000; guard++) {
            if (dut.idle && issue_order.empty() &&
                wr_completes == writes_issued) {
                return;
            }
            slow_cycle();
        }
        FAIL("bridge never quiesced");
    }

    // Every byte the bench wrote is in the slave's memory.
    void check_written_bytes() const {
        for (const auto& [addr, byte] : want_mem) {
            const auto it = slave.mem.find(addr);
            REQUIRE(it != slave.mem.end());
            REQUIRE(it->second == byte);
        }
    }

private:
    uint64_t t_ = 0;
    bool slow_q_ = false;
    bool fast_q_ = false;
};

std::array<uint32_t, kLineWords> make_line(uint32_t seed) {
    std::array<uint32_t, kLineWords> v{};
    for (int i = 0; i < kLineWords; i++) {
        v[static_cast<size_t>(i)] =
            seed * 0x01000193u + static_cast<uint32_t>(i) * 0x9E3779B1u;
    }
    return v;
}

std::array<uint32_t, kBeats> all_bytes() {
    std::array<uint32_t, kBeats> be{};
    be.fill(rtl_tb::kBeAll);
    return be;
}

}  // namespace

TEST_CASE("avl_axi3_bridge: a single read returns the pattern line") {
    Axi3Config cfg;
    cfg.rd_latency = 6;
    Bench b(cfg);

    b.issue_read(0x0000'2000u);
    for (int guard = 0; guard < 2000 && b.beats_seen < 4; guard++) b.slow_cycle();
    REQUIRE(b.beats_seen == static_cast<uint64_t>(kBeats));
    REQUIRE(b.issue_order.empty());
    b.wait_quiesce();
    REQUIRE(b.dut.axi_err_q == 0);
}

TEST_CASE("avl_axi3_bridge: reads stream whole and in order under jitter") {
    Axi3Config cfg;
    cfg.seed = 0xA1u;
    cfg.ready_pct = 30;
    cfg.rd_latency = 3;
    cfg.rd_gap_pct = 25;
    Bench b(cfg);

    for (uint32_t i = 0; i < 24; i++) {
        b.issue_read(0x0001'0000u + (i % 7u) * kLineBytes);
    }
    for (int guard = 0; guard < 40000 && !b.issue_order.empty(); guard++) {
        b.slow_cycle();
    }
    REQUIRE(b.issue_order.empty());
    REQUIRE(b.beats_seen == 24u * static_cast<uint64_t>(kBeats));
    REQUIRE(b.slave.reads_accepted == 24u);
    b.wait_quiesce();
}

TEST_CASE("avl_axi3_bridge: writes land under per-beat strobes, one "
          "wr_complete each") {
    Axi3Config cfg;
    cfg.seed = 0xB2u;
    cfg.ready_pct = 20;
    cfg.b_latency = 5;
    Bench b(cfg);

    std::mt19937 rng(7);
    for (uint32_t i = 0; i < 10; i++) {
        std::array<uint32_t, kBeats> be{};
        for (int beat = 0; beat < kBeats; beat++) {
            be[static_cast<size_t>(beat)] = rng();
        }
        REQUIRE(b.issue_write(0x0002'0000u + i * kLineBytes, make_line(i), be));
    }
    b.wait_quiesce();
    REQUIRE(b.wr_completes == 10u);
    b.check_written_bytes();

    // Read one of the written lines back: written bytes over the pattern.
    b.issue_read(0x0002'0000u);
    for (int guard = 0; guard < 2000 && !b.issue_order.empty(); guard++) {
        b.slow_cycle();
    }
    REQUIRE(b.issue_order.empty());
    b.wait_quiesce();
}

TEST_CASE("avl_axi3_bridge: the A-I1 hold refuses a same-line read until "
          "BRESP, and passes a different-line read") {
    Axi3Config cfg;
    cfg.b_latency = 2;
    Bench b(cfg);

    const uint32_t line_x = 0x0004'0000u;
    const uint32_t line_y = 0x0004'0800u;

    b.slave.b_stall = true;
    REQUIRE(b.issue_write(line_x, make_line(1), all_bytes()));

    // A different-line read flows past the parked write (A-I3's legality:
    // cross-line reordering is not promised, so nothing holds it).
    b.issue_read(line_y);
    for (int guard = 0; guard < 4000 && !b.issue_order.empty(); guard++) {
        b.slow_cycle();
    }
    REQUIRE(b.issue_order.empty());

    // The same-line read is refused while the write is un-BRESP'd. Hold the
    // command (the Avalon master rule) and count refused cycles.
    b.dut.avl_read = 1;
    b.dut.avl_write = 0;
    b.dut.avl_address = line_x;
    b.dut.avl_burstcount = kBeats;
    int refused = 0;
    for (int i = 0; i < 60; i++) {
        b.slow_cycle();
        REQUIRE_FALSE(b.avl_accepted);
        refused++;
    }
    REQUIRE(refused == 60);

    // Release the BRESP; the held read must now be accepted and observe the
    // written bytes (the slave's A-I1 monitor also ran throughout).
    b.slave.b_stall = false;
    bool taken = false;
    for (int guard = 0; guard < 4000; guard++) {
        b.slow_cycle();
        if (b.avl_accepted) {
            taken = true;
            break;
        }
    }
    REQUIRE(taken);
    PendingRead pr;
    pr.addr = line_x;
    pr.want = b.expected_line(line_x);
    b.issue_order.push_back(pr);
    b.reads_open[line_x]++;
    b.dut.avl_read = 0;

    for (int guard = 0; guard < 4000 && !b.issue_order.empty(); guard++) {
        b.slow_cycle();
    }
    REQUIRE(b.issue_order.empty());
    b.wait_quiesce();
    REQUIRE(b.wr_completes == 1u);
}

TEST_CASE("avl_axi3_bridge: the write-admission gate binds at "
          "MAX_OUTSTANDING_WR") {
    Axi3Config cfg;
    Bench b(cfg);

    b.slave.b_stall = true;
    for (uint32_t i = 0; i < kMaxOutstandingWr; i++) {
        REQUIRE(b.issue_write(0x0005'0000u + i * kLineBytes, make_line(i),
                              all_bytes()));
    }
    // Burst MAX+1's first beat must be refused while every BRESP is parked.
    REQUIRE_FALSE(b.issue_write(0x0006'0000u, make_line(99), all_bytes(), 80));
    REQUIRE(b.dut.idle == 0);

    b.slave.b_stall = false;
    REQUIRE(b.issue_write(0x0006'0000u, make_line(99), all_bytes()));
    b.wait_quiesce();
    REQUIRE(b.wr_completes == static_cast<uint64_t>(kMaxOutstandingWr) + 1u);
    b.check_written_bytes();
}

TEST_CASE("avl_axi3_bridge: a SLVERR latches the sticky error observable") {
    Axi3Config cfg;
    Bench b(cfg);

    REQUIRE(b.dut.axi_err_q == 0);
    b.slave.inject_slverr_next_b = true;
    REQUIRE(b.issue_write(0x0007'0000u, make_line(3), all_bytes()));
    b.wait_quiesce();
    for (int i = 0; i < 20 && b.dut.axi_err_q == 0; i++) b.slow_cycle();
    REQUIRE(b.dut.axi_err_q == 1);
}

TEST_CASE("avl_axi3_bridge: mixed storm under jitter, skew and gaps") {
    Axi3Config cfg;
    cfg.seed = 0xC3u;
    cfg.ready_pct = 25;
    cfg.rd_latency = 2;
    cfg.rd_gap_pct = 25;
    cfg.b_latency = 3;
    Bench b(cfg);

    std::mt19937 rng(0xDEADu);
    const uint32_t base = 0x0100'0000u;
    for (int op = 0; op < 120; op++) {
        const uint32_t line = base + (rng() % 8u) * kLineBytes;
        // Never write a line with a read outstanding (see the header: the
        // bridge does not order a write behind a prior read, and the SM
        // cannot produce that race).
        const bool write_ok = b.reads_open.find(line) == b.reads_open.end();
        if ((rng() % 2u) == 0u && write_ok) {
            std::array<uint32_t, kBeats> be{};
            for (int beat = 0; beat < kBeats; beat++) {
                be[static_cast<size_t>(beat)] = rng();
            }
            REQUIRE(b.issue_write(line, make_line(rng()), be));
        } else {
            b.issue_read(line);
        }
    }
    for (int guard = 0; guard < 40000 && !b.issue_order.empty(); guard++) {
        b.slow_cycle();
    }
    REQUIRE(b.issue_order.empty());
    b.wait_quiesce();
    REQUIRE(b.wr_completes == b.writes_issued);
    b.check_written_bytes();
    REQUIRE(b.dut.axi_err_q == 0);
}
