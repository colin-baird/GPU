// tb_mem_port_link — directed coverage for rtl/core/mem_port_link.sv, the
// per-SM pipelined Avalon-MM link at soc_top's port seam (spec §6.8, both
// faces §5.6.1).
//
// The unit has NO sim counterpart, so — like the splitter beside it — its
// reference is its own documented contract: the latency and headroom claims
// in the module header, the drain-fold rule, and the shared Avalon slave
// model in tb/mem_common/, written from §5.6.1 and never from observed DUT
// behavior. Nothing here is read off the DUT.
//
// THE BENCH IS BOTH SIDES. Upstream it plays `mem_bus_wrapper`'s master
// exactly: one command at a time, held unchanged until `up_waitrequest`
// clears, a write burst as LINE_BEATS beats over a held address with
// per-beat data and enables, the next beat presented on the cycle after the
// previous one's acceptance. Downstream it serves ONE `AvalonSlave` — STORM
// mode for the conservation and drain scenarios (random stalls, gapped
// returns), FIXED mode for the cycle-exact latency claims, and a stall that
// never clears for the headroom bound.
//
// WHAT IT CHECKS (each a claim of the module header; the header's two-reset
// ordering is soc_top's composition claim and is NOT checked here -- the
// bench ties near_rst_n to rst_n):
//   - conservation and order: every accepted upstream command reaches the
//     slave in the same order with the same address, burst shape, data and
//     enables, and every enabled byte of every write lands in the reference
//     memory at the address the burst named;
//   - forward latency: SM-accept -> splitter-presented is STAGES + 3 cycles
//     (the far end's presentation register is the last stage);
//   - response latency: splitter-presented -> SM is STAGES + 1 cycles;
//   - the headroom bound: against a stall that never clears the SM is stopped
//     after EXACTLY STOP_AT + 2 * STAGES + 1 + 2 accepted beats -- the FIFO's
//     bound plus the two entries the far end's presentation register and
//     skid pop out of it before the stall is seen -- and every one of them is
//     delivered once the stall clears (an overflow would drop or duplicate a
//     beat, which the conservation check would catch);
//   - `idle`: low exactly while a command or a response beat is inside the
//     link (the forward window after an acceptance, the response window
//     around a return) and high in between — a read outstanding at the
//     splitter is the splitter's ticket, not this link's — high after
//     quiesce, high out of reset;
//   - the Avalon hold rule on the downstream face (the slave model's own
//     monitor).
#include "catch.hpp"
#include "Vmem_port_link.h"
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
using rtl_tb::FixedLatencyMode;
using rtl_tb::kAvlWords;
using rtl_tb::kBeats;
using rtl_tb::kBeatBytes;
using rtl_tb::kLineWords;
using rtl_tb::pattern_word;

constexpr uint32_t kStages = 2;      // the DUT's default STAGES
constexpr uint32_t kFifoDepth = 16;  // the DUT's default FIFO_DEPTH
constexpr uint32_t kStopAt = 10;     // the DUT's default STOP_AT
// The module header's bound: accepted beats before the stall reaches the SM.
constexpr uint32_t kHeadroomBound = kStopAt + 2u * kStages + 1u;
// Beats the SM gets accepted against a stall that never clears: the FIFO's
// bound plus the presentation register and the skid downstream of it.
constexpr uint32_t kStoppedBeats = kHeadroomBound + 2u;
static_assert(kHeadroomBound < kFifoDepth,
              "the default parameters must leave the FIFO one short of full");

// The scalar Avalon face AvalonSlave binds: the link's downstream master.
struct DnView {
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

// What the master presented upstream, in acceptance order: the golden for
// the downstream stream.
struct UpBeat {
    bool is_read = false;
    uint32_t addr = 0;
    uint32_t burstcount = 0;
    uint32_t byteenable = 0;
    std::vector<uint32_t> wdata;
};

struct WriteRec {
    uint32_t addr = 0;
    std::vector<uint32_t> line;  // kLineWords words
    std::vector<uint32_t> be;    // kBeats masks
};

class Bench {
public:
    Vmem_port_link dut;
    DnView view;
    std::unique_ptr<AvalonSlave<DnView>> slave;

    // Order goldens.
    std::deque<UpBeat> sent;            // accepted upstream, not yet seen downstream
    std::deque<uint32_t> issue_order;   // accepted reads, for the response stream
    uint32_t exp_beat = 0;
    uint64_t presented_beats = 0;
    uint64_t up_cmds_accepted = 0;
    uint64_t dn_cmds_accepted = 0;
    std::map<uint32_t, uint8_t> seen_mem;
    std::map<uint32_t, uint8_t> want_mem;

    // Cycle bookkeeping for the latency claims.
    int64_t cycle = 0;
    int64_t last_up_accept_cycle = -1;
    int64_t last_dn_present_cycle = -1;   // first cycle the command showed downstream
    int64_t last_dn_resp_cycle = -1;      // slave asserted readdatavalid (beat 0)
    int64_t last_up_resp_cycle = -1;      // link presented beat 0 upstream
    bool dn_cmd_pending_first = false;
    bool resp_pending_first = false;

    explicit Bench(bool fixed, int fixed_delay = 3, int wait_pct = 30) {
        if (fixed) {
            slave = std::make_unique<AvalonSlave<DnView>>(
                view, FixedLatencyMode{fixed_delay});
        } else {
            slave = std::make_unique<AvalonSlave<DnView>>(
                view, 0xC0FFEEu, wait_pct, 15, 3);
        }
        dut.up_read = 0;
        dut.up_write = 0;
        dut.up_address = 0;
        dut.up_burstcount = kBeats;
        dut.up_byteenable = 0;
        for (int w = 0; w < kAvlWords; w++) dut.up_writedata[w] = 0;
        slave->quiesce_inputs();
        push_inputs();
        // One reset for both dies here: the two-reset ordering is soc_top's
        // composition claim, argued in the module header, not a unit claim.
        dut.rst_n = 0;
        dut.near_rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < 4; i++) {
            dut.clk = 1; dut.eval();
            dut.clk = 0; dut.eval();
        }
        dut.rst_n = 1;
        dut.near_rst_n = 1;
        dut.eval();
        pull_outputs();
    }

    void pull_outputs() {
        view.avl_read = dut.dn_read;
        view.avl_write = dut.dn_write;
        view.avl_address = dut.dn_address;
        view.avl_burstcount = dut.dn_burstcount;
        view.avl_byteenable = dut.dn_byteenable;
        for (int w = 0; w < kAvlWords; w++) view.avl_writedata[w] = dut.dn_writedata[w];
    }
    void push_inputs() {
        dut.dn_waitrequest = view.avl_waitrequest;
        dut.dn_readdatavalid = view.avl_readdatavalid;
        for (int w = 0; w < kAvlWords; w++) dut.dn_readdata[w] = view.avl_readdata[w];
    }

    bool up_accepted = false;
    void tick() {
        slave->drive();
        push_inputs();
        dut.eval();
        pull_outputs();
        const bool cmd_up = dut.up_read || dut.up_write;
        up_accepted = cmd_up && !dut.up_waitrequest;
        if (up_accepted) last_up_accept_cycle = cycle;
        if ((dut.dn_read || dut.dn_write) && dn_cmd_pending_first) {
            last_dn_present_cycle = cycle;
            dn_cmd_pending_first = false;
        }
        if (view.avl_readdatavalid && resp_pending_first) {
            last_dn_resp_cycle = cycle;
            resp_pending_first = false;
        }
        check_response();
        slave->observe();
        if (!slave->error.empty()) FAIL("downstream: " + slave->error);
        harvest();
        dut.clk = 1; dut.eval();
        slave->post_edge();
        dut.clk = 0; dut.eval();
        pull_outputs();
        cycle++;
    }

    // The upstream response stream against the accepted-read golden.
    void check_response() {
        if (!dut.up_readdatavalid) return;
        REQUIRE_FALSE(issue_order.empty());
        const uint32_t addr = issue_order.front();
        if (exp_beat == 0 && last_up_resp_cycle < 0) last_up_resp_cycle = cycle;
        for (int w = 0; w < kAvlWords; w++) {
            const uint32_t want = pattern_word(addr, static_cast<int>(exp_beat), w);
            REQUIRE(dut.up_readdata[w] == want);
        }
        presented_beats++;
        exp_beat++;
        if (exp_beat == static_cast<uint32_t>(kBeats)) {
            exp_beat = 0;
            issue_order.pop_front();
        }
    }

    // Downstream census: the accepted stream against the upstream golden,
    // beat by beat and byte by byte.
    uint32_t wr_beat = 0;
    void harvest() {
        for (const AcceptedBeat& beat : slave->accepted) {
            REQUIRE_FALSE(sent.empty());
            const UpBeat& want = sent.front();
            REQUIRE(beat.is_read == want.is_read);
            REQUIRE(beat.addr == want.addr);
            REQUIRE(beat.burstcount == want.burstcount);
            if (!beat.is_read) {
                REQUIRE(beat.byteenable == want.byteenable);
                for (int w = 0; w < kAvlWords; w++) {
                    REQUIRE(beat.wdata[static_cast<size_t>(w)] ==
                            want.wdata[static_cast<size_t>(w)]);
                }
                const uint32_t base = beat.addr + wr_beat * kBeatBytes;
                for (uint32_t b = 0; b < kBeatBytes; b++) {
                    if (((beat.byteenable >> b) & 1u) == 0u) continue;
                    const uint32_t word = beat.wdata[b / 4];
                    seen_mem[base + b] = static_cast<uint8_t>(word >> (8u * (b % 4u)));
                }
                wr_beat = (wr_beat + 1u) % static_cast<uint32_t>(kBeats);
            }
            sent.pop_front();
            dn_cmds_accepted++;
        }
        slave->accepted.clear();
    }

    void note_accepted_read(uint32_t addr) {
        UpBeat b;
        b.is_read = true;
        b.addr = addr;
        b.burstcount = kBeats;
        sent.push_back(b);
        issue_order.push_back(addr);
        up_cmds_accepted++;
    }
    void note_accepted_write(const WriteRec& rec, int beat) {
        UpBeat b;
        b.is_read = false;
        b.addr = rec.addr;
        b.burstcount = kBeats;
        b.byteenable = rec.be[static_cast<size_t>(beat)];
        b.wdata.assign(rec.line.begin() + beat * kAvlWords,
                       rec.line.begin() + (beat + 1) * kAvlWords);
        sent.push_back(b);
        up_cmds_accepted++;
        const uint32_t base = rec.addr + static_cast<uint32_t>(beat) * kBeatBytes;
        for (uint32_t byte = 0; byte < kBeatBytes; byte++) {
            if (((b.byteenable >> byte) & 1u) == 0u) continue;
            const uint32_t word = rec.line[static_cast<size_t>(beat * kAvlWords) + byte / 4];
            want_mem[base + byte] = static_cast<uint8_t>(word >> (8u * (byte % 4u)));
        }
    }

    static constexpr std::size_t kMaxReadIds = 20;  // lsu_pkg::MAX_READ_IDS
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
        for (int guard = 0; guard < 4000; guard++) {
            tick();
            if (up_accepted) {
                note_accepted_read(addr);
                dut.up_read = 0;
                return;
            }
        }
        FAIL("read command never accepted");
    }
    void present_beat(const WriteRec& rec, int beat) {
        for (int w = 0; w < kAvlWords; w++) {
            dut.up_writedata[w] = rec.line[static_cast<size_t>(beat * kAvlWords + w)];
        }
        dut.up_byteenable = rec.be[static_cast<size_t>(beat)];
    }
    // Returns the number of beats accepted; stops early when `stop_after`
    // consecutive stalled cycles are seen (the headroom scenario), leaving
    // the burst held mid-way exactly as the real master would.
    int issue_write(const WriteRec& rec, int start_beat = 0, int stop_after = -1) {
        dut.up_read = 0;
        dut.up_write = 1;
        dut.up_address = rec.addr;
        dut.up_burstcount = kBeats;
        int beat = start_beat;
        int stalled = 0;
        present_beat(rec, beat);
        for (int guard = 0; guard < 8000; guard++) {
            tick();
            if (!up_accepted) {
                if (stop_after >= 0 && ++stalled >= stop_after) return beat - start_beat;
                continue;
            }
            stalled = 0;
            note_accepted_write(rec, beat);
            beat++;
            if (beat == kBeats) {
                dut.up_write = 0;
                return beat - start_beat;
            }
            present_beat(rec, beat);
        }
        FAIL("write burst never completed");
        return 0;
    }

    void quiesce(int max_cycles) {
        for (int i = 0; i < max_cycles; i++) {
            if (dut.idle && issue_order.empty() && sent.empty()) return;
            tick();
        }
        FAIL("link never went idle");
    }
};

WriteRec make_write(std::mt19937& rng, uint32_t addr) {
    WriteRec rec;
    rec.addr = addr;
    rec.line.resize(kLineWords);
    for (uint32_t& w : rec.line) w = rng();
    rec.be.resize(kBeats);
    for (int b = 0; b < kBeats; b++) {
        rec.be[static_cast<size_t>(b)] = (b == 1) ? 0u : rng();
    }
    return rec;
}

uint32_t line_addr(uint32_t index) { return 0x1000u + index * 128u; }

}  // namespace

TEST_CASE("mem_port_link: out of reset the link is idle and presents nothing",
          "[rtl][mem_port_link]") {
    Bench b(false);
    CHECK(b.dut.idle == 1);
    CHECK(b.dut.up_waitrequest == 0);
    CHECK(b.dut.dn_read == 0);
    CHECK(b.dut.dn_write == 0);
    CHECK(b.dut.up_readdatavalid == 0);
}

TEST_CASE("mem_port_link: an interleaved read/write mix under a stalling slave "
          "is delivered downstream in order, complete and byte-exact",
          "[rtl][mem_port_link]") {
    Bench b(false, 3, 35);
    std::mt19937 rng(0x51173Eu);
    uint64_t reads = 0;
    uint64_t writes = 0;
    for (uint32_t i = 0; i < 40; i++) {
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
    CHECK(b.issue_order.empty());
    CHECK(b.exp_beat == 0u);
    CHECK(b.presented_beats == reads * static_cast<uint64_t>(kBeats));
    CHECK(b.dn_cmds_accepted == b.up_cmds_accepted);
    CHECK(b.up_cmds_accepted == reads + writes * static_cast<uint64_t>(kBeats));
    CHECK(b.seen_mem == b.want_mem);
    CHECK(b.dut.idle == 1);
}

TEST_CASE("mem_port_link: forward latency is STAGES + 3 and response latency "
          "is STAGES + 1, cycle-exact against a fixed-latency slave",
          "[rtl][mem_port_link]") {
    constexpr int kDelay = 5;
    Bench b(true, kDelay);
    b.dn_cmd_pending_first = true;
    b.resp_pending_first = true;
    b.issue_read(line_addr(3));
    const int64_t t_accept = b.last_up_accept_cycle;
    REQUIRE(t_accept >= 0);
    b.quiesce(2000);
    // SM-accept -> splitter-presented.
    REQUIRE(b.last_dn_present_cycle >= 0);
    CHECK(b.last_dn_present_cycle - t_accept == static_cast<int64_t>(kStages) + 3);
    // The FIXED slave answers `kDelay` after the downstream acceptance, which
    // is the presentation cycle (no waitrequest in this mode).
    REQUIRE(b.last_dn_resp_cycle >= 0);
    CHECK(b.last_dn_resp_cycle - b.last_dn_present_cycle == kDelay);
    // splitter-presented -> SM.
    REQUIRE(b.last_up_resp_cycle >= 0);
    CHECK(b.last_up_resp_cycle - b.last_dn_resp_cycle == static_cast<int64_t>(kStages) + 1);
    CHECK(b.presented_beats == static_cast<uint64_t>(kBeats));
}

TEST_CASE("mem_port_link: a never-stalling slave streams one beat per cycle "
          "through the link",
          "[rtl][mem_port_link]") {
    Bench b(true, 2);
    std::mt19937 rng(0xBEEFu);
    // Four bursts back to back: 16 beats. The link must not insert a bubble
    // between beats or between bursts.
    const int64_t t0 = b.cycle;
    for (uint32_t i = 0; i < 4; i++) b.issue_write(make_write(rng, line_addr(i)));
    const int64_t t_last = b.last_up_accept_cycle;
    CHECK(t_last - t0 == 16 - 1);
    b.quiesce(2000);
    CHECK(b.dn_cmds_accepted == 16u);
    CHECK(b.seen_mem == b.want_mem);
}

TEST_CASE("mem_port_link: against a stall that never clears the SM is stopped "
          "after exactly STOP_AT + 2*STAGES + 1 + 2 beats, all delivered once it clears",
          "[rtl][mem_port_link]") {
    Bench b(false, 3, 100);  // STORM at 100 %: waitrequest every cycle
    std::mt19937 rng(0x5EEDu);
    std::vector<WriteRec> recs;
    for (uint32_t i = 0; i < 5; i++) recs.push_back(make_write(rng, line_addr(i)));
    // Stream bursts until the stale stop reaches the master: the count of
    // accepted beats at that point is the FIFO's bound plus the two entries
    // the presentation register and the skid took out of it, exactly.
    uint32_t accepted = 0;
    size_t r = 0;
    int held_beat = 0;
    for (; r < recs.size(); r++) {
        const int got = b.issue_write(recs[r], 0, 32);
        accepted += static_cast<uint32_t>(got);
        if (got < kBeats) { held_beat = got; break; }
    }
    REQUIRE(r < recs.size());
    CHECK(accepted == kStoppedBeats);
    CHECK(b.dn_cmds_accepted == 0u);
    CHECK(b.dut.up_waitrequest == 1);
    CHECK(b.dut.idle == 0);
    // Release the slave and finish the held burst plus the rest; every beat
    // accepted under the stale stop must come out once, in order.
    b.slave->wait_pct = 20;
    b.issue_write(recs[r], held_beat);
    for (r++; r < recs.size(); r++) b.issue_write(recs[r]);
    b.quiesce(20000);
    CHECK(b.dn_cmds_accepted == b.up_cmds_accepted);
    CHECK(b.up_cmds_accepted == recs.size() * static_cast<uint64_t>(kBeats));
    CHECK(b.seen_mem == b.want_mem);
    CHECK(b.dut.idle == 1);
}

TEST_CASE("mem_port_link: idle is low exactly while a command or a response "
          "beat is inside the link, and nowhere else",
          "[rtl][mem_port_link]") {
    constexpr int kDelay = 4;
    Bench b(true, kDelay);
    b.issue_read(line_addr(7));
    // The acceptance edge is the capture edge: no gap.
    CHECK(b.dut.idle == 0);
    // Forward window: rank 0, rank 1, the far capture, the FIFO head, the
    // presentation register — until the slave takes the command. STAGES + 3
    // cycles.
    int low = 0;
    for (int guard = 0; guard < 200 && !b.dut.idle; guard++) { b.tick(); low++; }
    CHECK(low == static_cast<int>(kStages + 3));
    // Between the splitter's acceptance and its response nothing is inside
    // the link: the outstanding read is the splitter's ticket (and the SM's
    // MSHR), not this link's, so idle is HIGH for the slave's delay.
    int high = 0;
    for (int guard = 0; guard < 200 && b.dut.idle; guard++) { b.tick(); high++; }
    CHECK(high == kDelay);
    // Response window: the far capture then STAGES ranks for beat 0, and the
    // remaining beats stream behind it. STAGES + 1 + (LINE_BEATS - 1) cycles.
    low = 0;
    for (int guard = 0; guard < 200 && !b.dut.idle; guard++) { b.tick(); low++; }
    CHECK(low == static_cast<int>(kStages + 1 + (kBeats - 1)));
    CHECK(b.dut.idle == 1);
    CHECK(b.presented_beats == static_cast<uint64_t>(kBeats));
    CHECK(b.issue_order.empty());
}
