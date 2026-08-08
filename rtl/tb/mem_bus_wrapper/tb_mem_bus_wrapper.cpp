// tb_mem_bus_wrapper — SMOKE coverage for rtl/core/mem_bus_wrapper.sv, the
// SM-side <-> Avalon-MM external-memory protocol wrapper (spec §5.6 signal
// table, §5.6.1 f2h_sdram attach contract). The unit has NO sim counterpart
// (the C++ backends chunk lines internally), so — like an rtl/prim/
// wrapper — its reference is the documented contract itself: the shared Avalon
// slave model in tb/mem_common/ is written from §5.6.1 and the module header,
// never from observed DUT behavior, and this TB checks the wrapper's two faces
// against it. This is the streams-level sweep; the cycle-relation claims and
// the bound SVA live in the directed suite beside it
// (tb_mem_bus_wrapper_directed.cpp).
//
// THE TB IS THE WRITE PRODUCER. The wrapper does not capture a write payload:
// it plays a MASKED whole-line burst of LINE_BEATS beats sourced ONE BEAT AT A
// TIME off the producer's registers, advancing on the combinational-backward
// `wr_beat_taken`. So the bench holds the burst and steps its beat pointer on
// that wire, which is exactly the head-hold contract `lsu_mem_if` implements
// above it.
//
// WHAT THE TB CHECKS (the slave model's own obligations — waitrequest storms,
// in-order returns, read/write exclusion and hold-while-stalled — are in
// tb/mem_common/avalon_slave.h):
//   - write burst shape: LINE_BEATS accepted beats, address held at the line
//     address for every beat, burstcount == LINE_BEATS, writedata slice b ==
//     the beat the producer was presenting, and PER-BEAT byteenable equal to
//     that beat's own mask — including an all-zero mask, which §5.6.1's attach
//     takes as a legal fully-masked beat.
//   - writes are POSTED: no completion of any kind is synthesized for them.
//   - read returns: one resp_beat_valid_q pulse PER BEAT, four per line, beat
//     indices ascending 0..LINE_BEATS-1, the id constant across a line's beats,
//     and each beat's data equal to the slave pattern for that quarter. Lines
//     arrive in issue order (the §5.6.1 in-order contract carried through).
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

// One staged write: the line as LINE_BEATS beats, each with its own enables.
struct WriteRec {
    uint32_t addr = 0;
    std::vector<uint32_t> line;         // kLineWords words
    std::vector<uint32_t> be;           // kBeats masks
};

class Bench {
public:
    Vmem_bus_wrapper dut;
    AvalonSlave<Vmem_bus_wrapper> slave;
    std::mt19937 rng;

    // Observations of the SM face: one entry per PRESENTED response beat.
    struct RespBeat {
        uint32_t id = 0;
        uint32_t idx = 0;
        std::vector<uint32_t> data;
    };
    std::deque<RespBeat> resp_beats;

    // `wr_beat_taken` as it stood on the cycle tick() just ran. It is
    // COMBINATIONAL off `avl_waitrequest`, so it is only meaningful after the
    // slave has driven this cycle's inputs — sampling it before tick() would
    // read the previous cycle's stall.
    bool beat_taken = false;

    int64_t cycle = 0;

    explicit Bench(uint32_t seed, int wait_pct, int gap_pct, int lat)
        : slave(dut, seed, wait_pct, gap_pct, lat), rng(seed ^ 0x5A5Au) {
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
        beat_taken = dut.wr_beat_taken != 0;
        slave.observe();
        if (!slave.error.empty()) FAIL(slave.error);

        // The SM response face (registered outputs, stable all cycle). ONE
        // BEAT per presentation — never a line.
        if (dut.resp_beat_valid_q) {
            RespBeat beat;
            beat.id = dut.resp_id_q;
            beat.idx = dut.resp_beat_idx_q;
            beat.data.resize(kAvlWords);
            for (int w = 0; w < kAvlWords; w++) beat.data[w] = dut.resp_data_q[w];
            resp_beats.push_back(beat);
        }

        dut.clk = 1; dut.eval();
        slave.post_edge();
        dut.clk = 0; dut.eval();
        cycle++;
    }

    // Present a READ and hold it until the wrapper takes it. The write-beat
    // registers are left exactly as they were: the client's contract is to hold
    // the presented command unchanged, and the wrapper drives `avl_writedata`
    // off them unconditionally, so moving them under a stalled read would be
    // the Avalon hold violation the slave's monitor watches for.
    void issue_read(uint32_t addr, uint32_t id) {
        dut.req_valid_q = 1;
        dut.req_write_q = 0;
        dut.req_addr_q = addr;
        dut.req_id_q = static_cast<uint8_t>(id);
        for (int guard = 0; guard < 200; guard++) {
            dut.eval();
            const bool taken = !dut.req_stall;
            tick();
            if (taken) {
                dut.req_valid_q = 0;
                return;
            }
        }
        FAIL("read request never accepted");
    }

    // Present a WRITE and play its burst: the request is held from the capture
    // cycle until the final beat is accepted, with the presented beat advancing
    // on `wr_beat_taken` and on nothing else.
    void issue_write(const WriteRec& rec) {
        int beat = 0;
        dut.req_valid_q = 1;
        dut.req_write_q = 1;
        dut.req_addr_q = rec.addr;
        dut.req_id_q = 0;
        present_beat(rec, 0);
        for (int guard = 0; guard < 400; guard++) {
            tick();
            if (beat_taken) {
                beat++;
                if (beat == kBeats) {
                    dut.req_valid_q = 0;
                    return;
                }
                present_beat(rec, beat);
            }
        }
        FAIL("write burst never completed");
    }

    void present_beat(const WriteRec& rec, int beat) {
        for (int w = 0; w < kAvlWords; w++) {
            dut.req_wdata_q[w] =
                rec.line[static_cast<size_t>(beat * kAvlWords + w)];
        }
        dut.req_wbe_q = rec.be[static_cast<size_t>(beat)];
    }

    void drain(int max_cycles) {
        for (int i = 0; i < max_cycles; i++) tick();
    }

    // Run until the request engine idles (the previous command fully accepted
    // on the Avalon face), so a subsequent snapshot of `accepted` cleanly
    // brackets one operation.
    void wait_idle() {
        for (int guard = 0; guard < 400; guard++) {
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

// A masked record: every beat gets its own enable pattern, and one beat is
// left fully masked — the written-around store miss's dominant shape, and the
// §5.6.1 legality the wrapper's header sources explicitly.
WriteRec random_write(std::mt19937& rng, uint32_t addr, bool masked) {
    WriteRec rec;
    rec.addr = addr;
    rec.line = random_line(rng);
    rec.be.resize(static_cast<size_t>(kBeats));
    for (int b = 0; b < kBeats; b++) {
        rec.be[static_cast<size_t>(b)] = masked ? rng() : kBeAll;
    }
    if (masked) rec.be[static_cast<size_t>(kBeats - 1)] = 0u;
    return rec;
}

void check_write_burst(const std::vector<AcceptedBeat>& beats,
                       const WriteRec& rec) {
    REQUIRE(beats.size() == static_cast<size_t>(kBeats));
    for (int b = 0; b < kBeats; b++) {
        const AcceptedBeat& beat = beats[static_cast<size_t>(b)];
        INFO("beat " << b);
        REQUIRE(!beat.is_read);
        REQUIRE(beat.addr == rec.addr);
        REQUIRE(beat.burstcount == static_cast<uint32_t>(kBeats));
        // PER-BEAT enables: beat b carries beat b's own mask, all-zero
        // included, and never a whole-line all-ones default.
        REQUIRE(beat.byteenable == rec.be[static_cast<size_t>(b)]);
        for (int w = 0; w < kAvlWords; w++) {
            REQUIRE(beat.wdata[static_cast<size_t>(w)]
                    == rec.line[static_cast<size_t>(b * kAvlWords + w)]);
        }
    }
}

// One line's worth of presented response beats: LINE_BEATS of them, indices
// ascending from zero, one id throughout, each quarter's own data.
void check_read_line(const std::deque<Bench::RespBeat>& beats, size_t first,
                     uint32_t id, uint32_t addr) {
    REQUIRE(beats.size() >= first + static_cast<size_t>(kBeats));
    for (int b = 0; b < kBeats; b++) {
        const Bench::RespBeat& seen = beats[first + static_cast<size_t>(b)];
        INFO("response beat " << b);
        REQUIRE(seen.id == id);
        REQUIRE(seen.idx == static_cast<uint32_t>(b));
        for (int w = 0; w < kAvlWords; w++) {
            REQUIRE(seen.data[static_cast<size_t>(w)]
                    == rtl_tb::pattern_word(addr, b, w));
        }
    }
}

}  // namespace

TEST_CASE("mem_bus_wrapper: single masked write burst, no completion") {
    for (int wait_pct : {0, 50}) {
        Bench b(0xC0FFEEu + static_cast<uint32_t>(wait_pct), wait_pct, 0, 2);
        const WriteRec rec =
            random_write(b.rng, /*addr=*/0x0003'2680u, /*masked=*/true);

        b.issue_write(rec);
        b.drain(60);

        check_write_burst(b.slave.accepted, rec);
        // Writes are POSTED (§5.6.1): the wrapper synthesizes no response of
        // any kind, so the read-return channel must have stayed silent.
        REQUIRE(b.resp_beats.empty());
    }
}

TEST_CASE("mem_bus_wrapper: single read, per-beat presentation in order") {
    for (int wait_pct : {0, 50}) {
        for (int gap_pct : {0, 40}) {
            Bench b(0xBEEFu ^ static_cast<uint32_t>(wait_pct * 100 + gap_pct),
                    wait_pct, gap_pct, 3);
            const uint32_t addr = 0x0141'0F00u;

            b.issue_read(addr, 11);
            b.drain(80);

            REQUIRE(b.slave.accepted.size() == 1);
            REQUIRE(b.slave.accepted[0].is_read);
            REQUIRE(b.slave.accepted[0].addr == addr);
            REQUIRE(b.slave.accepted[0].burstcount
                    == static_cast<uint32_t>(kBeats));
            // Four presentations, not one: no line is assembled here.
            REQUIRE(b.resp_beats.size() == static_cast<size_t>(kBeats));
            check_read_line(b.resp_beats, 0, 11, addr);
        }
    }
}

TEST_CASE("mem_bus_wrapper: randomized mixed traffic, in-order responses") {
    for (uint32_t seed : {1u, 2u, 3u}) {
        Bench b(seed, /*wait_pct=*/35, /*gap_pct=*/25, /*lat=*/4);
        std::deque<std::pair<uint32_t, uint32_t>> expect_reads;  // (id, addr)

        std::mt19937 op_rng(seed * 7919u);
        uint32_t next_id = 0;
        for (int op = 0; op < 40; op++) {
            const bool is_write = (op_rng() % 100u) < 40u;
            const uint32_t addr = (op_rng() & 0x00FF'FF80u);
            if (is_write) {
                const WriteRec rec =
                    random_write(op_rng, addr, /*masked=*/(op % 3) != 0);
                b.wait_idle();
                size_t before = b.slave.accepted.size();
                b.issue_write(rec);
                b.drain(40);
                std::vector<AcceptedBeat> burst(b.slave.accepted.begin()
                                                    + static_cast<long>(before),
                                                b.slave.accepted.end());
                check_write_burst(burst, rec);
            } else {
                const uint32_t id = next_id;
                next_id = (next_id + 1) % 12;
                expect_reads.emplace_back(id, addr);
                b.issue_read(addr, id);
                // No drain: let reads pile up outstanding behind the slave's
                // latency while further commands issue.
            }
        }
        b.drain(400);

        REQUIRE(b.resp_beats.size()
                == expect_reads.size() * static_cast<size_t>(kBeats));
        size_t at = 0;
        while (!expect_reads.empty()) {
            auto [id, addr] = expect_reads.front();
            expect_reads.pop_front();
            check_read_line(b.resp_beats, at, id, addr);
            at += static_cast<size_t>(kBeats);
        }
    }
}
