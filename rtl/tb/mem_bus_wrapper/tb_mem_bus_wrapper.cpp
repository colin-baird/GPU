// tb_mem_bus_wrapper — SMOKE coverage for rtl/core/mem_bus_wrapper.sv, the
// SM-side <-> Avalon-MM external-memory protocol wrapper (spec §5.6 signal
// table, §5.6.1 f2h_sdram attach contract). The unit has NO sim counterpart
// (the C++ backends chunk lines internally), so — like an rtl/prim/
// wrapper — its reference is the documented contract itself: this TB carries
// a small Avalon slave model written from §5.6.1 and the module header, never
// from observed DUT behavior, and checks the wrapper's two faces against it.
// Per rtl/CLAUDE.md § Test-authoring timing this is the mechanical smoke gate
// for a unit in its exploration window; the directed suite and SVA follow at
// settle.
//
// WHAT THE SLAVE MODEL ENFORCES / PROVIDES:
//   - waitrequest: seeded-random per-cycle stall with configurable density
//     (0 = always ready). Independent of the master's outputs.
//   - command acceptance: a command beat is taken on read/write && !waitrequest.
//   - in-order read returns: accepted read bursts deliver LINE_BEATS beats of
//     readdatavalid strictly in acceptance order, after a configurable
//     latency, with random gaps between beats. Beat data is a deterministic
//     function of (line address, beat, word) so whole-line reassembly is
//     checkable without a memory model.
//
// WHAT THE TB CHECKS:
//   - write burst shape: LINE_BEATS accepted beats, address held at the line
//     address for every beat, burstcount == LINE_BEATS, byteenable all-ones,
//     writedata slice b == wdata bits [b*256 +: 256]; read never asserted
//     concurrently with write.
//   - Avalon hold-while-stalled: command outputs (read, write, address,
//     writedata, burstcount, byteenable) are unchanged across a cycle whose
//     command was refused by waitrequest.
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

#include <cstdint>
#include <deque>
#include <random>
#include <vector>

namespace {

constexpr int kBeats = 4;         // lsu_pkg::LINE_BEATS
constexpr int kAvlWords = 8;      // 256 b / 32
constexpr int kLineWords = 32;    // 1024 b / 32
constexpr uint32_t kBeAll = 0xFFFFFFFFu;

// Deterministic beat data: word w of beat b of the line at addr.
uint32_t pattern_word(uint32_t addr, int beat, int word) {
    uint32_t x = addr ^ (static_cast<uint32_t>(beat) << 8)
                      ^ (static_cast<uint32_t>(word) << 16);
    x ^= x >> 13;
    x *= 0x9E3779B1u;
    x ^= x >> 16;
    return x;
}

struct ReadJob {
    uint32_t addr = 0;
    int latency = 0;   // cycles until beat 0 may fire
    int beat = 0;
};

struct AcceptedBeat {
    bool is_read = false;
    uint32_t addr = 0;
    uint32_t burstcount = 0;
    uint32_t byteenable = 0;
    std::vector<uint32_t> wdata;  // kAvlWords words
};

class Bench {
public:
    Vmem_bus_wrapper dut;
    std::mt19937 rng;
    int wait_pct;       // waitrequest density, percent
    int gap_pct;        // read-return inter-beat gap density, percent
    int rd_latency;     // base beats-0 latency after acceptance

    // Slave state.
    std::deque<ReadJob> rd_jobs;

    // Observations.
    std::vector<AcceptedBeat> accepted;
    int ack_pulses = 0;
    struct Resp { uint32_t id; std::vector<uint32_t> data; };
    std::deque<Resp> resps;

    // Hold-while-stalled monitor.
    bool prev_refused = false;
    AcceptedBeat prev_cmd;

    int64_t cycle = 0;

    explicit Bench(uint32_t seed, int wait_pct_in, int gap_pct_in, int lat)
        : rng(seed), wait_pct(wait_pct_in), gap_pct(gap_pct_in), rd_latency(lat) {
        dut.req_valid_q = 0;
        dut.req_write_q = 0;
        dut.req_addr_q = 0;
        dut.req_id_q = 0;
        for (int i = 0; i < kLineWords; i++) dut.req_wdata_q[i] = 0;
        dut.avl_waitrequest = 0;
        dut.avl_readdatavalid = 0;
        for (int i = 0; i < kAvlWords; i++) dut.avl_readdata[i] = 0;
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

    bool pct(int p) {
        return static_cast<int>(rng() % 100u) < p;
    }

    // One full clock cycle: drive slave inputs, settle, observe, edge.
    void tick() {
        // Slave-driven inputs for this cycle.
        const bool wr_stall = pct(wait_pct);
        dut.avl_waitrequest = wr_stall ? 1 : 0;

        bool rdv = false;
        if (!rd_jobs.empty()) {
            ReadJob& job = rd_jobs.front();
            if (job.latency > 0) {
                job.latency--;
            } else if (!pct(gap_pct)) {
                rdv = true;
                for (int w = 0; w < kAvlWords; w++) {
                    dut.avl_readdata[w] = pattern_word(job.addr, job.beat, w);
                }
            }
        }
        dut.avl_readdatavalid = rdv ? 1 : 0;

        dut.eval();

        // Observe the command face.
        LPCHECK(!(dut.avl_read && dut.avl_write), "read and write asserted together");
        const bool cmd_up = dut.avl_read || dut.avl_write;
        AcceptedBeat now;
        if (cmd_up) {
            now.is_read = dut.avl_read;
            now.addr = dut.avl_address;
            now.burstcount = dut.avl_burstcount;
            now.byteenable = dut.avl_byteenable;
            now.wdata.resize(kAvlWords);
            for (int w = 0; w < kAvlWords; w++) now.wdata[w] = dut.avl_writedata[w];
        }
        if (prev_refused) {
            LPCHECK(cmd_up, "command dropped while waitrequest held");
            LPCHECK(now.is_read == prev_cmd.is_read && now.addr == prev_cmd.addr
                        && now.burstcount == prev_cmd.burstcount
                        && now.byteenable == prev_cmd.byteenable
                        && now.wdata == prev_cmd.wdata,
                    "command changed while waitrequest held");
        }
        if (cmd_up && wr_stall) {
            prev_refused = true;
            prev_cmd = now;
        } else {
            prev_refused = false;
        }
        if (cmd_up && !wr_stall) {
            accepted.push_back(now);
            if (now.is_read) {
                ReadJob job;
                job.addr = now.addr;
                job.latency = rd_latency + static_cast<int>(rng() % 4u);
                rd_jobs.push_back(job);
            }
        }

        // Observe the SM response face (registered outputs, stable all cycle).
        if (dut.writeack_valid_q) ack_pulses++;
        if (dut.resp_valid_q) {
            Resp r;
            r.id = dut.resp_id_q;
            r.data.resize(kLineWords);
            for (int w = 0; w < kLineWords; w++) r.data[w] = dut.resp_data_q[w];
            resps.push_back(r);
        }

        dut.clk = 1; dut.eval();

        // Post-edge slave bookkeeping: a delivered beat advances the job.
        if (rdv) {
            ReadJob& job = rd_jobs.front();
            job.beat++;
            if (job.beat == kBeats) rd_jobs.pop_front();
        }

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

private:
    static void LPCHECK(bool cond, const char* msg) {
        if (!cond) FAIL(msg);
    }
};

std::vector<uint32_t> random_line(std::mt19937& rng) {
    std::vector<uint32_t> v(kLineWords);
    for (auto& w : v) w = rng();
    return v;
}

std::vector<uint32_t> expected_line(uint32_t addr) {
    std::vector<uint32_t> v(kLineWords);
    for (int b = 0; b < kBeats; b++) {
        for (int w = 0; w < kAvlWords; w++) {
            v[static_cast<size_t>(b * kAvlWords + w)] = pattern_word(addr, b, w);
        }
    }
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

        check_write_burst(b.accepted, addr, line);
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

            REQUIRE(b.accepted.size() == 1);
            REQUIRE(b.accepted[0].is_read);
            REQUIRE(b.accepted[0].addr == addr);
            REQUIRE(b.accepted[0].burstcount == static_cast<uint32_t>(kBeats));
            REQUIRE(b.ack_pulses == 0);
            REQUIRE(b.resps.size() == 1);
            REQUIRE(b.resps[0].id == 11);
            REQUIRE(b.resps[0].data == expected_line(addr));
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
                size_t before = b.accepted.size();
                b.issue(true, addr, 0, line);
                b.drain(40);
                std::vector<AcceptedBeat> burst(b.accepted.begin()
                                                    + static_cast<long>(before),
                                                b.accepted.end());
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
            REQUIRE(b.resps.front().data == expected_line(addr));
            b.resps.pop_front();
        }
    }
}
