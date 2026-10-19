// The F2 HBM fabric's AXI faces (spec §5.6, the *F2 HBM path in the
// simulator* paragraph; §5.6.2's bridge contract), pinned against
// hand-derived AXI-tick schedules:
//   * the handshake tick: a ready returned by `HbmAxiFaces::tick` is the
//     handshake, the command enters the register slice there and reaches
//     the IP one slice plus the switch latency later (the switch alone with
//     no slice), and a command the IP refuses holds the face's ready low;
//   * the return ticks: an R beat or B leaving the IP is driven one slice
//     later, at most one of each per port per tick, R and B independent;
//   * the W-waits rule: a W beat's destination is the oldest handshaken AW
//     whose data is open, else the AW presented beside it; without either it
//     waits — before its AW, and after a burst closed with no new AW;
//   * variable bursts: 1..16-beat reads stream their beats in order at one
//     per tick, a write burst closes on WLAST whatever its AxLEN says, and
//     its BRESP is due the write-response latency after its last chunk;
//     the lateral link's 2 * beats + 2 for a 16-beat non-local write;
//   * the passthrough map: the AXI address is the SM byte address, the
//     configuration bounds its pseudo-channels, and the `rtl_cl` runner
//     refuses another map (registered in tests/rtl_e2e/CMakeLists.txt);
//   * a port reset: burst numbering stays monotonic, so a DRAM completion
//     for a burst issued before the reset never completes one issued after
//     it, and nothing owed before the reset reaches the face after it;
//   * equivalence: the same command stream through the simulator's crossings
//     (`HbmFabric`), through the fabric bound to those crossings directly,
//     and through `HbmAxiFaces` gives one R / B schedule;
//   * the shared AXI3 slave model's external timing (`axi3_slave.h`): it
//     fires R and B exactly when told, and latches an error for a fire with
//     nothing owed, a beat out of step, or a fired beat the master refuses.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/hbm_f2.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/reg.h"

#include "axi3_slave.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace gpu_sim;

namespace {

SimConfig faces_config(const char* model, uint32_t num_sms, uint32_t slice, const char* tag) {
    SimConfig c;
    c.memory_backend = "hbm_f2";
    c.hbm_fabric_model = model;
    c.num_sms = num_sms;
    c.fpga_clock_mhz = 250.0;
    c.dram_clock_mhz = 900.0;
    c.axi_clock_mhz = 450.0;
    c.hbm_slice_map = "passthrough";
    c.hbm_reg_slice_axi = slice;
    c.dramsim3_output_dir = std::string("/tmp/gpu_sim_hbm_axi_faces_") + tag;
    c.validate();
    return c;
}

// A pseudo-channel's base in the 34-bit AXI space plus a line offset.
uint64_t pc_addr(uint32_t pc, uint32_t line) {
    return (uint64_t{pc} << 29) | (uint64_t{line} * 128u);
}

struct RSeen {
    int64_t t = 0;
    uint32_t beat = 0;
    bool last = false;
    bool operator==(const RSeen& o) const { return t == o.t && beat == o.beat && last == o.last; }
};

// What one port's master did and saw, in AXI ticks (or SM cycles, for the
// simulator's own crossings).
struct PortTrace {
    std::vector<int64_t> ar_hs;
    std::vector<int64_t> aw_hs;
    std::vector<int64_t> w_hs;
    std::vector<RSeen> r;
    std::vector<int64_t> b;
};

// One port's scripted master: each command and W beat may be presented from
// its `from` tick on, in order, and stays presented until its handshake.
struct ScriptCmd {
    int64_t from = 0;
    uint64_t addr = 0;
    uint32_t beats = 0;
};
struct ScriptW {
    int64_t from = 0;
    uint64_t addr = 0;  // the burst's address (the direct binding's beat field)
    bool last = false;
};
struct PortScript {
    std::vector<ScriptCmd> ar;
    std::vector<ScriptCmd> aw;
    std::vector<ScriptW> w;
    void read(int64_t from, uint64_t addr, uint32_t beats) { ar.push_back({from, addr, beats}); }
    // An AW from `aw_from`, its `beats` W beats each presentable from `w_from`.
    void write(int64_t aw_from, int64_t w_from, uint64_t addr, uint32_t beats) {
        aw.push_back({aw_from, addr, beats});
        for (uint32_t i = 0; i < beats; ++i) w.push_back({w_from, addr, i + 1 == beats});
    }
};

// HbmAxiFaces driven by scripted masters, one tick per step().
struct FacesBench {
    HbmF2Params params;
    HbmAxiFaces faces;
    std::vector<PortScript> script;
    std::vector<PortTrace> trace;
    std::vector<size_t> iar;
    std::vector<size_t> iaw;
    std::vector<size_t> iw;
    std::vector<HbmAxiFaces::Presented> in;
    std::vector<HbmAxiFaces::Driven> out;
    int64_t k = 0;

    explicit FacesBench(const SimConfig& cfg)
        : params(HbmF2Params::from_config(cfg)),
          faces(params),
          script(params.num_ports),
          trace(params.num_ports),
          iar(params.num_ports, 0),
          iaw(params.num_ports, 0),
          iw(params.num_ports, 0),
          in(params.num_ports) {}

    void step() {
        for (uint32_t i = 0; i < params.num_ports; ++i) {
            const PortScript& s = script[i];
            HbmAxiFaces::Presented& f = in[i];
            f = HbmAxiFaces::Presented{};
            if (iar[i] < s.ar.size() && s.ar[iar[i]].from <= k) {
                f.ar_valid = true;
                f.ar_addr = s.ar[iar[i]].addr;
                f.ar_beats = s.ar[iar[i]].beats;
            }
            if (iaw[i] < s.aw.size() && s.aw[iaw[i]].from <= k) {
                f.aw_valid = true;
                f.aw_addr = s.aw[iaw[i]].addr;
                f.aw_beats = s.aw[iaw[i]].beats;
            }
            if (iw[i] < s.w.size() && s.w[iw[i]].from <= k) {
                f.w_valid = true;
                f.w_last = s.w[iw[i]].last;
            }
        }
        faces.tick(in, out);
        REQUIRE(out.size() == params.num_ports);
        for (uint32_t i = 0; i < params.num_ports; ++i) {
            const HbmAxiFaces::Driven& d = out[i];
            PortTrace& t = trace[i];
            // A ready the master did not ask for would be a handshake on a
            // face with nothing on it.
            CHECK((!d.ar_ready || in[i].ar_valid));
            CHECK((!d.aw_ready || in[i].aw_valid));
            CHECK((!d.w_ready || in[i].w_valid));
            if (d.ar_ready) { t.ar_hs.push_back(k); iar[i]++; }
            if (d.aw_ready) { t.aw_hs.push_back(k); iaw[i]++; }
            if (d.w_ready) { t.w_hs.push_back(k); iw[i]++; }
            if (d.r_valid) t.r.push_back({k, d.r_beat, d.r_last});
            if (d.b_valid) t.b.push_back(k);
        }
        k++;
    }
    void run_to(int64_t end) {
        while (k < end) step();
    }
    uint64_t pc_reads(uint32_t pc) const { return faces.fabric().pc_traffic()[pc].reads; }
    uint64_t pc_writes(uint32_t pc) const { return faces.fabric().pc_traffic()[pc].writes; }
};

std::vector<int64_t> r_ticks(const PortTrace& t) {
    std::vector<int64_t> out;
    for (const RSeen& r : t.r) out.push_back(r.t);
    return out;
}

std::vector<int64_t> run_of(int64_t first, int64_t n, int64_t stride = 1) {
    std::vector<int64_t> out;
    for (int64_t i = 0; i < n; ++i) out.push_back(first + i * stride);
    return out;
}

} // namespace

// ===========================================================================
// The handshake tick and the slice
// ===========================================================================

TEST_CASE("HbmAxiFaces: a ready is the handshake, and the IP takes the AR one slice later",
          "[hbm_f2][axi_faces][timing]") {
    // An AR presented at tick 3 on port 0 of the fixed-latency fabric (its
    // columns done 17 ticks after the IP's acceptance). With the slice the ready
    // comes at 3 (the AR enters the slice), the IP accepts at 4 — the read
    // census moves in tick 4, not 3 — the column is done at 4 + 17 = 21, its
    // beat leaves the IP at 22 and stands at the face one slice later, 23,
    // then one beat per tick. Without the slice the IP takes the face's
    // head itself: accepted in tick 3, the first beat leaves the IP at 21
    // and is driven at 21. A model that took the slice for free, or charged
    // it on only one direction, moves one of these by one tick.
    for (const uint32_t slice : {1u, 0u}) {
        CAPTURE(slice);
        FacesBench b(faces_config("axi_fixed", 1, slice, "hs"));
        b.script[0].read(3, pc_addr(0, 7), 4);
        while (b.k < 40) {
            const int64_t k = b.k;
            b.step();
            // The read census counts the AR at the IP's acceptance.
            const uint64_t want = (k >= 3 + static_cast<int64_t>(slice)) ? 1u : 0u;
            CHECK(b.pc_reads(0) == want);
        }
        CHECK(b.trace[0].ar_hs == std::vector<int64_t>{3});
        const int64_t first = slice == 1 ? 23 : 21;
        CHECK(r_ticks(b.trace[0]) == run_of(first, 4));
        CHECK(b.trace[0].r.back().last);
        for (uint32_t i = 0; i < 4; ++i) CHECK(b.trace[0].r[i].beat == i);
    }
}

#ifdef GPU_SIM_USE_DRAMSIM3
TEST_CASE("HbmAxiFaces: a non-local command reaches the IP after the slice and the switch",
          "[hbm_f2][axi_faces][dramsim3][switch][timing]") {
    // Port 0 sits in switch block 0. An AR to pseudo-channel 4 (one block
    // away: 2 * 1 - 1 = 1 tick) or 16 (four blocks and across the stacks:
    // 2 * 4 - 1 + 9 = 16 ticks), presented at tick 2, is handshaken at 2 and
    // counted at the IP at 2 + slice + switch: 4 / 19 with the slice and
    // 3 / 18 without, and not one tick sooner.
    struct Case { uint32_t pc; uint32_t xbar; };
    for (const uint32_t slice : {1u, 0u}) {
        for (const Case c : {Case{4, 1}, Case{16, 16}}) {
            CAPTURE(slice, c.pc);
            FacesBench b(faces_config("dramsim3", 1, slice, "xbarhs"));
            CHECK(b.faces.fabric().xbar_latency(0, pc_addr(c.pc, 0)) == c.xbar);
            b.script[0].read(2, pc_addr(c.pc, 3), 4);
            const int64_t at_ip = 2 + slice + c.xbar;
            while (b.k < at_ip + 3) {
                const int64_t k = b.k;
                b.step();
                CHECK(b.pc_reads(c.pc) == (k >= at_ip ? 1u : 0u));
            }
            CHECK(b.trace[0].ar_hs == std::vector<int64_t>{2});
        }
    }
}
#endif

TEST_CASE("HbmAxiFaces: an AW the IP refuses holds the face's ready low until it is taken",
          "[hbm_f2][axi_faces][stall][timing]") {
    // Four AWs presented back to back on port 0 with no data. The slice takes
    // one per tick: AW1 handshaken at 0 (at the IP at 1), AW2 at 1 (IP at
    // 2), AW3 at 2 — and the IP, holding two bursts whose data has not
    // arrived, refuses AW3 from tick 3, so the slice stays full and AW4's
    // ready stays low. Burst 1's four W beats, presented from tick 10, are
    // handshaken at 10..13 and land at the IP at 11..14; the burst closes in
    // tick 14 after the IP's AW check, its chunks issue and it leaves, so the
    // IP takes AW3 at 15 and AW4 enters the slice — its handshake — at 15.
    // Burst 1's BRESP is due 14 + 2 (the fixed slave's port-0 latency) and
    // is driven at 17. A face that reported AW4's presentation as a
    // handshake, or a slice that took entries the IP had refused, hands the
    // master readies at ticks 3..14.
    FacesBench b(faces_config("axi_fixed", 1, 1, "awstall"));
    PortScript& s = b.script[0];
    s.aw.push_back({0, pc_addr(0, 1), 4});
    s.aw.push_back({0, pc_addr(0, 2), 4});
    s.aw.push_back({0, pc_addr(0, 3), 4});
    s.aw.push_back({0, pc_addr(0, 4), 4});
    for (uint32_t i = 0; i < 4; ++i) s.w.push_back({10, pc_addr(0, 1), i == 3});
    b.run_to(16);
    CHECK(b.faces.fabric().ip_refusal_ticks() == 12);  // AW3, ticks 3..14
    b.run_to(40);
    CHECK(b.trace[0].aw_hs == (std::vector<int64_t>{0, 1, 2, 15}));
    CHECK(b.trace[0].w_hs == run_of(10, 4));
    CHECK(b.trace[0].b == std::vector<int64_t>{17});
    CHECK(b.pc_writes(0) == 3);  // AW4 is in the slice, not yet at the IP
    // AW4 is refused from 16 on: bursts 2 and 3 hold both slots, no data.
    CHECK(b.faces.fabric().ip_refusal_ticks() == 12 + 24);
}

// ===========================================================================
// The return ticks
// ===========================================================================

TEST_CASE("HbmAxiFaces: R and B are driven one slice after the IP, one of each per tick",
          "[hbm_f2][axi_faces][timing]") {
    // AR, AW and the one W beat of a single-beat write all presented at tick
    // 0 on port 1 (fixed slave latencies: R 17 + 7 = 24, B 2 + 1 = 3). All
    // three are handshaken at 0 and reach the IP at 1: the R beat's column
    // is done at 25, the beat leaves the IP at 26 and is driven at 27; the
    // write's chunk issues at 1, its B leaves the IP at 4 and is driven at
    // 5. A second single-beat write on the same port, presented at 22 so
    // that its B (driven at 22 + 5 = 27) coincides with the R beat, shows
    // the R and B faces carry one each in the same tick, independently.
    // Port 0 sees nothing.
    FacesBench b(faces_config("axi_fixed", 1, 1, "ret"));
    PortScript& s = b.script[1];
    s.read(0, pc_addr(0, 8), 1);
    s.write(0, 0, pc_addr(0, 9), 1);
    s.write(22, 22, pc_addr(0, 10), 1);
    b.run_to(60);
    const PortTrace& t = b.trace[1];
    CHECK(t.ar_hs == std::vector<int64_t>{0});
    CHECK(t.aw_hs == (std::vector<int64_t>{0, 22}));
    CHECK(t.w_hs == (std::vector<int64_t>{0, 22}));
    REQUIRE(t.r.size() == 1);
    CHECK(t.r[0] == (RSeen{27, 0, true}));
    CHECK(t.b == (std::vector<int64_t>{5, 27}));
    CHECK(b.trace[0].r.empty());
    CHECK(b.trace[0].b.empty());
}

TEST_CASE("HbmAxiFaces: two ports' returns are independent and each port's R is one per tick",
          "[hbm_f2][axi_faces][timing]") {
    // Two 16-beat reads on port 0 at ticks 0 and 1 have their columns done at
    // 18 and 19 (both under the fixed slave), so both bursts' beats are due
    // together from 19 on; the port's R face still carries one per tick, 32
    // beats at 20..51 in burst order. Port 2's read at tick 0 (latency 17 +
    // 14 = 31 from its acceptance at 1: beats driven from 34) runs alongside
    // on its own face.
    FacesBench b(faces_config("axi_fixed", 1, 1, "twoports"));
    b.script[0].read(0, pc_addr(0, 0), 16);
    b.script[0].read(0, pc_addr(0, 4), 16);
    b.script[2].read(0, pc_addr(0, 8), 4);
    b.run_to(80);
    CHECK(b.trace[0].ar_hs == (std::vector<int64_t>{0, 1}));
    CHECK(r_ticks(b.trace[0]) == run_of(20, 32));
    for (uint32_t i = 0; i < 32; ++i) {
        CHECK(b.trace[0].r[i].beat == i % 16);
        CHECK(b.trace[0].r[i].last == (i % 16 == 15));
    }
    CHECK(r_ticks(b.trace[2]) == run_of(34, 4));
}

// ===========================================================================
// The W-waits rule
// ===========================================================================

TEST_CASE("HbmAxiFaces: a W beat presented before its AW waits for it",
          "[hbm_f2][axi_faces][wwait][stall]") {
    // The four W beats stand at the face from tick 0, the AW only from tick
    // 6. Nothing names the beats' destination until the AW stands beside
    // them, so W is not ready in ticks 0..5; at 6 the first beat goes with
    // the AW (the same-tick rule) and the rest follow at one per tick. Its
    // BRESP: last beat at the IP at 10, + 2, driven at 13. A face that took
    // the data on trust, with no destination, would hand back a ready at
    // tick 0.
    FacesBench b(faces_config("axi_fixed", 1, 1, "wbefore"));
    b.script[0].write(6, 0, pc_addr(0, 2), 4);
    b.run_to(30);
    CHECK(b.trace[0].aw_hs == std::vector<int64_t>{6});
    CHECK(b.trace[0].w_hs == run_of(6, 4));
    CHECK(b.trace[0].b == std::vector<int64_t>{13});
}

TEST_CASE("HbmAxiFaces: a W beat after a closed burst waits for the next AW",
          "[hbm_f2][axi_faces][wwait][stall]") {
    // Burst 1 (AW and four beats at tick 0) closes on its WLAST at tick 3.
    // Burst 2's first beat stands at the face from tick 4, its AW only from
    // tick 9: with burst 1 closed and no AW handshaken ahead, the beat has no
    // destination and waits through 4..8, then goes with the AW at 9. A face
    // that kept routing data to the last AW it saw would take it at 4.
    FacesBench b(faces_config("axi_fixed", 1, 1, "wafter"));
    PortScript& s = b.script[0];
    s.write(0, 0, pc_addr(0, 1), 4);
    s.aw.push_back({9, pc_addr(0, 2), 2});
    s.w.push_back({4, pc_addr(0, 2), false});
    s.w.push_back({4, pc_addr(0, 2), true});
    b.run_to(30);
    CHECK(b.trace[0].aw_hs == (std::vector<int64_t>{0, 9}));
    CHECK(b.trace[0].w_hs == (std::vector<int64_t>{0, 1, 2, 3, 9, 10}));
    // Burst 1: last beat at the IP at 4, B 4 + 2 + 1; burst 2: 11 + 2 + 1.
    CHECK(b.trace[0].b == (std::vector<int64_t>{7, 14}));
}

#ifdef GPU_SIM_USE_DRAMSIM3
TEST_CASE("HbmAxiFaces: W data goes to the oldest open AW when several are ahead",
          "[hbm_f2][axi_faces][wwait][dramsim3][timing]") {
    // Two AWs handshaken before any data on port 0: AW1 local (pseudo-channel
    // 0) at tick 0, AW2 non-local (pseudo-channel 4, one block: switch 1) at
    // tick 1. The data, presented from tick 2, belongs to AW1 first: its four
    // beats are local, handshaken at 2..5 and at the IP at 3..6, so burst
    // 1's BRESP is due 6 + 43 and driven at 50. Burst 2's beats are
    // non-local: through the slice and the switch (two in flight) and the
    // write link (two ticks per beat, two more after the last), handshaken
    // at 6, 7, 8, 10 and at the IP at 8, 10, 12, 14: BRESP 14 + 43, driven
    // at 58. A face that sent the data to the newest AW would push burst 1
    // over the link and move both responses.
    FacesBench b(faces_config("dramsim3", 1, 1, "wolder"));
    PortScript& s = b.script[0];
    s.aw.push_back({0, pc_addr(0, 1), 4});
    s.aw.push_back({0, pc_addr(4, 2), 4});
    for (uint32_t i = 0; i < 4; ++i) s.w.push_back({2, pc_addr(0, 1), i == 3});
    for (uint32_t i = 0; i < 4; ++i) s.w.push_back({2, pc_addr(4, 2), i == 3});
    b.run_to(80);
    CHECK(b.trace[0].aw_hs == (std::vector<int64_t>{0, 1}));
    CHECK(b.trace[0].w_hs == (std::vector<int64_t>{2, 3, 4, 5, 6, 7, 8, 10}));
    CHECK(b.trace[0].b == (std::vector<int64_t>{50, 58}));
    // Only burst 2's beats waited for the link: ticks 9, 11 and 13.
    CHECK(b.faces.fabric().lateral_stall_ticks() == 3);
}

TEST_CASE("HbmAxiFaces: W data closes at most one burst ahead of the AW handshakes",
          "[hbm_f2][axi_faces][wwait][dramsim3][stall]") {
    // A stream of single-beat writes to one bank of pseudo-channel 0 outruns
    // the pseudo-channel's write drain, so the DRAM write queue fills and the
    // IP starts refusing AWs while it can still take data into a burst that
    // has not met its AW. The beat presented beside a refused AW is that
    // AW's own and may go ahead of it, closing its burst first; the next
    // burst's beat has no AW at the face — the one there is already spoken
    // for — and must wait until that AW is handshaken. So the closed-burst
    // count leads the AW count by one at most, and does lead it (the case
    // is reached). A face that routed the next beat to the AW still at the
    // face would let the data run two or more bursts ahead.
    FacesBench b(faces_config("dramsim3", 1, 1, "wahead"));
    const uint32_t n = 400;
    for (uint32_t i = 0; i < n; ++i) b.script[0].write(0, 0, pc_addr(0, 0) + uint64_t{i} * 32u, 1);
    b.run_to(3000);
    const PortTrace& t = b.trace[0];
    REQUIRE(t.aw_hs.size() == n);
    REQUIRE(t.w_hs.size() == n);
    CHECK(t.b.size() == n);
    int64_t max_ahead = 0;
    for (int64_t k = 0; k < 3000; ++k) {
        const auto aws = std::upper_bound(t.aw_hs.begin(), t.aw_hs.end(), k) - t.aw_hs.begin();
        const auto ws = std::upper_bound(t.w_hs.begin(), t.w_hs.end(), k) - t.w_hs.begin();
        max_ahead = std::max<int64_t>(max_ahead, ws - aws);
    }
    CHECK(max_ahead == 1);
    CHECK(b.faces.fabric().ip_refusal_ticks() > 0);
}
#endif

// ===========================================================================
// Variable bursts
// ===========================================================================

TEST_CASE("HbmAxiFaces: back-to-back reads of 1..16 beats stream in order at one per tick",
          "[hbm_f2][axi_faces][bursts][timing]") {
    // Sixteen ARs of 1, 2, ..., 16 beats presented back to back on port 0
    // (fixed slave, latency 17): handshaken at 0..15, at the IP at 1..16,
    // every burst's columns done 17 ticks later. The first beat is driven at
    // 1 + 17 + 1 + 1 = 20 and the 136 beats follow with no gap — a burst
    // ends exactly where its length says, RLAST on its last beat and the
    // next burst's beat 0 in the tick after.
    FacesBench b(faces_config("axi_fixed", 1, 1, "rbursts"));
    for (uint32_t n = 1; n <= 16; ++n) b.script[0].read(0, pc_addr(0, 16 * n), n);
    b.run_to(200);
    CHECK(b.trace[0].ar_hs == run_of(0, 16));
    REQUIRE(b.trace[0].r.size() == 136);
    CHECK(r_ticks(b.trace[0]) == run_of(20, 136));
    size_t i = 0;
    for (uint32_t n = 1; n <= 16; ++n) {
        for (uint32_t beat = 0; beat < n; ++beat, ++i) {
            CAPTURE(n, beat);
            CHECK(b.trace[0].r[i].beat == beat);
            CHECK(b.trace[0].r[i].last == (beat + 1 == n));
        }
    }
}

#ifdef GPU_SIM_USE_DRAMSIM3
TEST_CASE("HbmAxiFaces: a DRAM read of N beats issues N columns and returns N beats",
          "[hbm_f2][axi_faces][bursts][dramsim3]") {
    // A 16-beat read waits on all 16 of its columns, which share one bank and
    // bank group and so return at tCCD_L (4 DRAM cycles, 2 AXI ticks) apiece:
    // its beats span at least 2 * 15 ticks. A burst that queued one line's
    // four columns and sent the rest unbacked would stream beats 4..15 at one
    // per tick, inside that span. A 1-beat read and a 7-beat one behind it
    // return exactly 1 and 7, beats in order, RLAST on each burst's last
    // beat, at most one per tick.
    FacesBench b(faces_config("dramsim3", 1, 1, "nbeats"));
    b.script[0].read(0, pc_addr(0, 0), 16);
    b.script[0].read(0, pc_addr(0, 40), 1);
    b.script[0].read(0, pc_addr(0, 80), 7);
    b.run_to(400);
    REQUIRE(b.trace[0].r.size() == 24);
    const std::vector<uint32_t> lens = {16, 1, 7};
    size_t i = 0;
    for (const uint32_t n : lens) {
        for (uint32_t beat = 0; beat < n; ++beat, ++i) {
            CHECK(b.trace[0].r[i].beat == beat);
            CHECK(b.trace[0].r[i].last == (beat + 1 == n));
            if (i > 0) CHECK(b.trace[0].r[i].t > b.trace[0].r[i - 1].t);
        }
    }
    CHECK(b.trace[0].r[15].t - b.trace[0].r[0].t >= 2 * 15);
    CHECK(b.faces.fabric().pc_traffic()[0].beats == 24);
}
#endif

TEST_CASE("HbmAxiFaces: write bursts of 1..16 beats close on WLAST, BRESP after the last chunk",
          "[hbm_f2][axi_faces][bursts][writes][timing]") {
    // Bursts of n = 1..16 beats one after another on port 3 (fixed BRESP
    // latency 2 + 3 = 5). Each AW stands with its data; the data streams at
    // one beat per tick, so burst n's last beat is handshaken at
    // T(n) = n(n+1)/2 - 1 and lands at the IP at T(n) + 1: its BRESP is due
    // there + 5 and is driven at T(n) + 7. Each burst is one B.
    FacesBench b(faces_config("axi_fixed", 1, 1, "wbursts"));
    for (uint32_t n = 1; n <= 16; ++n) b.script[3].write(0, 0, pc_addr(0, 16 * n), n);
    b.run_to(220);
    std::vector<int64_t> want_b;
    for (int64_t n = 1; n <= 16; ++n) want_b.push_back(n * (n + 1) / 2 - 1 + 7);
    CHECK(b.trace[3].w_hs == run_of(0, 136));
    CHECK(b.trace[3].b == want_b);
}

TEST_CASE("HbmAxiFaces: a burst whose WLAST disagrees with its AxLEN closes on the WLAST",
          "[hbm_f2][axi_faces][bursts][writes]") {
    // AW promises four beats (AxLEN 3) but the master raises WLAST on the
    // second. The fabric closes the burst on WLAST: the second beat,
    // handshaken at 1, lands at the IP at 2, its BRESP is due 2 + 2 and is
    // driven at 5 — exactly as for an honest two-beat burst — and the
    // following burst's data (handshaken at 2..5) goes to the following AW,
    // BRESP driven at 6 + 2 + 1 = 9. A fabric that counted AxLEN's beats
    // would hold the first burst open and fold the next burst's data into
    // it. The disagreement is the slave monitor's to report (the
    // external-timing slave test below).
    auto run = [](uint32_t aw_beats) {
        FacesBench b(faces_config("axi_fixed", 1, 1, "wlast"));
        PortScript& s = b.script[0];
        s.aw.push_back({0, pc_addr(0, 1), aw_beats});
        s.w.push_back({0, pc_addr(0, 1), false});
        s.w.push_back({0, pc_addr(0, 1), true});
        s.write(0, 0, pc_addr(0, 2), 4);
        b.run_to(40);
        return b.trace[0];
    };
    const PortTrace liar = run(4);
    const PortTrace honest = run(2);
    CHECK(liar.b == (std::vector<int64_t>{5, 9}));
    CHECK(liar.b == honest.b);
    CHECK(liar.w_hs == honest.w_hs);
    CHECK(liar.aw_hs == honest.aw_hs);
}

#ifdef GPU_SIM_USE_DRAMSIM3
TEST_CASE("HbmAxiFaces: a 16-beat non-local write holds the pair's write link 2 * 16 + 2",
          "[hbm_f2][axi_faces][bursts][writes][switch][dramsim3][timing]") {
    // Two 16-beat writes back to back on port 0 to pseudo-channel 4 (one
    // block, switch 1): the first beat reaches the IP at 2 (slice + switch),
    // the link then takes one beat per two ticks — the last at 32 — and holds
    // two more ticks for the burst, so the second burst's beats land at
    // 36..66. BRESPs at 32 + 43 + 1 = 76 and 66 + 44 = 110: 34 = 2 * 16 + 2
    // ticks apart, the published 16-beat write efficiency of 16 / 34 = 47 %.
    // The same two bursts to the local pseudo-channel 0 land at one beat per
    // tick, BRESPs 16 apart.
    FacesBench far(faces_config("dramsim3", 1, 1, "w16far"));
    far.script[0].write(0, 0, pc_addr(4, 0), 16);
    far.script[0].write(0, 0, pc_addr(4, 8), 16);
    far.run_to(200);
    CHECK(far.trace[0].b == (std::vector<int64_t>{76, 110}));

    FacesBench near(faces_config("dramsim3", 1, 1, "w16near"));
    near.script[0].write(0, 0, pc_addr(0, 0), 16);
    near.script[0].write(0, 0, pc_addr(0, 8), 16);
    near.run_to(200);
    CHECK(near.trace[0].w_hs == run_of(0, 32));
    CHECK(near.trace[0].b == (std::vector<int64_t>{16 + 44, 32 + 44}));
}

TEST_CASE("HbmAxiFaces: the two masters of a pair share the read link, alternating",
          "[hbm_f2][axi_faces][switch][dramsim3][timing]") {
    // Ports 0 and 1 share one read link. Each reads four beats from a
    // non-local pseudo-channel at tick 0 (4 and 5, the same block distance
    // and DRAM timing), so both bursts' beats fall due together: the link
    // carries one beat per two ticks, the two masters taking turns, so each
    // port's beats arrive four ticks apart and the two interleave two ticks
    // apart. A lone port's beats are two ticks apart.
    FacesBench pair(faces_config("dramsim3", 1, 1, "rpair"));
    pair.script[0].read(0, pc_addr(4, 3), 4);
    pair.script[1].read(0, pc_addr(5, 3), 4);
    pair.run_to(200);
    const std::vector<int64_t> p0 = r_ticks(pair.trace[0]);
    const std::vector<int64_t> p1 = r_ticks(pair.trace[1]);
    REQUIRE(p0.size() == 4);
    REQUIRE(p1.size() == 4);
    std::vector<int64_t> merged = p0;
    merged.insert(merged.end(), p1.begin(), p1.end());
    std::sort(merged.begin(), merged.end());
    CHECK(merged == run_of(merged.front(), 8, 2));
    CHECK(p0 == run_of(p0.front(), 4, 4));
    CHECK(p1 == run_of(p1.front(), 4, 4));

    FacesBench lone(faces_config("dramsim3", 1, 1, "rlone"));
    lone.script[0].read(0, pc_addr(4, 3), 4);
    lone.run_to(200);
    const std::vector<int64_t> l0 = r_ticks(lone.trace[0]);
    REQUIRE(l0.size() == 4);
    CHECK(l0 == run_of(l0.front(), 4, 2));
    CHECK(merged.front() == l0.front());
}
#endif

// ===========================================================================
// The passthrough map
// ===========================================================================

TEST_CASE("HbmF2: under the passthrough map the AXI address is the SM byte address",
          "[hbm_f2][axi_faces][address]") {
    // The bridge's SLICE_REMAP = 0 build: the slice base is not consulted at
    // all (a nonsense base below), and SM address bits [31:29] name the
    // pseudo-channel. The identity map on the same channel moves the same
    // lines elsewhere, so a channel that ignored the map key would fail one
    // of the two.
    SimConfig pass = faces_config("axi_fixed", 1, 1, "pass");
    CHECK_FALSE(HbmF2Params::from_config(pass).slice_remap);
    SimConfig ident = pass;
    ident.hbm_slice_map = "identity";
    ident.validate();
    CHECK(HbmF2Params::from_config(ident).slice_remap);
    SimConfig local = pass;
    local.hbm_slice_map = "local";
    local.validate();
    CHECK(HbmF2Params::from_config(local).slice_remap);

    Stats st;
    auto pf = std::make_shared<HbmFabric>(pass);
    HbmF2Channel pch(pf, 0, std::array<uint32_t, 2>{9, 17}, st);
    auto inf = std::make_shared<HbmFabric>(ident);
    HbmF2Channel ich(inf, 0, hbm_slice_base(ident, 0, 0), st);
    const uint32_t lines[] = {0u, 5u, 0x20000000u / 128u, 0x5FFFFF80u / 128u,
                              0x80000000u / 128u, 0xFFFFFF80u / 128u};
    for (const uint32_t line : lines) {
        CAPTURE(line);
        CHECK(pch.axi_address_of(line) == uint64_t{line} * 128u);
    }
    CHECK(pf->axi().pseudo_channel_of(pch.axi_address_of(0x20000000u / 128u)) == 1);
    CHECK(pf->axi().pseudo_channel_of(pch.axi_address_of(0x5FFFFF80u / 128u)) == 2);
    CHECK(pf->axi().pseudo_channel_of(pch.axi_address_of(0xFFFFFF80u / 128u)) == 7);
    // The identity map folds the lower 2 GB onto the channel's own slice.
    CHECK(ich.axi_address_of(0x20000000u / 128u) == 0u);
    CHECK(ich.axi_address_of(0x5FFFFF80u / 128u) == 0x1FFFFF80u);
}

TEST_CASE("HbmF2: a passthrough channel charges the pseudo-channel the SM address names",
          "[hbm_f2][axi_faces][address]") {
    // Port 0 (switch block 0) reads SM address 0x60000000 — pseudo-channel 3,
    // local — then 0xA0000000 — pseudo-channel 5, one block away. The
    // channel's census and the non-local count follow the SM address bits.
    SimConfig cfg = faces_config("axi_fixed", 1, 1, "passchan");
    Stats st;
    RegFifo<MemoryResponse> resp;
    RegFifo<MemoryResponse> acks;
    auto fabric = std::make_shared<HbmFabric>(cfg);
    HbmF2Channel ch(fabric, 0, hbm_slice_base(cfg, 0, 0), st);
    ch.set_response_queues(&resp, &acks);
    ch.set_next_read_request(0x60000000u / 128u, 1);
    for (int i = 0; i < 4; ++i) {
        ch.evaluate();
        ch.commit();
        resp.commit();
        acks.commit();
        fabric->tick_after_sm_cycle();
        if (i == 0) ch.set_next_read_request(0xA0000000u / 128u, 2);
    }
    CHECK(st.hbm_pc_reads[3] == 1);
    CHECK(st.hbm_pc_reads[5] == 1);
    CHECK(st.hbm_pc_reads[0] == 0);
    CHECK(st.hbm_nonlocal_accesses == 1);
}

TEST_CASE("HbmF2: the passthrough map's pseudo-channels are bounded by the memory size",
          "[hbm_f2][axi_faces][config]") {
    // Under passthrough the highest pseudo-channel the machine can address is
    // (external_memory_size_bytes - 1) >> 29, and the engine must hold it.
    // 512 MB fits in pseudo-channel 0 exactly; one byte more needs two; 4 GB
    // needs all eight a 32-bit address can name. The local map's multi-SM
    // slice-grain requirement does not apply to passthrough.
    SimConfig c = faces_config("axi_fixed", 1, 1, "passbound");
    c.hbm_dram_channels = 1;
    c.external_memory_size_bytes = 0x20000000u;
    CHECK_NOTHROW(c.validate());
    c.external_memory_size_bytes = 0x20000001u;
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c.hbm_dram_channels = 2;
    CHECK_NOTHROW(c.validate());
    c.external_memory_size_bytes = 0xFFFFFFFFu;
    c.hbm_dram_channels = 4;
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c.hbm_dram_channels = 8;
    CHECK_NOTHROW(c.validate());

    SimConfig two = faces_config("axi_fixed", 2, 1, "passbound2");
    two.hbm_ch_sel_lsb = 12;
    CHECK_NOTHROW(two.validate());
    two.hbm_slice_map = "local";
    CHECK_THROWS_AS(two.validate(), std::invalid_argument);
    two.hbm_slice_map = "remapped";
    CHECK_THROWS_AS(two.validate(), std::invalid_argument);
}

// ===========================================================================
// A port reset
// ===========================================================================

namespace {

// A fabric source from a script: entry i may be popped from its tick on,
// one pop per tick (the IP side's contract).
template <typename T>
struct ScriptSource final : HbmAxiSource<T> {
    std::vector<std::pair<int64_t, T>> items;
    size_t idx = 0;
    int64_t last_pop = -1;
    std::vector<int64_t> pops;
    bool head_valid(int64_t k) const override {
        return idx < items.size() && k >= items[idx].first && k > last_pop;
    }
    const T& head() const override { return items[idx].second; }
    T pop(int64_t k) override {
        pops.push_back(k);
        last_pop = k;
        return items[idx++].second;
    }
};

struct RecordingSink final : HbmAxiSink {
    std::vector<std::vector<HbmRBeat>> beats;
    std::vector<PortTrace> trace;
    explicit RecordingSink(uint32_t ports) : beats(ports), trace(ports) {}
    void r_beat(uint32_t port, const HbmRBeat& beat, int64_t k) override {
        beats[port].push_back(beat);
        trace[port].r.push_back({k, beat.beat, beat.last});
    }
    void b_resp(uint32_t port, int64_t k) override { trace[port].b.push_back(k); }
};

struct DirectBench {
    HbmF2Params params;
    std::unique_ptr<HbmAxiFabric> fabric;
    std::vector<ScriptSource<HbmArCmd>> ar;
    std::vector<ScriptSource<HbmAwCmd>> aw;
    std::vector<ScriptSource<HbmWBeat>> w;
    RecordingSink sink;
    int64_t k = 0;

    explicit DirectBench(const SimConfig& cfg)
        : params(HbmF2Params::from_config(cfg)),
          ar(params.num_ports),
          aw(params.num_ports),
          w(params.num_ports),
          sink(params.num_ports) {
        fabric = std::make_unique<HbmAxiFabric>(params);
        for (uint32_t i = 0; i < params.num_ports; ++i) fabric->bind_port(i, ar[i], aw[i], w[i]);
        fabric->bind_sink(sink);
    }
    void read(uint32_t port, int64_t from, uint64_t addr, uint32_t beats, uint32_t id) {
        HbmArCmd c;
        c.axi_addr = addr;
        c.line_addr = static_cast<uint32_t>(addr / 128u);
        c.mshr_id = id;
        c.beats = beats;
        ar[port].items.push_back({from, c});
    }
    void write(uint32_t port, int64_t from, uint64_t addr, uint32_t beats) {
        HbmAwCmd c;
        c.axi_addr = addr;
        c.line_addr = static_cast<uint32_t>(addr / 128u);
        c.beats = beats;
        aw[port].items.push_back({from, c});
        for (uint32_t i = 0; i < beats; ++i) {
            HbmWBeat wb;
            wb.axi_addr = addr;
            wb.last = (i + 1 == beats);
            w[port].items.push_back({from, wb});
        }
    }
    void run_to(int64_t end) {
        while (k < end) fabric->run_tick(k++);
    }
};

} // namespace

#ifdef GPU_SIM_USE_DRAMSIM3
TEST_CASE("HbmAxiFabric: a DRAM completion from before a port reset never completes a later burst",
          "[hbm_f2][axi_faces][reset][dramsim3]") {
    // Read A (mshr 1) is accepted at tick 1 and its columns are in the engine
    // when port 0 is reset at tick 4; read B (mshr 2, another row of the same
    // bank) is presented from tick 4 and accepted at 5. A's completions still
    // arrive from the engine, and the fabric must drop them: B's numbering
    // continued past A's, so no completion of A's names B. The controller
    // latency is zeroed so that a beat leaves the IP the tick after its
    // column, making B's first beat the tick after B's own column — never
    // the tick A's first beat leaves in the run without a reset, which is
    // where a renumbered B would pick up A's completion.
    SimConfig cfg = faces_config("dramsim3", 1, 1, "resetseq");
    cfg.hbm_ip_read_latency_axi = 0;
    cfg.validate();
    const uint64_t addr_a = pc_addr(0, 0);
    const uint64_t addr_b = pc_addr(0, 1u << 16);  // the same bank, another row

    DirectBench ref(cfg);
    ref.read(0, 0, addr_a, 4, 1);
    ref.run_to(200);
    REQUIRE(ref.sink.trace[0].r.size() == 4);
    const int64_t a_first = ref.sink.trace[0].r[0].t;

    DirectBench b(cfg);
    b.read(0, 0, addr_a, 4, 1);
    b.run_to(4);
    REQUIRE(b.sink.trace[0].r.empty());
    b.fabric->reset_port(0);
    b.read(0, 4, addr_b, 4, 2);
    b.run_to(200);
    const std::vector<HbmRBeat>& got = b.sink.beats[0];
    REQUIRE(got.size() == 4);
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(got[i].mshr_id == 2);
        CHECK(got[i].beat == i);
    }
    CHECK(b.sink.trace[0].r[0].t > a_first);
}
#endif

TEST_CASE("HbmAxiFabric: a port reset drops the port's bursts and its owed responses",
          "[hbm_f2][axi_faces][reset]") {
    // Port 0 (fixed slave, BRESP latency raised to 20): a write whose BRESP
    // is scheduled (due 4 + 20) but not yet sent, a read whose beats are not
    // yet due (from 24), and a half-sent write burst holding one of the IP's
    // two write slots, all dropped by a reset at tick 12. After it, three
    // AWs with no data: the IP has both slots free again, so they are
    // handshaken at 12, 13 and 14 (the third then waits in the slice) — a
    // reset that kept the half-sent burst would refuse the second at the IP
    // and hold the third off the face. The first's data, from tick 20, lands
    // at the IP at 21..24 and its BRESP is driven at 24 + 20 + 1 = 45: the
    // only response port 0 ever drives. Port 1, untouched, completes its
    // read.
    SimConfig cfg = faces_config("axi_fixed", 1, 1, "resetdrop");
    cfg.hbm_axi_fixed_bresp_latency_axi = 20;
    cfg.validate();
    DirectBench b(cfg);
    b.write(0, 0, pc_addr(0, 1), 4);     // closed by tick 4, B due 4 + 20
    b.read(0, 5, pc_addr(0, 2), 4, 3);   // accepted at 6, beats due from 24
    HbmAwCmd half;
    half.axi_addr = pc_addr(0, 3);
    half.beats = 4;
    b.aw[0].items.push_back({8, half});
    for (uint32_t i = 0; i < 2; ++i) {
        HbmWBeat wb;
        wb.axi_addr = half.axi_addr;
        b.w[0].items.push_back({8, wb});
    }
    b.read(1, 0, pc_addr(0, 4), 4, 4);
    b.run_to(12);
    REQUIRE(b.sink.trace[0].b.empty());
    REQUIRE(b.sink.trace[0].r.empty());
    b.fabric->reset_port(0);
    for (uint32_t i = 0; i < 3; ++i) {
        HbmAwCmd c;
        c.axi_addr = pc_addr(0, 5 + i);
        c.beats = 4;
        b.aw[0].items.push_back({12, c});
    }
    for (uint32_t i = 0; i < 4; ++i) {
        HbmWBeat wb;
        wb.axi_addr = pc_addr(0, 5);
        wb.last = (i == 3);
        b.w[0].items.push_back({20, wb});
    }
    b.run_to(100);
    CHECK(b.aw[0].pops == (std::vector<int64_t>{0, 8, 12, 13, 14}));
    CHECK(b.sink.trace[0].b == std::vector<int64_t>{24 + 20 + 1});
    CHECK(b.sink.trace[0].r.empty());
    CHECK(b.sink.trace[1].r.size() == 4);
}

// ===========================================================================
// Equivalence: one command stream, three drivers
// ===========================================================================

namespace {

// One outbound fifo_async crossing in AXI ticks, written from the spec's
// arithmetic (§5.6, the F2 HBM path paragraph): an entry pushed at the edge
// ending SM cycle c is first visible to the AXI side at tick
// first_axi_tick_after(c); its RAM read issues two synchronizer edges and
// the registered non-empty edge later, while the output path holds at most
// one entry beyond the head; it is a head two ticks after its RAM read and
// one tick after the previous pop.
template <typename T>
struct CdcModel final : HbmAxiSource<T> {
    struct E {
        T v{};
        int64_t k_first = 0;
        int64_t issue = -1;
    };
    std::vector<E> q;
    size_t issued = 0;
    size_t popped = 0;
    int64_t last_pop = -1;
    std::vector<int64_t> pops;

    bool head_valid(int64_t k) const override {
        if (popped >= q.size() || q[popped].issue < 0) return false;
        return k >= std::max(q[popped].issue + 2, last_pop + 1);
    }
    const T& head() const override { return q[popped].v; }
    T pop(int64_t k) override {
        pops.push_back(k);
        last_pop = k;
        return q[popped++].v;
    }
    void issue(int64_t k, uint32_t cdc) {
        if (issued >= q.size()) return;
        if (k < q[issued].k_first + static_cast<int64_t>(cdc) - 2) return;
        if (issued - popped > 1) return;
        q[issued].issue = k;
        issued++;
    }
};

struct SmCmd {
    uint64_t cycle = 0;
    uint32_t port = 0;
    char kind = 'R';  // 'R' an AR, 'A' an AW, 'W' a W beat
    uint64_t addr = 0;
    uint32_t beats = 0;
    uint32_t beat = 0;
    bool last = false;
};

struct Stream {
    std::vector<SmCmd> cmds;
    void read(uint64_t cycle, uint32_t port, uint64_t addr, uint32_t beats) {
        cmds.push_back({cycle, port, 'R', addr, beats, 0, false});
    }
    // The AW at `aw_cycle`, the beats from `w_cycle` at `w_stride` per beat
    // (0 = all at once).
    void write(uint64_t aw_cycle, uint64_t w_cycle, uint32_t w_stride, uint32_t port,
               uint64_t addr, uint32_t beats) {
        cmds.push_back({aw_cycle, port, 'A', addr, beats, 0, false});
        for (uint32_t i = 0; i < beats; ++i) {
            cmds.push_back({w_cycle + uint64_t{i} * w_stride, port, 'W', addr, beats, i,
                            i + 1 == beats});
        }
    }
};

struct Crossings {
    std::vector<CdcModel<HbmArCmd>> ar;
    std::vector<CdcModel<HbmAwCmd>> aw;
    std::vector<CdcModel<HbmWBeat>> w;
    Crossings(const HbmF2Params& p, const Stream& s) : ar(p.num_ports), aw(p.num_ports), w(p.num_ports) {
        std::vector<SmCmd> sorted = s.cmds;
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const SmCmd& a, const SmCmd& b) { return a.cycle < b.cycle; });
        for (const SmCmd& c : sorted) {
            const int64_t kf = p.first_axi_tick_after(c.cycle);
            if (c.kind == 'R') {
                HbmArCmd a;
                a.axi_addr = c.addr;
                a.line_addr = static_cast<uint32_t>(c.addr / 128u);
                a.beats = c.beats;
                ar[c.port].q.push_back({a, kf, -1});
            } else if (c.kind == 'A') {
                HbmAwCmd a;
                a.axi_addr = c.addr;
                a.line_addr = static_cast<uint32_t>(c.addr / 128u);
                a.beats = c.beats;
                aw[c.port].q.push_back({a, kf, -1});
            } else {
                HbmWBeat wb;
                wb.axi_addr = c.addr;
                wb.last = c.last;
                w[c.port].q.push_back({wb, kf, -1});
            }
        }
    }
    void issue(int64_t k, uint32_t cdc) {
        for (size_t i = 0; i < ar.size(); ++i) {
            ar[i].issue(k, cdc);
            aw[i].issue(k, cdc);
            w[i].issue(k, cdc);
        }
    }
};

// The return crossing in SM cycles (the same arithmetic, the other way).
std::vector<int64_t> to_sm(const HbmF2Params& p, const std::vector<int64_t>& ticks) {
    std::vector<int64_t> out;
    uint64_t last = 0;
    for (const int64_t k : ticks) {
        const uint64_t ready = std::max<uint64_t>(p.first_sm_cycle_after(k) + p.cdc_latency, last + 1);
        out.push_back(static_cast<int64_t>(ready));
        last = ready;
    }
    return out;
}

struct EquivResult {
    std::vector<PortTrace> direct;
    std::vector<PortTrace> faces;
    std::vector<std::vector<int64_t>> direct_pops;  // per port: AR, AW, W pops, concatenated
    std::vector<std::vector<int64_t>> faces_pops;
    std::vector<PortTrace> sm;                      // HbmFabric's SM-side heads
};

EquivResult run_three(const SimConfig& cfg, const Stream& stream, int64_t ticks, uint64_t cycles) {
    const HbmF2Params p = HbmF2Params::from_config(cfg);
    EquivResult res;

    // (a) The fabric bound to the crossings directly, as HbmFabric binds it.
    {
        Crossings x(p, stream);
        HbmAxiFabric fab(p);
        RecordingSink sink(p.num_ports);
        for (uint32_t i = 0; i < p.num_ports; ++i) fab.bind_port(i, x.ar[i], x.aw[i], x.w[i]);
        fab.bind_sink(sink);
        for (int64_t k = 0; k < ticks; ++k) {
            fab.run_tick(k);
            x.issue(k, p.cdc_latency);
        }
        res.direct = sink.trace;
        for (uint32_t i = 0; i < p.num_ports; ++i) {
            std::vector<int64_t> v = x.ar[i].pops;
            v.push_back(-1);
            v.insert(v.end(), x.aw[i].pops.begin(), x.aw[i].pops.end());
            v.push_back(-1);
            v.insert(v.end(), x.w[i].pops.begin(), x.w[i].pops.end());
            res.direct_pops.push_back(v);
        }
    }

    // (b) The same crossings' heads presented at HbmAxiFaces, popped on its
    // readies; the W face carries no address.
    {
        Crossings x(p, stream);
        HbmAxiFaces faces(p);
        std::vector<HbmAxiFaces::Presented> in(p.num_ports);
        std::vector<HbmAxiFaces::Driven> out;
        res.faces.assign(p.num_ports, PortTrace{});
        for (int64_t k = 0; k < ticks; ++k) {
            for (uint32_t i = 0; i < p.num_ports; ++i) {
                HbmAxiFaces::Presented& f = in[i];
                f = HbmAxiFaces::Presented{};
                if (x.ar[i].head_valid(k)) {
                    f.ar_valid = true;
                    f.ar_addr = x.ar[i].head().axi_addr;
                    f.ar_beats = x.ar[i].head().beats;
                }
                if (x.aw[i].head_valid(k)) {
                    f.aw_valid = true;
                    f.aw_addr = x.aw[i].head().axi_addr;
                    f.aw_beats = x.aw[i].head().beats;
                }
                if (x.w[i].head_valid(k)) {
                    f.w_valid = true;
                    f.w_last = x.w[i].head().last;
                }
            }
            faces.tick(in, out);
            for (uint32_t i = 0; i < p.num_ports; ++i) {
                const HbmAxiFaces::Driven& d = out[i];
                if (d.ar_ready) x.ar[i].pop(k);
                if (d.aw_ready) x.aw[i].pop(k);
                if (d.w_ready) x.w[i].pop(k);
                if (d.r_valid) res.faces[i].r.push_back({k, d.r_beat, d.r_last});
                if (d.b_valid) res.faces[i].b.push_back(k);
            }
            x.issue(k, p.cdc_latency);
        }
        for (uint32_t i = 0; i < p.num_ports; ++i) {
            std::vector<int64_t> v = x.ar[i].pops;
            v.push_back(-1);
            v.insert(v.end(), x.aw[i].pops.begin(), x.aw[i].pops.end());
            v.push_back(-1);
            v.insert(v.end(), x.w[i].pops.begin(), x.w[i].pops.end());
            res.faces_pops.push_back(v);
        }
    }

    // (c) The simulator's machine fabric, pushed at the SM cycles.
    {
        HbmFabric fab(cfg);
        res.sm.assign(p.num_ports, PortTrace{});
        for (uint64_t c = 1; c <= cycles; ++c) {
            for (const SmCmd& cmd : stream.cmds) {
                if (cmd.cycle != c) continue;
                if (cmd.kind == 'R') {
                    HbmArCmd a;
                    a.axi_addr = cmd.addr;
                    a.line_addr = static_cast<uint32_t>(cmd.addr / 128u);
                    a.beats = cmd.beats;
                    fab.push_ar(cmd.port, a, c);
                } else if (cmd.kind == 'A') {
                    HbmAwCmd a;
                    a.axi_addr = cmd.addr;
                    a.line_addr = static_cast<uint32_t>(cmd.addr / 128u);
                    a.beats = cmd.beats;
                    fab.push_aw(cmd.port, a, c);
                } else {
                    HbmWBeat wb;
                    wb.axi_addr = cmd.addr;
                    wb.last = cmd.last;
                    fab.push_w(cmd.port, wb, c);
                }
            }
            for (uint32_t i = 0; i < p.num_ports; ++i) {
                if (fab.current_has_r_beat(i, c)) {
                    const HbmRBeat r = fab.pop_r_beat(i);
                    res.sm[i].r.push_back({static_cast<int64_t>(c), r.beat, r.last});
                }
                while (fab.current_b_ready_cycle(i) != 0 && fab.current_b_ready_cycle(i) <= c) {
                    res.sm[i].b.push_back(static_cast<int64_t>(fab.current_b_ready_cycle(i)));
                    fab.pop_b(i);
                }
            }
            fab.tick_after_sm_cycle();
        }
    }
    return res;
}

void check_equivalent(const SimConfig& cfg, const EquivResult& res, size_t want_r,
                      size_t want_b) {
    const HbmF2Params p = HbmF2Params::from_config(cfg);
    size_t total_r = 0;
    size_t total_b = 0;
    for (uint32_t i = 0; i < p.num_ports; ++i) {
        CAPTURE(i);
        // The AXI side, tick for tick: the handshakes, the R beats (index
        // and RLAST included) and the B responses.
        CHECK(res.faces_pops[i] == res.direct_pops[i]);
        CHECK(res.faces[i].r == res.direct[i].r);
        CHECK(res.faces[i].b == res.direct[i].b);
        // The SM side: the simulator's crossings deliver what the AXI side
        // drove, through the return crossing's arithmetic.
        std::vector<int64_t> r_axi;
        for (const RSeen& r : res.faces[i].r) r_axi.push_back(r.t);
        std::vector<int64_t> r_sm;
        for (const RSeen& r : res.sm[i].r) r_sm.push_back(r.t);
        CHECK(r_sm == to_sm(p, r_axi));
        CHECK(res.sm[i].b == to_sm(p, res.faces[i].b));
        for (size_t j = 0; j < std::min(res.sm[i].r.size(), res.faces[i].r.size()); ++j) {
            CHECK(res.sm[i].r[j].beat == res.faces[i].r[j].beat);
            CHECK(res.sm[i].r[j].last == res.faces[i].r[j].last);
        }
        total_r += res.faces[i].r.size();
        total_b += res.faces[i].b.size();
    }
    CHECK(total_r == want_r);
    CHECK(total_b == want_b);
}

// A mixed stream over two SMs' eight ports (switch blocks 0 and 1): reads and
// writes of 1..16 beats, local and non-local (one block, two blocks, across
// the stacks), reads and writes on one port at once, two AWs ahead of their
// data, both masters of a pair contending for a link in each direction.
Stream mixed_stream() {
    Stream s;
    // Port 0: three local reads at once (4, 16 and 1 beats), a local write,
    // then a non-local read and a 16-beat non-local write that contend with
    // port 1 on the pair's links.
    s.read(1, 0, pc_addr(0, 0), 4);
    s.read(1, 0, pc_addr(0, 1), 16);
    s.read(2, 0, pc_addr(0, 9), 1);
    s.write(2, 2, 0, 0, pc_addr(0, 20), 4);
    s.read(40, 0, pc_addr(4, 3), 4);
    s.write(41, 41, 0, 0, pc_addr(4, 30), 16);
    // Port 1: a 7-beat local read, then the pair's contenders.
    s.read(3, 1, pc_addr(1, 2), 7);
    s.read(40, 1, pc_addr(5, 2), 4);
    s.write(41, 41, 0, 1, pc_addr(6, 3), 16);
    // Port 2: two AWs ahead of their data (a 16-beat write two blocks away,
    // then a local one), a local read in the same cycle.
    s.write(1, 1, 0, 2, pc_addr(8, 0), 16);
    s.write(1, 1, 0, 2, pc_addr(2, 4), 4);
    s.read(1, 2, pc_addr(2, 5), 4);
    // Port 3: a 2-beat local write, a 7-beat write across the stacks with its
    // data one beat per cycle, a 3-beat non-local read, a local read.
    s.write(5, 5, 0, 3, pc_addr(3, 0), 2);
    s.write(5, 6, 1, 3, pc_addr(20, 0), 7);
    s.read(5, 3, pc_addr(28, 0), 3);
    s.read(6, 3, pc_addr(3, 9), 4);
    // Port 5 (block 1): local and non-local reads and single-beat writes.
    s.read(10, 5, pc_addr(5, 7), 4);
    s.read(10, 5, pc_addr(0, 7), 4);
    s.write(11, 11, 0, 5, pc_addr(5, 8), 1);
    s.write(11, 11, 0, 5, pc_addr(1, 8), 1);
    // Port 6: a 16-beat local read, later.
    s.read(20, 6, pc_addr(6, 1), 16);
    return s;
}

} // namespace

TEST_CASE("HbmAxiFaces: the fixed-latency fabric behind the faces matches the crossings' schedule",
          "[hbm_f2][axi_faces][equivalence]") {
    // The same command stream three ways: HbmFabric fed at its SM-domain
    // faces; HbmAxiFabric bound directly to crossings that carry the stream
    // with the spec's fifo_async arithmetic; and HbmAxiFaces presented with
    // those crossings' heads, popping on its readies, its W face carrying no
    // address. Every handshake tick, R beat and B must coincide across the
    // AXI-side pair, and the simulator's SM-side heads must be the faces'
    // returns through the return crossing. A faces adapter that reported a
    // presentation as a handshake, mis-timed a return, or routed W data to
    // the wrong burst moves one of these.
    SimConfig cfg = faces_config("axi_fixed", 2, 1, "eqfixed");
    const Stream s = mixed_stream();
    const EquivResult res = run_three(cfg, s, 1300, 700);
    check_equivalent(cfg, res, 4 + 16 + 1 + 4 + 7 + 4 + 4 + 3 + 4 + 4 + 4 + 16, 9);
}

#ifdef GPU_SIM_USE_DRAMSIM3
TEST_CASE("HbmAxiFaces: the DRAM fabric behind the faces matches the crossings' schedule",
          "[hbm_f2][axi_faces][equivalence][dramsim3]") {
    // The same three-way check over the DRAM fabric, where the switch's
    // distance latency and the lateral links make a W beat's destination
    // timing-visible: the faces route each beat by the AW it follows, the
    // crossings carry the address on the beat, and the two must agree.
    SimConfig cfg = faces_config("dramsim3", 2, 1, "eqdram");
    const Stream s = mixed_stream();
    const EquivResult res = run_three(cfg, s, 1300, 700);
    check_equivalent(cfg, res, 4 + 16 + 1 + 4 + 7 + 4 + 4 + 3 + 4 + 4 + 4 + 16, 9);

    SimConfig bare = faces_config("dramsim3", 2, 0, "eqdram0");
    const EquivResult res0 = run_three(bare, s, 1300, 700);
    check_equivalent(bare, res0, 4 + 16 + 1 + 4 + 7 + 4 + 4 + 3 + 4 + 4 + 4 + 16, 9);
}
#endif

// ===========================================================================
// The AXI3 slave model under external timing (rtl/tb/mem_common/axi3_slave.h)
// ===========================================================================

namespace {

using rtl_tb::Axi3Config;
using rtl_tb::Axi3ExternalTiming;
using rtl_tb::Axi3PortView;
using rtl_tb::Axi3Slave;

// One slave over one view, driven cycle by cycle the way the CL-core harness
// does: the master's outputs and the external timing, drive(), observe(),
// the edge, post_edge().
struct SlaveBench {
    Axi3PortView v;
    Axi3ExternalTiming t;
    std::unique_ptr<Axi3Slave<Axi3PortView>> s;
    explicit SlaveBench(bool muxed = false) {
        Axi3Config cfg;
        cfg.rd_latency = 2;
        cfg.b_latency = 1;
        cfg.muxed_port = muxed;
        s = std::make_unique<Axi3Slave<Axi3PortView>>(v, cfg);
        s->external = &t;
        s->quiesce_inputs();
        v.axi_rready = 1;
        v.axi_bready = 1;
        v.axi_arsize = 5;  // 32-byte beats
        v.axi_awsize = 5;
        v.axi_arburst = 1;
        v.axi_awburst = 1;
    }
    void cycle() {
        s->drive();
        s->observe();
        s->post_edge();
    }
    void ar(uint64_t addr, uint8_t len) {
        v.axi_arvalid = 1;
        v.axi_araddr = addr;
        v.axi_arlen = len;
    }
    void quiet() {
        v.axi_arvalid = 0;
        v.axi_awvalid = 0;
        v.axi_wvalid = 0;
        t = Axi3ExternalTiming{};
    }
};

} // namespace

TEST_CASE("Axi3Slave: under external timing R fires exactly on the ticks it is told",
          "[hbm_f2][axi3][axi_faces][timing]") {
    // A line read accepted at cycle 0, then R told to fire at cycles 5, 6, 9
    // and 12. RVALID stands in exactly those cycles, beat by beat with RLAST
    // on the fourth — not on the model's own latency (2..5 cycles), which the
    // external timing replaces. The readies are the external ones: an AR
    // presented while ar_ready is low is not accepted.
    SlaveBench b;
    b.ar(0x1000, 3);
    b.t.ar_ready = false;
    b.cycle();
    CHECK(b.s->reads_accepted == 0);
    CHECK(b.v.axi_arready == 0);
    b.t.ar_ready = true;
    b.cycle();  // cycle 1: accepted
    CHECK(b.s->reads_accepted == 1);
    b.quiet();
    const std::vector<int> fire = {5, 6, 9, 12};
    uint32_t next = 0;
    for (int c = 2; c < 30; ++c) {
        b.t = Axi3ExternalTiming{};
        const bool f = std::find(fire.begin(), fire.end(), c) != fire.end();
        if (f) {
            b.t.r_fire = true;
            b.t.r_beat = next;
            b.t.r_last = (next == 3);
        }
        b.s->drive();
        CAPTURE(c);
        CHECK(b.v.axi_rvalid == (f ? 1 : 0));
        if (f) {
            CHECK(b.v.axi_rlast == (next == 3 ? 1 : 0));
            next++;
        }
        b.s->observe();
        b.s->post_edge();
    }
    CHECK(next == 4);
    CHECK(b.s->error.empty());
}

TEST_CASE("Axi3Slave: under external timing B fires exactly when told, after the burst",
          "[hbm_f2][axi3][axi_faces][timing]") {
    // A line write (AW + four beats, cycles 0..3); B told to fire at cycle 10
    // while b_stall — the model's own park — is set: the external timing
    // decides, so BVALID stands at 10 and nowhere else.
    SlaveBench b;
    b.s->b_stall = true;
    b.t.aw_ready = true;
    b.t.w_ready = true;
    b.v.axi_awvalid = 1;
    b.v.axi_awaddr = 0x2000;
    b.v.axi_awlen = 3;
    for (int beat = 0; beat < 4; ++beat) {
        b.v.axi_wvalid = 1;
        b.v.axi_wstrb = 0xFFFFFFFFu;
        b.v.axi_wlast = beat == 3 ? 1 : 0;
        b.cycle();
        b.v.axi_awvalid = 0;
    }
    b.quiet();
    for (int c = 4; c < 20; ++c) {
        b.t = Axi3ExternalTiming{};
        b.t.b_fire = (c == 10);
        b.s->drive();
        CAPTURE(c);
        CHECK(b.v.axi_bvalid == (c == 10 ? 1 : 0));
        b.s->observe();
        b.s->post_edge();
    }
    CHECK(b.s->bresps_sent == 1);
    CHECK(b.s->writes_outstanding() == 0);
    CHECK(b.s->error.empty());
}

TEST_CASE("Axi3Slave: an externally timed fire the model cannot honour latches an error",
          "[hbm_f2][axi3][axi_faces]") {
    SECTION("R with no read owing a beat") {
        SlaveBench b;
        b.t.r_fire = true;
        b.cycle();
        CHECK(b.v.axi_rvalid == 0);
        CHECK(b.s->error.find("no accepted read") != std::string::npos);
    }
    SECTION("R with the wrong beat index") {
        SlaveBench b;
        b.ar(0x1000, 3);
        b.t.ar_ready = true;
        b.cycle();
        b.quiet();
        b.t.r_fire = true;
        b.t.r_beat = 1;
        b.cycle();
        CHECK(b.s->error.find("out of step") != std::string::npos);
    }
    SECTION("R with RLAST off the burst's last beat") {
        SlaveBench b;
        b.ar(0x1000, 3);
        b.t.ar_ready = true;
        b.cycle();
        b.quiet();
        for (uint32_t i = 0; i < 4; ++i) {
            b.t.r_fire = true;
            b.t.r_beat = i;
            b.t.r_last = false;  // never raised, even on beat 3
            b.cycle();
            if (i < 3) REQUIRE(b.s->error.empty());
        }
        CHECK(b.s->error.find("out of step") != std::string::npos);
    }
    SECTION("R the master refuses") {
        SlaveBench b;
        b.ar(0x1000, 3);
        b.t.ar_ready = true;
        b.cycle();
        b.quiet();
        b.v.axi_rready = 0;
        b.t.r_fire = true;
        b.cycle();
        CHECK(b.s->error.find("refused") != std::string::npos);
        // The refused beat is still owed: beat 0 again is in step.
        b.s->error.clear();
        b.v.axi_rready = 1;
        b.t.r_fire = true;
        b.t.r_beat = 0;
        b.cycle();
        CHECK(b.s->error.empty());
    }
    SECTION("B with no completed burst") {
        SlaveBench b;
        b.t.b_fire = true;
        b.cycle();
        CHECK(b.v.axi_bvalid == 0);
        CHECK(b.s->error.find("no completed burst") != std::string::npos);
    }
    SECTION("B for a burst whose data is still open") {
        SlaveBench b;
        b.t.aw_ready = true;
        b.t.w_ready = true;
        b.v.axi_awvalid = 1;
        b.v.axi_awaddr = 0x2000;
        b.v.axi_awlen = 3;
        b.v.axi_wvalid = 1;
        b.v.axi_wlast = 0;
        b.cycle();
        b.quiet();
        b.t.b_fire = true;
        b.cycle();
        CHECK(b.s->error.find("no completed burst") != std::string::npos);
    }
    SECTION("B the master refuses") {
        // A one-beat burst is not a line: the strict port's shape monitor
        // would fire first, so this port is the muxed one with a host ID.
        SlaveBench b(true);
        b.t.aw_ready = true;
        b.t.w_ready = true;
        b.v.axi_awvalid = 1;
        b.v.axi_awaddr = 0x2000;
        b.v.axi_awlen = 0;
        b.v.axi_awid = 5;
        b.v.axi_wvalid = 1;
        b.v.axi_wlast = 1;
        b.v.axi_wid = 5;
        b.cycle();
        REQUIRE(b.s->error.empty());
        b.quiet();
        b.v.axi_bready = 0;
        b.t.b_fire = true;
        b.cycle();
        CHECK(b.s->error.find("refused") != std::string::npos);
    }
}

TEST_CASE("Axi3Slave: the slave behind HbmAxiFaces serves variable bursts with no error",
          "[hbm_f2][axi3][axi_faces][bursts]") {
    // The CL-core harness's DRAM-mode wiring in miniature: one muxed port
    // (host ID, so 1..16-beat bursts are legal), a scripted master holding
    // its commands until their handshakes, HbmAxiFaces deciding every ready
    // and response tick, the slave carrying the bytes. Writes of 3 and 16
    // beats, then reads of the same bytes as 3- and 16-beat bursts: the data
    // read back is the data written, every R and B the faces fire is one the
    // slave owes, and the master never refuses one.
    const HbmF2Params p = HbmF2Params::from_config(faces_config("axi_fixed", 1, 1, "slavefaces"));
    HbmAxiFaces faces(p);
    std::vector<Axi3PortView> views(p.num_ports);
    std::vector<Axi3ExternalTiming> timing(p.num_ports);
    std::vector<std::unique_ptr<Axi3Slave<Axi3PortView>>> slaves;
    for (uint32_t i = 0; i < p.num_ports; ++i) {
        Axi3Config cfg;
        cfg.muxed_port = (i == 0);
        slaves.push_back(std::make_unique<Axi3Slave<Axi3PortView>>(views[i], cfg));
        slaves.back()->external = &timing[i];
        slaves.back()->quiesce_inputs();
    }
    Axi3PortView& v = views[0];
    struct Cmd { uint64_t addr; uint32_t beats; };
    std::vector<Cmd> wr = {{0x1000, 3}, {0x2000, 16}};
    std::vector<Cmd> rd = {{0x1000, 3}, {0x2000, 16}};
    size_t iaw = 0, iw_burst = 0, iw_beat = 0, iar = 0;
    std::vector<uint32_t> got_words;
    size_t b_seen = 0;
    std::vector<HbmAxiFaces::Presented> in(p.num_ports);
    std::vector<HbmAxiFaces::Driven> out;
    for (int c = 0; c < 400; ++c) {
        // The master's registered outputs for this cycle.
        v.axi_rready = 1;
        v.axi_bready = 1;
        v.axi_awvalid = iaw < wr.size();
        if (v.axi_awvalid) {
            v.axi_awaddr = wr[iaw].addr;
            v.axi_awlen = static_cast<uint8_t>(wr[iaw].beats - 1);
            v.axi_awsize = 5;
            v.axi_awburst = 1;
            v.axi_awid = 7;
        }
        v.axi_wvalid = iw_burst < wr.size();
        if (v.axi_wvalid) {
            for (int w = 0; w < rtl_tb::kAvlWords; ++w) {
                v.axi_wdata[w] = 0xA0000000u + static_cast<uint32_t>(iw_burst * 0x10000 + iw_beat * 16 + w);
            }
            v.axi_wstrb = 0xFFFFFFFFu;
            v.axi_wlast = (iw_beat + 1 == wr[iw_burst].beats) ? 1 : 0;
            v.axi_wid = 7;
        }
        // Reads only once both writes are answered (A-I1: no read over an
        // outstanding write).
        v.axi_arvalid = (b_seen == wr.size() && iar < rd.size());
        if (v.axi_arvalid) {
            v.axi_araddr = rd[iar].addr;
            v.axi_arlen = static_cast<uint8_t>(rd[iar].beats - 1);
            v.axi_arsize = 5;
            v.axi_arburst = 1;
            v.axi_arid = 7;
        }
        for (uint32_t i = 0; i < p.num_ports; ++i) {
            HbmAxiFaces::Presented& f = in[i];
            f.ar_valid = views[i].axi_arvalid != 0;
            f.ar_addr = views[i].axi_araddr;
            f.ar_beats = static_cast<uint32_t>(views[i].axi_arlen) + 1u;
            f.aw_valid = views[i].axi_awvalid != 0;
            f.aw_addr = views[i].axi_awaddr;
            f.aw_beats = static_cast<uint32_t>(views[i].axi_awlen) + 1u;
            f.w_valid = views[i].axi_wvalid != 0;
            f.w_last = views[i].axi_wlast != 0;
        }
        faces.tick(in, out);
        for (uint32_t i = 0; i < p.num_ports; ++i) {
            timing[i].ar_ready = out[i].ar_ready;
            timing[i].aw_ready = out[i].aw_ready;
            timing[i].w_ready = out[i].w_ready;
            timing[i].r_fire = out[i].r_valid;
            timing[i].r_beat = out[i].r_beat;
            timing[i].r_last = out[i].r_last;
            timing[i].b_fire = out[i].b_valid;
            slaves[i]->drive();
            slaves[i]->observe();
        }
        // The master's side of this cycle's handshakes.
        if (v.axi_rvalid) {
            for (int w = 0; w < rtl_tb::kAvlWords; ++w) got_words.push_back(v.axi_rdata[w]);
        }
        if (v.axi_bvalid) b_seen++;
        if (v.axi_awvalid && out[0].aw_ready) iaw++;
        if (v.axi_wvalid && out[0].w_ready) {
            if (++iw_beat == wr[iw_burst].beats) {
                iw_beat = 0;
                iw_burst++;
            }
        }
        if (v.axi_arvalid && out[0].ar_ready) iar++;
        for (uint32_t i = 0; i < p.num_ports; ++i) slaves[i]->post_edge();
    }
    for (uint32_t i = 0; i < p.num_ports; ++i) {
        CAPTURE(i);
        CHECK(slaves[i]->error.empty());
    }
    CHECK(b_seen == 2);
    CHECK(slaves[0]->bresps_sent == 2);
    CHECK(slaves[0]->reads_accepted == 2);
    REQUIRE(got_words.size() == (3 + 16) * static_cast<size_t>(rtl_tb::kAvlWords));
    size_t i = 0;
    for (size_t burst = 0; burst < 2; ++burst) {
        for (uint32_t beat = 0; beat < wr[burst].beats; ++beat) {
            for (int w = 0; w < rtl_tb::kAvlWords; ++w, ++i) {
                CHECK(got_words[i] ==
                      0xA0000000u + static_cast<uint32_t>(burst * 0x10000 + beat * 16 + w));
            }
        }
    }
}

TEST_CASE("Axi3Slave: a WLAST that disagrees with AxLEN is flagged while the fabric times it",
          "[hbm_f2][axi3][axi_faces][bursts]") {
    // The contract for a master whose WLAST contradicts its AxLEN: the
    // fabric closes the burst on WLAST (its BRESP timing is the WLAST
    // burst's), and the slave's monitor — the correctness authority — flags
    // the burst at the early WLAST.
    SlaveBench b(true);
    b.t.aw_ready = true;
    b.t.w_ready = true;
    b.v.axi_awvalid = 1;
    b.v.axi_awaddr = 0x3000;
    b.v.axi_awlen = 3;
    b.v.axi_awid = 4;
    b.v.axi_wid = 4;
    b.v.axi_wvalid = 1;
    b.v.axi_wstrb = 0xFFFFFFFFu;
    b.v.axi_wlast = 0;
    b.cycle();
    b.v.axi_awvalid = 0;
    REQUIRE(b.s->error.empty());
    b.v.axi_wlast = 1;
    b.cycle();
    CHECK(b.s->error.find("WLAST not aligned") != std::string::npos);
}
