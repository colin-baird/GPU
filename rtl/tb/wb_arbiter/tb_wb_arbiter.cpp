// Smoke TB for wb_arbiter (spec §4.7, rtl/core/wb_arbiter.sv): the fixed
// single-winner priority lattice
//
//     gather-file load  >  shared-memory completion  >  reserved fixed
//     writeback (a due divide counts as fixed)  >  opportunistic divide
//     drain  >  idle
//
// SMOKE tier only (rtl/CLAUDE.md's settle-first rule: the winner mux is a
// shape a timing round could still move, so the directed L1 + SVA ladder is
// owed at settle). The reference below is an INDEPENDENT restatement of the
// lattice and the §4.7 stall condition, built only from the DUT's port
// contract and header comment -- never from reading wb_arbiter.sv's gate
// list -- so it cannot share a mistake the RTL happens to make.
//
// Every client face here is REGISTERED-forward and hold-until-take: a face
// that loses arbitration is never cleared, so it re-presents unchanged next
// cycle. If the DUT ever silently dropped a losing face's data instead of
// holding it, the next cycle's win would read garbage -- the "unchanged"
// checks below on losing faces exist to catch exactly that.
#include "catch.hpp"

#include "Vwb_arbiter.h"
#include "dispatch_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>

using dispatch_tb::kNumFixed;
using dispatch_tb::kNumRegs;
using dispatch_tb::kNumWarps;
using dispatch_tb::LaneVec;
using dispatch_tb::Rng;
using dispatch_tb::get_wide;
using dispatch_tb::set_wide;

namespace {

constexpr int kWarpW = 3;  // dispatch_pkg::WARP_W
constexpr int kDestW = 5;  // dispatch_pkg::DEST_W
constexpr int kLanes = dispatch_tb::kLanes;

uint32_t seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::atoi(env))
                          : uint32_t{0x5EED0A11};
}

LaneVec random_lanevec(Rng& rng) {
    LaneVec v;
    for (int lane = 0; lane < kLanes; lane++) v.lane[lane] = rng.next();
    return v;
}

// ---- client face state (what the TB drives, mirroring the DUT's *_q ports)

struct GatherFace {
    bool valid = false;
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t mask = 0;
    LaneVec data{};
};

struct SmemFace {
    bool valid = false;
    uint32_t warp = 0;
    uint32_t dest = 0;
    LaneVec data{};  // no mask face: a completed SHLD implies all 32 lanes
};

struct FixedFace {
    bool valid = false;
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t mask = 0;
    LaneVec data{};
};

struct DivFace {
    bool valid = false;
    bool due = false;
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t mask = 0;
    LaneVec data{};
};

struct Faces {
    GatherFace gather;
    SmemFace smem;
    FixedFace fixed[kNumFixed];
    DivFace div;
};

// The DUT's input-legality obligation (wb_arbiter.sv header): a due divide
// and a valid fixed client can never both present, and at most one fixed
// client is ever valid -- the scheduler's binding writeback bitmap (§4.3)
// guarantees both. This is a TB self-check on the driven stimulus, not a
// DUT behavior check: a script that violated it would be exercising a state
// the arbiter is not contracted to handle.
void check_input_legal(const Faces& f) {
    int fixed_valid_count = 0;
    for (int i = 0; i < kNumFixed; i++) {
        if (f.fixed[i].valid) fixed_valid_count++;
    }
    REQUIRE(fixed_valid_count <= 1);
    if (f.div.valid && f.div.due) {
        REQUIRE(fixed_valid_count == 0);
    }
    if (f.div.due) {
        REQUIRE(f.div.valid);  // due implies valid (restated legality)
    }
}

// ---- independent reference model over the driven faces --------------------

struct Winner {
    bool valid = false;
    bool gather = false;
    bool smem = false;
    bool fixed[kNumFixed] = {false, false, false};
    bool div = false;
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t mask = 0;
    LaneVec data{};
};

// The §4.7 lattice, restated: gather beats smem beats the one valid fixed
// client (if any) beats divide (due or opportunistic, the two winning tiers
// only distinguish who ELSE was present, not the divide face's own fields).
Winner arbitrate(const Faces& f) {
    Winner w;
    if (f.gather.valid) {
        w.valid = true;
        w.gather = true;
        w.warp = f.gather.warp;
        w.dest = f.gather.dest;
        w.mask = f.gather.mask;
        w.data = f.gather.data;
        return w;
    }
    if (f.smem.valid) {
        w.valid = true;
        w.smem = true;
        w.warp = f.smem.warp;
        w.dest = f.smem.dest;
        w.mask = 0xFFFFFFFFu;  // no mask face: implies all 32 lanes
        w.data = f.smem.data;
        return w;
    }
    for (int i = 0; i < kNumFixed; i++) {
        if (f.fixed[i].valid) {
            w.valid = true;
            w.fixed[i] = true;
            w.warp = f.fixed[i].warp;
            w.dest = f.fixed[i].dest;
            w.mask = f.fixed[i].mask;
            w.data = f.fixed[i].data;
            return w;
        }
    }
    if (f.div.valid) {
        w.valid = true;
        w.div = true;
        w.warp = f.div.warp;
        w.dest = f.div.dest;
        w.mask = f.div.mask;
        w.data = f.div.data;
    }
    return w;
}

// The §4.7 stall: an LDST-typed source (gather or smem) takes the port while
// a due reserved-slot writeback (a valid fixed client, or a due divide) must
// hold. Gather-vs-smem contention alone never stalls -- neither is a due
// reserved-slot writeback, and the loser simply holds without freezing
// anything.
bool compute_stall(const Faces& f) {
    const bool ldst_present = f.gather.valid || f.smem.valid;
    bool fixed_present = false;
    for (int i = 0; i < kNumFixed; i++) fixed_present |= f.fixed[i].valid;
    const bool div_due = f.div.valid && f.div.due;
    return ldst_present && (fixed_present || div_due);
}

// ---- DUT driver + per-cycle checker ----------------------------------------

class Model {
public:
    Vwb_arbiter dut;
    Faces faces;
    Winner prev_win;
    bool prev_stall = false;

    Model() { reset(); }

    // Holds rst_n low for two ticks (the standing reset-hold convention),
    // then settles the idle combinational outputs with rst_n high but
    // before any cycle has been presented.
    void reset() {
        faces = Faces{};
        dut.rst_n = 0;
        drive();
        tick();
        tick();
        dut.rst_n = 1;
        drive();
        dut.eval();
        prev_win = Winner{};
        prev_stall = false;
    }

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }

    void drive() {
        dut.wbr_valid_q = faces.gather.valid;
        dut.wbr_warp_q = faces.gather.warp;
        dut.wbr_dest_q = faces.gather.dest;
        dut.wbr_mask_q = faces.gather.mask;
        set_wide(dut.wbr_data_q, faces.gather.data);

        dut.swb_valid_q = faces.smem.valid;
        dut.swb_warp_q = faces.smem.warp;
        dut.swb_dest_q = faces.smem.dest;
        set_wide(dut.swb_data_q, faces.smem.data);

        uint32_t fx_valid = 0;
        uint32_t fx_warp = 0;
        uint32_t fx_dest = 0;
        for (int i = 0; i < kNumFixed; i++) {
            if (faces.fixed[i].valid) fx_valid |= (1u << i);
            fx_warp |= (faces.fixed[i].warp & 0x7u) << (i * kWarpW);
            fx_dest |= (faces.fixed[i].dest & 0x1Fu) << (i * kDestW);
            dut.fx_mask_q[i] = faces.fixed[i].mask;
            for (int lane = 0; lane < kLanes; lane++) {
                dut.fx_data_q[i * kLanes + lane] = faces.fixed[i].data.lane[lane];
            }
        }
        dut.fx_valid_q = fx_valid;
        dut.fx_warp_q = fx_warp;
        dut.fx_dest_q = fx_dest;

        dut.dv_valid_q = faces.div.valid;
        dut.dv_due_q = faces.div.due;
        dut.dv_warp_q = faces.div.warp;
        dut.dv_dest_q = faces.div.dest;
        dut.dv_mask_q = faces.div.mask;
        set_wide(dut.dv_data_q, faces.div.data);
    }

    // Presents the currently held faces for one cycle: checks the
    // REGISTERED outputs (cmt_*, was_stalled_q) against the PREVIOUS cycle's
    // winner/stall -- they were captured by that cycle's edge and must not
    // have moved since -- then checks the COMBINATIONAL outputs (gw_*, the
    // grants, wb_stall) against this cycle's independently computed winner,
    // grants the winner by clearing its held face (consume-on-take; every
    // other face holds unchanged), and advances the clock.
    void step() {
        check_input_legal(faces);
        drive();
        dut.eval();

        CHECK(dut.cmt_valid_q == prev_win.valid);
        if (prev_win.valid) {
            CHECK(dut.cmt_warp_q == prev_win.warp);
            CHECK(dut.cmt_dest_q == prev_win.dest);
            CHECK(dut.cmt_mask_q == prev_win.mask);
        }
        CHECK(dut.was_stalled_q == prev_stall);

        const Winner win = arbitrate(faces);
        const bool stall = compute_stall(faces);
        CHECK(dut.wb_stall == stall);
        // The write drive carries the §7 x0 discard: a winner with dest 0
        // (contract-violating traffic no producer legally presents) is still
        // GRANTED and still commits its cmt pulse, but drives no GPRF write.
        CHECK(dut.gw_en == (win.valid && win.dest != 0));
        if (win.valid && win.dest != 0) {
            CHECK(dut.gw_warp == win.warp);
            CHECK(dut.gw_reg == win.dest);
            CHECK(dut.gw_mask == win.mask);
            CHECK(get_wide(dut.gw_data) == win.data);
        }
        CHECK(dut.wbr_accept == win.gather);
        CHECK(dut.swb_take == win.smem);
        for (int i = 0; i < kNumFixed; i++) {
            CHECK((((dut.fx_take >> i) & 1u) != 0) == win.fixed[i]);
        }
        CHECK(dut.dv_take == win.div);

        if (win.gather) faces.gather.valid = false;
        if (win.smem) faces.smem.valid = false;
        for (int i = 0; i < kNumFixed; i++) {
            if (win.fixed[i]) faces.fixed[i].valid = false;
        }
        if (win.div) {
            faces.div.valid = false;
            faces.div.due = false;
        }

        tick();
        prev_win = win;
        prev_stall = stall;
    }
};

}  // namespace

TEST_CASE("WbArbiter: reset drives no grants and an idle port", "[rtl][wb_arbiter]") {
    Model m;
    CHECK(m.dut.cmt_valid_q == 0);
    CHECK(m.dut.was_stalled_q == 0);
    CHECK(m.dut.wb_stall == 0);
    CHECK(m.dut.gw_en == 0);
    CHECK(m.dut.wbr_accept == 0);
    CHECK(m.dut.swb_take == 0);
    CHECK(m.dut.fx_take == 0);
    CHECK(m.dut.dv_take == 0);
}

TEST_CASE("WbArbiter: each tier wins alone with correct grant and cmt timing",
          "[rtl][wb_arbiter]") {
    Rng rng(seed());

    SECTION("gather alone") {
        Model m;
        m.faces.gather = {true, 2u, 7u, 0xFFFFFFFFu, random_lanevec(rng)};
        m.step();  // gather wins this cycle
        m.step();  // idle; cmt_* now reflects the gather win
    }
    SECTION("smem alone") {
        Model m;
        m.faces.smem = {true, 3u, 9u, random_lanevec(rng)};
        m.step();
        m.step();
    }
    SECTION("fixed client 0 alone") {
        Model m;
        m.faces.fixed[0] = {true, 4u, 11u, 0x0000FFFFu, random_lanevec(rng)};
        m.step();
        m.step();
    }
    SECTION("fixed client 1 alone") {
        Model m;
        m.faces.fixed[1] = {true, 5u, 13u, 0xFF00FF00u, random_lanevec(rng)};
        m.step();
        m.step();
    }
    SECTION("fixed client 2 alone") {
        Model m;
        m.faces.fixed[2] = {true, 6u, 17u, 0x000000FFu, random_lanevec(rng)};
        m.step();
        m.step();
    }
    SECTION("divide due alone") {
        Model m;
        m.faces.div = {true, true, 1u, 19u, 0xFFFFFFFFu, random_lanevec(rng)};
        m.step();  // reserved-drain tier
        m.step();
    }
    SECTION("divide opportunistic alone") {
        Model m;
        m.faces.div = {true, false, 7u, 23u, 0xFFFFFFFFu, random_lanevec(rng)};
        m.step();  // idle-port drain, same as due since nothing else contends
        m.step();
    }
}

TEST_CASE("WbArbiter: gather beats smem without a stall; smem holds and wins next",
          "[rtl][wb_arbiter]") {
    Rng rng(seed() ^ 0xA5A5u);
    Model m;
    const LaneVec smem_data = random_lanevec(rng);
    m.faces.gather = {true, 1u, 5u, 0xFFFFFFFFu, random_lanevec(rng)};
    m.faces.smem = {true, 2u, 9u, smem_data};

    m.step();  // gather wins; gather-vs-smem alone must never stall
    CHECK_FALSE(m.dut.wb_stall);
    CHECK(m.faces.smem.valid);              // smem lost -- it must hold
    CHECK(m.faces.smem.data == smem_data);  // and hold UNCHANGED

    m.step();  // smem alone now wins; cmt_* reflects the gather win from
               // the previous cycle (checked internally)
    m.step();  // idle; cmt_* now reflects the smem win
}

TEST_CASE("WbArbiter: gather-vs-fixed stalls; fixed holds and wins once gather clears",
          "[rtl][wb_arbiter]") {
    Rng rng(seed() ^ 0x1234u);
    Model m;
    const LaneVec fixed_data = random_lanevec(rng);
    m.faces.gather = {true, 1u, 3u, 0xFFFFFFFFu, random_lanevec(rng)};
    m.faces.fixed[1] = {true, 2u, 8u, 0x0000FFFFu, fixed_data};

    m.step();  // gather takes the port; a due reserved writeback (fixed[1])
               // must hold behind it, so the stall asserts this cycle
    CHECK(m.dut.wb_stall);
    CHECK(m.faces.fixed[1].valid);
    CHECK(m.faces.fixed[1].data == fixed_data);
    // was_stalled_q is captured by the edge that just ended the stall cycle,
    // so it already reads 1 here -- this IS "one cycle after the stall
    // cycle", not the state after stepping again.
    CHECK(m.dut.was_stalled_q);

    m.faces.gather.valid = false;  // drop gather: only fixed[1] presents now
    m.step();                      // fixed[1] wins; no contention, no stall
    CHECK_FALSE(m.dut.wb_stall);

    m.step();  // was_stalled_q falls back: the fixed-alone cycle didn't stall
    CHECK_FALSE(m.dut.was_stalled_q);
}

TEST_CASE("WbArbiter: smem-vs-due-divide stalls; divide holds and wins once alone",
          "[rtl][wb_arbiter]") {
    Rng rng(seed() ^ 0x9999u);
    Model m;
    const LaneVec div_data = random_lanevec(rng);
    m.faces.smem = {true, 3u, 6u, random_lanevec(rng)};
    m.faces.div = {true, true, 4u, 12u, 0xFFFFFFFFu, div_data};

    m.step();  // smem takes the port; the due divide's reserved slot must
               // hold behind it, so the stall asserts this cycle
    CHECK(m.dut.wb_stall);
    CHECK(m.faces.div.valid);
    CHECK(m.faces.div.due);
    CHECK(m.faces.div.data == div_data);

    m.step();  // smem cleared; the still-due divide wins alone -- no LDST
               // source present, so no stall
    CHECK_FALSE(m.dut.wb_stall);
}

TEST_CASE("WbArbiter: fixed beats an opportunistic divide without a stall",
          "[rtl][wb_arbiter]") {
    Rng rng(seed() ^ 0x7777u);
    Model m;
    const LaneVec div_data = random_lanevec(rng);
    m.faces.fixed[2] = {true, 1u, 4u, 0x00FF00FFu, random_lanevec(rng)};
    m.faces.div = {true, false, 5u, 16u, 0xFFFFFFFFu, div_data};

    m.step();  // fixed[2] wins; an opportunistic (not-due) divide is not a
               // reserved-slot writeback, so it never triggers the stall
    CHECK_FALSE(m.dut.wb_stall);
    CHECK_FALSE(m.dut.dv_take);
    CHECK(m.faces.div.valid);       // the divide front stays buffered
    CHECK(m.faces.div.data == div_data);

    m.step();  // fixed cleared; the still-buffered divide wins the idle port
    CHECK_FALSE(m.dut.wb_stall);
}

TEST_CASE("WbArbiter: gather re-presenting fresh packets holds the stall for "
          "multiple cycles",
          "[rtl][wb_arbiter]") {
    Rng rng(seed() ^ 0x2222u);
    Model m;
    const LaneVec fixed_data = random_lanevec(rng);
    m.faces.fixed[0] = {true, 2u, 10u, 0xAAAAAAAAu, fixed_data};

    for (int cycle = 0; cycle < 3; cycle++) {
        // A fresh gather packet every cycle: the fixed client behind it must
        // never see a gap wide enough to win, so the stall never drops.
        m.faces.gather = {true, static_cast<uint32_t>(cycle + 1),
                           static_cast<uint32_t>(cycle + 1), 0xFFFFFFFFu,
                           random_lanevec(rng)};
        m.step();
        CHECK(m.dut.wb_stall);
        CHECK(m.faces.fixed[0].valid);
        CHECK(m.faces.fixed[0].data == fixed_data);
    }

    // No new gather packet this time: the port goes idle of LDST sources and
    // fixed[0] finally wins on what is now the 4th cycle of its wait.
    m.step();
    CHECK_FALSE(m.dut.wb_stall);
}

TEST_CASE("WbArbiter: randomized legal traffic matches the independent reference",
          "[rtl][wb_arbiter]") {
    Rng rng(seed() ^ 0xC0FFEEu);
    Model m;

    auto rand_hit = [&](uint32_t denom) { return rng.below(denom) == 0; };
    auto rand_warp = [&]() { return rng.below(static_cast<uint32_t>(kNumWarps)); };
    auto rand_dest = [&]() {
        return 1u + rng.below(static_cast<uint32_t>(kNumRegs) - 1u);  // never x0
    };
    auto rand_mask = [&]() { return rng.next(); };

    for (int cycle = 0; cycle < 2000; cycle++) {
        if (!m.faces.gather.valid && rand_hit(3)) {
            m.faces.gather = {true, rand_warp(), rand_dest(), rand_mask(),
                               random_lanevec(rng)};
        }
        if (!m.faces.smem.valid && rand_hit(3)) {
            m.faces.smem = {true, rand_warp(), rand_dest(), random_lanevec(rng)};
        }

        bool fixed_valid_now = false;
        for (int i = 0; i < kNumFixed; i++) fixed_valid_now |= m.faces.fixed[i].valid;
        const bool div_due_now = m.faces.div.valid && m.faces.div.due;
        // Never inject a fixed packet while a due divide is being held --
        // the two are mutually exclusive by the scheduler's binding bitmap.
        if (!fixed_valid_now && !div_due_now && rand_hit(3)) {
            const int idx = static_cast<int>(rng.below(static_cast<uint32_t>(kNumFixed)));
            m.faces.fixed[idx] = {true, rand_warp(), rand_dest(), rand_mask(),
                                   random_lanevec(rng)};
        }

        if (!m.faces.div.valid && rand_hit(3)) {
            fixed_valid_now = false;
            for (int i = 0; i < kNumFixed; i++) fixed_valid_now |= m.faces.fixed[i].valid;
            // Only offer "due" when no fixed client just took the slot above
            // -- a due divide can never coincide with a valid fixed client.
            const bool due = !fixed_valid_now && rand_hit(2);
            m.faces.div = {true, due, rand_warp(), rand_dest(), rand_mask(),
                            random_lanevec(rng)};
        }

        m.step();  // holds every unwon face, checks every output, ticks
    }
}

TEST_CASE("WbArbiter: an x0-dest winner is granted but drives no GPRF write",
          "[rtl][wb_arbiter]") {
    // Producers never legally present dest 0 (§4.7); the write drive's
    // per-client dest-nonzero terms are the belt-and-braces that keeps rows
    // {warp, 0} never-written even under contract-violating traffic. Each
    // client in turn presents dest 0 on a valid face: the grant fires (the
    // client is consumed), the cmt pulse commits, and gw_en stays low — a
    // gate stuck at 1, or wired to the wrong client's nonzero bit, fails
    // here and nowhere else.
    Model m;
    // Clients by index: 0 gather, 1 smem, 2..4 fixed, 5 divide.
    for (int client = 0; client < 6; client++) {
        INFO("client " << client);
        Faces& f = m.faces;
        f = Faces{};
        LaneVec junk;
        for (int i = 0; i < dispatch_tb::kLanes; i++) junk.lane[i] = 0xD00D + i;
        switch (client) {
            case 0: f.gather = {true, 2, 0, 0xFFFFFFFFu, junk}; break;
            case 1: f.smem = {true, 3, 0, junk}; break;
            case 2:
            case 3:
            case 4:
                f.fixed[client - 2] = {true, 4, 0, 0xFFFFFFFFu, junk};
                break;
            case 5: f.div = {true, true, 5, 0, 0xFFFFFFFFu, junk}; break;
        }
        m.step();   // the step's checks assert gw_en == 0 with the grant up
    }
}

