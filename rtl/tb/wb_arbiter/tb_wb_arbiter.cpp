// Smoke TB for wb_arbiter (spec §4.7, rtl/core/wb_arbiter.sv): the fixed
// single-winner priority lattice
//
//     gather-file load  >  shared-memory completion  >  reserved fixed
//     writeback (a due divide counts as fixed)  >  opportunistic divide
//     drain  >  idle
//
// over a REGISTERED-backward writeback stall.
//
// SMOKE tier plus one directed case per stall/skid mechanism (rtl/CLAUDE.md's
// settle-first rule: the winner mux is a shape a timing round could still
// move, so the full directed L1 + SVA ladder is owed at settle). The
// reference below is an INDEPENDENT restatement of the lattice, the §4.7
// stall equation and the §4.7 rank semantics, built only from the spec and
// the DUT's port contract -- never from reading wb_arbiter.sv's gate list --
// so it cannot share a mistake the RTL happens to make.
//
// THE TWO FACE DISCIPLINES the stimulus models, and why they differ:
//
//   Hold-until-take (gather, shared-memory completion, divide slot): a face
//   that loses arbitration is never cleared, so it re-presents unchanged next
//   cycle. If the DUT ever silently dropped a losing face's data instead of
//   holding it, the next cycle's win would read garbage -- the "unchanged"
//   checks below on losing faces exist to catch exactly that.
//
//   Two ranks behind ONE face (the three fixed-latency units): a fixed unit
//   keeps a result rank, overwritten on every UNFROZEN edge -- the overwrite
//   is the consume -- and a skid rank that copies it on that same edge, so
//   the skid holds exactly what the overwrite would otherwise have
//   discarded. On a frozen edge both ranks hold. The unit does the §4.7
//   selection itself and exports ONE face: `fx_*` carries the skid rank
//   while `wb_stall_q[0]` is high and the result rank while it is low. The
//   arbiter sees only that selected face, so the model below keeps both
//   ranks purely to GENERATE it -- what is driven into `fx_*` on any cycle
//   is exactly the entry the lattice is entitled to pick. A fixed grant
//   (`fx_take`) is observability only: it clears nothing, and the stimulus
//   here never treats it as a consume. A fixed client presents at most one
//   NEW result per unfrozen edge -- the §4.3 bitmap's
//   one-maturation-per-logical-cycle rule, restated at this face.
//
// THE REGISTERED SCHEDULE the checks bind to: the arbiter computes the stall
// equation `s` combinationally over its registered faces and registers it, so
// `wb_stall_q(w) = s(w-1)` and `was_frozen_q(w) = s(w-2)`. The freeze
// therefore lands on the cycle AFTER the collision -- every stall check below
// asserts the low value on the collision cycle as well as the high value on
// the next, which is what distinguishes a registered stall from a
// combinational one.
#include "catch.hpp"

// The DUT elaborates at two replica counts. WB_TB_STALL_REPL selects the arm:
// unset is the standalone default (one replica); the multi-replica arm proves
// the count is invisible to the contract -- every replica carries the same
// value on every cycle, and every check here reads the whole bank.
#ifdef WB_TB_STALL_REPL
#include "Vwb_arbiter_r3.h"
using WbDut = Vwb_arbiter_r3;
#else
#include "Vwb_arbiter.h"
using WbDut = Vwb_arbiter;
#endif

#include "dispatch_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <set>
#include <vector>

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

#ifdef WB_TB_STALL_REPL
constexpr int kStallRepl = WB_TB_STALL_REPL;
#else
constexpr int kStallRepl = 1;
#endif

constexpr uint32_t kStallAll = (1u << kStallRepl) - 1u;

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

// A lane vector whose lane 0 carries a caller-chosen identity tag, so a
// written result can be traced back to the presentation that produced it.
LaneVec tagged_lanevec(Rng& rng, uint32_t tag) {
    LaneVec v = random_lanevec(rng);
    v.lane[0] = tag;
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

// One rank of a fixed-latency unit's writeback face.
struct FixedRank {
    bool valid = false;
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t mask = 0;
    LaneVec data{};
};

// A fixed-latency unit's pair of ranks. `result` is what the unit's dispatch
// controller most recently completed; `skid` trails it by one unfrozen edge.
struct FixedUnit {
    FixedRank result;
    FixedRank skid;

    // The §4.7 rank advance, on the edge ending a cycle whose registered
    // stall read `frozen`. `incoming` is the unit's new completion for this
    // edge, if any -- at most one across all units per unfrozen edge (§4.3).
    void advance(bool frozen, const FixedRank* incoming) {
        if (frozen) return;  // a frozen edge advances neither rank
        // The skid's valid copies unconditionally; its payload only under the
        // result rank's valid, so an invalid result leaves stale payload bits
        // behind an invalid skid -- which nothing may read.
        const bool had = result.valid;
        if (had) {
            skid.warp = result.warp;
            skid.dest = result.dest;
            skid.mask = result.mask;
            skid.data = result.data;
        }
        skid.valid = had;
        result = (incoming != nullptr) ? *incoming : FixedRank{};
    }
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
    FixedUnit fixed[kNumFixed];
    DivFace div;
};

// The fixed face the lattice sees this cycle: the skid rank while the domain
// is frozen, the result rank while it is not.
const FixedRank& selected(const FixedUnit& u, bool frozen) {
    return frozen ? u.skid : u.result;
}

// The DUT's input-legality obligation (spec §4.7), stated directly on the
// ports now that the units export their selected face:
//
//     $onehot0(fx_valid)
//     (|fx_valid && dv_due_q) |-> wb_stall_q[0]
//
// The first is the binding writeback bitmap (§4.3), which admits at most one
// due maturation per LOGICAL cycle. The second is the one coincidence the
// bitmap does not exclude -- a held due on a unit's skid rank beside a divide
// that came due during the lag cycle -- which can only be presented while the
// registered stall is high. Both are read off the driven pins rather than off
// the model's ranks, so a stimulus bug that mis-selects a face is caught here
// instead of being handed to the lattice as traffic it is not contracted for.
void check_face_legal(const WbDut& dut, bool frozen) {
    const uint32_t fxv = static_cast<uint32_t>(dut.fx_valid);
    REQUIRE((fxv & (fxv - 1u)) == 0u);  // $onehot0
    if (fxv != 0u && dut.dv_valid_q != 0 && dut.dv_due_q != 0) {
        REQUIRE(frozen);
    }
    if (dut.dv_due_q != 0) {
        REQUIRE(dut.dv_valid_q != 0);  // due implies valid (restated legality)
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

// The §4.7 lattice, restated: gather beats smem beats the one valid SELECTED
// fixed client (if any) beats divide (due or opportunistic -- the two winning
// tiers only distinguish who ELSE was present, not the divide face's own
// fields).
Winner arbitrate(const Faces& f, bool frozen) {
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
        const FixedRank& r = selected(f.fixed[i], frozen);
        if (r.valid) {
            w.valid = true;
            w.fixed[i] = true;
            w.warp = r.warp;
            w.dest = r.dest;
            w.mask = r.mask;
            w.data = r.data;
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

// The §4.7 stall equation: an LDST-typed source (gather or smem) takes the
// port while a due reserved-slot writeback (a valid fixed face -- the arm is
// simply `|fx_valid`, since the units present their selected rank -- or a due
// divide) must hold. Gather-vs-smem contention alone never stalls --
// neither is a due reserved-slot writeback, and the loser simply holds
// without freezing anything. The arbiter registers this value: it is the
// freeze the domain reads on the FOLLOWING cycle.
bool compute_stall(const Faces& f, bool frozen) {
    const bool ldst_present = f.gather.valid || f.smem.valid;
    bool fixed_present = false;
    for (int i = 0; i < kNumFixed; i++) {
        fixed_present |= selected(f.fixed[i], frozen).valid;
    }
    const bool div_due = f.div.valid && f.div.due;
    return ldst_present && (fixed_present || div_due);
}

// ---- DUT driver + per-cycle checker ----------------------------------------

// What the arbiter did on one cycle, for the cycle-exact port-schedule
// assertions the directed cases make.
//
// Every field here is sampled mid-cycle, with the cycle's faces driven and
// before the edge. That is the only moment the arbiter's outputs mean what
// their names say: the edge updates the registered stall bank, and the
// combinational outputs immediately re-evaluate against the NEW bank against
// the OLD faces -- a post-edge read would report a cycle that was never
// presented. Directed cases therefore assert on this log, never on the DUT
// after a step.
struct PortRec {
    bool en = false;
    uint32_t warp = 0;
    uint32_t dest = 0;
    uint32_t tag = 0;  // data lane 0
    bool from_fixed = false;
    int fixed_idx = -1;
    uint32_t fx_take = 0;
    bool gather_grant = false;
    bool smem_grant = false;
    bool div_grant = false;
    bool frozen = false;       // the stall bank this cycle read
    bool was_frozen = false;   // the dedup rank this cycle read
};

class Model {
public:
    WbDut dut;
    Faces faces;
    Winner prev_win;
    // wb_stall_q this cycle = the equation's value from the previous cycle;
    // was_frozen_q this cycle = its value from the cycle before that.
    bool exp_stall_q = false;
    bool exp_was_frozen = false;
    int cycle = 0;
    std::vector<PortRec> port_log;
    // Coverage of the states the skid machinery exists for. A randomized
    // sweep that reaches none of them proves nothing about the skid, so the
    // sweep asserts floors on these rather than trusting the mix.
    int stall_high_cycles = 0;      // cycles the domain read the freeze
    int skid_drain_cycles = 0;      // a held result drained from the skid rank
    int skid_due_divide_cycles = 0; // skid fixed beside a due divide (D7)
    int stale_skid_cycles = 0;      // a stale copy sat beside a live result

    Model() { reset(); }

    // Holds rst_n low for two ticks (the standing reset-hold convention),
    // then settles the idle combinational outputs with rst_n high but
    // before any cycle has been presented.
    void reset() {
        faces = Faces{};
        for (int i = 0; i < kNumFixed; i++) pending_[i] = false;
        exp_stall_q = false;
        dut.rst_n = 0;
        drive();
        tick();
        tick();
        dut.rst_n = 1;
        drive();
        dut.eval();
        prev_win = Winner{};
        exp_stall_q = false;
        exp_was_frozen = false;
        cycle = 0;
        port_log.clear();
        stall_high_cycles = 0;
        skid_drain_cycles = 0;
        skid_due_divide_cycles = 0;
        stale_skid_cycles = 0;
    }

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }

    // Schedules a unit's new completion for the next unfrozen edge. At most
    // one may be outstanding across all units (§4.3: one maturation per
    // logical cycle, and an unfrozen edge is exactly one logical cycle).
    void present_fixed(int idx, const FixedRank& r) {
        for (int i = 0; i < kNumFixed; i++) REQUIRE_FALSE(pending_[i]);
        pending_[idx] = true;
        pending_rank_[idx] = r;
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

        // The units' SELECTED faces: the skid rank while the domain reads the
        // freeze, the result rank while it does not. The model keeps both
        // ranks (FixedUnit) only to compute this one face per client.
        uint32_t fx_valid = 0;
        uint32_t fx_warp = 0;
        uint32_t fx_dest = 0;
        for (int i = 0; i < kNumFixed; i++) {
            const FixedRank& h = selected(faces.fixed[i], exp_stall_q);
            if (h.valid) fx_valid |= (1u << i);
            fx_warp |= (h.warp & 0x7u) << (i * kWarpW);
            fx_dest |= (h.dest & 0x1Fu) << (i * kDestW);
            dut.fx_mask[i] = h.mask;
            for (int lane = 0; lane < kLanes; lane++) {
                dut.fx_data[i * kLanes + lane] = h.data.lane[lane];
            }
        }
        dut.fx_valid = fx_valid;
        dut.fx_warp = fx_warp;
        dut.fx_dest = fx_dest;

        dut.dv_valid_q = faces.div.valid;
        dut.dv_due_q = faces.div.due;
        dut.dv_warp_q = faces.div.warp;
        dut.dv_dest_q = faces.div.dest;
        dut.dv_mask_q = faces.div.mask;
        set_wide(dut.dv_data_q, faces.div.data);
    }

    // Presents the currently held faces for one cycle: checks the REGISTERED
    // outputs (cmt_*, wb_stall_q, was_frozen_q) against the equation values
    // captured by the previous edges, then checks the COMBINATIONAL outputs
    // (gw_*, the grants) against this cycle's independently computed winner,
    // consumes the hold-until-take faces the winner took, advances the fixed
    // units' two ranks per the freeze this cycle carried, and ticks.
    void step() {
        INFO("cycle " << cycle);
        drive();
        dut.eval();
        check_face_legal(dut, exp_stall_q);

        CHECK(dut.cmt_valid_q == prev_win.valid);
        if (prev_win.valid) {
            CHECK(dut.cmt_warp_q == prev_win.warp);
            CHECK(dut.cmt_dest_q == prev_win.dest);
            CHECK(dut.cmt_mask_q == prev_win.mask);
        }
        // Every replica of the stall bank carries the same value on every
        // cycle, so the whole bank is compared against one expected bit --
        // the replica count is invisible to the contract.
        CHECK(static_cast<uint32_t>(dut.wb_stall_q) ==
              (exp_stall_q ? kStallAll : 0u));
        CHECK(dut.was_frozen_q == exp_was_frozen);

        const Winner win = arbitrate(faces, exp_stall_q);
        const bool stall = compute_stall(faces, exp_stall_q);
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

        PortRec rec;
        rec.en = dut.gw_en != 0;
        rec.warp = win.warp;
        rec.dest = win.dest;
        rec.tag = win.data.lane[0];
        for (int i = 0; i < kNumFixed; i++) {
            if (win.fixed[i]) {
                rec.from_fixed = true;
                rec.fixed_idx = i;
            }
        }
        rec.fx_take = dut.fx_take;
        rec.gather_grant = dut.wbr_accept != 0;
        rec.smem_grant = dut.swb_take != 0;
        rec.div_grant = dut.dv_take != 0;
        rec.frozen = (static_cast<uint32_t>(dut.wb_stall_q) & 1u) != 0;
        rec.was_frozen = dut.was_frozen_q != 0;
        port_log.push_back(rec);
        if (exp_stall_q) stall_high_cycles++;
        if (rec.from_fixed && exp_stall_q) skid_drain_cycles++;
        for (int i = 0; i < kNumFixed; i++) {
            if (exp_stall_q && faces.fixed[i].skid.valid && faces.div.valid &&
                faces.div.due) {
                skid_due_divide_cycles++;
            }
            if (!exp_stall_q && faces.fixed[i].skid.valid) stale_skid_cycles++;
        }

        // Hold-until-take faces clear on their grant; the fixed faces do not
        // -- their ranks move on the edge below, grant or no grant.
        if (win.gather) faces.gather.valid = false;
        if (win.smem) faces.smem.valid = false;
        if (win.div) {
            faces.div.valid = false;
            faces.div.due = false;
        }

        tick();

        for (int i = 0; i < kNumFixed; i++) {
            faces.fixed[i].advance(exp_stall_q,
                                   pending_[i] ? &pending_rank_[i] : nullptr);
            if (!exp_stall_q) pending_[i] = false;
        }

        prev_win = win;
        exp_was_frozen = exp_stall_q;
        exp_stall_q = stall;
        cycle++;
    }

private:
    bool pending_[kNumFixed] = {false, false, false};
    FixedRank pending_rank_[kNumFixed];
};

FixedRank make_fixed(uint32_t warp, uint32_t dest, uint32_t mask,
                     const LaneVec& data) {
    FixedRank r;
    r.valid = true;
    r.warp = warp;
    r.dest = dest;
    r.mask = mask;
    r.data = data;
    return r;
}

}  // namespace

TEST_CASE("WbArbiter: reset drives no grants, an idle port and a clear stall bank",
          "[rtl][wb_arbiter]") {
    Model m;
    CHECK(m.dut.cmt_valid_q == 0);
    CHECK(static_cast<uint32_t>(m.dut.wb_stall_q) == 0u);
    CHECK(m.dut.was_frozen_q == 0);
    CHECK(m.dut.gw_en == 0);
    CHECK(m.dut.wbr_accept == 0);
    CHECK(m.dut.swb_take == 0);
    CHECK(m.dut.fx_take == 0);
    CHECK(m.dut.dv_take == 0);
}

TEST_CASE("WbArbiter: reset clears a raised stall bank and both history ranks",
          "[rtl][wb_arbiter]") {
    // The stall bank, its dedup rank and the committed pulse are the flops
    // the freeze contract rests on, so each must come out of reset low from
    // ANY state -- not just from power-up. The scenario raises all three,
    // then asserts reset while the collision is still being driven: a
    // missing reset term shows up as a bank that stays high, which would
    // freeze the whole domain out of reset.
    Rng rng(seed() ^ 0xBEEFu);
    Model m;
    m.faces.fixed[0].result =
        make_fixed(2u, 8u, 0xFFFFFFFFu, random_lanevec(rng));
    // A fresh gather packet on both cycles keeps the equation asserted, so
    // every one of the three flops is high at the edge reset arrives on.
    for (int i = 0; i < 2; i++) {
        m.faces.gather = {true, 1u, 3u, 0xFFFFFFFFu, random_lanevec(rng)};
        m.step();
    }
    REQUIRE(m.port_log[1].frozen);  // the bank
    REQUIRE(m.port_log[1].en);      // and the committed pulse are armed

    m.dut.rst_n = 0;
    m.tick();
    m.dut.eval();
    CHECK(static_cast<uint32_t>(m.dut.wb_stall_q) == 0u);
    CHECK(m.dut.was_frozen_q == 0);
    CHECK(m.dut.cmt_valid_q == 0);
    // ... and stays clear while reset is held, with the collision still on
    // the faces.
    m.tick();
    m.dut.eval();
    CHECK(static_cast<uint32_t>(m.dut.wb_stall_q) == 0u);
    CHECK(m.dut.was_frozen_q == 0);
    CHECK(m.dut.cmt_valid_q == 0);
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
        m.faces.fixed[0].result =
            make_fixed(4u, 11u, 0x0000FFFFu, random_lanevec(rng));
        m.step();
        m.step();
    }
    SECTION("fixed client 1 alone") {
        Model m;
        m.faces.fixed[1].result =
            make_fixed(5u, 13u, 0xFF00FF00u, random_lanevec(rng));
        m.step();
        m.step();
    }
    SECTION("fixed client 2 alone") {
        Model m;
        m.faces.fixed[2].result =
            make_fixed(6u, 17u, 0x000000FFu, random_lanevec(rng));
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

TEST_CASE("WbArbiter: LDST-vs-LDST contention never freezes the domain",
          "[rtl][wb_arbiter]") {
    // Neither LDST-typed source is a due reserved-slot writeback, so the
    // loser-holds mechanic absorbs the conflict without asserting the stall.
    // The check spans the following cycle as well: with a registered stall a
    // spurious assertion shows up one cycle late, so reading only the
    // collision cycle would miss it entirely.
    Rng rng(seed() ^ 0xA5A5u);
    Model m;
    const LaneVec smem_data = random_lanevec(rng);
    m.faces.gather = {true, 1u, 5u, 0xFFFFFFFFu, random_lanevec(rng)};
    m.faces.smem = {true, 2u, 9u, smem_data};

    m.step();  // cycle 0: gather wins
    CHECK(m.faces.smem.valid);              // smem lost -- it must hold
    CHECK(m.faces.smem.data == smem_data);  // and hold UNCHANGED
    m.step();  // cycle 1: smem alone now wins
    m.step();  // cycle 2: idle -- a freeze from cycle 0 would have landed by now
    m.step();  // cycle 3

    for (int c = 0; c < 4; c++) {
        INFO("cycle " << c);
        CHECK_FALSE(m.port_log[c].frozen);
        CHECK_FALSE(m.port_log[c].was_frozen);
    }
    CHECK(m.port_log[0].gather_grant);
    CHECK(m.port_log[1].smem_grant);
}

TEST_CASE("WbArbiter: gather-vs-fixed freezes the NEXT cycle and the loser "
          "drains from the skid rank",
          "[rtl][wb_arbiter]") {
    Rng rng(seed() ^ 0x1234u);
    Model m;
    const LaneVec fixed_data = tagged_lanevec(rng, 0xA0000001u);
    m.faces.gather = {true, 1u, 3u, 0xFFFFFFFFu, random_lanevec(rng)};
    m.faces.fixed[1].result = make_fixed(2u, 8u, 0x0000FFFFu, fixed_data);

    // Cycle 0: gather takes the port while a due reserved writeback holds.
    m.step();

    // The edge ending cycle 0 was unfrozen, so the preempted result moved to
    // the skid rank and the result rank took its (absent) successor.
    CHECK(m.faces.fixed[1].skid.valid);
    CHECK(m.faces.fixed[1].skid.data == fixed_data);
    CHECK_FALSE(m.faces.fixed[1].result.valid);

    // Cycle 1: the freeze lands. The LDST source has released the port, so
    // the held loser drains -- the unit is presenting its skid rank, which is
    // the only entry that may reach this face while frozen.
    m.faces.gather.valid = false;
    m.step();
    m.step();  // cycle 2
    m.step();  // cycle 3

    // The equation was true on cycle 0, but the freeze is REGISTERED: the
    // bank reads low on the collision cycle and high on the one after. A
    // combinational stall would put the high cycle at 0 and nothing at 1.
    CHECK_FALSE(m.port_log[0].frozen);
    CHECK(m.port_log[1].frozen);
    CHECK_FALSE(m.port_log[2].frozen);
    // was_frozen_q is the same bit one further rank back.
    CHECK_FALSE(m.port_log[0].was_frozen);
    CHECK_FALSE(m.port_log[1].was_frozen);
    CHECK(m.port_log[2].was_frozen);
    CHECK_FALSE(m.port_log[3].was_frozen);

    CHECK(m.port_log[0].gather_grant);
    CHECK(m.port_log[0].fx_take == 0);  // the held result is NOT written yet
    CHECK(m.port_log[1].en);
    CHECK(m.port_log[1].dest == 8u);
    CHECK(m.port_log[1].tag == 0xA0000001u);
    CHECK(m.port_log[1].fixed_idx == 1);
    CHECK_FALSE(m.port_log[2].en);  // and nothing drains twice
    CHECK_FALSE(m.port_log[3].en);
}

TEST_CASE("WbArbiter: smem-vs-due-divide freezes the next cycle; the divide "
          "drains while frozen",
          "[rtl][wb_arbiter]") {
    // The divide's completion slot clears on its grant even while the domain
    // is frozen (draining is the arbiter's work, not the domain's), so
    // dv_take legally coincides with a high stall bank. If the grant were
    // gated on the freeze, the divide would sit until the thaw and this
    // cycle-exact schedule would slip by one.
    Rng rng(seed() ^ 0x9999u);
    Model m;
    const LaneVec div_data = tagged_lanevec(rng, 0xD1D1D1D1u);
    m.faces.smem = {true, 3u, 6u, random_lanevec(rng)};
    m.faces.div = {true, true, 4u, 12u, 0xFFFFFFFFu, div_data};

    m.step();  // cycle 0: smem takes the port, the due divide holds
    CHECK(m.faces.div.valid);
    CHECK(m.faces.div.due);
    CHECK(m.faces.div.data == div_data);

    m.step();  // cycle 1: frozen, no LDST source, no live skid -> divide wins
    m.step();  // cycle 2: idle

    CHECK_FALSE(m.port_log[0].frozen);  // registered: not on the collision
    CHECK(m.port_log[0].smem_grant);
    CHECK_FALSE(m.port_log[0].div_grant);  // the divide is NOT drained early

    CHECK(m.port_log[1].frozen);
    CHECK(m.port_log[1].div_grant);  // the grant lands ON the frozen cycle
    CHECK(m.port_log[1].en);
    CHECK(m.port_log[1].dest == 12u);
    CHECK(m.port_log[1].tag == 0xD1D1D1D1u);

    CHECK_FALSE(m.port_log[2].frozen);
    CHECK(m.port_log[2].was_frozen);
    CHECK_FALSE(m.port_log[2].en);
}

TEST_CASE("WbArbiter: fixed beats an opportunistic divide and never freezes",
          "[rtl][wb_arbiter]") {
    Rng rng(seed() ^ 0x7777u);
    Model m;
    const LaneVec div_data = random_lanevec(rng);
    m.faces.fixed[2].result =
        make_fixed(1u, 4u, 0x00FF00FFu, random_lanevec(rng));
    m.faces.div = {true, false, 5u, 16u, 0xFFFFFFFFu, div_data};

    m.step();  // cycle 0: fixed[2] wins; a not-due divide is not a
               // reserved-slot writeback, so the equation stays false
    CHECK(m.faces.div.valid);  // the divide front stays buffered
    CHECK(m.faces.div.data == div_data);

    m.step();  // cycle 1: the still-buffered divide wins the idle port
    m.step();  // cycle 2
    m.step();  // cycle 3

    CHECK_FALSE(m.port_log[0].div_grant);
    CHECK(m.port_log[0].fx_take == (1u << 2));
    CHECK(m.port_log[1].div_grant);
    CHECK(m.port_log[1].dest == 16u);
    for (int c = 0; c < 4; c++) {
        INFO("cycle " << c);
        CHECK_FALSE(m.port_log[c].frozen);  // no cycle here may ever freeze
        CHECK_FALSE(m.port_log[c].was_frozen);
    }
}

TEST_CASE("WbArbiter: a gather stream holds the freeze across consecutive cycles",
          "[rtl][wb_arbiter]") {
    Rng rng(seed() ^ 0x2222u);
    Model m;
    const LaneVec fixed_data = tagged_lanevec(rng, 0xF1F1F1F1u);
    m.faces.fixed[0].result = make_fixed(2u, 10u, 0xAAAAAAAAu, fixed_data);

    // A fresh gather packet every cycle: the held fixed result never sees a
    // gap wide enough to win, so the equation re-asserts off the skid rank
    // and the bank never falls.
    for (int i = 0; i < 3; i++) {
        m.faces.gather = {true, static_cast<uint32_t>(i + 1),
                          static_cast<uint32_t>(i + 1), 0xFFFFFFFFu,
                          random_lanevec(rng)};
        m.step();
    }
    CHECK_FALSE(m.port_log[0].frozen);  // the freeze lands one cycle after
    CHECK(m.port_log[1].frozen);        // the collision and then stays up
    CHECK(m.port_log[2].frozen);

    // No new gather packet: the port goes LDST-free while still frozen, so
    // the held result drains from the skid rank.
    m.step();
    // The unit's skid rank still holds the entry on the next cycle (a frozen
    // edge advanced nothing), but the domain has thawed, so the face it
    // presents is the empty result rank. A second drain here would be a
    // duplicate writeback.
    CHECK(m.faces.fixed[0].skid.valid);
    m.step();

    CHECK(m.port_log[3].frozen);
    CHECK(m.port_log[3].en);
    CHECK(m.port_log[3].tag == 0xF1F1F1F1u);
    CHECK_FALSE(m.port_log[4].frozen);
    CHECK_FALSE(m.port_log[4].en);
    CHECK(m.port_log[4].fx_take == 0);
}

TEST_CASE("WbArbiter: the held loser drains from the skid rank and its "
          "successor from the result rank on the cycle after",
          "[rtl][wb_arbiter]") {
    // The port schedule under a freeze must be cycle-for-cycle what an
    // immediately consumed stall gives: collision at cycle 0, the held loser
    // at cycle 1, its successor at cycle 2. The successor matures during the
    // lag cycle -- the exact entry the result rank's overwrite would have
    // discarded without a skid.
    Rng rng(seed() ^ 0x3131u);
    Model m;
    const LaneVec a_data = tagged_lanevec(rng, 0xAAAA0001u);
    const LaneVec b_data = tagged_lanevec(rng, 0xBBBB0002u);
    m.faces.fixed[0].result = make_fixed(2u, 11u, 0xFFFFFFFFu, a_data);
    m.faces.gather = {true, 1u, 21u, 0xFFFFFFFFu, random_lanevec(rng)};
    // B completes on the edge ending cycle 0 -- the unit is not yet frozen.
    m.present_fixed(0, make_fixed(3u, 12u, 0x0000FFFFu, b_data));

    m.step();  // cycle 0: gather takes the port, A is preempted
    m.faces.gather.valid = false;
    m.step();  // cycle 1: frozen, A drains from the skid rank
    m.step();  // cycle 2: thawed, B drains from the result rank
    m.step();  // cycle 3: idle

    CHECK(m.port_log[0].en);
    CHECK(m.port_log[0].dest == 21u);       // the gather, not A
    CHECK_FALSE(m.port_log[0].from_fixed);  // A is NOT written on cycle 0

    CHECK(m.port_log[1].en);
    CHECK(m.port_log[1].tag == 0xAAAA0001u);  // A, from the skid rank
    CHECK(m.port_log[1].dest == 11u);
    CHECK(m.port_log[1].frozen);

    CHECK(m.port_log[2].en);
    CHECK(m.port_log[2].tag == 0xBBBB0002u);  // B, from the result rank
    CHECK(m.port_log[2].dest == 12u);
    CHECK_FALSE(m.port_log[2].frozen);

    CHECK_FALSE(m.port_log[3].en);  // and neither entry drains twice
}

TEST_CASE("WbArbiter: alternating LDST presence writes every fixed result "
          "exactly once, in order",
          "[rtl][wb_arbiter]") {
    // The 1-0-1 pattern: an LDST-typed source present on every unfrozen
    // cycle, absent on every frozen one, with a fixed unit completing a new
    // result on every unfrozen edge. Each result is preempted on its
    // presentation cycle and drains from the skid rank on the frozen cycle
    // that follows, while its successor is already sitting in the result
    // rank. Nothing may be lost (the overwrite must not discard an
    // unconsumed entry) and nothing duplicated (a stale skid must not be
    // re-selected).
    Rng rng(seed() ^ 0x4242u);
    Model m;
    constexpr int kResults = 6;

    m.faces.fixed[1].result =
        make_fixed(1u, 5u, 0xFFFFFFFFu, tagged_lanevec(rng, 0x7000u));
    std::vector<uint32_t> injected;
    injected.push_back(0x7000u);

    for (int i = 1; i <= kResults; i++) {
        // Unfrozen cycle: an LDST source preempts the result rank, and the
        // unit completes its next result on this edge.
        REQUIRE_FALSE(m.exp_stall_q);
        m.faces.gather = {true, 2u, 20u, 0xFFFFFFFFu, random_lanevec(rng)};
        const uint32_t tag = 0x7000u + static_cast<uint32_t>(i);
        m.present_fixed(1, make_fixed(1u, 5u + static_cast<uint32_t>(i),
                                      0xFFFFFFFFu, tagged_lanevec(rng, tag)));
        injected.push_back(tag);
        m.step();

        // Frozen cycle: no LDST source, so the held result drains from the
        // skid rank. The edge is frozen, so both ranks hold.
        REQUIRE(m.exp_stall_q);
        m.step();
    }
    m.step();  // one unfrozen cycle to retire the last result rank entry
    m.step();

    std::vector<uint32_t> written;
    for (const PortRec& r : m.port_log) {
        if (r.en && r.from_fixed) written.push_back(r.tag);
    }
    // Every injected result appears exactly once, in presentation order.
    REQUIRE(written.size() == injected.size());
    for (size_t i = 0; i < injected.size(); i++) {
        CHECK(written[i] == injected[i]);
    }
    CHECK(m.stall_high_cycles > 0);
}

TEST_CASE("WbArbiter: a skid-held fixed drains before a divide that came due "
          "in the lag cycle",
          "[rtl][wb_arbiter]") {
    // The one coincidence the writeback bitmap does not exclude: while the
    // domain is frozen, the skid rank presents a held due fixed writeback
    // beside a divide whose reserved slot arrived during the lag cycle. The
    // lattice resolves it with no new rule -- fixed first, the divide on the
    // next port-free cycle, whose result rank is empty by construction (that
    // cycle is the divide's own logical slot).
    Rng rng(seed() ^ 0x5151u);
    Model m;
    const LaneVec fx_data = tagged_lanevec(rng, 0xF0F00001u);
    const LaneVec dv_data = tagged_lanevec(rng, 0xD0D00002u);
    m.faces.fixed[2].result = make_fixed(4u, 14u, 0xFFFFFFFFu, fx_data);
    m.faces.gather = {true, 0u, 22u, 0xFFFFFFFFu, random_lanevec(rng)};

    m.step();  // cycle 0: gather preempts the fixed result

    // The divide's reserved slot arrives during the lag cycle, and the LDST
    // source releases the port.
    m.faces.gather.valid = false;
    m.faces.div = {true, true, 5u, 15u, 0xFFFFFFFFu, dv_data};

    m.step();  // cycle 1: frozen; skid fixed + due divide coincide, fixed wins
    CHECK(m.faces.div.valid);  // the divide holds its slot
    CHECK(m.faces.div.due);

    m.step();  // cycle 2: thawed onto an empty result rank -- the divide wins
    m.step();  // cycle 3

    CHECK_FALSE(m.port_log[0].frozen);
    CHECK(m.port_log[1].frozen);
    CHECK(m.port_log[1].tag == 0xF0F00001u);
    CHECK(m.port_log[1].from_fixed);
    CHECK_FALSE(m.port_log[1].div_grant);  // the divide waits its turn

    CHECK_FALSE(m.port_log[2].frozen);
    CHECK(m.port_log[2].en);
    CHECK(m.port_log[2].div_grant);
    CHECK(m.port_log[2].tag == 0xD0D00002u);
    CHECK(m.port_log[2].dest == 15u);

    CHECK_FALSE(m.port_log[3].en);  // neither entry drains twice
}

TEST_CASE("WbArbiter: an entry already written never reaches the port twice",
          "[rtl][wb_arbiter]") {
    // Consuming the result rank on an unfrozen cycle leaves a copy of the
    // already-written entry in the unit's skid rank on the next cycle. That
    // cycle cannot be frozen -- taking the result rank means no LDST source
    // took the port -- so the unit presents its result rank and the stale
    // copy never appears at this face at all. What the arbiter owes is that
    // an EMPTY face is granted nothing and asserts nothing: a lattice arm
    // that ORed a remembered valid, or a stall term that read anything but
    // this cycle's face, would write the entry a second time here.
    Rng rng(seed() ^ 0x6161u);

    SECTION("an empty face after a drain leaves the port idle") {
        Model m;
        m.faces.fixed[0].result =
            make_fixed(3u, 9u, 0xFFFFFFFFu, tagged_lanevec(rng, 0x5A5A0001u));
        m.step();  // cycle 0: the result rank drains
        CHECK(m.port_log[0].en);
        CHECK(m.port_log[0].tag == 0x5A5A0001u);

        // Cycle 1: the unit's skid rank holds the stale copy, its result rank
        // is empty, and the domain is unfrozen -- so the face is empty.
        // Nothing may be granted or written.
        CHECK(m.faces.fixed[0].skid.valid);
        CHECK_FALSE(m.faces.fixed[0].result.valid);
        m.step();
        REQUIRE(m.dut.fx_valid == 0u);   // the face this cycle presented
        CHECK_FALSE(m.port_log[1].frozen);
        CHECK_FALSE(m.port_log[1].en);
        CHECK(m.port_log[1].fx_take == 0);
    }

    SECTION("a fresh result reaches the port while a stale copy sits behind it") {
        Model m;
        m.faces.fixed[0].result =
            make_fixed(3u, 9u, 0xFFFFFFFFu, tagged_lanevec(rng, 0x5A5A0003u));
        m.present_fixed(0, make_fixed(4u, 19u, 0x00FF00FFu,
                                      tagged_lanevec(rng, 0x5A5A0004u)));
        m.step();  // cycle 0: the result rank drains; its successor arrives

        // Cycle 1: stale copy in the skid rank, fresh successor in the result
        // rank, domain unfrozen -- the successor is the face, and it is the
        // successor's tag that must reach the port.
        CHECK(m.faces.fixed[0].skid.valid);
        CHECK(m.faces.fixed[0].result.valid);
        m.step();
        CHECK(m.port_log[1].en);
        CHECK(m.port_log[1].tag == 0x5A5A0004u);
        CHECK(m.port_log[1].dest == 19u);
    }

    SECTION("an empty face is not a due writeback and asserts no freeze") {
        // The stall equation reads this cycle's face and nothing else. With
        // only a stale copy behind an empty result rank the face is empty, so
        // an LDST source takes an uncontested port -- nothing is due, and
        // nothing may freeze.
        Model m;
        m.faces.fixed[0].result =
            make_fixed(3u, 9u, 0xFFFFFFFFu, tagged_lanevec(rng, 0x5A5A0005u));
        m.step();  // cycle 0: the result rank drains
        m.faces.gather = {true, 1u, 25u, 0xFFFFFFFFu, random_lanevec(rng)};
        m.step();  // cycle 1: gather alone against a stale skid copy
        m.step();  // cycle 2: the freeze would land here if it were asserted
        m.step();  // cycle 3
        CHECK(m.port_log[1].dest == 25u);
        CHECK_FALSE(m.port_log[2].frozen);
        CHECK_FALSE(m.port_log[3].was_frozen);
    }
}

TEST_CASE("WbArbiter: randomized legal traffic matches the independent reference",
          "[rtl][wb_arbiter]") {
    // Legality is maintained by modelling the two things the scheduler
    // guarantees the arbiter: LOGICAL time, which advances only on an
    // unfrozen cycle, and the binding writeback bitmap, which books each
    // logical cycle to at most one due maturation (a fixed unit's completion
    // or the divide's reserved slot).
    Rng rng(seed() ^ 0xC0FFEEu);
    Model m;

    auto rand_hit = [&](uint32_t denom) { return rng.below(denom) == 0; };
    auto rand_warp = [&]() { return rng.below(static_cast<uint32_t>(kNumWarps)); };
    auto rand_dest = [&]() {
        return 1u + rng.below(static_cast<uint32_t>(kNumRegs) - 1u);  // never x0
    };
    auto rand_mask = [&]() { return rng.next(); };

    int logical = 0;
    std::set<int> booked;
    int div_slot = -1;
    uint32_t next_tag = 1;
    std::deque<uint32_t> injected;
    std::vector<uint32_t> written;

    for (int i = 0; i < 4000; i++) {
        if (!m.faces.gather.valid && rand_hit(3)) {
            m.faces.gather = {true, rand_warp(), rand_dest(), rand_mask(),
                              random_lanevec(rng)};
        }
        if (!m.faces.smem.valid && rand_hit(3)) {
            m.faces.smem = {true, rand_warp(), rand_dest(), random_lanevec(rng)};
        }

        // A fixed unit may complete only on an unfrozen edge, and its result
        // is due on the logical cycle that edge opens.
        if (!m.exp_stall_q && rand_hit(2) && booked.count(logical + 1) == 0) {
            booked.insert(logical + 1);
            const int idx = static_cast<int>(rng.below(static_cast<uint32_t>(kNumFixed)));
            const uint32_t tag = next_tag++;
            m.present_fixed(idx, make_fixed(rand_warp(), rand_dest(), rand_mask(),
                                            tagged_lanevec(rng, tag)));
            injected.push_back(tag);
        }

        // The divide buffers its result early and becomes due when logical
        // time reaches the slot the bitmap reserved for it. Until then it is
        // an opportunistic drain candidate.
        if (!m.faces.div.valid && div_slot < 0 && rand_hit(6)) {
            const int slot = logical + 1 + static_cast<int>(rng.below(4));
            if (booked.count(slot) == 0) {
                booked.insert(slot);
                div_slot = slot;
                m.faces.div = {true, false, rand_warp(), rand_dest(), rand_mask(),
                               random_lanevec(rng)};
            }
        }
        if (m.faces.div.valid && div_slot >= 0 && logical >= div_slot) {
            m.faces.div.due = true;
        }
        if (!m.faces.div.valid) div_slot = -1;

        const bool unfrozen = !m.exp_stall_q;
        m.step();
        if (unfrozen) logical++;

        const PortRec& r = m.port_log.back();
        if (r.en && r.from_fixed) written.push_back(r.tag);
    }

    // Every fixed result reaches the port exactly once and in order: the
    // written sequence is a prefix of the injected one, and at most the two
    // ranks' worth may still be in flight at the end.
    REQUIRE(written.size() <= injected.size());
    for (size_t i = 0; i < written.size(); i++) {
        CHECK(written[i] == injected[i]);
    }
    CHECK(injected.size() - written.size() <= 2u);
    // Coverage floors: the sweep must actually have reached the states the
    // skid machinery exists for, or a passing run proves nothing about it.
    // The floors are well under the measured mix so an unrelated change to
    // the injection rates cannot silently hollow the case out.
    CHECK(m.stall_high_cycles > 200);
    CHECK(m.skid_drain_cycles > 50);       // held results draining from skid
    CHECK(m.skid_due_divide_cycles > 5);   // the skid-vs-due-divide boundary
    CHECK(m.stale_skid_cycles > 100);      // stale copies beside live ranks
    CHECK(written.size() > 100u);
}

TEST_CASE("WbArbiter: an x0-dest winner is granted but drives no GPRF write",
          "[rtl][wb_arbiter]") {
    // Producers never legally present dest 0 (§4.7); the write drive's
    // per-client dest-nonzero terms are the belt-and-braces that keeps rows
    // {warp, 0} never-written even under contract-violating traffic. Each
    // client in turn presents dest 0 on a valid face -- both fixed ranks
    // included, since each carries its own nonzero term: the grant fires, the
    // cmt pulse commits, and gw_en stays low. A gate stuck at 1, or wired to
    // the wrong client's nonzero bit, fails here and nowhere else.
    LaneVec junk;
    for (int i = 0; i < kLanes; i++) junk.lane[i] = 0xD00D + i;

    SECTION("result-rank faces") {
        Model m;
        // Clients by index: 0 gather, 1 smem, 2..4 fixed, 5 divide.
        for (int client = 0; client < 6; client++) {
            INFO("client " << client);
            m.reset();
            Faces& f = m.faces;
            switch (client) {
                case 0: f.gather = {true, 2, 0, 0xFFFFFFFFu, junk}; break;
                case 1: f.smem = {true, 3, 0, junk}; break;
                case 2:
                case 3:
                case 4:
                    f.fixed[client - 2].result =
                        make_fixed(4, 0, 0xFFFFFFFFu, junk);
                    break;
                case 5: f.div = {true, true, 5, 0, 0xFFFFFFFFu, junk}; break;
            }
            m.step();  // the step's checks assert gw_en == 0 with the grant up
        }
    }

    SECTION("an x0 entry held over a stall boundary") {
        // A unit presents its skid rank only while frozen, so this x0 entry
        // reaches the face through a real preemption -- the grant path on a
        // frozen cycle, which the result-rank section never exercises.
        for (int idx = 0; idx < kNumFixed; idx++) {
            INFO("fixed client " << idx);
            Model m;
            m.faces.fixed[idx].result = make_fixed(4, 0, 0xFFFFFFFFu, junk);
            m.faces.gather = {true, 1, 7, 0xFFFFFFFFu, junk};
            m.step();  // cycle 0: gather preempts the x0 fixed entry
            m.faces.gather.valid = false;
            m.step();  // cycle 1: frozen, the x0 entry is granted from the
                       // skid rank and still drives no write
            CHECK(m.port_log[1].frozen);
            CHECK(m.port_log[1].fx_take == (1u << idx));
            CHECK_FALSE(m.port_log[1].en);
        }
    }
}

#ifdef WB_TB_STALL_REPL
TEST_CASE("WbArbiter: every stall replica carries the same value every cycle",
          "[rtl][wb_arbiter]") {
    // The replica count is a fan-out split at the source, not a contract
    // change: all STALL_REPL bits share one D input and one reset, so the
    // bank reads all-zero or all-ones on every cycle. Model::step() compares
    // the whole bank against one expected bit on every cycle of every case
    // above; this case exists to state the claim and to drive a stretch that
    // toggles the bank in both directions.
    static_assert(kStallRepl > 1, "the replica arm needs more than one bit");
    Rng rng(seed() ^ 0x8181u);
    Model m;
    m.faces.fixed[0].result =
        make_fixed(2u, 10u, 0xFFFFFFFFu, random_lanevec(rng));
    m.faces.gather = {true, 1u, 3u, 0xFFFFFFFFu, random_lanevec(rng)};
    m.step();
    m.faces.gather.valid = false;
    m.step();
    m.step();
    CHECK_FALSE(m.port_log[0].frozen);
    CHECK(m.port_log[1].frozen);
    CHECK_FALSE(m.port_log[2].frozen);
}
#endif
