// Shared L1 scenario suite for rtl/core/tensor_stage.sv, templated on the
// Verilated model class so one suite runs against every parameterization — and
// against the deliberately broken copies in tb/tensor_stage/mutants/, which is
// what turns "the suite passes" into "the suite would have caught this".
//
// REFERENCE MODEL. tensor_stage_model.h, the contract restated. Nothing here is
// derived from the DUT's observed behavior. Two scenarios go further and pin an
// EXPLICIT expected sequence written straight from spec section 4.6.1's pinned
// fill read order and from isa.h's tensor_tile_row_addr(), so the pinned order
// and the un-permutation are checked against the spec text and the sim's own
// authority rather than against the model alone.
//
// TWO OUTPUT GROUPS, TWO SAMPLING POINTS. Every cycle applies its inputs and
// evaluates at the low clock phase. There:
//   - the REGISTERED group (smem_owned_q, the activation read-out data port and
//     its valid, burst_data_valid_q) must not have moved — both backward inputs
//     (str_take COMBINATIONAL, stall REGISTERED backward off the arbiter) and
//     the whole read-out index port are levels read DURING the cycle, so this
//     is the half of the contract that says they may not reach a flop output
//     without an edge. After the edge the weight planes are compared too, row
//     by row wherever the reference knows the row's fill;
//   - the SHOW-AHEAD / BACKWARD group (str_*, smem_rd_en / smem_rd_addr,
//     smem_req, seq_take, smem_acquire) is sampled and compared, because that
//     phase IS the cycle it is presented during.
//
// THE READ-OUT IS THREE CYCLES. An index driven during cycle X is answered on
// the port during cycle X + rd_lead — the offset the stream sequencer's
// S - rd_lead index lead exists for. The harness samples the flops AFTER an
// edge, so what it holds once cycle X + rd_lead - 1 has been driven is the
// port's value during X + rd_lead: a scenario that drives index i on its i-th
// driven cycle reads row i - (rd_lead - 1) back after that cycle.
//
// THE FILL DECISION IS PIPELINED. An op is ADMITTED (seq_take) on one cycle and
// its fill presents its FIRST scratchpad read on the next, so a decide cycle
// carries a take and no read at all. Every read address from then on comes from
// the descriptor the decide cycle captured.
//
// THE SCRATCHPAD MODEL. A seeded byte-addressed memory plus one freeze-aware
// read-data register: an address presented on cycle k is answered on k+1, and a
// frozen cycle holds both (the banks are frozen by the same global wire the
// unit is, which is the assumption the unit's header names). The bytes are a
// function of the SMEM BYTE ADDRESS alone, so the tile a scenario expects and
// the bytes the DUT is driven with agree by construction.
//
// INTERFACE LEGALITY. Straddling operand bases, a take with no admitted view, a
// TMEMLD take without a committed grant, and a read aimed at a slot no fill has
// loaded are undefined by the contract. The harness refuses to drive any of
// them — a scenario that tries is a bug in the scenario and is reported as one.
#ifndef RTL_TB_TENSOR_STAGE_TB_TENSOR_STAGE_COMMON_H_
#define RTL_TB_TENSOR_STAGE_TB_TENSOR_STAGE_COMMON_H_

#include "catch.hpp"
#include "verilated.h"

#include "fifo_tb_common.h"
#include "stall_pin.h"
#include "tensor_stage_model.h"

#include "gpu_sim/isa.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace tensor_stage_tb {

using fifo_tb::Rng;
using fifo_tb::seed_from_env;
using fifo_tb::soak_scale;

// What a soak sweep must have REACHED for its pass to mean anything. A sweep
// that never ran a fill, never read and never froze burned cycles without
// visiting the corners it exists for.
struct Coverage {
    uint64_t reads = 0;
    uint64_t fills = 0;
    uint64_t frozen = 0;
    uint64_t takes = 0;
};

// ---------------------------------------------------------------------------
// The scratchpad the streamer reads
// ---------------------------------------------------------------------------

// byte(addr) = f(seed, addr). Address-keyed rather than sequence-keyed is the
// load-bearing property: two consumers of the same address — the bytes driven
// into the DUT and the tile a scenario computes its expectation from — agree
// with no coordination, and the same A base fetched by two TMMAs yields the
// same tile both times.
inline uint8_t smem_byte(uint32_t seed, uint32_t address) {
    uint32_t h = address * 0x9E3779B9u + seed;
    h ^= h >> 15;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    // 0 is a legal byte but a degenerate expectation, so it is nudged off it:
    // a DUT returning an all-zero read under --x-assign 0 must not be able to
    // agree with a tile by accident.
    return static_cast<uint8_t>((h & 0xFFu) | 0x01u);
}

// The logical tile row `row` of the tile at `base`, read through the sim's own
// tensor_tile_row_addr() — the single authority for the section 2.2
// permutation. A scenario's expectation therefore comes from the sim's helper,
// never from the model's restatement of it (which is separately checked against
// this helper).
inline Row expected_tile_row(uint32_t seed, uint32_t base, unsigned row,
                             unsigned dim) {
    Row out{};
    const uint32_t addr = gpu_sim::isa::tensor_tile_row_addr(base, row);
    for (unsigned i = 0; i < dim; i++) {
        out[i] = smem_byte(seed, addr + i);
    }
    return out;
}

// ---------------------------------------------------------------------------
// One driven cycle's stimulus, above the arrival queue the harness keeps.
// ---------------------------------------------------------------------------
struct Stim {
    bool take = false;         // str_take
    bool start_gap = false;    // the sequencer's commit-lead window
    bool port_busy = false;    // smem_port_busy_q
    bool a_rd = false;
    unsigned a_slot = 0;
    unsigned a_row = 0;
};

// One observed cycle, for a scenario that wants to assert over a window.
struct Trace {
    uint64_t cycle = 0;
    bool rd_en = false;
    unsigned rd_addr = 0;
    bool req = false;
    bool acquire = false;
    bool owned = false;
    bool take = false;
    bool str_valid = false;
    bool str_ready = false;
    bool str_ready_next3 = false;
};

// ---------------------------------------------------------------------------
// One DUT + its reference, checked every cycle.
// ---------------------------------------------------------------------------
template <class Dut>
class Tb {
 public:
    Tb(const Params& params, uint32_t seed)
        : p_(params), seed_(seed), model_(params) {
        reset();
    }

    uint64_t cycles() const { return cycles_; }
    const std::vector<Trace>& trace() const { return trace_; }
    uint64_t reads() const { return reads_; }
    uint64_t fill_starts() const { return fill_starts_; }
    uint64_t frozen() const { return frozen_; }

    // The arrival head the unit sees (tensor_cmd_fe's show-ahead view): the
    // oldest queued op, held until seq_take fires.
    void enqueue(const Cmd& cmd) {
        if (cmd.op == Op::TMMA) {
            if (straddles(p_, cmd.a_base) || straddles(p_, cmd.b_base)) {
                FAIL("scenario bug: a TMMA operand base straddles a bank row, "
                     "which spec section 4.6.1's operand rule makes a fatal "
                     "fault at issue rather than a longer fill");
            }
        }
        if (cmd.op == Op::TMEMLD && straddles(p_, cmd.a_base)) {
            FAIL("scenario bug: a TMEMLD burst base straddles a bank row");
        }
        arrivals_.push_back(cmd);
    }

    bool arrivals_pending() const { return !arrivals_.empty(); }

    void reset() {
        dut_.rst_n = 0;
        dut_.seq_valid_q = 0;
        dut_.seq_cmd_q = 0;
        dut_.inflight_full_q = 0;
        dut_.a_rd_en = 0;
        dut_.a_rd_slot = 0;
        dut_.a_rd_row = 0;
        dut_.smem_port_busy_q = 0;
        dut_.str_take = 0;
        dut_.start_gap = 0;
        rtl_replay::drive_stall(dut_, false);
        for (unsigned w = 0; w < p_.banks; w++) dut_.smem_rd_data_q[w] = 0;
        dut_.clk = 0;
        dut_.eval();
        raw_tick();
        raw_tick();
        dut_.rst_n = 1;
        model_.reset();
        arrivals_.clear();
        pending_row_.fill(0);
        cycles_ = 0;
        trace_.clear();
        reads_ = 0;
        fill_starts_ = 0;
        frozen_ = 0;
        last_reg_ = sample_registered();
        check_registered("reset release");
    }

    // One clock. Returns what the unit presented DURING the cycle.
    Comb cycle(const Stim& stim, bool stall, const char* tag) {
        Inputs in;
        in.seq_valid = !arrivals_.empty();
        if (in.seq_valid) in.seq_cmd = arrivals_.front();
        in.inflight_full = false;
        in.a_rd_en = stim.a_rd;
        in.a_rd_slot = stim.a_slot;
        in.a_rd_row = stim.a_row;
        in.smem_port_busy = stim.port_busy;
        in.str_take = stim.take;
        in.start_gap = stim.start_gap;
        in.smem_rd_data = pending_row_;

        const Comb want = model_.comb(in, stall);

        if (stim.take && !model_.may_take(want)) {
            FAIL("scenario bug: str_take driven while !str_valid (undefined by "
                 "contract), " << tag << " at cycle " << cycles_);
        }
        if (stim.take && !model_.may_take_tmemld(want)) {
            FAIL("scenario bug: str_take driven for a TMEMLD without a "
                 "committed read-port grant (spec section 5.7), " << tag
                 << " at cycle " << cycles_);
        }
        if (stim.a_rd && !model_.a_read_defined(in)) {
            FAIL("scenario bug: an activation read aimed at slot "
                 << stim.a_slot << ", whose section 2.2 key no fill has "
                 "established, " << tag << " at cycle " << cycles_);
        }

        drive(in, stall);

        dut_.clk = 0;
        dut_.eval();

        // The registered group may not move before the edge.
        const RegOut mid = sample_registered();
        if (!registered_matches(mid, last_reg_)) {
            FAIL("combinational path from an input to a registered output at "
                 << tag << " cycle " << cycles_ << ": before " << last_reg_.str()
                 << " after applying inputs " << mid.str());
        }

        const Comb got = sample_comb();
        compare_comb(want, got, tag);

        dut_.clk = 1;
        dut_.eval();

        // Bookkeeping the scenarios read back, taken from the reference's
        // prediction (which the compare above has just proved equal). A fill is
        // DECIDED on the cycle a TMMA is admitted and presents its first read
        // the cycle after; a burst fires on the cycle an admitted TMEMLD is
        // taken.
        const bool fill_start =
            want.seq_take && in.seq_valid && in.seq_cmd.op == Op::TMMA;
        if (fill_start) {
            fill_starts_++;
        }
        if (want.smem_rd_en) reads_++;

        Trace record;
        record.cycle = cycles_;
        record.rd_en = want.smem_rd_en;
        record.rd_addr = want.smem_rd_addr;
        record.req = want.smem_req;
        record.acquire = want.smem_acquire;
        record.owned = model_.owns_port();
        record.take = want.seq_take;
        record.str_valid = want.str_valid;
        record.str_ready = want.str_valid && want.str_ready;
        record.str_ready_next3 = want.str_valid && want.str_ready_next3;
        trace_.push_back(record);

        // Standing invariants, checked on every driven cycle of every scenario
        // rather than only where a scenario thought to look.
        if (got.smem_rd_en && !model_.owns_port()) {
            FAIL("a scratchpad read was presented without the read-port grant "
                 "(spec section 5.7) at " << tag << " cycle " << cycles_);
        }
        if (stall && (got.smem_rd_en || got.seq_take || got.smem_acquire)) {
            FAIL("a frozen cycle presented an outgoing pulse (rd_en="
                 << got.smem_rd_en << " seq_take=" << got.seq_take << " acquire="
                 << got.smem_acquire << ") at " << tag << " cycle " << cycles_);
        }
        if (got.smem_rd_en && (got.smem_rd_addr % p_.row_bytes()) != 0) {
            FAIL("a scratchpad read address 0x" << std::hex << got.smem_rd_addr
                 << std::dec << " is not bank-row aligned at " << tag
                 << " cycle " << cycles_);
        }

        if (want.seq_take) arrivals_.pop_front();

        model_.step(in, stall);
        if (stall) frozen_++;

        // The scratchpad answers one cycle later, and holds across a freeze:
        // the banks are frozen by the same global wire this unit is.
        if (!stall && want.smem_rd_en) {
            pending_row_ = bank_row(want.smem_rd_addr);
        }

        cycles_++;
        last_reg_ = sample_registered();
        check_registered(tag);
        return got;
    }

    void idle(int n, const char* tag) {
        for (int i = 0; i < n; i++) cycle(Stim{}, false, tag);
    }

    // What the unit will present during the NEXT driven cycle, from the
    // contract model. The emulated sequencer needs it because the index port is
    // combinational: its start decision and the beat-0 index land on the same
    // cycle, which is the whole reason the unit's header leaves that one edge
    // unregistered. Nothing in a comparison is taken from here.
    Comb peek() const {
        Inputs in;
        in.seq_valid = !arrivals_.empty();
        if (in.seq_valid) in.seq_cmd = arrivals_.front();
        in.smem_rd_data = pending_row_;
        return model_.comb(in, /*stall=*/false);
    }

    // The row_bytes() bytes of the aligned bank row at `address`.
    BankRow bank_row(uint32_t address) const {
        BankRow row{};
        for (unsigned i = 0; i < p_.row_bytes(); i++) {
            row[i] = smem_byte(seed_, address + i);
        }
        return row;
    }

    Row tile_row(uint32_t base, unsigned r) const {
        return expected_tile_row(seed_, base, r, p_.dim);
    }

    // The read-out port, as the flops hold it after the last driven cycle.
    Row a_rd_data() const { return last_reg_.a_rd_data; }
    bool a_rd_valid() const { return last_reg_.a_rd_valid; }

    // Row r of slot s's weight plane, as the flops hold it now.
    Row w_plane_row(unsigned s, unsigned r) const {
        Row row{};
        const unsigned word0 = (s * p_.dim + r) * (p_.dim / 4u);
        for (unsigned i = 0; i < p_.dim; i++) {
            row[i] = static_cast<uint8_t>(
                (dut_.w_plane_q[word0 + i / 4] >> (8 * (i % 4))) & 0xFFu);
        }
        return row;
    }
    bool owned() const { return last_reg_.smem_owned; }
    bool burst_data_valid() const { return last_reg_.burst_data_valid; }

 private:
    void drive(const Inputs& in, bool stall) {
        dut_.seq_valid_q = in.seq_valid ? 1 : 0;
        dut_.seq_cmd_q = in.seq_cmd.packed();
        dut_.inflight_full_q = in.inflight_full ? 1 : 0;
        dut_.a_rd_en = in.a_rd_en ? 1 : 0;
        dut_.a_rd_slot = static_cast<uint8_t>(in.a_rd_slot);
        dut_.a_rd_row = static_cast<uint8_t>(in.a_rd_row);
        dut_.smem_port_busy_q = in.smem_port_busy ? 1 : 0;
        dut_.str_take = in.str_take ? 1 : 0;
        dut_.start_gap = in.start_gap ? 1 : 0;
        // Every replica of the freeze, not just bit 0: a half-driven vector
        // freezes the fill engine while the tile stores keep writing, and the
        // buffer then holds rows from a cycle the rest of the unit did not
        // take (rtl/tb/replay/stall_pin.h).
        rtl_replay::drive_stall(dut_, stall);
        for (unsigned w = 0; w < p_.banks; w++) {
            uint32_t word = 0;
            for (unsigned b = 0; b < 4; b++) {
                word |= static_cast<uint32_t>(in.smem_rd_data[w * 4 + b]) << (8 * b);
            }
            dut_.smem_rd_data_q[w] = word;
        }
    }

    Comb sample_comb() const {
        Comb c;
        c.str_valid = dut_.str_valid != 0;
        c.str_cmd = Cmd::unpack(static_cast<uint64_t>(dut_.str_cmd));
        c.str_slot = static_cast<unsigned>(dut_.str_slot);
        c.str_uses_slot = dut_.str_uses_slot != 0;
        c.str_ready = dut_.str_ready != 0;
        c.str_ready_next3 = dut_.str_ready_next3 != 0;
        c.smem_rd_en = dut_.smem_rd_en != 0;
        c.smem_rd_addr = static_cast<unsigned>(dut_.smem_rd_addr);
        c.smem_req = dut_.smem_req != 0;
        c.seq_take = dut_.seq_take != 0;
        c.smem_acquire = dut_.smem_acquire != 0;
        return c;
    }

    RegOut sample_registered() const {
        RegOut r;
        r.smem_owned = dut_.smem_owned_q != 0;
        r.a_rd_valid = dut_.a_rd_valid_q != 0;
        r.burst_data_valid = dut_.burst_data_valid_q != 0;
        r.a_rd_data = wide_row(dut_.a_rd_data_q);
        return r;
    }

    template <typename Wide>
    Row wide_row(const Wide& wide) const {
        Row row{};
        for (unsigned i = 0; i < p_.dim; i++) {
            row[i] = static_cast<uint8_t>((wide[i / 4] >> (8 * (i % 4))) & 0xFFu);
        }
        return row;
    }

    // The data port carries no qualifier of its own between reads, so it is
    // compared only where the reference knows what it must hold.
    bool registered_matches(const RegOut& got, const RegOut& want) const {
        if (got.smem_owned != want.smem_owned) return false;
        if (got.a_rd_valid != want.a_rd_valid) return false;
        if (got.burst_data_valid != want.burst_data_valid) return false;
        if (want.a_rd_valid && want.a_rd_data_known &&
            !std::equal(want.a_rd_data.begin(), want.a_rd_data.begin() + p_.dim,
                        got.a_rd_data.begin())) {
            return false;
        }
        return true;
    }

    void check_registered(const char* tag) {
        const RegOut& want = model_.out();
        if (!registered_matches(last_reg_, want)) {
            FAIL("registered output mismatch at " << tag << " cycle " << cycles_
                 << " (SLOTS=" << p_.slots << " ADMIT=" << p_.admit_depth
                << "): expected " << want.str()
                 << " a=" << row_str(want.a_rd_data, p_.dim) << ", got "
                 << last_reg_.str() << " a=" << row_str(last_reg_.a_rd_data, p_.dim));
        }
        for (unsigned s = 0; s < p_.slots; s++) {
            for (unsigned r = 0; r < p_.dim; r++) {
                if (!model_.w_row_known(s, r)) continue;
                const Row got = w_plane_row(s, r);
                const Row& exp = model_.w_row(s, r);
                if (!std::equal(exp.begin(), exp.begin() + p_.dim, got.begin())) {
                    FAIL("weight plane mismatch at " << tag << " cycle " << cycles_
                         << ": slot " << s << " row " << r << " expected "
                         << row_str(exp, p_.dim) << " got " << row_str(got, p_.dim));
                }
            }
        }
    }

    void compare_comb(const Comb& want, const Comb& got, const char* tag) {
        const bool same =
            want.str_valid == got.str_valid && want.seq_take == got.seq_take &&
            want.smem_req == got.smem_req &&
            want.smem_acquire == got.smem_acquire &&
            want.smem_rd_en == got.smem_rd_en &&
            (!want.smem_rd_en || want.smem_rd_addr == got.smem_rd_addr) &&
            (!want.str_valid ||
             (want.str_cmd.packed() == got.str_cmd.packed() &&
              want.str_uses_slot == got.str_uses_slot &&
              want.str_slot == got.str_slot &&
              want.str_ready == got.str_ready &&
              want.str_ready_next3 == got.str_ready_next3));
        if (!same) {
            FAIL("presented-output mismatch at " << tag << " cycle " << cycles_
                 << " (SLOTS=" << p_.slots << " ADMIT=" << p_.admit_depth
                << "): expected " << want.str()
                 << " got " << got.str());
        }
    }

    void raw_tick() {
        dut_.clk = 0;
        dut_.eval();
        dut_.clk = 1;
        dut_.eval();
    }

    Params p_;
    uint32_t seed_;
    Dut dut_;
    Model model_;
    std::deque<Cmd> arrivals_;
    BankRow pending_row_{};
    RegOut last_reg_;
    uint64_t cycles_ = 0;
    uint64_t reads_ = 0;
    uint64_t fill_starts_ = 0;
    uint64_t frozen_ = 0;
    std::vector<Trace> trace_;
};

// ---------------------------------------------------------------------------
// Command construction. Bases are drawn on the 256 B tile stride so consecutive
// tiles carry consecutive section 2.2 keys, which is the layout the spec's
// cooperative-staging idiom produces and the one that makes the read-out
// un-permutation observable at all.
// ---------------------------------------------------------------------------
inline Cmd tmma(unsigned index, uint32_t a_base, uint32_t b_base) {
    Cmd cmd;
    cmd.op = Op::TMMA;
    cmd.warp = index & 0x7u;
    cmd.effective_row = (0x40u + index * 16u) & 0xFFFu;
    cmd.tmma_hi = (index & 1u) != 0;
    cmd.a_base = a_base;
    cmd.b_base = b_base;
    return cmd;
}

inline Cmd tmemld(unsigned index, uint32_t base) {
    Cmd cmd;
    cmd.op = Op::TMEMLD;
    cmd.warp = index & 0x7u;
    cmd.effective_row = (0x80u + index) & 0xFFFu;
    cmd.a_base = base;
    return cmd;
}

inline Cmd tmemz(unsigned index) {
    Cmd cmd;
    cmd.op = Op::TMEMZ;
    cmd.warp = index & 0x7u;
    cmd.effective_row = (0xC0u + index) & 0xFFFu;
    return cmd;
}

// ---------------------------------------------------------------------------
// Scenarios. Each is a named adversarial target from the unit's contract.
// ---------------------------------------------------------------------------

// Post-reset state, and the fact that an idle unit invents nothing: no request,
// no grant, no read, no admitted view.
template <class Dut>
void scenario_reset(const Params& p) {
    Tb<Dut> tb(p, 0xA51D0000u);
    REQUIRE_FALSE(tb.owned());
    REQUIRE_FALSE(tb.a_rd_valid());
    REQUIRE_FALSE(tb.burst_data_valid());
    tb.idle(8, "post-reset idle");
    for (const Trace& t : tb.trace()) {
        REQUIRE_FALSE(t.rd_en);
        REQUIRE_FALSE(t.req);
        REQUIRE_FALSE(t.acquire);
        REQUIRE_FALSE(t.owned);
        REQUIRE_FALSE(t.take);
        REQUIRE_FALSE(t.str_valid);
    }
    REQUIRE(tb.reads() == 0u);
}

// Spec section 4.6.1's PINNED FILL READ ORDER, as an explicit per-cycle address
// sequence: the weight tile's bank rows ascending from
// floor(b_base / row_bytes) * row_bytes, then the activation tile's on the same
// rule, one aligned read per cycle on consecutive cycles from the cycle AFTER
// the fill's decision. The expectation below is written from that sentence, not
// from the model.
template <class Dut>
void scenario_fill_read_order(const Params& p) {
    Tb<Dut> tb(p, 0xF111C01Du);
    const uint32_t a_base = 0x0500u;  // key 5
    const uint32_t b_base = 0x0200u;  // key 2
    tb.enqueue(tmma(0, a_base, b_base));

    // The op is presented; the grant is requested and staged, and NOTHING is
    // admitted or read until it is committed.
    tb.cycle(Stim{}, false, "request");
    REQUIRE(tb.trace().back().req);
    REQUIRE(tb.trace().back().acquire);
    REQUIRE_FALSE(tb.trace().back().take);
    REQUIRE_FALSE(tb.trace().back().rd_en);

    // The DECIDE cycle: the op is admitted and the descriptor captured, and the
    // scratchpad address port stays idle — the decide/act split puts the first
    // read on the next cycle.
    const Comb decide = tb.cycle(Stim{}, false, "fill decide");
    REQUIRE(decide.seq_take);
    REQUIRE_FALSE(decide.smem_rd_en);
    const uint64_t decide_cycle = tb.cycles() - 1;

    std::vector<unsigned> got;
    std::vector<uint64_t> read_cycles;
    for (unsigned i = 0; i < p.fill_reads() + 4u; i++) {
        const Comb c = tb.cycle(Stim{}, false, "fill");
        if (c.smem_rd_en) {
            got.push_back(c.smem_rd_addr);
            read_cycles.push_back(tb.cycles() - 1);
        }
    }

    // Phase B's covering bank rows ascending, then phase A's on the same rule.
    const unsigned rb = p.row_bytes();
    std::vector<unsigned> want;
    for (unsigned k = 0; k < p.fetch_per_tile(); k++) {
        want.push_back((b_base / rb) * rb + k * rb);
    }
    for (unsigned k = 0; k < p.fetch_per_tile(); k++) {
        want.push_back((a_base / rb) * rb + k * rb);
    }
    INFO("fill read addresses must be spec section 4.6.1's pinned B-then-A "
         "ascending walk");
    REQUIRE(got == want);
    // One read per fill cycle, on CONSECUTIVE cycles from decide + 1: a gap
    // would be a fill the address generator spread out, which the fixed-count
    // walk forbids, and a read on the decide cycle would put the admission cone
    // back on the address port.
    REQUIRE(read_cycles.size() == want.size());
    REQUIRE(read_cycles.front() == decide_cycle + 1);
    for (size_t i = 1; i < read_cycles.size(); i++) {
        REQUIRE(read_cycles[i] == read_cycles[i - 1] + 1);
    }
}

// The START GATE. A fill decided at F presents its reads at F+1..F+fill_reads
// and its slot is resident from F + fill_reads + 1, so str_ready asserts
// EXACTLY there; str_ready_next3 leads it by exactly rd_lead cycles, which is
// the lead the three-cycle read-out obliges the sequencer to take, and CLAMPS
// at the fill's first read rather than reaching back to the decide cycle. The
// negative space is the point: every intermediate cycle is checked. The second
// arm re-runs the claim on a fill BEHIND another fill, where the same
// activation base was just fetched — which costs a full refetch like any other
// fill.
template <class Dut>
void scenario_start_gate(const Params& p) {
    for (int arm = 0; arm < 2; arm++) {
        const bool second_fill_arm = arm == 1;
        Tb<Dut> tb(p, 0x57A47E00u + static_cast<uint32_t>(arm));
        const uint32_t a_base = 0x0900u;
        tb.enqueue(tmma(0, a_base, 0x0400u));

        unsigned guard = 0;
        while ((tb.trace().empty() || !tb.trace().back().take) && guard < 16) {
            tb.cycle(Stim{}, false, "await fill start");
            guard++;
        }
        REQUIRE(guard < 16);
        // The DECIDE cycle: `take` fires here and the first read lands at
        // decide + 1.
        uint64_t decide = tb.cycles() - 1;
        const unsigned len = p.fill_reads();

        if (second_fill_arm) {
            // Hand the first op to the sequencer before the second one
            // arrives, so the admit queue is empty when it is admitted and the
            // str_* view describes IT rather than an older head.
            while (!(tb.trace().back().str_valid && tb.trace().back().str_ready) &&
                   guard < 32) {
                tb.cycle(Stim{}, false, "await residency");
                guard++;
            }
            REQUIRE(guard < 32);
            Stim take;
            take.take = true;
            tb.cycle(take, false, "hand off");
            tb.enqueue(tmma(1, a_base, 0x0600u));
            while ((!tb.trace().back().take) && guard < 64) {
                tb.cycle(Stim{}, false, "await second fill start");
                guard++;
            }
            REQUIRE(guard < 64);
            decide = tb.cycles() - 1;
        }

        // Run past the fill so the whole window, including the cycle the gate
        // opens on, is on the trace before any of it is asserted over.
        for (unsigned k = 0; k <= len + 1; k++) {
            tb.cycle(Stim{}, false, "fill window");
        }
        REQUIRE(tb.trace().size() > decide + len + 1);

        // NEGATIVE SPACE: from the fill's decide cycle the slot may not be
        // reported ready on ANY intermediate cycle, and the lookahead must
        // assert on exactly the cycles from which residency is within rd_lead —
        // clamped at the fill's FIRST read, which is offset 1.
        const uint64_t resident = len + 1;
        for (unsigned k = 0; k < resident; k++) {
            const Trace& t = tb.trace()[static_cast<size_t>(decide + k)];
            INFO("fill decided at " << decide << ", length " << len
                 << ", offset " << k);
            REQUIRE(t.str_valid);
            REQUIRE_FALSE(t.str_ready);
            // Asserting sooner would hand the sequencer a start it cannot
            // honor, and later would cost the array a beat.
            const bool want_lookahead =
                k >= 1u && k + p.rd_lead >= resident;
            REQUIRE(t.str_ready_next3 == want_lookahead);
        }
        const Trace& ready = tb.trace()[static_cast<size_t>(decide + resident)];
        INFO("the start gate asserts at decide + fill_reads + 1 = "
             << (decide + resident));
        REQUIRE(ready.str_valid);
        REQUIRE(ready.str_ready);
        REQUIRE(ready.str_ready_next3);
    }
}

// The section 2.2 UN-PERMUTATION, across every key. The buffer is normalized on
// the FILL WRITE path, so what the read port returns and what the weight plane
// holds are plain logical rows; this scenario is what says the normalization
// actually happened. The reference tile
// is read through the sim's own tensor_tile_row_addr(), the single authority
// for the permutation, so this checks the DUT against the sim's helper rather
// than against the model's restatement of it — and it checks that restatement
// too.
template <class Dut>
void scenario_unpermutation(const Params& p) {
    // The model's chunk-index form of the permutation must agree with the sim's
    // byte-address form, for every key and every row.
    for (unsigned key = 0; key < 8; key++) {
        const uint32_t base = key * 0x100u;
        for (unsigned r = 0; r < p.dim; r++) {
            REQUIRE(swizzle_key(base) == key);
            REQUIRE(base + swizzle_chunk(r, key) * p.dim ==
                    gpu_sim::isa::tensor_tile_row_addr(base, r));
        }
    }

    for (unsigned key = 0; key < 8; key++) {
        Tb<Dut> tb(p, 0x53177E00u + key);
        // Distinct keys on the two operands, so a DUT that applied one tile's
        // key to the other port is caught rather than accidentally right.
        const uint32_t b_base = key * 0x100u;
        const uint32_t a_base = ((key + 3u) % 8u) * 0x100u + 0x0800u;
        tb.enqueue(tmma(0, a_base, b_base));

        while (tb.trace().empty() || !tb.trace().back().str_ready ||
               !tb.trace().back().str_valid) {
            tb.cycle(Stim{}, false, "await residency");
        }
        const unsigned slot = 0;  // the first fill takes the first slot pair

        // Every logical row of the weight tile, straight off the plane.
        for (unsigned r = 0; r < p.dim; r++) {
            const Row want_w = tb.tile_row(b_base, r);
            const Row got_w = tb.w_plane_row(slot, r);
            INFO("key " << key << " weight logical row " << r << " want "
                 << row_str(want_w, p.dim) << " got " << row_str(got_w, p.dim)
                 << " chunk " << swizzle_chunk(r, key));
            REQUIRE(std::equal(want_w.begin(), want_w.begin() + p.dim,
                               got_w.begin()));
        }

        // Every logical row of the activation tile out of the read port, one
        // index per cycle — and the row it addressed lands rd_lead cycles later,
        // which the harness holds rd_lead - 1 driven cycles after that index.
        const unsigned skew = p.rd_lead - 1u;
        for (unsigned i = 0; i < p.dim + skew; i++) {
            Stim stim;
            if (i < p.dim) {
                stim.a_rd = true;
                stim.a_slot = slot;
                stim.a_row = i;
            }
            tb.cycle(stim, false, "read-out");
            if (i < skew) continue;
            const unsigned r = i - skew;
            const Row want_a = tb.tile_row(a_base, r);
            INFO("key " << key << " activation logical row " << r << " want "
                 << row_str(want_a, p.dim) << " got "
                 << row_str(tb.a_rd_data(), p.dim));
            REQUIRE(tb.a_rd_valid());
            REQUIRE(std::equal(want_a.begin(), want_a.begin() + p.dim,
                               tb.a_rd_data().begin()));
        }
    }
}

// THE READ-OUT AT THE TIGHTEST LEAD the start gate permits: an activation run
// whose commit falls on the very cycle str_ready_next3 first asserts must still
// return every row of the tile, and the tile's weight plane must be whole on its
// commit cycle, which is what says the residency window, the read-out depth and
// the plane's read cycle agree. There is no forwarding path to fall back on --
// the buffer flops are the only source -- so a row indexed before it has landed
// returns stale data.
template <class Dut>
void scenario_read_out_tightest_lead(const Params& p) {
    Tb<Dut> tb(p, 0xB4BA5500u);
    const uint32_t a0 = 0x0A00u;
    const uint32_t a1 = 0x0E00u;
    const uint32_t b0 = 0x0100u;
    const uint32_t b1 = 0x0500u;
    tb.enqueue(tmma(0, a0, b0));

    // Hand the first op to the sequencer before the second arrives, so the
    // second is admitted into an empty queue and the str_* view describes IT.
    unsigned guard = 0;
    while (!(!tb.trace().empty() && tb.trace().back().str_valid &&
             tb.trace().back().str_ready) && guard < 32) {
        tb.cycle(Stim{}, false, "await first residency");
        guard++;
    }
    REQUIRE(guard < 32);
    Stim hand_off;
    hand_off.take = true;
    tb.cycle(hand_off, false, "hand off");
    tb.enqueue(tmma(1, a1, b1));

    const unsigned second_slot = 1u % p.slots;

    // The sequencer commits on the cycle str_ready_next3 first asserts, C =
    // S - rd_lead for a tile starting at S, and indexes activation row i at
    // C + 1 + i. `elapsed` counts cycles since the commit; the row indexed at
    // elapsed e is on the port rd_lead cycles later, which the harness holds
    // once that cycle has been driven -- so row r is read back at elapsed =
    // r + rd_lead + 1. The plane is read at S + 2 (tensor_array's weight commit
    // with its one-rank input stage), which the harness holds at elapsed =
    // rd_lead + 2.
    unsigned elapsed = 0;
    uint64_t start_cycle = 0;
    bool running = false;
    guard = 0;
    while (elapsed < p.dim + p.rd_lead && guard < 64) {
        Stim stim;
        if (!running) {
            const Comb pk = tb.peek();
            if (pk.str_valid && pk.str_uses_slot && pk.str_ready_next3) {
                running = true;
                start_cycle = tb.cycles();
                REQUIRE(pk.str_slot == second_slot);
            }
        }
        if (running && elapsed >= 1u && elapsed <= p.dim) {
            stim.a_rd = true;
            stim.a_slot = second_slot;
            stim.a_row = elapsed - 1u;
        }
        tb.cycle(stim, false, "bypassed activation run");
        if (running) {
            elapsed++;
            if (elapsed == p.rd_lead + 2u) {
                for (unsigned r = 0; r < p.dim; r++) {
                    const Row want = tb.tile_row(b1, r);
                    const Row got = tb.w_plane_row(second_slot, r);
                    INFO("weight row " << r << " of the second tile on its commit "
                         "cycle, want " << row_str(want, p.dim) << " got "
                         << row_str(got, p.dim));
                    REQUIRE(std::equal(want.begin(), want.begin() + p.dim,
                                       got.begin()));
                }
            }
            if (elapsed >= p.rd_lead + 1u) {
                const unsigned r = elapsed - p.rd_lead - 1u;
                const Row want = tb.tile_row(a1, r);
                INFO("activation row " << r << " of the second tile, committed at "
                     << start_cycle << ", want " << row_str(want, p.dim)
                     << " got " << row_str(tb.a_rd_data(), p.dim));
                REQUIRE(tb.a_rd_valid());
                REQUIRE(std::equal(want.begin(), want.begin() + p.dim,
                                   tb.a_rd_data().begin()));
            }
        }
        guard++;
    }
    REQUIRE(guard < 64);
    REQUIRE(elapsed == p.dim + p.rd_lead);
}

// TMEMLD NON-OVERLAP (spec section 4.6.1): an admitted TMEMLD blocks every fill
// start through its burst's LAST read, the burst is burst_beats() full-bandwidth
// reads at consecutive bank rows from the take, and burst_data_valid_q qualifies
// the whole TMEM row one cycle after that last read -- the earlier beats waiting
// in the streamer's assembly register, the last one live on the return bus.
template <class Dut>
void scenario_tmemld_non_overlap(const Params& p) {
    Tb<Dut> tb(p, 0x7E11D000u);
    const uint32_t burst_base = 0x1200u;
    tb.enqueue(tmemld(0, burst_base));
    tb.enqueue(tmma(1, 0x0600u, 0x0300u));

    // The TMEMLD needs no grant to be ADMITTED, but does need one to burst.
    uint64_t admit_cycle = 0;
    while (true) {
        const Comb c = tb.cycle(Stim{}, false, "admit tmemld");
        if (c.seq_take) {
            admit_cycle = tb.cycles() - 1;
            REQUIRE(c.str_cmd.op == Op::TMEMLD);
            break;
        }
        REQUIRE(tb.cycles() < 8);
    }

    // Nothing may start behind it. The TMMA is at the arrival head and its
    // operands are free, so only the non-overlap rule is holding it.
    for (int i = 0; i < 6; i++) {
        const Comb c = tb.cycle(Stim{}, false, "burst shadow");
        REQUIRE_FALSE(c.seq_take);
        REQUIRE_FALSE(c.smem_rd_en);
    }
    REQUIRE(tb.owned());  // clause (a) requested it and it was granted

    // The burst: burst_beats() reads at consecutive bank rows, one per cycle
    // from the take.
    Stim take;
    take.take = true;
    uint64_t burst_cycle = 0;
    for (unsigned k = 0; k < p.burst_beats(); k++) {
        const Comb beat =
            tb.cycle(k == 0u ? take : Stim{}, false, "burst");
        INFO("burst beat " << k);
        REQUIRE(beat.smem_rd_en);
        REQUIRE(beat.smem_rd_addr == burst_base + k * p.row_bytes());
        // No fill may start on ANY beat of the burst.
        REQUIRE_FALSE(beat.seq_take);
        if (k == 0u) burst_cycle = tb.cycles() - 1;
        // The whole TMEM row exists only once the LAST beat has returned.
        REQUIRE(tb.burst_data_valid() == (k + 1u == p.burst_beats()));
    }
    REQUIRE(burst_cycle > admit_cycle);

    // And the blocked fill is DECIDED the cycle after the burst, not on it —
    // presenting its own first read one cycle later still.
    const Comb after = tb.cycle(Stim{}, false, "post-burst decide");
    REQUIRE(after.seq_take);
    REQUIRE_FALSE(after.smem_rd_en);
    REQUIRE_FALSE(tb.burst_data_valid());
    const Comb first_read = tb.cycle(Stim{}, false, "post-burst fill");
    REQUIRE(first_read.smem_rd_en);
    REQUIRE_FALSE(first_read.seq_take);
}

// The row-21(a) ownership handshake: the request level's three clauses, the
// grant held for a fill or a burst and released between, the acquire wire on
// the staging cycle alone, and no read outside a held grant (the last is a
// standing per-cycle invariant of the harness).
template <class Dut>
void scenario_row21a(const Params& p) {
    Tb<Dut> tb(p, 0x21A00000u);

    // Clause (c), against a busy read port: the request is asserted and held,
    // no grant is staged, and nothing is admitted or read.
    tb.enqueue(tmma(0, 0x0B00u, 0x0200u));
    Stim busy;
    busy.port_busy = true;
    for (int i = 0; i < 5; i++) {
        const Comb c = tb.cycle(busy, false, "port busy");
        REQUIRE(c.smem_req);
        REQUIRE_FALSE(c.smem_acquire);
        REQUIRE_FALSE(c.seq_take);
        REQUIRE_FALSE(c.smem_rd_en);
        REQUIRE_FALSE(tb.owned());
    }
    // The port frees while the unit is FROZEN: the acquisition must wait. A
    // frozen cycle neither acquires nor releases ownership, because the
    // SharedMemoryUnit it would be claiming the ports from is frozen by the
    // same wire and cannot have yielded them.
    for (int i = 0; i < 2; i++) {
        const Comb c = tb.cycle(Stim{}, true, "frozen acquisition window");
        REQUIRE(c.smem_req);
        REQUIRE_FALSE(c.smem_acquire);
        REQUIRE_FALSE(tb.owned());
    }

    // Released: the acquire wire fires on the staging cycle, the grant is
    // committed the next one, and the fill starts there.
    const Comb acq = tb.cycle(Stim{}, false, "acquire");
    REQUIRE(acq.smem_acquire);
    REQUIRE_FALSE(acq.seq_take);
    REQUIRE(tb.owned());
    // The cycle the grant is COMMITTED, which is also the fill's decide cycle.
    const uint64_t grant_cycle = tb.cycles();

    // The DECIDE cycle: clause (c) still holds the request up (the fill has not
    // started), the op is admitted, and no read is presented yet.
    const Comb decide = tb.cycle(Stim{}, false, "fill decide under grant");
    REQUIRE(decide.seq_take);
    REQUIRE_FALSE(decide.smem_rd_en);
    REQUIRE(decide.smem_req);
    REQUIRE_FALSE(decide.smem_acquire);
    REQUIRE(tb.owned());

    // Clause (b): the grant is held for the whole fill and for no longer, and
    // the acquire wire is asserted on the staging cycle alone.
    const unsigned len = p.fill_reads();
    for (unsigned k = 0; k < len; k++) {
        const Comb c = tb.cycle(Stim{}, false, "fill under grant");
        REQUIRE(c.smem_rd_en);
        REQUIRE(c.smem_req);
        REQUIRE_FALSE(c.smem_acquire);
        REQUIRE(tb.owned());
    }
    REQUIRE(tb.cycles() == grant_cycle + len + 1);
    // Nothing left to fetch: the request drops and the grant is RELEASED
    // between fills rather than held across the tile period.
    const Comb rel = tb.cycle(Stim{}, false, "release");
    REQUIRE_FALSE(rel.smem_req);
    REQUIRE_FALSE(rel.smem_rd_en);
    REQUIRE_FALSE(tb.owned());

    // Clause (a): a TMEMLD that is next to start requests the port before it
    // can burst. It is read off the oldest admitted-or-arriving op, so the
    // handoff of the resident TMMA has to happen first.
    Stim take;
    take.take = true;
    tb.cycle(take, false, "hand off");
    tb.enqueue(tmemld(1, 0x1400u));
    const Comb req = tb.cycle(busy, false, "tmemld request");
    REQUIRE(req.smem_req);
    REQUIRE(req.seq_take);  // admitted without a grant
    REQUIRE_FALSE(tb.owned());
    REQUIRE_FALSE(req.smem_rd_en);
}

// TAKEN-WHEN, per op class, and the admit-queue HEAD BYPASS that gives a TMEMZ
// its accept+2 path: an op admitted into an empty queue is presented as the
// start candidate the SAME cycle, so admit and start can land together.
template <class Dut>
void scenario_taken_when(const Params& p) {
    // TMEMZ: admitted immediately, no grant, no slot, and visible at str_* on
    // the very cycle it is presented at the arrival head.
    {
        Tb<Dut> tb(p, 0x7A6E0001u);
        tb.enqueue(tmemz(0));
        Stim busy;
        busy.port_busy = true;  // no grant is available, and none is needed
        const Comb c = tb.cycle(busy, false, "tmemz admit");
        REQUIRE(c.seq_take);
        REQUIRE(c.str_valid);              // the head bypass
        REQUIRE(c.str_cmd.op == Op::TMEMZ);
        REQUIRE_FALSE(c.str_uses_slot);
        REQUIRE(c.str_ready);              // no slot, so no start gate
        REQUIRE_FALSE(c.smem_req);
        REQUIRE_FALSE(c.smem_rd_en);
        // ...and taking it on that same cycle is legal, which is the accept+2
        // schedule the cluster's tightest path needs.
        Tb<Dut> tb2(p, 0x7A6E0002u);
        tb2.enqueue(tmemz(0));
        Stim take;
        take.take = true;
        take.port_busy = true;
        const Comb c2 = tb2.cycle(take, false, "tmemz admit+take");
        REQUIRE(c2.seq_take);
        REQUIRE(c2.str_valid);
        REQUIRE_FALSE(c2.smem_rd_en);
    }
    // TMEMLD: admitted without a grant.
    {
        Tb<Dut> tb(p, 0x7A6E0003u);
        tb.enqueue(tmemld(0, 0x1600u));
        Stim busy;
        busy.port_busy = true;
        const Comb c = tb.cycle(busy, false, "tmemld admit");
        REQUIRE(c.seq_take);
        REQUIRE(c.str_valid);
        REQUIRE(c.str_cmd.op == Op::TMEMLD);
        REQUIRE_FALSE(c.str_uses_slot);
        REQUIRE(c.smem_req);       // clause (a): it will need the port
        REQUIRE_FALSE(c.smem_rd_en);
    }
    // TMMA: admitted on the cycle its fill starts, which needs the grant
    // COMMITTED — so a permanently busy port admits nothing at all.
    {
        Tb<Dut> tb(p, 0x7A6E0004u);
        tb.enqueue(tmma(0, 0x0C00u, 0x0700u));
        Stim busy;
        busy.port_busy = true;
        for (int i = 0; i < 10; i++) {
            const Comb c = tb.cycle(busy, false, "tmma without grant");
            REQUIRE(c.smem_req);
            REQUIRE_FALSE(c.seq_take);
            REQUIRE_FALSE(c.str_valid);
            REQUIRE_FALSE(c.smem_rd_en);
        }
    }
}

// ---------------------------------------------------------------------------
// The stream sequencer the unit is built for, emulated.
//
// It decides at cycle C off str_ready_next3 — the rd_lead-cycle lookahead — and
// the tile starts at S = C + rd_lead. The read-out is rd_lead cycles deep, so
// activation beat i is indexed at S+i-rd_lead+1 (beat 0 at C+1) and is on the
// array port at S+1+i. `str_take` is asserted at S. Activation streams of
// consecutive TMMAs run back to back (spec section 4.6.1), which is what makes
// the pair-slot pressure real.
//
// It also emulates `start_gap`, the sequencer's report that an op it has taken
// has not yet started: every take here IS its op's start cycle, so the window is
// the single take cycle — and a TMEMLD is deliberately excluded, exactly as the
// real sequencer excludes it (its burst drives the port under the grant on that
// very cycle).
//
// The decision reads the contract model's prediction of str_*, not the DUT's
// output: a sequencer sees those wires during the cycle it must drive the
// index, and a harness cannot sample a DUT and drive it in the same instant.
// Nothing in any comparison comes from the prediction.
// ---------------------------------------------------------------------------
template <class Dut>
class StreamDriver {
 public:
    StreamDriver(Tb<Dut>& tb, const Params& p) : tb_(&tb), p_(p) {}

    // Runs one cycle. `stall` freezes; `force_no_take` withholds the start
    // decision, which is the take-side backpressure a scenario uses to build
    // slot pressure.
    void step(bool stall, bool force_no_take, const char* tag) {
        // The start decision lands on this cycle, alongside beat 0's index.
        if (!stall && !force_no_take && cadence_ == 0 && !take_armed_) {
            const Comb c = tb_->peek();
            if (c.str_valid && c.str_ready_next3) {
                const bool legal =
                    c.str_cmd.op != Op::TMEMLD || tb_->owned();
                if (legal) {
                    take_armed_ = true;
                    uses_slot_ = c.str_uses_slot;
                    op_ = c.str_cmd.op;
                    if (uses_slot_) {
                        a_slot_ = c.str_slot;
                        a_delay_ = 1;
                        a_left_ = p_.dim;
                        take_in_ = p_.rd_lead;
                        cadence_ = p_.dim;
                    } else {
                        // No buffer read, so no lead: an overwrite op is taken
                        // on the cycle it is decided. The next start may land on
                        // this move's CHAIN POINT and no sooner — the cycle
                        // after its last SMEM cycle, which for a TMEMLD is the
                        // last beat of its burst. Taking sooner would restart
                        // the burst engine mid-burst, which the real sequencer's
                        // order countdown makes unreachable.
                        take_in_ = 0;
                        cadence_ =
                            op_ == Op::TMEMLD ? p_.burst_beats() : 1u;
                    }
                }
            }
        }

        Stim stim;
        stim.take = take_armed_ && take_in_ == 0;
        stim.start_gap = stim.take && op_ != Op::TMEMLD;
        if (a_delay_ == 0 && a_left_ > 0) {
            stim.a_rd = true;
            stim.a_slot = a_slot_;
            stim.a_row = p_.dim - a_left_;
        }

        tb_->cycle(stim, stall, tag);
        if (stall) return;

        if (a_delay_ > 0) {
            a_delay_--;
        } else if (stim.a_rd) {
            a_left_--;
        }
        if (stim.take) {
            take_armed_ = false;
            takes_++;
            if (uses_slot_) {
                streams_++;
                slot_takes_.push_back({tb_->cycles() - 1, a_slot_});
            }
        } else if (take_armed_ && take_in_ > 0) {
            take_in_--;
        }
        if (cadence_ > 0) cadence_--;
    }

    bool idle() const {
        return !take_armed_ && a_left_ == 0;
    }
    uint64_t takes() const { return takes_; }
    uint64_t streams() const { return streams_; }
    // Every TMMA take as (driven cycle, slot): the tile's start S.
    const std::vector<std::pair<uint64_t, unsigned>>& slot_takes() const {
        return slot_takes_;
    }

 private:
    Tb<Dut>* tb_;
    Params p_;
    bool take_armed_ = false;
    bool uses_slot_ = false;
    Op op_ = Op::TMMA;
    unsigned take_in_ = 0;
    unsigned cadence_ = 0;
    unsigned a_slot_ = 0;
    unsigned a_delay_ = 0;
    unsigned a_left_ = 0;
    uint64_t takes_ = 0;
    uint64_t streams_ = 0;
    std::vector<std::pair<uint64_t, unsigned>> slot_takes_;
};

// A long mixed run under the emulated sequencer, with take-side backpressure
// and freeze bursts. Every cycle is compared; what this adds over the directed
// scenarios is the interleaving they cannot enumerate.
template <class Dut>
void scenario_soak(const Params& p, uint32_t seed, unsigned ops,
                   unsigned stall_pct, unsigned hold_pct, unsigned repeat_a_pct,
                   unsigned tmemld_pct, unsigned tmemz_pct, Coverage* cov) {
    Tb<Dut> tb(p, seed ^ 0x50A4u);
    Rng rng(seed);
    uint32_t last_a = 0x2000u;
    for (unsigned i = 0; i < ops; i++) {
        const unsigned roll = rng.next() % 100u;
        if (roll < tmemld_pct) {
            tb.enqueue(tmemld(i, 0x1000u + (rng.next() % 16u) * 0x100u));
        } else if (roll < tmemld_pct + tmemz_pct) {
            tb.enqueue(tmemz(i));
        } else {
            const bool repeat_a = (rng.next() % 100u) < repeat_a_pct;
            if (!repeat_a) last_a = 0x2000u + (rng.next() % 24u) * 0x100u;
            tb.enqueue(tmma(i, last_a, 0x0100u + (rng.next() % 24u) * 0x100u));
        }
    }

    StreamDriver<Dut> driver(tb, p);
    unsigned guard = 0;
    const unsigned limit = 200u + ops * 64u;
    while ((tb.arrivals_pending() || !driver.idle()) && guard < limit) {
        const bool stall = (rng.next() % 100u) < stall_pct;
        const bool hold = (rng.next() % 100u) < hold_pct;
        driver.step(stall, hold, "soak");
        guard++;
    }
    REQUIRE(guard < limit);
    if (cov != nullptr) {
        cov->reads += tb.reads();
        cov->fills += tb.fill_starts();
        cov->frozen += tb.frozen();
        cov->takes += driver.takes();
    }
}

// A freeze burst is indistinguishable from no freeze: the same op sequence run
// with and without stalls must produce the same LOGICAL sequence of presented
// outputs. The harness already checks each cycle against the reference, so what
// this adds is that the freeze cannot perturb the sequence itself — including
// the in-flight fill whose data return lands under a stall.
template <class Dut>
void scenario_freeze_twin(const Params& p, uint32_t seed, unsigned ops) {
    std::vector<Cmd> program;
    Rng rng(seed);
    uint32_t last_a = 0x2200u;
    for (unsigned i = 0; i < ops; i++) {
        const unsigned roll = rng.next() % 100u;
        if (roll < 12) {
            program.push_back(tmemld(i, 0x1000u + (rng.next() % 8u) * 0x100u));
        } else if (roll < 24) {
            program.push_back(tmemz(i));
        } else {
            if ((rng.next() % 100u) >= 45u) {
                last_a = 0x2200u + (rng.next() % 12u) * 0x100u;
            }
            program.push_back(tmma(i, last_a, 0x0100u + (rng.next() % 12u) * 0x100u));
        }
    }

    std::vector<std::string> logical[2];
    for (int arm = 0; arm < 2; arm++) {
        Tb<Dut> tb(p, seed ^ 0x7017u);
        for (const Cmd& cmd : program) tb.enqueue(cmd);
        StreamDriver<Dut> driver(tb, p);
        Rng stall_rng(seed ^ 0xF0F0u);
        unsigned guard = 0;
        const unsigned limit = 200u + ops * 64u;
        size_t seen = 0;
        while ((tb.arrivals_pending() || !driver.idle()) && guard < limit) {
            const bool stall = arm == 1 && (stall_rng.next() % 100u) < 25u;
            driver.step(stall, false, "freeze twin");
            guard++;
            if (!stall) {
                const Trace& t = tb.trace().back();
                std::ostringstream os;
                os << t.rd_en << ':' << t.rd_addr << ':' << t.req << ':'
                   << t.take << ':' << t.str_valid << ':' << t.str_ready << ':'
                   << t.str_ready_next3 << ':' << t.owned;
                logical[arm].push_back(os.str());
                seen++;
            }
        }
        REQUIRE(guard < limit);
        REQUIRE(seen > 0);
    }
    INFO("a freeze burst must not change the LOGICAL output sequence");
    REQUIRE(logical[0].size() == logical[1].size());
    for (size_t i = 0; i < logical[0].size(); i++) {
        INFO("logical cycle " << i);
        REQUIRE(logical[0][i] == logical[1][i]);
    }
}

// A fill read whose DATA-RETURN cycle is frozen: the capture stays pending and
// writes on the first unfrozen cycle, which is the one thing the freeze relies
// on the scratchpad side for. The weight plane afterwards proves it landed.
template <class Dut>
void scenario_freeze_data_return(const Params& p) {
    Tb<Dut> tb(p, 0xF20E2E00u);
    const uint32_t b_base = 0x0400u;
    tb.enqueue(tmma(0, 0x0E00u, b_base));

    unsigned guard = 0;
    while ((tb.trace().empty() || !tb.trace().back().take) && guard < 16) {
        tb.cycle(Stim{}, false, "await fill start");
        guard++;
    }
    REQUIRE(guard < 16);

    // Every one of the fill's data-return cycles is frozen, twice over: the
    // capture must stay pending (and the scratchpad must hold its answer) and
    // land on the first unfrozen cycle.
    const unsigned len = p.fill_reads();
    for (unsigned k = 0; k < len; k++) {
        tb.cycle(Stim{}, true, "frozen data return");
        tb.cycle(Stim{}, true, "frozen data return");
        tb.cycle(Stim{}, false, "fill cycle");
    }
    REQUIRE(tb.frozen() == 2u * len);

    guard = 0;
    while (!(tb.trace().back().str_valid && tb.trace().back().str_ready) &&
           guard < 32) {
        tb.cycle(Stim{}, false, "await residency");
        guard++;
    }
    REQUIRE(guard < 32);

    // The whole weight tile: a capture the freeze dropped shows up here as a
    // wrong row, not as a stall.
    for (unsigned r = 0; r < p.dim; r++) {
        const Row want = tb.tile_row(b_base, r);
        INFO("weight row " << r << " after a frozen data return");
        REQUIRE(std::equal(want.begin(), want.begin() + p.dim,
                           tb.w_plane_row(0, r).begin()));
    }
}

// ---------------------------------------------------------------------------
// The weight planes against spec section 4.6.1's schedule, stated here in
// absolute cycles rather than through the reference model.
//
// A fill decided at F presents weight read g at F+1+g; its bank row is on the
// return bus during F+2+g and written at the end of that cycle, so the logical
// rows it carries are on the plane from F+3+g. The harness holds what the flops
// hold after a driven cycle, so after driving F+k a row landed by read g shows
// the new tile exactly when k >= 2+g. A slot is held from F through S+DIM, its
// plane is read on S+1+TENSOR_ARRAY_IN_STAGE, and no fill may be decided into
// it before S+DIM+1.
// ---------------------------------------------------------------------------

// The fill read whose bank row carries logical weight row r of the tile at
// b_base: spec section 2.2 puts the row at physical chunk
// (tensor_tile_row_addr(b_base, r) - b_base) / dim, and weight read g carries
// chunks g*chunks_per_fetch .. (g+1)*chunks_per_fetch - 1.
inline unsigned weight_landing_read(const Params& p, uint32_t b_base,
                                    unsigned r) {
    const uint32_t chunk =
        (gpu_sim::isa::tensor_tile_row_addr(b_base, r) - b_base) / p.dim;
    return chunk / p.chunks_per_fetch();
}

inline bool rows_equal(const Row& a, const Row& b, unsigned dim) {
    return std::equal(a.begin(), a.begin() + dim, b.begin());
}

// Slot 0 refilled while slot 1 streams, under the emulated sequencer. Tiles
// 0..slots-1 fill slots 0..slots-1 and tile `slots` refills slot 0, which it
// may first be decided into on S0 + DIM + 1, the cycle after tile 0's hold ends
// (later when the fill engine or the read-port grant binds). The weight bases
// carry distinct section 2.2 keys, so the refill both remaps groups and moves
// every row.
//
// What is pinned, cycle by cycle:
//   * the refill decide lands on exactly that cycle and not one earlier, so the
//     plane tile 0 streams from is never refilled under it;
//   * every refilled row shows the OLD tile on every cycle before its read's
//     landing and the NEW tile from it on -- the plane is NOT whole one cycle
//     earlier than the schedule says, and a row written late shows the old
//     tile on the cycle it was due;
//   * every other slot's plane is unchanged throughout (a fill into one slot
//     never touches another), and a slot's plane is constant from the cycle it
//     is whole through the end of its hold, commit cycle included.
// With `freeze`, the data-return cycles of weight reads 0 and 2 are each
// preceded by a three-cycle freeze, with the write pending on the bus: a frozen
// cycle writes no weight store, so the plane may not move on any of them, and
// the pending row lands once, on the unfrozen cycle that follows.
template <class Dut>
void scenario_plane_refill_schedule(const Params& p, bool freeze) {
    Tb<Dut> tb(p, freeze ? 0x91A4EF00u : 0x91A4E000u);
    StreamDriver<Dut> driver(tb, p);
    const unsigned tiles = p.slots + 1u;
    std::vector<uint32_t> b(tiles);
    for (unsigned i = 0; i < tiles; i++) {
        b[i] = 0x1000u + 0x100u * ((3u + 5u * i) % 8u) + 0x0800u * i;
        tb.enqueue(tmma(i, 0x5000u + 0x100u * i, b[i]));
    }
    INFO("the refill and the tile it replaces carry distinct section 2.2 keys");
    REQUIRE(swizzle_key(b[0]) != swizzle_key(b[tiles - 1]));

    // The slot each fill lands in, and its decide cycle.
    std::vector<uint64_t> decide;
    // Plane of slot s as the schedule says it stands after a driven cycle, for
    // every slot whose tile is whole: checked after every step below.
    const auto check_whole_slots = [&](const char* what) {
        const uint64_t c = tb.cycles() - 1;
        for (unsigned i = 0; i + 1 < tiles && i < decide.size(); i++) {
            // Whole after driving F + 2 + (fetch_per_tile - 1).
            if (c < decide[i] + 1u + p.fetch_per_tile()) continue;
            // Slot 0 is refilled; its first row may change after F_r + 2.
            if (i == 0 && decide.size() == tiles &&
                c >= decide[tiles - 1] + 2u) {
                continue;
            }
            for (unsigned r = 0; r < p.dim; r++) {
                INFO(what << ": slot " << i << " row " << r << " after cycle "
                     << c << ", tile decided at " << decide[i]);
                REQUIRE(rows_equal(tb.w_plane_row(i, r), tb.tile_row(b[i], r),
                                   p.dim));
            }
        }
    };

    unsigned guard = 0;
    while (decide.size() < tiles && guard < 400) {
        const uint64_t fills = tb.fill_starts();
        driver.step(false, false, "fill the slots");
        if (tb.fill_starts() != fills) decide.push_back(tb.cycles() - 1);
        check_whole_slots("before the refill");
        guard++;
    }
    REQUIRE(guard < 400);
    REQUIRE(!driver.slot_takes().empty());
    REQUIRE(driver.slot_takes().front().second == 0u);
    const uint64_t s0 = driver.slot_takes().front().first;
    const uint64_t f_r = decide[tiles - 1];
    const uint64_t prev_last_read = decide[tiles - 2] + p.fill_reads();
    const uint64_t release_bound = s0 + p.dim + 1u;
    INFO("tile 0 started at " << s0 << "; its hold ends at S0 + DIM = "
         << (s0 + p.dim) << "; the previous fill's last read is at "
         << prev_last_read);
    // A refill the fill engine holds back is decided on the previous fill's
    // last read, under the grant that fill still holds. A refill the hold holds
    // back finds the grant released after that last read (spec section 5.7),
    // so the slot's release cycle stages the acquire and the decide lands one
    // cycle later.
    const uint64_t want_f_r = release_bound > prev_last_read
                                  ? release_bound + 1u
                                  : prev_last_read;
    REQUIRE(f_r == want_f_r);
    REQUIRE(f_r >= release_bound);
    if (p.slots == 2) {
        // At two slots the hold, not the fill engine, is what binds the
        // refill: deciding it before S0 + DIM + 1 would claim a slot still
        // streaming.
        REQUIRE(release_bound > prev_last_read);
    }

    // Slot 0 still holds tile 0 on the refill's decide cycle; the refill's
    // rows must differ from it, or the negative space below is blind.
    for (unsigned r = 0; r < p.dim; r++) {
        REQUIRE(rows_equal(tb.w_plane_row(0, r), tb.tile_row(b[0], r), p.dim));
        REQUIRE_FALSE(rows_equal(tb.tile_row(b[0], r),
                                 tb.tile_row(b[tiles - 1], r), p.dim));
    }

    // After driving F_r + k: row r shows the refill iff k >= 2 + its read.
    const auto check_refill = [&](unsigned k_done, const char* what) {
        for (unsigned r = 0; r < p.dim; r++) {
            const unsigned g = weight_landing_read(p, b[tiles - 1], r);
            const bool landed = k_done >= 2u + g;
            const Row want = tb.tile_row(landed ? b[tiles - 1] : b[0], r);
            INFO(what << ": refilled row " << r << " lands from read " << g
                 << ", F_r + " << k_done << " driven, expecting the "
                 << (landed ? "new" : "old") << " tile");
            REQUIRE(rows_equal(tb.w_plane_row(0, r), want, p.dim));
        }
    };

    const unsigned last_landing = 2u + p.fetch_per_tile() - 1u;
    for (unsigned k = 1; k <= last_landing + 1u; k++) {
        if (freeze && (k == 2u || k == 4u)) {
            for (int f = 0; f < 3; f++) {
                driver.step(true, false, "frozen weight write");
                check_refill(k - 1u, "frozen cycle");
                check_whole_slots("frozen cycle");
            }
        }
        driver.step(false, false, "refill");
        check_refill(k, "refill");
        check_whole_slots("refill");
    }

    // The refill is whole; it must hold through its commit and its whole
    // stream, and every other slot with it.
    guard = 0;
    while ((driver.slot_takes().size() < tiles ||
            tb.cycles() <= driver.slot_takes()[tiles - 1].first + p.dim + 2u) &&
           guard < 200) {
        driver.step(false, false, "refill held");
        check_refill(last_landing + 1u, "refill held");
        check_whole_slots("refill held");
        guard++;
    }
    REQUIRE(guard < 200);
    REQUIRE(driver.slot_takes()[tiles - 1].second == 0u);
}

}  // namespace tensor_stage_tb

#endif  // RTL_TB_TENSOR_STAGE_TB_TENSOR_STAGE_COMMON_H_
