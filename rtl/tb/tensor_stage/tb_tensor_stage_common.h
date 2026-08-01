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
//   - the REGISTERED group (smem_owned_q, the two read-out data ports and their
//     valids, burst_data_valid_q) must not have moved — every backward input
//     (str_take, stall) and the whole read-out index port are COMBINATIONAL by
//     the port contract, so this is the half of the contract that says they may
//     not reach a flop output without an edge;
//   - the SHOW-AHEAD / BACKWARD group (str_*, smem_rd_en / smem_rd_addr,
//     smem_req, seq_take, smem_acquire) is sampled and compared, because that
//     phase IS the cycle it is presented during.
//
// THE READ-OUT IS TWO CYCLES. An index driven during cycle X is answered on the
// port during cycle X+2 — the offset the stream sequencer's C-2 lead exists
// for. The harness samples the flops AFTER an edge, so what it holds once cycle
// X+1 has been driven is the port's value during X+2: a scenario that drives
// index i on its i-th driven cycle reads row i-1 back after that cycle.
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
#include "tensor_stage_model.h"

#include "gpu_sim/isa.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <sstream>
#include <string>
#include <vector>

namespace tensor_stage_tb {

using fifo_tb::Rng;
using fifo_tb::seed_from_env;
using fifo_tb::soak_scale;

// What a soak sweep must have REACHED for its pass to mean anything. A sweep
// that never ran a fill, never hit the reuse compare and never froze burned
// cycles without visiting the corners it exists for.
struct Coverage {
    uint64_t reads = 0;
    uint64_t fills = 0;
    uint64_t reuse = 0;
    uint64_t frozen = 0;
    uint64_t takes = 0;
};

// ---------------------------------------------------------------------------
// The scratchpad the streamer reads
// ---------------------------------------------------------------------------

// byte(addr) = f(seed, addr). Address-keyed rather than sequence-keyed is the
// load-bearing property: two consumers of the same address — the bytes driven
// into the DUT and the tile a scenario computes its expectation from — agree
// with no coordination, and an A tile reused across two TMMAs is the same tile
// both times.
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
    bool port_busy = false;    // smem_port_busy_q
    bool w_rd = false;
    unsigned w_slot = 0;
    unsigned w_row = 0;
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
    uint64_t reuse_fills() const { return reuse_fills_; }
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
        dut_.w_rd_en = 0;
        dut_.w_rd_slot = 0;
        dut_.w_rd_row = 0;
        dut_.a_rd_en = 0;
        dut_.a_rd_slot = 0;
        dut_.a_rd_row = 0;
        dut_.smem_port_busy_q = 0;
        dut_.str_take = 0;
        dut_.stall = 0;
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
        reuse_fills_ = 0;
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
        in.w_rd_en = stim.w_rd;
        in.w_rd_slot = stim.w_slot;
        in.w_rd_row = stim.w_row;
        in.a_rd_en = stim.a_rd;
        in.a_rd_slot = stim.a_slot;
        in.a_rd_row = stim.a_row;
        in.smem_port_busy = stim.port_busy;
        in.str_take = stim.take;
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
        if (stim.w_rd && !model_.w_read_defined(in)) {
            FAIL("scenario bug: a weight read aimed at slot " << stim.w_slot
                 << ", whose section 2.2 key no fill has established, " << tag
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
        // prediction (which the compare above has just proved equal). A fill
        // starts on the cycle a TMMA is admitted; a burst fires on the cycle an
        // admitted TMEMLD is taken.
        const bool fill_start =
            want.seq_take && in.seq_valid && in.seq_cmd.op == Op::TMMA;
        if (fill_start) {
            fill_starts_++;
            if (model_.a_reuse_hit(in)) reuse_fills_++;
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

    // The 128 bytes of the aligned bank row at `address`.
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

    // The read-out ports, as the flops hold them after the last driven cycle.
    Row w_rd_data() const { return last_reg_.w_rd_data; }
    Row a_rd_data() const { return last_reg_.a_rd_data; }
    bool w_rd_valid() const { return last_reg_.w_rd_valid; }
    bool a_rd_valid() const { return last_reg_.a_rd_valid; }
    bool owned() const { return last_reg_.smem_owned; }
    bool burst_data_valid() const { return last_reg_.burst_data_valid; }

 private:
    void drive(const Inputs& in, bool stall) {
        dut_.seq_valid_q = in.seq_valid ? 1 : 0;
        dut_.seq_cmd_q = in.seq_cmd.packed();
        dut_.inflight_full_q = in.inflight_full ? 1 : 0;
        dut_.w_rd_en = in.w_rd_en ? 1 : 0;
        dut_.w_rd_slot = static_cast<uint8_t>(in.w_rd_slot);
        dut_.w_rd_row = static_cast<uint8_t>(in.w_rd_row);
        dut_.a_rd_en = in.a_rd_en ? 1 : 0;
        dut_.a_rd_slot = static_cast<uint8_t>(in.a_rd_slot);
        dut_.a_rd_row = static_cast<uint8_t>(in.a_rd_row);
        dut_.smem_port_busy_q = in.smem_port_busy ? 1 : 0;
        dut_.str_take = in.str_take ? 1 : 0;
        dut_.stall = stall ? 1 : 0;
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
        c.str_w_slot = static_cast<unsigned>(dut_.str_w_slot);
        c.str_a_slot = static_cast<unsigned>(dut_.str_a_slot);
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
        r.w_rd_valid = dut_.w_rd_valid_q != 0;
        r.a_rd_valid = dut_.a_rd_valid_q != 0;
        r.burst_data_valid = dut_.burst_data_valid_q != 0;
        r.w_rd_data = wide_row(dut_.w_rd_data_q);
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

    // The data ports carry no qualifier of their own between reads, so they are
    // compared only where the reference knows what they must hold.
    bool registered_matches(const RegOut& got, const RegOut& want) const {
        if (got.smem_owned != want.smem_owned) return false;
        if (got.w_rd_valid != want.w_rd_valid) return false;
        if (got.a_rd_valid != want.a_rd_valid) return false;
        if (got.burst_data_valid != want.burst_data_valid) return false;
        if (want.w_rd_valid && want.w_rd_data_known &&
            !std::equal(want.w_rd_data.begin(), want.w_rd_data.begin() + p_.dim,
                        got.w_rd_data.begin())) {
            return false;
        }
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
                 << " REUSE=" << p_.a_reuse << "): expected " << want.str()
                 << " w=" << row_str(want.w_rd_data, p_.dim) << " a="
                 << row_str(want.a_rd_data, p_.dim) << ", got " << last_reg_.str()
                 << " w=" << row_str(last_reg_.w_rd_data, p_.dim) << " a="
                 << row_str(last_reg_.a_rd_data, p_.dim));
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
              want.str_w_slot == got.str_w_slot &&
              (!want.str_uses_slot || want.str_a_slot == got.str_a_slot) &&
              want.str_ready == got.str_ready &&
              want.str_ready_next3 == got.str_ready_next3));
        if (!same) {
            FAIL("presented-output mismatch at " << tag << " cycle " << cycles_
                 << " (SLOTS=" << p_.slots << " ADMIT=" << p_.admit_depth
                 << " REUSE=" << p_.a_reuse << "): expected " << want.str()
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
    uint64_t reuse_fills_ = 0;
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
    REQUIRE_FALSE(tb.w_rd_valid());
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
// rule, one aligned read per cycle on consecutive cycles from the fill's start.
// The expectation below is written from that sentence, not from the model.
template <class Dut>
void scenario_fill_read_order_cold(const Params& p) {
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

    std::vector<unsigned> got;
    std::vector<uint64_t> read_cycles;
    for (int i = 0; i < 8; i++) {
        const Comb c = tb.cycle(Stim{}, false, "cold fill");
        if (c.smem_rd_en) {
            got.push_back(c.smem_rd_addr);
            read_cycles.push_back(tb.cycles() - 1);
        }
    }

    const unsigned rb = p.row_bytes();
    const std::vector<unsigned> want = {
        (b_base / rb) * rb,          // phase B, first covering row
        (b_base / rb) * rb + rb,     // phase B, ascending
        (a_base / rb) * rb,          // phase A, first covering row
        (a_base / rb) * rb + rb,     // phase A, ascending
    };
    INFO("fill read addresses must be spec section 4.6.1's pinned B-then-A "
         "ascending walk");
    REQUIRE(got == want);
    // One read per fill cycle, on CONSECUTIVE cycles: a gap would be a fill the
    // address generator spread out, which the fixed-count walk forbids.
    REQUIRE(read_cycles.size() == want.size());
    for (size_t i = 1; i < read_cycles.size(); i++) {
        REQUIRE(read_cycles[i] == read_cycles[i - 1] + 1);
    }
}

// The same claim for an A-operand REUSE hit: the fill IS the B phase alone and
// ends when B's last row retires — the A phase is absent entirely, not deferred.
template <class Dut>
void scenario_fill_read_order_reuse(const Params& p) {
    Tb<Dut> tb(p, 0xF111BEEFu);
    const uint32_t a_base = 0x0700u;
    const uint32_t b0 = 0x0100u;
    const uint32_t b1 = 0x0300u;
    tb.enqueue(tmma(0, a_base, b0));
    tb.enqueue(tmma(1, a_base, b1));  // same activation tile: the reuse hit

    std::vector<unsigned> got;
    for (int i = 0; i < 16; i++) {
        const Comb c = tb.cycle(Stim{}, false, "reuse fill");
        if (c.smem_rd_en) got.push_back(c.smem_rd_addr);
    }

    const unsigned rb = p.row_bytes();
    std::vector<unsigned> want = {
        (b0 / rb) * rb, (b0 / rb) * rb + rb,
        (a_base / rb) * rb, (a_base / rb) * rb + rb,
    };
    if (p.a_reuse != 0) {
        // The second fill is the B phase alone.
        want.push_back((b1 / rb) * rb);
        want.push_back((b1 / rb) * rb + rb);
    } else {
        // With the compare disabled every fill fetches both tiles, which is what
        // the knob is documented to mean.
        want.push_back((b1 / rb) * rb);
        want.push_back((b1 / rb) * rb + rb);
        want.push_back((a_base / rb) * rb);
        want.push_back((a_base / rb) * rb + rb);
    }
    INFO("a reuse fill is the B phase alone (spec section 4.6.1)");
    REQUIRE(got == want);
    if (p.a_reuse != 0) {
        REQUIRE(tb.reuse_fills() == 1u);
    } else {
        REQUIRE(tb.reuse_fills() == 0u);
    }
}

// The START GATE. str_ready asserts EXACTLY at fill_start + fetch_cycles — 4
// cold, 2 on a reuse hit — and str_ready_next3 leads it by exactly two cycles,
// which is the lead the two-cycle read-out obliges the sequencer to take.
// The negative space is the point: every intermediate cycle is checked.
template <class Dut>
void scenario_start_gate(const Params& p) {
    for (int arm = 0; arm < 2; arm++) {
        const bool reuse_arm = arm == 1;
        Tb<Dut> tb(p, 0x57A47E00u + static_cast<uint32_t>(arm));
        const uint32_t a_base = 0x0900u;
        tb.enqueue(tmma(0, a_base, 0x0400u));

        unsigned guard = 0;
        while ((tb.trace().empty() || !tb.trace().back().take) && guard < 16) {
            tb.cycle(Stim{}, false, "await fill start");
            guard++;
        }
        REQUIRE(guard < 16);
        uint64_t start = tb.cycles() - 1;
        unsigned len = 2u * p.fetch_per_tile();

        if (reuse_arm) {
            // Hand the first op to the sequencer before the reusing one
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
                tb.cycle(Stim{}, false, "await reuse fill start");
                guard++;
            }
            REQUIRE(guard < 64);
            start = tb.cycles() - 1;
            len = p.a_reuse != 0 ? p.fetch_per_tile() : 2u * p.fetch_per_tile();
        }

        // Run past the fill so the whole window, including the cycle the gate
        // opens on, is on the trace before any of it is asserted over.
        for (unsigned k = 0; k < len; k++) {
            tb.cycle(Stim{}, false, "fill window");
        }
        REQUIRE(tb.trace().size() > start + len);

        // NEGATIVE SPACE: from the fill's start cycle the slot may not be
        // reported ready on ANY intermediate cycle, and the one-cycle lookahead
        // must assert on exactly one of them — the last read.
        for (unsigned k = 0; k < len; k++) {
            const Trace& t = tb.trace()[static_cast<size_t>(start + k)];
            INFO("fill start " << start << " length " << len << ", offset " << k);
            REQUIRE(t.str_valid);
            REQUIRE_FALSE(t.str_ready);
            // The lookahead is the last TWO fill cycles and no earlier one:
            // asserting sooner would hand the sequencer a start it cannot
            // honor, and later would cost the array a beat.
            REQUIRE(t.str_ready_next3 == (k + 2 >= len));
        }
        const Trace& ready = tb.trace()[static_cast<size_t>(start + len)];
        INFO("the start gate asserts at fill_start + fetch_cycles = "
             << (start + len));
        REQUIRE(ready.str_valid);
        REQUIRE(ready.str_ready);
        REQUIRE(ready.str_ready_next3);
    }
}

// The section 2.2 UN-PERMUTATION at read-out, across every key. The reference
// tile is read through the sim's own tensor_tile_row_addr(), the single
// authority for the permutation, so this checks the DUT against the sim's
// helper rather than against the model's restatement of it — and it checks that
// restatement too.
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
        const unsigned slot_w = 0;  // the first fill takes the first slot pair
        const unsigned slot_a = 0;

        // Every logical row, out of both ports, one index per cycle — and the
        // row it addressed lands two cycles later, which the harness holds one
        // driven cycle after that index.
        for (unsigned i = 0; i <= p.dim; i++) {
            Stim stim;
            if (i < p.dim) {
                stim.w_rd = true;
                stim.w_slot = slot_w;
                stim.w_row = i;
                stim.a_rd = true;
                stim.a_slot = slot_a;
                stim.a_row = i;
            }
            tb.cycle(stim, false, "read-out");
            if (i < 1) continue;
            const unsigned r = i - 1;
            const Row want_w = tb.tile_row(b_base, r);
            const Row want_a = tb.tile_row(a_base, r);
            INFO("key " << key << " logical row " << r << " want "
                 << row_str(want_w, p.dim) << " got "
                 << row_str(tb.w_rd_data(), p.dim) << " chunk "
                 << swizzle_chunk(r, key));
            REQUIRE(tb.w_rd_valid());
            REQUIRE(tb.a_rd_valid());
            REQUIRE(std::equal(want_w.begin(), want_w.begin() + p.dim,
                               tb.w_rd_data().begin()));
            REQUIRE(std::equal(want_a.begin(), want_a.begin() + p.dim,
                               tb.a_rd_data().begin()));
        }
    }
}

// The READ-DURING-WRITE BYPASS, at the tightest case the unit's header names: a
// reuse fill's first weight row is needed at F+1, the very cycle the bank row
// carrying it lands on smem_rd_data_q and one cycle before it is in the flop
// array. Deleting the bypass loses that beat.
template <class Dut>
void scenario_rdw_bypass(const Params& p) {
    Tb<Dut> tb(p, 0xB4BA5500u);
    const uint32_t a_base = 0x0A00u;
    const uint32_t b0 = 0x0100u;
    const uint32_t b1 = 0x0500u;
    tb.enqueue(tmma(0, a_base, b0));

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
    tb.enqueue(tmma(1, a_base, b1));

    const unsigned second_slot = 1u % p.slots;

    // The sequencer starts the weight run on the cycle str_ready_next3 first
    // asserts — S-2 for a tile starting at S. On a REUSE fill that cycle is the
    // fill's own start: the row is still on smem_rd_data_q and the per-slot
    // swizzle key has not been written, so the forward and the bypass are both
    // load-bearing on that one index. `elapsed` counts cycles since the run
    // began; index `elapsed` goes in on that cycle and the row it addresses is
    // on the port two cycles later, which the harness holds once the following
    // cycle has been driven — so row r is read back at elapsed = r + 2.
    unsigned elapsed = 0;
    uint64_t start_cycle = 0;
    bool running = false;
    guard = 0;
    while (elapsed <= p.dim && guard < 64) {
        Stim stim;
        if (!running) {
            const Comb pk = tb.peek();
            if (pk.str_valid && pk.str_uses_slot && pk.str_ready_next3) {
                running = true;
                start_cycle = tb.cycles();
                REQUIRE(pk.str_w_slot == second_slot);
            }
        }
        if (running && elapsed < p.dim) {
            stim.w_rd = true;
            stim.w_slot = second_slot;
            stim.w_row = elapsed;
        }
        tb.cycle(stim, false, "bypassed weight run");
        if (running) {
            elapsed++;
            if (elapsed >= 2u) {
                const unsigned r = elapsed - 2u;
                const Row want = tb.tile_row(b1, r);
                INFO("weight row " << r << " of the second tile, run started at "
                     << start_cycle << ", want " << row_str(want, p.dim)
                     << " got " << row_str(tb.w_rd_data(), p.dim));
                REQUIRE(tb.w_rd_valid());
                REQUIRE(std::equal(want.begin(), want.begin() + p.dim,
                                   tb.w_rd_data().begin()));
            }
        }
        guard++;
    }
    REQUIRE(guard < 64);
    REQUIRE(elapsed == p.dim + 1u);
    // On the reuse arm the run must have begun on the fill's own start cycle:
    // if it began later the zero-margin case was never exercised and the
    // bypass was not the thing under test.
    if (p.a_reuse != 0) {
        REQUIRE(tb.trace()[static_cast<size_t>(start_cycle)].rd_en);
        REQUIRE(tb.trace()[static_cast<size_t>(start_cycle)].take);
    }
}

// TMEMLD NON-OVERLAP (spec section 4.6.1): an admitted TMEMLD blocks every fill
// start through its burst cycle, the burst is a SINGLE full-bandwidth read at
// the burst base, and burst_data_valid_q qualifies the return one cycle later.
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

    // The burst: exactly one read, at the burst base, on the take cycle.
    Stim take;
    take.take = true;
    const Comb burst = tb.cycle(take, false, "burst");
    REQUIRE(burst.smem_rd_en);
    REQUIRE(burst.smem_rd_addr == burst_base);
    REQUIRE_FALSE(burst.seq_take);  // no fill may start on the burst cycle
    const uint64_t burst_cycle = tb.cycles() - 1;
    REQUIRE(burst_cycle > admit_cycle);
    // The returned bank row is qualified for the cluster one cycle later.
    REQUIRE(tb.burst_data_valid());

    // And the blocked fill starts the cycle AFTER the burst, not on it.
    const Comb after = tb.cycle(Stim{}, false, "post-burst fill");
    REQUIRE(after.seq_take);
    REQUIRE(after.smem_rd_en);
    REQUIRE_FALSE(tb.burst_data_valid());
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
    const uint64_t grant_cycle = tb.cycles();

    // Clause (b): the grant is held for the whole fill and for no longer, and
    // the acquire wire is asserted on the staging cycle alone.
    const unsigned len = 2u * p.fetch_per_tile();
    for (unsigned k = 0; k < len; k++) {
        const Comb c = tb.cycle(Stim{}, false, "fill under grant");
        REQUIRE(c.smem_rd_en);
        REQUIRE(c.smem_req);
        REQUIRE_FALSE(c.smem_acquire);
        REQUIRE(tb.owned());
    }
    REQUIRE(tb.cycles() == grant_cycle + len);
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
// It decides at cycle C off str_ready_next3 — the two-cycle lookahead — and the
// tile's weight stream then begins at S = C + 2. The read-out is two cycles, so
// weight beat r is indexed at S+r-2 (beat 0 at C, the same cycle as the
// decision, which is exactly why the unit leaves the index port combinational)
// and activation beat i at S+i-1. `str_take` is asserted at S. Weight streams
// of consecutive TMMAs run back to back (spec section 4.6.1), which is what
// makes the pair-slot pressure real.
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
                    if (uses_slot_) {
                        w_slot_ = c.str_w_slot;
                        a_slot_ = c.str_a_slot;
                        w_left_ = p_.dim;
                        a_delay_ = 1;
                        a_left_ = p_.dim;
                        take_in_ = 2;
                        cadence_ = p_.dim;
                    } else {
                        // No buffer read, so no lead: an overwrite op is taken
                        // on the cycle it is decided.
                        take_in_ = 0;
                        cadence_ = 1;
                    }
                }
            }
        }

        Stim stim;
        stim.take = take_armed_ && take_in_ == 0;
        if (w_left_ > 0) {
            stim.w_rd = true;
            stim.w_slot = w_slot_;
            stim.w_row = p_.dim - w_left_;
        }
        if (a_delay_ == 0 && a_left_ > 0) {
            stim.a_rd = true;
            stim.a_slot = a_slot_;
            stim.a_row = p_.dim - a_left_;
        }

        tb_->cycle(stim, stall, tag);
        if (stall) return;

        if (stim.w_rd) w_left_--;
        if (a_delay_ > 0) {
            a_delay_--;
        } else if (stim.a_rd) {
            a_left_--;
        }
        if (stim.take) {
            take_armed_ = false;
            takes_++;
            if (uses_slot_) streams_++;
        } else if (take_armed_ && take_in_ > 0) {
            take_in_--;
        }
        if (cadence_ > 0) cadence_--;
    }

    bool idle() const {
        return !take_armed_ && w_left_ == 0 && a_left_ == 0;
    }
    uint64_t takes() const { return takes_; }
    uint64_t streams() const { return streams_; }

 private:
    Tb<Dut>* tb_;
    Params p_;
    bool take_armed_ = false;
    bool uses_slot_ = false;
    unsigned take_in_ = 0;
    unsigned cadence_ = 0;
    unsigned w_slot_ = 0;
    unsigned a_slot_ = 0;
    unsigned w_left_ = 0;
    unsigned a_delay_ = 0;
    unsigned a_left_ = 0;
    uint64_t takes_ = 0;
    uint64_t streams_ = 0;
};

// The header's A-STORE ROUND-ROBIN safety claim, tried rather than trusted: a
// reuse hit serves the resident activation store while a new weight tile fills
// over it, and the next cold fill that lands on that store must not overwrite
// it before its last reader's last read. The sequence is engineered to reach
// exactly that: one cold fill, one reuse hit, then cold fills that walk the
// activation pointer all the way back around.
template <class Dut>
void scenario_a_store_round_robin(const Params& p) {
    Tb<Dut> tb(p, 0xA570CCEEu);
    const uint32_t a_shared = 0x0D00u;
    tb.enqueue(tmma(0, a_shared, 0x0100u));   // cold: writes activation store 0
    tb.enqueue(tmma(1, a_shared, 0x0300u));   // reuse: reads activation store 0
    for (unsigned i = 0; i < p.slots + 1u; i++) {
        // Cold fills that walk the activation pointer around and back onto
        // store 0, each as early as the pair-slot rule lets it start.
        tb.enqueue(tmma(2 + i, 0x1000u + i * 0x100u, 0x0500u + i * 0x100u));
    }

    StreamDriver<Dut> driver(tb, p);
    unsigned guard = 0;
    while ((tb.arrivals_pending() || !driver.idle()) && guard < 4000) {
        driver.step(false, false, "a-store round robin");
        guard++;
    }
    REQUIRE(guard < 4000);
    // Every activation beat of every op was compared against the reference on
    // the cycle it was presented; reaching here with the streams run is the
    // claim holding. The counts keep the scenario from passing vacuously.
    REQUIRE(driver.streams() == p.slots + 3u);
    if (p.a_reuse != 0) REQUIRE(tb.reuse_fills() >= 1u);
}

// A long mixed run under the emulated sequencer, with take-side backpressure
// and freeze bursts. Every cycle is compared; what this adds over the directed
// scenarios is the interleaving they cannot enumerate.
template <class Dut>
void scenario_soak(const Params& p, uint32_t seed, unsigned ops,
                   unsigned stall_pct, unsigned hold_pct, unsigned reuse_pct,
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
            const bool reuse = (rng.next() % 100u) < reuse_pct;
            if (!reuse) last_a = 0x2000u + (rng.next() % 24u) * 0x100u;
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
        cov->reuse += tb.reuse_fills();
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
// on the scratchpad side for. The row read out afterwards proves it landed.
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
    const unsigned len = 2u * p.fetch_per_tile();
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

    // The whole tile back out: a capture the freeze dropped shows up here as a
    // wrong row, not as a stall.
    for (unsigned i = 0; i <= p.dim; i++) {
        Stim stim;
        if (i < p.dim) {
            stim.w_rd = true;
            stim.w_slot = 0;
            stim.w_row = i;
        }
        tb.cycle(stim, false, "post-freeze read-out");
        if (i < 1) continue;
        const Row want = tb.tile_row(b_base, i - 1);
        INFO("weight row " << (i - 1) << " after a frozen data return");
        REQUIRE(tb.w_rd_valid());
        REQUIRE(std::equal(want.begin(), want.begin() + p.dim,
                           tb.w_rd_data().begin()));
    }
}

}  // namespace tensor_stage_tb

#endif  // RTL_TB_TENSOR_STAGE_TB_TENSOR_STAGE_COMMON_H_
