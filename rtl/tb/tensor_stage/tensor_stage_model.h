// tensor_stage_model — the tensor_stage port contract restated as a fill
// engine, a slot ledger, an admit queue and a logical-indexed read-out.
//
// Written from rtl/core/tensor_stage.sv's HEADER, spec sections 4.6.1 / 5.7,
// timing_discipline.md row 21(a), and the sim's cycle-accounting functions
// (compute_stage_fetch_cycles / compute_stage_slots_in_use /
// compute_stage_fill_startable / compute_needs_smem_request / fill_read_at in
// sim/src/timing/tensor_unit.cpp). Nothing here is derived from the DUT's
// observed behavior, and nothing reads the DUT's internals: every quantity
// below is either a boundary signal or a piece of state the header names as
// architectural.
//
// TWO OUTPUT GROUPS, TWO SAMPLING POINTS.
//   - comb() is what the unit presents DURING a cycle: the show-ahead admitted
//     view (str_*), the scratchpad address port (smem_rd_en / smem_rd_addr),
//     the ownership request level (smem_req), and the two backward pulses
//     (seq_take, smem_acquire). It is a function of committed state and this
//     cycle's inputs, so it must be read BEFORE step().
//   - step() advances the committed state; out() is what the flops hold AFTER
//     the edge, i.e. what a consumer sees during the NEXT cycle
//     (smem_owned_q, the two read-out data ports and their valids, and
//     burst_data_valid_q).
//
// THE FILL DECISION IS PIPELINED: DECIDE AT k, ACT AT k+1. Admitting an op and
// presenting its first scratchpad read are one cycle apart. The decision cycle
// captures the whole fill descriptor (slot and both operand bases); every read
// address from then on is a function of that descriptor and the read index
// alone, and nothing on a read cycle reaches back into the arriving command.
// The engine accepts the next decision on the cycle the fill in progress
// presents its LAST read, so back-to-back fills keep one-cycle read spacing.
//
// THE FILL READ ORDER AND LENGTH ARE THE MODEL'S SHAPE, NOT RULES IT CHECKS. A
// fill is a fixed-count walk of exactly 2 * fetch_per_tile aligned bank-row
// reads, EVERY fill: fetch_per_tile rows of the weight tile ascending from
// floor(b_base / row_bytes) * row_bytes, then fetch_per_tile rows of the
// activation tile on the same rule. There is no residency compare and no
// shortened fill — an incoming TMMA whose activation base equals the previous
// one's refetches it like any other. A DUT that walked A first, walked
// descending, dropped a phase or skipped a refetch presents a different address
// on the first cycle it diverges.
//
// FREEZE. `stall` is the arbiter's REGISTERED writeback-stall freeze: high
// means this cycle's edge is frozen. Every register holds, and the three
// outgoing pulses (seq_take, smem_rd_en, smem_acquire) are suppressed; the
// request LEVEL smem_req is a pure function of committed state
// and is deliberately NOT freeze-folded, matching the timing model, where the
// request condition is recomputed on every evaluate while only the grant
// register is gated.
//
// SECTION 2.2 NORMALIZATION IS ON THE WRITE PATH. The buffer holds tile rows in
// LOGICAL order: the landing bank row is permuted on its way into the store, so
// the read side is a plain row-indexed lookup carrying no key. The permutation
// preserves bit 3, so one bank row's chunks are exactly one aligned group of
// chunks_per_fetch logical rows, permuted among themselves.
//
// THE READ-OUT IS THREE STAGES AND HAS NO READ-DURING-WRITE BYPASS. An index
// driven during cycle X is captured at X, decoded at X+1, muxed at X+2 and on
// the port during X + rd_lead. The buffer flops are the only source the mux
// has; the scratchpad return bus is not wired into it, which is safe because no
// operand beat is ever muxed on a cycle its row is still on that bus (the
// unit's read-out window table).
//
// INTERFACE LEGALITY. Straddling operand bases (spec section 4.6.1's operand
// rule C1), a take with no admitted view, a TMEMLD take without a committed
// grant, and a read aimed at a slot no fill has claimed are undefined by the
// contract. The predicates below name each one so a harness can refuse to
// drive it rather than tolerate it.
#ifndef RTL_TB_TENSOR_STAGE_TENSOR_STAGE_MODEL_H_
#define RTL_TB_TENSOR_STAGE_TENSOR_STAGE_MODEL_H_

#include "tensor_cmd_fe_model.h"

#include <array>
#include <cstdint>
#include <deque>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tensor_stage_tb {

using tensor_cmd_fe_tb::Cmd;
using tensor_cmd_fe_tb::clog2;
using tensor_cmd_fe_tb::Op;

// One tile row: DIM INT8 lanes, the 128-bit unit both read ports carry.
constexpr unsigned kMaxDim = 16;
using Row = std::array<uint8_t, kMaxDim>;

// One aligned bank row: BANKS * 4 bytes, the full-bandwidth fetch width.
constexpr unsigned kMaxBankRowBytes = 128;
using BankRow = std::array<uint8_t, kMaxBankRowBytes>;

struct Params {
    unsigned slots = 2;        // spec 4.6.1 tensor_stage_pair_slots
    unsigned dim = 16;         // spec 4.6.1 tensor_array_dim
    unsigned banks = 16;       // spec 5.7 shared_mem_banks
    unsigned tmem_cols = 32;   // spec 2.2.1 TMEM_COLS, one row's INT32 words
    unsigned admit_depth = 12;  // admitted-but-not-started capacity
    // tensor_pkg::TENSOR_RD_LEAD -- the read-out depth: INDEX CAPTURE, SELECT,
    // MUX, so a row indexed at X is on the port during X + rd_lead.
    unsigned rd_lead = 3;

    unsigned row_bytes() const { return banks * 4u; }
    unsigned tile_bytes() const { return dim * dim; }
    // Tile rows one bank-row fetch carries.
    unsigned chunks_per_fetch() const { return row_bytes() / dim; }
    // The fixed fill length per tile under the operand rule.
    unsigned fetch_per_tile() const { return tile_bytes() / row_bytes(); }
    // Every fill fetches BOTH tiles, so the whole fill length is a constant.
    unsigned fill_reads() const { return 2u * fetch_per_tile(); }
    // The fill read index from which the slot is resident within rd_lead
    // cycles: a fill decided at F is resident at F + fill_reads + 1 and its
    // read index k runs at F + 1 + k, so the condition is
    // k >= fill_reads - rd_lead. It CLAMPS AT 0 rather than reaching back to
    // the decide cycle, which would carry the admission cone into the
    // sequencer's start decision.
    unsigned lead_index() const {
        return fill_reads() > rd_lead ? fill_reads() - rd_lead : 0u;
    }
    // A TMEMLD's burst length (spec 2.2.1): one TMEM row is tmem_cols INT32
    // words and one bank-row read delivers `banks` of them, so the move is this
    // many reads on consecutive cycles. The sim's tmemld_burst_cycles().
    unsigned burst_beats() const {
        return (tmem_cols + banks - 1u) / banks;
    }
    // The §2.2 key's split at the bank-row boundary: the low bits permute
    // WITHIN the landing row, the high bits REMAP which logical group that row
    // carries. The high slice is empty where a bank row spans the whole
    // 8-row swizzle group, which is where the remap vanishes.
    unsigned sub_key_mask() const { return chunks_per_fetch() - 1u; }
    unsigned group_key_shift() const {
        unsigned shift = 0;
        while ((1u << shift) < chunks_per_fetch()) shift++;
        return shift;
    }
};

// The spec section 2.2 intra-tile XOR row swizzle key of a tile at `base`, and
// the un-permutation isa.h's tensor_tile_row_addr() defines: logical row r of
// that tile occupies physical chunk (r & 8) | ((r & 7) ^ T). Restated here on
// the CHUNK INDEX rather than on the byte address, which is the form the fill
// write crossbar needs; tb_tensor_stage_common.h proves the two agree against
// the sim's own helper across every key.
inline unsigned swizzle_key(unsigned base) { return (base >> 8) & 7u; }
inline unsigned swizzle_chunk(unsigned row, unsigned key) {
    return (row & 8u) | ((row & 7u) ^ key);
}

// Spec section 4.6.1's operand rule C1 pins every TMMA operand base and every
// TMEMLD burst base to a bank-row multiple, which is what makes a fill a
// fixed-count walk. A base that straddles one is a fatal fault at issue
// (PANIC_TENSOR_OPERAND_ALIGN), never a longer fill, so a harness refuses to
// drive it rather than absorbing it.
inline bool straddles(const Params& p, unsigned base) {
    return (base % p.row_bytes()) != 0u;
}

// The address a fill presents on its read index `k` — fill_read_at(), stated
// as the pinned order rather than recovered from a cycle count.
inline unsigned fill_read_address(const Params& p, unsigned a_base,
                                  unsigned b_base, unsigned k) {
    const bool in_b = k < p.fetch_per_tile();
    const unsigned tile_base = in_b ? b_base : a_base;
    const unsigned phase_index = in_b ? k : (k - p.fetch_per_tile());
    return (tile_base - (tile_base % p.row_bytes())) +
           phase_index * p.row_bytes();
}

// ---------------------------------------------------------------------------
// Boundary vectors
// ---------------------------------------------------------------------------

struct Inputs {
    bool seq_valid = false;
    Cmd seq_cmd;
    bool inflight_full = false;

    // The read-out index port is COMBINATIONAL in (the synchronous-RAM
    // ren/raddr shape): presented during cycle X, captured at X, data on the
    // port at X + rd_lead.
    bool w_rd_en = false;
    unsigned w_rd_slot = 0;
    unsigned w_rd_row = 0;
    bool a_rd_en = false;
    unsigned a_rd_slot = 0;
    unsigned a_rd_row = 0;

    BankRow smem_rd_data{};
    bool smem_port_busy = false;

    bool str_take = false;
    // The stream sequencer's report that an op it has TAKEN has not yet
    // reached its start cycle. It qualifies the TMEMLD clause of the request
    // level so that "next to start" means the START cursor rather than the
    // admit head (tensor_seq.sv's THE START-CURSOR GAP).
    bool start_gap = false;
};

// Presented DURING a cycle.
struct Comb {
    bool str_valid = false;
    Cmd str_cmd;
    unsigned str_w_slot = 0;
    unsigned str_a_slot = 0;
    bool str_uses_slot = false;
    // str_ready / str_ready_next3 are qualified by str_valid: the admitted view
    // is what they describe, and nothing says what they carry without one.
    bool str_ready = false;
    // str_ready rd_lead cycles early — the lead the three-cycle read-out
    // obliges the stream sequencer to take.
    bool str_ready_next3 = false;

    bool smem_rd_en = false;
    unsigned smem_rd_addr = 0;

    bool smem_req = false;
    bool seq_take = false;
    bool smem_acquire = false;

    std::string str() const {
        std::ostringstream os;
        os << "{str=" << str_valid;
        if (str_valid) {
            os << ":" << str_cmd.str() << " w" << str_w_slot << "/a"
               << str_a_slot << (str_uses_slot ? " slot" : " noslot")
               << " rdy=" << str_ready << " rdyn=" << str_ready_next3;
        }
        os << " rd=" << smem_rd_en;
        if (smem_rd_en) os << "@0x" << std::hex << smem_rd_addr << std::dec;
        os << " req=" << smem_req << " take=" << seq_take << " acq="
           << smem_acquire << "}";
        return os.str();
    }
};

// Held AFTER the edge.
struct RegOut {
    bool smem_owned = false;
    bool w_rd_valid = false;
    Row w_rd_data{};
    bool w_rd_data_known = false;  // the addressed row had been filled
    bool a_rd_valid = false;
    Row a_rd_data{};
    bool a_rd_data_known = false;
    bool burst_data_valid = false;

    std::string str() const {
        std::ostringstream os;
        os << "{own=" << smem_owned << " wv=" << w_rd_valid << " av="
           << a_rd_valid << " bv=" << burst_data_valid << "}";
        return os.str();
    }
};

inline std::string row_str(const Row& row, unsigned dim) {
    std::ostringstream os;
    os << "[";
    for (unsigned i = 0; i < dim; i++) {
        if (i != 0) os << " ";
        os << std::hex << static_cast<unsigned>(row[i]) << std::dec;
    }
    os << "]";
    return os.str();
}

// ---------------------------------------------------------------------------
// The contract
// ---------------------------------------------------------------------------

class Model {
 public:
    explicit Model(const Params& params) : p_(params) {
        // The swizzle expression is defined on a 4-bit row index with a 3-bit
        // key (spec 2.2); a different DIM needs it re-derived first, so the
        // model refuses to pretend it generalizes.
        if (p_.dim != 16) {
            throw std::invalid_argument(
                "tensor_stage model: the section 2.2 swizzle is written for "
                "DIM = 16");
        }
        wbuf_.assign(p_.slots, std::vector<Row>(p_.dim));
        abuf_.assign(p_.slots, std::vector<Row>(p_.dim));
        wbuf_known_.assign(p_.slots, std::vector<bool>(p_.dim, false));
        abuf_known_.assign(p_.slots, std::vector<bool>(p_.dim, false));
        reset();
    }

    const Params& params() const { return p_; }

    void reset() {
        slot_busy_.assign(p_.slots, false);
        slot_ready_.assign(p_.slots, false);
        slot_streaming_.assign(p_.slots, false);
        slot_claimed_.assign(p_.slots, false);
        stream_cnt_.assign(p_.slots, 0);
        w_alloc_ = 0;
        admit_.clear();
        fill_go_ = false;
        fill_active_ = false;
        fill_cnt_ = 0;
        fill_slot_ = 0;
        fill_a_base_ = 0;
        fill_b_base_ = 0;
        tmemld_pending_ = false;
        burst_run_ = false;
        burst_idx_ = 0;
        burst_row_base_ = 0;
        wr_valid_ = false;
        wr_slot_ = 0;
        wr_is_a_ = false;
        wr_half_ = 0;
        wr_key_ = 0;
        w_cap_valid_ = false;
        a_cap_valid_ = false;
        w_sel_valid_ = false;
        a_sel_valid_ = false;
        smem_owned_ = false;
        for (unsigned s = 0; s < p_.slots; s++) {
            for (unsigned c = 0; c < p_.dim; c++) {
                wbuf_known_[s][c] = false;
                abuf_known_[s][c] = false;
            }
        }
        out_ = RegOut{};
    }

    // ---- the show-ahead / backward group ----------------------------------
    Comb comb(const Inputs& in, bool stall) const {
        const bool tick = !stall;
        Comb c;

        const bool is_tmma = in.seq_cmd.op == Op::TMMA;

        // The fill engine's position. A run cycle's address comes from the
        // REGISTERED descriptor alone; the decide cycle presents no read.
        const bool fill_run = fill_go_ || fill_active_;
        const unsigned idx = fill_go_ ? 0u : fill_cnt_;
        const bool fill_last = fill_run && idx == p_.fill_reads() - 1u;
        // The engine will present no already-decided read NEXT cycle: it is
        // idle, or the fill it is running is on its last read this cycle.
        const bool fill_free = !fill_run || fill_last;

        // compute_stage_fill_startable(): an op waiting at the arrival head,
        // the previous fill's last read retiring, no TMEMLD burst still owed on
        // the same read ports, and — for an op that uses the buffer — a free
        // pair slot. The two capacity terms are the RTL's own and never fire in
        // a correctly sized cluster.
        const bool startable = in.seq_valid && fill_free && !tmemld_pending_ &&
                               admit_.size() < p_.admit_depth && !in.inflight_full &&
                               (!is_tmma || slots_in_use() < p_.slots);
        // TAKEN-WHEN: a TMMA needs the read-port grant COMMITTED; TMEMLD and
        // TMEMZ are admitted without it.
        const bool admit_ok = startable && (!is_tmma || smem_owned_);
        const bool admit_fire = admit_ok && tick;
        c.seq_take = admit_fire;

        // The admitted view: the admit queue's head, or an op admitted into an
        // empty queue THIS cycle (the head bypass, which is what lets a TMEMZ
        // accepted at A present its TMEM write at A+2).
        const bool bypass = admit_fire && admit_.empty();
        c.str_valid = !admit_.empty() || bypass;
        if (!admit_.empty()) {
            c.str_cmd = admit_.front().cmd;
            c.str_w_slot = admit_.front().slot;
            c.str_uses_slot = admit_.front().uses_slot;
        } else {
            c.str_cmd = in.seq_cmd;
            c.str_w_slot = w_alloc_;
            c.str_uses_slot = is_tmma;
        }
        // One pair slot addresses both stores.
        c.str_a_slot = c.str_w_slot;
        c.str_ready = !c.str_uses_slot || slot_ready_[c.str_w_slot];

        // str_ready rd_lead cycles early: from the lookahead index onward the
        // fill makes its slot resident within rd_lead cycles. The three-cycle
        // read-out obliges the sequencer to drive the weight index three cycles
        // ahead of the array beat, so this — not str_ready — is what its start
        // decision reads.
        c.str_ready_next3 =
            c.str_ready || (c.str_uses_slot && fill_run &&
                            fill_slot_ == c.str_w_slot &&
                            idx >= p_.lead_index());

        // A TMEMLD's full-bandwidth burst: burst_beats() aligned bank-row reads
        // at consecutive addresses, on consecutive cycles from the take. Beat 0
        // rides the take cycle off the admitted head; beats 1.. walk the
        // registered row base. Structurally exclusive with a fill (an admitted
        // TMEMLD blocks every fill decision until its burst's LAST read), so
        // the address port is a mux and not an arbiter.
        const bool burst_fire =
            in.str_take && tick && c.str_valid && c.str_cmd.op == Op::TMEMLD;
        const bool burst_read = burst_fire || burst_run_;
        c.smem_rd_en = tick && (fill_run || burst_read);
        c.smem_rd_addr =
            fill_run    ? fill_read_address(p_, fill_a_base_, fill_b_base_, idx)
          : burst_run_  ? (burst_row_base_ + burst_idx_ * p_.row_bytes())
                        : c.str_cmd.a_base;

        // compute_needs_smem_request(): (a) a TMEMLD next to start BY THE START
        // CURSOR, through and including its burst cycle; (b) a fill staged or
        // in progress; (c) a fill that could be decided this cycle but for the
        // grant.
        const bool nxt_valid = !admit_.empty() || in.seq_valid;
        const Op nxt_op = !admit_.empty() ? admit_.front().cmd.op : in.seq_cmd.op;
        // Clause (b) — the remaining beats of a burst already running — is what
        // carries the request past the take: the admitted head advances on the
        // take cycle, so from the burst's SECOND beat the TMEMLD clause no
        // longer names it.
        c.smem_req = (nxt_valid && !in.start_gap && nxt_op == Op::TMEMLD) ||
                     burst_run_ || fill_run || (startable && is_tmma);
        // The grant is REGISTERED and asserted only once the committed
        // read-port-busy status is clear; the acquire wire is COMBINATIONAL
        // backward, asserted on the staging cycle alone.
        c.smem_acquire = !smem_owned_ && c.smem_req && !in.smem_port_busy && tick;
        return c;
    }

    // ---- one cycle --------------------------------------------------------
    void step(const Inputs& in, bool stall) {
        if (stall) {
            return;  // a frozen cycle admits nothing, fetches nothing, holds
        }
        const Comb c = comb(in, /*stall=*/false);

        const bool is_tmma = in.seq_cmd.op == Op::TMMA;
        const bool is_tmemld = in.seq_cmd.op == Op::TMEMLD;
        const bool admit_fire = c.seq_take;
        const bool bypass = admit_fire && admit_.empty();
        const bool take_fire = in.str_take;
        const bool push = admit_fire && !(bypass && take_fire);
        const bool pop = take_fire && !admit_.empty();

        // The allocation the op being admitted this cycle receives: the
        // pre-advance round-robin pointer. Captured before anything below moves
        // it, because both the admit-queue entry and the fill descriptor carry
        // this slot and not the next one.
        const unsigned alloc_w = w_alloc_;

        const bool fill_decide = admit_fire && is_tmma;
        const bool fill_run = fill_go_ || fill_active_;
        const unsigned idx = fill_go_ ? 0u : fill_cnt_;
        const bool fill_last = fill_run && idx == p_.fill_reads() - 1u;
        const bool fill_is_a = idx >= p_.fetch_per_tile();
        const unsigned fill_half =
            fill_is_a ? idx - p_.fetch_per_tile() : idx;
        const bool burst_fire =
            take_fire && c.str_valid && c.str_cmd.op == Op::TMEMLD;
        // The burst's LAST read: the cycle after it, the whole TMEM row exists
        // (the earlier beats sit in the streamer's assembly register and the
        // last one is live on the return bus), which is what
        // burst_data_valid_q marks.
        const bool burst_last_read =
            burst_run_ ? (burst_idx_ + 1u == p_.burst_beats())
                       : (burst_fire && p_.burst_beats() == 1u);

        // ---- read-out: MUX stage -------------------------------------------
        // The port is a synchronous RAM read two stages deeper than the
        // prim_ram_sdp shape. This cycle muxes what was SELECTED at the end of
        // the previous one, over the buffer AS IT STANDS NOW — before this
        // cycle's fill write lands, and with no path from the scratchpad return
        // bus, because there is no read-during-write bypass.
        RegOut next = out_;
        next.burst_data_valid = burst_last_read;
        next.w_rd_valid = w_sel_valid_;
        next.a_rd_valid = a_sel_valid_;
        if (w_sel_valid_) {
            next.w_rd_data = wbuf_[w_sel_slot_][w_sel_row_];
            next.w_rd_data_known = wbuf_known_[w_sel_slot_][w_sel_row_];
        }
        if (a_sel_valid_) {
            next.a_rd_data = abuf_[a_sel_slot_][a_sel_row_];
            next.a_rd_data_known = abuf_known_[a_sel_slot_][a_sel_row_];
        }

        // ---- the fill write, with the section 2.2 normalization -------------
        // The bank row addressed on cycle k arrives during k+1, so its
        // destination and its swizzle key travel one cycle behind the address
        // generator. The permutation acts independently on the two halves of
        // the logical row index at the chunks_per_fetch boundary, so it never
        // moves a chunk across a bank row: it only relabels which GROUP a
        // landing row carries and permutes the chunks WITHIN it.
        if (wr_valid_) {
            // The landing bank row wr_half_ carries logical GROUP
            // wr_half_ ^ key[high], and within it logical sub `sub` sits at
            // physical sub-chunk `sub ^ key[low]`. Together those are exactly
            // isa.h's tensor_tile_row_addr(), split at the bank-row boundary —
            // see swizzle_chunk() above, which the suite proves them against.
            const unsigned group =
                wr_half_ ^ (wr_key_ >> p_.group_key_shift());
            const unsigned first = group * p_.chunks_per_fetch();
            for (unsigned sub = 0; sub < p_.chunks_per_fetch(); sub++) {
                const Row chunk =
                    chunk_of(in.smem_rd_data, sub ^ (wr_key_ & p_.sub_key_mask()));
                if (wr_is_a_) {
                    abuf_[wr_slot_][first + sub] = chunk;
                    abuf_known_[wr_slot_][first + sub] = true;
                } else {
                    wbuf_[wr_slot_][first + sub] = chunk;
                    wbuf_known_[wr_slot_][first + sub] = true;
                }
            }
        }

        // ---- slot lifetime -------------------------------------------------
        // A slot is held from the cycle its fill is DECIDED until its operand
        // stream ends at S + DIM; the countdown is loaded on the take, which
        // IS S.
        for (unsigned s = 0; s < p_.slots; s++) {
            if (!slot_streaming_[s]) continue;
            if (stream_cnt_[s] == 0) {
                slot_streaming_[s] = false;
                slot_busy_[s] = false;
                slot_ready_[s] = false;
            } else {
                stream_cnt_[s]--;
            }
        }
        if (fill_decide) {
            slot_busy_[alloc_w] = true;
            slot_ready_[alloc_w] = false;
            slot_claimed_[alloc_w] = true;
            // The slot's tile pair is about to be replaced, so nothing about
            // its old contents is predictable until this fill's writes land.
            for (unsigned r = 0; r < p_.dim; r++) {
                wbuf_known_[alloc_w][r] = false;
                abuf_known_[alloc_w][r] = false;
            }
            w_alloc_ = (alloc_w + 1u) % p_.slots;
        }
        // The last fill read retires this cycle, so the operands are resident
        // from the next one — the sim's ready_cycle exactly.
        if (fill_last) {
            slot_ready_[fill_slot_] = true;
        }
        if (take_fire && c.str_uses_slot) {
            slot_streaming_[c.str_w_slot] = true;
            stream_cnt_[c.str_w_slot] = p_.dim - 1u;
        }

        // ---- fill write descriptor for the NEXT cycle ------------------------
        // Read off THIS cycle's run position, before the sequencing below moves
        // it. The key is the landing tile's, so by the data-return cycle it is a
        // register and nothing on the write path reaches back into the command
        // stream.
        const bool wr_valid_next = fill_run;
        const unsigned wr_slot_next = fill_slot_;
        const bool wr_is_a_next = fill_is_a;
        const unsigned wr_half_next = fill_half;
        const unsigned wr_key_next =
            swizzle_key(fill_is_a ? fill_a_base_ : fill_b_base_);

        // ---- fill sequencing -------------------------------------------------
        // fill_go_ is the decide/act flop: a decision made this cycle presents
        // its first read the next one, and the run counter picks up from there.
        const bool fill_go_next = fill_decide;
        if (fill_go_) {
            fill_active_ = p_.fill_reads() != 1u;
            fill_cnt_ = 1;
        } else if (fill_active_) {
            fill_cnt_++;
            if (fill_last) fill_active_ = false;
        }
        fill_go_ = fill_go_next;
        if (fill_decide) {
            fill_slot_ = alloc_w;
            fill_a_base_ = in.seq_cmd.a_base;
            fill_b_base_ = in.seq_cmd.b_base;
        }
        // At most one TMEMLD is ever outstanding: ADMITTING one (bypassed or
        // queued -- a bypassed take still owes its whole burst) blocks every
        // subsequent admit until its burst's LAST read is presented, which is
        // what keeps a fill from overlapping any beat of it. The clear takes
        // priority: at burst_beats() == 1 a bypassed admit and the last read
        // coincide, and the block must end at S + 1.
        if (burst_last_read) {
            tmemld_pending_ = false;
        } else if (admit_fire && is_tmemld) {
            tmemld_pending_ = true;
        }

        // ---- the burst beat counter ------------------------------------------
        if (burst_fire) {
            burst_run_ = p_.burst_beats() > 1u;
            burst_idx_ = 1;
            burst_row_base_ =
                c.str_cmd.a_base - (c.str_cmd.a_base % p_.row_bytes());
        } else if (burst_run_) {
            if (burst_idx_ + 1u == p_.burst_beats()) burst_run_ = false;
            burst_idx_++;
        }

        wr_valid_ = wr_valid_next;
        if (wr_valid_next) {
            wr_slot_ = wr_slot_next;
            wr_is_a_ = wr_is_a_next;
            wr_half_ = wr_half_next;
            wr_key_ = wr_key_next;
        }

        // ---- admit queue -----------------------------------------------------
        if (pop) admit_.pop_front();
        if (push) {
            // The entry carries the allocation made for the op admitted this
            // cycle — the pre-advance pointer — never the head's.
            Entry e;
            e.cmd = in.seq_cmd;
            e.slot = alloc_w;
            e.uses_slot = is_tmma;
            admit_.push_back(e);
        }

        // ---- read-out SELECT and INDEX CAPTURE registers ---------------------
        // SELECT takes what CAPTURE holds; CAPTURE takes the port. Read in that
        // order, so one cycle's index cannot skip a stage.
        w_sel_valid_ = w_cap_valid_;
        if (w_cap_valid_) {
            w_sel_slot_ = w_cap_slot_;
            w_sel_row_ = w_cap_row_;
        }
        a_sel_valid_ = a_cap_valid_;
        if (a_cap_valid_) {
            a_sel_slot_ = a_cap_slot_;
            a_sel_row_ = a_cap_row_;
        }
        w_cap_valid_ = in.w_rd_en;
        if (in.w_rd_en) {
            w_cap_slot_ = in.w_rd_slot;
            w_cap_row_ = in.w_rd_row;
        }
        a_cap_valid_ = in.a_rd_en;
        if (in.a_rd_en) {
            a_cap_slot_ = in.a_rd_slot;
            a_cap_row_ = in.a_rd_row;
        }

        // ---- ownership grant --------------------------------------------------
        if (!smem_owned_ && c.smem_req && !in.smem_port_busy) {
            smem_owned_ = true;
        } else if (smem_owned_ && !c.smem_req) {
            smem_owned_ = false;
        }
        next.smem_owned = smem_owned_;
        out_ = next;
    }

    const RegOut& out() const { return out_; }

    // ---- introspection a scenario or a coverage check needs ----------------
    bool slot_ready(unsigned s) const { return slot_ready_[s]; }
    bool slot_busy(unsigned s) const { return slot_busy_[s]; }
    // A fill is RUNNING when it is presenting reads, which starts the cycle
    // after its decision.
    bool fill_running() const { return fill_go_ || fill_active_; }
    bool tmemld_pending() const { return tmemld_pending_; }
    // A burst is RUNNING while it still owes beats after the take cycle.
    bool burst_running() const { return burst_run_; }
    bool owns_port() const { return smem_owned_; }
    unsigned admit_size() const { return static_cast<unsigned>(admit_.size()); }
    unsigned w_alloc() const { return w_alloc_; }

    unsigned slots_in_use() const {
        unsigned n = 0;
        for (unsigned s = 0; s < p_.slots; s++) n += slot_busy_[s] ? 1u : 0u;
        return n;
    }

    // ---- the preconditions the contract leaves undefined --------------------
    bool may_take(const Comb& c) const { return c.str_valid; }
    bool may_take_tmemld(const Comb& c) const {
        return c.str_valid && (c.str_cmd.op != Op::TMEMLD || smem_owned_);
    }
    // A read port is DEFINED when some fill has CLAIMED the addressed slot: the
    // read side carries no key, so what a read needs is a slot the buffer has
    // been given a tile pair for — either by an earlier fill decision or by the
    // one being made this cycle.
    bool w_read_defined(const Inputs& in) const {
        return slot_claimed(in, in.w_rd_slot);
    }
    bool a_read_defined(const Inputs& in) const {
        return slot_claimed(in, in.a_rd_slot);
    }

 private:
    struct Entry {
        Cmd cmd;
        unsigned slot = 0;
        bool uses_slot = false;
    };

    bool slot_claimed(const Inputs& in, unsigned slot) const {
        if (slot_claimed_[slot]) return true;
        const Comb c = comb(in, /*stall=*/false);
        return c.seq_take && in.seq_cmd.op == Op::TMMA && w_alloc_ == slot;
    }

    Row chunk_of(const BankRow& row, unsigned sub) const {
        Row out{};
        for (unsigned i = 0; i < p_.dim; i++) out[i] = row[sub * p_.dim + i];
        return out;
    }

    Params p_;

    std::vector<bool> slot_busy_;
    std::vector<bool> slot_ready_;
    std::vector<bool> slot_streaming_;
    // Set the first time a fill claims the slot; never cleared. It is the
    // read-port legality predicate, not architectural state.
    std::vector<bool> slot_claimed_;
    std::vector<unsigned> stream_cnt_;
    unsigned w_alloc_ = 0;

    std::deque<Entry> admit_;

    bool burst_run_ = false;
    unsigned burst_idx_ = 0;
    unsigned burst_row_base_ = 0;

    bool fill_go_ = false;
    bool fill_active_ = false;
    unsigned fill_cnt_ = 0;
    unsigned fill_slot_ = 0;
    unsigned fill_a_base_ = 0;
    unsigned fill_b_base_ = 0;
    bool tmemld_pending_ = false;

    bool wr_valid_ = false;
    unsigned wr_slot_ = 0;
    bool wr_is_a_ = false;
    unsigned wr_half_ = 0;
    unsigned wr_key_ = 0;

    // The read-out's INDEX CAPTURE and SELECT stages, one set per specialized
    // port.
    bool w_cap_valid_ = false;
    unsigned w_cap_slot_ = 0;
    unsigned w_cap_row_ = 0;
    bool a_cap_valid_ = false;
    unsigned a_cap_slot_ = 0;
    unsigned a_cap_row_ = 0;
    bool w_sel_valid_ = false;
    unsigned w_sel_slot_ = 0;
    unsigned w_sel_row_ = 0;
    bool a_sel_valid_ = false;
    unsigned a_sel_slot_ = 0;
    unsigned a_sel_row_ = 0;

    bool smem_owned_ = false;

    std::vector<std::vector<Row>> wbuf_;
    std::vector<std::vector<Row>> abuf_;
    std::vector<std::vector<bool>> wbuf_known_;
    std::vector<std::vector<bool>> abuf_known_;

    RegOut out_;
};

}  // namespace tensor_stage_tb

#endif  // RTL_TB_TENSOR_STAGE_TENSOR_STAGE_MODEL_H_
