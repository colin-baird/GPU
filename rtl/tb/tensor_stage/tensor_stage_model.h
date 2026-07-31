// tensor_stage_model — the tensor_stage port contract restated as a fill
// engine, a slot ledger, an admit queue and a swizzled read-out.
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
// FREEZE. `stall` is the global writeback-stall freeze. Every register holds,
// and the three outgoing pulses (seq_take, smem_rd_en, smem_acquire) are
// suppressed; the request LEVEL smem_req is a pure function of committed state
// and is deliberately NOT freeze-folded, matching the timing model, where the
// request condition is recomputed on every evaluate while only the grant
// register is gated.
//
// THE FILL READ ORDER IS THE MODEL'S SHAPE, NOT A RULE IT CHECKS. A fill is a
// fixed-count walk: FETCH_PER_TILE bank rows of the weight tile ascending from
// floor(b_base / row_bytes) * row_bytes, then — unless the activation tile is
// the resident one — FETCH_PER_TILE rows of the activation tile on the same
// rule. A DUT that walked A first, walked descending, or refetched A on a
// reuse hit presents a different address on the first cycle it diverges.
//
// INTERFACE LEGALITY. Straddling operand bases (spec section 4.6.1's operand
// rule C1), a take with no admitted view, a TMEMLD take without a committed
// grant, and a read aimed at a non-resident slot are undefined by the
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
    unsigned banks = 32;       // spec 5.7 shared_mem_banks
    unsigned admit_depth = 8;  // admitted-but-not-started capacity
    unsigned a_reuse = 1;      // spec 4.6.1 tensor_stage_a_reuse

    unsigned row_bytes() const { return banks * 4u; }
    unsigned tile_bytes() const { return dim * dim; }
    // Tile rows one bank-row fetch carries.
    unsigned chunks_per_fetch() const { return row_bytes() / dim; }
    // The fixed fill length per tile under the operand rule.
    unsigned fetch_per_tile() const { return tile_bytes() / row_bytes(); }
};

// The spec section 2.2 intra-tile XOR row swizzle key of a tile at `base`, and
// the un-permutation isa.h's tensor_tile_row_addr() defines: logical row r of
// that tile occupies physical chunk (r & 8) | ((r & 7) ^ T). Restated here on
// the CHUNK INDEX rather than on the byte address, which is the form the
// read-out mux needs; tb_tensor_stage_common.h proves the two agree against
// the sim's own helper across every key.
inline unsigned swizzle_key(unsigned base) { return (base >> 8) & 7u; }
inline unsigned swizzle_chunk(unsigned row, unsigned key) {
    return (row & 8u) | ((row & 7u) ^ key);
}

// Bank rows a tile at `base` spans — compute_tile_fetches(), the honest span
// arithmetic. Under the operand rule it never returns anything but
// fetch_per_tile(); a harness uses straddles() to refuse to drive one.
inline unsigned tile_fetches(const Params& p, unsigned base) {
    const unsigned offset = base % p.row_bytes();
    return (offset + p.tile_bytes() + p.row_bytes() - 1u) / p.row_bytes();
}
inline bool straddles(const Params& p, unsigned base) {
    return (base % p.row_bytes()) != 0u;
}

// compute_stage_fetch_cycles(): B's rows, plus A's unless A is reused.
inline unsigned fetch_cycles(const Params& p, unsigned a_base, unsigned b_base,
                             bool a_reused) {
    return tile_fetches(p, b_base) +
           (a_reused ? 0u : tile_fetches(p, a_base));
}

// The address a fill presents on its read index `k` — fill_read_at(), stated
// as the pinned order rather than recovered from a cycle count.
inline unsigned fill_read_address(const Params& p, unsigned a_base,
                                  unsigned b_base, unsigned k) {
    const unsigned b_reads = tile_fetches(p, b_base);
    const bool in_b = k < b_reads;
    const unsigned tile_base = in_b ? b_base : a_base;
    const unsigned phase_index = in_b ? k : (k - b_reads);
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
    // ren/raddr shape): presented during cycle X, data on the port at X+2.
    bool w_rd_en = false;
    unsigned w_rd_slot = 0;
    unsigned w_rd_row = 0;
    bool a_rd_en = false;
    unsigned a_rd_slot = 0;
    unsigned a_rd_row = 0;

    BankRow smem_rd_data{};
    bool smem_port_busy = false;

    bool str_take = false;
};

// Presented DURING a cycle.
struct Comb {
    bool str_valid = false;
    Cmd str_cmd;
    unsigned str_w_slot = 0;
    unsigned str_a_slot = 0;
    bool str_uses_slot = false;
    // str_ready / str_ready_next are qualified by str_valid: the admitted view
    // is what they describe, and nothing says what they carry without one.
    bool str_ready = false;
    // str_ready TWO cycles early — the lead the two-cycle read-out obliges the
    // stream sequencer to take.
    bool str_ready_next2 = false;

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
               << " rdy=" << str_ready << " rdyn2=" << str_ready_next2;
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
    bool w_rd_data_known = false;  // the addressed chunk had been filled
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
        stream_cnt_.assign(p_.slots, 0);
        w_swz_.assign(p_.slots, 0);
        a_swz_.assign(p_.slots, 0);
        w_swz_known_.assign(p_.slots, false);
        a_swz_known_.assign(p_.slots, false);
        w_alloc_ = 0;
        a_alloc_ = 0;
        a_res_valid_ = false;
        a_res_base_ = 0;
        a_res_slot_ = 0;
        admit_.clear();
        fill_active_ = false;
        fill_cnt_ = 0;
        fill_wslot_ = 0;
        fill_aslot_ = 0;
        fill_reuse_ = false;
        fill_a_base_ = 0;
        fill_b_base_ = 0;
        tmemld_pending_ = false;
        wr_valid_ = false;
        wr_slot_ = 0;
        wr_is_a_ = false;
        wr_half_ = 0;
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
        const bool a_hit = a_reuse_hit(in);

        // compute_stage_fill_startable(): an op waiting at the arrival head,
        // the previous fill's last read retired, no TMEMLD burst still owed on
        // the same read ports, and — for an op that uses the buffer — a free
        // pair slot. The two capacity terms are the RTL's own and never fire in
        // a correctly sized cluster.
        const bool startable = in.seq_valid && !fill_active_ && !tmemld_pending_ &&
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
            c.str_w_slot = admit_.front().w_slot;
            c.str_a_slot = admit_.front().a_slot;
            c.str_uses_slot = admit_.front().uses_slot;
        } else {
            c.str_cmd = in.seq_cmd;
            c.str_w_slot = w_alloc_;
            c.str_a_slot = a_hit ? a_res_slot_ : a_alloc_;
            c.str_uses_slot = is_tmma;
        }
        c.str_ready = !c.str_uses_slot || slot_ready_[c.str_w_slot];

        // The fill address generator: index 0 on the start cycle, then one
        // aligned bank row per elapsed cycle in the pinned order.
        const bool fill_start = admit_fire && is_tmma;
        const bool fill_run = fill_start || fill_active_;
        const unsigned idx = fill_start ? 0u : fill_cnt_;
        const bool reuse_cur = fill_start ? a_hit : fill_reuse_;
        const unsigned a_base_cur = fill_start ? in.seq_cmd.a_base : fill_a_base_;
        const unsigned b_base_cur = fill_start ? in.seq_cmd.b_base : fill_b_base_;
        const unsigned last_idx =
            fetch_cycles(p_, a_base_cur, b_base_cur, reuse_cur) - 1u;
        const bool fill_last = fill_run && idx == last_idx;
        const unsigned wslot_cur = fill_start ? w_alloc_ : fill_wslot_;

        // str_ready TWO cycles early: a fill on its PENULTIMATE read this cycle
        // makes its slot resident two cycles hence. The two-cycle read-out
        // obliges the sequencer to drive the weight index two cycles ahead of
        // the array beat, so this — not str_ready — is what its start decision
        // reads. (fill_last is ORed in for the degenerate single-read fill,
        // where the penultimate index would underflow.)
        const unsigned penult_idx = last_idx == 0 ? 0u : last_idx - 1u;
        c.str_ready_next2 =
            c.str_ready || (c.str_uses_slot && fill_run &&
                            wslot_cur == c.str_w_slot &&
                            (fill_last || idx >= penult_idx));

        // A TMEMLD's single full-bandwidth burst. Structurally exclusive with a
        // fill (an admitted TMEMLD blocks every fill start until its burst is
        // taken), so the address port is a mux and not an arbiter.
        const bool burst_fire =
            in.str_take && tick && c.str_valid && c.str_cmd.op == Op::TMEMLD;
        c.smem_rd_en = tick && (fill_run || burst_fire);
        c.smem_rd_addr =
            fill_run ? fill_read_address(p_, a_base_cur, b_base_cur, idx)
                     : c.str_cmd.a_base;

        // compute_needs_smem_request(): (a) a TMEMLD next to start, through and
        // including its burst cycle; (b) a fill in progress; (c) a fill that
        // could start this cycle but for the grant.
        const bool nxt_valid = !admit_.empty() || in.seq_valid;
        const Op nxt_op = !admit_.empty() ? admit_.front().cmd.op : in.seq_cmd.op;
        c.smem_req = (nxt_valid && nxt_op == Op::TMEMLD) || fill_active_ ||
                     (startable && is_tmma);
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
        const bool a_hit = a_reuse_hit(in);
        const bool admit_fire = c.seq_take;
        const bool bypass = admit_fire && admit_.empty();
        const bool take_fire = in.str_take;
        const bool push = admit_fire && !(bypass && take_fire);
        const bool pop = take_fire && !admit_.empty();

        // The allocation the op being admitted this cycle receives: the
        // pre-advance round-robin pointers. Captured before anything below
        // moves them, because both the admit-queue entry and the fill
        // descriptor carry this pair and not the next one.
        const unsigned alloc_w = w_alloc_;
        const unsigned alloc_a = a_hit ? a_res_slot_ : a_alloc_;

        const bool fill_start = admit_fire && is_tmma;
        const bool fill_run = fill_start || fill_active_;
        const unsigned idx = fill_start ? 0u : fill_cnt_;
        const bool reuse_cur = fill_start ? a_hit : fill_reuse_;
        const unsigned a_base_cur = fill_start ? in.seq_cmd.a_base : fill_a_base_;
        const unsigned b_base_cur = fill_start ? in.seq_cmd.b_base : fill_b_base_;
        const unsigned last_idx =
            fetch_cycles(p_, a_base_cur, b_base_cur, reuse_cur) - 1u;
        const bool fill_last = fill_run && idx == last_idx;
        const bool fill_is_a = idx >= tile_fetches(p_, b_base_cur);
        const unsigned fill_half = fill_is_a
                                       ? idx - tile_fetches(p_, b_base_cur)
                                       : idx;
        const unsigned wslot_cur = fill_start ? alloc_w : fill_wslot_;
        const unsigned aslot_cur = fill_start ? alloc_a : fill_aslot_;
        const bool burst_fire =
            take_fire && c.str_valid && c.str_cmd.op == Op::TMEMLD;

        // ---- the fill write pipeline: the bank row addressed on cycle k
        // arrives during k+1, so its destination travels one cycle behind the
        // address generator, and the read-out forwards it in the same cycle.
        const bool wr_valid = wr_valid_;
        const unsigned wr_slot = wr_slot_;
        const bool wr_is_a = wr_is_a_;
        const unsigned wr_half = wr_half_;

        // ---- read-out: MUX stage, then SELECT stage ------------------------
        // The port is a synchronous RAM read with one extra stage. Cycle X
        // takes the index, forwards the section 2.2 key, applies the XOR
        // un-permutation and qualifies the read-during-write bypass against the
        // fill read presented on that same cycle; cycle X+1 muxes; the row is
        // on the port at X+2. The MUX below therefore runs on the PREVIOUS
        // cycle's select, against the buffer as it stands BEFORE this cycle's
        // fill write and against the bank row that just came back.
        RegOut next = out_;
        next.burst_data_valid = burst_fire;
        next.w_rd_valid = w_sel_valid_;
        next.a_rd_valid = a_sel_valid_;
        if (w_sel_valid_) {
            if (w_sel_byp_) {
                next.w_rd_data = chunk_of(in.smem_rd_data, w_sel_sub_);
                next.w_rd_data_known = true;
            } else {
                next.w_rd_data = wbuf_[w_sel_slot_][w_sel_chunk_];
                next.w_rd_data_known =
                    wbuf_known_[w_sel_slot_][w_sel_chunk_];
            }
        }
        if (a_sel_valid_) {
            if (a_sel_byp_) {
                next.a_rd_data = chunk_of(in.smem_rd_data, a_sel_sub_);
                next.a_rd_data_known = true;
            } else {
                next.a_rd_data = abuf_[a_sel_slot_][a_sel_chunk_];
                next.a_rd_data_known =
                    abuf_known_[a_sel_slot_][a_sel_chunk_];
            }
        }

        // SELECT, for the mux one cycle from now. The weight key is forwarded
        // straight off the arriving command on a fill-start cycle aimed at the
        // slot being allocated: the per-slot key is only written at the END of
        // that cycle, which is exactly a reuse fill's beat-0 index cycle.
        const unsigned fill_tgt_slot = fill_is_a ? aslot_cur : wslot_cur;
        const unsigned w_key = (fill_start && alloc_w == in.w_rd_slot)
                                   ? swizzle_key(in.seq_cmd.b_base)
                                   : w_swz_[in.w_rd_slot];
        const unsigned a_key = a_swz_[in.a_rd_slot];
        const unsigned w_sel = swizzle_chunk(in.w_rd_row, w_key);
        const unsigned a_sel = swizzle_chunk(in.a_rd_row, a_key);
        const bool w_byp = fill_run && !fill_is_a &&
                           fill_tgt_slot == in.w_rd_slot &&
                           fill_half == w_sel / p_.chunks_per_fetch();
        const bool a_byp = fill_run && fill_is_a &&
                           fill_tgt_slot == in.a_rd_slot &&
                           fill_half == a_sel / p_.chunks_per_fetch();
        const bool w_sel_valid_next = in.w_rd_en;
        const bool a_sel_valid_next = in.a_rd_en;

        // ---- the buffer write itself ---------------------------------------
        if (wr_valid) {
            const unsigned first = wr_half * p_.chunks_per_fetch();
            for (unsigned sub = 0; sub < p_.chunks_per_fetch(); sub++) {
                const Row chunk = chunk_of(in.smem_rd_data, sub);
                if (wr_is_a) {
                    abuf_[wr_slot][first + sub] = chunk;
                    abuf_known_[wr_slot][first + sub] = true;
                } else {
                    wbuf_[wr_slot][first + sub] = chunk;
                    wbuf_known_[wr_slot][first + sub] = true;
                }
            }
        }

        // ---- slot lifetime -------------------------------------------------
        // A slot is held from the cycle its fill starts until its operand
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
        if (fill_start) {
            slot_busy_[alloc_w] = true;
            slot_ready_[alloc_w] = false;
            w_swz_[alloc_w] = swizzle_key(in.seq_cmd.b_base);
            w_swz_known_[alloc_w] = true;
            // The slot's weight tile is about to be replaced, so nothing about
            // its old contents is predictable until this fill's writes land.
            for (unsigned c2 = 0; c2 < p_.dim; c2++) wbuf_known_[alloc_w][c2] = false;
            if (!a_hit) {
                a_swz_[alloc_a] = swizzle_key(in.seq_cmd.a_base);
                a_swz_known_[alloc_a] = true;
                for (unsigned c2 = 0; c2 < p_.dim; c2++)
                    abuf_known_[alloc_a][c2] = false;
            }
            w_alloc_ = (alloc_w + 1u) % p_.slots;
            // The activation store advances on a fill that actually fetches A,
            // never on a reuse hit: the reusing op reads the store the previous
            // fill wrote, which is what makes a reuse cost the B phase alone.
            if (!a_hit) a_alloc_ = (alloc_a + 1u) % p_.slots;
            a_res_valid_ = true;
            a_res_base_ = in.seq_cmd.a_base;
            a_res_slot_ = alloc_a;
        }
        // The last fill read retires this cycle, so the operands are resident
        // from the next one — the sim's ready_cycle exactly.
        if (fill_last) {
            slot_ready_[wslot_cur] = true;
        }
        if (take_fire && c.str_uses_slot) {
            slot_streaming_[c.str_w_slot] = true;
            stream_cnt_[c.str_w_slot] = p_.dim - 1u;
        }

        // ---- fill sequencing ------------------------------------------------
        if (fill_start) {
            fill_active_ = last_idx != 0;
            fill_cnt_ = 1;
            fill_wslot_ = alloc_w;
            fill_aslot_ = alloc_a;
            fill_reuse_ = a_hit;
            fill_a_base_ = in.seq_cmd.a_base;
            fill_b_base_ = in.seq_cmd.b_base;
        } else if (fill_active_) {
            fill_cnt_++;
            if (fill_last) fill_active_ = false;
        }
        // At most one TMEMLD is ever outstanding: admitting one blocks every
        // subsequent admit until its burst is taken.
        if (push && is_tmemld) {
            tmemld_pending_ = true;
        } else if (burst_fire) {
            tmemld_pending_ = false;
        }

        // ---- fill write descriptor for the NEXT cycle -----------------------
        wr_valid_ = fill_run;
        if (fill_run) {
            wr_slot_ = fill_is_a ? aslot_cur : wslot_cur;
            wr_is_a_ = fill_is_a;
            wr_half_ = fill_half;
        }

        // ---- admit queue -----------------------------------------------------
        if (pop) admit_.pop_front();
        if (push) {
            // The entry carries the allocation made for the op admitted this
            // cycle — the pre-advance pointer pair — never the head's.
            Entry e;
            e.cmd = in.seq_cmd;
            e.w_slot = alloc_w;
            e.a_slot = alloc_a;
            e.uses_slot = is_tmma;
            admit_.push_back(e);
        }

        // ---- read-out SELECT registers ----------------------------------------
        if (w_sel_valid_next) {
            w_sel_slot_ = in.w_rd_slot;
            w_sel_chunk_ = w_sel;
            w_sel_byp_ = w_byp;
            w_sel_sub_ = w_sel % p_.chunks_per_fetch();
        }
        if (a_sel_valid_next) {
            a_sel_slot_ = in.a_rd_slot;
            a_sel_chunk_ = a_sel;
            a_sel_byp_ = a_byp;
            a_sel_sub_ = a_sel % p_.chunks_per_fetch();
        }
        w_sel_valid_ = w_sel_valid_next;
        a_sel_valid_ = a_sel_valid_next;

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
    bool fill_active() const { return fill_active_; }
    bool tmemld_pending() const { return tmemld_pending_; }
    bool owns_port() const { return smem_owned_; }
    unsigned admit_size() const { return static_cast<unsigned>(admit_.size()); }
    unsigned w_alloc() const { return w_alloc_; }
    unsigned a_alloc() const { return a_alloc_; }
    bool a_resident_valid() const { return a_res_valid_; }
    unsigned a_resident_base() const { return a_res_base_; }

    unsigned slots_in_use() const {
        unsigned n = 0;
        for (unsigned s = 0; s < p_.slots; s++) n += slot_busy_[s] ? 1u : 0u;
        return n;
    }

    // Would this cycle's inputs admit the arrival head? A harness uses it to
    // predict fill starts without reaching into the DUT.
    bool a_reuse_hit(const Inputs& in) const {
        return p_.a_reuse != 0 && a_res_valid_ && a_res_base_ == in.seq_cmd.a_base;
    }

    // ---- the preconditions the contract leaves undefined --------------------
    bool may_take(const Comb& c) const { return c.str_valid; }
    bool may_take_tmemld(const Comb& c) const {
        return c.str_valid && (c.str_cmd.op != Op::TMEMLD || smem_owned_);
    }
    // A read port is DEFINED when the addressed slot's section 2.2 key is
    // known — either latched by an earlier fill start, or forwarded off the
    // command arriving this cycle, which is the reuse fill's beat-0 case.
    bool w_read_defined(const Inputs& in) const {
        if (w_swz_known_[in.w_rd_slot]) return true;
        const Comb c = comb(in, /*stall=*/false);
        return c.seq_take && in.seq_cmd.op == Op::TMMA && w_alloc_ == in.w_rd_slot;
    }
    bool a_read_defined(const Inputs& in) const {
        return a_swz_known_[in.a_rd_slot];
    }

 private:
    struct Entry {
        Cmd cmd;
        unsigned w_slot = 0;
        unsigned a_slot = 0;
        bool uses_slot = false;
    };

    Row chunk_of(const BankRow& row, unsigned sub) const {
        Row out{};
        for (unsigned i = 0; i < p_.dim; i++) out[i] = row[sub * p_.dim + i];
        return out;
    }

    Params p_;

    std::vector<bool> slot_busy_;
    std::vector<bool> slot_ready_;
    std::vector<bool> slot_streaming_;
    std::vector<unsigned> stream_cnt_;
    std::vector<unsigned> w_swz_;
    std::vector<unsigned> a_swz_;
    std::vector<bool> w_swz_known_;
    std::vector<bool> a_swz_known_;
    unsigned w_alloc_ = 0;
    unsigned a_alloc_ = 0;

    bool a_res_valid_ = false;
    unsigned a_res_base_ = 0;
    unsigned a_res_slot_ = 0;

    std::deque<Entry> admit_;

    bool fill_active_ = false;
    unsigned fill_cnt_ = 0;
    unsigned fill_wslot_ = 0;
    unsigned fill_aslot_ = 0;
    bool fill_reuse_ = false;
    unsigned fill_a_base_ = 0;
    unsigned fill_b_base_ = 0;
    bool tmemld_pending_ = false;

    bool wr_valid_ = false;
    unsigned wr_slot_ = 0;
    bool wr_is_a_ = false;
    unsigned wr_half_ = 0;

    // The read-out SELECT stage, one set per specialized port.
    bool w_sel_valid_ = false;
    unsigned w_sel_slot_ = 0;
    unsigned w_sel_chunk_ = 0;
    bool w_sel_byp_ = false;
    unsigned w_sel_sub_ = 0;
    bool a_sel_valid_ = false;
    unsigned a_sel_slot_ = 0;
    unsigned a_sel_chunk_ = 0;
    bool a_sel_byp_ = false;
    unsigned a_sel_sub_ = 0;

    bool smem_owned_ = false;

    std::vector<std::vector<Row>> wbuf_;
    std::vector<std::vector<Row>> abuf_;
    std::vector<std::vector<bool>> wbuf_known_;
    std::vector<std::vector<bool>> abuf_known_;

    RegOut out_;
};

}  // namespace tensor_stage_tb

#endif  // RTL_TB_TENSOR_STAGE_TENSOR_STAGE_MODEL_H_
