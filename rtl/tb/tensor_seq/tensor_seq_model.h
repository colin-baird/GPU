// tensor_seq_model — rtl/core/tensor_seq.sv's contract restated as an
// independent cycle model: the two order bounds, the commit lead each op class
// physically earns, the operand beat runs, and the descriptor/done stream.
//
// WRITTEN FROM THE CONTRACT, NOT THE RTL. The unit carries its schedule in two
// saturating countdowns; this model carries the same schedule in ABSOLUTE cycle
// numbers -- the previous started op's cadence bound `prev_S + DIM` and its
// completion cycle `prev_C` -- because that is how spec section 4.6.1 and the
// timing model's compute_pipeline_earliest() / compute_completion() state it. A
// unit whose countdown load, decrement or saturation is off by one disagrees
// with the absolute form immediately, which is the whole point of not
// transcribing it.
//
// THE SCHEDULE, in the form this model applies it (spec section 4.6.1; the
// module header's THE SCHEDULE section is the same statement at the wire):
//
//   commit at cycle X starts an op at S and reaches its CHAIN POINT at C -- the
//   bound the next op's order countdown reads, which for a TMMA is its
//   completion and for a move is the cycle after its last SMEM cycle:
//     TMMA    S = X + RD_LEAD          C = S + TMMA_LAT
//     TMEMZ   S = X + r                C = S + MOVE_LAT,  r = clamp(prev_C - X)
//     TMEMLD  S = X                    C = S + BURST_BEATS
//   and X is the FIRST cycle at which the op's own gate and its order bound
//   both allow it:
//     TMMA after TMMA           S >= prev_S + DIM   AND operands resident
//     TMMA after a move         S >= prev_C         AND operands resident
//     TMEMZ  (any predecessor)  S >= prev_C
//     TMEMLD (any predecessor)  S >= prev_C         AND the grant is committed
//
// r -- the RESIDUAL LEAD -- is `prev_C - X` saturated into [0, RD_LEAD]. It is
// RD_LEAD for an op that has been waiting at the head, and smaller only when
// the op became the head later than that, which is the clamp the module header
// calls out: it delays the COMMIT, never the START.
//
// THE INDEX/DATA TABLE (module header; tensor_stage's RD_LEAD-cycle read-out
// is what obliges it). For a TMMA committed at X, i.e. starting at S = X+RD_LEAD:
//   W index cycles [X, X+DIM-1] carrying rows 0..DIM-1  -> beats [S, S+DIM-1]
//   A index cycles [X+1, X+DIM]  carrying rows 0..DIM-1 -> beats [S+1, S+DIM]
// so the activation run is the weight run delayed by exactly one, and two
// consecutive tiles at the DIM-cycle cadence abut on both ports with no gap and
// no overlap.
//
// The model refuses illegal stimulus rather than absorbing it: a view that
// changes under the unit without a take, a residency flag that retracts, or a
// second op presented before the previous one was taken are all things the port
// contract forbids, and a harness that could emit them would produce arguments
// about whose fault a failure was.
#ifndef RTL_TB_TENSOR_SEQ_TENSOR_SEQ_MODEL_H_
#define RTL_TB_TENSOR_SEQ_TENSOR_SEQ_MODEL_H_

#include "tensor_cmd_fe_model.h"

#include <array>
#include <cstdint>
#include <deque>
#include <sstream>
#include <stdexcept>
#include <string>

namespace tensor_seq_tb {

using tensor_cmd_fe_tb::Cmd;
using tensor_cmd_fe_tb::Op;
using tensor_cmd_fe_tb::op_name;

// One logical tile row: DIM INT8 lanes on the 128-bit array-facing port.
constexpr unsigned kMaxDim = 16;
using Row = std::array<uint8_t, kMaxDim>;

struct Params {
    // Tile-pair slots the index port selects between (spec 4.6.1
    // tensor_stage_pair_slots). Only the port width depends on it here.
    unsigned slots = 2;
    // Systolic array dimension (spec 4.6.1 tensor_array_dim), fixed at 16 in
    // v1: it is the beat-run length and the back-to-back TMMA cadence.
    unsigned dim = 16;
    // tensor_stage's read-out depth, tensor_pkg::TENSOR_RD_LEAD: an index
    // driven at X is captured at X, selected at X+1, muxed at X+2 and on the
    // port during X+3.
    unsigned rd_lead = 3;
    // tensor_pkg::TENSOR_TMMA_LAT / TENSOR_MOVE_LAT -- completion offsets from
    // the op's start cycle. These are PACKAGE constants, derived from
    // tensor_pkg's own TENSOR_ARRAY_DIM rather than from the module's DIM
    // parameter, so they do not move when `dim` above does. TMMA_LAT is
    // DIM + TENSOR_ARRAY_LAT + TMEM_RMW_PIPE = 16 + 36 + 3.
    unsigned tmma_lat = 55;
    unsigned move_lat = 1;
    // tensor_pkg::TENSOR_TMEMLD_BURST -- a TMEMLD's SMEM window is its whole
    // burst, so its chain point is BURST_BEATS past its start rather than
    // move_lat. A TMEMZ reads no scratchpad and keeps move_lat.
    unsigned burst_beats = 2;
    // tensor_stage's fixed fill length: every fill fetches both tiles, so it is
    // 2 * (tile bytes / bank-row bytes) aligned bank-row reads, always. Not a
    // port of this unit -- it appears here because the residency a scenario
    // declares for a tile behind a TMEMLD burst is derived from it.
    unsigned fill_reads = 8;

    // The fill read index from which the slot is resident within rd_lead
    // cycles, clamped at the fill's first read (tensor_stage's lookahead).
    unsigned lead_index() const {
        return fill_reads > rd_lead ? fill_reads - rd_lead : 0u;
    }
};

// What the harness presents to the unit for one cycle.
struct Inputs {
    bool str_valid = false;
    Cmd str_cmd;
    unsigned str_w_slot = 0;
    unsigned str_a_slot = 0;
    bool str_ready_next3 = false;
    bool smem_owned = false;
    // tensor_stage's read-out returns, RD_LEAD cycles behind the index.
    bool w_rd_valid = false;
    Row w_rd_data{};
    bool a_rd_valid = false;
    Row a_rd_data{};
};

// What the unit presents DURING a cycle (the combinational group). The
// array-facing streams are here rather than in the registered group because
// this unit wires tensor_stage's already-registered read-port outputs straight
// through: within this module they are combinational.
struct Comb {
    bool w_rd_en = false;
    unsigned w_rd_slot = 0;
    unsigned w_rd_row = 0;
    bool a_rd_en = false;
    unsigned a_rd_slot = 0;
    unsigned a_rd_row = 0;
    bool str_take = false;

    bool w_row_valid = false;
    Row w_row_data{};
    bool a_row_valid = false;
    Row a_row_data{};

    // Model-side observability for scenarios: the schedule decision this cycle
    // carries. Not a port -- a scenario asserts against the PORTS and uses
    // these only to name the cycle it is asserting about.
    bool tmma_commit = false;
    bool move_commit = false;
    unsigned residual_lead = 0;  // r, valid on a move_commit cycle
    uint64_t start_cycle = 0;    // S of the op committed this cycle
    uint64_t completion = 0;     // C of the op committed this cycle
};

// What the unit's flops hold AFTER a cycle's edge, i.e. what a consumer reads
// during the NEXT cycle.
struct RegOut {
    bool desc_valid = false;
    unsigned desc_op = 0;
    unsigned desc_warp = 0;
    unsigned desc_row = 0;
    bool desc_hi = false;
    bool desc_done = false;
    // The payload registers carry no reset: nothing says what they hold before
    // the first descriptor is published, so a comparison is declined there.
    bool desc_payload_known = false;
};

// A started op, as the model records it -- what a scenario asserts the schedule
// against.
struct Started {
    Cmd cmd;
    uint64_t commit_cycle = 0;
    uint64_t start_cycle = 0;
    uint64_t completion_cycle = 0;
    unsigned residual_lead = 0;
};

class ModelError : public std::logic_error {
 public:
    explicit ModelError(const std::string& what) : std::logic_error(what) {}
};

class Model {
 public:
    explicit Model(const Params& params) : p_(params) { reset(); }

    const Params& params() const { return p_; }

    void reset() {
        now_ = 0;
        have_prev_ = false;
        prev_is_tmma_ = false;
        prev_cad_bound_ = 0;
        prev_completion_ = 0;
        tmma_commit_at_ = 0;
        tmma_commit_pending_ = false;
        w_run_ = false;
        w_beat_ = 0;
        w_slot_ = 0;
        w_slot_known_ = false;
        a_start_ = false;
        a_run_ = false;
        a_beat_ = 0;
        a_slot_ = 0;
        a_slot_known_ = false;
        out_ = RegOut{};
        pending_done_.clear();
        started_.clear();
        view_valid_ = false;
        view_taken_ = false;
    }

    uint64_t cycle() const { return now_; }
    const std::deque<Started>& started() const { return started_; }
    const RegOut& out() const { return out_; }

    // The order bound this model says applies to `op` at the current cycle,
    // expressed as the earliest legal START cycle. Scenarios use it to state
    // expectations in the spec's own vocabulary.
    uint64_t earliest_start(Op op) const {
        if (!have_prev_) return now_;
        if (prev_is_tmma_ && op == Op::TMMA) return prev_cad_bound_;
        return prev_completion_;
    }

    // What the unit presents during this cycle, given `in` and the freeze.
    Comb comb(const Inputs& in, bool stall) const {
        Comb c;
        c.w_row_valid = in.w_rd_valid;
        c.w_row_data = in.w_rd_data;
        c.a_row_valid = in.a_rd_valid;
        c.a_row_data = in.a_rd_data;

        const bool tmma_take = tmma_commit_pending_ &&
                               now_ == tmma_commit_at_ + p_.rd_lead;
        const bool tmma_go = go_tmma(in);
        const bool move_go = go_move(in);

        c.tmma_commit = tmma_go && !stall;
        c.move_commit = move_go && !stall;
        c.str_take = !stall && (move_go || tmma_take);

        c.w_rd_en = !stall && (c.tmma_commit || w_run_);
        c.w_rd_slot = c.tmma_commit ? in.str_w_slot : w_slot_;
        c.w_rd_row = c.tmma_commit ? 0u : w_beat_;
        c.a_rd_en = !stall && (a_start_ || a_run_);
        c.a_rd_slot = a_slot_;
        c.a_rd_row = a_beat_;

        if (c.tmma_commit) {
            c.start_cycle = now_ + p_.rd_lead;
            c.completion = c.start_cycle + p_.tmma_lat;
        } else if (c.move_commit) {
            c.residual_lead = residual_lead();
            const bool is_tmemld = in.str_cmd.op == Op::TMEMLD;
            c.start_cycle = is_tmemld ? now_ : now_ + c.residual_lead;
            c.completion =
                c.start_cycle + (is_tmemld ? p_.burst_beats : p_.move_lat);
        }
        return c;
    }

    // Advances one cycle. A frozen cycle advances nothing but the model's own
    // clock: the whole schedule is logical time, so a frozen cycle
    // re-evaluates identically (module header, FREEZE).
    void step(const Inputs& in, bool stall) {
        check_view_legality(in);
        const Comb c = comb(in, stall);

        if (stall) {
            // Everything holds: the registers, the runs, the countdowns and the
            // done pipe. `now_` is LOGICAL time here, so it does not advance.
            record_view(in, /*taken=*/false);
            return;
        }

        // ---- the order bounds, reloaded by whichever class committed --------
        if (c.tmma_commit) {
            have_prev_ = true;
            prev_is_tmma_ = true;
            prev_cad_bound_ = c.start_cycle + p_.dim;
            prev_completion_ = c.completion;
        } else if (c.move_commit) {
            have_prev_ = true;
            prev_is_tmma_ = false;
            prev_cad_bound_ = 0;
            prev_completion_ = c.completion;
        }

        if (c.tmma_commit || c.move_commit) {
            Started started;
            started.cmd = in.str_cmd;
            started.commit_cycle = now_;
            started.start_cycle = c.start_cycle;
            started.completion_cycle = c.completion;
            started.residual_lead = c.residual_lead;
            started_.push_back(started);
        }

        // ---- the take pipe --------------------------------------------------
        if (c.tmma_commit) {
            if (tmma_commit_pending_) {
                throw ModelError(
                    "a second TMMA committed while the previous one's take was "
                    "still in the read-out lead");
            }
            tmma_commit_at_ = now_;
            tmma_commit_pending_ = true;
        }
        if (tmma_commit_pending_ && now_ == tmma_commit_at_ + p_.rd_lead) {
            tmma_commit_pending_ = false;
        }

        // ---- the beat runs --------------------------------------------------
        const bool a_start_next = c.tmma_commit;
        if (c.tmma_commit) {
            if (w_run_) {
                throw ModelError(
                    "a weight run started while the previous one was still in "
                    "progress -- consecutive runs abut, they never overlap");
            }
            w_run_ = true;
            w_beat_ = 1;
            w_slot_ = in.str_w_slot;
            w_slot_known_ = true;
        } else if (w_run_) {
            if (w_beat_ == p_.dim - 1) {
                w_run_ = false;
                w_beat_ = 0;
            } else {
                w_beat_++;
            }
        }
        if (a_start_) {
            if (a_run_) {
                throw ModelError(
                    "an activation run started while the previous one was still "
                    "in progress");
            }
            a_run_ = true;
            a_beat_ = 1;
        } else if (a_run_) {
            if (a_beat_ == p_.dim - 1) {
                a_run_ = false;
                a_beat_ = 0;
            } else {
                a_beat_++;
            }
        }
        if (c.tmma_commit) {
            a_slot_ = in.str_a_slot;
            a_slot_known_ = true;
        }
        a_start_ = a_start_next;

        // ---- the descriptor / done stream ----------------------------------
        RegOut next;
        next.desc_valid = c.tmma_commit || c.move_commit;
        if (next.desc_valid) {
            next.desc_op = static_cast<unsigned>(in.str_cmd.op);
            next.desc_warp = in.str_cmd.warp;
            next.desc_row = in.str_cmd.effective_row;
            next.desc_hi = in.str_cmd.tmma_hi;
            next.desc_payload_known = true;
        } else {
            next.desc_op = out_.desc_op;
            next.desc_warp = out_.desc_warp;
            next.desc_row = out_.desc_row;
            next.desc_hi = out_.desc_hi;
            next.desc_payload_known = out_.desc_payload_known;
        }
        if (c.move_commit) {
            pending_done_.push_back(c.completion);
        }
        // desc_done_q is asserted DURING the move's completion cycle, so the
        // edge that sets it is the cycle before.
        next.desc_done = false;
        while (!pending_done_.empty() && pending_done_.front() <= now_ + 1) {
            if (pending_done_.front() != now_ + 1) {
                throw ModelError(
                    "a move's completion cycle was passed without a done pulse");
            }
            if (next.desc_done) {
                throw ModelError(
                    "two moves completed on the same cycle -- completions are "
                    "strictly ordered");
            }
            next.desc_done = true;
            pending_done_.pop_front();
        }
        out_ = next;

        record_view(in, c.str_take);
        now_++;
    }

    // The slot legs are only meaningful once a commit has loaded them; the
    // registers carry no reset.
    bool w_slot_known() const { return w_slot_known_; }
    bool a_slot_known() const { return a_slot_known_; }

 private:
    bool go_tmma(const Inputs& in) const {
        if (!in.str_valid || in.str_cmd.op != Op::TMMA) return false;
        if (!in.str_ready_next3) return false;
        // The lead a TMMA earns: it may commit up to RD_LEAD cycles before its
        // order bound, because its first weight index is driven there.
        if (now_ + p_.rd_lead < earliest_start(Op::TMMA)) return false;
        // One commit per op: the head does not advance until the take, so a
        // TMMA in its lead must not commit again.
        if (tmma_commit_pending_) return false;
        return true;
    }

    bool go_move(const Inputs& in) const {
        if (!in.str_valid) return false;
        if (in.str_cmd.op == Op::TMEMZ) {
            // TMEMZ binds nothing on its take, so it takes a TMMA's lead.
            return now_ + p_.rd_lead >= earliest_start(Op::TMEMZ);
        }
        if (in.str_cmd.op == Op::TMEMLD) {
            // TMEMLD presents its full-bandwidth burst ON the take cycle under
            // the committed grant, so it commits AT its start and not before.
            return now_ >= earliest_start(Op::TMEMLD) && in.smem_owned;
        }
        return false;
    }

    // r = the cycles by which a committing move's commit leads its start,
    // saturated into [0, RD_LEAD] exactly as the countdown that carries it is.
    unsigned residual_lead() const {
        if (!have_prev_ || prev_completion_ <= now_) return 0;
        const uint64_t gap = prev_completion_ - now_;
        return gap > p_.rd_lead ? p_.rd_lead : static_cast<unsigned>(gap);
    }

    // The show-ahead contract: the admitted head is HELD, unchanged, until it
    // is taken.
    void check_view_legality(const Inputs& in) {
        if (view_valid_ && !view_taken_) {
            if (!in.str_valid) {
                throw ModelError(
                    "the admitted view was withdrawn without a take -- the "
                    "show-ahead contract holds the head until str_take");
            }
            if (in.str_cmd.packed() != view_cmd_.packed() ||
                in.str_w_slot != view_w_slot_ || in.str_a_slot != view_a_slot_) {
                std::ostringstream os;
                os << "the admitted view changed without a take: was "
                   << view_cmd_.str() << " slots " << view_w_slot_ << "/"
                   << view_a_slot_ << ", now " << in.str_cmd.str() << " slots "
                   << in.str_w_slot << "/" << in.str_a_slot;
                throw ModelError(os.str());
            }
            if (view_ready_next_ && !in.str_ready_next3) {
                throw ModelError(
                    "str_ready_next3 retracted while its op waited at the head "
                    "-- residency does not un-happen");
            }
        }
    }

    void record_view(const Inputs& in, bool taken) {
        view_valid_ = in.str_valid;
        view_cmd_ = in.str_cmd;
        view_w_slot_ = in.str_w_slot;
        view_a_slot_ = in.str_a_slot;
        view_ready_next_ = in.str_ready_next3;
        view_taken_ = taken;
    }

    Params p_;
    uint64_t now_ = 0;

    bool have_prev_ = false;
    bool prev_is_tmma_ = false;
    uint64_t prev_cad_bound_ = 0;
    uint64_t prev_completion_ = 0;

    uint64_t tmma_commit_at_ = 0;
    bool tmma_commit_pending_ = false;

    bool w_run_ = false;
    unsigned w_beat_ = 0;
    unsigned w_slot_ = 0;
    bool w_slot_known_ = false;
    bool a_start_ = false;
    bool a_run_ = false;
    unsigned a_beat_ = 0;
    unsigned a_slot_ = 0;
    bool a_slot_known_ = false;

    RegOut out_;
    std::deque<uint64_t> pending_done_;
    std::deque<Started> started_;

    bool view_valid_ = false;
    Cmd view_cmd_;
    unsigned view_w_slot_ = 0;
    unsigned view_a_slot_ = 0;
    bool view_ready_next_ = false;
    bool view_taken_ = false;
};

}  // namespace tensor_seq_tb

#endif  // RTL_TB_TENSOR_SEQ_TENSOR_SEQ_MODEL_H_
