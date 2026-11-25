// tensor_drain_model — rtl/core/tensor_drain.sv's contract restated as an
// independent ABSOLUTE-CYCLE schedule: the accumulate walk a TMMA's output rows
// land on, the overwrite drive a move makes, the serialized completion stream,
// and the spec section 4.3 two-cycles-ahead drain-read parity status.
//
// WRITTEN FROM THE CONTRACT, NOT THE RTL. The unit carries its schedule in an
// L-deep lead shift register, a 13-bit sweep counter and two carry registers;
// this model carries the same schedule as a MAP FROM CYCLE NUMBER TO EVENT,
// built the moment a descriptor is seen, out of the offsets the module header
// and spec section 4.6.1 state:
//
//   op      descriptor P   accumulate drive          write presented   done
//   ------  -------------  ------------------------  ----------------  ------
//   TMMA    S - 2          row i at P + 3 + i + L    drive + R         last
//                          (i = 0..DIM-1, sweep row                    drive
//                           = effective_row + i)                       + R
//   TMEMZ   S - r + 1      none                      C + 1             = the
//   TMEMLD  S + 1 = C      none                      C + 1             write
//
// with L = TENSOR_ARRAY_LAT, R = TMEM_RMW_PIPE and r a TMEMZ's residual commit
// lead. A unit whose lead pipe, sweep counter or carry depth is off by one
// disagrees with the absolute form immediately, which is the whole point of not
// transcribing it.
//
// TWO INDEPENDENT DERIVATIONS OF THE SAME WINDOW, CROSS-CHECKED. The accumulate
// events above are derived FORWARD from the descriptor cycle P. The parity
// status is derived from the sim's own predicate instead — TensorUnit::
// accumulate_read_parity(), which works BACKWARD from the op's completion
// cycle C = S + TENSOR_TMMA_LAT: the reads occupy [C - (R + DIM - 1), C - R]
// and the read at cycle t targets effective_row + (t - window_start). The model
// builds both maps and requires them to agree row for row, so a schedule error
// in either restatement is caught here rather than being blamed on the DUT.
//
// THE SWEEP IS 13 BITS AND THE PORT DRIVE IS 12. effective_row is the
// issue-resolved (tmem_base + imm12) & 0xFFF, so it is at most 0xFFF, but spec
// section 2.2's wrap-once-then-clamp rule forbids re-wrapping the `+ i` sweep:
// the walk reaches 0xFFF + DIM - 1 = 4110. The model therefore keeps the TRUE
// 13-bit sweep row and states the 12-bit port drive as a fold of it — a sweep
// row past 0xFFF is presented as ROW_OOB, past TMEM_ROWS, so the spec section
// 7.1 clamp in tensor_mem drops the write and nothing aliases onto live rows
// 0..14. The parity status is the TRUE sweep row's low bit, never the folded
// drive's, and it is CLAMP-BLIND: a dropped row still occupies its read slot.
//
// The model refuses illegal stimulus rather than absorbing it: a completion
// pulse with no move owed, two accumulate runs wanting one cycle, two
// completions on one cycle, completions out of arrival order, and a descriptor
// population past the queue's capacity are all things the unit's header
// declares undefined and deliberately leaves unguarded, so a harness that could
// emit one would produce arguments about whose fault a failure was.
#ifndef RTL_TB_TENSOR_DRAIN_TENSOR_DRAIN_MODEL_H_
#define RTL_TB_TENSOR_DRAIN_TENSOR_DRAIN_MODEL_H_

#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tensor_drain_tb {

// tensor_pkg::tensor_op_e, value for value.
enum class Op : unsigned { TMMA = 0, TMEMLD = 1, TMEMZ = 2 };

inline const char* op_name(Op op) {
    switch (op) {
        case Op::TMMA:   return "TMMA";
        case Op::TMEMLD: return "TMEMLD";
        default:         return "TMEMZ";
    }
}

inline bool is_move(Op op) { return op != Op::TMMA; }

// tensor_pkg::TENSOR_RD_LEAD. It belongs to tensor_seq -- it is what fixes
// where a TMMA's and a TMEMZ's descriptor ride relative to their start cycles
// -- and appears here because both the descriptor cycle P = S - (RD_LEAD - 1)
// and the schedule builder below are stated in terms of it.
constexpr unsigned kRdLead = 3;

struct Params {
    // Tensor array dimension (spec 4.6.1 tensor_array_dim), fixed at 16 in
    // v1: the accumulate run length and the back-to-back tile cadence.
    unsigned dim = 16;
    // tensor_pkg::TENSOR_ARRAY_LAT -- L, the in-array latency measured at the
    // array's PORT: the activation input register + the 3-stage MAC pipe +
    // the 2 adder-tree ranks.
    unsigned array_lat = 6;
    // tensor_pkg::TMEM_RMW_PIPE -- R, the accumulate read-modify-write depth.
    unsigned rmw = 3;
    // tensor_pkg::TENSOR_TMMA_LAT -- the completion offset from a tile's start
    // cycle S. Carried separately from the drive offsets above precisely so the
    // two derivations can be cross-checked rather than sharing an arithmetic.
    unsigned tmma_lat = 25;
    // Spec 4.3's gate-rank-to-read distance for the consumer this unit feeds:
    // the scheduler evaluates the row-parity gate LIVE in its SELECT rank, and
    // a TMEMRD selected there presents its row query three REGISTERED forward
    // edges later (SELECT -> ACT -> operand collect -> the ALU's face cycle),
    // so the published status must name the parity of the accumulate read
    // THREE cycles from now.
    unsigned parity_lookahead = 3;
    // Spec 4.6.1's drain table: the constant offset from a TMMA's descriptor
    // cycle P to its FIRST accumulate read, so row i is read at
    // P + acc_lead + i + array_lat. Carried SEPARATELY from parity_lookahead
    // even though the unit builds both out of one register chain: the unit
    // shortens its lead pipe by exactly the depth the lookahead adds to the
    // port chain, so this offset is invariant under a lookahead change and a
    // model that derived it from the lookahead would move the schedule.
    unsigned acc_lead = 3;
    // tensor_pkg::TMEM_ROW_W -- the width of the TMEM row port.
    unsigned row_w = 12;
    // tensor_pkg::TMEM_ROWS -- the physical row count spec 7.1 clamps against.
    unsigned tmem_rows = 512;
    // The unit's DESC_DEPTH: published-but-not-yet-consumed descriptors.
    unsigned desc_depth = 8;

    uint32_t row_mask() const { return (1u << row_w) - 1u; }
    // The row a folded (past the 12-bit port) sweep step is presented as.
    uint32_t row_oob() const { return row_mask(); }
    // The 12-bit port value for a 13-bit sweep row.
    uint32_t fold(uint32_t sweep) const {
        return sweep > row_mask() ? row_oob() : sweep;
    }
};

// What the harness presents to the unit for one cycle.
struct Inputs {
    bool desc_valid = false;
    Op desc_op = Op::TMMA;
    uint32_t desc_row = 0;  // 12-bit issue-resolved effective row
    bool desc_hi = false;
    bool desc_done = false;
};

// What the unit presents DURING a cycle. The overwrite drive is here rather
// than in the registered group because it is desc_done_q -- a flop output of
// the sequencer -- wired through, so within this module it is combinational.
struct Comb {
    bool ovw_valid = false;
    uint32_t ovw_row = 0;
    bool ovw_zero = false;
};

// What the unit's flops hold AFTER a cycle's edge, i.e. what a consumer reads
// during the NEXT cycle. drain_parity_* are assigns off reset-backed flops, so
// they move only on an edge and belong here with the rest.
struct RegOut {
    bool acc_valid = false;
    uint32_t acc_row = 0;    // the 12-bit PORT value (folded)
    uint32_t acc_sweep = 0;  // the TRUE 13-bit sweep row behind it
    bool acc_half = false;
    bool acc_last = false;
    bool head_done = false;
    bool parity_valid = false;
    bool parity = false;
};

// One accumulate beat, as the schedule states it.
struct AccEvent {
    uint32_t sweep_row = 0;  // TRUE 13-bit sweep row, never re-wrapped
    bool half = false;
    bool last = false;
    size_t arrival = 0;
};

class ModelError : public std::logic_error {
 public:
    explicit ModelError(const std::string& what) : std::logic_error(what) {}
};

class Model {
 public:
    explicit Model(const Params& params) : p_(params) { reset(); }

    const Params& params() const { return p_; }
    uint64_t cycle() const { return now_; }
    const RegOut& out() const { return out_; }

    void reset() {
        now_ = 0;
        arrivals_ = 0;
        acc_.clear();
        read_parity_.clear();
        done_.clear();
        occupancy_.clear();
        pending_moves_.clear();
        out_ = RegOut{};
    }

    // ---- absolute-cycle schedule, for whole-run expectation helpers --------
    const std::map<uint64_t, AccEvent>& acc_events() const { return acc_; }
    const std::map<uint64_t, uint32_t>& read_parity() const {
        return read_parity_;
    }
    const std::map<uint64_t, size_t>& done_events() const { return done_; }

    // What the unit presents DURING the current cycle, given `in`. Independent
    // of the freeze: the overwrite drive is a function of the held inputs and
    // the held queue, and the producer freezes on the same wire.
    Comb comb(const Inputs& in) const {
        Comb c;
        c.ovw_valid = in.desc_done;
        if (!in.desc_done) return c;
        // The completing move is the OLDEST move descriptor not yet completed.
        // It may be the one published on this very cycle: a move whose residual
        // commit lead is zero has P == C, which is the tightest schedule the
        // architecture produces.
        if (!pending_moves_.empty()) {
            c.ovw_row = pending_moves_.front().row;
            c.ovw_zero = pending_moves_.front().zero;
        } else if (in.desc_valid && is_move(in.desc_op)) {
            c.ovw_row = in.desc_row;
            c.ovw_zero = in.desc_op == Op::TMEMZ;
        } else {
            throw ModelError(
                "a completion pulse arrived with no move owed -- desc_done_q is "
                "asserted during a MOVE's completion cycle and never otherwise");
        }
        return c;
    }

    // Advances one cycle. A frozen cycle advances nothing: the whole schedule
    // is logical time, so a frozen cycle re-evaluates identically (module
    // header, FREEZE).
    void step(const Inputs& in, bool stall) {
        if (stall) return;

        if (in.desc_valid) {
            if (in.desc_row > p_.row_mask()) {
                throw ModelError(
                    "a descriptor carries a row wider than the 12-bit port -- "
                    "effective_row is the issue-resolved (base + imm12) & 0xFFF");
            }
            if (in.desc_op == Op::TMMA) {
                schedule_tmma(now_, in.desc_row, in.desc_hi, arrivals_);
            } else {
                Pending pending;
                pending.row = in.desc_row;
                pending.zero = in.desc_op == Op::TMEMZ;
                pending.arrival = arrivals_;
                pending.published = now_;
                pending_moves_.push_back(pending);
            }
            ++arrivals_;
        }

        if (in.desc_done) {
            if (pending_moves_.empty()) {
                throw ModelError(
                    "a completion pulse arrived with no move owed -- desc_done_q "
                    "is asserted during a MOVE's completion cycle and never "
                    "otherwise");
            }
            const Pending pending = pending_moves_.front();
            pending_moves_.pop_front();
            // The uniform completion rule at this boundary: the overwrite port
            // is driven on the sequencer's completion cycle C, the write
            // presents at C + 1 (tensor_mem's depth-1 overwrite port), and the
            // completion fires with it. See the module header's divergence note.
            add_done(now_ + 1, pending.arrival);
            occupy(pending.published, now_);
        }

        RegOut next;
        const auto acc = acc_.find(now_ + 1);
        if (acc != acc_.end()) {
            next.acc_valid = true;
            next.acc_sweep = acc->second.sweep_row;
            next.acc_row = p_.fold(acc->second.sweep_row);
            next.acc_half = acc->second.half;
            next.acc_last = acc->second.last;
        }
        next.head_done = done_.count(now_ + 1) != 0;
        // Spec 4.3: during cycle T the status describes the accumulate read of
        // cycle T + parity_lookahead. The row it reports is the TRUE sweep
        // row's parity, which is what makes the status clamp-blind.
        const auto parity =
            read_parity_.find(now_ + 1 + p_.parity_lookahead);
        if (parity != read_parity_.end()) {
            next.parity_valid = true;
            next.parity = (parity->second & 1u) != 0;
        }
        out_ = next;

        ++now_;
    }

    // Whole-run legality, checked once a scenario has drained. Kept out of
    // step() because a TMMA's completion is scheduled at its descriptor cycle
    // and a move's at its completion cycle, so the two are not scheduled in
    // chronological order and an incremental order check would be wrong.
    void self_check() const {
        size_t last_arrival = 0;
        bool have_last = false;
        for (const auto& entry : done_) {
            if (have_last && entry.second <= last_arrival) {
                std::ostringstream os;
                os << "completion at cycle " << entry.first << " retires op "
                   << entry.second << " after op " << last_arrival
                   << " -- completions are serialized in ARRIVAL order";
                throw ModelError(os.str());
            }
            last_arrival = entry.second;
            have_last = true;
        }
        check_capacity();
        if (!pending_moves_.empty()) {
            throw ModelError(
                "the run ended with a move descriptor never completed -- its "
                "overwrite drive and completion were never observed");
        }
    }

 private:
    struct Pending {
        uint32_t row = 0;
        bool zero = false;
        size_t arrival = 0;
        uint64_t published = 0;
    };

    void schedule_tmma(uint64_t p, uint32_t eff, bool hi, size_t arrival) {
        // THE DRIVE SCHEDULE. The array exits output row i at
        // P + acc_lead + i + L and the old value's read address is presented on
        // that exit cycle, which is exactly the cycle tensor_mem's accumulate
        // port must be driven -- and with a TMMA's P = S - (RD_LEAD - 1) it
        // reduces to the RD_LEAD-invariant identity "row i is read at
        // S + 1 + i + L".
        const uint64_t drive_offset = p_.acc_lead;
        for (unsigned i = 0; i < p_.dim; ++i) {
            const uint64_t cycle = p + drive_offset + i + p_.array_lat;
            AccEvent event;
            event.sweep_row = eff + i;  // spec 2.2: the sweep is NOT re-wrapped
            event.half = hi;
            event.last = i + 1 == p_.dim;
            event.arrival = arrival;
            if (!acc_.emplace(cycle, event).second) {
                std::ostringstream os;
                os << "two accumulate runs want cycle " << cycle
                   << " -- back-to-back tiles abut, they never overlap";
                throw ModelError(os.str());
            }
        }

        // THE COMPLETION, from the drive schedule: R cycles after the last beat.
        const uint64_t last_beat =
            p + drive_offset + (p_.dim - 1) + p_.array_lat;
        add_done(last_beat + p_.rmw, arrival);

        // THE SIM-MIRROR READ WINDOW, derived the other way round: from the op's
        // start cycle S = P + RD_LEAD - 1 and the pinned completion offset. Two
        // derivations of one window, required to agree.
        const uint64_t completion = p + (kRdLead - 1) + p_.tmma_lat;
        if (completion != last_beat + p_.rmw) {
            throw ModelError(
                "the drive schedule and TENSOR_TMMA_LAT disagree about a tile's "
                "completion cycle -- the model's own two derivations are "
                "inconsistent");
        }
        const uint64_t window_end = completion - p_.rmw;
        const uint64_t window_start = window_end - (p_.dim - 1);
        for (uint64_t t = window_start; t <= window_end; ++t) {
            const uint32_t row =
                eff + static_cast<uint32_t>(t - window_start);
            read_parity_[t] = row;
            const auto drive = acc_.find(t);
            if (drive == acc_.end() || drive->second.sweep_row != row) {
                std::ostringstream os;
                os << "the accumulate-read window and the accumulate drive "
                      "disagree at cycle " << t;
                throw ModelError(os.str());
            }
        }

        // The queue entry a TMMA occupies: from its descriptor cycle to the
        // cycle its walk is armed at P + L (module header's DESC_DEPTH sizing
        // note).
        occupy(p, p + p_.array_lat);
    }

    void add_done(uint64_t cycle, size_t arrival) {
        if (!done_.emplace(cycle, arrival).second) {
            std::ostringstream os;
            os << "two completions want cycle " << cycle
               << " -- the completion stream carries at most one per cycle";
            throw ModelError(os.str());
        }
    }

    void occupy(uint64_t from, uint64_t until) {
        if (until <= from) return;  // consumed on its own descriptor cycle
        occupancy_.emplace_back(from, until);
    }

    void check_capacity() const {
        std::map<uint64_t, int> deltas;
        for (const auto& span : occupancy_) {
            deltas[span.first] += 1;
            deltas[span.second] -= 1;
        }
        int live = 0;
        for (const auto& delta : deltas) {
            live += delta.second;
            if (live > static_cast<int>(p_.desc_depth)) {
                std::ostringstream os;
                os << "cycle " << delta.first << " holds " << live
                   << " published-but-unconsumed descriptors, past DESC_DEPTH "
                   << p_.desc_depth;
                throw ModelError(os.str());
            }
        }
    }

    Params p_;
    uint64_t now_ = 0;
    size_t arrivals_ = 0;

    std::map<uint64_t, AccEvent> acc_;
    std::map<uint64_t, uint32_t> read_parity_;
    std::map<uint64_t, size_t> done_;
    std::vector<std::pair<uint64_t, uint64_t>> occupancy_;
    std::deque<Pending> pending_moves_;
    RegOut out_;
};

// ---------------------------------------------------------------------------
// The descriptor stream a legal op schedule produces
//
// tensor_seq's contract (its module header's DESCRIPTOR HANDOFF section) fixes
// where each class's descriptor rides relative to its start cycle S:
//     TMMA    P = S - (TENSOR_RD_LEAD - 1)
//     TMEMLD  P = S + 1 = C
//     TMEMZ   P = S - r + 1, r the residual commit lead in [0, TENSOR_RD_LEAD]
// and spec section 4.6.1's pipeline order fixes S itself: a TMMA after a TMMA
// starts DIM cycles after the previous weight start, and anything else starts
// at or after the previous op's completion.
// ---------------------------------------------------------------------------
struct ScheduledOp {
    Op op = Op::TMMA;
    uint32_t row = 0;
    bool hi = false;
    uint64_t start = 0;       // S
    uint64_t completion = 0;  // C
    uint64_t desc = 0;        // P
    unsigned residual = 0;    // r, moves only
};

// One descriptor pulse the harness drives.
struct DescPulse {
    uint64_t cycle = 0;
    bool valid = false;
    Op op = Op::TMMA;
    uint32_t row = 0;
    bool hi = false;
    bool done = false;
};

// Turns a schedule into the per-cycle descriptor stream, checking as it goes
// that the stream obeys tensor_seq's one-descriptor-per-cycle contract.
inline std::map<uint64_t, DescPulse> descriptor_stream(
    const std::vector<ScheduledOp>& ops) {
    std::map<uint64_t, DescPulse> stream;
    for (const ScheduledOp& op : ops) {
        DescPulse& pulse = stream[op.desc];
        if (pulse.valid) {
            std::ostringstream os;
            os << "two descriptors want cycle " << op.desc
               << " -- tensor_seq publishes at most one per cycle";
            throw ModelError(os.str());
        }
        pulse.cycle = op.desc;
        pulse.valid = true;
        pulse.op = op.op;
        pulse.row = op.row;
        pulse.hi = op.hi;
        if (is_move(op.op)) {
            DescPulse& done = stream[op.completion];
            if (done.done) {
                std::ostringstream os;
                os << "two moves complete on cycle " << op.completion
                   << " -- completions are strictly ordered";
                throw ModelError(os.str());
            }
            done.cycle = op.completion;
            done.done = true;
        }
    }
    return stream;
}

// ---------------------------------------------------------------------------
// The schedule builder
//
// Places ops at the tightest schedule spec section 4.6.1 allows and derives the
// descriptor stream tensor_seq would publish for it. Every legality rule the
// drain tracker's header declares undefined is enforced HERE rather than
// absorbed by the DUT.
// ---------------------------------------------------------------------------
class Schedule {
 public:
    Schedule(const Params& params, uint64_t first_start)
        : p_(params), first_start_(first_start) {}

    // `gap` delays the op past its order bound; `want_r` is the residual commit
    // lead a TMEMZ is placed with (clamped to what the descriptor stream's
    // one-per-cycle rule allows).
    void add(Op op, uint32_t row, bool hi, uint64_t gap = 0,
             unsigned want_r = kRdLead) {
        ScheduledOp entry;
        entry.op = op;
        entry.row = row;
        entry.hi = hi;

        uint64_t start = first_start_;
        if (have_prev_) {
            // Spec 4.6.1's pipeline order: back-to-back tiles chain on the
            // previous WEIGHT START, everything else on the previous COMPLETION.
            start = (prev_is_tmma_ && op == Op::TMMA) ? prev_start_ + p_.dim
                                                      : prev_completion_;
        }
        start += gap;

        for (;;) {
            entry.start = start;
            entry.completion =
                op == Op::TMMA ? start + p_.tmma_lat : start + 1;
            // tensor_seq's DESCRIPTOR HANDOFF: P = S - (RD_LEAD - 1) for a
            // TMMA, P = C for a TMEMLD, P = C - r for a TMEMZ.
            unsigned residual = 0;
            uint64_t desc = 0;
            if (op == Op::TMMA) {
                if (entry.start < kRdLead - 1) {
                    throw ModelError(
                        "a tile starts before its own descriptor lead -- a TMMA "
                        "publishes at P = S - (RD_LEAD - 1), so the schedule's "
                        "first start cannot precede that");
                }
                desc = entry.start - (kRdLead - 1);
            } else if (op == Op::TMEMLD) {
                desc = entry.completion;
            } else {
                residual = std::min(want_r, kRdLead);
                while (residual != 0 && have_prev_desc_ &&
                       entry.completion - residual <= prev_desc_) {
                    --residual;
                }
                desc = entry.completion - residual;
            }
            entry.residual = residual;
            entry.desc = desc;
            if (!have_prev_desc_ || desc > prev_desc_) break;
            // The stream carries at most one descriptor per cycle, so an op
            // whose descriptor would collide with its predecessor's simply
            // starts a cycle later. The order bounds are lower bounds.
            ++start;
        }

        check_queue_order(entry);

        prev_is_tmma_ = op == Op::TMMA;
        prev_start_ = entry.start;
        prev_completion_ = entry.completion;
        prev_desc_ = entry.desc;
        have_prev_ = true;
        have_prev_desc_ = true;
        ops_.push_back(entry);
        consumed_.push_back(consume_cycle(entry));
    }

    const std::vector<ScheduledOp>& ops() const { return ops_; }

    // Last logical cycle any expectation of this schedule lands on.
    uint64_t last_cycle() const {
        uint64_t last = 0;
        for (const ScheduledOp& op : ops_) {
            last = std::max(last, op.completion + 1);
        }
        return last;
    }

 private:
    // Where the descriptor leaves the unit's queue: a TMMA's when its walk is
    // armed, a move's when its overwrite is driven (module header, ONE QUEUE,
    // ONE CURSOR).
    uint64_t consume_cycle(const ScheduledOp& op) const {
        return op.op == Op::TMMA ? op.desc + p_.array_lat : op.completion;
    }

    // The single cursor serves both consumption points because they are already
    // in descriptor order and never coincide. A schedule that broke that would
    // present a move's overwrite from a stale queue head, so it is refused here.
    void check_queue_order(const ScheduledOp& entry) const {
        if (!is_move(entry.op)) return;
        for (size_t i = 0; i < ops_.size(); ++i) {
            if (consumed_[i] >= entry.completion) {
                std::ostringstream os;
                os << op_name(entry.op) << " completing at " << entry.completion
                   << " is behind a descriptor still queued at that cycle "
                      "(consumed at " << consumed_[i]
                   << ") -- the schedule is not one the architecture produces";
                throw ModelError(os.str());
            }
        }
    }

    Params p_;
    uint64_t first_start_;
    std::vector<ScheduledOp> ops_;
    std::vector<uint64_t> consumed_;
    bool have_prev_ = false;
    bool have_prev_desc_ = false;
    bool prev_is_tmma_ = false;
    uint64_t prev_start_ = 0;
    uint64_t prev_completion_ = 0;
    uint64_t prev_desc_ = 0;
};

// Last logical cycle any expectation of a schedule lands on.
inline uint64_t last_cycle_of(const std::vector<ScheduledOp>& ops) {
    uint64_t last = 0;
    for (const ScheduledOp& op : ops) {
        last = std::max(last, op.completion + 1);
    }
    return last;
}

}  // namespace tensor_drain_tb

#endif  // RTL_TB_TENSOR_DRAIN_TENSOR_DRAIN_MODEL_H_
