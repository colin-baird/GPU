// tensor_cmd_fe_model — the tensor_cmd_fe port contract restated as two queues.
//
// Written from rtl/core/tensor_cmd_fe.sv's header and spec section 4.6.1 alone:
// an arrival queue the dispatch port pushes and `seq_take` pops, an in-flight
// queue `seq_take` pushes and `head_done_q` pops, a completion port registered
// off the pop, and one occupancy counter spanning both queues. It knows nothing
// about how either queue is built, so a DUT that reordered, dropped or
// duplicated an entry anywhere inside mismatches on the cycle the entry would
// have surfaced.
//
// THE LOAD-BEARING PROPERTY. Completions leave in arrival order, for all warps
// jointly and a fortiori per warp — the wait_group contract of spec section
// 4.6.1. Here that is not a rule the model checks but the shape of the model:
// there is one in-flight queue, `done` pops its front, and the completion port
// carries that front's identity. Any DUT that retires a younger op first
// mismatches on comp_warp / comp_op at that cycle.
//
// TWO OUTPUT GROUPS. The queue views and the occupancy accessors are REGISTERED
// forward: `step()` produces what they carry during the NEXT cycle. The
// completion port is COMBINATIONAL backward — the sim's next_release_ shape — so
// it is `completion()`, a function of this cycle's `head_done_q` and `stall` and
// of the state the previous edge left, presented DURING the completion cycle
// itself. Consulting it after step() would be reading it one cycle late, which
// is precisely the error the split exists to make unrepresentable.
//
// FREEZE. `stall` is the arbiter's REGISTERED writeback stall: high means this
// cycle's edge is frozen. step() returns immediately on a frozen cycle, so every
// registered output holds. Each frozen cycle driven at a DUT is therefore a
// positive check that the DUT held too. The completion pulse is gated by the
// same freeze: it is SUPPRESSED on a frozen cycle, and because its source
// `head_done_q` holds through the freeze it re-presents on the first unfrozen
// cycle. The scoreboard that consumes it is itself UN-GATED (§8), so the
// suppression is the whole of what makes it a consume-once pulse.
//
// INTERFACE LEGALITY. Pushing while full, taking with no sequencer view or a
// full in-flight queue, and completing with no retire view are all undefined by
// the contract. The model's predicates below name each precondition so a
// harness can refuse to drive one rather than tolerate it.
#ifndef RTL_TB_TENSOR_CMD_FE_TENSOR_CMD_FE_MODEL_H_
#define RTL_TB_TENSOR_CMD_FE_TENSOR_CMD_FE_MODEL_H_

#include <cstdint>
#include <deque>
#include <sstream>
#include <string>

namespace tensor_cmd_fe_tb {

// $clog2: ceil(log2(n)), with clog2(1) == 0.
inline unsigned clog2(unsigned n) {
    unsigned r = 0;
    while ((1u << r) < n) {
        r++;
    }
    return r;
}

// tensor_pkg::tensor_op_e.
enum class Op : unsigned { TMMA = 0, TMEMLD = 1, TMEMZ = 2 };

inline const char* op_name(unsigned op) {
    switch (op) {
        case 0: return "TMMA";
        case 1: return "TMEMLD";
        case 2: return "TMEMZ";
        default: return "?";
    }
}

// tensor_pkg::tensor_cmd_t, field for field and bit for bit. Verilator presents
// the 48-bit packed struct as one word, so the harness packs and unpacks here
// rather than in each scenario.
struct Cmd {
    Op op = Op::TMMA;
    unsigned warp = 0;           // TENSOR_WARP_W = 3
    unsigned effective_row = 0;  // TMEM_ROW_W = 12
    bool tmma_hi = false;
    unsigned a_base = 0;         // SMEM_ADDR_W = 15
    unsigned b_base = 0;         // SMEM_ADDR_W = 15

    static constexpr unsigned kWarpW = 3;
    static constexpr unsigned kRowW = 12;
    static constexpr unsigned kAddrW = 15;

    uint64_t packed() const {
        return (static_cast<uint64_t>(static_cast<unsigned>(op) & 0x3u) << 46) |
               (static_cast<uint64_t>(warp & 0x7u) << 43) |
               (static_cast<uint64_t>(effective_row & 0xFFFu) << 31) |
               (static_cast<uint64_t>(tmma_hi ? 1u : 0u) << 30) |
               (static_cast<uint64_t>(a_base & 0x7FFFu) << 15) |
               static_cast<uint64_t>(b_base & 0x7FFFu);
    }

    static Cmd unpack(uint64_t word) {
        Cmd cmd;
        cmd.op = static_cast<Op>((word >> 46) & 0x3u);
        cmd.warp = static_cast<unsigned>((word >> 43) & 0x7u);
        cmd.effective_row = static_cast<unsigned>((word >> 31) & 0xFFFu);
        cmd.tmma_hi = ((word >> 30) & 0x1u) != 0;
        cmd.a_base = static_cast<unsigned>((word >> 15) & 0x7FFFu);
        cmd.b_base = static_cast<unsigned>(word & 0x7FFFu);
        return cmd;
    }

    std::string str() const {
        std::ostringstream os;
        os << "{" << op_name(static_cast<unsigned>(op)) << " w" << warp << " row"
           << effective_row << (tmma_hi ? " hi" : " lo") << " a=0x" << std::hex
           << a_base << " b=0x" << b_base << std::dec << "}";
        return os.str();
    }
};

inline unsigned warp_of(uint64_t packed) {
    return static_cast<unsigned>((packed >> 43) & 0x7u);
}
inline unsigned op_of(uint64_t packed) {
    return static_cast<unsigned>((packed >> 46) & 0x3u);
}

// The registered outputs, as visible during one cycle.
struct View {
    bool seq_valid = false;
    uint64_t seq_cmd = 0;
    bool inflight_full = false;
    bool head_valid = false;
    uint64_t head_cmd = 0;
    bool full = false;
    unsigned size = 0;
    uint64_t pushes = 0;

    // seq_cmd_q / head_cmd_q ride no-reset queue storage qualified by their
    // valid: no contract says what either carries otherwise, so comparing there
    // would compare X-fill.
    bool matches(const View& o) const {
        if (seq_valid != o.seq_valid || inflight_full != o.inflight_full ||
            head_valid != o.head_valid || full != o.full || size != o.size ||
            pushes != o.pushes) {
            return false;
        }
        if (seq_valid && seq_cmd != o.seq_cmd) return false;
        if (head_valid && head_cmd != o.head_cmd) return false;
        return true;
    }

    std::string str() const {
        std::ostringstream os;
        os << "{seq=" << seq_valid;
        if (seq_valid) os << ":" << Cmd::unpack(seq_cmd).str();
        os << " ifull=" << inflight_full << " head=" << head_valid;
        if (head_valid) os << ":" << Cmd::unpack(head_cmd).str();
        os << " full=" << full << " size=" << size << " pushes=" << pushes
           << "}";
        return os.str();
    }
};

// The combinational completion port, as presented DURING one cycle. warp and op
// are read off the in-flight head's flops with no qualifier of their own, so
// nothing says what they carry while the pulse is low.
struct Comp {
    bool valid = false;
    unsigned warp = 0;
    unsigned op = 0;

    bool matches(const Comp& o) const {
        if (valid != o.valid) return false;
        return !valid || (warp == o.warp && op == o.op);
    }

    std::string str() const {
        std::ostringstream os;
        os << "{comp=" << valid;
        if (valid) os << ":w" << warp << "/" << op_name(op);
        os << "}";
        return os.str();
    }
};

// One cycle's whole observable boundary: the registered group as it stands after
// that cycle's edge, and the combinational completion port as it stood during
// the cycle.
struct Cycle {
    View reg;
    Comp comp;

    bool matches(const Cycle& o) const {
        return reg.matches(o.reg) && comp.matches(o.comp);
    }
    std::string str() const { return reg.str() + comp.str(); }
};

// The contract as two queues.
class Model {
 public:
    Model(unsigned depth, unsigned inflight_depth)
        : depth_(depth),
          inflight_depth_(inflight_depth),
          pushes_mask_((uint64_t{1} << (clog2(depth + 1) + 1)) - 1) {
        reset();
    }

    void reset() {
        arrival_.clear();
        inflight_.clear();
        out_ = View{};
    }

    // The completion port as presented DURING this cycle, given this cycle's
    // `done` and `stall` and the state the previous edge left. Call it BEFORE
    // step(): it names the op that is about to retire, which is the one at the
    // retire view for the whole of the cycle.
    Comp completion(bool done, bool stall) const {
        Comp comp;
        comp.valid = done && !stall;
        if (comp.valid) {
            comp.warp = warp_of(inflight_.front());
            comp.op = op_of(inflight_.front());
        }
        return comp;
    }

    // One cycle of the port contract, registered group only. `take` transfers
    // the sequencer view's op into the in-flight queue; `done` retires the
    // retire view's op and is the only path by which any entry leaves.
    void step(bool push, uint64_t data, bool take, bool done, bool stall) {
        if (stall) {
            return;  // a frozen cycle accepts nothing and changes nothing
        }
        if (done) {
            inflight_.pop_front();
        }
        if (take) {
            inflight_.push_back(arrival_.front());
            arrival_.pop_front();
        }
        if (push) {
            arrival_.push_back(data);
            out_.pushes = (out_.pushes + 1) & pushes_mask_;
        }
        out_.seq_valid = !arrival_.empty();
        if (out_.seq_valid) {
            out_.seq_cmd = arrival_.front();
        }
        out_.head_valid = !inflight_.empty();
        if (out_.head_valid) {
            out_.head_cmd = inflight_.front();
        }
        out_.inflight_full = inflight_.size() == inflight_depth_;
        // Accepted and not yet completed, wherever the op sits. The two queues
        // hand entries over at one edge, so their sum has no transfer gap.
        out_.size = static_cast<unsigned>(arrival_.size() + inflight_.size());
        out_.full = out_.size == depth_;
    }

    const View& out() const { return out_; }
    unsigned depth() const { return depth_; }
    unsigned inflight_depth() const { return inflight_depth_; }
    size_t arrival_size() const { return arrival_.size(); }
    size_t inflight_size() const { return inflight_.size(); }

    // The three preconditions the port contract leaves undefined. A harness
    // consults these instead of guessing; driving past one is a harness bug.
    bool may_push() const { return !out_.full; }
    bool may_take() const { return out_.seq_valid && !out_.inflight_full; }
    bool may_complete() const { return out_.head_valid; }

 private:
    unsigned depth_;
    unsigned inflight_depth_;
    uint64_t pushes_mask_;
    std::deque<uint64_t> arrival_;   // accepted, not yet taken
    std::deque<uint64_t> inflight_;  // taken, not yet completed
    View out_;
};

}  // namespace tensor_cmd_fe_tb

#endif  // RTL_TB_TENSOR_CMD_FE_TENSOR_CMD_FE_MODEL_H_
