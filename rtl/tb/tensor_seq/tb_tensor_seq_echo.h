// tb_tensor_seq_echo — the piece every tensor_seq harness shares: tensor_stage's
// read-out, played back at the sequencer's boundary.
//
// The unit drives an index port and consumes the rows that port answers with
// TENSOR_RD_LEAD cycles later, wiring them straight through to the array. Every
// harness in this round therefore has to stand in for tensor_stage's two-cycle
// read-out, and all three want the same thing from it: a pipe of the DUT's OWN
// index port, answered with a slot/row-keyed byte pattern so what is driven in
// and what a checker expects agree by construction rather than by a side
// channel — the same address-keyed discipline the L2 replays' operand generator
// uses.
//
// The pipe advances once per LOGICAL cycle. A frozen cycle pushes nothing,
// which is what tensor_stage's own read-out does: it is frozen by the same
// global wire the sequencer is.
#ifndef RTL_TB_TENSOR_SEQ_TB_TENSOR_SEQ_ECHO_H_
#define RTL_TB_TENSOR_SEQ_TB_TENSOR_SEQ_ECHO_H_

#include "tensor_seq_model.h"

#include <cstdint>
#include <deque>

namespace tensor_seq_tb {

// byte(slot, row, lane) = f(seed, ...). Keyed on the INDEX rather than on a
// sequence number, so two consumers of the same index agree with no
// coordination.
inline uint8_t echo_byte(uint32_t seed, unsigned slot, unsigned row,
                         unsigned lane, bool weight) {
    uint32_t h = (slot * 0x9E3779B9u) ^ (row * 0x85EBCA6Bu) ^
                 (lane * 0xC2B2AE35u) ^ seed ^ (weight ? 0x5A5A5A5Au : 0u);
    h ^= h >> 15;
    h *= 0x2545F491u;
    h ^= h >> 13;
    // 0 is a legal byte but a degenerate expectation: a DUT returning an
    // all-zero port under --x-assign 0 must not agree by accident.
    return static_cast<uint8_t>((h & 0xFFu) | 0x01u);
}

inline Row echo_row(uint32_t seed, unsigned slot, unsigned row, unsigned dim,
                    bool weight) {
    Row out{};
    for (unsigned lane = 0; lane < dim; lane++) {
        out[lane] = echo_byte(seed, slot, row, lane, weight);
    }
    return out;
}

// Verilator presents a DIM*8-bit port as a word array; the harness packs and
// unpacks here rather than in each callback.
template <class Port>
inline void pack_row(Port& port, const Row& row, unsigned dim) {
    for (unsigned w = 0; w < (dim + 3) / 4; w++) {
        uint32_t word = 0;
        for (unsigned b = 0; b < 4 && (w * 4 + b) < dim; b++) {
            word |= static_cast<uint32_t>(row[w * 4 + b]) << (8 * b);
        }
        port[w] = word;
    }
}

template <class Port>
inline Row unpack_row(const Port& port, unsigned dim) {
    Row out{};
    for (unsigned i = 0; i < dim; i++) {
        out[i] = static_cast<uint8_t>((port[i / 4] >> (8 * (i % 4))) & 0xFFu);
    }
    return out;
}

// A RD_LEAD-deep pipe: what was indexed RD_LEAD logical cycles ago is what the
// read port presents now.
class EchoPipe {
 public:
    explicit EchoPipe(const Params& params) : p_(params) {
        slots_.resize(p_.rd_lead);
    }

    // Fills the read-out return half of an input vector for this cycle.
    void present(Inputs& in) const {
        const Slot& slot = slots_.front();
        in.w_rd_valid = slot.w_valid;
        in.w_rd_data = slot.w_data;
        in.a_rd_valid = slot.a_valid;
        in.a_rd_data = slot.a_data;
    }

    // Records the index this cycle drove. Called once per LOGICAL cycle.
    void push(const Comb& comb, uint32_t seed) {
        Slot slot;
        slot.w_valid = comb.w_rd_en;
        if (comb.w_rd_en) {
            slot.w_data =
                echo_row(seed, comb.w_rd_slot, comb.w_rd_row, p_.dim, true);
        }
        slot.a_valid = comb.a_rd_en;
        if (comb.a_rd_en) {
            slot.a_data =
                echo_row(seed, comb.a_rd_slot, comb.a_rd_row, p_.dim, false);
        }
        slots_.pop_front();
        slots_.push_back(slot);
    }

 private:
    struct Slot {
        bool w_valid = false;
        Row w_data{};
        bool a_valid = false;
        Row a_data{};
    };

    Params p_;
    std::deque<Slot> slots_;
};

}  // namespace tensor_seq_tb

#endif  // RTL_TB_TENSOR_SEQ_TB_TENSOR_SEQ_ECHO_H_
