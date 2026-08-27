// Shared helpers for the FETCH-side TB family (fetch_unit's smoke and L1
// suites and the front-end lockstep): the RV32 control-flow encodings the
// fetch stage's predecode discriminates, spec §4.2's static prediction policy
// restated as a pure function, and the `occ_d` packing the eligibility gate
// reads.
//
// EVERYTHING HERE IS HAND-DERIVED FROM THE SPEC, never from a DUT and never
// from the simulator. §2.1 supplies the B- and J-format immediate scatters and
// the reserved BRANCH `funct3` values; §4.2 supplies the four-line prediction
// policy. That independence is the whole value of the L1 rung: a testbench
// whose expectations came from either implementation cannot catch a mistake
// the two of them share.
//
// It also carries the driver primitives every `fetch_unit` top shares -- the
// clock edge, the idle vector and the reset sequence -- so that adding a pin to
// the unit is one edit rather than one per testbench. A pin missed in one
// driver would leave a floating input in that build alone, which `--x-assign
// unique` would then surface as a difference nothing in the RTL explains.
//
// The peer of `tb/issue_common/issue_tb_common.h` (the issue side) and
// `tb/dispatch_common/dispatch_tb_common.h` (the dispatch side).
#pragma once

#include <cstdint>
#include <type_traits>

namespace fetch_tb {

// ---- RV32 encodings (§2.1) -------------------------------------------------
// Built from the formats rather than assembled, so a word here is what the
// spec's field layout says it is and nothing else.

// ADDI rd, x0, imm — a plain non-control word. Never 0x0, which is INVALID.
inline uint32_t addi(uint32_t rd, uint32_t imm) {
    return ((imm & 0xFFFu) << 20) | (rd << 7) | 0x13u;
}

// LUI rd, imm20 — a second non-control word, for arms that need two distinct
// fall-through encodings.
inline uint32_t lui(uint32_t rd, uint32_t imm20) {
    return ((imm20 & 0xFFFFFu) << 12) | (rd << 7) | 0x37u;
}

// JAL x0, offset. The J-immediate is scattered: [20|10:1|11|19:12].
inline uint32_t jal(int32_t offset) {
    const uint32_t o = static_cast<uint32_t>(offset);
    uint32_t w = 0x6Fu;
    w |= ((o >> 20) & 1u) << 31;
    w |= ((o >> 1) & 0x3FFu) << 21;
    w |= ((o >> 11) & 1u) << 20;
    w |= ((o >> 12) & 0xFFu) << 12;
    return w;
}

// BRANCH x0, x0, offset at the given funct3. The B-immediate is scattered:
// [12|10:5|4:1|11]. funct3 0x2 and 0x3 are RESERVED (§2.1): a word carrying
// one of them is an illegal encoding, not a branch.
inline uint32_t branch(uint32_t f3, int32_t offset) {
    const uint32_t o = static_cast<uint32_t>(offset);
    uint32_t w = 0x63u | ((f3 & 0x7u) << 12);
    w |= ((o >> 12) & 1u) << 31;
    w |= ((o >> 5) & 0x3Fu) << 25;
    w |= ((o >> 1) & 0xFu) << 8;
    w |= ((o >> 11) & 1u) << 7;
    return w;
}

// JALR rd, rs1, imm at the given funct3. Only funct3 0 is legal; the rest are
// reserved, and every one of them is register-indirect control flow whose
// target is unknown at fetch time.
inline uint32_t jalr(uint32_t f3 = 0, uint32_t imm = 0) {
    return ((imm & 0xFFFu) << 20) | ((f3 & 0x7u) << 12) | 0x67u;
}

// ECALL / EBREAK (§6.5) — SYSTEM words, fall-through like any non-control one.
inline uint32_t ecall() { return 0x73u; }
inline uint32_t ebreak() { return 0x0010'0073u; }

// ---- spec §4.2's static prediction policy ----------------------------------
// "backward conditional branches: taken; forward conditional branches: not
// taken; JAL: taken to PC + imm; JALR: predicted as fall-through". A word that
// is not a LEGAL branch and not a JAL falls through — which covers JALR,
// SETRPC, JOIN, the SYSTEM words and every illegal encoding alike.

inline bool predict_taken(uint32_t instr) {
    const uint32_t op = instr & 0x7Fu;
    const uint32_t f3 = (instr >> 12) & 0x7u;
    if (op == 0x6Fu) return true;                       // JAL
    if (op == 0x63u && f3 != 2u && f3 != 3u) {          // legal BRANCH
        return ((instr >> 31) & 1u) != 0u;              // backward => taken
    }
    return false;
}

inline uint32_t predict_next(uint32_t pc, uint32_t instr) {
    if (!predict_taken(instr)) return pc + 4u;
    const uint32_t op = instr & 0x7Fu;
    if (op == 0x6Fu) {
        uint32_t imm = 0;
        imm |= ((instr >> 31) & 1u) << 20;
        imm |= ((instr >> 12) & 0xFFu) << 12;
        imm |= ((instr >> 20) & 1u) << 11;
        imm |= ((instr >> 21) & 0x3FFu) << 1;
        if ((imm >> 20) & 1u) imm |= 0xFFE0'0000u;
        return pc + imm;
    }
    uint32_t imm = 0;
    imm |= ((instr >> 31) & 1u) << 12;
    imm |= ((instr >> 7) & 1u) << 11;
    imm |= ((instr >> 25) & 0x3Fu) << 5;
    imm |= ((instr >> 8) & 0xFu) << 1;
    if ((imm >> 12) & 1u) imm |= 0xFFFF'E000u;
    return pc + imm;
}

// ---- `occ_d` packing -------------------------------------------------------
// The port is packed [NUM_WARPS][IB_DEPTH], so warp w's valid vector sits at
// bit w*depth. Slot 0 is the head and the vector is packed from the head down
// (the buffer's invariant), so an occupancy of n entries is the low n bits set.
//
// IT IS THE BUFFER'S NEXT-STATE ARRAY, NOT ITS COMMITTED ONE. The eligibility
// it gates is itself computed one cycle ahead, so what is driven during cycle
// N is what the buffer will hold during N+1 -- a driver that wants a warp's
// buffer to hold n entries DURING a cycle presents that value on the cycle
// BEFORE it. A real `instr_buffer` presents its own `valid_d` here, which is
// exactly that.
inline uint32_t occ_of(int warp, int entries, int depth) {
    const uint32_t bits = (1u << entries) - 1u;
    return bits << (warp * depth);
}

// ---- shared driver primitives ----------------------------------------------
// Templated on the Verilated top because the front end is driven from two of
// them -- `fetch_unit` on its own and the composed `frontend_cluster` -- which
// share the clock and the launch pulse but not the rest of their pin set.

// One clock edge: the low half and the rising edge, each settled.
template <typename Dut>
void tick(Dut& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

// `kill_oh_q` is the producer's merge of the two transients that mask a warp
// out of the scan of the cycle they stand on. The unit's contract is that it
// equals their OR, so it is formed here from whatever the two one-hot pins
// currently hold rather than at each driver.
template <typename Dut>
void refresh_kill(Dut& dut) {
    dut.kill_oh_q = static_cast<std::decay_t<decltype(dut.kill_oh_q)>>(dut.rdr_oh_q |
                                                        dut.deact_oh_q);
}

// The branch redirect, in its registered one-hot form.
template <typename Dut>
void drive_redirect(Dut& dut, int warp, uint32_t target) {
    dut.rdr_valid_q = 1;
    dut.rdr_oh_q = static_cast<std::decay_t<decltype(dut.rdr_oh_q)>>(1u << warp);
    dut.rdr_tgt_q = target;
    refresh_kill(dut);
}

template <typename Dut>
void clear_redirect(Dut& dut) {
    dut.rdr_valid_q = 0;
    dut.rdr_oh_q = 0;
    dut.rdr_tgt_q = 0;
    refresh_kill(dut);
}

// The ECALL retirement pulse (spec 6.5), in its registered one-hot form.
template <typename Dut>
void drive_deact(Dut& dut, int warp) {
    dut.deact_oh_q = static_cast<std::decay_t<decltype(dut.deact_oh_q)>>(1u << warp);
    refresh_kill(dut);
}

template <typename Dut>
void clear_deact(Dut& dut) {
    dut.deact_oh_q = 0;
    refresh_kill(dut);
}

// Park every `fetch_unit` control input in its idle state. `occ_d` idles
// all-zero -- every warp's buffer empty next cycle, which is the only state
// that makes an arm's eligibility depend on nothing but what the arm sets.
template <typename Dut>
void idle_fetch_pins(Dut& dut) {
    dut.lch_valid = 0;
    dut.lch_pc = 0;
    dut.lch_warps = 0;
    dut.deact_oh_q = 0;
    dut.rdr_valid_q = 0;
    dut.rdr_oh_q = 0;
    dut.rdr_tgt_q = 0;
    dut.kill_oh_q = 0;
    dut.busy_q = 0;
    dut.dq_oh_d = 0;
    dut.pend_oh_d = 0;
    dut.occ_d = 0;
}

// spec 6.6's power-up for a `fetch_unit` top: the pins idle, the instruction
// memory's read register at `prim_ram_sdp`'s documented power-up value, and
// reset held across two edges.
template <typename Dut>
void reset_fetch_unit(Dut& dut) {
    idle_fetch_pins(dut);
    dut.im_rdata_q = 0;
    dut.rst_n = 0;
    tick(dut);
    tick(dut);
    dut.rst_n = 1;
    dut.eval();
}

// §6.2 step 4's launch pulse: every named warp takes START_PC and its residency
// bit at the pulse's own edge. `step` is the caller's own one-cycle advance, so
// the pulse is presented under whatever per-cycle checks that driver applies.
template <typename Dut, typename Step>
void pulse_launch(Dut& dut, Step step, uint32_t warp_mask, uint32_t start_pc) {
    dut.lch_valid = 1;
    dut.lch_warps = warp_mask;
    dut.lch_pc = start_pc;
    step();
    dut.lch_valid = 0;
    dut.lch_warps = 0;
    dut.eval();
}

}  // namespace fetch_tb
