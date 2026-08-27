// Directed L1 suite for the §4.2 decode stage (rtl/core/decode_unit.sv),
// exercised through its composition with the per-warp instruction buffers
// (rtl/core/decode_cluster.sv, the DUT here -- Verilator takes one top and the
// cluster is the real composition).
//
// EVERY EXPECTATION BELOW IS HAND-DERIVED from spec §2 (the ISA encodings),
// §4.2 (the frontend, its static prediction, its backpressure and its redirect
// rules), §4.4 (the TMMA field mux), §4.5 (the unit-local `op` field maps),
// §4.8.3 (what has no legal decode) and §4.8.4 (decode's absence of a fault
// role), plus the class-flag decode sources named inline in
// rtl/core/issue_pkg.sv. Nothing here is captured from the DUT and nothing is
// read off the simulator's `Decoder`, so an error either of them makes is not
// shared by this file -- which is the whole reason this rung exists beside the
// randomized RTL-vs-sim equivalence gate.
//
// The contract points the arms below exist to pin:
//
//   1. TWO REGISTERED EDGES. A word standing on the fetch register during
//      cycle N is captured by the decode rank at N's edge, is an entry in the
//      buffer at N+1's edge, and is visible on the head face from N+2 --
//      never earlier, and never later. The rank is a PIPELINE stage, not a
//      bubble: consecutive words still enrol one per cycle.
//
//   2. THE DECODE MAP. One arm per instruction in the ISA with every field of
//      the entry asserted, every illegal arm §4.8.3 defines, the §4.4 TMMA
//      field mux (the rd-field register becomes source #2), the immediate
//      forms including their sign boundaries, the ZERO-extended row / base /
//      threshold immediates, and the 5-bit shamt mask.
//
//   3. SOURCE ZEROING. `ib_entry_t` carries no source count and the scoreboard
//      reads `rs1`/`rs2` unconditionally, excluding only x0, so every form
//      whose source-field bit positions are really immediate bits must present
//      x0 there. A decoder that leaked those bits would manufacture a RAW
//      dependency on a register no instruction writes and hold the warp
//      forever. The arms feed exactly those forms with all-ones immediates,
//      which is what makes the check discriminating.
//
//   4. BACKPRESSURE. A decoded entry whose target buffer is full is held in
//      the pending slot; `busy_q` is REGISTERED, so it rises the cycle AFTER
//      the refusal and falls the cycle after the retry succeeds; while it
//      stands, decode consumes no fetch word, so a fetch stage holding its
//      output across the stall neither loses nor duplicates an instruction.
//      The pull and the exported stall are the same bit, which is what makes
//      that unconditional: a stalled cycle is inert with respect to the fetch
//      register no matter what the redirect frees inside it.
//
//   5. REDIRECT, SAME CYCLE. In the cycle `rdr_oh_q` names a warp, that
//      warp's buffer is flushed and BOTH of decode's staged entries of that
//      warp -- the one in the rank and the one in the pending slot -- are
//      dropped, with no effect on any other warp and with no registered slot
//      anywhere inside the cluster. A fetch word doomed in the cycle it
//      stands is masked by its PRODUCER, on `fd_live`, so it never enters the
//      rank at all; the rank's own drop covers every later cycle.
//
//   6. ORDERING. A push and a pop of one warp compose in a single edge, and a
//      flush of that warp beats both.
//
//   7. THE IN-FLIGHT EXPORTS. `dq_oh_q` and `pend_oh_q` name the warps the
//      two staging slots hold and are ALL-ZERO when a slot is empty -- the
//      fetch scan counts them against a warp's remaining room and reads them
//      with no valid companion, so a stale bit is a warp that never becomes
//      eligible again and a missing one is an instruction the scan does not
//      know is coming. The driver mirrors both slots from the INPUTS alone
//      and checks the pair on every cycle of every arm.
#include "catch.hpp"

#include "Vdecode_cluster.h"
#include "issue_tb_common.h"
#include "verilated.h"

#include <cstdint>
#include <map>
#include <vector>

using dispatch_tb::Unit;
using issue_tb::Entry;
using issue_tb::kEntWords;
using issue_tb::kNumWarps;

namespace {

// The §4.2 default per-warp buffer depth, which is decode_cluster's IB_DEPTH.
constexpr int kDepth = 3;

// ---- entry unpack (the inverse of issue_tb::pack_entry) --------------------
// The shared header packs; reading a face back needs the other direction, and
// the field offsets it uses are the header's own.

uint64_t get_bits(const uint32_t* words, int lsb, int width) {
    uint64_t v = 0;
    for (int i = 0; i < width; i++) {
        const int bit = lsb + i;
        if ((words[bit / 32] >> (bit % 32)) & 1u) {
            v |= (uint64_t{1} << i);
        }
    }
    return v;
}

Entry unpack_entry(const uint32_t* words, int warp) {
    const int b = warp * issue_tb::kEntW;
    Entry e;
    e.pc = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBPc, 32));
    e.unit = static_cast<Unit>(get_bits(words, b + issue_tb::kBUnit, 3));
    e.op = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBOp, 10));
    e.has_rd = get_bits(words, b + issue_tb::kBHasRd, 1) != 0;
    e.rd = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBRd, 5));
    e.rs1 = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBRs1, 5));
    e.rs2 = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBRs2, 5));
    e.imm = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBImm, 32));
    e.predicted_taken = get_bits(words, b + issue_tb::kBPredTaken, 1) != 0;
    e.is_barrier = get_bits(words, b + issue_tb::kBIsBarrier, 1) != 0;
    e.is_twait = get_bits(words, b + issue_tb::kBIsTwait, 1) != 0;
    e.is_cpwait = get_bits(words, b + issue_tb::kBIsCpwait, 1) != 0;
    e.is_tmembase = get_bits(words, b + issue_tb::kBIsTmembase, 1) != 0;
    e.is_ebreak = get_bits(words, b + issue_tb::kBIsEbreak, 1) != 0;
    e.is_invalid = get_bits(words, b + issue_tb::kBIsInvalid, 1) != 0;
    e.is_ecall = get_bits(words, b + issue_tb::kBIsEcall, 1) != 0;
    e.shadow_setting = get_bits(words, b + issue_tb::kBShadowSetting, 1) != 0;
    e.is_tensor_writer =
        get_bits(words, b + issue_tb::kBIsTensorWriter, 1) != 0;
    e.is_cpasync = get_bits(words, b + issue_tb::kBIsCpasync, 1) != 0;
    e.is_cpshape = get_bits(words, b + issue_tb::kBIsCpshape, 1) != 0;
    e.is_setrpc = get_bits(words, b + issue_tb::kBIsSetrpc, 1) != 0;
    e.is_tmemrd = get_bits(words, b + issue_tb::kBIsTmemrd, 1) != 0;
    e.is_load = get_bits(words, b + issue_tb::kBIsLoad, 1) != 0;
    e.is_store = get_bits(words, b + issue_tb::kBIsStore, 1) != 0;
    e.is_shared = get_bits(words, b + issue_tb::kBIsShared, 1) != 0;
    return e;
}

// ---- instruction-word builders, straight from the §2.1 formats -------------

uint32_t r_type(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t rd, uint32_t opc) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) |
           opc;
}

uint32_t i_type(uint32_t imm12, uint32_t rs1, uint32_t f3, uint32_t rd,
                uint32_t opc) {
    return ((imm12 & 0xFFFu) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) |
           opc;
}

uint32_t s_type(uint32_t imm12, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t opc) {
    const uint32_t hi = (imm12 >> 5) & 0x7Fu;
    const uint32_t lo = imm12 & 0x1Fu;
    return (hi << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (lo << 7) |
           opc;
}

// `imm13` is the byte offset; bit 0 is not encoded (§2.1).
uint32_t b_type(int32_t imm13, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t opc) {
    const uint32_t u = static_cast<uint32_t>(imm13);
    return (((u >> 12) & 1u) << 31) | (((u >> 5) & 0x3Fu) << 25) |
           (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           (((u >> 1) & 0xFu) << 8) | (((u >> 11) & 1u) << 7) | opc;
}

uint32_t u_type(uint32_t imm_hi20, uint32_t rd, uint32_t opc) {
    return ((imm_hi20 & 0xFFFFFu) << 12) | (rd << 7) | opc;
}

// `imm21` is the byte offset; bit 0 is not encoded (§2.1).
uint32_t j_type(int32_t imm21, uint32_t rd, uint32_t opc) {
    const uint32_t u = static_cast<uint32_t>(imm21);
    return (((u >> 20) & 1u) << 31) | (((u >> 1) & 0x3FFu) << 21) |
           (((u >> 11) & 1u) << 20) | (((u >> 12) & 0xFFu) << 12) | (rd << 7) |
           opc;
}

// ---- the opcodes and unit-local op codes, restated from §2 / §4.5 ----------

enum : uint32_t {
    kOpcLui = 0x37u,
    kOpcAuipc = 0x17u,
    kOpcJal = 0x6Fu,
    kOpcJalr = 0x67u,
    kOpcBranch = 0x63u,
    kOpcLoad = 0x03u,
    kOpcStore = 0x23u,
    kOpcOpImm = 0x13u,
    kOpcOp = 0x33u,
    kOpcFence = 0x0Fu,
    kOpcSystem = 0x73u,
    kOpcTensor = 0x0Bu,   // custom-0
    kOpcSfu = 0x2Bu,      // custom-1
    kOpcShld = 0x5Bu,     // custom-2
    kOpcShst = 0x7Bu      // custom-3
};

// The §4.5 ALU field map: op[9:8] class, op[7] prediction, op[6:4]
// class-dependent, op[3:0] arithmetic function.
constexpr uint32_t kClsArith = 0u << 8;
constexpr uint32_t kClsBranch = 1u << 8;
constexpr uint32_t kClsJump = 2u << 8;
constexpr uint32_t kClsSpecial = 3u << 8;
constexpr uint32_t kPredTaken = 1u << 7;
constexpr uint32_t kSrc2Imm = 1u << 4;    // arithmetic: second source is imm
constexpr uint32_t kIsJalr = 1u << 4;     // jump: the indirect form
constexpr uint32_t kSpTmemrd = 0u << 4;
constexpr uint32_t kSpJoin = 1u << 4;
constexpr uint32_t kSpCsr = 2u << 4;

// §4.5 arithmetic function codes.
enum : uint32_t {
    kFnAdd = 0,
    kFnSub = 1,
    kFnXor = 2,
    kFnOr = 3,
    kFnAnd = 4,
    kFnSll = 5,
    kFnSrl = 6,
    kFnSra = 7,
    kFnSlt = 8,
    kFnSltu = 9,
    kFnLui = 10,
    kFnAuipc = 11
};

// §4.5 SYSTEM class codes.
enum : uint32_t {
    kSysBarrier = 0,
    kSysTwait = 1,
    kSysCpwait = 2,
    kSysTmembase = 3,
    kSysEcall = 4,
    kSysEbreak = 5,
    kSysInvalid = 6
};

// §4.5 TENSOR op forms, and the LD/ST slice positions.
constexpr uint32_t kTnTmma = 0u;
constexpr uint32_t kTnTmemld = 1u;
constexpr uint32_t kTnTmemz = 2u;
constexpr uint32_t kTnHi = 1u << 2;
constexpr uint32_t kLsUnsigned = 1u << 2;
constexpr uint32_t kLsStore = 1u << 3;
constexpr uint32_t kLsShared = 1u << 4;

constexpr uint32_t kPc = 0x8000'1234u;

// ---- expected-entry builders ----------------------------------------------

Entry expect_base() {
    Entry e;
    e.pc = kPc;
    return e;
}

// The §4.8.3 no-legal-decode entry: UNIT_SYSTEM with the INVALID class code,
// no destination, x0 sources, a zero immediate and no other flag. `rd` still
// carries the encoded field, which is inert with has_rd clear.
Entry expect_invalid(uint32_t instr) {
    Entry e = expect_base();
    e.unit = Unit::kSystem;
    e.op = kSysInvalid;
    e.rd = (instr >> 7) & 0x1Fu;
    e.is_invalid = true;
    return e;
}

// ---- the DUT harness -------------------------------------------------------

class Model {
public:
    Vdecode_cluster dut;

    Model() { reset(); }

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }

    // Holds rst_n low for two ticks (the standing reset-hold convention), then
    // settles with rst_n high before any cycle has been presented.
    void reset() {
        idle_inputs();
        dut.rst_n = 0;
        tick();
        tick();
        dut.rst_n = 1;
        dut.eval();
        rank_valid_ = false;
        rank_warp_ = 0;
        pend_valid_ = false;
        pend_warp_ = 0;
    }

    void idle_inputs() {
        dut.fd_valid_q = 0;
        dut.fd_live = 0;
        dut.fd_oh_q = 0;
        dut.fd_warp_q = 0;
        dut.fd_pc_q = 0;
        dut.fd_instr_q = 0;
        dut.hd_pop = 0;
        dut.rdr_oh_q = 0;
        // The §8 scoreboard ports the pending bits are read and maintained
        // from. The plane PERSISTS across cycles -- it is a register in the
        // machine, not a per-cycle stimulus -- while the two narrow write
        // ports are one-cycle pulses and idle here. Every arm but the pending
        // -bit one leaves the plane at zero.
        for (int w = 0; w < kNumWarps; w++) dut.pending_q[w] = plane[w];
        dut.cmt_valid_q = 0;
        dut.cmt_warp_q = 0;
        dut.cmt_dest_q = 0;
        dut.set_prev_valid_q = 0;
        dut.set_prev_warp_q = 0;
        dut.set_prev_reg_q = 0;
    }

    // The committed §8 plane, one word per warp. Writing it takes effect
    // immediately, which is what a register presenting its Q does.
    uint32_t plane[kNumWarps] = {};

    void set_plane(int warp, uint32_t word) {
        plane[warp] = word;
        dut.pending_q[warp] = word;
        dut.eval();
    }

    // The scoreboard's clear port (this cycle's) and its set port delayed one
    // cycle, exactly as `scoreboard` and `warp_scheduler` present them.
    void set_clear(int warp, int reg) {
        dut.cmt_valid_q = 1;
        dut.cmt_warp_q = warp;
        dut.cmt_dest_q = reg;
        dut.eval();
    }

    void set_set_prev(int warp, int reg) {
        dut.set_prev_valid_q = 1;
        dut.set_prev_warp_q = warp;
        dut.set_prev_reg_q = reg;
        dut.eval();
    }

    // The three bits riding beside a head entry, in issue_pkg's IB_PEND_*
    // order: bit 0 = rs1, bit 1 = rs2, bit 2 = rd.
    uint32_t head0_pend(int warp) const {
        return (dut.hd0_pend_q >> (warp * 3)) & 7u;
    }
    uint32_t head1_pend(int warp) const {
        return (dut.hd1_pend_q >> (warp * 3)) & 7u;
    }

    // The in-flight mirror's own state (contract point 7).
    bool rank_valid_ = false;
    uint32_t rank_warp_ = 0;
    bool pend_valid_ = false;
    uint32_t pend_warp_ = 0;

    // `live` is the producer's own doom mask: a fetch stage clears it for a
    // word the redirect has invalidated, which is what keeps such a word out
    // of the rank (contract point 5).
    void present(uint32_t instr, uint32_t pc, int warp, bool live = true) {
        dut.fd_valid_q = 1;
        dut.fd_live = live ? 1 : 0;
        dut.fd_oh_q = static_cast<uint8_t>(1u << warp);
        dut.fd_warp_q = warp;
        dut.fd_pc_q = pc;
        dut.fd_instr_q = instr;
        dut.eval();
    }

    void set_pop(int warp) {
        dut.hd_pop = static_cast<uint8_t>(1u << warp);
        dut.eval();
    }

    void set_redirect(int warp) {
        dut.rdr_oh_q = static_cast<uint8_t>(1u << warp);
        dut.eval();
    }

    // Closes the cycle whose inputs are already standing: checks the in-flight
    // exports against the mirror, takes the edge, then idles the inputs and
    // settles so the next cycle starts clean.
    void step() {
        dut.eval();
        check_inflight();
        advance_inflight();
        tick();
        idle_inputs();
        dut.eval();
    }

    // ---- the in-flight mirror (contract point 7) --------------------------
    // §4.2's flow, restated from the inputs this face already carries: the
    // rank takes a live word on any cycle `busy_q` is clear and freezes on
    // any cycle it stands; a rank entry whose warp the redirect names is
    // dropped; a rank entry the buffer refuses moves to the pending slot,
    // which holds it while the refusal persists. Nothing here reads the DUT's
    // state -- only its inputs and its own `busy_q` / `ib_full_q` faces.
    void check_inflight() const {
        const uint32_t want_dq = rank_valid_ ? (1u << rank_warp_) : 0u;
        const uint32_t want_pd = pend_valid_ ? (1u << pend_warp_) : 0u;
        INFO("dq_oh_q / pend_oh_q");
        CHECK(uint32_t(dut.dq_oh_q) == want_dq);
        CHECK(uint32_t(dut.pend_oh_q) == want_pd);
        // `busy_q` IS the pending slot's valid bit, so the export and the
        // stall bit cannot disagree about whether the slot is occupied.
        CHECK((dut.pend_oh_q != 0) == (dut.busy_q != 0));
    }

    void advance_inflight() {
        const bool busy = dut.busy_q != 0;
        const bool take = dut.fd_valid_q != 0 && dut.fd_live != 0 && !busy;
        const bool rank_live =
            rank_valid_ && ((dut.rdr_oh_q >> rank_warp_) & 1u) == 0u;
        const bool pend_live =
            pend_valid_ && ((dut.rdr_oh_q >> pend_warp_) & 1u) == 0u;
        const bool rank_full =
            rank_live && ((dut.ib_full_q >> rank_warp_) & 1u) != 0u;
        const bool pend_full =
            pend_live && ((dut.ib_full_q >> pend_warp_) & 1u) != 0u;
        const bool pend_load = rank_live && !busy && rank_full;

        const bool next_pend = (pend_live && pend_full) || pend_load;
        const uint32_t next_pend_warp = pend_load ? rank_warp_ : pend_warp_;
        pend_valid_ = next_pend;
        pend_warp_ = next_pend_warp;

        rank_warp_ = take ? uint32_t(dut.fd_warp_q) : rank_warp_;
        rank_valid_ = busy ? rank_live : take;
    }

    // One idle cycle with nothing on the fetch register.
    void idle(int cycles = 1) {
        for (int i = 0; i < cycles; i++) {
            idle_inputs();
            step();
        }
    }

    Entry head0(int warp) {
        uint32_t w[kEntWords];
        for (int i = 0; i < kEntWords; i++) w[i] = dut.hd0_entry_q[i];
        return unpack_entry(w, warp);
    }

    Entry head1(int warp) {
        uint32_t w[kEntWords];
        for (int i = 0; i < kEntWords; i++) w[i] = dut.hd1_entry_q[i];
        return unpack_entry(w, warp);
    }

    bool head0_valid(int warp) const {
        return ((dut.hd0_valid_q >> warp) & 1u) != 0u;
    }
    bool head1_valid(int warp) const {
        return ((dut.hd1_valid_q >> warp) & 1u) != 0u;
    }
    bool full(int warp) const {
        return ((dut.ib_full_q >> warp) & 1u) != 0u;
    }
    bool busy() const { return dut.busy_q != 0; }

    // How many entries a warp holds, read off the committed face. The packed
    // invariant makes the three valids contiguous from the head, so hd0, hd1
    // and full name occupancies 1, 2 and DEPTH.
    int occupancy(int warp) const {
        if (!head0_valid(warp)) return 0;
        if (!head1_valid(warp)) return 1;
        return full(warp) ? kDepth : 2;
    }

    // Presents one instruction on the fetch register for one cycle and lets
    // the two edges enrol it. The head face is checked before BOTH, which is
    // contract point 1: a combinational path from the fetch register to the
    // face would fail on the first, and a rank that leaked its input forward
    // would fail on the second.
    void feed(uint32_t instr, uint32_t pc, int warp) {
        const bool was_valid = head0_valid(warp);
        present(instr, pc, warp);
        CHECK(head0_valid(warp) == was_valid);
        step();
        CHECK(head0_valid(warp) == was_valid);
        step();
    }
};

// Field-by-field comparison, so a failure names the field rather than the
// 110-bit blob.
void expect_entry(const char* what, const Entry& got, const Entry& want) {
    INFO(what);
    CHECK(got.pc == want.pc);
    CHECK(static_cast<uint32_t>(got.unit) == static_cast<uint32_t>(want.unit));
    CHECK(got.op == want.op);
    CHECK(got.has_rd == want.has_rd);
    CHECK(got.rd == want.rd);
    CHECK(got.rs1 == want.rs1);
    CHECK(got.rs2 == want.rs2);
    CHECK(got.imm == want.imm);
    CHECK(got.predicted_taken == want.predicted_taken);
    CHECK(got.is_barrier == want.is_barrier);
    CHECK(got.is_twait == want.is_twait);
    CHECK(got.is_cpwait == want.is_cpwait);
    CHECK(got.is_tmembase == want.is_tmembase);
    CHECK(got.is_ebreak == want.is_ebreak);
    CHECK(got.is_invalid == want.is_invalid);
    CHECK(got.is_ecall == want.is_ecall);
    CHECK(got.shadow_setting == want.shadow_setting);
    CHECK(got.is_tensor_writer == want.is_tensor_writer);
    CHECK(got.is_cpasync == want.is_cpasync);
    CHECK(got.is_cpshape == want.is_cpshape);
    CHECK(got.is_setrpc == want.is_setrpc);
    CHECK(got.is_tmemrd == want.is_tmemrd);
    CHECK(got.is_load == want.is_load);
    CHECK(got.is_store == want.is_store);
    CHECK(got.is_shared == want.is_shared);
}

// Decodes one word in isolation on warp 0 and returns the entry the buffer
// head presents. The DUT is reset first so the head is unambiguous.
Entry decode_one(Model& m, uint32_t instr) {
    m.reset();
    m.feed(instr, kPc, 0);
    REQUIRE(m.head0_valid(0));
    return m.head0(0);
}

void check_decode(Model& m, const char* what, uint32_t instr,
                  const Entry& want) {
    expect_entry(what, decode_one(m, instr), want);
}

void check_invalid(Model& m, const char* what, uint32_t instr) {
    expect_entry(what, decode_one(m, instr), expect_invalid(instr));
}

// The legality half alone, for the systematic encoding-space sweeps.
void check_legality(Model& m, const char* what, uint32_t instr,
                    bool want_legal) {
    const Entry e = decode_one(m, instr);
    INFO(what);
    INFO("instr = 0x" << std::hex << instr);
    CHECK(e.is_invalid == !want_legal);
}

}  // namespace

// ============================================================================
// The decode map: one arm per instruction in the ISA (§2, §4.5)
// ============================================================================

TEST_CASE("decode: every RV32I R-type integer op", "[decode]") {
    Model m;

    // funct3 -> (funct7, expected function code). The two funct7 = 0x20
    // alternates are the only encodings that are not funct7 = 0x00.
    struct Case {
        const char* what;
        uint32_t f7;
        uint32_t f3;
        uint32_t fn;
    };
    const std::vector<Case> cases = {
        {"ADD", 0x00, 0, kFnAdd},   {"SUB", 0x20, 0, kFnSub},
        {"SLL", 0x00, 1, kFnSll},   {"SLT", 0x00, 2, kFnSlt},
        {"SLTU", 0x00, 3, kFnSltu}, {"XOR", 0x00, 4, kFnXor},
        {"SRL", 0x00, 5, kFnSrl},   {"SRA", 0x20, 5, kFnSra},
        {"OR", 0x00, 6, kFnOr},     {"AND", 0x00, 7, kFnAnd},
    };

    for (const Case& c : cases) {
        const uint32_t instr = r_type(c.f7, 9, 8, c.f3, 5, kOpcOp);
        Entry w = expect_base();
        w.op = kClsArith | c.fn;   // op[4] = 0: the second source is rs2
        w.has_rd = true;
        w.rd = 5;
        w.rs1 = 8;
        w.rs2 = 9;
        check_decode(m, c.what, instr, w);
    }
}

TEST_CASE("decode: every RV32M product and division", "[decode]") {
    Model m;

    // funct7 = 0x01 with funct3[2] = 0 is the MULTIPLY set and funct3[2] = 1
    // the DIVIDE set; funct3[1:0] IS each unit's variant field (§4.5).
    struct Case {
        const char* what;
        uint32_t f3;
        Unit unit;
        uint32_t op;
    };
    const std::vector<Case> cases = {
        {"MUL", 0, Unit::kMultiply, 0},    {"MULH", 1, Unit::kMultiply, 1},
        {"MULHSU", 2, Unit::kMultiply, 2}, {"MULHU", 3, Unit::kMultiply, 3},
        {"DIV", 4, Unit::kDivide, 0},      {"DIVU", 5, Unit::kDivide, 1},
        {"REM", 6, Unit::kDivide, 2},      {"REMU", 7, Unit::kDivide, 3},
    };

    for (const Case& c : cases) {
        const uint32_t instr = r_type(0x01, 9, 8, c.f3, 5, kOpcOp);
        Entry w = expect_base();
        w.unit = c.unit;
        w.op = c.op;
        w.has_rd = true;
        w.rd = 5;
        w.rs1 = 8;
        w.rs2 = 9;
        check_decode(m, c.what, instr, w);
    }
}

TEST_CASE("decode: every RV32I I-type integer op", "[decode]") {
    Model m;

    // The six non-shift forms carry the sign-extended 12-bit immediate.
    struct Case {
        const char* what;
        uint32_t f3;
        uint32_t fn;
    };
    const std::vector<Case> cases = {
        {"ADDI", 0, kFnAdd},  {"SLTI", 2, kFnSlt}, {"SLTIU", 3, kFnSltu},
        {"XORI", 4, kFnXor},  {"ORI", 6, kFnOr},   {"ANDI", 7, kFnAnd},
    };
    for (const Case& c : cases) {
        const uint32_t instr = i_type(0xFFBu, 3, c.f3, 7, kOpcOpImm);
        Entry w = expect_base();
        w.op = kClsArith | kSrc2Imm | c.fn;
        w.has_rd = true;
        w.rd = 7;
        w.rs1 = 3;
        w.imm = 0xFFFF'FFFBu;
        check_decode(m, c.what, instr, w);
    }

    // The three shift-immediate forms carry a 5-bit shamt instead.
    {
        const uint32_t instr = i_type(27u, 8, 1, 9, kOpcOpImm);
        Entry w = expect_base();
        w.op = kClsArith | kSrc2Imm | kFnSll;
        w.has_rd = true;
        w.rd = 9;
        w.rs1 = 8;
        w.imm = 27u;
        check_decode(m, "SLLI", instr, w);
    }
    {
        const uint32_t instr = i_type(31u, 8, 5, 9, kOpcOpImm);
        Entry w = expect_base();
        w.op = kClsArith | kSrc2Imm | kFnSrl;
        w.has_rd = true;
        w.rd = 9;
        w.rs1 = 8;
        w.imm = 31u;
        check_decode(m, "SRLI", instr, w);
    }
    {
        const uint32_t instr = i_type((0x20u << 5) | 3u, 8, 5, 9, kOpcOpImm);
        Entry w = expect_base();
        w.op = kClsArith | kSrc2Imm | kFnSra;
        w.has_rd = true;
        w.rd = 9;
        w.rs1 = 8;
        w.imm = 3u;
        check_decode(m, "SRAI", instr, w);
    }
}

TEST_CASE("decode: the two U-type producers", "[decode]") {
    Model m;

    // Neither reads a register: the rs1/rs2 bit positions are immediate bits,
    // and the ALU's LUI/AUIPC functions select the pass paths outright.
    {
        const uint32_t instr = u_type(0xABCDEu, 9, kOpcLui);
        Entry w = expect_base();
        w.op = kClsArith | kSrc2Imm | kFnLui;
        w.has_rd = true;
        w.rd = 9;
        w.imm = 0xABCD'E000u;
        check_decode(m, "LUI", instr, w);
    }
    {
        const uint32_t instr = u_type(0x12345u, 10, kOpcAuipc);
        Entry w = expect_base();
        w.op = kClsArith | kSrc2Imm | kFnAuipc;
        w.has_rd = true;
        w.rd = 10;
        w.imm = 0x1234'5000u;
        check_decode(m, "AUIPC", instr, w);
    }
}

TEST_CASE("decode: both jumps and every branch condition", "[decode]") {
    Model m;

    {
        // JAL x1, +0x800 -- predicted TAKEN unconditionally, shadow-setting.
        const uint32_t instr = j_type(0x800, 1, kOpcJal);
        Entry w = expect_base();
        w.op = kClsJump | kPredTaken;
        w.has_rd = true;
        w.rd = 1;
        w.imm = 0x800u;
        w.predicted_taken = true;
        w.shadow_setting = true;
        check_decode(m, "JAL forward", instr, w);
    }
    {
        // JAL x0, -0x1000 -- a backward JAL is still simply taken, and the
        // J-immediate is sign-extended.
        const uint32_t instr = j_type(-0x1000, 0, kOpcJal);
        Entry w = expect_base();
        w.op = kClsJump | kPredTaken;
        w.has_rd = true;   // type-derived: an x0 destination is §4.7's business
        w.rd = 0;
        w.imm = 0xFFFF'F000u;
        w.predicted_taken = true;
        w.shadow_setting = true;
        check_decode(m, "JAL backward", instr, w);
    }
    {
        // JALR x1, 8(x2) -- predicted FALL-THROUGH (the register-indirect
        // target is unknown at fetch), shadow-setting, one source.
        const uint32_t instr = i_type(8u, 2, 0, 1, kOpcJalr);
        Entry w = expect_base();
        w.op = kClsJump | kIsJalr;
        w.has_rd = true;
        w.rd = 1;
        w.rs1 = 2;
        w.imm = 8u;
        w.shadow_setting = true;
        check_decode(m, "JALR", instr, w);
    }

    // The six conditions ride op[6:4] in RV32I funct3 encoding, each tested
    // once backward (predicted taken) and once forward (predicted not taken).
    struct Cond {
        const char* what;
        uint32_t f3;
    };
    const std::vector<Cond> conds = {{"BEQ", 0},  {"BNE", 1},  {"BLT", 4},
                                     {"BGE", 5},  {"BLTU", 6}, {"BGEU", 7}};
    for (const Cond& c : conds) {
        {
            const uint32_t instr = b_type(-8, 4, 3, c.f3, kOpcBranch);
            Entry w = expect_base();
            w.op = kClsBranch | kPredTaken | (c.f3 << 4);
            w.rd = (instr >> 7) & 0x1Fu;   // B-type: rd bits are immediate bits
            w.rs1 = 3;
            w.rs2 = 4;
            w.imm = 0xFFFF'FFF8u;
            w.predicted_taken = true;
            w.shadow_setting = true;
            check_decode(m, c.what, instr, w);
        }
        {
            const uint32_t instr = b_type(16, 4, 3, c.f3, kOpcBranch);
            Entry w = expect_base();
            w.op = kClsBranch | (c.f3 << 4);
            w.rd = (instr >> 7) & 0x1Fu;
            w.rs1 = 3;
            w.rs2 = 4;
            w.imm = 16u;
            w.shadow_setting = true;
            check_decode(m, c.what, instr, w);
        }
    }
}

TEST_CASE("decode: every load and store width", "[decode]") {
    Model m;

    // op[2:0] is funct3 verbatim for all four global forms (§4.5), so the size
    // and the unsigned bit are wires; a decoder that dropped funct3[2] would
    // turn every LBU into an LB and sign-extend data that must not be.
    struct Load {
        const char* what;
        uint32_t f3;
    };
    const std::vector<Load> loads = {
        {"LB", 0}, {"LH", 1}, {"LW", 2}, {"LBU", 4}, {"LHU", 5}};
    for (const Load& l : loads) {
        const uint32_t instr = i_type(12u, 6, l.f3, 5, kOpcLoad);
        Entry w = expect_base();
        w.unit = Unit::kLdst;
        w.op = l.f3;
        w.has_rd = true;
        w.rd = 5;
        w.rs1 = 6;
        w.imm = 12u;
        w.is_load = true;
        check_decode(m, l.what, instr, w);
        // The size and signedness slices the LD/ST cluster reads.
        const Entry e = decode_one(m, instr);
        INFO(l.what);
        CHECK((e.op & 3u) == (l.f3 & 3u));
        CHECK(((e.op & kLsUnsigned) != 0) == ((l.f3 & 4u) != 0));
    }

    struct Store {
        const char* what;
        uint32_t f3;
    };
    const std::vector<Store> stores = {{"SB", 0}, {"SH", 1}, {"SW", 2}};
    for (const Store& s : stores) {
        const uint32_t instr = s_type(0xFFCu, 7, 8, s.f3, kOpcStore);
        Entry w = expect_base();
        w.unit = Unit::kLdst;
        w.op = kLsStore | s.f3;
        w.rd = (instr >> 7) & 0x1Fu;   // S-type: rd bits are immediate bits
        w.rs1 = 8;
        w.rs2 = 7;
        w.imm = 0xFFFF'FFFCu;
        w.is_store = true;
        check_decode(m, s.what, instr, w);
        // A store never sign- or zero-extends its data, so the unsigned bit is
        // zero on every store form (§4.5).
        CHECK((decode_one(m, instr).op & kLsUnsigned) == 0u);
    }

    {
        // SHLD x5, 16(x6) -- custom-2 funct3 = 0x2 lands on word/unsigned-0
        // through the same wire as a global LW, with the shared bit set.
        const uint32_t instr = i_type(16u, 6, 2, 5, kOpcShld);
        Entry w = expect_base();
        w.unit = Unit::kLdst;
        w.op = kLsShared | 2u;
        w.has_rd = true;
        w.rd = 5;
        w.rs1 = 6;
        w.imm = 16u;
        w.is_load = true;
        w.is_shared = true;
        check_decode(m, "SHLD", instr, w);
    }
    {
        // SHST x9, 8(x8) -- custom-3, the S-type scratchpad store.
        const uint32_t instr = s_type(8u, 9, 8, 2, kOpcShst);
        Entry w = expect_base();
        w.unit = Unit::kLdst;
        w.op = kLsShared | kLsStore | 2u;
        w.rd = (instr >> 7) & 0x1Fu;
        w.rs1 = 8;
        w.rs2 = 9;
        w.imm = 8u;
        w.is_store = true;
        w.is_shared = true;
        check_decode(m, "SHST", instr, w);
    }
}

TEST_CASE("decode: FENCE, ECALL, EBREAK and the identity CSRs", "[decode]") {
    Model m;

    {
        // FENCE -- an ALU arithmetic ADD with no destination: an issue slot
        // that does nothing (§2.1, §4.5). Its pred/succ fields are not sources.
        const uint32_t instr = i_type(0x0FFu, 0, 0, 0, kOpcFence);
        Entry w = expect_base();
        w.op = kClsArith | kFnAdd;
        check_decode(m, "FENCE", instr, w);
    }
    {
        // ECALL -- SYSTEM with imm12 = 0. The one SYSTEM member that reaches a
        // unit face, which is why it is the unit test opcol performs (§6.5).
        const uint32_t instr = i_type(0u, 0, 0, 0, kOpcSystem);
        Entry w = expect_base();
        w.unit = Unit::kSystem;
        w.op = kSysEcall;
        w.is_ecall = true;
        check_decode(m, "ECALL", instr, w);
    }
    {
        // EBREAK -- SYSTEM with imm12 = 1. Decode has NO fault role: it is
        // enrolled like any instruction and panics at issue (§4.2, §4.8.4).
        const uint32_t instr = i_type(1u, 0, 0, 0, kOpcSystem);
        Entry w = expect_base();
        w.unit = Unit::kSystem;
        w.op = kSysEbreak;
        w.is_ebreak = true;
        check_decode(m, "EBREAK", instr, w);
    }

    // The three §6.4 identity CSRs, read as CSRRS rd, csr, x0. The id is the
    // address's low two bits and the read produces a CONSTANT vector, so the
    // op takes a writeback slot and no GPRF source (§4.5).
    struct Csr {
        const char* what;
        uint32_t addr;
        uint32_t id;
    };
    const std::vector<Csr> csrs = {
        {"CSRRS warp_id", 0xC00u, 0}, {"CSRRS lane_id", 0xC01u, 1},
        {"CSRRS num_warps", 0xC02u, 2}};
    for (const Csr& c : csrs) {
        const uint32_t instr = i_type(c.addr, 0, 2, 5, kOpcSystem);
        Entry w = expect_base();
        w.op = kClsSpecial | kSpCsr | c.id;
        w.has_rd = true;
        w.rd = 5;
        check_decode(m, c.what, instr, w);
    }
}

TEST_CASE("decode: the custom-0 tensor, wait and divergence ops", "[decode]") {
    Model m;

    {
        // TMMA.LO x9, x3, 0x123 -- the §4.4 field mux: the rd FIELD becomes
        // source #2 (the weight scratchpad base) and there is no destination.
        const uint32_t instr = i_type(0x123u, 3, 0, 9, kOpcTensor);
        Entry w = expect_base();
        w.unit = Unit::kTensor;
        w.op = kTnTmma;
        w.rd = 9;
        w.rs1 = 3;
        w.rs2 = 9;   // the field mux
        w.imm = 0x123u;
        w.is_tensor_writer = true;
        check_decode(m, "TMMA.LO", instr, w);
    }
    {
        // TMMA.HI x31, x1, 0xFFF -- the high column half, and a row immediate
        // with its top bit set stays ZERO-extended.
        const uint32_t instr = i_type(0xFFFu, 1, 1, 31, kOpcTensor);
        Entry w = expect_base();
        w.unit = Unit::kTensor;
        w.op = kTnHi | kTnTmma;
        w.rd = 31;
        w.rs1 = 1;
        w.rs2 = 31;
        w.imm = 0xFFFu;
        w.is_tensor_writer = true;
        check_decode(m, "TMMA.HI", instr, w);
    }
    {
        // TMEMRD x11, 0x0FF -- an ALU-path op with a destination and no GPRF
        // source; the row rides the immediate zero-extended.
        const uint32_t instr = i_type(0x0FFu, 0x1F, 2, 11, kOpcTensor);
        Entry w = expect_base();
        w.op = kClsSpecial | kSpTmemrd;
        w.has_rd = true;
        w.rd = 11;
        w.imm = 0x0FFu;
        w.is_tmemrd = true;
        check_decode(m, "TMEMRD", instr, w);
    }
    {
        // TMEMZ 0x7FF -- no operands, no destination, rides the orchestrator.
        const uint32_t instr = i_type(0x7FFu, 0x1F, 3, 0x1F, kOpcTensor);
        Entry w = expect_base();
        w.unit = Unit::kTensor;
        w.op = kTnTmemz;
        w.rd = 0x1F;
        w.imm = 0x7FFu;
        w.is_tensor_writer = true;
        check_decode(m, "TMEMZ", instr, w);
    }
    {
        // TWAIT 0x800 -- an UNSIGNED threshold: a decoder that sign-extended
        // it would compare an 8-bit counter against a huge unsigned value (or
        // a negative one) and either release immediately or never.
        const uint32_t instr = i_type(0x800u, 0x1F, 4, 0x1F, kOpcTensor);
        Entry w = expect_base();
        w.unit = Unit::kSystem;
        w.op = kSysTwait;
        w.rd = 0x1F;
        w.imm = 0x800u;
        w.is_twait = true;
        check_decode(m, "TWAIT zero-extended threshold", instr, w);
    }
    {
        // SETRPC -0x20 -- a plain ALU op carrying the B-immediate. It arms the
        // reconvergence PC and is explicitly NOT shadow-setting (§2.6, §4.2).
        // `is_setrpc` is the flag that identifies it: the op it dispatches
        // under is an arithmetic ADD with no rd, indistinguishable from FENCE
        // and CPSHAPE, so an entry that decoded the arm away would leave the
        // reconvergence unit unable to tell them apart (§4.5).
        const uint32_t instr = b_type(-0x20, 0, 0, 5, kOpcTensor);
        Entry w = expect_base();
        w.op = kClsArith | kFnAdd;
        w.rd = (instr >> 7) & 0x1Fu;
        w.imm = 0xFFFF'FFE0u;
        w.is_setrpc = true;
        check_decode(m, "SETRPC", instr, w);
    }
    {
        // JOIN -- SPECIAL sub-op 001, shadow-setting (it may redirect on
        // JOIN_SWITCH) with a fall-through prediction.
        const uint32_t instr = i_type(0u, 0, 6, 0, kOpcTensor);
        Entry w = expect_base();
        w.op = kClsSpecial | kSpJoin;
        w.shadow_setting = true;
        check_decode(m, "JOIN", instr, w);
    }
}

TEST_CASE("decode: the custom-1 SFU pair", "[decode]") {
    Model m;

    {
        // TLOOKUP x5, -1(x6) -- the raw table read takes a SIGN-extended
        // immediate and carries no function id (§2.3).
        const uint32_t instr = i_type(0xFFFu, 6, 0, 5, kOpcSfu);
        Entry w = expect_base();
        w.unit = Unit::kSfu;
        w.op = 0u;
        w.has_rd = true;
        w.rd = 5;
        w.rs1 = 6;
        w.imm = 0xFFFF'FFFFu;
        check_decode(m, "TLOOKUP", instr, w);
    }
    // Every legal function id: op[4:1] is imm12[3:0] and op[0] is the variant.
    for (uint32_t fid = 0; fid < 16; fid++) {
        const uint32_t instr = i_type(fid, 8, 1, 7, kOpcSfu);
        Entry w = expect_base();
        w.unit = Unit::kSfu;
        w.op = (fid << 1) | 1u;
        w.has_rd = true;
        w.rd = 7;
        w.rs1 = 8;
        w.imm = fid;
        check_decode(m, "SFU function id", instr, w);
    }
}

TEST_CASE("decode: the custom-2 control and copy-engine ops", "[decode]") {
    Model m;

    {
        // BARRIER -- issue-consumed, no operands (§2.5).
        const uint32_t instr = i_type(0u, 0, 0, 0, kOpcShld);
        Entry w = expect_base();
        w.unit = Unit::kSystem;
        w.op = kSysBarrier;
        w.is_barrier = true;
        check_decode(m, "BARRIER", instr, w);
    }
    {
        // TMEMBASE 0xABC -- immediate-only; rs1/rd are ignored, and the base
        // is a raw 12-bit value that is never sign-extended (§2.2).
        const uint32_t instr = i_type(0xABCu, 0x1F, 1, 0x1F, kOpcShld);
        Entry w = expect_base();
        w.unit = Unit::kSystem;
        w.op = kSysTmembase;
        w.rd = 0x1F;
        w.imm = 0xABCu;
        w.is_tmembase = true;
        check_decode(m, "TMEMBASE", instr, w);
    }
    {
        // TMEMLD x7, 0x055 -- rs1 ALONE is the SMEM base; the immediate is
        // entirely the TMEM row, so it is zero-extended and not added.
        const uint32_t instr = i_type(0x055u, 7, 3, 0x1F, kOpcShld);
        Entry w = expect_base();
        w.unit = Unit::kTensor;
        w.op = kTnTmemld;
        w.rd = 0x1F;
        w.rs1 = 7;
        w.imm = 0x055u;
        w.is_tensor_writer = true;
        check_decode(m, "TMEMLD", instr, w);
    }
    {
        // CPASYNC x10, x11 -- S-type, two sources, off-arbiter (§2.7.2).
        const uint32_t instr = s_type(0u, 11, 10, 4, kOpcShld);
        Entry w = expect_base();
        w.unit = Unit::kCopy;
        w.op = 0u;
        w.rs1 = 10;
        w.rs2 = 11;
        w.is_cpasync = true;
        check_decode(m, "CPASYNC", instr, w);
    }
    {
        // CPSHAPE x12, x13 -- runs on the ALU with no writeback (§2.7.1).
        const uint32_t instr = s_type(0u, 13, 12, 5, kOpcShld);
        Entry w = expect_base();
        w.op = kClsArith | kFnAdd;
        w.rs1 = 12;
        w.rs2 = 13;
        w.is_cpshape = true;
        check_decode(m, "CPSHAPE", instr, w);
    }
    {
        // CPWAIT 0xFFF -- the exact peer of TWAIT on the outstanding-copy
        // counter, likewise an unsigned threshold (§2.7.3).
        const uint32_t instr = i_type(0xFFFu, 0x1F, 6, 0x1F, kOpcShld);
        Entry w = expect_base();
        w.unit = Unit::kSystem;
        w.op = kSysCpwait;
        w.rd = 0x1F;
        w.imm = 0xFFFu;
        w.is_cpwait = true;
        check_decode(m, "CPWAIT zero-extended threshold", instr, w);
    }

    // The two S-type copy ops carry a RESERVED S-immediate the hardware
    // ignores (§2.7) -- unlike the SFU instruction's reserved immediate bits,
    // a nonzero value here is legal and decodes identically.
    {
        const uint32_t clean = s_type(0u, 11, 10, 4, kOpcShld);
        const uint32_t dirty = s_type(0xFFFu, 11, 10, 4, kOpcShld);
        const Entry a = decode_one(m, clean);
        const Entry b = decode_one(m, dirty);
        INFO("CPASYNC reserved S-immediate");
        CHECK(b.is_invalid == false);
        CHECK(b.imm == a.imm);
        CHECK(b.op == a.op);
    }
    {
        const uint32_t clean = s_type(0u, 13, 12, 5, kOpcShld);
        const uint32_t dirty = s_type(0xFFFu, 13, 12, 5, kOpcShld);
        const Entry a = decode_one(m, clean);
        const Entry b = decode_one(m, dirty);
        INFO("CPSHAPE reserved S-immediate");
        CHECK(b.is_invalid == false);
        CHECK(b.imm == a.imm);
        CHECK(b.op == a.op);
    }
}

// ============================================================================
// Immediates (§2.1, §2.2, §2.3, §2.5, §2.7.3)
// ============================================================================

TEST_CASE("decode: the signed immediate forms extend at every boundary",
          "[decode]") {
    Model m;

    // I-type, on ADDI. The boundary is imm12[11]: 0x7FF is the largest
    // positive value and 0x800 the most negative one.
    struct Imm12 {
        uint32_t field;
        uint32_t want;
    };
    const std::vector<Imm12> i_cases = {
        {0x000u, 0x0000'0000u}, {0x001u, 0x0000'0001u},
        {0x7FFu, 0x0000'07FFu}, {0x800u, 0xFFFF'F800u},
        {0x801u, 0xFFFF'F801u}, {0xFFFu, 0xFFFF'FFFFu}};
    for (const Imm12& c : i_cases) {
        const Entry e = decode_one(m, i_type(c.field, 3, 0, 7, kOpcOpImm));
        INFO("ADDI imm12 = 0x" << std::hex << c.field);
        CHECK(e.imm == c.want);
    }
    // The same field, same boundary, through the LOAD path.
    for (const Imm12& c : i_cases) {
        const Entry e = decode_one(m, i_type(c.field, 6, 2, 5, kOpcLoad));
        INFO("LW imm12 = 0x" << std::hex << c.field);
        CHECK(e.imm == c.want);
    }

    // S-type, on SW: the same 12 bits split across two fields.
    for (const Imm12& c : i_cases) {
        const Entry e = decode_one(m, s_type(c.field, 9, 8, 2, kOpcStore));
        INFO("SW imm12 = 0x" << std::hex << c.field);
        CHECK(e.imm == c.want);
    }

    // B-type, on BEQ: a 13-bit signed byte offset whose bit 0 is not encoded.
    struct Imm13 {
        int32_t off;
        uint32_t want;
    };
    const std::vector<Imm13> b_cases = {
        {0, 0u},          {2, 2u},          {-2, 0xFFFF'FFFEu},
        {4094, 4094u},    {-4096, 0xFFFF'F000u}, {-4094, 0xFFFF'F002u}};
    for (const Imm13& c : b_cases) {
        const Entry e = decode_one(m, b_type(c.off, 4, 3, 0, kOpcBranch));
        INFO("BEQ offset = " << c.off);
        CHECK(e.imm == c.want);
    }

    // U-type, on LUI and AUIPC: the 20-bit field lands in the high half and
    // the low 12 bits are always zero.
    const std::vector<uint32_t> u_cases = {0x00000u, 0x00001u, 0x7FFFFu,
                                           0x80000u, 0xFFFFFu};
    for (uint32_t hi : u_cases) {
        INFO("U-type imm = 0x" << std::hex << hi);
        CHECK(decode_one(m, u_type(hi, 5, kOpcLui)).imm == (hi << 12));
        CHECK(decode_one(m, u_type(hi, 5, kOpcAuipc)).imm == (hi << 12));
    }

    // J-type, on JAL: a 21-bit signed byte offset, bit 0 not encoded.
    struct Imm21 {
        int32_t off;
        uint32_t want;
    };
    const std::vector<Imm21> j_cases = {
        {0, 0u},
        {2, 2u},
        {-2, 0xFFFF'FFFEu},
        {1048574, 0x000F'FFFEu},
        {-1048576, 0xFFF0'0000u}};
    for (const Imm21& c : j_cases) {
        const Entry e = decode_one(m, j_type(c.off, 1, kOpcJal));
        INFO("JAL offset = " << c.off);
        CHECK(e.imm == c.want);
    }

    // The SETRPC B-immediate is signed like a branch's -- it names a
    // reconvergence PC that may lie behind the instruction (§2.6).
    for (const Imm13& c : b_cases) {
        const Entry e = decode_one(m, b_type(c.off, 0, 0, 5, kOpcTensor));
        INFO("SETRPC offset = " << c.off);
        CHECK(e.imm == c.want);
    }

    // TLOOKUP's immediate is the one custom-1 immediate that IS sign-extended
    // (§2.3): it is a table base offset, not an id.
    for (const Imm12& c : i_cases) {
        const Entry e = decode_one(m, i_type(c.field, 6, 0, 5, kOpcSfu));
        INFO("TLOOKUP imm12 = 0x" << std::hex << c.field);
        CHECK(e.imm == c.want);
    }
}

TEST_CASE("decode: row, base and threshold immediates are zero-extended",
          "[decode]") {
    Model m;

    // A TMEM row (§2.2), a TMEMBASE base (§2.2/§2.5) and a TWAIT/CPWAIT
    // threshold (§2.2/§2.7.3) are unsigned 12-bit quantities. A decoder that
    // sign-extended any of them would turn every literal with bit 11 set into
    // a 32-bit negative value: the row add would resolve to the wrong row, and
    // a wait threshold compared against an unsigned counter would either
    // release the warp immediately or hold it forever.
    const std::vector<uint32_t> fields = {0x000u, 0x001u, 0x7FFu, 0x800u,
                                          0x801u, 0xFFFu};

    struct Form {
        const char* what;
        uint32_t f3;
        uint32_t opc;
    };
    const std::vector<Form> forms = {
        {"TMMA.LO row", 0, kOpcTensor},   {"TMMA.HI row", 1, kOpcTensor},
        {"TMEMRD row", 2, kOpcTensor},    {"TMEMZ row", 3, kOpcTensor},
        {"TWAIT threshold", 4, kOpcTensor}, {"TMEMBASE base", 1, kOpcShld},
        {"TMEMLD row", 3, kOpcShld},      {"CPWAIT threshold", 6, kOpcShld}};

    for (const Form& f : forms) {
        for (uint32_t v : fields) {
            const Entry e = decode_one(m, i_type(v, 3, f.f3, 5, f.opc));
            INFO(f.what << " = 0x" << std::hex << v);
            CHECK(e.imm == v);
        }
    }

    // The SFU id word is likewise zero-extended; only the low four bits are a
    // legal encoding, so the whole legal range is covered.
    for (uint32_t fid = 0; fid < 16; fid++) {
        const Entry e = decode_one(m, i_type(fid, 8, 1, 7, kOpcSfu));
        INFO("SFU id word = " << fid);
        CHECK(e.imm == fid);
    }
}

TEST_CASE("decode: a shift-immediate carries a five-bit shamt", "[decode]") {
    Model m;

    // The shamt is imm12[4:0]. SRAI is the form whose upper immediate half is
    // legally nonzero (funct7 = 0x20), so it is the discriminating case: a
    // decoder that shipped the whole 12-bit field would hand the ALU a shift
    // amount of 0x400 + shamt.
    for (uint32_t shamt = 0; shamt < 32; shamt++) {
        {
            const Entry e =
                decode_one(m, i_type(shamt, 8, 1, 9, kOpcOpImm));   // SLLI
            INFO("SLLI shamt = " << shamt);
            CHECK(e.imm == shamt);
        }
        {
            const Entry e =
                decode_one(m, i_type(shamt, 8, 5, 9, kOpcOpImm));   // SRLI
            INFO("SRLI shamt = " << shamt);
            CHECK(e.imm == shamt);
        }
        {
            const Entry e = decode_one(
                m, i_type((0x20u << 5) | shamt, 8, 5, 9, kOpcOpImm));   // SRAI
            INFO("SRAI shamt = " << shamt);
            CHECK(e.imm == shamt);
        }
    }
}

// ============================================================================
// Static prediction and the branch shadow (§4.2, §4.3)
// ============================================================================

TEST_CASE("decode: predicted_taken follows the static policy", "[decode]") {
    Model m;

    struct Case {
        const char* what;
        uint32_t instr;
        bool want;
    };
    const std::vector<Case> cases = {
        // Backward conditional branches are predicted taken; forward ones are
        // not; the boundary is the sign of the B-immediate, so an offset of
        // exactly 0 is NOT backward.
        {"BEQ -4096 (most backward)", b_type(-4096, 4, 3, 0, kOpcBranch), true},
        {"BEQ -2 (just backward)", b_type(-2, 4, 3, 0, kOpcBranch), true},
        {"BEQ 0 (the boundary)", b_type(0, 4, 3, 0, kOpcBranch), false},
        {"BEQ +2 (just forward)", b_type(2, 4, 3, 0, kOpcBranch), false},
        {"BEQ +4094 (most forward)", b_type(4094, 4, 3, 0, kOpcBranch), false},
        {"BNE -8", b_type(-8, 4, 3, 1, kOpcBranch), true},
        {"BGEU +8", b_type(8, 4, 3, 7, kOpcBranch), false},
        // JAL is always taken and JALR always fall-through.
        {"JAL forward", j_type(64, 1, kOpcJal), true},
        {"JAL backward", j_type(-64, 1, kOpcJal), true},
        {"JAL 0", j_type(0, 1, kOpcJal), true},
        {"JALR", i_type(8u, 2, 0, 1, kOpcJalr), false},
        {"JALR negative offset", i_type(0xFF8u, 2, 0, 1, kOpcJalr), false},
        // Everything else is not a control transfer at all.
        {"ADD", r_type(0x00, 2, 1, 0, 5, kOpcOp), false},
        {"ADDI negative", i_type(0xFFFu, 3, 0, 7, kOpcOpImm), false},
        {"LW negative offset", i_type(0xFFFu, 6, 2, 5, kOpcLoad), false},
        {"SETRPC backward", b_type(-32, 0, 0, 5, kOpcTensor), false},
        {"JOIN", i_type(0u, 0, 6, 0, kOpcTensor), false},
        {"an illegal backward branch", b_type(-8, 4, 3, 2, kOpcBranch), false},
    };

    for (const Case& c : cases) {
        const Entry e = decode_one(m, c.instr);
        INFO(c.what);
        CHECK(e.predicted_taken == c.want);
        // The ALU reconstructs the prediction from op[7], so the named bit and
        // the op-field bit must agree on every form that uses the ALU classes
        // (§4.5); a divergence between them would resolve every branch against
        // a different prediction than the frontend made.
        const bool alu_class = (e.unit == Unit::kAlu) && !e.is_invalid;
        if (alu_class) {
            CHECK(((e.op & kPredTaken) != 0) == c.want);
        }
    }
}

TEST_CASE("decode: shadow_setting names exactly BRANCH, JAL, JALR and JOIN",
          "[decode]") {
    Model m;

    // The scheduler holds a shadow-setting warp ineligible until the ALU
    // resolves it. A form that sets the bit without ever redirecting would
    // stall its warp for the whole resolve window on every execution; a form
    // that redirects without the bit would let wrong-path instructions issue.
    struct Case {
        const char* what;
        uint32_t instr;
        bool want;
    };
    const std::vector<Case> cases = {
        {"BEQ", b_type(-8, 4, 3, 0, kOpcBranch), true},
        {"BNE", b_type(8, 4, 3, 1, kOpcBranch), true},
        {"BLT", b_type(8, 4, 3, 4, kOpcBranch), true},
        {"BGE", b_type(8, 4, 3, 5, kOpcBranch), true},
        {"BLTU", b_type(8, 4, 3, 6, kOpcBranch), true},
        {"BGEU", b_type(8, 4, 3, 7, kOpcBranch), true},
        {"JAL", j_type(64, 1, kOpcJal), true},
        {"JALR", i_type(8u, 2, 0, 1, kOpcJalr), true},
        {"JOIN", i_type(0u, 0, 6, 0, kOpcTensor), true},
        // SETRPC is the negative control: it arms a reconvergence PC and never
        // redirects (§2.6), so it must NOT enter the shadow.
        {"SETRPC", b_type(-32, 0, 0, 5, kOpcTensor), false},
        {"ADD", r_type(0x00, 2, 1, 0, 5, kOpcOp), false},
        {"ADDI", i_type(4u, 3, 0, 7, kOpcOpImm), false},
        {"LUI", u_type(1u, 5, kOpcLui), false},
        {"AUIPC", u_type(1u, 5, kOpcAuipc), false},
        {"MUL", r_type(0x01, 9, 8, 0, 5, kOpcOp), false},
        {"DIV", r_type(0x01, 9, 8, 4, 5, kOpcOp), false},
        {"LW", i_type(4u, 6, 2, 5, kOpcLoad), false},
        {"SW", s_type(4u, 9, 8, 2, kOpcStore), false},
        {"SHLD", i_type(4u, 6, 2, 5, kOpcShld), false},
        {"SHST", s_type(4u, 9, 8, 2, kOpcShst), false},
        {"FENCE", i_type(0u, 0, 0, 0, kOpcFence), false},
        {"ECALL", i_type(0u, 0, 0, 0, kOpcSystem), false},
        {"EBREAK", i_type(1u, 0, 0, 0, kOpcSystem), false},
        {"CSRRS lane_id", i_type(0xC01u, 0, 2, 5, kOpcSystem), false},
        {"TMMA.LO", i_type(1u, 3, 0, 9, kOpcTensor), false},
        {"TMEMRD", i_type(1u, 0, 2, 9, kOpcTensor), false},
        {"TMEMZ", i_type(1u, 0, 3, 0, kOpcTensor), false},
        {"TWAIT", i_type(1u, 0, 4, 0, kOpcTensor), false},
        {"TLOOKUP", i_type(1u, 6, 0, 5, kOpcSfu), false},
        {"SFU", i_type(1u, 8, 1, 7, kOpcSfu), false},
        {"BARRIER", i_type(0u, 0, 0, 0, kOpcShld), false},
        {"TMEMBASE", i_type(1u, 0, 1, 0, kOpcShld), false},
        {"TMEMLD", i_type(1u, 7, 3, 0, kOpcShld), false},
        {"CPASYNC", s_type(0u, 11, 10, 4, kOpcShld), false},
        {"CPSHAPE", s_type(0u, 13, 12, 5, kOpcShld), false},
        {"CPWAIT", i_type(1u, 0, 6, 0, kOpcShld), false},
        // An illegal word is issue-consumed, never resolved on the ALU, so it
        // must not enter the shadow either -- a shadow with no resolver would
        // hold the warp until the panic drained it.
        {"an illegal branch condition", b_type(-8, 4, 3, 2, kOpcBranch), false},
        {"an illegal JALR funct3", i_type(8u, 2, 3, 1, kOpcJalr), false},
        {"an unrecognized opcode", 0xFFFF'FFFFu, false},
    };

    for (const Case& c : cases) {
        const Entry e = decode_one(m, c.instr);
        INFO(c.what);
        CHECK(e.shadow_setting == c.want);
    }
}

// ============================================================================
// The source-zeroing property (§7, §8)
// ============================================================================

TEST_CASE("decode: unused source fields are forced to x0", "[decode]") {
    Model m;

    // Every form below encodes something OTHER than a register in the rs1
    // and/or rs2 bit positions, and each word is built with those bits set to
    // all-ones. `ib_entry_t` carries no source count, so the scoreboard reads
    // rs1/rs2 unconditionally: a leaked field would be a RAW dependency on a
    // register nothing writes, and the warp would never issue again.
    struct Case {
        const char* what;
        uint32_t instr;
        bool reads_rs1;
    };

    const std::vector<Case> cases = {
        {"LUI", u_type(0xFFFFFu, 5, kOpcLui), false},
        {"AUIPC", u_type(0xFFFFFu, 5, kOpcAuipc), false},
        {"JAL", j_type(-2, 1, kOpcJal), false},
        {"FENCE", i_type(0xFFFu, 0x1F, 0, 0x1F, kOpcFence), false},
        {"ECALL", i_type(0u, 0, 0, 0, kOpcSystem), false},
        {"EBREAK", i_type(1u, 0, 0, 0, kOpcSystem), false},
        {"CSRRS warp_id", i_type(0xC00u, 0, 2, 5, kOpcSystem), false},
        {"CSRRS lane_id", i_type(0xC01u, 0, 2, 5, kOpcSystem), false},
        {"CSRRS num_warps", i_type(0xC02u, 0, 2, 5, kOpcSystem), false},
        {"TMEMRD", i_type(0xFFFu, 0x1F, 2, 5, kOpcTensor), false},
        {"TMEMZ", i_type(0xFFFu, 0x1F, 3, 0x1F, kOpcTensor), false},
        {"TWAIT", i_type(0xFFFu, 0x1F, 4, 0x1F, kOpcTensor), false},
        {"SETRPC", b_type(-2, 0x1F, 0x1F, 5, kOpcTensor), false},
        {"JOIN", i_type(0xFFFu, 0x1F, 6, 0x1F, kOpcTensor), false},
        {"BARRIER", i_type(0xFFFu, 0x1F, 0, 0x1F, kOpcShld), false},
        {"TMEMBASE", i_type(0xFFFu, 0x1F, 1, 0x1F, kOpcShld), false},
        {"CPWAIT", i_type(0xFFFu, 0x1F, 6, 0x1F, kOpcShld), false},
        {"illegal word", 0xFFFF'FFFFu, false},
        {"illegal branch condition", b_type(-8, 0x1F, 0x1F, 2, kOpcBranch),
         false},
        {"illegal SYSTEM immediate", i_type(0x123u, 0x1F, 0, 5, kOpcSystem),
         false},
        // One-source forms: the rs2 position is immediate bits.
        {"ADDI", i_type(0xFFFu, 3, 0, 5, kOpcOpImm), true},
        {"SLLI", i_type(0x01Fu, 3, 1, 5, kOpcOpImm), true},
        {"SRAI", i_type(0x41Fu, 3, 5, 5, kOpcOpImm), true},
        {"JALR", i_type(0xFFFu, 3, 0, 1, kOpcJalr), true},
        {"LB", i_type(0xFFFu, 6, 0, 5, kOpcLoad), true},
        {"LW", i_type(0xFFFu, 6, 2, 5, kOpcLoad), true},
        {"LHU", i_type(0xFFFu, 6, 5, 5, kOpcLoad), true},
        {"SHLD", i_type(0xFFFu, 6, 2, 5, kOpcShld), true},
        {"TMEMLD", i_type(0xFFFu, 7, 3, 0x1F, kOpcShld), true},
        {"TLOOKUP", i_type(0xFFFu, 6, 0, 5, kOpcSfu), true},
        {"SFU", i_type(0x00Fu, 8, 1, 7, kOpcSfu), true},
    };

    for (const Case& c : cases) {
        const Entry e = decode_one(m, c.instr);
        INFO(c.what);
        if (c.reads_rs1) {
            CHECK(e.rs1 == ((c.instr >> 15) & 0x1Fu));
        } else {
            CHECK(e.rs1 == 0u);
        }
        CHECK(e.rs2 == 0u);
    }

    // The forms that DO read both sources keep their encoded fields.
    struct Two {
        const char* what;
        uint32_t instr;
    };
    const std::vector<Two> two_src = {
        {"ADD", r_type(0x00, 9, 8, 0, 5, kOpcOp)},
        {"AND", r_type(0x00, 9, 8, 7, 5, kOpcOp)},
        {"MUL", r_type(0x01, 9, 8, 0, 5, kOpcOp)},
        {"MULHSU", r_type(0x01, 9, 8, 2, 5, kOpcOp)},
        {"DIV", r_type(0x01, 9, 8, 4, 5, kOpcOp)},
        {"REMU", r_type(0x01, 9, 8, 7, 5, kOpcOp)},
        {"BEQ", b_type(-8, 9, 8, 0, kOpcBranch)},
        {"BGEU", b_type(-8, 9, 8, 7, kOpcBranch)},
        {"SB", s_type(4u, 9, 8, 0, kOpcStore)},
        {"SW", s_type(4u, 9, 8, 2, kOpcStore)},
        {"SHST", s_type(4u, 9, 8, 2, kOpcShst)},
        {"CPASYNC", s_type(0u, 9, 8, 4, kOpcShld)},
        {"CPSHAPE", s_type(0u, 9, 8, 5, kOpcShld)},
    };
    for (const Two& t : two_src) {
        const Entry e = decode_one(m, t.instr);
        INFO(t.what);
        CHECK(e.rs1 == 8u);
        CHECK(e.rs2 == 9u);
    }

    // TMMA is the exception the §4.4 field mux creates: rs1 is the encoded
    // source, rs2 is the rd FIELD, and there is no destination. The field mux
    // is decode-side precisely because no third GPRF read port exists.
    for (uint32_t f3 = 0; f3 <= 1; f3++) {
        const Entry e = decode_one(m, i_type(0x010u, 8, f3, 21, kOpcTensor));
        INFO("TMMA field mux, funct3 = " << f3);
        CHECK(e.rs1 == 8u);
        CHECK(e.rs2 == 21u);
        CHECK(e.rd == 21u);
        CHECK(e.has_rd == false);
    }
    // The mux must survive an rd field of x0 and of x31 alike.
    CHECK(decode_one(m, i_type(0u, 8, 0, 0, kOpcTensor)).rs2 == 0u);
    CHECK(decode_one(m, i_type(0u, 8, 0, 31, kOpcTensor)).rs2 == 31u);
}

// ============================================================================
// Illegal instructions (§4.8.3)
// ============================================================================

TEST_CASE("decode: reserved funct7 values on the R-type ops", "[decode]") {
    Model m;

    // funct7 is checked on every arm: the M extension owns 0x01, funct7 = 0x20
    // is legal only on the SUB and SRA arms, and everything else is illegal.
    for (uint32_t f3 = 0; f3 < 8; f3++) {
        for (uint32_t f7 : {0x00u, 0x01u, 0x02u, 0x20u, 0x21u, 0x40u, 0x7Fu}) {
            const bool legal = (f7 == 0x00u) || (f7 == 0x01u) ||
                               ((f7 == 0x20u) && ((f3 == 0u) || (f3 == 5u)));
            const uint32_t instr = r_type(f7, 9, 8, f3, 5, kOpcOp);
            check_legality(m, "R-type funct7/funct3", instr, legal);
        }
    }
}

TEST_CASE("decode: reserved funct7 values on the shift-immediates",
          "[decode]") {
    Model m;

    // The shift-immediates are the only I-type ALU forms whose upper
    // immediate half is an encoding field: SLLI and SRLI require funct7 = 0x00
    // and SRAI requires 0x20. The other six forms carry a 12-bit immediate in
    // which every value is legal.
    for (uint32_t f3 = 0; f3 < 8; f3++) {
        for (uint32_t f7 : {0x00u, 0x01u, 0x02u, 0x20u, 0x21u, 0x7Fu}) {
            const bool is_shift = (f3 == 1u) || (f3 == 5u);
            bool legal = true;
            if (is_shift) {
                legal = (f7 == 0x00u) || ((f3 == 5u) && (f7 == 0x20u));
            }
            const uint32_t instr =
                i_type((f7 << 5) | 3u, 8, f3, 9, kOpcOpImm);
            check_legality(m, "I-type ALU funct7/funct3", instr, legal);
        }
    }
}

TEST_CASE("decode: reserved funct3 values in every opcode that has one",
          "[decode]") {
    Model m;

    // Each sweep covers the whole funct3 space of one opcode, with the legal
    // set restated from the spec's own encoding tables.
    for (uint32_t f3 = 0; f3 < 8; f3++) {
        // LOAD: LB/LH/LW/LBU/LHU only -- there is no LWU or doubleword access
        // in RV32 (§2.1).
        check_legality(m, "LOAD funct3", i_type(4u, 6, f3, 5, kOpcLoad),
                       f3 != 3u && f3 != 6u && f3 != 7u);
        // STORE: SB/SH/SW only.
        check_legality(m, "STORE funct3", s_type(4u, 9, 8, f3, kOpcStore),
                       f3 <= 2u);
        // BRANCH: funct3 2 and 3 are unassigned in RV32I.
        check_legality(m, "BRANCH funct3", b_type(8, 4, 3, f3, kOpcBranch),
                       f3 != 2u && f3 != 3u);
        // JALR has exactly one encoding.
        check_legality(m, "JALR funct3", i_type(8u, 2, f3, 1, kOpcJalr),
                       f3 == 0u);
        // custom-0: 0x0-0x6 are the tensor/wait/divergence ops, 0x7 reserved
        // (§2.2, §2.6).
        check_legality(m, "custom-0 funct3", i_type(4u, 3, f3, 5, kOpcTensor),
                       f3 != 7u);
        // custom-1: TLOOKUP and SFU only; 0x2-0x7 reserved (§2.3).
        check_legality(m, "custom-1 funct3", i_type(0u, 8, f3, 7, kOpcSfu),
                       f3 <= 1u);
        // custom-2: 0x0-0x6 assigned, 0x7 the only free point (§2.4, §2.7).
        check_legality(m, "custom-2 funct3", i_type(4u, 7, f3, 5, kOpcShld),
                       f3 != 7u);
        // custom-3: only the scratchpad store at 0x2; every other slot,
        // including the deleted 0x3, is reserved (§2.4).
        check_legality(m, "custom-3 funct3", s_type(4u, 9, 8, f3, kOpcShst),
                       f3 == 2u);
    }
}

TEST_CASE("decode: the SFU reserved immediate bits are a decode obligation",
          "[decode]") {
    Model m;

    // imm12[11:4] are reserved-zero for the SFU instruction and a nonzero
    // value has no legal decode (§2.3) -- the unit performs no check of its
    // own, so a decoder that let these through would select a function id from
    // a word the ISA does not define.
    for (int bit = 4; bit < 12; bit++) {
        const uint32_t imm = (1u << bit) | 0x5u;
        check_invalid(m, "SFU with a reserved immediate bit set",
                      i_type(imm, 8, 1, 7, kOpcSfu));
    }
    // The whole legal id range stays legal.
    for (uint32_t fid = 0; fid < 16; fid++) {
        check_legality(m, "SFU legal id", i_type(fid, 8, 1, 7, kOpcSfu), true);
    }
    // TLOOKUP has no reserved bits at all: its immediate is a table offset.
    check_legality(m, "TLOOKUP with a large immediate",
                   i_type(0xFFFu, 6, 0, 5, kOpcSfu), true);
}

TEST_CASE("decode: the SYSTEM and CSR legality rules", "[decode]") {
    Model m;

    // funct3 = 0 accepts exactly the two privileged encodings (§4.8.3).
    check_legality(m, "ECALL", i_type(0u, 0, 0, 0, kOpcSystem), true);
    check_legality(m, "EBREAK", i_type(1u, 0, 0, 0, kOpcSystem), true);
    for (uint32_t imm : {0x002u, 0x003u, 0x105u, 0x800u, 0xFFFu}) {
        check_invalid(m, "SYSTEM funct3 0 with a reserved immediate",
                      i_type(imm, 0, 0, 0, kOpcSystem));
    }

    // Only CSRRS (funct3 = 2) is supported, and only with rs1 = x0 (§6.4).
    for (uint32_t f3 : {1u, 3u, 4u, 5u, 6u, 7u}) {
        check_invalid(m, "an unsupported CSR access form",
                      i_type(0xC01u, 0, f3, 5, kOpcSystem));
    }
    for (uint32_t rs1 : {1u, 2u, 31u}) {
        check_invalid(m, "CSRRS with a nonzero rs1",
                      i_type(0xC01u, rs1, 2, 5, kOpcSystem));
    }

    // The identity set is exactly 0xC00-0xC02; every other address is illegal,
    // including the immediate neighbours on both sides.
    for (uint32_t addr = 0; addr < 0x1000u; addr++) {
        const bool legal = (addr >= 0xC00u) && (addr <= 0xC02u);
        const uint32_t instr = i_type(addr, 0, 2, 5, kOpcSystem);
        const Entry e = decode_one(m, instr);
        INFO("CSR address 0x" << std::hex << addr);
        CHECK(e.is_invalid == !legal);
    }
}

TEST_CASE("decode: every unrecognized opcode has no legal decode", "[decode]") {
    Model m;

    // The fifteen opcodes the ISA assigns (§2). Everything else in the 7-bit
    // space -- including the RV32A/F/D spaces, the RV64-only widths and every
    // word whose low two bits are not 11 (compressed encodings, which this
    // machine does not implement) -- is illegal.
    const std::vector<uint32_t> assigned = {
        kOpcLui,   kOpcAuipc, kOpcJal,    kOpcJalr, kOpcBranch,
        kOpcLoad,  kOpcStore, kOpcOpImm,  kOpcOp,   kOpcFence,
        kOpcSystem, kOpcTensor, kOpcSfu,  kOpcShld, kOpcShst};

    for (uint32_t opc = 0; opc < 128u; opc++) {
        bool is_assigned = false;
        for (uint32_t a : assigned) is_assigned |= (a == opc);
        if (is_assigned) continue;
        // A body with every other field populated, so the check cannot pass by
        // accident on an all-zero word.
        const uint32_t instr = r_type(0x2A, 21, 10, 5, 17, opc);
        check_legality(m, "unassigned opcode", instr, false);
    }

    // The two words a runaway fetch produces most often.
    check_invalid(m, "the all-ones word", 0xFFFF'FFFFu);
    check_invalid(m, "the all-zero word", 0x0000'0000u);
}

TEST_CASE("decode: an illegal word routes inertly", "[decode]") {
    Model m;

    // The §4.8.3 entry is written in ONE place after the opcode dispatch, so
    // no half-decoded field can survive on an illegal word: an illegal branch
    // must not carry a prediction or a shadow, an illegal load must not carry
    // is_load, and an illegal word of any shape must claim no source, no
    // destination and no immediate. Anything else would let a word with no
    // legal decode gate the scheduler or stall the scoreboard on its way to
    // the panic it is going to raise at issue.
    const std::vector<uint32_t> words = {
        b_type(-8, 0x1F, 0x1F, 2, kOpcBranch),      // an illegal branch
        b_type(-8, 0x1F, 0x1F, 3, kOpcBranch),
        i_type(0xFFFu, 0x1F, 3, 0x1F, kOpcJalr),    // an illegal JALR
        i_type(0xFFFu, 0x1F, 3, 0x1F, kOpcLoad),    // an illegal load width
        s_type(0xFFFu, 0x1F, 0x1F, 7, kOpcStore),   // an illegal store width
        r_type(0x7F, 0x1F, 0x1F, 0, 0x1F, kOpcOp),  // a reserved funct7
        i_type(0xFFFu, 0x1F, 7, 0x1F, kOpcTensor),  // custom-0 funct3 7
        i_type(0xFFFu, 0x1F, 7, 0x1F, kOpcShld),    // custom-2 funct3 7
        s_type(0xFFFu, 0x1F, 0x1F, 3, kOpcShst),    // custom-3 funct3 3
        i_type(0x801u, 0x1F, 1, 0x1F, kOpcSfu),     // SFU reserved bits
        i_type(0x123u, 0x1F, 0, 0x1F, kOpcSystem),  // a reserved SYSTEM imm
        i_type(0xC03u, 0x1F, 2, 0x1F, kOpcSystem),  // an unknown CSR
        0xFFFF'FFFFu,
    };

    for (uint32_t instr : words) {
        expect_entry("illegal word", decode_one(m, instr),
                     expect_invalid(instr));
    }
}

// ============================================================================
// Decode has no fault role (§4.2, §4.8.4 point 2)
// ============================================================================

TEST_CASE("decode: EBREAK and INVALID enrol like any other instruction",
          "[decode]") {
    Model m;

    const int kWarp = 6;
    const uint32_t ebreak = i_type(1u, 0, 0, 0, kOpcSystem);
    const uint32_t bad = 0xFFFF'FFFFu;
    const uint32_t addi = i_type(1u, 1, 0, 5, kOpcOpImm);

    // Both enrol in program order beside an ordinary instruction, with no
    // deferral of any kind: decode raises nothing and holds nothing back.
    m.feed(addi, 0x300, kWarp);
    m.feed(ebreak, 0x304, kWarp);
    m.feed(bad, 0x308, kWarp);
    REQUIRE(m.occupancy(kWarp) == 3);
    CHECK(m.head0(kWarp).pc == 0x300u);
    CHECK(m.head1(kWarp).pc == 0x304u);
    CHECK(m.head1(kWarp).is_ebreak);
    CHECK(!m.busy());

    // A redirect for that warp discards them silently -- which is exactly what
    // makes a speculatively fetched EBREAK in a branch shadow harmless.
    m.set_redirect(kWarp);
    m.step();
    CHECK(m.occupancy(kWarp) == 0);
    CHECK(!m.busy());

    // The buffer takes new entries immediately afterwards: nothing latched.
    m.feed(addi, 0x400, kWarp);
    CHECK(m.occupancy(kWarp) == 1);
    CHECK(m.head0(kWarp).pc == 0x400u);

    // An illegal word held in the PENDING slot behaves the same way: it is
    // carried through backpressure with no special deferral (§4.2).
    m.reset();
    for (int i = 0; i < kDepth; i++) m.feed(addi, 0x10 + 4 * i, kWarp);
    REQUIRE(m.full(kWarp));
    m.present(bad, 0x100, kWarp);
    m.step();   // the word enters the rank
    m.step();   // the rank's entry is refused into the pending slot
    REQUIRE(m.busy());
    m.set_pop(kWarp);
    m.step();
    m.idle(2);
    CHECK(!m.busy());
    CHECK(m.occupancy(kWarp) == 3);
    // The illegal word is the youngest entry: pop twice and it is the head.
    m.set_pop(kWarp);
    m.step();
    m.set_pop(kWarp);
    m.step();
    REQUIRE(m.head0_valid(kWarp));
    CHECK(m.head0(kWarp).pc == 0x100u);
    CHECK(m.head0(kWarp).is_invalid);
}

// ============================================================================
// The §8 pending bits the decode stage forms for the pushed entry (§8, §4.3)
// ============================================================================
//
// The read of the §8 pending plane happens a cycle before the push, in
// `instr_buffer`'s pre-read rank, off the word's RAW register fields; decode
// then applies the §4.5 FORM rules to what came back and maintains the answer
// across its rank and its pending slot until the entry is pushed. What must
// stand beside a head entry during cycle N is `(pending(N-1) & ~clr(N-1))` at
// the entry's own three fields (`instr_buffer`'s header). These arms drive the
// plane and both write ports directly and read the bits off the head face, so
// they pin the halves of that path no other gate in this cluster can see: the
// form pick, the carry through a stall, and the two write ports applied at the
// push cycle rather than at the read.
//
// The plane word below is chosen so that every check is DISCRIMINATING rather
// than merely consistent: it sets a bit for a register each form must NOT
// read (31, which is what LUI's immediate leaves in the source-field bit
// positions) and leaves clear a register a form must read.
TEST_CASE("decode: the pending bits follow the decoded fields, not the encoded "
          "ones", "[decode]") {
    Model m;

    // regs 5, 7, 8, 17 and 31 pending; 3, 9, 11 and 20 clear.
    const uint32_t kPlane = (1u << 5) | (1u << 7) | (1u << 8) | (1u << 17) |
                            (1u << 31);

    SECTION("every form reads the fields the decode map produced") {
        struct Case {
            const char* what;
            uint32_t instr;
            uint32_t want;   // {rs1, rs2, rd} as bits 0,1,2
        };
        // ADD rd=5, rs1=8, rs2=9  -> pending(8)=1, pending(9)=0, pending(5)=1
        // ADD rd=20, rs1=17, rs2=3 -> 1, 0, 0  (both fields in the HIGH half of
        //   the register file, which is the half the pre-read defers)
        // LUI rd=6 with an all-ones immediate -> the source-field bit positions
        //   hold 31, which the map forces to x0; reading them would give 1, 1
        // TMMA rd=7, rs1=3, rs2-field=11 -> the §4.4 field mux puts the
        //   rd-FIELD register in rs2, so rs2 must read pending(7)=1, not
        //   pending(11)=0
        const std::vector<Case> cases = {
            {"ADD (low half)", r_type(0x00, 9, 8, 0, 5, kOpcOp), 0b101},
            {"ADD (high half)", r_type(0x00, 3, 17, 0, 20, kOpcOp), 0b001},
            {"LUI (sources forced to x0)", u_type(0xFFFFFu, 6, kOpcLui), 0b000},
            {"TMMA (rd field is source 2)",
             r_type(0x00, 11, 3, 0, 7, kOpcTensor), 0b110},
        };
        for (const Case& c : cases) {
            INFO(c.what);
            for (int w : {0, 3, 7}) {
                INFO("warp " << w);
                m.reset();
                // A DIFFERENT word per warp, so a read that ignored the warp
                // select would answer with a neighbour's plane.
                for (int k = 0; k < kNumWarps; k++) {
                    m.set_plane(k, k == w ? kPlane : ~kPlane);
                }
                m.feed(c.instr, kPc, w);
                REQUIRE(m.head0_valid(w));
                CHECK(m.head0_pend(w) == c.want);
            }
        }
    }

    SECTION("a set and a clear at the PUSH cycle land on the pushed entry") {
        // The pre-read happens a cycle early, so the two write ports of the
        // push cycle itself have to be applied by decode. The plane is stepped
        // with them so the stimulus obeys §8's own transition.
        const int kWarp = 2;
        const uint32_t add = r_type(0x00, 9, 8, 0, 5, kOpcOp);

        // Baseline: nothing on either port.
        m.reset();
        m.set_plane(kWarp, kPlane);
        m.feed(add, kPc, kWarp);
        REQUIRE(m.head0_valid(kWarp));
        CHECK(m.head0_pend(kWarp) == 0b101);

        // A SET of rs2 (reg 9) delivered on the set-delayed port during the
        // push cycle: pending(N) = (pending(N-1) & ~clr) | set, so the pushed
        // entry must carry it even though the pre-read saw the bit clear.
        m.reset();
        m.set_plane(kWarp, kPlane);
        m.present(add, kPc, kWarp);
        m.step();                            // the word enters the rank
        m.set_plane(kWarp, kPlane | (1u << 9));
        m.set_set_prev(kWarp, 9);
        m.step();                            // the push cycle
        REQUIRE(m.head0_valid(kWarp));
        CHECK(m.head0_pend(kWarp) == 0b111);

        // A CLEAR of rd (reg 5) on the same cycle: the pushed entry must carry
        // the cleared value, which the pre-read a cycle earlier did not see.
        m.reset();
        m.set_plane(kWarp, kPlane);
        m.present(add, kPc, kWarp);
        m.step();
        m.set_clear(kWarp, 5);
        m.step();
        m.set_plane(kWarp, kPlane & ~(1u << 5));
        REQUIRE(m.head0_valid(kWarp));
        CHECK(m.head0_pend(kWarp) == 0b001);

        // Neither port touches an entry of ANOTHER warp.
        m.reset();
        m.set_plane(kWarp, kPlane);
        m.present(add, kPc, kWarp);
        m.step();
        m.set_clear((kWarp + 1) % kNumWarps, 5);
        m.step();
        REQUIRE(m.head0_valid(kWarp));
        CHECK(m.head0_pend(kWarp) == 0b101);
    }

    SECTION("the bits survive the rank's freeze and the pending slot") {
        // The long way round: the entry is refused into the pending slot and
        // sits there for several cycles, during which the plane keeps moving.
        // Its bits must arrive at the buffer describing the PUSH cycle, not
        // the cycle the word was read.
        const int kWarp = 4;
        const uint32_t add = r_type(0x00, 9, 8, 0, 5, kOpcOp);
        const uint32_t filler = i_type(1u, 1, 0, 1, kOpcOpImm);

        m.reset();
        m.set_plane(kWarp, kPlane);
        for (int i = 0; i < kDepth; i++) m.feed(filler, 0x10 + 4 * i, kWarp);
        REQUIRE(m.full(kWarp));

        m.present(add, kPc, kWarp);
        m.step();                            // the word enters the rank
        m.step();                            // refused: the rank hands it over
        REQUIRE(m.busy());

        // Three held cycles, with a set of rs2 landing on the second of them.
        m.idle();
        m.set_plane(kWarp, kPlane | (1u << 9));
        m.set_set_prev(kWarp, 9);
        m.step();
        m.idle();

        // Release the warp and let the pending entry push.
        m.set_pop(kWarp);
        m.step();
        m.idle(2);
        REQUIRE(!m.busy());
        REQUIRE(m.occupancy(kWarp) == kDepth);
        // Pop the two fillers ahead of it and read the entry's own bits.
        m.set_pop(kWarp);
        m.step();
        m.set_pop(kWarp);
        m.step();
        REQUIRE(m.head0_valid(kWarp));
        CHECK(m.head0(kWarp).pc == kPc);
        CHECK(m.head0_pend(kWarp) == 0b111);
    }
}

// ============================================================================
// Timing: one registered edge, backpressure, redirect, ordering (§4.2)
// ============================================================================

TEST_CASE("decode: the fetch register reaches the buffer in exactly two edges",
          "[decode]") {
    Model m;

    const int kWarp = 2;
    const uint32_t addi = i_type(7u, 1, 0, 5, kOpcOpImm);

    // Cycle N: the word stands on the fetch register. Nothing may appear on
    // the head face during N -- the decode rank's flops stand between the two,
    // so a combinational path from the fetch register to the face would give
    // the scheduler an entry two cycles early.
    m.present(addi, 0x100, kWarp);
    CHECK(!m.head0_valid(kWarp));
    CHECK(m.occupancy(kWarp) == 0);
    // Re-evaluating with the same inputs, and with the backward controls
    // jiggled, must not change that.
    m.dut.eval();
    CHECK(!m.head0_valid(kWarp));
    m.dut.hd_pop = 0;
    m.dut.eval();
    CHECK(!m.head0_valid(kWarp));

    // Cycle N+1: the word is IN the rank, being decoded. Still nothing on the
    // face -- a rank that passed its input through combinationally would put
    // the entry in the buffer a cycle early and fail here.
    m.step();
    CHECK(!m.head0_valid(kWarp));
    CHECK(m.occupancy(kWarp) == 0);
    m.dut.eval();
    CHECK(!m.head0_valid(kWarp));

    // The second edge enrols it, and it is visible from N+2 -- not N+3.
    m.step();
    REQUIRE(m.head0_valid(kWarp));
    CHECK(m.head0(kWarp).pc == 0x100u);
    CHECK(m.occupancy(kWarp) == 1);

    // With nothing further presented, exactly one entry exists: the word is
    // consumed once, not held and re-pushed.
    m.idle(3);
    CHECK(m.occupancy(kWarp) == 1);
    CHECK(m.head0(kWarp).pc == 0x100u);

    // An invalid fetch register enrols nothing at all, however long it stands.
    m.idle_inputs();
    m.dut.fd_valid_q = 0;
    m.dut.fd_pc_q = 0x200;
    m.dut.fd_instr_q = addi;
    m.dut.fd_warp_q = kWarp;
    m.step();
    m.idle(2);
    CHECK(m.occupancy(kWarp) == 1);
    CHECK(m.head0(kWarp).pc == 0x100u);

    // Neither does a word whose producer has masked it live: `fd_valid_q`
    // alone is not a take.
    m.present(addi, 0x200, kWarp, /*live=*/false);
    m.step();
    m.idle(2);
    CHECK(m.occupancy(kWarp) == 1);
    CHECK(m.head0(kWarp).pc == 0x100u);
}

TEST_CASE("decode: back-to-back words enrol one per cycle in program order",
          "[decode]") {
    Model m;

    // One decoded instruction per cycle is the §4.2 steady state, so the three
    // words below must land on three consecutive edges with no bubble.
    const int kWarp = 4;
    const uint32_t a = i_type(1u, 1, 0, 5, kOpcOpImm);
    const uint32_t b = i_type(2u, 2, 0, 6, kOpcOpImm);
    const uint32_t c = i_type(3u, 3, 0, 7, kOpcOpImm);

    // The words go in on consecutive cycles and come out on consecutive
    // edges, one rank behind: the rank costs LATENCY, never throughput.
    m.present(a, 0x100, kWarp);
    m.step();
    CHECK(m.occupancy(kWarp) == 0);
    m.present(b, 0x104, kWarp);
    m.step();
    CHECK(m.occupancy(kWarp) == 1);
    m.present(c, 0x108, kWarp);
    m.step();
    CHECK(m.occupancy(kWarp) == 2);
    CHECK(m.head0(kWarp).pc == 0x100u);
    CHECK(m.head1(kWarp).pc == 0x104u);

    // Interleaving another warp changes nothing about this one.
    m.present(a, 0x200, 1);
    m.step();
    CHECK(m.occupancy(kWarp) == 3);
    CHECK(m.full(kWarp));
    CHECK(!m.busy());
    m.step();
    CHECK(m.head0_valid(1));
    CHECK(m.head0(1).pc == 0x200u);
    CHECK(m.head0(kWarp).pc == 0x100u);
    CHECK(m.head1(kWarp).pc == 0x104u);
}

TEST_CASE("decode: busy_q is registered, not a function of this cycle's state",
          "[decode]") {
    Model m;

    const int kWarp = 3;
    const uint32_t a = i_type(1u, 1, 0, 5, kOpcOpImm);
    for (int i = 0; i < kDepth; i++) m.feed(a, 0x10 + 4 * i, kWarp);
    REQUIRE(m.full(kWarp));

    // A full buffer alone does not stall fetch: busy_q reports the PENDING
    // SLOT, and nothing is pending yet.
    CHECK(!m.busy());
    m.idle(2);
    CHECK(!m.busy());

    // The word's own cycle: it is not even in the rank yet, so nothing has
    // been refused and busy_q cannot have moved.
    m.present(a, 0x1C, kWarp);
    CHECK(!m.busy());
    m.step();

    // THE REFUSAL CYCLE. The rank holds the decoded entry and the buffer is
    // full. busy_q must not move mid-cycle in response to the fetch register,
    // the buffer's fullness or the backward controls -- fetch reads a flop,
    // and a combinational stall bit would both change the cycle fetch is
    // stalled and put the buffer's fullness into fetch's timing path. Every
    // jiggle below is restored before the edge, so the edge sees the plain
    // refusal.
    CHECK(!m.busy());
    m.dut.hd_pop = 1u << kWarp;
    m.dut.eval();
    CHECK(!m.busy());
    m.dut.hd_pop = 0;
    m.dut.rdr_oh_q = static_cast<uint8_t>(1u << kWarp);
    m.dut.eval();
    CHECK(!m.busy());
    m.dut.rdr_oh_q = 0;
    m.dut.fd_valid_q = 1;
    m.dut.eval();
    CHECK(!m.busy());
    m.dut.fd_valid_q = 0;
    m.dut.eval();
    CHECK(!m.busy());

    // It rises at that cycle's edge, one cycle after the refusal.
    m.step();
    CHECK(m.busy());

    // And it does not move mid-cycle on the way down either: the retry that
    // finally succeeds happens during a cycle in which busy_q still stands.
    m.set_pop(kWarp);
    m.step();
    CHECK(!m.full(kWarp));
    CHECK(m.busy());
    m.dut.eval();
    CHECK(m.busy());
    m.step();
    CHECK(!m.busy());
}

TEST_CASE("decode: a full buffer holds the entry pending and stalls fetch",
          "[decode]") {
    Model m;

    const int kWarp = 3;
    const uint32_t a = i_type(1u, 1, 0, 5, kOpcOpImm);
    const uint32_t b = i_type(2u, 2, 0, 6, kOpcOpImm);
    const uint32_t c = i_type(3u, 3, 0, 7, kOpcOpImm);
    const uint32_t d = i_type(4u, 4, 0, 8, kOpcOpImm);
    const uint32_t e = i_type(5u, 5, 0, 9, kOpcOpImm);

    m.feed(a, 0x10, kWarp);
    m.feed(b, 0x14, kWarp);
    m.feed(c, 0x18, kWarp);
    REQUIRE(m.full(kWarp));
    REQUIRE(!m.busy());

    // The refused word goes to the pending slot; busy_q rises at the edge of
    // the REFUSAL cycle, which is the rank cycle after the word's own.
    m.present(d, 0x1C, kWarp);
    m.step();
    m.step();
    CHECK(m.busy());

    // While busy, decode consumes NO fetch word: presenting a further word
    // must not enrol it anywhere. (A conforming fetch stage would be holding
    // `d`; presenting `e` proves the stall is decode's own.)
    for (int i = 0; i < 3; i++) {
        m.present(e, 0x20, kWarp);
        m.step();
        CHECK(m.busy());
        CHECK(m.full(kWarp));
        CHECK(m.occupancy(kWarp) == kDepth);
    }

    // A pop frees a slot, but `full_q` is committed state with no same-cycle
    // pop credit, so the retry cannot succeed in the popping cycle itself.
    m.set_pop(kWarp);
    CHECK(m.full(kWarp));
    m.step();
    CHECK(!m.full(kWarp));
    CHECK(m.busy());   // the retry happens THIS cycle; busy falls at its edge

    m.idle();
    CHECK(!m.busy());

    // The buffer holds b, c, d -- `e`, presented while busy, was never taken,
    // and `d` was pushed exactly once.
    CHECK(m.occupancy(kWarp) == kDepth);
    CHECK(m.head0(kWarp).pc == 0x14u);
    CHECK(m.head1(kWarp).pc == 0x18u);
    m.set_pop(kWarp);
    m.step();
    CHECK(m.head0(kWarp).pc == 0x18u);
    CHECK(m.head1(kWarp).pc == 0x1Cu);
    CHECK(m.head1(kWarp).rd == 8u);
    m.set_pop(kWarp);
    m.step();
    m.set_pop(kWarp);
    m.step();
    CHECK(m.occupancy(kWarp) == 0);
}

TEST_CASE("decode: the pending slot targets its own warp, not the fetch warp",
          "[decode]") {
    Model m;

    // A pending entry belongs to the warp it was decoded for and retries
    // against THAT warp's fullness. A retry keyed on the fetch register's warp
    // would push the held entry into whichever buffer happened to be next.
    const int kFull = 1;
    const int kFree = 5;
    const uint32_t a = i_type(1u, 1, 0, 5, kOpcOpImm);

    for (int i = 0; i < kDepth; i++) m.feed(a, 0x10 + 4 * i, kFull);
    REQUIRE(m.full(kFull));

    m.present(a, 0x99, kFull);
    m.step();
    m.step();
    REQUIRE(m.busy());

    // The free warp stays empty while the pending entry waits, however many
    // cycles pass and whatever stands on the fetch register.
    for (int i = 0; i < 3; i++) {
        m.present(a, 0x200, kFree);
        m.step();
        CHECK(m.busy());
        CHECK(m.occupancy(kFree) == 0);
    }

    // Freeing the pending entry's own warp releases it there.
    m.set_pop(kFull);
    m.step();
    m.idle(2);
    CHECK(!m.busy());
    CHECK(m.occupancy(kFree) == 0);
    CHECK(m.occupancy(kFull) == kDepth);
    m.set_pop(kFull);
    m.step();
    m.set_pop(kFull);
    m.step();
    REQUIRE(m.head0_valid(kFull));
    CHECK(m.head0(kFull).pc == 0x99u);
}

TEST_CASE("decode: the redirect lands in the cycle it is asserted",
          "[decode]") {
    Model m;

    const int kWarp = 5;
    const uint32_t a = i_type(1u, 1, 0, 5, kOpcOpImm);

    m.feed(a, 0x50, kWarp);
    m.feed(a, 0x54, kWarp);
    REQUIRE(m.occupancy(kWarp) == 2);

    // A ONE-CYCLE redirect pulse. The flush is combinational-backward, so it
    // applies at this cycle's edge; a registered slot anywhere on the path
    // would apply it one edge later, by which time the pulse is gone -- and
    // one more wrong-path instruction would have been enrolled.
    m.set_redirect(kWarp);
    m.step();
    CHECK(m.occupancy(kWarp) == 0);
    CHECK(!m.full(kWarp));

    // And the flush does not persist: an entry enrolled on the NEXT cycle
    // survives, which a one-cycle-late registered flush would have killed.
    m.feed(a, 0x58, kWarp);
    CHECK(m.occupancy(kWarp) == 1);
    CHECK(m.head0(kWarp).pc == 0x58u);
    m.idle(2);
    CHECK(m.occupancy(kWarp) == 1);

    // The same for the pending slot: a redirect drops a pending entry of its
    // own warp in the cycle it is asserted, so busy_q falls at that edge.
    m.reset();
    for (int i = 0; i < kDepth; i++) m.feed(a, 0x40 + 4 * i, kWarp);
    m.present(a, 0x100, kWarp);
    m.step();
    m.step();
    REQUIRE(m.busy());
    m.set_redirect(kWarp);
    m.step();
    CHECK(!m.busy());
    CHECK(m.occupancy(kWarp) == 0);

    // A word belonging to the redirected warp leaves no entry behind, and the
    // mask has two halves. (a) A word doomed in the cycle it STANDS is masked
    // by its producer on `fd_live` and never enters the rank at all.
    m.feed(a, 0x60, kWarp);
    REQUIRE(m.occupancy(kWarp) == 1);
    m.present(a, 0x64, kWarp, /*live=*/false);
    m.set_redirect(kWarp);
    m.step();
    CHECK(m.occupancy(kWarp) == 0);
    m.idle(3);
    CHECK(m.occupancy(kWarp) == 0);

    // (b) A word already IN the rank when the redirect fires is dropped there,
    // in the cycle the one-hot stands -- the rank's own doom test, which is
    // what the producer's mask cannot cover.
    m.feed(a, 0x68, kWarp);
    REQUIRE(m.occupancy(kWarp) == 1);
    m.present(a, 0x6C, kWarp);
    m.step();
    m.set_redirect(kWarp);
    m.step();
    CHECK(m.occupancy(kWarp) == 0);
    m.idle(3);
    CHECK(m.occupancy(kWarp) == 0);

    // The drop has to happen at the RANK, not only at the buffer's flush: when
    // the redirected warp's buffer is full, an undropped entry would be
    // captured by the pending slot, survive the flush that empties the buffer,
    // and be pushed into the refilled warp a few cycles later -- a wrong-path
    // instruction enrolled after its own redirect.
    m.reset();
    for (int i = 0; i < kDepth; i++) m.feed(a, 0x70 + 4 * i, kWarp);
    REQUIRE(m.full(kWarp));
    m.present(a, 0x80, kWarp);
    m.step();
    m.set_redirect(kWarp);
    m.step();
    CHECK(!m.busy());
    CHECK(m.occupancy(kWarp) == 0);
    m.idle(3);
    CHECK(!m.busy());
    CHECK(m.occupancy(kWarp) == 0);
}

TEST_CASE("decode: a redirect touches only the warp it names", "[decode]") {
    Model m;

    const uint32_t a = i_type(1u, 1, 0, 5, kOpcOpImm);
    const int kA = 2;
    const int kB = 7;

    // Two warps hold entries and warp A additionally holds the pending slot.
    m.feed(a, 0x60, kB);
    m.feed(a, 0x64, kB);
    for (int i = 0; i < kDepth; i++) m.feed(a, 0x40 + 4 * i, kA);
    m.present(a, 0x100, kA);
    m.step();
    m.step();
    REQUIRE(m.busy());
    REQUIRE(m.occupancy(kB) == 2);

    // A redirect naming B leaves A's buffer and A's pending entry alone.
    m.set_redirect(kB);
    m.step();
    CHECK(m.occupancy(kB) == 0);
    CHECK(m.busy());
    CHECK(m.occupancy(kA) == kDepth);

    // And a redirect naming a third warp disturbs neither.
    m.set_redirect(4);
    m.step();
    CHECK(m.busy());
    CHECK(m.occupancy(kA) == kDepth);
    CHECK(m.occupancy(kB) == 0);

    // A fetch word for B survives a redirect naming A -- one cycle later, not
    // in the redirect cycle itself. A's entry is pending as the cycle opens, so
    // `busy_q` stands and decode consumes nothing whatever the redirect frees;
    // a fetch stage honouring that stall HOLDS B's word rather than replacing
    // it (§4.2 decode backpressure), so the word is not lost. Enrolling it here
    // would enrol it a second time when the holding stage re-presents it.
    m.present(a, 0x70, kB);
    m.set_redirect(kA);
    REQUIRE(m.busy());
    m.step();
    CHECK(m.occupancy(kB) == 0);      // not consumed in the stalled cycle
    CHECK(m.occupancy(kA) == 0);      // A's buffer flushed, its entry dropped
    CHECK(!m.busy());                 // and the slot freed at that same edge

    // The held word, presented again by the still-conforming fetch stage, is
    // taken on this edge -- the stall is gone and nothing else has changed --
    // and enrolled on the next.
    m.present(a, 0x70, kB);
    m.step();
    m.step();
    CHECK(m.occupancy(kB) == 1);
    CHECK(m.head0(kB).pc == 0x70u);
    CHECK(m.occupancy(kA) == 0);
    CHECK(!m.busy());

    // Exactly once: with the register idle afterwards no second copy appears,
    // so the word crossed the stalled cycle without being duplicated by it.
    m.idle(3);
    CHECK(m.occupancy(kB) == 1);
    CHECK(m.head0(kB).pc == 0x70u);
    CHECK(!m.head1_valid(kB));
    CHECK(m.occupancy(kA) == 0);
    CHECK(!m.busy());
}

TEST_CASE("decode: a push and a pop compose in one edge, and a flush beats "
          "both", "[decode]") {
    Model m;

    const int kWarp = 0;
    const uint32_t a = i_type(1u, 1, 0, 5, kOpcOpImm);

    m.feed(a, 0x10, kWarp);
    m.feed(a, 0x14, kWarp);
    REQUIRE(m.occupancy(kWarp) == 2);

    // Pop and push in the same cycle: the shift frees a slot and the push
    // lands in it, so the occupancy is unchanged and the order is preserved.
    // The push is the RANK's, so the pop is presented on the rank's cycle.
    m.present(a, 0x18, kWarp);
    m.step();
    m.set_pop(kWarp);
    m.step();
    CHECK(m.occupancy(kWarp) == 2);
    CHECK(m.head0(kWarp).pc == 0x14u);
    CHECK(m.head1(kWarp).pc == 0x18u);

    // The same on an empty buffer: the pop finds one entry, the push replaces
    // it, and the new entry is the head.
    m.set_pop(kWarp);
    m.step();
    REQUIRE(m.occupancy(kWarp) == 1);
    m.present(a, 0x1C, kWarp);
    m.step();
    m.set_pop(kWarp);
    m.step();
    CHECK(m.occupancy(kWarp) == 1);
    CHECK(m.head0(kWarp).pc == 0x1Cu);

    // A flush in the same cycle as a push and a pop discards all three, and
    // the staged entry the push came from with them: the redirect means every
    // instruction the warp holds is wrong-path, and the entry decode was about
    // to push came from the same wrong path.
    m.feed(a, 0x20, kWarp);
    REQUIRE(m.occupancy(kWarp) == 2);
    m.present(a, 0x24, kWarp);
    m.step();
    m.set_pop(kWarp);
    m.set_redirect(kWarp);
    m.step();
    CHECK(m.occupancy(kWarp) == 0);
    CHECK(!m.busy());
    // ... and it is gone, not merely late.
    m.idle(3);
    CHECK(m.occupancy(kWarp) == 0);
    CHECK(!m.busy());
}

TEST_CASE("decode: the head face advances by exactly one per pop", "[decode]") {
    Model m;

    // The producer contract the issue stage is built on: whatever stands at
    // hd1 on the cycle a pop pulses stands at hd0 on the next cycle. A face
    // that skipped or repeated an entry here would break the scheduler's
    // two-deep eligibility pair rather than merely slow it down.
    const int kWarp = 3;
    const uint32_t addi = i_type(1u, 1, 0, 5, kOpcOpImm);

    std::vector<uint32_t> want;
    std::vector<uint32_t> got;
    uint32_t pc = 0x1000;

    // Sustained push-and-pop on one warp: every cycle presents a word and pops
    // the head once the buffer has filled.
    for (int cycle = 0; cycle < 40; cycle++) {
        const bool push = (cycle < 24);
        const bool pop = (cycle >= 2) && m.head0_valid(kWarp);
        uint32_t hd1_pc = 0;
        bool hd1_v = false;

        m.idle_inputs();
        if (push && !m.full(kWarp) && !m.busy()) {
            m.present(addi, pc, kWarp);
            want.push_back(pc);
            pc += 4;
        }
        if (pop) {
            m.set_pop(kWarp);
            got.push_back(m.head0(kWarp).pc);
            hd1_v = m.head1_valid(kWarp);
            if (hd1_v) hd1_pc = m.head1(kWarp).pc;
        }
        m.step();
        if (pop && hd1_v) {
            REQUIRE(m.head0_valid(kWarp));
            CHECK(m.head0(kWarp).pc == hd1_pc);
        }
    }

    // Drain whatever is left -- the rank and the pending slot included, which
    // is why the loop runs until BOTH the face and the stall bit are clear --
    // then compare the popped sequence against the pushed one: same order, no
    // loss, no duplication.
    m.idle(2);
    for (int i = 0; i < 16 && (m.head0_valid(kWarp) || m.busy()); i++) {
        if (m.head0_valid(kWarp)) {
            m.set_pop(kWarp);
            got.push_back(m.head0(kWarp).pc);
        }
        m.step();
    }
    CHECK(got == want);
}

namespace {

// A conforming fetch stage (§4.2 "Decode backpressure"): it presents one word
// per cycle and HOLDS its output register for any cycle in which `busy_q`
// stood, because decode consumes no word on such a cycle.
struct FetchWord {
    uint32_t instr;
    uint32_t pc;
    int warp;
};

// Drives `stream` into the DUT through that protocol, popping one warp whose
// head is valid every `pop_period` cycles, and returns the sequence of PCs
// each warp popped. With `redirect_warp` named, the ALU's redirect is pulsed
// at it in exactly the cycles the corner needs -- `busy_q` standing and a word
// of ANOTHER warp on the held register -- and the protocol gains its other
// §4.2 obligation: a redirect invalidates the in-flight fetch register, so a
// word of the redirected warp is discarded rather than held.
std::map<int, std::vector<uint32_t>> run_stream(
    Model& m, const std::vector<FetchWord>& stream, int pop_period,
    int redirect_warp = -1, int* redirect_count = nullptr) {
    std::map<int, std::vector<uint32_t>> popped;
    size_t next = 0;
    bool have = false;
    int scan_ptr = 0;
    FetchWord cur{0, 0, 0};

    const int cycles = static_cast<int>(stream.size()) * 8 + 64;
    for (int cycle = 0; cycle < cycles; cycle++) {
        if (!have && next < stream.size()) {
            cur = stream[next++];
            have = true;
        }
        m.idle_inputs();
        const bool redirect = redirect_warp >= 0 && m.busy() && have &&
                              cur.warp != redirect_warp;
        // A word of the redirected warp is doomed at the register: §4.2's
        // "the in-flight fetch register is invalidated", which the producer
        // expresses by clearing `fd_live`.
        const bool doomed = redirect && cur.warp == redirect_warp;
        if (have) m.present(cur.instr, cur.pc, cur.warp, /*live=*/!doomed);
        if (redirect) {
            m.set_redirect(redirect_warp);
            if (redirect_count != nullptr) (*redirect_count)++;
        }

        // The consumer scans from a pointer it advances PAST the warp it just
        // popped -- §4.3's own loose round-robin. A scan start keyed on the
        // cycle instead would find the lower-numbered of two adjacent
        // populated warps on seven starts in eight, starve its neighbour into
        // permanent fullness, and hand the pending slot to that neighbour
        // rather than to the warp the stream feeds hardest.
        int pop_warp = -1;
        if (cycle % pop_period == 0) {
            for (int i = 0; i < kNumWarps; i++) {
                const int w = (scan_ptr + i) % kNumWarps;
                if (m.head0_valid(w) && !(redirect && w == redirect_warp)) {
                    pop_warp = w;
                    break;
                }
            }
            if (pop_warp >= 0) scan_ptr = (pop_warp + 1) % kNumWarps;
        }
        if (pop_warp >= 0) {
            m.set_pop(pop_warp);
            popped[pop_warp].push_back(m.head0(pop_warp).pc);
        }

        const bool was_busy = m.busy();
        m.step();

        if (have && doomed) {
            have = false;   // the redirect invalidated the fetch register
        } else if (have && !was_busy) {
            have = false;   // decode took the word into its rank this cycle
        }
    }
    return popped;
}

// Every face the unit exports, sampled at one instant. The head payloads are
// read only where the face declares them valid; elsewhere they are whatever
// the buffer last held and carry no contract.
struct Faces {
    int occ[kNumWarps];
    bool full_v[kNumWarps];
    bool hd0v[kNumWarps];
    bool hd1v[kNumWarps];
    uint32_t hd0pc[kNumWarps];
    uint32_t hd1pc[kNumWarps];
    bool busy;
};

Faces sample(Model& m) {
    Faces f{};
    for (int w = 0; w < kNumWarps; w++) {
        f.occ[w] = m.occupancy(w);
        f.full_v[w] = m.full(w);
        f.hd0v[w] = m.head0_valid(w);
        f.hd1v[w] = m.head1_valid(w);
        f.hd0pc[w] = f.hd0v[w] ? m.head0(w).pc : 0u;
        f.hd1pc[w] = f.hd1v[w] ? m.head1(w).pc : 0u;
    }
    f.busy = m.busy();
    return f;
}

void expect_same_faces(const Faces& with_word, const Faces& without_word) {
    CHECK(with_word.busy == without_word.busy);
    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w);
        CHECK(with_word.occ[w] == without_word.occ[w]);
        CHECK(with_word.full_v[w] == without_word.full_v[w]);
        CHECK(with_word.hd0v[w] == without_word.hd0v[w]);
        CHECK(with_word.hd1v[w] == without_word.hd1v[w]);
        CHECK(with_word.hd0pc[w] == without_word.hd0pc[w]);
        CHECK(with_word.hd1pc[w] == without_word.hd1pc[w]);
    }
}

// Brings the DUT to the stalled state the invariant is about: `pend`'s buffer
// is full and one further word of its own has been refused into the pending
// slot, so `busy_q` stands. `other` is left holding `other_fill` entries, so
// the fetch register's warp can be swept full or with room.
void arm_stalled(Model& m, int pend, int other, int other_fill) {
    const uint32_t a = i_type(1u, 1, 0, 5, kOpcOpImm);
    m.reset();
    if (other != pend) {
        for (int i = 0; i < other_fill; i++) m.feed(a, 0x300 + 4 * i, other);
    }
    for (int i = 0; i < kDepth; i++) m.feed(a, 0x40 + 4 * i, pend);
    m.present(a, 0x100, pend);
    m.step();
    m.step();
    REQUIRE(m.busy());
}

// Arms that state and steps one stalled cycle under the named redirect
// (`rdr < 0` for none), with the fetch register either presenting a word for
// `fetch_warp` or invalid, and returns the faces the edge leaves behind.
Faces step_stalled(Model& m, int pend, int fetch_warp, int fill, int rdr,
                   bool present_word) {
    const uint32_t a = i_type(1u, 1, 0, 5, kOpcOpImm);
    arm_stalled(m, pend, fetch_warp, fill);
    if (present_word) m.present(a, 0x700, fetch_warp);
    if (rdr >= 0) m.set_redirect(rdr);
    REQUIRE(m.busy());
    m.step();
    // Settle before sampling: a word wrongly taken into the RANK is invisible
    // on every exported face for one more cycle, so the counterfactual has to
    // be read after the rank has had the chance to push it.
    m.idle(2);
    return sample(m);
}

}  // namespace

TEST_CASE("decode: a stalled fetch stream loses and duplicates nothing",
          "[decode]") {
    Model m;

    // Backpressure only exists to keep instructions from being lost, and the
    // registered `busy_q` only works if decode consumes nothing while it
    // stands: a word consumed during a stalled cycle is presented again by the
    // still-stalled fetch stage and enrolled twice, and the warp executes it
    // twice.
    std::vector<FetchWord> stream;
    const uint32_t addi = i_type(1u, 1, 0, 5, kOpcOpImm);
    uint32_t pc = 0x2000;
    // A heavily skewed mix: warp 1 takes most of the words, so its buffer
    // fills and the pending slot is occupied nearly all the time.
    for (int i = 0; i < 48; i++) {
        const int warp = (i % 4 == 0) ? 2 : 1;
        stream.push_back({addi, pc, warp});
        pc += 4;
    }

    const auto popped = run_stream(m, stream, /*pop_period=*/5);

    for (int w = 0; w < kNumWarps; w++) {
        std::vector<uint32_t> want;
        for (const FetchWord& f : stream) {
            if (f.warp == w) want.push_back(f.pc);
        }
        std::vector<uint32_t> got;
        auto it = popped.find(w);
        if (it != popped.end()) got = it->second;
        // Everything that was popped must be a prefix of what was pushed, in
        // order and without repeats; anything still resident is the tail.
        INFO("warp " << w);
        REQUIRE(got.size() <= want.size());
        for (size_t i = 0; i < got.size(); i++) {
            CHECK(got[i] == want[i]);
        }
    }
}

// A pull gated on the pending entry's SURVIVAL rather than its presence would
// consume a fetch word in the cycle a redirect drops that entry -- a cycle
// whose `busy_q` fetch has already read as set. The fetch stage holds the same
// word into the next cycle, where decode enrols it a SECOND time and the warp
// executes it twice. §4.2 requires the opposite ("no new instruction is
// fetched ... until the decode stage commits the pending instruction"), which
// is decode's own rule that it pulls no fetch word while the pending slot is
// occupied, whatever else happens in the stalled cycle.
TEST_CASE("decode: a redirect does not duplicate another warp's fetch word",
          "[decode]") {
    Model m;

    // The corner the stall rule has to survive: a redirect drops the pending
    // entry, freeing the push path in a cycle in which `busy_q` still stands.
    // The duplicate executes twice on the committed path.
    const int kBlocked = 1;   // the warp whose buffer is full and redirected
    const int kOther = 2;     // the warp whose word stands on the register
    const uint32_t addi = i_type(1u, 1, 0, 5, kOpcOpImm);

    for (int i = 0; i < kDepth; i++) m.feed(addi, 0x40 + 4 * i, kBlocked);
    REQUIRE(m.full(kBlocked));

    // Refuse one word of the blocked warp so the pending slot is occupied.
    m.present(addi, 0x100, kBlocked);
    m.step();
    m.step();
    REQUIRE(m.busy());

    // The redirect cycle: a word of the OTHER warp stands on the fetch
    // register while the redirect names the blocked warp.
    m.present(addi, 0x200, kOther);
    m.set_redirect(kBlocked);
    REQUIRE(m.busy());
    m.step();

    // A conforming fetch stage held its word across that stalled cycle, so it
    // stands again now, and reaches the buffer a rank cycle later.
    m.present(addi, 0x200, kOther);
    m.step();
    m.step();

    INFO("hd0 pc = " << std::hex << m.head0(kOther).pc);
    CHECK(m.occupancy(kOther) == 1);
    CHECK(m.head0(kOther).pc == 0x200u);
    CHECK(!m.head1_valid(kOther));

    // And the word is not merely late: nothing further is presented, so a
    // second copy would have to appear from the register the stalled cycle
    // was supposed to leave untouched.
    m.idle(3);
    CHECK(m.occupancy(kOther) == 1);
    CHECK(!m.head1_valid(kOther));
}

TEST_CASE("decode: a cycle in which busy_q stood consumes no fetch word",
          "[decode]") {
    // THE HANDSHAKE INVARIANT, standalone. The pull and the exported stall are
    // the same bit, so a producer that holds its word whenever `busy_q` stands
    // can never have that word enrolled twice -- and that must hold whatever
    // else happens inside the stalled cycle, because the producer settled its
    // decision from the flop before any of it. It is the whole of what a
    // producer driving this face may rely on, so it has to hold for a fetch
    // stage that tracks its own instructions in flight and for a generator
    // that tracks nothing.
    //
    // The check is a counterfactual pair: the same armed state, stepped once
    // with a word on the fetch register and once with the register invalid,
    // must leave every exported face identical. A pull gated on anything
    // narrower than `busy_q` -- the pending entry's SURVIVAL, say, which a
    // redirect naming its warp ends mid-cycle -- separates the two arms.
    Model m;

    const int kPend = 1;      // the warp holding the pending entry
    const int kSpare = 5;     // named by a redirect but otherwise untouched

    for (int fetch_warp : {kPend, 4, 6}) {
        // The word's own warp full or with room: a pull would land in the
        // buffer in one case and in the freed pending slot in the other.
        for (int fill : {0, kDepth}) {
            for (int rdr : {-1, kPend, fetch_warp, kSpare}) {
                INFO("fetch warp " << fetch_warp << ", fill " << fill
                                   << ", redirect " << rdr);
                const Faces with_word =
                    step_stalled(m, kPend, fetch_warp, fill, rdr, true);
                const Faces without_word =
                    step_stalled(m, kPend, fetch_warp, fill, rdr, false);
                expect_same_faces(with_word, without_word);

                if (rdr == kPend) {
                    // The arms do not agree merely because the cycle was
                    // inert: this redirect really did drop the pending entry
                    // and free the push path the word could have taken.
                    CHECK(!with_word.busy);
                    CHECK(with_word.occ[kPend] == 0);
                } else {
                    // And where it did not, the slot is still held -- the
                    // sweep spans both sides of the pending entry's fate.
                    CHECK(with_word.busy);
                }
            }
        }
    }
}

TEST_CASE("decode: a redirected stream loses and duplicates nothing",
          "[decode]") {
    Model m;

    // The stalled-cycle corner sustained over a long run rather than staged
    // once: warp 1 is heavy enough to keep the pending slot occupied nearly
    // always, and the redirect that periodically drops that pending entry
    // frees the push path in cycles whose `busy_q` the fetch stage has already
    // read as set. Warp 2's words ride through those cycles on the held fetch
    // register, and a consumer disagreeing with the producer about them shows
    // up as an entry enrolled twice.
    std::vector<FetchWord> stream;
    const uint32_t addi = i_type(1u, 1, 0, 5, kOpcOpImm);
    uint32_t pc = 0x2000;
    for (int i = 0; i < 120; i++) {
        // Two of every three words go to warp 1, which is what keeps its
        // buffer full and its entry pending; the third rides the stalled
        // cycles, so a busy stretch begins with a warp-2 word often enough to
        // reach the corner many times over the run.
        const int warp = (i % 3 == 2) ? 2 : 1;
        stream.push_back({addi, pc, warp});
        pc += 4;
    }

    int corner_cycles = 0;
    const auto popped = run_stream(m, stream, /*pop_period=*/5,
                                   /*redirect_warp=*/1, &corner_cycles);
    // The stimulus really did reach the corner, repeatedly.
    CHECK(corner_cycles >= 4);

    // Warp 2 is never redirected, so its words are neither discarded at the
    // register nor flushed from the buffer: what it popped must be an exact
    // in-order prefix of what was presented for it, with the rest resident.
    std::vector<uint32_t> want;
    for (const FetchWord& f : stream) {
        if (f.warp == 2) want.push_back(f.pc);
    }
    std::vector<uint32_t> got;
    auto it = popped.find(2);
    if (it != popped.end()) got = it->second;
    REQUIRE(got.size() <= want.size());
    for (size_t i = 0; i < got.size(); i++) {
        INFO("index " << i);
        CHECK(got[i] == want[i]);
    }
    CHECK(!got.empty());   // the run really did enrol warp 2's words

    // Warp 1's entries are legitimately discarded by its own redirects, so
    // only its ORDER is contracted -- and PCs ascend in the stream, so a word
    // enrolled twice would surface as a repeated or receding PC.
    auto it1 = popped.find(1);
    REQUIRE(it1 != popped.end());
    const std::vector<uint32_t>& seq = it1->second;
    CHECK(!seq.empty());
    for (size_t i = 1; i < seq.size(); i++) {
        INFO("index " << i);
        CHECK(seq[i] > seq[i - 1]);
    }
}

TEST_CASE("decode: reset clears every buffer and the pending slot",
          "[decode]") {
    Model m;

    // Post-reset state: no warp presents a head, none reports full, and the
    // stall bit is clear -- a fetch stage coming out of reset must not see a
    // stall, and the scheduler must not see a stale entry.
    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w);
        CHECK(!m.head0_valid(w));
        CHECK(!m.head1_valid(w));
        CHECK(!m.full(w));
    }
    CHECK(!m.busy());

    // No spurious activity while nothing is presented.
    m.idle(4);
    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w);
        CHECK(!m.head0_valid(w));
        CHECK(!m.full(w));
    }
    CHECK(!m.busy());

    // Reset from a loaded state clears everything, pending slot included.
    const uint32_t addi = i_type(1u, 1, 0, 5, kOpcOpImm);
    for (int i = 0; i < kDepth; i++) m.feed(addi, 0x10 + 4 * i, 6);
    m.feed(addi, 0x30, 0);
    m.present(addi, 0x40, 6);
    m.step();
    m.step();
    REQUIRE(m.busy());
    REQUIRE(m.full(6));

    m.reset();
    for (int w = 0; w < kNumWarps; w++) {
        INFO("warp " << w);
        CHECK(!m.head0_valid(w));
        CHECK(!m.head1_valid(w));
        CHECK(!m.full(w));
    }
    CHECK(!m.busy());
}
