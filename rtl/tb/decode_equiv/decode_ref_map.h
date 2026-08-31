// The REFERENCE MAPPING between the simulator's `gpu_sim::DecodedInstruction`
// and the RTL's `issue_pkg::ib_entry_t` — the explicit statement of what
// "the decoder and the golden model agree" means, field by field.
//
// The two shapes are not the same object. `DecodedInstruction` is a decode
// RESULT the functional model interprets: it carries a type enum, per-class
// operation enums, a source COUNT the scoreboard consults, and separate
// `imm` / `tmem_row` / `csr_addr` / `sfu_func_id` slots. `ib_entry_t` is a
// hardware RECORD: a unit id, one packed unit-local `op`, two unconditional
// source-register addresses, one immediate, and fifteen pre-decoded class
// flags. Equivalence is therefore a translation, and the translation itself
// has to be written down — that is this file. Each rule below carries the
// reason it is the rule.
//
// ---------------------------------------------------------------------
// THE FOUR STRUCTURAL RULES
//
// 1. UNIT. `dispatch_pkg::exec_unit_e` mirrors `ExecUnit` by value, with one
//    exception: an illegal instruction leaves the sim's `target_unit` at
//    `ExecUnit::NONE` (value 8), which does not fit the 3-bit RTL field.
//    Decode routes those to `UNIT_SYSTEM`, where `is_invalid` is consumed at
//    issue and no unit is ever reached.
//
// 2. SOURCES. `ib_entry_t` has no source-count field — the scoreboard reads
//    `rs1` and `rs2` unconditionally and excludes only x0 — so every field
//    position that is really immediate bits must read x0, or it manufactures
//    a RAW dependency on a register nothing writes. The expected values are
//    therefore driven by the sim's `num_src_regs`: 0 sources means both x0,
//    1 means rs2 is x0, 2 means both are the encoded fields. TMMA is the one
//    form whose second source is not an encoded source field: the field mux
//    is decode-side, so `rs2` carries the rd-field register (the sim's
//    `decode()` has already written that into `d.rs2`).
//
// 3. THE ILLEGAL ENTRY IS A FIXED VECTOR, not a translation. The RTL writes
//    the whole illegal entry in one place: SYSTEM / `SYS_OP_INVALID`,
//    `has_rd` 0, both sources x0, `imm` 0, every class flag but `is_invalid`
//    clear. The sim's illegal arms are reached by falling out of a
//    partially-filled case, so a `DecodedInstruction` with
//    `type == INVALID` can still carry a target unit, a set `has_rd`, a
//    source count and an immediate left behind by the arm it entered. THAT
//    RESIDUE IS NOT THE REFERENCE: nothing reads any of it once the type is
//    INVALID, and the RTL's fixed vector is what the scoreboard and the
//    issue stage actually require. The mapping compares against the fixed
//    vector.
//
// 4. IMMEDIATES. The RTL keeps one 32-bit `imm`; the sim splits unsigned
//    12-bit quantities into `tmem_row` and leaves `imm` untouched for them.
//    So for the TMEM-row forms (TMMA, TMEMRD, TMEMZ, TMEMLD) and for
//    TMEMBASE's base, the expected `imm` is the ZERO-EXTENDED `tmem_row`;
//    for TWAIT/CPWAIT thresholds it is the sim's already zero-extended
//    `imm`; for shift-immediates the sim has already masked the shamt to 5
//    bits; everything else is the sim's sign-extended `imm` verbatim. CSR's
//    `imm` is 0 on both sides — the identity register rides `op[1:0]`.
//
// ---------------------------------------------------------------------
// DON'T-CARES IN `op` (asserted on NOTHING, deliberately)
//
// `op` is a unit-local field: only the bits the target unit reads carry
// meaning, and `dispatch_pkg` documents which those are per unit. The
// mapping returns a CARE MASK alongside the expected value and the
// comparison applies it, so the gate pins the contract rather than an
// incidental encoding. Two groups are excluded:
//
//   - `op[4]` for LUI and AUIPC. The ALU's LUI/AUIPC functions select the
//     pass path (`imm`, `pc + imm`) outright and never consult the
//     second-source bit, so its value is meaningless for those two
//     functions. The RTL sets it to 1 (naming the immediate as the second
//     source); nothing is asserted about it here.
//
//   - Every slice `dispatch_pkg` marks "unused (zero at issue)" — MULTIPLY
//     and DIVIDE `op[9:2]`, LDST and SFU `op[9:5]`, TENSOR and SYSTEM
//     `op[9:3]` — plus the class-internal bits no ALU class reads (ARITH's
//     `op[7:5]`, BRANCH's `op[3:0]`, JUMP's `op[6:5]` and `op[3:0]`,
//     SPECIAL's `op[7]` and `op[3:0]` for the non-CSR sub-ops). Both sides
//     write zeros there today; the mask says the agreement is not required.
//
// COPY is the exception: `dispatch_pkg` pins its entire field to zero
// (one member, nothing to select), so the whole 10 bits are cared about.
#pragma once

#include <cstdint>

#include "gpu_sim/decoder.h"
#include "gpu_sim/types.h"
#include "issue_tb_common.h"

namespace decode_equiv {

// ---- dispatch_pkg constants, restated by value -----------------------------
// The package layer is not visible to C++; these are the same values the
// RTL's localparams carry and move with them.
constexpr uint32_t kAluClsArith = 0;
constexpr uint32_t kAluClsBranch = 1;
constexpr uint32_t kAluClsJump = 2;
constexpr uint32_t kAluClsSpecial = 3;

constexpr uint32_t kAluSpTmemrd = 0;
constexpr uint32_t kAluSpJoin = 1;
constexpr uint32_t kAluSpCsr = 2;

// ALU function codes 0-9 are the sim's AluOp by value; 10/11 extend it with
// the two U-type producers, which have no AluOp of their own.
constexpr uint32_t kAluFnLui = 10;
constexpr uint32_t kAluFnAuipc = 11;

constexpr uint32_t kSysBarrier = 0;
constexpr uint32_t kSysTwait = 1;
constexpr uint32_t kSysCpwait = 2;
constexpr uint32_t kSysTmembase = 3;
constexpr uint32_t kSysEcall = 4;
constexpr uint32_t kSysEbreak = 5;
constexpr uint32_t kSysInvalid = 6;
constexpr uint32_t kSysGbarrier = 7;

constexpr uint32_t kTnOpTmma = 0;
constexpr uint32_t kTnOpTmemld = 1;
constexpr uint32_t kTnOpTmemz = 2;

constexpr uint32_t kSfuVTlookup = 0;
constexpr uint32_t kSfuVSfu = 1;

// ---- `op` care masks, one per field map (header) ---------------------------
constexpr uint32_t kOpCareArith = 0x31Fu;    // class, second-source, function
constexpr uint32_t kOpCareUpper = 0x30Fu;    // ARITH minus op[4]: LUI/AUIPC
constexpr uint32_t kOpCareBranch = 0x3F0u;   // class, prediction, condition
constexpr uint32_t kOpCareJump = 0x390u;     // class, prediction, is-JALR
constexpr uint32_t kOpCareSpecial = 0x370u;  // class, sub-op
constexpr uint32_t kOpCareCsr = 0x377u;      // ... plus the 3-bit CSR id
constexpr uint32_t kOpCareMuldiv = 0x003u;   // the variant
constexpr uint32_t kOpCareLdst = 0x01Fu;     // size, unsigned, store, shared
constexpr uint32_t kOpCareSfu = 0x01Fu;      // variant + function id
constexpr uint32_t kOpCareTensor = 0x007u;   // form + tmma_hi
constexpr uint32_t kOpCareSystem = 0x007u;   // the class code
constexpr uint32_t kOpCareCopy = 0x3FFu;     // pinned zero in full

// The expected entry plus the `op` bits that carry meaning for its unit.
struct Reference {
    issue_tb::Entry entry;
    uint32_t op_care = 0x3FFu;
};

// Assemble an ALU-class `op`: class, prediction bit, the three-bit middle
// field (branch condition / second-source select / SPECIAL sub-op), and the
// four-bit low field (ARITH function, CSR id).
inline uint32_t alu_op_word(uint32_t cls, uint32_t pred, uint32_t mid,
                            uint32_t low) {
    return (cls << 8) | (pred << 7) | (mid << 4) | low;
}

// The RV32I funct3 each BranchOp was decoded from — `op[6:4]` is that funct3
// verbatim (BEQ 000, BNE 001, BLT 100, BGE 101, BLTU 110, BGEU 111).
inline uint32_t branch_funct3(gpu_sim::BranchOp op) {
    switch (op) {
        case gpu_sim::BranchOp::BEQ: return 0x0u;
        case gpu_sim::BranchOp::BNE: return 0x1u;
        case gpu_sim::BranchOp::BLT: return 0x4u;
        case gpu_sim::BranchOp::BGE: return 0x5u;
        case gpu_sim::BranchOp::BLTU: return 0x6u;
        case gpu_sim::BranchOp::BGEU: return 0x7u;
        default: return 0x2u;  // no legal branch decodes to a reserved funct3
    }
}

// The RV32I funct3 each MemOp was decoded from — LDST's `op[2:0]` is that
// funct3 verbatim (size in [1:0], the unsigned-load bit in [2]).
inline uint32_t mem_funct3(gpu_sim::MemOp op) {
    switch (op) {
        case gpu_sim::MemOp::LB: return 0x0u;
        case gpu_sim::MemOp::LH: return 0x1u;
        case gpu_sim::MemOp::LW: return 0x2u;
        case gpu_sim::MemOp::LBU: return 0x4u;
        case gpu_sim::MemOp::LHU: return 0x5u;
        case gpu_sim::MemOp::SB: return 0x0u;
        case gpu_sim::MemOp::SH: return 0x1u;
        case gpu_sim::MemOp::SW: return 0x2u;
        default: return 0x7u;  // no legal memory op decodes to a reserved size
    }
}

// The fixed illegal-instruction entry (structural rule 3). `rd` is the only
// field that still carries encoding: the RTL's default assign writes the rd
// FIELD on every path and the illegal override does not clear it, which is
// harmless because `has_rd` is 0.
inline Reference invalid_reference(uint32_t pc, uint32_t rd_field) {
    Reference r;
    r.entry = issue_tb::Entry();
    r.entry.pc = pc;
    r.entry.unit = dispatch_tb::Unit::kSystem;
    r.entry.op = kSysInvalid;
    r.entry.rd = rd_field;
    r.entry.is_invalid = true;
    r.op_care = kOpCareSystem;
    return r;
}

// Translate one decode result into the `ib_entry_t` the RTL must produce for
// the same instruction word at the same PC.
inline Reference reference(const gpu_sim::DecodedInstruction& d, uint32_t pc) {
    using gpu_sim::InstructionType;

    if (d.type == InstructionType::INVALID) {
        return invalid_reference(pc, d.rd);
    }

    Reference r;
    issue_tb::Entry& e = r.entry;
    e.pc = pc;
    e.rd = d.rd;
    e.has_rd = d.has_rd;

    // Rule 1: the unit enums mirror by value everywhere a legal instruction
    // can land (NONE is unreachable once the type is not INVALID).
    e.unit = static_cast<dispatch_tb::Unit>(static_cast<uint32_t>(d.target_unit));

    // Rule 2: sources by count, with TMMA's decode-side field mux.
    if (d.type == InstructionType::TMMA) {
        e.rs1 = d.rs1;
        e.rs2 = d.rs2;  // decode() has already routed the rd field here
    } else {
        e.rs1 = d.num_src_regs >= 1 ? d.rs1 : 0u;
        e.rs2 = d.num_src_regs >= 2 ? d.rs2 : 0u;
    }

    // Rule 4: one immediate. The default is the sim's own `imm`; the TMEM-row
    // forms take the zero-extended `tmem_row` the sim parked outside it.
    e.imm = static_cast<uint32_t>(d.imm);

    // The seventeen class flags, each the one-hot of its own decoded type
    // (issue_pkg.sv names the decode source of every one).
    e.is_barrier = d.type == InstructionType::BARRIER;
    e.is_gbarrier = d.type == InstructionType::GBARRIER;
    e.is_twait = d.type == InstructionType::TWAIT;
    e.is_cpwait = d.type == InstructionType::COPY_WAIT;
    e.is_tmembase = d.type == InstructionType::TMEMBASE;
    e.is_ebreak = d.type == InstructionType::EBREAK;
    e.is_invalid = false;
    e.is_ecall = d.type == InstructionType::ECALL;
    // The branch shadow: the three control transfers plus JOIN, which may
    // redirect on its stack pop. SETRPC only arms a reconvergence PC and is
    // NOT in the set.
    e.shadow_setting = d.type == InstructionType::BRANCH ||
                       d.type == InstructionType::JAL ||
                       d.type == InstructionType::JALR ||
                       d.type == InstructionType::JOIN;
    e.is_tensor_writer = d.type == InstructionType::TMMA ||
                         d.type == InstructionType::TMEM_LOAD ||
                         d.type == InstructionType::TMEM_ZERO;
    e.is_cpasync = d.type == InstructionType::COPY_ASYNC;
    e.is_cpshape = d.type == InstructionType::COPY_SHAPE;
    e.is_tmemrd = d.type == InstructionType::TMEM_READ;
    e.is_load = d.type == InstructionType::LOAD ||
                d.type == InstructionType::SHARED_LOAD;
    e.is_store = d.type == InstructionType::STORE ||
                 d.type == InstructionType::SHARED_STORE;
    e.is_shared = d.type == InstructionType::SHARED_LOAD ||
                  d.type == InstructionType::SHARED_STORE;

    const uint32_t alu_fn = static_cast<uint32_t>(d.alu_op);

    switch (d.type) {
        // ---- ALU, ARITH class ---------------------------------------------
        // op[4] names the second source: 0 = rs2 (R-type), 1 = the immediate.
        case InstructionType::ALU_R:
            e.op = alu_op_word(kAluClsArith, 0, 0, alu_fn);
            r.op_care = kOpCareArith;
            break;
        case InstructionType::ALU_I:
            e.op = alu_op_word(kAluClsArith, 0, 1, alu_fn);
            r.op_care = kOpCareArith;
            break;
        // LUI/AUIPC: op[4] is a don't-care at the unit (header).
        case InstructionType::LUI:
            e.op = alu_op_word(kAluClsArith, 0, 1, kAluFnLui);
            r.op_care = kOpCareUpper;
            break;
        case InstructionType::AUIPC:
            e.op = alu_op_word(kAluClsArith, 0, 1, kAluFnAuipc);
            r.op_care = kOpCareUpper;
            break;
        // FENCE, SETRPC and CPSHAPE all dispatch as an ARITH ADD with
        // has_rd = 0 — an issue slot that produces nothing.
        case InstructionType::SETRPC:
            // SETRPC additionally carries the issue-stage side-state flag the
            // reconvergence unit arms from (§2.6), which nothing downstream of
            // decode could otherwise tell from a FENCE.
            e.is_setrpc = true;
            e.op = alu_op_word(kAluClsArith, 0, 0,
                               static_cast<uint32_t>(gpu_sim::AluOp::ADD));
            r.op_care = kOpCareArith;
            break;
        case InstructionType::FENCE:
        case InstructionType::COPY_SHAPE:
            e.op = alu_op_word(kAluClsArith, 0, 0,
                               static_cast<uint32_t>(gpu_sim::AluOp::ADD));
            r.op_care = kOpCareArith;
            break;

        // ---- ALU, BRANCH class --------------------------------------------
        // Backward branches (a negative B-immediate) are predicted taken, and
        // the predicted target is always pc + imm.
        case InstructionType::BRANCH:
            e.predicted_taken = d.imm < 0;
            e.op = alu_op_word(kAluClsBranch, e.predicted_taken ? 1u : 0u,
                               branch_funct3(d.branch_op), 0);
            r.op_care = kOpCareBranch;
            break;

        // ---- ALU, JUMP class ----------------------------------------------
        // JAL is predicted taken, JALR fall-through; op[4] is the is-JALR bit.
        case InstructionType::JAL:
            e.predicted_taken = true;
            e.op = alu_op_word(kAluClsJump, 1, 0, 0);
            r.op_care = kOpCareJump;
            break;
        case InstructionType::JALR:
            e.predicted_taken = false;
            e.op = alu_op_word(kAluClsJump, 0, 1, 0);
            r.op_care = kOpCareJump;
            break;

        // ---- ALU, SPECIAL class -------------------------------------------
        case InstructionType::TMEM_READ:
            e.op = alu_op_word(kAluClsSpecial, 0, kAluSpTmemrd, 0);
            e.imm = d.tmem_row;  // rule 4: the raw zero-extended row
            r.op_care = kOpCareSpecial;
            break;
        case InstructionType::JOIN:
            e.op = alu_op_word(kAluClsSpecial, 0, kAluSpJoin, 0);
            r.op_care = kOpCareSpecial;
            break;
        case InstructionType::CSR:
            // The identity register's id is the CSR address's low three bits;
            // the value itself is a constant vector at the ALU, so the op
            // takes a writeback slot and no GPRF source. `imm` is 0.
            e.op = alu_op_word(kAluClsSpecial, 0, kAluSpCsr,
                               d.csr_addr & 0x7u);
            r.op_care = kOpCareCsr;
            break;

        // ---- MULTIPLY / DIVIDE --------------------------------------------
        // The variant is the RV32M funct3's low two bits, which is the sim's
        // MulDivOp modulo the product/division split the unit id already made.
        case InstructionType::MUL:
        case InstructionType::DIV:
            e.op = static_cast<uint32_t>(d.muldiv_op) & 0x3u;
            r.op_care = kOpCareMuldiv;
            break;

        // ---- LDST ----------------------------------------------------------
        // op[2:0] is the instruction's funct3 verbatim; op[3] marks a store
        // and op[4] the scratchpad path.
        case InstructionType::LOAD:
            e.op = mem_funct3(d.mem_op);
            r.op_care = kOpCareLdst;
            break;
        case InstructionType::STORE:
            e.op = 0x8u | mem_funct3(d.mem_op);
            r.op_care = kOpCareLdst;
            break;
        case InstructionType::SHARED_LOAD:
            // Word-only by §2.4: size 10, unsigned 0 — custom-2's own funct3
            // of 0x2 lands on exactly that pair through the same wire.
            e.op = 0x10u | 0x2u;
            r.op_care = kOpCareLdst;
            break;
        case InstructionType::SHARED_STORE:
            e.op = 0x10u | 0x8u | 0x2u;
            r.op_care = kOpCareLdst;
            break;

        // ---- SFU -----------------------------------------------------------
        case InstructionType::TLOOKUP:
            // The raw table read has no function id; the variant bit forces
            // the raw path before any descriptor is consulted.
            e.op = kSfuVTlookup;
            r.op_care = kOpCareSfu;
            break;
        case InstructionType::SFU:
            e.op = (static_cast<uint32_t>(d.sfu_func_id) << 1) | kSfuVSfu;
            r.op_care = kOpCareSfu;
            break;

        // ---- TENSOR --------------------------------------------------------
        // op[1:0] is the tensor op form by value and op[2] is tmma_hi, so the
        // command the issue stage assembles takes both as slices.
        case InstructionType::TMMA:
            e.op = (d.tmma_hi ? 0x4u : 0x0u) | kTnOpTmma;
            e.imm = d.tmem_row;
            r.op_care = kOpCareTensor;
            break;
        case InstructionType::TMEM_ZERO:
            e.op = kTnOpTmemz;
            e.imm = d.tmem_row;
            r.op_care = kOpCareTensor;
            break;
        case InstructionType::TMEM_LOAD:
            e.op = kTnOpTmemld;
            e.imm = d.tmem_row;
            r.op_care = kOpCareTensor;
            break;

        // ---- SYSTEM --------------------------------------------------------
        // Every member but ECALL is consumed at issue off its own class flag;
        // the class code exists so a SYSTEM entry names its own instruction.
        case InstructionType::BARRIER:
            e.op = kSysBarrier;
            r.op_care = kOpCareSystem;
            break;
        case InstructionType::GBARRIER:
            e.op = kSysGbarrier;
            r.op_care = kOpCareSystem;
            break;
        case InstructionType::TWAIT:
            e.op = kSysTwait;  // `imm` is the zero-extended wait threshold
            r.op_care = kOpCareSystem;
            break;
        case InstructionType::COPY_WAIT:
            e.op = kSysCpwait;
            r.op_care = kOpCareSystem;
            break;
        case InstructionType::TMEMBASE:
            e.op = kSysTmembase;
            e.imm = d.tmem_row;  // the base rides the same raw imm12 slot
            r.op_care = kOpCareSystem;
            break;
        case InstructionType::ECALL:
            e.op = kSysEcall;
            r.op_care = kOpCareSystem;
            break;
        case InstructionType::EBREAK:
            e.op = kSysEbreak;
            r.op_care = kOpCareSystem;
            break;

        // ---- COPY ----------------------------------------------------------
        case InstructionType::COPY_ASYNC:
            e.op = 0u;  // one member: the whole field is pinned zero
            r.op_care = kOpCareCopy;
            break;

        case InstructionType::INVALID:
            break;  // handled above
    }

    return r;
}

}  // namespace decode_equiv
