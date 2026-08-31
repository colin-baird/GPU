#include "gpu_sim/decoder.h"
#include "gpu_sim/isa.h"

namespace gpu_sim {

DecodedInstruction Decoder::decode(uint32_t instruction) {
    DecodedInstruction d;
    d.raw = instruction;

    uint32_t op = isa::opcode(instruction);
    d.rd  = static_cast<uint8_t>(isa::rd(instruction));
    d.rs1 = static_cast<uint8_t>(isa::rs1(instruction));
    d.rs2 = static_cast<uint8_t>(isa::rs2(instruction));

    uint32_t f3 = isa::funct3(instruction);
    uint32_t f7 = isa::funct7(instruction);

    switch (op) {

    // ---- R-type ALU / M-extension ----
    case isa::OP_ALU_R: {
        if (f7 == isa::FUNCT7_MULDIV) {
            // M-extension
            if (f3 <= isa::FUNCT3_MULHU) {
                d.type = InstructionType::MUL;
                d.target_unit = ExecUnit::MULTIPLY;
            } else {
                d.type = InstructionType::DIV;
                d.target_unit = ExecUnit::DIVIDE;
            }
            d.has_rd = true;
            d.num_src_regs = 2;
            switch (f3) {
                case isa::FUNCT3_MUL:    d.muldiv_op = MulDivOp::MUL;    break;
                case isa::FUNCT3_MULH:   d.muldiv_op = MulDivOp::MULH;   break;
                case isa::FUNCT3_MULHSU: d.muldiv_op = MulDivOp::MULHSU; break;
                case isa::FUNCT3_MULHU:  d.muldiv_op = MulDivOp::MULHU;  break;
                case isa::FUNCT3_DIV:    d.muldiv_op = MulDivOp::DIV;    break;
                case isa::FUNCT3_DIVU:   d.muldiv_op = MulDivOp::DIVU;   break;
                case isa::FUNCT3_REM:    d.muldiv_op = MulDivOp::REM;    break;
                case isa::FUNCT3_REMU:   d.muldiv_op = MulDivOp::REMU;   break;
            }
        } else {
            // Base ALU R-type — validate funct7
            d.type = InstructionType::ALU_R;
            d.target_unit = ExecUnit::ALU;
            d.has_rd = true;
            d.num_src_regs = 2;
            switch (f3) {
                case isa::FUNCT3_ADD_SUB:
                    if (f7 == isa::FUNCT7_BASE) d.alu_op = AluOp::ADD;
                    else if (f7 == isa::FUNCT7_ALT) d.alu_op = AluOp::SUB;
                    else d.type = InstructionType::INVALID;
                    break;
                case isa::FUNCT3_SLL:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::SLL;
                    break;
                case isa::FUNCT3_SLT:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::SLT;
                    break;
                case isa::FUNCT3_SLTU:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::SLTU;
                    break;
                case isa::FUNCT3_XOR:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::XOR;
                    break;
                case isa::FUNCT3_SRL_SRA:
                    if (f7 == isa::FUNCT7_BASE) d.alu_op = AluOp::SRL;
                    else if (f7 == isa::FUNCT7_ALT) d.alu_op = AluOp::SRA;
                    else d.type = InstructionType::INVALID;
                    break;
                case isa::FUNCT3_OR:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::OR;
                    break;
                case isa::FUNCT3_AND:
                    if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                    d.alu_op = AluOp::AND;
                    break;
            }
        }
        break;
    }

    // ---- I-type ALU ----
    case isa::OP_ALU_I: {
        d.type = InstructionType::ALU_I;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = true;
        d.num_src_regs = 1;
        d.imm = isa::imm_i(instruction);
        switch (f3) {
            case isa::FUNCT3_ADD_SUB: d.alu_op = AluOp::ADD;  break;  // ADDI
            case isa::FUNCT3_SLT:     d.alu_op = AluOp::SLT;  break;  // SLTI
            case isa::FUNCT3_SLTU:    d.alu_op = AluOp::SLTU; break;  // SLTIU
            case isa::FUNCT3_XOR:     d.alu_op = AluOp::XOR;  break;  // XORI
            case isa::FUNCT3_OR:      d.alu_op = AluOp::OR;   break;  // ORI
            case isa::FUNCT3_AND:     d.alu_op = AluOp::AND;  break;  // ANDI
            case isa::FUNCT3_SLL:
                if (f7 != isa::FUNCT7_BASE) { d.type = InstructionType::INVALID; break; }
                d.alu_op = AluOp::SLL;
                d.imm = d.imm & 0x1F;  // shamt
                break;
            case isa::FUNCT3_SRL_SRA:
                if (f7 == isa::FUNCT7_BASE) d.alu_op = AluOp::SRL;
                else if (f7 == isa::FUNCT7_ALT) d.alu_op = AluOp::SRA;
                else { d.type = InstructionType::INVALID; break; }
                d.imm = d.imm & 0x1F;  // shamt
                break;
        }
        break;
    }

    // ---- LUI ----
    case isa::OP_LUI:
        d.type = InstructionType::LUI;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = true;
        d.num_src_regs = 0;
        d.imm = isa::imm_u(instruction);
        break;

    // ---- AUIPC ----
    case isa::OP_AUIPC:
        d.type = InstructionType::AUIPC;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = true;
        d.num_src_regs = 0;
        d.imm = isa::imm_u(instruction);
        break;

    // ---- JAL ----
    case isa::OP_JAL:
        d.type = InstructionType::JAL;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = true;
        d.num_src_regs = 0;
        d.imm = isa::imm_j(instruction);
        break;

    // ---- JALR ----
    case isa::OP_JALR:
        if (f3 != 0) {
            d.type = InstructionType::INVALID;
            break;
        }
        d.type = InstructionType::JALR;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = true;
        d.num_src_regs = 1;
        d.imm = isa::imm_i(instruction);
        break;

    // ---- Branches ----
    case isa::OP_BRANCH:
        d.type = InstructionType::BRANCH;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = false;
        d.num_src_regs = 2;
        d.imm = isa::imm_b(instruction);
        switch (f3) {
            case isa::FUNCT3_BEQ:  d.branch_op = BranchOp::BEQ;  break;
            case isa::FUNCT3_BNE:  d.branch_op = BranchOp::BNE;  break;
            case isa::FUNCT3_BLT:  d.branch_op = BranchOp::BLT;  break;
            case isa::FUNCT3_BGE:  d.branch_op = BranchOp::BGE;  break;
            case isa::FUNCT3_BLTU: d.branch_op = BranchOp::BLTU; break;
            case isa::FUNCT3_BGEU: d.branch_op = BranchOp::BGEU; break;
            default: d.type = InstructionType::INVALID; break;
        }
        break;

    // ---- Loads ----
    case isa::OP_LOAD:
        d.type = InstructionType::LOAD;
        d.target_unit = ExecUnit::LDST;
        d.has_rd = true;
        d.num_src_regs = 1;
        d.imm = isa::imm_i(instruction);
        switch (f3) {
            case isa::FUNCT3_LB:  d.mem_op = MemOp::LB;  break;
            case isa::FUNCT3_LH:  d.mem_op = MemOp::LH;  break;
            case isa::FUNCT3_LW:  d.mem_op = MemOp::LW;  break;
            case isa::FUNCT3_LBU: d.mem_op = MemOp::LBU; break;
            case isa::FUNCT3_LHU: d.mem_op = MemOp::LHU; break;
            default: d.type = InstructionType::INVALID; break;
        }
        break;

    // ---- Stores ----
    case isa::OP_STORE:
        d.type = InstructionType::STORE;
        d.target_unit = ExecUnit::LDST;
        d.has_rd = false;
        d.num_src_regs = 2;
        d.imm = isa::imm_s(instruction);
        switch (f3) {
            case isa::FUNCT3_SB: d.mem_op = MemOp::SB; break;
            case isa::FUNCT3_SH: d.mem_op = MemOp::SH; break;
            case isa::FUNCT3_SW: d.mem_op = MemOp::SW; break;
            default: d.type = InstructionType::INVALID; break;
        }
        break;

    // ---- FENCE (treated as NOP per RV32I base spec for single-hart) ----
    case isa::OP_FENCE:
        d.type = InstructionType::FENCE;
        d.target_unit = ExecUnit::ALU;
        d.has_rd = false;
        d.num_src_regs = 0;
        break;

    // ---- SYSTEM (ECALL, EBREAK, CSR) ----
    case isa::OP_SYSTEM:
        if (f3 == isa::FUNCT3_ECALL_EBREAK) {
            uint32_t imm_val = (instruction >> 20) & 0xFFF;
            if (imm_val == 0) {
                d.type = InstructionType::ECALL;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
            } else if (imm_val == 1) {
                d.type = InstructionType::EBREAK;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
            } else {
                d.type = InstructionType::INVALID;
            }
        } else if (f3 == isa::FUNCT3_CSRRS && d.rs1 == 0) {
            uint16_t csr = static_cast<uint16_t>((instruction >> 20) & 0xFFF);
            // Only accept known GPU identity CSRs
            if (csr == isa::CSR_WARP_ID || csr == isa::CSR_LANE_ID ||
                csr == isa::CSR_NUM_WARPS || csr == isa::CSR_SM_ID ||
                csr == isa::CSR_NUM_SMS) {
                d.type = InstructionType::CSR;
                d.target_unit = ExecUnit::ALU;
                d.has_rd = true;
                d.num_src_regs = 0;
                d.csr_addr = csr;
            } else {
                d.type = InstructionType::INVALID;
            }
        } else {
            d.type = InstructionType::INVALID;
        }
        break;

    // ---- custom-0 (OP_TENSOR): weight-stationary tensor core (spec sec 2.2/2.2.1) ----
    // All five variants share opcode OP_TENSOR and are I-type, split by funct3.
    case isa::OP_TENSOR: {
        // imm12 is always the raw (zero-extended) 12-bit field when it names a
        // TMEM row: isa::imm_i() sign-extends for ordinary arithmetic immediates,
        // but a TMEM row index is never subtracted/compared arithmetically, so
        // take the sign-extended value and mask back to the raw 12 bits (the low
        // 12 bits of imm_i() are bit-identical to instr[31:20] regardless of
        // sign extension, since sign extension only fills bits above 11).
        uint16_t tmem_row12 = static_cast<uint16_t>(
            static_cast<uint32_t>(isa::imm_i(instruction)) & 0xFFFu);
        switch (f3) {
            case isa::FUNCT3_TMMA_LO:
            case isa::FUNCT3_TMMA_HI:
                // TMMA.LO/HI rd, rs1, imm12. rs1 = activation SMEM base (a_base).
                // The rd FIELD is read as the weight SMEM base (b_base) — spec
                // sec 4.4: "a field mux, not a port". decode routes the rd
                // field's bits onto the operand collector's standard rs2 gather
                // path instead of treating it as a GPRF destination, so the
                // instruction has_rd=false but num_src_regs=2 (rs1 + the
                // rd-field-as-rs2 mux); no third GPRF read port is needed.
                d.type = InstructionType::TMMA;
                d.target_unit = ExecUnit::TENSOR;
                d.has_rd = false;
                d.num_src_regs = 2;
                d.rs2 = d.rd;  // field mux: rd field bits -> source #2, not a GPRF dest
                d.tmem_row = tmem_row12;
                d.tmma_hi = (f3 == isa::FUNCT3_TMMA_HI);
                break;
            case isa::FUNCT3_TMEMRD:
                // TMEMRD rd, imm12: gpr_lane_c[rd] <- tmem[imm12][c]. Ordinary
                // GPRF destination write on the ALU; no GPRF sources.
                d.type = InstructionType::TMEM_READ;
                d.target_unit = ExecUnit::ALU;
                d.has_rd = true;
                d.num_src_regs = 0;
                d.tmem_row = tmem_row12;
                break;
            case isa::FUNCT3_TMEMZ:
                // TMEMZ imm12: tmem[imm12][*] <- 0. No operands, no GPRF write;
                // rides the tensor orchestrator FIFO.
                d.type = InstructionType::TMEM_ZERO;
                d.target_unit = ExecUnit::TENSOR;
                d.has_rd = false;
                d.num_src_regs = 0;
                d.tmem_row = tmem_row12;
                break;
            case isa::FUNCT3_TWAIT:
                // TWAIT imm12: issuing warp stalls while its outstanding-tensor
                // counter is > imm12, and is consumed at issue once the counter
                // is <= imm12. imm12 is an UNSIGNED 12-bit wait threshold
                // (wait_group(N)); imm12 == 0 is the full-drain case (backward
                // compatible with the original TWAIT). Store the zero-extended
                // raw 12-bit immediate (a threshold is never sign-extended),
                // mirroring the TMEM row field. Consumed at issue like BARRIER —
                // no operands, no GPRF write, no unit dispatch.
                d.type = InstructionType::TWAIT;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
                d.imm = static_cast<int32_t>(
                    static_cast<uint32_t>(isa::imm_i(instruction)) & 0xFFFu);
                break;
            case isa::FUNCT3_SETRPC:
                // SETRPC <label>: arm the per-warp reconvergence PC; only a
                // subsequent DIVERGENT branch pushes (spec sec 2.6).
                // B-type in the custom-0 space (rs1=rs2=x0); the B-immediate is
                // the signed byte offset to the reconvergence PC. No GPRF write,
                // no GPRF sources. Resolves on the ALU (the branch-resolver home).
                d.type = InstructionType::SETRPC;
                d.target_unit = ExecUnit::ALU;
                d.has_rd = false;
                d.num_src_regs = 0;
                d.imm = isa::imm_b(instruction);
                break;
            case isa::FUNCT3_JOIN:
                // JOIN: pop the divergence stack (spec sec 2.6). I-type with
                // rd=rs1=x0, imm=0; no operands, no GPRF write. Resolves on the
                // ALU like a branch (it can redirect to the parked path).
                d.type = InstructionType::JOIN;
                d.target_unit = ExecUnit::ALU;
                d.has_rd = false;
                d.num_src_regs = 0;
                break;
            default:
                // funct3 = 0x7: reserved, illegal.
                d.type = InstructionType::INVALID;
                break;
        }
        break;
    }

    // ---- TLOOKUP / SFU (custom-1, spec sec 2.3) ----
    // funct3 = 0x0: raw table read (legacy TLOOKUP). funct3 = 0x1: PWL SFU with
    // imm12[3:0] = function ID (imm12[11:4] must be zero). Both route to
    // ExecUnit::SFU. Other funct3 values are reserved/illegal.
    case isa::OP_TLOOKUP:
        switch (f3) {
            case isa::FUNCT3_TLOOKUP_RAW:
                d.type = InstructionType::TLOOKUP;
                d.target_unit = ExecUnit::SFU;
                d.has_rd = true;
                d.num_src_regs = 1;  // Only rs1 needs scoreboard check
                d.imm = isa::imm_i(instruction);
                break;
            case isa::FUNCT3_SFU: {
                uint32_t imm12 = (instruction >> 20) & 0xFFF;
                if ((imm12 & ~0xFu) != 0) {  // imm12[11:4] must be zero
                    d.type = InstructionType::INVALID;
                    break;
                }
                d.type = InstructionType::SFU;
                d.target_unit = ExecUnit::SFU;
                d.has_rd = true;
                d.num_src_regs = 1;  // Only rs1 needs scoreboard check
                d.sfu_func_id = static_cast<uint8_t>(imm12 & 0xF);
                d.imm = static_cast<int32_t>(imm12);
                break;
            }
            default:
                d.type = InstructionType::INVALID;
                break;
        }
        break;

    // ---- custom-2 (OP_SHLD): shared-memory load + BARRIER + TMEMLD ----
    // funct3 = FUNCT3_SHW (0x2): SHLD, an I-type encoding mirroring OP_LOAD so
    //   the AGU's address math (rs1 + imm) is reused unchanged. Routes to
    //   ExecUnit::LDST; the AGU push target FIFO is selected downstream by the
    //   is_shared_load trace flag.
    // funct3 = FUNCT3_BARRIER (0x0): BARRIER, the all-warp synchronization
    //   primitive. No operands and no GPRF/memory effect (functionally a no-op);
    //   routed to ExecUnit::SYSTEM so it passes the scheduler's structural gates
    //   harmlessly (it is consumed scheduler-side, never dispatched). Pairs sync
    //   with the scratchpad opcode space.
    // funct3 = FUNCT3_TMEMBASE (0x1): TMEMBASE, the per-warp TMEM base register
    //   write. Immediate-only (rs1/rd ignored); latches imm12 as the warp's TMEM
    //   base so later TMEM rows resolve to (base + row_imm) & 0xFFF. Routed to
    //   ExecUnit::SYSTEM and consumed at issue like BARRIER (never dispatched);
    //   the imm12 base is carried in tmem_row.
    // funct3 = FUNCT3_TMEMLD (0x3, freed by deleting SHLDA): TMEMLD, a 32-word
    //   SMEM burst read into a TMEM row. Unlike SHLD the immediate is NOT
    //   added to the address — rs1 alone is the SMEM byte base, and imm12 is
    //   entirely the TMEM row. Routes to ExecUnit::TENSOR (never touches the
    //   AGU/LDST path) and rides the tensor orchestrator FIFO.
    // funct3 = FUNCT3_CPASYNC (0x4) / FUNCT3_CPSHAPE (0x5) / FUNCT3_CPWAIT
    //   (0x6): the asynchronous copy-engine ops (global -> SMEM 2D-strided
    //   operand staging, spec sec 2.7). CPASYNC and CPSHAPE are S-type (two
    //   GPRF sources, no rd, imm12 reserved 0 — the SHST encoding template);
    //   CPWAIT is I-type with a zero-extended 12-bit wait threshold (the TWAIT
    //   template). CPASYNC routes to ExecUnit::COPY (off-arbiter, like the
    //   tensor orchestrator); CPSHAPE runs on the ALU with no writeback (the
    //   SETRPC/JOIN precedent — its architectural effect happens in the
    //   functional model at issue); CPWAIT is issue-consumed on SYSTEM like
    //   TWAIT.
    // funct3 = FUNCT3_GBARRIER (0x7): GBARRIER, the grid-wide join across every
    //   SM of a multi-SM launch (spec sec 4.9.1). Operand shape and routing are
    //   BARRIER's exactly; it is warp-uniform and issue-consumed, and only the
    //   arrival plane and the release authority differ. This slot completes the
    //   custom-2 allocation.
    case isa::OP_SHLD:
        switch (f3) {
            case isa::FUNCT3_SHW:
                d.type = InstructionType::SHARED_LOAD;
                d.target_unit = ExecUnit::LDST;
                d.has_rd = true;
                d.num_src_regs = 1;
                d.imm = isa::imm_i(instruction);
                break;
            case isa::FUNCT3_TMEMLD:
                d.type = InstructionType::TMEM_LOAD;
                d.target_unit = ExecUnit::TENSOR;
                d.has_rd = false;
                d.num_src_regs = 1;  // rs1: SMEM byte address GPR
                d.tmem_row = static_cast<uint16_t>(
                    static_cast<uint32_t>(isa::imm_i(instruction)) & 0xFFFu);
                break;
            case isa::FUNCT3_BARRIER:
                d.type = InstructionType::BARRIER;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
                break;
            case isa::FUNCT3_TMEMBASE:
                // TMEMBASE imm12: latch imm12 as the issuing warp's per-warp
                // TMEM base register (spec sec 2.2). Immediate-only — rs1/rd
                // ignored, no GPRF or memory effect. Routed to ExecUnit::SYSTEM
                // so it passes the scheduler's structural gates harmlessly and
                // is consumed at issue (never dispatched). The 12-bit base is
                // carried in tmem_row (reusing the tensor-op row field: same
                // raw zero-extended imm12), which the functional model reads to
                // update tmem_base_[warp].
                d.type = InstructionType::TMEMBASE;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
                d.tmem_row = static_cast<uint16_t>(
                    static_cast<uint32_t>(isa::imm_i(instruction)) & 0xFFFu);
                break;
            case isa::FUNCT3_CPASYNC:
                // CPASYNC rs1, rs2: enqueue one 2D copy descriptor. rs1 =
                // global source base G, rs2 = SMEM destination base D; the
                // shape rides the issuing warp's CPSHAPE state. S-type (the
                // SHST template) with imm12 reserved 0 — the immediate is not
                // read, so it is left at its default. Off-arbiter: no rd, no
                // writeback slot.
                d.type = InstructionType::COPY_ASYNC;
                d.target_unit = ExecUnit::COPY;
                d.has_rd = false;
                d.num_src_regs = 2;
                break;
            case isa::FUNCT3_CPSHAPE:
                // CPSHAPE rs1, rs2: set the per-warp copy shape. rs1 = global
                // row stride S, rs2 = the packed {row_bytes, rows, mode} word.
                // S-type like CPASYNC; runs on the ALU with no writeback (the
                // SETRPC/JOIN precedent — the architectural effect is applied
                // by the functional model at issue, in program order).
                d.type = InstructionType::COPY_SHAPE;
                d.target_unit = ExecUnit::ALU;
                d.has_rd = false;
                d.num_src_regs = 2;
                break;
            case isa::FUNCT3_CPWAIT:
                // CPWAIT imm12: hold the issuing warp while its own
                // outstanding-copy counter is > imm12; imm12 == 0 is the full
                // drain. The threshold is an UNSIGNED 12-bit value (never
                // sign-extended), stored zero-extended exactly like TWAIT's.
                // Consumed at issue — no operands, no GPRF write.
                d.type = InstructionType::COPY_WAIT;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
                d.imm = static_cast<int32_t>(
                    static_cast<uint32_t>(isa::imm_i(instruction)) & 0xFFFu);
                break;
            case isa::FUNCT3_GBARRIER:
                // GBARRIER: the grid-wide join. Same operand shape as BARRIER
                // — no sources, no destination, no immediate — and the same
                // ExecUnit::SYSTEM routing, so it passes the scheduler's
                // structural gates harmlessly and is consumed at issue. The
                // two differ only in the plane they park on and in who
                // releases them: BARRIER's release is SM-local and automatic,
                // GBARRIER's comes from outside the SM.
                d.type = InstructionType::GBARRIER;
                d.target_unit = ExecUnit::SYSTEM;
                d.has_rd = false;
                d.num_src_regs = 0;
                break;
            default:
                // custom-2 is fully allocated — all eight funct3 values name a
                // form — so this arm only makes the switch total over the
                // 32-bit funct3 expression.
                d.type = InstructionType::INVALID;
                break;
        }
        break;

    // ---- SHST (custom-3): shared-memory store ----
    // S-type encoding mirroring OP_STORE so the AGU's address math (rs1 +
    // imm_s) and rs2 read are reused unchanged. funct3 = 0x3 (the former
    // SHSTA slot) is deleted with no replacement — there is no TMEM->SMEM
    // store path — and decodes as reserved/illegal via the default case.
    case isa::OP_SHST:
        switch (f3) {
            case isa::FUNCT3_SHW:
                d.type = InstructionType::SHARED_STORE;
                d.target_unit = ExecUnit::LDST;
                d.has_rd = false;
                d.num_src_regs = 2;
                d.imm = isa::imm_s(instruction);
                break;
            default:
                d.type = InstructionType::INVALID;
                break;
        }
        break;

    default:
        d.type = InstructionType::INVALID;
        break;
    }

    return d;
}

} // namespace gpu_sim
