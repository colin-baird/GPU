// decode_unit: the §4.2 decode stage, the decode map split across two cycles by the `dq` rank,
// plus the pending slot whose valid bit stalls fetch.
// Spec: §2 (ISA), §4.2 (frontend, backpressure, redirect), §4.4 (TMMA field mux), §4.5 (unit-
// local `op` encodings), §4.8.3 (INVALID), §4.8.4 (no fault role), §7 and §8 (pending bits).
// Sim mirror: `DecodeStage` (sim/include/gpu_sim/timing/decode_stage.h); reference decode map
// `Decoder::decode` (sim/src/decoder.cpp).
//
// Port groups:
//   fd_* in         REGISTERED forward: the fetch register; `fd_instr_q` is `instr_mem`'s read
//                   register. `fd_live` is COMBINATIONAL, the producer's doom mask. The
//                   producer holds the word while `busy_q` stands.
//   fd_take out     COMBINATIONAL: the fetch word enters the rank this cycle; it also enables
//                   `instr_buffer`'s §8 pre-read rank.
//   pre_*_h_q in    REGISTERED forward from `instr_buffer`: the §8 pre-read of the raw fields.
//   cmt_*, set_prev_* in  REGISTERED forward: the §8 clear port and the once-delayed set face.
//   push_* out      COMBINATIONAL: `instr_buffer`'s write port, whose flops are this stage's
//                   output register.
//   busy_q, dq_oh_q, pend_oh_q out  REGISTERED backward, bare flops: the fetch stall and the
//                   warp each staging slot holds (all-zero when empty) for the §4.2 fetch scan.
//   full_q, rdr_oh_q in  REGISTERED backward: committed buffer fullness; the redirect
//                   one-hot-or-zero, which drops the named warp's staged entries that cycle.
//
// A word on the fetch register in cycle N is in the rank at N's edge and an `instr_buffer`
// entry at N+1's edge. Cycle 1 forms the legality-qualified form terms `t_*` off `fd_instr_q`;
// cycle 2 forms every field as a masked OR over the registered terms.
//
// Decode registers no fault: EBREAK and INVALID enroll like any instruction and panic at issue.
//
// Invariants:
//   1. `dq` loads only while `!busy_q` and drains in every such cycle; no word is lost or doubled.
//   2. A redirect drops a staged entry of its warp in the cycle it stands, held or not.
//   3. `|dq_oh_q == dq_valid_q` and `|pend_oh_q == busy_q`; each is one-hot while non-zero.
//   4. `push_oh` is one-hot-or-zero.
//   5. An illegal word asserts no form term; only `unit` and `op` carry a positive INVALID code.
//   6. `rs1` / `rs2` are x0 unless the form reads them, so no false scoreboard wait (§7, §8).
//   7. `push_pend_bits` at push cycle p is `pending(p) & ~clr(p)` at the entry's decoded fields.
//
// Design note: resources/rtl_units/decode_unit.md
module decode_unit #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W
) (
    input  logic                 clk,
    input  logic                 rst_n,

    // ---- fetch->decode register in (REGISTERED forward, §4.2) -------------
    // `fd_live` (COMBINATIONAL) is the producer's doom mask; a word it clears is never taken.
    input  logic                 fd_valid_q,
    input  logic                 fd_live,
    input  logic [NUM_WARPS-1:0] fd_oh_q,
    input  logic [WARP_W-1:0]    fd_warp_q,
    input  logic [31:0]          fd_pc_q,
    input  logic [31:0]          fd_instr_q,

    // ---- rank load out (COMBINATIONAL) ------------------------------------
    output logic                 fd_take,

    // ---- §8 pre-read in (REGISTERED forward, from `instr_buffer`) ---------
    // Per raw register field of the rank's word, [k] is the bit of register {k, field[3:0]}:
    // `(pending & ~clr)` as of the cycle the word stood on the fetch register.
    // Valid while `dq_valid_q && dq_fresh_q`.
    input  logic [1:0]           pre_rs1_h_q,
    input  logic [1:0]           pre_rs2_h_q,
    input  logic [1:0]           pre_rd_h_q,

    // ---- §8 maintenance ports in (REGISTERED forward) ---------------------
    // The scoreboard clear port and the issue set face delayed one cycle, as `instr_buffer`
    // receives them.
    input  logic                             cmt_valid_q,
    input  logic [WARP_W-1:0]                cmt_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]     cmt_dest_q,
    input  logic                             set_prev_valid_q,
    input  logic [WARP_W-1:0]                set_prev_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]     set_prev_reg_q,

    // ---- instruction-buffer push face out (COMBINATIONAL) -----------------
    output logic [NUM_WARPS-1:0]             push_oh,
    output issue_pkg::ib_entry_t             push_entry,
    output logic [issue_pkg::IB_PEND_W-1:0]  push_pend_bits,

    // ---- decode backpressure out (REGISTERED backward, §4.2) --------------
    // The pending slot's valid bit; fetch reads it as a full stall.
    output logic                 busy_q,

    // ---- in-flight one-hots out (REGISTERED backward, §4.2) ---------------
    // The warp each staging slot holds this cycle, all-zero when the slot is empty.
    output logic [NUM_WARPS-1:0] dq_oh_q,
    output logic [NUM_WARPS-1:0] pend_oh_q,

    // ---- backward control in (REGISTERED) ---------------------------------
    // `full_q`: `instr_buffer`'s committed per-warp fullness. `rdr_oh_q`: the §4.2 redirect,
    // one-hot-or-zero.
    input  logic [NUM_WARPS-1:0] full_q,
    input  logic [NUM_WARPS-1:0] rdr_oh_q
);

    // Body aliases: qualify once (rtl_coding_standard.md § Imports).
    localparam int unsigned OP_W   = issue_pkg::OP_W;
    localparam int unsigned DEST_W = issue_pkg::DEST_W;
    localparam int unsigned UNIT_W = issue_pkg::UNIT_W;
    localparam int unsigned PEND_W = issue_pkg::IB_PEND_W;
    localparam int unsigned P_RS1  = issue_pkg::IB_PEND_RS1;
    localparam int unsigned P_RS2  = issue_pkg::IB_PEND_RS2;
    localparam int unsigned P_RD   = issue_pkg::IB_PEND_RD;

    // ---- RV32 opcodes (§2.1, §2.2-§2.7) -----------------------------------
    localparam logic [6:0] OPC_LUI     = 7'b0110111;
    localparam logic [6:0] OPC_AUIPC   = 7'b0010111;
    localparam logic [6:0] OPC_JAL     = 7'b1101111;
    localparam logic [6:0] OPC_JALR    = 7'b1100111;
    localparam logic [6:0] OPC_BRANCH  = 7'b1100011;
    localparam logic [6:0] OPC_LOAD    = 7'b0000011;
    localparam logic [6:0] OPC_STORE   = 7'b0100011;
    localparam logic [6:0] OPC_OP_IMM  = 7'b0010011;
    localparam logic [6:0] OPC_OP      = 7'b0110011;
    localparam logic [6:0] OPC_FENCE   = 7'b0001111;
    localparam logic [6:0] OPC_SYSTEM  = 7'b1110011;
    localparam logic [6:0] OPC_TENSOR  = 7'b0001011;   // custom-0 (§2.2, §2.6)
    localparam logic [6:0] OPC_SFU     = 7'b0101011;   // custom-1 (§2.3)
    localparam logic [6:0] OPC_SHLD    = 7'b1011011;   // custom-2 (§2.4-§2.7)
    localparam logic [6:0] OPC_SHST    = 7'b1111011;   // custom-3 (§2.4)

    // ---- funct7 (§2.1) -----------------------------------------------------
    localparam logic [6:0] F7_BASE   = 7'h00;
    localparam logic [6:0] F7_ALT    = 7'h20;   // SUB, SRA
    localparam logic [6:0] F7_MULDIV = 7'h01;   // the M extension

    // ---- funct3, RV32I integer ops (§2.1) ---------------------------------
    localparam logic [2:0] F3_ADD_SUB = 3'h0;
    localparam logic [2:0] F3_SLL     = 3'h1;
    localparam logic [2:0] F3_SLT     = 3'h2;
    localparam logic [2:0] F3_SLTU    = 3'h3;
    localparam logic [2:0] F3_XOR     = 3'h4;
    localparam logic [2:0] F3_SRL_SRA = 3'h5;
    localparam logic [2:0] F3_OR      = 3'h6;
    localparam logic [2:0] F3_AND     = 3'h7;

    // ---- funct3, SYSTEM (§4.8.3, §6.4) ------------------------------------
    localparam logic [2:0] F3_PRIV  = 3'h0;   // ECALL / EBREAK
    localparam logic [2:0] F3_CSRRS = 3'h2;   // the one accepted CSR form

    // The five §6.4 identity CSRs, 0xC00..0xC04: the high nine address
    // bits are common and the low three are the `ALU_CSR_*` id (§4.5).
    localparam logic [8:0] CSR_ID_HI = 9'h180;

    // ---- funct3, custom-0 (§2.2, §2.6) ------------------------------------
    localparam logic [2:0] F3_TMMA_LO = 3'h0;
    localparam logic [2:0] F3_TMMA_HI = 3'h1;
    localparam logic [2:0] F3_TMEMRD  = 3'h2;
    localparam logic [2:0] F3_TMEMZ   = 3'h3;
    localparam logic [2:0] F3_TWAIT   = 3'h4;
    localparam logic [2:0] F3_SETRPC  = 3'h5;
    localparam logic [2:0] F3_JOIN    = 3'h6;

    // ---- funct3, custom-1 (§2.3) ------------------------------------------
    localparam logic [2:0] F3_TLOOKUP = 3'h0;
    localparam logic [2:0] F3_SFU     = 3'h1;

    // ---- funct3, custom-2 / custom-3 (§2.4, §2.5, §2.7) -------------------
    localparam logic [2:0] F3_BARRIER  = 3'h0;
    localparam logic [2:0] F3_TMEMBASE = 3'h1;
    localparam logic [2:0] F3_SHW      = 3'h2;   // SHLD / SHST, word-only
    localparam logic [2:0] F3_TMEMLD   = 3'h3;
    localparam logic [2:0] F3_CPASYNC  = 3'h4;
    localparam logic [2:0] F3_CPSHAPE  = 3'h5;
    localparam logic [2:0] F3_CPWAIT   = 3'h6;
    localparam logic [2:0] F3_GBARRIER = 3'h7;

    // ---- cycle 1 (word on the fetch register): decode key and form terms off fd_instr_q ----

    logic [6:0]  opcode;
    logic [2:0]  f3;
    logic [6:0]  f7;
    logic [11:0] imm12;

    assign opcode = fd_instr_q[6:0];
    assign f3     = fd_instr_q[14:12];
    assign f7     = fd_instr_q[31:25];
    assign imm12  = fd_instr_q[31:20];

    logic o_lui, o_auipc, o_jal, o_jalr, o_branch, o_load, o_store, o_opimm;
    logic o_op, o_fence, o_system, o_tensor, o_sfu, o_shld, o_shst;

    assign o_lui    = (opcode == OPC_LUI);
    assign o_auipc  = (opcode == OPC_AUIPC);
    assign o_jal    = (opcode == OPC_JAL);
    assign o_jalr   = (opcode == OPC_JALR);
    assign o_branch = (opcode == OPC_BRANCH);
    assign o_load   = (opcode == OPC_LOAD);
    assign o_store  = (opcode == OPC_STORE);
    assign o_opimm  = (opcode == OPC_OP_IMM);
    assign o_op     = (opcode == OPC_OP);
    assign o_fence  = (opcode == OPC_FENCE);
    assign o_system = (opcode == OPC_SYSTEM);
    assign o_tensor = (opcode == OPC_TENSOR);
    assign o_sfu    = (opcode == OPC_SFU);
    assign o_shld   = (opcode == OPC_SHLD);
    assign o_shst   = (opcode == OPC_SHST);

    logic f7_base, f7_alt, f7_muldiv;

    assign f7_base   = (f7 == F7_BASE);
    assign f7_alt    = (f7 == F7_ALT);
    assign f7_muldiv = (f7 == F7_MULDIV);

    // funct3 legality predicates (§2.1).
    logic f3_shift;    // the I-type shifts, whose immediate is a shamt
    logic f3_alt_ok;   // the two R-type funct3 values funct7 0x20 is legal on
    logic f3_br_ok;    // BRANCH reserves funct3 0x2 and 0x3 (§2.1)
    logic f3_ld_ok;    // LOAD reserves funct3 0x3, 0x6 and 0x7 (§2.1)
    logic f3_st_ok;    // STORE has no sign-extending or doubleword form

    assign f3_shift  = (f3 == F3_SLL) || (f3 == F3_SRL_SRA);
    assign f3_alt_ok = (f3 == F3_ADD_SUB) || (f3 == F3_SRL_SRA);
    assign f3_br_ok  = (f3 != 3'h2) && (f3 != 3'h3);
    assign f3_ld_ok  = (f3 != 3'h3) && (f3 != 3'h6) && (f3 != 3'h7);
    assign f3_st_ok  = (f3 <= 3'h2);

    // Reserved-field and address tests. The SFU reserved field is tested in two halves so that
    // `t_sfu` is no deeper than the other form terms.
    logic sfu_rsv_hi, sfu_rsv_lo;
    logic sys_imm_z, sys_imm_one, csr_hi_ok, csr_lo_ok, rs1_x0;

    assign sfu_rsv_hi  = ~|fd_instr_q[31:28];
    assign sfu_rsv_lo  = ~|fd_instr_q[27:24];
    assign sys_imm_z   = (imm12 == 12'd0);
    assign sys_imm_one = (imm12 == 12'd1);
    assign csr_hi_ok   = (imm12[11:3] == CSR_ID_HI);
    assign csr_lo_ok   = (imm12[2:0] <= 3'd4);
    assign rs1_x0      = (fd_instr_q[19:15] == {DEST_W{1'b0}});

    // The legality-qualified form terms. One signal per decoded form, each
    // false for every encoding §4.8.3 rejects. The illegal set is therefore
    // "no term asserted" — including the reserved custom-0 / custom-2 funct3
    // 0x7, everything but funct3 0x2 in custom-3, and every unrecognized
    // opcode, for which no one-hot fires.
    logic t_op_alu, t_op_md, t_opimm_i, t_opimm_sh, t_lui, t_auipc, t_jal;
    logic t_jalr, t_branch, t_load, t_store, t_fence;
    logic t_ecall, t_ebreak, t_csr;
    logic t_tmma, t_tmemrd, t_tmemz, t_twait, t_setrpc, t_join;
    logic t_tlookup, t_sfu;
    logic t_barrier, t_gbarrier, t_tmembase, t_shldw, t_tmemld, t_cpasync;
    logic t_cpshape, t_cpwait, t_shst;

    // funct7 is checked on every R-type arm: a reserved value is an illegal
    // instruction, not a silently accepted ADD (§4.8.3). 0x20 is legal only on
    // ADD/SUB and SRL/SRA, and 0x01 is the M extension.
    assign t_op_alu   = o_op && (f7_base || (f7_alt && f3_alt_ok));
    assign t_op_md    = o_op && f7_muldiv;

    // A shift-immediate carries a 5-bit shamt, not a signed 12-bit immediate;
    // its upper funct7 half is reserved, and 0x20 there selects SRAI.
    assign t_opimm_i  = o_opimm && !f3_shift;
    assign t_opimm_sh = o_opimm && f3_shift &&
                        (f7_base || (f7_alt && (f3 == F3_SRL_SRA)));

    assign t_lui      = o_lui;
    assign t_auipc    = o_auipc;
    assign t_jal      = o_jal;
    assign t_jalr     = o_jalr && (f3 == 3'd0);
    assign t_branch   = o_branch && f3_br_ok;
    assign t_load     = o_load && f3_ld_ok;
    assign t_store    = o_store && f3_st_ok;
    // A single-hart machine needs no ordering action, so FENCE has no
    // reserved-field obligation of its own; it dispatches as an ALU ADD with
    // has_rd = 0 below (§2.1, §4.5).
    assign t_fence    = o_fence;

    // The accepted SYSTEM forms are ECALL, EBREAK, and CSRRS rd, csr, x0 on
    // one of the five §6.4 identity registers (§4.8.3, §6.4).
    assign t_ecall    = o_system && (f3 == F3_PRIV) && sys_imm_z;
    assign t_ebreak   = o_system && (f3 == F3_PRIV) && sys_imm_one;
    assign t_csr      = o_system && (f3 == F3_CSRRS) && rs1_x0 &&
                        csr_hi_ok && csr_lo_ok;

    assign t_tmma     = o_tensor && ((f3 == F3_TMMA_LO) || (f3 == F3_TMMA_HI));
    assign t_tmemrd   = o_tensor && (f3 == F3_TMEMRD);
    assign t_tmemz    = o_tensor && (f3 == F3_TMEMZ);
    assign t_twait    = o_tensor && (f3 == F3_TWAIT);
    assign t_setrpc   = o_tensor && (f3 == F3_SETRPC);
    assign t_join     = o_tensor && (f3 == F3_JOIN);

    // imm12[11:4] are reserved-zero on SFU: rejecting them is a decode
    // obligation, so the unit performs no check of its own (§2.3).
    assign t_tlookup  = o_sfu && (f3 == F3_TLOOKUP);
    assign t_sfu      = o_sfu && (f3 == F3_SFU) && sfu_rsv_hi && sfu_rsv_lo;

    assign t_barrier  = o_shld && (f3 == F3_BARRIER);
    assign t_tmembase = o_shld && (f3 == F3_TMEMBASE);
    assign t_shldw    = o_shld && (f3 == F3_SHW);
    assign t_tmemld   = o_shld && (f3 == F3_TMEMLD);
    assign t_cpasync  = o_shld && (f3 == F3_CPASYNC);
    assign t_cpshape  = o_shld && (f3 == F3_CPSHAPE);
    assign t_cpwait   = o_shld && (f3 == F3_CPWAIT);
    assign t_gbarrier = o_shld && (f3 == F3_GBARRIER);
    assign t_shst     = o_shst && (f3 == F3_SHW);

    // ---- the rank `dq`: form terms, word bits, PC, warp (captured at fd_take) ----
    // `dq_word_q` keeps the instruction's own bit numbering; the terms consume the opcode.
    logic                 dq_valid_q;
    logic                 dq_fresh_q;
    logic [31:7]          dq_word_q;
    logic [31:0]          dq_pc_q;
    logic [WARP_W-1:0]    dq_warp_q;

    logic t_op_alu_q, t_op_md_q, t_opimm_i_q, t_opimm_sh_q, t_lui_q;
    logic t_auipc_q, t_jal_q, t_jalr_q, t_branch_q, t_load_q, t_store_q;
    logic t_fence_q, t_ecall_q, t_ebreak_q, t_csr_q;
    logic t_tmma_q, t_tmemrd_q, t_tmemz_q, t_twait_q, t_setrpc_q, t_join_q;
    logic t_tlookup_q, t_sfu_q;
    logic t_barrier_q, t_tmembase_q, t_shldw_q, t_tmemld_q, t_cpasync_q;
    logic t_cpshape_q, t_cpwait_q, t_shst_q, t_gbarrier_q;

    // ---- the pending slot -------------------------------------------------
    issue_pkg::ib_entry_t pend_entry_q;
    logic                 pend_valid_q;
    logic [WARP_W-1:0]    pend_warp_q;
    logic [PEND_W-1:0]    pend_pb_q;      // §8 bits, DECODED fields
    logic [DEST_W-1:0]    pend_rs1_q;
    logic [DEST_W-1:0]    pend_rs2_q;
    logic [DEST_W-1:0]    pend_rd_q;

    logic [PEND_W-1:0]    dq_pb_q;        // §8 bits, RAW fields

    // ---- flow -------------------------------------------------------------
    logic fd_new;        // a live word stands on the fetch register
    logic dq_doom;       // the redirect names the rank's warp
    logic dq_live;       // the rank's entry survives into this cycle
    logic dq_full;       // the rank's warp is full
    logic pend_doom;
    logic pend_live;
    logic pend_full;
    logic pend_load;     // the rank's entry is refused and enters the slot
    logic pend_valid_d;
    logic dq_valid_d;

    assign fd_new  = fd_valid_q && fd_live;
    assign fd_take = fd_new && !busy_q;

    // Fullness and doom of each slot, read through the slot's own one-hot.
    assign dq_doom   = |(dq_oh_q   & rdr_oh_q);
    assign pend_doom = |(pend_oh_q & rdr_oh_q);
    assign dq_full   = |(dq_oh_q   & full_q);
    assign pend_full = |(pend_oh_q & full_q);

    assign dq_live   = dq_valid_q   && !dq_doom;
    assign pend_live = pend_valid_q && !pend_doom;

    assign pend_load  = dq_live && !pend_valid_q &&  dq_full;

    // The push accept per warp, one-hot-or-zero: the pending arm needs `pend_valid_q` set and the
    // rank arm needs it clear.
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            push_oh[w] = (pend_oh_q[w] | (dq_oh_q[w] & ~busy_q))
                         & ~full_q[w] & ~rdr_oh_q[w];
        end
    end

    assign pend_valid_d = (pend_live && pend_full) || pend_load;
    // The rank drains whenever `busy_q` is clear and holds while it stands; the redirect drops it
    // in either case.
    assign dq_valid_d   = busy_q ? dq_live : fd_take;

    assign busy_q = pend_valid_q;

    // ---- cycle 2 (word in the rank): each field a masked OR over the registered terms ----

    logic [DEST_W-1:0] rd_f;
    logic [DEST_W-1:0] rs1_f;
    logic [DEST_W-1:0] rs2_f;
    logic [2:0]        q_f3;

    assign rd_f  = dq_word_q[11:7];
    assign rs1_f = dq_word_q[19:15];
    assign rs2_f = dq_word_q[24:20];
    assign q_f3  = dq_word_q[14:12];

    // ---- immediate forms (§2.1) -------------------------------------------
    // `imm_z` is the ZERO-extended imm12: a TMEM row index (§2.2), a TMEMBASE
    // base, an SFU function-id word (§2.3) and a TWAIT/CPWAIT threshold
    // (§2.2/§2.7.3) are unsigned quantities that are never sign-extended.
    // `imm_shamt` is the 5-bit shift amount an I-type shift carries.
    logic [31:0] imm_i;
    logic [31:0] imm_s;
    logic [31:0] imm_b;
    logic [31:0] imm_u;
    logic [31:0] imm_j;
    logic [31:0] imm_z;
    logic [31:0] imm_shamt;

    assign imm_i     = {{20{dq_word_q[31]}}, dq_word_q[31:20]};
    assign imm_s     = {{20{dq_word_q[31]}}, dq_word_q[31:25], dq_word_q[11:7]};
    assign imm_b     = {{19{dq_word_q[31]}}, dq_word_q[31], dq_word_q[7],
                        dq_word_q[30:25], dq_word_q[11:8], 1'b0};
    assign imm_u     = {dq_word_q[31:12], 12'd0};
    assign imm_j     = {{11{dq_word_q[31]}}, dq_word_q[31], dq_word_q[19:12],
                        dq_word_q[20], dq_word_q[30:21], 1'b0};
    assign imm_z     = {20'd0, dq_word_q[31:20]};
    assign imm_shamt = {27'd0, dq_word_q[24:20]};

    logic legal;
    logic dec_invalid;

    // `legal` is the OR of the 32 form terms, as six partials of the term list in source order;
    // group membership carries no meaning.
    localparam int unsigned LEG_NGRP = 6;

    // Kept so no partial merges with an immediate select; timing-driven, undoing it needs a fit.
    (* keep = 1, dont_touch = "yes" *) logic [LEG_NGRP-1:0] legal_part;

    assign legal_part[0] = t_op_alu_q || t_op_md_q || t_opimm_i_q ||
                           t_opimm_sh_q || t_lui_q || t_auipc_q;
    assign legal_part[1] = t_jal_q || t_jalr_q || t_branch_q || t_load_q ||
                           t_store_q;
    assign legal_part[2] = t_fence_q || t_ecall_q || t_ebreak_q || t_csr_q ||
                           t_tmma_q;
    assign legal_part[3] = t_tmemrd_q || t_tmemz_q || t_twait_q ||
                           t_setrpc_q || t_join_q;
    assign legal_part[4] = t_tlookup_q || t_sfu_q || t_barrier_q ||
                           t_tmembase_q || t_shldw_q;
    assign legal_part[5] = t_tmemld_q || t_cpasync_q || t_cpshape_q ||
                           t_cpwait_q || t_shst_q || t_gbarrier_q;

    assign legal = |legal_part;
    assign dec_invalid = !legal;

    // ALU function code (§4.5): funct3 picks the base; funct7 0x20 promotes ADD to SUB and SRL to
    // SRA, a +1 on an even code. Among the funct7 values `t_op_alu` and `t_opimm_sh` accept
    // (0x00, 0x20), 0x20 is exactly word bit 30. `t_opimm_i` is excluded, so ADDI never promotes.
    logic [3:0] fn_base;
    logic       fn_alt;
    logic [3:0] alu_fn;

    always_comb begin
        case (q_f3)
            F3_ADD_SUB: fn_base = dispatch_pkg::ALU_FN_ADD;
            F3_SLL:     fn_base = dispatch_pkg::ALU_FN_SLL;
            F3_SLT:     fn_base = dispatch_pkg::ALU_FN_SLT;
            F3_SLTU:    fn_base = dispatch_pkg::ALU_FN_SLTU;
            F3_XOR:     fn_base = dispatch_pkg::ALU_FN_XOR;
            F3_SRL_SRA: fn_base = dispatch_pkg::ALU_FN_SRL;
            F3_OR:      fn_base = dispatch_pkg::ALU_FN_OR;
            F3_AND:     fn_base = dispatch_pkg::ALU_FN_AND;
            default:    fn_base = dispatch_pkg::ALU_FN_ADD;
        endcase
    end

    assign fn_alt = dq_word_q[30] && (t_op_alu_q || t_opimm_sh_q);
    assign alu_fn = fn_base | {3'd0, fn_alt};

    // The routed unit. UNIT_ALU is the all-zero code, so ALU-path forms contribute no term.
    // INVALID routes to UNIT_SYSTEM and is issue-consumed (§4.8.3); its term stays out of
    // `unit_p` so the push mux folds it in (design note, the `dec_invalid` fold).
    localparam logic [UNIT_W-1:0] U_MULTIPLY = dispatch_pkg::UNIT_MULTIPLY;
    localparam logic [UNIT_W-1:0] U_DIVIDE   = dispatch_pkg::UNIT_DIVIDE;
    localparam logic [UNIT_W-1:0] U_LDST     = dispatch_pkg::UNIT_LDST;
    localparam logic [UNIT_W-1:0] U_SFU      = dispatch_pkg::UNIT_SFU;
    localparam logic [UNIT_W-1:0] U_SYSTEM   = dispatch_pkg::UNIT_SYSTEM;
    localparam logic [UNIT_W-1:0] U_TENSOR   = dispatch_pkg::UNIT_TENSOR;
    localparam logic [UNIT_W-1:0] U_COPY     = dispatch_pkg::UNIT_COPY;

    logic u_mul, u_div, u_ldst, u_sfu, u_system, u_tensor, u_copy;
    logic [UNIT_W-1:0] unit_p;
    logic [UNIT_W-1:0] dec_unit;

    assign u_mul    = t_op_md_q && !q_f3[2];
    assign u_div    = t_op_md_q &&  q_f3[2];
    assign u_ldst   = t_load_q || t_store_q || t_shldw_q || t_shst_q;
    assign u_sfu    = t_tlookup_q || t_sfu_q;
    assign u_system = t_barrier_q || t_gbarrier_q || t_twait_q ||
                      t_cpwait_q || t_tmembase_q || t_ecall_q || t_ebreak_q;
    assign u_tensor = t_tmma_q || t_tmemz_q || t_tmemld_q;
    assign u_copy   = t_cpasync_q;

    assign unit_p = ({UNIT_W{u_mul}}    & U_MULTIPLY)
                  | ({UNIT_W{u_div}}    & U_DIVIDE)
                  | ({UNIT_W{u_ldst}}   & U_LDST)
                  | ({UNIT_W{u_sfu}}    & U_SFU)
                  | ({UNIT_W{u_system}} & U_SYSTEM)
                  | ({UNIT_W{u_tensor}} & U_TENSOR)
                  | ({UNIT_W{u_copy}}   & U_COPY);

    assign dec_unit = unit_p | ({UNIT_W{dec_invalid}} & U_SYSTEM);

    // The unit-local op (§4.5). FENCE, SETRPC, CPSHAPE, TLOOKUP, BARRIER and CPASYNC decode to
    // an all-zero op and contribute no term. INVALID's term stays out of `op_p`, as for `unit`.
    localparam logic [1:0] CLS_ARITH   = dispatch_pkg::ALU_CLS_ARITH;
    localparam logic [1:0] CLS_BRANCH  = dispatch_pkg::ALU_CLS_BRANCH;
    localparam logic [1:0] CLS_JUMP    = dispatch_pkg::ALU_CLS_JUMP;
    localparam logic [1:0] CLS_SPECIAL = dispatch_pkg::ALU_CLS_SPECIAL;

    localparam logic [OP_W-1:0] OP_LUI_C  = {CLS_ARITH, 1'b0, 2'd0, 1'b1,
                                             dispatch_pkg::ALU_FN_LUI};
    localparam logic [OP_W-1:0] OP_AUI_C  = {CLS_ARITH, 1'b0, 2'd0, 1'b1,
                                             dispatch_pkg::ALU_FN_AUIPC};
    localparam logic [OP_W-1:0] OP_JAL_C  = {CLS_JUMP, 1'b1, 2'd0, 1'b0, 4'd0};
    localparam logic [OP_W-1:0] OP_JALR_C = {CLS_JUMP, 1'b0, 2'd0, 1'b1, 4'd0};
    localparam logic [OP_W-1:0] OP_ECAL_C = {7'd0, dispatch_pkg::SYS_OP_ECALL};
    localparam logic [OP_W-1:0] OP_EBRK_C = {7'd0, dispatch_pkg::SYS_OP_EBREAK};
    localparam logic [OP_W-1:0] OP_TMRD_C = {CLS_SPECIAL, 1'b0,
                                             dispatch_pkg::ALU_SP_TMEMRD, 4'd0};
    localparam logic [OP_W-1:0] OP_JOIN_C = {CLS_SPECIAL, 1'b0,
                                             dispatch_pkg::ALU_SP_JOIN, 4'd0};
    localparam logic [OP_W-1:0] OP_TMZ_C  = {7'd0, 1'b0,
                                             dispatch_pkg::TN_OP_TMEMZ};
    localparam logic [OP_W-1:0] OP_TMLD_C = {7'd0, 1'b0,
                                             dispatch_pkg::TN_OP_TMEMLD};
    localparam logic [OP_W-1:0] OP_TWT_C  = {7'd0, dispatch_pkg::SYS_OP_TWAIT};
    localparam logic [OP_W-1:0] OP_CPW_C  = {7'd0, dispatch_pkg::SYS_OP_CPWAIT};
    localparam logic [OP_W-1:0] OP_TMB_C  = {7'd0,
                                             dispatch_pkg::SYS_OP_TMEMBASE};
    localparam logic [OP_W-1:0] OP_INV_C  = {7'd0,
                                             dispatch_pkg::SYS_OP_INVALID};
    localparam logic [OP_W-1:0] OP_GBAR_C = {7'd0,
                                             dispatch_pkg::SYS_OP_GBARRIER};

    logic [OP_W-1:0] op_arith_v, op_muldiv, op_branch_v;
    logic [OP_W-1:0] op_load_v, op_store_v, op_csr_v, op_tmma_v, op_sfu_v;
    logic [OP_W-1:0] op_shldw_v, op_shst_v;
    logic [OP_W-1:0] op_p;
    logic [OP_W-1:0] dec_op;
    logic            sel_opimm;
    logic            sel_arith;

    assign sel_opimm = t_opimm_i_q || t_opimm_sh_q;
    assign sel_arith = t_op_alu_q || sel_opimm;

    // op[4]: 0 = second source rs2, 1 = the immediate (§4.5). The R and I arithmetic forms share
    // one arm because `sel_opimm` is exactly that bit under `sel_arith`.
    assign op_arith_v  = {CLS_ARITH, 1'b0, 2'd0, sel_opimm, alu_fn};
    // funct3[2] splits the products from the divisions at the unit select, and
    // funct3[1:0] IS each unit's variant field (§4.5).
    assign op_muldiv   = {8'd0, q_f3[1:0]};
    assign op_branch_v = {CLS_BRANCH, dq_word_q[31], q_f3, 4'd0};
    // op[2:0] is funct3 verbatim: size, then the unsigned-load bit. The
    // scratchpad pair reuses the same wires with op[4] set; their own funct3
    // of 0x2 lands on word/unsigned-0 (§4.5).
    assign op_load_v   = {5'd0, 1'b0, 1'b0, q_f3};
    assign op_store_v  = {5'd0, 1'b0, 1'b1, q_f3};
    assign op_shldw_v  = {5'd0, 1'b1, 1'b0, q_f3};
    assign op_shst_v   = {5'd0, 1'b1, 1'b1, q_f3};
    // Every identity CSR reads a CONSTANT vector, so the op takes a writeback
    // slot and no GPRF source; the id is the address's low three bits (§4.5).
    assign op_csr_v    = {CLS_SPECIAL, 1'b0, dispatch_pkg::ALU_SP_CSR, 1'b0,
                          dq_word_q[22:20]};
    assign op_tmma_v   = {7'd0, (q_f3 == F3_TMMA_HI),
                          dispatch_pkg::TN_OP_TMMA};
    assign op_sfu_v    = {5'd0, dq_word_q[23:20], dispatch_pkg::SFU_V_SFU};

    assign op_p = ({OP_W{sel_arith}}    & op_arith_v)
                | ({OP_W{t_op_md_q}}    & op_muldiv)
                | ({OP_W{t_lui_q}}      & OP_LUI_C)
                | ({OP_W{t_auipc_q}}    & OP_AUI_C)
                | ({OP_W{t_jal_q}}      & OP_JAL_C)
                | ({OP_W{t_jalr_q}}     & OP_JALR_C)
                | ({OP_W{t_branch_q}}   & op_branch_v)
                | ({OP_W{t_load_q}}     & op_load_v)
                | ({OP_W{t_store_q}}    & op_store_v)
                | ({OP_W{t_shldw_q}}    & op_shldw_v)
                | ({OP_W{t_shst_q}}     & op_shst_v)
                | ({OP_W{t_ecall_q}}    & OP_ECAL_C)
                | ({OP_W{t_ebreak_q}}   & OP_EBRK_C)
                | ({OP_W{t_csr_q}}      & op_csr_v)
                | ({OP_W{t_tmma_q}}     & op_tmma_v)
                | ({OP_W{t_tmemrd_q}}   & OP_TMRD_C)
                | ({OP_W{t_tmemz_q}}    & OP_TMZ_C)
                | ({OP_W{t_tmemld_q}}   & OP_TMLD_C)
                | ({OP_W{t_twait_q}}    & OP_TWT_C)
                | ({OP_W{t_cpwait_q}}   & OP_CPW_C)
                | ({OP_W{t_tmembase_q}} & OP_TMB_C)
                | ({OP_W{t_join_q}}     & OP_JOIN_C)
                | ({OP_W{t_sfu_q}}      & op_sfu_v)
                | ({OP_W{t_gbarrier_q}} & OP_GBAR_C);

    assign dec_op = op_p | ({OP_W{dec_invalid}} & OP_INV_C);

    // Source registers: x0 unless the form reads them (§7, §8), so an immediate-bearing form or
    // an illegal word makes no scoreboard dependency. TMMA's second source is the rd field (§4.4).
    logic use_rs1, use_rs2, use_rd_as_rs2;
    logic [DEST_W-1:0] dec_rs1, dec_rs2;

    assign use_rs1 = t_op_alu_q || t_op_md_q || t_opimm_i_q || t_opimm_sh_q ||
                     t_jalr_q || t_branch_q || t_load_q || t_store_q ||
                     t_tlookup_q || t_sfu_q || t_tmma_q || t_shldw_q ||
                     t_tmemld_q || t_cpasync_q || t_cpshape_q || t_shst_q;
    assign use_rs2 = t_op_alu_q || t_op_md_q || t_branch_q || t_store_q ||
                     t_cpasync_q || t_cpshape_q || t_shst_q;
    assign use_rd_as_rs2 = t_tmma_q;

    assign dec_rs1 = {DEST_W{use_rs1}} & rs1_f;
    assign dec_rs2 = ({DEST_W{use_rs2}}       & rs2_f)
                   | ({DEST_W{use_rd_as_rs2}} & rd_f);

    logic dec_has_rd;

    assign dec_has_rd = t_op_alu_q || t_op_md_q || t_opimm_i_q ||
                        t_opimm_sh_q || t_lui_q || t_auipc_q || t_jal_q ||
                        t_jalr_q || t_load_q || t_csr_q || t_tmemrd_q ||
                        t_tlookup_q || t_sfu_q || t_shldw_q;

    // The immediate: the seven §2.1 forms under one-hot selects, ORed.
    logic sel_i, sel_s, sel_b, sel_u, sel_j, sel_z, sel_sh;
    logic [31:0] dec_imm;

    assign sel_i  = t_opimm_i_q || t_jalr_q || t_load_q || t_shldw_q ||
                    t_tlookup_q;
    assign sel_s  = t_store_q || t_shst_q;
    assign sel_b  = t_branch_q || t_setrpc_q;
    assign sel_u  = t_lui_q || t_auipc_q;
    assign sel_j  = t_jal_q;
    assign sel_sh = t_opimm_sh_q;
    // The zero-extended imm12 forms: tensor rows, TWAIT / CPWAIT thresholds, the SFU function id
    // and the TMEMBASE base.
    assign sel_z  = t_tmma_q || t_tmemrd_q || t_tmemz_q || t_twait_q ||
                    t_sfu_q || t_tmembase_q || t_tmemld_q || t_cpwait_q;

    assign dec_imm = ({32{sel_i}}  & imm_i)
                   | ({32{sel_s}}  & imm_s)
                   | ({32{sel_b}}  & imm_b)
                   | ({32{sel_u}}  & imm_u)
                   | ({32{sel_j}}  & imm_j)
                   | ({32{sel_z}}  & imm_z)
                   | ({32{sel_sh}} & imm_shamt);

    // Decode's own §4.2 static prediction: a backward branch (a negative
    // B-immediate, whose sign IS the instruction's sign bit) is predicted
    // taken, JAL always, JALR never. The predicted TARGET is always pc + imm,
    // so this one bit reconstructs the whole prediction at resolve.
    logic dec_predicted_taken;

    assign dec_predicted_taken = (t_branch_q && dq_word_q[31]) || t_jal_q;

    // ---- the decoded entry -------------------------------------------------
    // The complete entry, `dec_invalid` included; the pending slot loads it. `rd` carries the
    // encoded field on every form, qualified downstream by `has_rd` (§4.7).
    issue_pkg::ib_entry_t dec_entry;

    always_comb begin
        dec_entry.pc               = dq_pc_q;
        dec_entry.unit             = dec_unit;
        dec_entry.op               = dec_op;
        dec_entry.has_rd           = dec_has_rd;
        dec_entry.rd               = rd_f;
        dec_entry.rs1              = dec_rs1;
        dec_entry.rs2              = dec_rs2;
        dec_entry.imm              = dec_imm;
        dec_entry.predicted_taken  = dec_predicted_taken;
        dec_entry.is_barrier       = t_barrier_q;
        dec_entry.is_gbarrier      = t_gbarrier_q;
        dec_entry.is_twait         = t_twait_q;
        dec_entry.is_cpwait        = t_cpwait_q;
        dec_entry.is_tmembase      = t_tmembase_q;
        dec_entry.is_ebreak        = t_ebreak_q;
        dec_entry.is_invalid       = dec_invalid;
        dec_entry.is_ecall         = t_ecall_q;
        // JOIN pops the divergence stack and may redirect on JOIN_SWITCH, so
        // it enters the branch shadow; SETRPC only arms the pending
        // reconvergence PC and never redirects, so it does not (§2.6, §4.2).
        dec_entry.shadow_setting   = t_branch_q || t_jal_q || t_jalr_q ||
                                     t_join_q;
        dec_entry.is_tensor_writer = t_tmma_q || t_tmemz_q || t_tmemld_q;
        dec_entry.is_cpasync       = t_cpasync_q;
        dec_entry.is_cpshape       = t_cpshape_q;
        dec_entry.is_setrpc        = t_setrpc_q;
        dec_entry.is_tmemrd        = t_tmemrd_q;
        dec_entry.is_load          = t_load_q || t_shldw_q;
        dec_entry.is_store         = t_store_q || t_shst_q;
        dec_entry.is_shared        = t_shldw_q || t_shst_q;
    end

    // ---- the push face -----------------------------------------------------
    // `pend_valid_q` selects the pending entry, else the rank's; the rank is frozen while the
    // slot is occupied, so the two never compete. `unit` and `op` fold `dec_invalid` into this
    // mux rather than reading `dec_entry` (design note, the `dec_invalid` fold).
    always_comb begin
        push_entry      = pend_valid_q ? pend_entry_q : dec_entry;
        push_entry.unit = pend_valid_q
                        ? pend_entry_q.unit
                        : (unit_p | ({UNIT_W{dec_invalid}} & U_SYSTEM));
        push_entry.op   = pend_valid_q
                        ? pend_entry_q.op
                        : (op_p | ({OP_W{dec_invalid}} & OP_INV_C));
    end

    // ---- §8 pending bits of the staged entries (design note, maintenance) ----
    // A set or clear naming x0 is a no-op, as in `scoreboard` (§7).
    logic set_arm;
    logic clr_arm;
    assign set_arm = set_prev_valid_q && (set_prev_reg_q != {DEST_W{1'b0}});
    assign clr_arm = cmt_valid_q      && (cmt_dest_q     != {DEST_W{1'b0}});

    // Warp qualification, one compare per stage per port.
    logic set_w_dq, clr_w_dq, set_w_pd, clr_w_pd;
    assign set_w_dq = set_arm && (set_prev_warp_q == dq_warp_q);
    assign clr_w_dq = clr_arm && (cmt_warp_q      == dq_warp_q);
    assign set_w_pd = set_arm && (set_prev_warp_q == pend_warp_q);
    assign clr_w_pd = clr_arm && (cmt_warp_q      == pend_warp_q);

    // The rank's three RAW fields against both ports.
    logic [PEND_W-1:0] dq_setm, dq_clrm;
    assign dq_setm[P_RS1] = set_w_dq && (set_prev_reg_q == rs1_f);
    assign dq_setm[P_RS2] = set_w_dq && (set_prev_reg_q == rs2_f);
    assign dq_setm[P_RD]  = set_w_dq && (set_prev_reg_q == rd_f);
    assign dq_clrm[P_RS1] = clr_w_dq && (cmt_dest_q     == rs1_f);
    assign dq_clrm[P_RS2] = clr_w_dq && (cmt_dest_q     == rs2_f);
    assign dq_clrm[P_RD]  = clr_w_dq && (cmt_dest_q     == rd_f);

    // Each raw field's bit this cycle: the pre-read on the rank's first cycle (`dq_fresh_q`),
    // the maintained flop on later ones.
    logic [PEND_W-1:0] dq_pb_eff;
    assign dq_pb_eff[P_RS1] = dq_fresh_q ? pre_rs1_h_q[dq_word_q[19]]
                                         : dq_pb_q[P_RS1];
    assign dq_pb_eff[P_RS2] = dq_fresh_q ? pre_rs2_h_q[dq_word_q[24]]
                                         : dq_pb_q[P_RS2];
    assign dq_pb_eff[P_RD]  = dq_fresh_q ? pre_rd_h_q[dq_word_q[11]]
                                         : dq_pb_q[P_RD];

    // The RAW-field maintenance, `upd(t) = (V(t-1) | set(t-1)) & ~clr(t)`.
    logic [PEND_W-1:0] dq_pb_upd;
    assign dq_pb_upd[P_RS1] = (dq_pb_eff[P_RS1] || dq_setm[P_RS1]) &&
                              !dq_clrm[P_RS1];
    assign dq_pb_upd[P_RS2] = (dq_pb_eff[P_RS2] || dq_setm[P_RS2]) &&
                              !dq_clrm[P_RS2];
    assign dq_pb_upd[P_RD]  = (dq_pb_eff[P_RD]  || dq_setm[P_RD])  &&
                              !dq_clrm[P_RD];

    // The rank's bits as the pushed entry carries them: the §4.5 field rules applied to the read.
    // `rs1` counts only under `use_rs1`; the rs2 slot takes rs2 under `use_rs2` or rd for TMMA
    // (§4.4), else zero. `use_rs2` and `use_rd_as_rs2` are disjoint.
    logic              dq_sb_rs2;
    logic [PEND_W-1:0] dq_push_pend;

    assign dq_sb_rs2 = (use_rs2 && dq_pb_eff[P_RS2]) ||
                       (use_rd_as_rs2 && dq_pb_eff[P_RD]);

    assign dq_push_pend[P_RS1] = use_rs1 &&
                                 (dq_pb_eff[P_RS1] || dq_setm[P_RS1]) &&
                                 !dq_clrm[P_RS1];
    assign dq_push_pend[P_RS2] = (dq_sb_rs2
                                  || (dq_setm[P_RS2] && use_rs2)
                                  || (dq_setm[P_RD]  && use_rd_as_rs2))
                                 && !(dq_clrm[P_RS2] && use_rs2)
                                 && !(dq_clrm[P_RD]  && use_rd_as_rs2);
    assign dq_push_pend[P_RD]  = dq_pb_upd[P_RD];

    // The pending slot's bits, against its decoded field ids. A field decoded to x0 holds a zero
    // bit that stays zero, since both ports discard register 0.
    logic [PEND_W-1:0] pend_setm, pend_clrm, pend_push_pend;
    assign pend_setm[P_RS1] = set_w_pd && (set_prev_reg_q == pend_rs1_q);
    assign pend_setm[P_RS2] = set_w_pd && (set_prev_reg_q == pend_rs2_q);
    assign pend_setm[P_RD]  = set_w_pd && (set_prev_reg_q == pend_rd_q);
    assign pend_clrm[P_RS1] = clr_w_pd && (cmt_dest_q     == pend_rs1_q);
    assign pend_clrm[P_RS2] = clr_w_pd && (cmt_dest_q     == pend_rs2_q);
    assign pend_clrm[P_RD]  = clr_w_pd && (cmt_dest_q     == pend_rd_q);

    assign pend_push_pend[P_RS1] = (pend_pb_q[P_RS1] || pend_setm[P_RS1]) &&
                                   !pend_clrm[P_RS1];
    assign pend_push_pend[P_RS2] = (pend_pb_q[P_RS2] || pend_setm[P_RS2]) &&
                                   !pend_clrm[P_RS2];
    assign pend_push_pend[P_RD]  = (pend_pb_q[P_RD]  || pend_setm[P_RD])  &&
                                   !pend_clrm[P_RD];

    assign push_pend_bits = pend_valid_q ? pend_push_pend : dq_push_pend;

    // ---- state ------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dq_valid_q   <= 1'b0;
            dq_fresh_q   <= 1'b0;
            pend_valid_q <= 1'b0;
        end else begin
            dq_valid_q   <= dq_valid_d;
            dq_fresh_q   <= fd_take;
            pend_valid_q <= pend_valid_d;
        end
    end

    // The exported one-hots are reset because zero encodes an empty slot. Each tracks its slot's
    // valid bit: `|dq_oh_q == dq_valid_q`, `|pend_oh_q == busy_q`.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dq_oh_q   <= {NUM_WARPS{1'b0}};
            pend_oh_q <= {NUM_WARPS{1'b0}};
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                dq_oh_q[w]   <= fd_take
                              ? fd_oh_q[w]
                              : (busy_q & dq_oh_q[w] & ~rdr_oh_q[w]);
                pend_oh_q[w] <= pend_load
                              ? dq_oh_q[w]
                              : (pend_oh_q[w] & ~rdr_oh_q[w] & full_q[w]);
            end
        end
    end

    // no-reset: the rank's payload is consumed only while dq_valid_q (reset)
    // is set, and its §8 pre-read only while dq_fresh_q (reset) is set too.
    always_ff @(posedge clk) begin
        if (fd_take) begin
            dq_word_q    <= fd_instr_q[31:7];
            dq_pc_q      <= fd_pc_q;
            dq_warp_q    <= fd_warp_q;
            t_op_alu_q   <= t_op_alu;
            t_op_md_q    <= t_op_md;
            t_opimm_i_q  <= t_opimm_i;
            t_opimm_sh_q <= t_opimm_sh;
            t_lui_q      <= t_lui;
            t_auipc_q    <= t_auipc;
            t_jal_q      <= t_jal;
            t_jalr_q     <= t_jalr;
            t_branch_q   <= t_branch;
            t_load_q     <= t_load;
            t_store_q    <= t_store;
            t_fence_q    <= t_fence;
            t_ecall_q    <= t_ecall;
            t_ebreak_q   <= t_ebreak;
            t_csr_q      <= t_csr;
            t_tmma_q     <= t_tmma;
            t_tmemrd_q   <= t_tmemrd;
            t_tmemz_q    <= t_tmemz;
            t_twait_q    <= t_twait;
            t_setrpc_q   <= t_setrpc;
            t_join_q     <= t_join;
            t_tlookup_q  <= t_tlookup;
            t_sfu_q      <= t_sfu;
            t_barrier_q  <= t_barrier;
            t_tmembase_q <= t_tmembase;
            t_shldw_q    <= t_shldw;
            t_tmemld_q   <= t_tmemld;
            t_cpasync_q  <= t_cpasync;
            t_cpshape_q  <= t_cpshape;
            t_cpwait_q   <= t_cpwait;
            t_shst_q     <= t_shst;
            t_gbarrier_q <= t_gbarrier;
        end
    end

    // The rank's §8 bits advance on held cycles only; otherwise the rank drains. Unreset: the
    // flop is read only when `dq_valid_q && !dq_fresh_q`, which follows a held edge.
    always_ff @(posedge clk) begin
        if (busy_q) begin
            dq_pb_q <= dq_pb_upd;
        end
    end

    // no-reset: pend_entry_q / pend_warp_q / the §8 group are consumed only
    // while pend_valid_q (reset) is set.
    // The slot loads a refused rank entry, with the §8 triple the rank would have pushed, and
    // then holds it while its §8 bits advance.
    always_ff @(posedge clk) begin
        if (pend_load) begin
            pend_entry_q <= dec_entry;
            pend_warp_q  <= dq_warp_q;
            pend_pb_q    <= dq_push_pend;
            pend_rs1_q   <= dec_rs1;
            pend_rs2_q   <= dec_rs2;
            pend_rd_q    <= rd_f;
        end else if (pend_valid_q) begin
            pend_pb_q    <= pend_push_pend;
        end
    end

endmodule
