// decode_unit — the §4.2 decode stage: the instruction-word decode map, the
// pending-entry slot, and the backpressure bit that stalls fetch. Sim mirror:
// `DecodeStage` (sim/include/gpu_sim/timing/decode_stage.h), whose reference
// decode map is `Decoder::decode` (sim/src/decoder.cpp) and whose authority is
// spec §2 (ISA), §4.2 (frontend) and §4.5 (the unit-local `op` encodings).
//
// Three faces, each with its timing_discipline.md classification:
//
//   FETCH REGISTER IN (REGISTERED forward, §4.2). `fd_valid_q` / `fd_warp_q` /
//   `fd_pc_q` / `fd_instr_q` are the fetch stage's output flops — the sim's
//   `FetchStage::current_output`. This is the whole input of the unit: decode
//   reads no architectural state and holds none but its own pending slot.
//
//   PUSH FACE OUT (the write port of `instr_buffer`, §4.2). `push_valid` /
//   `push_warp` / `push_entry` are COMBINATIONAL off the fetch register and
//   the pending slot, because the buffer's flops ARE this stage's output
//   register: the decode map runs between the fetch register and the buffer
//   write, so a word standing on `fd_instr_q` during cycle N is an
//   `ib_entry_t` in the buffer at N's edge. ONE registered edge, exactly the
//   sim's shape. `busy_q` is the stage's registered backward export.
//
//   BACKWARD CONTROL IN (COMBINATIONAL backward). `full_q` is the buffer's
//   committed per-warp fullness (§4.2 decode backpressure) and `rdr_valid` /
//   `rdr_warp` the §4.2 branch redirect resolved on the ALU. Both are read
//   mid-cycle and both take effect at the same edge; neither has a registered
//   slot anywhere on its path, which is what makes a redirect and the buffer
//   flush it causes land in the same cycle.
//
// ---------------------------------------------------------------------
// THE PENDING SLOT AND `busy_q` (§4.2 "Decode backpressure")
//
// A decoded entry whose target warp's buffer is full cannot be pushed, so it
// is held in `pend_q` and retried on the following cycles. `busy_q` is that
// slot's valid bit read straight off the flop — the sim's `current_busy()` —
// and fetch consumes it as a full stall, so the fetch register holds its word
// for as long as the slot is occupied and nothing is lost.
//
// THE STALL AND THE PULL READ THE SAME BIT. While `pend_valid_q` is set decode
// pulls no fetch word at all, under any condition, and `busy_q` is that same
// flop unmodified — so a consumer that holds its word whenever `busy_q` stands
// can never have that word enrolled twice. The unit owes that standalone: it
// is the whole of what a producer driving this face may rely on, and it has to
// hold whether the words arriving here come from a fetch stage that tracks its
// own instructions in flight or from a generator that tracks nothing.
//
// `busy_q` is REGISTERED and therefore does NOT fall in the cycle the pending
// entry finally pushes; it falls at that cycle's edge. That one cycle of
// conservatism is the sim's, and it is what makes the fetch-side test a read
// of a flop rather than a function of this cycle's buffer state.
//
// `pend_oh_q` is exported beside it for the same consumer. A held entry is
// one instruction already taken out of the stream and owed a buffer slot in
// its warp, so the fetch scan has to count it against that warp's remaining
// room — and to count it, it has to know which warp. The port needs no valid
// companion: `busy_q` IS the slot's valid bit, so the pair travels as the
// valid and the payload of one register and the two cannot disagree. It is
// exported as a ONE-HOT, decoded from `fd_warp_q` at the load edge (a flop-
// to-flop decode under the slot's own enable), because the consumer reads it
// per warp at the head of the path that ends at the instruction image's
// address: a bit read there is one lookup level cheaper than a decode. The
// slot's own binary copy stays internal for the fullness read, the redirect
// compare and the push mux.
//
// ---------------------------------------------------------------------
// REDIRECT (§4.2 "Branch handling" point 3)
//
// `rdr_valid && rdr_warp == pend_warp_q` drops the pending entry in the same
// cycle the branch resolves, and the same wires flush that warp's buffer at
// `instr_buffer`. A fetch word belonging to the redirected warp is likewise
// ignored this cycle: the fetch register's Q does not change mid-cycle, so the
// doomed word still stands on `fd_instr_q` and the consumer masks its own read
// — the same encoding the sim's frontend uses.
//
// DECODE HAS NO FAULT ROLE (§4.2, §4.8.4 point 2). `EBREAK` and the
// no-legal-decode `INVALID` are enrolled into the instruction buffer like
// every other instruction and register their panic at ISSUE, behind the
// scheduler's branch-shadow gate — which is exactly what makes a
// speculatively fetched `EBREAK` in a branch shadow harmless. There is no
// panic, no halt and no special deferral anywhere in this unit.
//
// ---------------------------------------------------------------------
// SOURCE-REGISTER ZEROING IS LOAD-BEARING (§7, §8)
//
// `ib_entry_t` carries no source-count field: the scoreboard reads `rs1` and
// `rs2` unconditionally and excludes only x0. Every instruction form whose
// `rs1`/`rs2` bit positions are really immediate bits — LUI, AUIPC, JAL, the
// issue-consumed control ops, every illegal word — must therefore leave those
// fields at x0, or it would manufacture a RAW dependency on a register no
// instruction writes and hold its warp forever. BOTH fields are therefore
// masked: `use_rs1` / `use_rs2` are the OR of the forms that really read a
// source register, and a form that does not appear in them reads x0. That
// opt-in is what the sim expresses as a per-form source count.
//
// TMMA is the one form whose sources are not the encoded source fields: the
// §4.4 field mux is decode-side, so `rs2` carries the rd-FIELD register (the
// weight scratchpad base) and `has_rd` is 0. No third GPRF read port exists
// and the operand collector has no TMMA case.
//
// ---------------------------------------------------------------------
// THE MAP IS FLAT (§4.5): ONE-HOT FORM TERMS AND MASKED ORs
//
// The map is three levels of pure combinational width, with no mux chain and
// no post-decode override anywhere on a field's path:
//
//   1. THE KEY. Opcode one-hots, funct3 predicates, funct7 class compares and
//      the reserved-field zero tests. Each is a function of instruction-word
//      bits alone.
//
//   2. THE FORM TERMS, `t_*`. One signal per decoded form, and each is
//      LEGALITY-QUALIFIED: a form term is asserted only for encodings §4.8.3
//      accepts, so `t_branch` is low for the reserved BRANCH funct3 values and
//      `t_sfu` is low when the SFU reserved field is nonzero. The whole
//      legality question is answered here, once, in parallel with the fields
//      rather than in series ahead of them. `legal` is the OR of the terms and
//      `is_invalid` its complement — the terms are the single source of truth
//      about what decodes, so a form that is added or restricted is changed in
//      exactly one place.
//
//   3. THE FIELDS, each a MASKED OR over the form terms. Because every term is
//      already legality-qualified, an illegal word asserts none of them and
//      every masked OR reads all-zero by construction: the x0 sources, the
//      zero immediate and the cleared class flags of the §4.8.3 INVALID entry
//      fall out of the structure with no override to apply them. Only the four
//      bits that must carry a POSITIVE value for INVALID — the two set bits of
//      `unit`'s UNIT_SYSTEM code and the two of `op`'s SYS_OP_INVALID code —
//      take `is_invalid` as a term of their own.
//
// The structure is chosen for depth, not taste. A case chain over opcode and
// funct3 puts a mux tree in series with the decode key and then a legality
// override in series with the tree; the masked OR puts one level of
// conjunction and one of disjunction after the key, and the widest field —
// the immediate — collapses further, because the seven RV32 immediate forms
// share instruction bits so densely that no output bit has more than three
// distinct sources.
module decode_unit #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W
) (
    input  logic                 clk,
    input  logic                 rst_n,

    // ---- fetch->decode register in (REGISTERED forward, §4.2) -------------
    input  logic                 fd_valid_q,
    input  logic [WARP_W-1:0]    fd_warp_q,
    input  logic [31:0]          fd_pc_q,
    input  logic [31:0]          fd_instr_q,

    // ---- instruction-buffer push face out (the buffer's write port) -------
    // Combinational off the fetch register and the pending slot; the buffer's
    // flops are this stage's output register (header).
    output logic                 push_valid,
    output logic [WARP_W-1:0]    push_warp,
    output issue_pkg::ib_entry_t push_entry,

    // ---- decode backpressure out (REGISTERED forward, §4.2) ---------------
    // The pending slot's valid bit, read by fetch as a full stall.
    output logic                 busy_q,

    // ---- pending-slot target out (REGISTERED forward, §4.2) ---------------
    // The warp the held entry is owed to, as a one-hot, for the fetch stage's
    // eligibility scan. Meaningful exactly while `busy_q` stands, which is the
    // slot's own valid bit unmodified (header) — hence no second valid port
    // here.
    output logic [NUM_WARPS-1:0] pend_oh_q,

    // ---- backward control in (COMBINATIONAL backward) ---------------------
    // `full_q` is `instr_buffer`'s committed per-warp fullness; `rdr_*` is the
    // §4.2 branch redirect the ALU resolves, which drops a pending entry of
    // the named warp in the cycle it is asserted.
    input  logic [NUM_WARPS-1:0] full_q,
    input  logic                 rdr_valid,
    input  logic [WARP_W-1:0]    rdr_warp
);

    // Body aliases: qualify once (rtl_coding_standard.md § Imports).
    localparam int unsigned OP_W   = issue_pkg::OP_W;
    localparam int unsigned DEST_W = issue_pkg::DEST_W;
    localparam int unsigned UNIT_W = issue_pkg::UNIT_W;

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

    // The three §6.4 identity CSRs, 0xC00/0xC01/0xC02: the high ten address
    // bits are common and the low two are the `ALU_CSR_*` id (§4.5).
    localparam logic [9:0] CSR_ID_HI = 10'h300;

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

    // ---- instruction-word fields ------------------------------------------
    logic [6:0]        opcode;
    logic [2:0]        f3;
    logic [6:0]        f7;
    logic [DEST_W-1:0] rd_f;
    logic [DEST_W-1:0] rs1_f;
    logic [DEST_W-1:0] rs2_f;
    logic [11:0]       imm12;

    assign opcode = fd_instr_q[6:0];
    assign rd_f   = fd_instr_q[11:7];
    assign f3     = fd_instr_q[14:12];
    assign rs1_f  = fd_instr_q[19:15];
    assign rs2_f  = fd_instr_q[24:20];
    assign f7     = fd_instr_q[31:25];
    assign imm12  = fd_instr_q[31:20];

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

    assign imm_i     = {{20{fd_instr_q[31]}}, fd_instr_q[31:20]};
    assign imm_s     = {{20{fd_instr_q[31]}}, fd_instr_q[31:25], fd_instr_q[11:7]};
    assign imm_b     = {{19{fd_instr_q[31]}}, fd_instr_q[31], fd_instr_q[7],
                        fd_instr_q[30:25], fd_instr_q[11:8], 1'b0};
    assign imm_u     = {fd_instr_q[31:12], 12'd0};
    assign imm_j     = {{11{fd_instr_q[31]}}, fd_instr_q[31], fd_instr_q[19:12],
                        fd_instr_q[20], fd_instr_q[30:21], 1'b0};
    assign imm_z     = {20'd0, imm12};
    assign imm_shamt = {27'd0, fd_instr_q[24:20]};

    // ---- level 1: the decode key ------------------------------------------
    // Opcode one-hots, funct3 predicates, funct7 class compares and the
    // reserved-field zero tests. Every one reads instruction-word bits alone,
    // so the whole key resolves in parallel with the immediate candidates.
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

    // funct3 predicates. Each reads the three funct3 bits and nothing else.
    logic f3_shift;    // the I-type shifts, whose immediate is a shamt
    logic f3_alt_ok;   // the two R-type funct3 values funct7 0x20 is legal on
    logic f3_br_ok;    // BRANCH reserves funct3 0x2 and 0x3 (§2.1)
    logic f3_ld_ok;    // LOAD reserves funct3 0x3, 0x6 and 0x7 (§2.1)
    logic f3_st_ok;    // STORE has no sign-extending or doubleword form
    logic f3_tn_row;   // the custom-0 forms carrying a zero-extended imm12
    logic f3_sh_row;   // the custom-2 forms carrying a zero-extended imm12

    assign f3_shift  = (f3 == F3_SLL) || (f3 == F3_SRL_SRA);
    assign f3_alt_ok = (f3 == F3_ADD_SUB) || (f3 == F3_SRL_SRA);
    assign f3_br_ok  = (f3 != 3'h2) && (f3 != 3'h3);
    assign f3_ld_ok  = (f3 != 3'h3) && (f3 != 3'h6) && (f3 != 3'h7);
    assign f3_st_ok  = (f3 <= 3'h2);
    assign f3_tn_row = (f3 <= F3_TWAIT);
    assign f3_sh_row = (f3 == F3_TMEMBASE) || (f3 == F3_TMEMLD) ||
                       (f3 == F3_CPWAIT);

    // Reserved-field and address tests. The SFU reserved field is written as
    // two four-bit halves deliberately: each half resolves alongside the
    // opcode one-hots, so `t_sfu` below reads six one-level signals and lands
    // in the same rank as every other form term instead of one behind them.
    logic sfu_rsv_hi, sfu_rsv_lo;
    logic sys_imm_z, sys_imm_one, csr_hi_ok, csr_lo_ok, rs1_x0;

    assign sfu_rsv_hi  = ~|fd_instr_q[31:28];
    assign sfu_rsv_lo  = ~|fd_instr_q[27:24];
    assign sys_imm_z   = (imm12 == 12'd0);
    assign sys_imm_one = (imm12 == 12'd1);
    assign csr_hi_ok   = (imm12[11:2] == CSR_ID_HI);
    assign csr_lo_ok   = (imm12[1:0] != 2'd3);
    assign rs1_x0      = (rs1_f == {DEST_W{1'b0}});

    // ---- level 2: the legality-qualified form terms ------------------------
    // One signal per decoded form, each false for every encoding §4.8.3
    // rejects. The illegal set is therefore "no term asserted" — including the
    // reserved custom-0 / custom-2 funct3 0x7, everything but funct3 0x2 in
    // custom-3, and every unrecognized opcode, for which no one-hot fires.
    logic t_op_alu, t_op_md, t_opimm_i, t_opimm_sh, t_lui, t_auipc, t_jal;
    logic t_jalr, t_branch, t_load, t_store, t_fence;
    logic t_ecall, t_ebreak, t_csr;
    logic t_tmma, t_tmemrd, t_tmemz, t_twait, t_setrpc, t_join;
    logic t_tlookup, t_sfu;
    logic t_barrier, t_tmembase, t_shldw, t_tmemld, t_cpasync, t_cpshape;
    logic t_cpwait, t_shst;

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
    // one of the three §6.4 identity registers (§4.8.3, §6.4).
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
    assign t_shst     = o_shst && (f3 == F3_SHW);

    logic legal;
    logic dec_invalid;

    assign legal = t_op_alu || t_op_md || t_opimm_i || t_opimm_sh || t_lui ||
                   t_auipc || t_jal || t_jalr || t_branch || t_load ||
                   t_store || t_fence || t_ecall || t_ebreak || t_csr ||
                   t_tmma || t_tmemrd || t_tmemz || t_twait || t_setrpc ||
                   t_join || t_tlookup || t_sfu || t_barrier || t_tmembase ||
                   t_shldw || t_tmemld || t_cpasync || t_cpshape ||
                   t_cpwait || t_shst;
    assign dec_invalid = !legal;

    // ---- level 3: the fields, each a masked OR over the form terms ---------

    // The ARITH function code. funct3 selects the base function and funct7
    // 0x20 promotes ADD to SUB and SRL to SRA — both a +1 in the §4.5 code
    // assignment, so the promotion is one OR rather than a second decode. The
    // ADD arm takes `o_op` because on an I-type the upper immediate half is
    // not a funct7 at all: ADDI with a negative immediate stays ADD.
    logic [3:0] fn_base;
    logic       fn_alt;
    logic [3:0] alu_fn;

    always_comb begin
        case (f3)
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

    assign fn_alt = f7_alt && (((f3 == F3_ADD_SUB) && o_op) ||
                               (f3 == F3_SRL_SRA));
    assign alu_fn = fn_base | {3'd0, fn_alt};

    // The routed unit. UNIT_ALU is the all-zero code, so every ALU-path form
    // contributes no term and the OR reads it by default. INVALID is the one
    // non-form producer here: it routes to UNIT_SYSTEM, where it is
    // issue-consumed off `is_invalid` and reaches no unit (§4.8.3).
    localparam logic [UNIT_W-1:0] U_MULTIPLY = dispatch_pkg::UNIT_MULTIPLY;
    localparam logic [UNIT_W-1:0] U_DIVIDE   = dispatch_pkg::UNIT_DIVIDE;
    localparam logic [UNIT_W-1:0] U_LDST     = dispatch_pkg::UNIT_LDST;
    localparam logic [UNIT_W-1:0] U_SFU      = dispatch_pkg::UNIT_SFU;
    localparam logic [UNIT_W-1:0] U_SYSTEM   = dispatch_pkg::UNIT_SYSTEM;
    localparam logic [UNIT_W-1:0] U_TENSOR   = dispatch_pkg::UNIT_TENSOR;
    localparam logic [UNIT_W-1:0] U_COPY     = dispatch_pkg::UNIT_COPY;

    logic u_mul, u_div, u_ldst, u_sfu, u_system, u_tensor, u_copy;
    logic [UNIT_W-1:0] dec_unit;

    assign u_mul    = t_op_md && !f3[2];
    assign u_div    = t_op_md &&  f3[2];
    assign u_ldst   = t_load || t_store || t_shldw || t_shst;
    assign u_sfu    = t_tlookup || t_sfu;
    assign u_system = t_barrier || t_twait || t_cpwait || t_tmembase ||
                      t_ecall || t_ebreak || dec_invalid;
    assign u_tensor = t_tmma || t_tmemz || t_tmemld;
    assign u_copy   = t_cpasync;

    assign dec_unit = ({UNIT_W{u_mul}}    & U_MULTIPLY)
                    | ({UNIT_W{u_div}}    & U_DIVIDE)
                    | ({UNIT_W{u_ldst}}   & U_LDST)
                    | ({UNIT_W{u_sfu}}    & U_SFU)
                    | ({UNIT_W{u_system}} & U_SYSTEM)
                    | ({UNIT_W{u_tensor}} & U_TENSOR)
                    | ({UNIT_W{u_copy}}   & U_COPY);

    // The unit-local op (§4.5). Six forms — FENCE, SETRPC, CPSHAPE, TLOOKUP,
    // BARRIER and CPASYNC — decode to an ALL-ZERO op, so they contribute no
    // term and the OR reads their value by default.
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

    logic [OP_W-1:0] op_arith_r, op_arith_i, op_muldiv, op_branch_v;
    logic [OP_W-1:0] op_load_v, op_store_v, op_csr_v, op_tmma_v, op_sfu_v;
    logic [OP_W-1:0] op_shldw_v, op_shst_v;
    logic [OP_W-1:0] dec_op;
    logic            sel_opimm;

    assign sel_opimm = t_opimm_i || t_opimm_sh;

    // op[4] = 0: the second source is rs2; op[4] = 1: the immediate (§4.5).
    assign op_arith_r  = {CLS_ARITH, 1'b0, 3'd0, alu_fn};
    assign op_arith_i  = {CLS_ARITH, 1'b0, 2'd0, 1'b1, alu_fn};
    // funct3[2] splits the products from the divisions at the unit select, and
    // funct3[1:0] IS each unit's variant field (§4.5).
    assign op_muldiv   = {8'd0, f3[1:0]};
    assign op_branch_v = {CLS_BRANCH, fd_instr_q[31], f3, 4'd0};
    // op[2:0] is funct3 verbatim: size, then the unsigned-load bit. The
    // scratchpad pair reuses the same wires with op[4] set; their own funct3
    // of 0x2 lands on word/unsigned-0 (§4.5).
    assign op_load_v   = {5'd0, 1'b0, 1'b0, f3};
    assign op_store_v  = {5'd0, 1'b0, 1'b1, f3};
    assign op_shldw_v  = {5'd0, 1'b1, 1'b0, f3};
    assign op_shst_v   = {5'd0, 1'b1, 1'b1, f3};
    // Every identity CSR reads a CONSTANT vector, so the op takes a writeback
    // slot and no GPRF source; the id is the address's low two bits (§4.5).
    assign op_csr_v    = {CLS_SPECIAL, 1'b0, dispatch_pkg::ALU_SP_CSR, 2'd0,
                          imm12[1:0]};
    assign op_tmma_v   = {7'd0, (f3 == F3_TMMA_HI), dispatch_pkg::TN_OP_TMMA};
    assign op_sfu_v    = {5'd0, imm12[3:0], dispatch_pkg::SFU_V_SFU};

    assign dec_op = ({OP_W{t_op_alu}}    & op_arith_r)
                  | ({OP_W{sel_opimm}}   & op_arith_i)
                  | ({OP_W{t_op_md}}     & op_muldiv)
                  | ({OP_W{t_lui}}       & OP_LUI_C)
                  | ({OP_W{t_auipc}}     & OP_AUI_C)
                  | ({OP_W{t_jal}}       & OP_JAL_C)
                  | ({OP_W{t_jalr}}      & OP_JALR_C)
                  | ({OP_W{t_branch}}    & op_branch_v)
                  | ({OP_W{t_load}}      & op_load_v)
                  | ({OP_W{t_store}}     & op_store_v)
                  | ({OP_W{t_shldw}}     & op_shldw_v)
                  | ({OP_W{t_shst}}      & op_shst_v)
                  | ({OP_W{t_ecall}}     & OP_ECAL_C)
                  | ({OP_W{t_ebreak}}    & OP_EBRK_C)
                  | ({OP_W{t_csr}}       & op_csr_v)
                  | ({OP_W{t_tmma}}      & op_tmma_v)
                  | ({OP_W{t_tmemrd}}    & OP_TMRD_C)
                  | ({OP_W{t_tmemz}}     & OP_TMZ_C)
                  | ({OP_W{t_tmemld}}    & OP_TMLD_C)
                  | ({OP_W{t_twait}}     & OP_TWT_C)
                  | ({OP_W{t_cpwait}}    & OP_CPW_C)
                  | ({OP_W{t_tmembase}}  & OP_TMB_C)
                  | ({OP_W{t_join}}      & OP_JOIN_C)
                  | ({OP_W{t_sfu}}       & op_sfu_v)
                  | ({OP_W{dec_invalid}} & OP_INV_C);

    // The source registers. `rs1`/`rs2` are x0 unless a form opts in, which is
    // what stops LUI, AUIPC, JAL, the issue-consumed control ops and every
    // illegal word from manufacturing a scoreboard dependency (header). TMMA
    // opts `rd_f` in as its second source — the §4.4 field mux is decode-side.
    logic use_rs1, use_rs2, use_rd_as_rs2;
    logic [DEST_W-1:0] dec_rs1, dec_rs2;

    assign use_rs1 = t_op_alu || t_op_md || t_opimm_i || t_opimm_sh ||
                     t_jalr || t_branch || t_load || t_store ||
                     t_tlookup || t_sfu || t_tmma || t_shldw || t_tmemld ||
                     t_cpasync || t_cpshape || t_shst;
    assign use_rs2 = t_op_alu || t_op_md || t_branch || t_store ||
                     t_cpasync || t_cpshape || t_shst;
    assign use_rd_as_rs2 = t_tmma;

    assign dec_rs1 = {DEST_W{use_rs1}} & rs1_f;
    assign dec_rs2 = ({DEST_W{use_rs2}}       & rs2_f)
                   | ({DEST_W{use_rd_as_rs2}} & rd_f);

    logic dec_has_rd;

    assign dec_has_rd = t_op_alu || t_op_md || t_opimm_i || t_opimm_sh ||
                        t_lui || t_auipc || t_jal || t_jalr || t_load ||
                        t_csr || t_tmemrd || t_tlookup || t_sfu || t_shldw;

    // The immediate. The seven §2.1 forms are selected by one-hot masks and
    // ORed. The AND-OR is far narrower than it reads: the forms share
    // instruction bits densely — every low-half source is `fd_instr_q[24:20]`
    // or `fd_instr_q[11:7]`, and the whole upper half of five of the seven is
    // the sign bit — so no output bit has more than three distinct sources.
    logic sel_i, sel_s, sel_b, sel_u, sel_j, sel_z, sel_sh;
    logic [31:0] dec_imm;

    assign sel_i  = t_opimm_i || t_jalr || t_load || t_shldw || t_tlookup;
    assign sel_s  = t_store || t_shst;
    assign sel_b  = t_branch || t_setrpc;
    assign sel_u  = t_lui || t_auipc;
    assign sel_j  = t_jal;
    assign sel_sh = t_opimm_sh;
    // The zero-extended imm12 riders: custom-0's tensor rows and TWAIT
    // threshold, the SFU function-id word, and custom-2's TMEMBASE base,
    // TMEMLD row and CPWAIT threshold. Written against the opcode/funct3
    // groups rather than the eight individual terms so the mask stays one
    // level wide.
    assign sel_z  = (o_tensor && f3_tn_row) || t_sfu || (o_shld && f3_sh_row);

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

    assign dec_predicted_taken = (t_branch && fd_instr_q[31]) || t_jal;

    // ---- the entry ---------------------------------------------------------
    // `rd` carries the encoded field on every form, illegal words included,
    // qualified downstream by `has_rd` (§4.7).
    issue_pkg::ib_entry_t dec_entry;

    always_comb begin
        dec_entry.pc               = fd_pc_q;
        dec_entry.unit             = dec_unit;
        dec_entry.op               = dec_op;
        dec_entry.has_rd           = dec_has_rd;
        dec_entry.rd               = rd_f;
        dec_entry.rs1              = dec_rs1;
        dec_entry.rs2              = dec_rs2;
        dec_entry.imm              = dec_imm;
        dec_entry.predicted_taken  = dec_predicted_taken;
        dec_entry.is_barrier       = t_barrier;
        dec_entry.is_twait         = t_twait;
        dec_entry.is_cpwait        = t_cpwait;
        dec_entry.is_tmembase      = t_tmembase;
        dec_entry.is_ebreak        = t_ebreak;
        dec_entry.is_invalid       = dec_invalid;
        dec_entry.is_ecall         = t_ecall;
        // JOIN pops the divergence stack and may redirect on JOIN_SWITCH, so
        // it enters the branch shadow; SETRPC only arms the pending
        // reconvergence PC and never redirects, so it does not (§2.6, §4.2).
        dec_entry.shadow_setting   = t_branch || t_jal || t_jalr || t_join;
        dec_entry.is_tensor_writer = t_tmma || t_tmemz || t_tmemld;
        dec_entry.is_cpasync       = t_cpasync;
        dec_entry.is_cpshape       = t_cpshape;
        dec_entry.is_setrpc        = t_setrpc;
        dec_entry.is_tmemrd        = t_tmemrd;
        dec_entry.is_load          = t_load || t_shldw;
        dec_entry.is_store         = t_store || t_shst;
        dec_entry.is_shared        = t_shldw || t_shst;
    end

    // ---- the pending slot and the push face (§4.2) ------------------------
    // The push candidate is chosen ONCE, off registered state: `pend_valid_q`
    // decides whether this cycle pushes the pending entry or the freshly
    // decoded one, and it is a flop output, so the 110-bit payload mux and the
    // target-warp mux both stand clear of the redirect compare. (The choice is
    // exhaustive because the two are mutually exclusive by construction: the
    // pull is gated on `pend_valid_q`, so a fresh word is only ever taken with
    // the slot empty. When a redirect drops the pending entry nothing pushes
    // at all, and the payload the mux presents that cycle is unread.)
    // `pend_oh_q` is a port (the fetch-scan export above); the slot's other
    // three flops are unit-local.
    issue_pkg::ib_entry_t pend_entry_q;
    logic                 pend_valid_q;
    logic [WARP_W-1:0]    pend_warp_q;

    logic pend_drop;    // the redirect names the pending entry's warp
    logic pend_live;    // a pending entry survives into this cycle's push
    logic fd_take;      // this cycle decodes the fetch register's word
    logic pend_full;    // the pending entry's warp is full
    logic fd_full;      // the fetch word's warp is full
    logic push_pend;    // the pending entry is accepted this cycle
    logic push_fresh;   // the freshly decoded entry is accepted this cycle
    logic pend_load;    // a fresh entry is refused and enters the slot
    logic pend_valid_d;

    // BOTH fullness reads launch from a REGISTERED warp index against the
    // buffer's REGISTERED fullness vector, and the redirect selects BETWEEN
    // the two answers rather than ahead of them. The alternative — select the
    // target warp first, then read `full_q` at that index — puts a warp mux
    // and an eight-way index read in series behind the redirect compare, on a
    // path that ends at every entry flop in the buffer.
    assign pend_full = full_q[pend_warp_q];
    assign fd_full   = full_q[fd_warp_q];

    assign pend_drop = rdr_valid && (rdr_warp == pend_warp_q);
    assign pend_live = pend_valid_q && !pend_drop;

    // A word belonging to the redirected warp is masked out of the read of the
    // fetch register's Q, which does not change mid-cycle (header).
    //
    // THE PULL IS GATED ON THE SAME BIT THE STALL EXPORTS. `pend_valid_q` is
    // `busy_q`, so producer and consumer cannot disagree about what was
    // consumed: a fetch stage that holds its word while `busy_q` stands can
    // never have that word enrolled twice, whatever else happens in the
    // stalled cycle. Gating on `pend_live` instead would let a redirect that
    // drops the pending entry free the push path in a cycle whose `busy_q` was
    // already read as set — the held word would be pulled here AND presented
    // again next cycle. The redirect mask on `fd_warp_q` is a different
    // question and stays: `fd_valid_q` is registered and cannot be
    // un-presented mid-cycle, so the doomed word must be ignored where it is
    // read.
    assign fd_take = fd_valid_q && !pend_valid_q &&
                     !(rdr_valid && (rdr_warp == fd_warp_q));

    // Each candidate meets its OWN fullness answer, so the accept term is one
    // conjunction of the redirect compare with signals that were ready at the
    // start of the cycle.
    assign push_pend  = pend_live && !pend_full;
    assign push_fresh = fd_take   && !fd_full;

    assign push_valid = push_pend || push_fresh;
    assign push_warp  = pend_valid_q ? pend_warp_q : fd_warp_q;
    assign push_entry = pend_valid_q ? pend_entry_q : dec_entry;

    // The slot takes a FRESH entry the buffer refused, and holds what it has
    // whenever the buffer refuses that. A held entry is never rewritten with
    // itself, so the decoded entry reaches the slot directly rather than
    // through the push mux.
    assign pend_load    = fd_take && fd_full;
    assign pend_valid_d = (pend_live && pend_full) || pend_load;

    assign busy_q = pend_valid_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pend_valid_q <= 1'b0;
        end else begin
            pend_valid_q <= pend_valid_d;
        end
    end

    localparam logic [NUM_WARPS-1:0] WARP_BIT = {{(NUM_WARPS-1){1'b0}}, 1'b1};

    // no-reset: pend_entry_q / pend_warp_q / pend_oh_q are consumed only while
    // pend_valid_q (reset) is set — the push mux, the redirect compare, the
    // fullness read and the fetch scan's `in_pend` term are all qualified by
    // it. The one-hot is decoded here, at the load edge, so the consumer reads
    // a bit (header).
    always_ff @(posedge clk) begin
        if (pend_load) begin
            pend_entry_q <= dec_entry;
            pend_warp_q  <= fd_warp_q;
            pend_oh_q    <= WARP_BIT << fd_warp_q;
        end
    end

endmodule
