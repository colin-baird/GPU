// dispatch_pkg — the issue→dispatch spine's shared constants (spec §4.3–§4.5,
// §4.7, §7). The peer of smem_pkg/tensor_pkg for the GPRF / operand-collect /
// writeback units: the decoded dispatch bundle every execution unit's accept
// face speaks, the GPRF geometry, and the writeback arbiter's client widths.
//
// GEOMETRY RESTATEMENT RULE. WARP_W / DEST_W / LANES / WORD_W also exist in
// smem_pkg and tensor_pkg. They are restated rather than referenced because
// the package layer must be a forest, not a graph (rtl_coding_standard.md
// § Packages: the yosys default frontend rejects package→package references).
// All copies are the spec values; the merge point is the future tree-wide
// root package.
//
// ---------------------------------------------------------------------
// The decoded dispatch bundle (spec §4.4/§4.5)
//
// One dispatch_bundle_t is the SIDEBAND of one issued instruction — everything
// the operand collector forwards unchanged to the target unit's accept face.
// The two 1,024-bit operand vectors travel BESIDE it (they are the GPRF's
// read-data ports, spec §7), never inside it. Correspondence with the sim's
// DispatchInput (timing/operand_collector.h) and the IssueOutput it latches:
//     warp        <- IssueOutput::warp_id
//     pc          <- IssueOutput::pc
//     unit        <- decoded.target_unit
//     op          <- the unit-local operation select (see below)
//     has_rd      <- decoded.has_rd
//     rd          <- decoded.rd
//     rs1 / rs2   <- decoded.rs1 / decoded.rs2 — the two resolved GPRF read
//                    addresses. TMMA's rd-field-as-source is a DECODE-side
//                    field mux (spec §4.4): rs2 already carries the rd-field
//                    register for TMMA, so the operand collector has no TMMA
//                    special case and no third read port exists.
//     imm         <- decoded.imm (sign-extended; TMEM row immediates ride the
//                    low 12 bits zero-extended per §2.2)
//     active_mask <- trace.active_mask (§2.6; non-zero at issue)
//
// THE `op` FIELD is the unit-local operation select: the target unit is named
// by `unit`, and `op` carries that unit's own sub-operation encoding (ALU
// function + branch condition/prediction, MUL/DIV variant, memory op + size,
// SFU function id, tensor op form). Its per-unit encodings are fixed at each
// unit's bring-up — the field exists now, at a width sized to hold the
// largest per-unit need enumerable from the ISA (§2.1–§2.7), so the bundle's
// physical shape is what the spine's fits price and later unit bring-ups are
// field audits, not reshapes.
//
// ---------------------------------------------------------------------
// GPRF geometry (spec §7)
//
// 32 banks, one per thread lane; bank address = {warp, register_index}, so
// warp selection is RAM ADDRESSING, never a mux. Each bank is one
// prim_ram_sdp 256×32 (NUM_WARPS × NUM_REGS deep) per read-port replica —
// 2R+1W via replication, 2 M10K per lane, 64 total. Lane N of every warp
// maps to bank N in both directions (read and writeback), so the spine is
// crossbar-free: the P11 32-lane×32-bank permutation hazard structurally
// cannot arise.
//
// UNUSEDPARAM waiver: this package serves several tops, each using a subset
// of its constants (smem_pkg precedent).
/* verilator lint_off UNUSEDPARAM */
package dispatch_pkg;

    // ---- warp/lane geometry (spec §3; == smem_pkg's copies) ----------------
    localparam int LANES     = 32;              // WARP_SIZE
    localparam int WORD_W    = 32;
    localparam int NUM_WARPS = 8;               // MAX_WARPS (spec §3)
    localparam int WARP_W    = 3;               // $clog2(NUM_WARPS)
    localparam int DEST_W    = 5;               // RV32 architectural reg id
    localparam int NUM_REGS  = 32;              // per-thread registers (§7)

    // ---- GPRF geometry (spec §7) -------------------------------------------
    // Bank address = {warp, reg}: warp in the high bits, register index low.
    localparam int GPRF_DEPTH  = NUM_WARPS * NUM_REGS;   // 256
    localparam int GPRF_ADDR_W = WARP_W + DEST_W;        // 8
    // One warp-wide operand vector: lane i at [i*WORD_W +: WORD_W].
    localparam int OPERAND_W   = LANES * WORD_W;         // 1024
    // The §4.7 freeze's skid-select replicas per wide fixed unit: the
    // arbiter's stall bank carries this many extra copies for each of the
    // ALU, multiply and SFU units, one per LANES/WB_SKID_REPL-lane band of
    // the unit's presented writeback face, so no single replica steers the
    // whole OPERAND_W-bit skid select. Physical only; every copy carries the
    // same value on every cycle.
    localparam int unsigned WB_SKID_REPL = 4;

    // The banded skid select the three wide units share: band b of the
    // presented face takes the skid rank when replica b of the stall is
    // high, else the result rank. One form for the data and one for the
    // mask, so the three units cannot drift apart.
    function automatic logic [OPERAND_W-1:0] wb_skid_data(
        input logic [WB_SKID_REPL-1:0] stall_skid,
        input logic [OPERAND_W-1:0]    skid_rank,
        input logic [OPERAND_W-1:0]    result_rank);
        localparam int unsigned BAND = OPERAND_W / WB_SKID_REPL;
        for (int unsigned b = 0; b < WB_SKID_REPL; b++) begin
            wb_skid_data[b*BAND +: BAND] = stall_skid[b] ? skid_rank[b*BAND +: BAND]
                                                         : result_rank[b*BAND +: BAND];
        end
    endfunction

    function automatic logic [LANES-1:0] wb_skid_mask(
        input logic [WB_SKID_REPL-1:0] stall_skid,
        input logic [LANES-1:0]        skid_rank,
        input logic [LANES-1:0]        result_rank);
        localparam int unsigned BAND = LANES / WB_SKID_REPL;
        for (int unsigned b = 0; b < WB_SKID_REPL; b++) begin
            wb_skid_mask[b*BAND +: BAND] = stall_skid[b] ? skid_rank[b*BAND +: BAND]
                                                         : result_rank[b*BAND +: BAND];
        end
    endfunction

    // ---- execution units (spec §4.5/§4.6) ----------------------------------
    // Mirrors the sim's ExecUnit enum order (gpu_sim/types.h) so trace-record
    // unit tokens, sim lockstep references, and this encoding agree by value.
    typedef enum logic [2:0] {
        UNIT_ALU      = 3'd0,
        UNIT_MULTIPLY = 3'd1,
        UNIT_DIVIDE   = 3'd2,
        UNIT_LDST     = 3'd3,
        UNIT_SFU      = 3'd4,
        UNIT_SYSTEM   = 3'd5,
        UNIT_TENSOR   = 3'd6,
        UNIT_COPY     = 3'd7
    } exec_unit_e;

    // Unit-local operation select (header note). Sized for the largest
    // per-unit need enumerable from the ISA today: ALU function (4) + branch
    // condition (3) + prediction (1) + control-op class (2) = 10.
    localparam int OP_W = 10;

    // ---- ALU unit-local op encoding (spec §4.5) ----------------------------
    // The UNIT_ALU routing set: ALU_R/ALU_I, LUI, AUIPC, conditional
    // branches, JAL/JALR, SETRPC, JOIN, CPSHAPE, TMEMRD, CSR. Field map:
    //   op[9:8]  class (alu_cls_e below)
    //   op[7]    static prediction, predicted_taken (§4.2): branches decode
    //            imm < 0; JAL decodes 1; JALR decodes 0. The predicted
    //            TARGET is always pc + imm, so this one bit reconstructs the
    //            full §4.2 prediction at resolve.
    //   op[6:4]  BRANCH: condition, RV32I funct3 encoding (BEQ 000, BNE 001,
    //            BLT 100, BGE 101, BLTU 110, BGEU 111).
    //            ARITH:  op[4] = second source is imm (I-type; shamt rides
    //            imm[4:0] for shift-immediates). JUMP: op[4] = is JALR.
    //            SPECIAL: the sub-op (ALU_SP_* below).
    //   op[3:0]  ARITH function (alu_fn codes below). SPECIAL/CSR: op[2:0] is
    //            the CSR id (ALU_CSR_* below). Other classes ignore it.
    typedef enum logic [1:0] {
        ALU_CLS_ARITH   = 2'd0,  // incl. LUI/AUIPC; SETRPC/CPSHAPE as ADD,
                                 // has_rd = 0 (slot occupancy only, §4.6)
        ALU_CLS_BRANCH  = 2'd1,
        ALU_CLS_JUMP    = 2'd2,  // JAL/JALR: link pc+4 to rd
        ALU_CLS_SPECIAL = 2'd3   // TMEMRD / JOIN / CSR (ALU_SP_* below)
    } alu_cls_e;

    // ALU_CLS_SPECIAL sub-op, op[6:4]. The three ops the class carries share
    // nothing but their home: TMEMRD moves a TMEM row into the GPRF (§7.1),
    // JOIN pops the divergence stack and may redirect (§2.6), and CSR reads
    // one of the three identity registers (§6.4). The codes are assigned so
    // op[4] alone still separates TMEMRD from JOIN, exactly as it did when
    // the sub-op was that single bit.
    localparam logic [2:0] ALU_SP_TMEMRD = 3'b000;
    localparam logic [2:0] ALU_SP_JOIN   = 3'b001;
    localparam logic [2:0] ALU_SP_CSR    = 3'b010;

    // CSR id under ALU_SP_CSR, op[2:0] — the low three bits of the §6.4 CSR
    // address (0xC00..0xC04), so decode slices it out of imm12 once the
    // address has passed its legality check (an unrecognized CSR, or any
    // CSRRS form with rs1 != x0, is an illegal instruction, §4.8.3).
    //
    // Every one of these is a CONSTANT VECTOR at the ALU, which is why the
    // read costs no operand and no GPRF port (has_rd = 1, rs1 = rs2 = x0):
    // lane_id is the hardwired 0..31 lane index, num_warps is the launch's
    // resident count broadcast to every lane, warp_id is the bundle's own
    // `warp` field broadcast to every lane, and sm_id/num_sms are the SM's
    // strap-constant identity pins.
    localparam logic [2:0] ALU_CSR_WARP_ID   = 3'd0;  // 0xC00
    localparam logic [2:0] ALU_CSR_LANE_ID   = 3'd1;  // 0xC01
    localparam logic [2:0] ALU_CSR_NUM_WARPS = 3'd2;  // 0xC02
    localparam logic [2:0] ALU_CSR_SM_ID     = 3'd3;  // 0xC03
    localparam logic [2:0] ALU_CSR_NUM_SMS   = 3'd4;  // 0xC04

    // ARITH function codes 0-9 mirror the sim's AluOp enum by value
    // (gpu_sim/types.h); 10/11 extend it with the two U-type producers.
    localparam logic [3:0] ALU_FN_ADD   = 4'd0;
    localparam logic [3:0] ALU_FN_SUB   = 4'd1;
    localparam logic [3:0] ALU_FN_XOR   = 4'd2;
    localparam logic [3:0] ALU_FN_OR    = 4'd3;
    localparam logic [3:0] ALU_FN_AND   = 4'd4;
    localparam logic [3:0] ALU_FN_SLL   = 4'd5;
    localparam logic [3:0] ALU_FN_SRL   = 4'd6;
    localparam logic [3:0] ALU_FN_SRA   = 4'd7;
    localparam logic [3:0] ALU_FN_SLT   = 4'd8;
    localparam logic [3:0] ALU_FN_SLTU  = 4'd9;
    localparam logic [3:0] ALU_FN_LUI   = 4'd10;  // result = imm
    localparam logic [3:0] ALU_FN_AUIPC = 4'd11;  // result = pc + imm

    // ---- MULTIPLY unit-local op encoding (spec §4.5) -----------------------
    // The UNIT_MULTIPLY routing set is the four RV32M products (§2.1 —
    // MULTIPLY is GPRF-MUL-only). Field map:
    //   op[1:0]  product variant, RV32M funct3[1:0] encoding (and the sim's
    //            MulDivOp enum by value): MUL 00 (low word, operand
    //            signedness immaterial), MULH 01 (high, signed x signed),
    //            MULHSU 10 (high, signed x unsigned), MULHU 11 (high,
    //            unsigned x unsigned).
    //   op[9:2]  unused (zero at issue).
    localparam logic [1:0] MUL_V_MUL    = 2'd0;
    localparam logic [1:0] MUL_V_MULH   = 2'd1;
    localparam logic [1:0] MUL_V_MULHSU = 2'd2;
    localparam logic [1:0] MUL_V_MULHU  = 2'd3;

    // ---- DIVIDE unit-local op encoding (spec §4.5) -------------------------
    // The UNIT_DIVIDE routing set is the four RV32M division ops (§2.1).
    // Field map:
    //   op[1:0]  the division variant, RV32M funct3[1:0] encoding (and the
    //            sim's MulDivOp enum low bits by value): DIV 00 (signed
    //            quotient), DIVU 01 (unsigned quotient), REM 10 (signed
    //            remainder), REMU 11 (unsigned remainder). So op[0] = the
    //            operands are unsigned, op[1] = the result is the remainder.
    //   op[9:2]  unused (zero at issue).
    localparam logic [1:0] DIV_V_DIV  = 2'd0;
    localparam logic [1:0] DIV_V_DIVU = 2'd1;
    localparam logic [1:0] DIV_V_REM  = 2'd2;
    localparam logic [1:0] DIV_V_REMU = 2'd3;

    // Divide narrow-datapath geometry (spec §4.6): DIV_LANES iterative lanes
    // serve the warp in DIV_GROUPS sequential lane-groups; DIV_MAX_ITER is
    // ONE group's radix-2 early-out clamp bound (the sim's kDivideLatency).
    // The per-warp compute count is K = sum over active groups of
    // (k_g + 2) — each group's INIT + iterations + FIXUP — with the worst
    // case DIV_WC_COMPUTE (the sim's kDivideWorstCompute); the occupancy
    // adds the face and operand-SELECT cycles (K + 2), which implies the
    // issue->writeback reserved-slot offset DIV_WC_COMPUTE + 5 = 277.
    // DIV_DLC_W is the width of the unit's reserved-slot down-counter,
    // loaded with DIV_WC_COMPUTE + 3 at the face (divide_unit's due logic).
    localparam int DIV_LANES      = 4;
    localparam int DIV_GROUPS     = 32 / DIV_LANES;
    localparam int DIV_MAX_ITER   = 32;
    localparam int DIV_WC_COMPUTE = DIV_GROUPS * (DIV_MAX_ITER + 2);
    localparam int DIV_DLC_W      = 9;  // $clog2(DIV_WC_COMPUTE + 2 + 1)

    // ---- LDST unit-local op encoding (spec §2.4/§4.5) ----------------------
    // The UNIT_LDST routing set is the RV32I memory ops LOAD (opcode 0x03,
    // LB/LH/LW/LBU/LHU) and STORE (opcode 0x23, SB/SH/SW) plus the scratchpad
    // pair SHLD/SHST (custom-2 / custom-3, funct3 0x2, §2.4).
    //
    // The bit positions are chosen so lsu_cluster's op inputs are slices of
    // this field: op_size_q[1:0], op_is_store_q and op_is_shared_q are plain
    // SLICES with no logic between decode and the unit's face, and
    // op_signed_q is the one INVERTED slice — op[2] carries funct3[2]'s
    // UNSIGNED polarity while the LSU pin asserts sign-extension, so the
    // dispatch shim holds the single inverter. Field map:
    //   op[1:0]  access size, the RV32I funct3[1:0] encoding: 00 byte,
    //            01 half, 10 word (11 is unreachable — RV32 has no
    //            doubleword access).
    //   op[2]    UNSIGNED load, the RV32I funct3[2] bit (LBU/LHU). Zero for
    //            every store, which neither sign- nor zero-extends, and zero
    //            for SHLD/SHST, which are word-sized.
    //   op[3]    the op is a STORE (STORE or SHST).
    //   op[4]    the op takes the SHARED-memory scratchpad path (SHLD or
    //            SHST) rather than the global path through the L1.
    //   op[9:5]  unused (zero at issue).
    // op[2:0] is therefore the instruction's funct3 verbatim for all four
    // global forms, so decode is a wire. SHLD/SHST are WORD-ONLY — size 10,
    // unsigned 0 — and their own funct3 of 0x2 lands on exactly that pair by
    // the same wire; §2.4 defines no narrow or sign-extending scratchpad
    // access, so the sub-word codes are unreachable when op[4] is set.
    localparam logic [1:0] LS_SZ_BYTE = 2'd0;
    localparam logic [1:0] LS_SZ_HALF = 2'd1;
    localparam logic [1:0] LS_SZ_WORD = 2'd2;

    // ---- SFU unit-local op encoding (spec §2.3/§4.5) -----------------------
    // The UNIT_SFU routing set is the two custom-1 instructions, split by
    // funct3 and sharing one PWL evaluator (§2.3). Field map:
    //   op[0]    the variant, SFU_V: 0 = TLOOKUP (raw table read, funct3 0),
    //            1 = SFU (PWL evaluation, funct3 1). TLOOKUP addresses the
    //            table with rs1 + the sign-extended imm12 and returns the
    //            entry verbatim; SFU evaluates the descriptor's PRE/SYM/POST
    //            configuration over the descriptor's table region.
    //   op[4:1]  the function id — decode copies imm12[3:0]; the SFU
    //            instruction's imm12[11:4] are reserved-zero and rejected as
    //            illegal at decode (§2.3, §4.8.3), so no unit-side check
    //            exists. Meaningless for TLOOKUP (the variant bit forces the
    //            raw path before the descriptor is consulted).
    //   op[9:5]  unused (zero at issue).
    localparam logic SFU_V_TLOOKUP = 1'b0;
    localparam logic SFU_V_SFU     = 1'b1;

    // SFU datapath geometry (spec §2.3.4/§4.6): SFU_LANES PWL lanes serve the
    // warp in SFU_GROUPS sequential lane-groups, one group entering the
    // SFU_PIPE_DEPTH-deep lane pipe per cycle, so the per-warp occupancy is
    // SFU_GROUPS + SFU_PIPE_DEPTH and the §4.7 issue->writeback offset is
    // SFU_OCCUPANCY + 2 = 26 (the two registered issue-path edges to the
    // dispatch face, the occupancy, and the remaining edge to the arbiter).
    // Spec §2.3.4/§4.6 still carry the 5-stage / 21-occupancy / 23-offset
    // shape: the depth-8 pipe is sfu_unit's ledgered D1-D3 divergence
    // (the DSEL face cycle, the PRE split and the POST split) and realigns at
    // convergence — see the DIVERGENCE LEDGER in rtl/core/sfu_unit.sv.
    // SFU_TABLE_WORDS/SFU_NUM_DESC are the §2.3.3 host-image geometry (the
    // 1040-word image = the segment table plus the 16 function descriptors);
    // SFU_LD_ADDR_W is the load face's address width, one bit wider than the
    // table so image words >= SFU_TABLE_WORDS route to the descriptors.
    // SFU_CLZ_FW is the §2.3.2 fixed intra-segment fraction width of the
    // CLZ-normalized families (a datapath convention, not a descriptor
    // field; the sim's sfu::kClzFracWidth).
    localparam int SFU_LANES       = 2;
    localparam int SFU_GROUPS      = LANES / SFU_LANES;              // 16
    localparam int SFU_PIPE_DEPTH  = 8;
    localparam int SFU_OCCUPANCY   = SFU_GROUPS + SFU_PIPE_DEPTH;    // 24
    localparam int SFU_TABLE_WORDS = 1024;
    localparam int SFU_NUM_DESC    = 16;
    localparam int SFU_LD_ADDR_W   = 11;
    localparam int SFU_CLZ_FW      = 12;

    // ---- SYSTEM unit-local op encoding (spec §4.5) -------------------------
    // The UNIT_SYSTEM routing set is the issue-consumed control ops plus the
    // two fault members: BARRIER (custom-2 funct3 0x0, §2.5), GBARRIER
    // (custom-2 funct3 0x7, §4.9.1), TWAIT (custom-0 funct3 0x4, §2.2), CPWAIT
    // (custom-2 funct3 0x6, §2.7.3), TMEMBASE (custom-2 funct3 0x1, §2.2),
    // ECALL (§6.5), EBREAK and the no-legal-decode INVALID (§4.8.3). Field map:
    //   op[2:0]  the class code (sys_op_e below); all eight codes are assigned.
    //   op[9:3]  unused (zero at issue).
    //
    // NO CONSUMER READS THIS FIELD, and nothing may come to depend on it.
    // Every member but ECALL is consumed AT ISSUE off its own pre-decoded
    // ib_entry_t flag (is_barrier / is_gbarrier / is_twait / is_cpwait /
    // is_tmembase / is_ebreak / is_invalid) and is never dispatched to any
    // unit; ECALL is the only member that reaches a face, and opcol identifies
    // it as "the dispatched bundle whose unit is UNIT_SYSTEM" — a UNIT test,
    // not an op test, which is sound precisely because no other member gets
    // dispatched.
    //
    // It is pinned anyway so that a SYSTEM bundle names its own instruction:
    // the boundary-trace and lockstep comparisons against the sim's
    // InstructionType need that identity, and a field left free would drift
    // into an accidental consumer. INVALID carries an explicit code rather
    // than riding the all-zero default so "no legal decode" is
    // distinguishable from an unwritten field.
    //
    // INVALID's UNIT is an RTL-side pinning, not a mirror: the sim leaves an
    // illegal instruction's target_unit at ExecUnit::NONE, which has no
    // counterpart in the 3-bit exec_unit_e, so decode routes it here. It is
    // inert — issue keys on is_invalid and consumes it.
    typedef enum logic [2:0] {
        SYS_OP_BARRIER  = 3'd0,
        SYS_OP_TWAIT    = 3'd1,
        SYS_OP_CPWAIT   = 3'd2,
        SYS_OP_TMEMBASE = 3'd3,
        SYS_OP_ECALL    = 3'd4,
        SYS_OP_EBREAK   = 3'd5,
        SYS_OP_INVALID  = 3'd6,
        SYS_OP_GBARRIER = 3'd7
    } sys_op_e;

    // ---- TENSOR unit-local op encoding (spec §2.2/§4.5) --------------------
    // The UNIT_TENSOR routing set is the three TMEM WRITERS that ride the
    // orchestrator FIFO: TMMA.LO / TMMA.HI (custom-0 funct3 0x0/0x1), TMEMZ
    // (custom-0 funct3 0x3) and TMEMLD (custom-2 funct3 0x3). Field map:
    //   op[1:0]  the tensor op form, tensor_pkg's tensor_op_e BY VALUE, so
    //            the tensor_cmd_t the issue stage assembles takes it as a
    //            slice and never re-encodes it.
    //   op[2]    tmma_hi — the tensor_cmd_t field of the same name, selecting
    //            TMMA's output column half (§2.2). Zero for TMEMZ/TMEMLD.
    //   op[9:3]  unused (zero at issue).
    //
    // GEOMETRY RESTATEMENT RULE (header): the three values are restated
    // numerically because a package may not reference another package. Their
    // source of truth is tensor_pkg's tensor_op_e, and the mirror is by value
    // so the assembly stays a slice.
    //
    // NOT in this field: effective_row. tensor_cmd_t's row is the
    // ISSUE-RESOLVED (tmem_base[warp] + row_imm) & 0xFFF (§2.2) — decode
    // ships the RAW zero-extended 12-bit row literal in imm[11:0] and the
    // issue stage performs the add against the per-warp TMEMBASE register.
    // a_base/b_base are likewise absent: they are GPRF operand VALUES (rs1,
    // and for TMMA the rd-field-as-rs2 of §4.4), not encoding.
    localparam logic [1:0] TN_OP_TMMA   = 2'd0;  // tensor_op_e TENSOR_OP_TMMA
    localparam logic [1:0] TN_OP_TMEMLD = 2'd1;  // tensor_op_e TENSOR_OP_TMEMLD
    localparam logic [1:0] TN_OP_TMEMZ  = 2'd2;  // tensor_op_e TENSOR_OP_TMEMZ

    // ---- COPY unit-local op encoding (spec §2.7/§4.5) ----------------------
    // The UNIT_COPY routing set has exactly one member: CPASYNC (custom-2
    // funct3 0x4, §2.7.2), which enqueues one 2D global->SMEM descriptor.
    // There is nothing to select, so the whole field is zero at issue and
    // reserved for a future second copy op.
    //
    // The other two copy-engine instructions are NOT on this unit: CPSHAPE
    // (funct3 0x5) runs on the ALU as an ARITH ADD with has_rd = 0, its
    // per-warp shape write applied at issue (§2.7.1), and CPWAIT (funct3
    // 0x6) is issue-consumed on UNIT_SYSTEM like TWAIT (§2.7.3).
    localparam logic [OP_W-1:0] COPY_OP_CPASYNC = '0;

    // JOIN outcome face (§2.6; the reconvergence-stack unit's resolve
    // answer — PROVISIONAL TB-driven until that unit lands).
    typedef enum logic [1:0] {
        JN_SWITCH = 2'd0,   // redirect to the parked group's other_pc
        JN_MERGE  = 2'd1,   // reconverged; N-entry drain holds N-1 cycles
        JN_NOP    = 2'd2    // top-of-stack rpc mismatch: fall through
    } alu_join_e;
    // Drain-count width: <= 31 same-rpc entries can merge at one JOIN (§2.6's
    // parked-lane disjointness bound at the default depth 32).
    localparam int JOIN_N_W = 5;

    // ---- the decoded dispatch bundle (spec §4.4/§4.5) ----------------------
    typedef struct packed {
        logic [WARP_W-1:0] warp;
        logic [31:0]       pc;
        exec_unit_e        unit;
        logic [OP_W-1:0]   op;
        logic              has_rd;
        logic [DEST_W-1:0] rd;
        logic [DEST_W-1:0] rs1;
        logic [DEST_W-1:0] rs2;
        logic [31:0]       imm;
        logic [LANES-1:0]  active_mask;
    } dispatch_bundle_t;

    // Width of dispatch_bundle_t, written as the field sum so it is usable in
    // a parameter position on every frontend (smem_pkg precedent).
    localparam int BUNDLE_W = WARP_W + 32 + 3 + OP_W + 1 + DEST_W + DEST_W
                            + DEST_W + 32 + LANES;   // 128

    // ---- writeback arbiter client faces (spec §4.7) ------------------------
    // Fixed-latency single-entry-buffer clients (§4.7): ALU, MULTIPLY, SFU.
    // The divide completion slot and the two LDST-typed sources (gather file,
    // SMEM unit) have their own dedicated faces on the arbiter.
    localparam int NUM_FIXED = 3;
    localparam int FIXED_ALU = 0;
    localparam int FIXED_MUL = 1;
    localparam int FIXED_SFU = 2;

endpackage
/* verilator lint_on UNUSEDPARAM */
