// dispatch_pkg: the issue-to-dispatch spine's shared types and constants: the dispatch
// bundle every execution unit's accept face reads, the unit-local `op` encodings, the GPRF
// geometry, the divide and SFU datapath geometry, and the writeback arbiter's client indices.
//
// Spec: §2.1-§2.7 (op encodings), §4.3-§4.7, §7.
// Sim: dispatch_bundle_t is DispatchInput (sim/include/gpu_sim/timing/operand_collector.h):
//   warp/pc from IssueOutput::warp_id/pc; unit, has_rd, rd, rs1, rs2, imm from the decoded
//   instruction (target_unit for unit); active_mask from the trace (§2.6; non-zero at issue).
//   rs2 already carries TMMA's rd-field source (a decode-side mux, §4.4), so the operand
//   collector has no TMMA case. imm is sign-extended; TMEM row immediates ride imm[11:0]
//   zero-extended (§2.2). The two OPERAND_W vectors travel beside the bundle, not in it.
// `op` is the unit-local operation select of the unit named by `unit`; OP_W holds the
// largest per-unit encoding below.
//
// LANES / WORD_W / NUM_WARPS / WARP_W / DEST_W restate the copies in smem_pkg, tensor_pkg
// and issue_pkg: a package may not reference another (rtl_coding_standard.md § Packages).
//
// GPRF (§7): one bank per lane addressed {warp, reg}, so warp selection is RAM addressing;
// lane N of every warp is bank N for both read and writeback, so the spine has no crossbar.
//
// Invariants:
//   1. BUNDLE_W == $bits(dispatch_bundle_t).
//   2. exec_unit_e matches the sim's ExecUnit (gpu_sim/types.h) by value.
//   3. TN_OP_* equal tensor_pkg::tensor_op_e by value, so the tensor command takes a slice.
//   4. Of the UNIT_SYSTEM members only ECALL is ever dispatched.
//
// UNUSEDPARAM waiver: each top uses a subset of these constants.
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
    localparam int GPRF_ADDR_W = WARP_W + DEST_W;        // 8
    // One warp-wide operand vector: lane i at [i*WORD_W +: WORD_W].
    localparam int OPERAND_W   = LANES * WORD_W;         // 1024
    // §4.7 stall replicas per wide fixed unit (ALU, multiply, SFU) that steer its skid
    // select, one per LANES/WB_SKID_REPL-lane band of the writeback face. Fan-out split
    // only: every copy carries the same value.
    localparam int unsigned WB_SKID_REPL = 4;

    // The banded skid select the three wide units share: band b of the presented face
    // takes the skid rank when stall replica b is high, else the result rank.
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

    // ---- §4.7 stall bank, per-consumer replicas; declared MSB first, `opcol` at bit 0
    typedef struct packed {
        logic [WB_SKID_REPL-1:0] sfu_skid;
        logic [WB_SKID_REPL-1:0] mul_skid;
        logic [WB_SKID_REPL-1:0] alu_skid;
        logic                    tmrow_ret;     // sm_top: tmrow_ret..lsu_shim
        logic                    copy;
        logic                    copy_shim;
        logic                    tensor_shim;
        logic                    lsu_shim;
        logic                    sfu;           // sm_outer_cluster: sfu..reconv
        logic                    mul;
        logic                    reconv;
        logic                    tmrow;         // issue_cluster: tmrow..opcol
        logic                    div;
        logic                    alu;
        logic                    ws;
        logic                    opcol;
    } wb_stall_bank_t;
    // $bits(wb_stall_bank_t)
    localparam int unsigned WB_STALL_W           = 13 + 3 * WB_SKID_REPL;
    // A standalone cluster's bank floor.
    localparam int unsigned WB_STALL_ISSUE_FLOOR = 13 + WB_SKID_REPL;
    localparam int unsigned WB_STALL_OUTER_FLOOR = WB_STALL_W;

    // ---- execution units (spec §4.5/§4.6; invariant 2) ---------------------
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

    // Width of the unit-local op select: the ALU map is the widest, class (2) +
    // prediction (1) + condition or sub-op (3) + function (4).
    localparam int OP_W = 10;

    // ---- ALU unit-local op encoding (spec §4.5) ----------------------------
    // UNIT_ALU: ALU_R/I, LUI, AUIPC, branches, JAL/JALR, SETRPC, JOIN, CPSHAPE, TMEMRD, CSR.
    //   op[9:8] class (alu_cls_e); op[7] predicted_taken (§4.2; the target is pc + imm);
    //   op[6:4] BRANCH: RV32I funct3 condition; ARITH: op[4] = second source is imm (shamt
    //           in imm[4:0]); JUMP: op[4] = JALR; SPECIAL: the sub-op (ALU_SP_*);
    //   op[3:0] ARITH: function (ALU_FN_*); SPECIAL/CSR: op[2:0] = CSR id (ALU_CSR_*).
    typedef enum logic [1:0] {
        ALU_CLS_ARITH   = 2'd0,  // incl. LUI/AUIPC; SETRPC/CPSHAPE as ADD,
                                 // has_rd = 0 (slot occupancy only, §4.6)
        ALU_CLS_BRANCH  = 2'd1,
        ALU_CLS_JUMP    = 2'd2,  // JAL/JALR: link pc+4 to rd
        ALU_CLS_SPECIAL = 2'd3   // TMEMRD / JOIN / CSR (ALU_SP_* below)
    } alu_cls_e;

    // ALU_CLS_SPECIAL sub-op, op[6:4]: TMEMRD moves a TMEM row into the GPRF (§7.1),
    // JOIN pops the divergence stack and may redirect (§2.6), CSR reads an identity CSR (§6.4).
    localparam logic [2:0] ALU_SP_TMEMRD = 3'b000;
    localparam logic [2:0] ALU_SP_JOIN   = 3'b001;
    localparam logic [2:0] ALU_SP_CSR    = 3'b010;

    // CSR id under ALU_SP_CSR, op[2:0]: the low three bits of the §6.4 address, sliced from
    // imm12 after decode's legality check (§4.8.3). Each is a constant vector at the ALU
    // (has_rd = 1, rs1 = rs2 = x0): the bundle's warp (id 0), lane index,
    // launched-warp count and the SM's identity straps.
    localparam logic [2:0] ALU_CSR_LANE_ID   = 3'd1;  // 0xC01
    localparam logic [2:0] ALU_CSR_NUM_WARPS = 3'd2;  // 0xC02
    localparam logic [2:0] ALU_CSR_SM_ID     = 3'd3;  // 0xC03
    localparam logic [2:0] ALU_CSR_NUM_SMS   = 3'd4;  // 0xC04

    // ARITH function codes 0-9 are the sim's AluOp (gpu_sim/types.h) by value;
    // 10/11 add the two U-type producers.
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

    // BRANCH conditions (op[6:4]): RV32I funct3.
    localparam logic [2:0] ALU_BR_BEQ  = 3'b000;
    localparam logic [2:0] ALU_BR_BNE  = 3'b001;
    localparam logic [2:0] ALU_BR_BLT  = 3'b100;
    localparam logic [2:0] ALU_BR_BGE  = 3'b101;
    localparam logic [2:0] ALU_BR_BLTU = 3'b110;
    localparam logic [2:0] ALU_BR_BGEU = 3'b111;

    // UNUSEDSIGNAL waiver: each accessor reads one field of `op`.
    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic [1:0] alu_cls(input logic [OP_W-1:0] op);
        alu_cls = op[9:8];
    endfunction
    function automatic logic alu_pred_taken(input logic [OP_W-1:0] op);
        alu_pred_taken = op[7];
    endfunction
    function automatic logic [2:0] alu_cond(input logic [OP_W-1:0] op);
        alu_cond = op[6:4];
    endfunction
    function automatic logic [2:0] alu_sp_sub(input logic [OP_W-1:0] op);
        alu_sp_sub = op[6:4];
    endfunction
    function automatic logic alu_src2_imm(input logic [OP_W-1:0] op);
        alu_src2_imm = op[4];
    endfunction
    function automatic logic alu_is_jalr(input logic [OP_W-1:0] op);
        alu_is_jalr = op[4];
    endfunction
    function automatic logic [3:0] alu_fn(input logic [OP_W-1:0] op);
        alu_fn = op[3:0];
    endfunction
    function automatic logic [2:0] alu_csr_id(input logic [OP_W-1:0] op);
        alu_csr_id = op[2:0];
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */

    function automatic logic [OP_W-1:0] alu_arith_op(input logic       src2_imm,
                                                     input logic [3:0] fn);
        alu_arith_op = {dispatch_pkg::ALU_CLS_ARITH, 1'b0, 2'd0, src2_imm, fn};
    endfunction
    function automatic logic [OP_W-1:0] alu_branch_op(input logic       pred_taken,
                                                      input logic [2:0] cond);
        alu_branch_op = {dispatch_pkg::ALU_CLS_BRANCH, pred_taken, cond, 4'd0};
    endfunction
    function automatic logic [OP_W-1:0] alu_jump_op(input logic pred_taken,
                                                    input logic is_jalr);
        alu_jump_op = {dispatch_pkg::ALU_CLS_JUMP, pred_taken, 2'd0, is_jalr, 4'd0};
    endfunction
    function automatic logic [OP_W-1:0] alu_special_op(input logic [2:0] sp_sub,
                                                       input logic [2:0] csr_id);
        alu_special_op = {dispatch_pkg::ALU_CLS_SPECIAL, 1'b0, sp_sub, 1'b0, csr_id};
    endfunction

    // §4.7's x0 rule.
    function automatic logic writes_rd(input logic has_rd, input logic [DEST_W-1:0] rd);
        writes_rd = has_rd && (rd != '0);
    endfunction

    // ---- MULTIPLY unit-local op encoding (spec §4.5) -----------------------
    // UNIT_MULTIPLY: the four RV32M products (§2.1). op[1:0] = RV32M funct3[1:0], the sim's
    // MulDivOp by value: MUL low word, MULH signed x signed, MULHSU signed x unsigned,
    // MULHU unsigned x unsigned.
    localparam logic [1:0] MUL_V_MUL    = 2'd0;
    localparam logic [1:0] MUL_V_MULH   = 2'd1;
    localparam logic [1:0] MUL_V_MULHU  = 2'd3;

    // ---- DIVIDE unit-local op encoding (spec §4.5) -------------------------
    // UNIT_DIVIDE: the four RV32M divisions (§2.1). op[1:0] = RV32M funct3[1:0], the low bits
    // of the sim's MulDivOp: op[0] = unsigned operands, op[1] = remainder result.
    localparam logic [1:0] DIV_V_DIV  = 2'd0;
    localparam logic [1:0] DIV_V_REM  = 2'd2;
    localparam logic [1:0] DIV_V_REMU = 2'd3;

    function automatic logic [OP_W-1:0] muldiv_op(input logic [1:0] variant);
        muldiv_op = {8'd0, variant};
    endfunction

    // Divide datapath geometry (spec §4.6). DIV_LANES lanes serve the warp in DIV_GROUPS
    // sequential groups; DIV_MAX_ITER is one group's iteration clamp (the sim's
    // kDivideLatency). Per-warp compute K = sum over active groups of (k_g + 2), worst case
    // DIV_WC_COMPUTE (the sim's kDivideWorstCompute); issue_pkg::WB_OFF_DIVIDE is
    // DIV_WC_COMPUTE + 7. DIV_DLC_W is the width of divide_unit's reserved-slot
    // down-counter, loaded with DIV_WC_COMPUTE + 3.
    localparam int DIV_LANES      = 4;
    localparam int DIV_GROUPS     = 32 / DIV_LANES;
    localparam int DIV_MAX_ITER   = 32;
    localparam int DIV_WC_COMPUTE = DIV_GROUPS * (DIV_MAX_ITER + 2);
    localparam int DIV_DLC_W      = 9;  // $clog2(DIV_WC_COMPUTE + 2 + 1)

    // ---- LDST unit-local op encoding (spec §2.4/§4.5) ----------------------
    // UNIT_LDST: LOAD, STORE, SHLD, SHST. Plain slices feed lsu_cluster's op inputs, except
    // op[2], which lsu_dispatch inverts into the sign-extend pin.
    //   op[1:0] size, RV32I funct3[1:0] (11 unreachable); op[2] unsigned load (LBU/LHU);
    //   op[3] store (STORE or SHST); op[4] scratchpad path (SHLD or SHST).
    // SHLD/SHST are word-only (§2.4).
    function automatic logic [OP_W-1:0] ldst_op(input logic       shared,
                                                input logic       store,
                                                input logic [2:0] f3);
        ldst_op = {5'd0, shared, store, f3};
    endfunction

    // ---- SFU unit-local op encoding (spec §2.3/§4.5) -----------------------
    // UNIT_SFU: the two custom-1 instructions, one evaluator (§2.3).
    //   op[0] variant: TLOOKUP (0) returns the table entry at rs1 + imm12 verbatim;
    //         SFU evaluates the selected descriptor over its table region.
    //   op[4:1] function id, imm12[3:0]; decode rejects nonzero imm12[11:4] (§4.8.3).
    //           Unused by TLOOKUP.
    localparam logic SFU_V_SFU = 1'b1;
    function automatic logic [OP_W-1:0] sfu_op(input logic [3:0] fid, input logic variant);
        sfu_op = {5'd0, fid, variant};
    endfunction

    // SFU datapath geometry (spec §2.3.4/§4.6): SFU_LANES lanes serve the warp in
    // SFU_GROUPS groups, one entering the SFU_PIPE_DEPTH-deep pipe per cycle, so occupancy
    // is SFU_GROUPS + SFU_PIPE_DEPTH and issue_pkg::WB_OFF_SFU is SFU_OCCUPANCY + 4.
    // SFU_TABLE_WORDS + SFU_NUM_DESC is the §2.3.3 host image; SFU_LD_ADDR_W is one bit wider
    // than the table so image words >= SFU_TABLE_WORDS address descriptors. SFU_CLZ_FW is
    // the §2.3.2 CLZ-family fraction width (the sim's sfu::kClzFracWidth).
    localparam int SFU_LANES       = 2;
    localparam int SFU_GROUPS      = LANES / SFU_LANES;              // 16
    localparam int SFU_PIPE_DEPTH  = 8;
    localparam int SFU_OCCUPANCY   = SFU_GROUPS + SFU_PIPE_DEPTH;    // 24
    localparam int SFU_TABLE_WORDS = 1024;
    localparam int SFU_NUM_DESC    = 16;
    localparam int SFU_LD_ADDR_W   = 11;
    localparam int SFU_CLZ_FW      = 12;

    // ---- SYSTEM unit-local op encoding (spec §4.5) -------------------------
    // UNIT_SYSTEM: BARRIER, GBARRIER, TWAIT, CPWAIT, TMEMBASE, ECALL, EBREAK and the
    // no-legal-decode INVALID. op[2:0] = sys_op_e. No consumer reads op: all
    // but ECALL are consumed at issue off their ib_entry_t flags, and opcol identifies ECALL
    // by unit alone. The codes exist so a SYSTEM bundle names its instruction in traces.
    // INVALID routes here because the sim's ExecUnit::NONE has no 3-bit counterpart.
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
    function automatic logic [OP_W-1:0] sys_op(input logic [2:0] code);
        sys_op = {7'd0, code};
    endfunction

    // ---- TENSOR unit-local op encoding (spec §2.2/§4.5) --------------------
    // UNIT_TENSOR: TMMA.LO/.HI, TMEMZ, TMEMLD. op[1:0] = tensor_pkg::tensor_op_e by value;
    // op[2] = tmma_hi (§2.2, zero for TMEMZ/TMEMLD). The effective row is not
    // here: decode ships the raw row in imm[11:0] and the issue stage adds TMEMBASE.
    localparam logic [1:0] TN_OP_TMMA   = 2'd0;  // tensor_op_e TENSOR_OP_TMMA
    localparam logic [1:0] TN_OP_TMEMLD = 2'd1;  // tensor_op_e TENSOR_OP_TMEMLD
    localparam logic [1:0] TN_OP_TMEMZ  = 2'd2;  // tensor_op_e TENSOR_OP_TMEMZ
    function automatic logic [OP_W-1:0] tn_op(input logic hi, input logic [1:0] form);
        tn_op = {7'd0, hi, form};
    endfunction

    // ---- COPY unit-local op encoding (spec §2.7/§4.5) ----------------------
    // UNIT_COPY has one member, CPASYNC (§2.7.2), so op is zero. CPSHAPE runs on the ALU and
    // copy_dispatch applies its shape write at dispatch (§2.7.1); CPWAIT is issue-consumed
    // on UNIT_SYSTEM (§2.7.3).

    // JOIN outcome face: reconv_stack's resolve answer to a JOIN (§2.6).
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

    // Width of dispatch_bundle_t as the field sum, usable in a parameter position
    // on every frontend; the 3 is exec_unit_e.
    localparam int BUNDLE_W = WARP_W + 32 + 3 + OP_W + 1 + DEST_W + DEST_W
                            + DEST_W + 32 + LANES;   // 128

    // ---- writeback arbiter client faces (spec §4.7) ------------------------
    // Fixed-latency client indices: ALU, MULTIPLY, SFU. The divide slot and the two
    // LDST-typed sources (gather file, SMEM unit) have dedicated arbiter faces.
    localparam int NUM_FIXED = 3;
    localparam int FIXED_ALU = 0;
    localparam int FIXED_MUL = 1;
    localparam int FIXED_SFU = 2;

endpackage
/* verilator lint_on UNUSEDPARAM */
