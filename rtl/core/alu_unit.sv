// alu_unit — the warp-wide ALU and its local dispatch controller: a fully pipelined
// 32-lane integer unit that also resolves branches, jumps and JOINs, and is the §4.7
// FIXED_ALU writeback client.
//
// Spec: §4.5/§4.6 (unit and encoding), §4.2/§2.6 (branch resolution, divergence), §4.7
// (freeze, result buffer), §6.4 (identity CSRs), §4.8.3 (the JALR uniformity panic).
// Sim mirror: `ALUUnit` (sim/include/gpu_sim/timing/alu_unit.h).
//
// Schedule, one op per cycle; ELIG is the issue stage's ELIG rank (issue_pkg):
//   EX0  ELIG+4, the dispatch-face cycle: decode, operand muxes, the banded e0_* rank.
//   EX1  lane compute: every result candidate and raw compare, registered in e1_*.
//   EX2  per-lane select and the warp-wide reduce, registered as scalars in e2_*.
//   EX3  resolve (flush, redirect, push, JOIN, shadow clear) and result-buffer capture.
//   fx_* presents at ELIG + issue_pkg::WB_OFF_ALU, the cycle the arbiter consumes it.
//
// Ports:
//   dp_*        in, REGISTERED forward (opcol rank + GPRF read data, §4.4/§4.5). The
//               unit acts iff dp_bundle_q.unit == UNIT_ALU; there is no accept pin.
//   jn_*        in from `reconv_stack`: stands during a JOIN's EX3, held while frozen.
//   tm_req*     out, COMBINATIONAL during EX0; tm_row in, stands during EX3, held while
//               frozen (§4.6).
//   tmrow_dp_q  in, REGISTERED: the issue-resolved TMEM row, aligned with dp_*.
//   nwarps_q, sm_id, num_sms  in, kernel-constant identity values (§6.4).
//   rdr_*       out, the §4.2 redirect: a one-cycle transient during EX3, registered
//               by `frontend_cluster`.
//   bs_clear    out, COMBINATIONAL backward per-warp shadow-clear pulses (§4.3).
//   dv_push_*   out to `reconv_stack`: one pulse per divergent branch, during EX3.
//   fx_*        out, COMBINATIONAL forward: one select between two local ranks.
//   wb_stall_q, wb_stall_skid_q, was_frozen_q  in, REGISTERED backward from wb_arbiter.
//
// Invariants:
//   1. wb_stall_q holds every rank, the skid rank and the drain advance; EX3 recomputes.
//   2. fx_* shows the skid rank while frozen and the result rank otherwise: no loss.
//   3. EX3 side effects fire once per op, on !was_frozen_q (timing_discipline row 17).
//   4. An op with !has_rd or rd == x0 leaves the result buffer invalid (§4.7).
//   5. A divergent branch always flushes to pc+4 (§2.6); a uniform one iff mispredicted.
//   6. The JALR base is the OR of the active lanes' rs1 (sound by the §4.8.3 panic).
//   7. The SLL operand reversal applies only in the arith class.
//   8. The drain arm is not freeze-gated: it loads on the op's first EX3, frozen or not.
//   9. Occupancy (the §4.8 drain) is e0/e1/e2/fx/fxs valid; there is no busy port.
module alu_unit (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // Dispatch face in (REGISTERED forward; its producers hold it while frozen).
    input  logic                                   dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs1_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs2_q,

    // JOIN answer in, from `reconv_stack`.
    input  logic                                   jn_valid,
    input  dispatch_pkg::alu_join_e                jn_outcome,
    input  logic [31:0]                            jn_next_pc,
    input  logic [dispatch_pkg::JOIN_N_W-1:0]      jn_drain_n,

    // TMEMRD row face (§4.6). tmrow_dp_q is the issue-resolved row
    // `(tmem_base[warp] + imm12) & 0xFFF` (§2.5), aligned with the dispatch face and
    // meaningful only for a TMEMRD.
    input  logic [11:0]                            tmrow_dp_q,
    output logic                                   tm_req,
    output logic [11:0]                            tm_req_row,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     tm_row,

    // §6.4 `num_warps`: the launched warp count, not NUM_WARPS; constant per kernel.
    input  logic [dispatch_pkg::WARP_W:0]          nwarps_q,

    // §6.4 `sm_id` / `num_sms`: per-instance strap constants tied by the composition.
    input  logic [7:0]                             sm_id,
    input  logic [7:0]                             num_sms,

    // §4.2 redirect out.
    output logic                                   rdr_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        rdr_warp,
    output logic [31:0]                            rdr_target,

    // Branch-shadow clear out, per warp (§4.3).
    output logic [dispatch_pkg::NUM_WARPS-1:0]     bs_clear,

    // Divergence push out (§2.6); `reconv_stack` adds the armed rpc itself.
    output logic                                   dv_push,
    output logic [dispatch_pkg::WARP_W-1:0]        dv_push_warp,
    output logic [31:0]                            dv_push_other_pc,
    output logic [dispatch_pkg::LANES-1:0]         dv_push_other_mask,
    output logic [dispatch_pkg::LANES-1:0]         dv_push_restore_mask,

    // §4.7 FIXED_ALU face out (wb_arbiter's fx_*[FIXED_ALU] slice).
    output logic                                   fx_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        fx_warp,
    output logic [dispatch_pkg::DEST_W-1:0]        fx_dest,
    output logic [dispatch_pkg::LANES-1:0]         fx_mask,
    output logic [dispatch_pkg::OPERAND_W-1:0]     fx_data,

    // Freeze in (§4.7): high means this cycle's edge is frozen.
    input  logic                                   wb_stall_q,
    // Copies of wb_stall_q, one per eight-lane band of fx_mask/fx_data, so no copy
    // steers more than one band. Same value every cycle.
    input  logic [dispatch_pkg::WB_SKID_REPL-1:0]  wb_stall_skid_q,
    // The previous edge was frozen: the once-per-op dedup key.
    input  logic                                   was_frozen_q
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int LANES     = dispatch_pkg::LANES;
    localparam int WORD_W    = dispatch_pkg::WORD_W;
    localparam int WARP_W    = dispatch_pkg::WARP_W;
    localparam int DEST_W    = dispatch_pkg::DEST_W;
    localparam int OPERAND_W = dispatch_pkg::OPERAND_W;
    localparam int JOIN_N_W  = dispatch_pkg::JOIN_N_W;

    // =========================================================================
    // EX0 — face decode and the broadcast rank (ELIG+4)
    // =========================================================================

    // cls is a plain vector compared against the enum literals: an enum variable
    // would need an apostrophe cast, outside the pinned subset (rtl_coding_standard.md).
    logic       exec;
    logic [1:0] cls;
    logic       pred_taken;
    logic [2:0] cond;
    logic       src2_imm;
    logic [2:0] sp_sub;
    logic [2:0] csr_id;
    logic [3:0] fn;
    logic       is_branch;
    logic       is_jump;
    logic       is_jalr;
    logic       is_tmemrd;
    logic       is_join;
    logic       is_csr;

    assign exec       = dp_valid_q && (dp_bundle_q.unit == dispatch_pkg::UNIT_ALU);
    assign cls        = dp_bundle_q.op[9:8];
    assign pred_taken = dp_bundle_q.op[7];
    assign cond       = dp_bundle_q.op[6:4];
    assign src2_imm   = dp_bundle_q.op[4];
    assign sp_sub     = dp_bundle_q.op[6:4];
    assign csr_id     = dp_bundle_q.op[2:0];
    assign fn         = dp_bundle_q.op[3:0];
    assign is_branch  = (cls == dispatch_pkg::ALU_CLS_BRANCH);
    assign is_jump    = (cls == dispatch_pkg::ALU_CLS_JUMP);
    assign is_jalr    = is_jump && dp_bundle_q.op[4];
    // The special class carries three unrelated ops, so each is a FULL
    // compare against the 3-bit sub-op: a 1-bit test on op[4] would decode
    // CSR (010) as TMEMRD (000) and fire the row query underneath it.
    assign is_tmemrd  = (cls == dispatch_pkg::ALU_CLS_SPECIAL)
                        && (sp_sub == dispatch_pkg::ALU_SP_TMEMRD);
    assign is_join    = (cls == dispatch_pkg::ALU_CLS_SPECIAL)
                        && (sp_sub == dispatch_pkg::ALU_SP_JOIN);
    assign is_csr     = (cls == dispatch_pkg::ALU_CLS_SPECIAL)
                        && (sp_sub == dispatch_pkg::ALU_SP_CSR);

    // pc+4 and pc+imm are warp-scalar: one adder each, evaluated here off
    // the face; the banded rank below carries their values to the lanes.
    logic [31:0] pc4;
    logic [31:0] pci;
    assign pc4 = dp_bundle_q.pc + 32'd4;
    assign pci = dp_bundle_q.pc + dp_bundle_q.imm;

    logic imm_ne_4;
    assign imm_ne_4 = (dp_bundle_q.imm != 32'd4);   // pci != pc4, exactly

    // Operand B with the src2 select resolved before the rank. src2_imm (op[4]) has
    // meaning only in the arith class (in a branch it aliases cond[0]), so a branch
    // always registers rs2, which is what the EX1 compares read.
    logic                 opb_sel_imm;
    logic [OPERAND_W-1:0] opb;
    assign opb_sel_imm = (cls == dispatch_pkg::ALU_CLS_ARITH) && src2_imm;

    always_comb begin
        opb = '0;
        for (int i = 0; i < LANES; i++) begin
            opb[i*WORD_W +: WORD_W] = opb_sel_imm ? dp_bundle_q.imm
                                                  : dp_rs2_q[i*WORD_W +: WORD_W];
        end
    end

    // Operand A, bit-reversed under an arith-class SLL so EX1 needs one right shifter:
    // SLL(a, s) == reverse(SRL(reverse(a), s)). The class gate is required: a branch
    // reads rs1 raw through the compares, and its op[3:0] may read as SLL. Under SLL
    // every other reader of e0_rs1_q is deselected by EX2's one-hot, and the JALR
    // partials read dp_rs1_q ahead of the rank. The reversal sits in EX0, beside opb's
    // mux, to keep it out of EX1's shift path.
    logic                 sll_rev;
    logic [OPERAND_W-1:0] opa;
    assign sll_rev = (cls == dispatch_pkg::ALU_CLS_ARITH)
                     && (fn == dispatch_pkg::ALU_FN_SLL);

    always_comb begin
        opa = '0;
        for (int unsigned i = 0; i < LANES; i++) begin
            for (int unsigned k = 0; k < WORD_W; k++) begin
                opa[i*WORD_W + k] = sll_rev
                                        ? dp_rs1_q[i*WORD_W + (WORD_W - 1 - k)]
                                        : dp_rs1_q[i*WORD_W + k];
            end
        end
    end

    // TMEMRD row query during EX0; the producer has until EX3. The row is the
    // sideband's resolved row, never the bundle's raw imm.
    assign tm_req     = exec && is_tmemrd;
    assign tm_req_row = tmrow_dp_q;

    // ---- the EX0 rank (gated by the freeze) ---------------------------------
    // LANE_REPL: the broadcast controls land in four registered band copies of eight
    // lanes each, so EX1 reads band-local flops. The copies share a D-input; the
    // attributes keep them from merging. Band 0 also feeds the warp-scalar consumers.
    localparam int unsigned LANE_REPL  = 4;
    localparam int unsigned BAND_LANES = LANES / LANE_REPL;   // 8

    // JALR base, first half: per band, the OR of the active lanes' rs1 (an all-inactive
    // band gives '0). Sound because §4.8.3 panics a JALR whose active lanes disagree
    // (cause 0x4); on such a warp the base is undefined and the redirect moot.
    logic [LANE_REPL-1:0][31:0] jbp;

    always_comb begin
        jbp = '0;
        for (int unsigned b = 0; b < LANE_REPL; b++) begin
            for (int unsigned i = 0; i < BAND_LANES; i++) begin
                if (dp_bundle_q.active_mask[b*BAND_LANES + i]) begin
                    jbp[b] = jbp[b]
                           | dp_rs1_q[(b*BAND_LANES + i)*WORD_W +: WORD_W];
                end
            end
        end
    end

    logic                                    e0_valid_q;
    logic [WARP_W-1:0]                       e0_warp_q;
    logic [DEST_W-1:0]                       e0_rd_q;
    logic                                    e0_wb_q;
    logic [LANES-1:0]                        e0_mask_q;
    logic [OPERAND_W-1:0]                    e0_rs1_q;
    logic [OPERAND_W-1:0]                    e0_opb_q;
    logic                                    e0_branch_q;
    logic                                    e0_jump_q;
    logic                                    e0_jalr_q;
    logic                                    e0_tmemrd_q;
    logic                                    e0_join_q;
    logic                                    e0_csr_q;
    logic [2:0]                              e0_csrid_q;
    logic                                    e0_pred_q;
    logic                                    e0_immne4_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][31:0] e0_imm_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][31:0] e0_pci_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][31:0] e0_pc4_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][3:0]  e0_fn_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][2:0]  e0_cond_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0]       e0_jmp_x_q;
    // The two shift modes, pre-decoded per band so the shifter's fill and output
    // select come from flops. Not class-gated: outside the arith class EX2's one-hot
    // discards the shift candidate.
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0]       e0_sll_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0]       e0_sra_x_q;

    // The four JALR partials hold different values, so they need no replica attributes.
    logic [LANE_REPL-1:0][31:0]              e0_jbp_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e0_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            e0_valid_q <= exec;
        end
    end

    // no-reset: the e0 payload is only consumed when e0_valid_q (reset) is
    // set.
    always_ff @(posedge clk) begin
        if (exec && !wb_stall_q) begin
            e0_warp_q   <= dp_bundle_q.warp;
            e0_rd_q     <= dp_bundle_q.rd;
            e0_wb_q     <= dp_bundle_q.has_rd && (dp_bundle_q.rd != '0);
            e0_mask_q   <= dp_bundle_q.active_mask;
            e0_rs1_q    <= opa;
            e0_opb_q    <= opb;
            e0_branch_q <= is_branch;
            e0_jump_q   <= is_jump;
            e0_jalr_q   <= is_jalr;
            e0_tmemrd_q <= is_tmemrd;
            e0_join_q   <= is_join;
            e0_csr_q    <= is_csr;
            e0_csrid_q  <= csr_id;
            e0_pred_q   <= pred_taken;
            e0_immne4_q <= imm_ne_4;
            e0_jbp_q    <= jbp;
            for (int unsigned b = 0; b < LANE_REPL; b++) begin
                e0_imm_x_q[b]  <= dp_bundle_q.imm;
                e0_pci_x_q[b]  <= pci;
                e0_pc4_x_q[b]  <= pc4;
                e0_fn_x_q[b]   <= fn;
                e0_cond_x_q[b] <= cond;
                e0_jmp_x_q[b]  <= is_jump;
                e0_sll_x_q[b]  <= (fn == dispatch_pkg::ALU_FN_SLL);
                e0_sra_x_q[b]  <= (fn == dispatch_pkg::ALU_FN_SRA);
            end
        end
    end

    // =========================================================================
    // EX1 — lane compute off the e0 rank; every candidate registered, none selected
    // =========================================================================

    // Result-select one-hot, pre-decoded per band so EX2's per-lane select is
    // a flat AND-OR rather than a case chain hanging off the fn nets.
    localparam int unsigned SEL_ADDSUB = 0;
    localparam int unsigned SEL_LOGIC  = 1;
    localparam int unsigned SEL_SHIFT  = 2;
    localparam int unsigned SEL_PASS   = 3;
    localparam int unsigned SEL_SLT    = 4;
    localparam int unsigned SEL_W      = 5;

    // The decode is TOTAL: fn is a don't-care outside the arith class (a
    // branch's op[6:4] aliases cond, a jump's op[4] aliases is-JALR), so
    // every unlisted code lands on the addsub candidate and the result is
    // discarded by the class that owns the op.
    logic [LANE_REPL-1:0][SEL_W-1:0] sel_d;
    logic [LANE_REPL-1:0]            sltu_d;

    always_comb begin
        sel_d  = '0;
        sltu_d = '0;
        for (int unsigned b = 0; b < LANE_REPL; b++) begin
            sltu_d[b] = (e0_fn_x_q[b] == dispatch_pkg::ALU_FN_SLTU);
            if (e0_jmp_x_q[b]) begin
                sel_d[b][SEL_PASS] = 1'b1;      // JAL/JALR link pc+4
            end else begin
                case (e0_fn_x_q[b])
                    dispatch_pkg::ALU_FN_XOR,
                    dispatch_pkg::ALU_FN_OR,
                    dispatch_pkg::ALU_FN_AND:    sel_d[b][SEL_LOGIC] = 1'b1;
                    dispatch_pkg::ALU_FN_SLL,
                    dispatch_pkg::ALU_FN_SRL,
                    dispatch_pkg::ALU_FN_SRA:    sel_d[b][SEL_SHIFT] = 1'b1;
                    dispatch_pkg::ALU_FN_SLT,
                    dispatch_pkg::ALU_FN_SLTU:   sel_d[b][SEL_SLT]   = 1'b1;
                    dispatch_pkg::ALU_FN_LUI,
                    dispatch_pkg::ALU_FN_AUIPC:  sel_d[b][SEL_PASS]  = 1'b1;
                    default:                     sel_d[b][SEL_ADDSUB] = 1'b1;
                endcase
            end
        end
    end

    // JALR base, second half: the OR of the four registered band partials.
    logic [31:0] jalr_base;
    assign jalr_base = e0_jbp_q[0] | e0_jbp_q[1] | e0_jbp_q[2] | e0_jbp_q[3];

    logic [31:0] jalr_t;
    assign jalr_t = (jalr_base + e0_imm_x_q[0]) & 32'hFFFF_FFFE;  // §2.1 JALR bit-0 mask

    // ---- per-lane candidates + raw compares ---------------------------------
    logic [OPERAND_W-1:0] addsub_v;
    logic [OPERAND_W-1:0] logic_v;
    logic [OPERAND_W-1:0] shift_v;
    logic [OPERAND_W-1:0] pass_v;
    logic [LANES-1:0]     eq_v;
    logic [LANES-1:0]     lts_v;
    logic [LANES-1:0]     ltu_v;

    genvar lane;
    generate
        for (lane = 0; lane < LANES; lane++) begin : g_lane
            // This lane's broadcast-control band (LANE_REPL).
            localparam int unsigned BAND = lane / BAND_LANES;

            logic [31:0] a;
            logic [31:0] b;
            logic [31:0] addsub_l;
            logic [31:0] logic_l;
            logic [31:0] shift_l;
            logic [31:0] pass_l;

            assign a = e0_rs1_q[lane*WORD_W +: WORD_W];
            assign b = e0_opb_q[lane*WORD_W +: WORD_W];

            // On a branch b is rs2 (EX0 registers rs2 for that class). The three
            // compares serve both the §4.2 branch conditions and SLT/SLTU.
            assign eq_v[lane]  = (a == b);
            assign lts_v[lane] = ($signed(a) < $signed(b));
            assign ltu_v[lane] = (a < b);

            assign addsub_l = (e0_fn_x_q[BAND] == dispatch_pkg::ALU_FN_SUB)
                                  ? (a - b) : (a + b);

            always_comb begin
                case (e0_fn_x_q[BAND])
                    dispatch_pkg::ALU_FN_OR:  logic_l = a | b;
                    dispatch_pkg::ALU_FN_AND: logic_l = a & b;
                    default:                  logic_l = a ^ b;
                endcase
            end

            // One shifter serves SRL, SRA and SLL: a 33-bit arithmetic right shift
            // under a fill bit, and for SLL the output reversal below over EX0's input
            // reversal (reversal is its own inverse, so the amount b[4:0] is unchanged).
            // $signed is the portable spelling; apostrophe casts are outside the subset.
            logic               sh_fill;
            logic signed [32:0] sh_out;

            assign sh_fill = e0_sra_x_q[BAND] && a[31];
            assign sh_out  = $signed({sh_fill, a}) >>> b[4:0];

            always_comb begin
                shift_l = '0;
                for (int unsigned k = 0; k < WORD_W; k++) begin
                    shift_l[k] = e0_sll_x_q[BAND] ? sh_out[WORD_W - 1 - k]
                                                  : sh_out[k];
                end
            end

            // The band-copy pass-through: the jump link and the two U-type
            // producers, all warp-scalar words already standing band-local.
            always_comb begin
                if (e0_jmp_x_q[BAND]) begin
                    pass_l = e0_pc4_x_q[BAND];
                end else if (e0_fn_x_q[BAND] == dispatch_pkg::ALU_FN_LUI) begin
                    pass_l = e0_imm_x_q[BAND];
                end else begin
                    pass_l = e0_pci_x_q[BAND];      // AUIPC
                end
            end

            assign addsub_v[lane*WORD_W +: WORD_W] = addsub_l;
            assign logic_v [lane*WORD_W +: WORD_W] = logic_l;
            assign shift_v [lane*WORD_W +: WORD_W] = shift_l;
            assign pass_v  [lane*WORD_W +: WORD_W] = pass_l;
        end
    endgenerate

    // ---- the EX1 rank (gated by the freeze) ---------------------------------
    logic                 e1_valid_q;
    logic [WARP_W-1:0]    e1_warp_q;
    logic [DEST_W-1:0]    e1_rd_q;
    logic                 e1_wb_q;
    logic [LANES-1:0]     e1_mask_q;
    logic [OPERAND_W-1:0] e1_addsub_q;
    logic [OPERAND_W-1:0] e1_logic_q;
    logic [OPERAND_W-1:0] e1_shift_q;
    logic [OPERAND_W-1:0] e1_pass_q;
    logic [LANES-1:0]     e1_eq_q;
    logic [LANES-1:0]     e1_lts_q;
    logic [LANES-1:0]     e1_ltu_q;
    logic [31:0]          e1_pci_q;
    logic [31:0]          e1_pc4_q;
    logic [31:0]          e1_jalr_t_q;
    logic                 e1_branch_q;
    logic                 e1_jump_q;
    logic                 e1_jalr_q;
    logic                 e1_tmemrd_q;
    logic                 e1_join_q;
    logic                 e1_csr_q;
    logic [2:0]           e1_csrid_q;
    logic                 e1_pred_q;
    logic                 e1_immne4_q;
    // The select controls re-registered per band for EX2, replicated as in EX0.
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][SEL_W-1:0] e1_sel_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0]            e1_sltu_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][2:0]       e1_cond_x_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e1_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            e1_valid_q <= e0_valid_q;
        end
    end

    // no-reset: the e1 payload is only consumed when e1_valid_q (reset) is
    // set.
    always_ff @(posedge clk) begin
        if (e0_valid_q && !wb_stall_q) begin
            e1_warp_q   <= e0_warp_q;
            e1_rd_q     <= e0_rd_q;
            e1_wb_q     <= e0_wb_q;
            e1_mask_q   <= e0_mask_q;
            e1_addsub_q <= addsub_v;
            e1_logic_q  <= logic_v;
            e1_shift_q  <= shift_v;
            e1_pass_q   <= pass_v;
            e1_eq_q     <= eq_v;
            e1_lts_q    <= lts_v;
            e1_ltu_q    <= ltu_v;
            e1_pci_q    <= e0_pci_x_q[0];
            e1_pc4_q    <= e0_pc4_x_q[0];
            e1_jalr_t_q <= jalr_t;
            e1_branch_q <= e0_branch_q;
            e1_jump_q   <= e0_jump_q;
            e1_jalr_q   <= e0_jalr_q;
            e1_tmemrd_q <= e0_tmemrd_q;
            e1_join_q   <= e0_join_q;
            e1_csr_q    <= e0_csr_q;
            e1_csrid_q  <= e0_csrid_q;
            e1_pred_q   <= e0_pred_q;
            e1_immne4_q <= e0_immne4_q;
            e1_sel_x_q  <= sel_d;
            e1_sltu_x_q <= sltu_d;
            e1_cond_x_q <= e0_cond_x_q;
        end
    end

    // =========================================================================
    // EX2 — select and reduce off the e1 rank
    // =========================================================================

    logic [OPERAND_W-1:0] res_v;
    logic [LANES-1:0]     taken_v;

    generate
        for (lane = 0; lane < LANES; lane++) begin : g_sel
            localparam int unsigned BAND = lane / BAND_LANES;

            logic [31:0] slt_l;
            logic        taken_l;

            // SLT/SLTU assemble from the registered compares: the only
            // candidate EX1 does not carry as a full word.
            assign slt_l = {31'b0, e1_sltu_x_q[BAND] ? e1_ltu_q[lane]
                                                     : e1_lts_q[lane]};

            // Flat AND-OR of the five registered candidates under the band one-hot.
            assign res_v[lane*WORD_W +: WORD_W] =
                  ({WORD_W{e1_sel_x_q[BAND][SEL_ADDSUB]}}
                   & e1_addsub_q[lane*WORD_W +: WORD_W])
                | ({WORD_W{e1_sel_x_q[BAND][SEL_LOGIC]}}
                   & e1_logic_q[lane*WORD_W +: WORD_W])
                | ({WORD_W{e1_sel_x_q[BAND][SEL_SHIFT]}}
                   & e1_shift_q[lane*WORD_W +: WORD_W])
                | ({WORD_W{e1_sel_x_q[BAND][SEL_PASS]}}
                   & e1_pass_q[lane*WORD_W +: WORD_W])
                | ({WORD_W{e1_sel_x_q[BAND][SEL_SLT]}} & slt_l);

            always_comb begin
                case (e1_cond_x_q[BAND])
                    3'b000:  taken_l = e1_eq_q[lane];       // BEQ
                    3'b001:  taken_l = !e1_eq_q[lane];      // BNE
                    3'b100:  taken_l = e1_lts_q[lane];      // BLT
                    3'b101:  taken_l = !e1_lts_q[lane];     // BGE
                    3'b110:  taken_l = e1_ltu_q[lane];      // BLTU
                    3'b111:  taken_l = !e1_ltu_q[lane];     // BGEU
                    default: taken_l = 1'b0;
                endcase
            end

            assign taken_v[lane] = taken_l;
        end
    endgenerate

    // ---- warp-wide reduction (§4.2/§2.6), registered as scalars -------------
    logic [LANES-1:0] tk_d;
    logic             diverged_d;
    logic             taken_uniform_d;
    assign tk_d            = taken_v & e1_mask_q;
    assign diverged_d      = (tk_d != '0) && (tk_d != e1_mask_q);
    assign taken_uniform_d = (tk_d == e1_mask_q);

    // JALR's PC equalities against both predicted targets; EX3 picks one by the
    // prediction bit.
    logic jalr_ne_pci_d;
    logic jalr_ne_pc4_d;
    assign jalr_ne_pci_d = (e1_jalr_t_q != e1_pci_q);
    assign jalr_ne_pc4_d = (e1_jalr_t_q != e1_pc4_q);

    // ---- the EX2 rank (gated by the freeze) ---------------------------------
    logic                 e2_valid_q;
    logic [WARP_W-1:0]    e2_warp_q;
    logic [DEST_W-1:0]    e2_rd_q;
    logic                 e2_wb_q;
    logic [LANES-1:0]     e2_mask_q;
    logic [OPERAND_W-1:0] e2_res_q;
    logic [LANES-1:0]     e2_tk_q;
    logic                 e2_diverged_q;
    logic                 e2_taken_uniform_q;
    logic                 e2_jalr_ne_pci_q;
    logic                 e2_jalr_ne_pc4_q;
    logic [31:0]          e2_pci_q;
    logic [31:0]          e2_pc4_q;
    logic [31:0]          e2_jalr_t_q;
    logic                 e2_branch_q;
    logic                 e2_jump_q;
    logic                 e2_jalr_q;
    logic                 e2_tmemrd_q;
    logic                 e2_join_q;
    logic                 e2_csr_q;
    logic [2:0]           e2_csrid_q;
    logic                 e2_pred_q;
    logic                 e2_immne4_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e2_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            e2_valid_q <= e1_valid_q;
        end
    end

    // no-reset: the e2 payload is only consumed when e2_valid_q (reset) is
    // set.
    always_ff @(posedge clk) begin
        if (e1_valid_q && !wb_stall_q) begin
            e2_warp_q          <= e1_warp_q;
            e2_rd_q            <= e1_rd_q;
            e2_wb_q            <= e1_wb_q;
            e2_mask_q          <= e1_mask_q;
            e2_res_q           <= res_v;
            e2_tk_q            <= tk_d;
            e2_diverged_q      <= diverged_d;
            e2_taken_uniform_q <= taken_uniform_d;
            e2_jalr_ne_pci_q   <= jalr_ne_pci_d;
            e2_jalr_ne_pc4_q   <= jalr_ne_pc4_d;
            e2_pci_q           <= e1_pci_q;
            e2_pc4_q           <= e1_pc4_q;
            e2_jalr_t_q        <= e1_jalr_t_q;
            e2_branch_q        <= e1_branch_q;
            e2_jump_q          <= e1_jump_q;
            e2_jalr_q          <= e1_jalr_q;
            e2_tmemrd_q        <= e1_tmemrd_q;
            e2_join_q          <= e1_join_q;
            e2_csr_q           <= e1_csr_q;
            e2_csrid_q         <= e1_csrid_q;
            e2_pred_q          <= e1_pred_q;
            e2_immne4_q        <= e1_immne4_q;
        end
    end

    // =========================================================================
    // EX3 — resolve off the e2 rank (ELIG + issue_pkg::WB_OFF_ALU - 1)
    // =========================================================================

    logic flush_bj;    // branch/jump flush, decided this resolve cycle
    always_comb begin
        if (e2_branch_q) begin
            // Divergent: ALWAYS flush to the fall-through (§2.6 pinned
            // policy — the mask narrowed, so the full-mask speculative path
            // is invalid). Uniform: predicted {pci,pc4} vs actual {pci,pc4}
            // differ iff direction differs AND the two PCs differ.
            flush_bj = e2_diverged_q
                       || ((e2_pred_q != e2_taken_uniform_q) && e2_immne4_q);
        end else if (e2_jump_q) begin
            // JAL (actual = pci): flush iff predicted pc4 differs from pci.
            // JALR (actual = jalr_t): flush iff it differs from the
            // predicted side.
            flush_bj = e2_jalr_q ? (e2_pred_q ? e2_jalr_ne_pci_q
                                              : e2_jalr_ne_pc4_q)
                                 : (!e2_pred_q && e2_immne4_q);
        end else begin
            flush_bj = 1'b0;
        end
    end

    // Redirect target (consumed only under a flush): the actual next-PC.
    logic [31:0] actual_next;
    always_comb begin
        if (e2_branch_q) begin
            actual_next = e2_taken_uniform_q ? e2_pci_q : e2_pc4_q;
        end else begin
            actual_next = e2_jalr_q ? e2_jalr_t_q : e2_pci_q;   // JAL: pc+imm
        end
    end

    // JOIN outcome from `reconv_stack`, standing during this EX3 cycle (§2.6).
    logic jn_switch;
    logic jn_merge;
    logic jn_nop;
    assign jn_switch = e2_join_q && jn_valid && (jn_outcome == dispatch_pkg::JN_SWITCH);
    assign jn_merge  = e2_join_q && jn_valid && (jn_outcome == dispatch_pkg::JN_MERGE);
    assign jn_nop    = e2_join_q && jn_valid && (jn_outcome == dispatch_pkg::JN_NOP);

    // Once-per-op side-effect gate (invariant 3).
    logic side_fire;
    assign side_fire = e2_valid_q && !was_frozen_q;

    // ---- JOIN multi-merge drain (§2.6/§4.2) ---------------------------------
    // Sized constants in the concat spelling (apostrophe casts are outside
    // the pinned subset).
    localparam logic [JOIN_N_W-1:0] JN_ONE = {{(JOIN_N_W-1){1'b0}}, 1'b1};
    localparam logic [JOIN_N_W-1:0] JN_TWO = {{(JOIN_N_W-2){1'b0}}, 2'b10};

    logic [JOIN_N_W-1:0] drain_q;
    logic [WARP_W-1:0]   drain_warp_q;
    logic                drain_busy;
    logic                arm;
    logic                drain_pop;
    assign drain_busy = (drain_q != '0);
    assign arm        = side_fire && jn_merge && (jn_drain_n >= JN_TWO)
                        && !drain_busy;
    // Final pop: the cycle the count would reach zero (advance is
    // stall-gated in lockstep with the frozen pipeline).
    assign drain_pop  = (drain_q == JN_ONE) && !wb_stall_q;

    // The arm is not freeze-gated (invariant 8); the advance is. A merge arriving
    // while a drain is busy clears its shadow at once, and `reconv_stack`'s rc_hold
    // vetoes that clear until its walk ends (§2.6).
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            drain_q <= '0;
        end else if (arm) begin
            drain_q <= jn_drain_n - JN_ONE;
        end else if (drain_busy && !wb_stall_q) begin
            drain_q <= drain_q - JN_ONE;
        end
    end

    // no-reset: drain_warp_q is only consumed while drain_q (reset) is
    // non-zero.
    always_ff @(posedge clk) begin
        if (arm) begin
            drain_warp_q <= e2_warp_q;
        end
    end

    // ---- side-effect outputs (all COMBINATIONAL, the EX3 cycle) -------------
    assign rdr_valid  = side_fire && (flush_bj || jn_switch);
    assign rdr_warp   = e2_warp_q;
    assign rdr_target = jn_switch ? jn_next_pc : actual_next;

    // Shadow clear: a correctly-predicted branch/jump, a JOIN_NOP, a
    // single-entry (or drain-collided) JOIN_MERGE — plus the deferred clear
    // at a drain's final pop, which may name a DIFFERENT warp the same
    // cycle (hence the per-warp vector).
    logic resolve_ok;
    assign resolve_ok = ((e2_branch_q || e2_jump_q) && !flush_bj)
                     || jn_nop
                     || (jn_merge && ((jn_drain_n < JN_TWO) || drain_busy));

    always_comb begin
        bs_clear = '0;
        if (side_fire && resolve_ok) begin
            bs_clear[e2_warp_q] = 1'b1;
        end
        if (drain_pop) begin
            bs_clear[drain_warp_q] = 1'b1;
        end
    end

    // Divergence push (§2.6): the parked taken-side group. other_pc is the
    // branch target pc+imm (the taken side parks; the fall-through runs
    // first); the armed rpc is the stack unit's own.
    assign dv_push              = side_fire && e2_branch_q && e2_diverged_q;
    assign dv_push_warp         = e2_warp_q;
    assign dv_push_other_pc     = e2_pci_q;
    assign dv_push_other_mask   = e2_tk_q;
    assign dv_push_restore_mask = e2_mask_q;

    // ---- the §6.4 identity-CSR read value -----------------------------------
    // A constant vector per id, built here off narrow registered controls: lane i's
    // lane_id is i, num_warps and the SM ids are kernel constants, warp_id is this
    // op's warp tag. Bits above each id's width are zero.
    localparam int LANE_IDX_W = 5;           // $clog2(LANES)
    localparam int NWARPS_W   = WARP_W + 1;  // 1..NUM_WARPS needs one extra bit

    logic [OPERAND_W-1:0] csr_v;

    always_comb begin
        csr_v = '0;
        for (int unsigned i = 0; i < LANES; i++) begin
            // The decode is TOTAL: id codes 5-7 are unencodable — a CSR
            // address outside the §6.4 identity set is an illegal
            // instruction (§4.8.3) and never reaches dispatch — so they fold
            // onto the warp_id arm.
            case (e2_csrid_q)
                dispatch_pkg::ALU_CSR_LANE_ID:
                    csr_v[i*WORD_W +: LANE_IDX_W] = i[LANE_IDX_W-1:0];
                dispatch_pkg::ALU_CSR_NUM_WARPS:
                    csr_v[i*WORD_W +: NWARPS_W]   = nwarps_q;
                dispatch_pkg::ALU_CSR_SM_ID:
                    csr_v[i*WORD_W +: 8]          = sm_id;
                dispatch_pkg::ALU_CSR_NUM_SMS:
                    csr_v[i*WORD_W +: 8]          = num_sms;
                default:
                    csr_v[i*WORD_W +: WARP_W]     = e2_warp_q;
            endcase
        end
    end

    // ---- the §4.7 single-entry result buffer --------------------------------
    // Captures at the end of EX3 and presents at ELIG + issue_pkg::WB_OFF_ALU. Not
    // loaded for x0/no-rd. The next unfrozen edge's overwrite is the consume.
    logic                 fx_valid_q;
    logic [WARP_W-1:0]    fx_warp_q;
    logic [DEST_W-1:0]    fx_dest_q;
    logic [LANES-1:0]     fx_mask_q;
    logic [OPERAND_W-1:0] fx_data_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fx_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            fx_valid_q <= e2_valid_q && e2_wb_q;
        end
    end

    // no-reset: fx_{warp,dest,mask,data}_q are only consumed when
    // fx_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (e2_valid_q && e2_wb_q && !wb_stall_q) begin
            fx_warp_q <= e2_warp_q;
            fx_dest_q <= e2_rd_q;
            fx_mask_q <= e2_mask_q;
            // Mutually exclusive classes: the §4.6 TMEMRD row, the §6.4 CSR vector,
            // or the EX2 result.
            fx_data_q <= e2_tmemrd_q ? tm_row
                                     : (e2_csr_q ? csr_v : e2_res_q);
        end
    end

    // ---- the §4.7 skid rank -------------------------------------------------
    // One rank behind the result buffer on the same unfrozen edges, so it holds what
    // the overwrite displaced. The valid copies unconditionally, so a consumed result
    // never lingers.
    logic                 fxs_valid_q;
    logic [WARP_W-1:0]    fxs_warp_q;
    logic [DEST_W-1:0]    fxs_dest_q;
    logic [LANES-1:0]     fxs_mask_q;
    logic [OPERAND_W-1:0] fxs_data_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fxs_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            fxs_valid_q <= fx_valid_q;
        end
    end

    // no-reset: fxs_{warp,dest,mask,data}_q are only consumed when
    // fxs_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (fx_valid_q && !wb_stall_q) begin
            fxs_warp_q <= fx_warp_q;
            fxs_dest_q <= fx_dest_q;
            fxs_mask_q <= fx_mask_q;
            fxs_data_q <= fx_data_q;
        end
    end

    // ---- the presented face: one select between the two adjacent ranks ------
    // Kept node: unkept, the select folds into the arbiter's winner mux and both ranks'
    // data leave the unit; kept, one bundle leaves and the 2:1 sits beside its flops.
    (* keep = 1, dont_touch = "yes" *) logic                               fx_valid_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::WARP_W-1:0]    fx_warp_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::DEST_W-1:0]    fx_dest_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::LANES-1:0]     fx_mask_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::OPERAND_W-1:0] fx_data_x;
    assign fx_valid_x = wb_stall_q ? fxs_valid_q : fx_valid_q;
    assign fx_warp_x  = wb_stall_q ? fxs_warp_q  : fx_warp_q;
    assign fx_dest_x  = wb_stall_q ? fxs_dest_q  : fx_dest_q;
    // The wide selects, one band per skid replica, via the shared package functions.
    assign fx_mask_x = dispatch_pkg::wb_skid_mask(wb_stall_skid_q, fxs_mask_q, fx_mask_q);
    assign fx_data_x = dispatch_pkg::wb_skid_data(wb_stall_skid_q, fxs_data_q, fx_data_q);
    assign fx_valid = fx_valid_x;
    assign fx_warp  = fx_warp_x;
    assign fx_dest  = fx_dest_x;
    assign fx_mask  = fx_mask_x;
    assign fx_data  = fx_data_x;

    // The bundle's rs1/rs2 read ADDRESSES served opcol's GPRF drive; the
    // operands arrive as dp_rs1_q/dp_rs2_q.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.rs1, dp_bundle_q.rs2};

endmodule
