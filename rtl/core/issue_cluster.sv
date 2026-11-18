// issue_cluster: the issue-to-writeback loop: `warp_scheduler`, `scoreboard`, `opcol`,
// `gprf_file`, `wb_arbiter`, `alu_unit` and `divide_unit`, wired together.
//
// Spec: §4.3-§4.7, §6.2-§6.4, §7, §8.
// Sim: no single counterpart; the members mirror WarpScheduler, Scoreboard,
// OperandCollector, WritebackArbiter, ALUUnit and DivideUnit.
//
// Ports. In the SM, `sm_outer_cluster` wires the front-end, `reconv_stack`, multiply and
// SFU faces and `sm_top` the rest; the standalone TB drives them all.
//   hd*_q, mask_q in (REGISTERED forward); hd_pop out (COMBINATIONAL backward): buffer heads.
//   rdz_clear, rc_hold, rc_clear in (COMBINATIONAL backward): branch-shadow clears and veto.
//   panic_issue_inhibit (COMBINATIONAL backward), fl_flush (REGISTERED forward): §4.8.1.
//   lch_*, sm_id, num_sms, pl_* in: launch pulse, identity straps, argument preload (§6.2-§6.4).
//   Occupancy pins, par_conflict, completion faces in: §4.3 gates and §8 counter decrements,
//     each pin-for-pin its producer's.
//   dp_* out (REGISTERED forward): the broadcast dispatch face the other units self-select on.
//   jn_*, tm_*, rdr_*, dv_push_*, ar_*, bs_clear: the ALU's and scheduler's JOIN, TMEMRD,
//     redirect, divergence-push and reconvergence-arm faces.
//   wbr_*, swb_*, mul_fx_*, sfu_fx_* in: the arbiter's other clients; grants out
//     COMBINATIONAL backward; wb_stall_q out REGISTERED backward.
//   is_*, diag_q, pf_*, sb_*, pending_q, outstanding_*_q out: issue and scoreboard state.
//
// Parameters: NUM_WARPS must equal dispatch_pkg::NUM_WARPS (the spine reads that copy).
// STALL_REPL is 1 (one flop for the whole freeze domain) or >= 17 (guarded below).
//
// Stall map (§4.7): `wb_arbiter` emits STALL_REPL identical replicas; each freeze consumer
// anywhere in the composition takes one absolute index, never a re-registered copy (which
// would lag two cycles, past the skid rank's depth). Here: 0 `opcol` (also the index outer
// levels export as the single-bit stall), 1 `warp_scheduler`, 2 `alu_unit`, 3 `divide_unit`
// (its dv_take clear is exempt), 4 the TMEM row rank, 13..16 the ALU skid select.
// `sm_outer_cluster` takes 5..7 and 17..24, `sm_top` 8..12 and 25 upward. With
// STALL_REPL == 1 every index resolves to 0 through stall_idx().
//
// Invariants:
//   1. fx_valid is one-hot-or-zero per logical cycle, and meets a due divide only while
//      wb_stall_q is high (§4.7); the scheduler's bitmap ensures it.
//   2. No read and write of one {warp, register} in one cycle (§7); §8 pending ensures it.
//   3. Preload and arbiter commits never coincide: preload is legal only while idle (§6.2).
//   4. nwarps_q equals the warp count the last launch pulse made resident.
module issue_cluster #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,

    // The scheduler's §4.3 gate geometry, forwarded to `warp_scheduler`; each
    // occupancy cap must track its producer's depth.
    parameter int unsigned GATHER_ENTRIES    = 4,
    parameter int unsigned LDST_FIFO_ENTRIES = 4,
    parameter int unsigned SMEM_FIFO_DEPTH   = 4,
    parameter int unsigned TENSOR_FIFO_DEPTH = 128,
    parameter int unsigned COPY_FIFO_DEPTH   = 16,
    parameter int unsigned LC_W              = 16,

    // Stall-flop replicas (§4.7), forwarded to `wb_arbiter`: 1, or wide enough
    // for every absolute index in the stall map.
    parameter int unsigned STALL_REPL        = 17
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // ---- instruction-buffer head face in (REGISTERED forward) -------------
    // Two entries per warp, `issue_pkg::ib_entry_t` per slice (contract at
    // issue_pkg::ib_entry_t), with each warp's active mask beside them.
    input  logic [NUM_WARPS-1:0]                   hd0_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    input  logic [NUM_WARPS-1:0]                   hd1_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,
    // The §8 pending bits of each entry's register fields (issue_pkg::IB_PEND_*),
    // maintained by `instr_buffer` from pending_q, cmt_* and set_prev_*_q.
    input  logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0] hd0_pend_q,
    input  logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0] hd1_pend_q,
    input  logic [NUM_WARPS-1:0][dispatch_pkg::LANES-1:0] mask_q,
    // Buffer pop (COMBINATIONAL backward): one-cycle pulse for the selected warp;
    // none on a frozen or inhibited cycle.
    output logic [NUM_WARPS-1:0]                   hd_pop,

    // ---- front-end control in --------------------------------------------
    // Fetch's redirect-applied branch-shadow clear (COMBINATIONAL backward, §4.3);
    // the ALU's correct-resolve clear is internal.
    input  logic [NUM_WARPS-1:0]                   rdz_clear,
    // `reconv_stack`'s veto on both shadow clears, and its own clear (§2.6).
    input  logic [NUM_WARPS-1:0]                   rc_hold,
    input  logic [NUM_WARPS-1:0]                   rc_clear,
    // Panic control (§4.8.1): an inhibit without a same-cycle fl_flush
    // re-presents the held issue once (rtl/core/warp_scheduler.sv).
    input  logic                                   panic_issue_inhibit,
    input  logic                                   fl_flush,

    // ---- launch face in (§6.2) --------------------------------------------
    // The pulse fetch's residency also takes, so both residency planes load the
    // same warp set on the same edge.
    input  logic                                   lch_valid,
    input  logic [NUM_WARPS-1:0]                   lch_warps,

    // ---- §4.9.1 grid-barrier plane (wires to `warp_scheduler`) ------------
    // gbar_all_arrived_q REGISTERED forward out (every resident warp parked);
    // gbar_release REGISTERED forward in (clears the plane).
    output logic                                   gbar_all_arrived_q,
    input  logic                                   gbar_release,

    // ---- §6.4 SM identity straps in ---------------------------------------
    // Constant per instance; to `alu_unit`'s CSR mux.
    input  logic [7:0]                             sm_id,
    input  logic [7:0]                             num_sms,

    // ---- argument-preload face in (§6.3) ----------------------------------
    // One warp-uniform register per pulse, replicated to every lane, with
    // priority over the arbiter's write. Asserted only while idle, never with
    // pl_reg == 0.
    input  logic                                   pl_we,
    input  logic [dispatch_pkg::WARP_W-1:0]        pl_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]        pl_reg,
    input  logic [dispatch_pkg::WORD_W-1:0]        pl_data,

    // ---- unit occupancy pins in (REGISTERED forward, §4.3) ----------------
    // Committed depth plus a wrapping push (or completion) total per FIFO gate,
    // from `tensor_cmd_fe`, `copy_engine`, `lsu_cluster` and `smem_unit`.
    input  logic [$clog2(TENSOR_FIFO_DEPTH+1)-1:0] ten_size_q,
    input  logic [$clog2(TENSOR_FIFO_DEPTH+1):0]   ten_pushes_q,
    input  logic [$clog2(COPY_FIFO_DEPTH+1)-1:0]   cp_size_q,
    input  logic [$clog2(COPY_FIFO_DEPTH+1):0]     cp_pushes_q,
    input  logic                                   cp_full_q,
    input  logic [$clog2(LDST_FIFO_ENTRIES+1)-1:0] st_fifo_count_q,
    input  logic [$clog2(LDST_FIFO_ENTRIES+1):0]   st_fifo_pushes_q,
    input  logic [$clog2(SMEM_FIFO_DEPTH+1)-1:0]   sm_fifo_size_q,
    input  logic [$clog2(SMEM_FIFO_DEPTH+1):0]     sm_completions_q,
    input  logic                                   sm_store_path_quiescent_q,
    // The tensor drain's two-ahead read-row parity, one bit per slice (§4.3's
    // TMEMRD gate, §7.1), folded from `tensor_drain` by `sm_top`.
    input  logic [1:0]                             par_conflict,

    // ---- scoreboard completion faces in (§4.6.1/§4.6.2/§5.2, §8) ----------
    // Outstanding-counter decrements: tensor completion (COMBINATIONAL), copy
    // completion (REGISTERED), the gather file's writeback release (COMBINATIONAL)
    // and its live-lane x0 drop (REGISTERED, §5.2.1), and the coalescer's
    // entry retire (REGISTERED).
    input  logic                                   tcomp_valid,
    input  logic [issue_pkg::WARP_W-1:0]           tcomp_warp,
    input  logic                                   ccomp_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           ccomp_warp_q,
    input  logic                                   gdec_valid,
    input  logic [issue_pkg::WARP_W-1:0]           gdec_warp,
    input  logic                                   gxd_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           gxd_warp_q,
    input  logic                                   eret_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           eret_warp_q,

    // ---- dispatch face out (REGISTERED forward, §4.4/§4.5) ----------------
    // Broadcast to the units outside this node, each self-selecting on
    // dp_bundle_q.unit; the operands are `gprf_file`'s read registers, valid
    // with the sideband.
    output logic                                   dp_valid_q,
    output dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_a_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_b_q,

    // ---- ALU-side faces --------------------------------------------------
    // `reconv_stack`'s JOIN outcome (§2.6), the TMEMRD row request and return
    // (§7.1), the ALU's branch redirect (§4.2) and divergence push (§2.6).
    // dv_push* is the ALU's; dv_valid_q / dv_due_q / dv_busy_q are the divide's.
    input  logic                                   jn_valid,
    input  dispatch_pkg::alu_join_e                jn_outcome,
    input  logic [31:0]                            jn_next_pc,
    input  logic [dispatch_pkg::JOIN_N_W-1:0]      jn_drain_n,
    output logic                                   tm_req,
    output logic [11:0]                            tm_req_row,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     tm_row,
    output logic                                   rdr_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        rdr_warp,
    output logic [31:0]                            rdr_target,
    output logic                                   dv_push,
    output logic [dispatch_pkg::WARP_W-1:0]        dv_push_warp,
    output logic [31:0]                            dv_push_other_pc,
    output logic [dispatch_pkg::LANES-1:0]         dv_push_other_mask,
    output logic [dispatch_pkg::LANES-1:0]         dv_push_restore_mask,
    // The ALU's correct-resolve shadow clear (§4.3), consumed by the scheduler;
    // exported for observability.
    output logic [NUM_WARPS-1:0]                   bs_clear,

    // §2.6 reconvergence arm face (REGISTERED forward, ACT rank): one pulse per
    // issued instruction, which `reconv_stack` uses to arm or clear the armed rpc.
    output logic                                   ar_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        ar_warp,
    output logic                                   ar_setrpc,
    output logic                                   ar_hold,
    output logic [31:0]                            ar_pc,
    output logic [31:0]                            ar_imm,

    // ---- writeback client faces in (REGISTERED forward, §4.7) -------------
    // Pin-for-pin `lsu_gather_file`'s wbr_* and `smem_unit`'s wb_*.
    input  logic                                   wbr_valid_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        wbr_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        wbr_dest_q,
    input  logic [dispatch_pkg::LANES-1:0]         wbr_mask_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     wbr_data_q,
    input  logic                                   swb_valid_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        swb_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        swb_dest_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     swb_data_q,
    // `multiply_unit`'s and `sfu_unit`'s selected fx_* faces (COMBINATIONAL out
    // of each unit's rank select). A driver presents only at the slot its issue
    // reserved in the §4.3 bitmap.
    input  logic                                   mul_fx_valid,
    input  logic [dispatch_pkg::WARP_W-1:0]        mul_fx_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]        mul_fx_dest,
    input  logic [dispatch_pkg::LANES-1:0]         mul_fx_mask,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     mul_fx_data,
    input  logic                                   sfu_fx_valid,
    input  logic [dispatch_pkg::WARP_W-1:0]        sfu_fx_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]        sfu_fx_dest,
    input  logic [dispatch_pkg::LANES-1:0]         sfu_fx_mask,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     sfu_fx_data,

    // ---- writeback observability / grants out ----------------------------
    // Client grants (COMBINATIONAL backward, each meaningful only while its valid
    // is high); fx_valid is the packed selected-face vector, one-hot or zero
    // (index dispatch_pkg::FIXED_ALU is the composed ALU's); the divide's slot.
    output logic                                   wbr_accept,
    output logic                                   swb_take,
    output logic [dispatch_pkg::NUM_FIXED-1:0]     fx_take,
    output logic [dispatch_pkg::NUM_FIXED-1:0]     fx_valid,
    output logic                                   dv_valid_q,
    output logic                                   dv_due_q,
    output logic                                   dv_take,
    output logic                                   dv_busy_q,
    output logic                                   cmt_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        cmt_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        cmt_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         cmt_mask_q,
    // REGISTERED backward, second rank: the previous edge was frozen. The
    // once-per-presentation dedup key for `alu_unit` and `reconv_stack`.
    output logic                                   was_frozen_q,
    // The §4.7 writeback stall replica bank (REGISTERED backward, high = this
    // cycle is frozen); indices per the stall map.
    output logic [STALL_REPL-1:0]                  wb_stall_q,

    // ---- issue-stage observability out ------------------------------------
    // The issue face, per-warp diagnostics, the §4.8.1 fault face and the issue
    // sidebands. shld_valid_q / shld_deadline_q are the scheduler's reserved-SHLD
    // deadline pair (swb_valid_q / swb_deadline_q there, renamed here; no consumer).
    output logic                                   is_valid_q,
    output dispatch_pkg::dispatch_bundle_t         is_bundle_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] diag_q,
    output logic                                   pf_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           pf_warp_q,
    output logic [3:0]                             pf_cause_q,
    output logic [11:0]                            tmrow_q,
    // §2.7.1 CPSHAPE marker, registered with is_bundle_q; `copy_dispatch` delays
    // it one rank to align with the dispatch face.
    output logic                                   cps_valid_q,
    output logic                                   shld_valid_q,
    output logic [LC_W-1:0]                        shld_deadline_q,
    output logic [LC_W-1:0]                        logical_cycle_q,
    // The §6.5 retirement pulse (consumed internally by the scheduler).
    output logic                                   deact_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        deact_warp_q,

    // ---- scoreboard state out (§8) -----------------------------------------
    // The scheduler's per-warp one-hot-or-zero set face (sb_set_reg_w[w] valid
    // where sb_set_oh[w] is set; observation only) and the committed planes.
    output logic [NUM_WARPS-1:0]                   sb_set_oh,
    output logic [NUM_WARPS-1:0][dispatch_pkg::DEST_W-1:0] sb_set_reg_w,
    output logic                                   set_prev_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           set_prev_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        set_prev_reg_q,
    output logic [NUM_WARPS-1:0][dispatch_pkg::NUM_REGS-1:0] pending_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_tensor_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_copy_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_lsu_q
);

    // ---- scheduler → scoreboard increment faces ----------------------------
    // Per warp and one-hot-or-zero, like the set face.
    logic [NUM_WARPS-1:0] tinc_oh;
    logic [NUM_WARPS-1:0] cinc_oh;
    logic [NUM_WARPS-1:0] linc_oh;

    // ---- opcol → gprf_file read drive --------------------------------------
    logic                              gr_en_a;
    logic [dispatch_pkg::WARP_W-1:0]   gr_warp_a;
    logic [dispatch_pkg::DEST_W-1:0]   gr_reg_a;
    logic                              gr_en_b;
    logic [dispatch_pkg::WARP_W-1:0]   gr_warp_b;
    logic [dispatch_pkg::DEST_W-1:0]   gr_reg_b;

    // ---- wb_arbiter → gprf_file write drive --------------------------------
    logic                               gw_en;
    logic [dispatch_pkg::WARP_W-1:0]    gw_warp;
    logic [dispatch_pkg::DEST_W-1:0]    gw_reg;
    logic [dispatch_pkg::LANES-1:0]     gw_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] gw_data;

    // ---- this node's §4.7 stall-map indices -----------------------------
    localparam int unsigned WB_STALL_OPCOL = 0;
    localparam int unsigned WB_STALL_WS    = 1;
    localparam int unsigned WB_STALL_ALU   = 2;
    localparam int unsigned WB_STALL_DIV   = 3;
    localparam int unsigned WB_STALL_TMROW = 4;
    // Base of the ALU's WB_SKID_REPL skid-select replicas (13..16).
    localparam int unsigned WB_STALL_ALU_SKID = 13;

    // The absolute index, or 0 when STALL_REPL == 1. The outer clusters define the
    // same name; the VARHIDDEN waiver covers this copy nesting under theirs.
    /* verilator lint_off VARHIDDEN */
    function automatic int unsigned stall_idx(input int unsigned idx);
    /* verilator lint_on VARHIDDEN */
        stall_idx = (STALL_REPL == 1) ? 0 : idx;
    endfunction

    localparam int BAD_STALL_REPL = (STALL_REPL != 1 && STALL_REPL < 17) ? 1 : 0;
    // Package constants against each other; Yosys takes $bits of a value, not a type.
    localparam issue_pkg::ib_entry_t IB_ENTRY_ZERO = '0;
    localparam int BAD_OP_W     = (issue_pkg::OP_W != dispatch_pkg::OP_W) ? 1 : 0;
    localparam int BAD_UNIT_W   = (issue_pkg::UNIT_W != $bits(dp_bundle_q.unit)) ? 1 : 0;
    localparam int BAD_NUM_REGS = (issue_pkg::NUM_REGS != dispatch_pkg::NUM_REGS) ? 1 : 0;
    localparam int BAD_IB_W     = (issue_pkg::IB_ENTRY_W != $bits(IB_ENTRY_ZERO)) ? 1 : 0;
    localparam int BAD_BUNDLE_W = (dispatch_pkg::BUNDLE_W != $bits(dp_bundle_q)) ? 1 : 0;
    localparam int BAD_OFF_SFU  =
        (issue_pkg::WB_OFF_SFU != dispatch_pkg::SFU_OCCUPANCY + 4) ? 1 : 0;
    localparam int BAD_OFF_DIV  =
        (issue_pkg::WB_OFF_DIVIDE != dispatch_pkg::DIV_WC_COMPUTE + 7) ? 1 : 0;
    localparam int BAD_OFF_MUL  =
        (issue_pkg::WB_OFF_MULTIPLY != 4 + 4 + issue_pkg::SPACING_MULTIPLY - 1) ? 1 : 0;
    localparam int BAD_BM_LEN   =
        (issue_pkg::BITMAP_LEN != issue_pkg::WB_OFF_DIVIDE + 1) ? 1 : 0;
    localparam int BAD_SPC_SFU  =
        (issue_pkg::SPACING_SFU != dispatch_pkg::SFU_OCCUPANCY) ? 1 : 0;
    generate
    if (BAD_STALL_REPL != 0) begin : g_stall_repl_guard
        issue_cluster_stall_bank_must_cover_every_freeze_consumer u_static_assert ();
    end
    if (BAD_OP_W != 0) begin : g_op_w_guard
        issue_cluster_op_width_must_agree_across_packages u_static_assert ();
    end
    if (BAD_UNIT_W != 0) begin : g_unit_w_guard
        issue_cluster_unit_width_must_be_the_exec_unit_enum_width u_static_assert ();
    end
    if (BAD_NUM_REGS != 0) begin : g_num_regs_guard
        issue_cluster_register_count_must_agree_across_packages u_static_assert ();
    end
    if (BAD_IB_W != 0) begin : g_ib_w_guard
        issue_cluster_ib_entry_width_must_equal_the_entry_struct u_static_assert ();
    end
    if (BAD_BUNDLE_W != 0) begin : g_bundle_w_guard
        issue_cluster_bundle_width_must_equal_the_bundle_struct u_static_assert ();
    end
    if (BAD_OFF_SFU != 0) begin : g_off_sfu_guard
        issue_cluster_sfu_offset_must_be_occupancy_plus_issue_edges u_static_assert ();
    end
    if (BAD_OFF_DIV != 0) begin : g_off_div_guard
        issue_cluster_divide_offset_must_be_worst_compute_plus_seven u_static_assert ();
    end
    if (BAD_OFF_MUL != 0) begin : g_off_mul_guard
        issue_cluster_multiply_offset_must_follow_its_drain_groups u_static_assert ();
    end
    if (BAD_BM_LEN != 0) begin : g_bm_len_guard
        issue_cluster_bitmap_must_end_at_the_divide_offset u_static_assert ();
    end
    if (BAD_SPC_SFU != 0) begin : g_spc_sfu_guard
        issue_cluster_sfu_spacing_must_be_its_occupancy u_static_assert ();
    end
    endgenerate

    // ---- alu_unit → wb_arbiter, the FIXED_ALU client slice -----------------
    // The unit's selected face (§4.7).
    logic                               alu_fx_valid;
    logic [dispatch_pkg::WARP_W-1:0]    alu_fx_warp;
    logic [dispatch_pkg::DEST_W-1:0]    alu_fx_dest;
    logic [dispatch_pkg::LANES-1:0]     alu_fx_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] alu_fx_data;

    // ---- divide_unit → wb_arbiter, the dv_* completion slot ----------------
    logic [dispatch_pkg::WARP_W-1:0]    dv_warp_q;
    logic [dispatch_pkg::DEST_W-1:0]    dv_dest_q;
    logic [dispatch_pkg::LANES-1:0]     dv_mask_q;
    logic [dispatch_pkg::OPERAND_W-1:0] dv_data_q;

    // The arbiter's packed fixed-client vectors (§4.7): client i at [i*W +: W], so
    // the concatenation order SFU, MUL, ALU matches dispatch_pkg::FIXED_* = 2/1/0.
    logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::WARP_W-1:0]    fx_warp;
    logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::DEST_W-1:0]    fx_dest;
    logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::LANES-1:0]     fx_mask;
    logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::OPERAND_W-1:0] fx_data;

    assign fx_valid = {sfu_fx_valid, mul_fx_valid, alu_fx_valid};
    assign fx_warp  = {sfu_fx_warp,  mul_fx_warp,  alu_fx_warp};
    assign fx_dest  = {sfu_fx_dest,  mul_fx_dest,  alu_fx_dest};
    assign fx_mask  = {sfu_fx_mask,  mul_fx_mask,  alu_fx_mask};
    assign fx_data  = {sfu_fx_data,  mul_fx_data,  alu_fx_data};

    // ==== The issue stage (§4.3) and its state block (§8) ====================================

    warp_scheduler #(
        .NUM_WARPS         (NUM_WARPS),
        .GATHER_ENTRIES    (GATHER_ENTRIES),
        .LDST_FIFO_ENTRIES (LDST_FIFO_ENTRIES),
        .SMEM_FIFO_DEPTH   (SMEM_FIFO_DEPTH),
        .TENSOR_FIFO_DEPTH (TENSOR_FIFO_DEPTH),
        .COPY_FIFO_DEPTH   (COPY_FIFO_DEPTH),
        .LC_W              (LC_W)
    ) u_sched (
        .clk                       (clk),
        .rst_n                     (rst_n),
        .hd0_valid_q               (hd0_valid_q),
        .hd0_entry_q               (hd0_entry_q),
        .hd1_valid_q               (hd1_valid_q),
        .hd1_entry_q               (hd1_entry_q),
        .hd0_pend_q                (hd0_pend_q),
        .hd1_pend_q                (hd1_pend_q),
        .mask_q                    (mask_q),
        .hd_pop                    (hd_pop),
        .deact_valid_q             (deact_valid_q),
        .deact_warp_q              (deact_warp_q),
        .bs_clear                  (bs_clear),
        .rdz_clear                 (rdz_clear),
        .rc_hold                   (rc_hold),
        .rc_clear                  (rc_clear),
        .ar_valid                  (ar_valid),
        .ar_warp                   (ar_warp),
        .ar_setrpc                 (ar_setrpc),
        .ar_hold                   (ar_hold),
        .ar_pc                     (ar_pc),
        .ar_imm                    (ar_imm),
        .panic_issue_inhibit       (panic_issue_inhibit),
        .fl_flush                  (fl_flush),
        .dv_busy_q                 (dv_busy_q),
        .ten_size_q                (ten_size_q),
        .ten_pushes_q              (ten_pushes_q),
        .cp_size_q                 (cp_size_q),
        .cp_pushes_q               (cp_pushes_q),
        .cp_full_q                 (cp_full_q),
        .st_fifo_count_q           (st_fifo_count_q),
        .st_fifo_pushes_q          (st_fifo_pushes_q),
        .sm_fifo_size_q            (sm_fifo_size_q),
        .sm_completions_q          (sm_completions_q),
        .sm_store_path_quiescent_q (sm_store_path_quiescent_q),
        .par_conflict              (par_conflict),
        .outstanding_tensor_q      (outstanding_tensor_q),
        .outstanding_copy_q        (outstanding_copy_q),
        .outstanding_lsu_q         (outstanding_lsu_q),
        .sb_set_oh                 (sb_set_oh),
        .sb_set_reg_w              (sb_set_reg_w),
        .tinc_oh                   (tinc_oh),
        .cinc_oh                   (cinc_oh),
        .linc_oh                   (linc_oh),
        .set_prev_valid_q          (set_prev_valid_q),
        .set_prev_warp_q           (set_prev_warp_q),
        .set_prev_reg_q            (set_prev_reg_q),
        .lch_valid                 (lch_valid),
        .lch_warps                 (lch_warps),
        .gbar_all_arrived_q        (gbar_all_arrived_q),
        .gbar_release              (gbar_release),
        .is_valid_q                (is_valid_q),
        .is_bundle_q               (is_bundle_q),
        .tmrow_q                   (tmrow_q),
        .cps_valid_q               (cps_valid_q),
        .swb_valid_q               (shld_valid_q),
        .swb_deadline_q            (shld_deadline_q),
        .logical_cycle_q           (logical_cycle_q),
        .pf_valid_q                (pf_valid_q),
        .pf_warp_q                 (pf_warp_q),
        .pf_cause_q                (pf_cause_q),
        .diag_q                    (diag_q),
        .wb_stall_q                (wb_stall_q[stall_idx(WB_STALL_WS)])
    );

    scoreboard #(
        .NUM_WARPS (NUM_WARPS)
    ) u_sb (
        .clk                  (clk),
        .rst_n                (rst_n),
        .sb_set_oh            (sb_set_oh),
        .sb_set_reg_w         (sb_set_reg_w),
        .cmt_valid_q          (cmt_valid_q),
        .cmt_warp_q           (cmt_warp_q),
        .cmt_dest_q           (cmt_dest_q),
        .tinc_oh              (tinc_oh),
        .tcomp_valid          (tcomp_valid),
        .tcomp_warp           (tcomp_warp),
        .cinc_oh              (cinc_oh),
        .ccomp_valid_q        (ccomp_valid_q),
        .ccomp_warp_q         (ccomp_warp_q),
        .linc_oh              (linc_oh),
        .gdec_valid           (gdec_valid),
        .gdec_warp            (gdec_warp),
        .gxd_valid_q          (gxd_valid_q),
        .gxd_warp_q           (gxd_warp_q),
        .eret_valid_q         (eret_valid_q),
        .eret_warp_q          (eret_warp_q),
        .pending_q            (pending_q),
        .outstanding_tensor_q (outstanding_tensor_q),
        .outstanding_copy_q   (outstanding_copy_q),
        .outstanding_lsu_q    (outstanding_lsu_q)
    );

    // ==== The spine (§4.4/§4.7/§7) ===========================================================

    opcol u_opcol (
        .clk           (clk),
        .rst_n         (rst_n),
        .is_valid_q    (is_valid_q),
        .is_bundle_q   (is_bundle_q),
        .gr_en_a       (gr_en_a),
        .gr_warp_a     (gr_warp_a),
        .gr_reg_a      (gr_reg_a),
        .gr_en_b       (gr_en_b),
        .gr_warp_b     (gr_warp_b),
        .gr_reg_b      (gr_reg_b),
        .dp_valid_q    (dp_valid_q),
        .dp_bundle_q   (dp_bundle_q),
        .deact_valid_q (deact_valid_q),
        .deact_warp_q  (deact_warp_q),
        .wb_stall_q    (wb_stall_q[stall_idx(WB_STALL_OPCOL)])
    );

    // ---- host preload → gprf_file write mux --------------------------------
    // Preload wins; §6.2 keeps the drives disjoint (preload only while idle).
    logic                               gpw_en;
    logic [dispatch_pkg::WARP_W-1:0]    gpw_warp;
    logic [dispatch_pkg::DEST_W-1:0]    gpw_reg;
    logic [dispatch_pkg::LANES-1:0]     gpw_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] gpw_data;
    assign gpw_en   = gw_en | pl_we;
    assign gpw_warp = pl_we ? pl_warp : gw_warp;
    assign gpw_reg  = pl_we ? pl_reg  : gw_reg;
    assign gpw_mask = pl_we ? {dispatch_pkg::LANES{1'b1}} : gw_mask;
    assign gpw_data = pl_we ? {dispatch_pkg::LANES{pl_data}} : gw_data;

    gprf_file #(
        .NUM_WARPS (dispatch_pkg::NUM_WARPS),
        .LANES     (dispatch_pkg::LANES),
        .WORD_W    (dispatch_pkg::WORD_W)
    ) u_gprf (
        .clk         (clk),
        .rd_en_a     (gr_en_a),
        .rd_warp_a   (gr_warp_a),
        .rd_reg_a    (gr_reg_a),
        .rd_data_a_q (dp_op_a_q),
        .rd_en_b     (gr_en_b),
        .rd_warp_b   (gr_warp_b),
        .rd_reg_b    (gr_reg_b),
        .rd_data_b_q (dp_op_b_q),
        .wr_en       (gpw_en),
        .wr_warp     (gpw_warp),
        .wr_reg      (gpw_reg),
        .wr_mask     (gpw_mask),
        .wr_data     (gpw_data)
    );

    wb_arbiter #(
        .STALL_REPL (STALL_REPL)
    ) u_wb_arbiter (
        .clk           (clk),
        .rst_n         (rst_n),
        .wbr_valid_q   (wbr_valid_q),
        .wbr_warp_q    (wbr_warp_q),
        .wbr_dest_q    (wbr_dest_q),
        .wbr_mask_q    (wbr_mask_q),
        .wbr_data_q    (wbr_data_q),
        .swb_valid_q   (swb_valid_q),
        .swb_warp_q    (swb_warp_q),
        .swb_dest_q    (swb_dest_q),
        .swb_data_q    (swb_data_q),
        .fx_valid      (fx_valid),
        .fx_warp       (fx_warp),
        .fx_dest       (fx_dest),
        .fx_mask       (fx_mask),
        .fx_data       (fx_data),
        .dv_valid_q    (dv_valid_q),
        .dv_due_q      (dv_due_q),
        .dv_warp_q     (dv_warp_q),
        .dv_dest_q     (dv_dest_q),
        .dv_mask_q     (dv_mask_q),
        .dv_data_q     (dv_data_q),
        .gw_en         (gw_en),
        .gw_warp       (gw_warp),
        .gw_reg        (gw_reg),
        .gw_mask       (gw_mask),
        .gw_data       (gw_data),
        .cmt_valid_q   (cmt_valid_q),
        .cmt_warp_q    (cmt_warp_q),
        .cmt_dest_q    (cmt_dest_q),
        .cmt_mask_q    (cmt_mask_q),
        .was_frozen_q  (was_frozen_q),
        .wb_stall_q    (wb_stall_q),
        .wbr_accept    (wbr_accept),
        .swb_take      (swb_take),
        .fx_take       (fx_take),
        .dv_take       (dv_take)
    );

    // ==== The two composed execution units (§4.5/§4.6/§4.7) ==================================

    // ---- the §6.4 launched-warp count --------------------------------------
    // CSR num_warps (0xC02): popcount(lch_warps) latched on the launch pulse, the
    // edge and word `warp_scheduler`'s residency plane loads. Launch is legal only
    // while idle (§6.2), so no in-flight CSR read sees a change. Resets to NUM_WARPS,
    // matching the scheduler's reset-all-active residency.
    localparam int                    WCNT_W     = dispatch_pkg::WARP_W + 1;
    localparam logic [WCNT_W-1:0]     WCNT_ONE   = WCNT_W'(1);
    localparam logic [WCNT_W-1:0]     NWARPS_RST = WCNT_W'(NUM_WARPS);

    logic [WCNT_W-1:0] lch_count;
    logic [WCNT_W-1:0] nwarps_q;

    always_comb begin
        lch_count = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (lch_warps[w]) lch_count = lch_count + WCNT_ONE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            nwarps_q <= NWARPS_RST;
        end else if (lch_valid) begin
            nwarps_q <= lch_count;
        end
    end

    // ---- the TMEM row sideband's operand-collect rank ----------------------
    // Delays the scheduler's §2.2 effective row (tmrow_q, beside the issue face) by
    // the one rank `opcol` adds, so `alu_unit`'s TMEMRD reads it beside the dispatch
    // face. Frozen with `opcol`, so a held TMEMRD re-queries the same row.
    // `tensor_dispatch` keeps its own copy of this rank.
    logic [11:0] tmrow_dp_q;

    pipe_delay #(
        .WIDTH (12),
        .DEPTH (1)
    ) u_tmrow_delay (
        .clk (clk),
        .en  (!wb_stall_q[stall_idx(WB_STALL_TMROW)]),
        .d   (tmrow_q),
        .q   (tmrow_dp_q)
    );
    // The ALU's skid-select replicas, or the single flop replicated when STALL_REPL == 1.
    logic [dispatch_pkg::WB_SKID_REPL-1:0] alu_stall_skid;
    generate
    if (STALL_REPL == 1) begin : g_alu_skid_one
        assign alu_stall_skid = {dispatch_pkg::WB_SKID_REPL{wb_stall_q[0]}};
    end else begin : g_alu_skid_bank
        assign alu_stall_skid = wb_stall_q[WB_STALL_ALU_SKID +: dispatch_pkg::WB_SKID_REPL];
    end
    endgenerate


    alu_unit u_alu (
        .clk                  (clk),
        .rst_n                (rst_n),
        .dp_valid_q           (dp_valid_q),
        .dp_bundle_q          (dp_bundle_q),
        .dp_rs1_q             (dp_op_a_q),
        .dp_rs2_q             (dp_op_b_q),
        .jn_valid             (jn_valid),
        .jn_outcome           (jn_outcome),
        .jn_next_pc           (jn_next_pc),
        .jn_drain_n           (jn_drain_n),
        .tmrow_dp_q           (tmrow_dp_q),
        .nwarps_q             (nwarps_q),
        .sm_id                (sm_id),
        .num_sms              (num_sms),
        .tm_req               (tm_req),
        .tm_req_row           (tm_req_row),
        .tm_row               (tm_row),
        .rdr_valid            (rdr_valid),
        .rdr_warp             (rdr_warp),
        .rdr_target           (rdr_target),
        .bs_clear             (bs_clear),
        .dv_push              (dv_push),
        .dv_push_warp         (dv_push_warp),
        .dv_push_other_pc     (dv_push_other_pc),
        .dv_push_other_mask   (dv_push_other_mask),
        .dv_push_restore_mask (dv_push_restore_mask),
        .fx_valid             (alu_fx_valid),
        .fx_warp              (alu_fx_warp),
        .fx_dest              (alu_fx_dest),
        .fx_mask              (alu_fx_mask),
        .fx_data              (alu_fx_data),
        .wb_stall_q           (wb_stall_q[stall_idx(WB_STALL_ALU)]),
        .wb_stall_skid_q      (alu_stall_skid),
        .was_frozen_q         (was_frozen_q)
    );

    divide_unit u_div (
        .clk         (clk),
        .rst_n       (rst_n),
        .dp_valid_q  (dp_valid_q),
        .dp_bundle_q (dp_bundle_q),
        .dp_rs1_q    (dp_op_a_q),
        .dp_rs2_q    (dp_op_b_q),
        .dv_valid_q  (dv_valid_q),
        .dv_due_q    (dv_due_q),
        .dv_warp_q   (dv_warp_q),
        .dv_dest_q   (dv_dest_q),
        .dv_mask_q   (dv_mask_q),
        .dv_data_q   (dv_data_q),
        .busy_q      (dv_busy_q),
        .dv_take     (dv_take),
        .wb_stall_q  (wb_stall_q[stall_idx(WB_STALL_DIV)])
    );

endmodule
