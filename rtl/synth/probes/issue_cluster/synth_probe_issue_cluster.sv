// synth_probe_issue_cluster — composed fit probe (P44) for the first
// CLOSED-LOOP DUT in the tree: `issue_cluster` (warp_scheduler + scoreboard +
// the spine — opcol + gprf_file + wb_arbiter — + alu_unit + divide_unit,
// wires only), with every remaining face driven from harness registers.
//
// The loop this probe prices for the first time: an instruction is selected
// by the scan, presents on the issue face, collects operands from the real
// GPRF, executes in a real execution unit, wins the real writeback arbiter,
// writes the real register file, and clears its own pending bit through the
// real `cmt_*` face — with the scheduler's next scan reading the result. Two
// cross-unit cones exist here that no standalone probe could show: the
// arbiter's freeze reaching the scheduler's whole bookkeeping freeze, and the
// ALU's `bs_clear` reaching the branch shadow. The freeze is REGISTERED
// backward, so the first of those is now two cones on either side of a flop:
// the stall equation off the registered client faces INTO the replica bank,
// and each replica's own fan-out out of it. This is the composition that
// prices the bank — `STALL_REPL` is the cluster's own default, one replica
// per in-cluster consumer.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE RESOURCES, as exact member sums and a HARD gate: **M10K == 64**
//      (the GPRF's own, P32's count — nothing else in the cluster may claim a
//      block; the scheduler, the scoreboard, the arbiter, `opcol`, the ALU
//      and the narrow divide contribute zero), **MLAB == 0**, **DSP == 0**.
//      An MLAB or a 65th block is a rule-2 inference finding, not a fit
//      surprise.
//
//   2. THE COMPOSED ALM, measured with no bracket: the whole issue loop's
//      fabric cost in one number, against the sum of the standalone fits
//      (P43 + P34 + P35 + P39).
//
//   3. THE TIMING, INFORMATIONAL at cluster scale by the ratified plan
//      decision (D6) — the P23/P27/P34 precedent. Recorded with its violator
//      families, not gated; 150 MHz at cluster scale re-opens at full-SM
//      floorplanning. Resources remain the hard gate.
//
// HARNESS SHAPE — the standing probe rules (the P31/P34 composed-top idiom):
// one narrow control chain sliced disjointly across every narrow face, one
// wide chain sliced disjointly across the 1,024-bit operand/data faces plus
// the head-entry and active-mask planes, a SECOND wide chain for the two
// un-composed fixed-client faces (`multiply_unit`'s and `sfu_unit`'s sec 4.7
// SELECTED faces — each must be a real independent source or the arbiter's
// winner mux prices fewer arms than the lattice has, and the split keeps
// each shift register under the lint replication limit), a `dont_merge`
// input re-rank so the launches are
// parallel and freely placeable, a direct output capture rank with zero
// logic levels off the pins, and a two-level XOR fold a cycle later. All ~100 output pins enter the capture rank, so nothing is
// trimmable — in particular the un-composed dispatch broadcast, which is a
// REAL cluster edge (the six un-composed execution units are its consumers)
// and must be priced as one.
module synth_probe_issue_cluster (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    // ---- geometry: the shipped default shape, identical to P43's -----------
    localparam int unsigned NW        = issue_pkg::NUM_WARPS;      // 8
    localparam int unsigned WARP_W    = issue_pkg::WARP_W;         // 3
    localparam int unsigned DEST_W    = dispatch_pkg::DEST_W;      // 5
    localparam int unsigned NUM_REGS  = dispatch_pkg::NUM_REGS;    // 32
    localparam int unsigned LANES     = dispatch_pkg::LANES;       // 32
    localparam int unsigned OPERAND_W = dispatch_pkg::OPERAND_W;   // 1024
    localparam int unsigned BUNDLE_W  = dispatch_pkg::BUNDLE_W;    // 128
    localparam int unsigned NFIX      = dispatch_pkg::NUM_FIXED;   // 3
    localparam int unsigned JN_N_W    = dispatch_pkg::JOIN_N_W;    // 5
    localparam int unsigned IB_W      = issue_pkg::IB_ENTRY_W;     // 110
    localparam int unsigned PD_W      = issue_pkg::IB_PEND_W;      // 3
    localparam int unsigned OC_W      = issue_pkg::OUTCOME_W;      // 5
    localparam int unsigned OS_W      = issue_pkg::OUTSTANDING_W;  // 8

    localparam int unsigned GATHER_ENTRIES    = 4;
    localparam int unsigned LDST_FIFO_ENTRIES = issue_pkg::LDST_FIFO_ENTRIES;
    localparam int unsigned SMEM_FIFO_DEPTH   = issue_pkg::SMEM_FIFO_DEPTH;
    localparam int unsigned TENSOR_FIFO_DEPTH = issue_pkg::TENSOR_FIFO_DEPTH;
    localparam int unsigned COPY_FIFO_DEPTH   = issue_pkg::COPY_FIFO_DEPTH;
    localparam int unsigned LC_W              = 16;
    // The cluster's own replica count: one stall flop per in-cluster
    // freeze-domain consumer (`issue_cluster`'s default and its elaboration
    // floor). This probe is where that bank is priced.
    localparam int unsigned STALL_REPL        = dispatch_pkg::WB_STALL_ISSUE_FLOOR;

    localparam int unsigned TSZ_W = $clog2(TENSOR_FIFO_DEPTH + 1);      // 8
    localparam int unsigned TPU_W = $clog2(TENSOR_FIFO_DEPTH + 1) + 1;  // 9
    localparam int unsigned CSZ_W = $clog2(COPY_FIFO_DEPTH + 1);        // 5
    localparam int unsigned CPU_W = $clog2(COPY_FIFO_DEPTH + 1) + 1;    // 6
    localparam int unsigned LSZ_W = $clog2(LDST_FIFO_ENTRIES + 1);      // 3
    localparam int unsigned LPU_W = $clog2(LDST_FIFO_ENTRIES + 1) + 1;  // 4
    localparam int unsigned SSZ_W = $clog2(SMEM_FIFO_DEPTH + 1);        // 3
    localparam int unsigned SCP_W = $clog2(SMEM_FIFO_DEPTH + 1) + 1;    // 4

    // ---- narrow stimulus: one control chain, disjoint slices per field -----
    localparam int unsigned F_HDV    = 0;
    localparam int unsigned F_HD1V   = F_HDV    + NW;
    localparam int unsigned F_RDZ    = F_HD1V   + NW;
    localparam int unsigned F_RCH    = F_RDZ    + NW;
    localparam int unsigned F_RCC    = F_RCH    + NW;
    localparam int unsigned F_TSZ    = F_RCC    + NW;
    localparam int unsigned F_TPU    = F_TSZ    + TSZ_W;
    localparam int unsigned F_CSZ    = F_TPU    + TPU_W;
    localparam int unsigned F_CPU    = F_CSZ    + CSZ_W;
    localparam int unsigned F_LSZ    = F_CPU    + CPU_W;
    localparam int unsigned F_LPU    = F_LSZ    + LSZ_W;
    localparam int unsigned F_SSZ    = F_LPU    + LPU_W;
    localparam int unsigned F_SCP    = F_SSZ    + SSZ_W;
    localparam int unsigned F_PAR    = F_SCP    + SCP_W;
    localparam int unsigned F_TCW    = F_PAR    + 2;
    localparam int unsigned F_CCW    = F_TCW    + WARP_W;
    localparam int unsigned F_GDW    = F_CCW    + WARP_W;
    localparam int unsigned F_GXW    = F_GDW    + WARP_W;
    localparam int unsigned F_ERW    = F_GXW    + WARP_W;
    localparam int unsigned F_JNO    = F_ERW    + WARP_W;
    localparam int unsigned F_JNPC   = F_JNO    + 2;
    localparam int unsigned F_JNN    = F_JNPC   + 32;
    localparam int unsigned F_WBRW   = F_JNN    + JN_N_W;
    localparam int unsigned F_WBRD   = F_WBRW   + WARP_W;
    localparam int unsigned F_WBRM   = F_WBRD   + DEST_W;
    localparam int unsigned F_SWBW   = F_WBRM   + LANES;
    localparam int unsigned F_SWBD   = F_SWBW   + WARP_W;
    localparam int unsigned F_MFXW   = F_SWBD   + DEST_W;
    localparam int unsigned F_MFXD   = F_MFXW   + WARP_W;
    localparam int unsigned F_MFXM   = F_MFXD   + DEST_W;
    localparam int unsigned F_SFXW   = F_MFXM   + LANES;
    localparam int unsigned F_SFXD   = F_SFXW   + WARP_W;
    localparam int unsigned F_SFXM   = F_SFXD   + DEST_W;
    localparam int unsigned F_LCHW   = F_SFXM   + LANES;
    localparam int unsigned F_PLW    = F_LCHW   + NW;
    localparam int unsigned F_PLR    = F_PLW    + WARP_W;
    localparam int unsigned CTRL_W   = F_PLR    + DEST_W;          // 380

    logic [CTRL_W-1:0] ctrl_q;

    // The single-bit faces launch in PARALLEL off the chain (the P35/P40
    // idiom): each its own flop with a distinct D-function, never a chain
    // member.
    logic panic_q;
    logic flush_q;
    logic cp_full_q;
    logic sm_quiet_q;
    logic tcomp_v_q;
    logic ccomp_v_q;
    logic gdec_v_q;
    logic gxd_v_q;
    logic eret_v_q;
    logic jn_v_q;
    logic wbr_v_q;
    logic swb_v_q;
    logic mfx_v_q;
    logic sfx_v_q;
    logic lch_v_q;
    logic plw_v_q;
    // §4.9.1's release grant: a parallel launch like every other single-bit
    // face, so the plane clear it drives is freely placeable.
    logic gbar_rel_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q     <= '0;
            panic_q    <= 1'b0;
            flush_q    <= 1'b0;
            cp_full_q  <= 1'b0;
            sm_quiet_q <= 1'b0;
            tcomp_v_q  <= 1'b0;
            ccomp_v_q  <= 1'b0;
            gdec_v_q   <= 1'b0;
            gxd_v_q    <= 1'b0;
            eret_v_q   <= 1'b0;
            jn_v_q     <= 1'b0;
            wbr_v_q    <= 1'b0;
            swb_v_q    <= 1'b0;
            mfx_v_q    <= 1'b0;
            sfx_v_q    <= 1'b0;
            lch_v_q    <= 1'b0;
            plw_v_q    <= 1'b0;
            gbar_rel_q <= 1'b0;
        end else begin
            ctrl_q     <= {ctrl_q[CTRL_W-2:0], din};
            panic_q    <= ctrl_q[1]  ^ din;
            flush_q    <= ctrl_q[3]  ^ din;
            cp_full_q  <= ctrl_q[5]  ^ din;
            sm_quiet_q <= ctrl_q[7]  ^ din;
            tcomp_v_q  <= ctrl_q[9]  ^ din;
            ccomp_v_q  <= ctrl_q[11] ^ din;
            gdec_v_q   <= ctrl_q[13] ^ din;
            gxd_v_q    <= ctrl_q[31] ^ din;
            eret_v_q   <= ctrl_q[15] ^ din;
            jn_v_q     <= ctrl_q[17] ^ din;
            wbr_v_q    <= ctrl_q[19] ^ din;
            swb_v_q    <= ctrl_q[21] ^ din;
            mfx_v_q    <= ctrl_q[23] ^ din;
            sfx_v_q    <= ctrl_q[25] ^ din;
            lch_v_q    <= ctrl_q[27] ^ din;
            plw_v_q    <= ctrl_q[29] ^ din;
            gbar_rel_q <= ctrl_q[33] ^ din;
        end
    end

    // ---- wide stimulus: one chain, disjoint slices per data face -----------
    // Both face entries ride the wide chain in DISJOINT slices (the two-deep
    // head face is two independent stimulus bodies, not one replicated body).
    localparam int unsigned D_HDE  = 0;
    localparam int unsigned D_HD1E = D_HDE  + NW * IB_W;           // 872
    localparam int unsigned D_MASK = D_HD1E + NW * IB_W;           // 1744
    localparam int unsigned D_TMR  = D_MASK + NW * LANES;          // 2000
    localparam int unsigned D_WBR  = D_TMR  + OPERAND_W;
    localparam int unsigned D_SWB  = D_WBR  + OPERAND_W;
    localparam int unsigned D_PLD  = D_SWB  + OPERAND_W;
    // The §8 pending bits riding beside each head entry: the buffer that
    // maintains them is one level out, so they are stimulus here, in disjoint
    // slices for the same reason the two entry bodies are.
    localparam int unsigned D_PD0  = D_PLD  + 32;                  // 4232
    localparam int unsigned D_PD1  = D_PD0  + NW * PD_W;           // 4256
    localparam int unsigned DATA_W = D_PD1  + NW * PD_W;           // 4280

    // The two un-composed fixed-client data faces ride a SECOND chain,
    // seeded from a different control tap: `multiply_unit`'s and
    // `sfu_unit`'s selected faces, two disjoint 1,024-bit slices.
    localparam int unsigned S_MFX   = 0;
    localparam int unsigned S_SFX   = S_MFX + OPERAND_W;
    localparam int unsigned SDATA_W = S_SFX + OPERAND_W;           // 2048

    logic [DATA_W-1:0]  data_q;
    logic [SDATA_W-1:0] sdata_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q  <= '0;
            sdata_q <= '0;
        end else begin
            data_q  <= {data_q[DATA_W-2:0], ctrl_q[CTRL_W-1]};
            sdata_q <= {sdata_q[SDATA_W-2:0], ctrl_q[CTRL_W-3]};
        end
    end

    // ---- the input re-rank: parallel, freely placeable ---------------------
    // dont_merge is LOAD-BEARING (the P25/P35 harness class): rank bit i and
    // chain bit i+1 share the same D-input, so without it the fitter merges
    // the rank back into the chain and the DUT launches from mid-chain flops.
    (* dont_merge *) logic [CTRL_W-1:0]  ctrl_r_q;
    (* dont_merge *) logic [DATA_W-1:0]  data_r_q;
    (* dont_merge *) logic [SDATA_W-1:0] sdata_r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_r_q  <= '0;
            data_r_q  <= '0;
            sdata_r_q <= '0;
        end else begin
            ctrl_r_q  <= ctrl_q;
            data_r_q  <= data_q;
            sdata_r_q <= sdata_q;
        end
    end

    logic [NW-1:0][LANES-1:0] mask_in;
    assign mask_in = data_r_q[D_MASK +: NW * LANES];

    // ---- DUT ---------------------------------------------------------------
    logic [NW-1:0]                  hd_pop;

    // The §2.6 arm face out (the ACT rank's export to `reconv_stack`).
    logic                           ar_valid;
    logic [WARP_W-1:0]              ar_warp;
    logic                           ar_setrpc;
    logic                           ar_hold;
    logic [31:0]                    ar_pc;
    logic [31:0]                    ar_imm;
    logic                           dp_valid_q;
    dispatch_pkg::dispatch_bundle_t dp_bundle_q;
    logic [OPERAND_W-1:0]           dp_op_a_q;
    logic [OPERAND_W-1:0]           dp_op_b_q;
    logic                           tm_req;
    logic [11:0]                    tm_req_row;
    logic                           rdr_valid;
    logic [WARP_W-1:0]              rdr_warp;
    logic [31:0]                    rdr_target;
    logic                           dv_push;
    logic [WARP_W-1:0]              dv_push_warp;
    logic [31:0]                    dv_push_other_pc;
    logic [LANES-1:0]               dv_push_other_mask;
    logic [LANES-1:0]               dv_push_restore_mask;
    logic [NW-1:0]                  bs_clear;
    logic                           wbr_accept;
    logic                           swb_take;
    logic [NFIX-1:0]                fx_take;
    logic [NFIX-1:0]                fx_valid;
    logic                           dv_valid_q;
    logic                           dv_due_q;
    logic                           dv_take;
    logic                           dv_busy_q;
    logic                           cmt_valid_q;
    logic [WARP_W-1:0]              cmt_warp_q;
    logic [DEST_W-1:0]              cmt_dest_q;
    logic [LANES-1:0]               cmt_mask_q;
    logic                           was_frozen_q;
    logic [STALL_REPL-1:0]          wb_stall_q;
    logic                           is_valid_q;
    dispatch_pkg::dispatch_bundle_t is_bundle_q;
    logic [NW-1:0][OC_W-1:0]        diag_q;
    logic                           gbar_all_arrived_q;
    logic                           pf_valid_q;
    logic [WARP_W-1:0]              pf_warp_q;
    logic [3:0]                     pf_cause_q;
    logic [11:0]                    tmrow_q;
    logic                           cps_valid_q;
    logic                           shld_valid_q;
    logic [LC_W-1:0]                shld_deadline_q;
    logic [LC_W-1:0]                logical_cycle_q;
    logic                           deact_valid_q;
    logic [WARP_W-1:0]              deact_warp_q;
    logic [NW-1:0]                  sb_set_oh;
    logic [NW-1:0][DEST_W-1:0]      sb_set_reg_w;
    logic                           set_prev_valid_q;
    logic [WARP_W-1:0]              set_prev_warp_q;
    logic [DEST_W-1:0]              set_prev_reg_q;
    logic [NW-1:0][NUM_REGS-1:0]    pending_q;
    logic [NW-1:0][OS_W-1:0]        outstanding_tensor_q;
    logic [NW-1:0][OS_W-1:0]        outstanding_copy_q;
    logic [NW-1:0][OS_W-1:0]        outstanding_lsu_q;

    issue_cluster #(
        .NUM_WARPS         (NW),
        .GATHER_ENTRIES    (GATHER_ENTRIES),
        .LDST_FIFO_ENTRIES (LDST_FIFO_ENTRIES),
        .SMEM_FIFO_DEPTH   (SMEM_FIFO_DEPTH),
        .TENSOR_FIFO_DEPTH (TENSOR_FIFO_DEPTH),
        .COPY_FIFO_DEPTH   (COPY_FIFO_DEPTH),
        .LC_W              (LC_W),
        .STALL_REPL        (STALL_REPL)
    ) u_cluster (
        .clk                       (clk),
        .rst_n                     (rst_n),
        .hd0_valid_q               (ctrl_r_q[F_HDV  +: NW]),
        .hd0_entry_q               (data_r_q[D_HDE  +: NW*IB_W]),
        .hd1_valid_q               (ctrl_r_q[F_HD1V +: NW]),
        .hd1_entry_q               (data_r_q[D_HD1E +: NW*IB_W]),
        .hd0_pend_q                (data_r_q[D_PD0  +: NW*PD_W]),
        .hd1_pend_q                (data_r_q[D_PD1  +: NW*PD_W]),
        .mask_q                    (mask_in),
        .hd_pop                    (hd_pop),
        .rdz_clear                 (ctrl_r_q[F_RDZ +: NW]),
        .rc_hold                   (ctrl_r_q[F_RCH +: NW]),
        .rc_clear                  (ctrl_r_q[F_RCC +: NW]),
        .ar_valid                  (ar_valid),
        .ar_warp                   (ar_warp),
        .ar_setrpc                 (ar_setrpc),
        .ar_hold                   (ar_hold),
        .ar_pc                     (ar_pc),
        .ar_imm                    (ar_imm),
        .panic_issue_inhibit       (panic_q),
        .fl_flush                  (flush_q),
        .lch_valid                 (lch_v_q),
        .lch_warps                 (ctrl_r_q[F_LCHW +: NW]),
        .gbar_all_arrived_q        (gbar_all_arrived_q),
        .gbar_release              (gbar_rel_q),
        .sm_id                     (8'd0),
        .num_sms                   (8'd1),
        .pl_we                     (plw_v_q),
        .pl_warp                   (ctrl_r_q[F_PLW +: WARP_W]),
        .pl_reg                    (ctrl_r_q[F_PLR +: DEST_W]),
        .pl_data                   (data_r_q[D_PLD +: 32]),
        .ten_size_q                (ctrl_r_q[F_TSZ +: TSZ_W]),
        .ten_pushes_q              (ctrl_r_q[F_TPU +: TPU_W]),
        .cp_size_q                 (ctrl_r_q[F_CSZ +: CSZ_W]),
        .cp_pushes_q               (ctrl_r_q[F_CPU +: CPU_W]),
        .cp_full_q                 (cp_full_q),
        .st_fifo_count_q           (ctrl_r_q[F_LSZ +: LSZ_W]),
        .st_fifo_pushes_q          (ctrl_r_q[F_LPU +: LPU_W]),
        .sm_fifo_size_q            (ctrl_r_q[F_SSZ +: SSZ_W]),
        .sm_completions_q          (ctrl_r_q[F_SCP +: SCP_W]),
        .sm_store_path_quiescent_q (sm_quiet_q),
        .par_conflict              (ctrl_r_q[F_PAR +: 2]),
        .tcomp_valid               (tcomp_v_q),
        .tcomp_warp                (ctrl_r_q[F_TCW +: WARP_W]),
        .ccomp_valid_q             (ccomp_v_q),
        .ccomp_warp_q              (ctrl_r_q[F_CCW +: WARP_W]),
        .gdec_valid                (gdec_v_q),
        .gdec_warp                 (ctrl_r_q[F_GDW +: WARP_W]),
        .gxd_valid_q               (gxd_v_q),
        .gxd_warp_q                (ctrl_r_q[F_GXW +: WARP_W]),
        .eret_valid_q              (eret_v_q),
        .eret_warp_q               (ctrl_r_q[F_ERW +: WARP_W]),
        .dp_valid_q                (dp_valid_q),
        .dp_bundle_q               (dp_bundle_q),
        .dp_op_a_q                 (dp_op_a_q),
        .dp_op_b_q                 (dp_op_b_q),
        .jn_valid                  (jn_v_q),
        .jn_outcome                (dispatch_pkg::alu_join_e'(
                                        ctrl_r_q[F_JNO +: 2])),
        .jn_next_pc                (ctrl_r_q[F_JNPC +: 32]),
        .jn_drain_n                (ctrl_r_q[F_JNN +: JN_N_W]),
        .tm_req                    (tm_req),
        .tm_req_row                (tm_req_row),
        .tm_row                    (data_r_q[D_TMR +: OPERAND_W]),
        .rdr_valid                 (rdr_valid),
        .rdr_warp                  (rdr_warp),
        .rdr_target                (rdr_target),
        .dv_push                   (dv_push),
        .dv_push_warp              (dv_push_warp),
        .dv_push_other_pc          (dv_push_other_pc),
        .dv_push_other_mask        (dv_push_other_mask),
        .dv_push_restore_mask      (dv_push_restore_mask),
        .bs_clear                  (bs_clear),
        .wbr_valid_q               (wbr_v_q),
        .wbr_warp_q                (ctrl_r_q[F_WBRW +: WARP_W]),
        .wbr_dest_q                (ctrl_r_q[F_WBRD +: DEST_W]),
        .wbr_mask_q                (ctrl_r_q[F_WBRM +: LANES]),
        .wbr_data_q                (data_r_q[D_WBR +: OPERAND_W]),
        .swb_valid_q               (swb_v_q),
        .swb_warp_q                (ctrl_r_q[F_SWBW +: WARP_W]),
        .swb_dest_q                (ctrl_r_q[F_SWBD +: DEST_W]),
        .swb_data_q                (data_r_q[D_SWB +: OPERAND_W]),
        .mul_fx_valid              (mfx_v_q),
        .mul_fx_warp               (ctrl_r_q[F_MFXW +: WARP_W]),
        .mul_fx_dest               (ctrl_r_q[F_MFXD +: DEST_W]),
        .mul_fx_mask               (ctrl_r_q[F_MFXM +: LANES]),
        .mul_fx_data               (sdata_r_q[S_MFX +: OPERAND_W]),
        .sfu_fx_valid              (sfx_v_q),
        .sfu_fx_warp               (ctrl_r_q[F_SFXW +: WARP_W]),
        .sfu_fx_dest               (ctrl_r_q[F_SFXD +: DEST_W]),
        .sfu_fx_mask               (ctrl_r_q[F_SFXM +: LANES]),
        .sfu_fx_data               (sdata_r_q[S_SFX +: OPERAND_W]),
        .wbr_accept                (wbr_accept),
        .swb_take                  (swb_take),
        .fx_take                   (fx_take),
        .fx_valid                  (fx_valid),
        .dv_valid_q                (dv_valid_q),
        .dv_due_q                  (dv_due_q),
        .dv_take                   (dv_take),
        .dv_busy_q                 (dv_busy_q),
        .cmt_valid_q               (cmt_valid_q),
        .cmt_warp_q                (cmt_warp_q),
        .cmt_dest_q                (cmt_dest_q),
        .cmt_mask_q                (cmt_mask_q),
        .was_frozen_q              (was_frozen_q),
        .wb_stall_q                (wb_stall_q),
        .is_valid_q                (is_valid_q),
        .is_bundle_q               (is_bundle_q),
        .diag_q                    (diag_q),
        .pf_valid_q                (pf_valid_q),
        .pf_warp_q                 (pf_warp_q),
        .pf_cause_q                (pf_cause_q),
        .tmrow_q                   (tmrow_q),
        .cps_valid_q               (cps_valid_q),
        .shld_valid_q              (shld_valid_q),
        .shld_deadline_q           (shld_deadline_q),
        .logical_cycle_q           (logical_cycle_q),
        .deact_valid_q             (deact_valid_q),
        .deact_warp_q              (deact_warp_q),
        .sb_set_oh                 (sb_set_oh),
        .sb_set_reg_w              (sb_set_reg_w),
        .set_prev_valid_q          (set_prev_valid_q),
        .set_prev_warp_q           (set_prev_warp_q),
        .set_prev_reg_q            (set_prev_reg_q),
        .pending_q                 (pending_q),
        .outstanding_tensor_q      (outstanding_tensor_q),
        .outstanding_copy_q        (outstanding_copy_q),
        .outstanding_lsu_q         (outstanding_lsu_q)
    );

    // ---- output capture rank -----------------------------------------------
    // EVERY output pin, captured DIRECTLY with zero logic levels off it: the
    // dispatch broadcast's capture stands where the six un-composed execution
    // units' accept registers stand (§4.5), the grant/stall wires' where the
    // frozen units' enable gates stand, and the committed planes' where the
    // next scan's own read stands. A reduction tree hung straight on any of
    // them would add XOR levels no real consumer pays (the P32/P33
    // round-history lesson, applied uniformly).
    localparam int unsigned CAP_W = NW                        // hd_pop
                                  + 1 + BUNDLE_W + 2*OPERAND_W  // dispatch
                                  + 1 + 12                    // tm request
                                  + 1 + WARP_W + 32           // redirect
                                  + 1 + WARP_W + 32 + 2*LANES // dv push
                                  + NW                        // bs_clear
                                  + 1 + 1 + NFIX + NFIX       // grants/valids
                                  + 1 + 1 + 1 + 1             // divide face
                                  + 1 + WARP_W + DEST_W + LANES  // cmt
                                  + 1 + STALL_REPL            // frozen/stall
                                  + 1 + BUNDLE_W              // issue face
                                  + NW * OC_W                 // diagnostics
                                  + 1                         // §4.9.1 ready
                                  + 1 + WARP_W + 4            // fault face
                                  + 12 + 1 + 1 + LC_W + LC_W  // sidebands
                                  + 1 + WARP_W                // deactivation
                                  + NW + NW * DEST_W          // sb set face
                                  + 1 + WARP_W + DEST_W       // its delayed set twin
                                  + 1 + WARP_W + 2 + 32 + 32  // §2.6 arm face
                                  + NW * NUM_REGS             // pending plane
                                  + 3 * NW * OS_W;            // counter files
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {hd_pop,
                          dp_valid_q, BUNDLE_W'(dp_bundle_q),
                          dp_op_a_q, dp_op_b_q,
                          tm_req, tm_req_row,
                          rdr_valid, rdr_warp, rdr_target,
                          dv_push, dv_push_warp, dv_push_other_pc,
                          dv_push_other_mask, dv_push_restore_mask,
                          bs_clear,
                          wbr_accept, swb_take, fx_take,
                          fx_valid,
                          dv_valid_q, dv_due_q, dv_take, dv_busy_q,
                          cmt_valid_q, cmt_warp_q, cmt_dest_q, cmt_mask_q,
                          was_frozen_q, wb_stall_q,
                          is_valid_q, BUNDLE_W'(is_bundle_q),
                          diag_q, gbar_all_arrived_q,
                          pf_valid_q, pf_warp_q, pf_cause_q,
                          tmrow_q, cps_valid_q, shld_valid_q, shld_deadline_q,
                          logical_cycle_q,
                          deact_valid_q, deact_warp_q,
                          ar_valid, ar_warp, ar_setrpc, ar_hold,
                          ar_pc, ar_imm,
                          sb_set_oh, sb_set_reg_w,
                          set_prev_valid_q, set_prev_warp_q, set_prev_reg_q,
                          pending_q,
                          outstanding_tensor_q, outstanding_copy_q,
                          outstanding_lsu_q};
        end
    end

    // ---- output fold -------------------------------------------------------
    // 16 parts rather than the leaf probes' 8: the capture rank is ~3 K bits
    // (two 1,024-bit operand vectors dominate), and a 16-way first level keeps
    // each part's XOR tree at the same depth the leaf probes' parts have.
    localparam int unsigned FOLD_PARTS  = 16;
    localparam int unsigned FOLD_PART_W = (CAP_W + FOLD_PARTS - 1)
                                          / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - CAP_W){1'b0}}, out_cap_q};

    logic [FOLD_PARTS-1:0] fold_p_q;
    logic                  fold_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fold_p_q <= '0;
            fold_q   <= 1'b0;
        end else begin
            for (int unsigned k = 0; k < FOLD_PARTS; k++) begin
                fold_p_q[k] <= ^fold_src[k*FOLD_PART_W +: FOLD_PART_W];
            end
            fold_q <= ^fold_p_q;
        end
    end

    assign dout = fold_q;

endmodule
