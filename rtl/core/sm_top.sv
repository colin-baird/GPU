// sm_top — the whole single-SM GPU: `sm_outer_cluster`, the three dispatch shims, `smem_front`,
// `copy_mem_smem_cluster` and `tensor_core_cluster` composed as one node.
//
// Spec: §2.6, §2.7, §4.1-§4.9.1, §5.1-§5.7, §6.2-§6.6, §7.1, §8.
// Sim mirror: the whole of `TimingModel`, at the same stage boundaries.
//
// Ports (timing_discipline.md):
//   lch_*, im_*, pl_*, tl_*, zero_start: REGISTERED forward host faces; in `cl_core` they come
//     from `soc_csr` and `load_bridge` through `soc_top`, standalone from `SmTopHarness`.
//   sm_id, num_sms: §6.4 straps, constant per instance.
//   panic_issue_inhibit, fl_flush in; pf_*, pn_* out: §4.8.1 faces of `soc_csr`'s panic latch.
//   gbar_ready_q, gbar_drained_q out; gbar_release in: REGISTERED §4.9.1 sync-node faces.
//   avl_*: the §5.6.1 Avalon-MM master; `soc_top` attaches it through `mem_port_link`.
//   Status out: the §6.5/§6.6 drain predicates. Observability out: no in-design consumer.
//
// Parameters: each §4.3 cap is passed to both the scheduler and its producer. STALL_REPL is
//   the full per-consumer bank (the default) or 1.
//
// Invariants:
//   1. Every member package agrees on the warp, lane, destination, TMEM-row and streamer
//      geometry (elaboration guards below).
//   2. Each stall-bank consumer reads its replica directly; none re-registers one.
//   3. The freeze reaches `u_tensor`, the copy engine and the TMEMRD return rank; the three
//      shims take it as a dedup gate; `lsu_cluster`, `smem_unit` and `smem_front` take none.
//   4. The TMEMRD return rank is freeze-gated, so grant + 2 (port) + 1 (rank) is EX3.
//   5. A gather entry releases on its granted presentation (`gdec_valid`) or its x0 drop
//      (`gxd_*_q`); both reach the scoreboard.
//   6. `gbar_drained` is the one statement of §6.5's drain predicate minus warp inactivity.
//
// Design note: resources/rtl_units/sm_top.md
module sm_top #(
    // Resident warps and the warp tag (spec §3); the guards below pin every member
    // package to these values.
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W,

    // §4.2's per-warp instruction-buffer depth and §4.1's image size.
    parameter int unsigned IB_DEPTH   = 3,
    parameter int unsigned IMEM_WORDS = 8192,

    // §2.6's `divergence_stack_depth` (a power of two >= 2).
    parameter int unsigned RECONV_DEPTH = 32,

    // The §4.3 gate geometry: each cap equals the depth of the producer it gates, so
    // each value goes to the scheduler and its producer; a producer that takes its
    // depth from its package is pinned by an elaboration guard.
    parameter int unsigned GATHER_ENTRIES    = 4,
    parameter int unsigned LDST_FIFO_ENTRIES = 4,
    parameter int unsigned SMEM_FIFO_DEPTH   = smem_pkg::FIFO_DEPTH,
    parameter int unsigned TENSOR_FIFO_DEPTH = tensor_pkg::TENSOR_FIFO_DEPTH,
    parameter int unsigned COPY_FIFO_DEPTH   = 16,
    parameter int unsigned LC_W              = 16,

    // §5.1's address-generation cadence, shared by the AGU's shared-memory push
    // face and the front end that assembles it.
    parameter int unsigned AGEN_BEAT_LANES = 8,

    // §4.7's writeback-stall replica count, the width of `wb_arbiter`'s flop bank.
    // Default: one replica per freeze-domain consumer — 13 scalar consumers, three
    // WB_SKID_REPL-wide skid slices and the tensor cluster's slice. The only other
    // legal value is 1. Every replica carries the same bit on every cycle.
    parameter int unsigned STALL_REPL =
        13 + 3 * dispatch_pkg::WB_SKID_REPL
           + (tensor_pkg::TENSOR_ARRAY_DIM + 5
              + (2 * tensor_pkg::TENSOR_STAGE_PAIR_SLOTS + 1))
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // =====================================================================
    // Host control plane (`soc_csr` / `load_bridge` in `cl_core`, or a harness)
    // =====================================================================

    // ---- kernel launch in (REGISTERED forward, §6.2 step 4) ---------------
    // One pulse, four consumers: the fetch PC file and residency, the
    // scheduler's residency plane, §2.6's divergence state, and §2.7.1's copy
    // shape file.
    input  logic                                   lch_valid,
    input  logic [31:0]                            lch_pc,
    input  logic [NUM_WARPS-1:0]                   lch_warps,

    // ---- §6.4 SM identity straps in (constant per instance) ---------------
    // `soc_top` ties sm_id to the instance index and num_sms to NUM_SMS; a
    // single-SM composition ties 0 and 1.
    input  logic [7:0]                             sm_id,
    input  logic [7:0]                             num_sms,

    // ---- program load in (REGISTERED forward, §4.1) -----------------------
    // `instr_mem`'s second port, idle during execution. No backpressure.
    input  logic                                   im_we,
    input  logic [$clog2(IMEM_WORDS)-1:0]          im_waddr,
    input  logic [31:0]                            im_wdata,

    // ---- argument preload in (REGISTERED forward, §6.3) -------------------
    // INPUT CONTRACT: machine-idle only, never with `pl_reg == 0`.
    input  logic                                   pl_we,
    input  logic [dispatch_pkg::WARP_W-1:0]        pl_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]        pl_reg,
    input  logic [dispatch_pkg::WORD_W-1:0]        pl_data,

    // ---- SFU table/descriptor load in (§2.3.3/§6.2) -----------------------
    // INPUT CONTRACT: before launch.
    input  logic                                   tl_wen,
    input  logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr,
    input  logic [dispatch_pkg::WORD_W-1:0]        tl_data,

    // ---- TMEM zero sweep in (REGISTERED forward pulse, §6.6) --------------
    // Driven by `soc_csr`'s reset sequence (CTRL.RESET / the launch hook).
    input  logic                                   zero_start,

    // ---- panic control in (§4.8.1, from `soc_csr`) -------------------------
    // CONTRACT: an inhibit without the same-cycle flush lets the held issue
    // present once more (`warp_scheduler`'s header).
    input  logic                                   panic_issue_inhibit,
    input  logic                                   fl_flush,

    // =====================================================================
    // Grid barrier (§4.9.1) — the SM's two faces on the sync node
    // =====================================================================

    // ---- ready out (REGISTERED forward) -----------------------------------
    // §4.9.1's SM-local ready: every resident warp parked on the grid plane AND
    // `gbar_drained`. `all_inactive` is not a term (a parked warp is resident).
    // Monotone until release; its one fall follows `gbar_all_arrived_q`'s low
    // after the scheduler takes the grant.
    output logic                                   gbar_ready_q,

    // ---- drain out (REGISTERED forward) -----------------------------------
    // `gbar_drained` registered on its own: the sync node ANDs it into its
    // retired arm, because `all_inactive` rises before the last store lands.
    output logic                                   gbar_drained_q,

    // ---- release in (REGISTERED forward, one cycle wide) ------------------
    // The sync node's grant: L1 flash invalidate on its edge, plane clear
    // on the scheduler's first `run` cycle (§4.9.1). Standalone,
    // `SmTopHarness` plays `gbar_sync_node` at num_sms == 1.
    input  logic                                   gbar_release,

    // =====================================================================
    // Avalon-MM master (§5.6.1) — the external-memory attach
    // =====================================================================
    output logic                                   avl_read,
    output logic                                   avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]             avl_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0]       avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]         avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]           avl_byteenable,
    input  logic                                   avl_waitrequest,
    input  logic                                   avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]         avl_readdata,

    // =====================================================================
    // Status out (§6.5/§6.6's drain predicates)
    // =====================================================================
    // §6.5's termination is `all_inactive` plus a drained machine. The per-warp
    // planes leave beside the folded bits so a stuck warp is identifiable.
    output logic [NUM_WARPS-1:0]                   active_q,
    output logic                                   all_inactive,
    output logic                                   lsu_idle,
    // §5.6.1's transport half beside `lsu_idle`'s cache half (COMBINATIONAL): no
    // read staged, submitted or unclaimed, no write buffered, no Avalon command.
    // Writes are posted, so this means handed to the port, not landed.
    output logic                                   mem_transport_idle,
    output logic                                   lsu_busy_q,
    output logic                                   smem_store_quiescent_q,
    output logic                                   copy_busy_q,
    output logic                                   tensor_empty,
    output logic                                   tmem_zero_busy_q,
    output logic                                   any_outstanding_tensor,
    output logic                                   any_outstanding_copy,
    output logic                                   any_outstanding_lsu,
    output logic [NUM_WARPS-1:0][dispatch_pkg::NUM_REGS-1:0] pending_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_tensor_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_copy_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_lsu_q,

    // =====================================================================
    // Panic report out (§4.8.1; read by `soc_csr`'s panic latch)
    // =====================================================================
    output logic                                   pf_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           pf_warp_q,
    output logic [3:0]                             pf_cause_q,
    output logic                                   pn_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        pn_warp,
    output logic [31:0]                            pn_pc,
    output logic [3:0]                             pn_cause,

    // =====================================================================
    // Observability out (no consumer in the design)
    // =====================================================================
    // The dispatch face is the architectural trace (one record per executed
    // instruction, with its GPRF read data); the arbiter, redirect and head
    // group is what the standing composition invariants are written over.
    output logic                                   dp_valid_q,
    output dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_a_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_b_q,
    output logic [NUM_WARPS-1:0]                   hd0_valid_q,
    output logic [NUM_WARPS-1:0]                   hd1_valid_q,
    output logic [NUM_WARPS-1:0]                   hd_pop,
    output logic [NUM_WARPS-1:0]                   ib_full_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] diag_q,
    output logic [NUM_WARPS-1:0][dispatch_pkg::LANES-1:0] mask_q,
    output logic                                   rdr_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        rdr_warp,
    output logic [31:0]                            rdr_target,
    output logic                                   rdr_alu_valid,
    output logic                                   rdr_walk_valid,
    output logic [dispatch_pkg::NUM_FIXED-1:0]     fx_valid,
    output logic [dispatch_pkg::NUM_FIXED-1:0]     fx_take,
    output logic                                   dv_valid_q,
    output logic                                   dv_due_q,
    output logic                                   dv_take,
    output logic                                   dv_busy_q,
    output logic                                   gwb_valid_q,
    output logic                                   gwb_accept,
    output logic                                   swb_valid_q,
    output logic                                   swb_take,
    output logic                                   cmt_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        cmt_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        cmt_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         cmt_mask_q,
    // The §4.7 freeze (REGISTERED backward): replica 0 of the bank.
    output logic                                   wb_stall_q,
    // The two TMEMRD arbitration observables (§7.1): `tensor_mem`'s port
    // conflict, which gate-obeying traffic must never see, and the read port's
    // own data valid, which the ALU's face has no pin for.
    output logic                                   obs_tmemrd_stall,
    output logic                                   obs_tmemrd_data_valid_q,
    // The streamer's §5.7 request term, which the scratchpad has no port for;
    // exported so the handshake is interpretable at this boundary.
    output logic                                   obs_strm_req
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int unsigned LANES  = dispatch_pkg::LANES;
    localparam int unsigned WORD_W = dispatch_pkg::WORD_W;
    localparam int unsigned DEST_W = dispatch_pkg::DEST_W;

    // The AGU's shared-memory push record widths, as both `lsu_cluster` and
    // `smem_front` derive them.
    localparam int unsigned BEAT_REC_W = 2 * AGEN_BEAT_LANES * WORD_W;
    localparam int unsigned META_W     = LANES + 1 + 2 + 1 + DEST_W + WARP_W;

    // The four §4.3 occupancy pin widths, one per producer.
    localparam int unsigned TEN_SIZE_W = $clog2(TENSOR_FIFO_DEPTH + 1);
    localparam int unsigned CP_SIZE_W  = $clog2(COPY_FIFO_DEPTH + 1);
    localparam int unsigned ST_SIZE_W  = $clog2(LDST_FIFO_ENTRIES + 1);
    localparam int unsigned SM_SIZE_W  = $clog2(SMEM_FIFO_DEPTH + 1);

    // =========================================================================
    // Elaboration guards — the cross-cluster agreements the wiring assumes
    // =========================================================================
    // Each member reads its geometry from its own package (rtl_coding_standard.md
    // § Packages); this is the first node that sees all five. Each guard covers a
    // connection whose mismatch would truncate silently.
    localparam int BAD_WARP_W =
        ((WARP_W != issue_pkg::WARP_W)
         || (WARP_W != dispatch_pkg::WARP_W)
         || (WARP_W != lsu_pkg::WARP_W)
         || (WARP_W != smem_pkg::WARP_W)
         || (WARP_W != tensor_pkg::TENSOR_WARP_W)) ? 1 : 0;
    localparam int BAD_NUM_WARPS =
        ((NUM_WARPS != issue_pkg::NUM_WARPS)
         || (NUM_WARPS != dispatch_pkg::NUM_WARPS)
         || (NUM_WARPS != lsu_pkg::NUM_WARPS)) ? 1 : 0;
    localparam int BAD_DEST_W = ((DEST_W != smem_pkg::DEST_W)
                                 || (DEST_W != issue_pkg::DEST_W)) ? 1 : 0;
    localparam int BAD_LANES  = ((LANES != smem_pkg::LANES)
                                 || (WORD_W != smem_pkg::WORD_W)) ? 1 : 0;
    // §5.7's queue depth is a package constant inside `smem_unit`; the
    // scheduler's cap must match it.
    localparam int BAD_SMEM_DEPTH =
        (SMEM_FIFO_DEPTH != smem_pkg::FIFO_DEPTH) ? 1 : 0;
    // The TMEMRD row is a whole GPRF row of the ALU's writeback mux (§7.1's
    // TMEM_COLS INT32 accumulators == §2.6's LANES words), and its row index is
    // the ALU's hard-coded 12-bit query field.
    localparam int BAD_TMEM_ROW =
        ((tensor_pkg::TMEM_FULL_ROW_BITS != dispatch_pkg::OPERAND_W)
         || (tensor_pkg::TMEM_ROW_W != 12)) ? 1 : 0;
    // The scratchpad streamer's read port: the tensor cluster and the
    // scratchpad each name the bank-row geometry from their own package.
    localparam int BAD_STRM =
        ((tensor_pkg::SMEM_ADDR_W != smem_pkg::ADDR_W)
         || ((tensor_pkg::SMEM_BANKS * 32) != smem_pkg::BANK_ROW_BITS)) ? 1 : 0;

    generate
    if (BAD_WARP_W != 0) begin : g_warp_w_guard
        sm_top_warp_width_must_agree_across_every_member_package u_static_assert ();
    end
    if (BAD_NUM_WARPS != 0) begin : g_num_warps_guard
        sm_top_resident_warp_count_must_agree_across_every_member_package u_static_assert ();
    end
    if (BAD_DEST_W != 0) begin : g_dest_w_guard
        sm_top_destination_register_width_must_agree_across_members u_static_assert ();
    end
    if (BAD_LANES != 0) begin : g_lanes_guard
        sm_top_lane_geometry_must_agree_across_members u_static_assert ();
    end
    if (BAD_SMEM_DEPTH != 0) begin : g_smem_depth_guard
        sm_top_scratchpad_queue_depth_must_match_the_issue_side_gate u_static_assert ();
    end
    if (BAD_TMEM_ROW != 0) begin : g_tmem_row_guard
        sm_top_tmem_row_must_be_one_gprf_row_at_a_twelve_bit_index u_static_assert ();
    end
    if (BAD_STRM != 0) begin : g_strm_guard
        sm_top_streamer_read_port_geometry_must_agree u_static_assert ();
    end
    endgenerate

    // =========================================================================
    // Internal faces
    // =========================================================================

    // ---- issue-face sidebands (outer -> the two shims that delay them) ------
    logic [tensor_pkg::TMEM_ROW_W-1:0] tmrow_q;
    logic                              cps_valid_q;

    // ---- the LDST operation face (lsu_dispatch -> memory cluster) ----------
    logic                    op_valid_q;
    logic [WARP_W-1:0]       op_warp_q;
    logic [DEST_W-1:0]       op_dest_q;
    logic                    op_is_store_q;
    logic                    op_is_shared_q;
    logic [1:0]              op_size_q;
    logic                    op_signed_q;
    logic [LANES-1:0]        op_mask_q;
    logic [WORD_W-1:0]       op_imm_q;
    logic [LANES*WORD_W-1:0] op_base_q;
    logic [LANES*WORD_W-1:0] op_stdata_q;

    // ---- the shared-memory route (memory cluster <-> smem_front <-> ...) ---
    logic                    s_beat_push_q;
    logic [BEAT_REC_W-1:0]   s_beat_data_q;
    logic                    s_meta_push_q;
    logic [META_W-1:0]       s_meta_data_q;
    logic                    s_entry_free_q;
    logic                    sm_fifo_push;
    smem_pkg::smem_fifo_entry_t sm_fifo_entry;
    logic [SM_SIZE_W-1:0]    sm_fifo_size_q;

    // ---- the tensor dispatch face (tensor_dispatch -> tensor cluster) ------
    logic                    tn_disp_valid_q;
    tensor_pkg::tensor_cmd_t tn_disp_cmd_q;

    // ---- the copy descriptor face (copy_dispatch -> memory cluster) --------
    logic                    cp_acc_valid_q;
    logic [WARP_W-1:0]       cp_acc_warp_q;
    logic [31:0]             cp_acc_g_q;
    logic [31:0]             cp_acc_d_q;
    logic [31:0]             cp_acc_s_q;
    logic [15:0]             cp_acc_l_q;
    logic [11:0]             cp_acc_r_q;
    logic [3:0]              cp_acc_mode_q;

    // ---- the writeback clients (memory cluster -> the §4.7 arbiter) --------
    logic [WARP_W-1:0]       wbr_warp_q;
    logic [DEST_W-1:0]       wbr_dest_q;
    logic [LANES-1:0]        wbr_mask_q;
    logic [LANES*WORD_W-1:0] wbr_data_q;
    logic [WARP_W-1:0]       swb_warp_q;
    logic [DEST_W-1:0]       swb_dest_q;
    logic [LANES*WORD_W-1:0] swb_data_q;

    // ---- the §4.3 occupancy pins (each producer -> the scheduler) ----------
    logic [TEN_SIZE_W-1:0]   ten_size_q;
    logic [TEN_SIZE_W:0]     ten_pushes_q;
    logic [CP_SIZE_W-1:0]    cp_size_q;
    logic [CP_SIZE_W:0]      cp_pushes_q;
    logic                    cp_full_q;
    logic [ST_SIZE_W-1:0]    st_fifo_count_q;
    logic [ST_SIZE_W:0]      st_fifo_pushes_q;
    logic [SM_SIZE_W:0]      sm_completions_q;
    logic                    drain_parity_valid_q;
    logic                    drain_parity_q;
    logic [1:0]              par_conflict;

    // ---- §4.9.1's SM-local all-arrived predicate (the scheduler's) ---------
    logic                    gbar_all_arrived_q;

    // ---- the scoreboard completion edges -----------------------------------
    logic                    tcomp_valid;
    logic [WARP_W-1:0]       tcomp_warp;
    tensor_pkg::tensor_op_e  tcomp_op;
    logic                    ccomp_valid_q;
    logic [WARP_W-1:0]       ccomp_warp_q;
    logic                    gdec_valid;
    logic                    gxd_valid_q;
    logic [WARP_W-1:0]       gxd_warp_q;
    logic                    eret_valid_q;
    logic [WARP_W-1:0]       eret_warp_q;

    // ---- the §4.7 freeze replica bank (invariants 2-3) ---------------------
    // Absolute index map: 0..4 `issue_cluster`, 5..7 `sm_outer_cluster`, 8..12
    // this node's scalar consumers, 13..24 the ALU / multiply / SFU skid slices,
    // 25 upward the tensor cluster's contiguous slice.
    localparam int unsigned WB_STALL_LSU_SHIM    = 8;
    localparam int unsigned WB_STALL_TENSOR_SHIM = 9;
    localparam int unsigned WB_STALL_COPY_SHIM   = 10;
    localparam int unsigned WB_STALL_COPY        = 11;
    localparam int unsigned WB_STALL_TMROW_RET   = 12;
    localparam int unsigned WB_STALL_TENSOR      = 25;

    // The tensor cluster's slice width (guarded by `tensor_core_cluster`'s
    // TC_STALL_REPL check) and the bank width the whole map needs.
    // `tensor_stage`'s share is one replica per tile store plus one for control.
    localparam int unsigned TENSOR_STAGE_STALL_REPL =
        2 * tensor_pkg::TENSOR_STAGE_PAIR_SLOTS + 1;
    localparam int unsigned TENSOR_STALL_REPL =
        tensor_pkg::TENSOR_ARRAY_DIM + 5 + TENSOR_STAGE_STALL_REPL;
    localparam int unsigned STALL_REPL_FULL   = WB_STALL_TENSOR + TENSOR_STALL_REPL;

    // Index selector: the absolute map above, or replica 0 when STALL_REPL == 1.
    function automatic int unsigned stall_idx(input int unsigned idx);
        stall_idx = (STALL_REPL == 1) ? 0 : idx;
    endfunction

    // The two legal shapes: the full per-consumer bank and the single flop.
    localparam int BAD_STALL_REPL =
        (STALL_REPL != 1 && STALL_REPL < STALL_REPL_FULL) ? 1 : 0;
    generate
    if (BAD_STALL_REPL != 0) begin : g_stall_repl_guard
        sm_top_stall_bank_must_be_one_flop_or_cover_the_whole_map u_static_assert ();
    end
    endgenerate

    logic [STALL_REPL-1:0]   wb_stall_repl_q;

    // The tensor cluster's replicas: its slice of the bank, or a fan-out of
    // the single flop.
    logic [TENSOR_STALL_REPL-1:0] tensor_stall_q;
    generate
    if (STALL_REPL == 1) begin : g_tensor_stall_one
        assign tensor_stall_q = {TENSOR_STALL_REPL{wb_stall_repl_q[0]}};
    end else begin : g_tensor_stall_bank
        assign tensor_stall_q = wb_stall_repl_q[WB_STALL_TENSOR +: TENSOR_STALL_REPL];
    end
    endgenerate

    // The single-bit export: replica 0 (every replica carries the same bit).
    assign wb_stall_q = wb_stall_repl_q[0];

    // ---- the TMEMRD side file (§4.6/§7.1) ----------------------------------
    logic                    tm_req;
    logic [11:0]             tm_req_row;
    logic [dispatch_pkg::OPERAND_W-1:0] tm_row_port_q;
    logic [dispatch_pkg::OPERAND_W-1:0] tm_row;

    // The TMEMRD return rank (invariant 4): grant + 2 (port) + 1 (rank) = EX3, so
    // grants one cycle apart each reach their own capture. Freeze-gated because
    // both endpoints freeze on the same bank; a free-running rank would hand a
    // frozen EX3 capture its successor's row.
    always_ff @(posedge clk) begin
        if (!wb_stall_repl_q[stall_idx(WB_STALL_TMROW_RET)]) begin
            tm_row <= tm_row_port_q;
        end
    end

    // ---- the scratchpad streamer read port (§5.7, row 21(a)) ---------------
    logic                    strm_rd_en;
    logic [smem_pkg::ADDR_W-1:0] strm_rd_addr;
    logic [smem_pkg::BANK_ROW_BITS-1:0] strm_rd_data_q;
    logic                    strm_owned_q;
    logic                    strm_acquire;
    logic                    strm_port_busy_q;

    // ---- the unconsumed member outputs (sunk below; declared before use) ----
    logic                           unused_was_frozen_q;
    logic                           unused_is_valid_q;
    dispatch_pkg::dispatch_bundle_t unused_is_bundle_q;
    logic                           unused_shld_valid_q;
    logic [LC_W-1:0]                unused_shld_deadline_q;
    logic [LC_W-1:0]                unused_logical_cycle_q;
    logic                           unused_deact_valid_q;
    logic [WARP_W-1:0]              unused_deact_warp_q;
    logic [NUM_WARPS-1:0]           unused_bs_clear;
    logic [NUM_WARPS-1:0]           unused_sb_set_oh;
    logic [NUM_WARPS-1:0][DEST_W-1:0] unused_sb_set_reg_w;
    logic [NUM_WARPS-1:0]           unused_rdz_clear;
    logic                           unused_fd_valid_q;
    logic [WARP_W-1:0]              unused_fd_warp_q;
    logic [31:0]                    unused_fd_pc_q;
    logic [31:0]                    unused_fd_instr_q;
    logic                           unused_fetch_busy_q;
    logic                           unused_arr_taken;
    logic [31:0]                    unused_arr_next_pc;
    logic                           unused_skip_backpressure;
    logic                           unused_skip_all_full;
    logic [NUM_WARPS-1:0]           unused_rc_hold;
    logic [NUM_WARPS-1:0]           unused_rc_clear;
    logic                           unused_jn_valid;
    logic                           unused_dv_push;
    logic [3:0]                     unused_l1_stall_q;
    logic                           unused_mem_rd_slot_staged;
    logic                           unused_obs_copy_rd_req_valid_q;
    logic [lsu_pkg::MEM_ID_W-1:0]   unused_obs_copy_rd_req_id_q;
    logic                           unused_obs_copy_rd_slot_staged;
    logic                           unused_obs_l1_rd_req_valid_q;
    logic                           unused_obs_copy_resp_valid_q;
    logic [lsu_pkg::MEM_ID_W-1:0]   unused_obs_copy_resp_id_q;
    logic                           unused_obs_copy_resp_pop;
    logic                           unused_obs_eng_cl_en;
    logic                           unused_obs_eng_owned_q;
    logic                           unused_obs_eng_acquire;
    logic                           unused_obs_eng_wr_port_busy_q;
    logic                           unused_sm_fifo_full_q;
    logic                           unused_tensor_full_q;

    // =========================================================================
    // The folds
    // =========================================================================

    // §4.3/§7.1: `tensor_drain`'s three-ahead parity bit decoded into the
    // scheduler's per-slice pair, [1] odd and [0] even; both low when idle.
    assign par_conflict = {drain_parity_valid_q &&  drain_parity_q,
                           drain_parity_valid_q && !drain_parity_q};

    // §5.2.1, timing_discipline.md row 28: the gather file's release is its
    // granted presentation. Its x0 drop releases on `gxd_*_q` instead (invariant 5).
    assign gdec_valid = gwb_valid_q && gwb_accept;

    // §6.5's drain predicates: each per-warp outstanding plane reduced to one bit.
    always_comb begin
        any_outstanding_tensor = 1'b0;
        any_outstanding_copy   = 1'b0;
        any_outstanding_lsu    = 1'b0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (outstanding_tensor_q[w] != '0) any_outstanding_tensor = 1'b1;
            if (outstanding_copy_q[w]   != '0) any_outstanding_copy   = 1'b1;
            if (outstanding_lsu_q[w]    != '0) any_outstanding_lsu    = 1'b1;
        end
    end

    // The tensor orchestrator is quiet when its command queue holds nothing
    // accepted-but-not-completed (§4.6.1's size_q definition).
    assign tensor_empty = (ten_size_q == '0);

    // =========================================================================
    // §4.9.1's SM-local ready reduction
    // =========================================================================
    // `gbar_drained` is §6.5's drain predicate minus warp inactivity, over the same
    // wires the status ports export, so a new drain term lands here and at launch
    // termination by one edit (invariant 6). Not freeze-gated: both operands are
    // committed state, and the re-arm low must keep its one-cycle width.
    logic gbar_drained;
    assign gbar_drained = lsu_idle && !lsu_busy_q && mem_transport_idle
                       && smem_store_quiescent_q
                       && !copy_busy_q
                       && tensor_empty && !tmem_zero_busy_q
                       && !any_outstanding_tensor
                       && !any_outstanding_copy
                       && !any_outstanding_lsu;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gbar_ready_q   <= 1'b0;
            gbar_drained_q <= 1'b0;
        end else begin
            gbar_ready_q   <= gbar_all_arrived_q && gbar_drained;
            gbar_drained_q <= gbar_drained;
        end
    end

    // =========================================================================
    // The SM's outer loop (§2.6, §4.1-§4.7, §8)
    // =========================================================================

    sm_outer_cluster #(
        .NUM_WARPS                 (NUM_WARPS),
        .WARP_W                    (WARP_W),
        .IB_DEPTH                  (IB_DEPTH),
        .IMEM_WORDS                (IMEM_WORDS),
        .RECONV_DEPTH              (RECONV_DEPTH),
        .GATHER_ENTRIES            (GATHER_ENTRIES),
        .LDST_FIFO_ENTRIES         (LDST_FIFO_ENTRIES),
        .SMEM_FIFO_DEPTH           (SMEM_FIFO_DEPTH),
        .TENSOR_FIFO_DEPTH         (TENSOR_FIFO_DEPTH),
        .COPY_FIFO_DEPTH           (COPY_FIFO_DEPTH),
        .LC_W                      (LC_W),
        .STALL_REPL                (STALL_REPL)
    ) u_outer (
        .clk                       (clk),
        .rst_n                     (rst_n),
        .lch_valid                 (lch_valid),
        .lch_pc                    (lch_pc),
        .lch_warps                 (lch_warps),
        .gbar_all_arrived_q        (gbar_all_arrived_q),
        .gbar_release              (gbar_release),
        .sm_id                     (sm_id),
        .num_sms                   (num_sms),
        .im_we                     (im_we),
        .im_waddr                  (im_waddr),
        .im_wdata                  (im_wdata),
        .pl_we                     (pl_we),
        .pl_warp                   (pl_warp),
        .pl_reg                    (pl_reg),
        .pl_data                   (pl_data),
        .tl_wen                    (tl_wen),
        .tl_addr                   (tl_addr),
        .tl_data                   (tl_data),
        .ten_size_q                (ten_size_q),
        .ten_pushes_q              (ten_pushes_q),
        .cp_size_q                 (cp_size_q),
        .cp_pushes_q               (cp_pushes_q),
        .cp_full_q                 (cp_full_q),
        .st_fifo_count_q           (st_fifo_count_q),
        .st_fifo_pushes_q          (st_fifo_pushes_q),
        .sm_fifo_size_q            (sm_fifo_size_q),
        .sm_completions_q          (sm_completions_q),
        .sm_store_path_quiescent_q (smem_store_quiescent_q),
        .par_conflict              (par_conflict),
        .tcomp_valid               (tcomp_valid),
        .tcomp_warp                (tcomp_warp),
        .ccomp_valid_q             (ccomp_valid_q),
        .ccomp_warp_q              (ccomp_warp_q),
        .gdec_valid                (gdec_valid),
        .gdec_warp                 (wbr_warp_q),
        .gxd_valid_q               (gxd_valid_q),
        .gxd_warp_q                (gxd_warp_q),
        .eret_valid_q              (eret_valid_q),
        .eret_warp_q               (eret_warp_q),
        .wbr_valid_q               (gwb_valid_q),
        .wbr_warp_q                (wbr_warp_q),
        .wbr_dest_q                (wbr_dest_q),
        .wbr_mask_q                (wbr_mask_q),
        .wbr_data_q                (wbr_data_q),
        .swb_valid_q               (swb_valid_q),
        .swb_warp_q                (swb_warp_q),
        .swb_dest_q                (swb_dest_q),
        .swb_data_q                (swb_data_q),
        .tm_row                    (tm_row),
        .panic_issue_inhibit       (panic_issue_inhibit),
        .fl_flush                  (fl_flush),
        .dp_valid_q                (dp_valid_q),
        .dp_bundle_q               (dp_bundle_q),
        .dp_op_a_q                 (dp_op_a_q),
        .dp_op_b_q                 (dp_op_b_q),
        .tm_req                    (tm_req),
        .tm_req_row                (tm_req_row),
        .wbr_accept                (gwb_accept),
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
        .was_frozen_q              (unused_was_frozen_q),
        .wb_stall_q                (wb_stall_repl_q),
        .is_valid_q                (unused_is_valid_q),
        .is_bundle_q               (unused_is_bundle_q),
        .diag_q                    (diag_q),
        .pf_valid_q                (pf_valid_q),
        .pf_warp_q                 (pf_warp_q),
        .pf_cause_q                (pf_cause_q),
        .tmrow_q                   (tmrow_q),
        .cps_valid_q               (cps_valid_q),
        .shld_valid_q              (unused_shld_valid_q),
        .shld_deadline_q           (unused_shld_deadline_q),
        .logical_cycle_q           (unused_logical_cycle_q),
        .deact_valid_q             (unused_deact_valid_q),
        .deact_warp_q              (unused_deact_warp_q),
        .bs_clear                  (unused_bs_clear),
        .sb_set_oh                 (unused_sb_set_oh),
        .sb_set_reg_w              (unused_sb_set_reg_w),
        .pending_q                 (pending_q),
        .outstanding_tensor_q      (outstanding_tensor_q),
        .outstanding_copy_q        (outstanding_copy_q),
        .outstanding_lsu_q         (outstanding_lsu_q),
        .hd0_valid_q               (hd0_valid_q),
        .hd1_valid_q               (hd1_valid_q),
        .hd_pop                    (hd_pop),
        .ib_full_q                 (ib_full_q),
        .rdz_clear                 (unused_rdz_clear),
        .fd_valid_q                (unused_fd_valid_q),
        .fd_warp_q                 (unused_fd_warp_q),
        .fd_pc_q                   (unused_fd_pc_q),
        .fd_instr_q                (unused_fd_instr_q),
        .busy_q                    (unused_fetch_busy_q),
        .arr_taken                  (unused_arr_taken),
        .arr_next_pc                (unused_arr_next_pc),
        .skip_backpressure         (unused_skip_backpressure),
        .skip_all_full             (unused_skip_all_full),
        .active_q                  (active_q),
        .all_inactive              (all_inactive),
        .rdr_valid                 (rdr_valid),
        .rdr_warp                  (rdr_warp),
        .rdr_target                (rdr_target),
        .rdr_alu_valid             (rdr_alu_valid),
        .rdr_walk_valid            (rdr_walk_valid),
        .mask_q                    (mask_q),
        .rc_hold                   (unused_rc_hold),
        .rc_clear                  (unused_rc_clear),
        .jn_valid                  (unused_jn_valid),
        .dv_push                   (unused_dv_push),
        .pn_valid                  (pn_valid),
        .pn_warp                   (pn_warp),
        .pn_pc                     (pn_pc),
        .pn_cause                  (pn_cause)
    );

    // =========================================================================
    // The three dispatch shims and smem_front (§4.5's pull model)
    // =========================================================================
    // Each shim self-selects off the broadcast face and takes its stall replica
    // as a once-per-presentation dedup gate, not a freeze.

    lsu_dispatch #(
        .LANES          (LANES),
        .WORD_W         (WORD_W),
        .WARP_W         (WARP_W),
        .DEST_W         (DEST_W)
    ) u_lsu_dispatch (
        .clk            (clk),
        .dp_valid_q     (dp_valid_q),
        .dp_bundle_q    (dp_bundle_q),
        .dp_op_a_q      (dp_op_a_q),
        .dp_op_b_q      (dp_op_b_q),
        .op_valid_q     (op_valid_q),
        .op_warp_q      (op_warp_q),
        .op_dest_q      (op_dest_q),
        .op_is_store_q  (op_is_store_q),
        .op_is_shared_q (op_is_shared_q),
        .op_size_q      (op_size_q),
        .op_signed_q    (op_signed_q),
        .op_mask_q      (op_mask_q),
        .op_imm_q       (op_imm_q),
        .op_base_q      (op_base_q),
        .op_stdata_q    (op_stdata_q),
        .wb_stall_q     (wb_stall_repl_q[stall_idx(WB_STALL_LSU_SHIM)])
    );

    // The shared-memory route's shape adapter: `lsu_cluster`'s beat/meta record
    // pair in, one `smem_fifo_entry_t` out, plus the AGU's pre-walk entry gate.
    // No stall pin: `lsu_dispatch` has already deduplicated its input.
    smem_front #(
        .LANES          (LANES),
        .WORD_W         (WORD_W),
        .BEAT_LANES     (AGEN_BEAT_LANES),
        .WARP_W         (WARP_W),
        .DEST_W         (DEST_W),
        .FIFO_DEPTH     (SMEM_FIFO_DEPTH)
    ) u_smem_front (
        .clk            (clk),
        .rst_n          (rst_n),
        .s_beat_push_q  (s_beat_push_q),
        .s_beat_data_q  (s_beat_data_q),
        .s_meta_push_q  (s_meta_push_q),
        .s_meta_data_q  (s_meta_data_q),
        .s_entry_free_q (s_entry_free_q),
        .fifo_push      (sm_fifo_push),
        .fifo_entry     (sm_fifo_entry),
        .fifo_size_q    (sm_fifo_size_q)
    );

    tensor_dispatch u_tensor_dispatch (
        .clk          (clk),
        .dp_valid_q   (dp_valid_q),
        .dp_bundle_q  (dp_bundle_q),
        .dp_op_a_q    (dp_op_a_q),
        .dp_op_b_q    (dp_op_b_q),
        .tmrow_q      (tmrow_q),
        .disp_valid_q (tn_disp_valid_q),
        .disp_cmd_q   (tn_disp_cmd_q),
        .wb_stall_q   (wb_stall_repl_q[stall_idx(WB_STALL_TENSOR_SHIM)])
    );

    copy_dispatch #(
        .NUM_WARPS   (NUM_WARPS)
    ) u_copy_dispatch (
        .clk         (clk),
        .rst_n       (rst_n),
        .dp_valid_q  (dp_valid_q),
        .dp_bundle_q (dp_bundle_q),
        .dp_op_a_q   (dp_op_a_q),
        .dp_op_b_q   (dp_op_b_q),
        .cps_valid_q (cps_valid_q),
        .lch_valid   (lch_valid),
        .acc_valid_q (cp_acc_valid_q),
        .acc_warp_q  (cp_acc_warp_q),
        .acc_g_q     (cp_acc_g_q),
        .acc_d_q     (cp_acc_d_q),
        .acc_s_q     (cp_acc_s_q),
        .acc_l_q     (cp_acc_l_q),
        .acc_r_q     (cp_acc_r_q),
        .acc_mode_q  (cp_acc_mode_q),
        .wb_stall_q  (wb_stall_repl_q[stall_idx(WB_STALL_COPY_SHIM)])
    );

    // =========================================================================
    // The copy / memory / scratchpad cluster (§2.7, §4.6.2, §5.1-§5.7)
    // =========================================================================
    // The copy engine freezes on `cp_stall`; the LSU has no freeze port and the
    // scratchpad is §4.7-exempt (invariant 3).

    copy_mem_smem_cluster #(
        .COPY_FIFO_DEPTH        (COPY_FIFO_DEPTH),
        .LANES                  (LANES),
        .AGEN_BEAT_LANES        (AGEN_BEAT_LANES),
        .WORD_W                 (WORD_W),
        .FIFO_ENTRIES           (LDST_FIFO_ENTRIES),
        .NUM_WARPS              (NUM_WARPS),
        .WARP_W                 (WARP_W),
        .ENTRIES                (GATHER_ENTRIES),
        .DEST_W                 (DEST_W)
    ) u_mem (
        .clk                    (clk),
        .rst_n                  (rst_n),
        // §4.9.1: the grant edge, not the scheduler's held take.
        .flash_inv              (gbar_release),
        .cp_stall               (wb_stall_repl_q[stall_idx(WB_STALL_COPY)]),
        .cp_acc_valid_q         (cp_acc_valid_q),
        .cp_acc_warp_q          (cp_acc_warp_q),
        .cp_acc_g_q             (cp_acc_g_q),
        .cp_acc_d_q             (cp_acc_d_q),
        .cp_acc_s_q             (cp_acc_s_q),
        .cp_acc_l_q             (cp_acc_l_q),
        .cp_acc_r_q             (cp_acc_r_q),
        .cp_acc_mode_q          (cp_acc_mode_q),
        .cp_fifo_full_q         (cp_full_q),
        .cp_fifo_size_q         (cp_size_q),
        .cp_fifo_pushes_q       (cp_pushes_q),
        .cp_comp_valid_q        (ccomp_valid_q),
        .cp_comp_warp_q         (ccomp_warp_q),
        .cp_busy_q              (copy_busy_q),
        .op_valid_q             (op_valid_q),
        .op_warp_q              (op_warp_q),
        .op_dest_q              (op_dest_q),
        .op_is_store_q          (op_is_store_q),
        .op_is_shared_q         (op_is_shared_q),
        .op_size_q              (op_size_q),
        .op_signed_q            (op_signed_q),
        .op_mask_q              (op_mask_q),
        .op_imm_q               (op_imm_q),
        .op_base_q              (op_base_q),
        .op_stdata_q            (op_stdata_q),
        .lsu_busy_q             (lsu_busy_q),
        .s_beat_push_q          (s_beat_push_q),
        .s_beat_data_q          (s_beat_data_q),
        .s_meta_push_q          (s_meta_push_q),
        .s_meta_data_q          (s_meta_data_q),
        .s_entry_free_q         (s_entry_free_q),
        .avl_read               (avl_read),
        .avl_write              (avl_write),
        .avl_address            (avl_address),
        .avl_burstcount         (avl_burstcount),
        .avl_writedata          (avl_writedata),
        .avl_byteenable         (avl_byteenable),
        .avl_waitrequest        (avl_waitrequest),
        .avl_readdatavalid      (avl_readdatavalid),
        .avl_readdata           (avl_readdata),
        .wbr_valid_q            (gwb_valid_q),
        .wbr_warp_q             (wbr_warp_q),
        .wbr_dest_q             (wbr_dest_q),
        .wbr_mask_q             (wbr_mask_q),
        .wbr_data_q             (wbr_data_q),
        .wbr_accept             (gwb_accept),
        .st_idle                (lsu_idle),
        .st_mem_transport_idle  (mem_transport_idle),
        .st_fifo_count_q        (st_fifo_count_q),
        .st_fifo_pushes_q       (st_fifo_pushes_q),
        .st_l1_stall_q          (unused_l1_stall_q),
        .eret_valid_q           (eret_valid_q),
        .eret_warp_q            (eret_warp_q),
        .gxd_valid_q            (gxd_valid_q),
        .gxd_warp_q             (gxd_warp_q),
        .mem_rd_slot_staged     (unused_mem_rd_slot_staged),
        .obs_copy_rd_req_valid_q(unused_obs_copy_rd_req_valid_q),
        .obs_copy_rd_req_id_q   (unused_obs_copy_rd_req_id_q),
        .obs_copy_rd_slot_staged(unused_obs_copy_rd_slot_staged),
        .obs_l1_rd_req_valid_q  (unused_obs_l1_rd_req_valid_q),
        .obs_copy_resp_valid_q  (unused_obs_copy_resp_valid_q),
        .obs_copy_resp_id_q     (unused_obs_copy_resp_id_q),
        .obs_copy_resp_pop      (unused_obs_copy_resp_pop),
        .obs_eng_cl_en          (unused_obs_eng_cl_en),
        .obs_eng_owned_q        (unused_obs_eng_owned_q),
        .obs_eng_acquire        (unused_obs_eng_acquire),
        .obs_eng_wr_port_busy_q (unused_obs_eng_wr_port_busy_q),
        .sm_fifo_push           (sm_fifo_push),
        .sm_fifo_entry          (sm_fifo_entry),
        .sm_fifo_full_q         (unused_sm_fifo_full_q),
        .sm_fifo_size_q         (sm_fifo_size_q),
        .sm_wb_valid_q          (swb_valid_q),
        .sm_wb_warp_q           (swb_warp_q),
        .sm_wb_dest_q           (swb_dest_q),
        .sm_wb_data_q           (swb_data_q),
        .sm_wb_take             (swb_take),
        .sm_strm_rd_en          (strm_rd_en),
        .sm_strm_rd_addr        (strm_rd_addr),
        .sm_strm_rd_data_q      (strm_rd_data_q),
        .sm_strm_owned_q        (strm_owned_q),
        .sm_strm_acquire        (strm_acquire),
        .sm_strm_port_busy_q    (strm_port_busy_q),
        .sm_completions_q       (sm_completions_q),
        .sm_store_path_quiescent_q(smem_store_quiescent_q)
    );

    // =========================================================================
    // The tensor cluster (§4.6.1, §7.1)
    // =========================================================================
    // `stall` is the tensor cluster's slice of the bank.

    tensor_core_cluster #(
        .CMD_DEPTH            (TENSOR_FIFO_DEPTH),
        .TC_STALL_REPL        (TENSOR_STALL_REPL)
    ) u_tensor (
        .clk                  (clk),
        .rst_n                (rst_n),
        .disp_valid_q         (tn_disp_valid_q),
        .disp_cmd_q           (tn_disp_cmd_q),
        .rd_valid_q           (tm_req),
        .rd_row_q             (tm_req_row),
        .zero_start           (zero_start),
        .smem_rd_data_q       (strm_rd_data_q),
        .smem_port_busy_q     (strm_port_busy_q),
        .full_q               (unused_tensor_full_q),
        .size_q               (ten_size_q),
        .pushes_q             (ten_pushes_q),
        .drain_parity_valid_q (drain_parity_valid_q),
        .drain_parity_q       (drain_parity_q),
        .rd_data_valid_q      (obs_tmemrd_data_valid_q),
        .rd_data_q            (tm_row_port_q),
        .zero_busy_q          (tmem_zero_busy_q),
        .smem_rd_en           (strm_rd_en),
        .smem_rd_addr         (strm_rd_addr),
        .smem_req             (obs_strm_req),
        .smem_owned_q         (strm_owned_q),
        .comp_valid           (tcomp_valid),
        .comp_warp            (tcomp_warp),
        .comp_op              (tcomp_op),
        .smem_acquire         (strm_acquire),
        .rd_stall             (obs_tmemrd_stall),
        .stall                (tensor_stall_q)
    );

    // =========================================================================
    // Unconsumed member outputs — the sinks
    // =========================================================================
    // Member outputs with no consumer in this design (observability for
    // testbenches one level down), sunk so the lint gate stays strict elsewhere.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_outer_sink;
    logic unused_mem_sink;
    logic unused_tensor_sink;
    /* verilator lint_on UNUSEDSIGNAL */

    assign unused_outer_sink =
        ^{unused_was_frozen_q, unused_is_valid_q, unused_is_bundle_q,
          unused_shld_valid_q, unused_shld_deadline_q, unused_logical_cycle_q,
          unused_deact_valid_q, unused_deact_warp_q, unused_bs_clear,
          unused_sb_set_oh, unused_sb_set_reg_w,
          unused_rdz_clear, unused_fd_valid_q, unused_fd_warp_q,
          unused_fd_pc_q, unused_fd_instr_q, unused_fetch_busy_q,
          unused_arr_taken, unused_arr_next_pc, unused_skip_backpressure,
          unused_skip_all_full, unused_rc_hold, unused_rc_clear,
          unused_jn_valid, unused_dv_push};

    assign unused_mem_sink =
        ^{unused_l1_stall_q, unused_mem_rd_slot_staged,
          unused_obs_copy_rd_req_valid_q, unused_obs_copy_rd_req_id_q,
          unused_obs_copy_rd_slot_staged, unused_obs_l1_rd_req_valid_q,
          unused_obs_copy_resp_valid_q, unused_obs_copy_resp_id_q,
          unused_obs_copy_resp_pop, unused_obs_eng_cl_en,
          unused_obs_eng_owned_q, unused_obs_eng_acquire,
          unused_obs_eng_wr_port_busy_q, unused_sm_fifo_full_q};

    // `comp_op` is the retiring tensor op's class: the scoreboard decrements on
    // the warp alone (§4.6.1), and the class exists for the trace collateral.
    // `full_q` restates `size_q == CMD_DEPTH`, which §4.3's gate derives from
    // the occupancy pair instead.
    assign unused_tensor_sink = ^{unused_tensor_full_q, tcomp_op};

endmodule
