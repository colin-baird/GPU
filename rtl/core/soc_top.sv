// soc_top — the multi-SM machine as one hierarchy node: NUM_SMS complete
// `sm_top` instances plus the §4.9.1 grid-barrier sync node. THAT NODE IS THE
// ONLY NON-WIRE LOGIC HERE, and it touches no memory path: it ANDs the per-SM
// ready-or-retired plane and broadcasts a registered release.
//
// THE MEMORY TOPOLOGY IS THE WHOLE DESIGN (spec § Multi-SM). There is no
// inter-SM fabric and no memory interconnect: each SM's §5.6.1 Avalon-MM
// master leaves this node as its own external port plane, statically mapped
// by the platform to its own memory channel group (on the HBM target, one
// crossbar segment of pseudo-channels per SM). Every per-SM property §5.6.1
// states — same-address ordering, in-order read returns, the write-buffer
// screen — holds per port exactly as on a single SM; nothing here merges,
// arbitrates, or reorders. Cross-SM memory semantics are therefore exactly
// what §5.4 grants per EPOCH — an epoch running from launch, or from a
// `GBARRIER` release, to the next release or the launch's end (§6.8).
//
// THE ONE PIECE OF CROSS-SM LOGIC (§4.9.1, §6.8). `gbar_sync_node` joins the
// grid barrier: every SM's `gbar_ready_q` (all resident warps parked on the grid
// plane AND that SM drained) and its retired drop-out (`all_inactive` AND that
// SM's own drain — §4.9.1's DONE, not bare residency) go
// in, and one registered release pulse comes back out to every SM, where it
// clears the arrival plane and flash-invalidates the L1 as one event. Nothing
// about it carries or arbitrates memory traffic; §5.6.1's per-port properties
// are untouched.
//
// THE LOAD FACES ARE BROADCAST. One kernel image, one SFU image, one
// argument set, one launch PC and warp mask serve every SM — per-SM
// differentiation is what the §6.4 sm_id strap exists for — so the im_*,
// tl_*, pl_* and zero_start faces fan out to all instances, and only
// `lch_valid` is per-SM (a host may stagger or subset launches). The status,
// drain, panic, and observability faces are per-SM planes: the §6.5 join is
// the HOST's AND over the planes, not a wire in this node.
//
// WHAT IS DELIBERATELY DROPPED. `sm_top`'s wide trace-grade observability
// (the dispatch bundle and operand faces, the per-warp scoreboard planes)
// stays inside each instance, pins unconnected — the `sm_top_synth` probe
// precedent. What this node re-exports per SM is the harness-consumed set:
// the §6.5 drain predicates, the panic report, and the narrow faces the
// standing composition invariants and the quiet-window check read.
module soc_top #(
    // SM count. Each instance's sm_id strap is its generate index; the
    // elaborated ceiling comes from the 8-bit §6.4 strap width.
    parameter int unsigned NUM_SMS = 2,

    // Pass-through geometry (sm_top's own defaults elsewhere).
    parameter int unsigned NUM_WARPS  = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W     = issue_pkg::WARP_W,
    parameter int unsigned IMEM_WORDS = 2048
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // =====================================================================
    // Host control plane (harness-driven — no CSR block / DMA engine yet)
    // =====================================================================

    // ---- kernel launch in (REGISTERED forward, §6.2 step 4) ---------------
    // Per-SM valid, shared PC and warp mask (header).
    input  logic [NUM_SMS-1:0]                     lch_valid,
    input  logic [31:0]                            lch_pc,
    input  logic [NUM_WARPS-1:0]                   lch_warps,

    // ---- program load in (REGISTERED forward, §4.1; broadcast) ------------
    input  logic                                   im_we,
    input  logic [$clog2(IMEM_WORDS)-1:0]          im_waddr,
    input  logic [31:0]                            im_wdata,

    // ---- argument preload in (REGISTERED forward, §6.3; broadcast) --------
    // INPUT CONTRACT: machine-idle only, never with `pl_reg == 0`.
    input  logic                                   pl_we,
    input  logic [dispatch_pkg::WARP_W-1:0]        pl_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]        pl_reg,
    input  logic [dispatch_pkg::WORD_W-1:0]        pl_data,

    // ---- SFU table/descriptor load in (§2.3.3/§6.2; broadcast) ------------
    // INPUT CONTRACT: before launch.
    input  logic                                   tl_wen,
    input  logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr,
    input  logic [dispatch_pkg::WORD_W-1:0]        tl_data,

    // ---- TMEM zero sweep in (REGISTERED forward pulse, §6.6; broadcast) ---
    input  logic                                   zero_start,

    // ---- panic control in (§4.8.1; PROVISIONAL; broadcast) ----------------
    input  logic                                   panic_issue_inhibit,
    input  logic                                   fl_flush,

    // =====================================================================
    // Per-SM Avalon-MM masters (§5.6.1) — one external port plane per SM
    // =====================================================================
    output logic [NUM_SMS-1:0]                             avl_read,
    output logic [NUM_SMS-1:0]                             avl_write,
    output logic [NUM_SMS-1:0][lsu_pkg::ADDR_W-1:0]        avl_address,
    output logic [NUM_SMS-1:0][lsu_pkg::BURSTCOUNT_W-1:0]  avl_burstcount,
    output logic [NUM_SMS-1:0][lsu_pkg::AVL_DATA_W-1:0]    avl_writedata,
    output logic [NUM_SMS-1:0][lsu_pkg::AVL_BE_W-1:0]      avl_byteenable,
    input  logic [NUM_SMS-1:0]                             avl_waitrequest,
    input  logic [NUM_SMS-1:0]                             avl_readdatavalid,
    input  logic [NUM_SMS-1:0][lsu_pkg::AVL_DATA_W-1:0]    avl_readdata,

    // =====================================================================
    // Per-SM status out (§6.5/§6.6's drain predicates)
    // =====================================================================
    output logic [NUM_SMS-1:0][NUM_WARPS-1:0]      active_q,
    output logic [NUM_SMS-1:0]                     all_inactive,
    output logic [NUM_SMS-1:0]                     lsu_idle,
    output logic [NUM_SMS-1:0]                     mem_transport_idle,
    output logic [NUM_SMS-1:0]                     lsu_busy_q,
    output logic [NUM_SMS-1:0]                     smem_store_quiescent_q,
    output logic [NUM_SMS-1:0]                     copy_busy_q,
    output logic [NUM_SMS-1:0]                     tensor_empty,
    output logic [NUM_SMS-1:0]                     tmem_zero_busy_q,
    output logic [NUM_SMS-1:0]                     any_outstanding_tensor,
    output logic [NUM_SMS-1:0]                     any_outstanding_copy,
    output logic [NUM_SMS-1:0]                     any_outstanding_lsu,

    // =====================================================================
    // Per-SM grid-barrier ready plane out (§4.9.1) — observability
    // =====================================================================
    // The node's own input, re-exported so the harness can watch the join
    // (a machine that hangs at a grid barrier is distinguishable from one
    // that hangs anywhere else by exactly this plane). No consumer in the
    // design reads it back.
    output logic [NUM_SMS-1:0]                     gbar_ready_q,

    // =====================================================================
    // Per-SM panic report out (§4.8.1)
    // =====================================================================
    output logic [NUM_SMS-1:0]                     pf_valid_q,
    output logic [NUM_SMS-1:0][issue_pkg::WARP_W-1:0]      pf_warp_q,
    output logic [NUM_SMS-1:0][3:0]                pf_cause_q,
    output logic [NUM_SMS-1:0]                     pn_valid,
    output logic [NUM_SMS-1:0][dispatch_pkg::WARP_W-1:0]   pn_warp,
    output logic [NUM_SMS-1:0][31:0]               pn_pc,
    output logic [NUM_SMS-1:0][3:0]                pn_cause,

    // =====================================================================
    // Per-SM quiet-window / invariant observables out (header: the
    // harness-consumed subset of sm_top's observability face)
    // =====================================================================
    output logic [NUM_SMS-1:0]                     dp_valid_q,
    output logic [NUM_SMS-1:0]                     cmt_valid_q,
    output logic [NUM_SMS-1:0]                     gwb_valid_q,
    output logic [NUM_SMS-1:0]                     gwb_accept,
    output logic [NUM_SMS-1:0]                     swb_valid_q,
    output logic [NUM_SMS-1:0]                     swb_take,
    output logic [NUM_SMS-1:0][dispatch_pkg::NUM_FIXED-1:0] fx_valid,
    output logic [NUM_SMS-1:0][dispatch_pkg::NUM_FIXED-1:0] fx_take,
    output logic [NUM_SMS-1:0]                     dv_valid_q,
    output logic [NUM_SMS-1:0]                     dv_busy_q,
    output logic [NUM_SMS-1:0]                     dv_take,
    output logic [NUM_SMS-1:0][NUM_WARPS-1:0]      hd_pop,
    output logic [NUM_SMS-1:0]                     rdr_valid,
    output logic [NUM_SMS-1:0]                     rdr_alu_valid,
    output logic [NUM_SMS-1:0]                     rdr_walk_valid,
    output logic [NUM_SMS-1:0]                     wb_stall_q
);

    // The 8-bit §6.4 strap bounds the machine; 0 SMs is no machine at all.
    localparam int BAD_NUM_SMS = ((NUM_SMS < 1) || (NUM_SMS > 255)) ? 1 : 0;
    if (BAD_NUM_SMS != 0) begin : g_num_sms_guard
        $error("soc_top: NUM_SMS must be in [1, 255]");
    end

    // =====================================================================
    // The §4.9.1 grid-barrier sync node
    // =====================================================================
    logic gbar_release;
    // §4.9.1's retired arm is ready-or-DONE, and DONE is §6.5's residency AND
    // drain: `all_inactive` rises at the ECALL's dispatch, several cycles
    // before a retiring SM's last store reaches memory, so the node ANDs each
    // SM's own drain conjunction into it.
    logic [NUM_SMS-1:0] gbar_drained_q;

    gbar_sync_node #(
        .NUM_SMS (NUM_SMS)
    ) u_gbar (
        .clk          (clk),
        .rst_n        (rst_n),
        .sm_ready_q   (gbar_ready_q),
        .sm_inactive  (all_inactive),
        .sm_drained_q (gbar_drained_q),
        .release_q    (gbar_release)
    );

    for (genvar s = 0; s < NUM_SMS; s++) begin : g_sm
        /* verilator lint_off PINCONNECTEMPTY */
        sm_top #(
            .NUM_WARPS  (NUM_WARPS),
            .WARP_W     (WARP_W),
            .IMEM_WORDS (IMEM_WORDS)
        ) u_sm (
            .clk                       (clk),
            .rst_n                     (rst_n),
            .lch_valid                 (lch_valid[s]),
            .lch_pc                    (lch_pc),
            .lch_warps                 (lch_warps),
            .sm_id                     (8'(s)),
            .num_sms                   (8'(NUM_SMS)),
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
            .zero_start                (zero_start),
            .panic_issue_inhibit       (panic_issue_inhibit),
            .fl_flush                  (fl_flush),
            .avl_read                  (avl_read[s]),
            .avl_write                 (avl_write[s]),
            .avl_address               (avl_address[s]),
            .avl_burstcount            (avl_burstcount[s]),
            .avl_writedata             (avl_writedata[s]),
            .avl_byteenable            (avl_byteenable[s]),
            .avl_waitrequest           (avl_waitrequest[s]),
            .avl_readdatavalid         (avl_readdatavalid[s]),
            .avl_readdata              (avl_readdata[s]),
            .active_q                  (active_q[s]),
            .all_inactive              (all_inactive[s]),
            .lsu_idle                  (lsu_idle[s]),
            .mem_transport_idle        (mem_transport_idle[s]),
            .lsu_busy_q                (lsu_busy_q[s]),
            .smem_store_quiescent_q    (smem_store_quiescent_q[s]),
            .copy_busy_q               (copy_busy_q[s]),
            .tensor_empty              (tensor_empty[s]),
            .tmem_zero_busy_q          (tmem_zero_busy_q[s]),
            .any_outstanding_tensor    (any_outstanding_tensor[s]),
            .any_outstanding_copy      (any_outstanding_copy[s]),
            .any_outstanding_lsu       (any_outstanding_lsu[s]),
            .gbar_ready_q              (gbar_ready_q[s]),
            .gbar_drained_q            (gbar_drained_q[s]),
            // Broadcast: one grant, every SM (`gbar_sync_node`'s header).
            .gbar_release              (gbar_release),
            .pending_q                 (),
            .outstanding_tensor_q      (),
            .outstanding_copy_q        (),
            .outstanding_lsu_q         (),
            .pf_valid_q                (pf_valid_q[s]),
            .pf_warp_q                 (pf_warp_q[s]),
            .pf_cause_q                (pf_cause_q[s]),
            .pn_valid                  (pn_valid[s]),
            .pn_warp                   (pn_warp[s]),
            .pn_pc                     (pn_pc[s]),
            .pn_cause                  (pn_cause[s]),
            .dp_valid_q                (dp_valid_q[s]),
            .dp_bundle_q               (),
            .dp_op_a_q                 (),
            .dp_op_b_q                 (),
            .hd0_valid_q               (),
            .hd1_valid_q               (),
            .hd_pop                    (hd_pop[s]),
            .ib_full_q                 (),
            .diag_q                    (),
            .mask_q                    (),
            .rdr_valid                 (rdr_valid[s]),
            .rdr_warp                  (),
            .rdr_target                (),
            .rdr_alu_valid             (rdr_alu_valid[s]),
            .rdr_walk_valid            (rdr_walk_valid[s]),
            .fx_valid                  (fx_valid[s]),
            .fx_take                   (fx_take[s]),
            .dv_valid_q                (dv_valid_q[s]),
            .dv_due_q                  (),
            .dv_take                   (dv_take[s]),
            .dv_busy_q                 (dv_busy_q[s]),
            .gwb_valid_q               (gwb_valid_q[s]),
            .gwb_accept                (gwb_accept[s]),
            .swb_valid_q               (swb_valid_q[s]),
            .swb_take                  (swb_take[s]),
            .cmt_valid_q               (cmt_valid_q[s]),
            .cmt_warp_q                (),
            .cmt_dest_q                (),
            .cmt_mask_q                (),
            .wb_stall_q                (wb_stall_q[s]),
            .obs_tmemrd_stall          (),
            .obs_tmemrd_data_valid_q   (),
            .obs_strm_req              ()
        );
        /* verilator lint_on PINCONNECTEMPTY */
    end

endmodule
