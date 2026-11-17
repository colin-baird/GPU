// soc_top: the multi-SM machine: NUM_SMS sm_top instances, each behind its own port seam
// (mem_port_link, then mem_port_splitter) and its own control-plane ctrl_pipe pair, plus the
// §4.9.1 grid-barrier sync node.
//
// Spec: §6.8 (topology, the pipelined port link, the control-plane link and the drain fold),
// §4.9.1 (grid barrier), §5.4 (per-epoch cross-SM memory semantics), §6.5 (drain predicates),
// §5.6.1 (the per-SM master face).
// Sim: MultiSmMachine (sim/include/gpu_sim/timing/multi_sm_machine.h) with its CtrlPipe ranks,
// over make_soc_memory_port() (sim/include/gpu_sim/timing/mem_port_link.h).
//
// Ports:
//   rst_n                machine reset (soc_csr's soc_rst_n); reaches each SM through its pipe.
//   ctl_rst_n            the pipes' always-on reset, never the reset they carry.
//   lch_*, im_*, pl_*, tl_*, zero_start, panic_issue_inhibit, fl_flush
//                        REGISTERED forward, broadcast except the per-SM lch_valid; each reaches
//                        every SM LINK_STAGES + 1 cycles later.
//   avl_*                per-SM, per-channel §5.6.1 masters out of each SM's splitter.
//   avl_wr_complete      REGISTERED in: one pulse per completed write burst, per channel.
//   status, gbar_ready_q, panic and observability planes
//                        per SM, out of that SM's outbound pipe, LINK_STAGES + 1 cycles late.
//
// Parameters: NUM_SMS in [1, 255] (the 8-bit §6.4 strap; elaboration guard).
//
// Invariants:
//   1. Every wire between an SM and the rest of the machine is flop-to-flop.
//   2. Every SM sees the control plane, and is seen by it, with the same latency.
//   3. No SM's memory traffic meets another's here; the sync node is the only cross-SM logic.
//   4. The drain fold is coherent by depth: CTL_STAGES is LINK_STAGES by definition (§6.8).
//   5. The machine reset rides each SM's inbound pipe word with every face it orders.
//   6. No reset net crosses between dies in the seam.
//
// sm_top's trace-grade faces (dispatch bundle, operands, per-warp scoreboard planes) stay
// unconnected; only the harness-consumed drain, panic and observability set is re-exported.
module soc_top #(
    // SM count. Each instance's sm_id strap is its generate index; the
    // elaborated ceiling comes from the 8-bit §6.4 strap width.
    parameter int unsigned NUM_SMS = 2,

    // External memory channels PER SM (mem_port_splitter's guards apply). CH_SEL_LSB is the
    // channel field's lowest address bit: 29 is the deployment's 512 MB slicing; a simulation
    // build lowers it so ordinary kernels span channels.
    parameter int unsigned NUM_CHANNELS = 4,
    parameter int unsigned CH_SEL_LSB   = 29,
    // The per-SM port link (mem_port_link): register ranks per direction and the far-end FIFO.
    // One value for every SM, so the seam's latency is uniform across the machine.
    parameter int unsigned LINK_STAGES     = 2,
    parameter int unsigned LINK_FIFO_DEPTH = 16,
    parameter int unsigned LINK_STOP_AT    = 10,

    // Pass-through geometry (sm_top's own defaults elsewhere).
    parameter int unsigned NUM_WARPS  = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W     = issue_pkg::WARP_W,
    parameter int unsigned IMEM_WORDS = 8192
) (
    input  logic                                   clk,
    // The machine reset (soc_csr's soc_rst_n on F2). It reaches each SM through that SM's
    // inbound pipe, in order with the loads and launch that follow it.
    input  logic                                   rst_n,
    // The seam pipes' own reset: always-on (the CL's reset), never the
    // signal the pipes carry. A harness ties it to `rst_n`.
    input  logic                                   ctl_rst_n,

    // ---- Host control plane (soc_csr and the load faces in cl_core, or a harness) ----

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

    // ---- panic control in (§4.8.1; broadcast; in cl_core soc_csr ties fl_flush low)
    input  logic                                   panic_issue_inhibit,
    input  logic                                   fl_flush,

    // ---- Per-SM, per-channel Avalon-MM masters (§5.6.1), out of each SM's splitter ----
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            avl_read,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            avl_write,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::ADDR_W-1:0]       avl_address,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::BURSTCOUNT_W-1:0] avl_burstcount,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0]   avl_writedata,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_BE_W-1:0]     avl_byteenable,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            avl_waitrequest,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            avl_readdatavalid,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0]   avl_readdata,

    // Per-channel write-completion in (REGISTERED forward): one pulse per completed write burst.
    // avl_axi3_bridge drives it from BRESP; the harness slave models pulse it at final-beat
    // commit. It is the only cross-channel write-visibility observable; §5.6.1's flush read
    // belongs to the single-port attach and does not apply here.
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            avl_wr_complete,

    // ---- Per-SM status out (§6.5/§6.6's drain predicates) ----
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

    // ---- Per-SM grid-barrier ready plane out (§4.9.1), for observability ----
    // Nothing in this node reads it back; soc_csr's GBAR_CYCLES counter does.
    output logic [NUM_SMS-1:0]                     gbar_ready_q,

    // ---- Per-SM panic report out (§4.8.1) ----
    output logic [NUM_SMS-1:0]                     pf_valid_q,
    output logic [NUM_SMS-1:0][issue_pkg::WARP_W-1:0]      pf_warp_q,
    output logic [NUM_SMS-1:0][3:0]                pf_cause_q,
    output logic [NUM_SMS-1:0]                     pn_valid,
    output logic [NUM_SMS-1:0][dispatch_pkg::WARP_W-1:0]   pn_warp,
    output logic [NUM_SMS-1:0][31:0]               pn_pc,
    output logic [NUM_SMS-1:0][3:0]                pn_cause,

    // ---- Per-SM quiet-window and invariant observables out (the harness-consumed set) ----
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

    // ---- The control-plane seam: one ctrl_pipe pair per SM (§6.8 control-plane link) ----
    // Each direction is a DEPTH = 1 capture rank at the control-plane end (u_ctl_in_far,
    // u_ctl_out_far: the halves a floorplan pins) plus CTL_STAGES free ranks. The pipes ride
    // ctl_rst_n, and ctrl_pipe drives each rank's reset from its own die.
    // The drain fold ANDs each SM's piped idle terms with seam_far_idle_q. CTL_STAGES equals
    // LINK_STAGES so the fold stays coherent with one cycle of margin; §6.8 has the argument.
    localparam int unsigned CTL_STAGES = LINK_STAGES;
    localparam int unsigned IM_AW = $clog2(IMEM_WORDS);

    // The two pipe words, as packed structs so the pack and the unpack are the same
    // declaration and no field can be transposed against another of the same width.
    // rst_n rides the same word as zero_start: soc_csr pulses zero_start on its reset-release
    // cycle, and the pulse survives because both rise together at the SM.
    typedef struct packed {
        logic                                   rst_n;
        logic                                   lch_valid;
        logic [31:0]                            lch_pc;
        logic [NUM_WARPS-1:0]                   lch_warps;
        logic                                   im_we;
        logic [IM_AW-1:0]                       im_waddr;
        logic [31:0]                            im_wdata;
        logic                                   pl_we;
        logic [dispatch_pkg::WARP_W-1:0]        pl_warp;
        logic [dispatch_pkg::DEST_W-1:0]        pl_reg;
        logic [dispatch_pkg::WORD_W-1:0]        pl_data;
        logic                                   tl_wen;
        logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr;
        logic [dispatch_pkg::WORD_W-1:0]        tl_data;
        logic                                   zero_start;
        logic                                   panic_issue_inhibit;
        logic                                   fl_flush;
        logic                                   gbar_release;
    } ctl_in_t;
    typedef struct packed {
        logic [NUM_WARPS-1:0]                   active_q;
        logic                                   all_inactive;
        logic                                   lsu_idle;
        logic                                   mem_transport_idle;
        logic                                   lsu_busy_q;
        logic                                   smem_store_quiescent_q;
        logic                                   copy_busy_q;
        logic                                   tensor_empty;
        logic                                   tmem_zero_busy_q;
        logic                                   any_outstanding_tensor;
        logic                                   any_outstanding_copy;
        logic                                   any_outstanding_lsu;
        logic                                   gbar_ready_q;
        logic                                   gbar_drained_q;
        logic                                   pf_valid_q;
        logic [issue_pkg::WARP_W-1:0]           pf_warp_q;
        logic [3:0]                             pf_cause_q;
        logic                                   pn_valid;
        logic [dispatch_pkg::WARP_W-1:0]        pn_warp;
        logic [31:0]                            pn_pc;
        logic [3:0]                             pn_cause;
        logic                                   dp_valid_q;
        logic                                   cmt_valid_q;
        logic                                   gwb_valid_q;
        logic                                   gwb_accept;
        logic                                   swb_valid_q;
        logic                                   swb_take;
        logic [dispatch_pkg::NUM_FIXED-1:0]     fx_valid;
        logic [dispatch_pkg::NUM_FIXED-1:0]     fx_take;
        logic                                   dv_valid_q;
        logic                                   dv_busy_q;
        logic                                   dv_take;
        logic [NUM_WARPS-1:0]                   hd_pop;
        logic                                   rdr_valid;
        logic                                   rdr_alu_valid;
        logic                                   rdr_walk_valid;
        logic                                   wb_stall_q;
    } ctl_out_t;

    // ---- The §4.9.1 grid-barrier sync node (on the control-plane die) ----
    logic gbar_release;
    // §4.9.1's retired arm is ready-or-DONE, and DONE is §6.5's residency AND drain:
    // all_inactive rises at the ECALL's dispatch, before the SM's last store reaches memory.
    // Both arms also carry the seam term, so no epoch boundary fires while a store still sits
    // in the seam. The AND only removes cycles from a level; it cannot delay the fall of an SM's
    // ready after a release, which is all the node's re-arm handshake needs.
    logic [NUM_SMS-1:0] smp_gbar_ready_q;        // the SM's ready, pipelined
    logic [NUM_SMS-1:0] smp_gbar_drained_q;      // the SM's drain, pipelined
    logic [NUM_SMS-1:0] smp_mem_transport_idle;  // the SM's transport idle, pipelined
    logic [NUM_SMS-1:0] split_idle;
    logic [NUM_SMS-1:0] link_far_idle;
    // The seam's in-flight state on the control-plane die: the link's far end plus the
    // splitter's staging, tickets and posted-write count. Consumers read only the register. It
    // resets with the units it samples (rst_n) and resets to BUSY, as the outbound pipe's ranks
    // do, so the fold reports nothing idle before it has sampled something.
    logic [NUM_SMS-1:0] seam_far_idle;
    logic [NUM_SMS-1:0] seam_far_idle_q;
    assign seam_far_idle = split_idle & link_far_idle;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            seam_far_idle_q <= '0;
        end else begin
            seam_far_idle_q <= seam_far_idle;
        end
    end

    logic [NUM_SMS-1:0] gbar_ready_join;
    logic [NUM_SMS-1:0] gbar_drained_join;
    assign gbar_ready_join   = smp_gbar_ready_q   & seam_far_idle_q;
    assign gbar_drained_join = smp_gbar_drained_q & seam_far_idle_q;

    // The re-exported observability plane is the SM's own ready (the node's
    // input before the fold is the SM-local §4.9.1 predicate, which is what a
    // hang diagnosis wants to see); the fold is what the node joins on.
    assign gbar_ready_q = smp_gbar_ready_q;

    // §6.5's transport term per SM, seam folded in. It covers the command path only: a return
    // beat in the link's near ranks is covered by the SM's own outstanding-read terms, which the
    // DONE join, both barrier arms and the harness's quiet test also read.
    assign mem_transport_idle = smp_mem_transport_idle & seam_far_idle_q;

    gbar_sync_node #(
        .NUM_SMS (NUM_SMS)
    ) u_gbar (
        .clk          (clk),
        .rst_n        (rst_n),
        .sm_ready_q   (gbar_ready_join),
        .sm_inactive  (all_inactive),
        .sm_drained_q (gbar_drained_join),
        .release_q    (gbar_release)
    );

    for (genvar s = 0; s < NUM_SMS; s++) begin : g_sm
        // ---- Inbound control pipe: the control plane's faces to this SM ----
        // The broadcast faces are replicated per SM on purpose: each chain must reach its own
        // SM's die, and a shared chain would fan one rank out across every boundary at once.
        // The copies survive because the CL synthesis keeps equivalent registers
        // (synth_cl_gpu_soc.tcl, -keep_equivalent_registers); the local Vivado flow may merge them.
        ctl_in_t ctl_in_d;
        ctl_in_t ctl_in_far_q;
        ctl_in_t ctl_in_q;
        always_comb begin
            ctl_in_d.rst_n               = rst_n;
            ctl_in_d.lch_valid           = lch_valid[s];
            ctl_in_d.lch_pc              = lch_pc;
            ctl_in_d.lch_warps           = lch_warps;
            ctl_in_d.im_we               = im_we;
            ctl_in_d.im_waddr            = im_waddr;
            ctl_in_d.im_wdata            = im_wdata;
            ctl_in_d.pl_we               = pl_we;
            ctl_in_d.pl_warp             = pl_warp;
            ctl_in_d.pl_reg              = pl_reg;
            ctl_in_d.pl_data             = pl_data;
            ctl_in_d.tl_wen              = tl_wen;
            ctl_in_d.tl_addr             = tl_addr;
            ctl_in_d.tl_data             = tl_data;
            ctl_in_d.zero_start          = zero_start;
            ctl_in_d.panic_issue_inhibit = panic_issue_inhibit;
            ctl_in_d.fl_flush            = fl_flush;
            ctl_in_d.gbar_release        = gbar_release;
        end

        ctrl_pipe #(.WIDTH ($bits(ctl_in_d)), .DEPTH (1)) u_ctl_in_far (
            .clk (clk), .rst_n (ctl_rst_n), .d (ctl_in_d), .q (ctl_in_far_q));
        ctrl_pipe #(.WIDTH ($bits(ctl_in_d)), .DEPTH (CTL_STAGES)) u_ctl_in (
            .clk (clk), .rst_n (ctl_rst_n), .d (ctl_in_far_q), .q (ctl_in_q));

        // The SM's reset as it arrives on the SM's die: the SM's own, and the
        // memory link's near ranks' (no reset net crosses to reach them).
        logic sm_rst_n;
        assign sm_rst_n = ctl_in_q.rst_n;

        // ---- The SM, on its pipelined reset ----
        // The SM's single §5.6.1 master face, upstream of its seam.
        logic                            sm_avl_read;
        logic                            sm_avl_write;
        logic [lsu_pkg::ADDR_W-1:0]      sm_avl_address;
        logic [lsu_pkg::BURSTCOUNT_W-1:0] sm_avl_burstcount;
        logic [lsu_pkg::AVL_DATA_W-1:0]  sm_avl_writedata;
        logic [lsu_pkg::AVL_BE_W-1:0]    sm_avl_byteenable;
        logic                            sm_avl_waitrequest;
        logic                            sm_avl_readdatavalid;
        logic [lsu_pkg::AVL_DATA_W-1:0]  sm_avl_readdata;

        // The SM's status and observability planes, before the outbound pipe.
        ctl_out_t ctl_out_d;

        /* verilator lint_off PINCONNECTEMPTY */
        sm_top #(
            .NUM_WARPS  (NUM_WARPS),
            .WARP_W     (WARP_W),
            .IMEM_WORDS (IMEM_WORDS)
        ) u_sm (
            .clk                       (clk),
            .rst_n                     (sm_rst_n),
            .lch_valid                 (ctl_in_q.lch_valid),
            .lch_pc                    (ctl_in_q.lch_pc),
            .lch_warps                 (ctl_in_q.lch_warps),
            .sm_id                     (8'(s)),
            .num_sms                   (8'(NUM_SMS)),
            .im_we                     (ctl_in_q.im_we),
            .im_waddr                  (ctl_in_q.im_waddr),
            .im_wdata                  (ctl_in_q.im_wdata),
            .pl_we                     (ctl_in_q.pl_we),
            .pl_warp                   (ctl_in_q.pl_warp),
            .pl_reg                    (ctl_in_q.pl_reg),
            .pl_data                   (ctl_in_q.pl_data),
            .tl_wen                    (ctl_in_q.tl_wen),
            .tl_addr                   (ctl_in_q.tl_addr),
            .tl_data                   (ctl_in_q.tl_data),
            .zero_start                (ctl_in_q.zero_start),
            .panic_issue_inhibit       (ctl_in_q.panic_issue_inhibit),
            .fl_flush                  (ctl_in_q.fl_flush),
            .avl_read                  (sm_avl_read),
            .avl_write                 (sm_avl_write),
            .avl_address               (sm_avl_address),
            .avl_burstcount            (sm_avl_burstcount),
            .avl_writedata             (sm_avl_writedata),
            .avl_byteenable            (sm_avl_byteenable),
            .avl_waitrequest           (sm_avl_waitrequest),
            .avl_readdatavalid         (sm_avl_readdatavalid),
            .avl_readdata              (sm_avl_readdata),
            .active_q                  (ctl_out_d.active_q),
            .all_inactive              (ctl_out_d.all_inactive),
            .lsu_idle                  (ctl_out_d.lsu_idle),
            .mem_transport_idle        (ctl_out_d.mem_transport_idle),
            .lsu_busy_q                (ctl_out_d.lsu_busy_q),
            .smem_store_quiescent_q    (ctl_out_d.smem_store_quiescent_q),
            .copy_busy_q               (ctl_out_d.copy_busy_q),
            .tensor_empty              (ctl_out_d.tensor_empty),
            .tmem_zero_busy_q          (ctl_out_d.tmem_zero_busy_q),
            .any_outstanding_tensor    (ctl_out_d.any_outstanding_tensor),
            .any_outstanding_copy      (ctl_out_d.any_outstanding_copy),
            .any_outstanding_lsu       (ctl_out_d.any_outstanding_lsu),
            .gbar_ready_q              (ctl_out_d.gbar_ready_q),
            .gbar_drained_q            (ctl_out_d.gbar_drained_q),
            // The node's grant, this SM's copy through its inbound pipe.
            .gbar_release              (ctl_in_q.gbar_release),
            .pending_q                 (),
            .outstanding_tensor_q      (),
            .outstanding_copy_q        (),
            .outstanding_lsu_q         (),
            .pf_valid_q                (ctl_out_d.pf_valid_q),
            .pf_warp_q                 (ctl_out_d.pf_warp_q),
            .pf_cause_q                (ctl_out_d.pf_cause_q),
            .pn_valid                  (ctl_out_d.pn_valid),
            .pn_warp                   (ctl_out_d.pn_warp),
            .pn_pc                     (ctl_out_d.pn_pc),
            .pn_cause                  (ctl_out_d.pn_cause),
            .dp_valid_q                (ctl_out_d.dp_valid_q),
            .dp_bundle_q               (),
            .dp_op_a_q                 (),
            .dp_op_b_q                 (),
            .hd0_valid_q               (),
            .hd1_valid_q               (),
            .hd_pop                    (ctl_out_d.hd_pop),
            .ib_full_q                 (),
            .diag_q                    (),
            .mask_q                    (),
            .rdr_valid                 (ctl_out_d.rdr_valid),
            .rdr_warp                  (),
            .rdr_target                (),
            .rdr_alu_valid             (ctl_out_d.rdr_alu_valid),
            .rdr_walk_valid            (ctl_out_d.rdr_walk_valid),
            .fx_valid                  (ctl_out_d.fx_valid),
            .fx_take                   (ctl_out_d.fx_take),
            .dv_valid_q                (ctl_out_d.dv_valid_q),
            .dv_due_q                  (),
            .dv_take                   (ctl_out_d.dv_take),
            .dv_busy_q                 (ctl_out_d.dv_busy_q),
            .gwb_valid_q               (ctl_out_d.gwb_valid_q),
            .gwb_accept                (ctl_out_d.gwb_accept),
            .swb_valid_q               (ctl_out_d.swb_valid_q),
            .swb_take                  (ctl_out_d.swb_take),
            .cmt_valid_q               (ctl_out_d.cmt_valid_q),
            .cmt_warp_q                (),
            .cmt_dest_q                (),
            .cmt_mask_q                (),
            .wb_stall_q                (ctl_out_d.wb_stall_q),
            .obs_tmemrd_stall          (),
            .obs_tmemrd_data_valid_q   (),
            .obs_strm_req              ()
        );
        /* verilator lint_on PINCONNECTEMPTY */

        // ---- Outbound status pipe: this SM's planes to the control plane ----
        ctl_out_t ctl_out_q;
        ctl_out_t ctl_out_far_q;

        ctrl_pipe #(.WIDTH ($bits(ctl_out_d)), .DEPTH (CTL_STAGES)) u_ctl_out (
            .clk (clk), .rst_n (ctl_rst_n), .d (ctl_out_d), .q (ctl_out_q));
        ctrl_pipe #(.WIDTH ($bits(ctl_out_d)), .DEPTH (1)) u_ctl_out_far (
            .clk (clk), .rst_n (ctl_rst_n), .d (ctl_out_q), .q (ctl_out_far_q));

        always_comb begin
            active_q[s]               = ctl_out_far_q.active_q;
            all_inactive[s]           = ctl_out_far_q.all_inactive;
            lsu_idle[s]               = ctl_out_far_q.lsu_idle;
            smp_mem_transport_idle[s] = ctl_out_far_q.mem_transport_idle;
            lsu_busy_q[s]             = ctl_out_far_q.lsu_busy_q;
            smem_store_quiescent_q[s] = ctl_out_far_q.smem_store_quiescent_q;
            copy_busy_q[s]            = ctl_out_far_q.copy_busy_q;
            tensor_empty[s]           = ctl_out_far_q.tensor_empty;
            tmem_zero_busy_q[s]       = ctl_out_far_q.tmem_zero_busy_q;
            any_outstanding_tensor[s] = ctl_out_far_q.any_outstanding_tensor;
            any_outstanding_copy[s]   = ctl_out_far_q.any_outstanding_copy;
            any_outstanding_lsu[s]    = ctl_out_far_q.any_outstanding_lsu;
            smp_gbar_ready_q[s]       = ctl_out_far_q.gbar_ready_q;
            smp_gbar_drained_q[s]     = ctl_out_far_q.gbar_drained_q;
            pf_valid_q[s]             = ctl_out_far_q.pf_valid_q;
            pf_warp_q[s]              = ctl_out_far_q.pf_warp_q;
            pf_cause_q[s]             = ctl_out_far_q.pf_cause_q;
            pn_valid[s]               = ctl_out_far_q.pn_valid;
            pn_warp[s]                = ctl_out_far_q.pn_warp;
            pn_pc[s]                  = ctl_out_far_q.pn_pc;
            pn_cause[s]               = ctl_out_far_q.pn_cause;
            dp_valid_q[s]             = ctl_out_far_q.dp_valid_q;
            cmt_valid_q[s]            = ctl_out_far_q.cmt_valid_q;
            gwb_valid_q[s]            = ctl_out_far_q.gwb_valid_q;
            gwb_accept[s]             = ctl_out_far_q.gwb_accept;
            swb_valid_q[s]            = ctl_out_far_q.swb_valid_q;
            swb_take[s]               = ctl_out_far_q.swb_take;
            fx_valid[s]               = ctl_out_far_q.fx_valid;
            fx_take[s]                = ctl_out_far_q.fx_take;
            dv_valid_q[s]             = ctl_out_far_q.dv_valid_q;
            dv_busy_q[s]              = ctl_out_far_q.dv_busy_q;
            dv_take[s]                = ctl_out_far_q.dv_take;
            hd_pop[s]                 = ctl_out_far_q.hd_pop;
            rdr_valid[s]              = ctl_out_far_q.rdr_valid;
            rdr_alu_valid[s]          = ctl_out_far_q.rdr_alu_valid;
            rdr_walk_valid[s]         = ctl_out_far_q.rdr_walk_valid;
            wb_stall_q[s]             = ctl_out_far_q.wb_stall_q;
        end

        // ---- The port seam: mem_port_link, then mem_port_splitter ----
        // The link's near ranks reset from sm_rst_n, its far end and the splitter from rst_n,
        // so no reset net crosses a die. The halves move CTL_STAGES + 1 cycles apart, which is
        // safe because soc_csr's quiesce waits for this SM's mem_transport_idle (§6.8).
        logic                            lk_avl_read;
        logic                            lk_avl_write;
        logic [lsu_pkg::ADDR_W-1:0]      lk_avl_address;
        logic [lsu_pkg::BURSTCOUNT_W-1:0] lk_avl_burstcount;
        logic [lsu_pkg::AVL_DATA_W-1:0]  lk_avl_writedata;
        logic [lsu_pkg::AVL_BE_W-1:0]    lk_avl_byteenable;
        logic                            lk_avl_waitrequest;
        logic                            lk_avl_readdatavalid;
        logic [lsu_pkg::AVL_DATA_W-1:0]  lk_avl_readdata;

        /* verilator lint_off PINCONNECTEMPTY */
        mem_port_link #(
            .STAGES     (LINK_STAGES),
            .FIFO_DEPTH (LINK_FIFO_DEPTH),
            .STOP_AT    (LINK_STOP_AT)
        ) u_link (
            .clk              (clk),
            .rst_n            (rst_n),
            .near_rst_n       (sm_rst_n),
            .up_read          (sm_avl_read),
            .up_write         (sm_avl_write),
            .up_address       (sm_avl_address),
            .up_burstcount    (sm_avl_burstcount),
            .up_writedata     (sm_avl_writedata),
            .up_byteenable    (sm_avl_byteenable),
            .up_waitrequest   (sm_avl_waitrequest),
            .up_readdatavalid (sm_avl_readdatavalid),
            .up_readdata      (sm_avl_readdata),
            .dn_read          (lk_avl_read),
            .dn_write         (lk_avl_write),
            .dn_address       (lk_avl_address),
            .dn_burstcount    (lk_avl_burstcount),
            .dn_writedata     (lk_avl_writedata),
            .dn_byteenable    (lk_avl_byteenable),
            .dn_waitrequest   (lk_avl_waitrequest),
            .dn_readdatavalid (lk_avl_readdatavalid),
            .dn_readdata      (lk_avl_readdata),
            // The whole-link idle spans both dies; the fold uses far_idle.
            .idle             (),
            .far_idle         (link_far_idle[s])
        );
        /* verilator lint_on PINCONNECTEMPTY */

        mem_port_splitter #(
            .NUM_CHANNELS (NUM_CHANNELS),
            .CH_SEL_LSB   (CH_SEL_LSB)
        ) u_split (
            .clk               (clk),
            .rst_n             (rst_n),
            .up_read           (lk_avl_read),
            .up_write          (lk_avl_write),
            .up_address        (lk_avl_address),
            .up_burstcount     (lk_avl_burstcount),
            .up_writedata      (lk_avl_writedata),
            .up_byteenable     (lk_avl_byteenable),
            .up_waitrequest    (lk_avl_waitrequest),
            .up_readdatavalid  (lk_avl_readdatavalid),
            .up_readdata       (lk_avl_readdata),
            .ch_read           (avl_read[s]),
            .ch_write          (avl_write[s]),
            .ch_address        (avl_address[s]),
            .ch_burstcount     (avl_burstcount[s]),
            .ch_writedata      (avl_writedata[s]),
            .ch_byteenable     (avl_byteenable[s]),
            .ch_waitrequest    (avl_waitrequest[s]),
            .ch_readdatavalid  (avl_readdatavalid[s]),
            .ch_readdata       (avl_readdata[s]),
            .ch_wr_complete    (avl_wr_complete[s]),
            .idle              (split_idle[s])
        );
    end

endmodule
