// soc_top — the multi-SM machine as one hierarchy node: NUM_SMS complete
// `sm_top` instances, each behind its own port seam (memory link + splitter)
// and its own control-plane pipe pair, plus the §4.9.1 grid-barrier sync
// node. The node is the only cross-SM logic, and it touches no memory path:
// it ANDs the per-SM ready-or-retired plane and broadcasts a registered
// release. Everything else here is per-SM transport.
//
// EVERY WIRE BETWEEN AN SM AND THE REST OF THE MACHINE IS FLOP-TO-FLOP. On
// the multi-die deployment part the SMs sit on different dies from the
// control plane and the memory attach, and the only die crossings that
// close timing are register to register with no logic on the wire. So each
// SM's memory port goes through `mem_port_link` (register ranks both ways, a
// registered stop) and each SM's control faces -- launch, loads, preload,
// flush, inhibit, its reset, the barrier grant inbound; every status and
// observability plane outbound -- go through a `ctrl_pipe` pair. The latency
// is LINK_STAGES + 1 cycles each way for every SM: no SM's timing depends on
// where it is placed.
//
// THE MEMORY TOPOLOGY IS THE WHOLE DESIGN (spec § Multi-SM). There is no
// inter-SM fabric and no memory interconnect: each SM's §5.6.1 Avalon-MM
// master leaves this node through its OWN `mem_port_link` and
// `mem_port_splitter` as NUM_CHANNELS external port planes, statically
// mapped by the platform to that SM's memory channel group (on the HBM target, one crossbar segment of pseudo-channels
// per SM). Nothing here merges or arbitrates BETWEEN SMs: no SM's traffic ever
// meets another's inside this node. Every per-SM property §5.6.1 states —
// same-address ordering, in-order read returns, the write-buffer screen —
// holds at each SM's upstream seam exactly as on a single SM, because the
// splitter restores read-issue order before the SM sees a beat and keeps
// same-line traffic on one channel (its I1/I2). Cross-SM memory semantics are
// therefore exactly what §5.4 grants per EPOCH — an epoch running from launch,
// or from a `GBARRIER` release, to the next release or the launch's end
// (§6.8).
//
// THE SEAM IS IN THE DRAIN. The memory link's far end and the splitter hold
// in-flight state their SM cannot observe (a command in the far capture or
// the FIFO, staged commands, queued return beats, posted writes that have
// not yet completed), so their idle terms are ANDed into that SM's exported
// `mem_transport_idle` and into BOTH arms of the §4.9.1 join this node
// drives — the drained arm and the ready arm. Return beats still in the
// link's near ranks are NOT in those terms: every consumer of the fold (the
// CSR's quiet predicate, both barrier arms, the harness's quiet test) also
// carries the SM's own outstanding-read terms, which stay busy until the
// beat has landed — `mem_transport_idle` alone is the command path's term,
// not a whole-seam quiet. The fold happens here because
// `sm_top` is unmodified: it reports its own transport, and this seam reports
// the transport below it. The seam's terms are registered once before the
// AND, so every input of the fold is a flop; with the SM's terms arriving
// through a pipe, the fold is made coherent by depth: the outbound pipe is
// exactly as deep as the link's forward travel, and the one cycle that
// depth leaves spare is what the register spends (the argument at the fold
// below).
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

    // External memory channels PER SM (`mem_port_splitter`'s own defaults and
    // elaboration guards apply). NUM_CHANNELS = 1 is the degenerate
    // single-channel machine. CH_SEL_LSB names the address bit the channel
    // field starts at — 29 is the deployment target's 512 MB slicing; a
    // simulation build lowers it so ordinary kernels span channels.
    parameter int unsigned NUM_CHANNELS = 4,
    parameter int unsigned CH_SEL_LSB   = 29,
    // The per-SM port link (mem_port_link): register ranks per direction
    // between each SM and its splitter, and the far-end FIFO that absorbs
    // the round trip. One value for every SM -- the seam's latency is
    // uniform across the machine by construction.
    parameter int unsigned LINK_STAGES     = 2,
    parameter int unsigned LINK_FIFO_DEPTH = 16,
    parameter int unsigned LINK_STOP_AT    = 10,

    // Pass-through geometry (sm_top's own defaults elsewhere).
    parameter int unsigned NUM_WARPS  = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W     = issue_pkg::WARP_W,
    parameter int unsigned IMEM_WORDS = 8192
) (
    input  logic                                   clk,
    // The machine's reset (the CSR's quiesce-gated `soc_rst_n` on the F2
    // target). It reaches each SM through that SM's inbound control pipe,
    // delayed like every other control input, so reset release and the
    // loads and launch that follow it keep their order at every SM.
    input  logic                                   rst_n,
    // The seam pipes' own reset: always-on (the CL's reset), never the
    // signal the pipes carry. A harness ties it to `rst_n`.
    input  logic                                   ctl_rst_n,

    // =====================================================================
    // Host control plane (the CSR and load faces in `cl_core`, or a harness)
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
    // Per-SM, per-channel Avalon-MM masters (§5.6.1) — NUM_CHANNELS external
    // port planes per SM, downstream of that SM's `mem_port_splitter`
    // =====================================================================
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            avl_read,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            avl_write,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::ADDR_W-1:0]       avl_address,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::BURSTCOUNT_W-1:0] avl_burstcount,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0]   avl_writedata,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_BE_W-1:0]     avl_byteenable,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            avl_waitrequest,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            avl_readdatavalid,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0]   avl_readdata,

    // Per-channel write-completion sideband in (REGISTERED forward): one pulse
    // per completed write burst on that channel. The seam an Avalon→AXI3
    // adapter drives from BRESP; locally the harness slave models pulse it at
    // final-beat commit. It is the whole of the cross-channel write-visibility
    // observable (§5.6.1's flush-read paragraph is the SINGLE-port f2h
    // attach's mechanism and does not apply here).
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            avl_wr_complete,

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
    // that hangs anywhere else by exactly this plane). No consumer inside
    // this node reads it back (the CSR's GBAR_CYCLES counter does).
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
    // The control-plane seam: one pipe pair per SM
    // =====================================================================
    // Every signal between the control plane (the CSR, the load faces, the
    // grid-barrier sync node -- all on the memory die of the deployment part)
    // and an SM crosses through a register chain in each direction, so that
    // every crossing wire is driven by a flop and consumed by a flop. Each
    // direction is a DEPTH = 1 capture rank at the control-plane end
    // (`u_ctl_in_far` / `u_ctl_out_far`, the halves a floorplan pins) plus
    // LINK_STAGES free ranks -- LINK_STAGES + 1 cycles each way, the same
    // for every SM, so no SM's launch, load, reset or status timing depends
    // on where it is placed. The pipes ride `ctl_rst_n`, never the reset
    // they carry, and each rank's reset pin is driven by the pipe's own
    // reset ladder on its die (`ctrl_pipe`'s in-band reset), so the only
    // nets that cross a boundary in this seam are the ranks' data wires.
    //
    // THE DRAIN FOLD IS EVALUATED AT THE CONTROL-PLANE END, COHERENTLY. The
    // seam's own in-flight terms (the memory link's far end and the splitter,
    // both on that die) are registered once per SM (`seam_far_idle_q`), and
    // that flop is ANDed with the SM's pipelined idle terms — so every
    // consumer of the fold (the CSR's settle counter and its quiesce gate,
    // the sync node's two join arms) reads the seam through a register, never
    // through the splitter's ticket and counter reductions. The fold is
    // coherent because the two terms can never both read idle while a
    // command is anywhere between the SM's transport and the seam's
    // registered state. Count it for a write's final beat accepted at the
    // SM's port face in cycle t — the case that binds: a read keeps the SM's
    // own idle low until its last response beat lands, long after the seam
    // has seen it (`lsu_mem_if`'s issued-read queue, pushed on the command's
    // take and popped at the last beat).
    //
    //   - The SM's transport holds the registered command (`lsu_mem_if`'s
    //     `req_valid_q`) until `mem_bus_wrapper` accepts the final beat, and
    //     `mem_transport_idle` is combinational over that state, so it is low
    //     through t and can first read idle in t + 1. The outbound pipe is
    //     CTL_STAGES + 1 ranks deep, so that snapshot stands at the fold in
    //     t + CTL_STAGES + 2 at the earliest (t + 4 at the default); the
    //     SM's ready and drained exports are registered once more inside
    //     `sm_top` and arrive a cycle later still.
    //   - The link's rank 0 captures the beat on the acceptance edge: it is
    //     in rank 0 during t + 1, in the last near rank during
    //     t + LINK_STAGES, and in the far end's capture rank during
    //     t + LINK_STAGES + 1 (t + 3) — from which cycle on, without a gap,
    //     it is inside state that `far_idle` or the splitter's `idle` covers
    //     until the write completes (the far end hands it over on the edge
    //     the splitter's staging captures it, and the splitter counts it
    //     posted until the channel's completion pulse).
    //   - `seam_far_idle_q` in cycle c is the live term of c - 1. On the
    //     earliest cycle the SM's snapshot can read idle, c = t + CTL_STAGES
    //     + 2, it reports the seam as of t + LINK_STAGES + 1 — the very cycle
    //     the beat reached the far capture — and reads busy on every cycle
    //     after until the write is complete. The AND is low. Nothing is ever
    //     nowhere.
    //
    // The margin is exactly one cycle and the register spends it: a live
    // seam term could tolerate a snapshot one cycle earlier, a registered one
    // cannot, and the SM cannot produce one (it never reports idle on its own
    // acceptance cycle). The depth equality remains the load-bearing
    // coupling: CTL_STAGES is defined AS LINK_STAGES below, not as a free
    // parameter, so the two cannot drift apart. "Forward travel" here is to
    // the far end's capture rank (STAGES + 1); the splitter's pin sees the
    // command two cycles later still (the link's STAGES + 3 latency, through
    // the far end's FIFO and presentation register, both inside far_idle).
    // The register's price is one cycle on the seam's RISING idle: when the
    // seam is the last thing to go quiet (a posted write's completion pulse
    // landing after the SM's own terms have arrived), the CSR and the node
    // see it a cycle later than the live term would show it. A seam term
    // that reads stale-busy only ever delays a rising level, which every
    // consumer tolerates: the settle window is a debounce, and the node's
    // handshake needs only each SM's ready to FALL after a release, which a
    // conjunction cannot delay.
    //
    // ONE MORE ORDER THE SHARED CHAIN KEEPS: the CSR issues the TMEM zero
    // pulse on the very cycle it releases the machine's reset, and the pulse
    // survives only because the reset bit rides the same pipe word — both
    // rise together at the SM, and the sweep engine's synchronous reset
    // takes its else-branch on that edge. Carrying the reset in the chain is
    // not a convenience; it is what makes every CSR-issued order hold.
    localparam int unsigned CTL_STAGES = LINK_STAGES;
    localparam int unsigned IM_AW = $clog2(IMEM_WORDS);

    // The two pipe words, as packed structs so the pack and the unpack are
    // the same declaration: a field cannot be transposed against another of
    // the same width, which a hand-written concatenation pair would let
    // through every lint.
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

    // =====================================================================
    // The §4.9.1 grid-barrier sync node (on the control-plane die)
    // =====================================================================
    logic gbar_release;
    // §4.9.1's retired arm is ready-or-DONE, and DONE is §6.5's residency AND
    // drain: `all_inactive` rises at the ECALL's dispatch, several cycles
    // before a retiring SM's last store reaches memory, so the node ANDs each
    // SM's own drain conjunction into it.
    //
    // BOTH arms carry the seam term. `sm_top`'s own `gbar_drained_q` and
    // `gbar_ready_q` know nothing about the transport below this seam, and an
    // epoch boundary that fired while a store still sat in a splitter would
    // hand the next epoch a store that is not in memory yet — exactly the
    // guarantee §4.9.1 exists to make. So the ready arm is ANDed here too,
    // which only ever REMOVES cycles from a registered level: the node's
    // re-arm handshake needs each SM's ready to fall after a release, and a
    // conjunction cannot delay that fall. The SM terms arrive through the
    // outbound pipe; the seam terms through one register, `seam_far_idle_q`
    // (the fold argument above).
    logic [NUM_SMS-1:0] smp_gbar_ready_q;        // the SM's ready, pipelined
    logic [NUM_SMS-1:0] smp_gbar_drained_q;      // the SM's drain, pipelined
    logic [NUM_SMS-1:0] smp_mem_transport_idle;  // the SM's transport idle, pipelined
    logic [NUM_SMS-1:0] split_idle;
    logic [NUM_SMS-1:0] link_far_idle;
    // The seam's in-flight population on this die: the memory link's far
    // end (its capture rank, FIFO, skid and presentation, and response
    // capture) plus the splitter's staging, tickets and posted-write count.
    // Both are combinational reductions over registered occupancy; the
    // register below is the only thing any consumer reads. It resets with
    // the units it samples (`rst_n`, the far die's reset) and resets to
    // BUSY: the posture of the outbound pipe's ranks, whose zero reads as
    // busy on every idle plane, so the fold reports nothing idle before it
    // has sampled something.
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

    // §6.5's transport term, per SM, with the seam's own transport folded in.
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
        // -----------------------------------------------------------------
        // Inbound control pipe: the control plane's faces to this SM
        // -----------------------------------------------------------------
        // The broadcast faces (loads, preload, zero, flush, the grant, the
        // reset) are replicated once per SM ON PURPOSE: each chain has to
        // reach its own SM's die, and a shared chain would put one rank's
        // fan-out across every boundary at once. The CL synthesis keeps
        // equivalent registers, so the copies survive.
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

        // -----------------------------------------------------------------
        // The SM, on its pipelined reset
        // -----------------------------------------------------------------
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

        // -----------------------------------------------------------------
        // Outbound status pipe: this SM's planes to the control plane
        // -----------------------------------------------------------------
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

        // -----------------------------------------------------------------
        // The port seam, two units deep: the pipelined memory link and then
        // the splitter. Each half resets from its own die's reset -- the
        // link's near ranks from the SM's pipelined reset (`sm_rst_n`), the
        // far end and the splitter from `rst_n` directly -- so no reset net
        // crosses to reach a rank. The two halves fall and rise CTL_STAGES +
        // 1 cycles apart; why both orders are safe is argued once, in
        // `mem_port_link`'s header (TWO RESETS, ONE PER DIE), and rests on
        // the CSR's quiesce waiting for every SM's `mem_transport_idle`
        // (this fold) before it asserts reset.
        // -----------------------------------------------------------------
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
