// soc_csr — the soc-scope host control plane (spec §6.1/§6.2/§6.5/§6.6
// rewritten at multi-SM scope; the F2 bring-up plan's Track B1): an AXI4-Lite
// slave carrying the CSR file, the launch FSM that drives `soc_top`'s
// broadcast §6.2 faces, the §6.5 all-SMs-DONE join computed in hardware, the
// first-fault panic latch, and the quiesce-gated §6.6 reset sequence.
//
// On the deployment target this block sits on the shell's ocl AXI4-Lite
// interface; locally the cl_core TB (and later the fpga launch runner's
// twin) drives the same face with an AXI-Lite master model — one launch
// surface for both, which is the point.
//
// NO SIM COUNTERPART. §6's simulator note stands: the perf sim's runner
// emulates launch by direct calls. This block is the hardware realization;
// its reference is §6.1–§6.6 as amended for soc scope, exercised by the
// cl_core TB against hand-derived expectations.
//
// ---------------------------------------------------------------------
// THE LAUNCH SEQUENCE (§6.2 at soc scope)
//
//   IDLE ──START──> PRELOAD ──> LAUNCH ──> RUNNING ──quiet──> DONE
//                      ^                      │ panic             │
//                      │                      v                   │
//                      │                   PANICKED               │
//                      └── RELAUNCH <──START (relaunch) ──────────┘
//   {IDLE,DONE,PANICKED,RUNNING} ──RESET──> QUIESCE ──> RESET ──> ZERO ──> IDLE
//
//   - PRELOAD is the GPR sweep that makes RELAUNCH correct: §6.3's "x7–x31
//     are initialized to 0" holds structurally only at block-RAM power-up,
//     so the FSM writes x1..x6 := ARG0..5 and x7..x31 := 0 for every
//     launched warp through the broadcast `pl_*` face (§6.3's RTL note),
//     ~NUM_WARPS×31 cycles. The pl input contract (machine-idle, never
//     reg 0) holds by construction here.
//   - LAUNCH is one `lch_valid` pulse to every SM with the shared
//     START_PC / warp mask.
//   - RELAUNCH is a START from DONE: `soc_rst_n` is held for RST_HOLD_CYCLES
//     and the FSM goes straight on to PRELOAD — the reset sequence's RESET
//     phase with neither its QUIESCE nor its ZERO. DONE already IS the
//     quiesced state (its join holds every SM's transport, seam and bridges
//     idle across the settle window, and nothing issues in DONE), so there is
//     nothing to wait out; and §6.2 promises a launch no zeroed TMEM (§6.6
//     zeroes it on CTRL.RESET only), so the sweep is skipped. The reset is
//     what a launch from DONE needs and the launch pulse cannot give: the
//     L1's validity, and the front end's per-warp state — the instruction
//     buffers keep the fetch-ahead padding behind each warp's terminating
//     ECALL (§4.8.3's illegal-instruction note), and a launch that only
//     rewrote the PCs would issue it first. Block-RAM state rides it out
//     untouched: the instruction and SFU images, TMEM, the scratchpad, and
//     the GPRs, which PRELOAD re-sweeps.
//   - DONE is the §6.5 join computed in hardware: every SM's exported drain
//     conjunction — `SocTopHarness::machine_quiet()`'s terms, with ONE
//     substitution: the harness's bus-quiet term (no presented command, no
//     read job open in its slave models) is replaced by every bridge's
//     idle (§5.6.2 A-I7), which covers the same in-flight traffic from the
//     seam down — held for SETTLE_CYCLES consecutive cycles. The settle window is load-bearing, not a nicety:
//     `all_inactive` rises at the ECALL's dispatch, cycles before the last
//     store reaches the bus (the harness's measured 9-cycle gap), and the
//     window is how the predicate covers work that outlives it.
//   - PANIC latches the FIRST faulting SM (lowest index on the first
//     asserting cycle) with its report; STATUS.DONE is set with PANIC
//     (§6.1). There is no PANIC_LANE at soc scope — the SM's panic report
//     face carries no lane, matching the simulator's own surface. PANIC_PC
//     is populated only for the walk-panic face (pn_*): the issue-side
//     fault face (pf_*) exports warp + cause and NO PC, so an EBREAK or
//     issue-side fault reads PANIC_PC = 0 — an sm_top export gap logged in
//     UNTESTED.md, not a latch policy.
//
// ---------------------------------------------------------------------
// THE RESET SEQUENCE (§6.6, quiesce-gated per §5.6.2 A-I7)
//
//   QUIESCE first: `panic_issue_inhibit` is asserted (stopping new issue if
//   the machine was aborted mid-run) and the FSM waits for EVERY SM's
//   `mem_transport_idle` (its transport plus its port seam: the memory
//   link's far end and the splitter) and for EVERY bridge's `idle` — an
//   in-flight AXI read on real HBM cannot be abandoned, and a beat
//   returning to a reset splitter would be misattributed by the next
//   launch. Only then is `soc_rst_n` asserted (RST_HOLD_CYCLES), covering
//   every §6.6 item that is flop state (warps, planes, pipeline, L1
//   validity, splitter state); the bridges are NOT reset — they are idle.
//   ZERO then runs §6.6's TMEM sweep (`zero_start`, then wait for every
//   `tmem_zero_busy_q` to fall). A quiesce that never completes (a wedged
//   bus) sets the sticky RESET_TIMEOUT status bit and holds in QUIESCE —
//   visible, never silent. IMEM/SFU images persist across the sequence
//   (§6.6), so a host relaunching the same kernel skips the reload.
//
//   START is legal from IDLE and from DONE (the relaunch above) and nowhere
//   else: a START while PRELOAD/LAUNCH/RUNNING, from PANICKED, or during the
//   reset sequence sets the sticky CFG_ERR bit and does nothing. After a panic
//   the host must write CTRL.RESET first — the faulting launch abandoned its
//   in-flight state (§4.8.1), which only the reset sequence clears. The
//   relaunch keeps the image and the slice map of the launch that reached
//   DONE: both stay IDLE-only, so a changed image or map goes through RESET
//   (the image persists across it, §6.6). NUM_WARPS, START_PC and ARG0–5 are
//   writable in DONE as well as IDLE, since nothing reads them between DONE
//   and the next PRELOAD.
//
//   START is additionally gated on `hbm_ready`: the memory behind the §5.6.2
//   bridges must have finished its own initialization before the first fetch
//   leaves an SM. A START while the input is low is refused exactly as a
//   malformed configuration is — sticky CFG_ERR, no state change — so the
//   host reads one bit (STATUS.HBM_READY) to see why and retries. The block
//   is deliberately NOT held in reset until then: the control plane must
//   answer host reads through the whole initialization window.
//
// ---------------------------------------------------------------------
// THE PANIC HALT (§6.8: a fault on ANY SM halts the whole launch)
//
//   `panic_issue_inhibit` stands for the whole of PANICKED as well as
//   QUIESCE, so the SMs that did not fault stop issuing while the host reads
//   post-mortem state out of HBM through the data window. It is a registered
//   state decode, so it leaves this block the cycle after the first fault is
//   seen here and reaches every SM through its inbound control pipe. A RESET
//   from PANICKED keeps it through QUIESCE; it drops in RESET together with
//   `soc_rst_n` falling, and both ride the same pipe word, so no SM sees the
//   inhibit fall before its reset rises.
//
// ---------------------------------------------------------------------
// REGISTER MAP (word-aligned; reads of unmapped addresses return 0, writes
// to unmapped or read-only addresses are accepted and ignored; NUM_WARPS /
// START_PC / ARG writes outside IDLE and DONE, and slice writes outside IDLE,
// are ignored and set CFG_ERR)
//
//   0x000 CTRL        W   bit0 START (from IDLE or DONE), bit1 RESET (RESET
//                         wins if both)
//   0x004 STATUS      R   0 BUSY, 1 DONE, 2 PANIC, 3 RESET_PENDING,
//                         4 RESET_TIMEOUT*, 5 CFG_ERR*, 6 LOAD_ERR*,
//                         7 AXI_ERR (live OR of the bridges' sticky flags),
//                         8 HBM_READY (live, the `hbm_ready` input)
//                         (* = sticky, cleared when a reset completes)
//   0x008 NUM_WARPS   RW  launched warp count, 1..NUM_WARPS (§6.2 step 3)
//   0x00C START_PC    RW
//   0x020–0x034 ARG0–ARG5  RW (§6.3)
//   0x040 PANIC_SM    R   first-fault SM index
//   0x044 PANIC_WARP  R
//   0x048 PANIC_PC    R
//   0x04C PANIC_CAUSE R
//   0x060 GBAR_READY  R   live per-SM §4.9.1 ready plane (hang diagnosis)
//   0x064 GBAR_CYCLES R   cycles since launch with any SM presenting ready
//   0x068 CYCLE_LO    R   launch→DONE cycle counter (frozen at DONE/PANIC)
//   0x06C CYCLE_HI    R
//   0x070 ID          R   32'h46324743 ("F2GC")
//   0x074 GEOM0       R   {LANES, NUM_CHANNELS, NUM_WARPS, NUM_SMS} bytes
//   0x078 GEOM1       R   IMEM_WORDS
//   0x07C GEOM2       R   SMEM_WORDS
//   0x100 + 4*((sm*NUM_CHANNELS + ch)*2 + half)   RW  §5.6.2 slice map,
//                         BASE_W bits each; identity-reset (PC slice
//                         half*NUM_CHANNELS + ch); IDLE-only writes
//
// The geometry registers exist so host software can refuse a mismatched
// kernel map up front — the hardware form of the harness's
// geometry-refusal guard.
module soc_csr #(
    parameter int unsigned NUM_SMS      = 2,
    parameter int unsigned NUM_CHANNELS = 4,
    parameter int unsigned NUM_WARPS    = issue_pkg::NUM_WARPS,
    parameter int unsigned IMEM_WORDS   = 8192,
    parameter int unsigned SMEM_WORDS   = smem_pkg::SIZE_WORDS,
    // §5.6.2 slice-base width (AXI_ADDR_W - 29).
    parameter int unsigned BASE_W       = 5,
    // The §6.5 join's consecutive-quiet requirement (the harness's
    // kSettleCycles, in hardware).
    parameter int unsigned SETTLE_CYCLES   = 64,
    parameter int unsigned RST_HOLD_CYCLES = 8,
    // ZERO's guard: cycles after the zero_start pulse before the busy bits
    // are trusted to have risen. It must cover the pulse's travel to the SMs
    // plus the busy plane's travel back (soc_top's control pipes, one
    // LINK_STAGES + 1 each way) plus the sweep's own start latency; the
    // composition sizes it from LINK_STAGES with margin. The default is the
    // bare minimum for LINK_STAGES = 2 (2 * 3 + 1) and is only reached by
    // stand-alone lint; every composition passes its own value.
    parameter int unsigned ZERO_GUARD_CYCLES = 7,
    // QUIESCE cycles before the sticky timeout bit raises.
    parameter int unsigned QUIESCE_TIMEOUT = 1 << 20
) (
    input  logic                                   clk,
    input  logic                                   rst_n,   // cl power-on reset

    // =====================================================================
    // AXI4-Lite slave (the shell's ocl face). Single-outstanding each
    // direction; WSTRB is ignored (the host writes whole words).
    // =====================================================================
    input  logic                                   s_awvalid,
    output logic                                   s_awready,
    input  logic [11:0]                            s_awaddr,
    input  logic                                   s_wvalid,
    output logic                                   s_wready,
    input  logic [31:0]                            s_wdata,
    input  logic [3:0]                             s_wstrb,
    output logic                                   s_bvalid,
    input  logic                                   s_bready,
    output logic [1:0]                             s_bresp,
    input  logic                                   s_arvalid,
    output logic                                   s_arready,
    input  logic [11:0]                            s_araddr,
    output logic                                   s_rvalid,
    input  logic                                   s_rready,
    output logic [31:0]                            s_rdata,
    output logic [1:0]                             s_rresp,

    // =====================================================================
    // Platform readiness in (LEVEL, already synchronized into this domain by
    // the composition's wrapper): the external memory's initialization-done.
    // Read back as STATUS.HBM_READY and required for START. Tied 1 wherever
    // the memory behind the §5.6.2 planes needs no initialization.
    // =====================================================================
    input  logic                                   hbm_ready,

    // =====================================================================
    // soc_top control faces out (§6.2's broadcast surface)
    // =====================================================================
    output logic                                   soc_rst_n,
    output logic [NUM_SMS-1:0]                     lch_valid,
    output logic [31:0]                            lch_pc,
    output logic [NUM_WARPS-1:0]                   lch_warps,
    output logic                                   pl_we,
    output logic [dispatch_pkg::WARP_W-1:0]        pl_warp,
    output logic [dispatch_pkg::DEST_W-1:0]        pl_reg,
    output logic [dispatch_pkg::WORD_W-1:0]        pl_data,
    output logic                                   zero_start,
    output logic                                   panic_issue_inhibit,
    output logic                                   fl_flush,

    // Config-window gate out (COMBINATIONAL: consumer = load_bridge; high =
    // the machine is idle and image loads are legal).
    output logic                                   cfg_allowed,

    // HBM data-window gate out (COMBINATIONAL: consumer = host_data_bridge's
    // admission screen — the port mux's grant is deliberately drain-driven
    // and does not read it, see hbm_port_mux's header). High = the machine is
    // NOT RUNNING, which is §6.7's "exclusive host access" rule keyed on the
    // same state decode STATUS.BUSY uses — its complement, minus the reset
    // sequence. DONE and PANICKED are deliberately included and `cfg_allowed`
    // (IDLE only) would be wrong here: a launch's results are read back out
    // of HBM while the machine sits in DONE, before any reset, and a panic
    // post-mortem reads memory from PANICKED. The reset states are excluded
    // so the §6.6 quiesce has a settled window to wait out.
    output logic                                   host_allow,

    // Load-bridge error in (REGISTERED forward pulse: a load presented
    // while cfg_allowed was low, or naming an out-of-range word). Latched
    // into the sticky STATUS.LOAD_ERR bit.
    input  logic                                   load_err_q,

    // §5.6.2 slice map out (quasi-static by the IDLE-only write gate).
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][1:0][BASE_W-1:0] slice_base,

    // =====================================================================
    // Status planes in (soc_top's per-SM exports + the bridges')
    // =====================================================================
    input  logic [NUM_SMS-1:0]                     all_inactive,
    input  logic [NUM_SMS-1:0]                     lsu_idle,
    input  logic [NUM_SMS-1:0]                     mem_transport_idle,
    input  logic [NUM_SMS-1:0]                     lsu_busy_q,
    input  logic [NUM_SMS-1:0]                     smem_store_quiescent_q,
    input  logic [NUM_SMS-1:0]                     copy_busy_q,
    input  logic [NUM_SMS-1:0]                     tensor_empty,
    input  logic [NUM_SMS-1:0]                     tmem_zero_busy_q,
    input  logic [NUM_SMS-1:0]                     any_outstanding_tensor,
    input  logic [NUM_SMS-1:0]                     any_outstanding_copy,
    input  logic [NUM_SMS-1:0]                     any_outstanding_lsu,
    input  logic [NUM_SMS-1:0]                     dp_valid_q,
    input  logic [NUM_SMS-1:0]                     cmt_valid_q,
    input  logic [NUM_SMS-1:0]                     gwb_valid_q,
    input  logic [NUM_SMS-1:0]                     swb_valid_q,
    input  logic [NUM_SMS-1:0][dispatch_pkg::NUM_FIXED-1:0] fx_valid,
    input  logic [NUM_SMS-1:0]                     dv_valid_q,
    input  logic [NUM_SMS-1:0]                     dv_busy_q,
    input  logic [NUM_SMS-1:0][NUM_WARPS-1:0]      hd_pop,
    input  logic [NUM_SMS-1:0]                     gbar_ready_q,

    // §5.6.2 bridge observables in, per (SM, channel).
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]   bridge_idle,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]   bridge_err_q,

    // The host data window's drain observable in (§6.7's F2 revision). It
    // joins the quiesce fold for the same reason the bridges' do: an AXI
    // operation in flight on real HBM cannot be abandoned, so a §6.6 reset
    // waits for the host window too.
    input  logic                                   host_data_idle,

    // Panic report planes in (§4.8.1).
    input  logic [NUM_SMS-1:0]                     pf_valid_q,
    input  logic [NUM_SMS-1:0][issue_pkg::WARP_W-1:0]    pf_warp_q,
    input  logic [NUM_SMS-1:0][3:0]                pf_cause_q,
    input  logic [NUM_SMS-1:0]                     pn_valid,
    input  logic [NUM_SMS-1:0][dispatch_pkg::WARP_W-1:0] pn_warp,
    input  logic [NUM_SMS-1:0][31:0]               pn_pc,
    input  logic [NUM_SMS-1:0][3:0]                pn_cause
);

    localparam int unsigned WARP_W = dispatch_pkg::WARP_W;
    localparam int unsigned DEST_W = dispatch_pkg::DEST_W;
    localparam int unsigned LANES  = dispatch_pkg::LANES;

    localparam logic [WARP_W-1:0] PLW_ONE  = {{(WARP_W-1){1'b0}}, 1'b1};
    localparam logic [DEST_W-1:0] PLR_ONE  = {{(DEST_W-1){1'b0}}, 1'b1};
    localparam logic [DEST_W-1:0] PLR_LAST = 5'd31;
    localparam logic [DEST_W-1:0] PLR_ARGS = 5'd6;

    localparam int unsigned SETTLE_W = $clog2(SETTLE_CYCLES + 1);
    localparam int unsigned RSTC_W   = $clog2(RST_HOLD_CYCLES + 1);
    localparam int unsigned QTO_W    = $clog2(QUIESCE_TIMEOUT + 1);
    localparam logic [SETTLE_W-1:0] SETTLE_LAST = SETTLE_CYCLES[SETTLE_W-1:0];
    localparam logic [SETTLE_W-1:0] SETTLE_ONE  = {{(SETTLE_W-1){1'b0}}, 1'b1};
    localparam logic [RSTC_W-1:0]   RSTC_LAST   = RST_HOLD_CYCLES[RSTC_W-1:0];
    localparam logic [RSTC_W-1:0]   RSTC_ONE    = {{(RSTC_W-1){1'b0}}, 1'b1};
    localparam logic [QTO_W-1:0]    QTO_LAST    = QUIESCE_TIMEOUT[QTO_W-1:0];
    localparam logic [QTO_W-1:0]    QTO_ONE     = {{(QTO_W-1){1'b0}}, 1'b1};

    localparam logic [31:0] IDENT = 32'h4632_4743;   // "F2GC"
    localparam logic [31:0] GEOM0 = {LANES[7:0], NUM_CHANNELS[7:0],
                                     NUM_WARPS[7:0], NUM_SMS[7:0]};
    localparam logic [31:0] GEOM1 = IMEM_WORDS[31:0];
    localparam logic [31:0] GEOM2 = SMEM_WORDS[31:0];
    localparam logic [31:0] NW_MAX32 = NUM_WARPS[31:0];

    // The slice window as one flat register file; the (sm, channel, half)
    // structure is restored by elaboration-constant wiring below.
    localparam int unsigned SLICE_REGS  = NUM_SMS * NUM_CHANNELS * 2;
    localparam int unsigned SLICE_IDX_W = $clog2(SLICE_REGS);

    localparam int BAD_WARPS  = (NUM_WARPS > 32) ? 1 : 0;
    localparam int BAD_SLICES = (SLICE_REGS > 64) ? 1 : 0;
    generate
    if (BAD_WARPS != 0) begin : g_warps_guard
        // NUM_WARPS CSR and lch mask live in one 32-bit register.
        $error("soc_csr: NUM_WARPS must be <= 32");
    end
    if (BAD_SLICES != 0) begin : g_slice_guard
        // The slice window is 0x100..0x1FC — 64 word registers.
        $error("soc_csr: NUM_SMS*NUM_CHANNELS*2 slice registers must fit 64");
    end
    endgenerate

    // ---------------------------------------------------------------------
    // The state machine
    // ---------------------------------------------------------------------
    typedef enum logic [3:0] {
        CS_IDLE,
        CS_PRELOAD,
        CS_LAUNCH,
        CS_RUNNING,
        CS_DONE,
        CS_PANICKED,
        CS_QUIESCE,
        CS_RESET,
        CS_ZERO,
        CS_RELAUNCH
    } csr_state_e;

    csr_state_e state_q;
    csr_state_e state_d;

    // Config registers.
    logic [31:0] num_warps_q;
    logic [31:0] start_pc_q;
    logic [31:0] args_q [6];
    logic [SLICE_REGS-1:0][BASE_W-1:0] slice_q;

    // Sticky status bits (cleared when a reset completes).
    logic cfg_err_q;
    logic load_err_sticky_q;
    logic rst_timeout_q;

    // Command pulses from the AXI-Lite write path, consumed by the FSM the
    // cycle they stand.
    logic start_cmd_q;
    logic reset_cmd_q;

    // Preload sweep position.
    logic [WARP_W-1:0] plw_q;
    logic [DEST_W-1:0] plr_q;
    logic [31:0]       plw_ext;
    always_comb begin
        plw_ext = '0;
        plw_ext[WARP_W-1:0] = plw_q;
    end

    // Counters.
    logic [SETTLE_W-1:0] settle_q;
    logic [RSTC_W-1:0]   rstc_q;
    logic [QTO_W-1:0]    qto_q;
    logic [63:0]         cycles_q;
    logic [31:0]         gbar_cycles_q;
    logic                zero_started_q;
    localparam int unsigned ZCNT_W = $clog2(ZERO_GUARD_CYCLES + 1);
    logic [ZCNT_W-1:0]   zcnt_q;
    localparam logic [ZCNT_W-1:0] ZCNT_LAST = ZERO_GUARD_CYCLES[ZCNT_W-1:0];
    localparam logic [ZCNT_W-1:0] ZCNT_ONE  = {{(ZCNT_W-1){1'b0}}, 1'b1};

    // Panic latch.
    logic              panic_seen_q;
    logic [7:0]        panic_sm_q;
    logic [WARP_W-1:0] panic_warp_q;
    logic [31:0]       panic_pc_q;
    logic [3:0]        panic_cause_q;

    // ---------------------------------------------------------------------
    // The §6.5 join (the harness predicate, in hardware)
    // ---------------------------------------------------------------------
    logic [NUM_SMS-1:0] sm_quiet;
    logic [NUM_SMS-1:0] bridges_idle;
    logic               quiet_all;
    logic               bridges_idle_all;

    genvar gs;
    generate
    for (gs = 0; gs < NUM_SMS; gs++) begin : g_quiet
        assign bridges_idle[gs] = &bridge_idle[gs];
        assign sm_quiet[gs] =
            all_inactive[gs] && lsu_idle[gs] && mem_transport_idle[gs] &&
            !lsu_busy_q[gs] && smem_store_quiescent_q[gs] &&
            !copy_busy_q[gs] && tensor_empty[gs] && !tmem_zero_busy_q[gs] &&
            !any_outstanding_tensor[gs] && !any_outstanding_copy[gs] &&
            !any_outstanding_lsu[gs] && !dp_valid_q[gs] && !cmt_valid_q[gs] &&
            !gwb_valid_q[gs] && !swb_valid_q[gs] && (fx_valid[gs] == '0) &&
            !dv_valid_q[gs] && !dv_busy_q[gs] && (hd_pop[gs] == '0) &&
            bridges_idle[gs];
    end
    endgenerate
    assign quiet_all        = &sm_quiet;
    assign bridges_idle_all = (&bridges_idle) && host_data_idle;

    // First-fault pick: the lowest-indexed asserting SM, as a one-hot (the
    // rtl/common reuse rule), index restored by constant-masked OR.
    logic [NUM_SMS-1:0] panic_plane;
    logic [NUM_SMS-1:0] panic_oh;
    assign panic_plane = pn_valid | pf_valid_q;

    prio_lowest_oh #(
        .WIDTH (NUM_SMS)
    ) u_panic_pick (
        .in_vec (panic_plane),
        .out_oh (panic_oh)
    );

    logic              pan_any;
    logic [7:0]        pan_idx;
    logic [WARP_W-1:0] pan_warp;
    logic [31:0]       pan_pc;
    logic [3:0]        pan_cause;
    always_comb begin
        pan_any   = |panic_plane;
        pan_idx   = '0;
        pan_warp  = '0;
        pan_pc    = '0;
        pan_cause = '0;
        for (int unsigned i = 0; i < NUM_SMS; i++) begin
            if (panic_oh[i]) begin
                pan_idx = pan_idx | 8'(i);
                if (pn_valid[i]) begin
                    pan_warp  = pan_warp | pn_warp[i];
                    pan_pc    = pan_pc | pn_pc[i];
                    pan_cause = pan_cause | pn_cause[i];
                end else begin
                    pan_warp  = pan_warp | pf_warp_q[i];
                    pan_cause = pan_cause | pf_cause_q[i];
                end
            end
        end
    end

    // ---------------------------------------------------------------------
    // FSM next-state
    // ---------------------------------------------------------------------
    logic launch_cfg_ok;
    assign launch_cfg_ok = (num_warps_q != 32'd0) && (num_warps_q <= NW_MAX32);

    // Both refusal terms folded: a malformed warp count and a memory that has
    // not finished initializing are refused identically (sticky CFG_ERR, no
    // state change), so the FSM reads one predicate.
    logic launch_allowed;
    assign launch_allowed = launch_cfg_ok && hbm_ready;

    logic preload_last;
    assign preload_last = (plr_q == PLR_LAST) &&
                          ((plw_ext + 32'd1) >= num_warps_q);

    always_comb begin
        state_d = state_q;
        case (state_q)
            CS_IDLE: begin
                if (reset_cmd_q) begin
                    state_d = CS_QUIESCE;
                end else if (start_cmd_q && launch_allowed) begin
                    state_d = CS_PRELOAD;
                end
            end
            CS_PRELOAD:  if (preload_last) state_d = CS_LAUNCH;
            CS_LAUNCH:   state_d = CS_RUNNING;
            CS_RUNNING: begin
                if (reset_cmd_q) begin
                    state_d = CS_QUIESCE;
                end else if (pan_any || panic_seen_q) begin
                    state_d = CS_PANICKED;
                end else if (settle_q == SETTLE_LAST) begin
                    state_d = CS_DONE;
                end
            end
            // The relaunch: START from DONE (its verdict already folded into
            // the command at the write, as in IDLE).
            CS_DONE: begin
                if (reset_cmd_q) begin
                    state_d = CS_QUIESCE;
                end else if (start_cmd_q) begin
                    state_d = CS_RELAUNCH;
                end
            end
            CS_RELAUNCH: if (rstc_q == RSTC_LAST) state_d = CS_PRELOAD;
            CS_PANICKED: if (reset_cmd_q) state_d = CS_QUIESCE;
            // The seam term: every SM's transport AND its port seam (the
            // memory link's far end and the splitter) quiet, so nothing is
            // still travelling toward a bridge when the reset lands.
            CS_QUIESCE:  if (bridges_idle_all && (&mem_transport_idle)) state_d = CS_RESET;
            CS_RESET:    if (rstc_q == RSTC_LAST) state_d = CS_ZERO;
            CS_ZERO: begin
                // The pulse fires on ZERO's first cycle (after soc_rst_n has
                // released — a pulse inside reset would be consumed by a
                // unit still held in reset and dropped); the guard counter
                // covers the cycles before the busy bits rise.
                if (zero_started_q && (zcnt_q == ZCNT_LAST) &&
                    (tmem_zero_busy_q == '0)) begin
                    state_d = CS_IDLE;
                end
            end
            default:     state_d = CS_IDLE;
        endcase
    end

    logic reset_completes;
    assign reset_completes = (state_q == CS_ZERO) && (state_d == CS_IDLE);

    // ---------------------------------------------------------------------
    // FSM state + counters
    // ---------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q        <= CS_IDLE;
            plw_q          <= '0;
            plr_q          <= PLR_ONE;
            settle_q       <= '0;
            rstc_q         <= '0;
            qto_q          <= '0;
            cycles_q       <= '0;
            gbar_cycles_q  <= '0;
            zero_started_q <= 1'b0;
            zcnt_q         <= '0;
            rst_timeout_q  <= 1'b0;
        end else begin
            state_q <= state_d;

            // The preload sweep: registers x1..x31 per warp, warps
            // 0..num_warps-1.
            if ((state_q == CS_IDLE) || (state_q == CS_RELAUNCH)) begin
                plw_q <= '0;
                plr_q <= PLR_ONE;
            end else if (state_q == CS_PRELOAD) begin
                if (plr_q == PLR_LAST) begin
                    plr_q <= PLR_ONE;
                    plw_q <= plw_q + PLW_ONE;
                end else begin
                    plr_q <= plr_q + PLR_ONE;
                end
            end

            // The settle window: consecutive quiet cycles in RUNNING.
            if (state_q == CS_RUNNING) begin
                settle_q <= quiet_all ? (settle_q + SETTLE_ONE) : '0;
            end else begin
                settle_q <= '0;
            end

            // The launch→DONE cycle counter and the gbar observability
            // counter.
            if (state_q == CS_LAUNCH) begin
                cycles_q      <= '0;
                gbar_cycles_q <= '0;
            end else if (state_q == CS_RUNNING) begin
                cycles_q <= cycles_q + 64'd1;
                if (|gbar_ready_q) begin
                    gbar_cycles_q <= gbar_cycles_q + 32'd1;
                end
            end

            // Reset hold, quiesce timeout, sweep bookkeeping.
            rstc_q <= ((state_q == CS_RESET) || (state_q == CS_RELAUNCH)) ?
                      (rstc_q + RSTC_ONE) : '0;
            if (state_q == CS_QUIESCE) begin
                if (qto_q != QTO_LAST) begin
                    qto_q <= qto_q + QTO_ONE;
                end else begin
                    rst_timeout_q <= 1'b1;
                end
            end else begin
                qto_q <= '0;
                if (reset_completes) begin
                    rst_timeout_q <= 1'b0;
                end
            end

            if (state_q == CS_RESET) begin
                zero_started_q <= 1'b0;
                zcnt_q         <= '0;
            end else if (state_q == CS_ZERO) begin
                if (zero_start) begin
                    zero_started_q <= 1'b1;
                end
                if (zcnt_q != ZCNT_LAST) begin
                    zcnt_q <= zcnt_q + ZCNT_ONE;
                end
            end
        end
    end

    // ---------------------------------------------------------------------
    // Panic latch (first fault wins; cleared when a reset completes)
    // ---------------------------------------------------------------------
    logic panic_latch;
    assign panic_latch = (state_q == CS_RUNNING) && pan_any && !panic_seen_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            panic_seen_q <= 1'b0;
        end else if (reset_completes) begin
            panic_seen_q <= 1'b0;
        end else if (panic_latch) begin
            panic_seen_q <= 1'b1;
        end
    end

    // no-reset: the report registers are only read under STATUS.PANIC,
    // which follows panic_seen_q (reset above).
    always_ff @(posedge clk) begin
        if (panic_latch) begin
            panic_sm_q    <= pan_idx;
            panic_warp_q  <= pan_warp;
            panic_pc_q    <= pan_pc;
            panic_cause_q <= pan_cause;
        end
    end

    // ---------------------------------------------------------------------
    // Control faces out
    // ---------------------------------------------------------------------
    assign soc_rst_n = rst_n && (state_q != CS_RESET) &&
                       (state_q != CS_RELAUNCH);

    logic [NUM_WARPS-1:0] warp_mask;
    logic [31:0] wm_idx;
    always_comb begin
        warp_mask = '0;
        wm_idx = '0;
        for (int unsigned i = 0; i < NUM_WARPS; i++) begin
            wm_idx = '0;
            wm_idx[4:0] = 5'(i);
            warp_mask[i] = (wm_idx < num_warps_q);
        end
    end

    assign lch_valid = {NUM_SMS{state_q == CS_LAUNCH}};
    assign lch_pc    = start_pc_q;
    assign lch_warps = warp_mask;

    // The argument mux: x1..x6 read ARG0..5, x7..x31 read zero.
    logic [2:0] arg_idx;
    assign arg_idx = plr_q[2:0] - 3'd1;

    assign pl_we   = (state_q == CS_PRELOAD);
    assign pl_warp = plw_q;
    assign pl_reg  = plr_q;
    assign pl_data = (plr_q <= PLR_ARGS) ? args_q[arg_idx] : '0;

    assign zero_start = (state_q == CS_ZERO) && !zero_started_q;

    assign panic_issue_inhibit = (state_q == CS_QUIESCE) ||
                                 (state_q == CS_PANICKED);
    // The §4.8.1 flush control is PROVISIONAL on the SM side and has no
    // host-visible consumer yet; the reset sequence's soc_rst_n covers what
    // a flush would.
    assign fl_flush            = 1'b0;

    assign cfg_allowed = (state_q == CS_IDLE);
    assign host_allow  = (state_q == CS_IDLE) || (state_q == CS_DONE) ||
                         (state_q == CS_PANICKED);

    // The flat slice file restored to its (sm, channel, half) structure by
    // elaboration constants.
    genvar gr;
    generate
    for (gr = 0; gr < SLICE_REGS; gr++) begin : g_slice_map
        localparam int unsigned GR_S = gr / (NUM_CHANNELS * 2);
        localparam int unsigned GR_C = (gr / 2) % NUM_CHANNELS;
        localparam int unsigned GR_H = gr % 2;
        assign slice_base[GR_S][GR_C][GR_H] = slice_q[gr];
    end
    endgenerate

    // ---------------------------------------------------------------------
    // AXI4-Lite slave: single outstanding per direction
    // ---------------------------------------------------------------------
    logic        aw_have_q;
    logic [11:0] aw_addr_q;
    logic        w_have_q;
    logic [31:0] w_data_q;
    logic        b_valid_q;
    logic        r_valid_q;
    logic [31:0] r_data_q;

    assign s_awready = !aw_have_q && !b_valid_q;
    assign s_wready  = !w_have_q && !b_valid_q;
    assign s_bvalid  = b_valid_q;
    assign s_bresp   = 2'b00;
    assign s_arready = !r_valid_q;
    assign s_rvalid  = r_valid_q;
    assign s_rdata   = r_data_q;
    assign s_rresp   = 2'b00;

    logic wr_commit;
    assign wr_commit = aw_have_q && w_have_q;

    logic wr_is_ctrl;
    logic wr_is_cfg;
    logic wr_is_slice;
    assign wr_is_ctrl  = (aw_addr_q == 12'h000);
    assign wr_is_cfg   = (aw_addr_q == 12'h008) || (aw_addr_q == 12'h00C) ||
                         ((aw_addr_q >= 12'h020) && (aw_addr_q <= 12'h034));
    assign wr_is_slice = (aw_addr_q[11:8] == 4'h1) &&
                         ({26'd0, aw_addr_q[7:2]} < SLICE_REGS[31:0]);

    // The config-write gate: the launch registers are writable while the
    // machine sits in IDLE or DONE (a relaunch reads them at its PRELOAD);
    // the slice map only in IDLE, so a changed map always rides a reset.
    logic cfg_wr_ok;
    assign cfg_wr_ok = (state_q == CS_IDLE) ||
                       ((state_q == CS_DONE) && !wr_is_slice);

    // The STATUS word and the read mux (combinational; registered into
    // r_data_q at the AR handshake).
    logic [31:0] status_w;
    always_comb begin
        status_w = '0;
        status_w[0] = (state_q == CS_RELAUNCH) || (state_q == CS_PRELOAD) ||
                      (state_q == CS_LAUNCH) || (state_q == CS_RUNNING);
        status_w[1] = (state_q == CS_DONE) || (state_q == CS_PANICKED);
        status_w[2] = (state_q == CS_PANICKED);
        status_w[3] = (state_q == CS_QUIESCE) || (state_q == CS_RESET) ||
                      (state_q == CS_ZERO);
        status_w[4] = rst_timeout_q;
        status_w[5] = cfg_err_q;
        status_w[6] = load_err_sticky_q;
        status_w[7] = |{bridge_err_q};
        status_w[8] = hbm_ready;
    end

    logic [31:0] rd_mux;
    always_comb begin
        rd_mux = '0;
        case (s_araddr)
            12'h004: rd_mux = status_w;
            12'h008: rd_mux = num_warps_q;
            12'h00C: rd_mux = start_pc_q;
            12'h020: rd_mux = args_q[0];
            12'h024: rd_mux = args_q[1];
            12'h028: rd_mux = args_q[2];
            12'h02C: rd_mux = args_q[3];
            12'h030: rd_mux = args_q[4];
            12'h034: rd_mux = args_q[5];
            12'h040: rd_mux = {24'd0, panic_sm_q};
            12'h044: rd_mux[WARP_W-1:0] = panic_warp_q;
            12'h048: rd_mux = panic_pc_q;
            12'h04C: rd_mux = {28'd0, panic_cause_q};
            12'h060: rd_mux[NUM_SMS-1:0] = gbar_ready_q;
            12'h064: rd_mux = gbar_cycles_q;
            12'h068: rd_mux = cycles_q[31:0];
            12'h06C: rd_mux = cycles_q[63:32];
            12'h070: rd_mux = IDENT;
            12'h074: rd_mux = GEOM0;
            12'h078: rd_mux = GEOM1;
            12'h07C: rd_mux = GEOM2;
            default: begin
                if ((s_araddr[11:8] == 4'h1) &&
                    ({26'd0, s_araddr[7:2]} < SLICE_REGS[31:0])) begin
                    rd_mux[BASE_W-1:0] =
                        slice_q[s_araddr[2 +: SLICE_IDX_W]];
                end
            end
        endcase
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            aw_have_q   <= 1'b0;
            w_have_q    <= 1'b0;
            b_valid_q   <= 1'b0;
            r_valid_q   <= 1'b0;
            start_cmd_q <= 1'b0;
            reset_cmd_q <= 1'b0;
            cfg_err_q   <= 1'b0;
            load_err_sticky_q <= 1'b0;
            num_warps_q <= NW_MAX32;
            start_pc_q  <= '0;
            for (int i = 0; i < 6; i++) begin
                args_q[i] <= '0;
            end
            // §5.6.2 identity default (see the map comment): PC slice
            // half*NUM_CHANNELS + ch — the low 4 GB, identical across SMs.
            for (int r = 0; r < SLICE_REGS; r++) begin
                slice_q[r] <= BASE_W'(((r % 2) * NUM_CHANNELS) +
                                      ((r / 2) % NUM_CHANNELS));
            end
        end else begin
            // The command pulses are one-cycle.
            start_cmd_q <= 1'b0;
            reset_cmd_q <= 1'b0;

            if (s_awvalid && s_awready) begin
                aw_have_q <= 1'b1;
                aw_addr_q <= s_awaddr;
            end
            if (s_wvalid && s_wready) begin
                w_have_q <= 1'b1;
                w_data_q <= s_wdata;
            end

            if (wr_commit) begin
                aw_have_q <= 1'b0;
                w_have_q  <= 1'b0;
                b_valid_q <= 1'b1;

                if (wr_is_ctrl) begin
                    if (w_data_q[1]) begin
                        reset_cmd_q <= 1'b1;
                    end else if (w_data_q[0]) begin
                        if ((state_q == CS_IDLE) || (state_q == CS_DONE)) begin
                            // Latch the command and the verdict in the same
                            // cycle: a refused START must never launch, even
                            // if launch_allowed (an external level via
                            // hbm_ready) rises before the FSM re-samples it.
                            start_cmd_q <= launch_allowed;
                            if (!launch_allowed) begin
                                cfg_err_q <= 1'b1;
                            end
                        end else begin
                            cfg_err_q <= 1'b1;   // START outside IDLE/DONE
                        end
                    end
                end else if (wr_is_cfg || wr_is_slice) begin
                    if (!cfg_wr_ok) begin
                        cfg_err_q <= 1'b1;       // config write while busy
                    end else begin
                        case (aw_addr_q)
                            12'h008: num_warps_q <= w_data_q;
                            12'h00C: start_pc_q  <= w_data_q;
                            12'h020: args_q[0]   <= w_data_q;
                            12'h024: args_q[1]   <= w_data_q;
                            12'h028: args_q[2]   <= w_data_q;
                            12'h02C: args_q[3]   <= w_data_q;
                            12'h030: args_q[4]   <= w_data_q;
                            12'h034: args_q[5]   <= w_data_q;
                            default: begin
                                // Guarded: an UNALIGNED address inside the
                                // cfg range also reaches this arm, and must
                                // not alias onto the slice file.
                                if (wr_is_slice) begin
                                    slice_q[aw_addr_q[2 +: SLICE_IDX_W]]
                                        <= w_data_q[BASE_W-1:0];
                                end
                            end
                        endcase
                    end
                end
                // Writes to RO/unmapped addresses: accepted, ignored.
            end
            if (s_bvalid && s_bready) begin
                b_valid_q <= 1'b0;
            end

            if (load_err_q) begin
                load_err_sticky_q <= 1'b1;
            end
            if (reset_completes) begin
                cfg_err_q  <= 1'b0;
                load_err_sticky_q <= 1'b0;
            end

            if (s_arvalid && s_arready) begin
                r_valid_q <= 1'b1;
                r_data_q  <= rd_mux;
            end else if (s_rvalid && s_rready) begin
                r_valid_q <= 1'b0;
            end
        end
    end

    // Unread inputs, sunk by name: the write strobes (whole-word contract).
    logic unused_sink;
    assign unused_sink = ^{s_wstrb};

endmodule
