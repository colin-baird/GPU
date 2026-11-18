// soc_csr: the soc-scope host control plane, one AXI4-Lite slave holding the CSR file, the
// launch FSM, the all-SMs-DONE join, the first-fault panic latch and the quiesce-gated reset.
//
// Spec: §6.1.1 (register map, STATUS bits, HBM_READY), §6.2 (launch and relaunch RTL notes),
// §6.3 (preload sweep), §6.5 (completion), §6.6 (reset sequence RTL note), §6.7 (host window),
// §6.8 (panic halt, control-plane link), §5.6.2 A-I7 (bridge idle).
// Sim: no counterpart for the register file or the FSM (the runner launches by direct calls);
// MultiSmMachine (sim/include/gpu_sim/timing/multi_sm_machine.h) mirrors the DONE join and the
// panic inhibit.
//
// Ports:
//   s_*                  AXI4-Lite slave on the shell's ocl face; one outstanding transaction
//                        per direction; WSTRB ignored (the host writes whole words).
//   hbm_ready            LEVEL in, already synchronized to clk; gates START and nothing else.
//   soc_rst_n, lch_*, pl_*, zero_start, panic_issue_inhibit, fl_flush
//                        out to soc_top's broadcast faces, decoded from registered state.
//   cfg_allowed          COMBINATIONAL out to load_bridge.
//   host_allow           COMBINATIONAL out to host_data_bridge's admission screen.
//   slice_base           §5.6.2 slice map out to the bridges; quasi-static (IDLE-only writes).
//   load_err_q           REGISTERED pulse in from load_bridge.
//   status, bridge, host-window and panic planes
//                        in from soc_top's outbound pipes, the bridges and host_data_bridge.
//
// Parameters: NUM_WARPS <= 32, NUM_SMS*NUM_CHANNELS*2 <= 64, 2*NUM_CHANNELS <= 2**BASE_W (guarded).
//
// States (§6.2, §6.6):
//   IDLE --START--> PRELOAD --> LAUNCH --> RUNNING --quiet--> DONE --START--> RELAUNCH
//   RELAUNCH --> PRELOAD;  RUNNING --panic--> PANICKED
//   {IDLE, RUNNING, DONE, PANICKED} --RESET--> QUIESCE --> RESET --> ZERO --> IDLE
//
// Invariants:
//   1. START is taken only from IDLE or DONE; any other START sets CFG_ERR and changes nothing.
//   2. A refused START (bad NUM_WARPS, or hbm_ready low) never launches: the verdict is latched.
//   3. soc_rst_n asserts only from QUIESCE once every seam, bridge and host window is idle, or
//      from DONE (RELAUNCH), which is already quiesced.
//   4. panic_issue_inhibit stands through PANICKED and QUIESCE and falls as soc_rst_n asserts.
//   5. zero_start fires after soc_rst_n has released; a pulse inside reset would be dropped.
//   6. The slice map is written only in IDLE, so a changed map always rides a reset.
//   7. PANIC_PC reads 0 for an issue-side fault: the pf_* face carries no PC (UNTESTED.md).
module soc_csr #(
    parameter int unsigned NUM_SMS      = 2,
    parameter int unsigned NUM_CHANNELS = 4,
    parameter int unsigned NUM_WARPS    = issue_pkg::NUM_WARPS,
    parameter int unsigned IMEM_WORDS   = 8192,
    parameter int unsigned SMEM_WORDS   = smem_pkg::SIZE_WORDS,
    // §5.6.2 slice-base width (AXI_ADDR_W - 29).
    parameter int unsigned BASE_W       = 5,
    // Consecutive quiet cycles the §6.5 join requires. all_inactive rises at the ECALL's
    // dispatch, before the last store reaches the bus; the window covers work that outlives it.
    parameter int unsigned SETTLE_CYCLES   = 64,
    parameter int unsigned RST_HOLD_CYCLES = 8,
    // ZERO's guard: cycles after the zero_start pulse before the busy bits are trusted to have
    // risen. It covers the pulse's trip out and the busy plane's trip back through soc_top's
    // pipes (LINK_STAGES + 1 each way) plus the sweep's start latency. The default, 7, is the
    // minimum for LINK_STAGES = 2; every composition passes its own value.
    parameter int unsigned ZERO_GUARD_CYCLES = 7,
    // QUIESCE cycles before the sticky timeout bit raises.
    parameter int unsigned QUIESCE_TIMEOUT = 1 << 20
) (
    input  logic                                   clk,
    input  logic                                   rst_n,   // cl power-on reset

    // ---- AXI4-Lite slave (the shell's ocl face) ----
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

    // Platform readiness in: the external memory's initialization-done (STATUS.HBM_READY).
    // Tied 1 wherever the memory behind the §5.6.2 planes needs no initialization.
    input  logic                                   hbm_ready,

    // ---- soc_top control faces out (§6.2's broadcast surface) ----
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

    // Image-load gate out (COMBINATIONAL, to load_bridge): high in IDLE, when loads are legal.
    output logic                                   cfg_allowed,

    // HBM data-window gate out (COMBINATIONAL, to host_data_bridge's admission screen; §6.7):
    // high in IDLE, DONE and PANICKED. Results are read from HBM in DONE and a post-mortem in
    // PANICKED; the reset states are excluded so the §6.6 quiesce waits out a settled window.
    // hbm_port_mux's grant is drain-driven and does not read it (§5.6.2).
    output logic                                   host_allow,

    // Load-bridge error in (REGISTERED pulse: a load while cfg_allowed was low, or naming an
    // out-of-range word). Sets the sticky STATUS.LOAD_ERR bit.
    input  logic                                   load_err_q,

    // §5.6.2 slice map out (quasi-static by the IDLE-only write gate).
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][1:0][BASE_W-1:0] slice_base,

    // ---- Status planes in (soc_top's per-SM exports) ----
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

    // The host data window's drain observable in (§6.7). It joins the quiesce: an AXI operation
    // in flight on real HBM cannot be abandoned.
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

    localparam logic [11:0] REG_CTRL        = 12'h000;
    localparam logic [11:0] REG_STATUS      = 12'h004;
    localparam logic [11:0] REG_NUM_WARPS   = 12'h008;
    localparam logic [11:0] REG_START_PC    = 12'h00C;
    localparam logic [11:0] REG_ARG0        = 12'h020;
    localparam logic [11:0] REG_ARG1        = 12'h024;
    localparam logic [11:0] REG_ARG2        = 12'h028;
    localparam logic [11:0] REG_ARG3        = 12'h02C;
    localparam logic [11:0] REG_ARG4        = 12'h030;
    localparam logic [11:0] REG_ARG5        = 12'h034;
    localparam logic [11:0] REG_PANIC_SM    = 12'h040;
    localparam logic [11:0] REG_PANIC_WARP  = 12'h044;
    localparam logic [11:0] REG_PANIC_PC    = 12'h048;
    localparam logic [11:0] REG_PANIC_CAUSE = 12'h04C;
    localparam logic [11:0] REG_GBAR_READY  = 12'h060;
    localparam logic [11:0] REG_GBAR_CYCLES = 12'h064;
    localparam logic [11:0] REG_CYCLE_LO    = 12'h068;
    localparam logic [11:0] REG_CYCLE_HI    = 12'h06C;
    localparam logic [11:0] REG_ID          = 12'h070;
    localparam logic [11:0] REG_GEOM0       = 12'h074;
    localparam logic [11:0] REG_GEOM1       = 12'h078;
    localparam logic [11:0] REG_GEOM2       = 12'h07C;
    localparam logic [3:0]  REG_SLICE_PAGE  = 4'h1;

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
    localparam int BAD_IDENT  = (((2 * NUM_CHANNELS - 1) >> BASE_W) != 0) ? 1 : 0;
    generate
    if (BAD_WARPS != 0) begin : g_warps_guard
        // NUM_WARPS CSR and lch mask live in one 32-bit register.
        $error("soc_csr: NUM_WARPS must be <= 32");
    end
    if (BAD_SLICES != 0) begin : g_slice_guard
        // The slice window is 0x100..0x1FC — 64 word registers.
        $error("soc_csr: NUM_SMS*NUM_CHANNELS*2 slice registers must fit 64");
    end
    if (BAD_IDENT != 0) begin : g_ident_guard
        $error("soc_csr: the identity slice map's bases (up to 2*NUM_CHANNELS-1) must fit BASE_W");
    end
    endgenerate

    // ---- The state machine ----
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

    // ---- The §6.5 join: SocTopHarness::machine_quiet()'s terms, in hardware ----
    // One substitution: the harness's bus-quiet term is replaced by every bridge's idle (§5.6.2
    // A-I7), which covers the same in-flight traffic from the seam down.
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

    // ---- FSM next-state ----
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
            // Every SM's transport and port seam quiet, and every bridge and the host
            // window idle, so nothing is still travelling toward a bridge when reset lands.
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

    // ---- FSM state and counters ----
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

    // ---- Panic latch: first fault wins; cleared when a reset completes ----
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

    // ---- Control faces out ----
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
    // Tied low: no host register drives the §4.8.1 flush; the reset sequence's soc_rst_n
    // clears what a flush would.
    assign fl_flush            = 1'b0;

    assign cfg_allowed = (state_q == CS_IDLE);
    assign host_allow  = (state_q == CS_IDLE) || (state_q == CS_DONE) ||
                         (state_q == CS_PANICKED);

    // The flat slice file in its (sm, channel, half) structure.
    genvar gr;
    generate
    for (gr = 0; gr < SLICE_REGS; gr++) begin : g_slice_map
        localparam int unsigned GR_S = gr / (NUM_CHANNELS * 2);
        localparam int unsigned GR_C = (gr / 2) % NUM_CHANNELS;
        localparam int unsigned GR_H = gr % 2;
        assign slice_base[GR_S][GR_C][GR_H] = slice_q[gr];
    end
    endgenerate

    // ---- AXI4-Lite slave: one outstanding transaction per direction ----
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
    assign wr_is_ctrl  = (aw_addr_q == REG_CTRL);
    assign wr_is_cfg   = (aw_addr_q == REG_NUM_WARPS) || (aw_addr_q == REG_START_PC) ||
                         ((aw_addr_q >= REG_ARG0) && (aw_addr_q <= REG_ARG5));
    assign wr_is_slice = (aw_addr_q[11:8] == REG_SLICE_PAGE) &&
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
            REG_STATUS:      rd_mux = status_w;
            REG_NUM_WARPS:   rd_mux = num_warps_q;
            REG_START_PC:    rd_mux = start_pc_q;
            REG_ARG0:        rd_mux = args_q[0];
            REG_ARG1:        rd_mux = args_q[1];
            REG_ARG2:        rd_mux = args_q[2];
            REG_ARG3:        rd_mux = args_q[3];
            REG_ARG4:        rd_mux = args_q[4];
            REG_ARG5:        rd_mux = args_q[5];
            REG_PANIC_SM:    rd_mux = {24'd0, panic_sm_q};
            REG_PANIC_WARP:  rd_mux[WARP_W-1:0] = panic_warp_q;
            REG_PANIC_PC:    rd_mux = panic_pc_q;
            REG_PANIC_CAUSE: rd_mux = {28'd0, panic_cause_q};
            REG_GBAR_READY:  rd_mux[NUM_SMS-1:0] = gbar_ready_q;
            REG_GBAR_CYCLES: rd_mux = gbar_cycles_q;
            REG_CYCLE_LO:    rd_mux = cycles_q[31:0];
            REG_CYCLE_HI:    rd_mux = cycles_q[63:32];
            REG_ID:          rd_mux = IDENT;
            REG_GEOM0:       rd_mux = GEOM0;
            REG_GEOM1:       rd_mux = GEOM1;
            REG_GEOM2:       rd_mux = GEOM2;
            default: begin
                if ((s_araddr[11:8] == REG_SLICE_PAGE) &&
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
            // §5.6.2 identity default (spec §6.1.1): PC slice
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
                            REG_NUM_WARPS: num_warps_q <= w_data_q;
                            REG_START_PC:  start_pc_q  <= w_data_q;
                            REG_ARG0:      args_q[0]   <= w_data_q;
                            REG_ARG1:      args_q[1]   <= w_data_q;
                            REG_ARG2:      args_q[2]   <= w_data_q;
                            REG_ARG3:      args_q[3]   <= w_data_q;
                            REG_ARG4:      args_q[4]   <= w_data_q;
                            REG_ARG5:      args_q[5]   <= w_data_q;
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
