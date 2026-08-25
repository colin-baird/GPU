// synth_probe_reconv_stack — standalone fit probe for the §2.6 warp-divergence
// state block: the per-warp active mask, armed rpc and parked-group stack, with
// its eight per-warp MLAB arrays and the two-deep flop cache over them.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE STORAGE MAPPING, which is the whole reason the unit is shaped the
//      way it is: mlab == 56, m10k == 0, dsp == 0. The MLAB count is
//      DERIVED, never measured — `prim_ram_mlab`'s rule gives
//      ceil(134/20) x ceil(32/32) = 7 blocks per warp x 8 warps = 56 — and
//      the derivation has a specific way of being wrong that this probe is
//      the only thing that can catch: eight separate 32-deep instances is
//      exactly the shape a fitter might try to consolidate, and any M10K
//      appearing means it consolidated them into block RAM behind the
//      design's back (rule 2), taking the per-warp independence the whole
//      contention argument rests on with it. A count BELOW 56 is equally a
//      finding: it would mean the arrays packed across warps, which is the
//      same loss by another route.
//
//   2. THE FABRIC PRICE, measured not bracketed: the two-deep cache is
//      8 x 2 x 134 = 2,144 flops, plus the masks (256), the armed slots
//      (264), the pointers and run counters (~96), the walk state (~312)
//      and the three ALU shadow ranks (~108) — ~3.2 K of state before the
//      harness, with the per-warp step decode and the answer path on top.
//      No prediction is recorded for ALM: nothing in this tree has priced a
//      structure of this shape, and the standing lesson is that only a fit
//      prices width.
//
//   3. THE TIMING, as a gate — worst_setup_slack_ns >= 0 at 150 MHz
//      (leaf-unit policy, standard effort). Pre-registered watch classes,
//      in the order they are expected to bind:
//
//      (a) THE ANSWER PATH, and the reason to expect it first. The JOIN
//          outcome is a COMBINATIONAL function of the resolving warp's
//          cached pair, and it starts with an 8:1 select on `s2_warp_q`
//          over 8 x 2 x 134 bits of cache before any of the work: the
//          selected pair's two 32-bit rpc compares against `s2_pc_q`, the
//          two zero-tests on `other_mask`, the run compare, the outcome
//          select, and a 32-bit `jn_next_pc` mux — all landing on
//          `alu_unit`'s EX3 rank in the same cycle. The warp select is the
//          part with no schedule-free answer if it binds, since the warp id
//          is not known earlier than the resolve.
//      (b) THE PER-WARP STEP DECODE into the MLAB write ports: the step
//          choice (push / switch / pop) into `mem_wen` and the address
//          arithmetic (`sp-1`, `sp-2`, the deflected refill address), eight
//          copies wide.
//      (c) THE REFILL PATH, which is the one cone the ASYNCHRONOUS read puts
//          in a cycle rather than behind a register: `sp_q` -> the refill
//          address -> the MLAB's combinational read -> `nxt_q`. It is a
//          flop-to-flop cycle with a LUTRAM read in the middle, and it is
//          the price paid for having no refill latency to hide.
//
// The freeze is REGISTERED backward: wb_stall_q and was_frozen_q arrive from
// the arbiter's flop bank, so both are plain registered inputs here and the
// stimulus flops driving them stand where those replicas stand.
//
// HARNESS SHAPE — the standing probe rules (the P35 idiom): shift-chain
// stimulus, a dont_merge input re-rank (parallel, freely placeable launches —
// the real faces are the scheduler's ACT rank and opcol's dispatch rank), a
// direct output capture rank (zero logic off the pins), and a two-level fold.
//
// ONE HARNESS CAVEAT worth reading before the ALM number is quoted anywhere:
// `mask_q` alone is 256 output bits and the capture rank takes all of them, so
// this probe's harness is a larger fraction of the whole than a narrow unit's.
// Subtract by entity from the Fitter Resource Utilization by Entity table
// before quoting the unit's own price.
module synth_probe_reconv_stack (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned BUNDLE_W  = dispatch_pkg::BUNDLE_W;    // 128
    localparam int unsigned WARP_W    = dispatch_pkg::WARP_W;
    localparam int unsigned LANES     = dispatch_pkg::LANES;
    localparam int unsigned JOIN_N_W  = dispatch_pkg::JOIN_N_W;
    localparam int unsigned NW        = dispatch_pkg::NUM_WARPS;

    // ---- narrow stimulus: one control chain, disjoint slices per field -----
    localparam int unsigned F_LCHW  = 0;
    localparam int unsigned F_ARW   = F_LCHW + NW;
    localparam int unsigned F_PUSHW = F_ARW  + WARP_W;
    localparam int unsigned CTRL_W  = F_PUSHW + WARP_W;            // 14

    logic [CTRL_W-1:0] ctrl_q;

    // The single-bit faces launch in PARALLEL off the chain (the P35/P40
    // idiom): each is its own flop with a distinct D-function, never a chain
    // member, so a valid and its payload are independently placeable.
    logic lch_v_q;
    logic ar_v_q;
    logic ar_set_q;
    logic ar_hold_q;
    logic dp_v_q;
    logic dv_push_q;
    logic stall_q;
    logic wass_q;
    logic rdrb_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q    <= '0;
            lch_v_q   <= 1'b0;
            ar_v_q    <= 1'b0;
            ar_set_q  <= 1'b0;
            ar_hold_q <= 1'b0;
            dp_v_q    <= 1'b0;
            dv_push_q <= 1'b0;
            stall_q   <= 1'b0;
            wass_q    <= 1'b0;
            rdrb_q    <= 1'b0;
        end else begin
            ctrl_q    <= {ctrl_q[CTRL_W-2:0], din};
            lch_v_q   <= ctrl_q[0]  ^ din;
            ar_v_q    <= ctrl_q[2]  ^ din;
            ar_set_q  <= ctrl_q[3]  ^ din;
            ar_hold_q <= ctrl_q[4]  ^ din;
            dp_v_q    <= ctrl_q[6]  ^ din;
            dv_push_q <= ctrl_q[8]  ^ din;
            stall_q   <= ctrl_q[10] ^ din;
            wass_q    <= ctrl_q[12] ^ din;
            rdrb_q    <= ctrl_q[1]  ^ din;
        end
    end

    // ---- wide stimulus: one chain, disjoint slices per wide face -----------
    localparam int unsigned D_BUN  = 0;
    localparam int unsigned D_ARPC = D_BUN  + BUNDLE_W;
    localparam int unsigned D_ARIM = D_ARPC + 32;
    localparam int unsigned D_OPC  = D_ARIM + 32;
    localparam int unsigned D_OMSK = D_OPC  + 32;
    localparam int unsigned D_RMSK = D_OMSK + LANES;
    localparam int unsigned DATA_W = D_RMSK + LANES;               // 288

    logic [DATA_W-1:0] data_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
        end else begin
            data_q <= {data_q[DATA_W-2:0], ctrl_q[CTRL_W-1]};
        end
    end

    // ---- the input re-rank: parallel, freely placeable ----------------------
    // dont_merge is LOAD-BEARING: rank bit i and chain bit i+1 share the same
    // D-input, so without it the fitter merges the rank back into the chain and
    // the DUT launches from mid-chain flops (the P25/P35 harness class).
    (* dont_merge *) logic [CTRL_W-1:0] ctrl_r_q;
    (* dont_merge *) logic [DATA_W-1:0] data_r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_r_q <= '0;
            data_r_q <= '0;
        end else begin
            ctrl_r_q <= ctrl_q;
            data_r_q <= data_q;
        end
    end

    // ---- DUT ---------------------------------------------------------------
    logic                          jn_valid;
    dispatch_pkg::alu_join_e       jn_outcome;
    logic [31:0]                   jn_next_pc;
    logic [JOIN_N_W-1:0]           jn_drain_n;
    logic [NW-1:0][LANES-1:0]      mask_q;
    logic [NW-1:0]                 rc_hold;
    logic [NW-1:0]                 rc_clear;
    logic                          rdr_valid;
    logic [WARP_W-1:0]             rdr_warp;
    logic [31:0]                   rdr_target;
    logic                          pn_valid;
    logic [WARP_W-1:0]             pn_warp;
    logic [31:0]                   pn_pc;
    logic [3:0]                    pn_cause;

    reconv_stack #(
        .NUM_WARPS (NW),
        .DEPTH     (32)
    ) u_rs (
        .clk                  (clk),
        .rst_n                (rst_n),
        .lch_valid            (lch_v_q),
        .lch_warps            (ctrl_r_q[F_LCHW +: NW]),
        .ar_valid             (ar_v_q),
        .ar_warp              (ctrl_r_q[F_ARW +: WARP_W]),
        .ar_setrpc            (ar_set_q),
        .ar_hold              (ar_hold_q),
        .ar_pc                (data_r_q[D_ARPC +: 32]),
        .ar_imm               (data_r_q[D_ARIM +: 32]),
        .dp_valid_q           (dp_v_q),
        .dp_bundle_q          (dispatch_pkg::dispatch_bundle_t'(
                                   data_r_q[D_BUN +: BUNDLE_W])),
        .wb_stall_q           (stall_q),
        .was_frozen_q         (wass_q),
        .dv_push              (dv_push_q),
        .dv_push_warp         (ctrl_r_q[F_PUSHW +: WARP_W]),
        .dv_push_other_pc     (data_r_q[D_OPC  +: 32]),
        .dv_push_other_mask   (data_r_q[D_OMSK +: LANES]),
        .dv_push_restore_mask (data_r_q[D_RMSK +: LANES]),
        .rdr_busy             (rdrb_q),
        .jn_valid             (jn_valid),
        .jn_outcome           (jn_outcome),
        .jn_next_pc           (jn_next_pc),
        .jn_drain_n           (jn_drain_n),
        .mask_q               (mask_q),
        .rc_hold              (rc_hold),
        .rc_clear             (rc_clear),
        .rdr_valid            (rdr_valid),
        .rdr_warp             (rdr_warp),
        .rdr_target           (rdr_target),
        .pn_valid             (pn_valid),
        .pn_warp              (pn_warp),
        .pn_pc                (pn_pc),
        .pn_cause             (pn_cause)
    );

    // ---- output capture rank + fold ----------------------------------------
    // Direct capture, zero logic off the pins: the JOIN answer stands where
    // alu_unit's EX3 rank reads it, and the mask where the scheduler's SELECT
    // rank copies it.
    localparam int unsigned CAP_W = 1 + 2 + 32 + JOIN_N_W    // the JOIN answer
                                  + NW * LANES               // the masks
                                  + NW + NW                  // rc_hold/rc_clear
                                  + 1 + WARP_W + 32          // the D1 redirect
                                  + 1 + WARP_W + 32 + 4;     // the panic face
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {jn_valid, 2'(jn_outcome), jn_next_pc, jn_drain_n,
                          mask_q,
                          rc_hold, rc_clear,
                          rdr_valid, rdr_warp, rdr_target,
                          pn_valid, pn_warp, pn_pc, pn_cause};
        end
    end

    localparam int unsigned FOLD_PARTS  = 8;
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
