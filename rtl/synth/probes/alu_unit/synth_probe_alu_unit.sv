// synth_probe_alu_unit — standalone fit probe for the ALU + local dispatch
// controller (spec §4.5/§4.6): the four-stage 32-lane integer datapath
// (EX0/EX1/EX2/EX3, the unit's divergence ledger D1 + D2) off the dispatch
// face into the §4.7 FIXED_ALU single-entry buffer, plus the EX3
// branch/jump/JOIN resolution cones. The harness itself is schedule-
// agnostic — shift-chain stimulus, an input re-rank, a direct output
// capture rank and a fold — so a change in the DUT's stage count needs no
// change here beyond this description.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE RESOURCES, as design rules: **M10K == 0, MLAB == 0, DSP == 0** —
//      the unit is pure logic (adders and compares are carry chains,
//      shifters are LUT networks; no multiply anywhere) plus the e0/e1/e2
//      ranks, the 1,065-bit result rank, its equally wide skid rank, and
//      the 8-bit JOIN drain state. Any storage block or DSP appearing is
//      behind-the-back inference.
//
//   2. THE ALM COST OF THE LANE DATAPATH, measured not bracketed: 32 x
//      (adder/sub + logic + 3 shifters + the pass select + signed/unsigned
//      compares) into the e1 candidate rank, then 32 x the five-way AND-OR
//      select into the e2 rank, beside the EX3 resolve cones. The standing
//      select-network lesson applies — only a fit prices width.
//
//   3. THE TIMING, as a gate — worst_setup_slack_ns >= 0 at 150 MHz
//      (leaf-unit policy, standard effort). The round history and per-round
//      violator families live in expected.json and the probe-registry rows;
//      the remaining watch classes are EX1's per-band candidate datapath
//      into the e1 rank and EX2's select + taken-mask reduce into the e2
//      rank.
//
// The freeze is REGISTERED backward: wb_stall_q and was_frozen_q arrive
// from the arbiter's flop bank, so both are plain registered inputs here
// and the stimulus flops driving them stand where those replicas stand.
//
// HARNESS SHAPE — the standing probe rules, with an INPUT RE-RANK. The
// stimulus arrives on shift chains (the bundle its own chain, the three
// 1,024-bit data faces disjoint slices of one long chain, so no two faces
// share a source) but every DUT input then launches from a PARALLEL
// re-rank, one register per bit, zero logic between rank and pin: the
// capture-rank idiom applied to the input side. A mid-chain flop's
// placement is pinned by its serial neighbors — a launch topology the real
// machine does not have (the dispatch face's real producers are opcol's
// parallel rank and the GPRF's M10K read-data registers, all freely
// placeable) — and the round-3/4 lead family was exactly that artifact:
// chain-flop launches into the EX1 rank at ~77% interconnect. Sources stay
// independent (each rank bit has its own flop). Every DUT output captures
// DIRECTLY into a register rank, zero logic levels off the pins — the fx
// capture stands where the arbiter's winner mux loads it (so does the fxs
// capture — the skid rank is a winner-mux source too), the rdr capture
// where the frontend's PC register stands. The fold reduces the RANK a
// cycle later.
module synth_probe_alu_unit (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned BUNDLE_W  = dispatch_pkg::BUNDLE_W;    // 128
    localparam int unsigned OPERAND_W = dispatch_pkg::OPERAND_W;   // 1024
    localparam int unsigned WARP_W    = dispatch_pkg::WARP_W;
    localparam int unsigned DEST_W    = dispatch_pkg::DEST_W;
    localparam int unsigned LANES     = dispatch_pkg::LANES;
    localparam int unsigned NWARPS    = dispatch_pkg::NUM_WARPS;
    localparam int unsigned JOIN_N_W  = dispatch_pkg::JOIN_N_W;

    // ---- narrow stimulus: valids, controls, the JOIN face ------------------
    localparam int unsigned F_JN_PC = 0;
    localparam int unsigned F_JN_N  = F_JN_PC + 32;
    localparam int unsigned F_TMROW = F_JN_N + JOIN_N_W;
    localparam int unsigned F_NWARP = F_TMROW + 12;
    localparam int unsigned CTRL_W  = F_NWARP + WARP_W + 1;

    logic [CTRL_W-1:0]   ctrl_q;
    logic [BUNDLE_W-1:0] bundle_q;
    logic                dp_v_q;
    logic                stall_q;
    logic                was_st_q;
    logic                jn_v_q;
    logic [1:0]          jn_out_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q   <= '0;
            bundle_q <= '0;
            dp_v_q   <= 1'b0;
            stall_q  <= 1'b0;
            was_st_q <= 1'b0;
            jn_v_q   <= 1'b0;
            jn_out_q <= 2'b0;
        end else begin
            ctrl_q   <= {ctrl_q[CTRL_W-2:0], din};
            bundle_q <= {bundle_q[BUNDLE_W-2:0], ctrl_q[7]};
            dp_v_q   <= ctrl_q[3] ^ din;
            stall_q  <= ctrl_q[11] ^ din;
            was_st_q <= ctrl_q[13] ^ din;
            jn_v_q   <= ctrl_q[17] ^ din;
            jn_out_q <= {jn_out_q[0], ctrl_q[19] ^ din};
        end
    end

    // ---- wide stimulus: one chain, disjoint slices per data face -----------
    localparam int unsigned D_RS1  = 0;
    localparam int unsigned D_RS2  = D_RS1 + OPERAND_W;
    localparam int unsigned D_TM   = D_RS2 + OPERAND_W;
    localparam int unsigned DATA_W = D_TM + OPERAND_W;             // 3072

    logic [DATA_W-1:0] data_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
        end else begin
            data_q <= {data_q[DATA_W-2:0], ctrl_q[23]};
        end
    end

    // ---- the input re-rank (header note): parallel, freely placeable -------
    // dont_merge is LOAD-BEARING: rank bit i and chain bit i+1 share the
    // same D-input, so without it the fitter merges the rank back into the
    // chain and the DUT launches from mid-chain flops again (the P25
    // round-4 harness class — proven by the round-5 harvest, which measured
    // bit-identically to round 4 with every launch still a chain flop).
    (* dont_merge *) logic [BUNDLE_W-1:0] bundle_r_q;
    (* dont_merge *) logic [DATA_W-1:0]   data_r_q;
    (* dont_merge *) logic [31:0]         jn_pc_r_q;
    (* dont_merge *) logic [JOIN_N_W-1:0] jn_n_r_q;
    (* dont_merge *) logic [11:0]         tmrow_r_q;
    (* dont_merge *) logic [WARP_W:0]     nwarps_r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            bundle_r_q <= '0;
            data_r_q   <= '0;
            jn_pc_r_q  <= '0;
            jn_n_r_q   <= '0;
            tmrow_r_q  <= '0;
            nwarps_r_q <= '0;
        end else begin
            bundle_r_q <= bundle_q;
            data_r_q   <= data_q;
            jn_pc_r_q  <= ctrl_q[F_JN_PC +: 32];
            jn_n_r_q   <= ctrl_q[F_JN_N +: JOIN_N_W];
            tmrow_r_q  <= ctrl_q[F_TMROW +: 12];
            nwarps_r_q <= ctrl_q[F_NWARP +: WARP_W + 1];
        end
    end

    // ---- DUT ---------------------------------------------------------------
    logic                 tm_req;
    logic [11:0]          tm_req_row;
    logic                 rdr_valid;
    logic [WARP_W-1:0]    rdr_warp;
    logic [31:0]          rdr_target;
    logic [NWARPS-1:0]    bs_clear;
    logic                 dv_push;
    logic [WARP_W-1:0]    dv_push_warp;
    logic [31:0]          dv_push_other_pc;
    logic [LANES-1:0]     dv_push_other_mask;
    logic [LANES-1:0]     dv_push_restore_mask;
    logic                 fx_valid_q;
    logic [WARP_W-1:0]    fx_warp_q;
    logic [DEST_W-1:0]    fx_dest_q;
    logic [LANES-1:0]     fx_mask_q;
    logic [OPERAND_W-1:0] fx_data_q;
    logic                 fxs_valid_q;
    logic [WARP_W-1:0]    fxs_warp_q;
    logic [DEST_W-1:0]    fxs_dest_q;
    logic [LANES-1:0]     fxs_mask_q;
    logic [OPERAND_W-1:0] fxs_data_q;

    alu_unit u_alu (
        .clk           (clk),
        .rst_n         (rst_n),
        .dp_valid_q    (dp_v_q),
        .dp_bundle_q   (dispatch_pkg::dispatch_bundle_t'(bundle_r_q)),
        .dp_rs1_q      (data_r_q[D_RS1 +: OPERAND_W]),
        .dp_rs2_q      (data_r_q[D_RS2 +: OPERAND_W]),
        .jn_valid      (jn_v_q),
        .jn_outcome    (dispatch_pkg::alu_join_e'(jn_out_q)),
        .jn_next_pc    (jn_pc_r_q),
        .jn_drain_n    (jn_n_r_q),
        .tmrow_dp_q    (tmrow_r_q),
        .nwarps_q      (nwarps_r_q),
        .tm_req        (tm_req),
        .tm_req_row    (tm_req_row),
        .tm_row        (data_r_q[D_TM +: OPERAND_W]),
        .rdr_valid     (rdr_valid),
        .rdr_warp      (rdr_warp),
        .rdr_target    (rdr_target),
        .bs_clear      (bs_clear),
        .dv_push       (dv_push),
        .dv_push_warp  (dv_push_warp),
        .dv_push_other_pc     (dv_push_other_pc),
        .dv_push_other_mask   (dv_push_other_mask),
        .dv_push_restore_mask (dv_push_restore_mask),
        .fx_valid_q    (fx_valid_q),
        .fx_warp_q     (fx_warp_q),
        .fx_dest_q     (fx_dest_q),
        .fx_mask_q     (fx_mask_q),
        .fx_data_q     (fx_data_q),
        .fxs_valid_q   (fxs_valid_q),
        .fxs_warp_q    (fxs_warp_q),
        .fxs_dest_q    (fxs_dest_q),
        .fxs_mask_q    (fxs_mask_q),
        .fxs_data_q    (fxs_data_q),
        .wb_stall_q    (stall_q),
        .was_frozen_q  (was_st_q)
    );

    // ---- output capture rank -----------------------------------------------
    // Every DUT output captures directly into a register rank, zero logic
    // levels off the pins (header note): the combinational resolve cones
    // land where their real consumers' registers stand, and the already-
    // registered fx and fxs faces each pay one passthrough rank (the P34
    // honest-harness idiom, uniform across probes).
    localparam int unsigned CAP_W = 1 + 12
                                  + 1 + WARP_W + 32
                                  + NWARPS
                                  + 1 + WARP_W + 32 + LANES + LANES
                                  + 2 * (1 + WARP_W + DEST_W + LANES
                                         + OPERAND_W);
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {tm_req, tm_req_row,
                          rdr_valid, rdr_warp, rdr_target,
                          bs_clear,
                          dv_push, dv_push_warp, dv_push_other_pc,
                          dv_push_other_mask, dv_push_restore_mask,
                          fx_valid_q, fx_warp_q, fx_dest_q, fx_mask_q,
                          fx_data_q,
                          fxs_valid_q, fxs_warp_q, fxs_dest_q, fxs_mask_q,
                          fxs_data_q};
        end
    end

    // ---- output fold -------------------------------------------------------
    localparam int unsigned FOLD_SRC_W  = CAP_W;
    localparam int unsigned FOLD_PARTS  = 8;
    localparam int unsigned FOLD_PART_W = (FOLD_SRC_W + FOLD_PARTS - 1)
                                          / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - FOLD_SRC_W){1'b0}}, out_cap_q};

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
