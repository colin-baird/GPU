// multiply_unit -- the NUM_LANES-lane RV32M multiply unit (MUL/MULH/MULHSU/MULHU) and its
// dispatch controller: a warp drains through it in GROUPS = LANES/NUM_LANES lane-groups.
//
// Spec: §4.5 (MULTIPLY encoding, self-select), §4.6 (narrow datapath and group drain),
// §4.7 (FIXED_MUL writeback client, registered stall, skid face), §4.3 (unit-busy spacing).
// Sim mirror: timing/multiply_unit.cpp (MultiplyUnit).
//
// Ports:
//   dp_*             REGISTERED forward in: opcol's sideband rank and the GPRF read-data
//                    registers; the producers hold them through a freeze.
//   fx_*             COMBINATIONAL forward out: the selected face, one 2:1 select between
//                    local flops; the arbiter's take is a pure read, so there is no take pin.
//   wb_stall_q       REGISTERED backward in: wb_arbiter's stall; high means this cycle's
//                    edge is frozen.
//   wb_stall_skid_q  REGISTERED backward in: WB_SKID_REPL copies of wb_stall_q, one per
//                    lane band of the fx_mask/fx_data selects.
//
// Schedule: accept (the FEED cycle of group 0) at N+4, N being the issue stage's evaluate
// cycle; group g feeds during N+4+g, passes the three prim_mult33_s_p3 registers and enters
// the result rank at the end of N+7+g; fx_* presents at N + issue_pkg::WB_OFF_MULTIPLY
// (STAGES 4 + 4 + GROUPS - 1), where the arbiter takes it.
//
// Parameters: NUM_LANES divides LANES with GROUPS >= 2 (the warp-wide shape is out of scope).
//
// Invariants:
//   1. Acts iff dp_valid_q and unit == UNIT_MULTIPLY; accepts are GROUPS cycles apart (§4.3).
//   2. A frozen cycle holds every rank; no once-per-op side effect, so no dedup rank.
//   3. An op with !has_rd or rd == x0 drains normally but never raises fx_valid_q.
//   4. fx_valid_q is high for exactly one unfrozen cycle per writing op.
//   5. The skid rank is the result rank one unfrozen edge behind.
//   6. Panic-drain occupancy (§4.5) is dr_act_q, s1..s3_v_q, fx_valid_q or fxs_valid_q.
module multiply_unit #(
    parameter int unsigned NUM_LANES = 4   // num_multiply_lanes (spec §4.6)
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // Dispatch face in (REGISTERED forward, §4.4/§4.5).
    input  logic                                   dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs1_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs2_q,

    // §4.7 FIXED_MUL client face out (wb_arbiter's fx_*[FIXED_MUL] slice): the skid rank
    // while this cycle is frozen, the result rank otherwise.
    output logic                                   fx_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        fx_warp,
    output logic [dispatch_pkg::DEST_W-1:0]        fx_dest,
    output logic [dispatch_pkg::LANES-1:0]         fx_mask,
    output logic [dispatch_pkg::OPERAND_W-1:0]     fx_data,

    // §4.7 registered writeback stall: high = this cycle's edge is frozen.
    input  logic                                   wb_stall_q,
    // Copies of wb_stall_q, one per LANES/WB_SKID_REPL-lane band of the fx_mask/fx_data
    // selects; equal to wb_stall_q on every cycle.
    input  logic [dispatch_pkg::WB_SKID_REPL-1:0]  wb_stall_skid_q
);

    // Geometry aliases (no import: rtl_coding_standard.md § Imports).
    localparam int unsigned LANES      = dispatch_pkg::LANES;
    localparam int unsigned WORD_W     = dispatch_pkg::WORD_W;
    localparam int unsigned WARP_W     = dispatch_pkg::WARP_W;
    localparam int unsigned DEST_W     = dispatch_pkg::DEST_W;
    localparam int unsigned OPERAND_W  = dispatch_pkg::OPERAND_W;
    localparam int unsigned GROUPS     = LANES / NUM_LANES;
    localparam int unsigned GRP_DATA_W = NUM_LANES * WORD_W;

    // Drain-cursor start: group 1, since group 0 feeds straight off the face.
    localparam logic [GROUPS-1:0] GRP1_OH = {{(GROUPS-2){1'b0}}, 1'b1, 1'b0};

    // ==== Face decode: FEED of group 0, N+4

    // Unconditional accept (no backpressure); an unspaced accept would clobber the drain.
    logic take;
    assign take = dp_valid_q
               && (dp_bundle_q.unit == dispatch_pkg::UNIT_MULTIPLY);

    // §4.5 MULTIPLY op encoding: op[1:0] is the product variant.
    logic [1:0] face_v;
    logic       face_a_sgn;   // rs1 extends signed (all but MULHU)
    logic       face_b_sgn;   // rs2 extends signed (MUL, MULH)
    logic       face_high;    // take the high product word (all but MUL)
    assign face_v     = dp_bundle_q.op[1:0];
    assign face_a_sgn = face_v != dispatch_pkg::MUL_V_MULHU;
    assign face_b_sgn = (face_v == dispatch_pkg::MUL_V_MUL)
                     || (face_v == dispatch_pkg::MUL_V_MULH);
    assign face_high  = face_v != dispatch_pkg::MUL_V_MUL;

    logic face_wb;
    assign face_wb = dp_bundle_q.has_rd && (dp_bundle_q.rd != 5'd0);

    // ==== Capture rank and drain cursor, N+4

    logic                dr_act_q;
    logic [GROUPS-1:0]   dr_oh_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dr_act_q <= 1'b0;
            dr_oh_q  <= '0;
        end else if (!wb_stall_q) begin
            if (take) begin
                dr_act_q <= 1'b1;
                dr_oh_q  <= GRP1_OH;
            end else if (dr_act_q) begin
                dr_oh_q <= {dr_oh_q[GROUPS-2:0], 1'b0};
                if (dr_oh_q[GROUPS-1]) begin
                    dr_act_q <= 1'b0;
                end
            end
        end
    end

    // The op sideband captured at the face.
    // no-reset: consumed only while dr_act_q (reset) drains, and via the
    // cs1/cs2 ranks qualified by the s1/s2 shadow valids (reset).
    logic                 cap_a_sgn_q;
    logic                 cap_b_sgn_q;
    logic                 cap_high_q;
    logic [WARP_W-1:0]    cap_warp_q;
    logic [DEST_W-1:0]    cap_dest_q;
    logic [LANES-1:0]     cap_mask_q;
    logic                 cap_wb_q;
    always_ff @(posedge clk) begin
        if (!wb_stall_q && take) begin
            cap_a_sgn_q <= face_a_sgn;
            cap_b_sgn_q <= face_b_sgn;
            cap_high_q  <= face_high;
            cap_warp_q  <= dp_bundle_q.warp;
            cap_dest_q  <= dp_bundle_q.rd;
            cap_mask_q  <= dp_bundle_q.active_mask;
            cap_wb_q    <= face_wb;
        end
    end

    // Operand shift ranks, group-major: position k holds the group that feeds k+1 cycles
    // after the face (group 0 is never stored). Every unfrozen edge without a take shifts one
    // group toward position 0 and the top position holds, so group g stands at position 0
    // during the g-th cycle after the face and each flop's input is its neighbour or the face.
    // no-reset: consumed only while dr_act_q (reset) drains, always loaded
    // at the face that raised it.
    logic [GROUPS-2:0][GRP_DATA_W-1:0] sh_a_q;
    logic [GROUPS-2:0][GRP_DATA_W-1:0] sh_b_q;
    always_ff @(posedge clk) begin
        if (!wb_stall_q) begin
            for (int unsigned k = 0; k < GROUPS - 1; k++) begin
                if (take) begin
                    sh_a_q[k] <= dp_rs1_q[(k+1)*GRP_DATA_W +: GRP_DATA_W];
                    sh_b_q[k] <= dp_rs2_q[(k+1)*GRP_DATA_W +: GRP_DATA_W];
                end else if (k < GROUPS - 2) begin
                    sh_a_q[k] <= sh_a_q[k+1];
                    sh_b_q[k] <= sh_b_q[k+1];
                end
            end
        end
    end

    // ==== FEED: face group 0 at N+4, else shift-rank position 0 at N+4+g

    logic                  feed_v;
    logic                  feed_last;
    logic                  feed_high;
    logic                  feed_a_sgn;
    logic                  feed_b_sgn;
    logic [GRP_DATA_W-1:0] feed_a;
    logic [GRP_DATA_W-1:0] feed_b;

    always_comb begin
        feed_v      = take || dr_act_q;
        feed_last   = !take && dr_act_q && dr_oh_q[GROUPS-1];
        feed_high   = take ? face_high  : cap_high_q;
        feed_a_sgn  = take ? face_a_sgn : cap_a_sgn_q;
        feed_b_sgn  = take ? face_b_sgn : cap_b_sgn_q;
        feed_a      = take ? dp_rs1_q[0 +: GRP_DATA_W] : sh_a_q[0];
        feed_b      = take ? dp_rs2_q[0 +: GRP_DATA_W] : sh_b_q[0];
    end

    // ==== MULT: the NUM_LANES multiplier pipelines and their shadow, N+5+g .. N+7+g

    // Each operand is extended into bit 32 per the variant, so one signed 33x33 multiply serves
    // all four products; the 66-bit product's top two bits are unreachable.
    logic [NUM_LANES*66-1:0] lane_p;
    genvar gl;
    generate
    for (gl = 0; gl < NUM_LANES; gl++) begin : g_lane
        logic [WORD_W-1:0]  a_w;
        logic [WORD_W-1:0]  b_w;
        logic signed [32:0] a_ext;
        logic signed [32:0] b_ext;
        assign a_w   = feed_a[gl*WORD_W +: WORD_W];
        assign b_w   = feed_b[gl*WORD_W +: WORD_W];
        assign a_ext = {feed_a_sgn && a_w[WORD_W-1], a_w};
        assign b_ext = {feed_b_sgn && b_w[WORD_W-1], b_w};

        logic signed [65:0] p_ext;
        prim_mult33_s_p3 u_mult (
            .clk (clk),
            .en  (!wb_stall_q),
            .a   (a_ext),
            .b   (b_ext),
            .p   (p_ext)
        );
        assign lane_p[gl*66 +: 66] = $unsigned(p_ext);
    end
    endgenerate

    // Shadow of the wrapper's three register stages: whether a group sits at each stage, and
    // the op controls its landing needs (no group identity: the result rank shifts).
    logic              s1_v_q;
    logic              s2_v_q;
    logic              s3_v_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            s1_v_q <= 1'b0;
            s2_v_q <= 1'b0;
            s3_v_q <= 1'b0;
        end else if (!wb_stall_q) begin
            s1_v_q <= feed_v;
            s2_v_q <= s1_v_q;
            s3_v_q <= s2_v_q;
        end
    end

    // no-reset: qualified by s1_v_q/s2_v_q/s3_v_q (reset) at every consumer.
    logic              s1_last_q;
    logic              s2_last_q;
    logic              s3_last_q;
    logic              s1_high_q;
    logic              s2_high_q;
    logic              s3_high_q;
    always_ff @(posedge clk) begin
        if (!wb_stall_q) begin
            s1_last_q <= feed_last;
            s1_high_q <= feed_high;
            s2_last_q <= s1_last_q;
            s2_high_q <= s1_high_q;
            s3_last_q <= s2_last_q;
            s3_high_q <= s2_high_q;
        end
    end

    // Completing-op sideband, delayed beside the last group; the cap_* rank may be overwritten
    // by the next accept one cycle after the last feed, so it cannot be read at the landing.
    // no-reset: cs1 is qualified by s1_v_q && s1_last_q, cs2 by
    // s2_v_q && s2_last_q, cs3 by s3_v_q && s3_last_q (all reset-qualified
    // shadows).
    logic [WARP_W-1:0] cs1_warp_q;
    logic [DEST_W-1:0] cs1_dest_q;
    logic [LANES-1:0]  cs1_mask_q;
    logic              cs1_wb_q;
    logic [WARP_W-1:0] cs2_warp_q;
    logic [DEST_W-1:0] cs2_dest_q;
    logic [LANES-1:0]  cs2_mask_q;
    logic              cs2_wb_q;
    logic [WARP_W-1:0] cs3_warp_q;
    logic [DEST_W-1:0] cs3_dest_q;
    logic [LANES-1:0]  cs3_mask_q;
    logic              cs3_wb_q;
    always_ff @(posedge clk) begin
        if (!wb_stall_q) begin
            if (feed_v && feed_last) begin
                cs1_warp_q <= cap_warp_q;
                cs1_dest_q <= cap_dest_q;
                cs1_mask_q <= cap_mask_q;
                cs1_wb_q   <= cap_wb_q;
            end
            if (s1_v_q && s1_last_q) begin
                cs2_warp_q <= cs1_warp_q;
                cs2_dest_q <= cs1_dest_q;
                cs2_mask_q <= cs1_mask_q;
                cs2_wb_q   <= cs1_wb_q;
            end
            if (s2_v_q && s2_last_q) begin
                cs3_warp_q <= cs2_warp_q;
                cs3_dest_q <= cs2_dest_q;
                cs3_mask_q <= cs2_mask_q;
                cs3_wb_q   <= cs2_wb_q;
            end
        end
    end

    // ==== COLLECT: the §4.7 FIXED_MUL result rank, end of N+7+g

    // The landing group's result words: high or low product word per lane.
    logic [GRP_DATA_W-1:0] col_data;
    always_comb begin
        for (int unsigned l = 0; l < NUM_LANES; l++) begin
            col_data[l*WORD_W +: WORD_W] =
                s3_high_q ? lane_p[l*66 + 32 +: WORD_W]
                          : lane_p[l*66 +: WORD_W];
        end
    end

    logic                 fx_valid_q;
    logic [WARP_W-1:0]    fx_warp_q;
    logic [DEST_W-1:0]    fx_dest_q;
    logic [LANES-1:0]     fx_mask_q;
    logic [OPERAND_W-1:0] fx_data_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fx_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            // High for one unfrozen cycle; an x0-destined op lands data but never raises valid.
            fx_valid_q <= s3_v_q && s3_last_q && cs3_wb_q;
        end
    end

    // no-reset: consumed only while fx_valid_q (reset) is high, after every slice has landed.
    // Result shift rank: a landing enters at the top group position and the rest shift down,
    // so after GROUPS consecutive unfrozen landings group g stands at lane-major position g.
    always_ff @(posedge clk) begin
        if (!wb_stall_q) begin
            if (s3_v_q) begin
                for (int unsigned g = 0; g < GROUPS; g++) begin
                    if (g == GROUPS - 1) begin
                        fx_data_q[g*GRP_DATA_W +: GRP_DATA_W] <= col_data;
                    end else begin
                        fx_data_q[g*GRP_DATA_W +: GRP_DATA_W]
                            <= fx_data_q[(g+1)*GRP_DATA_W +: GRP_DATA_W];
                    end
                end
            end
            if (s3_v_q && s3_last_q) begin
                fx_warp_q <= cs3_warp_q;
                fx_dest_q <= cs3_dest_q;
                fx_mask_q <= cs3_mask_q;
            end
        end
    end

    // ==== §4.7 skid rank: the result rank one unfrozen edge behind

    // On a frozen cycle this holds what the result rank presented the cycle before, the entry
    // the freeze preempted. fxs_valid_q && fx_valid_q is not expected at the GROUPS-cycle
    // spacing (tb_multiply_unit checks it); the face select is defined either way.
    logic                 fxs_valid_q;
    logic [WARP_W-1:0]    fxs_warp_q;
    logic [DEST_W-1:0]    fxs_dest_q;
    logic [LANES-1:0]     fxs_mask_q;
    logic [OPERAND_W-1:0] fxs_data_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fxs_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            fxs_valid_q <= fx_valid_q;
        end
    end

    // no-reset: the skid payload is only consumed while fxs_valid_q (reset)
    // is high, and it is written on the same edge that raises it.
    always_ff @(posedge clk) begin
        if (!wb_stall_q) begin
            if (fx_valid_q) begin
                fxs_warp_q <= fx_warp_q;
                fxs_dest_q <= fx_dest_q;
                fxs_mask_q <= fx_mask_q;
                fxs_data_q <= fx_data_q;
            end
        end
    end

    // Presented face. Kept so the 2:1 select stays beside its two ranks instead of folding
    // into the arbiter's winner mux.
    (* keep = 1, dont_touch = "yes" *) logic                               fx_valid_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::WARP_W-1:0]    fx_warp_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::DEST_W-1:0]    fx_dest_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::LANES-1:0]     fx_mask_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::OPERAND_W-1:0] fx_data_x;
    assign fx_valid_x = wb_stall_q ? fxs_valid_q : fx_valid_q;
    assign fx_warp_x  = wb_stall_q ? fxs_warp_q  : fx_warp_q;
    assign fx_dest_x  = wb_stall_q ? fxs_dest_q  : fx_dest_q;
    // The wide selects read one skid replica per band.
    assign fx_mask_x = dispatch_pkg::wb_skid_mask(wb_stall_skid_q, fxs_mask_q, fx_mask_q);
    assign fx_data_x = dispatch_pkg::wb_skid_data(wb_stall_skid_q, fxs_data_q, fx_data_q);
    assign fx_valid = fx_valid_x;
    assign fx_warp  = fx_warp_x;
    assign fx_dest  = fx_dest_x;
    assign fx_mask  = fx_mask_x;
    assign fx_data  = fx_data_x;

    // Unused: rs1/rs2 addresses (the operands arrive as dp_rs1_q/dp_rs2_q), pc, imm and
    // op[9:2] (nothing for MULTIPLY, §4.5), and the unreachable product bits.
    logic [2*NUM_LANES-1:0] lane_p_hi;
    genvar gu;
    generate
    for (gu = 0; gu < NUM_LANES; gu++) begin : g_unused
        assign lane_p_hi[gu*2 +: 2] = lane_p[gu*66 + 64 +: 2];
    end
    endgenerate
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.pc, dp_bundle_q.imm,
                             dp_bundle_q.op[9:2], dp_bundle_q.rs1,
                             dp_bundle_q.rs2, lane_p_hi};

endmodule
