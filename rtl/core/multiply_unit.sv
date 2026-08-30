// multiply_unit — the scalar multiply unit and its local dispatch controller
// (spec §4.5/§4.6): the NUM_LANES-lane pipelined RV32M product datapath
// (MUL/MULH/MULHSU/MULHU — MULTIPLY is GPRF-MUL-only, §2.1) and the §4.7
// FIXED_MUL writeback client. One module is both the unit and its dispatch
// controller: the lane front end holds exactly one op while the warp drains
// through in GROUPS = LANES/NUM_LANES lane-groups, so the controller is the
// drain cursor plus the single-entry result buffer. Sim mirror:
// timing/multiply_unit.cpp (MultiplyUnit).
//
// STRUCTURE — GROUP DRAIN + FOUR PIPELINE STAGES (iteration latency
// GROUPS: the scheduler's §4.3 unit-busy countdown spaces MULTIPLY issues
// GROUPS cycles apart; there is no accept backpressure and accept is
// unconditional — an unspaced accept, impossible from the integrated
// scheduler, would clobber the drain exactly as the sim's accept() would).
//   FEED — the face cycle presents lane-group 0 straight off the dispatch
//     face into the lane multipliers' operand registers and captures the
//     remaining groups + the op sideband: the operands land GROUP-MAJOR in
//     the sh_* SHIFT RANKS (position k holds group k+1), and every later
//     cycle the ranks shift one group toward position 0, so the drain reads
//     position 0 straight into the lane operand registers — no group select
//     stands between the captured operands and the multipliers, and every
//     rank flop's only data input is its group-neighbour (or the face). The
//     drain cursor marks only the last group. Each lane operand is extended
//     into bit 32 per the op variant (§4.5 encoding: MUL/MULH signed, MULHSU
//     rs1 signed x rs2 unsigned, MULHU unsigned) — one signed 33x33 multiply
//     serves all four products.
//   MULT — the three prim_mult33_s_p3 register stages (operand registers
//     into the DSP input banks, partial-product registers into the DSP
//     pipeline banks, and the fabric combined-product register that gives
//     the 3-block partial combine its own cycle — the P36 round-1
//     violator family).
//   COLLECT — the §4.7 result rank is the mirror shift rank: each landing
//     group's high-or-low product words enter at the TOP group position
//     while the rank shifts one group down, so after the GROUPS consecutive
//     landings group g stands at lane-major position g with no per-group
//     write enables or landing-data fan-out; the last group's landing marks
//     the buffer valid and latches the warp/dest/mask sideband beside it.
//
// SCHEDULE (§4.7 offset form: STAGES + 4 + (GROUPS - 1) = 15 at the
// 4-stage/4-lane shape this unit ships). Evaluate at N (the issue stage's
// ELIG rank) → the dispatch face stands during N+4 (opcol's dp_* rank plus
// gprf_file's read-data registers) = the FEED cycle for group 0 → group g
// feeds during N+4+g → its products land in the result rank at the end of
// N+6+g → the last group (g = GROUPS-1) lands at the end of
// N+4+(GROUPS-1)+3 and fx_* presents during N+STAGES+4+(GROUPS-1) = N+15,
// where the arbiter consumes it. The four stages are the wrapper's three registers plus the
// result rank.
//
// DIVERGENCE LEDGER (the standing small-divergence policy).
//   D1 (USER-AUTHORIZED 2026-08-14) — the fabric combined-product stage:
//       multiply_pipeline_stages 3 → 4, §4.7 issue→arbiter offset 12 → 13
//       — **ADOPTED at the same-day realignment**: the sim's
//       multiply_pipeline_stages default is 4, spec §4.6/§4.7 carry the
//       4-stage offset-13 shape, and reference trace A2 is re-derived.
//       The P36 round-1 fit had measured the 2-register wrapper red at
//       −1.361 with the 3-block partial combine in the collect cycle.
//       Group-drain cadence and the §4.3 iteration spacing (GROUPS) are
//       unchanged — only the completion offset moved.
// Ledger state: EMPTY — D1 ADOPTED; sim, spec §4.6/§4.7 and the reference
// traces all carry the four-stage offset-13 schedule.
//
// SELF-SELECT (§4.5 pull model). The unit acts iff dp_valid_q and
// dp_bundle_q.unit == dispatch_pkg::UNIT_MULTIPLY. No accept backpressure.
//
// FREEZE (§4.7 writeback stall). wb_stall_q is the registered stall: a
// high pin means the edge ending this cycle is frozen. It gates the cap
// rank, the drain cursor, the wrapper pipelines (their shared en), the
// shadow/sideband ranks, the result rank and the skid rank, so a frozen
// cycle holds every in-flight group in place. The unit has no
// once-per-op side effects, so it needs no dedup rank.
//
// WRITEBACK FACE — ONE PRESENTED FACE OVER TWO RANKS (§4.7). The result
// rank fx_*_q is overwritten on every unfrozen edge; it never holds. The
// skid rank fxs_*_q trails it by one unfrozen edge (fxs_valid_q copies
// fx_valid_q unconditionally, the payload only when fx_valid_q is high), so
// it carries whatever the result rank presented on the cycle before a
// freeze — exactly the entry a freeze preempted. The unit presents its
// SELECTED face on fx_*: the skid rank on a frozen cycle, the result rank
// otherwise, one LUT level between two adjacent local flops keyed by the
// unit's own registered stall pin. The arbiter therefore needs no skid
// knowledge, and the take on that face is a pure read, so no fx_take pin
// exists here. Because the skid copy is an edge copy of the whole pre-edge
// fx_*_q rank, a following op's first group slice landing at that same edge
// cannot leak into the held entry.
//   Cadence expectation (not a contract invariant — the select is well
//   defined either way): at the §4.3 iteration spacing of GROUPS cycles a second
//   completion cannot mature while a preempted one is still held, because
//   holds are short relative to that spacing, so fxs_valid_q && fx_valid_q
//   is expected never to hold on this unit. The TB checks it; the unit
//   carries no assertion for it.
//
// x0 / NO-WRITEBACK (§4.7): an op with !has_rd or rd == x0 drains normally
// (it consumed its issue slot and the lane front end) but leaves the
// result buffer invalid — it reserved no bitmap slot and must occupy no
// port cycle.
//
// PANIC-DRAIN QUERY (§4.5, timing row 3): dr_act_q || s1_v_q || s2_v_q ||
// s3_v_q || fx_valid_q || fxs_valid_q is the unit's occupancy — an op in
// its FEED face cycle is still opcol's dp_valid_q, and a result held in
// the skid rank is still owed a port cycle. No dedicated busy port.
//
// GEOMETRY. NUM_LANES must divide LANES with GROUPS = LANES/NUM_LANES >= 2
// (the warp-wide NUM_LANES = 32 shape is deliberately out of scope — the
// unit is narrow by design, §4.6).
module multiply_unit #(
    parameter int unsigned NUM_LANES = 4   // num_multiply_lanes (spec §4.6)
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // Dispatch face in (REGISTERED forward: opcol's sideband rank + the
    // GPRF read-data registers, spec §4.4/§4.5; held through a stall by the
    // producers' own freeze).
    input  logic                                   dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs1_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs2_q,

    // §4.7 FIXED_MUL client face out, the SELECTED face (wb_arbiter's
    // fx_*[FIXED_MUL] slice). COMBINATIONAL forward: a registered pair
    // behind one select — the skid rank while this cycle is frozen (it holds
    // exactly the entry the arbiter did not take last cycle), the result
    // rank otherwise; one LUT level from flops, no other logic.
    output logic                                   fx_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        fx_warp,
    output logic [dispatch_pkg::DEST_W-1:0]        fx_dest,
    output logic [dispatch_pkg::LANES-1:0]         fx_mask,
    output logic [dispatch_pkg::OPERAND_W-1:0]     fx_data,

    // Backward control in (REGISTERED backward: wb_arbiter's §4.7 stall,
    // one edge after the equation; asserted = this cycle's edge is frozen,
    // gating every rank and the wrapper pipelines).
    input  logic                                   wb_stall_q,
    // The freeze's skid-select replicas (REGISTERED backward: WB_SKID_REPL
    // more copies of the same one-rank stall, one per eight-lane band of the
    // presented face). The data and mask selects read their band's copy so
    // that no replica steers more than a band of the 1,024-bit face; the
    // control fields read `wb_stall_q`. Same value on every cycle — invisible
    // to the contract.
    input  logic [dispatch_pkg::WB_SKID_REPL-1:0]  wb_stall_skid_q
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int unsigned LANES      = dispatch_pkg::LANES;
    localparam int unsigned WORD_W     = dispatch_pkg::WORD_W;
    localparam int unsigned WARP_W     = dispatch_pkg::WARP_W;
    localparam int unsigned DEST_W     = dispatch_pkg::DEST_W;
    localparam int unsigned OPERAND_W  = dispatch_pkg::OPERAND_W;
    localparam int unsigned GROUPS     = LANES / NUM_LANES;
    localparam int unsigned GRP_DATA_W = NUM_LANES * WORD_W;

    // Drain-cursor one-hot constant (GROUPS >= 2 by the header constraint):
    // the cursor starts at group 1, group 0 being the face itself.
    localparam logic [GROUPS-1:0] GRP1_OH = {{(GROUPS-2){1'b0}}, 1'b1, 1'b0};

    // =========================================================================
    // Face decode (the FEED cycle for group 0)
    // =========================================================================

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

    // =========================================================================
    // Capture rank + drain cursor
    // =========================================================================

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

    // The operand SHIFT RANKS, group-major: position k holds the group that
    // feeds k+1 cycles after the face. The face loads groups 1..GROUPS-1
    // (group 0 feeds straight off the face and is never stored); every
    // other unfrozen edge shifts one group toward position 0, whether or
    // not a drain is running — position 0 is only consumed while dr_act_q
    // (reset) is high, and by then it holds exactly the cursor's group
    // (group g stands at position 0 during the g-th cycle after the face).
    // The top position takes nothing on a shift (a group-neighbour it does
    // not have); it holds. Each flop's data input is therefore its
    // neighbour one group up or the face slice — no select network, no
    // cursor fan-out into the rank.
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

    // =========================================================================
    // FEED — face group 0, else the shift ranks' position 0
    // =========================================================================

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

    // =========================================================================
    // MULT — the NUM_LANES wrapper pipelines + the s1/s2 group shadow
    // =========================================================================

    // Per-lane extended operands and product words. The 66-bit product's
    // top two bits are unused by construction (a 33x33 of 32-bit-extended
    // operands never reaches them) — folded into unused_fields below.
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

    // Shadow of the wrapper's three register stages: whether a group sits
    // at each stage, and the op controls its landing needs. The landing
    // needs no group identity — the result rank shifts on every landing.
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

    // Completing-op sideband, delayed beside the last group so it arrives
    // with the last products. The last group always feeds from the shift ranks
    // (GROUPS >= 2), and the shift ranks may be overwritten by the next
    // accept one cycle after the last feed — this three-rank delay is what keeps
    // the completing warp's sideband alive to the landing.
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

    // =========================================================================
    // COLLECT — the §4.7 FIXED_MUL single-entry result buffer
    // =========================================================================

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
            // Valid for exactly one unfrozen cycle (the bitmap-scheduled
            // arbiter take); a frozen edge holds it in place, and the skid
            // rank keeps it reachable across the freeze. An x0-destined op
            // lands its data but never raises valid.
            fx_valid_q <= s3_v_q && s3_last_q && cs3_wb_q;
        end
    end

    // no-reset: fx data/sideband are only consumed while fx_valid_q (reset)
    // is high; group slices land as they drain and are complete before
    // valid rises. THE RESULT SHIFT RANK: a landing enters at the top group
    // position and every lower position takes its neighbour one group up.
    // An op's GROUPS groups land on GROUPS consecutive unfrozen edges
    // (the feed is consecutive and the wrapper pipes advance under the same
    // enable), so at the last landing group g stands at lane-major position
    // g. A following op's first landing shifts a presented result out at
    // the edge that ends its presentation cycle — the edge the skid rank
    // copies the pre-edge rank on (header, WRITEBACK FACE) — so the
    // preempted entry survives exactly as a slice overwrite would leave it.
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

    // =========================================================================
    // The §4.7 skid rank — the result rank one unfrozen edge behind
    // =========================================================================

    // Valid copies unconditionally on every unfrozen edge, so the rank is
    // never a stale hold: on a frozen cycle it carries exactly what the
    // result rank presented on the cycle before, which is the entry the
    // freeze preempted. The edge copies the pre-edge fx_*_q rank, so a
    // following op's first group slice landing at this same edge stays out
    // of the held entry.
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

    // ---- the presented face: one select between the two adjacent ranks ------
    // The select is a KEPT node: without `keep` the synthesizer folds it into
    // the arbiter's winner-mux arms downstream, which puts BOTH ranks' data
    // wires on the path into the arbiter and moves the select out of this
    // unit; kept, exactly one bundle leaves here and the 2:1 sits beside the
    // two registers it selects between.
    (* keep = 1, dont_touch = "yes" *) logic                               fx_valid_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::WARP_W-1:0]    fx_warp_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::DEST_W-1:0]    fx_dest_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::LANES-1:0]     fx_mask_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::OPERAND_W-1:0] fx_data_x;
    assign fx_valid_x = wb_stall_q ? fxs_valid_q : fx_valid_q;
    assign fx_warp_x  = wb_stall_q ? fxs_warp_q  : fx_warp_q;
    assign fx_dest_x  = wb_stall_q ? fxs_dest_q  : fx_dest_q;
    // The wide selects, one band per skid replica (the port's note).
    localparam int unsigned SKID_BAND_MASK = dispatch_pkg::LANES     / dispatch_pkg::WB_SKID_REPL;
    localparam int unsigned SKID_BAND_BITS = dispatch_pkg::OPERAND_W / dispatch_pkg::WB_SKID_REPL;
    always_comb begin
        for (int unsigned b = 0; b < dispatch_pkg::WB_SKID_REPL; b++) begin
            fx_mask_x[b*SKID_BAND_MASK +: SKID_BAND_MASK] = wb_stall_skid_q[b]
                ? fxs_mask_q[b*SKID_BAND_MASK +: SKID_BAND_MASK]
                : fx_mask_q[b*SKID_BAND_MASK +: SKID_BAND_MASK];
            fx_data_x[b*SKID_BAND_BITS +: SKID_BAND_BITS] = wb_stall_skid_q[b]
                ? fxs_data_q[b*SKID_BAND_BITS +: SKID_BAND_BITS]
                : fx_data_q[b*SKID_BAND_BITS +: SKID_BAND_BITS];
        end
    end
    assign fx_valid = fx_valid_x;
    assign fx_warp  = fx_warp_x;
    assign fx_dest  = fx_dest_x;
    assign fx_mask  = fx_mask_x;
    assign fx_data  = fx_data_x;

    // The bundle's rs1/rs2 read ADDRESSES served opcol's GPRF drive; the
    // operands arrive as dp_rs1_q/dp_rs2_q. pc/imm and op[9:2] carry
    // nothing for MULTIPLY (§4.5), and the extended products' top two bits
    // are unreachable (header note at lane_p).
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
