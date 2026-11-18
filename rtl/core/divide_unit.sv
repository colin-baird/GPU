// divide_unit -- the narrow iterative divide unit and its dispatch controller: DIV_LANES
// radix-2 restoring lanes serve a warp in DIV_GROUPS sequential lane-groups with a per-group
// leading-zero-skip early-out, one completion slot, and the dv_* writeback client.
//
// Spec: §4.5 (DIVIDE encoding, self-select), §4.6 (narrow datapath, early-out, completion
// slot, reserved-slot deadline), §4.7 (divide arbiter client, registered stall), §4.3 (busy).
// Sim mirror: timing/divide_unit.cpp (DivideUnit).
//
// Ports:
//   dp_*        REGISTERED forward in: opcol's sideband rank and the GPRF read-data registers
//               (rs1 = dividends, rs2 = divisors); the producers hold them through a freeze.
//   dv_*        REGISTERED forward out: the completion slot and its due bit (wb_arbiter dv_*).
//   busy_q      REGISTERED backward out: the §4.3 DIVIDE issue gate, face through drain.
//   dv_take     COMBINATIONAL backward in: the arbiter's grant; only while dv_valid_q, and
//               legal on a frozen cycle.
//   wb_stall_q  REGISTERED backward in: wb_arbiter's stall; high means this cycle's edge is
//               frozen.
//
// Schedule (N = the issue stage's evaluate cycle; K = sum over active groups of k_g + 2):
//   N+4                FACE: capture operand ranks, sideband, first-group one-hot; dlc_q loads.
//   N+5                SELECT: steer the first group's lanes into the sel_* registers.
//   N+6 .. N+5+K       per active group: INIT, k_g ITERATE cycles, FIXUP into dv_data_q;
//                      the next group's lanes are selected at the FIXUP edge.
//   N+6+K              PUSH: sideband into dv_*; dv_valid_q presents from N+7+K.
//   then               DRAIN: dv_valid_q holds until dv_take, at the latest the reserved slot
//                      N + issue_pkg::WB_OFF_DIVIDE (= DIV_WC_COMPUTE + 7), where dv_due_q is
//                      high; the worst case K = DIV_WC_COMPUTE presents exactly at that slot.
//   k_g = clamp(max over the group's active lanes of msb(|dividend|) + 1, 1, 32); a group with
//   no active lane is skipped; a warp with none runs group 0 alone (K = 3).
//
// Invariants:
//   1. Acts iff dp_valid_q and unit == UNIT_DIVIDE; accept while busy_q is illegal, unguarded.
//   2. One warp in flight from the face until its result drains (no completion overlap, §4.6).
//   3. A frozen cycle holds every register except the dv_take clear (dv_valid_q, dv_due_q, busy_q).
//   4. An op with !has_rd or rd == x0 computes normally, never pushes, frees at its last FIXUP.
//   5. dv_due_q is high from the reserved-slot cycle until the grant.
//   6. Panic-drain occupancy (§4.5) is busy_q; a FACE-cycle op is still opcol's dp_valid_q.
//   7. No once-per-op side effect exists, so the unit needs no freeze dedup rank.
module divide_unit (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // Dispatch face in (REGISTERED forward, §4.4/§4.5): rs1 = dividends, rs2 = divisors.
    input  logic                                   dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs1_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs2_q,

    // §4.6/§4.7 completion slot and its due bit (wb_arbiter's dv_* face).
    output logic                                   dv_valid_q,
    output logic                                   dv_due_q,
    output logic [dispatch_pkg::WARP_W-1:0]        dv_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        dv_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         dv_mask_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dv_data_q,

    // §4.3 DIVIDE issue gate: full occupancy, face through drain.
    output logic                                   busy_q,

    // §4.7 grant: only while dv_valid_q; clears the slot regardless of wb_stall_q.
    input  logic                                   dv_take,

    // §4.7 registered writeback stall: high = this cycle's edge is frozen.
    input  logic                                   wb_stall_q
);

    // Geometry aliases (no import: rtl_coding_standard.md § Imports).
    localparam int unsigned LANES     = dispatch_pkg::LANES;
    localparam int unsigned WORD_W    = dispatch_pkg::WORD_W;
    localparam int unsigned WARP_W    = dispatch_pkg::WARP_W;
    localparam int unsigned DEST_W    = dispatch_pkg::DEST_W;
    localparam int unsigned OPERAND_W = dispatch_pkg::OPERAND_W;
    localparam int unsigned DLANES    = dispatch_pkg::DIV_LANES;
    localparam int unsigned DGROUPS   = dispatch_pkg::DIV_GROUPS;
    localparam int unsigned DLC_W     = dispatch_pkg::DIV_DLC_W;

    // Face -> reserved-slot distance: (N + WB_OFF_DIVIDE) - (N + 4) = DIV_WC_COMPUTE + 3.
    localparam logic [DLC_W-1:0] DLC_LOAD =
        DLC_W'(dispatch_pkg::DIV_WC_COMPUTE + 3);

    // ==== FACE decode, N+4

    logic take;
    assign take = dp_valid_q
               && (dp_bundle_q.unit == dispatch_pkg::UNIT_DIVIDE);

    // §4.5 DIVIDE op encoding: op[1:0] is the division variant (op[0] =
    // unsigned operands, op[1] = remainder result).
    logic [1:0] face_v;
    logic       face_signed;
    logic       face_rem;
    assign face_v      = dp_bundle_q.op[1:0];
    assign face_signed = (face_v == dispatch_pkg::DIV_V_DIV)
                      || (face_v == dispatch_pkg::DIV_V_REM);
    assign face_rem    = (face_v == dispatch_pkg::DIV_V_REM)
                      || (face_v == dispatch_pkg::DIV_V_REMU);

    logic face_wb;
    assign face_wb = dispatch_pkg::writes_rd(dp_bundle_q.has_rd, dp_bundle_q.rd);

    // A group participates iff it has an active lane; a warp with none runs group 0 alone,
    // whose cursors load empty, so it spends INIT + 1 iterate + FIXUP (K = 3).
    logic [DGROUPS-1:0] face_grp_act;
    genvar gg;
    generate
    for (gg = 0; gg < DGROUPS; gg++) begin : g_face_act
        assign face_grp_act[gg] =
            |dp_bundle_q.active_mask[gg*DLANES +: DLANES];
    end
    endgenerate

    logic [DGROUPS-1:0] face_eff_act;
    assign face_eff_act = (face_grp_act != '0) ? face_grp_act
                                               : {{(DGROUPS-1){1'b0}}, 1'b1};

    // First active group, one-hot by per-bit prefix NOR; the no-active-group case folds into
    // bit 0 directly. face_eff_act keeps the fallback for the rem_act_q seed.
    logic [DGROUPS-1:0] face_oh;
    generate
    for (gg = 0; gg < DGROUPS; gg++) begin : g_face_oh
        if (gg == 0) begin : g_low
            assign face_oh[gg] = face_grp_act[0] || (face_grp_act == '0);
        end else begin : g_hi
            assign face_oh[gg] = face_grp_act[gg]
                              && (face_grp_act[gg-1:0] == '0);
        end
    end
    endgenerate

    // ==== Captured op and group sequencer, from N+4

    // no-reset: consumed only while the sequencer (run_q/init_v_q/fix_v_q, reset) runs, and
    // loaded at the take that starts it.
    logic [OPERAND_W-1:0] rs1_q;
    logic [OPERAND_W-1:0] rs2_q;
    logic [WARP_W-1:0]    cap_warp_q;
    logic [DEST_W-1:0]    cap_dest_q;
    logic [LANES-1:0]     cap_mask_q;
    logic                 cap_wb_q;
    logic                 cap_signed_q;
    // Remainder-select flag, one copy per lane slot to localize its FIXUP-mux fan-out.
    (* dont_merge, dont_touch = "yes" *) logic [DLANES-1:0] cap_rem_q;
    always_ff @(posedge clk) begin
        if (!wb_stall_q && take) begin
            rs1_q        <= dp_rs1_q;
            rs2_q        <= dp_rs2_q;
            cap_warp_q   <= dp_bundle_q.warp;
            cap_dest_q   <= dp_bundle_q.rd;
            cap_mask_q   <= dp_bundle_q.active_mask;
            cap_wb_q     <= face_wb;
            cap_signed_q <= face_signed;
            for (int j = 0; j < int'(DLANES); j++) begin
                cap_rem_q[j] <= face_rem;
            end
        end
    end

    // Group sequencer. run_q spans SELECT through the last FIXUP; sel_v_q, init_v_q and
    // fix_v_q are one-cycle phase pulses (an iterate cycle is run_q with none of them).
    // grp_oh_q is the current group, one-hot, loaded before its INIT; it steers only the FIXUP
    // write into dv_data_q. rem_act_q holds the groups still to run.
    logic                 run_q;
    logic                 sel_v_q;
    logic                 init_v_q;
    logic                 fix_v_q;
    logic [DGROUPS-1:0]   grp_oh_q;
    logic [DGROUPS-1:0]   rem_act_q;

    // The next remaining group, one-hot (prefix NOR off rem_act_q, as face_oh).
    logic [DGROUPS-1:0] next_oh;
    generate
    for (gg = 0; gg < DGROUPS; gg++) begin : g_next_oh
        if (gg == 0) begin : g_low
            assign next_oh[gg] = rem_act_q[0];
        end else begin : g_hi
            assign next_oh[gg] = rem_act_q[gg] && (rem_act_q[gg-1:0] == '0);
        end
    end
    endgenerate
    logic last_group;
    assign last_group = (rem_act_q == '0);

    // Group advance: the group's last iterate cycle, when every lane's cursor will stand
    // at or below bit 0 after this edge (driven lane-wise below).
    logic [DLANES-1:0] lane_done_nxt;
    logic grp_adv;
    assign grp_adv = run_q && !sel_v_q && !init_v_q && !fix_v_q
                  && (&lane_done_nxt);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            run_q     <= 1'b0;
            sel_v_q   <= 1'b0;
            init_v_q  <= 1'b0;
            fix_v_q   <= 1'b0;
            grp_oh_q  <= '0;
            rem_act_q <= '0;
        end else if (!wb_stall_q) begin
            if (take) begin
                run_q     <= 1'b1;
                sel_v_q   <= 1'b1;          // -> the first group's SELECT
                init_v_q  <= 1'b0;
                fix_v_q   <= 1'b0;
                grp_oh_q  <= face_oh;
                rem_act_q <= face_eff_act & ~face_oh;
            end else if (sel_v_q) begin
                sel_v_q  <= 1'b0;
                init_v_q <= 1'b1;           // -> the first group's INIT
            end else if (init_v_q) begin
                init_v_q <= 1'b0;           // -> the group's iterate cycles
            end else if (grp_adv) begin
                fix_v_q <= 1'b1;            // -> the group's FIXUP cycle
            end else if (fix_v_q) begin
                fix_v_q <= 1'b0;
                if (last_group) begin
                    run_q <= 1'b0;          // -> PUSH (or free, x0)
                end else begin
                    init_v_q  <= 1'b1;      // -> the next group's INIT
                    grp_oh_q  <= next_oh;
                    rem_act_q <= rem_act_q & ~next_oh;
                end
            end
        end
    end

    // ==== SELECT: next group's operands, N+5 or the previous FIXUP edge

    // The next group's lanes, selected from the captured ranks the cycle before its INIT so
    // INIT launches from per-slot registers; source and steer are both registered.
    // no-reset: consumed only during init_v_q (reset), always loaded the cycle before.
    logic [DLANES-1:0][WORD_W-1:0] sel_s1_q;
    logic [DLANES-1:0][WORD_W-1:0] sel_s2_q;
    logic [DLANES-1:0][WORD_W-1:0] sel_amag_q;
    logic [DLANES-1:0]             sel_act_q;
    logic [DLANES-1:0]             sel_s1n_q;
    logic [DLANES-1:0]             sel_s2n_q;

    logic sel_load;
    assign sel_load = sel_v_q || (fix_v_q && !last_group);

    // Per-slot steer one-hot, loaded a cycle before each sel_load edge: the first group's at
    // the face, the next group's at each INIT edge (rem_act_q is stable through a group).
    // One copy per lane slot so each slot's AND-OR plane launches from local flops.
    // no-reset: consumed only at sel_load edges (reset), always loaded the
    // cycle before.
    (* dont_merge, dont_touch = "yes" *) logic [DLANES-1:0][DGROUPS-1:0] steer_oh_q;
    always_ff @(posedge clk) begin
        if (!wb_stall_q) begin
            for (int j = 0; j < int'(DLANES); j++) begin
                if (take) begin
                    steer_oh_q[j] <= face_oh;
                end else if (init_v_q) begin
                    steer_oh_q[j] <= next_oh;
                end
            end
        end
    end

    // One-hot AND-OR select of the group's slice from the captured ranks,
    // each slot steered by its own registered one-hot copy.
    logic [DLANES-1:0][WORD_W-1:0] sel_pick1;
    logic [DLANES-1:0][WORD_W-1:0] sel_pick2;
    logic [DLANES-1:0]             sel_pick_act;
    always_comb begin
        sel_pick1    = '0;
        sel_pick2    = '0;
        sel_pick_act = '0;
        for (int g = 0; g < int'(DGROUPS); g++) begin
            for (int j = 0; j < int'(DLANES); j++) begin
                if (steer_oh_q[j][g]) begin
                    sel_pick1[j] |=
                        rs1_q[(g*int'(DLANES)+j)*int'(WORD_W) +: WORD_W];
                    sel_pick2[j] |=
                        rs2_q[(g*int'(DLANES)+j)*int'(WORD_W) +: WORD_W];
                    sel_pick_act[j] |= cap_mask_q[g*int'(DLANES)+j];
                end
            end
        end
    end

    // The dividend magnitude registers here so INIT's cursor is an msb reduce off a flop; the
    // divisor's negate stays at INIT, feeding d_mag_q directly.
    always_ff @(posedge clk) begin
        if (!wb_stall_q && sel_load) begin
            for (int j = 0; j < int'(DLANES); j++) begin
                sel_s1_q[j]   <= sel_pick1[j];
                sel_s2_q[j]   <= sel_pick2[j];
                sel_amag_q[j] <= (cap_signed_q && sel_pick1[j][WORD_W-1])
                                 ? (32'd0 - sel_pick1[j]) : sel_pick1[j];
                sel_act_q[j]  <= sel_pick_act[j];
                sel_s1n_q[j]  <= cap_signed_q && sel_pick1[j][WORD_W-1];
                sel_s2n_q[j]  <= cap_signed_q && sel_pick2[j][WORD_W-1];
            end
        end
    end

    // ==== Lane datapath: INIT, ITERATE and FIXUP, N+6 .. N+5+K

    logic [DLANES-1:0][WORD_W-1:0] fix_out;   // the FIXUP-cycle results
    logic [DLANES-1:0]             lane_unused;

    // genvars declared outside the generate region (rtl_coding_standard.md); gc serves the
    // nested per-lane cursor loop.
    genvar gl;
    genvar gc;
    generate
    for (gl = 0; gl < DLANES; gl++) begin : g_lane
        // ---- INIT: sign/magnitude and cursor at msb, off the sel_* registers.
        logic [WORD_W-1:0] s1;
        logic [WORD_W-1:0] s2;
        logic              lane_active;
        assign s1 = sel_s1_q[gl];
        assign s2 = sel_s2_q[gl];
        assign lane_active = sel_act_q[gl];

        logic i_s1n;
        logic i_s2n;
        assign i_s1n = sel_s1n_q[gl];
        assign i_s2n = sel_s2n_q[gl];

        // |INT_MIN| = 0x8000_0000 is its own two's complement, so the RV32M overflow corner
        // (INT_MIN / -1 = INT_MIN, remainder 0) falls out of the magnitude arithmetic and
        // needs no special case.
        logic [WORD_W-1:0] i_amag;
        logic [WORD_W-1:0] i_dmag;
        assign i_amag = sel_amag_q[gl];
        assign i_dmag = i_s2n ? (32'd0 - s2) : s2;

        // Cursor one-hot at the dividend magnitude's msb; empty for a zero dividend (its results
        // are the registered zeros) or an inactive lane (§2.6: it must not lengthen the group).
        logic [WORD_W-1:0] init_cursor;
        for (gc = 0; gc < WORD_W; gc++) begin : g_cursor
            if (gc == WORD_W - 1) begin : g_top
                assign init_cursor[gc] = i_amag[gc];
            end else begin : g_mid
                assign init_cursor[gc] = i_amag[gc]
                                      && (i_amag[WORD_W-1:gc+1] == '0);
            end
        end

        // ---- lane iteration state
        // no-reset: all lane state is INIT-initialized and consumed only
        // while the sequencer (reset) selects the iterate/fixup paths.
        logic [WORD_W-1:0] a_mag_q;
        logic [WORD_W-1:0] d_mag_q;
        logic [WORD_W-1:0] r_q;
        logic [WORD_W-1:0] quo_q;
        logic [WORD_W-1:0] cursor_q;
        logic              abit_q;     // the next iteration's dividend bit, selected a
                                       // cycle early so the subtract starts at a flop
        logic [WORD_W-1:0] dzres_q;    // divide-by-zero result (REM: dividend; DIV: ~0)
        logic              qneg_q;
        logic              rneg_q;
        logic              dz_q;

        // ---- ITERATE: one restoring step at the pre-registered bit
        logic [32:0] rext;
        logic [33:0] sub;
        logic        qb;
        logic [WORD_W-1:0] r_nxt;
        logic [WORD_W-1:0] quo_nxt;
        assign rext    = {r_q, abit_q};
        assign sub     = {1'b0, rext} - {2'b00, d_mag_q};
        assign qb      = !sub[33];
        // r_nxt fits WORD_W bits because r < d_mag; that fails for d_mag == 0, which is safe
        // only because dz_q selects dzres_q at FIXUP.
        assign r_nxt   = qb ? sub[WORD_W-1:0] : rext[WORD_W-1:0];
        assign quo_nxt = {quo_q[WORD_W-2:0], qb};

        // The NEXT iteration's bit, selected against the shifted cursor.
        logic abit_nxt;
        assign abit_nxt = |(a_mag_q & {1'b0, cursor_q[WORD_W-1:1]});

        logic lane_iterating;
        assign lane_iterating = (cursor_q != '0);
        // Done after this edge's shift: nothing stands above bit 0 now (true for an empty
        // cursor too, so no active qualifier is needed).
        assign lane_done_nxt[gl] = !(|cursor_q[WORD_W-1:1]);

        always_ff @(posedge clk) begin
            if (!wb_stall_q) begin
                if (init_v_q) begin
                    a_mag_q  <= i_amag;
                    d_mag_q  <= i_dmag;
                    r_q      <= '0;
                    quo_q    <= '0;
                    cursor_q <= lane_active ? init_cursor : '0;
                    // The first bit is the msb, which reads 1, so the preload is dividend != 0.
                    abit_q   <= lane_active && (s1 != '0);
                    dzres_q  <= cap_rem_q[gl] ? s1 : {WORD_W{1'b1}};
                    qneg_q   <= i_s1n ^ i_s2n;
                    rneg_q   <= i_s1n;
                    dz_q     <= (s2 == 32'd0);
                end else if (run_q && !fix_v_q && lane_iterating) begin
                    r_q      <= r_nxt;
                    quo_q    <= quo_nxt;
                    cursor_q <= {1'b0, cursor_q[WORD_W-1:1]};
                    abit_q   <= abit_nxt;
                end
            end
        end

        // ---- FIXUP: the cycle after the group's last iteration
        // RV32M sign restore: quotient negative iff the operand signs differ, remainder takes
        // the dividend's sign; a zero-dividend lane's registered zeros are already the results.
        logic [WORD_W-1:0] fix_rem;
        logic [WORD_W-1:0] fix_quo;
        assign fix_rem = rneg_q ? (32'd0 - r_q) : r_q;
        assign fix_quo = qneg_q ? (32'd0 - quo_q) : quo_q;
        assign fix_out[gl] = dz_q ? dzres_q : (cap_rem_q[gl] ? fix_rem : fix_quo);

        // sub[32] has no consumer; folded into unused_fields.
        assign lane_unused[gl] = sub[32];
    end
    endgenerate

    // ==== §4.6 completion slot: FIXUP writes, PUSH at N+6+K

    // Each group's results land in dv_data_q at its FIXUP edge; consumed only under
    // dv_valid_q, so the progressive loads are invisible downstream.
    always_ff @(posedge clk) begin
        if (!wb_stall_q && fix_v_q) begin
            for (int g = 0; g < int'(DGROUPS); g++) begin
                if (grp_oh_q[g]) begin
                    for (int j = 0; j < int'(DLANES); j++) begin
                        dv_data_q[(g*int'(DLANES)+j)*int'(WORD_W) +: WORD_W]
                            <= fix_out[j];
                    end
                end
            end
        end
    end

    // PUSH: the cycle after the last FIXUP; an x0/no-rd op raises none (§4.7).
    logic push_v_q;
    logic dv_valid_nxt;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            push_v_q <= 1'b0;
        end else if (!wb_stall_q) begin
            push_v_q <= fix_v_q && last_group && cap_wb_q;
        end
    end

    // no-reset: the sideband registers are consumed only under dv_valid_q
    // (reset), loaded at the PUSH edge.
    always_ff @(posedge clk) begin
        if (!wb_stall_q && push_v_q) begin
            dv_warp_q <= cap_warp_q;
            dv_dest_q <= cap_dest_q;
            dv_mask_q <= cap_mask_q;
        end
    end

    // dv_valid_q's next state absent a grant (also read by dv_due_q); push and grant never
    // coincide, since busy_q keeps a successor out while a result is presented.
    assign dv_valid_nxt = push_v_q || dv_valid_q;
    // The grant clear is exempt from the freeze (§4.7): the arbiter may grant on a frozen
    // cycle, and a gated clear would present the same result again and drain it twice.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dv_valid_q <= 1'b0;
        end else if (dv_take) begin
            dv_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            dv_valid_q <= dv_valid_nxt;
        end
    end

    // ==== Occupancy, reserved-slot counter and dv_due_q

    // Full occupancy (§4.3/§4.6): set at the face, cleared by the grant (freeze-exempt) or, for
    // an op with no writeback, at its last FIXUP edge. The grant cannot race a face: a divide
    // issues only while !busy_q, and dv_take requires dv_valid_q, which implies busy_q.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy_q <= 1'b0;
        end else if (dv_take) begin
            busy_q <= 1'b0;
        end else if (!wb_stall_q) begin
            busy_q <= (take || busy_q)
                   && !(fix_v_q && last_group && !cap_wb_q);
        end
    end

    // Reserved-slot down-counter: loads DLC_LOAD at the face, decrements once per unfrozen
    // cycle and saturates at zero; it reads 1 during the reserved-slot cycle.
    logic [DLC_W-1:0] dlc_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dlc_q <= '0;
        end else if (!wb_stall_q) begin
            if (take) begin
                dlc_q <= DLC_LOAD;
            end else if (dlc_q != '0) begin
                dlc_q <= dlc_q - DLC_W'(1);
            end
        end
    end

    // dv_due_q: the result standing next cycle has reached its reserved slot (dlc_nxt <= 1).
    // The saturated tail is reachable: a due divide that loses its slot to an LDST source or a
    // held fixed entry stays due until granted (the sim's `>=`).
    logic [DLC_W-1:0] dlc_nxt;
    assign dlc_nxt = (dlc_q != '0) ? (dlc_q - DLC_W'(1)) : '0;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dv_due_q <= 1'b0;
        end else if (dv_take) begin
            dv_due_q <= 1'b0;    // the grant clear, exempt from the freeze
        end else if (!wb_stall_q) begin
            dv_due_q <= dv_valid_nxt && (dlc_nxt <= DLC_W'(1));
        end
    end

    // Unused: rs1/rs2 addresses (the operands arrive as dp_rs1_q/dp_rs2_q), pc, imm and
    // op[9:2] (nothing for DIVIDE, §4.5), and sub[32].
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.pc, dp_bundle_q.imm,
                             dp_bundle_q.op[9:2], dp_bundle_q.rs1,
                             dp_bundle_q.rs2, lane_unused};

endmodule
