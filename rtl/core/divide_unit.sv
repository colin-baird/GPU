// divide_unit — the iterative divide unit and its local dispatch controller
// (spec §4.5/§4.6): a NARROW radix-2 restoring divider — DIV_LANES (= 4)
// lanes serving the warp in DIV_GROUPS (= 8) sequential lane-groups with the
// per-group leading-zero-skip EARLY-OUT — the §4.6 single completion slot
// with its reserved-slot deadline, and the §4.7 dv_* writeback-arbiter
// client. One module is both the unit and its dispatch controller: the unit
// holds exactly one warp end-to-end (no completion overlap — busy from the
// face until the buffered result drains), so the controller is the group
// sequencer plus the drain registers. Sim mirror: timing/divide_unit.cpp
// (DivideUnit).
//
// STRUCTURE — FACE, SELECT, then per active group {INIT, ITERATE×k_g,
// FIXUP}, then PUSH, then the DRAIN wait.
//   FACE — pure capture: the raw operand ranks (rs1 = dividends, rs2 =
//     divisors — no arithmetic), the op sideband, and the group
//     bookkeeping — the per-group active vector (a group is active iff it
//     has at least one ACTIVE lane; a warp with none degenerates to group 0
//     alone, the sim's K = 3 floor) reduced to the first group's ONE-HOT,
//     landing in 8 flops. The reserved-slot down-counter loads here. No
//     cone in this cycle reaches wider than those flops.
//   SELECT — one dedicated cycle: the first group's 4 lanes are steered out
//     of the REGISTERED ranks by the REGISTERED one-hot into the per-slot
//     sel_* registers (operands, active bits, sign flags) — a single-source
//     AND-OR with both ends in flops. Later groups reuse the same plane at
//     their predecessor's FIXUP edge, so only the first group needs the
//     dedicated cycle.
//   INIT — one cycle per group: the group's pre-selected lanes are
//     converted to sign/magnitude form (DIV/REM negate per the RV32M rules;
//     DIVU/REMU pass through), and each lane's one-hot BIT CURSOR loads at
//     its dividend's msb (empty for a zero dividend or an INACTIVE lane —
//     §2.6: a stale lane must not lengthen the group), with the first
//     iteration bit pre-selected (abit_q — just dividend != 0, the msb by
//     definition). The per-slot fixup flags (quotient/remainder signs,
//     divide-by-zero and its precomputed result) register here too.
//   ITERATE — each subsequent non-stalled cycle every unfinished lane
//     performs one restoring step at its own cursor position (trial
//     subtract on the PRE-REGISTERED dividend bit, keep-or-restore,
//     quotient shift), shifts the cursor right, and pre-registers the NEXT
//     bit — the cursor walk is deterministic, so selecting the bit a cycle
//     early keeps the loop-carried subtract path register-launched. The
//     group advances when every lane's cursor stands at-or-below bit 0 — a
//     4-lane reduce, k_g = clamp(max over the group's active lanes of
//     msb(|dividend|)+1, 1, 32) cycles after its INIT (an all-done group
//     still spends one iterate cycle: the §4.6 k_g >= 1 floor).
//   FIXUP — one cycle per group: the RV32M sign restore (one conditional
//     negate per result off the lane registers; the divide-by-zero result
//     precomputed at INIT; the INT_MIN corner falls out of the magnitude
//     arithmetic) lands the group's 4 results directly in the DRAIN DATA
//     register's lanes — invisible downstream until dv_valid_q. The next
//     active group's INIT follows immediately (the group pointer and its
//     remaining-groups mask advance at this edge), or, after the last
//     group, the PUSH stage.
//   PUSH — one cycle: the op's sideband lands in the dv_* registers and
//     dv_valid_q asserts from the next cycle. An x0/no-rd op skips this
//     stage entirely (nothing to present, §4.7) and frees the unit at its
//     last FIXUP edge.
//   DRAIN — dv_valid_q presents until the arbiter's dv_take grant clears it
//     (opportunistically into an idle port cycle, or at the reserved slot —
//     dv_due_q — at the latest), a FROZEN cycle included (see FREEZE). The
//     unit stays BUSY throughout: there is no completion overlap (spec §4.6
//     — measured to buy nothing), so the next divide can only be issued
//     after the drain.
//
// SCHEDULE (§4.6/§4.7). Evaluate at N (the issue stage's ELIG rank) -> the
// dispatch face stands during N+4 (opcol's dp_* rank plus gprf_file's
// read-data registers) = the FACE cycle -> the SELECT cycle during N+5 ->
// the group schedule spans N+6 .. N+5+K, where K = sum over active groups of
// (k_g + 2) -> PUSH during N+6+K with dv_valid_q presenting from N+7+K. The
// reserved writeback slot is N + 279
// (kIssueToWritebackOffset[DIVIDE] = DIV_WC_COMPUTE + 7): for the worst
// case K = DIV_WC_COMPUTE = 272 the result presents at exactly its reserved
// slot, already due; for every smaller K it waits in the drain registers —
// due at N+279, drained opportunistically earlier whenever the arbiter's
// port is idle (§4.7 tier 4).
//
// DIVERGENCE LEDGER (the standing small-divergence policy): EMPTY — the
// narrow no-overlap schedule above, the SELECT stage included
// (USER-AUTHORIZED), IS the §4.6 architecture; sim, spec §4.3/§4.6/§4.7
// and this unit all carry it.
//
// THE RESERVED-SLOT COUNTER AND dv_due_q (§4.6). One divide is in flight at
// a time, so the deadline is a single down-counter: dlc_q loads
// DIV_WC_COMPUTE + 3 (= 275, the face -> reserved-slot distance) at the
// face and decrements once per non-stalled cycle, saturating at zero.
// dv_due_q is a true register: each non-stalled edge captures "the result
// standing next cycle has reached its reserved slot" (the counter at-or-
// below one after this edge's decrement). Exact arrival is the common case;
// the SATURATED TAIL IS REACHABLE — a due divide that loses its reserved
// slot to an LDST source, or to a fixed result held in its unit's skid
// rank and drained on the cycle after a collision, keeps dv_due_q asserted
// (counter at zero, dlc_nxt at zero) until its grant arrives. The `<=` form
// is what makes the held case present a stable due bit, and it mirrors the
// sim's `>=` robustness.
//
// BUSY (§4.3). busy_q is FULL occupancy — the face through the drain (an
// x0 op: through its last FIXUP cycle, the compute occupancy K + 2) — and
// is one of the two surviving scheduler->unit backward reads (the sim's
// DivideUnit::current_busy(), REGISTERED). The scheduler's §4.3 travel
// window covers the cycles before busy_q is observable. Accept while busy
// is ILLEGAL from the integrated scheduler (the busy gate) and clobbers the
// in-flight op exactly as the sim's accept() assert documents — no guard
// exists, matching multiply_unit's unspaced-accept posture.
//
// FREEZE (§4.7 writeback stall). wb_stall_q is the arbiter's REGISTERED
// stall — the equation over the previous cycle's faces, consumed one cycle
// later by the whole freeze domain at once. It gates every register in this
// unit — the operand ranks, the lane state, the sequencer, busy_q, dlc_q,
// the drain registers and dv_due_q — EXCEPT THE GRANT CLEAR: dv_valid_q,
// dv_due_q and busy_q clear on dv_take whatever wb_stall_q says. That
// exemption is required, not cosmetic: with the stall registered the
// arbiter can grant this unit on a frozen cycle (a held due divide taking
// the first LDST-free cycle of a frozen stretch, or an opportunistic drain
// on the cycle after a collision), and a gated clear would re-present the
// same result on the next cycle and drain it twice — wedging the scheduler
// on a busy_q that never falls. The exempt clear cannot race the unit's own
// state: dv_take demands dv_valid_q, so the slot is occupied, so neither a
// face take (gated on !busy_q) nor a PUSH edge can coincide with it, and
// ordering the grant ahead of the freeze is therefore unambiguous. Both
// clears reduce to today's behaviour on an unfrozen cycle. The unit has no
// once-per-op side effects, so it needs no was_frozen_q dedup.
//
// x0 / NO-WRITEBACK (§4.7): an op with !has_rd or rd == x0 computes
// normally (it consumed its issue slot and the compute occupancy) but
// loads NOTHING into the drain registers — it reserved no bitmap slot and
// must present no writeback obligation.
//
// PANIC-DRAIN QUERY (§4.5): busy_q is the unit's whole occupancy — an op in
// its FACE cycle is still opcol's dp_valid_q. No dedicated port.
//
// SELF-SELECT (§4.5 pull model). The unit acts iff dp_valid_q and
// dp_bundle_q.unit == dispatch_pkg::UNIT_DIVIDE. No accept backpressure.
module divide_unit (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // Dispatch face in (REGISTERED forward: opcol's sideband rank + the
    // GPRF read-data registers, spec §4.4/§4.5; held through a stall by the
    // producers' own freeze). rs1 carries the dividends, rs2 the divisors.
    input  logic                                   dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs1_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs2_q,

    // §4.6/§4.7 divide client face out (REGISTERED forward: wb_arbiter's
    // dv_* slice — the completion slot and its due bit).
    output logic                                   dv_valid_q,
    output logic                                   dv_due_q,
    output logic [dispatch_pkg::WARP_W-1:0]        dv_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        dv_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         dv_mask_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dv_data_q,

    // Backward occupancy out (REGISTERED: the §4.3 DIVIDE issue gate — the
    // scheduler's one surviving unit-busy poll besides the LDST FIFO
    // accessors; FULL occupancy, face through drain).
    output logic                                   busy_q,

    // Backward control in (COMBINATIONAL: wb_arbiter's §4.7 grant; asserted
    // only while dv_valid_q, and legal on a FROZEN cycle — the completion
    // slot clears on it regardless of wb_stall_q, see FREEZE).
    input  logic                                   dv_take,

    // Backward control in (REGISTERED backward: wb_arbiter's §4.7 stall,
    // computed last cycle and consumed this one; asserted = frozen — gates
    // every register in this unit except the dv_take grant clear).
    input  logic                                   wb_stall_q
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int unsigned LANES     = dispatch_pkg::LANES;
    localparam int unsigned WORD_W    = dispatch_pkg::WORD_W;
    localparam int unsigned WARP_W    = dispatch_pkg::WARP_W;
    localparam int unsigned DEST_W    = dispatch_pkg::DEST_W;
    localparam int unsigned OPERAND_W = dispatch_pkg::OPERAND_W;
    localparam int unsigned DLANES    = dispatch_pkg::DIV_LANES;      // 4
    localparam int unsigned DGROUPS   = dispatch_pkg::DIV_GROUPS;     // 8
    localparam int unsigned DLC_W     = dispatch_pkg::DIV_DLC_W;      // 9

    // The face -> reserved-slot distance the down-counter loads:
    // THE IDENTITY IS INVARIANT UNDER THE ISSUE STAGE'S RANK COUNT: the face
    // and the reserved slot move together, cycle for cycle, so deepening the
    // issue path never re-times this counter.
    // (elig + 279) - (elig + 4) = DIV_WC_COMPUTE + 3.
    localparam logic [DLC_W-1:0] DLC_LOAD =
        DLC_W'(dispatch_pkg::DIV_WC_COMPUTE + 3);

    // =========================================================================
    // Face decode
    // =========================================================================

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
    assign face_wb = dp_bundle_q.has_rd && (dp_bundle_q.rd != 5'd0);

    // Per-group active vector: a group participates iff it has at least one
    // ACTIVE lane; a warp with none degenerates to group 0 alone (the sim's
    // K = 3 floor — its lanes are all inactive, so its cursors load empty
    // and the group spends INIT + 1 iterate + FIXUP).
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

    // First active group as a ONE-HOT, by per-bit prefix NOR (no carry, no
    // fallback mux in front: bit g fires iff group g is active with nothing
    // below it, and the no-active-group degenerate case folds into bit 0
    // directly — each bit is one wide gate off face_grp_act). face_eff_act
    // keeps the fallback for the sequencer's rem_act_q seed.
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

    // =========================================================================
    // The captured op: operand ranks, sideband, group sequencer state
    // =========================================================================

    // no-reset: the operand ranks and sideband are consumed only while the
    // sequencer runs (run_q/init_v_q/fix_v_q, all reset) — every read is
    // take-initialized.
    logic [OPERAND_W-1:0] rs1_q;
    logic [OPERAND_W-1:0] rs2_q;
    logic [WARP_W-1:0]    cap_warp_q;
    logic [DEST_W-1:0]    cap_dest_q;
    logic [LANES-1:0]     cap_mask_q;
    logic                 cap_wb_q;
    logic                 cap_signed_q;
    // The remainder-select flag, one dont_merge copy per lane slot: it
    // steers every FIXUP result mux and the per-slot dzres_q loads, and the
    // replication localizes that fan-out the same way the steer registers do.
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

    // The group sequencer. run_q spans the whole group schedule (INIT of the
    // first group through the last group's FIXUP); init_v_q and fix_v_q are
    // its one-cycle phase pulses (an iterate cycle is run_q with neither).
    // grp_oh_q is the group being processed, kept ONE-HOT — REGISTERED a
    // cycle ahead of its INIT (at the face for the first group, at the
    // previous group's FIXUP edge otherwise); it steers only the FIXUP
    // drain-rank demux — the operand select runs a cycle earlier still, into
    // the sel_* registers below. rem_act_q holds the groups still to run
    // (the current one already cleared).
    logic                 run_q;
    logic                 sel_v_q;
    logic                 init_v_q;
    logic                 fix_v_q;
    logic [DGROUPS-1:0]   grp_oh_q;
    logic [DGROUPS-1:0]   rem_act_q;

    // The next remaining group, one-hot (per-bit prefix NOR off the
    // REGISTERED remaining-groups mask — same form as face_oh, no carry).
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

    // Group-advance: every lane of the running group stands at-or-below bit
    // 0 (a held/empty cursor included), i.e. the group's last iterate cycle.
    // A 4-lane reduce — declared here, driven lane-wise below.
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

    // =========================================================================
    // The pre-selected group operands (the INIT cone's launch registers)
    // =========================================================================

    // The next group's 4 lanes are selected out of the CAPTURED operand
    // ranks a cycle BEFORE that group's INIT — during the dedicated SELECT
    // cycle for the first group, at a FIXUP edge otherwise — so INIT's
    // sign/magnitude + msb cone launches from these per-slot registers, not
    // from a 2,048-bit rank select. Both the source (the ranks) and the
    // steer (grp_oh_q during SELECT, next_oh — off the registered
    // rem_act_q — at a FIXUP edge) are REGISTERED, and the per-slot operand
    // SIGN flags register here too, so INIT's negate selects launch from
    // dedicated flops rather than the shared signed-mode flag. no-reset:
    // consumed only during init_v_q (reset), always loaded the cycle before.
    logic [DLANES-1:0][WORD_W-1:0] sel_s1_q;
    logic [DLANES-1:0][WORD_W-1:0] sel_s2_q;
    logic [DLANES-1:0][WORD_W-1:0] sel_amag_q;
    logic [DLANES-1:0]             sel_act_q;
    logic [DLANES-1:0]             sel_s1n_q;
    logic [DLANES-1:0]             sel_s2n_q;

    logic sel_load;
    assign sel_load = sel_v_q || (fix_v_q && !last_group);

    // Per-slot STEER registers, loaded a cycle ahead of every consuming
    // sel_load edge — at the face for the SELECT-cycle load (the first
    // group's one-hot), at each group's INIT edge for that group's
    // FIXUP-edge load (the next group's one-hot; rem_act_q is stable from
    // its last take/FIXUP-edge update through the whole group, so the
    // prefix one-hot is settled register data here). One dont_merge copy per
    // lane slot: each slot's AND-OR plane launches from its own local 8
    // flops with zero combinational select depth — the replication pattern
    // that localizes a few-net-into-thousands-of-loads routing tail.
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

    // The dividend MAGNITUDE registers at the select edge too — the INIT
    // cursor derivation is then an msb reduce off a register, with no negate
    // carry in front of it (the divisor's negate stays at INIT, where it
    // feeds the d_mag_q register directly with nothing downstream).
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

    // =========================================================================
    // The narrow lane datapath: INIT convert, ITERATE step, FIXUP negate
    // =========================================================================

    logic [DLANES-1:0][WORD_W-1:0] fix_out;   // the FIXUP-cycle results
    logic [DLANES-1:0]             lane_unused;

    // genvar declarations outside the generate region entirely (the Quartus
    // frontend gap the coding standard pins — gc serves the nested per-lane
    // cursor loop).
    genvar gl;
    genvar gc;
    generate
    for (gl = 0; gl < DLANES; gl++) begin : g_lane
        // ---- INIT: sign/magnitude + cursor at msb, off the PRE-SELECTED
        // per-slot registers (the rank select ran a cycle earlier).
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

        // |INT_MIN| = 0x8000_0000 is its own two's complement — the negate
        // yields the correct magnitude bits, and the RV32M overflow corner
        // (INT_MIN / -1 = INT_MIN, remainder 0) falls out of the magnitude
        // arithmetic: |INT_MIN|/1 = 0x8000_0000 with matching signs, so no
        // special case exists anywhere in this unit. The dividend magnitude
        // was pre-negated at the select edge (sel_amag_q); the divisor's
        // negate runs here, feeding the d_mag_q register directly.
        logic [WORD_W-1:0] i_amag;
        logic [WORD_W-1:0] i_dmag;
        assign i_amag = sel_amag_q[gl];
        assign i_dmag = i_s2n ? (32'd0 - s2) : s2;

        // The cursor one-hot at the dividend magnitude's msb; empty for a
        // zero dividend (its quotient/remainder are already the registered
        // zeros) or an INACTIVE lane (§2.6 — a stale operand must not
        // lengthen the group; the group's k_g >= 1 floor is the iterate
        // phase's own minimum cycle).
        logic [WORD_W-1:0] init_cursor;
        for (gc = 0; gc < WORD_W; gc++) begin : g_cursor
            if (gc == WORD_W - 1) begin : g_top
                assign init_cursor[gc] = i_amag[gc];
            end else begin : g_mid
                assign init_cursor[gc] = i_amag[gc]
                                      && (i_amag[WORD_W-1:gc+1] == '0);
            end
        end

        // ---- lane iteration state -------------------------------------------
        // no-reset: all lane state is INIT-initialized and consumed only
        // while the sequencer (reset) selects the iterate/fixup paths.
        logic [WORD_W-1:0] a_mag_q;
        logic [WORD_W-1:0] d_mag_q;
        logic [WORD_W-1:0] r_q;
        logic [WORD_W-1:0] quo_q;
        logic [WORD_W-1:0] cursor_q;
        logic              abit_q;     // the NEXT iteration's dividend bit,
                                       // selected one cycle early (the
                                       // cursor walk is deterministic) so
                                       // the loop-carried subtract starts
                                       // at a flop, not a select cone
        logic [WORD_W-1:0] dzres_q;    // the precomputed divide-by-zero
                                       // RESULT (REM: the raw dividend;
                                       // DIV: all ones)
        logic              qneg_q;
        logic              rneg_q;
        logic              dz_q;

        // ---- ITERATE: one restoring step at the pre-registered bit ---------
        logic [32:0] rext;
        logic [33:0] sub;
        logic        qb;
        logic [WORD_W-1:0] r_nxt;
        logic [WORD_W-1:0] quo_nxt;
        assign rext    = {r_q, abit_q};
        assign sub     = {1'b0, rext} - {2'b00, d_mag_q};
        assign qb      = !sub[33];
        // qb: rext - d_mag < d_mag <= 2^32-1; !qb: rext < d_mag — either way
        // the surviving value fits WORD_W bits. (The r < d invariant this
        // rests on fails for d_mag == 0, where rext[32] can reach 1 — safe
        // only because dz_q selects dzres_q at FIXUP, never r_q/quo_q.)
        assign r_nxt   = qb ? sub[WORD_W-1:0] : rext[WORD_W-1:0];
        assign quo_nxt = {quo_q[WORD_W-2:0], qb};

        // The NEXT iteration's bit, selected against the shifted cursor.
        logic abit_nxt;
        assign abit_nxt = |(a_mag_q & {1'b0, cursor_q[WORD_W-1:1]});

        logic lane_iterating;
        assign lane_iterating = (cursor_q != '0);
        // The lane's done state ONE CYCLE AHEAD: after the shift the cursor
        // sits at-or-below bit 0 iff nothing stands above bit 0 now — true
        // for a held (already-empty) cursor too, so no active qualifier is
        // needed. Feeds the 4-lane group-advance reduce.
        assign lane_done_nxt[gl] = !(|cursor_q[WORD_W-1:1]);

        always_ff @(posedge clk) begin
            if (!wb_stall_q) begin
                if (init_v_q) begin
                    a_mag_q  <= i_amag;
                    d_mag_q  <= i_dmag;
                    r_q      <= '0;
                    quo_q    <= '0;
                    cursor_q <= lane_active ? init_cursor : '0;
                    // The first bit IS the msb: the cursor is one-hot at
                    // msb(|dividend|), where the magnitude reads 1 by
                    // definition — so the preload is just dividend != 0
                    // (magnitude nonzero iff the raw word is), with no
                    // negate or msb chain in front of it.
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

        // ---- FIXUP (the cycle AFTER the group's last iteration) ------------
        // The last iteration's keep/restore already landed in r_q/quo_q at
        // the completing edge, so the fixup is one conditional negate per
        // result off the lane's own registers, with a full cycle to itself
        // (RV32M: quotient negative iff the operand signs differ, remainder
        // takes the dividend's sign; the divide-by-zero result was
        // precomputed into dzres_q at INIT). A zero-dividend lane never
        // iterated: its registered zeros are already the RV32M results.
        logic [WORD_W-1:0] fix_rem;
        logic [WORD_W-1:0] fix_quo;
        assign fix_rem = rneg_q ? (32'd0 - r_q) : r_q;
        assign fix_quo = qneg_q ? (32'd0 - quo_q) : quo_q;
        assign fix_out[gl] = dz_q ? dzres_q : (cap_rem_q[gl] ? fix_rem : fix_quo);

        // sub[32] never reaches a consumer (the keep/restore select reads
        // [31:0] and the sign reads [33]); folded below.
        assign lane_unused[gl] = sub[32];
    end
    endgenerate

    // =========================================================================
    // The drain registers (the §4.6 completion slot) and the PUSH stage
    // =========================================================================

    // Each group's fixed-up results land DIRECTLY in the drain data
    // register's lanes at that group's FIXUP edge — dv_data_q is consumed
    // only under dv_valid_q (no-reset), so the progressive loads are
    // invisible downstream and the 1,024-bit rank needs no second copy. One
    // process owns the whole register; the one-hot group pointer steers the
    // per-group write enables directly.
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

    // The PUSH stage: one cycle after the last group's FIXUP, loading the
    // sideband and raising dv_valid_q. An x0/no-rd op raises no push — §4.7's
    // no-obligation rule — and the unit frees at its last FIXUP edge.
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

    // dv_valid_q's next-state ABSENT A GRANT, shared with the due register
    // below: set at the PUSH edge, held otherwise. The grant is not a term
    // here — it takes priority over the whole freeze one level up, so both
    // registers evaluate this expression only on ungranted edges. Push and
    // grant never coincide anyway (a new push cannot occur while a result is
    // presented — the busy gate keeps a successor out).
    assign dv_valid_nxt = push_v_q || dv_valid_q;
    // GRANT CLEAR — EXEMPT FROM THE FREEZE (§4.7). The arbiter may grant on a
    // frozen cycle (a held due divide, or an opportunistic drain on the cycle
    // after a collision), so the take wins over wb_stall_q: a gated clear
    // would re-present the same result and double-drain it.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dv_valid_q <= 1'b0;
        end else if (dv_take) begin
            dv_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            dv_valid_q <= dv_valid_nxt;
        end
    end

    // =========================================================================
    // Occupancy, the reserved-slot counter, dv_due_q
    // =========================================================================

    // FULL occupancy (§4.3/§4.6): set at the face, held through compute, the
    // PUSH stage and the drain wait; cleared by the arbiter's grant — or,
    // for an op that presents no writeback, at its last FIXUP edge. The grant
    // clear is exempt from the freeze alongside dv_valid_q's (a frozen cycle
    // may carry a grant), and cannot race the face: take demands !busy_q while
    // dv_take demands dv_valid_q, which implies busy_q.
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

    // The reserved-slot down-counter: loaded at the face with the
    // face -> reserved-slot distance, decrementing once per non-stalled
    // cycle, saturating at zero (the sim's `>=` due robustness).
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

    // dv_due_q: "the result standing next cycle has reached its reserved
    // slot". The counter value after this edge's decrement is at-or-below
    // one exactly from the edge preceding the reserved-slot cycle onward
    // (derivation in the header); the valid term mirrors dv_valid_q's own
    // next-state.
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

    // The bundle's rs1/rs2 read ADDRESSES served opcol's GPRF drive; pc/imm
    // and op[9:2] carry nothing for DIVIDE (§4.5).
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.pc, dp_bundle_q.imm,
                             dp_bundle_q.op[9:2], dp_bundle_q.rs1,
                             dp_bundle_q.rs2, lane_unused};

endmodule
