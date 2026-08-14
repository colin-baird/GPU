// divide_unit — the iterative divide unit and its local dispatch controller
// (spec §4.5/§4.6): the LANES-lane radix-2 restoring divider with the
// leading-zero-skip EARLY-OUT, the §4.6 completion FIFO with its
// reserved-slot deadline rail, and the §4.7 dv_* writeback-arbiter client.
// One module is both the unit and its dispatch controller: the compute slot
// holds exactly one warp (all 32 lanes divide in parallel), so the controller
// is the per-lane iteration state plus the completion FIFO. Sim mirror:
// timing/divide_unit.cpp (DivideUnit).
//
// STRUCTURE — FACE, ITERATE, FIXUP, PUSH.
//   FACE — the face cycle converts each lane's operands to sign/magnitude
//     form (DIV/REM negate per the RV32M rules; DIVU/REMU pass through),
//     performs ITERATION 1 in reduced form — starting at the dividend's
//     most-significant set bit the partial remainder after one step is a
//     single bit, so the step is a handful of gates, not a subtract — and
//     registers the per-lane iteration state: the magnitudes, the running
//     remainder/quotient, and a one-hot BIT CURSOR at the next dividend bit
//     (msb-1), empty for a lane already finished (|dividend| <= 1, or an
//     inactive lane — §2.6: a stale lane must not lengthen the operation).
//   ITERATE — each subsequent non-stalled cycle every unfinished lane
//     performs one restoring step at its own cursor position (trial
//     subtract, keep-or-restore, quotient shift) and shifts the cursor
//     right. A finished lane holds; lanes finish at their own msb+1 counts.
//   FIXUP — the cycle AFTER the last unfinished lane processes bit 0 (that
//     completing cycle is the warp's clamp(max over active lanes of
//     msb(|dividend|)+1, 1, 32)-th compute cycle, the §4.6 iteration-count
//     rule). Every lane's final raw remainder/quotient landed in its own
//     registers at the completing edge — a k = 1 warp's face init included —
//     so the RV32M fixup (quotient/remainder sign restore off the lane
//     registers; the divide-by-zero result precomputed into dzres_q at the
//     face; the INT_MIN corner falls out of the magnitude arithmetic) is one
//     conditional negate per result with a full cycle to itself, and its
//     output lands in the RESULT RANK beside the op's sideband.
//   PUSH — the next cycle presents the result rank to the completion FIFO:
//     a register-to-register hop that gives the 32-lane -> 1,064-bit head
//     span a full cycle of routing (the P38 round-1/2 lesson: both the
//     serial fixup-after-subtract and the completion fan-out are placement-
//     bound at this width, and each needs its own cycle).
//
// SCHEDULE (§4.6/§4.7). Issue at N -> the dispatch face stands during N+2
// (opcol's dp_* rank plus gprf_file's read-data registers) = the FACE cycle
// = compute cycle 1 -> compute cycles 2..k during N+3..N+k+1 -> FIXUP during
// N+k+2, PUSH during N+k+3 with the completion-FIFO push landing at its end,
// so dv_valid_q presents from N+k+4. The reserved writeback slot is N + 36
// (kIssueToWritebackOffset[DIVIDE] = DIV_MAX_ITER + 4): for the worst case
// k = 32 the push lands at the end of N+35 already DUE, and the arbiter
// consumes at exactly N+36; for every smaller k the result waits in the
// FIFO — due at N+36, drained opportunistically earlier whenever the
// arbiter's port is idle (§4.7 tier 4).
//
// DIVERGENCE LEDGER (the standing small-divergence policy).
//   D1 (USER-AUTHORIZED 2026-08-14) — the FIXUP and PUSH stages:
//       kIssueToWritebackOffset[DIVIDE] 34 -> 36, the writeback bitmap
//       length 35 -> 37 — **ADOPTED at the same-day realignment**: the sim
//       DivideUnit carries the two-stage completion pipe, spec
//       §4.3/§4.6/§4.7 carry the offset-36 schedule. The P38 round-1/2
//       fits had measured the single-cycle completion red (-11.0 / -5.989,
//       the second at 66% interconnect on the fixup and fan-out cones).
//       Compute cadence, the early-out count k, and busy_q are unchanged —
//       only the completion offset moved.
// Ledger state: EMPTY — D1 ADOPTED; sim, spec §4.3/§4.6/§4.7 and this unit
// all carry the offset-36 schedule.
//
// THE DEADLINE RAIL AND dv_due_q (§4.6). Deadlines are absolute logical-clock
// values: lc_q advances once per non-stalled cycle (the same gating as the
// scheduler's writeback bitmap, so the two never drift — a §4.7 freeze holds
// both), wrapping at 2*DIV_MAX_ITER, which is comparison-safe because every
// in-flight deadline is at most DIV_MAX_ITER+4 logical cycles out. An op's
// deadline is fixed at the FACE (lc_q + DIV_MAX_ITER + 4 - 2 = lc_q + 34,
// k-independent — the reserved slot is a function of the issue cycle alone)
// and rides beside the compute; at the push it enters the rail — a compacted
// shift array that mirrors the completion FIFO's push/pop exactly, kept
// outside the FIFO because computing NEXT cycle's due bit needs the deadline
// BEHIND the head (entry #2), which no generic FIFO face exports. dv_due_q
// is a true register: each non-stalled edge captures "the head standing next
// cycle has reached its deadline". The reachable case is exact equality; the
// wrapped-negative window term mirrors the sim's `>=` robustness and is
// unreachable under the §4.3 bitmap contract (a due divide is consumed or
// the front end is frozen).
//
// THE COMPLETION FIFO (§4.6). fifo_mlab at DEPTH 32 — the MLAB ring's
// native full bank. Occupancy bound: an entry lives only while its issue
// cycle is within the 36-cycle reserved-slot horizon (§4.6's load proof),
// and §4.3 spaces DIVIDE issues at least kDivideTravelWindow (= 3) cycles
// apart (the unit_busy_[DIVIDE] countdown armed at every divide issue — a
// k = 1 divide's busy_q never rises, so the window is what spaces it), so
// at most ceil(32/3) = 11 entries ever coexist and DEPTH 32 never fills;
// the unit gates no accept on FIFO occupancy, exactly the sim's contract.
// The §4.3 spacing is an INPUT CONTRACT here, the same posture as
// multiply_unit's GROUPS-spaced accept: faces arriving closer than the
// travel window are impossible from the integrated scheduler, and an
// unspaced k = 1 flood (one accept per cycle, takes delayed to their
// reserved slots) would sustain exactly 32 buffered results and overflow.
// dv_take pops the front; the §4.7 lattice asserts dv_take only when the
// divide wins the port (w_div implies no LDST source present, so a take
// never coincides with wb_stall).
//
// BUSY (§4.3). busy_q is COMPUTE occupancy only — set while a warp iterates,
// clear after the last iteration (the fixup/push pipe is NOT compute
// occupancy), NEVER extended by buffered results — and
// is one of the two surviving scheduler->unit backward reads (the sim's
// DivideUnit::current_busy(), REGISTERED). A k = 1 divide completes in its
// face cycle and busy_q never rises; the scheduler's §4.3 travel window
// covers the cycles before busy_q is observable. Accept while busy is
// ILLEGAL from the integrated scheduler (the busy gate) and clobbers the
// drain exactly as the sim's accept() would — no guard exists, matching
// multiply_unit's unspaced-accept posture.
//
// FREEZE (§4.7 writeback stall). wb_stall gates every register — the lane
// state, the capture rank, busy_q, lc_q, the fixup/push pipe, the FIFO (its
// stall pin), the rail and dv_due_q — so a stalled cycle holds everything
// and re-evaluates identically. The unit has no once-per-op side effects,
// so it needs no was_stalled_q dedup.
//
// x0 / NO-WRITEBACK (§4.7): an op with !has_rd or rd == x0 computes normally
// (it consumed its issue slot and the compute occupancy) but pushes NOTHING
// into the completion FIFO — it reserved no bitmap slot and must present no
// writeback obligation.
//
// PANIC-DRAIN QUERY (§4.5): busy_q || fx_v_q || push_v_q || dv_valid_q is
// the unit's occupancy — an op in its FACE cycle is still opcol's
// dp_valid_q. No dedicated port.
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
    // dv_* slice — the completion-FIFO front and its due bit).
    output logic                                   dv_valid_q,
    output logic                                   dv_due_q,
    output logic [dispatch_pkg::WARP_W-1:0]        dv_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        dv_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         dv_mask_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dv_data_q,

    // Backward occupancy out (REGISTERED: the §4.3 DIVIDE issue gate — the
    // scheduler's one surviving unit-busy poll besides the LDST FIFO
    // accessors; compute occupancy only).
    output logic                                   busy_q,

    // Backward control in (COMBINATIONAL: wb_arbiter's §4.7 grant; asserted
    // only while dv_valid_q, and never together with wb_stall — pops the
    // completion-FIFO front).
    input  logic                                   dv_take,

    // Backward control in (COMBINATIONAL: wb_arbiter's §4.7 stall;
    // asserted = blocking — gates every register in this unit).
    input  logic                                   wb_stall
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int unsigned LANES     = dispatch_pkg::LANES;
    localparam int unsigned WORD_W    = dispatch_pkg::WORD_W;
    localparam int unsigned WARP_W    = dispatch_pkg::WARP_W;
    localparam int unsigned DEST_W    = dispatch_pkg::DEST_W;
    localparam int unsigned OPERAND_W = dispatch_pkg::OPERAND_W;
    localparam int unsigned LC_W      = dispatch_pkg::DIV_LC_W;      // 6

    // Completion-FIFO geometry (header note: DEPTH 32 covers the <= ~11
    // occupancy bound under the §4.3 issue spacing, with the unspaced flood's
    // 32 as the absolute ceiling, and is the MLAB ring's native bank).
    localparam int unsigned CQ_DEPTH = 32;
    localparam int unsigned CQ_W     = WARP_W + DEST_W + LANES + OPERAND_W;
    localparam int unsigned CQ_CNT_W = $clog2(CQ_DEPTH + 1);         // 6

    // The face-cycle deadline offset: lc value at the reserved slot minus lc
    // value at the face = (issue + 36) - (issue + 2) = DIV_MAX_ITER + 2 (the
    // fixup and push stages).
    localparam logic [LC_W-1:0] DL_OFFSET =
        dispatch_pkg::DIV_MAX_ITER[LC_W-1:0] + 6'd2;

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

    // =========================================================================
    // The lane datapath: FACE init, ITERATE step, COMPLETE fixup
    // =========================================================================

    // Cross-lane collections (assigned lane-wise inside the generate).
    logic [LANES-1:0]     face_lane_done;   // lane finishes IN the face cycle
    logic [LANES-1:0]     iter_lane_done;   // lane finished at this iteration
    logic [OPERAND_W-1:0] fix_flat;         // per-lane fixed-up results
                                            // (the FIXUP-cycle values)
    logic [LANES-1:0]     lane_unused;      // per-lane fold-away bits

    // Warp-wide op capture (no-reset: consumed only while busy_q (reset) or
    // via the push muxes under `complete`, both take-initialized).
    logic cap_rem_q;

    // genvar declarations outside the generate region entirely (the Quartus
    // frontend gap the coding standard pins — gc serves the nested per-lane
    // cursor loop).
    genvar gl;
    genvar gc;
    generate
    for (gl = 0; gl < LANES; gl++) begin : g_lane
        // ---- FACE: sign/magnitude, reduced iteration 1, cursor init --------
        logic [WORD_W-1:0] s1;
        logic [WORD_W-1:0] s2;
        assign s1 = dp_rs1_q[gl*WORD_W +: WORD_W];
        assign s2 = dp_rs2_q[gl*WORD_W +: WORD_W];

        logic f_s1n;
        logic f_s2n;
        logic f_qneg;
        assign f_s1n  = face_signed && s1[WORD_W-1];
        assign f_s2n  = face_signed && s2[WORD_W-1];
        assign f_qneg = face_signed && (s1[WORD_W-1] ^ s2[WORD_W-1]);

        // |INT_MIN| = 0x8000_0000 is its own two's complement — the negate
        // yields the correct magnitude bits, and the RV32M overflow corner
        // (INT_MIN / -1 = INT_MIN, remainder 0) falls out of the magnitude
        // arithmetic: |INT_MIN|/1 = 0x8000_0000 with matching signs, so no
        // special case exists anywhere in this unit.
        logic [WORD_W-1:0] f_amag;
        logic [WORD_W-1:0] f_dmag;
        assign f_amag = f_s1n ? (32'd0 - s1) : s1;
        assign f_dmag = f_s2n ? (32'd0 - s2) : s2;

        // Divisor classification off the RAW operand, in parallel with the
        // negates: d_mag == 0 iff s2 == 0; d_mag == 1 iff s2 == 1 or (signed)
        // s2 == -1.
        logic f_dzero;
        logic f_done_mag;
        assign f_dzero    = (s2 == 32'd0);
        assign f_done_mag = (s2 == 32'd1)
                         || (face_signed && (s2 == 32'hFFFF_FFFF));

        // Reduced iteration 1 at the dividend's msb: the shifted-in bit is 1
        // for any non-zero dividend (it IS the msb) and 0 for a zero one, so
        // the trial subtract collapses to the d<=1 classification above.
        //   q1 = (bit >= d_mag); r1 = q1 ? bit - d_mag : bit.
        logic f_anz;
        logic f_q1;
        logic f_r0;
        assign f_anz = |s1;
        assign f_q1  = f_anz ? (f_dzero || f_done_mag) : f_dzero;
        assign f_r0  = f_anz && !f_done_mag;

        // The lane finishes IN the face cycle iff |dividend| <= 1 (the k = 1
        // early-out floor) or the lane is INACTIVE (§2.6: a stale lane's
        // dividend must not lengthen the warp's count). Classified off the
        // RAW operand — |s1| <= 1 iff s1 in {0, 1} or (signed) -1 — so the
        // completion cone carries no negate and no cursor logic (the P38
        // round-1 violator family: the k = 1 face path into the FIFO head
        // and due registers must stay carry-free end to end).
        logic f_mag_le1;
        assign f_mag_le1 = (s1 == 32'd0) || (s1 == 32'd1)
                        || (face_signed && (s1 == 32'hFFFF_FFFF));
        assign face_lane_done[gl] = !dp_bundle_q.active_mask[gl] || f_mag_le1;

        // The bit cursor: one-hot at msb-1 over dividend bits [30:0] — the
        // highest-set one-hot of f_amag[31:1], shifted down one; empty in
        // exactly the face_lane_done cases above. Each bit is its own
        // constant-slice reduction (no suffix chain — every intermediate of
        // a serial chain is consumed by a lower bit, so synthesis cannot
        // tree it; independent reductions it can). The cursor only feeds
        // the cursor_q register, never the completion cone.
        logic [WORD_W-2:0] f_cursor;
        for (gc = 1; gc < WORD_W; gc++) begin : g_cursor
            if (gc == WORD_W - 1) begin : g_top
                assign f_cursor[gc-1] = dp_bundle_q.active_mask[gl]
                                     && f_amag[gc];
            end else begin : g_mid
                assign f_cursor[gc-1] = dp_bundle_q.active_mask[gl]
                                     && f_amag[gc]
                                     && (f_amag[WORD_W-1:gc+1] == '0);
            end
        end

        // ---- lane iteration state ------------------------------------------
        // no-reset: all lane state is take-initialized and consumed only
        // while busy_q (reset) selects the iterate/complete paths.
        // a_mag_q holds dividend-magnitude bits [30:0] only: bit 31 is
        // processed AT the face (iteration 1) and never re-read — the
        // cursor walks [30:0].
        logic [WORD_W-2:0]  a_mag_q;
        logic [WORD_W-1:0]  d_mag_q;
        logic [WORD_W-1:0]  r_q;
        logic [WORD_W-1:0]  quo_q;
        logic [WORD_W-2:0]  cursor_q;
        logic [WORD_W-1:0]  dzres_q;    // the precomputed divide-by-zero
                                        // RESULT (REM: the raw dividend;
                                        // DIV: all ones) — carry-free at the
                                        // face, so the completion fixup's
                                        // dz arm is a register read
        logic               qneg_q;
        logic               rneg_q;
        logic               dz_q;

        // ---- ITERATE: one restoring step at the cursor ---------------------
        logic        abit;
        logic [32:0] rext;
        logic [33:0] sub;
        logic        qb;
        logic [WORD_W-1:0] r_nxt;
        logic [WORD_W-1:0] quo_nxt;
        assign abit    = |(a_mag_q & cursor_q);
        assign rext    = {r_q, abit};
        assign sub     = {1'b0, rext} - {2'b00, d_mag_q};
        assign qb      = !sub[33];
        // qb: rext - d_mag < d_mag <= 2^32-1; !qb: rext < d_mag — either way
        // the surviving value fits WORD_W bits and the dropped top bits are
        // structurally zero.
        assign r_nxt   = qb ? sub[WORD_W-1:0] : rext[WORD_W-1:0];
        assign quo_nxt = {quo_q[WORD_W-2:0], qb};

        logic lane_active;
        assign lane_active = (cursor_q != '0);
        assign iter_lane_done[gl] = !(|cursor_q[WORD_W-2:1]);

        always_ff @(posedge clk) begin
            if (!wb_stall) begin
                if (take) begin
                    a_mag_q  <= f_amag[WORD_W-2:0];
                    d_mag_q  <= f_dmag;
                    r_q      <= {31'd0, f_r0};
                    quo_q    <= {31'd0, f_q1};
                    cursor_q <= f_cursor;
                    dzres_q  <= face_rem ? s1 : {WORD_W{1'b1}};
                    qneg_q   <= f_qneg;
                    rneg_q   <= f_s1n;
                    dz_q     <= f_dzero;
                end else if (busy_q && lane_active) begin
                    r_q      <= r_nxt;
                    quo_q    <= quo_nxt;
                    cursor_q <= {1'b0, cursor_q[WORD_W-2:1]};
                end
            end
        end

        // ---- FIXUP (the cycle AFTER the last iteration): the RV32M result --
        // Every lane is uniform here — the last iteration's keep/restore
        // already landed in r_q/quo_q at the completing edge (a k = 1 warp's
        // face init included), so the fixup is one conditional negate per
        // result off the lane's own registers, with a full cycle to itself
        // and no subtract in front of it (RV32M: quotient negative iff the
        // operand signs differ, remainder takes the dividend's sign; the
        // divide-by-zero result was precomputed into dzres_q at the face).
        logic [WORD_W-1:0] fix_rem;
        logic [WORD_W-1:0] fix_quo;
        assign fix_rem = rneg_q ? (32'd0 - r_q) : r_q;
        assign fix_quo = qneg_q ? (32'd0 - quo_q) : quo_q;
        assign fix_flat[gl*WORD_W +: WORD_W] =
            dz_q ? dzres_q : (cap_rem_q ? fix_rem : fix_quo);

        // sub[32] never reaches a consumer (the keep/restore select reads
        // [31:0] and the sign reads [33]); folded into the module-level
        // unused fold.
        assign lane_unused[gl] = sub[32];
    end
    endgenerate

    // =========================================================================
    // Warp control: completion, busy, the op capture rank
    // =========================================================================

    logic complete;
    assign complete = take ? (&face_lane_done)
                           : (busy_q && (&iter_lane_done));

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy_q <= 1'b0;
        end else if (!wb_stall) begin
            busy_q <= (take || busy_q) && !complete;
        end
    end

    // The FIXUP-stage valid: the warp completed its last iteration at the
    // previous edge, so this cycle the lane registers hold the final raw
    // values and the per-lane fixup runs. Single-slot by the §4.3 issue
    // spacing: the next face cannot arrive before the completing warp's
    // lane and capture registers are read (busy_q clears at the completing
    // edge, so the earliest next face trails the fixup cycle by two).
    logic fx_v_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fx_v_q <= 1'b0;
        end else if (!wb_stall) begin
            fx_v_q <= complete;
        end
    end

    // The logical clock (header note): one step per non-stalled cycle.
    logic [LC_W-1:0] lc_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lc_q <= '0;
        end else if (!wb_stall) begin
            lc_q <= lc_q + 6'd1;
        end
    end

    // This cycle's face deadline (k-independent — fixed by the issue cycle).
    logic [LC_W-1:0] dl_face;
    assign dl_face = lc_q + DL_OFFSET;

    // no-reset: the capture rank is consumed only via the push muxes under
    // `complete`, and complete's non-face arm requires busy_q (reset) — every
    // read is take-initialized.
    logic [WARP_W-1:0] cap_warp_q;
    logic [DEST_W-1:0] cap_dest_q;
    logic [LANES-1:0]  cap_mask_q;
    logic              cap_wb_q;
    logic [LC_W-1:0]   cap_dl_q;
    always_ff @(posedge clk) begin
        if (!wb_stall && take) begin
            cap_warp_q <= dp_bundle_q.warp;
            cap_dest_q <= dp_bundle_q.rd;
            cap_mask_q <= dp_bundle_q.active_mask;
            cap_wb_q   <= face_wb;
            cap_rem_q  <= face_rem;
            // The reserved-slot deadline (dl_face — fixed at the face).
            cap_dl_q   <= dl_face;
        end
    end

    // =========================================================================
    // The result rank (PUSH stage) + the completion FIFO + its deadline rail
    // =========================================================================

    // The fixed-up results and their sideband land in a rank at the end of
    // the FIXUP cycle; the PUSH cycle presents the rank to the FIFO — a
    // register-to-register hop that gives the 32-lane → 1,064-bit head span
    // a full cycle of nothing but routing and the capture mux. A k = 1 warp
    // takes the identical path: its face IS its completing edge, so every
    // push field reads the capture rank, never the face.
    logic                 push_v_q;
    logic [WARP_W-1:0]    res_warp_q;
    logic [DEST_W-1:0]    res_dest_q;
    logic [LANES-1:0]     res_mask_q;
    logic [LC_W-1:0]      res_dl_q;
    logic [OPERAND_W-1:0] res_data_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            push_v_q <= 1'b0;
        end else if (!wb_stall) begin
            // An x0/no-rd op reaches the fixup like any other (it consumed
            // its compute) but raises no push — §4.7's no-obligation rule.
            push_v_q <= fx_v_q && cap_wb_q;
        end
    end
    // no-reset: the rank is only consumed while push_v_q (reset) presents it.
    always_ff @(posedge clk) begin
        if (!wb_stall && fx_v_q) begin
            res_warp_q <= cap_warp_q;
            res_dest_q <= cap_dest_q;
            res_mask_q <= cap_mask_q;
            res_dl_q   <= cap_dl_q;
            res_data_q <= fix_flat;
        end
    end

    logic cq_push;
    logic [LC_W-1:0] push_dl;
    assign cq_push = push_v_q;
    assign push_dl = res_dl_q;

    logic                cq_head_valid_q;
    logic [CQ_W-1:0]     cq_head_data_q;
    logic                cq_full_q;
    logic [CQ_CNT_W-1:0] cq_size_q;
    logic [CQ_CNT_W:0]   cq_pushes_q;

    // Never full (§4.6 load-proof bound, header note), so the push needs no
    // occupancy gate; pop is the arbiter's grant, asserted only while
    // dv_valid_q.
    fifo_mlab #(
        .WIDTH (CQ_W),
        .DEPTH (CQ_DEPTH)
    ) u_cq (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (cq_push),
        .push_data    ({res_warp_q, res_dest_q, res_mask_q, res_data_q}),
        .head_valid_q (cq_head_valid_q),
        .head_data_q  (cq_head_data_q),
        .full_q       (cq_full_q),
        .size_q       (cq_size_q),
        .pushes_q     (cq_pushes_q),
        .pop          (dv_take),
        .stall        (wb_stall)
    );

    assign dv_valid_q = cq_head_valid_q;
    assign {dv_warp_q, dv_dest_q, dv_mask_q, dv_data_q} = cq_head_data_q;

    // ---- the deadline rail --------------------------------------------------
    // A compacted shift array mirroring u_cq's push/pop exactly (fifo_reg's
    // storage discipline at LC_W bits), so entry #2's deadline is visible for
    // the due pre-computation below. dl_q[0] is the FIFO front's deadline.
    logic rail_push_fire;
    logic rail_pop_fire;
    assign rail_push_fire = cq_push && !wb_stall;
    assign rail_pop_fire  = dv_take && !wb_stall;

    logic [CQ_CNT_W-1:0] rail_ins_idx;
    logic [CQ_DEPTH-1:0] rail_ins_oh;
    assign rail_ins_idx = rail_pop_fire ? (cq_size_q - 6'd1) : cq_size_q;
    assign rail_ins_oh  = rail_push_fire
                        ? ({{(CQ_DEPTH-1){1'b0}}, 1'b1} << rail_ins_idx)
                        : '0;

    // no-reset: dl_q entries are consumed only at indices below the FIFO's
    // occupancy (reset inside u_cq), through dv_due_q's qualifier chain.
    logic [LC_W-1:0] dl_q [CQ_DEPTH];
    always_ff @(posedge clk) begin
        for (int i = 0; i < int'(CQ_DEPTH); i++) begin
            if (rail_ins_oh[i]) begin
                dl_q[i] <= push_dl;
            end else if (rail_pop_fire && (i != int'(CQ_DEPTH) - 1)) begin
                dl_q[i] <= dl_q[i+1];
            end
        end
    end

    // ---- dv_due_q: the registered due bit -----------------------------------
    // Captures, each non-stalled edge, whether the head standing NEXT cycle
    // has reached its deadline. The head-select mirrors fifo_mlab's capture:
    // the bypass case (this push becomes the head) reads push_dl, a pop
    // promotes dl_q[1], otherwise dl_q[0] stands.
    logic [CQ_CNT_W-1:0] rail_size_d;
    logic                rail_head_valid_d;
    logic                rail_bypass;
    logic [LC_W-1:0]     dl_head_d;
    logic [LC_W-1:0]     lc_d;
    logic [LC_W-1:0]     slack_d;
    always_comb begin
        rail_size_d = cq_size_q;
        if (rail_push_fire && !rail_pop_fire) begin
            rail_size_d = cq_size_q + 6'd1;
        end else if (rail_pop_fire && !rail_push_fire) begin
            rail_size_d = cq_size_q - 6'd1;
        end
        rail_head_valid_d = (rail_size_d != '0);
        // The pushed entry becomes the head iff it inserts at slot 0 — the
        // same occupancy-net-of-pop term as the insertion index.
        rail_bypass = rail_push_fire && (rail_ins_idx == '0);
        dl_head_d = rail_bypass ? push_dl
                                : (rail_pop_fire ? dl_q[1] : dl_q[0]);
        lc_d    = lc_q + 6'd1;
        slack_d = dl_head_d - lc_d;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dv_due_q <= 1'b0;
        end else if (!wb_stall) begin
            // slack == 0 is the reachable due condition (exact equality at
            // the reserved slot); legitimate head slacks lie in [0, 31] (a
            // push presents 32 - k against lc_q + 1). The wrapped-negative
            // window mirrors the sim's `>=` and is purely DEFENSIVE — it is
            // unreachable under the §4.3 bitmap contract; 32..DL_OFFSET are
            // unreachable in either reading and excluded as future.
            dv_due_q <= rail_head_valid_d
                     && ((slack_d == '0)
                         || (slack_d[LC_W-1] && (slack_d > DL_OFFSET)));
        end
    end

    // The bundle's rs1/rs2 read ADDRESSES served opcol's GPRF drive; pc/imm
    // and op[9:2] carry nothing for DIVIDE (§4.5). The FIFO's occupancy
    // accessors exist for producers that gate on them — this unit provably
    // never fills the queue (§4.6) and gates nothing.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.pc, dp_bundle_q.imm,
                             dp_bundle_q.op[9:2], dp_bundle_q.rs1,
                             dp_bundle_q.rs2, cq_full_q, cq_pushes_q,
                             lane_unused};

endmodule
