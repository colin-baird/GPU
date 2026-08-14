// divide_unit — the iterative divide unit and its local dispatch controller
// (spec §4.5/§4.6): the LANES-lane radix-2 restoring divider with the
// leading-zero-skip EARLY-OUT, the §4.6 completion FIFO with its
// reserved-slot deadline rail, and the §4.7 dv_* writeback-arbiter client.
// One module is both the unit and its dispatch controller: the compute slot
// holds exactly one warp (all 32 lanes divide in parallel), so the controller
// is the per-lane iteration state plus the completion FIFO. Sim mirror:
// timing/divide_unit.cpp (DivideUnit).
//
// STRUCTURE — FACE, ITERATE, COMPLETE.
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
//   COMPLETE — the cycle the LAST unfinished lane processes bit 0 (which is
//     the warp's clamp(max over active lanes of msb(|dividend|)+1, 1, 32)-th
//     compute cycle, the §4.6 iteration-count rule), the per-lane result
//     fixup (quotient/remainder sign restore, the RV32M divide-by-zero and
//     INT_MIN corners) feeds the completion-FIFO push directly — the push
//     lands the same cycle the last bit resolves.
//
// SCHEDULE (§4.6/§4.7). Issue at N -> the dispatch face stands during N+2
// (opcol's dp_* rank plus gprf_file's read-data registers) = the FACE cycle
// = compute cycle 1 -> compute cycles 2..k during N+3..N+k+1 -> the
// completion-FIFO push lands at the end of N+k+1, so dv_valid_q presents
// from N+k+2. The reserved writeback slot is N + 34 (kIssueToWritebackOffset
// [DIVIDE] = DIV_MAX_ITER + 2): for the worst case k = 32 the push lands at
// the end of N+33 already DUE, and the arbiter consumes at exactly N+34; for
// every smaller k the result waits in the FIFO — due at N+34, drained
// opportunistically earlier whenever the arbiter's port is idle (§4.7 tier
// 4). This is cycle-for-cycle the sim's schedule; the divergence ledger is
// EMPTY.
//
// THE DEADLINE RAIL AND dv_due_q (§4.6). Deadlines are absolute logical-clock
// values: lc_q advances once per non-stalled cycle (the same gating as the
// scheduler's writeback bitmap, so the two never drift — a §4.7 freeze holds
// both), wrapping at 2*DIV_MAX_ITER, which is comparison-safe because every
// in-flight deadline is at most DIV_MAX_ITER+2 logical cycles out. An op's
// deadline is fixed at the FACE (lc_q + DIV_MAX_ITER + 2 - 2 = lc_q + 32,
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
// cycle is within the 34-cycle reserved-slot horizon (§4.6's load proof),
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
// clear the cycle after the push, NEVER extended by buffered results — and
// is one of the two surviving scheduler->unit backward reads (the sim's
// DivideUnit::current_busy(), REGISTERED). A k = 1 divide completes in its
// face cycle and busy_q never rises; the scheduler's §4.3 travel window
// covers the cycles before busy_q is observable. Accept while busy is
// ILLEGAL from the integrated scheduler (the busy gate) and clobbers the
// drain exactly as the sim's accept() would — no guard exists, matching
// multiply_unit's unspaced-accept posture.
//
// FREEZE (§4.7 writeback stall). wb_stall gates every register — the lane
// state, the capture rank, busy_q, lc_q, the FIFO (its stall pin), the rail
// and dv_due_q — so a stalled cycle holds everything and re-evaluates
// identically. The unit has no once-per-op side effects, so it needs no
// was_stalled_q dedup.
//
// x0 / NO-WRITEBACK (§4.7): an op with !has_rd or rd == x0 computes normally
// (it consumed its issue slot and the compute occupancy) but pushes NOTHING
// into the completion FIFO — it reserved no bitmap slot and must present no
// writeback obligation.
//
// PANIC-DRAIN QUERY (§4.5): busy_q || dv_valid_q is the unit's occupancy —
// an op in its FACE cycle is still opcol's dp_valid_q. No dedicated port.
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
    // value at the face = (issue + 34) - (issue + 2) = DIV_MAX_ITER (= 32).
    localparam logic [LC_W-1:0] DL_OFFSET =
        dispatch_pkg::DIV_MAX_ITER[LC_W-1:0];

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
    logic [OPERAND_W-1:0] result_flat;      // per-lane fixed-up results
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

        // Pre-negated candidates for the finishing lane's sign restore, in
        // PARALLEL with the trial subtract rather than in series after it
        // (the pre-named P38 remedy: -(r_nxt) = qb ? D - rext : 0 - rext,
        // and -(quo_nxt) is the negate of quo_q against either appended
        // quotient bit — every chain launches from registers side by side,
        // and qb only picks among finished sums).
        logic [33:0]       subr;
        logic [32:0]       negr;
        logic [WORD_W-1:0] quo_n0;
        logic [WORD_W-1:0] quo_n1;
        assign subr   = {2'b00, d_mag_q} - {1'b0, rext};
        assign negr   = 33'd0 - rext;
        assign quo_n0 = 32'd0 - {quo_q[WORD_W-2:0], 1'b0};
        assign quo_n1 = 32'd0 - {quo_q[WORD_W-2:0], 1'b1};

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

        // ---- COMPLETE: the RV32M result fixup ------------------------------
        // Three completing shapes per lane, each with its own carry-free or
        // parallel-launched path (RV32M: DIV/DIVU by zero -> all ones,
        // REM/REMU by zero -> the dividend; quotient negative iff the
        // operand signs differ, remainder takes the dividend's sign):
        //
        //   FACE (a k = 1 warp): every completing value is 0, +-1, all ones,
        //     or the raw dividend — no carry chain anywhere in the arm.
        //   FINISHING lane (bit 0 this cycle): the pre-negated parallel
        //     candidates above, picked by qb/sign flags.
        //   HELD lane (finished earlier): a single conditional negate off
        //     the lane's own registers — launches beside the subtractors,
        //     never after them.
        logic [WORD_W-1:0] f_quo_res;
        logic [WORD_W-1:0] f_rem_res;
        assign f_quo_res = f_dzero ? {WORD_W{1'b1}}
                         : (f_q1 ? (f_qneg ? {WORD_W{1'b1}} : 32'd1)
                                 : 32'd0);
        assign f_rem_res = f_dzero ? s1
                         : (f_r0 ? (f_s1n ? {WORD_W{1'b1}} : 32'd1)
                                 : 32'd0);

        logic [WORD_W-1:0] it_rem;
        logic [WORD_W-1:0] it_quo;
        logic [WORD_W-1:0] held_rem;
        logic [WORD_W-1:0] held_quo;
        logic [WORD_W-1:0] lane_res_iter;
        assign it_rem   = rneg_q ? (qb ? subr[WORD_W-1:0] : negr[WORD_W-1:0])
                                 : r_nxt;
        assign it_quo   = qneg_q ? (qb ? quo_n1 : quo_n0) : quo_nxt;
        assign held_rem = rneg_q ? (32'd0 - r_q) : r_q;
        assign held_quo = qneg_q ? (32'd0 - quo_q) : quo_q;
        assign lane_res_iter =
            dz_q ? dzres_q
                 : (cap_rem_q ? (lane_active ? it_rem : held_rem)
                              : (lane_active ? it_quo : held_quo));

        assign result_flat[gl*WORD_W +: WORD_W] =
            take ? (face_rem ? f_rem_res : f_quo_res) : lane_res_iter;

        // sub[32]/subr[33:32]/negr[32] never reach a consumer (the selects
        // read [31:0] and the sign reads sub[33]); folded into the
        // module-level unused fold.
        assign lane_unused[gl] = sub[32] ^ subr[32] ^ subr[33] ^ negr[32];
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
    // The completion FIFO + its deadline rail
    // =========================================================================

    logic cq_push;
    assign cq_push = complete && (take ? face_wb : cap_wb_q);

    // The k = 1 warp pushes in its own face cycle, before the capture rank
    // holds it — every push field muxes the face beside the rank.
    logic [WARP_W-1:0] push_warp;
    logic [DEST_W-1:0] push_dest;
    logic [LANES-1:0]  push_mask;
    logic [LC_W-1:0]   push_dl;
    assign push_warp = take ? dp_bundle_q.warp        : cap_warp_q;
    assign push_dest = take ? dp_bundle_q.rd          : cap_dest_q;
    assign push_mask = take ? dp_bundle_q.active_mask : cap_mask_q;
    assign push_dl   = take ? dl_face                 : cap_dl_q;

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
        .push_data    ({push_warp, push_dest, push_mask, result_flat}),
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
            // the reserved slot); the wrapped-negative window (33..63, i.e.
            // -31..-1) mirrors the sim's `>=` and is purely DEFENSIVE — it
            // is unreachable under the §4.3 bitmap contract. slack == 32 is
            // excluded as a FUTURE deadline (itself unreachable too: even a
            // face-cycle push evaluates against lc_q + 1 and presents
            // slack 31), never a past one.
            dv_due_q <= rail_head_valid_d
                     && ((slack_d == '0)
                         || (slack_d[LC_W-1] && (slack_d != DL_OFFSET)));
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
