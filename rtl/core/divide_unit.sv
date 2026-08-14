// divide_unit — the iterative divide unit and its local dispatch controller
// (spec §4.5/§4.6): the LANES-lane radix-2 restoring divider with the
// leading-zero-skip EARLY-OUT, the §4.6 completion FIFO with its
// reserved-slot deadline rail, and the §4.7 dv_* writeback-arbiter client.
// One module is both the unit and its dispatch controller: the compute slot
// holds exactly one warp (all 32 lanes divide in parallel), so the controller
// is the per-lane iteration state plus the completion FIFO. Sim mirror:
// timing/divide_unit.cpp (DivideUnit).
//
// STRUCTURE — FACE, INIT, ITERATE, FIXUP, PUSH.
//   FACE — the face cycle converts each lane's operands to sign/magnitude
//     form (DIV/REM negate per the RV32M rules; DIVU/REMU pass through),
//     performs ITERATION 1 in reduced form — starting at the dividend's
//     most-significant set bit the partial remainder after one step is a
//     single bit, so the step is a handful of gates, not a subtract — and
//     registers the per-lane state: the magnitudes, the running
//     remainder/quotient, and a per-lane DONE flag (|dividend| <= 1, or an
//     inactive lane — §2.6: a stale lane must not lengthen the operation).
//     Every face cone ends in a register within one negate's depth — the
//     msb-select and completion-reduce cones deliberately do NOT run here
//     (the P38 round-3 violator families).
//   INIT — the next cycle derives, from the REGISTERED magnitude, the
//     one-hot BIT CURSOR at the next dividend bit (msb-1, empty for a done
//     lane) and the pre-selected first iteration bit (abit_q); a k = 1 warp
//     (every lane's done flag set) completes here.
//   ITERATE — each subsequent non-stalled cycle every unfinished lane
//     performs one restoring step at its own cursor position (trial
//     subtract on the PRE-REGISTERED dividend bit, keep-or-restore,
//     quotient shift), shifts the cursor right, and pre-registers the NEXT
//     bit — the cursor walk is deterministic, so selecting the bit a cycle
//     early takes the whole select cone out of the loop-carried subtract
//     path. A finished lane holds; lanes finish at their own msb+1 counts.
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
// -> INIT during N+3 -> iterations 2..k during N+4..N+k+2 -> FIXUP during
// N+k+3, PUSH during N+k+4 with the completion-FIFO push landing at its
// end, so dv_valid_q presents from N+k+5. Compute occupancy (busy_q, the
// §4.3 gate) is the face through the completing cycle = k + 1 cycles — the
// §4.6 iteration count k itself is unchanged. The reserved writeback slot
// is N + 37 (kIssueToWritebackOffset[DIVIDE] = DIV_MAX_ITER + 5): for the
// worst case k = 32 the push lands at the end of N+36 already DUE, and the
// arbiter consumes at exactly N+37; for every smaller k the result waits in
// the FIFO — due at N+37, drained opportunistically earlier whenever the
// arbiter's port is idle (§4.7 tier 4).
//
// DIVERGENCE LEDGER (the standing small-divergence policy).
//   D1 (USER-AUTHORIZED 2026-08-14, extended the same day) — the staged
//       completion and start-up: the FIXUP and PUSH stages past the last
//       iteration, then the INIT stage (+ the abit_q loop-cut) between the
//       face and the iterations. kIssueToWritebackOffset[DIVIDE] 34 -> 37,
//       the writeback bitmap length 35 -> 38, compute occupancy k -> k + 1
//       — **ADOPTED at the same-day realignment**: the sim DivideUnit
//       carries the k+1 occupancy and the two-stage completion pipe, spec
//       §4.3/§4.6/§4.7 carry the offset-37 schedule. The P38 round-1..3
//       fits drove each step (-11.0 face completion cone; -5.989 fixup +
//       fan-out at 66% interconnect; -2.527 the face->cursor init cone,
//       the completion-detect fan-in, and the iterate recurrence's select
//       + subtract chain). The early-out count k is unchanged throughout.
// Ledger state: EMPTY — D1 ADOPTED; sim, spec §4.3/§4.6/§4.7 and this unit
// all carry the offset-37 schedule.
//
// THE DEADLINE RAIL AND dv_due_q (§4.6). Deadlines are absolute logical-clock
// values: lc_q advances once per non-stalled cycle (the same gating as the
// scheduler's writeback bitmap, so the two never drift — a §4.7 freeze holds
// both), wrapping at 2*DIV_MAX_ITER, which is comparison-safe because every
// in-flight deadline is at most DIV_MAX_ITER+5 logical cycles out. An op's
// deadline is fixed at the FACE (lc_q + DIV_MAX_ITER + 5 - 2 = lc_q + 35,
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
// cycle is within the 37-cycle reserved-slot horizon (§4.6's load proof),
// and §4.3 spaces DIVIDE issues at least kDivideTravelWindow (= 3) cycles
// apart (the unit_busy_[DIVIDE] countdown armed at every divide issue —
// wider than even a k = 1 divide's single busy cycle), so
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
// BUSY (§4.3). busy_q is COMPUTE occupancy only — the face through the
// completing cycle, k + 1 in all (the fixup/push pipe is NOT compute
// occupancy), NEVER extended by buffered results — and
// is one of the two surviving scheduler->unit backward reads (the sim's
// DivideUnit::current_busy(), REGISTERED). A k = 1 divide completes in its
// INIT cycle, so busy_q spans exactly one cycle; the scheduler's §4.3
// travel window covers the cycles before busy_q is observable. Accept while busy is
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
    // value at the face = (issue + 37) - (issue + 2) = DIV_MAX_ITER + 3 (the
    // init, fixup and push stages).
    localparam logic [LC_W-1:0] DL_OFFSET =
        dispatch_pkg::DIV_MAX_ITER[LC_W-1:0] + 6'd3;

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
    logic [LANES-1:0]     face_lane_done;   // lane done, computed AT the face
    logic [LANES-1:0]     lane_done_q_vec;  // ...and its per-lane REGISTER —
                                            // the INIT-cycle k = 1 reduce
                                            // runs off these flags
    logic [LANES-1:0]     iter_done_nxt;    // lane done NEXT cycle (pre-shift
                                            // predicate) — the banded
                                            // completion predictor's input
    logic [LANES-1:0]     init_done_nxt;    // ...and its INIT-edge twin, off
                                            // the loading cursor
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

        // The lane is DONE at the face iff |dividend| <= 1 (the k = 1
        // early-out floor) or the lane is INACTIVE (§2.6: a stale lane's
        // dividend must not lengthen the warp's count). Classified off the
        // RAW operand — |s1| <= 1 iff s1 in {0, 1} or (signed) -1 — and
        // REGISTERED per lane: the warp-wide completion reduce runs a cycle
        // later off these flags, so no face cone carries the 32-lane fan-in
        // (a P38 round-3 violator family).
        logic f_mag_le1;
        assign f_mag_le1 = (s1 == 32'd0) || (s1 == 32'd1)
                        || (face_signed && (s1 == 32'hFFFF_FFFF));
        assign face_lane_done[gl] = !dp_bundle_q.active_mask[gl] || f_mag_le1;

        // ---- lane iteration state ------------------------------------------
        // no-reset: all lane state is take-initialized and consumed only
        // while busy_q (reset) selects the iterate/complete paths.
        // a_mag_q holds dividend-magnitude bits [30:0]; bit 31 — processed
        // AT the face as the reduced iteration 1 — survives only as the
        // a31_q flag, which the INIT cursor derivation needs to place
        // msb-1 at bit 30.
        logic [WORD_W-2:0]  a_mag_q;
        logic               a31_q;
        logic [WORD_W-1:0]  d_mag_q;
        logic [WORD_W-1:0]  r_q;
        logic [WORD_W-1:0]  quo_q;
        logic [WORD_W-2:0]  cursor_q;
        logic               f_done_q;   // the face-registered done flag —
                                        // consumed only during INIT (the
                                        // k = 1 completion reduce)
        logic               abit_q;     // the NEXT iteration's dividend bit,
                                        // selected one cycle early (the
                                        // cursor walk is deterministic) so
                                        // the loop-carried subtract starts
                                        // at a flop, not a select cone
        logic [WORD_W-1:0]  dzres_q;    // the precomputed divide-by-zero
                                        // RESULT (REM: the raw dividend;
                                        // DIV: all ones) — carry-free at the
                                        // face, so the completion fixup's
                                        // dz arm is a register read
        logic               qneg_q;
        logic               rneg_q;
        logic               dz_q;

        // ---- INIT: the cursor and first-bit select, off the REGISTERED
        // magnitude {a31_q, a_mag_q}. One-hot at msb-1 over dividend bits
        // [30:0]; each bit its own constant-slice reduction (no suffix
        // chain — every intermediate of a serial chain is consumed by a
        // lower bit, so synthesis cannot tree it; independent reductions it
        // can). Runs register-launched during the INIT cycle only; a done
        // lane's cursor load is zero-gated at the register by f_done_q
        // (which also covers an inactive lane's stale magnitude, §2.6).
        logic [WORD_W-2:0] init_cursor;
        for (gc = 1; gc < WORD_W; gc++) begin : g_cursor
            if (gc == WORD_W - 1) begin : g_top
                assign init_cursor[gc-1] = a31_q;
            end else if (gc == WORD_W - 2) begin : g_next
                assign init_cursor[gc-1] = a_mag_q[gc] && !a31_q;
            end else begin : g_mid
                assign init_cursor[gc-1] = a_mag_q[gc] && !a31_q
                                        && (a_mag_q[WORD_W-2:gc+1] == '0);
            end
        end
        logic init_abit;
        assign init_abit = |(a_mag_q & init_cursor);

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
        // the surviving value fits WORD_W bits and the dropped top bits are
        // structurally zero.
        assign r_nxt   = qb ? sub[WORD_W-1:0] : rext[WORD_W-1:0];
        assign quo_nxt = {quo_q[WORD_W-2:0], qb};

        // The NEXT iteration's bit, selected against the shifted cursor —
        // registered so the loop-carried path starts at abit_q, not at the
        // select cone.
        logic abit_nxt;
        assign abit_nxt = |(a_mag_q & {1'b0, cursor_q[WORD_W-2:1]});

        logic lane_active;
        assign lane_active = (cursor_q != '0);
        // The lane's done state ONE CYCLE AHEAD: after the shift the cursor
        // sits at-or-below bit 0 iff nothing stands above bit 1 now — true
        // for a held (already-empty) cursor too, so no active qualifier is
        // needed. Feeds the banded completion predictor, never a comb reduce.
        assign iter_done_nxt[gl]   = !(|cursor_q[WORD_W-2:2]);
        // ...and at the INIT edge, the prediction off the REGISTERS
        // directly (never through the cursor cone): the loaded cursor is
        // UNSHIFTED at the first iterate, so the lane finishes there iff the
        // cursor loads at-or-below bit 0 — i.e. msb <= 1, i.e. the magnitude
        // is below 4.
        assign init_done_nxt[gl]   = f_done_q
                                  || (!a31_q && (a_mag_q[WORD_W-2:2] == '0));
        assign lane_done_q_vec[gl] = f_done_q;

        always_ff @(posedge clk) begin
            if (!wb_stall) begin
                if (take) begin
                    a_mag_q  <= f_amag[WORD_W-2:0];
                    a31_q    <= f_amag[WORD_W-1];
                    d_mag_q  <= f_dmag;
                    r_q      <= {31'd0, f_r0};
                    quo_q    <= {31'd0, f_q1};
                    f_done_q <= face_lane_done[gl];
                    dzres_q  <= face_rem ? s1 : {WORD_W{1'b1}};
                    qneg_q   <= f_qneg;
                    rneg_q   <= f_s1n;
                    dz_q     <= f_dzero;
                end else if (init_v_q) begin
                    // The INIT cycle: load the cursor and the pre-selected
                    // first bit off the registered magnitude; a done lane
                    // (a stale inactive lane included) loads an empty
                    // cursor and never iterates.
                    cursor_q <= f_done_q ? '0 : init_cursor;
                    abit_q   <= init_abit && !f_done_q;
                end else if (busy_q && lane_active) begin
                    r_q      <= r_nxt;
                    quo_q    <= quo_nxt;
                    cursor_q <= {1'b0, cursor_q[WORD_W-2:1]};
                    abit_q   <= abit_nxt;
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

    // The INIT-stage valid: the cycle after the face, when the cursors load
    // and a k = 1 warp (every lane's registered done flag set) completes.
    logic init_v_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            init_v_q <= 1'b0;
        end else if (!wb_stall) begin
            init_v_q <= take;
        end
    end

    // Completion, predicted ONE CYCLE AHEAD in banded partials so the
    // 32-lane cursor reduce never fans into busy_q/fx_v_q combinationally
    // (a P38 violator family — the ALU's band-partial pattern): each band
    // registers the AND of its lanes' next-cycle done predicates (at the
    // INIT edge directly off the magnitude registers, each iterate edge off
    // the pre-shift cursors), and the iterate arm of `complete` is a flat
    // AND of the four band flops. The k = 1 arm reduces the per-lane
    // face-registered done flags — a register-launched 32-AND, which never
    // needs banding.
    localparam int unsigned DONE_BANDS  = 4;
    localparam int unsigned BAND_LANES  = LANES / DONE_BANDS;
    logic [DONE_BANDS-1:0] done_nxt_b_q;
    genvar gb;
    generate
    for (gb = 0; gb < DONE_BANDS; gb++) begin : g_done_band
        always_ff @(posedge clk) begin
            if (!wb_stall) begin
                done_nxt_b_q[gb] <= init_v_q
                    ? (&init_done_nxt[gb*BAND_LANES +: BAND_LANES])
                    : (&iter_done_nxt[gb*BAND_LANES +: BAND_LANES]);
            end
        end
    end
    endgenerate

    logic complete;
    assign complete = init_v_q ? (&lane_done_q_vec)
                               : (busy_q && (&done_nxt_b_q));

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
    // EN_REPL 4: the head-capture enable/bypass cone otherwise drives all
    // 1,064 head bits from two nets — a P38-measured routing-tail family.
    fifo_mlab #(
        .WIDTH   (CQ_W),
        .DEPTH   (CQ_DEPTH),
        .EN_REPL (4)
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
