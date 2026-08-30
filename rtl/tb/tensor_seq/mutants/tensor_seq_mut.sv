// tensor_seq_mut — DELIBERATELY BROKEN copies of rtl/core/tensor_seq.sv,
// selected by a compile-time define. TB-only: this file is never in a synthesis
// or lint file list, and the module name differs from the real unit's so the
// two can never be confused for one another.
//
// WHY THIS EXISTS. A verification suite that passes proves nothing until a
// wrong implementation is shown to fail it. Each mutation below breaks exactly
// one clause of the unit's contract, and each is registered as an expect-fail
// CTest naming the scenario that must catch it. Without them, a suite that
// checked nothing would look exactly like a suite that checked everything.
//
// Outside the mutation points the body is the unit's, CHARACTER FOR CHARACTER,
// and with no define set it is behaviorally the unit — so a mutation arm
// differs from the real thing in one place only, and the scenario that fails
// names the clause that broke rather than "something about this file is
// different". The no-define build is registered as its own CTest for exactly
// that reason, and rtl/tb/mutant_drift_guard.py checks the character-for-
// character claim mechanically: it collapses every `ifdef MUT_* construct to
// its `else arm and diffs the result against the unit, so a campaign that
// edits the unit without regenerating this copy goes red instead of leaving
// vacuous gates behind.
//
// Each mutation is written as `ifdef MUT_NAME / <broken> / `else / <original,
// verbatim> / `endif, or as an `ifdef with no `else where it only ADDS code.
// The guard refuses any other shape.
//
//   MUT_COMMIT_LEAD_TWO  The commit lead reverted to TWO cycles, the depth the
//                        two-stage read-out needed. Every countdown, the take
//                        pipe and the residual-lead shift register move
//                        together, so the unit is wholly self-consistent — it
//                        just drives beat 0's index one cycle after the staging
//                        buffer's three-stage read-out can serve it. This is
//                        exactly the residue a half-finished read-out deepening
//                        leaves behind.
//   MUT_CADENCE_OFF_BY_ONE
//                        The back-to-back cadence bound loaded one short, so the
//                        second tile's weight run starts at prev_S + DIM - 1 and
//                        the two runs OVERLAP by a beat. Every tile is still the
//                        right length and every descriptor still rides its own
//                        commit, so only a check on WHICH cycle the second run
//                        starts sees it.
//   MUT_MOVE_CHAINS_ON_CAD
//                        A TMEMZ gated on the CADENCE countdown instead of the
//                        completion one. That is the exact confusion spec
//                        §4.6.1's strict-ordering rule exists to prevent: the
//                        move would execute while the tile ahead of it is still
//                        draining through the array, DIM cycles after its weight
//                        start rather than at its completion.
//   MUT_MOVE_GATE_TIGHT  The move's commit gate one cycle tight, so a TMEMZ that
//                        could commit with the full read-out lead waits a cycle.
//                        Its START does not move — the order bound is unchanged —
//                        so only the take cycle and the descriptor cycle P slide,
//                        and only a scenario that sweeps the residual lead and
//                        pins both sees it.
//   MUT_DONE_FIXED_LEAD  The completion arming assumes every move commits with
//                        the full read-out lead. Correct for a move that has
//                        been waiting at the head — the ordinary case — and
//                        wrong by exactly the clamp for one that only just
//                        became the head, so only sweeping the residual lead
//                        catches it.
//   MUT_RUN_SHORT        A beat run one cycle short: DIM-1 index cycles instead
//                        of DIM. The array would latch fifteen weight rows and
//                        compute against a stale sixteenth, which no value check
//                        downstream of a functional oracle could see.
//   MUT_ACT_OFFSET_TWO   The activation run starts TWO cycles after the weight
//                        run instead of one, breaking tensor_array's paired-run
//                        rule while leaving both runs the right length.
//   MUT_TAKE_AT_COMMIT   The take pipe bypassed: a TMMA's take fires on its
//                        commit rather than TENSOR_RD_LEAD cycles later, so
//                        tensor_stage loads its slot stream countdown that many
//                        cycles before the stream actually starts.
//   MUT_DESC_AT_TAKE     The descriptor published one cycle after the TAKE
//                        rather than one cycle after the COMMIT. Identical for
//                        both move classes and wrong by TENSOR_RD_LEAD for a
//                        TMMA, which is the offset every drain-side derivation
//                        hangs off.
//   MUT_DESC_ON_COMMIT_CYCLE
//                        The descriptor published ON the commit cycle instead of
//                        the cycle after — P = commit rather than commit + 1.
//                        The order is untouched and the payload registers still
//                        load at the end of the commit, so the pulse arrives one
//                        cycle early carrying the PREVIOUS op's payload.
//   MUT_TMEMLD_NO_GRANT  The committed-grant term dropped from a TMEMLD's start
//                        condition, so its full-bandwidth burst can be presented
//                        outside the scratchpad ownership window — the spec §5.7
//                        violation the grant obligation exists to make
//                        structurally impossible.
//   MUT_TAKE_NO_FREEZE   `str_take` no longer folds the global freeze, so a
//                        frozen cycle pops tensor_stage's admit queue while
//                        every other piece of state holds.
//   MUT_MOVE_COMP_DECREMENT
//                        The completion countdown DECREMENTS on a move commit
//                        instead of holding. A move's own completion is one
//                        cycle past the bound it chained on, so the successor is
//                        unblocked a cycle early and the whole move chain slides
//                        forward.
//   MUT_MOVE_CHAIN_AT_S2 The same countdown RELOADED one high instead of held,
//                        putting a move's chain point at S + 2 rather than the
//                        S + 1 its own completion sits on. The mirror image of
//                        the decrement arm: the chain slides one cycle BACKWARD
//                        and every op behind a move pays it.

module tensor_seq_mut #(
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2,
    // and must match the tensor_stage instance this unit indexes.
    parameter int unsigned SLOTS = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Systolic array dimension: spec §4.6.1's tensor_array_dim.
    parameter int unsigned DIM   = tensor_pkg::TENSOR_ARRAY_DIM
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Admitted-op view in (REGISTERED forward, show-ahead: tensor_stage's
    // oldest admitted, not-yet-started op). str_ready_next3 is the start gate
    // TENSOR_RD_LEAD cycles early — the lead the read-out depth obliges.
    // UNUSEDSIGNAL waiver: str_cmd is the whole command record, of which the
    // sequencer reads the class and the drain descriptor's fields; the
    // operand bases are tensor_stage's business and are carried past this
    // unit unread.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                                    str_valid,
    input  tensor_pkg::tensor_cmd_t                 str_cmd,
    /* verilator lint_on UNUSEDSIGNAL */
    // The admitted-op view's QUEUED half (REGISTERED forward: tensor_stage's
    // admit-queue head-valid flop): str_valid without its same-cycle
    // head-bypass term. Read by `start_gap`'s TMEMZ clause alone, so that
    // the SMEM request condition it qualifies is a function of committed
    // state — see the per-class derivation in the header.
    input  logic                                    str_queued,
    input  logic [$clog2(SLOTS)-1:0]                str_w_slot,
    input  logic [$clog2(SLOTS)-1:0]                str_a_slot,
    input  logic                                    str_ready_next3,

    // Scratchpad ownership status in (REGISTERED forward: tensor_stage's
    // committed read-port grant). A TMEMLD's burst is presented on its take
    // cycle with no ownership check of its own, so the take is gated here.
    input  logic                                    smem_owned_q,

    // Staging-buffer read-out data in (REGISTERED forward, TENSOR_RD_LEAD
    // cycles after the index): the 128-bit logical tile rows.
    input  logic                                    w_rd_valid_q,
    input  logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_rd_data_q,
    input  logic                                    a_rd_valid_q,
    input  logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_rd_data_q,

    // Staging-buffer read-out index out (COMBINATIONAL forward: the
    // synchronous-RAM read-port shape tensor_stage's header pins, which
    // captures these into its INDEX CAPTURE registers at the end of this
    // cycle — the leg is a port hop into a flop, not a path into a decode).
    output logic                                    w_rd_en,
    output logic [$clog2(SLOTS)-1:0]                w_rd_slot,
    output logic [$clog2(DIM)-1:0]                  w_rd_row,
    output logic                                    a_rd_en,
    output logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    output logic [$clog2(DIM)-1:0]                  a_rd_row,

    // Array-facing operand streams out (REGISTERED forward: tensor_stage's
    // read-port flops, wired through). Runs of exactly DIM consecutive beats,
    // the activation run starting one cycle after its paired weight run.
    output logic                                    w_row_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_row_data_q,
    output logic                                    a_row_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_row_data_q,

    // Descriptor stream out (REGISTERED forward: one pulse per started op,
    // in start order, at most one per cycle — see the header for the pulse
    // cycle P and the offsets that hang off it). desc_done_q says this
    // descriptor's op completes on this very cycle, which only a move ever
    // does.
    output logic                                    desc_valid_q,
    output tensor_pkg::tensor_op_e                  desc_op_q,
    output logic [tensor_pkg::TENSOR_WARP_W-1:0]    desc_warp_q,
    output logic [tensor_pkg::TMEM_ROW_W-1:0]       desc_row_q,
    output logic                                    desc_hi_q,
    output logic                                    desc_done_q,

    // Backward control out (COMBINATIONAL: producer = this unit, consumer =
    // tensor_stage's admit queue). Asserted on the op's COMMIT cycle, which
    // is class-dependent (COMMIT LEAD FOLLOWS PHYSICAL BINDING above): a
    // TMMA's and a TMEMLD's take is its start cycle S, but a TMEMZ's take is
    // its commit at max(head-visible, S - TENSOR_RD_LEAD) — up to RD_LEAD
    // cycles BEFORE its execute cycle.
    output logic                                    str_take,

    // Backward control out (COMBINATIONAL: producer = this unit, consumer =
    // tensor_stage's SMEM request condition). High while an op this unit has
    // already TAKEN has not yet reached its start cycle — the width of the
    // commit lead, which only a TMEMZ ever has (see THE START-CURSOR GAP).
    // It is the wire that lets tensor_stage key its "TMEMLD next to start"
    // request on the START cursor rather than on its admit head.
    output logic                                    start_gap,

    // Backward control in (REGISTERED backward: producer = the writeback
    // arbiter's registered stall, asserted = "this cycle is frozen";
    // consumer = every register in this unit).
    input  logic                                    stall
);

    localparam int SLOT_W  = $clog2(SLOTS);
    localparam int ROW_W   = $clog2(DIM);
`ifdef MUT_COMMIT_LEAD_TWO
    localparam int RD_LEAD = tensor_pkg::TENSOR_RD_LEAD - 1;
`else
    localparam int RD_LEAD = tensor_pkg::TENSOR_RD_LEAD;
`endif
    localparam int L_TMMA  = tensor_pkg::TENSOR_TMMA_LAT;

    // A TMEMLD's SMEM window is its whole burst, so its chain point sits
    // LD_LAG cycles past a TMEMZ's: C = S + BURST against S + TENSOR_MOVE_LAT.
    // Every TMEMLD-specific term below is that one constant.
    localparam int BURST   = tensor_pkg::TENSOR_TMEMLD_BURST;
    localparam int LD_LAG  = BURST - tensor_pkg::TENSOR_MOVE_LAT;

    // Both countdowns are loaded on a TMMA commit at cycle X, from which
    // S = X + RD_LEAD, and they are read from X + 1 onward. The cadence bound
    // S + DIM is then DIM + RD_LEAD - 1 cycles away and the completion bound
    // S + L_TMMA is L_TMMA + RD_LEAD - 1 — the load values, and the widths that
    // must hold them.
`ifdef MUT_CADENCE_OFF_BY_ONE
    localparam int CAD_LOAD_I  = DIM + RD_LEAD - 2;
`else
    localparam int CAD_LOAD_I  = DIM + RD_LEAD - 1;
`endif
    localparam int COMP_LOAD_I = L_TMMA + RD_LEAD - 1;
    localparam int CAD_W  = $clog2(CAD_LOAD_I + 1);
    localparam int COMP_W = $clog2(COMP_LOAD_I + 1);

    // Sized constants are formed through an int localparam and a part-select:
    // a bare `(DIM - 1)` is a 32-bit expression and truncating it silently is
    // exactly the width sloppiness the lint gate exists to catch.
`ifdef MUT_RUN_SHORT
    localparam int ROW_LAST_I  = DIM - 2;
`else
    localparam int ROW_LAST_I  = DIM - 1;
`endif

    localparam logic [CAD_W-1:0]  CAD_ONE   = {{(CAD_W-1){1'b0}}, 1'b1};
    localparam logic [CAD_W-1:0]  CAD_LOAD  = CAD_LOAD_I[CAD_W-1:0];
    localparam logic [CAD_W-1:0]  CAD_LEAD  = RD_LEAD[CAD_W-1:0];
    localparam logic [COMP_W-1:0] COMP_ONE  = {{(COMP_W-1){1'b0}}, 1'b1};
    localparam logic [COMP_W-1:0] COMP_LOAD = COMP_LOAD_I[COMP_W-1:0];
    localparam logic [COMP_W-1:0] COMP_LEAD = RD_LEAD[COMP_W-1:0];
    localparam logic [COMP_W-1:0] COMP_LDLAG = LD_LAG[COMP_W-1:0];
    localparam logic [ROW_W-1:0]  ROW_ONE   = {{(ROW_W-1){1'b0}}, 1'b1};
    localparam logic [ROW_W-1:0]  ROW_LAST  = ROW_LAST_I[ROW_W-1:0];

    logic tick_en;
    assign tick_en = !stall;

    // ---- order countdowns (compute_pipeline_earliest) ----------------------
    // cad_cnt_q: cycles from now to prev_S + DIM, saturating at 0. Meaningful
    // only while prev_tmma_q.
    // comp_cnt_q: cycles from now to the previous started op's completion,
    // saturating at 0. Both read 0 from reset, which is the empty-schedule
    // case: the first op is bound by its start gate alone.
    logic                prev_tmma_q;
    logic [CAD_W-1:0]    cad_cnt_q;
    logic [COMP_W-1:0]   comp_cnt_q;

    // ---- take pipe ---------------------------------------------------------
    // A TMMA's take is its commit delayed by the read-out lead: RD_LEAD shift
    // stages, so the take lands on S however deep the read-out is. Any stage
    // still holding the commit means the op has been committed and not yet
    // taken, which is what blocks a second commit of it.
    logic [RD_LEAD-1:0] tmma_take_sr_q;

    logic tmma_take;
    logic tmma_pend;
    assign tmma_take = tmma_take_sr_q[RD_LEAD-1];
    assign tmma_pend = |tmma_take_sr_q;

    // ---- start decision ----------------------------------------------------
    logic cand_tmma;
    logic cand_tmemz;
    logic cand_tmemld;
    assign cand_tmma   = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMMA);
    assign cand_tmemz  = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMZ);
    assign cand_tmemld = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD);

    // Order bounds, read on the COMMIT cycle and therefore slackened by that
    // op's lead: a TMMA and a TMEMZ may commit up to RD_LEAD cycles before
    // their bound, a TMEMLD only at it.
    logic tmma_order_ok;
    assign tmma_order_ok = prev_tmma_q ? (cad_cnt_q  <= CAD_LEAD)
                                       : (comp_cnt_q <= COMP_LEAD);

    // The TMEMZ commit bound, the one predicate both the move gate and the
    // start gap read (the gap keys it on the QUEUED view, the gate on the
    // presented one — see the header's per-class derivation).
    logic tmemz_lead_ok;
    assign tmemz_lead_ok = (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMZ)
                        && (comp_cnt_q <= COMP_LEAD);

    logic tmma_go;
    logic move_go;
    assign tmma_go = cand_tmma && str_ready_next3 && tmma_order_ok
                  && !tmma_pend;
`ifdef MUT_MOVE_CHAINS_ON_CAD
    assign move_go = cand_tmemz  ? (cad_cnt_q <= CAD_LEAD)
                   : cand_tmemld ? ((comp_cnt_q == '0) && smem_owned_q)
                                 : 1'b0;
`elsif MUT_MOVE_GATE_TIGHT
    assign move_go = cand_tmemz  ? (comp_cnt_q < COMP_LEAD)
                   : cand_tmemld ? ((comp_cnt_q == '0) && smem_owned_q)
                                 : 1'b0;
`elsif MUT_TMEMLD_NO_GRANT
    assign move_go = cand_tmemz  ? tmemz_lead_ok
                   : cand_tmemld ? (comp_cnt_q == '0)
                                 : 1'b0;
`else
    assign move_go = cand_tmemz  ? tmemz_lead_ok
                   : cand_tmemld ? ((comp_cnt_q == '0) && smem_owned_q)
                                 : 1'b0;
`endif

    logic tmma_commit;
    logic move_commit;
    assign tmma_commit = tmma_go && tick_en;
    assign move_commit = move_go && tick_en;

    // A move's take IS its commit; a TMMA's is the pipe's output.
`ifdef MUT_TAKE_AT_COMMIT
    assign str_take = tick_en && (move_go || tmma_go);
`elsif MUT_TAKE_NO_FREEZE
    assign str_take = move_go || tmma_take;
`else
    assign str_take = tick_en && (move_go || tmma_take);
`endif

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            prev_tmma_q <= 1'b0;
            cad_cnt_q   <= '0;
            comp_cnt_q  <= '0;
        end else if (tick_en) begin
            if (tmma_commit) begin
                // S = now + RD_LEAD, so from next cycle the cadence bound is
                // DIM + RD_LEAD - 1 cycles away and the completion bound
                // L_TMMA + RD_LEAD - 1.
                prev_tmma_q <= 1'b1;
                cad_cnt_q   <= CAD_LOAD;
                comp_cnt_q  <= COMP_LOAD;
            end else if (move_commit) begin
                // S = now + r, where r is this cycle's comp_cnt_q, and the new
                // bound is this move's CHAIN POINT: S + TENSOR_MOVE_LAT for a
                // TMEMZ — one cycle past the old bound, so the countdown simply
                // HOLDS and then resumes its ordinary decrement — and
                // LD_LAG cycles beyond that for a TMEMLD, whose SMEM window is
                // its whole burst. A TMEMLD commits only at r = 0, so the sum
                // below is exactly LD_LAG for it and cannot overflow.
`ifdef MUT_MOVE_COMP_DECREMENT
                prev_tmma_q <= 1'b0;
                cad_cnt_q   <= '0;
                if (comp_cnt_q != '0) begin
                    comp_cnt_q <= comp_cnt_q - COMP_ONE;
                end
`elsif MUT_MOVE_CHAIN_AT_S2
                prev_tmma_q <= 1'b0;
                cad_cnt_q   <= '0;
                comp_cnt_q <= comp_cnt_q + COMP_ONE;
`else
                prev_tmma_q <= 1'b0;
                cad_cnt_q   <= '0;
`endif
                if (cand_tmemld) begin
                    comp_cnt_q <= comp_cnt_q + COMP_LDLAG;
                end
            end else begin
                if (cad_cnt_q != '0) begin
                    cad_cnt_q <= cad_cnt_q - CAD_ONE;
                end
                if (comp_cnt_q != '0) begin
                    comp_cnt_q <= comp_cnt_q - COMP_ONE;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            tmma_take_sr_q <= '0;
        end else if (tick_en) begin
            tmma_take_sr_q <= {tmma_take_sr_q[RD_LEAD-2:0], tmma_commit};
        end
    end

    // ---- beat runs ---------------------------------------------------------
    // The weight run's index cycles are [commit, commit + DIM - 1] and the
    // activation run's are that window delayed by one. Each counter idles at
    // 0 — DIM is a power of two and ROW_W is its log, so the counter wraps
    // from ROW_LAST back to 0 as the run ends — which is why the run's first
    // index needs no mux on the row leg.
    logic              w_run_q;
    logic [ROW_W-1:0]  w_beat_q;
    logic [SLOT_W-1:0] w_slot_q;

`ifdef MUT_ACT_OFFSET_TWO
    logic              a_start_q;
    logic              a_start_d2_q;
`else
    logic              a_start_q;
`endif
    logic              a_run_q;
    logic [ROW_W-1:0]  a_beat_q;
    logic [SLOT_W-1:0] a_slot_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w_run_q   <= 1'b0;
            w_beat_q  <= '0;
`ifdef MUT_ACT_OFFSET_TWO
            a_start_q <= 1'b0;
            a_start_d2_q <= 1'b0;
`else
            a_start_q <= 1'b0;
`endif
            a_run_q   <= 1'b0;
            a_beat_q  <= '0;
        end else if (tick_en) begin
`ifdef MUT_ACT_OFFSET_TWO
            a_start_q <= tmma_commit;
            a_start_d2_q <= a_start_q;
`else
            a_start_q <= tmma_commit;
`endif

            if (tmma_commit) begin
                w_run_q  <= 1'b1;
                w_beat_q <= ROW_ONE;
            end else if (w_run_q) begin
                w_beat_q <= w_beat_q + ROW_ONE;
                if (w_beat_q == ROW_LAST) begin
                    w_run_q <= 1'b0;
                end
            end

`ifdef MUT_ACT_OFFSET_TWO
            if (a_start_d2_q) begin
`else
            if (a_start_q) begin
`endif
                a_run_q  <= 1'b1;
                a_beat_q <= ROW_ONE;
            end else if (a_run_q) begin
                a_beat_q <= a_beat_q + ROW_ONE;
                if (a_beat_q == ROW_LAST) begin
                    a_run_q <= 1'b0;
                end
            end
        end
    end

    // no-reset: w_slot_q / a_slot_q are only consumed while their run is in
    // progress (w_run_q / a_run_q, both reset), and the commit that starts a
    // run loads them in the same cycle. The weight run's first index falls on
    // the commit cycle itself, before the load, so that one beat takes the
    // slot straight off the admitted head.
    always_ff @(posedge clk) begin
        if (tick_en && tmma_commit) begin
            w_slot_q <= str_w_slot;
            a_slot_q <= str_a_slot;
        end
    end

    assign w_rd_en   = tick_en && (tmma_commit || w_run_q);
    assign w_rd_slot = tmma_commit ? str_w_slot : w_slot_q;
    assign w_rd_row  = w_beat_q;

`ifdef MUT_ACT_OFFSET_TWO
    assign a_rd_en   = tick_en && (a_start_d2_q || a_run_q);
`else
    assign a_rd_en   = tick_en && (a_start_q || a_run_q);
`endif
    assign a_rd_slot = a_slot_q;
    assign a_rd_row  = a_beat_q;

    // The read ports are driven for beat cycles alone, so their registered
    // returns are the array beats — valid and data from the same flop stage,
    // frozen by the same wire.
    assign w_row_valid_q = w_rd_valid_q;
    assign w_row_data_q  = w_rd_data_q;
    assign a_row_valid_q = a_rd_valid_q;
    assign a_row_data_q  = a_rd_data_q;

    // ---- descriptor handoff ------------------------------------------------
    logic desc_push;
`ifdef MUT_DESC_AT_TAKE
    assign desc_push = str_take;
`else
    assign desc_push = tmma_commit || move_commit;
`endif

    // Chain-point arming for the move classes. A TMEMZ committed at X with
    // residual lead r reaches its chain point at X + r + 1, so its ARM cycle —
    // the cycle whose edge sets desc_done_q — is X + r. r = 0 arms
    // combinationally off the commit; r >= 1 rides a shift register RD_LEAD
    // deep, entered at bit r-1 so it reaches bit 0 exactly r cycles later.
    // Overlapping moves are safe: two arms would mean two equal chain points,
    // and the schedule is strictly ordered.
    //
    // Only a TMEMZ can inject here: the injection compares against a NON-ZERO
    // comp_cnt_q, and a TMEMLD commits only at zero.
    logic [RD_LEAD-1:0] done_pipe_q;
    logic [RD_LEAD-1:0] done_inject;

    genvar gk;
    generate
    for (gk = 1; gk <= RD_LEAD; gk++) begin : g_done_inject
        localparam int                K  = gk;
        localparam logic [COMP_W-1:0] KV = K[COMP_W-1:0];
`ifdef MUT_DONE_FIXED_LEAD
        assign done_inject[gk-1] = move_commit && (K == RD_LEAD);
`else
        assign done_inject[gk-1] = move_commit && (comp_cnt_q == KV);
`endif
    end
    endgenerate

    // A TMEMLD arms LD_LAG cycles later than a TMEMZ would, because its chain
    // point waits on the LAST beat of its burst. That delay rides a chain of
    // its OWN rather than done_pipe_q, which is also the start-cursor gap
    // (below) and must stay clear of the burst window — a gap asserted there
    // would suppress the streamer's request mid-burst.
    logic ld_commit;
    logic ld_arm;
    assign ld_commit = move_commit && cand_tmemld;

    generate
    if (LD_LAG > 0) begin : g_ld_lag
        logic [LD_LAG-1:0] ld_lag_q;
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                ld_lag_q <= '0;
            end else if (tick_en) begin
                ld_lag_q[0] <= ld_commit;
                for (int unsigned i = 1; i < LD_LAG; i++) begin
                    ld_lag_q[i] <= ld_lag_q[i-1];
                end
            end
        end
        assign ld_arm = ld_lag_q[LD_LAG-1];
    end else begin : g_ld_now
        // A single-read burst reaches its chain point the cycle after the take,
        // exactly as a TMEMZ with r = 0 does.
        assign ld_arm = ld_commit;
    end
    endgenerate

    logic done_arm;
`ifdef MUT_DONE_FIXED_LEAD
    assign done_arm = done_pipe_q[0] || ld_arm;
`else
    assign done_arm = (move_commit && !cand_tmemld && (comp_cnt_q == '0))
                   || done_pipe_q[0]
                   || ld_arm;
`endif

    // ---- the start-cursor gap ---------------------------------------------
    // done_pipe_q is already the residual-lead countdown, so the gap needs no
    // state of its own — see THE START-CURSOR GAP in the header for what it
    // means and why tensor_stage needs it.
    //
    // The window is [take, S] INCLUSIVE of the start cycle, because the model's
    // start cursor is a COMMITTED one: it pushes the started op during S and
    // the count the request condition indexes with only sees it at S + 1.
    //
    // Per class:
    //   TMMA   — takes at S, so the window is the single cycle {S}, which is
    //            tmma_take (the take pipe's output) exactly.
    //   TMEMZ  — takes at its led commit X = S - r. A TMEMZ commits with
    //            done_pipe_q[r-1] loaded at the end of X and the bit walks down
    //            to position 0 by X + r = S, so `|done_pipe_q` covers
    //            [X+1, S] and the commit term covers X itself.
    //   TMEMLD — DELIBERATELY EXCLUDED. It commits only at comp_cnt_q == 0, so
    //            it takes at its own S and injects nothing into done_pipe_q;
    //            its burst lag rides ld_lag_q, which this term does not read.
    //            Excluding it is not an optimization: on a TMEMLD's own S the
    //            model's next-by-start-cursor pointer still names the TMEMLD
    //            ITSELF, so the request must stay ASSERTED there — that is the
    //            cycle the burst drives the port under the grant. Suppressing
    //            it would release ownership on the burst cycle.
    //
    // FREEZE. This is a LEVEL, not an action, so it carries NO tick_en term —
    // the same treatment tensor_stage gives its own smem_req level, and for the
    // same reason. Its inputs (str_valid / str_cmd from tensor_stage's flops,
    // comp_cnt_q, done_pipe_q, tmma_take_sr_q) all hold through a freeze, so the
    // gap holds with them and the request condition it qualifies stays the pure
    // function of committed state that both units' freeze contracts promise.
    // Gating it with tick_en would drop it on frozen cycles and let the
    // suppressed request reappear mid-freeze — harmless in state, since the
    // grant register and smem_acquire are both tick_en-gated, but a real-time
    // disagreement with the timing model, which recomputes this condition on
    // every evaluate.
    assign start_gap = tmma_take
                    || (str_queued && tmemz_lead_ok)
                    || (|done_pipe_q);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            done_pipe_q  <= '0;
`ifdef MUT_DESC_ON_COMMIT_CYCLE
            // desc_valid_q is a wire in this arm; see the assign below.
`else
            desc_valid_q <= 1'b0;
`endif
            desc_done_q  <= 1'b0;
        end else if (tick_en) begin
            done_pipe_q  <= (done_pipe_q >> 1) | done_inject;
`ifdef MUT_DESC_ON_COMMIT_CYCLE
            // desc_valid_q is a wire in this arm; see the assign below.
`else
            desc_valid_q <= desc_push;
`endif
            desc_done_q  <= done_arm;
        end
    end

`ifdef MUT_DESC_ON_COMMIT_CYCLE
    // The descriptor pulse taken off the commit itself rather than the flop, so
    // P = commit. The payload registers below still load at the END of the
    // commit, so the pulse arrives a cycle early carrying the previous op's
    // payload — both halves of the same defect.
    assign desc_valid_q = desc_push;
`endif
    // no-reset: the payload is only consumed while desc_valid_q (reset) is
    // set, and the commit that raises it loads the payload in the same cycle.
    always_ff @(posedge clk) begin
        if (tick_en && desc_push) begin
            desc_op_q   <= str_cmd.op;
            desc_warp_q <= str_cmd.warp;
            desc_row_q  <= str_cmd.effective_row;
            desc_hi_q   <= str_cmd.tmma_hi;
        end
    end

endmodule
