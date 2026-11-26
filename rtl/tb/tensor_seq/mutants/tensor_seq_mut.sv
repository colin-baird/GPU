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
//                        second tile's activation run starts at prev_S + DIM - 1
//                        and the two runs OVERLAP by a beat. Every tile is still the
//                        right length and every descriptor still rides its own
//                        commit, so only a check on WHICH cycle the second run
//                        starts sees it.
//   MUT_MOVE_CHAINS_ON_CAD
//                        A TMEMZ gated on the CADENCE countdown instead of the
//                        completion one. That is the exact confusion spec
//                        §4.6.1's strict-ordering rule exists to prevent: the
//                        move would execute while the tile ahead of it is still
//                        draining through the array, DIM cycles after its start
//                        rather than at its completion.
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
//                        of DIM. The array would see a fifteen-row tile and run
//                        its next weight commit a beat early, which no value
//                        check downstream of a functional oracle could see.
//   MUT_ACT_OFFSET_TWO   The activation run starts TWO cycles after the commit
//                        instead of one, so beat 0 reaches the array at S + 2
//                        rather than S + 1 while the run keeps its length.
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
//   MUT_ROW_SLOT_SHORT   The run's slot delayed RD_LEAD - 1 stages instead of
//                        RD_LEAD, so the slot runs one beat ahead of its data:
//                        right on every beat but the last of a run abutting a
//                        run on another slot, which carries the next tile's.
//   MUT_ROW_SLOT_LONG    The slot delayed RD_LEAD + 1 stages: the next run's
//                        beat 0 carries the previous tile's slot.
//   MUT_ROW_SLOT_NO_FREEZE
//                        The slot delay line clocked through the freeze, so a
//                        frozen cycle shifts the slot against the frozen beats.
//                        Invisible while the slot is constant; a freeze inside
//                        the read-out window of a slot change misaligns it.
//   MUT_ROW_SLOT_LIVE    The slot delay line fed from the live str_slot instead
//                        of the commit-captured register, so once the head
//                        advances past the take the run's later beats carry
//                        the next op's slot.
//   MUT_SLOT_AT_TAKE     The run's slot register loaded at the take S instead of
//                        the commit S - RD_LEAD: the first RD_LEAD indices of a
//                        run, and their beats, carry the previous tile's slot.

module tensor_seq_mut #(
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2,
    // and must match the tensor_stage instance this unit indexes.
    parameter int unsigned SLOTS = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Tensor array dimension: spec §4.6.1's tensor_array_dim.
    parameter int unsigned DIM   = tensor_pkg::TENSOR_ARRAY_DIM
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Admitted-op view in (show-ahead; str_valid as in the header). UNUSEDSIGNAL waiver: of
    // the command record this unit reads the class and the descriptor fields; the operand
    // bases are tensor_stage's.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                                    str_valid,
    input  tensor_pkg::tensor_cmd_t                 str_cmd,
    /* verilator lint_on UNUSEDSIGNAL */
    // str_valid without tensor_stage's same-cycle head bypass (REGISTERED forward: its
    // admit-queue head-valid flop). Read only by start_gap's TMEMZ clause, keeping the
    // request condition a function of committed state.
    input  logic                                    str_queued,
    input  logic [$clog2(SLOTS)-1:0]                str_slot,
    input  logic                                    str_ready_next3,

    // Committed scratchpad grant (REGISTERED forward). A TMEMLD's first burst read is
    // presented on its take cycle with no ownership check of its own, so the take is gated here.
    input  logic                                    smem_owned_q,

    // Staging-buffer read-out data in (REGISTERED forward, TENSOR_RD_LEAD cycles after the
    // index): logical tile rows.
    input  logic                                    a_rd_valid_q,
    input  logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_rd_data_q,

    // Staging-buffer read-out index out (COMBINATIONAL forward), captured by tensor_stage's
    // index-capture registers at the end of the cycle.
    output logic                                    a_rd_en,
    output logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    output logic [$clog2(DIM)-1:0]                  a_rd_row,

    // Array-facing activation stream out (REGISTERED forward): runs of DIM beats from S + 1,
    // with the run's pair slot.
    output logic                                    a_row_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_row_data_q,
    output logic [$clog2(SLOTS)-1:0]                a_row_slot_q,

    // Descriptor stream out (REGISTERED forward): one pulse per started op on P = commit + 1.
    // desc_done_q is a separate pulse on a move's chain point C, the cycle tensor_drain
    // drives the overwrite port; never for a TMMA.
    output logic                                    desc_valid_q,
    output tensor_pkg::tensor_op_e                  desc_op_q,
    output logic [tensor_pkg::TENSOR_WARP_W-1:0]    desc_warp_q,
    output logic [tensor_pkg::TMEM_ROW_W-1:0]       desc_row_q,
    output logic                                    desc_hi_q,
    output logic                                    desc_done_q,

    // Pop of tensor_stage's admitted head (COMBINATIONAL backward), on the take cycle: S
    // for a TMMA or TMEMLD, the commit for a TMEMZ (up to TENSOR_RD_LEAD cycles before S).
    output logic                                    str_take,

    // Start-cursor gap (COMBINATIONAL backward, to tensor_stage's scratchpad request; window
    // in the header), so tensor_stage keys its "TMEMLD next to start" clause on start order.
    output logic                                    start_gap,

    // Global freeze (REGISTERED backward), high on the frozen cycle.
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

    // A TMEMLD's chain point sits LD_LAG cycles past a TMEMZ's: S + BURST against
    // S + TENSOR_MOVE_LAT.
    localparam int BURST   = tensor_pkg::TENSOR_TMEMLD_BURST;
    localparam int LD_LAG  = BURST - tensor_pkg::TENSOR_MOVE_LAT;

    // Countdown load values on a TMMA commit at X (S = X + RD_LEAD, read from X + 1): the
    // cadence bound S + DIM and the completion bound S + L_TMMA, and their widths.
`ifdef MUT_CADENCE_OFF_BY_ONE
    localparam int CAD_LOAD_I  = DIM + RD_LEAD - 2;
`else
    localparam int CAD_LOAD_I  = DIM + RD_LEAD - 1;
`endif
    localparam int COMP_LOAD_I = L_TMMA + RD_LEAD - 1;
    localparam int CAD_W  = $clog2(CAD_LOAD_I + 1);
    localparam int COMP_W = $clog2(COMP_LOAD_I + 1);

    // Sized constants go through an int localparam and a part-select, so no 32-bit
    // expression is silently truncated.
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
    // cad_cnt_q: cycles to prev_S + DIM, saturating at 0; meaningful only while prev_tmma_q.
    // comp_cnt_q: cycles to the previous started op's chain point, saturating at 0.
    // Both reset to 0: the first op is bound by its start gate alone.
    logic                prev_tmma_q;
    logic [CAD_W-1:0]    cad_cnt_q;
    logic [COMP_W-1:0]   comp_cnt_q;

    // ---- take pipe ---------------------------------------------------------
    // A TMMA's take is its commit delayed RD_LEAD stages, landing on S. Any set stage means
    // committed but not yet taken, which blocks a second commit of the same op.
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

    // Order bounds, read on the commit cycle: a TMMA or TMEMZ may commit up to RD_LEAD
    // cycles before its bound, a TMEMLD only at it.
    logic tmma_order_ok;
    assign tmma_order_ok = prev_tmma_q ? (cad_cnt_q  <= CAD_LEAD)
                                       : (comp_cnt_q <= COMP_LEAD);

    // The TMEMZ commit bound, read by the move gate (on str_valid) and start_gap (on
    // str_queued).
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
                // S = now + RD_LEAD.
                prev_tmma_q <= 1'b1;
                cad_cnt_q   <= CAD_LOAD;
                comp_cnt_q  <= COMP_LOAD;
            end else if (move_commit) begin
                // S = now + r (r = comp_cnt_q); the new bound is this move's chain point.
                // For a TMEMZ that is one past the old bound, so the countdown holds. A
                // TMEMLD commits only at r = 0, so the sum below is exactly LD_LAG.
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

    // ---- activation beat run ------------------------------------------------
    // Index cycles [commit + 1, commit + DIM]; the counter idles at 0, beat 0's row.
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

    // no-reset: consumed only during the run (a_start_q / a_run_q), loaded by its commit.
    always_ff @(posedge clk) begin
`ifdef MUT_SLOT_AT_TAKE
        if (tick_en && tmma_take) begin
`else
        if (tick_en && tmma_commit) begin
`endif
            a_slot_q <= str_slot;
        end
    end

`ifdef MUT_ACT_OFFSET_TWO
    assign a_rd_en   = tick_en && (a_start_d2_q || a_run_q);
`else
    assign a_rd_en   = tick_en && (a_start_q || a_run_q);
`endif
    assign a_rd_slot = a_slot_q;
    assign a_rd_row  = a_beat_q;

    // The read port is driven on beat cycles alone, so its return is the beat stream.
    assign a_row_valid_q = a_rd_valid_q;
    assign a_row_data_q  = a_rd_data_q;

    // The slot, delayed by the read-out depth: each beat carries its index's slot (no-reset:
    // read only under a_row_valid_q).
`ifdef MUT_ROW_SLOT_SHORT
    pipe_delay #(
        .WIDTH(SLOT_W),
        .DEPTH(RD_LEAD - 1)
    ) u_row_slot (
        .clk(clk),
        .en (tick_en),
        .d  (a_slot_q),
        .q  (a_row_slot_q)
    );
`elsif MUT_ROW_SLOT_LONG
    pipe_delay #(
        .WIDTH(SLOT_W),
        .DEPTH(RD_LEAD + 1)
    ) u_row_slot (
        .clk(clk),
        .en (tick_en),
        .d  (a_slot_q),
        .q  (a_row_slot_q)
    );
`elsif MUT_ROW_SLOT_NO_FREEZE
    pipe_delay #(
        .WIDTH(SLOT_W),
        .DEPTH(RD_LEAD)
    ) u_row_slot (
        .clk(clk),
        .en (1'b1),
        .d  (a_slot_q),
        .q  (a_row_slot_q)
    );
`elsif MUT_ROW_SLOT_LIVE
    pipe_delay #(
        .WIDTH(SLOT_W),
        .DEPTH(RD_LEAD)
    ) u_row_slot (
        .clk(clk),
        .en (tick_en),
        .d  (str_slot),
        .q  (a_row_slot_q)
    );
`else
    pipe_delay #(
        .WIDTH(SLOT_W),
        .DEPTH(RD_LEAD)
    ) u_row_slot (
        .clk(clk),
        .en (tick_en),
        .d  (a_slot_q),
        .q  (a_row_slot_q)
    );
`endif

    // ---- descriptor handoff ------------------------------------------------
    logic desc_push;
`ifdef MUT_DESC_AT_TAKE
    assign desc_push = str_take;
`else
    assign desc_push = tmma_commit || move_commit;
`endif

    // Move arming: a TMEMZ committed at X with residual lead r arms at X + r and reaches its
    // chain point at X + r + 1. r = 0 arms off the commit; r >= 1 enters done_pipe_q at
    // bit r-1 and reaches bit 0 at X + r. Only a TMEMZ injects (a TMEMLD commits at
    // comp_cnt_q == 0).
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

    // A TMEMLD arms LD_LAG cycles after its commit, on its own chain, so done_pipe_q and the
    // start_gap it drives carry TMEMZ arms only (invariant 6).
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
        // A single-read burst reaches its chain point the cycle after the take.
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
    // High on [take, S] inclusive: the model's start cursor reports a started op only from
    // S + 1. TMMA: {S} = tmma_take. TMEMZ committed at X = S - r: the commit term covers a
    // queued X, |done_pipe_q [X+1, S]. TMEMLD: never, since its own S must keep the request up.
    // A level with no tick_en term; its inputs hold through a freeze.
    // Design note: resources/rtl_units/tensor_seq.md, Why this shape.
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
    // no-reset: consumed only while desc_valid_q (reset) is set, and loaded by the commit
    // that raises it.
    always_ff @(posedge clk) begin
        if (tick_en && desc_push) begin
            desc_op_q   <= str_cmd.op;
            desc_warp_q <= str_cmd.warp;
            desc_row_q  <= str_cmd.effective_row;
            desc_hi_q   <= str_cmd.tmma_hi;
        end
    end

endmodule
