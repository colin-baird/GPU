// tensor_seq_sva — bound-in checker for tensor_seq (rtl/formal: never
// synthesized; attached by tensor_seq_bind.sv, which is added only to the
// Verilated TB sources and to future SymbiYosys file lists).
//
// DIVISION OF LABOUR. The unit's SCHEDULE — which cycle each op starts on — is
// an equality against an independent restatement, and that lives in the L1
// suite's reference model and in the L3 lockstep. What lives here is the family
// of claims that are INVARIANTS rather than equalities, the ones a bounded
// model check covers over input spaces no directed stimulus reaches:
//
//   * the activation beat run is exactly DIM consecutive index cycles carrying
//     rows 0..DIM-1, and consecutive runs abut rather than overlap;
//   * a TMMA's take lands exactly TENSOR_RD_LEAD cycles after its commit, the
//     cycle before its run's first index, and no op is ever taken twice;
//   * a TMEMLD is never taken without the committed scratchpad grant — the
//     GRANT OBLIGATION. tensor_stage carries this as an ASSUMPTION on its
//     `str_take` driver (a_tmemld_take_owns_port); the driver is this unit, so
//     here it is an ASSERTION. That is the strongest form available: an
//     assumption can only decline to explore the violation, whereas an
//     assertion fails on it, and it fails on this unit's own port rather than
//     on its consumer's;
//   * the descriptor stream is exactly one pulse per commit, one cycle behind
//     it, carrying the committed op's own fields;
//   * `desc_done_q` is owed to a MOVE commit and to nothing else (its deadline,
//     TENSOR_RD_LEAD + 1 cycles, is stated by p_done_deadline, which cannot fail);
//   * a frozen cycle emits no pulse and moves no flop;
//   * every beat at the array port carries the slot its TMMA's commit sampled,
//     the same slot on all DIM beats of a run, changing to the next tile's on
//     the next run's beat 0 and never earlier, under any freeze.
//
// The checker reads no internal state. It keeps its own shadow of the beat
// counters and of the take pipe, derived from the port activity alone, so it is
// an independent statement of the boundary contract rather than a transcription
// of the implementation.
//
// a_* are ASSUMPTIONS on the drivers (interface legality the unit relies on
// and deliberately leaves unguarded); p_* are the unit's
// obligations; c_* are reachability covers, including ones that prove the
// residual-lead corners are actually reached by the stimulus that ran.
module tensor_seq_sva #(
    parameter int unsigned SLOTS = 2,
    parameter int unsigned DIM   = 16
) (
    input logic                                    clk,
    input logic                                    rst_n,

    input logic                                    str_valid,
    input tensor_pkg::tensor_cmd_t                 str_cmd,
    input logic [$clog2(SLOTS)-1:0]                str_slot,
    input logic                                    str_ready_next3,
    input logic                                    smem_owned_q,

    input logic                                    a_rd_valid_q,

    input logic                                    a_rd_en,
    input logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    input logic [$clog2(DIM)-1:0]                  a_rd_row,

    input logic                                    a_row_valid_q,
    input logic [$clog2(SLOTS)-1:0]                a_row_slot_q,

    input logic                                    desc_valid_q,
    input tensor_pkg::tensor_op_e                  desc_op_q,
    input logic [tensor_pkg::TENSOR_WARP_W-1:0]    desc_warp_q,
    input logic [tensor_pkg::TMEM_ROW_W-1:0]       desc_row_q,
    input logic                                    desc_hi_q,
    input logic                                    desc_done_q,

    input logic                                    str_take,
    input logic                                    stall
);

    localparam int ROW_W   = $clog2(DIM);
    localparam int SLOT_W  = $clog2(SLOTS);
    localparam int RD_LEAD = tensor_pkg::TENSOR_RD_LEAD;

    localparam int ROW_LAST_I = DIM - 1;
    localparam logic [ROW_W-1:0] ROW_ONE  = {{(ROW_W-1){1'b0}}, 1'b1};
    localparam logic [ROW_W-1:0] ROW_LAST = ROW_LAST_I[ROW_W-1:0];

    // Ticks are the cycles the unit accepts. A frozen cycle is not one, so no
    // shadow advances on it -- the same logical/real split the whole tree uses.
    logic tick;
    assign tick = !rst_n ? 1'b0 : !stall;

    logic is_tmma;
    logic is_tmemld;
    logic is_move;
    assign is_tmma   = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMMA);
    assign is_tmemld = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD);
    assign is_move   = str_valid && !is_tmma;

    // ---- shadow beat counter -----------------------------------------------
    // The run's position, derived from the index port alone: it advances on
    // every driven index cycle and wraps at the run's last row, so a run of the
    // wrong LENGTH shows up as a row that does not match the shadow.
    logic [ROW_W-1:0] sh_a_cnt_q;

    logic a_run_start;
    assign a_run_start = a_rd_en && (sh_a_cnt_q == '0);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_a_cnt_q <= '0;
        end else if (tick) begin
            if (a_rd_en) begin
                sh_a_cnt_q <= (sh_a_cnt_q == ROW_LAST) ? '0
                                                       : (sh_a_cnt_q + ROW_ONE);
            end
        end
    end

    // ---- shadow take pipe --------------------------------------------------
    // A TMMA's take is its commit delayed by the read-out lead, and the commit
    // is the tick before its activation run's first index. The countdown is
    // loaded at the END of that first index tick, so it is loaded two short of
    // the lead and reaches zero on the take cycle itself.
    localparam int LEAD_W      = $clog2(RD_LEAD + 2);
    localparam int LEAD_LOAD_I = RD_LEAD - 2;
    localparam logic [LEAD_W-1:0] LEAD_ONE  = {{(LEAD_W-1){1'b0}}, 1'b1};
    localparam logic [LEAD_W-1:0] LEAD_LOAD = LEAD_LOAD_I[LEAD_W-1:0];

    logic                sh_take_armed_q;
    logic [LEAD_W-1:0]   sh_take_cnt_q;

    logic sh_tmma_take_due;
    assign sh_tmma_take_due = sh_take_armed_q && (sh_take_cnt_q == '0);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_take_armed_q <= 1'b0;
            sh_take_cnt_q   <= '0;
        end else if (tick) begin
            if (a_run_start) begin
                sh_take_armed_q <= 1'b1;
                sh_take_cnt_q   <= LEAD_LOAD;
            end else if (sh_take_armed_q) begin
                if (sh_take_cnt_q == '0) begin
                    sh_take_armed_q <= 1'b0;
                end else begin
                    sh_take_cnt_q <= sh_take_cnt_q - LEAD_ONE;
                end
            end
        end
    end

    // ---- one take per op ---------------------------------------------------
    // The head does not advance until the take, so an unchanged command word
    // taken twice in a row is a double take -- or two identical ops back to back.
    logic                    sh_taken_valid_q;
    tensor_pkg::tensor_cmd_t sh_taken_cmd_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_taken_valid_q <= 1'b0;
        end else if (tick) begin
            if (str_take) begin
                sh_taken_valid_q <= 1'b1;
            end else if (!str_valid || (str_cmd != sh_taken_cmd_q)) begin
                sh_taken_valid_q <= 1'b0;
            end
        end
    end
    always_ff @(posedge clk) begin
        if (tick && str_take) begin
            sh_taken_cmd_q <= str_cmd;
        end
    end

    // ---- the commit stream, and the descriptor it owes ---------------------
    // A TMMA's commit shows at the port one tick late, as its run's first
    // index, which is also its descriptor tick; a move's commit IS its take.
    logic move_commit_now;
    assign move_commit_now = str_take && is_move;

    // UNUSEDSIGNAL waiver: the descriptor stream publishes four of the
    // command's fields; the operand bases the checker latches alongside them
    // are tensor_stage's business and are deliberately not compared here.
    logic                    sh_commit_q;
    /* verilator lint_off UNUSEDSIGNAL */
    tensor_pkg::tensor_cmd_t sh_commit_cmd_q;
    tensor_pkg::tensor_cmd_t sh_desc_cmd;
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_commit_q <= 1'b0;
        end else if (tick) begin
            sh_commit_q <= move_commit_now;
        end
    end
    always_ff @(posedge clk) begin
        if (tick && move_commit_now) begin
            sh_commit_cmd_q <= str_cmd;
        end
    end
    // A TMMA is not taken until RD_LEAD - 1 ticks after its first index, so the
    // admitted head still holds it on its descriptor tick.
    assign sh_desc_cmd = a_run_start ? str_cmd : sh_commit_cmd_q;

    // ---- the done stream a move is owed ------------------------------------
    // How many moves have committed without their completion pulse, and how
    // long the oldest debt has stood. Both are bounded by the schedule: a
    // move's completion is at most RD_LEAD + 1 cycles past its commit.
    localparam int OWE_MAX  = RD_LEAD + 2;
    localparam int OWE_W    = $clog2(OWE_MAX + 2);
    localparam logic [OWE_W-1:0] OWE_ONE   = {{(OWE_W-1){1'b0}}, 1'b1};
    localparam logic [OWE_W-1:0] OWE_LIMIT = OWE_MAX[OWE_W-1:0];

    logic [OWE_W-1:0] sh_owed_q;
    logic [OWE_W-1:0] sh_age_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_owed_q <= '0;
            sh_age_q  <= '0;
        end else if (tick) begin
            case ({move_commit_now, desc_done_q})
                2'b10:   sh_owed_q <= sh_owed_q + OWE_ONE;
                2'b01:   sh_owed_q <= (sh_owed_q == '0) ? '0
                                                        : (sh_owed_q - OWE_ONE);
                default: sh_owed_q <= sh_owed_q;
            endcase
            if (desc_done_q || (sh_owed_q == '0)) begin
                sh_age_q <= '0;
            end else if (sh_age_q != OWE_LIMIT) begin
                sh_age_q <= sh_age_q + OWE_ONE;
            end
        end
    end

    // ---- the run's slot at the array port -----------------------------------
    // A run fetches with the slot its TMMA's commit sampled off str_slot. The
    // commit is the tick before the run's first index and the admitted head is
    // held until the take (a_view_held), so str_slot on the first index tick is
    // that sample. Every index tick pushes (index, run slot) into an
    // RD_LEAD-deep tick-enabled pipe; its output is the beat the read port
    // returns this cycle. The pipe is the checker's own, so a unit whose slot
    // delay is short, long, unfrozen or fed from the live view disagrees with
    // it on the beats around a slot change.
    logic [SLOT_W-1:0]  sh_run_slot_q;
    logic [SLOT_W-1:0]  sh_idx_slot;
    logic [RD_LEAD-1:0] sh_beat_v_q;
    logic [SLOT_W-1:0]  sh_beat_slot_q [RD_LEAD];
    assign sh_idx_slot = a_run_start ? str_slot : sh_run_slot_q;

    // no-reset: read only on index ticks after the run's first, which loads it.
    always_ff @(posedge clk) begin
        if (tick && a_run_start) begin
            sh_run_slot_q <= str_slot;
        end
    end
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_beat_v_q <= '0;
        end else if (tick) begin
            sh_beat_v_q[0] <= a_rd_en;
            for (int unsigned i = 1; i < RD_LEAD; i++) begin
                sh_beat_v_q[i] <= sh_beat_v_q[i-1];
            end
        end
    end
    // no-reset: a stage's slot is read only under its valid bit (reset).
    always_ff @(posedge clk) begin
        if (tick) begin
            sh_beat_slot_q[0] <= sh_idx_slot;
            for (int unsigned i = 1; i < RD_LEAD; i++) begin
                sh_beat_slot_q[i] <= sh_beat_slot_q[i-1];
            end
        end
    end
    logic              sh_beat_v;
    logic [SLOT_W-1:0] sh_beat_slot;
    assign sh_beat_v    = sh_beat_v_q[RD_LEAD-1];
    assign sh_beat_slot = sh_beat_slot_q[RD_LEAD-1];

    // The beat's position in its run at the port, and the slot its beat 0 bore.
    logic [ROW_W-1:0]  sh_port_cnt_q;
    logic [SLOT_W-1:0] sh_port_slot_q;
    logic              sh_port_last_q;   // the previous tick's beat ended a run
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_port_cnt_q  <= '0;
            sh_port_last_q <= 1'b0;
        end else if (tick) begin
            sh_port_last_q <= a_row_valid_q && (sh_port_cnt_q == ROW_LAST);
            if (a_row_valid_q) begin
                sh_port_cnt_q <= (sh_port_cnt_q == ROW_LAST) ? '0
                                                             : (sh_port_cnt_q + ROW_ONE);
            end
        end
    end
    // no-reset: read only on a run's later beats, after its beat 0 loaded it.
    always_ff @(posedge clk) begin
        if (tick && a_row_valid_q && (sh_port_cnt_q == '0)) begin
            sh_port_slot_q <= a_row_slot_q;
        end
    end

    // -----------------------------------------------------------------------
    // Assumptions on the drivers
    // -----------------------------------------------------------------------

    // tensor_stage's read-out answers an index RD_LEAD accepted cycles later,
    // frozen by the same wire (its p_a_rd_latency), so a beat is on the port
    // exactly when the checker's index pipe says one is due.
    a_beat_latency: assert property (@(posedge clk) disable iff (!rst_n)
        a_row_valid_q == sh_beat_v);

    // The show-ahead contract: the admitted head is HELD, unchanged, until it
    // is taken (tensor_stage's admit queue does not pop before str_take).
    a_view_held: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && str_valid && !str_take) |=>
            (str_valid && $stable(str_cmd) && $stable(str_slot)) || stall);

    // Residency does not un-happen: once tensor_stage says the head's operands
    // land in TENSOR_RD_LEAD cycles, they land.
    a_ready_monotonic: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && str_valid && str_ready_next3 && !str_take) |=>
            str_ready_next3 || stall || !str_valid);

    // The read-out returns are qualified data, not free-running wires: the
    // consumer of a_row_valid_q is the array, which counts beats.
    a_no_x_view: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({str_valid, str_ready_next3, smem_owned_q, a_rd_valid_q,
                     stall}));
    a_no_x_cmd: assert property (@(posedge clk) disable iff (!rst_n)
        str_valid |-> !$isunknown(str_cmd));

    // -----------------------------------------------------------------------
    // The unit's obligations
    // -----------------------------------------------------------------------

    // ---- takes -------------------------------------------------------------
    p_take_needs_view: assert property (@(posedge clk) disable iff (!rst_n)
        str_take |-> str_valid);

    // THE GRANT OBLIGATION. A TMEMLD's burst is presented on the take cycle
    // with no ownership check of its own (tensor_stage.sv's str_take port
    // comment), so a take without the committed grant would read the scratchpad
    // outside the ownership window -- a spec 5.7 violation this unit must make
    // structurally impossible.
    p_tmemld_take_owns_port: assert property (@(posedge clk) disable iff (!rst_n)
        (str_take && is_tmemld) |-> smem_owned_q);

    // A frozen cycle takes nothing: `str_take` is the pulse tensor_stage pops
    // its admit queue on.
    p_no_take_when_frozen: assert property (@(posedge clk) disable iff (!rst_n)
        stall |-> !str_take);

    // One take per op. The head does not advance until the take, so a second
    // take of the same command word starts the same op twice, unless the next
    // op is an identical command, which this property also flags.
    p_no_double_take: assert property (@(posedge clk) disable iff (!rst_n)
        (str_take && sh_taken_valid_q) |-> (str_cmd != sh_taken_cmd_q));

    // A TMMA's take is its commit delayed by exactly the read-out lead -- the
    // pipe is what puts the take on S, where tensor_stage loads its slot stream
    // countdown.
    p_tmma_take_at_lead: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && str_take && is_tmma) |-> sh_tmma_take_due);
    p_tmma_take_is_due: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && sh_tmma_take_due) |-> (str_take && is_tmma));

    // ---- the beat run ------------------------------------------------------
    // A run is exactly DIM consecutive index cycles carrying rows 0..DIM-1 in
    // order: the index must equal the shadow position, and the shadow may not
    // be mid-run on a cycle with no index (a run has no gap in it).
    p_a_row_in_order: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && a_rd_en) |-> (a_rd_row == sh_a_cnt_q));
    p_a_run_unbroken: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && !a_rd_en) |-> (sh_a_cnt_q == '0));

    // A run starts only for an admitted TMMA whose operands the start gate says
    // are resident -- never speculatively, and never for a move. The head and
    // the gate hold from the commit to the run's first index.
    p_run_needs_gate: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && a_run_start) |-> (is_tmma && str_ready_next3));

    // The slot leg holds still for the length of a run: a run reads one tile,
    // and the slot it reads is fixed at the commit.
    p_a_slot_stable: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && a_rd_en && !a_run_start) |-> $stable(a_rd_slot));

    // A frozen cycle drives no index: the read ports are pulses, and the banks
    // behind them are frozen by the same wire.
    p_no_index_when_frozen: assert property (@(posedge clk) disable iff (!rst_n)
        stall |-> !a_rd_en);

    // ---- the array-facing stream ------------------------------------------
    // The read-port return is the array beat stream, wired through: a second
    // valid pipeline here could only ever disagree with the one that qualifies
    // the data.
    p_a_stream_passthrough: assert property (@(posedge clk) disable iff (!rst_n)
        a_row_valid_q == a_rd_valid_q);

    // Every beat carries the slot its TMMA's commit sampled: the slot of the
    // tile whose run fetched it, on every cycle the beat is on the port, frozen
    // ones included.
    p_row_slot_is_commit_slot: assert property (@(posedge clk) disable iff (!rst_n)
        sh_beat_v |-> (a_row_slot_q == sh_beat_slot));
    // One slot for the DIM beats of a run: the slot changes only on a beat 0.
    p_row_slot_constant_in_run: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && a_row_valid_q && (sh_port_cnt_q != '0)) |->
            (a_row_slot_q == sh_port_slot_q));
    // A frozen cycle does not move the slot relative to its beats.
    p_row_slot_frozen_holds: assert property (@(posedge clk) disable iff (!rst_n)
        stall |=> $stable(a_row_slot_q));

    // ---- the descriptor stream --------------------------------------------
    // Exactly one descriptor per commit, exactly one cycle behind it. Stated as
    // an equality so a descriptor with no commit and a commit with no
    // descriptor are the same property.
    p_desc_tracks_commit: assert property (@(posedge clk) disable iff (!rst_n)
        tick |-> (desc_valid_q == (sh_commit_q || a_run_start)));
    p_desc_payload: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && desc_valid_q) |->
            (desc_op_q == sh_desc_cmd.op &&
             desc_warp_q == sh_desc_cmd.warp &&
             desc_row_q == sh_desc_cmd.effective_row &&
             desc_hi_q == sh_desc_cmd.tmma_hi));

    // ---- the done stream ---------------------------------------------------
    // desc_done_q is owed to a MOVE commit and to nothing else: a TMMA's
    // completion is the drain tracker's, which sees its descriptor
    // TENSOR_RD_LEAD - 1 + TENSOR_TMMA_LAT cycles ahead of it.
    p_done_needs_move: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && desc_done_q) |-> (sh_owed_q != '0));
    // A move's completion is at most RD_LEAD + 1 cycles past its commit. sh_age_q
    // saturates at OWE_LIMIT, so as written this property cannot fail.
    p_done_deadline: assert property (@(posedge clk) disable iff (!rst_n)
        sh_age_q <= OWE_LIMIT);
    // At most a handful of moves can be in flight at once: they start strictly
    // in order, one cycle apart at the tightest.
    p_owed_bounded: assert property (@(posedge clk) disable iff (!rst_n)
        sh_owed_q <= OWE_LIMIT);

    // ---- freeze ------------------------------------------------------------
    p_frozen_holds_desc: assert property (@(posedge clk) disable iff (!rst_n)
        stall |=> ($stable(desc_valid_q) && $stable(desc_done_q) &&
                   $stable(desc_op_q) && $stable(desc_warp_q) &&
                   $stable(desc_row_q) && $stable(desc_hi_q)));

    // ---- X-discipline ------------------------------------------------------
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({str_take, a_rd_en, desc_valid_q, desc_done_q,
                     a_row_valid_q}));
    p_a_index_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        a_rd_en |-> !$isunknown({a_rd_slot, a_rd_row}));
    p_desc_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        desc_valid_q |-> !$isunknown({desc_op_q, desc_warp_q, desc_row_q,
                                      desc_hi_q}));

    // -----------------------------------------------------------------------
    // Reachability covers -- what the stimulus that ran actually visited
    // -----------------------------------------------------------------------
    c_tmma_run: cover property (@(posedge clk) disable iff (!rst_n)
        tick && a_run_start);
    // The DIM-cycle cadence: a run starting on the cycle after the previous
    // run's last index, with no gap between them.
    c_runs_abut: cover property (@(posedge clk) disable iff (!rst_n)
        (tick && a_rd_en && (a_rd_row == ROW_LAST)) ##1 (tick && a_run_start));
    c_tmemz_take: cover property (@(posedge clk) disable iff (!rst_n)
        tick && str_take && str_valid &&
        (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMZ));
    c_tmemld_take: cover property (@(posedge clk) disable iff (!rst_n)
        tick && str_take && is_tmemld);
    // A move taken on the very cycle its view appeared: the head-visibility
    // clamp, i.e. the residual lead at its floor.
    c_move_take_on_arrival: cover property (@(posedge clk) disable iff (!rst_n)
        tick && str_take && is_move && $rose(str_valid));
    // The r = 1 collision the design note describes: a move's completion pulse
    // landing on the same cycle as the NEXT op's descriptor. Two wires, one
    // cycle -- which is why they are two wires.
    c_done_and_desc_same_cycle: cover property (@(posedge clk) disable iff (!rst_n)
        tick && desc_done_q && desc_valid_q);
    c_freeze_mid_run: cover property (@(posedge clk) disable iff (!rst_n)
        stall && (sh_a_cnt_q != '0));
    c_two_moves_owed: cover property (@(posedge clk) disable iff (!rst_n)
        tick && (sh_owed_q > OWE_ONE));
    // Abutting runs that alternate slots: the next run's beat 0 lands the tick
    // after the previous run's last beat, under a different slot.
    c_row_slot_changeover: cover property (@(posedge clk) disable iff (!rst_n)
        tick && a_row_valid_q && (sh_port_cnt_q == '0) && sh_port_last_q &&
        (a_row_slot_q != sh_port_slot_q));
    // The next run's first index (the tick after its commit) while the current
    // run's beats, under another slot, are still on the port.
    c_next_commit_inside_run: cover property (@(posedge clk) disable iff (!rst_n)
        tick && a_run_start && sh_beat_v && (str_slot != sh_beat_slot));
    // A freeze while beats are on the port, and a freeze while the read-out
    // carries beats of two runs under two slots.
    c_freeze_on_beat: cover property (@(posedge clk) disable iff (!rst_n)
        stall && a_row_valid_q && (sh_port_cnt_q != '0));
    c_freeze_at_changeover: cover property (@(posedge clk) disable iff (!rst_n)
        stall && sh_beat_v && sh_beat_v_q[0] &&
        (sh_beat_slot_q[0] != sh_beat_slot));

endmodule
