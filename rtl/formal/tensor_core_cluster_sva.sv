// tensor_core_cluster_sva — bound-in checker for the arguments tensor_core_cluster rests on
// that no single unit's checker can state (rtl/formal: never synthesized; attached by
// tensor_core_cluster_bind.sv, which is added only to the Verilated TB sources).
//
// The weight tile reaches tensor_array as a plane (tensor_stage's weight-store flops), the
// activation run as beats with their slot (tensor_seq), and the array finds row 0 with its own
// beat counter. The three producers exchange no handshake, so the composition is correct only
// if their schedules line up. Each property below states one of those alignments across the
// internal edges (design note resources/rtl_units/tensor_core_cluster.md):
//
//   ROW-COUNTER PHASE (design note invariant 7). A run's start is taken from the SEQUENCER'S
//   side — the TMMA take on str_take, which is S — never from the array's counter. The run's
//   beat 0 is the first accepted cycle after the take; on it the array's cnt_q is 0, and the
//   run is exactly DIM consecutive accepted beats with cnt_q equal to the beat index. No beat
//   reaches the array outside a run. All of it from reset.
//   COMMIT ALIGNMENT. The array's commit marker is high on exactly the accepted cycle after
//   beat 0 (S + 2 unfrozen) and on no other accepted cycle, with the run's slot selected.
//   SLOT AGREEMENT. The slot the array's port carries is constant across the run and is the
//   slot tensor_stage presented for that op at its take, which is the slot its fill was
//   decided into (fills and takes are matched in order through a shadow FIFO).
//   PLANE RESIDENCY. On the commit cycle the run's weight store is not being written, has
//   taken exactly the tile's FETCH_PER_TILE bank-row writes since its fill was decided and
//   nothing after, and the slot is still held; from the take through the last beat the slot
//   stays held, no fill is decided into it and neither of its stores is written.
//   DRAIN/ARRAY PAIRING (design note invariant 1). tensor_drain's accumulate drive and the
//   array's output-row valid are high on the same cycles, with the same end-of-tile marker.
//   OVERWRITE/BURST PAIRING (design note invariants 2 and 3). A TMEMLD's overwrite drive and
//   tensor_stage's burst-return marker are high on the same cycles; a TMEMZ's drive never
//   meets one.
//
// Internal nets: everything but clk, rst_n and stall is internal to the cluster. The bind
// connects the cluster's own edge nets (str_*, a_row_*, acc_*) and, by hierarchical name,
// tensor_array's cnt_q / commit_q / slot_q / out_row_valid_q / out_row_last_q and its
// a_row_valid_q / a_row_slot_q ports, and tensor_stage's fill_decide, w_alloc_q,
// fill_wr_valid_q, fill_wr_is_a_q, fill_wr_slot_q and slot_busy_q; the drain's ovw_* drive
// and the stage's burst_data_valid_q are cluster nets.
//
// a_* check the composition's driver obligation (the freeze replicas agree); p_* are the
// cross-unit obligations; c_* are reachability covers. Each cover also counts its hits in a
// hit_* register that the cluster testbench reads back, because Verilator collects cover
// statements only under --coverage: the counters are what makes the antecedents' reach
// checkable in the tier-1 build.
module tensor_core_cluster_sva #(
    parameter int unsigned SLOTS         = 2,
    parameter int unsigned TC_STALL_REPL = 1
) (
    input logic                                      clk,
    input logic                                      rst_n,
    input logic [TC_STALL_REPL-1:0]                  stall,

    // stage <-> seq edge.
    input logic                                      str_valid,
    input logic                                      str_take,
    input tensor_pkg::tensor_op_e                    str_op,
    input logic [$clog2(SLOTS)-1:0]                  str_slot,

    // seq -> array edge, at the array's own port.
    input logic                                      arr_a_row_valid,
    input logic [$clog2(SLOTS)-1:0]                  arr_a_row_slot,

    // tensor_array internals.
    input logic [$clog2(tensor_pkg::TENSOR_ARRAY_DIM)-1:0]       arr_cnt_q,
    input logic [tensor_pkg::TENSOR_ARRAY_DIM-1:0]               arr_commit_q,
    input logic [tensor_pkg::TENSOR_ARRAY_DIM*$clog2(SLOTS)-1:0] arr_slot_q,
    input logic                                      arr_out_valid,
    input logic                                      arr_out_last,

    // tensor_stage internals.
    input logic                                      stg_fill_decide,
    input logic [$clog2(SLOTS)-1:0]                  stg_w_alloc_q,
    input logic                                      stg_fill_wr_valid_q,
    input logic                                      stg_fill_wr_is_a_q,
    input logic [$clog2(SLOTS)-1:0]                  stg_fill_wr_slot_q,
    input logic [SLOTS-1:0]                          stg_slot_busy_q,

    // drain -> tensor_mem accumulate drive.
    input logic                                      acc_valid_q,
    input logic                                      acc_last_q,

    // drain -> tensor_mem overwrite drive and the stage's burst return marker.
    input logic                                      ovw_valid_q,
    input logic                                      ovw_zero_q,
    input logic                                      burst_data_valid_q
);

    localparam int DIM    = tensor_pkg::TENSOR_ARRAY_DIM;
    localparam int SLOT_W = $clog2(SLOTS);
    localparam int CNT_W  = $clog2(DIM);
    // A tile is DIM*DIM bytes and a fill read one bank row: restated from spec §4.6.1, not
    // read from the stage.
    localparam int FETCH_PER_TILE = (DIM * DIM) / (tensor_pkg::SMEM_BANKS * 4);
    localparam logic [3:0] FETCH_W = FETCH_PER_TILE[3:0];
    // Tightest commit lead: for a fill decided at F the last weight write is enabled on F + 5
    // (first read F + 1, its data one cycle later, the write on that cycle) and the earliest
    // start is F + 9, so the commit is at F + 11 with five accepted cycles between the two.
    localparam logic [7:0] TIGHT_LEAD = 8'd5;

    // ---- the freeze ---------------------------------------------------------
    // One registered level carried by every replica (design note invariant 5: the driver's
    // obligation, unchecked inside the RTL). A driver that froze some consumers and released
    // others would leave every alignment below holding on the half it froze.
    a_stall_uniform: assert property (@(posedge clk) disable iff (!rst_n)
        (stall == '0) || (stall == '1));

    logic tick;
    assign tick = !stall[0];

    // ---- the sequencer's run start -----------------------------------------
    // str_take is already gated by the freeze; a TMMA's take is its start S.
    logic take_tmma;
    assign take_tmma = str_take && str_valid && (str_op == tensor_pkg::TENSOR_OP_TMMA);

    // ---- fills and takes, matched in order ----------------------------------
    // Every TMMA admitted decides exactly one fill, into the slot w_alloc_q names on the
    // decide cycle; TMMAs start in admission order, so the k-th take belongs to the k-th
    // fill. Depth 4 covers SLOTS = 2 decided-not-taken fills with margin.
    localparam int FQ_D = 4;
    logic [SLOT_W-1:0] fq_slot_q [FQ_D];
    logic [1:0]        fq_wr_q;
    logic [1:0]        fq_rd_q;
    logic [2:0]        fq_cnt_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fq_wr_q  <= '0;
            fq_rd_q  <= '0;
            fq_cnt_q <= '0;
        end else begin
            if (stg_fill_decide) begin
                fq_slot_q[fq_wr_q] <= stg_w_alloc_q;
                fq_wr_q            <= fq_wr_q + 2'd1;
            end
            if (take_tmma && fq_cnt_q != '0) begin
                fq_rd_q <= fq_rd_q + 2'd1;
            end
            fq_cnt_q <= fq_cnt_q + {2'd0, stg_fill_decide}
                                 - {2'd0, take_tmma && fq_cnt_q != '0};
        end
    end

    // A TMMA starts only on a decided fill, and the slot the staging buffer presents for it
    // is the slot that fill was decided into.
    p_take_has_fill: assert property (@(posedge clk) disable iff (!rst_n)
        take_tmma |-> (fq_cnt_q != '0));
    p_take_slot_is_fill_slot: assert property (@(posedge clk) disable iff (!rst_n)
        (take_tmma && fq_cnt_q != '0) |-> (str_slot == fq_slot_q[fq_rd_q]));
    p_fill_queue_bounded: assert property (@(posedge clk) disable iff (!rst_n)
        fq_cnt_q <= 3'(SLOTS));

    // ---- run shadow ----------------------------------------------------------
    // pend_q: a take has happened and its beat 0 is not yet accepted. pos_q: the index of the
    // beat the array must accept on the next accepted cycle (0 with !pend_q = no run).
    logic              pend_q;
    logic [SLOT_W-1:0] pend_slot_q;
    logic [CNT_W-1:0]  pos_q;
    logic [SLOT_W-1:0] run_slot_q;
    logic              in_run_q;     // a run's beats 1..DIM-1 are owed
    logic              commit_due_q; // beat 0 accepted, commit not yet accepted
    logic              ran_q;        // a run has completed since reset

    logic beat0_now;
    logic beat_now;
    assign beat0_now = tick && !in_run_q && pend_q;
    assign beat_now  = tick && (in_run_q || pend_q);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pend_q       <= 1'b0;
            pos_q        <= '0;
            in_run_q     <= 1'b0;
            commit_due_q <= 1'b0;
            ran_q        <= 1'b0;
        end else begin
            if (tick) begin
                if (in_run_q) begin
                    pos_q <= pos_q + CNT_W'(1);
                    if (pos_q == CNT_W'(DIM - 1)) begin
                        in_run_q <= 1'b0;
                        ran_q    <= 1'b1;
                    end
                end else if (pend_q) begin
                    pos_q    <= CNT_W'(1);
                    in_run_q <= 1'b1;
                    pend_q   <= 1'b0;
                end
                commit_due_q <= beat0_now;
            end
            // A take never coincides with a pending beat 0 (p_runs_never_overlap), so the
            // set below cannot race the clear above.
            if (take_tmma) begin
                pend_q <= 1'b1;
            end
        end
    end

    // no-reset: read only under pend_q / in_run_q (reset), loaded with them.
    always_ff @(posedge clk) begin
        if (take_tmma) begin
            pend_slot_q <= str_slot;
        end
        if (beat0_now) begin
            run_slot_q <= pend_slot_q;
        end
    end

    logic [SLOT_W-1:0] cur_slot;
    assign cur_slot = in_run_q ? run_slot_q : pend_slot_q;

    // Runs abut or follow a gap, never overlap: a take lands while no beat 0 is pending and
    // either no run is in flight or the run's last beat is being accepted this cycle.
    p_runs_never_overlap: assert property (@(posedge clk) disable iff (!rst_n)
        take_tmma |-> (!pend_q && (!in_run_q || pos_q == CNT_W'(DIM - 1))));

    // The beat run starts on the cycle after the take (a_start = S + 1), held there through a
    // freeze.
    p_beat0_follows_take: assert property (@(posedge clk) disable iff (!rst_n)
        take_tmma |=> arr_a_row_valid);

    // Invariant 7: beat 0 meets a zero counter, every later beat its own index.
    p_phase_at_run_start: assert property (@(posedge clk) disable iff (!rst_n)
        beat0_now |-> (arr_a_row_valid && arr_cnt_q == '0));
    p_phase_in_run: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && in_run_q) |-> (arr_a_row_valid && arr_cnt_q == pos_q));
    // Exactly DIM beats: nothing reaches the array outside a run, from reset on.
    p_no_stray_beat: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && !in_run_q && !pend_q) |-> !arr_a_row_valid);

    // Slot agreement at the array's port, for every beat of the run.
    p_slot_constant_in_run: assert property (@(posedge clk) disable iff (!rst_n)
        beat_now |-> (arr_a_row_slot == cur_slot));

    // ---- commit alignment ---------------------------------------------------
    p_commit_after_beat0: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && commit_due_q) |-> (arr_commit_q == '1
                                    && arr_slot_q == {DIM{run_slot_q}}));
    p_commit_only_then: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && !commit_due_q) |-> (arr_commit_q == '0));

    // ---- plane residency ------------------------------------------------------
    // The stores' write enables, restated from the fill write pipeline's registered
    // descriptor: a weight write to slot s on an accepted cycle, and any write to slot s.
    logic [SLOTS-1:0] w_wr;
    logic [SLOTS-1:0] any_wr;
    logic [SLOTS-1:0] decide_into;
    always_comb begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            any_wr[s] = tick && stg_fill_wr_valid_q
                     && (stg_fill_wr_slot_q == SLOT_W'(s));
            w_wr[s]   = any_wr[s] && !stg_fill_wr_is_a_q;
            decide_into[s] = stg_fill_decide && (stg_w_alloc_q == SLOT_W'(s));
        end
    end

    // Per slot: weight writes since the last fill decided into it, and accepted cycles since
    // its last weight write (saturating; for the tightest-lead cover).
    logic [3:0] wcnt_q  [SLOTS];
    logic [7:0] since_q [SLOTS];
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                wcnt_q[s]  <= '0;
                since_q[s] <= 8'hFF;
            end
        end else begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                if (decide_into[s]) begin
                    wcnt_q[s] <= '0;
                end else if (w_wr[s] && wcnt_q[s] != 4'hF) begin
                    wcnt_q[s] <= wcnt_q[s] + 4'd1;
                end
                if (w_wr[s]) begin
                    since_q[s] <= 8'd0;
                end else if (tick && since_q[s] != 8'hFF) begin
                    since_q[s] <= since_q[s] + 8'd1;
                end
            end
        end
    end

    logic commit_now;
    assign commit_now = tick && commit_due_q;

    p_plane_not_written_at_commit: assert property (@(posedge clk) disable iff (!rst_n)
        commit_now |-> !w_wr[run_slot_q]);
    p_plane_is_the_fill: assert property (@(posedge clk) disable iff (!rst_n)
        commit_now |-> (wcnt_q[run_slot_q] == FETCH_W));
    p_slot_held_at_commit: assert property (@(posedge clk) disable iff (!rst_n)
        commit_now |-> (stg_slot_busy_q[run_slot_q] && !decide_into[run_slot_q]));
    // From the take through the last beat the slot is held and nothing lands in it.
    p_slot_held_through_run: assert property (@(posedge clk) disable iff (!rst_n)
        (tick && (in_run_q || pend_q)) |-> (stg_slot_busy_q[cur_slot]
                                            && !decide_into[cur_slot]
                                            && !any_wr[cur_slot]));

    // ---- drain / array pairing (design note invariant 1) ---------------------
    p_acc_pairs_array: assert property (@(posedge clk) disable iff (!rst_n)
        acc_valid_q == arr_out_valid);
    p_acc_last_pairs_array: assert property (@(posedge clk) disable iff (!rst_n)
        acc_valid_q |-> (acc_last_q == arr_out_last));

    // ---- overwrite / burst pairing (design note invariants 2 and 3) -------------
    // A TMEMLD's overwrite drive meets its burst's last return on the bus; a TMEMZ's drive
    // never meets a burst return, so the zero payload is never mistaken for a burst row; and
    // a burst return is never left without its drive.
    p_tmemld_drive_meets_burst: assert property (@(posedge clk) disable iff (!rst_n)
        (ovw_valid_q && !ovw_zero_q) |-> burst_data_valid_q);
    p_tmemz_drive_no_burst: assert property (@(posedge clk) disable iff (!rst_n)
        (ovw_valid_q && ovw_zero_q) |-> !burst_data_valid_q);
    p_burst_has_drive: assert property (@(posedge clk) disable iff (!rst_n)
        burst_data_valid_q |-> (ovw_valid_q && !ovw_zero_q));

    // ---- reachability ----------------------------------------------------------
    logic c_run_start_now;
    logic c_beat0_frozen_now;
    logic c_commit_now;
    logic c_commit_frozen_now;
    logic c_abut_now;
    logic c_gap_now;
    logic c_commit_other_fill_now;
    logic c_commit_tight_now;
    logic c_acc_frozen_now;
    assign c_run_start_now     = beat0_now;
    assign c_beat0_frozen_now  = !tick && pend_q && !in_run_q;
    assign c_commit_now        = commit_now;
    assign c_commit_frozen_now = !tick && commit_due_q;
    assign c_abut_now          = take_tmma && in_run_q && pos_q == CNT_W'(DIM - 1);
    assign c_gap_now           = take_tmma && !in_run_q && ran_q;
    assign c_commit_other_fill_now = commit_now && stg_fill_wr_valid_q
                                  && (stg_fill_wr_slot_q != run_slot_q);
    assign c_commit_tight_now  = commit_now && (since_q[run_slot_q] <= TIGHT_LEAD);
    assign c_acc_frozen_now    = !tick && acc_valid_q;
    logic c_tmemld_drive_now;
    logic c_tmemz_drive_now;
    assign c_tmemld_drive_now  = tick && ovw_valid_q && !ovw_zero_q;
    assign c_tmemz_drive_now   = tick && ovw_valid_q && ovw_zero_q;

    c_run_start:        cover property (@(posedge clk) disable iff (!rst_n) c_run_start_now);
    c_beat0_frozen:     cover property (@(posedge clk) disable iff (!rst_n) c_beat0_frozen_now);
    c_commit:           cover property (@(posedge clk) disable iff (!rst_n) c_commit_now);
    c_commit_frozen:    cover property (@(posedge clk) disable iff (!rst_n) c_commit_frozen_now);
    c_abut:             cover property (@(posedge clk) disable iff (!rst_n) c_abut_now);
    c_gap:              cover property (@(posedge clk) disable iff (!rst_n) c_gap_now);
    c_commit_other_fill: cover property (@(posedge clk) disable iff (!rst_n)
        c_commit_other_fill_now);
    c_commit_tight:     cover property (@(posedge clk) disable iff (!rst_n) c_commit_tight_now);
    c_acc_frozen:       cover property (@(posedge clk) disable iff (!rst_n) c_acc_frozen_now);
    c_tmemld_drive:     cover property (@(posedge clk) disable iff (!rst_n) c_tmemld_drive_now);
    c_tmemz_drive:      cover property (@(posedge clk) disable iff (!rst_n) c_tmemz_drive_now);

    // Hit counters, read back by the cluster testbench (rtl/tb/tensor_core_cluster/).
    logic [31:0] hit_run_start;
    logic [31:0] hit_beat0_frozen;
    logic [31:0] hit_commit;
    logic [31:0] hit_commit_frozen;
    logic [31:0] hit_abut;
    logic [31:0] hit_gap;
    logic [31:0] hit_commit_other_fill;
    logic [31:0] hit_commit_tight;
    logic [31:0] hit_acc_frozen;
    logic [31:0] hit_tmemld_drive;
    logic [31:0] hit_tmemz_drive;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            hit_run_start         <= '0;
            hit_beat0_frozen      <= '0;
            hit_commit            <= '0;
            hit_commit_frozen     <= '0;
            hit_abut              <= '0;
            hit_gap               <= '0;
            hit_commit_other_fill <= '0;
            hit_commit_tight      <= '0;
            hit_acc_frozen        <= '0;
            hit_tmemld_drive      <= '0;
            hit_tmemz_drive       <= '0;
        end else begin
            hit_run_start         <= hit_run_start         + 32'(c_run_start_now);
            hit_beat0_frozen      <= hit_beat0_frozen      + 32'(c_beat0_frozen_now);
            hit_commit            <= hit_commit            + 32'(c_commit_now);
            hit_commit_frozen     <= hit_commit_frozen     + 32'(c_commit_frozen_now);
            hit_abut              <= hit_abut              + 32'(c_abut_now);
            hit_gap               <= hit_gap               + 32'(c_gap_now);
            hit_commit_other_fill <= hit_commit_other_fill + 32'(c_commit_other_fill_now);
            hit_commit_tight      <= hit_commit_tight      + 32'(c_commit_tight_now);
            hit_acc_frozen        <= hit_acc_frozen        + 32'(c_acc_frozen_now);
            hit_tmemld_drive      <= hit_tmemld_drive      + 32'(c_tmemld_drive_now);
            hit_tmemz_drive       <= hit_tmemz_drive       + 32'(c_tmemz_drive_now);
        end
    end

endmodule
