// tensor_cmd_fe_sva — bound-in checker for tensor_cmd_fe (rtl/formal: never
// synthesized; attached by tensor_cmd_fe_bind.sv, which is added only to the
// Verilated TB sources and to future SymbiYosys file lists).
//
// The checker re-derives the ENTIRE observable boundary from the accept stream
// and the two backward controls alone: one arrival-ordered shadow queue, an
// index for each of the unit's two cursors, and the completion port read off
// the shadow's front on the cycle it pops. It knows nothing about how the unit
// stores anything, so it is an independent statement of the contract rather
// than a transcription of the implementation.
//
// THE LOAD-BEARING PROPERTY is p_comp_identity: the completion port carries the
// identity of the OLDEST ACCEPTED, NOT-YET-COMPLETED op, always. That is spec
// section 4.6.1's per-warp in-order completion — the wait_group contract — in
// its strongest form, since it pins the joint order across all warps and a
// fortiori each warp's own. Any completion shortcut (a TMEMZ fast path, a
// "short op skips the queue" bypass, a per-op-class retire path) presents an
// identity that is not the shadow front and fails it on the cycle it fires.
//
// a_* are ASSUMPTIONS on the driver (the interface legality the unit's header
// declares undefined and deliberately leaves unguarded); p_* are the unit's
// obligations; c_* are reachability covers, including one that proves the
// out-of-order temptation is actually reachable in the stimulus that ran.
module tensor_cmd_fe_sva #(
    parameter int unsigned DEPTH          = 128,
    parameter int unsigned INFLIGHT_DEPTH = 8
) (
    input logic                            clk,
    input logic                            rst_n,

    // Port boundary
    input logic                            disp_valid_q,
    input tensor_pkg::tensor_cmd_t         disp_cmd_q,
    input logic                            head_done_q,
    input logic                            seq_take,
    input logic                            stall,

    input logic                            seq_valid_q,
    input tensor_pkg::tensor_cmd_t         seq_cmd_q,
    input logic                            inflight_full_q,
    input logic                            head_valid_q,
    input tensor_pkg::tensor_cmd_t         head_cmd_q,
    input logic                            full_q,
    input logic [$clog2(DEPTH+1)-1:0]      size_q,
    input logic [$clog2(DEPTH+1):0]        pushes_q,
    input logic                            comp_valid,
    input logic [tensor_pkg::TENSOR_WARP_W-1:0] comp_warp,
    input tensor_pkg::tensor_op_e          comp_op
);

    localparam int CNT_W  = $clog2(DEPTH + 1);
    localparam int PUSH_W = CNT_W + 1;
    localparam int IDX_W  = $clog2(DEPTH);

    localparam logic [31:0] DEPTH_W    = DEPTH[31:0];
    localparam logic [31:0] INFLIGHT_W = INFLIGHT_DEPTH[31:0];

    logic tick;
    assign tick = !stall;

    logic accept;
    logic take;
    logic retire;
    assign accept = disp_valid_q && tick;
    assign take   = seq_take    && tick;
    assign retire = head_done_q && tick;

    // ---- the arrival-ordered shadow queue ----------------------------------
    //
    // Entries live from accept to completion. `sh_head_q` names the oldest
    // not-yet-completed op — the retire view. The `sh_taken_q` entries starting
    // there are the ones in flight, so the entry just past them is the oldest
    // not-yet-taken op — the sequencer view. One queue and two cursors, derived
    // from the port contract rather than from the unit's two FIFO instances.
    tensor_pkg::tensor_cmd_t shadow_q [DEPTH];
    logic [IDX_W-1:0]  sh_head_q;
    logic [31:0]       sh_count_q;   // accepted, not yet completed
    logic [31:0]       sh_taken_q;   // taken, not yet completed
    logic [PUSH_W-1:0] sh_pushes_q;

    // head + offset, wrapped. Both offsets used below are at most DEPTH, and
    // the head is below DEPTH, so one conditional subtract is exact.
    function automatic logic [31:0] ring_index(input logic [31:0] offset);
        logic [31:0] raw;
        begin
            raw = {{(32-IDX_W){1'b0}}, sh_head_q} + offset;
            ring_index = (raw >= DEPTH_W) ? (raw - DEPTH_W) : raw;
        end
    endfunction

    // The ring arithmetic runs at 32 bits and is used at IDX_W: the high bits
    // are provably zero (every index is below DEPTH), which is what the
    // conditional subtract in ring_index() establishes.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [31:0] tail_index;
    logic [31:0] seq_index;
    logic [31:0] next_head_index;
    /* verilator lint_on UNUSEDSIGNAL */
    assign tail_index      = ring_index(sh_count_q);
    assign seq_index       = ring_index(sh_taken_q);
    assign next_head_index = ring_index(32'd1);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_head_q   <= '0;
            sh_count_q  <= 32'd0;
            sh_taken_q  <= 32'd0;
            sh_pushes_q <= '0;
        end else begin
            if (accept) begin
                shadow_q[tail_index[IDX_W-1:0]] <= disp_cmd_q;
                sh_pushes_q <= sh_pushes_q + {{(PUSH_W-1){1'b0}}, 1'b1};
            end
            sh_count_q <= sh_count_q + (accept ? 32'd1 : 32'd0)
                                     - (retire ? 32'd1 : 32'd0);
            sh_taken_q <= sh_taken_q + (take   ? 32'd1 : 32'd0)
                                     - (retire ? 32'd1 : 32'd0);
            if (retire) begin
                sh_head_q <= next_head_index[IDX_W-1:0];
            end
        end
    end

    // ---- driver contract (assumptions) -------------------------------------
    a_no_push_on_full: assert property (@(posedge clk) disable iff (!rst_n)
        disp_valid_q |-> !full_q);
    a_no_take_without_view: assert property (@(posedge clk) disable iff (!rst_n)
        seq_take |-> seq_valid_q);
    a_no_take_on_inflight_full: assert property (@(posedge clk) disable iff (!rst_n)
        seq_take |-> !inflight_full_q);
    a_no_done_without_head: assert property (@(posedge clk) disable iff (!rst_n)
        head_done_q |-> head_valid_q);

    // ---- the wait_group contract -------------------------------------------
    //
    // The pulse is COMBINATIONAL backward and presented DURING the completion
    // cycle: exactly the cycles on which an op retires, which is what makes the
    // decrement land on the same cycle the timing model stages its own.
    p_comp_valid_same_cycle: assert property (@(posedge clk) disable iff (!rst_n)
        comp_valid == retire);
    // ...carrying the identity of the OLDEST ACCEPTED, NOT-YET-COMPLETED op,
    // read out of the shadow queue's front on that same cycle.
    p_comp_identity: assert property (@(posedge clk) disable iff (!rst_n)
        comp_valid |-> (comp_warp == shadow_q[sh_head_q].warp
                        && comp_op == shadow_q[sh_head_q].op));
    // No decrement fires on a frozen cycle (timing_discipline.md rows 16, 22).
    p_no_comp_when_frozen: assert property (@(posedge clk) disable iff (!rst_n)
        stall |-> !comp_valid);
    // A completion may only fire for an op that was taken: the retire view is
    // the only path out, and it holds taken ops alone.
    p_no_completion_without_flight: assert property (@(posedge clk) disable iff (!rst_n)
        head_done_q |-> (sh_taken_q != 32'd0));

    // ---- the two views ------------------------------------------------------
    p_head_identity: assert property (@(posedge clk) disable iff (!rst_n)
        head_valid_q |-> (head_cmd_q == shadow_q[sh_head_q]));
    p_seq_identity: assert property (@(posedge clk) disable iff (!rst_n)
        seq_valid_q |-> (seq_cmd_q == shadow_q[seq_index[IDX_W-1:0]]));
    p_head_valid_coherent: assert property (@(posedge clk) disable iff (!rst_n)
        head_valid_q == (sh_taken_q != 32'd0));
    p_seq_valid_coherent: assert property (@(posedge clk) disable iff (!rst_n)
        seq_valid_q == (sh_count_q != sh_taken_q));
    // The sequencer view is never behind the retire view in arrival order: an
    // op is taken before it can complete, so the taken population is a prefix
    // of the accepted one.
    p_views_ordered: assert property (@(posedge clk) disable iff (!rst_n)
        sh_taken_q <= sh_count_q);
    p_inflight_bound: assert property (@(posedge clk) disable iff (!rst_n)
        sh_taken_q <= INFLIGHT_W);
    p_inflight_full_coherent: assert property (@(posedge clk) disable iff (!rst_n)
        inflight_full_q == (sh_taken_q == INFLIGHT_W));

    // ---- occupancy accessors ------------------------------------------------
    p_size_tracks_handshake: assert property (@(posedge clk) disable iff (!rst_n)
        {{(32-CNT_W){1'b0}}, size_q} == sh_count_q);
    p_size_bound: assert property (@(posedge clk) disable iff (!rst_n)
        {{(32-CNT_W){1'b0}}, size_q} <= DEPTH_W);
    p_full_coherent: assert property (@(posedge clk) disable iff (!rst_n)
        full_q == ({{(32-CNT_W){1'b0}}, size_q} == DEPTH_W));
    p_pushes_tracks_handshake: assert property (@(posedge clk) disable iff (!rst_n)
        pushes_q == sh_pushes_q);

    // ---- freeze discipline --------------------------------------------------
    p_stall_holds_state: assert property (@(posedge clk) disable iff (!rst_n)
        stall |=> ($stable(seq_valid_q) && $stable(head_valid_q)
                   && $stable(inflight_full_q) && $stable(full_q)
                   && $stable(size_q) && $stable(pushes_q)));
    p_stall_holds_views: assert property (@(posedge clk) disable iff (!rst_n)
        stall |=> ((!head_valid_q || $stable(head_cmd_q))
                   && (!seq_valid_q || $stable(seq_cmd_q))));

    // ---- negative space -----------------------------------------------------
    // Neither view advances on its own: only its own control moves it.
    p_head_holds_without_done: assert property (@(posedge clk) disable iff (!rst_n)
        (head_valid_q && !retire) |=> (head_valid_q && $stable(head_cmd_q)));
    p_seq_holds_without_take: assert property (@(posedge clk) disable iff (!rst_n)
        (seq_valid_q && !take && !accept) |=> (seq_valid_q && $stable(seq_cmd_q)));

    // ---- X discipline -------------------------------------------------------
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({seq_valid_q, head_valid_q, inflight_full_q, full_q, size_q,
                     pushes_q, comp_valid}));
    p_views_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        ((!head_valid_q || !$isunknown(head_cmd_q))
         && (!seq_valid_q || !$isunknown(seq_cmd_q))));
    // comp_warp / comp_op are the in-flight head's fields with no qualifier of
    // their own, so the pulse is the only thing that says they mean anything.
    p_comp_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        comp_valid |-> !$isunknown({comp_warp, comp_op}));

    // ---- reachability covers ------------------------------------------------
    c_full: cover property (@(posedge clk) disable iff (!rst_n) full_q);
    c_inflight_full: cover property (@(posedge clk) disable iff (!rst_n)
        inflight_full_q);
    c_accept_take_done: cover property (@(posedge clk) disable iff (!rst_n)
        accept && take && retire);
    c_back_to_back_completion: cover property (@(posedge clk) disable iff (!rst_n)
        comp_valid && $past(comp_valid));
    // The out-of-order temptation, proven reachable: a TMEMZ — the shortest op
    // in the ISA, and the one spec section 4.6.1 names as the fast-path
    // candidate — accepted while older work is still outstanding.
    c_tmemz_queued_behind_older_work: cover property (@(posedge clk) disable iff (!rst_n)
        accept && (disp_cmd_q.op == tensor_pkg::TENSOR_OP_TMEMZ)
        && (sh_count_q >= 32'd2));

endmodule
