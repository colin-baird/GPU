// fifo_mlab_sva — bound-in checker for fifo_mlab (rtl/formal: never
// synthesized; attached by fifo_mlab_bind.sv, which is added only to the
// Verilated TB sources and to future SymbiYosys file lists).
//
// Every property here is derived from the show-ahead contract stated in
// fifo_mlab.sv's header, never from the implementation's own expressions. The
// occupancy and push-count models below are INDEPENDENT re-derivations: they
// count the push/pop handshake at the port boundary and know nothing about the
// ring pointers, the bypass arm, or the head capture, so a shared counting bug
// in the DUT cannot be mirrored here.
//
// a_* are assertions checking the driver — the two legality preconditions the
// header declares unguarded (no push on full, no pop on empty). p_* are the
// unit's obligations. c_* are reachability covers proving the interesting
// antecedents are not vacuous (meaningful under a formal engine; Verilator
// collects them only under --coverage).
module fifo_mlab_sva #(
    parameter int unsigned WIDTH = 32,
    parameter int unsigned DEPTH = 16
) (
    input logic                       clk,
    input logic                       rst_n,

    // Port boundary
    input logic                       push,
    input logic [WIDTH-1:0]           push_data,
    input logic                       pop,
    input logic                       stall,
    input logic                       head_valid_q,
    input logic [WIDTH-1:0]           head_data_q,
    input logic                       full_q,
    input logic [$clog2(DEPTH+1)-1:0] size_q,
    input logic [$clog2(DEPTH+1):0]   pushes_q,

    // Internal ring and capture state, for the structural invariants the
    // header names as the reason the latency clauses hold.
    input logic                       push_fire,
    input logic                       pop_fire,
    input logic [$clog2(DEPTH)-1:0]   wr_ptr_q,
    input logic [$clog2(DEPTH)-1:0]   rd_ptr_q,
    input logic [$clog2(DEPTH)-1:0]   cap_ptr,
    input logic                       bypass,
    input logic [WIDTH-1:0]           ring_rdata
);

    localparam int CNT_W  = $clog2(DEPTH + 1);
    localparam int PUSH_W = CNT_W + 1;
    localparam int PTR_W  = $clog2(DEPTH);

    // A cycle in which the unit accepts anything at all.
    logic tick;
    assign tick = !stall;

    // ---- independent occupancy / push-count models -------------------------
    logic [31:0] shadow_size_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            shadow_size_q <= 32'd0;
        end else if (tick) begin
            shadow_size_q <= shadow_size_q + (push ? 32'd1 : 32'd0)
                                           - (pop  ? 32'd1 : 32'd0);
        end
    end

    logic [PUSH_W-1:0] shadow_pushes_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            shadow_pushes_q <= '0;
        end else if (tick && push) begin
            shadow_pushes_q <= shadow_pushes_q + {{(PUSH_W-1){1'b0}}, 1'b1};
        end
    end

    // ---- driver contract ---------------------------------------------------
    a_no_push_on_full: assert property (@(posedge clk) disable iff (!rst_n)
        push |-> !full_q);
    a_no_pop_on_empty: assert property (@(posedge clk) disable iff (!rst_n)
        pop |-> head_valid_q);

    // ---- occupancy accessors -----------------------------------------------
    p_size_tracks_handshake: assert property (@(posedge clk) disable iff (!rst_n)
        {{(32-CNT_W){1'b0}}, size_q} == shadow_size_q);
    p_pushes_tracks_handshake: assert property (@(posedge clk) disable iff (!rst_n)
        pushes_q == shadow_pushes_q);
    p_size_bound: assert property (@(posedge clk) disable iff (!rst_n)
        {{(32-CNT_W){1'b0}}, size_q} <= DEPTH);
    p_full_coherent: assert property (@(posedge clk) disable iff (!rst_n)
        full_q == ({{(32-CNT_W){1'b0}}, size_q} == DEPTH));
    p_head_valid_coherent: assert property (@(posedge clk) disable iff (!rst_n)
        head_valid_q == (size_q != '0));

    // ---- ring structure ----------------------------------------------------
    // Pointer census: the live span is exactly the occupancy, modulo the ring
    // (full and empty both close the ring, disambiguated by full_q above).
    p_ring_census: assert property (@(posedge clk) disable iff (!rst_n)
        (wr_ptr_q - rd_ptr_q) == size_q[PTR_W-1:0]);

    // Same-address read-during-write across prim_ram_mlab's two ports is
    // UNDEFINED (wrapper artifact 4). The read is CAPTURED into the head
    // register only on a promote — a pop at occupancy >= 2 — so that is the
    // one cycle a same-cycle push must not target the slot being read.
    p_no_captured_rdw_collision: assert property (@(posedge clk) disable iff (!rst_n)
        (push_fire && pop_fire && ({{(32-CNT_W){1'b0}}, size_q} >= 32'd2))
            |-> (cap_ptr != wr_ptr_q));

    // The read address is the slot behind the head on every cycle — a
    // committed value, never steered by the pop.
    p_cap_ptr_behind_head: assert property (@(posedge clk) disable iff (!rst_n)
        cap_ptr == (rd_ptr_q + {{(PTR_W-1){1'b0}}, 1'b1}));

    // The bypass fires exactly when the pushed entry becomes the head — the
    // occupancy net of a same-cycle pop is zero.
    p_bypass_coherent: assert property (@(posedge clk) disable iff (!rst_n)
        bypass == (push_fire && ((pop_fire ? (size_q - {{(CNT_W-1){1'b0}}, 1'b1})
                                           : size_q) == '0)));

    // ---- latency clause 1: push -> head is 1 cycle when empty --------------
    p_push_empty_visible_next_cycle: assert property (@(posedge clk) disable iff (!rst_n)
        (push && tick && (size_q == '0)) |=>
            (head_valid_q && (head_data_q == $past(push_data))));

    // ---- latency clause 2: pop -> next head is 1 cycle at occupancy >= 2 ---
    // At occupancy >= 2 the promoted entry is never the bypass (that needs the
    // net-of-pop occupancy to be zero), so it always comes off the ring's
    // asynchronous read.
    p_pop_next_head_valid: assert property (@(posedge clk) disable iff (!rst_n)
        (pop && tick && ({{(32-CNT_W){1'b0}}, size_q} >= 32'd2)) |=> head_valid_q);
    p_pop_next_head_from_ring: assert property (@(posedge clk) disable iff (!rst_n)
        (pop && tick && ({{(32-CNT_W){1'b0}}, size_q} >= 32'd2)) |=>
            (head_data_q == $past(ring_rdata)));

    // ---- negative space ----------------------------------------------------
    // A push never displaces or disturbs a head that was not popped.
    p_head_holds_without_pop: assert property (@(posedge clk) disable iff (!rst_n)
        (head_valid_q && !(pop && tick)) |=> (head_valid_q && $stable(head_data_q)));

    // An empty FIFO's head comes up if and only if a push was accepted.
    p_empty_head_only_by_push: assert property (@(posedge clk) disable iff (!rst_n)
        !head_valid_q |=> (head_valid_q == $past(push && tick)));

    // ---- freeze discipline -------------------------------------------------
    p_stall_no_fire: assert property (@(posedge clk) disable iff (!rst_n)
        stall |-> (!push_fire && !pop_fire));
    p_stall_holds_state: assert property (@(posedge clk) disable iff (!rst_n)
        stall |=> ($stable(head_valid_q) && $stable(size_q) && $stable(full_q)
                   && $stable(pushes_q) && $stable(wr_ptr_q)
                   && $stable(rd_ptr_q)));
    p_stall_holds_head_data: assert property (@(posedge clk) disable iff (!rst_n)
        (stall && head_valid_q) |=> $stable(head_data_q));

    // ---- X discipline ------------------------------------------------------
    // Vacuous under Verilator's 2-state runtime (the --x-assign 0 / unique
    // double-run is the sim-side X gate); meaningful for 4-state tools.
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({head_valid_q, full_q, size_q, pushes_q, wr_ptr_q,
                     rd_ptr_q}));
    p_head_data_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        head_valid_q |-> !$isunknown(head_data_q));

    // ---- reachability covers -----------------------------------------------
    c_full: cover property (@(posedge clk) disable iff (!rst_n) full_q);
    c_bypass_with_pop: cover property (@(posedge clk) disable iff (!rst_n)
        bypass && pop_fire);
    c_wrap: cover property (@(posedge clk) disable iff (!rst_n)
        push_fire && (wr_ptr_q == {PTR_W{1'b1}}));
    c_push_pop_at_max: cover property (@(posedge clk) disable iff (!rst_n)
        push && pop && tick
        && ({{(32-CNT_W){1'b0}}, size_q} == (DEPTH - 1)));

endmodule
