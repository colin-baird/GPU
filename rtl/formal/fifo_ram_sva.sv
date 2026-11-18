// fifo_ram_sva — bound-in checker for fifo_ram (rtl/formal: never synthesized;
// attached by fifo_ram_bind.sv, which is added only to the Verilated TB
// sources and to future SymbiYosys file lists).
//
// Every property here is derived from the show-ahead contract stated in
// fifo_ram.sv's header, never from the implementation's own expressions. The
// occupancy and push-count models below are INDEPENDENT re-derivations: they
// count the push/pop handshake at the port boundary and know nothing about the
// skid slot, the read bus, or the RAM pointers, so a shared counting bug in
// the DUT cannot be mirrored here.
//
// a_* are assertions checking the driver — the two legality preconditions the
// header declares unguarded (no push on full, no pop on empty). p_* are the
// unit's obligations. c_* are reachability covers proving the interesting
// antecedents are not vacuous (meaningful under a formal engine; Verilator
// collects them only under --coverage).
module fifo_ram_sva #(
    parameter int unsigned WIDTH = 32,
    parameter int unsigned DEPTH = 128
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

    // Internal output-path and storage state, for the structural invariants
    // the header names as the reason the latency clauses hold.
    input logic                       skid_valid_q,
    input logic [WIDTH-1:0]           skid_data_q,
    input logic                       bus_valid_q,
    input logic [$clog2(DEPTH+1)-1:0] ram_cnt_q,
    input logic [$clog2(DEPTH)-1:0]   wr_ptr_q,
    input logic [$clog2(DEPTH)-1:0]   rd_ptr_q,
    input logic                       ram_wr_fire,
    input logic                       rd_issue,
    input logic [WIDTH-1:0]           ram_rdata
);

    localparam int PUSH_W = $clog2(DEPTH + 1) + 1;

    // A cycle in which the unit accepts anything at all.
    logic tick;
    assign tick = !stall;

    // ---- independent occupancy / push-count models -------------------------
    // Counted from the handshake alone: one up per accepted push, one down per
    // accepted pop. Nothing about the internal slot structure enters here.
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

    // Physical slot census: head + skid + read bus + unread RAM rows.
    logic [31:0] slot_total;
    assign slot_total = {31'd0, head_valid_q} + {31'd0, skid_valid_q}
                      + {31'd0, bus_valid_q} + {{(32-$clog2(DEPTH+1)){1'b0}}, ram_cnt_q};

    // ---- driver contract ---------------------------------------------------
    a_no_push_on_full: assert property (@(posedge clk) disable iff (!rst_n)
        push |-> !full_q);
    a_no_pop_on_empty: assert property (@(posedge clk) disable iff (!rst_n)
        pop |-> head_valid_q);

    // ---- occupancy accessors -----------------------------------------------
    p_size_tracks_handshake: assert property (@(posedge clk) disable iff (!rst_n)
        {{(32-$clog2(DEPTH+1)){1'b0}}, size_q} == shadow_size_q);
    p_pushes_tracks_handshake: assert property (@(posedge clk) disable iff (!rst_n)
        pushes_q == shadow_pushes_q);
    p_size_bound: assert property (@(posedge clk) disable iff (!rst_n)
        {{(32-$clog2(DEPTH+1)){1'b0}}, size_q} <= DEPTH);
    p_full_coherent: assert property (@(posedge clk) disable iff (!rst_n)
        full_q == ({{(32-$clog2(DEPTH+1)){1'b0}}, size_q} == DEPTH));
    p_head_valid_coherent: assert property (@(posedge clk) disable iff (!rst_n)
        head_valid_q == (size_q != '0));

    // ---- output-path structure ---------------------------------------------
    // The path compacts toward the head, so the skid is never occupied ahead
    // of the head.
    p_skid_implies_head: assert property (@(posedge clk) disable iff (!rst_n)
        skid_valid_q |-> head_valid_q);

    // THE load-bearing invariant (fifo_ram.sv header): the RAM is never the
    // SECOND entry in the queue. This is what makes the 1-cycle
    // pop-to-next-head promise reachable at all.
    p_ram_never_second: assert property (@(posedge clk) disable iff (!rst_n)
        (ram_cnt_q != '0) |-> (skid_valid_q || bus_valid_q));

    // Every accepted entry sits in exactly one place.
    p_slot_accounting: assert property (@(posedge clk) disable iff (!rst_n)
        {{(32-$clog2(DEPTH+1)){1'b0}}, size_q} == slot_total);

    // Corollary of the properties above: the head and one of skid/bus are always
    // outside the RAM, so the RAM can never hold more than DEPTH-2 rows and
    // its pointers cannot alias.
    p_ram_cnt_bound: assert property (@(posedge clk) disable iff (!rst_n)
        {{(32-$clog2(DEPTH+1)){1'b0}}, ram_cnt_q} <= (DEPTH - 2));

    // Same-address read-during-write across prim_ram_sdp's two ports is
    // UNDEFINED (wrapper artifact 4). fifo_ram states it never creates one.
    p_no_rdw_collision: assert property (@(posedge clk) disable iff (!rst_n)
        (rd_issue && ram_wr_fire) |-> (rd_ptr_q != wr_ptr_q));
    p_no_read_of_empty_ram: assert property (@(posedge clk) disable iff (!rst_n)
        rd_issue |-> (ram_cnt_q != '0));

    // ---- latency clause 1: push -> head is 1 cycle when empty --------------
    // The bypass path, stated as the contract states it: accepted at T on an
    // empty FIFO, visible at the head during T+1 with the pushed data.
    p_push_empty_visible_next_cycle: assert property (@(posedge clk) disable iff (!rst_n)
        (push && tick && (size_q == '0)) |=>
            (head_valid_q && (head_data_q == $past(push_data))));

    // ---- latency clause 2: pop -> next head is 1 cycle at occupancy >= 2 ---
    p_pop_next_head_valid: assert property (@(posedge clk) disable iff (!rst_n)
        (pop && tick && ({{(32-$clog2(DEPTH+1)){1'b0}}, size_q} >= 32'd2)) |=> head_valid_q);

    // ...and it is the RIGHT entry, in each of the two places entry #2 can
    // legally be. p_ram_never_second is what rules out a third case.
    p_pop_next_head_from_skid: assert property (@(posedge clk) disable iff (!rst_n)
        (pop && tick && ({{(32-$clog2(DEPTH+1)){1'b0}}, size_q} >= 32'd2) && skid_valid_q) |=>
            (head_data_q == $past(skid_data_q)));
    p_pop_next_head_from_bus: assert property (@(posedge clk) disable iff (!rst_n)
        (pop && tick && ({{(32-$clog2(DEPTH+1)){1'b0}}, size_q} >= 32'd2) && !skid_valid_q) |=>
            (head_data_q == $past(ram_rdata)));

    // ---- negative space ----------------------------------------------------
    // A push never displaces or disturbs a head that was not popped.
    p_head_holds_without_pop: assert property (@(posedge clk) disable iff (!rst_n)
        (head_valid_q && !(pop && tick)) |=> (head_valid_q && $stable(head_data_q)));

    // An empty FIFO's head comes up if and only if a push was accepted — no
    // spontaneous head, and no swallowed push.
    p_empty_head_only_by_push: assert property (@(posedge clk) disable iff (!rst_n)
        !head_valid_q |=> (head_valid_q == $past(push && tick)));

    // ---- freeze discipline -------------------------------------------------
    // A frozen cycle accepts nothing, reads nothing and writes nothing.
    p_stall_no_ram_access: assert property (@(posedge clk) disable iff (!rst_n)
        stall |-> (!ram_wr_fire && !rd_issue));

    // ...and every register in the unit holds exactly.
    p_stall_holds_state: assert property (@(posedge clk) disable iff (!rst_n)
        stall |=> ($stable(head_valid_q) && $stable(size_q) && $stable(full_q)
                   && $stable(pushes_q) && $stable(skid_valid_q)
                   && $stable(bus_valid_q) && $stable(ram_cnt_q)
                   && $stable(wr_ptr_q) && $stable(rd_ptr_q)));
    p_stall_holds_head_data: assert property (@(posedge clk) disable iff (!rst_n)
        (stall && head_valid_q) |=> $stable(head_data_q));

    // ---- X discipline ------------------------------------------------------
    // Vacuous under Verilator's 2-state runtime (the --x-assign 0 / unique
    // double-run is the sim-side X gate); meaningful for 4-state tools.
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({head_valid_q, full_q, size_q, pushes_q,
                     skid_valid_q, bus_valid_q, ram_cnt_q}));
    p_head_data_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        head_valid_q |-> !$isunknown(head_data_q));

    // ---- reachability covers -----------------------------------------------
    // Without these a formal run could pass every implication vacuously.
    c_full: cover property (@(posedge clk) disable iff (!rst_n) full_q);
    c_ram_used: cover property (@(posedge clk) disable iff (!rst_n) ram_cnt_q != '0);
    c_pop_from_bus: cover property (@(posedge clk) disable iff (!rst_n)
        pop && tick && !skid_valid_q && bus_valid_q);
    // The dual-insert corner: a bus datum captured in the same cycle a push
    // bypasses the RAM behind it, both output slots free.
    c_dual_insert: cover property (@(posedge clk) disable iff (!rst_n)
        push && pop && tick && !skid_valid_q && bus_valid_q && (ram_cnt_q == '0));
    c_push_pop_at_max: cover property (@(posedge clk) disable iff (!rst_n)
        push && pop && tick
        && ({{(32-$clog2(DEPTH+1)){1'b0}}, size_q} == (DEPTH - 1)));

endmodule
