// fifo_reg_sva — bound-in checker for fifo_reg (rtl/formal: never synthesized;
// attached by fifo_reg_bind.sv, which is added only to the Verilated TB
// sources and to future SymbiYosys file lists).
//
// fifo_reg and fifo_ram publish the IDENTICAL show-ahead contract, so the
// port-boundary properties below are the same obligations fifo_ram_sva states;
// only the structural clause differs (a compacted register file instead of the
// head/skid/bus/RAM path). The occupancy and push-count models are again
// INDEPENDENT re-derivations from the handshake alone.
//
// a_* are assertions checking the driver (no push on full, no pop on empty); p_* are
// the unit's obligations; c_* are reachability covers.
module fifo_reg_sva #(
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

    // Structure: the slot behind the head, which a pop must promote in one
    // cycle.
    input logic [WIDTH-1:0]           next_entry
);

    localparam int PUSH_W = $clog2(DEPTH + 1) + 1;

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
        {{(32-$clog2(DEPTH+1)){1'b0}}, size_q} == shadow_size_q);
    p_pushes_tracks_handshake: assert property (@(posedge clk) disable iff (!rst_n)
        pushes_q == shadow_pushes_q);
    p_size_bound: assert property (@(posedge clk) disable iff (!rst_n)
        {{(32-$clog2(DEPTH+1)){1'b0}}, size_q} <= DEPTH);
    p_full_coherent: assert property (@(posedge clk) disable iff (!rst_n)
        full_q == ({{(32-$clog2(DEPTH+1)){1'b0}}, size_q} == DEPTH));
    p_head_valid_coherent: assert property (@(posedge clk) disable iff (!rst_n)
        head_valid_q == (size_q != '0));

    // ---- latency clause 1: push -> head is 1 cycle when empty --------------
    p_push_empty_visible_next_cycle: assert property (@(posedge clk) disable iff (!rst_n)
        (push && tick && (size_q == '0)) |=>
            (head_valid_q && (head_data_q == $past(push_data))));

    // ---- latency clause 2: pop -> next head is 1 cycle at occupancy >= 2 ---
    p_pop_next_head_valid: assert property (@(posedge clk) disable iff (!rst_n)
        (pop && tick && ({{(32-$clog2(DEPTH+1)){1'b0}}, size_q} >= 32'd2)) |=> head_valid_q);

    // The array is compacted at the head end, so entry #2 always sits in the
    // slot behind the head and must arrive in exactly one cycle.
    p_pop_promotes_next_entry: assert property (@(posedge clk) disable iff (!rst_n)
        (pop && tick && ({{(32-$clog2(DEPTH+1)){1'b0}}, size_q} >= 32'd2)) |=>
            (head_data_q == $past(next_entry)));

    // ---- negative space ----------------------------------------------------
    p_head_holds_without_pop: assert property (@(posedge clk) disable iff (!rst_n)
        (head_valid_q && !(pop && tick)) |=> (head_valid_q && $stable(head_data_q)));
    p_empty_head_only_by_push: assert property (@(posedge clk) disable iff (!rst_n)
        !head_valid_q |=> (head_valid_q == $past(push && tick)));

    // ---- freeze discipline -------------------------------------------------
    p_stall_holds_state: assert property (@(posedge clk) disable iff (!rst_n)
        stall |=> ($stable(head_valid_q) && $stable(size_q) && $stable(full_q)
                   && $stable(pushes_q)));
    p_stall_holds_head_data: assert property (@(posedge clk) disable iff (!rst_n)
        (stall && head_valid_q) |=> $stable(head_data_q));
    // The register file itself must not shift or accept under a freeze.
    p_stall_holds_next_entry: assert property (@(posedge clk) disable iff (!rst_n)
        (stall && ({{(32-$clog2(DEPTH+1)){1'b0}}, size_q} >= 32'd2)) |=>
            $stable(next_entry));

    // ---- X discipline ------------------------------------------------------
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({head_valid_q, full_q, size_q, pushes_q}));
    p_head_data_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        head_valid_q |-> !$isunknown(head_data_q));

    // ---- reachability covers -----------------------------------------------
    c_full: cover property (@(posedge clk) disable iff (!rst_n) full_q);
    c_push_pop_at_max: cover property (@(posedge clk) disable iff (!rst_n)
        push && pop && tick
        && ({{(32-$clog2(DEPTH+1)){1'b0}}, size_q} == (DEPTH - 1)));
    c_drain_to_empty: cover property (@(posedge clk) disable iff (!rst_n)
        pop && tick && (size_q == {{($clog2(DEPTH+1)-1){1'b0}}, 1'b1}));

endmodule
