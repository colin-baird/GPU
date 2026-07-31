// tensor_stage_sva — bound-in checker for tensor_stage (rtl/formal: never
// synthesized; attached by tensor_stage_bind.sv, which is added only to the
// Verilated TB sources and to future SymbiYosys file lists).
//
// The checker re-derives the streamer's whole SMEM-facing behavior from the
// ADMIT STREAM alone — `seq_take` plus the command it took — and compares it to
// what the unit puts on the scratchpad address port and on its start gate. It
// reads no internal state, keeps its own residency shadow, and knows nothing
// about how the unit stores a tile, so it is an independent statement of spec
// section 4.6.1 rather than a transcription of the implementation.
//
// THE LOAD-BEARING PROPERTY is p_fill_read_addr: on every cycle of a fill, the
// address on the bus is the one spec section 4.6.1's PINNED READ ORDER names —
// the weight tile's bank rows ascending, then the activation tile's, one per
// cycle, with the activation phase absent entirely on a reuse hit. Fill length,
// fill cadence and start-gate timing are all consequences of the same shadow,
// so a unit that got the order right and the length wrong (or vice versa) fails
// a different property of the same family rather than slipping between them.
//
// a_* are ASSUMPTIONS on the drivers (the interface legality the unit's header
// declares undefined and deliberately leaves unguarded); p_* are the unit's
// obligations; c_* are reachability covers, including ones that prove the
// zero-margin cases are actually reached by the stimulus that ran.
module tensor_stage_sva #(
    parameter int unsigned SLOTS       = 2,
    parameter int unsigned DIM         = 16,
    parameter int unsigned BANKS       = 32,
    parameter int unsigned ADMIT_DEPTH = 8,
    parameter int unsigned A_REUSE     = 1
) (
    input logic                                    clk,
    input logic                                    rst_n,

    input logic                                    seq_valid_q,
    input tensor_pkg::tensor_cmd_t                 seq_cmd_q,
    input logic                                    inflight_full_q,

    input logic                                    str_valid,
    input tensor_pkg::tensor_cmd_t                 str_cmd,
    input logic [$clog2(SLOTS)-1:0]                str_w_slot,
    input logic [$clog2(SLOTS)-1:0]                str_a_slot,
    input logic                                    str_uses_slot,
    input logic                                    str_ready,
    input logic                                    str_ready_next2,

    input logic                                    w_rd_en,
    input logic [$clog2(SLOTS)-1:0]                w_rd_slot,
    input logic [$clog2(DIM)-1:0]                  w_rd_row,
    input logic                                    a_rd_en,
    input logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    input logic [$clog2(DIM)-1:0]                  a_rd_row,
    input logic                                    w_rd_valid_q,
    input logic                                    a_rd_valid_q,

    input logic                                    smem_rd_en,
    input logic [tensor_pkg::SMEM_ADDR_W-1:0]      smem_rd_addr,
    input logic                                    burst_data_valid_q,

    input logic                                    smem_req,
    input logic                                    smem_owned_q,
    input logic                                    smem_port_busy_q,

    input logic                                    seq_take,
    input logic                                    smem_acquire,
    input logic                                    str_take,
    input logic                                    stall
);

    localparam int ADDR_W    = tensor_pkg::SMEM_ADDR_W;
    localparam int SLOT_W    = $clog2(SLOTS);
    localparam int ROW_BYTES = BANKS * 4;
    localparam int ROW_SH    = $clog2(ROW_BYTES);
    localparam int FETCH_PER_TILE = (DIM * DIM) / ROW_BYTES;
    localparam int FULL_LEN  = 2 * FETCH_PER_TILE;
    localparam int CNT_W     = $clog2(FULL_LEN + 1);

    localparam logic [31:0] SLOTS_W = SLOTS[31:0];

    logic tick;
    assign tick = !rst_n ? 1'b0 : !stall;

    // ---- what the admit stream says is happening ---------------------------
    logic is_tmma_arr;
    logic is_tmemld_arr;
    assign is_tmma_arr   = seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMMA;
    assign is_tmemld_arr = seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMEMLD;

    // A TMMA is admitted on the cycle its fill STARTS, so the admit pulse and
    // the arriving command are the whole fill descriptor.
    logic fill_start_now;
    assign fill_start_now = seq_take && is_tmma_arr;

    logic burst_now;
    assign burst_now = str_take && !stall && str_valid &&
                       (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD);

    // ---- the shadow fill engine --------------------------------------------
    logic              sh_active_q;
    logic [31:0]       sh_idx_q;
    logic [31:0]       sh_len_q;
    logic [ADDR_W-1:0] sh_a_base_q;
    logic [ADDR_W-1:0] sh_b_base_q;

    // The A-operand residency the reuse compare reads: updated on every fill
    // start, which is the only thing that can change it.
    logic              sh_a_res_valid_q;
    logic [ADDR_W-1:0] sh_a_res_base_q;
    logic [SLOT_W-1:0] sh_w_alloc_q;

    logic sh_reuse_now;
    assign sh_reuse_now = (A_REUSE != 0) && sh_a_res_valid_q &&
                          (sh_a_res_base_q == seq_cmd_q.a_base);

    logic [31:0] sh_len_now;
    assign sh_len_now = sh_reuse_now ? FETCH_PER_TILE[31:0] : FULL_LEN[31:0];

    // This cycle's position in a fill, and the address the pinned order puts on
    // the bus for it.
    logic        sh_run;
    logic [31:0] sh_idx;
    logic [31:0] sh_len;
    logic [ADDR_W-1:0] sh_a_base;
    logic [ADDR_W-1:0] sh_b_base;
    assign sh_run    = fill_start_now || sh_active_q;
    assign sh_idx    = fill_start_now ? 32'd0 : sh_idx_q;
    assign sh_len    = fill_start_now ? sh_len_now : sh_len_q;
    assign sh_a_base = fill_start_now ? seq_cmd_q.a_base : sh_a_base_q;
    assign sh_b_base = fill_start_now ? seq_cmd_q.b_base : sh_b_base_q;

    // UNUSEDSIGNAL waivers: the phase index is carried at 32 bits and used at
    // the address width, and the tile base's low ROW_SH bits are the
    // within-bank-row offset the alignment mask deliberately discards (the
    // operand rule makes them zero anyway).
    logic        sh_is_a;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [31:0] sh_phase_idx;
    logic [ADDR_W-1:0] sh_tile_base;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [ADDR_W-1:0] sh_addr;
    assign sh_is_a      = sh_idx >= FETCH_PER_TILE[31:0];
    assign sh_phase_idx = sh_is_a ? (sh_idx - FETCH_PER_TILE[31:0]) : sh_idx;
    assign sh_tile_base = sh_is_a ? sh_a_base : sh_b_base;
    assign sh_addr      = {sh_tile_base[ADDR_W-1:ROW_SH], {ROW_SH{1'b0}}} +
                          (sh_phase_idx[ADDR_W-1:0] << ROW_SH);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_active_q      <= 1'b0;
            sh_idx_q         <= 32'd0;
            sh_a_res_valid_q <= 1'b0;
            sh_w_alloc_q     <= '0;
        end else if (tick) begin
            if (fill_start_now) begin
                sh_active_q  <= sh_len_now != 32'd1;
                sh_idx_q     <= 32'd1;
                sh_len_q     <= sh_len_now;
                sh_a_base_q  <= seq_cmd_q.a_base;
                sh_b_base_q  <= seq_cmd_q.b_base;
                sh_w_alloc_q <= (({{(32-SLOT_W){1'b0}}, sh_w_alloc_q} + 32'd1) >=
                                 SLOTS_W)
                                ? '0 : (sh_w_alloc_q + 1'b1);
                sh_a_res_valid_q <= 1'b1;
                sh_a_res_base_q  <= seq_cmd_q.a_base;
            end else if (sh_active_q) begin
                sh_idx_q <= sh_idx_q + 32'd1;
                if ((sh_idx_q + 32'd1) >= sh_len_q) begin
                    sh_active_q <= 1'b0;
                end
            end
        end
    end

    // ---- the shadow residency countdown ------------------------------------
    // Cycles still owed on slot s's fill. The start gate must be shut for every
    // one of them and open on the cycle after the last, and the two-cycle
    // lookahead must lead it by exactly two.
    logic              sh_filling_q [SLOTS];
    logic [CNT_W-1:0]  sh_left_q [SLOTS];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int unsigned i = 0; i < SLOTS; i++) begin
                sh_filling_q[i] <= 1'b0;
                sh_left_q[i]    <= '0;
            end
        end else if (tick) begin
            for (int unsigned i = 0; i < SLOTS; i++) begin
                if (sh_filling_q[i] && sh_left_q[i] != '0) begin
                    sh_left_q[i] <= sh_left_q[i] - 1'b1;
                end
            end
            if (fill_start_now) begin
                // The slot becomes resident sh_len_now cycles after THIS one,
                // so the register — read from the next cycle on — carries one
                // less, and the fill-start cycle itself is served by the
                // combinational override below.
                sh_filling_q[sh_w_alloc_q] <= 1'b1;
                sh_left_q[sh_w_alloc_q]    <= sh_len_now[CNT_W-1:0] - 1'b1;
            end
        end
    end

    // The gate's view of the slot the admitted op is waiting on, with the
    // fill-start cycle folded in: on that cycle the countdown has not been
    // written yet, and it is precisely the cycle the reuse fill's whole
    // lookahead lives on.
    logic        sh_gate_known;
    logic [31:0] sh_gate_left;
    always_comb begin
        if (fill_start_now && (str_w_slot == sh_w_alloc_q)) begin
            sh_gate_known = 1'b1;
            sh_gate_left  = sh_len_now;
        end else begin
            sh_gate_known = sh_filling_q[str_w_slot];
            sh_gate_left  = {{(32-CNT_W){1'b0}}, sh_left_q[str_w_slot]};
        end
    end

    // ---- the read-out latency shadow ---------------------------------------
    logic sh_w_en1_q;
    logic sh_w_en2_q;
    logic sh_a_en1_q;
    logic sh_a_en2_q;
    logic sh_burst_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_w_en1_q <= 1'b0;
            sh_w_en2_q <= 1'b0;
            sh_a_en1_q <= 1'b0;
            sh_a_en2_q <= 1'b0;
            sh_burst_q <= 1'b0;
        end else if (tick) begin
            sh_w_en1_q <= w_rd_en;
            sh_w_en2_q <= sh_w_en1_q;
            sh_a_en1_q <= a_rd_en;
            sh_a_en2_q <= sh_a_en1_q;
            sh_burst_q <= burst_now;
        end
    end

    // ---- driver contract (assumptions) -------------------------------------
    a_no_take_without_view: assert property (@(posedge clk) disable iff (!rst_n)
        str_take |-> str_valid);
    // A TMEMLD may only START once ownership was granted on a PRIOR cycle
    // (spec section 5.7): its burst reads the scratchpad directly.
    a_tmemld_take_owns_port: assert property (@(posedge clk) disable iff (!rst_n)
        (str_take && str_valid &&
         (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD)) |-> smem_owned_q);
    // Spec section 4.6.1's operand rule: every TMMA operand base and every
    // TMEMLD burst base is bank-row aligned, which is what makes a fill
    // fixed-length. A violation is PANIC_TENSOR_OPERAND_ALIGN at issue, not
    // something this unit is asked to absorb.
    a_operand_alignment: assert property (@(posedge clk) disable iff (!rst_n)
        (seq_valid_q && (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMMA)) |->
            ((seq_cmd_q.a_base[ROW_SH-1:0] == '0) &&
             (seq_cmd_q.b_base[ROW_SH-1:0] == '0)));
    a_burst_alignment: assert property (@(posedge clk) disable iff (!rst_n)
        (seq_valid_q && (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMEMLD)) |->
            (seq_cmd_q.a_base[ROW_SH-1:0] == '0));

    // ---- the pinned fill read order ----------------------------------------
    p_fill_read_addr: assert property (@(posedge clk) disable iff (!rst_n)
        (sh_run && !stall) |-> (smem_rd_en && (smem_rd_addr == sh_addr)));
    // ...and nothing else ever drives the address port. A fill read and a burst
    // are the only two sources, and the burst's address is its own base.
    p_no_stray_read: assert property (@(posedge clk) disable iff (!rst_n)
        smem_rd_en |-> (sh_run || burst_now));
    p_burst_addr: assert property (@(posedge clk) disable iff (!rst_n)
        (burst_now && !sh_run) |-> (smem_rd_addr == str_cmd.a_base));
    // Every read is a WHOLE aligned bank row, which is what makes it
    // conflict-free by construction (spec section 4.6.1).
    p_read_aligned: assert property (@(posedge clk) disable iff (!rst_n)
        smem_rd_en |-> (smem_rd_addr[ROW_SH-1:0] == '0));
    // The fill and the burst are STRUCTURALLY exclusive: there is no arbiter
    // between them, so they may never both want the port.
    p_fill_burst_exclusive: assert property (@(posedge clk) disable iff (!rst_n)
        !(sh_run && burst_now));
    // No read outside a held grant (spec section 5.7's absolute-priority
    // ownership).
    p_no_read_without_grant: assert property (@(posedge clk) disable iff (!rst_n)
        smem_rd_en |-> smem_owned_q);
    // A fill occupies CONSECUTIVE cycles: once started it may not pause.
    p_fill_consecutive: assert property (@(posedge clk) disable iff (!rst_n)
        (sh_run && !stall && (sh_idx + 32'd1 < sh_len)) |=>
            (stall || sh_run));

    // ---- the start gate -----------------------------------------------------
    p_gate_shut_while_filling: assert property (@(posedge clk) disable iff (!rst_n)
        (str_valid && str_uses_slot && sh_gate_known &&
         (sh_gate_left != 32'd0)) |-> !str_ready);
    p_gate_open_when_resident: assert property (@(posedge clk) disable iff (!rst_n)
        (str_valid && str_uses_slot && sh_gate_known &&
         (sh_gate_left == 32'd0)) |-> str_ready);
    // The lookahead leads the gate by exactly two cycles — no sooner (the
    // sequencer could not honor it) and no later (the array would lose a beat).
    p_lookahead_leads_by_two: assert property (@(posedge clk) disable iff (!rst_n)
        (str_valid && str_uses_slot && sh_gate_known) |->
            (str_ready_next2 == (sh_gate_left <= 32'd2)));
    // An op that uses no slot has no start gate at all.
    p_no_slot_no_gate: assert property (@(posedge clk) disable iff (!rst_n)
        (str_valid && !str_uses_slot) |-> (str_ready && str_ready_next2));
    // The lookahead is a weakening of the gate, never a contradiction of it.
    p_lookahead_implied: assert property (@(posedge clk) disable iff (!rst_n)
        (str_valid && str_ready) |-> str_ready_next2);

    // ---- the row-21(a) ownership handshake ---------------------------------
    // The acquire wire is asserted on the staging cycle alone, only with a live
    // request, only with the committed port-busy status clear, and never on a
    // frozen cycle.
    p_acquire_shape: assert property (@(posedge clk) disable iff (!rst_n)
        smem_acquire |-> (!smem_owned_q && smem_req && !smem_port_busy_q &&
                          !stall));
    p_acquire_commits: assert property (@(posedge clk) disable iff (!rst_n)
        smem_acquire |=> smem_owned_q);
    // Ownership is never taken without staging the acquire first.
    p_grant_only_after_acquire: assert property (@(posedge clk) disable iff (!rst_n)
        (!smem_owned_q ##1 smem_owned_q) |-> $past(smem_acquire));
    // The grant is the FILL window, not the tile period: with nothing left to
    // fetch it is released rather than held.
    p_release_when_idle: assert property (@(posedge clk) disable iff (!rst_n)
        (smem_owned_q && !smem_req && !stall) |=> !smem_owned_q);
    p_hold_while_needed: assert property (@(posedge clk) disable iff (!rst_n)
        (smem_owned_q && smem_req) |=> smem_owned_q);
    // A fill in progress must keep the request asserted, or the grant it is
    // reading under could be released beneath it.
    p_request_while_filling: assert property (@(posedge clk) disable iff (!rst_n)
        sh_active_q |-> smem_req);
    // A TMMA is admitted only with the grant COMMITTED (the header's taken-when
    // rule); TMEMLD and TMEMZ are admitted without it.
    p_tmma_admit_needs_grant: assert property (@(posedge clk) disable iff (!rst_n)
        fill_start_now |-> smem_owned_q);

    // ---- the admit stream ---------------------------------------------------
    a_no_take_while_inflight_full: assert property (@(posedge clk) disable iff (!rst_n)
        seq_take |-> (seq_valid_q && !inflight_full_q));
    // An op admitted into an empty admit queue is presented the SAME cycle (the
    // head bypass), which is what gives a TMEMZ its accept+2 path.
    p_admit_is_presented: assert property (@(posedge clk) disable iff (!rst_n)
        seq_take |-> str_valid);

    // ---- read-out latency ---------------------------------------------------
    p_w_rd_latency: assert property (@(posedge clk) disable iff (!rst_n)
        w_rd_valid_q == sh_w_en2_q);
    p_a_rd_latency: assert property (@(posedge clk) disable iff (!rst_n)
        a_rd_valid_q == sh_a_en2_q);
    p_burst_data_valid: assert property (@(posedge clk) disable iff (!rst_n)
        burst_data_valid_q == sh_burst_q);

    // ---- freeze discipline ---------------------------------------------------
    p_frozen_no_pulses: assert property (@(posedge clk) disable iff (!rst_n)
        stall |-> (!seq_take && !smem_rd_en && !smem_acquire));
    p_frozen_holds_state: assert property (@(posedge clk) disable iff (!rst_n)
        stall |=> ($stable(smem_owned_q) && $stable(w_rd_valid_q) &&
                   $stable(a_rd_valid_q) && $stable(burst_data_valid_q)));

    // ---- X discipline --------------------------------------------------------
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({str_valid, smem_rd_en, smem_req, smem_owned_q, seq_take,
                     smem_acquire, w_rd_valid_q, a_rd_valid_q,
                     burst_data_valid_q}));
    p_addr_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        smem_rd_en |-> !$isunknown(smem_rd_addr));
    p_view_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        str_valid |-> !$isunknown({str_cmd, str_w_slot, str_uses_slot, str_ready,
                                   str_ready_next2}));

    // ---- reachability covers -------------------------------------------------
    c_cold_fill: cover property (@(posedge clk) disable iff (!rst_n)
        fill_start_now && !sh_reuse_now);
    c_reuse_fill: cover property (@(posedge clk) disable iff (!rst_n)
        fill_start_now && sh_reuse_now);
    c_back_to_back_fills: cover property (@(posedge clk) disable iff (!rst_n)
        fill_start_now && $past(sh_run));
    c_burst: cover property (@(posedge clk) disable iff (!rst_n) burst_now);
    // The zero-margin case the read-out bypass exists for: a weight index
    // presented on a reuse fill's own start cycle.
    c_index_on_fill_start: cover property (@(posedge clk) disable iff (!rst_n)
        fill_start_now && sh_reuse_now && w_rd_en && (w_rd_slot == sh_w_alloc_q));
    // The grant genuinely contended for, rather than always free.
    c_request_denied: cover property (@(posedge clk) disable iff (!rst_n)
        smem_req && !smem_owned_q && smem_port_busy_q);
    c_grant_released: cover property (@(posedge clk) disable iff (!rst_n)
        smem_owned_q && !smem_req);
    // A fill blocked behind a TMEMLD burst that has not happened yet.
    c_fill_blocked_by_burst: cover property (@(posedge clk) disable iff (!rst_n)
        seq_valid_q && (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMMA) &&
        str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD) && !seq_take);

    // Referenced only for the assumption above; kept named so the intent is
    // legible rather than inlined into one property.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_sva;
    assign unused_sva = is_tmemld_arr | (|{str_a_slot, a_rd_slot, a_rd_row,
                                           w_rd_row}) |
                        (|seq_cmd_q) | (ADMIT_DEPTH != 0);
    /* verilator lint_on UNUSEDSIGNAL */

endmodule
