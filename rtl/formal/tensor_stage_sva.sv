// tensor_stage_sva — bound-in checker for tensor_stage (rtl/formal: never
// synthesized; attached by tensor_stage_bind.sv, which is added only to the
// Verilated TB sources).
//
// The checker re-derives the streamer's whole SMEM-facing behavior from the
// ADMIT STREAM alone — `seq_take` plus the command it took — and compares it to
// what the unit puts on the scratchpad address port and on its start gate. It
// reads no internal state and knows nothing about how the unit stores a tile,
// so it is an independent statement of spec section 4.6.1 rather than a
// transcription of the implementation.
//
// THE LOAD-BEARING PROPERTY is p_fill_read_addr: on every READ cycle of a fill,
// the address on the bus is the one spec section 4.6.1's PINNED READ ORDER
// names — the weight tile's bank rows ascending, then the activation tile's,
// one per cycle, every fill, both phases. Fill length, fill cadence and
// start-gate timing are all consequences of the same shadow, so a unit that got
// the order right and the length wrong (or vice versa) fails a different
// property of the same family rather than slipping between them.
//
// THE BURST SHADOW is the same idea on the move path: a TMEMLD reads BURST
// aligned bank rows on consecutive cycles from its take, and the row exists one
// cycle after the LAST of them.
//
// THE PLANE SHADOW is the same idea on the weight store: every weight row is
// rebuilt from the fill shadow and the bank-row return bus through spec section
// 2.2's row map, and the plane is compared row by row, with its movement,
// isolation, hold and commit-cycle claims stated against the same shadow.
//
// THE SHADOW CARRIES THE DECIDE/ACT SPLIT. An op is ADMITTED at cycle F and the
// fill it decided presents its FIRST read at F+1, so the shadow has a staging
// flop of its own: `sh_go_q`. The decide cycle itself must present no read at
// all, which is p_no_stray_read stated over a shadow that is low there. The
// slot is resident at F + FILL_LEN + 1, so the residency countdown is loaded
// with FILL_LEN at the end of F and the gate opens one cycle later than a fill
// with no split would have opened it.
//
// a_* are ASSUMPTIONS on the drivers (interface legality the unit leaves
// unguarded), except a_no_take_while_inflight_full, which checks the unit's
// own seq_take; p_* are the unit's obligations; c_* are reachability covers
// proving the stimulus that ran visited the corners the properties aim at.
module tensor_stage_sva #(
    parameter int unsigned SLOTS       = 2,
    parameter int unsigned DIM         = 16,
    parameter int unsigned BANKS       = 16,
    parameter int unsigned ADMIT_DEPTH = 12,
    // The unit's §4.7 freeze replica count: one per tile store plus one for
    // its control state (tensor_stage.sv's §4.7 freeze replica map).
    parameter int unsigned TS_STALL_REPL = 2 * SLOTS + 1
) (
    input logic                                    clk,
    input logic                                    rst_n,

    input logic                                    seq_valid_q,
    input tensor_pkg::tensor_cmd_t                 seq_cmd_q,
    input logic                                    inflight_full_q,

    input logic                                    str_valid,
    input tensor_pkg::tensor_cmd_t                 str_cmd,
    input logic [$clog2(SLOTS)-1:0]                str_slot,
    input logic                                    str_uses_slot,
    input logic                                    str_ready,
    input logic                                    str_ready_next3,

    input logic                                    a_rd_en,
    input logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    input logic [$clog2(DIM)-1:0]                  a_rd_row,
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
    input logic [TS_STALL_REPL-1:0]                stall,

    // The weight planes and the bank-row return bus that fills them: the plane
    // shadow below rebuilds every weight row from the bus alone.
    input logic [BANKS*32-1:0]                     smem_rd_data_q,
    input logic [SLOTS*DIM*DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_plane_q
);

    localparam int ADDR_W    = tensor_pkg::SMEM_ADDR_W;
    localparam int SLOT_W    = $clog2(SLOTS);
    localparam int ROW_BYTES = BANKS * 4;
    localparam int ROW_SH    = $clog2(ROW_BYTES);
    localparam int FETCH_PER_TILE = (DIM * DIM) / ROW_BYTES;
    // Every fill fetches both tiles, so its length is a constant.
    localparam int FILL_LEN  = 2 * FETCH_PER_TILE;
    localparam int CNT_W     = $clog2(FILL_LEN + 2);
    localparam int RD_LEAD   = tensor_pkg::TENSOR_RD_LEAD;
    // The lookahead's own bound: it asserts from the fill read index
    // FILL_LEN - RD_LEAD, clamped at 0, so in countdown terms it asserts once
    // the residency countdown is at or below min(RD_LEAD, FILL_LEN).
    localparam int LOOK_LEFT = (FILL_LEN > RD_LEAD) ? RD_LEAD : FILL_LEN;
    localparam logic [31:0] LOOK_LEFT_W = LOOK_LEFT[31:0];
    localparam logic [31:0] FILL_LEN_W = FILL_LEN[31:0];

    localparam logic [31:0] SLOTS_W = SLOTS[31:0];

    // THE FREEZE IS A REPLICA VECTOR: one `stall` copy per tile store plus one
    // for the control state (tensor_stage.sv's §4.7 freeze replica map), all
    // carrying the same registered level, on which every property is stated.
    // That the copies agree is asserted, not assumed: a driver that froze the
    // buffer and released the fill engine would leave every property holding
    // on the half it froze while the staged tiles took the wrong rows.
    logic stall_level;
    assign stall_level = stall[0];

    a_stall_uniform: assert property (@(posedge clk) disable iff (!rst_n)
        (stall == '0) || (stall == '1));

    logic tick;
    assign tick = !rst_n ? 1'b0 : !stall_level;

    // ---- what the admit stream says is happening ---------------------------
    logic is_tmma_arr;
    logic is_tmemld_arr;
    assign is_tmma_arr   = seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMMA;
    assign is_tmemld_arr = seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMEMLD;

    // A TMMA is admitted on the cycle its fill is DECIDED, so the admit pulse
    // and the arriving command are the whole fill descriptor. The reads it
    // schedules begin the cycle after.
    logic fill_decide_now;
    assign fill_decide_now = seq_take && is_tmma_arr;

    logic burst_now;
    assign burst_now = str_take && !stall_level && str_valid &&
                       (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD);

    // ---- the shadow TMEMLD burst -------------------------------------------
    // A move reads BURST aligned bank rows on consecutive cycles from the take
    // (spec section 2.2.1): beat 0 rides burst_now off the admitted head, and
    // the remaining beats walk the row base the take captured. The shadow keeps
    // its own base and beat index so the address of every beat, not just the
    // first, is a statement about the admit stream alone.
    localparam int BURST = tensor_pkg::TENSOR_TMEMLD_BURST;
    localparam logic [31:0] BURST_W = BURST[31:0];

    logic              sh_burst_run_q;
    logic [31:0]       sh_burst_idx_q;
    logic [ADDR_W-1:0] sh_burst_base_q;

    logic        sh_burst_read;
    logic        sh_burst_last;
    logic [31:0] sh_burst_idx;
    assign sh_burst_read = burst_now || sh_burst_run_q;
    assign sh_burst_idx  = burst_now ? 32'd0 : sh_burst_idx_q;
    assign sh_burst_last = sh_burst_read && ((sh_burst_idx + 32'd1) >= BURST_W);

    logic [ADDR_W-1:0] sh_burst_addr;
    assign sh_burst_addr =
        burst_now ? str_cmd.a_base
                  : (sh_burst_base_q +
                     (sh_burst_idx_q[ADDR_W-1:0] << ROW_SH));

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_burst_run_q  <= 1'b0;
            sh_burst_idx_q  <= 32'd0;
            sh_burst_base_q <= '0;
        end else if (tick) begin
            if (burst_now) begin
                sh_burst_run_q  <= BURST_W != 32'd1;
                sh_burst_idx_q  <= 32'd1;
                sh_burst_base_q <= {str_cmd.a_base[ADDR_W-1:ROW_SH],
                                    {ROW_SH{1'b0}}};
            end else if (sh_burst_run_q) begin
                sh_burst_idx_q <= sh_burst_idx_q + 32'd1;
                if ((sh_burst_idx_q + 32'd1) >= BURST_W) begin
                    sh_burst_run_q <= 1'b0;
                end
            end
        end
    end

    // ---- the shadow fill engine --------------------------------------------
    // sh_go_q is the decide/act flop: a decision made this cycle presents its
    // first read the next one. The descriptor registers are loaded on the
    // decision, so every read address below comes from flops alone — the same
    // separation the unit's split exists to create.
    logic              sh_go_q;
    logic              sh_active_q;
    logic [31:0]       sh_idx_q;
    logic [ADDR_W-1:0] sh_a_base_q;
    logic [ADDR_W-1:0] sh_b_base_q;
    logic [SLOT_W-1:0] sh_w_alloc_q;

    // This cycle's position in a fill, and the address the pinned order puts on
    // the bus for it.
    logic        sh_run;
    logic [31:0] sh_idx;
    logic [ADDR_W-1:0] sh_a_base;
    logic [ADDR_W-1:0] sh_b_base;
    assign sh_run    = sh_go_q || sh_active_q;
    assign sh_idx    = sh_go_q ? 32'd0 : sh_idx_q;
    assign sh_a_base = sh_a_base_q;
    assign sh_b_base = sh_b_base_q;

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
            sh_go_q          <= 1'b0;
            sh_active_q      <= 1'b0;
            sh_idx_q         <= 32'd0;
            sh_w_alloc_q     <= '0;
        end else if (tick) begin
            sh_go_q <= fill_decide_now;
            if (sh_go_q) begin
                sh_active_q <= FILL_LEN_W != 32'd1;
                sh_idx_q    <= 32'd1;
            end else if (sh_active_q) begin
                sh_idx_q <= sh_idx_q + 32'd1;
                if ((sh_idx_q + 32'd1) >= FILL_LEN_W) begin
                    sh_active_q <= 1'b0;
                end
            end
            if (fill_decide_now) begin
                sh_a_base_q    <= seq_cmd_q.a_base;
                sh_b_base_q    <= seq_cmd_q.b_base;
                sh_w_alloc_q   <= (({{(32-SLOT_W){1'b0}}, sh_w_alloc_q} + 32'd1) >=
                                   SLOTS_W)
                                  ? '0 : (sh_w_alloc_q + 1'b1);
            end
        end
    end

    // ---- the shadow residency countdown ------------------------------------
    // Cycles still owed before slot s is resident. A fill decided at F presents
    // its last read at F + FILL_LEN and its slot is resident from
    // F + FILL_LEN + 1, so the countdown is loaded with FILL_LEN at the end of
    // F and reaches zero exactly there. The start gate must be shut for every
    // one of those cycles and open on the first cycle it is zero, and the
    // lookahead must lead it by exactly RD_LEAD, clamped at the fill's first
    // read.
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
            if (fill_decide_now) begin
                // The slot becomes resident FILL_LEN + 1 cycles after THIS one,
                // so the register — read from the next cycle on — carries
                // FILL_LEN, and the decide cycle itself is served by the
                // combinational override below.
                sh_filling_q[sh_w_alloc_q] <= 1'b1;
                sh_left_q[sh_w_alloc_q]    <= FILL_LEN_W[CNT_W-1:0];
            end
        end
    end

    // The gate's view of the slot the admitted op is waiting on, with the
    // decide cycle folded in: on that cycle the countdown has not been written
    // yet, and the fill has not even presented its first read.
    logic        sh_gate_known;
    logic [31:0] sh_gate_left;
    always_comb begin
        if (fill_decide_now && (str_slot == sh_w_alloc_q)) begin
            sh_gate_known = 1'b1;
            sh_gate_left  = FILL_LEN_W + 32'd1;
        end else begin
            sh_gate_known = sh_filling_q[str_slot];
            sh_gate_left  = {{(32-CNT_W){1'b0}}, sh_left_q[str_slot]};
        end
    end

    // ---- the read-out latency shadow ---------------------------------------
    // Three stages: INDEX CAPTURE, SELECT, MUX. An index driven at X puts its
    // row on the port during X + RD_LEAD.
    logic [RD_LEAD-1:0] sh_a_en_q;
    // burst_data_valid_q marks the cycle the WHOLE TMEM row exists: the beats
    // before the last are in the streamer's assembly register and the last one
    // is live on the return bus, so the pulse rides one cycle behind the LAST
    // beat's read.
    logic               sh_burst_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_a_en_q  <= '0;
            sh_burst_q <= 1'b0;
        end else if (tick) begin
            sh_a_en_q  <= {sh_a_en_q[RD_LEAD-2:0], a_rd_en};
            sh_burst_q <= sh_burst_last;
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
        (sh_run && !stall_level) |-> (smem_rd_en && (smem_rd_addr == sh_addr)));
    // ...and nothing else ever drives the address port. A fill read and a burst
    // are the only two sources, and the burst's address is its own base.
    p_no_stray_read: assert property (@(posedge clk) disable iff (!rst_n)
        smem_rd_en |-> (sh_run || sh_burst_read));
    p_burst_addr: assert property (@(posedge clk) disable iff (!rst_n)
        (sh_burst_read && !sh_run) |-> (smem_rd_addr == sh_burst_addr));
    // Every read is a WHOLE aligned bank row, which is what makes it
    // conflict-free by construction (spec section 4.6.1).
    p_read_aligned: assert property (@(posedge clk) disable iff (!rst_n)
        smem_rd_en |-> (smem_rd_addr[ROW_SH-1:0] == '0));
    // The fill and the burst are STRUCTURALLY exclusive: there is no arbiter
    // between them, so they may never both want the port.
    p_fill_burst_exclusive: assert property (@(posedge clk) disable iff (!rst_n)
        !(sh_run && sh_burst_read));
    // No read outside a held grant (spec section 5.7's absolute-priority
    // ownership).
    p_no_read_without_grant: assert property (@(posedge clk) disable iff (!rst_n)
        smem_rd_en |-> smem_owned_q);
    // A fill occupies CONSECUTIVE cycles: once started it may not pause.
    p_fill_consecutive: assert property (@(posedge clk) disable iff (!rst_n)
        (sh_run && !stall_level && (sh_idx + 32'd1 < FILL_LEN_W)) |=>
            (stall_level || sh_run));

    // ---- the start gate -----------------------------------------------------
    p_gate_shut_while_filling: assert property (@(posedge clk) disable iff (!rst_n)
        (str_valid && str_uses_slot && sh_gate_known &&
         (sh_gate_left != 32'd0)) |-> !str_ready);
    p_gate_open_when_resident: assert property (@(posedge clk) disable iff (!rst_n)
        (str_valid && str_uses_slot && sh_gate_known &&
         (sh_gate_left == 32'd0)) |-> str_ready);
    // The lookahead leads the gate by exactly RD_LEAD cycles — no sooner (the
    // sequencer could not honor it) and no later (the array would lose a beat)
    // — with the clamp at the fill's first read, which is what keeps the
    // admission cone out of the sequencer's start decision.
    p_lookahead_leads_by_rd_lead: assert property (@(posedge clk) disable iff (!rst_n)
        (str_valid && str_uses_slot && sh_gate_known) |->
            (str_ready_next3 == (sh_gate_left <= LOOK_LEFT_W)));
    // An op that uses no slot has no start gate at all.
    p_no_slot_no_gate: assert property (@(posedge clk) disable iff (!rst_n)
        (str_valid && !str_uses_slot) |-> (str_ready && str_ready_next3));
    // The lookahead is a weakening of the gate, never a contradiction of it.
    p_lookahead_implied: assert property (@(posedge clk) disable iff (!rst_n)
        (str_valid && str_ready) |-> str_ready_next3);

    // ---- the row-21(a) ownership handshake ---------------------------------
    // The acquire wire is asserted on the staging cycle alone, only with a live
    // request, only with the committed port-busy status clear, and never on a
    // frozen cycle.
    p_acquire_shape: assert property (@(posedge clk) disable iff (!rst_n)
        smem_acquire |-> (!smem_owned_q && smem_req && !smem_port_busy_q &&
                          !stall_level));
    p_acquire_commits: assert property (@(posedge clk) disable iff (!rst_n)
        smem_acquire |=> smem_owned_q);
    // Ownership is never taken without staging the acquire first.
    p_grant_only_after_acquire: assert property (@(posedge clk) disable iff (!rst_n)
        (!smem_owned_q ##1 smem_owned_q) |-> $past(smem_acquire));
    // The grant is the FILL window, not the tile period: with nothing left to
    // fetch it is released rather than held.
    p_release_when_idle: assert property (@(posedge clk) disable iff (!rst_n)
        (smem_owned_q && !smem_req && !stall_level) |=> !smem_owned_q);
    p_hold_while_needed: assert property (@(posedge clk) disable iff (!rst_n)
        (smem_owned_q && smem_req) |=> smem_owned_q);
    // A fill in progress must keep the request asserted, or the grant it is
    // reading under could be released beneath it.
    p_request_while_filling: assert property (@(posedge clk) disable iff (!rst_n)
        sh_run |-> smem_req);
    // A TMMA is admitted only with the grant COMMITTED (Contract in
    // resources/rtl_units/tensor_stage.md); TMEMLD and TMEMZ are admitted
    // without it.
    p_tmma_admit_needs_grant: assert property (@(posedge clk) disable iff (!rst_n)
        fill_decide_now |-> smem_owned_q);

    // ---- the admit stream ---------------------------------------------------
    a_no_take_while_inflight_full: assert property (@(posedge clk) disable iff (!rst_n)
        seq_take |-> (seq_valid_q && !inflight_full_q));
    // An op admitted into an empty admit queue is presented the SAME cycle (the
    // head bypass), which is what gives a TMEMZ its accept+2 path.
    p_admit_is_presented: assert property (@(posedge clk) disable iff (!rst_n)
        seq_take |-> str_valid);

    // ---- read-out latency ---------------------------------------------------
    p_a_rd_latency: assert property (@(posedge clk) disable iff (!rst_n)
        a_rd_valid_q == sh_a_en_q[RD_LEAD-1]);
    p_burst_data_valid: assert property (@(posedge clk) disable iff (!rst_n)
        burst_data_valid_q == sh_burst_q);

    // ---- freeze discipline ---------------------------------------------------
    p_frozen_no_pulses: assert property (@(posedge clk) disable iff (!rst_n)
        stall_level |-> (!seq_take && !smem_rd_en && !smem_acquire));
    p_frozen_holds_state: assert property (@(posedge clk) disable iff (!rst_n)
        stall_level |=> ($stable(smem_owned_q) && $stable(a_rd_valid_q) &&
                   $stable(burst_data_valid_q)));

    // ---- the weight planes ---------------------------------------------------
    // THE PLANE SHADOW. Every weight row the unit presents is rebuilt here from
    // the fill shadow above and the bank-row return bus alone, with no view of
    // the unit's stores or crossbar. Read k of a fill returns on smem_rd_data_q
    // one tick after its address. For a weight read, chunk p of that bank row is
    // physical tile chunk c = k*CH_PER_FILL + p, and spec section 2.2 places
    // logical row r at physical chunk (r & 8) | ((r & 7) ^ T),
    // T = (base >> 8) & 7. The map is an involution on the low three bits, so
    // chunk c carries logical row (c & 8) | ((c & 7) ^ T). A shadow row is
    // written on the tick the bus is consumed and is KNOWN from then until its
    // slot's next fill decision.
    //
    // Five claims are stated against it (spec section 4.6.1, "The weight tile
    // has no read-out port", "Capacity"; section 4.7):
    //   * a known plane row equals the shadow row (content, and the exact tick it
    //     lands: a row written a cycle late still holds the old tile there);
    //   * a plane row changes only across a tick on which the shadow wrote that
    //     row of that slot (no early write, no write on a frozen cycle, no write
    //     into another slot, no write outside a fill);
    //   * no fill is decided into a slot still held, which runs from its fill's
    //     decision through S + DIM;
    //   * a slot's plane does not move from the tick its last weight row landed
    //     through the end of its hold;
    //   * the plane is whole on the tile's commit cycle S + 1 + IN_STAGE.
    //
    // The section 2.2 row map is written for DIM = 16 (a 4-bit row index and a
    // 3-bit key), the only DIM the unit elaborates.
    localparam int PROW_W      = DIM * tensor_pkg::TENSOR_ACT_W;
    localparam int CH_PER_FILL = ROW_BYTES / DIM;
    localparam int PIDX_W      = $clog2(DIM);
    localparam int IN_STAGE    = tensor_pkg::TENSOR_ARRAY_IN_STAGE;
    // The plane is read on S + COMMIT_D, S being the take.
    localparam int COMMIT_D    = 1 + IN_STAGE;
    // A fill decided at F permits a start no earlier than F + TIGHT_S.
    localparam int LEAD_IDX    = (FILL_LEN > RD_LEAD) ? (FILL_LEN - RD_LEAD) : 0;
    localparam int TIGHT_S     = 1 + LEAD_IDX + RD_LEAD;
    localparam int AGE_MAX     = TIGHT_S + COMMIT_D + 1;
    localparam int AGE_W       = $clog2(AGE_MAX + 1);
    localparam int STRM_W      = $clog2(DIM);
    localparam logic [AGE_W-1:0]  AGE_ONE   = {{(AGE_W-1){1'b0}}, 1'b1};
    localparam logic [AGE_W-1:0]  AGE_SAT   = AGE_MAX[AGE_W-1:0];
    localparam logic [AGE_W-1:0]  AGE_TIGHT = TIGHT_S[AGE_W-1:0];
    localparam int TIGHT_COMMIT_I = TIGHT_S + COMMIT_D;
    localparam logic [AGE_W-1:0]  AGE_TIGHT_COMMIT = TIGHT_COMMIT_I[AGE_W-1:0];
    localparam int STRM_LAST_I = DIM - 1;
    localparam logic [STRM_W-1:0] STRM_LAST = STRM_LAST_I[STRM_W-1:0];
    localparam logic [STRM_W-1:0] STRM_ONE  = {{(STRM_W-1){1'b0}}, 1'b1};
    localparam logic [31:0] FETCH_LAST_W = FETCH_PER_TILE - 1;

    // Logical row carried by chunk p of the weight bank row at phase index
    // `phase`, under the landing tile's key.
    function automatic logic [PIDX_W-1:0] sh_logical_row(
        input logic [31:0] phase, input int unsigned p, input logic [2:0] key);
        // UNUSEDSIGNAL waiver: the chunk index is formed at 32 bits and used at
        // the row-index width.
        /* verilator lint_off UNUSEDSIGNAL */
        logic [31:0]       c32;
        /* verilator lint_on UNUSEDSIGNAL */
        logic [PIDX_W-1:0] c;
        c32 = phase * CH_PER_FILL + p;
        c   = c32[PIDX_W-1:0];
        return {c[PIDX_W-1:3], c[2:0] ^ key};
    endfunction

    // The fill-write descriptor: what the bank row on the bus this tick is.
    logic [SLOT_W-1:0] sh_fill_slot_q;
    logic              sh_wr_valid_q;
    logic              sh_wr_is_a_q;
    logic [31:0]       sh_wr_phase_q;
    logic [2:0]        sh_wr_key_q;
    logic [SLOT_W-1:0] sh_wr_slot_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_wr_valid_q <= 1'b0;
        end else if (tick) begin
            sh_wr_valid_q <= sh_run;
        end
    end
    // no-reset: consumed only under sh_run / sh_wr_valid_q, which reset.
    always_ff @(posedge clk) begin
        if (tick && fill_decide_now) begin
            sh_fill_slot_q <= sh_w_alloc_q;
        end
        if (tick && sh_run) begin
            sh_wr_is_a_q  <= sh_is_a;
            sh_wr_phase_q <= sh_phase_idx;
            sh_wr_key_q   <= sh_tile_base[8 +: 3];
            sh_wr_slot_q  <= sh_fill_slot_q;
        end
    end

    // A weight bank row is consumed on this tick.
    logic sh_w_land;
    assign sh_w_land = tick && sh_wr_valid_q && !sh_wr_is_a_q;

    // Per-row write enables, flattened s*DIM + r.
    logic [SLOTS*DIM-1:0] sh_w_we;
    always_comb begin
        sh_w_we = '0;
        if (sh_w_land) begin
            for (int unsigned p = 0; p < CH_PER_FILL; p++) begin
                sh_w_we[{sh_wr_slot_q, sh_logical_row(sh_wr_phase_q, p,
                                                      sh_wr_key_q)}] = 1'b1;
            end
        end
    end

    logic [PROW_W-1:0] sh_w_row_q   [SLOTS][DIM];
    logic              sh_w_known_q [SLOTS][DIM];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                for (int unsigned r = 0; r < DIM; r++) begin
                    sh_w_known_q[s][r] <= 1'b0;
                end
            end
        end else begin
            if (tick && fill_decide_now) begin
                for (int unsigned r = 0; r < DIM; r++) begin
                    sh_w_known_q[sh_w_alloc_q][r] <= 1'b0;
                end
            end
            if (sh_w_land) begin
                for (int unsigned p = 0; p < CH_PER_FILL; p++) begin
                    sh_w_known_q[sh_wr_slot_q]
                                [sh_logical_row(sh_wr_phase_q, p, sh_wr_key_q)]
                        <= 1'b1;
                end
            end
        end
    end
    // no-reset: a shadow row is read only while its known bit (reset) is set,
    // and the tick that sets the bit writes the row.
    always_ff @(posedge clk) begin
        if (sh_w_land) begin
            for (int unsigned p = 0; p < CH_PER_FILL; p++) begin
                sh_w_row_q[sh_wr_slot_q]
                          [sh_logical_row(sh_wr_phase_q, p, sh_wr_key_q)]
                    <= smem_rd_data_q[p*PROW_W +: PROW_W];
            end
        end
    end

    // ---- the slot hold and the commit cycle --------------------------------
    // A slot is held from its fill's decision; its stream starts on its take S
    // and ends at S + DIM, the last held cycle. WHOLE runs from the tick after
    // its fill's last weight row landed to the end of the hold.
    logic take_slot_now;
    assign take_slot_now = tick && str_take && str_valid && str_uses_slot;

    logic [SLOTS-1:0]  sh_held_q;
    logic [SLOTS-1:0]  sh_whole_q;
    logic [SLOTS-1:0]  sh_strm_q;
    logic [STRM_W-1:0] sh_strm_cnt_q [SLOTS];
    logic [AGE_W-1:0]  sh_age_q [SLOTS];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_held_q  <= '0;
            sh_whole_q <= '0;
            sh_strm_q  <= '0;
            for (int unsigned s = 0; s < SLOTS; s++) begin
                sh_strm_cnt_q[s] <= '0;
                sh_age_q[s]      <= AGE_SAT;
            end
        end else if (tick) begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                if (sh_strm_q[s]) begin
                    if (sh_strm_cnt_q[s] == '0) begin
                        sh_strm_q[s]  <= 1'b0;
                        sh_held_q[s]  <= 1'b0;
                        sh_whole_q[s] <= 1'b0;
                    end else begin
                        sh_strm_cnt_q[s] <= sh_strm_cnt_q[s] - STRM_ONE;
                    end
                end
                if (sh_age_q[s] != AGE_SAT) begin
                    sh_age_q[s] <= sh_age_q[s] + AGE_ONE;
                end
            end
            if (fill_decide_now) begin
                sh_held_q[sh_w_alloc_q]  <= 1'b1;
                sh_whole_q[sh_w_alloc_q] <= 1'b0;
                sh_age_q[sh_w_alloc_q]   <= AGE_ONE;
            end
            if (take_slot_now) begin
                sh_strm_q[str_slot]     <= 1'b1;
                sh_strm_cnt_q[str_slot] <= STRM_LAST;
            end
            if (sh_w_land && (sh_wr_phase_q == FETCH_LAST_W)) begin
                sh_whole_q[sh_wr_slot_q] <= 1'b1;
            end
        end
    end

    // The commit cycle: the take delayed COMMIT_D ticks.
    logic [COMMIT_D-1:0] sh_cm_v_q;
    logic [SLOT_W-1:0]   sh_cm_slot_q [COMMIT_D];
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_cm_v_q <= '0;
        end else if (tick) begin
            sh_cm_v_q[0] <= take_slot_now;
            for (int unsigned i = 1; i < COMMIT_D; i++) begin
                sh_cm_v_q[i] <= sh_cm_v_q[i-1];
            end
        end
    end
    // no-reset: read only under sh_cm_v_q (reset).
    always_ff @(posedge clk) begin
        if (tick) begin
            sh_cm_slot_q[0] <= str_slot;
            for (int unsigned i = 1; i < COMMIT_D; i++) begin
                sh_cm_slot_q[i] <= sh_cm_slot_q[i-1];
            end
        end
    end
    logic              sh_commit_now;
    logic [SLOT_W-1:0] sh_commit_slot;
    assign sh_commit_now  = sh_cm_v_q[COMMIT_D-1];
    assign sh_commit_slot = sh_cm_slot_q[COMMIT_D-1];

    logic [SLOTS-1:0] sh_known_all;
    always_comb begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            sh_known_all[s] = 1'b1;
            for (int unsigned r = 0; r < DIM; r++) begin
                sh_known_all[s] = sh_known_all[s] && sh_w_known_q[s][r];
            end
        end
    end

    // Last cycle's plane, write enables and WHOLE flags, sampled on every edge.
    logic [$bits(w_plane_q)-1:0] plane_prev_q;
    logic [SLOTS*DIM-1:0]        w_we_prev_q;
    logic [SLOTS-1:0]            whole_prev_q;
    logic                        prev_ok_q;
    always_ff @(posedge clk) begin
        plane_prev_q <= w_plane_q;
        w_we_prev_q  <= sh_w_we;
        whole_prev_q <= sh_whole_q;
        prev_ok_q    <= rst_n;
    end

    // Content and the exact landing tick: a known row is the shadow's.
    // Movement: a row changes only across a tick that wrote it in the shadow.
    genvar gps;
    genvar gpr;
    generate
    for (gps = 0; gps < SLOTS; gps++) begin : g_plane_slot
        localparam int SBASE = gps * DIM * PROW_W;
        for (gpr = 0; gpr < DIM; gpr++) begin : g_plane_row
            localparam int RLO = SBASE + gpr * PROW_W;
            p_plane_row_is_fill: assert property (@(posedge clk) disable iff (!rst_n)
                sh_w_known_q[gps][gpr] |->
                    (w_plane_q[RLO +: PROW_W] == sh_w_row_q[gps][gpr]));
            p_plane_row_moves_only_on_its_write: assert property (@(posedge clk)
                disable iff (!rst_n)
                (prev_ok_q &&
                 (w_plane_q[RLO +: PROW_W] != plane_prev_q[RLO +: PROW_W])) |->
                    w_we_prev_q[gps*DIM + gpr]);
        end
        // A fill into another slot never touches this plane: the plane changes
        // only across a tick that landed a weight row of THIS slot.
        p_plane_isolated: assert property (@(posedge clk) disable iff (!rst_n)
            (prev_ok_q && (w_plane_q[SBASE +: DIM*PROW_W] !=
                           plane_prev_q[SBASE +: DIM*PROW_W])) |->
                (|w_we_prev_q[gps*DIM +: DIM]));
        // Once whole, the plane holds through the end of the hold, S + DIM:
        // the edge leaving every WHOLE cycle leaves the plane unchanged.
        p_plane_stable_while_held: assert property (@(posedge clk)
            disable iff (!rst_n)
            (prev_ok_q && whole_prev_q[gps]) |->
                (w_plane_q[SBASE +: DIM*PROW_W] ==
                 plane_prev_q[SBASE +: DIM*PROW_W]));
    end
    endgenerate

    // A frozen cycle writes no weight store.
    p_plane_frozen_holds: assert property (@(posedge clk) disable iff (!rst_n)
        stall_level |=> $stable(w_plane_q));
    // No fill is decided into a slot whose hold has not ended (spec section
    // 4.6.1, "Capacity"): its plane would move under the tile's commit or
    // stream.
    p_no_fill_into_held_slot: assert property (@(posedge clk) disable iff (!rst_n)
        fill_decide_now |-> !sh_held_q[sh_w_alloc_q]);
    // The plane is whole on the tile's commit cycle (with the content property,
    // whole AND equal to the fill's tile).
    p_plane_whole_at_commit: assert property (@(posedge clk) disable iff (!rst_n)
        sh_commit_now |-> sh_known_all[sh_commit_slot]);

    // ---- X discipline --------------------------------------------------------
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({str_valid, smem_rd_en, smem_req, smem_owned_q, seq_take,
                     smem_acquire, a_rd_valid_q,
                     burst_data_valid_q}));
    p_addr_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        smem_rd_en |-> !$isunknown(smem_rd_addr));
    p_view_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        str_valid |-> !$isunknown({str_cmd, str_slot, str_uses_slot, str_ready,
                                   str_ready_next3}));

    // ---- reachability covers -------------------------------------------------
    c_fill: cover property (@(posedge clk) disable iff (!rst_n) fill_decide_now);
    // Back-to-back fills: the next decision lands on the cycle the fill in
    // progress presents its LAST read, so the two overlap by exactly one cycle.
    c_back_to_back_fills: cover property (@(posedge clk) disable iff (!rst_n)
        fill_decide_now && sh_run);
    c_burst: cover property (@(posedge clk) disable iff (!rst_n) burst_now);
    // The grant genuinely contended for, rather than always free.
    c_request_denied: cover property (@(posedge clk) disable iff (!rst_n)
        smem_req && !smem_owned_q && smem_port_busy_q);
    c_grant_released: cover property (@(posedge clk) disable iff (!rst_n)
        smem_owned_q && !smem_req);
    // A fill blocked behind a TMEMLD burst that has not happened yet.
    c_fill_blocked_by_burst: cover property (@(posedge clk) disable iff (!rst_n)
        seq_valid_q && (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMMA) &&
        str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD) && !seq_take);

    // The plane's antecedents. A freeze on a tick that would land a weight row;
    // a take at the tightest lead the start gate allows, and the plane commit
    // that follows it; a weight row landing in one slot while another streams;
    // a plane row that moves at all.
    c_freeze_on_w_write: cover property (@(posedge clk) disable iff (!rst_n)
        stall_level && sh_wr_valid_q && !sh_wr_is_a_q);
    c_tightest_lead_take: cover property (@(posedge clk) disable iff (!rst_n)
        take_slot_now && (sh_age_q[str_slot] == AGE_TIGHT));
    c_tightest_lead_commit: cover property (@(posedge clk) disable iff (!rst_n)
        tick && sh_commit_now && (sh_age_q[sh_commit_slot] == AGE_TIGHT_COMMIT));
    c_fill_while_other_streams: cover property (@(posedge clk) disable iff (!rst_n)
        sh_w_land && ((sh_strm_q & ~(SLOTS'(1) << sh_wr_slot_q)) != '0));
    c_plane_moves: cover property (@(posedge clk) disable iff (!rst_n)
        prev_ok_q && (w_plane_q != plane_prev_q));

    // Signals, or the parts of them, that no property reads, sunk here for
    // the UNUSEDSIGNAL lint.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_sva;
    assign unused_sva = is_tmemld_arr | (|{a_rd_slot, a_rd_row}) |
                        (|seq_cmd_q) | (ADMIT_DEPTH != 0);
    /* verilator lint_on UNUSEDSIGNAL */

endmodule
