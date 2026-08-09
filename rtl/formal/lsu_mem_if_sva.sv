// lsu_mem_if_sva — bound-in checker for lsu_mem_if (rtl/formal: never
// synthesized; attached by lsu_mem_if_bind.sv, which is added only to the
// Verilated TB sources and to future SymbiYosys file lists).
//
// DIVISION OF LABOUR. Absolute cycle counts — how many cycles a completion
// takes, what the port's sustained periods are — belong to the directed suite
// (tb/lsu_mem_if/) and to the L3 lockstep's calibration probes. What lives here
// is the family of claims that are INVARIANTS of every cycle of every
// stimulus:
//
//   * `wr_req_stall` IS the write queue at capacity, and a request refused by
//     it is neither taken nor lost — the occupancy is re-derived here from the
//     handshakes alone, POPPED WHERE THE UNIT POPS IT (the head is held until
//     its last beat has been loaded into the presenter), and compared against
//     the wire;
//   * the wrapper-face command register is HELD while the wrapper stalls and,
//     for a write, for the WHOLE BURST — no preemption of a command in flight,
//     which is also what makes the Avalon hold rule satisfiable above it;
//   * the burst's beats are the head record's OWN quarters, in ascending order,
//     one per accepted beat and no beat repeated or skipped: the head-hold beat
//     source's no-loss/no-duplication property, stated over a shadow of the
//     record the arbiter chose;
//   * reload obeys READS STRICTLY OVER WRITES, QUALIFIED BY THE READ-ORDERING
//     SCREEN (§5.3.2, §5.4): a read head whose LINE matches any buffered write
//     — the registered slot included — does not win the channel that cycle, and
//     a write goes instead, which is what closes §5.4's store→load guarantee at
//     the port;
//   * the read path never overflows the structures §5.3.4's id ceiling sizes it
//     to — the by-construction legality that justifies having no backward wire
//     on the read slot at all;
//   * the response metadata head is the OLDEST completion, carrying the id the
//     bus returned paired with the address that read was ISSUED with (two
//     independent shadow queues, so a transport that paired against the live
//     command register instead diverges as soon as two reads are in flight),
//     pushed by the read's LAST BEAT, and an unpopped head is stable;
//   * the fill channel is a SINGLE-CYCLE presentation PER BEAT, exactly one per
//     bus beat, so a client that captures on the presenting cycle can never see
//     a beat twice or miss one.
//
// THERE IS NO WRITE COMPLETION. Avalon-MM posts writes and the wrapper
// synthesizes none (§5.6.1), so the transport carries no ack channel, no
// issued-write-address queue and no per-write accounting — the properties that
// used to state those are deleted rather than weakened.
//
// The checker reads no internal state: every shadow below is derived from the
// two port faces. a_* are ASSUMPTIONS on the drivers (the client contract and
// the §5.3.4 ceiling the unit's header declares by construction); p_* are the
// unit's obligations; c_* are reachability covers.
module lsu_mem_if_sva (
    input logic                          clk,
    input logic                          rst_n,

    input logic                          rd_req_valid_q,
    input logic [lsu_pkg::ADDR_W-1:0]    rd_req_addr_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]  rd_req_id_q,
    input logic                          rd_slot_staged,

    input logic                          wr_req_valid_q,
    input logic [lsu_pkg::ADDR_W-1:0]    wr_req_addr_q,
    input logic [lsu_pkg::LINE_W-1:0]    wr_req_data_q,
    input logic [lsu_pkg::LINE_BYTES-1:0] wr_req_be_q,
    input logic                          wr_req_stall,

    input logic                          rd_resp_valid_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]  rd_resp_id_q,
    input logic [lsu_pkg::ADDR_W-1:0]    rd_resp_addr_q,
    input logic                          rd_resp_pop,

    input logic                          fill_beat_valid_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]  fill_beat_id_q,
    input logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] fill_beat_idx_q,

    input logic                          req_valid_q,
    input logic                          req_write_q,
    input logic [lsu_pkg::ADDR_W-1:0]    req_addr_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]  req_id_q,
    input logic [lsu_pkg::AVL_DATA_W-1:0] req_wdata_q,
    input logic [lsu_pkg::AVL_BE_W-1:0]  req_wbe_q,
    input logic                          req_stall,
    input logic                          wr_beat_taken,

    input logic                          resp_beat_valid_q,
    input logic [lsu_pkg::MEM_ID_W-1:0]  resp_id_q,
    input logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] resp_beat_idx_q
);

    localparam int unsigned ADDR_W     = lsu_pkg::ADDR_W;
    localparam int unsigned ID_W       = lsu_pkg::MEM_ID_W;
    localparam int unsigned MAX_READS  = lsu_pkg::MAX_READ_IDS;
    localparam int unsigned WR_DEPTH   = lsu_pkg::WRITE_Q_DEPTH;
    localparam int unsigned LINE_W     = lsu_pkg::LINE_W;
    localparam int unsigned LINE_BYTES = lsu_pkg::LINE_BYTES;
    localparam int unsigned AVL_W      = lsu_pkg::AVL_DATA_W;
    localparam int unsigned AVL_BE_W   = lsu_pkg::AVL_BE_W;
    localparam int unsigned BEATS      = lsu_pkg::LINE_BEATS;
    localparam int unsigned BEAT_W     = $clog2(BEATS);
    localparam int unsigned RD_CNT_W   = $clog2(MAX_READS + 1);
    localparam int unsigned WR_CNT_W   = $clog2(WR_DEPTH + 1);
    localparam int unsigned LINE_LSB   = $clog2(LINE_BYTES);
    localparam int unsigned LADR_W     = ADDR_W - LINE_LSB;

    localparam logic [RD_CNT_W-1:0] RD_ONE = {{(RD_CNT_W-1){1'b0}}, 1'b1};
    localparam logic [WR_CNT_W-1:0] WR_ONE = {{(WR_CNT_W-1){1'b0}}, 1'b1};
    localparam logic [RD_CNT_W-1:0] RD_MAX = MAX_READS[RD_CNT_W-1:0];
    localparam logic [WR_CNT_W-1:0] WR_MAX = WR_DEPTH[WR_CNT_W-1:0];

    localparam int unsigned BEATS_M1 = BEATS - 1;
    localparam int unsigned BEATS_M2 = BEATS - 2;
    localparam logic [BEAT_W-1:0] BEAT_ONE    = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0] BEAT_LAST   = BEATS_M1[BEAT_W-1:0];
    localparam logic [BEAT_W-1:0] BEAT_PENULT = BEATS_M2[BEAT_W-1:0];

    // Array-index widths: the occupancy counters are one bit wider than an
    // index (they count to the depth INCLUSIVE), so every array select takes
    // the low bits, which the slot arithmetic keeps in range.
    localparam int unsigned RD_IDX_W = $clog2(MAX_READS);
    localparam int unsigned WR_IDX_W = $clog2(WR_DEPTH);

    // ---- handshakes ---------------------------------------------------------
    logic cmd_taken;
    logic rd_taken;
    logic req_free;
    logic wr_done;
    logic [BEAT_W-1:0] sh_wbeat_q;

    assign cmd_taken = req_valid_q && !req_stall;
    assign rd_taken  = cmd_taken && !req_write_q;
    // A write is finished with the command register only when its LAST beat has
    // been accepted — the head-hold source keeps the register busy for the
    // whole burst, which a pop-at-handoff form would not.
    assign wr_done   = wr_beat_taken && (sh_wbeat_q == BEAT_LAST);
    assign req_free  = !req_valid_q || (req_write_q ? wr_done : !req_stall);

    // ---- shadow request queues ---------------------------------------------
    // Occupancy as the queue HEADS see it: registered, so "a head is available
    // this cycle" is exactly "the shadow is non-empty this cycle" — the
    // show-ahead queues' own visibility rule.
    logic [ID_W-1:0]     sh_rdq_id_q   [MAX_READS];
    logic [ADDR_W-1:0]   sh_rdq_addr_q [MAX_READS];
    logic [ADDR_W-1:0]   sh_wrq_addr_q [WR_DEPTH];
    logic [LINE_W-1:0]   sh_wrq_data_q [WR_DEPTH];
    logic [LINE_BYTES-1:0] sh_wrq_be_q  [WR_DEPTH];
    logic [RD_CNT_W-1:0] sh_rdq_q;
    logic [WR_CNT_W-1:0] sh_wrq_q;
    logic                wr_push;
    assign wr_push = wr_req_valid_q && !wr_req_stall;

    // ---- the read-ordering screen (§5.3.2, §5.4) ----------------------------
    // Re-derived from the client face alone: the read head's line against the
    // registered write slot's line and against every line still buffered. The
    // slot counts because the cache's enqueue and the entry's appearance in the
    // queue are one event architecturally.
    logic [LADR_W-1:0] sh_rd_head_line;
    logic              sh_screen_hold;
    assign sh_rd_head_line = sh_rdq_addr_q[0][ADDR_W-1 -: LADR_W];

    always_comb begin
        sh_screen_hold = wr_req_valid_q &&
                         (wr_req_addr_q[ADDR_W-1 -: LADR_W] == sh_rd_head_line);
        for (int unsigned i = 0; i < WR_DEPTH; i++) begin
            if ((i < int'(sh_wrq_q)) &&
                (sh_wrq_addr_q[i][ADDR_W-1 -: LADR_W] == sh_rd_head_line)) begin
                sh_screen_hold = 1'b1;
            end
        end
    end

    // ---- the verdict register (the comparator bank's only consumer) --------
    // The screen's five-way any-match OR is FLOPPED, so the arbiter one cycle
    // later reads a pair rather than a comparator. Two shadow bits mirror it,
    // and the `_valid` half is the HEAD-COHERENCE rule: it clears on the pop
    // that retires the head the verdict was computed for and sets one cycle
    // after a head is present, so every new head spends exactly one cycle
    // ineligible while its own verdict is computed.
    logic rd_avail;
    logic wr_avail;
    logic sh_screen_valid_q;
    logic sh_screen_match_q;
    logic sh_rd_eligible;
    logic sh_rd_screened;
    logic rd_take;
    logic wr_take;
    assign rd_avail = (sh_rdq_q != '0);
    assign wr_avail = (sh_wrq_q != '0);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_screen_valid_q <= 1'b0;
            sh_screen_match_q <= 1'b0;
        end else begin
            sh_screen_valid_q <= rd_avail && !rd_take;
            sh_screen_match_q <= sh_screen_hold;
        end
    end

    assign sh_rd_eligible = sh_screen_valid_q && !sh_screen_match_q;
    assign sh_rd_screened = sh_screen_valid_q && sh_screen_match_q;

    assign rd_take = req_free && sh_rd_eligible;
    // A write goes only when no read head is present at all, or when the head
    // present carries a verdict that says MATCH: a head still WARMING UP keeps
    // the port idle rather than surrendering it.
    assign wr_take = req_free && wr_avail && (!rd_avail || sh_rd_screened);

    // The write queue's head leaves when its LAST beat is LOADED into the
    // presenter — one beat before that beat is accepted — which is the pop
    // point the occupancy and the screen both see.
    logic wr_pop;
    assign wr_pop = wr_beat_taken && (sh_wbeat_q == BEAT_PENULT);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_rdq_q <= '0;
            sh_wrq_q <= '0;
        end else begin
            case ({rd_req_valid_q, rd_take})
                2'b10:   sh_rdq_q <= sh_rdq_q + RD_ONE;
                2'b01:   sh_rdq_q <= sh_rdq_q - RD_ONE;
                default: sh_rdq_q <= sh_rdq_q;
            endcase
            case ({wr_push, wr_pop})
                2'b10:   sh_wrq_q <= sh_wrq_q + WR_ONE;
                2'b01:   sh_wrq_q <= sh_wrq_q - WR_ONE;
                default: sh_wrq_q <= sh_wrq_q;
            endcase
        end
    end

    logic [RD_CNT_W-1:0] sh_rdq_slot;
    logic [WR_CNT_W-1:0] sh_wrq_slot;
    assign sh_rdq_slot = rd_take ? (sh_rdq_q - RD_ONE) : sh_rdq_q;
    assign sh_wrq_slot = wr_pop  ? (sh_wrq_q - WR_ONE) : sh_wrq_q;

    always_ff @(posedge clk) begin
        if (rd_take) begin
            for (int i = 0; i < int'(MAX_READS) - 1; i++) begin
                sh_rdq_id_q[i]   <= sh_rdq_id_q[i + 1];
                sh_rdq_addr_q[i] <= sh_rdq_addr_q[i + 1];
            end
        end
        if (rd_req_valid_q && (sh_rdq_slot < RD_MAX)) begin
            sh_rdq_id_q[sh_rdq_slot[RD_IDX_W-1:0]]   <= rd_req_id_q;
            sh_rdq_addr_q[sh_rdq_slot[RD_IDX_W-1:0]] <= rd_req_addr_q;
        end
        if (wr_pop) begin
            for (int i = 0; i < int'(WR_DEPTH) - 1; i++) begin
                sh_wrq_addr_q[i] <= sh_wrq_addr_q[i + 1];
                sh_wrq_data_q[i] <= sh_wrq_data_q[i + 1];
                sh_wrq_be_q[i]   <= sh_wrq_be_q[i + 1];
            end
        end
        if (wr_push && (sh_wrq_slot < WR_MAX)) begin
            sh_wrq_addr_q[sh_wrq_slot[WR_IDX_W-1:0]] <= wr_req_addr_q;
            sh_wrq_data_q[sh_wrq_slot[WR_IDX_W-1:0]] <= wr_req_data_q;
            sh_wrq_be_q[sh_wrq_slot[WR_IDX_W-1:0]]   <= wr_req_be_q;
        end
    end

    // ---- shadow of the burst in flight -------------------------------------
    // The record the arbiter chose, captured at the take, so the beats the
    // presenter publishes can be checked against it for the whole burst — the
    // head-hold source's no-loss/no-dup claim.
    logic [LINE_W-1:0]     sh_burst_data_q;
    logic [LINE_BYTES-1:0] sh_burst_be_q;

    always_ff @(posedge clk) begin
        if (wr_take) begin
            sh_burst_data_q <= sh_wrq_data_q[0];
            sh_burst_be_q   <= sh_wrq_be_q[0];
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_wbeat_q <= '0;
        end else if (rd_take) begin
            sh_wbeat_q <= sh_wbeat_q;
        end else if (wr_take) begin
            sh_wbeat_q <= '0;
        end else if (wr_beat_taken) begin
            sh_wbeat_q <= (sh_wbeat_q == BEAT_LAST) ? '0
                                                    : (sh_wbeat_q + BEAT_ONE);
        end
    end

    // What the command register must hold on the cycle after a take: the
    // payload of the queue head the arbiter chose.
    logic              sh_exp_rd_q;
    logic              sh_exp_wr_q;
    logic [ADDR_W-1:0] sh_exp_addr_q;
    logic [ID_W-1:0]   sh_exp_id_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_exp_rd_q <= 1'b0;
            sh_exp_wr_q <= 1'b0;
        end else begin
            sh_exp_rd_q <= rd_take;
            sh_exp_wr_q <= wr_take;
        end
    end

    always_ff @(posedge clk) begin
        if (rd_take) begin
            sh_exp_addr_q <= sh_rdq_addr_q[0];
            sh_exp_id_q   <= sh_rdq_id_q[0];
        end else if (wr_take) begin
            sh_exp_addr_q <= {sh_wrq_addr_q[0][ADDR_W-1 -: LADR_W],
                              {LINE_LSB{1'b0}}};
        end
    end

    // ---- shadow issued-read-address queue (the in-order pairing, §5.6.1) ---
    // Retired by the read's LAST returning beat — the beat that completes it,
    // and the same beat that pushes its metadata.
    logic resp_line_done;
    assign resp_line_done = resp_beat_valid_q && (resp_beat_idx_q == BEAT_LAST);

    logic [ADDR_W-1:0]   sh_rd_iss_q [MAX_READS];
    logic [RD_CNT_W-1:0] sh_rd_iss_cnt_q;
    logic [RD_CNT_W-1:0] sh_rd_iss_slot;
    assign sh_rd_iss_slot = resp_line_done ? (sh_rd_iss_cnt_q - RD_ONE)
                                           : sh_rd_iss_cnt_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_rd_iss_cnt_q <= '0;
        end else begin
            case ({rd_taken, resp_line_done})
                2'b10:   sh_rd_iss_cnt_q <= sh_rd_iss_cnt_q + RD_ONE;
                2'b01:   sh_rd_iss_cnt_q <= sh_rd_iss_cnt_q - RD_ONE;
                default: sh_rd_iss_cnt_q <= sh_rd_iss_cnt_q;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (resp_line_done) begin
            for (int i = 0; i < int'(MAX_READS) - 1; i++) begin
                sh_rd_iss_q[i] <= sh_rd_iss_q[i + 1];
            end
        end
        if (rd_taken && (sh_rd_iss_slot < RD_MAX)) begin
            sh_rd_iss_q[sh_rd_iss_slot[RD_IDX_W-1:0]] <= req_addr_q;
        end
    end

    // ---- shadow completion queue (what the client face must present) -------
    logic [ID_W-1:0]     sh_meta_id_q   [MAX_READS];
    logic [ADDR_W-1:0]   sh_meta_addr_q [MAX_READS];
    logic [RD_CNT_W-1:0] sh_meta_cnt_q;
    logic [RD_CNT_W-1:0] sh_meta_slot;
    assign sh_meta_slot = rd_resp_pop ? (sh_meta_cnt_q - RD_ONE) : sh_meta_cnt_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_meta_cnt_q <= '0;
        end else begin
            case ({resp_line_done, rd_resp_pop})
                2'b10:   sh_meta_cnt_q <= sh_meta_cnt_q + RD_ONE;
                2'b01:   sh_meta_cnt_q <= sh_meta_cnt_q - RD_ONE;
                default: sh_meta_cnt_q <= sh_meta_cnt_q;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (rd_resp_pop) begin
            for (int i = 0; i < int'(MAX_READS) - 1; i++) begin
                sh_meta_id_q[i]   <= sh_meta_id_q[i + 1];
                sh_meta_addr_q[i] <= sh_meta_addr_q[i + 1];
            end
        end
        if (resp_line_done && (sh_meta_slot < RD_MAX)) begin
            sh_meta_id_q[sh_meta_slot[RD_IDX_W-1:0]]   <= resp_id_q;
            sh_meta_addr_q[sh_meta_slot[RD_IDX_W-1:0]] <= sh_rd_iss_q[0];
        end
    end

    // -----------------------------------------------------------------------
    // Assumptions on the drivers
    // -----------------------------------------------------------------------

    // Clients present whole-line addresses only.
    a_rd_line_aligned: assume property (@(posedge clk) disable iff (!rst_n)
        rd_req_valid_q |-> (rd_req_addr_q[LINE_LSB-1:0] == '0));
    a_wr_line_aligned: assume property (@(posedge clk) disable iff (!rst_n)
        wr_req_valid_q |-> (wr_req_addr_q[LINE_LSB-1:0] == '0));

    // A write refused by the stall is HELD unchanged, record and all (the
    // client contract that makes "refused, not dropped" meaningful).
    a_write_held_under_stall: assume property (@(posedge clk)
        disable iff (!rst_n)
        (wr_req_valid_q && wr_req_stall) |=>
            (wr_req_valid_q && $stable(wr_req_addr_q) &&
             $stable(wr_req_data_q) && $stable(wr_req_be_q)));

    // The `fifo_reg` pop contract, carried through to the client queue.
    a_meta_pop_legal: assume property (@(posedge clk) disable iff (!rst_n)
        rd_resp_pop |-> rd_resp_valid_q);

    // §5.3.4's id uniqueness: at most MAX_READ_IDS reads live at once, which is
    // the ceiling every read-path structure is sized to exactly.
    // The sum is widened: three RD_CNT_W-bit operands can reach 3*(2**RD_CNT_W-1),
    // and a context-determined RD_CNT_W-bit sum would wrap and satisfy the bound
    // vacuously.
    a_reads_bounded: assume property (@(posedge clk) disable iff (!rst_n)
        (int'(sh_rdq_q) + int'(sh_rd_iss_cnt_q) + int'(sh_meta_cnt_q))
            <= int'(RD_MAX));

    // The wrapper's own contract, seen from this side: beats arrive only for
    // reads this transport handed over, in ascending index order under one id.
    a_resp_owes_read: assume property (@(posedge clk) disable iff (!rst_n)
        resp_beat_valid_q |-> (sh_rd_iss_cnt_q != '0));
    a_wr_beat_owes_burst: assume property (@(posedge clk) disable iff (!rst_n)
        wr_beat_taken |-> (req_valid_q && req_write_q));

    a_no_x_inputs: assume property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({rd_req_valid_q, wr_req_valid_q, rd_resp_pop, req_stall,
                     wr_beat_taken, resp_beat_valid_q}));

    // -----------------------------------------------------------------------
    // The unit's obligations
    // -----------------------------------------------------------------------

    // ---- the two backward edges --------------------------------------------
    // The §5.3.4 peek is the slot's own claim, combinationally.
    p_slot_staged: assert property (@(posedge clk) disable iff (!rst_n)
        rd_slot_staged == rd_req_valid_q);
    // `wr_req_stall` IS the write queue's full_q — an equality, so a stall that
    // never asserts and one that asserts early are the same failure. The
    // shadow pops where the unit pops, so this also pins the POP POINT: a
    // transport that freed the slot at the handoff instead of at the last
    // beat's load would report a different occupancy on the burst's cycles.
    p_stall_is_full: assert property (@(posedge clk) disable iff (!rst_n)
        wr_req_stall == (sh_wrq_q == WR_MAX));
    // The read path has NO backward wire, so its legality is that the queue it
    // pushes into is never full: the by-construction claim, asserted.
    p_read_queue_never_full: assert property (@(posedge clk)
        disable iff (!rst_n)
        sh_rdq_q <= RD_MAX);

    // ---- the wrapper-face command register ---------------------------------
    // Held unchanged while the wrapper stalls: no preemption, no loss, and the
    // precondition of the Avalon hold rule one level up. For a WRITE the hold
    // runs the whole burst, because the register is the burst's own source.
    p_command_held: assert property (@(posedge clk) disable iff (!rst_n)
        (req_valid_q && req_stall && !(req_write_q && wr_done)) |=>
            (req_valid_q && $stable(req_write_q) && $stable(req_addr_q) &&
             $stable(req_id_q)));
    p_burst_holds_command: assert property (@(posedge clk) disable iff (!rst_n)
        (req_valid_q && req_write_q && !wr_done) |=>
            (req_valid_q && req_write_q && $stable(req_addr_q)));
    // READS STRICTLY OVER WRITES, QUALIFIED BY THE SCREEN, as the exhaustive
    // cases of a free command register.
    p_read_priority: assert property (@(posedge clk) disable iff (!rst_n)
        (req_free && sh_rd_eligible) |=> (req_valid_q && !req_write_q));
    // The screen's own clause, stated against the REGISTERED verdict: a head
    // whose verdict says MATCH does not take the channel, and the write goes
    // instead — which is both halves of §5.4's store->load guarantee at this
    // end (order, and progress).
    p_screened_read_yields: assert property (@(posedge clk)
        disable iff (!rst_n)
        (req_free && sh_rd_screened && wr_avail) |=>
            (req_valid_q && req_write_q));
    p_write_when_no_eligible_read: assert property (@(posedge clk)
        disable iff (!rst_n)
        (req_free && wr_avail && (!rd_avail || sh_rd_screened)) |=>
            (req_valid_q && req_write_q));
    // THE WARM-UP RULE, and the one clause the registered verdict adds: while a
    // head is present but its verdict is not yet in, NEITHER take may fire —
    // the read because its verdict is not its own yet, the write because a
    // queued write must not steal the port out from under a head that is about
    // to be found eligible. The port idles for exactly that cycle. Without this
    // property a transport that let the write through during the warm-up would
    // satisfy every other clause here.
    p_warmup_takes_nothing: assert property (@(posedge clk)
        disable iff (!rst_n)
        (req_free && rd_avail && !sh_screen_valid_q) |=> !req_valid_q);
    p_idle_when_empty: assert property (@(posedge clk) disable iff (!rst_n)
        (req_free && !sh_rd_eligible &&
         !(wr_avail && (!rd_avail || sh_rd_screened))) |=> !req_valid_q);
    // ...and the command the register reloaded with is the chosen queue's HEAD,
    // payload and all: a transport that reordered its own request queues would
    // still satisfy the priority rule above.
    p_read_command_payload: assert property (@(posedge clk)
        disable iff (!rst_n)
        sh_exp_rd_q |-> (req_valid_q && !req_write_q &&
                         (req_addr_q == sh_exp_addr_q) &&
                         (req_id_q == sh_exp_id_q)));
    p_write_command_payload: assert property (@(posedge clk)
        disable iff (!rst_n)
        sh_exp_wr_q |-> (req_valid_q && req_write_q &&
                         (req_addr_q == sh_exp_addr_q)));

    // ---- the head-hold beat source -----------------------------------------
    // Every beat the presenter publishes is the head record's OWN quarter at
    // the beat pointer's position, data and enables together. With the pointer
    // advancing only on an acceptance (a_wr_beat_owes_burst plus the shadow's
    // own update), that is no-loss and no-duplication stated per beat: a
    // presenter that skipped a quarter, repeated one, or crossed two records
    // fails here.
    p_write_beat_payload: assert property (@(posedge clk) disable iff (!rst_n)
        (req_valid_q && req_write_q) |->
            ((req_wdata_q ==
              sh_burst_data_q[({{(32-BEAT_W){1'b0}}, sh_wbeat_q} * AVL_W)
                              +: AVL_W]) &&
             (req_wbe_q ==
              sh_burst_be_q[({{(32-BEAT_W){1'b0}}, sh_wbeat_q} * AVL_BE_W)
                            +: AVL_BE_W])));
    // The pointer never runs past the line: BEATS beats and then the burst is
    // over, which is what makes the wrapper's fixed burstcount honest.
    p_beat_pointer_in_range: assert property (@(posedge clk)
        disable iff (!rst_n)
        sh_wbeat_q <= BEAT_LAST);

    // ---- the read-response metadata channel --------------------------------
    // The head is the oldest completion, carrying the id the bus returned and
    // the address that read was ISSUED with, pushed by the read's LAST BEAT.
    p_meta_valid: assert property (@(posedge clk) disable iff (!rst_n)
        rd_resp_valid_q == (sh_meta_cnt_q != '0));
    p_meta_head: assert property (@(posedge clk) disable iff (!rst_n)
        rd_resp_valid_q |-> ((rd_resp_id_q == sh_meta_id_q[0]) &&
                             (rd_resp_addr_q == sh_meta_addr_q[0])));
    // Show-ahead with a pop at leisure: an unpopped head does not move.
    p_meta_head_stable: assert property (@(posedge clk) disable iff (!rst_n)
        (rd_resp_valid_q && !rd_resp_pop) |=>
            (rd_resp_valid_q && $stable(rd_resp_id_q) &&
             $stable(rd_resp_addr_q)));

    // ---- the fill-beat channel ---------------------------------------------
    // A SINGLE-CYCLE presentation PER BEAT, exactly one per bus beat, carrying
    // that beat's id and index: the claim that lets the line skip the queue
    // entirely and never exist at full width here.
    p_fill_is_beat: assert property (@(posedge clk) disable iff (!rst_n)
        fill_beat_valid_q == $past(resp_beat_valid_q));
    p_fill_tags: assert property (@(posedge clk) disable iff (!rst_n)
        fill_beat_valid_q |-> ((fill_beat_id_q == $past(resp_id_q)) &&
                               (fill_beat_idx_q == $past(resp_beat_idx_q))));

    // ---- X-discipline -------------------------------------------------------
    p_ctrl_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({rd_slot_staged, wr_req_stall, rd_resp_valid_q,
                     fill_beat_valid_q, req_valid_q}));
    p_req_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        req_valid_q |-> !$isunknown({req_write_q, req_addr_q}));
    p_wbeat_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        (req_valid_q && req_write_q) |-> !$isunknown({req_wdata_q, req_wbe_q}));
    p_meta_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        rd_resp_valid_q |-> !$isunknown({rd_resp_id_q, rd_resp_addr_q}));
    p_fill_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        fill_beat_valid_q |-> !$isunknown({fill_beat_id_q, fill_beat_idx_q}));

    // -----------------------------------------------------------------------
    // Reachability covers — what the stimulus that ran actually visited
    // -----------------------------------------------------------------------
    c_write_queue_full: cover property (@(posedge clk) disable iff (!rst_n)
        wr_req_stall);
    // Genuine contention: both queues have a head and the command register is
    // free on the same cycle, which is the only cycle the priority rule means
    // anything.
    c_arbitration_contention: cover property (@(posedge clk)
        disable iff (!rst_n)
        req_free && rd_avail && wr_avail);
    // The screen actually holding a read: an overlapping write buffered ahead
    // of it, which is the only stimulus p_screened_read_yields is about.
    c_screen_holds_read: cover property (@(posedge clk) disable iff (!rst_n)
        sh_rd_screened);
    // The warm-up cycle reached with a write queued behind it — the corner
    // p_warmup_takes_nothing exists for, and the one a combinational verdict
    // would never produce.
    c_warmup_with_write_waiting: cover property (@(posedge clk)
        disable iff (!rst_n)
        req_free && rd_avail && !sh_screen_valid_q && wr_avail);
    // ...and the screen firing on the REGISTERED SLOT alone, before the entry
    // has even reached the queue: the one-cycle window the slot term exists for.
    c_screen_on_slot_only: cover property (@(posedge clk) disable iff (!rst_n)
        rd_avail && sh_screen_hold && (sh_wrq_q == '0));
    // The read path at its architectural ceiling.
    c_all_ids_outstanding: cover property (@(posedge clk) disable iff (!rst_n)
        (int'(sh_rdq_q) + int'(sh_rd_iss_cnt_q) + int'(sh_meta_cnt_q))
            == int'(RD_MAX));
    // A metadata head left standing while the data channel presents another
    // line's beat: the metadata/data split doing the thing it exists for.
    c_split_diverged: cover property (@(posedge clk) disable iff (!rst_n)
        rd_resp_valid_q && !rd_resp_pop && fill_beat_valid_q);
    // A returning beat while a write burst is playing: the two directions are
    // independent all the way through the transport.
    c_fill_during_burst: cover property (@(posedge clk) disable iff (!rst_n)
        fill_beat_valid_q && req_valid_q && req_write_q);
    // A read taken while writes were queued behind it.
    c_read_overtakes: cover property (@(posedge clk) disable iff (!rst_n)
        rd_taken && wr_avail);

endmodule
