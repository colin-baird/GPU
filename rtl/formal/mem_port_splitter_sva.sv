// mem_port_splitter_sva — bound-in checker for mem_port_splitter (rtl/formal:
// never synthesized; attached by mem_port_splitter_bind.sv, which is added only
// to the Verilated unit-TB sources and to future SymbiYosys file lists).
//
// DIVISION OF LABOUR. WHICH CYCLE a beat is presented on, relative to the
// downstream return that carried it, is an equality against absolute recorded
// cycles, and the directed suite (tb/mem_port_splitter/) states it there — the
// cut-through claim, the guaranteed-accept worst case, the admission gate walked
// to its bound. What lives here is the family of claims that are INVARIANTS —
// true of EVERY cycle of every stimulus, including input spaces no directed
// scenario reaches:
//
//   * I1, ISSUE-ORDER PRESENTATION, as a data equality on every presented beat.
//     The checker carries its own reorder model — a ticket queue in upstream
//     read-acceptance order and one arrival-ordered beat queue per channel — and
//     asserts that each upstream beat is the next beat of the HEAD ticket's
//     channel. A presenter that served a nonempty FIFO instead of the head
//     ticket's, or retired a ticket a beat early, moves the wrong datum onto the
//     wire and fails here.
//   * I2, per-channel subsequence order, as the pair "the skid holds exactly
//     what upstream handed it for that channel" and "what leaves the channel is
//     that record, unchanged": order is then preserved because a 1-deep slot
//     cannot reorder, and the checker's own occupancy model says so from the
//     port faces alone. A write burst's beats reach a channel contiguously.
//   * ROUTING AND CONSERVATION: every downstream command carries an address
//     whose channel field names the channel it went out on, and every accepted
//     upstream command occupies exactly one channel slot until exactly one
//     downstream acceptance retires it — no loss, no duplication.
//   * THE §5.6.1 AVALON FACES: read and write never concurrent, a read's
//     byte-enables all ones, every downstream command output held unchanged
//     across a cycle its `ch_waitrequest` refused, and — the one backward wire
//     the SM sees — `up_waitrequest` as an EXACT equality against the checker's
//     own shadow of the INPUT SKID: the one-entry slot behind the unit's
//     REGISTERED stop, occupied exactly when a beat taken at the face was
//     refused by the admission rule (target-slot room, the write-admission
//     gate) evaluated on the beat at hand, and emptied when that beat is
//     admitted. A spurious stall and a missing stall both fail, and so does
//     a stop that arrives on the wrong cycle.
//   * THE WRITE COUNTER at the seam (§6.8): incremented at upstream ADMISSION —
//     the burst's first accepted beat — decremented by the per-channel
//     completion pulses, never above `MAX_OUTSTANDING_WR` (which is the gate's
//     obligation, not an arithmetic fact), never below zero, and gating ONLY a
//     new burst's beat 0: an Avalon burst cannot be abandoned, so the gate must
//     never refuse a beat of a burst already streaming.
//   * `idle` EXACTNESS (I4), asserted every cycle, so a glitch high fails —
//     `idle` is the checker's whole outstanding set being empty — plus the
//     no-gap half the drain fold rests on: a cycle with an upstream acceptance
//     is followed by a cycle with `idle` low.
//
// The checker reads NO internal state, though its input-skid and admission
// shadows are a transcription of the unit's own admission rule (an error
// both share is caught only by the face-only properties and the directed
// cycle claims, not by the exactness property). Its shadows — input-skid and channel-slot
// occupancy and payload, the ticket queue, the per-channel beat queues, the
// write counter, the face and admission burst positions — are derived from the
// two port faces alone, so this is an independent statement of the contract
// rather than a transcription of the implementation.
//
// a_* are ASSUMPTIONS on the drivers: the by-construction legalities the unit's
// header declares and deliberately leaves unguarded. p_* are the unit's
// obligations. c_* are reachability covers, including ones that prove the
// bound, the refused skid and the multi-line beat queue were actually reached
// (meaningful under a formal engine; Verilator collects them only under
// --coverage).
module mem_port_splitter_sva #(
    parameter int unsigned NUM_CHANNELS = 4,
    parameter int unsigned CH_SEL_LSB = 29,
    parameter int unsigned TICKET_DEPTH = lsu_pkg::MAX_READ_IDS,
    parameter int unsigned RESP_FIFO_LINES = lsu_pkg::MAX_READ_IDS,
    parameter int unsigned MAX_OUTSTANDING_WR = 16
) (
    input logic                                                clk,
    input logic                                                rst_n,

    // Upstream Avalon-MM slave face
    input logic                                                up_read,
    input logic                                                up_write,
    input logic [lsu_pkg::ADDR_W-1:0]                          up_address,
    input logic [lsu_pkg::BURSTCOUNT_W-1:0]                    up_burstcount,
    input logic [lsu_pkg::AVL_DATA_W-1:0]                      up_writedata,
    input logic [lsu_pkg::AVL_BE_W-1:0]                        up_byteenable,
    input logic                                                up_waitrequest,
    input logic                                                up_readdatavalid,
    input logic [lsu_pkg::AVL_DATA_W-1:0]                      up_readdata,

    // Downstream Avalon-MM master planes
    input logic [NUM_CHANNELS-1:0]                             ch_read,
    input logic [NUM_CHANNELS-1:0]                             ch_write,
    input logic [NUM_CHANNELS-1:0][lsu_pkg::ADDR_W-1:0]        ch_address,
    input logic [NUM_CHANNELS-1:0][lsu_pkg::BURSTCOUNT_W-1:0]  ch_burstcount,
    input logic [NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0]    ch_writedata,
    input logic [NUM_CHANNELS-1:0][lsu_pkg::AVL_BE_W-1:0]      ch_byteenable,
    input logic [NUM_CHANNELS-1:0]                             ch_waitrequest,
    input logic [NUM_CHANNELS-1:0]                             ch_readdatavalid,
    input logic [NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0]    ch_readdata,
    input logic [NUM_CHANNELS-1:0]                             ch_wr_complete,

    input logic                                                idle
);

    localparam int unsigned ADDR_W   = lsu_pkg::ADDR_W;
    localparam int unsigned DATA_W   = lsu_pkg::AVL_DATA_W;
    localparam int unsigned BE_W     = lsu_pkg::AVL_BE_W;
    localparam int unsigned BC_W     = lsu_pkg::BURSTCOUNT_W;
    localparam int unsigned BEATS    = lsu_pkg::LINE_BEATS;
    localparam int unsigned SEL_BITS = $clog2(NUM_CHANNELS);
    localparam int unsigned CH_W     = (NUM_CHANNELS > 1) ? SEL_BITS : 1;
    localparam int unsigned BF_DEPTH = RESP_FIFO_LINES * BEATS;

    localparam int BEATS_I   = int'(BEATS);
    localparam int LAST_I    = int'(BEATS) - 1;
    localparam int WR_MAX_I  = int'(MAX_OUTSTANDING_WR);
    localparam int TK_MAX_I  = int'(TICKET_DEPTH);
    localparam int BF_MAX_I  = int'(BF_DEPTH);
    // The two ring moduli, in the shadows' own 32-bit width.
    localparam logic [31:0] TK_MOD = TICKET_DEPTH[31:0];
    localparam logic [31:0] BF_MOD = BF_DEPTH[31:0];

    // =====================================================================
    // Port-face derivations
    // =====================================================================
    logic up_cmd;
    logic up_accept;
    assign up_cmd    = up_read || up_write;
    // Face acceptance: the beat the master counts as taken. The unit's
    // obligation is that this beat is then in a channel slot or in the input
    // skid from the next cycle on.
    assign up_accept = up_cmd && !up_waitrequest;

    // =====================================================================
    // Shadow of the input skid — the one-entry slot behind the REGISTERED
    // stop. Loaded on a face acceptance the admission rule refused, emptied
    // when its beat is admitted; its occupancy IS the expected stop.
    // =====================================================================
    logic              sh_in_occ_q;
    logic              sh_in_wr_q;
    logic [ADDR_W-1:0] sh_in_addr_q;
    logic [BC_W-1:0]   sh_in_bc_q;
    logic [DATA_W-1:0] sh_in_data_q;
    logic [BE_W-1:0]   sh_in_be_q;

    // The beat at hand: the parked beat while there is one, else the live
    // face — the strict order the contract states.
    logic              sh_bh_valid;
    logic              sh_bh_wr;
    logic [ADDR_W-1:0] sh_bh_addr;
    logic [BC_W-1:0]   sh_bh_bc;
    logic [DATA_W-1:0] sh_bh_data;
    logic [BE_W-1:0]   sh_bh_be;
    assign sh_bh_valid = sh_in_occ_q || up_cmd;
    assign sh_bh_wr    = sh_in_occ_q ? sh_in_wr_q   : up_write;
    assign sh_bh_addr  = sh_in_occ_q ? sh_in_addr_q : up_address;
    assign sh_bh_bc    = sh_in_occ_q ? sh_in_bc_q   : up_burstcount;
    assign sh_bh_data  = sh_in_occ_q ? sh_in_data_q : up_writedata;
    assign sh_bh_be    = sh_in_occ_q ? sh_in_be_q   : up_byteenable;

    // The channel the beat at hand names. The degenerate single-channel build
    // has no select field at all, so the decode is a constant there — the
    // same shape the unit's own elaboration takes.
    logic [CH_W-1:0] sh_bh_ch;
    generate
    if (NUM_CHANNELS > 1) begin : g_sva_decode
        assign sh_bh_ch = sh_bh_addr[CH_SEL_LSB +: CH_W];
    end else begin : g_sva_decode_single
        assign sh_bh_ch = '0;
    end
    endgenerate

    logic [NUM_CHANNELS-1:0] sh_bh_ch_oh;
    always_comb begin
        for (int unsigned i = 0; i < NUM_CHANNELS; i++) begin
            sh_bh_ch_oh[i] = (int'(sh_bh_ch) == int'(i));
        end
    end

    // =====================================================================
    // Shadow of the channel slots: one 1-deep slot per channel, loaded when
    // the beat at hand is admitted for that channel and unloaded on a
    // downstream acceptance. Occupancy is counted from the two faces'
    // handshakes and the checker's own admission rule; nothing about the
    // unit's own registers enters here.
    // =====================================================================
    logic [NUM_CHANNELS-1:0]               sh_occ_q;
    logic [NUM_CHANNELS-1:0]               sh_wr_q;
    logic [NUM_CHANNELS-1:0][ADDR_W-1:0]   sh_addr_q;
    logic [NUM_CHANNELS-1:0][BC_W-1:0]     sh_bc_q;
    logic [NUM_CHANNELS-1:0][DATA_W-1:0]   sh_data_q;
    logic [NUM_CHANNELS-1:0][BE_W-1:0]     sh_be_q;

    // A downstream acceptance, as the checker models it: the slot holds a
    // command and the channel did not refuse it this cycle.
    logic [NUM_CHANNELS-1:0] sh_dn_accept;
    always_comb begin
        for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
            sh_dn_accept[c] = sh_occ_q[c] && !ch_waitrequest[c];
        end
    end

    // The admission rule, evaluated on the beat at hand over the checker's
    // own shadows: room in the target slot (empty, or unloading this cycle)
    // and the write-admission gate on a new burst's beat 0. The two burst
    // positions and the counter it reads are kept below.
    logic [31:0] sh_adm_beat_q;
    logic [31:0] sh_wr_cnt_q;
    logic sh_room;
    logic sh_wr_hold;
    logic sh_admit;
    logic sh_rd_admit;
    logic sh_in_load;
    always_comb begin
        sh_room = 1'b0;
        for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
            if (sh_bh_ch_oh[c] && (!sh_occ_q[c] || sh_dn_accept[c])) sh_room = 1'b1;
        end
        sh_wr_hold = sh_bh_wr && (sh_adm_beat_q == 32'd0)
                     && (int'(sh_wr_cnt_q) == WR_MAX_I);
    end
    assign sh_admit    = sh_bh_valid && sh_room && !sh_wr_hold;
    assign sh_rd_admit = sh_admit && !sh_bh_wr;
    // A beat taken at the face but not admitted parks in the input skid.
    assign sh_in_load  = up_accept && !sh_admit;

    logic [NUM_CHANNELS-1:0] sh_load;
    always_comb begin
        for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
            sh_load[c] = sh_admit && sh_bh_ch_oh[c];
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_in_occ_q <= 1'b0;
            sh_in_wr_q  <= 1'b0;
        end else if (sh_in_load) begin
            sh_in_occ_q <= 1'b1;
            sh_in_wr_q  <= up_write;
        end else if (sh_admit) begin
            sh_in_occ_q <= 1'b0;
        end
    end

    always_ff @(posedge clk) begin
        if (sh_in_load) begin
            sh_in_addr_q <= up_address;
            sh_in_bc_q   <= up_burstcount;
            sh_in_data_q <= up_writedata;
            sh_in_be_q   <= up_byteenable;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_occ_q <= '0;
            sh_wr_q  <= '0;
        end else begin
            for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
                if (sh_load[c]) begin
                    sh_occ_q[c] <= 1'b1;
                    sh_wr_q[c]  <= sh_bh_wr;
                end else if (sh_dn_accept[c]) begin
                    sh_occ_q[c] <= 1'b0;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
            if (sh_load[c]) begin
                sh_addr_q[c] <= sh_bh_addr;
                sh_bc_q[c]   <= sh_bh_bc;
                sh_data_q[c] <= sh_bh_data;
                sh_be_q[c]   <= sh_bh_be;
            end
        end
    end

    // Two burst positions. The FACE position is the master's view, from the
    // face acceptances alone — the assumptions on the master are stated
    // against it. The ADMISSION position advances when a write beat is
    // admitted into a channel slot — the gate and the counter are stated
    // against it, because a beat 0 taken during the stop's lag waits in the
    // input skid uncounted until it is admitted. Beat 0 of a burst is a NEW
    // burst, every other beat belongs to one already streaming.
    logic [31:0] sh_up_beat_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_up_beat_q <= 32'd0;
        end else if (up_accept && up_write) begin
            sh_up_beat_q <= (int'(sh_up_beat_q) == LAST_I) ? 32'd0
                                                           : sh_up_beat_q + 32'd1;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_adm_beat_q <= 32'd0;
        end else if (sh_admit && sh_bh_wr) begin
            sh_adm_beat_q <= (int'(sh_adm_beat_q) == LAST_I) ? 32'd0
                                                             : sh_adm_beat_q + 32'd1;
        end
    end

    // The address a burst in flight must keep presenting (an assumption below,
    // and the reason a burst names one channel for its whole length).
    logic [ADDR_W-1:0] sh_burst_addr_q;
    always_ff @(posedge clk) begin
        if (up_accept && up_write && (sh_up_beat_q == 32'd0)) begin
            sh_burst_addr_q <= up_address;
        end
    end

    // The downstream burst position per channel, for the contiguity claim.
    logic [31:0]       sh_dn_beat_q [NUM_CHANNELS];
    logic [ADDR_W-1:0] sh_dn_addr_q [NUM_CHANNELS];
    always_ff @(posedge clk) begin
        for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
            if (!rst_n) begin
                sh_dn_beat_q[c] <= 32'd0;
            end else if (sh_dn_accept[c] && sh_wr_q[c]) begin
                if (sh_dn_beat_q[c] == 32'd0) sh_dn_addr_q[c] <= sh_addr_q[c];
                sh_dn_beat_q[c] <= (int'(sh_dn_beat_q[c]) == LAST_I)
                                       ? 32'd0 : sh_dn_beat_q[c] + 32'd1;
            end
        end
    end

    // =====================================================================
    // Shadow of the response path: the reorder model.
    //
    // The ticket queue records the CHANNEL of every admitted upstream read, in
    // admission order — which is face-acceptance order, the input skid being
    // strictly ordered ahead of the live face, and that order IS the issue
    // order the SM's attribution rests on. Each channel's beat queue records its returns in arrival order,
    // which per channel is issue order restricted to that channel. The beat the
    // splitter owes upstream next is therefore the head of the HEAD TICKET's
    // channel queue, and nothing else.
    // =====================================================================
    logic [CH_W-1:0] sh_tk [TICKET_DEPTH];
    logic [31:0]     sh_tk_head_q;
    logic [31:0]     sh_tk_cnt_q;
    logic [31:0]     sh_beat_idx_q;

    logic [DATA_W-1:0] sh_bq [NUM_CHANNELS][BF_DEPTH];
    logic [31:0]       sh_bq_head_q [NUM_CHANNELS];
    logic [31:0]       sh_bq_cnt_q  [NUM_CHANNELS];

    // The head ticket's channel. Parked at zero while the queue is empty, so
    // every index below is defined in both X-assign modes.
    logic [CH_W-1:0] sh_head_ch;
    always_comb begin
        sh_head_ch = '0;
        if (sh_tk_cnt_q != 32'd0) sh_head_ch = sh_tk[sh_tk_head_q];
    end

    // What the splitter owes upstream, and the datum that presentation must
    // carry. Both are read-only views of the model above.
    logic              sh_pres_owed;
    logic [DATA_W-1:0] sh_pres_data;
    always_comb begin
        sh_pres_owed = 1'b0;
        sh_pres_data = '0;
        if ((sh_tk_cnt_q != 32'd0) && (sh_bq_cnt_q[sh_head_ch] != 32'd0)) begin
            sh_pres_owed = 1'b1;
            sh_pres_data = sh_bq[sh_head_ch][sh_bq_head_q[sh_head_ch]];
        end
    end

    // A presentation retires one beat of the head ticket's channel, and the
    // ticket itself on the line's last beat.
    logic sh_tk_pop;
    assign sh_tk_pop = up_readdatavalid && (int'(sh_beat_idx_q) == LAST_I);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_tk_head_q  <= 32'd0;
            sh_tk_cnt_q   <= 32'd0;
            sh_beat_idx_q <= 32'd0;
        end else begin
            if (sh_rd_admit) begin
                sh_tk[(sh_tk_head_q + sh_tk_cnt_q) % TK_MOD] <= sh_bh_ch;
            end
            sh_tk_cnt_q <= sh_tk_cnt_q + (sh_rd_admit ? 32'd1 : 32'd0)
                                       - (sh_tk_pop ? 32'd1 : 32'd0);
            if (sh_tk_pop) begin
                sh_tk_head_q <= (sh_tk_head_q + 32'd1) % TK_MOD;
            end
            if (up_readdatavalid) begin
                sh_beat_idx_q <= (int'(sh_beat_idx_q) == LAST_I)
                                     ? 32'd0 : sh_beat_idx_q + 32'd1;
            end
        end
    end

    logic [NUM_CHANNELS-1:0] sh_bq_pop;
    always_comb begin
        for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
            sh_bq_pop[c] = up_readdatavalid && sh_pres_owed
                           && (int'(sh_head_ch) == int'(c));
        end
    end

    always_ff @(posedge clk) begin
        for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
            if (!rst_n) begin
                sh_bq_head_q[c] <= 32'd0;
                sh_bq_cnt_q[c]  <= 32'd0;
            end else begin
                if (ch_readdatavalid[c]) begin
                    sh_bq[c][(sh_bq_head_q[c] + sh_bq_cnt_q[c]) % BF_MOD]
                        <= ch_readdata[c];
                end
                sh_bq_cnt_q[c] <= sh_bq_cnt_q[c]
                                  + (ch_readdatavalid[c] ? 32'd1 : 32'd0)
                                  - (sh_bq_pop[c] ? 32'd1 : 32'd0);
                if (sh_bq_pop[c]) begin
                    sh_bq_head_q[c] <= (sh_bq_head_q[c] + 32'd1) % BF_MOD;
                end
            end
        end
    end

    // =====================================================================
    // Shadow of the outstanding-posted-write counter (§6.8: ADMISSION counting)
    // =====================================================================
    logic sh_wr_admit;
    assign sh_wr_admit = sh_admit && sh_bh_wr && (sh_adm_beat_q == 32'd0);

    logic [31:0] sh_wr_dec;
    always_comb begin
        sh_wr_dec = 32'd0;
        for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
            if (ch_wr_complete[c]) sh_wr_dec = sh_wr_dec + 32'd1;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sh_wr_cnt_q <= 32'd0;
        end else begin
            sh_wr_cnt_q <= sh_wr_cnt_q - sh_wr_dec
                           + (sh_wr_admit ? 32'd1 : 32'd0);
        end
    end

    // Per-channel launched-but-uncompleted bursts, so a completion pulse that
    // answers nothing is caught as the interface violation it would be.
    logic [31:0] sh_ch_wr_live_q [NUM_CHANNELS];
    always_ff @(posedge clk) begin
        for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
            if (!rst_n) begin
                sh_ch_wr_live_q[c] <= 32'd0;
            end else begin
                sh_ch_wr_live_q[c] <= sh_ch_wr_live_q[c]
                    + ((sh_dn_accept[c] && sh_wr_q[c]
                        && (int'(sh_dn_beat_q[c]) == LAST_I)) ? 32'd1 : 32'd0)
                    - (ch_wr_complete[c] ? 32'd1 : 32'd0);
            end
        end
    end

    // Per-channel outstanding reads and return position, for the return
    // legality assumptions.
    logic [31:0] sh_ch_rd_live_q [NUM_CHANNELS];
    logic [31:0] sh_ch_rbeat_q   [NUM_CHANNELS];
    always_ff @(posedge clk) begin
        for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
            if (!rst_n) begin
                sh_ch_rd_live_q[c] <= 32'd0;
                sh_ch_rbeat_q[c]   <= 32'd0;
            end else begin
                sh_ch_rd_live_q[c] <= sh_ch_rd_live_q[c]
                    + ((sh_dn_accept[c] && !sh_wr_q[c]) ? 32'd1 : 32'd0)
                    - ((ch_readdatavalid[c]
                        && (int'(sh_ch_rbeat_q[c]) == LAST_I)) ? 32'd1 : 32'd0);
                if (ch_readdatavalid[c]) begin
                    sh_ch_rbeat_q[c] <= (int'(sh_ch_rbeat_q[c]) == LAST_I)
                                            ? 32'd0 : sh_ch_rbeat_q[c] + 32'd1;
                end
            end
        end
    end

    // =====================================================================
    // Expected backward wire and expected idle
    // =====================================================================
    // The stop is a flop: exactly "the input skid holds a beat".
    logic sh_exp_waitrequest;
    assign sh_exp_waitrequest = sh_in_occ_q;

    // Everything the module holds that the SM cannot see: a beat parked in
    // the input skid, a staged command, a read admitted but not yet fully
    // presented, an admitted write not yet completed, a burst mid-admission.
    logic sh_idle;
    assign sh_idle = !sh_in_occ_q && (sh_occ_q == '0) && (sh_tk_cnt_q == 32'd0)
                     && (sh_wr_cnt_q == 32'd0) && (sh_adm_beat_q == 32'd0);

    // =====================================================================
    // Per-channel obligation flags. A for-loop over the channels reduces each
    // per-channel claim to one violation wire, which is what keeps every
    // property below a single assertion at any NUM_CHANNELS.
    // =====================================================================

    // Previous cycle's command face, for the Avalon hold rule.
    logic [NUM_CHANNELS-1:0]                            pv_refused_q;
    logic [NUM_CHANNELS-1:0]                            pv_read_q;
    logic [NUM_CHANNELS-1:0]                            pv_write_q;
    logic [NUM_CHANNELS-1:0][ADDR_W-1:0]                pv_addr_q;
    logic [NUM_CHANNELS-1:0][BC_W-1:0]                  pv_bc_q;
    logic [NUM_CHANNELS-1:0][DATA_W-1:0]                pv_data_q;
    logic [NUM_CHANNELS-1:0][BE_W-1:0]                  pv_be_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pv_refused_q <= '0;
        end else begin
            for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
                pv_refused_q[c] <= (ch_read[c] || ch_write[c])
                                   && ch_waitrequest[c];
            end
        end
        pv_read_q  <= ch_read;
        pv_write_q <= ch_write;
        pv_addr_q  <= ch_address;
        pv_bc_q    <= ch_burstcount;
        pv_data_q  <= ch_writedata;
        pv_be_q    <= ch_byteenable;
    end

    logic v_occ;          // the slot the checker models is the slot the unit drives
    logic v_route;        // a command left on a channel its address does not name
    logic v_staged;       // a command's fields are not the ones upstream handed over
    logic v_rw;           // read and write concurrent on one channel
    logic v_read_be;      // a read carrying anything but all-ones enables
    logic v_hold;         // a refused command beat changed
    logic v_burst;        // something interleaved into a burst on its channel
    logic v_bq_over;      // a beat queue past its documented ceiling
    logic v_rd_unbidden;  // a return with no outstanding read on that channel
    logic v_wc_unbidden;  // a completion pulse answering no launched burst
    logic v_bq_left;      // beats stranded in a queue while the unit claims idle

    always_comb begin
        v_occ         = 1'b0;
        v_route       = 1'b0;
        v_staged      = 1'b0;
        v_rw          = 1'b0;
        v_read_be     = 1'b0;
        v_hold        = 1'b0;
        v_burst       = 1'b0;
        v_bq_over     = 1'b0;
        v_rd_unbidden = 1'b0;
        v_wc_unbidden = 1'b0;
        v_bq_left     = 1'b0;
        for (int unsigned c = 0; c < NUM_CHANNELS; c++) begin
            if ((ch_read[c] || ch_write[c]) != sh_occ_q[c]) v_occ = 1'b1;
            if (ch_read[c] && ch_write[c]) v_rw = 1'b1;
            if (ch_read[c] || ch_write[c]) begin
                if (NUM_CHANNELS > 1) begin
                    if (int'(ch_address[c][CH_SEL_LSB +: CH_W]) != int'(c)) begin
                        v_route = 1'b1;
                    end
                end
                if ((ch_address[c] != sh_addr_q[c])
                    || (ch_burstcount[c] != sh_bc_q[c])
                    || (ch_write[c] != sh_wr_q[c])) begin
                    v_staged = 1'b1;
                end
            end
            if (ch_write[c]) begin
                if ((ch_writedata[c] != sh_data_q[c])
                    || (ch_byteenable[c] != sh_be_q[c])) v_staged = 1'b1;
            end
            if (ch_read[c] && (ch_byteenable[c] != '1)) v_read_be = 1'b1;
            if (pv_refused_q[c]) begin
                if ((ch_read[c] != pv_read_q[c]) || (ch_write[c] != pv_write_q[c])
                    || (ch_address[c] != pv_addr_q[c])
                    || (ch_burstcount[c] != pv_bc_q[c])
                    || (ch_writedata[c] != pv_data_q[c])
                    || (ch_byteenable[c] != pv_be_q[c])) v_hold = 1'b1;
            end
            if (sh_dn_beat_q[c] != 32'd0) begin
                if (ch_read[c]) v_burst = 1'b1;
                if (ch_write[c] && (ch_address[c] != sh_dn_addr_q[c])) begin
                    v_burst = 1'b1;
                end
            end
            if (int'(sh_bq_cnt_q[c]) > BF_MAX_I) v_bq_over = 1'b1;
            if (ch_readdatavalid[c] && (sh_ch_rd_live_q[c] == 32'd0)) begin
                v_rd_unbidden = 1'b1;
            end
            if (ch_wr_complete[c] && (sh_ch_wr_live_q[c] == 32'd0)) begin
                v_wc_unbidden = 1'b1;
            end
            if (idle && (sh_bq_cnt_q[c] != 32'd0)) v_bq_left = 1'b1;
        end
    end

    // =====================================================================
    // Assumptions on the drivers — the unit's BY-CONSTRUCTION LEGALITIES
    // =====================================================================

    // The upstream master holds a refused command, header and payload alike:
    // the master's half of the §5.6.1 contract (the stop being REGISTERED
    // changes which beat is refused, never the hold rule), and without it a
    // splitter that captured nothing would look like one that captured the
    // right thing.
    a_up_cmd_held_under_wait: assume property (@(posedge clk)
        disable iff (!rst_n)
        (up_cmd && up_waitrequest) |=>
            (up_cmd && $stable(up_read) && $stable(up_write) &&
             $stable(up_address) && $stable(up_burstcount)));
    a_up_wdata_held_under_wait: assume property (@(posedge clk)
        disable iff (!rst_n)
        (up_write && up_waitrequest) |=>
            ($stable(up_writedata) && $stable(up_byteenable)));

    // §5.6.1: the two command wires are exclusive at the master face.
    a_up_rw_exclusive: assume property (@(posedge clk) disable iff (!rst_n)
        !(up_read && up_write));

    // No command mid-burst, and one address for the whole burst: together these
    // are what make "a burst never straddles a channel" a property of the map.
    a_no_read_mid_burst: assume property (@(posedge clk) disable iff (!rst_n)
        (sh_up_beat_q != 32'd0) |-> !up_read);
    a_burst_addr_held: assume property (@(posedge clk) disable iff (!rst_n)
        (up_write && (sh_up_beat_q != 32'd0)) |->
            (up_address == sh_burst_addr_q));

    // §5.3.4's id uniqueness bounds the outstanding read population at
    // MAX_READ_IDS, which is exactly the ticket queue's depth.
    a_reads_bounded: assume property (@(posedge clk) disable iff (!rst_n)
        int'(sh_tk_cnt_q) <= TK_MAX_I);

    // A channel returns exactly LINE_BEATS beats per accepted read, in order,
    // and only while it has one outstanding; a completion pulse only ever
    // answers a burst this module launched on that channel.
    a_return_owes_read: assume property (@(posedge clk) disable iff (!rst_n)
        !v_rd_unbidden);
    a_wr_complete_owes_burst: assume property (@(posedge clk)
        disable iff (!rst_n)
        !v_wc_unbidden);

    // The response side is guaranteed-accept only because the read population
    // is bounded; a beat queue past its documented ceiling is the interface
    // violation the unit deliberately does not absorb.
    a_beat_queue_bounded: assume property (@(posedge clk) disable iff (!rst_n)
        !v_bq_over);

    a_no_x_inputs: assume property (@(posedge clk) disable iff (!rst_n)
        !$isunknown({up_read, up_write, ch_waitrequest, ch_readdatavalid,
                     ch_wr_complete}));
    a_no_x_cmd: assume property (@(posedge clk) disable iff (!rst_n)
        up_cmd |-> !$isunknown({up_address, up_burstcount}));
    a_no_x_wdata: assume property (@(posedge clk) disable iff (!rst_n)
        up_write |-> !$isunknown({up_writedata, up_byteenable}));
    a_no_x_return: assume property (@(posedge clk) disable iff (!rst_n)
        (|ch_readdatavalid) |-> !$isunknown(ch_readdata));

    // =====================================================================
    // The unit's obligations — I1, the reorder core
    // =====================================================================

    // A beat is presented only when one is owed: there is a read outstanding
    // AND its channel has returned a beat that has not been presented. A
    // presenter that invented a beat, or presented one twice, fails here.
    p_beat_is_owed: assert property (@(posedge clk) disable iff (!rst_n)
        up_readdatavalid |-> sh_pres_owed);

    // I1 ITSELF. The datum on the wire is the next beat of the HEAD TICKET's
    // channel — which is issue order, ascending beat index and exactly
    // LINE_BEATS beats per read all at once, because the model retires the
    // ticket only on its line's last beat. A presenter that drained a nonempty
    // FIFO rather than the head ticket's, or retired a ticket early, moves the
    // wrong datum here.
    p_beat_is_head_ticket_beat: assert property (@(posedge clk)
        disable iff (!rst_n)
        up_readdatavalid |-> (up_readdata == sh_pres_data));

    // The ticket queue can only retire in issue order, so a beat presented
    // while no read is outstanding is a fill attributed to nothing at all.
    p_beat_owes_ticket: assert property (@(posedge clk) disable iff (!rst_n)
        up_readdatavalid |-> (sh_tk_cnt_q != 32'd0));

    p_resp_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown(up_readdatavalid));
    p_resp_data_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        up_readdatavalid |-> !$isunknown(up_readdata));

    // =====================================================================
    // I2 / routing / conservation — the request path
    // =====================================================================

    // The checker's own slot model IS the unit's command face: every accepted
    // upstream command occupies exactly one channel slot until exactly one
    // downstream acceptance retires it. No loss, no duplication, and — because
    // a 1-deep slot cannot reorder — per-channel order is upstream order.
    p_skid_occupancy: assert property (@(posedge clk) disable iff (!rst_n)
        !v_occ);
    // What leaves a channel is the record upstream handed over for it.
    p_ch_cmd_is_staged: assert property (@(posedge clk) disable iff (!rst_n)
        !v_staged);
    p_ch_route: assert property (@(posedge clk) disable iff (!rst_n)
        !v_route);
    p_ch_rw_exclusive: assert property (@(posedge clk) disable iff (!rst_n)
        !v_rw);
    p_ch_read_be_all_ones: assert property (@(posedge clk) disable iff (!rst_n)
        !v_read_be);
    // The Avalon hold rule on the master faces: a refused command beat is
    // re-presented identically.
    p_ch_cmd_held_under_waitrequest: assert property (@(posedge clk)
        disable iff (!rst_n)
        !v_hold);
    // A write burst's beats reach its channel contiguously and at one address:
    // nothing interleaves into a burst already streaming on that channel.
    p_ch_burst_contiguous: assert property (@(posedge clk) disable iff (!rst_n)
        !v_burst);

    // =====================================================================
    // The backward wire (§5.6.1) — the one control output the SM sees
    // =====================================================================

    // AN EQUALITY, not an implication: `up_waitrequest` is exactly "the input
    // skid holds a beat" — a beat taken at the face on an earlier cycle that
    // the admission rule (the target channel's slot has no room, or the
    // admission gate holds a new burst) has refused since, computed over the
    // checker's own shadows. A spurious stall, a missing stall and a stall
    // on the wrong cycle all fail, and so does a beat parked while its
    // channel had room.
    p_up_waitrequest_exact: assert property (@(posedge clk)
        disable iff (!rst_n)
        up_waitrequest == sh_exp_waitrequest);
    // The REGISTERED form, from the face alone: a stop only ever stands the
    // cycle after a beat was taken at the face, or continues a standing one.
    // A beat presented while the stop is low is therefore always taken.
    p_stop_follows_acceptance: assert property (@(posedge clk)
        disable iff (!rst_n)
        up_waitrequest |-> ($past(up_accept) || $past(up_waitrequest)));
    p_up_waitrequest_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown(up_waitrequest));

    // =====================================================================
    // The outstanding-posted-write counter and its gate (§6.8)
    // =====================================================================

    // The bound is the GATE's obligation. The counter is incremented from the
    // port face by the checker, so it can only stay inside the bound if the
    // unit actually refused the admission that would have crossed it — and its
    // $clog2(MAX+1) width is tight exactly because of that.
    p_wr_counter_bounded: assert property (@(posedge clk) disable iff (!rst_n)
        int'(sh_wr_cnt_q) <= WR_MAX_I);
    // Never negative: a decrement is only ever taken against a live burst.
    p_wr_counter_no_underflow: assert property (@(posedge clk)
        disable iff (!rst_n)
        sh_wr_cnt_q >= sh_wr_dec);
    // The gate holds a NEW burst at the bound: the beat 0 at hand is not
    // admitted, so it stands in the input skid — and the stop stands with it
    // — on the next cycle...
    p_wr_gate_holds_at_bound: assert property (@(posedge clk)
        disable iff (!rst_n)
        (sh_bh_valid && sh_bh_wr && (sh_adm_beat_q == 32'd0)
         && (int'(sh_wr_cnt_q) == WR_MAX_I)) |=> up_waitrequest);
    // ...and never a beat of a burst already streaming: an Avalon burst cannot
    // be abandoned, so a mid-burst beat may only ever be refused by its own
    // channel's backpressure. With room it is admitted this cycle, and the
    // input skid is empty — the stop low — on the next.
    p_wr_gate_never_mid_burst: assert property (@(posedge clk)
        disable iff (!rst_n)
        (sh_bh_valid && sh_bh_wr && (sh_adm_beat_q != 32'd0) && sh_room)
            |=> !up_waitrequest);
    // A read is never gated by the write counter, at the bound or anywhere
    // else: the gate is a write-admission gate and reads keep flowing past it.
    p_read_never_gated: assert property (@(posedge clk) disable iff (!rst_n)
        (sh_bh_valid && !sh_bh_wr && sh_room) |=> !up_waitrequest);

    // =====================================================================
    // `idle` (I4)
    // =====================================================================

    // EVERY CYCLE, as an equality, so a glitch high fails on the cycle it
    // glitches: `idle` is the whole outstanding set being empty. It is also
    // what states the RESET posture from the first post-reset cycle onward —
    // every shadow above resets to empty, so a splitter that came up holding
    // anything fails here immediately.
    p_idle_exact: assert property (@(posedge clk) disable iff (!rst_n)
        idle == sh_idle);
    // The header's argument that an empty ticket queue implies every returned
    // beat has been presented, stated as its observable consequence: the unit
    // never claims idle with beats stranded in a channel queue.
    p_idle_no_stranded_beats: assert property (@(posedge clk)
        disable iff (!rst_n)
        !v_bq_left);
    // THE NO-GAP HALF the drain fold rests on: traffic the SM hands over is
    // inside this module's registered state before the next cycle, so there is
    // no window in which the SM looks quiet and the traffic is nowhere.
    p_idle_low_after_acceptance: assert property (@(posedge clk)
        disable iff (!rst_n)
        up_accept |=> !idle);
    p_idle_no_x: assert property (@(posedge clk) disable iff (!rst_n)
        !$isunknown(idle));

    // =====================================================================
    // Reset (the module's stated reset/panic posture: reset abandons splitter
    // state). This is the one family that must NOT be disabled during reset,
    // so it is keyed on `!rst_n` rather than gated by it: a reset cycle is
    // followed by quiet faces and an idle drain observable, whatever was in
    // flight when it arrived.
    // =====================================================================
    p_reset_quiet: assert property (@(posedge clk)
        !rst_n |=> (!up_readdatavalid && (ch_read == '0) && (ch_write == '0)
                    && idle));

    // =====================================================================
    // Reachability covers — what the stimulus that ran actually visited
    // =====================================================================
    c_wr_counter_at_bound: cover property (@(posedge clk) disable iff (!rst_n)
        int'(sh_wr_cnt_q) == WR_MAX_I);
    c_gate_refused: cover property (@(posedge clk) disable iff (!rst_n)
        sh_bh_valid && sh_wr_hold);
    c_skid_refused: cover property (@(posedge clk) disable iff (!rst_n)
        sh_bh_valid && !sh_room);
    // A beat taken at the face during the stop's lag and parked, then
    // admitted from the input skid: the registered form's whole mechanism.
    c_beat_parked: cover property (@(posedge clk) disable iff (!rst_n)
        up_accept && !sh_admit);
    c_parked_beat_admitted: cover property (@(posedge clk) disable iff (!rst_n)
        sh_in_occ_q && sh_admit);
    // A beat admitted while ANOTHER channel is stalled — cross-channel
    // overlap is the whole point of widening, and a splitter that stalled
    // globally would never cover this.
    c_accept_past_stalled_channel: cover property (@(posedge clk)
        disable iff (!rst_n)
        sh_admit && (|(sh_occ_q & ch_waitrequest & ~sh_bh_ch_oh)));
    // A beat queue holding more than one line: the buffering the guaranteed-
    // accept sizing argument exists for.
    c_beat_queue_multi_line: cover property (@(posedge clk)
        disable iff (!rst_n)
        sh_bq_cnt_q[0] > BEATS_I);
    // A beat presented from one channel while another holds beats of its own:
    // the reorder core doing the thing it exists to do.
    c_reorder_in_flight: cover property (@(posedge clk) disable iff (!rst_n)
        up_readdatavalid && (sh_bq_cnt_q[sh_head_ch] != 32'd0)
        && ((sh_bq_cnt_q[0] + sh_bq_cnt_q[NUM_CHANNELS-1])
            > sh_bq_cnt_q[sh_head_ch]));
    c_concurrent_completions: cover property (@(posedge clk)
        disable iff (!rst_n)
        sh_wr_dec > 32'd1);
    c_beats_back_to_back: cover property (@(posedge clk) disable iff (!rst_n)
        up_readdatavalid ##1 up_readdatavalid);
    // The degenerate single-channel build: the decode folds to a constant and
    // the reorder core never reorders, and it must still keep every property
    // above.
    c_single_channel_traffic: cover property (@(posedge clk)
        disable iff (!rst_n)
        (NUM_CHANNELS == 1) && up_accept);

endmodule
