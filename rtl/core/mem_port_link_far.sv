// mem_port_link_far — the memory-side end of `mem_port_link`: the command FIFO that absorbs the
// link's round trip, the registered stop that becomes the SM's waitrequest, the capture ranks at
// both ends of the crossing, and a registered presentation face to the splitter.
//
// Spec: §6.8 (the pipelined port link RTL note), §5.6.1 (the Avalon face to the splitter).
// Sim mirror: the far end of `MemPortLink` (sim/src/timing/mem_port_link.cpp).
// A separate module so a floorplan can pin it beside the splitter while the ranks in
// `mem_port_link` stay free to spread across the dies.
//
// Ports:
//   in_valid_q, in_entry_q     REGISTERED forward: the link's last rank, captured with no logic.
//   stop_q                     REGISTERED backward: the FIFO's next occupancy against STOP_AT.
//   dn_*                       Avalon-MM master from the presentation register; dn_waitrequest
//                              is REGISTERED backward and steers only the presentation and skid.
//   resp_valid_q, resp_data_q  REGISTERED forward: the response capture rank.
//   idle                       COMBINATIONAL over registered occupancy.
//
// Invariants:
//   1. Every crossing wire lands on or leaves from a flop (cap_*_q, stop_q, resp_*_q).
//   2. The stop is stale by the round trip; the headroom guard in `mem_port_link` keeps every
//      beat the SM counts as accepted, so the §5.6.1 hold/advance contract holds unchanged.
//   3. The FIFO pop reads registered terms only (head valid, skid empty), never dn_waitrequest.
//   4. The presentation register changes only when accepted or empty, so dn_* hold while stalled.
//   5. Order is strict, FIFO -> skid -> presentation; a write burst's beats stay consecutive,
//      with bubbles between them legal at the splitter (its burst position advances on accept).
//   6. The presentation costs one cycle of forward latency.
module mem_port_link_far #(
    parameter int unsigned FIFO_DEPTH = 16,   // power of two, 2..32 (fifo_mlab)
    parameter int unsigned STOP_AT    = 10    // stop once occupancy would reach this
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // Forward command in: the packed {write, address, burstcount, writedata,
    // byteenable} entry.
    input  logic                             in_valid_q,
    input  logic [lsu_pkg::AVL_CMD_ENTRY_W-1:0] in_entry_q,

    // Backward stop out (REGISTERED backward).
    output logic                             stop_q,

    // Downstream Avalon-MM master face (to the splitter's upstream face).
    output logic                             dn_read,
    output logic                             dn_write,
    output logic [lsu_pkg::ADDR_W-1:0]       dn_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0] dn_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]   dn_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]     dn_byteenable,
    // Backward control in (REGISTERED backward: the splitter's input-skid
    // occupancy). Consumed by the presentation and skid enables only.
    input  logic                             dn_waitrequest,
    // Response in (REGISTERED forward: the splitter's presentation register).
    input  logic                             dn_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]   dn_readdata,

    // Response out (REGISTERED forward: the capture rank).
    output logic                             resp_valid_q,
    (* altera_attribute = "-name AUTO_SHIFT_REGISTER_RECOGNITION OFF",
       shreg_extract = "no", srl_style = "register" *)
    output logic [lsu_pkg::AVL_DATA_W-1:0]   resp_data_q,

    // Drain term (COMBINATIONAL over registered occupancy).
    output logic                             idle
);
    localparam int unsigned ADDR_W  = lsu_pkg::ADDR_W;
    localparam int unsigned BC_W    = lsu_pkg::BURSTCOUNT_W;
    localparam int unsigned DATA_W  = lsu_pkg::AVL_DATA_W;
    localparam int unsigned BE_W    = lsu_pkg::AVL_BE_W;
    localparam int unsigned ENTRY_W = lsu_pkg::AVL_CMD_ENTRY_W;
    localparam int unsigned CNT_W   = $clog2(FIFO_DEPTH + 1);

    localparam logic [CNT_W-1:0] CNT_ONE  = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0] CNT_STOP = STOP_AT[CNT_W-1:0];

    // ---------------------------------------------------------------------
    // Forward capture rank: the crossing lands here.
    // ---------------------------------------------------------------------
    logic               cap_valid_q;
    // Kept as fabric flops, as the link's rank chains are (mem_port_link).
    (* altera_attribute = "-name AUTO_SHIFT_REGISTER_RECOGNITION OFF",
       shreg_extract = "no", srl_style = "register" *)
    logic [ENTRY_W-1:0] cap_entry_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cap_valid_q <= 1'b0;
        end else begin
            cap_valid_q <= in_valid_q;
        end
    end

    // no-reset: the entry is only consumed while cap_valid_q (reset above) is
    // set, and every capture loads it in full.
    always_ff @(posedge clk) begin
        cap_entry_q <= in_entry_q;
    end

    // ---------------------------------------------------------------------
    // The command FIFO
    // ---------------------------------------------------------------------
    logic               fq_head_valid_q;
    logic [ENTRY_W-1:0] fq_head_q;
    logic               fq_full_q;
    logic [CNT_W-1:0]   fq_size_q;
    logic [CNT_W:0]     unused_fq_pushes_q;
    logic               fq_pop;

    fifo_mlab #(
        .WIDTH (ENTRY_W),
        .DEPTH (FIFO_DEPTH)
    ) u_fifo (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (cap_valid_q),
        .push_data    (cap_entry_q),
        .head_valid_q (fq_head_valid_q),
        .head_data_q  (fq_head_q),
        .full_q       (fq_full_q),
        .size_q       (fq_size_q),
        .pushes_q     (unused_fq_pushes_q),
        .pop          (fq_pop),
        .stall        (1'b0)
    );

    logic unused_fq_sink;
    assign unused_fq_sink = fq_full_q && (|unused_fq_pushes_q);

    // fq_size_d: the FIFO's occupancy after this cycle's push and pop, i.e.
    // its size_q next state. The stop registers off it at CNT_STOP.
    logic [CNT_W-1:0] fq_size_d;
    always_comb begin
        fq_size_d = fq_size_q;
        if (cap_valid_q) fq_size_d = fq_size_d + CNT_ONE;
        if (fq_pop)      fq_size_d = fq_size_d - CNT_ONE;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            stop_q <= 1'b0;
        end else begin
            stop_q <= (fq_size_d >= CNT_STOP);
        end
    end

    // ---------------------------------------------------------------------
    // Downstream face: presentation register + one-entry skid
    // ---------------------------------------------------------------------
    logic               pr_valid_q;
    logic [ENTRY_W-1:0] pr_entry_q;
    logic               sk_valid_q;
    logic [ENTRY_W-1:0] sk_entry_q;

    // The pop reads registered terms only, never `dn_waitrequest`: popping on
    // the stall would join the FIFO's pop logic and the splitter's stall in
    // one cone.
    assign fq_pop = fq_head_valid_q && !sk_valid_q;

    // The one term that reads the splitter's stall; it steers only the two
    // registers below.
    logic pr_accept;
    assign pr_accept = pr_valid_q && !dn_waitrequest;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pr_valid_q <= 1'b0;
            sk_valid_q <= 1'b0;
        end else if (sk_valid_q) begin
            // The skid holds the next entry; no pop this cycle. It advances
            // into the presentation on acceptance.
            if (pr_accept) begin
                pr_valid_q <= 1'b1;
                sk_valid_q <= 1'b0;
            end
        end else if (!pr_valid_q || pr_accept) begin
            // The presentation is free (or freeing): the popped entry, if
            // any, goes straight in.
            pr_valid_q <= fq_pop;
        end else begin
            // Stalled with an entry popped this cycle: park it in the skid.
            sk_valid_q <= fq_pop;
        end
    end

    // no-reset: each register is consumed only under its valid (reset
    // above) and loaded in full whenever that valid is set.
    always_ff @(posedge clk) begin
        if (sk_valid_q) begin
            if (pr_accept) pr_entry_q <= sk_entry_q;
        end else if (!pr_valid_q || pr_accept) begin
            pr_entry_q <= fq_head_q;
        end else begin
            sk_entry_q <= fq_head_q;
        end
    end

    logic              pr_write;
    logic [ADDR_W-1:0] pr_address;
    logic [BC_W-1:0]   pr_burstcount;
    logic [DATA_W-1:0] pr_writedata;
    logic [BE_W-1:0]   pr_byteenable;
    assign {pr_write, pr_address, pr_burstcount, pr_writedata, pr_byteenable} = pr_entry_q;

    assign dn_read       = pr_valid_q && !pr_write;
    assign dn_write      = pr_valid_q &&  pr_write;
    assign dn_address    = pr_address;
    assign dn_burstcount = pr_burstcount;
    // Outside a write the data lane parks at zero and the enables at all
    // ones, both constants, exactly as mem_bus_wrapper's idle face does.
    assign dn_writedata  = dn_write ? pr_writedata  : '0;
    assign dn_byteenable = dn_write ? pr_byteenable : '1;

    // ---------------------------------------------------------------------
    // Response capture rank: the crossing leaves from here
    // ---------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            resp_valid_q <= 1'b0;
        end else begin
            resp_valid_q <= dn_readdatavalid;
        end
    end

    // no-reset: only consumed under resp_valid_q.
    always_ff @(posedge clk) begin
        resp_data_q <= dn_readdata;
    end

    assign idle = !cap_valid_q && !fq_head_valid_q && !sk_valid_q && !pr_valid_q
                  && !resp_valid_q;

endmodule
