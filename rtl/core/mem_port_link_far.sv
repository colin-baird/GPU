// mem_port_link_far — the memory-side end of `mem_port_link`, the per-SM
// pipelined Avalon-MM link at `soc_top`'s port seam (spec §6.8). This half
// is the piece the deployment floorplan pins beside the SM's port splitter:
// it owns the command FIFO that absorbs the link's round-trip latency, the
// registered stop flag that becomes the SM's `waitrequest` after the return
// pipe, and the capture ranks at both ends of the SLR crossing.
//
// WHY A SEPARATE MODULE. On a multi-die part the SM and its splitter can sit
// on different dies, and the only crossings that close timing are register
// to register with no logic on the wire. `mem_port_link` therefore keeps
// its pipe ranks free to spread across the dies, while everything here is
// constrained to the splitter's die — so the crossing into this module lands
// on `cap_*_q` (a flop) and the crossing out of it leaves from `stop_q` and
// `resp_*_q` (flops). Nothing combinational touches a crossing wire.
//
// THE STOP FLAG IS STALE BY CONSTRUCTION. `stop_q` reaches the SM after the
// return pipe, and commands the SM sent before it saw the stop are still in
// the forward pipe; both are the link's in-flight population, and the FIFO
// has room for all of it (the headroom guard in `mem_port_link`). So every
// beat the SM believes was accepted IS accepted: the Avalon contract the SM's
// transport was written against (§5.6.1: hold until `!waitrequest`, advance
// on acceptance) holds unchanged, at a stale ready.
//
// DOWNSTREAM FACE: A REGISTERED PRESENTATION WITH A ONE-ENTRY SKID. The
// command the splitter sees is `pr_*_q`, a register loaded from the FIFO
// head, with `sk_*_q` one spare entry behind it. The FIFO is popped
// whenever the skid is empty — a decision made on REGISTERED terms only —
// and the popped entry lands in the presentation register if that is free
// or being accepted, in the skid otherwise. The splitter's `dn_waitrequest`
// (REGISTERED backward: its input-skid occupancy, a flop) therefore steers
// two register enables and nothing else, and the FIFO's pop-side logic is a
// separate flop-to-flop path: a head-is-the-presentation face with the pop
// reading the stall would make the two one cone. The presentation register changes only
// when the splitter accepts it or it was empty, so the address, data and
// enables hold across every stalled cycle exactly as Avalon requires; the
// order FIFO -> skid -> presentation is strict, and a write burst's beats
// stay consecutive with a bubble between them legal at the splitter (its
// burst position advances only on acceptance). One cycle of forward
// latency is the price.
//
// `idle` is a combinational AND over REGISTERED occupancy only: the capture
// rank empty, the FIFO empty, the skid and the presentation empty, the
// response capture rank empty. It folds into the SM's drain predicates
// through `mem_port_link`.
module mem_port_link_far #(
    parameter int unsigned FIFO_DEPTH = 16,   // power of two, 2..32 (fifo_mlab)
    parameter int unsigned STOP_AT    = 10    // stop once occupancy would reach this
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // Forward command in (REGISTERED forward: the link's last pipe rank; the
    // crossing wire, captured here with no logic in between). The entry is
    // the link's packed {write, address, burstcount, writedata, byteenable}.
    input  logic                             in_valid_q,
    input  logic [lsu_pkg::AVL_CMD_ENTRY_W-1:0] in_entry_q,

    // Backward stop out (REGISTERED backward: a flop, the crossing wire).
    output logic                             stop_q,

    // Downstream Avalon-MM master face (to the splitter's upstream face).
    output logic                             dn_read,
    output logic                             dn_write,
    output logic [lsu_pkg::ADDR_W-1:0]       dn_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0] dn_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]   dn_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]     dn_byteenable,
    // Backward control in (REGISTERED backward: the splitter's input-skid
    // occupancy, a flop; consumer = the presentation and skid register
    // enables -- never the FIFO pop; terminates here, never on a crossing
    // wire).
    input  logic                             dn_waitrequest,
    // Response in (REGISTERED forward: the splitter's presentation register).
    input  logic                             dn_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]   dn_readdata,

    // Response out (REGISTERED forward: a capture rank, the crossing wire).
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
    // Both capture ranks pinned to fabric flops (the link's rank chains are
    // SRL-shaped otherwise; see mem_port_link).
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

    // The stop flag: registered off the occupancy the FIFO will hold after
    // this cycle's push and pop -- the FIFO's own size_q next-state under
    // its shared contract (size_q counts every accepted, not-yet-popped
    // entry; no stall here). Asserted at CNT_STOP so the in-flight
    // population still fits (the headroom guard in mem_port_link).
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

    // The pop reads registered terms only: the FIFO's head valid and the
    // skid's occupancy. Never `dn_waitrequest`.
    assign fq_pop = fq_head_valid_q && !sk_valid_q;

    // Acceptance is the one term that reads the splitter's stall, and it
    // steers only the two registers below.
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
