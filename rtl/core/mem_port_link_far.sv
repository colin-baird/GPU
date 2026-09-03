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
// DOWNSTREAM FACE. The FIFO head IS the command presented to the splitter:
// a registered show-ahead head that changes only on a pop, so the address,
// data and enables hold across every stalled cycle exactly as Avalon
// requires. A write burst's beats are consecutive FIFO entries, and a
// bubble between them (a stale stop landing mid-burst drains the FIFO
// before the SM resumes) is legal at the splitter: its burst position
// advances only on acceptance.
//
// `idle` is a combinational AND over REGISTERED occupancy only: the capture
// rank empty, the FIFO empty, the response capture rank empty. It folds into
// the SM's drain predicates through `mem_port_link`.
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
    // Backward control in (COMBINATIONAL: producer = the splitter, consumer =
    // the FIFO pop; terminates here, never on a crossing wire).
    input  logic                             dn_waitrequest,
    // Response in (REGISTERED forward: the splitter's presentation register).
    input  logic                             dn_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]   dn_readdata,

    // Response out (REGISTERED forward: a capture rank, the crossing wire).
    output logic                             resp_valid_q,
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
    // Downstream face: the FIFO head, popped on acceptance
    // ---------------------------------------------------------------------
    logic              hd_write;
    logic [ADDR_W-1:0] hd_address;
    logic [BC_W-1:0]   hd_burstcount;
    logic [DATA_W-1:0] hd_writedata;
    logic [BE_W-1:0]   hd_byteenable;
    assign {hd_write, hd_address, hd_burstcount, hd_writedata, hd_byteenable} = fq_head_q;

    assign dn_read       = fq_head_valid_q && !hd_write;
    assign dn_write      = fq_head_valid_q &&  hd_write;
    assign dn_address    = hd_address;
    assign dn_burstcount = hd_burstcount;
    // Outside a write the data lane parks at zero and the enables at all
    // ones, both constants, exactly as mem_bus_wrapper's idle face does.
    assign dn_writedata  = dn_write ? hd_writedata  : '0;
    assign dn_byteenable = dn_write ? hd_byteenable : '1;
    assign fq_pop        = fq_head_valid_q && !dn_waitrequest;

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

    assign idle = !cap_valid_q && !fq_head_valid_q && !resp_valid_q;

endmodule
