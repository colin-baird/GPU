// mem_port_link — the per-SM pipelined Avalon-MM link at `soc_top`'s port seam, between the
// SM's §5.6.1 master face and its `mem_port_splitter`: STAGES register ranks each way, one per
// die boundary, ahead of a far end (`mem_port_link_far`) whose FIFO absorbs the stale stop.
//
// Spec: §6.8 (the pipelined port link and control-plane link RTL notes), §5.6.1 (both faces).
// Sim mirror: `MemPortLink` (sim/src/timing/mem_port_link.cpp), a beat at a time.
//
//   up_* ──fwd rank 0..STAGES-1──> [u_far: capture, FIFO, skid + presentation] ──> dn_*
//   up_waitrequest <──bwd ranks 1..STAGES── u_far stop_q
//   up_readdata*   <──rsp ranks 1..STAGES── u_far response capture <── dn_readdata*
//
// Ports:
//   up_*        Avalon-MM slave (the SM's master). up_waitrequest REGISTERED backward (the last
//               backward rank); up_readdatavalid / up_readdata REGISTERED forward, no flow control.
//   dn_*        Avalon-MM master to the splitter, from the far end's presentation register.
//   idle        COMBINATIONAL over registered occupancy: the whole link, both dies (TB observable).
//   far_idle    COMBINATIONAL over registered occupancy: the far end alone (soc_top's drain fold).
//
// Schedule: rank 0 captures on the SM's acceptance edge; SM accept -> splitter face is
// STAGES + 3 cycles; far-end stop -> up_waitrequest STAGES + 1; splitter response -> SM
// STAGES + 1.
//
// Parameters: STAGES >= 1; FIFO_DEPTH a power of two, 2..32 (fifo_mlab); STOP_AT >= 1.
//
// Invariants:
//   1. Every SM-to-splitter wire is driven by a flop and consumed by a flop.
//   2. FIFO_DEPTH >= STOP_AT + 2*STAGES + 1 (guarded): the commands in flight when the stop rises
//      and those sent before it reaches the SM all fit, so every accepted command is accepted.
//   3. Against an indefinitely stalled splitter the SM is stopped after STOP_AT + 2*STAGES + 3
//      accepted commands: the far end's presentation register and skid hold two beyond the FIFO.
//   4. Latency is uniform: every SM carries the same STAGES whatever die it lands on.
//   5. Near ranks reset from near_rst_n and the far end from rst_n, so no reset net crosses a
//      boundary; both fall/rise orders are safe because the quiesce drains the seam first (§6.8).
//   6. far_idle excludes the near ranks, which soc_top covers by depth (§6.8); a read accepted
//      by the splitter is the splitter's ticket, not the link's.
//   7. Only `u_far` is pinned in a floorplan (with the splitter); the ranks here stay free so a
//      placer can spread them one per die boundary.
module mem_port_link #(
    parameter int unsigned STAGES     = 2,    // pipe ranks per direction, >= 1
    parameter int unsigned FIFO_DEPTH = 16,   // power of two, 2..32
    parameter int unsigned STOP_AT    = 10
) (
    input  logic                             clk,
    input  logic                             rst_n,       // the far end's
    input  logic                             near_rst_n,  // the ranks here

    // Upstream Avalon-MM slave face (the SM's §5.6.1 master).
    input  logic                             up_read,
    input  logic                             up_write,
    input  logic [lsu_pkg::ADDR_W-1:0]       up_address,
    input  logic [lsu_pkg::BURSTCOUNT_W-1:0] up_burstcount,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]   up_writedata,
    input  logic [lsu_pkg::AVL_BE_W-1:0]     up_byteenable,
    // Backward control out (REGISTERED backward: a flop).
    output logic                             up_waitrequest,
    // Response out (REGISTERED forward).
    output logic                             up_readdatavalid,
    output logic [lsu_pkg::AVL_DATA_W-1:0]   up_readdata,

    // Downstream Avalon-MM master face (the splitter's upstream face).
    output logic                             dn_read,
    output logic                             dn_write,
    output logic [lsu_pkg::ADDR_W-1:0]       dn_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0] dn_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]   dn_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]     dn_byteenable,
    input  logic                             dn_waitrequest,
    input  logic                             dn_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]   dn_readdata,

    // Drain terms (COMBINATIONAL over registered occupancy). `idle`: the whole
    // link, a testbench observable. `far_idle`: the far end alone, the term
    // soc_top's drain fold reads on the far end's die.
    output logic                             idle,
    output logic                             far_idle
);
    localparam int unsigned DATA_W  = lsu_pkg::AVL_DATA_W;
    localparam int unsigned ENTRY_W = lsu_pkg::AVL_CMD_ENTRY_W;

    localparam int BAD_STAGES = (STAGES < 1) ? 1 : 0;
    if (BAD_STAGES != 0) begin : g_stages_guard
        $error("mem_port_link: STAGES must be >= 1");
    end
    // STOP_AT = 0 would hold the stop high forever: a link that accepts
    // nothing.
    localparam int BAD_STOP = (STOP_AT < 1) ? 1 : 0;
    if (BAD_STOP != 0) begin : g_stop_guard
        $error("mem_port_link: STOP_AT must be >= 1");
    end
    localparam int BAD_HEADROOM = (FIFO_DEPTH < STOP_AT + 2 * STAGES + 1) ? 1 : 0;
    if (BAD_HEADROOM != 0) begin : g_headroom_guard
        $error("mem_port_link: FIFO_DEPTH must be >= STOP_AT + 2*STAGES + 1");
    end

    // ---------------------------------------------------------------------
    // Forward ranks
    // ---------------------------------------------------------------------
    logic [STAGES-1:0]              fwd_valid_q;
    // Kept as fabric flops: a reset-less, enable-less chain is otherwise folded
    // into shift-register cells at one end of the crossing.
    (* altera_attribute = "-name AUTO_SHIFT_REGISTER_RECOGNITION OFF",
       shreg_extract = "no", srl_style = "register" *)
    logic [STAGES-1:0][ENTRY_W-1:0] fwd_entry_q;

    logic up_accept;
    assign up_accept = (up_read || up_write) && !up_waitrequest;

    // Rank 0: the acceptance capture.
    always_ff @(posedge clk) begin
        if (!near_rst_n) begin
            fwd_valid_q[0] <= 1'b0;
        end else begin
            fwd_valid_q[0] <= up_accept;
        end
    end

    // no-reset: consumed only under fwd_valid_q[0], loaded in full on every
    // acceptance.
    always_ff @(posedge clk) begin
        if (up_accept) begin
            fwd_entry_q[0] <= {up_write, up_address, up_burstcount,
                               up_writedata, up_byteenable};
        end
    end

    // Ranks 1..STAGES-1: pure delay, no enable, so the crossing wires carry
    // nothing but a flop-to-flop connection.
    generate
    for (genvar gs = 1; gs < STAGES; gs++) begin : g_fwd
        always_ff @(posedge clk) begin
            if (!near_rst_n) begin
                fwd_valid_q[gs] <= 1'b0;
            end else begin
                fwd_valid_q[gs] <= fwd_valid_q[gs-1];
            end
        end
        // no-reset: consumed only under fwd_valid_q[gs].
        always_ff @(posedge clk) begin
            fwd_entry_q[gs] <= fwd_entry_q[gs-1];
        end
    end
    endgenerate

    // ---------------------------------------------------------------------
    // The far end
    // ---------------------------------------------------------------------
    logic              far_stop_q;
    logic              far_resp_valid_q;
    logic [DATA_W-1:0] far_resp_data_q;
    mem_port_link_far #(
        .FIFO_DEPTH (FIFO_DEPTH),
        .STOP_AT    (STOP_AT)
    ) u_far (
        .clk              (clk),
        .rst_n            (rst_n),
        .in_valid_q       (fwd_valid_q[STAGES-1]),
        .in_entry_q       (fwd_entry_q[STAGES-1]),
        .stop_q           (far_stop_q),
        .dn_read          (dn_read),
        .dn_write         (dn_write),
        .dn_address       (dn_address),
        .dn_burstcount    (dn_burstcount),
        .dn_writedata     (dn_writedata),
        .dn_byteenable    (dn_byteenable),
        .dn_waitrequest   (dn_waitrequest),
        .dn_readdatavalid (dn_readdatavalid),
        .dn_readdata      (dn_readdata),
        .resp_valid_q     (far_resp_valid_q),
        .resp_data_q      (far_resp_data_q),
        .idle             (far_idle)
    );

    // ---------------------------------------------------------------------
    // Backward ranks: stop_q -> ... -> up_waitrequest. Element 0 of this and
    // the response chain is the far end's flop; 1..STAGES are the ranks here.
    // ---------------------------------------------------------------------
    logic [STAGES:0] bwd;
    assign bwd[0] = far_stop_q;

    generate
    for (genvar gb = 1; gb <= STAGES; gb++) begin : g_bwd
        always_ff @(posedge clk) begin
            if (!near_rst_n) begin
                bwd[gb] <= 1'b0;
            end else begin
                bwd[gb] <= bwd[gb-1];
            end
        end
    end
    endgenerate

    assign up_waitrequest = bwd[STAGES];

    // ---------------------------------------------------------------------
    // Response ranks: resp_*_q -> ... -> up_readdatavalid / up_readdata
    // ---------------------------------------------------------------------
    logic [STAGES:0]             rsp_valid;
    (* altera_attribute = "-name AUTO_SHIFT_REGISTER_RECOGNITION OFF",
       shreg_extract = "no", srl_style = "register" *)
    logic [STAGES:0][DATA_W-1:0] rsp_data;
    assign rsp_valid[0] = far_resp_valid_q;
    assign rsp_data[0]  = far_resp_data_q;

    generate
    for (genvar gr = 1; gr <= STAGES; gr++) begin : g_rsp
        always_ff @(posedge clk) begin
            if (!near_rst_n) begin
                rsp_valid[gr] <= 1'b0;
            end else begin
                rsp_valid[gr] <= rsp_valid[gr-1];
            end
        end
        // no-reset: consumed only under rsp_valid[gr].
        always_ff @(posedge clk) begin
            rsp_data[gr] <= rsp_data[gr-1];
        end
    end
    endgenerate

    assign up_readdatavalid = rsp_valid[STAGES];
    assign up_readdata      = rsp_data[STAGES];

    assign idle = (fwd_valid_q == '0) && (rsp_valid[STAGES:1] == '0) && far_idle;

endmodule
