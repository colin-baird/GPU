// mem_port_link — the per-SM pipelined Avalon-MM link at `soc_top`'s port
// seam (spec §6.8), between an SM's §5.6.1 master face and its
// `mem_port_splitter`. It puts `STAGES` register ranks in each direction
// between the two, one per die boundary, behind a far-end FIFO that absorbs
// the stale stop, so that every wire between the SM and the splitter is
// driven by a flop and consumed by a flop with no logic on the crossing —
// the only crossing shape that closes timing between the dies of a
// multi-die part (`resources/aws_f2_target.md`).
//
// SIM COUNTERPART: `MemPortLink` (sim/src/timing/mem_port_link.cpp), the
// multi-SM timing model's mirror of the schedule below, a beat at a time.
// The added latency is UNIFORM: every SM carries the same STAGES whatever
// die it lands on, so no SM's memory latency depends on placement. The unit
// reference is the documented contract, exercised against the shared
// Avalon slave model (no L2 capture or L3 lockstep is built against the
// mirror).
//
// ---------------------------------------------------------------------
// STRUCTURE
//
//   up_* (slave, the SM's master) ──rank0──rank1──…──> [mem_port_link_far]
//        ▲                                                │  capture rank,
//        │ up_waitrequest = bwd rank STAGES-1             │  command FIFO,
//        └────────────────── bwd ranks <── stop_q ────────┘  skid + presentation,
//   up_readdatavalid <── resp ranks <── resp_*_q ─────────┘  stop flag, resp capture
//
//   - FORWARD: rank 0 captures the SM's command on the cycle the SM sees
//     `!up_waitrequest` (the acceptance edge — the same edge the SM's
//     transport advances on), then STAGES-1 pure ranks, then the far end's
//     capture rank, FIFO and presentation register. Forward latency
//     SM-accept → splitter-presented is STAGES + 3 cycles.
//   - BACKWARD: the far end's registered `stop_q` through STAGES pure ranks;
//     the last rank IS `up_waitrequest`. The SM sees a stop STAGES + 1
//     cycles after the FIFO occupancy that raised it.
//   - RESPONSE: the far end's capture rank through STAGES pure ranks;
//     guaranteed-accept, no flow control. Response latency splitter-presented
//     → SM is STAGES + 1 cycles.
//
// THE HEADROOM GUARD (why the stale stop is safe). When `stop_q` rises off
// an occupancy of STOP_AT, the SM has already sent up to STAGES + 1 commands
// that sit in the forward ranks and the far capture, and it sends STAGES
// more before the stop reaches it. All of them must fit:
//
//     FIFO_DEPTH >= STOP_AT + 2 * STAGES + 1        (elaboration-guarded)
//
// so `push` while full is structurally impossible and every command the SM
// counts as accepted is accepted. The bound is exact for the FIFO; the SM
// itself is stopped after STOP_AT + 2 * STAGES + 1 + 2 accepted commands
// against a splitter stalled indefinitely, the two extra being the entries
// the far end's presentation register and skid pop out of the FIFO before
// the stall is seen (they are downstream of the FIFO and never push back).
//
// PLACEMENT CONTRACT. The far end (`u_far`) is pinned with the splitter; the
// ranks here are left free so a placer can spread them one per die boundary.
// Rank 0 sits with the SM by data dependence (its inputs are the SM's
// flops). Only `u_far` needs naming in a floorplan.
//
// TWO RESETS, ONE PER DIE. The far end resets from `rst_n`, the machine's
// reset on the far die; the near ranks reset from `near_rst_n`, the SM's
// own reset as it arrives on the SM's die (in `soc_top`, the last rank of
// that SM's inbound control pipe), so no reset net crosses a boundary to
// reach a rank. The two fall and rise a few cycles apart and both orders
// are safe: the machine's quiesce drains the seam before the reset falls
// (nothing is travelling when the far end resets, and a near rank still
// holding a beat forwards it into a far end in reset, where it is dropped
// together with the SM that sent it); on release the far end wakes first
// and sees near ranks still in reset, i.e. nothing.
//
// `far_idle` is the design's drain term: the far end's population (its
// capture rank, the FIFO, its skid and presentation, its response capture),
// ANDed at the `soc_top` seam
// beside the splitter's `idle` into the SM's drain predicates (§6.5 DONE and
// §4.9.1's ready/drained arms). The near ranks are deliberately NOT in it:
// they sit on the SM's die, and `soc_top` makes the fold coherent by depth
// instead (the SM's own idle reaches the far die through a pipe exactly as
// deep as the forward ranks, so a command in a near rank is always covered
// by an SM idle that has not arrived yet). `idle` is the whole link, both
// dies -- the testbench's observable. Neither term counts reads outstanding
// at the splitter, which are the splitter's tickets (and the SM's own
// MSHRs); between the splitter's acceptance of a read and its return this
// link is genuinely empty and says so.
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

    // Drain terms (COMBINATIONAL over registered occupancy). `idle` is the
    // whole link, spanning both dies -- the testbench's observable, not a
    // design term. `far_idle` is the far end alone (its capture rank, its
    // FIFO, its skid and presentation, its response capture): the term
    // soc_top's drain fold, evaluated
    // on the far end's die, combines with the SM's own idle pipelined to it
    // (the fold's coherence argument there).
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
    // Pinned to fabric flops in both toolchains: a reset-less, enable-less
    // rank chain is exactly what a synthesizer folds into a shift-register
    // primitive (Vivado: one SRL per bit, measured on the response ranks),
    // which collapses the one-rank-per-boundary placement into a single
    // cell at one end of the crossing.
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
    // Backward ranks: stop_q -> ... -> up_waitrequest. Element 0 of each
    // chain is the far end's flop; elements 1..STAGES are the ranks here.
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
