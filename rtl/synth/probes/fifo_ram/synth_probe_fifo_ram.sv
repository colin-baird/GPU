// synth_probe_fifo_ram — standalone fit-assertion top for fifo_ram at the
// tensor orchestrator's command-queue shape: DEPTH = TENSOR_FIFO_DEPTH (128),
// WIDTH = TENSOR_CMD_W (48), the "128 entries x ~50b" line
// fpga_resource_budget.md prices at ~2 M10K.
//
// Two questions: does a 128x48 backing store land in exactly TWO M10K blocks
// (48 bits exceeds the block's widest x40 SDP mode, so the fitter must
// width-pair; three blocks or a spill to MLABs would refute the ledger line),
// and does the show-ahead control path — the read-ahead issue rule, the
// bypass/skid admission mux and the occupancy counters — close 150 MHz? The
// interesting risk here is the control path, not the storage.
//
// Everything is registered on both sides so nothing can be trimmed and STA
// sees real reg->reg paths: push data comes from a serial shift register fed
// by din, the push/pop/stall requests from a small control shifter driven off
// the same stream, and every FIFO output is XOR-folded into one output
// register, keeping I/O at 4 pins under VIRTUAL_PIN.
//
// The push/pop requests are gated by full_q / head_valid_q — the FIFO's
// interface-legality rule (push while full and pop while empty are UNDEFINED)
// is the producer's structural obligation, and the probe honors it exactly as
// a real client must.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_fifo_ram (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int W     = tensor_pkg::TENSOR_CMD_W;       // 48
    localparam int D     = tensor_pkg::TENSOR_FIFO_DEPTH;  // 128
    localparam int CNT_W = $clog2(D + 1);                  // 8

    // ---- stimulus ---------------------------------------------------------
    logic [W-1:0] data_q;
    logic [2:0]   ctrl_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
            ctrl_q <= '0;
        end else begin
            data_q <= {data_q[W-2:0], din};
            ctrl_q <= {ctrl_q[1:0], data_q[W-1] ^ din};
        end
    end

    logic push;
    logic pop;
    logic stall;
    logic             head_valid_q;
    logic [W-1:0]     head_data_q;
    logic             full_q;
    logic [CNT_W-1:0] size_q;
    logic [CNT_W:0]   pushes_q;

    assign push  = ctrl_q[0] && !full_q;
    assign pop   = ctrl_q[1] && head_valid_q;
    assign stall = ctrl_q[2] && data_q[0];

    fifo_ram #(
        .WIDTH(W),
        .DEPTH(D)
    ) u_fifo (
        .clk         (clk),
        .rst_n       (rst_n),
        .push        (push),
        .push_data   (data_q),
        .head_valid_q(head_valid_q),
        .head_data_q (head_data_q),
        .full_q      (full_q),
        .size_q      (size_q),
        .pushes_q    (pushes_q),
        .pop         (pop),
        .stall       (stall)
    );

    // ---- output fold ------------------------------------------------------
    logic fold_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fold_q <= 1'b0;
        end else begin
            fold_q <= ^{head_data_q, head_valid_q, full_q, size_q, pushes_q};
        end
    end
    assign dout = fold_q;

endmodule
