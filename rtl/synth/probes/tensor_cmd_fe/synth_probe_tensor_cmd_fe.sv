// synth_probe_tensor_cmd_fe — standalone fit-assertion top for tensor_cmd_fe
// at its default shape: DEPTH = TENSOR_FIFO_DEPTH (128), INFLIGHT_DEPTH = 8,
// records of TENSOR_CMD_W (48) bits.
//
// Three questions. (1) Does the front-end still cost exactly the command
// queue's TWO M10K blocks — the fifo_ram probe's pinned number? The unit adds
// only control ALMs and a flop-based 8-entry in-flight queue around that
// queue, so a third block (or an MLAB spill) would mean the in-flight queue
// was inferred into memory rather than flops, which rtl/CLAUDE.md rule 2 puts
// off-limits outside rtl/prim/. (2) Does the added control path — the take
// handoff between the two queues, the accepted-not-completed occupancy
// counter, the completion mux off the in-flight head — still close
// 150 MHz behind fifo_ram's show-ahead logic? (3) Does the Quartus frontend
// accept a packed struct (tensor_pkg::tensor_cmd_t) on a module port? This is
// the tree's first synthesizable use of one, and rtl_coding_standard.md pins
// the subset empirically.
//
// Everything is registered on both sides so nothing can be trimmed and STA
// sees real reg->reg paths: the command record comes from a serial shift
// register fed by din, the dispatch/take/completion/stall requests from a
// small control shifter driven off the same stream, and every DUT output is
// XOR-folded into one output register, keeping I/O at 4 pins under VIRTUAL_PIN.
// That fold register is also the capture flop for the DUT's COMBINATIONAL
// completion outputs (comp_valid / comp_warp / comp_op): they leave the unit
// unregistered by design (timing_discipline.md row 22), and the probe — not the
// unit — provides the endpoint that turns them into a real reg->reg path for
// STA, which is what a Reg-disciplined scoreboard consumer will do in the SM.
//
// The requests are gated by the DUT's own legality flags — dispatch by full_q,
// take by seq_valid_q and inflight_full_q, completion by head_valid_q — which
// is the structural obligation a real producer carries (tensor_cmd_fe's
// interface-legality rules), honored here exactly as the scheduler's §4.3 gate
// and the sequencer must honor it.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_tensor_cmd_fe (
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
    logic [3:0]   ctrl_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
            ctrl_q <= '0;
        end else begin
            data_q <= {data_q[W-2:0], din};
            ctrl_q <= {ctrl_q[2:0], data_q[W-1] ^ din};
        end
    end

    tensor_pkg::tensor_cmd_t disp_cmd_q;
    assign disp_cmd_q = data_q;

    logic disp_valid_q;
    logic head_done_q;
    logic seq_take;
    logic stall;

    logic                                   seq_valid_q;
    tensor_pkg::tensor_cmd_t                seq_cmd_q;
    logic                                   inflight_full_q;
    logic                                   head_valid_q;
    tensor_pkg::tensor_cmd_t                head_cmd_q;
    logic                                   full_q;
    logic [CNT_W-1:0]                       size_q;
    logic [CNT_W:0]                         pushes_q;
    logic                                   comp_valid;
    logic [tensor_pkg::TENSOR_WARP_W-1:0]   comp_warp;
    tensor_pkg::tensor_op_e                 comp_op;

    assign disp_valid_q = ctrl_q[0] && !full_q;
    assign seq_take     = ctrl_q[1] && seq_valid_q && !inflight_full_q;
    assign head_done_q  = ctrl_q[2] && head_valid_q;
    assign stall        = ctrl_q[3] && data_q[0];

    tensor_cmd_fe #(
        .DEPTH         (D),
        .INFLIGHT_DEPTH(8)
    ) u_cmd_fe (
        .clk            (clk),
        .rst_n          (rst_n),
        .disp_valid_q   (disp_valid_q),
        .disp_cmd_q     (disp_cmd_q),
        .head_done_q    (head_done_q),
        .seq_valid_q    (seq_valid_q),
        .seq_cmd_q      (seq_cmd_q),
        .inflight_full_q(inflight_full_q),
        .head_valid_q   (head_valid_q),
        .head_cmd_q     (head_cmd_q),
        .full_q         (full_q),
        .size_q         (size_q),
        .pushes_q       (pushes_q),
        .comp_valid     (comp_valid),
        .comp_warp      (comp_warp),
        .comp_op        (comp_op),
        .seq_take       (seq_take),
        .stall          (stall)
    );

    // ---- output fold ------------------------------------------------------
    logic fold_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fold_q <= 1'b0;
        end else begin
            fold_q <= ^{seq_cmd_q, head_cmd_q, size_q, pushes_q, comp_warp,
                        comp_op, seq_valid_q, head_valid_q, full_q,
                        inflight_full_q, comp_valid};
        end
    end
    assign dout = fold_q;

endmodule
