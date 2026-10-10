// synth_probe_l1_fill_skid — standalone fit-assertion top for l1_fill_skid at
// the shipped shape: NUM_MSHRS = 4 read ids x LINE_BEATS = 4 beats of
// DATA_W = 256, so a 16-deep queue of 260-bit records ({data 256, beat 2,
// idx 2}) in one fifo_ram / prim_ram_sdp.
//
// Two questions:
//
//   1. THE STORAGE, as a rule-2 assertion. **M10K == 7** and DSP == 0. 260
//      bits exceeds the M10K's widest x40 SDP mode by a factor of 6.5, so the
//      fitter must width-slice the store into ceil(260/40) = 7 blocks, each
//      6% occupied at depth 16 — the fpga_resource_budget.md row this probe
//      confirms or refutes. The interesting risk is the OPPOSITE direction:
//      16 x 260 is exactly the shallow-and-wide shape MLABs exist for, and a
//      spill to MLABs (M10K == 0) would mean the wrapper's `ramstyle` pin did
//      not hold at this aspect ratio — the same silent-remap class P5/P16
//      pinned for the deep shapes, unproved until now at a shallow one.
//   2. THE TIMING, as a **gate**. `worst_setup_slack_ns >= 0` at the shared
//      150 MHz constraint. The unit adds one 2-bit zero-compare (the id-range
//      screen) in front of fifo_ram's push, and fifo_ram's show-ahead control
//      path is already fit-proven at 128 x 48 (P8); the new exposure is the
//      260-bit read path out of a 7-block width-sliced group — wider than any
//      fifo_ram yet fit, with the block->fabric skew the P18 round-1 lesson
//      says to expect on wide M10K reads.
//
// HARNESS SHAPE — the standing probe rules. Every DUT input is a flop output
// (bare slices of one shift register, zero logic between flop and pin); the
// beat id/index/data fields are drawn from DIFFERENT windows so the screen
// compare, the RAM write port and the record pack all see independent bits;
// every DUT output is XOR-folded into one output register, keeping I/O at 4
// pins under VIRTUAL_PIN. `head_pop` is gated by `head_valid_q` — the pop
// legality rule is the consumer's structural obligation and the probe honors
// it exactly as the data array must. The in-order-beats and depth-ceiling
// contracts are composition facts with no structural expression at these
// pins; a fit neither needs nor can honor them.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions
// live in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset: Quartus Lite is one of the consumers.
module synth_probe_l1_fill_skid (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int unsigned IDX_W  = 2;   // $clog2(lsu_pkg::NUM_MSHRS)
    localparam int unsigned BEAT_W = 2;   // $clog2(lsu_pkg::LINE_BEATS)
    localparam int unsigned DATA_W = 256; // lsu_pkg::AVL_DATA_W
    localparam int unsigned ID_W   = 5;   // lsu_pkg::MEM_ID_W

    // ---- stimulus ----------------------------------------------------------
    // One data-width shifter for the beat payload plus a small control/field
    // shifter; id and beat index come from the control shifter's distinct
    // windows so the range screen's zero-compare and the record pack never
    // share bits with each other or with the payload.
    logic [DATA_W-1:0] data_q;
    logic [8:0]        ctrl_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
            ctrl_q <= '0;
        end else begin
            data_q <= {data_q[DATA_W-2:0], din};
            ctrl_q <= {ctrl_q[7:0], data_q[DATA_W-1] ^ din};
        end
    end

    logic                 head_valid_q;
    logic [IDX_W-1:0]     head_idx_q;
    logic [BEAT_W-1:0]    head_beat_q;
    logic [DATA_W-1:0]    head_data_q;
    logic                 head_pop;

    assign head_pop = ctrl_q[8] && head_valid_q;

    l1_fill_skid u_dut (
        .clk               (clk),
        .rst_n             (rst_n),
        .fill_beat_valid_q (ctrl_q[0]),
        .fill_beat_id_q    (ctrl_q[ID_W:1]),
        .fill_beat_idx_q   (ctrl_q[ID_W+BEAT_W:ID_W+1]),
        .fill_beat_data_q  (data_q),
        .head_valid_q      (head_valid_q),
        .head_idx_q        (head_idx_q),
        .head_beat_q       (head_beat_q),
        .head_data_q       (head_data_q),
        .head_pop          (head_pop)
    );

    // ---- output fold -------------------------------------------------------
    logic fold_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fold_q <= 1'b0;
        end else begin
            fold_q <= ^{head_data_q, head_idx_q, head_beat_q, head_valid_q};
        end
    end
    assign dout = fold_q;

endmodule
