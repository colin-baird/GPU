// synth_probe_ram_sdp_be — standalone fit-assertion top for prim_ram_sdp_be at
// the configuration the L1 data array is built from:
//
//   DEPTH  OUTPUT_REG  claim                       consumers
//   -----  ----------  --------------------------  --------------------------
//   256    1           1 M10K, 100% filled, with   L1 data array words (the
//                      byte enables recognized     32 parallel x32b blocks)
//
// This is P5's 256x32 shape with `wben` added, so the two fits SUBTRACT: P5
// already pins 1 M10K / 0 DSP / +3.55 ns for the plain wrapper, and any
// difference here is the price of the byte enables. The claim under test is
// that there is none — that the fitter recognizes the byte-lane write template
// as the M10K's own `byteena` rather than widening the array or building a
// fabric read-modify-write merge. MORE than one block means the byte-enable
// inference failed and the wrapper needs an explicit altsyncram mapping (a
// user decision, per the wrapper header's artifact-2 note); any DSP would be
// nonsense.
//
// One wrapper instance, registered on both sides so nothing about the RAM
// can be trimmed and STA sees real reg->reg paths through the block: the
// write data comes from a serial shift register fed by din, the byte enables
// from bits of that same register (so no mask is constant and no lane can be
// optimized away), the addresses from two free-running counters at coprime
// strides (write and read chase each other rather than tracking, so no
// address-equality optimization is available), and the read data is XOR-folded
// into one output register, keeping I/O at 3 pins under VIRTUAL_PIN.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions
// live in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_ram_sdp_be #(
    // The configuration under test; setup.tcl sets both. Defaults are the
    // 256x32 L1-word shape, matched to P5 so the results subtract.
    parameter int DEPTH      = 256,
    parameter int OUTPUT_REG = 1
) (
    input  logic clk,
    input  logic din,
    output logic dout
);

    localparam int W = 32;
    localparam int D = DEPTH;
    localparam int A = $clog2(DEPTH);
    localparam int L = W / 8;

    // Coprime address strides, written width-generically so a future
    // configuration shares one counter pair.
    localparam logic [A-1:0] WSTEP = {{(A-1){1'b0}}, 1'b1};
    localparam logic [A-1:0] RSTEP = {{(A-2){1'b0}}, 2'b11};

    // no-reset: probe-only scaffolding; contents are never architecturally
    // consumed (dout is a pin-count sink, not a functional output).
    logic [W-1:0] wdata_q;
    logic [A-1:0] waddr_q;
    logic [A-1:0] raddr_q;
    logic [L-1:0] wben_q;
    logic         wen_q;
    logic         ren_q;
    always_ff @(posedge clk) begin
        wdata_q <= {wdata_q[W-2:0], din};
        waddr_q <= waddr_q + WSTEP;
        raddr_q <= raddr_q + RSTEP;
        wben_q  <= wdata_q[L-1:0];
        wen_q   <= wdata_q[W-1];
        ren_q   <= wdata_q[W-2];
    end

    logic [W-1:0] rdata;
    prim_ram_sdp_be #(
        .WIDTH(W),
        .DEPTH(D),
        .OUTPUT_REG(OUTPUT_REG)
    ) u_ram (
        .clk(clk),
        .wen(wen_q),
        .wben(wben_q),
        .waddr(waddr_q),
        .wdata(wdata_q),
        .ren(ren_q),
        .raddr(raddr_q),
        .rdata_q(rdata)
    );

    // no-reset: probe-only scaffolding (see above).
    logic fold_q;
    always_ff @(posedge clk) begin
        fold_q <= ^rdata;
    end
    assign dout = fold_q;

endmodule
