// synth_probe_ram_sdp — standalone fit-assertion top for prim_ram_sdp at
// the pinned 256x32 simple-dual-port configuration
// (fpga_resource_budget.md: "one M10K per 256x32 SDP instance, 100% fill",
// the geometry claim every banked structure's M10K line item rests on).
//
// One wrapper instance, registered on both sides so nothing about the RAM
// can be trimmed and STA sees real reg->reg paths through the block: the
// write data comes from a serial shift register fed by din, the addresses
// from two free-running counters at coprime strides (write and read chase
// each other rather than tracking, so no address-equality optimization is
// available), and the read data is XOR-folded into one output register,
// keeping I/O at 3 pins under VIRTUAL_PIN.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions
// live in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe
// casts): Quartus Lite is one of the consumers.
module synth_probe_ram_sdp (
    input  logic clk,
    input  logic din,
    output logic dout
);

    localparam int W = 32;
    localparam int D = 256;
    localparam int A = 8;

    // no-reset: probe-only scaffolding; contents are never architecturally
    // consumed (dout is a pin-count sink, not a functional output).
    logic [W-1:0] wdata_q;
    logic [A-1:0] waddr_q;
    logic [A-1:0] raddr_q;
    logic         wen_q;
    logic         ren_q;
    always_ff @(posedge clk) begin
        wdata_q <= {wdata_q[W-2:0], din};
        waddr_q <= waddr_q + 8'd1;
        raddr_q <= raddr_q + 8'd3;
        wen_q   <= wdata_q[W-1];
        ren_q   <= wdata_q[W-2];
    end

    logic [W-1:0] rdata;
    prim_ram_sdp #(
        .WIDTH(W),
        .DEPTH(D),
        .OUTPUT_REG(1)
    ) u_ram (
        .clk(clk),
        .wen(wen_q),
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
