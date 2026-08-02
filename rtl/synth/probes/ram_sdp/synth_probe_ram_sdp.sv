// synth_probe_ram_sdp — standalone fit-assertion top for prim_ram_sdp, at one
// of the two configurations the tree instantiates. The parameters select which:
//
//   DEPTH  OUTPUT_REG  claim                       consumers
//   -----  ----------  --------------------------  --------------------------
//   256    1           1 M10K, 100% filled         tensor_mem row slices (7.1)
//   512    0           2 M10K, depth-cascaded      smem_bank_array banks (5.7)
//
// The first is the per-instance unit every M10K line item in
// fpga_resource_budget.md multiplies. The second is the one the scratchpad
// needs and the one the block cannot serve from a single instance: the M10K's
// widest simple-dual-port mode at depth 512 is x20 ([H] Table 2-6), so a 32-bit
// word spans a pair of blocks with the row's high bit selecting between them,
// and the claim under test is that the cascade costs exactly two blocks and
// nothing else.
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
// live in expected.json (the 256x32 configuration) and expected_smem.json
// (512x32), checked by ../common/parse_fit.py. Written to the conservative
// multi-frontend subset (explicit widths, no apostrophe casts): Quartus Lite
// is one of the consumers.
module synth_probe_ram_sdp #(
    // The configuration under test; setup.tcl sets both from its variant
    // token. Defaults are the 256x32 unit the budget ledger multiplies.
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

    // Coprime address strides, written width-generically so the two
    // configurations share one counter pair.
    localparam logic [A-1:0] WSTEP = {{(A-1){1'b0}}, 1'b1};
    localparam logic [A-1:0] RSTEP = {{(A-2){1'b0}}, 2'b11};

    // no-reset: probe-only scaffolding; contents are never architecturally
    // consumed (dout is a pin-count sink, not a functional output).
    logic [W-1:0] wdata_q;
    logic [A-1:0] waddr_q;
    logic [A-1:0] raddr_q;
    logic         wen_q;
    logic         ren_q;
    always_ff @(posedge clk) begin
        wdata_q <= {wdata_q[W-2:0], din};
        waddr_q <= waddr_q + WSTEP;
        raddr_q <= raddr_q + RSTEP;
        wen_q   <= wdata_q[W-1];
        ren_q   <= wdata_q[W-2];
    end

    logic [W-1:0] rdata;
    prim_ram_sdp #(
        .WIDTH(W),
        .DEPTH(D),
        .OUTPUT_REG(OUTPUT_REG)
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
