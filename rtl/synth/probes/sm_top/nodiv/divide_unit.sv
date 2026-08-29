// divide_unit -- PROBE STUB, never a member of any .f list: a port-identical
// shell of the divide unit with every output tied off, shipped into a whole-SM
// fit job dir over the real file (EXTRA_FILES) so the composition fits WITHOUT
// the divide -- its 3 x 1,024-bit warp-wide ranks and 4-slot funnels are the
// largest single tenant of every routing quit since P48 round 8. Not
// simulated: a program that issues a divide never completes on this shell.
module divide_unit (
    input  logic                                   clk,
    input  logic                                   rst_n,
    input  logic                                   dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs1_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs2_q,
    output logic                                   dv_valid_q,
    output logic                                   dv_due_q,
    output logic [dispatch_pkg::WARP_W-1:0]        dv_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        dv_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         dv_mask_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dv_data_q,
    output logic                                   busy_q,
    input  logic                                   dv_take,
    input  logic                                   wb_stall_q
);
    assign dv_valid_q = 1'b0;
    assign dv_due_q   = 1'b0;
    assign dv_warp_q  = '0;
    assign dv_dest_q  = '0;
    assign dv_mask_q  = '0;
    assign dv_data_q  = '0;
    assign busy_q     = 1'b0;
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{clk, rst_n, dp_valid_q, dp_bundle_q, dp_rs1_q, dp_rs2_q, dv_take, wb_stall_q};
endmodule
