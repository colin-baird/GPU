// gprf_file -- the §7 general-purpose register file: one bank per lane holding every warp's
// copy of that lane's registers at address {warp, register}, so warp selection is addressing
// and lane N maps to bank N with no crossbar.
//
// Spec: §7 (banking, 2R+1W by replication, x0), §4.4 (single-cycle operand read), §8.
// No timing-model counterpart; the architectural contents mirror functional/register_file.h.
//
// Structure: per lane, two prim_ram_sdp replicas (OUTPUT_REG 0), written identically, one per
// read port. The module holds no flops: the operand registers are the RAMs' read-data registers.
//
// Ports (all address-port shaped: COMBINATIONAL forward in, captured by the banks at the edge):
//   rd_*_a, rd_*_b  read ports, one {warp, reg} address broadcast to every bank; rd_data_*_q
//                   (REGISTERED) presents the cycle after an accepted read and holds otherwise.
//   wr_*            write port from wb_arbiter's winner mux: one whole-warp commit per cycle,
//                   lane i writes iff wr_mask[i].
//
// Invariants:
//   1. Input contract: wr_en implies wr_reg != 0; the §7 x0 discard is wb_arbiter's (gw_en).
//   2. Rows {warp, 0} are never written and power up zero, so x0 reads return 0 with no logic.
//   3. Input contract: no same-cycle read and write of one {warp, reg}; §8 pending forbids it.
//   4. rd_data_*_q changes only on an accepted read, so gating rd_en_* holds the operands.
module gprf_file #(
    parameter int unsigned NUM_WARPS = dispatch_pkg::NUM_WARPS,
    parameter int unsigned LANES     = dispatch_pkg::LANES,
    parameter int unsigned WORD_W    = dispatch_pkg::WORD_W
) (
    input  logic                                      clk,

    // Read port A: one address broadcast to all LANES banks (§7).
    input  logic                                      rd_en_a,
    input  logic [dispatch_pkg::WARP_W-1:0]           rd_warp_a,
    input  logic [dispatch_pkg::DEST_W-1:0]           rd_reg_a,
    // Operand A out: lane i at [i*WORD_W +: WORD_W]; holds while rd_en_a is low.
    output logic [LANES*WORD_W-1:0]                   rd_data_a_q,

    // Read port B (same shape as port A).
    input  logic                                      rd_en_b,
    input  logic [dispatch_pkg::WARP_W-1:0]           rd_warp_b,
    input  logic [dispatch_pkg::DEST_W-1:0]           rd_reg_b,
    output logic [LANES*WORD_W-1:0]                   rd_data_b_q,

    // Write port in (§4.7): wr_en implies wr_reg != 0 (invariant 1).
    input  logic                                      wr_en,
    input  logic [dispatch_pkg::WARP_W-1:0]           wr_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]           wr_reg,
    input  logic [LANES-1:0]                          wr_mask,
    input  logic [LANES*WORD_W-1:0]                   wr_data
);

    // Shared bank addresses: {warp, reg} per the §7 bank-address rule.
    logic [dispatch_pkg::GPRF_ADDR_W-1:0] raddr_a;
    logic [dispatch_pkg::GPRF_ADDR_W-1:0] raddr_b;
    logic [dispatch_pkg::GPRF_ADDR_W-1:0] waddr;
    assign raddr_a = {rd_warp_a, rd_reg_a};
    assign raddr_b = {rd_warp_b, rd_reg_b};
    assign waddr   = {wr_warp, wr_reg};

    // Per-lane write enable: the write mask under wr_en.

    genvar lane;
    generate
        for (lane = 0; lane < int'(LANES); lane++) begin : g_lane
            logic [WORD_W-1:0] lane_wdata;
            logic              lane_wen;
            assign lane_wdata = wr_data[lane*WORD_W +: WORD_W];
            assign lane_wen   = wr_en && wr_mask[lane];

            // Read-port-A replica of this lane's bank.
            prim_ram_sdp #(
                .WIDTH      (WORD_W),
                .DEPTH      (NUM_WARPS * dispatch_pkg::NUM_REGS),
                .OUTPUT_REG (0)
            ) u_bank_a (
                .clk     (clk),
                .wen     (lane_wen),
                .waddr   (waddr),
                .wdata   (lane_wdata),
                .ren     (rd_en_a),
                .raddr   (raddr_a),
                .rdata_q (rd_data_a_q[lane*WORD_W +: WORD_W])
            );

            // Read-port-B replica: written identically, read independently.
            prim_ram_sdp #(
                .WIDTH      (WORD_W),
                .DEPTH      (NUM_WARPS * dispatch_pkg::NUM_REGS),
                .OUTPUT_REG (0)
            ) u_bank_b (
                .clk     (clk),
                .wen     (lane_wen),
                .waddr   (waddr),
                .wdata   (lane_wdata),
                .ren     (rd_en_b),
                .raddr   (raddr_b),
                .rdata_q (rd_data_b_q[lane*WORD_W +: WORD_W])
            );
        end
    endgenerate

endmodule
