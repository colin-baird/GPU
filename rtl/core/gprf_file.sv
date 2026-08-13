// gprf_file — the general-purpose register file (spec §7): 32 banks, one per
// thread lane, each storing every warp's copy of that lane's registers at
// bank address {warp, register_index}. Warp selection is RAM ADDRESSING,
// never a mux, and lane N maps to bank N in both directions — the spine is
// crossbar-free by construction.
//
// STRUCTURE. Per lane, TWO prim_ram_sdp instances at the fit-confirmed
// 256×32 / OUTPUT_REG=0 shape (one M10K each, 100% filled): the 2R+1W port
// requirement is met by replication (spec §7 — "via BRAM replication"), the
// write port driving both replicas identically and each read port owning one.
// 32 lanes × 2 replicas = 64 M10K, the whole storage cost of the unit; the
// module itself holds NO flops (the operand data registers ARE the M10Ks'
// read-data registers, the lsu_gather_file wbr_data_q precedent).
//
// READ TIMING. OUTPUT_REG=0 gives the wrapper's 1-cycle read: an address
// accepted at edge N presents data during N+1 — which is exactly §4.4's
// uniform single-cycle gather, with the operand collector driving the address
// straight off its registered issue face. rd_data_*_q updates ONLY on an
// accepted read (rd_en_* high) and holds indefinitely otherwise (the wrapper
// hold clause) — the writeback-stall freeze gates rd_en_* upstream, so a held
// dispatch presentation keeps its operands without any fabric hold path.
//
// x0 READS RETURN ZERO WITH NO MASK LOGIC. Rows {warp, 0} are never written
// — the §7 x0-write discard is the WRITE DRIVE'S obligation (wb_arbiter's
// gw_en carries a per-client dest-nonzero term computed off the registered
// faces, so no compare sits between the winner mux and the 64 write-enable
// pins; §4.7 producers never present an x0 result in the first place) — and
// an M10K powers up all-zero with no reset (prim_ram_sdp artifact 4), so
// reading address {warp, 0} returns 0 forever, structurally. No read-side
// x0 cone exists, and no write-side compare exists in this module: wr_en
// asserted with wr_reg == 0 is an INPUT-CONTRACT violation.
//
// INPUT CONTRACT (the scoreboard guarantee, spec §7/§8). A read and a write
// to the SAME {warp, reg} address must never land in the same cycle: the
// wrapper's mixed-port read-during-write is UNDEFINED (artifact 4), and §8's
// pending discipline is what forbids the collision architecturally — a
// pending register is never read (RAW) and never re-written (WAW), and the
// stall-cycle safe-re-read holds for the same reason (the load committing
// during a freeze writes a register the held op cannot be reading). Until
// the scheduler exists this is a TB-legality obligation; it is a first-class
// SVA target at settle.
module gprf_file #(
    parameter int unsigned NUM_WARPS = dispatch_pkg::NUM_WARPS,
    parameter int unsigned LANES     = dispatch_pkg::LANES,
    parameter int unsigned WORD_W    = dispatch_pkg::WORD_W
) (
    input  logic                                      clk,

    // Read port A (COMBINATIONAL forward: the synchronous-RAM address-port
    // shape — the banks capture enable and address at the end of this cycle
    // and nothing else reads these wires). One shared address per port,
    // broadcast to all LANES banks (spec §7 single-cycle operand read).
    input  logic                                      rd_en_a,
    input  logic [dispatch_pkg::WARP_W-1:0]           rd_warp_a,
    input  logic [dispatch_pkg::DEST_W-1:0]           rd_reg_a,
    // Operand A out (REGISTERED forward): lane i at [i*WORD_W +: WORD_W],
    // one cycle after an accepted read; holds while rd_en_a is low.
    output logic [LANES*WORD_W-1:0]                   rd_data_a_q,

    // Read port B (same shape as port A).
    input  logic                                      rd_en_b,
    input  logic [dispatch_pkg::WARP_W-1:0]           rd_warp_b,
    input  logic [dispatch_pkg::DEST_W-1:0]           rd_reg_b,
    output logic [LANES*WORD_W-1:0]                   rd_data_b_q,

    // Write port in (COMBINATIONAL forward: same address-port shape; driven
    // by the writeback arbiter's winner mux, spec §4.7). One whole-warp
    // commit per cycle: lane i's bank writes iff wr_mask[i], under the
    // shared {warp, reg} address. INPUT CONTRACT: wr_en implies
    // wr_reg != 0 — the §7 x0 discard lives in the driver (header note).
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

    // Per-lane enables are the write mask under the drive's enable (the x0
    // discard is the driver's, header note).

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
