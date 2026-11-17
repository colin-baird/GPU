// smem_bank_array — the scratchpad's storage (spec §5.7): smem_pkg::BANKS independent
// simple-dual-port banks of BANK_DEPTH x WORD_W, one prim_ram_sdp per bank. Pure
// structure (no logic, no state of its own, no reset); address decode, arbitration and
// range checks belong to the requester, which passes rows and per-bank enables.
// No sim counterpart: the timing model moves no scratchpad data.
//
// Ports are flat vectors, bank b at [b*W +: W] (W = BANK_ROW_W on wr_row, WORD_W on data).
//   rd_en, rd_row             COMBINATIONAL in: one row, broadcast to the enabled banks.
//   rd_data_q                 REGISTERED out: the word, one cycle after an accepted read.
//   wr_en, wr_row, wr_data    COMBINATIONAL in: a row per bank, so a fast store spans rows.
//   Every requester gates its enables on its own tick enable; there is no stall port.
//
// Invariants:
//   1. rd_data_q holds while rd_en is low, across writes and row changes; that hold is
//      the unit's whole freeze mechanism.
//   2. A write accepted at an edge is visible to every read accepted at a later edge.
//   3. A read and a write to the same bank and row in one cycle return an undefined
//      read word and the write lands (prim_ram_sdp; spec §5.7 grants no ordering).
//   4. OUTPUT_REG stays 0: tensor_stage consumes a read one cycle after presenting it,
//      and prim_ram_sdp's output stage follows real cycles, not a requester's freeze.
//   5. Contents and rd_data_q power up all-zero (prim_ram_sdp artifact 4), so there is
//      no rst_n port.
module smem_bank_array (
    input  logic                                             clk,

    // Read address in (COMBINATIONAL forward, captured by the banks at the end of
    // the cycle): one row for every enabled bank.
    input  logic [smem_pkg::BANKS-1:0]                       rd_en,
    input  logic [smem_pkg::BANK_ROW_W-1:0]                  rd_row,

    // Read data out (REGISTERED forward): per bank, one cycle after an accepted read.
    output logic [smem_pkg::BANKS*smem_pkg::WORD_W-1:0]      rd_data_q,

    // Write ports in (COMBINATIONAL forward): a row per bank.
    input  logic [smem_pkg::BANKS-1:0]                       wr_en,
    input  logic [smem_pkg::BANKS*smem_pkg::BANK_ROW_W-1:0]  wr_row,
    input  logic [smem_pkg::BANKS*smem_pkg::WORD_W-1:0]      wr_data
);

    localparam int BANKS  = smem_pkg::BANKS;       // 16
    localparam int DEPTH  = smem_pkg::BANK_DEPTH;  // 512
    localparam int ROW_W  = smem_pkg::BANK_ROW_W;  // 9
    localparam int WORD_W = smem_pkg::WORD_W;      // 32

    // genvar declared outside the loop header (multi-frontend subset rule).
    genvar gb;
    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_bank
        prim_ram_sdp #(
            .WIDTH     (WORD_W),
            .DEPTH     (DEPTH),
            .OUTPUT_REG(0)              // header invariant 4
        ) u_bank (
            .clk    (clk),
            .wen    (wr_en[gb]),
            .waddr  (wr_row[gb*ROW_W +: ROW_W]),
            .wdata  (wr_data[gb*WORD_W +: WORD_W]),
            .ren    (rd_en[gb]),
            .raddr  (rd_row),
            .rdata_q(rd_data_q[gb*WORD_W +: WORD_W])
        );
    end
    endgenerate

endmodule
