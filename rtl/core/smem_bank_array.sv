// smem_bank_array — the scratchpad's storage (spec §5.7): smem_pkg::BANKS
// independent simple-dual-port banks, BANK_DEPTH x WORD_W each (16 x 512 x
// 32 b at the default geometry), one prim_ram_sdp wrapper per bank. It is
// PURE STRUCTURE — no logic, no state of
// its own, no reset — so contract rule 2's storage lives in one auditable
// spot and every addressing, arbitration and clamp decision stays with the
// units above it.
//
// The module is address-agnostic on purpose: it takes a row index and a
// per-bank enable, never a byte address. The word/bank decode
// (bank = (byte_addr >> 2) & (BANKS-1), row = the word bits above the bank
// field) belongs to the requester, which is also the only place that can know
// whether an address is in range.
//
// THE READ SIDE TAKES ONE SHARED ROW, the write side a row per bank. That
// asymmetry is the datapath's, not this module's: every reader presents one
// row per cycle — the tensor streamer reads a whole bank row, a fast SIMT load
// is row-uniform WITHIN THE LANE PHASE it is serving by its own fast-path
// condition (a later phase simply presents a different row), and a slow load
// enables the one bank the word-serial step elected — while a fast SIMT store
// spans rows, each bank taking its row from the record the write network
// delivered to it (spec §5.7).
//
// PORT FLATTENING. Ports are flat vectors rather than unpacked arrays (the
// synthesizable subset forbids unpacked ports): bank b owns bits
// [b*W +: W] of each vector, for W = BANK_ROW_W on the write row port and
// WORD_W on the data ports.
//
// ---------------------------------------------------------------------
// READ CONTRACT (prim_ram_sdp at OUTPUT_REG = 0)
//
// A read is accepted at a rising edge where that bank's rd_en is high, and the
// addressed word is on rd_data_q for that bank one cycle later. Writes are
// unconditional-latency: a write accepted at an edge is visible to every read
// accepted at a LATER edge. Read and write ports are independent — a bank
// serves one read and one write in the same cycle.
//
// HOLD SEMANTICS, AND WHERE FREEZE SAFETY LIVES. A cycle with rd_en low
// accepts nothing and therefore updates nothing: rd_data_q holds indefinitely,
// across writes, across rd_row changes, across everything. That hold IS the
// freeze mechanism for this unit — it has no stall port, and it is the
// PRODUCER's obligation to gate rd_en (and wr_en) on its own tick enable, so a
// frozen cycle presents no access and the previous cycle's data survives to be
// consumed after the freeze clears.
//
// READ-DURING-WRITE IS UNDEFINED, inherited verbatim from the wrapper's
// documented semantics (prim_ram_sdp artifact 4): rd_en && wr_en on the same
// bank and the same row in the same cycle yields an UNDEFINED word on that
// bank's rd_data_q. The stored value is unaffected — the write always lands.
// Nothing is owed here, because spec §5.7 grants no ordering guarantee between
// a store (SIMT or copy-engine) and a concurrent read (SIMT or tensor stream);
// software owns that hazard by partitioning the scratchpad or synchronizing.
//
// WHY OUTPUT_REG MUST STAY 0. Two independent reasons, either sufficient:
//   - The tensor streamer's read edge is frozen and fit-confirmed at a 1-cycle
//     read: tensor_stage presents smem_rd_addr at cycle k and consumes
//     smem_rd_data_q at k+1, and its fill schedule — the A-operand read that
//     lands exactly on the array's start gate — has zero cycles of slack to
//     absorb a second read stage.
//   - prim_ram_sdp's internal read pipeline has NO clock enable. At
//     OUTPUT_REG = 1 its second stage advances on every real edge, so a
//     consumer living in logical time under a freeze would read the port one
//     real cycle late, by which point a back-to-back read has already pushed
//     its datum through. At OUTPUT_REG = 0 the wrapper's only read state
//     updates solely when rd_en is high, so the banks freeze with their
//     requester. (tensor_mem instantiates its slices at 0 for the same reason.)
//
// POWER-UP. Block RAM has no reset. Contents and rd_data_q are all-zero at
// power up (wrapper artifact 4, sourced from the Cyclone V handbook), which is
// why this module has no rst_n port and why its two Verilator X modes agree. A
// parent needing defined contents at any other point writes them.
//
// DEPTH CASCADING. A bank is BANK_DEPTH x WORD_W = 512 x 32 b, and the M10K's
// widest simple-dual-port mode at depth 512 is x20 ([H] Table 2-6), so Quartus
// builds each bank from TWO blocks with the row's high bit selecting between
// them. That costs one mux level on rd_data_q's cone and nothing else: the
// read is still accepted at one edge and answered at the next, and the hold
// semantics above are the wrapper's, unchanged.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module smem_bank_array (
    input  logic                                             clk,

    // Read ports in (COMBINATIONAL forward: the synchronous-RAM address-port
    // shape — the banks capture enable and row at the end of this cycle and
    // nothing else reads these wires). One row, broadcast to every enabled
    // bank; the enables select which banks answer.
    input  logic [smem_pkg::BANKS-1:0]                       rd_en,
    input  logic [smem_pkg::BANK_ROW_W-1:0]                  rd_row,

    // Read data out (REGISTERED forward: the addressed word per bank, one
    // cycle after its accepted read; holds while rd_en is low).
    output logic [smem_pkg::BANKS*smem_pkg::WORD_W-1:0]      rd_data_q,

    // Write ports in (COMBINATIONAL forward: same address-port shape, with a
    // row PER BANK — see the header's read/write asymmetry note).
    input  logic [smem_pkg::BANKS-1:0]                       wr_en,
    input  logic [smem_pkg::BANKS*smem_pkg::BANK_ROW_W-1:0]  wr_row,
    input  logic [smem_pkg::BANKS*smem_pkg::WORD_W-1:0]      wr_data
);

    localparam int BANKS  = smem_pkg::BANKS;       // 16
    localparam int DEPTH  = smem_pkg::BANK_DEPTH;  // 512
    localparam int ROW_W  = smem_pkg::BANK_ROW_W;  // 9
    localparam int WORD_W = smem_pkg::WORD_W;      // 32

    // genvar declared outside the loop header: Quartus Lite rejects the inline
    // form (multi-frontend subset rule).
    genvar gb;
    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_bank
        prim_ram_sdp #(
            .WIDTH     (WORD_W),
            .DEPTH     (DEPTH),
            .OUTPUT_REG(0)              // see the header: 1-cycle read, freeze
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
