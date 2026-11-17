// l1_bank_array: the L1 data cache's storage, LINE_WORDS byte-enabled simple-dual-port banks
// of LINES x WORD_W, one `prim_ram_sdp_be` per line word; pure structure, no logic or reset.
//
// Spec: §5.3 (geometry), §5.2 (per-byte store-collision contract).
// Sim mirror: none; the timing model is data-free (§5.4).
//
// Slicing is by word: bank w holds word w of every line, so one row index names a whole
// line, a read returns all LINE_WORDS*WORD_W bits at once, and a write touches any subset of
// the line's bytes under `wr_be` (the store compose lands in the RAM's byte-write path).
// The row index is the direct-mapped set index; tag decode and residency are the
// controller's. Flat vectors: bank w owns data bits [w*WORD_W +: WORD_W] and enable bits
// [w*WORD_W/8 +: WORD_W/8], LSB = the word's low byte.
//
// Ports:
//   rd_en, rd_row        COMBINATIONAL in: RAM address-port shape, captured at the edge.
//   rd_line_q            REGISTERED out: the line two cycles after an accepted read.
//   wr_en, wr_row, wr_*  COMBINATIONAL in: same shape; a byte whose `wr_be` bit is low keeps
//                        its stored value.
//
// Invariants (`prim_ram_sdp_be` semantics at OUTPUT_REG = 1):
//   1. A write accepted at an edge is visible to every read accepted at a later edge.
//   2. `rd_line_q` holds while `rd_en` is low, across writes and `rd_row` changes; the parent
//      reads a line once at grant and extracts from it over the whole beat run.
//   3. Same-row read and write in one cycle gives an undefined `rd_line_q` (the write lands);
//      `l1_data_array` never grants a GATHER whose row matches an outstanding writer.
//   4. Contents and `rd_line_q` are all-zero at power-up; line validity lives in the tags.
//
// OUTPUT_REG = 1 fits the parent's two-cycle read (grant, select, then the first beat) and
// launches the extraction cone from the RAM's own output register.
module l1_bank_array #(
    // Cache lines (direct-mapped sets); 256 x 128 B is §5.3's 32 KB.
    parameter int unsigned LINES      = 256,
    // Words per line; one bank per word.
    parameter int unsigned LINE_WORDS = 32,
    parameter int unsigned WORD_W     = 32
) (
    input  logic                                clk,

    // Read port in (COMBINATIONAL; captured by the banks at the edge).
    input  logic                                rd_en,
    input  logic [$clog2(LINES)-1:0]            rd_row,

    // Read data out (REGISTERED): the whole line, two cycles after an accepted read.
    output logic [LINE_WORDS*WORD_W-1:0]        rd_line_q,

    // Write port in (COMBINATIONAL). wr_be is active-high, one bit per line byte.
    input  logic                                wr_en,
    input  logic [$clog2(LINES)-1:0]            wr_row,
    input  logic [LINE_WORDS*WORD_W-1:0]        wr_data,
    input  logic [LINE_WORDS*WORD_W/8-1:0]      wr_be
);

    localparam int unsigned WORD_BYTES = WORD_W / 8;

    // genvar declared outside the loop header (multi-frontend subset rule).
    genvar gw;
    generate
    for (gw = 0; gw < LINE_WORDS; gw++) begin : g_word
        prim_ram_sdp_be #(
            .WIDTH     (WORD_W),
            .DEPTH     (LINES),
            .OUTPUT_REG(1)              // see the header: 2-cycle read
        ) u_bank (
            .clk    (clk),
            .wen    (wr_en),
            .wben   (wr_be[gw*WORD_BYTES +: WORD_BYTES]),
            .waddr  (wr_row),
            .wdata  (wr_data[gw*WORD_W +: WORD_W]),
            .ren    (rd_en),
            .raddr  (rd_row),
            .rdata_q(rd_line_q[gw*WORD_W +: WORD_W])
        );
    end
    endgenerate

endmodule
