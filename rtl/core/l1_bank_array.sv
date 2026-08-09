// l1_bank_array — the L1 data cache's storage (spec §5.3): LINE_WORDS
// independent byte-enabled simple-dual-port banks, LINES x WORD_W each
// (32 banks x 256 rows x 32 b at the default geometry = 32 KB), one
// `prim_ram_sdp_be` wrapper per LINE WORD. It is PURE STRUCTURE — no logic, no
// state of its own, no reset — so contract rule 2's storage lives in one
// auditable spot and every addressing, arbitration and beat decision stays with
// `l1_data_array` above it.
//
// THE SLICING IS BY WORD, NOT BY LINE. A 128-byte line occupies row `r` of
// EVERY bank simultaneously: bank w holds word w of every line. One row index
// therefore names a whole line, a read presents the full LINE_WORDS*WORD_W bits
// in one cycle, and a write can touch any subset of the line's bytes through
// the per-bank `wben` inputs. That is what makes the store-side compose land
// IN THE ARRAY — the merge is the M10K's own write path, where it costs
// nothing — instead of through a fabric read-modify-write merge. Spec §5.2
// leaves a byte named by two or more active lanes of one store UNDEFINED
// unless every colliding lane writes the same value, so the compose above
// resolves no lane ordering: it is a flat per-byte AND-OR whose products this
// array simply stores under their enables.
//
// The module is address-agnostic on purpose: it takes a row index (the
// direct-mapped set index, `line_addr % LINES`), never a byte address. The
// tag/index decode belongs to the cache controller, which is also the only
// place that can know whether a line is resident.
//
// PORT FLATTENING. Ports are flat vectors rather than unpacked arrays (the
// synthesizable subset forbids unpacked ports): bank w owns bits
// [w*WORD_W +: WORD_W] of the data vectors and bits [w*WORD_W/8 +: WORD_W/8]
// of the byte-enable vector, LSB = the low byte of the word.
//
// ---------------------------------------------------------------------
// READ/WRITE CONTRACT (prim_ram_sdp_be at OUTPUT_REG = 1)
//
// A read is accepted at a rising edge where `rd_en` is high, and the addressed
// line is on `rd_line_q` TWO cycles later — the bank's internal read register
// followed by the block's own output register. A write accepted at an edge is
// visible to every read accepted at a LATER edge; the bytes whose `wr_be` bit
// is low retain their stored value. Read and write ports are independent: a
// read and a write accepted at the same edge to DIFFERENT rows are both
// defined and do not interact.
//
// HOLD SEMANTICS. A cycle with `rd_en` low accepts nothing and therefore
// updates nothing: `rd_line_q` holds indefinitely, across writes, across
// `rd_row` changes, across everything. (In the wrapper this is `rden_b`'s
// documented hold, pipelined alongside the read data so exactly one accepted
// read moves the output register.) That hold is what lets the parent read the
// line ONCE at grant and extract from it over the whole beat run.
//
// SAME-ROW READ-DURING-WRITE IS UNDEFINED, inherited verbatim from the
// wrapper's documented semantics (`prim_ram_sdp_be` artifact 4, `DONT_CARE`):
// `rd_en && wr_en` on the SAME row in the same cycle yields an UNDEFINED line
// on `rd_line_q`. The stored value is unaffected — the write always lands. THE
// PARENT MAKES THAT CASE UNREACHABLE: `l1_data_array`'s grant rule refuses a
// reader whose row equals the row of any WRITER — a scatter or a beat-sourced
// fill install — whose writes are still outstanding, so whenever both ports
// are enabled in one cycle the rows differ (see its PORT SERIALIZATION
// section).
//
// WHY OUTPUT_REG IS 1. The parent's beat schedule is built around a TWO-CYCLE
// read: the array read is issued on the grant cycle, the select stage takes the
// cycle after it, and the parent's first word-routing beat is the cycle after
// that — exactly when the output register presents the line. The block's own
// register is therefore free in schedule terms, and it is what keeps the gather
// cone's launch point inside the M10K: with the register bypassed, the
// flow-through read's Tco and the adverse block->fabric clock skew sit in
// series with the word decode and the AND-OR extraction, which P18 measured
// as the unit's worst path family. Byte enables compose with the
// output register at exactly one M10K per 256x32 instance (P16, the wrapper's
// artifact-3 fit) and equally with it bypassed (P18, the wrapper's
// AMBIGUITY 2 resolution) — both configurations stand fit-confirmed, so the
// choice here is a schedule and timing decision, not a resource one.
//
// POWER-UP. Block RAM has no reset. Contents and `rd_line_q` are all-zero at
// power up (wrapper artifact 4, sourced from the Cyclone V handbook), which is
// why this module has no `rst_n` port and why its two Verilator X modes agree.
// A cache line's validity is a tag-array property, never a data-array one.
module l1_bank_array #(
    // Cache lines (direct-mapped sets). 256 x 128 B = the spec §5.3 32 KB.
    parameter int unsigned LINES      = 256,
    // Words per line; one bank per word.
    parameter int unsigned LINE_WORDS = 32,
    parameter int unsigned WORD_W     = 32
) (
    input  logic                                clk,

    // Read port in (COMBINATIONAL forward: the synchronous-RAM address-port
    // shape — the banks capture enable and row at the end of this cycle and
    // nothing else reads these wires).
    input  logic                                rd_en,
    input  logic [$clog2(LINES)-1:0]            rd_row,

    // Read data out (REGISTERED forward): the whole line, two cycles after an
    // accepted read; holds while rd_en is low.
    output logic [LINE_WORDS*WORD_W-1:0]        rd_line_q,

    // Write port in (COMBINATIONAL forward: same address-port shape). wr_be is
    // active-high, one bit per line byte; a byte whose bit is low retains its
    // stored value.
    input  logic                                wr_en,
    input  logic [$clog2(LINES)-1:0]            wr_row,
    input  logic [LINE_WORDS*WORD_W-1:0]        wr_data,
    input  logic [LINE_WORDS*WORD_W/8-1:0]      wr_be
);

    localparam int unsigned WORD_BYTES = WORD_W / 8;

    // genvar declared outside the loop header: Quartus Lite rejects the inline
    // form (multi-frontend subset rule).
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
